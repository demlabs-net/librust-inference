//! CUDA backend (`cuda` feature, Phase 3) — cudarc over the CUDA driver API,
//! our own PTX kernels.
//!
//! Kernels live in `src/cuda/kernels.cu`, compiled by `build.rs` to one PTX
//! per target: compute_86 (legacy fallback), compute_120 (RTX 5090) and
//! compute_121 (GB10 / DGX Spark). `CudaBackend::new` loads the file that
//! matches the device's compute capability. The committed `kernels.ptx`
//! (compute_86) is the fallback/source of truth for hosts without nvcc; its
//! PTX JITs upward, so such a host still runs.
//!
//! First-iteration scope: the memory-transfer + elementwise + naive-GEMM
//! surface (correctness over speed). The remaining contract methods return
//! [`BackendError::Kernel`] "not implemented yet" — they fill in iteratively
//! (the CPU reference + golden vectors are the acceptance oracle).
//!
//! Determinism: kernel reductions iterate in ascending order (same
//! convention as the CPU reference backend).

use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use cudarc::cublas::safe::GemmConfig;
use cudarc::cublas::sys::cublasOperation_t;
use cudarc::cublas::{CudaBlas, safe::Gemm};
use cudarc::driver::{
    CudaContext, CudaFunction, CudaModule, CudaSlice, CudaStream, LaunchConfig, PushKernelArg,
};
use cudarc::nvrtc::Ptx;

use crate::backend::{Backend, GdnBatchGeom, Tensor};
use crate::error::BackendError;

/// Elementwise op codes — mirror `elementwise_f32` switch in kernels.cu.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(i32)]
enum ElemOp {
    Add = 0,
    Sub = 1,
    Mul = 2,
    Div = 3,
    AddScalar = 4,
    Scale = 5,
    Sqrt = 6,
    Log = 7,
    MaxScalar = 8,
    Relu = 9,
    LeakyReluClip = 10,
    Sigmoid = 11,
    Tanh = 12,
    Silu = 13,
    GeluTanh = 14,
    GeluErf = 15,
    SwooshL = 16,
    SwooshR = 17,
}

/// The GEMM A-operand for the quantized-int8 kernels (the activation
/// dtype is configurable — fp32 stays f32, fp16/bf16 get a half-width cast).
enum KernA<'a> {
    F32(&'a Tensor),
    F16(cudarc::driver::CudaSlice<half::f16>),
    BF16(cudarc::driver::CudaSlice<half::bf16>),
}

fn map_err(e: impl std::fmt::Display) -> BackendError {
    let s = e.to_string();
    if s.to_lowercase().contains("out of memory") {
        BackendError::OutOfMemory(s)
    } else {
        BackendError::native(e)
    }
}

/// J7: never panic on a poisoned pool/cache mutex. A thread panicking while
/// it holds one of these locks (e.g. mid-GEMM in the TTS top-up thread)
/// poisons it; a second panic on the next take() would abort the whole
/// process (panic across the GStreamer FFI boundary). The guarded data is
/// always in a usable state — the lock is never held across a fallible
/// operation — so recovering the guard degrades the pool instead of killing
/// the bridge.
fn lock_poison_resilient<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|p| p.into_inner())
}

/// Pooled CUDA buffer (Phase 3.5b): owns a `CudaSlice<f32>` and returns it
/// to the backend's size-keyed pool when the last `Arc` reference drops —
/// inference allocates hundreds of temporaries per token, so avoiding
/// `cuMemAlloc` per op is a launch-budget win.
/// Счётчики пула (диагностика QWEN35_POOL_STATS): промах = cudaMalloc.
static POOL_HITS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
static POOL_MISSES: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[derive(Debug)]
pub struct CudaBuffer {
    slice: Option<CudaSlice<f32>>,
    pool: Option<Arc<Mutex<HashMap<usize, Vec<CudaSlice<f32>>>>>>,
}

impl CudaBuffer {
    pub(crate) fn as_slice(&self) -> &CudaSlice<f32> {
        self.slice.as_ref().expect("CudaBuffer empty")
    }

    pub(crate) fn as_slice_mut(&mut self) -> &mut CudaSlice<f32> {
        self.slice.as_mut().expect("CudaBuffer empty")
    }
}

impl Drop for CudaBuffer {
    fn drop(&mut self) {
        if let (Some(s), Some(pool)) = (self.slice.take(), &self.pool) {
            let mut pool = lock_poison_resilient(pool);
            let bucket = pool.entry(s.len()).or_default();
            // Cap the pool per bucket AND by byte size: without the byte
            // cap, grown KV buffers (~16 MB+ per cache row) returned by
            // KvCache::shrink_to_init pile up in unique-size buckets and
            // never free (18 GB of dead KV after a few calls — the live
            // VRAM creep). Small hot buffers (activations, cpart) stay.
            const MAX_POOL_BYTES: usize = 8 * 1024 * 1024;
            // Мелкие буферы (активации, строки пакета) в шаге живут десятками
            // одновременно: при капе 8 девятый запрос размера 1024 уходил в
            // cudaMalloc, а тот синхронизирует устройство. Замер пакетного
            // шага: по-слотовая секция 21 мс при B=2 против 3.8 при B=1 —
            // это была не арифметика, а промахи пула.
            // 2 МБ: сюда попадает scratch внимания (b·tq·nh·nchunks·nwarps·34
            // f32 — на 27B это сотни КБ на слой) и прочие рабочие буферы слоя.
            // Кап по классу размера: промах = alloc (на живой очереди это
            // ожидание), а в по-слотовом цикле внимания одновременно живут
            // десятки буферов одного размера. Замер с QWEN35_POOL_STATS:
            // 5-8 % промахов при капах 32/8 — как раз они и съедали
            // по-слотовую секцию пакетного шага.
            const SMALL_BYTES: usize = 64 * 1024;
            const MEDIUM_BYTES: usize = 2 * 1024 * 1024;
            let cap = if s.len() * 4 <= SMALL_BYTES {
                256
            } else if s.len() * 4 <= MEDIUM_BYTES {
                64
            } else {
                8
            };
            if bucket.len() < cap && s.len() * 4 <= MAX_POOL_BYTES {
                bucket.push(s);
            }
            // else: drop — the cudaMalloc'd memory is released.
        }
    }
}

/// Pool-cap helper shared by the f32 / f16 / bf16 scratch pools (A1): same
/// per-bucket and byte limits as [`CudaBuffer`]'s Drop, parameterized by the
/// element size so a 2-byte type gets a byte-fair cap (32 MB of f16 elements
/// would otherwise be the f32-equivalent of 8 MB).
fn push_capped<T>(
    pool: &Arc<Mutex<HashMap<usize, Vec<cudarc::driver::CudaSlice<T>>>>>,
    sl: cudarc::driver::CudaSlice<T>,
    elem_bytes: usize,
) {
    const MAX_POOL_BYTES: usize = 8 * 1024 * 1024;
    const MAX_PER_BUCKET: usize = 8;
    let mut pool = lock_poison_resilient(pool);
    let bucket = pool.entry(sl.len()).or_default();
    if bucket.len() < MAX_PER_BUCKET && sl.len() * elem_bytes <= MAX_POOL_BYTES {
        bucket.push(sl);
    }
}

/// CUDA backend over the own PTX kernels. One device, one stream, one
/// module; `&dyn Backend` consumers never touch this type.
pub struct CudaBackend {
    /// Owns the CUDA context — the stream/module borrow it, so this field
    /// must outlive them (kept for lifetime, not read directly).
    #[allow(dead_code)]
    dev: Arc<CudaContext>,
    stream: Arc<CudaStream>,
    module: Arc<CudaModule>,
    functions: Mutex<HashMap<&'static str, CudaFunction>>,
    /// Счётчик запусков кернелов (норма плана: ≤8 ядер на посещение слоя).
    /// Считается в [`CudaBackend::launcher`] — единственной точке создания
    /// launcher'а; сбрасывается [`CudaBackend::reset_launch_count`].
    launches: std::sync::atomic::AtomicU64,
    /// Size-keyed buffer pool (elements) — see [`CudaBuffer`].
    pool: Arc<Mutex<HashMap<usize, Vec<CudaSlice<f32>>>>>,
    /// cuBLAS handle, lazily created on the first GEMM (Phase 3.5). If cuBLAS
    /// is unavailable (missing libcublas), GEMMs fall back to the naive PTX
    /// kernel — logged once, never fatal.
    cublas: Mutex<Option<Arc<CudaBlas>>>,
    /// fp16 scratch pool (activations cast for fp16/bf16-weight GEMMs).
    pool_f16: Arc<Mutex<HashMap<usize, Vec<cudarc::driver::CudaSlice<half::f16>>>>>,
    /// bf16 scratch pool (activations cast for the bf16 activation axis).
    pool_bf16: Arc<Mutex<HashMap<usize, Vec<cudarc::driver::CudaSlice<half::bf16>>>>>,
    /// Большой bf16-скретч под раскладку квантового веса (prefill через
    /// tensor cores): 178 МБ на матрицу 5120×17408, поэтому он живёт одним
    /// буфером «не меньше нужного», а не в пуле мелких (тот режет 8 МБ).
    bf16_scratch: Mutex<Option<cudarc::driver::CudaSlice<half::bf16>>>,
    /// Скретчи префилл-внимания на cuBLAS: score/выход головы (f32) и
    /// Q/вероятности (f16). Растут по требованию, один буфер на каждый тип.
    attn_f32: Mutex<Option<cudarc::driver::CudaSlice<f32>>>,
    attn_f16: Mutex<Option<cudarc::driver::CudaSlice<half::f16>>>,
    /// Activation compute dtype for GEMM A-operands (the plan's activation
    /// axis — `set_activation_dtype`; 0=f32, 1=f16, 2=bf16).
    activation: std::sync::atomic::AtomicU8,
}

impl CudaBackend {
    pub fn new(ordinal: usize) -> Result<Self, BackendError> {
        let dev = CudaContext::new(ordinal).map_err(map_err)?;
        let stream = dev.default_stream();
        // The PTX is embedded at compile time (include_str!): reading it from
        // the OUT_DIR path at runtime would break on any other machine — the
        // container has no such path (CUDA_ERROR_FILE_NOT_FOUND).
        //
        // One PTX per Blackwell target: SM121 is GB10/DGX Spark, SM120 is the
        // RTX 5090 fleet. Older cards keep the committed compute_86 build; a
        // newer card than SM121 JITs the SM121 PTX upward.
        let (major, minor) = dev.compute_capability().map_err(map_err)?;
        let ptx_src = if major > 12 || (major == 12 && minor >= 1) {
            include_str!(concat!(env!("OUT_DIR"), "/kernels_sm121.ptx"))
        } else if major == 12 {
            include_str!(concat!(env!("OUT_DIR"), "/kernels_sm120.ptx"))
        } else {
            include_str!(concat!(env!("OUT_DIR"), "/kernels_sm86.ptx"))
        };
        let ptx = Ptx::from_src(ptx_src);
        let module = dev.load_module(ptx).map_err(map_err)?;
        Ok(Self {
            dev,
            stream,
            module,
            functions: Mutex::new(HashMap::new()),
            pool: Arc::new(Mutex::new(HashMap::new())),
            cublas: Mutex::new(None),
            pool_f16: Arc::new(Mutex::new(HashMap::new())),
            pool_bf16: Arc::new(Mutex::new(HashMap::new())),
            bf16_scratch: Mutex::new(None),
            attn_f32: Mutex::new(None),
            attn_f16: Mutex::new(None),
            activation: std::sync::atomic::AtomicU8::new(0),
            launches: std::sync::atomic::AtomicU64::new(0),
        })
    }

    fn activation_dtype(&self) -> crate::dtype::Dtype {
        match self.activation.load(std::sync::atomic::Ordering::Relaxed) {
            1 => crate::dtype::Dtype::F16,
            2 => crate::dtype::Dtype::BF16,
            _ => crate::dtype::Dtype::F32,
        }
    }

    fn take_pooled_f16(
        &self,
        n: usize,
    ) -> Result<cudarc::driver::CudaSlice<half::f16>, BackendError> {
        let mut pool = lock_poison_resilient(&self.pool_f16);
        if let Some(bucket) = pool.get_mut(&n)
            && let Some(s) = bucket.pop()
        {
            return Ok(s);
        }
        unsafe { self.stream.alloc::<half::f16>(n) }.map_err(map_err)
    }

    fn take_pooled_bf16(
        &self,
        n: usize,
    ) -> Result<cudarc::driver::CudaSlice<half::bf16>, BackendError> {
        let mut pool = lock_poison_resilient(&self.pool_bf16);
        if let Some(bucket) = pool.get_mut(&n)
            && let Some(s) = bucket.pop()
        {
            return Ok(s);
        }
        unsafe { self.stream.alloc::<half::bf16>(n) }.map_err(map_err)
    }

    /// Cast x (f32) into a bf16 scratch buffer of the same size (pooled).
    fn cast_bf16(&self, x: &Tensor) -> Result<cudarc::driver::CudaSlice<half::bf16>, BackendError> {
        let n = x.numel();
        let mut y = self.take_pooled_bf16(n)?;
        let f = self.function("cast_f32_bf16")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&mut y);
        let n32 = n as i32;
        la.arg(&n32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    /// Cast x (f32) into an fp16 scratch buffer of the same size.
    fn cast_f16(&self, x: &Tensor) -> Result<cudarc::driver::CudaSlice<half::f16>, BackendError> {
        let n = x.numel();
        let mut y = self.take_pooled_f16(n)?;
        let f = self.function("cast_f32_f16")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&mut y);
        let n32 = n as i32;
        la.arg(&n32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    /// Split factor for the m=1 split-k: the LARGEST divisor of k/32 with
    /// at least 2 k-blocks per split (≤ nblk/2), partial buffer ≤16 MB and
    /// grid ≤8192 blocks. The power-of-two list left the w2 shape at 160
    /// blocks; the full-nblk grid (1 k-block per split) measured slightly
    /// worse — 2 k-blocks per split balances grid density vs per-block work.
    fn pick_split(&self, nblk: usize, m: usize, n: usize, grid_x: usize) -> usize {
        // Экспериментальный рычаг: INFER_GEMM_SPLITK=N фиксирует число
        // k-делений (0 — не сплитить). Эвристика ниже выбирает максимум,
        // но при коротком k (2 блока на поток) может быть выгоднее меньше
        // делений — решается замером.
        if let Some(v) = std::env::var("INFER_GEMM_SPLITK")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
        {
            if v == 0 {
                return 1;
            }
            if v > 0 && nblk.is_multiple_of(v) {
                return v;
            }
        }
        let cap_cpart = 16 * 1024 * 1024 / 4; // elements (f32)
        let cap_grid = 8192;
        (1..=nblk / 2)
            .rev()
            .find(|&s| {
                nblk.is_multiple_of(s) && s * m * n <= cap_cpart && grid_x * m * s <= cap_grid
            })
            .unwrap_or(1)
    }

    /// Number of z-slices the tiled kernels actually WRITE. The tiled GEMMs
    /// launch grid.z=16 slices; each covers nkz = ceil(nsup/16) k-blocks and
    /// exits without writing when kb0 >= nsup (k not divisible by 16·nkz).
    /// Reducing ALL 16 slices would add STALE POOL CONTENTS from an earlier
    /// GEMM that shared the cpart buffer (a different shape in the same
    /// bucket) — the classic pool-reuse garbage that broke every quantized
    /// STT engine (gigaam/t-one: k=768 → only 12 of 16 slices written).
    fn tiled_used_slices(k: usize, block_shift: u32) -> usize {
        let nsup = k >> block_shift;
        if nsup == 0 {
            // k < 256 (Q6_K/Q5_K/Q3_K) or k < 32 (Q4_0/halfw): no k-block at
            // all — the tiled kernels exit immediately for nsup==0, so the
            // reduce would fold a NEVER-WRITTEN (stale pool) slice. That
            // shape class is unreachable from from_cpu_q* (they enforce
            // k-block multiples), so this is only a guard against the
            // 0/0 panic in div_ceil below — it must NOT be treated as a
            // "reducing stale data is fine" license.
            return 1;
        }
        let nkz = nsup.div_ceil(16);
        nsup.div_ceil(nkz).max(1)
    }

    /// Combine the (S·m, n) partials into C (gemm_i8_reduce — fixed order,
    /// deterministic) and return the cpart buffer to the pool.
    fn reduce_and_pool(
        &self,
        cpart: CudaSlice<f32>,
        c: &mut CudaSlice<f32>,
        m: usize,
        n: usize,
        s: usize,
        // Named for the contract it documents: cpart was allocated with
        // exactly this many elements (take_pooled(pool_cap)), so push_capped
        // keys its bucket on cpart.len() == pool_cap — the ALLOCATION-size
        // key T5-8/R requires. Kept in the signature (read by none) so the
        // invariant stays explicit at every call site.
        _pool_cap: usize,
    ) -> Result<(), BackendError> {
        let n32 = n as i32;
        let m32 = m as i32;
        let s32 = s as i32;
        let f = self.function("gemm_i8_reduce")?;
        let cfg = LaunchConfig {
            grid_dim: ((m * n).div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(&cpart);
        la.arg(c);
        la.arg(&n32);
        la.arg(&s32);
        la.arg(&m32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // J7: poison-resilient pool lock (a panic while the pool mutex was
        // held must not abort the next take()).
        // T5-8/R: the bucket key MUST be the cpart ALLOCATION size — the
        // tiled paths take 16·m·n (grid.z=16, only `used` slices reduced),
        // the m==1 splitk paths take s·m·n (s = split factor, usually < 16).
        // The wave-6 blanket 16·m·n key made every splitk buffer land in
        // the tiled bucket: the tiled take could then pop an s·m·n buffer
        // and write 16 slices into it (OOB), and every splitk call stranded
        // its buffer (the bucket grows unbounded).
        // A1: push THROUGH push_capped (same MAX_POOL_BYTES / MAX_PER_BUCKET
        // discipline as CudaBuffer::drop and pool_a_scratch) — the cpart of
        // a split-k GEMM with a varying m (STT prefill) would otherwise
        // strand one big buffer per unique shape forever. cpart came from
        // take_pooled(pool_cap), so cpart.len() == pool_cap and the bucket
        // key is unchanged.
        push_capped(&self.pool, cpart, std::mem::size_of::<f32>());
        Ok(())
    }

    /// Return the activation cast scratch (if any) to its pool, capped like
    /// the f32 pool (A1): same MAX_POOL_BYTES / MAX_PER_BUCKET limits, so
    /// TTS_ACTIVATION=fp16/bf16 cannot grow VRAM without bound.
    fn pool_a_scratch(&self, a_arg: KernA) {
        match a_arg {
            KernA::F16(sl) => {
                push_capped(&self.pool_f16, sl, std::mem::size_of::<half::f16>());
            }
            KernA::BF16(sl) => {
                push_capped(&self.pool_bf16, sl, std::mem::size_of::<half::bf16>());
            }
            KernA::F32(_) => {}
        }
    }

    /// Half-weight (fp16/bf16) GEMM on the own split-k kernels (see the
    /// DEFINE_HALFW_SPLITK comment). Split factor S: m=1 (decode) the
    /// largest divisor of k/32 within a 512-block grid (latency hiding);
    /// m>1 (prefill/fill/STT) the largest divisor of k/32 in [8,4,2,1] —
    /// more blocks than S=1, B re-reads bounded by the L2 (k-multiple
    /// traffic; measured vs the m=1-shaped fallback). k % 32 == 0.
    fn gemm_halfw_nt<T>(
        &self,
        a: &Tensor,
        b: &cudarc::driver::CudaSlice<T>,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
        b_suf: &'static str,
    ) -> Result<(), BackendError> {
        if !k.is_multiple_of(32) {
            // Shapes like the DAC codec's (1, 8, 1024) carry raw row-major
            // half weights (k%32!=0 tensors are not kb-major packed) — the
            // naive elementwise kernel covers any k (the split-k/tiled paths
            // require k ≡ 0 mod 32; before this fallback they computed a
            // silent zero for k<32).
            let fname: &'static str = match b_suf {
                "bf16" => "gemm_halfw_naive_bf16",
                "f16" => "gemm_halfw_naive_f16",
                _ => unreachable!(),
            };
            let f = self.function(fname)?;
            let cfg = LaunchConfig::for_num_elems((m * n) as u32);
            let mut la = self.launcher(&f);
            la.arg(a.as_cuda());
            la.arg(b);
            la.arg(c.as_cuda_mut());
            let m32 = m as i32;
            let k32 = k as i32;
            let n32 = n as i32;
            la.arg(&m32);
            la.arg(&k32);
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            return Ok(());
        }
        let k32 = k as i32;
        let n32 = n as i32;
        let m32 = m as i32;
        let c = c.as_cuda_mut();
        let grid_x = n.div_ceil(256);
        let act = self.activation_dtype();
        let (tiled_name, splitk_name): (&'static str, &'static str) = match (b_suf, act) {
            ("bf16", crate::dtype::Dtype::F16) => {
                ("gemm_halfw_tiled_f16_bf16", "gemm_halfw_splitk_f16_bf16")
            }
            ("bf16", crate::dtype::Dtype::BF16) => {
                ("gemm_halfw_tiled_bf16_bf16", "gemm_halfw_splitk_bf16_bf16")
            }
            ("bf16", _) => ("gemm_halfw_tiled_f32_bf16", "gemm_halfw_splitk_f32_bf16"),
            ("f16", crate::dtype::Dtype::F16) => {
                ("gemm_halfw_tiled_f16_f16", "gemm_halfw_splitk_f16_f16")
            }
            ("f16", crate::dtype::Dtype::BF16) => {
                ("gemm_halfw_tiled_bf16_f16", "gemm_halfw_splitk_bf16_f16")
            }
            ("f16", _) => ("gemm_halfw_tiled_f32_f16", "gemm_halfw_splitk_f32_f16"),
            _ => unreachable!("gemm_halfw_nt: unknown weight suffix {b_suf}"),
        };
        let a_arg: KernA = match act {
            crate::dtype::Dtype::F16 => KernA::F16(self.cast_f16(a)?),
            crate::dtype::Dtype::BF16 => KernA::BF16(self.cast_bf16(a)?),
            _ => KernA::F32(a),
        };
        if m > 1 {
            // m>1: the tiled kernel — one block per (32 rows × 256 cols),
            // grid.z=16 splits k into (16·m, n) partials combined by
            // gemm_i8_reduce (deterministic fixed-order reduction).
            // NOTE: the mma.sync tensor-core path was removed after the
            // sm_120 investigation (2026-08-25): the ptxas miscompiles the
            // fragment loads (SASS: LDS.U16 at 0x4040 with 0x800 shared —
            // out-of-bounds reads), the wmma API is gone from CUDA 13, and
            // tcgen05 is datacenter-only (sm_100a). The f32-accumulating
            // tiled kernel is the production path — it beats cuBLAS on all
            // measured shapes (1.06–3.4×).
            let s16 = 16usize;
            let cpart = self.take_pooled(s16 * m * n)?;
            let f = self.function(tiled_name)?;
            let cfg = LaunchConfig {
                grid_dim: (grid_x as u32, m.div_ceil(32) as u32, 16),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut la = self.launcher(&f);
            match &a_arg {
                KernA::F32(t) => la.arg(t.as_cuda()),
                KernA::F16(sl) => la.arg(sl),
                KernA::BF16(sl) => la.arg(sl),
            };
            la.arg(b);
            la.arg(&cpart);
            la.arg(&m32);
            la.arg(&k32);
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            let used = Self::tiled_used_slices(k, 5);
            self.reduce_and_pool(cpart, c, m, n, used, 16 * m * n)?;
            self.pool_a_scratch(a_arg);
            return Ok(());
        }
        let nblk = k / 32;
        // Half kernel: power-of-two split list — the measured optimum
        // (w2: 160 blocks beats the 3040-block grid; 4 uint4 per k-block
        // already hides the latency).
        let s = [32usize, 16, 8, 4, 2, 1]
            .into_iter()
            .find(|&s| nblk.is_multiple_of(s))
            .unwrap_or(1);
        let cpart = self.take_pooled(s * m * n)?;
        let f = self.function(splitk_name)?;
        let cfg = LaunchConfig {
            grid_dim: ((grid_x * m) as u32, s as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        match &a_arg {
            KernA::F32(t) => la.arg(t.as_cuda()),
            KernA::F16(sl) => la.arg(sl),
            KernA::BF16(sl) => la.arg(sl),
        };
        la.arg(b);
        la.arg(&cpart);
        la.arg(&k32);
        la.arg(&n32);
        let s32 = s as i32;
        la.arg(&s32);
        la.arg(&m32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // Combine the S partials (stream-ordered after splitk).
        self.reduce_and_pool(cpart, c, m, n, s, s * m * n)?;
        self.pool_a_scratch(a_arg);
        Ok(())
    }

    /// cuBLAS GEMM (row-major semantics, see the two call sites). The handle
    /// is lazily created under the same mutex that serializes every call —
    /// cuBLAS handles are NOT thread-safe, and the TTS pool can drive GEMMs
    /// from several threads at once (generation + top-up).
    /// `CUDA_NO_CUBLAS=1` forces the naive PTX path (benchmarks, debug).
    /// `x`/`y` are passed in cuBLAS argument order (first/second matrix).
    fn gemm_cublas(
        &self,
        cfg: GemmConfig<f32>,
        x: &Tensor,
        y: &Tensor,
        c: &Tensor,
    ) -> Result<bool, BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Ok(false);
        }
        // Reject aliased operands BEFORE creating the &mut below: C = A·B with
        // C sharing storage with A or B is not a valid GEMM, and the aliased
        // mutable reference would be undefined behaviour.
        if c.shares_buffer_with(x) || c.shares_buffer_with(y) {
            return Err(BackendError::Shape(
                "gemm: output buffer aliases an input; use a distinct output tensor".into(),
            ));
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    eprintln!(
                        "[cuda] cuBLAS unavailable, GEMM falls back to naive PTX kernel: {e}"
                    );
                    return Ok(false);
                }
            }
        }
        // J2/C8: the handle MUST stay locked for the GEMM — cuBLAS handles
        // are not thread-safe. The old code cloned the Arc, dropped the
        // guard and called gemm() unlocked: the TTS top-up thread and the
        // generation thread raced the same handle (silent corruption under
        // concurrent calls). Serializing here is correct; per-thread handles
        // are the future optimization.
        let blas = guard.as_ref().unwrap();
        unsafe { blas.gemm(cfg, x.as_cuda(), y.as_cuda(), c.as_cuda_mut()) }
            .map_err(|e| map_err(format!("cublasSgemm: {e}")))?;
        Ok(true)
    }

    fn wrap_pooled(&self, slice: CudaSlice<f32>) -> Arc<CudaBuffer> {
        Arc::new(CudaBuffer {
            slice: Some(slice),
            pool: Some(self.pool.clone()),
        })
    }

    /// Префилл-внимание на f16-тензорных ядрах: score = Q·Kᵀ (gemm_ex),
    /// softmax+маска (ядро), out = P·V (gemm_ex). Материализует score
    /// (tq×tkv) — под чанки ≤ 2048 это дешевле тайлового FMA-ядра.
    /// `false` — не взялись (нет cuBLAS, бюджет буфера, не тот формат).
    #[allow(clippy::too_many_arguments)]
    fn attn_prefill_blas(
        &self,
        q: &Tensor,
        k16: &cudarc::driver::CudaSlice<half::f16>,
        v16: &cudarc::driver::CudaSlice<half::f16>,
        mask: Option<&Tensor>,
        y: &Tensor,
        tq: usize,
        tkv: usize,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<bool, BackendError> {
        if crate::flags::cuda_no_cublas() || crate::flags::cuda_no_attn_blas() {
            return Ok(false);
        }
        // Ведущие размерности cuBLAS для 16/32-бит должны быть кратны 8/4 —
        // выравниваем tkv (значимых столбцов остаётся tkv, k-размерность не
        // меняется, поэтому математика та же).
        let tkv_pad = (tkv + 7) & !7usize;
        let rows_pad = tq * tkv_pad;
        // score f32 + вероятности f16: бюджет 512 МБ, длинный контекст
        // уходит тайловому ядру.
        if rows_pad.saturating_mul(6) > 512 * 1024 * 1024 {
            return Ok(false);
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(_) => return Ok(false),
            }
        }
        let blas = guard.as_ref().expect("cuBLAS инициализирован").clone();
        let q16_len = tq * n_heads * hd;
        let need_f16 = q16_len + rows_pad;
        let need_f32 = rows_pad;
        let mut f16s = lock_poison_resilient(&self.attn_f16);
        if !f16s.as_ref().is_some_and(|s| s.len() >= need_f16) {
            *f16s = Some(unsafe { self.stream.alloc::<half::f16>(need_f16) }.map_err(map_err)?);
        }
        let mut f32s = lock_poison_resilient(&self.attn_f32);
        if !f32s.as_ref().is_some_and(|s| s.len() >= need_f32) {
            *f32s = Some(unsafe { self.stream.alloc::<f32>(need_f32) }.map_err(map_err)?);
        }
        let f16buf = f16s.as_mut().expect("f16 скретч");
        let f32buf = f32s.as_mut().expect("f32 скретч");
        // Q → f16 в начало f16-скретча (один раз на все головы).
        {
            let f = self.function("cast_f32_f16")?;
            let cfg = LaunchConfig::for_num_elems(q16_len as u32);
            let mut la = self.launcher(&f);
            la.arg(q.as_cuda());
            la.arg(&mut *f16buf);
            let n32 = q16_len as i32;
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        }
        use cudarc::driver::DevicePtr;
        // Указатели берём и сразу отпускаем guard'ы: работа идёт на том же
        // потоке, буферы живут в скретче до конца вызова.
        let f16_base = {
            let (p, _g) = f16buf.device_ptr(&self.stream);
            p
        };
        let f32_base = {
            let (p, _g) = f32buf.device_ptr(&self.stream);
            p
        };
        let k_base = {
            let (p, _g) = k16.device_ptr(&self.stream);
            p
        };
        let v_base = {
            let (p, _g) = v16.device_ptr(&self.stream);
            p
        };
        // Выход голов писать прямо в y (см. шаг 3 ниже) — берём его базу.
        let y_base = {
            let (p, _g) =
                cudarc::driver::DevicePtrMut::device_ptr_mut(y.as_cuda_mut(), &self.stream);
            p
        };
        let q_stride = q.shape()[2] as i32;
        let kv_stride = (kv_heads * hd) as i32;
        let q16_off = q16_len as u64 * 2;
        let (tq32, tkv32, hd32) = (tq as i32, tkv as i32, hd as i32);
        let tkvpad32 = tkv_pad as i32;
        let (nh32, nkv32) = (n_heads as i32, kv_heads as i32);
        let has_mask = if mask.is_some() { 1i32 } else { 0i32 };
        let (mslice, _) = match mask {
            Some(m) => (m.as_cuda(), ()),
            None => (q.as_cuda(), ()),
        };
        // Маска — в f32-буфере? Нет: отдельный тензор, берём срез как есть.
        for h in 0..n_heads {
            let g = h / (n_heads / kv_heads);
            // 1) score[tq, tkv] = Q_h · K_gᵀ · 1/√hd (col-major: m=tkv, n=tq, k=hd)
            let scale = 1.0f32 / (hd as f32).sqrt();
            self.gemm_ex_f16(
                &blas,
                k_base + (g * hd * 2) as u64,
                kv_stride,
                f16_base + (h * hd * 2) as u64,
                q_stride,
                f32_base,
                tkvpad32,
                tkv32,
                tq32,
                hd32,
                scale,
                true,
                false,
            )?;
            // 2) softmax + маска → вероятности f16
            {
                let f = self.function("attn_softmax_mask_f16")?;
                let cfg = LaunchConfig {
                    grid_dim: (tq as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 256 * 4,
                };
                let sc_off = 0i64;
                // p_off — смещение вероятностей в f16-буфере В ЭЛЕМЕНТАХ
                // (q16 занимает q16_len элементов).
                let p_off = q16_len as i64;
                let stride32 = tkvpad32;
                let mut la = self.launcher(&f);
                la.arg(&*f32buf);
                la.arg(mslice);
                la.arg(&mut *f16buf);
                la.arg(&tkv32);
                la.arg(&has_mask);
                la.arg(&sc_off);
                la.arg(&p_off);
                la.arg(&stride32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            // 3) out[q, d] = Σ_k P[q,k]·V[k,d] — пишем СРАЗУ в срез y головы h:
            // y row-major [tq][q_stride], значит col-major C (hd, tq) с
            // ldc = q_stride и базой y + h·hd — ровно раскладка y. Копия
            // выхода головы отдельным ядром больше не нужна.
            self.gemm_ex_f16(
                &blas,
                v_base + (g * hd * 2) as u64,
                kv_stride,
                f16_base + q16_off,
                tkvpad32,
                y_base + (h * hd * 4) as u64,
                q_stride,
                hd32,
                tq32,
                tkv32,
                1.0,
                false,
                false,
            )?;
        }
        let _ = (nh32, nkv32);
        Ok(true)
    }

    /// Массив device-указателей на тензоры (один clone_htod) — форма
    /// передачи стейтов слотов в bulk-ядра без переделки владельца.
    fn ptr_array(&self, ts: &[&Tensor]) -> Result<cudarc::driver::CudaSlice<u64>, BackendError> {
        let mut ptrs = Vec::with_capacity(ts.len());
        for t in ts {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(t.as_cuda(), &self.stream);
            ptrs.push(p);
        }
        self.stream.clone_htod(&ptrs).map_err(map_err)
    }

    /// Bulk-fused GDN (conv → silu → split → l2norm) на B строк: состояние
    /// свёртки стопкой [b, c, K-1], один запуск на все строки. Снимает
    /// по-слотовые мелкие запуски, которые при B=2 съедали 164 мс из 170 мс
    /// пакетного шага (docs/plugin-platform-plan.md, раздел bulk-пакета).
    pub fn gdn_conv_silu_rows(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
        rows: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let c = w.shape()[0];
        let k = w.shape()[1];
        let y = self.zeros(vec![rows, c])?;
        let ns = self.zeros(vec![rows, c, k - 1])?;
        let f = self.function("gdn_conv_silu_rows_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (c.div_ceil(256) as u32, 1, rows as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (c32, k32) = (c as i32, k as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(ns.as_cuda_mut());
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok((y, ns))
    }

    /// Bulk delta-rule GDN: B слотов за ОДИН запуск (`grid.z` = слот).
    /// Вход — пакетный QKV [b, T, cq] (q/k/v срезами по смещениям), стейты
    /// слотов — массив указателей (у слотов свои тензоры). Пишет прямо в
    /// `out` [1, b, inner] со шагом `out_stride` — лишней копии нет.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_delta_rule_slots(
        &self,
        qkv: &Tensor,
        q_off: usize,
        k_off: usize,
        v_off: usize,
        in_stride: usize,
        gate: &Tensor,
        beta: &Tensor,
        states: &cudarc::driver::CudaSlice<u64>,
        out: &Tensor,
        out_stride: usize,
        slots: usize,
        t: usize,
        hk: usize,
        hv: usize,
    ) -> Result<(), BackendError> {
        if hv == 0 || t == 0 || slots == 0 {
            return Err(BackendError::Shape(format!(
                "gdn_delta_rule_slots: пустые размерности (slots={slots} t={t} hv={hv})"
            )));
        }
        let f = self.function("gdn_delta_rule_slots_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (8, hv as u32, slots as u32),
            block_dim: (32, 16, 1),
            shared_mem_bytes: 0,
        };
        let (qo, ko, vo) = (q_off as i32, k_off as i32, v_off as i32);
        let (is, os) = (in_stride as i32, out_stride as i32);
        let (t32, hk32, hv32) = (t as i32, hk as i32, hv as i32);
        let mut la = self.launcher(&f);
        la.arg(qkv.as_cuda());
        la.arg(&qo);
        la.arg(&ko);
        la.arg(&vo);
        la.arg(&is);
        la.arg(gate.as_cuda());
        la.arg(beta.as_cuda());
        la.arg(out.as_cuda_mut());
        la.arg(&os);
        la.arg(states);
        la.arg(&t32);
        la.arg(&hk32);
        la.arg(&hv32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    /// Bulk-свёртка GDN: B строк за ОДИН запуск, состояние свёртки каждого
    /// слота сдвигается НА МЕСТЕ (массив указателей). x [b, c] — строка
    /// пакета, y [b, c] — conv+silu без нормировки.
    pub fn gdn_conv_silu_slots(
        &self,
        x: &Tensor,
        w: &Tensor,
        states: &cudarc::driver::CudaSlice<u64>,
        y: &Tensor,
        rows: usize,
        c: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 || c == 0 || k < 2 {
            return Err(BackendError::Shape(format!(
                "gdn_conv_silu_slots: размерности (rows={rows} c={c} k={k})"
            )));
        }
        let f = self.function("gdn_conv_silu_slots_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (c.div_ceil(256) as u32, 1, rows as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (c32, k32) = (c as i32, k as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(states);
        la.arg(y.as_cuda_mut());
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    /// L2-нормировка по отрезкам длины `hd` в каждой из `rows` строк шага
    /// `stride` (x и y могут совпадать — элемент читается до записи).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_l2norm_rows(
        &self,
        x: &Tensor,
        y: &Tensor,
        rows: usize,
        hd: usize,
        segs: usize,
        stride: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if rows == 0 || hd == 0 || segs == 0 {
            return Err(BackendError::Shape(format!(
                "gdn_l2norm_rows: размерности (rows={rows} hd={hd} segs={segs})"
            )));
        }
        let f = self.function("gdn_l2norm_rows_f32")?;
        let block = hd.next_power_of_two().clamp(32, 256);
        let cfg = LaunchConfig {
            grid_dim: (segs as u32, rows as u32, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block * 4) as u32,
        };
        let (hd32, sg32, st32) = (hd as i32, segs as i32, stride as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(&hd32);
        la.arg(&sg32);
        la.arg(&st32);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    /// cuBLAS gemm_ex: C[m,n] = alpha·op(A)·op(B), A/B в f16, C в f32.
    #[allow(clippy::too_many_arguments)]
    fn gemm_ex_f16(
        &self,
        blas: &CudaBlas,
        aptr: u64,
        lda: i32,
        bptr: u64,
        ldb: i32,
        cptr: u64,
        ldc: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        transa_t: bool,
        transb_t: bool,
    ) -> Result<(), BackendError> {
        let beta = 0.0f32;
        unsafe {
            cudarc::cublas::result::gemm_ex(
                *blas.handle(),
                if transa_t {
                    cublasOperation_t::CUBLAS_OP_T
                } else {
                    cublasOperation_t::CUBLAS_OP_N
                },
                if transb_t {
                    cublasOperation_t::CUBLAS_OP_T
                } else {
                    cublasOperation_t::CUBLAS_OP_N
                },
                m,
                n,
                k,
                &alpha as *const f32 as *const std::ffi::c_void,
                aptr as *const std::ffi::c_void,
                cudarc::cublas::sys::cudaDataType_t::CUDA_R_16F,
                lda,
                bptr as *const std::ffi::c_void,
                cudarc::cublas::sys::cudaDataType_t::CUDA_R_16F,
                ldb,
                &beta as *const f32 as *const std::ffi::c_void,
                cptr as *mut std::ffi::c_void,
                cudarc::cublas::sys::cudaDataType_t::CUDA_R_32F,
                ldc,
                cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )
        }
        .map_err(|e| BackendError::native(format!("cublas gemm_ex f16: {e}")))
    }

    /// Prefill-GEMM на bf16-тензорных ядрах: вес раскладывается в плотный
    /// bf16 (`dequant_<name>_bf16`), активации кастуются в bf16, счёт —
    /// cuBLAS `gemm_ex` (16F×16F → 32F accumulate). На больших m это в разы
    /// быстрее FMA-ядер: у 27B prefill-FMA упирался в ~25 TFLOPS.
    /// `false` — cuBLAS недоступен или пришёл не тот формат: вызывающий
    /// идёт прежним путём.
    fn gemm_packed_bf16(
        &self,
        src: PackedBf16Src<'_>,
        a: &Tensor,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<bool, BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Ok(false);
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    eprintln!("[cuda] cuBLAS недоступен, bf16-GEMM не применяется: {e}");
                    return Ok(false);
                }
            }
        }
        let blas = guard.as_ref().expect("cuBLAS инициализирован выше").clone();

        // Раскладка веса в плотный bf16 (n×k). Буфер — один растущий скретч.
        {
            let mut slot = lock_poison_resilient(&self.bf16_scratch);
            if !slot.as_ref().is_some_and(|s| s.len() >= n * k) {
                *slot = Some(unsafe { self.stream.alloc::<half::bf16>(n * k) }.map_err(map_err)?);
            }
            let w = slot.as_mut().expect("скретч выделен выше");
            let (fname, has_scale): (&'static str, Option<&cudarc::driver::CudaSlice<f32>>) =
                match &src {
                    PackedBf16Src::K { name, .. } => (
                        if *name == "gemm_q6k" {
                            "dequant_q6k_bf16"
                        } else {
                            "dequant_q4kc_bf16"
                        },
                        None,
                    ),
                    PackedBf16Src::I8 { wscale, .. } => ("dequant_q8k_bf16", Some(wscale)),
                };
            let f = self.function(fname)?;
            let cfg = LaunchConfig::for_num_elems((n * k) as u32);
            let (n32, k32) = (n as i32, k as i32);
            let mut la = self.launcher(&f);
            match &src {
                PackedBf16Src::K { bpack, .. } => la.arg(*bpack),
                PackedBf16Src::I8 { data, .. } => la.arg(*data),
            };
            if let Some(ws) = has_scale {
                la.arg(ws);
            }
            la.arg(&mut *w);
            la.arg(&n32);
            la.arg(&k32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;

            let a_bf = self.cast_bf16(a)?;
            let alpha = 1.0f32;
            let beta = 0.0f32;
            use cudarc::driver::{DevicePtr, DevicePtrMut};
            // Указатели и вызов — в отдельном блоке: guard'ы SyncOnDrop
            // держат заём на буферы, а a_bf после GEMM возвращается в пул.
            let res = {
                let (wptr, _w_guard) = w.device_ptr(&self.stream);
                let (aptr, _a_guard) = a_bf.device_ptr(&self.stream);
                let c_slice = c.as_cuda_mut();
                let (cptr, _c_guard) = c_slice.device_ptr_mut(&self.stream);
                unsafe {
                    cudarc::cublas::result::gemm_ex(
                        *blas.handle(),
                        cublasOperation_t::CUBLAS_OP_T,
                        cublasOperation_t::CUBLAS_OP_N,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const f32 as *const std::ffi::c_void,
                        wptr as *const std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                        k as i32,
                        aptr as *const std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                        k as i32,
                        &beta as *const f32 as *const std::ffi::c_void,
                        cptr as *mut std::ffi::c_void,
                        cudarc::cublas::sys::cudaDataType_t::CUDA_R_32F,
                        n as i32,
                        cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                        cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                    )
                }
            };
            self.pool_a_scratch(KernA::BF16(a_bf));
            res.map_err(|e| BackendError::native(format!("cublas gemm_ex bf16: {e}")))?;
        }
        Ok(true)
    }

    /// Block until all queued work on the backend stream completes.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        self.stream.synchronize().map_err(map_err)
    }

    fn take_pooled(&self, n: usize) -> Result<CudaSlice<f32>, BackendError> {
        let mut pool = lock_poison_resilient(&self.pool);
        if let Some(bucket) = pool.get_mut(&n)
            && let Some(s) = bucket.pop()
        {
            POOL_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(s);
        }
        POOL_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("QWEN35_POOL_STATS").is_some() {
            let m = POOL_MISSES.load(std::sync::atomic::Ordering::Relaxed);
            if m.is_multiple_of(256) {
                let h = POOL_HITS.load(std::sync::atomic::Ordering::Relaxed);
                eprintln!("POOL: промахов {m} из {} ({} элементов)", h + m, n);
            }
        }
        self.stream.alloc_zeros::<f32>(n).map_err(map_err)
    }

    /// Единственная точка создания launcher'а: считает запуски кернелов
    /// (норма ≤8 на посещение из ревью О5) и отдаёт builder стрима.
    fn launcher<'a>(&'a self, f: &'a CudaFunction) -> cudarc::driver::LaunchArgs<'a> {
        self.launches
            .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        self.stream.launch_builder(f)
    }

    /// Сколько кернелов запущено с последнего сброса (все опы бэкенда).
    pub fn launch_count(&self) -> u64 {
        self.launches.load(std::sync::atomic::Ordering::Relaxed)
    }

    /// Сбросить счётчик — замер «ядер на посещение»: reset → один вызов
    /// forward-опа/посещения → launch_count.
    pub fn reset_launch_count(&self) {
        self.launches.store(0, std::sync::atomic::Ordering::Relaxed);
    }

    fn function(&self, name: &'static str) -> Result<CudaFunction, BackendError> {
        let mut cache = lock_poison_resilient(&self.functions);
        if let Some(f) = cache.get(name) {
            return Ok(f.clone());
        }
        let f = self.module.load_function(name).map_err(map_err)?;
        cache.insert(name, f.clone());
        Ok(f)
    }

    /// One-shot elementwise (in-place safe: `out` may alias `x`).
    fn elementwise(
        &self,
        op: ElemOp,
        x: &Tensor,
        y: Option<&Tensor>,
        out: &Tensor,
        c: f32,
    ) -> Result<(), BackendError> {
        let n = x.numel();
        // Length guards: the kernel indexes `x[i]`, `y[i]` and writes `out[i]`
        // for i in 0..n, but `n` is taken from `x` alone. A short `out` (or a
        // short `y`) therefore produced a device out-of-bounds write/read —
        // reachable through the safe public API, e.g. scale(&x[4096], &out[1]).
        // Sizes must agree exactly; aliasing `out` with `x` stays allowed.
        if out.numel() != n {
            return Err(BackendError::Shape(format!(
                "elementwise: output has {} elements, input has {n}",
                out.numel()
            )));
        }
        if let Some(y) = y
            && y.numel() != n
        {
            return Err(BackendError::Shape(format!(
                "elementwise: second operand has {} elements, first has {n}",
                y.numel()
            )));
        }
        let xd = x.as_cuda();
        let yd = y.map(|t| t.as_cuda()).unwrap_or(xd);
        let od = out.as_cuda();
        let n32 = n as i32;
        let opc = op as i32;
        let f = self.function("elementwise_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(xd);
        la.arg(yd);
        la.arg(od);
        la.arg(&n32);
        la.arg(&opc);
        la.arg(&c);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
}

impl Backend for CudaBackend {
    fn set_activation_dtype(&self, d: crate::dtype::Dtype) -> Result<(), BackendError> {
        self.activation.store(
            match d {
                crate::dtype::Dtype::F16 => 1,
                crate::dtype::Dtype::BF16 => 2,
                _ => 0,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(())
    }

    fn zeros(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let mut s = self.take_pooled(n)?;
        self.stream.memset_zeros(&mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }

    fn from_cpu_f32(&self, data: &[f32], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_f32: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        let mut s = self.take_pooled(n)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }

    /// N (iter-10): GGUF Q6_K/Q4_K tensors now upload PACKED (kb-major, one
    /// host-side block transpose — no dequant) and run through the fused
    /// dequant-in-kernel GEMMs instead of the trait default (dequant→f32:
    /// 32 B/weight VRAM and DRAM traffic vs 6.56/4.5 bits — ~5-7x). Q4_0 and
    /// Q8_0 keep the f32 path (the speech-dialect pairing / scale-format
    /// mismatches would silently misdecode; documented).
    fn from_quantized(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        let blk_bytes = match format {
            // IQ-форматы: экспертный gemv Inkling читает байты напрямую
            // (деквант в ядре), в f32 не разворачиваются.
            crate::dtype::WeightFormat::Iq3S | crate::dtype::WeightFormat::Iq4Nl => {
                let bytes: Vec<u8> = data.to_vec();
                let slice = self
                    .stream
                    .clone_htod(&bytes)
                    .map_err(|e| BackendError::Kernel(format!("from_quantized IQ: {e}")))?;
                return Ok(if matches!(format, crate::dtype::WeightFormat::Iq3S) {
                    Tensor::from_cuda_iq3s(slice, shape)
                } else {
                    Tensor::from_cuda_iq4nl(slice, shape)
                });
            }
            // Универсальный упакованный путь: любой 3/4/5/6-битный формат с
            // кодом `deq_elem` грузится БАЙТАМИ (не в f32: 32 бита/вес вместо
            // 3–4). Специализированные ниже (Q4_K/Q6_K/Q8_0/IQ3_S/IQ4_NL)
            // остаются на своих быстрых ядрах.
            f if f.quant_fmt_code().is_some()
                && !matches!(
                    f,
                    crate::dtype::WeightFormat::Plain(_)
                        | crate::dtype::WeightFormat::Q8_0
                        | crate::dtype::WeightFormat::Iq3S
                        | crate::dtype::WeightFormat::Iq4Nl
                        | crate::dtype::WeightFormat::Q4_K
                        | crate::dtype::WeightFormat::Q6_K
                ) =>
            {
                let fmt = f.quant_fmt_code().expect("checked above");
                let cols: usize = shape[1..].iter().product();
                let row_bytes = f.row_bytes(cols);
                let rows = shape[0];
                if data.len() != rows * row_bytes {
                    return Err(BackendError::Shape(format!(
                        "from_quantized {f:?}: {} байт для {rows}×{cols} (ждали {})",
                        data.len(),
                        rows * row_bytes
                    )));
                }
                let bytes: Vec<u8> = data.to_vec();
                let slice = self
                    .stream
                    .clone_htod(&bytes)
                    .map_err(|e| BackendError::Kernel(format!("from_quantized packed: {e}")))?;
                return Ok(Tensor::from_cuda_packed(slice, fmt, row_bytes, shape));
            }
            crate::dtype::WeightFormat::Q6_K => 210usize,
            crate::dtype::WeightFormat::Q4_K => 144usize,
            // GGUF Q8_0: 34 Б/32 (f16 scale + коды) → int8-ядро (коды + f32
            // scale). Раньше падал в f32-fallback: 4 байта/вес ломали
            // загрузку 27B Q4_K_M (7.2 ГБ Q8_0 → 28.6 ГБ VRAM, CUDA OOM).
            crate::dtype::WeightFormat::Q8_0 => {
                // 2D GEMM-веса: kb-major раскладка int8-ядра.
                if shape.len() == 2 {
                    let (rows, cols) = (shape[0], shape[1]);
                    if let Some((codes, scales)) = crate::weights_map::q8_0_to_i8(data, rows, cols)
                    {
                        return self.from_cpu_i8(&codes, &scales, shape);
                    }
                }
                let tmp = crate::weights_map::WeightTensor {
                    name: "q".into(),
                    shape: shape.iter().map(|&d| d as u64).collect(),
                    format,
                    offset: 0,
                    data,
                };
                let f = crate::weights_map::dequant_f32(&tmp);
                return self.from_cpu_f32(&f, shape);
            }
            _ => {
                // Fall back to the reference path (dequant → f32).
                let tmp = crate::weights_map::WeightTensor {
                    name: "q".into(),
                    shape: shape.iter().map(|&d| d as u64).collect(),
                    format,
                    offset: 0,
                    data,
                };
                if matches!(
                    format,
                    crate::dtype::WeightFormat::Int4 | crate::dtype::WeightFormat::Nf4
                ) {
                    return Err(BackendError::UnsupportedFormat(format!(
                        "from_quantized: {format:?} dequant not implemented"
                    )));
                }
                let f = crate::weights_map::dequant_f32(&tmp);
                return self.from_cpu_f32(&f, shape);
            }
        };
        // 2D GEMM weights (incl. fused qkv/w13 — the concatenated sub-tensors
        // are row-major over the fused rows, so a single transpose holds).
        if shape.len() != 2 {
            return Err(BackendError::Shape(format!(
                "from_quantized packed: shape {shape:?} must be 2D"
            )));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if cols % 256 != 0 {
            // Not super-block aligned — dequant fallback.
            let tmp = crate::weights_map::WeightTensor {
                name: "q".into(),
                shape: shape.iter().map(|&d| d as u64).collect(),
                format,
                offset: 0,
                data,
            };
            let f = crate::weights_map::dequant_f32(&tmp);
            return self.from_cpu_f32(&f, shape);
        }
        let nsuper = cols / 256;
        let expect = rows * nsuper * blk_bytes;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_quantized: {} bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        // GGUF row-major super-blocks (r·nsuper + kb) → kb-major
        // (kb·rows + r) — the packed kernels' layout.
        let mut kb_major = vec![0u8; data.len()];
        for r in 0..rows {
            for kb in 0..nsuper {
                let src = (r * nsuper + kb) * blk_bytes;
                let dst = (kb * rows + r) * blk_bytes;
                kb_major[dst..dst + blk_bytes].copy_from_slice(&data[src..src + blk_bytes]);
            }
        }
        match format {
            crate::dtype::WeightFormat::Q6_K => self.from_cpu_q6k(&kb_major, shape),
            crate::dtype::WeightFormat::Q4_K => self.from_cpu_q4kc(&kb_major, shape),
            _ => unreachable!(),
        }
    }

    /// Квантованный тензор СЫРЫМИ row-major байтами (`CudaPacked`).
    ///
    /// Нужен там, где строки читаются по одной: gather эмбеддингов
    /// (`embedding_quant`). Обычный `from_quantized` для Q4_K/Q6_K/Q8_0
    /// перекладывает суперблоки в kb-major под GEMM — построчный доступ
    /// после этого неверен.
    fn from_quantized_rowmajor(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        let fmt = match format {
            crate::dtype::WeightFormat::Plain(_) => {
                return self.from_quantized(data, shape, format);
            }
            crate::dtype::WeightFormat::Nvfp4Rg16 => {
                // У формата ДВЕ плоскости в строке: gather по строкам — своё
                // ядро (появится с MoE-путём), в общий deq_elem он не влезает.
                return Err(BackendError::UnsupportedFormat(
                    "from_quantized_rowmajor: nvfp4_rg16 — плоскостной формат, нужен отдельный gather"
                        .into(),
                ));
            }
            f => f.quant_fmt_code().ok_or_else(|| {
                BackendError::UnsupportedFormat(format!(
                    "from_quantized_rowmajor: {f:?} без кода deq_elem"
                ))
            })?,
        };
        if shape.len() < 2 {
            return Err(BackendError::Shape(format!(
                "from_quantized_rowmajor: форма {shape:?} не матрица"
            )));
        }
        let cols: usize = shape[1..].iter().product();
        let row_bytes = format.row_bytes(cols);
        let rows: usize = shape[0];
        if data.len() != rows * row_bytes {
            return Err(BackendError::Shape(format!(
                "from_quantized_rowmajor {format:?}: {} байт для {rows}×{cols} (ждали {})",
                data.len(),
                rows * row_bytes
            )));
        }
        let slice = self
            .stream
            .clone_htod(data)
            .map_err(|e| BackendError::Kernel(format!("from_quantized_rowmajor: {e}")))?;
        Ok(Tensor::from_cuda_packed(slice, fmt, row_bytes, shape))
    }

    fn from_cpu_f16(&self, data: &[half::f16], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_f16: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        // Half WEIGHTS are stored kb-major — block (kb, col) = 32 contiguous
        // halves at (kb·rows + col)·32, the same packing as the int8 path:
        // 4 neighbouring columns share one 128 B L1 line per k-block, while
        // row-major pulls a separate line per column (measured 30-50% DRAM/
        // L2 efficiency on the big lmh/w12 forms vs 85%+ kb-major).
        // Non-2D tensors and k%32!=0 shapes (biases, non-GEMM uses) stay
        // raw row-major — consumers must agree on the layout.
        let packed: std::borrow::Cow<[half::f16]> =
            if shape.len() == 2 && n > 0 && shape[1].is_multiple_of(32) {
                let (rows, per) = (shape[0], shape[1]);
                let nblk = per / 32;
                let mut p = vec![half::f16::default(); n];
                for r in 0..rows {
                    for b in 0..nblk {
                        for j in 0..32 {
                            p[(b * rows + r) * 32 + j] = data[r * per + b * 32 + j];
                        }
                    }
                }
                std::borrow::Cow::Owned(p)
            } else {
                std::borrow::Cow::Borrowed(data)
            };
        let mut s = unsafe { self.stream.alloc::<half::f16>(n) }.map_err(map_err)?;
        self.stream
            .memcpy_htod(packed.as_ref(), &mut s)
            .map_err(map_err)?;
        Ok(Tensor::from_cuda_f16(s, shape))
    }

    fn from_cpu_bf16(
        &self,
        data: &[half::bf16],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_bf16: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        let packed: std::borrow::Cow<[half::bf16]> =
            if shape.len() == 2 && n > 0 && shape[1].is_multiple_of(32) {
                let (rows, per) = (shape[0], shape[1]);
                let nblk = per / 32;
                let mut p = vec![half::bf16::default(); n];
                for r in 0..rows {
                    for b in 0..nblk {
                        for j in 0..32 {
                            p[(b * rows + r) * 32 + j] = data[r * per + b * 32 + j];
                        }
                    }
                }
                std::borrow::Cow::Owned(p)
            } else {
                std::borrow::Cow::Borrowed(data)
            };
        let mut s = unsafe { self.stream.alloc::<half::bf16>(n) }.map_err(map_err)?;
        self.stream
            .memcpy_htod(packed.as_ref(), &mut s)
            .map_err(map_err)?;
        Ok(Tensor::from_cuda_bf16(s, shape))
    }

    fn from_cpu_packed(
        &self,
        data: &[u8],
        fmt: u32,
        row_bytes: usize,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let rows = shape[0];
        let cols: usize = shape[1..].iter().product();
        if row_bytes == 0 || cols == 0 {
            return Err(BackendError::Shape(format!(
                "from_cpu_packed: shape {shape:?}, row_bytes {row_bytes}"
            )));
        }
        let expect = rows * row_bytes;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_packed: {} байт для {rows} строк по {row_bytes} (ждали {expect})",
                data.len()
            )));
        }
        let bytes: Vec<u8> = data.to_vec();
        let slice = self
            .stream
            .clone_htod(&bytes)
            .map_err(|e| BackendError::Kernel(format!("from_cpu_packed: {e}")))?;
        Ok(Tensor::from_cuda_packed(slice, fmt, row_bytes, shape))
    }

    fn from_cpu_i8(
        &self,
        data: &[i8],
        scale: &[f32],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<i8>(n) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        let mut sc = unsafe { self.stream.alloc::<f32>(scale.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(scale, &mut sc).map_err(map_err)?;
        Ok(Tensor::from_cuda_i8(s, sc, shape))
    }

    fn from_cpu_q6k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q6k: per-dim {per} not a multiple of 256 (Q6_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 210;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q6k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q6k(s, shape))
    }

    fn from_cpu_q4k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(32) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4k: per-dim {per} not a multiple of 32 (Q4_0 blocks)"
            )));
        }
        let expect = shape[0] * (per / 32) * 18;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q4k(s, shape))
    }

    fn from_cpu_q4kc(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4kc: per-dim {per} not a multiple of 256 (Q4_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 144;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4kc: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q4kc(s, shape))
    }

    fn from_cpu_q5k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q5k: per-dim {per} not a multiple of 256 (Q5_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 176;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q5k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q5k(s, shape))
    }

    fn from_cpu_q3k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q3k: per-dim {per} not a multiple of 256 (Q3_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 110;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q3k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q3k(s, shape))
    }

    /// fp16 storage download (f16 KV caches, half weights). Signed-off
    /// counterpart of `to_cpu_f32`: the roll/parity diagnostics download KV in
    /// its storage dtype instead of widening, so a real f16 cache can be
    /// compared bit-for-bit with the reference.
    fn to_cpu_f16(&self, t: &Tensor) -> Result<Vec<half::f16>, BackendError> {
        if let crate::backend::TensorInner::CudaF16(b) = &t.inner {
            return self.stream.clone_dtoh(b).map_err(map_err);
        }
        let f = self.to_cpu_f32(t)?;
        Ok(f.into_iter().map(half::f16::from_f32).collect())
    }

    fn to_cpu_f32(&self, t: &Tensor) -> Result<Vec<f32>, BackendError> {
        // Half-precision storage (f16/bf16 KV, fp16 weights) downloads the
        // raw bits and widens on the CPU — same result as a device-side cast.
        // Half weights are kb-major (from_cpu_*) — un-packed back to the
        // standard row-major layout here. q8_0 (CudaI8) dequantizes with
        // its per-32-block scales.
        match &t.inner {
            // Универсальные упакованные веса лежат СТРОКАМИ (row-major) —
            // ровно как в GGUF, поэтому деквант делаем host-функцией.
            crate::backend::TensorInner::CudaPacked(w) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(&w.data).map_err(map_err)?;
                let fmt =
                    crate::dtype::WeightFormat::from_quant_fmt_code(w.fmt).ok_or_else(|| {
                        BackendError::UnsupportedFormat(format!(
                            "to_cpu_f32: неизвестный код формата {}",
                            w.fmt
                        ))
                    })?;
                let rows = t.shape()[0];
                let cols = t.shape()[1..].iter().product::<usize>();
                let wt = crate::weights_map::WeightTensor {
                    name: "packed".into(),
                    shape: vec![rows as u64, cols as u64],
                    format: fmt,
                    offset: 0,
                    data: &raw,
                };
                Ok(crate::weights_map::dequant_f32(&wt))
            }
            crate::backend::TensorInner::CudaF16(b) => {
                let raw: Vec<half::f16> = self.stream.clone_dtoh(b).map_err(map_err)?;
                let shape = t.shape();
                if shape.len() == 2 && !raw.is_empty() && shape[1].is_multiple_of(32) {
                    let (rows, per) = (shape[0], shape[1]);
                    let nblk = per / 32;
                    let mut out = vec![0f32; raw.len()];
                    for r in 0..rows {
                        for b in 0..nblk {
                            for j in 0..32 {
                                out[r * per + b * 32 + j] = f32::from(raw[(b * rows + r) * 32 + j]);
                            }
                        }
                    }
                    Ok(out)
                } else {
                    Ok(raw.into_iter().map(f32::from).collect())
                }
            }
            crate::backend::TensorInner::CudaBF16(b) => {
                let raw: Vec<half::bf16> = self.stream.clone_dtoh(b).map_err(map_err)?;
                let shape = t.shape();
                if shape.len() == 2 && !raw.is_empty() && shape[1].is_multiple_of(32) {
                    let (rows, per) = (shape[0], shape[1]);
                    let nblk = per / 32;
                    let mut out = vec![0f32; raw.len()];
                    for r in 0..rows {
                        for b in 0..nblk {
                            for j in 0..32 {
                                out[r * per + b * 32 + j] = f32::from(raw[(b * rows + r) * 32 + j]);
                            }
                        }
                    }
                    Ok(out)
                } else {
                    Ok(raw.into_iter().map(f32::from).collect())
                }
            }
            crate::backend::TensorInner::CudaI8 { data, scale } => {
                let raw: Vec<i8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let sc: Vec<f32> = self.stream.clone_dtoh(scale).map_err(map_err)?;
                // kb-major packing: block (kb, col) = 32 i8 at
                // (kb·rows + col)·32, scale at (kb·rows + col).
                let rows = t.shape()[0];
                let per: usize = t.shape()[1..].iter().product();
                let nblk = per / 32;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for b in 0..nblk {
                        let s = sc[b * rows + r];
                        let blk = &raw[(b * rows + r) * 32..(b * rows + r + 1) * 32];
                        for j in 0..32 {
                            out[r * per + b * 32 + j] = f32::from(blk[j]) * s;
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ6K(data) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsuper = per / 256;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsuper {
                        // kb-major: block (sb, r) at (sb·rows + r)·210.
                        let blk = &raw[(sb * rows + r) * 210..(sb * rows + r + 1) * 210];
                        let d = f32::from(half::f16::from_bits(u16::from_le_bytes([
                            blk[208], blk[209],
                        ])));
                        for nchunk in 0..2 {
                            for lane in 0..32 {
                                let ql0 = blk[nchunk * 64 + lane];
                                let ql1 = blk[nchunk * 64 + lane + 32];
                                let qh = blk[128 + nchunk * 32 + lane];
                                let base = r * per + sb * 256 + nchunk * 128 + lane;
                                let sc0 = blk[192 + nchunk * 8 + (lane >> 4)] as i8 as f32;
                                let sc1 = blk[192 + nchunk * 8 + (lane >> 4) + 2] as i8 as f32;
                                let sc2 = blk[192 + nchunk * 8 + (lane >> 4) + 4] as i8 as f32;
                                let sc3 = blk[192 + nchunk * 8 + (lane >> 4) + 6] as i8 as f32;
                                let q1 = (((ql0 & 0xF) | ((qh & 3) << 4)) as i32 - 32) as f32;
                                let q2 =
                                    (((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) as i32 - 32) as f32;
                                let q3 = ((((ql0 >> 4) & 0xF) | (((qh >> 4) & 3) << 4)) as i32 - 32)
                                    as f32;
                                let q4 = ((((ql1 >> 4) & 0xF) | (((qh >> 6) & 3) << 4)) as i32 - 32)
                                    as f32;
                                out[base] = d * sc0 * q1;
                                out[base + 32] = d * sc1 * q2;
                                out[base + 64] = d * sc2 * q3;
                                out[base + 96] = d * sc3 * q4;
                            }
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ5K(data) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsuper = per / 256;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsuper {
                        // kb-major: block (sb, r) at (sb·rows + r)·176.
                        let blk = &raw[(sb * rows + r) * 176..(sb * rows + r + 1) * 176];
                        let d =
                            f32::from(half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])));
                        let mn =
                            f32::from(half::f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])));
                        for j in 0..256 {
                            let b = j >> 5;
                            let l = j & 31;
                            // Per-32-block scales — the odd block of a pair
                            // has its OWN scale (kernel parity; the old
                            // (b>>1)*2 applied the even block's scale to
                            // both halves).
                            let is = b;
                            let (sc, m) = if is < 4 {
                                (blk[4 + is] & 63, blk[4 + is + 4] & 63)
                            } else {
                                (
                                    (blk[4 + is + 4] & 0xF) | ((blk[4 + is - 4] >> 6) << 4),
                                    (blk[4 + is + 4] >> 4) | ((blk[4 + is] >> 6) << 4),
                                )
                            };
                            let dl = d * sc as f32;
                            let ml = mn * m as f32;
                            let half = b & 1;
                            // qs is chunk-major (16 + 32·c + l); the old
                            // `blk[16 + l]` read chunk 0's bytes for blocks
                            // 2..7 (kernel-parity fix).
                            let qsb = 32 * (b >> 1);
                            let mut q = if half == 0 {
                                blk[16 + qsb + l] & 0xF
                            } else {
                                blk[16 + qsb + l] >> 4
                            };
                            let u = 1 << (2 * (b >> 1) + half);
                            if blk[144 + l] & u != 0 {
                                q += 16;
                            }
                            out[r * per + sb * 256 + j] = dl * q as f32 - ml;
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ3K(data) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsuper = per / 256;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsuper {
                        // kb-major: block (sb, r) at (sb·rows + r)·110.
                        let blk = &raw[(sb * rows + r) * 110..(sb * rows + r + 1) * 110];
                        let d = f32::from(half::f16::from_bits(u16::from_le_bytes([
                            blk[108], blk[109],
                        ])));
                        // scales[12] → 16 int8 via the ggml aux permutation.
                        let a0 = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
                        let a1 = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
                        let tmp = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
                        let k1 = 0x03030303u32;
                        let k2 = 0x0f0f0f0fu32;
                        let b0 = (a0 & k2) | ((tmp & k1) << 4);
                        let b1 = (a1 & k2) | (((tmp >> 2) & k1) << 4);
                        let b2 = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4);
                        let b3 = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4);
                        let scs: [i8; 16] = [
                            b0 as i8,
                            (b0 >> 8) as i8,
                            (b0 >> 16) as i8,
                            (b0 >> 24) as i8,
                            b1 as i8,
                            (b1 >> 8) as i8,
                            (b1 >> 16) as i8,
                            (b1 >> 24) as i8,
                            b2 as i8,
                            (b2 >> 8) as i8,
                            (b2 >> 16) as i8,
                            (b2 >> 24) as i8,
                            b3 as i8,
                            (b3 >> 8) as i8,
                            (b3 >> 16) as i8,
                            (b3 >> 24) as i8,
                        ];
                        for j in 0..256 {
                            let s = j >> 4;
                            let l = j & 15;
                            let dl = d * (scs[s] as f32 - 32.0);
                            let qbase = (s % 2) * 16 + (s / 8) * 32;
                            let shift = ((s / 2) % 4) * 2;
                            let hbase = (s % 2) * 16;
                            // Canonical hmask bit s/2 (kernel + encoder
                            // parity — the old (s/2)%4 collided sub-blocks
                            // s and s+8 on the same bit).
                            let mbit = 1 << (s / 2);
                            let q2 = ((blk[32 + qbase + l] >> shift) & 3) as i32;
                            let h = if blk[hbase + l] & mbit != 0 { 0 } else { 4 };
                            out[r * per + sb * 256 + j] = dl * (q2 - h) as f32;
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ4K(data) => {
                // N (iter-9): this is the SPEECH-crate fused-kernel dialect
                // ((2j, 2j+1) pairing — from_cpu_q4k only receives the speech
                // quantizer's output), NOT the canonical ggml Q4_0 layout
                // (j, j+16) used by the GGUF path. GGUF Q4_0 never reaches
                // this branch (it flows dequant→f32 via from_quantized).
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsup = per / 32;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsup {
                        // kb-major: block (sb, r) at (sb·rows + r)·18.
                        let blk = &raw[(sb * rows + r) * 18..(sb * rows + r + 1) * 18];
                        let d =
                            f32::from(half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])));
                        for j in 0..32 {
                            let nib = blk[2 + (j >> 1)];
                            let q = if j & 1 == 1 { nib >> 4 } else { nib & 0xF };
                            out[r * per + sb * 32 + j] = (q as i32 - 8) as f32 * d;
                        }
                    }
                }
                Ok(out)
            }
            _ => self.stream.clone_dtoh(t.as_cuda()).map_err(map_err),
        }
    }

    fn gemm(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError> {
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[1];
        // Row-major C[m,n] = A[m,k]·B[k,n]. A row-major buffer read as
        // column-major is its transpose, so feed B (col-major [n,k] = Bᵀ) and
        // A (col-major [k,m] = Aᵀ) untransposed: op = Bᵀ·Aᵀ = (A·B)ᵀ, which
        // lands in the row-major [m,n] buffer layout unchanged.
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_N,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha: 1.0,
            lda: n as i32,
            ldb: k as i32,
            beta: 0.0,
            ldc: n as i32,
        };
        if self.gemm_cublas(cfg, b, a, c)? {
            return Ok(());
        }
        let (m32, k32, n32) = (m as i32, k as i32, n as i32);
        let f = self.function("gemm_naive_f32")?;
        let cfg = LaunchConfig::for_num_elems((m * n) as u32);
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(b.as_cuda());
        la.arg(c.as_cuda());
        la.arg(&m32);
        la.arg(&k32);
        la.arg(&n32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn gemm_nt(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError> {
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = b.shape()[0];
        // Q6_K / Q4_0 packed weights: fused-dequant GEMM (fp32 activations).
        // m≤64 (TTS decode/fill) uses split-k, k/S > 2048 falls back to the
        // no-shared kernel (the slow-AR w2 has k=9728), m>64 (STT one-shot)
        // uses the row-chunk kernel — the same policy as the int8 path.
        // Универсальный упакованный путь (3/4-битные форматы без
        // специализированного ядра): один поток на выходной элемент.
        if let Some(w) = b.as_cuda_generic_packed() {
            return self.gemm_rows_q(a, &w.data, w.fmt, w.row_bytes, c, m, k, n);
        }
        // IQ3_S / IQ4_NL как НЕ-экспертные веса (чистый IQ4_NL-файл, attn
        // IQ3_S): раньше у них не было gemm-пути вообще — паника в as_cuda().
        if let crate::backend::TensorInner::CudaIq3S(bp) = &b.inner {
            return self.gemm_rows_q(a, bp, 3, k.div_ceil(256) * 110, c, m, k, n);
        }
        if let crate::backend::TensorInner::CudaIq4Nl(bp) = &b.inner {
            return self.gemm_rows_q(a, bp, 2, k.div_ceil(32) * 18, c, m, k, n);
        }
        if let crate::backend::TensorInner::CudaQ6K(bpack) = &b.inner {
            return self.gemm_packed_nt(a, bpack, c, m, k, n, 8, 210, 32, "gemm_q6k");
        }
        if let crate::backend::TensorInner::CudaQ5K(bpack) = &b.inner {
            return self.gemm_packed_nt(a, bpack, c, m, k, n, 8, 176, 32, "gemm_q5k");
        }
        if let crate::backend::TensorInner::CudaQ3K(bpack) = &b.inner {
            return self.gemm_packed_nt(a, bpack, c, m, k, n, 8, 110, 32, "gemm_q3k");
        }
        if let crate::backend::TensorInner::CudaQ4KC(bpack) = &b.inner {
            // N (iter-10): canonical Q4_K (GGUF) — v2 dequant-amortized
            // kernels, same structure as q6k.
            return self.gemm_packed_nt(a, bpack, c, m, k, n, 8, 144, 32, "gemm_q4kc");
        }
        if let crate::backend::TensorInner::CudaQ4K(bpack) = &b.inner {
            return self.gemm_packed_nt(a, bpack, c, m, k, n, 5, 18, 256, "gemm_q4k");
        }
        // Plain fp16/bf16 weights: cast the activation row(s) and run cuBLAS
        // gemm_ex (16F×16F → 32F out, fp32 accumulate) — halves the weight
        // read traffic (the decode bottleneck) and the weight VRAM; int8 uses
        // our Q8_0-style kernels below.
        if let crate::backend::TensorInner::CudaI8 {
            data: b8,
            scale: wscale,
        } = &b.inner
        {
            if k % 32 != 0 {
                return Err(BackendError::Shape(format!(
                    "int8 gemm_nt: k={k} not a multiple of 32"
                )));
            }
            // Prefill: bf16-тензорные ядра (тот же приём, что у K-квантов) —
            // Q8_0-тензоры у 27B это 7.16 ГБ (GDN-проекции), и FMA-путь на
            // них был основным остатком prefill-времени.
            if m >= 32 && k >= 1024 {
                let c_tensor = c;
                if self.gemm_packed_bf16(
                    PackedBf16Src::I8 { data: b8, wscale },
                    a,
                    c_tensor,
                    m,
                    k,
                    n,
                )? {
                    return Ok(());
                }
            }
            // Q8_0-style int8 GEMM: per-32-block weight scales, the A
            // operand follows the activation axis (f32 default, fp16/bf16
            // cast). kb-major packed weights feed the own kernels: m=1
            // (decode) the split-k (the largest S that divides k/32 within
            // a 512-block grid — latency hiding); m>1 (prefill/fill/STT)
            // the tiled kernel (32 rows × 256 cols per block, B staged in
            // shared once per k-block).
            let k32 = k as i32;
            let n32 = n as i32;
            let m32 = m as i32;
            let c = c.as_cuda_mut();
            let grid_x = n.div_ceil(256);
            let act = self.activation_dtype();
            let (tiled_name, splitk_name): (&'static str, &'static str) = match act {
                crate::dtype::Dtype::F16 => ("gemm_q8k_tiled_f16", "gemm_q8k_splitk_f16"),
                crate::dtype::Dtype::BF16 => ("gemm_q8k_tiled_bf16", "gemm_q8k_splitk_bf16"),
                _ => ("gemm_q8k_tiled_f32", "gemm_q8k_splitk_f32"),
            };
            let a_arg: KernA = match act {
                crate::dtype::Dtype::F16 => KernA::F16(self.cast_f16(a)?),
                crate::dtype::Dtype::BF16 => KernA::BF16(self.cast_bf16(a)?),
                _ => KernA::F32(a),
            };
            if m > 1 {
                let s16 = 16usize;
                let cpart = self.take_pooled(s16 * m * n)?;
                let f = self.function(tiled_name)?;
                let cfg = LaunchConfig {
                    grid_dim: (grid_x as u32, m.div_ceil(32) as u32, 16),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut la = self.launcher(&f);
                match &a_arg {
                    KernA::F32(t) => la.arg(t.as_cuda()),
                    KernA::F16(sl) => la.arg(sl),
                    KernA::BF16(sl) => la.arg(sl),
                };
                la.arg(b8);
                la.arg(wscale);
                la.arg(&cpart);
                la.arg(&m32);
                la.arg(&k32);
                la.arg(&n32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                let used = Self::tiled_used_slices(k, 5);
                self.reduce_and_pool(cpart, c, m, n, used, 16 * m * n)?;
                self.pool_a_scratch(a_arg);
                return Ok(());
            }
            let nblk = k / 32;
            let s = self.pick_split(nblk, m, n, grid_x);
            let cpart = self.take_pooled(s * m * n)?;
            let f = self.function(splitk_name)?;
            let cfg = LaunchConfig {
                grid_dim: ((grid_x * m) as u32, s as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut la = self.launcher(&f);
            match &a_arg {
                KernA::F32(t) => la.arg(t.as_cuda()),
                KernA::F16(sl) => la.arg(sl),
                KernA::BF16(sl) => la.arg(sl),
            };
            la.arg(b8);
            la.arg(wscale);
            la.arg(&cpart);
            la.arg(&k32);
            la.arg(&n32);
            let s32 = s as i32;
            la.arg(&s32);
            la.arg(&m32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            // Combine the S partials (stream-ordered after splitk).
            self.reduce_and_pool(cpart, c, m, n, s, s * m * n)?;
            self.pool_a_scratch(a_arg);
            return Ok(());
        }
        // fp16/bf16 weights: own split-k GEMM — cuBLAS gemm_ex refuses
        // f32-A × half-B (CUBLAS_STATUS_NOT_SUPPORTED) and cudarc's safe
        // Gemm forces fp16 output, so the half-weight paths never touch
        // cuBLAS. The A operand follows the activation axis (f32 default,
        // fp16/bf16 cast) — gemm_halfw_splitk_{f32,f16,bf16}_{f16,bf16}.
        if let crate::backend::TensorInner::CudaBF16(b16) = &b.inner {
            return self.gemm_halfw_nt(a, b16, c, m, k, n, "bf16");
        }
        if let crate::backend::TensorInner::CudaF16(b16) = &b.inner {
            return self.gemm_halfw_nt(a, b16, c, m, k, n, "f16");
        }
        // Row-major C[m,n] = A[m,k]·B[n,k]ᵀ. B read as column-major [k,n] is
        // Bᵀ → op(T) gives B back; A as column-major [k,m] is Aᵀ → op(N) keeps
        // Aᵀ: op = B·Aᵀ = (A·Bᵀ)ᵀ — row-major layout again.
        let cfg = GemmConfig::<f32> {
            transa: cublasOperation_t::CUBLAS_OP_T,
            transb: cublasOperation_t::CUBLAS_OP_N,
            m: n as i32,
            n: m as i32,
            k: k as i32,
            alpha: 1.0,
            lda: k as i32,
            ldb: k as i32,
            beta: 0.0,
            ldc: n as i32,
        };
        if self.gemm_cublas(cfg, b, a, c)? {
            return Ok(());
        }
        let (m32, k32, n32) = (m as i32, k as i32, n as i32);
        let f = self.function("gemm_nt_naive_f32")?;
        let cfg = LaunchConfig::for_num_elems((m * n) as u32);
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(b.as_cuda());
        la.arg(c.as_cuda());
        la.arg(&m32);
        la.arg(&k32);
        la.arg(&n32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn mul(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Mul, a, Some(b), y, 0.0)
    }
    fn add(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Add, a, Some(b), y, 0.0)
    }
    fn sub(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Sub, a, Some(b), y, 0.0)
    }
    fn div(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Div, a, Some(b), y, 0.0)
    }
    fn add_scalar(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::AddScalar, x, None, y, c)
    }
    fn scale(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Scale, x, None, y, c)
    }
    fn add_bias(&self, x: &Tensor, bias: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let n = x.numel();
        let cols = bias.numel() as i32;
        // Mirror of the CPU oracle's guard: cols == 0 divides by zero in the
        // kernel (i % cols) and a non-multiple n would bias the wrong
        // columns / run off the tail.
        if cols == 0 || !n.is_multiple_of(cols as usize) {
            return Err(BackendError::Shape(format!(
                "add_bias: bias {} does not divide x {n}",
                cols
            )));
        }
        let n32 = n as i32;
        let f = self.function("add_bias_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(bias.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&cols);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    fn sqrt(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Sqrt, x, None, y, 0.0)
    }
    fn log(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Log, x, None, y, 0.0)
    }
    fn max_scalar(&self, x: &Tensor, y: &Tensor, floor: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::MaxScalar, x, None, y, floor)
    }

    fn relu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Relu, x, None, y, 0.0)
    }
    fn leaky_relu_clip(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::LeakyReluClip, x, None, y, 0.0)
    }
    fn sigmoid(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Sigmoid, x, None, y, 0.0)
    }
    fn tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Tanh, x, None, y, 0.0)
    }
    fn silu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Silu, x, None, y, 0.0)
    }
    fn swoosh_l(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        let shape = x.shape().to_vec();
        let mut s = self.take_pooled(x.numel())?;
        let f = self.function("elementwise_f32")?;
        let cfg = LaunchConfig::for_num_elems(x.numel() as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(x.as_cuda());
        la.arg(&mut s);
        let n = x.numel() as i32;
        la.arg(&n);
        let op = ElemOp::SwooshL as i32;
        la.arg(&op);
        la.arg(&0.0f32);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }
    fn swoosh_r(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        let shape = x.shape().to_vec();
        let mut s = self.take_pooled(x.numel())?;
        let f = self.function("elementwise_f32")?;
        let cfg = LaunchConfig::for_num_elems(x.numel() as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(x.as_cuda());
        la.arg(&mut s);
        let n = x.numel() as i32;
        la.arg(&n);
        let op = ElemOp::SwooshR as i32;
        la.arg(&op);
        la.arg(&0.0f32);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }
    // CUDA-кернел magnitude_sqrt_f32 переписан на построчную семантику
    // (см. kernels.cu), но PTX в репозитории собран из старой версии —
    // оверрайд снят до пересборки PTX на машине с nvcc: хостовая
    // реализация верна для любой раскладки, а тензор VAD мал (T×258).
    // Вернуть оверрайд после `cargo build --features cuda` с nvcc.

    fn lstm_cell(
        &self,
        x: &Tensor,
        h: &Tensor,
        c: &Tensor,
        w_ih: &Tensor,
        w_hh: &Tensor,
        b_ih: &Tensor,
        b_hh: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let hidden = x.shape()[x.shape().len() - 1];
        let n = 4 * hidden;
        let mut h_new = self.take_pooled(hidden)?;
        let mut c_new = self.take_pooled(hidden)?;
        let f = self.function("lstm_cell_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (n as u32, 1, 1),
            shared_mem_bytes: (n * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(h.as_cuda());
        la.arg(c.as_cuda());
        la.arg(w_ih.as_cuda());
        la.arg(w_hh.as_cuda());
        la.arg(b_ih.as_cuda());
        la.arg(b_hh.as_cuda());
        la.arg(&mut h_new);
        la.arg(&mut c_new);
        let hi = hidden as i32;
        la.arg(&hi);
        unsafe { la.launch(cfg).map_err(map_err)? };
        let shape = vec![1, hidden];
        Ok((
            Tensor::from_cuda(self.wrap_pooled(h_new), shape.clone()),
            Tensor::from_cuda(self.wrap_pooled(c_new), shape),
        ))
    }

    fn bias_norm_zipformer(
        &self,
        x: &Tensor,
        bias: &Tensor,
        log_scale: f32,
    ) -> Result<Tensor, BackendError> {
        let shape = x.shape().to_vec();
        // (1, t, d) or (t, d) — one row per (t) slice.
        let (t, d) = if shape.len() == 3 {
            (shape[1], shape[2])
        } else if shape.len() == 2 {
            (shape[0], shape[1])
        } else {
            return Err(BackendError::Shape(format!(
                "bias_norm_zipformer: x shape {shape:?} must be 2D or 3D"
            )));
        };
        let n: usize = shape.iter().product();
        let mut s = self.take_pooled(n)?;
        let f = self.function("bias_norm_zipformer_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(bias.as_cuda());
        la.arg(&log_scale);
        la.arg(&mut s);
        let (ti, di) = (t as i32, d as i32);
        la.arg(&ti);
        la.arg(&di);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }
    fn silu_mul_fused(&self, x: &Tensor, y: &Tensor, ffn: usize) -> Result<(), BackendError> {
        let numel = y.numel();
        // Mirror of the CPU oracle's guard: the row-major kernel computes
        // row = i / ffn, col = i % ffn — ffn == 0 divides by zero and a
        // non-multiple numel would mis-slice the last row.
        if ffn == 0 || !numel.is_multiple_of(ffn) {
            return Err(BackendError::Shape(format!(
                "silu_mul_fused: ffn={ffn} does not divide y numel {numel}"
            )));
        }
        let n = numel as i32;
        let ffn_i = ffn as i32;
        let xd = x.as_cuda();
        let od = y.as_cuda();
        let f = self.function("silu_mul_fused_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(xd);
        la.arg(od);
        la.arg(&n);
        la.arg(&ffn_i);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(())
    }
    fn dflash2_conv(
        &self,
        x: &Tensor,
        base: &Tensor,
        dynamic: &Tensor,
        y: &Tensor,
        kernel: usize,
        group_size: usize,
        block_size: usize,
        side: usize,
    ) -> Result<(), BackendError> {
        let (n_tokens, n_embd) = (y.shape()[0] as i32, y.shape()[1] as i32);
        let n_groups = n_embd / group_size as i32;
        let f = self.function("dflash2_conv_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (
                (n_tokens as u32).div_ceil(32),
                (n_embd as u32).div_ceil(8),
                1,
            ),
            block_dim: (32, 8, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(base.as_cuda());
        la.arg(dynamic.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&n_tokens);
        la.arg(&n_embd);
        // N1 (build fix): the `&(expr as i32)` temporaries were dropped while
        // borrowed (E0716); bind to locals so the launch builder can borrow them.
        let kernel32 = kernel as i32;
        let group32 = group_size as i32;
        let block32 = block_size as i32;
        la.arg(&kernel32);
        la.arg(&group32);
        la.arg(&block32);
        la.arg(&n_groups);
        let side32 = side as i32;
        la.arg(&side32);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(())
    }
    fn gelu_tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::GeluTanh, x, None, y, 0.0)
    }
    fn gelu_erf(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::GeluErf, x, None, y, 0.0)
    }
    fn snake(&self, x: &Tensor, a: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        // Per-channel (Metal semantics): A (C,), X flattened (n·c).
        let c = a.numel() as i32;
        // Q21/R28 (mirror of the CPU reference): c == 0 divides by zero
        // (x.numel() / c — host and kernel); c not dividing x.numel() would
        // truncate the tail. (a == 0 is fine — the kernel treats it as the
        // sin²(ax)/a → 0 limit.)
        if c == 0 || !x.numel().is_multiple_of(c as usize) {
            return Err(BackendError::Shape(format!(
                "snake: channel count {c} does not divide x ({})",
                x.numel()
            )));
        }
        let n = (x.numel() / c as usize) as i32;
        let f = self.function("snake_f32")?;
        let cfg = LaunchConfig::for_num_elems((n * c) as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(a.as_cuda());
        la.arg(y.as_cuda());
        let __a1 = n;
        la.arg(&__a1);
        la.arg(&c);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn rmsnorm(&self, x: &Tensor, w: &Tensor, y: &Tensor, eps: f32) -> Result<(), BackendError> {
        // Contract: X (rows, cols) — 2D (callers flatten (B,T) into rows).
        let rows = x.shape()[0];
        let cols = x.shape()[1] as i32;
        let f = self.function("rmsnorm_v2_f32")?;
        // One 256-thread block per row — block-reduce over cols.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a2 = rows as i32;
        la.arg(&__a2);
        la.arg(&cols);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    fn layernorm(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        eps: f32,
    ) -> Result<(), BackendError> {
        // Contract: X (rows, cols) — 2D (callers flatten (B,T) into rows).
        let rows = x.shape()[0];
        let cols = x.shape()[1] as i32;
        let f = self.function("layernorm_f32")?;
        // One block per row — the kernel indexes rows via blockIdx.x.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a3 = rows as i32;
        la.arg(&__a3);
        la.arg(&cols);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn conv1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        self.conv1d_groups(x, w, bias, stride, pad_l, pad_r, dil, 1, y)
    }

    fn conv1d_groups(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        groups: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let (b, t, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (cout, _, k) = (w.shape()[0], w.shape()[1], w.shape()[2]);
        // Q22 (mirror of the CPU reference): groups == 0 divides by zero in
        // the kernel (`cin / groups`, `cout / groups`); groups > cin or a
        // cin not divisible by groups reads wrong weight rows; the weight
        // row count cin_g must equal cin / groups.
        let cin_g = w.shape()[1];
        if groups == 0
            || groups > cin
            || cin % groups != 0
            || cout % groups != 0
            || cin_g != cin / groups
        {
            return Err(BackendError::Shape(format!(
                "conv1d_groups: group mismatch (cout={cout}, cin={cin}, groups={groups}, cin_g={cin_g})"
            )));
        }
        // Q22b: stride == 0 divides by zero, and a padded input smaller
        // than the dilated kernel window underflowed the usize `tout`
        // (wrapped → nonsense shape / huge grid). Guard BEFORE computing
        // tout — the CPU oracle shares the same arithmetic.
        if stride == 0 {
            return Err(BackendError::Shape(format!(
                "conv1d_groups: stride 0 (t={t}, pad_l={pad_l}, pad_r={pad_r}, dil={dil}, k={k})"
            )));
        }
        if t + pad_l + pad_r < dil * (k - 1) + 1 {
            return Err(BackendError::Shape(format!(
                "conv1d_groups: padded input {} smaller than the dilated kernel window {} (t={t}, pad_l={pad_l}, pad_r={pad_r}, dil={dil}, k={k})",
                t + pad_l + pad_r,
                dil * (k - 1) + 1
            )));
        }
        let tout = (t + pad_l + pad_r - dil * (k - 1) - 1) / stride + 1;
        if tout == 0 {
            // Unreachable since the Q22b window guard (the CPU now returns
            // Err for this case as well) — kept as belt-and-braces against a
            // 0-element launch (invalid 0-block grid).
            self.stream.memset_zeros(y.as_cuda_mut()).map_err(map_err)?;
            return Ok(());
        }
        let n = b * tout * cout;
        let f = self.function("conv1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        if let Some(bi) = bias {
            la.arg(bi.as_cuda());
        } else {
            la.arg(x.as_cuda()); // dummy — kernel guards via has_bias
        }
        la.arg(y.as_cuda());
        let b32 = b as i32;
        let t32 = t as i32;
        let cin32 = cin as i32;
        let cout32 = cout as i32;
        let cin_g32 = (cin / groups) as i32;
        let k32 = k as i32;
        let s32 = stride as i32;
        let pl32 = pad_l as i32;
        let pr32 = pad_r as i32;
        let dil32 = dil as i32;
        let tout32 = tout as i32;
        let has_bias = if bias.is_some() { 1i32 } else { 0i32 };
        let groups32 = groups as i32;
        la.arg(&b32);
        la.arg(&t32);
        la.arg(&cin32);
        la.arg(&cout32);
        la.arg(&cin_g32);
        la.arg(&k32);
        la.arg(&s32);
        la.arg(&pl32);
        la.arg(&pr32);
        la.arg(&dil32);
        la.arg(&tout32);
        la.arg(&has_bias);
        la.arg(&groups32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn conv2d_nchw(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        pad_h: usize,
        pad_w: usize,
        stride_t: usize,
        stride_f: usize,
        time_major_out: bool,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let (n, ci, h, wdim) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let (co, _, kh, kw) = (w.shape()[0], w.shape()[1], w.shape()[2], w.shape()[3]);
        if ci != w.shape()[1] {
            return Err(BackendError::Shape("conv2d: channel mismatch".into()));
        }
        if stride_t == 0 || stride_f == 0 {
            return Err(BackendError::Shape("conv2d: stride 0".into()));
        }
        // R (iter-8 review): the same usize-underflow class conv1d guarded —
        // a window larger than the padded input wrapped oh/ow to a huge
        // value and the launch OOB-wrote y (no shape check here).
        if h + pad_h < kh || wdim + pad_w < kw {
            return Err(BackendError::Shape(format!(
                "conv2d: padded input {}x{} smaller than the kernel {}x{}",
                h + pad_h,
                wdim + pad_w,
                kh,
                kw
            )));
        }
        // LEFT padding (Metal conv2d_f32 semantics) — symmetric padding here
        // would make the kernel write past the output buffer (oh too big).
        let (oh, ow) = (
            (h + pad_h - kh) / stride_t + 1,
            (wdim + pad_w - kw) / stride_f + 1,
        );
        let n_elems = if time_major_out {
            n * oh * co * ow
        } else {
            n * co * oh * ow
        };
        let f = self.function("conv2d_nchw_f32")?;
        let cfg = LaunchConfig::for_num_elems(n_elems as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        if let Some(bi) = bias {
            la.arg(bi.as_cuda());
        } else {
            la.arg(x.as_cuda());
        }
        la.arg(y.as_cuda());
        let n32 = n as i32;
        let ci32 = ci as i32;
        let h32 = h as i32;
        let w32 = wdim as i32;
        let co32 = co as i32;
        let kh32 = kh as i32;
        let kw32 = kw as i32;
        let ph32 = pad_h as i32;
        let pw32 = pad_w as i32;
        let st32 = stride_t as i32;
        let sf32 = stride_f as i32;
        let oh32 = oh as i32;
        let ow32 = ow as i32;
        let has_bias = if bias.is_some() { 1i32 } else { 0i32 };
        let tmo = if time_major_out { 1i32 } else { 0i32 };
        la.arg(&n32);
        la.arg(&ci32);
        la.arg(&h32);
        la.arg(&w32);
        la.arg(&co32);
        la.arg(&kh32);
        la.arg(&kw32);
        la.arg(&ph32);
        la.arg(&pw32);
        la.arg(&st32);
        la.arg(&sf32);
        la.arg(&oh32);
        la.arg(&ow32);
        la.arg(&has_bias);
        la.arg(&tmo);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn maxpool2d(&self, x: &Tensor, y: &Tensor, kh: usize, kw: usize) -> Result<(), BackendError> {
        let (n, c, h, wdim) = (x.shape()[0], x.shape()[1], x.shape()[2], x.shape()[3]);
        let (oh, ow) = (h / kh, wdim / kw);
        let n_elems = n * c * oh * ow;
        let f = self.function("maxpool2d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n_elems as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a24 = n as i32;
        la.arg(&__a24);
        let __a25 = c as i32;
        la.arg(&__a25);
        let __a26 = h as i32;
        la.arg(&__a26);
        let __a27 = wdim as i32;
        la.arg(&__a27);
        let __a28 = kh as i32;
        la.arg(&__a28);
        let __a29 = kw as i32;
        la.arg(&__a29);
        let __a30 = oh as i32;
        la.arg(&__a30);
        let __a31 = ow as i32;
        la.arg(&__a31);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn conv_transpose1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let (b, t, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let (_, cout, k) = (w.shape()[0], w.shape()[1], w.shape()[2]);
        let tout = (t - 1) * stride + k;
        // Детерминированный вариант (аудит 2026-10-13): поток на выход,
        // аккумулятор в регистре, bias слит — без memset и без atomicAdd.
        let n = b * tout * cout;
        let f = self.function("conv_transpose1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        let hb = bias.is_some() as i32;
        if let Some(bi) = bias {
            la.arg(bi.as_cuda());
        } else {
            la.arg(x.as_cuda()); // dummy — kernel guards via has_bias
        }
        la.arg(&hb);
        la.arg(y.as_cuda());
        let __a32 = b as i32;
        la.arg(&__a32);
        let __a33 = t as i32;
        la.arg(&__a33);
        let __a34 = cin as i32;
        la.arg(&__a34);
        let __a35 = cout as i32;
        la.arg(&__a35);
        let __a36 = k as i32;
        la.arg(&__a36);
        let __a37 = stride as i32;
        la.arg(&__a37);
        let __a38 = tout as i32;
        la.arg(&__a38);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
        Ok(())
    }

    fn im2col1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        pad_l: usize,
        dil: usize,
        tout: usize,
    ) -> Result<(), BackendError> {
        let (b, t, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let n = b * tout * cin * k;
        let f = self.function("im2col1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(xc.as_cuda());
        let __a = b as i32;
        la.arg(&__a);
        let __b = t as i32;
        la.arg(&__b);
        let __c = cin as i32;
        la.arg(&__c);
        let __d = k as i32;
        la.arg(&__d);
        let __e = stride as i32;
        la.arg(&__e);
        let __f = pad_l as i32;
        la.arg(&__f);
        let __g = dil as i32;
        la.arg(&__g);
        let __h = tout as i32;
        la.arg(&__h);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn im2col_t1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        tout: usize,
    ) -> Result<(), BackendError> {
        let (b, tin, cin) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let n = b * tout * cin * k;
        let f = self.function("im2col_t1d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(xc.as_cuda());
        let __a = b as i32;
        la.arg(&__a);
        let __b = tin as i32;
        la.arg(&__b);
        let __c = cin as i32;
        la.arg(&__c);
        let __d = k as i32;
        la.arg(&__d);
        let __e = stride as i32;
        la.arg(&__e);
        let __f = tout as i32;
        la.arg(&__f);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn slice_last(&self, x: &Tensor, y: &Tensor, off: usize) -> Result<(), BackendError> {
        // Contract: X (rows, D) → Y (rows, d0) — 2D, like Metal/CPU (callers
        // flatten (B,T) into rows via view).
        let rows = x.shape()[0];
        let d = x.shape()[1];
        let d0 = y.shape()[1];
        // Mirror of the CPU oracle's guard: off + d0 past D (or a mismatched
        // y) would read/write OOB device memory — the GPU has no panic to
        // catch it.
        if off + d0 > d || y.shape() != [rows, d0] {
            return Err(BackendError::Shape(format!(
                "slice_last: x {:?} y {:?} off {off}",
                x.shape(),
                y.shape()
            )));
        }
        let n = rows * d0;
        let f = self.function("slice_last_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a41 = rows as i32;
        la.arg(&__a41);
        let __a42 = d as i32;
        la.arg(&__a42);
        let __a43 = d0 as i32;
        la.arg(&__a43);
        let __a44 = off as i32;
        la.arg(&__a44);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn slice_time(&self, x: &Tensor, y: &Tensor, u: usize) -> Result<(), BackendError> {
        let (b, t, c) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        // Mirror of the CPU oracle's guards (Q22): u > t underflows
        // `t - u` (wrap in release, panic in debug), and a mismatched
        // output shape would read/write past the buffers.
        if u > t {
            return Err(BackendError::Shape(format!("slice_time: u={u} > t={t}")));
        }
        if y.shape() != [b, t - u, c] {
            return Err(BackendError::Shape(
                "slice_time: output shape mismatch".into(),
            ));
        }
        let keep = t - u;
        let n = b * keep * c;
        let f = self.function("slice_time_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a45 = b as i32;
        la.arg(&__a45);
        let __a46 = t as i32;
        la.arg(&__a46);
        let __a47 = keep as i32;
        la.arg(&__a47);
        let __a48 = c as i32;
        la.arg(&__a48);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn softmax_last_dim(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let rows = x.shape()[0];
        let cols = x.shape()[1] as i32;
        let f = self.function("softmax_last_dim_f32")?;
        // One block per row — the kernel indexes rows via blockIdx.x.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a49 = rows as i32;
        la.arg(&__a49);
        la.arg(&cols);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn embedding(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let n = idx.len();
        let d = table.shape()[1] as i32;
        // The CPU oracle rejects out-of-range indices (Err); the GPU kernels
        // read table[idx·d .. ] — guard BEFORE launch so a bad codebook/token
        // index cannot silently read OOB memory.
        let rows = table.shape()[0];
        if let Some(&bad) = idx.iter().find(|&&i| i as usize >= rows) {
            return Err(BackendError::Shape(format!(
                "embedding: index {bad} >= rows {rows}"
            )));
        }
        let idx_dev = self.stream.clone_htod(idx).map_err(map_err)?;
        let cfg = LaunchConfig::for_num_elems((n * d as usize) as u32);
        let n32 = n as i32;
        macro_rules! launch_embedding {
            ($fname:literal, $table:expr) => {{
                let f = self.function($fname)?;
                let mut la = self.launcher(&f);
                la.arg(&idx_dev);
                la.arg($table);
                la.arg(y.as_cuda());
                la.arg(&n32);
                la.arg(&d);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }};
        }
        // Half-precision tables (TTS embeddings): the dedicated kernels
        // convert to f32 on read — the output tensor stays f32.
        match &table.inner {
            crate::backend::TensorInner::CudaBF16(t) => launch_embedding!("embedding_bf16", t),
            crate::backend::TensorInner::CudaF16(t) => launch_embedding!("embedding_f16", t),
            _ => launch_embedding!("embedding_f32", table.as_cuda()),
        }
    }

    /// Gather строк КВАНТОВАННОЙ таблицы: упакованные строки деквантуются
    /// ядром `embedding_q_f32` (row-major, fmt — код `deq_elem`). Таблица
    /// обязана быть загружена через `from_quantized_rowmajor` — у kb-major
    /// раскладки построчный доступ неверен. Для f32/bf16/f16 — обычный
    /// `embedding`.
    fn embedding_quant(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let Some(packed) = table.as_cuda_generic_packed() else {
            return self.embedding(idx, table, y);
        };
        if packed.fmt == 18 {
            return Err(BackendError::UnsupportedFormat(
                "embedding_quant: fmt 18 (nvfp4_rg16) — плоскостной gather не реализован".into(),
            ));
        }
        let rows = table.shape()[0];
        if let Some(&bad) = idx.iter().find(|&&i| i as usize >= rows) {
            return Err(BackendError::Shape(format!(
                "embedding_quant: index {bad} >= rows {rows}"
            )));
        }
        let n = idx.len();
        let d = *y.shape().last().unwrap_or(&0);
        if y.shape().first().copied().unwrap_or(0) != n {
            return Err(BackendError::Shape(format!(
                "embedding_quant: y {:?} для {n} токенов",
                y.shape()
            )));
        }
        let idx_dev = self.stream.clone_htod(idx).map_err(map_err)?;
        let f = self.function("embedding_q_f32")?;
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (n32, d32) = (n as i32, d as i32);
        let (fmt32, rb32) = (packed.fmt as i32, packed.row_bytes as i32);
        let mut la = self.launcher(&f);
        la.arg(&idx_dev);
        la.arg(&packed.data);
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&d32);
        la.arg(&fmt32);
        la.arg(&rb32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
    ) -> Result<(), BackendError> {
        let (t, hd) = (x.shape()[0], x.shape()[1]);
        let n = t * hd;
        // F16: cos/sin indexed [ti·half + i] — short tables (past max_seq_len)
        // read OOB on the GPU; fail loudly like the CPU oracle.
        let half = rope_dim / 2;
        if cos.numel() < t * half || sin.numel() < t * half {
            return Err(BackendError::Shape(format!(
                "rope: cos/sin {} elements < t·half {} (t={t}, rope_dim={rope_dim})",
                cos.numel().min(sin.numel()),
                t * half
            )));
        }
        let f = self.function("rope_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(cos.as_cuda());
        la.arg(sin.as_cuda());
        la.arg(y.as_cuda());
        let __a51 = t as i32;
        la.arg(&__a51);
        let __a52 = hd as i32;
        la.arg(&__a52);
        let __a53 = rope_dim as i32;
        la.arg(&__a53);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn rope_interleaved(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
        start: usize,
    ) -> Result<(), BackendError> {
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let n = b * t * d;
        // F16: cos/sin indexed at absolute position (start + ti) — the table
        // must cover (start + t) positions.
        let half = rope_dim / 2;
        if cos.numel() < (start + t) * half || sin.numel() < (start + t) * half {
            return Err(BackendError::Shape(format!(
                "rope_interleaved: cos/sin {} < (start+t)·half {} (start={start}, t={t})",
                cos.numel().min(sin.numel()),
                (start + t) * half
            )));
        }
        let f = self.function("rope_interleaved_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(cos.as_cuda());
        la.arg(sin.as_cuda());
        la.arg(y.as_cuda());
        let __a54 = b as i32;
        la.arg(&__a54);
        let __a55 = t as i32;
        la.arg(&__a55);
        let __a56 = d as i32;
        la.arg(&__a56);
        let __a57 = rope_dim as i32;
        la.arg(&__a57);
        let __a58 = start as i32;
        la.arg(&__a58);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn rope_head(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        h: usize,
        rope_dim: usize,
    ) -> Result<(), BackendError> {
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let hd = d / h;
        let n = b * t * d;
        let half = rope_dim / 2;
        if cos.numel() < t * half || sin.numel() < t * half {
            return Err(BackendError::Shape(format!(
                "rope_head: cos/sin {} elements < t·half {} (t={t}, rope_dim={rope_dim})",
                cos.numel().min(sin.numel()),
                t * half
            )));
        }
        let f = self.function("rope_head_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(cos.as_cuda());
        la.arg(sin.as_cuda());
        la.arg(y.as_cuda());
        let __a59 = b as i32;
        la.arg(&__a59);
        let __a60 = t as i32;
        la.arg(&__a60);
        let __a61 = h as i32;
        la.arg(&__a61);
        let __a62 = hd as i32;
        la.arg(&__a62);
        let __a63 = rope_dim as i32;
        la.arg(&__a63);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn rmsnorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        // Как CPU-эталон: X может быть 2D/3D (батч токенов) — нормируем по
        // последней оси, строки = все ведущие измерения. Раньше здесь брались
        // shape()[0]/shape()[1], и 3D-активации qwen35 ([1, T, nh*hd]) падали
        // «h=24 does not divide x dim T» на первом же forward 27B.
        let last = x.shape().len() - 1;
        let dim = x.shape()[last];
        if h == 0 || !dim.is_multiple_of(h) {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head: head count h={h} does not divide x dim {dim} (shape {:?})",
                x.shape()
            )));
        }
        let hd = dim / h;
        let rows = x.numel() / (h * hd);
        let f = self.function("rmsnorm_head_f32")?;
        // One block per (row, head) — kernel indexes via blockIdx.(x, y).
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, h as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a64 = rows as i32;
        la.arg(&__a64);
        let __a65 = h as i32;
        la.arg(&__a65);
        let __a66 = hd as i32;
        la.arg(&__a66);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    // N (iter-10): GPU implementations of rope/rmsnorm_head_rope — the trait
    // defaults ran to_cpu_f32 → host sin/cos → from_cpu_f32 (2 full device
    // syncs × 2 per layer per decode token = 72 syncs/token for 36 layers,
    // the loop's dominant host cost). The kernels compute theta/cos/sin
    // inline with the EXACT CPU-reference semantics (halves pairing, e-
    // section skip, per-token 4D positions).

    fn rope_standard(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        yarn: Option<&crate::rope::RopeYarn>,
    ) -> Result<Tensor, BackendError> {
        // YaRN в CUDA-кернеле — Ф9; честная ошибка вместо молчаливого игнора
        if let Some(y) = yarn
            && !y.is_identity()
        {
            return Err(BackendError::Shape(
                "rope_standard: YaRN/линейное скалирование в CUDA ещё не реализовано (Ф9)".into(),
            ));
        }
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if d % hd != 0 || !hd.is_multiple_of(2) || hd == 0 {
            return Err(BackendError::Shape(format!(
                "rope_standard: hd={hd} does not divide d={d} (and must be even)"
            )));
        }
        let y = self.zeros(vec![1, tq, d])?;
        let n = tq * (d / hd) * (hd / 2);
        let f = self.function("rope_std_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let (tq, d, hd, pos) = (tq as i32, d as i32, hd as i32, pos as i32);
        la.arg(&tq);
        la.arg(&d);
        la.arg(&hd);
        la.arg(&pos);
        la.arg(&theta);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn rmsnorm_head_rope(
        &self,
        x: &Tensor,
        w: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        h: usize,
        eps: f32,
        yarn: Option<&crate::rope::RopeYarn>,
    ) -> Result<Tensor, BackendError> {
        // YaRN в CUDA-кернеле — Ф9; честная ошибка вместо молчаливого игнора
        if let Some(y) = yarn
            && !y.is_identity()
        {
            return Err(BackendError::Shape(
                "rmsnorm_head_rope: YaRN/линейное скалирование в CUDA ещё не реализовано (Ф9)"
                    .into(),
            ));
        }
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if h == 0 || d != h * hd || !hd.is_multiple_of(2) {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head_rope: h={h}, hd={hd} vs d={d}"
            )));
        }
        let y = self.zeros(vec![1, tq, d])?;
        let n = tq * h * (hd / 2);
        let f = self.function("rmsnorm_head_rope_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let (tq, h, hd, pos) = (tq as i32, h as i32, hd as i32, pos as i32);
        la.arg(&tq);
        la.arg(&h);
        la.arg(&hd);
        la.arg(&eps);
        la.arg(&pos);
        la.arg(&theta);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn rope_mrope_text(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        sections: [usize; 4],
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if d % hd != 0 || !hd.is_multiple_of(2) || hd == 0 {
            return Err(BackendError::Shape(format!(
                "rope_mrope_text: hd={hd} does not divide d={d}"
            )));
        }
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let y = self.zeros(vec![1, tq, d])?;
        let n = tq * (d / hd) * (hd / 2);
        let f = self.function("rope_mrope_text_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let (tq, d, hd, pos) = (tq as i32, d as i32, hd as i32, pos as i32);
        let (s0, s1, s2) = (sections[0] as i32, sections[1] as i32, sections[2] as i32);
        let sd = sect_dims as i32;
        la.arg(&tq);
        la.arg(&d);
        la.arg(&hd);
        la.arg(&pos);
        la.arg(&theta);
        la.arg(&s0);
        la.arg(&s1);
        la.arg(&s2);
        la.arg(&sd);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    /// IMROPE текста с частичной ротацией (n_rot из hd): раньше шёл
    /// CPU-дефолтом через хост — в пакетном шаге это 4 синхронизации на
    /// слой и на строку (замер: 10 мс на слой при B=2 против 0.1 у attn).
    fn rope_imrope_text(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        sections: [usize; 4],
        n_rot: usize,
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if hd == 0 || n_rot == 0 || !n_rot.is_multiple_of(2) || n_rot > hd || d % hd != 0 {
            return Err(BackendError::Shape(format!(
                "rope_imrope_text: hd={hd} n_rot={n_rot} d={d}"
            )));
        }
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let y = self.zeros(vec![1, tq, d])?;
        let f = self.function("rope_imrope_text_f32")?;
        let cfg = LaunchConfig::for_num_elems((tq * d) as u32);
        let (tq32, d32, hd32, nr32, pos32) =
            (tq as i32, d as i32, hd as i32, n_rot as i32, pos as i32);
        let (s0, s1, s2) = (sections[0] as i32, sections[1] as i32, sections[2] as i32);
        let sd = sect_dims as i32;
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&tq32);
        la.arg(&d32);
        la.arg(&hd32);
        la.arg(&nr32);
        la.arg(&pos32);
        la.arg(&theta);
        la.arg(&s0);
        la.arg(&s1);
        la.arg(&s2);
        la.arg(&sd);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn rope_mrope(
        &self,
        x: &Tensor,
        pos4d: &[u32],
        hd: usize,
        theta: f32,
        sections: [usize; 4],
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if pos4d.len() != tq * 4 {
            return Err(BackendError::Shape(format!(
                "rope_mrope: pos4d {} != tq·4 {}",
                pos4d.len(),
                tq * 4
            )));
        }
        if d % hd != 0 || !hd.is_multiple_of(2) || hd == 0 {
            return Err(BackendError::Shape(format!(
                "rope_mrope: hd={hd} does not divide d={d}"
            )));
        }
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let y = self.zeros(vec![1, tq, d])?;
        // Positions as f32 (exact below 2^24) — avoids a u32 buffer type.
        let pos_f32: Vec<f32> = pos4d.iter().map(|&v| v as f32).collect();
        let pos_gpu = self.from_cpu_f32(&pos_f32, vec![tq * 4])?;
        let n = tq * (d / hd) * (hd / 2);
        let f = self.function("rope_mrope_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(pos_gpu.as_cuda());
        la.arg(y.as_cuda());
        let (tq, d, hd) = (tq as i32, d as i32, hd as i32);
        let (s0, s1, s2) = (sections[0] as i32, sections[1] as i32, sections[2] as i32);
        let sd = sect_dims as i32;
        la.arg(&tq);
        la.arg(&d);
        la.arg(&hd);
        la.arg(&theta);
        la.arg(&s0);
        la.arg(&s1);
        la.arg(&s2);
        la.arg(&sd);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn penalized_topk(
        &self,
        logits: &Tensor,
        bias: &Tensor,
        history: &[u32],
        rep_penalty: f32,
        ras_penalty: f32,
        ras_window: usize,
        temperature: f32,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, BackendError> {
        // N (iter-10): the full penalty pipeline + softmax denominator + top-k
        // run on the GPU (hist_counts_u32 + tts_topk_penalized_f32 +
        // tts_topk_merge_f32); only k candidates and the denominator come
        // back. The old path downloaded the whole vocab row and did 4 host
        // passes per token (the TTS sampler's dominant cost).
        let v = logits.shape()[logits.shape().len() - 1];
        let kk = k.clamp(1, 32);
        if v == 0 {
            return Err(BackendError::Shape(
                "penalized_topk: empty logits row".into(),
            ));
        }
        let h = history.len();
        // History + histogram counts (u32).
        let mut hist_g: Option<cudarc::driver::CudaSlice<u32>> = None;
        if h > 0 {
            let mut hg = unsafe { self.stream.alloc::<u32>(h) }.map_err(map_err)?;
            self.stream.memcpy_htod(history, &mut hg).map_err(map_err)?;
            hist_g = Some(hg);
        }
        let mut counts = unsafe { self.stream.alloc::<u32>(v) }.map_err(map_err)?;
        self.stream.memset_zeros(&mut counts).map_err(map_err)?;
        if let Some(hg) = &hist_g {
            let f = self.function("hist_counts_u32")?;
            let cfg = LaunchConfig::for_num_elems(h as u32);
            let mut la = self.launcher(&f);
            la.arg(hg);
            la.arg(&counts);
            let hi = h as i32;
            la.arg(&hi);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        }
        // Scratch: per-thread heaps (256 × kk), max, sum.
        let mut heap_val = unsafe { self.stream.alloc::<f32>(256 * kk) }.map_err(map_err)?;
        let mut heap_idx = unsafe { self.stream.alloc::<u32>(256 * kk) }.map_err(map_err)?;
        let mut out_max = unsafe { self.stream.alloc::<f32>(1) }.map_err(map_err)?;
        let mut out_sum = unsafe { self.stream.alloc::<f32>(1) }.map_err(map_err)?;
        {
            let f = self.function("tts_topk_penalized_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut la = self.launcher(&f);
            la.arg(logits.as_cuda());
            la.arg(bias.as_cuda());
            la.arg(&counts);
            // The kernel only dereferences the history pointer when
            // ras_penalty applies AND h >= 2; pass a dummy when empty.
            let empty_hist: cudarc::driver::CudaSlice<u32> =
                unsafe { self.stream.alloc::<u32>(1) }.map_err(map_err)?;
            la.arg(hist_g.as_ref().unwrap_or(&empty_hist));
            let (vi, ki) = (v as i32, kk as i32);
            let hi = h as i32;
            let rw = ras_window as i32;
            la.arg(&hi);
            la.arg(&vi);
            la.arg(&ki);
            la.arg(&rep_penalty);
            la.arg(&ras_penalty);
            la.arg(&rw);
            la.arg(&temperature);
            la.arg(&mut heap_val);
            la.arg(&mut heap_idx);
            la.arg(&mut out_max);
            la.arg(&mut out_sum);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        }
        {
            let f = self.function("tts_topk_merge_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n = 256 * kk;
            let mut topk_val = unsafe { self.stream.alloc::<f32>(kk) }.map_err(map_err)?;
            let mut topk_idx = unsafe { self.stream.alloc::<u32>(kk) }.map_err(map_err)?;
            let mut la = self.launcher(&f);
            la.arg(&heap_val);
            la.arg(&heap_idx);
            let ni = n as i32;
            la.arg(&ni);
            let ki = kk as i32;
            la.arg(&ki);
            la.arg(&mut topk_val);
            la.arg(&mut topk_idx);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            let vals = self.stream.clone_dtoh(&topk_val).map_err(map_err)?;
            let idxs = self.stream.clone_dtoh(&topk_idx).map_err(map_err)?;
            let max = self.stream.clone_dtoh(&out_max).map_err(map_err)?[0];
            let sum = self.stream.clone_dtoh(&out_sum).map_err(map_err)?[0];
            let mut out: Vec<(u32, f32)> = Vec::with_capacity(kk);
            if !sum.is_finite() || sum <= 0.0 {
                let p = 1.0 / v as f32;
                for i in 0..kk.min(v) {
                    out.push((i as u32, p));
                }
                return Ok(out);
            }
            for i in 0..kk {
                let p = ((vals[i] - max).exp() / sum).max(0.0);
                out.push((idxs[i], p));
            }
            Ok(out)
        }
    }

    fn layernorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let rows = x.shape()[0];
        let hd = x.shape()[1] / h;
        let f = self.function("layernorm_head_f32")?;
        // One block per (row, head) — kernel indexes via blockIdx.(x, y).
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, h as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a67 = rows as i32;
        la.arg(&__a67);
        let __a68 = h as i32;
        la.arg(&__a68);
        let __a69 = hd as i32;
        la.arg(&__a69);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn mul_rows(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (rows, d) = (x.shape()[0], x.shape()[1]);
        let n = rows * d;
        let f = self.function("mul_rows_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a70 = rows as i32;
        la.arg(&__a70);
        let __a71 = d as i32;
        la.arg(&__a71);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn mul_vec(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (rows, d) = (x.shape()[0], x.shape()[1]);
        let n = rows * d;
        let f = self.function("mul_vec_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a72 = rows as i32;
        la.arg(&__a72);
        let __a73 = d as i32;
        la.arg(&__a73);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Декод-GEMV по весам ModelOpt NVFP4 (`nvfp4_rg16`, fmt 18): блок на
    /// выходную строку, потоки — по 16-элементным блокам строки. Веса уже
    /// лежат в device-памяти упакованными (`from_quantized`), `gs` — скаляр
    /// глобального скейла (для экспертов — свой на эксперта).
    fn mul_vec_nvfp4(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        global_scale: f32,
    ) -> Result<(), BackendError> {
        let Some(p) = w.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "mul_vec_nvfp4: веса не в packed-представлении".into(),
            ));
        };
        if p.fmt != 18 {
            return Err(BackendError::UnsupportedFormat(format!(
                "mul_vec_nvfp4: fmt {} вместо 18 (nvfp4_rg16)",
                p.fmt
            )));
        }
        let k = x.numel();
        let n = y.numel();
        // 32 веса на итерацию: uint4 (16 Б) по весам + u16 по скейлам.
        // Строка из k весов = 9k/16 байт; 16-байтное выравнивание строки
        // требует k % 256 == 0 (все формы Qwen4: 512/1024/2048/4096).
        if !k.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4: k={k} не кратен 256 (16-байтные загрузки строки)"
            )));
        }
        let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
        if p.row_bytes != want_rb {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4: row_bytes {} != {want_rb} для k={k}",
                p.row_bytes
            )));
        }
        let f = self.function("gemv_nvfp4_rg16_f32")?;
        // Один варп на строку: 8 варпов в блоке, сетка по строкам.
        const WARPS_PER_BLOCK: usize = 8;
        let grid = n.div_ceil(WARPS_PER_BLOCK);
        let block = 32 * WARPS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (grid as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32, rb32) = (n as i32, k as i32, p.row_bytes as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&p.data);
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&global_scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn glu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (rows, d) = (x.shape()[0], x.shape()[1] / 2);
        let n = rows * d;
        let f = self.function("glu_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a74 = rows as i32;
        la.arg(&__a74);
        let __a75 = d as i32;
        la.arg(&__a75);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn repeat(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let t_out = y.shape()[1];
        let n = b * t * d;
        let f = self.function("repeat_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a76 = b as i32;
        la.arg(&__a76);
        let __a77 = t as i32;
        la.arg(&__a77);
        let __a78 = t_out as i32;
        la.arg(&__a78);
        let __a79 = d as i32;
        la.arg(&__a79);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn add_scaled(
        &self,
        a: &Tensor,
        b: &Tensor,
        y: &Tensor,
        scale: f32,
    ) -> Result<(), BackendError> {
        let n = a.numel();
        let f = self.function("add_scaled_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a80 = n as i32;
        la.arg(&__a80);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn add_bias2d(&self, x: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let n = x.numel();
        let f = self.function("add_bias2d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a81 = n as i32;
        la.arg(&__a81);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    // ── GDN: свои ядра вместо CPU-фолбэка ────────────────────────────────
    // Дефолтные реализации Backend гоняли тензоры на хост и обратно на
    // каждом GDN-слое (48 из 64 у 27B): профиль дал 97 мс из 142 мс на
    // токен. Семантика — как у CPU-эталона в backend.rs.

    fn gdn_gates(
        &self,
        ba: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let shape = ba.shape().to_vec();
        let last = *shape
            .last()
            .ok_or_else(|| BackendError::Shape("gdn_gates: пустой вход".into()))?;
        if last % 2 != 0 {
            return Err(BackendError::Shape(format!(
                "gdn_gates: последняя ось {last} не 2·Hv"
            )));
        }
        let h = last / 2;
        let n = ba.numel() / 2;
        let mut out_shape = shape;
        let l = out_shape.len();
        out_shape[l - 1] = h;
        let g = self.zeros(out_shape.clone())?;
        let b = self.zeros(out_shape)?;
        let f = self.function("gdn_gates_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(ba.as_cuda());
        la.arg(dt_bias.as_cuda());
        la.arg(a.as_cuda());
        la.arg(g.as_cuda_mut());
        la.arg(b.as_cuda_mut());
        let (n32, h32) = (n as i32, h as i32);
        la.arg(&n32);
        la.arg(&h32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok((g, b))
    }

    /// GDN causal depthwise conv (составной путь t>1: conv → silu → split →
    /// l2norm). На CUDA раньше не было — дефолтный Backend гонял 37 МБ на
    /// слой через хост, и весь префилл упирался в 23 мс/слой.
    fn gdn_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let c = w.shape()[0];
        let k = w.shape()[1];
        if k < 2 {
            return Err(BackendError::Shape(format!("gdn_conv: свёртка k={k} < 2")));
        }
        let t = x.numel() / c;
        let y = self.zeros(x.shape().to_vec())?;
        let ns = self.zeros(vec![c, k - 1])?;
        let f = self.function("gdn_conv_seq_f32")?;
        let cfg = LaunchConfig::for_num_elems((t * c) as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        let (t32, c32, k32) = (t as i32, c as i32, k as i32);
        la.arg(&t32);
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        let f2 = self.function("gdn_conv_state_f32")?;
        let cfg2 = LaunchConfig::for_num_elems((c * (k - 1)) as u32);
        let mut la2 = self.launcher(&f2);
        la2.arg(x.as_cuda());
        la2.arg(state.as_cuda());
        la2.arg(ns.as_cuda_mut());
        la2.arg(&t32);
        la2.arg(&c32);
        la2.arg(&k32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok((y, ns))
    }

    /// Дождаться очереди устройства (inherent `CudaBackend::synchronize`).
    fn synchronize(&self) -> Result<(), BackendError> {
        CudaBackend::synchronize(self)
    }

    /// Bulk-хвост GDN на B слотов: conv+silu со стейтами на месте (в самом
    /// пакетном буфере) → l2norm q/k по головам → delta-rule со стейтами
    /// массивом указателей. Три запуска на слой на весь пакет вместо
    /// 2·B мелких (замер: по-слотовая секция при B=2 164 мс против 26 мс).
    fn gdn_batch_tail(
        &self,
        qkv: &Tensor,
        conv_w: &Tensor,
        conv_states: &[&Tensor],
        ssm_states: &[&Tensor],
        gate: &Tensor,
        beta: &Tensor,
        out: &Tensor,
        geom: &GdnBatchGeom,
    ) -> Result<bool, BackendError> {
        let b = conv_states.len();
        // S=128 — геометрия ядра; остальное уходит на по-слотовый путь.
        if b == 0 || ssm_states.len() != b || geom.s != 128 {
            return Ok(false);
        }
        let y = qkv.view(vec![b, geom.cq]);
        let conv_ptrs = self.ptr_array(conv_states)?;
        let ssm_ptrs = self.ptr_array(ssm_states)?;
        self.gdn_conv_silu_slots(&y, conv_w, &conv_ptrs, &y, b, geom.cq, geom.k)?;
        self.gdn_l2norm_rows(&y, &y, b, geom.s, 2 * geom.hk, geom.cq, geom.eps)?;
        self.gdn_delta_rule_slots(
            &y,
            0,
            geom.qk,
            2 * geom.qk,
            geom.cq,
            gate,
            beta,
            &ssm_ptrs,
            out,
            geom.inner,
            b,
            1,
            geom.hk,
            geom.hv,
        )?;
        Ok(true)
    }

    /// L2-нормировка по отрезкам длины hd (out-of-place, как CPU-эталон).
    fn gdn_l2norm(&self, x: &Tensor, hd: usize, eps: f32) -> Result<Tensor, BackendError> {
        let n = x.numel();
        if hd == 0 || !n.is_multiple_of(hd) {
            return Err(BackendError::Shape(format!(
                "gdn_l2norm: hd={hd} не делит numel={n}"
            )));
        }
        let y = self.zeros(x.shape().to_vec())?;
        let f = self.function("gdn_l2norm_out_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((n / hd) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(&eps);
        let hd32 = hd as i32;
        la.arg(&hd32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn gdn_conv_silu_split_norm(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
        c: usize,
        k: usize,
        hd: usize,
        qk: usize,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        if k < 2 {
            return Err(BackendError::Shape(format!(
                "gdn_conv_silu_split_norm: свёртка k={k} < 2"
            )));
        }
        if hd == 0 || !(2 * qk).is_multiple_of(hd) {
            return Err(BackendError::Shape(format!(
                "gdn_conv_silu_split_norm: hd={hd} не делит 2·qk={}",
                2 * qk
            )));
        }
        let y = self.zeros(vec![c])?;
        let ns = self.zeros(vec![c, k - 1])?;
        let f = self.function("gdn_conv_silu_f32")?;
        let cfg = LaunchConfig::for_num_elems(c as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(ns.as_cuda_mut());
        let (c32, k32) = (c as i32, k as i32);
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // L2-нормировка по сегментам длины hd (первый 2·qk выходa).
        let segs = (2 * qk) / hd;
        let f2 = self.function("gdn_l2norm_seg_f32")?;
        let cfg2 = LaunchConfig {
            grid_dim: (segs as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la2 = self.launcher(&f2);
        la2.arg(y.as_cuda_mut());
        la2.arg(&eps);
        let hd32 = hd as i32;
        la2.arg(&hd32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok((y, ns))
    }

    fn gdn_delta_rule(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        b: &Tensor,
        state: &Tensor,
        hk: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (hv, s) = (state.shape()[0], state.shape()[1]);
        if s != 128 {
            return Err(BackendError::Shape(format!(
                "gdn_delta_rule: CUDA-ядро реализовано для S=128 (state {s}); \
                 модель с другой геометрией GDN на CUDA пока не поддержана"
            )));
        }
        let t = v.numel() / (hv * s);
        let out = self.zeros(vec![t, hv, s])?;
        let f = self.function("gdn_delta_rule_chunk_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((s / 16) as u32, hv as u32, 1),
            block_dim: (32, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(g.as_cuda());
        la.arg(b.as_cuda());
        la.arg(state.as_cuda_mut());
        la.arg(out.as_cuda_mut());
        let (t32, hk32, hv32) = (t as i32, hk as i32, hv as i32);
        la.arg(&t32);
        la.arg(&hk32);
        la.arg(&hv32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // f32-тензор клонируется по Arc — это тот же буфер с обновлённым стейтом.
        Ok((out, state.clone()))
    }

    fn gdn_norm_gated(
        &self,
        x: &Tensor,
        z: &Tensor,
        w: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        let hd = w.numel();
        if hd == 0 || !x.numel().is_multiple_of(hd) {
            return Err(BackendError::Shape(format!(
                "gdn_norm_gated: hd={hd} не делит {} элементов",
                x.numel()
            )));
        }
        let rows = x.numel() / hd;
        let y = self.zeros(x.shape().to_vec())?;
        let f = self.function("gdn_norm_gated_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(z.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda_mut());
        let hd32 = hd as i32;
        la.arg(&hd32);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    // ── Inkling-2 (ADR-ИНК-1, этап 1.3): пять операций посещения ──
    // Раскладки и семантика — контракт CPU-дефолтов (src/backend.rs).

    fn inkling_rel_table(
        &self,
        r: &Tensor,
        bias: &Tensor,
        sink: &Tensor,
        nr: usize,
        x_ext: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, hnr) = (r.shape()[0], r.shape()[1]);
        let h = hnr / nr;
        let table = self.zeros(vec![x_ext + 1, h, t])?;
        let total = (x_ext + 1) * h * t;
        let f = self.function("inkling_rel_table_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(r.as_cuda());
        la.arg(bias.as_cuda());
        la.arg(sink.as_cuda());
        la.arg(table.as_cuda_mut());
        let (h32, nr32, t32, x32) = (h as i32, nr as i32, t as i32, x_ext as i32);
        la.arg(&h32);
        la.arg(&nr32);
        la.arg(&t32);
        la.arg(&x32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(table)
    }

    fn inkling_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (t, c) = (x.shape()[0], x.shape()[1]);
        let k = w.shape()[1];
        // hkv из формы dyn_taps [t, k·hkv]; без кранов передаём hkv = 1.
        let hkv = match dyn_taps {
            Some(d) => d.shape()[1] / k,
            None => 1,
        };
        let y = self.zeros(vec![t, c])?;
        let out_state = self.zeros(vec![c, k - 1])?;
        let total = t * c;
        let f = self.function("inkling_conv_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        // Нулевой указатель на месте отсутствующих кранов — контракт ядра.
        match dyn_taps {
            Some(d) => la.arg(d.as_cuda()),
            None => la.arg(&0u64),
        };
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        let (c32, k32, t32, hkv32) = (c as i32, k as i32, t as i32, hkv as i32);
        let has_dyn: i32 = if dyn_taps.is_some() { 1 } else { 0 };
        la.arg(&c32);
        la.arg(&k32);
        la.arg(&t32);
        la.arg(&hkv32);
        la.arg(&has_dyn);
        unsafe { la.launch(cfg) }.map_err(map_err)?;

        let st_total = c * (k - 1);
        let fr = self.function("inkling_conv_state_f32")?;
        let cfg2 = LaunchConfig {
            grid_dim: ((st_total as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la2 = self.launcher(&fr);
        la2.arg(x.as_cuda());
        la2.arg(state.as_cuda());
        la2.arg(out_state.as_cuda_mut());
        la2.arg(&c32);
        la2.arg(&k32);
        la2.arg(&t32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok((y, out_state))
    }

    fn inkling_control(
        &self,
        cur: &Tensor,
        msg: &Tensor,
        down: &Tensor,
        gain: &Tensor,
        forget: &Tensor,
    ) -> Result<Tensor, BackendError> {
        let (t, e) = (cur.shape()[0], cur.shape()[1]);
        let rank = gain.shape()[1];
        let y = self.zeros(vec![t, e])?;
        let f = self.function("inkling_control_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((rank + 256) * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(cur.as_cuda());
        la.arg(msg.as_cuda());
        la.arg(down.as_cuda());
        la.arg(gain.as_cuda());
        la.arg(forget.as_cuda());
        la.arg(y.as_cuda_mut());
        let (e32, r32) = (e as i32, rank as i32);
        la.arg(&e32);
        la.arg(&r32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn inkling_mix(
        &self,
        states: &Tensor,
        query: &Tensor,
        pick: Option<usize>,
    ) -> Result<Tensor, BackendError> {
        let (ns, t, e) = (states.shape()[0], states.shape()[1], states.shape()[2]);
        let nq = query.shape()[0];
        let (q0, nq_out) = match pick {
            Some(p) => {
                if p >= nq {
                    return Err(BackendError::Shape(format!(
                        "inkling_mix: pick={p} при nq={nq}"
                    )));
                }
                (p, 1usize)
            }
            None => (0, nq),
        };
        let u = self.zeros(vec![ns, t, e])?;
        let f = self.function("inkling_mix_norm_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((ns * t) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la = self.launcher(&f);
        la.arg(states.as_cuda());
        la.arg(u.as_cuda_mut());
        let (ns32, t32, e32) = (ns as i32, t as i32, e as i32);
        la.arg(&ns32);
        la.arg(&t32);
        la.arg(&e32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;

        let out = self.zeros(vec![nq_out, t, e])?;
        let fa = self.function("inkling_mix_apply_f32")?;
        let cfg2 = LaunchConfig {
            grid_dim: ((nq_out * t) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la2 = self.launcher(&fa);
        la2.arg(u.as_cuda());
        la2.arg(query.as_cuda());
        la2.arg(out.as_cuda_mut());
        let (q0_32, nqo32) = (q0 as i32, nq_out as i32);
        la2.arg(&ns32);
        la2.arg(&t32);
        la2.arg(&e32);
        la2.arg(&q0_32);
        la2.arg(&nqo32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok(if pick.is_some() {
            out.view(vec![t, e])
        } else {
            out
        })
    }

    fn inkling_clip_heads(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        heads: usize,
        dim: usize,
        t: f32,
    ) -> Result<Tensor, BackendError> {
        self.inkling_clip_heads_off(x, scale, heads, dim, t, 0)
    }

    /// Клип со смещением столбца (слитная проекция q‖rel): вход [rows, xstride],
    /// окно головы начинается с `off`, выход всегда [rows, heads·dim].
    /// Тот же контракт, что у OpenCL-реализации.
    fn inkling_clip_heads_off(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        heads: usize,
        dim: usize,
        t: f32,
        off: usize,
    ) -> Result<Tensor, BackendError> {
        let rows = x.shape()[0];
        let xstride = *x.shape().last().unwrap_or(&0);
        if off >= xstride || off + heads * dim > xstride {
            return Err(BackendError::Shape(format!(
                "inkling_clip_heads_off: окно [{off}, {off}+{}) вне входа шириной {xstride}",
                heads * dim
            )));
        }
        let y = self.zeros(vec![rows, heads * dim])?;
        let f = self.function("inkling_clip_heads_f32")?;
        let block = 256usize.min(dim.next_power_of_two().max(32));
        let cfg = LaunchConfig {
            grid_dim: ((rows * heads) as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        match scale {
            Some(sc) => la.arg(sc.as_cuda()),
            None => la.arg(&0u64),
        };
        la.arg(y.as_cuda_mut());
        let (h32, d32, xs32, off32) = (heads as i32, dim as i32, xstride as i32, off as i32);
        la.arg(&h32);
        la.arg(&d32);
        la.arg(&t);
        la.arg(&xs32);
        la.arg(&off32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn inkling_situ(
        &self,
        gu: &Tensor,
        f: usize,
        beta: f32,
        linear_beta: f32,
    ) -> Result<Tensor, BackendError> {
        let rows = gu.shape()[0];
        let y = self.zeros(vec![rows, f])?;
        let fk = self.function("inkling_situ_f32")?;
        let total = rows * f;
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let mut la = self.launcher(&fk);
        la.arg(gu.as_cuda());
        la.arg(y.as_cuda_mut());
        let (r32, f32v) = (rows as i32, f as i32);
        la.arg(&r32);
        la.arg(&f32v);
        la.arg(&beta);
        la.arg(&linear_beta);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn moe_route(
        &self,
        logits: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        k: usize,
        norm: bool,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (t, e) = (logits.shape()[0], logits.shape()[1]);
        if k == 0 || k > e || e > 4096 {
            return Err(BackendError::Shape(format!(
                "moe_route: k={k}, E={e} вне пределов (E ≤ 4096, 1 ≤ k ≤ E)"
            )));
        }
        let f = self.function("moe_route_f32")?;
        let block = 256usize;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: ((e + block) * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(logits.as_cuda());
        la.arg(ids.as_cuda_mut()); // ids — числа экспертов в f32-тензоре (см. контракт опа)
        la.arg(weights.as_cuda_mut());
        let (e32, k32) = (e as i32, k as i32);
        let norm32: i32 = if norm { 1 } else { 0 };
        la.arg(&e32);
        la.arg(&k32);
        la.arg(&norm32);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn inkling_expert_gemm(
        &self,
        a: &Tensor,
        experts: &Tensor,
        id: usize,
        out_rows: usize,
        row0: usize,
        n_rows: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let e = experts.shape()[0] / out_rows;
        if id >= e {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm: id={id} вне [0, {e})"
            )));
        }
        let y = self.zeros(vec![n_rows, out_rows])?;
        let f = self.function("inkling_expert_gemm_f32")?;
        // Этот f32-путь не менялся: блок на строку активации, поток на строку.
        let cfg = LaunchConfig {
            grid_dim: (n_rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(experts.as_cuda());
        la.arg(y.as_cuda_mut());
        let (t32, k32, n32, id32) = (t as i32, k as i32, out_rows as i32, id as i32);
        let r0 = row0 as i32;
        la.arg(&t32);
        la.arg(&r0);
        la.arg(&k32);
        la.arg(&n32);
        la.arg(&id32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_expert_gemm_q(
        &self,
        a: &Tensor,
        experts: &Tensor,
        id: usize,
        out_rows: usize,
        row0: usize,
        n_rows: usize,
        fmt: u32,
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let e = experts.shape()[0] / out_rows;
        if id >= e {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm_q: id={id} вне [0, {e})"
            )));
        }
        // Шаг строки — из общей таблицы форматов (см. inkling_experts_mv_q).
        let need = crate::dtype::WeightFormat::from_quant_fmt_code(fmt)
            .map(|f| f.row_bytes(k))
            .ok_or_else(|| {
                BackendError::UnsupportedFormat(format!(
                    "inkling_expert_gemm_q: неизвестный код формата {fmt}"
                ))
            })?;
        if row_bytes != need {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm_q: row_bytes={row_bytes} != {need} для fmt={fmt}, k={k}"
            )));
        }
        let y = self.zeros(vec![n_rows, out_rows])?;
        let f = self.function("inkling_expert_gemm_q_f32")?;
        // Блок на (строку весов, строку активации): out_rows×n_rows блоков.
        let cfg = LaunchConfig {
            grid_dim: (out_rows as u32, n_rows as u32, 1),
            block_dim: (256, 1, 1),
            // динамическая shared под выкладку строки весов (см. ядро)
            shared_mem_bytes: if fmt == 0 {
                0
            } else {
                row_bytes.min(32768) as u32
            },
        };
        // Плотный тензор экспертов должен быть в f32-обёртке ради указателя:
        // байты упакованного тензора идут через as_cuda_bytes.
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(experts.as_cuda_packed_bytes().ok_or_else(|| {
            BackendError::UnsupportedFormat("inkling_expert_gemm_q: эксперты не упакованы".into())
        })?);
        la.arg(y.as_cuda_mut());
        let (t32, r0, k32, n32) = (t as i32, row0 as i32, k as i32, out_rows as i32);
        let (id32, fmt32, rb32) = (id as i32, fmt as i32, row_bytes as i32);
        la.arg(&t32);
        la.arg(&r0);
        la.arg(&k32);
        la.arg(&n32);
        la.arg(&id32);
        la.arg(&fmt32);
        la.arg(&rb32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_experts_mv_q(
        &self,
        a: &Tensor,
        experts: &Tensor,
        ids: &Tensor,
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        per_slot: bool,
        fmt: u32,
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        let k = a.shape()[1];
        let e = experts.shape()[0] / out_rows;
        if ids.numel() < n_pairs {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: ids {} < {n_pairs}",
                ids.numel()
            )));
        }
        // Ожидаемый шаг строки — из общей таблицы форматов (dtype::block),
        // а не из локального match: иначе каждый новый формат надо
        // прописывать в двух местах и легко получить тихий рассинхрон.
        let need = crate::dtype::WeightFormat::from_quant_fmt_code(fmt)
            .map(|f| f.row_bytes(k))
            .ok_or_else(|| {
                BackendError::UnsupportedFormat(format!(
                    "inkling_experts_mv_q: неизвестный код формата {fmt}"
                ))
            })?;
        if row_bytes != need {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: row_bytes={row_bytes} != {need} для fmt={fmt}, k={k}"
            )));
        }
        let _ = e;
        let y = self.zeros(vec![n_pairs, out_rows])?;
        // f32-веса — отдельное ядро с типизированным указателем (PTX не
        // принимает байтовый параметр для float-данных).
        let f = self.function(if fmt == 0 {
            "inkling_experts_mv_plain_f32"
        } else {
            "inkling_experts_mv_q_f32"
        })?;
        // Блок на СТРОКУ весов (RPB=1 в ядре: 8 строк на блок пробовал —
        // чуть хуже), поток на k: n×n_pairs блоков. Прежняя схема (блок на
        // пару, поток на строку, весь k в одном потоке) давала на декоде
        // 8 блоков — 0.02% пика. Динамическая shared — под коалесцированную
        // выкладку строки весов (ядро решает: ≤32 КБ и fmt != 0).
        let cfg = LaunchConfig {
            grid_dim: (out_rows as u32, n_pairs as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: if fmt == 0 {
                0
            } else {
                row_bytes.min(32768) as u32
            },
        };
        // ids для роутера лежат в f32-тензоре (см. контракт inkling_route).
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        if fmt != 0 {
            la.arg(experts.as_cuda_packed_bytes().ok_or_else(|| {
                BackendError::UnsupportedFormat(
                    "inkling_expert_gemm_q: эксперты не упакованы".into(),
                )
            })?);
        } else {
            la.arg(experts.as_cuda());
        }
        la.arg(ids.as_cuda());
        la.arg(y.as_cuda_mut());
        let (ku32, k32, n32) = (k_used as i32, k as i32, out_rows as i32);
        let per32 = if per_slot { 1i32 } else { 0 };
        la.arg(&ku32);
        la.arg(&k32);
        la.arg(&n32);
        la.arg(&per32);
        let (fmt32, rb32) = (fmt as i32, row_bytes as i32);
        if fmt != 0 {
            la.arg(&fmt32);
            la.arg(&rb32);
        }
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn inkling_moe_acc(
        &self,
        src: &Tensor,
        w: &Tensor,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        let acc = self.zeros(vec![t, e])?;
        let f = self.function("inkling_moe_acc_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(src.as_cuda());
        la.arg(w.as_cuda());
        la.arg(acc.as_cuda_mut());
        let (k32, e32) = (k as i32, e as i32);
        la.arg(&k32);
        la.arg(&e32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(acc)
    }

    fn inkling_route(
        &self,
        logits: &Tensor,
        bias: Option<&Tensor>,
        ids: &Tensor,
        weights: &Tensor,
        k: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (t, e) = (logits.shape()[0], logits.shape()[1]);
        if k == 0 || k > e || e > 4096 {
            return Err(BackendError::Shape(format!(
                "inkling_route: k={k}, E={e} вне пределов (E ≤ 4096, 1 ≤ k ≤ E)"
            )));
        }
        let f = self.function("inkling_route_f32")?;
        let block = 256usize;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (2 * e * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(logits.as_cuda());
        match bias {
            Some(b) => la.arg(b.as_cuda()),
            None => la.arg(&0u64),
        };
        la.arg(ids.as_cuda_mut()); // ids — числа экспертов в f32-тензоре (см. контракт опа)
        la.arg(weights.as_cuda_mut());
        let (e32, k32) = (e as i32, k as i32);
        la.arg(&e32);
        la.arg(&k32);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_attn(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        table: &Tensor,
        h: usize,
        hkv: usize,
        d: usize,
        x_ext: usize,
        pos0: usize,
        t: usize,
        window: Option<usize>,
        s_keys: usize,
    ) -> Result<Tensor, BackendError> {
        if s_keys < pos0 + t {
            return Err(BackendError::Shape(format!(
                "inkling_attn: KV {s_keys} короче pos0+t = {}",
                pos0 + t
            )));
        }
        let o = self.zeros(vec![t, h * d])?;
        let f = self.function("inkling_attn_f32")?;
        // Блок ≥ 128 потоков (d обычно 128) и ≥ s_keys не требуется —
        // ключи идут шагом blockDim; shared: логиты + суммы.
        let block = 256usize;
        let cfg = LaunchConfig {
            grid_dim: ((t * h) as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: ((s_keys + block) * 4) as u32,
        };
        if cfg.shared_mem_bytes as usize > 48 * 1024 {
            return Err(BackendError::UnsupportedFormat(format!(
                "inkling_attn: shared {} Б при s_keys={s_keys} больше 48 КБ — \
                 нужен чанковый вариант (этап 1.4)",
                cfg.shared_mem_bytes
            )));
        }
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(table.as_cuda());
        la.arg(o.as_cuda_mut());
        let (h32, hkv32, d32, x32) = (h as i32, hkv as i32, d as i32, x_ext as i32);
        let (pos32, t32, s32, w32) = (
            pos0 as i32,
            t as i32,
            s_keys as i32,
            window.unwrap_or(0) as i32,
        );
        la.arg(&h32);
        la.arg(&hkv32);
        la.arg(&d32);
        la.arg(&x32);
        la.arg(&pos32);
        la.arg(&t32);
        la.arg(&s32);
        la.arg(&w32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(o)
    }

    fn attn_ar(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<(), BackendError> {
        let (b, tq, _) = (q.shape()[0], q.shape()[1], q.shape()[2]);
        let tkv = k.shape()[1];
        let n_rep = n_heads / kv_heads;
        // D8 (mirror of the CPU oracle): the mask is indexed as [tq, tkv] —
        // a too-small mask would read OOB device memory (garbage bias, no
        // panic to catch it on the GPU).
        if let Some(m) = mask
            && m.numel() < tq * tkv
        {
            return Err(BackendError::Shape(format!(
                "attn_ar: mask numel {} < tq·tkv {tq}·{tkv}",
                m.numel()
            )));
        }
        // Q20: the v4 kernel stages one warp per 32 columns in an 8-warp
        // block — hd > 256 would overflow sh_p[8][64] (and nwarps > 8).
        if hd > 256 {
            return Err(BackendError::UnsupportedFormat(format!(
                "attn_ar: head_dim {hd} > 256 not supported by attn_ar_v4"
            )));
        }
        if tkv == 0 {
            // Q24: zero the output — a stale pool buffer must not come back
            // as "attention result" for an empty cache.
            self.stream.memset_zeros(y.as_cuda_mut()).map_err(map_err)?;
            return Ok(());
        }
        // Two-kernel warp-chunked attention (attn_ar_v4): each (chunk, warp)
        // writes a 34-f32 partial (max, sum-exp, weighted-V[32]) with ZERO
        // block-level syncs in the hot loop; attn_ar_v4_combine merges them.
        let nwarps = hd.div_ceil(32);
        let nchunks = tkv.div_ceil(64).max(1);
        // CUDA grid.z is limited to 65535 — a huge batch × chunk product
        // would fail the launch with CUDA_ERROR_INVALID_VALUE (or be
        // silently truncated by a wrap in the cast) instead of Err.
        let grid_z = b * nchunks;
        if grid_z > 65535 {
            return Err(BackendError::Shape(format!(
                "attn_ar: grid.z {grid_z} (b={b} · nchunks={nchunks}) exceeds the CUDA limit 65535"
            )));
        }
        let scratch = self.take_pooled(b * tq * n_heads * nchunks * nwarps * 34)?;
        // K/V storage dtype: 0=f32, 1=f16/bf16, 2=q8_0 — the v4 kernels
        // dequantize inline on read (f16 → float, q8_0 block-scale).
        let kfmt = match &k.inner {
            crate::backend::TensorInner::Cuda(_) => 0,
            crate::backend::TensorInner::CudaF16(_) | crate::backend::TensorInner::CudaBF16(_) => 1,
            crate::backend::TensorInner::CudaI8 { .. } => 2,
            _ => unreachable!(),
        };
        let vfmt = match &v.inner {
            crate::backend::TensorInner::Cuda(_) => 0,
            crate::backend::TensorInner::CudaF16(_) | crate::backend::TensorInner::CudaBF16(_) => 1,
            crate::backend::TensorInner::CudaI8 { .. } => 2,
            _ => unreachable!(),
        };
        // P18b: the v4 kernels have f32/f16/q8_0 KV variants ONLY (KV_READ
        // decodes __half2float for fmt=1). A CudaBF16 K/V buffer must never
        // be passed to the f16 kernel — bf16 and f16 are different exponent
        // layouts, so every value would decode as garbage. There is no
        // bf16→f16 conversion kernel (cast_f32_f16/cast_f32_bf16 both read
        // f32) and the cache-creation path is f32/f16/q8_0 only, so a bf16
        // KV cache cannot exist; refuse loudly if one ever appears (same
        // contract as kv_update's P18a guard).
        if matches!(k.inner, crate::backend::TensorInner::CudaBF16(_))
            || matches!(v.inner, crate::backend::TensorInner::CudaBF16(_))
        {
            return Err(BackendError::UnsupportedFormat(
                "attn_ar: bf16 KV storage is not supported on CUDA (no bf16 kernel — the f16 kernels would decode bf16 bits as f16)".into(),
            ));
        }
        // Префилл на f16-тензорных ядрах: score материализуется, но GEMM идёт
        // на tensor cores. Основной путь; отключается CUDA_NO_ATTN_BLAS.
        // Не взялись (бюджет/формат/нет cuBLAS) — падаем на тайловое ядро.
        if tq >= 32
            && !crate::flags::cuda_no_attn_blas()
            && hd <= 256
            && hd.is_multiple_of(8)
            && n_heads.is_multiple_of(kv_heads)
            && let (
                crate::backend::TensorInner::CudaF16(k16),
                crate::backend::TensorInner::CudaF16(v16),
            ) = (&k.inner, &v.inner)
            && self.attn_prefill_blas(q, k16, v16, mask, y, tq, tkv, n_heads, kv_heads, hd)?
        {
            return Ok(());
        }
        // Префилл: тайловое внимание (8 запросов одной головы, K/V в shared,
        // онлайн-softmax) — attn_ar_v4 перечитывает весь KV на каждую пару
        // (запрос, голова), на 4.8K это O(K²) глобального трафика.
        if tq >= 8
            && hd <= 256
            && hd.is_multiple_of(32)
            && n_heads.is_multiple_of(kv_heads)
            && !crate::flags::cuda_no_attn_tiled()
            && let (
                crate::backend::TensorInner::CudaF16(k16),
                crate::backend::TensorInner::CudaF16(v16),
            ) = (&k.inner, &v.inner)
        {
            let f = self.function("attn_prefill_tiled_f16")?;
            // Kt (hd·66 f16) + Vt (64·hd f16) — dynamic shared.
            let smem = (hd * (64 + 2) + 64 * hd) * 2;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: (tq.div_ceil(16) as u32, n_heads as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            let (mslice, has_mask) = match mask {
                Some(m) => (m.as_cuda(), 1i32),
                None => (q.as_cuda(), 0i32),
            };
            let q_stride = q.shape()[2] as i32;
            let kv_stride = (kv_heads * hd) as i32;
            let (tq32, tkv32) = (tq as i32, tkv as i32);
            let (nh32, nkv32, hd32) = (n_heads as i32, kv_heads as i32, hd as i32);
            let mut la = self.launcher(&f);
            la.arg(q.as_cuda());
            la.arg(k16);
            la.arg(v16);
            la.arg(mslice);
            la.arg(y.as_cuda_mut());
            la.arg(&tq32);
            la.arg(&tkv32);
            la.arg(&nh32);
            la.arg(&nkv32);
            la.arg(&hd32);
            la.arg(&q_stride);
            la.arg(&kv_stride);
            la.arg(&has_mask);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            return Ok(());
        }
        let fname: &'static str = match (kfmt, vfmt) {
            (0, 0) => "attn_ar_v4_f32f32",
            (0, 1) => "attn_ar_v4_f32f16",
            (0, 2) => "attn_ar_v4_f32q8",
            (1, 0) => "attn_ar_v4_f16f32",
            (1, 1) => "attn_ar_v4_f16f16",
            (1, 2) => "attn_ar_v4_f16q8",
            (2, 0) => "attn_ar_v4_q8f32",
            (2, 1) => "attn_ar_v4_q8f16",
            (2, 2) => "attn_ar_v4_q8q8",
            _ => unreachable!(),
        };
        let f = self.function(fname)?;
        // N (iter-10): size the block to the ACTIVE warps (nwarps = hd/32) —
        // the old fixed 256-thread block left 4 of 8 warps idle at hd=128
        // (the real qwen3/DFlash dim) — half the issue slots wasted on a
        // latency-bound kernel.
        let block_w = (nwarps * 32).max(32) as u32;
        let cfg = LaunchConfig {
            grid_dim: (tq as u32, n_heads as u32, (b * nchunks) as u32),
            block_dim: (block_w, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        match &k.inner {
            crate::backend::TensorInner::Cuda(_) => {
                la.arg(k.as_cuda());
            }
            crate::backend::TensorInner::CudaF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaBF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaI8 { data, .. } => {
                la.arg(data);
            }
            _ => unreachable!(),
        }
        match &v.inner {
            crate::backend::TensorInner::Cuda(_) => {
                la.arg(v.as_cuda());
            }
            crate::backend::TensorInner::CudaF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaBF16(b) => {
                la.arg(b);
            }
            crate::backend::TensorInner::CudaI8 { data, .. } => {
                la.arg(data);
            }
            _ => unreachable!(),
        }
        if let Some(m) = mask {
            la.arg(m.as_cuda());
        } else {
            la.arg(q.as_cuda()); // dummy — kernel guards via has_mask
        }
        la.arg(&scratch);
        let __a84 = b as i32;
        la.arg(&__a84);
        let __a85 = tq as i32;
        la.arg(&__a85);
        let __a86 = tkv as i32;
        la.arg(&__a86);
        let __a87 = n_heads as i32;
        la.arg(&__a87);
        let __a88 = kv_heads as i32;
        la.arg(&__a88);
        let __a89 = hd as i32;
        la.arg(&__a89);
        let __a90 = n_rep as i32;
        la.arg(&__a90);
        let has_mask = if mask.is_some() { 1i32 } else { 0i32 };
        la.arg(&has_mask);
        let nw32 = nwarps as i32;
        la.arg(&nw32);
        let nc32 = nchunks as i32;
        la.arg(&nc32);
        // Block scales for q8_0 K/V (dummy f32 slice for non-q8 — unused;
        // a per-call alloc of 4 bytes is cheaper than a borrow juggle).
        let dummy = self.take_pooled(1)?;
        let dummy2 = dummy.clone();
        match &k.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy);
            }
        }
        match &v.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy2);
            }
        }
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // C6: return the dummy scales to the pool — they leaked per call.
        lock_poison_resilient(&self.pool)
            .entry(1)
            .or_default()
            .push(dummy);
        // Merge the partials into the output.
        let f = self.function("attn_ar_v4_combine")?;
        let cfg = LaunchConfig {
            grid_dim: (tq as u32, n_heads as u32, b as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(&scratch);
        la.arg(y.as_cuda_mut());
        la.arg(&__a84);
        la.arg(&__a85);
        let nh32 = n_heads as i32;
        la.arg(&nh32);
        let hd32 = hd as i32;
        la.arg(&hd32);
        la.arg(&nw32);
        la.arg(&nc32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // Q19: return the scratch to the pool WITH the byte/per-bucket caps
        // (the old code pushed unconditionally via `.unwrap()` — a poisoned
        // lock aborted the process, and unbounded buckets grew VRAM on long
        // generations: every new tkv created a new bucket entry forever).
        push_capped(&self.pool, scratch, 4);
        Ok(())
    }

    fn mhsa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sc: &Tensor,
        mask: Option<&Tensor>,
        mode: u32,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        // mode 0 = leader (scores → SC + mask), 1 = non-leader (reuse SC),
        // 2 = uniform (mean V) — matches the Metal kernel.
        let (b, t, d) = (q.shape()[0], q.shape()[1], q.shape()[2]);
        let h = sc.shape()[1];
        let hd = d / h;
        // D8 (mirror of the CPU oracle): the mask is indexed as [t, t] — a
        // too-small mask would read OOB device memory.
        if let Some(m) = mask
            && m.numel() < t * t
        {
            return Err(BackendError::Shape(format!(
                "mhsa: mask numel {} < t·t {t}·{t}",
                m.numel()
            )));
        }
        let f = self.function("mhsa_f32")?;
        // 3D grid: (b, h, t) — one block per (batch, head, query).
        let cfg = LaunchConfig {
            grid_dim: (b as u32, h as u32, t as u32),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(sc.as_cuda());
        if let Some(m) = mask {
            la.arg(m.as_cuda());
        } else {
            la.arg(q.as_cuda()); // dummy — kernel guards via has_mask
        }
        la.arg(y.as_cuda());
        let __a91 = b as i32;
        la.arg(&__a91);
        let __a92 = t as i32;
        la.arg(&__a92);
        let __a93 = h as i32;
        la.arg(&__a93);
        let __a94 = hd as i32;
        la.arg(&__a94);
        let __a95 = mode as i32;
        la.arg(&__a95);
        let has_mask = if mask.is_some() { 1i32 } else { 0i32 };
        la.arg(&has_mask);
        // Block scales for q8_0 K/V (dummy f32 slice for non-q8 — unused;
        // a per-call alloc of 4 bytes is cheaper than a borrow juggle).
        let dummy = self.take_pooled(1)?;
        let dummy2 = dummy.clone();
        match &k.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy);
            }
        }
        match &v.inner {
            crate::backend::TensorInner::CudaI8 { scale, .. } => {
                la.arg(scale);
            }
            _ => {
                la.arg(&dummy2);
            }
        }
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
        // C6: return the dummy scales to the pool (they leaked per call).
        lock_poison_resilient(&self.pool)
            .entry(1)
            .or_default()
            .push(dummy);
        Ok(())
    }

    fn mhsa_rel_pos(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        qp: &Tensor,
        p: &Tensor,
        u: &Tensor,
        vb: &Tensor,
        y: &Tensor,
        wfull: Option<&Tensor>,
        dk: usize,
        dp: usize,
        mode: u32,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (t, d) = (q.shape()[0], q.shape()[1]);
        let h = d / dk;
        // The kernel stages per-chunk score rows in
        // `__shared__ float scs[Q][2048]` — T > 2048 would index past the
        // shared array (OOB). Guard before launch (the CPU reference errors
        // on the same contract).
        if t > 2048 {
            return Err(BackendError::Shape(format!(
                "mhsa_rel_pos: T {t} exceeds the kernel's 2048-element shared-memory score limit"
            )));
        }
        // The kernel's weighted-V stage is one thread per column in a
        // 256-thread block (`if (tid < dk)`) — dk > 256 would SILENTLY DROP
        // the columns past 256 instead of failing. Real callers use
        // dk ≤ 128 (NeMo/zipformer); refuse anything larger loudly.
        if dk > 256 {
            return Err(BackendError::Shape(format!(
                "mhsa_rel_pos: dk {dk} exceeds the kernel's 256-thread weighted-V limit"
            )));
        }
        let f = self.function("mhsa_rel_pos_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t.div_ceil(4) as u32, h as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(qp.as_cuda());
        la.arg(p.as_cuda());
        la.arg(u.as_cuda());
        la.arg(vb.as_cuda());
        la.arg(y.as_cuda_mut());
        if let Some(w) = wfull {
            la.arg(w.as_cuda_mut());
        } else {
            la.arg(y.as_cuda()); // dummy pointer — never NULL, see has_wfull below (O4)
        }
        let t32 = t as i32;
        la.arg(&t32);
        let dk32 = dk as i32;
        la.arg(&dk32);
        let dp32 = dp as i32;
        la.arg(&dp32);
        let h32 = h as i32;
        la.arg(&h32);
        let m32 = mode as i32;
        la.arg(&m32);
        la.arg(&scale);
        // O4: the kernel must know whether the wfull pointer is REAL — the
        // dummy above is never NULL, and the old `wfull != NULL` guard made
        // wfull=None (NeMo mode 0) write post-softmax weights into the
        // output buffer y (concurrent blocks raced it; OOB past y when T > d).
        let has_wfull = i32::from(wfull.is_some());
        la.arg(&has_wfull);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn mhsa_apply_weights(
        &self,
        w: &Tensor,
        x: &Tensor,
        y: &Tensor,
        vh: usize,
    ) -> Result<(), BackendError> {
        let (t, d) = (x.shape()[0], x.shape()[1]);
        let h = d / vh;
        let f = self.function("mhsa_apply_weights_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (1, h as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(w.as_cuda());
        la.arg(x.as_cuda());
        la.arg(y.as_cuda_mut());
        let t32 = t as i32;
        la.arg(&t32);
        let vh32 = vh as i32;
        la.arg(&vh32);
        let h32 = h as i32;
        la.arg(&h32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn uniform_attn(&self, v: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (b, t, c) = (v.shape()[0], v.shape()[1], v.shape()[2]);
        let n = b * c;
        let f = self.function("uniform_attn_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(v.as_cuda());
        la.arg(y.as_cuda());
        let __a96 = b as i32;
        la.arg(&__a96);
        let __a97 = t as i32;
        la.arg(&__a97);
        let __a98 = c as i32;
        la.arg(&__a98);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn kv_shifted(&self, buf: &Tensor, shift: usize, pos: usize) -> Result<Tensor, BackendError> {
        let (b, cap, d) = (buf.shape()[0], buf.shape()[1], buf.shape()[2]);
        let _shape = buf.shape().to_vec();
        let (bi, si, pi, di, ci) = (b as i32, shift as i32, pos as i32, d as i32, cap as i32);
        // In-place shift on the same buffer (the regions are disjoint;
        // the kernels write through the handle — the returned tensor is a
        // shallow clone of the mutated buffer).
        match &buf.inner {
            crate::backend::TensorInner::Cuda(_) => {
                let f = self.function("kv_shift_f32")?;
                let cfg = LaunchConfig::for_num_elems((b * (pos - shift) * d) as u32);
                let mut la = self.launcher(&f);
                la.arg(buf.as_cuda());
                la.arg(&bi);
                la.arg(&si);
                la.arg(&pi);
                la.arg(&di);
                la.arg(&ci);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(buf.clone())
            }
            crate::backend::TensorInner::CudaF16(s) => {
                let f = self.function("kv_shift_f16")?;
                let cfg = LaunchConfig::for_num_elems((b * (pos - shift) * d) as u32);
                let mut la = self.launcher(&f);
                la.arg(s);
                la.arg(&bi);
                la.arg(&si);
                la.arg(&pi);
                la.arg(&di);
                la.arg(&ci);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(buf.clone())
            }
            crate::backend::TensorInner::CudaI8 { data, scale } => {
                let f = self.function("kv_shift_q8")?;
                let cfg = LaunchConfig::for_num_elems((b * (pos - shift) * d) as u32);
                let mut la = self.launcher(&f);
                la.arg(data);
                la.arg(scale);
                la.arg(&bi);
                la.arg(&si);
                la.arg(&pi);
                la.arg(&di);
                la.arg(&ci);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(buf.clone())
            }
            _ => Err(BackendError::Shape(format!(
                "kv_shifted: unsupported storage {:?}",
                buf.dtype
            ))),
        }
    }

    fn kv_rerotated(
        &self,
        k: &Tensor,
        shift: usize,
        head_dim: usize,
        theta: f32,
        mrope_sections: Option<[usize; 4]>,
    ) -> Result<Tensor, BackendError> {
        let (b, cap, d) = (k.shape()[0], k.shape()[1], k.shape()[2]);
        let nheads = d / head_dim;
        let pairs = head_dim / 2;
        let _shape = k.shape().to_vec();
        // The rotation table (hd/2 entries): angle_i = −shift·theta^(−2i/hd).
        let mut cos_tab = vec![0.0f32; pairs];
        let mut sin_tab = vec![0.0f32; pairs];
        for pi in 0..pairs {
            let ang = -(shift as f32) * theta.powf(-2.0 * pi as f32 / head_dim as f32);
            cos_tab[pi] = ang.cos();
            sin_tab[pi] = ang.sin();
        }
        let cos_g = self.from_cpu_f32(&cos_tab, vec![pairs])?;
        let sin_g = self.from_cpu_f32(&sin_tab, vec![pairs])?;
        let total = b * cap * nheads * pairs;
        let (bi, ci, hdi, nhi, si, pai) = (
            b as i32,
            cap as i32,
            head_dim as i32,
            nheads as i32,
            shift as i32,
            pairs as i32,
        );
        let (s0, s1, s2, sect_dims) = mrope_sections
            .map(|s| {
                (
                    s[0] as i32,
                    s[1] as i32,
                    s[2] as i32,
                    (s[0] + s[1] + s[2]) as i32,
                )
            })
            .unwrap_or((0, 0, 0, 0));
        match &k.inner {
            crate::backend::TensorInner::Cuda(_) => {
                let f = self.function("kv_rerotate_f32")?;
                let cfg = LaunchConfig::for_num_elems(total as u32);
                let mut la = self.launcher(&f);
                la.arg(k.as_cuda());
                la.arg(cos_g.as_cuda());
                la.arg(sin_g.as_cuda());
                la.arg(&bi);
                la.arg(&ci);
                la.arg(&hdi);
                la.arg(&nhi);
                la.arg(&si);
                la.arg(&pai);
                la.arg(&s0);
                la.arg(&s1);
                la.arg(&s2);
                la.arg(&sect_dims);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(k.clone())
            }
            crate::backend::TensorInner::CudaF16(s) => {
                let f = self.function("kv_rerotate_f16")?;
                let cfg = LaunchConfig::for_num_elems(total as u32);
                let mut la = self.launcher(&f);
                la.arg(s);
                la.arg(cos_g.as_cuda());
                la.arg(sin_g.as_cuda());
                la.arg(&bi);
                la.arg(&ci);
                la.arg(&hdi);
                la.arg(&nhi);
                la.arg(&si);
                la.arg(&pai);
                la.arg(&s0);
                la.arg(&s1);
                la.arg(&s2);
                la.arg(&sect_dims);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(k.clone())
            }
            crate::backend::TensorInner::CudaI8 { data, scale } => {
                let f = self.function("kv_rerotate_q8")?;
                let cfg = LaunchConfig::for_num_elems((b * cap * nheads) as u32);
                let mut la = self.launcher(&f);
                la.arg(data);
                la.arg(scale);
                la.arg(cos_g.as_cuda());
                la.arg(sin_g.as_cuda());
                la.arg(&bi);
                la.arg(&ci);
                la.arg(&hdi);
                la.arg(&nhi);
                la.arg(&si);
                la.arg(&s0);
                la.arg(&s1);
                la.arg(&s2);
                la.arg(&sect_dims);
                unsafe { la.launch(cfg).map_err(map_err)? };
                Ok(k.clone())
            }
            _ => Err(BackendError::Shape(format!(
                "kv_rerotated: unsupported storage {:?}",
                k.dtype
            ))),
        }
    }

    /// CUDA has no nonzero-offset views (`view_offset` panics by design), so
    /// the row read/write pair copies device-side instead. Both are tiny
    /// (one head row per call) and only the offset differs from Metal.
    fn row_view(
        &self,
        x: &Tensor,
        rows: usize,
        d: usize,
        row: usize,
    ) -> Result<Tensor, BackendError> {
        let n: usize = x.shape().iter().product();
        if n != rows * d || row >= rows {
            return Err(BackendError::Shape(format!(
                "row_view: {:?} is not ({rows}, {d}) or row {row} out of range",
                x.shape()
            )));
        }
        let crate::backend::TensorInner::Cuda(_) = &x.inner else {
            return Err(BackendError::UnsupportedFormat(
                "row_view: non-CUDA tensor on the CUDA backend".into(),
            ));
        };
        let dst = self.take_pooled(d)?;
        let f = self.function("copy_tail_f32")?;
        let cfg = LaunchConfig::for_num_elems(d as u32);
        let off = (row * d) as i32;
        let d32 = d as i32;
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&dst);
        la.arg(&off);
        la.arg(&d32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(Tensor::from_cuda(self.wrap_pooled(dst), vec![1, 1, d]))
    }

    fn row_write(&self, dst: &Tensor, src: &Tensor, row: usize) -> Result<(), BackendError> {
        let d = dst.shape()[2];
        if src.shape() != [1, 1, d] {
            return Err(BackendError::Shape(format!(
                "row_write: src {:?} is not (1, 1, {d})",
                src.shape()
            )));
        }
        let cap = dst.shape()[1];
        if row >= cap {
            return Err(BackendError::Shape(format!(
                "row_write: row {row} outside (1, {cap}, {d})"
            )));
        }
        if let (crate::backend::TensorInner::Cuda(_), crate::backend::TensorInner::Cuda(_)) =
            (&dst.inner, &src.inner)
        {
            let f = self.function("copy_into_f32")?;
            let cfg = LaunchConfig::for_num_elems(d as u32);
            let off = (row * d) as i32;
            let d32 = d as i32;
            let mut la = self.launcher(&f);
            la.arg(src.as_cuda());
            la.arg(dst.as_cuda());
            la.arg(&off);
            la.arg(&d32);
            return unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err);
        }
        Err(BackendError::UnsupportedFormat(
            "row_write: non-CUDA tensor on the CUDA backend".into(),
        ))
    }

    fn kv_update(&self, dst: &Tensor, src: &Tensor, pos: usize) -> Result<(), BackendError> {
        let (b, tq, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
        // K44: the q8_0 KV format stores one f32 scale per 32-element
        // block — a head_dim not divisible by 32 would silently drop the
        // tail elements in kv_update_q8 (the make_kv_tensor q8_0 branch
        // already rejects this; the update path must too).
        if matches!(dst.inner, crate::backend::TensorInner::CudaI8 { .. }) && d % 32 != 0 {
            return Err(BackendError::Shape(format!(
                "kv_update q8_0: head_dim {d} not a multiple of 32"
            )));
        }
        let cap = dst.shape()[1];
        // Mirror of the CPU reference guard: dst (B, cap, D), src (B, Tq, D)
        // — pos + tq must fit within the capacity (the kernel writes rows
        // [pos, pos+tq) of dst; past-cap rows would be OOB) and the batches
        // must match: a mismatched dst batch would let the kernel write past
        // the dst buffer (silent OOB on the GPU, where the CPU slice-copy
        // would panic).
        if dst.shape()[0] != b || dst.shape()[2] != d || pos + tq > cap {
            return Err(BackendError::Shape(format!(
                "kv_update: dst batch {} / dim {} != src batch {b} / dim {d}, or pos {pos} + tq {tq} > cap {cap}",
                dst.shape()[0],
                dst.shape()[2]
            )));
        }
        let n = b * tq * d;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let k32 = b as i32;
        let t32 = tq as i32;
        let p32 = pos as i32;
        let d32 = d as i32;
        let c32 = cap as i32;
        // P18a: bf16 KV storage has no real kernels — the old (f32→bf16)
        // arm ran the f16 kernel (f16 bits written into a bf16 buffer →
        // garbage on read), (bf16→f16) did a raw 16-bit copy (different
        // exponent layouts) and (bf16→bf16) fell into the generic Err.
        // Fail loudly until a proper __float2bfloat16 kernel exists.
        if matches!(src.inner, crate::backend::TensorInner::CudaBF16(_))
            || matches!(dst.inner, crate::backend::TensorInner::CudaBF16(_))
        {
            return Err(BackendError::UnsupportedFormat(
                "kv_update: bf16 KV storage is not supported on CUDA (no bf16 kernel — the f16 kernels corrupted cross-format data)".into(),
            ));
        }
        // Explicit per-pair branches: writes quantize (f32 → f16/q8_0),
        // grows copy in the same format (f16→f16, q8_0→q8_0).
        match (&src.inner, &dst.inner) {
            (crate::backend::TensorInner::Cuda(_), crate::backend::TensorInner::Cuda(_)) => {
                let f = self.function("kv_update_f32")?;
                let mut la = self.launcher(&f);
                la.arg(src.as_cuda());
                la.arg(dst.as_cuda());
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (crate::backend::TensorInner::Cuda(_), crate::backend::TensorInner::CudaF16(b)) => {
                let f = self.function("kv_update_f16")?;
                let mut la = self.launcher(&f);
                la.arg(src.as_cuda());
                la.arg(b);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (
                crate::backend::TensorInner::Cuda(_),
                crate::backend::TensorInner::CudaI8 { data, scale },
            ) => {
                let f = self.function("kv_update_q8")?;
                let mut la = self.launcher(&f);
                la.arg(src.as_cuda());
                la.arg(data);
                la.arg(scale);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (crate::backend::TensorInner::CudaF16(a), crate::backend::TensorInner::CudaF16(b)) => {
                let f = self.function("kv_update_f16_f16")?;
                let mut la = self.launcher(&f);
                la.arg(a);
                la.arg(b);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (crate::backend::TensorInner::CudaF16(a), crate::backend::TensorInner::Cuda(_)) => {
                let f = self.function("kv_update_f16_f32")?;
                let mut la = self.launcher(&f);
                la.arg(a);
                la.arg(dst.as_cuda());
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            (
                crate::backend::TensorInner::CudaI8 {
                    data: sa,
                    scale: ss,
                },
                crate::backend::TensorInner::CudaI8 {
                    data: da,
                    scale: ds,
                },
            ) => {
                let f = self.function("kv_update_q8_q8")?;
                let mut la = self.launcher(&f);
                la.arg(sa);
                la.arg(ss);
                la.arg(da);
                la.arg(ds);
                la.arg(&k32);
                la.arg(&t32);
                la.arg(&p32);
                la.arg(&d32);
                la.arg(&c32);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }
            _ => Err(BackendError::Shape(
                "kv_update: unsupported format pair".to_string(),
            )),
        }
    }

    fn codebook_search(
        &self,
        x: &Tensor,
        table: &Tensor,
        idx: &mut [u32],
    ) -> Result<(), BackendError> {
        let rows = x.shape()[0] * x.shape()[1];
        let d = x.shape()[2];
        let v = table.shape()[0];
        // A2: validate before launching — copy_from_slice below panics on a
        // length mismatch, and a mismatched idx would tear the whole bridge
        // down (the CPU reference returns Err on the same contract). The
        // table width must also match d: the kernel indexes tbl[vi·d + j],
        // so a narrower/wider table reads OOB device memory.
        if table.shape()[1] != d {
            return Err(BackendError::Shape(format!(
                "codebook_search: table dim {} != x dim {d}",
                table.shape()[1]
            )));
        }
        if idx.len() != rows {
            return Err(BackendError::Shape(format!(
                "codebook_search: idx {} != rows {rows}",
                idx.len()
            )));
        }
        let idx_dev = self.stream.alloc_zeros::<u32>(rows).map_err(map_err)?;
        let f = self.function("codebook_search_f32")?;
        // One block per row — the kernel indexes rows via blockIdx.x.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(table.as_cuda());
        la.arg(&idx_dev);
        let __a104 = rows as i32;
        la.arg(&__a104);
        let __a105 = v as i32;
        la.arg(&__a105);
        let __a106 = d as i32;
        la.arg(&__a106);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
        let got = self.stream.clone_dtoh(&idx_dev).map_err(map_err)?;
        idx.copy_from_slice(&got);
        Ok(())
    }
}

/// Источник квантованного веса для bf16-раскладки (prefill через tensor
/// cores): раскладчик зависит от формата, GEMM общий.
enum PackedBf16Src<'a> {
    /// Q4_K / Q6_K (GGUF-блоки 144/210 Б на 256 весов).
    K {
        name: &'a str,
        bpack: &'a cudarc::driver::CudaSlice<u8>,
    },
    /// Q8_0 в нашей kb-major упаковке (32 i8 на блок + масштаб на блок).
    I8 {
        data: &'a cudarc::driver::CudaSlice<i8>,
        wscale: &'a cudarc::driver::CudaSlice<f32>,
    },
}

impl CudaBackend {
    /// Fused-dequant GEMM for packed weights (Q6_K / Q4_0). `nsup_shift`:
    /// weights per packed block (8 → 256, 5 → 32); `blk_bytes`: 210 / 18;
    /// `bn`: column tile (32 Q6_K v2 — dequant-amortized f32 tile fits the
    /// 48 KB static-shared budget; 256 Q4_0).
    /// Kernel family `name` ∈ {gemm_q6k, gemm_q4k}.
    /// Обобщённый dequant-GEMM по упакованным строкам (`CudaPacked`):
    /// c[r, col] = Σ_i a[r, i]·deq(w + col·row_bytes, i, fmt), деквант — в
    /// ядре `deq_elem`. Один поток на выходной элемент: годится и для декода
    /// (m=1), и для префилла; скорость ниже специализированных ядер, зато
    /// работает ЛЮБОЙ 3/4-битный формат без разворота в f32.
    fn gemm_rows_q(
        &self,
        a: &Tensor,
        w: &cudarc::driver::CudaSlice<u8>,
        fmt_code: u32,
        row_bytes: usize,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        let f = self.function("gemm_rows_q_f32")?;
        let av = a.as_cuda();
        let cv = c.as_cuda_mut();
        let (m32, k32, n32) = (m as i32, k as i32, n as i32);
        let fmt = fmt_code as i32;
        let rb = row_bytes as i32;
        const BLOCK: usize = 256;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, m as u32, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(av);
        la.arg(w);
        la.arg(cv);
        la.arg(&m32);
        la.arg(&k32);
        la.arg(&n32);
        la.arg(&fmt);
        la.arg(&rb);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    fn gemm_packed_nt(
        &self,
        a: &Tensor,
        bpack: &cudarc::driver::CudaSlice<u8>,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
        nsup_shift: u32,
        blk_bytes: usize,
        bn: usize,
        name: &str,
    ) -> Result<(), BackendError> {
        let k32 = k as i32;
        let n32 = n as i32;
        let m32 = m as i32;
        // bf16-путь берёт ТЕНЗОР выхода (нужен для cuBLAS gemm_ex), поэтому
        // его запоминаем до затенения срезом.
        let c_tensor = c;
        let c = c.as_cuda_mut();
        let nblk = k >> nsup_shift;
        let grid_x = n.div_ceil(bn);
        // Split-k for m == 1 (decode): the dequant-amortized f32-tile kernel.
        // For m > 1 the tiled kernel stages B once per 32-row chunk and the
        // activation tile in shared (the split-k re-reads B per row AND
        // re-dequants — measured 3-7× slower for prefill). S=1 writes
        // straight into C — no reduce pass.
        let s = if m == 1 {
            self.pick_split(nblk, m, n, grid_x)
        } else {
            1
        };
        // The m=1 split-k follows the activation axis (f16/bf16 cast the A
        // rows — half-width A shared tile and traffic); the m>1 tiled
        // kernel keeps the f32 activation tile (A is amortized in shared
        // there — the axis would buy nothing). The f16/bf16 splitk variants
        // exist only for q6k/q4k — q5k/q3k kernels are f32-only; casting and
        // handing the f16 pointer to the f32 kernel would read garbage (the
        // old dispatch fell through to the f32 arm). Decode A is 1×k, so the
        // cast buys nothing on q5k/q3k anyway.
        let act = self.activation_dtype();
        let a_arg: KernA = if m == 1 {
            match name {
                "gemm_q6k" | "gemm_q4k" | "gemm_q4kc" => match act {
                    crate::dtype::Dtype::F16 => KernA::F16(self.cast_f16(a)?),
                    crate::dtype::Dtype::BF16 => KernA::BF16(self.cast_bf16(a)?),
                    _ => KernA::F32(a),
                },
                _ => KernA::F32(a),
            }
        } else {
            KernA::F32(a)
        };
        let (splitk, tiled): (&'static str, &'static str) = match (&a_arg, name) {
            (KernA::F16(_), "gemm_q6k") => ("gemm_q6k_splitk_v2_f16", "gemm_q6k_tiled_v3"),
            (KernA::BF16(_), "gemm_q6k") => ("gemm_q6k_splitk_v2_bf16", "gemm_q6k_tiled_v3"),
            (KernA::F16(_), "gemm_q4k") => ("gemm_q4k_f16_splitk", "gemm_q4k_f16_tiled"),
            (KernA::BF16(_), "gemm_q4k") => ("gemm_q4k_bf16_splitk", "gemm_q4k_bf16_tiled"),
            (KernA::F16(_), "gemm_q4kc") => ("gemm_q4kc_splitk_v2_f16", "gemm_q4kc_tiled_v3"),
            (KernA::BF16(_), "gemm_q4kc") => ("gemm_q4kc_splitk_v2_bf16", "gemm_q4kc_tiled_v3"),
            (_, "gemm_q6k") => ("gemm_q6k_splitk_v2_f32", "gemm_q6k_tiled_v3"),
            (_, "gemm_q5k") => ("gemm_q5k_splitk_v2_f32", "gemm_q5k_tiled_v3"),
            (_, "gemm_q3k") => ("gemm_q3k_splitk_v2_f32", "gemm_q3k_tiled_v3"),
            (_, "gemm_q4k") => ("gemm_q4k_splitk", "gemm_q4k_tiled"),
            (_, "gemm_q4kc") => ("gemm_q4kc_splitk_v2_f32", "gemm_q4kc_tiled_v3"),
            _ => unreachable!("gemm_packed_nt: name/activation combo"),
        };
        // m = 2..7 у форматов БЕЗ v4-семейства (q5k/q3k/q4_0): 16 z-слайсов
        // с cpart и reduce деquant'ят вес за 32 строки при 2-7 полезных.
        // Гоним m=1 split-k по строке: вес читается заново, зато нет пустых
        // строк и reduce. q4kc/q6k идут ниже v4r1/v4r2 (8/16 строк в блоке).
        let has_v4 = matches!(name, "gemm_q4kc" | "gemm_q6k") && k >= 512 && n >= 32;
        if (2..8).contains(&m) && !has_v4 {
            let c3 = c_tensor.view(vec![1, m, n]);
            for r in 0..m {
                let a_r = self.row_view(a, m, k, r)?;
                let c_r = self.zeros(vec![1, n])?;
                self.gemm_packed_nt(&a_r, bpack, &c_r, 1, k, n, nsup_shift, blk_bytes, bn, name)?;
                let src3 = c_r.view(vec![1, 1, n]);
                self.row_write(&c3, &src3, r)?;
            }
            return Ok(());
        }
        if m >= 32
            && k >= 1024
            && matches!(name, "gemm_q4kc" | "gemm_q6k")
            && self.gemm_packed_bf16(PackedBf16Src::K { name, bpack }, a, c_tensor, m, k, n)?
        {
            return Ok(());
        }
        if m == 1 {
            if s > 1 {
                let cpart = self.take_pooled(s * m * n)?;
                let f = self.function(splitk)?;
                let cfg = LaunchConfig {
                    grid_dim: ((grid_x * m) as u32, s as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut la = self.launcher(&f);
                match &a_arg {
                    KernA::F32(t) => la.arg(t.as_cuda()),
                    KernA::F16(sl) => la.arg(sl),
                    KernA::BF16(sl) => la.arg(sl),
                };
                la.arg(bpack);
                la.arg(&cpart);
                la.arg(&k32);
                la.arg(&n32);
                let s32 = s as i32;
                la.arg(&s32);
                la.arg(&m32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                self.reduce_and_pool(cpart, c, m, n, s, s * m * n)?;
            } else {
                let f = self.function(splitk)?;
                let cfg = LaunchConfig {
                    grid_dim: ((grid_x * m) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let mut la = self.launcher(&f);
                match &a_arg {
                    KernA::F32(t) => la.arg(t.as_cuda()),
                    KernA::F16(sl) => la.arg(sl),
                    KernA::BF16(sl) => la.arg(sl),
                };
                la.arg(bpack);
                la.arg(c);
                la.arg(&k32);
                la.arg(&n32);
                let s32 = 1i32;
                la.arg(&s32);
                la.arg(&m32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
        } else if matches!(name, "gemm_q4kc" | "gemm_q6k") && k >= 512 && n >= 32 && m <= 8 {
            // m = 2..8: split-k с НЕСКОЛЬКИМИ строками в блоке — B-тайл и его
            // dequant оплачены один раз на весь блок (по-строчный m=1 читает
            // вес по разу на строку). MMAX=8 в ядре, m — рантайм.
            let s = self.pick_split(nblk, 1, n, grid_x);
            let nmb = if name == "gemm_q6k" {
                match act {
                    crate::dtype::Dtype::F16 => "gemm_q6k_splitk_v2m_f16",
                    crate::dtype::Dtype::BF16 => "gemm_q6k_splitk_v2m_bf16",
                    _ => "gemm_q6k_splitk_v2m_f32",
                }
            } else {
                match act {
                    crate::dtype::Dtype::F16 => "gemm_q4kc_splitk_v2m_f16",
                    crate::dtype::Dtype::BF16 => "gemm_q4kc_splitk_v2m_bf16",
                    _ => "gemm_q4kc_splitk_v2m_f32",
                }
            };
            let cpart = self.take_pooled(s * m * n)?;
            let f = self.function(nmb)?;
            // T[256][32] + part[8][8][33] + As[8][256] + Bs[32][BLK]:
            // 32.8+8.4+4+4.6 КБ — только динамическая shared.
            let asz = match act {
                crate::dtype::Dtype::F32 => 4,
                _ => 2,
            };
            let smb: u32 = (256 * 32 * 4 + 8 * 8 * 33 * 4 + 8 * 256 * asz + 32 * blk_bytes) as u32;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smb as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: (grid_x as u32, s as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smb,
            };
            let mut la = self.launcher(&f);
            match &a_arg {
                KernA::F32(t) => la.arg(t.as_cuda()),
                KernA::F16(sl) => la.arg(sl),
                KernA::BF16(sl) => la.arg(sl),
            };
            la.arg(bpack);
            la.arg(&cpart);
            la.arg(&k32);
            la.arg(&n32);
            let s32 = s as i32;
            la.arg(&s32);
            la.arg(&m32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            self.reduce_and_pool(cpart, c, m, n, s, s * m * n)?;
        } else if matches!(name, "gemm_q4kc" | "gemm_q6k") && k >= 512 && n >= 32 && m >= 2 {
            // v4 (prefill-чанки LLM): деquant колонки ОДИН раз в общий
            // f32-тайл, им считаются строки блока. v3 dequant'ил заново на
            // каждую из 4 rq-групп строк — на 27B prefill упирался в
            // ~2.4 TFLOPS (8.6 мс/токен).
            // Малая m (2..16): строк в блоке меньше (8/16), иначе блок считает
            // 32 строки при 2 полезных — на пакетном шаге 27B это была вся
            // цена строки (замер: m=2 вдвое дороже двух m=1).
            let (suf, bm) = match m {
                0..=8 => ("tiled_v4r1", 8usize),
                9..=16 => ("tiled_v4r2", 16),
                _ => ("tiled_v4", 32),
            };
            // Имена функций статические (`function` кэширует по &'static str).
            let fname: &'static str = match (name, suf) {
                ("gemm_q6k", "tiled_v4r1") => "gemm_q6k_tiled_v4r1",
                ("gemm_q6k", "tiled_v4r2") => "gemm_q6k_tiled_v4r2",
                ("gemm_q6k", _) => "gemm_q6k_tiled_v4",
                (_, "tiled_v4r1") => "gemm_q4kc_tiled_v4r1",
                (_, "tiled_v4r2") => "gemm_q4kc_tiled_v4r2",
                _ => "gemm_q4kc_tiled_v4",
            };
            let f = self.function(fname)?;
            // T[256][33] + As[bm][256] f32 (42..66 KB dynamic): без явного
            // атрибута драйвер отклоняет пуск свыше 48 KB.
            let v4_smem: u32 = ((256 * 33 + bm * 256) * 4) as u32;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                v4_smem as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(32) as u32, m.div_ceil(bm) as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: v4_smem,
            };
            let mut la = self.launcher(&f);
            la.arg(a.as_cuda());
            la.arg(bpack);
            la.arg(c);
            la.arg(&m32);
            la.arg(&k32);
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        } else {
            let s16 = 16usize;
            let cpart = self.take_pooled(s16 * m * n)?;
            let f = self.function(tiled)?;
            let cfg = LaunchConfig {
                grid_dim: (grid_x as u32, m.div_ceil(32) as u32, 16),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut la = self.launcher(&f);
            match &a_arg {
                KernA::F32(t) => la.arg(t.as_cuda()),
                KernA::F16(sl) => la.arg(sl),
                KernA::BF16(sl) => la.arg(sl),
            };
            la.arg(bpack);
            la.arg(&cpart);
            la.arg(&m32);
            la.arg(&k32);
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            let used = Self::tiled_used_slices(k, nsup_shift);
            self.reduce_and_pool(cpart, c, m, n, used, 16 * m * n)?;
        }
        self.pool_a_scratch(a_arg);
        let _ = blk_bytes; // layout constant — kept for the kernel contract
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tiled GEMMs write ceil(nsup/nkz) of the 16 z-slices; reducing
    /// Полный путь `attn_prefill_blas` на минимальной конфигурации (одна
    /// голова, без GQA и маски) против наивного эталона — с печатью первых
    /// значений выхода, чтобы видеть характер ошибки (нули/перестановка).
    #[test]
    fn attn_prefill_blas_minimal() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let (tq, tkv, hd) = (32usize, 9usize, 8usize);
        let q: Vec<f32> = (0..tq * hd).map(|i| ((i as f32) * 0.29).sin()).collect();
        let k: Vec<f32> = (0..tkv * hd).map(|i| ((i as f32) * 0.41).cos()).collect();
        let v: Vec<f32> = (0..tkv * hd).map(|i| ((i as f32) * 0.17).sin()).collect();
        let qt = be.from_cpu_f32(&q, vec![1, tq, hd]).unwrap();
        let tk = be.from_cpu_f32(&k, vec![1, tkv, hd]).unwrap();
        let tv = be.from_cpu_f32(&v, vec![1, tkv, hd]).unwrap();
        let zeros = vec![half::f16::from_f32(0.0); tkv * hd];
        let ck = be.from_cpu_f16(&zeros, vec![1, tkv, hd]).unwrap();
        let cv = be.from_cpu_f16(&zeros, vec![1, tkv, hd]).unwrap();
        be.kv_update(&ck, &tk, 0).unwrap();
        be.kv_update(&cv, &tv, 0).unwrap();
        let out = be.zeros(vec![1, tq, hd]).unwrap();
        let (crate::backend::TensorInner::CudaF16(k16), crate::backend::TensorInner::CudaF16(v16)) =
            (&ck.inner, &cv.inner)
        else {
            panic!("cache не f16");
        };
        let took = be
            .attn_prefill_blas(&qt, k16, v16, None, &out, tq, tkv, 1, 1, hd)
            .unwrap();
        assert!(took, "BLAS-путь не взялся");
        let got = be.to_cpu_f32(&out).unwrap();
        let h = |x: f32| half::f16::from_f32(x).to_f32();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut worst = 0.0f32;
        for qi in 0..tq {
            for d in 0..hd {
                // наивный эталон: softmax по ключам от score·scale
                let mut mx = f32::NEG_INFINITY;
                let mut sc = vec![0.0f32; tkv];
                for key in 0..tkv {
                    let mut a = 0.0f32;
                    for j in 0..hd {
                        a += h(q[qi * hd + j]) * h(k[key * hd + j]);
                    }
                    sc[key] = a * scale;
                    mx = mx.max(sc[key]);
                }
                let mut den = 0.0f32;
                for s in &sc {
                    den += (s - mx).exp();
                }
                let mut want = 0.0f32;
                for key in 0..tkv {
                    want += ((sc[key] - mx).exp() / den) * h(v[key * hd + d]);
                }
                let diff = (got[qi * hd + d] - want).abs();
                if diff > worst {
                    worst = diff;
                    if worst > 1e-2 {
                        eprintln!(
                            "q={qi} d={d}: got {:.4} want {:.4} (first scores {:?})",
                            got[qi * hd + d],
                            want,
                            &sc[..3]
                        );
                    }
                }
            }
        }
        assert!(worst < 1e-2, "attn_prefill_blas расходится: {worst}");
    }

    /// Bulk delta-rule (слоты в grid.z, стейты массивом указателей) обязан
    /// совпасть с поштучным вызовом на каждом слоте — иначе пакетный шаг
    /// поедет по другому состоянию, чем одиночный декод.
    /// Цена по-слотовых опа модели (B=2): где именно 50 мкс на вызов.
    #[test]
    #[ignore]
    fn attn_row_ops_probe() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        // Геометрия 27B (Qwen3.8-27B-Q4_K_M): nh=24, nkv=4, hd=256, n_rot=64.
        let (nh, nkv, hd, tkv) = (24usize, 4usize, 256usize, 120usize);
        let q = be.zeros(vec![1, 1, nh * hd]).unwrap();
        let wq = be.zeros(vec![hd]).unwrap();
        let zeros = vec![half::f16::from_f32(0.0); tkv * nkv * hd];
        let kf = be.from_cpu_f16(&zeros, vec![1, tkv, nkv * hd]).unwrap();
        let vf = be.from_cpu_f16(&zeros, vec![1, tkv, nkv * hd]).unwrap();
        let y = be.zeros(vec![1, 1, nh * hd]).unwrap();
        let _kn = be.zeros(vec![1, 1, nh * hd]).unwrap();
        let x = be.zeros(vec![2, 2 * nh * hd]).unwrap();
        let time = |label: &str, reps: usize, f: &mut dyn FnMut()| {
            for _ in 0..3 {
                f();
            }
            be.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            be.synchronize().unwrap();
            eprintln!(
                "{label}: {:.1} мкс/вызов",
                t0.elapsed().as_secs_f64() * 1e6 / reps as f64
            );
        };
        time("row_view(1024)", 200, &mut || {
            let _ = be.row_view(&x, 2, 2 * nh * hd, 1).unwrap();
        });
        time("rmsnorm_head", 200, &mut || {
            be.rmsnorm_head(&q, &wq, &y, nh, 1e-6).unwrap();
        });
        time("rope_imrope(n_rot=64)", 200, &mut || {
            let _ = be
                .rope_imrope_text(&q, 120, hd, 1e7, [11, 11, 10, 0], 64)
                .unwrap();
        });
        time("attn_ar(tkv=120,f16)", 200, &mut || {
            be.attn_ar(&q, &kf, &vf, None, &y, nh, nkv, hd).unwrap();
        });
        let kvrow = be.zeros(vec![1, 1, nkv * hd]).unwrap();
        time("kv_update(1 row)", 200, &mut || {
            be.kv_update(&kf, &kvrow, 118).unwrap();
        });
        // Цепочка как в attn_forward_batch: 13 опа подряд, зависимости есть,
        // синхронизации нет — цена «слоя» на строку.
        let qg = be.zeros(vec![1, 2 * nh * hd]).unwrap();
        let krow = be.zeros(vec![1, 1, nkv * hd]).unwrap();
        let vrow = be.zeros(vec![1, 1, nkv * hd]).unwrap();
        let wq = be.zeros(vec![hd]).unwrap();
        let wk = be.zeros(vec![hd]).unwrap();
        let gated = be.zeros(vec![1, 2, nh * hd]).unwrap();
        let mut chain = || {
            for row in 0..2usize {
                let qg_j =
                    be.row_view(&qg, 1, 2 * nh * hd, 0)
                        .unwrap()
                        .view(vec![1, 1, 2 * nh * hd]);
                let q = crate::nn::slice_last(&be, &qg_j, nh * hd, 0).unwrap();
                let gate = crate::nn::slice_last(&be, &qg_j, nh * hd, nh * hd).unwrap();
                let qn = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.rmsnorm_head(&q, &wq, &qn, nh, 1e-6).unwrap();
                let qr = be
                    .rope_imrope_text(&qn, 120, hd, 1e7, [11, 11, 10, 0], 64)
                    .unwrap();
                let kn2 = be.zeros(vec![1, 1, nkv * hd]).unwrap();
                be.rmsnorm_head(&krow, &wk, &kn2, nkv, 1e-6).unwrap();
                let kr2 = be
                    .rope_imrope_text(&kn2, 120, hd, 1e7, [11, 11, 10, 0], 64)
                    .unwrap();
                be.kv_update(&kf, &kr2, 118).unwrap();
                be.kv_update(&vf, &vrow, 118).unwrap();
                let out = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.attn_ar(&qr, &kf, &vf, None, &out, nh, nkv, hd).unwrap();
                let sg = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.sigmoid(&gate, &sg).unwrap();
                let row_out = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.mul(&out, &sg, &row_out).unwrap();
                let g3 = gated.view(vec![1, 2, nh * hd]);
                be.row_write(&g3, &row_out, row).unwrap();
            }
        };
        time("цепочка attn (2 строки)", 60, &mut chain);
        // Та же цепочка, но за спиной стоит длинная очередь (как в шаге
        // модели, где перед по-слотовой секцией уже поставлены все проекции).
        be.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..60 {
            for _ in 0..100 {
                drop(be.zeros(vec![4096]).unwrap());
            }
            chain();
        }
        let with_q = t1.elapsed().as_secs_f64() * 1e6 / 60.0;
        let t2 = std::time::Instant::now();
        for _ in 0..60 {
            for _ in 0..100 {
                drop(be.zeros(vec![4096]).unwrap());
            }
        }
        let base = t2.elapsed().as_secs_f64() * 1e6 / 60.0;
        eprintln!(
            "цепочка при глубокой очереди: {:.1} мкс/итерация (фон {:.1})",
            with_q - base,
            base
        );
    }

    /// Цена одного запуска с хоста (без синхронизации) — от неё зависит,
    /// сколько мелких ядер в шаге вообще имеет смысл запускать.
    #[test]
    #[ignore]
    fn launch_cost_probe() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let x = be.zeros(vec![4096]).unwrap();
        let y = be.zeros(vec![4096]).unwrap();
        let f = be.function("elementwise_f32").unwrap();
        let cfg = LaunchConfig::for_num_elems(4096);
        let (n32, op) = (4096i32, 0i32);
        let reps = 10_000;
        // прогрев: кэш функций, пул, контекст
        for _ in 0..100 {
            let mut la = be.stream.launch_builder(&f);
            la.arg(x.as_cuda());
            la.arg(x.as_cuda());
            la.arg(y.as_cuda_mut());
            la.arg(&n32);
            la.arg(&op);
            la.arg(&0.0f32);
            unsafe { la.launch(cfg) }.unwrap();
        }
        be.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let mut la = be.stream.launch_builder(&f);
            la.arg(x.as_cuda());
            la.arg(x.as_cuda());
            la.arg(y.as_cuda_mut());
            la.arg(&n32);
            la.arg(&op);
            la.arg(&0.0f32);
            unsafe { la.launch(cfg) }.unwrap();
        }
        let host = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        // То же, но очередью глубиной 20k: если очередь переполняется, цена
        // запуска падает до скорости GPU (наблюдаем излом).
        let t1 = std::time::Instant::now();
        for _ in 0..20_000 {
            let mut la = be.stream.launch_builder(&f);
            la.arg(x.as_cuda());
            la.arg(x.as_cuda());
            la.arg(y.as_cuda_mut());
            la.arg(&n32);
            la.arg(&op);
            la.arg(&0.0f32);
            unsafe { la.launch(cfg) }.unwrap();
        }
        let deep = t1.elapsed().as_secs_f64() * 1e6 / 20_000.0;
        eprintln!("очередь 20k: {deep:.2} мкс/запуск");
        be.synchronize().unwrap();
        be.synchronize().unwrap();
        let total = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        eprintln!("launch: хост {host:.2} мкс/запуск, с синхронизацией {total:.2} мкс");
    }

    /// Кривая GEMM по m (Q4_K, как в модели): где ломается цена строки.
    /// `cargo test --release --features cuda --lib gemm_small_m_curve -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gemm_small_m_curve() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        for (k, n) in [(5120usize, 5120usize), (5120, 17408)] {
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32 * 0.001).sin()) * 0.4)
                .collect();
            let packed = crate::quant::quantize(&w, crate::quant::QuantFormat::Q4_K_M);
            let bt = be.from_cpu_q4kc(&packed, vec![n, k]).unwrap();
            for m in [1usize, 2, 4, 8, 16, 32] {
                let a: Vec<f32> = (0..m * k)
                    .map(|i| ((i as f32 * 0.01).cos()) * 0.5)
                    .collect();
                let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
                let c = be.zeros(vec![m, n]).unwrap();
                be.gemm_nt(&at, &bt, &c).unwrap();
                be.synchronize().unwrap();
                let reps = 20;
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    be.gemm_nt(&at, &bt, &c).unwrap();
                    be.synchronize().unwrap();
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                eprintln!(
                    "k={k} n={n} m={m}: {ms:.3} ms  ({:.1} ms/строка)",
                    ms / m as f64
                );
            }
        }
    }

    /// Малая m (2..7) идёт по строке тем же m=1 split-k: строки обязаны
    /// совпасть с отдельным m=1 прогоном побитово. Иначе пакетный шаг молча
    /// считает не то (проверяем и раскладку строк A/C, и смещения).
    #[test]
    fn gemm_nt_small_m_matches_m1_rows() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let (k, n, m) = (512usize, 48usize, 6usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32 * 0.013).sin()) * 0.5 + 0.1)
            .collect();
        let packed = crate::quant::quantize(&w, crate::quant::QuantFormat::Q6_K);
        let bt = be.from_cpu_q6k(&packed, vec![n, k]).unwrap();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.007).cos()) * 0.8)
            .collect();
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let c = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &bt, &c).unwrap();
        let got = be.to_cpu_f32(&c).unwrap();
        for r in 0..m {
            let a_r = be.from_cpu_f32(&a[r * k..(r + 1) * k], vec![1, k]).unwrap();
            let c_r = be.zeros(vec![1, n]).unwrap();
            be.gemm_nt(&a_r, &bt, &c_r).unwrap();
            let want = be.to_cpu_f32(&c_r).unwrap();
            for j in 0..n {
                assert_eq!(
                    got[r * n + j],
                    want[j],
                    "m={m} строка {r} столбец {j}: {} против {} у m=1",
                    got[r * n + j],
                    want[j]
                );
            }
        }
    }

    /// CUDA-IMROPE текста сверяется с CPU-дефолтом (тот — эталон для
    /// хвоста головы, секторов-«пустышек» и частичной ротации n_rot < hd).
    #[test]
    fn rope_imrope_text_matches_cpu() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        use crate::backend::Backend as _;
        let cpu = crate::cpu::CpuBackend;
        let (tq, nh, hd, n_rot) = (3usize, 2usize, 16usize, 8usize);
        let x: Vec<f32> = (0..tq * nh * hd)
            .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
            .collect();
        for (sections, pos) in [
            ([2usize, 2, 2, 0], 0usize),
            ([2, 2, 2, 0], 7),
            ([0, 0, 0, 0], 5),
        ] {
            let want = cpu
                .rope_imrope_text(
                    &cpu.from_cpu_f32(&x, vec![1, tq, nh * hd]).unwrap(),
                    pos,
                    hd,
                    1e6,
                    sections,
                    n_rot,
                )
                .unwrap();
            let want = cpu.to_cpu_f32(&want).unwrap();
            let xt = be.from_cpu_f32(&x, vec![1, tq, nh * hd]).unwrap();
            let got = be
                .rope_imrope_text(&xt, pos, hd, 1e6, sections, n_rot)
                .unwrap();
            let got = be.to_cpu_f32(&got).unwrap();
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&want) {
                worst = worst.max((a - b).abs());
            }
            assert!(
                worst < 1e-5,
                "sections {sections:?} pos {pos}: расхождение {worst}"
            );
        }
    }

    /// Bulk-хвост GDN на B слотов сверяется с по-слотовой цепочкой
    /// (conv+silu+split+norm → delta-rule): и выход, и сдвинутые стейты
    /// свёртки, и стейты delta-rule (они меняются на месте, поэтому эталон
    /// берёт свои копии).
    #[test]
    fn gdn_batch_tail_matches_per_slot() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        use crate::backend::GdnBatchGeom;
        let (slots, hk, hv, s, k) = (2usize, 1usize, 2usize, 128usize, 4usize);
        let (qk, inner, cq) = (hk * s, hv * s, 2 * hk * s + hv * s);
        let eps = 1e-5f32;
        let mk = |n: usize, seed: f32, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 * 0.11 + seed).sin()) * amp)
                .collect()
        };
        let x = mk(slots * cq, 1.0, 0.4);
        let w: Vec<f32> = (0..cq * k)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.4 + 0.6)
            .collect();
        let conv0 = mk(slots * cq * (k - 1), 2.0, 0.3);
        let ssm0 = mk(slots * hv * s * s, 3.0, 0.3);
        // gate — уже exp-аргумент (в модели softplus·a < 0), beta — уже сигмоид.
        let gate = mk(slots * hv, 4.0, 0.03);
        let gate: Vec<f32> = gate.iter().map(|v| v - 0.06).collect();
        let beta: Vec<f32> = mk(slots * hv, 5.0, 0.25).iter().map(|v| 0.5 + v).collect();

        let x_t = be.from_cpu_f32(&x, vec![slots, cq]).unwrap();
        let w_t = be.from_cpu_f32(&w, vec![cq, k]).unwrap();
        let gate_t = be.from_cpu_f32(&gate, vec![slots, hv]).unwrap();
        let beta_t = be.from_cpu_f32(&beta, vec![slots, hv]).unwrap();
        // bulk пишет стейты на месте — эталону свои копии.
        let mut conv_bulk = Vec::with_capacity(slots);
        let mut conv_ref = Vec::with_capacity(slots);
        let mut ssm_bulk = Vec::with_capacity(slots);
        let mut ssm_ref = Vec::with_capacity(slots);
        for i in 0..slots {
            let c = &conv0[i * cq * (k - 1)..(i + 1) * cq * (k - 1)];
            conv_bulk.push(be.from_cpu_f32(c, vec![cq, k - 1]).unwrap());
            conv_ref.push(be.from_cpu_f32(c, vec![cq, k - 1]).unwrap());
            let m = &ssm0[i * hv * s * s..(i + 1) * hv * s * s];
            ssm_bulk.push(be.from_cpu_f32(m, vec![hv, s, s]).unwrap());
            ssm_ref.push(be.from_cpu_f32(m, vec![hv, s, s]).unwrap());
        }
        let conv_b: Vec<&Tensor> = conv_bulk.iter().collect();
        let ssm_b: Vec<&Tensor> = ssm_bulk.iter().collect();
        let out = be.zeros(vec![1, slots, inner]).unwrap();
        let geom = GdnBatchGeom {
            cq,
            qk,
            inner,
            hk,
            hv,
            s,
            k,
            eps,
        };
        let done = be
            .gdn_batch_tail(&x_t, &w_t, &conv_b, &ssm_b, &gate_t, &beta_t, &out, &geom)
            .unwrap();
        assert!(done, "bulk-путь GDN не взят");
        // qkv обновился на месте (conv+silu+norm) — это и есть вход delta-rule
        let y_bulk = be.to_cpu_f32(&x_t).unwrap();
        let o_bulk = be.to_cpu_f32(&out).unwrap();

        for i in 0..slots {
            let xt = be.from_cpu_f32(&x[i * cq..(i + 1) * cq], vec![cq]).unwrap();
            let (y, ns) = be
                .gdn_conv_silu_split_norm(&xt, &w_t, &conv_ref[i], cq, k, s, qk, eps)
                .unwrap();
            let yh = be.to_cpu_f32(&y).unwrap();
            let mut worst = 0.0f32;
            for j in 0..cq {
                worst = worst.max((yh[j] - y_bulk[i * cq + j]).abs());
            }
            assert!(worst < 1e-5, "слот {i}: conv+norm {worst}");
            let ns_h = be.to_cpu_f32(&ns).unwrap();
            let st_h = be.to_cpu_f32(&conv_bulk[i]).unwrap();
            let mut worst = 0.0f32;
            for j in 0..cq * (k - 1) {
                worst = worst.max((ns_h[j] - st_h[j]).abs());
            }
            assert!(worst < 1e-7, "слот {i}: сдвиг conv-стейта {worst}");

            let gr = gate[i * hv..(i + 1) * hv].to_vec();
            let br = beta[i * hv..(i + 1) * hv].to_vec();
            let (o, _) = be
                .gdn_delta_rule(
                    &be.from_cpu_f32(&yh[..qk], vec![1, qk]).unwrap(),
                    &be.from_cpu_f32(&yh[qk..2 * qk], vec![1, qk]).unwrap(),
                    &be.from_cpu_f32(&yh[2 * qk..], vec![1, inner]).unwrap(),
                    &be.from_cpu_f32(&gr, vec![1, hv]).unwrap(),
                    &be.from_cpu_f32(&br, vec![1, hv]).unwrap(),
                    &ssm_ref[i],
                    hk,
                )
                .unwrap();
            let single = be.to_cpu_f32(&o).unwrap();
            let mut worst = 0.0f32;
            for j in 0..inner {
                worst = worst.max((single[j] - o_bulk[i * inner + j]).abs());
            }
            assert!(worst < 1e-5, "слот {i}: delta-rule {worst}");
        }
    }

    /// Конвенция QK-GEMM из `attn_prefill_blas`: score[q·tkv + key] =
    /// Σ_d Q[q,d]·K[key,d]. Проверяем самим GEMM'ом на f16-входах — так
    /// отладка внимания отделяется от softmax и копирования.
    #[test]
    fn gemm_ex_f16_qk_convention() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let (tq, tkv, hd) = (5usize, 7usize, 8usize);
        let q: Vec<f32> = (0..tq * hd).map(|i| ((i as f32) * 0.37).sin()).collect();
        let k: Vec<f32> = (0..tkv * hd).map(|i| ((i as f32) * 0.51).cos()).collect();
        let qt = be.from_cpu_f32(&q, vec![1, tq, hd]).unwrap();
        let kt = be.from_cpu_f32(&k, vec![1, tkv, hd]).unwrap();
        let q16 = be.cast_f16(&qt).unwrap();
        let k16 = be.cast_f16(&kt).unwrap();
        let mut sc = unsafe { be.stream.alloc::<f32>(tq * tkv) }.unwrap();
        let blas = CudaBlas::new(be.stream.clone()).unwrap();
        let kb = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(&k16, &be.stream);
            p
        };
        let qb = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(&q16, &be.stream);
            p
        };
        let cb = {
            let (p, _g) = cudarc::driver::DevicePtrMut::device_ptr_mut(&mut sc, &be.stream);
            p
        };
        be.gemm_ex_f16(
            &blas, kb, hd as i32, qb, hd as i32, cb, tkv as i32, tkv as i32, tq as i32, hd as i32,
            1.0, true, false,
        )
        .unwrap();
        let got = be.stream.clone_dtoh(&sc).unwrap();
        let h = |x: f32| half::f16::from_f32(x).to_f32();
        let mut worst = 0.0f32;
        for qi in 0..tq {
            for key in 0..tkv {
                let mut want = 0.0f32;
                for d in 0..hd {
                    want += h(q[qi * hd + d]) * h(k[key * hd + d]);
                }
                worst = worst.max((got[qi * tkv + key] - want).abs());
            }
        }
        assert!(worst < 1e-3, "QK-конвенция не сходится: {worst}");
    }

    /// The tiled GEMMs write ceil(nsup/nkz) of the 16 z-slices; reducing
    /// more would sum stale pool contents (the STT-garbage bug).
    #[test]
    fn tiled_used_slices_math() {
        // k=768 (gigaam/t-one): nsup=24, nkz=2 → 12 slices written.
        assert_eq!(CudaBackend::tiled_used_slices(768, 5), 12);
        // k=3072: nsup=96, nkz=6 → all 16.
        assert_eq!(CudaBackend::tiled_used_slices(3072, 5), 16);
        // k=384: nsup=12, nkz=1 → 12.
        assert_eq!(CudaBackend::tiled_used_slices(384, 5), 12);
        // k=32: nsup=1, nkz=1 → 1.
        assert_eq!(CudaBackend::tiled_used_slices(32, 5), 1);
        // k=16384: nsup=512, nkz=32 → 16.
        assert_eq!(CudaBackend::tiled_used_slices(16384, 5), 16);
        // k=1056: nsup=33, nkz=3 → 11.
        assert_eq!(CudaBackend::tiled_used_slices(1056, 5), 11);
        // Q6_K block (256 elems): k=2048 → nsup=8, nkz=1 → 8.
        assert_eq!(CudaBackend::tiled_used_slices(2048, 8), 8);
        // Q4_0 block (64 elems): k=768 → nsup=12, nkz=1 → 12.
        assert_eq!(CudaBackend::tiled_used_slices(768, 6), 12);
        // nsup == 0 (k below one super-block): must return 1, not divide
        // by zero (the tiled kernels exit immediately; reduce is harmless).
        assert_eq!(CudaBackend::tiled_used_slices(128, 8), 1);
        assert_eq!(CudaBackend::tiled_used_slices(16, 5), 1);
        assert_eq!(CudaBackend::tiled_used_slices(0, 5), 1);
    }
}
