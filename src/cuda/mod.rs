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

use crate::backend::{Backend, GdnBatchGeom, Tensor, TensorInner};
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
    ScaleSilu = 18,
    SigmoidMul = 19,
    SigmoidScale2 = 20,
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
            let key = s.len();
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
            const BIG_BYTES: usize = 8 * 1024 * 1024;
            // Prefill-активации Qwen4 (t=2100..8246) — десятки-сотни МиБ:
            // без удержания в пуле каждый слой делает cudaMalloc+memset+free
            // на каждый временный тензор (десятки секунд на префилл). Держим
            // большие буферы до общего бюджета 2 ГиБ (рядом с vLLM на 121 ГиБ
            // unified остаётся ~20 ГиБ; peek-активации в этот бюджет влезают).
            const POOL_BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;
            let cap = if s.len() * 4 <= SMALL_BYTES {
                256
            } else if s.len() * 4 <= MEDIUM_BYTES {
                64
            } else if s.len() * 4 <= BIG_BYTES {
                32
            } else {
                16
            };
            let bytes = key * 4;
            let pool_total = |p: &HashMap<usize, Vec<CudaSlice<f32>>>| -> usize {
                p.iter().map(|(k, v)| k * 4 * v.len()).sum()
            };
            if bytes <= BIG_BYTES {
                let bucket = pool.entry(key).or_default();
                if bucket.len() >= cap {
                    bucket.remove(0);
                }
                bucket.push(s);
            } else {
                // Крупные буферы: держим в общем бюджете, но НЕ выбрасываем
                // входящий при переполнении — вытесняем самый крупный из
                // пула. Иначе горячие размеры слоя (mask/attn/выходы MoE)
                // при заполненном пуле промахивались каждый слой и
                // cuMemAllocAsync вставал на сотни мс (unified memory).
                loop {
                    let total = pool_total(&pool);
                    if total + bytes <= POOL_BUDGET_BYTES {
                        break;
                    }
                    let mut victim: Option<(usize, usize)> = None;
                    for (k, v) in pool.iter() {
                        if v.is_empty() {
                            continue;
                        }
                        match victim {
                            Some((best_k, _)) if best_k * 4 >= k * 4 => {}
                            _ => victim = Some((*k, 0)),
                        }
                    }
                    let Some((vk, _)) = victim else { break };
                    if let Some(v) = pool.get_mut(&vk) {
                        v.pop();
                        if v.is_empty() {
                            pool.remove(&vk);
                        }
                    }
                }
                let total = pool_total(&pool);
                if total + bytes <= POOL_BUDGET_BYTES {
                    let bucket = pool.entry(key).or_default();
                    if bucket.len() >= cap {
                        bucket.remove(0);
                    }
                    bucket.push(s);
                }
            }
        }
    }
}

/// Пул-обёртка bf16-буфера: Arc делится между view-тензорами, при последнем
/// drop срез возвращается в `pool_bf16` (а не освобождается cudaFreeAsync).
#[derive(Debug)]
pub struct CudaBf16Buf {
    slice: Option<cudarc::driver::CudaSlice<half::bf16>>,
    pool: Arc<Mutex<HashMap<usize, Vec<cudarc::driver::CudaSlice<half::bf16>>>>>,
}

impl CudaBf16Buf {
    pub(crate) fn new(
        slice: cudarc::driver::CudaSlice<half::bf16>,
        pool: Arc<Mutex<HashMap<usize, Vec<cudarc::driver::CudaSlice<half::bf16>>>>>,
    ) -> Self {
        Self {
            slice: Some(slice),
            pool,
        }
    }
    pub(crate) fn as_slice(&self) -> &cudarc::driver::CudaSlice<half::bf16> {
        self.slice.as_ref().expect("CudaBf16Buf empty")
    }
    pub(crate) fn as_slice_mut(&mut self) -> &mut cudarc::driver::CudaSlice<half::bf16> {
        self.slice.as_mut().expect("CudaBf16Buf empty")
    }
}

impl Drop for CudaBf16Buf {
    fn drop(&mut self) {
        if let Some(s) = self.slice.take() {
            push_capped(&self.pool, s, 2);
        }
    }
}

/// Пул-обёртка f16-буфера (row-major активации): при последнем drop срез
/// возвращается в `pool_f16`.
#[derive(Debug)]
pub struct CudaF16Buf {
    slice: Option<cudarc::driver::CudaSlice<half::f16>>,
    pool: Arc<Mutex<HashMap<usize, Vec<cudarc::driver::CudaSlice<half::f16>>>>>,
}

impl CudaF16Buf {
    pub(crate) fn new(
        slice: cudarc::driver::CudaSlice<half::f16>,
        pool: Arc<Mutex<HashMap<usize, Vec<cudarc::driver::CudaSlice<half::f16>>>>>,
    ) -> Self {
        Self {
            slice: Some(slice),
            pool,
        }
    }
    pub(crate) fn as_slice(&self) -> &cudarc::driver::CudaSlice<half::f16> {
        self.slice.as_ref().expect("CudaF16Buf empty")
    }
    pub(crate) fn as_slice_mut(&mut self) -> &mut cudarc::driver::CudaSlice<half::f16> {
        self.slice.as_mut().expect("CudaF16Buf empty")
    }
}

impl Drop for CudaF16Buf {
    fn drop(&mut self) {
        if let Some(s) = self.slice.take() {
            push_capped(&self.pool, s, 2);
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
    // Prefill-активации (2048×8192 bf16 = 33 МиБ) раньше не возвращались в
    // пул из-за капа 8 МиБ: каждый cast_bf16 делал cudaMalloc/free (синхр.)
    // на каждый GEMM слоя → префилл 2К токенов тормозил на секунды.
    const SMALL_BYTES: usize = 2 * 1024 * 1024;
    const HUGE_BYTES: usize = 512 * 1024 * 1024;
    const BUDGET_BYTES: usize = 4 * 1024 * 1024 * 1024;
    let bytes = sl.len() * elem_bytes;
    if bytes > HUGE_BYTES {
        return;
    }
    let cap = if bytes <= SMALL_BYTES { 16 } else if bytes <= 64 * 1024 * 1024 { 8 } else { 4 };
    let mut pool = lock_poison_resilient(pool);
    let cur_len = pool.get(&sl.len()).map(|v| v.len()).unwrap_or(0);
    let keep = if cur_len >= cap {
        false
    } else if bytes <= 8 * 1024 * 1024 {
        true
    } else {
        let total: usize = pool
            .values()
            .flat_map(|v| v.iter())
            .map(|x| x.len() * elem_bytes)
            .sum();
        total + bytes <= BUDGET_BYTES
    };
    if keep {
        pool.entry(sl.len()).or_default().push(sl);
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
    /// Скретчи W8A8 int8 (per-row): активация, её скейлы и int32-выход cuBLAS.
    i8row_act: Mutex<Option<cudarc::driver::CudaSlice<i8>>>,
    i8row_ascale: Mutex<Option<cudarc::driver::CudaSlice<f32>>>,
    i8row_out: Mutex<Option<cudarc::driver::CudaSlice<i32>>>,
    /// Скретчи префилл-внимания на cuBLAS: score/выход головы (f32) и
    /// Q/вероятности (f16). Растут по требованию, один буфер на каждый тип.
    attn_f32: Mutex<Option<cudarc::driver::CudaSlice<f32>>>,
    attn_f16: Mutex<Option<cudarc::driver::CudaSlice<half::f16>>>,
    /// Activation compute dtype for GEMM A-operands (the plan's activation
    /// axis — `set_activation_dtype`; 0=f32, 1=f16, 2=bf16).
    activation: std::sync::atomic::AtomicU8,
    /// Состояние быстрого W4A4 MoE через cuBLASLt FP4 (лениво).
    lt: Mutex<Option<lt::LtState>>,
    /// Состояние плотных NVFP4 GEMM через cuBLASLt FP4 (лениво).
    dense_fp4: Mutex<Option<fp4_dense::DenseFp4State>>,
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
            i8row_act: Mutex::new(None),
            i8row_ascale: Mutex::new(None),
            i8row_out: Mutex::new(None),
            attn_f32: Mutex::new(None),
            attn_f16: Mutex::new(None),
            activation: std::sync::atomic::AtomicU8::new(0),
            launches: std::sync::atomic::AtomicU64::new(0),
            lt: Mutex::new(None),
            dense_fp4: Mutex::new(None),
        })
    }

    fn activation_dtype(&self) -> crate::dtype::Dtype {
        match self.activation.load(std::sync::atomic::Ordering::Relaxed) {
            1 => crate::dtype::Dtype::F16,
            2 => crate::dtype::Dtype::BF16,
            _ => crate::dtype::Dtype::F32,
        }
    }

    /// Block until all queued work on the backend stream completes.
    pub fn synchronize(&self) -> Result<(), BackendError> {
        self.stream.synchronize().map_err(map_err)
    }

    /// Размер ёмкости пула: округляем вверх до ступени ~1/16 (не менее 4096
    /// элементов), чтобы промпты с разным числом токенов попадали в один
    /// бакет и не делали cuMemAllocAsync (десятки мс) на каждый слой.
    fn pool_cap_n(n: usize) -> usize {
        if n == 0 {
            return 0;
        }
        let gran = (n / 16).next_power_of_two().max(4096);
        n.div_ceil(gran) * gran
    }

    fn take_pooled(&self, n: usize) -> Result<CudaSlice<f32>, BackendError> {
        let n = Self::pool_cap_n(n);
        let _req = n;
        let mut pool = lock_poison_resilient(&self.pool);
        if let Some(bucket) = pool.get_mut(&n)
            && let Some(s) = bucket.pop()
        {
            POOL_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(s);
        }
        POOL_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("QWEN35_POOL_MISS_LOG").is_some() && n * 4 > 1024 * 1024 {
            let total: usize = pool
                .iter()
                .map(|(k, v)| k * 4 * v.len())
                .sum();
            eprintln!(
                "POOL MISS n={n} MB={:.1} pool_total_MB={:.0} buckets={}",
                n as f64 * 4.0 / 1048576.0,
                total as f64 / 1048576.0,
                pool.len()
            );
            if std::env::var_os("QWEN35_POOL_BT").is_some() && n * 4 > 200 * 1024 * 1024 {
                eprintln!("POOL MISS BT:\n{}", std::backtrace::Backtrace::force_capture());
            }
        }
        if std::env::var_os("QWEN35_POOL_STATS").is_some() {
            let m = POOL_MISSES.load(std::sync::atomic::Ordering::Relaxed);
            if m.is_multiple_of(256) {
                let h = POOL_HITS.load(std::sync::atomic::Ordering::Relaxed);
                eprintln!("POOL: промахов {m} из {} ({} элементов)", h + m, n);
            }
        }
        self.stream.alloc_zeros::<f32>(n).map_err(map_err)
    }

    /// То же, но на промахе БЕЗ memset (для fully-overwritten буферов:
    /// `empty`, `from_cpu_f32`): `alloc_zeros` на 126 МБ-активациях стоил
    /// десятки мс zero-ядер на каждый промах пула.
    fn take_pooled_uninit(&self, n: usize) -> Result<CudaSlice<f32>, BackendError> {
        let n = Self::pool_cap_n(n);
        let mut pool = lock_poison_resilient(&self.pool);
        if let Some(bucket) = pool.get_mut(&n)
            && let Some(s) = bucket.pop()
        {
            POOL_HITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return Ok(s);
        }
        POOL_MISSES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        if std::env::var_os("QWEN35_POOL_MISS_LOG").is_some() && n * 4 > 1024 * 1024 {
            let total: usize = pool
                .iter()
                .map(|(k, v)| k * 4 * v.len())
                .sum();
            eprintln!(
                "POOL MISS(uninit) n={n} MB={:.1} pool_total_MB={:.0} buckets={}",
                n as f64 * 4.0 / 1048576.0,
                total as f64 / 1048576.0,
                pool.len()
            );
        }
        unsafe { self.stream.alloc::<f32>(n) }.map_err(map_err)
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














#[cfg(test)]
mod tests;

#[macro_use]
mod attn;
#[macro_use]
mod conv;
#[macro_use]
mod elementwise;
#[macro_use]
mod embedding;
#[macro_use]
mod gdn;
#[macro_use]
mod gemm;
#[macro_use]
mod gemm_internals;
#[macro_use]
mod inkling;
#[macro_use]
mod moe_nvfp4;
#[macro_use]
mod i8row;
#[macro_use]
mod nvfp4_rows;
#[macro_use]
mod q8rows;
#[macro_use]
mod qwen4_fused;
#[macro_use]
mod lt;
mod moe_fp4;
#[macro_use]
mod fp4_dense;
use qwen4_fused::is_cuda_f32;
#[macro_use]
mod nvfp4_gemm;
#[macro_use]
mod rope;
#[macro_use]
mod slicing;
#[macro_use]
mod topk;
#[macro_use]
mod upload;
#[macro_use]
mod vecops;

impl Backend for CudaBackend {
    cuda_backend_attn!();
    cuda_backend_conv!();
    cuda_backend_elementwise!();
    cuda_backend_embedding!();
    cuda_backend_gdn!();
    cuda_backend_gemm!();
    cuda_backend_inkling!();
    cuda_backend_moe_nvfp4!();
    cuda_backend_nvfp4_gemm!();
    cuda_backend_rope!();
    cuda_backend_slicing!();
    cuda_backend_topk!();
    cuda_backend_qwen4_fused!();
    cuda_backend_upload!();
    cuda_backend_vecops!();
    cuda_backend_lt!();
    cuda_backend_dense_fp4!();
}
