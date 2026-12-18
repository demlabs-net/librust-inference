//! внутренности GEMM: cuBLAS, f16/bf16-половины, packed-bf16, split-k, pool — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

use super::*;

impl CudaBackend {
    pub(super) fn take_pooled_f16(
        &self,
        n: usize,
    ) -> Result<cudarc::driver::CudaSlice<half::f16>, BackendError> {
        let n = CudaBackend::pool_cap_n(n);
        let mut pool = lock_poison_resilient(&self.pool_f16);
        if let Some(bucket) = pool.get_mut(&n)
            && let Some(s) = bucket.pop()
        {
            return Ok(s);
        }
        unsafe { self.stream.alloc::<half::f16>(n) }.map_err(map_err)
    }

    pub(super) fn take_pooled_bf16(
        &self,
        n: usize,
    ) -> Result<cudarc::driver::CudaSlice<half::bf16>, BackendError> {
        let n = CudaBackend::pool_cap_n(n);
        let mut pool = lock_poison_resilient(&self.pool_bf16);
        if let Some(bucket) = pool.get_mut(&n)
            && let Some(s) = bucket.pop()
        {
            return Ok(s);
        }
        if std::env::var_os("QWEN35_POOL_MISS_LOG").is_some() && n * 2 > 1024 * 1024 {
            let total: usize = pool.iter().map(|(k, v)| k * 2 * v.len()).sum();
            eprintln!(
                "POOL_BF16 MISS n={n} MB={:.1} pool_total_MB={:.0} buckets={}",
                n as f64 * 2.0 / 1048576.0,
                total as f64 / 1048576.0,
                pool.len()
            );
        }
        unsafe { self.stream.alloc::<half::bf16>(n) }.map_err(map_err)
    }

    /// bf16 row-major активации из pool_bf16 (Arc-обёртка, drop вернёт срез).
    pub(super) fn empty_bf16_rows_impl(
        &self,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let s = self.take_pooled_bf16(n)?;
        let buf = Arc::new(CudaBf16Buf::new(s, self.pool_bf16.clone()));
        Ok(Tensor::from_cuda_bf16_rows_pooled(buf, shape))
    }

    pub(super) fn empty_f16_rows_impl(
        &self,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let s = self.take_pooled_f16(n)?;
        let buf = Arc::new(CudaF16Buf::new(s, self.pool_f16.clone()));
        Ok(Tensor::from_cuda_f16_rows_pooled(buf, shape))
    }

    /// Cast x (f32) into a bf16 scratch buffer of the same size (pooled).
    pub(super) fn cast_bf16(&self, x: &Tensor) -> Result<cudarc::driver::CudaSlice<half::bf16>, BackendError> {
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
    pub(super) fn cast_f16(&self, x: &Tensor) -> Result<cudarc::driver::CudaSlice<half::f16>, BackendError> {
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
    pub(super) fn pick_split(&self, nblk: usize, m: usize, n: usize, grid_x: usize) -> usize {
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
    pub(super) fn tiled_used_slices(k: usize, block_shift: u32) -> usize {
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
    pub(super) fn reduce_and_pool(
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
    pub(super) fn pool_a_scratch(&self, a_arg: KernA) {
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
    pub(super) fn gemm_halfw_nt<T>(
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
        let small = m > 1 && m <= 8;
        let (tiled_name, splitk_name): (&'static str, &'static str) = match (b_suf, act, small) {
            ("bf16", crate::dtype::Dtype::F16, false) => {
                ("gemm_halfw_tiled_f16_bf16", "gemm_halfw_splitk_f16_bf16")
            }
            ("bf16", crate::dtype::Dtype::F16, true) => {
                ("gemm_halfw_tiled8_f16_bf16", "gemm_halfw_splitk_f16_bf16")
            }
            ("bf16", crate::dtype::Dtype::BF16, false) => {
                ("gemm_halfw_tiled_bf16_bf16", "gemm_halfw_splitk_bf16_bf16")
            }
            ("bf16", crate::dtype::Dtype::BF16, true) => {
                ("gemm_halfw_tiled8_bf16_bf16", "gemm_halfw_splitk_bf16_bf16")
            }
            ("bf16", _, false) => ("gemm_halfw_tiled_f32_bf16", "gemm_halfw_splitk_f32_bf16"),
            ("bf16", _, true) => ("gemm_halfw_tiled8_f32_bf16", "gemm_halfw_splitk_f32_bf16"),
            ("f16", crate::dtype::Dtype::F16, false) => {
                ("gemm_halfw_tiled_f16_f16", "gemm_halfw_splitk_f16_f16")
            }
            ("f16", crate::dtype::Dtype::F16, true) => {
                ("gemm_halfw_tiled8_f16_f16", "gemm_halfw_splitk_f16_f16")
            }
            ("f16", crate::dtype::Dtype::BF16, false) => {
                ("gemm_halfw_tiled_bf16_f16", "gemm_halfw_splitk_bf16_f16")
            }
            ("f16", crate::dtype::Dtype::BF16, true) => {
                ("gemm_halfw_tiled8_bf16_f16", "gemm_halfw_splitk_bf16_f16")
            }
            ("f16", _, false) => ("gemm_halfw_tiled_f32_f16", "gemm_halfw_splitk_f32_f16"),
            ("f16", _, true) => ("gemm_halfw_tiled8_f32_f16", "gemm_halfw_splitk_f32_f16"),
            _ => unreachable!("gemm_halfw_nt: unknown weight suffix {b_suf}"),
        };
        let a_arg: KernA = match act {
            crate::dtype::Dtype::F16 => KernA::F16(self.cast_f16(a)?),
            crate::dtype::Dtype::BF16 => KernA::BF16(self.cast_bf16(a)?),
            _ => KernA::F32(a),
        };
        if m > 1 {
            // m>1: the tiled kernel — one block per (32 rows × 256 cols),
            // grid.z=S splits k into S·m·n partials combined by
            // gemm_i8_reduce (deterministic fixed-order reduction).
            // NOTE: the mma.sync tensor-core path was removed after the
            // sm_120 investigation (2026-08-25): the ptxas miscompiles the
            // fragment loads (SASS: LDS.U16 at 0x4040 with 0x800 shared —
            // out-of-bounds reads), the wmma API is gone from CUDA 13, and
            // tcgen05 is datacenter-only (sm_100a). The f32-accumulating
            // tiled kernel is the production path — it beats cuBLAS on all
            // measured shapes (1.06–3.4×).
            //
            // Adaptive k-split: S=16 was tuned for small prefill batches
            // (TTS/STT); for long-context prefill the 16·m·n partial buffer
            // explodes (m=2100, n=8192 → 1.1 GiB per call, allocated
            // fresh every GEMM outside the 8 MiB pool — tens of seconds of
            // cudaMalloc/cudaFree + traffic). Now S shrinks with m·n: the
            // partial budget stays within the pooled size, and when a single
            // slice already saturates the grid (or S=1 by budget) the kernel
            // writes C directly (no partial, no reduce).
            let nsup = k >> 5;
            let bm = if small { 8usize } else { 32usize };
            let grid_y = m.div_ceil(bm);
            let base_blocks = grid_x * grid_y;
            let target_blocks = 128usize;
            let mut slices = target_blocks.div_ceil(base_blocks.max(1)).clamp(1, 16);
            // Keep the partial buffer ≤ 6 MiB so it lives in the f32 pool
            // (CudaBuffer MAX_POOL_BYTES 8 MiB).
            let bytes_per_slice = m.saturating_mul(n).saturating_mul(4);
            if bytes_per_slice > 0 {
                let max_by_mem = (6 * 1024 * 1024) / bytes_per_slice;
                slices = slices.min(max_by_mem.max(1));
            }
            slices = slices.min(nsup.max(1));
            let f = self.function(tiled_name)?;
            let slices32 = slices as i32;
            if slices == 1 {
                let cfg = LaunchConfig {
                    grid_dim: (grid_x as u32, grid_y as u32, 1),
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
                la.arg(&*c);
                la.arg(&m32);
                la.arg(&k32);
                la.arg(&n32);
                la.arg(&slices32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                self.pool_a_scratch(a_arg);
                return Ok(());
            }
            let cpart = self.take_pooled(slices * m * n)?;
            let cfg = LaunchConfig {
                grid_dim: (grid_x as u32, grid_y as u32, slices as u32),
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
            la.arg(&slices32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            let nkz = nsup.div_ceil(slices);
            let used = nsup.div_ceil(nkz.max(1)).max(1);
            self.reduce_and_pool(cpart, c, m, n, used, slices * m * n)?;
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
    pub(super) fn gemm_cublas(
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

    pub(super) fn wrap_pooled(&self, slice: CudaSlice<f32>) -> Arc<CudaBuffer> {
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
    pub(super) fn attn_prefill_blas(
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
        causal_qpos0: Option<usize>,
    ) -> Result<bool, BackendError> {
        if crate::flags::cuda_no_cublas() || crate::flags::cuda_no_attn_blas() {
            return Ok(false);
        }
        let tkv_pad = (tkv + 7) & !7usize;
        let rows_pad = tq * tkv_pad;
        if rows_pad.saturating_mul(6) > 512 * 1024 * 1024 {
            return Ok(false);
        }
        // Чанк запросов: score/P [CH, tkv] остаются горячими в L2 и не
        // материализуем весь [tq, tkv] (было 30+ МБ на голову и read-back
        // из DRAM). Число gemm-вызовов растёт, но CPU-цена мала.
        let ch = tq.min(512).max(1);
        let q_stride = q.shape()[2];
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(_) => return Ok(false),
            }
        }
        let blas = guard.as_ref().expect("cuBLAS инициализирован").clone();
        let q16_len = ch * q_stride;
        let rows_ch = ch * tkv_pad;
        let need_f16 = q16_len + rows_ch;
        let need_f32 = rows_ch;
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
        use cudarc::driver::DevicePtr;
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
        let y_base = {
            let (p, _g) =
                cudarc::driver::DevicePtrMut::device_ptr_mut(y.as_cuda_mut(), &self.stream);
            p
        };
        let q_stride32 = q_stride as i32;
        let kv_stride = (kv_heads * hd) as i32;
        let q16_off = q16_len as u64 * 2;
        let tkv32 = tkv as i32;
        let tkvpad32 = tkv_pad as i32;
        let hd32 = hd as i32;
        let has_mask = if mask.is_some() { 1i32 } else { 0i32 };
        let mslice = match mask {
            Some(m) => m.as_cuda(),
            None => q.as_cuda(),
        };
        let scale = 1.0f32 / (hd as f32).sqrt();
        for q0 in (0..tq).step_by(ch) {
            let c = (tq - q0).min(ch);
            // Каузальная граница: запросы [q0, q0+c) видят ключи не дальше
            // абсолютной позиции q_pos0+q0+c-1 (позиции ключей = индексы KV).
            let klimit = match causal_qpos0 {
                Some(p0) => (p0 + q0 + c).min(tkv),
                None => tkv,
            };
            if klimit == 0 {
                continue;
            }
            // Q-чанк → f16 (одна голова за другой внутри цикла).
            {
                let f = self.function("cast_f32_f16_slice")?;
                let cfg = LaunchConfig::for_num_elems((c * q_stride) as u32);
                let mut la = self.launcher(&f);
                la.arg(q.as_cuda());
                la.arg(&mut *f16buf);
                let off = (q0 * q_stride) as i64;
                let n = (c * q_stride) as i32;
                la.arg(&off);
                la.arg(&n);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            let c32 = c as i32;
            for h in 0..n_heads {
                let g = h / (n_heads / kv_heads);
                self.gemm_ex_f16(
                    &blas,
                    k_base + (g * hd * 2) as u64,
                    kv_stride,
                    f16_base + (h * hd * 2) as u64,
                    q_stride32,
                    f32_base,
                    tkvpad32,
                    klimit as i32,
                    c32,
                    hd32,
                    scale,
                    true,
                    false,
                )?;
                {
                    let f = self.function("attn_softmax_mask_f16")?;
                    let cfg = LaunchConfig {
                        grid_dim: (c as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 256 * 4,
                    };
                    let sc_off = 0i64;
                    let p_off = q16_len as i64;
                    let stride32 = tkvpad32;
                    let mask_row0 = q0 as i32;
                    let mask_stride32 = tkv32;
                    let klimit32 = klimit as i32;
                    let mut la = self.launcher(&f);
                    la.arg(&*f32buf);
                    la.arg(mslice);
                    la.arg(&mut *f16buf);
                    la.arg(&klimit32);
                    la.arg(&has_mask);
                    la.arg(&sc_off);
                    la.arg(&p_off);
                    la.arg(&stride32);
                    la.arg(&mask_row0);
                    la.arg(&mask_stride32);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                }
                self.gemm_ex_f16(
                    &blas,
                    v_base + (g * hd * 2) as u64,
                    kv_stride,
                    f16_base + q16_off,
                    tkvpad32,
                    y_base + ((q0 * q_stride + h * hd) * 4) as u64,
                    q_stride32,
                    hd32,
                    c32,
                    klimit as i32,
                    1.0,
                    false,
                    false,
                )?;
            }
        }
        Ok(true)
    }

    /// Массив device-указателей на тензоры (один clone_htod) — форма
    /// передачи стейтов слотов в bulk-ядра без переделки владельца.
    pub(super) fn ptr_array(&self, ts: &[&Tensor]) -> Result<cudarc::driver::CudaSlice<u64>, BackendError> {
        let mut ptrs = Vec::with_capacity(ts.len());
        for t in ts {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(t.as_cuda(), &self.stream);
            ptrs.push(p);
        }
        self.stream.clone_htod(&ptrs).map_err(map_err)
    }

    /// cuBLAS gemm_ex: C[m,n] = alpha·op(A)·op(B), A/B в f16, C в f32.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_ex_f16(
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

    /// GEMM с bf16-весами в row-major (Qwen4 NINFER): активации кастуются в
    /// bf16, счёт — cuBLAS `gemm_ex` (BF16×BF16 → f32 accumulate, тензорные
    /// ядра). Ожидает k кратным 8 (формы модели — 2048/512/256/8192 и т.п.).
    pub(super) fn gemm_bf16_rows_raw(
        &self,
        a_bf: &cudarc::driver::CudaSlice<half::bf16>,
        w: &cudarc::driver::CudaSlice<half::bf16>,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Err(BackendError::UnsupportedFormat(
                "gemm_bf16_rows: CUDA_NO_CUBLAS=1, а FFMA-фолбэка для row-major bf16 нет".into(),
            ));
        }
        if !k.is_multiple_of(8) {
            return Err(BackendError::UnsupportedFormat(format!(
                "gemm_bf16_rows: k={k} не кратно 8 для cuBLAS bf16"
            )));
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    return Err(BackendError::native(format!(
                        "gemm_bf16_rows: cuBLAS unavailable: {e}"
                    )));
                }
            }
        }
        let blas = guard.as_ref().expect("cuBLAS инициализирован выше").clone();
        let alpha = 1.0f32;
        let beta = 0.0f32;
        use cudarc::driver::{DevicePtr, DevicePtrMut};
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
        res.map_err(|e| BackendError::native(format!("cublas gemm_ex bf16 rows: {e}")))?;
        Ok(())
    }

    /// bf16×bf16 → bf16 (row-major) для HC up-mix: без f32-буфера mix.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_nt_bf16_out_impl(
        &self,
        a: &Tensor,
        w: &cudarc::driver::CudaSlice<half::bf16>,
        c_bf: &cudarc::driver::CudaSlice<half::bf16>,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Err(BackendError::UnsupportedFormat(
                "gemm_nt_bf16_out: CUDA_NO_CUBLAS=1".into(),
            ));
        }
        if !k.is_multiple_of(8) {
            return Err(BackendError::UnsupportedFormat(format!(
                "gemm_nt_bf16_out: k={k} не кратно 8"
            )));
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    return Err(BackendError::native(format!(
                        "gemm_nt_bf16_out: cuBLAS unavailable: {e}"
                    )));
                }
            }
        }
        let blas = guard.as_ref().expect("cuBLAS инициализирован").clone();
        let mut a_tmp = if a.as_cuda_bf16_rows_opt().is_none() {
            Some(self.cast_bf16(a)?)
        } else {
            None
        };
        let a_bf = if let Some(t) = a_tmp.as_ref() {
            t
        } else {
            a.as_cuda_bf16_rows_opt().unwrap()
        };
        let alpha = 1.0f32;
        let beta = 0.0f32;
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        let res = {
            let (wptr, _w_guard) = w.device_ptr(&self.stream);
            let (aptr, _a_guard) = a_bf.device_ptr(&self.stream);
            let (cptr, _c_guard) = c_bf.device_ptr(&self.stream);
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
                    cudarc::cublas::sys::cudaDataType_t::CUDA_R_16BF,
                    n as i32,
                    cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            }
        };
        if let Some(t) = a_tmp.take() {
            self.pool_a_scratch(KernA::BF16(t));
        }
        res.map_err(|e| BackendError::native(format!("cublas gemm_ex bf16 out: {e}")))?;
        Ok(())
    }

    /// f16×f16 → f16 (row-major) для GDN-проекций: вчетверо меньше трафика
    /// conv/норм, точность выше bf16. A и W — row-major f16, C — pooled f16.
    pub(super) fn gemm_nt_f16_out_impl(
        &self,
        a: &Tensor,
        w: &Tensor,
        c: &Tensor,
    ) -> Result<bool, BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Ok(false);
        }
        let Some(a_f16) = a.as_cuda_f16_rows_opt() else {
            return Ok(false);
        };
        let Some(c_f16) = c.as_cuda_f16_rows_opt() else {
            return Ok(false);
        };
        let crate::backend::TensorInner::CudaF16(w_f16) = &w.inner else {
            return Ok(false);
        };
        if a.shape().len() != 2 || w.shape().len() != 2 || c.shape().len() != 2 {
            return Ok(false);
        }
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = w.shape()[0];
        if w.shape()[1] != k || c.shape() != [m, n] || !k.is_multiple_of(8) {
            return Ok(false);
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    return Err(BackendError::native(format!(
                        "gemm_nt_f16_out: cuBLAS unavailable: {e}"
                    )));
                }
            }
        }
        let blas = guard.as_ref().expect("cuBLAS инициализирован").clone();
        let alpha = 1.0f32;
        let beta = 0.0f32;
        use cudarc::driver::{DevicePtr, DevicePtrMut};
        let res = {
            let (wptr, _w_guard) = w_f16.device_ptr(&self.stream);
            let (aptr, _a_guard) = a_f16.device_ptr(&self.stream);
            let (cptr, _c_guard) = c_f16.device_ptr(&self.stream);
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
                    cudarc::cublas::sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    aptr as *const std::ffi::c_void,
                    cudarc::cublas::sys::cudaDataType_t::CUDA_R_16F,
                    k as i32,
                    &beta as *const f32 as *const std::ffi::c_void,
                    cptr as *mut std::ffi::c_void,
                    cudarc::cublas::sys::cudaDataType_t::CUDA_R_16F,
                    n as i32,
                    cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                    cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )
            }
        };
        res.map_err(|e| BackendError::native(format!("cublas gemm_ex f16 out: {e}")))?;
        Ok(true)
    }

    pub(super) fn gemm_bf16_rows(
        &self,
        a: &Tensor,
        w: &cudarc::driver::CudaSlice<half::bf16>,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        let a_bf = self.cast_bf16(a)?;
        let res = self.gemm_bf16_rows_raw(&a_bf, w, c, m, k, n);
        self.pool_a_scratch(KernA::BF16(a_bf));
        res
    }

    /// Prefill-GEMM на bf16-тензорных ядрах: вес раскладывается в плотный
    /// bf16 (`dequant_<name>_bf16`), активации кастуются в bf16, счёт —
    /// cuBLAS `gemm_ex` (16F×16F → 32F accumulate). На больших m это в разы
    /// быстрее FMA-ядер: у 27B prefill-FMA упирался в ~25 TFLOPS.
    /// `false` — cuBLAS недоступен или пришёл не тот формат: вызывающий
    /// идёт прежним путём.
    pub(super) fn gemm_packed_bf16(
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
    pub(super) fn gemm_rows_q(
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

    pub(super) fn gemm_packed_nt(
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
