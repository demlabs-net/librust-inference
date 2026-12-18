//! публичные gemm/gemm_nt — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_gemm {
    () => {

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

    fn gemm_nt_f16_out(&self, a: &Tensor, w: &Tensor, c: &Tensor) -> Result<bool, BackendError> {
        self.gemm_nt_f16_out_impl(a, w, c)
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
            if Self::is_nvfp4_dense_packed(w, k) {
                return self.gemm_nt_nvfp4_dense(a, w, c, m, k, n, None);
            }
            return self.gemm_rows_q(a, &w.data, w.fmt, w.row_bytes, c, m, k, n);
        }
        // bf16-активация × bf16-row веса: cuBLAS bf16 напрямую, без cast-ядра.
        if let Some(a_bf) = a.as_cuda_bf16_rows_opt() {
            if let crate::backend::TensorInner::CudaBF16Rows(wb) = &b.inner {
                return self.gemm_bf16_rows_raw(a_bf, wb, c, m, k, n);
            }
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
        if let crate::backend::TensorInner::CudaI8Row { data, scale } = &b.inner {
            return self.gemm_nt_i8row(a, data, scale, c, m, k, n, None);
        }
        if let crate::backend::TensorInner::CudaI8Rows { data, scale, nblk } = &b.inner {
            return self.gemm_nt_i8rows(a, data, scale, *nblk, c, m, k, n, None);
        }
        if let crate::backend::TensorInner::CudaBF16Rows(b16) = &b.inner {
            if m >= 1
                && m <= 8
                && k >= 8
                && k.is_multiple_of(8)
                && matches!(a.inner, crate::backend::TensorInner::Cuda(_))
            {
                if n <= 1024 && k >= 1024 {
                    let f = self.function("gemv_bf16_rows_small_n_f32")?;
                    let cfg = LaunchConfig {
                        grid_dim: (n as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let (n32, k32, m32) = (n as i32, k as i32, m as i32);
                    let r0 = 0i32;
                    let mut la = self.launcher(&f);
                    la.arg(a.as_cuda());
                    la.arg(b16);
                    la.arg(c.as_cuda());
                    la.arg(&n32);
                    la.arg(&k32);
                    la.arg(&m32);
                    la.arg(&r0);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                    return Ok(());
                }
                let f = self.function("gemv_bf16_rows_multi_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (n.div_ceil(8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n32, k32) = (n as i32, k as i32);
                for row0 in (0..m).step_by(8) {
                    let mc = (m - row0).min(8);
                    let (mc32, r032) = (mc as i32, row0 as i32);
                    let mut la = self.launcher(&f);
                    la.arg(a.as_cuda());
                    la.arg(b16);
                    la.arg(c.as_cuda());
                    la.arg(&n32);
                    la.arg(&k32);
                    la.arg(&mc32);
                    la.arg(&r032);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                }
                return Ok(());
            }
            return self.gemm_bf16_rows(a, b16, c, m, k, n);
        }
        if let crate::backend::TensorInner::CudaBF16(b16) = &b.inner {
            // m=1: заказной GEMV по kb-major bf16 (один запуск, полные
            // 64-Б сектора). Активация — f32 (обычный activation_dtype);
            // иначе — прежний split-k с кастом.
            if m == 1
                && k >= 32
                && k.is_multiple_of(32)
                && matches!(a.inner, crate::backend::TensorInner::Cuda(_))
            {
                let f = self.function("gemv_bf16_kb_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (n.div_ceil(8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n32, k32) = (n as i32, k as i32);
                let mut la = self.launcher(&f);
                la.arg(a.as_cuda());
                la.arg(b16);
                la.arg(c.as_cuda());
                la.arg(&n32);
                la.arg(&k32);
                return unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err);
            }
            let multi_ok = k >= 32
                && k.is_multiple_of(32)
                && matches!(a.inner, crate::backend::TensorInner::Cuda(_))
                && (m <= 8 || (m <= 32 && n <= 4096));
            if m >= 2 && multi_ok {
                let f = self.function("gemv_bf16_kb_multi_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (n.div_ceil(8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n32, k32) = (n as i32, k as i32);
                for row0 in (0..m).step_by(8) {
                    let mc = (m - row0).min(8);
                    let (mc32, r032) = (mc as i32, row0 as i32);
                    let mut la = self.launcher(&f);
                    la.arg(a.as_cuda());
                    la.arg(b16);
                    la.arg(c.as_cuda());
                    la.arg(&n32);
                    la.arg(&k32);
                    la.arg(&mc32);
                    la.arg(&r032);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                }
                return Ok(());
            }
            return self.gemm_halfw_nt(a, b16, c, m, k, n, "bf16");
        }
        if let crate::backend::TensorInner::CudaF16(b16) = &b.inner {
            let multi_ok = k >= 32
                && k.is_multiple_of(32)
                && matches!(a.inner, crate::backend::TensorInner::Cuda(_))
                && (m <= 8 || (m <= 32 && n <= 4096));
            if m >= 1 && multi_ok {
                let f = self.function("gemv_f16_kb_multi_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (n.div_ceil(8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n32, k32) = (n as i32, k as i32);
                for row0 in (0..m).step_by(8) {
                    let mc = (m - row0).min(8);
                    let (mc32, r032) = (mc as i32, row0 as i32);
                    let mut la = self.launcher(&f);
                    la.arg(a.as_cuda());
                    la.arg(b16);
                    la.arg(c.as_cuda());
                    la.arg(&n32);
                    la.arg(&k32);
                    la.arg(&mc32);
                    la.arg(&r032);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                }
                return Ok(());
            }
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
    };
}
