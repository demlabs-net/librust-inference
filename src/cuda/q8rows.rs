//! Плотные int8-веса в row-major раскладке (`CudaI8Rows`): быстрый GEMV
//! decode/verify (ядро 24_q8rows) и prefill-фолбэк через dequant в bf16 +
//! cuBLAS (вес раскрывается один раз на батч токенов).

use super::*;

impl CudaBackend {
    /// GEMV/GEMM по `CudaI8Rows`: m<=8 — свои ядра (f32 активации, скейл на
    /// 32-блок), m>8 — dequant в bf16-скретч + cuBLAS bf16. `epilogue` —
    /// Some(scale) для `silu(scale·acc)` (HC down), None — чистый GEMM.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_nt_i8rows(
        &self,
        a: &Tensor,
        data: &cudarc::driver::CudaSlice<i8>,
        wscale: &cudarc::driver::CudaSlice<f32>,
        nblk: usize,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
        epilogue: Option<f32>,
    ) -> Result<(), BackendError> {
        if !matches!(a.inner, crate::backend::TensorInner::Cuda(_)) {
            return Err(BackendError::UnsupportedFormat(
                "CudaI8Rows: активация должна быть f32 CUDA".into(),
            ));
        }
        if k == 0 || n == 0 || k % 32 != 0 || nblk != k / 32 {
            return Err(BackendError::Shape(format!(
                "CudaI8Rows: k={k} n={n} nblk={nblk}"
            )));
        }
        if m >= 1 && m <= 8 {
            if n <= 1024 && k >= 1024 {
                let (fname, block) = if epilogue.is_some() {
                    ("gemv_q8rows_small_n_scale_silu_f32", 256u32)
                } else {
                    ("gemv_q8rows_small_n_f32", 256u32)
                };
                let f = self.function(fname)?;
                let cfg = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n32, k32, m32) = (n as i32, k as i32, m as i32);
                let r0 = 0i32;
                let mut la = self.launcher(&f);
                la.arg(a.as_cuda());
                la.arg(data);
                la.arg(wscale);
                la.arg(c.as_cuda());
                la.arg(&n32);
                la.arg(&k32);
                la.arg(&m32);
                la.arg(&r0);
                let sc_val = epilogue.unwrap_or(1.0);
                if epilogue.is_some() {
                    la.arg(&sc_val);
                }
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                return Ok(());
            }
            let (fname, need_scale) = if epilogue.is_some() {
                ("gemv_q8rows_multi_scale_silu_f32", true)
            } else {
                ("gemv_q8rows_multi_f32", false)
            };
            let f = self.function(fname)?;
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
                la.arg(data);
                la.arg(wscale);
                la.arg(c.as_cuda());
                la.arg(&n32);
                la.arg(&k32);
                la.arg(&mc32);
                la.arg(&r032);
                let sc_val = epilogue.unwrap_or(1.0);
                if need_scale {
                    la.arg(&sc_val);
                }
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            return Ok(());
        }
        // Prefill: раскрыть int8-строки в bf16-скретч и отдать cuBLAS.
        self.gemm_i8rows_bf16(a, data, wscale, nblk, c, m, k, n)
    }

    /// Prefill-фолбэк для `CudaI8Rows` (m>8): dequant веса в общий bf16-скретч
    /// (там же, где packed-bf16) + cuBLAS bf16 tensor-core GEMM.
    #[allow(clippy::too_many_arguments)]
    fn gemm_i8rows_bf16(
        &self,
        a: &Tensor,
        data: &cudarc::driver::CudaSlice<i8>,
        scale: &cudarc::driver::CudaSlice<f32>,
        nblk: usize,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Err(BackendError::UnsupportedFormat(
                "gemm_i8rows_bf16: CUDA_NO_CUBLAS=1, FFMA-фолбэка для prefill нет".into(),
            ));
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    return Err(BackendError::native(format!(
                        "gemm_i8rows_bf16: cuBLAS unavailable: {e}"
                    )));
                }
            }
        }
        let blas = guard.as_ref().expect("cuBLAS инициализирован выше").clone();
        {
            let mut slot = lock_poison_resilient(&self.bf16_scratch);
            if !slot.as_ref().is_some_and(|s| s.len() >= n * k) {
                *slot =
                    Some(unsafe { self.stream.alloc::<half::bf16>(n * k) }.map_err(map_err)?);
            }
            let w = slot.as_mut().expect("скретч выделен выше");
            let f = self.function("dequant_q8rows_bf16")?;
            let total = (n * k) as i64;
            let cfg = LaunchConfig::for_num_elems((n * k) as u32);
            let k32 = k as i32;
            let mut la = self.launcher(&f);
            la.arg(data);
            la.arg(scale);
            la.arg(&mut *w);
            la.arg(&total);
            la.arg(&k32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;

            let a_bf = self.cast_bf16(a)?;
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
            self.pool_a_scratch(KernA::BF16(a_bf));
            res.map_err(|e| BackendError::native(format!("cublas gemm_ex i8rows bf16: {e}")))?;
        }
        Ok(())
    }
}
