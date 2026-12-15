//! Плотные NVFP4-строки (`CudaPacked` fmt=18 с per-row scale в строке):
//! GEMV decode/verify (ядро 25_nvfp4_rows) и prefill-фолбэк через dequant в
//! bf16 + cuBLAS.

use super::*;

/// Байт на строку плотного NVFP4-веса: k/2 весов + k/16 скейлов + f32
/// row_scale, выровнено до 16 (8-байтные загрузки блока весов).
pub(super) fn nvfp4_dense_row_bytes(k: usize) -> usize {
    let base = k / 2 + k / 16 + 4;
    base.div_ceil(16) * 16
}

impl CudaBackend {
    /// Плотный NVFP4-вес (fmt 18, наша раскладка с row_scale)?
    pub(super) fn is_nvfp4_dense_packed(
        p: &crate::backend::CudaPackedWeights,
        k: usize,
    ) -> bool {
        p.fmt == 18
            && k > 0
            && k % 32 == 0
            && p.row_bytes == nvfp4_dense_row_bytes(k)
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_nt_nvfp4_dense(
        &self,
        a: &Tensor,
        p: &crate::backend::CudaPackedWeights,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
        epilogue: Option<f32>,
    ) -> Result<(), BackendError> {
        let a_is_bf16 = a.as_cuda_bf16_rows_opt().is_some();
        if !matches!(a.inner, crate::backend::TensorInner::Cuda(_)) && !a_is_bf16 {
            return Err(BackendError::UnsupportedFormat(
                "CudaNvfp4Rows: активация должна быть f32 или bf16 CUDA".into(),
            ));
        }
        if k == 0 || n == 0 || k % 32 != 0 || m == 0 {
            return Err(BackendError::Shape(format!(
                "CudaNvfp4Rows: k={k} n={n} m={m}"
            )));
        }
        if m <= 8 {
            if a_is_bf16 {
                return Err(BackendError::UnsupportedFormat(
                    "CudaNvfp4Rows: bf16-активация только для prefill (m>8)".into(),
                ));
            }
            if n <= 1024 && k >= 1024 {
                let nb = k >> 4;
                let block = if nb <= 128 { 128u32 } else { 256u32 };
                let (fname, need_scale) = if epilogue.is_some() {
                    ("gemv_nvfp4_rows_small_n_scale_silu_f32", true)
                } else {
                    ("gemv_nvfp4_rows_small_n_f32", false)
                };
                let f = self.function(fname)?;
                let cfg = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (block, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n32, k32, rb32, m32) = (n as i32, k as i32, p.row_bytes as i32, m as i32);
                let r0 = 0i32;
                let sc_val = epilogue.unwrap_or(1.0);
                let mut la = self.launcher(&f);
                la.arg(a.as_cuda());
                la.arg(&p.data);
                la.arg(c.as_cuda());
                la.arg(&n32);
                la.arg(&k32);
                la.arg(&rb32);
                la.arg(&m32);
                la.arg(&r0);
                if need_scale {
                    la.arg(&sc_val);
                }
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                return Ok(());
            }
            let (fname, need_scale) = if epilogue.is_some() {
                ("gemv_nvfp4_rows_multi_scale_silu_f32", true)
            } else {
                ("gemv_nvfp4_rows_multi_f32", false)
            };
            let f = self.function(fname)?;
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (n32, k32, rb32) = (n as i32, k as i32, p.row_bytes as i32);
            let sc_val = epilogue.unwrap_or(1.0);
            for row0 in (0..m).step_by(8) {
                let mc = (m - row0).min(8);
                let (mc32, r032) = (mc as i32, row0 as i32);
                let mut la = self.launcher(&f);
                la.arg(a.as_cuda());
                la.arg(&p.data);
                la.arg(c.as_cuda());
                la.arg(&n32);
                la.arg(&k32);
                la.arg(&rb32);
                la.arg(&mc32);
                la.arg(&r032);
                if need_scale {
                    la.arg(&sc_val);
                }
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            return Ok(());
        }
        self.gemm_nvfp4_dense_prefill(a, p, c, m, k, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_nvfp4_dense_prefill(
        &self,
        a: &Tensor,
        p: &crate::backend::CudaPackedWeights,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Err(BackendError::UnsupportedFormat(
                "gemm_nvfp4_dense_prefill: CUDA_NO_CUBLAS=1".into(),
            ));
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    return Err(BackendError::native(format!(
                        "gemm_nvfp4_dense_prefill: cuBLAS unavailable: {e}"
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
            let f = self.function("dequant_nvfp4_rows_bf16")?;
            let cfg = LaunchConfig::for_num_elems((n * k) as u32);
            let (r32, k32, rb32) = (n as i32, k as i32, p.row_bytes as i32);
            let mut la = self.launcher(&f);
            la.arg(&p.data);
            la.arg(&mut *w);
            la.arg(&r32);
            la.arg(&k32);
            la.arg(&rb32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;

            let a_is_bf16 = a.as_cuda_bf16_rows_opt().is_some();
            let a_bf_tmp = if a_is_bf16 { None } else { Some(self.cast_bf16(a)?) };
            let a_bf: &cudarc::driver::CudaSlice<half::bf16> = if let Some(t) = a_bf_tmp.as_ref() {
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
            if let Some(t) = a_bf_tmp {
                self.pool_a_scratch(KernA::BF16(t));
            }
            res.map_err(|e| BackendError::native(format!("cublas gemm_ex nvfp4 rows m={m} n={n} k={k} rb={}: {e}", p.row_bytes)))?;
        }
        Ok(())
    }
}
