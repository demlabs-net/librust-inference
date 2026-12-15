//! W8A8 per-row int8 (`CudaI8Row`): активация квантизуется per-row в
//! скретч, GEMM идёт через cuBLAS INT8 tensor cores (int32), затем депост-
//! скейл (и опционально silu) в f32. Для m>8 — dequant в bf16 + cuBLAS bf16.

use super::*;

impl CudaBackend {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn gemm_nt_i8row(
        &self,
        a: &Tensor,
        data: &cudarc::driver::CudaSlice<i8>,
        wscale: &cudarc::driver::CudaSlice<f32>,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
        epilogue: Option<f32>,
    ) -> Result<(), BackendError> {
        if !matches!(a.inner, crate::backend::TensorInner::Cuda(_)) {
            return Err(BackendError::UnsupportedFormat(
                "CudaI8Row: активация должна быть f32 CUDA".into(),
            ));
        }
        if k == 0 || n == 0 || m == 0 {
            return Err(BackendError::Shape(format!(
                "CudaI8Row: k={k} n={n} m={m}"
            )));
        }
        if m <= 8 && k % 4 == 0 {
            if crate::flags::cuda_no_cublas() {
                return Err(BackendError::UnsupportedFormat(
                    "CudaI8Row: CUDA_NO_CUBLAS=1".into(),
                ));
            }
            let mut guard = lock_poison_resilient(&self.cublas);
            if guard.is_none() {
                match CudaBlas::new(self.stream.clone()) {
                    Ok(b) => *guard = Some(Arc::new(b)),
                    Err(e) => {
                        return Err(BackendError::native(format!(
                            "CudaI8Row: cuBLAS unavailable: {e}"
                        )));
                    }
                }
            }
            let blas = guard.as_ref().expect("cuBLAS инициализирован выше").clone();
            // 1) per-row квантизация активации [m, k] → int8 + scale[m].
            let need = m * k;
            let mut act_guard = lock_poison_resilient(&self.i8row_act);
            if !act_guard.as_ref().is_some_and(|s| s.len() >= need) {
                *act_guard =
                    Some(unsafe { self.stream.alloc::<i8>(need) }.map_err(map_err)?);
            }
            let mut asc_guard = lock_poison_resilient(&self.i8row_ascale);
            if !asc_guard.as_ref().is_some_and(|s| s.len() >= m) {
                *asc_guard =
                    Some(unsafe { self.stream.alloc::<f32>(m) }.map_err(map_err)?);
            }
            {
                let qa = act_guard.as_mut().expect("активационный скретч");
                let xs = asc_guard.as_mut().expect("скейл-скретч");
                let f = self.function("quant_i8_rowwise_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (m as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (m32, k32) = (m as i32, k as i32);
                let mut la = self.launcher(&f);
                la.arg(a.as_cuda());
                la.arg(&mut *qa);
                la.arg(&mut *xs);
                la.arg(&m32);
                la.arg(&k32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            // 2) cuBLAS INT8 GEMM: W[n,k]^T · X[m,k]^T → C32[m,n] (row-major).
            let need_c = m * n;
            let mut out_guard = lock_poison_resilient(&self.i8row_out);
            if !out_guard.as_ref().is_some_and(|s| s.len() >= need_c) {
                *out_guard =
                    Some(unsafe { self.stream.alloc::<i32>(need_c) }.map_err(map_err)?);
            }
            {
                let qa = act_guard.as_ref().expect("активационный скретч");
                let xs = asc_guard.as_ref().expect("скейл-скретч");
                let c32 = out_guard.as_mut().expect("int32-скретч");
                let alpha = 1i32;
                let beta = 0i32;
                use cudarc::driver::{DevicePtr, DevicePtrMut};
                let res = {
                    let (wptr, _w_guard) = data.device_ptr(&self.stream);
                    let (aptr, _a_guard) = qa.device_ptr(&self.stream);
                    let (cptr, _c_guard) = c32.device_ptr_mut(&self.stream);
                    unsafe {
                        cudarc::cublas::result::gemm_ex(
                            *blas.handle(),
                            cublasOperation_t::CUBLAS_OP_T,
                            cublasOperation_t::CUBLAS_OP_N,
                            n as i32,
                            m as i32,
                            k as i32,
                            &alpha as *const i32 as *const std::ffi::c_void,
                            wptr as *const std::ffi::c_void,
                            cudarc::cublas::sys::cudaDataType_t::CUDA_R_8I,
                            k as i32,
                            aptr as *const std::ffi::c_void,
                            cudarc::cublas::sys::cudaDataType_t::CUDA_R_8I,
                            k as i32,
                            &beta as *const i32 as *const std::ffi::c_void,
                            cptr as *mut std::ffi::c_void,
                            cudarc::cublas::sys::cudaDataType_t::CUDA_R_32I,
                            n as i32,
                            cudarc::cublas::sys::cublasComputeType_t::CUBLAS_COMPUTE_32I,
                            cudarc::cublas::sys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                        )
                    }
                };
                res.map_err(|e| BackendError::native(format!("cublas int8 gemm: {e}")))?;
                // 3) депост-скейл → f32 (и silu для HC-эпилога).
                let f = self.function("dequant_i8_gemm_f32")?;
                let cfg = LaunchConfig::for_num_elems((m * n) as u32);
                let (m32, n32, silu32) = (m as i32, n as i32, i32::from(epilogue.is_some()));
                let cs = epilogue.unwrap_or(1.0);
                let mut la = self.launcher(&f);
                la.arg(&*c32);
                la.arg(xs);
                la.arg(wscale);
                la.arg(c.as_cuda());
                la.arg(&m32);
                la.arg(&n32);
                la.arg(&silu32);
                la.arg(&cs);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            return Ok(());
        }
        // Prefill / прочие m: dequant в bf16-скретч + cuBLAS bf16.
        self.gemm_i8row_prefill(a, data, wscale, c, m, k, n)
    }

    #[allow(clippy::too_many_arguments)]
    fn gemm_i8row_prefill(
        &self,
        a: &Tensor,
        data: &cudarc::driver::CudaSlice<i8>,
        wscale: &cudarc::driver::CudaSlice<f32>,
        c: &Tensor,
        m: usize,
        k: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        if crate::flags::cuda_no_cublas() {
            return Err(BackendError::UnsupportedFormat(
                "gemm_i8row_prefill: CUDA_NO_CUBLAS=1".into(),
            ));
        }
        let mut guard = lock_poison_resilient(&self.cublas);
        if guard.is_none() {
            match CudaBlas::new(self.stream.clone()) {
                Ok(b) => *guard = Some(Arc::new(b)),
                Err(e) => {
                    return Err(BackendError::native(format!(
                        "gemm_i8row_prefill: cuBLAS unavailable: {e}"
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
            let f = self.function("dequant_i8row_bf16")?;
            let total = (n * k) as i64;
            let cfg = LaunchConfig::for_num_elems((n * k) as u32);
            let k32 = k as i32;
            let mut la = self.launcher(&f);
            la.arg(data);
            la.arg(wscale);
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
            res.map_err(|e| BackendError::native(format!("cublas gemm_ex i8row bf16: {e}")))?;
        }
        Ok(())
    }
}
