//! Prefill-GEMM по весам ModelOpt NVFP4 (`nvfp4_rg16`) — M1.4.

use super::*;

macro_rules! cuda_backend_nvfp4_gemm {
    () => {
    /// C[m,n] = gs · A[m,k] · Wᵀ, W — упакованные строки `[n, row_bytes]`
    /// (`nvfp4_rg16`). Плитка 64×64, деквант W в shared — FFMA-путь без MMA
    /// (риск-трек M1.4: FP4-тензорные ядра — отдельно, ворота здесь ≥1.2K tok/s).
    fn gemm_nvfp4(
        &self,
        a: &Tensor,
        w: &Tensor,
        c: &Tensor,
        global_scale: f32,
    ) -> Result<(), BackendError> {
        let Some(p) = w.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "gemm_nvfp4: веса не в packed-представлении".into(),
            ));
        };
        if p.fmt != 18 {
            return Err(BackendError::UnsupportedFormat(format!(
                "gemm_nvfp4: fmt {} вместо 18 (nvfp4_rg16)",
                p.fmt
            )));
        }
        let (m, k) = (a.shape()[0], a.shape()[1]);
        let n = w.shape()[0];
        if !k.is_multiple_of(32) {
            return Err(BackendError::Shape(format!(
                "gemm_nvfp4: k={k} не кратен 32 (шаг плитки)"
            )));
        }
        let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
        if p.row_bytes != want_rb {
            return Err(BackendError::Shape(format!(
                "gemm_nvfp4: row_bytes {} != {want_rb} для k={k}",
                p.row_bytes
            )));
        }
        let f = self.function("gemm_nvfp4_rg16_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (n.div_ceil(64) as u32, m.div_ceil(64) as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (m32, n32, k32, rb32) = (m as i32, n as i32, k as i32, p.row_bytes as i32);
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(&p.data);
        la.arg(c.as_cuda_mut());
        la.arg(&m32);
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&global_scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    };
}
