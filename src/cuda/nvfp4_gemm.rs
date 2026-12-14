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
        if want_rb % 4 != 0 {
            return Err(BackendError::Shape(format!(
                "gemm_nvfp4: row_bytes {want_rb} не кратен 4 (k={k})"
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

    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_gemm_nvfp4(
        &self,
        a: &Tensor,
        bank: &Tensor,
        gs: &Tensor,
        offs: &Tensor,
        slots: &Tensor,
        c: &Tensor,
        e_count: usize,
        rows: usize,
        div: usize,
        max_tiles: usize,
    ) -> Result<(), BackendError> {
        let Some(p) = bank.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "moe_grouped_gemm_nvfp4: веса не в packed-представлении".into(),
            ));
        };
        if p.fmt != 18 {
            return Err(BackendError::UnsupportedFormat(format!(
                "moe_grouped_gemm_nvfp4: fmt {} вместо 18 (nvfp4_rg16)",
                p.fmt
            )));
        }
        let (m_in, k) = (a.shape()[0], a.shape()[1]);
        let total = c.shape()[0];
        if c.shape()[1] != rows {
            return Err(BackendError::Shape(format!(
                "moe_grouped_gemm_nvfp4: c {:?} != rows {rows}",
                c.shape()
            )));
        }
        if div == 0 || gs.numel() != e_count || offs.numel() != e_count + 1 || slots.numel() != total {
            return Err(BackendError::Shape(format!(
                "moe_grouped_gemm_nvfp4: div={div} gs={} offs={} slots={} total={total}",
                gs.numel(),
                offs.numel(),
                slots.numel()
            )));
        }
        if bank.shape()[0] != e_count * rows {
            return Err(BackendError::Shape(format!(
                "moe_grouped_gemm_nvfp4: банк {:?} != E*rows {e_count}*{rows}",
                bank.shape()
            )));
        }
        if !k.is_multiple_of(32) {
            return Err(BackendError::Shape(format!(
                "moe_grouped_gemm_nvfp4: k={k} не кратен 32"
            )));
        }
        let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
        if p.row_bytes != want_rb {
            return Err(BackendError::Shape(format!(
                "moe_grouped_gemm_nvfp4: row_bytes {} != {want_rb}",
                p.row_bytes
            )));
        }
        if want_rb % 4 != 0 {
            return Err(BackendError::Shape(format!(
                "moe_grouped_gemm_nvfp4: row_bytes {want_rb} не кратен 4 (k={k})"
            )));
        }
        if total == 0 || e_count == 0 || rows == 0 || max_tiles == 0 {
            return Ok(());
        }
        if m_in == 0 {
            return Err(BackendError::Shape(
                "moe_grouped_gemm_nvfp4: пустой вход".into(),
            ));
        }
        let f = self.function("moe_grouped_gemm_nvfp4_rg16_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (
                rows.div_ceil(128) as u32,
                e_count as u32,
                max_tiles as u32,
            ),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (e32, rows32, k32, rb32, div32, mt32) = (
            e_count as i32,
            rows as i32,
            k as i32,
            p.row_bytes as i32,
            div as i32,
            max_tiles as i32,
        );
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(&p.data);
        la.arg(gs.as_cuda());
        la.arg(offs.as_cuda());
        la.arg(slots.as_cuda());
        la.arg(c.as_cuda_mut());
        la.arg(&e32);
        la.arg(&rows32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&div32);
        la.arg(&mt32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn moe_slots_combine(
        &self,
        y: &Tensor,
        wts: &Tensor,
        out: &Tensor,
        t: usize,
        top_k: usize,
        h: usize,
    ) -> Result<(), BackendError> {
        if y.shape() != [t * top_k, h]
            || wts.numel() != t * top_k
            || out.shape() != [t, h]
        {
            return Err(BackendError::Shape(format!(
                "moe_slots_combine: y {:?} wts {} out {:?} (t={t}, top_k={top_k}, h={h})",
                y.shape(),
                wts.numel(),
                out.shape()
            )));
        }
        if t == 0 || top_k == 0 || h == 0 {
            return Ok(());
        }
        let total = t * h;
        let f = self.function("moe_slots_combine_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (total.div_ceil(256) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t32, k32, h32) = (t as i32, top_k as i32, h as i32);
        let mut la = self.launcher(&f);
        la.arg(y.as_cuda());
        la.arg(wts.as_cuda());
        la.arg(out.as_cuda_mut());
        la.arg(&t32);
        la.arg(&k32);
        la.arg(&h32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    };
}
