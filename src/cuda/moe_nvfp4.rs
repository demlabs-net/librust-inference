//! MoE-декод по весам ModelOpt NVFP4 (`nvfp4_rg16`) — Qwen4-35B-A3B.

use super::*;

macro_rules! cuda_backend_moe_nvfp4 {
    () => {
    /// Банковый декод-GEMV MoE по `nvfp4_rg16`: `y[row] = Σ_t top_w[t] ·
    /// gs[id_t] · bank[id_t, row, :] · x`. Один запуск на весь топ (≤8):
    /// блок на строку, по варпу на эксперта из `ids` (выход `moe_route`).
    /// `bank` — упакованные строки [E·rows, k] (эксперт — blocks of `rows`),
    /// `gs` — [E] глобальных скейлов, `ids`/`top_w` — f32 [top].
    fn moe_experts_mv_nvfp4(
        &self,
        x: &Tensor,
        bank: &Tensor,
        ids: &Tensor,
        top_w: &Tensor,
        gs: &Tensor,
        y: &Tensor,
        rows: usize,
        top: usize,
    ) -> Result<(), BackendError> {
        let Some(p) = bank.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "moe_experts_mv_nvfp4: банк не в packed-представлении".into(),
            ));
        };
        if p.fmt != 18 {
            return Err(BackendError::UnsupportedFormat(format!(
                "moe_experts_mv_nvfp4: fmt {} вместо 18 (nvfp4_rg16)",
                p.fmt
            )));
        }
        if top == 0 || top > 8 {
            return Err(BackendError::Shape(format!(
                "moe_experts_mv_nvfp4: top={top} вне 1..=8 (варп на эксперта)"
            )));
        }
        let k = x.numel();
        if !k.is_multiple_of(128) {
            return Err(BackendError::Shape(format!(
                "moe_experts_mv_nvfp4: k={k} не кратен 128"
            )));
        }
        let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
        if p.row_bytes != want_rb {
            return Err(BackendError::Shape(format!(
                "moe_experts_mv_nvfp4: row_bytes {} != {want_rb} для k={k}",
                p.row_bytes
            )));
        }
        let f = self.function("moe_experts_mv_nvfp4_rg16_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (rows32, k32, rb32, top32) = (rows as i32, k as i32, p.row_bytes as i32, top as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&p.data);
        la.arg(ids.as_cuda());
        la.arg(top_w.as_cuda());
        la.arg(gs.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&rows32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&top32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    /// Слот-декод: без суммирования по топ-весам, `y[slot,row]`.
    fn moe_experts_mv_nvfp4_slots(
        &self,
        x: &Tensor,
        bank: &Tensor,
        ids: &Tensor,
        gs: &Tensor,
        y: &Tensor,
        rows: usize,
        top: usize,
    ) -> Result<(), BackendError> {
        self.moe_slots_common(
            "moe_experts_mv_slots_nvfp4_rg16_f32",
            x,
            bank,
            ids,
            gs,
            y,
            rows,
            top,
            x.numel(),
        )
    }

    /// Слот-декод с отдельным входом на слот (down-проекция).
    fn moe_experts_mv_nvfp4_slots_multi(
        &self,
        x: &Tensor,
        bank: &Tensor,
        ids: &Tensor,
        gs: &Tensor,
        y: &Tensor,
        rows: usize,
        top: usize,
    ) -> Result<(), BackendError> {
        self.moe_slots_common(
            "moe_experts_mv_slots_multi_x_nvfp4_rg16_f32",
            x,
            bank,
            ids,
            gs,
            y,
            rows,
            top,
            x.numel() / top.max(1),
        )
    }
    };
}

impl CudaBackend {
    /// Общая обвязка двух слот-ядер MoE: проверки геометрии и запуск
    /// (блок на строку, 8 варпов = слоты).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_slots_common(
        &self,
        fname: &'static str,
        x: &Tensor,
        bank: &Tensor,
        ids: &Tensor,
        gs: &Tensor,
        y: &Tensor,
        rows: usize,
        top: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        let Some(p) = bank.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "moe slots: банк не в packed-представлении".into(),
            ));
        };
        if p.fmt != 18 {
            return Err(BackendError::UnsupportedFormat(format!(
                "moe slots: fmt {} вместо 18 (nvfp4_rg16)",
                p.fmt
            )));
        }
        if top == 0 || top > 8 {
            return Err(BackendError::Shape(format!(
                "moe slots: top={top} вне 1..=8"
            )));
        }
        if !k.is_multiple_of(128) {
            return Err(BackendError::Shape(format!(
                "moe slots: k={k} не кратен 128"
            )));
        }
        let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
        if p.row_bytes != want_rb {
            return Err(BackendError::Shape(format!(
                "moe slots: row_bytes {} != {want_rb} для k={k}",
                p.row_bytes
            )));
        }
        if y.numel() != top * rows {
            return Err(BackendError::Shape(format!(
                "moe slots: y {} != top·rows {}",
                y.numel(),
                top * rows
            )));
        }
        if ids.numel() < top || gs.numel() == 0 {
            return Err(BackendError::Shape(
                "moe slots: ids/gs короче top/пусты".into(),
            ));
        }
        let f = self.function(fname)?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (rows32, k32, rb32, top32) =
            (rows as i32, k as i32, p.row_bytes as i32, top as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&p.data);
        la.arg(ids.as_cuda());
        la.arg(gs.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&rows32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&top32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
}