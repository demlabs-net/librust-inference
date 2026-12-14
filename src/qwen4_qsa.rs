//! QSA (Qwen4 sparse attention): состояние индексера на сессию и обновление
//! пула pooled-ключей блоков.
//!
//! Блок = `ratio=4` токена. Pooled-ключ блока: среднее сырых idx_k строк блока
//! → `k_layernorm` (1-центрированный RMSNorm по idx_dim) → RoPE на позиции
//! НАЧАЛА блока (rot = main head_dim·partial). Пул копится на устройстве
//! `[cap_blocks, idx_dim]`; незавершённый хвост (до ratio−1 строк сырых idx_k)
//! тоже живёт на устройстве (`pending [ratio, idx_dim]`) — ни одного D2H/синка
//! на шаг декода: блок сворачивается kernels'ами, когда набирается ratio строк.

use crate::backend::{Backend, Tensor};
use crate::error::BackendError;
use crate::qwen4::Qwen4Config;
use crate::qwen4_attn::{rope_half_table, rope_tables_at};

pub struct DevQsaState {
    /// Пул полных блоков: [cap_blocks, idx_dim] f32 (норма+RoPE).
    pub pooled: Tensor,
    pub cap_blocks: usize,
    /// Число полных блоков (== pos / ratio).
    pub nblocks: usize,
    /// Сырые idx_k-строки незавершённого блока на устройстве: [ratio, idx_dim].
    pub pending: Tensor,
    /// Число занятых строк pending (== pos % ratio).
    pub pending_rows: usize,
    /// Отладочные переключатели ветки внимания: форсировать sparse при
    /// visible ≤ causal_limit (проверка паритета sparse==dense) или dense.
    pub force_sparse: bool,
    pub force_dense: bool,
    /// Последние сырые idx_k-строки [t, idx_dim] (для отката спек-верификации:
    /// переигровка update_pooled на принятом префиксе).
    pub last_idx_k: Option<Tensor>,
}

impl DevQsaState {
    pub fn new(b: &dyn Backend, idx_dim: usize, ratio: usize) -> Result<Self, BackendError> {
        if idx_dim == 0 || ratio == 0 {
            return Err(BackendError::Shape("qsa: нулевые idx_dim/ratio".into()));
        }
        let cap = 64usize;
        Ok(Self {
            pooled: b.zeros_clean(vec![cap, idx_dim])?,
            cap_blocks: cap,
            nblocks: 0,
            pending: b.zeros_clean(vec![ratio, idx_dim])?,
            pending_rows: 0,
            force_sparse: false,
            force_dense: false,
            last_idx_k: None,
        })
    }

    fn ensure_cap(&mut self, b: &dyn Backend, needed: usize, idx_dim: usize) -> Result<(), BackendError> {
        if needed <= self.cap_blocks {
            return Ok(());
        }
        let mut cap = self.cap_blocks.max(1);
        while cap < needed {
            cap = cap.saturating_mul(2);
        }
        let mut np = b.empty(vec![cap, idx_dim])?;
        if self.nblocks > 0 {
            let n = self.nblocks * idx_dim;
            b.copy_range(&self.pooled, 0, &np, 0, n)?;
        }
        self.pooled = np;
        self.cap_blocks = cap;
        Ok(())
    }

    /// Свернуть один блок из строк `rows [ratio, idx_dim]` в pooled[nblocks++].
    #[allow(clippy::too_many_arguments)]
    fn finalize_block(
        &mut self,
        b: &dyn Backend,
        cfg: &Qwen4Config,
        rows: &Tensor,
        idx_k_ln: &Tensor,
        idx_dim: usize,
        rope_hd: usize,
        rotary: usize,
        half: usize,
        rope_partial: f32,
        rope_theta: f64,
    ) -> Result<(), BackendError> {
        let ratio = cfg.idx_ratio;
        let mut sums = b.empty(vec![1, idx_dim])?;
        b.sum_rows_grouped(rows, &mut sums, ratio)?;
        let mut mean = b.empty(vec![1, idx_dim])?;
        b.scale(&sums, &mut mean, 1.0 / ratio as f32)?;
        let mut normed = b.empty(vec![1, idx_dim])?;
        b.rmsnorm_grouped(&mean, idx_k_ln, &mut normed, idx_dim, cfg.eps, true)?;
        let mut roped = b.empty(vec![1, idx_dim])?;
        if half > 0 && rotary <= idx_dim {
            let block_start = self.nblocks * ratio;
            let (cos, sin) = rope_tables_at(block_start, 1, rope_hd, rope_partial, rope_theta);
            let ct = b.from_cpu_f32(&cos[..half], vec![1, half])?;
            let st = b.from_cpu_f32(&sin[..half], vec![1, half])?;
            let normed3 = normed.view_restricted(vec![1, 1, idx_dim]);
            let roped3 = roped.view_restricted(vec![1, 1, idx_dim]);
            b.rope_head(&normed3, &ct, &st, &roped3, 1, rotary)?;
        } else {
            b.scale(&normed, &mut roped, 1.0)?;
        }
        self.ensure_cap(b, self.nblocks + 1, idx_dim)?;
        b.copy_range(&roped, 0, &self.pooled, self.nblocks * idx_dim, idx_dim)?;
        self.nblocks += 1;
        Ok(())
    }

    /// Обновить пул блоками из новых токенов `idx_k [t, idx_dim]` начиная с
    /// абсолютной позиции `pos0`. `idx_k_ln` — вес k_layernorm [idx_dim].
    #[allow(clippy::too_many_arguments)]
    pub fn update_pooled(
        &mut self,
        b: &dyn Backend,
        cfg: &Qwen4Config,
        idx_k: &Tensor,
        pos0: usize,
        t: usize,
        idx_k_ln: &Tensor,
        idx_dim: usize,
        rope_hd: usize,
        rope_partial: f32,
        rope_theta: f64,
    ) -> Result<(), BackendError> {
        let ratio = cfg.idx_ratio;
        if idx_dim == 0 || rope_hd == 0 || ratio == 0 {
            return Err(BackendError::Shape("qsa: нулевые размерности".into()));
        }
        let rotary = ((rope_hd as f32) * rope_partial) as usize;
        let half = rotary / 2;
        let start = self.pending_rows;
        if self.nblocks != pos0 / ratio || start != pos0 % ratio {
            return Err(BackendError::Shape(format!(
                "qsa: состояние (nblocks={}, pending={start}) не подходит к pos0={pos0} (ratio={ratio})",
                self.nblocks
            )));
        }
        if t == 0 {
            return Ok(());
        }
        let mut t_off = 0usize;
        // 1) Граничный блок: старые pending-строки + первые (ratio-start) новых.
        if start > 0 {
            let need = ratio - start;
            if t < need {
                // Блок ещё не заполнен — копим сырые строки на устройстве.
                b.copy_range(
                    idx_k,
                    0,
                    &self.pending,
                    start * idx_dim,
                    t * idx_dim,
                )?;
                self.pending_rows += t;
                return Ok(());
            }
            let mut rows = b.empty(vec![ratio, idx_dim])?;
            b.copy_range(&self.pending, 0, &rows, 0, start * idx_dim)?;
            b.copy_range(idx_k, 0, &rows, start * idx_dim, need * idx_dim)?;
            self.finalize_block(
                b,
                cfg,
                &rows,
                idx_k_ln,
                idx_dim,
                rope_hd,
                rotary,
                half,
                rope_partial,
                rope_theta,
            )?;
            self.pending_rows = 0;
            t_off = need;
        }
        // 2) Выровненный остаток новых токенов: полные блоки — на устройстве.
        let rem_rows = t - t_off;
        let full_blocks = rem_rows / ratio;
        let leftover = rem_rows % ratio;
        if full_blocks > 0 {
            let rows_full = full_blocks * ratio;
            let kpart_owned;
            let kpart_view;
            let kpart: &Tensor = if t_off == 0 {
                kpart_view = idx_k.view_restricted(vec![rows_full, idx_dim]);
                &kpart_view
            } else {
                kpart_owned = b.empty(vec![rows_full, idx_dim])?;
                b.copy_range(
                    idx_k,
                    t_off * idx_dim,
                    &kpart_owned,
                    0,
                    rows_full * idx_dim,
                )?;
                &kpart_owned
            };
            let mut sums = b.empty(vec![full_blocks, idx_dim])?;
            b.sum_rows_grouped(kpart, &mut sums, ratio)?;
            let mut mean = b.empty(vec![full_blocks, idx_dim])?;
            b.scale(&sums, &mut mean, 1.0 / ratio as f32)?;
            let mut normed = b.empty(vec![full_blocks, idx_dim])?;
            b.rmsnorm_grouped(&mean, idx_k_ln, &mut normed, idx_dim, cfg.eps, true)?;
            // RoPE на позициях начал новых блоков (шаг ratio).
            let block_start0 = self.nblocks * ratio;
            let (ch, sh) = rope_half_table(
                block_start0,
                ratio,
                full_blocks,
                rope_hd,
                rope_partial,
                rope_theta,
            );
            let mut roped = b.empty(vec![full_blocks, idx_dim])?;
            if half > 0 && rotary <= idx_dim {
                let ct = b.from_cpu_f32(&ch, vec![full_blocks, half])?;
                let st = b.from_cpu_f32(&sh, vec![full_blocks, half])?;
                let normed3 = normed.view_restricted(vec![1, full_blocks, idx_dim]);
                let roped3 = roped.view_restricted(vec![1, full_blocks, idx_dim]);
                b.rope_head(&normed3, &ct, &st, &roped3, 1, rotary)?;
            } else {
                b.scale(&normed, &mut roped, 1.0)?;
            }
            self.ensure_cap(b, self.nblocks + full_blocks, idx_dim)?;
            b.copy_range(
                &roped,
                0,
                &self.pooled,
                self.nblocks * idx_dim,
                full_blocks * idx_dim,
            )?;
            self.nblocks += full_blocks;
            t_off += rows_full;
        }
        // 3) Хвост незавершённого блока — в device pending.
        if leftover > 0 {
            b.copy_range(
                idx_k,
                t_off * idx_dim,
                &self.pending,
                0,
                leftover * idx_dim,
            )?;
            self.pending_rows = leftover;
        }
        Ok(())
    }
}
