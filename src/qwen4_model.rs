//! Хостовая сборка модели Qwen4 (M2.4e): эмбеддинг → гипер-потоки → слои
//! (PLE + HC + GDN/attention + MoE) → финальный микшер → lm_head.
//!
//! Это эталон всей проводки слоёв (кто куда прибавляется): на device-путь
//! (M2.6) переносится ровно эта последовательность. Сверка —
//! `tests/qwen4_model.rs`: hidden и логиты против reference-модели на малой
//! конфигурации (2 слоя: GDN + full, PLE на первом).

use crate::qwen4_attn::{AttnWeights, attention_forward};
use crate::qwen4_gdn::{GdnWeights, gdn_forward};
use crate::qwen4_ops::{GatedResidualW, MoeWeights, PleWeights, gated_residual_w, moe_forward, ple_forward};
use crate::qwen4_ple::Qwen4Ngram;

/// Один слой модели.
pub struct HostLayer<'a> {
    pub is_full: bool,
    pub attn_hc: GatedResidualW<'a>,
    pub mlp_hc: GatedResidualW<'a>,
    pub gdn: Option<GdnWeights<'a>>,
    pub attn: Option<AttnWeights<'a>>,
    pub moe: MoeWeights<'a>,
    /// PLE-слой (только на своём слое).
    pub ple: Option<PleWeights<'a>>,
}

/// Модель целиком (веса — срезы, без владения).
pub struct HostModel<'a> {
    pub hidden: usize,
    pub hc: usize,
    pub lowrank: usize,
    pub eps: f32,
    pub vocab: usize,
    pub embed: &'a [f32],          // [vocab, hidden]
    pub final_hc: GatedResidualW<'a>,
    pub layers: Vec<HostLayer<'a>>,
    pub ple_ngram: Qwen4Ngram,
    pub ple_table: &'a [f32],      // плоская [rows, head_dim]
    pub lm_head: &'a [f32],        // [vocab, hidden]
}

impl<'a> HostModel<'a> {
    /// Скрытые состояния последнего слоя: [t, hidden].
    pub fn hidden(&self, ids: &[u32]) -> Vec<f32> {
        let t = ids.len();
        let h = self.hidden;
        let hc = self.hc;
        let width = hc * h;
        // эмбеддинг, повторённый по потокам: x.repeat(1,1,hc)
        let mut x = vec![0.0f32; t * width];
        for (r, &id) in ids.iter().enumerate() {
            let row = &self.embed[id as usize * h..(id as usize + 1) * h];
            for s in 0..hc {
                x[r * width + s * h..r * width + (s + 1) * h].copy_from_slice(row);
            }
        }
        // ngram-id PLE — по всей последовательности сразу
        let ngram_ids = self.ple_ngram.ids(ids);
        let nheads = self.ple_ngram.ngram_heads;
        let head_dim = self.ple_ngram.head_dim;
        let ple_dim = nheads * head_dim;
        let mut emb = vec![0.0f32; t * ple_dim];
        for r in 0..t {
            for hh in 0..nheads {
                let row = ngram_ids[r * nheads + hh] as usize;
                let src = &self.ple_table[row * head_dim..(row + 1) * head_dim];
                emb[r * ple_dim + hh * head_dim..r * ple_dim + (hh + 1) * head_dim]
                    .copy_from_slice(src);
            }
        }

        for layer in &self.layers {
            if let Some(ple) = layer.ple.as_ref() {
                let p = ple_forward(ple, &x, &emb, t, h, hc, ple_dim, self.eps);
                for (a, b) in x.iter_mut().zip(&p) {
                    *a += b;
                }
            }
            // ── attention/linear блок через гипер-связь ──
            let (mixed, inj) = gated_residual_w(&layer.attn_hc, &x, t, h, hc, self.lowrank, self.eps);
            let out = if let Some(g) = layer.gdn.as_ref() {
                gdn_forward(g, &mixed, t, h, self.eps, 64)
            } else if let Some(a) = layer.attn.as_ref() {
                attention_forward(a, &mixed, t, h)
            } else {
                unreachable!("слой без GDN и без attention")
            };
            let inj = inj.expect("инъекция у attn_hc");
            for r in 0..t {
                for s in 0..hc {
                    let w = inj[r * hc + s];
                    for i in 0..h {
                        x[r * width + s * h + i] += out[r * h + i] * w;
                    }
                }
            }
            // ── MoE через гипер-связь ──
            let (mixed, inj) = gated_residual_w(&layer.mlp_hc, &x, t, h, hc, self.lowrank, self.eps);
            let cls = moe_forward(&layer.moe, &mixed, t, h);
            let inj = inj.expect("инъекция у mlp_hc");
            for r in 0..t {
                for s in 0..hc {
                    let w = inj[r * hc + s];
                    for i in 0..h {
                        x[r * width + s * h + i] += cls[r * h + i] * w;
                    }
                }
            }
        }
        // финальный микшер (без инъекции)
        let (hidden, _) = gated_residual_w(&self.final_hc, &x, t, h, hc, self.lowrank, self.eps);
        hidden
    }

    /// Логиты: hidden · lm_headᵀ ([t, vocab]).
    pub fn logits(&self, hidden: &[f32], t: usize) -> Vec<f32> {
        let h = self.hidden;
        let mut out = vec![0.0f32; t * self.vocab];
        for r in 0..t {
            let row = &hidden[r * h..(r + 1) * h];
            for v in 0..self.vocab {
                let w = &self.lm_head[v * h..(v + 1) * h];
                let mut acc = 0.0f32;
                for i in 0..h {
                    acc += row[i] * w[i];
                }
                out[r * self.vocab + v] = acc;
            }
        }
        out
    }
}
