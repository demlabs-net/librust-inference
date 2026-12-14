//! Инкрементальная сессия Qwen4 (M2.6c): префилл промпта и декод по одному
//! токену с состоянием на устройстве:
//! * KV-кэш F16 для 10 full-attention слоёв (`nn::KvCache`, растёт по мере
//!   надобности; на 262K — 5 ГиБ/слот);
//! * GDN-состояния 30 линейных слоёв (conv-хвост [conv_dim, k−1] + S [hv,vd,kd]);
//! * кольцо PLE-conv (последние 9 normed-строк) на хосте;
//! * история токенов для ngram-id (при t=1 — `Qwen4Ngram::ids_last`).
//!
//! Пока QSA-маска реализована только как каузальная (корректно при
//! visible ≤ (budget/ratio+1)·ratio−1 = 2051 для штатного конфига); длинные
//! контексты — после ядра QSA (M2.cuda).

use crate::backend::{Backend, Tensor};
use crate::dtype::KvFormat;
use crate::error::BackendError;
use crate::nn::KvCache;
use crate::qwen4_device::{DevGdnState, DevModel, DevPleState, DevPleTable};

pub struct DevSession {
    pub kv: Vec<Option<KvCache>>,
    pub gdn: Vec<Option<DevGdnState>>,
    pub ple: Option<DevPleState>,
    pub tokens: Vec<u32>,
    pub pos: usize,
}

impl DevSession {
    /// Создать состояние под модель. KV — F16 (по умолчанию).
    pub fn new(model: &DevModel, b: &dyn Backend) -> Result<Self, BackendError> {
        Self::new_with_kv(model, b, KvFormat::F16, KvFormat::F16)
    }

    pub fn new_with_kv(
        model: &DevModel,
        b: &dyn Backend,
        k_fmt: KvFormat,
        v_fmt: KvFormat,
    ) -> Result<Self, BackendError> {
        let cfg = &model.cfg;
        let mut kv = Vec::with_capacity(cfg.n_layers);
        let mut gdn = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            if cfg.is_full_attention(i) {
                kv.push(Some(KvCache::new(
                    b,
                    cfg.n_kv,
                    cfg.head_dim,
                    k_fmt,
                    v_fmt,
                    cfg.rope_theta as f32,
                    None,
                )?));
                gdn.push(None);
            } else {
                kv.push(None);
                let conv_dim =
                    cfg.lin_k_heads * cfg.lin_k_dim * 2 + cfg.lin_v_heads * cfg.lin_v_dim;
                gdn.push(Some(DevGdnState {
                    conv: b.zeros(vec![conv_dim, cfg.conv_k - 1])?,
                    ssm: b.zeros(vec![cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim])?,
                }));
            }
        }
        let ple = if model.layers.iter().any(|l| l.ple.is_some()) {
            let width = cfg.hc_count * cfg.hidden;
            let pad = (cfg.conv_k - 1) * cfg.ngram_size;
            Some(DevPleState {
                ring: vec![0.0f32; pad * width],
            })
        } else {
            None
        };
        Ok(Self {
            kv,
            gdn,
            ple,
            tokens: Vec::new(),
            pos: 0,
        })
    }

    /// Добавить токены (префилл или один шаг декода) и вернуть логиты
    /// последней позиции.
    pub fn forward(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
    ) -> Result<Vec<f32>, BackendError> {
        let t = ids.len();
        if t == 0 {
            return Err(BackendError::Shape("Qwen4Session::forward: пустой ввод".into()));
        }
        let cfg = &model.cfg;
        let h = cfg.hidden;
        let hc = cfg.hc_count;
        let width = hc * h;
        let eps = cfg.eps;
        let pos0 = self.pos;
        // QWEN4_PROF=1 — постадийный профиль одного вызова (синк на границах
        // стадий: цифры честные по GPU, но меняют асинхронность).
        let prof = std::env::var("QWEN4_PROF").is_ok();
        let mut p = [0.0f64; 11];
        let mut mark = std::time::Instant::now();
        macro_rules! stage {
            ($i:expr) => {
                if prof {
                    b.synchronize()?;
                    p[$i] += mark.elapsed().as_secs_f64();
                    mark = std::time::Instant::now();
                }
            };
        }

        // ngram-id новых позиций (история — всё, что уже обработано)
        let mut tokens_all = Vec::with_capacity(self.tokens.len() + t);
        tokens_all.extend_from_slice(&self.tokens);
        tokens_all.extend_from_slice(ids);
        let nheads = model.ngram.ngram_heads;
        let nids: Vec<u32> = if t == 1 {
            model.ngram.ids_last(&tokens_all)
        } else {
            let all = model.ngram.ids(&tokens_all);
            all[pos0 * nheads..pos0 * nheads + t * nheads].to_vec()
        };

        // эмбеддинг токенов → потоки [t, hc·h]
        let emb = {
            let mut e = b.zeros(vec![t, h])?;
            b.embedding(ids, &model.embed, &mut e)?;
            e
        };
        let x = {
            let row = b.to_cpu_f32(&emb)?;
            let mut buf = vec![0.0f32; t * width];
            for r in 0..t {
                for s in 0..hc {
                    buf[r * width + s * h..r * width + (s + 1) * h]
                        .copy_from_slice(&row[r * h..(r + 1) * h]);
                }
            }
            b.from_cpu_f32(&buf, vec![t, width])?
        };

        // PLE-эмбеддинги новых позиций: [t·nheads, hd] → [t, ple_dim]
        let hd = model.ngram.head_dim;
        let ple_dim = nheads * hd;
        let ple_emb = match &model.ple_table {
            DevPleTable::F32(tbl) => {
                let mut e = b.zeros(vec![t * nheads, hd])?;
                b.embedding(&nids, tbl, &mut e)?;
                e
            }
            DevPleTable::Fp8 { table, scale } => {
                let mut e = b.zeros(vec![t * nheads, hd])?;
                b.embedding_f8(&nids, table, &mut e)?;
                let mut e2 = b.zeros(vec![t * nheads, hd])?;
                b.scale(&e, &mut e2, *scale)?;
                e2
            }
        };
        let ple_emb = ple_emb.view(vec![t, ple_dim]);

        stage!(0);
        // заранее вырастить KV под pos0+t (без цепочки переливов в слоях)
        for c in self.kv.iter_mut().flatten() {
            c.ensure(b, pos0 + t)?;
        }

        let mut x = x;
        for (i, layer) in model.layers.iter().enumerate() {
            if let Some(ple) = layer.ple.as_ref() {
                let ple_add = model.ple_forward_state(
                    b,
                    ple,
                    &x,
                    &ple_emb,
                    t,
                    h,
                    hc,
                    ple_dim,
                    eps,
                    self.ple.as_mut(),
                )?;
                let mut nx = b.zeros(vec![t, width])?;
                b.add(&x, &ple_add, &mut nx)?;
                x = nx;
                stage!(1);
            }
            let (mixed, inj) = model.hc(b, &layer.attn_hc, &x, t, h, hc, eps)?;
            stage!(2);
            let block = if let Some(g) = layer.gdn.as_ref() {
                model.gdn_forward_state(b, g, &mixed, t, h, eps, self.gdn[i].as_mut())?
            } else if let Some(a) = layer.attn.as_ref() {
                model.attn_forward_state(b, a, &mixed, t, h, eps, self.kv[i].as_mut())?
            } else {
                return Err(BackendError::Shape("слой без GDN и attention".into()));
            };
            if layer.gdn.is_some() {
                stage!(3);
            } else {
                stage!(4);
            }
            x = model.inject(b, &x, &block, &inj, t, h, hc)?;
            stage!(5);
            let (mixed, inj) = model.hc(b, &layer.mlp_hc, &x, t, h, hc, eps)?;
            stage!(6);
            let cls = model.moe_forward(b, &layer.moe, &mixed, t, h)?;
            stage!(7);
            x = model.inject(b, &x, &cls, &inj, t, h, hc)?;
            stage!(8);
        }
        let (hidden, _) = model.hc(b, &model.final_hc, &x, t, h, hc, eps)?;
        stage!(9);
        let logits = model.logits_last(b, &hidden, t)?;
        stage!(10);
        if prof {
            eprintln!(
                "[prof t={t} pos={pos0}] emb {:.1} ple {:.1} hc_a {:.1} gdn {:.1} attn {:.1} inj_a {:.1} hc_m {:.1} moe {:.1} inj_m {:.1} final_hc {:.1} logits {:.1} мс",
                p[0] * 1e3, p[1] * 1e3, p[2] * 1e3, p[3] * 1e3, p[4] * 1e3,
                p[5] * 1e3, p[6] * 1e3, p[7] * 1e3, p[8] * 1e3, p[9] * 1e3,
                p[10] * 1e3
            );
        }
        self.tokens = tokens_all;
        self.pos += t;
        Ok(logits)
    }

    /// Жадная генерация `n` токенов после `ids` (eos — стоп).
    pub fn greedy(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        n: usize,
        eos: u32,
    ) -> Result<Vec<u32>, BackendError> {
        let mut logits = self.forward(model, b, ids)?;
        let mut out = Vec::with_capacity(n);
        for _ in 0..n {
            let mut best = 0usize;
            for (i, &v) in logits.iter().enumerate() {
                if v > logits[best] {
                    best = i;
                }
            }
            out.push(best as u32);
            if best as u32 == eos || out.len() == n {
                break;
            }
            logits = self.forward(model, b, &[best as u32])?;
        }
        Ok(out)
    }
}
