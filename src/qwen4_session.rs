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
use crate::qwen4_qsa::DevQsaState;

pub struct DevSession {
    pub kv: Vec<Option<KvCache>>,
    pub qsa: Vec<Option<DevQsaState>>,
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
        let mut qsa = Vec::with_capacity(cfg.n_layers);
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
                qsa.push(Some(DevQsaState::new(b, cfg.idx_head_dim, cfg.idx_ratio)?));
                gdn.push(None);
            } else {
                kv.push(None);
                qsa.push(None);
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
                ring: b.zeros(vec![pad, width])?,
            })
        } else {
            None
        };
        Ok(Self {
            kv,
            qsa,
            gdn,
            ple,
            tokens: Vec::new(),
            pos: 0,
        })
    }

    /// Добавить токены (префилл или один шаг декода) и вернуть логиты
    /// последней позиции.
    /// Префилл/декод с чанкованием длинного промпта (по умолчанию 2048
    /// токенов): состояния (KV/QSA/GDN/PLE) несутся между чанками, активации
    /// остаются ограниченными ~сотнями МБ (важно для 8K/128K/256K на 121 ГиБ
    /// unified рядом с vLLM). `QWEN4_PREFILL_CHUNK` переопределяет размер.
    pub fn forward(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
    ) -> Result<Vec<f32>, BackendError> {
        if ids.is_empty() {
            return Err(BackendError::Shape("forward: пустой ids".into()));
        }
        let chunk = std::env::var("QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(2048usize);
        let (logits, _) = self.forward_chunked(model, b, ids, chunk, &[])?;
        Ok(logits)
    }

    /// Debug/тесты: форсировать sparse-ветку внимания на всех full-слоях
    /// (паритет sparse vs dense при visible ≤ causal_limit).
    pub fn set_qsa_force_sparse(&mut self, v: bool) {
        for q in self.qsa.iter_mut().flatten() {
            q.force_sparse = v;
        }
    }

    pub fn set_qsa_force_dense(&mut self, v: bool) {
        for q in self.qsa.iter_mut().flatten() {
            q.force_dense = v;
        }
    }

    /// Префилл с захватом DFlash-тапов: `tap_layers` — индексы слоёв, у
    /// которых берётся `mixed` (вход attention после hyper-connection
    /// микшера и PLE), [T, hidden] на каждый тап (как `next_layer_mix`
    /// RadixArk: target_layer_ids + 1). Логиты — последней позиции.
    pub fn forward_extract(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<Tensor>), BackendError> {
        let chunk = std::env::var("QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(2048usize);
        self.forward_extract_chunked(model, b, ids, tap_layers, chunk)
    }

    /// То же с явным размером чанка (тесты: чанковый путь == цельный).
    pub fn forward_extract_chunked(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
        chunk: usize,
    ) -> Result<(Vec<f32>, Vec<Tensor>), BackendError> {
        self.forward_chunked(model, b, ids, chunk.max(1), tap_layers)
    }

    fn forward_chunked(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        chunk: usize,
        tap_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<Tensor>), BackendError> {
        if ids.is_empty() {
            return Err(BackendError::Shape("forward: пустой ids".into()));
        }
        if let Some(&bad) = tap_layers.iter().find(|&&l| l >= model.layers.len()) {
            return Err(BackendError::Shape(format!(
                "forward_extract: слой {bad} >= {}",
                model.layers.len()
            )));
        }
        if tap_layers.windows(2).any(|w| w[0] >= w[1]) {
            return Err(BackendError::Shape(
                "forward_extract: tap_layers должны строго возрастать".into(),
            ));
        }
        let h = model.cfg.hidden;
        let t_all = ids.len();
        let mut extract: Vec<Tensor> = Vec::with_capacity(tap_layers.len());
        for _ in tap_layers {
            extract.push(b.zeros(vec![t_all, h])?);
        }
        let mut last = Vec::new();
        let mut start = 0usize;
        while start < t_all {
            let end = (start + chunk).min(t_all);
            let t = end - start;
            let (logits, taps) = self.forward_inner(
                model,
                b,
                &ids[start..end],
                end == t_all,
                tap_layers,
            )?;
            for (li, tap) in taps.iter().enumerate() {
                b.copy_range(tap, 0, &extract[li], start * h, t * h)?;
            }
            if end == t_all {
                last = logits;
            }
            start = end;
        }
        Ok((last, extract))
    }

    fn forward_inner(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        want_logits: bool,
        tap_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<Tensor>), BackendError> {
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

        // ngram-id только новых позиций (хвост истории + ids; без пересчёта
        // всей последовательности — чанковый префилл).
        let nheads = model.ngram.ngram_heads;
        let nids: Vec<u32> = model.ngram.ids_append(&self.tokens, ids);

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
            DevPleTable::HostMmap { .. } => {
                let host = model
                    .ple_table
                    .gather_emb(&model.ngram, &nids)?
                    .expect("HostMmap gather");
                b.from_cpu_f32(&host, vec![t * nheads, hd])?
            }
        };
        let ple_emb = ple_emb.view(vec![t, ple_dim]);

        stage!(0);
        // заранее вырастить KV под pos0+t (без цепочки переливов в слоях)
        for c in self.kv.iter_mut().flatten() {
            c.ensure(b, pos0 + t)?;
        }

        let mut x = x;
        let mut tap_next = 0usize;
        let mut taps: Vec<Tensor> = Vec::with_capacity(tap_layers.len());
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
            if tap_next < tap_layers.len() && tap_layers[tap_next] == i {
                taps.push(mixed.clone());
                tap_next += 1;
            }
            stage!(2);
            let block = if let Some(g) = layer.gdn.as_ref() {
                model.gdn_forward_state(b, g, &mixed, t, h, eps, self.gdn[i].as_mut())?
            } else if let Some(a) = layer.attn.as_ref() {
                model.attn_forward_state(
                    b,
                    a,
                    &mixed,
                    t,
                    h,
                    eps,
                    self.kv[i].as_mut(),
                    self.qsa[i].as_mut(),
                )?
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
        let logits = if want_logits {
            let (hidden, _) = model.hc(b, &model.final_hc, &x, t, h, hc, eps)?;
            stage!(9);
            let logits = model.logits_last(b, &hidden, t)?;
            stage!(10);
            logits
        } else {
            Vec::new()
        };
        if prof {
            eprintln!(
                "[prof t={t} pos={pos0}] emb {:.1} ple {:.1} hc_a {:.1} gdn {:.1} attn {:.1} inj_a {:.1} hc_m {:.1} moe {:.1} inj_m {:.1} final_hc {:.1} logits {:.1} мс",
                p[0] * 1e3, p[1] * 1e3, p[2] * 1e3, p[3] * 1e3, p[4] * 1e3,
                p[5] * 1e3, p[6] * 1e3, p[7] * 1e3, p[8] * 1e3, p[9] * 1e3,
                p[10] * 1e3
            );
        }
        self.tokens.extend_from_slice(ids);
        self.pos += t;
        Ok((logits, taps))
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
