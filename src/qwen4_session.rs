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

/// Результат жадной спек-верификации Qwen4 (контракт как SpecOutcome qwen3).
pub struct Qwen4SpecOutcome {
    /// Принятые токены; последний при отказе — пересэмпл (не в кэше).
    pub accepted: Vec<u32>,
    /// Число токенов, оставшихся в кэше/состояниях (якорь + принятые черновики).
    pub accepted_len: usize,
    pub n_draft_accepted: usize,
    pub n_draft_verified: usize,
    /// Тапы по всем строкам окна (after_extract берёт первые accepted_len).
    pub extract: Vec<Tensor>,
    /// Логиты позиции accepted_len-1 (продолжение после принятых).
    pub logits: Vec<f32>,
}

struct QsaSnap {
    nblocks: usize,
    pending_rows: usize,
    pending: Tensor,
}

struct GdnSnap {
    conv: Tensor,
    ssm: Tensor,
}

struct PleSnap {
    ring: Tensor,
}

/// Снимок состояний сессии до спек-окна (для отката на принятый префикс).
pub struct SpecSnap {
    base_pos: usize,
    base_tokens: usize,
    qsa_snaps: Vec<Option<QsaSnap>>,
    gdn_snaps: Vec<Option<GdnSnap>>,
    ple_snap: Option<PleSnap>,
}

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
                    conv: b.zeros_clean(vec![conv_dim, cfg.conv_k - 1])?,
                    ssm: b.zeros_clean(vec![cfg.lin_v_heads, cfg.lin_v_dim, cfg.lin_k_dim])?,
                    last_proj: None,
                    last_q: None,
                    last_k: None,
                    last_v: None,
                    last_g: None,
                    last_beta: None,
                }));
            }
        }
        let ple = if model.layers.iter().any(|l| l.ple.is_some()) {
            let width = cfg.hc_count * cfg.hidden;
            let pad = (cfg.conv_k - 1) * cfg.ngram_size;
            Some(DevPleState {
                ring: b.zeros_clean(vec![pad, width])?,
                last_normed: None,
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

    /// Сброс последовательности с СОХРАНЕНИЕМ аллокаций (KV-буфера, GDN/QSA/PLE
    /// состояния): новый запрос не пересоздаёт и не зануляет большие буферы
    /// (ensure роста KV = десятки МБ H2D на каждый запрос). `Ok(false)` —
    /// бэкенд не умеет zero_in_place, вызывающий создаёт сессию заново.
    pub fn reset(&mut self, b: &dyn Backend) -> Result<bool, BackendError> {
        for c in self.kv.iter_mut().flatten() {
            c.reset();
        }
        for qs in self.qsa.iter_mut().flatten() {
            qs.nblocks = 0;
            qs.pending_rows = 0;
            qs.last_idx_k = None;
        }
        for g in self.gdn.iter_mut().flatten() {
            g.last_proj = None;
            g.last_q = None;
            g.last_k = None;
            g.last_v = None;
            g.last_g = None;
            g.last_beta = None;
            if !b.zero_in_place(&g.conv)? || !b.zero_in_place(&g.ssm)? {
                return Ok(false);
            }
        }
        if let Some(p) = self.ple.as_mut() {
            p.last_normed = None;
            if !b.zero_in_place(&p.ring)? {
                return Ok(false);
            }
        }
        self.tokens.clear();
        self.pos = 0;
        Ok(true)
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

    /// Префилл с оконным захватом тапов: хранит только последние `max_rows`
    /// строк каждого тапа (DFlash2 sliding_window — иначе 128K промпт держит
    /// 5×[T,2048] = гигабайты буферов).
    pub fn forward_extract_windowed(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
        max_rows: usize,
    ) -> Result<(Vec<f32>, Vec<Tensor>), BackendError> {
        let chunk = std::env::var("QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(2048usize);
        self.forward_extract_windowed_chunked(model, b, ids, tap_layers, chunk, max_rows)
    }

    pub fn forward_extract_windowed_chunked(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
        chunk: usize,
        max_rows: usize,
    ) -> Result<(Vec<f32>, Vec<Tensor>), BackendError> {
        let (last_t, extract) = self.forward_extract_windowed_chunked_tensor(
            model, b, ids, tap_layers, chunk, max_rows,
        )?;
        Ok((b.to_cpu_f32(&last_t)?, extract))
    }

    /// То же, но логиты последней строки остаются на устройстве ([1,1,vocab]):
    /// сервисному/спек-пути не нужен D2H-круг ради повторной загрузки.
    pub fn forward_extract_windowed_chunked_tensor(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
        chunk: usize,
        max_rows: usize,
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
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
        let chunk = chunk.max(1);
        let h = model.cfg.hidden;
        let t_all = ids.len();
        let w = max_rows.max(1).min(t_all);
        let tail_start = t_all - w;
        let t_ext = std::time::Instant::now();
        let mut extract: Vec<Tensor> = Vec::with_capacity(tap_layers.len());
        for _ in tap_layers {
            extract.push(b.empty(vec![w, h])?);
        }
        if std::env::var("QWEN4_PROF2").is_ok() {
            eprintln!("extract alloc {:.2} ms", t_ext.elapsed().as_secs_f64() * 1e3);
        }
        let mut last: Option<Tensor> = None;
        let mut start = 0usize;
        while start < t_all {
            // Хвост короче половины чанка подклеиваем к текущему: иначе
            // последний огрызок платит полную фиксированную цену слоёв
            // (MoE-вызовы по экспертам, дельты весов) — на 4К-промпте это
            // ~140-230 мс за 67 токенов.
            let merged = if start + chunk < t_all && t_all - (start + chunk) <= chunk / 2 {
                t_all
            } else {
                (start + chunk).min(t_all)
            };
            let end = merged;
            let t = end - start;
            let (logits, taps, _) = self.forward_inner_core(
                model,
                b,
                &ids[start..end],
                end == t_all,
                tap_layers,
                false,
            )?;
            if end > tail_start {
                let ov_start = start.max(tail_start);
                let src_row0 = ov_start - start;
                let dst_row0 = ov_start - tail_start;
                let rows = end - ov_start;
                for (li, tap) in taps.iter().enumerate() {
                    extract[li] = b.copy_rows_into_off(
                        tap,
                        src_row0,
                        rows,
                        h,
                        extract[li].clone(),
                        dst_row0,
                        0,
                        h,
                    )?;
                }
            }
            if end == t_all {
                last = logits;
            }
            start = end;
        }
        let last = last.ok_or_else(|| {
            BackendError::Shape("forward_extract_windowed: нет логитов последнего чанка".into())
        })?;
        Ok((last, extract))
    }

    /// Префилл с тапами и логитами последней строки на устройстве:
    /// оконный захват (DFlash2 sliding_window) с дефолтным чанком.
    pub fn forward_extract_last_tensor(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
        max_rows: usize,
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        let chunk = std::env::var("QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(2048usize);
        self.forward_extract_windowed_chunked_tensor(
            model, b, ids, tap_layers, chunk, max_rows,
        )
    }

    /// Префилл с полными тапами и логитами последней строки на устройстве.
    pub fn forward_extract_chunked_tensor(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        let chunk = std::env::var("QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(2048usize);
        self.forward_chunked_core(model, b, ids, chunk, tap_layers)
    }

    fn forward_chunked(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        chunk: usize,
        tap_layers: &[usize],
    ) -> Result<(Vec<f32>, Vec<Tensor>), BackendError> {
        let (last, extract) = self.forward_chunked_tensor(model, b, ids, chunk, tap_layers)?;
        Ok((b.to_cpu_f32(&last)?, extract))
    }

    /// Префилл чанками, логиты последней строки остаются на устройстве.
    pub fn forward_chunked_tensor(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        chunk: usize,
        tap_layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        self.forward_chunked_core(model, b, ids, chunk, tap_layers)
    }

    /// Логиты последней позиции после префилла/декода `ids` тензором
    /// [1,1,vocab] на устройстве (без D2H/H2D-круга).
    pub fn forward_last_tensor(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        let chunk = std::env::var("QWEN4_PREFILL_CHUNK")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .filter(|&c| c > 0)
            .unwrap_or(2048usize);
        let (last, _) = self.forward_chunked_core(model, b, ids, chunk, &[])?;
        Ok(last)
    }

    fn forward_chunked_core(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        chunk: usize,
        tap_layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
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
            extract.push(b.empty(vec![t_all, h])?);
        }
        let mut last: Option<Tensor> = None;
        let mut start = 0usize;
        while start < t_all {
            // Хвост короче половины чанка подклеиваем к текущему: иначе
            // последний огрызок платит полную фиксированную цену слоёв
            // (MoE-вызовы по экспертам, дельты весов) — на 4К-промпте это
            // ~140-230 мс за 67 токенов.
            let merged = if start + chunk < t_all && t_all - (start + chunk) <= chunk / 2 {
                t_all
            } else {
                (start + chunk).min(t_all)
            };
            let end = merged;
            let t = end - start;
            let (logits, taps, _) = self.forward_inner_core(
                model,
                b,
                &ids[start..end],
                end == t_all,
                tap_layers,
                false,
            )?;
            for (li, tap) in taps.iter().enumerate() {
                b.copy_range(tap, 0, &extract[li], start * h, t * h)?;
            }
            if end == t_all {
                last = logits;
            }
            start = end;
        }
        let last = last.ok_or_else(|| {
            BackendError::Shape("forward_chunked: нет логитов последнего чанка".into())
        })?;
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
        let (logits, taps, _) = self.forward_inner_raw(model, b, ids, want_logits, tap_layers, false)?;
        Ok((logits, taps))
    }

    fn forward_inner_raw(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        want_logits: bool,
        tap_layers: &[usize],
        all_logits: bool,
    ) -> Result<(Vec<f32>, Vec<Tensor>, Option<Tensor>), BackendError> {
        let (lt, taps, la) =
            self.forward_inner_core(model, b, ids, want_logits, tap_layers, all_logits)?;
        let logits = match lt {
            Some(t) => b.to_cpu_f32(&t)?,
            None => Vec::new(),
        };
        Ok((logits, taps, la))
    }

    fn forward_inner_core(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        want_logits: bool,
        tap_layers: &[usize],
        all_logits: bool,
    ) -> Result<(Option<Tensor>, Vec<Tensor>, Option<Tensor>), BackendError> {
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
        let dbg_emb = std::env::var("QWEN4_PROF2").is_ok();
        if dbg_emb {
            let tp = std::time::Instant::now();
            b.synchronize()?;
            eprintln!("pre-forward sync {:.2} ms", tp.elapsed().as_secs_f64() * 1e3);
        }
        let mut te = std::time::Instant::now();
        let mut em_t: [f64; 4] = [0.0; 4];
        let nids: Vec<u32> = model.ngram.ids_append(&self.tokens, ids);
        let ngram_ms = te.elapsed().as_secs_f64() * 1e3;
        te = std::time::Instant::now();

        // эмбеддинг токенов → потоки [t, hc·h]
        // Prefill-остаток в bf16 (как у bf16-активаций): вдвое меньше трафика
        // HC/inject; реальная модель (hidden>=512) и t>=32. QWEN4_RESIDUAL_BF16=0
        // выключает (A/B и тесты малых фикстур).
        let want_bf16_x = model.cfg.hidden >= 512
            && t >= 32
            && std::env::var("QWEN4_RESIDUAL_BF16")
                .map(|v| v != "0" && v != "off")
                .unwrap_or(true);
        let mut x_bf16 = false;
        let tx0 = std::time::Instant::now();
        let x = if want_bf16_x {
            match b.empty_bf16_rows(vec![t, width]) {
                Ok(xx) if b.embed_hc_bf16(ids, &model.embed, &xx, hc)? => {
                    x_bf16 = true;
                    xx
                }
                _ => {
                    let mut xx = b.empty(vec![t, width])?;
                    if !b.embed_hc(ids, &model.embed, &xx, hc)? {
                        let mut emb = b.empty(vec![t, h])?;
                        b.embedding(ids, &model.embed, &mut emb)?;
                        let row = b.to_cpu_f32(&emb)?;
                        if dbg_emb { em_t[0] = te.elapsed().as_secs_f64() * 1e3; te = std::time::Instant::now(); }
                        let mut buf = vec![0.0f32; t * width];
                        for r in 0..t {
                            for s in 0..hc {
                                buf[r * width + s * h..r * width + (s + 1) * h]
                                    .copy_from_slice(&row[r * h..(r + 1) * h]);
                            }
                        }
                        xx = b.from_cpu_f32(&buf, vec![t, width])?;
                        if dbg_emb { em_t[1] = te.elapsed().as_secs_f64() * 1e3; te = std::time::Instant::now(); }
                    }
                    xx
                }
            }
        } else {
            let mut xx = b.empty(vec![t, width])?;
            if !b.embed_hc(ids, &model.embed, &xx, hc)? {
                let mut emb = b.empty(vec![t, h])?;
                b.embedding(ids, &model.embed, &mut emb)?;
                let row = b.to_cpu_f32(&emb)?;
                if dbg_emb { em_t[0] = te.elapsed().as_secs_f64() * 1e3; te = std::time::Instant::now(); }
                let mut buf = vec![0.0f32; t * width];
                for r in 0..t {
                    for s in 0..hc {
                        buf[r * width + s * h..r * width + (s + 1) * h]
                            .copy_from_slice(&row[r * h..(r + 1) * h]);
                    }
                }
                xx = b.from_cpu_f32(&buf, vec![t, width])?;
                if dbg_emb { em_t[1] = te.elapsed().as_secs_f64() * 1e3; te = std::time::Instant::now(); }
            }
            xx
        };
        let tx_ms = tx0.elapsed().as_secs_f64() * 1e3;
        te = std::time::Instant::now();

        // PLE-эмбеддинги новых позиций: [t·nheads, hd] → [t, ple_dim].
        // HostPread gather (десятки мс на 4K) идёт в фоновом потоке и
        // перекрывается эмбеддингом/ранними слоями; join — на первом слое
        // с PLE (в Qwen4 i=2).
        let hd = model.ngram.head_dim;
        let ple_dim = nheads * hd;
        let mut ple_emb_opt: Option<Tensor> = None;
        let has_ple_layer = model.layers.iter().any(|l| l.ple.is_some());
        let _ = (em_t, ngram_ms);

        if prof {
            let host_ms = mark.elapsed().as_secs_f64() * 1e3;
            let ts = std::time::Instant::now();
            b.synchronize()?;
            let sync_ms = ts.elapsed().as_secs_f64() * 1e3;
            if dbg_emb {
                eprintln!("stage0: host {host_ms:.2} sync {sync_ms:.2} ms");
            }
            p[0] += (host_ms + sync_ms) / 1e3;
            mark = std::time::Instant::now();
        }
        // заранее вырастить KV под pos0+t (без цепочки переливов в слоях)
        for c in self.kv.iter_mut().flatten() {
            c.ensure(b, pos0 + t)?;
        }

        // RoPE-таблица позиций чанка одна для всех full-attention слоёв:
        // считаем/грузим один раз на forward вместо ×10 слоёв.
        let rope_tables: Option<(Tensor, Tensor, usize)> = if model
            .layers
            .iter()
            .any(|l| l.attn.is_some())
        {
            let (cos, sin) = crate::qwen4_attn::rope_tables_at(
                pos0,
                t,
                cfg.head_dim,
                cfg.partial_rotary,
                cfg.rope_theta,
            );
            let rot = cos.len() / t;
            let half = rot / 2;
            let mut ch = vec![0.0f32; t * half];
            let mut sh = vec![0.0f32; t * half];
            for r in 0..t {
                ch[r * half..(r + 1) * half].copy_from_slice(&cos[r * rot..r * rot + half]);
                sh[r * half..(r + 1) * half].copy_from_slice(&sin[r * rot..r * rot + half]);
            }
            Some((
                b.from_cpu_f32(&ch, vec![t, half])?,
                b.from_cpu_f32(&sh, vec![t, half])?,
                rot,
            ))
        } else {
            None
        };
        let mut x = x;
        let mut tap_next = 0usize;
        let mut taps: Vec<Tensor> = Vec::with_capacity(tap_layers.len());
        // pre_normed — RMSNorm следующего HC-блока, посчитанный fused-inject'ом
        // (экономит отдельное ядро norm и чтение x 66 МБ/блок).
        let mut pre_normed: Option<Tensor> = None;
        std::thread::scope(|__scope| -> Result<(), BackendError> {
            let mut ple_gather = if has_ple_layer
                && matches!(model.ple_table, DevPleTable::HostPread { .. })
            {
                let nids_ref = &nids;
                Some(__scope.spawn(move || {
                    model.ple_table.gather_emb_fp8(&model.ngram, nids_ref)
                }))
            } else {
                None
            };
        let hc_inv = t >= 512
            && tap_layers.is_empty()
            && std::env::var("QWEN4_HC_INV_RMS")
                .is_ok_and(|v| v != "0" && v != "off");
        for (i, layer) in model.layers.iter().enumerate() {
            if let Some(ple) = layer.ple.as_ref() {
                if ple_emb_opt.is_none() {
                    let t0 = std::time::Instant::now();
                    let raw_opt = if let Some(h) = ple_gather.take() {
                        match h.join() {
                            Ok(v) => v?,
                            Err(_) => {
                                return Err(BackendError::native(
                                    "PLE gather thread panic",
                                ));
                            }
                        }
                    } else {
                        None
                    };
                    let gather_ms = t0.elapsed().as_secs_f64() * 1e3;
                    let t1 = std::time::Instant::now();
                    let ple_emb = match &model.ple_table {
                        DevPleTable::F32(tbl) => {
                            let mut e = b.empty(vec![t * nheads, hd])?;
                            b.embedding(&nids, tbl, &mut e)?;
                            e
                        }
                        DevPleTable::Fp8 { table, scale } => {
                            let mut e = b.empty(vec![t * nheads, hd])?;
                            b.embedding_f8(&nids, table, &mut e)?;
                            let mut e2 = b.empty(vec![t * nheads, hd])?;
                            b.scale(&e, &mut e2, *scale)?;
                            e2
                        }
                        DevPleTable::HostPread { scale, .. } => {
                            let pe_opt = match raw_opt {
                                Some(raw) => {
                                    b.fp8_bytes_to_f32(&raw, t * nheads, hd, *scale)?
                                }
                                None => None,
                            };
                            if let Some(pe) = pe_opt {
                                pe
                            } else {
                                let host = model
                                    .ple_table
                                    .gather_emb(&model.ngram, &nids)?
                                    .expect("host PLE gather");
                                b.from_cpu_f32(&host, vec![t * nheads, hd])?
                            }
                        }
                        DevPleTable::HostMmap { .. } => {
                            let host = model
                                .ple_table
                                .gather_emb(&model.ngram, &nids)?
                                .expect("host PLE gather");
                            b.from_cpu_f32(&host, vec![t * nheads, hd])?
                        }
                    };
                    let up_ms = t1.elapsed().as_secs_f64() * 1e3;
                    if dbg_emb {
                        eprintln!("ple: gather {:.2} up {:.2} ms", gather_ms, up_ms);
                    }
                    ple_emb_opt = Some(ple_emb.view(vec![t, ple_dim]));
                }
                let ple_emb = ple_emb_opt.as_ref().unwrap();
                let ple_add = model.ple_forward_state(
                    b,
                    ple,
                    &x,
                    ple_emb,
                    t,
                    h,
                    hc,
                    ple_dim,
                    eps,
                    self.ple.as_mut(),
                )?;
                if x_bf16 {
                    let nx = b.empty_bf16_rows(vec![t, width])?;
                    if !b.add_f32_to_bf16(&x, &ple_add, &nx)? {
                        return Err(BackendError::UnsupportedFormat(
                            "add_f32_to_bf16: бэкенд не умеет".into(),
                        ));
                    }
                    x = nx;
                } else {
                    let mut nx = b.empty(vec![t, width])?;
                    b.add(&x, &ple_add, &mut nx)?;
                    x = nx;
                }
                pre_normed = None;
                stage!(1);
            }
            let want_tap = tap_next < tap_layers.len() && tap_layers[tap_next] == i;
            let attn_normed_from_inject = pre_normed.is_some();
            let (mixed, hc_normed) = model.hc_forward_fused(
                b,
                &layer.attn_hc,
                &x,
                t,
                h,
                hc,
                eps,
                pre_normed.as_ref(),
                t >= 32 && !want_tap,
            )?;
            pre_normed = None;
            if want_tap {
                taps.push(mixed.clone());
                tap_next += 1;
            }
            stage!(2);
            let block = if let Some(g) = layer.gdn.as_ref() {
                model.gdn_forward_state(b, g, &mixed, t, h, eps, self.gdn[i].as_mut())?
            } else if let Some(a) = layer.attn.as_ref() {
                model.attn_forward_state_rope(
                    b,
                    a,
                    &mixed,
                    t,
                    h,
                    eps,
                    self.kv[i].as_mut(),
                    self.qsa[i].as_mut(),
                    rope_tables.as_ref().map(|(c, s, r)| (c, s, *r)),
                )?
            } else {
                return Err(BackendError::Shape("слой без GDN и attention".into()));
            };
            if layer.gdn.is_some() {
                stage!(3);
            } else {
                stage!(4);
            }
            if let (Some(iw), Some(normed)) =
                (layer.attn_hc.inject.as_ref(), hc_normed.as_ref())
            {
                let (nx, pn) = model.inject_forward_fused(
                    b,
                    &x,
                    &block,
                    normed,
                    iw,
                    t,
                    h,
                    hc,
                    Some(&layer.attn_hc.norm),
                    attn_normed_from_inject,
                    Some(&layer.mlp_hc.norm),
                    eps,
                    hc_inv,
                )?;
                x = nx;
                pre_normed = pn;
            }
            stage!(5);
            let mlp_normed_from_inject = pre_normed.is_some();
            let (mixed, hc_normed) = model.hc_forward_fused(
                b,
                &layer.mlp_hc,
                &x,
                t,
                h,
                hc,
                eps,
                pre_normed.as_ref(),
                // Малые t в MoE идут slots_batch-путём (ждёт f32 x).
                t >= 512,
            )?;
            pre_normed = None;
            stage!(6);
            let next_norm = if i + 1 < model.layers.len() {
                &model.layers[i + 1].attn_hc.norm
            } else {
                &model.final_hc.norm
            };
            let mut cls_opt: Option<Tensor> = None;
            let mut fused_pair: Option<(Tensor, Tensor)> = None;
            let want_fuse = t >= 512
                && std::env::var("QWEN4_MOE_COMBINE_FUSE")
                    .map(|v| v != "0" && v != "off")
                    .unwrap_or(true)
                && x.is_bf16_rows()
                && mlp_normed_from_inject
                && layer.mlp_hc.inject.is_some();
            if want_fuse {
                if let Some(iw) = layer.mlp_hc.inject.as_ref() {
                    let out_x = b.empty_bf16_rows(vec![t, width])?;
                    let out_inv_here = hc_inv && i + 1 < model.layers.len();
                    let out_norm = if out_inv_here {
                        b.empty(vec![t, hc])?
                    } else {
                        b.empty_bf16_rows(vec![t, width])?
                    };
                    let res = {
                        let fuse = crate::backend::MoeInjectFuse {
                            x: &x,
                            inject_w: iw,
                            cur_norm_w: &layer.mlp_hc.norm,
                            next_norm_w: next_norm,
                            out: &out_x,
                            norm_out: &out_norm,
                            eps,
                            next_eps: eps,
                        };
                        model.moe_forward_opt(
                            b, &layer.moe, &mixed, t, h, Some(&fuse),
                        )?
                    };
                    match res {
                        None => fused_pair = Some((out_x, out_norm)),
                        Some(cls) => cls_opt = Some(cls),
                    }
                }
            }
            if cls_opt.is_none() && fused_pair.is_none() {
                cls_opt = Some(model.moe_forward(b, &layer.moe, &mixed, t, h)?);
            }
            stage!(7);
            if let Some((nx, nn)) = fused_pair {
                x = nx;
                pre_normed = Some(nn);
            } else if let (Some(iw), Some(normed), Some(cls)) =
                (layer.mlp_hc.inject.as_ref(), hc_normed.as_ref(), cls_opt.as_ref())
            {
                let (nx, pn) = model.inject_forward_fused(
                    b,
                    &x,
                    cls,
                    normed,
                    iw,
                    t,
                    h,
                    hc,
                    Some(&layer.mlp_hc.norm),
                    mlp_normed_from_inject,
                    Some(next_norm),
                    eps,
                    hc_inv && i + 1 < model.layers.len(),
                )?;
                x = nx;
                pre_normed = pn;
            }
            stage!(8);
        }
            Ok(())
        })?;
        let mut logits: Option<Tensor> = None;
        let mut logits_all_opt: Option<Tensor> = None;
        if want_logits {
            let (hidden, _) = model.hc_forward_fused(
                b,
                &model.final_hc,
                &x,
                t,
                h,
                hc,
                eps,
                pre_normed.as_ref(),
                false,
            )?;
            stage!(9);
            if all_logits {
                let mut la = b.empty(vec![t, cfg.vocab])?;
                b.gemm_nt(&hidden, &model.lm_head, &mut la)?;
                logits_all_opt = Some(la);
            } else {
                // Логиты последней строки остаёмся на устройстве: прежний
                // путь гонял 1 МБ D2H -> Vec -> H2D обратно (и ещё раз D2H
                // в сэмплере), это ~несколько мс на каждый декод-токен.
                let last = b.row_view(&hidden, t, h, t - 1)?;
                let last2 = last.view(vec![1, h]);
                let mut lg = b.empty(vec![1, 1, cfg.vocab])?;
                b.gemm_nt(&last2, &model.lm_head, &mut lg)?;
                logits = Some(lg);
            }
            stage!(10);
        }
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
        Ok((logits, taps, logits_all_opt))
    }

    /// Снимок состояний для отката спек-верификации (KV откатывается
    /// truncate'ом; QSA pending, GDN conv+ssm ~60 МБ, PLE ring).
    pub fn spec_snapshot(
        &self,
        model: &DevModel,
        b: &dyn Backend,
    ) -> Result<SpecSnap, BackendError> {
        let cfg = &model.cfg;
        let mut qsa_snaps: Vec<Option<QsaSnap>> = Vec::with_capacity(cfg.n_layers);
        let mut gdn_snaps: Vec<Option<GdnSnap>> = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            if let Some(q) = self.qsa[i].as_ref() {
                let n = cfg.idx_ratio * cfg.idx_head_dim;
                let p = b.empty(vec![cfg.idx_ratio, cfg.idx_head_dim])?;
                b.copy_range(&q.pending, 0, &p, 0, n)?;
                qsa_snaps.push(Some(QsaSnap {
                    nblocks: q.nblocks,
                    pending_rows: q.pending_rows,
                    pending: p,
                }));
            } else {
                qsa_snaps.push(None);
            }
            if let Some(g) = self.gdn[i].as_ref() {
                // GDN-состояния в forward не мутируются (conv/ssm пишутся
                // в новые буферы) — снимок это дешёвые клоны Tensor-хендлов,
                // без копирования ~60 МБ ssm на каждом окне спека.
                gdn_snaps.push(Some(GdnSnap {
                    conv: g.conv.clone(),
                    ssm: g.ssm.clone(),
                }));
            } else {
                gdn_snaps.push(None);
            }
        }
        let ple_snap = if let Some(p) = self.ple.as_ref() {
            let ring = b.empty(p.ring.shape().to_vec())?;
            b.copy_range(&p.ring, 0, &ring, 0, p.ring.numel())?;
            Some(PleSnap { ring })
        } else {
            None
        };
        Ok(SpecSnap {
            base_pos: self.pos,
            base_tokens: self.tokens.len(),
            qsa_snaps,
            gdn_snaps,
            ple_snap,
        })
    }

    /// Откат состояний к `base_pos + accepted_len` (снимок делается до
    /// forward'а верификации). KV-строки принятого префикса уже в кэше;
    /// QSA/GDN/PLE переигрываются на принятом префиксе из last_* захватов.
    pub fn spec_rollback(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        snap: &mut SpecSnap,
        accepted_len: usize,
    ) -> Result<(), BackendError> {
        let cfg = &model.cfg;
        let base_pos = snap.base_pos;
        for c in self.kv.iter_mut().flatten() {
            c.truncate(base_pos + accepted_len);
        }
        for i in 0..cfg.n_layers {
            if let (Some(qs), Some(qsa_snap)) =
                (self.qsa[i].as_mut(), snap.qsa_snaps[i].take())
            {
                qs.nblocks = qsa_snap.nblocks;
                qs.pending_rows = qsa_snap.pending_rows;
                let n = cfg.idx_ratio * cfg.idx_head_dim;
                b.copy_range(&qsa_snap.pending, 0, &qs.pending, 0, n)?;
                if accepted_len > 0 {
                    let w = model.layers[i]
                        .attn
                        .as_ref()
                        .ok_or_else(|| BackendError::Shape("qsa без attn".into()))?;
                    let ik = qs.last_idx_k.as_ref().ok_or_else(|| {
                        BackendError::Shape("qsa: нет last_idx_k для отката".into())
                    })?;
                    let dim = cfg.idx_head_dim;
                    let ik_pref = ik.view_restricted(vec![accepted_len, dim]);
                    qs.update_pooled(
                        b,
                        cfg,
                        &ik_pref,
                        base_pos,
                        accepted_len,
                        &w.idx_k_ln,
                        dim,
                        w.hd,
                        w.partial,
                        w.theta,
                    )?;
                }
            }
            if let (Some(st), Some(mut gdn_snap)) =
                (self.gdn[i].as_mut(), snap.gdn_snaps[i].take())
            {
                if accepted_len == 0 {
                    st.conv = gdn_snap.conv;
                    st.ssm = gdn_snap.ssm;
                } else if st.last_q.is_none()
                    && st.last_proj.is_some()
                    && st.last_g.is_some()
                    && st.last_beta.is_some()
                {
                    // Fused-хвост: переигрываем tail по префиксу proj от
                    // базовых состояний снимка (ssm мутируется на месте).
                    let g = model.layers[i]
                        .gdn
                        .as_ref()
                        .ok_or_else(|| BackendError::Shape("gdn без весов".into()))?;
                    let conv_dim = g.k_heads * g.k_dim * 2 + g.v_heads * g.v_dim;
                    let nk = g.k_heads * g.k_dim;
                    let proj = st.last_proj.as_ref().unwrap();
                    let proj_pref = proj.view_restricted(vec![accepted_len, conv_dim]);
                    let hv = g.v_heads;
                    let gv = st
                        .last_g
                        .as_ref()
                        .unwrap()
                        .view_restricted(vec![accepted_len, hv]);
                    let bv = st
                        .last_beta
                        .as_ref()
                        .unwrap()
                        .view_restricted(vec![accepted_len, hv]);
                    let new_ssm = b.empty(vec![hv, g.v_dim, g.k_dim])?;
                    let (_, new_conv) = b
                        .gdn_qwen4_tail(
                            &proj_pref,
                            &g.conv,
                            &gdn_snap.conv,
                            &gdn_snap.ssm,
                            &new_ssm,
                            &gv,
                            &bv,
                            accepted_len,
                            conv_dim,
                            g.conv_k,
                            g.k_dim,
                            nk,
                            hv,
                            1e-6,
                        )?
                        .ok_or_else(|| {
                            BackendError::Shape(
                                "gdn rollback: fused tail недоступен".into(),
                            )
                        })?;
                    st.conv = new_conv;
                    st.ssm = new_ssm;
                } else {
                    let g = model.layers[i]
                        .gdn
                        .as_ref()
                        .ok_or_else(|| BackendError::Shape("gdn без весов".into()))?;
                    let conv_dim = g.k_heads * g.k_dim * 2 + g.v_heads * g.v_dim;
                    let proj = st.last_proj.as_ref().ok_or_else(|| {
                        BackendError::Shape("gdn: нет last_proj для отката".into())
                    })?;
                    let proj_pref = proj.view_restricted(vec![accepted_len, conv_dim]);
                    let (_, new_conv) = b.gdn_conv(&proj_pref, &g.conv, &gdn_snap.conv)?;
                    let (hk, kd, hv, vd) = (g.k_heads, g.k_dim, g.v_heads, g.v_dim);
                    let q = st
                        .last_q
                        .as_ref()
                        .map(|t| t.view_restricted(vec![accepted_len, hk, kd]));
                    let k = st
                        .last_k
                        .as_ref()
                        .map(|t| t.view_restricted(vec![accepted_len, hk, kd]));
                    let v = st
                        .last_v
                        .as_ref()
                        .map(|t| t.view_restricted(vec![accepted_len, hv, vd]));
                    let gv = st
                        .last_g
                        .as_ref()
                        .map(|t| t.view_restricted(vec![accepted_len, hv]));
                    let bv = st
                        .last_beta
                        .as_ref()
                        .map(|t| t.view_restricted(vec![accepted_len, hv]));
                    let (q, k, v, gv, bv) = match (q, k, v, gv, bv) {
                        (Some(q), Some(k), Some(v), Some(gv), Some(bv)) => {
                            (q, k, v, gv, bv)
                        }
                        _ => {
                            return Err(BackendError::Shape(
                                "gdn: нет last_* для отката".into(),
                            ));
                        }
                    };
                    let (_, new_ssm) =
                        b.gdn_delta_rule_rpt(&q, &k, &v, &gv, &bv, &gdn_snap.ssm)?;
                    st.conv = new_conv;
                    st.ssm = new_ssm;
                }
            }
        }
        if let Some(snap_ple) = snap.ple_snap.take() {
            if let Some(p) = self.ple.as_mut() {
                let width = cfg.hc_count * cfg.hidden;
                let pad = (cfg.conv_k - 1) * cfg.ngram_size;
                p.ring = snap_ple.ring;
                if accepted_len > 0 {
                    let normed = p
                        .last_normed
                        .clone()
                        .ok_or_else(|| BackendError::Shape("ple: нет last_normed".into()))?;
                    let np = normed.view_restricted(vec![accepted_len, width]);
                    crate::qwen4_device::ple_advance_ring(
                        b,
                        &mut p.ring,
                        &np,
                        accepted_len,
                        width,
                        pad,
                    )?;
                }
            }
        }
        self.tokens.truncate(snap.base_tokens + accepted_len);
        self.pos = base_pos + accepted_len;
        Ok(())
    }

    /// Forward верификационного окна с полными логитами [t, vocab] и тапами.
    pub fn forward_verify_logits(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        ids: &[u32],
        tap_layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        let (_, extract, la) =
            self.forward_inner_raw(model, b, ids, true, tap_layers, true)?;
        let logits_all = la.ok_or_else(|| {
            BackendError::Shape("forward_verify_logits: нет полных логитов".into())
        })?;
        Ok((logits_all, extract))
    }

    /// Greedy-верификация черновиков DFlash2/MTP одним forward'ом [id]+draft
    /// с откатом всех состояний (KV/QSA/GDN/PLE) к принятому префиксу.
    /// Возвращает принятые токены (последний при отказе — пересэмпл, в кэше
    /// его нет), extract-тапы по всем строкам окна (after_extract драфтера
    /// сам возьмёт первые accepted_len) и логиты последней принятой строки.
    pub fn verify_spec_greedy(
        &mut self,
        model: &DevModel,
        b: &dyn Backend,
        id: u32,
        draft: &[u32],
        tap_layers: &[usize],
    ) -> Result<Qwen4SpecOutcome, BackendError> {
        if draft.is_empty() {
            let ids = [id];
            let (logits, extract) =
                self.forward_inner(model, b, &ids, true, tap_layers)?;
            return Ok(Qwen4SpecOutcome {
                accepted: vec![id],
                accepted_len: 1,
                n_draft_accepted: 0,
                n_draft_verified: 0,
                extract,
                logits,
            });
        }
        let cfg = &model.cfg;
        let mut snap = self.spec_snapshot(model, b)?;
        let mut ids = Vec::with_capacity(1 + draft.len());
        ids.push(id);
        ids.extend_from_slice(draft);
        let (logits_all, extract) =
            self.forward_verify_logits(model, b, &ids, tap_layers)?;
        let (am, _) = b.argmax_rows(&logits_all, None)?;
        if am.len() < draft.len() {
            return Err(BackendError::Shape(format!(
                "verify_spec_greedy: argmax {} < draft {}",
                am.len(),
                draft.len()
            )));
        }
        let mut accepted = vec![id];
        let mut n_verified = 0usize;
        for (i, &d) in draft.iter().enumerate() {
            if am[i] == d {
                accepted.push(d);
                n_verified += 1;
            } else {
                accepted.push(am[i]);
                break;
            }
        }
        let accepted_len = 1 + n_verified;
        let total = ids.len();
        if accepted_len < total {
            self.spec_rollback(model, b, &mut snap, accepted_len)?;
        }
        let row_idx = accepted_len - 1;
        let row = b.row_view(&logits_all, total, cfg.vocab, row_idx)?;
        let logits = b.to_cpu_f32(&row)?;
        Ok(Qwen4SpecOutcome {
            accepted,
            accepted_len,
            n_draft_accepted: n_verified,
            n_draft_verified: n_verified,
            extract,
            logits,
        })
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
