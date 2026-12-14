//! Qwen4-35B-A3B как `CausalLm` (M4.1): NINFER-загрузка + DevSession,
//! совместимый с общим драйвером генерации/спека (`inference::generate`).

use std::path::Path;

use crate::backend::{Backend, Tensor};
use crate::error::BackendError;
use crate::inference::generate::CausalLm;
use crate::ninfer::Ninfer;
use crate::qwen4::Qwen4Config;
use crate::qwen4_device::DevModel;
use crate::qwen4_device_real::load_real;
use crate::qwen4_session::DevSession;

/// Qwen4 для общего генератора: владеет весами, конфигом и состоянием сессии.
pub struct Qwen4Llm {
    pub model: DevModel,
    pub cfg: Qwen4Config,
    pub session: DevSession,
    /// Сколько последних строк тапов держать при prefill_extract_last
    /// (окно DFlash2 sliding_window; 2048).
    pub extract_window: usize,
}

impl Qwen4Llm {
    pub fn new(model: DevModel, backend: &dyn Backend) -> Result<Self, BackendError> {
        let cfg = model.cfg.clone();
        let session = DevSession::new(&model, backend)?;
        Ok(Self {
            model,
            cfg,
            session,
            extract_window: 2048,
        })
    }

    pub fn load_ninfer(path: &Path, backend: &dyn Backend) -> Result<Self, BackendError> {
        let n = Ninfer::open(path)
            .map_err(|e| BackendError::Shape(format!("NINFER {}: {e}", path.display())))?;
        let cfg = Qwen4Config::from_ninfer(&n)
            .map_err(|e| BackendError::Shape(format!("Qwen4 конфиг: {e}")))?;
        let model = load_real(&n, cfg, backend).map_err(|e| {
            BackendError::Shape(format!("Qwen4 загрузка весов: {e}"))
        })?;
        Self::new(model, backend)
    }

    /// Tap-слои Qwen4 для DFlash (next_layer_mix): target_layer_ids — это
    /// слои-ПРЕДШЕСТВЕННИКИ, тап = mixed-вход слоя target_id+1 (0-based).
    fn tap_layers(layers: &[usize]) -> Vec<usize> {
        layers.iter().map(|&l| l + 1).collect()
    }

    fn logits_1_1(&self, backend: &dyn Backend, v: &[f32]) -> Result<Tensor, BackendError> {
        backend.from_cpu_f32(v, vec![1, 1, self.cfg.vocab])
    }

    /// Создать DFlash-драфтер под эти веса (общие embed и lm_head).
    pub fn make_dflash_drafter(
        &self,
        backend: &dyn Backend,
        safetensors_path: &Path,
    ) -> Result<crate::dflash::DFlashDrafter, BackendError> {
        let dm = crate::dflash::DFlashModel::load_safetensors(
            backend,
            safetensors_path,
            self.cfg.vocab,
        )?;
        Ok(crate::dflash::DFlashDrafter::new(
            dm,
            self.model.embed.clone(),
            self.model.lm_head.clone(),
        ))
    }
}

impl CausalLm for Qwen4Llm {
    fn vocab_size(&self) -> usize {
        self.cfg.vocab
    }
    fn n_layers(&self) -> usize {
        self.cfg.n_layers
    }
    fn arch(&self) -> &str {
        "qwen4"
    }
    fn context_len(&self) -> usize {
        self.session.pos
    }
    fn reset_cache(&mut self, backend: &dyn Backend) -> Result<(), BackendError> {
        self.session = DevSession::new(&self.model, backend)?;
        Ok(())
    }
    fn prefill(&mut self, backend: &dyn Backend, ids: &[u32]) -> Result<Tensor, BackendError> {
        let (mut la, _) =
            self.session
                .forward_verify_logits(&self.model, backend, ids, &[])?;
        let t = ids.len();
        la = la.view_restricted(vec![1, t, self.cfg.vocab]);
        Ok(la)
    }
    fn prefill_last(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        let v = self.session.forward(&self.model, backend, ids)?;
        self.logits_1_1(backend, &v)
    }
    fn prefill_extract(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        if layers.is_empty() {
            return Ok((self.prefill_last(backend, ids)?, Vec::new()));
        }
        let taps = Self::tap_layers(layers);
        let (v, extract) = self.session.forward_extract_chunked(
            &self.model,
            backend,
            ids,
            &taps,
            ids.len().max(1),
        )?;
        Ok((self.logits_1_1(backend, &v)?, extract))
    }
    fn prefill_extract_last(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        if layers.is_empty() {
            return Ok((self.prefill_last(backend, ids)?, Vec::new()));
        }
        let taps = Self::tap_layers(layers);
        let (v, extract) = self.session.forward_extract_windowed(
            &self.model,
            backend,
            ids,
            &taps,
            self.extract_window,
        )?;
        Ok((self.logits_1_1(backend, &v)?, extract))
    }
    fn decode(&mut self, backend: &dyn Backend, id: u32) -> Result<Tensor, BackendError> {
        let v = self.session.forward(&self.model, backend, &[id])?;
        self.logits_1_1(backend, &v)
    }
    fn decode_spec(
        &mut self,
        backend: &dyn Backend,
        id: u32,
        draft: &[u32],
        draft_probs: &[f32],
        rng: &mut Option<u64>,
        extract_layers: &[usize],
        greedy: bool,
        hist: &[u32],
        sp: &crate::inference::sampling::SamplingParams,
    ) -> Result<crate::qwen3::SpecOutcome, BackendError> {
        if draft.len() != draft_probs.len() {
            return Err(BackendError::Shape(format!(
                "decode_spec: черновиков {} != вероятностей {}",
                draft.len(),
                draft_probs.len()
            )));
        }
        let taps = Self::tap_layers(extract_layers);
        let mut ids = Vec::with_capacity(1 + draft.len());
        ids.push(id);
        ids.extend_from_slice(draft);
        let mut snap = if draft.is_empty() {
            None
        } else {
            Some(self.session.spec_snapshot(&self.model, backend)?)
        };
        let (logits_all, extract) =
            self.session
                .forward_verify_logits(&self.model, backend, &ids, &taps)?;
        let v = self.cfg.vocab;
        let gpu_greedy =
            greedy && sp.repetition_penalty == 1.0 && std::env::var("INFER_SPEC_CPU").is_err();
        let (accepted, accepted_len, n_verified) = if gpu_greedy {
            let (am, _) = backend.argmax_rows(&logits_all, None)?;
            crate::qwen3::verify_greedy_by_argmax(id, draft, &am)
        } else {
            let ld = backend.to_cpu_f32(&logits_all)?;
            crate::qwen3::verify_draft(
                &ld,
                v,
                id,
                draft,
                draft_probs,
                rng,
                greedy,
                hist,
                sp,
            )
        };
        if accepted_len < ids.len()
            && let Some(s) = snap.as_mut()
        {
            self.session
                .spec_rollback(&self.model, backend, s, accepted_len)?;
        }
        let row_idx = accepted_len - 1;
        let total = ids.len();
        let row = backend.row_view(&logits_all, total, v, row_idx)?;
        let logits = row.view_restricted(vec![1, 1, v]);
        let n_draft_accepted = accepted_len.saturating_sub(1);
        Ok(crate::qwen3::SpecOutcome {
            accepted,
            logits,
            extract,
            n_draft_accepted,
            n_draft_verified: n_verified,
        })
    }
}
