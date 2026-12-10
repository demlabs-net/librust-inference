//! Qwen3-архитектура на nn-слоях (Ф1.7, веха M1).
//!
//! Сборка из [`WeightsMap`] (GGUF-тензоры в f32 через dequant-референс),
//! forward на `&dyn Backend`: prefill (батч) и decode (по токену, KV-кэш).
//!
//! RoPE: Qwen3 использует СТАНДАРТНЫЙ rotate-half (HF). `nn::Attention`
//! внутри применяет interleaved-RoPE — поэтому q/k предварительно
//! поворачиваются стандартным RoPE (CPU-хелпер, корректность-first;
//! GPU-кернел — в перф-фазе), а в Attention передаются identity-таблицы
//! (cos=1, sin=0 — no-op).
//!
//! Имена тензоров — конвенция llama.cpp для Qwen3:
//! token_embd.weight, blk.N.attn_norm/attn_q/attn_k/attn_v/attn_output/
//! attn_q_norm/attn_k_norm/ffn_norm/ffn_gate/ffn_up/ffn_down.weight,
//! output_norm.weight, output.weight (tied с token_embd — дедупликация
//! WeightsMap).

use crate::backend::{Backend, Tensor};
use crate::error::BackendError;
use crate::gguf::{GgufFile, GgufValue};
use crate::nn::{Attention, KvCache, Linear, RmsNorm, SwiGLU};
use crate::weights_map::WeightsMap;

/// Конфигурация Qwen3 из GGUF-метадаты (`qwen3.*`).
#[derive(Debug, Clone)]
pub struct Qwen3Config {
    pub dim: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    pub ffn_dim: usize,
    pub vocab_size: usize,
    pub rope_theta: f32,
    pub rope_max_seq: usize,
    pub norm_eps: f32,
    /// Sliding-window attention (gemma-style); None = full causal context.
    pub swa_window: Option<usize>,
    /// MROPE-секции (Qwen3-VL, IMROPE): [t, h, w, e] в парах; текст ротирует
    /// t/h/w-пары позицией pos, e-пары — позицией 0 (не ротируются).
    pub mrope_sections: Option<[usize; 4]>,
    /// Текстовый deepstack (Qwen3-VL): после слоёв 0..N-1 к скрытым
    /// состояниям НА ПОЗИЦИЯХ image-токенов добавляются deepstack-фичи
    /// vision-энкодера (HF `_deepstack_process`: hidden[visual_pos] +=
    /// ds[layer]; в llama.cpp qwen3vl.cpp per-token компоненты
    /// [main|ds0|ds1|ds2] входного буфера для текстовых токенов нулевые).
    /// None = нет.
    pub n_deepstack: Option<usize>,
    /// MoE-ветвь (qwen3moe/olmoe); None — плотный FFN.
    pub moe: Option<crate::moe::MoeConfig>,
    /// YaRN/линейное скалирование RoPE из `rope.scaling.*` (см. [`crate::rope`]).
    /// None — обычный RoPE (прежний путь кернелов).
    pub rope_yarn: Option<crate::rope::RopeYarn>,
}

impl Qwen3Config {
    pub fn from_gguf(file: &GgufFile<'_>, vocab_size: usize) -> Result<Self, BackendError> {
        // Архитектура из метаданных: qwen3 / qwen3vl / qwen35 (M-RoPE) и т.п.
        let arch = file.architecture().unwrap_or("qwen3").to_string();
        // Незнакомая архитектура — внятная ошибка (реестр arch::/плагины), а
        // не «missing blk.0.attn_q.weight» через десяток строк. Плагинный
        // слой знает и планируемые версии (qwen4exp → волна A5) и покрытые
        // архитектуры, поэтому отказ берём у него, если он есть.
        if !crate::arch::is_supported(&arch) {
            // Плагин может знать архитектуру, но ещё не реализовать forward:
            // тогда его отказ конкретнее родового «архитектура в плане».
            let err = match crate::plugin::lookup_arch(&arch) {
                Ok(p) => p
                    .model_versions()
                    .iter()
                    .find(|v| v.arch == arch)
                    .and_then(|v| p.planned_error(v))
                    .unwrap_or_else(|| crate::arch::unsupported_arch(&arch)),
                Err(e) => e,
            };
            return Err(err);
        }
        let p = |s: &str| -> String { format!("{arch}.{s}") };
        let u = |k: &str| -> Result<usize, BackendError> {
            file.get(k)
                .and_then(GgufValue::as_u32)
                .map(|v| v as usize)
                .ok_or_else(|| BackendError::Shape(format!("missing {k}")))
        };
        let dim = u(&p("embedding_length"))?;
        let n_heads = u(&p("attention.head_count"))?;
        // N (iter-10): GGUF metadata is external input — head_count = 0
        // panicked in the dim / n_heads fallback below (the same class the
        // dflash guard closed; qwen3 was left unguarded).
        if n_heads == 0 {
            return Err(BackendError::Shape(format!(
                "{arch}.attention.head_count must be >= 1, got 0"
            )));
        }
        let n_kv_heads = u(&p("attention.head_count_kv"))?;
        let ffn_dim = u(&p("feed_forward_length"))?;
        let n_layers = u(&p("block_count"))?;
        // head_dim: llama.cpp хранит его отдельно (…attention.key_length);
        // fallback — dim/n_heads (classic).
        let head_dim = u(&p("attention.key_length")).unwrap_or(dim / n_heads);
        let theta = file
            .get(&p("rope.freq_base"))
            .or_else(|| file.get(&p("attention.rope_theta")))
            .and_then(|v| match v {
                GgufValue::F32(f) => Some(*f as f64),
                GgufValue::F64(f) => Some(*f),
                _ => None,
            })
            .unwrap_or(1_000_000.0) as f32;
        let eps = file
            .get(&p("attention.layer_norm_rms_epsilon"))
            .and_then(|v| match v {
                GgufValue::F32(f) => Some(*f),
                GgufValue::F64(f) => Some(*f as f32),
                _ => None,
            })
            .unwrap_or(1e-6);
        // YaRN/линейное скалирование (rope.scaling.*) — паритет с эталоном:
        // модели вроде Qwen3-8B-abliterated-IQ4_XS (yarn factor=4, orig 32768)
        // без коррекции частот расходятся с llama.cpp тем сильнее, чем больше
        // позиций в attention (на позиции 0 поворот — тождество).
        let n_ctx_train = file
            .get(&p("context_length"))
            .and_then(GgufValue::as_u32)
            .unwrap_or(0);
        let rope_yarn = crate::rope::RopeYarn::from_meta(
            &|k| {
                file.get(k).and_then(|v| match v {
                    GgufValue::F32(f) => Some(*f),
                    GgufValue::F64(f) => Some(*f as f32),
                    _ => None,
                })
            },
            &|k| file.get(k).and_then(|v| v.as_str().map(|s| s.to_string())),
            &|k| file.get(k).and_then(GgufValue::as_u32),
            &arch,
            theta,
            head_dim,
            n_ctx_train,
        );
        Ok(Self {
            dim,
            n_layers,
            n_heads,
            n_kv_heads,
            head_dim,
            ffn_dim,
            vocab_size,
            rope_theta: theta,
            // Окно контекста — из метаданных модели (Qwen3-8B: 32768), а не
            // жёсткие 8192: KV растёт по мере надобности, потолок = обученный
            // контекст. INFER_LLM_CTX переопределяет (меньше — экономия
            // памяти, больше — только если модель обучена на большее).
            rope_max_seq: std::env::var("INFER_LLM_CTX")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|v| *v > 0)
                .unwrap_or_else(|| {
                    file.get(&p("context_length"))
                        .and_then(GgufValue::as_u32)
                        .map(|v| v as usize)
                        .unwrap_or(8192)
                }),
            norm_eps: eps,
            swa_window: file
                .get(&p("attention.sliding_window"))
                .and_then(GgufValue::as_u32)
                .map(|v| v as usize),
            mrope_sections: file
                .get(&p("rope.dimension_sections"))
                .and_then(GgufValue::as_array)
                .map(|arr| {
                    let mut out = [0usize; 4];
                    for (i, v) in arr.iter().take(4).enumerate() {
                        out[i] = v.as_u32().unwrap_or(0) as usize;
                    }
                    out
                }),
            n_deepstack: file
                .get(&p("n_deepstack_layers"))
                .and_then(GgufValue::as_u32)
                .map(|v| v as usize),
            moe: {
                let mut moe = crate::moe::MoeConfig::from_gguf(file, &arch, n_layers, ffn_dim)?;
                if let Some(m) = moe.as_mut() {
                    // Гейтинг и нормировку llama.cpp задаёт В ГРАФЕ арх, а не
                    // из метаданных (qwen3moe.cpp: norm_w=true; olmoe.cpp:
                    // norm_w=false — у OLMoE HF-конфиг нормирует top-k, но
                    // эталон для нас llama.cpp, и он нормировку не делает).
                    match arch.as_str() {
                        "qwen3moe" => {
                            m.gating = crate::moe::Gating::Softmax;
                            m.norm_topk_prob = true;
                        }
                        "olmoe" => {
                            m.gating = crate::moe::Gating::Softmax;
                            m.norm_topk_prob = false;
                        }
                        _ => {}
                    }
                }
                moe
            },
            rope_yarn,
        })
    }
}

/// FFN слоя: плотный (Qwen3) или экспертный (MoE-архитектуры: qwen3moe,
/// olmoe). Смешанных «плотный + MoE в одном слое» схем (общие эксперты) в
/// qwen3-семействе нет — они придут своей веткой (A3+).
#[derive(Debug, Clone)]
// MoE-слой крупнее Dense (~504 против ~176 байт); Box сломал бы чтение
// forward'а, а вариант ровно один на слой — разница не влияет на память.
#[allow(clippy::large_enum_variant)]
pub enum Ffn {
    Dense(SwiGLU),
    Moe(crate::moe::MoeLayer),
}

impl Ffn {
    pub fn forward(&self, backend: &dyn Backend, x: &Tensor) -> Result<Tensor, BackendError> {
        match self {
            Ffn::Dense(f) => ffn_forward(backend, x, f),
            Ffn::Moe(m) => m.forward(backend, x),
        }
    }

    /// Плотная часть — для диагностики (examples/prefill_breakdown).
    pub fn dense(&self) -> Option<&SwiGLU> {
        match self {
            Ffn::Dense(f) => Some(f),
            Ffn::Moe(_) => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Qwen3Layer {
    pub attn_norm: RmsNorm,
    pub attn: Attention,
    pub ffn_norm: RmsNorm,
    pub ffn: Ffn,
}

/// Qwen3-модель (decode-состояние: KV-кэши в слоях).
/// KV-объект модели (7.8): переносимое состояние всех слоёв + rope-позиция.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelKvState {
    pub pos_rope: usize,
    pub layers: Vec<crate::nn::KvState>,
}

impl ModelKvState {
    /// Бинарный кодек KV-объекта (7.8): компактная раскладка для передачи по
    /// сети — json на сотнях МБ активаций непригоден. Формат:
    /// `KVOB` | u32 версия | u64 pos_rope | u32 n_layers | (u64 pos, u64 len,
    /// f32[len] k, f32[len] v)* . Длины — в элементах f32, little-endian.
    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(
            24 + self
                .layers
                .iter()
                .map(|l| 24 + 8 * l.k.len())
                .sum::<usize>(),
        );
        out.extend_from_slice(b"KVOB");
        out.extend_from_slice(&1u32.to_le_bytes());
        out.extend_from_slice(&(self.pos_rope as u64).to_le_bytes());
        out.extend_from_slice(&(self.layers.len() as u32).to_le_bytes());
        for l in &self.layers {
            out.extend_from_slice(&(l.pos as u64).to_le_bytes());
            out.extend_from_slice(&(l.k.len() as u64).to_le_bytes());
            for v in &l.k {
                out.extend_from_slice(&v.to_le_bytes());
            }
            for v in &l.v {
                out.extend_from_slice(&v.to_le_bytes());
            }
        }
        out
    }

    /// Разбор KV-объекта (7.8). Ошибки — громкие: усечённый/чужой блоб не
    /// должен молча стать «пустым контекстом».
    pub fn decode(bytes: &[u8]) -> Result<Self, BackendError> {
        let bad = |m: &str| BackendError::Shape(format!("KV-объект: {m}"));
        if bytes.len() < 20 || &bytes[0..4] != b"KVOB" {
            return Err(bad("нет сигнатуры KVOB"));
        }
        let ver = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
        if ver != 1 {
            return Err(bad(&format!("версия {ver}")));
        }
        let pos_rope = u64::from_le_bytes(bytes[8..16].try_into().unwrap()) as usize;
        let n_layers = u32::from_le_bytes(bytes[16..20].try_into().unwrap()) as usize;
        let mut off = 20usize;
        let mut layers = Vec::with_capacity(n_layers);
        for i in 0..n_layers {
            if off + 16 > bytes.len() {
                return Err(bad(&format!("слой {i}: обрыв заголовка")));
            }
            let pos = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize;
            let len = u64::from_le_bytes(bytes[off + 8..off + 16].try_into().unwrap()) as usize;
            off += 16;
            let need = len * 8;
            if off + need > bytes.len() {
                return Err(bad(&format!(
                    "слой {i}: нужно {need} Б данных, есть {}",
                    bytes.len() - off
                )));
            }
            let rd = |b: &[u8]| -> Vec<f32> {
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
                    .collect()
            };
            let k = rd(&bytes[off..off + len * 4]);
            let v = rd(&bytes[off + len * 4..off + need]);
            off += need;
            layers.push(crate::nn::KvState { pos, k, v });
        }
        Ok(Self { pos_rope, layers })
    }
}

pub struct Qwen3Model {
    pub cfg: Qwen3Config,
    embed: crate::nn::Embedding,
    layers: Vec<Qwen3Layer>,
    out_norm: RmsNorm,
    /// Выходная проекция [V, D]; при tied-весах — тот же стораж, что у embed.
    output: Tensor,
    pub caches: Vec<KvCache>,
    /// Логическая rope-позиция следующего decode (M-RoPE: секция t). Для
    /// текста равна числу токенов в кэше, но после картинки (Qwen3-VL)
    /// позиция растёт на max(nx,ny)=24, а не на 2304 vision-токенов.
    pos_rope: usize,
    /// LLM_SPEC_PROF: (секунды forward окон, секунды скачивания логитов,
    /// число окон) — разложение верификации.
    spec_prof: (f64, f64, usize),
}

impl Qwen3Model {
    /// Плотный FFN слоя `i` (диагностика производительности:
    /// examples/prefill_breakdown); None у MoE-моделей.
    pub fn debug_ffn(&self, i: usize) -> Option<&SwiGLU> {
        self.layers[i].ffn.dense()
    }

    /// Таблица эмбеддингов (для DFlash-драфтера, 4.2b).
    pub fn token_embed_table(&self) -> &Tensor {
        &self.embed.table
    }

    /// Выходная проекция [V, D] (для DFlash-драфтера).
    pub fn output_projection(&self) -> &Tensor {
        &self.output
    }

    /// Квант-осознанная загрузка ОДНОГО тензора из weights-map (7.9): нужна
    /// ноде-драфтеру, которой от таргета требуются только эмбеддинги и
    /// выходная проекция — грузить всю модель (гигабайты) ради двух тензоров
    /// незачем. Q4_0/Q8_0/Q4_K/Q6_K остаются в своём виде (деквант в кернеле).
    pub fn upload_weight_pub(
        backend: &dyn Backend,
        w: &crate::weights_map::WeightsMap<'_>,
        name: &str,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        Self::upload_q(backend, w, name, shape)
    }

    /// Эмбеддинги токенов [1, T, D] — вход PP-стадии (7.5): координатор
    /// считает эмбеддинг сам, к соседу едут активации, а не токены.
    pub fn embed_ids(&self, backend: &dyn Backend, ids: &[u32]) -> Result<Tensor, BackendError> {
        self.embed.forward(backend, ids, ids.len())
    }

    /// Логиты из УЖЕ нормированных скрытых [1, T, D] (lm_head без out_norm).
    /// Последняя PP-стадия отдаёт out_norm-выход, а lm_head остаётся на
    /// координаторе — общий путь с prefill/forward_layers.
    pub fn lm_head(&self, backend: &dyn Backend, h: &Tensor) -> Result<Tensor, BackendError> {
        let (b, tq, d) = (h.shape()[0], h.shape()[1], h.shape()[2]);
        let h2 = h.view(vec![b * tq, d]);
        let logits = backend.zeros(vec![b * tq, self.cfg.vocab_size])?;
        backend.gemm_nt(&h2, &self.output, &logits)?;
        Ok(logits.view(vec![b, tq, self.cfg.vocab_size]))
    }

    /// KV-объект модели (7.8): снимок ВСЕХ слоёв — перенос сессии на другой
    /// экземпляр/ноду. Скрытые состояния и логиты не входят: продолжение
    /// считается тем же prefill/decode по восстановленным кэшам.
    pub fn export_kv(&self, backend: &dyn Backend) -> Result<ModelKvState, BackendError> {
        let mut layers = Vec::with_capacity(self.caches.len());
        for c in &self.caches {
            layers.push(c.export_state(backend)?);
        }
        Ok(ModelKvState {
            pos_rope: self.pos_rope,
            layers,
        })
    }

    /// Импорт KV-объекта (7.8): кэши приводятся к присланному состоянию.
    /// Число слоёв и геометрия проверяются — KV от другой модели молча
    /// испортил бы продолжение.
    pub fn import_kv(
        &mut self,
        backend: &dyn Backend,
        st: &ModelKvState,
    ) -> Result<(), BackendError> {
        if st.layers.len() != self.caches.len() {
            return Err(BackendError::Shape(format!(
                "импорт KV: слоёв {} в объекте, у модели {}",
                st.layers.len(),
                self.caches.len()
            )));
        }
        for (i, (cache, layer)) in self.caches.iter_mut().zip(&st.layers).enumerate() {
            cache.import_state(backend, layer)?;
            let d = self.cfg.n_kv_heads * self.cfg.head_dim;
            let want = layer.pos * d;
            if !layer.k.is_empty() && layer.k.len() != want {
                return Err(BackendError::Shape(format!(
                    "импорт KV: слой {i}: {} значений при pos {} и d {d}",
                    layer.k.len(),
                    layer.pos
                )));
            }
        }
        self.pos_rope = st.pos_rope;
        Ok(())
    }

    /// Сдвинуть логическую rope-позицию (PP-декод шагает как decode()).
    pub fn advance_rope(&mut self, t: usize) {
        self.pos_rope += t;
    }

    /// Синхронизировать rope-позицию с кэшем ПЕРВОГО слоя диапазона (PP):
    /// стадия обязана вести позиции ровно как координатор, иначе её rope
    /// разъезжается с собственным KV (префилл-стадия — на t токенов, каждая
    /// декод-стадия — на один).
    pub fn sync_rope_to_cache(&mut self, from: usize) {
        let i = from.min(self.caches.len() - 1);
        self.pos_rope = self.caches[i].pos;
    }
}

/// Результат спекулятивного шага (Ф2.1).
pub struct SpecOutcome {
    /// Принятые токены (первый — гарантированно; остальные — draft).
    /// ВНИМАНИЕ: последний элемент при `n_draft_accepted < draft.len()` —
    /// пересэмпл, он в KV-кэше НЕ лежит (кэш откатывается до принятых) —
    /// следующий decode/decode_spec обязан прогнать его через forward.
    pub accepted: Vec<u32>,
    /// Логиты последней позиции (продолжение, если приняты все draft).
    pub logits: Tensor,
    /// Скрытые extract-слоёв таргета (по ВСЕМ позициям forward'а, без
    /// out_norm) — для DFlash-инжекта следующего шага (Ф2.4).
    pub extract: Vec<Tensor>,
    /// Сколько draft-токенов принято подряд (0..=draft.len()); если
    /// < draft.len() — последний элемент accepted — ПЕРЕСЭМПЛ (его фич
    /// в extract нет: строка соответствует draft, а не токену).
    pub n_draft_accepted: usize,
    /// Строгое число ВЕРИФИЦИРОВАННЫХ черновиков (без пересэмпла) —
    /// для честной метрики приёмки (4.2b): n_draft_accepted при отказе
    /// считал пересэмпл как принятый.
    pub n_draft_verified: usize,
}

impl Qwen3Model {
    #[allow(clippy::too_many_arguments)]
    /// Квант-осведомлённая загрузка веса: Q4_0/Q8_0/Q4_K/Q6_K/Q5_K/Q5_0/
    /// IQ4_XS — нативно (dequant-in-kernel GEMM/MMV), иначе dequant→f16.
    pub(crate) fn upload_q(
        backend: &dyn Backend,
        w: &WeightsMap<'_>,
        name: &str,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let tensor = w
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("missing tensor {name}")))?;
        // Таблица эмбеддинга читается gather-ядром, которое умеет f32/f16/bf16
        // (`CudaBackend::embedding` паникует на любом packed-тензоре: Q8_0 и
        // K-кванты). Держим её в f32: у 27B +~2 ГБ VRAM (0.72→2.9 ГБ), зато
        // остальные квантованные веса остаются packed — без этого загрузка
        // 27B Q4_K_M падала на первом же forward.
        if name == "token_embd.weight"
            && !matches!(
                tensor.format,
                crate::dtype::WeightFormat::Plain(crate::dtype::Dtype::F32)
            )
        {
            // Сначала ПОТОКОВАЯ заливка (пик = device + блок): у Inkling это
            // 201024×2304, и полная f32-копия на хосте+устройстве (3,7 ГБ)
            // выбивала ION-кучу на телефонах. Бэкенд без потоковой заливки
            // (CUDA/Metal) отвечает отказом — тогда прежний путь.
            if let Ok(t) = backend.upload_weight_as_f32_streamed(tensor) {
                return Ok(t);
            }
            return upload_w(backend, &crate::weights_map::dequant_f32(tensor), shape);
        }
        match tensor.format {
            crate::dtype::WeightFormat::Q4_0
            | crate::dtype::WeightFormat::Q8_0
            | crate::dtype::WeightFormat::Q4_K
            | crate::dtype::WeightFormat::Q6_K
            | crate::dtype::WeightFormat::Q5_K
            | crate::dtype::WeightFormat::Q5_0
            | crate::dtype::WeightFormat::Iq4Xs
            | crate::dtype::WeightFormat::Nvfp4Rg16 => {
                backend.from_quantized(tensor.raw(), shape, tensor.format)
            }
            _ => upload_w(backend, &crate::weights_map::dequant_f32(tensor), shape),
        }
    }

    /// Fused-веса (q/k/v, gate/up) с нативным квантом, если ВСЕ части
    /// квантованы одинаково (GGUF-модели — всегда); иначе dequant→f16.
    pub(crate) fn upload_fused(
        backend: &dyn Backend,
        w: &WeightsMap<'_>,
        names: &[&str],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let tensors: Vec<&crate::weights_map::WeightTensor<'_>> = names
            .iter()
            .map(|n| {
                w.get(n)
                    .ok_or_else(|| BackendError::Shape(format!("missing tensor {n}")))
            })
            .collect::<Result<_, _>>()?;
        let q = tensors[0].format;
        let all_q = tensors.iter().all(|t| t.format == q)
            && matches!(
                q,
                crate::dtype::WeightFormat::Q4_0
                    | crate::dtype::WeightFormat::Q8_0
                    | crate::dtype::WeightFormat::Q4_K
                    | crate::dtype::WeightFormat::Q6_K
                    | crate::dtype::WeightFormat::Q5_K
                    | crate::dtype::WeightFormat::Q5_0
                    | crate::dtype::WeightFormat::Iq4Xs
            );
        if all_q {
            let mut bytes = Vec::new();
            for t in &tensors {
                bytes.extend_from_slice(t.raw());
            }
            backend.from_quantized(&bytes, shape, q)
        } else {
            let mut f = Vec::new();
            for t in &tensors {
                f.extend(crate::weights_map::dequant_f32(t));
            }
            upload_w(backend, &f, shape)
        }
    }

    /// Формат хранилища KV, который выберет [`Self::load`] — одна точка
    /// правды для загрузки модели и для оценки памяти сервисом
    /// (`infer-core::resources::kv_estimate_mb_fmt`). f16 — для ЛЮБОЙ
    /// геометрии: на Metal fused-путь пишет через `qkv_norm_rope_kv_f16_f32`,
    /// прочие (mrope, без QK-norm) — через `kv_update_f16_f32`, внимание —
    /// `attn_ar_f16` (hd до 512); на CUDA — свои f16-кернелы. Прежний гейт
    /// (f16 только при hd ≤ 128, без mrope и с QK-norm) отнимал f16-KV у
    /// Qwen3-VL и Omni. `INFER_KV_F32=1` — A/B-рычаг.
    pub fn kv_format_for(_cfg: &Qwen3Config, _has_qk_norm: bool) -> crate::dtype::KvFormat {
        #[cfg(test)]
        if test_util::FORCE_KV_F32.with(|c| c.get()) {
            return crate::dtype::KvFormat::F32;
        }
        if std::env::var("INFER_KV_F32").is_ok() {
            crate::dtype::KvFormat::F32
        } else {
            crate::dtype::KvFormat::F16
        }
    }

    pub fn load(
        backend: &dyn Backend,
        w: &WeightsMap<'_>,
        cfg: Qwen3Config,
    ) -> Result<Self, BackendError> {
        let t = |name: &str| -> Result<Vec<f32>, BackendError> {
            let tensor = w
                .get(name)
                .ok_or_else(|| BackendError::Shape(format!("missing tensor {name}")))?;
            Ok(crate::weights_map::dequant_f32(tensor))
        };
        let embed_w = t("token_embd.weight")?;
        let embed = crate::nn::Embedding::from_weights(
            backend,
            embed_w.clone(),
            vec![cfg.vocab_size, cfg.dim],
        )?;

        let mut layers = Vec::with_capacity(cfg.n_layers);
        let mut caches = Vec::with_capacity(cfg.n_layers);
        for i in 0..cfg.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            // fuse q/k/v → [3D, D] (нативный квант, если все Q8_0/Q4_0/...).
            // При РАЗНЫХ квантах (OLMoE: q/k Q4_K + v Q6_K) fuse деквантит
            // всё в F32 — а F32-GEMM округляет не так, как эталонный mul_mv
            // по каждому кванту (на OLMoE — разрыв паритета текста). Тогда
            // держим три проекции раздельно в родных квантах.
            let qn = p("attn_q.weight");
            let kn = p("attn_k.weight");
            let vn = p("attn_v.weight");
            let fmt_same = w.get(&qn).is_some_and(|a| {
                w.get(&kn).is_some_and(|b| {
                    a.format == b.format && w.get(&vn).is_some_and(|c| a.format == c.format)
                })
            });
            let (wqkv, wqkv_split) = if fmt_same {
                (
                    Some(Self::upload_fused(
                        backend,
                        w,
                        &[&qn, &kn, &vn],
                        vec![
                            cfg.n_heads * cfg.head_dim + 2 * cfg.n_kv_heads * cfg.head_dim,
                            cfg.dim,
                        ],
                    )?),
                    None,
                )
            } else {
                let qs = cfg.n_heads * cfg.head_dim;
                let kvs = cfg.n_kv_heads * cfg.head_dim;
                let wq = Self::upload_q(backend, w, &qn, vec![qs, cfg.dim])?;
                let wk = Self::upload_q(backend, w, &kn, vec![kvs, cfg.dim])?;
                let wv = Self::upload_q(backend, w, &vn, vec![kvs, cfg.dim])?;
                (None, Some([wq, wk, wv]))
            };
            // QK-norm опционален (Qwen3 — есть; Qwen2.5-Omni thinker — нет).
            // Область нормировки — по РАЗМЕРУ тензора в файле: head_dim =
            // по голове (Qwen3), n_embd = по всей проекции q/k (OLMoE:
            // llama.cpp olmoe.cpp нормирует q/k ДО reshape в головы).
            let qk_whole = w
                .get(&p("attn_q_norm.weight"))
                .map(|t| t.shape[0] as usize)
                .filter(|&n| n == cfg.dim && cfg.dim != cfg.head_dim);
            let q_norm = if w.get(&p("attn_q_norm.weight")).is_some() {
                Some(backend.from_cpu_f32(
                    &t(&p("attn_q_norm.weight"))?,
                    vec![qk_whole.unwrap_or(cfg.head_dim)],
                )?)
            } else {
                None
            };
            let k_norm = if w.get(&p("attn_k_norm.weight")).is_some() {
                Some(backend.from_cpu_f32(
                    &t(&p("attn_k_norm.weight"))?,
                    vec![qk_whole.unwrap_or(cfg.head_dim)],
                )?)
            } else {
                None
            };
            // fused-путь (norm+RoPE+запись) требует QK-norm у обоих И работает
            // только с пер-головной нормой (у OLMoE кернел неприменим).
            let has_qk_norm = q_norm.is_some() && k_norm.is_some() && qk_whole.is_none();
            let qkv_bias = if w.get(&p("attn_q.bias")).is_some() {
                let mut b = t(&p("attn_q.bias"))?;
                b.extend(t(&p("attn_k.bias"))?);
                b.extend(t(&p("attn_v.bias"))?);
                Some(b)
            } else {
                None
            };
            let wo = Self::upload_q(
                backend,
                w,
                &p("attn_output.weight"),
                vec![cfg.dim, cfg.n_heads * cfg.head_dim],
            )?;
            let attn = Attention {
                wqkv,
                wqkv_split,
                wo,
                qkv_bias: qkv_bias
                    .map(|b| {
                        backend.from_cpu_f32(
                            &b,
                            vec![cfg.n_heads * cfg.head_dim + 2 * cfg.n_kv_heads * cfg.head_dim],
                        )
                    })
                    .transpose()?,
                q_norm,
                k_norm,
                qk_norm_whole_eps: qk_whole.map(|_| cfg.norm_eps),
                n_heads: cfg.n_heads,
                n_kv_heads: cfg.n_kv_heads,
                head_dim: cfg.head_dim,
            };
            let attn_norm =
                RmsNorm::from_weights(backend, t(&p("attn_norm.weight"))?, cfg.norm_eps)?;
            let ffn_norm = RmsNorm::from_weights(backend, t(&p("ffn_norm.weight"))?, cfg.norm_eps)?;
            // FFN: плотный (gate/up fused [2·ffn, D], нативный квант) или
            // экспертный (qwen3moe/olmoe: роутер + 3-Д тензоры экспертов).
            let ffn = match cfg.moe {
                Some(moe) => {
                    let prefix = format!("blk.{i}.");
                    Ffn::Moe(crate::moe::MoeLayer::load(
                        backend,
                        w,
                        &prefix,
                        moe,
                        cfg.dim,
                        cfg.ffn_dim,
                    )?)
                }
                None => {
                    let gn = p("ffn_gate.weight");
                    let un = p("ffn_up.weight");
                    Ffn::Dense(SwiGLU {
                        w13: Self::upload_fused(
                            backend,
                            w,
                            &[&gn, &un],
                            vec![2 * cfg.ffn_dim, cfg.dim],
                        )?,
                        w2: Self::upload_q(
                            backend,
                            w,
                            &p("ffn_down.weight"),
                            vec![cfg.dim, cfg.ffn_dim],
                        )?,
                    })
                }
            };
            layers.push(Qwen3Layer {
                attn_norm,
                attn,
                ffn_norm,
                ffn,
            });
            // KV в f16 — вдвое меньше трафик внимания и память кэша;
            // `KvCache::new` приводит формат к тому, что умеет бэкенд
            // (`Backend::supported_kv_format`).
            let fmt = Self::kv_format_for(&cfg, has_qk_norm);
            caches.push(KvCache::new(
                backend,
                cfg.n_kv_heads,
                cfg.head_dim,
                fmt,
                fmt,
                cfg.rope_theta,
                cfg.mrope_sections,
            )?);
        }
        // N (iter-10): bound the KV to the model's context window — the
        // default (None) grew without limit on long conversations (or
        // errored mid-reply when an operator set max_cap manually). The
        // cap errors LOUDLY at the window edge (compaction would corrupt
        // absolute RoPE positions — documented in set_max_cap).
        for c in &mut caches {
            c.set_max_cap(Some(cfg.rope_max_seq));
        }

        let out_norm = RmsNorm::from_weights(backend, t("output_norm.weight")?, cfg.norm_eps)?;
        // tied: output.weight может делить стораж с token_embd
        let output = match w.get("output.weight") {
            Some(_) if !w.tied_aliases("output.weight").is_empty() => {
                upload_w(backend, &embed_w, vec![cfg.vocab_size, cfg.dim])?
            }
            Some(_) => Self::upload_q(backend, w, "output.weight", vec![cfg.vocab_size, cfg.dim])?,
            None => upload_w(backend, &embed_w, vec![cfg.vocab_size, cfg.dim])?,
        };

        Ok(Self {
            cfg,
            embed,
            layers,
            out_norm,
            output,
            caches,
            pos_rope: 0,
            spec_prof: (0.0, 0.0, 0),
        })
    }

    /// Prefill: ids [T] → logits [1, T, V]; KV-кэши пополняются.
    /// Временный debug: эмбеддинги (сверка prefill vs decode).
    pub fn embed_forward_test(
        &self,
        backend: &dyn Backend,
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        self.embed.forward(backend, ids, ids.len())
    }

    pub fn prefill(&mut self, backend: &dyn Backend, ids: &[u32]) -> Result<Tensor, BackendError> {
        backend.begin_batch()?;
        let r = (|| {
            let t = ids.len();
            let x = self.embed.forward(backend, ids, t)?;
            let logits = self.forward_layers(backend, x, t, None, None)?;
            self.pos_rope = self.caches[0].pos;
            Ok(logits)
        })();
        backend.end_batch()?;
        r
    }

    /// Размер блока префилла (токенов за один forward). Маска внимания у нас
    /// ПЛОТНАЯ [Tq, Tkv]: при T=14k это 0.8 ГБ на маску, при 32k — 4 ГБ (и
    /// столько же на её построение). llama.cpp режет промпт на ubatch'и по
    /// той же причине. INFER_PREFILL_CHUNK переопределяет.
    pub(crate) fn prefill_chunk() -> usize {
        static N: std::sync::OnceLock<usize> = std::sync::OnceLock::new();
        *N.get_or_init(|| {
            std::env::var("INFER_PREFILL_CHUNK")
                .ok()
                .and_then(|v| v.parse::<usize>().ok())
                .filter(|v| *v > 0)
                .unwrap_or(512)
        })
    }

    /// Prefill, у которого нужны логиты только ПОСЛЕДНЕЙ позиции ([1, 1, V]) —
    /// генерация читает лишь их. lm_head (самая большая матрица: V×D) идёт
    /// по одной строке вместо T: на промпте 128 токенов у Qwen3-8B это
    /// ~1/4 всей prefill-работы. Кэш и позиции — как у [`Self::prefill`].
    pub fn prefill_last(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        self.prefill_last_chunked(backend, ids, Self::prefill_chunk())
    }

    /// То же с явным размером блока (тесты: блочный путь против одного прохода).
    pub fn prefill_last_chunked(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        chunk: usize,
    ) -> Result<Tensor, BackendError> {
        let chunk = chunk.max(1);
        if ids.len() <= chunk {
            return self.prefill_last_one(backend, ids);
        }
        // Длинный промпт — блоками (см. prefill_chunk): маска блока
        // O(chunk·Tkv) вместо O(T²), KV растёт как обычно. Батч ЗАКРЫВАЕТСЯ
        // на каждом блоке: освобождённые буферы блока уходят в пул (лимит
        // пула), иначе отложенный список копил промежуточные тензоры ВСЕХ
        // блоков до конца префилла (14k токенов уводили систему в своп, и
        // процесс получал SIGKILL).
        (|| {
            // Резерв под весь промпт: без него KV растёт удвоениями, и каждая
            // ступень копирует весь кэш (при 14k токенов это +2.4 ГБ пика и
            // лишний трафик). Резерв ограничен потолком окна.
            let want = (self.pos_rope + ids.len()).min(self.cfg.rope_max_seq);
            for c in self.caches.iter_mut() {
                c.ensure(backend, want)?;
            }
            let mut done = 0usize;
            let mut logits = None;
            let trace = std::env::var("INFER_PREFILL_TRACE").is_ok();
            while done < ids.len() {
                backend.begin_batch()?;
                let end = (done + chunk).min(ids.len());
                let part = &ids[done..end];
                let t = part.len();
                let first = done == 0;
                let tc = std::time::Instant::now();
                let x = self.embed.forward(backend, part, t)?;
                let _ = first;
                let h = self.forward_layers_range(backend, x, t, None, None, 0, None, true)?;
                if end == ids.len() {
                    let d = self.cfg.dim;
                    let last = backend.row_view(&h, t, d, t - 1)?;
                    logits = Some(self.lm_head(backend, &last)?);
                }
                if trace {
                    // GPU-время блока: синхронизация только в трассировке.
                    backend.to_cpu_f32(&h.view_restricted(vec![1]))?;
                    eprintln!(
                        "PREFILL_CHUNK t={t} pos={done}..{end}: {:.1} мс",
                        tc.elapsed().as_secs_f64() * 1e3
                    );
                }
                // Позиция rope/маски следующего блока — от кэша: без этого
                // каждый блок считался бы от исходной позиции (rope-сдвиг,
                // поймано тестом prefill_last_chunked_equals_single_pass).
                self.pos_rope = self.caches[0].pos;
                backend.end_batch()?;
                done = end;
            }
            self.pos_rope = self.caches[0].pos;
            logits.ok_or_else(|| BackendError::Shape("prefill_last: пустой промпт".into()))
        })()
    }

    fn prefill_last_one(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        backend.begin_batch()?;
        let r = (|| {
            let t = ids.len();
            let x = self.embed.forward(backend, ids, t)?;
            let h = self.forward_layers_hidden(backend, x, t, None, None, None)?;
            self.pos_rope = self.caches[0].pos;
            let d = self.cfg.dim;
            let last = backend.row_view(&h, t, d, t - 1)?;
            self.lm_head(backend, &last)
        })();
        backend.end_batch()?;
        r
    }

    /// Prefill + скрытые extract-слоёв (для DFlash-инжекта, Ф2.4): h_i —
    /// выход слоя i (attn+ffn+residual, без out_norm), по порядку `layers`.
    /// Один проход: кэши и логиты как в prefill, скрытые — побочный сбор.
    /// Через ОБЩУЮ послойную петлю (forward_layers_inner).
    pub fn prefill_extract(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        backend.begin_batch()?;
        let r = (|| {
            let t = ids.len();
            let x = self.embed.forward(backend, ids, t)?;
            let (h, out) = self.forward_layers_extract(backend, x, t, None, 0, None, layers)?;
            let logits = self.lm_head(backend, &h)?;
            self.pos_rope = self.caches[0].pos;
            Ok((logits, out))
        })();
        backend.end_batch()?;
        r
    }

    /// Prefill блоками: логиты ТОЛЬКО последней позиции и выходы
    /// extract-слоёв по всему промпту ([T, D] на слой — инжект DFlash).
    /// Прежний prefill_extract шёл одним проходом по всему промпту: буферы
    /// всех блоков копились в отложенном списке до конца батча (на 4k
    /// токенов — десятки ГБ, система уходила в своп) и lm_head считался по
    /// ВСЕМ строкам ([T, V] = 2.1 ГБ на 4k). На 4k это давало 42 с против
    /// 16 с у prefill_last — и точно так же замедляло следующие окна спека.
    /// Строки блоков собираются в буферы слоёв ядром copy_rows_f32 (GPU).
    pub fn prefill_extract_last(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        self.prefill_extract_last_chunked(backend, ids, layers, Self::prefill_chunk())
    }

    /// То же с явным размером блока (тесты: сверка блочного пути с одним проходом).
    pub fn prefill_extract_last_chunked(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        layers: &[usize],
        chunk: usize,
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        let chunk = chunk.max(1);
        if ids.is_empty() {
            return Err(BackendError::Shape(
                "prefill_extract_last: пустой промпт".into(),
            ));
        }
        if layers.is_empty() {
            return Ok((self.prefill_last(backend, ids)?, Vec::new()));
        }
        if let Some(&bad) = layers.iter().find(|&&l| l >= self.layers.len()) {
            return Err(BackendError::Shape(format!(
                "extract: слой {bad} >= {}",
                self.layers.len()
            )));
        }
        let d = self.cfg.dim;
        let t_all = ids.len();
        // Резерв KV под весь промпт (как prefill_last_chunked): без него
        // ступени роста копируют кэш.
        let want = (self.pos_rope + t_all).min(self.cfg.rope_max_seq);
        for c in self.caches.iter_mut() {
            c.ensure(backend, want)?;
        }
        let mut extract: Vec<Tensor> = Vec::with_capacity(layers.len());
        for _ in layers {
            extract.push(backend.zeros(vec![t_all, d])?);
        }
        let mut done = 0usize;
        let mut logits = None;
        let prof = std::env::var("LLM_SPEC_PROF").ok().as_deref() == Some("2");
        let (mut t_fwd, mut t_copy) = (0.0f64, 0.0f64);
        while done < t_all {
            backend.begin_batch()?;
            let end = (done + chunk).min(t_all);
            let part = &ids[done..end];
            let t = part.len();
            let x = self.embed.forward(backend, part, t)?;
            let tf = std::time::Instant::now();
            let (h, ex) = self.forward_layers_extract(backend, x, t, None, 0, None, layers)?;
            t_fwd += tf.elapsed().as_secs_f64();
            for (li, e) in ex.iter().enumerate() {
                let tc = std::time::Instant::now();
                extract[li] = backend.copy_rows_into(e, t, d, extract[li].clone(), done, 0, d)?;
                t_copy += tc.elapsed().as_secs_f64();
            }
            if end == t_all {
                let last = backend.row_view(&h, t, d, t - 1)?;
                logits = Some(self.lm_head(backend, &last)?);
            }
            // Позиция следующего блока — от кэша (rope/маска).
            self.pos_rope = self.caches[0].pos;
            backend.end_batch()?;
            done = end;
        }
        self.pos_rope = self.caches[0].pos;
        if prof {
            eprintln!(
                "PREFILL_EXTRACT_LAST: forward {:.0} мс, copy_rows {:.0} мс (chunk={chunk}, t={t_all})",
                t_fwd * 1e3,
                t_copy * 1e3
            );
        }
        let logits = logits.ok_or_else(|| {
            BackendError::Shape("prefill_extract_last: логиты не посчитаны".into())
        })?;
        Ok((logits, extract))
    }

    /// Prefill с vision-эмбеддингами (Ф1.11): токены == `vision_token`
    /// заменяются строками vision-энкодера (по порядку появления) — всё на
    /// GPU (embedding_override). `deepstack` — блоки vision-энкодера
    /// (VisionQwen3Vl::forward, 3 × [1, n_img, dim]; пустой срез = нет);
    /// после слоёв 0..n_deepstack-1 они добавляются к скрытым состояниям
    /// image-позиций (HF _deepstack_process). `pos4d` — M-RoPE позиции
    /// (t,h,w,e) на токен (len = t*4; текст: t=h=w=pos, e=0; картинка:
    /// t=pos_0, h=pos_0+i/nx, w=pos_0+i%nx, e=0). `pos_after` — логическая
    /// позиция (секция t) следующего decode (после картинки pos_0+24,
    /// а не +2304).
    pub fn prefill_with_vision(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        vision: &Tensor,
        deepstack: &[Tensor],
        vision_token: u32,
        pos4d: &[u32],
        pos_after: usize,
    ) -> Result<Tensor, BackendError> {
        backend.begin_batch()?;
        let r = (|| {
            let t = ids.len();
            assert_eq!(pos4d.len(), t * 4, "pos4d: {t} токенов × 4");
            let x = backend.zeros(vec![1, t, self.cfg.dim])?;
            backend.embedding_override(ids, &self.embed.table, vision, &x, vision_token)?;
            // Выровнять deepstack-блоки по токен-позициям: фичи на строках
            // image-токенов, нули вне их — полное сложение x += aligned[il]
            // тогда совпадает с HF (на текстовые токены deepstack не
            // действует; llama.cpp кладёт в буфере нули).
            let ds_aligned = self.align_deepstack(backend, ids, deepstack, vision_token)?;
            let ds = ds_aligned.as_deref();
            let logits = self.forward_layers(backend, x, t, Some(pos4d), ds)?;
            self.pos_rope = pos_after;
            Ok(logits)
        })();
        backend.end_batch()?;
        r
    }

    /// Выровнять deepstack-блоки: блок [1, n_img, dim] → [1, T, dim], где
    /// строки image-токенов (ids == vision_token) содержат фичи блока (по
    /// порядку), остальные — нули. Размерность T нужна, чтобы одно сложение
    /// x += aligned шло по всем токен-позициям сразу.
    fn align_deepstack(
        &self,
        backend: &dyn Backend,
        ids: &[u32],
        deepstack: &[Tensor],
        vision_token: u32,
    ) -> Result<Option<Vec<Tensor>>, BackendError> {
        if deepstack.is_empty() {
            return Ok(None);
        }
        let dim = self.cfg.dim;
        let t = ids.len();
        let img_rows: Vec<usize> = (0..t).filter(|&k| ids[k] == vision_token).collect();
        if img_rows.is_empty() {
            return Err(BackendError::Shape(
                "deepstack: нет image-токенов в ids (vision_token не найден)".into(),
            ));
        }
        let n_img = img_rows.len();
        eprintln!(
            "deepstack: img_rows={} t={} vt={}",
            img_rows.len(),
            t,
            vision_token
        );
        let mut out = Vec::with_capacity(deepstack.len());
        for (il, block) in deepstack.iter().enumerate() {
            // Блоки приходят 2D [nq, dim] либо 3D [1, nq, dim].
            let sh = block.shape();
            let (b, n, d) = match sh.len() {
                2 => (1usize, sh[0], sh[1]),
                3 => (sh[0], sh[1], sh[2]),
                _ => {
                    return Err(BackendError::Shape(format!(
                        "deepstack[{il}]: неожиданная форма {sh:?}"
                    )));
                }
            };
            if d != dim {
                return Err(BackendError::Shape(format!(
                    "deepstack[{il}]: dim {d} != {dim}"
                )));
            }
            if b * n != n_img {
                return Err(BackendError::Shape(format!(
                    "deepstack[{il}]: {b}×{n} строк != n_image_tokens {n_img}"
                )));
            }
            let feats = backend.to_cpu_f32(block)?;
            let mut padded = vec![0.0f32; t * dim];
            for (k, &row) in img_rows.iter().enumerate() {
                padded[row * dim..(row + 1) * dim].copy_from_slice(&feats[k * dim..(k + 1) * dim]);
            }
            out.push(backend.from_cpu_f32(&padded, vec![1, t, dim])?);
        }
        Ok(Some(out))
    }

    /// Roll EVERY layer's window before the current token's rope (plan 1.6).
    ///
    /// `compact()` lowers `pos` and re-rotates the kept keys, so a token roped
    /// at the pre-roll position lands in a slot whose rotation does not match
    /// its neighbours. Rolling only `caches[0]` (the earlier shape of this
    /// code) left layers 1..N to compact inside their own `update()` — i.e.
    /// AFTER their rope — so the rolled window never matched a fresh prefill.
    /// All layers share one position, so the reported value is the new
    /// `caches[0].pos`.
    fn roll_windows_if_needed(
        &mut self,
        backend: &dyn Backend,
        t: usize,
    ) -> Result<bool, BackendError> {
        let mut rolled = false;
        for c in self.caches.iter_mut() {
            if c.roll_if_needed(backend, t)? {
                rolled = true;
            }
        }
        Ok(rolled)
    }

    /// Скрытые состояния после `upto` слоёв (None — все) + out_norm.
    /// Для DFlash-драфтеров (conditioning на hidden states) и сверки
    /// DraftModel-среза с полной моделью. `deepstack` — выровненные
    /// deepstack-блоки ([1, T, dim], Some только в vision-пути).
    fn forward_layers_hidden(
        &mut self,
        backend: &dyn Backend,
        x: Tensor,
        t: usize,
        mrope: Option<&[u32]>,
        upto: Option<usize>,
        deepstack: Option<&[Tensor]>,
    ) -> Result<Tensor, BackendError> {
        self.forward_layers_range(backend, x, t, mrope, upto, 0, deepstack, true)
    }

    /// PP-шардирование (7.5): forward слоёв в диапазоне [from..upto).
    /// Скрытые ВХОДЯТ уже после эмбеддинга/предыдущей стадии, кэши слоёв
    /// диапазона обновляются как обычно; RoPE — от pos_rope. Возврат —
    /// скрытые после последнего слоя диапазона (norm_out=false: СЫРОЙ
    /// residual — нормирует только последняя нода; см. коммент в петле).
    #[allow(clippy::too_many_arguments)]
    pub fn forward_layers_range(
        &mut self,
        backend: &dyn Backend,
        x: Tensor,
        t: usize,
        mrope: Option<&[u32]>,
        upto: Option<usize>,
        from: usize,
        deepstack: Option<&[Tensor]>,
        norm_out: bool,
    ) -> Result<Tensor, BackendError> {
        let mut extract = Vec::new();
        let mut split = None;
        self.forward_layers_inner(
            backend,
            x,
            t,
            mrope,
            upto,
            from,
            deepstack,
            norm_out,
            &[],
            &mut extract,
            None,
            &mut split,
        )
    }

    /// Выход extract-слоёв (без out_norm) — ЕДИНАЯ петля (forward_layers_inner).
    fn forward_layers_extract(
        &mut self,
        backend: &dyn Backend,
        x: Tensor,
        t: usize,
        mrope: Option<&[u32]>,
        from: usize,
        upto: Option<usize>,
        layers: &[usize],
    ) -> Result<(Tensor, Vec<Tensor>), BackendError> {
        let mut out = Vec::with_capacity(layers.len());
        let mut split = None;
        let h = self.forward_layers_inner(
            backend, x, t, mrope, upto, from, None, true, layers, &mut out, None, &mut split,
        )?;
        Ok((h, out))
    }

    /// PP-шардирование (7.5): forward слоёв в диапазоне [from..upto).
    /// Скрытые ВХОДЯТ уже после эмбеддинга/предыдущей стадии, кэши слоя
    /// обновляются как обычно; RoPE — от pos_rope. Возврат — скрытые после
    /// последнего слоя диапазона (БЕЗ out_norm — нормирует последняя нода).
    #[allow(clippy::too_many_arguments)]
    fn forward_layers_inner(
        &mut self,
        backend: &dyn Backend,
        mut x: Tensor,
        t: usize,
        mrope: Option<&[u32]>,
        upto: Option<usize>,
        from: usize,
        deepstack: Option<&[Tensor]>,
        norm_out: bool,
        // Сбор скрытых: выходы слоёв `extract_layers` (по возрастанию) в
        // `extract_out` — DFlash-инжект (prefill_extract).
        extract_layers: &[usize],
        extract_out: &mut Vec<Tensor>,
        // Отладочный срез слоя li: (вход после attn_norm, после attn-адда,
        // после ffn-адда) — debug_layer_split; петля на нём останавливается.
        split_at: Option<usize>,
        split_out: &mut Option<(Tensor, Tensor, Tensor)>,
    ) -> Result<Tensor, BackendError> {
        // Plan 1.6: the window roll MUST run before the current token's rope.
        // `compact()` re-rotates the kept keys for their new absolute positions
        // and lowers `cache.pos`; a token roped at the pre-roll position would
        // be stored in a slot whose rotation no longer matches its neighbours,
        // and `pos_rope` would drift from `cache.pos` for the rest of the
        // conversation. `prefill_extract` already rolled here — the shared path
        // relied on the roll inside `update()`, which happens after the rope.
        // M-RoPE (vision) token positions come from the caller in absolute
        // coordinates that a roll does not remap, so that path is left alone.
        if mrope.is_none() && self.roll_windows_if_needed(backend, t)? {
            // Позицию берём от кэша ПЕРВОГО слоя ДИАПАЗОНА: при from > 0
            // caches[0] принадлежит другой стадии и пуст (pos = 0) — стадия
            // роупнула бы текущий токен в позицию 0.
            let i = from.min(self.caches.len() - 1);
            self.pos_rope = self.caches[i].pos;
        }
        let pos = if mrope.is_some() { 0 } else { self.pos_rope };
        if cfg!(debug_assertions) && std::env::var("INFER_LLM_DEBUG").is_ok() {
            let xv = backend.to_cpu_f32(&x)?;
            eprintln!("INFER_DEBUG embed[0,:8]={:?}", &xv[..8]);
        }
        let mut prof_attn = 0.0f64;
        let mut prof_ffn = 0.0f64;
        let prof = std::env::var("LLM_BENCH").is_ok();
        // Конфиг обещает deepstack-слои (Qwen3-VL), а блоков нет (пустой
        // срез от caller'а / vision-энкодера) — молча пропущенное сложение
        // искажает hidden states image-позиций. Громкое предупреждение один
        // раз на forward (Q3_NO_DS — осознанное отключение, без варнинга).
        if mrope.is_some()
            && std::env::var("Q3_NO_DS").is_err()
            && deepstack.is_none_or(|d| d.is_empty())
            && let Some(n) = self.cfg.n_deepstack
            && n > 0
        {
            tracing::warn!(
                n_deepstack = n,
                "mrope/vision forward: config expects {n} deepstack blocks, \
                         none provided — vision hidden states will miss the deepstack adds"
            );
        }
        // N (iter-10): one mask per forward (see the other loops).
        // 7.5 (PP): tkv берётся от кэша ПЕРВОГО слоя диапазона — при from>0
        // кэши [0..from) могли быть наполнены предыдущей стадией/прогоном,
        // и маска по caches[0] читала пустые/чужие ключи.
        let mask_pos_src = self.caches[from.min(self.caches.len() - 1)].pos;
        let mask = if let Some(mrope) = mrope {
            if t > 1 {
                Some(build_mrope_mask(backend, t, mask_pos_src + t, mrope)?)
            } else {
                None
            }
        } else if t > 1 {
            Some(crate::nn::build_causal_mask(
                backend,
                t,
                mask_pos_src + t,
                pos,
                self.cfg.swa_window,
            )?)
        } else {
            None
        };
        // Постадийная сверка MoE/A3-пути с host-эталоном (examples/olmoe_probe):
        // MOE_DEBUG_L=<слой> печатает те же теги (последний токен, первые 8
        // значений), что печатает HOST у зонда.
        let dbg_layer = std::env::var("MOE_DEBUG_L")
            .ok()
            .and_then(|v| v.parse::<usize>().ok());
        let dump = |tag: &str, t: &Tensor| -> Result<(), BackendError> {
            let v = backend.to_cpu_f32(t)?;
            let d = self.cfg.dim;
            eprintln!("ENG {tag}: {:?}", &v[v.len() - d..v.len() - d + 8]);
            Ok(())
        };
        let mut extract_li = 0usize;
        for (i, layer) in self.layers.iter().enumerate() {
            if let Some(u) = upto
                && i >= u
            {
                break;
            }
            if i < from {
                continue;
            }
            let t0 = std::time::Instant::now();
            let capture_split = split_at == Some(i);
            let h = layer.attn_norm.forward(backend, &x)?;
            if dbg_layer == Some(i) {
                dump("attn_norm_last", &h)?;
            }
            let normed_cap = if capture_split { Some(h.clone()) } else { None };
            if std::env::var("INFER_LLM_DEBUG").is_ok() && i == 0 {
                let hv = backend.to_cpu_f32(&h)?;
                eprintln!("INFER_DEBUG norm[0,:8]={:?}", &hv[..8]);
            }
            let h = Self::rope_and_attn(
                &self.cfg,
                backend,
                &h,
                &layer.attn,
                &mut self.caches[i],
                pos,
                t,
                mrope,
                true,
                None,
                mask.as_ref(),
            )?;
            x = backend_add(backend, &x, &h)?;
            if dbg_layer == Some(i) {
                dump("after_attn_last", &x)?;
            }
            if prof {
                // PROF — GPU-время: синхронизация перед замером (без неё
                // счётчик показывал только CPU-кодирование батча).
                backend.to_cpu_f32(&x.view_restricted(vec![1]))?;
            }
            let after_attn_cap = if capture_split { Some(x.clone()) } else { None };
            if std::env::var("INFER_LLM_DEBUG").is_ok() && i == 0 {
                let xv = backend.to_cpu_f32(&x)?;
                let first = xv.len() - t * self.cfg.dim;
                eprintln!(
                    "INFER_DEBUG t={t} after_attn_layer0[0,:8]={:?}",
                    &xv[first..first + 8]
                );
                eprintln!(
                    "INFER_DEBUG t={t} after_attn_layer0[-1,:8]={:?}",
                    &xv[xv.len() - self.cfg.dim..xv.len() - self.cfg.dim + 8]
                );
            }
            if prof {
                prof_attn += t0.elapsed().as_secs_f64();
            }
            if std::env::var("OMNI_REF").is_ok() && i == 0 {
                let xv = backend.to_cpu_f32(&x)?;
                let last = xv.len() - self.cfg.dim;
                eprintln!(
                    "OMNI_REF after_attn_layer0[-1,:8]={:?}",
                    &xv[last..last + 8]
                );
            }
            let t1 = std::time::Instant::now();
            let h = layer.ffn_norm.forward(backend, &x)?;
            if dbg_layer == Some(i) {
                dump("ffn_norm_last", &h)?;
            }
            let f = layer.ffn.forward(backend, &h)?;
            x = backend_add(backend, &x, &f)?;
            if dbg_layer == Some(i) {
                dump("after_ffn_last", &x)?;
            }
            if prof {
                backend.to_cpu_f32(&x.view_restricted(vec![1]))?;
                prof_ffn += t1.elapsed().as_secs_f64();
            }
            if std::env::var("OMNI_REF").is_ok() && i == 0 {
                let xv = backend.to_cpu_f32(&x)?;
                let last = xv.len() - self.cfg.dim;
                eprintln!("OMNI_REF after_ffn_layer0[-1,:8]={:?}", &xv[last..last + 8]);
            }
            // deepstack (Qwen3-VL): после слоя il < N к скрытым состояниям
            // image-позиций добавляется блок il (HF _deepstack_process:
            // hidden[visual_pos] += ds[layer]; llama.cpp qwen3vl.cpp: cur +=
            // view t_inp_embd — per-token компоненты [main|ds0|ds1|ds2], для
            // текстовых токенов нулевые). Блоки выровнены по токен-позициям
            // в prefill_with_vision (нули вне image-строк) — полное сложение.
            // Старый вариант `x[t] += embd_in[t + il + 1]` сдвигал на il+1
            // ТОКЕН эмбеддингов текста — не deepstack-фичи (ошибка).
            if mrope.is_some()
                && std::env::var("Q3_NO_DS").is_err()
                && let Some(n_ds) = self.cfg.n_deepstack
                && i < n_ds
                && let Some(ds) = deepstack.and_then(|d| d.get(i))
            {
                x = backend.deepstack(&x, ds, 0)?;
            }
            // Фичи для DFlash-инжекта = ВЫХОД extract-слоя (z-lab model.py:
            // hidden_states[layer_id+1]; fc обучен на выходах слоёв).
            if extract_li < extract_layers.len() && extract_layers[extract_li] == i {
                extract_out.push(x.clone());
                extract_li += 1;
            }
            if capture_split {
                *split_out = Some((
                    normed_cap.expect("split: normed"),
                    after_attn_cap.expect("split: after_attn"),
                    x.clone(),
                ));
                break;
            }
        }
        if prof && t > 1 {
            eprintln!(
                "PROF layers={} t={}: attn {:.1}ms ffn {:.1}ms (per-layer {:.2}/{:.2}ms)",
                self.layers.len(),
                t,
                prof_attn * 1e3,
                prof_ffn * 1e3,
                prof_attn * 1e3 / self.layers.len() as f64,
                prof_ffn * 1e3 / self.layers.len() as f64
            );
        }
        // PP (7.5): нормирует ТОЛЬКО последняя стадия. Незавершённая стадия
        // обязана вернуть сырой residual-поток: следующая подаёт его в свой
        // первый attn_norm, и out_norm здесь молча подменял вход (0.48
        // max-diff в split-vs-full — сравнивался нормированный выход стадии
        // с сырым входом следующего слоя полного прогона).
        if norm_out {
            let h = self.out_norm.forward(backend, &x)?;
            Ok(h)
        } else {
            Ok(x)
        }
    }

    /// Общий путь слоёв после эмбеддинга (текст или vision-текст).
    /// `deepstack` — выровненные deepstack-блоки (только vision-путь).
    fn forward_layers(
        &mut self,
        backend: &dyn Backend,
        x: Tensor,
        t: usize,
        mrope: Option<&[u32]>,
        deepstack: Option<&[Tensor]>,
    ) -> Result<Tensor, BackendError> {
        let h = self.forward_layers_hidden(backend, x, t, mrope, None, deepstack)?;
        self.lm_head(backend, &h)
    }

    /// Скрытые состояния после всех слоёв (без lm_head) — для драфтеров.
    pub fn forward_hidden(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        backend.begin_batch()?;
        let r = (|| {
            let t = ids.len();
            let x = self.embed.forward(backend, ids, t)?;
            let h = self.forward_layers_hidden(backend, x, t, None, None, None)?;
            Ok(h)
        })();
        backend.end_batch()?;
        r
    }

    /// Скрытые после указанных слоёв (для DFlash-инжекта, Ф2.4): h_i — выход
    /// слоя i (attn+ffn+residual, БЕЗ out_norm), по порядку `layers`.
    /// Кэши пополняются как при обычном префилле.
    /// Отладка NaN (6.4b): слой `li` — вернуть (после attn+residual,
    /// после ffn+residual) для поиска оператора, порождающего NaN.
    pub fn debug_layer_split(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        li: usize,
    ) -> Result<(Tensor, Tensor, Tensor), BackendError> {
        backend.begin_batch()?;
        let r = (|| {
            let t = ids.len();
            let x = self.embed.forward(backend, ids, t)?;
            let mut split = None;
            let mut extract = Vec::new();
            let _ = self.forward_layers_inner(
                backend,
                x,
                t,
                None,
                None,
                0,
                None,
                false,
                &[],
                &mut extract,
                Some(li),
                &mut split,
            )?;
            split.ok_or_else(|| BackendError::Shape("layer out of range".into()))
        })();
        backend.end_batch()?;
        r
    }

    pub fn forward_extract(
        &mut self,
        backend: &dyn Backend,
        ids: &[u32],
        layers: &[usize],
    ) -> Result<Vec<Tensor>, BackendError> {
        backend.begin_batch()?;
        let r = (|| {
            let t = ids.len();
            let mut x = self.embed.forward(backend, ids, t)?;
            let mut out = Vec::with_capacity(layers.len());
            let mut li = 0usize;
            // N (iter-10): one causal mask per forward (see the other loops).
            // N (plan 1.6): roll the window BEFORE the current token's rope
            // and the mask — the compact resets the absolute positions, and
            // the current token must be roped at its NEW position (the
            // update-time roll would rope it at the pre-roll position).
            if self.roll_windows_if_needed(backend, t)? {
                self.pos_rope = self.caches[0].pos;
            }
            let mask = if t > 1 {
                Some(crate::nn::build_causal_mask(
                    backend,
                    t,
                    self.caches[0].pos + t,
                    self.pos_rope,
                    self.cfg.swa_window,
                )?)
            } else {
                None
            };
            for (i, layer) in self.layers.iter().enumerate() {
                // фичи для DFlash-инжекта = ВХОД extract-слоя (llama.cpp
                // llama_get_embeddings_layer_inp: выход предыдущего слоя)
                if li < layers.len() && layers[li] == i {
                    out.push(x.clone());
                    li += 1;
                }
                let h = layer.attn_norm.forward(backend, &x)?;
                let h = Self::rope_and_attn(
                    &self.cfg,
                    backend,
                    &h,
                    &layer.attn,
                    &mut self.caches[i],
                    self.pos_rope,
                    t,
                    None,
                    true,
                    None,
                    mask.as_ref(),
                )?;
                x = backend_add(backend, &x, &h)?;
                let h = layer.ffn_norm.forward(backend, &x)?;
                let f = layer.ffn.forward(backend, &h)?;
                x = backend_add(backend, &x, &f)?;
            }
            Ok(out)
        })();
        backend.end_batch()?;
        r
    }

    /// Decode: один токен → logits [1, 1, V]; KV-кэш растёт.
    /// Вероятность токена в softmax-распределении строки.
    // Эталон «чистого softmax» в тестах rejection-sampling (модуль metal):
    // cfg как у единственных вызывающих, чтобы под cpu-сборкой не был мёртвым.
    #[cfg(all(test, feature = "metal"))]
    fn softmax_prob(row: &[f32], tok: u32) -> f32 {
        let max = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for &l in row {
            sum += (l - max).exp();
        }
        ((row[tok as usize] - max).exp()) / sum
    }

    /// Равномерное U(0,1) — общий LCG-примитив проекта
    /// ([`crate::inference::sampling::next_unit_f32`]); локальная копия формулы
    /// раньше возвращала только [0, 0.25) и искажала rejection-sampling.
    fn uniform01(rng: &mut Option<u64>) -> f32 {
        crate::inference::sampling::next_unit_f32(rng)
    }

    /// Спекулятивный decode (Ф2.1 каркас): батч-верификация draft одним
    /// forward на [id, draft...], честное rejection-sampling, KV-откат
    /// непринятого хвоста. `draft_probs` — вероятности драфтера q_i.
    /// `extract_layers` — собрать скрытые этих слоёв (DFlash-инжект Ф2.4;
    /// пустой — без сбора).
    ///
    /// Верификация draft[i] — по распределению на позиции ПЕРЕД ним (row i:
    /// row 0 — после id, row k — после draft[k-1]); при отклонении пересэмпл
    /// из той же строки. Возвращаемые логиты — row accepted_len-1: строка,
    /// соответствующая состоянию кэша после отката (при полном принятии —
    /// последняя, продолжение).
    pub fn decode_spec(
        &mut self,
        backend: &dyn Backend,
        id: u32,
        draft: &[u32],
        draft_probs: &[f32],
        rng: &mut Option<u64>,
        extract_layers: &[usize],
        // `greedy` — режим temperature<=0: верификация по ARGMAX (как в
        // llama.cpp), а не rejection-sampling. Иначе спекулятивный путь
        // сэмплировал бы из распределения, а обычный decode брал argmax —
        // тексты спек- и жадной генерации расходились (наблюдалось на сервисе).
        greedy: bool,
        // Для верификации: та же история и тот же каскад сэмплирования
        // (`sp`), что у обычного decode — жадный argmax со штрафом и
        // сэмплирующая p из модифицированного распределения. Расхождение
        // каскадов ломает лосслессность (ревью Ф2.9).
        hist: &[u32],
        sp: &crate::inference::sampling::SamplingParams,
    ) -> Result<SpecOutcome, BackendError> {
        if draft.len() != draft_probs.len() {
            return Err(BackendError::Shape(format!(
                "decode_spec: черновиков {} != вероятностей {}",
                draft.len(),
                draft_probs.len()
            )));
        }
        let prof = std::env::var("LLM_SPEC_PROF").is_ok();
        let tp = std::time::Instant::now();
        let mut ids = Vec::with_capacity(1 + draft.len());
        ids.push(id);
        ids.extend_from_slice(draft);
        // 1. ОДИН forward: кэш пополняется всеми (1+γ) токенами.
        let (logits, extract) = self.prefill_extract(backend, &ids, extract_layers)?; // [1, T, V]
        let t_fwd = tp.elapsed().as_secs_f64();
        let tv = std::time::Instant::now();
        let v = logits.shape()[2];
        // Жадная проверка без штрафа за повторы (обычный режим сервиса):
        // argmax строк считается на GPU, строка [1+γ, V] на хост не едет.
        // INFER_SPEC_CPU=1 — прежний путь через хост (сверка/замеры).
        let gpu_greedy =
            greedy && sp.repetition_penalty == 1.0 && std::env::var("INFER_SPEC_CPU").is_err();
        let mut ld = Vec::new();
        let (accepted, accepted_len, n_verified) = if gpu_greedy {
            let (am, _lse) = backend.argmax_rows(&logits, None)?;
            verify_greedy_by_argmax(id, draft, &am)
        } else {
            ld = backend.to_cpu_f32(&logits)?;
            verify_draft(&ld, v, id, draft, draft_probs, rng, greedy, hist, sp)
        };
        let t_dl = tv.elapsed().as_secs_f64();
        // 3. KV-откат непринятого хвоста: остаются prefill-база + id + принятые.
        if accepted_len < ids.len() {
            let base = self.caches[0].pos - ids.len();
            for c in &mut self.caches {
                c.truncate(base + accepted_len);
            }
            self.pos_rope = base + accepted_len;
        }
        // Логиты позиции accepted_len-1 — СООТВЕТСТВУЮТ откаченному кэшу
        // (распределение после последнего принятого токена; при полном
        // принятии — последняя строка, продолжение после всех draft).
        // При жадном пути — срез окна на GPU (без обмена с хостом).
        let row_idx = accepted_len - 1;
        let logits = if gpu_greedy {
            let rows = logits.numel() / v;
            backend.row_view(&logits, rows, v, row_idx)?
        } else {
            let row = &ld[row_idx * v..(row_idx + 1) * v];
            backend.from_cpu_f32(row, vec![1, 1, v])?
        };
        let n_draft_accepted = accepted_len.saturating_sub(1);
        if prof {
            self.spec_prof.0 += t_fwd;
            self.spec_prof.1 += t_dl;
            self.spec_prof.2 += 1;
            if self.spec_prof.2.is_multiple_of(16)
                || std::env::var("LLM_SPEC_PROF").ok().as_deref() == Some("2")
            {
                eprintln!(
                    "QWEN3_SPEC_PROF окон {}: forward {:.1} мс/окно · скачивание логитов {:.1} мс/окно",
                    self.spec_prof.2,
                    self.spec_prof.0 * 1e3 / self.spec_prof.2 as f64,
                    self.spec_prof.1 * 1e3 / self.spec_prof.2 as f64,
                );
            }
        }
        Ok(SpecOutcome {
            accepted,
            logits,
            extract,
            n_draft_accepted,
            n_draft_verified: n_verified,
        })
    }

    pub fn decode(&mut self, backend: &dyn Backend, id: u32) -> Result<Tensor, BackendError> {
        // Все ~290 кернелов шага — в ОДИН command buffer (1 commit+wait
        // вместо 290 синхронных dispatch — decode был в ~70× медленнее
        // bandwidth-потолка из-за per-op sync).
        backend.begin_batch()?;
        let r = (|| {
            let x = self.embed.forward(backend, &[id], 1)?;
            let logits = self.forward_layers(backend, x, 1, None, None)?;
            self.pos_rope += 1;
            Ok(logits)
        })();
        backend.end_batch()?;
        r
    }

    /// Сброс KV-кэшей (новый контекст).
    pub fn reset_cache(&mut self, backend: &dyn Backend) -> Result<(), BackendError> {
        for c in &mut self.caches {
            c.reset();
            c.shrink_to_init(backend)?;
        }
        self.pos_rope = 0;
        Ok(())
    }

    /// Стандартный rotate-half RoPE (HF) на CPU-хелпере + Attention с
    /// identity-таблицами. `mrope` — per-token M-RoPE позиции (t,h,w,e на
    /// токен, len = t*4): картинка Qwen3-VL видит ВСЮ себя (все t равны),
    /// текст после картинки — каузально по t. `causal` — false для диффузии
    /// DFlash (кэш и draft-токены видят друг друга, маски нет).
    /// `cache_at` — запись k/v в кэш на АБСОЛЮТНУЮ позицию (DFlash: кэш
    /// индексирован позициями токенов); None — append (cache.pos).
    pub fn rope_and_attn(
        cfg: &Qwen3Config,
        backend: &dyn Backend,
        h: &Tensor,
        attn: &Attention,
        cache: &mut KvCache,
        pos: usize,
        t: usize,
        mrope: Option<&[u32]>,
        _causal: bool,
        cache_at: Option<usize>,
        // N (iter-10): the causal/mrope mask is IDENTICAL for every layer
        // (each layer's cache.pos equals the same value at its own update),
        // so the caller builds it ONCE per forward — the old per-layer build
        // re-filled and re-uploaded the same mask 36× (a 2048-token prefill
        // = 36 × 16 MB H2D).
        mask: Option<&Tensor>,
    ) -> Result<Tensor, BackendError> {
        // q/k из h через Attention — но Attention применяет interleaved-RoPE
        // сам. Делаем pre-rotation стандартным RoPE и передаём identity-таблицы:
        // для этого раскладываем h на q/k/v, поворачиваем q/k, собираем обратно
        // и отдаём Attention'у с no-op rope.
        let (b, tq, _d) = (h.shape()[0], h.shape()[1], h.shape()[2]);
        let q_size = attn.n_heads * attn.head_dim;
        let kv_size = attn.n_kv_heads * attn.head_dim;
        // Раздельные проекции в родных квантах (OLMoE q/k Q4_K + v Q6_K):
        // три gemm_nt в отдельные выходы — побитово как три ggml_mul_mat
        // эталона; склеенный F32-tensor округлял бы иначе.
        let qkv_parts = if let Some([wq, wk, wv]) = &attn.wqkv_split {
            let x2 = h.view(vec![b * tq, _d]);
            let yq = backend.zeros(vec![b * tq, q_size])?;
            let yk = backend.zeros(vec![b * tq, kv_size])?;
            let yv = backend.zeros(vec![b * tq, kv_size])?;
            backend.gemm_nt(&x2, wq, &yq)?;
            backend.gemm_nt(&x2, wk, &yk)?;
            backend.gemm_nt(&x2, wv, &yv)?;
            Some((
                yq.view(vec![b, tq, q_size]),
                yk.view(vec![b, tq, kv_size]),
                yv.view(vec![b, tq, kv_size]),
            ))
        } else {
            None
        };
        let qkv = if qkv_parts.is_some() {
            None
        } else {
            let qkv = Linear {
                w: attn.wqkv.clone().expect("wqkv или wqkv_split"),
                b: None,
            }
            .forward(backend, h)?;
            let qkv = if let Some(bias) = &attn.qkv_bias {
                // Qwen2.5-Omni thinker: q/k/v проекции с bias (fused [3D']).
                if cfg!(debug_assertions) && std::env::var("OMNI_REF").is_ok() {
                    let bv = backend.to_cpu_f32(bias)?;
                    eprintln!("OMNI_REF our_q_bias[:8]={:?}", &bv[..8.min(bv.len())]);
                    let qv = backend.to_cpu_f32(&qkv)?;
                    eprintln!("OMNI_REF qkv_before_bias[:8]={:?}", &qv[..8.min(qv.len())]);
                }
                backend.add_bias(&qkv, bias, &qkv)?;
                if cfg!(debug_assertions) && std::env::var("OMNI_REF").is_ok() {
                    let qv = backend.to_cpu_f32(&qkv)?;
                    let qs = q_size + 2 * kv_size;
                    let last = qv.len() - qs;
                    eprintln!("OMNI_REF qkv_after[-1,:8]={:?}", &qv[last..last + 8]);
                }
                qkv
            } else {
                if cfg!(debug_assertions) && std::env::var("OMNI_REF").is_ok() {
                    eprintln!("OMNI_REF qkv_bias=None!!!");
                }
                qkv
            };
            Some(qkv)
        };
        let prof_attn = std::env::var("LLM_PROF_ATTN").is_ok();
        let sync = |x: &Tensor| -> Result<f64, BackendError> {
            if prof_attn {
                // q бывает half (f16-KV): синхронизация — через чтение f16
                let v = x.view_restricted(vec![1]);
                if backend.to_cpu_f32(&v).is_err() {
                    backend.to_cpu_f16(&v)?;
                }
            }
            Ok(0.0)
        };
        let tp0 = std::time::Instant::now();
        if let Some(qkv) = &qkv {
            sync(qkv)?;
        }
        let t_qkv = tp0.elapsed().as_secs_f64();
        // Decode/prefill без картинок, с QK-norm и f32-KV: разбор qkv, norm+RoPE
        // q/k и запись k/v в кэш — ОДНИМ кернелом (было 7 на слой: slice ×3,
        // norm/rope ×2, kv_update ×2 — у малых моделей мелкие кернелы
        // стоили больше матвеков). Прочие случаи (M-RoPE, DFlash cache_at,
        // модели без QK-norm, f16/q8-KV) — прежним путём.
        // f16-хранилище обслуживается тем же fused-путём (qkv_norm_rope_kv
        // сам выбирает кернел по типу k-буфера и пишет q в half).
        // OLMoE: QK-норма по ВСЕЙ проекции (qk_norm_whole_eps) — fused-кернел
        // умеет только пер-головную норму, поэтому такие модели идут общим путём.
        let fused = cache_at.is_none()
            && mrope.is_none()
            && cfg.mrope_sections.is_none()
            && attn.qk_norm_whole_eps.is_none()
            && qkv_parts.is_none()
            && (cache.is_f32() || cache.is_f16())
            && std::env::var("INFER_QKV_UNFUSED").is_err();
        let (q, t_norm, t_upd_d) =
            if let (true, Some(qn), Some(kn)) = (fused, &attn.q_norm, &attn.k_norm) {
                let t_upd = std::time::Instant::now();
                let pos_kv = cache.begin_append(backend, tq)?;
                // Borrow the cache buffers: a Tensor clone of CUDA f16/q8/bf16
                // storage is a deep copy (CudaSlice::clone), and the fused
                // kernel would write into that copy while the real KV stayed
                // zero (the CUDA f16-KV degeneracy).
                let q = backend.qkv_norm_rope_kv(
                    qkv.as_ref().expect("fused ⇒ qkv есть"),
                    qn,
                    kn,
                    cache.k_ref(),
                    cache.v_ref(),
                    attn.n_heads,
                    attn.n_kv_heads,
                    attn.head_dim,
                    pos,
                    pos_kv,
                    cfg.rope_theta,
                    1e-6,
                    cfg.rope_yarn.as_ref(),
                )?;
                cache.advance(tq);
                sync(&q)?;
                (
                    q,
                    tp0.elapsed().as_secs_f64(),
                    t_upd.elapsed().as_secs_f64(),
                )
            } else {
                let (q, k, v) = match qkv_parts {
                    Some(parts) => parts,
                    None => (
                        crate::nn::slice_last(
                            backend,
                            qkv.as_ref().expect("qkv или parts"),
                            q_size,
                            0,
                        )?,
                        crate::nn::slice_last(
                            backend,
                            qkv.as_ref().expect("qkv или parts"),
                            kv_size,
                            q_size,
                        )?,
                        crate::nn::slice_last(
                            backend,
                            qkv.as_ref().expect("qkv или parts"),
                            kv_size,
                            q_size + kv_size,
                        )?,
                    ),
                };
                if cfg!(debug_assertions) && std::env::var("INFER_LLM_DEBUG").is_ok() {
                    for (tag, t) in [("q", &q), ("k", &k), ("v", &v)] {
                        let tv = backend.to_cpu_f32(t)?;
                        eprintln!("INFER_DEBUG {tag}_slice[:8]={:?}", &tv[..8.min(tv.len())]);
                    }
                }
                if cfg!(debug_assertions) && std::env::var("OMNI_REF").is_ok() {
                    let qv = backend.to_cpu_f32(&q)?;
                    let kvv = backend.to_cpu_f32(&k)?;
                    let hv = backend.to_cpu_f32(h)?;
                    let t = tq;
                    eprintln!(
                        "OMNI_REF our_ln[-1,:8]={:?}",
                        &hv[(t - 1) * q_size..(t - 1) * q_size + 8]
                    );
                    eprintln!(
                        "OMNI_REF our_q0[-1,:8]={:?}",
                        &qv[(t - 1) * q_size..(t - 1) * q_size + 8]
                    );
                    eprintln!(
                        "OMNI_REF our_k0[-1,:8]={:?}",
                        &kvv[(t - 1) * kv_size..(t - 1) * kv_size + 8]
                    );
                }
                // НОРМАЛИЗАЦИЯ — ТОЛЬКО ОДНА, В ВЕТКАХ НИЖЕ. Раньше здесь стоял
                // пред-норм qk_norm, а затем fused rmsnorm_head_rope / qk_norm_pub
                // нормировали q/k ВТОРОЙ раз: 2× норм на реальном GGUF (Qwen3
                // 0.6B/8B) давал вырожденный вывод (повтор «|وووو…»). Ветки
                // сами нормируют: else — rmsnorm_head_rope, mrope — qk_norm_pub.
                let (q, k) = if let Some(mrope) = mrope {
                    let q = qk_norm_pub(backend, &q, attn.q_norm.as_ref(), attn.n_heads, 1e-6)?;
                    let k = qk_norm_pub(backend, &k, attn.k_norm.as_ref(), attn.n_kv_heads, 1e-6)?;
                    let sects = cfg.mrope_sections.expect("mrope без sections");
                    (
                        backend.rope_mrope(&q, mrope, attn.head_dim, cfg.rope_theta, sects)?,
                        backend.rope_mrope(&k, mrope, attn.head_dim, cfg.rope_theta, sects)?,
                    )
                } else if let Some(sects) = cfg.mrope_sections {
                    let q = qk_norm_pub(backend, &q, attn.q_norm.as_ref(), attn.n_heads, 1e-6)?;
                    let k = qk_norm_pub(backend, &k, attn.k_norm.as_ref(), attn.n_kv_heads, 1e-6)?;
                    (
                        backend.rope_mrope_text(&q, pos, attn.head_dim, cfg.rope_theta, sects)?,
                        backend.rope_mrope_text(&k, pos, attn.head_dim, cfg.rope_theta, sects)?,
                    )
                } else {
                    // OLMoE: QK-норма по ВСЕЙ проекции (вес длиной n_embd) —
                    // пер-головный fused-кернел тут неприменим: нормируем строку
                    // целиком (как llama.cpp olmoe.cpp build_norm ДО reshape в
                    // головы), затем стандартный RoPE.
                    let norm_rope =
                        |x: &Tensor, w: &Tensor, heads: usize| -> Result<Tensor, BackendError> {
                            match attn.qk_norm_whole_eps {
                                Some(eps) => {
                                    let y = backend.zeros(x.shape().to_vec())?;
                                    backend.rmsnorm(x, w, &y, eps)?;
                                    rope_standard(
                                        backend,
                                        &y,
                                        pos,
                                        t,
                                        attn.head_dim,
                                        cfg.rope_theta,
                                        cfg.rope_yarn.as_ref(),
                                    )
                                }
                                // fused qk_norm+rope (Ф8): 2 кернела на слой вместо 4;
                                // дефолт (CPU/CUDA) — два шага
                                None => backend.rmsnorm_head_rope(
                                    x,
                                    w,
                                    pos,
                                    attn.head_dim,
                                    cfg.rope_theta,
                                    heads,
                                    1e-6,
                                    cfg.rope_yarn.as_ref(),
                                ),
                            }
                        };
                    let q = match &attn.q_norm {
                        Some(w) => {
                            let q = norm_rope(&q, w, attn.n_heads)?;
                            if cfg!(debug_assertions) && std::env::var("INFER_LLM_DEBUG").is_ok() {
                                let qv = backend.to_cpu_f32(&q)?;
                                eprintln!("INFER_DEBUG q0_normed[:8]={:?}", &qv[..8.min(qv.len())]);
                            }
                            q
                        }
                        None => rope_standard(
                            backend,
                            &q,
                            pos,
                            t,
                            attn.head_dim,
                            cfg.rope_theta,
                            cfg.rope_yarn.as_ref(),
                        )?,
                    };
                    let k = match &attn.k_norm {
                        Some(w) => norm_rope(&k, w, attn.n_kv_heads)?,
                        None => rope_standard(
                            backend,
                            &k,
                            pos,
                            t,
                            attn.head_dim,
                            cfg.rope_theta,
                            cfg.rope_yarn.as_ref(),
                        )?,
                    };
                    (q, k)
                };
                sync(&k)?;
                let t_norm = tp0.elapsed().as_secs_f64();
                // attention напрямую через attn_ar (q/k уже повёрнуты стандартным RoPE)
                // q/k/v 3D [1, T, D]; attn_ar сам разложит по головам
                let t_upd = std::time::Instant::now();
                match cache_at {
                    Some(at) => cache.update_at(backend, &k, &v, at)?,
                    None => cache.update(backend, &k, &v)?,
                }
                let t_upd_d = t_upd.elapsed().as_secs_f64();
                (q, t_norm, t_upd_d)
            };
        // N (iter-10): mask passed in from the caller (built once per
        // forward); the `causal`/`mrope` arguments are kept for the call
        // sites' None-vs-Some decision, but the build itself moved out.
        let mask = mask.cloned();
        let ck = cache.view();
        let cv = cache.view_v();
        let attn_out = backend.zeros(vec![b, tq, q_size])?;
        let t_at = std::time::Instant::now();
        backend.attn_ar(
            &q,
            &ck,
            &cv,
            mask.as_ref(),
            &attn_out,
            attn.n_heads,
            attn.n_kv_heads,
            attn.head_dim,
        )?;
        if cfg!(debug_assertions) && std::env::var("LLM_BENCH").is_ok() && tq == 1 {
            eprintln!(
                "  attn_ar {:.2}ms kv_update {:.2}ms",
                t_at.elapsed().as_secs_f64() * 1e3,
                t_upd_d * 1e3
            );
        }

        sync(&attn_out)?;
        let t_attn = tp0.elapsed().as_secs_f64();
        let out = Linear {
            w: attn.wo.clone(),
            b: None,
        }
        .forward(backend, &attn_out)?;
        if prof_attn {
            sync(&out)?;
            let t_all = tp0.elapsed().as_secs_f64();
            eprintln!(
                "ATTN t={tq} qkv {:.2} slice+norm/rope {:.2} kv+attn {:.2} wo {:.2} мс",
                t_qkv * 1e3,
                (t_norm - t_qkv) * 1e3,
                (t_attn - t_norm) * 1e3,
                (t_all - t_attn) * 1e3
            );
        }
        Ok(out)
    }
}

/// Проверка черновиков спек-шага по логитам верификационного forward'а
/// `ld` ([1+γ, V] построчно: строка i — распределение ПЕРЕД draft[i]).
/// Возвращает (accepted, accepted_len, n_verified): accepted[0] — ЯКОРЬ `id`
/// (контракт SpecOutcome: generate стримит accepted[1..]; раньше пушились
/// только черновики, и первый принятый черновик окна терялся в выводе —
/// «the capital France..» вместо «the capital of France.»), далее принятые
/// черновики и, при отказе, пересэмпл. Общая для всех архитектур.
#[allow(clippy::too_many_arguments)]
pub(crate) fn verify_draft(
    ld: &[f32],
    v: usize,
    id: u32,
    draft: &[u32],
    draft_probs: &[f32],
    rng: &mut Option<u64>,
    greedy: bool,
    hist: &[u32],
    sp: &crate::inference::sampling::SamplingParams,
) -> (Vec<u32>, usize, usize) {
    let mut accepted: Vec<u32> = vec![id];
    let mut accepted_len = 1usize;
    let mut n_verified = 0usize;
    for i in 0..draft.len() {
        let row = &ld[i * v..(i + 1) * v];
        // Эффективная история для позиции i: история петли (она уже
        // включает якорь — его туда положила генерация) + принятые в этом
        // окне токены (штраф — по множеству уникальных токенов, так что
        // повтор якоря в срезе не удваивает его).
        let mut h = Vec::with_capacity(hist.len() + accepted.len());
        h.extend_from_slice(hist);
        h.extend_from_slice(&accepted);
        // Сэмплирующая ветка: p — ИЗ МОДИФИЦИРОВАННОГО распределения цели
        // (штраф → температура → top-k/top-p/min-p, ренормировка) — того же,
        // из которого `sample_next` сэмплирует обычный путь. Сырой softmax
        // T=1 (прежний softmax_prob) сходился к другой выборке — спек при
        // temperature>0 не был лосслесс (ревью Ф2.9).
        let probs = if greedy {
            Vec::new()
        } else {
            crate::inference::sampling::modified_probs(row, sp, &h)
        };
        let take_draft = if greedy {
            // temperature <= 0: цель — детерминированный argmax СО ШТРАФОМ.
            crate::inference::sampling::greedy_next(row, &h, sp.repetition_penalty) == draft[i]
        } else {
            // Rejection-sampling: draft[i] принимается с вероятностью
            // min(1, p/q). Скалярная q честна ТОЛЬКО как дельта (1.0):
            // остаток (p−q)⁺ требует всей раскладки q, а её в интерфейсе
            // нет; дельта-интерпретация (принять с вероятностью p(x),
            // отказ — из (p−δ_x)⁺) лосслессна при ЛЮБОМ поведении драфтера
            // (сверка-семантика оракула sample_and_accept_n).
            let p = probs.get(draft[i] as usize).copied().unwrap_or(0.0);
            let q = draft_probs[i];
            let u = Qwen3Model::uniform01(rng);
            q <= 0.0 || u * q <= p
        };
        if take_draft {
            accepted.push(draft[i]);
            accepted_len += 1;
            n_verified += 1;
        } else {
            accepted.push(if greedy {
                // Отказ в жадном режиме: argmax цели СО ШТРАФОМ (пересэмпл не
                // нужен — распределение вырождено).
                crate::inference::sampling::greedy_next(row, &h, sp.repetition_penalty)
            } else {
                crate::inference::sampling::sample_residual(&probs, draft[i], draft_probs[i], rng)
            });
            break;
        }
    }
    (accepted, accepted_len, n_verified)
}

/// Жадная верификация по строкам, посчитанным на GPU
/// ([`crate::backend::Backend::argmax_rows`]): черновик принимается, если он
/// равен argmax своей строки; при отказе пересэмпл — тот же argmax (жадное
/// распределение вырождено). Применимо только при `repeat_penalty == 1.0` —
/// иначе нужен штраф за повторы, зависящий от накопленной истории
/// (см. [`verify_draft`]).
pub(crate) fn verify_greedy_by_argmax(
    id: u32,
    draft: &[u32],
    argmax: &[u32],
) -> (Vec<u32>, usize, usize) {
    debug_assert!(argmax.len() >= draft.len());
    let mut accepted: Vec<u32> = vec![id];
    let mut n_verified = 0usize;
    for (i, &d) in draft.iter().enumerate() {
        if argmax[i] == d {
            accepted.push(d);
            n_verified += 1;
        } else {
            accepted.push(argmax[i]);
            break;
        }
    }
    // Контракт verify_draft: accepted_len — якорь + ПРИНЯТЫЕ черновики.
    // Пересэмпл при отказе в кэш верификации не входит (он — первый токен
    // следующего окна), хотя и лежит последним в `accepted`.
    let accepted_len = 1 + n_verified;
    (accepted, accepted_len, n_verified)
}

/// QK-norm: per-head RMSNorm (w [dim], применяется по hd каждой головы).
pub fn qk_norm_pub(
    backend: &dyn Backend,
    x: &Tensor,
    w: Option<&Tensor>,
    heads: usize,
    eps: f32,
) -> Result<Tensor, BackendError> {
    let y = backend.zeros(x.shape().to_vec())?;
    match w {
        Some(w) => backend.rmsnorm_head(x, w, &y, heads, eps)?,
        None => return Ok(x.clone()),
    }
    Ok(y)
}

/// M-RoPE attention mask: каузальность по t-позициям (секция 0). Токены
/// картинки имеют равные t → видят всю картинку; текст после картинки
/// (t больше) видит всё до себя. tkv — размер кэша (cache.pos, ПОСЛЕ
/// записи текущих токенов); `tq` последних слотов — текущие токены,
/// их t-значения — pos4d. Слоты ДО них (прошлые ходы, j < tkv - tq) —
/// старый контекст: их сохранённые t недоступны, поэтому безопасный
/// фолбэк — считать их текстом (t = 0, секция 0): 0 ≤ ti для любых
/// текущих ti → старые слоты видны всем текущим токенам (каузальность
/// по порядку следования сохраняется).
fn build_mrope_mask(
    backend: &dyn Backend,
    tq: usize,
    tkv: usize,
    pos4d: &[u32],
) -> Result<Tensor, BackendError> {
    let cache_start = tkv.saturating_sub(tq); // слот первого текущего токена
    let mut data = vec![0.0f32; tq * tkv];
    for i in 0..tq {
        let ti = pos4d[i * 4];
        for j in 0..tkv {
            // j-й слот кэша: текущий токен — свой t из pos4d; старый — 0.
            let tj = if j >= cache_start {
                pos4d[(j - cache_start) * 4]
            } else {
                0
            };
            if tj > ti {
                data[i * tkv + j] = f32::NEG_INFINITY;
            }
        }
    }
    backend.from_cpu_f32(&data, vec![1, tq, tkv])
}

/// Загрузка GEMM-весов: f16 на бэкендах с поддержкой (Metal — вдвое меньше
/// VRAM), f32-фоллбэк (CPU-референс).
pub(crate) fn upload_w(
    backend: &dyn Backend,
    data: &[f32],
    shape: Vec<usize>,
) -> Result<Tensor, BackendError> {
    if backend.supports_f16_weights() {
        let n: usize = shape.iter().product();
        if n != data.len() {
            return Err(BackendError::Shape(format!(
                "upload_w: numel mismatch shape={shape:?} data={}",
                data.len()
            )));
        }
        let f16: Vec<half::f16> = data.iter().map(|&x| half::f16::from_f32(x)).collect();
        backend.from_cpu_f16(&f16, shape)
    } else {
        backend.from_cpu_f32(data, shape)
    }
}

/// Стандартный rotate-half RoPE (HF/Qwen3) через backend-оп
/// (Metal — кернел rope_std_f32; CPU — референс-вычисление).
/// `yarn` — коррекция скалирования (см. [`crate::rope`]); None — старый путь.
pub fn rope_standard(
    backend: &dyn Backend,
    x: &Tensor,
    pos: usize,
    t: usize,
    hd: usize,
    theta: f32,
    yarn: Option<&crate::rope::RopeYarn>,
) -> Result<Tensor, BackendError> {
    let _ = t;
    backend.rope_standard(x, pos, hd, theta, yarn)
}

/// FFN (Qwen3-VL llama.cpp build_ffn, LLM_FFN_SILU + LLM_FFN_PAR):
/// silu применяется к GATE-проекции, up остаётся линейным:
///   gm = silu(x @ ffn_gate) * (x @ ffn_up) → down.
/// В GGUF Qwen3-VL ffn_gate/ffn_up лежат именно в этом порядке
/// (проверено: python-эталон совпал с llama.cpp при silu(gate)*up, corr 1.0).
pub fn ffn_forward(
    backend: &dyn Backend,
    x: &Tensor,
    ffn: &SwiGLU,
) -> Result<Tensor, BackendError> {
    let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
    let x2 = x.view(vec![b * t, d]);
    let ffn_dim = ffn.w2.shape()[1];
    let f = backend.zeros(vec![b * t, 2 * ffn_dim])?;
    let gm = backend.zeros(vec![b * t, ffn_dim])?;
    // fused gate|up GEMM + silu_mul: 2 кернела вместо 4 (w1+w3 gemm, silu, mul)
    backend.gemm_nt(&x2, &ffn.w13, &f)?;
    backend.silu_mul_fused(&f, &gm, ffn_dim)?;
    let y = backend.zeros(vec![b * t, d])?;
    backend.gemm_nt(&gm, &ffn.w2, &y)?;
    Ok(y.view(vec![b, t, d]))
}

fn backend_add(backend: &dyn Backend, a: &Tensor, b: &Tensor) -> Result<Tensor, BackendError> {
    let y = backend.zeros(a.shape().to_vec())?;
    backend.add(a, b, &y)?;
    Ok(y)
}

/// Backend-agnostic fixtures: a randomly-initialised mini-Qwen3 that can be
/// built on ANY backend. Kept outside the `metal`-gated test module so CPU and
/// CUDA hosts exercise the same paths — the CPU backend runs the DEFAULT trait
/// implementations of rope/kv_rerotated/rmsnorm_head_rope, which is exactly
/// where the window-roll defects lived, and a Metal-only test module left them
/// unreachable on Linux.
#[cfg(test)]
mod test_util {
    use super::*;
    use crate::weights_map::{WeightTensor, WeightsMap};

    pub fn rng_u64(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    pub fn rand_vec(n: usize, rng: &mut impl FnMut() -> u64) -> Vec<f32> {
        (0..n)
            .map(|_| ((rng() >> 32) as f32 / (1u64 << 32) as f32) * 2.0 - 1.0)
            .collect()
    }

    pub fn mini_cfg() -> Qwen3Config {
        Qwen3Config {
            moe: None,
            rope_yarn: None,
            dim: 16,
            n_layers: 2,
            n_heads: 4,
            n_kv_heads: 2,
            head_dim: 4,
            ffn_dim: 32,
            vocab_size: 8,
            rope_theta: 10_000.0,
            rope_max_seq: 128,
            norm_eps: 1e-6,
            swa_window: None,
            mrope_sections: None,
            n_deepstack: None,
        }
    }

    thread_local! {
        /// f32-KV для моделей, загружаемых в этом потоке (вместо общего на
        /// процесс INFER_KV_F32 — параллельные тесты не влияют друг на друга).
        pub static FORCE_KV_F32: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
    }

    /// Мини-Qwen3: случайные веса; WeightsMap строится поверх owned-буферов.
    /// Deterministic for a given config — two models built with the same `c`
    /// hold identical weights (the roll-equivalence test relies on this).
    pub fn build_model(backend: &dyn Backend, c: Qwen3Config) -> Qwen3Model {
        build_model_opts(backend, c, true)
    }

    /// `qk_norm = false` — модель без attn_q_norm/attn_k_norm (как Qwen2.5-
    /// Omni thinker): K/V идут не-fused путём (slice → RoPE → kv_update).
    pub fn build_model_opts(backend: &dyn Backend, c: Qwen3Config, qk_norm: bool) -> Qwen3Model {
        let cfg = c.clone(); // входной конфиг (n_layers среза!) — не переопределять mini_cfg()
        let mut rng = rng_u64(0xC0FFEE);
        let mut storage: Vec<(String, Vec<f32>, Vec<usize>)> = Vec::new();
        storage.push((
            "token_embd.weight".into(),
            rand_vec(c.vocab_size * c.dim, &mut rng),
            vec![c.vocab_size, c.dim],
        ));
        for i in 0..c.n_layers {
            let p = |s: &str| format!("blk.{i}.{s}");
            for (n, shape) in [
                ("attn_norm.weight", vec![c.dim]),
                ("attn_q.weight", vec![c.dim, c.dim]),
                // GQA: k/v высотой n_kv_heads*head_dim
                ("attn_k.weight", vec![c.n_kv_heads * c.head_dim, c.dim]),
                ("attn_v.weight", vec![c.n_kv_heads * c.head_dim, c.dim]),
                ("attn_output.weight", vec![c.dim, c.dim]),
                ("attn_q_norm.weight", vec![c.head_dim]),
                ("attn_k_norm.weight", vec![c.head_dim]),
                ("ffn_norm.weight", vec![c.dim]),
                ("ffn_gate.weight", vec![c.ffn_dim, c.dim]),
                ("ffn_up.weight", vec![c.ffn_dim, c.dim]),
                ("ffn_down.weight", vec![c.dim, c.ffn_dim]),
            ] {
                let numel = shape.iter().product::<usize>();
                let data = rand_vec(numel, &mut rng);
                if !qk_norm
                    && n.contains("_norm.weight")
                    && n.starts_with("attn_")
                    && n != "attn_norm.weight"
                {
                    continue; // тот же поток rng — прочие веса совпадают
                }
                storage.push((p(n), data, shape));
            }
        }
        storage.push((
            "output_norm.weight".into(),
            rand_vec(c.dim, &mut rng),
            vec![c.dim],
        ));

        // f32-байты живут в storage до конца теста; WeightsMap ссылается на них
        let raw: Vec<(String, Vec<u8>, Vec<u64>)> = storage
            .iter()
            .map(|(n, data, shape)| {
                let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
                (n.clone(), bytes, shape.iter().map(|&d| d as u64).collect())
            })
            .collect();
        let tensors: Vec<WeightTensor> = raw
            .iter()
            .map(|(name, bytes, shape)| WeightTensor {
                name: name.clone(),
                shape: shape.clone(),
                format: crate::dtype::WeightFormat::Plain(crate::dtype::Dtype::F32),
                offset: 0,
                data: bytes,
            })
            .collect();
        let wm = WeightsMap {
            arch: "qwen3".into(),
            tensors,
            storage: vec![],
        };
        Qwen3Model::load(backend, &wm, cfg).expect("load mini qwen3")
    }
}

/// Window-roll correctness (plan 1.6). Backend-agnostic on purpose: the
/// `metal`-gated module nearby cannot run on Linux, and the CPU backend reaches
/// the DEFAULT `rope_standard`/`kv_rerotated` implementations — the very code
/// the window-roll defects lived in.
#[cfg(all(test, any(feature = "cpu", feature = "cuda", feature = "metal")))]
mod roll_tests {
    use super::test_util::{build_model, mini_cfg};

    /// Baseline: token-by-token decode (wide window, no roll) vs one prefill of
    /// the same ids — establishes that the two paths agree before any roll.
    #[test]
    fn decode_by_one_matches_prefill_without_roll() {
        let Ok(backend) = crate::backend::default_backend() else {
            eprintln!("no backend — skipping");
            return;
        };
        let c = mini_cfg(); // rope_max_seq = 128: no roll happens
        let ids: Vec<u32> = (0..12u32).map(|i| i % 8).collect();

        let mut fresh = build_model(backend.as_ref(), c.clone());
        let ref_logits = fresh.prefill(backend.as_ref(), &ids).unwrap();

        let mut stepwise = build_model(backend.as_ref(), c.clone());
        let mut last = None;
        for &t in &ids {
            last = Some(stepwise.decode(backend.as_ref(), t).unwrap());
        }

        let v = c.vocab_size;
        let got = backend.to_cpu_f32(&last.unwrap()).unwrap();
        let refv = backend.to_cpu_f32(&ref_logits).unwrap();
        let rows = refv.len() / v;
        let expected = &refv[(rows - 1) * v..rows * v];
        let dev = got
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(dev < 1e-2, "stepwise decode must match prefill: dev {dev}");
    }

    /// Sliding-window decode. Invariants that MUST survive a roll:
    ///
    /// 1. `pos_rope` tracks the rolled cache position. It used to keep counting
    ///    from the pre-roll value (12 vs the rolled 8) and stayed wrong for the
    ///    rest of the conversation.
    /// 2. The window holds the RIGHT TOKENS — verified through LAYER-0 V, which
    ///    is `W_v·norm(embed(token))`: no dependence on position or context, so
    ///    it identifies a token exactly.
    /// 3. LAYER-0 K equals a fresh prefill of the same window at 0..W: the kept
    ///    keys were re-rotated for their new positions AND the token that
    ///    triggered the roll was roped at its NEW position.
    ///
    /// Layers >0 are deliberately not compared: their K/V come from hidden
    /// states of the pre-roll context, and a KV roll does not recompute them
    /// (the same trade-off llama.cpp's context shift makes), so they legitimately
    /// differ from a fresh prefill.
    #[test]
    fn rolled_window_keeps_tokens_and_rerotates_layer0() {
        let Ok(backend) = crate::backend::default_backend() else {
            eprintln!("no backend — skipping");
            return;
        };
        let mut c = mini_cfg();
        c.rope_max_seq = 8; // KV bounded by an 8-token window
        let tokens: Vec<u32> = (0..12u32).map(|i| i % 8).collect();
        let window = &tokens[tokens.len() - 8..];

        let mut rolled = build_model(backend.as_ref(), c.clone());
        for &t in &tokens {
            rolled.decode(backend.as_ref(), t).expect("decode");
        }
        assert_eq!(rolled.caches[0].pos, 8, "the window must be full");
        assert_eq!(
            rolled.pos_rope, rolled.caches[0].pos,
            "pos_rope must track the rolled cache position"
        );

        // Reference: the SAME weights prefilled with exactly the surviving
        // window at positions 0..W. That is what the roll is supposed to leave
        // behind, so the comparison is positional by construction (cache values
        // are position-dependent, so comparing against the same token at its
        // original absolute position would be meaningless).
        let mut fresh = build_model(backend.as_ref(), c.clone());
        fresh
            .prefill(backend.as_ref(), window)
            .expect("prefill window");

        let rk =
            crate::backend::download_in_dtype(backend.as_ref(), &rolled.caches[0].view()).unwrap();
        let fk =
            crate::backend::download_in_dtype(backend.as_ref(), &fresh.caches[0].view()).unwrap();
        let rv = crate::backend::download_in_dtype(backend.as_ref(), &rolled.caches[0].view_v())
            .unwrap();
        let fv =
            crate::backend::download_in_dtype(backend.as_ref(), &fresh.caches[0].view_v()).unwrap();
        let dev = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };
        let kdev = dev(&rk, &fk);
        let vdev = dev(&rv, &fv);
        assert!(
            kdev < 1e-2,
            "layer-0 keys must match a fresh prefill of the window: dev {kdev}"
        );
        assert!(
            vdev < 1e-2,
            "layer-0 values must match a fresh prefill of the window: dev {vdev}"
        );
    }
}

/// CUDA must reproduce the CPU reference bit-for-bit up to rounding: the same
/// deterministic mini model is prefilled on both backends and the last-row
/// logits are compared. This is the guard the Ф9 bring-up missed — every
/// kernel can pass its own unit test while the assembled forward is wrong.
#[cfg(all(test, feature = "cuda", feature = "cpu"))]
mod cuda_parity_tests {
    use super::Qwen3Config;
    use super::test_util::{build_model, mini_cfg};
    use crate::backend::Backend;

    fn parity(cfg: Qwen3Config, label: &str, f32_kv: bool) {
        super::test_util::FORCE_KV_F32.with(|c| c.set(f32_kv));
        let cpu = std::sync::Arc::new(crate::cpu::CpuBackend);
        let Ok(cuda) = crate::cuda::CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let gpu = std::sync::Arc::new(cuda);

        let ids: Vec<u32> = (0..6u32).collect();
        let maxdev = |a: &[f32], b: &[f32]| {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max)
        };

        // Stage 1: the embedding lookup on its own.
        let mut mc = build_model(cpu.as_ref(), cfg.clone());
        let mut mg = build_model(gpu.as_ref(), cfg.clone());
        let ec = cpu
            .to_cpu_f32(&mc.embed.forward(cpu.as_ref(), &ids, ids.len()).unwrap())
            .unwrap();
        let eg = gpu
            .to_cpu_f32(&mg.embed.forward(gpu.as_ref(), &ids, ids.len()).unwrap())
            .unwrap();
        let d_embed = maxdev(&ec, &eg);
        eprintln!("CUDA vs CPU: embed max|d| = {d_embed}");

        // Stage 2: layer 0 split — input after attn_norm, after the attention
        // residual add, after the FFN residual add.
        let (cn, ca, cf) = mc.debug_layer_split(cpu.as_ref(), &ids, 0).unwrap();
        let (gn, ga, gf) = mg.debug_layer_split(gpu.as_ref(), &ids, 0).unwrap();
        let d_norm = maxdev(&cpu.to_cpu_f32(&cn).unwrap(), &gpu.to_cpu_f32(&gn).unwrap());
        let d_attn = maxdev(&cpu.to_cpu_f32(&ca).unwrap(), &gpu.to_cpu_f32(&ga).unwrap());
        let d_ffn = maxdev(&cpu.to_cpu_f32(&cf).unwrap(), &gpu.to_cpu_f32(&gf).unwrap());
        eprintln!("CUDA vs CPU: layer0 norm {d_norm}, attn {d_attn}, ffn {d_ffn}");

        // Stage 2b: the KV cache itself after a full prefill — only for the
        // f32 storage: CUDA has no `to_cpu_f16` yet, so an f16 cache cannot be
        // downloaded (that gap is tracked separately).
        let d_kv = {
            let mut mc_kv = build_model(cpu.as_ref(), cfg.clone());
            mc_kv.prefill(cpu.as_ref(), &ids).unwrap();
            let mut mg_kv = build_model(gpu.as_ref(), cfg.clone());
            mg_kv.prefill(gpu.as_ref(), &ids).unwrap();
            let ck =
                crate::backend::download_in_dtype(cpu.as_ref(), &mc_kv.caches[0].view()).unwrap();
            let gk =
                crate::backend::download_in_dtype(gpu.as_ref(), &mg_kv.caches[0].view()).unwrap();
            let cv =
                crate::backend::download_in_dtype(cpu.as_ref(), &mc_kv.caches[0].view_v()).unwrap();
            let gv =
                crate::backend::download_in_dtype(gpu.as_ref(), &mg_kv.caches[0].view_v()).unwrap();
            let d = maxdev(&ck, &gk).max(maxdev(&cv, &gv));
            eprintln!(
                "CUDA vs CPU: kv cache {d}\n  cpu k[0..8]={:?}\n  gpu k[0..8]={:?}\n  cpu v[0..8]={:?}\n  gpu v[0..8]={:?}",
                &ck[..8.min(ck.len())],
                &gk[..8.min(gk.len())],
                &cv[..8.min(cv.len())],
                &gv[..8.min(gv.len())]
            );
            d
        };

        // Stage 3: the last-row logits of a prefilled prompt.
        let mut mc = build_model(cpu.as_ref(), cfg.clone());
        let lc = cpu
            .to_cpu_f32(&mc.prefill_last(cpu.as_ref(), &ids).unwrap())
            .unwrap();
        let mut mg = build_model(gpu.as_ref(), cfg);
        let lg = gpu
            .to_cpu_f32(&mg.prefill_last(gpu.as_ref(), &ids).unwrap())
            .unwrap();
        let d_logits = maxdev(&lc, &lg);
        eprintln!("CUDA vs CPU: logits {d_logits}");

        // f16 KV storage rounds: the reference (CPU) computes in f32, so the
        // gap is the quantization noise (~1e-3..5e-2 on a 2-layer random
        // model), not a defect. A real kernel bug is orders of magnitude
        // larger (the clone bug measured 4.5 on logits).
        // Intermediate stages amplify f16 KV rounding on a random 2-layer
        // model (FFN especially); the decision-relevant number is the logits,
        // which stay within a few 1e-3.
        let tol_stage = if f32_kv { 1e-3 } else { 0.5 };
        let tol_logits = if f32_kv { 1e-3 } else { 0.02 };
        assert!(
            d_embed < 1e-3
                && d_norm < 1e-3
                && d_kv < tol_stage
                && d_attn < tol_stage
                && d_ffn < tol_stage
                && d_logits < tol_logits,
            "[{label}] CUDA vs CPU mismatch: embed {d_embed}, norm {d_norm}, kv {d_kv}, attn {d_attn}, ffn {d_ffn}, logits {d_logits}"
        );
    }

    fn dev(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    /// The two ops the attention block feeds from the normed input, on
    /// identical synthetic data: the fused per-head norm+RoPE and attention.
    #[test]
    fn cuda_attention_ops_match_cpu() {
        let cpu = std::sync::Arc::new(crate::cpu::CpuBackend);
        let Ok(cuda) = crate::cuda::CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let gpu = std::sync::Arc::new(cuda);
        let (t, h, kvh, hd) = (6usize, 4usize, 2usize, 64usize);
        let d = h * hd;
        let vals = |n: usize, seed: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 * 0.13 + seed).sin()) * 0.5)
                .collect()
        };

        // 1) fused rmsnorm_head_rope
        let x = vals(t * d, 0.7);
        let w = vals(hd, 1.3);
        let ty = {
            let tx = cpu.from_cpu_f32(&x, vec![1, t, d]).unwrap();
            let tw = cpu.from_cpu_f32(&w, vec![hd]).unwrap();
            cpu.to_cpu_f32(
                &cpu.rmsnorm_head_rope(&tx, &tw, 0, hd, 10_000.0, h, 1e-6, None)
                    .unwrap(),
            )
            .unwrap()
        };
        let gy = {
            let gx = gpu.from_cpu_f32(&x, vec![1, t, d]).unwrap();
            let gw = gpu.from_cpu_f32(&w, vec![hd]).unwrap();
            gpu.to_cpu_f32(
                &gpu.rmsnorm_head_rope(&gx, &gw, 0, hd, 10_000.0, h, 1e-6, None)
                    .unwrap(),
            )
            .unwrap()
        };
        let d_norm_rope = dev(&ty, &gy);

        // 2) attention over a small KV window (no mask: the comparison is
        // about the kernel's arithmetic, not the causal policy).
        let q = vals(t * d, 2.1);
        let k = vals(8 * kvh * hd, 2.7);
        let v = vals(8 * kvh * hd, 3.1);
        let run = |b: &dyn Backend| -> Vec<f32> {
            let tq = b.from_cpu_f32(&q, vec![1, t, d]).unwrap();
            let tk = b.from_cpu_f32(&k, vec![1, 8, kvh * hd]).unwrap();
            let tv = b.from_cpu_f32(&v, vec![1, 8, kvh * hd]).unwrap();
            let out = b.zeros(vec![1, t, d]).unwrap();
            b.attn_ar(&tq, &tk, &tv, None, &out, h, kvh, hd).unwrap();
            b.to_cpu_f32(&out).unwrap()
        };
        let d_attn = dev(&run(cpu.as_ref()), &run(gpu.as_ref()));

        // 3) the same attention over a REAL f16 KV cache (the storage the
        // model uses): kv_update writes f16, attn_ar reads the f16 kernel.
        let run16 = |b: &dyn Backend| -> (Vec<f32>, Vec<f32>) {
            let tq = b.from_cpu_f32(&q, vec![1, t, d]).unwrap();
            let tk = b
                .from_cpu_f32(&k[..t * kvh * hd], vec![1, t, kvh * hd])
                .unwrap();
            let tv = b
                .from_cpu_f32(&v[..t * kvh * hd], vec![1, t, kvh * hd])
                .unwrap();
            let zeros = vec![half::f16::from_f32(0.0); 8 * kvh * hd];
            let ck = b.from_cpu_f16(&zeros, vec![1, 8, kvh * hd]).unwrap();
            let cv = b.from_cpu_f16(&zeros, vec![1, 8, kvh * hd]).unwrap();
            b.kv_update(&ck, &tk, 0).unwrap();
            b.kv_update(&cv, &tv, 0).unwrap();
            let mut cache: Vec<f32> = b
                .to_cpu_f16(&ck)
                .unwrap()
                .into_iter()
                .map(f32::from)
                .collect();
            cache.extend(b.to_cpu_f16(&cv).unwrap().into_iter().map(f32::from));
            let out = b.zeros(vec![1, t, d]).unwrap();
            b.attn_ar(&tq, &ck, &cv, None, &out, h, kvh, hd).unwrap();
            (cache, b.to_cpu_f32(&out).unwrap())
        };
        let (kc_cpu, ao_cpu) = run16(cpu.as_ref());
        let (kc_gpu, ao_gpu) = run16(gpu.as_ref());
        let d_kv16 = dev(&kc_cpu, &kc_gpu);
        let d_attn16 = dev(&ao_cpu, &ao_gpu);

        eprintln!(
            "attention ops: norm+rope {d_norm_rope}, attn_ar {d_attn}, f16 cache {d_kv16}, f16 attn {d_attn16}"
        );
        assert!(
            d_norm_rope < 1e-3 && d_attn < 1e-3 && d_kv16 < 1e-3 && d_attn16 < 1e-3,
            "attention op mismatch: norm+rope {d_norm_rope}, attn_ar {d_attn}, f16 cache {d_kv16}, f16 attn {d_attn16}"
        );

        // 4) ПРЕФИЛЛ-тайлинг (tq ≥ 8, f16 KV): отдельный кернел с онлайн-
        // softmax, K/V-тайлами в shared и маской [tq, tkv]. Сверяем с
        // CPU-эталоном на причинной маске — именно так зовёт префилл.
        // tq = 48 ≥ 32 → идёт путь на f16-тензорных ядрах (cuBLAS gemm_ex;
        // при меньшем tq — тайловое ядро). tkv = 150 проверяет и несколько
        // K/V-тайлов, и многоблочный softmax.
        let (tq_n, tkv_n, hd_t) = (48usize, 150usize, 128usize);
        let (h_t, kvh_t) = (8usize, 4usize);
        let d_t = h_t * hd_t;
        let q_t = vals(tq_n * d_t, 4.3);
        let k_t = vals(tkv_n * kvh_t * hd_t, 4.7);
        let v_t = vals(tkv_n * kvh_t * hd_t, 5.1);
        let mut mask_t = vec![0f32; tq_n * tkv_n];
        for i in 0..tq_n {
            let allow = (i + 130).min(tkv_n - 1);
            for j in (allow + 1)..tkv_n {
                mask_t[i * tkv_n + j] = -10000.0;
            }
        }
        let run_t = |b: &dyn Backend| -> Vec<f32> {
            let qq = b.from_cpu_f32(&q_t, vec![1, tq_n, d_t]).unwrap();
            let zeros = vec![half::f16::from_f32(0.0); tkv_n * kvh_t * hd_t];
            let ck = b
                .from_cpu_f16(&zeros, vec![1, tkv_n, kvh_t * hd_t])
                .unwrap();
            let cv = b
                .from_cpu_f16(&zeros, vec![1, tkv_n, kvh_t * hd_t])
                .unwrap();
            let tk = b.from_cpu_f32(&k_t, vec![1, tkv_n, kvh_t * hd_t]).unwrap();
            let tv = b.from_cpu_f32(&v_t, vec![1, tkv_n, kvh_t * hd_t]).unwrap();
            b.kv_update(&ck, &tk, 0).unwrap();
            b.kv_update(&cv, &tv, 0).unwrap();
            let m = b.from_cpu_f32(&mask_t, vec![tq_n, tkv_n]).unwrap();
            let out = b.zeros(vec![1, tq_n, d_t]).unwrap();
            b.attn_ar(&qq, &ck, &cv, Some(&m), &out, h_t, kvh_t, hd_t)
                .unwrap();
            b.to_cpu_f32(&out).unwrap()
        };
        let d_tiled = dev(&run_t(cpu.as_ref()), &run_t(gpu.as_ref()));
        eprintln!("attention ops: prefill tiled {d_tiled}");
        assert!(
            d_tiled < 2e-3,
            "prefill tiled attention mismatch vs CPU: {d_tiled}"
        );
    }

    #[test]
    fn cuda_logits_match_cpu_mini() {
        parity(mini_cfg(), "mini-f32kv", true);
        parity(mini_cfg(), "mini-f16kv", false);
    }

    /// Head dim 64 with GQA 4:2 — the shape family the real Qwen3-0.6B/8B use
    /// (the 16-wide mini model can hide vectorization assumptions).
    #[test]
    fn cuda_logits_match_cpu_realistic() {
        let mut c = mini_cfg();
        c.dim = 256;
        c.n_heads = 4;
        c.n_kv_heads = 2;
        c.head_dim = 64;
        c.ffn_dim = 512;
        c.vocab_size = 64;
        c.n_layers = 2;
        parity(c, "realistic-f16kv", false);
    }
}

#[cfg(all(test, feature = "metal"))]
mod tests {
    use super::test_util::{build_model, mini_cfg};
    use super::*;
    use crate::metal::MetalBackend;

    fn cfg() -> Qwen3Config {
        mini_cfg()
    }

    /// Каскад «чистый softmax»: T=1, без усечений и штрафа — modified_probs
    /// с ним побитово == softmax по сырым логитам (тесты верификации).
    fn sp_softmax_unit() -> crate::inference::sampling::SamplingParams {
        crate::inference::sampling::SamplingParams {
            temperature: 1.0,
            top_p: 1.0,
            top_k: 0,
            repetition_penalty: 1.0,
            seed: None,
            min_p: 0.0,
        }
    }

    /// Мини-Qwen3 на Metal (см. `test_util::build_model` — общий конструктор).
    fn mini_model() -> (MetalBackend, Qwen3Model) {
        mini_model_with_cfg(cfg())
    }

    fn mini_model_with_cfg(c: Qwen3Config) -> (MetalBackend, Qwen3Model) {
        let backend = MetalBackend::new().expect("metal backend");
        let model = build_model(&backend, c);
        (backend, model)
    }

    /// f16-KV на НЕ-fused путях (модель без QK-norm, M-RoPE): хранилище
    /// действительно half, а логиты префилла и шагов декода совпадают с
    /// f32-KV в пределах half-округления. Раньше гейт формата держал эти
    /// модели на f32 (Qwen3-VL, Omni) — f16 на них не проверялся вовсе.
    #[test]
    fn f16_kv_matches_f32_on_unfused_paths() {
        use super::test_util::build_model_opts;
        let backend = MetalBackend::new().unwrap();
        let mut mrope = mini_cfg();
        // head_dim=4 → 2 пары на голову: секции [1,1,0,0] вращают обе пары
        mrope.mrope_sections = Some([1, 1, 0, 0]);
        for (name, c, qk) in [("без QK-norm", mini_cfg(), false), ("M-RoPE", mrope, true)] {
            let run = |force_f32: bool| -> (Vec<f32>, crate::dtype::KvFormat) {
                super::test_util::FORCE_KV_F32.with(|f| f.set(force_f32));
                let mut m = build_model_opts(&backend, c.clone(), qk);
                super::test_util::FORCE_KV_F32.with(|f| f.set(false));
                let fmt = m.caches[0].stored_formats().0;
                let ids: Vec<u32> = (0..19u32).map(|i| (i * 3) % 8).collect();
                let mut out = backend
                    .to_cpu_f32(&m.prefill(&backend, &ids).unwrap())
                    .unwrap();
                for t in [1u32, 5, 2] {
                    out.extend(backend.to_cpu_f32(&m.decode(&backend, t).unwrap()).unwrap());
                }
                (out, fmt)
            };
            let (a, fa) = run(false);
            let (b, fb) = run(true);
            assert_eq!(
                fa,
                crate::dtype::KvFormat::F16,
                "{name}: KV обязан быть f16"
            );
            assert_eq!(
                fb,
                crate::dtype::KvFormat::F32,
                "{name}: рычаг INFER_KV_F32"
            );
            let worst = a
                .iter()
                .zip(&b)
                .map(|(x, y)| (x - y).abs() / (1.0 + y.abs()))
                .fold(0.0f32, f32::max);
            assert!(a.iter().all(|x| x.is_finite()), "{name}: NaN в логитах f16");
            assert!(worst < 2e-2, "{name}: f16 против f32 — {worst}");
        }
    }

    /// 7.8 (KV-объект): снимок KV переносится на ДРУГОЙ экземпляр модели, и
    /// ПРОДОЛЖЕНИЕ диалога совпадает бит-в-бит — иначе миграция сессии (или
    /// отправка KV соседу) молча портит контекст. Сравниваются одинаковые
    /// шаги последовательности: источник продолжает тем же токеном, что и
    /// приёмник (сравнивать с более ранними шагами — сравнить разное).
    #[test]
    fn kv_object_transfer_continues_bit_exact() {
        let (backend, mut src) = mini_model();
        let ids = [1u32, 2, 3, 4];
        src.prefill(&backend, &ids).unwrap();
        for &t in &[5u32, 6, 7] {
            src.decode(&backend, t).unwrap();
        }
        let st = src.export_kv(&backend).unwrap();

        // Эталон: источник продолжает 8 и 9.
        let mut l_src = Vec::new();
        for &t in &[8u32, 9] {
            l_src.push(
                backend
                    .to_cpu_f32(&src.decode(&backend, t).unwrap())
                    .unwrap(),
            );
        }

        // Приёмник: тот же KV импортирован в другой экземпляр тех же весов.
        let (backend2, mut dst) = mini_model();
        dst.import_kv(&backend2, &st).unwrap();
        assert_eq!(dst.pos_rope, 7, "rope-позиция после импорта");
        for (i, &t) in [8u32, 9].iter().enumerate() {
            let l = backend2
                .to_cpu_f32(&dst.decode(&backend2, t).unwrap())
                .unwrap();
            assert_eq!(
                l, l_src[i],
                "продолжение после импорта KV расходится (шаг {i})"
            );
        }

        // Кодек передачи (7.8): блоб кодируется и разбирается без потерь.
        let blob = st.encode();
        let back = ModelKvState::decode(&blob).unwrap();
        assert_eq!(back, st, "KV-объект не пережил кодек");
        // Обрезанный блоб отвергается, а не превращается в пустой контекст.
        assert!(
            ModelKvState::decode(&blob[..blob.len() - 8]).is_err(),
            "обрыв не отвергнут"
        );
        assert!(ModelKvState::decode(b"XXXX").is_err(), "чужой блоб принят");

        // Несовместимый объект — громкая ошибка, а не молчаливый мусор.
        let (backend3, mut other) = mini_model_with_cfg(Qwen3Config {
            moe: None,
            rope_yarn: None,
            n_kv_heads: 1,
            ..mini_cfg()
        });
        assert!(
            other.import_kv(&backend3, &st).is_err(),
            "KV чужой геометрии обязан отвергаться"
        );
    }

    /// 7.5 (унификация петель): prefill_extract идёт через ОБЩУЮ послойную
    /// петлю — логиты обязаны совпасть с prefill бит-в-бит, а скрытые — с
    /// выходами тех же слоёв через forward_layers_range.
    /// prefill_extract_last (блоками, логиты последней строки, выходы слоёв
    /// по всем токенам) == prefill_extract (один проход) и prefill_last.
    /// Блоки: 4+4+1 и больше промпта (один проход).
    #[test]
    fn prefill_extract_last_matches_single_pass() {
        let (backend, mut model) = mini_model();
        let ids = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        let layers = [0usize, 1];
        for chunk in [4usize, 100] {
            model.reset_cache(&backend).unwrap();
            let (lg, ex) = model
                .prefill_extract_last_chunked(&backend, &ids, &layers, chunk)
                .unwrap();
            let lv = backend.to_cpu_f32(&lg).unwrap();

            model.reset_cache(&backend).unwrap();
            let (lg_ref, ex_ref) = model.prefill_extract(&backend, &ids, &layers).unwrap();
            let lv_ref = backend.to_cpu_f32(&lg_ref).unwrap();
            let row = lv_ref.len() - lv.len();
            // Блочный путь и один проход считают одним и тем же ядром, но
            // тайлы/маски блоков дают порядковые различия fp32 — допуск как
            // у prefill_last_chunked_equals_single_pass.
            let worst = lv
                .iter()
                .zip(&lv_ref[row..])
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "chunk={chunk}: max |Δ| логитов {worst}");

            for (li, (a, b)) in ex.iter().zip(&ex_ref).enumerate() {
                let av = backend.to_cpu_f32(a).unwrap();
                let bv = backend.to_cpu_f32(b).unwrap();
                let worst = av
                    .iter()
                    .zip(&bv)
                    .map(|(x, y)| (x - y).abs())
                    .fold(0.0f32, f32::max);
                assert!(
                    worst < 1e-4,
                    "chunk={chunk}: extract слоя {li}: max |Δ| {worst}"
                );
            }

            model.reset_cache(&backend).unwrap();
            let lg2 = model.prefill_last(&backend, &ids).unwrap();
            let lv2 = backend.to_cpu_f32(&lg2).unwrap();
            let worst = lv
                .iter()
                .zip(&lv2)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst < 1e-4,
                "chunk={chunk}: против prefill_last max |Δ| {worst}"
            );
        }
    }

    /// Жадная верификация по аргмаксу строк: принимает совпавшие черновики,
    /// при отказе берёт argmax строки (пересэмпл вырожденного распределения).
    #[test]
    fn verify_greedy_by_argmax_matches_verify_draft() {
        let id = 7u32;
        for (draft, argmax) in [
            (vec![], vec![]),
            (vec![1, 2, 3], vec![1, 2, 3]), // все приняты
            (vec![1, 2, 3], vec![1, 9, 3]), // отказ на 2-м
            (vec![1, 2, 3], vec![8, 2, 3]), // отказ сразу
        ] {
            let (acc_g, len_g, nv_g) = verify_greedy_by_argmax(id, &draft, &argmax);
            // CPU-путь (penalty 1.0): ld — строки с максимумом в argmax[r]
            let v = 16usize;
            let mut ld = vec![0f32; (1 + draft.len()) * v];
            for (r, &am) in argmax.iter().enumerate() {
                ld[r * v + am as usize] = 5.0;
            }
            let (acc_c, len_c, nv_c) = verify_draft(
                &ld,
                v,
                id,
                &draft,
                &vec![1.0; draft.len()],
                &mut None,
                true,
                &[1, 2],
                &sp_softmax_unit(),
            );

            assert_eq!(
                (len_g, nv_g),
                (len_c, nv_c),
                "draft={draft:?} argmax={argmax:?}"
            );
            assert_eq!(acc_g, acc_c, "draft={draft:?} argmax={argmax:?}");
        }
    }

    #[test]
    fn prefill_extract_matches_prefill_and_range() {
        let (backend, mut model) = mini_model();
        let ids = [1u32, 2, 3, 4];
        // mini_cfg: n_layers = 2 → берём оба слоя.
        let layers = [0usize, 1];
        let (lg, ex) = model.prefill_extract(&backend, &ids, &layers).unwrap();
        let lv = backend.to_cpu_f32(&lg).unwrap();

        model.reset_cache(&backend).unwrap();
        let lg2 = model.prefill(&backend, &ids).unwrap();
        let lv2 = backend.to_cpu_f32(&lg2).unwrap();
        assert_eq!(lv, lv2, "prefill_extract: логиты разошлись с prefill");

        for (k, &li) in layers.iter().enumerate() {
            model.reset_cache(&backend).unwrap();
            let x = model.embed_forward_test(&backend, &ids).unwrap();
            let h = model
                .forward_layers_range(&backend, x, ids.len(), None, Some(li + 1), 0, None, false)
                .unwrap();
            let hv = backend.to_cpu_f32(&h).unwrap();
            let ev = backend.to_cpu_f32(&ex[k]).unwrap();
            assert_eq!(ev, hv, "extract[{k}] != выход слоя {li}");
        }
    }

    /// Ключевой инвариант decode: лог-проблема декод-шага на позиции k
    /// Ф2.1: spec с пустым draft (γ=0) == обычный decode (бит-в-бит).
    #[test]
    fn decode_spec_empty_matches_decode() {
        let (backend, mut model) = mini_model();
        let ids = [1u32, 2, 3, 4];
        model.prefill(&backend, &ids).unwrap();
        let d1 = model.decode(&backend, 5).unwrap();

        model.reset_cache(&backend).unwrap();
        model.prefill(&backend, &ids).unwrap();
        let mut rng = None;
        let out = model
            .decode_spec(
                &backend,
                5,
                &[],
                &[],
                &mut rng,
                &[],
                false,
                &[],
                &sp_softmax_unit(),
            )
            .unwrap();
        // Контракт SpecOutcome: accepted[0] — ЯКОРЬ (гарантированный токен);
        // при γ=0 черновиков нет, значит список ровно из якоря.
        assert_eq!(out.accepted, vec![5], "γ=0: в accepted только якорь");
        assert_eq!(out.n_draft_accepted, 0);
        let a = backend.to_cpu_f32(&d1).unwrap();
        let b = backend.to_cpu_f32(&out.logits).unwrap();
        assert_eq!(a, b, "spec(γ=0) должен совпадать с decode");
    }

    /// Ф2.1: честное rejection-sampling — draft отклоняется, когда случайный
    /// u > p/q (сид выбран так, что первый u > p токена 3 при q=1), KV
    /// откатывается — следующий decode совпадает с обычным decode после
    /// того же prefill.
    #[test]
    fn decode_spec_rejects_and_rolls_back() {
        let (backend, mut model) = mini_model();
        let ids = [1u32, 2, 3, 4];
        // p3 — вероятность draft-токена 3 в распределении проверки (row 0:
        // после id=5; γ=0-spec возвращает именно эту строку логитов).
        model.prefill(&backend, &ids).unwrap();
        let mut rng = None;
        let probe = model
            .decode_spec(
                &backend,
                5,
                &[],
                &[],
                &mut rng,
                &[],
                false,
                &[],
                &sp_softmax_unit(),
            )
            .unwrap();
        let pv = backend.to_cpu_f32(&probe.logits).unwrap();
        let p3 = Qwen3Model::softmax_prob(&pv, 3);
        // Детерминированный сид: первый draw LCG > p3 → u·q = u > p —
        // гарантированное отклонение (при q=1 принятие ⇔ u ≤ p).
        // Ищем по `seed_first_unit` — первому draw потока: сырой
        // `lcg_unit_f32(s)` читает биты 40..64 состояния, для s < 2^40 это
        // ровно 0.0, и такой перебор не сходится НИКОГДА (тест висел).
        let seed = (1u64..)
            .find(|&s| crate::inference::sampling::seed_first_unit(s) > p3)
            .unwrap();

        model.reset_cache(&backend).unwrap();
        model.prefill(&backend, &ids).unwrap();
        let l1 = model.decode(&backend, 5).unwrap();
        let l2 = model.decode(&backend, 6).unwrap();

        model.reset_cache(&backend).unwrap();
        model.prefill(&backend, &ids).unwrap();
        let mut rng = Some(crate::inference::sampling::state_from_seed(seed));
        let out = model
            .decode_spec(
                &backend,
                5,
                &[3],
                &[1.0],
                &mut rng,
                &[],
                false,
                &[],
                &sp_softmax_unit(),
            )
            .unwrap();
        assert_eq!(out.accepted.len(), 2, "якорь + пересэмпл: draft отклонён");
        assert_eq!(out.accepted[0], 5, "accepted[0] — якорь");
        assert_ne!(
            out.accepted[1], 3,
            "отклонён → пересэмпл ≠ draft (q=1 вычитает его массу)"
        );
        // KV откачен (остался id=5) — decode(6) даёт обычный результат.
        // Сравнение с допуском, а не побитовое: K/V токена 5 здесь посчитаны
        // верификационным forward'ом (T=2), а в обычном пути — decode'ом
        // (T=1), у которого свой attention-кернел (ключи делятся между
        // simdgroup'ами — другой порядок суммирования, расхождение ~1e-7).
        // Остаток отвергнутого черновика в кэше дал бы расхождение O(0.1).
        let l2s = model.decode(&backend, 6).unwrap();
        let a = backend.to_cpu_f32(&l2).unwrap();
        let b = backend.to_cpu_f32(&l2s).unwrap();
        let worst = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-4,
            "после отката decode расходится с обычным: max |Δ| {worst}"
        );
        let _ = l1;
    }

    /// Честное RS: при q < p принятие детерминировано (min(1, p/q) > 1) —
    /// draft-токен принимается при любом u, кэш не откатывается.
    #[test]
    fn decode_spec_accepts_when_q_below_p() {
        let (backend, mut model) = mini_model();
        let ids = [1u32, 2, 3, 4];
        model.prefill(&backend, &ids).unwrap();
        let mut rng = None;
        let probe = model
            .decode_spec(
                &backend,
                5,
                &[],
                &[],
                &mut rng,
                &[],
                false,
                &[],
                &sp_softmax_unit(),
            )
            .unwrap();
        let pv = backend.to_cpu_f32(&probe.logits).unwrap();
        let a = pv
            .iter()
            .enumerate()
            .max_by(|x, y| x.1.partial_cmp(y.1).unwrap())
            .map(|(i, _)| i as u32)
            .unwrap();
        let p = Qwen3Model::softmax_prob(&pv, a);
        let q = p * 0.5; // min(1, p/q) = 2 → принятие при любом u < 1

        model.reset_cache(&backend).unwrap();
        model.prefill(&backend, &ids).unwrap();
        let mut rng = Some(0xDEAD_BEEF);
        let out = model
            .decode_spec(
                &backend,
                5,
                &[a],
                &[q],
                &mut rng,
                &[],
                false,
                &[],
                &sp_softmax_unit(),
            )
            .unwrap();
        assert_eq!(
            out.accepted,
            vec![5, a],
            "q < p → гарантированное принятие (accepted[0] — якорь)"
        );
        assert_eq!(out.n_draft_accepted, 1);
        // Полное принятие: кэш не откатывался (база + id + draft).
        assert_eq!(model.caches[0].pos, ids.len() + 2);
    }

    /// Ф2.2: DraftModel = Qwen3Model с n_layers=k — его forward_hidden
    /// бит-в-бит совпадает со скрытыми полной модели после k слоёв.
    #[test]
    fn draft_slice_matches_full_hidden() {
        let (backend, full) = mini_model();
        let k = 2usize; // срез первых k слоёв (cfg() даёт 2 слоя)
        let mut cfg = full.cfg.clone();
        cfg.n_layers = k;
        let (_, draft) = mini_model_with_cfg(cfg);
        let ids = [1u32, 2, 3, 4];
        // полная модель — скрытые после k слоёв (кэш пуст — как у DraftModel;
        // через batch-путь, как forward_hidden — исключить sync-vs-batch)
        let h_full = {
            let mut m = full;
            let x = m.embed_forward_test(&backend, &ids).unwrap();
            let t = ids.len();
            backend.begin_batch().unwrap();
            let r = m
                .forward_layers_hidden(&backend, x, t, None, Some(k), None)
                .unwrap();
            backend.end_batch().unwrap();
            r
        };
        // DraftModel(k) — скрытые после k слоёв
        let h_draft = {
            let mut m = draft;
            m.forward_hidden(&backend, &ids).unwrap()
        };
        let a = backend.to_cpu_f32(&h_full).unwrap();
        let b = backend.to_cpu_f32(&h_draft).unwrap();
        assert_eq!(a, b, "срез k слоёв должен совпадать с полной моделью");
    }

    /// совпадает с prefill-логитами на позиции k (при том же состоянии KV).
    /// Блочный префилл (длинный промпт) == один проход: логиты последней
    /// позиции и позиция кэша. Маска блока строится по растущему кэшу —
    /// ошибка в ней дала бы расхождение уже на 2-3 токенах.
    #[test]
    fn prefill_last_chunked_equals_single_pass() {
        let (backend, mut a) = mini_model();
        let (_, mut b) = mini_model();
        let ids: Vec<u32> = (0..23u32).map(|i| i % 8).collect();
        let one = backend
            .to_cpu_f32(&a.prefill_last(&backend, &ids).unwrap())
            .unwrap();
        for chunk in [1usize, 2, 5, 7, 11] {
            b.reset_cache(&backend).unwrap();
            let many = backend
                .to_cpu_f32(&b.prefill_last_chunked(&backend, &ids, chunk).unwrap())
                .unwrap();
            let worst = one
                .iter()
                .zip(&many)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(worst < 1e-4, "chunk={chunk}: max |Δ| {worst}");
            assert_eq!(
                a.caches[0].pos, b.caches[0].pos,
                "chunk={chunk}: позиция кэша"
            );
        }
    }

    #[test]
    fn prefill_last_equals_last_row_of_prefill() {
        let (backend, mut a) = mini_model();
        let (_, mut b) = mini_model();
        let ids = [1u32, 2, 3, 4, 5];
        let full = backend
            .to_cpu_f32(&a.prefill(&backend, &ids).unwrap())
            .unwrap();
        let last = backend
            .to_cpu_f32(&b.prefill_last(&backend, &ids).unwrap())
            .unwrap();
        let v = a.cfg.vocab_size;
        assert_eq!(last.len(), v, "prefill_last: одна строка логитов");
        // Полный префилл считает lm_head тайлом (m>1), prefill_last — m=1
        // matvec'ом: порядок суммирования разный (класс MV_KS), поэтому
        // сверка по невязке, а не побитово. До появления быстрого f16-mv
        // скалярный m=1 случайно совпадал с m8-тайлом — это не инвариант.
        let got = &full[full.len() - v..];
        let dev = got
            .iter()
            .zip(&last[..])
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        assert!(
            dev <= 1e-5,
            "последняя строка расходится: |Δ|max {dev:e} ({} vs {})",
            got[0],
            last[0]
        );
        assert_eq!(a.caches[0].pos, b.caches[0].pos, "кэш после prefill_last");
    }

    #[test]
    fn decode_matches_prefill_last_logits() {
        let (backend, mut model) = mini_model();
        let ids = [1u32, 2, 3, 4];
        let pre = model.prefill(&backend, &ids).unwrap();
        let pre_v: Vec<f32> = backend.to_cpu_f32(&pre).unwrap(); // [1,4,8]
        model.reset_cache(&backend).unwrap();
        for (k, &id) in ids.iter().enumerate() {
            let logits = model.decode(&backend, id).unwrap();
            let v: Vec<f32> = backend.to_cpu_f32(&logits).unwrap(); // [1,1,8]
            let want = &pre_v[k * 8..k * 8 + 8];
            for (got, want) in v.iter().zip(want) {
                let d = (got - want).abs();
                if d >= 1e-3 {
                    eprintln!("DBG pos {k}: got {got} want {want} delta {d}");
                }
                assert!(d < 1e-3, "pos {k}: got {got} want {want}");
            }
        }
    }

    #[test]
    fn prefill_positions_differ_and_kv_grows() {
        let (backend, mut model) = mini_model();
        let ids = [1u32, 2, 3];
        let pre = model.prefill(&backend, &ids).unwrap();
        let v: Vec<f32> = backend.to_cpu_f32(&pre).unwrap();
        // разные позиции дают разные логиты
        assert!(
            v[0..8]
                .iter()
                .zip(&v[8..16])
                .any(|(a, b)| (a - b).abs() > 1e-4)
        );
        // KV-кэш продвинулся
        assert_eq!(model.caches[0].pos, 3);
        model.reset_cache(&backend).unwrap();
        assert_eq!(model.caches[0].pos, 0);
    }

    #[test]
    fn generate_greedy_is_deterministic() {
        let (backend, mut model) = mini_model();
        let mut seq = vec![1u32, 2];
        for _ in 0..3 {
            let logits = model.decode(&backend, *seq.last().unwrap()).unwrap();
            let v: Vec<f32> = backend.to_cpu_f32(&logits).unwrap();
            let next = v
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap();
            seq.push(next);
        }
        assert_eq!(seq.len(), 5);
        // детерминизм: повторный прогон даёт ту же последовательность
        let (backend2, mut model2) = mini_model();
        let _ = backend2;
        let mut seq2 = vec![1u32, 2];
        for _ in 0..3 {
            let logits = model2.decode(&backend, *seq2.last().unwrap()).unwrap();
            let v: Vec<f32> = backend.to_cpu_f32(&logits).unwrap();
            let next = v
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                .map(|(i, _)| i as u32)
                .unwrap();
            seq2.push(next);
        }
        assert_eq!(seq, seq2);
    }

    /// rope_mrope (per-token pos4d) эквивалентен rope_mrope_text для текста
    /// (t=h=w=pos, e=0) и отличается для картинки (h/w свои). Также проверяем
    /// мёртвую h-категорию: пара с sector%3==1 ротируется позицией h.
    #[test]
    fn rope_mrope_matches_text_and_h_sector() {
        let backend = MetalBackend::new().unwrap();
        // x [1, 2, 8]: 2 токена, 2 головы hd=4
        let x: Vec<f32> = (0..16).map(|i| i as f32 * 0.5).collect();
        let xt = backend.from_cpu_f32(&x, vec![1, 2, 8]).unwrap();
        let sects = [24usize, 20, 20, 0];
        // текст: pos4d = (p,p,p,0)
        let text_pos: Vec<u32> = vec![1, 1, 1, 0, 2, 2, 2, 0];
        let a = backend
            .rope_mrope(&xt, &text_pos, 4, 5_000_000.0, sects)
            .unwrap();
        let b = backend
            .rope_mrope_text(&xt, 1, 4, 5_000_000.0, sects)
            .unwrap();
        let av = backend.to_cpu_f32(&a).unwrap();
        let bv = backend.to_cpu_f32(&b).unwrap();
        for (i, (x, y)) in av.iter().zip(&bv).enumerate() {
            assert!(
                (x - y).abs() < 1e-5,
                "text rope_mrope[{i}]: {x} vs text {y}"
            );
        }
        // картинка: первый токен pos4d=(1, 2, 3, 0): пара 1 (sector%3==1) — h-позиция 2.
        // С мёртвой h-категорией (старый баг sections) пара 1 не ротировалась бы.
        let img_pos: Vec<u32> = vec![1, 2, 3, 0, 5, 6, 7, 0];
        let c = backend
            .rope_mrope(&xt, &img_pos, 4, 5_000_000.0, sects)
            .unwrap();
        let cv = backend.to_cpu_f32(&c).unwrap();
        // пара 1 токена 0: x0=0.5, x1=1.5, угол p=2·inv, inv=theta^-0.5≈4.47e-4
        let inv = 5_000_000f32.powf(-0.5);
        let (c_, s_) = ((2.0f32 * inv).cos(), (2.0f32 * inv).sin());
        let want0 = 0.5 * c_ - 1.5 * s_;
        assert!(
            (cv[1] - want0).abs() < 1e-5,
            "h-sector rotated: got {} want {}",
            cv[1],
            want0
        );
    }
}

#[cfg(all(test, feature = "metal"))]
mod attn_tests {
    use super::*;
    use crate::metal::MetalBackend;

    fn rng_u64(seed: u64) -> impl FnMut() -> u64 {
        let mut s = seed;
        move || {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            s
        }
    }

    #[test]
    fn attn_ar_matches_cpu_reference() {
        let backend = MetalBackend::new().unwrap();
        let mut rng = rng_u64(0x4174746e);
        let (b, tq, tkv, h, kvh, hd) = (1usize, 20usize, 20usize, 16usize, 8usize, 128usize);
        let d = h * hd;
        let kvd = kvh * hd;
        let qv: Vec<f32> = (0..b * tq * d)
            .map(|_| (rng() >> 32) as f32 / (1u64 << 32) as f32 - 0.5)
            .collect();
        let kv: Vec<f32> = (0..b * tkv * kvd)
            .map(|_| (rng() >> 32) as f32 / (1u64 << 32) as f32 - 0.5)
            .collect();
        let vv: Vec<f32> = (0..b * tkv * kvd)
            .map(|_| (rng() >> 32) as f32 / (1u64 << 32) as f32 - 0.5)
            .collect();
        // маска: каузальная: j > t → -inf
        let mut mv = vec![0.0f32; b * tq * tkv];
        for t in 0..tq {
            for j in 0..tkv {
                if j > t {
                    mv[t * tkv + j] = f32::NEG_INFINITY;
                }
            }
        }
        let q = backend.from_cpu_f32(&qv, vec![b, tq, d]).unwrap();
        let k = backend.from_cpu_f32(&kv, vec![b, tkv, kvd]).unwrap();
        let v = backend.from_cpu_f32(&vv, vec![b, tkv, kvd]).unwrap();
        let mask = backend.from_cpu_f32(&mv, vec![b, tq, tkv]).unwrap();
        let y = backend.zeros(vec![b, tq, d]).unwrap();
        backend
            .attn_ar(&q, &k, &v, Some(&mask), &y, h, kvh, hd)
            .unwrap();
        let yv = backend.to_cpu_f32(&y).unwrap();
        // CPU-референс
        let scale = 1.0 / (hd as f32).sqrt();
        let n_rep = h / kvh;
        let mut want = vec![0.0f32; b * tq * d];
        for t in 0..tq {
            for hh in 0..h {
                let kvhi = hh / n_rep;
                let mut scores = vec![0.0f32; tkv];
                for j in 0..tkv {
                    let mut acc = 0.0f32;
                    for dd in 0..hd {
                        acc += qv[t * d + hh * hd + dd] * kv[j * kvd + kvhi * hd + dd];
                    }
                    scores[j] = acc * scale + mv[t * tkv + j];
                }
                let mx = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for j in 0..tkv {
                    sum += (scores[j] - mx).exp();
                }
                for dd in 0..hd {
                    let mut acc = 0.0f32;
                    for j in 0..tkv {
                        acc += ((scores[j] - mx).exp() / sum) * vv[j * kvd + kvhi * hd + dd];
                    }
                    want[t * d + hh * hd + dd] = acc;
                }
            }
        }
        for i in 0..yv.len() {
            let dlt = (yv[i] - want[i]).abs();
            assert!(
                dlt < 1e-3,
                "idx {i}: got {} want {} delta {}",
                yv[i],
                want[i],
                dlt
            );
        }
        eprintln!("attn_ar_matches_cpu_reference OK ({} elems)", yv.len());
    }
}

#[cfg(all(test, feature = "metal"))]
mod pp_range_tests {
    use super::test_util::mini_cfg;
    use super::*;
    use crate::metal::MetalBackend;
    use std::collections::BTreeMap;

    /// 7.5 (PP-шардирование): разбиение слоёв [0..k)+[k..N) между двумя
    /// «нодами» (два экземпляра модели на одном бэке) численно равно полному
    /// forward — для КАЖДОЙ границы k. Второй экземпляр исключает совпадение
    /// через общий кэш (и ловит расхождение весов).
    ///
    /// Контракт стадий: незавершённая стадия возвращает СЫРОЙ residual-поток
    /// (`norm_out=false`), нормирует только последняя нода. Без этого
    /// следующая стадия получает уже нормированный вход — те самые 0.48
    /// max-diff, которые держали тест красным (мёртвый флаг `norm_out`).
    #[test]
    fn two_stage_range_equals_full_forward() {
        let c = mini_cfg();
        // weights: ОДИН weights-map → два экземпляра (одинаковые веса) +
        // отдельный бэк на каждый экземпляр не нужен — бэк общий, как у
        // двух стадий на одной машине.
        let (be, mut model_a, mut model_b) = build_two_models(&c);
        let ids = [3u32, 7, 11];
        let t = ids.len();

        // (а) полный forward — эталон.
        model_a.reset_cache(&be).unwrap();
        let x = model_a.embed_forward_test(&be, &ids).unwrap();
        let full = model_a
            .forward_layers_range(&be, x, t, None, None, 0, None, true)
            .unwrap();
        let fa = be.to_cpu_f32(&full).unwrap();

        // (б) все границы: [0..k) отдаёт СЫРОЙ выход, [k..N) нормирует.
        for k in 1..c.n_layers {
            model_a.reset_cache(&be).unwrap();
            let xh = model_a.embed_forward_test(&be, &ids).unwrap();
            let midk = model_a
                .forward_layers_range(&be, xh, t, None, Some(k), 0, None, false)
                .unwrap();
            model_b.reset_cache(&be).unwrap();
            let tk = model_b
                .forward_layers_range(&be, midk, t, None, None, k, None, true)
                .unwrap();
            let tv = be.to_cpu_f32(&tk).unwrap();
            let dk = fa
                .iter()
                .zip(tv.iter())
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(dk < 1e-4, "split@{k} разошёлся с полным forward: {dk}");
        }

        // (в) экземпляр не влияет: тот же полный forward на model_b.
        model_b.reset_cache(&be).unwrap();
        let x_b = model_b.embed_forward_test(&be, &ids).unwrap();
        let full_b = model_b
            .forward_layers_range(&be, x_b, t, None, None, 0, None, true)
            .unwrap();
        let fb = be.to_cpu_f32(&full_b).unwrap();
        let d_inst = fa
            .iter()
            .zip(fb.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(d_inst, 0.0, "два экземпляра одной модели разошлись");
    }

    /// Два экземпляра mini-модели с ОДНИМИ весами (общий weights-map).
    fn build_two_models(c: &Qwen3Config) -> (MetalBackend, Qwen3Model, Qwen3Model) {
        use crate::weights_map::{WeightTensor, WeightsMap};
        let backend = MetalBackend::new().unwrap();
        let mut rng = crate::harness::Lcg::new(777);
        let dim = c.dim;
        let mut t: BTreeMap<String, (Vec<f32>, Vec<usize>)> = BTreeMap::new();
        t.insert("token_embd.weight".into(), {
            let v: Vec<f32> = (0..c.vocab_size * dim).map(|_| rng.next_f32()).collect();
            (v, vec![c.vocab_size, dim])
        });
        for i in 0..c.n_layers {
            let p = format!("blk.{i}.");
            t.insert(format!("{p}attn_norm.weight"), {
                let v: Vec<f32> = (0..dim).map(|_| 0.5 + rng.next_f32() * 0.5).collect();
                (v, vec![dim])
            });
            t.insert(format!("{p}attn_q.weight"), {
                let v: Vec<f32> = (0..c.n_heads * c.head_dim * dim)
                    .map(|_| rng.next_f32() * 0.2 - 0.1)
                    .collect();
                (v, vec![c.n_heads * c.head_dim, dim])
            });
            t.insert(format!("{p}attn_k.weight"), {
                let v: Vec<f32> = (0..c.n_kv_heads * c.head_dim * dim)
                    .map(|_| rng.next_f32() * 0.2 - 0.1)
                    .collect();
                (v, vec![c.n_kv_heads * c.head_dim, dim])
            });
            t.insert(format!("{p}attn_v.weight"), {
                let v: Vec<f32> = (0..c.n_kv_heads * c.head_dim * dim)
                    .map(|_| rng.next_f32() * 0.2 - 0.1)
                    .collect();
                (v, vec![c.n_kv_heads * c.head_dim, dim])
            });
            t.insert(format!("{p}attn_output.weight"), {
                let v: Vec<f32> = (0..dim * c.n_heads * c.head_dim)
                    .map(|_| rng.next_f32() * 0.2 - 0.1)
                    .collect();
                (v, vec![dim, c.n_heads * c.head_dim])
            });
            t.insert(format!("{p}attn_q_norm.weight"), {
                let v: Vec<f32> = (0..c.head_dim)
                    .map(|_| 0.9 + rng.next_f32() * 0.2)
                    .collect();
                (v, vec![c.head_dim])
            });
            t.insert(format!("{p}attn_k_norm.weight"), {
                let v: Vec<f32> = (0..c.head_dim)
                    .map(|_| 0.9 + rng.next_f32() * 0.2)
                    .collect();
                (v, vec![c.head_dim])
            });
            t.insert(format!("{p}ffn_norm.weight"), {
                let v: Vec<f32> = (0..dim).map(|_| 0.5 + rng.next_f32() * 0.5).collect();
                (v, vec![dim])
            });
            t.insert(format!("{p}ffn_gate.weight"), {
                let v: Vec<f32> = (0..c.ffn_dim * dim)
                    .map(|_| rng.next_f32() * 0.2 - 0.1)
                    .collect();
                (v, vec![c.ffn_dim, dim])
            });
            t.insert(format!("{p}ffn_up.weight"), {
                let v: Vec<f32> = (0..c.ffn_dim * dim)
                    .map(|_| rng.next_f32() * 0.2 - 0.1)
                    .collect();
                (v, vec![c.ffn_dim, dim])
            });
            t.insert(format!("{p}ffn_down.weight"), {
                let v: Vec<f32> = (0..dim * c.ffn_dim)
                    .map(|_| rng.next_f32() * 0.2 - 0.1)
                    .collect();
                (v, vec![dim, c.ffn_dim])
            });
        }
        t.insert("output_norm.weight".into(), {
            let v: Vec<f32> = (0..dim).map(|_| 0.5 + rng.next_f32() * 0.5).collect();
            (v, vec![dim])
        });
        t.insert("output.weight".into(), {
            let v: Vec<f32> = (0..c.vocab_size * dim)
                .map(|_| rng.next_f32() * 0.1 - 0.05)
                .collect();
            (v, vec![c.vocab_size, dim])
        });
        let mut bytes: Vec<u8> = Vec::new();
        let mut layout: Vec<(String, Vec<u64>, u64, usize)> = Vec::new();
        for (name, (data, shape)) in &t {
            let off = bytes.len();
            for v in data {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            layout.push((
                name.clone(),
                shape.iter().map(|&d| d as u64).collect(),
                off as u64,
                data.len() * 4,
            ));
        }
        let tensors: Vec<WeightTensor> = layout
            .into_iter()
            .map(|(name, shape, off, len)| WeightTensor {
                name,
                shape,
                format: crate::dtype::WeightFormat::Plain(crate::dtype::Dtype::F32),
                offset: off,
                data: &bytes[off as usize..off as usize + len],
            })
            .collect();
        let wm = WeightsMap {
            arch: "qwen3".into(),
            tensors,
            storage: vec![crate::weights_map::Storage {
                offset: 0,
                data: &bytes,
            }],
        };
        let ma = Qwen3Model::load(&backend, &wm, c.clone()).unwrap();
        let mb = Qwen3Model::load(&backend, &wm, c.clone()).unwrap();
        (backend, ma, mb)
    }
}

// ── Пакетный контракт для ПЛОТНОЙ модели (см. `crate::batch::BatchModel`) ──
// Плотная qwen3 держит один набор KV (`self.caches` + `pos_rope`), поэтому
// слот — это «сташ» этих полей: перед операцией состояние слота подменяет
// состояние модели, после — меняется обратно (std::mem::swap, без копий).
// Так пакетный режим получает ЛЮБАЯ qwen3-совместимая модель, не требуя
// отдельного батчевого forward.
pub struct Qwen3Slot {
    caches: Vec<crate::nn::KvCache>,
    pos_rope: usize,
}

impl Qwen3Slot {
    /// Байты памяти слота (KV-кэши по ёмкости).
    pub fn bytes(&self) -> u64 {
        self.caches
            .iter()
            .map(|c| c.storage_bytes() as u64)
            .sum::<u64>()
    }
    pub fn pos(&self) -> usize {
        self.pos_rope
    }
}

impl Qwen3Model {
    /// Снимок состояния слота: у плотной модели его нет (prefix-кэш работает
    /// через историю `cached`), поэтому тип-заглушка.
    fn with_slot_state<R>(&mut self, slot: &mut Qwen3Slot, f: impl FnOnce(&mut Self) -> R) -> R {
        std::mem::swap(&mut self.caches, &mut slot.caches);
        std::mem::swap(&mut self.pos_rope, &mut slot.pos_rope);
        let r = f(self);
        std::mem::swap(&mut self.caches, &mut slot.caches);
        std::mem::swap(&mut self.pos_rope, &mut slot.pos_rope);
        r
    }
}

impl crate::batch::BatchSlot for Qwen3Slot {
    fn pos(&self) -> usize {
        Qwen3Slot::pos(self)
    }
    fn bytes(&self) -> u64 {
        Qwen3Slot::bytes(self)
    }
}

impl crate::batch::BatchModel for Qwen3Model {
    type Slot = Qwen3Slot;
    type Snap = ();

    fn dim(&self) -> usize {
        self.cfg.dim
    }
    fn max_seq(&self) -> usize {
        self.cfg.rope_max_seq
    }
    fn vocab_size(&self) -> usize {
        self.cfg.vocab_size
    }
    fn new_slot(&self, backend: &dyn Backend) -> Result<Qwen3Slot, BackendError> {
        let mut caches = Vec::with_capacity(self.caches.len());
        for c in &self.caches {
            let g = c.geometry();
            let mut nc = crate::nn::KvCache::new(
                backend,
                g.n_kv_heads,
                g.head_dim,
                g.k_format,
                g.v_format,
                g.rope_theta,
                g.mrope_sections,
            )?;
            nc.set_max_cap(Some(self.cfg.rope_max_seq));
            caches.push(nc);
        }
        Ok(Qwen3Slot {
            caches,
            pos_rope: 0,
        })
    }
    fn slot_snapshot(&self, _backend: &dyn Backend, _slot: &Qwen3Slot) -> Result<(), BackendError> {
        Ok(())
    }
    fn slot_restore(&mut self, _slot: &mut Qwen3Slot, _snap: &()) {}
    fn prefill_slot_chunk_ext(
        &mut self,
        backend: &dyn Backend,
        slot: &mut Qwen3Slot,
        ids: &[u32],
        want_logits: bool,
        want_hidden: bool,
    ) -> Result<(Option<Tensor>, Option<Tensor>), BackendError> {
        // Плотная qwen3 не отдаёт скрытое префилла (это нужно драфтерам,
        // которых у неё в слоте нет), логиты — только если попросили.
        let r = self.with_slot_state(slot, |m| m.prefill_extract_last(backend, ids, &[]));
        let (lg, _) = r?;
        let _ = want_hidden;
        Ok((want_logits.then_some(lg), None))
    }
    fn decode_batch_hidden(
        &mut self,
        backend: &dyn Backend,
        slots: &mut [Qwen3Slot],
        active: &[usize],
        ids: &[u32],
    ) -> Result<(Tensor, Tensor), BackendError> {
        let b = active.len();
        if b == 0 || ids.len() != b {
            return Err(BackendError::Shape(format!(
                "qwen3 batch: {} слотов против {} токенов",
                b,
                ids.len()
            )));
        }
        let v = self.cfg.vocab_size;
        let d = self.cfg.dim;
        let mut host = vec![0f32; b * v];
        for (j, &si) in active.iter().enumerate() {
            let slot = slots
                .get_mut(si)
                .ok_or_else(|| BackendError::Shape(format!("qwen3 batch: нет слота {si}")))?;
            let lg = self.with_slot_state(slot, |m| m.decode(backend, ids[j]))?;
            let row = backend.to_cpu_f32(&lg)?;
            if row.len() < v {
                return Err(BackendError::Shape(format!(
                    "qwen3 batch: логиты {} < vocab {v}",
                    row.len()
                )));
            }
            host[j * v..(j + 1) * v].copy_from_slice(&row[..v]);
        }
        // Скрытое для драфтеров: плотная модель пакетную спекуляцию не
        // поддерживает (MTP/DFlash в слоте — только гибрид), поэтому нули.
        Ok((
            backend.from_cpu_f32(&host, vec![b, v])?,
            backend.zeros(vec![b, d])?,
        ))
    }
    fn prefill_slot_last(
        &mut self,
        backend: &dyn Backend,
        slot: &mut Qwen3Slot,
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        self.with_slot_state(slot, |m| m.prefill_last(backend, ids))
    }
    fn decode_batch_active(
        &mut self,
        backend: &dyn Backend,
        slots: &mut [Qwen3Slot],
        active: &[usize],
        ids: &[u32],
    ) -> Result<Tensor, BackendError> {
        Ok(self.decode_batch_hidden(backend, slots, active, ids)?.0)
    }
    fn decode_step(
        &mut self,
        backend: &dyn Backend,
        slot: &mut Qwen3Slot,
        id: u32,
    ) -> Result<Tensor, BackendError> {
        self.with_slot_state(slot, |m| m.decode(backend, id))
    }
}
