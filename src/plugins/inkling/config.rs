//! Конфигурация Inkling-2 из GGUF-метаданных (`inkling2_loop.*` / `inkling2.*`).
//!
//! Источник истины — ADR-ИНК-1 (`adr_ink_1_inkling2_spec` в SLC): ключи, формы
//! тензоров и семантика сняты с графа llama.cpp v1.1.0
//! (`src/models/inkling2.cpp`, `src/models/inkling2-loop.cpp`,
//! `src/llama-arch.cpp:224-399`). Числа Mini сверены с заголовком
//! `Inkling-2-Mini-AD-IQ3_S.gguf`.
//!
//! RoPE у архитектуры нет: позиции входят через обучаемую относительную
//! таблицу, окно и лог-масштаб `tau`. Цикл: слои `[loop_start, loop_end)`
//! прогоняются `loop_count` раз; в GGUF хранятся только физические слои плюс
//! тензорцы цикла для ядра.

use crate::error::BackendError;
use crate::gguf::{GgufFile, GgufValue};

/// Архитектура циклического варианта (боевой формат файлов Inkling-2).
pub const ARCH_LOOP: &str = "inkling2_loop";
/// Архитектура без цикла (в llama.cpp есть отдельно; у нас — частный случай
/// `loop_count = 1` в `inkling2_loop`-конфиге, но имя файла может быть и такое).
pub const ARCH_PLAIN: &str = "inkling2";

/// Конфигурация модели.
#[derive(Debug, Clone)]
pub struct InklingConfig {
    pub context_length: u32,
    /// E — размерность потока.
    pub embedding_length: u32,
    /// Число физических слоёв (24 у Mini; до раскрытия цикла).
    pub block_count: u32,
    /// Головы запросов на слой.
    pub head_count: Vec<u32>,
    /// Головы KV на слой.
    pub head_count_kv: Vec<u32>,
    /// D — размер головы (key и value у Inkling равны).
    pub key_length: u32,
    pub value_length: u32,
    /// D для SWA-слоёв (если отличается; у Mini совпадает).
    pub key_length_swa: Option<u32>,
    pub value_length_swa: Option<u32>,
    /// eps взвешенных RMSNorm и нормы V.
    pub rms_eps: f32,
    /// L2-клип Q/K: `t·x/max(‖x‖,t)` на голову.
    pub qk_clip: f32,
    /// Относительная таблица: длина Nr.
    pub relative_length: u32,
    /// Xf — экстент таблицы на full-слоях (на SWA-слоях X = W).
    pub relative_extent: u32,
    /// Клип R.
    pub relative_clip: f32,
    /// tau = 1 + alpha·log(max(1, (pos+1)/floor)).
    pub log_scale_floor: u32,
    pub log_scale_alpha: f32,
    /// Окно SWA: ключ на p0 виден запросу на p1 ⇔ p1 − p0 < W.
    pub sliding_window: u32,
    /// true = SWA-слой (паттерн на физический слой).
    pub swa_pattern: Vec<bool>,
    /// Размер attn-res блока: первый слой блока не прибавляет остаток и
    /// заталкивает свой вход в стек памяти.
    pub attn_res_block_size: u32,
    /// K — ядро коротких свёрток (2..64).
    pub shortconv_l_cache: u32,
    /// Словарь: padded (строк в эмбеддинге) и unpadded (реальный; логиты
    /// обрезаются до него).
    pub vocab_size: u32,
    pub vocab_size_unpadded: u32,
    /// MoE: всего экспертов, активных на токень, ширина эксперта.
    pub expert_count: u32,
    pub expert_used_count: u32,
    pub expert_ff: Vec<u32>,
    /// «Situ»-активация: (β·tanh(g/β)·sigmoid(g)) ⊙ (λ·tanh(u/λ)).
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    /// Нормировка весов роутера · route_scale.
    pub expert_weights_scale: f32,
    /// Softcap логитов (0 = выключен).
    pub final_logit_softcapping: f32,
    /// Цикл: слои [loop_start, loop_end) × loop_count проходов.
    pub loop_start: u32,
    pub loop_end: u32,
    pub loop_count: u32,
    /// Ранг гейтов контроллера cross-pass.
    pub gate_rank: u32,
}

impl InklingConfig {
    pub fn is_arch(arch: &str) -> bool {
        arch == ARCH_LOOP || arch == ARCH_PLAIN
    }

    /// Префикс ключей метаданных для архитектуры файла.
    fn prefix(arch: &str) -> &'static str {
        if arch == ARCH_PLAIN {
            "inkling2"
        } else {
            "inkling2_loop"
        }
    }

    /// Разбор метаданных GGUF. Все ключи — по ADR-ИНК-1 §1.
    pub fn from_gguf(file: &GgufFile<'_>) -> Result<Self, BackendError> {
        let arch = file
            .architecture()
            .ok_or_else(|| {
                BackendError::UnsupportedFormat("в GGUF нет ключа general.architecture".into())
            })?
            .to_string();
        if !Self::is_arch(&arch) {
            return Err(BackendError::UnsupportedFormat(format!(
                "InklingConfig::from_gguf: архитектура «{arch}» — ожидалась {ARCH_LOOP} или {ARCH_PLAIN}"
            )));
        }
        let p = Self::prefix(&arch);
        let k = |name: &str| format!("{p}.{name}");

        let block_count =
            kv_u32(file, &k("block_count")).ok_or_else(|| missing(&k("block_count")))?;
        let embedding_length =
            kv_u32(file, &k("embedding_length")).ok_or_else(|| missing(&k("embedding_length")))?;
        let context_length =
            kv_u32(file, &k("context_length")).ok_or_else(|| missing(&k("context_length")))?;

        let head_count = kv_u32_vec(file, &k("attention.head_count"), block_count as usize)?;
        let head_count_kv = kv_u32_vec(file, &k("attention.head_count_kv"), block_count as usize)?;

        // D: ключ есть у Mini; у llama.cpp дефолт E/H.
        let default_d = embedding_length / head_count[0];
        let key_length = kv_u32(file, &k("attention.key_length")).unwrap_or(default_d);
        let value_length = kv_u32(file, &k("attention.value_length")).unwrap_or(default_d);
        let key_length_swa = kv_u32(file, &k("attention.key_length_swa"));
        let value_length_swa = kv_u32(file, &k("attention.value_length_swa"));

        let rms_eps = kv_f32(file, &k("attention.layer_norm_rms_epsilon"))
            .ok_or_else(|| missing(&k("attention.layer_norm_rms_epsilon")))?;
        let qk_clip = kv_f32(file, &k("attention.qk_clip"))
            .ok_or_else(|| missing(&k("attention.qk_clip")))?;
        let relative_length = kv_u32(file, &k("attention.relative_length"))
            .ok_or_else(|| missing(&k("attention.relative_length")))?;
        let relative_extent = kv_u32(file, &k("attention.relative_extent"))
            .ok_or_else(|| missing(&k("attention.relative_extent")))?;
        let relative_clip = kv_f32(file, &k("attention.relative_clip"))
            .ok_or_else(|| missing(&k("attention.relative_clip")))?;
        let log_scale_floor = kv_u32(file, &k("attention.log_scale_floor"))
            .ok_or_else(|| missing(&k("attention.log_scale_floor")))?;
        let log_scale_alpha = kv_f32(file, &k("attention.log_scale_alpha"))
            .ok_or_else(|| missing(&k("attention.log_scale_alpha")))?;
        let sliding_window = kv_u32(file, &k("attention.sliding_window"))
            .ok_or_else(|| missing(&k("attention.sliding_window")))?;
        let swa_pattern = kv_bool_vec(
            file,
            &k("attention.sliding_window_pattern"),
            block_count as usize,
        )?;

        let attn_res_block_size = kv_u32(file, &k("attn_res.block_size"))
            .ok_or_else(|| missing(&k("attn_res.block_size")))?;
        let shortconv_l_cache = kv_u32(file, &k("shortconv.l_cache"))
            .ok_or_else(|| missing(&k("shortconv.l_cache")))?;
        if !(2..=64).contains(&shortconv_l_cache) {
            return Err(BackendError::UnsupportedFormat(format!(
                "{p}.shortconv.l_cache = {shortconv_l_cache} вне диапазона 2..=64 (по llama.cpp)"
            )));
        }

        let vocab_size = kv_u32(file, &k("vocab_size")).ok_or_else(|| missing(&k("vocab_size")))?;
        let vocab_size_unpadded = kv_u32(file, &k("vocab_size_unpadded"))
            .ok_or_else(|| missing(&k("vocab_size_unpadded")))?;

        let expert_count =
            kv_u32(file, &k("expert_count")).ok_or_else(|| missing(&k("expert_count")))?;
        let expert_used_count = kv_u32(file, &k("expert_used_count"))
            .ok_or_else(|| missing(&k("expert_used_count")))?;
        let expert_ff =
            match kv_u32_vec(file, &k("expert_feed_forward_length"), block_count as usize) {
                Ok(v) => v,
                Err(_) => {
                    // llama.cpp допускает и общий u32; у Mini он одинаковый по слоям.
                    let f = kv_u32(file, &k("expert_feed_forward_length"))
                        .ok_or_else(|| missing(&k("expert_feed_forward_length")))?;
                    vec![f; block_count as usize]
                }
            };
        let situ_beta = kv_f32(file, &k("activation.situ_beta"))
            .ok_or_else(|| missing(&k("activation.situ_beta")))?;
        let situ_linear_beta = kv_f32(file, &k("activation.situ_linear_beta"))
            .ok_or_else(|| missing(&k("activation.situ_linear_beta")))?;
        let expert_weights_scale = kv_f32(file, &k("expert_weights_scale")).unwrap_or(0.0);
        let final_logit_softcapping = kv_f32(file, &k("final_logit_softcapping")).unwrap_or(0.0);

        // Цикл: без ключей — 1 проход; с ключами — валидация как в llama.cpp
        // (start > 0, границы кратны размеру блока, end ≤ block_count).
        let loop_count = kv_u32(file, &k("loop.count")).unwrap_or(1);
        let (loop_start, loop_end) = if loop_count > 1 {
            let start = kv_u32(file, &k("loop.start")).ok_or_else(|| missing(&k("loop.start")))?;
            let end = kv_u32(file, &k("loop.end")).ok_or_else(|| missing(&k("loop.end")))?;
            if start == 0 {
                return Err(BackendError::UnsupportedFormat(format!(
                    "{p}.loop.start = 0 запрещено (цикл не может начинаться со слоя 0)"
                )));
            }
            if end > block_count {
                return Err(BackendError::UnsupportedFormat(format!(
                    "{p}.loop.end = {end} > block_count = {block_count}"
                )));
            }
            for (name, v) in [("loop.start", start), ("loop.end", end)] {
                if v % attn_res_block_size != 0 {
                    return Err(BackendError::UnsupportedFormat(format!(
                        "{p}.{name} = {v} не кратно attn_res.block_size = {attn_res_block_size}"
                    )));
                }
            }
            (start, end)
        } else {
            (0, 0)
        };
        let gate_rank = if loop_count > 1 {
            kv_u32(file, &k("loop.gate_rank")).ok_or_else(|| missing(&k("loop.gate_rank")))?
        } else {
            0
        };

        let cfg = Self {
            context_length,
            embedding_length,
            block_count,
            head_count,
            head_count_kv,
            key_length,
            value_length,
            key_length_swa,
            value_length_swa,
            rms_eps,
            qk_clip,
            relative_length,
            relative_extent,
            relative_clip,
            log_scale_floor,
            log_scale_alpha,
            sliding_window,
            swa_pattern,
            attn_res_block_size,
            shortconv_l_cache,
            vocab_size,
            vocab_size_unpadded,
            expert_count,
            expert_used_count,
            expert_ff,
            situ_beta,
            situ_linear_beta,
            expert_weights_scale,
            final_logit_softcapping,
            loop_start,
            loop_end,
            loop_count,
            gate_rank,
        };
        cfg.validate()?;
        Ok(cfg)
    }

    fn validate(&self) -> Result<(), BackendError> {
        if self.head_count.len() != self.block_count as usize
            || self.head_count_kv.len() != self.block_count as usize
            || self.swa_pattern.len() != self.block_count as usize
            || self.expert_ff.len() != self.block_count as usize
        {
            return Err(BackendError::UnsupportedFormat(
                "пер-слойные массивы конфига не совпадают с block_count".into(),
            ));
        }
        if self.expert_used_count == 0 || self.expert_used_count > self.expert_count {
            return Err(BackendError::UnsupportedFormat(format!(
                "expert_used_count = {} вне 1..=expert_count = {}",
                self.expert_used_count, self.expert_count
            )));
        }
        if self.loop_count == 0 {
            return Err(BackendError::UnsupportedFormat(
                "loop_count = 0 — минимум один проход".into(),
            ));
        }
        Ok(())
    }

    /// Число посещений слоёв (слотов KV и conv-состояния).
    pub fn n_visits(&self) -> u32 {
        self.block_count + (self.loop_count.saturating_sub(1)) * self.loop_len()
    }

    /// Длина циклического ядра.
    pub fn loop_len(&self) -> u32 {
        if self.loop_count > 1 {
            self.loop_end - self.loop_start
        } else {
            0
        }
    }

    /// Физический слой для слота посещения: слоты ≥ block_count отображаются
    /// в `loop_start + (il − block_count) % loop_len` (ADR-ИНК-1 §4).
    pub fn slot_layer(&self, visit: u32) -> u32 {
        if visit < self.block_count {
            visit
        } else {
            self.loop_start + (visit - self.block_count) % self.loop_len()
        }
    }

    pub fn is_swa(&self, physical_layer: u32) -> bool {
        self.swa_pattern[physical_layer as usize]
    }

    /// D головы для слота (SWA-переопределение, если задано).
    pub fn key_len_for(&self, physical_layer: u32) -> u32 {
        if self.is_swa(physical_layer) {
            self.key_length_swa.unwrap_or(self.key_length)
        } else {
            self.key_length
        }
    }

    pub fn value_len_for(&self, physical_layer: u32) -> u32 {
        if self.is_swa(physical_layer) {
            self.value_length_swa.unwrap_or(self.value_length)
        } else {
            self.value_length
        }
    }

    /// Размерность каналов коротких свёрток: max(2G + 2E) по слоям (ADR §1).
    pub fn n_sconv_channels(&self) -> u32 {
        let mut max = 0u32;
        for l in 0..self.block_count {
            let g = self.head_count_kv[l as usize] * self.value_len_for(l);
            max = max.max(2 * g + 2 * self.embedding_length);
        }
        max
    }

    /// Имена тензоров модели (глобальные + физические слои + цикл) — план
    /// загрузки и валидации весов (ADR-ИНК-1 §2).
    pub fn tensor_plan(&self) -> Vec<String> {
        let mut names = Vec::new();
        for t in [
            "token_embd.weight",
            "token_embd_norm.weight",
            "output.weight",
            "output_norm.weight",
            "output_res_query.weight",
        ] {
            names.push(t.to_string());
        }
        for i in 0..self.block_count {
            let mut layer = vec![
                "attn_q",
                "attn_k",
                "attn_v",
                "attn_output",
                "attn_gate",
                "attn_rel",
                "attn_rel_bias",
                "attn_q_clip",
                "attn_rel_clip",
                "attn_sink_proj",
                "attn_k_conv",
                "attn_v_conv",
                "attn_post_conv",
                "ffn_post_conv",
                "ffn_res_query",
                "ffn_norm",
                "ffn_gate_inp",
                "ffn_gate_up_exps",
                "ffn_down_exps",
            ];
            if self.is_swa(i) {
                layer.push("attn_norm");
            } else {
                layer.extend([
                    "attn_k_conv_proj",
                    "attn_v_conv_proj",
                    "attn_q_inp_norm",
                    "attn_k_inp_norm",
                    "attn_v_inp_norm",
                ]);
            }
            if i > 0 {
                layer.push("attn_res_query");
            }
            for t in layer {
                names.push(format!("blk.{i}.{t}.weight"));
            }
            names.push(format!("blk.{i}.ffn_gate_inp.weight"));
            if i == 0 {
                // exp_probs_b.bias — опциональный; plan его не требует.
            }
        }
        if self.loop_count > 1 {
            for i in self.loop_start..self.loop_end {
                for t in [
                    "loop_msg_query.weight",
                    "loop_q_ctrl_down.weight",
                    "loop_q_ctrl_gain.weight",
                    "loop_q_ctrl_forget.weight",
                    "loop_k_ctrl_down.weight",
                    "loop_k_ctrl_gain.weight",
                    "loop_k_ctrl_forget.weight",
                    "loop_v_ctrl_down.weight",
                    "loop_v_ctrl_gain.weight",
                    "loop_v_ctrl_forget.weight",
                    "loop_ffn_ctrl_down.weight",
                    "loop_ffn_ctrl_gain.weight",
                    "loop_ffn_ctrl_forget.weight",
                ] {
                    names.push(format!("blk.{i}.{t}"));
                }
            }
        }
        names
    }
}

fn missing(key: &str) -> BackendError {
    BackendError::UnsupportedFormat(format!("в GGUF нет ключа {key}"))
}

fn kv_u32(file: &GgufFile<'_>, key: &str) -> Option<u32> {
    match file.get(key)? {
        GgufValue::U32(x) => Some(*x),
        GgufValue::I32(x) => (*x >= 0).then_some(*x as u32),
        GgufValue::U64(x) => u32::try_from(*x).ok(),
        GgufValue::I64(x) => (*x >= 0).then_some(*x as u32),
        _ => None,
    }
}

fn kv_f32(file: &GgufFile<'_>, key: &str) -> Option<f32> {
    match file.get(key)? {
        GgufValue::F32(x) => Some(*x),
        GgufValue::F64(x) => Some(*x as f32),
        _ => None,
    }
}

/// Скаляр или массив длиной `expect`; скаляр размножается на слои.
fn kv_u32_vec(file: &GgufFile<'_>, key: &str, expect: usize) -> Result<Vec<u32>, BackendError> {
    fn as_u32(v: &GgufValue) -> Option<u32> {
        match v {
            GgufValue::U32(x) => Some(*x),
            GgufValue::I32(x) => (*x >= 0).then_some(*x as u32),
            GgufValue::U64(x) => u32::try_from(*x).ok(),
            GgufValue::I64(x) => (*x >= 0).then_some(*x as u32),
            _ => None,
        }
    }
    match file.get(key) {
        Some(GgufValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let x = as_u32(item).ok_or_else(|| {
                    BackendError::UnsupportedFormat(format!("{key}: не u32 в массиве"))
                })?;
                out.push(x);
            }
            if out.len() != expect {
                return Err(BackendError::UnsupportedFormat(format!(
                    "{key}: длина {} ≠ {expect}",
                    out.len()
                )));
            }
            Ok(out)
        }
        Some(v) => {
            let scalar = as_u32(v)
                .ok_or_else(|| BackendError::UnsupportedFormat(format!("{key}: не u32")))?;
            Ok(vec![scalar; expect])
        }
        None => Err(missing(key)),
    }
}

fn kv_bool_vec(file: &GgufFile<'_>, key: &str, expect: usize) -> Result<Vec<bool>, BackendError> {
    match file.get(key) {
        Some(GgufValue::Array(items)) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                match item {
                    GgufValue::Bool(b) => out.push(*b),
                    _ => {
                        return Err(BackendError::UnsupportedFormat(format!(
                            "{key}: не bool в массиве"
                        )));
                    }
                }
            }
            if out.len() != expect {
                return Err(BackendError::UnsupportedFormat(format!(
                    "{key}: длина {} ≠ {expect}",
                    out.len()
                )));
            }
            Ok(out)
        }
        Some(v) => match v {
            GgufValue::Bool(b) => Ok(vec![*b; expect]),
            _ => Err(BackendError::UnsupportedFormat(format!("{key}: не bool"))),
        },
        None => Err(missing(key)),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Реальный заголовок AD-IQ3_S против ADR-ИНК-1 §1–§2 (сверка с
    /// «Актуализацией» в ADR). Гейт: INFER_INKLING_TEST_GGUF.
    #[test]
    fn real_gguf_header_matches_adr() {
        let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            return;
        };
        let f = std::fs::File::open(&path).expect("GGUF открывается");
        let buf = unsafe { memmap2::Mmap::map(&f).expect("mmap") };
        let file = crate::gguf::parse(&buf).expect("GGUF разбирается");

        let cfg = InklingConfig::from_gguf(&file).expect("конфиг разбирается");
        assert_eq!(cfg.embedding_length, 2304);
        assert_eq!(cfg.block_count, 24);
        assert_eq!(cfg.key_length, 128);
        assert_eq!(cfg.value_length, 128);
        assert_eq!(cfg.shortconv_l_cache, 4);
        assert_eq!(cfg.relative_length, 16);
        assert_eq!(cfg.relative_extent, 1024);
        assert_eq!(cfg.sliding_window, 1024);
        assert_eq!(cfg.expert_count, 128);
        assert_eq!(cfg.expert_used_count, 8);
        assert_eq!(cfg.expert_ff[0], 1152);
        assert_eq!(cfg.situ_beta, 4.0);
        assert_eq!(cfg.situ_linear_beta, 25.0);
        assert_eq!(cfg.expert_weights_scale, 8.0);
        assert!((cfg.qk_clip - 22.627_417).abs() < 1e-3);
        assert_eq!(cfg.relative_clip, 8.0);
        assert_eq!(cfg.log_scale_floor, 8192);
        assert!((cfg.log_scale_alpha - 0.1).abs() < 1e-6);
        assert_eq!(cfg.attn_res_block_size, 6);
        assert_eq!(cfg.gate_rank, 64);
        assert_eq!((cfg.loop_start, cfg.loop_end, cfg.loop_count), (6, 18, 3));
        assert_eq!(cfg.vocab_size, 201_024);
        assert_eq!(cfg.vocab_size_unpadded, 200_058);
        assert_eq!(cfg.rms_eps, 1e-6);
        assert_eq!(cfg.n_visits(), 48);
        assert_eq!(cfg.n_sconv_channels(), 2 * (8 * 128) + 2 * 2304);

        // SWA-паттерн Mini: слои 5/11/17/23 — full, остальные SWA.
        for l in 0..24u32 {
            assert_eq!(
                cfg.is_swa(l),
                !matches!(l, 5 | 11 | 17 | 23),
                "слой {l}: паттерн SWA"
            );
            assert_eq!(cfg.key_len_for(l), 128);
        }

        // План тензоров §2: каждое запланированное имя есть в файле.
        let names: std::collections::HashSet<&str> =
            file.tensors.iter().map(|t| t.name.as_str()).collect();
        for planned in cfg.tensor_plan() {
            assert!(
                names.contains(planned.as_str()),
                "плана нет в файле: {planned}"
            );
        }
        // Ключевые формы (GGUF ne-порядок, ne0 — fastest).
        let dims = |name: &str| -> Vec<u64> {
            file.tensors
                .iter()
                .find(|t| t.name == name)
                .unwrap_or_else(|| panic!("нет тензора {name}"))
                .dims
                .clone()
        };
        assert_eq!(dims("token_embd.weight"), vec![2304, 201_024]);
        assert_eq!(dims("blk.0.attn_q.weight"), vec![2304, 3072]); // E × D·H
        assert_eq!(dims("blk.0.attn_k.weight"), vec![2304, 1024]); // E × G
        assert_eq!(dims("blk.0.attn_rel.weight"), vec![2304, 384]); // E × Nr·H
        assert_eq!(dims("blk.0.ffn_gate_up_exps.weight"), vec![2304, 2304, 128]);
        assert_eq!(dims("blk.0.ffn_down_exps.weight"), vec![1152, 2304, 128]);
        assert_eq!(dims("blk.0.attn_k_conv.weight"), vec![4, 1024]); // K × G
        assert_eq!(dims("blk.6.loop_msg_query.weight"), vec![2304, 4]);
        assert_eq!(dims("blk.6.loop_q_ctrl_down.weight"), vec![4608, 64]); // 2E × rank
        // SWA-слой: attn_norm есть, inp-норм нет; full-слой — наоборот.
        assert!(names.contains("blk.0.attn_norm.weight"));
        assert!(!names.contains("blk.0.attn_q_inp_norm.weight"));
        assert!(!names.contains("blk.5.attn_norm.weight"));
        assert!(names.contains("blk.5.attn_q_inp_norm.weight"));
    }
}
