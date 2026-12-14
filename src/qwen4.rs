//! Qwen4-35B-A3B: конфиг и карта весов из NINFER-артефакта (M2.1).
//!
//! Модель гибридная: 40 слоёв, из них 30 GDN (`linear_attention`) и 10 полных
//! (`full_attention`, каждый 4-й), MoE 256 экспертов top-8 + shared, PLE
//! (Engram/ngram) на слое `ple_layer_ids[0]-1`, MTP-слой и гипер-связи
//! (`hc_count` потоков остатка). Конфиг НЕ дублируется в коде: он лежит в
//! манифесте артефакта (`components.text.config`) — единственный источник
//! истины, проверенный конвертером.
//!
//! Имена биндингов — HF-имена чекпойнта (конвертер их сохраняет); карта
//! собирает ожидаемые имена/формы по типу слоя, чтобы тест артефакта падал на
//! любом расхождении раскладки, а загрузчик (M2.4) не гадал.

use crate::ninfer::Ninfer;

/// Конфиг текстовой части Qwen4 (то, что нужно forward'у).
#[derive(Debug, Clone)]
pub struct Qwen4Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv: usize,
    pub head_dim: usize,
    pub full_interval: usize,
    pub n_experts: usize,
    pub top_k: usize,
    pub moe_inter: usize,
    pub shared_inter: usize,
    /// Гипер-связи: число потоков остатка и ранг low-rank микшера.
    pub hc_count: usize,
    pub hc_lowrank: usize,
    /// QSA-индексер (разреженное внимание полных слоёв).
    pub idx_budget: usize,
    pub idx_ratio: usize,
    pub idx_head_dim: usize,
    pub idx_kv_heads: usize,
    pub idx_n_heads: usize,
    /// GDN (линейное внимание).
    pub conv_k: usize,
    pub lin_k_heads: usize,
    pub lin_v_heads: usize,
    pub lin_k_dim: usize,
    pub lin_v_dim: usize,
    /// RoPE: база, доля вращаемых каналов, mrope-секции.
    pub rope_theta: f64,
    pub partial_rotary: f32,
    pub mrope_section: [usize; 3],
    pub eps: f32,
    pub vocab: usize,
    pub eos: u32,
    pub max_pos: usize,
    /// PLE: слой чекпойнта (config 1-based → индекс тензоров), размерность,
    /// ngram-параметры и число шардов таблицы.
    pub ple_layer: usize,
    pub ple_dim: usize,
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_vocab: usize,
    /// Паддинг размера плоской таблицы (make_ngram_vocab_size_divisible_by).
    pub ngram_divisor: usize,
    pub ngram_parts: usize,
    /// output_gate_type == "sigmoid" (иначе silu; см. GDN-норму).
    pub output_gate_sigmoid: bool,
    pub tie_embeddings: bool,
    pub mtp_layers: usize,
}

fn u(v: &serde_json::Value, k: &str) -> Result<usize, String> {
    v.get(k)
        .and_then(|x| x.as_u64())
        .map(|x| x as usize)
        .ok_or_else(|| format!("text_config.{k}: нет или не число"))
}

fn f(v: &serde_json::Value, k: &str) -> Result<f64, String> {
    v.get(k)
        .and_then(|x| x.as_f64())
        .ok_or_else(|| format!("text_config.{k}: нет или не число"))
}

impl Qwen4Config {
    /// Разобрать из манифеста NINFER (`components.text.config`).
    pub fn from_ninfer(n: &Ninfer) -> Result<Self, String> {
        let tc = &n.manifest()["components"]["text"]["config"];
        if !tc.is_object() {
            return Err("манифест: нет components.text.config".into());
        }
        let rope = &tc["rope_parameters"];
        let sec = rope
            .get("mrope_section")
            .and_then(|x| x.as_array())
            .ok_or("rope_parameters.mrope_section: нет")?;
        if sec.len() != 3 {
            return Err(format!("mrope_section: {} значений, ждали 3", sec.len()));
        }
        let ple_ids = tc
            .get("ple_layer_ids")
            .and_then(|x| x.as_array())
            .ok_or("ple_layer_ids: нет")?;
        let ple_first = ple_ids
            .first()
            .and_then(|x| x.as_u64())
            .ok_or("ple_layer_ids: пусто")? as usize;
        let mtp_layers = tc
            .get("mtp")
            .and_then(|m| m.get("num_hidden_layers"))
            .and_then(|x| x.as_u64())
            .unwrap_or(0) as usize;
        Ok(Self {
            hidden: u(tc, "hidden_size")?,
            n_layers: u(tc, "num_hidden_layers")?,
            n_heads: u(tc, "num_attention_heads")?,
            n_kv: u(tc, "num_key_value_heads")?,
            head_dim: u(tc, "head_dim")?,
            full_interval: u(tc, "full_attention_interval")?,
            n_experts: u(tc, "num_experts")?,
            top_k: u(tc, "num_experts_per_tok")?,
            moe_inter: u(tc, "moe_intermediate_size")?,
            shared_inter: u(tc, "shared_expert_intermediate_size")?,
            hc_count: u(tc, "hc_count")?,
            hc_lowrank: u(tc, "hc_lowrank")?,
            idx_budget: u(tc, "indexer_budget")?,
            idx_ratio: u(tc, "indexer_compress_ratio")?,
            idx_head_dim: u(tc, "indexer_head_dim")?,
            idx_kv_heads: u(tc, "indexer_kv_heads")?,
            idx_n_heads: u(tc, "indexer_n_heads")?,
            conv_k: u(tc, "linear_conv_kernel_dim")?,
            lin_k_heads: u(tc, "linear_num_key_heads")?,
            lin_v_heads: u(tc, "linear_num_value_heads")?,
            lin_k_dim: u(tc, "linear_key_head_dim")?,
            lin_v_dim: u(tc, "linear_value_head_dim")?,
            rope_theta: f(rope, "rope_theta")?,
            partial_rotary: f(tc, "partial_rotary_factor")? as f32,
            mrope_section: [
                sec[0].as_u64().unwrap_or(0) as usize,
                sec[1].as_u64().unwrap_or(0) as usize,
                sec[2].as_u64().unwrap_or(0) as usize,
            ],
            eps: f(tc, "rms_norm_eps")? as f32,
            vocab: u(tc, "vocab_size")?,
            eos: u(tc, "eos_token_id")? as u32,
            max_pos: u(tc, "max_position_embeddings")?,
            // config: ple_layer_ids 1-based ([2]); тензоры лежат в layers.1.ple.
            ple_layer: ple_first.saturating_sub(1),
            ple_dim: u(tc, "ple_embed_dim")?,
            ngram_size: u(tc, "ngram_size")?,
            heads_per_ngram: u(tc, "heads_per_ngram")?,
            ngram_vocab: u(tc, "ngram_vocab_size_base")?,
            ngram_divisor: u(tc, "make_ngram_vocab_size_divisible_by")?,
            ngram_parts: u(tc, "split_ngram_parts")?,
            output_gate_sigmoid: tc
                .get("output_gate_type")
                .and_then(|v| v.as_str())
                .map(|s| s == "sigmoid")
                .unwrap_or(false),
            tie_embeddings: tc
                .get("tie_word_embeddings")
                .and_then(|x| x.as_bool())
                .unwrap_or(false),
            mtp_layers,
        })
    }

    /// Полный слой (с QSA/self-attn) или GDN.
    pub fn is_full_attention(&self, layer: usize) -> bool {
        // layer_types в конфиге — тоже источник истины, но правило интервала
        // совпадает с ним на этом чекпойнте; проверяется тестом артефакта.
        (layer + 1) % self.full_interval == 0
    }

    /// Масштаб q/k после RMSNorm голов: у Qwen-family 1/√head_dim.
    pub fn head_scale(&self) -> f32 {
        1.0 / (self.head_dim as f32).sqrt()
    }
}

/// Ожидаемое имя биндинга и его логическая форма.
#[derive(Debug, Clone, PartialEq)]
pub struct Expect {
    pub name: String,
    pub shape: Vec<usize>,
    /// `None` — любой plain-формат (bf16 и т.п.); `Some(fmt)` — точный.
    pub fmt: Option<&'static str>,
}

fn e(name: String, shape: Vec<usize>) -> Expect {
    Expect { name, shape, fmt: None }
}

/// Биндинги слоя независимо от типа: гипер-связи, роутер, shared-эксперт.
fn common_layer_bindings(cfg: &Qwen4Config, i: usize) -> Vec<Expect> {
    let h = cfg.hidden;
    let hc = cfg.hc_count * h;
    let lr = cfg.hc_lowrank;
    let s = cfg.shared_inter;
    let mut v = Vec::new();
    for prefix in ["attn_hyper_connection", "mlp_hyper_connection"] {
        let base = format!("model.language_model.layers.{i}.{prefix}");
        v.push(e(format!("{base}.block_inject_weight.weight"), vec![cfg.hc_count, hc]));
        v.push(e(format!("{base}.hc_norm.weight"), vec![hc]));
        v.push(e(format!("{base}.input_mix_weight_down.weight"), vec![lr, hc]));
        v.push(e(format!("{base}.input_mix_weight_up.weight"), vec![hc, lr]));
    }
    let moe = format!("model.language_model.layers.{i}.mlp");
    v.push(e(format!("{moe}.gate.weight"), vec![cfg.n_experts, h]));
    v.push(e(format!("{moe}.shared_expert.gate_proj.weight"), vec![s, h]));
    v.push(e(format!("{moe}.shared_expert.up_proj.weight"), vec![s, h]));
    v.push(e(format!("{moe}.shared_expert.down_proj.weight"), vec![h, s]));
    v.push(e(format!("{moe}.shared_expert_gate.weight"), vec![1, h]));
    v
}

/// GDN-слой (linear_attention).
pub fn gdn_layer_bindings(cfg: &Qwen4Config, i: usize) -> Vec<Expect> {
    let h = cfg.hidden;
    let kd = cfg.lin_k_dim;
    let vd = cfg.lin_v_dim;
    let qkv = cfg.lin_k_heads * kd * 2 + cfg.lin_v_heads * vd;
    let z = cfg.lin_v_heads * vd;
    let mut v = common_layer_bindings(cfg, i);
    let base = format!("model.language_model.layers.{i}.linear_attn");
    v.push(e(format!("{base}.A_log"), vec![cfg.lin_v_heads]));
    v.push(e(format!("{base}.dt_bias"), vec![cfg.lin_v_heads]));
    v.push(e(format!("{base}.conv1d.weight"), vec![qkv, 1, cfg.conv_k]));
    v.push(e(format!("{base}.in_proj_qkv.weight"), vec![qkv, h]));
    v.push(e(format!("{base}.in_proj_z.weight"), vec![z, h]));
    v.push(e(format!("{base}.in_proj_a.weight"), vec![cfg.lin_v_heads, h]));
    v.push(e(format!("{base}.in_proj_b.weight"), vec![cfg.lin_v_heads, h]));
    v.push(e(format!("{base}.norm.weight"), vec![vd]));
    v.push(e(format!("{base}.out_proj.weight"), vec![h, z]));
    v
}

/// Полный слой (QSA + self-attention).
pub fn full_layer_bindings(cfg: &Qwen4Config, i: usize) -> Vec<Expect> {
    let h = cfg.hidden;
    let hd = cfg.head_dim;
    let q = cfg.n_heads * hd * 2; // q + выходной гейт (output_gate_type=sigmoid)
    let kv = cfg.n_kv * hd;
    let mut v = common_layer_bindings(cfg, i);
    let base = format!("model.language_model.layers.{i}.self_attn");
    v.push(e(format!("{base}.q_proj.weight"), vec![q, h]));
    v.push(e(format!("{base}.k_proj.weight"), vec![kv, h]));
    v.push(e(format!("{base}.v_proj.weight"), vec![kv, h]));
    v.push(e(format!("{base}.o_proj.weight"), vec![h, cfg.n_heads * hd]));
    v.push(e(format!("{base}.q_norm.weight"), vec![hd]));
    v.push(e(format!("{base}.k_norm.weight"), vec![hd]));
    let idx = format!("{base}.indexer");
    v.push(e(
        format!("{idx}.index_qk_proj.weight"),
        vec![cfg.idx_n_heads * cfg.idx_head_dim + cfg.idx_kv_heads * cfg.idx_head_dim, h],
    ));
    v.push(e(format!("{idx}.q_layernorm.weight"), vec![cfg.idx_head_dim]));
    v.push(e(format!("{idx}.k_layernorm.weight"), vec![cfg.idx_head_dim]));
    v
}

/// Банк экспертов: упакованные веса + per-expert global scale и input scale.
pub fn expert_bindings(cfg: &Qwen4Config, i: usize) -> Vec<Expect> {
    let mut v = Vec::new();
    for proj in ["gate_proj", "up_proj", "down_proj"] {
        let (rows, cols) = match proj {
            "down_proj" => (cfg.hidden, cfg.moe_inter),
            _ => (cfg.moe_inter, cfg.hidden),
        };
        let base = format!("model.language_model.layers.{i}.mlp.experts.{proj}");
        v.push(Expect {
            name: format!("{base}.weight"),
            shape: vec![cfg.n_experts, rows, cols],
            fmt: Some("nvfp4_rg16"),
        });
        v.push(Expect {
            name: format!("{base}.weight_scale_2"),
            shape: vec![cfg.n_experts],
            fmt: Some("fp32"),
        });
        v.push(Expect {
            name: format!("{base}.input_scale"),
            shape: vec![cfg.n_experts],
            fmt: Some("fp32"),
        });
    }
    v
}

/// PLE (Engram/ngram) на слое `cfg.ple_layer`.
///
/// У части тензоров размерность — факт чекпойнта, а не вывод из конфига
/// (шарды таблицы, offsets): в `Expect.shape` ноль означает «любой размер»,
/// проверяется только ранг/формат. Так карта не прибивает гвоздями числа,
/// которых нет в конфиге.
pub fn ple_bindings(cfg: &Qwen4Config) -> Vec<Expect> {
    let l = cfg.ple_layer;
    let h = cfg.hidden;
    let base = format!("model.language_model.layers.{l}.ple");
    let mut v = vec![
        e(format!("{base}.conv1d.weight"), vec![4 * h, 1, cfg.conv_k]),
        e(format!("{base}.key_proj.weight"), vec![4 * h, h]),
        e(format!("{base}.value_proj.weight"), vec![h, h]),
        e(format!("{base}.norm_conv.weight"), vec![4 * h]),
        e(format!("{base}.norm_key.weight"), vec![4 * h]),
        e(format!("{base}.norm_query.weight"), vec![4 * h]),
        Expect {
            name: format!("{base}.ple_embedding.ngram_embedding.weight_scale"),
            shape: vec![1],
            fmt: Some("fp32"),
        },
        Expect {
            name: format!("{base}.ple_embedding.ngram_heads_offsets"),
            shape: vec![0],
            fmt: Some("i64"),
        },
        Expect {
            name: format!("{base}.ple_embedding.ngram_heads_vocab_sizes"),
            shape: vec![0],
            fmt: Some("i64"),
        },
        Expect {
            name: format!("{base}.ple_embedding.layer_multipliers"),
            shape: vec![0],
            fmt: Some("i64"),
        },
    ];
    for s in 0..cfg.ngram_parts {
        v.push(Expect {
            name: format!("{base}.ple_embedding.ngram_embedding.shard_{s}.weight"),
            // Ширина ngram-эмбеддинга — 128: ple_dim/16, где 16 — число
            // ngram-голов (длина ngram_heads_offsets в чекпойнте; в конфиге
            // этого числа нет). Число строк — факт чекпойнта (1250028),
            // поэтому строка «любая»; сумма по шардам проверяется загрузчиком.
            shape: vec![0, cfg.ple_dim / 16],
            fmt: Some("f8e4m3"),
        });
    }
    v
}

/// Тензоры вне слоёв: эмбеддинг, финальный микшер HC, lm_head.
pub fn global_bindings(cfg: &Qwen4Config) -> Vec<Expect> {
    let h = cfg.hidden;
    let hc = cfg.hc_count * h;
    vec![
        e("model.language_model.embed_tokens.weight".into(), vec![cfg.vocab, h]),
        e(
            "model.language_model.hyper_connection_mixer.hc_norm.weight".into(),
            vec![hc],
        ),
        e(
            "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight".into(),
            vec![cfg.hc_lowrank, hc],
        ),
        e(
            "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight".into(),
            vec![hc, cfg.hc_lowrank],
        ),
        e("lm_head.weight".into(), vec![cfg.vocab, h]),
    ]
}
