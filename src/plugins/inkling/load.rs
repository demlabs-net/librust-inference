//! Загрузка весов Inkling-2 из GGUF в host-f32 (оракул/этап 1.2).
//!
//! Формы — по ADR-ИНК-1 §2: GGUF `ne0` — fastest, логически это cols;
//! `dequant_f32` отдаёт элементы в логическом порядке (row-major,
//! длина строки = ne0), поэтому 3-Д эксперты `[E, 2F, S]` / `[F, E, S]`
//! лежат послойно-непрерывно: срез эксперта `e` — `data[e*n .. (e+1)*n]`.

use crate::error::BackendError;
use crate::weights_map::{WeightsMap, dequant_f32};

use super::config::InklingConfig;

/// Веса одного физического слоя. `Option` — по типу слоя (SWA/full) и индексу.
#[derive(Debug, Clone)]
pub struct LayerWeights {
    pub attn_q: Vec<f32>,
    pub attn_k: Vec<f32>,
    pub attn_v: Vec<f32>,
    pub attn_output: Vec<f32>,
    pub attn_gate: Vec<f32>,
    pub attn_rel: Vec<f32>,
    pub attn_rel_bias: Vec<f32>,
    pub q_clip: Vec<f32>,
    pub rel_clip: Vec<f32>,
    pub sink_proj: Vec<f32>,
    pub k_conv: Vec<f32>,
    pub v_conv: Vec<f32>,
    /// Только full-слой: динамические веса кранов свёрток K/V ([E, K·Hkv]).
    pub k_conv_proj: Option<Vec<f32>>,
    pub v_conv_proj: Option<Vec<f32>>,
    pub attn_post_conv: Vec<f32>,
    pub ffn_post_conv: Vec<f32>,
    /// Только SWA-слой.
    pub attn_norm: Option<Vec<f32>>,
    /// Только full-слой.
    pub q_inp_norm: Option<Vec<f32>>,
    pub k_inp_norm: Option<Vec<f32>>,
    pub v_inp_norm: Option<Vec<f32>>,
    /// i > 0: [E] (SWA) или [E·3] (full).
    pub attn_res_query: Option<Vec<f32>>,
    pub ffn_res_query: Vec<f32>,
    pub ffn_norm: Vec<f32>,
    pub gate_inp: Vec<f32>,
    pub exp_probs_bias: Option<Vec<f32>>,
    /// `[S][2F][E]`: gate — строки [0, F), up — [F, 2F).
    pub gate_up_exps: Vec<f32>,
    /// `[S][F][E]`: строка эксперта — ширина E.
    pub down_exps: Vec<f32>,
}

/// Тензоры цикла для ядра `[loop_start, loop_end)`.
#[derive(Debug, Clone)]
pub struct LoopWeights {
    pub msg_query: Vec<f32>,
    /// 4 гейта (q, k, v, ffn) × (down [2E, rank], gain [rank, E], forget [rank, E]).
    pub ctrl_down: [Vec<f32>; 4],
    pub ctrl_gain: [Vec<f32>; 4],
    pub ctrl_forget: [Vec<f32>; 4],
}

/// Все веса модели (host f32).
#[derive(Debug, Clone)]
pub struct InklingWeights {
    pub embed: Vec<f32>,
    pub embed_norm: Vec<f32>,
    pub out: Vec<f32>,
    pub out_norm: Vec<f32>,
    pub out_res_query: Vec<f32>,
    pub layers: Vec<LayerWeights>,
    pub loops: Vec<LoopWeights>,
}

fn t32(map: &WeightsMap<'_>, name: &str) -> Result<Vec<f32>, BackendError> {
    let t = map.get(name).ok_or_else(|| {
        BackendError::UnsupportedFormat(format!("Inkling: в GGUF нет тензора {name}"))
    })?;
    Ok(dequant_f32(t))
}

fn t32_opt(map: &WeightsMap<'_>, name: &str) -> Option<Vec<f32>> {
    map.get(name).map(dequant_f32)
}

/// Загрузить все веса по плану конфига. Формат — любой, который умеет
/// `dequant_f32` (фикстура F32; боевой IQ3_S: gate_up IQ3_S, down IQ4_NL,
/// остальное Q8_0).
pub fn load_f32(map: &WeightsMap<'_>, cfg: &InklingConfig) -> Result<InklingWeights, BackendError> {
    let mut layers = Vec::with_capacity(cfg.block_count as usize);
    for i in 0..cfg.block_count {
        layers.push(load_layer(map, cfg, i)?);
    }
    let _ = ();
    let loops = load_loops(map, cfg)?;
    Ok(InklingWeights {
        embed: t32(map, "token_embd.weight")?,
        embed_norm: t32(map, "token_embd_norm.weight")?,
        out: t32(map, "output.weight")?,
        out_norm: t32(map, "output_norm.weight")?,
        out_res_query: t32(map, "output_res_query.weight")?,
        layers,
        loops,
    })
}

/// Один физический слой.
fn load_layer(
    map: &WeightsMap<'_>,
    cfg: &InklingConfig,
    i: u32,
) -> Result<LayerWeights, BackendError> {
    {
        let b = |t: &str| format!("blk.{i}.{t}");
        let swa = cfg.is_swa(i);
        Ok(LayerWeights {
            attn_q: t32(map, &b("attn_q.weight"))?,
            attn_k: t32(map, &b("attn_k.weight"))?,
            attn_v: t32(map, &b("attn_v.weight"))?,
            attn_output: t32(map, &b("attn_output.weight"))?,
            attn_gate: t32(map, &b("attn_gate.weight"))?,
            attn_rel: t32(map, &b("attn_rel.weight"))?,
            attn_rel_bias: t32(map, &b("attn_rel_bias.weight"))?,
            q_clip: t32(map, &b("attn_q_clip.weight"))?,
            rel_clip: t32(map, &b("attn_rel_clip.weight"))?,
            sink_proj: t32(map, &b("attn_sink_proj.weight"))?,
            k_conv: t32(map, &b("attn_k_conv.weight"))?,
            v_conv: t32(map, &b("attn_v_conv.weight"))?,
            k_conv_proj: if swa {
                None
            } else {
                Some(t32(map, &b("attn_k_conv_proj.weight"))?)
            },
            v_conv_proj: if swa {
                None
            } else {
                Some(t32(map, &b("attn_v_conv_proj.weight"))?)
            },
            attn_post_conv: t32(map, &b("attn_post_conv.weight"))?,
            ffn_post_conv: t32(map, &b("ffn_post_conv.weight"))?,
            attn_norm: if swa {
                Some(t32(map, &b("attn_norm.weight"))?)
            } else {
                None
            },
            q_inp_norm: if swa {
                None
            } else {
                Some(t32(map, &b("attn_q_inp_norm.weight"))?)
            },
            k_inp_norm: if swa {
                None
            } else {
                Some(t32(map, &b("attn_k_inp_norm.weight"))?)
            },
            v_inp_norm: if swa {
                None
            } else {
                Some(t32(map, &b("attn_v_inp_norm.weight"))?)
            },
            attn_res_query: if i > 0 {
                Some(t32(map, &b("attn_res_query.weight"))?)
            } else {
                None
            },
            ffn_res_query: t32(map, &b("ffn_res_query.weight"))?,
            ffn_norm: t32(map, &b("ffn_norm.weight"))?,
            gate_inp: t32(map, &b("ffn_gate_inp.weight"))?,
            exp_probs_bias: t32_opt(map, &b("exp_probs_b.bias")),
            gate_up_exps: t32(map, &b("ffn_gate_up_exps.weight"))?,
            down_exps: t32(map, &b("ffn_down_exps.weight"))?,
        })
    }
}

/// Тензоры цикла (по слою ядра).
fn load_loops(map: &WeightsMap<'_>, cfg: &InklingConfig) -> Result<Vec<LoopWeights>, BackendError> {
    let mut loops = Vec::with_capacity(cfg.loop_len() as usize);
    if cfg.loop_count > 1 {
        for i in cfg.loop_start..cfg.loop_end {
            let b = |t: &str| format!("blk.{i}.{t}");
            loops.push(LoopWeights {
                msg_query: t32(map, &b("loop_msg_query.weight"))?,
                ctrl_down: [
                    t32(map, &b("loop_q_ctrl_down.weight"))?,
                    t32(map, &b("loop_k_ctrl_down.weight"))?,
                    t32(map, &b("loop_v_ctrl_down.weight"))?,
                    t32(map, &b("loop_ffn_ctrl_down.weight"))?,
                ],
                ctrl_gain: [
                    t32(map, &b("loop_q_ctrl_gain.weight"))?,
                    t32(map, &b("loop_k_ctrl_gain.weight"))?,
                    t32(map, &b("loop_v_ctrl_gain.weight"))?,
                    t32(map, &b("loop_ffn_ctrl_gain.weight"))?,
                ],
                ctrl_forget: [
                    t32(map, &b("loop_q_ctrl_forget.weight"))?,
                    t32(map, &b("loop_k_ctrl_forget.weight"))?,
                    t32(map, &b("loop_v_ctrl_forget.weight"))?,
                    t32(map, &b("loop_ffn_ctrl_forget.weight"))?,
                ],
            });
        }
    }
    Ok(loops)
}

/// Веса ТОЛЬКО указанных слоёв (остальные — нули нужных форм): сверка на
/// боевой модели, где полный `load_f32` = ~100 ГБ f32.
pub fn load_f32_subset(
    map: &WeightsMap<'_>,
    cfg: &InklingConfig,
    only: &[usize],
) -> Result<InklingWeights, BackendError> {
    let mut layers = Vec::with_capacity(cfg.block_count as usize);
    for i in 0..cfg.block_count {
        if only.contains(&(i as usize)) {
            layers.push(load_layer(map, cfg, i)?);
        } else {
            layers.push(zero_layer(cfg, i));
        }
    }
    Ok(InklingWeights {
        embed: t32(map, "token_embd.weight")?,
        embed_norm: t32(map, "token_embd_norm.weight")?,
        out: t32(map, "output.weight")?,
        out_norm: t32(map, "output_norm.weight")?,
        out_res_query: t32(map, "output_res_query.weight")?,
        layers,
        loops: load_loops(map, cfg)?,
    })
}

/// Нулевой слой нужных форм (для `load_f32_subset`).
fn zero_layer(cfg: &InklingConfig, i: u32) -> LayerWeights {
    let iu = i as usize;
    let e = cfg.embedding_length as usize;
    let h = cfg.head_count[iu] as usize;
    let hkv = cfg.head_count_kv[iu] as usize;
    let d = cfg.key_length as usize;
    let nr = cfg.relative_length as usize;
    let f = cfg.expert_ff[iu] as usize;
    let s_exp = cfg.expert_count as usize;
    let kc = cfg.shortconv_l_cache as usize;
    let swa = cfg.is_swa(i);
    let z = |n: usize| vec![0.0f32; n];
    LayerWeights {
        attn_q: z(h * d * e),
        attn_k: z(hkv * d * e),
        attn_v: z(hkv * d * e),
        attn_output: z(e * h * d),
        attn_gate: z(h * d * e),
        attn_rel: z(h * nr * e),
        attn_rel_bias: z(cfg.relative_extent as usize * nr),
        q_clip: z(h * d),
        rel_clip: z(h * nr),
        sink_proj: z(h * e),
        k_conv: z(hkv * d * kc),
        v_conv: z(hkv * d * kc),
        k_conv_proj: if swa { None } else { Some(z(kc * hkv * e)) },
        v_conv_proj: if swa { None } else { Some(z(kc * hkv * e)) },
        attn_post_conv: z(e * kc),
        ffn_post_conv: z(e * kc),
        attn_norm: if swa { Some(z(e)) } else { None },
        q_inp_norm: if swa { None } else { Some(z(e)) },
        k_inp_norm: if swa { None } else { Some(z(e)) },
        v_inp_norm: if swa { None } else { Some(z(e)) },
        attn_res_query: if i > 0 { Some(z(e)) } else { None },
        ffn_res_query: z(e),
        ffn_norm: z(e),
        gate_inp: z(s_exp * e),
        exp_probs_bias: None,
        gate_up_exps: z(s_exp * 2 * f * e),
        down_exps: z(s_exp * e * f),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf;

    fn fixture_path() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("mini-inkling.gguf")
    }

    fn load_fixture() -> (InklingConfig, InklingWeights) {
        let f = std::fs::File::open(fixture_path()).expect("фикстура открывается");
        let buf = unsafe { memmap2::Mmap::map(&f).expect("mmap") };
        let file = gguf::parse(&buf).expect("GGUF разбирается");
        let cfg = InklingConfig::from_gguf(&file).expect("конфиг");
        let map = crate::weights_map::WeightsMap::from_gguf(&file).expect("карта весов");
        let w = load_f32(&map, &cfg).expect("веса");
        (cfg, w)
    }

    #[test]
    fn fixture_loads_with_expected_shapes() {
        let (cfg, w) = load_fixture();
        let e = cfg.embedding_length as usize; // 64
        let s = cfg.expert_count as usize; // 8
        let f = cfg.expert_ff[0] as usize; // 32
        let vocab = cfg.vocab_size as usize; // 96

        assert_eq!(w.embed.len(), vocab * e);
        assert_eq!(w.out.len(), vocab * e);
        assert_eq!(w.out_norm.len(), e);
        assert_eq!(w.layers.len(), cfg.block_count as usize);

        // attn_q: [rows=D·H=128, cols=E=64]
        let d_h = cfg.key_length as usize * cfg.head_count[0] as usize;
        assert_eq!(w.layers[0].attn_q.len(), d_h * e);
        // attn_rel: [rows=Nr·H=32, cols=E]
        let nr_h = cfg.relative_length as usize * cfg.head_count[0] as usize;
        assert_eq!(w.layers[0].attn_rel.len(), nr_h * e);
        // эксперты: [S][2F][E] и [S][F·E]
        assert_eq!(w.layers[0].gate_up_exps.len(), s * 2 * f * e);
        assert_eq!(w.layers[0].down_exps.len(), s * f * e);
        // роутер: [rows=S=8, cols=E] — f32
        assert_eq!(w.layers[0].gate_inp.len(), s * e);

        // Тип слоя: 0 — SWA (attn_norm), 2 — full (inp-нормы + conv_proj).
        assert!(w.layers[0].attn_norm.is_some());
        assert!(w.layers[0].q_inp_norm.is_none());
        assert!(w.layers[0].k_conv_proj.is_none());
        assert!(w.layers[2].attn_norm.is_none());
        assert!(w.layers[2].q_inp_norm.is_some());
        assert!(w.layers[2].k_conv_proj.is_some());
        // res-запросы: слой 0 без, слой 1 с.
        assert!(w.layers[0].attn_res_query.is_none());
        assert!(w.layers[1].attn_res_query.is_some());

        // Цикл: ядро 2..4 → 2 набора loop-тензоров по 13.
        assert_eq!(w.loops.len(), cfg.loop_len() as usize);
        assert_eq!(w.loops[0].msg_query.len(), e * 4);
        assert_eq!(
            w.loops[0].ctrl_down[0].len(),
            2 * e * cfg.gate_rank as usize
        );
        assert_eq!(w.loops[0].ctrl_gain[3].len(), cfg.gate_rank as usize * e);
    }
}
