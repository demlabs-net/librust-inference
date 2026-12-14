//! End-to-end: хостовая сборка Qwen4 против reference-модели на малой
//! конфигурации (M2.4e). 2 слоя (GDN + full), PLE на первом, HC, MoE,
//! финальный микшер, lm_head — hidden и логиты сверяются поэлементно.

use rust_inference::qwen4_attn::AttnWeights;
use rust_inference::qwen4_gdn::{GateAct, GdnWeights};
use rust_inference::qwen4_model::{HostLayer, HostModel};
use rust_inference::qwen4_ops::{GatedResidualW, MoeWeights, PleWeights};
use rust_inference::qwen4_ple::Qwen4Ngram;

fn f32s(v: &serde_json::Value, k: &str) -> Vec<f32> {
    fn walk(v: &serde_json::Value, out: &mut Vec<f32>) {
        match v {
            serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            serde_json::Value::Number(n) => out.push(n.as_f64().unwrap() as f32),
            o => panic!("{o}"),
        }
    }
    let mut o = Vec::new();
    walk(v.get(k).unwrap_or_else(|| panic!("нет {k}")), &mut o);
    o
}

fn rel(g: &[f32], w: &[f32]) -> f32 {
    assert_eq!(g.len(), w.len(), "длина");
    let s = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / s
}

#[test]
fn host_model_matches_reference() {
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("data/qwen4/blocks.json")).unwrap();
    let m = &doc["model"];
    let cfg = &m["cfg"];
    let hidden = cfg["hidden"].as_u64().unwrap() as usize;
    let hc = cfg["hc"].as_u64().unwrap() as usize;
    let eps = cfg["eps"].as_f64().unwrap() as f32;
    let lowrank = 4usize; // из build_config малой конфигурации (cfg.hc_lowrank)
    let vocab = cfg["vocab"].as_u64().unwrap() as usize;
    let ple_dim = cfg["ple_dim"].as_u64().unwrap() as usize;
    let ngram_size = cfg["ngram_size"].as_u64().unwrap() as usize;
    let hpn = cfg["heads_per_ngram"].as_u64().unwrap() as usize;
    let eps_ple = eps;

    // Владельцы весов: собираем все срезы в одну структуру, чтобы жили до конца.
    let embed = f32s(m, "embed");
    let lm_head = f32s(m, "lm_head");
    let final_hc_norm = f32s(&m["final_hc"], "hc_norm");
    let final_down = f32s(&m["final_hc"], "down");
    let final_up = f32s(&m["final_hc"], "up");

    let ple = &m["ple"];
    let table = f32s(ple, "table");
    let ng = Qwen4Ngram::new(
        ngram_size,
        hpn,
        ple["eos"].as_u64().unwrap() as u32,
        ple["multipliers"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect(),
        ple["head_offsets"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect(),
        ple["vocab_sizes"].as_array().unwrap().iter().map(|v| v.as_i64().unwrap()).collect(),
        ple_dim,
        2,
        16,
    )
    .unwrap();

    let layers_json = m["layers"].as_array().unwrap();
    // Собираем владельцев в векторы, затем строим срезы.
    struct Owned {
        a_norm: Vec<f32>, a_down: Vec<f32>, a_up: Vec<f32>, a_inj: Vec<f32>,
        m_norm: Vec<f32>, m_down: Vec<f32>, m_up: Vec<f32>, m_inj: Vec<f32>,
        gdn: Option<Vec<f32>>, attn: Option<Vec<f32>>, moe: Vec<f32>, ple: Option<Vec<f32>>,
    }
    let mut owned = Vec::new();
    for l in layers_json {
        let is_full = l["type"].as_str().unwrap() == "full_attention";
        let o = Owned {
            a_norm: f32s(&l["attn_hc"], "hc_norm"),
            a_down: f32s(&l["attn_hc"], "down"),
            a_up: f32s(&l["attn_hc"], "up"),
            a_inj: f32s(&l["attn_hc"], "inject"),
            m_norm: f32s(&l["mlp_hc"], "hc_norm"),
            m_down: f32s(&l["mlp_hc"], "down"),
            m_up: f32s(&l["mlp_hc"], "up"),
            m_inj: f32s(&l["mlp_hc"], "inject"),
            gdn: if is_full { None } else {
                let g = &l["gdn"];
                let mut v = Vec::new();
                for k in ["in_proj_qkv", "in_proj_z", "in_proj_b", "in_proj_a", "conv", "A_log", "dt_bias", "norm", "out_proj"] {
                    v.extend(f32s(g, k));
                }
                Some(v)
            },
            attn: if is_full {
                let a = &l["attn"];
                let mut v = Vec::new();
                for k in ["q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm", "index_qk_proj", "index_q_ln", "index_k_ln"] {
                    v.extend(f32s(a, k));
                }
                Some(v)
            } else { None },
            moe: {
                let mm = &l["moe"];
                let mut v = Vec::new();
                for k in ["gate", "gate_up", "down", "shared_gate_proj", "shared_up_proj", "shared_down_proj", "shared_expert_gate"] {
                    v.extend(f32s(mm, k));
                }
                v
            },
            ple: if l.get("ple").is_some() {
                let p = &l["ple"];
                let mut v = Vec::new();
                for k in ["key_proj", "value_proj", "norm_key", "norm_query", "norm_conv", "conv"] {
                    v.extend(f32s(p, k));
                }
                Some(v)
            } else { None },
        };
        owned.push(o);
    }

    // Срезы по ожидаемым длинам (смещения — по порядку полей).
    let (nh, nkv, hd) = (
        cfg["n_heads"].as_u64().unwrap() as usize,
        cfg["n_kv"].as_u64().unwrap() as usize,
        cfg["head_dim"].as_u64().unwrap() as usize,
    );
    let inter = 8usize; // moe_intermediate_size малой конфигурации
    let shared = 8usize;
    let n_exp = 4usize;
    let mut layers = Vec::new();
    for (i, o) in owned.iter().enumerate() {
        let lj = &layers_json[i];
        let is_full = lj["type"].as_str().unwrap() == "full_attention";
        let (gdn, attn) = if is_full {
            let mut off = 0usize;
            let take = |off: &mut usize, n: usize| -> &[f32] { let s = &o.attn.as_ref().unwrap()[*off..*off + n]; *off += n; s };
            let w = AttnWeights {
                q_proj: take(&mut off, nh * 2 * hd * hidden),
                k_proj: take(&mut off, nkv * hd * hidden),
                v_proj: take(&mut off, nkv * hd * hidden),
                o_proj: take(&mut off, hidden * nh * hd),
                q_norm: take(&mut off, hd),
                k_norm: take(&mut off, hd),
                index_qk_proj: take(&mut off, ((cfg["idx_heads"].as_u64().unwrap() as usize) + (cfg["idx_kv"].as_u64().unwrap() as usize)) * (cfg["idx_dim"].as_u64().unwrap() as usize) * hidden),
                index_q_ln: take(&mut off, cfg["idx_dim"].as_u64().unwrap() as usize),
                index_k_ln: take(&mut off, cfg["idx_dim"].as_u64().unwrap() as usize),
                n_heads: nh,
                n_kv: nkv,
                hd,
                idx_heads: cfg["idx_heads"].as_u64().unwrap() as usize,
                idx_kv: cfg["idx_kv"].as_u64().unwrap() as usize,
                idx_dim: cfg["idx_dim"].as_u64().unwrap() as usize,
                idx_budget: cfg["idx_budget"].as_u64().unwrap() as usize,
                idx_ratio: cfg["idx_ratio"].as_u64().unwrap() as usize,
                partial: 0.5,
                theta: 10000.0,
                eps,
            };
            (None, Some(w))
        } else {
            let mut off = 0usize;
            let take = |off: &mut usize, n: usize| -> &[f32] { let s = &o.gdn.as_ref().unwrap()[*off..*off + n]; *off += n; s };
            let kh = 2usize; // linear_num_key_heads
            let vh = 2usize;
            let kd = 4usize;
            let vd = 4usize;
            let w = GdnWeights {
                in_proj_qkv: take(&mut off, (kh * kd * 2 + vh * vd) * hidden),
                in_proj_z: take(&mut off, vh * vd * hidden),
                in_proj_b: take(&mut off, vh * hidden),
                in_proj_a: take(&mut off, vh * hidden),
                conv: take(&mut off, (kh * kd * 2 + vh * vd) * 4),
                a_log: take(&mut off, vh),
                dt_bias: take(&mut off, vh),
                norm: take(&mut off, vd),
                out_proj: take(&mut off, hidden * vh * vd),
                k_heads: kh,
                v_heads: vh,
                k_dim: kd,
                v_dim: vd,
                conv_k: 4,
                gate: GateAct::Sigmoid,
            };
            (Some(w), None)
        };
        let mut off = 0usize;
        let take = |off: &mut usize, n: usize| -> &[f32] { let s = &o.moe[*off..*off + n]; *off += n; s };
        let moe = MoeWeights {
            gate: take(&mut off, n_exp * hidden),
            gate_up: take(&mut off, n_exp * 2 * inter * hidden),
            down: take(&mut off, n_exp * hidden * inter),
            shared_gate: take(&mut off, shared * hidden),
            shared_up: take(&mut off, shared * hidden),
            shared_down: take(&mut off, hidden * shared),
            shared_expert_gate: take(&mut off, hidden),
            n_experts: n_exp,
            top_k: 2,
            inter,
            shared_inter: shared,
        };
        let ple_w = o.ple.as_ref().map(|v| {
            let mut off = 0usize;
            let take = |off: &mut usize, n: usize| -> &[f32] { let s = &v[*off..*off + n]; *off += n; s };
            PleWeights {
                key_proj: take(&mut off, hc * hidden * ple_dim),
                value_proj: take(&mut off, hidden * ple_dim),
                norm_key: take(&mut off, hc * hidden),
                norm_query: take(&mut off, hc * hidden),
                norm_conv: take(&mut off, hc * hidden),
                conv: take(&mut off, hc * hidden * 4),
                conv_k: 4,
                conv_dilation: ngram_size,
            }
        });
        layers.push(HostLayer {
            is_full,
            attn_hc: GatedResidualW { hc_norm: &o.a_norm, down: &o.a_down, up: &o.a_up, inject: Some(&o.a_inj) },
            mlp_hc: GatedResidualW { hc_norm: &o.m_norm, down: &o.m_down, up: &o.m_up, inject: Some(&o.m_inj) },
            gdn,
            attn,
            moe,
            ple: ple_w,
        });
    }

    let model = HostModel {
        hidden,
        hc,
        lowrank,
        eps,
        vocab,
        embed: &embed,
        final_hc: GatedResidualW { hc_norm: &final_hc_norm, down: &final_down, up: &final_up, inject: None },
        layers,
        ple_ngram: ng,
        ple_table: &table,
        lm_head: &lm_head,
    };
    let ids: Vec<u32> = m["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let t = ids.len();
    let hidden_out = model.hidden(&ids);
    let rel_hidden = rel(&hidden_out, &f32s(m, "output"));
    eprintln!("model hidden: {rel_hidden:.2e} (t={t}, слоёв {})", layers_json.len());
    assert!(rel_hidden < 5e-5, "hidden {rel_hidden:.2e}");
    let logits = model.logits(&hidden_out, t);
    let rel_logits = rel(&logits, &f32s(m, "logits"));
    eprintln!("model logits: {rel_logits:.2e} ({vocab} словарь)");
    assert!(rel_logits < 5e-5, "logits {rel_logits:.2e}");
    let _ = eps_ple;
}
