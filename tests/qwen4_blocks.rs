//! Сверка хостовых эталонов блоков Qwen4 с reference-моделью (M2.4).
//!
//! Фикстура `tests/data/qwen4/blocks.json` снята `scripts/qwen4_blocks_ref.py`
//! на малой конфигурации (hidden=16, hc=2, lowrank=4, ple_dim=32, 4 ngram-головы)
//! с настоящими классами transformers.qwen4_exp. Проверяются:
//! * GatedResidual (mixed / injection) — гипер-связи;
//! * PLE-слой целиком (gather ngram-таблицы, key/value proj, гейт, dilated
//!   conv, 1-центрированные нормы) на последовательности с EOS в середине.

use rust_inference::qwen4_ops::{PleWeights, gated_residual, ple_forward};

/// Плоский список f32 из вложенного JSON-массива (batch-размерности
/// сплющиваются: [1, t, w] и [t, w] дают один и тот же поток).
fn f32s(v: &serde_json::Value, k: &str) -> Vec<f32> {
    fn walk(v: &serde_json::Value, out: &mut Vec<f32>) {
        match v {
            serde_json::Value::Array(a) => a.iter().for_each(|x| walk(x, out)),
            serde_json::Value::Number(n) => out.push(n.as_f64().unwrap() as f32),
            other => panic!("не число: {other}"),
        }
    }
    let mut out = Vec::new();
    walk(v.get(k).unwrap_or_else(|| panic!("нет {k}")), &mut out);
    out
}

/// (строк, ширина) плоского тензора: ширина — последняя размерность.
fn shape2(v: &serde_json::Value, k: &str) -> (usize, usize) {
    fn last_dim(v: &serde_json::Value) -> usize {
        match v {
            serde_json::Value::Array(a) if !a.is_empty() => match &a[0] {
                serde_json::Value::Array(_) => last_dim(&a[0]),
                _ => a.len(),
            },
            _ => 1,
        }
    }
    let flat = f32s(v, k);
    let w = last_dim(v.get(k).unwrap());
    (flat.len() / w, w)
}

fn max_rel(got: &[f32], want: &[f32]) -> f32 {
    assert_eq!(got.len(), want.len(), "длина");
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    got.iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
        / scale
}

#[test]
fn gated_residual_matches_reference() {
    let raw = include_str!("data/qwen4/blocks.json");
    let doc: serde_json::Value = serde_json::from_str(raw).unwrap();
    let gr = &doc["gated_residual"];
    let (t, width) = shape2(gr, "input");
    let hc = doc["cfg"]["hc"].as_u64().unwrap() as usize;
    let h = doc["cfg"]["hidden"].as_u64().unwrap() as usize;
    let lowrank = doc["cfg"]["lowrank"].as_u64().unwrap() as usize;
    let eps = doc["cfg"]["eps"].as_f64().unwrap() as f32;
    assert_eq!((width, hc * h), (hc * h, width));

    let out = gated_residual(
        &f32s(gr, "input"),
        t,
        h,
        hc,
        lowrank,
        &f32s(gr, "hc_norm"),
        &f32s(gr, "down"),
        &f32s(gr, "up"),
        &f32s(gr, "inject"),
        eps,
    );
    let rel_mixed = max_rel(&out.mixed, &f32s(gr, "mixed"));
    let rel_inj = max_rel(&out.injection, &f32s(gr, "injection"));
    eprintln!("gated_residual: mixed {rel_mixed:.2e}, injection {rel_inj:.2e}");
    assert!(rel_mixed < 1e-5, "mixed {rel_mixed:.2e}");
    assert!(rel_inj < 1e-5, "injection {rel_inj:.2e}");
}

#[test]
fn ple_layer_matches_reference() {
    let raw = include_str!("data/qwen4/blocks.json");
    let doc: serde_json::Value = serde_json::from_str(raw).unwrap();
    let ple = &doc["ple"];
    let (t, width) = shape2(ple, "hidden_in");
    let hc = doc["cfg"]["hc"].as_u64().unwrap() as usize;
    let h = doc["cfg"]["hidden"].as_u64().unwrap() as usize;
    let ple_dim = doc["cfg"]["ple_dim"].as_u64().unwrap() as usize;
    let eps = doc["cfg"]["eps"].as_f64().unwrap() as f32;
    let head_dim = ple["head_dim"].as_u64().unwrap() as usize;
    let ngrams = ple["ngram_size"].as_u64().unwrap() as usize;
    let hpn = ple["heads_per_ngram"].as_u64().unwrap() as usize;
    assert_eq!(width, hc * h);

    let tokens: Vec<u32> = ple["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(tokens.len(), t);
    let offsets: Vec<i64> = ple["head_offsets"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let sizes: Vec<i64> = ple["vocab_sizes"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let multipliers: Vec<i64> = ple["multipliers"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_i64().unwrap())
        .collect();
    let eos = ple["eos"].as_u64().unwrap() as u32;

    // ngram-id нашим вычислителем (тот же, что в M2.3), затем gather из
    // фикстурной таблицы — проверяем и нарезку, и раскладку строк.
    let ng = rust_inference::qwen4_ple::Qwen4Ngram::new(
        ngrams, hpn, eos, multipliers, offsets, sizes, ple_dim, 2, 16,
    )
    .unwrap();
    let ids = ng.ids(&tokens);
    let table_rows_used: Vec<u32> = ple["table_rows_used"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    assert_eq!(ids, table_rows_used, "ngram-id разошлись с reference-моделью");

    let table = f32s(ple, "table");
    let rows = table.len() / head_dim;
    let nheads = ids.len() / t;
    let mut emb = vec![0.0f32; t * ple_dim];
    for r in 0..t {
        for hh in 0..nheads {
            let row = ids[r * nheads + hh] as usize;
            assert!(row < rows, "строка {row} за таблицей {rows}");
            for d in 0..head_dim {
                emb[r * ple_dim + hh * head_dim + d] = table[row * head_dim + d];
            }
        }
    }

    let out = ple_forward(
        &PleWeights {
            key_proj: &f32s(ple, "key_proj"),
            value_proj: &f32s(ple, "value_proj"),
            norm_key: &f32s(ple, "norm_key"),
            norm_query: &f32s(ple, "norm_query"),
            norm_conv: &f32s(ple, "norm_conv"),
            conv: &f32s(ple, "conv"),
            conv_k: ple["conv_kernel"].as_u64().unwrap() as usize,
            conv_dilation: ple["conv_dilation"].as_u64().unwrap() as usize,
        },
        &f32s(ple, "hidden_in"),
        &emb,
        t,
        h,
        hc,
        ple_dim,
        eps,
    );
    let rel = max_rel(&out, &f32s(ple, "output"));
    eprintln!("ple_layer: {rel:.2e} (t={t}, {nheads} голов)");
    assert!(rel < 1e-5, "PLE {rel:.2e}");
}

#[test]
fn gdn_matches_reference_by_stages() {
    use rust_inference::qwen4_gdn::{GateAct, GdnWeights, gdn_run};
    let raw = include_str!("data/qwen4/blocks.json");
    let doc: serde_json::Value = serde_json::from_str(raw).unwrap();
    let g = &doc["gdn"];
    let (t, hidden) = shape2(g, "input");
    let hk = g["num_k_heads"].as_u64().unwrap() as usize;
    let hv = g["num_v_heads"].as_u64().unwrap() as usize;
    let dk = g["head_k_dim"].as_u64().unwrap() as usize;
    let dv = g["head_v_dim"].as_u64().unwrap() as usize;
    let eps = doc["cfg"]["eps"].as_f64().unwrap() as f32;
    let seq = g["seq"].as_u64().unwrap() as usize;
    let run = gdn_run(
        &GdnWeights {
            in_proj_qkv: &f32s(g, "in_proj_qkv"),
            in_proj_z: &f32s(g, "in_proj_z"),
            in_proj_b: &f32s(g, "in_proj_b"),
            in_proj_a: &f32s(g, "in_proj_a"),
            conv: &f32s(g, "conv"),
            a_log: &f32s(g, "A_log"),
            dt_bias: &f32s(g, "dt_bias"),
            norm: &f32s(g, "norm"),
            out_proj: &f32s(g, "out_proj"),
            k_heads: hk,
            v_heads: hv,
            k_dim: dk,
            v_dim: dv,
            conv_k: g["conv_kernel"].as_u64().unwrap() as usize,
            gate: GateAct::Sigmoid,
        },
        &f32s(g, "input"),
        t,
        hidden,
        eps,
        64,
    );
    // conv в фикстуре — [1, C, T]; перекладываем в [T, C]
    let conv_ref = f32s(g, "conv_out");
    let conv_dim = conv_ref.len() / seq;
    let mut conv_tc = vec![0.0f32; conv_ref.len()];
    for c in 0..conv_dim {
        for r in 0..seq {
            conv_tc[r * conv_dim + c] = conv_ref[c * seq + r];
        }
    }
    let stages = [
        ("conv", max_rel(&run.conv, &conv_tc)),
        ("q", max_rel(&run.q_raw, &f32s(g, "dr_q"))),
        ("k", max_rel(&run.k_raw, &f32s(g, "dr_k"))),
        ("v", max_rel(&run.v, &f32s(g, "dr_v"))),
        ("beta", max_rel(&run.beta, &f32s(g, "dr_beta"))),
        ("g", max_rel(&run.g, &f32s(g, "dr_g"))),
        ("delta-rule", max_rel(&run.core, &f32s(g, "dr_out"))),
        ("gated-norm", max_rel(&run.core, &f32s(g, "norm_core"))),
        ("output", max_rel(&run.y, &f32s(g, "output"))),
    ];
    for (name, rel) in &stages {
        eprintln!("gdn {name:11}: {rel:.2e}");
        assert!(*rel < 2e-5, "GDN {name}: {rel:.2e}");
    }
}

#[test]
fn attention_and_qsa_mask_match_reference() {
    use rust_inference::qwen4_attn::{AttnWeights, attention_forward, qsa_mask, rope_tables};
    let raw = include_str!("data/qwen4/blocks.json");
    let doc: serde_json::Value = serde_json::from_str(raw).unwrap();
    let a = &doc["attn"];
    let (t, hidden) = shape2(a, "input");
    let eps = doc["cfg"]["eps"].as_f64().unwrap() as f32;
    let n_heads = a["n_heads"].as_u64().unwrap() as usize;
    let n_kv = a["n_kv"].as_u64().unwrap() as usize;
    let hd = a["head_dim"].as_u64().unwrap() as usize;
    let idx_heads = a["idx_n_heads"].as_u64().unwrap() as usize;
    let idx_dim = a["idx_head_dim"].as_u64().unwrap() as usize;
    let idx_budget = a["idx_budget"].as_u64().unwrap() as usize;
    let idx_ratio = a["idx_ratio"].as_u64().unwrap() as usize;
    let partial = 0.5f32;
    let theta = 10000.0f64;

    // 1) cos/sin: референс кладёт [1?, t, rot]; у нас [t, rot].
    let (cos, sin) = rope_tables(t, hd, partial, theta);
    let rot = cos.len() / t;
    let cref = f32s(a, "cos");
    let sref = f32s(a, "sin");
    assert_eq!(cref.len(), t * rot, "cos длина");
    let mut cre = 0f32;
    let mut sre = 0f32;
    for r in 0..t {
        for j in 0..rot {
            let c = cos[r * rot + j];
            let s = sin[r * rot + j];
            cre = cre.max((c - cref[r * rot + j]).abs() / cref[r * rot + j].abs().max(1e-12));
            sre = sre.max((s - sref[r * rot + j]).abs() / sref[r * rot + j].abs().max(1e-12));
        }
    }
    eprintln!("rope cos {cre:.2e}, sin {sre:.2e} (rot={rot})");
    assert!(cre < 1e-5 && sre < 1e-5, "rope-таблицы {cre:.2e}/{sre:.2e}");

    let w = AttnWeights {
        q_proj: &f32s(a, "q_proj"),
        k_proj: &f32s(a, "k_proj"),
        v_proj: &f32s(a, "v_proj"),
        o_proj: &f32s(a, "o_proj"),
        q_norm: &f32s(a, "q_norm"),
        k_norm: &f32s(a, "k_norm"),
        index_qk_proj: &f32s(a, "index_qk_proj"),
        index_q_ln: &f32s(a, "index_q_ln"),
        index_k_ln: &f32s(a, "index_k_ln"),
        n_heads,
        n_kv,
        hd,
        idx_heads,
        idx_kv: a["idx_kv_heads"].as_u64().unwrap() as usize,
        idx_dim,
        idx_budget,
        idx_ratio,
        partial,
        theta,
        eps,
    };
    // 2) QSA-маска: пересчитываем из тех же весов (q/k индексные).
    let x = f32s(a, "input");
    // внутренние idx_q/idx_k повторяем из attention_forward через qsa напрямую:
    // для теста маски вычислим их здесь заново (как в attention_forward).
    let ih = w.idx_heads;
    let ikv = w.idx_kv;
    let mut idx_q = vec![0.0f32; t * ih * idx_dim];
    let mut idx_k = vec![0.0f32; t * ikv * idx_dim];
    for r in 0..t {
        let row = &x[r * hidden..(r + 1) * hidden];
        let proj = f32s(a, "index_qk_proj");
        let ip = {
            let out_dim = (ih + ikv) * idx_dim;
            let mut yv = vec![0.0f32; out_dim];
            for o in 0..out_dim {
                let mut acc = 0.0f32;
                for i in 0..hidden {
                    acc += row[i] * proj[o * hidden + i];
                }
                yv[o] = acc;
            }
            yv
        };
        for h in 0..ih {
            for d in 0..idx_dim {
                idx_q[(r * ih + h) * idx_dim + d] = ip[h * idx_dim + d];
            }
        }
        for h in 0..ikv {
            for d in 0..idx_dim {
                idx_k[(r * ikv + h) * idx_dim + d] = ip[(ih + h) * idx_dim + d];
            }
        }
        for h in 0..ih {
            let off = (r * ih + h) * idx_dim;
            let mut ss = 0.0f32;
            for d in 0..idx_dim {
                ss += idx_q[off + d] * idx_q[off + d];
            }
            let inv = 1.0 / (ss / idx_dim as f32 + eps).sqrt();
            let ln = f32s(a, "index_q_ln");
            for d in 0..idx_dim {
                idx_q[off + d] = idx_q[off + d] * inv * (1.0 + ln[d]);
            }
            let rotc = &cos[r * rot..(r + 1) * rot];
            let rots = &sin[r * rot..(r + 1) * rot];
            let half = rot / 2;
            for j in 0..half {
                let p = idx_q[off + j];
                let q = idx_q[off + j + half];
                idx_q[off + j] = p * rotc[j] - q * rots[j];
                idx_q[off + j + half] = q * rotc[j + half] + p * rots[j + half];
            }
        }
    }
    let mask = qsa_mask(
        &idx_q,
        &idx_k,
        &f32s(a, "index_k_ln"),
        &cos,
        &sin,
        t,
        ih,
        idx_dim,
        idx_ratio,
        idx_budget,
        eps,
    );
    let mask_ref: Vec<bool> = f32s(a, "qsa_mask").iter().map(|&v| v != 0.0).collect();
    let diff = mask.iter().zip(&mask_ref).filter(|(a, b)| a != b).count();
    eprintln!("qsa-маска: расходится {diff} из {}", mask.len());
    assert_eq!(diff, 0, "QSA-маска: {diff} расхождений");

    // 3) выход слоя
    let y = attention_forward(&w, &x, t, hidden);
    let rel = max_rel(&y, &f32s(a, "output"));
    eprintln!("attention: {rel:.2e} (t={t}, {n_heads}q/{n_kv}kv, hd={hd})");
    assert!(rel < 3e-5, "attention {rel:.2e}");
}

#[test]
fn moe_matches_reference() {
    use rust_inference::qwen4_ops::{MoeWeights, moe_forward};
    let raw = include_str!("data/qwen4/blocks.json");
    let doc: serde_json::Value = serde_json::from_str(raw).unwrap();
    let m = &doc["moe"];
    let (t, hidden) = shape2(m, "input");
    let y = moe_forward(
        &MoeWeights {
            gate: &f32s(m, "gate"),
            gate_up: &f32s(m, "gate_up"),
            down: &f32s(m, "down"),
            shared_gate: &f32s(m, "shared_gate_proj"),
            shared_up: &f32s(m, "shared_up_proj"),
            shared_down: &f32s(m, "shared_down_proj"),
            shared_expert_gate: &f32s(m, "shared_expert_gate"),
            n_experts: m["num_experts"].as_u64().unwrap() as usize,
            top_k: m["top_k"].as_u64().unwrap() as usize,
            inter: m["inter"].as_u64().unwrap() as usize,
            shared_inter: m["shared_inter"].as_u64().unwrap() as usize,
        },
        &f32s(m, "input"),
        t,
        hidden,
    );
    let rel = max_rel(&y, &f32s(m, "output"));
    eprintln!("moe: {rel:.2e} (t={t}, E={}, top-{})", m["num_experts"], m["top_k"]);
    assert!(rel < 2e-5, "MoE {rel:.2e}");
}
