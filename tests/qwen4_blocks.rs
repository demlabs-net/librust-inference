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
