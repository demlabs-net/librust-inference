//! Device-forward Qwen4 на малой фикстуре против reference-модели (M2.6b):
//! та же проводка, что HostModel, но все опы — на CUDA.
#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::Backend;
use rust_inference::cuda::CudaBackend;
use rust_inference::qwen4::Qwen4Config;
use rust_inference::qwen4_attn::AttnWeights;
use rust_inference::qwen4_device::{
    DevAttn, DevExperts, DevGdn, DevHc, DevLayer, DevModel, DevMoe, DevPle, DevPleTable,
};
use rust_inference::qwen4_gdn::GateAct;
use rust_inference::qwen4_gdn::GdnWeights;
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

fn sigmoid(v: f32) -> f32 { 1.0 / (1.0 + (-v).exp()) }

fn rel(g: &[f32], w: &[f32]) -> f32 {
    let s = w.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    g.iter().zip(w).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max) / s
}

#[test]
fn device_model_matches_reference() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("data/qwen4/blocks.json")).unwrap();
    let m = &doc["model"];
    let cfgj = &m["cfg"];
    let h = cfgj["hidden"].as_u64().unwrap() as usize;
    let hc = cfgj["hc"].as_u64().unwrap() as usize;
    let eps = cfgj["eps"].as_f64().unwrap() as f32;
    let vocab = cfgj["vocab"].as_u64().unwrap() as usize;
    let ple_dim = cfgj["ple_dim"].as_u64().unwrap() as usize;
    let ngram_size = cfgj["ngram_size"].as_u64().unwrap() as usize;
    let hpn = cfgj["heads_per_ngram"].as_u64().unwrap() as usize;
    let nh = cfgj["n_heads"].as_u64().unwrap() as usize;
    let nkv = cfgj["n_kv"].as_u64().unwrap() as usize;
    let hd = cfgj["head_dim"].as_u64().unwrap() as usize;
    let idx_heads = cfgj["idx_heads"].as_u64().unwrap() as usize;
    let idx_kv = cfgj["idx_kv"].as_u64().unwrap() as usize;
    let idx_dim = cfgj["idx_dim"].as_u64().unwrap() as usize;
    let lowrank = 4usize;
    let inter = 8usize;
    let shared = 8usize;
    let n_exp = 4usize;

    let up = |v: &[f32], shape: Vec<usize>| gpu.from_cpu_f32(v, shape).unwrap();

    // переупорядочивание q_proj: [head: q|gate] → [q_all | gate_all]
    let reorder_q = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; nh * 2 * hd * h];
        for head in 0..nh {
            for d in 0..hd {
                let src_q = (head * 2 * hd + d) * h;
                let src_g = (head * 2 * hd + hd + d) * h;
                let dst_q = (head * hd + d) * h;
                let dst_g = (nh * hd + head * hd + d) * h;
                out[dst_q..dst_q + h].copy_from_slice(&src[src_q..src_q + h]);
                out[dst_g..dst_g + h].copy_from_slice(&src[src_g..src_g + h]);
            }
        }
        out
    };

    let ple = &m["ple"];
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

    let hc_dev = |gr: &serde_json::Value, with_inject: bool| -> DevHc {
    let v = f32s(gr, "hc_norm");
        DevHc {
            norm: up(&v, vec![hc * h]),
            down: up(&f32s(gr, "down"), vec![lowrank, hc * h]),
            up: up(&f32s(gr, "up"), vec![hc * h, lowrank]),
            inject: if with_inject {
                Some(up(&f32s(gr, "inject"), vec![hc, hc * h]))
            } else {
                None
            },
        }
    };

    let mut layers = Vec::new();
    for l in m["layers"].as_array().unwrap() {
        let is_full = l["type"].as_str().unwrap() == "full_attention";
        let (gdn, attn) = if is_full {
            let a = &l["attn"];
    let qn = f32s(a, "q_norm");
    let kn = f32s(a, "k_norm");
    let iq = f32s(a, "index_q_ln");
    let ik = f32s(a, "index_k_ln");
            (
                None,
                Some(DevAttn {
                    q_proj: up(&reorder_q(&f32s(a, "q_proj")), vec![nh * 2 * hd, h]),
                    k_proj: up(&f32s(a, "k_proj"), vec![nkv * hd, h]),
                    v_proj: up(&f32s(a, "v_proj"), vec![nkv * hd, h]),
                    o_proj: up(&f32s(a, "o_proj"), vec![h, nh * hd]),
                    q_norm: up(&qn, vec![hd]),
                    k_norm: up(&kn, vec![hd]),
                    idx_qk: up(
                        &f32s(a, "index_qk_proj"),
                        vec![(idx_heads + idx_kv) * idx_dim, h],
                    ),
                    idx_q_ln: up(&iq, vec![idx_dim]),
                    idx_k_ln: up(&ik, vec![idx_dim]),
                    n_heads: nh,
                    n_kv: nkv,
                    hd,
                    idx_heads,
                    idx_dim,
                    partial: 0.5,
                    theta: 10000.0,
                }),
            )
        } else {
            let g = &l["gdn"];
            let a_log = f32s(g, "A_log");
            let a_neg: Vec<f32> = a_log.iter().map(|v| -v.exp()).collect();
            let kh = 2usize;
            let vh = 2usize;
            let kd = 4usize;
            let vd = 4usize;
            let conv_dim = kh * kd * 2 + vh * vd;
            (
                Some(DevGdn {
                    qkv: up(&f32s(g, "in_proj_qkv"), vec![conv_dim, h]),
                    z: up(&f32s(g, "in_proj_z"), vec![vh * vd, h]),
                    qkv_f16: None,
                    z_f16: None,
                    bproj: up(&f32s(g, "in_proj_b"), vec![vh, h]),
                    aproj: up(&f32s(g, "in_proj_a"), vec![vh, h]),
                    ab: None,
                    conv: up(&f32s(g, "conv"), vec![conv_dim, 4]),
                    a_neg: up(&a_neg, vec![vh]),
                    dt_bias: up(&f32s(g, "dt_bias"), vec![vh]),
                    norm: up(&f32s(g, "norm"), vec![vd]),
                    out_proj: up(&f32s(g, "out_proj"), vec![h, vh * vd]),
                    k_heads: kh,
                    v_heads: vh,
                    k_dim: kd,
                    v_dim: vd,
                    conv_k: 4,
                    gate_sigmoid: true,
                }),
                None,
            )
        };
        let moe_j = &l["moe"];
        let gu_flat = f32s(moe_j, "gate_up");
        let dn_flat = f32s(moe_j, "down");
        let mut gate_up = Vec::new();
        let mut down = Vec::new();
        for e in 0..n_exp {
            let gu = &gu_flat[e * 2 * inter * h..(e + 1) * 2 * inter * h];
            gate_up.push(up(gu, vec![2 * inter, h]));
            let dn = &dn_flat[e * h * inter..(e + 1) * h * inter];
            down.push(up(dn, vec![h, inter]));
        }
        let moe = DevMoe {
            gate: up(&f32s(moe_j, "gate"), vec![n_exp, h]),
            experts: DevExperts::F32 { gate_up, down },
            shared_gate: up(&f32s(moe_j, "shared_gate_proj"), vec![shared, h]),
            shared_up: up(&f32s(moe_j, "shared_up_proj"), vec![shared, h]),
            shared_gu: None,
            shared_down: up(&f32s(moe_j, "shared_down_proj"), vec![h, shared]),
            shared_expert_gate: up(&f32s(moe_j, "shared_expert_gate"), vec![1, h]),
            top_k: 2,
            inter,
            shared_inter: shared,
            lt: None,
        };
        let ple_w = l.get("ple").map(|p| {
    let nk = f32s(p, "norm_key");
    let nq = f32s(p, "norm_query");
    let nc = f32s(p, "norm_conv");
            DevPle {
                key_proj: up(&f32s(p, "key_proj"), vec![hc * h, ple_dim]),
                value_proj: up(&f32s(p, "value_proj"), vec![h, ple_dim]),
                norm_key: up(&nk, vec![hc * h]),
                norm_query: up(&nq, vec![hc * h]),
                norm_conv: up(&nc, vec![hc * h]),
                conv: up(&f32s(p, "conv"), vec![hc * h, 1, 4]),
            }
        });
        layers.push(DevLayer {
            attn_hc: hc_dev(&l["attn_hc"], true),
            mlp_hc: hc_dev(&l["mlp_hc"], true),
            gdn,
            attn,
            moe,
            ple: ple_w,
        });
    }

    let cfg = Qwen4Config {
        hidden: h,
        n_layers: layers.len(),
        n_heads: nh,
        n_kv: nkv,
        head_dim: hd,
        full_interval: 4,
        n_experts: n_exp,
        top_k: 2,
        moe_inter: inter,
        shared_inter: shared,
        hc_count: hc,
        hc_lowrank: lowrank,
        idx_budget: cfgj["idx_budget"].as_u64().unwrap() as usize,
        idx_ratio: cfgj["idx_ratio"].as_u64().unwrap() as usize,
        idx_head_dim: idx_dim,
        idx_kv_heads: idx_kv,
        idx_n_heads: idx_heads,
        conv_k: 4,
        lin_k_heads: 2,
        lin_v_heads: 2,
        lin_k_dim: 4,
        lin_v_dim: 4,
        rope_theta: 10000.0,
        partial_rotary: 0.5,
        mrope_section: [0, 0, 0],
        eps,
        vocab,
        eos: ple["eos"].as_u64().unwrap() as u32,
        max_pos: 128,
        ple_layer: 0,
        ple_dim,
        ngram_size,
        heads_per_ngram: hpn,
        ngram_vocab: 0,
        ngram_divisor: 16,
        ngram_parts: 2,
        output_gate_sigmoid: true,
        tie_embeddings: false,
        mtp_layers: 0,
    };
    let model = DevModel {
        cfg,
        embed: up(&f32s(m, "embed"), vec![vocab, h]),
        final_hc: hc_dev(&m["final_hc"], false),
        layers,
        ngram: ng,
        ple_table: DevPleTable::F32({
            let rows = ple["table"].as_array().unwrap().len();
            let cols = ple_dim / ((ngram_size - 1) * hpn);
            up(&f32s(ple, "table"), vec![rows, cols])
        }),
        lm_head: up(&f32s(m, "lm_head"), vec![vocab, h]),
    };
    let ids: Vec<u32> = m["ids"].as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32).collect();
    let t = ids.len();
    let hidden = model.hidden(&gpu, &ids).expect("device hidden");
    let hv = gpu.to_cpu_f32(&hidden).unwrap();
    let rel_hidden = rel(&hv, &f32s(m, "output"));
    eprintln!("device hidden: {rel_hidden:.2e}");
    assert!(rel_hidden < 5e-5, "hidden {rel_hidden:.2e}");
    let logits = model.logits_last(&gpu, &hidden, t).expect("logits");
    let vocab = model.cfg.vocab;
    let ref_logits = f32s(m, "logits");
    let rel_logits = rel(&logits, &ref_logits[(t - 1) * vocab..t * vocab]);
    eprintln!("device logits: {rel_logits:.2e}");
    assert!(rel_logits < 5e-5, "logits {rel_logits:.2e}");
}

/// Постадийная сверка device-блоков с host-эталонами на тех же весах.
#[test]
fn device_blocks_vs_host() {
    let Ok(gpu) = CudaBackend::new(0) else { return };
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("data/qwen4/blocks.json")).unwrap();
    let m = &doc["model"];
    let cfgj = &m["cfg"];
    let h = cfgj["hidden"].as_u64().unwrap() as usize;
    let hc = cfgj["hc"].as_u64().unwrap() as usize;
    let eps = cfgj["eps"].as_f64().unwrap() as f32;
    let lowrank = 4usize;
    let t = 6usize;
    let up = |v: &[f32], shape: Vec<usize>| gpu.from_cpu_f32(v, shape).unwrap();
    let cfg = tiny_cfg(&doc);
    let l1 = &m["layers"][0];
    // вход [t, hc*h] (случайный) и его срез-поток [t, h]
    let x = {
        let mut s = 7u64;
        (0..t * hc * h)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect::<Vec<f32>>()
    };
    let xh: Vec<f32> = x[..t * h].to_vec();
    let xt = up(&x, vec![t, hc * h]);
    let xt_h = up(&xh, vec![t, h]);
    // DevModel-пустышка: нужны только методы hc/ple_forward/gdn_forward/...
    let model = DevModel {
        cfg,
        embed: up(&f32s(m, "embed"), vec![cfgj["vocab"].as_u64().unwrap() as usize, h]),
        final_hc: DevHc {
            norm: up(&vec![1.0f32; hc * h], vec![hc * h]),
            down: up(&vec![0.0f32; lowrank * hc * h], vec![lowrank, hc * h]),
            up: up(&vec![0.0f32; hc * h * lowrank], vec![hc * h, lowrank]),
            inject: None,
        },
        layers: Vec::new(),
        ngram: Qwen4Ngram::new(3, 2, 999, vec![1, 2, 3], vec![0, 0, 0, 0], vec![10, 10, 10, 10], 32, 2, 16)
            .unwrap(),
        ple_table: DevPleTable::F32(up(&vec![0.0f32; 8], vec![1, 8])),
        lm_head: up(&vec![0.0f32; h], vec![1, h]),
    };

    // ── HC ──
    let attn_hc = &l1["attn_hc"];
    let nrm = f32s(attn_hc, "hc_norm");
    let dev = DevHc {
        norm: up(&nrm, vec![hc * h]),
        down: up(&f32s(attn_hc, "down"), vec![lowrank, hc * h]),
        up: up(&f32s(attn_hc, "up"), vec![hc * h, lowrank]),
        inject: Some(up(&f32s(attn_hc, "inject"), vec![hc, hc * h])),
    };
    let (mixed_d, inj_d) = model.hc(&gpu, &dev, &xt, t, h, hc, eps).unwrap();
    let host = rust_inference::qwen4_ops::gated_residual_w(
        &GatedResidualW {
            hc_norm: &nrm,
            down: &f32s(attn_hc, "down"),
            up: &f32s(attn_hc, "up"),
            inject: Some(&f32s(attn_hc, "inject")),
        },
        &x,
        t,
        h,
        hc,
        lowrank,
        eps,
    );
    let r = rel(&gpu.to_cpu_f32(&mixed_d).unwrap(), &host.0);
    assert!(r < 5e-5, "hc mixed {r:.2e}");
    let r = rel(&gpu.to_cpu_f32(&inj_d).unwrap(), &host.1.unwrap());
    assert!(r < 5e-5, "hc inj {r:.2e}");

    // ── PLE ──
    let pl = &l1["ple"];
    let ple_dim = 32usize;
    let devple = DevPle {
        key_proj: up(&f32s(pl, "key_proj"), vec![hc * h, ple_dim]),
        value_proj: up(&f32s(pl, "value_proj"), vec![h, ple_dim]),
        norm_key: up(&f32s(pl, "norm_key"), vec![hc * h]),
        norm_query: up(&f32s(pl, "norm_query"), vec![hc * h]),
        norm_conv: up(&f32s(pl, "norm_conv"), vec![hc * h]),
        conv: up(&f32s(pl, "conv"), vec![hc * h, 1, 4]),
    };
    let embv = {
        let mut s = 13u64;
        (0..t * ple_dim)
            .map(|_| {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
            })
            .collect::<Vec<f32>>()
    };
    let embt = up(&embv, vec![t, ple_dim]);
    let ple_d = model.ple_forward(&gpu, &devple, &xt, &embt, t, h, hc, ple_dim, eps).unwrap();
    let ple_h = rust_inference::qwen4_ops::ple_forward(
        &PleWeights {
            key_proj: &f32s(pl, "key_proj"),
            value_proj: &f32s(pl, "value_proj"),
            norm_key: &f32s(pl, "norm_key"),
            norm_query: &f32s(pl, "norm_query"),
            norm_conv: &f32s(pl, "norm_conv"),
            conv: &f32s(pl, "conv"),
            conv_k: 4,
            conv_dilation: 3,
        },
        &x,
        &embv,
        t,
        h,
        hc,
        ple_dim,
        eps,
    );
    let r = rel(&gpu.to_cpu_f32(&ple_d).unwrap(), &ple_h);
    assert!(r < 5e-5, "ple {r:.2e}");

    // ── GDN ──
    let l0 = &m["layers"][0];
    let gj = &l0["gdn"];
    let a_log = f32s(gj, "A_log");
    let a_neg: Vec<f32> = a_log.iter().map(|v| -v.exp()).collect();
    let (kh, vh, kd, vd) = (2usize, 2usize, 4usize, 4usize);
    let conv_dim = kh * kd * 2 + vh * vd;
    let devg = DevGdn {
        qkv: up(&f32s(gj, "in_proj_qkv"), vec![conv_dim, h]),
        z: up(&f32s(gj, "in_proj_z"), vec![vh * vd, h]),
        qkv_f16: None,
        z_f16: None,
        bproj: up(&f32s(gj, "in_proj_b"), vec![vh, h]),
        aproj: up(&f32s(gj, "in_proj_a"), vec![vh, h]),
        ab: None,
        conv: up(&f32s(gj, "conv"), vec![conv_dim, 4]),
        a_neg: up(&a_neg, vec![vh]),
        dt_bias: up(&f32s(gj, "dt_bias"), vec![vh]),
        norm: up(&f32s(gj, "norm"), vec![vd]),
        out_proj: up(&f32s(gj, "out_proj"), vec![h, vh * vd]),
        k_heads: kh,
        v_heads: vh,
        k_dim: kd,
        v_dim: vd,
        conv_k: 4,
        gate_sigmoid: true,
    };
    let gd = model.gdn_forward(&gpu, &devg, &xt_h, t, h, eps).unwrap();
    let gh = rust_inference::qwen4_gdn::gdn_forward(
        &GdnWeights {
            in_proj_qkv: &f32s(gj, "in_proj_qkv"),
            in_proj_z: &f32s(gj, "in_proj_z"),
            in_proj_b: &f32s(gj, "in_proj_b"),
            in_proj_a: &f32s(gj, "in_proj_a"),
            conv: &f32s(gj, "conv"),
            a_log: &a_log,
            dt_bias: &f32s(gj, "dt_bias"),
            norm: &f32s(gj, "norm"),
            out_proj: &f32s(gj, "out_proj"),
            k_heads: kh,
            v_heads: vh,
            k_dim: kd,
            v_dim: vd,
            conv_k: 4,
            gate: GateAct::Sigmoid,
        },
        &xh,
        t,
        h,
        eps,
        64,
    );
    let r = rel(&gpu.to_cpu_f32(&gd).unwrap(), &gh);
    assert!(r < 5e-5, "gdn {r:.2e}");

    // ── MoE ──
    let mj = &l0["moe"];
    let gu_flat = f32s(mj, "gate_up");
    let dn_flat = f32s(mj, "down");
    let mut gate_up = Vec::new();
    let mut down = Vec::new();
    for e in 0..4usize {
        gate_up.push(up(&gu_flat[e * 2 * 8 * h..(e + 1) * 2 * 8 * h], vec![2 * 8, h]));
        down.push(up(&dn_flat[e * h * 8..(e + 1) * h * 8], vec![h, 8]));
    }
    let devm = DevMoe {
        gate: up(&f32s(mj, "gate"), vec![4, h]),
        experts: DevExperts::F32 { gate_up, down },
        shared_gate: up(&f32s(mj, "shared_gate_proj"), vec![8, h]),
        shared_up: up(&f32s(mj, "shared_up_proj"), vec![8, h]),
        shared_gu: None,
        shared_down: up(&f32s(mj, "shared_down_proj"), vec![h, 8]),
        shared_expert_gate: up(&f32s(mj, "shared_expert_gate"), vec![1, h]),
        top_k: 2,
        inter: 8,
        shared_inter: 8,
        lt: None,
    };
    let moe_d = model.moe_forward(&gpu, &devm, &xt_h, t, h).unwrap();
    let moe_h = rust_inference::qwen4_ops::moe_forward(
        &MoeWeights {
            gate: &f32s(mj, "gate"),
            gate_up: &f32s(mj, "gate_up"),
            down: &f32s(mj, "down"),
            shared_gate: &f32s(mj, "shared_gate_proj"),
            shared_up: &f32s(mj, "shared_up_proj"),
            shared_down: &f32s(mj, "shared_down_proj"),
            shared_expert_gate: &f32s(mj, "shared_expert_gate"),
            n_experts: 4,
            top_k: 2,
            inter: 8,
            shared_inter: 8,
        },
        &xh,
        t,
        h,
    );
    let r = rel(&gpu.to_cpu_f32(&moe_d).unwrap(), &moe_h);
    assert!(r < 5e-5, "moe {r:.2e}");

    // ── attention (слой 1, full) ──
    let lf = &m["layers"][1];
    let aj = &lf["attn"];
    let nh = 2usize;
    let nkv = 1usize;
    let hd = 8usize;
    let idx_heads = 1usize;
    let idx_dim = 4usize;
    let reorder_q = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; nh * 2 * hd * h];
        for head in 0..nh {
            for d in 0..hd {
                let sq = (head * 2 * hd + d) * h;
                let sg = (head * 2 * hd + hd + d) * h;
                let dq = (head * hd + d) * h;
                let dg = (nh * hd + head * hd + d) * h;
                out[dq..dq + h].copy_from_slice(&src[sq..sq + h]);
                out[dg..dg + h].copy_from_slice(&src[sg..sg + h]);
            }
        }
        out
    };
    let qn = f32s(aj, "q_norm");
    let kn2 = f32s(aj, "k_norm");
    let iq = f32s(aj, "index_q_ln");
    let ik = f32s(aj, "index_k_ln");
    let deva = DevAttn {
        q_proj: up(&reorder_q(&f32s(aj, "q_proj")), vec![nh * 2 * hd, h]),
        k_proj: up(&f32s(aj, "k_proj"), vec![nkv * hd, h]),
        v_proj: up(&f32s(aj, "v_proj"), vec![nkv * hd, h]),
        o_proj: up(&f32s(aj, "o_proj"), vec![h, nh * hd]),
        q_norm: up(&qn, vec![hd]),
        k_norm: up(&kn2, vec![hd]),
        idx_qk: up(&f32s(aj, "index_qk_proj"), vec![(idx_heads + 1) * idx_dim, h]),
        idx_q_ln: up(&iq, vec![idx_dim]),
        idx_k_ln: up(&ik, vec![idx_dim]),
        n_heads: nh,
        n_kv: nkv,
        hd,
        idx_heads,
        idx_dim,
        partial: 0.5,
        theta: 10000.0,
    };
    let ad = model.attn_forward(&gpu, &deva, &xt_h, t, h, eps).unwrap();
    let ah = rust_inference::qwen4_attn::attention_forward(
        &AttnWeights {
            q_proj: &f32s(aj, "q_proj"),
            k_proj: &f32s(aj, "k_proj"),
            v_proj: &f32s(aj, "v_proj"),
            o_proj: &f32s(aj, "o_proj"),
            q_norm: &qn,
            k_norm: &kn2,
            index_qk_proj: &f32s(aj, "index_qk_proj"),
            index_q_ln: &iq,
            index_k_ln: &ik,
            n_heads: nh,
            n_kv: nkv,
            hd,
            idx_heads,
            idx_kv: 1,
            idx_dim,
            idx_budget: m["cfg"]["idx_budget"].as_u64().unwrap() as usize,
            idx_ratio: m["cfg"]["idx_ratio"].as_u64().unwrap() as usize,
            partial: 0.5,
            theta: 10000.0,
            eps,
        },
        &xh,
        t,
        h,
    );
    let r = rel(&gpu.to_cpu_f32(&ad).unwrap(), &ah);
    assert!(r < 5e-5, "attn {r:.2e}");
    // t=1: attention = v (softmax по одному), проверяет проекции/гейт/o_proj
    let x1: Vec<f32> = xh[..h].to_vec();
    let ad1 = model.attn_forward(&gpu, &deva, &up(&x1, vec![1, h]), 1, h, eps).unwrap();
    let ah1 = rust_inference::qwen4_attn::attention_forward(
        &AttnWeights {
            q_proj: &f32s(aj, "q_proj"),
            k_proj: &f32s(aj, "k_proj"),
            v_proj: &f32s(aj, "v_proj"),
            o_proj: &f32s(aj, "o_proj"),
            q_norm: &qn,
            k_norm: &kn2,
            index_qk_proj: &f32s(aj, "index_qk_proj"),
            index_q_ln: &iq,
            index_k_ln: &ik,
            n_heads: nh,
            n_kv: nkv,
            hd,
            idx_heads,
            idx_kv: 1,
            idx_dim,
            idx_budget: m["cfg"]["idx_budget"].as_u64().unwrap() as usize,
            idx_ratio: m["cfg"]["idx_ratio"].as_u64().unwrap() as usize,
            partial: 0.5,
            theta: 10000.0,
            eps,
        },
        &x1,
        1,
        h,
    );
    let r = rel(&gpu.to_cpu_f32(&ad1).unwrap(), &ah1);
    assert!(r < 5e-5, "attn t=1 {r:.2e}");
}

fn tiny_cfg(doc: &serde_json::Value) -> Qwen4Config {
    let cfgj = &doc["model"]["cfg"];
    Qwen4Config {
        hidden: cfgj["hidden"].as_u64().unwrap() as usize,
        n_layers: 2,
        n_heads: cfgj["n_heads"].as_u64().unwrap() as usize,
        n_kv: cfgj["n_kv"].as_u64().unwrap() as usize,
        head_dim: cfgj["head_dim"].as_u64().unwrap() as usize,
        full_interval: 4,
        n_experts: 4,
        top_k: 2,
        moe_inter: 8,
        shared_inter: 8,
        hc_count: cfgj["hc"].as_u64().unwrap() as usize,
        hc_lowrank: 4,
        idx_budget: cfgj["idx_budget"].as_u64().unwrap() as usize,
        idx_ratio: cfgj["idx_ratio"].as_u64().unwrap() as usize,
        idx_head_dim: cfgj["idx_dim"].as_u64().unwrap() as usize,
        idx_kv_heads: cfgj["idx_kv"].as_u64().unwrap() as usize,
        idx_n_heads: cfgj["idx_heads"].as_u64().unwrap() as usize,
        conv_k: 4,
        lin_k_heads: 2,
        lin_v_heads: 2,
        lin_k_dim: 4,
        lin_v_dim: 4,
        rope_theta: 10000.0,
        partial_rotary: 0.5,
        mrope_section: [0, 0, 0],
        eps: cfgj["eps"].as_f64().unwrap() as f32,
        vocab: cfgj["vocab"].as_u64().unwrap() as usize,
        eos: 999,
        max_pos: 128,
        ple_layer: 0,
        ple_dim: cfgj["ple_dim"].as_u64().unwrap() as usize,
        ngram_size: cfgj["ngram_size"].as_u64().unwrap() as usize,
        heads_per_ngram: cfgj["heads_per_ngram"].as_u64().unwrap() as usize,
        ngram_vocab: 0,
        ngram_divisor: 16,
        ngram_parts: 2,
        output_gate_sigmoid: true,
        tie_embeddings: false,
        mtp_layers: 0,
    }
}


/// Постадийная сверка HC на устройстве (norm → down/hc → silu) с host-формулами.
#[test]
fn hc_stages_device_vs_host() {
    let Ok(gpu) = CudaBackend::new(0) else { return };
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("data/qwen4/blocks.json")).unwrap();
    let m = &doc["model"];
    let h = m["cfg"]["hidden"].as_u64().unwrap() as usize;
    let hc = m["cfg"]["hc"].as_u64().unwrap() as usize;
    let eps = m["cfg"]["eps"].as_f64().unwrap() as f32;
    let lowrank = 4usize;
    let t = 6usize;
    let l1 = &m["layers"][0];
    let g = &l1["attn_hc"];
    let nrm = f32s(g, "hc_norm");
    let down = f32s(g, "down");
    let mut s = 7u64;
    let x: Vec<f32> = (0..t * hc * h)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect();
    let up_t = |v: &[f32], sh: Vec<usize>| gpu.from_cpu_f32(v, sh).unwrap();
    // host: normed
    let mut normed_h = vec![0.0f32; t * hc * h];
    rust_inference::qwen4_ops::rmsnorm_grouped_1p(&x, &nrm, t, hc * h, h, eps, &mut normed_h);
    let xt = up_t(&x, vec![t, hc * h]);
    let nt = gpu.zeros(vec![t, hc * h]).unwrap();
    gpu.rmsnorm_grouped(&xt, &up_t(&nrm, vec![hc * h]), &nt, h, eps, true).unwrap();
    let r = rel(&gpu.to_cpu_f32(&nt).unwrap(), &normed_h);
    assert!(r < 5e-5, "normed {r:.2e}");
    // d = normed·downᵀ / hc, затем silu
    let dt = gpu.zeros(vec![t, lowrank]).unwrap();
    gpu.gemm_nt(&nt, &up_t(&down, vec![lowrank, hc * h]), &dt).unwrap();
    let dh: Vec<f32> = {
        let mut d = vec![0.0f32; t * lowrank];
        for r in 0..t {
            for o in 0..lowrank {
                let mut a = 0.0f32;
                for i in 0..hc * h {
                    a += normed_h[r * hc * h + i] * down[o * hc * h + i];
                }
                d[r * lowrank + o] = a / hc as f32;
            }
        }
        d
    };
    let d2 = gpu.zeros(vec![t, lowrank]).unwrap();
    gpu.scale(&dt, &d2, 1.0 / hc as f32).unwrap();
    let r = rel(&gpu.to_cpu_f32(&d2).unwrap(), &dh);
    assert!(r < 5e-5, "d/hc {r:.2e}");
    let ds_t = gpu.zeros(vec![t, lowrank]).unwrap();
    gpu.silu(&d2, &ds_t).unwrap();
    let dsh: Vec<f32> = dh.iter().map(|v| v / (1.0 + (-v).exp())).collect();
    let r = rel(&gpu.to_cpu_f32(&ds_t).unwrap(), &dsh);
    assert!(r < 5e-5, "silu {r:.2e}");
}

/// Постадийная сверка device-пути GDN с host-эталоном (`gdn_run`).
#[test]
fn gdn_stages_device_vs_host() {
    let Ok(gpu) = CudaBackend::new(0) else { return };
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("data/qwen4/blocks.json")).unwrap();
    let m = &doc["model"];
    let h = m["cfg"]["hidden"].as_u64().unwrap() as usize;
    let eps = m["cfg"]["eps"].as_f64().unwrap() as f32;
    let t = 6usize;
    let l0 = &m["layers"][0];
    let gj = &l0["gdn"];
    let a_log = f32s(gj, "A_log");
    let a_neg: Vec<f32> = a_log.iter().map(|v| -v.exp()).collect();
    let (kh, vh, kd, vd) = (2usize, 2usize, 4usize, 4usize);
    let conv_dim = kh * kd * 2 + vh * vd;
    let up_t = |v: &[f32], sh: Vec<usize>| gpu.from_cpu_f32(v, sh).unwrap();
    let mut s = 7u64;
    let x: Vec<f32> = (0..t * h)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect();
    let host = rust_inference::qwen4_gdn::gdn_run(
        &GdnWeights {
            in_proj_qkv: &f32s(gj, "in_proj_qkv"),
            in_proj_z: &f32s(gj, "in_proj_z"),
            in_proj_b: &f32s(gj, "in_proj_b"),
            in_proj_a: &f32s(gj, "in_proj_a"),
            conv: &f32s(gj, "conv"),
            a_log: &a_log,
            dt_bias: &f32s(gj, "dt_bias"),
            norm: &f32s(gj, "norm"),
            out_proj: &f32s(gj, "out_proj"),
            k_heads: kh,
            v_heads: vh,
            k_dim: kd,
            v_dim: vd,
            conv_k: 4,
            gate: GateAct::Sigmoid,
        },
        &x,
        t,
        h,
        eps,
        64,
    );
    let xt = up_t(&x, vec![t, h]);
    let proj = gpu.zeros(vec![t, conv_dim]).unwrap();
    gpu.gemm_nt(&xt, &up_t(&f32s(gj, "in_proj_qkv"), vec![conv_dim, h]), &proj).unwrap();
    let st = gpu.zeros(vec![conv_dim, 3]).unwrap();
    let (conv, _) = gpu.gdn_conv(&proj, &up_t(&f32s(gj, "conv"), vec![conv_dim, 4]), &st).unwrap();
    let cs = gpu.zeros(vec![t, conv_dim]).unwrap();
    gpu.silu(&conv, &cs).unwrap();
    let r = rel(&gpu.to_cpu_f32(&cs).unwrap(), &host.conv);
    assert!(r < 5e-5, "gdn conv+silu {r:.2e}");
    let cv = gpu.to_cpu_f32(&cs).unwrap();
    let nk = kh * kd;
    let nv = vh * vd;
    let mut q = vec![0.0f32; t * nk];
    let mut k = vec![0.0f32; t * nk];
    let mut v = vec![0.0f32; t * nv];
    for r in 0..t {
        let row = &cv[r * conv_dim..(r + 1) * conv_dim];
        q[r * nk..(r + 1) * nk].copy_from_slice(&row[..nk]);
        k[r * nk..(r + 1) * nk].copy_from_slice(&row[nk..2 * nk]);
        v[r * nv..(r + 1) * nv].copy_from_slice(&row[2 * nk..]);
    }
    let r = rel(&q, &host.q_raw);
    assert!(r < 5e-5, "gdn q_raw {r:.2e}");
    let r = rel(&k, &host.k_raw);
    assert!(r < 5e-5, "gdn k_raw {r:.2e}");
    let r = rel(&v, &host.v);
    assert!(r < 5e-5, "gdn v {r:.2e}");
    // gates
    let zt = gpu.zeros(vec![t, nv]).unwrap();
    gpu.gemm_nt(&xt, &up_t(&f32s(gj, "in_proj_z"), vec![nv, h]), &zt).unwrap();
    let at = gpu.zeros(vec![t, vh]).unwrap();
    gpu.gemm_nt(&xt, &up_t(&f32s(gj, "in_proj_a"), vec![vh, h]), &at).unwrap();
    let bt = gpu.zeros(vec![t, vh]).unwrap();
    gpu.gemm_nt(&xt, &up_t(&f32s(gj, "in_proj_b"), vec![vh, h]), &bt).unwrap();
    let av = gpu.to_cpu_f32(&at).unwrap();
    let bv = gpu.to_cpu_f32(&bt).unwrap();
    let mut ba = vec![0.0f32; t * 2 * vh];
    ba[..t * vh].copy_from_slice(&av);
    ba[t * vh..].copy_from_slice(&bv);
    let (gdev, bdev) = gpu
        .gdn_gates(&up_t(&ba, vec![t, 2 * vh]), &up_t(&f32s(gj, "dt_bias"), vec![vh]), &up_t(&a_neg, vec![vh]))
        .unwrap();
    let r = rel(&gpu.to_cpu_f32(&bdev).unwrap(), &host.beta);
    assert!(r < 5e-5, "gdn beta {r:.2e}");
    let r = rel(&gpu.to_cpu_f32(&gdev).unwrap(), &host.g);
    assert!(r < 5e-5, "gdn g {r:.2e}");
    // delta rule
    let qt = up_t(&q, vec![t, kh, kd]);
    let kt = up_t(&k, vec![t, kh, kd]);
    let vt = up_t(&v, vec![t, vh, vd]);
    let qn = gpu.gdn_l2norm(&qt, kd, 1e-6).unwrap();
    let kn = gpu.gdn_l2norm(&kt, kd, 1e-6).unwrap();
    let stz = gpu.zeros(vec![vh, vd, kd]).unwrap();
    let (core, _st2) = gpu.gdn_delta_rule_rpt(&qn, &kn, &vt, &gdev, &bdev, &stz).unwrap();
    let r = rel(&gpu.to_cpu_f32(&core).unwrap(), &host.core);
    assert!(r < 5e-5, "gdn core {r:.2e}");
    // RMSNormGated Qwen4: RMSNorm (вес без 1+) * sigmoid(z) — композиция
    // rmsnorm_grouped + sigmoid + mul (репо-оп gdn_norm_gated даёт z·σ(z),
    // это гейт qwen35, не Qwen4).
    let corev = gpu.to_cpu_f32(&core).unwrap();
    let core_flat = up_t(&corev, vec![t * vh, vd]);
    let zv = gpu.to_cpu_f32(&zt).unwrap();
    let z_flat = up_t(&zv, vec![t * vh, vd]);
    let mut nrm = gpu.zeros(vec![t * vh, vd]).unwrap();
    gpu.rmsnorm_grouped(&core_flat, &up_t(&f32s(gj, "norm"), vec![vd]), &mut nrm, vd, eps, false)
        .unwrap();
    let mut sg = gpu.zeros(vec![t * vh, vd]).unwrap();
    gpu.sigmoid(&z_flat, &mut sg).unwrap();
    let mut gn = gpu.zeros(vec![t * vh, vd]).unwrap();
    gpu.mul(&nrm, &sg, &mut gn).unwrap();
    let gnv = gpu.to_cpu_f32(&gn).unwrap();
    let mut want_gn = vec![0.0f32; t * vh * vd];
    let nw = f32s(gj, "norm");
    for r in 0..t * vh {
        let mut ss = 0.0f32;
        for i in 0..vd {
            ss += corev[r * vd + i] * corev[r * vd + i];
        }
        let inv = 1.0 / (ss / vd as f32 + eps).sqrt();
        for i in 0..vd {
            let zz = zv[r * vd + i];
            want_gn[r * vd + i] = corev[r * vd + i] * inv * nw[i] * (1.0 / (1.0 + (-zz).exp()));
        }
    }
    let r = rel(&gnv, &want_gn);
    assert!(r < 5e-5, "gdn norm_gated {r:.2e}");
    let gn2 = gn.view_offset(vec![t, vh * vd], 0);
    let ydev = gpu.zeros(vec![t, h]).unwrap();
    gpu.gemm_nt(&gn2, &up_t(&f32s(gj, "out_proj"), vec![h, vh * vd]), &ydev).unwrap();
    let r = rel(&gpu.to_cpu_f32(&ydev).unwrap(), &host.y);
    assert!(r < 5e-5, "gdn y {r:.2e}");
}

/// QSA sparse-путь при visible > (block_topk+1)·ratio−1: device-индексер
/// (пул pooled-ключей + selection + разреженное внимание) против host-эталона
/// `attention_forward` (та же формула qsa_mask).
#[test]
fn qsa_sparse_attn_matches_host() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let doc: serde_json::Value =
        serde_json::from_str(include_str!("data/qwen4/blocks.json")).unwrap();
    let m = &doc["model"];
    let cfg = tiny_cfg(&doc);
    let h = cfg.hidden;
    let eps = cfg.eps;
    let t = 12usize;
    let mut s = 99u64;
    let x: Vec<f32> = (0..t * h)
        .map(|_| {
            s = s
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((s >> 33) as f32 / (1u64 << 31) as f32) - 1.0
        })
        .collect();
    let up = |v: &[f32], sh: Vec<usize>| gpu.from_cpu_f32(v, sh).unwrap();
    let aj = &m["layers"][1]["attn"];
    let (nh, nkv, hd, idx_heads, idx_dim) = (2usize, 1usize, 8usize, 1usize, 4usize);
    let reorder_q = |src: &[f32]| -> Vec<f32> {
        let mut out = vec![0.0f32; nh * 2 * hd * h];
        for head in 0..nh {
            for d in 0..hd {
                let sq = (head * 2 * hd + d) * h;
                let sg = (head * 2 * hd + hd + d) * h;
                let dq = (head * hd + d) * h;
                let dg = (nh * hd + head * hd + d) * h;
                out[dq..dq + h].copy_from_slice(&src[sq..sq + h]);
                out[dg..dg + h].copy_from_slice(&src[sg..sg + h]);
            }
        }
        out
    };
    let qn = f32s(aj, "q_norm");
    let kn2 = f32s(aj, "k_norm");
    let iq = f32s(aj, "index_q_ln");
    let ik = f32s(aj, "index_k_ln");
    let deva = DevAttn {
        q_proj: up(&reorder_q(&f32s(aj, "q_proj")), vec![nh * 2 * hd, h]),
        k_proj: up(&f32s(aj, "k_proj"), vec![nkv * hd, h]),
        v_proj: up(&f32s(aj, "v_proj"), vec![nkv * hd, h]),
        o_proj: up(&f32s(aj, "o_proj"), vec![h, nh * hd]),
        q_norm: up(&qn, vec![hd]),
        k_norm: up(&kn2, vec![hd]),
        idx_qk: up(&f32s(aj, "index_qk_proj"), vec![(idx_heads + 1) * idx_dim, h]),
        idx_q_ln: up(&iq, vec![idx_dim]),
        idx_k_ln: up(&ik, vec![idx_dim]),
        n_heads: nh,
        n_kv: nkv,
        hd,
        idx_heads,
        idx_dim,
        partial: 0.5,
        theta: 10000.0,
    };
    let mut model = DevModel {
        cfg: cfg.clone(),
        embed: up(&f32s(m, "embed"), vec![cfg.vocab, h]),
        final_hc: DevHc {
            norm: up(&vec![1.0f32; cfg.hc_count * h], vec![cfg.hc_count * h]),
            down: up(&vec![0.0f32; 4 * cfg.hc_count * h], vec![4, cfg.hc_count * h]),
            up: up(&vec![0.0f32; cfg.hc_count * h * 4], vec![cfg.hc_count * h, 4]),
            inject: None,
        },
        layers: Vec::new(),
        ngram: Qwen4Ngram::new(3, 2, 999, vec![1, 2, 3], vec![0, 0, 0, 0], vec![10, 10, 10, 10], 32, 2, 16)
            .unwrap(),
        ple_table: DevPleTable::F32(up(&vec![0.0f32; 8], vec![1, 8])),
        lm_head: up(&vec![0.0f32; h], vec![1, h]),
    };
    let mut kv = rust_inference::nn::KvCache::new(
        &gpu,
        nkv,
        hd,
        rust_inference::dtype::KvFormat::F32,
        rust_inference::dtype::KvFormat::F32,
        10000.0,
        None,
    )
    .unwrap();
    let mut qsa = rust_inference::qwen4_qsa::DevQsaState::new(&gpu, idx_dim, 2).unwrap();
    let xt = up(&x, vec![t, h]);
    let ad = model
        .attn_forward_state(&gpu, &deva, &xt, t, h, eps, Some(&mut kv), Some(&mut qsa))
        .unwrap();
    // Проверка состояния: 12 токенов ratio=2 → 6 полных блоков.
    assert_eq!(qsa.nblocks, 6, "QSA pooled blocks");
    let ah = rust_inference::qwen4_attn::attention_forward(
        &AttnWeights {
            q_proj: &f32s(aj, "q_proj"),
            k_proj: &f32s(aj, "k_proj"),
            v_proj: &f32s(aj, "v_proj"),
            o_proj: &f32s(aj, "o_proj"),
            q_norm: &qn,
            k_norm: &kn2,
            index_qk_proj: &f32s(aj, "index_qk_proj"),
            index_q_ln: &iq,
            index_k_ln: &ik,
            n_heads: nh,
            n_kv: nkv,
            hd,
            idx_heads,
            idx_kv: 1,
            idx_dim,
            idx_budget: m["cfg"]["idx_budget"].as_u64().unwrap() as usize,
            idx_ratio: m["cfg"]["idx_ratio"].as_u64().unwrap() as usize,
            partial: 0.5,
            theta: 10000.0,
            eps,
        },
        &x,
        t,
        h,
    );
    let r = rel(&gpu.to_cpu_f32(&ad).unwrap(), &ah);
    eprintln!("qsa sparse attn t={t}: rel {r:.2e}");
    assert!(r < 5e-5, "qsa sparse attn rel {r:.2e}");

    // Инкрементальный декод: префилл 5 токенов, затем по одному до 12 —
    // проверяем границы блоков (partial → pooled) и переключение
    // causal → sparse на visible=10.
    let host_attn = |xx: &[f32], n: usize| -> Vec<f32> {
        rust_inference::qwen4_attn::attention_forward(
            &AttnWeights {
                q_proj: &f32s(aj, "q_proj"),
                k_proj: &f32s(aj, "k_proj"),
                v_proj: &f32s(aj, "v_proj"),
                o_proj: &f32s(aj, "o_proj"),
                q_norm: &qn,
                k_norm: &kn2,
                index_qk_proj: &f32s(aj, "index_qk_proj"),
                index_q_ln: &iq,
                index_k_ln: &ik,
                n_heads: nh,
                n_kv: nkv,
                hd,
                idx_heads,
                idx_kv: 1,
                idx_dim,
                idx_budget: m["cfg"]["idx_budget"].as_u64().unwrap() as usize,
                idx_ratio: m["cfg"]["idx_ratio"].as_u64().unwrap() as usize,
                partial: 0.5,
                theta: 10000.0,
                eps,
            },
            xx,
            n,
            h,
        )
    };
    let mut kv2 = rust_inference::nn::KvCache::new(
        &gpu,
        nkv,
        hd,
        rust_inference::dtype::KvFormat::F32,
        rust_inference::dtype::KvFormat::F32,
        10000.0,
        None,
    )
    .unwrap();
    let mut qsa2 = rust_inference::qwen4_qsa::DevQsaState::new(&gpu, idx_dim, 2).unwrap();
    let mut pos = 0usize;
    let pre = 5usize;
    let pre_out = model
        .attn_forward_state(
            &gpu,
            &deva,
            &up(&x[..pre * h], vec![pre, h]),
            pre,
            h,
            eps,
            Some(&mut kv2),
            Some(&mut qsa2),
        )
        .unwrap();
    let r = rel(&gpu.to_cpu_f32(&pre_out).unwrap(), &host_attn(&x[..pre * h], pre));
    assert!(r < 5e-5, "qsa incremental prefill rel {r:.2e}");
    assert_eq!(qsa2.nblocks, 2);
    assert_eq!(qsa2.pending_rows, 1);
    pos = pre;
    while pos < t {
        let row = &x[pos * h..(pos + 1) * h];
        let out = model
            .attn_forward_state(
                &gpu,
                &deva,
                &up(row, vec![1, h]),
                1,
                h,
                eps,
                Some(&mut kv2),
                Some(&mut qsa2),
            )
            .unwrap();
        let ov = gpu.to_cpu_f32(&out).unwrap();
        let hv = host_attn(&x[..(pos + 1) * h], pos + 1);
        let r = rel(&ov, &hv[pos * h..(pos + 1) * h]);
        assert!(r < 5e-5, "qsa incremental pos={pos} rel {r:.2e}");
        pos += 1;
    }
    assert_eq!(qsa2.nblocks, 6);
    assert_eq!(qsa2.pending_rows, 0);
    eprintln!("qsa incremental decode: 12 позиций совпали");

    // Больше одного query-чанка в sparse-ветке (chunk=256: t=300 → 256+44).
    // С topk ≥ blocks sparse обязан совпасть с dense на том же входе.
    model.cfg.idx_budget = 2000; // block_topk = 1000 > 150 блоков t=300
    let t2 = 300usize;
    let mut x2 = vec![0.0f32; t2 * h];
    let mut s = 1234567u64;
    for v in x2.iter_mut() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        *v = ((s % 2001) as f32 - 1000.0) / 1000.0;
    }
    let xt2 = up(&x2, vec![t2, h]);
    let run2 = |sparse: bool, dense: bool| -> Vec<f32> {
        let mut kv3 = rust_inference::nn::KvCache::new(
            &gpu,
            nkv,
            hd,
            rust_inference::dtype::KvFormat::F32,
            rust_inference::dtype::KvFormat::F32,
            10000.0,
            None,
        )
        .unwrap();
        let mut q3 = rust_inference::qwen4_qsa::DevQsaState::new(&gpu, idx_dim, 2).unwrap();
        q3.force_sparse = sparse;
        q3.force_dense = dense;
        let out = model
            .attn_forward_state(&gpu, &deva, &xt2, t2, h, eps, Some(&mut kv3), Some(&mut q3))
            .unwrap();
        gpu.to_cpu_f32(&out).unwrap()
    };
    let out_d = run2(false, true);
    let out_s = run2(true, false);
    let r = rel(&out_s, &out_d);
    eprintln!("qsa sparse vs dense t=300 (2 query chunks): rel {r:.2e}");
    assert!(r < 5e-4, "qsa t=300 sparse vs dense rel {r:.2e}");
}

#[test]
fn grouped_moe_gemm_matches_reference() {
    use rust_inference::dtype::WeightFormat;
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let e_count = 3usize;
    let rows = 64usize;
    let k = 64usize;
    let top_k = 2usize;
    let t = 9usize;
    // Веса: nibble = детерминированный узор, масштаб блока E4M3 = 1.0 (0x38).
    let rb = WeightFormat::Nvfp4Rg16.row_bytes(k);
    let mut bytes = vec![0u8; e_count * rows * rb];
    for e in 0..e_count {
        for r in 0..rows {
            let base = (e * rows + r) * rb;
            for j in 0..(k / 2) {
                let lo = ((e * 7 + r * 3 + j * 5) % 16) as u8;
                let hi = ((e * 5 + r * 11 + j * 13 + 7) % 16) as u8;
                bytes[base + j] = lo | (hi << 4);
            }
            for b in 0..(k / 16) {
                bytes[base + k / 2 + b] = 0x38; // E4M3 1.0
            }
        }
    }
    let e2m1 = |n: u8| -> f32 {
        let mag = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][(n & 7) as usize];
        if n & 8 != 0 { -mag } else { mag }
    };
    let gs_v: Vec<f32> = (0..e_count).map(|e| 0.5 + 0.25 * e as f32).collect();
    let bank = gpu
        .from_quantized(&bytes, vec![e_count * rows, k], WeightFormat::Nvfp4Rg16)
        .unwrap();
    let gs_t = gpu.from_cpu_f32(&gs_v, vec![e_count]).unwrap();
    // x [t, k]
    let x: Vec<f32> = (0..t * k)
        .map(|i| (((i * 37 + 11) % 101) as f32 - 50.0) / 37.0)
        .collect();
    let xt = gpu.from_cpu_f32(&x, vec![t, k]).unwrap();
    // ids [t, top_k]: детерминированные, с повторами
    let mut ids = vec![0usize; t * top_k];
    for i in 0..ids.len() {
        ids[i] = (i * 5 + i / 3) % e_count;
    }
    let mut counts = vec![0usize; e_count];
    for &e in &ids {
        counts[e] += 1;
    }
    let mut offs = vec![0f32; e_count + 1];
    let mut acc = 0;
    for e in 0..e_count {
        offs[e] = acc as f32;
        acc += counts[e];
    }
    offs[e_count] = acc as f32;
    let mut cur: Vec<usize> = offs[..e_count].iter().map(|&v| v as usize).collect();
    let mut slots = vec![0f32; ids.len()];
    for (slot, &e) in ids.iter().enumerate() {
        slots[cur[e]] = slot as f32;
        cur[e] += 1;
    }
    let offs_t = gpu.from_cpu_f32(&offs, vec![e_count + 1]).unwrap();
    let slots_t = gpu.from_cpu_f32(&slots, vec![ids.len()]).unwrap();
    let total = t * top_k;
    let max_tiles = counts.iter().copied().max().unwrap().div_ceil(64);
    for (div_mode, div) in [(0usize, top_k), (1usize, 1usize)] {
        let y = gpu.zeros(vec![total, rows]).unwrap();
        // Для div=1 вход — матрица слотов [total, k] (для теста — те же x-строки,
        // разложенные по слотам), для div=top_k — x токена slot/top_k.
        let (ain, arows) = if div_mode == 0 {
            (&xt, t)
        } else {
            let mut xa = vec![0f32; total * k];
            for s in 0..total {
                xa[s * k..(s + 1) * k].copy_from_slice(&x[(s / top_k) * k..(s / top_k + 1) * k]);
            }
            let at = gpu.from_cpu_f32(&xa, vec![total, k]).unwrap();
            // держим at живым до конца проверки через Box? вернём владение
            let y = y;
            let arows = total;
            // считаем и проверяем сразу
            gpu.moe_grouped_gemm_nvfp4(
                &at, &bank, &gs_t, &offs_t, &slots_t, &y, e_count, rows, div, max_tiles,
            )
            .unwrap();
            let got = gpu.to_cpu_f32(&y).unwrap();
            let mut worst = 0f32;
            for slot in 0..total {
                let tok = slot / top_k; // входная строка slot = x[slot/top_k]
                let e = ids[slot];
                for r in 0..rows {
                    let base = (e * rows + r) * rb;
                    let mut sum = 0f32;
                    for d in 0..k {
                        let byte = bytes[base + d / 2];
                        let nib = if d % 2 == 0 { byte & 0xF } else { byte >> 4 };
                        let wv = e2m1(nib) * gs_v[e];
                        sum += x[tok * k + d] * wv;
                    }
                    worst = worst.max((sum - got[slot * rows + r]).abs());
                }
            }
            assert!(worst < 2e-4, "div=1 grouped MoE Δmax {worst}");
            let _ = arows;
            continue;
        };
        let _ = arows;
        gpu.moe_grouped_gemm_nvfp4(
            ain, &bank, &gs_t, &offs_t, &slots_t, &y, e_count, rows, div, max_tiles,
        )
        .unwrap();
        let got = gpu.to_cpu_f32(&y).unwrap();
        let mut worst = 0f32;
        for slot in 0..total {
            let tok = slot / top_k;
            let e = ids[slot];
            for r in 0..rows {
                let base = (e * rows + r) * rb;
                let mut sum = 0f32;
                for d in 0..k {
                    let byte = bytes[base + d / 2];
                    let nib = if d % 2 == 0 { byte & 0xF } else { byte >> 4 };
                    let wv = e2m1(nib) * gs_v[e];
                    sum += x[tok * k + d] * wv;
                }
                worst = worst.max((sum - got[slot * rows + r]).abs());
            }
        }
        assert!(worst < 2e-4, "div={div} grouped MoE Δmax {worst}");
    }
}

#[test]
fn argmax_rows_gpu_matches_host() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let rows = 3usize;
    let vocab = 37usize;
    let data: Vec<f32> = (0..rows * vocab)
        .map(|i| {
            let r = i / vocab;
            let c = i % vocab;
            if (r, c) == (1, 5) || (r, c) == (1, 30) {
                7.5
            } else {
                ((i * 13 + 7) % 29) as f32 * 0.05 - 0.7
            }
        })
        .collect();
    let t = gpu.from_cpu_f32(&data, vec![rows, vocab]).unwrap();
    let (ids, lse) = gpu.argmax_rows(&t, None).unwrap();
    assert_eq!(ids.len(), rows);
    assert_eq!(lse.len(), rows);
    for r in 0..rows {
        let row = &data[r * vocab..(r + 1) * vocab];
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in row.iter().enumerate() {
            if v > bv {
                bv = v;
                bi = i;
            }
        }
        let sum: f32 = row.iter().map(|&v| (v - bv).exp()).sum();
        assert_eq!(ids[r] as usize, bi, "row {r}");
        assert!((lse[r] - sum.ln()).abs() < 1e-4, "lse row {r}: {} vs {}", lse[r], sum.ln());
    }
    // tie: (1,5) и (1,30) равны — берём меньший индекс
    assert_eq!(ids[1], 5);
}

#[test]
fn argmax_rows_large_vocab_chunked_matches_host() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let rows = 4usize;
    let vocab = 50_000usize;
    let mut data: Vec<f32> = (0..rows * vocab)
        .map(|i| ((i * 17 + 3) % 97) as f32 * 0.02 - 1.0)
        .collect();
    // Tie across chunks + NaN handling in another row.
    data[vocab + 5] = 9.0;
    data[vocab + 49_000] = 9.0;
    data[2 * vocab + 49_999] = 11.0;
    data[3 * vocab + 100] = f32::NAN;
    let t = gpu.from_cpu_f32(&data, vec![rows, vocab]).unwrap();
    let (ids, lse) = gpu.argmax_rows(&t, None).unwrap();
    for r in 0..rows {
        let row = &data[r * vocab..(r + 1) * vocab];
        let (mut bi, mut bv) = (0usize, f32::NEG_INFINITY);
        for (i, &v) in row.iter().enumerate() {
            if v.is_finite() && v > bv {
                bv = v;
                bi = i;
            }
        }
        let sum: f32 = row
            .iter()
            .filter(|v| v.is_finite())
            .map(|&v| (v - bv).exp())
            .sum();
        assert_eq!(ids[r] as usize, bi, "row {r}");
        assert!(
            (lse[r] - (bv + sum.ln())).abs() < 2e-3,
            "lse row {r}: {} vs {}",
            lse[r],
            bv + sum.ln()
        );
    }
    assert_eq!(ids[1], 5);
    assert_eq!(ids[2] as usize, 49_999);
}
