//! Паритет fused-операций Qwen4 на CUDA с наивным эталоном (малые формы).
#![cfg(all(feature = "cuda", feature = "cpu"))]

use half::bf16;
use rust_inference::backend::Backend;
use rust_inference::cuda::CudaBackend;

fn rnd(seed: &mut u64, n: usize, scale: f32) -> Vec<f32> {
    let mut v = Vec::with_capacity(n);
    for _ in 0..n {
        *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((*seed >> 33) as u32 as f32) / (u32::MAX as f32);
        v.push((u * 2.0 - 1.0) * scale);
    }
    v
}

fn bf_rowmajor(v: &[f32]) -> Vec<bf16> {
    v.iter().map(|&x| bf16::from_f32(x)).collect()
}

fn close(name: &str, got: &[f32], want: &[f32], tol: f32) {
    assert_eq!(got.len(), want.len(), "{name}: len");
    let mut worst = 0.0f32;
    let mut wi = 0;
    for (i, (a, b)) in got.iter().zip(want).enumerate() {
        let d = (a - b).abs();
        if d > worst {
            worst = d;
            wi = i;
        }
    }
    assert!(
        worst <= tol,
        "{name}: max diff {worst} at {wi}: got {} want {}",
        got[wi],
        want[wi]
    );
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[test]
fn fused_qwen4_ops_match_reference() {
    let Ok(be) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let mut seed = 0x1234_5678u64;

    // embed_hc: [t, hc*d]
    {
        let (t, rows, d, hc) = (3usize, 5usize, 8usize, 2usize);
        let table = rnd(&mut seed, rows * d, 1.0);
        let tt = be.from_cpu_f32(&table, vec![rows, d]).unwrap();
        let ids = [4u32, 0, 2];
        let mut out = be.empty(vec![t, hc * d]).unwrap();
        assert!(be.embed_hc(&ids, &tt, &out, hc).unwrap());
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; t * hc * d];
        for r in 0..t {
            for c in 0..hc {
                for j in 0..d {
                    want[r * hc * d + c * d + j] = table[ids[r] as usize * d + j];
                }
            }
        }
        close("embed_hc", &got, &want, 1e-6);
    }

    // gemm_nt_scale_silu: m=1 и m=4
    for m in [1usize, 4] {
        let (n, k) = (12usize, 32usize);
        let a = rnd(&mut seed, m * k, 0.5);
        let wb = bf_rowmajor(&rnd(&mut seed, n * k, 0.5));
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let wt = be.from_cpu_bf16_rows(&wb, vec![n, k]).unwrap();
        let mut out = be.empty(vec![m, n]).unwrap();
        let scale = 0.25f32;
        assert!(be.gemm_nt_scale_silu(&at, &wt, &out, scale).unwrap());
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for r in 0..n {
                let mut acc = 0f32;
                for j in 0..k {
                    acc += a[i * k + j] * f32::from(wb[r * k + j]);
                }
                let v = acc * scale;
                want[i * n + r] = v / (1.0 + (-v).exp());
            }
        }
        close("gemm_nt_scale_silu", &got, &want, 1e-4);
    }

    // hc_up_mix: t=1 и t=4
    for t in [1usize, 4] {
        let (h, hc, lr) = (8usize, 4usize, 16usize);
        let width = hc * h;
        let ds = rnd(&mut seed, t * lr, 0.5);
        let wb = bf_rowmajor(&rnd(&mut seed, width * lr, 0.5));
        let normed = rnd(&mut seed, t * width, 1.0);
        let dst = be.from_cpu_f32(&ds, vec![t, lr]).unwrap();
        let upt = be.from_cpu_bf16_rows(&wb, vec![width, lr]).unwrap();
        let nt = be.from_cpu_f32(&normed, vec![t, width]).unwrap();
        let mut mixed = be.empty(vec![t, h]).unwrap();
        assert!(be.hc_up_mix(&dst, &upt, &nt, &mixed, t, width, h, hc).unwrap());
        let got = be.to_cpu_f32(&mixed).unwrap();
        let mut want = vec![0f32; t * h];
        for tt in 0..t {
            for j in 0..h {
                let mut total = 0f32;
                for c in 0..hc {
                    let row = c * h + j;
                    let mut acc = 0f32;
                    for q in 0..lr {
                        acc += ds[tt * lr + q] * f32::from(wb[row * lr + q]);
                    }
                    total += sigmoid(acc) * normed[tt * width + row];
                }
                want[tt * h + j] = total / hc as f32;
            }
        }
        close("hc_up_mix", &got, &want, 1e-4);
    }

    // hc_inject_add
    for t in [1usize, 3] {
        let (h, hc) = (8usize, 4usize);
        let width = hc * h;
        let normed = rnd(&mut seed, t * width, 1.0);
        let wb = bf_rowmajor(&rnd(&mut seed, hc * width, 0.5));
        let x = rnd(&mut seed, t * width, 1.0);
        let block = rnd(&mut seed, t * h, 1.0);
        let nt = be.from_cpu_f32(&normed, vec![t, width]).unwrap();
        let iwt = be.from_cpu_bf16_rows(&wb, vec![hc, width]).unwrap();
        let xt = be.from_cpu_f32(&x, vec![t, width]).unwrap();
        let bt = be.from_cpu_f32(&block, vec![t, h]).unwrap();
        let mut out = be.empty(vec![t, width]).unwrap();
        assert!(be.hc_inject_add(&nt, &iwt, &xt, &bt, &out, t, h, hc).unwrap());
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; t * width];
        for tt in 0..t {
            for c in 0..hc {
                let mut dot = 0f32;
                for i in 0..width {
                    dot += normed[tt * width + i] * f32::from(wb[c * width + i]);
                }
                let inj = 2.0 * sigmoid(dot / hc as f32);
                for j in 0..h {
                    let idx = tt * width + c * h + j;
                    want[idx] = x[idx] + block[tt * h + j] * inj;
                }
            }
        }
        close("hc_inject_add", &got, &want, 1e-4);
    }

    // silu_mul_tensors, moe_shared_scale, moe_slots_combine_add,
    // gdn_norm_gated_sigmoid
    {
        let n = 64usize;
        let g = rnd(&mut seed, n, 1.0);
        let u = rnd(&mut seed, n, 1.0);
        let gt = be.from_cpu_f32(&g, vec![n]).unwrap();
        let ut = be.from_cpu_f32(&u, vec![n]).unwrap();
        let out = be.empty(vec![n]).unwrap();
        be.silu_mul_tensors(&gt, &ut, &out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        let want: Vec<f32> = g
            .iter()
            .zip(&u)
            .map(|(&gg, &uu)| (gg * sigmoid(gg)) * uu)
            .collect();
        close("silu_mul_tensors", &got, &want, 1e-5);
    }
    {
        let (t, h) = (3usize, 16usize);
        let x = rnd(&mut seed, t * h, 1.0);
        let sd = rnd(&mut seed, t * h, 1.0);
        let wb = bf_rowmajor(&rnd(&mut seed, h, 0.5));
        let xt = be.from_cpu_f32(&x, vec![t, h]).unwrap();
        let sdt = be.from_cpu_f32(&sd, vec![t, h]).unwrap();
        let gt = be.from_cpu_bf16_rows(&wb, vec![1, h]).unwrap();
        let out = be.empty(vec![t, h]).unwrap();
        assert!(be.moe_shared_scale(&sdt, &xt, &gt, &out, t, h).unwrap());
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; t * h];
        for tt in 0..t {
            let mut dot = 0f32;
            for i in 0..h {
                dot += x[tt * h + i] * f32::from(wb[i]);
            }
            let sc = sigmoid(dot);
            for i in 0..h {
                want[tt * h + i] = sd[tt * h + i] * sc;
            }
        }
        close("moe_shared_scale", &got, &want, 1e-4);
    }
    {
        let (t, top, h) = (2usize, 4usize, 16usize);
        let y = rnd(&mut seed, t * top * h, 1.0);
        let wts = rnd(&mut seed, t * top, 1.0);
        let shared = rnd(&mut seed, t * h, 1.0);
        let yt = be.from_cpu_f32(&y, vec![t * top, h]).unwrap();
        let wt = be.from_cpu_f32(&wts, vec![t, top]).unwrap();
        let st = be.from_cpu_f32(&shared, vec![t, h]).unwrap();
        let out = be.empty(vec![t, h]).unwrap();
        assert!(be.moe_slots_combine_add(&yt, &wt, &st, &out, t, top, h).unwrap());
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; t * h];
        for tt in 0..t {
            for i in 0..h {
                let mut s = shared[tt * h + i];
                for k in 0..top {
                    s += wts[tt * top + k] * y[(tt * top + k) * h + i];
                }
                want[tt * h + i] = s;
            }
        }
        close("moe_slots_combine_add", &got, &want, 1e-5);
    }
    {
        let (rows, hd) = (5usize, 16usize);
        let x = rnd(&mut seed, rows * hd, 1.0);
        let z = rnd(&mut seed, rows * hd, 1.0);
        let w = rnd(&mut seed, hd, 1.0);
        let xt = be.from_cpu_f32(&x, vec![rows * hd]).unwrap();
        let zt = be.from_cpu_f32(&z, vec![rows * hd]).unwrap();
        let wt = be.from_cpu_f32(&w, vec![hd]).unwrap();
        let out = be.empty(vec![rows * hd]).unwrap();
        assert!(be.gdn_norm_gated_sigmoid(&xt, &zt, &wt, &out, 1e-5).unwrap());
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; rows * hd];
        for r in 0..rows {
            let row = &x[r * hd..(r + 1) * hd];
            let inv = 1.0
                / (row.iter().map(|v| v * v).sum::<f32>() / hd as f32 + 1e-5).sqrt();
            for i in 0..hd {
                want[r * hd + i] =
                    row[i] * inv * w[i] * sigmoid(z[r * hd + i]);
            }
        }
        close("gdn_norm_gated_sigmoid", &got, &want, 1e-4);
    }

    // int8 per-32 block kb-major gemm_nt (путь эксперимента QWEN4_QUANT_DENSE)
    for m in [1usize, 8] {
        let (n, k) = (16usize, 64usize);
        let wf = rnd(&mut seed, n * k, 0.7);
        let nblk = k / 32;
        let mut q = vec![0i8; n * k];
        let mut sc = vec![0f32; nblk * n];
        for r in 0..n {
            for kb in 0..nblk {
                let base = r * k + kb * 32;
                let mx = wf[base..base + 32]
                    .iter()
                    .fold(0f32, |a, &v| a.max(v.abs()));
                let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                sc[kb * n + r] = s;
                for j in 0..32 {
                    q[(kb * n + r) * 32 + j] = (wf[base + j] / s)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let a = rnd(&mut seed, m * k, 0.5);
        let wt = be.from_cpu_i8(&q, &sc, vec![n, k]).unwrap();
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for r in 0..n {
                let mut acc = 0f32;
                for kb in 0..nblk {
                    let s = sc[kb * n + r];
                    for j in 0..32 {
                        let wj = q[(kb * n + r) * 32 + j] as f32 * s;
                        acc += a[i * k + kb * 32 + j] * wj;
                    }
                }
                want[i * n + r] = acc;
            }
        }
        close("int8 gemm_nt", &got, &want, 2e-2);
    }
    // int8 gemm_nt на крупных k и разных m (m=1 splitk, m=8/28 tiled)
    for (m, n, k) in [(1usize, 64usize, 2048usize), (8, 64, 2048), (8, 64, 8192), (28, 64, 2048)] {
        let wf = rnd(&mut seed, n * k, 0.7);
        let nblk = k / 32;
        let mut q = vec![0i8; n * k];
        let mut sc = vec![0f32; nblk * n];
        for r in 0..n {
            for kb in 0..nblk {
                let base = r * k + kb * 32;
                let mx = wf[base..base + 32].iter().fold(0f32, |a, &v| a.max(v.abs()));
                let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                sc[kb * n + r] = s;
                for j in 0..32 {
                    q[(kb * n + r) * 32 + j] = (wf[base + j] / s).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let a = rnd(&mut seed, m * k, 0.5);
        let wt = be.from_cpu_i8(&q, &sc, vec![n, k]).unwrap();
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for r in 0..n {
                let mut acc = 0f32;
                for kb in 0..nblk {
                    let s = sc[kb * n + r];
                    for j in 0..32 {
                        acc += a[i * k + kb * 32 + j] * (q[(kb * n + r) * 32 + j] as f32 * s);
                    }
                }
                want[i * n + r] = acc;
            }
        }
        close(&format!("int8 gemm_nt m={m} n={n} k={k}"), &got, &want, 5e-2);
    }

    // Группировка слотов + grouped_small MoE против батчевого слот-ядра.
    {
        let (t, top, e_count, rows, k) = (4usize, 8usize, 12usize, 16usize, 128usize);
        let total = t * top;
        // ids: уникальные эксперты в строке токена
        let mut ids_v = vec![0f32; total];
        for tok in 0..t {
            for j in 0..top {
                ids_v[tok * top + j] = ((tok * 3 + j * 5) % e_count) as f32;
            }
        }
        let rb = k / 2 + k / 16;
        let mut bytes = vec![0u8; e_count * rows * rb];
        let mut seed2 = 0xdead_beefu64;
        for e in 0..e_count {
            for r in 0..rows {
                let base = (e * rows + r) * rb;
                for i in 0..k / 2 {
                    seed2 = seed2.wrapping_mul(6364136223846793005).wrapping_add(1);
                    bytes[base + i] = (seed2 >> 40) as u8;
                }
                for i in 0..k / 16 {
                    bytes[base + k / 2 + i] = 0x38; // e4m3 1.0
                }
            }
        }
        let bank = be
            .from_cpu_packed(&bytes, 18, rb, vec![e_count * rows, k])
            .unwrap();
        let gs_v = vec![1.0f32; e_count];
        let x = rnd(&mut seed, t * k, 0.5);
        let ids_t = be.from_cpu_f32(&ids_v, vec![t, top]).unwrap();
        let gs_t = be.from_cpu_f32(&gs_v, vec![e_count]).unwrap();
        let xt = be.from_cpu_f32(&x, vec![t, k]).unwrap();

        let mut ae = be.empty(vec![e_count]).unwrap();
        let mut ao = be.empty(vec![e_count + 1]).unwrap();
        let mut ac = be.empty(vec![1]).unwrap();
        let mut slots = be.empty(vec![total]).unwrap();
        assert!(be
            .moe_group_active_slots(&ids_t, &ae, &ao, &ac, &slots, total, e_count)
            .unwrap());

        let mut y_b = be.empty(vec![total, rows]).unwrap();
        be.moe_experts_mv_nvfp4_slots_batch(&xt, &bank, &ids_t, &gs_t, &y_b, rows, top, t)
            .unwrap();
        let mut y_g = be.empty(vec![total, rows]).unwrap();
        assert!(be
            .moe_experts_mv_nvfp4_grouped_small(
                &xt, &bank, &gs_t, &ae, &ao, &ac, &slots, &y_g, rows, k, top, total,
            )
            .unwrap());
        close(
            "grouped_small gate",
            &be.to_cpu_f32(&y_g).unwrap(),
            &be.to_cpu_f32(&y_b).unwrap(),
            2e-3,
        );
        // down: у каждого слота свой вход, div=1
        let act = rnd(&mut seed, total * k, 0.5);
        let act_t = be.from_cpu_f32(&act, vec![total, k]).unwrap();
        let mut d_b = be.empty(vec![total, rows]).unwrap();
        be.moe_experts_mv_nvfp4_slots_multi_batch(
            &act_t, &bank, &ids_t, &gs_t, &d_b, rows, total,
        )
        .unwrap();
        let mut d_g = be.empty(vec![total, rows]).unwrap();
        assert!(be
            .moe_experts_mv_nvfp4_grouped_small(
                &act_t, &bank, &gs_t, &ae, &ao, &ac, &slots, &d_g, rows, k, 1, total,
            )
            .unwrap());
        close(
            "grouped_small down",
            &be.to_cpu_f32(&d_g).unwrap(),
            &be.to_cpu_f32(&d_b).unwrap(),
            2e-3,
        );
    }

    // GDN Qwen4 tail (fused) vs прежняя цепочка ops на тех же данных.
    for t in [1usize, 3] {
        let (hk, hv, kd, vd, conv_k) = (2usize, 4usize, 16usize, 16usize, 4usize);
        let conv_dim = 2 * hk * kd + hv * vd;
        let proj = rnd(&mut seed, t * conv_dim, 0.5);
        let conv_w = rnd(&mut seed, conv_dim * conv_k, 0.5);
        let conv_st = rnd(&mut seed, conv_dim * (conv_k - 1), 0.5);
        let ssm = rnd(&mut seed, hv * vd * kd, 0.3);
        let g = rnd(&mut seed, t * hv, 0.2);
        let beta = rnd(&mut seed, t * hv, 0.5);
        let pt = be.from_cpu_f32(&proj, vec![t, conv_dim]).unwrap();
        let cwt = be.from_cpu_f32(&conv_w, vec![conv_dim, conv_k]).unwrap();
        let cst = be.from_cpu_f32(&conv_st, vec![conv_dim, conv_k - 1]).unwrap();
        let sst = be.from_cpu_f32(&ssm, vec![hv, vd, kd]).unwrap();
        let gt = be.from_cpu_f32(&g, vec![t, hv]).unwrap();
        let bt = be.from_cpu_f32(&beta, vec![t, hv]).unwrap();
        // reference old chain
        let (conv_ref, ns_ref) = be.gdn_conv(&pt, &cwt, &cst).unwrap();
        let mut conv_s = be.empty(vec![t, conv_dim]).unwrap();
        be.silu(&conv_ref, &mut conv_s).unwrap();
        let nk = hk * kd;
        let mut qf = be.empty(vec![t, nk]).unwrap();
        let mut kf = be.empty(vec![t, nk]).unwrap();
        let mut vf = be.empty(vec![t, hv * vd]).unwrap();
        be.slice_last(&conv_s, &mut qf, 0).unwrap();
        be.slice_last(&conv_s, &mut kf, nk).unwrap();
        be.slice_last(&conv_s, &mut vf, 2 * nk).unwrap();
        let qv = qf.view(vec![t, hk, kd]);
        let kv = kf.view(vec![t, hk, kd]);
        let vv = vf.view(vec![t, hv, vd]);
        let qn = be.gdn_l2norm(&qv, kd, 1e-6).unwrap();
        let kn = be.gdn_l2norm(&kv, kd, 1e-6).unwrap();
        let (out_ref, ssm_ref) = be.gdn_delta_rule_rpt(&qn, &kn, &vv, &gt, &bt, &sst).unwrap();
        // fused
        let sst2 = be.from_cpu_f32(&ssm, vec![hv, vd, kd]).unwrap();
        let sst_out = be.empty(vec![hv, vd, kd]).unwrap();
        let (out_f, ns_f) = be
            .gdn_qwen4_tail(&pt, &cwt, &cst, &sst2, &sst_out, &gt, &bt, t, conv_dim, conv_k, kd, nk, hv, 1e-6)
            .unwrap()
            .expect("tail supported");
        close("gdn tail out", &be.to_cpu_f32(&out_f).unwrap(), &be.to_cpu_f32(&out_ref).unwrap(), 2e-4);
        close("gdn tail conv", &be.to_cpu_f32(&ns_f).unwrap(), &be.to_cpu_f32(&ns_ref).unwrap(), 1e-5);
        close("gdn tail ssm", &be.to_cpu_f32(&sst_out).unwrap(), &be.to_cpu_f32(&ssm_ref).unwrap(), 2e-4);
    }

    // small-n split-K GEMV: n=256, k=512 (gemm_nt и fused scale_silu)
    for m in [1usize, 5] {
        let (n, k) = (256usize, 1024usize);
        let a = rnd(&mut seed, m * k, 0.5);
        let wb = bf_rowmajor(&rnd(&mut seed, n * k, 0.5));
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let wt = be.from_cpu_bf16_rows(&wb, vec![n, k]).unwrap();
        let mut out = be.empty(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for r in 0..n {
                let mut acc = 0f32;
                for j in 0..k {
                    acc += a[i * k + j] * f32::from(wb[r * k + j]);
                }
                want[i * n + r] = acc;
            }
        }
        close("gemm_nt small-n", &got, &want, 5e-4);

        let scale = 0.125f32;
        let mut out2 = be.empty(vec![m, n]).unwrap();
        assert!(be.gemm_nt_scale_silu(&at, &wt, &out2, scale).unwrap());
        let got2 = be.to_cpu_f32(&out2).unwrap();
        let want2: Vec<f32> = want
            .iter()
            .map(|&acc| {
                let v = acc * scale;
                v / (1.0 + (-v).exp())
            })
            .collect();
        close("scale_silu small-n", &got2, &want2, 5e-4);
    }

    // Два последовательных шага fused GDN tail (t=1): conv/ssm на месте.
    {
        let (hk, hv, kd, vd, conv_k) = (2usize, 4usize, 16usize, 16usize, 4usize);
        let conv_dim = 2 * hk * kd + hv * vd;
        let nk = hk * kd;
        let conv_w = rnd(&mut seed, conv_dim * conv_k, 0.5);
        let cwt = be.from_cpu_f32(&conv_w, vec![conv_dim, conv_k]).unwrap();
        let mut cst_f = rnd(&mut seed, conv_dim * (conv_k - 1), 0.5);
        let mut ssm_f = rnd(&mut seed, hv * vd * kd, 0.3);
        let mut cst_ref = be.from_cpu_f32(&cst_f, vec![conv_dim, conv_k - 1]).unwrap();
        let mut ssm_ref = be.from_cpu_f32(&ssm_f, vec![hv, vd, kd]).unwrap();
        let mut cst_t = cst_ref.clone();
        let mut ssm_t = be.from_cpu_f32(&ssm_f, vec![hv, vd, kd]).unwrap();
        for step in 0..2 {
            let proj = rnd(&mut seed, conv_dim, 0.5);
            let g = rnd(&mut seed, hv, 0.2);
            let beta = rnd(&mut seed, hv, 0.5);
            let pt = be.from_cpu_f32(&proj, vec![1, conv_dim]).unwrap();
            let gt = be.from_cpu_f32(&g, vec![1, hv]).unwrap();
            let bt = be.from_cpu_f32(&beta, vec![1, hv]).unwrap();
            let (conv_r, ns_r) = be.gdn_conv(&pt, &cwt, &cst_ref).unwrap();
            let mut cs = be.empty(vec![1, conv_dim]).unwrap();
            be.silu(&conv_r, &mut cs).unwrap();
            let mut qf = be.empty(vec![1, nk]).unwrap();
            let mut kf = be.empty(vec![1, nk]).unwrap();
            let mut vf = be.empty(vec![1, hv * vd]).unwrap();
            be.slice_last(&cs, &mut qf, 0).unwrap();
            be.slice_last(&cs, &mut kf, nk).unwrap();
            be.slice_last(&cs, &mut vf, 2 * nk).unwrap();
            let qn = be.gdn_l2norm(&qf.view(vec![1, hk, kd]), kd, 1e-6).unwrap();
            let kn = be.gdn_l2norm(&kf.view(vec![1, hk, kd]), kd, 1e-6).unwrap();
            let (out_r, ss_r) = be
                .gdn_delta_rule_rpt(&qn, &kn, &vf.view(vec![1, hv, vd]), &gt, &bt, &ssm_ref)
                .unwrap();
            cst_ref = ns_r;
            ssm_ref = ss_r;
            let ssm_t_out = be.empty(vec![hv, vd, kd]).unwrap();
            let (out_t, ns_t) = be
                .gdn_qwen4_tail(&pt, &cwt, &cst_t, &ssm_t, &ssm_t_out, &gt, &bt, 1, conv_dim, conv_k, kd, nk, hv, 1e-6)
                .unwrap()
                .unwrap();
            ssm_t = ssm_t_out;
            cst_t = ns_t;
            close(
                &format!("gdn seq step {step} out"),
                &be.to_cpu_f32(&out_t).unwrap(),
                &be.to_cpu_f32(&out_r).unwrap(),
                2e-4,
            );
            close(
                &format!("gdn seq step {step} ssm"),
                &be.to_cpu_f32(&ssm_t).unwrap(),
                &be.to_cpu_f32(&ssm_ref).unwrap(),
                2e-4,
            );
            close(
                &format!("gdn seq step {step} conv"),
                &be.to_cpu_f32(&cst_t).unwrap(),
                &be.to_cpu_f32(&cst_ref).unwrap(),
                1e-5,
            );
        }
        let _ = (&mut cst_f, &mut ssm_f);
    }

    // rmsnorm_rope_head fused vs rmsnorm_grouped + rope_head
    {
        let (rows, heads, hd, rot) = (3usize, 2usize, 256usize, 64usize);
        let half = rot / 2;
        let x = rnd(&mut seed, rows * heads * hd, 1.0);
        let w = rnd(&mut seed, heads * hd, 0.5);
        let cos = rnd(&mut seed, rows * half, 1.0);
        let sin = rnd(&mut seed, rows * half, 1.0);
        let eps = 1e-6f32;
        let xt = be.from_cpu_f32(&x, vec![rows, heads * hd]).unwrap();
        let wt = be.from_cpu_f32(&w, vec![heads * hd]).unwrap();
        let ct = be.from_cpu_f32(&cos, vec![rows, half]).unwrap();
        let st = be.from_cpu_f32(&sin, vec![rows, half]).unwrap();
        let mut yf = be.empty(vec![rows, heads * hd]).unwrap();
        assert!(be.rmsnorm_rope_head(&xt, &wt, &ct, &st, &yf, rows, heads, hd, rot, eps, true).unwrap());
        let mut yn = be.empty(vec![rows, heads * hd]).unwrap();
        be.rmsnorm_grouped(&xt, &wt, &yn, hd, eps, true).unwrap();
        let mut yr = be.empty(vec![rows, heads * hd]).unwrap();
        let yn3 = yn.view(vec![1, rows, heads * hd]);
        let yr3 = yr.view(vec![1, rows, heads * hd]);
        be.rope_head(&yn3, &ct, &st, &yr3, heads, rot).unwrap();
        close(
            "rmsnorm_rope_head",
            &be.to_cpu_f32(&yf).unwrap(),
            &be.to_cpu_f32(&yr).unwrap(),
            1e-5,
        );
    }

    // gdn_gates_row vs эталон
    {
        let (tt, hv) = (3usize, 8usize);
        let ba = rnd(&mut seed, tt * 2 * hv, 1.0);
        let dt = rnd(&mut seed, hv, 0.5);
        let a = rnd(&mut seed, hv, 0.5);
        let bat = be.from_cpu_f32(&ba, vec![tt, 2 * hv]).unwrap();
        let dtt = be.from_cpu_f32(&dt, vec![hv]).unwrap();
        let at = be.from_cpu_f32(&a, vec![hv]).unwrap();
        let (g, b) = be.gdn_gates_row(&bat, &dtt, &at).unwrap();
        let gv = be.to_cpu_f32(&g).unwrap();
        let bv = be.to_cpu_f32(&b).unwrap();
        for tok in 0..tt {
            for h in 0..hv {
                let x = ba[tok * 2 * hv + h] + dt[h];
                let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
                let want_g = sp * a[h];
                let want_b = 1.0 / (1.0 + (-ba[tok * 2 * hv + hv + h]).exp());
                assert!((gv[tok * hv + h] - want_g).abs() < 2e-5);
                assert!((bv[tok * hv + h] - want_b).abs() < 2e-5);
            }
        }
    }

}

#[test]
#[ignore = "ручной бенч на реальных формах MoE (нужен запас VRAM ~0.5 ГиБ)"]
fn bench_grouped_moe_variants() {
    let be = CudaBackend::new(0).unwrap();
    let (t, top, e_count) = (8usize, 8usize, 256usize);
    let total = t * top;
    // ~30 активных экспертов, как в реальном верификационном окне
    let mut ids_v = vec![0f32; total];
    for tok in 0..t {
        for j in 0..top {
            ids_v[tok * top + j] = ((tok * 7 + j * 3) % 30) as f32;
        }
    }
    let ids_t = be.from_cpu_f32(&ids_v, vec![t, top]).unwrap();
    let gs_t = be.from_cpu_f32(&vec![1.0f32; e_count], vec![e_count]).unwrap();
    let mut ae = be.empty(vec![e_count]).unwrap();
    let mut ao = be.empty(vec![e_count + 1]).unwrap();
    let mut ac = be.empty(vec![1]).unwrap();
    let mut slots = be.empty(vec![total]).unwrap();
    be.moe_group_active_slots(&ids_t, &ae, &ao, &ac, &slots, total, e_count).unwrap();

    let bench = |label: &str, f: &mut dyn FnMut(), iters: usize| {
        f();
        be.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            f();
        }
        be.synchronize().unwrap();
        eprintln!("{label}: {:.1} us", t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    };

    for (label, rows, k) in [("gate/up", 512usize, 2048usize), ("down", 2048usize, 512usize)] {
        let rb = k / 2 + k / 16;
        let mut bytes = vec![0u8; e_count * rows * rb];
        let mut s = 0x1234_5678u64;
        for b in bytes.iter_mut() {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (s >> 40) as u8;
            if *b == 0x7f || *b == 0xff {
                *b = 0x38;
            }
        }
        // валидные E4M3-скейлы 1.0 в хвостах строк
        for e in 0..e_count {
            for r in 0..rows {
                let base = (e * rows + r) * rb;
                for i in 0..k / 16 {
                    bytes[base + k / 2 + i] = 0x38;
                }
            }
        }
        let bank = be.from_cpu_packed(&bytes, 18, rb, vec![e_count * rows, k]).unwrap();
        let x = rnd(&mut s, t * k, 0.1);
        let xt = be.from_cpu_f32(&x, vec![t, k]).unwrap();
        let div = if label == "gate/up" { top } else { 1 };
        let (xt_ref, y_b, y_g) = if div == 1 {
            let act = rnd(&mut s, total * k, 0.1);
            let at = be.from_cpu_f32(&act, vec![total, k]).unwrap();
            let mut yb = be.zeros(vec![total, rows]).unwrap();
            let mut yg = be.zeros(vec![total, rows]).unwrap();
            let base = at.clone();
            bench(&format!("{label} batch_multi"), &mut || {
                be.moe_experts_mv_nvfp4_slots_multi_batch(&base, &bank, &ids_t, &gs_t, &yb, rows, total).unwrap();
            }, 20);
            bench(&format!("{label} tiled"), &mut || {
                be.moe_experts_mv_nvfp4_grouped_small(&base, &bank, &gs_t, &ae, &ao, &ac, &slots, &yg, rows, k, 1, total).unwrap();
            }, 20);
            (base, yb, yg)
        } else {
            let mut yb = be.zeros(vec![total, rows]).unwrap();
            let mut yg = be.zeros(vec![total, rows]).unwrap();
            let base = xt.clone();
            bench(&format!("{label} batch"), &mut || {
                be.moe_experts_mv_nvfp4_slots_batch(&base, &bank, &ids_t, &gs_t, &yb, rows, top, t).unwrap();
            }, 20);
            bench(&format!("{label} tiled"), &mut || {
                be.moe_experts_mv_nvfp4_grouped_small(&base, &bank, &gs_t, &ae, &ao, &ac, &slots, &yg, rows, k, top, total).unwrap();
            }, 20);
            (base, yb, yg)
        };
        let _ = xt_ref;
        let vb = be.to_cpu_f32(&y_b).unwrap();
        let vg = be.to_cpu_f32(&y_g).unwrap();
        let mut worst = 0f32;
        for (a, b) in vb.iter().zip(&vg) {
            worst = worst.max((a - b).abs());
        }
        eprintln!("{label}: max|tiled-batch| = {worst}");
    }
}

#[test]
#[ignore = "ручной бенч small-n GEMV (нужен запас VRAM ~20 МиБ)"]
fn bench_small_n_gemv() {
    let be = CudaBackend::new(0).unwrap();
    let mut seed = 0xabcdu64;
    for m in [1usize, 8] {
        for n in [512usize, 520] {
            let k = 8192usize;
            let a = rnd(&mut seed, m * k, 0.5);
            let wb = bf_rowmajor(&rnd(&mut seed, n * k, 0.5));
            let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
            let wt = be.from_cpu_bf16_rows(&wb, vec![n, k]).unwrap();
            let out = be.empty(vec![m, n]).unwrap();
            be.gemm_nt_scale_silu(&at, &wt, &out, 0.25).unwrap();
            be.synchronize().unwrap();
            let iters = 100;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                be.gemm_nt_scale_silu(&at, &wt, &out, 0.25).unwrap();
            }
            be.synchronize().unwrap();
            eprintln!(
                "m={m} n={n}: {:.1} us/call",
                t0.elapsed().as_secs_f64() * 1e6 / iters as f64
            );
        }
    }
}

#[test]
#[ignore = "ручной бенч HC-фьюжнов (нужен запас VRAM ~10 МиБ)"]
fn bench_hc_ops() {
    let be = CudaBackend::new(0).unwrap();
    let mut seed = 0x55aau64;
    let (h, hc, lr) = (2048usize, 4usize, 256usize);
    let width = hc * h;
    for m in [1usize, 8] {
        // up_mix vs gemm + sigmoid_mul + sum_rows
        let ds = rnd(&mut seed, m * lr, 0.5);
        let wb = bf_rowmajor(&rnd(&mut seed, width * lr, 0.5));
        let normed = rnd(&mut seed, m * width, 1.0);
        let dst = be.from_cpu_f32(&ds, vec![m, lr]).unwrap();
        let upt = be.from_cpu_bf16_rows(&wb, vec![width, lr]).unwrap();
        let nt = be.from_cpu_f32(&normed, vec![m, width]).unwrap();
        let mixed = be.empty(vec![m, h]).unwrap();
        let mix = be.empty(vec![m, width]).unwrap();
        let prod = be.empty(vec![m, width]).unwrap();
        let mut old = || {
            be.gemm_nt(&dst, &upt, &mix).unwrap();
            be.sigmoid_mul(&nt, &mix, &prod).unwrap();
            let p2 = prod.view_offset(vec![m * hc, h], 0);
            be.sum_rows_grouped_scaled(&p2, &mixed, hc, 1.0 / hc as f32).unwrap();
        };
        let mut fused = || {
            assert!(be.hc_up_mix(&dst, &upt, &nt, &mixed, m, width, h, hc).unwrap());
        };
        for (label, f) in [("up_mix old", &mut old as &mut dyn FnMut()), ("up_mix fused", &mut fused)] {
            f();
            be.synchronize().unwrap();
            let iters = 200;
            let t0 = std::time::Instant::now();
            for _ in 0..iters { f(); }
            be.synchronize().unwrap();
            eprintln!("m={m} {label}: {:.1} us", t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        // inject_add vs old
        let wb2 = bf_rowmajor(&rnd(&mut seed, hc * width, 0.5));
        let x = rnd(&mut seed, m * width, 1.0);
        let block = rnd(&mut seed, m * h, 1.0);
        let iwt = be.from_cpu_bf16_rows(&wb2, vec![hc, width]).unwrap();
        let xt = be.from_cpu_f32(&x, vec![m, width]).unwrap();
        let bt = be.from_cpu_f32(&block, vec![m, h]).unwrap();
        let out = be.empty(vec![m, width]).unwrap();
        let inj = be.empty(vec![m, hc]).unwrap();
        let inj4 = be.empty(vec![m, hc]).unwrap();
        let scat = be.empty(vec![m, width]).unwrap();
        let mut old2 = || {
            be.gemm_nt(&nt, &iwt, &inj).unwrap();
            be.sigmoid_scale2(&inj, &inj4, 1.0 / hc as f32).unwrap();
            be.hc_scatter(&bt, &inj4, &scat).unwrap();
            be.add(&xt, &scat, &out).unwrap();
        };
        let mut fused2 = || {
            assert!(be.hc_inject_add(&nt, &iwt, &xt, &bt, &out, m, h, hc).unwrap());
        };
        for (label, f) in [("inject old", &mut old2 as &mut dyn FnMut()), ("inject fused", &mut fused2)] {
            f();
            be.synchronize().unwrap();
            let iters = 200;
            let t0 = std::time::Instant::now();
            for _ in 0..iters { f(); }
            be.synchronize().unwrap();
            eprintln!("m={m} {label}: {:.1} us", t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
    }
}

#[test]
fn fused_qwen4_real_shapes_match_reference() {
    let Ok(be) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let mut seed = 0xfeed_faceu64;
    // GDN tail в реальных размерностях Qwen4 (hk=16, hv=32, kd=vd=128).
    for t in [1usize, 8, 30, 33, 64] {
        let (hk, hv, kd, vd, conv_k) = (16usize, 32usize, 128usize, 128usize, 4usize);
        let conv_dim = 2 * hk * kd + hv * vd;
        let nk = hk * kd;
        let proj = rnd(&mut seed, t * conv_dim, 0.3);
        let conv_w = rnd(&mut seed, conv_dim * conv_k, 0.3);
        let conv_st = rnd(&mut seed, conv_dim * (conv_k - 1), 0.3);
        let ssm = rnd(&mut seed, hv * vd * kd, 0.1);
        let g = rnd(&mut seed, t * hv, 0.2);
        let beta = rnd(&mut seed, t * hv, 0.5);
        let pt = be.from_cpu_f32(&proj, vec![t, conv_dim]).unwrap();
        let cwt = be.from_cpu_f32(&conv_w, vec![conv_dim, conv_k]).unwrap();
        let cst = be.from_cpu_f32(&conv_st, vec![conv_dim, conv_k - 1]).unwrap();
        let sst = be.from_cpu_f32(&ssm, vec![hv, vd, kd]).unwrap();
        let gt = be.from_cpu_f32(&g, vec![t, hv]).unwrap();
        let bt = be.from_cpu_f32(&beta, vec![t, hv]).unwrap();
        let (conv_ref, ns_ref) = be.gdn_conv(&pt, &cwt, &cst).unwrap();
        let mut conv_s = be.empty(vec![t, conv_dim]).unwrap();
        be.silu(&conv_ref, &mut conv_s).unwrap();
        let mut qf = be.empty(vec![t, nk]).unwrap();
        let mut kf = be.empty(vec![t, nk]).unwrap();
        let mut vf = be.empty(vec![t, hv * vd]).unwrap();
        be.slice_last(&conv_s, &mut qf, 0).unwrap();
        be.slice_last(&conv_s, &mut kf, nk).unwrap();
        be.slice_last(&conv_s, &mut vf, 2 * nk).unwrap();
        let qn = be.gdn_l2norm(&qf.view(vec![t, hk, kd]), kd, 1e-6).unwrap();
        let kn = be.gdn_l2norm(&kf.view(vec![t, hk, kd]), kd, 1e-6).unwrap();
        let (out_ref, ssm_ref) = be
            .gdn_delta_rule_rpt(&qn, &kn, &vf.view(vec![t, hv, vd]), &gt, &bt, &sst)
            .unwrap();
        let sst2 = be.from_cpu_f32(&ssm, vec![hv, vd, kd]).unwrap();
        let sst_out = be.empty(vec![hv, vd, kd]).unwrap();
        let (out_f, ns_f) = be
            .gdn_qwen4_tail(&pt, &cwt, &cst, &sst2, &sst_out, &gt, &bt, t, conv_dim, conv_k, kd, nk, hv, 1e-6)
            .unwrap()
            .expect("tail supported");
        close(&format!("real gdn tail t={t} out"), &be.to_cpu_f32(&out_f).unwrap(), &be.to_cpu_f32(&out_ref).unwrap(), 5e-4);
        close(&format!("real gdn tail t={t} conv"), &be.to_cpu_f32(&ns_f).unwrap(), &be.to_cpu_f32(&ns_ref).unwrap(), 1e-5);
        close(&format!("real gdn tail t={t} ssm"), &be.to_cpu_f32(&sst_out).unwrap(), &be.to_cpu_f32(&ssm_ref).unwrap(), 5e-4);
    }
    // rmsnorm_rope_head реальные размерности attention (tokens=30, heads=16, hd=256, rot=64).
    {
        let (rows, heads, hd, rot) = (30usize, 16usize, 256usize, 64usize);
        let half = rot / 2;
        let x = rnd(&mut seed, rows * heads * hd, 1.0);
        let w = rnd(&mut seed, heads * hd, 0.5);
        let cos = rnd(&mut seed, rows * half, 1.0);
        let sin = rnd(&mut seed, rows * half, 1.0);
        let xt = be.from_cpu_f32(&x, vec![rows, heads * hd]).unwrap();
        let wt = be.from_cpu_f32(&w, vec![heads * hd]).unwrap();
        let ct = be.from_cpu_f32(&cos, vec![rows, half]).unwrap();
        let st = be.from_cpu_f32(&sin, vec![rows, half]).unwrap();
        let mut yf = be.empty(vec![rows, heads * hd]).unwrap();
        assert!(be.rmsnorm_rope_head(&xt, &wt, &ct, &st, &yf, rows, heads, hd, rot, 1e-6, true).unwrap());
        let mut yn = be.empty(vec![rows, heads * hd]).unwrap();
        be.rmsnorm_grouped(&xt, &wt, &yn, hd, 1e-6, true).unwrap();
        let mut yr = be.empty(vec![rows, heads * hd]).unwrap();
        be.rope_head(&yn.view(vec![1, rows, heads * hd]), &ct, &st, &yr.view(vec![1, rows, heads * hd]), heads, rot).unwrap();
        close("real rmsnorm_rope_head", &be.to_cpu_f32(&yf).unwrap(), &be.to_cpu_f32(&yr).unwrap(), 3e-5);
    }
    // hc_inject_add реальные h=2048 hc=4 t=30.
    {
        let (t, h, hc) = (30usize, 2048usize, 4usize);
        let width = hc * h;
        let normed = rnd(&mut seed, t * width, 1.0);
        let wb = bf_rowmajor(&rnd(&mut seed, hc * width, 0.3));
        let x = rnd(&mut seed, t * width, 1.0);
        let block = rnd(&mut seed, t * h, 1.0);
        let nt = be.from_cpu_f32(&normed, vec![t, width]).unwrap();
        let iwt = be.from_cpu_bf16_rows(&wb, vec![hc, width]).unwrap();
        let xt = be.from_cpu_f32(&x, vec![t, width]).unwrap();
        let bt = be.from_cpu_f32(&block, vec![t, h]).unwrap();
        let mut out = be.empty(vec![t, width]).unwrap();
        assert!(be.hc_inject_add(&nt, &iwt, &xt, &bt, &out, t, h, hc).unwrap());
        // old chain: gemm_nt(normed, inject) + sigmoid_scale2 + hc_scatter + add
        let mut inj = be.empty(vec![t, hc]).unwrap();
        be.gemm_nt(&nt, &iwt, &mut inj).unwrap();
        let mut inj4 = be.empty(vec![t, hc]).unwrap();
        be.sigmoid_scale2(&inj, &mut inj4, 1.0 / hc as f32).unwrap();
        let mut scat = be.empty(vec![t, width]).unwrap();
        be.hc_scatter(&bt, &inj4, &mut scat).unwrap();
        let mut out_ref = be.empty(vec![t, width]).unwrap();
        be.add(&xt, &scat, &mut out_ref).unwrap();
        close("real hc_inject_add", &be.to_cpu_f32(&out).unwrap(), &be.to_cpu_f32(&out_ref).unwrap(), 3e-4);
    }
    // silu_mul_fused vs silu+mul, реальные t=30 ffn=512.
    {
        let (t, ffn) = (30usize, 512usize);
        let x = rnd(&mut seed, t * 2 * ffn, 1.0);
        let xt = be.from_cpu_f32(&x, vec![t, 2 * ffn]).unwrap();
        let mut out = be.empty(vec![t, ffn]).unwrap();
        be.silu_mul_fused(&xt, &mut out, ffn).unwrap();
        let mut g = be.empty(vec![t, ffn]).unwrap();
        let mut u = be.empty(vec![t, ffn]).unwrap();
        be.slice_last(&xt, &mut g, 0).unwrap();
        be.slice_last(&xt, &mut u, ffn).unwrap();
        let mut sg = be.empty(vec![t, ffn]).unwrap();
        be.silu(&g, &mut sg).unwrap();
        let mut ref_out = be.empty(vec![t, ffn]).unwrap();
        be.mul(&sg, &u, &mut ref_out).unwrap();
        close("real silu_mul_fused", &be.to_cpu_f32(&out).unwrap(), &be.to_cpu_f32(&ref_out).unwrap(), 1e-5);
    }
    // gdn_gates_row vs flat gdn_gates, hv=32, t=30.
    {
        let (t, hv) = (30usize, 32usize);
        let a = rnd(&mut seed, t * hv, 1.0);
        let b = rnd(&mut seed, t * hv, 1.0);
        let dt = rnd(&mut seed, hv, 0.5);
        let aneg = rnd(&mut seed, hv, 0.2);
        let mut ba_row = Vec::with_capacity(2 * t * hv);
        for tok in 0..t {
            ba_row.extend_from_slice(&a[tok * hv..(tok + 1) * hv]);
            ba_row.extend_from_slice(&b[tok * hv..(tok + 1) * hv]);
        }
        let mut ba_flat = Vec::with_capacity(2 * t * hv);
        ba_flat.extend_from_slice(&a);
        ba_flat.extend_from_slice(&b);
        let brt = be.from_cpu_f32(&ba_row, vec![t, 2 * hv]).unwrap();
        let bft = be.from_cpu_f32(&ba_flat, vec![t, 2 * hv]).unwrap();
        let dtt = be.from_cpu_f32(&dt, vec![hv]).unwrap();
        let angt = be.from_cpu_f32(&aneg, vec![hv]).unwrap();
        let (gr, br) = be.gdn_gates_row(&brt, &dtt, &angt).unwrap();
        let (gf, bf) = be.gdn_gates(&bft, &dtt, &angt).unwrap();
        close("real gdn_gates_row g", &be.to_cpu_f32(&gr).unwrap(), &be.to_cpu_f32(&gf).unwrap(), 2e-5);
        close("real gdn_gates_row b", &be.to_cpu_f32(&br).unwrap(), &be.to_cpu_f32(&bf).unwrap(), 2e-5);
    }
    // gdn_norm_gated_sigmoid rows=960 hd=128.
    {
        let (rows, hd) = (960usize, 128usize);
        let x = rnd(&mut seed, rows * hd, 1.0);
        let z = rnd(&mut seed, rows * hd, 1.0);
        let w = rnd(&mut seed, hd, 0.5);
        let xt = be.from_cpu_f32(&x, vec![rows, hd]).unwrap();
        let zt = be.from_cpu_f32(&z, vec![rows, hd]).unwrap();
        let wt = be.from_cpu_f32(&w, vec![hd]).unwrap();
        let mut out = be.empty(vec![rows, hd]).unwrap();
        assert!(be.gdn_norm_gated_sigmoid(&xt, &zt, &wt, &out, 1e-6).unwrap());
        let mut nrm = be.empty(vec![rows, hd]).unwrap();
        be.rmsnorm_grouped(&xt, &wt, &nrm, hd, 1e-6, false).unwrap();
        let mut ref_out = be.empty(vec![rows, hd]).unwrap();
        be.sigmoid_mul(&nrm, &zt, &mut ref_out).unwrap();
        close("real gdn_norm_gated_sigmoid", &be.to_cpu_f32(&out).unwrap(), &be.to_cpu_f32(&ref_out).unwrap(), 1e-5);
    }
    // moe_shared_scale / moe_slots_combine_add / embed_hc реальные t=30.
    {
        let (t, h) = (30usize, 2048usize);
        let x = rnd(&mut seed, t * h, 1.0);
        let sd = rnd(&mut seed, t * h, 1.0);
        let wb = bf_rowmajor(&rnd(&mut seed, h, 0.3));
        let xt = be.from_cpu_f32(&x, vec![t, h]).unwrap();
        let sdt = be.from_cpu_f32(&sd, vec![t, h]).unwrap();
        let gt = be.from_cpu_bf16_rows(&wb, vec![1, h]).unwrap();
        let mut out = be.empty(vec![t, h]).unwrap();
        assert!(be.moe_shared_scale(&sdt, &xt, &gt, &out, t, h).unwrap());
        let mut gtw = be.empty(vec![t, 1]).unwrap();
        be.gemm_nt(&xt, &gt, &mut gtw).unwrap();
        let mut gsig = be.empty(vec![t, 1]).unwrap();
        be.sigmoid(&gtw, &mut gsig).unwrap();
        let mut ref_out = be.empty(vec![t, h]).unwrap();
        be.mul_rows(&sdt, &gsig.view(vec![t]), &mut ref_out).unwrap();
        close("real moe_shared_scale", &be.to_cpu_f32(&out).unwrap(), &be.to_cpu_f32(&ref_out).unwrap(), 1e-4);

        let top = 8usize;
        let y = rnd(&mut seed, t * top * h, 1.0);
        let wts = rnd(&mut seed, t * top, 1.0);
        let shared = rnd(&mut seed, t * h, 1.0);
        let yt = be.from_cpu_f32(&y, vec![t * top, h]).unwrap();
        let wt = be.from_cpu_f32(&wts, vec![t, top]).unwrap();
        let st = be.from_cpu_f32(&shared, vec![t, h]).unwrap();
        let mut out = be.empty(vec![t, h]).unwrap();
        assert!(be.moe_slots_combine_add(&yt, &wt, &st, &out, t, top, h).unwrap());
        let mut routed = be.empty(vec![t, h]).unwrap();
        be.moe_slots_combine(&yt, &wt, &mut routed, t, top, h).unwrap();
        let mut ref_out = be.empty(vec![t, h]).unwrap();
        be.add(&st, &routed, &mut ref_out).unwrap();
        close("real moe_slots_combine_add", &be.to_cpu_f32(&out).unwrap(), &be.to_cpu_f32(&ref_out).unwrap(), 1e-5);

        let d = 2048usize;
        let hc = 4usize;
        let rows = 30usize;
        let table = rnd(&mut seed, 17 * d, 1.0);
        let ids: Vec<u32> = (0..rows).map(|i| ((i * 7) % 17) as u32).collect();
        let tt = be.from_cpu_f32(&table, vec![17, d]).unwrap();
        let mut out = be.empty(vec![rows, hc * d]).unwrap();
        assert!(be.embed_hc(&ids, &tt, &out, hc).unwrap());
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; rows * hc * d];
        for r in 0..rows {
            for c in 0..hc {
                for j in 0..d {
                    want[r * hc * d + c * d + j] = table[ids[r] as usize * d + j];
                }
            }
        }
        close("real embed_hc", &got, &want, 1e-6);
    }
}

#[test]
fn q8rows_gemv_and_prefill_match_reference() {
    let Ok(be) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let mut seed = 0x1357_9bdfu64;
    // (n, k): multi GEMV, small-n, k=512 (shared_down), prefill m=28, lm_head-подобная.
    for (n, k, m) in [
        (64usize, 2048usize, 1usize),
        (64, 2048, 8),
        (256, 2048, 1),
        (256, 2048, 5),
        (512, 512, 4),
        (1024, 1024, 3),
        (64, 2048, 28),
        (1024, 2048, 28),
    ] {
        let wf = rnd(&mut seed, n * k, 0.5);
        let nblk = k / 32;
        let mut q = vec![0i8; n * k];
        let mut sc = vec![0f32; n * nblk];
        for r in 0..n {
            for kb in 0..nblk {
                let base = r * k + kb * 32;
                let mx = wf[base..base + 32]
                    .iter()
                    .fold(0f32, |a, &v| a.max(v.abs()));
                let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                sc[r * nblk + kb] = s;
                for j in 0..32 {
                    q[base + j] = (wf[base + j] / s).round().clamp(-127.0, 127.0) as i8;
                }
            }
        }
        let wt = be.from_cpu_i8_rows(&q, &sc, vec![n, k]).unwrap();
        let a = rnd(&mut seed, m * k, 0.5);
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let mut out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &mut out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        let deq: Vec<f32> = (0..n * k)
            .map(|i| {
                let r = i / k;
                let kb = (i % k) / 32;
                q[i] as f32 * sc[r * nblk + kb]
            })
            .collect();
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for r in 0..n {
                let mut acc = 0f32;
                for j in 0..k {
                    acc += a[i * k + j] * deq[r * k + j];
                }
                want[i * n + r] = acc;
            }
        }
        // Prefill (m>8) идёт через bf16-активацию cuBLAS — допускаем
        // относительную погрешность bf16, decode/verify (m<=8) точный f32.
        let tol = if m <= 8 { 2e-3 } else { 0.01 * want.iter().fold(0f32, |a, &x| a.max(x.abs())) };
        close(&format!("q8rows gemm_nt n={n} k={k} m={m}"), &got, &want, tol.max(2e-3));

        // fused epilogue scale_silu (HC down)
        let scale = 0.25f32;
        let mut out2 = be.zeros(vec![m, n]).unwrap();
        if m <= 8 {
            assert!(be.gemm_nt_scale_silu(&at, &wt, &out2, scale).unwrap());
            let got2 = be.to_cpu_f32(&out2).unwrap();
            let want2: Vec<f32> = want
                .iter()
                .map(|&v| {
                    let x = v * scale;
                    x / (1.0 + (-x).exp())
                })
                .collect();
            close(
                &format!("q8rows scale_silu n={n} k={k} m={m}"),
                &got2,
                &want2,
                2e-3,
            );
        }
        // multi-token vs sequential single-token (нужно для lossless spec)
        if m > 1 && m <= 8 {
            let mut seq = vec![0f32; m * n];
            for t in 0..m {
                let assert_t = be.from_cpu_f32(&a[t * k..(t + 1) * k], vec![1, k]).unwrap();
                let mut o1 = be.zeros(vec![1, n]).unwrap();
                be.gemm_nt(&assert_t, &wt, &mut o1).unwrap();
                seq[t * n..(t + 1) * n].copy_from_slice(&be.to_cpu_f32(&o1).unwrap());
            }
            let mut md = 0f32;
            for (x, y) in got.iter().zip(&seq) {
                md = md.max((x - y).abs());
            }
            assert!(md < 5e-3, "q8rows m={m} multi vs seq max diff {md}");
        }
    }
}

#[test]
#[ignore = "ручной бенч q8rows GEMV (нужен ~100 МБ VRAM)"]
fn bench_q8rows_shapes() {
    let be = CudaBackend::new(0).unwrap();
    let mut seed = 0x2456_789au64;
    for (n, k, m) in [
        (8192usize, 2048usize, 1usize),
        (8192, 2048, 5),
        (8192, 256, 5),
        (4096, 2048, 1),
        (4096, 2048, 5),
        (2048, 4096, 5),
        (2048, 512, 5),
        (1024, 2048, 5),
        (640, 2048, 5),
        (512, 2048, 5),
        (256, 2048, 5),
        (256, 8192, 5),
        (64, 2048, 5),
        (248320, 2048, 1),
        (248320, 2048, 5),
    ] {
        let nblk = k / 32;
        // Уникальные строки (иначе L2 кэширует повторяющиеся 64 строки и
        // бенч меряет не DRAM): псевдослучайные байты + вариативные скейлы.
        let mut q = vec![0i8; n * k];
        for (i, x) in q.iter_mut().enumerate() {
            let h = (i as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            *x = (((h >> 33) as u32 & 0xff) as u8 as i8);
        }
        let mut sc = vec![0.0f32; n * nblk];
        for (i, x) in sc.iter_mut().enumerate() {
            *x = 0.001 + ((i as u32 * 2654435761u32) >> 24) as f32 * 0.0001;
        }
        let wt = be.from_cpu_i8_rows(&q, &sc, vec![n, k]).unwrap();
        let a = rnd(&mut seed, m * k, 0.5);
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let mut out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &mut out).unwrap();
        be.synchronize().unwrap();
        let iters = if n > 100000 { 5 } else { 30 };
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            be.gemm_nt(&at, &wt, &mut out).unwrap();
        }
        be.synchronize().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes = (n * k) as f64 * 1.125 + (m * k * 4) as f64;
        eprintln!(
            "q8rows n={n} k={k} m={m}: {us:.1} us, {:.1} GB/s (weight+act bytes)",
            bytes / (us * 1e-6) / 1e9
        );
    }
}

fn nvfp4_test_row_bytes(k: usize) -> usize {
    (k / 2 + k / 16 + 4).div_ceil(16) * 16
}

fn nvfp4_test_encode(w: &[f32], rows: usize, k: usize) -> (Vec<u8>, Vec<f32>) {
    let rb = nvfp4_test_row_bytes(k);
    let half = k / 2;
    let nsc = k / 16;
    let levels = [0.0f32, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let decode_e4 = |b: u8| -> f32 {
        let exp = (b >> 3) & 0xf;
        let man = (b & 7) as f32;
        if exp == 0 { man * 0.001953125 } else { (1.0 + man * 0.125) * 2f32.powi(exp as i32 - 7) }
    };
    let encode_e4 = |x: f32| -> u8 {
        // простой перебор ближайшего E4M3
        let mut best = 0u8;
        let mut bd = f32::MAX;
        for b in 0u8..=0x7E {
            let d = (decode_e4(b) - x).abs();
            if d < bd {
                bd = d;
                best = b;
            }
        }
        best
    };
    let mut bytes = vec![0u8; rows * rb];
    let mut deq = vec![0f32; rows * k];
    for r in 0..rows {
        let row = &w[r * k..(r + 1) * k];
        let row_max = row.iter().fold(0f32, |a, &x| a.max(x.abs()));
        let gs = if row_max > 0.0 { row_max / (6.0 * 448.0) } else { 1.0 };
        let dst = &mut bytes[r * rb..(r + 1) * rb];
        for blk in 0..nsc {
            let src = &row[blk * 16..(blk + 1) * 16];
            let bmax = src.iter().fold(0f32, |a, &x| a.max(x.abs()));
            let e4 = encode_e4(if gs > 0.0 { bmax / (6.0 * gs) } else { 0.0 });
            dst[half + blk] = e4;
            let scale = decode_e4(e4) * gs;
            for j in 0..16 {
                let q = if scale > 0.0 { src[j] / scale } else { 0.0 };
                let mut bi = 0usize;
                let mut bd = f32::MAX;
                for (i, &lv) in levels.iter().enumerate() {
                    let d = (lv - q.abs()).abs();
                    if d < bd {
                        bd = d;
                        bi = i;
                    }
                }
                let code = (if q < 0.0 { 8 } else { 0 }) | bi as u8;
                let byte_i = (blk * 16 + j) >> 1;
                if j % 2 == 0 {
                    dst[byte_i] = (dst[byte_i] & 0xF0) | code;
                } else {
                    dst[byte_i] = (dst[byte_i] & 0x0F) | (code << 4);
                }
                deq[r * k + blk * 16 + j] = levels[bi] * if q < 0.0 { -1.0 } else { 1.0 } * scale;
            }
        }
        dst[half + nsc..half + nsc + 4].copy_from_slice(&gs.to_le_bytes());
    }
    (bytes, deq)
}

#[test]
fn nvfp4_dense_rows_match_reference() {
    let Ok(be) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let mut seed = 0xabcd_1234u64;
    for (n, k, m) in [
        (64usize, 512usize, 1usize),
        (64, 512, 5),
        (256, 2048, 5),
        (512, 2048, 3),
        (1024, 2048, 4),
        (64, 2048, 28),
    ] {
        let rb = nvfp4_test_row_bytes(k);
        let w = rnd(&mut seed, n * k, 0.4);
        let (bytes, deq) = nvfp4_test_encode(&w, n, k);
        let wt = be.from_cpu_packed(&bytes, 18, rb, vec![n, k]).unwrap();
        let a = rnd(&mut seed, m * k, 0.4);
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let mut out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &mut out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; m * n];
        for i in 0..m {
            for r in 0..n {
                let mut acc = 0f32;
                for j in 0..k {
                    acc += a[i * k + j] * deq[r * k + j];
                }
                want[i * n + r] = acc;
            }
        }
        let tol = if m <= 8 {
            5e-3
        } else {
            0.01 * want.iter().fold(0f32, |a, &x| a.max(x.abs())) + 5e-3
        };
        close(&format!("nvfp4 gemm_nt n={n} k={k} m={m}"), &got, &want, tol);

        if m <= 8 {
            let scale = 0.25f32;
            let mut out2 = be.zeros(vec![m, n]).unwrap();
            assert!(be.gemm_nt_scale_silu(&at, &wt, &out2, scale).unwrap());
            let got2 = be.to_cpu_f32(&out2).unwrap();
            let want2: Vec<f32> = want
                .iter()
                .map(|&v| {
                    let x = v * scale;
                    x / (1.0 + (-x).exp())
                })
                .collect();
            close(
                &format!("nvfp4 scale_silu n={n} k={k} m={m}"),
                &got2,
                &want2,
                tol,
            );
            // multi vs sequential (lossless spec)
            if m > 1 {
                let mut seq = vec![0f32; m * n];
                for t in 0..m {
                    let at1 = be.from_cpu_f32(&a[t * k..(t + 1) * k], vec![1, k]).unwrap();
                    let mut o1 = be.zeros(vec![1, n]).unwrap();
                    be.gemm_nt(&at1, &wt, &mut o1).unwrap();
                    seq[t * n..(t + 1) * n].copy_from_slice(&be.to_cpu_f32(&o1).unwrap());
                }
                let mut md = 0f32;
                for (x, y) in got.iter().zip(&seq) {
                    md = md.max((x - y).abs());
                }
                assert!(md < 1e-3, "nvfp4 m={m} multi vs seq max diff {md}");
            }
        }
    }
}

#[test]
#[ignore = "ручной бенч NVFP4 rows GEMV (нужен ~300 МБ VRAM)"]
fn bench_nvfp4_rows_shapes() {
    let be = CudaBackend::new(0).unwrap();
    for (n, k, m) in [
        (8192usize, 2048usize, 1usize),
        (8192, 2048, 5),
        (4096, 2048, 1),
        (4096, 2048, 5),
        (2048, 4096, 5),
        (256, 8192, 5),
        (512, 2048, 5),
        (248320, 2048, 1),
        (248320, 2048, 5),
    ] {
        let rb = nvfp4_test_row_bytes(k);
        let half = k / 2;
        let nsc = k / 16;
        let mut bytes = vec![0u8; n * rb];
        let mut st = 0x1234_5678u64;
        for r in 0..n {
            let base = r * rb;
            for byte in bytes[base..base + half].iter_mut() {
                st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
                *byte = (st >> 40) as u8;
            }
            for i in 0..nsc {
                bytes[base + half + i] = 0x38; // e4m3 1.0
            }
            bytes[base + half + nsc..base + half + nsc + 4]
                .copy_from_slice(&0.01f32.to_le_bytes());
        }
        let wt = be.from_cpu_packed(&bytes, 18, rb, vec![n, k]).unwrap();
        let a = vec![0.01f32; m * k];
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let mut out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &mut out).unwrap();
        be.synchronize().unwrap();
        let iters = if n > 100000 { 5 } else { 30 };
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            be.gemm_nt(&at, &wt, &mut out).unwrap();
        }
        be.synchronize().unwrap();
        let us = t0.elapsed().as_secs_f64() * 1e6 / iters as f64;
        let bytes_n = (n * rb) as f64 + (m * k * 4) as f64;
        eprintln!(
            "nvfp4 n={n} k={k} m={m}: {us:.1} us, {:.1} GB/s (rowbytes+act)",
            bytes_n / (us * 1e-6) / 1e9
        );
    }
}

#[test]
fn i8row_gemm_matches_reference() {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let _ = DefaultHasher::new().finish();
    let Ok(be) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let mut seed = 0x9753_1edcu64;
    for (n, k, m) in [
        (64usize, 512usize, 1usize),
        (64, 512, 5),
        (512, 2048, 5),
        (1024, 2048, 3),
        (256, 8192, 4),
        (64, 2048, 28),
        (2048, 4096, 28),
    ] {
        let w = rnd(&mut seed, n * k, 0.4);
        let mut q = vec![0i8; n * k];
        let mut ws = vec![0f32; n];
        for r in 0..n {
            let row = &w[r * k..(r + 1) * k];
            let mx = row.iter().fold(0f32, |a, &v| a.max(v.abs()));
            let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
            ws[r] = s;
            for j in 0..k {
                q[r * k + j] = (row[j] / s).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let wt = be.from_cpu_i8_row(&q, &ws, vec![n, k]).unwrap();
        let a = rnd(&mut seed, m * k, 0.4);
        // эталонная per-row активационная квантизация
        let mut aq = vec![0i8; m * k];
        let mut xs = vec![0f32; m];
        for t in 0..m {
            let row = &a[t * k..(t + 1) * k];
            let mx = row.iter().fold(0f32, |acc, &v| acc.max(v.abs()));
            let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
            xs[t] = s;
            for j in 0..k {
                aq[t * k + j] = (row[j] / s).round().clamp(-127.0, 127.0) as i8;
            }
        }
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let mut out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &mut out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        let mut want = vec![0f32; m * n];
        for t in 0..m {
            for r in 0..n {
                let mut acc = 0f32;
                for j in 0..k {
                    acc += (aq[t * k + j] as f32) * (q[r * k + j] as f32);
                }
                want[t * n + r] = acc * xs[t] * ws[r];
            }
        }
        let wmax = want.iter().fold(0f32, |a, &x| a.max(x.abs()));
        // m>8 идёт через bf16-декаст (cuBLAS bf16 как prefill-фолбэк).
        let tol = if m <= 8 {
            2e-3f32.max(2e-4 * wmax)
        } else {
            5e-3f32.max(1e-3 * wmax)
        };
        close(&format!("i8row gemm n={n} k={k} m={m}"), &got, &want, tol);
        if m <= 8 {
            let scale = 0.25f32;
            let mut out2 = be.zeros(vec![m, n]).unwrap();
            assert!(be.gemm_nt_scale_silu(&at, &wt, &out2, scale).unwrap());
            let got2 = be.to_cpu_f32(&out2).unwrap();
            let want2: Vec<f32> = want
                .iter()
                .map(|&v| {
                    let x = v * scale;
                    x / (1.0 + (-x).exp())
                })
                .collect();
            close(
                &format!("i8row scale_silu n={n} k={k} m={m}"),
                &got2,
                &want2,
                tol,
            );
            if m > 1 {
                let mut seq = vec![0f32; m * n];
                for t in 0..m {
                    let at1 = be.from_cpu_f32(&a[t * k..(t + 1) * k], vec![1, k]).unwrap();
                    let mut o1 = be.zeros(vec![1, n]).unwrap();
                    be.gemm_nt(&at1, &wt, &mut o1).unwrap();
                    seq[t * n..(t + 1) * n].copy_from_slice(&be.to_cpu_f32(&o1).unwrap());
                }
                let mut md = 0f32;
                for (x, y) in got.iter().zip(&seq) {
                    md = md.max((x - y).abs());
                }
                assert!(md < 1e-5, "i8row m={m} multi vs seq max diff {md}");
            }
        }
    }
}

#[test]
fn topk_rows_matches_cpu_reference() {
    let Ok(be) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let mut seed = 0x1111_2222u64;
    for (rows, vocab, k) in [(2usize, 37usize, 5usize), (3, 20_000, 16), (2, 50_000, 16)] {
        let x = rnd(&mut seed, rows * vocab, 3.0);
        let xt = be.from_cpu_f32(&x, vec![rows, vocab]).unwrap();
        let ids = be.zeros(vec![rows, k]).unwrap();
        let vals = be.zeros(vec![rows, k]).unwrap();
        be.topk_rows(&xt, k, &ids, &vals).unwrap();
        let iv = be.to_cpu_f32(&ids).unwrap();
        let vv = be.to_cpu_f32(&vals).unwrap();
        for r in 0..rows {
            let row = &x[r * vocab..(r + 1) * vocab];
            let mut idx: Vec<usize> = (0..vocab).collect();
            idx.sort_by(|&a, &b| {
                row[b]
                    .partial_cmp(&row[a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(&b))
            });
            let got: Vec<usize> = (0..k).map(|i| iv[r * k + i].round() as usize).collect();
            let mut want = idx[..k].to_vec();
            // В ядре кандидаты группируются по порогу (порядок внутри top-k
            // не определён) — сравниваем множества и значения.
            let mut got_s = got.clone();
            got_s.sort_unstable();
            want.sort_unstable();
            assert_eq!(got_s, want, "rows={rows} vocab={vocab} k={k} row={r}");
            for i in 0..k {
                let id = got[i];
                assert!((vv[r * k + i] - row[id]).abs() < 1e-5);
            }
        }
    }
}

#[test]
fn nvfp4_prefill_large_shape_smoke() {
    let Ok(be) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    for (n, k, m) in [(8192usize, 2048usize, 44usize), (2048, 4096, 44), (4096, 2048, 44)] {
        let rb = nvfp4_test_row_bytes(k);
        let half = k / 2;
        let nsc = k / 16;
        let mut bytes = vec![0u8; n * rb];
        let mut st = 0xabcdef123456789u64;
        for byte in bytes[..n * half].iter_mut() {
            st = st.wrapping_mul(6364136223846793005).wrapping_add(1);
            *byte = (st >> 40) as u8;
        }
        for r in 0..n {
            let base = r * rb;
            for i in 0..nsc {
                bytes[base + half + i] = 0x38;
            }
            bytes[base + half + nsc..base + half + nsc + 4]
                .copy_from_slice(&0.01f32.to_le_bytes());
        }
        let wt = be.from_cpu_packed(&bytes, 18, rb, vec![n, k]).unwrap();
        let a = vec![0.01f32; m * k];
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let mut out = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &wt, &mut out).unwrap();
        let got = be.to_cpu_f32(&out).unwrap();
        assert!(got.iter().all(|v| v.is_finite()), "n={n} k={k} m={m}");
    }
}
