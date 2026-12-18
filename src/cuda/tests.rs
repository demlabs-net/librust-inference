//! Юнит-тесты CUDA-бэкенда (мигрированы из бывшего `cuda.rs`).

    use super::*;

    /// The tiled GEMMs write ceil(nsup/nkz) of the 16 z-slices; reducing
    /// Полный путь `attn_prefill_blas` на минимальной конфигурации (одна
    /// голова, без GQA и маски) против наивного эталона — с печатью первых
    /// значений выхода, чтобы видеть характер ошибки (нули/перестановка).
    #[test]
    fn attn_prefill_blas_minimal() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let (tq, tkv, hd) = (32usize, 9usize, 8usize);
        let q: Vec<f32> = (0..tq * hd).map(|i| ((i as f32) * 0.29).sin()).collect();
        let k: Vec<f32> = (0..tkv * hd).map(|i| ((i as f32) * 0.41).cos()).collect();
        let v: Vec<f32> = (0..tkv * hd).map(|i| ((i as f32) * 0.17).sin()).collect();
        let qt = be.from_cpu_f32(&q, vec![1, tq, hd]).unwrap();
        let tk = be.from_cpu_f32(&k, vec![1, tkv, hd]).unwrap();
        let tv = be.from_cpu_f32(&v, vec![1, tkv, hd]).unwrap();
        let zeros = vec![half::f16::from_f32(0.0); tkv * hd];
        let ck = be.from_cpu_f16(&zeros, vec![1, tkv, hd]).unwrap();
        let cv = be.from_cpu_f16(&zeros, vec![1, tkv, hd]).unwrap();
        be.kv_update(&ck, &tk, 0).unwrap();
        be.kv_update(&cv, &tv, 0).unwrap();
        let out = be.zeros(vec![1, tq, hd]).unwrap();
        let (crate::backend::TensorInner::CudaF16(k16), crate::backend::TensorInner::CudaF16(v16)) =
            (&ck.inner, &cv.inner)
        else {
            panic!("cache не f16");
        };
        let took = be
            .attn_prefill_blas(&qt, k16, v16, None, &out, tq, tkv, 1, 1, hd, None)
            .unwrap();
        assert!(took, "BLAS-путь не взялся");
        let got = be.to_cpu_f32(&out).unwrap();
        let h = |x: f32| half::f16::from_f32(x).to_f32();
        let scale = 1.0f32 / (hd as f32).sqrt();
        let mut worst = 0.0f32;
        for qi in 0..tq {
            for d in 0..hd {
                // наивный эталон: softmax по ключам от score·scale
                let mut mx = f32::NEG_INFINITY;
                let mut sc = vec![0.0f32; tkv];
                for key in 0..tkv {
                    let mut a = 0.0f32;
                    for j in 0..hd {
                        a += h(q[qi * hd + j]) * h(k[key * hd + j]);
                    }
                    sc[key] = a * scale;
                    mx = mx.max(sc[key]);
                }
                let mut den = 0.0f32;
                for s in &sc {
                    den += (s - mx).exp();
                }
                let mut want = 0.0f32;
                for key in 0..tkv {
                    want += ((sc[key] - mx).exp() / den) * h(v[key * hd + d]);
                }
                let diff = (got[qi * hd + d] - want).abs();
                if diff > worst {
                    worst = diff;
                    if worst > 1e-2 {
                        eprintln!(
                            "q={qi} d={d}: got {:.4} want {:.4} (first scores {:?})",
                            got[qi * hd + d],
                            want,
                            &sc[..3]
                        );
                    }
                }
            }
        }
        assert!(worst < 1e-2, "attn_prefill_blas расходится: {worst}");
    }

    /// Bulk delta-rule (слоты в grid.z, стейты массивом указателей) обязан
    /// совпасть с поштучным вызовом на каждом слоте — иначе пакетный шаг
    /// поедет по другому состоянию, чем одиночный декод.
    /// Цена по-слотовых опа модели (B=2): где именно 50 мкс на вызов.
    #[test]
    #[ignore]
    fn attn_row_ops_probe() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        // Геометрия 27B (Qwen3.8-27B-Q4_K_M): nh=24, nkv=4, hd=256, n_rot=64.
        let (nh, nkv, hd, tkv) = (24usize, 4usize, 256usize, 120usize);
        let q = be.zeros(vec![1, 1, nh * hd]).unwrap();
        let wq = be.zeros(vec![hd]).unwrap();
        let zeros = vec![half::f16::from_f32(0.0); tkv * nkv * hd];
        let kf = be.from_cpu_f16(&zeros, vec![1, tkv, nkv * hd]).unwrap();
        let vf = be.from_cpu_f16(&zeros, vec![1, tkv, nkv * hd]).unwrap();
        let y = be.zeros(vec![1, 1, nh * hd]).unwrap();
        let _kn = be.zeros(vec![1, 1, nh * hd]).unwrap();
        let x = be.zeros(vec![2, 2 * nh * hd]).unwrap();
        let time = |label: &str, reps: usize, f: &mut dyn FnMut()| {
            for _ in 0..3 {
                f();
            }
            be.synchronize().unwrap();
            let t0 = std::time::Instant::now();
            for _ in 0..reps {
                f();
            }
            be.synchronize().unwrap();
            eprintln!(
                "{label}: {:.1} мкс/вызов",
                t0.elapsed().as_secs_f64() * 1e6 / reps as f64
            );
        };
        time("row_view(1024)", 200, &mut || {
            let _ = be.row_view(&x, 2, 2 * nh * hd, 1).unwrap();
        });
        time("rmsnorm_head", 200, &mut || {
            be.rmsnorm_head(&q, &wq, &y, nh, 1e-6).unwrap();
        });
        time("rope_imrope(n_rot=64)", 200, &mut || {
            let _ = be
                .rope_imrope_text(&q, 120, hd, 1e7, [11, 11, 10, 0], 64)
                .unwrap();
        });
        time("attn_ar(tkv=120,f16)", 200, &mut || {
            be.attn_ar(&q, &kf, &vf, None, &y, nh, nkv, hd).unwrap();
        });
        let kvrow = be.zeros(vec![1, 1, nkv * hd]).unwrap();
        time("kv_update(1 row)", 200, &mut || {
            be.kv_update(&kf, &kvrow, 118).unwrap();
        });
        // Цепочка как в attn_forward_batch: 13 опа подряд, зависимости есть,
        // синхронизации нет — цена «слоя» на строку.
        let qg = be.zeros(vec![1, 2 * nh * hd]).unwrap();
        let krow = be.zeros(vec![1, 1, nkv * hd]).unwrap();
        let vrow = be.zeros(vec![1, 1, nkv * hd]).unwrap();
        let wq = be.zeros(vec![hd]).unwrap();
        let wk = be.zeros(vec![hd]).unwrap();
        let gated = be.zeros(vec![1, 2, nh * hd]).unwrap();
        let mut chain = || {
            for row in 0..2usize {
                let qg_j =
                    be.row_view(&qg, 1, 2 * nh * hd, 0)
                        .unwrap()
                        .view(vec![1, 1, 2 * nh * hd]);
                let q = crate::nn::slice_last(&be, &qg_j, nh * hd, 0).unwrap();
                let gate = crate::nn::slice_last(&be, &qg_j, nh * hd, nh * hd).unwrap();
                let qn = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.rmsnorm_head(&q, &wq, &qn, nh, 1e-6).unwrap();
                let qr = be
                    .rope_imrope_text(&qn, 120, hd, 1e7, [11, 11, 10, 0], 64)
                    .unwrap();
                let kn2 = be.zeros(vec![1, 1, nkv * hd]).unwrap();
                be.rmsnorm_head(&krow, &wk, &kn2, nkv, 1e-6).unwrap();
                let kr2 = be
                    .rope_imrope_text(&kn2, 120, hd, 1e7, [11, 11, 10, 0], 64)
                    .unwrap();
                be.kv_update(&kf, &kr2, 118).unwrap();
                be.kv_update(&vf, &vrow, 118).unwrap();
                let out = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.attn_ar(&qr, &kf, &vf, None, &out, nh, nkv, hd).unwrap();
                let sg = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.sigmoid(&gate, &sg).unwrap();
                let row_out = be.zeros(vec![1, 1, nh * hd]).unwrap();
                be.mul(&out, &sg, &row_out).unwrap();
                let g3 = gated.view(vec![1, 2, nh * hd]);
                be.row_write(&g3, &row_out, row).unwrap();
            }
        };
        time("цепочка attn (2 строки)", 60, &mut chain);
        // Та же цепочка, но за спиной стоит длинная очередь (как в шаге
        // модели, где перед по-слотовой секцией уже поставлены все проекции).
        be.synchronize().unwrap();
        let t1 = std::time::Instant::now();
        for _ in 0..60 {
            for _ in 0..100 {
                drop(be.zeros(vec![4096]).unwrap());
            }
            chain();
        }
        let with_q = t1.elapsed().as_secs_f64() * 1e6 / 60.0;
        let t2 = std::time::Instant::now();
        for _ in 0..60 {
            for _ in 0..100 {
                drop(be.zeros(vec![4096]).unwrap());
            }
        }
        let base = t2.elapsed().as_secs_f64() * 1e6 / 60.0;
        eprintln!(
            "цепочка при глубокой очереди: {:.1} мкс/итерация (фон {:.1})",
            with_q - base,
            base
        );
    }

    /// Цена одного запуска с хоста (без синхронизации) — от неё зависит,
    /// сколько мелких ядер в шаге вообще имеет смысл запускать.
    #[test]
    #[ignore]
    fn launch_cost_probe() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let x = be.zeros(vec![4096]).unwrap();
        let y = be.zeros(vec![4096]).unwrap();
        let f = be.function("elementwise_f32").unwrap();
        let cfg = LaunchConfig::for_num_elems(4096);
        let (n32, op) = (4096i32, 0i32);
        let reps = 10_000;
        // прогрев: кэш функций, пул, контекст
        for _ in 0..100 {
            let mut la = be.stream.launch_builder(&f);
            la.arg(x.as_cuda());
            la.arg(x.as_cuda());
            la.arg(y.as_cuda_mut());
            la.arg(&n32);
            la.arg(&op);
            la.arg(&0.0f32);
            unsafe { la.launch(cfg) }.unwrap();
        }
        be.synchronize().unwrap();
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            let mut la = be.stream.launch_builder(&f);
            la.arg(x.as_cuda());
            la.arg(x.as_cuda());
            la.arg(y.as_cuda_mut());
            la.arg(&n32);
            la.arg(&op);
            la.arg(&0.0f32);
            unsafe { la.launch(cfg) }.unwrap();
        }
        let host = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        // То же, но очередью глубиной 20k: если очередь переполняется, цена
        // запуска падает до скорости GPU (наблюдаем излом).
        let t1 = std::time::Instant::now();
        for _ in 0..20_000 {
            let mut la = be.stream.launch_builder(&f);
            la.arg(x.as_cuda());
            la.arg(x.as_cuda());
            la.arg(y.as_cuda_mut());
            la.arg(&n32);
            la.arg(&op);
            la.arg(&0.0f32);
            unsafe { la.launch(cfg) }.unwrap();
        }
        let deep = t1.elapsed().as_secs_f64() * 1e6 / 20_000.0;
        eprintln!("очередь 20k: {deep:.2} мкс/запуск");
        be.synchronize().unwrap();
        be.synchronize().unwrap();
        let total = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
        eprintln!("launch: хост {host:.2} мкс/запуск, с синхронизацией {total:.2} мкс");
    }

    /// Кривая GEMM по m (Q4_K, как в модели): где ломается цена строки.
    /// `cargo test --release --features cuda --lib gemm_small_m_curve -- --ignored --nocapture`
    #[test]
    #[ignore]
    fn gemm_small_m_curve() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        for (k, n) in [(5120usize, 5120usize), (5120, 17408)] {
            let w: Vec<f32> = (0..n * k)
                .map(|i| ((i as f32 * 0.001).sin()) * 0.4)
                .collect();
            let packed = crate::quant::quantize(&w, crate::quant::QuantFormat::Q4_K_M);
            let bt = be.from_cpu_q4kc(&packed, vec![n, k]).unwrap();
            for m in [1usize, 2, 4, 8, 16, 32] {
                let a: Vec<f32> = (0..m * k)
                    .map(|i| ((i as f32 * 0.01).cos()) * 0.5)
                    .collect();
                let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
                let c = be.zeros(vec![m, n]).unwrap();
                be.gemm_nt(&at, &bt, &c).unwrap();
                be.synchronize().unwrap();
                let reps = 20;
                let t0 = std::time::Instant::now();
                for _ in 0..reps {
                    be.gemm_nt(&at, &bt, &c).unwrap();
                    be.synchronize().unwrap();
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
                eprintln!(
                    "k={k} n={n} m={m}: {ms:.3} ms  ({:.1} ms/строка)",
                    ms / m as f64
                );
            }
        }
    }

    /// Малая m (2..7) идёт по строке тем же m=1 split-k: строки обязаны
    /// совпасть с отдельным m=1 прогоном побитово. Иначе пакетный шаг молча
    /// считает не то (проверяем и раскладку строк A/C, и смещения).
    #[test]
    fn gemm_nt_small_m_matches_m1_rows() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let (k, n, m) = (512usize, 48usize, 6usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| ((i as f32 * 0.013).sin()) * 0.5 + 0.1)
            .collect();
        let packed = crate::quant::quantize(&w, crate::quant::QuantFormat::Q6_K);
        let bt = be.from_cpu_q6k(&packed, vec![n, k]).unwrap();
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i as f32 * 0.007).cos()) * 0.8)
            .collect();
        let at = be.from_cpu_f32(&a, vec![m, k]).unwrap();
        let c = be.zeros(vec![m, n]).unwrap();
        be.gemm_nt(&at, &bt, &c).unwrap();
        let got = be.to_cpu_f32(&c).unwrap();
        for r in 0..m {
            let a_r = be.from_cpu_f32(&a[r * k..(r + 1) * k], vec![1, k]).unwrap();
            let c_r = be.zeros(vec![1, n]).unwrap();
            be.gemm_nt(&a_r, &bt, &c_r).unwrap();
            let want = be.to_cpu_f32(&c_r).unwrap();
            for j in 0..n {
                assert_eq!(
                    got[r * n + j],
                    want[j],
                    "m={m} строка {r} столбец {j}: {} против {} у m=1",
                    got[r * n + j],
                    want[j]
                );
            }
        }
    }

    /// CUDA-IMROPE текста сверяется с CPU-дефолтом (тот — эталон для
    /// хвоста головы, секторов-«пустышек» и частичной ротации n_rot < hd).
    #[test]
    fn rope_imrope_text_matches_cpu() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        use crate::backend::Backend as _;
        let cpu = crate::cpu::CpuBackend;
        let (tq, nh, hd, n_rot) = (3usize, 2usize, 16usize, 8usize);
        let x: Vec<f32> = (0..tq * nh * hd)
            .map(|i| ((i as f32 * 0.37).sin()) * 1.5)
            .collect();
        for (sections, pos) in [
            ([2usize, 2, 2, 0], 0usize),
            ([2, 2, 2, 0], 7),
            ([0, 0, 0, 0], 5),
        ] {
            let want = cpu
                .rope_imrope_text(
                    &cpu.from_cpu_f32(&x, vec![1, tq, nh * hd]).unwrap(),
                    pos,
                    hd,
                    1e6,
                    sections,
                    n_rot,
                )
                .unwrap();
            let want = cpu.to_cpu_f32(&want).unwrap();
            let xt = be.from_cpu_f32(&x, vec![1, tq, nh * hd]).unwrap();
            let got = be
                .rope_imrope_text(&xt, pos, hd, 1e6, sections, n_rot)
                .unwrap();
            let got = be.to_cpu_f32(&got).unwrap();
            let mut worst = 0.0f32;
            for (a, b) in got.iter().zip(&want) {
                worst = worst.max((a - b).abs());
            }
            assert!(
                worst < 1e-5,
                "sections {sections:?} pos {pos}: расхождение {worst}"
            );
        }
    }

    /// Bulk-хвост GDN на B слотов сверяется с по-слотовой цепочкой
    /// (conv+silu+split+norm → delta-rule): и выход, и сдвинутые стейты
    /// свёртки, и стейты delta-rule (они меняются на месте, поэтому эталон
    /// берёт свои копии).
    #[test]
    fn gdn_batch_tail_matches_per_slot() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        use crate::backend::GdnBatchGeom;
        let (slots, hk, hv, s, k) = (2usize, 1usize, 2usize, 128usize, 4usize);
        let (qk, inner, cq) = (hk * s, hv * s, 2 * hk * s + hv * s);
        let eps = 1e-5f32;
        let mk = |n: usize, seed: f32, amp: f32| -> Vec<f32> {
            (0..n)
                .map(|i| ((i as f32 * 0.11 + seed).sin()) * amp)
                .collect()
        };
        let x = mk(slots * cq, 1.0, 0.4);
        let w: Vec<f32> = (0..cq * k)
            .map(|i| ((i as f32 * 0.017).sin()) * 0.4 + 0.6)
            .collect();
        let conv0 = mk(slots * cq * (k - 1), 2.0, 0.3);
        let ssm0 = mk(slots * hv * s * s, 3.0, 0.3);
        // gate — уже exp-аргумент (в модели softplus·a < 0), beta — уже сигмоид.
        let gate = mk(slots * hv, 4.0, 0.03);
        let gate: Vec<f32> = gate.iter().map(|v| v - 0.06).collect();
        let beta: Vec<f32> = mk(slots * hv, 5.0, 0.25).iter().map(|v| 0.5 + v).collect();

        let x_t = be.from_cpu_f32(&x, vec![slots, cq]).unwrap();
        let w_t = be.from_cpu_f32(&w, vec![cq, k]).unwrap();
        let gate_t = be.from_cpu_f32(&gate, vec![slots, hv]).unwrap();
        let beta_t = be.from_cpu_f32(&beta, vec![slots, hv]).unwrap();
        // bulk пишет стейты на месте — эталону свои копии.
        let mut conv_bulk = Vec::with_capacity(slots);
        let mut conv_ref = Vec::with_capacity(slots);
        let mut ssm_bulk = Vec::with_capacity(slots);
        let mut ssm_ref = Vec::with_capacity(slots);
        for i in 0..slots {
            let c = &conv0[i * cq * (k - 1)..(i + 1) * cq * (k - 1)];
            conv_bulk.push(be.from_cpu_f32(c, vec![cq, k - 1]).unwrap());
            conv_ref.push(be.from_cpu_f32(c, vec![cq, k - 1]).unwrap());
            let m = &ssm0[i * hv * s * s..(i + 1) * hv * s * s];
            ssm_bulk.push(be.from_cpu_f32(m, vec![hv, s, s]).unwrap());
            ssm_ref.push(be.from_cpu_f32(m, vec![hv, s, s]).unwrap());
        }
        let conv_b: Vec<&Tensor> = conv_bulk.iter().collect();
        let ssm_b: Vec<&Tensor> = ssm_bulk.iter().collect();
        let out = be.zeros(vec![1, slots, inner]).unwrap();
        let geom = GdnBatchGeom {
            cq,
            qk,
            inner,
            hk,
            hv,
            s,
            k,
            eps,
        };
        let done = be
            .gdn_batch_tail(&x_t, &w_t, &conv_b, &ssm_b, &gate_t, &beta_t, &out, &geom)
            .unwrap();
        assert!(done, "bulk-путь GDN не взят");
        // qkv обновился на месте (conv+silu+norm) — это и есть вход delta-rule
        let y_bulk = be.to_cpu_f32(&x_t).unwrap();
        let o_bulk = be.to_cpu_f32(&out).unwrap();

        for i in 0..slots {
            let xt = be.from_cpu_f32(&x[i * cq..(i + 1) * cq], vec![cq]).unwrap();
            let (y, ns) = be
                .gdn_conv_silu_split_norm(&xt, &w_t, &conv_ref[i], cq, k, s, qk, eps)
                .unwrap();
            let yh = be.to_cpu_f32(&y).unwrap();
            let mut worst = 0.0f32;
            for j in 0..cq {
                worst = worst.max((yh[j] - y_bulk[i * cq + j]).abs());
            }
            assert!(worst < 1e-5, "слот {i}: conv+norm {worst}");
            let ns_h = be.to_cpu_f32(&ns).unwrap();
            let st_h = be.to_cpu_f32(&conv_bulk[i]).unwrap();
            let mut worst = 0.0f32;
            for j in 0..cq * (k - 1) {
                worst = worst.max((ns_h[j] - st_h[j]).abs());
            }
            assert!(worst < 1e-7, "слот {i}: сдвиг conv-стейта {worst}");

            let gr = gate[i * hv..(i + 1) * hv].to_vec();
            let br = beta[i * hv..(i + 1) * hv].to_vec();
            let (o, _) = be
                .gdn_delta_rule(
                    &be.from_cpu_f32(&yh[..qk], vec![1, qk]).unwrap(),
                    &be.from_cpu_f32(&yh[qk..2 * qk], vec![1, qk]).unwrap(),
                    &be.from_cpu_f32(&yh[2 * qk..], vec![1, inner]).unwrap(),
                    &be.from_cpu_f32(&gr, vec![1, hv]).unwrap(),
                    &be.from_cpu_f32(&br, vec![1, hv]).unwrap(),
                    &ssm_ref[i],
                    hk,
                )
                .unwrap();
            let single = be.to_cpu_f32(&o).unwrap();
            let mut worst = 0.0f32;
            for j in 0..inner {
                worst = worst.max((single[j] - o_bulk[i * inner + j]).abs());
            }
            assert!(worst < 1e-5, "слот {i}: delta-rule {worst}");
        }
    }

    /// Конвенция QK-GEMM из `attn_prefill_blas`: score[q·tkv + key] =
    /// Σ_d Q[q,d]·K[key,d]. Проверяем самим GEMM'ом на f16-входах — так
    /// отладка внимания отделяется от softmax и копирования.
    #[test]
    fn gemm_ex_f16_qk_convention() {
        let Ok(be) = CudaBackend::new(0) else {
            eprintln!("no CUDA — skipping");
            return;
        };
        let (tq, tkv, hd) = (5usize, 7usize, 8usize);
        let q: Vec<f32> = (0..tq * hd).map(|i| ((i as f32) * 0.37).sin()).collect();
        let k: Vec<f32> = (0..tkv * hd).map(|i| ((i as f32) * 0.51).cos()).collect();
        let qt = be.from_cpu_f32(&q, vec![1, tq, hd]).unwrap();
        let kt = be.from_cpu_f32(&k, vec![1, tkv, hd]).unwrap();
        let q16 = be.cast_f16(&qt).unwrap();
        let k16 = be.cast_f16(&kt).unwrap();
        let mut sc = unsafe { be.stream.alloc::<f32>(tq * tkv) }.unwrap();
        let blas = CudaBlas::new(be.stream.clone()).unwrap();
        let kb = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(&k16, &be.stream);
            p
        };
        let qb = {
            let (p, _g) = cudarc::driver::DevicePtr::device_ptr(&q16, &be.stream);
            p
        };
        let cb = {
            let (p, _g) = cudarc::driver::DevicePtrMut::device_ptr_mut(&mut sc, &be.stream);
            p
        };
        be.gemm_ex_f16(
            &blas, kb, hd as i32, qb, hd as i32, cb, tkv as i32, tkv as i32, tq as i32, hd as i32,
            1.0, true, false,
        )
        .unwrap();
        let got = be.stream.clone_dtoh(&sc).unwrap();
        let h = |x: f32| half::f16::from_f32(x).to_f32();
        let mut worst = 0.0f32;
        for qi in 0..tq {
            for key in 0..tkv {
                let mut want = 0.0f32;
                for d in 0..hd {
                    want += h(q[qi * hd + d]) * h(k[key * hd + d]);
                }
                worst = worst.max((got[qi * tkv + key] - want).abs());
            }
        }
        assert!(worst < 1e-3, "QK-конвенция не сходится: {worst}");
    }

    /// The tiled GEMMs write ceil(nsup/nkz) of the 16 z-slices; reducing
    /// more would sum stale pool contents (the STT-garbage bug).
    #[test]
    fn tiled_used_slices_math() {
        // k=768 (gigaam/t-one): nsup=24, nkz=2 → 12 slices written.
        assert_eq!(CudaBackend::tiled_used_slices(768, 5), 12);
        // k=3072: nsup=96, nkz=6 → all 16.
        assert_eq!(CudaBackend::tiled_used_slices(3072, 5), 16);
        // k=384: nsup=12, nkz=1 → 12.
        assert_eq!(CudaBackend::tiled_used_slices(384, 5), 12);
        // k=32: nsup=1, nkz=1 → 1.
        assert_eq!(CudaBackend::tiled_used_slices(32, 5), 1);
        // k=16384: nsup=512, nkz=32 → 16.
        assert_eq!(CudaBackend::tiled_used_slices(16384, 5), 16);
        // k=1056: nsup=33, nkz=3 → 11.
        assert_eq!(CudaBackend::tiled_used_slices(1056, 5), 11);
        // Q6_K block (256 elems): k=2048 → nsup=8, nkz=1 → 8.
        assert_eq!(CudaBackend::tiled_used_slices(2048, 8), 8);
        // Q4_0 block (64 elems): k=768 → nsup=12, nkz=1 → 12.
        assert_eq!(CudaBackend::tiled_used_slices(768, 6), 12);
        // nsup == 0 (k below one super-block): must return 1, not divide
        // by zero (the tiled kernels exit immediately; reduce is harmless).
        assert_eq!(CudaBackend::tiled_used_slices(128, 8), 1);
        assert_eq!(CudaBackend::tiled_used_slices(16, 5), 1);
        assert_eq!(CudaBackend::tiled_used_slices(0, 5), 1);
    }
