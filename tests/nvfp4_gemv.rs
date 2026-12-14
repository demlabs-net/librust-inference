//! Декод-GEMV по весам ModelOpt NVFP4 (`nvfp4_rg16`): паритет с CPU-эталоном
//! и замер полосы.
//!
//! Синтетические веса (нибблы — LCG, скейлы E4M3 из набора 0.5/1/1.5/2),
//! формы — реальные формы экспертов Qwen4-35B-A3B: gate/up [512, 2048],
//! down [2048, 512], плюс широкая [256, 4096]. CPU-эталон — `dequant_nvfp4_rg16`
//! (тот же код, что сверен с torch на реальном чекпойнте) + f32-скалярное
//! произведение. GPU и пути к машинам не хардкодятся: тест сам пропускается
//! на хосте без CUDA.

#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::Backend;
use rust_inference::cuda::CudaBackend;
use rust_inference::dtype::WeightFormat;
use rust_inference::weights_map::dequant_nvfp4_rg16;

struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> u32 {
        self.0 = self
            .0
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        (self.0 >> 33) as u32
    }
}

/// Упакованные строки [k/2 байт E2M1][k/16 байт E4M3] с детерминированными
/// данными; скейлы — реальные E4M3-значения (0.5, 1.0, 1.5, 2.0).
fn make_packed(n: usize, k: usize, seed: u64) -> Vec<u8> {
    let rb = k / 2 + k / 16;
    let mut rng = Lcg(seed);
    let mut data = vec![0u8; n * rb];
    let scales = [0x30u8, 0x38, 0x3C, 0x40];
    for r in 0..n {
        let base = r * rb;
        for b in 0..k / 16 {
            for j in 0..8 {
                data[base + 8 * b + j] = rng.next() as u8;
            }
            data[base + k / 2 + b] = scales[(r + b) % scales.len()];
        }
    }
    data
}

fn dot_reference(packed: &[u8], n: usize, k: usize, x: &[f32], gs: f32) -> Vec<f32> {
    let w = dequant_nvfp4_rg16(packed, n, k, gs);
    assert_eq!(w.len(), n * k, "эталонный деквант пуст");
    let mut y = vec![0f32; n];
    for r in 0..n {
        let mut acc = 0f32;
        for i in 0..k {
            acc += w[r * k + i] * x[i];
        }
        y[r] = acc;
    }
    y
}

#[test]
fn gemv_nvfp4_matches_cpu_reference() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let cases = [
        (512usize, 2048usize, 1.6494024e-4f32), // gate_proj реального чекпойнта
        (2048, 512, 9.264265e-5),               // down_proj
        (256, 4096, 1.0),                        // широкий, gs=1
    ];
    for (n, k, gs) in cases {
        let packed = make_packed(n, k, (n as u64) * 31 + k as u64);
        let x: Vec<f32> = (0..k)
            .map(|i| ((i * 37 + 11) % 101) as f32 / 50.0 - 1.0)
            .collect();
        let want = dot_reference(&packed, n, k, &x, gs);

        let w = gpu
            .from_quantized(&packed, vec![n, k], WeightFormat::Nvfp4Rg16)
            .expect("upload nvfp4_rg16");
        let xt = gpu.from_cpu_f32(&x, vec![k]).unwrap();
        let yt = gpu.zeros(vec![n]).unwrap();
        gpu.mul_vec_nvfp4(&xt, &w, &yt, gs).unwrap();
        let got = gpu.to_cpu_f32(&yt).unwrap();

        let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        let worst = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!(
            "n={n} k={k} gs={gs:.3e}: Δmax {worst:.3e} при |y|max {scale:.3e} (отн {:.2e})",
            worst / scale
        );
        assert!(
            worst / scale < 1e-4,
            "n={n} k={k}: Δ {worst:.3e} при |y| {scale:.3e}"
        );
    }
}

/// Полоса декод-GEMV на форме эксперта: 512×2048 = 576 КиБ упакованных весов
/// на вызов. Печатает ГБ/с — ворота M1.3 (≥80% полосы HBM) меряются этим
/// числом на конкретной машине; тест не падает от «медленно», чтобы не
/// зависеть от GPU в CI.
/// Банковый MoE-декод: один запуск на топ-8 экспертов против поэкспертного
/// эталона (деквант банка + f32 dot), плюс замер времени на форму слоя.
#[test]
fn moe_experts_mv_matches_per_expert_reference() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let (e_count, rows, k, top) = (16usize, 64usize, 2048usize, 8usize);
    let rb = k / 2 + k / 16;
    let mut packed = Vec::with_capacity(e_count * rows * rb);
    for e in 0..e_count {
        packed.extend(make_packed(rows, k, 500 + e as u64));
    }
    let bank = gpu
        .from_quantized(
            &packed,
            vec![e_count * rows, k],
            WeightFormat::Nvfp4Rg16,
        )
        .unwrap();
    let x: Vec<f32> = (0..k)
        .map(|i| ((i * 29 + 7) % 97) as f32 / 48.0 - 1.0)
        .collect();
    let ids_v: Vec<f32> = vec![3.0, 7.0, 1.0, 15.0, 0.0, 5.0, 9.0, 12.0];
    let tw_v: Vec<f32> = (0..top).map(|t| 0.1 + 0.01 * t as f32).collect();
    let gs_v: Vec<f32> = (0..e_count).map(|e| 1.0e-4 * (1.0 + e as f32 * 0.25)).collect();

    let xt = gpu.from_cpu_f32(&x, vec![k]).unwrap();
    let idt = gpu.from_cpu_f32(&ids_v, vec![top]).unwrap();
    let twt = gpu.from_cpu_f32(&tw_v, vec![top]).unwrap();
    let gst = gpu.from_cpu_f32(&gs_v, vec![e_count]).unwrap();
    let yt = gpu.zeros(vec![rows]).unwrap();
    gpu.moe_experts_mv_nvfp4(&xt, &bank, &idt, &twt, &gst, &yt, rows, top)
        .unwrap();
    let got = gpu.to_cpu_f32(&yt).unwrap();

    let mut want = vec![0f32; rows];
    for t in 0..top {
        let e = ids_v[t] as usize;
        let w = dequant_nvfp4_rg16(&packed[e * rows * rb..(e + 1) * rows * rb], rows, k, gs_v[e]);
        for r in 0..rows {
            let mut acc = 0f32;
            for i in 0..k {
                acc += w[r * k + i] * x[i];
            }
            want[r] += tw_v[t] * acc;
        }
    }
    let scale = want.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    let worst = got
        .iter()
        .zip(&want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    eprintln!("moe mv: Δmax {worst:.3e} при |y|max {scale:.3e} (отн {:.2e})", worst / scale);
    assert!(worst / scale < 1e-4, "moe mv: Δ {worst:.3e} при |y| {scale:.3e}");
}

/// Полоса/латентность банкового MoE-декода на форме слоя Qwen4
/// (rows=512, k=2048, топ-8): один запуск против 8 поэкспертных.
#[test]
fn moe_experts_mv_bandwidth() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let (e_count, rows, k, top) = (64usize, 512usize, 2048usize, 8usize);
    let rb = k / 2 + k / 16;
    let mut packed = Vec::with_capacity(e_count * rows * rb);
    for e in 0..e_count {
        packed.extend(make_packed(rows, k, 9000 + e as u64));
    }
    let bank = gpu
        .from_quantized(&packed, vec![e_count * rows, k], WeightFormat::Nvfp4Rg16)
        .unwrap();
    let x: Vec<f32> = vec![0.01; k];
    let ids_v: Vec<f32> = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0];
    let tw_v: Vec<f32> = vec![0.125; top];
    let gs_v: Vec<f32> = vec![1e-4; e_count];
    let xt = gpu.from_cpu_f32(&x, vec![k]).unwrap();
    let idt = gpu.from_cpu_f32(&ids_v, vec![top]).unwrap();
    let twt = gpu.from_cpu_f32(&tw_v, vec![top]).unwrap();
    let gst = gpu.from_cpu_f32(&gs_v, vec![e_count]).unwrap();
    let yt = gpu.zeros(vec![rows]).unwrap();
    for _ in 0..20 {
        gpu.moe_experts_mv_nvfp4(&xt, &bank, &idt, &twt, &gst, &yt, rows, top)
            .unwrap();
    }
    gpu.synchronize().unwrap();
    let mut best_us = f64::MAX;
    for _round in 0..3 {
        let iters = 300;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            gpu.moe_experts_mv_nvfp4(&xt, &bank, &idt, &twt, &gst, &yt, rows, top)
                .unwrap();
        }
        gpu.synchronize().unwrap();
        best_us = best_us.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
    }
    let bytes = (top * rows * rb) as f64;
    eprintln!(
        "moe mv {rows}x{k} top{top}: {best_us:.2} мкс/запуск, {:.1} ГБ/с по выбранным экспертам",
        bytes / (best_us * 1e3)
    );
    assert!(best_us < 5000.0, "запуск {best_us:.1} мкс — ядро не работает?");
}
/// * латентность вызова на форме эксперта (512×2048, 576 КиБ) — она задаёт
///   потолок «960 GEMV на токен» и мотивирует групповой MoE-путь (M1.5);
/// * стриминг из DRAM: 256 разных матриц (144 МиБ > L2 любого из наших GPU),
///   один проход = 256 запусков — так веса НЕ сидят в кэше;
/// * одна большая матрица 8192×2048 (9 МиБ) — справочно, частично из L2.
#[test]
fn gemv_nvfp4_bandwidth() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let (n, k) = (512usize, 2048usize);
    let bytes = (n * (k / 2 + k / 16)) as f64;
    let xt = gpu.from_cpu_f32(&vec![0.01f32; k], vec![k]).unwrap();
    let yt = gpu.zeros(vec![n]).unwrap();

    // ── латентность одного вызова ──
    {
        let packed = make_packed(n, k, 7);
        let w = gpu
            .from_quantized(&packed, vec![n, k], WeightFormat::Nvfp4Rg16)
            .unwrap();
        for _ in 0..20 {
            gpu.mul_vec_nvfp4(&xt, &w, &yt, 1e-4).unwrap();
        }
        gpu.synchronize().unwrap();
        let mut best_us = f64::MAX;
        for _round in 0..3 {
            let iters = 500;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                gpu.mul_vec_nvfp4(&xt, &w, &yt, 1e-4).unwrap();
            }
            gpu.synchronize().unwrap();
            best_us = best_us.min(t0.elapsed().as_secs_f64() * 1e6 / iters as f64);
        }
        eprintln!(
            "gemv nvfp4 512x2048: {:.2} мкс/вызов (латентность; лучший из 3)",
            best_us
        );
        assert!(best_us < 1000.0, "вызов {best_us:.1} мкс — ядро не работает?");
    }

    // ── DRAM-стриминг: 256 разных матриц ──
    {
        let count = 256usize;
        let ws: Vec<_> = (0..count)
            .map(|i| {
                let packed = make_packed(n, k, 1000 + i as u64);
                gpu.from_quantized(&packed, vec![n, k], WeightFormat::Nvfp4Rg16)
                    .unwrap()
            })
            .collect();
        for w in ws.iter().take(16) {
            gpu.mul_vec_nvfp4(&xt, w, &yt, 1e-4).unwrap();
        }
        gpu.synchronize().unwrap();
        let mut best_gbs = 0.0f64;
        for _round in 0..3 {
            let t0 = std::time::Instant::now();
            for w in &ws {
                gpu.mul_vec_nvfp4(&xt, w, &yt, 1e-4).unwrap();
            }
            gpu.synchronize().unwrap();
            let dt = t0.elapsed().as_secs_f64();
            best_gbs = best_gbs.max(bytes * count as f64 / dt / 1e9);
        }
        eprintln!(
            "gemv nvfp4 stream {count}x512x2048 ({:.0} МиБ): {best_gbs:.1} GB/s (лучший из 3)",
            bytes * count as f64 / (1 << 20) as f64
        );
        assert!(best_gbs > 1.0, "полоса {best_gbs:.1} GB/s — ядро не работает?");
    }

    // ── одна БОЛЬШАЯ матрица: 144 МиБ > L2 всех наших GPU ──
    {
        let (n2, k2) = (131072usize, 2048usize);
        let packed = make_packed(n2, k2, 7);
        let w = gpu
            .from_quantized(&packed, vec![n2, k2], WeightFormat::Nvfp4Rg16)
            .unwrap();
        let y2 = gpu.zeros(vec![n2]).unwrap();
        for _ in 0..3 {
            gpu.mul_vec_nvfp4(&xt, &w, &y2, 1e-4).unwrap();
        }
        gpu.synchronize().unwrap();
        let bytes2 = (n2 * (k2 / 2 + k2 / 16)) as f64;
        let mut best_gbs = 0.0f64;
        for _round in 0..3 {
            let iters = 50;
            let t0 = std::time::Instant::now();
            for _ in 0..iters {
                gpu.mul_vec_nvfp4(&xt, &w, &y2, 1e-4).unwrap();
            }
            gpu.synchronize().unwrap();
            best_gbs = best_gbs.max(bytes2 * iters as f64 / t0.elapsed().as_secs_f64() / 1e9);
        }
        eprintln!(
            "gemv nvfp4 131072x2048 (144 МиБ, DRAM): {best_gbs:.1} GB/s (лучший из 3)"
        );
    }
}

/// Prefill-GEMM `C[m,n] = gs·A[m,k]·Wᵀ` по упакованным весам: паритет с
/// CPU-эталоном (деквант + наивное произведение) на формах с краями.
#[test]
fn gemm_nvfp4_matches_cpu_reference() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    for (m, n, k, gs) in [
        (1usize, 512usize, 2048usize, 1.6494024e-4f32),
        (7, 512, 2048, 9.264265e-5),
        (64, 64, 2048, 1.0),
        (65, 77, 2048, 3.0e-4),
        (128, 512, 512, 1.0),
    ] {
        let packed = make_packed(n, k, (m * 7 + n) as u64);
        let a: Vec<f32> = (0..m * k)
            .map(|i| ((i * 13 + 5) % 89) as f32 / 44.0 - 1.0)
            .collect();
        let w = dequant_nvfp4_rg16(&packed, n, k, gs);
        let mut want = vec![0f32; m * n];
        for r in 0..m {
            for col in 0..n {
                let mut acc = 0f32;
                for i in 0..k {
                    acc += a[r * k + i] * w[col * k + i];
                }
                want[r * n + col] = acc;
            }
        }
        let at = gpu.from_cpu_f32(&a, vec![m, k]).unwrap();
        let wt = gpu.from_quantized(&packed, vec![n, k], WeightFormat::Nvfp4Rg16).unwrap();
        let ct = gpu.zeros(vec![m, n]).unwrap();
        gpu.gemm_nvfp4(&at, &wt, &ct, gs).unwrap();
        let got = gpu.to_cpu_f32(&ct).unwrap();
        let scale = want.iter().fold(0f32, |x, v| x.max(v.abs())).max(1e-30);
        let worst = got.iter().zip(&want).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        eprintln!("gemm nvfp4 m={m} n={n} k={k}: Δmax {worst:.3e} (отн {:.2e})", worst / scale);
        assert!(worst / scale < 1e-4, "m={m} n={n} k={k}: Δ {worst:.3e} при |c| {scale:.3e}");
    }
}

/// Оценка префилл-пропускной: одна проекция слоя [m,512]×[512,2048] в tok/s
/// (слой = 3 проекции, 40 слоёв). Ворота M1.4 — ≥1.2K tok/s на GB10.
#[test]
fn gemm_nvfp4_prefill_throughput() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let (m, n, k) = (512usize, 512usize, 2048usize);
    let packed = make_packed(n, k, 11);
    let a: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 31) as f32 / 15.0 - 1.0).collect();
    let at = gpu.from_cpu_f32(&a, vec![m, k]).unwrap();
    let wt = gpu.from_quantized(&packed, vec![n, k], WeightFormat::Nvfp4Rg16).unwrap();
    let ct = gpu.zeros(vec![m, n]).unwrap();
    for _ in 0..5 {
        gpu.gemm_nvfp4(&at, &wt, &ct, 1e-4).unwrap();
    }
    gpu.synchronize().unwrap();
    let mut best = f64::MAX;
    for _round in 0..3 {
        let iters = 50;
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            gpu.gemm_nvfp4(&at, &wt, &ct, 1e-4).unwrap();
        }
        gpu.synchronize().unwrap();
        best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
    }
    // Слой Qwen4: gate/up/down — 3 таких GEMM'а; 40 слоёв.
    let per_layer = best * 3.0;
    let tok_s = m as f64 / (per_layer * 40.0);
    // FLOPs/s одной проекции (2·m·n·k) — для сравнения с пиком карты.
    let tflops = 2.0 * (m * n * k) as f64 / best / 1e12;
    eprintln!(
        "gemm nvfp4 {m}x{n}x{k}: {:.2} мс/GEMM, {tflops:.2} TFLOP/s → префилл-потолок {tok_s:.0} tok/s",
        best * 1e3
    );
    assert!(tok_s > 10.0, "префилл {tok_s:.0} tok/s — ядро не работает?");
}
