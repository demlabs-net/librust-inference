//! Паритет prefill-MoE Qwen4: собственный FP4-MMA путь против cuBLASLt
//! (QWEN4_MOE_FP4MMA=0). Гейт QWEN4_NINFER; промпт ≥512 токенов, чтобы
//! включился групповой prefill-путь MoE. QWEN4_ORACLE опционален: из него
//! берётся prompt_token_ids кейса long_8k (первые 600 токенов).

#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::cuda::CudaBackend;
use rust_inference::dtype::KvFormat;
use rust_inference::ninfer::Ninfer;
use rust_inference::qwen4::Qwen4Config;
use rust_inference::qwen4_device_real::load_real;
use rust_inference::qwen4_session::DevSession;

fn argmax(v: &[f32]) -> usize {
    let mut best = 0usize;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[test]
fn moe_fp4_mma_matches_lt_prefill() {
    let Ok(np) = std::env::var("QWEN4_NINFER") else {
        eprintln!("QWEN4_NINFER не задан — пропуск");
        return;
    };
    let gpu = match CudaBackend::new(0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("CUDA недоступен — пропуск: {e}");
            return;
        }
    };
    let n = Ninfer::open(std::path::Path::new(&np)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let mut ids: Vec<u32> = Vec::new();
    if let Ok(op) = std::env::var("QWEN4_ORACLE") {
        if let Ok(raw) = std::fs::read_to_string(&op) {
            if let Ok(doc) = serde_json::from_str::<serde_json::Value>(&raw) {
                if let Some(case) = doc["cases"]
                    .as_array()
                    .and_then(|a| a.iter().find(|c| c["id"].as_str() == Some("long_8k")))
                {
                    if let Some(arr) = case["prompt_token_ids"].as_array() {
                        ids = arr
                            .iter()
                            .take(600)
                            .map(|v| v.as_u64().unwrap() as u32)
                            .collect();
                    }
                }
            }
        }
    }
    if ids.len() < 512 {
        let v = cfg.vocab as u32;
        let mut x: u64 = 0x9e3779b97f4a7c15;
        ids.clear();
        for _ in 0..600 {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            ids.push((x % (v as u64)) as u32);
        }
    }
    eprintln!("прогрев/загрузка модели, prompt {} токенов", ids.len());
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");

    let run = |flag: &str| -> Vec<f32> {
        // SAFETY: тест однопоточный, до/после вызовов env не читается другими потоками.
        unsafe { std::env::set_var("QWEN4_MOE_FP4MMA", flag) };
        let mut sess =
            DevSession::new_with_kv(&model, &gpu, KvFormat::F16, KvFormat::F16).expect("сессия");
        let t0 = std::time::Instant::now();
        let logits = sess.forward(&model, &gpu, &ids).expect("prefill");
        gpu.synchronize().expect("sync");
        eprintln!(
            "flag={flag}: forward {:.3} с, argmax {}, top-logit {:.4}",
            t0.elapsed().as_secs_f64(),
            argmax(&logits),
            logits[argmax(&logits)]
        );
        logits
    };
    let lt = run("0");
    let fp4 = run("1");
    assert_eq!(lt.len(), fp4.len());
    let a = argmax(&lt);
    let b = argmax(&fp4);
    let mut max_d = 0.0f32;
    let mut sum_d = 0.0f64;
    let mut top_lt: Vec<(usize, f32)> = lt.iter().copied().enumerate().collect();
    top_lt.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
    for (i, (&x, &y)) in lt.iter().zip(&fp4).enumerate() {
        let d = (x - y).abs();
        max_d = max_d.max(d);
        sum_d += d as f64;
        let _ = i;
    }
    let top5_fp4: Vec<usize> = {
        let mut v: Vec<(usize, f32)> = fp4.iter().copied().enumerate().collect();
        v.sort_unstable_by(|x, y| y.1.total_cmp(&x.1));
        v.into_iter().take(5).map(|p| p.0).collect()
    };
    let top5_lt: Vec<usize> = top_lt.into_iter().take(5).map(|p| p.0).collect();
    eprintln!(
        "argmax LT={a} FP4={b}; top5 LT={top5_lt:?} FP4={top5_fp4:?}; max|Δlogit|={max_d:.4} mean={:.6}",
        sum_d / lt.len() as f64
    );
    assert_eq!(a, b, "argmax разошёлся");
    assert!(max_d < 2.0, "max logit diff too large: {max_d}");
}
