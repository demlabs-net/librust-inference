//! Device-forward Qwen4-35B-A3B на РЕАЛЬНЫХ весах из NINFER: первый жадный
//! токен против оракула vLLM (M2.6b).
//!
//! Гейты: QWEN4_NINFER (артефакт 43.64 ГиБ), QWEN4_ORACLE (oracle.json),
//! QWEN4_TOKENIZER (сайдкар), QWEN4_CASE (по умолчанию short_ru). Грузим
//! модель в GPU (b16-плотные + банки nvfp4 + FP8-PLE), считаем forward всей
//! последовательностью промпта и сверяем argmax + logprob верхнего токена с
//! оракулом. Модель грузится минуты — тест не рассчитан на CI без GPU/артефакта.

#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::Backend;
use rust_inference::cuda::CudaBackend;
use rust_inference::ninfer::Ninfer;
use rust_inference::qwen4::Qwen4Config;
use rust_inference::qwen4_device_real::load_real;
use rust_inference::dtype::KvFormat;
use rust_inference::qwen4_real::RealQwen4;
use rust_inference::qwen4_session::DevSession;
use rust_inference::tokenizer_qwen4::Tiktoken;

#[test]
fn device_real_first_token_matches_oracle() {
    let (Ok(np), Ok(op), Ok(td)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
    ) else {
        eprintln!("QWEN4_NINFER/QWEN4_ORACLE/QWEN4_TOKENIZER не заданы — пропуск");
        return;
    };
    let gpu = match CudaBackend::new(0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("CUDA недоступен — пропуск: {e}");
            return;
        }
    };
    let case_id = std::env::var("QWEN4_CASE").unwrap_or_else(|_| "short_ru".to_string());
    let n = Ninfer::open(std::path::Path::new(&np)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let tok = Tiktoken::from_dir(std::path::Path::new(&td)).expect("токенайзер");

    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some(case_id.as_str()))
        .unwrap_or_else(|| panic!("нет кейса {case_id}"));
    let ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    eprintln!("кейс {case_id}: {} токенов промпта", ids.len());

    let t_load = std::time::Instant::now();
    let model = load_real(&n, cfg, &gpu).expect("загрузка весов на устройство");
    eprintln!("веса загружены на устройство за {:.1} с", t_load.elapsed().as_secs_f64());

    let t_fwd = std::time::Instant::now();
    let hidden = model.hidden(&gpu, &ids).expect("device hidden");
    let logits = model.logits_last(&gpu, &hidden, ids.len()).expect("logits");
    eprintln!("device forward за {:.2} с ({} логитов)", t_fwd.elapsed().as_secs_f64(), logits.len());

    // log-softmax верхнего токена и топ-5 по токенам
    let mut mx = f32::NEG_INFINITY;
    for &v in &logits {
        mx = mx.max(v);
    }
    let mut sum = 0.0f64;
    for &v in &logits {
        sum += ((v - mx) as f64).exp();
    }
    let logprob = |v: f32| (v - mx) as f64 - sum.ln();
    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    eprintln!("наш топ-5:");
    for &i in order.iter().take(5) {
        eprintln!("  {:12.4}  {:?}", logprob(logits[i]), tok.decode(&[i as u32]));
    }
    let first = &case["tokens"][0];
    let want_tok = first["token"].as_str().unwrap_or("?");
    let want_lp = first["logprob"].as_f64().unwrap_or(f64::NAN);
    let got_s = tok.decode(&[order[0] as u32]);
    eprintln!(
        "оракул: {want_tok:?} logprob {want_lp:.6}; наш argmax {got_s:?} logprob {:.6}",
        logprob(logits[order[0]])
    );
    assert_eq!(got_s, want_tok, "argmax не совпал с оракулом");
    let diff = (logprob(logits[order[0]]) - want_lp).abs();
    assert!(diff < 0.05, "logprob верхнего токена разошёлся на {diff:.4}");
    // идемпотентный синк, чтобы ошибки ядер всплыли до выхода
    gpu.synchronize().expect("synchronize");
}


/// Сверка device-сборки на РЕАЛЬНЫХ весах с нашим же host-эталоном (f32,
/// W4A16): тот же промпт, KV f32 — расхождение должно быть только порядком
/// суммирования (bf16-веса в чекпойнте точны в f32). Это независимый от
/// недетерминированного vLLM-оракула гейт корректности device-пути.
#[test]
fn device_logits_match_host_reference() {
    let (Ok(np), Ok(op), Ok(td)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
    ) else {
        eprintln!("QWEN4_NINFER/QWEN4_ORACLE/QWEN4_TOKENIZER не заданы — пропуск");
        return;
    };
    let case_id = std::env::var("QWEN4_CASE").unwrap_or_else(|_| "short_ru".to_string());
    let gpu = match CudaBackend::new(0) {
        Ok(g) => g,
        Err(e) => {
            eprintln!("CUDA недоступен — пропуск: {e}");
            return;
        }
    };
    let n = Ninfer::open(std::path::Path::new(&np)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some(case_id.as_str()))
        .unwrap_or_else(|| panic!("нет кейса {case_id}"));
    let ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    eprintln!("кейс {case_id}: {} токенов", ids.len());

    // host-эталон (f32, ленивое чтение весов)
    let host = RealQwen4::new(&n, cfg.clone()).expect("host-провайдер");
    let t0 = std::time::Instant::now();
    let host_logits = host.forward_last(&ids).expect("host forward");
    eprintln!("host forward за {:.1} с", t0.elapsed().as_secs_f64());

    // device-путь
    let model = load_real(&n, cfg, &gpu).expect("загрузка весов");
    let mut sess = DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32)
        .expect("сессия");
    let t1 = std::time::Instant::now();
    let dev_logits = sess.forward(&model, &gpu, &ids).expect("device forward");
    eprintln!("device prefill за {:.2} с", t1.elapsed().as_secs_f64());
    assert_eq!(dev_logits.len(), host_logits.len());

    let scale = host_logits
        .iter()
        .fold(0.0f32, |m, v| m.max(v.abs()))
        .max(1e-30);
    let worst = dev_logits
        .iter()
        .zip(&host_logits)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let mut ord_h: Vec<usize> = (0..host_logits.len()).collect();
    ord_h.sort_by(|&a, &b| host_logits[b].total_cmp(&host_logits[a]).then(a.cmp(&b)));
    let mut ord_d: Vec<usize> = (0..dev_logits.len()).collect();
    ord_d.sort_by(|&a, &b| dev_logits[b].total_cmp(&dev_logits[a]).then(a.cmp(&b)));
    eprintln!(
        "device vs host: Δmax {worst:.3e} при |x|max {scale:.3e} (отн {:.2e}); top1 {} vs {}",
        worst / scale,
        ord_h[0],
        ord_d[0]
    );
    assert_eq!(ord_d[0], ord_h[0], "argmax device != host");
    let overlap = ord_d[..5]
        .iter()
        .filter(|id| ord_h[..5].contains(id))
        .count();
    assert!(overlap >= 4, "top5 device/host пересекаются на {overlap}/5");
    assert!(
        worst / scale < 5e-3,
        "device vs host логits: отн {:.2e}",
        worst / scale
    );
    gpu.synchronize().expect("synchronize");
}
