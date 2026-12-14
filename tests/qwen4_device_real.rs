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

/// Чанковый prefill_extract == цельный: логиты и все тапы совпадают
/// (механизм сборки буферов тапов по чанкам, состояния сессии).
#[test]
fn device_taps_chunked_matches_full() {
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
    let _ = td;
    let n = Ninfer::open(std::path::Path::new(&np)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some("short_ru"))
        .unwrap();
    let ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");
    let taps_layers = [20usize, 24, 28, 32, 36];
    let run = |chunk: usize| -> (Vec<f32>, Vec<Vec<f32>>) {
        let mut sess = DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32)
            .expect("сессия");
        let (logits, taps) = sess
            .forward_extract_chunked(&model, &gpu, &ids, &taps_layers, chunk)
            .expect("forward_extract");
        assert_eq!(taps.len(), taps_layers.len());
        let tv: Vec<Vec<f32>> = taps.iter().map(|t| gpu.to_cpu_f32(t).unwrap()).collect();
        for (i, t) in taps.iter().enumerate() {
            assert_eq!(t.shape(), [ids.len(), cfg.hidden], "tap {i}");
        }
        (logits, tv)
    };
    let (l_full, t_full) = run(4096);
    let (l_ch, t_ch) = run(7);
    let rel = |a: &[f32], b: &[f32]| {
        let s = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / s
    };
    let rl = rel(&l_ch, &l_full);
    eprintln!("taps chunked vs full: logits rel {rl:.2e}");
    assert!(rl < 5e-3, "logits chunked rel {rl:.2e}");
    for (i, (a, b)) in t_ch.iter().zip(&t_full).enumerate() {
        let r = rel(a, b);
        eprintln!("  tap {} rel {r:.2e}", taps_layers[i]);
        assert!(r < 5e-3, "tap {} rel {r:.2e}", taps_layers[i]);
    }
    // Тапы слоёв 20/24/28/32/36 — не нулевые и различаются между слоями.
    let norm = |v: &[f32]| v.iter().fold(0f32, |a, x| a + x * x).sqrt();
    assert!(norm(&t_full[0]) > 1.0, "tap 20 пуст");
    assert!(rel(&t_full[0], &t_full[1]) > 1e-3, "тапы совпали");
}

/// Чанковый prefill на длинном промпте (>2051, пересечение causal→QSA
/// sparse) == одному чанку по логитам (проверка QSA-состояния/GDN/PLE/KV
/// на стыках чанков). Гейт: QWEN4_LONG_PARITY=1 (тяжёлый: ~2×prefill 2.1k).
#[test]
fn long_prefill_chunked_matches_single_chunk() {
    if std::env::var("QWEN4_LONG_PARITY").is_err() {
        eprintln!("QWEN4_LONG_PARITY не задан — пропуск");
        return;
    }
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
    let _ = td;
    let n = Ninfer::open(std::path::Path::new(&np)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some("long_8k"))
        .unwrap();
    let mut ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    ids.truncate(std::env::var("QWEN4_LONG_PARITY_T")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(2100usize));
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");
    let run = |chunk: usize| -> Vec<f32> {
        // F32 KV: сравнение чанков/веток должно мерять логику, а не шум
        // квантизации f16 (он даёт проценты по логитам на длинном контексте).
        let mut sess =
            DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32).expect("сессия");
        let (logits, _) = sess
            .forward_extract_chunked(&model, &gpu, &ids, &[], chunk)
            .expect("forward");
        logits
    };
    let t0 = std::time::Instant::now();
    let l_full = run(4096);
    let tf = t0.elapsed().as_secs_f64();
    let t1 = std::time::Instant::now();
    let l_512 = run(512);
    let tc = t1.elapsed().as_secs_f64();
    let l_2048 = run(2048);
    let rel = |a: &[f32], b: &[f32]| {
        let s = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / s
    };
    let r512 = rel(&l_512, &l_full);
    let r2048 = rel(&l_2048, &l_full);
    let argmax = |v: &[f32]| v.iter().enumerate().fold(0usize, |bi, (i, &x)| if x > v[bi] { i } else { bi });
    eprintln!(
        "long parity t={}: full {tf:.1}s, chunk512 {tc:.1}s; rel512 {r512:.2e}, rel2048 {r2048:.2e}; top1 {} {} {}",
        ids.len(),
        argmax(&l_full),
        argmax(&l_512),
        argmax(&l_2048)
    );
    assert!(r512 < 5e-3, "rel512 {r512:.2e}");
    assert!(r2048 < 5e-3, "rel2048 {r2048:.2e}");
    assert_eq!(argmax(&l_full), argmax(&l_512), "top1 full vs chunk512");
    assert_eq!(argmax(&l_full), argmax(&l_2048), "top1 full vs chunk2048");
}
/// Паритет sparse-ветки vs dense на одинаковом входе (short_ru, 28 токенов,
/// visible ≤ causal_limit): QSA-select должен выбрать все блоки, значит
/// sparse-ядро обязано дать те же скрытые/логиты, что dense-ветка.
#[test]
fn qsa_force_sparse_matches_dense_short() {
    let (Ok(np), Ok(op), Ok(_td)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
    ) else {
        eprintln!("QWEN4_* не заданы — пропуск");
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
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some("short_ru"))
        .unwrap();
    let ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");
    let run = |sparse: bool| -> Vec<f32> {
        let mut sess = DevSession::new(&model, &gpu).expect("сессия");
        if sparse {
            sess.set_qsa_force_sparse(true);
        }
        let (logits, _) = sess
            .forward_extract_chunked(&model, &gpu, &ids, &[], 4096)
            .expect("forward");
        logits
    };
    let ld = run(false);
    let ls = run(true);
    let scale = ld.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
    let rel = ls
        .iter()
        .zip(&ld)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max)
        / scale;
    let argmax = |v: &[f32]| v.iter().enumerate().fold(0usize, |bi, (i, &x)| if x > v[bi] { i } else { bi });
    eprintln!("sparse vs dense (t=28): rel {rel:.2e}, top1 {} vs {}", argmax(&ls), argmax(&ld));
    assert!(rel < 5e-3, "sparse vs dense rel {rel:.2e}");
    assert_eq!(argmax(&ls), argmax(&ld));
}

/// Чанковый sparse (chunk=512, force_sparse) vs цельный sparse на 2100 токенах:
/// изолирует чанковый перенос состояний/QSA от разницы веток dense/sparse.
#[test]
fn long_force_sparse_chunked_matches_full() {
    if std::env::var("QWEN4_LONG_PARITY").is_err() {
        eprintln!("QWEN4_LONG_PARITY не задан — пропуск");
        return;
    }
    let (Ok(np), Ok(op), Ok(_td)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
    ) else {
        eprintln!("QWEN4_* не заданы — пропуск");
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
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some("long_8k"))
        .unwrap();
    let mut ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    ids.truncate(
        std::env::var("QWEN4_LONG_PARITY_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(2100usize),
    );
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");
    let run = |chunk: usize, force_sparse: bool| -> Vec<f32> {
        let mut sess = DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32)
            .expect("сессия");
        if force_sparse {
            sess.set_qsa_force_sparse(true);
        }
        let (logits, _) = sess
            .forward_extract_chunked(&model, &gpu, &ids, &[], chunk)
            .expect("forward");
        logits
    };
    let l_full = run(4096, true);
    let l_512 = run(512, true);
    let l_2048 = run(2048, true);
    let rel = |a: &[f32], b: &[f32]| {
        let s = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / s
    };
    let r512 = rel(&l_512, &l_full);
    let r2048 = rel(&l_2048, &l_full);
    eprintln!(
        "force_sparse long chunk parity t={}: rel512 {r512:.2e}, rel2048 {r2048:.2e}",
        ids.len()
    );
    assert!(r512 < 5e-3, "rel512 {r512:.2e}");
    assert!(r2048 < 5e-3, "rel2048 {r2048:.2e}");
}
/// Диагностика ветки QSA: dense vs force_sparse и чанки на длинах из
/// QWEN4_QSA_SCAN (список через запятую; иначе пропуск).
#[test]
fn qsa_branch_debug_scan() {
    let Ok(scan) = std::env::var("QWEN4_QSA_SCAN") else {
        eprintln!("QWEN4_QSA_SCAN не задан — пропуск");
        return;
    };
    let lens: Vec<usize> = scan
        .split(',')
        .filter_map(|x| x.trim().parse().ok())
        .collect();
    let (Ok(np), Ok(op), Ok(_td)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
    ) else {
        eprintln!("QWEN4_* не заданы — пропуск");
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
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some("long_8k"))
        .unwrap();
    let all_ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");
    let rel = |a: &[f32], b: &[f32]| {
        let s = b.iter().fold(0f32, |m, v| m.max(v.abs())).max(1e-30);
        a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max) / s
    };
    for len in lens {
        let ids = &all_ids[..len];
        let run = |chunk: usize, sparse: bool, dense: bool, kv32: bool| -> Vec<f32> {
            let mut sess = if kv32 {
                DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32).unwrap()
            } else {
                DevSession::new(&model, &gpu).unwrap()
            };
            if sparse {
                sess.set_qsa_force_sparse(true);
            }
            if dense {
                sess.set_qsa_force_dense(true);
            }
            let (logits, _) = sess
                .forward_extract_chunked(&model, &gpu, ids, &[], chunk)
                .expect("forward");
            logits
        };
        let l_dense = run(8192, false, true, false);
        let l_dense32 = run(8192, false, true, true);
        let l_sparse = run(8192, true, false, false);
        let l_sparse32 = run(8192, true, false, true);
        let l_dense128 = run(128, false, true, false);
        let l_dense128_rep = run(128, false, true, false);
        let l_sparse128 = run(128, true, false, false);
        let l_sparse32_128 = run(128, true, false, true);
        eprintln!(
            "len={len}: sparse-dense_f16 {:.2e}; sparse32-dense32 {:.2e}; sparse32_128-sparse32 {:.2e}; dense_f16-f32 {:.2e}; dense128-dense {:.2e}; dense128_rep {:.2e}",
            rel(&l_sparse, &l_dense),
            rel(&l_sparse32, &l_dense32),
            rel(&l_sparse32_128, &l_sparse32),
            rel(&l_dense32, &l_dense),
            rel(&l_dense128, &l_dense),
            rel(&l_dense128_rep, &l_dense128),
        );
    }
}

/// Откат состояний после greedy-верификации (KV/QSA/GDN/PLE) == обычному
/// forward принятого префикса: сравнение логитов и следующего шага.
#[test]
fn device_verify_spec_rollback_matches_ar() {
    let (Ok(np), Ok(op), Ok(_td)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
    ) else {
        eprintln!("QWEN4_* не заданы — пропуск");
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
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some("short_ru"))
        .unwrap();
    let ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");
    let taps = [20usize, 24, 28, 32, 36];
    let argmax = |v: &[f32]| v.iter().enumerate().fold(0usize, |bi, (i, &x)| if x > v[bi] { i } else { bi }) as u32;
    // AR-хвост из 7 токенов (F32 KV, чтобы исключить шум квантизации).
    let mut a = DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32).unwrap();
    let mut lg = a.forward(&model, &gpu, &ids).unwrap();
    let mut seq = Vec::new();
    for _ in 0..7 {
        let tok = argmax(&lg);
        seq.push(tok);
        lg = a.forward(&model, &gpu, &[tok]).unwrap();
    }
    eprintln!("AR seq={seq:?}");
    // Полное принятие: черновики = seq[1..6].
    let mut b1 = DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32).unwrap();
    b1.forward_extract_chunked(&model, &gpu, &ids, &taps, 4096).unwrap();
    let out = b1
        .verify_spec_greedy(&model, &gpu, seq[0], &seq[1..6], &taps)
        .unwrap();
    assert_eq!(out.accepted_len, 6);
    assert_eq!(out.n_draft_accepted, 5);
    assert_eq!(out.accepted, seq[..6].to_vec());
    assert_eq!(out.extract.len(), 5);
    assert_eq!(out.extract[0].shape()[0], 6);
    assert_eq!(argmax(&out.logits), seq[6], "полное принятие: следующий токен");
    // Частичный отказ: черновики [seq1, WRONG, seq3, seq4].
    let mut b2 = DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32).unwrap();
    b2.forward_extract_chunked(&model, &gpu, &ids, &taps, 4096).unwrap();
    let wrong = (seq[2] + 1) % cfg.vocab as u32;
    let draft = [seq[1], wrong, seq[3], seq4_check(&seq)];
    let out2 = b2
        .verify_spec_greedy(&model, &gpu, seq[0], &draft, &taps)
        .unwrap();
    assert_eq!(out2.n_draft_accepted, 1);
    assert_eq!(out2.accepted_len, 2);
    assert_eq!(out2.accepted, vec![seq[0], seq[1], seq[2]]);
    assert_eq!(argmax(&out2.logits), seq[2], "после отката логиты = AR на [seq0,seq1]");
    // Продолжение после отката: добавить пересэмпл seq2 и сверить следующий токен.
    let lg2 = b2.forward(&model, &gpu, &[seq[2]]).unwrap();
    assert_eq!(argmax(&lg2), seq[3], "состояния после отката == AR");
    // Отказ на первом черновике (accepted_len=1).
    let mut b3 = DevSession::new_with_kv(&model, &gpu, KvFormat::F32, KvFormat::F32).unwrap();
    b3.forward_extract_chunked(&model, &gpu, &ids, &taps, 4096).unwrap();
    let wrong0 = (seq[1] + 1) % cfg.vocab as u32;
    let out3 = b3
        .verify_spec_greedy(&model, &gpu, seq[0], &[wrong0, seq[2], seq[3]], &taps)
        .unwrap();
    assert_eq!(out3.accepted_len, 1);
    assert_eq!(out3.n_draft_accepted, 0);
    assert_eq!(out3.accepted, vec![seq[0], seq[1]]);
    assert_eq!(argmax(&out3.logits), seq[1]);
    let lg3 = b3.forward(&model, &gpu, &[seq[1]]).unwrap();
    assert_eq!(argmax(&lg3), seq[2], "откат к accepted_len=1 == AR");
    eprintln!("verify_spec rollback: full/partial/first-reject OK");
}

fn seq4_check(seq: &[u32]) -> u32 {
    seq[4]
}
