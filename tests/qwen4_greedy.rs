//! Greedy-генерация Qwen4-35B-A3B на device-сессии (KV f16 + GDN/PLE
//! состояния) против оракула vLLM: посимвольное совпадение токенов (M2.6c).
//!
//! Гейты: QWEN4_NINFER, QWEN4_ORACLE, QWEN4_TOKENIZER; QWEN4_CASES —
//! список id кейсов через запятую (по умолчанию все короткие: ≤ 2051
//! токенов, пока QSA-маска не реализована ядром). QWEN4_KV_F32=1 — A/B
//! с f32 KV вместо f16.
//!
//! ⚠️ Оракул снят с vLLM-сервера, который НЕДЕТЕРМИНИРОВАН на близких
//! вероятностях: одинаковые запросы (temperature=0) дают разные жадные
//! продолжения и разные top_logprobs (проверено на этом же образе/флаге:
//! reasoning_math 4 запроса → 4 разных первых токена). Поэтому строгое
//! байт-в-байт равенство оракулу на таких позициях недостижимо ни для одного
//! движка (и сам оракул воспроизводится не всегда). Тест по умолчанию —
//! диагностический: печатает расхождения и требует их отсутствия только при
//! QWEN4_GREEDY_STRICT=1; на устойчивых промптах (json_task 32/32 и др.)
//! совпадение полное.

#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::Backend;
use rust_inference::cuda::CudaBackend;
use rust_inference::dtype::KvFormat;
use rust_inference::ninfer::Ninfer;
use rust_inference::qwen4::Qwen4Config;
use rust_inference::qwen4_device_real::load_real;
use rust_inference::qwen4_session::DevSession;
use rust_inference::tokenizer_qwen4::Tiktoken;

#[test]
fn greedy_short_cases_match_oracle() {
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
    let cases_env = std::env::var("QWEN4_CASES").unwrap_or_else(|_| {
        "short_ru,short_en,reasoning_math,no_think,json_task,tool_call,copy_quote".to_string()
    });
    let want_cases: Vec<&str> = cases_env.split(',').map(|s| s.trim()).filter(|s| !s.is_empty()).collect();

    let n = Ninfer::open(std::path::Path::new(&np)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let tok = Tiktoken::from_dir(std::path::Path::new(&td)).expect("токенайзер");
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");

    let t_load = std::time::Instant::now();
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка весов");
    eprintln!(
        "модель загружена за {:.1} с",
        t_load.elapsed().as_secs_f64()
    );

    let (kfmt, vfmt) = if std::env::var("QWEN4_KV_F32").is_ok() {
        (KvFormat::F32, KvFormat::F32)
    } else {
        (KvFormat::F16, KvFormat::F16)
    };
    let mut total_tok = 0usize;
    let mut failed = 0usize;
    let mut t_prefill_all = 0.0f64;
    let mut t_decode_all = 0.0f64;
    let mut n_decode = 0usize;
    for cid in &want_cases {
        let case = doc["cases"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["id"].as_str() == Some(*cid))
            .unwrap_or_else(|| panic!("нет кейса {cid}"));
        let mut ids: Vec<u32> = case["prompt_token_ids"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        if let Ok(ns) = std::env::var("QWEN4_PROMPT_TRUNC") {
            if let Ok(n) = ns.parse::<usize>() {
                ids.truncate(n);
            }
        }
        let want_tokens: Vec<String> = case["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|t| t["token"].as_str().unwrap().to_string())
            .collect();
        let n_gen = want_tokens.len();
        let mut sess = DevSession::new_with_kv(&model, &gpu, kfmt, vfmt).expect("сессия");
        let t0 = std::time::Instant::now();
        let logits = sess.forward(&model, &gpu, &ids).expect("prefill");
        t_prefill_all += t0.elapsed().as_secs_f64();
        let mut got: Vec<u32> = Vec::with_capacity(n_gen);
        let mut first_mismatch: Option<(usize, u32, String, String)> = None;
        let mut cur = logits;
        for step in 0..n_gen {
            let mut best = 0usize;
            for (i, &v) in cur.iter().enumerate() {
                if v > cur[best] {
                    best = i;
                }
            }
            got.push(best as u32);
            let text = tok.decode(&[best as u32]);
            if std::env::var("QWEN4_GREEDY_LOGPROBS").is_ok()
                && (text != want_tokens[step] || std::env::var("QWEN4_GREEDY_TRACE").is_ok())
            {
                let mx = cur.iter().cloned().fold(f32::MIN, f32::max);
                let lse: f32 = cur.iter().map(|&v| (v - mx).exp()).sum::<f32>().ln() + mx;
                let mut top: Vec<(usize, f32)> = cur
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| (i, v))
                    .collect();
                top.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
                let shown: Vec<(String, f32)> = top
                    .iter()
                    .take(5)
                    .map(|&(i, v)| (tok.decode(&[i as u32]), v - lse))
                    .collect();
                eprintln!("  наши top5 на шаге {step}: {shown:?}");
            }
            if text != want_tokens[step] && first_mismatch.is_none() {
                first_mismatch = Some((step, best as u32, text.clone(), want_tokens[step].clone()));
            }
            if step + 1 == n_gen || best as u32 == cfg.eos {
                break;
            }
            let t1 = std::time::Instant::now();
            cur = sess.forward(&model, &gpu, &[best as u32]).expect("decode");
            t_decode_all += t1.elapsed().as_secs_f64();
            n_decode += 1;
        }
        let text: String = got.iter().map(|&id| tok.decode(&[id])).collect();
        match first_mismatch {
            None if got.len() == want_tokens.len() => {
                total_tok += got.len();
                eprintln!(
                    "кейс {cid}: {} токенов совпали (prefill {:.2} с)",
                    got.len(),
                    t0.elapsed().as_secs_f64()
                );
            }
            None => {
                failed += 1;
                eprintln!(
                    "кейс {cid}: РАСХОЖДЕНИЕ длины {} vs {}: {:?}",
                    got.len(),
                    want_tokens.len(),
                    text.chars().take(120).collect::<String>()
                );
            }
            Some((step, id, got_t, want_t)) => {
                failed += 1;
                let want_all: String = want_tokens.iter().cloned().collect();
                eprintln!(
                    "кейс {cid}: РАСХОЖДЕНИЕ на шаге {step}: наш id={id} {got_t:?}, оракул {want_t:?}\n  наш:    {:?}\n  оракул: {:?}",
                    text.chars().take(160).collect::<String>(),
                    want_all.chars().take(160).collect::<String>()
                );
            }
        }
    }
    eprintln!(
        "ИТОГО: совпало {total_tok} токенов, провалено кейсов {failed}; prefill {:.2} с, decode {:.2} с/{n_decode} шагов = {:.1} мс/токен",
        t_prefill_all,
        t_decode_all,
        1e3 * t_decode_all / n_decode.max(1) as f64
    );
    gpu.synchronize().expect("synchronize");
    if std::env::var("QWEN4_GREEDY_STRICT").is_ok() {
        assert_eq!(failed, 0, "расхождений с оракулом: {failed} кейс(ов)");
    }
}
