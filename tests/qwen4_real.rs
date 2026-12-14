//! Первый настоящий токен: хостовый forward на реальных весах из NINFER
//! против оракула vLLM (M2.6a).
//!
//! Гейты: QWEN4_NINFER (артефакт 43.64 ГиБ), QWEN4_ORACLE (oracle.json),
//! QWEN4_TOKENIZER (сайдкар), QWEN4_CASE (по умолчанию short_ru).
//! Берём prompt_token_ids из оракула (id HF-токенайзера), считаем логиты
//! последней позиции, декодируем argmax и сверяем с первым жадным токеном
//! оракула; печатаем топ-5 обеих сторон.

use rust_inference::ninfer::Ninfer;
use rust_inference::qwen4::Qwen4Config;
use rust_inference::qwen4_real::RealQwen4;
use rust_inference::tokenizer_qwen4::Tiktoken;

#[test]
fn real_forward_first_token_matches_oracle() {
    let (Ok(np), Ok(op), Ok(td)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
    ) else {
        eprintln!("QWEN4_NINFER/QWEN4_ORACLE/QWEN4_TOKENIZER не заданы — пропуск");
        return;
    };
    let case_id = std::env::var("QWEN4_CASE").unwrap_or_else(|_| "short_ru".to_string());
    let n = Ninfer::open(std::path::Path::new(&np)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let m = RealQwen4::new(&n, cfg).expect("провайдер весов");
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

    let started = std::time::Instant::now();
    let logits = m.forward_last(&ids).expect("forward");
    eprintln!(
        "логиты посчитаны за {:.1} с ({} значений)",
        started.elapsed().as_secs_f64(),
        logits.len()
    );

    let mut order: Vec<usize> = (0..logits.len()).collect();
    order.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]).then(a.cmp(&b)));
    let top: Vec<(u32, f32)> = order.iter().take(5).map(|&i| (i as u32, logits[i])).collect();
    let ours: Vec<(String, f32)> = top
        .iter()
        .map(|&(id, lp)| (tok.decode(&[id]), lp))
        .collect();
    eprintln!("наш топ-5:");
    for (txt, lp) in &ours {
        eprintln!("  {lp:12.4}  {txt:?}");
    }
    let first = &case["tokens"][0];
    eprintln!(
        "оракул первый токен: {:?} (logprob {})",
        first["token"].as_str().unwrap_or("?"),
        first["logprob"].as_f64().unwrap_or(f64::NAN)
    );
    let top_oracle: Vec<String> = first["top_logprobs"]
        .as_array()
        .map(|a| {
            a.iter()
                .map(|t| t["token"].as_str().unwrap_or("?").to_string())
                .collect()
        })
        .unwrap_or_default();
    eprintln!("оракул топ-5: {top_oracle:?}");

    let our_first = tok.decode(&[top[0].0]);
    assert_eq!(
        our_first,
        first["token"].as_str().unwrap(),
        "первый жадный токен разошёлся"
    );
}
