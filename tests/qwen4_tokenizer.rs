//! Golden токенайзера Qwen4 против оракула референсного сервера (M2.2).
//!
//! Оракул (`oracle.json`) содержит `rendered` (выход HF `apply_chat_template`)
//! и `prompt_token_ids` (id HF-токенайзера по этому тексту). Наш tiktoken-BPE
//! обязан дать те же id байт-в-байт: это проверяет и пре-токенизатор
//! (qwen35-паттерн), и ранги, и партицию спец-токенов.
//!
//!   QWEN4_TOKENIZER=<.../ninfer/tokenizer> \
//!   QWEN4_ORACLE=<.../tests/data/qwen4/oracle.json> \
//!     cargo test --test qwen4_tokenizer -- --nocapture

use std::path::Path;

use rust_inference::tokenizer_qwen4::Tiktoken;

#[test]
fn encode_matches_oracle_token_ids() {
    let (Ok(tok_dir), Ok(oracle_path)) = (
        std::env::var("QWEN4_TOKENIZER"),
        std::env::var("QWEN4_ORACLE"),
    ) else {
        eprintln!("QWEN4_TOKENIZER/QWEN4_ORACLE не заданы — пропуск");
        return;
    };
    let tok = Tiktoken::from_dir(Path::new(&tok_dir)).expect("токенайзер");
    eprintln!("tiktoken: {} кусков", tok.vocab_size());
    let raw = std::fs::read_to_string(&oracle_path).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let cases = doc["cases"].as_array().expect("cases");

    let mut checked = 0usize;
    for case in cases {
        let Some(rendered) = case["rendered"].as_str() else {
            continue; // длинные кейсы: рендер не сохранён (только sha)
        };
        let want: Vec<u32> = case["prompt_token_ids"]
            .as_array()
            .expect("prompt_token_ids")
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let got = tok.encode(rendered);
        if got != want {
            let first = got
                .iter()
                .zip(&want)
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(want.len()));
            panic!(
                "{}: разошлись на токене {first}: got {:?} want {:?} (длины {} vs {})",
                case["id"].as_str().unwrap_or("?"),
                &got[first.saturating_sub(3)..(first + 3).min(got.len())],
                &want[first.saturating_sub(3)..(first + 3).min(want.len())],
                got.len(),
                want.len()
            );
        }
        // Декод рендера должен вернуть тот же текст (спец-токены — своим текстом).
        assert_eq!(tok.decode(&want), rendered, "{}: decode", case["id"].as_str().unwrap_or("?"));
        checked += 1;
        eprintln!(
            "{}: {} токенов — совпало",
            case["id"].as_str().unwrap_or("?"),
            want.len()
        );
    }
    assert!(checked >= 8, "проверено только {checked} кейсов");
}

#[test]
fn roundtrip_special_tokens() {
    let Ok(tok_dir) = std::env::var("QWEN4_TOKENIZER") else {
        eprintln!("QWEN4_TOKENIZER не задан — пропуск");
        return;
    };
    let tok = Tiktoken::from_dir(Path::new(&tok_dir)).expect("токенайзер");
    let text = "<|im_start|>user\nПривет, мир!<|im_end|>\n";
    let ids = tok.encode(text);
    assert_eq!(tok.decode(&ids), text, "спец-токены и текст не восстановились");
    assert!(ids.contains(&248045), "нет <|im_start|>");
    assert!(ids.contains(&248046), "нет <|im_end|>");
    eprintln!("special roundtrip ok: {} токенов", ids.len());
}
