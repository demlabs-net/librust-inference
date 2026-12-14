//! HF tokenizer.json загрузчик vs оракул: encode(rendered) == prompt_token_ids.
#![cfg(feature = "cpu")]

use rust_inference::tokenizer::Tokenizer;

#[test]
fn hf_tokenizer_json_matches_oracle_prompt_ids() {
    let (Ok(td), Ok(op)) = (
        std::env::var("QWEN4_TOKENIZER"),
        std::env::var("QWEN4_ORACLE"),
    ) else {
        eprintln!("QWEN4_TOKENIZER/QWEN4_ORACLE не заданы — пропуск");
        return;
    };
    let tok = Tokenizer::from_hf_json(std::path::Path::new(&td), Some(248320)).expect("tok json");
    let raw = std::fs::read_to_string(&op).expect("oracle");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let mut checked = 0usize;
    for case in doc["cases"].as_array().unwrap() {
        let Some(rendered) = case["rendered"].as_str() else {
            continue;
        };
        let want: Vec<u32> = case["prompt_token_ids"]
            .as_array()
            .unwrap()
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
                "case {}: encode mismatch at {first}: got {:?} want {:?}",
                case["id"],
                &got[first.saturating_sub(3)..(first + 5).min(got.len())],
                &want[first.saturating_sub(3)..(first + 5).min(want.len())]
            );
        }
        // decode prompt (без последнего genprompt?) должен вернуть rendered
        let back = tok.decode(&want);
        assert_eq!(back, rendered, "decode mismatch case {}", case["id"]);
        checked += 1;
    }
    eprintln!("tokenizer.json: {checked} кейсов совпали с оракулом");
    assert!(checked >= 5);
    assert!(tok.is_eog(248046), "<|im_end|> EOG");
    assert!(tok.is_eog(248044), "<|endoftext|> EOG");
    assert_eq!(tok.vocab_size(), 248320);
}
