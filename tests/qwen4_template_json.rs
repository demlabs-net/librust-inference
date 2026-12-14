//! Qwen4 chat_template.jinja vs оракул: рендер сообщений совпадает с HF.
#![cfg(feature = "cpu")]

use rust_inference::chat_template::{Template, TemplateContext};

#[test]
fn qwen4_chat_template_matches_oracle() {
    let (Ok(td), Ok(op)) = (
        std::env::var("QWEN4_TOKENIZER"),
        std::env::var("QWEN4_ORACLE"),
    ) else {
        eprintln!("QWEN4_TOKENIZER/QWEN4_ORACLE не заданы — пропуск");
        return;
    };
    let tpl_path = std::path::Path::new(&td).join("chat_template.jinja");
    let src = std::fs::read_to_string(&tpl_path).expect("chat_template.jinja");
    let tok = rust_inference::tokenizer::Tokenizer::from_hf_json(
        std::path::Path::new(&td),
        Some(248320),
    )
    .expect("tok json");
    let mut special = std::collections::HashMap::new();
    if let Some(id) = tok.bos {
        special.insert("bos_token".into(), tok.decode_piece(id));
    }
    if let Some(id) = tok.eos {
        special.insert("eos_token".into(), tok.decode_piece(id));
    }
    let tpl = Template::compile(&src, special).expect("compile qwen4 template");
    let raw = std::fs::read_to_string(&op).expect("oracle");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let mut checked = 0usize;
    for case in doc["cases"].as_array().unwrap() {
        let Some(rendered) = case["rendered"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let kwargs = case
            .get("chat_template_kwargs")
            .and_then(|v| v.as_object());
        let mut extra = std::collections::HashMap::new();
        let mut enable_thinking = true;
        if let Some(o) = kwargs {
            for (k, v) in o {
                if k == "enable_thinking" {
                    if let Some(b) = v.as_bool() {
                        enable_thinking = b;
                    }
                } else {
                    extra.insert(k.clone(), v.clone());
                }
            }
        }
        // Оракул рендерил шаблон БЕЗ tools (tools уходили только в тело
        // vLLM-запроса) — для сверки rendered tools не задаём.
        let ctx = TemplateContext {
            messages: case["messages"].as_array().unwrap().clone(),
            tools: Vec::new(),
            add_generation_prompt: true,
            enable_thinking,
            extra,
        };
        let got = tpl.render(&ctx).expect("render");
        if got != rendered {
            let first = got
                .bytes()
                .zip(rendered.bytes())
                .position(|(a, b)| a != b)
                .unwrap_or(got.len().min(rendered.len()));
            panic!(
                "case {}: render mismatch at {first}\n got: {:?}\nwant: {:?}",
                case["id"],
                &got[first.saturating_sub(40)..(first + 80).min(got.len())],
                &rendered[first.saturating_sub(40)..(first + 80).min(rendered.len())]
            );
        }
        checked += 1;
    }
    eprintln!("qwen4 template: {checked} кейсов совпали с оракулом");
    assert!(checked >= 5);
}
