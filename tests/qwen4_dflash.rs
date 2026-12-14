//! DFlash2 (Qwen4-35B-A3B-Dflash2) loader + draft on Qwen4 taps.
#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::Backend;
use rust_inference::cuda::CudaBackend;
use rust_inference::dflash::DFlashDrafter;
use rust_inference::ninfer::Ninfer;
use rust_inference::qwen4::Qwen4Config;
use rust_inference::qwen4_device_real::load_real;
use rust_inference::qwen4_session::DevSession;
use rust_inference::spec::Drafter;
use rust_inference::tokenizer_qwen4::Tiktoken;

#[test]
fn dflash2_load_and_draft_short() {
    let (Ok(np), Ok(op), Ok(td), Ok(dp)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
        std::env::var("QWEN4_DFLASH2"),
    ) else {
        eprintln!("QWEN4_NINFER/ORACLE/TOKENIZER/DFLASH2 не заданы — пропуск");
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
    let tok = Tiktoken::from_dir(std::path::Path::new(&td)).expect("токенайзер");
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case_id = std::env::var("QWEN4_CASE").unwrap_or_else(|_| "short_ru".to_string());
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some(case_id.as_str()))
        .expect("кейс");
    let ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    let want: Vec<String> = case["tokens"]
        .as_array()
        .unwrap()
        .iter()
        .map(|t| t["token"].as_str().unwrap().to_string())
        .collect();
    eprintln!("кейс {case_id}: {} токенов, оракул {:?}", ids.len(), want);

    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка Qwen4");
    let dm = rust_inference::dflash::DFlashModel::load_safetensors(
        &gpu,
        std::path::Path::new(&dp),
        cfg.vocab,
    )
    .expect("загрузка DFlash2");
    eprintln!(
        "dflash2: dim={} layers={} extract_layers={:?} block={} mask={} selector={} conv_k={} conv_g={} swa={:?}",
        dm.cfg.dim,
        dm.cfg.n_layers,
        dm.extract_layers,
        dm.block_size,
        dm.mask_token,
        dm.selector.as_ref().map(|s| (s.rank, s.top_k)).map(|v| format!("{v:?}")).unwrap_or("нет".into()),
        dm.conv_kernel,
        dm.conv_group,
        dm.cfg.swa_window,
    );
    // Тапы RadixArk = next_layer_mix: вход внимания слоя target_id+1 (0-based).
    let tap_layers: Vec<usize> = dm.extract_layers.iter().map(|&l| l + 1).collect();
    let mut sess = DevSession::new(&model, &gpu).expect("сессия");
    let (logits, extract) = sess
        .forward_extract_chunked(&model, &gpu, &ids, &tap_layers, 4096)
        .expect("forward_extract");
    assert_eq!(extract.len(), 5);
    let next = logits
        .iter()
        .enumerate()
        .fold(0usize, |bi, (i, &x)| if x > logits[bi] { i } else { bi }) as u32;
    eprintln!(
        "target next={next} {:?} (want {:?})",
        tok.decode(&[next]),
        want.first()
    );
    let mut drafter = DFlashDrafter::new(dm, model.embed.clone(), model.lm_head.clone());
    drafter
        .after_extract(&gpu, &extract, ids.len(), ids.len())
        .expect("after_extract");
    let mut hist = ids.clone();
    hist.push(next);
    let t0 = std::time::Instant::now();
    let (draft, _probs) = drafter.draft(&gpu, &hist, 7);
    let dt = t0.elapsed().as_secs_f64();
    // Повтор с чистых кэшей драфтера (тёплые ядра + host-кэш кодбуков).
    drafter.reset();
    drafter
        .after_extract(&gpu, &extract, ids.len(), ids.len())
        .expect("after_extract 2");
    let t1 = std::time::Instant::now();
    let (draft2, _) = drafter.draft(&gpu, &hist, 7);
    let dt2 = t1.elapsed().as_secs_f64();
    assert_eq!(draft, draft2, "повторный draft детерминирован");
    let texts: Vec<String> = draft.iter().map(|&t| tok.decode(&[t])).collect();
    eprintln!(
        "draft (7) за {:.2} с (повтор {:.2} с): ids={:?} text={:?}\n  want[1..]={:?}",
        dt,
        dt2,
        draft,
        texts,
        want.iter().skip(1).take(7).cloned().collect::<Vec<_>>()
    );
    let mut ok = 0usize;
    for (a, b) in texts.iter().zip(want.iter().skip(1)) {
        if a == b {
            ok += 1;
        } else {
            break;
        }
    }
    eprintln!("приёмка префикса драфта: {ok}/7");
    assert!(ok >= 2, "DFlash2 драфт не совпал с оракулом: {texts:?} vs {want:?}");
}

/// Полный greedy-спек-цикл с DFlash2 на Qwen4: сверка с AR (лосслессность),
/// приёмка и тайминги (draft/verify).
#[test]
fn dflash2_spec_greedy_short_matches_ar() {
    let (Ok(np), Ok(op), Ok(td), Ok(dp)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
        std::env::var("QWEN4_DFLASH2"),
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
    let tok = Tiktoken::from_dir(std::path::Path::new(&td)).expect("токенайзер");
    let raw = std::fs::read_to_string(&op).expect("oracle.json");
    let doc: serde_json::Value = serde_json::from_str(&raw).expect("json");
    let case_id = std::env::var("QWEN4_CASE").unwrap_or_else(|_| "short_ru".to_string());
    let case = doc["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|c| c["id"].as_str() == Some(case_id.as_str()))
        .unwrap();
    let mut ids: Vec<u32> = case["prompt_token_ids"]
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_u64().unwrap() as u32)
        .collect();
    if let Ok(ns) = std::env::var("QWEN4_DFLASH_PROMPT_TRUNC") {
        if let Ok(k) = ns.parse::<usize>() {
            ids.truncate(k);
        }
    }
    let model = load_real(&n, cfg.clone(), &gpu).expect("загрузка Qwen4");
    let dm = rust_inference::dflash::DFlashModel::load_safetensors(
        &gpu,
        std::path::Path::new(&dp),
        cfg.vocab,
    )
    .expect("загрузка DFlash2");
    let tap_layers: Vec<usize> = dm.extract_layers.iter().map(|&l| l + 1).collect();
    let argmax = |v: &[f32]| -> u32 {
        v.iter()
            .enumerate()
            .fold(0usize, |bi, (i, &x)| if x > v[bi] { i } else { bi }) as u32
    };
    let n_gen = std::env::var("QWEN4_DFLASH_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24usize);

    // AR-эталон (F16 KV как в спеке).
    let t_ar = std::time::Instant::now();
    let mut ar = DevSession::new(&model, &gpu).expect("сессия AR");
    let mut lg = ar.forward(&model, &gpu, &ids).expect("prefill AR");
    let mut want = Vec::new();
    for _ in 0..n_gen {
        let t = argmax(&lg);
        want.push(t);
        if want.len() == n_gen {
            break;
        }
        lg = ar.forward(&model, &gpu, &[t]).expect("AR decode");
    }
    let ar_dt = t_ar.elapsed().as_secs_f64();
    eprintln!("AR {n_gen} токенов за {ar_dt:.2} с ({:.1} мс/ток)", ar_dt * 1e3 / n_gen as f64);

    // Спек-цикл DFlash2.
    let t_all = std::time::Instant::now();
    let mut sess = DevSession::new(&model, &gpu).expect("сессия spec");
    let (lg0, extract) = sess
        .forward_extract_chunked(&model, &gpu, &ids, &tap_layers, 4096)
        .expect("prefill spec");
    let t_pf = t_all.elapsed().as_secs_f64();
    let mut drafter = DFlashDrafter::new(dm, model.embed.clone(), model.lm_head.clone());
    drafter
        .after_extract(&gpu, &extract, ids.len(), ids.len())
        .expect("after_extract prefill");
    let mut history = ids.clone();
    let mut out_tokens: Vec<u32> = Vec::new();
    let mut next = argmax(&lg0);
    let mut draft_time = 0.0f64;
    let mut verify_time = 0.0f64;
    let mut n_drafts = 0usize;
    let mut n_verified_acc = 0usize;
    let mut n_steps = 0usize;
    loop {
        out_tokens.push(next);
        history.push(next);
        if out_tokens.len() >= n_gen {
            break;
        }
        let t0 = std::time::Instant::now();
        let (draft, _probs) = drafter.draft(&gpu, &history, 7);
        draft_time += t0.elapsed().as_secs_f64();
        if draft.is_empty() {
            let lg = sess.forward(&model, &gpu, &[next]).expect("decode fallback");
            next = argmax(&lg);
            continue;
        }
        let t1 = std::time::Instant::now();
        let out = sess
            .verify_spec_greedy(&model, &gpu, next, &draft, &tap_layers)
            .expect("verify_spec_greedy");
        verify_time += t1.elapsed().as_secs_f64();
        n_steps += 1;
        n_drafts += draft.len();
        n_verified_acc += out.n_draft_accepted;
        let n_ok = out.accepted_len;
        for &t in &out.accepted[1..n_ok] {
            if out_tokens.len() >= n_gen {
                break;
            }
            out_tokens.push(t);
            history.push(t);
        }
        if out_tokens.len() >= n_gen {
            break;
        }
        drafter
            .after_extract(&gpu, &out.extract, sess.pos, n_ok)
            .expect("after_extract window");
        if n_ok < out.accepted.len() {
            next = *out.accepted.last().unwrap();
        } else {
            next = argmax(&out.logits);
        }
    }
    let spec_dt = t_all.elapsed().as_secs_f64();
    let text: String = out_tokens.iter().map(|&t| tok.decode(&[t])).collect();
    let match_prefix = out_tokens.iter().zip(&want).take_while(|(a, b)| a == b).count();
    eprintln!(
        "SPEC {n_gen} токенов за {spec_dt:.2} с (prefill {t_pf:.2}); шагов {n_steps}, принято {n_verified_acc}/{n_drafts} (avg {:.2})",
        n_verified_acc as f64 / n_steps.max(1) as f64
    );
    eprintln!(
        "  времени: draft {:.1} мс/шаг, verify {:.1} мс/шаг; {:.1} мс/ток",
        draft_time * 1e3 / n_steps.max(1) as f64,
        verify_time * 1e3 / n_steps.max(1) as f64,
        (spec_dt - t_pf) * 1e3 / (n_gen.saturating_sub(1)).max(1) as f64
    );
    assert_eq!(out_tokens.len(), n_gen, "длина spec");
    eprintln!("  spec: {:?}\n  ar:   {:?}\n  match prefix {match_prefix}/{n_gen}, text={text:?}", out_tokens, want);
    assert_eq!(match_prefix, n_gen, "спек-вывод != AR (лосслессность)");
}

/// Qwen4Llm (CausalLm) + общий драйвер спека: prefill_extract_last / decode_spec
/// с DFlash2-драфтером; greedy-вывод совпадает с AR на том же Qwen4Llm.
#[test]
fn qwen4_llm_dflash_decode_spec_matches_ar() {
    let (Ok(np), Ok(op), Ok(_td), Ok(dp)) = (
        std::env::var("QWEN4_NINFER"),
        std::env::var("QWEN4_ORACLE"),
        std::env::var("QWEN4_TOKENIZER"),
        std::env::var("QWEN4_DFLASH2"),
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
    use rust_inference::inference::generate::CausalLm;
    use rust_inference::qwen4_llm::Qwen4Llm;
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
    let mut model = Qwen4Llm::load_ninfer(std::path::Path::new(&np), &gpu).expect("qwen4 llm");
    let mut drafter = model
        .make_dflash_drafter(&gpu, std::path::Path::new(&dp))
        .expect("dflash drafter");
    let n_gen = std::env::var("QWEN4_DFLASH_GEN")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(24usize);
    let layers = drafter.target_layers().to_vec();
    let argmax_t = |t: &rust_inference::backend::Tensor| -> u32 {
        gpu.argmax_rows(t, None).unwrap().0[0]
    };
    let sp = rust_inference::inference::sampling::SamplingParams {
        temperature: 0.0,
        top_p: 1.0,
        top_k: 0,
        repetition_penalty: 1.0,
        seed: None,
        min_p: 0.0,
    };
    drafter.reset();
    let (lg, extract) = model
        .prefill_extract_last(&gpu, &ids, &layers)
        .expect("prefill_extract_last");
    drafter
        .after_extract(&gpu, &extract, ids.len(), ids.len())
        .expect("after_extract prefill");
    let mut history = ids.clone();
    let mut spec_out = Vec::with_capacity(n_gen);
    let mut next = argmax_t(&lg);
    let mut rng = None;
    let mut steps = 0usize;
    let mut acc_drafts = 0usize;
    loop {
        spec_out.push(next);
        history.push(next);
        if spec_out.len() >= n_gen {
            break;
        }
        let (draft, probs) = drafter.draft(&gpu, &history, 7);
        if draft.is_empty() {
            let lg = model.decode(&gpu, next).expect("decode fallback");
            next = argmax_t(&lg);
            continue;
        }
        let out = model
            .decode_spec(
                &gpu,
                next,
                &draft,
                &probs,
                &mut rng,
                &layers,
                true,
                &history,
                &sp,
            )
            .expect("decode_spec");
        steps += 1;
        acc_drafts += out.n_draft_accepted;
        let n_ok = out.n_draft_accepted + 1;
        for &t in &out.accepted[1..n_ok] {
            if spec_out.len() >= n_gen {
                break;
            }
            spec_out.push(t);
            history.push(t);
        }
        if spec_out.len() >= n_gen {
            break;
        }
        drafter
            .after_extract(&gpu, &out.extract, model.context_len(), n_ok)
            .expect("after_extract window");
        if n_ok < out.accepted.len() {
            next = *out.accepted.last().unwrap();
        } else {
            next = argmax_t(&out.logits);
        }
    }
    model.reset_cache(&gpu).expect("reset_cache");
    let lg = model.prefill_last(&gpu, &ids).expect("prefill_last AR");
    let mut ar_out = Vec::with_capacity(n_gen);
    let mut next = argmax_t(&lg);
    loop {
        ar_out.push(next);
        if ar_out.len() >= n_gen {
            break;
        }
        let lg = model.decode(&gpu, next).expect("decode AR");
        next = argmax_t(&lg);
    }
    assert_eq!(spec_out.len(), n_gen);
    assert_eq!(ar_out.len(), n_gen);
    eprintln!(
        "Qwen4Llm spec: {} токенов, шагов {steps}, принято {acc_drafts} (avg {:.2})",
        spec_out.len(),
        acc_drafts as f64 / steps.max(1) as f64
    );
    assert_eq!(spec_out, ar_out, "Qwen4Llm spec != AR");
}
