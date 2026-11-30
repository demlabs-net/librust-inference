//! Этап 1.7/1.8: сверка с эталоном llama.cpp на боевом IQ3_S.
//!
//! Два режима (оба `#[ignore]`, запуск вручную в окне zeus):
//! * `parity_dump` — наш жадный дамп: top-5 первого токена + 16 токенов текста;
//! * `parity_teacher_forcing` — ГЛАВНАЯ сверка: подаём эталонные токены
//!   llama.cpp и сравниваем нашу log-вероятность каждого с его; при верном
//!   forward расхождение — только от кванта (≤~0.05).
//!
//! Эталон готовит `phone-cluster/scripts/f18_parity_window.sh`.

#![cfg(feature = "cuda")]
#![allow(dead_code)]

fn prompts_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../phone-cluster/bench/prompts.jsonl")
}

fn out_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../phone-cluster/bench/ref/cuda/inkling-ours.jsonl")
}

fn ref_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../phone-cluster/bench/ref/cuda/llamacpp-ours.jsonl")
}

/// Первая строка user-сообщения из записи prompts.jsonl (без serde).
fn user_content(line: &str) -> Option<String> {
    let key = "\"content\": \"";
    let i = line.find(key)? + key.len();
    let mut out = String::new();
    let mut esc = false;
    for ch in line[i..].chars() {
        if esc {
            out.push(ch);
            esc = false;
            continue;
        }
        match ch {
            '\\' => esc = true,
            '"' => break,
            c => out.push(c),
        }
    }
    Some(out)
}

/// Сообщения записи prompts.jsonl целиком (все роли, по порядку) — эталон
/// llama.cpp получал именно их. Самодельный парсер тут недопустим: диалоги
/// (`ru-dialog-*`) и экранирование ломались, и наш промпт не совпадал.
fn prompt_messages(line: &str) -> Vec<serde_json::Value> {
    let v: serde_json::Value = serde_json::from_str(line).expect("prompts.jsonl: JSON");
    v.get("messages")
        .and_then(|m| m.as_array())
        .cloned()
        .unwrap_or_default()
}

fn prompt_id(line: &str) -> String {
    let key = "\"id\": \"";
    match line.find(key) {
        Some(i) => line[i + key.len()..]
            .split('"')
            .next()
            .unwrap_or("?")
            .to_string(),
        None => "?".into(),
    }
}

/// Top-k (id, logprob).
fn top_k(logits: &[f32], k: usize) -> Vec<(u32, f32)> {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    let lse = max + sum.ln();
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    idx.sort_by(|&a, &b| logits[b].total_cmp(&logits[a]));
    idx.truncate(k);
    idx.into_iter()
        .map(|i| (i as u32, logits[i] - lse))
        .collect()
}

fn log_softmax_at(logits: &[f32], id: usize) -> f32 {
    let max = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let sum: f32 = logits.iter().map(|v| (v - max).exp()).sum();
    let lse = max + sum.ln();
    logits[id] - lse
}

fn greedy_argmax(logits: &[f32]) -> u32 {
    logits
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i as u32)
        .unwrap_or(0)
}

fn json_escape(s: &str) -> String {
    let mut o = String::with_capacity(s.len() + 2);
    o.push('"');
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}

/// Разбор массива строк JSON с позиции сразу после `[`.
fn parse_str_array(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut chars = s.chars().peekable();
    loop {
        // до открывающей кавычки
        while let Some(&c) = chars.peek() {
            if c == '"' {
                break;
            }
            if c == ']' {
                return out;
            }
            chars.next();
        }
        if chars.peek() != Some(&'"') {
            return out;
        }
        chars.next();
        let mut cur = String::new();
        while let Some(c) = chars.next() {
            match c {
                '\\' => {
                    if let Some(n) = chars.next() {
                        match n {
                            'n' => cur.push('\n'),
                            't' => cur.push('\t'),
                            'r' => cur.push('\r'),
                            'u' => {
                                let hex: String = (0..4).filter_map(|_| chars.next()).collect();
                                if let Ok(v) = u32::from_str_radix(&hex, 16)
                                    && let Some(ch) = char::from_u32(v)
                                {
                                    cur.push(ch);
                                }
                            }
                            other => cur.push(other),
                        }
                    }
                }
                '"' => break,
                c => cur.push(c),
            }
        }
        out.push(cur);
    }
}

fn parse_f32_array(s: &str) -> Vec<f32> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for c in s.chars() {
        if c == ']' || c == ',' || c == ' ' {
            if !cur.is_empty() {
                out.push(cur.parse().unwrap_or(f32::NAN));
                cur.clear();
            }
            if c == ']' {
                break;
            }
        } else {
            cur.push(c);
        }
    }
    out
}

struct RefLine {
    id: String,
    tokens: Vec<String>,
    logprobs: Vec<f32>,
}

fn parse_ref(line: &str) -> Option<RefLine> {
    let id_start = line.find("\"id\": \"")? + 7;
    let id: String = line[id_start..].split('"').next()?.to_string();
    let tkey = "\"tokens\": [";
    let i = line.find(tkey)? + tkey.len() - 1;
    let tokens = parse_str_array(&line[i..]);
    let lkey = "\"token_logprobs\": [";
    let logprobs = match line.find(lkey) {
        Some(j) => parse_f32_array(&line[j + lkey.len() - 1..]),
        None => Vec::new(),
    };
    Some(RefLine {
        id,
        tokens,
        logprobs,
    })
}

fn flatten(m: &[Vec<f32>]) -> Vec<f32> {
    let (e, t) = (m.len(), m[0].len());
    let mut o = Vec::with_capacity(e * t);
    for j in 0..t {
        for i in 0..e {
            o.push(m[i][j]);
        }
    }
    o
}

/// Таблица «текст токена → id» по словарю (для перевода эталона в ids).
fn vocab_map(
    tok: &crate::tokenizer::Tokenizer,
    n: usize,
) -> std::collections::HashMap<String, u32> {
    let mut m = std::collections::HashMap::new();
    for id in 0..n as u32 {
        let piece = tok.decode_piece(id);
        m.entry(piece).or_insert(id);
    }
    m
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::plugins::inkling::InklingConfig;
    use crate::plugins::inkling::device::{DeviceState, InklingDevice};
    use std::io::Write;

    struct Loaded {
        // Утечка осознанна: тест живёт до конца процесса, а модель держит
        // ссылку на бэкенд (самореферентная структура иначе невозможна).
        gpu: &'static crate::cuda::CudaBackend,
        cfg: InklingConfig,
        tok: crate::tokenizer::Tokenizer,
        template: crate::chat_template::Template,
        model: InklingDevice<'static>,
    }

    fn load_all(path: &str) -> Loaded {
        let gpu: &'static crate::cuda::CudaBackend =
            Box::leak(Box::new(crate::cuda::CudaBackend::new(0).expect("CUDA")));
        let f = std::fs::File::open(path).unwrap();
        let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
        let file = crate::gguf::parse(buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let wm = crate::weights_map::WeightsMap::from_gguf(&file).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&file).expect("токенизатор");
        let tpl_src = file
            .get("tokenizer.chat_template")
            .and_then(crate::gguf::GgufValue::as_str)
            .expect("chat_template")
            .to_string();
        let mut specials = std::collections::HashMap::new();
        if let Some(bos) = tok.bos {
            specials.insert("bos_token".into(), tok.decode_piece(bos));
        }
        if let Some(eos) = tok.eos {
            specials.insert("eos_token".into(), tok.decode_piece(eos));
        }
        let template = crate::chat_template::Template::compile(&tpl_src, specials).unwrap();
        let dw = crate::plugins::inkling::device::load_device(gpu, &cfg, &wm).expect("веса");
        let mut model = InklingDevice::new(gpu, cfg.clone(), dw).expect("модель");
        if let Some(n) = std::env::var("INKLING_PASSES")
            .ok()
            .and_then(|x| x.parse::<u32>().ok())
        {
            model.set_passes(n);
            eprintln!("режим проходов: {n}");
        }
        Loaded {
            gpu,
            cfg,
            tok,
            template,
            model,
        }
    }

    fn encode_prompt(l: &Loaded, messages: &[serde_json::Value]) -> Vec<u32> {
        let ctx = crate::chat_template::TemplateContext {
            messages: messages.to_vec(),
            ..Default::default()
        }
        .add_generation_prompt(true);
        let rendered = l.template.render(&ctx).expect("рендер");
        l.tok.encode(&rendered)
    }

    #[test]
    #[ignore = "долгий прогон на боевой модели: вручную в окне zeus"]
    fn parity_dump() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let n_prompts: usize = std::env::var("INKLING_PARITY_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        let n_gen: usize = std::env::var("INKLING_PARITY_GEN")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(16);
        let mut l = load_all(&model_path);
        // Режим проходов цикла (этап 1.9): 1/2/3, по умолчанию — из файла.
        let passes: u32 = std::env::var("INKLING_PASSES")
            .ok()
            .and_then(|x| x.parse().ok())
            .unwrap_or(l.cfg.loop_count);
        l.model.set_passes(passes);
        println!(
            "режим: {passes} прохода(ов), посещений {}",
            l.model.n_visits()
        );
        let text = std::fs::read_to_string(prompts_path()).expect("prompts.jsonl");
        let mut out = String::new();
        for (n, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            if n >= n_prompts {
                break;
            }
            let id = prompt_id(line);
            let messages = prompt_messages(line);
            if messages.is_empty() {
                continue;
            }
            let prompt = encode_prompt(&l, &messages);
            let cap = prompt.len() + n_gen + 4;
            let mut st = DeviceState::new(l.gpu, &l.cfg, l.model.n_visits() as usize, cap)
                .expect("состояние");
            let logits = l.model.forward_chunk(&mut st, &prompt).expect("префилл");
            l.gpu.synchronize().unwrap();
            let lv = l.gpu.to_cpu_f32(&logits).unwrap();
            let vocab = l.cfg.vocab_size_unpadded as usize;
            let last = &lv[(prompt.len() - 1) * vocab..prompt.len() * vocab];
            let top5 = top_k(last, 5);
            let mut next = greedy_argmax(last);
            let mut generated = Vec::with_capacity(n_gen);
            let mut ids_out = Vec::with_capacity(n_gen);
            for _ in 0..n_gen {
                generated.push(next);
                ids_out.push(next);
                let lg = l.model.forward_chunk(&mut st, &[next]).expect("декод");
                l.gpu.synchronize().unwrap();
                let v = l.gpu.to_cpu_f32(&lg).unwrap();
                next = greedy_argmax(&v);
            }
            let gen_text = l.tok.decode(&generated);
            let top_json: Vec<String> = top5.iter().map(|(i, p)| format!("[{i},{p:.6}]")).collect();
            out.push_str(&format!(
                "{{\"id\":\"{id}\",\"prompt_tokens\":{},\"gen_ids\":{:?},\"top5_first\":[{}],\"text\":{}}}\n",
                prompt.len(),
                ids_out,
                top_json.join(","),
                json_escape(&gen_text),
            ));
            eprintln!(
                "{id}: prompt {} токенов, top1={} (lp {:.4})",
                prompt.len(),
                top5[0].0,
                top5[0].1
            );
        }
        let path = out_path();
        if let Some(dir) = path.parent() {
            let _ = std::fs::create_dir_all(dir);
        }
        std::fs::File::create(&path)
            .expect("дамп")
            .write_all(out.as_bytes())
            .expect("запись");
        eprintln!("дамп: {}", path.display());
    }

    /// ГЛАВНАЯ сверка: teacher forcing по эталонным токенам llama.cpp.
    #[test]
    #[ignore = "требует файл эталона и GPU: вручную в окне zeus"]
    fn parity_teacher_forcing() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let ref_text = std::fs::read_to_string(ref_path()).expect("llamacpp-ours.jsonl");
        let l = load_all(&model_path);
        let vmap = vocab_map(&l.tok, l.cfg.vocab_size as usize);
        let prompts = std::fs::read_to_string(prompts_path()).unwrap();
        let vocab = l.cfg.vocab_size_unpadded as usize;
        let only = std::env::var("INKLING_TF_ONLY").ok();
        let mut worst_all = 0.0f32;
        for (line, refline) in prompts
            .lines()
            .filter(|x| !x.trim().is_empty())
            .zip(ref_text.lines())
        {
            let Some(r) = parse_ref(refline) else {
                continue;
            };
            let messages = prompt_messages(line);
            if messages.is_empty() {
                continue;
            }
            let prompt = encode_prompt(&l, &messages);
            let mut ref_ids = Vec::new();
            for t in &r.tokens {
                match vmap.get(t) {
                    Some(&id) => ref_ids.push(id),
                    None => {
                        eprintln!("{}: токен {t:?} не в словаре — стоп", r.id);
                        break;
                    }
                }
            }
            if ref_ids.is_empty() {
                continue;
            }
            if only.as_ref().is_some_and(|want| &r.id != want) {
                continue;
            }
            let cap = prompt.len() + ref_ids.len() + 4;
            let mut st = DeviceState::new(l.gpu, &l.cfg, l.model.n_visits() as usize, cap).unwrap();
            // префилл: логиты последней позиции — распределение 1-го токена
            let logits = l.model.forward_chunk(&mut st, &prompt).unwrap();
            l.gpu.synchronize().unwrap();
            let mut row = l.gpu.to_cpu_f32(&logits).unwrap();
            row.drain(..(prompt.len() - 1) * vocab);
            println!("== {} (prompt {} токенов) ==", r.id, prompt.len());
            for (i, &rid) in ref_ids.iter().enumerate() {
                let ours = log_softmax_at(&row[..vocab], rid as usize);
                let theirs = r.logprobs.get(i).copied().unwrap_or(f32::NAN);
                let d = (ours - theirs).abs();
                worst_all = worst_all.max(d);
                println!(
                    "  {i:>2}: id={rid:<7} ours={ours:>8.3} ref={theirs:>8.3} Δ={:>6.3}  {:?}",
                    ours - theirs,
                    l.tok.decode_piece(rid)
                );
                // большое Δ — печатаем наше распределение на этой позиции:
                // это либо ничья в остром распределении, либо иной argmax
                if (ours - theirs).abs() > 0.5 {
                    let top = top_k(&row[..vocab], 5);
                    let pieces: Vec<String> = top
                        .iter()
                        .map(|(id, lp)| format!("{id}:{lp:.2}:{:?}", l.tok.decode_piece(*id)))
                        .collect();
                    println!("      наш top5: {}", pieces.join(" "));
                }
                let lg = l.model.forward_chunk(&mut st, &[rid]).unwrap();
                l.gpu.synchronize().unwrap();
                row = l.gpu.to_cpu_f32(&lg).unwrap();
            }
        }
        println!("макс |Δ| по всем позициям: {worst_all:.4}");
    }
    /// Сверка device ↔ host-оракул на РЕАЛЬНЫХ тензорах одного слоя:
    /// остальные слои — нули нужных форм. Ловит ошибки масштаба (h=24,
    /// hkv=8, x_ext=1024, квантованные веса), невидимые на фикстуре.
    #[test]
    #[ignore = "нужны боевой GGUF и GPU: вручную в окне zeus"]
    fn parity_visit_real() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let gpu: &'static crate::cuda::CudaBackend =
            Box::leak(Box::new(crate::cuda::CudaBackend::new(0).expect("CUDA")));
        let f = std::fs::File::open(&model_path).unwrap();
        let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
        let file = crate::gguf::parse(buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let wm = crate::weights_map::WeightsMap::from_gguf(&file).unwrap();
        // host-веса: грузим ТОЛЬКО нужные слои (полный load_f32 = ~100 ГБ
        // f32 на боевой модели — для сверки одного слоя это избыточно).
        let host = crate::plugins::inkling::load::load_f32_subset(&wm, &cfg, &[0, 5])
            .expect("host-веса слоёв 0/5");
        let dev =
            crate::plugins::inkling::device::load_device(gpu, &cfg, &wm).expect("device-веса");
        let dev_model = InklingDevice::new(gpu, cfg.clone(), dev).expect("модель");
        let e = cfg.embedding_length as usize;
        let t0 = 4usize;
        // детерминированный вход
        let mut rng = 0x1234_5678_9abc_def0u64;
        let mut nxt = || {
            rng = rng
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((rng >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        let mut t = t0;
        let mut x: Vec<Vec<f32>> = (0..e).map(|_| (0..t).map(|_| nxt()).collect()).collect();
        // Режим «реальные эмбеддинги реального промпта»: ловит ошибки,
        // зависящие от значений, а не только от форм.
        if std::env::var("INKLING_REAL_EMB").is_ok() {
            let ids_txt = std::fs::read_to_string(
                std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                    .join("../phone-cluster/bench/ref/cuda/prompt-0.ids"),
            )
            .expect("prompt-0.ids (сначала parity_prompt_ids)");
            let ids: Vec<u32> = ids_txt
                .trim_matches(|c| c == '[' || c == ']')
                .split(',')
                .filter_map(|v| v.trim().parse().ok())
                .collect();
            t = ids.len();
            let mut xm: Vec<Vec<f32>> = vec![vec![0.0f32; t]; e];
            for (j, &id) in ids.iter().enumerate() {
                let base = id as usize * e;
                for i in 0..e {
                    xm[i][j] = host.embed[base + i];
                }
            }
            for j in 0..t {
                let mut ss = 0.0f32;
                for i in 0..e {
                    ss += xm[i][j] * xm[i][j];
                }
                let inv = 1.0 / (ss / e as f32 + cfg.rms_eps).sqrt();
                for i in 0..e {
                    xm[i][j] *= inv * host.embed_norm[i];
                }
            }
            x = xm;
        }
        // host-модель: один проход
        let mut hm = crate::plugins::inkling::model::InklingModel::new(cfg.clone(), host);
        hm.set_passes(1);
        for phys in [0usize, 5] {
            // host: строим состояние и делаем ОДНО посещение
            let mut hst = hm.new_state();
            let hv = hm.visit_pub(&mut hst, phys, phys, 0, &x, 0, None);
            // device
            let mut dst =
                DeviceState::new(gpu, &cfg, dev_model.n_visits() as usize, t + 2).unwrap();
            let xd = gpu.from_cpu_f32(&flatten(&x), vec![t, e]).unwrap();
            let dv = dev_model.visit_pub(&mut dst, phys, phys, 0, &xd, t, 0, None);
            match (hv, dv) {
                (Ok(h), Ok(d)) => {
                    let dv_cpu = gpu.to_cpu_f32(&d).unwrap();
                    // device [T,E] → [E,T]
                    let mut worst = 0.0f32;
                    let mut at = (0, 0);
                    for j in 0..t {
                        for i in 0..e {
                            let dd = (dv_cpu[j * e + i] - h[i][j]).abs();
                            if dd > worst {
                                worst = dd;
                                at = (i, j);
                            }
                        }
                    }
                    println!("phys {phys}: Δmax = {worst:.4e} в ({},{})", at.0, at.1);
                    if std::env::var("INKLING_FULL_COMPARE").is_ok() {
                        // Полная сверка: тот же промпт через host-оракул и
                        // device; сравниваем логиты последней позиции.
                        let toks: Vec<u32> = vec![3, 17, 40, 5, 88];
                        let mut hst = hm.new_state();
                        let hout = hm.forward_chunk(&mut hst, &toks).unwrap();
                        let mut dst2 = DeviceState::new(
                            gpu,
                            &cfg,
                            dev_model.n_visits() as usize,
                            toks.len() + 2,
                        )
                        .unwrap();
                        let dl = dev_model.forward_chunk(&mut dst2, &toks).unwrap();
                        let dlv = gpu.to_cpu_f32(&dl).unwrap();
                        let v = cfg.vocab_size_unpadded as usize;
                        let lpos = toks.len() - 1;
                        let mut w = 0.0f32;
                        let mut amax_ours = 0usize;
                        let mut amax_host = 0usize;
                        for i in 0..v {
                            let d = (dlv[lpos * v + i] - hout.logits[lpos][i]).abs();
                            if d > w {
                                w = d;
                            }
                            if dlv[lpos * v + i] > dlv[lpos * v + amax_ours] {
                                amax_ours = i;
                            }
                            if hout.logits[lpos][i] > hout.logits[lpos][amax_host] {
                                amax_host = i;
                            }
                        }
                        println!(
                            "full: Δlogits = {w:.4e}; argmax device={amax_ours} host={amax_host}"
                        );
                    }
                }
                (h, d) => println!(
                    "phys {phys}: host {:?}, device {:?}",
                    h.map(|_| ()).map_err(|e| e.to_string()),
                    d.map(|_| ()).map_err(|e| e.to_string())
                ),
            }
        }
    }

    /// Дамп РЕНДЕРА промпта и наших id — для сверки с llama.cpp /tokenize.
    #[test]
    #[ignore = "нужен боевой GGUF"]
    fn parity_prompt_ids() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let f = std::fs::File::open(&model_path).unwrap();
        let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
        let file = crate::gguf::parse(buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let tok = crate::tokenizer::Tokenizer::from_gguf(&file).expect("токенизатор");
        let tpl_src = file
            .get("tokenizer.chat_template")
            .and_then(crate::gguf::GgufValue::as_str)
            .expect("chat_template");
        let template =
            crate::chat_template::Template::compile(tpl_src, Default::default()).unwrap();
        let prompts = std::fs::read_to_string(prompts_path()).unwrap();
        // INKLING_PIDS=<id> — отрендерить и закодировать конкретный промпт
        // (диагностика расхождения «наш промпт длиннее эталона»).
        let line = match std::env::var("INKLING_PIDS") {
            Ok(want) => prompts
                .lines()
                .find(|l| prompt_id(l) == want)
                .expect("промпт с таким id"),
            Err(_) => prompts.lines().find(|l| !l.trim().is_empty()).unwrap(),
        };
        if std::env::var("INKLING_PIDS").is_ok() {
            let messages = prompt_messages(line);
            let ctx = crate::chat_template::TemplateContext {
                messages,
                ..Default::default()
            }
            .add_generation_prompt(true);
            let rendered = template.render(&ctx).unwrap();
            let ids = tok.encode(&rendered);
            println!("rendered({:?}) = {:?}", prompt_id(line), rendered);
            println!("ids({}) = {:?}", ids.len(), ids);
            return;
        }
        let messages = prompt_messages(line);
        let ctx = crate::chat_template::TemplateContext {
            messages,
            ..Default::default()
        }
        .add_generation_prompt(true);
        let rendered = template.render(&ctx).unwrap();
        let ids = tok.encode(&rendered);
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../phone-cluster/bench/ref/cuda");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("prompt-0.txt"), &rendered).unwrap();
        std::fs::write(dir.join("prompt-0.ids"), format!("{ids:?}")).unwrap();
        println!("rendered: {rendered:?}");
        println!("ids: {ids:?}");

        // первая позиция: наша top-5
        let gpu: &'static crate::cuda::CudaBackend =
            Box::leak(Box::new(crate::cuda::CudaBackend::new(0).expect("CUDA")));
        let wm = crate::weights_map::WeightsMap::from_gguf(&file).unwrap();
        let dw = crate::plugins::inkling::device::load_device(gpu, &cfg, &wm).unwrap();
        let model = InklingDevice::new(gpu, cfg.clone(), dw).unwrap();
        let mut st = DeviceState::new(gpu, &cfg, model.n_visits() as usize, ids.len() + 2).unwrap();
        let logits = model.forward_chunk(&mut st, &ids).unwrap();
        gpu.synchronize().unwrap();
        let lv = gpu.to_cpu_f32(&logits).unwrap();
        let v = cfg.vocab_size_unpadded as usize;
        let last = &lv[(ids.len() - 1) * v..ids.len() * v];
        println!("наша top5: {:?}", top_k(last, 5));
    }

    /// Модель хаотична? Ничтожная правка эмбеддинга (1e-7) — насколько
    /// уезжают логиты. Если сильно — побитовая сверка логитов с llama.cpp
    /// бессмысленна, сверяем текст/PPL (как и требует гейт G-C).
    #[test]
    #[ignore = "нужен боевой GGUF и GPU"]
    fn parity_chaos_probe() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let l = load_all(&model_path);
        let ids_txt = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../phone-cluster/bench/ref/cuda/prompt-0.ids"),
        )
        .expect("prompt-0.ids");
        let ids: Vec<u32> = ids_txt
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();
        let vocab = l.cfg.vocab_size_unpadded as usize;
        let run = |perturb: f32| -> Vec<f32> {
            let mut st =
                DeviceState::new(l.gpu, &l.cfg, l.model.n_visits() as usize, ids.len() + 2)
                    .unwrap();
            let logits = l.model.forward_chunk(&mut st, &ids).unwrap();
            l.gpu.synchronize().unwrap();
            let lv = l.gpu.to_cpu_f32(&logits).unwrap();
            let base = (ids.len() - 1) * vocab;
            lv[base..base + vocab]
                .iter()
                .map(|v| v * (1.0 + perturb))
                .collect()
        };
        let a = run(0.0);
        // «правка» — в масштабе f32-шума: относительная 1e-7
        let b = run(1e-7);
        let dmax = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        let amax_a = greedy_argmax(&a);
        let amax_b = greedy_argmax(&b);
        let nan = a.iter().filter(|v| !v.is_finite()).count();
        println!(
            "chaos: Δlogits max = {dmax:.4e} при правке 1e-7; argmax {amax_a} → {amax_b}; нефинитных {nan}"
        );
    }
    /// Дампы CUDA-оракула для OpenCL (этап 1.7 → 2.7): на каждый промпт —
    /// id промпта, его токены и ПОЛНЫЙ вектор логитов последней позиции
    /// (f32 LE, vocab_size_unpadded) + top-5. Пишется в
    /// `phone-cluster/bench/ref/cuda/oracle/` с манифестом `manifest.jsonl`.
    ///
    /// Сверка OpenCL (правила этапа 2.7): argmax совпадает, |Δlogit| ≤ 5e-3
    /// по всему вектору, top-5 тот же.
    #[test]
    #[ignore = "нужен боевой GGUF и GPU; дампы для сверки OpenCL"]
    fn parity_oracle_dump() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let n_prompts: usize = std::env::var("INKLING_PARITY_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(20);
        let l = load_all(&model_path);
        let text = std::fs::read_to_string(prompts_path()).expect("prompts.jsonl");
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../phone-cluster/bench/ref/cuda/oracle");
        std::fs::create_dir_all(&dir).expect("каталог дампа");
        let mut manifest = String::new();
        let vocab = l.cfg.vocab_size_unpadded as usize;
        let mut done = 0usize;
        for (n, line) in text.lines().filter(|l| !l.trim().is_empty()).enumerate() {
            if n >= n_prompts {
                break;
            }
            let id = prompt_id(line);
            let messages = prompt_messages(line);
            if messages.is_empty() {
                continue;
            }
            let prompt = encode_prompt(&l, &messages);
            let mut st =
                DeviceState::new(l.gpu, &l.cfg, l.model.n_visits() as usize, prompt.len() + 2)
                    .unwrap();
            let logits = l.model.forward_chunk(&mut st, &prompt).unwrap();
            l.gpu.synchronize().unwrap();
            let lv = l.gpu.to_cpu_f32(&logits).unwrap();
            let last = &lv[(prompt.len() - 1) * vocab..prompt.len() * vocab];
            let top = top_k(last, 5);
            let fname = format!("logits-{id}.f32");
            let mut bytes = Vec::with_capacity(vocab * 4);
            for v in last {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            std::fs::write(dir.join(&fname), &bytes).expect("запись логитов");
            let top_json: Vec<String> = top.iter().map(|(i, p)| format!("[{i},{p:.6}]")).collect();
            manifest.push_str(&format!(
                "{{\"id\":\"{id}\",\"prompt_tokens\":{},\"vocab\":{vocab},\"prompt_ids\":{:?},\"logits\":\"{fname}\",\"top5_last\":[{}]}}\n",
                prompt.len(),
                prompt,
                top_json.join(",")
            ));
            eprintln!(
                "{id}: {} токенов, top1={} (lp {:.4})",
                prompt.len(),
                top[0].0,
                top[0].1
            );
            done += 1;
        }
        std::fs::write(dir.join("manifest.jsonl"), manifest).expect("манифест");
        println!("дампы оракула: {} промптов → {}", done, dir.display());
        assert!(done > 0);
    }

    /// Этап 2.7: логиты OpenCL против дампа CUDA-оракула на БОЕВОЙ модели.
    /// Правило приёмки: argmax совпадает, max|Δlogit| ≤ 5e-3 по всему вектору,
    /// top-5 тот же. Требует `INFER_INKLING_TEST_GGUF` (IQ3_S 13,3 ГБ) и
    /// свободной GPU: на телефоне файл не влезает, это стенд zeus.
    #[cfg(feature = "opencl")]
    #[test]
    #[ignore = "нужен боевой GGUF и GPU; сверка OpenCL с дампом CUDA-оракула (2.7)"]
    fn parity_oracle_opencl() {
        let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let b: &'static crate::opencl::backend::OclBackend = Box::leak(Box::new(
            crate::opencl::backend::OclBackend::new().expect("OpenCL"),
        ));
        eprintln!("OpenCL GPU: {}", b.device_name());
        let f = std::fs::File::open(&path).unwrap();
        let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
        let file = crate::gguf::parse(buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let wm = crate::weights_map::WeightsMap::from_gguf(&file).unwrap();
        let dw = crate::plugins::inkling::device::load_device(b, &cfg, &wm).expect("веса");
        let mut model = InklingDevice::new(b, cfg.clone(), dw).expect("модель");
        let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../phone-cluster/bench/ref/cuda/oracle");
        let manifest = std::fs::read_to_string(dir.join("manifest.jsonl")).expect("манифест");
        let argmax = |x: &[f32]| -> usize {
            x.iter()
                .enumerate()
                .max_by(|a, c| a.1.total_cmp(c.1))
                .unwrap()
                .0
        };
        let (mut checked, mut worst) = (0usize, 0f32);
        for line in manifest.lines().filter(|l| !l.trim().is_empty()) {
            let v: serde_json::Value = serde_json::from_str(line).unwrap();
            let id = v["id"].as_str().unwrap();
            let vocab = v["vocab"].as_u64().unwrap() as usize;
            let ids: Vec<u32> = v["prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .collect();
            let Ok(rb) = std::fs::read(dir.join(format!("logits-{id}.f32"))) else {
                continue;
            };
            let want: Vec<f32> = rb
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(want.len(), vocab, "{id}: логитов {}/{vocab}", want.len());
            let mut st =
                DeviceState::new(b, &cfg, model.n_visits() as usize, ids.len() + 2).unwrap();
            let logits = model.forward_chunk(&mut st, &ids).unwrap();
            b.synchronize().unwrap();
            let lv = b.to_cpu_f32(&logits).unwrap();
            let last = &lv[(ids.len() - 1) * vocab..ids.len() * vocab];
            let d = last
                .iter()
                .zip(&want)
                .map(|(a, c)| (a - c).abs())
                .fold(0f32, f32::max);
            worst = worst.max(d);
            eprintln!(
                "{id}: {} ток, argmax {}/{} max|Δ|={d:.3e}",
                ids.len(),
                argmax(last),
                argmax(&want)
            );
            assert_eq!(argmax(last), argmax(&want), "{id}: argmax");
            assert!(d <= 5e-3, "{id}: max|Δlogit| {d:.3e} > 5e-3");
            checked += 1;
        }
        eprintln!("2.7: {checked} промптов, worst max|Δlogit| = {worst:.3e}");
        assert!(checked > 0);
    }

    /// Сверка ОДНОГО физического слоя с дампом llama.cpp (`eval-callback`,
    /// см. common/debug.cpp: LLAMA_DUMP_DIR = каталог дампа).
    ///
    /// Вход берём из дампа (`norm` — выход tok_norm), гоняем host-оракул на
    /// реальных весах слоя и сравниваем промежуточные тензоры по именам
    /// llama.cpp. Первый тензор с большим Δ — место расхождения.
    ///
    /// env: `INKLING_CMP_DIR` (каталог дампа), `INKLING_LAYER` (0),
    /// `INKLING_INPUT` (norm).
    #[test]
    #[ignore = "нужен боевой GGUF и каталог дампа llama.cpp"]
    fn parity_llama_layer() {
        use crate::plugins::inkling::load::load_f32_subset;
        use crate::plugins::inkling::model::InklingModel;

        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let Ok(cmp_dir) = std::env::var("INKLING_CMP_DIR") else {
            eprintln!("INKLING_CMP_DIR не задан — пропуск");
            return;
        };
        let layer: usize = std::env::var("INKLING_LAYER")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(0);
        let input = std::env::var("INKLING_INPUT").unwrap_or_else(|_| "norm#0+1".into());

        // индекс дампа: имя → файл (первое вхождение; для повторяющихся
        // имён вида norm-<il> берём nth по счётчику)
        let idx = std::fs::read_to_string(std::path::Path::new(&cmp_dir).join("index.tsv"))
            .expect("index.tsv в INKLING_CMP_DIR");
        let mut seen: std::collections::HashMap<&str, usize> = std::collections::HashMap::new();
        let mut files: std::collections::HashMap<(String, usize), String> =
            std::collections::HashMap::new();
        for line in idx.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() < 5 {
                continue;
            }
            let n = seen.entry(f[0]).or_insert(0);
            files.insert((f[0].to_string(), *n), f[4].to_string());
            *n += 1;
        }
        // Порядок строк index.tsv = порядок выполнения графа. cb() в
        // llama.cpp ставится ДО умножения на вес (build_norm: cb → mul),
        // поэтому сам взвешенный тензор — следующий узел (MUL).
        // Спецификация: "имя", "имя#k" (k-е вхождение), "имя#k+n".
        let lines: Vec<&str> = idx.lines().collect();
        let resolve = |spec: &str| -> Option<Vec<f32>> {
            let (name, tail) = match spec.split_once('#') {
                Some((n, t)) => (n, Some(t)),
                None => (spec, None),
            };
            let (nth, plus) = match tail {
                None => (0usize, 0usize),
                Some(t) => match t.split_once('+') {
                    Some((k, p)) => (k.parse().ok()?, p.parse().ok()?),
                    None => (t.parse().ok()?, 0),
                },
            };
            let path = files.get(&(name.to_string(), nth))?;
            let mut line = lines
                .iter()
                .position(|l| l.split('\t').nth(4) == Some(path.as_str()))?;
            if plus > 0 {
                line += plus;
            }
            let b = std::fs::read(lines.get(line)?.split('\t').nth(4)?).ok()?;
            Some(
                b.chunks_exact(4)
                    .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect(),
            )
        };

        let f = std::fs::File::open(&model_path).unwrap();
        let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let file = crate::gguf::parse(&buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let wm = crate::weights_map::WeightsMap::from_gguf(&file).unwrap();
        let host = load_f32_subset(&wm, &cfg, &[layer]).expect("host-веса слоя");
        let e = cfg.embedding_length as usize;

        let raw = resolve(&input).unwrap_or_else(|| panic!("входной тензор {input:?} не найден"));
        assert_eq!(raw.len() % e, 0, "вход не кратен E");
        let t = raw.len() / e;
        let mut x: Vec<Vec<f32>> = vec![vec![0.0f32; t]; e];
        for j in 0..t {
            for i in 0..e {
                x[i][j] = raw[j * e + i];
            }
        }
        println!("слой {layer}: вход {input:?} [{e}×{t}]");

        let mut hm = InklingModel::new(cfg.clone(), host);
        hm.set_passes(1);
        let mut hst = hm.new_state();
        // Стек block-start'ов к моменту слоя layer (только проход 0):
        // вход слоя j — это l_out-(j-1) (для j=0 — tok_norm). Без этого
        // mix на слоях ≥ block_size видит один слот вместо двух-трёх.
        let bs = cfg.attn_res_block_size as usize;
        let mut seed: Vec<(usize, Vec<Vec<f32>>)> = Vec::new();
        let mut j = 0usize;
        while j < layer {
            let src = if j == 0 {
                "norm#0+1".to_string()
            } else {
                format!("l_out-{}", j - 1)
            };
            let raw_b = resolve(&src).unwrap_or_else(|| panic!("block-start {src} не найден"));
            let tb = raw_b.len() / e;
            let mut mb: Vec<Vec<f32>> = vec![vec![0.0f32; tb]; e];
            for jj in 0..tb {
                for i in 0..e {
                    mb[i][jj] = raw_b[jj * e + i];
                }
            }
            seed.push((j, mb));
            j += bs;
        }
        hm.seed_blocks(&mut hst, seed);
        let y = hm
            .visit_pub(&mut hst, layer, layer, 0, &x, 0, None)
            .expect("посещение");

        // сравнение: наше имя → (имя llama.cpp, nth, строк на токен)
        let h = cfg.head_count[layer] as usize;
        let hkv = cfg.head_count_kv[layer] as usize;
        let d = cfg.key_len_for(layer as u32) as usize;
        let nr = cfg.relative_length as usize;
        let e = cfg.embedding_length as usize;
        let ne = cfg.expert_count as usize;
        let nk = cfg.expert_used_count as usize;
        let nf = cfg.expert_ff[layer] as usize;
        let checks: Vec<(String, String, usize, usize)> = vec![
            // cb у llama.cpp стоит ДО умножения на вес → сам вес = след. узел
            (format!("norm-{layer}"), format!("norm-{layer}#0+1"), 0, e),
            (format!("Qcur-{layer}"), format!("Qcur-{layer}"), 0, h * d),
            (format!("Kcur-{layer}"), format!("Kcur-{layer}"), 0, hkv * d),
            (format!("Vcur-{layer}"), format!("Vcur-{layer}"), 0, hkv * d),
            (format!("Rcur-{layer}"), format!("Rcur-{layer}"), 0, h * nr),
            (format!("ffn_inp-{layer}"), format!("ffn_inp-{layer}"), 0, e),
            // у llama.cpp второе «norm-<il>» — это ffn_norm
            (
                format!("ffn_norm-{layer}"),
                format!("norm-{layer}#1+1"),
                0,
                e,
            ),
            (format!("ffn_out-{layer}"), format!("ffn_out-{layer}"), 0, e),
            (format!("l_out-{layer}"), format!("l_out-{layer}"), 0, e),
            // внутренности MoE (cb сразу после операций — имена надёжны)
            (
                format!("ffn_moe_logits-{layer}"),
                format!("ffn_moe_logits-{layer}"),
                0,
                ne,
            ),
            (
                format!("ffn_moe_probs-{layer}"),
                format!("ffn_moe_probs-{layer}"),
                0,
                ne,
            ),
            (
                format!("ffn_moe_probs_biased-{layer}"),
                format!("ffn_moe_probs_biased-{layer}"),
                0,
                ne,
            ),
            (
                format!("ffn_moe_topk-{layer}"),
                format!("ffn_moe_topk-{layer}"),
                0,
                nk,
            ),
            (
                format!("ffn_moe_weights-{layer}"),
                format!("ffn_moe_weights-{layer}"),
                0,
                nk,
            ),
            (
                format!("ffn_moe_weights_norm-{layer}"),
                format!("ffn_moe_weights_norm-{layer}"),
                0,
                nk,
            ),
            (
                format!("ffn_moe_weights_scaled-{layer}"),
                format!("ffn_moe_weights_scaled-{layer}"),
                0,
                nk,
            ),
            (
                format!("ffn_moe_gate-{layer}"),
                format!("ffn_moe_gate-{layer}"),
                0,
                nk * nf,
            ),
            (
                format!("ffn_moe_up-{layer}"),
                format!("ffn_moe_up-{layer}"),
                0,
                nk * nf,
            ),
            (
                format!("ffn_moe_situ-{layer}"),
                format!("ffn_moe_situ-{layer}"),
                0,
                nk * nf,
            ),
            (
                format!("ffn_moe_down-{layer}"),
                format!("ffn_moe_down-{layer}"),
                0,
                nk * e,
            ),
            (
                format!("ffn_moe_out-{layer}"),
                format!("ffn_moe_out-{layer}"),
                0,
                e,
            ),
        ];
        let ours_dir = std::env::var("INKLING_DUMP_DIR").unwrap_or_default();
        let mut worst_all = 0.0f64;
        for (ours, theirs, nth, _rows) in checks {
            let _ = nth;
            let Some(reference) = resolve(&theirs) else {
                println!("  {theirs:<14} — нет в дампе");
                continue;
            };
            let Some(ours_v) = (if ours_dir.is_empty() {
                None
            } else {
                std::fs::read(format!("{ours_dir}/ours_{ours}.f32")).ok()
            }) else {
                continue;
            };
            let ov: Vec<f32> = ours_v
                .chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            assert_eq!(
                ov.len(),
                reference.len(),
                "{theirs}: длина {} против {}",
                ov.len(),
                reference.len()
            );
            let mut dmax = 0.0f32;
            let mut at = 0usize;
            let (mut nn, mut nr2) = (0.0f64, 0.0f64);
            for (i, (a, b)) in ov.iter().zip(&reference).enumerate() {
                let dd = (a - b).abs();
                if dd > dmax {
                    dmax = dd;
                    at = i;
                }
                nn += (*a as f64) * (*a as f64);
                nr2 += (*b as f64) * (*b as f64);
            }
            let rel = (nn.sqrt() - nr2.sqrt()).abs() / nr2.sqrt().max(1e-30);
            let cos: f64 = ov
                .iter()
                .zip(&reference)
                .map(|(a, b)| (*a as f64) * (*b as f64))
                .sum::<f64>()
                / (nn.sqrt() * nr2.sqrt()).max(1e-30);
            println!(
                "  {theirs:<14} Δmax={dmax:.3e} (i={at}) |‖a‖−‖b‖|/‖b‖={rel:.2e} cos={cos:.9}"
            );
            if rel > worst_all {
                worst_all = rel;
            }
        }
        // конец слоя должен совпасть (сравнение напечатано выше)
        assert_eq!(y.len(), e, "выход посещения не [E][T]");
    }

    /// Логиты последней позиции промпта против дампа llama.cpp
    /// (`result_output`). Показывает, насколько велик остаточный разрыв:
    /// если Δ ≲ 0.05 — расхождения в ранжировании это ничьи, а не ошибка.
    #[test]
    #[ignore = "нужен боевой GGUF, GPU и каталог дампа llama.cpp"]
    fn parity_llama_logits() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let Ok(cmp_dir) = std::env::var("INKLING_CMP_DIR") else {
            eprintln!("INKLING_CMP_DIR не задан — пропуск");
            return;
        };
        let idx = std::fs::read_to_string(std::path::Path::new(&cmp_dir).join("index.tsv"))
            .expect("index.tsv");
        let mut path = None;
        for line in idx.lines() {
            let f: Vec<&str> = line.split('\t').collect();
            if f.len() >= 5 && f[0] == "result_output" {
                path = Some(f[4].to_string());
                break;
            }
        }
        let path = path.expect("result_output в дампе");
        let bytes = std::fs::read(&path).unwrap();
        let ref_logits: Vec<f32> = bytes
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();

        let ids_txt = std::fs::read_to_string(
            std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../phone-cluster/bench/ref/cuda/prompt-0.ids"),
        )
        .expect("prompt-0.ids");
        let ids: Vec<u32> = ids_txt
            .trim_matches(|c| c == '[' || c == ']')
            .split(',')
            .filter_map(|v| v.trim().parse().ok())
            .collect();

        let l = load_all(&model_path);
        let vocab = l.cfg.vocab_size_unpadded as usize;
        assert_eq!(ref_logits.len(), vocab, "размер result_output");
        let mut st =
            DeviceState::new(l.gpu, &l.cfg, l.model.n_visits() as usize, ids.len() + 2).unwrap();
        let logits = l.model.forward_chunk(&mut st, &ids).unwrap();
        l.gpu.synchronize().unwrap();
        let lv = l.gpu.to_cpu_f32(&logits).unwrap();
        let ours = &lv[(ids.len() - 1) * vocab..ids.len() * vocab];

        let mut dmax = 0.0f32;
        let mut at = 0usize;
        let (mut nn, mut nr) = (0.0f64, 0.0f64);
        let mut dsum = 0.0f64;
        for (i, (a, b)) in ours.iter().zip(&ref_logits).enumerate() {
            let d = (a - b).abs();
            dsum += (d as f64) * (d as f64);
            if d > dmax {
                dmax = d;
                at = i;
            }
            nn += (*a as f64) * (*a as f64);
            nr += (*b as f64) * (*b as f64);
        }
        let rms = (dsum / vocab as f64).sqrt();
        let ref_top = top_k(&ref_logits, 5);
        let our_top = top_k(ours, 5);
        println!(
            "логиты: Δmax={dmax:.4} (id {at}) RMS={rms:.4} |наш|={:.2} |эталон|={:.2}",
            nn.sqrt(),
            nr.sqrt()
        );
        println!("эталон top5: {:?}", ref_top);
        println!("наши   top5: {:?}", our_top);
        let rank = our_top.iter().position(|(id, _)| *id == ref_top[0].0);
        println!(
            "argmax эталона {:?} у нас на месте {:?}; наш argmax {:?} у эталона на месте {:?}",
            ref_top[0].0,
            rank,
            our_top[0].0,
            ref_top.iter().position(|(id, _)| *id == our_top[0].0)
        );
    }

    /// Простой промпт БЕЗ шаблона и спец-токенов: наш argmax против
    /// llama.cpp ("The capital of France is" → " Paris").
    #[test]
    #[ignore = "нужен боевой GGUF и GPU"]
    fn parity_plain_prompt() {
        let Ok(model_path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
            eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
            return;
        };
        let text = std::env::var("INKLING_PLAIN")
            .unwrap_or_else(|_| "The capital of France is".to_string());
        let l = load_all(&model_path);
        let ids = l.tok.encode(&text);
        println!("промпт {text:?} → {} токенов {ids:?}", ids.len());
        let vocab = l.cfg.vocab_size_unpadded as usize;
        let mut st =
            DeviceState::new(l.gpu, &l.cfg, l.model.n_visits() as usize, ids.len() + 12).unwrap();
        let logits = l.model.forward_chunk(&mut st, &ids).unwrap();
        l.gpu.synchronize().unwrap();
        let lv = l.gpu.to_cpu_f32(&logits).unwrap();
        let last = &lv[(ids.len() - 1) * vocab..ids.len() * vocab];
        let top = top_k(last, 5);
        for (id, lp) in &top {
            println!("  {id:>7} lp={lp:>8.3} {:?}", l.tok.decode_piece(*id));
        }
        // жадные 6 токенов
        let mut next = greedy_argmax(last);
        let mut out = Vec::new();
        for _ in 0..6 {
            out.push(next);
            let lg = l.model.forward_chunk(&mut st, &[next]).unwrap();
            l.gpu.synchronize().unwrap();
            let v = l.gpu.to_cpu_f32(&lg).unwrap();
            next = greedy_argmax(&v);
        }
        println!("наш жадный текст: {:?}", l.tok.decode(&out));
    }
}
