//! Токенайзер Qwen4: tiktoken-BPE (`tiktoken.model`) + спец-токены из
//! `tokenizer_config.json` + пре-токенизатор qwen35 (буквы и метки) — тот же,
//! что у GGUF-пути `tokenizer::pre_split` (M2.2).
//!
//! Почему не общий `Tokenizer`: у tiktoken ранги хранятся «кусок → ранг», а
//! не список merges «a b»; пара сливаема, если её КОНКАТЕНАТ есть в рангах,
//! и выбирается пара с минимальным рангом конкатената (tiktoken `_byte_pair_merge`).
//! Поэтому BPE здесь свой, но пре-токенизация — общая (иначе слова режутся
//! иначе и токены расходятся с HF на границах).
//!
//! Golden: `tests/qwen4_tokenizer.rs` (гейт `QWEN4_TOKENIZER` + `QWEN4_ORACLE`)
//! сверяет `encode(rendered)` с `prompt_token_ids` оракула — рендер шаблона и
//! id сняты с HF-токенайзера референсного сервера.

use std::collections::HashMap;
use std::path::Path;

use crate::tokenizer::{PreTokenizer, pre_split};

/// Декодер base64 (стандартный алфавит, с padding). Отдельного крейта в
/// зависимостях нет, а нужен только он.
fn b64_decode(s: &str) -> Option<Vec<u8>> {
    fn val(c: u8) -> Option<u8> {
        Some(match c {
            b'A'..=b'Z' => c - b'A',
            b'a'..=b'z' => c - b'a' + 26,
            b'0'..=b'9' => c - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            _ => return None,
        })
    }
    let bytes: Vec<u8> = s.bytes().filter(|&c| c != b'\n' && c != b'\r').collect();
    let mut out = Vec::with_capacity(bytes.len() * 3 / 4);
    for chunk in bytes.chunks(4) {
        let pad = chunk.iter().rev().take_while(|&&c| c == b'=').count();
        let mut buf = [0u8; 4];
        for (i, &c) in chunk.iter().enumerate() {
            buf[i] = if c == b'=' { 0 } else { val(c)? };
        }
        let n = 3 - pad.min(2);
        out.push((buf[0] << 2) | (buf[1] >> 4));
        if n >= 2 {
            out.push((buf[1] << 4) | (buf[2] >> 2));
        }
        if n >= 3 {
            out.push((buf[2] << 6) | buf[3]);
        }
    }
    Some(out)
}

/// tiktoken-BPE с пре-токенизатором qwen35.
#[derive(Debug)]
pub struct Tiktoken {
    /// Кусок (сырые байты) → id.
    rank_of: HashMap<Vec<u8>, u32>,
    /// id → кусок (для decode; у спец-токенов — их текст).
    piece_of: HashMap<u32, Vec<u8>>,
    /// Спец-токены, длиннейшие первыми (longest-match при партиции).
    special: Vec<(Vec<u8>, u32)>,
    /// Кэш BPE по словам: пре-токенизатор даёт короткие слова, они повторяются.
    cache: std::sync::Mutex<HashMap<String, Vec<u32>>>,
}

impl Tiktoken {
    /// Загрузить каталог сайдкара: `tiktoken.model` + `tokenizer_config.json`.
    pub fn from_dir(dir: &Path) -> Result<Self, String> {
        let model = dir.join("tiktoken.model");
        let text = std::fs::read_to_string(&model)
            .map_err(|e| format!("{}: {e}", model.display()))?;
        let mut rank_of = HashMap::with_capacity(250_000);
        let mut piece_of = HashMap::with_capacity(250_000);
        for (lineno, line) in text.lines().enumerate() {
            let line = line.trim();
            if line.is_empty() {
                continue;
            }
            let mut it = line.split_whitespace();
            let (piece, rank) = match (it.next(), it.next()) {
                (Some(p), Some(r)) => (p, r),
                _ => return Err(format!("tiktoken.model:{}: ожидался `base64 rank`", lineno + 1)),
            };
            let bytes = b64_decode(piece)
                .ok_or_else(|| format!("tiktoken.model:{}: плохой base64", lineno + 1))?;
            let rank: u32 = rank
                .parse()
                .map_err(|_| format!("tiktoken.model:{}: ранг `{rank}`", lineno + 1))?;
            rank_of.insert(bytes.clone(), rank);
            piece_of.insert(rank, bytes);
        }
        let mut special = Vec::new();
        let cfg_path = dir.join("tokenizer_config.json");
        if let Ok(raw) = std::fs::read_to_string(&cfg_path) {
            let cfg: serde_json::Value =
                serde_json::from_str(&raw).map_err(|e| format!("tokenizer_config.json: {e}"))?;
            if let Some(map) = cfg.get("added_tokens_decoder").and_then(|m| m.as_object()) {
                for (id_s, entry) in map {
                    let id: u32 = id_s
                        .parse()
                        .map_err(|_| format!("added_tokens_decoder: id `{id_s}`"))?;
                    if let Some(content) = entry.get("content").and_then(|c| c.as_str()) {
                        let bytes = content.as_bytes().to_vec();
                        piece_of.insert(id, bytes.clone());
                        special.push((bytes, id));
                    }
                }
            }
        }
        // longest-first: иначе `<|im_end|>` съестся префиксом
        special.sort_by(|a, b| b.0.len().cmp(&a.0.len()));
        Ok(Self {
            rank_of,
            piece_of,
            special,
            cache: std::sync::Mutex::new(HashMap::new()),
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.piece_of.len()
    }

    pub fn eos(&self) -> Option<u32> {
        self.special
            .iter()
            .find(|(b, _)| b == b"<|im_end|>")
            .map(|&(_, id)| id)
    }

    /// Кодировать текст: спец-токены вырезаются как есть, остальное — BPE.
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(text.len() / 3 + 8);
        let mut rest = text;
        'outer: while !rest.is_empty() {
            // Ранний спец-токен: ищем самый левый, затем самый длинный.
            let mut best: Option<(usize, usize, u32)> = None; // (pos, len, id)
            for (bytes, id) in &self.special {
                let Ok(piece) = std::str::from_utf8(bytes) else {
                    continue;
                };
                if let Some(pos) = rest.find(piece) {
                    let better = match best {
                        None => true,
                        Some((bp, bl, _)) => pos < bp || (pos == bp && piece.len() > bl),
                    };
                    if better {
                        best = Some((pos, piece.len(), *id));
                    }
                }
            }
            match best {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_plain(&rest[..pos], &mut ids);
                    }
                    ids.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut ids);
                    break 'outer;
                }
            }
        }
        ids
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        let mut cache = self.cache.lock().unwrap_or_else(|e| e.into_inner());
        for word in pre_split(text, PreTokenizer::Qwen35) {
            if let Some(hit) = cache.get(word) {
                out.extend_from_slice(hit);
                continue;
            }
            let ids = self.bpe_word(word);
            cache.insert(word.to_string(), ids.clone());
            out.extend_from_slice(&ids);
        }
    }

    /// BPE одного слова: сливаем пару с минимальным рангом конкатената.
    fn bpe_word(&self, word: &str) -> Vec<u32> {
        let bytes = word.as_bytes();
        // Границы кусков (в байтах слова). Одиночный байт есть в рангах
        // всегда (0..255), но если вдруг нет — оставляем как есть и падаем
        // на ранге в конце.
        let mut parts: Vec<(usize, usize)> = (0..bytes.len()).map(|i| (i, i + 1)).collect();
        let mut cat = Vec::with_capacity(64);
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..parts.len().saturating_sub(1) {
                cat.clear();
                cat.extend_from_slice(&bytes[parts[i].0..parts[i].1]);
                cat.extend_from_slice(&bytes[parts[i + 1].0..parts[i + 1].1]);
                if let Some(&r) = self.rank_of.get(&cat) {
                    if best.is_none_or(|(br, _)| r < br) {
                        best = Some((r, i));
                    }
                }
            }
            match best {
                Some((_, i)) => {
                    parts[i].1 = parts[i + 1].1;
                    parts.remove(i + 1);
                }
                None => break,
            }
        }
        parts
            .iter()
            .map(|&(s, e)| {
                self.rank_of
                    .get(&bytes[s..e])
                    .copied()
                    .unwrap_or(u32::MAX)
            })
            .collect()
    }

    /// Декодировать id в строку (невалидный UTF-8 на границах — lossy).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut bytes = Vec::new();
        for id in ids {
            if let Some(piece) = self.piece_of.get(id) {
                bytes.extend_from_slice(piece);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }
}
