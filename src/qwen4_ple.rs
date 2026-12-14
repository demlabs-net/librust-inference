//! PLE (Engram): ngram-идентификаторы Qwen4 (M2.3).
//!
//! Плечо PLE на слое `ple_layer_ids[0]-1` подмешивает в гипер-потоки хэш
//! n-грамм: для каждой позиции `t` берётся контекст сброса по EOS, для каждого
//! n от 2 до `ngram_size` считается
//!
//! ```text
//! mixed = XOR_{s< n} (token[t-s] * layer_multipliers[s])   // i64, обёртка
//! id[h] = floor_mod(mixed, head_vocab_sizes[h]) + head_offsets[h]
//! ```
//!
//! (смещения/размеры — по головам блока `h ∈ [(n-2)·hpn, (n-1)·hpn)`), затем id
//! индексируют ПЛОСКУЮ таблицу `[Σ head_vocab_sizes, 128]`, нарезанную в
//! чекпойнте на `split_ngram_parts` шардов по строкам.
//!
//! Числа (`layer_multipliers`, `head_vocab_sizes`, `head_offsets`) лежат в
//! артефакте (I64-тензоры), семантика снята с reference-модели
//! transformers.qwen4_exp; golden — `tests/qwen4_ple.rs` (фикстура снята
//! `scripts/qwen4_ngram_ref.py` с той же модели).

use crate::ninfer::Ninfer;
use crate::qwen4::Qwen4Config;

/// Вычислитель ngram-id и раскладка таблицы по шардам.
#[derive(Debug, Clone)]
pub struct Qwen4Ngram {
    pub ngram_size: usize,
    pub heads_per_ngram: usize,
    pub ngram_heads: usize,
    pub eos: u32,
    pub multipliers: Vec<i64>,
    pub offsets: Vec<i64>,
    pub vocab_sizes: Vec<i64>,
    /// Строк в плоской таблице (сумма head_vocab_sizes).
    pub total_vocab: u64,
    /// Ширина одной головы (ple_dim / ngram_heads).
    pub head_dim: usize,
    /// Шарды таблицы: (строк в шарде); None — таблица одним тензором.
    pub shard_rows: Option<u64>,
    pub shards: usize,
}

impl Qwen4Ngram {
    pub fn new(
        ngram_size: usize,
        heads_per_ngram: usize,
        eos: u32,
        multipliers: Vec<i64>,
        offsets: Vec<i64>,
        vocab_sizes: Vec<i64>,
        ple_dim: usize,
        shards: usize,
        vocab_divisor: usize,
    ) -> Result<Self, String> {
        let ngram_heads = ngram_size.saturating_sub(1) * heads_per_ngram;
        if multipliers.len() != ngram_size {
            return Err(format!(
                "layer_multipliers: {} значений, ждали {ngram_size}",
                multipliers.len()
            ));
        }
        if offsets.len() != ngram_heads || vocab_sizes.len() != ngram_heads {
            return Err(format!(
                "heads: offsets {}, sizes {}, ждали {ngram_heads}",
                offsets.len(),
                vocab_sizes.len()
            ));
        }
        // Таблица паддится до кратного make_ngram_vocab_size_divisible_by:
        // именно столько строк разложено по шардам чекпойнта.
        let sum: u64 = vocab_sizes.iter().map(|&v| v as u64).sum();
        let d = vocab_divisor.max(1) as u64;
        let total = sum.div_ceil(d) * d;
        let head_dim = ple_dim / ngram_heads.max(1);
        let shard_rows = if shards > 1 {
            Some(total.div_ceil(shards as u64))
        } else {
            None
        };
        Ok(Self {
            ngram_size,
            heads_per_ngram,
            ngram_heads,
            eos,
            multipliers,
            offsets,
            vocab_sizes,
            total_vocab: total,
            head_dim,
            shard_rows,
            shards: shards.max(1),
        })
    }

    /// Собрать из артефакта: I64-тензоры PLE + параметры конфига.
    pub fn from_artifact(n: &Ninfer, cfg: &Qwen4Config) -> Result<Self, String> {
        let base = format!(
            "model.language_model.layers.{}.ple.ple_embedding",
            cfg.ple_layer
        );
        let read_i64 = |name: &str| -> Result<Vec<i64>, String> {
            let obj = n
                .object_by_name(name)
                .ok_or_else(|| format!("нет биндинга {name}"))?;
            if obj.format != "i64" {
                return Err(format!("{name}: формат {} вместо i64", obj.format));
            }
            let bytes = n
                .read_name_blocks(name, 1, 8)
                .map_err(|e| format!("{name}: {e}"))?;
            Ok(bytes
                .chunks_exact(8)
                .map(|b| i64::from_le_bytes(b.try_into().unwrap()))
                .collect())
        };
        let multipliers = read_i64(&format!("{base}.layer_multipliers"))?;
        let offsets = read_i64(&format!("{base}.ngram_heads_offsets"))?;
        let vocab_sizes = read_i64(&format!("{base}.ngram_heads_vocab_sizes"))?;
        Self::new(
            cfg.ngram_size,
            cfg.heads_per_ngram,
            cfg.eos,
            multipliers,
            offsets,
            vocab_sizes,
            cfg.ple_dim,
            cfg.ngram_parts,
            cfg.ngram_divisor,
        )
    }

    /// Проверить, что шарды таблицы покрывают `total_vocab` строк.
    pub fn check_shards(&self, rows_per_shard: &[u64]) -> Result<(), String> {
        if rows_per_shard.len() != self.shards {
            return Err(format!(
                "шардов {} вместо {}",
                rows_per_shard.len(),
                self.shards
            ));
        }
        let sum: u64 = rows_per_shard.iter().sum();
        if sum < self.total_vocab {
            return Err(format!(
                "шарды покрывают {sum} строк < total_vocab {}",
                self.total_vocab
            ));
        }
        Ok(())
    }

    /// Плоский индекс строки таблицы по шардам: (шард, строка в шарде).
    pub fn locate(&self, row: u32) -> (usize, u64) {
        match self.shard_rows {
            None => (0, row as u64),
            Some(r) => ((row as u64 / r) as usize, row as u64 % r),
        }
    }

    /// ngram-идентификаторы для последовательности: `t × ngram_heads`,
    /// порядок голов — блоки по n (2, 3, …), как в reference-модели.
    pub fn ids(&self, tokens: &[u32]) -> Vec<u32> {
        let ctx = self.ngram_size - 1;
        let mut hist = Vec::with_capacity(ctx + tokens.len());
        hist.extend(std::iter::repeat_n(self.eos, ctx));
        hist.extend_from_slice(tokens);
        // prev_eos[p] — индекс последнего EOS строго ЛЕВЕЕ p (MAX — нет).
        let mut prev_eos = vec![usize::MAX; hist.len()];
        let mut last = usize::MAX;
        for (p, &tk) in hist.iter().enumerate() {
            prev_eos[p] = last;
            if tk == self.eos {
                last = p;
            }
        }
        let mut out = Vec::with_capacity(tokens.len() * self.ngram_heads);
        let mut shifted = [0u32; 8];
        for t in 0..tokens.len() {
            let ht = ctx + t;
            let seg_start = if prev_eos[ht] == usize::MAX {
                0
            } else {
                prev_eos[ht] + 1
            };
            for s in 0..self.ngram_size {
                shifted[s] = if ht - s >= seg_start {
                    hist[ht - s]
                } else {
                    self.eos
                };
            }
            for ngram in 2..=self.ngram_size {
                let mut mixed: i64 = 0;
                for s in 0..ngram {
                    let term = (shifted[s] as i64).wrapping_mul(self.multipliers[s]);
                    mixed = if s == 0 { term } else { mixed ^ term };
                }
                let start = (ngram - 2) * self.heads_per_ngram;
                for h in 0..self.heads_per_ngram {
                    let i = start + h;
                    let m = self.vocab_sizes[i];
                    let r = mixed.rem_euclid(m);
                    out.push((r + self.offsets[i]) as u32);
                }
            }
        }
        out
    }

    /// ngram-ids для ПРОДОЛЖЕНИЯ: `ids` для новых `tokens`, но с учётом
    /// только хвоста `history` длины `ngram_size-1` (длиннее контекст для
    /// n-грамм не нужен; окно с паддингом EOS слева даёт те же правила сброса
    /// по EOS, что и `ids`, но O(len(tokens)) без пересчёта всей истории —
    /// нужно для чанкового префилла длинных контекстов).
    pub fn ids_append(&self, history: &[u32], tokens: &[u32]) -> Vec<u32> {
        let ctx = self.ngram_size - 1;
        let take = history.len().min(ctx);
        let mut hist = Vec::with_capacity(ctx + tokens.len());
        hist.extend(std::iter::repeat_n(self.eos, ctx - take));
        hist.extend_from_slice(&history[history.len() - take..]);
        hist.extend_from_slice(tokens);
        let hlen = hist.len();
        let mut prev_eos = vec![usize::MAX; hlen];
        let mut last = usize::MAX;
        for (p, &tk) in hist.iter().enumerate() {
            prev_eos[p] = last;
            if tk == self.eos {
                last = p;
            }
        }
        let mut out = Vec::with_capacity(tokens.len() * self.ngram_heads);
        let mut shifted = [0u32; 8];
        for t in 0..tokens.len() {
            let ht = ctx + t;
            let seg_start = if prev_eos[ht] == usize::MAX {
                0
            } else {
                prev_eos[ht] + 1
            };
            for s in 0..self.ngram_size {
                shifted[s] = if ht - s >= seg_start {
                    hist[ht - s]
                } else {
                    self.eos
                };
            }
            for ngram in 2..=self.ngram_size {
                let mut mixed: i64 = 0;
                for s in 0..ngram {
                    let term = (shifted[s] as i64).wrapping_mul(self.multipliers[s]);
                    mixed = if s == 0 { term } else { mixed ^ term };
                }
                let start = (ngram - 2) * self.heads_per_ngram;
                for h in 0..self.heads_per_ngram {
                    let i = start + h;
                    let m = self.vocab_sizes[i];
                    let r = mixed.rem_euclid(m);
                    out.push((r + self.offsets[i]) as u32);
                }
            }
        }
        out
    }

    /// ngram-id только для ПОСЛЕДНЕЙ позиции `tokens` (декод): те же правила
    /// сброса по EOS, что и в `ids`, но O(ngram_size) вместо O(len).
    pub fn ids_last(&self, tokens: &[u32]) -> Vec<u32> {
        let t = tokens.len();
        assert!(t > 0, "ids_last: пустая последовательность");
        let ctx = self.ngram_size - 1;
        // hist = [eos; ctx] ++ tokens; ht = ctx + t − 1 — позиция последнего.
        let ht = ctx + t - 1;
        let mut prev_eos: isize = -1;
        for p in (0..t - 1).rev() {
            if tokens[p] == self.eos {
                prev_eos = (ctx + p) as isize;
                break;
            }
        }
        let seg_start = if prev_eos < 0 { 0 } else { (prev_eos + 1) as usize };
        let mut shifted = [0u32; 8];
        for s in 0..self.ngram_size {
            let hi = ht - s;
            shifted[s] = if hi >= seg_start {
                if hi < ctx {
                    self.eos
                } else {
                    tokens[hi - ctx]
                }
            } else {
                self.eos
            };
        }
        let mut out = Vec::with_capacity(self.ngram_heads);
        for ngram in 2..=self.ngram_size {
            let mut mixed: i64 = 0;
            for s in 0..ngram {
                let term = (shifted[s] as i64).wrapping_mul(self.multipliers[s]);
                mixed = if s == 0 { term } else { mixed ^ term };
            }
            let start = (ngram - 2) * self.heads_per_ngram;
            for h in 0..self.heads_per_ngram {
                let i = start + h;
                let r = mixed.rem_euclid(self.vocab_sizes[i]);
                out.push((r + self.offsets[i]) as u32);
            }
        }
        out
    }
}
