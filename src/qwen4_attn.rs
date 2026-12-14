//! Attention полного слоя Qwen4 + QSA-индексер, хостовый эталон f32 (M2.4c).
//!
//! Семантика снята с `Qwen4ExpTextAttention`/`Qwen4ExpTextQSAIndexer`:
//! * q_proj выдаёт на голову `2·head_dim`: query и выходной гейт; гейт
//!   применяется к результату внимания как `sigmoid(gate)` ДО `o_proj`;
//! * q/k нормируются RMSNorm'ом на голову (1-центрированный вес), затем
//!   частичное RoPE (первые `head_dim·partial_rotary` каналов, rotate_half,
//!   cos/sin продублированы — как `recomposition_frequencies` для текста);
//! * GQA: k/v повторяются до числа q-голов;
//! * QSA: на запрос — видимые (каузальные) токены, полные блоки по
//!   `compress_ratio`, пулинг ключей средним, `k_layernorm`, RoPE от НАЧАЛА
//!   блока, счёт = Σ_heads relu(q·pooled)/√d, top-k блоков (budget/ratio) +
//!   хвост неполного блока; маска пересекается с каузальной.

/// cos/sin для частичного RoPE: `[t, rotary]`, cos продублирован как в
/// `recomposition_frequencies` (текстовый случай: все три сетки совпадают).
pub fn rope_tables(t: usize, head_dim: usize, partial: f32, theta: f64) -> (Vec<f32>, Vec<f32>) {
    rope_tables_at(0, t, head_dim, partial, theta)
}

/// cos/sin для `t` позиций, начиная с абсолютной `pos0` (инкрементальный
/// декод/продолжение префилла: позиции pos0 .. pos0+t).
pub fn rope_tables_at(
    pos0: usize,
    t: usize,
    head_dim: usize,
    partial: f32,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let rotary = ((head_dim as f32) * partial) as usize;
    let half = rotary / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| ((theta) as f32).powf(-((2 * i) as f32) / rotary as f32))
        .collect();
    let mut cos = vec![0.0f32; t * rotary];
    let mut sin = vec![0.0f32; t * rotary];
    for r in 0..t {
        let pos = pos0 + r;
        for j in 0..half {
            let f = pos as f32 * inv_freq[j];
            let (c, s) = (f.cos(), f.sin());
            cos[r * rotary + j] = c;
            cos[r * rotary + half + j] = c;
            sin[r * rotary + j] = s;
            sin[r * rotary + half + j] = s;
        }
    }
    (cos, sin)
}

/// Полуширинная таблица cos/sin `[n, half]` для позиций `pos0 + i·stride`
/// (half = rotary/2). Нужна pooled-ключам QSA (позиции начал блоков с шагом
/// ratio) и любым выборкам позиций.
pub fn rope_half_table(
    pos0: usize,
    stride: usize,
    n: usize,
    head_dim: usize,
    partial: f32,
    theta: f64,
) -> (Vec<f32>, Vec<f32>) {
    let rotary = ((head_dim as f32) * partial) as usize;
    let half = rotary / 2;
    let inv_freq: Vec<f32> = (0..half)
        .map(|i| ((theta) as f32).powf(-((2 * i) as f32) / rotary as f32))
        .collect();
    let mut cos = vec![0.0f32; n * half];
    let mut sin = vec![0.0f32; n * half];
    for r in 0..n {
        let pos = pos0 + r * stride;
        for j in 0..half {
            let f = pos as f32 * inv_freq[j];
            cos[r * half + j] = f.cos();
            sin[r * half + j] = f.sin();
        }
    }
    (cos, sin)
}

/// Частичный RoPE внутри головы длины `hd`: вращаются первые `rot = cos.len()`
/// каналов (rotate_half, половинный стиль).
pub fn rope_head(x: &mut [f32], cos: &[f32], sin: &[f32], hd: usize) {
    let rot = cos.len();
    let half = rot / 2;
    for j in 0..half {
        let a = x[j];
        let b = x[j + half];
        // rotate_half([a,b]) = [-b, a]
        x[j] = a * cos[j] - b * sin[j];
        x[j + half] = b * cos[j + half] + a * sin[j + half];
    }
    debug_assert!(rot <= hd);
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// RMSNorm по последней размерности с 1-центрированным весом (in place).
fn rmsnorm_1p_inplace(x: &mut [f32], w: &[f32], eps: f32) {
    let mut ss = 0.0f32;
    for &v in x.iter() {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    for (i, v) in x.iter_mut().enumerate() {
        *v = *v * inv * (1.0 + w[i]);
    }
}

/// QSA-маска: `true` — токен виден запросу `t` (пересекается с каузальной).
#[allow(clippy::too_many_arguments)]
pub fn qsa_mask(
    q: &[f32],     // [t, idx_heads, idx_dim] — ПОСЛЕ q_layernorm
    k: &[f32],     // [t, idx_dim] — сырые ключи (до нормы и RoPE)
    k_ln: &[f32],  // [idx_dim]
    cos: &[f32],   // [t, rot]
    sin: &[f32],
    t: usize,
    idx_heads: usize,
    idx_dim: usize,
    ratio: usize,
    budget: usize,
    eps: f32,
) -> Vec<bool> {
    let block_topk = budget / ratio;
    // cos/sin — полная таблица [t, rot], не одна позиция.
    let rot = cos.len() / t;
    let scale = 1.0 / (idx_dim as f32).sqrt();
    let mut mask = vec![false; t * t];
    for qt in 0..t {
        let visible = qt + 1;
        let blocks = visible / ratio;
        // Ключи блоков: пулинг средним, k_layernorm, RoPE от начала блока.
        let mut pooled: Vec<f32> = Vec::with_capacity(blocks * idx_dim);
        for b in 0..blocks {
            let start = b * ratio;
            let mut acc = vec![0.0f32; idx_dim];
            for r in start..start + ratio {
                for d in 0..idx_dim {
                    acc[d] += k[r * idx_dim + d];
                }
            }
            for v in acc.iter_mut() {
                *v /= ratio as f32;
            }
            rmsnorm_1p_inplace(&mut acc, k_ln, eps);
            rope_head(&mut acc, &cos[start * rot..(start + 1) * rot], &sin[start * rot..(start + 1) * rot], idx_dim);
            pooled.extend_from_slice(&acc);
        }
        // Счёт по головам: Σ relu(q·pooled)/√d
        let mut scores = vec![0.0f32; blocks];
        for h in 0..idx_heads {
            let qh = &q[(qt * idx_heads + h) * idx_dim..(qt * idx_heads + h + 1) * idx_dim];
            for b in 0..blocks {
                let pb = &pooled[b * idx_dim..(b + 1) * idx_dim];
                let mut dot = 0.0f32;
                for d in 0..idx_dim {
                    dot += qh[d] * pb[d];
                }
                scores[b] += dot.max(0.0);
            }
        }
        for s in scores.iter_mut() {
            *s *= scale;
        }
        // top-k блоков (по убыванию; устойчиво при равных — по индексу)
        let take = block_topk.min(blocks);
        let mut order: Vec<usize> = (0..blocks).collect();
        order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        for &b in order.iter().take(take) {
            let start = b * ratio;
            for r in start..start + ratio {
                mask[qt * t + r] = true;
            }
        }
        // Хвост: неполный последний блок
        for r in blocks * ratio..visible {
            mask[qt * t + r] = true;
        }
    }
    mask
}

/// Полный attention-слой: `x` [t, hidden] → [t, hidden].
#[allow(clippy::too_many_arguments)]
pub struct AttnWeights<'a> {
    pub q_proj: &'a [f32],      // [n_heads*2*hd, hidden]
    pub k_proj: &'a [f32],      // [n_kv*hd, hidden]
    pub v_proj: &'a [f32],      // [n_kv*hd, hidden]
    pub o_proj: &'a [f32],      // [hidden, n_heads*hd]
    pub q_norm: &'a [f32],      // [hd]
    pub k_norm: &'a [f32],      // [hd]
    pub index_qk_proj: &'a [f32], // [(idx_heads+idx_kv)*idx_dim, hidden]
    pub index_q_ln: &'a [f32],
    pub index_k_ln: &'a [f32],
    pub n_heads: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub idx_heads: usize,
    pub idx_kv: usize,
    pub idx_dim: usize,
    pub idx_budget: usize,
    pub idx_ratio: usize,
    pub partial: f32,
    pub theta: f64,
    pub eps: f32,
}

fn matvec(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += x[i] * w[o * in_dim + i];
        }
        y[o] = acc;
    }
    y
}

pub fn attention_forward(w: &AttnWeights<'_>, x: &[f32], t: usize, hidden: usize) -> Vec<f32> {
    let (cos, sin) = rope_tables(t, w.hd, w.partial, w.theta);
    let rot = cos.len() / t;
    // q: на голову 2*hd (query|gate); gate — [t, n_heads*hd]
    let mut q = vec![0.0f32; t * w.n_heads * w.hd];
    let mut gate = vec![0.0f32; t * w.n_heads * w.hd];
    let mut k = vec![0.0f32; t * w.n_kv * w.hd];
    let mut v = vec![0.0f32; t * w.n_kv * w.hd];
    let mut idx_q = vec![0.0f32; t * w.idx_heads * w.idx_dim];
    let mut idx_k = vec![0.0f32; t * w.idx_kv * w.idx_dim];
    for r in 0..t {
        let row = &x[r * hidden..(r + 1) * hidden];
        let qp = matvec(row, w.q_proj, w.n_heads * 2 * w.hd, hidden);
        for h in 0..w.n_heads {
            for d in 0..w.hd {
                q[(r * w.n_heads + h) * w.hd + d] = qp[h * 2 * w.hd + d];
                gate[(r * w.n_heads + h) * w.hd + d] = qp[h * 2 * w.hd + w.hd + d];
            }
        }
        let kp = matvec(row, w.k_proj, w.n_kv * w.hd, hidden);
        let vp = matvec(row, w.v_proj, w.n_kv * w.hd, hidden);
        k[r * w.n_kv * w.hd..(r + 1) * w.n_kv * w.hd].copy_from_slice(&kp);
        v[r * w.n_kv * w.hd..(r + 1) * w.n_kv * w.hd].copy_from_slice(&vp);
        let ip = matvec(
            row,
            w.index_qk_proj,
            (w.idx_heads + w.idx_kv) * w.idx_dim,
            hidden,
        );
        for h in 0..w.idx_heads {
            for d in 0..w.idx_dim {
                idx_q[(r * w.idx_heads + h) * w.idx_dim + d] = ip[h * w.idx_dim + d];
            }
        }
        for h in 0..w.idx_kv {
            for d in 0..w.idx_dim {
                idx_k[(r * w.idx_kv + h) * w.idx_dim + d] =
                    ip[(w.idx_heads + h) * w.idx_dim + d];
            }
        }
    }
    // нормы голов q/k, RoPE
    for r in 0..t {
        for h in 0..w.n_heads {
            let off = (r * w.n_heads + h) * w.hd;
            rmsnorm_1p_inplace(&mut q[off..off + w.hd], w.q_norm, w.eps);
            rope_head(&mut q[off..off + w.hd], &cos[r * rot..(r + 1) * rot], &sin[r * rot..(r + 1) * rot], w.hd);
        }
        for h in 0..w.n_kv {
            let off = (r * w.n_kv + h) * w.hd;
            rmsnorm_1p_inplace(&mut k[off..off + w.hd], w.k_norm, w.eps);
            rope_head(&mut k[off..off + w.hd], &cos[r * rot..(r + 1) * rot], &sin[r * rot..(r + 1) * rot], w.hd);
        }
        for h in 0..w.idx_heads {
            let off = (r * w.idx_heads + h) * w.idx_dim;
            rmsnorm_1p_inplace(&mut idx_q[off..off + w.idx_dim], w.index_q_ln, w.eps);
            rope_head(
                &mut idx_q[off..off + w.idx_dim],
                &cos[r * rot..(r + 1) * rot],
                &sin[r * rot..(r + 1) * rot],
                w.idx_dim,
            );
        }
    }
    let mask = qsa_mask(
        &idx_q,
        &idx_k,
        w.index_k_ln,
        &cos,
        &sin,
        t,
        w.idx_heads,
        w.idx_dim,
        w.idx_ratio,
        w.idx_budget,
        w.eps,
    );
    // GQA: kv-голова h обслуживает n_heads/n_kv q-голов
    let rep = w.n_heads / w.n_kv;
    let scale = 1.0 / (w.hd as f32).sqrt();
    let mut attn_out = vec![0.0f32; t * w.n_heads * w.hd];
    let mut probs = vec![0.0f32; t];
    for r in 0..t {
        for h in 0..w.n_heads {
            let kvh = h / rep;
            let qoff = (r * w.n_heads + h) * w.hd;
            // каузальная ∩ QSA
            let mut visible: Vec<usize> = (0..=r).filter(|&c| mask[r * t + c]).collect();
            if visible.is_empty() {
                visible.push(r);
            }
            let mut maxs = f32::NEG_INFINITY;
            for (i, &c) in visible.iter().enumerate() {
                let koff = (c * w.n_kv + kvh) * w.hd;
                let mut dot = 0.0f32;
                for d in 0..w.hd {
                    dot += q[qoff + d] * k[koff + d];
                }
                let s = dot * scale;
                probs[i] = s;
                maxs = maxs.max(s);
            }
            let mut sum = 0.0f32;
            for i in 0..visible.len() {
                probs[i] = (probs[i] - maxs).exp();
                sum += probs[i];
            }
            let inv = 1.0 / sum;
            let mut o = vec![0.0f32; w.hd];
            for (i, &c) in visible.iter().enumerate() {
                let p = probs[i] * inv;
                let voff = (c * w.n_kv + kvh) * w.hd;
                for d in 0..w.hd {
                    o[d] += p * v[voff + d];
                }
            }
            for d in 0..w.hd {
                attn_out[qoff + d] = o[d] * sigmoid(gate[qoff + d]);
            }
        }
    }
    let mut y = vec![0.0f32; t * hidden];
    for r in 0..t {
        let row = &attn_out[r * w.n_heads * w.hd..(r + 1) * w.n_heads * w.hd];
        let o = matvec(row, w.o_proj, hidden, w.n_heads * w.hd);
        y[r * hidden..(r + 1) * hidden].copy_from_slice(&o);
    }
    y
}
