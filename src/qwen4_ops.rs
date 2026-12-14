//! Хостовые (f32) эталоны блоков Qwen4 (M2.4): гипер-связи и PLE.
//!
//! Зачем отдельно от device-пути: каждый блок сверяется поэлементно с
//! reference-моделью на малой конфигурации (`scripts/qwen4_blocks_ref.py`,
//! фикстура `tests/data/qwen4/blocks.json`), а device-ядра потом сверяются
//! с ЭТИМИ функциями. Математика снята с `transformers.qwen4_exp`:
//!
//! * RMSNorm в этой модели 1-центрированный: `y = n * (1 + w)`;
//! * GatedResidual: `n = norm_group(x)`; `mix = σ(up·silu(down·n / hc))`;
//!   `mixed = mean_g(mix_g * n_g)`; `inj = 2σ(inject·n / hc)`;
//! * PLE: `key = norm_key(Wk·emb)`, `q = norm_query(x)`,
//!   `g = sign(g̃)·√|g̃|`, `g̃ = Σ_h key·q / √hidden`, `v = σ(g)·Wv·emb`,
//!   `out = v + silu(depthwise conv_dilate(norm_conv(v)))`.

/// RMSNorm с группировкой по `group` элементов и 1-центрированным весом:
/// `y = x̂ * (1 + w)`, `x̂ = x / sqrt(mean(x²) + eps)` внутри группы.
pub fn rmsnorm_grouped_1p(
    x: &[f32],
    w: &[f32],
    rows: usize,
    width: usize,
    group: usize,
    eps: f32,
    out: &mut [f32],
) {
    debug_assert_eq!(x.len(), rows * width);
    debug_assert_eq!(w.len(), width);
    debug_assert!(width % group == 0);
    let groups = width / group;
    for r in 0..rows {
        for g in 0..groups {
            let base = r * width + g * group;
            let mut ss = 0.0f32;
            for i in 0..group {
                let v = x[base + i];
                ss += v * v;
            }
            let inv = 1.0 / (ss / group as f32 + eps).sqrt();
            for i in 0..group {
                let wj = g * group + i; // вес повторяется на каждой строке
                out[base + i] = x[base + i] * inv * (1.0 + w[wj]);
            }
        }
    }
}

/// Обычная (негрупповая) RMSNorm с 1-центрированным весом — для норм голов.
pub fn rmsnorm_1p(x: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
    let mut ss = 0.0f32;
    for &v in x {
        ss += v * v;
    }
    let inv = 1.0 / (ss / x.len() as f32 + eps).sqrt();
    x.iter().enumerate().map(|(i, &v)| v * inv * (1.0 + w[i])).collect()
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

/// `y = x · wᵀ` для строки: w — [out, in] row-major.
fn matvec(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let row = &w[o * in_dim..(o + 1) * in_dim];
        let mut acc = 0.0f32;
        for i in 0..in_dim {
            acc += x[i] * row[i];
        }
        y[o] = acc;
    }
    y
}

/// Веса одной гипер-связи (inject отсутствует у финального микшера).
pub struct GatedResidualW<'a> {
    pub hc_norm: &'a [f32],
    pub down: &'a [f32],
    pub up: &'a [f32],
    pub inject: Option<&'a [f32]>,
}

/// Гипер-связь по структурным весам; без `inject` — только `mixed`.
pub fn gated_residual_w(
    w: &GatedResidualW<'_>,
    x: &[f32],
    t: usize,
    h: usize,
    hc: usize,
    lowrank: usize,
    eps: f32,
) -> (Vec<f32>, Option<Vec<f32>>) {
    let inject_dummy = vec![0.0f32; hc * hc * h];
    let inject = w.inject.unwrap_or(&inject_dummy);
    let out = gated_residual(x, t, h, hc, lowrank, w.hc_norm, w.down, w.up, inject, eps);
    if w.inject.is_some() {
        (out.mixed, Some(out.injection))
    } else {
        (out.mixed, None)
    }
}

/// Результат гипер-связи (одного вызова GatedResidual).
pub struct GatedResidualOut {
    pub mixed: Vec<f32>,
    pub injection: Vec<f32>,
}

/// Гипер-связь: вход `x[t, hc·h]` (hc потоков остатка), выход — примешанный
/// вход `[t, h]` и веса инъекции `[t, hc]` (по одному на поток).
#[allow(clippy::too_many_arguments)]
pub fn gated_residual(
    x: &[f32],
    t: usize,
    h: usize,
    hc: usize,
    lowrank: usize,
    hc_norm: &[f32],
    down: &[f32],
    up: &[f32],
    inject: &[f32],
    eps: f32,
) -> GatedResidualOut {
    let width = hc * h;
    let mut normed = vec![0.0f32; t * width];
    rmsnorm_grouped_1p(x, hc_norm, t, width, h, eps, &mut normed);
    let mut mixed = vec![0.0f32; t * h];
    let mut injection = vec![0.0f32; t * hc];
    for r in 0..t {
        let row = &normed[r * width..(r + 1) * width];
        // down: [lowrank, hc*h]; up: [hc*h, lowrank]; inject: [hc, hc*h]
        let mut d = matvec(row, down, lowrank, width);
        for v in &mut d {
            *v = silu(*v / hc as f32);
        }
        let mut mix = matvec(&d, up, width, lowrank);
        for v in &mut mix {
            *v = sigmoid(*v);
        }
        let inj = matvec(row, inject, hc, width);
        for (g, v) in inj.iter().enumerate() {
            injection[r * hc + g] = 2.0 * sigmoid(*v / hc as f32);
        }
        for stream in 0..hc {
            for i in 0..h {
                mixed[r * h + i] += mix[stream * h + i] * row[stream * h + i] / hc as f32;
            }
        }
    }
    GatedResidualOut { mixed, injection }
}

/// PLE-слой: выход `[t, hc·h]` (прибавляется к гипер-входам до аттеншна).
#[allow(clippy::too_many_arguments)]
pub struct PleWeights<'a> {
    pub key_proj: &'a [f32],   // [hc*h, ple_dim]
    pub value_proj: &'a [f32], // [h, ple_dim]
    pub norm_key: &'a [f32],   // [hc*h]
    pub norm_query: &'a [f32], // [hc*h]
    pub norm_conv: &'a [f32],  // [hc*h]
    pub conv: &'a [f32],       // [hc*h, 1, K]
    pub conv_k: usize,
    pub conv_dilation: usize,
}

/// `hidden_in`: [t, hc*h]; `emb`: [t, ple_dim] (уже собранный gather).
pub fn ple_forward(
    w: &PleWeights<'_>,
    hidden_in: &[f32],
    emb: &[f32],
    t: usize,
    h: usize,
    hc: usize,
    ple_dim: usize,
    eps: f32,
) -> Vec<f32> {
    let width = hc * h;
    // key = norm_key(Wk · emb); q = norm_query(hidden_in)
    let mut key = vec![0.0f32; t * width];
    let mut q = vec![0.0f32; t * width];
    for r in 0..t {
        let e = &emb[r * ple_dim..(r + 1) * ple_dim];
        let k = matvec(e, w.key_proj, width, ple_dim);
        key[r * width..(r + 1) * width].copy_from_slice(&k);
    }
    let mut key_n = vec![0.0f32; t * width];
    rmsnorm_grouped_1p(&key, w.norm_key, t, width, h, eps, &mut key_n);
    rmsnorm_grouped_1p(hidden_in, w.norm_query, t, width, h, eps, &mut q);
    // gate[stream] = sign(g)·√|g|, g = Σ_i key_n·q / √h
    let scale = 1.0 / (h as f32).sqrt();
    let mut gated = vec![0.0f32; t * width]; // [t, hc, h] → flatten
    for r in 0..t {
        let e = &emb[r * ple_dim..(r + 1) * ple_dim];
        let value = matvec(e, w.value_proj, h, ple_dim);
        for stream in 0..hc {
            let mut g = 0.0f32;
            for i in 0..h {
                g += key_n[r * width + stream * h + i] * q[r * width + stream * h + i];
            }
            g *= scale;
            let g = g.signum() * g.abs().max(1e-6).sqrt();
            let s = sigmoid(g);
            for i in 0..h {
                gated[r * width + stream * h + i] = s * value[i];
            }
        }
    }
    // norm_conv по всем потокам, затем depthwise dilated causal conv + silu
    let mut normed = vec![0.0f32; t * width];
    rmsnorm_grouped_1p(&gated, w.norm_conv, t, width, h, eps, &mut normed);
    let mut out = vec![0.0f32; t * width];
    let d = w.conv_dilation;
    let kk = w.conv_k;
    for r in 0..t {
        for c in 0..width {
            let mut acc = 0.0f32;
            for k in 0..kk {
                // xpad[t + k*d] после паддинга (kk-1)*d: источник t - (kk-1-k)*d
                let src = r as isize - ((kk - 1 - k) * d) as isize;
                if src >= 0 {
                    acc += w.conv[c * kk + k] * normed[src as usize * width + c];
                }
            }
            out[r * width + c] = gated[r * width + c] + silu(acc);
        }
    }
    out
}

/// Веса MoE-блока (в f32; на устройстве эксперты — упакованные банки).
pub struct MoeWeights<'a> {
    pub gate: &'a [f32],          // [E, hidden]
    pub gate_up: &'a [f32],       // [E, 2*inter, hidden]
    pub down: &'a [f32],          // [E, hidden, inter]
    pub shared_gate: &'a [f32],   // [shared_inter, hidden]
    pub shared_up: &'a [f32],     // [shared_inter, hidden]
    pub shared_down: &'a [f32],   // [hidden, shared_inter]
    pub shared_expert_gate: &'a [f32], // [1, hidden]
    pub n_experts: usize,
    pub top_k: usize,
    pub inter: usize,
    pub shared_inter: usize,
}

/// MoE-блок: `x` [t, hidden] → [t, hidden].
/// Роутер: softmax(f32) → top-k → ренорм; эксперты — silu(gate)*up → down,
/// взвешенная сумма; shared-эксперт гейтится `sigmoid(shared_expert_gate·x)`.
pub fn moe_forward(w: &MoeWeights<'_>, x: &[f32], t: usize, hidden: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; t * hidden];
    for r in 0..t {
        let row = &x[r * hidden..(r + 1) * hidden];
        // роутер
        let logits = matvec(row, w.gate, w.n_experts, hidden);
        let mut maxl = f32::NEG_INFINITY;
        for &v in &logits {
            maxl = maxl.max(v);
        }
        let mut probs: Vec<f32> = logits.iter().map(|&v| (v - maxl).exp()).collect();
        let sum: f32 = probs.iter().sum();
        for v in probs.iter_mut() {
            *v /= sum;
        }
        // top-k со стабильным порядком (по убыванию вероятности, затем индексу)
        let mut order: Vec<usize> = (0..w.n_experts).collect();
        order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
        let sel: Vec<usize> = order[..w.top_k].to_vec();
        let wsum: f32 = sel.iter().map(|&e| probs[e]).sum();
        // эксперты
        let mut acc = vec![0.0f32; hidden];
        for &e in &sel {
            let wt = probs[e] / wsum;
            let gu = &w.gate_up[e * 2 * w.inter * hidden..(e + 1) * 2 * w.inter * hidden];
            let dn = &w.down[e * hidden * w.inter..(e + 1) * hidden * w.inter];
            let mut act = vec![0.0f32; w.inter];
            for j in 0..w.inter {
                let mut g = 0.0f32;
                let mut u = 0.0f32;
                let gr = &gu[j * hidden..(j + 1) * hidden];
                let ur = &gu[(w.inter + j) * hidden..(w.inter + j + 1) * hidden];
                for i in 0..hidden {
                    g += row[i] * gr[i];
                    u += row[i] * ur[i];
                }
                act[j] = silu(g) * u;
            }
            for o in 0..hidden {
                let dr = &dn[o * w.inter..(o + 1) * w.inter];
                let mut v = 0.0f32;
                for j in 0..w.inter {
                    v += act[j] * dr[j];
                }
                acc[o] += wt * v;
            }
        }
        // shared-эксперт
        let mut sg = vec![0.0f32; w.shared_inter];
        let mut su = vec![0.0f32; w.shared_inter];
        for j in 0..w.shared_inter {
            let g = &w.shared_gate[j * hidden..(j + 1) * hidden];
            let u = &w.shared_up[j * hidden..(j + 1) * hidden];
            let (mut a, mut b) = (0.0f32, 0.0f32);
            for i in 0..hidden {
                a += row[i] * g[i];
                b += row[i] * u[i];
            }
            sg[j] = silu(a) * b;
            su[j] = 0.0;
        }
        let _ = su;
        let gate_scalar = {
            let g = w.shared_expert_gate;
            let mut v = 0.0f32;
            for i in 0..hidden {
                v += row[i] * g[i];
            }
            sigmoid(v)
        };
        for o in 0..hidden {
            let dr = &w.shared_down[o * w.shared_inter..(o + 1) * w.shared_inter];
            let mut v = 0.0f32;
            for j in 0..w.shared_inter {
                v += sg[j] * dr[j];
            }
            acc[o] += gate_scalar * v;
        }
        out[r * hidden..(r + 1) * hidden].copy_from_slice(&acc);
    }
    out
}
