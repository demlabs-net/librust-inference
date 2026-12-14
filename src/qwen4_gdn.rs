//! GDN (gated delta net) Qwen4, хостовый эталон f32 (M2.4b).
//!
//! Порт `torch_chunk_gated_delta_rule` из reference-модели (чистый torch, без
//! fla-ядер) + обвязка `Qwen4ExpTextGatedDeltaNet`: depthwise causal conv
//! (kernel 4, silu), beta/a-гейты, chunked delta rule (чанк 64), RMSNormGated
//! с СИГМОИДОМ (output_gate_type="sigmoid"; вес нормы обычный, не 1+w) и
//! out_proj. Сверка — `tests/qwen4_gdn.rs` против фикстуры reference-модели.

/// Активация гейта в RMSNormGated: `output_gate_type` конфига
/// ("sigmoid" в чекпойнте Qwen4; None → hidden_act "silu").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GateAct {
    Silu,
    Sigmoid,
}

/// Веса одного GDN-слоя.
pub struct GdnWeights<'a> {
    pub in_proj_qkv: &'a [f32], // [conv_dim, hidden]
    pub in_proj_z: &'a [f32],   // [value_dim, hidden]
    pub in_proj_b: &'a [f32],   // [v_heads, hidden]
    pub in_proj_a: &'a [f32],   // [v_heads, hidden]
    pub conv: &'a [f32],        // [conv_dim, 1, K]
    pub a_log: &'a [f32],       // [v_heads]
    pub dt_bias: &'a [f32],     // [v_heads]
    pub norm: &'a [f32],        // [v_dim]
    pub out_proj: &'a [f32],    // [hidden, value_dim]
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_k: usize,
    pub gate: GateAct,
}

fn silu(v: f32) -> f32 {
    v / (1.0 + (-v).exp())
}

fn sigmoid(v: f32) -> f32 {
    1.0 / (1.0 + (-v).exp())
}

fn softplus(v: f32) -> f32 {
    // torch: threshold 20 → линейно
    if v > 20.0 { v } else { v.exp().ln_1p() }
}

fn matvec(x: &[f32], w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; out_dim];
    for o in 0..out_dim {
        let mut acc = 0.0f32;
        let row = &w[o * in_dim..(o + 1) * in_dim];
        for i in 0..in_dim {
            acc += x[i] * row[i];
        }
        y[o] = acc;
    }
    y
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

/// Промежуточные величины GDN (для сверки с reference по стадиям).
#[derive(Debug, Clone)]
pub struct GdnRun {
    /// [t, conv_dim] после depthwise-свёртки и silu.
    pub conv: Vec<f32>,
    /// q/k/v/beta/g КАК ИХ ВИДИТ delta rule: q/k после repeat под v-головы,
    /// ещё БЕЗ l2-нормы и масштаба; g/beta [t, v_heads].
    pub q_raw: Vec<f32>,
    pub k_raw: Vec<f32>,
    pub v: Vec<f32>,
    pub beta: Vec<f32>,
    pub g: Vec<f32>,
    /// Выход delta rule [t, v_heads, v_dim] (до gated-нормы).
    pub core: Vec<f32>,
    /// Выход слоя [t, hidden].
    pub y: Vec<f32>,
}

/// Прямой проход GDN: `x` [t, hidden] → [t, hidden].
pub fn gdn_forward(
    w: &GdnWeights<'_>,
    x: &[f32],
    t: usize,
    hidden: usize,
    eps: f32,
    chunk: usize,
) -> Vec<f32> {
    gdn_run(w, x, t, hidden, eps, chunk).y
}

/// Полный проход GDN с промежуточными величинами.
pub fn gdn_run(
    w: &GdnWeights<'_>,
    x: &[f32],
    t: usize,
    hidden: usize,
    eps: f32,
    chunk: usize,
) -> GdnRun {
    let dk = w.k_dim;
    let dv = w.v_dim;
    let hk = w.k_heads;
    let hv = w.v_heads;
    let key_dim = hk * dk;
    let value_dim = hv * dv;
    let conv_dim = key_dim * 2 + value_dim;
    debug_assert_eq!(w.in_proj_qkv.len(), conv_dim * hidden);

    // 1) проекция qkv + depthwise causal conv (silu)
    let mut proj = vec![0.0f32; t * conv_dim];
    for r in 0..t {
        let row = &x[r * hidden..(r + 1) * hidden];
        let y = matvec(row, w.in_proj_qkv, conv_dim, hidden);
        proj[r * conv_dim..(r + 1) * conv_dim].copy_from_slice(&y);
    }
    let kk = w.conv_k;
    let mut mixed = vec![0.0f32; t * conv_dim];
    for r in 0..t {
        for c in 0..conv_dim {
            let mut acc = 0.0f32;
            for k in 0..kk {
                let src = r as isize - (kk - 1 - k) as isize;
                if src >= 0 {
                    acc += w.conv[c * kk + k] * proj[src as usize * conv_dim + c];
                }
            }
            mixed[r * conv_dim + c] = silu(acc);
        }
    }

    // 2) q/k/v, z, beta, decay
    let mut q = vec![0.0f32; t * hv * dk];
    let mut kk_ = vec![0.0f32; t * hv * dk];
    let mut v = vec![0.0f32; t * hv * dv];
    let mut z = vec![0.0f32; t * hv * dv];
    let mut beta = vec![0.0f32; t * hv];
    let mut g = vec![0.0f32; t * hv];
    let groups = hv / hk;
    for r in 0..t {
        let row = &mixed[r * conv_dim..(r + 1) * conv_dim];
        let qkv = &row[..2 * key_dim + value_dim];
        for h in 0..hk {
            for gh in 0..groups {
                let th = h * groups + gh; // repeat_interleave
                for d in 0..dk {
                    q[(r * hv + th) * dk + d] = qkv[h * dk + d];
                    kk_[(r * hv + th) * dk + d] = qkv[key_dim + h * dk + d];
                }
            }
        }
        for h in 0..hv {
            for d in 0..dv {
                v[(r * hv + h) * dv + d] = qkv[2 * key_dim + h * dv + d];
            }
        }
        let xrow = &x[r * hidden..(r + 1) * hidden];
        let zr = matvec(xrow, w.in_proj_z, value_dim, hidden);
        let br = matvec(xrow, w.in_proj_b, hv, hidden);
        let ar = matvec(xrow, w.in_proj_a, hv, hidden);
        for h in 0..hv {
            for d in 0..dv {
                z[(r * hv + h) * dv + d] = zr[h * dv + d];
            }
            beta[r * hv + h] = sigmoid(br[h]);
            g[r * hv + h] = -w.a_log[h].exp() * softplus(ar[h] + w.dt_bias[h]);
        }
    }

    // Снимок «как видит delta rule» — до l2-нормы и масштаба q.
    let q_raw = q.clone();
    let k_raw = kk_.clone();

    // 3) L2-норма q/k по головам и масштаб q
    let scale = 1.0 / (dk as f32).sqrt();
    for r in 0..t {
        for h in 0..hv {
            for buf in [&mut q, &mut kk_] {
                let off = (r * hv + h) * dk;
                let mut ss = 0.0f32;
                for d in 0..dk {
                    ss += buf[off + d] * buf[off + d];
                }
                let inv = 1.0 / (ss + 1e-6).sqrt();
                for d in 0..dk {
                    buf[off + d] *= inv;
                }
            }
            let off = (r * hv + h) * dk;
            for d in 0..dk {
                q[off + d] *= scale;
            }
        }
    }

    // 4) chunked delta rule (чанк 64, паддинг нулями)
    let pad = (chunk - t % chunk) % chunk;
    let total = t + pad;
    let nch = total / chunk;
    let mut out = vec![0.0f32; t * hv * dv];
    // состояние на голову: [dk, dv]
    let mut state = vec![0.0f32; hv * dk * dv];
    for ch in 0..nch {
        let lo = ch * chunk;
        let hi = lo + chunk;
        for h in 0..hv {
            // cum_decay внутри чанка
            let mut cum = vec![0.0f32; chunk];
            let mut acc = 0.0f32;
            for j in 0..chunk {
                let r = lo + j;
                acc += if r < t { g[r * hv + h] } else { 0.0 };
                cum[j] = acc;
            }
            // ut = (k_beta·k^T) ⊙ pair ; intra = (q·k^T) ⊙ pair
            let mut ut = vec![0.0f32; chunk * chunk];
            let mut intra = vec![0.0f32; chunk * chunk];
            for i in 0..chunk {
                let ri = lo + i;
                if ri >= t {
                    continue; // паддинг: строка нулевая (k_beta=0, v_beta=0)
                }
                let bri = beta[ri * hv + h];
                let qoff = (ri * hv + h) * dk;
                for j in 0..=i {
                    let rj = lo + j;
                    if rj >= t {
                        continue;
                    }
                    let pair = (cum[i] - cum[j]).exp();
                    let koff = (rj * hv + h) * dk;
                    let mut utv = 0.0f32;
                    let mut intrav = 0.0f32;
                    for d in 0..dk {
                        let kj = kk_[koff + d];
                        utv += kk_[qoff + d] * bri * kj;
                        intrav += q[qoff + d] * kj;
                    }
                    ut[i * chunk + j] = utv * pair;
                    intra[i * chunk + j] = intrav * pair;
                }
            }
            // v_beta и decayed_k_beta (строки чанка)
            let mut vb = vec![0.0f32; chunk * dv];
            let mut dkb = vec![0.0f32; chunk * dk];
            for i in 0..chunk {
                let r = lo + i;
                if r >= t {
                    continue;
                }
                let b = beta[r * hv + h];
                for d in 0..dv {
                    vb[i * dv + d] = v[(r * hv + h) * dv + d] * b;
                }
                let e = cum[i].exp();
                for d in 0..dk {
                    dkb[i * dk + d] = kk_[(r * hv + h) * dk + d] * b * e;
                }
            }
            // forward substitution: U X = RHS (unit lower triangular)
            let solve = |ut: &[f32], rhs: &[f32], cols: usize| -> Vec<f32> {
                let mut x = vec![0.0f32; chunk * cols];
                for i in 0..chunk {
                    for c in 0..cols {
                        let mut s = rhs[i * cols + c];
                        for j in 0..i {
                            s -= ut[i * chunk + j] * x[j * cols + c];
                        }
                        x[i * cols + c] = s; // диагональ = 1
                    }
                }
                x
            };
            let new_values = solve(&ut, &vb, dv);
            let k_cumdecay = solve(&ut, &dkb, dk);
            // q *= exp(cum); k *= exp(cum_last - cum); chunk_decay = exp(cum_last)
            let cdec = cum[chunk - 1].exp();
            let mut qd = vec![0.0f32; chunk * dk];
            let mut km = vec![0.0f32; chunk * dk];
            for i in 0..chunk {
                let r = lo + i;
                if r >= t {
                    continue;
                }
                let eq = cum[i].exp();
                let ek = (cum[chunk - 1] - cum[i]).exp();
                for d in 0..dk {
                    qd[i * dk + d] = q[(r * hv + h) * dk + d] * eq;
                    km[i * dk + d] = kk_[(r * hv + h) * dk + d] * ek;
                }
            }
            // v_new = new_values - k_cumdecay @ S; out = q @ S + intra @ v_new
            let s = &mut state[h * dk * dv..(h + 1) * dk * dv];
            let mut v_new = vec![0.0f32; chunk * dv];
            for i in 0..chunk {
                for c in 0..dv {
                    let mut acc = new_values[i * dv + c];
                    for d in 0..dk {
                        acc -= k_cumdecay[i * dk + d] * s[d * dv + c];
                    }
                    v_new[i * dv + c] = acc;
                }
            }
            let mut o = vec![0.0f32; chunk * dv];
            for i in 0..chunk {
                for c in 0..dv {
                    let mut acc = 0.0f32;
                    for d in 0..dk {
                        acc += qd[i * dk + d] * s[d * dv + c];
                    }
                    o[i * dv + c] = acc;
                }
            }
            for i in 0..chunk {
                for j in 0..chunk {
                    let a = intra[i * chunk + j];
                    if a != 0.0 {
                        for c in 0..dv {
                            o[i * dv + c] += a * v_new[j * dv + c];
                        }
                    }
                }
            }
            // S = S*cdec + k^T @ v_new
            for d in 0..dk {
                for c in 0..dv {
                    let mut upd = 0.0f32;
                    for i in 0..chunk {
                        upd += km[i * dk + d] * v_new[i * dv + c];
                    }
                    s[d * dv + c] = s[d * dv + c] * cdec + upd;
                }
            }
            for i in 0..chunk {
                let r = lo + i;
                if r >= t {
                    break;
                }
                for c in 0..dv {
                    out[(r * hv + h) * dv + c] = o[i * dv + c];
                }
            }
        }
    }

    // 5) RMSNormGated (сигмоид по z) по каждой (t, head) и out_proj
    let mut core = vec![0.0f32; t * value_dim];
    for r in 0..t {
        for h in 0..hv {
            let off = (r * hv + h) * dv;
            let mut ss = 0.0f32;
            for c in 0..dv {
                ss += out[off + c] * out[off + c];
            }
            let inv = 1.0 / (ss / dv as f32 + eps).sqrt();
            for c in 0..dv {
                let gz = match w.gate {
                    GateAct::Sigmoid => sigmoid(z[off + c]),
                    GateAct::Silu => silu(z[off + c]),
                };
                core[r * value_dim + h * dv + c] = out[off + c] * inv * w.norm[c] * gz;
            }
        }
    }
    let mut y = vec![0.0f32; t * hidden];
    for r in 0..t {
        let row = &core[r * value_dim..(r + 1) * value_dim];
        let o = matvec(row, w.out_proj, hidden, value_dim);
        y[r * hidden..(r + 1) * hidden].copy_from_slice(&o);
    }
    GdnRun {
        conv: mixed,
        q_raw: q_raw,
        k_raw: k_raw,
        v,
        beta,
        g,
        core: out,
        y,
    }
}
