//! Host-f32 референсные реализации операций Inkling (дефолты трейта
//! [`super::Backend`]). Вынесены из `backend.rs`, чтобы трейт-гот-объект не
//! раздувался: бэкенды без устройства-ядра (CPU) используют эти формулы как
//! эталон, GPU-бэкенды переопределяют методы.

use super::{Backend, Tensor};
use crate::error::BackendError;

pub(super) fn rel_table<B: Backend + ?Sized>(
    b: &B,
    r: &Tensor,
    bias: &Tensor,
    sink: &Tensor,
    nr: usize,
    x_ext: usize,
) -> Result<Tensor, BackendError> {
    let (t, hnr) = (r.shape()[0], r.shape()[1]);
    let h = hnr / nr;
    let (rv, bv, sv) = (b.to_cpu_f32(r)?, b.to_cpu_f32(bias)?, b.to_cpu_f32(sink)?);
    let mut table = vec![0.0f32; (x_ext + 1) * h * t];
    for x in 0..=x_ext {
        for hh in 0..h {
            for j in 0..t {
                let mut acc = 0.0f32;
                if x < x_ext {
                    for rr in 0..nr {
                        acc += bv[x * nr + rr] * rv[j * hnr + hh * nr + rr];
                    }
                }
                table[(x * h + hh) * t + j] = acc - sv[j * h + hh];
            }
        }
    }
    b.from_cpu_f32(&table, vec![x_ext + 1, h, t])
}

pub(super) fn conv<B: Backend + ?Sized>(
    b: &B,
    x: &Tensor,
    w: &Tensor,
    dyn_taps: Option<&Tensor>,
    state: &Tensor,
) -> Result<(Tensor, Tensor), BackendError> {
    let (t, c) = (x.shape()[0], x.shape()[1]);
    let k = w.shape()[1];
    let k1 = k - 1;
    let (xv, wv, sv) = (b.to_cpu_f32(x)?, b.to_cpu_f32(w)?, b.to_cpu_f32(state)?);
    let dv = match dyn_taps {
        Some(d) => Some(b.to_cpu_f32(d)?),
        None => None,
    };
    let hkv = dv.as_ref().map(|d| d.len() / (k * t)).unwrap_or(0);
    let at = |ch: usize, p: usize| -> f32 {
        if p < k1 {
            sv[ch * k1 + p]
        } else {
            xv[(p - k1) * c + ch]
        }
    };
    let mut y = vec![0.0f32; t * c];
    for tt in 0..t {
        for ch in 0..c {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += wv[ch * k + j] * at(ch, tt + j);
            }
            if let Some(d) = &dv {
                // d — time-major [t, k·hkv]; строка = lag + k·head
                // (llama.cpp: reshape_3d(dynamic, k, hkv) → lag быстрее)
                let head = ch / (c / hkv);
                for lag in 0..k {
                    acc += d[tt * (k * hkv) + head * k + lag] * at(ch, tt + k - 1 - lag);
                }
            }
            y[tt * c + ch] = acc;
        }
    }
    let denom = (k + if dv.is_some() { k } else { 0 } + 1) as f32;
    let inv = 1.0 / denom.sqrt();
    for tt in 0..t {
        for ch in 0..c {
            y[tt * c + ch] = (xv[tt * c + ch] + y[tt * c + ch]) * inv;
        }
    }
    let mut ns = vec![0.0f32; c * k1];
    for ch in 0..c {
        for j in 0..k1 {
            ns[ch * k1 + j] = at(ch, t + j);
        }
    }
    let shape = x.shape().to_vec();
    Ok((
        b.from_cpu_f32(&y, shape)?,
        b.from_cpu_f32(&ns, vec![c, k1])?,
    ))
}

pub(super) fn control<B: Backend + ?Sized>(
    b: &B,
    cur: &Tensor,
    msg: &Tensor,
    down: &Tensor,
    gain: &Tensor,
    forget: &Tensor,
) -> Result<Tensor, BackendError> {
    const EPS: f32 = 1e-6;
    let (t, e) = (cur.shape()[0], cur.shape()[1]);
    let rank = gain.shape()[1];
    let (cv, mv, dv, gv, fv) = (
        b.to_cpu_f32(cur)?,
        b.to_cpu_f32(msg)?,
        b.to_cpu_f32(down)?,
        b.to_cpu_f32(gain)?,
        b.to_cpu_f32(forget)?,
    );
    let mut y = vec![0.0f32; t * e];
    for j in 0..t {
        let mut ss = 0.0f32;
        for i in 0..e {
            ss += cv[j * e + i] * cv[j * e + i];
        }
        let inv = 1.0 / (ss / e as f32 + EPS).sqrt();
        let mut ss2 = 0.0f32;
        for i in 0..e {
            ss2 += mv[j * e + i] * mv[j * e + i];
        }
        let inv2 = 1.0 / (ss2 / e as f32 + EPS).sqrt();
        let mut z = vec![0.0f32; rank];
        for r in 0..rank {
            let wr = &dv[r * 2 * e..(r + 1) * 2 * e];
            for (i, gc) in (0..e)
                .map(|i| (i, cv[j * e + i] * inv))
                .chain((0..e).map(|i| (e + i, mv[j * e + i] * inv2)))
            {
                z[r] += wr[i] * gc;
            }
        }
        for i in 0..e {
            let mut gz = 0.0f32;
            let mut fz = 0.0f32;
            for r in 0..rank {
                gz += gv[i * rank + r] * z[r];
                fz += fv[i * rank + r] * z[r];
            }
            let (g_v, f_v) = (gz.tanh(), fz.tanh());
            let c = cv[j * e + i];
            y[j * e + i] = c - f_v * c + g_v * mv[j * e + i];
        }
    }
    b.from_cpu_f32(&y, cur.shape().to_vec())
}

pub(super) fn mix<B: Backend + ?Sized>(
    b: &B,
    states: &Tensor,
    query: &Tensor,
    pick: Option<usize>,
) -> Result<Tensor, BackendError> {
    const EPS: f32 = 1e-6;
    // раскладка — [n, T, E]: сначала токены, затем эмбеддинг
    let ns = states.shape()[0];
    let (t, e) = (states.shape()[1], states.shape()[2]);
    let nq = query.shape()[0];
    let (sv, qv) = (b.to_cpu_f32(states)?, b.to_cpu_f32(query)?);
    // Нормировка по E на каждый токен (оси [si][j]) — как rms_nw по оси 0.
    let mut sn = vec![0.0f32; ns * t * e];
    for si in 0..ns {
        for j in 0..t {
            let base = si * e * t + j * e;
            let mut ss = 0.0f32;
            for i in 0..e {
                ss += sv[base + i] * sv[base + i];
            }
            let inv = 1.0 / (ss / e as f32 + EPS).sqrt();
            for i in 0..e {
                sn[(si * t + j) * e + i] = sv[base + i] * inv;
            }
        }
    }
    let scale = 1.0 / (e as f32).sqrt();
    let mut out = vec![0.0f32; nq * t * e];
    for j in 0..t {
        for qq in 0..nq {
            // логиты <s, q>/sqrt(E) по состояниям
            let mut logits = vec![0.0f32; ns];
            let mut m = f32::NEG_INFINITY;
            for si in 0..ns {
                let mut dot = 0.0f32;
                let sb = (si * t + j) * e;
                let qb = qq * e; // запрос общий на токены: [nq, E]
                for i in 0..e {
                    dot += sn[sb + i] * qv[qb + i];
                }
                logits[si] = dot * scale;
                m = m.max(logits[si]);
            }
            let mut sum = 0.0f32;
            let mut a = vec![0.0f32; ns];
            for si in 0..ns {
                a[si] = (logits[si] - m).exp();
                sum += a[si];
            }
            let zinv = 1.0 / sum;
            for si in 0..ns {
                let w = a[si] * zinv;
                let sb = (si * t + j) * e;
                let ob = (qq * t + j) * e; // выход — [nq, T, E]
                for i in 0..e {
                    out[ob + i] += w * sn[sb + i];
                }
            }
        }
    }
    // раскладка входа и выхода — [n, T, E] (time-major на запрос/состояние)
    match pick {
        Some(p) => {
            if p >= nq {
                return Err(BackendError::Shape(format!(
                    "inkling_mix: pick={p} при nq={nq}"
                )));
            }
            let base = p * t * e;
            b.from_cpu_f32(&out[base..base + t * e], vec![t, e])
        }
        None => b.from_cpu_f32(&out, vec![nq, t, e]),
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attn<B: Backend + ?Sized>(
    b: &B,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    table: &Tensor,
    h: usize,
    hkv: usize,
    d: usize,
    x_ext: usize,
    pos0: usize,
    t: usize,
    window: Option<usize>,
    s_keys: usize,
) -> Result<Tensor, BackendError> {
    let g = hkv * d;
    let (qv, kv, vv, tv) = (
        b.to_cpu_f32(q)?,
        b.to_cpu_f32(k)?,
        b.to_cpu_f32(v)?,
        b.to_cpu_f32(table)?,
    );
    let s = s_keys;
    let scale = 1.0 / (d as f32).sqrt();
    let mut o = vec![0.0f32; t * h * d];
    for hh in 0..h {
        let kvh = hh * hkv / h; // GQA-отображение
        for j in 0..t {
            let pos_q = pos0 + j;
            let mut m_logit = f32::NEG_INFINITY;
            let mut scores = vec![0.0f32; s];
            for kv_pos in 0..s {
                let dist = pos_q as i64 - kv_pos as i64;
                let visible = dist >= 0 && !window.map(|w| (dist as usize) >= w).unwrap_or(false);
                let sc = if visible {
                    let base = kv_pos * g + kvh * d;
                    let mut dot = 0.0f32;
                    for i in 0..d {
                        dot += qv[j * h * d + hh * d + i] * kv[base + i];
                    }
                    let idx = (dist as usize).min(x_ext);
                    // llama.cpp кладёт таблицу в kq_mask (dense_bias_mask),
                    // а soft_max_ext масштабирует только x: bias и sink
                    // НЕ масштабируются на 1/sqrt(d).
                    dot * scale + tv[(idx * h + hh) * t + j]
                } else {
                    f32::NEG_INFINITY
                };
                scores[kv_pos] = sc;
                m_logit = m_logit.max(sc);
            }
            m_logit = m_logit.max(0.0); // sink-логит 0
            let mut sum = 0.0f32;
            let mut ps = vec![0.0f32; s];
            for kv_pos in 0..s {
                let p = if scores[kv_pos] == f32::NEG_INFINITY {
                    0.0
                } else {
                    (scores[kv_pos] - m_logit).exp()
                };
                ps[kv_pos] = p;
                sum += p;
            }
            let z_inv = 1.0 / (sum + (-m_logit).exp());
            for kv_pos in 0..s {
                let p = ps[kv_pos] * z_inv;
                if p > 0.0 {
                    let base = kv_pos * g + kvh * d;
                    for i in 0..d {
                        o[j * h * d + hh * d + i] += p * vv[base + i];
                    }
                }
            }
        }
    }
    b.from_cpu_f32(&o, vec![t, h * d])
}
