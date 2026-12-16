//! Host-f32 референсные реализации Gated DeltaNet (Qwen3.5/3.8): дефолты
//! трейта [`super::Backend`], вынесенные из `backend.rs`.

use super::{Backend, Tensor};
use crate::error::BackendError;

#[allow(clippy::too_many_arguments)]
pub(super) fn conv<B: Backend + ?Sized>(
    be: &B,
    x: &Tensor,
    w: &Tensor,
    state: &Tensor,
) -> Result<(Tensor, Tensor), BackendError> {
    let (c, k) = (w.shape()[0], w.shape()[1]);
    let t = x.numel() / c;
    let (xv, wv, sv) = (be.to_cpu_f32(x)?, be.to_cpu_f32(w)?, be.to_cpu_f32(state)?);
    let at = |ch: usize, p: usize| -> f32 {
        if p < k - 1 {
            sv[ch * (k - 1) + p]
        } else {
            xv[(p - (k - 1)) * c + ch]
        }
    };
    let mut y = vec![0.0f32; t * c];
    for tt in 0..t {
        for ch in 0..c {
            y[tt * c + ch] = (0..k).map(|j| wv[ch * k + j] * at(ch, tt + j)).sum();
        }
    }
    let mut ns = vec![0.0f32; c * (k - 1)];
    for ch in 0..c {
        for j in 0..k - 1 {
            ns[ch * (k - 1) + j] = at(ch, t + j);
        }
    }
    Ok((
        be.from_cpu_f32(&y, x.shape().to_vec())?,
        be.from_cpu_f32(&ns, vec![c, k - 1])?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn conv_silu_split_norm<B: Backend + ?Sized>(
    be: &B,
    x: &Tensor,
    w: &Tensor,
    state: &Tensor,
    c: usize,
    k: usize,
    hd: usize,
    qk: usize,
    eps: f32,
) -> Result<(Tensor, Tensor), BackendError> {
    let (xv, wv, sv) = (be.to_cpu_f32(x)?, be.to_cpu_f32(w)?, be.to_cpu_f32(state)?);
    let mut y = vec![0.0f32; c];
    let mut ns = vec![0.0f32; c * (k - 1)];
    for ch in 0..c {
        let mut acc = 0.0f32;
        for j in 0..k {
            let v = if j < k - 1 {
                sv[ch * (k - 1) + j]
            } else {
                xv[ch]
            };
            acc += wv[ch * k + j] * v;
        }
        y[ch] = acc / (1.0 + (-acc).exp());
        for j in 0..k - 1 {
            ns[ch * (k - 1) + j] = if j + 1 < k - 1 {
                sv[ch * (k - 1) + j + 1]
            } else {
                xv[ch]
            };
        }
    }
    for hbase in (0..2 * qk).step_by(hd) {
        let row = &y[hbase..hbase + hd];
        let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
        for i in 0..hd {
            y[hbase + i] *= inv;
        }
    }
    Ok((
        be.from_cpu_f32(&y, vec![c])?,
        be.from_cpu_f32(&ns, vec![c, k - 1])?,
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn delta_rule_rpt<B: Backend + ?Sized>(
    be: &B,
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _g: &Tensor,
    _beta: &Tensor,
    _state: &Tensor,
) -> Result<(Tensor, Tensor), BackendError> {
    Err(BackendError::UnsupportedFormat(
        "gdn_delta_rule_rpt: бэкенд не умеет".into(),
    ))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn delta_rule<B: Backend + ?Sized>(
    be: &B,
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    b: &Tensor,
    state: &Tensor,
    hk: usize,
) -> Result<(Tensor, Tensor), BackendError> {
    let (hv, s) = (state.shape()[0], state.shape()[1]);
    let t = v.numel() / (hv * s);
    let (qv, kv, vv) = (be.to_cpu_f32(q)?, be.to_cpu_f32(k)?, be.to_cpu_f32(v)?);
    let (gv, bv) = (be.to_cpu_f32(g)?, be.to_cpu_f32(b)?);
    let mut st = be.to_cpu_f32(state)?;
    let mut out = vec![0.0f32; t * hv * s];
    let scale = 1.0 / (s as f32).sqrt();
    let mut delta = vec![0.0f32; s];
    for h in 0..hv {
        let hq = h % hk;
        let m = &mut st[h * s * s..(h + 1) * s * s];
        for tt in 0..t {
            let qd = &qv[(tt * hk + hq) * s..(tt * hk + hq + 1) * s];
            let kd = &kv[(tt * hk + hq) * s..(tt * hk + hq + 1) * s];
            let vd = &vv[(tt * hv + h) * s..(tt * hv + h + 1) * s];
            let eg = gv[tt * hv + h].exp();
            let beta = bv[tt * hv + h];
            m.iter_mut().for_each(|x| *x *= eg);
            for j in 0..s {
                let dot: f32 = (0..s).map(|i| m[j * s + i] * kd[i]).sum();
                delta[j] = (vd[j] - dot) * beta;
            }
            for j in 0..s {
                for i in 0..s {
                    m[j * s + i] += kd[i] * delta[j];
                }
            }
            for j in 0..s {
                let dot: f32 = (0..s).map(|i| m[j * s + i] * qd[i]).sum();
                out[(tt * hv + h) * s + j] = dot * scale;
            }
        }
    }
    Ok((
        be.from_cpu_f32(&out, vec![t, hv, s])?,
        be.from_cpu_f32(&st, state.shape().to_vec())?,
    ))
}
