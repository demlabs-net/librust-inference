//! Host-f32 референсные реализации RoPE (rotate-half и частичный поворот):
//! дефолты трейта [`super::Backend`], вынесенные из `backend.rs`.

use super::{Backend, RopePairing, Tensor};
use crate::error::BackendError;

#[allow(clippy::too_many_arguments)]
pub(super) fn rope_standard<B: Backend + ?Sized>(
    be: &B,
    x: &Tensor,
    pos: usize,
    hd: usize,
    theta: f32,
    yarn: Option<&crate::rope::RopeYarn>,
) -> Result<Tensor, BackendError> {
    let (tq, d) = (x.shape()[1], x.shape()[2]);
    let xd = be.to_cpu_f32(x)?;
    let mut yd = vec![0.0f32; xd.len()];
    let half = hd / 2;
    for tt in 0..tq {
        let p = (pos + tt) as f32;
        for h in 0..d / hd {
            for i in 0..half {
                let (c, s) = match yarn {
                    Some(y) if !y.is_identity() => y.cos_sin(p, i),
                    _ => {
                        let inv = 1.0 / theta.powf(2.0 * i as f32 / hd as f32);
                        ((p * inv).cos(), (p * inv).sin())
                    }
                };
                // NEOX/halves (HF rotate-half): пары (i, i + hd/2)
                let idx = tt * d + h * hd + i;
                let (x0, x1) = (xd[idx], xd[idx + hd / 2]);
                yd[idx] = x0 * c - x1 * s;
                yd[idx + hd / 2] = x1 * c + x0 * s;
            }
        }
    }
    be.from_cpu_f32(&yd, x.shape().to_vec())
}

#[allow(clippy::too_many_arguments)]
pub(super) fn rope_partial<B: Backend + ?Sized>(
    be: &B,
    x: &Tensor,
    pos: usize,
    hd: usize,
    n_rot: usize,
    theta: f32,
    pairing: RopePairing,
) -> Result<Tensor, BackendError> {
    if pairing == RopePairing::Halves && (n_rot == 0 || n_rot == hd) {
        return be.rope_standard(x, pos, hd, theta, None);
    }
    if n_rot > hd || !n_rot.is_multiple_of(2) {
        return Err(BackendError::Shape(format!(
            "rope_partial: n_rot={n_rot} не согласован с hd={hd}"
        )));
    }
    let (tq, d) = (x.shape()[1], x.shape()[2]);
    if d % hd != 0 {
        return Err(BackendError::Shape(format!(
            "rope_partial: hd={hd} не делит d={d}"
        )));
    }
    let xd = be.to_cpu_f32(x)?;
    let mut yd = xd.clone();
    let half = n_rot / 2;
    for tt in 0..tq {
        let p = (pos + tt) as f32;
        for h in 0..d / hd {
            let base = tt * d + h * hd;
            for k in 0..half {
                let inv = 1.0 / theta.powf(2.0 * k as f32 / n_rot as f32);
                let (c, s) = ((p * inv).cos(), (p * inv).sin());
                let (i0, i1) = match pairing {
                    RopePairing::Halves => (k, k + half),
                    RopePairing::Adjacent => (2 * k, 2 * k + 1),
                };
                let (x0, x1) = (xd[base + i0], xd[base + i1]);
                yd[base + i0] = x0 * c - x1 * s;
                yd[base + i1] = x0 * s + x1 * c;
            }
        }
    }
    be.from_cpu_f32(&yd, x.shape().to_vec())
}
