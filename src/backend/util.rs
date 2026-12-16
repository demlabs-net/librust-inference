//! Свободные вспомогательные функции слоя бэкенда: `erf_approx`, выбор
//! бэкенда по умолчанию ([`default_backend`]) и переупаковка KV/весов между
//! хостом и устройством с сохранением dtype хранилища.

use super::{Backend, Tensor};
use crate::error::BackendError;

/// erf(x) — аппроксимация Abramowitz & Stegun 7.1.26 (max |ε| ≈ 1.5e-7),
/// та же формула, что в Metal-кернеле gelu_erf (CPU=Metal согласованы).
pub fn erf_approx(x: f32) -> f32 {
    const P: f32 = 0.3275911;
    const A1: f32 = 0.254_829_6;
    const A2: f32 = -0.284_496_72;
    const A3: f32 = 1.421_413_8;
    const A4: f32 = -1.453_152_1;
    const A5: f32 = 1.061_405_4;
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    let t = 1.0 / (1.0 + P * ax);
    let poly = A1 * t + A2 * t * t + A3 * t * t * t + A4 * t * t * t * t + A5 * t * t * t * t * t;
    sign * (1.0 - poly * (-ax * ax).exp())
}

/// Create the platform-default backend (env `BACKEND` can override:
/// `cpu`/`cuda`/`metal` — the feature must be compiled in; the GPU-only rule
/// keeps CPU behind an explicit opt-in).
pub fn default_backend() -> Result<std::sync::Arc<dyn Backend>, BackendError> {
    // Переменная используется только при включённых фичах GPU-бэкендов;
    // без фич сборка обязана упасть в BackendUnavailable (GPU-only правило).
    #[cfg_attr(
        not(any(feature = "metal", feature = "cuda", feature = "cpu")),
        allow(unused_variables)
    )]
    let requested = std::env::var("BACKEND").ok();
    #[cfg(feature = "metal")]
    if requested.as_deref().map(|r| r == "metal").unwrap_or(true) {
        return Ok(std::sync::Arc::new(crate::metal::MetalBackend::new()?));
    }
    #[cfg(feature = "cuda")]
    if requested.as_deref().map(|r| r == "cuda").unwrap_or(true) {
        return Ok(std::sync::Arc::new(crate::cuda::CudaBackend::new(0)?));
    }
    #[cfg(feature = "cpu")]
    // K30 promised that `cpu` in the default feature set would run the CPU
    // reference integration tests, but this branch required an explicit
    // `BACKEND=cpu`: a bare `cargo test` fell through to BackendUnavailable and
    // the tests that skip on `None` silently did not run (which is how the
    // CPU re-rotation defect survived). GPU backends are still checked first,
    // so a build that also enables metal/cuda keeps its priority.
    if requested.as_deref().map(|r| r == "cpu").unwrap_or(true) {
        return Ok(std::sync::Arc::new(crate::cpu::CpuBackend));
    }
    #[allow(unreachable_code)]
    Err(BackendError::BackendUnavailable(
        "no backend feature enabled; set BACKEND=cpu|cuda|metal and enable the feature",
    ))
}

/// Методы `from_*` принимают `&self` намеренно: контракт диспатчится через
/// `&dyn Backend`, а реализации аллоцируют в своём рантайме (входной массив
/// не конвертируется в Self). Отключаем педантичный wrong_self_convention.
#[allow(clippy::wrong_self_convention)]
/// Re-upload host f32 data into the SAME storage dtype as `src` (the
/// kv_shifted/kv_rerotated defaults must preserve the KV storage format).
/// Generic over `B: ?Sized` so the trait defaults can pass `&Self`.
pub(super) fn reupload_in_dtype<B: Backend + ?Sized>(
    backend: &B,
    src: &Tensor,
    data: &[f32],
) -> Result<Tensor, BackendError> {
    use crate::dtype::Dtype;
    match src.dtype {
        Dtype::F32 => backend.from_cpu_f32(data, src.shape().to_vec()),
        Dtype::F16 => {
            let h: Vec<half::f16> = data.iter().map(|&v| half::f16::from_f32(v)).collect();
            backend.from_cpu_f16(&h, src.shape().to_vec())
        }
        // q8_0 KV: re-quantize per 32-element block (the format make_kv_tensor
        // creates: i8 data + one f32 scale per 32-block).
        Dtype::I8 => {
            let d = src.shape()[2];
            if !d.is_multiple_of(32) {
                return Err(BackendError::Shape(format!(
                    "reupload_same_dtype: q8_0 requires d % 32 == 0, got d={d}"
                )));
            }
            let blocks = d / 32;
            let rows = src.shape()[0] * src.shape()[1];
            let mut i8 = vec![0i8; data.len()];
            let mut sc = vec![1.0f32; rows * blocks];
            for r in 0..rows {
                for blk in 0..blocks {
                    let base = r * d + blk * 32;
                    let mut mx = 0.0f32;
                    for j in 0..32 {
                        mx = mx.max(data[base + j].abs());
                    }
                    let s = (mx / 127.0).max(1e-8);
                    sc[r * blocks + blk] = s;
                    for j in 0..32 {
                        i8[base + j] = (data[base + j] / s).round() as i8;
                    }
                }
            }
            backend.from_cpu_i8(&i8, &sc, src.shape().to_vec())
        }
        _ => Err(BackendError::Shape(format!(
            "reupload_same_dtype: unsupported storage dtype {:?}",
            src.dtype
        ))),
    }
}

/// Download KV storage to the host as f32 — the read side of
/// [`reupload_in_dtype`], dtype-dispatched the same way.
///
/// f16 goes through [`Backend::to_cpu_f16`]: `to_cpu_f32` REFUSES f16 storage
/// by design, so the KV-roll defaults used to error out ("to_cpu_f32 on a
/// quantized (f16/bf16) tensor") on every f16 KV — and Qwen3/Draft models
/// build their caches as f16 — on any backend without a native
/// `kv_shifted`/`kv_rerotated` (Metal). Backends whose f16 uploads are
/// f32-backed (the `from_cpu_f16` default) report `F32` tensors and take the
/// exact f32 branch.
pub(crate) fn download_in_dtype<B: Backend + ?Sized>(
    backend: &B,
    src: &Tensor,
) -> Result<Vec<f32>, BackendError> {
    use crate::dtype::Dtype;
    match src.dtype {
        Dtype::F32 => backend.to_cpu_f32(src),
        Dtype::F16 => Ok(backend
            .to_cpu_f16(src)?
            .into_iter()
            .map(f32::from)
            .collect()),
        // q8_0 KV (Dtype::I8) has no reader here: its per-32-block scales are
        // not part of the tensor. No cache is constructed with Q8_0 (see
        // make_kv_tensor) — a loud error the day one is, never wrong data.
        other => Err(BackendError::UnsupportedFormat(format!(
            "download_in_dtype: unsupported KV storage {other:?}"
        ))),
    }
}
