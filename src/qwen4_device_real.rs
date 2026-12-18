//! Загрузка реальных весов Qwen4-35B-A3B из NINFER в device-модель (M2.6b).
//!
//! Раскладка по устройству:
//! * плотные GEMM-веса (attention/GDN/PLE/HC/MoE-роутер/shared/lm_head) —
//!   bf16 «как в чекпойнте», через `from_cpu_bf16` (kb-major под half-weight
//!   gemm_nt): байт-в-байт значения чекпойнта, в 2 раза меньше полосы и VRAM,
//!   чем f32-копия;
//! * нормы/гейты/свёртки/`A_log` — f32 (опы их читают как f32);
//! * эксперты — банки `nvfp4_rg16` [E·rows, cols] сырыми байтами конвертера +
//!   per-expert `weight_scale_2` [E] (деквант в ядре);
//! * PLE-таблица — FP8 E4M3 (128 шардов склеиваются в плоскую [rows, 128]),
//!   плюс глобальный `weight_scale`;
//! * `embed_tokens` — bf16→f32 (gather-ядро читает f32; таблица нужна один раз).

use half::bf16;

use crate::backend::{Backend, Tensor};
use crate::dtype::WeightFormat;
use crate::ninfer::Ninfer;
use crate::qwen4::Qwen4Config;
use crate::qwen4_device::{
    DevAttn, DevExperts, DevGdn, DevHc, DevLayer, DevModel, DevMoe, DevMoeLt, DevPle,
    DevPleTable,
};
use crate::qwen4_ple::Qwen4Ngram;

fn be(ctx: &str, e: impl std::fmt::Display) -> String {
    format!("{ctx}: {e}")
}

fn shape_of(n: &Ninfer, name: &str) -> Result<(Vec<usize>, String), String> {
    let o = n
        .object_by_name(name)
        .ok_or_else(|| format!("нет биндинга {name}"))?;
    let shape: Vec<usize> = o.shape.iter().map(|&v| v as usize).collect();
    Ok((shape, o.format.clone()))
}

/// Сырые байты плотного тензора (bf16/fp16/fp32/f8e4m3/i64).
fn dense_bytes(n: &Ninfer, name: &str) -> Result<(Vec<usize>, String, Vec<u8>), String> {
    let (shape, fmt) = shape_of(n, name)?;
    let elem: usize = match fmt.as_str() {
        "bf16" | "fp16" => 2,
        "fp32" => 4,
        "f8e4m3" => 1,
        "i64" => 8,
        other => return Err(format!("{name}: формат {other} не плотный")),
    };
    let bytes = n
        .read_name_blocks(name, 1, elem as u64)
        .map_err(|e| format!("{name}: {e}"))?;
    let want: usize = shape.iter().product::<usize>() * elem;
    if bytes.len() != want {
        return Err(format!("{name}: {} байт вместо {want}", bytes.len()));
    }
    Ok((shape, fmt, bytes))
}

fn to_bf16(fmt: &str, bytes: &[u8], name: &str) -> Result<Vec<bf16>, String> {
    match fmt {
        "bf16" => Ok(bytes
            .chunks_exact(2)
            .map(|b| bf16::from_bits(u16::from_le_bytes([b[0], b[1]])))
            .collect()),
        "fp16" => Ok(bytes
            .chunks_exact(2)
            .map(|b| {
                bf16::from_f32(crate::ninfer_layout::f16_to_f32(u16::from_le_bytes([
                    b[0], b[1],
                ])))
            })
            .collect()),
        "fp32" => Ok(bytes
            .chunks_exact(4)
            .map(|b| bf16::from_f32(f32::from_le_bytes(b.try_into().unwrap())))
            .collect()),
        other => Err(format!("{name}: формат {other} не переводится в bf16")),
    }
}

fn to_f32(fmt: &str, bytes: &[u8], name: &str) -> Result<Vec<f32>, String> {
    match fmt {
        "bf16" => Ok(bytes
            .chunks_exact(2)
            .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
            .collect()),
        "fp16" => Ok(bytes
            .chunks_exact(2)
            .map(|b| crate::ninfer_layout::f16_to_f32(u16::from_le_bytes([b[0], b[1]])))
            .collect()),
        "fp32" => Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect()),
        other => Err(format!("{name}: формат {other} не переводится в f32")),
    }
}

/// Декод E2M1 (код 0..15, 8 — знак) в f32 — зеркало `e2m1_to_f32`.
fn e2m1_decode(n: u8) -> f32 {
    let exp = (n >> 1) & 3;
    let man = (n & 1) as f32;
    let v = if exp == 0 {
        man * 0.5
    } else {
        (1.0 + man * 0.5) * (1u32 << (exp - 1)) as f32
    };
    if n & 8 != 0 { -v } else { v }
}

/// Квантование f32 в код E2M1 (round-to-nearest по 8 уровням, знак — бит 3).
pub(crate) fn e2m1_encode(v: f32) -> u8 {
    let sign = if v < 0.0 { 8u8 } else { 0u8 };
    let a = v.abs();
    let idx = if a < 0.25 {
        0
    } else if a < 0.75 {
        1
    } else if a < 1.25 {
        2
    } else if a < 1.75 {
        3
    } else if a < 2.5 {
        4
    } else if a < 3.5 {
        5
    } else if a < 5.0 {
        6
    } else {
        7
    };
    sign | idx
}

/// Декод E4M3 (FN, 0x7F/0xFF — NaN) в f32 — зеркало `fp8_e4m3_to_f32`.
pub(crate) fn e4m3_decode(b: u8) -> f32 {
    let sign = if b & 0x80 != 0 { -1.0 } else { 1.0 };
    let exp = (b >> 3) & 0x0F;
    let man = (b & 7) as f32;
    if exp == 0 {
        sign * man * 0.001953125
    } else if exp == 15 && (b & 7) == 7 {
        f32::NAN
    } else {
        sign * (1.0 + man * 0.125) * 2f32.powi(exp as i32 - 7)
    }
}

/// Ближайшее представимое E4M3 (0..448) для неотрицательного x.
pub(crate) fn e4m3_encode(x: f32) -> u8 {
    if !(x > 0.0) || x.is_nan() {
        return 0;
    }
    if x >= 448.0 {
        return 0x7E;
    }
    let bits = x.to_bits();
    let exp = ((bits >> 23) & 0xFF) as i32 - 127;
    if exp < -6 {
        let m = (x * 512.0).round();
        if m >= 8.0 {
            return 0x08;
        }
        return m.max(0.0) as u8;
    }
    let mut e = exp + 7;
    let mut m = ((bits >> 20) & 7) as i32;
    let rem = bits & 0xF_FFFF;
    if rem > 0x8_0000 || (rem == 0x8_0000 && (m & 1) == 1) {
        m += 1;
    }
    if m >= 8 {
        m -= 8;
        e += 1;
    }
    if e > 15 || (e == 15 && m >= 7) {
        return 0x7E;
    }
    ((e as u8) << 3) | (m as u8)
}

fn nvfp4_dense_row_bytes(k: usize) -> usize {
    (k / 2 + k / 16 + 4).div_ceil(16) * 16
}

/// Квантизация bf16-строк в NVFP4-раскладку `CudaPacked` fmt=18:
/// на строку — E2M1 пары (k/2 байт), E4M3-скейлы на 16-блок (k/16 байт),
/// f32 row_scale, выравнивание до 16. Раскладка совпадает с ядрами
/// `25_nvfp4_rows` и `nvfp4_rg16_block`.
fn quantize_nvfp4_rows(
    b: &dyn Backend,
    v: &[bf16],
    shape: &[usize],
    name: &str,
) -> Result<Tensor, String> {
    let (rows, cols) = (shape[0], shape[1]);
    if cols % 64 != 0 {
        return Err(format!(
            "{name}: NVFP4 требует cols кратный 64 (k={cols})"
        ));
    }
    let rb = nvfp4_dense_row_bytes(cols);
    let half = cols / 2;
    let nsc = cols / 16;
    let mut out = vec![0u8; rows * rb];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(32)
        .min(rows.max(1));
    let rows_per = rows.div_ceil(nthreads);
    std::thread::scope(|scope| {
        for (ti, chunk) in out.chunks_mut(rows_per * rb).enumerate() {
            let r0 = ti * rows_per;
            let nr = chunk.len() / rb;
            scope.spawn(move || {
                for lr in 0..nr {
                    let r = r0 + lr;
                    let row = &v[r * cols..(r + 1) * cols];
                    let dst = &mut chunk[lr * rb..(lr + 1) * rb];
                    let mut row_max = 0f32;
                    for x in row {
                        row_max = row_max.max(f32::from(*x).abs());
                    }
                    let gs = if row_max > 0.0 {
                        row_max / (6.0 * 448.0)
                    } else {
                        1.0
                    };
                    for blk in 0..nsc {
                        let src = &row[blk * 16..(blk + 1) * 16];
                        let mut bmax = 0f32;
                        for x in src {
                            bmax = bmax.max(f32::from(*x).abs());
                        }
                        let desired = if gs > 0.0 { bmax / (6.0 * gs) } else { 0.0 };
                        let e4 = e4m3_encode(desired);
                        dst[half + blk] = e4;
                        let scale = e4m3_decode(e4) * gs;
                        for j in 0..16 {
                            let val = f32::from(src[j]);
                            let q = if scale > 0.0 { val / scale } else { 0.0 };
                            let code = e2m1_encode(q);
                            let bi = (blk * 16 + j) >> 1;
                            if j % 2 == 0 {
                                dst[bi] = (dst[bi] & 0xF0) | code;
                            } else {
                                dst[bi] = (dst[bi] & 0x0F) | (code << 4);
                            }
                        }
                    }
                    let gb = half + nsc;
                    dst[gb..gb + 4].copy_from_slice(&gs.to_le_bytes());
                }
            });
        }
    });
    b.from_cpu_packed(&out, 18, rb, shape.to_vec())
        .map_err(|e| be(name, e))
}

/// Квантизация bf16-строк в int8 row-major + ОДИН скейл max/127 на строку
/// (W8A8 per-row путь cuBLAS INT8 tensor cores).
fn quantize_i8_row(
    b: &dyn Backend,
    v: &[bf16],
    shape: &[usize],
    name: &str,
) -> Result<Tensor, String> {
    let (rows, cols) = (shape[0], shape[1]);
    let mut q = vec![0i8; rows * cols];
    let mut sc = vec![0f32; rows];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(32)
        .min(rows.max(1));
    let rows_per = rows.div_ceil(nthreads);
    std::thread::scope(|scope| {
        let qchunks: Vec<_> = q.chunks_mut(rows_per * cols).collect();
        let schunks: Vec<_> = sc.chunks_mut(rows_per).collect();
        for (ti, (qchunk, schunk)) in qchunks.into_iter().zip(schunks).enumerate() {
            let r0 = ti * rows_per;
            let nr = qchunk.len() / cols;
            scope.spawn(move || {
                for lr in 0..nr {
                    let r = r0 + lr;
                    let vrow = &v[r * cols..(r + 1) * cols];
                    let qrow = &mut qchunk[lr * cols..(lr + 1) * cols];
                    let mut mx = 0f32;
                    for x in vrow {
                        mx = mx.max(f32::from(*x).abs());
                    }
                    let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                    schunk[lr] = s;
                    let inv = 1.0 / s;
                    for j in 0..cols {
                        qrow[j] = (f32::from(vrow[j]) * inv)
                            .round()
                            .clamp(-127.0, 127.0) as i8;
                    }
                }
            });
        }
    });
    b.from_cpu_i8_row(&q, &sc, shape.to_vec())
        .map_err(|e| be(name, e))
}

/// Квантизация bf16-строк в int8 row-major: скейл max/127 на 32-блок,
/// скейлы row-major [rows, cols/32]. Параллельно по строкам (32 ядра на
/// хосте; 2.6B элементов иначе занимают десятки секунд загрузки).
fn quantize_i8_rows(
    b: &dyn Backend,
    v: &[bf16],
    shape: &[usize],
    name: &str,
) -> Result<Tensor, String> {
    let (rows, cols) = (shape[0], shape[1]);
    let nblk = cols / 32;
    let mut q = vec![0i8; rows * cols];
    let mut sc = vec![0f32; rows * nblk];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(32)
        .min(rows.max(1));
    let rows_per = rows.div_ceil(nthreads);
    std::thread::scope(|scope| {
        let qchunks: Vec<_> = q.chunks_mut(rows_per * cols).collect();
        let schunks: Vec<_> = sc.chunks_mut(rows_per * nblk).collect();
        for (ti, (qchunk, schunk)) in qchunks.into_iter().zip(schunks).enumerate() {
            let r0 = ti * rows_per;
            let nr = qchunk.len() / cols;
            scope.spawn(move || {
                for lr in 0..nr {
                    let r = r0 + lr;
                    let vrow = &v[r * cols..(r + 1) * cols];
                    let qrow = &mut qchunk[lr * cols..(lr + 1) * cols];
                    let srow = &mut schunk[lr * nblk..(lr + 1) * nblk];
                    for kb in 0..nblk {
                        let blk = &vrow[kb * 32..(kb + 1) * 32];
                        let mut mx = 0f32;
                        for x in blk {
                            mx = mx.max(f32::from(*x).abs());
                        }
                        let s = if mx > 0.0 { mx / 127.0 } else { 1.0 };
                        srow[kb] = s;
                        let qb = &mut qrow[kb * 32..(kb + 1) * 32];
                        for j in 0..32 {
                            let x = (f32::from(blk[j]) / s).round().clamp(-127.0, 127.0);
                            qb[j] = x as i8;
                        }
                    }
                }
            });
        }
    });
    b.from_cpu_i8_rows(&q, &sc, shape.to_vec())
        .map_err(|e| be(name, e))
}

fn qmode_skips(shape: &[usize], name: &str) -> bool {
    let qmode = std::env::var("QWEN4_QUANT_DENSE").unwrap_or_default();
    (qmode.contains("nolm") && name.contains("lm_head"))
        || (qmode.contains("nohc") && name.contains("hyper_connection"))
        || (qmode.contains("noq") && name == "q_proj")
        || (qmode.contains("nosep") && (name == "shared_gu" || name == "in_proj_ab"))
        || shape.len() != 2
        || shape[0] < 16
        || !shape[1].is_multiple_of(32)
}

fn qmode_separate() -> bool {
    std::env::var("QWEN4_QUANT_DENSE").is_ok_and(|v| v.contains("separate"))
}

fn qmode_quant(qmode: &str) -> bool {
    qmode.contains("int8") || qmode.contains("nvfp4") || qmode.contains("i8row")
}

fn quantize_dense(
    b: &dyn Backend,
    v: &[bf16],
    shape: &[usize],
    name: &str,
) -> Result<Tensor, String> {
    let qmode = std::env::var("QWEN4_QUANT_DENSE").unwrap_or_default();
    if qmode.contains("nvfp4") {
        quantize_nvfp4_rows(b, v, shape, name)
    } else if qmode.contains("i8row") {
        quantize_i8_row(b, v, shape, name)
    } else {
        quantize_i8_rows(b, v, shape, name)
    }
}

/// bf16 GEMM-вес для `gemm_nt`. При `QWEN4_QUANT_DENSE` c `int8`/`nvfp4`
/// плотные веса (кроме `nolm`/`nohc`/`noq` и совсем узких строк)
/// квантизуются.
fn load_gemm_bf16(
    b: &dyn Backend,
    n: &Ninfer,
    name: &str,
    shape: Vec<usize>,
) -> Result<Tensor, String> {
    let (got, fmt, bytes) = dense_bytes(n, name)?;
    if got != shape {
        return Err(format!("{name}: форма {got:?} вместо {shape:?}"));
    }
    let v = to_bf16(&fmt, &bytes, name)?;
    // Плотные веса → cuBLASLt FP4 (per-tensor scale + тайловые скейлы):
    // только матрицы, кратные 128×64; lm_head остаётся старым (decode GEMV).
    if !name.contains("lm_head") && shape.len() == 2 && shape[0] >= 128 {
        if let Some(t) = b
            .from_bf16_dense_fp4(&v, shape[0], shape[1])
            .map_err(|e| be(name, e))?
        {
            return Ok(t);
        }
    }
    let qmode = std::env::var("QWEN4_QUANT_DENSE").unwrap_or_default();
    // lmrow: lm_head отдельно — int8 per-row (cuBLAS INT8 tensor cores;
    // draft-окно считает lm_head на 8 строках и NVFP4-GEMV там
    // instruction-bound ~4.4 мс против ~2.3 мс у cuBLAS).
    if qmode.contains("lmrow")
        && name.contains("lm_head")
        && shape.len() == 2
        && shape[1].is_multiple_of(32)
    {
        return quantize_i8_row(b, &v, &shape, name);
    }
    if qmode_quant(&qmode) && !qmode_skips(&shape, name) {
        return quantize_dense(b, &v, &shape, name);
    }
    b.from_cpu_bf16_rows(&v, shape)
        .map_err(|e| be(name, e))
}

/// Роу-мажорная f16-копия bf16-веса (для f16 GEMM prefill): значения bf16
/// точно представимы в f16 в рабочем диапазоне, иначе None (фолбэк на bf16).
fn load_gemm_f16_rows(
    b: &dyn Backend,
    n: &Ninfer,
    name: &str,
    shape: Vec<usize>,
) -> Result<Option<Tensor>, String> {
    if !std::env::var("QWEN4_GDN_PROJ_F16")
        .is_ok_and(|v| v != "0" && v != "off")
    {
        return Ok(None);
    }
    let (got, fmt, bytes) = dense_bytes(n, name)?;
    if got != shape {
        return Err(format!("{name}: форма {got:?} вместо {shape:?}"));
    }
    let v = to_bf16(&fmt, &bytes, name)?;
    let mut h: Vec<half::f16> = Vec::with_capacity(v.len());
    for x in v {
        let f = f32::from(x);
        if f.abs() > 60000.0 {
            return Ok(None);
        }
        h.push(half::f16::from_f32(f));
    }
    b.from_cpu_f16_rows(&h, shape).map_err(|e| be(name, e))
}

/// f32-тензор (нормы, гейты, свёртки, `A_log`, `dt_bias`) с проверкой формы.
fn load_f32(b: &dyn Backend, n: &Ninfer, name: &str, shape: Vec<usize>) -> Result<Tensor, String> {
    let (got, fmt, bytes) = dense_bytes(n, name)?;
    if got != shape {
        return Err(format!("{name}: форма {got:?} вместо {shape:?}"));
    }
    let v = to_f32(&fmt, &bytes, name)?;
    b.from_cpu_f32(&v, shape).map_err(|e| be(name, e))
}

/// f32-вес нормы, реплицированный по головам (RMSNorm голов в vLLM ядре
/// группирует по head_dim и индексирует w[g·group+i]; для кваргов —
/// [heads·per] на устройстве, без host-синхронизации в forward).
fn load_f32_replicated(
    b: &dyn Backend,
    n: &Ninfer,
    name: &str,
    per: usize,
    heads: usize,
    shape: Vec<usize>,
) -> Result<Tensor, String> {
    let (got, fmt, bytes) = dense_bytes(n, name)?;
    if got != vec![per] {
        return Err(format!("{name}: форма {got:?}, ждали [{per}]"));
    }
    let v = to_f32(&fmt, &bytes, name)?;
    let mut full = vec![0.0f32; per * heads];
    for h in 0..heads {
        full[h * per..(h + 1) * per].copy_from_slice(&v);
    }
    b.from_cpu_f32(&full, shape).map_err(|e| be(name, e))
}

/// f32-тензор с переупаковкой формы (conv1d [C,1,K] → [C,K]).
fn load_f32_reshaped(
    b: &dyn Backend,
    n: &Ninfer,
    name: &str,
    from_shape: Vec<usize>,
    to_shape: Vec<usize>,
) -> Result<Tensor, String> {
    let (got, fmt, bytes) = dense_bytes(n, name)?;
    if got != from_shape {
        return Err(format!("{name}: форма {got:?} вместо {from_shape:?}"));
    }
    let v = to_f32(&fmt, &bytes, name)?;
    b.from_cpu_f32(&v, to_shape).map_err(|e| be(name, e))
}

/// bf16-таблица, развёрнутая в f32 (embedding-ядро читает f32).
fn load_bf16_as_f32(
    b: &dyn Backend,
    n: &Ninfer,
    name: &str,
    shape: Vec<usize>,
) -> Result<Tensor, String> {
    let (got, fmt, bytes) = dense_bytes(n, name)?;
    if got != shape {
        return Err(format!("{name}: форма {got:?} вместо {shape:?}"));
    }
    let v = to_f32(&fmt, &bytes, name)?;
    b.from_cpu_f32(&v, shape).map_err(|e| be(name, e))
}

/// Тайловая раскладка скейлов банка под cuBLASLt VEC16_UE4M3:
/// outer-плитки 128 строк × 4 внутренних блока (512 Б), как в
/// CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3. rows кратен 128, bk=cols/16
/// кратен 4. Возвращает [E, rows, bk] в тайловой раскладке (на эксперта).
fn tile_bank_scales(bytes: &[u8], e_count: usize, rows: usize, cols: usize) -> Vec<u8> {
    let bk = cols / 16;
    let rb = cols / 2 + bk;
    let per_e = rows * bk;
    let mut out = vec![0u8; e_count * per_e];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(32)
        .min(e_count.max(1));
    let chunks_per = e_count.div_ceil(nthreads);
    std::thread::scope(|sc| {
        for (ti, chunk) in out.chunks_mut(chunks_per * per_e).enumerate() {
            let e0 = ti * chunks_per;
            let ne = chunk.len() / per_e;
            sc.spawn(move || {
                for le in 0..ne {
                    let e = e0 + le;
                    let slab = &mut chunk[le * per_e..(le + 1) * per_e];
                    let src_base = e * rows * rb + cols / 2;
                    for r in 0..rows {
                        let tr = r / 128;
                        let o = r % 128;
                        let src_row = src_base + r * rb;
                        let row_dst = tr * ((bk / 4) * 512);
                        for b in 0..bk {
                            let tb = b / 4;
                            let ib = b % 4;
                            let off = row_dst + tb * 512
                                + (o % 32) * 16 + (o / 32) * 4 + ib;
                            slab[off] = bytes[src_row + b];
                        }
                    }
                }
            });
        }
    });
    out
}

/// Банк экспертов `nvfp4_rg16` [E, rows, cols] + per-expert `weight_scale_2` [E]
/// и `input_scale` [E]. Дополнительно (на CUDA sm120+) готовит тайловые
/// скейлы под cuBLASLt FP4, host-альфы и статический input_scale.
struct BankLoaded {
    bank: Tensor,
    gs: Tensor,
    alpha: Vec<f32>,
    input_scale: Option<f32>,
    scales_tiled: Option<Tensor>,
}

fn load_bank(
    b: &dyn Backend,
    n: &Ninfer,
    name: &str,
    gs_name: &str,
    e_count: usize,
    rows: usize,
    cols: usize,
) -> Result<BankLoaded, String> {
    let (got, fmt) = shape_of(n, name)?;
    let want = vec![e_count, rows, cols];
    if got != want {
        return Err(format!("{name}: форма {got:?} вместо {want:?}"));
    }
    if fmt != "nvfp4_rg16" {
        return Err(format!("{name}: формат {fmt} вместо nvfp4_rg16"));
    }
    let rb = WeightFormat::Nvfp4Rg16.row_bytes(cols);
    let total = e_count * rows * rb;
    let bytes = n
        .read_bytes(name, 0, total as u64)
        .map_err(|e| format!("{name}: {e}"))?;
    let w = b
        .from_quantized(&bytes, vec![e_count * rows, cols], WeightFormat::Nvfp4Rg16)
        .map_err(|e| be(name, e))?;
    let (gs_shape, gs_fmt, gs_bytes) = dense_bytes(n, gs_name)?;
    if gs_shape != vec![e_count] || gs_fmt != "fp32" {
        return Err(format!(
            "{gs_name}: {gs_shape:?} {gs_fmt}, ждали [{e_count}] fp32"
        ));
    }
    let gs: Vec<f32> = gs_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let gs_t = b.from_cpu_f32(&gs, vec![e_count]).map_err(|e| be(gs_name, e))?;
    let inp_name = gs_name.replace(".weight_scale_2", ".input_scale");
    let (inp_shape, inp_fmt, inp_bytes) = dense_bytes(n, &inp_name)?;
    if inp_shape != vec![e_count] || inp_fmt != "fp32" {
        return Err(format!(
            "{inp_name}: {inp_shape:?} {inp_fmt}, ждали [{e_count}] fp32"
        ));
    }
    let inp: Vec<f32> = inp_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect();
    let alpha: Vec<f32> = gs.iter().zip(&inp).map(|(&g, &i)| g * i).collect();
    let uniform = inp.iter().all(|&v| v == inp[0]);
    let input_scale = if uniform { Some(inp[0]) } else { None };
    let bk = cols / 16;
    let mut scales_tiled = None;
    if b.supports_nvfp4_lt() && rows % 128 == 0 && bk % 4 == 0 {
        let tiled = tile_bank_scales(&bytes, e_count, rows, cols);
        let t = b
            .from_cpu_packed(&tiled, 0xF0, tiled.len(), vec![1, tiled.len()])
            .map_err(|e| be(&format!("{name}.scales_tiled"), e))?;
        scales_tiled = Some(t);
    }
    drop(bytes);
    Ok(BankLoaded {
        bank: w,
        gs: gs_t,
        alpha,
        input_scale,
        scales_tiled,
    })
}

/// Склеить PLE-шарды FP8 в одну таблицу [rows, hd] + глобальный скейл.
fn load_ple_table(
    b: &dyn Backend,
    n: &Ninfer,
    base: &str,
    ngram: &Qwen4Ngram,
) -> Result<DevPleTable, String> {
    let hd = ngram.head_dim;
    let mut rows_per_shard = Vec::with_capacity(ngram.shards);
    let mut total_rows = 0usize;
    for s in 0..ngram.shards {
        let name = format!("{base}.shard_{s}.weight");
        let (shape, fmt) = shape_of(n, &name)?;
        if fmt != "f8e4m3" {
            return Err(format!("{name}: формат {fmt} вместо f8e4m3"));
        }
        if shape.len() != 2 || shape[1] != hd {
            return Err(format!("{name}: форма {shape:?}, ждали [rows, {hd}]"));
        }
        rows_per_shard.push(shape[0] as u64);
        total_rows += shape[0];
    }
    ngram.check_shards(&rows_per_shard)?;
    if (total_rows as u64) < ngram.total_vocab {
        return Err(format!(
            "PLE-таблица {total_rows} строк < total_vocab {}",
            ngram.total_vocab
        ));
    }
    // Таблица 20 ГиБ НЕ копируется в RAM/VRAM: держим mmap-сегменты
    // NINFER-файла и собираем строки по ngram-id на хосте (page-cache
    // вытесняемый; co-run с vLLM на 121 ГиБ unified просто не влезает с
    // 20 ГиБ лишнего resident).
    use crate::qwen4_device::HostPleShardFile;
    let mut shards = Vec::with_capacity(ngram.shards);
    let mut vol_files: std::collections::HashMap<usize, std::sync::Arc<std::fs::File>> =
        std::collections::HashMap::new();
    for s in 0..ngram.shards {
        let name = format!("{base}.shard_{s}.weight");
        let rows = rows_per_shard[s] as usize;
        let segs = n
            .raw_segments_meta(&name)
            .map_err(|e| format!("{name}: {e}"))?;
        let seg_len: usize = segs.iter().map(|x| x.2).sum();
        if seg_len != rows * hd {
            return Err(format!(
                "{name}: сегменты покрывают {seg_len} байт вместо {}",
                rows * hd
            ));
        }
        // Все сегменты шарда в одном томе (в артефакте один файл).
        let vol = segs
            .first()
            .map(|x| x.0)
            .ok_or_else(|| format!("{name}: пустые сегменты"))?;
        if segs.iter().any(|x| x.0 != vol) {
            return Err(format!("{name}: шард разбит между томами — не поддержано"));
        }
        let file = if let Some(f) = vol_files.get(&vol) {
            f.clone()
        } else {
            let f = n
                .open_volume_file(vol)
                .map_err(|e| format!("{name}: том {vol}: {e}"))?;
            vol_files.insert(vol, f.clone());
            f
        };
        let segments = segs
            .into_iter()
            .map(|(_, off, len)| (off, len as u64))
            .collect();
        shards.push(HostPleShardFile { file, segments });
    }
    let scale_name = format!("{base}.weight_scale");
    let (ss, sf, sb) = dense_bytes(n, &scale_name)?;
    if ss != vec![1] || sf != "fp32" {
        return Err(format!("{scale_name}: {ss:?} {sf}, ждали [1] fp32"));
    }
    let scale = f32::from_le_bytes(sb[0..4].try_into().unwrap());
    Ok(DevPleTable::HostPread {
        shards,
        head_dim: hd,
        scale,
        cache: std::sync::Arc::new(std::sync::Mutex::new(std::collections::HashMap::new())),
    })
}

/// Загрузить всю модель Qwen4-35B-A3B из NINFER в device-структуры.
/// Память: пик на хосте — одна PLE-таблица (мелкие тензоры — по одному).
pub fn load_real(n: &Ninfer, cfg: Qwen4Config, b: &dyn Backend) -> Result<DevModel, String> {
    let h = cfg.hidden;
    let hc = cfg.hc_count;
    let width = hc * h;
    let lr = cfg.hc_lowrank;
    if cfg.idx_kv_heads != 1 {
        return Err(format!(
            "device-путь Qwen4: idx_kv_heads={} (ждём 1)",
            cfg.idx_kv_heads
        ));
    }
    let ngram = Qwen4Ngram::from_artifact(n, &cfg)?;

    let embed = load_bf16_as_f32(
        b,
        n,
        "model.language_model.embed_tokens.weight",
        vec![cfg.vocab, h],
    )?;
    let lm_head = load_gemm_bf16(b, n, "lm_head.weight", vec![cfg.vocab, h])?;

    let hc_load = |prefix: &str, with_inject: bool| -> Result<DevHc, String> {
        let norm = load_f32(b, n, &format!("{prefix}.hc_norm.weight"), vec![width])?;
        let down = load_gemm_bf16(
            b,
            n,
            &format!("{prefix}.input_mix_weight_down.weight"),
            vec![lr, width],
        )?;
        let up = load_gemm_bf16(
            b,
            n,
            &format!("{prefix}.input_mix_weight_up.weight"),
            vec![width, lr],
        )?;
        let inject = if with_inject {
            Some(load_gemm_bf16(
                b,
                n,
                &format!("{prefix}.block_inject_weight.weight"),
                vec![hc, width],
            )?)
        } else {
            None
        };
        Ok(DevHc {
            norm,
            down,
            up,
            inject,
        })
    };
    let final_hc = hc_load("model.language_model.hyper_connection_mixer", false)?;

    let mut layers = Vec::with_capacity(cfg.n_layers);
    for i in 0..cfg.n_layers {
        let ln = format!("model.language_model.layers.{i}.");
        let attn_hc = hc_load(&format!("{ln}attn_hyper_connection"), true)?;
        let mlp_hc = hc_load(&format!("{ln}mlp_hyper_connection"), true)?;

        // ── MoE ──
        let moe_base = format!("{ln}mlp");
        let gate = load_gemm_bf16(
            b,
            n,
            &format!("{moe_base}.gate.weight"),
            vec![cfg.n_experts, h],
        )?;
        let shared_gate = load_gemm_bf16(
            b,
            n,
            &format!("{moe_base}.shared_expert.gate_proj.weight"),
            vec![cfg.shared_inter, h],
        )?;
        let shared_up = load_gemm_bf16(
            b,
            n,
            &format!("{moe_base}.shared_expert.up_proj.weight"),
            vec![cfg.shared_inter, h],
        )?;
        let shared_down = load_gemm_bf16(
            b,
            n,
            &format!("{moe_base}.shared_expert.down_proj.weight"),
            vec![h, cfg.shared_inter],
        )?;
        let shared_expert_gate = load_gemm_bf16(
            b,
            n,
            &format!("{moe_base}.shared_expert_gate.weight"),
            vec![1, h],
        )?;
        let qany = std::env::var("QWEN4_QUANT_DENSE").is_ok_and(|v| qmode_quant(&v));
        let shared_gu = if qany && qmode_separate() {
            None
        } else {
            let (_, fg, bg) = dense_bytes(n, &format!("{moe_base}.shared_expert.gate_proj.weight"))?;
            let (_, fu, bu) = dense_bytes(n, &format!("{moe_base}.shared_expert.up_proj.weight"))?;
            let vg = to_bf16(&fg, &bg, "shared_gate")?;
            let vu = to_bf16(&fu, &bu, "shared_up")?;
            let (want, si) = (cfg.shared_inter * h, cfg.shared_inter);
            if vg.len() != want || vu.len() != want {
                return Err(format!("shared_expert gate/up: форма не [{si},{h}]"));
            }
            let mut all = Vec::with_capacity(2 * want);
            all.extend_from_slice(&vg);
            all.extend_from_slice(&vu);
            let shape = vec![2 * si, h];
            if let Some(t) = b
                .from_bf16_dense_fp4(&all, shape[0], shape[1])
                .map_err(|e| be("shared_gu", e))?
            {
                Some(t)
            } else if qany && !qmode_skips(&shape, "shared_gu") {
                Some(quantize_dense(b, &all, &shape, "shared_gu")?)
            } else {
                Some(
                    b.from_cpu_bf16_rows(&all, shape)
                        .map_err(|e| be("shared_gu", e))?,
                )
            }
        };
        let gb = load_bank(
            b,
            n,
            &format!("{moe_base}.experts.gate_proj.weight"),
            &format!("{moe_base}.experts.gate_proj.weight_scale_2"),
            cfg.n_experts,
            cfg.moe_inter,
            h,
        )?;
        let ub = load_bank(
            b,
            n,
            &format!("{moe_base}.experts.up_proj.weight"),
            &format!("{moe_base}.experts.up_proj.weight_scale_2"),
            cfg.n_experts,
            cfg.moe_inter,
            h,
        )?;
        let db = load_bank(
            b,
            n,
            &format!("{moe_base}.experts.down_proj.weight"),
            &format!("{moe_base}.experts.down_proj.weight_scale_2"),
            cfg.n_experts,
            h,
            cfg.moe_inter,
        )?;
        let lt = match (
            gb.scales_tiled.as_ref(),
            ub.scales_tiled.as_ref(),
            db.scales_tiled.as_ref(),
            gb.input_scale,
            ub.input_scale,
            db.input_scale,
        ) {
            (Some(gs), Some(us), Some(ds), Some(gi), Some(ui), Some(di)) => Some(DevMoeLt {
                gate_scales: gs.clone(),
                up_scales: us.clone(),
                down_scales: ds.clone(),
                gate_alpha: gb.alpha.clone(),
                up_alpha: ub.alpha.clone(),
                down_alpha: db.alpha.clone(),
                gate_input_scale: gi,
                up_input_scale: ui,
                down_input_scale: di,
            }),
            _ => None,
        };
        let moe = DevMoe {
            gate,
            experts: DevExperts::Nvfp4 {
                gate: gb.bank,
                up: ub.bank,
                down: db.bank,
                gate_gs: gb.gs,
                up_gs: ub.gs,
                down_gs: db.gs,
            },
            lt,
            shared_gate,
            shared_up,
            shared_gu,
            shared_down,
            shared_expert_gate,
            top_k: cfg.top_k,
            inter: cfg.moe_inter,
            shared_inter: cfg.shared_inter,
        };

        // ── attention / GDN ──
        let (gdn, attn) = if cfg.is_full_attention(i) {
            let a = format!("{ln}self_attn.");
            let nh = cfg.n_heads;
            let hd = cfg.head_dim;
            // q_proj: строки чекпойнта [head: q|gate] → [q_all | gate_all]
            let (qs, qf, qb) = dense_bytes(n, &format!("{a}q_proj.weight"))?;
            if qs != vec![nh * 2 * hd, h] {
                return Err(format!("{a}q_proj.weight: форма {qs:?}"));
            }
            let qraw = to_bf16(&qf, &qb, "q_proj")?;
            let mut qr = vec![bf16::default(); nh * 2 * hd * h];
            for head in 0..nh {
                for d in 0..hd {
                    let sq = (head * 2 * hd + d) * h;
                    let sg = (head * 2 * hd + hd + d) * h;
                    let dq = (head * hd + d) * h;
                    let dg = (nh * hd + head * hd + d) * h;
                    qr[dq..dq + h].copy_from_slice(&qraw[sq..sq + h]);
                    qr[dg..dg + h].copy_from_slice(&qraw[sg..sg + h]);
                }
            }
            let q_shape = vec![nh * 2 * hd, h];
            let qmode_p = std::env::var("QWEN4_QUANT_DENSE").unwrap_or_default();
            let q_proj = if let Some(t) = b
                .from_bf16_dense_fp4(&qr, q_shape[0], q_shape[1])
                .map_err(|e| be("q_proj", e))?
            {
                t
            } else if qmode_quant(&qmode_p) && !qmode_skips(&q_shape, "q_proj") {
                quantize_dense(b, &qr, &q_shape, "q_proj")?
            } else {
                b.from_cpu_bf16_rows(&qr, q_shape)
                    .map_err(|e| be("q_proj", e))?
            };
            let k_proj = load_gemm_bf16(
                b,
                n,
                &format!("{a}k_proj.weight"),
                vec![cfg.n_kv * hd, h],
            )?;
            let v_proj = load_gemm_bf16(
                b,
                n,
                &format!("{a}v_proj.weight"),
                vec![cfg.n_kv * hd, h],
            )?;
            let o_proj = load_gemm_bf16(
                b,
                n,
                &format!("{a}o_proj.weight"),
                vec![h, nh * hd],
            )?;
            let q_norm = load_f32_replicated(
                b,
                n,
                &format!("{a}q_norm.weight"),
                hd,
                nh,
                vec![nh * hd],
            )?;
            let k_norm = load_f32_replicated(
                b,
                n,
                &format!("{a}k_norm.weight"),
                hd,
                cfg.n_kv,
                vec![cfg.n_kv * hd],
            )?;
            let idx = format!("{a}indexer.");
            let idx_qk = load_gemm_bf16(
                b,
                n,
                &format!("{idx}index_qk_proj.weight"),
                vec![(cfg.idx_n_heads + cfg.idx_kv_heads) * cfg.idx_head_dim, h],
            )?;
            let idx_q_ln = load_f32_replicated(
                b,
                n,
                &format!("{idx}q_layernorm.weight"),
                cfg.idx_head_dim,
                cfg.idx_n_heads,
                vec![cfg.idx_n_heads * cfg.idx_head_dim],
            )?;
            let idx_k_ln = load_f32(b, n, &format!("{idx}k_layernorm.weight"), vec![cfg.idx_head_dim])?;
            (
                None,
                Some(DevAttn {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                    idx_qk,
                    idx_q_ln,
                    idx_k_ln,
                    n_heads: nh,
                    n_kv: cfg.n_kv,
                    hd,
                    idx_heads: cfg.idx_n_heads,
                    idx_dim: cfg.idx_head_dim,
                    partial: cfg.partial_rotary,
                    theta: cfg.rope_theta,
                }),
            )
        } else {
            let g = format!("{ln}linear_attn.");
            let (kh, vh, kd, vd) = (cfg.lin_k_heads, cfg.lin_v_heads, cfg.lin_k_dim, cfg.lin_v_dim);
            let conv_dim = kh * kd * 2 + vh * vd;
            let qkv_shape = vec![conv_dim, h];
            let z_shape = vec![vh * vd, h];
            let qkv = load_gemm_bf16(b, n, &format!("{g}in_proj_qkv.weight"), qkv_shape.clone())?;
            let z = load_gemm_bf16(b, n, &format!("{g}in_proj_z.weight"), z_shape.clone())?;
            let qkv_f16 = load_gemm_f16_rows(
                b, n, &format!("{g}in_proj_qkv.weight"), qkv_shape,
            )?;
            let z_f16 = load_gemm_f16_rows(
                b, n, &format!("{g}in_proj_z.weight"), z_shape,
            )?;
            let bproj = load_gemm_bf16(b, n, &format!("{g}in_proj_b.weight"), vec![vh, h])?;
            let aproj = load_gemm_bf16(b, n, &format!("{g}in_proj_a.weight"), vec![vh, h])?;
            // Совмещённая [a; b] для гейтов одним GEMM (в т.ч. int8-строки).
            let qany_ab = std::env::var("QWEN4_QUANT_DENSE").is_ok_and(|v| qmode_quant(&v));
            let ab = if qany_ab && qmode_separate() {
                None
            } else {
                let (_, fa, ba) = dense_bytes(n, &format!("{g}in_proj_a.weight"))?;
                let (_, fb, bb) = dense_bytes(n, &format!("{g}in_proj_b.weight"))?;
                let va = to_bf16(&fa, &ba, "in_proj_a")?;
                let vb = to_bf16(&fb, &bb, "in_proj_b")?;
                if va.len() != vh * h || vb.len() != vh * h {
                    return Err(format!("in_proj_a/b: форма не [{vh},{h}]"));
                }
                let mut all = Vec::with_capacity(2 * vh * h);
                all.extend_from_slice(&va);
                all.extend_from_slice(&vb);
                let shape = vec![2 * vh, h];
                if qany_ab && !qmode_skips(&shape, "in_proj_ab") {
                    Some(quantize_dense(b, &all, &shape, "in_proj_ab")?)
                } else {
                    Some(
                        b.from_cpu_bf16_rows(&all, shape)
                            .map_err(|e| be("in_proj_ab", e))?,
                    )
                }
            };
            let conv = load_f32_reshaped(
                b,
                n,
                &format!("{g}conv1d.weight"),
                vec![conv_dim, 1, cfg.conv_k],
                vec![conv_dim, cfg.conv_k],
            )?;
            let (_, afmt, abytes) = dense_bytes(n, &format!("{g}A_log"))?;
            let a_log = to_f32(&afmt, &abytes, &format!("{g}A_log"))?;
            let a_neg: Vec<f32> = a_log.iter().map(|v| -v.exp()).collect();
            let a_neg = b
                .from_cpu_f32(&a_neg, vec![vh])
                .map_err(|e| be("A_log", e))?;
            let dt_bias = load_f32(b, n, &format!("{g}dt_bias"), vec![vh])?;
            let norm = load_f32(b, n, &format!("{g}norm.weight"), vec![vd])?;
            let out_proj = load_gemm_bf16(b, n, &format!("{g}out_proj.weight"), vec![h, vh * vd])?;
            (
                Some(DevGdn {
                    qkv,
                    z,
                    qkv_f16,
                    z_f16,
                    bproj,
                    aproj,
                    ab,
                    conv,
                    a_neg,
                    dt_bias,
                    norm,
                    out_proj,
                    k_heads: kh,
                    v_heads: vh,
                    k_dim: kd,
                    v_dim: vd,
                    conv_k: cfg.conv_k,
                    gate_sigmoid: cfg.output_gate_sigmoid,
                }),
                None,
            )
        };

        // ── PLE (только на своём слое) ──
        let ple = if i == cfg.ple_layer {
            let pl = format!("{ln}ple.");
            let pd = cfg.ple_dim;
            Some(DevPle {
                key_proj: load_gemm_bf16(b, n, &format!("{pl}key_proj.weight"), vec![width, pd])?,
                value_proj: load_gemm_bf16(b, n, &format!("{pl}value_proj.weight"), vec![h, pd])?,
                norm_key: load_f32(b, n, &format!("{pl}norm_key.weight"), vec![width])?,
                norm_query: load_f32(b, n, &format!("{pl}norm_query.weight"), vec![width])?,
                norm_conv: load_f32(b, n, &format!("{pl}norm_conv.weight"), vec![width])?,
                conv: load_f32(
                    b,
                    n,
                    &format!("{pl}conv1d.weight"),
                    vec![width, 1, cfg.conv_k],
                )?,
            })
        } else {
            None
        };

        layers.push(DevLayer {
            attn_hc,
            mlp_hc,
            gdn,
            attn,
            moe,
            ple,
        });
    }

    let ple_base = format!(
        "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding",
        cfg.ple_layer
    );
    let ple_table = load_ple_table(b, n, &ple_base, &ngram)?;

    Ok(DevModel {
        cfg,
        embed,
        final_hc,
        layers,
        ngram,
        ple_table,
        lm_head,
    })
}
