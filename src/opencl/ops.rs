//! Базовые операции Inkling на OpenCL: rmsnorm, масштабирование, situ,
//! QK-клип голов, embedding. Формулы — ровно как в CPU-референсе
//! (`src/cpu.rs` и дефолты `src/backend.rs`), сверка — тестом на хосте.
//!
//! Приём: вход/выход пока на хосте (`&[f32]`/`Vec<f32>`), чтобы операции можно
//! было проверять по одной; в бэкенд они зайдут, когда набор закроется.

use super::Ocl;
use super::tensor::OclTensor;
use std::ffi::c_void;

// Исходник отдаётся наружу, чтобы device-обёртки (ниже) использовали ТЕ ЖЕ
// ядра, а не вторую копию: единственный источник формул.
pub(crate) const SRC: &str = r#"
#ifndef NT
#define NT 64
#endif

// y[r,c] = x[r,c] / sqrt(mean_c(x²) + eps) * w[c]
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void rmsnorm(__global const float* X, __global const float* W, __global float* Y,
             const int cols, const float eps)
{
    __local float red[NT];
    const int r = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    __global const float* x = X + (size_t)r * (size_t)cols;
    __global float* y = Y + (size_t)r * (size_t)cols;
    float s = 0.0f;
    for (int j = lid; j < cols; j += NT) s += x[j] * x[j];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NT / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = 1.0f / sqrt(red[0] / (float)cols + eps);
    for (int j = lid; j < cols; j += NT) y[j] = x[j] * inv * W[j];
}

// Пер-головая RMS-норма: группа на (строка, голова), вес w[hd] общий на головы.
// y[r, hh, j] = x[r, hh, j] / sqrt(mean_j(x²) + eps) · w[j]
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void rmsnorm_head(__global const float* X, __global const float* W, __global float* Y,
                  const int hd, const float eps, const int ngroups)
{
    __local float red[NT];
    const int g = (int)get_group_id(0);
    if (g >= ngroups) return;          // хвост сетки: равномерно по work-group
    const int lid = (int)get_local_id(0);
    __global const float* x = X + (size_t)g * (size_t)hd;
    __global float* y = Y + (size_t)g * (size_t)hd;
    float s = 0.0f;
    for (int j = lid; j < hd; j += NT) s += x[j] * x[j];
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NT / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = 1.0f / sqrt(red[0] / (float)hd + eps);
    for (int j = lid; j < hd; j += NT) y[j] = x[j] * inv * W[j];
}

// y[i] = x[i] * w[i % cols]  (масштаб по столбцу, как mul_vec)
__kernel void scale_cols(__global const float* X, __global const float* W,
                         __global float* Y, const int total, const int cols)
{
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    Y[i] = X[i] * W[i % cols];
}

// y[i] = x[i] * w[i / cols]  (масштаб по строке, как mul_rows)
__kernel void scale_rows(__global const float* X, __global const float* W,
                         __global float* Y, const int total, const int cols)
{
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    Y[i] = X[i] * W[i / cols];
}

// y[i] = x[i] * a + b
__kernel void axpy(__global const float* X, __global float* Y,
                   const int total, const float a, const float b)
{
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    Y[i] = X[i] * a + b;
}

// situ: gu [rows, 2F] → y [rows, F]
//   y = β·tanh(g/β)·sigmoid(g) · λ·tanh(u/λ)
static inline float sigmoid_(float v) { return 1.0f / (1.0f + exp(-v)); }

__kernel void situ(__global const float* GU, __global float* Y,
                   const int rows, const int f, const float beta, const float lin)
{
    const int i = (int)get_global_id(0);       // rows * f
    if (i >= rows * f) return;
    const int r = i / f;
    const int j = i - r * f;
    const float g = GU[(size_t)r * 2 * f + j];
    const float u = GU[(size_t)r * 2 * f + f + j];
    const float a = beta * tanh(g / beta) * sigmoid_(g);
    const float b = lin * tanh(u / lin);
    Y[i] = a * b;
}

// QK-клип по головам: v = x·scale (по каналу), затем v · t/max(‖v‖, t).
// 08.12: вход может быть ШИРЕ и со СДВИГОМ (слитные проекции q‖rel: X —
// [T, h·d + h·nr], клип режет либо q-часть, либо rel-часть). Поэтому у ядра
// отдельные xstride/xoff для входа и обычная раскладка выхода [T, heads·dim].
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void clip_heads(__global const float* X, __global const float* S, __global float* Y,
                const int heads, const int dim, const float t, const int has_scale,
                const int xstride, const int xoff)
{
    __local float red[NT];
    const int r = (int)get_group_id(0);
    const int hh = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const size_t ibase = (size_t)r * (size_t)xstride + (size_t)hh * (size_t)dim + (size_t)xoff;
    const size_t obase = (size_t)r * (size_t)(heads * dim) + (size_t)hh * (size_t)dim;
    float s = 0.0f;
    for (int i = lid; i < dim; i += NT) {
        const float sc = has_scale ? S[hh * dim + i] : 1.0f;
        const float v = X[ibase + i] * sc;
        s += v * v;
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NT / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float nrm = sqrt(red[0]);
    const float f = t / fmax(nrm, t);
    for (int i = lid; i < dim; i += NT) {
        const float sc = has_scale ? S[hh * dim + i] : 1.0f;
        Y[obase + i] = X[ibase + i] * sc * f;
    }
}

// Парный QK-клип q и rel из слитной проекции q‖rel одним запуском:
// группы 0..h-1 — q (dim d, scale SQ, порог tq, столбцы [0, h·d));
// группы h..2h-1 — rel (dim nr, scale SR, порог tr, столбцы [offr, offr+h·nr)).
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void clip_heads_pair(__global const float* X, __global const float* SQ,
                     __global const float* SR, __global float* YQ, __global float* YR,
                     const int h, const int d, const int nr,
                     const float tq, const float tr, const int xstride, const int offr)
{
    __local float red[NT];
    const int r = (int)get_group_id(0);
    const int g = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int is_r = (g >= h) ? 1 : 0;
    const int hh = is_r ? (g - h) : g;
    const int dim = is_r ? nr : d;
    const float thr = is_r ? tr : tq;
    __global const float* S = is_r ? SR : SQ;
    __global float* Y = is_r ? YR : YQ;
    const int xoff = is_r ? offr : 0;
    const int ystride = is_r ? h * nr : h * d;
    const size_t ibase = (size_t)r * (size_t)xstride + (size_t)xoff + (size_t)hh * (size_t)dim;
    const size_t obase = (size_t)r * (size_t)ystride + (size_t)hh * (size_t)dim;
    float s = 0.0f;
    for (int i = lid; i < dim; i += NT) {
        const float v = X[ibase + i] * S[hh * dim + i];
        s += v * v;
    }
    red[lid] = s;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NT / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float nrm = sqrt(red[0]);
    const float f = thr / fmax(nrm, thr);
    for (int i = lid; i < dim; i += NT) {
        Y[obase + i] = X[ibase + i] * S[hh * dim + i] * f;
    }
}

// Парная пост-обработка K/V после свёрток одним запуском:
// группа (row, hh< hkv) — QK-клип K (scale=None): v·t/max(‖v‖,t);
// группа (row, hh>=hkv) — rmsnorm_head V: v/sqrt(mean(v²)+eps)·w.
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void post_kv(__global const float* KC, __global const float* VC, __global const float* W,
             __global float* K, __global float* V,
             const int rows, const int hkv, const int d, const float clip_t, const float eps)
{
    __local float red[NT];
    const int r = (int)get_group_id(0);
    if (r >= rows) return;
    const int g = (int)get_group_id(1);
    const int is_v = (g >= hkv) ? 1 : 0;
    const int hh = is_v ? (g - hkv) : g;
    const int lid = (int)get_local_id(0);
    const size_t base = ((size_t)r * (size_t)hkv + (size_t)hh) * (size_t)d;
    const __global float* x = (is_v ? VC : KC) + base;
    __global float* y = (is_v ? V : K) + base;
    float ssum = 0.0f;
    for (int j = lid; j < d; j += NT) ssum += x[j] * x[j];
    red[lid] = ssum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NT / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (is_v) {
        const float inv = 1.0f / sqrt(red[0] / (float)d + eps);
        for (int j = lid; j < d; j += NT) y[j] = x[j] * inv * W[j];
    } else {
        const float nrm = sqrt(red[0]);
        const float f = clip_t / fmax(nrm, clip_t);
        for (int j = lid; j < d; j += NT) y[j] = x[j] * f;
    }
}

// Парная пост-обработка K/V сразу в KV-кэш (строки pos..pos+rows-1):
// убирает отдельный запуск kv_update2 и промежуточные тензоры K/V.
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void post_kv_cache(__global const float* KC, __global const float* VC, __global const float* W,
                   __global float* KCK, __global float* VCK,
                   const int rows, const int hkv, const int d, const int cap,
                   const int pos, const float clip_t, const float eps)
{
    __local float red[NT];
    const int r = (int)get_group_id(0);
    if (r >= rows) return;
    const int g = (int)get_group_id(1);
    const int is_v = (g >= hkv) ? 1 : 0;
    const int hh = is_v ? (g - hkv) : g;
    const int lid = (int)get_local_id(0);
    const int gd = hkv * d;
    const size_t ibase = ((size_t)r * (size_t)hkv + (size_t)hh) * (size_t)d;
    const __global float* x = (is_v ? VC : KC) + ibase;
    __global float* y = (is_v ? VCK : KCK)
        + (size_t)(pos + r) * (size_t)gd + (size_t)hh * (size_t)d;
    float ssum = 0.0f;
    for (int j = lid; j < d; j += NT) ssum += x[j] * x[j];
    red[lid] = ssum;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NT / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (is_v) {
        const float inv = 1.0f / sqrt(red[0] / (float)d + eps);
        for (int j = lid; j < d; j += NT) y[j] = x[j] * inv * W[j];
    } else {
        const float nrm = sqrt(red[0]);
        const float f = clip_t / fmax(nrm, clip_t);
        for (int j = lid; j < d; j += NT) y[j] = x[j] * f;
    }
}

// Fused SWA K/V: свёртка K и V из общего входа X (окна xoff_k/xoff_v) +
// QK-клип K / rmsnorm_head V + запись в KV-кэш. Одна work-group на голову
// (K и V — отдельные группы), потоки делят d каналов; t строк идут
// последовательно, состояние свёртки обновляется в конце.
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void conv_kv_post_cache(__global const float* X,
                        __global const float* WK, __global const float* WV,
                        __global const float* SK, __global const float* SV,
                        __global float* NSK, __global float* NSV,
                        __global const float* VW,
                        __global float* KCK, __global float* VCK,
                        const int t, const int c, const int k, const int hkv,
                        const int d, const int xstride, const int xoffk,
                        const int xoffv, const int cap, const int pos,
                        const float clip_t, const float eps)
{
    __local float red[NT];
    __local float cv[128];
    const int lid = (int)get_local_id(0);
    const int gidx = (int)get_group_id(0);
    const int is_v = (gidx >= hkv) ? 1 : 0;
    const int hh = is_v ? (gidx - hkv) : gidx;
    const int k1 = k - 1;
    const int cbase = hh * d;
    const int xoff = is_v ? xoffv : xoffk;
    const __global float* W = is_v ? WV : WK;
    const __global float* S = is_v ? SV : SK;
    __global float* NS = is_v ? NSV : NSK;
    __global float* KC = is_v ? VCK : KCK;
    const float inv = 1.0f / sqrt((float)(k + 1));
    for (int tt = 0; tt < t; ++tt) {
        for (int i = lid; i < d; i += NT) {
            const int ch = cbase + i;
            float acc = 0.0f;
            for (int j = 0; j < k; ++j) {
                const int p = tt + j;
                const float a = (p < k1) ? S[(size_t)ch * k1 + p]
                    : X[(size_t)(p - k1) * (size_t)xstride + (size_t)xoff + (size_t)ch];
                acc += W[(size_t)ch * k + j] * a;
            }
            const float xcur =
                X[(size_t)tt * (size_t)xstride + (size_t)xoff + (size_t)ch];
            cv[i] = (xcur + acc) * inv;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        float ss = 0.0f;
        for (int i = lid; i < d; i += NT) ss += cv[i] * cv[i];
        red[lid] = ss;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = NT / 2; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        __global float* row =
            KC + (size_t)(pos + tt) * (size_t)c + (size_t)cbase;
        if (is_v) {
            const float invr = 1.0f / sqrt(red[0] / (float)d + eps);
            for (int i = lid; i < d; i += NT) row[i] = cv[i] * invr * VW[i];
        } else {
            const float nrm = sqrt(red[0]);
            const float f = clip_t / fmax(nrm, clip_t);
            for (int i = lid; i < d; i += NT) row[i] = cv[i] * f;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    for (int i = lid; i < d; i += NT) {
        const int ch = cbase + i;
        for (int j = 0; j < k1; ++j) {
            const int p = t + j;
            const float a = (p < k1) ? S[(size_t)ch * k1 + p]
                : X[(size_t)(p - k1) * (size_t)xstride + (size_t)xoff + (size_t)ch];
            NS[(size_t)ch * k1 + j] = a;
        }
    }
}

// embedding: y[r,:] = table[idx[r],:]
__kernel void gather_rows(__global const int* IDX, __global const float* T,
                          __global float* Y, const int rows, const int cols)
{
    const int i = (int)get_global_id(0);       // rows * cols
    if (i >= rows * cols) return;
    const int r = i / cols;
    const int j = i - r * cols;
    Y[i] = T[(size_t)IDX[r] * (size_t)cols + j];
}
"#;

fn ceil_div(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

/// `y[r,c] = x[r,c] / sqrt(mean_c(x²)+eps) · w[c]`.
pub fn rmsnorm(
    o: &Ocl,
    x: &[f32],
    rows: usize,
    cols: usize,
    w: &[f32],
    eps: f32,
) -> Result<Vec<f32>, String> {
    assert_eq!(x.len(), rows * cols);
    assert_eq!(w.len(), cols);
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "rmsnorm")?;
    let xb = o.buffer(x, false)?;
    let wb = o.buffer(w, false)?;
    let yb = o.buffer_out::<f32>(rows * cols)?;
    let (c, e) = (cols as i32, eps);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 5] = [
        (sz, &xb as *const _ as *const _),
        (sz, &wb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &c as *const _ as *const _),
        (std::mem::size_of::<f32>(), &e as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, rows * 64, 64)?;
    let mut y = vec![0f32; rows * cols];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

/// `y[i] = x[i] · w[i % cols]` (масштаб по столбцу) либо `w[i / cols]` (по строке).
pub fn scale(o: &Ocl, x: &[f32], w: &[f32], cols: usize, by_row: bool) -> Result<Vec<f32>, String> {
    let prog = o.program(SRC)?;
    let name = if by_row { "scale_rows" } else { "scale_cols" };
    let kern = o.kernel(prog, name)?;
    let xb = o.buffer(x, false)?;
    let wb = o.buffer(w, false)?;
    let yb = o.buffer_out::<f32>(x.len())?;
    let (total, c) = (x.len() as i32, cols as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 4] = [
        (sz, &xb as *const _ as *const _),
        (sz, &wb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &total as *const _ as *const _),
    ];
    let mut all = args.to_vec();
    all.push((std::mem::size_of::<i32>(), &c as *const _ as *const _));
    o.set_args(kern, &all)?;
    let g = ceil_div(x.len(), 256) * 256;
    o.run(kern, g, 256)?;
    let mut y = vec![0f32; x.len()];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

/// situ: `gu [rows, 2F] → y [rows, F]`.
pub fn situ(
    o: &Ocl,
    gu: &[f32],
    rows: usize,
    f: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<Vec<f32>, String> {
    assert_eq!(gu.len(), rows * 2 * f);
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "situ")?;
    let gb = o.buffer(gu, false)?;
    let yb = o.buffer_out::<f32>(rows * f)?;
    let (r, ff) = (rows as i32, f as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &gb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &r as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ff as *const _ as *const _),
        (std::mem::size_of::<f32>(), &beta as *const _ as *const _),
        (
            std::mem::size_of::<f32>(),
            &linear_beta as *const _ as *const _,
        ),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil_div(rows * f, 256) * 256, 256)?;
    let mut y = vec![0f32; rows * f];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

/// QK-клип по головам; `scale = None` — без per-channel множителя.
/// `xstride`/`xoff` — шаг строки и смещение столбца ВХОДА (слитные проекции).
#[allow(clippy::too_many_arguments)]
pub fn clip_heads(
    o: &Ocl,
    x: &[f32],
    rows: usize,
    heads: usize,
    dim: usize,
    scale: Option<&[f32]>,
    t: f32,
    xstride: usize,
    xoff: usize,
) -> Result<Vec<f32>, String> {
    assert_eq!(x.len(), rows * xstride);
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "clip_heads")?;
    let xb = o.buffer(x, false)?;
    let dummy = vec![1.0f32; heads * dim];
    let sb = o.buffer(scale.unwrap_or(&dummy), false)?;
    let yb = o.buffer_out::<f32>(rows * heads * dim)?;
    let (hh, d) = (heads as i32, dim as i32);
    let has = i32::from(scale.is_some());
    let (xs, xo) = (xstride as i32, xoff as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 8] = [
        (sz, &xb as *const _ as *const _),
        (sz, &sb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hh as *const _ as *const _),
        (std::mem::size_of::<i32>(), &d as *const _ as *const _),
        (std::mem::size_of::<f32>(), &t as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xs as *const _ as *const _),
    ];
    let mut all = args.to_vec();
    all.push((std::mem::size_of::<i32>(), &xo as *const _ as *const _));
    o.set_args(kern, &all)?;
    o.run2d(kern, rows * 64, heads, &[64, 1])?;
    let mut y = vec![0f32; rows * heads * dim];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

/// `y[r,:] = table[idx[r],:]`.
pub fn embedding(o: &Ocl, idx: &[u32], table: &[f32], cols: usize) -> Result<Vec<f32>, String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "gather_rows")?;
    let ib: Vec<i32> = idx.iter().map(|&v| v as i32).collect();
    let ibuf = o.buffer(&ib, false)?;
    let tb = o.buffer(table, false)?;
    let yb = o.buffer_out::<f32>(idx.len() * cols)?;
    let (r, c) = (idx.len() as i32, cols as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 5] = [
        (sz, &ibuf as *const _ as *const _),
        (sz, &tb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &r as *const _ as *const _),
        (std::mem::size_of::<i32>(), &c as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil_div(idx.len() * cols, 256) * 256, 256)?;
    let mut y = vec![0f32; idx.len() * cols];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

// ── device→device версии тех же ядер (без подъёма на хост) ──────────────

/// `y = rmsnorm(x)·w` прямо по буферам VRAM.
pub fn rmsnorm_dev(
    o: &Ocl,
    x: &OclTensor,
    w: &OclTensor,
    y: &OclTensor,
    rows: usize,
    cols: usize,
    eps: f32,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "rmsnorm")?;
    let (c, e) = (cols as i32, eps);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 5] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &c as *const _ as *const _),
        (std::mem::size_of::<f32>(), &e as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, rows * 64, 64)
}

/// Пер-головая RMS-норма по буферам: `x` [rows, h·hd], `w` [hd], `y` как `x`.
pub fn rmsnorm_head_dev(
    o: &Ocl,
    x: &OclTensor,
    w: &OclTensor,
    y: &OclTensor,
    rows: usize,
    h: usize,
    hd: usize,
    eps: f32,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "rmsnorm_head")?;
    let ngroups = rows * h;
    let (hd_i, ng) = (hd as i32, ngroups as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hd_i as *const _ as *const _),
        (std::mem::size_of::<f32>(), &eps as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ng as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ngroups * 64, 64)
}

/// Масштаб по строке (`by_row`) или по столбцу — по буферам.
pub fn scale_dev(
    o: &Ocl,
    x: &OclTensor,
    w: &OclTensor,
    y: &OclTensor,
    cols: usize,
    by_row: bool,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let name = if by_row { "scale_rows" } else { "scale_cols" };
    let kern = o.kernel(prog, name)?;
    let (total, c) = (y.len as i32, cols as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 5] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &total as *const _ as *const _),
        (std::mem::size_of::<i32>(), &c as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil_div(y.len, 256) * 256, 256)
}

/// Embedding: `y[r, :] = table[idx[r], :]` по буферам; индексы — буфер i32.
pub fn embedding_dev(
    o: &Ocl,
    idx: &OclTensor,
    table: &OclTensor,
    y: &OclTensor,
    rows: usize,
    cols: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "gather_rows")?;
    let (r, c) = (rows as i32, cols as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 5] = [
        (sz, &idx.buf as *const _ as *const _),
        (sz, &table.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &r as *const _ as *const _),
        (std::mem::size_of::<i32>(), &c as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil_div(rows * cols, 256) * 256, 256)
}

/// `situ` по буферам: `gu [rows, 2F] → y [rows, F]`.
pub fn situ_dev(
    o: &Ocl,
    gu: &OclTensor,
    y: &OclTensor,
    rows: usize,
    f: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "situ")?;
    let (r, ff) = (rows as i32, f as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &gu.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &r as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ff as *const _ as *const _),
        (std::mem::size_of::<f32>(), &beta as *const _ as *const _),
        (
            std::mem::size_of::<f32>(),
            &linear_beta as *const _ as *const _,
        ),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil_div(rows * f, 256) * 256, 256)
}

/// QK-клип голов по буферам (`has_scale = false` — без per-channel множителя).
/// `xstride`/`xoff` — шаг строки и смещение столбца ВХОДА: позволяет резать
/// клип из слитной проекции (q‖rel) без вид-тензоров.
#[allow(clippy::too_many_arguments)]
pub fn clip_heads_dev(
    o: &Ocl,
    x: &OclTensor,
    scale: &OclTensor,
    y: &OclTensor,
    rows: usize,
    heads: usize,
    dim: usize,
    t: f32,
    has_scale: bool,
    xstride: usize,
    xoff: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "clip_heads")?;
    let (hh, d) = (heads as i32, dim as i32);
    let has = i32::from(has_scale);
    let (xs, xo) = (xstride as i32, xoff as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 9] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &scale.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hh as *const _ as *const _),
        (std::mem::size_of::<i32>(), &d as *const _ as *const _),
        (std::mem::size_of::<f32>(), &t as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xs as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xo as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run2d(kern, rows * 64, heads, &[64, 1])
}

/// Парный клип q и rel из слитной проекции q‖rel ОДНИМ запуском.
/// `qscale`/`rscale` — per-channel множители [h·d]/[h·nr] (в боевом пути всегда есть).
#[allow(clippy::too_many_arguments)]
pub fn clip_heads_pair_dev(
    o: &Ocl,
    x: &OclTensor,
    qscale: &OclTensor,
    rscale: &OclTensor,
    yq: &OclTensor,
    yr: &OclTensor,
    rows: usize,
    h: usize,
    d: usize,
    nr: usize,
    tq: f32,
    tr: f32,
    xstride: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "clip_heads_pair")?;
    let (hi, di, nri) = (h as i32, d as i32, nr as i32);
    let (xs, offr) = (xstride as i32, (h * d) as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 12] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &qscale.buf as *const _ as *const _),
        (sz, &rscale.buf as *const _ as *const _),
        (sz, &yq.buf as *const _ as *const _),
        (sz, &yr.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nri as *const _ as *const _),
        (std::mem::size_of::<f32>(), &tq as *const _ as *const _),
        (std::mem::size_of::<f32>(), &tr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xs as *const _ as *const _),
        (std::mem::size_of::<i32>(), &offr as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run2d(kern, rows * 64, 2 * h, &[64, 1])
}

/// Парная пост-обработка K/V одним запуском: QK-клип K + rmsnorm_head V.
#[allow(clippy::too_many_arguments)]
pub fn post_kv_dev(
    o: &Ocl,
    kc: &OclTensor,
    vc: &OclTensor,
    w: &OclTensor,
    k: &OclTensor,
    v: &OclTensor,
    rows: usize,
    hkv: usize,
    d: usize,
    clip_t: f32,
    eps: f32,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "post_kv")?;
    let (ri, hi, di) = (rows as i32, hkv as i32, d as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 10] = [
        (sz, &kc.buf as *const _ as *const _),
        (sz, &vc.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &k.buf as *const _ as *const _),
        (sz, &v.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ri as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<f32>(), &clip_t as *const _ as *const _),
        (std::mem::size_of::<f32>(), &eps as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run2d(kern, rows * 64, 2 * hkv, &[64, 1])
}

/// То же, что `post_kv_dev`, но сразу пишет результат в KV-кэш
/// `[1, cap, hkv*d]` в позиции `pos .. pos+rows-1`.
#[allow(clippy::too_many_arguments)]
pub fn post_kv_cache_dev(
    o: &Ocl,
    kc: &OclTensor,
    vc: &OclTensor,
    w: &OclTensor,
    kck: &OclTensor,
    vck: &OclTensor,
    rows: usize,
    hkv: usize,
    d: usize,
    cap: usize,
    pos: usize,
    clip_t: f32,
    eps: f32,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "post_kv_cache")?;
    let (ri, hi, di, ci, pi) = (
        rows as i32,
        hkv as i32,
        d as i32,
        cap as i32,
        pos as i32,
    );
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 12] = [
        (sz, &kc.buf as *const _ as *const _),
        (sz, &vc.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &kck.buf as *const _ as *const _),
        (sz, &vck.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ri as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &pi as *const _ as *const _),
        (std::mem::size_of::<f32>(), &clip_t as *const _ as *const _),
        (std::mem::size_of::<f32>(), &eps as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run2d(kern, rows * 64, 2 * hkv, &[64, 1])
}

/// Fused SWA K/V: свёртки из общего входа + пост-обработка + запись в кэш.
#[allow(clippy::too_many_arguments)]
pub fn conv_kv_post_cache_dev(
    o: &Ocl,
    x: &OclTensor,
    wk: &OclTensor,
    wv: &OclTensor,
    sk: &OclTensor,
    sv: &OclTensor,
    nsk: &OclTensor,
    nsv: &OclTensor,
    vw: &OclTensor,
    kck: &OclTensor,
    vck: &OclTensor,
    t: usize,
    c: usize,
    k_args: usize,
    hkv: usize,
    d: usize,
    xstride: usize,
    xoffk: usize,
    xoffv: usize,
    cap: usize,
    pos: usize,
    clip_t: f32,
    eps: f32,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "conv_kv_post_cache")?;
    let (ti, ci, ki, hi) = (t as i32, c as i32, k_args as i32, hkv as i32);
    let (di, xsi, xok, xov) = (d as i32, xstride as i32, xoffk as i32, xoffv as i32);
    let (capi, pi) = (cap as i32, pos as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 22] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &wk.buf as *const _ as *const _),
        (sz, &wv.buf as *const _ as *const _),
        (sz, &sk.buf as *const _ as *const _),
        (sz, &sv.buf as *const _ as *const _),
        (sz, &nsk.buf as *const _ as *const _),
        (sz, &nsv.buf as *const _ as *const _),
        (sz, &vw.buf as *const _ as *const _),
        (sz, &kck.buf as *const _ as *const _),
        (sz, &vck.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xok as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xov as *const _ as *const _),
        (std::mem::size_of::<i32>(), &capi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &pi as *const _ as *const _),
        (std::mem::size_of::<f32>(), &clip_t as *const _ as *const _),
        (std::mem::size_of::<f32>(), &eps as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, 2 * hkv * 64, 64)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lcg(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 24) & 0xFF) as f32 / 128.0) - 1.0
            })
            .collect()
    }

    #[test]
    fn opencl_ops_match_cpu_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, cols) = (7usize, 300usize); // cols не кратно NT — проверяем хвост
        let x = lcg(rows * cols, 0x1234);
        let w = lcg(cols, 0x5678);

        // rmsnorm
        let y = rmsnorm(&o, &x, rows, cols, &w, 1e-6).expect("rmsnorm");
        let mut max = 0f32;
        for r in 0..rows {
            let row = &x[r * cols..(r + 1) * cols];
            let ms: f32 = row.iter().map(|v| v * v).sum::<f32>() / cols as f32;
            let inv = 1.0 / (ms + 1e-6).sqrt();
            for j in 0..cols {
                max = max.max((y[r * cols + j] - row[j] * inv * w[j]).abs());
            }
        }
        eprintln!("rmsnorm max|Δ|={max:.3e}");
        assert!(max < 1e-5, "rmsnorm: {max}");

        // масштабы
        let wr = lcg(rows, 0x9abc);
        let y = scale(&o, &x, &wr, cols, true).expect("scale_rows");
        let mut max = 0f32;
        for r in 0..rows {
            for j in 0..cols {
                max = max.max((y[r * cols + j] - x[r * cols + j] * wr[r]).abs());
            }
        }
        eprintln!("scale_rows max|Δ|={max:.3e}");
        assert!(max < 1e-6);
        let y = scale(&o, &x, &w, cols, false).expect("scale_cols");
        let mut max = 0f32;
        for i in 0..x.len() {
            max = max.max((y[i] - x[i] * w[i % cols]).abs());
        }
        eprintln!("scale_cols max|Δ|={max:.3e}");
        assert!(max < 1e-6);

        // situ
        let f = 64usize;
        let gu = lcg(3 * 2 * f, 0xdef0);
        let (beta, lin) = (4.0f32, 25.0f32);
        let y = situ(&o, &gu, 3, f, beta, lin).expect("situ");
        let mut max = 0f32;
        for r in 0..3 {
            for j in 0..f {
                let g = gu[r * 2 * f + j];
                let u = gu[r * 2 * f + f + j];
                let want =
                    beta * (g / beta).tanh() * (1.0 / (1.0 + (-g).exp())) * lin * (u / lin).tanh();
                max = max.max((y[r * f + j] - want).abs());
            }
        }
        eprintln!("situ max|Δ|={max:.3e}");
        assert!(max < 1e-5, "situ: {max}");

        // clip_heads (со scale и без)
        let (heads, dim) = (4usize, 32usize);
        let xh = lcg(3 * heads * dim, 0xbeef);
        let sc = lcg(heads * dim, 0xfeed);
        for use_scale in [false, true] {
            let y = clip_heads(
                &o,
                &xh,
                3,
                heads,
                dim,
                if use_scale { Some(&sc) } else { None },
                22.63,
                heads * dim,
                0,
            )
            .expect("clip");
            let mut max = 0f32;
            for r in 0..3 {
                for hh in 0..heads {
                    let base = r * heads * dim + hh * dim;
                    let mut nrm = 0f32;
                    for i in 0..dim {
                        let v = xh[base + i] * if use_scale { sc[hh * dim + i] } else { 1.0 };
                        nrm += v * v;
                    }
                    let fac = 22.63 / nrm.sqrt().max(22.63);
                    for i in 0..dim {
                        let v = xh[base + i] * if use_scale { sc[hh * dim + i] } else { 1.0 };
                        max = max.max((y[base + i] - v * fac).abs());
                    }
                }
            }
            eprintln!("clip_heads(scale={use_scale}) max|Δ|={max:.3e}");
            assert!(max < 1e-5, "clip_heads: {max}");
        }

        // embedding
        let table = lcg(16 * 40, 0x1111);
        let idx = [3u32, 0, 15, 3];
        let y = embedding(&o, &idx, &table, 40).expect("embedding");
        let mut max = 0f32;
        for (r, &i) in idx.iter().enumerate() {
            for j in 0..40 {
                max = max.max((y[r * 40 + j] - table[i as usize * 40 + j]).abs());
            }
        }
        eprintln!("embedding max|Δ|={max:.3e}");
        assert_eq!(max, 0.0);
    }

    /// Смещение столбца: клип из ШИРОКОЙ матрицы окном [off, off+heads·dim)
    /// обязан побитово совпасть с клипом отдельного среза.
    #[test]
    fn opencl_clip_heads_offset_matches_slice() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, heads, dim) = (3usize, 4usize, 8usize);
        // Слитная матрица: окно q в начале, окно rel — со сдвигом heads·dim.
        let stride = 2 * heads * dim;
        let xw = lcg(rows * stride, 0x0FF5);
        let xoff = heads * dim;
        let wide =
            clip_heads(&o, &xw, rows, heads, dim, None, 22.63, stride, xoff).expect("offset clip");
        let narrow: Vec<f32> = (0..rows)
            .flat_map(|r| xw[r * stride + xoff..r * stride + xoff + heads * dim].to_vec())
            .collect();
        let want = clip_heads(&o, &narrow, rows, heads, dim, None, 22.63, heads * dim, 0)
            .expect("plain clip");
        let max = wide
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("clip_heads offset: max|Δ|={max:.3e}");
        assert_eq!(max, 0.0, "окно клипа расходится с отдельным срезом: {max}");
    }

    #[test]
    fn opencl_clip_qr_matches_separate() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, h, d, nr) = (3usize, 4usize, 8usize, 4usize);
        let stride = h * d + h * nr;
        let xw = lcg(rows * stride, 0x0A11);
        let sq = lcg(h * d, 0x0B22);
        let sr = lcg(h * nr, 0x0C33);
        let (tq, tr) = (22.63f32, 8.0f32);
        let want_q = clip_heads(&o, &xw, rows, h, d, Some(&sq), tq, stride, 0).expect("host q");
        let want_r =
            clip_heads(&o, &xw, rows, h, nr, Some(&sr), tr, stride, h * d).expect("host r");
        let xb = o.upload_f32(&xw).expect("x");
        let sqb = o.upload_f32(&sq).expect("sq");
        let srb = o.upload_f32(&sr).expect("sr");
        let qb = o.alloc(rows * h * d, 4).expect("q");
        let rb = o.alloc(rows * h * nr, 4).expect("r");
        clip_heads_pair_dev(
            &o, &xb, &sqb, &srb, &qb, &rb, rows, h, d, nr, tq, tr, stride,
        )
        .expect("clip pair");
        let got_q = o.download_f32(&qb).expect("q out");
        let got_r = o.download_f32(&rb).expect("r out");
        let mdiff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        let mq = mdiff(&got_q, &want_q);
        let mr = mdiff(&got_r, &want_r);
        eprintln!("clip_qr: max|Δ| q={mq:.3e} r={mr:.3e}");
        assert!(mq < 1e-6 && mr < 1e-6, "clip_qr: q={mq} r={mr}");
    }

    #[test]
    fn opencl_rmsnorm_head_matches_cpu() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, h, hd) = (5usize, 4usize, 8usize);
        let cols = h * hd;
        let x = lcg(rows * cols, 0x51A1);
        let w = lcg(hd, 0x52B2);
        let eps = 1e-6f32;
        let xb = o.upload_f32(&x).expect("x");
        let wb = o.upload_f32(&w).expect("w");
        let yb = o.alloc(rows * cols, 4).expect("y");
        rmsnorm_head_dev(&o, &xb, &wb, &yb, rows, h, hd, eps).expect("rmsnorm_head");
        let got = o.download_f32(&yb).expect("read y");
        let mut want = vec![0f32; rows * cols];
        for r in 0..rows {
            for hh in 0..h {
                let base = r * cols + hh * hd;
                let ms: f32 = (0..hd).map(|j| x[base + j] * x[base + j]).sum::<f32>() / hd as f32;
                let inv = 1.0 / (ms + eps).sqrt();
                for j in 0..hd {
                    want[base + j] = x[base + j] * inv * w[j];
                }
            }
        }
        let max = got
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        eprintln!("rmsnorm_head: max|Δ|={max:.3e}");
        assert!(max < 1e-5, "rmsnorm_head: {max}");
    }

    #[test]
    fn opencl_post_kv_matches_separate_ops() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, hkv, d) = (2usize, 3usize, 8usize);
        let kc = lcg(rows * hkv * d, 0xD11);
        let vc = lcg(rows * hkv * d, 0xD22);
        let ones = vec![1.0f32; d];
        let (clip_t, eps) = (22.63f32, 1e-6f32);
        let kcb = o.upload_f32(&kc).expect("kc");
        let vcb = o.upload_f32(&vc).expect("vc");
        let wb = o.upload_f32(&ones).expect("w");
        // эталон: отдельные ядра clip_heads_dev и rmsnorm_head_dev
        let kref = o.alloc(rows * hkv * d, 4).expect("kref");
        let vref = o.alloc(rows * hkv * d, 4).expect("vref");
        let dummy_s = o.upload_f32(&vec![1.0f32; hkv * d]).expect("dummy");
        clip_heads_dev(
            &o,
            &kcb,
            &dummy_s,
            &kref,
            rows,
            hkv,
            d,
            clip_t,
            false,
            hkv * d,
            0,
        )
        .expect("clip k");
        rmsnorm_head_dev(&o, &vcb, &wb, &vref, rows, hkv, d, eps).expect("rms v");
        let kb = o.alloc(rows * hkv * d, 4).expect("k");
        let vb = o.alloc(rows * hkv * d, 4).expect("v");
        post_kv_dev(&o, &kcb, &vcb, &wb, &kb, &vb, rows, hkv, d, clip_t, eps).expect("post_kv");
        let gk = o.download_f32(&kb).expect("read k");
        let gv = o.download_f32(&vb).expect("read v");
        let rk = o.download_f32(&kref).expect("read kref");
        let rv = o.download_f32(&vref).expect("read vref");
        let mdiff = |a: &[f32], b: &[f32]| -> f32 {
            a.iter()
                .zip(b)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max)
        };
        let mk = mdiff(&gk, &rk);
        let mv = mdiff(&gv, &rv);
        eprintln!("post_kv: max|Δ| k={mk:.3e} v={mv:.3e}");
        assert!(mk < 1e-6 && mv < 1e-6, "post_kv: k={mk} v={mv}");
    }

    #[test]
    fn opencl_post_kv_cache_matches_post_kv_and_update() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, hkv, d, cap, pos) = (2usize, 3usize, 8usize, 5usize, 2usize);
        let g = hkv * d;
        let kc = lcg(rows * g, 0xC11);
        let vc = lcg(rows * g, 0xC22);
        let ones = vec![1.0f32; d];
        let (clip_t, eps) = (22.63f32, 1e-6f32);
        let kcb = o.upload_f32(&kc).expect("kc");
        let vcb = o.upload_f32(&vc).expect("vc");
        let wb = o.upload_f32(&ones).expect("w");
        // Эталон: post_kv_dev + ручная запись в позиции pos..pos+rows.
        let kb = o.alloc(rows * g, 4).expect("k");
        let vb = o.alloc(rows * g, 4).expect("v");
        post_kv_dev(&o, &kcb, &vcb, &wb, &kb, &vb, rows, hkv, d, clip_t, eps)
            .expect("post_kv");
        let ref_k = o.download_f32(&kb).expect("read k");
        let ref_v = o.download_f32(&vb).expect("read v");
        let zeros = vec![0f32; cap * g];
        let kck = o.upload_f32(&zeros).expect("kck");
        let vck = o.upload_f32(&zeros).expect("vck");
        post_kv_cache_dev(
            &o, &kcb, &vcb, &wb, &kck, &vck, rows, hkv, d, cap, pos, clip_t, eps,
        )
        .expect("post_kv_cache");
        let got_k = o.download_f32(&kck).expect("read kck");
        let got_v = o.download_f32(&vck).expect("read vck");
        let mut max = 0f32;
        for r in 0..rows {
            for j in 0..g {
                max = max.max((got_k[(pos + r) * g + j] - ref_k[r * g + j]).abs());
                max = max.max((got_v[(pos + r) * g + j] - ref_v[r * g + j]).abs());
            }
        }
        // строки вне [pos, pos+rows) не должны измениться
        for r in 0..cap {
            if r >= pos && r < pos + rows {
                continue;
            }
            for j in 0..g {
                max = max.max(got_k[r * g + j].abs()).max(got_v[r * g + j].abs());
            }
        }
        eprintln!("post_kv_cache: max|Δ|={max:.3e}");
        assert!(max < 1e-6, "post_kv_cache: {max}");
    }

    /// Fused SWA K/V (свёртка K/V из общего входа с окнами + клип K /
    /// rmsnorm V + запись в кэш) против CPU-эталона, включая состояния.
    #[test]
    fn opencl_conv_kv_post_cache_matches_cpu() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        for (t, pos) in [(1usize, 4usize), (3usize, 2usize)] {
            let (hkv, d, k, cap) = (3usize, 8usize, 4usize, 8usize);
            let g = hkv * d;
            let k1 = k - 1;
            let stride = 2 * g + 7;
            let xoff_k = 3usize;
            let xoff_v = xoff_k + g;
            let x = lcg(t * stride, 0xA11 + t as u64);
            let wk = lcg(g * k, 0xB22 + t as u64);
            let wv = lcg(g * k, 0xC33 + t as u64);
            let sk = lcg(g * k1, 0xD44 + t as u64);
            let sv = lcg(g * k1, 0xE55 + t as u64);
            let vw = lcg(d, 0xF66 + t as u64);
            let (clip_t, eps) = (22.63f32, 1e-6f32);

            // CPU-эталон
            let inv = 1.0f32 / ((k + 1) as f32).sqrt();
            let conv = |w: &[f32], s: &[f32], xoff: usize| -> (Vec<f32>, Vec<f32>) {
                let mut y = vec![0f32; t * g];
                for tt in 0..t {
                    for ch in 0..g {
                        let mut acc = 0f32;
                        for j in 0..k {
                            let p = tt + j;
                            let a = if p < k1 {
                                s[ch * k1 + p]
                            } else {
                                x[(p - k1) * stride + xoff + ch]
                            };
                            acc += w[ch * k + j] * a;
                        }
                        y[tt * g + ch] = (x[tt * stride + xoff + ch] + acc) * inv;
                    }
                }
                let mut ns = vec![0f32; g * k1];
                for ch in 0..g {
                    for j in 0..k1 {
                        let p = t + j;
                        ns[ch * k1 + j] = if p < k1 {
                            s[ch * k1 + p]
                        } else {
                            x[(p - k1) * stride + xoff + ch]
                        };
                    }
                }
                (y, ns)
            };
            let (kc, nsk_ref) = conv(&wk, &sk, xoff_k);
            let (vc, nsv_ref) = conv(&wv, &sv, xoff_v);
            let mut want_k = vec![0f32; cap * g];
            let mut want_v = vec![0f32; cap * g];
            for tt in 0..t {
                for hh in 0..hkv {
                    let base = tt * g + hh * d;
                    let mut ss_k = 0f32;
                    let mut ss_v = 0f32;
                    for i in 0..d {
                        ss_k += kc[base + i] * kc[base + i];
                        ss_v += vc[base + i] * vc[base + i];
                    }
                    let fk = clip_t / ss_k.sqrt().max(clip_t);
                    let iv = 1.0f32 / (ss_v / d as f32 + eps).sqrt();
                    for i in 0..d {
                        want_k[(pos + tt) * g + hh * d + i] = kc[base + i] * fk;
                        want_v[(pos + tt) * g + hh * d + i] = vc[base + i] * iv * vw[i];
                    }
                }
            }

            let xb = o.upload_f32(&x).unwrap();
            let wkb = o.upload_f32(&wk).unwrap();
            let wvb = o.upload_f32(&wv).unwrap();
            let skb = o.upload_f32(&sk).unwrap();
            let svb = o.upload_f32(&sv).unwrap();
            let nskb = o.alloc(g * k1, 4).unwrap();
            let nsvb = o.alloc(g * k1, 4).unwrap();
            let vwb = o.upload_f32(&vw).unwrap();
            let kck = o.upload_f32(&vec![0f32; cap * g]).unwrap();
            let vck = o.upload_f32(&vec![0f32; cap * g]).unwrap();
            conv_kv_post_cache_dev(
                &o, &xb, &wkb, &wvb, &skb, &svb, &nskb, &nsvb, &vwb, &kck, &vck, t, g, k, hkv,
                d, stride, xoff_k, xoff_v, cap, pos, clip_t, eps,
            )
            .expect("conv_kv_post_cache");
            let got_k = o.download_f32(&kck).unwrap();
            let got_v = o.download_f32(&vck).unwrap();
            let got_nsk = o.download_f32(&nskb).unwrap();
            let got_nsv = o.download_f32(&nsvb).unwrap();
            let mut max = 0f32;
            for i in 0..cap * g {
                max = max
                    .max((got_k[i] - want_k[i]).abs())
                    .max((got_v[i] - want_v[i]).abs());
            }
            for i in 0..g * k1 {
                max = max
                    .max((got_nsk[i] - nsk_ref[i]).abs())
                    .max((got_nsv[i] - nsv_ref[i]).abs());
            }
            eprintln!("conv_kv_post_cache t={t} pos={pos}: max|Δ|={max:.3e}");
            assert!(max < 1e-5, "conv_kv_post_cache t={t}: {max}");
        }
    }
}
