//! Структурные операции Inkling на OpenCL: причинная свёртка с состоянием и
//! динамическими кранами, кросс-проходные гейты, depth-mix стека блоков.
//! Формулы — дословно из CPU-дефолтов `Backend::{inkling_conv,
//! inkling_control, inkling_mix}`, сверка — тестом против них.
//!
//! Тяжёлые проекции (W_down, W_gain, W_forget) здесь считаются по f32-весам
//! прямо в ядре: для декода это единицы тысяч MAC на токен. Квантованные
//! веса этих слоёв (если понадобится) пойдут через экспертный путь.

use super::Ocl;
use std::ffi::c_void;

// Исходник отдаётся наружу: device-обёртки ниже используют ТЕ ЖЕ ядра.
pub(crate) const SRC: &str = r#"
// ── свёртка: y[tt,ch] = (x[tt,ch] + Σ_j w[ch,j]·at(ch,tt+j)
//                        + Σ_lag d[tt, head·k+lag]·at(ch, tt+k−1−lag)) / √(k+k_dyn+1)
// at(ch,p) = state[ch·k1+p] при p < k1, иначе x[(p−k1)·c+ch]
// Вход X может быть ШИРЕ строкой (xstride) и со смещением столбца (xoff) —
// для слитных проекций k‖v (у OpenCL нет вид-тензоров со смещением).
// RES/has_res — опциональный остаток, прибавляемый ПОСЛЕ нормировки (fuse conv+add).
__kernel void conv(__global const float* X, __global const float* W,
                   __global const float* D, __global const float* S,
                   __global float* Y, __global float* NS,
                   __global const float* RES,
                   const int t, const int c, const int k, const int hkv,
                   const float inv, const int has_dyn,
                   const int xstride, const int xoff, const int has_res)
{
    const int ch = (int)get_global_id(0) % c;
    const int tt = (int)get_global_id(0) / c;
    if (tt >= t) return;
    const int k1 = k - 1;
    const int head = (has_dyn != 0) ? ch / (c / hkv) : 0;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int p = tt + j;
        const float a = (p < k1) ? S[ch * k1 + p] : X[(p - k1) * xstride + xoff + ch];
        acc += W[ch * k + j] * a;
    }
    if (has_dyn != 0) {
        for (int lag = 0; lag < k; ++lag) {
            const int p = tt + k - 1 - lag;
            const float a = (p < k1) ? S[ch * k1 + p] : X[(p - k1) * xstride + xoff + ch];
            acc += D[tt * (k * hkv) + head * k + lag] * a;
        }
    }
    float yv = (X[tt * xstride + xoff + ch] + acc) * inv;
    if (has_res != 0) yv += RES[tt * c + ch];
    Y[tt * c + ch] = yv;
    // новое состояние: последние k1 позиций — только если это «хвостовой» поток
    if (tt == t - 1) {
        for (int j = 0; j < k1; ++j) {
            const int p = tt + 1 + j;
            NS[ch * k1 + j] = (p < k1) ? S[ch * k1 + p] : X[(p - k1) * xstride + xoff + ch];
        }
    }
}

// ── гейты, часть 1: rms-нормировка cur/msg и z = W_down·[rms_cur; rms_msg]
__kernel void control_norm_z(__global const float* CUR, __global const float* MSG,
                             __global const float* DOWN,
                             __global float* CN, __global float* MN, __global float* Z,
                             const int t, const int e, const int rank)
{
    const int j = (int)get_global_id(0);
    const int r = (int)get_global_id(1);
    if (j >= t || r >= rank) return;
    const float ee = (float)e;
    float sc = 0.0f, sm = 0.0f;
    for (int i = 0; i < e; ++i) {
        const float a = CUR[j * e + i], b = MSG[j * e + i];
        sc += a * a;
        sm += b * b;
    }
    const float ic = 1.0f / sqrt(sc / ee + 1e-6f);
    const float im = 1.0f / sqrt(sm / ee + 1e-6f);
    // нормированные значения пишем один раз (r == 0)
    if (r == 0) {
        for (int i = 0; i < e; ++i) {
            CN[j * e + i] = CUR[j * e + i] * ic;
            MN[j * e + i] = MSG[j * e + i] * im;
        }
    }
    float z = 0.0f;
    const __global float* wr = DOWN + (size_t)r * 2 * e;
    for (int i = 0; i < e; ++i) {
        z += wr[i] * CUR[j * e + i] * ic + wr[e + i] * MSG[j * e + i] * im;
    }
    Z[j * rank + r] = z;
}

// ── гейты, часть 2: out = cur − tanh(W_forget·z)⊙cur + tanh(W_gain·z)⊙msg
// (forget БЕЗ отрицания до tanh — знак из inkling2.cpp)
__kernel void control_apply(__global const float* CUR, __global const float* MSG,
                            __global const float* GAIN, __global const float* FORGET,
                            __global const float* Z, __global float* Y,
                            const int t, const int e, const int rank)
{
    const int j = (int)get_global_id(0) / e;
    const int i = (int)get_global_id(0) % e;
    if (j >= t) return;
    float gz = 0.0f, fz = 0.0f;
    for (int r = 0; r < rank; ++r) {
        const float z = Z[j * rank + r];
        gz += GAIN[i * rank + r] * z;
        fz += FORGET[i * rank + r] * z;
    }
    const float cur = CUR[j * e + i];
    const float msg = MSG[j * e + i];
    Y[j * e + i] = cur - tanh(fz) * cur + tanh(gz) * msg;
}

// ── mix, часть 1: нормировка состояний по E (rms_nw)
__kernel void mix_norm(__global const float* S, __global float* SN,
                       const int ns, const int t, const int e)
{
    const int j = (int)get_global_id(0) % t;
    const int si = (int)get_global_id(0) / t;
    if (si >= ns) return;
    const size_t base = ((size_t)si * t + j) * e;
    float ss = 0.0f;
    for (int i = 0; i < e; ++i) ss += S[base + i] * S[base + i];
    const float inv = 1.0f / sqrt(ss / (float)e + 1e-6f);
    for (int i = 0; i < e; ++i) SN[base + i] = S[base + i] * inv;
}

// ── mix, часть 2: softmax по слотам от <s, q>/√E
__kernel void mix_softmax(__global const float* SN, __global const float* Q,
                          __global float* A,
                          const int ns, const int t, const int e, const int nq)
{
    const int j = (int)get_global_id(0) % t;
    const int qq = (int)get_global_id(0) / t;
    if (qq >= nq) return;
    const float scale = 1.0f / sqrt((float)e);
    float m = -INFINITY;
    float lg[64];
    for (int si = 0; si < ns; ++si) {
        const size_t base = ((size_t)si * t + j) * e;
        float dot = 0.0f;
        for (int i = 0; i < e; ++i) dot += SN[base + i] * Q[(size_t)qq * e + i];
        lg[si] = dot * scale;
        m = fmax(m, lg[si]);
    }
    float sum = 0.0f;
    for (int si = 0; si < ns; ++si) {
        lg[si] = exp(lg[si] - m);
        sum += lg[si];
    }
    for (int si = 0; si < ns; ++si) A[(qq * t + j) * ns + si] = lg[si] / sum;
}

// ── mix, часть 3: out[qq,j,i] = Σ_si a·sn
__kernel void mix_combine(__global const float* SN, __global const float* A,
                          __global float* Y, const int ns, const int t,
                          const int e, const int nq)
{
    const int i = (int)get_global_id(0) % e;
    const int j = ((int)get_global_id(0) / e) % t;
    const int qq = (int)get_global_id(0) / (e * t);
    if (qq >= nq) return;
    float acc = 0.0f;
    for (int si = 0; si < ns; ++si) {
        acc += A[(qq * t + j) * ns + si] * SN[((size_t)si * t + j) * e + i];
    }
    Y[((size_t)qq * t + j) * e + i] = acc;
}

// ── таблица относительных позиций: bin(x)·r − sink
// table[(x·h + hh)·t + j] = (x < x_ext ? Σ_rr bias[x·nr+rr]·r[j·h·nr + hh·nr + rr] : 0)
//                           − sink[j·h + hh]
// Последний бин (x == x_ext) — только −sink: «дальше охвата» зажимается сюда.
__kernel void rel_table_k(__global const float* R, __global const float* BIAS,
                          __global const float* SINK, __global float* TBL,
                          const int t, const int h, const int nr, const int x_ext)
{
    const int total = (x_ext + 1) * h * t;
    const int idx = (int)get_global_id(0);
    if (idx >= total) return;
    const int j  = idx % t;
    const int hh = (idx / t) % h;
    const int x  = idx / (t * h);
    float acc = 0.0f;
    if (x < x_ext) {
        const int hnr = h * nr;
        for (int rr = 0; rr < nr; ++rr) {
            acc += BIAS[x * nr + rr] * R[j * hnr + hh * nr + rr];
        }
    }
    TBL[idx] = acc - SINK[j * h + hh];
}

// ── взвешенная сумма слотов: out[j,i] = Σ_s w[j·k+s]·src[(j·k+s)·e+i]
// Поток на (j, i); k ≤ 32 у Inkling (top-k = 8), но цикл общий.
__kernel void moe_acc_k(__global const float* SRC, __global const float* W,
                        __global float* OUT, const int e, const int k, const int t)
{
    const int gid = (int)get_global_id(0);
    const int j = gid / e;
    const int i = gid % e;
    if (j >= t) return;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        acc += W[j * k + s] * SRC[((size_t)j * k + s) * (size_t)e + i];
    }
    OUT[(size_t)j * (size_t)e + i] = acc;
}

// Fused-финал MoE (t=1): взвешенная сумма слотов + post-conv с остатком.
// Один поток на канал; избавляет от отдельного запуска moe_acc и буфера f.
__kernel void moe_acc_conv_add_k(__global const float* SRC, __global const float* W,
                                 __global const float* WC, __global const float* S,
                                 __global const float* RES, __global float* Y,
                                 __global float* NS,
                                 const int e, const int k, const int kc,
                                 const int has_res)
{
    const int m = (int)get_global_id(0);
    if (m >= e) return;
    float acc = 0.0f;
    for (int s = 0; s < k; ++s) {
        acc += W[s] * SRC[(size_t)s * (size_t)e + (size_t)m];
    }
    const int k1 = kc - 1;
    float conv = acc;
    for (int j = 0; j < kc; ++j) {
        const float a = (j < k1) ? S[(size_t)m * k1 + j] : acc;
        conv += WC[(size_t)m * kc + j] * a;
    }
    float yv = conv / sqrt((float)(kc + 1));
    if (has_res != 0) yv += RES[m];
    Y[m] = yv;
    for (int j = 0; j < k1; ++j) {
        NS[(size_t)m * k1 + j] =
            (j + 1 < k1) ? S[(size_t)m * k1 + j + 1] : acc;
    }
}

// ── стек block-start'ов одним запуском: dst [ns, elems]; rows 0..ns-1 —
// источники в порядке dst (новейший блок первым, текущее последним).
__kernel void stack_copy5(__global float* DST,
                          __global const float* P0, __global const float* P1,
                          __global const float* P2, __global const float* P3,
                          __global const float* P4,
                          const int nsrc, const int elems)
{
    const int i = (int)get_global_id(0);
    if (i >= nsrc * elems) return;
    const int r = i / elems;
    const int k = i - r * elems;
    __global const float* s = (r == 0) ? P0 : (r == 1) ? P1 : (r == 2) ? P2
                            : (r == 3) ? P3 : P4;
    DST[i] = s[k];
}

// ── depth-mix по стеку напрямую из до 5 буферов состояний: один запуск
// вместо stack_copy + mix_norm + mix_softmax + mix_combine (4 запуска).
// Одна work-group (256) на (выходной запрос, токен j): rms-норма каждого
// состояния, dot с query, softmax по состояниям, взвешенная сумма.
#define MIX_MAX_NS 5
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void mix_fused(__global const float* P0, __global const float* P1,
               __global const float* P2, __global const float* P3,
               __global const float* P4, const int nsrc,
               __global const float* Q, __global float* Y,
               const int qoff, const int t, const int e)
{
    __local float red[256];
    __local float invs[MIX_MAX_NS];
    __local float dots[MIX_MAX_NS];
    __local float wts[MIX_MAX_NS];
    const __global float* S[MIX_MAX_NS] = {P0, P1, P2, P3, P4};
    const int g = (int)get_group_id(0);
    const int j = g % t;
    const int qq = g / t;
    const int lid = (int)get_local_id(0);
    const size_t sbase = (size_t)j * (size_t)e;
    float ss[MIX_MAX_NS];
    for (int si = 0; si < nsrc; ++si) ss[si] = 0.0f;
    for (int i = lid; i < e; i += 256) {
        for (int si = 0; si < nsrc; ++si) {
            const float v = S[si][sbase + (size_t)i];
            ss[si] += v * v;
        }
    }
    for (int si = 0; si < nsrc; ++si) {
        red[lid] = ss[si];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = 128; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) invs[si] = 1.0f / sqrt(red[0] / (float)e + 1e-6f);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const __global float* qp = Q + (size_t)(qoff + qq) * (size_t)e;
    for (int si = 0; si < nsrc; ++si) ss[si] = 0.0f;
    for (int i = lid; i < e; i += 256) {
        const float qv = qp[i];
        for (int si = 0; si < nsrc; ++si)
            ss[si] += S[si][sbase + (size_t)i] * invs[si] * qv;
    }
    for (int si = 0; si < nsrc; ++si) {
        red[lid] = ss[si];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = 128; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) dots[si] = red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        const float scale = 1.0f / sqrt((float)e);
        float m = -3.4028234e38f;
        for (int si = 0; si < nsrc; ++si) {
            dots[si] *= scale;
            if (dots[si] > m) m = dots[si];
        }
        float sum = 0.0f;
        for (int si = 0; si < nsrc; ++si) {
            wts[si] = exp(dots[si] - m);
            sum += wts[si];
        }
        const float isum = 1.0f / sum;
        for (int si = 0; si < nsrc; ++si) wts[si] *= isum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const size_t obase = ((size_t)qq * (size_t)t + (size_t)j) * (size_t)e;
    for (int i = lid; i < e; i += 256) {
        float acc = 0.0f;
        for (int si = 0; si < nsrc; ++si)
            acc += wts[si] * (S[si][sbase + (size_t)i] * invs[si]);
        Y[obase + (size_t)i] = acc;
    }
}

// ── depth-mix + rmsnorm одним ядром (этапы 1/5): после взвешенной суммы
// сразу нормирует строку по W и eps. Убирает отдельный запуск rmsnorm.
#define MIX_MAX_E 2304
__kernel __attribute__((reqd_work_group_size(256, 1, 1)))
void mix_norm_fused(__global const float* P0, __global const float* P1,
                    __global const float* P2, __global const float* P3,
                    __global const float* P4, const int nsrc,
                    __global const float* Q, __global const float* W,
                    __global float* Y,
                    const int qoff, const int t, const int e, const float eps)
{
    __local float red[256];
    __local float invs[MIX_MAX_NS];
    __local float dots[MIX_MAX_NS];
    __local float wts[MIX_MAX_NS];
    __local float tmp[MIX_MAX_E];
    const __global float* S[MIX_MAX_NS] = {P0, P1, P2, P3, P4};
    const int g = (int)get_group_id(0);
    const int j = g % t;
    const int qq = g / t;
    const int lid = (int)get_local_id(0);
    const size_t sbase = (size_t)j * (size_t)e;
    float ss[MIX_MAX_NS];
    for (int si = 0; si < nsrc; ++si) ss[si] = 0.0f;
    for (int i = lid; i < e; i += 256) {
        for (int si = 0; si < nsrc; ++si) {
            const float v = S[si][sbase + (size_t)i];
            ss[si] += v * v;
        }
    }
    for (int si = 0; si < nsrc; ++si) {
        red[lid] = ss[si];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = 128; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) invs[si] = 1.0f / sqrt(red[0] / (float)e + 1e-6f);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const __global float* qp = Q + (size_t)(qoff + qq) * (size_t)e;
    for (int si = 0; si < nsrc; ++si) ss[si] = 0.0f;
    for (int i = lid; i < e; i += 256) {
        const float qv = qp[i];
        for (int si = 0; si < nsrc; ++si)
            ss[si] += S[si][sbase + (size_t)i] * invs[si] * qv;
    }
    for (int si = 0; si < nsrc; ++si) {
        red[lid] = ss[si];
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = 128; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) dots[si] = red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
        const float scale = 1.0f / sqrt((float)e);
        float m = -3.4028234e38f;
        for (int si = 0; si < nsrc; ++si) {
            dots[si] *= scale;
            if (dots[si] > m) m = dots[si];
        }
        float sum = 0.0f;
        for (int si = 0; si < nsrc; ++si) {
            wts[si] = exp(dots[si] - m);
            sum += wts[si];
        }
        const float isum = 1.0f / sum;
        for (int si = 0; si < nsrc; ++si) wts[si] *= isum;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const size_t obase = ((size_t)qq * (size_t)t + (size_t)j) * (size_t)e;
    float ssout = 0.0f;
    for (int i = lid; i < e; i += 256) {
        float acc = 0.0f;
        for (int si = 0; si < nsrc; ++si)
            acc += wts[si] * (S[si][sbase + (size_t)i] * invs[si]);
        tmp[i] = acc;
        ssout += acc * acc;
    }
    red[lid] = ssout;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = 128; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) red[0] = 1.0f / sqrt(red[0] / (float)e + eps);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = red[0];
    for (int i = lid; i < e; i += 256) {
        Y[obase + (size_t)i] = tmp[i] * inv * W[i];
    }
}

// ── fused (X1+X2) → conv + остаток для EP-слияния: локальный+соседский
// векторы MoE складываются прямо в ядре post-conv (минус запуск add и
// промежуточный буфер f_moe). t/c/k как в conv (без dynamic-кранов).
__kernel void conv_add2(__global const float* X1, __global const float* X2,
                        __global const float* W, __global const float* S,
                        __global float* Y, __global float* NS,
                        __global const float* RES,
                        const int t, const int c, const int k,
                        const float inv, const int has_res)
{
    const int ch = (int)get_global_id(0) % c;
    const int tt = (int)get_global_id(0) / c;
    if (tt >= t) return;
    const int k1 = k - 1;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int p = tt + j;
        float a;
        if (p < k1) a = S[ch * k1 + p];
        else {
            const int row = p - k1;
            a = X1[row * c + ch] + X2[row * c + ch];
        }
        acc += W[ch * k + j] * a;
    }
    const float xsum = X1[tt * c + ch] + X2[tt * c + ch];
    float yv = (xsum + acc) * inv;
    if (has_res != 0) yv += RES[tt * c + ch];
    Y[tt * c + ch] = yv;
    if (tt == t - 1) {
        for (int j = 0; j < k1; ++j) {
            const int p = tt + 1 + j;
            float v;
            if (p < k1) v = S[ch * k1 + p];
            else {
                const int row = p - k1;
                v = X1[row * c + ch] + X2[row * c + ch];
            }
            NS[ch * k1 + j] = v;
        }
    }
}
"#;

fn ceil(a: usize, b: usize) -> usize {
    a.div_ceil(b)
}

// ── device→device версии (буферы VRAM, без подъёма на хост) ─────────────

/// Свёртка по буферам: `y` и `ns` (новое состояние) уже аллоцированы.
/// `xstride`/`xoff` — окно входа `X`; `res` — опциональный остаток (fuse conv+add).
#[allow(clippy::too_many_arguments)]
pub fn conv_dev(
    o: &Ocl,
    x: &super::tensor::OclTensor,
    w: &super::tensor::OclTensor,
    d: &super::tensor::OclTensor,
    s: &super::tensor::OclTensor,
    y: &super::tensor::OclTensor,
    ns: &super::tensor::OclTensor,
    t: usize,
    c: usize,
    k: usize,
    hkv: usize,
    has_dyn: bool,
    xstride: usize,
    xoff: usize,
    res: Option<&super::tensor::OclTensor>,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "conv")?;
    let (ti, ci, ki, hkvi) = (t as i32, c as i32, k as i32, hkv as i32);
    let dynf = i32::from(has_dyn);
    let (xsi, xoi) = (xstride as i32, xoff as i32);
    let has_res = i32::from(res.is_some());
    let rb = res.unwrap_or(y);
    let denom = (k + if has_dyn { k } else { 0 } + 1) as f32;
    let inv = 1.0 / denom.sqrt();
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 16] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &d.buf as *const _ as *const _),
        (sz, &s.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (sz, &ns.buf as *const _ as *const _),
        (sz, &rb.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hkvi as *const _ as *const _),
        (std::mem::size_of::<f32>(), &inv as *const _ as *const _),
        (std::mem::size_of::<i32>(), &dynf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xoi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has_res as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil(t * c, 256) * 256, 256)
}


/// Fused `(x1 + x2) → conv + остаток` (EP-слияние локального и соседского
/// вкладов MoE): `y`/`ns` уже аллоцированы, dynamic-краны не нужны.
#[allow(clippy::too_many_arguments)]
pub fn conv_add2_dev(
    o: &Ocl,
    x1: &super::tensor::OclTensor,
    x2: &super::tensor::OclTensor,
    w: &super::tensor::OclTensor,
    s: &super::tensor::OclTensor,
    y: &super::tensor::OclTensor,
    ns: &super::tensor::OclTensor,
    t: usize,
    c: usize,
    k: usize,
    res: Option<&super::tensor::OclTensor>,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "conv_add2")?;
    let (ti, ci, ki) = (t as i32, c as i32, k as i32);
    let has_res = i32::from(res.is_some());
    let rb = res.unwrap_or(y);
    let inv = 1.0 / ((k + 1) as f32).sqrt();
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 12] = [
        (sz, &x1.buf as *const _ as *const _),
        (sz, &x2.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &s.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (sz, &ns.buf as *const _ as *const _),
        (sz, &rb.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<f32>(), &inv as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has_res as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil(t * c, 256) * 256, 256)
}
/// Гейты по буферам: `z`, `cn`, `mn` — рабочие буферы, `y` — выход.
#[allow(clippy::too_many_arguments)]
pub fn control_dev(
    o: &Ocl,
    cur: &super::tensor::OclTensor,
    msg: &super::tensor::OclTensor,
    down: &super::tensor::OclTensor,
    gain: &super::tensor::OclTensor,
    forget: &super::tensor::OclTensor,
    cn: &super::tensor::OclTensor,
    mn: &super::tensor::OclTensor,
    z: &super::tensor::OclTensor,
    y: &super::tensor::OclTensor,
    t: usize,
    e: usize,
    rank: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let k1 = o.kernel(prog, "control_norm_z")?;
    let k2 = o.kernel(prog, "control_apply")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (ti, ei, ri) = (t as i32, e as i32, rank as i32);
    let a1: [(usize, *const c_void); 9] = [
        (sz, &cur.buf as *const _ as *const _),
        (sz, &msg.buf as *const _ as *const _),
        (sz, &down.buf as *const _ as *const _),
        (sz, &cn.buf as *const _ as *const _),
        (sz, &mn.buf as *const _ as *const _),
        (sz, &z.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ri as *const _ as *const _),
    ];
    o.set_args(k1, &a1)?;
    o.run2d(k1, t, rank, &[1, 1])?;
    let a2: [(usize, *const c_void); 9] = [
        (sz, &cur.buf as *const _ as *const _),
        (sz, &msg.buf as *const _ as *const _),
        (sz, &gain.buf as *const _ as *const _),
        (sz, &forget.buf as *const _ as *const _),
        (sz, &z.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ri as *const _ as *const _),
    ];
    o.set_args(k2, &a2)?;
    o.run(k2, ceil(t * e, 256) * 256, 256)
}

/// Depth-mix по буферам: `sn`/`a` — рабочие буферы, `y` — выход `[nq, t, e]`.
#[allow(clippy::too_many_arguments)]
pub fn mix_dev(
    o: &Ocl,
    states: &super::tensor::OclTensor,
    query: &super::tensor::OclTensor,
    sn: &super::tensor::OclTensor,
    a: &super::tensor::OclTensor,
    y: &super::tensor::OclTensor,
    ns: usize,
    t: usize,
    e: usize,
    nq: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kn = o.kernel(prog, "mix_norm")?;
    let ks = o.kernel(prog, "mix_softmax")?;
    let kc = o.kernel(prog, "mix_combine")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (nsi, ti, ei, nqi) = (ns as i32, t as i32, e as i32, nq as i32);
    let a1: [(usize, *const c_void); 5] = [
        (sz, &states.buf as *const _ as *const _),
        (sz, &sn.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
    ];
    o.set_args(kn, &a1)?;
    o.run(kn, ceil(ns * t, 256) * 256, 256)?;
    let a2: [(usize, *const c_void); 7] = [
        (sz, &sn.buf as *const _ as *const _),
        (sz, &query.buf as *const _ as *const _),
        (sz, &a.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nqi as *const _ as *const _),
    ];
    o.set_args(ks, &a2)?;
    o.run(ks, ceil(nq * t, 256) * 256, 256)?;
    let a3: [(usize, *const c_void); 7] = [
        (sz, &sn.buf as *const _ as *const _),
        (sz, &a.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nqi as *const _ as *const _),
    ];
    o.set_args(kc, &a3)?;
    o.run(kc, ceil(nq * t * e, 256) * 256, 256)
}

/// Таблица относительных позиций по буферам: `r` [t, h·nr], `bias`
/// [x_ext, nr], `sink` [t, h] → `tbl` [(x_ext+1)·h·t] (заполняется целиком).
pub fn rel_table_dev(
    o: &Ocl,
    r: &super::tensor::OclTensor,
    bias: &super::tensor::OclTensor,
    sink: &super::tensor::OclTensor,
    tbl: &super::tensor::OclTensor,
    t: usize,
    h: usize,
    nr: usize,
    x_ext: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "rel_table_k")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (ti, hi, nri, xi) = (t as i32, h as i32, nr as i32, x_ext as i32);
    let args: [(usize, *const c_void); 8] = [
        (sz, &r.buf as *const _ as *const _),
        (sz, &bias.buf as *const _ as *const _),
        (sz, &sink.buf as *const _ as *const _),
        (sz, &tbl.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nri as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xi as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil((x_ext + 1) * h * t, 256) * 256, 256)
}

/// Взвешенная сумма слотов по буферам: `out` [t, e] заполняется целиком.
pub fn moe_acc_dev(
    o: &Ocl,
    src: &super::tensor::OclTensor,
    w: &super::tensor::OclTensor,
    out: &super::tensor::OclTensor,
    t: usize,
    k: usize,
    e: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "moe_acc_k")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (ei, ki, ti) = (e as i32, k as i32, t as i32);
    let args: [(usize, *const c_void); 6] = [
        (sz, &src.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &out.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil(t * e, 256) * 256, 256)
}

/// Fused-финал MoE (t=1): взвешенная сумма слотов + post-conv (+остаток).
#[allow(clippy::too_many_arguments)]
pub fn moe_acc_conv_add_dev(
    o: &Ocl,
    src: &super::tensor::OclTensor,
    w: &super::tensor::OclTensor,
    wc: &super::tensor::OclTensor,
    s: &super::tensor::OclTensor,
    res: Option<&super::tensor::OclTensor>,
    y: &super::tensor::OclTensor,
    ns: &super::tensor::OclTensor,
    e: usize,
    k: usize,
    kc: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "moe_acc_conv_add_k")?;
    let (ei, ki, kci) = (e as i32, k as i32, kc as i32);
    let has_res = i32::from(res.is_some());
    let res_buf = res.unwrap_or(y);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 11] = [
        (sz, &src.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (sz, &wc.buf as *const _ as *const _),
        (sz, &s.buf as *const _ as *const _),
        (sz, &res_buf.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (sz, &ns.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has_res as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil(e, 256) * 256, 256)
}

/// Собрать стек состояний одним запуском: `srcs` — источники в порядке строк
/// dst (новейший блок первым, текущее последним), длина 1..=5; строка = `elems`.
pub fn stack_copy_dev(
    o: &Ocl,
    dst: &super::tensor::OclTensor,
    srcs: &[&super::tensor::OclTensor],
    elems: usize,
) -> Result<(), String> {
    if srcs.is_empty() || srcs.len() > 5 {
        return Err(format!(
            "stack_copy_dev: {} источников (ожидается 1..=5)",
            srcs.len()
        ));
    }
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "stack_copy5")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let dummy = srcs[0].buf;
    let p: [super::ClMem; 5] = [
        srcs.first().map(|t| t.buf).unwrap_or(dummy),
        srcs.get(1).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(2).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(3).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(4).map(|t| t.buf).unwrap_or(dummy),
    ];
    let (nsrc, elemsi) = (srcs.len() as i32, elems as i32);
    let args: [(usize, *const c_void); 8] = [
        (sz, &dst.buf as *const _ as *const _),
        (sz, &p[0] as *const _ as *const _),
        (sz, &p[1] as *const _ as *const _),
        (sz, &p[2] as *const _ as *const _),
        (sz, &p[3] as *const _ as *const _),
        (sz, &p[4] as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsrc as *const _ as *const _),
        (std::mem::size_of::<i32>(), &elemsi as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil(srcs.len() * elems, 256) * 256, 256)
}

/// Depth-mix по стеку из ≤5 буферов одним ядром. `srcs` — состояния в
/// порядке строк (новейший блок первым, текущее последним); `query` — [nq, e];
/// `y` — [nq_out, t, e]; запросы `qoff .. qoff+nq_out` (для `pick` — один).
#[allow(clippy::too_many_arguments)]
pub fn mix_fused_dev(
    o: &Ocl,
    srcs: &[&super::tensor::OclTensor],
    query: &super::tensor::OclTensor,
    y: &super::tensor::OclTensor,
    qoff: usize,
    nq_out: usize,
    t: usize,
    e: usize,
) -> Result<(), String> {
    if srcs.is_empty() || srcs.len() > 5 {
        return Err(format!(
            "mix_fused_dev: {} источников (ожидается 1..=5)",
            srcs.len()
        ));
    }
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "mix_fused")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let dummy = srcs[0].buf;
    let p: [super::ClMem; 5] = [
        srcs.first().map(|t| t.buf).unwrap_or(dummy),
        srcs.get(1).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(2).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(3).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(4).map(|t| t.buf).unwrap_or(dummy),
    ];
    let (nsrc, qoffi, ti, ei) = (srcs.len() as i32, qoff as i32, t as i32, e as i32);
    let args: [(usize, *const c_void); 11] = [
        (sz, &p[0] as *const _ as *const _),
        (sz, &p[1] as *const _ as *const _),
        (sz, &p[2] as *const _ as *const _),
        (sz, &p[3] as *const _ as *const _),
        (sz, &p[4] as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsrc as *const _ as *const _),
        (sz, &query.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &qoffi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, (nq_out * t) * 256, 256)
}

/// Fused depth-mix + rmsnorm: `y[j,:] = norm(weighted_sum(states))`;
/// `norm` — вес rmsnorm длины `e`; `e` ≤ 2304 (см. `MIX_MAX_E`).
#[allow(clippy::too_many_arguments)]
pub fn mix_norm_fused_dev(
    o: &Ocl,
    srcs: &[&super::tensor::OclTensor],
    query: &super::tensor::OclTensor,
    norm: &super::tensor::OclTensor,
    y: &super::tensor::OclTensor,
    qoff: usize,
    nq_out: usize,
    t: usize,
    e: usize,
    eps: f32,
) -> Result<(), String> {
    if srcs.is_empty() || srcs.len() > 5 {
        return Err(format!(
            "mix_norm_fused_dev: {} источников (ожидается 1..=5)",
            srcs.len()
        ));
    }
    if e > 2304 {
        return Err(format!("mix_norm_fused_dev: e={e} > 2304"));
    }
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "mix_norm_fused")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let dummy = srcs[0].buf;
    let p: [super::ClMem; 5] = [
        srcs.first().map(|t| t.buf).unwrap_or(dummy),
        srcs.get(1).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(2).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(3).map(|t| t.buf).unwrap_or(dummy),
        srcs.get(4).map(|t| t.buf).unwrap_or(dummy),
    ];
    let (nsrc, qoffi, ti, ei) = (srcs.len() as i32, qoff as i32, t as i32, e as i32);
    let args: [(usize, *const c_void); 13] = [
        (sz, &p[0] as *const _ as *const _),
        (sz, &p[1] as *const _ as *const _),
        (sz, &p[2] as *const _ as *const _),
        (sz, &p[3] as *const _ as *const _),
        (sz, &p[4] as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsrc as *const _ as *const _),
        (sz, &query.buf as *const _ as *const _),
        (sz, &norm.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &qoffi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<f32>(), &eps as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, (nq_out * t) * 256, 256)
}

/// `(y, new_state)` — причинная свёртка с состоянием и (опционально) кранами.
#[allow(clippy::too_many_arguments)]
pub fn conv(
    o: &Ocl,
    x: &[f32],
    w: &[f32],
    dyn_taps: Option<&[f32]>,
    state: &[f32],
    t: usize,
    c: usize,
    k: usize,
    hkv: usize,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    let k1 = k - 1;
    assert_eq!(x.len(), t * c);
    assert_eq!(w.len(), c * k);
    assert_eq!(state.len(), c * k1);
    let has_dyn = dyn_taps.is_some();
    if let Some(d) = dyn_taps {
        assert_eq!(d.len(), t * k * hkv, "краны: [t, k·hkv]");
    }
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "conv")?;
    let xb = o.buffer(x, false)?;
    let wb = o.buffer(w, false)?;
    let dummy = vec![0f32; (t * k * hkv).max(1)];
    let db = o.buffer(dyn_taps.unwrap_or(&dummy), false)?;
    let sb = o.buffer(state, false)?;
    let yb = o.buffer_out::<f32>(t * c)?;
    let nsb = o.buffer_out::<f32>((c * k1).max(1))?;
    let (ti, ci, ki, hkvi) = (t as i32, c as i32, k as i32, hkv as i32);
    let dynf = i32::from(has_dyn);
    let zero_i: i32 = 0;
    let denom = (k + if has_dyn { k } else { 0 } + 1) as f32;
    let inv = 1.0 / denom.sqrt();
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 16] = [
        (sz, &xb as *const _ as *const _),
        (sz, &wb as *const _ as *const _),
        (sz, &db as *const _ as *const _),
        (sz, &sb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (sz, &nsb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hkvi as *const _ as *const _),
        (std::mem::size_of::<f32>(), &inv as *const _ as *const _),
        (std::mem::size_of::<i32>(), &dynf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &zero_i as *const _ as *const _),
        (std::mem::size_of::<i32>(), &zero_i as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, ceil(t * c, 256) * 256, 256)?;
    let mut y = vec![0f32; t * c];
    o.read(yb, &mut y)?;
    let mut ns = vec![0f32; c * k1];
    if k1 > 0 {
        o.read(nsb, &mut ns)?;
    }
    o.finish()?;
    Ok((y, ns))
}

/// `out = cur − tanh(W_forget·z)⊙cur + tanh(W_gain·z)⊙msg`, где
/// `z = W_down·[rms(cur); rms(msg)]` (eps 1e-6, forget без отрицания).
pub fn control(
    o: &Ocl,
    cur: &[f32],
    msg: &[f32],
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    t: usize,
    e: usize,
    rank: usize,
) -> Result<Vec<f32>, String> {
    assert_eq!(cur.len(), t * e);
    assert_eq!(msg.len(), t * e);
    assert_eq!(down.len(), rank * 2 * e);
    assert_eq!(gain.len(), e * rank);
    assert_eq!(forget.len(), e * rank);
    let prog = o.program(SRC)?;
    let k1 = o.kernel(prog, "control_norm_z")?;
    let k2 = o.kernel(prog, "control_apply")?;
    let cb = o.buffer(cur, false)?;
    let mb = o.buffer(msg, false)?;
    let db = o.buffer(down, false)?;
    let gb = o.buffer(gain, false)?;
    let fb = o.buffer(forget, false)?;
    let cnb = o.buffer_out::<f32>(t * e)?;
    let mnb = o.buffer_out::<f32>(t * e)?;
    let zb = o.buffer_out::<f32>(t * rank)?;
    let yb = o.buffer_out::<f32>(t * e)?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (ti, ei, ri) = (t as i32, e as i32, rank as i32);
    let args1: [(usize, *const c_void); 9] = [
        (sz, &cb as *const _ as *const _),
        (sz, &mb as *const _ as *const _),
        (sz, &db as *const _ as *const _),
        (sz, &cnb as *const _ as *const _),
        (sz, &mnb as *const _ as *const _),
        (sz, &zb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ri as *const _ as *const _),
    ];
    o.set_args(k1, &args1)?;
    o.run2d(k1, t, rank, &[1, 1])?;
    let args2: [(usize, *const c_void); 7] = [
        (sz, &cb as *const _ as *const _),
        (sz, &mb as *const _ as *const _),
        (sz, &gb as *const _ as *const _),
        (sz, &fb as *const _ as *const _),
        (sz, &zb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
    ];
    let mut all2 = args2.to_vec();
    all2.push((std::mem::size_of::<i32>(), &ei as *const _ as *const _));
    all2.push((std::mem::size_of::<i32>(), &ri as *const _ as *const _));
    o.set_args(k2, &all2)?;
    o.run(k2, ceil(t * e, 256) * 256, 256)?;
    let mut y = vec![0f32; t * e];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

/// Depth-mix: `out[qq,j,:] = Σ_si softmax_si(<rms(s),q>/√E) · rms(s)[si,j,:]`.
pub fn mix(
    o: &Ocl,
    states: &[f32],
    query: &[f32],
    ns: usize,
    t: usize,
    e: usize,
    nq: usize,
) -> Result<Vec<f32>, String> {
    assert_eq!(states.len(), ns * t * e, "states: [ns, T, E]");
    assert_eq!(query.len(), nq * e, "query: [nq, E]");
    assert!(ns <= 64, "ядро softmax держит до 64 слотов");
    let prog = o.program(SRC)?;
    let kn = o.kernel(prog, "mix_norm")?;
    let ks = o.kernel(prog, "mix_softmax")?;
    let kc = o.kernel(prog, "mix_combine")?;
    let sb = o.buffer(states, false)?;
    let qb = o.buffer(query, false)?;
    let snb = o.buffer_out::<f32>(ns * t * e)?;
    let ab = o.buffer_out::<f32>(nq * t * ns)?;
    let yb = o.buffer_out::<f32>(nq * t * e)?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (nsi, ti, ei, nqi) = (ns as i32, t as i32, e as i32, nq as i32);

    let a1: [(usize, *const c_void); 5] = [
        (sz, &sb as *const _ as *const _),
        (sz, &snb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
    ];
    o.set_args(kn, &a1)?;
    o.run(kn, ceil(ns * t, 256) * 256, 256)?;

    let a2: [(usize, *const c_void); 6] = [
        (sz, &snb as *const _ as *const _),
        (sz, &qb as *const _ as *const _),
        (sz, &ab as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
    ];
    let mut all2 = a2.to_vec();
    all2.push((std::mem::size_of::<i32>(), &nqi as *const _ as *const _));
    o.set_args(ks, &all2)?;
    o.run(ks, ceil(nq * t, 256) * 256, 256)?;

    let a3: [(usize, *const c_void); 6] = [
        (sz, &snb as *const _ as *const _),
        (sz, &ab as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nsi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ei as *const _ as *const _),
    ];
    let mut all3 = a3.to_vec();
    all3.push((std::mem::size_of::<i32>(), &nqi as *const _ as *const _));
    o.set_args(kc, &all3)?;
    o.run(kc, ceil(nq * t * e, 256) * 256, 256)?;

    let mut y = vec![0f32; nq * t * e];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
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

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0, f32::max)
    }

    #[test]
    fn opencl_inkling_ops_match_cpu_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        // ── свёртка (SWA-слой: без кранов, и full-слой: с кранами)
        let (t, c, k, hkv) = (3usize, 8usize, 4usize, 2usize);
        let k1 = k - 1;
        let x = lcg(t * c, 0x1111);
        let w = lcg(c * k, 0x2222);
        let st = lcg(c * k1, 0x3333);
        for with_dyn in [false, true] {
            let d = lcg(t * k * hkv, 0x4444);
            let (y, ns) = conv(
                &o,
                &x,
                &w,
                if with_dyn { Some(&d) } else { None },
                &st,
                t,
                c,
                k,
                hkv,
            )
            .expect("conv");
            // эталон дословно по CPU
            let at = |ch: usize, p: usize| -> f32 {
                if p < k1 {
                    st[ch * k1 + p]
                } else {
                    x[(p - k1) * c + ch]
                }
            };
            let mut want = vec![0f32; t * c];
            for tt in 0..t {
                for ch in 0..c {
                    let mut acc = 0.0f32;
                    for j in 0..k {
                        acc += w[ch * k + j] * at(ch, tt + j);
                    }
                    if with_dyn {
                        let head = ch / (c / hkv);
                        for lag in 0..k {
                            acc += d[tt * (k * hkv) + head * k + lag] * at(ch, tt + k - 1 - lag);
                        }
                    }
                    want[tt * c + ch] = acc;
                }
            }
            let denom = (k + if with_dyn { k } else { 0 } + 1) as f32;
            let inv = 1.0 / denom.sqrt();
            for tt in 0..t {
                for ch in 0..c {
                    want[tt * c + ch] = (x[tt * c + ch] + want[tt * c + ch]) * inv;
                }
            }
            let mut want_ns = vec![0f32; c * k1];
            for ch in 0..c {
                for j in 0..k1 {
                    want_ns[ch * k1 + j] = at(ch, t + j);
                }
            }
            eprintln!(
                "conv(краны={with_dyn}): max|Δ|={:.3e}, состояние {:.3e}",
                max_abs(&y, &want),
                max_abs(&ns, &want_ns)
            );
            assert!(max_abs(&y, &want) < 1e-6);
            assert!(max_abs(&ns, &want_ns) < 1e-6);
        }

        // ── гейты
        let (t, e, rank) = (2usize, 12usize, 3usize);
        let cur = lcg(t * e, 0x5555);
        let msg = lcg(t * e, 0x6666);
        let down = lcg(rank * 2 * e, 0x7777);
        let gain = lcg(e * rank, 0x8888);
        let forget = lcg(e * rank, 0x9999);
        let got = control(&o, &cur, &msg, &down, &gain, &forget, t, e, rank).expect("control");
        let mut want = vec![0f32; t * e];
        for j in 0..t {
            let sc: f32 = (0..e).map(|i| cur[j * e + i].powi(2)).sum();
            let sm: f32 = (0..e).map(|i| msg[j * e + i].powi(2)).sum();
            let ic = 1.0 / (sc / e as f32 + 1e-6).sqrt();
            let im = 1.0 / (sm / e as f32 + 1e-6).sqrt();
            let mut z = vec![0f32; rank];
            for (r, zr) in z.iter_mut().enumerate() {
                for i in 0..e {
                    *zr += down[r * 2 * e + i] * cur[j * e + i] * ic
                        + down[r * 2 * e + e + i] * msg[j * e + i] * im;
                }
            }
            for i in 0..e {
                let gz: f32 = (0..rank).map(|r| gain[i * rank + r] * z[r]).sum();
                let fz: f32 = (0..rank).map(|r| forget[i * rank + r] * z[r]).sum();
                want[j * e + i] =
                    cur[j * e + i] - fz.tanh() * cur[j * e + i] + gz.tanh() * msg[j * e + i];
            }
        }
        eprintln!("control: max|Δ|={:.3e}", max_abs(&got, &want));
        assert!(max_abs(&got, &want) < 1e-6);

        // ── depth-mix
        let (ns, t, e, nq) = (3usize, 2usize, 6usize, 2usize);
        let states = lcg(ns * t * e, 0xaaaa);
        let query = lcg(nq * e, 0xbbbb);
        let got = mix(&o, &states, &query, ns, t, e, nq).expect("mix");
        let mut sn = vec![0f32; ns * t * e];
        for si in 0..ns {
            for j in 0..t {
                let base = si * e * t + j * e;
                let ss: f32 = (0..e).map(|i| states[base + i].powi(2)).sum();
                let inv = 1.0 / (ss / e as f32 + 1e-6).sqrt();
                for i in 0..e {
                    sn[(si * t + j) * e + i] = states[base + i] * inv;
                }
            }
        }
        let scale = 1.0 / (e as f32).sqrt();
        let mut want = vec![0f32; nq * t * e];
        for j in 0..t {
            for qq in 0..nq {
                let mut lg = vec![0f32; ns];
                for si in 0..ns {
                    let sb = (si * t + j) * e;
                    let mut dot = 0.0f32;
                    for i in 0..e {
                        dot += sn[sb + i] * query[qq * e + i];
                    }
                    lg[si] = dot * scale;
                }
                let m = lg.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let mut sum = 0.0f32;
                for v in lg.iter_mut() {
                    *v = (*v - m).exp();
                    sum += *v;
                }
                for i in 0..e {
                    let mut acc = 0.0f32;
                    for si in 0..ns {
                        acc += lg[si] / sum * sn[(si * t + j) * e + i];
                    }
                    want[(qq * t + j) * e + i] = acc;
                }
            }
        }
        eprintln!("mix: max|Δ|={:.3e}", max_abs(&got, &want));
        assert!(max_abs(&got, &want) < 1e-6);
    }

    #[test]
    fn opencl_mix_dev_matches_host_wrapper() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        // ns слотов стека, nq = 3 запроса (q/k/v) — как в боевом visit
        let (ns, t, e, nq) = (3usize, 4usize, 8usize, 3usize);
        let states = lcg(ns * t * e, 0x3A11);
        let query = lcg(nq * e, 0x3B22);
        let want_all = mix(&o, &states, &query, ns, t, e, nq).expect("host mix");
        let sb = o.upload_f32(&states).expect("states");
        let qb = o.upload_f32(&query).expect("query");
        let snb = o.alloc(ns * t * e, 4).expect("sn");
        let ab = o.alloc(nq * t * ns, 4).expect("a");
        let yb = o.alloc(nq * t * e, 4).expect("y");
        mix_dev(&o, &sb, &qb, &snb, &ab, &yb, ns, t, e, nq).expect("mix_dev");
        let got = o.download_f32(&yb).expect("read y");
        let max = max_abs(&got, &want_all);
        eprintln!("mix_dev vs host: max|Δ|={max:.3e}");
        assert!(max < 1e-6, "mix_dev: {max}");
    }

    #[test]
    fn opencl_stack_copy_matches_rows() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        // 4 блока + cur (предел ядра: 5 строк), каждая строка elems=24
        let (ns, elems) = (5usize, 24usize);
        let mut srcs_v = Vec::new();
        for k in 0..ns {
            srcs_v.push(lcg(elems, 0x1000 + k as u64));
        }
        let bufs: Vec<_> = srcs_v
            .iter()
            .map(|v| o.upload_f32(v).expect("src"))
            .collect();
        let refs: Vec<&crate::opencl::tensor::OclTensor> = bufs.iter().collect();
        let dst = o.alloc(ns * elems, 4).expect("dst");
        stack_copy_dev(&o, &dst, &refs, elems).expect("stack_copy");
        let got = o.download_f32(&dst).expect("read dst");
        let mut want = Vec::with_capacity(ns * elems);
        for v in &srcs_v {
            want.extend_from_slice(v);
        }
        let max = max_abs(&got, &want);
        eprintln!("stack_copy5: max|Δ|={max:.3e}");
        assert_eq!(max, 0.0, "stack_copy5: {max}");
    }

    #[test]
    fn opencl_mix_fused_matches_mix_dev() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        // e не кратно 256 — проверяем хвост; t=2; nq=3; стек 4 состояния
        let (ns, t, e, nq) = (4usize, 2usize, 40usize, 3usize);
        let states = lcg(ns * t * e, 0x55AA);
        let query = lcg(nq * e, 0x66BB);
        let want_all = mix(&o, &states, &query, ns, t, e, nq).expect("mix_dev");
        let bufs: Vec<_> = (0..ns)
            .map(|si| {
                o.upload_f32(&states[si * t * e..(si + 1) * t * e])
                    .expect("state")
            })
            .collect();
        let refs: Vec<&crate::opencl::tensor::OclTensor> = bufs.iter().collect();
        let qb = o.upload_f32(&query).expect("q");
        let yb = o.alloc(t * e, 4).expect("y");
        // pick запроса 2: qoff=2, nq_out=1
        mix_fused_dev(&o, &refs, &qb, &yb, 2, 1, t, e).expect("mix_fused");
        let got = o.download_f32(&yb).expect("read y");
        let want = &want_all[2 * t * e..3 * t * e];
        let max = max_abs(&got, want);
        eprintln!("mix_fused: max|Δ|={max:.3e}");
        assert!(max < 1e-5, "mix_fused: {max}");
    }

    #[test]
    fn opencl_mix_norm_fused_matches_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (ns, t, e, nq) = (4usize, 2usize, 40usize, 3usize);
        let states = lcg(ns * t * e, 0x55AA);
        let query = lcg(nq * e, 0x66BB);
        let norm = lcg(e, 0x77CC);
        let want_all = mix(&o, &states, &query, ns, t, e, nq).expect("mix_dev");
        let picked = &want_all[2 * t * e..3 * t * e];
        let eps = 1e-5f32;
        let mut want = vec![0f32; t * e];
        for j in 0..t {
            let row = &picked[j * e..(j + 1) * e];
            let ss: f32 = row.iter().map(|v| v * v).sum();
            let inv = 1.0 / (ss / e as f32 + eps).sqrt();
            for i in 0..e {
                want[j * e + i] = row[i] * inv * norm[i];
            }
        }
        let bufs: Vec<_> = (0..ns)
            .map(|si| {
                o.upload_f32(&states[si * t * e..(si + 1) * t * e])
                    .expect("state")
            })
            .collect();
        let refs: Vec<&crate::opencl::tensor::OclTensor> = bufs.iter().collect();
        let qb = o.upload_f32(&query).expect("q");
        let nb = o.upload_f32(&norm).expect("norm");
        let yb = o.alloc(t * e, 4).expect("y");
        mix_norm_fused_dev(&o, &refs, &qb, &nb, &yb, 2, 1, t, e, eps)
            .expect("mix_norm_fused");
        let got = o.download_f32(&yb).expect("read y");
        let max = max_abs(&got, &want);
        eprintln!("mix_norm_fused: max|Δ|={max:.3e}");
        assert!(max < 1e-5, "mix_norm_fused: {max}");
    }

    #[test]
    fn opencl_moe_acc_matches_cpu() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (t, k, e) = (3usize, 4usize, 16usize);
        let src = lcg(t * k * e, 0xD4D4);
        let w = lcg(t * k, 0xE5E5);
        let sb = o.upload_f32(&src).expect("src");
        let wb = o.upload_f32(&w).expect("w");
        let ob = o.alloc(t * e, 4).expect("out");
        moe_acc_dev(&o, &sb, &wb, &ob, t, k, e).expect("moe_acc");
        let got = o.download_f32(&ob).expect("read out");
        let mut want = vec![0f32; t * e];
        for j in 0..t {
            for s in 0..k {
                for i in 0..e {
                    want[j * e + i] += w[j * k + s] * src[(j * k + s) * e + i];
                }
            }
        }
        eprintln!("moe_acc: max|Δ|={:.3e}", max_abs(&got, &want));
        assert!(max_abs(&got, &want) < 1e-6);
    }

    #[test]
    fn opencl_rel_table_matches_cpu() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (t, h, nr, x_ext) = (3usize, 4usize, 8usize, 5usize);
        let r = lcg(t * h * nr, 0xA1A1);
        let bias = lcg(x_ext * nr, 0xB2B2);
        let sink = lcg(t * h, 0xC3C3);
        let rb = o.upload_f32(&r).expect("r");
        let bb = o.upload_f32(&bias).expect("bias");
        let sb = o.upload_f32(&sink).expect("sink");
        let tb = o.alloc((x_ext + 1) * h * t, 4).expect("tbl");
        rel_table_dev(&o, &rb, &bb, &sb, &tb, t, h, nr, x_ext).expect("rel_table");
        let got = o.download_f32(&tb).expect("read tbl");
        let mut want = vec![0f32; (x_ext + 1) * h * t];
        for x in 0..=x_ext {
            for hh in 0..h {
                for j in 0..t {
                    let mut acc = 0f32;
                    if x < x_ext {
                        for rr in 0..nr {
                            acc += bias[x * nr + rr] * r[j * h * nr + hh * nr + rr];
                        }
                    }
                    want[(x * h + hh) * t + j] = acc - sink[j * h + hh];
                }
            }
        }
        eprintln!("rel_table: max|Δ|={:.3e}", max_abs(&got, &want));
        assert!(max_abs(&got, &want) < 1e-6);
    }

    #[test]
    fn opencl_conv_window_and_residual_match() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (t, c, k, hkv) = (2usize, 8usize, 4usize, 2usize);
        let stride = 2 * c;
        let xw = lcg(t * stride, 0x71A1);
        let w = lcg(c * k, 0x72B2);
        let st = lcg(c * (k - 1), 0x73C3);
        let res = lcg(t * c, 0x74D4);
        let win: Vec<f32> = (0..t)
            .flat_map(|tt| xw[tt * stride + c..tt * stride + 2 * c].to_vec())
            .collect();
        let (yw, nsw) = conv(&o, &win, &w, None, &st, t, c, k, hkv).expect("host conv");
        let want_y: Vec<f32> = yw.iter().zip(&res).map(|(a, b)| a + b).collect();
        let xb = o.upload_f32(&xw).expect("x");
        let wb = o.upload_f32(&w).expect("w");
        let sb = o.upload_f32(&st).expect("state");
        let rb = o.upload_f32(&res).expect("res");
        let db = o.alloc(1, 4).expect("d");
        let yb = o.alloc(t * c, 4).expect("y");
        let nsb = o.alloc(c * (k - 1), 4).expect("ns");
        conv_dev(
            &o,
            &xb,
            &wb,
            &db,
            &sb,
            &yb,
            &nsb,
            t,
            c,
            k,
            hkv,
            false,
            stride,
            c,
            Some(&rb),
        )
        .expect("conv window+res");
        let got_y = o.download_f32(&yb).expect("read y");
        let got_ns = o.download_f32(&nsb).expect("read ns");
        let my = max_abs(&got_y, &want_y);
        let mn = max_abs(&got_ns, &nsw);
        eprintln!("conv window+res: max|Δ| y={my:.3e} ns={mn:.3e}");
        assert!(my < 1e-6 && mn < 1e-6, "conv window+res: y={my} ns={mn}");
    }
}
