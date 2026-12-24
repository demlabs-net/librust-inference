//! Проекции на устройстве: `gemm_nt` по Q8_0-весам (то, в чём лежат
//! не-экспертные тензоры боевого файла) и по f32.
//!
//! Всё device→device: веса уже в VRAM сырыми квантованными байтами, активации
//! тоже; хост в горячем пути не участвует.
//!
//! Q8_0: блок 34 Б на 32 веса (f16 d + 32 int8). Сетка — блок на строку
//! весов, потоки делят k, блочная редукция, токены обрабатываются внутри
//! (вес читается один раз на все токены батча — как в fused MoE).

use super::Ocl;
use super::tensor::OclTensor;
use std::ffi::c_void;

fn prog(o: &Ocl) -> Result<super::ClProgram, String> {
    // -DNT сюда не пускаем из общей строки: у MoE и проекций оптимум разный,
    // а несовпадение NT с reqd_work_group_size даёт error -54 (проверено).
    // Значения NT/GROWS/H2F берёт профиль железа (`Ocl::hw`), с точечными
    // env-override'ами (см. hw_profile).
    let n = o.hw.gemm_nt;
    let g = o.hw.gemm_rows;
    let (fast, exp2) = o.hw.h2f_mode.macros();
    let mut ov = super::opts_override()
        .split_whitespace()
        .filter(|t| {
            !t.starts_with("-DNT=")
                && !t.starts_with("-DGROWS=")
                && !t.starts_with("-DH2F_FAST=")
                && !t.starts_with("-DH2F_EXP2=")
        })
        .collect::<Vec<_>>()
        .join(" ");
    if !ov.is_empty() {
        ov.push(' ');
    }
    ov.push_str(&format!(
        "-DNT={n} -DGROWS={g} -DH2F_FAST={fast} -DH2F_EXP2={exp2}"
    ));
    o.program_opts(SRC, &ov)
}

const SRC: &str = r#"
#ifndef NT
#define NT 64
#endif
// Строк на одну работа-группу в Q8_0 gemv (пакет строк — см. комментарий у ядра).
#ifndef GROWS
#define GROWS 1
#endif

// y[t, m] = Σ_k deqQ8_0(b[m,k])·x[t,k]
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void q8_0_gemm_nt(__global const uchar* B, __global const float* X, __global float* Y,
                  const int n_rows, const int k, const int t, const int row_off)
{
    __local float red[NT];
    // 08.12: одна работа-группа на GROWS строк. У gemv на строку приходится
    // крошечная работа (nb блоков = ~2,4 КБ), и накладные на группу (редукция,
    // барьеры) съедали больше, чем сам поток весов. Пакет строк даёт ILP и
    // в GROWS раз меньше групп.
    const int m0 = (int)get_group_id(0) * GROWS;
    const int lid = (int)get_local_id(0);
    const int nb = k / 32;
    for (int tt = 0; tt < t; ++tt) {
        const __global float* x = X + (size_t)tt * (size_t)k;
        float acc[GROWS];
        for (int r = 0; r < GROWS; ++r) acc[r] = 0.0f;
        // Потоко-строчный stride: каждый поток MAC-ит СВОИ блоки целиком —
        // деквант d один раз на блок на поток (было: все NT потоков ходили по
        // одним блокам — деквант 32× избыточен, полгруппы простаивала при
        // NT>32; порядок сумм в пределах потока тот же, редукция локальная).
        for (int b = lid; b < nb; b += NT) {
            const int base = b * 32;
            const float x0 = x[base + 0], x1 = x[base + 1], x2 = x[base + 2], x3 = x[base + 3];
            const float x4 = x[base + 4], x5 = x[base + 5], x6 = x[base + 6], x7 = x[base + 7];
            const float x8 = x[base + 8], x9 = x[base + 9], xa = x[base + 10], xb = x[base + 11];
            const float xc = x[base + 12], xd = x[base + 13], xe = x[base + 14], xf = x[base + 15];
            const float xg = x[base + 16], xh = x[base + 17], xi = x[base + 18], xj = x[base + 19];
            const float xk = x[base + 20], xl = x[base + 21], xm = x[base + 22], xn = x[base + 23];
            const float xo = x[base + 24], xp = x[base + 25], xq = x[base + 26], xr = x[base + 27];
            const float xs = x[base + 28], xt = x[base + 29], xu = x[base + 30], xv = x[base + 31];
            for (int r = 0; r < GROWS; ++r) {
                const int ml = m0 + r;
                if (ml >= n_rows) continue;
                const int m = row_off + ml;
                const __global uchar* blk = B + ((size_t)m * (size_t)nb + (size_t)b) * 34u;
                const uint hb = (uint)blk[0] | ((uint)blk[1] << 8);
                const uint sign = (hb & 0x8000u) << 16;
                const uint ex = (hb >> 10) & 0x1Fu;
                const uint mant = hb & 0x3FFu;
                float d;
                if (ex == 0u) {
                    // субнормаль f16 = mant·2^-24: в боевом файле такие d есть
                    // (93 блока в attn_output/conv_proj); mant<<13 читал их как ~0.
                    const float v = (float)mant * 5.9604644775390625e-8f;
                    d = (sign != 0u) ? -v : v;
                } else if (ex == 31u) {
                    d = as_float(sign | 0x7F800000u | (mant << 13));
                } else {
                    d = as_float(sign | ((ex + 112u) << 23) | (mant << 13));
                }
                uchar4 q0 = vload4(0, blk + 2);
                uchar4 q1 = vload4(1, blk + 2);
                uchar4 q2 = vload4(2, blk + 2);
                uchar4 q3 = vload4(3, blk + 2);
                uchar4 q4 = vload4(4, blk + 2);
                uchar4 q5 = vload4(5, blk + 2);
                uchar4 q6 = vload4(6, blk + 2);
                uchar4 q7 = vload4(7, blk + 2);
                acc[r] += d * ((float)((char)q0.x) * x0 + (float)((char)q0.y) * x1 +
                               (float)((char)q0.z) * x2 + (float)((char)q0.w) * x3 +
                               (float)((char)q1.x) * x4 + (float)((char)q1.y) * x5 +
                               (float)((char)q1.z) * x6 + (float)((char)q1.w) * x7 +
                               (float)((char)q2.x) * x8 + (float)((char)q2.y) * x9 +
                               (float)((char)q2.z) * xa + (float)((char)q2.w) * xb +
                               (float)((char)q3.x) * xc + (float)((char)q3.y) * xd +
                               (float)((char)q3.z) * xe + (float)((char)q3.w) * xf +
                               (float)((char)q4.x) * xg + (float)((char)q4.y) * xh +
                               (float)((char)q4.z) * xi + (float)((char)q4.w) * xj +
                               (float)((char)q5.x) * xk + (float)((char)q5.y) * xl +
                               (float)((char)q5.z) * xm + (float)((char)q5.w) * xn +
                               (float)((char)q6.x) * xo + (float)((char)q6.y) * xp +
                               (float)((char)q6.z) * xq + (float)((char)q6.w) * xr +
                               (float)((char)q7.x) * xs + (float)((char)q7.y) * xt +
                               (float)((char)q7.z) * xu + (float)((char)q7.w) * xv);
            }
        }
        for (int r = 0; r < GROWS; ++r) {
            const int ml = m0 + r;
            red[lid] = acc[r];
            barrier(CLK_LOCAL_MEM_FENCE);
            for (int step = NT / 2; step > 0; step >>= 1) {
                if (lid < step) red[lid] += red[lid + step];
                barrier(CLK_LOCAL_MEM_FENCE);
            }
            if (lid == 0 && ml < n_rows) Y[(size_t)tt * (size_t)n_rows + (size_t)ml] = red[0];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
    }
}

// одна work-item на строку — декод (t == 1): 8 независимых аккумуляторов,
// без барьеров и редукции. Форма выбрана бенчем 11.12 (stream_bench.c):
// G77 0,076 / G78 0,087 / Adreno 0,108 мс/МБ против 0,6–1,42 у группового.
#ifndef H2F_FAST
#define H2F_FAST 0
#endif
#ifndef H2F_EXP2
#define H2F_EXP2 0
#endif
inline float q8_h2f(ushort h) {
    uint hb = (uint)h;
    uint sign = (hb & 0x8000u) << 16;
    uint ex = (hb >> 10) & 0x1Fu;
    uint mant = hb & 0x3FFu;
#if H2F_EXP2
    // exp2-путь из stream_bench: точен для субнормалей/Inf/NaN, но на
    // Adreno медленнее бит-хака; сохранён профилем для других GPU.
    if (ex == 0u) {
        const float v = (mant == 0u) ? 0.0f : (float)mant * 5.9604644775390625e-8f;
        return (sign != 0u) ? -v : v;
    }
    if (ex == 31u) return as_float(sign | 0x7F800000u | (mant << 13));
    const float v = (1.0f + (float)mant / 1024.0f) * exp2((float)((int)ex - 15));
    return (sign != 0u) ? -v : v;
#else
    if (ex == 0u) {
        // субнормаль f16 = mant·2^-24: в боевом файле такие d есть
        // (93 блока в attn_output/conv_proj); mant<<13 читал их как ~0.
        const float v = (float)mant * 5.9604644775390625e-8f;
        return (sign != 0u) ? -v : v;
    }
#if H2F_FAST
    return as_float(sign | ((ex + 112u) << 23) | (mant << 13));
#else
    if (ex == 31u) return as_float(sign | 0x7F800000u | (mant << 13));
    return as_float(sign | ((ex + 112u) << 23) | (mant << 13));
#endif
#endif
}
__kernel void q8_0_gemm_nt_row(__global const uchar* B, __global const float* X,
                               __global float* Y, const int n_rows, const int k,
                               const int row_off)
{
    const int m = (int)get_global_id(0);
    if (m >= n_rows) return;
    const int nb = k >> 5;
    const __global uchar* rp = B + (size_t)(row_off + m) * (size_t)nb * 34u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const __global uchar* blk = rp + b * 34;
        const float d = q8_h2f((ushort)(blk[0] | (blk[1] << 8)));
        const __global char* q = (const __global char*)(blk + 2);
        const __global float* xb = X + (b << 5);
        a0 += d * dot(convert_float4(vload4(0, q)),      vload4(0, xb));
        a1 += d * dot(convert_float4(vload4(0, q + 4)),  vload4(0, xb + 4));
        a2 += d * dot(convert_float4(vload4(0, q + 8)),  vload4(0, xb + 8));
        a3 += d * dot(convert_float4(vload4(0, q + 12)), vload4(0, xb + 12));
        a4 += d * dot(convert_float4(vload4(0, q + 16)), vload4(0, xb + 16));
        a5 += d * dot(convert_float4(vload4(0, q + 20)), vload4(0, xb + 20));
        a6 += d * dot(convert_float4(vload4(0, q + 24)), vload4(0, xb + 24));
        a7 += d * dot(convert_float4(vload4(0, q + 28)), vload4(0, xb + 28));
    }
    Y[m] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

// Сохранённый экспериментальный вариант: две соседние строки на work-item,
// общий X-вектор (меньше глобальных load'ов X). На RMC оказался медленнее
// однорядного из-за регистрового давления — включается профилем/флагом
// `INKLING_GEMM_ROW2=1` (например, на новых GPU).
__kernel void q8_0_gemm_nt_row2(__global const uchar* B, __global const float* X,
                                __global float* Y, const int n_rows, const int k,
                                const int row_off)
{
    const int m = (int)get_global_id(0);
    const int r0 = m * 2;
    if (r0 >= n_rows) return;
    const int r1 = (r0 + 1 < n_rows) ? (r0 + 1) : r0;
    const int nb = k >> 5;
    const __global uchar* rp0 = B + (size_t)(row_off + r0) * (size_t)nb * 34u;
    const __global uchar* rp1 = B + (size_t)(row_off + r1) * (size_t)nb * 34u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
    float b4 = 0.0f, b5 = 0.0f, b6 = 0.0f, b7 = 0.0f;
    for (int blk_i = 0; blk_i < nb; ++blk_i) {
        const __global uchar* blk0 = rp0 + blk_i * 34;
        const __global uchar* blk1 = rp1 + blk_i * 34;
        const float d0 = q8_h2f((ushort)(blk0[0] | (blk0[1] << 8)));
        const float d1 = q8_h2f((ushort)(blk1[0] | (blk1[1] << 8)));
        const __global char* q0 = (const __global char*)(blk0 + 2);
        const __global char* q1 = (const __global char*)(blk1 + 2);
        const __global float* xb = X + (blk_i << 5);
        const float4 x0 = vload4(0, xb);
        a0 += d0 * dot(convert_float4(vload4(0, q0)), x0);
        b0 += d1 * dot(convert_float4(vload4(0, q1)), x0);
        const float4 x1 = vload4(0, xb + 4);
        a1 += d0 * dot(convert_float4(vload4(0, q0 + 4)), x1);
        b1 += d1 * dot(convert_float4(vload4(0, q1 + 4)), x1);
        const float4 x2 = vload4(0, xb + 8);
        a2 += d0 * dot(convert_float4(vload4(0, q0 + 8)), x2);
        b2 += d1 * dot(convert_float4(vload4(0, q1 + 8)), x2);
        const float4 x3 = vload4(0, xb + 12);
        a3 += d0 * dot(convert_float4(vload4(0, q0 + 12)), x3);
        b3 += d1 * dot(convert_float4(vload4(0, q1 + 12)), x3);
        const float4 x4 = vload4(0, xb + 16);
        a4 += d0 * dot(convert_float4(vload4(0, q0 + 16)), x4);
        b4 += d1 * dot(convert_float4(vload4(0, q1 + 16)), x4);
        const float4 x5 = vload4(0, xb + 20);
        a5 += d0 * dot(convert_float4(vload4(0, q0 + 20)), x5);
        b5 += d1 * dot(convert_float4(vload4(0, q1 + 20)), x5);
        const float4 x6 = vload4(0, xb + 24);
        a6 += d0 * dot(convert_float4(vload4(0, q0 + 24)), x6);
        b6 += d1 * dot(convert_float4(vload4(0, q1 + 24)), x6);
        const float4 x7 = vload4(0, xb + 28);
        a7 += d0 * dot(convert_float4(vload4(0, q0 + 28)), x7);
        b7 += d1 * dot(convert_float4(vload4(0, q1 + 28)), x7);
    }
    Y[r0] = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    if (r0 + 1 < n_rows) {
        Y[r0 + 1] = ((b0 + b1) + (b2 + b3)) + ((b4 + b5) + (b6 + b7));
    }
}


// Q8_0 gemv (t=1, item на строку) с fused-эпилогом внимания: y[m] = sig[m] * sigmoid(gemm[m]).
// Убирает промежуточный буфер gate и отдельный запуск sigmoid_mul (4_attn_out).
__kernel void q8_0_gemm_nt_row_sigmul(__global const uchar* B, __global const float* X,
                                      __global const float* SIG, __global float* Y,
                                      const int n_rows, const int k)
{
    const int m = (int)get_global_id(0);
    if (m >= n_rows) return;
    const int nb = k >> 5;
    const __global uchar* rp = B + (size_t)m * (size_t)nb * 34u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const __global uchar* blk = rp + b * 34;
        const float d = q8_h2f((ushort)(blk[0] | (blk[1] << 8)));
        const __global char* q = (const __global char*)(blk + 2);
        const __global float* xb = X + (b << 5);
        a0 += d * dot(convert_float4(vload4(0, q)),      vload4(0, xb));
        a1 += d * dot(convert_float4(vload4(0, q + 4)),  vload4(0, xb + 4));
        a2 += d * dot(convert_float4(vload4(0, q + 8)),  vload4(0, xb + 8));
        a3 += d * dot(convert_float4(vload4(0, q + 12)), vload4(0, xb + 12));
        a4 += d * dot(convert_float4(vload4(0, q + 16)), vload4(0, xb + 16));
        a5 += d * dot(convert_float4(vload4(0, q + 20)), vload4(0, xb + 20));
        a6 += d * dot(convert_float4(vload4(0, q + 24)), vload4(0, xb + 24));
        a7 += d * dot(convert_float4(vload4(0, q + 28)), vload4(0, xb + 28));
    }
    const float g = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    Y[m] = SIG[m] / (1.0f + exp(-g));
}

// Q8_0 gemv (t=1, item на строку) + причинная свёртка ширины kc с остатком
// (attn_output → conv+add одним запуском; minus буфер wo и conv_add).
__kernel void q8_0_gemm_nt_row_conv_add(__global const uchar* B,
                                        __global const float* X,
                                        __global const float* WC,
                                        __global const float* S,
                                        __global const float* RES,
                                        __global float* Y,
                                        __global float* NS,
                                        const int n_rows, const int k,
                                        const int kc, const int has_res)
{
    const int m = (int)get_global_id(0);
    if (m >= n_rows) return;
    const int nb = k >> 5;
    const __global uchar* rp = B + (size_t)m * (size_t)nb * 34u;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const __global uchar* blk = rp + b * 34;
        const float d = q8_h2f((ushort)(blk[0] | (blk[1] << 8)));
        const __global char* q = (const __global char*)(blk + 2);
        const __global float* xb = X + (b << 5);
        a0 += d * dot(convert_float4(vload4(0, q)),      vload4(0, xb));
        a1 += d * dot(convert_float4(vload4(0, q + 4)),  vload4(0, xb + 4));
        a2 += d * dot(convert_float4(vload4(0, q + 8)),  vload4(0, xb + 8));
        a3 += d * dot(convert_float4(vload4(0, q + 12)), vload4(0, xb + 12));
        a4 += d * dot(convert_float4(vload4(0, q + 16)), vload4(0, xb + 16));
        a5 += d * dot(convert_float4(vload4(0, q + 20)), vload4(0, xb + 20));
        a6 += d * dot(convert_float4(vload4(0, q + 24)), vload4(0, xb + 24));
        a7 += d * dot(convert_float4(vload4(0, q + 28)), vload4(0, xb + 28));
    }
    const float wo = ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
    const int k1 = kc - 1;
    float acc = wo; // xcur в numerators свёртки
    for (int j = 0; j < kc; ++j) {
        const float a = (j < k1) ? S[(size_t)m * k1 + j] : wo;
        acc += WC[(size_t)m * kc + j] * a;
    }
    float yv = acc / sqrt((float)(kc + 1));
    if (has_res != 0) yv += RES[m];
    Y[m] = yv;
    for (int j = 0; j < k1; ++j) {
        NS[(size_t)m * k1 + j] =
            (j + 1 < k1) ? S[(size_t)m * k1 + j + 1] : wo;
    }
}

// то же по f32-весам (отладочные и «не-квантованные» тензоры)
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void f32_gemm_nt(__global const float* B, __global const float* X, __global float* Y,
                 const int n_rows, const int k, const int t)
{
    __local float red[NT];
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const __global float* rowp = B + (size_t)m * (size_t)k;
    for (int tt = 0; tt < t; ++tt) {
        const __global float* x = X + (size_t)tt * (size_t)k;
        float acc = 0.0f;
        for (int j = lid; j < k; j += NT) acc += rowp[j] * x[j];
        red[lid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = NT / 2; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) Y[(size_t)tt * (size_t)n_rows + (size_t)m] = red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

/// Q8_0-проекция device→device: `y[t, n] = W[n, k]·x[t, k]ᵀ`.
pub fn q8_0_gemm_nt(
    o: &Ocl,
    w: &OclTensor,
    x: &OclTensor,
    y: &OclTensor,
    n_rows: usize,
    k: usize,
    t: usize,
    row_off: usize,
) -> Result<(), String> {
    let row_bytes = (k / 32) * 34;
    if w.len < (row_off + n_rows) * row_bytes {
        return Err(format!(
            "q8_0_gemm_nt: веса {} Б, ожидалось ≥ {}",
            w.len,
            (row_off + n_rows) * row_bytes
        ));
    }
    let prog = prog(o)?;
    // Декод (t == 1): форма «item на строку» — бенч 11.12 (G77 0,076 /
    // G78 0,087 / Adreno 0,108 мс/МБ). Включается профилем железа
    // (`Ocl::hw.gemm_row`); батч (t > 1) остаётся на групповом ядре.
    let row_mode = o.hw.gemm_row;
    if row_mode && t == 1 {
        let row2 = o.hw.gemm_row2;
        let kname = if row2 {
            "q8_0_gemm_nt_row2"
        } else {
            "q8_0_gemm_nt_row"
        };
        let kern = o.kernel(prog, kname)?;
        let (nr, kk, ro) = (n_rows as i32, k as i32, row_off as i32);
        let sz = std::mem::size_of::<super::ClMem>();
        let args: [(usize, *const c_void); 6] = [
            (sz, &w.buf as *const _ as *const _),
            (sz, &x.buf as *const _ as *const _),
            (sz, &y.buf as *const _ as *const _),
            (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
            (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
            (std::mem::size_of::<i32>(), &ro as *const _ as *const _),
        ];
        o.set_args(kern, &args)?;
        let local = o.hw.gemm_row_local;
        let units = if row2 { n_rows.div_ceil(2) } else { n_rows };
        let global = units.div_ceil(local) * local;
        return o.run(kern, global, local);
    }
    let kern = o.kernel(prog, "q8_0_gemm_nt")?;
    let (nr, kk, ti, ro) = (n_rows as i32, k as i32, t as i32, row_off as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 7] = [
        (sz, &w.buf as *const _ as *const _),
        (sz, &x.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ro as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let nt = o.hw.gemm_nt;
    let g = o.hw.gemm_rows;
    o.run(kern, n_rows.div_ceil(g) * nt, nt)
}

/// Q8_0 gemv (t=1, row-ядро) с fused-эпилогом `y = sig * sigmoid(gemm)`
/// (гейт внимания без буфера gate и без отдельного запуска sigmoid_mul).
pub fn q8_0_gemm_nt_sigmul(
    o: &Ocl,
    w: &OclTensor,
    x: &OclTensor,
    sig: &OclTensor,
    y: &OclTensor,
    n_rows: usize,
    k: usize,
) -> Result<(), String> {
    if w.len != n_rows * (k / 32) * 34 {
        return Err(format!(
            "q8_0_gemm_nt_sigmul: веса {} Б, ожидалось {}",
            w.len,
            n_rows * (k / 32) * 34
        ));
    }
    let prog = prog(o)?;
    let kern = o.kernel(prog, "q8_0_gemm_nt_row_sigmul")?;
    let (nr, kk) = (n_rows as i32, k as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &w.buf as *const _ as *const _),
        (sz, &x.buf as *const _ as *const _),
        (sz, &sig.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let local = o.hw.gemm_row_local;
    let global = n_rows.div_ceil(local) * local;
    o.run(kern, global, local)
}

/// Q8_0 gemv (t=1) + свёртка/остаток: `y, ns = conv_add(gemm_nt_t(x, w))`.
#[allow(clippy::too_many_arguments)]
pub fn q8_0_gemm_nt_conv_add(
    o: &Ocl,
    w: &OclTensor,
    x: &OclTensor,
    wc: &OclTensor,
    s: &OclTensor,
    res: Option<&OclTensor>,
    y: &OclTensor,
    ns: &OclTensor,
    n_rows: usize,
    k: usize,
    kc: usize,
) -> Result<(), String> {
    let row_bytes = (k / 32) * 34;
    let k1 = kc.saturating_sub(1).max(1);
    if w.len != n_rows * row_bytes
        || x.len < k
        || wc.len != n_rows * kc
        || s.len != n_rows * k1
        || ns.len != n_rows * k1
        || y.len < n_rows
        || kc < 2
    {
        return Err(format!(
            "q8_0_gemm_nt_conv_add: формы w={} x={} wc={} s={} ns={} y={} (n_rows={n_rows} k={k} kc={kc})",
            w.len, x.len, wc.len, s.len, ns.len, y.len
        ));
    }
    let prog = prog(o)?;
    let kern = o.kernel(prog, "q8_0_gemm_nt_row_conv_add")?;
    let (nr, kk, kci) = (n_rows as i32, k as i32, kc as i32);
    let has_res = i32::from(res.is_some());
    let res_buf = res.unwrap_or(y);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 11] = [
        (sz, &w.buf as *const _ as *const _),
        (sz, &x.buf as *const _ as *const _),
        (sz, &wc.buf as *const _ as *const _),
        (sz, &s.buf as *const _ as *const _),
        (sz, &res_buf.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (sz, &ns.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has_res as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let local = o.hw.gemm_row_local;
    let global = n_rows.div_ceil(local) * local;
    o.run(kern, global, local)
}

/// f32-проекция device→device.
pub fn f32_gemm_nt(
    o: &Ocl,
    w: &OclTensor,
    x: &OclTensor,
    y: &OclTensor,
    n_rows: usize,
    k: usize,
    t: usize,
) -> Result<(), String> {
    if w.len != n_rows * k {
        return Err(format!("f32_gemm_nt: веса {} против {}", w.len, n_rows * k));
    }
    let prog = prog(o)?;
    let kern = o.kernel(prog, "f32_gemm_nt")?;
    let (nr, kk, ti) = (n_rows as i32, k as i32, t as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &w.buf as *const _ as *const _),
        (sz, &x.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let nt = o.hw.gemm_nt;
    o.run(kern, n_rows * nt, nt)
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::hw_profile::H2fMode;
    use crate::weights_map::dequant_q8_0;

    #[test]
    fn opencl_q8_row_profile_variants_match_reference() {
        let mut o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (total_rows, row_off, n_rows, k) = (9usize, 2usize, 5usize, 64usize);
        let nb = k / 32;
        let mut w = vec![0u8; total_rows * nb * 34];
        let mut s = 0x1234_5678_9abc_def0u64;
        for blk in w.chunks_exact_mut(34) {
            blk[0] = 0x00;
            blk[1] = 0x24;
            for b in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = (s >> 24) as u8;
            }
        }
        let x: Vec<f32> = (0..k).map(|i| ((i * 37 % 101) as f32) * 0.01 - 0.5).collect();
        let xb = o.upload_f32(&x).unwrap();
        let wb = o.upload_bytes(&w).unwrap();
        let mut want = vec![0f32; n_rows];
        for m in 0..n_rows {
            let row_raw = &w[(row_off + m) * nb * 34..(row_off + m + 1) * nb * 34];
            want[m] = dequant_q8_0(row_raw).iter().zip(&x).map(|(a, b)| a * b).sum();
        }
        o.hw.gemm_row = true;
        o.hw.gemm_row_local = 32;
        for (mode, row2) in [
            (H2fMode::Honest, false),
            (H2fMode::Fast, false),
            (H2fMode::Exp2, false),
            (H2fMode::Honest, true),
            (H2fMode::Fast, true),
            (H2fMode::Exp2, true),
        ] {
            o.hw.h2f_mode = mode;
            o.hw.gemm_row2 = row2;
            let yb = o.alloc(n_rows, 4).unwrap();
            q8_0_gemm_nt(&o, &wb, &xb, &yb, n_rows, k, 1, row_off).unwrap();
            let got = o.download_f32(&yb).unwrap();
            let max = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
            assert!(max < 1e-4, "h2f={mode:?} row2={row2}: max|Δ|={max}");
        }
    }
}
