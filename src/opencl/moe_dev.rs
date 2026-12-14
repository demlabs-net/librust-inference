//! Fused MoE на device-весах: экспертный GEMM по буферам VRAM.
//!
//! Тот же алгоритм, что в `iq3s::Iq3sExpertsGemm` (группы «эксперт → строки»,
//! один work-group на ROWS строк, x читается один раз на группу), но веса,
//! активации и выход уже лежат на устройстве — ни одного подъёма на хост.
//!
//! Два формата, как в боевом файле Inkling: `IQ3_S` (gate_up, 110 Б/256) и
//! `IQ4_NL` (down, 18 Б/32). План групп (`gexp/gtok/gpair/gn`) считается на
//! хосте из ids роутера (крошечный тензор: T·k чисел) — это единственная
//! точка, где ids покидают устройство; построение плана в ядре — следующий шаг
//! (там же перестанет быть нужен и он).

use super::Ocl;
use super::tensor::OclTensor;
use crate::weights_map::IQ3S_GRID;
use std::ffi::c_void;

/// `kvalues_iq4nl` из ggml (ровно тот порядок, что в `weights_map`).
pub const IQ4NL_KV: [f32; 16] = [
    -127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0,
    89.0, 113.0,
];

pub(crate) const SRC: &str = r#"
#ifndef NT
#define NT 32
#endif
#ifndef MAXTOK
#define MAXTOK 8
#endif
#ifndef ROWS
#define ROWS 1
#endif
// Базовый шаг строк фиксируем ОТДЕЛЬНОЙ константой (её присылает Rust):
// препроцессор раскрывает макросы лениво, поэтому «сохранить» ROWS в другой
// макрос и восстановить после IQ4-ядра нельзя — получается самоссылка.
#ifndef ROWS_BASE
#define ROWS_BASE 1
#endif
#ifndef ROWS_IQ4
#define ROWS_IQ4 1
#endif

// kvalues_iq4nl из ggml — в __constant (на Adreno таблица-буфер в глобальной
// памяти в 3,5 раза медленнее: бенч 14.12 — 1,193 против 0,344 мс/МБ).
// Дрейф-гард с IQ4NL_KV — тест iq4nl_kv_const_matches_host.
__constant float IQ4NL_KVC[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
    1.0f, 13.0f, 25.0f, 38.0f, 53.0f, 69.0f, 89.0f, 113.0f};

inline float f16f_e(uint hb)
{
    const uint sign = (hb & 0x8000u) << 16;
    const uint ex = (hb >> 10) & 0x1Fu;
    const uint mant = hb & 0x3FFu;
    if (ex == 0u) {
        // субнормаль f16 = mant·2^-24 (быстрый трюк mant<<13 давал ~0)
        const float v = (float)mant * 5.9604644775390625e-8f;
        return (sign != 0u) ? -v : v;
    }
    if (ex == 31u) return as_float(sign | 0x7F800000u | (mant << 13));
    return as_float(sign | ((ex + 112u) << 23) | (mant << 13));
}

// IQ3_S: 110 Б на 256 весов; группа из 8 идёт подряд в одной половине блока.
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void iq3s_experts_gemm_dev(__global const ulong* IQ3S_GRID,
                           __global const uchar* W,
                           __global const int* E2S,
                           __global const int* GEXP, __global const int* GTOK,
                           __global const int* GPAIR, __global const int* GN,
                           __global const float* X, __global float* Y,
                           const int out_rows, const int K, const int bpr,
                           const int row0, const int n_rows, const long row_bytes)
{
    __local float red[MAXTOK][NT];
    const int lid = get_local_id(0);
    const int g = (int)get_global_id(1);
    const int rbase = (int)get_group_id(0) * ROWS;
    if (rbase >= n_rows) return;
    const int e = GEXP[g];
    // слот эксперта в буфере весов: E2S = NULL — полный буфер (identity),
    // иначе компактный буфер LRU-слотов дискового тира.
    const int es = (E2S != 0) ? E2S[e] : e;
    const int ntok = GN[g];

    const __global uchar* rowp[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        const int rr = rbase + r;
        rowp[r] = W + ((size_t)es * (size_t)out_rows +
                       (size_t)(row0 + (rr < n_rows ? rr : n_rows - 1))) *
                          (size_t)row_bytes;
    }
    const __global float* xp[MAXTOK];
    for (int tt = 0; tt < ntok; ++tt) {
        xp[tt] = X + (size_t)GTOK[g * MAXTOK + tt] * (size_t)K;
    }

    float acc[ROWS][MAXTOK];
    for (int r = 0; r < ROWS; ++r) {
        for (int tt = 0; tt < MAXTOK; ++tt) acc[r][tt] = 0.0f;
    }

    for (int gpos = lid; gpos < bpr * 32; gpos += NT) {
        const int blk = gpos >> 5;
        const int gi  = gpos & 31;
        const int g64  = gi >> 3;
        const int hf   = (gi >> 2) & 1;
        const int l    = gi & 3;
        const int base = g64 * 16 + hf * 8 + 2 * l;
        const int k0 = (blk << 8) + (gi << 3);

        float w[ROWS][8];
        float dbs[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const __global uchar* b = rowp[r] + blk * 110;
            const float d = f16f_e((uint)b[0] | ((uint)b[1] << 8));
            const uint hqv = (uint)b[66 + 2 * g64 + hf];
            const int scv = (hf == 0) ? (int)(b[106 + g64] & 0xFu)
                                      : (int)(b[106 + g64] >> 4);
            dbs[r] = d * (float)(1 + 2 * scv);
            const uint idxA = (uint)b[2 + base]     | ((hqv << (8 - 2 * l)) & 256u);
            const uint idxB = (uint)b[2 + base + 1] | ((hqv << (7 - 2 * l)) & 256u);
            const ulong vA = IQ3S_GRID[idxA];
            const ulong vB = IQ3S_GRID[idxB];
            const uint sb = (uint)b[74 + g64 * 8 + hf * 4 + l];
            w[r][0] = (float)((vA      ) & 0xFFu) * (((sb    ) & 1u) ? -1.0f : 1.0f);
            w[r][1] = (float)((vA >>  8) & 0xFFu) * (((sb >> 1) & 1u) ? -1.0f : 1.0f);
            w[r][2] = (float)((vA >> 16) & 0xFFu) * (((sb >> 2) & 1u) ? -1.0f : 1.0f);
            w[r][3] = (float)((vA >> 24) & 0xFFu) * (((sb >> 3) & 1u) ? -1.0f : 1.0f);
            w[r][4] = (float)((vB      ) & 0xFFu) * (((sb >> 4) & 1u) ? -1.0f : 1.0f);
            w[r][5] = (float)((vB >>  8) & 0xFFu) * (((sb >> 5) & 1u) ? -1.0f : 1.0f);
            w[r][6] = (float)((vB >> 16) & 0xFFu) * (((sb >> 6) & 1u) ? -1.0f : 1.0f);
            w[r][7] = (float)((vB >> 24) & 0xFFu) * (((sb >> 7) & 1u) ? -1.0f : 1.0f);
        }

        for (int tt = 0; tt < ntok; ++tt) {
            const __global float* xt = xp[tt];
            const float x0 = xt[k0 + 0], x1 = xt[k0 + 1], x2 = xt[k0 + 2], x3 = xt[k0 + 3];
            const float x4 = xt[k0 + 4], x5 = xt[k0 + 5], x6 = xt[k0 + 6], x7 = xt[k0 + 7];
            for (int r = 0; r < ROWS; ++r) {
                const float p0 = w[r][0] * x0 + w[r][4] * x4;
                const float p1 = w[r][1] * x1 + w[r][5] * x5;
                const float p2 = w[r][2] * x2 + w[r][6] * x6;
                const float p3 = w[r][3] * x3 + w[r][7] * x7;
                acc[r][tt] += dbs[r] * (p0 + p1 + p2 + p3);
            }
        }
    }

    for (int r = 0; r < ROWS; ++r) {
        for (int tt = 0; tt < ntok; ++tt) red[tt][lid] = acc[r][tt];
        barrier(CLK_LOCAL_MEM_FENCE);
        const int rr = rbase + r;
        if (rr < n_rows) {
            // групп токенов может быть больше NT: идём чанками по NT, иначе
            // результаты токенов >= NT молча терялись (баг батча > 32).
            for (int t0 = 0; t0 < ntok; t0 += NT) {
                const int tt = t0 + lid;
                if (tt < ntok) {
                    float s = 0.0f;
                    for (int i = 0; i < NT; ++i) s += red[tt][i];
                    const int p = GPAIR[g * MAXTOK + tt];
                    Y[(size_t)p * (size_t)out_rows + (size_t)(row0 + rr)] = s;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// IQ4_NL: 18 Б на 32 веса (f16 d + 16 байт нибблов; j<16 — младшие).
// Группа из 8 элементов целиком в одной половине блока, поэтому байты
// лежат подряд и читаются одним куском.
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
// Раздельные ROWS для down-ядра (IQ4_NL): у Mali оптимум ROWS=1, у Adreno 2,
// а у gate_up (IQ3_S) наоборот бывает 2 — общий -DROWS связывал их.
// Ниже тело ядра писать не меняя: подменяем ROWS на ROWS_IQ4 препроцессором.
#undef ROWS
#define ROWS ROWS_IQ4

void iq4nl_experts_gemm_dev(__global const float* KVTAB,
                            __global const uchar* W,
                            __global const int* E2S,
                            __global const int* GEXP, __global const int* GTOK,
                            __global const int* GPAIR, __global const int* GN,
                            __global const float* X, __global float* Y,
                            const int out_rows, const int K, const int bpr,
                            const int row0, const int n_rows, const long row_bytes)
{
    __local float red[MAXTOK][NT];
    const int lid = get_local_id(0);
    const int g = (int)get_global_id(1);
    const int rbase = (int)get_group_id(0) * ROWS;
    if (rbase >= n_rows) return;
    const int e = GEXP[g];
    // слот эксперта в буфере весов: E2S = NULL — полный буфер (identity),
    // иначе компактный буфер LRU-слотов дискового тира.
    const int es = (E2S != 0) ? E2S[e] : e;
    const int ntok = GN[g];

    const __global uchar* rowp[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        const int rr = rbase + r;
        rowp[r] = W + ((size_t)es * (size_t)out_rows +
                       (size_t)(row0 + (rr < n_rows ? rr : n_rows - 1))) *
                          (size_t)row_bytes;
    }
    const __global float* xp[MAXTOK];
    for (int tt = 0; tt < ntok; ++tt) {
        xp[tt] = X + (size_t)GTOK[g * MAXTOK + tt] * (size_t)K;
    }

    float acc[ROWS][MAXTOK];
    for (int r = 0; r < ROWS; ++r) {
        for (int tt = 0; tt < MAXTOK; ++tt) acc[r][tt] = 0.0f;
    }

    const int ngroups = bpr * 4;   // по 8 весов в группе
    for (int gi = lid; gi < ngroups; gi += NT) {
        const int k0 = gi << 3;
        const int blk = k0 >> 5;
        const int j0 = k0 & 31;
        const int high = (j0 >= 16) ? 1 : 0;
        const int off = 2 + (j0 & 15);

        float w[ROWS][8];
        for (int r = 0; r < ROWS; ++r) {
            const __global uchar* b = rowp[r] + blk * 18;
            const float d = f16f_e((uint)b[0] | ((uint)b[1] << 8));
            // Одно векторное чтение 8 байт вместо восьми скалярных (vload8
            // допускает невыровненный адрес: off = 2 + (j0 & 15)).
            const uchar8 bb = vload8(0, b + off);
            const uint8 b8 = (uint8)(bb.s0, bb.s1, bb.s2, bb.s3,
                                     bb.s4, bb.s5, bb.s6, bb.s7);
            const uint8 nib = high ? (b8 >> 4) : (b8 & 0xFu);
            w[r][0] = d * IQ4NL_KVC[nib.s0];
            w[r][1] = d * IQ4NL_KVC[nib.s1];
            w[r][2] = d * IQ4NL_KVC[nib.s2];
            w[r][3] = d * IQ4NL_KVC[nib.s3];
            w[r][4] = d * IQ4NL_KVC[nib.s4];
            w[r][5] = d * IQ4NL_KVC[nib.s5];
            w[r][6] = d * IQ4NL_KVC[nib.s6];
            w[r][7] = d * IQ4NL_KVC[nib.s7];
        }

        for (int tt = 0; tt < ntok; ++tt) {
            const __global float* xt = xp[tt];
            const float x0 = xt[k0 + 0], x1 = xt[k0 + 1], x2 = xt[k0 + 2], x3 = xt[k0 + 3];
            const float x4 = xt[k0 + 4], x5 = xt[k0 + 5], x6 = xt[k0 + 6], x7 = xt[k0 + 7];
            for (int r = 0; r < ROWS; ++r) {
                acc[r][tt] += w[r][0] * x0 + w[r][1] * x1 + w[r][2] * x2 + w[r][3] * x3 +
                              w[r][4] * x4 + w[r][5] * x5 + w[r][6] * x6 + w[r][7] * x7;
            }
        }
    }

    for (int r = 0; r < ROWS; ++r) {
        for (int tt = 0; tt < ntok; ++tt) red[tt][lid] = acc[r][tt];
        barrier(CLK_LOCAL_MEM_FENCE);
        const int rr = rbase + r;
        if (rr < n_rows) {
            // групп токенов может быть больше NT: идём чанками по NT, иначе
            // результаты токенов >= NT молча терялись (баг батча > 32).
            for (int t0 = 0; t0 < ntok; t0 += NT) {
                const int tt = t0 + lid;
                if (tt < ntok) {
                    float s = 0.0f;
                    for (int i = 0; i < NT; ++i) s += red[tt][i];
                    const int p = GPAIR[g * MAXTOK + tt];
                    Y[(size_t)p * (size_t)out_rows + (size_t)(row0 + rr)] = s;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// Возвращаем базовый ROWS (числом из -DROWS_BASE) для остальных ядер.
#undef ROWS
#define ROWS ROWS_BASE

// f32-эксперты (фикстура/неквантованные веса): строка — K float'ов,
// row_bytes = 4K. Нужен, чтобы один и тот же план групп работал для всех
// форматов (и golden-тест шёл тем же путём, что боевой файл).
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void f32_experts_gemm_dev(__global const uchar* W,
                          __global const int* E2S,
                          __global const int* GEXP, __global const int* GTOK,
                          __global const int* GPAIR, __global const int* GN,
                          __global const float* X, __global float* Y,
                          const int out_rows, const int K, const int bpr,
                          const int row0, const int n_rows, const long row_bytes)
{
    __local float red[MAXTOK][NT];
    const int lid = get_local_id(0);
    const int g = (int)get_global_id(1);
    const int rbase = (int)get_group_id(0) * ROWS;
    if (rbase >= n_rows) return;
    const int e = GEXP[g];
    // слот эксперта в буфере весов: E2S = NULL — полный буфер (identity),
    // иначе компактный буфер LRU-слотов дискового тира.
    const int es = (E2S != 0) ? E2S[e] : e;
    const int ntok = GN[g];

    const __global float* rowp[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        const int rr = rbase + r;
        const size_t idx = (size_t)es * (size_t)out_rows +
                           (size_t)(row0 + (rr < n_rows ? rr : n_rows - 1));
        rowp[r] = (const __global float*)(W + idx * (size_t)row_bytes);
    }
    const __global float* xp[MAXTOK];
    for (int tt = 0; tt < ntok; ++tt) {
        xp[tt] = X + (size_t)GTOK[g * MAXTOK + tt] * (size_t)K;
    }

    float acc[ROWS][MAXTOK];
    for (int r = 0; r < ROWS; ++r) {
        for (int tt = 0; tt < MAXTOK; ++tt) acc[r][tt] = 0.0f;
    }

    const int ngroups = K >> 3;
    for (int gi = lid; gi < ngroups; gi += NT) {
        const int k0 = gi << 3;
        for (int tt = 0; tt < ntok; ++tt) {
            const __global float* xt = xp[tt];
            const float x0 = xt[k0 + 0], x1 = xt[k0 + 1], x2 = xt[k0 + 2], x3 = xt[k0 + 3];
            const float x4 = xt[k0 + 4], x5 = xt[k0 + 5], x6 = xt[k0 + 6], x7 = xt[k0 + 7];
            for (int r = 0; r < ROWS; ++r) {
                const __global float* w = rowp[r] + k0;
                acc[r][tt] += w[0] * x0 + w[1] * x1 + w[2] * x2 + w[3] * x3 +
                              w[4] * x4 + w[5] * x5 + w[6] * x6 + w[7] * x7;
            }
        }
    }

    for (int r = 0; r < ROWS; ++r) {
        for (int tt = 0; tt < ntok; ++tt) red[tt][lid] = acc[r][tt];
        barrier(CLK_LOCAL_MEM_FENCE);
        const int rr = rbase + r;
        if (rr < n_rows) {
            // групп токенов может быть больше NT: идём чанками по NT, иначе
            // результаты токенов >= NT молча терялись (баг батча > 32).
            for (int t0 = 0; t0 < ntok; t0 += NT) {
                const int tt = t0 + lid;
                if (tt < ntok) {
                    float s = 0.0f;
                    for (int i = 0; i < NT; ++i) s += red[tt][i];
                    const int p = GPAIR[g * MAXTOK + tt];
                    Y[(size_t)p * (size_t)out_rows + (size_t)(row0 + rr)] = s;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// ---- Декод (t == 1): одна work-item на (группа, строка), 8 аккумуляторов,
// без барьеров и локальной редукции. Форма бенча 14.12 (iq3_row8a):
// 0,594-0,686 мс/МБ на всех GPU; включается INKLING_MOE_ROW=1.
__kernel void iq3s_experts_row_dev(__global const ulong* IQ3S_GRID,
                                   __global const uchar* W,
                                   __global const int* E2S,
                                   __global const int* GEXP, __global const int* GTOK,
                                   __global const int* GPAIR, __global const int* GN,
                                   __global const float* X, __global float* Y,
                                   const int out_rows, const int K, const int bpr,
                                   const int row0, const int n_rows, const long row_bytes,
                                   const int n_groups)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_groups * n_rows) return;
    const int g = gid / n_rows;
    const int rr = gid - g * n_rows;
    const int e = GEXP[g];
    const int es = (E2S != 0) ? E2S[e] : e;
    const int tt = GTOK[g * MAXTOK];
    const __global float* xp = X + (size_t)tt * (size_t)K;
    const __global uchar* rp = W + ((size_t)es * (size_t)out_rows +
                                    (size_t)(row0 + rr)) * (size_t)row_bytes;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int b = 0; b < bpr; ++b) {
        const __global uchar* blk = rp + b * 110;
        const float d = f16f_e((uint)blk[0] | ((uint)blk[1] << 8));
        const __global uchar* qs = blk + 2;
        const __global uchar* qh = blk + 66;
        const __global uchar* sg = blk + 74;
        const __global uchar* sc = blk + 106;
        const int pb = b << 8;
        for (int g64 = 0; g64 < 4; ++g64) {
            const float sc0 = 1.0f + 2.0f * (float)(sc[g64] & 0xF);
            const float sc1 = 1.0f + 2.0f * (float)(sc[g64] >> 4);
            for (int hf = 0; hf < 2; ++hf) {
                const float db = d * (hf ? sc1 : sc0);
                const uint hqv = (uint)qh[2 * g64 + hf];
                for (int l = 0; l < 4; ++l) {
                    const uint i0 = (uint)qs[g64 * 16 + hf * 8 + 2 * l];
                    const uint i1 = (uint)qs[g64 * 16 + hf * 8 + 2 * l + 1];
                    const ulong g0 = IQ3S_GRID[i0 | ((hqv << (8 - 2 * l)) & 256u)];
                    const ulong g1 = IQ3S_GRID[i1 | ((hqv << (7 - 2 * l)) & 256u)];
                    const uint s = (uint)sg[g64 * 8 + hf * 4 + l];
                    const int base = pb + g64 * 64 + hf * 32 + l * 8;
                    a0 += db * (float)((g0      ) & 0xFFu) * (((s    ) & 1u) ? -1.0f : 1.0f) * xp[base + 0];
                    a1 += db * (float)((g0 >>  8) & 0xFFu) * (((s >> 1) & 1u) ? -1.0f : 1.0f) * xp[base + 1];
                    a2 += db * (float)((g0 >> 16) & 0xFFu) * (((s >> 2) & 1u) ? -1.0f : 1.0f) * xp[base + 2];
                    a3 += db * (float)((g0 >> 24) & 0xFFu) * (((s >> 3) & 1u) ? -1.0f : 1.0f) * xp[base + 3];
                    a4 += db * (float)((g1      ) & 0xFFu) * (((s >> 4) & 1u) ? -1.0f : 1.0f) * xp[base + 4];
                    a5 += db * (float)((g1 >>  8) & 0xFFu) * (((s >> 5) & 1u) ? -1.0f : 1.0f) * xp[base + 5];
                    a6 += db * (float)((g1 >> 16) & 0xFFu) * (((s >> 6) & 1u) ? -1.0f : 1.0f) * xp[base + 6];
                    a7 += db * (float)((g1 >> 24) & 0xFFu) * (((s >> 7) & 1u) ? -1.0f : 1.0f) * xp[base + 7];
                }
            }
        }
    }
    const int p = GPAIR[g * MAXTOK];
    Y[(size_t)p * (size_t)out_rows + (size_t)(row0 + rr)] =
        ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}

__kernel void iq4nl_experts_row_dev(__global const float* KVTAB,
                                    __global const uchar* W,
                                    __global const int* E2S,
                                    __global const int* GEXP, __global const int* GTOK,
                                    __global const int* GPAIR, __global const int* GN,
                                    __global const float* X, __global float* Y,
                                    const int out_rows, const int K, const int bpr,
                                    const int row0, const int n_rows, const long row_bytes,
                                    const int n_groups)
{
    const int gid = (int)get_global_id(0);
    if (gid >= n_groups * n_rows) return;
    const int g = gid / n_rows;
    const int rr = gid - g * n_rows;
    const int e = GEXP[g];
    const int es = (E2S != 0) ? E2S[e] : e;
    const int tt = GTOK[g * MAXTOK];
    const __global float* xp = X + (size_t)tt * (size_t)K;
    const __global uchar* rp = W + ((size_t)es * (size_t)out_rows +
                                    (size_t)(row0 + rr)) * (size_t)row_bytes;
    const int ngroups = bpr * 4;   // по 8 весов в группе
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
    for (int gi = 0; gi < ngroups; ++gi) {
        const int k0 = gi << 3;
        const int blk = k0 >> 5;
        const int j0 = k0 & 31;
        const int high = (j0 >= 16) ? 1 : 0;
        const int off = 2 + (j0 & 15);
        const __global uchar* b = rp + blk * 18;
        const float d = f16f_e((uint)b[0] | ((uint)b[1] << 8));
        const uchar8 bb = vload8(0, b + off);
        const uint8 b8 = (uint8)(bb.s0, bb.s1, bb.s2, bb.s3,
                                 bb.s4, bb.s5, bb.s6, bb.s7);
        const uint8 nib = high ? (b8 >> 4) : (b8 & 0xFu);
        a0 += d * IQ4NL_KVC[nib.s0] * xp[k0 + 0];
        a1 += d * IQ4NL_KVC[nib.s1] * xp[k0 + 1];
        a2 += d * IQ4NL_KVC[nib.s2] * xp[k0 + 2];
        a3 += d * IQ4NL_KVC[nib.s3] * xp[k0 + 3];
        a4 += d * IQ4NL_KVC[nib.s4] * xp[k0 + 4];
        a5 += d * IQ4NL_KVC[nib.s5] * xp[k0 + 5];
        a6 += d * IQ4NL_KVC[nib.s6] * xp[k0 + 6];
        a7 += d * IQ4NL_KVC[nib.s7] * xp[k0 + 7];
    }
    const int p = GPAIR[g * MAXTOK];
    Y[(size_t)p * (size_t)out_rows + (size_t)(row0 + rr)] =
        ((a0 + a1) + (a2 + a3)) + ((a4 + a5) + (a6 + a7));
}
"#;

/// Запуск fused MoE по буферам VRAM: `w` — упакованные веса `[E·out_rows, K]`
/// (`fmt`: 3 = IQ3_S, 2 = IQ4_NL), `x` — `[n_tok, K]`, `y` — `[n_pairs, out_rows]`.
/// `n_rows` — длина СРЕЗА СТРОК проекции `[row0, row0+n_rows)` (не число токенов:
/// токены берутся из плана групп).
#[allow(clippy::too_many_arguments)]
pub fn experts_gemm_dev(
    o: &Ocl,
    w: &OclTensor,
    // карта «эксперт → слот» дискового тира (`None` — полный буфер, identity)
    e2s: Option<&OclTensor>,
    x: &OclTensor,
    y: &OclTensor,
    plan: &super::iq3s::ExpertsPlan,
    out_rows: usize,
    k: usize,
    fmt: u32,
    row_bytes: usize,
    row0: usize,
    n_rows: usize,
    opts: &str,
) -> Result<(), String> {
    let (name, table): (&str, Option<&[f32]>) = match fmt {
        3 => ("iq3s_experts_gemm_dev", None),
        2 => ("iq4nl_experts_gemm_dev", Some(&IQ4NL_KV)),
        0 => ("f32_experts_gemm_dev", None),
        other => return Err(format!("experts_gemm_dev: формат {other} не поддержан")),
    };
    let bpr = match fmt {
        3 => k / 256, // блоков IQ3_S на строку
        2 => k / 32,  // блоков IQ4_NL на строку
        _ => k / 8,   // групп f32
    };
    if fmt == 2 && !k.is_multiple_of(32) {
        return Err(format!("IQ4_NL: K={k} не кратно 32"));
    }
    if fmt == 3 && !k.is_multiple_of(256) {
        return Err(format!("IQ3_S: K={k} не кратно 256"));
    }
    let mut nt = 32usize;
    let mut rows = 1usize;
    let mut rows_iq4: Option<usize> = None;
    for tok in opts.split_whitespace() {
        if let Some(v) = tok.strip_prefix("-DNT=") {
            nt = v.parse().map_err(|_| format!("плохой -DNT: {v}"))?;
        } else if let Some(v) = tok.strip_prefix("-DROWS_IQ4=") {
            rows_iq4 = Some(v.parse().map_err(|_| format!("плохой -DROWS_IQ4: {v}"))?);
        } else if let Some(v) = tok.strip_prefix("-DROWS=") {
            rows = v.parse().map_err(|_| format!("плохой -DROWS: {v}"))?;
        }
    }
    // MAXTOK задаём ЗДЕСЬ из плана: шаг GTOK/GPAIR в плане и размеры массивов
    // ядра обязаны совпадать всегда (иначе индекс уходит за буфер).
    // ROWS_BASE — числом: тело IQ4-ядра подменяет ROWS на ROWS_IQ4 и обязано
    // восстановить базовый шаг именно числом (макрос-«сохранение» самоссылается).
    let mut all_opts = format!("-DMAXTOK={}", plan.max_tok);
    if !opts.is_empty() {
        all_opts.push(' ');
        all_opts.push_str(opts);
    }
    let ov = super::opts_override();
    if !ov.is_empty() {
        if !all_opts.is_empty() {
            all_opts.push(' ');
        }
        all_opts.push_str(&ov);
        // опции замера меняют и размер work-group — запуск обязан их учесть
        for tok in ov.split_whitespace() {
            if let Some(v) = tok.strip_prefix("-DNT=") {
                nt = v.parse().map_err(|_| format!("плохой -DNT: {v}"))?;
            } else if let Some(v) = tok.strip_prefix("-DROWS_IQ4=") {
                rows_iq4 = Some(v.parse().map_err(|_| format!("плохой -DROWS_IQ4: {v}"))?);
            } else if let Some(v) = tok.strip_prefix("-DROWS=") {
                rows = v.parse().map_err(|_| format!("плохой -DROWS: {v}"))?;
            }
        }
    }
    // По умолчанию down-ядро идёт с тем же шагом строк, что и gate_up.
    let rows_iq4 = rows_iq4.unwrap_or(rows);
    // ROWS_BASE — числом (см. комментарий у макроса): тело IQ4-ядра подменяет
    // ROWS на ROWS_IQ4 и восстанавливает базовый шаг только числовой константой.
    all_opts.push_str(&format!(" -DROWS_BASE={rows} -DROWS_IQ4={rows_iq4}"));
    let prog = o.program_opts(SRC, &all_opts)?;
    #[cfg(test)]
    if std::env::var("INKLING_MOE_DBG").is_ok() {
        eprintln!(
            "MOE fmt={fmt} mt={} groups={} k={k} out_rows={out_rows} rb={row_bytes} opts=[{all_opts}]",
            plan.max_tok,
            plan.gexp.len()
        );
    }
    let gridb = if fmt == 3 {
        Some(o.buffer(IQ3S_GRID.as_slice(), false)?)
    } else {
        None
    };
    let tabb = match table {
        Some(t) => Some(o.buffer(t, false)?),
        None => None,
    };
    let gexpb = o.buffer(&plan.gexp, false)?;
    let gtokb = o.buffer(&plan.gtok, false)?;
    let gpairb = o.buffer(&plan.gpair, false)?;
    let gnb = o.buffer(&plan.gn, false)?;

    let sz = std::mem::size_of::<super::ClMem>();
    let (orows, kk, bpri) = (out_rows as i32, k as i32, bpr as i32);
    let (r0, nr) = (row0 as i32, n_rows as i32);
    let rb = row_bytes as i64;
    let mut args: Vec<(usize, *const c_void)> = Vec::new();
    if let Some(g) = &gridb {
        args.push((sz, g as *const _ as *const _));
    }
    if let Some(t) = &tabb {
        args.push((sz, t as *const _ as *const _));
    }
    args.push((sz, &w.buf as *const _ as *const _));
    let null_mem: super::ClMem = std::ptr::null_mut();
    match e2s {
        Some(t) => args.push((sz, &t.buf as *const _ as *const _)),
        None => args.push((sz, &null_mem as *const _ as *const _)),
    }
    args.push((sz, &gexpb as *const _ as *const _));
    args.push((sz, &gtokb as *const _ as *const _));
    args.push((sz, &gpairb as *const _ as *const _));
    args.push((sz, &gnb as *const _ as *const _));
    args.push((sz, &x.buf as *const _ as *const _));
    args.push((sz, &y.buf as *const _ as *const _));
    args.push((std::mem::size_of::<i32>(), &orows as *const _ as *const _));
    args.push((std::mem::size_of::<i32>(), &kk as *const _ as *const _));
    args.push((std::mem::size_of::<i32>(), &bpri as *const _ as *const _));
    args.push((std::mem::size_of::<i32>(), &r0 as *const _ as *const _));
    args.push((std::mem::size_of::<i32>(), &nr as *const _ as *const _));
    args.push((std::mem::size_of::<i64>(), &rb as *const _ as *const _));
    // одна work-group на каждые ROWS строк, по группе экспертов на сетку Y.
    // 08.12: у down-ядра (IQ4_NL) свой шаг строк — ROWS_IQ4.
    let rows_eff = if fmt == 2 { rows_iq4 } else { rows };
    let groups = plan.gexp.len();
    // Декод (все группы с одним токеном): плоская форма «work-item на
    // (группа, строка)» без барьеров — бенч 14.12: 0,59-0,69 мс/МБ против
    // 1,1-1,25 у группового на Adreno. Включается INKLING_MOE_ROW=1.
    let row_mode = std::env::var("INKLING_MOE_ROW")
        .map(|v| v != "0")
        .unwrap_or(false);
    let all_t1 = !plan.gn.is_empty() && plan.gn.iter().all(|&n| n <= 1);
    let res = if row_mode && all_t1 && (fmt == 2 || fmt == 3) && n_rows > 0 {
        let rname = if fmt == 3 {
            "iq3s_experts_row_dev"
        } else {
            "iq4nl_experts_row_dev"
        };
        let rkern = o.kernel(prog, rname)?;
        let ng = groups as i32;
        args.push((std::mem::size_of::<i32>(), &ng as *const _ as *const _));
        o.set_args(rkern, &args)?;
        let local = 64usize;
        let total = groups * n_rows;
        let global = total.div_ceil(local) * local;
        o.run(rkern, global, local)
    } else {
        let kern = o.kernel(prog, name)?;
        o.set_args(kern, &args)?;
        o.run2d(kern, (n_rows.div_ceil(rows_eff)) * nt, groups, &[nt, 1])
    };
    // вспомогательные буферы и объекты принадлежат только этому вызову:
    // clRelease* после enqueue безопасны (команды удерживают объекты).
    // ПРОГРАММА И ЯДРО НЕ ОСВОБОЖДАЮТСЯ: оба живут в кэшах `Ocl` и
    // переиспользуются следующими вызовами (иначе use-after-free → SIGSEGV).
    let (_rk, _rp, rm) = o.release_fns();
    unsafe {
        for b in [gexpb, gtokb, gpairb, gnb] {
            rm(b);
        }
        if let Some(b) = gridb {
            rm(b);
        }
        if let Some(b) = tabb {
            rm(b);
        }
    }
    res
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights_map::dequant_iq3_s;

    /// Дрейф-гард: литерал IQ4NL_KVC в SRC обязан совпадать с IQ4NL_KV.
    #[test]
    fn iq4nl_kv_const_matches_host() {
        let start = SRC.find("IQ4NL_KVC[16]").expect("таблица в SRC");
        let body = &SRC[start..(start + 400).min(SRC.len())];
        for v in IQ4NL_KV {
            let lit = format!("{v:.1}f");
            assert!(body.contains(&lit), "в SRC нет {lit}: {body}");
        }
    }

    /// Хостовый IQ4_NL — только для теста (боевой путь — ядро).
    fn iq4nl_host(row: &[u8]) -> Vec<f32> {
        fn half(hb: u16) -> f32 {
            let sign = ((hb & 0x8000) as u32) << 16;
            let ex = ((hb >> 10) & 0x1F) as u32;
            let mant = (hb & 0x3FF) as u32;
            let bits = if ex == 0 {
                sign | (mant << 13)
            } else if ex == 31 {
                sign | 0x7F80_0000 | (mant << 13)
            } else {
                sign | ((ex + 112) << 23) | (mant << 13)
            };
            f32::from_bits(bits)
        }
        let mut out = Vec::new();
        for blk in row.chunks_exact(18) {
            let d = half(u16::from_le_bytes([blk[0], blk[1]]));
            for j in 0..32usize {
                let byte = blk[2 + (j & 15)];
                let nib = if j < 16 { byte & 0xF } else { byte >> 4 };
                out.push(d * IQ4NL_KV[nib as usize]);
            }
        }
        out
    }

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

    /// Большой батч с перекошенными группами (как в боевом forward при
    /// t≈34: один эксперт собирает десятки токенов, MAXTOK уходит за 8).
    #[test]
    fn opencl_experts_dev_large_batch() {
        for (n_rows, top_k, e_total, out_rows) in
            [(34usize, 8usize, 20usize, 6usize), (79, 8, 128, 6)]
        {
            large_batch_case(n_rows, top_k, e_total, out_rows);
        }
    }

    fn large_batch_case(n_rows: usize, top_k: usize, e_total: usize, out_rows: usize) {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let k = 256usize;
        // первый слот всех токенов — эксперт 0 (группа из n_rows), остальные вразброс
        let mut ids: Vec<i32> = Vec::with_capacity(n_rows * top_k);
        for t in 0..n_rows {
            ids.push(0);
            for s in 1..top_k {
                ids.push((1 + (t * 7 + s * 3) % (e_total - 1)) as i32);
            }
        }
        let plan = super::super::iq3s::ExpertsPlan::from_ids(&ids, n_rows, top_k, n_rows + 1);
        assert_eq!(
            plan.gn[0] as usize, n_rows,
            "эксперт 0 должен собрать все токены"
        );
        let x = lcg(n_rows * k, 0x1234);
        let xb = o.upload_f32(&x).expect("x");
        let row_bytes = 110usize;
        let mut data = vec![0u8; e_total * out_rows * row_bytes];
        for (bi, blk) in data.chunks_exact_mut(110).enumerate() {
            blk[0] = 0x00;
            blk[1] = 0x24;
            let mut s = 0x9E37_79B9u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for b in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = (s >> 24) as u8;
            }
        }
        let wb = o.upload_bytes(&data).expect("w");
        let yb = o.alloc(plan.n_pairs * out_rows, 4).expect("y");
        experts_gemm_dev(
            &o, &wb, None, &xb, &yb, &plan, out_rows, k, 3, row_bytes, 0, out_rows, "",
        )
        .expect("experts_gemm_dev");
        let got = o.download_f32(&yb).expect("read y");
        let mut max = 0f32;
        for p in 0..plan.n_pairs {
            let e = ids[p] as usize;
            let t = p / top_k;
            for r in 0..out_rows {
                let off = (e * out_rows + r) * row_bytes;
                let w = dequant_iq3_s(&data[off..off + row_bytes]);
                let want: f32 = (0..k).map(|i| w[i] * x[t * k + i]).sum();
                max = max.max((got[p * out_rows + r] - want).abs());
            }
        }
        eprintln!(
            "large batch ({n_rows} токенов, mt={}): max|Δ|={max:.3e}",
            plan.max_tok
        );
        assert!(max < 1e-3, "large batch {n_rows}: {max}");
    }

    /// Карта слотов (дисковый тир) действительно используется: веса лежат в
    /// порядке СЛОТОВ, `e2s[e]` переводит эксперта в его слот — результат
    /// обязан совпасть с канонической раскладкой.
    #[test]
    fn opencl_experts_dev_honours_slot_map() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (n_rows, top_k, e_total, out_rows, k) = (3usize, 2usize, 5usize, 4usize, 256usize);
        let ids: Vec<i32> = vec![0, 3, 4, 1, 2, 2];
        let plan = super::super::iq3s::ExpertsPlan::from_ids(&ids, n_rows, top_k, 8);
        let x = lcg(n_rows * k, 0x99AB);
        let xb = o.upload_f32(&x).expect("x");
        let rb = 110usize;
        let mut canon = vec![0u8; e_total * out_rows * rb];
        for (bi, blk) in canon.chunks_exact_mut(rb).enumerate() {
            blk[0] = 0x00;
            blk[1] = 0x24;
            let mut s = 0x9E37_79B9u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for b in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = (s >> 24) as u8;
            }
        }
        // e2s: эксперт → слот (перестановка), буфер слотов = инверсия
        let e2s_host: Vec<i32> = vec![2, 4, 0, 3, 1];
        let mut slots = vec![0u8; canon.len()];
        for e in 0..e_total {
            let dst = e2s_host[e] as usize;
            let src = e * out_rows * rb;
            slots[dst * out_rows * rb..(dst + 1) * out_rows * rb]
                .copy_from_slice(&canon[src..src + out_rows * rb]);
        }
        let run = |data: &[u8], e2s: Option<&[i32]>| -> Vec<f32> {
            let wb = o.upload_bytes(data).expect("w");
            // карта — i32: грузим байтами (тензоров i32 в бэкенде нет)
            let mapb = e2s.map(|m| {
                let b: &[u8] =
                    unsafe { std::slice::from_raw_parts(m.as_ptr() as *const u8, m.len() * 4) };
                o.upload_bytes(b).expect("e2s")
            });
            let yb = o.alloc(plan.n_pairs * out_rows, 4).expect("y");
            experts_gemm_dev(
                &o,
                &wb,
                mapb.as_ref(),
                &xb,
                &yb,
                &plan,
                out_rows,
                k,
                3,
                rb,
                0,
                out_rows,
                "",
            )
            .expect("experts_gemm_dev");
            o.download_f32(&yb).expect("read y")
        };
        let a = run(&canon, None);
        let b = run(&slots, Some(&e2s_host));
        let max = a
            .iter()
            .zip(&b)
            .map(|(x, y)| (x - y).abs())
            .fold(0f32, f32::max);
        eprintln!("карта слотов: max|Δ| vs канон = {max:.3e}");
        assert!(max < 1e-6, "slot map: {max}");
    }

    /// Один и тот же план/вход, оба формата: сверяем с хостовым деквантом
    /// того же буфера байт.
    #[test]
    fn opencl_experts_dev_matches_host_dequant() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (n_rows, top_k, e_total) = (3usize, 2usize, 5usize);
        let (k, out_rows) = (256usize, 4usize); // K=256: 1 блок IQ3_S / 8 блоков IQ4_NL
        let ids: Vec<i32> = vec![0, 3, 4, 1, 2, 2];
        let plan = super::super::iq3s::ExpertsPlan::from_ids(&ids, n_rows, top_k, 8);
        let x = lcg(n_rows * k, 0x77);
        let xb = o.upload_f32(&x).expect("x");

        for fmt in [3u32, 2u32] {
            let row_bytes = if fmt == 3 { 110 } else { (k / 32) * 18 };
            let nbytes = e_total * out_rows * row_bytes;
            let mut data = vec![0u8; nbytes];
            // валидные блоки: d = 2^-6, случайные payload-байты (0.5..1.5 не нужно)
            let blk_bytes = if fmt == 3 { 110 } else { 18 };
            for (bi, blk) in data.chunks_exact_mut(blk_bytes).enumerate() {
                blk[0] = 0x00;
                blk[1] = 0x24;
                // свой seed на блок: строки/эксперты должны различаться
                let mut s = 0x9E37_79B9u64 ^ ((bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
                for b in blk[2..].iter_mut() {
                    s ^= s << 13;
                    s ^= s >> 7;
                    s ^= s << 17;
                    *b = (s >> 24) as u8;
                }
            }
            let wb = o.upload_bytes(&data).expect("w");
            let yb = o.alloc(plan.n_pairs * out_rows, 4).expect("y");
            experts_gemm_dev(
                &o, &wb, None, &xb, &yb, &plan, out_rows, k, fmt, row_bytes, 0, out_rows, "",
            )
            .expect("experts_gemm_dev");
            let got = o.download_f32(&yb).expect("read y");

            let mut want = vec![0f32; plan.n_pairs * out_rows];
            for p in 0..plan.n_pairs {
                let e = ids[p] as usize;
                for r in 0..out_rows {
                    let off = (e * out_rows + r) * row_bytes;
                    let row = &data[off..off + row_bytes];
                    let w: Vec<f32> = if fmt == 3 {
                        dequant_iq3_s(row)
                    } else {
                        iq4nl_host(row)
                    };
                    let t = p / top_k; // per_slot=false: строка общая на токен
                    want[p * out_rows + r] = (0..k).map(|i| w[i] * x[t * k + i]).sum();
                }
            }
            let mut max = 0f32;
            for (a, b) in got.iter().zip(&want) {
                max = max.max((a - b).abs());
            }
            eprintln!(
                "experts fmt={fmt}: max|Δ|={max:.3e} got[0..4]={:?} want[0..4]={:?}",
                &got[..4],
                &want[..4]
            );
            assert!(max < 1e-3, "fmt={fmt}: {max}");
        }
    }
}
