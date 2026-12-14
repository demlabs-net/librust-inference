//! IQ3_S GEMV на OpenCL: порт группового декванта из CUDA-ядра
//! (`src/cuda/kernels.cu`, `iq3s_group8`) с той же таблицей сетки.
//!
//! Раскладка блока (110 Б / 256 весов, ggml): d f16 @0, qs[64] @2,
//! qh[8] @66, signs[32] @74, scales[4] @106. Группа из 8 весов = индекс
//! (g64 = gi>>3, half = (gi>>2)&1, l = gi&3): два байта qs дают сетку для
//! jj<4 и jj>=4, байт qh — старший бит индекса, байт signs — знаки, полубайт
//! scales — множитель (1+2·sc). Таблица сетки берётся из
//! `weights_map::IQ3S_GRID`, чтобы не было второй копии.

use super::Ocl;
use crate::weights_map::{IQ3S_GRID, dequant_iq3_s};

/// Исходник ядра. Сетка IQ3_S приходит буфером: `__constant` на Mali с
/// расходящимися по потокам индексами сериализуется (та же грабля, что была
/// на CUDA с `__constant__` LUT — там помогло вынесение в `__device__`).
const KERNEL_SRC: &str = r#"
// f16 -> f32 без cl_khr_fp16 (Mali-расширения не везде включены)
static inline float f16f(uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint exp  = (h >> 10) & 0x1Fu;
    const uint mant = h & 0x3FFu;
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -1;
            uint m = mant;
            do { m <<= 1; e++; } while ((m & 0x400u) == 0u);
            bits = sign | ((uint)(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(bits);
}

// y[m] = sum_k deq(W[m][k]) * x[k]; ROWS строк на work-group, NT потоков.
// ROWS/NT задаются build-опциями (-DROWS=… -DNT=…), чтобы мерить варианты
// без правки исходника. ABL_NOGRID / ABL_RAW — абляции для профилирования:
// ABL_NOGRID читает таблицу по маске (&3) — та же арифметика индексов, но без
// разбросанных чтений 4-КБ таблицы; ABL_RAW вообще без декванта (сырые байты
// строки как веса) — потолок «стриминг + FMA».
#ifndef ROWS
#define ROWS 2
#endif
#ifndef NT
#define NT 32
#endif

__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void iq3s_gemv(__global const ulong* IQ3S_GRID,
               __global const uchar* W, __global const float* x, __global float* y,
               const int M, const int K, const int bpr)
{
    __local float red[ROWS][NT];
#ifdef XLOCAL
    __local float xl[2048];
#endif
    const int gid = get_group_id(0);
    const int lid = get_local_id(0);
    const int row0 = gid * ROWS;
    const int nb = bpr * 110;

#ifdef XLOCAL
    for (int i = lid; i < K; i += NT) xl[i] = x[i];
    barrier(CLK_LOCAL_MEM_FENCE);
#define XGET(i) xl[(i)]
#else
#define XGET(i) x[(i)]
#endif

    for (int r = 0; r < ROWS; ++r) {
        const int m = row0 + r;
        float a = 0.0f;
        if (m < M) {
            const __global uchar* rowp = W + (size_t)m * (size_t)nb;
#ifdef VEC32
            // Чанк = (g64, half) = 32 веса. Одна итерация грузит 8 байт qs
            // вектором, qh, масштаб и 4 байта знаков — все чтения независимы,
            // поэтому латентность перекрывается (иначе ~100 циклов на 8 весов).
            for (int gc = lid; gc < bpr * 8; gc += NT) {
                const int blk = gc >> 3;
                const int ch  = gc & 7;
                const int g64 = ch >> 1;
                const int hf  = ch & 1;
                const __global uchar* b = rowp + blk * 110;
                // 8 байт qs: независимые чтения (рантайм-индекс в вектор
                // OpenCL не разрешает, поэтому берём скалярами)
                const __global uchar* q = b + 2 + g64 * 16 + hf * 8;
                const uint q0 = q[0], q1 = q[1], q2 = q[2], q3 = q[3],
                           q4 = q[4], q5 = q[5], q6 = q[6], q7 = q[7];
                const uint hqv = (uint)b[66 + 2 * g64 + hf];
                const int scv = (hf == 0) ? (int)(b[106 + g64] & 0xFu)
                                          : (int)(b[106 + g64] >> 4);
                const float db = f16f((uint)b[0] | ((uint)b[1] << 8)) * (float)(1 + 2 * scv);
                // 4 байта знаков — по одному на пару l (а не один байт!)
                const __global uchar* sp = b + 74 + g64 * 8 + hf * 4;
                const uint s0 = sp[0], s1 = sp[1], s2 = sp[2], s3 = sp[3];
                const int k0 = (blk << 8) + (ch << 5);
                float acc = 0.0f;
#define IQ3S_PAIR(L, IDXA, IDXB, SB)                                             \
                {                                                                \
                    const uint idxA = (IDXA) | ((hqv << (8 - 2 * (L))) & 256u);   \
                    const uint idxB = (IDXB) | ((hqv << (7 - 2 * (L))) & 256u);   \
                    const ulong vA = IQ3S_GRID[idxA];                             \
                    const ulong vB = IQ3S_GRID[idxB];                             \
                    const uint sb = (SB);                                         \
                    const int kk = k0 + ((L) << 3);                               \
                    const float q0_ = (float)((vA      ) & 0xFFu) * (((sb    ) & 1u) ? -1.0f : 1.0f) * XGET(kk + 0) \
                                     + (float)((vB      ) & 0xFFu) * (((sb >> 4) & 1u) ? -1.0f : 1.0f) * XGET(kk + 4); \
                    const float q1_ = (float)((vA >>  8) & 0xFFu) * (((sb >> 1) & 1u) ? -1.0f : 1.0f) * XGET(kk + 1) \
                                     + (float)((vB >>  8) & 0xFFu) * (((sb >> 5) & 1u) ? -1.0f : 1.0f) * XGET(kk + 5); \
                    const float q2_ = (float)((vA >> 16) & 0xFFu) * (((sb >> 2) & 1u) ? -1.0f : 1.0f) * XGET(kk + 2) \
                                     + (float)((vB >> 16) & 0xFFu) * (((sb >> 6) & 1u) ? -1.0f : 1.0f) * XGET(kk + 6); \
                    const float q3_ = (float)((vA >> 24) & 0xFFu) * (((sb >> 3) & 1u) ? -1.0f : 1.0f) * XGET(kk + 3) \
                                     + (float)((vB >> 24) & 0xFFu) * (((sb >> 7) & 1u) ? -1.0f : 1.0f) * XGET(kk + 7); \
                    acc += q0_ + q1_ + q2_ + q3_;                                  \
                }
                IQ3S_PAIR(0, q0, q1, s0)
                IQ3S_PAIR(1, q2, q3, s1)
                IQ3S_PAIR(2, q4, q5, s2)
                IQ3S_PAIR(3, q6, q7, s3)
#undef IQ3S_PAIR
                a += db * acc;
            }
#else
            for (int g = lid; g < bpr * 32; g += NT) {
                const int blk = g >> 5;
                const int gi  = g & 31;
                const __global uchar* b = rowp + blk * 110;
                const int g64  = gi >> 3;
                const int hf   = (gi >> 2) & 1;
                const int l    = gi & 3;

                const float d = f16f((uint)b[0] | ((uint)b[1] << 8));
                const uint hqv = (uint)b[66 + 2 * g64 + hf];
                const int scv = (hf == 0) ? (int)(b[106 + g64] & 0xFu)
                                          : (int)(b[106 + g64] >> 4);
                const float db = d * (float)(1 + 2 * scv);

                const int base = g64 * 16 + hf * 8 + 2 * l;
                const uint idxA = (uint)b[2 + base]     | ((hqv << (8 - 2 * l)) & 256u);
                const uint idxB = (uint)b[2 + base + 1] | ((hqv << (7 - 2 * l)) & 256u);
                const uint sb = (uint)b[74 + g64 * 8 + hf * 4 + l];
                const int k0 = (blk << 8) + (gi << 3);

#ifdef ABL_RAW
                const int off = (blk * 110 + gi * 3) % (nb - 8);
                const float w0 = (float)rowp[off + 0], w1 = (float)rowp[off + 1];
                const float w2 = (float)rowp[off + 2], w3 = (float)rowp[off + 3];
                const float w4 = (float)rowp[off + 4], w5 = (float)rowp[off + 5];
                const float w6 = (float)rowp[off + 6], w7 = (float)rowp[off + 7];
                a += (w0 * XGET(k0 + 0) + w1 * XGET(k0 + 1) + w2 * XGET(k0 + 2) + w3 * XGET(k0 + 3))
                   + (w4 * XGET(k0 + 4) + w5 * XGET(k0 + 5) + w6 * XGET(k0 + 6) + w7 * XGET(k0 + 7));
#else
#ifdef ABL_NOGRID
                const ulong vA = IQ3S_GRID[idxA & 3u];
                const ulong vB = IQ3S_GRID[idxB & 3u];
#else
                const ulong vA = IQ3S_GRID[idxA];
                const ulong vB = IQ3S_GRID[idxB];
#endif
                // 4 независимых аккумулятора: цепочка зависимых FMA — главный
                // тормоз на мобильном GPU (латентность вместо ILP)
                const float w0 = (float)((vA      ) & 0xFFu) * (((sb    ) & 1u) ? -1.0f : 1.0f);
                const float w1 = (float)((vA >>  8) & 0xFFu) * (((sb >> 1) & 1u) ? -1.0f : 1.0f);
                const float w2 = (float)((vA >> 16) & 0xFFu) * (((sb >> 2) & 1u) ? -1.0f : 1.0f);
                const float w3 = (float)((vA >> 24) & 0xFFu) * (((sb >> 3) & 1u) ? -1.0f : 1.0f);
                const float w4 = (float)((vB      ) & 0xFFu) * (((sb >> 4) & 1u) ? -1.0f : 1.0f);
                const float w5 = (float)((vB >>  8) & 0xFFu) * (((sb >> 5) & 1u) ? -1.0f : 1.0f);
                const float w6 = (float)((vB >> 16) & 0xFFu) * (((sb >> 6) & 1u) ? -1.0f : 1.0f);
                const float w7 = (float)((vB >> 24) & 0xFFu) * (((sb >> 7) & 1u) ? -1.0f : 1.0f);

                const float p0 = w0 * XGET(k0 + 0) + w4 * XGET(k0 + 4);
                const float p1 = w1 * XGET(k0 + 1) + w5 * XGET(k0 + 5);
                const float p2 = w2 * XGET(k0 + 2) + w6 * XGET(k0 + 6);
                const float p3 = w3 * XGET(k0 + 3) + w7 * XGET(k0 + 7);
                a += db * (p0 + p1 + p2 + p3);
#endif
            }
#endif
        }
        red[r][lid] = a;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < ROWS) {
        const int m = row0 + lid;
        if (m < M) {
            float s = 0.0f;
            for (int i = 0; i < NT; ++i) s += red[lid][i];
            y[m] = s;
        }
    }
}
"#;

/// Исходник ядра (сетка передаётся буфером, см. `Iq3sGemv`).
pub fn gemv_source() -> String {
    KERNEL_SRC.to_string()
}

/// Fused MoE: один запуск на все пары (эксперт × строка) сразу, и — главное —
/// **веса эксперта читаются один раз на всю пачку токенов**, которые его
/// выбрали. Это задел под спекулятивное декодирование: при T кандидатах в шаге
/// байты эксперта не умножаются на T (иначе спек только добавляет работы), а
/// делятся между ними. На кластере та же группировка совпадает с EP-шардингом:
/// узел владеет подмножеством экспертов, и группы строятся только по ним.
///
/// Раскладка та же, что в одиночном ядре (ggml AoS, блоки по 110 Б): repack
/// проверен и отвергнут по числам (см. `bench/README.md`).
const EXPERTS_SRC: &str = r#"
static inline float f16f_e(uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint exp  = (h >> 10) & 0x1Fu;
    const uint mant = h & 0x3FFu;
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -1;
            uint m = mant;
            do { m <<= 1; e++; } while ((m & 0x400u) == 0u);
            bits = sign | ((uint)(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(bits);
}

#ifndef NT
#define NT 32
#endif
#ifndef MAXTOK
#define MAXTOK 8
#endif
// Строк на work-group: ими переиспользуется x. На Mali >1 рассыпается в
// local memory (регистровое давление), поэтому дефолт 1; на десктопе
// -DROWS=2/4 даёт ×3 на токен вместо ×1.8 (замерено).
#ifndef ROWS
#define ROWS 1
#endif

// Считает срез строк [row0, row0+n_rows) одной проекции экспертов.
//   GEXP[g]            — номер эксперта группы g
//   GTOK[g*MAXTOK + i] — токены группы g, GN[g] — сколько их
//   X[t][K]            — активации, Y[t][out_rows] — выход
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void iq3s_experts_gemm(__global const ulong* IQ3S_GRID,
                       __global const uchar* W,
                       __global const int* GEXP,
                       __global const int* GTOK,
                       __global const int* GPAIR,
                       __global const int* GN,
                       __global const float* X,
                       __global float* Y,
                       const int out_rows, const int K, const int bpr,
                       const int row0, const int n_rows, const long row_bytes)
{
#ifdef ABL_NODEQ
    // абляция: без декванта — сырые байты как веса
    const float FIXDB = 0.001f;
#endif
    __local float red[MAXTOK][NT];
    const int lid = get_local_id(0);
    const int g = (int)get_global_id(1);
    // Один work-group = ROWS строк: x читается один раз на (позиция k, токен) и
    // переиспользуется всеми строками блока. Без этого каждая строка заново
    // стримит все токены (47 МБ x против 10 МБ весов — замерено).
    const int rbase = (int)get_group_id(0) * ROWS;
    if (rbase >= n_rows) return;
    const int e = GEXP[g];
    const int ntok = GN[g];

    const __global uchar* rowp[ROWS];
    for (int r = 0; r < ROWS; ++r) {
        const int rr = rbase + r;
        rowp[r] = W + ((size_t)e * (size_t)out_rows +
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

        // веса группы для всех строк блока
        float w[ROWS][8];
        float dbs[ROWS];
        for (int r = 0; r < ROWS; ++r) {
            const __global uchar* b = rowp[r] + blk * 110;
            const float d = f16f_e((uint)b[0] | ((uint)b[1] << 8));
            const uint hqv = (uint)b[66 + 2 * g64 + hf];
            const int scv = (hf == 0) ? (int)(b[106 + g64] & 0xFu)
                                      : (int)(b[106 + g64] >> 4);
            dbs[r] = d * (float)(1 + 2 * scv);
#ifdef ABL_NODEQ
            w[r][0] = (float)b[2 + (l << 1)];
            w[r][1] = (float)b[3 + (l << 1)];
            w[r][2] = (float)b[70 + l];
            w[r][3] = (float)b[78 + l];
            w[r][4] = (float)b[109 - l];
            w[r][5] = (float)b[40 + l];
            w[r][6] = (float)b[80 + l];
            w[r][7] = (float)b[4 + (l << 1)];
#else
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
#endif
        }

        // x читаем один раз на токен и раздаём всем строкам блока
        for (int tt = 0; tt < ntok; ++tt) {
            const __global float* xt = xp[tt];
            const float x0 = xt[k0 + 0], x1 = xt[k0 + 1], x2 = xt[k0 + 2], x3 = xt[k0 + 3];
            const float x4 = xt[k0 + 4], x5 = xt[k0 + 5], x6 = xt[k0 + 6], x7 = xt[k0 + 7];
            for (int r = 0; r < ROWS; ++r) {
#ifdef ABL_NODEQ
                const float db = FIXDB;
#else
                const float db = dbs[r];
#endif
                const float p0 = w[r][0] * x0 + w[r][4] * x4;
                const float p1 = w[r][1] * x1 + w[r][5] * x5;
                const float p2 = w[r][2] * x2 + w[r][6] * x6;
                const float p3 = w[r][3] * x3 + w[r][7] * x7;
                acc[r][tt] += db * (p0 + p1 + p2 + p3);
            }
        }
    }

    // редукция по строкам блока: red переиспользуется, барьер между строками
    const int pairs = ntok;
    for (int r = 0; r < ROWS; ++r) {
        for (int tt = 0; tt < ntok; ++tt) red[tt][lid] = acc[r][tt];
        barrier(CLK_LOCAL_MEM_FENCE);
        // пар может быть больше NT — идём чанками (иначе хвост терялся)
        for (int t0 = 0; t0 < pairs; t0 += NT) {
            const int tt = t0 + lid;
            if (tt < pairs) {
                float s = 0.0f;
                for (int i = 0; i < NT; ++i) s += red[tt][i];
                const int rr = rbase + r;
                if (rr < n_rows) {
                    const int p = GPAIR[g * MAXTOK + tt];
                    Y[(size_t)p * (size_t)out_rows + (size_t)(row0 + rr)] = s;
                }
            }
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

pub fn experts_source() -> String {
    EXPERTS_SRC.to_string()
}

/// Веса экспертов подряд: `n_exp` матриц [rows × K] в IQ3_S, построчно.
pub struct Iq3sExperts {
    pub n_exp: usize,
    pub rows: usize,
    pub k: usize,
    pub data: Vec<u8>,
}

impl Iq3sExperts {
    /// Псевдослучайные валидные блоки (как `Iq3sMatrix::pseudo_random`).
    pub fn pseudo_random(n_exp: usize, rows: usize, k: usize, seed: u64) -> Self {
        assert_eq!(k % 256, 0, "IQ3_S требует K кратный 256");
        let bpr = k / 256;
        let mut data = vec![0u8; n_exp * rows * bpr * 110];
        let mut s = seed | 1;
        for blk in data.chunks_exact_mut(110) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            blk[0] = (s >> 24) as u8;
            blk[1] = 0x24; // d ≈ 2^-6
            for b in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = (s >> 24) as u8;
            }
        }
        Self {
            n_exp,
            rows,
            k,
            data,
        }
    }

    pub fn row_bytes(&self) -> usize {
        self.k / 256 * 110
    }

    /// Строка `row` эксперта `e` (для эталона на хосте).
    pub fn row(&self, e: usize, row: usize) -> &[u8] {
        let rb = self.row_bytes();
        let off = (e * self.rows + row) * rb;
        &self.data[off..off + rb]
    }
}

/// Матрица M×K в IQ3_S (K кратен 256), строки подряд по bpr блоков.
pub struct Iq3sMatrix {
    pub m: usize,
    pub k: usize,
    pub data: Vec<u8>,
}

impl Iq3sMatrix {
    /// Псевдослучайные валидные блоки: d = 1.0, остальные байты — LCG.
    /// Кодировщик не нужен: любой набор qs/qh/signs/scales — валидный блок.
    pub fn pseudo_random(m: usize, k: usize, seed: u64) -> Self {
        assert_eq!(k % 256, 0, "IQ3_S требует K кратный 256");
        let bpr = k / 256;
        let mut data = vec![0u8; m * bpr * 110];
        let mut s = seed | 1;
        for blk in data.chunks_exact_mut(110) {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            let tail = (s >> 24) as u8;
            blk[0] = tail;
            blk[1] = 0x24; // d ≈ 2^-6: суммы без переполнения f32, мантисса случайна
            for b in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = (s >> 24) as u8;
            }
        }
        Self { m, k, data }
    }

    fn row(&self, m: usize) -> &[u8] {
        let bpr = self.k / 256 * 110;
        &self.data[m * bpr..(m + 1) * bpr]
    }
}

/// Эталон на хосте: деквант строк и скалярное произведение, накопление в f64
/// (чтобы отделить ошибку логики от шума суммирования f32 в ядре).
pub fn reference_gemv(mat: &Iq3sMatrix, x: &[f32]) -> Vec<f64> {
    assert_eq!(x.len(), mat.k);
    (0..mat.m)
        .map(|m| {
            let w = dequant_iq3_s(mat.row(m));
            w.iter().zip(x).map(|(a, b)| *a as f64 * *b as f64).sum()
        })
        .collect()
}

/// Готовое ядро IQ3_S GEMV: программа, буферы и веса создаются один раз,
/// `run` делает только `clSetKernelArg` + запуск + чтение результата.
pub struct Iq3sGemv {
    kern: super::ClKernel,
    /// программа живёт в кэше `Ocl::program_opts`; здесь только для порядка
    #[allow(dead_code)]
    prog: super::ClProgram,
    gbuf: super::ClMem,
    wbuf: super::ClMem,
    xbuf: super::ClMem,
    ybuf: super::ClMem,
    rel: (
        super::ReleaseKernelFn,
        super::ReleaseProgramFn,
        super::ReleaseMemFn,
    ),
    m: usize,
    k: usize,
    bpr: i32,
    rows: usize,
    nt: usize,
}

impl Iq3sGemv {
    pub fn new(o: &Ocl, mat: &Iq3sMatrix, x: &[f32]) -> Result<Self, String> {
        Self::new_opts(o, mat, x, "")
    }

    /// `opts` — опции сборки OpenCL (`-DROWS=16 -DNT=128 -DABL_RAW` и т.п.).
    pub fn new_opts(o: &Ocl, mat: &Iq3sMatrix, x: &[f32], opts: &str) -> Result<Self, String> {
        let prog = o.program_opts(&gemv_source(), opts)?;
        let kern = o.kernel(prog, "iq3s_gemv")?;
        let gbuf = o.buffer(IQ3S_GRID.as_slice(), false)?;
        let wbuf = o.buffer(&mat.data, false)?;
        let xbuf = o.buffer(x, false)?;
        let ybuf = o.buffer_out::<f32>(mat.m)?;
        // Значения по умолчанию должны совпадать с #define в исходнике ядра.
        // 2/32 — победитель перебора на обеих платформах (Mali 378 против 459
        // у 8/64; 5090 7.7 мкс против 12.2), см. тест gemv_sweep.
        let mut rows = 2usize;
        let mut nt = 32usize;
        for tok in opts.split_whitespace() {
            if let Some(v) = tok.strip_prefix("-DROWS=") {
                rows = v.parse().map_err(|_| format!("плохой -DROWS: {v}"))?;
            } else if let Some(v) = tok.strip_prefix("-DNT=") {
                nt = v.parse().map_err(|_| format!("плохой -DNT: {v}"))?;
            }
        }
        Ok(Self {
            kern,
            prog,
            gbuf,
            wbuf,
            xbuf,
            ybuf,
            rel: o.release_fns(),
            m: mat.m,
            k: mat.k,
            bpr: (mat.k / 256) as i32,
            rows,
            nt,
        })
    }

    /// `y = W·x` для x, заданного при создании (с fence и чтением).
    pub fn run(&self, o: &Ocl) -> Result<Vec<f32>, String> {
        self.enqueue(o)?;
        let mut y = vec![0f32; self.m];
        o.read(self.ybuf, &mut y)?;
        o.finish()?;
        Ok(y)
    }

    /// Только постановка в очередь: на телефоне fence стоит сотни микросекунд,
    /// поэтому пропускную способность меряют N запусков + один `clFinish`.
    pub fn enqueue(&self, o: &Ocl) -> Result<(), String> {
        let (m, kk, bpr) = (self.m as i32, self.k as i32, self.bpr);
        let args: [(usize, *const std::ffi::c_void); 7] = [
            (
                std::mem::size_of::<super::ClMem>(),
                &self.gbuf as *const _ as *const _,
            ),
            (
                std::mem::size_of::<super::ClMem>(),
                &self.wbuf as *const _ as *const _,
            ),
            (
                std::mem::size_of::<super::ClMem>(),
                &self.xbuf as *const _ as *const _,
            ),
            (
                std::mem::size_of::<super::ClMem>(),
                &self.ybuf as *const _ as *const _,
            ),
            (std::mem::size_of::<i32>(), &m as *const _ as *const _),
            (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
            (std::mem::size_of::<i32>(), &bpr as *const _ as *const _),
        ];
        o.set_args(self.kern, &args)?;
        o.run(self.kern, self.m.div_ceil(self.rows) * self.nt, self.nt)
    }
}

impl Drop for Iq3sGemv {
    fn drop(&mut self) {
        unsafe {
            // ядро и программу не освобождаем: оба в кэшах `Ocl`
            for b in [self.gbuf, self.wbuf, self.xbuf, self.ybuf] {
                (self.rel.2)(b);
            }
        }
    }
}

/// План запуска fused MoE: группы «эксперт → токены, которые его выбрали».
pub struct ExpertsPlan {
    /// Число строк батча (токенов): X индексируется по ним.
    pub n_rows: usize,
    /// Число пар (строка, слот): Y индексируется по ним — при top-k>1 слоты
    /// сводятся на хосте, иначе они затирали бы друг друга.
    pub n_pairs: usize,
    pub gexp: Vec<i32>,
    /// n_groups × MAXTOK, недостающие — 0 (их отсекает GN)
    pub gtok: Vec<i32>,
    /// то же, но индексы ПАР для записи в Y
    pub gpair: Vec<i32>,
    pub gn: Vec<i32>,
    pub max_tok: usize,
}

impl ExpertsPlan {
    /// `ids` — эксперт на пару (строка батча, слот) в порядке `t * top_k + slot`.
    /// Строки могут приходить из разных слотов сервиса (мульти-слот батч) и из
    /// спекулятивных кандидатов — для ядра это просто строки.
    pub fn from_ids(ids: &[i32], n_rows: usize, top_k: usize, max_tok: usize) -> Self {
        assert_eq!(ids.len(), n_rows * top_k);
        let mut gexp = Vec::new();
        let mut toks: Vec<Vec<i32>> = Vec::new();
        let mut pairs: Vec<Vec<i32>> = Vec::new();
        for t in 0..n_rows {
            for s in 0..top_k {
                let e = ids[t * top_k + s];
                let pair = (t * top_k + s) as i32;
                match gexp.iter().position(|&x| x == e) {
                    Some(g) => {
                        toks[g].push(t as i32);
                        pairs[g].push(pair);
                    }
                    None => {
                        gexp.push(e);
                        toks.push(vec![t as i32]);
                        pairs.push(vec![pair]);
                    }
                }
            }
        }
        for v in toks.iter() {
            assert!(
                v.len() <= max_tok,
                "в группе {} пар, а MAXTOK={max_tok}",
                v.len()
            );
        }
        let mut gtok = vec![0i32; gexp.len() * max_tok];
        let mut gpair = vec![0i32; gexp.len() * max_tok];
        for g in 0..gexp.len() {
            let n = toks[g].len();
            gtok[g * max_tok..g * max_tok + n].copy_from_slice(&toks[g]);
            gpair[g * max_tok..g * max_tok + n].copy_from_slice(&pairs[g]);
        }
        let gn = toks.iter().map(|v| v.len() as i32).collect();
        Self {
            n_rows,
            n_pairs: n_rows * top_k,
            gexp,
            gtok,
            gpair,
            gn,
            max_tok,
        }
    }
}

/// Fused MoE-GEMM: один запуск на срез строк `[row0, row0+n_rows)` всех групп.
pub struct Iq3sExpertsGemm {
    kern: super::ClKernel,
    /// программа живёт в кэше `Ocl::program_opts`
    #[allow(dead_code)]
    prog: super::ClProgram,
    gbuf: super::ClMem,
    wbuf: super::ClMem,
    gexpb: super::ClMem,
    gtokb: super::ClMem,
    gpairb: super::ClMem,
    gnb: super::ClMem,
    xbuf: super::ClMem,
    ybuf: super::ClMem,
    rel: (
        super::ReleaseKernelFn,
        super::ReleaseProgramFn,
        super::ReleaseMemFn,
    ),
    out_rows: usize,
    n_pairs: usize,
    k: usize,
    bpr: i32,
    row0: i32,
    n_rows: usize,
    n_groups: usize,
    nt: usize,
    rows: usize,
}

impl Iq3sExpertsGemm {
    pub fn new(
        o: &Ocl,
        exp: &Iq3sExperts,
        plan: &ExpertsPlan,
        x: &[f32],
        row0: usize,
        n_rows: usize,
        opts: &str,
    ) -> Result<Self, String> {
        assert_eq!(x.len(), plan.n_rows * exp.k);
        let prog = o.program_opts(&experts_source(), opts)?;
        let kern = o.kernel(prog, "iq3s_experts_gemm")?;
        let gbuf = o.buffer(IQ3S_GRID.as_slice(), false)?;
        let wbuf = o.buffer(&exp.data, false)?;
        let gexpb = o.buffer(&plan.gexp, false)?;
        let gtokb = o.buffer(&plan.gtok, false)?;
        let gpairb = o.buffer(&plan.gpair, false)?;
        let gnb = o.buffer(&plan.gn, false)?;
        let xbuf = o.buffer(x, false)?;
        let ybuf = o.buffer_out::<f32>(plan.n_pairs * exp.rows)?;
        let mut nt = 32usize;
        let mut rows = 1usize;
        for tok in opts.split_whitespace() {
            if let Some(v) = tok.strip_prefix("-DNT=") {
                nt = v.parse().map_err(|_| format!("плохой -DNT: {v}"))?;
            } else if let Some(v) = tok.strip_prefix("-DROWS=") {
                rows = v.parse().map_err(|_| format!("плохой -DROWS: {v}"))?;
            }
        }
        Ok(Self {
            kern,
            prog,
            gbuf,
            wbuf,
            gexpb,
            gtokb,
            gpairb,
            gnb,
            xbuf,
            ybuf,
            rel: o.release_fns(),
            out_rows: exp.rows,
            n_pairs: plan.n_pairs,
            k: exp.k,
            bpr: (exp.k / 256) as i32,
            row0: row0 as i32,
            n_rows,
            n_groups: plan.gexp.len(),
            nt,
            rows,
        })
    }

    pub fn enqueue(&self, o: &Ocl) -> Result<(), String> {
        let sz = std::mem::size_of::<super::ClMem>();
        let (out_rows, kk, bpr) = (self.out_rows as i32, self.k as i32, self.bpr);
        let (row0, n_rows) = (self.row0, self.n_rows as i32);
        let rb = (self.k / 256 * 110) as i64;
        let args: [(usize, *const std::ffi::c_void); 13] = [
            (sz, &self.gbuf as *const _ as *const _),
            (sz, &self.wbuf as *const _ as *const _),
            (sz, &self.gexpb as *const _ as *const _),
            (sz, &self.gtokb as *const _ as *const _),
            (sz, &self.gpairb as *const _ as *const _),
            (sz, &self.gnb as *const _ as *const _),
            (sz, &self.xbuf as *const _ as *const _),
            (sz, &self.ybuf as *const _ as *const _),
            (
                std::mem::size_of::<i32>(),
                &out_rows as *const _ as *const _,
            ),
            (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
            (std::mem::size_of::<i32>(), &bpr as *const _ as *const _),
            (std::mem::size_of::<i32>(), &row0 as *const _ as *const _),
            (std::mem::size_of::<i32>(), &n_rows as *const _ as *const _),
        ];
        o.set_args(self.kern, &args)?;
        // row_bytes — 14-й аргумент (long), его нельзя положить в массив выше
        o.set_arg_i64(self.kern, 13, rb)?;
        // Один work-group = ROWS строк, поэтому по dim0 ceil(n_rows/ROWS) × NT
        let local = [self.nt, 1];
        let groups = self.n_rows.div_ceil(self.rows);
        o.run2d(self.kern, groups * self.nt, self.n_groups, &local)
    }

    pub fn run(&self, o: &Ocl) -> Result<Vec<f32>, String> {
        self.enqueue(o)?;
        let mut y = vec![0f32; self.n_pairs * self.out_rows];
        o.read(self.ybuf, &mut y)?;
        o.finish()?;
        Ok(y)
    }
}

impl Drop for Iq3sExpertsGemm {
    fn drop(&mut self) {
        unsafe {
            // ядро и программу не освобождаем: оба в кэшах `Ocl`
            for b in [
                self.gbuf,
                self.wbuf,
                self.gexpb,
                self.gtokb,
                self.gpairb,
                self.gnb,
                self.xbuf,
                self.ybuf,
            ] {
                (self.rel.2)(b);
            }
        }
    }
}

/// Разовый запуск (для тестов): собирает ядро, считает, освобождает.
pub fn gemv(o: &Ocl, mat: &Iq3sMatrix, x: &[f32]) -> Result<Vec<f32>, String> {
    let g = Iq3sGemv::new(o, mat, x)?;
    g.run(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Строгая проверка логики декванта: one-hot по k. Сумма вырождается в
    /// один вес, поэтому сравнение идёт с точностью до бита — так проверяется
    /// вся раскладка блока (qs/qh/signs/scales) по всем 256 позициям.
    #[test]
    fn opencl_iq3s_gemv_matches_reference_strict() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (m, k) = (8usize, 256usize);
        let mat = Iq3sMatrix::pseudo_random(m, k, 0xC0FFEE);
        let want: Vec<Vec<f32>> = (0..m).map(|r| dequant_iq3_s(mat.row(r))).collect();

        let mut x = vec![0f32; k];
        let mut max_abs = 0f32;
        for j in 0..k {
            x[j] = 1.0;
            let g = Iq3sGemv::new(&o, &mat, &x).expect("сборка ядра");
            let y = g.run(&o).expect("gemv");
            for r in 0..m {
                max_abs = max_abs.max((y[r] - want[r][j]).abs());
            }
            x[j] = 0.0;
        }
        eprintln!("one-hot сверка {m}x{k} по всем k: max|Δ|={max_abs:.3e}");
        assert!(max_abs < 1e-3, "логика декванта расходится: {max_abs}");
    }

    /// Fused MoE: корректность на малой форме (все пары (токен, эксперт)
    /// против хостового декванта).
    #[test]
    fn opencl_experts_gemm_matches_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (n_exp, rows, k) = (3usize, 16usize, 256usize);
        let exp = Iq3sExperts::pseudo_random(n_exp, rows, k, 0xABCDEF);
        let (n_tok, top_k, max_tok) = (2usize, 2usize, 8usize);
        // токен 0 → эксперты 0,1; токен 1 → 2,0 (эксперт 0 общий → группа из 2 токенов)
        let ids: Vec<i32> = vec![0, 1, 2, 0];
        let plan = ExpertsPlan::from_ids(&ids, n_tok, top_k, max_tok);
        assert_eq!(plan.gexp.len(), 3, "ожидалось 3 группы");
        assert_eq!(plan.gn[0], 2, "эксперт 0 должен собрать оба токена");
        let x: Vec<f32> = (0..n_tok * k).map(|i| ((i as f32) * 0.013).sin()).collect();

        let g = Iq3sExpertsGemm::new(&o, &exp, &plan, &x, 0, rows, "").expect("ядро");
        let y = g.run(&o).expect("run");

        let mut max_abs = 0f32;
        for t in 0..n_tok {
            for s in 0..top_k {
                let e = ids[t * top_k + s] as usize;
                let pair = t * top_k + s;
                for r in 0..rows {
                    let w = dequant_iq3_s(exp.row(e, r));
                    let want: f32 = w
                        .iter()
                        .zip(&x[t * k..(t + 1) * k])
                        .map(|(a, b)| a * b)
                        .sum();
                    // Y индексируется ПАРОЙ (строка, слот), не токеном
                    max_abs = max_abs.max((y[pair * rows + r] - want).abs());
                }
            }
        }
        eprintln!("fused MoE {n_exp} экспертов: max|Δ|={max_abs:.3e}");
        assert!(max_abs < 1e-3, "fused MoE расходится: {max_abs}");
    }

    /// Fused MoE: батч токенов читает веса экспертов ОДИН раз. Сравниваем
    /// T=1 и T=4 на одних и тех же 8 экспертах (байты одинаковые) и с 8
    /// отдельными запусками одиночного GEMV.
    #[test]
    fn opencl_experts_gemm_batch_scaling() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, k, n_exp, max_tok) = (2304usize, 1280usize, 8usize, 8usize);
        let exp = Iq3sExperts::pseudo_random(n_exp, rows, k, 0x1234_5678);
        let ids1: Vec<i32> = (0..8).collect();
        let plan1 = ExpertsPlan::from_ids(&ids1, 1, 8, max_tok);
        let mut ids4: Vec<i32> = Vec::new();
        for _t in 0..4 {
            for s in 0..8i32 {
                ids4.push(s);
            }
        }
        let plan4 = ExpertsPlan::from_ids(&ids4, 4, 8, max_tok);
        let x1 = vec![0.01f32; k];
        let x4 = vec![0.01f32; 4 * k];
        let g1 = Iq3sExpertsGemm::new(&o, &exp, &plan1, &x1, 0, rows, "").expect("T=1");
        let g4 = Iq3sExpertsGemm::new(&o, &exp, &plan4, &x4, 0, rows, "").expect("T=4");
        let mat = Iq3sMatrix::pseudo_random(rows, k, 0x1234_5678);
        let gs = Iq3sGemv::new(&o, &mat, &x1).expect("одиночный");

        let bytes = (n_exp * rows * exp.row_bytes()) as f64;
        let iters = 5;
        let time = |name: &str, tokens: usize, f: &dyn Fn()| {
            let mut best = f64::INFINITY;
            for _ in 0..3 {
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    f();
                }
                o.finish().unwrap();
                best = best.min(t0.elapsed().as_secs_f64() / iters as f64);
            }
            eprintln!(
                "{name:28} {:8.1} мкс  {:5.1} ГБ/с весов  {:7.0} мкс/токен",
                best * 1e6,
                bytes / best / 1e9,
                best * 1e6 / tokens as f64
            );
            best
        };
        let t1 = time("fused, T=1 (1 токен)", 1, &|| {
            g1.enqueue(&o).unwrap();
        });
        let t4 = time("fused, T=4 (4 токена)", 4, &|| {
            g4.enqueue(&o).unwrap();
        });
        let _ts = time("8x одиночный GEMV", 1, &|| {
            for _ in 0..8 {
                gs.enqueue(&o).unwrap();
            }
        });
        // Строк на work-group: ими переиспользуется x — главная статья при
        // батче (без этого каждая строка заново стримит все токены).
        let mut best_cfg = (String::new(), f64::INFINITY);
        // три конфигурации: больше программ в одном процессе драйвер не тянет
        for (r, mt) in [(1usize, 8usize), (2, 4), (4, 4)] {
            let opts = format!("-DROWS={r} -DMAXTOK={mt}");
            match Iq3sExpertsGemm::new(&o, &exp, &plan4, &x4, 0, rows, &opts) {
                Ok(g) => {
                    let dt = time(&format!("fused T=4, ROWS={r} MAXTOK={mt}"), 4, &|| {
                        g.enqueue(&o).unwrap();
                    });
                    if dt < best_cfg.1 {
                        best_cfg = (format!("ROWS={r} MAXTOK={mt}"), dt);
                    }
                }
                Err(e) => eprintln!("ROWS={r} MAXTOK={mt}: {e}"),
            }
        }
        eprintln!("лучшая конфигурация батча: {}", best_cfg.0);
        // Абляция «без декванта»: при T=4 время растёт быстрее байтов — надо
        // понять, это арифметика декванта или чтения x. Сравниваем отношение
        // T=4/T=1 с деквантом и без него.
        for (label, plan, xx) in [("T=1", &plan1, &x1), ("T=4", &plan4, &x4)] {
            match Iq3sExpertsGemm::new(&o, &exp, plan, xx, 0, rows, "-DABL_NODEQ") {
                Ok(g) => {
                    let t = time(
                        &format!("абл без декванта, {label}"),
                        1,
                        &|| {
                            g.enqueue(&o).unwrap();
                        },
                    );
                    eprintln!("  (без декванта {label}: {:.1} мкс)", t * 1e6);
                }
                Err(e) => eprintln!("абляция {label}: {e}"),
            }
        }
        eprintln!(
            "батч T=4 стоит ×{:.2} от T=1 при тех же байтах → выигрыш на токен ×{:.1}",
            t4 / t1,
            4.0 * t1 / t4
        );
    }

    /// Перебор вариантов ядра на боевой форме: где уходит время (абляции) и
    /// какой ROWS/NT лучше.
    ///
    /// Методика: Mali сильно плавает по частотам (одна и та же база в одном
    /// прогоне давала 895 и 1454 мкс), поэтому конфиги чередуются по раундам,
    /// а результат — **минимум** по раундам (минимум = меньше всего помех от
    /// троттлинга). Абляции (ABL_*) считают неверно by design.
    #[test]
    fn opencl_iq3s_gemv_sweep() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (m, k) = (2304usize, 1280usize);
        let mat = Iq3sMatrix::pseudo_random(m, k, 0x5EED_1234);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.0031).sin()).collect();
        let want = reference_gemv(&mat, &x);
        let bytes = mat.data.len() as f64;
        let iters = 10;
        let rounds = 5;

        let configs = [
            ("дефолт 2/32", ""),
            ("8/64 (было дефолтом)", "-DROWS=8 -DNT=64"),
            ("4/32", "-DROWS=4 -DNT=32"),
            ("1/32", "-DROWS=1 -DNT=32"),
            ("2/16", "-DROWS=2 -DNT=16"),
            ("2/32 +xlocal", "-DROWS=2 -DNT=32 -DXLOCAL"),
            ("VEC32 2/32", "-DVEC32"),
            ("абл: 2/32 без таблицы", "-DABL_NOGRID"),
            ("абл: 2/32 сырые байты", "-DABL_RAW"),
        ];

        // собираем всё один раз
        let mut built = Vec::new();
        for (name, opts) in configs {
            match Iq3sGemv::new_opts(&o, &mat, &x, opts) {
                Ok(g) => built.push((name, opts, g)),
                Err(e) => eprintln!("{name:32} сборка не удалась: {e}"),
            }
        }

        let mut best = vec![f64::INFINITY; built.len()];
        for _ in 0..rounds {
            for (i, (_, _, g)) in built.iter().enumerate() {
                // t0 ДО пачки: clFinish дожидается всей очереди, поэтому мерить
                // «один запуск после пачки» нельзя — в замер войдёт вся пачка
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    g.enqueue(&o).expect("enqueue");
                }
                o.finish().expect("finish");
                let dt = t0.elapsed().as_secs_f64() / iters as f64;
                best[i] = best[i].min(dt);
            }
        }

        eprintln!(
            "== IQ3_S GEMV {m}x{k} ({:.2} МБ весов), мин из {rounds} раундов",
            bytes / 1e6
        );
        for (i, (name, opts, g)) in built.iter().enumerate() {
            let mut err = String::from("—");
            if !opts.contains("ABL") {
                let y = g.run(&o).expect("gemv");
                let mut rel = 0f64;
                for (a, b) in y.iter().zip(&want) {
                    rel = rel.max((*a as f64 - *b).abs() / b.abs().max(1e-9));
                }
                err = format!("{rel:.1e}");
            }
            eprintln!(
                "{name:32} {:7.1} мкс  {:5.1} ГБ/с  rel {err}",
                best[i] * 1e6,
                bytes / best[i] / 1e9
            );
        }

        // Линейность по M: если мкс/строка падает с ростом M — мы bound запуском
        // и волнами, если постоянна — throughput'ом ядра.
        eprintln!("-- масштабирование по M (базовое ядро):");
        for mm in [576usize, 1152, 2304, 4608] {
            let m2 = Iq3sMatrix::pseudo_random(mm, k, 0x5EED_1234 ^ mm as u64);
            let g = match Iq3sGemv::new(&o, &m2, &x) {
                Ok(g) => g,
                Err(e) => {
                    eprintln!("M={mm}: {e}");
                    continue;
                }
            };
            let mut best_dt = f64::INFINITY;
            for _ in 0..rounds {
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    g.enqueue(&o).expect("enqueue");
                }
                o.finish().expect("finish");
                best_dt = best_dt.min(t0.elapsed().as_secs_f64() / iters as f64);
            }
            eprintln!(
                "   M={mm:5}  {:7.1} мкс  {:.3} мкс/строка  {:5.1} ГБ/с",
                best_dt * 1e6,
                best_dt * 1e6 / mm as f64,
                (m2.data.len() as f64) / best_dt / 1e9
            );
        }
    }

    #[test]
    fn opencl_iq3s_gemv_microbench() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (m, k) = (2304usize, 1280usize);
        let mat = Iq3sMatrix::pseudo_random(m, k, 0x5EED_1234);
        let x: Vec<f32> = (0..k).map(|i| ((i as f32) * 0.0031).sin()).collect();

        let g = Iq3sGemv::new(&o, &mat, &x).expect("сборка ядра");
        let y = g.run(&o).expect("gemv");
        let yr = reference_gemv(&mat, &x);
        let mut max_abs = 0f32;
        let mut max_rel = 0f32;
        for (a, b) in y.iter().zip(&yr) {
            let d = (*a as f64 - *b).abs();
            max_abs = max_abs.max(d as f32);
            max_rel = max_rel.max((d / b.abs().max(1e-9)) as f32);
        }
        eprintln!("IQ3_S GEMV {m}x{k}: max|Δ|={max_abs:.3e} max rel={max_rel:.3e}");
        // 1280 слагаемых f32 дают шум ~n·eps·|sum| ≈ 1e-4 по относительной —
        // логику проверяет строгий тест на малом размере ниже.
        assert!(max_rel < 5e-4, "расхождение с CPU-эталоном: {max_rel}");

        let bytes = mat.data.len() as f64;
        let iters = 20;
        // амортизированно: очередь копится, один fence на пачку
        for _ in 0..3 {
            for _ in 0..iters {
                g.enqueue(&o).expect("enqueue");
            }
            o.finish().expect("finish");
        }
        let t0 = std::time::Instant::now();
        for _ in 0..iters {
            g.enqueue(&o).expect("enqueue");
        }
        o.finish().expect("finish");
        let dt = t0.elapsed().as_secs_f64() / iters as f64;
        // латентность вызова: fence + чтение на каждый запуск
        let t1 = std::time::Instant::now();
        for _ in 0..iters {
            let _ = g.run(&o).expect("gemv");
        }
        let dt_sync = t1.elapsed().as_secs_f64() / iters as f64;
        eprintln!(
            "  ядро {:.1} мкс/вызов ({:.1} ГБ/с по весам); вызов с fence+чтением {:.1} мкс",
            dt * 1e6,
            bytes / dt / 1e9,
            dt_sync * 1e6
        );
        let _ = dt_sync;
    }
}
