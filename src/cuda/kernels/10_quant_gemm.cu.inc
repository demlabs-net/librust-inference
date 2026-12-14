// ── 10_quant_gemm ──
// ───────────────────────── int8 (Q8_0-style) ─────────────────────────
//
// Symmetric int8 GEMM with per-32-element block scales (llama.cpp Q8_0
// layout), for both weights and activations. 32 elements per scale is ~64x
// finer than per-channel — the precision loss that truncated int8 TTS
// utterances with the old per-channel scheme.
//
// Layouts (all row-major):
//   weights:  W (k, n) i8,  wsc (n, k/32) f32 — wsc[n][kb] = max|W[kb·32.., n]|/127
//   act:      A (m, k) i8,  asc (m, k/32) f32
//   out:      C (m, n) f32
// C[i,j] = Σ_kb asc[i][kb]·wsc[j][kb] · Σ_{k∈kb} A[i,k]·W[k,j]   (i32 per
// 32-block, one fp32 FMA per block — 32 IMADs per dequant).
// k must be a multiple of 32 (all TTS/STT GEMM dims are).

/// Combine the split-k partials: C[r,c] = Σ_s Cpart[(s·m+r)·n + c].
extern "C" __global__ void gemm_i8_reduce(
    const float* __restrict__ Cpart,   // (S·m, n)
    float* __restrict__ C,             // (m, n)
    int n,
    int S,
    int m)
{
    int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= m * n) return;
    int r = idx / n;
    int c = idx % n;
    float acc = 0.0f;
    for (int s = 0; s < S; ++s) acc += Cpart[(s * m + r) * n + c];
    C[r * n + c] = acc;
}

// ─────────────────────── Q6_K GEMM (packed weights) ───────────────────────
// Canonical llama.cpp Q6_K layout, 210 bytes per 256-weight super-block:
//   ql[128]  — low 4 bits (2 weights per byte)
//   qh[64]   — high 2 bits (4 weights per byte)
//   scales[16] — int8 sub-scales (16-elem sub-blocks)
//   d[2]     — f16 super-block scale (bytes 208..210)
// Dequant of weight j (0..255): q = ((ql|qh) & 0x3F) - 32, w = d·sc[j]·q.
// Weights uploaded col-major: block (col, kb) at (col·nsuper + kb)·210 —
// same layout as the quantizer/to_cpu_f32.
__device__ inline float q6k_weight(const unsigned char* blk, int j) {
    int nchunk = j >> 7;          // 0..1 (128-weight halves)
    int lane = j & 31;
    int q = (j >> 5) & 3;         // 0..3 (4 weights share one qh byte)
    int qlb = nchunk * 64 + lane + ((q & 1) << 5);
    int qhb = nchunk * 32 + lane;
    int scb = nchunk * 8 + (lane >> 4) + (q << 1);
    // q1/q2 read the low nibble of their ql byte, q3/q4 the high nibble.
    int low = ((q >> 1) & 1) ? (blk[qlb] >> 4) : (blk[qlb] & 0xF);
    int high = (blk[128 + qhb] >> (q << 1)) & 3;
    int qv = (low | (high << 4)) - 32;
    float d = __half2float(*(const __half*)(blk + 208));
    return d * (float)(signed char)blk[192 + scb] * (float)qv;
}

/// Q5_K canonical llama.cpp layout, 176 bytes per 256-weight super-block:
/// d[2] (f16 super-scale), dmin[2] (f16 min scale), scales[12] (6-bit
/// scale+min per 32-block, get_scale_min_k4), qh[32] (high bits),
/// qs[128] (low 4 bits). Dequant (ggml dequantize_row_q5_K):
///   w = d·sc·q − dmin·m, q = (ql nibble) + (qh bit ? 16 : 0).
__device__ inline float q5k_weight(const unsigned char* blk, int j) {
    int b = j >> 5;          // 0..7 (32-weight blocks)
    int l = j & 31;
    int pair = b >> 1;       // 0..3 (64-weight groups)
    // Per-32-block scales: the odd block of a pair has its OWN scale/min
    // (the encoder packs 8 per-block entries; the CPU decoder reads
    // scale_min_k4(block)). The old `is = pair*2` applied the EVEN block's
    // scale to both halves — blocks 1, 3, 5, 7 dequantized wrong (the
    // q5k fused path only became reachable in wave 6).
    int is = b;
    // get_scale_min_k4(is, scales)
    int sc, m;
    if (is < 4) {
        sc = blk[4 + is] & 63;
        m = blk[4 + is + 4] & 63;
    } else {
        sc = (blk[4 + is + 4] & 0xF) | ((blk[4 + is - 4] >> 6) << 4);
        m = (blk[4 + is + 4] >> 4) | ((blk[4 + is] >> 6) << 4);
    }
    float d = __half2float(*(const __half*)(blk));
    float mn = __half2float(*(const __half*)(blk + 2));
    float dl = d * (float)sc;
    float ml = mn * (float)m;
    int half = b & 1;
    // qs is packed chunk-major (16 + 32·c + l holds values 64c + l in the
    // low nibble and 64c + 32 + l in the high nibble); block pair p maps to
    // chunk p. The old code read blk[16 + l] for every pair — blocks 2..7
    // decoded chunk 0's bytes under their own scales.
    // Канонический ggml block_q5_K: qh[32] @16, qs[128] @48. Смещения
    // 144/16 (qs в qh, qh в хвосте) были неверны — путь Q5_K не вызывался
    // ни из одного загрузчика, поэтому ошибка жила незамеченной
    // (нашёл тест cuda_dequant_all_formats_match_reference).
    int qsb = 48 + 32 * pair;
    int q = half == 0 ? (blk[qsb + l] & 0xF) : (blk[qsb + l] >> 4);
    int u = 1 << (2 * pair + half); // u1/u2 scheme: bit 2·pair (+1 for odd)
    if (blk[16 + l] & u) q += 16;
    return dl * (float)q - ml;
}

/// Canonical Q4_K (GGUF, llama.cpp block_q4_K), 144 bytes per 256-weight
/// super-block: d (f16 @0..2), dmin (f16 @2..4), scales[12] (@4..16 —
/// get_scale_min_k4 6-bit packing of 8 sub-blocks × (scale, min)),
/// qs[128] (@16..144, chunk-major). Dequant (ggml dequantize_row_q4_K):
/// w = d·sc·q − dmin·m, q = 4-bit nibble. N (iter-10): GGUF Q4_K tensors
/// previously ran dequantized to f32 (7x DRAM); this feeds the v2 GEMM.
/// 32 значения ОДНОГО K-субблока Q4_K с вынесенными константами: у декода
/// скейл/мин/d/dmin постоянны внутри субблока, поэтому на вес остаётся
/// «извлечь ниббл + 2 умножения», а не ~20 операций по-элементного декода
/// (это и держало decode на 22 tok/s при полосе 1.8 ТБ/с).
__device__ inline void q4kc_subblock(const unsigned char* blk, int jg, float* out) {
    const int b = jg;   // 0..7
    int sc, mn;
    if (b < 4) {
        sc = blk[4 + b] & 63;
        mn = blk[8 + b] & 63;
    } else {
        sc = (blk[4 + b + 4] & 0xF) | ((blk[4 + b - 4] >> 6) << 4);
        mn = (blk[4 + b + 4] >> 4) | ((blk[4 + b] >> 6) << 4);
    }
    const float cd = __half2float(*(const __half*)(blk)) * (float)sc;
    const float cm = __half2float(*(const __half*)(blk + 2)) * (float)mn;
    // qs: байт 16 + 32c + r держит w[64c + r] в младшем ниббле и
    // w[64c + 32 + r] в старшем; для субблока b: c = b>>1, ниббл = b&1.
    const unsigned char* qb = blk + 16 + 32 * (b >> 1);
    if (b & 1) {
        _Pragma("unroll")
        for (int r = 0; r < 32; ++r) out[r] = cd * (float)(qb[r] >> 4) - cm;
    } else {
        _Pragma("unroll")
        for (int r = 0; r < 32; ++r) out[r] = cd * (float)(qb[r] & 0xF) - cm;
    }
}

__device__ inline float q4kc_weight(const unsigned char* blk, int j) {
    int b = j >> 5;   // 0..7 (32-weight sub-blocks)
    int l = j & 31;
    // get_scale_min_k4 (ggml): sub-block b → (scale, min) from the 12
    // packed bytes — verified against the crate's canonical decoder.
    int sc, mn;
    if (b < 4) {
        sc = blk[4 + b] & 63;
        mn = blk[8 + b] & 63;
    } else {
        sc = (blk[4 + b + 4] & 0xF) | ((blk[4 + b - 4] >> 6) << 4);
        mn = (blk[4 + b + 4] >> 4) | ((blk[4 + b] >> 6) << 4);
    }
    // chunk-major qs: byte 16 + 32c + (j&31) holds w[64c + (j&31)] in the
    // low nibble and w[64c + 32 + (j&31)] in the high nibble.
    int c = j >> 6;
    int l32 = j & 31;
    int q = ((j >> 5) & 1) ? (blk[16 + 32 * c + l32] >> 4) : (blk[16 + 32 * c + l32] & 0xF);
    float d = __half2float(*(const __half*)(blk));
    float dmin = __half2float(*(const __half*)(blk + 2));
    return d * (float)sc * (float)q - dmin * (float)mn;
}

/// Q3_K canonical llama.cpp layout, 110 bytes per 256-weight super-block:
/// hmask[32] (non-negative bits), qs[64] (2-bit values), scales[12]
/// (6-bit sub-scales via the aux permutation), d[2] (f16 super-scale).
/// Dequant (ggml dequantize_row_q3_K):
///   w = d·(scs[s]−32)·(q2 − (hm ? 0 : 4)), s = j/16.
__device__ inline float q3k_weight(const unsigned char* blk, int j) {
    int s = j >> 4;
    int l = j & 15;
    // scales[12] → 16 int8 via the ggml aux permutation. R: read BYTE-wise —
    // the old `*(const unsigned int*)(blk + 96)` was misaligned for odd
    // columns (blk = Bs + col·110, 110 ≡ 2 mod 4 → 96+110·col ≡ 2 mod 4);
    // the misaligned shared LDS faulted sporadically with
    // CUDA_ERROR_MISALIGNED_ADDRESS (JIT-dependent — the q3k splitk GEMM
    // failed intermittently while the tiled variant happened to survive).
    unsigned int a0 = (unsigned int)blk[96]
        | ((unsigned int)blk[97] << 8)
        | ((unsigned int)blk[98] << 16)
        | ((unsigned int)blk[99] << 24);
    unsigned int a1 = (unsigned int)blk[100]
        | ((unsigned int)blk[101] << 8)
        | ((unsigned int)blk[102] << 16)
        | ((unsigned int)blk[103] << 24);
    unsigned int tmp = (unsigned int)blk[104]
        | ((unsigned int)blk[105] << 8)
        | ((unsigned int)blk[106] << 16)
        | ((unsigned int)blk[107] << 24);
    const unsigned int k1 = 0x03030303u;
    const unsigned int k2 = 0x0f0f0f0fu;
    unsigned int b0 = (a0 & k2) | (((tmp >> 0) & k1) << 4);
    unsigned int b1 = (a1 & k2) | (((tmp >> 2) & k1) << 4);
    unsigned int b2 = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4);
    unsigned int b3 = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4);
    int scs = (int)(signed char)((const unsigned char*)(&b0))[s & 3];
    if (s >= 4 && s < 8) scs = (int)(signed char)((const unsigned char*)(&b1))[s & 3];
    if (s >= 8 && s < 12) scs = (int)(signed char)((const unsigned char*)(&b2))[s & 3];
    if (s >= 12) scs = (int)(signed char)((const unsigned char*)(&b3))[s & 3];
    float d = __half2float(*(const __half*)(blk + 108));
    int qbase = (s % 2) * 16 + (s / 8) * 32;
    int shift = ((s / 2) % 4) * 2;
    int hbase = (s % 2) * 16;
    // R (Q3_K): canonical ggml hmask bit is s/2 (8 bits per byte) — the old
    // (s/2)%4 made sub-blocks s and s+8 write the SAME bit, so with mixed
    // signs one sub-block's hmask OR-corrupted the other (decoded as the
    // wrong sign / zero). CPU encode+decode changed in lockstep.
    int mbit = 1 << (s / 2);
    int q2 = (blk[32 + qbase + l] >> shift) & 3;
    int h = (blk[hbase + l] & mbit) ? 0 : 4;
    return d * (float)(scs - 32) * (float)(q2 - h);
}

/// Субблок из 32 значений для форматов без вынесенных констант (q6k/q5k/q3k):
/// просто 32 вызова по-элементного декода — контракт тот же, что у
/// q4kc_subblock (её ускорение — в выносе скейла/мина из цикла).
#define DEFINE_GENERIC_SUB(NAME, WREAD)                                       \
__device__ inline void NAME##_subblock(const unsigned char* blk, int jg, float* out) { \
    _Pragma("unroll")                                                         \
    for (int r = 0; r < 32; ++r) out[r] = WREAD(blk, jg * 32 + r);            \
}
DEFINE_GENERIC_SUB(q6k, q6k_weight)
DEFINE_GENERIC_SUB(q5k, q5k_weight)
DEFINE_GENERIC_SUB(q3k, q3k_weight)

/// Q4_0 packed-weight dequant, 18 bytes per 32-weight block: f16 d (bytes
/// 0..2) + 16 bytes of 4-bit nibbles. NOTE (iter-10): this is the SPEECH-
/// crate dialect — byte j holds weights (2j, 2j+1) — NOT the canonical ggml
/// pairing (j, j+16) used by the GGUF path. This kernel is fed only by
/// from_cpu_q4k (the speech quantizer's output); GGUF Q4_0 flows dequant→f32
/// and never reaches it. Do NOT "fix" the pairing here without changing the
/// speech quantizer and CudaQ4K::to_cpu together.
__device__ inline float q4k_weight(const unsigned char* blk, int j) {
    float d = __half2float(*(const __half*)(blk));
    int nib = blk[2 + (j >> 1)];
    int q = (j & 1) ? (nib >> 4) : (nib & 0xF);
    return (float)(q - 8) * d;
}

// Q6_K / Q4_0 packed-weight GEMMs. Weights are stored kb-major — block
// (kb, col) at (kb·rows + col)·BLK_BYTES — so one k-block's BN columns are
// ONE contiguous segment; the kernels stage it into shared with vectorized
// (uchar4) cooperative loads (the old per-column scattered byte loads ran
// 70-100x slower than fp16 cuBLAS) and dequantize from shared.
// BN: 128 for Q6_K (26.9 KB tile — 48 KB static-shared limit), 256 for
// Q4_0 (4.6 KB). No activation staging: A is re-read per k-block and
// broadcasts across the block's threads (L2-resident).
#define DEFINE_Q_GEMMS(SUF, WREAD, NSUP_SHIFT, WPB, BLK_BYTES, BN, AT)      \
/* m ≤ 64 (TTS fill/decode): split-k over k-slices. Grid                  \
   (ceil(n/BN)·m, S); each block: one output row × BN columns, per         \
   k-block a cooperative tile load + full WPB-weight dot from shared.      \
   S=1 needs no shared A window (activations read from global) — one       \
   kernel covers every k. `gemm_i8_reduce` combines the partials. The A    \
   operand follows the activation axis (AT = f32/f16/bf16). */             \
extern "C" __global__ void SUF##_splitk(                                    \
    const AT* __restrict__ A,        /* (m, k) */                           \
    const unsigned char* __restrict__ B,/* (k/WPB, n) blocks, kb-major */   \
    float* __restrict__ Cpart,          /* (S·m, n) */                      \
    int k, int n, int S, int m)                                             \
{                                                                           \
    __shared__ unsigned char Bs[BN * BLK_BYTES];                            \
    int tid = threadIdx.x;                                                  \
    int bx = blockIdx.x;                                                    \
    int row = bx % m;                                                       \
    int nb = bx / m;                                                        \
    int col0 = nb * BN;                                                     \
    int ks = k / S;                                                         \
    int nblk_s = ks >> NSUP_SHIFT;                                          \
    int nsup = k >> NSUP_SHIFT;                                             \
    int kb0 = blockIdx.y * nblk_s;                                          \
    const AT* arow = A + (size_t)row * k;                                    \
    float acc = 0.0f;                                                       \
    const int tile_bytes = BN * BLK_BYTES;                                  \
    const int tile_v4 = tile_bytes >> 4;                                    \
    for (int t = 0; t < nblk_s; ++t) {                                      \
        int kb = kb0 + t;                                                   \
        const unsigned char* src = B + (size_t)(kb * n + col0) * BLK_BYTES; \
        /* Fast path: (kb·n + col0)·BLK_BYTES is 16-aligned when n % 8 == 0 \
           (all real TTS/STT n) — uint4 vector loads, fully coalesced.     \
           Otherwise per-column byte loads (never OOB; garbage columns     \
           zeroed — their outputs are masked). */                           \
        if (col0 + BN <= n && (n & 7) == 0) {                               \
            for (int i = tid; i < tile_v4; i += 256) {                      \
                *(uint4*)(Bs + i * 16) = *(const uint4*)(src + i * 16);     \
            }                                                               \
        } else if (tid < BN) {                                              \
            int c = col0 + tid;                                             \
            if (c < n) {                                                    \
                const unsigned char* s = src + (size_t)tid * BLK_BYTES;     \
                unsigned char* d = Bs + tid * BLK_BYTES;                    \
                /* Byte copy: BLK_BYTES is not 16-aligned, the per-column   \
                   source is misaligned — vector loads are not allowed. */  \
                for (int i = 0; i < BLK_BYTES; ++i) d[i] = s[i];            \
            } else {                                                        \
                for (int i = 0; i < BLK_BYTES; ++i) Bs[tid * BLK_BYTES + i] = 0; \
            }                                                               \
        }                                                                   \
        __syncthreads();                                                    \
        if (col0 + tid < n && tid < BN) {                                   \
            const unsigned char* blk = Bs + tid * BLK_BYTES;                \
            /* Modest unroll: full 256-way unrolling of the dequant+FMA     \
               chain spills registers; 8-way keeps the dequant latency      \
               hidden without pressure. */                                  \
            _Pragma("unroll 8")                                             \
            for (int j = 0; j < WPB; ++j) {                                 \
                acc += (float)arow[kb * WPB + j] * WREAD(blk, j);           \
            }                                                               \
        }                                                                   \
        __syncthreads();                                                    \
    }                                                                       \
    if (col0 + tid < n && tid < BN) {                                       \
        Cpart[(blockIdx.y * m + row) * n + col0 + tid] = acc;               \
    }                                                                       \
}                                                                           \
/* m > 64 (STT one-shot frames): block per (32 rows × BN cols), 32 row     \
   accumulators in registers; B staged once per k-block, reused by all     \
   32 rows — B read once per row-chunk, not per row. */                    \
extern "C" __global__ void SUF##_tiled(                                     \
    const AT* __restrict__ A,        /* (m, k) */                           \
    const unsigned char* __restrict__ B,/* (k/WPB, n) blocks, kb-major */   \
    float* __restrict__ Cpart,          /* (S·m, n) — grid.z k-slices */    \
    int m, int k, int n)                                                    \
{                                                                           \
    const int BM = 32;                                                      \
    __shared__ unsigned char Bs[BN * BLK_BYTES];                            \
    int tid = threadIdx.x;                                                  \
    int col0 = blockIdx.x * BN;                                             \
    int r0 = blockIdx.y * BM;                                               \
    int nsup = k >> NSUP_SHIFT;                                             \
    int nkz = (nsup + 15) >> 4;     /* k-split: grid.z=16 multiplies grid */\
    int kb0 = blockIdx.z * nkz;                                             \
    if (kb0 >= nsup) return;                                                \
    int kb1 = nsup < kb0 + nkz ? nsup : kb0 + nkz;                          \
    float acc[BM];                                                          \
    for (int rr = 0; rr < BM; ++rr) acc[rr] = 0.0f;                         \
    const int tile_bytes = BN * BLK_BYTES;                                  \
    const int tile_v4 = tile_bytes >> 4;                                    \
    for (int kb = kb0; kb < kb1; ++kb) {                                    \
        const unsigned char* src = B + (size_t)(kb * n + col0) * BLK_BYTES; \
        if (col0 + BN <= n && (n & 7) == 0) {                               \
            for (int i = tid; i < tile_v4; i += 256) {                      \
                *(uint4*)(Bs + i * 16) = *(const uint4*)(src + i * 16);     \
            }                                                               \
        } else if (tid < BN) {                                              \
            int c = col0 + tid;                                             \
            if (c < n) {                                                    \
                const unsigned char* s = src + (size_t)tid * BLK_BYTES;     \
                unsigned char* d = Bs + tid * BLK_BYTES;                    \
                for (int i = 0; i < BLK_BYTES; ++i) d[i] = s[i];            \
            } else {                                                        \
                for (int i = 0; i < BLK_BYTES; ++i) Bs[tid * BLK_BYTES + i] = 0; \
            }                                                               \
        }                                                                   \
        __syncthreads();                                                    \
        if (col0 + tid < n && tid < BN) {                                   \
            const unsigned char* blk = Bs + tid * BLK_BYTES;                \
            for (int j = 0; j < WPB; ++j) {                                 \
                float w = WREAD(blk, j);                                    \
                const AT* a0 = A + (size_t)r0 * k + kb * WPB + j;           \
                for (int rr = 0; rr < BM; ++rr) {                           \
                    if (r0 + rr < m) acc[rr] += (float)a0[rr * k] * w;      \
                }                                                           \
            }                                                               \
        }                                                                   \
        __syncthreads();                                                    \
    }                                                                       \
    if (col0 + tid >= n || tid >= BN) return;                               \
    for (int rr = 0; rr < BM; ++rr) {                                       \
        if (r0 + rr < m) Cpart[(blockIdx.z * m + r0 + rr) * n + col0 + tid] = acc[rr]; \
    }                                                                       \
}

DEFINE_Q_GEMMS(gemm_q4k, q4k_weight, 5, 32, 18, 256, float)
DEFINE_Q_GEMMS(gemm_q4k_f16, q4k_weight, 5, 32, 18, 256, __half)
DEFINE_Q_GEMMS(gemm_q4k_bf16, q4k_weight, 5, 32, 18, 256, __nv_bfloat16)

// ─────────────────── Q8_0 GEMM splitk (kb-major, configurable A) ────────
// Q8_0 (per-32-block i8 + f32 scale) — the q8_0 m=1 decode was 47-176 us
// (m1 strided reads) or ~55 us (old i8 splitk: activation quantization per
// gemm + byte IMADs) vs 8-12 us cuBLAS bf16. The ACTIVATIONS follow the
// configured dtype (fp32 default; fp16/bf16 cast the A — the plan's
// activation axis). The packed weights are kb-major — block (kb, col) = 32
// contiguous i8 at (kb·n + col)·32 with the per-block scale at (kb·n + col).
// v2 reads DIRECTLY (no shared tile, no syncthreads — the strided 32 B row
// segments share 128 B L1 lines across 4 adjacent k-blocks, so the loads
// stay L1-resident; the shared-tile v1 paid two barriers + a tile store per
// k-block for nothing on the latency-bound m=1 grid).
#define DEFINE_Q8K_SPLITK(SUF, AT)                                           \
extern "C" __global__ void gemm_q8k_splitk_##SUF(                           \
    const AT* __restrict__ A,          /* (m, k) activations */             \
    const signed char* __restrict__ B, /* packed (kb·n + col)·32 i8 */      \
    const float* __restrict__ wsc,     /* (kb·n + col) per-block scales */  \
    float* __restrict__ Cpart,         /* (S·m, n) */                       \
    int k, int n, int S, int m)                                             \
{                                                                           \
    int tid = threadIdx.x;                                                  \
    int bx = blockIdx.x;                                                    \
    int row = bx % m;                                                       \
    int col = (bx / m) * 256 + tid;                                         \
    int ks = k / S;                                                         \
    int kb0 = blockIdx.y * (ks >> 5);                                       \
    float acc = 0.0f;                                                       \
    if (col < n) {                                                          \
        const AT* arow = A + (size_t)row * k;                               \
        _Pragma("unroll 4")                                                 \
        for (int t = 0; t < (ks >> 5); ++t) {                               \
            int kb = kb0 + t;                                               \
            const uint4* bv = (const uint4*)(B + (size_t)(kb * n + col) * 32); \
            float w = wsc[(size_t)kb * n + col];                            \
            const AT* aseg = arow + (size_t)kb * 32;                        \
            float dot = 0.0f;                                               \
            _Pragma("unroll")                                               \
            for (int v = 0; v < 2; ++v) {                                   \
                uint4 ub = __ldg(&bv[v]);                                   \
                const signed char* bh = (const signed char*)&ub;            \
                _Pragma("unroll")                                           \
                for (int u = 0; u < (int)sizeof(AT); ++u) {                 \
                    uint4 ua = __ldg((const uint4*)(aseg + v * 16) + u);    \
                    const AT* ah = (const AT*)&ua;                          \
                    _Pragma("unroll")                                       \
                    for (int j = 0; j < 16 / (int)sizeof(AT); ++j) {        \
                        dot += (float)ah[j] * (float)bh[u * (16 / (int)sizeof(AT)) + j]; \
                    }                                                       \
                }                                                           \
            }                                                               \
            acc += dot * w;                                                 \
        }                                                                   \
        Cpart[(blockIdx.y * m + row) * n + col] = acc;                      \
    }                                                                       \
}

DEFINE_Q8K_SPLITK(f32, float)
DEFINE_Q8K_SPLITK(f16, __half)
DEFINE_Q8K_SPLITK(bf16, __nv_bfloat16)

// ─────────────── Half-weight (fp16/bf16) GEMM splitk ───────────────
// cuBLAS gemm_ex refuses f32-A × half-B (CUBLAS_STATUS_NOT_SUPPORTED) and
// cudarc's safe Gemm forces fp16 output — the half-weight paths (bf16 DAC
// codec, fp16 weights) therefore run this own split-k for every activation
// dtype (the activation axis: fp32 default, fp16/bf16 cast the A rows).
// B is plain (n, k) row-major (no layout change): each thread owns one
// output column and walks its B row in 32-element k-blocks — a row segment
// is 64 B contiguous (2 sectors), and the two k-blocks sharing a 128 B L1
// line make the strided rows L1-resident (no shared tile, no sync). A is
// the same 32-element segment for all 256 threads (L1 broadcast).
#define DEFINE_HALFW_SPLITK(ASUF, BSUF, AT, BT)                               \
extern "C" __global__ void gemm_halfw_splitk_##ASUF##_##BSUF(                 \
    const AT* __restrict__ A,          /* (m, k) row-major activations */     \
    const BT* __restrict__ B,          /* kb-major (kb·n + col)·32 halves */  \
    float* __restrict__ Cpart,         /* (S·m, n) */                         \
    int k, int n, int S, int m)                                               \
{                                                                             \
    int tid = threadIdx.x;                                                    \
    int bx = blockIdx.x;                                                      \
    int row = bx % m;                                                         \
    int col = (bx / m) * 256 + tid;                                           \
    int ks = k / S;                                                           \
    int kb0 = blockIdx.y * (ks >> 5);                                         \
    float acc = 0.0f;                                                         \
    if (col < n) {                                                            \
        const AT* arow = A + (size_t)row * k;                                 \
        _Pragma("unroll 4")                                                   \
        for (int t = 0; t < (ks >> 5); ++t) {                                 \
            int kb = kb0 + t;                                                 \
            const AT* aseg = arow + (size_t)kb * 32;                          \
            const BT* bseg = B + ((size_t)kb * n + col) * 32;                 \
            const uint4* bv = (const uint4*)bseg;                             \
            _Pragma("unroll 4")                                               \
            for (int v = 0; v < 4; ++v) {                                     \
                uint4 ub = __ldg(&bv[v]);                                     \
                const BT* bh = (const BT*)&ub;                                \
                /* A: 8 elements per v — vectorized uint4 loads (broadcast,  \
                   same address for all lanes): 2 uint4 for f32, 1 for half */\
                _Pragma("unroll")                                             \
                for (int u = 0; u < (int)sizeof(AT) / 2; ++u) {               \
                    uint4 ua = __ldg((const uint4*)(aseg + v * 8) + u);       \
                    const AT* ah = (const AT*)&ua;                            \
                    _Pragma("unroll")                                         \
                    for (int j = 0; j < 16 / (int)sizeof(AT); ++j) {          \
                        acc += (float)ah[j] * (float)bh[u * (16 / (int)sizeof(AT)) + j]; \
                    }                                                         \
                }                                                             \
            }                                                                 \
        }                                                                     \
        Cpart[(blockIdx.y * m + row) * n + col] = acc;                        \
    }                                                                         \
}

DEFINE_HALFW_SPLITK(f32, f16, float, __half)
DEFINE_HALFW_SPLITK(f16, f16, __half, __half)
DEFINE_HALFW_SPLITK(bf16, f16, __nv_bfloat16, __half)
DEFINE_HALFW_SPLITK(f32, bf16, float, __nv_bfloat16)
DEFINE_HALFW_SPLITK(f16, bf16, __half, __nv_bfloat16)
DEFINE_HALFW_SPLITK(bf16, bf16, __nv_bfloat16, __nv_bfloat16)

// ─────────── Half-weight naive GEMM (k % 32 != 0 fallback) ───────────
// The split-k/tiled kernels require k ≡ 0 (mod 32) (kb-major 32-blocks).
// Shapes like the DAC codec's (1, 8, 1024) — raw row-major weights, k<32 —
// used to compute a SILENT ZERO in the half path (ks>>5 = 0 iterations);
// the k%32 fail-fast guard exposed it. This elementary kernel covers any
// k: one thread per output element, row-major B (n, k).
#define DEFINE_HALFW_NAIVE(SUF, BT)                                            \
extern "C" __global__ void gemm_halfw_naive_##SUF(                             \
    const float* __restrict__ A,        /* (m, k) f32 */                      \
    const BT* __restrict__ B,           /* (n, k) row-major raw */            \
    float* __restrict__ C,              /* (m, n) */                          \
    int m, int k, int n)                                                       \
{                                                                              \
    int i = blockIdx.x * blockDim.x + threadIdx.x;                             \
    if (i >= m * n) return;                                                    \
    int r = i / n;                                                             \
    int c = i % n;                                                             \
    const float* a = A + (size_t)r * k;                                        \
    const BT* b = B + (size_t)c * k;                                           \
    float acc = 0.0f;                                                          \
    for (int j = 0; j < k; ++j) acc += a[j] * (float)b[j];                     \
    C[i] = acc;                                                                \
}

DEFINE_HALFW_NAIVE(f16, __half)
DEFINE_HALFW_NAIVE(bf16, __nv_bfloat16)

// ─────────── Half-weight tiled GEMM (m > 1: prefill/fill/STT) ───────────
// The split-k kernels are m=1-shaped (one output row per block); for m>1
// they fall back to S=1 with a long sequential k-loop per row — the prefill
// qkv measured 11x slower than cuBLAS (646 vs 59 us). The tiled kernel is
// the Q6_K tiled structure: one block per (32 rows × 256 cols), the B tile
// staged in shared ONCE per k-block and reused by all 32 rows (B read once
// total), 32 row-accumulators in registers. Both tiles are TRANSPOSED with
// a +1 padding column — consecutive threads touch consecutive banks on
// every access (the unpadded transpose would be 32-way conflicted). A is
// staged in shared per k-block (one coalesced 128 B row per warp); B rows
// are 64 B contiguous segments — the strided rows share 128 B L1 lines
// across adjacent k-blocks (same locality as the split-k direct reads).
#define DEFINE_HALFW_TILED(NAME, ASUF, BSUF, AT, BT, BM)                      \
extern "C" __global__ void NAME##ASUF##_##BSUF(                               \
    const AT* __restrict__ A,          /* (m, k) row-major activations */     \
    const BT* __restrict__ B,          /* kb-major (kb·n + col)·32 halves */  \
    float* __restrict__ Cpart,         /* (S·m, n) — grid.z k-slices */        \
    int m, int k, int n, int slices)                                           \
{                                                                             \
    const int BN = 256;                                                       \
    const int BP = BN + 1;                                                    \
    __shared__ float Bs[32 * BP];       /* T[j][col] — padded transpose */    \
    __shared__ float As[BM * 33];       /* A-tile: BM rows × 32 cols + pad */  \
    int tid = threadIdx.x;                                                    \
    int col0 = blockIdx.x * BN;                                               \
    int r0 = blockIdx.y * BM;                                                 \
    int nsup = k >> 5;                                                        \
    int nkz = (nsup + slices - 1) / slices; /* adaptive k-split (grid.z) */   \
    int kb0 = blockIdx.z * nkz;                                               \
    if (kb0 >= nsup) return;                                                  \
    int kb1 = nsup < kb0 + nkz ? nsup : kb0 + nkz;                            \
    float acc[BM];                                                            \
    for (int rr = 0; rr < BM; ++rr) acc[rr] = 0.0f;                           \
    for (int kb = kb0; kb < kb1; ++kb) {                                      \
        if (col0 + tid < n) {                                                 \
            const BT* brow = B + ((size_t)kb * n + col0 + tid) * 32;          \
            const uint4* bv = (const uint4*)brow;                             \
            _Pragma("unroll")                                                 \
            for (int v = 0; v < 4; ++v) {                                     \
                uint4 ub = __ldg(&bv[v]);                                     \
                const BT* bh = (const BT*)&ub;                                \
                _Pragma("unroll")                                             \
                for (int i = 0; i < 8; ++i) {                                 \
                    Bs[(v * 8 + i) * BP + tid] = (float)bh[i];                \
                }                                                             \
            }                                                                 \
        } else {                                                              \
            _Pragma("unroll")                                                 \
            for (int j = 0; j < 32; ++j) Bs[j * BP + tid] = 0.0f;             \
        }                                                                     \
        for (int i = tid; i < BM * 32; i += 256) {                            \
            int rr = i >> 5;                                                  \
            int r = r0 + rr;                                                  \
            As[rr * 33 + (i & 31)] =                                          \
                r < m ? (float)A[(size_t)r * k + kb * 32 + (i & 31)] : 0.0f;   \
        }                                                                     \
        __syncthreads();                                                      \
        if (col0 + tid < n) {                                                 \
            _Pragma("unroll")                                                 \
            for (int rr = 0; rr < BM; ++rr) {                                 \
                float d = 0.0f;                                               \
                _Pragma("unroll")                                             \
                for (int j = 0; j < 32; ++j) {                                \
                    d += As[rr * 33 + j] * Bs[j * BP + tid];                  \
                }                                                             \
                acc[rr] += d;                                                 \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    }                                                                         \
    if (col0 + tid < n) {                                                     \
        for (int rr = 0; rr < BM; ++rr) {                                     \
            if (r0 + rr < m) {                                                \
                Cpart[(blockIdx.z * m + r0 + rr) * n + col0 + tid] = acc[rr]; \
            }                                                                 \
        }                                                                     \
    }                                                                         \
}

DEFINE_HALFW_TILED(gemm_halfw_tiled_, f32, f16, float, __half, 32)
DEFINE_HALFW_TILED(gemm_halfw_tiled_, f16, f16, __half, __half, 32)
DEFINE_HALFW_TILED(gemm_halfw_tiled_, bf16, f16, __nv_bfloat16, __half, 32)
DEFINE_HALFW_TILED(gemm_halfw_tiled_, f32, bf16, float, __nv_bfloat16, 32)
DEFINE_HALFW_TILED(gemm_halfw_tiled_, f16, bf16, __half, __nv_bfloat16, 32)
DEFINE_HALFW_TILED(gemm_halfw_tiled_, bf16, bf16, __nv_bfloat16, __nv_bfloat16, 32)
// Малый prefill/верификация спека (m ≤ 8): BM=8 вместо 32 — 4× меньше
// холостых FMA (вес читается один раз, активации те же).
DEFINE_HALFW_TILED(gemm_halfw_tiled8_, f32, f16, float, __half, 8)
DEFINE_HALFW_TILED(gemm_halfw_tiled8_, f16, f16, __half, __half, 8)
DEFINE_HALFW_TILED(gemm_halfw_tiled8_, bf16, f16, __nv_bfloat16, __half, 8)
DEFINE_HALFW_TILED(gemm_halfw_tiled8_, f32, bf16, float, __nv_bfloat16, 8)
DEFINE_HALFW_TILED(gemm_halfw_tiled8_, f16, bf16, __half, __nv_bfloat16, 8)
DEFINE_HALFW_TILED(gemm_halfw_tiled8_, bf16, bf16, __nv_bfloat16, __nv_bfloat16, 8)

// ─────────────── Q8_0 tiled GEMM (m > 1), kb-major B ───────────────
// Same structure as the half-weight tiled: block per (32 rows × 256 cols),
// B staged in shared once per k-block, 32 row-accumulators. The packed
// weights are kb-major (block (kb, col) = 32 contiguous i8 at
// (kb·n + col)·32) — thread t loads its 32 B row (2 uint4, L1-resident
// across adjacent k-blocks) and the per-block scale wsc(kb, col) directly
// into a register. The scale is factored out of the j-loop (dot * w).
#define DEFINE_Q8K_TILED(SUF, AT)                                             \
extern "C" __global__ void gemm_q8k_tiled_##SUF(                              \
    const AT* __restrict__ A,          /* (m, k) row-major activations */     \
    const signed char* __restrict__ B, /* packed (kb·n + col)·32 i8 */        \
    const float* __restrict__ wsc,     /* (kb·n + col) per-block scales */    \
    float* __restrict__ Cpart,         /* (S·m, n) — grid.z k-slices */        \
    int m, int k, int n)                                                      \
{                                                                             \
    const int BM = 32;                                                        \
    const int BN = 256;                                                       \
    const int BP = BN + 1;                                                    \
    __shared__ signed char Bs[32 * BP];                                       \
    __shared__ AT As[BM * 33];                                                \
    int tid = threadIdx.x;                                                    \
    int col0 = blockIdx.x * BN;                                               \
    int r0 = blockIdx.y * BM;                                                 \
    int nsup = k >> 5;                                                        \
    int nkz = (nsup + 15) >> 4;     /* k-split: grid.z=16 multiplies grid */  \
    int kb0 = blockIdx.z * nkz;                                               \
    if (kb0 >= nsup) return;                                                  \
    int kb1 = nsup < kb0 + nkz ? nsup : kb0 + nkz;                            \
    float acc[BM];                                                            \
    for (int rr = 0; rr < BM; ++rr) acc[rr] = 0.0f;                           \
    for (int kb = kb0; kb < kb1; ++kb) {                                      \
        float w = 0.0f;                                                       \
        if (col0 + tid < n) {                                                 \
            const signed char* brow = B + (size_t)(kb * n + col0 + tid) * 32; \
            const uint4* bv = (const uint4*)brow;                             \
            _Pragma("unroll")                                                 \
            for (int v = 0; v < 2; ++v) {                                     \
                uint4 ub = __ldg(&bv[v]);                                     \
                const signed char* bh = (const signed char*)&ub;              \
                _Pragma("unroll")                                             \
                for (int i = 0; i < 16; ++i) {                                \
                    Bs[(v * 16 + i) * BP + tid] = bh[i];                      \
                }                                                             \
            }                                                                 \
            w = wsc[(size_t)kb * n + col0 + tid];                             \
        } else {                                                              \
            _Pragma("unroll")                                                 \
            for (int j = 0; j < 32; ++j) Bs[j * BP + tid] = 0;                \
        }                                                                     \
        for (int i = tid; i < BM * 32; i += 256) {                            \
            int rr = i >> 5;                                                  \
            int r = r0 + rr;                                                  \
            As[rr * 33 + (i & 31)] =                                          \
                r < m ? A[(size_t)r * k + kb * 32 + (i & 31)] : (AT)0;        \
        }                                                                     \
        __syncthreads();                                                      \
        if (col0 + tid < n) {                                                 \
            _Pragma("unroll")                                                 \
            for (int rr = 0; rr < BM; ++rr) {                                 \
                float d = 0.0f;                                               \
                _Pragma("unroll")                                             \
                for (int j = 0; j < 32; ++j) {                                \
                    d += (float)As[rr * 33 + j] * (float)Bs[j * BP + tid];    \
                }                                                             \
                acc[rr] += d * w;                                             \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    }                                                                         \
    if (col0 + tid < n) {                                                     \
        for (int rr = 0; rr < BM; ++rr) {                                     \
            if (r0 + rr < m) {                                                \
                Cpart[(blockIdx.z * m + r0 + rr) * n + col0 + tid] = acc[rr]; \
            }                                                                 \
        }                                                                     \
    }                                                                         \
}

DEFINE_Q8K_TILED(f32, float)
DEFINE_Q8K_TILED(f16, __half)
DEFINE_Q8K_TILED(bf16, __nv_bfloat16)

// ─────────────────── Q6_K GEMM v2 (dequant-amortized) ───────────────────
// The v1 splitk dequantized inline per FMA: 3 shared byte loads + ~12 ALU
// per weight, strided 210 B (gcd(210,32)=2 — 2-way bank conflicts) — 49 us
// for the qkv shape vs 10 us fp16. v2 amortizes: per k-block, 256 threads
// cooperatively dequantize the 32-column tile ONCE into a TRANSPOSED f32
// tile (TILE[j][col] — consecutive threads read consecutive columns, bank
// conflict-free), then the compute is pure FMA. BN=32: Bs 6.7 KB + f32
// tile 32 KB fits the 48 KB static-shared budget. The A operand follows
// the activation axis: the activation tile As is stored AT (f32/f16/bf16 —
// the half widths halve the shared traffic and the (float) conversions).
#define DEFINE_K_SPLITK(NAME, SUF, AT, BLK, WSUB)                             \
extern "C" __global__ void gemm_##NAME##_splitk_v2_##SUF(                      \
    const AT* __restrict__ A,        /* (m, k) — activation axis */          \
    const unsigned char* __restrict__ B,/* packed blocks, (col·nsuper + kb)·BLK */ \
    float* __restrict__ Cpart,          /* (S·m, n) */                       \
    int k,                                                                   \
    int n,                                                                   \
    int S,                                                                   \
    int m)                                                                   \
{                                                                             \
    const int BN = 32;                                                        \
    __shared__ unsigned char Bs[BN * BLK];                                    \
    __shared__ float T[256][BN];                                              \
    __shared__ AT As[256];                                                    \
    __shared__ float part[8][33];                                             \
    int tid = threadIdx.x;                                                    \
    int bx = blockIdx.x;                                                      \
    int row = bx % m;                                                         \
    int nb = bx / m;                                                          \
    int col0 = nb * BN;                                                        \
    int nsup = k >> 8;                                                        \
    int nblk_s = (k / S) >> 8;                                                \
    int kb0 = blockIdx.y * nblk_s;                                            \
    const AT* arow = A + (size_t)row * k;                                     \
    float acc = 0.0f;                                                         \
    for (int t = 0; t < nblk_s; ++t) {                                        \
        int kb = kb0 + t;                                                     \
        /* Activation k-block (shared — the compute's 32 threads would not   \
           hide 256 global loads per thread otherwise). */                    \
        As[tid] = arow[kb * 256 + tid];                                       \
        const unsigned char* src = B + (size_t)(kb * n + col0) * BLK;         \
        /* Flat coalesced tile load (interior: BLK·BN contiguous; edge:      \
           per-column byte copy, garbage columns zeroed — masked later). */  \
        if (col0 + BN <= n && (n & 7) == 0) {                                 \
            for (int i = tid; i < (BN * BLK) / 16; i += 256) {                \
                *(uint4*)(Bs + i * 16) = *(const uint4*)(src + i * 16);       \
            }                                                                 \
        } else if (tid < BN) {                                                \
            int c = col0 + tid;                                               \
            if (c < n) {                                                      \
                const unsigned char* s = src + (size_t)tid * BLK;             \
                unsigned char* d = Bs + tid * BLK;                            \
                for (int i = 0; i < BLK; ++i) d[i] = s[i];                    \
            } else {                                                          \
                for (int i = 0; i < BLK; ++i) Bs[tid * BLK + i] = 0;          \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
        /* Dequant pass: thread (col, jg) → TILE[j][col] (transposed —       \
           conflict-free writes and reads). Субблок jg собирается разом:     \
           у Q4_K это выносит скейл/мин/d/dmin из цикла (см. q4kc_subblock). */\
        int col = tid & 31;                                                   \
        int jg = tid >> 5;                                                    \
        {                                                                     \
            const unsigned char* blk = Bs + col * BLK;                        \
            float vals[32];                                                   \
            WSUB(blk, jg, vals);                                              \
            for (int r = 0; r < 32; ++r) T[jg * 32 + r][col] = vals[r];       \
        }                                                                     \
        __syncthreads();                                                      \
        /* Compute: раньше FMA делали 32 потока из 256 (7/8 блока
           простаивали). Теперь каждый из 8 warp'ов (jg) суммирует свою
           восьмую часть k-блока в part[jg][col], затем потоки tid<BN
           складывают восемь частичных. Порядок суммирования отличается от
           прежнего (f32-шум ~1e-6), точность не страдает. */              \
        {                                                                     \
            const int j0 = jg * 32;                                           \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                 \
            for (int j = j0; j < j0 + 32; j += 4) {                           \
                a0 += (float)As[j + 0] * T[j + 0][col];                       \
                a1 += (float)As[j + 1] * T[j + 1][col];                       \
                a2 += (float)As[j + 2] * T[j + 2][col];                       \
                a3 += (float)As[j + 3] * T[j + 3][col];                       \
            }                                                                 \
            part[jg][col] = (a0 + a1) + (a2 + a3);                            \
        }                                                                     \
        __syncthreads();                                                      \
        if (tid < BN && col0 + tid < n) {                                     \
            float p0 = part[0][tid], p1 = part[1][tid], p2 = part[2][tid];    \
            float p3 = part[3][tid], p4 = part[4][tid], p5 = part[5][tid];    \
            float p6 = part[6][tid], p7 = part[7][tid];                       \
            acc += (((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)));       \
        }                                                                     \
        __syncthreads();                                                      \
    }                                                                         \
    if (tid < BN && col0 + tid < n) {                                         \
        Cpart[(blockIdx.y * m + row) * n + col0 + tid] = acc;                 \
    }                                                                         \
}

DEFINE_K_SPLITK(q6k, f32, float, 210, q6k_subblock)
DEFINE_K_SPLITK(q6k, f16, __half, 210, q6k_subblock)
DEFINE_K_SPLITK(q6k, bf16, __nv_bfloat16, 210, q6k_subblock)
DEFINE_K_SPLITK(q5k, f32, float, 176, q5k_subblock)
DEFINE_K_SPLITK(q3k, f32, float, 110, q3k_subblock)
// N (iter-10): canonical Q4_K (GGUF) — 144 B/256, the same v2 structure as
// q6k (dequant-amortized f32 tile). Previously GGUF Q4_K was dequantized to
// f32 on the host (7x DRAM traffic); this kernel is fed by from_cpu_q4kc.
DEFINE_K_SPLITK(q4kc, f32, float, 144, q4kc_subblock)
DEFINE_K_SPLITK(q4kc, f16, __half, 144, q4kc_subblock)
DEFINE_K_SPLITK(q4kc, bf16, __nv_bfloat16, 144, q4kc_subblock)

// Split-k с НЕСКОЛЬКИМИ строками активаций в одном блоке (m = 2..8): B-тайл
// k-среза и его dequant в T[256][32] оплачиваются один раз на все строки,
// а не на каждую (по-строчный m=1 split-k читает вес m раз — именно он и был
// «2× дороже за строку» на пакетном шаге). Частичные суммы по 8 варпам
// лежат отдельно на строку: part[8][MMAX][33].
#define DEFINE_K_SPLITK_MB(NAME, SUF, AT, BLK, WSUB, MMAX)                     \
extern "C" __global__ void gemm_##NAME##_splitk_v2m_##SUF(                     \
    const AT* __restrict__ A,        /* (m, k) — активации */                 \
    const unsigned char* __restrict__ B,                                      \
    float* __restrict__ Cpart,       /* (S·m, n) */                           \
    int k,                                                                    \
    int n,                                                                    \
    int S,                                                                    \
    int m)                                                                    \
{                                                                             \
    const int BN = 32;                                                        \
    extern __shared__ float gmb_sm[];                                           \
    float* T = gmb_sm;                          /* [256][BN] */                 \
    float* part = T + 256 * BN;               /* [8][MMAX][33] */             \
    AT* As = (AT*)(part + 8 * MMAX * 33);     /* [MMAX][256] */               \
    unsigned char* Bs = (unsigned char*)(As + MMAX * 256); /* [BN][BLK] */    \
    int tid = threadIdx.x;                                                    \
    int nb = blockIdx.x;                                                      \
    int col0 = nb * BN;                                                       \
    int nsup = k >> 8;                                                        \
    int nblk_s = (k / S) >> 8;                                                \
    int kb0 = blockIdx.y * nblk_s;                                            \
    float acc[MMAX];                                                          \
    _Pragma("unroll")                                                         \
    for (int r = 0; r < MMAX; ++r) acc[r] = 0.0f;                             \
    int col = tid & 31;                                                       \
    int jg = tid >> 5;                                                        \
    for (int t = 0; t < nblk_s; ++t) {                                        \
        int kb = kb0 + t;                                                     \
        for (int i = tid; i < MMAX * 256; i += 256) {                         \
            int r = i >> 8;                                                   \
            int j = i & 255;                                                  \
            As[i] = (r < m) ? A[(size_t)r * k + kb * 256 + j] : (AT)0;        \
        }                                                                     \
        const unsigned char* src = B + (size_t)(kb * n + col0) * BLK;         \
        if (col0 + BN <= n && (n & 7) == 0) {                                 \
            for (int i = tid; i < (BN * BLK) / 16; i += 256) {                \
                *(uint4*)(Bs + i * 16) = *(const uint4*)(src + i * 16);       \
            }                                                                 \
        } else if (tid < BN) {                                                \
            int c = col0 + tid;                                               \
            if (c < n) {                                                      \
                const unsigned char* s = src + (size_t)tid * BLK;             \
                unsigned char* d = Bs + tid * BLK;                            \
                for (int i = 0; i < BLK; ++i) d[i] = s[i];                    \
            } else {                                                          \
                for (int i = 0; i < BLK; ++i) Bs[tid * BLK + i] = 0;          \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
        {                                                                     \
            const unsigned char* blk = Bs + col * BLK;                        \
            float vals[32];                                                   \
            WSUB(blk, jg, vals);                                              \
            for (int r = 0; r < 32; ++r) T[(jg * 32 + r) * BN + col] = vals[r];\
        }                                                                     \
        __syncthreads();                                                      \
        const int j0 = jg * 32;                                               \
        for (int r = 0; r < MMAX; ++r) {                                      \
            if (r >= m) break;                                                \
            const AT* ar = As + r * 256;                                      \
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;                 \
            for (int j = j0; j < j0 + 32; j += 4) {                           \
                a0 += (float)ar[j + 0] * T[(j + 0) * BN + col];               \
                a1 += (float)ar[j + 1] * T[(j + 1) * BN + col];               \
                a2 += (float)ar[j + 2] * T[(j + 2) * BN + col];               \
                a3 += (float)ar[j + 3] * T[(j + 3) * BN + col];               \
            }                                                                 \
            part[(jg * MMAX + r) * 33 + col] = (a0 + a1) + (a2 + a3);         \
        }                                                                     \
        __syncthreads();                                                      \
        if (tid < BN && col0 + tid < n) {                                     \
            for (int r = 0; r < MMAX; ++r) {                                  \
                if (r >= m) break;                                            \
                float p0 = part[(0 * MMAX + r) * 33 + tid];                   \
                float p1 = part[(1 * MMAX + r) * 33 + tid];                   \
                float p2 = part[(2 * MMAX + r) * 33 + tid];                   \
                float p3 = part[(3 * MMAX + r) * 33 + tid];                   \
                float p4 = part[(4 * MMAX + r) * 33 + tid];                   \
                float p5 = part[(5 * MMAX + r) * 33 + tid];                   \
                float p6 = part[(6 * MMAX + r) * 33 + tid];                   \
                float p7 = part[(7 * MMAX + r) * 33 + tid];                   \
                acc[r] += (((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7)));\
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    }                                                                         \
    if (tid < BN && col0 + tid < n) {                                         \
        for (int r = 0; r < MMAX; ++r) {                                      \
            if (r >= m) break;                                                \
            Cpart[(blockIdx.y * m + r) * n + col0 + tid] = acc[r];            \
        }                                                                     \
    }                                                                         \
}

DEFINE_K_SPLITK_MB(q6k, f32, float, 210, q6k_subblock, 8)
DEFINE_K_SPLITK_MB(q6k, f16, __half, 210, q6k_subblock, 8)
DEFINE_K_SPLITK_MB(q6k, bf16, __nv_bfloat16, 210, q6k_subblock, 8)
DEFINE_K_SPLITK_MB(q4kc, f32, float, 144, q4kc_subblock, 8)
DEFINE_K_SPLITK_MB(q4kc, f16, __half, 144, q4kc_subblock, 8)
DEFINE_K_SPLITK_MB(q4kc, bf16, __nv_bfloat16, 144, q4kc_subblock, 8)

/// K-quant GEMM, m > 1 (TTS prefill chunks + STT one-shot frames): block per
/// (32 rows × 64 cols), 256 threads = 64 columns × 4 rows each. The
/// 32×256 activation tile is staged in shared; the packed B tile is staged
/// too and the dequant is broadcast per column (the 4 row-threads of a
/// column read the same bytes).
// K-quant tiled GEMM (m > 1): A (m,k), B packed (col·nsuper + kb)·BLK,
// Cpart (S·m, n) with grid.z k-slices. NOTE: NO `//` comments inside the
// macro parameter list — the trailing `\` splices lines BEFORE comment
// removal, so an inline comment swallows the next parameter (this broke
// the whole file silently; the runtime ran a stale committed ptx).
#define DEFINE_K_TILED(NAME, BLK, WREAD)                                      \
extern "C" __global__ void gemm_##NAME##_tiled_v3(                            \
    const float* __restrict__ A,                                              \
    const unsigned char* __restrict__ B,                                      \
    float* __restrict__ Cpart,                                                \
    int m,                                                                   \
    int k,                                                                   \
    int n)                                                                   \
{                                                                             \
    const int BM = 32, BN = 64;                                               \
    __shared__ unsigned char Bs[BN * BLK];                                    \
    __shared__ float As[BM * 256];                                            \
    int tid = threadIdx.x;                                                    \
    int col0 = blockIdx.x * BN;                                               \
    int r0 = blockIdx.y * BM;                                                 \
    int nsup = k >> 8;                                                        \
    int nkz = (nsup + 15) >> 4;     /* k-split: grid.z=16 multiplies grid */ \
    int kb0 = blockIdx.z * nkz;                                               \
    if (kb0 >= nsup) return;                                                  \
    int kb1 = nsup < kb0 + nkz ? nsup : kb0 + nkz;                            \
    int col = tid & 63;                                                       \
    int rq = tid >> 6;                                                         \
    float acc[8];                                                             \
    for (int q = 0; q < 8; ++q) acc[q] = 0.0f;                                \
    for (int kb = kb0; kb < kb1; ++kb) {                                      \
        const unsigned char* src = B + (size_t)(kb * n + col0) * BLK;         \
        if (col0 + BN <= n && (n & 7) == 0) {                                 \
            for (int i = tid; i < (BN * BLK) / 16; i += 256) {                \
                *(uint4*)(Bs + i * 16) = *(const uint4*)(src + i * 16);       \
            }                                                                 \
        } else if (tid < BN) {                                                \
            int c = col0 + tid;                                               \
            if (c < n) {                                                      \
                const unsigned char* s = src + (size_t)tid * BLK;             \
                unsigned char* d = Bs + tid * BLK;                            \
                for (int i = 0; i < BLK; ++i) d[i] = s[i];                    \
            } else {                                                          \
                for (int i = 0; i < BLK; ++i) Bs[tid * BLK + i] = 0;          \
            }                                                                 \
        }                                                                     \
        /* Activation tile: 32 rows × 256 j — 4 rows per thread (i = r·256+j, \
           j = i&255, r = i>>8 → thread rq covers rows rq, rq+8, rq+16, rq+24).*/ \
        for (int i = tid; i < BM * 256; i += 256) {                           \
            int j = i & 255;                                                  \
            int rr = i >> 8;                                                  \
            int r = r0 + rr;                                                  \
            As[rr * 256 + j] = (r < m) ? A[(size_t)r * k + kb * 256 + j] : 0.0f;\
        }                                                                     \
        __syncthreads();                                                      \
        if (col0 + col < n) {                                                 \
            const unsigned char* blk = Bs + col * BLK;                        \
            for (int j = 0; j < 256; ++j) {                                   \
                float w = WREAD(blk, j);                                      \
                for (int q = 0; q < 8; ++q) {                                 \
                    int rr = rq + 4 * (q & 3) + 16 * (q >> 2);                \
                    if (r0 + rr < m) acc[q] += As[rr * 256 + j] * w;          \
                }                                                             \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
    }                                                                         \
    if (col0 + col >= n) return;                                              \
    for (int q = 0; q < 8; ++q) {                                             \
        int rr = rq + 4 * (q & 3) + 16 * (q >> 2);                            \
        if (r0 + rr < m) Cpart[(blockIdx.z * m + r0 + rr) * n + col0 + col] = acc[q]; \
    }                                                                         \
}

DEFINE_K_TILED(q6k, 210, q6k_weight)
DEFINE_K_TILED(q5k, 176, q5k_weight)
DEFINE_K_TILED(q3k, 110, q3k_weight)
DEFINE_K_TILED(q4kc, 144, q4kc_weight)

// ─────────── K-quant tiled GEMM v4 (m > 1, LLM prefill) ───────────
// v3 деquant'ит вес ЗАНОВО на каждую из 4 rq-групп строк одной колонки:
// ~20 ALU на вес при 8 FMA → у 27B prefill шёл на ~2.4 TFLOPS (8.6 мс/токен).
// v4 деquant'ит колонку ОДИН раз в общий f32-тайл T[256][33] и считает
// по нему 32 строки: ~0.6 ALU/вес + 1 FMA, активации читаются из shared
// broadcast'ом (все 32 потока warp'а — один адрес As[r][j]).
// Dynamic shared: T 33.8 KB + As 32×256 f32 32 KB = 65 KB (+ static Bs 4.6 KB)
// — сверх 48 KB, поэтому launcher обязан выставить
// CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES (sm_89 предел 99 KB,
// sm_120 — 227 KB). S=1: результат пишется прямо в C, без reduce-прохода.
#define DEFINE_K_TILED_V4(NAME, BLK, WREAD)                                   \
extern "C" __global__ void gemm_##NAME##_tiled_v4(                            \
    const float* __restrict__ A,                                              \
    const unsigned char* __restrict__ B,                                      \
    float* __restrict__ C,                                                    \
    int m,                                                                    \
    int k,                                                                    \
    int n)                                                                    \
{                                                                             \
    const int BM = 32, BN = 32, BP = 33;                                      \
    extern __shared__ float sm[];                                             \
    float* T = sm;                      /* [256][BP] — dequant-тайл */       \
    float* As = sm + 256 * BP;          /* [BM][256] — активации */           \
    __shared__ unsigned char Bs[BN * BLK];                                    \
    int tid = threadIdx.x;                                                    \
    int col = tid & 31;                                                       \
    int jg = tid >> 5;                  /* warp → группа из 4 строк */        \
    int col0 = blockIdx.x * BN;                                               \
    int r0 = blockIdx.y * BM;                                                 \
    int nsup = k >> 8;                                                        \
    float acc0 = 0.f, acc1 = 0.f, acc2 = 0.f, acc3 = 0.f;                     \
    for (int kb = 0; kb < nsup; ++kb) {                                       \
        const unsigned char* src = B + (size_t)(kb * n + col0) * BLK;         \
        if (col0 + BN <= n && (n & 7) == 0) {                                 \
            for (int i = tid; i < (BN * BLK) / 16; i += 256)                  \
                *(uint4*)(Bs + i * 16) = *(const uint4*)(src + i * 16);       \
        } else if (tid < BN) {                                                \
            int c = col0 + tid;                                               \
            if (c < n) {                                                      \
                const unsigned char* s = src + (size_t)tid * BLK;             \
                unsigned char* d = Bs + tid * BLK;                            \
                for (int i = 0; i < BLK; ++i) d[i] = s[i];                    \
            } else {                                                          \
                for (int i = 0; i < BLK; ++i) Bs[tid * BLK + i] = 0;          \
            }                                                                 \
        }                                                                     \
        for (int i = tid; i < BM * 256; i += 256) {                           \
            int j = i & 255;                                                  \
            int rr = i >> 8;                                                  \
            int r = r0 + rr;                                                  \
            As[rr * 256 + j] = (r < m) ? A[(size_t)r * k + kb * 256 + j] : 0.f;\
        }                                                                     \
        __syncthreads();                                                      \
        {                                                                     \
            const unsigned char* blk = Bs + col * BLK;                        \
            for (int r = 0; r < 32; ++r) {                                    \
                int j = jg * 32 + r;                                          \
                T[j * BP + col] = WREAD(blk, j);                              \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
        for (int j = 0; j < 256; ++j) {                                       \
            float w = T[j * BP + col];                                        \
            acc0 += As[jg * 256 + j] * w;                                     \
            acc1 += As[(jg + 8) * 256 + j] * w;                               \
            acc2 += As[(jg + 16) * 256 + j] * w;                              \
            acc3 += As[(jg + 24) * 256 + j] * w;                              \
        }                                                                     \
        __syncthreads();                                                      \
    }                                                                         \
    if (col0 + col < n) {                                                     \
        int c = col0 + col;                                                   \
        if (r0 + jg < m)      C[(size_t)(r0 + jg) * n + c] = acc0;            \
        if (r0 + jg + 8 < m)  C[(size_t)(r0 + jg + 8) * n + c] = acc1;        \
        if (r0 + jg + 16 < m) C[(size_t)(r0 + jg + 16) * n + c] = acc2;       \
        if (r0 + jg + 24 < m) C[(size_t)(r0 + jg + 24) * n + c] = acc3;       \
    }                                                                         \
}

DEFINE_K_TILED_V4(q6k, 210, q6k_weight)
DEFINE_K_TILED_V4(q4kc, 144, q4kc_weight)

// Малая m: тот же dequant-тайл, но строк в блоке меньше (8·ROWG). v4 всегда
// считает 32 строки, из них при m=2..16 полезны единицы — на пакетном шаге
// 27B это и была цена строки. Деquant веса (T[256][33]) от ROWG не зависит:
// он на 32 столбца B, поэтому блок на 8 строк стоит почти столько же, сколько
// на 32, и при m<8 выигрывает у 32-строчного в ~4 раза.
#define DEFINE_K_TILED_V4R(NAME, SUF, BLK, WREAD, ROWG)                        \
extern "C" __global__ void gemm_##NAME##_tiled_##SUF(                          \
    const float* __restrict__ A,                                              \
    const unsigned char* __restrict__ B,                                      \
    float* __restrict__ C,                                                    \
    int m,                                                                    \
    int k,                                                                    \
    int n)                                                                    \
{                                                                             \
    const int BM = 8 * ROWG, BN = 32, BP = 33;                                \
    extern __shared__ float sm[];                                             \
    float* T = sm;                      /* [256][BP] — dequant-тайл */        \
    float* As = sm + 256 * BP;          /* [BM][256] — активации */           \
    __shared__ unsigned char Bs[BN * BLK];                                    \
    int tid = threadIdx.x;                                                    \
    int col = tid & 31;                                                       \
    int jg = tid >> 5;                  /* warp → строка jg+8·g */            \
    int col0 = blockIdx.x * BN;                                               \
    int r0 = blockIdx.y * BM;                                                 \
    int nsup = k >> 8;                                                        \
    float acc[ROWG];                                                          \
    _Pragma("unroll")                                                         \
    for (int g = 0; g < ROWG; ++g) acc[g] = 0.f;                              \
    for (int kb = 0; kb < nsup; ++kb) {                                       \
        const unsigned char* src = B + (size_t)(kb * n + col0) * BLK;         \
        if (col0 + BN <= n && (n & 7) == 0) {                                 \
            for (int i = tid; i < (BN * BLK) / 16; i += 256)                  \
                *(uint4*)(Bs + i * 16) = *(const uint4*)(src + i * 16);       \
        } else if (tid < BN) {                                                \
            int c = col0 + tid;                                               \
            if (c < n) {                                                      \
                const unsigned char* s = src + (size_t)tid * BLK;             \
                unsigned char* d = Bs + tid * BLK;                            \
                for (int i = 0; i < BLK; ++i) d[i] = s[i];                    \
            } else {                                                          \
                for (int i = 0; i < BLK; ++i) Bs[tid * BLK + i] = 0;          \
            }                                                                 \
        }                                                                     \
        for (int i = tid; i < BM * 256; i += 256) {                           \
            int j = i & 255;                                                  \
            int rr = i >> 8;                                                  \
            int r = r0 + rr;                                                  \
            As[rr * 256 + j] = (r < m) ? A[(size_t)r * k + kb * 256 + j] : 0.f;\
        }                                                                     \
        __syncthreads();                                                      \
        {                                                                     \
            const unsigned char* blk = Bs + col * BLK;                        \
            for (int r = 0; r < 32; ++r) {                                    \
                int j = jg * 32 + r;                                          \
                T[j * BP + col] = WREAD(blk, j);                              \
            }                                                                 \
        }                                                                     \
        __syncthreads();                                                      \
        _Pragma("unroll")                                                     \
        for (int g = 0; g < ROWG; ++g) {                                      \
            const float* Ar = As + (jg + 8 * g) * 256;                        \
            float a = acc[g];                                                 \
            for (int j = 0; j < 256; ++j) a += Ar[j] * T[j * BP + col];       \
            acc[g] = a;                                                       \
        }                                                                     \
        __syncthreads();                                                      \
    }                                                                         \
    if (col0 + col < n) {                                                     \
        _Pragma("unroll")                                                     \
        for (int g = 0; g < ROWG; ++g) {                                      \
            int r = r0 + jg + 8 * g;                                          \
            if (r < m) C[(size_t)r * n + col0 + col] = acc[g];                \
        }                                                                     \
    }                                                                         \
}

DEFINE_K_TILED_V4R(q6k, v4r1, 210, q6k_weight, 1)
DEFINE_K_TILED_V4R(q6k, v4r2, 210, q6k_weight, 2)
DEFINE_K_TILED_V4R(q4kc, v4r1, 144, q4kc_weight, 1)
DEFINE_K_TILED_V4R(q4kc, v4r2, 144, q4kc_weight, 2)

// ─────── dequant в плотный bf16 (prefill через tensor cores) ───────
// На больших m (prefill-чанки) квантовый GEMM на FMA-ядрах упирается в
// ~25 TFLOPS, а bf16-тензорные ядра дают ×4-8. Поэтому для m ≥ 32 вес
// раскладывается в плотный bf16 (один проход, ~0.1 мс на матрицу 5120×17408)
// и считается cuBLAS gemm_ex (bf16×bf16 → f32 accumulate). Раскладка
// (col·nsuper + kb)·BLK → out[col·k + kb·256 + j].
#define DEFINE_DEQUANT_BF16(NAME, BLK, WREAD)                                 \
extern "C" __global__ void dequant_##NAME##_bf16(                             \
    const unsigned char* __restrict__ B,                                      \
    __nv_bfloat16* __restrict__ out,                                          \
    int n, int k)                                                             \
{                                                                             \
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;         \
    long long total = (long long)n * (long long)k;                            \
    if (idx >= total) return;                                                 \
    int col = (int)(idx / k);                                                 \
    int r = (int)(idx - (long long)col * k);                                  \
    int kb = r >> 8;                                                          \
    int j = r & 255;                                                          \
    out[idx] = (__nv_bfloat16)WREAD(B + (size_t)(kb * n + col) * BLK, j);     \
}

DEFINE_DEQUANT_BF16(q4kc, 144, q4kc_weight)
DEFINE_DEQUANT_BF16(q6k, 210, q6k_weight)

// Q8_0 (наша kb-major упаковка: блок (kb, col) = 32 i8 по (kb·n+col)·32,
// масштаб wsc[kb·n+col]) → плотный bf16 (n, k) row-major.
extern "C" __global__ void dequant_q8k_bf16(const signed char* __restrict__ B,
                                            const float* __restrict__ wsc,
                                            __nv_bfloat16* __restrict__ out,
                                            int n, int k) {
    long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    long long total = (long long)n * (long long)k;
    if (idx >= total) return;
    int col = (int)(idx / k);
    int r = (int)(idx - (long long)col * k);
    int kb = r >> 5;
    int j = r & 31;
    size_t blk = (size_t)kb * n + col;
    out[idx] = (__nv_bfloat16)((float)B[blk * 32 + j] * wsc[blk]);
}


// m=1 GEMV по bf16-весам в kb-major раскладке (`from_cpu_bf16`):
//   y[row] = Σ_k x[k] · bf16(W[row, k]).
// Варп на строку; 4 лейна делят 32-элементный kb-блок (каждый — uint4 = 8 bf16),
// поэтому warp читает 8 подряд идущих 64-Б кусков (полные сектора), а не
// 16-Б огрызки, как построчный splitk. Один запуск вместо splitk+reduce.
extern "C" __global__ void gemv_bf16_kb_f32(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w, /* (kb·n + row)·32 + j */
    float* __restrict__ y,
    int n, int k)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int nkb = k >> 5;
    const int kb0 = lane >> 2;
    const int j0 = (lane & 3) * 8;
    float acc = 0.0f;
    for (int kb = kb0; kb < nkb; kb += 8) {
        const uint4 wv = *reinterpret_cast<const uint4*>(
            w + (size_t)(kb * n + row) * 32 + j0);
        const float4 x0 = *reinterpret_cast<const float4*>(x + kb * 32 + j0);
        const float4 x1 = *reinterpret_cast<const float4*>(x + kb * 32 + j0 + 4);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&wv);
        const float* xf0 = reinterpret_cast<const float*>(&x0);
        const float* xf1 = reinterpret_cast<const float*>(&x1);
        float s = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) s += __bfloat162float(bh[j]) * xf0[j];
        #pragma unroll
        for (int j = 0; j < 4; ++j) s += __bfloat162float(bh[4 + j]) * xf1[j];
        acc += s;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[row] = acc;
}

// Малый батч m≤8 по kb-major bf16/f16-весам: тот же варп-на-строку доступ к
// весу, что и GEMV (227 ГБ/с на lm_head), но вес читается один раз на все
// m токенов — активации x[t] переиспользуют загруженный uint4.
extern "C" __global__ void gemv_bf16_kb_multi_f32(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int m, int row0)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int nkb = k >> 5;
    const int kb0 = lane >> 2;
    const int j0 = (lane & 3) * 8;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int kb = kb0; kb < nkb; kb += 8) {
        const uint4 wv = *reinterpret_cast<const uint4*>(
            w + (size_t)(kb * n + row) * 32 + j0);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(bh[j]);
        for (int t = 0; t < m; ++t) {
            const float* xt = x + (size_t)(row0 + t) * k + kb * 32 + j0;
            const float4 x0 = *reinterpret_cast<const float4*>(xt);
            const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
            const float* xf0 = reinterpret_cast<const float*>(&x0);
            const float* xf1 = reinterpret_cast<const float*>(&x1);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) s += wf[j] * xf0[j];
            #pragma unroll
            for (int j = 0; j < 4; ++j) s += wf[4 + j] * xf1[j];
            acc[t] += s;
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= m) break;
        float a = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) y[(size_t)(row0 + t) * n + row] = a;
    }
}

// Row-major bf16 multi-token GEMV (Qwen4 NINFER): вес [n, k] лежит
// построчно; warp — одна выходная строка, lane читает чанки по 8 bf16
// (uint4, 32 lane = 512 Б подряд = полная коалесценция), x — f32 [m, k].
extern "C" __global__ void gemv_bf16_rows_multi_f32(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int m, int row0)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int nchunks = k >> 3;
    const __nv_bfloat16* wrow = w + (size_t)row * (size_t)k;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int c = lane; c < nchunks; c += 32) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (size_t)c * 8);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(bh[j]);
        for (int t = 0; t < m; ++t) {
            const float* xt = x + (size_t)(row0 + t) * (size_t)k + (size_t)c * 8;
            const float4 x0 = *reinterpret_cast<const float4*>(xt);
            const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
            const float* xf0 = reinterpret_cast<const float*>(&x0);
            const float* xf1 = reinterpret_cast<const float*>(&x1);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) s += wf[j] * xf0[j] + wf[4 + j] * xf1[j];
            acc[t] += s;
        }
    }
    #pragma unroll
    for (int t = 8; t > 0; --t) {
        if (t > m) continue;
        float a = acc[t - 1];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) y[(size_t)(row0 + t - 1) * (size_t)n + (size_t)row] = a;
    }
}

// Row-major bf16 multi-token GEMV с эпилогом silu(scale·acc): HC down-проекция
// Qwen4 (d = silu((normed·downᵀ)/hc)) без отдельного прохода scale_silu.
extern "C" __global__ void gemv_bf16_rows_multi_scale_silu_f32(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int m, int row0, float c)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int nchunks = k >> 3;
    const __nv_bfloat16* wrow = w + (size_t)row * (size_t)k;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int ch = lane; ch < nchunks; ch += 32) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (size_t)ch * 8);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(bh[j]);
        for (int t = 0; t < m; ++t) {
            const float* xt = x + (size_t)(row0 + t) * (size_t)k + (size_t)ch * 8;
            const float4 x0 = *reinterpret_cast<const float4*>(xt);
            const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
            const float* xf0 = reinterpret_cast<const float*>(&x0);
            const float* xf1 = reinterpret_cast<const float*>(&x1);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) s += wf[j] * xf0[j] + wf[4 + j] * xf1[j];
            acc[t] += s;
        }
    }
    #pragma unroll
    for (int t = 8; t > 0; --t) {
        if (t > m) continue;
        float a = acc[t - 1];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) {
            const float v = a * c;
            y[(size_t)(row0 + t - 1) * (size_t)n + (size_t)row] =
                v / (1.0f + expf(-v));
        }
    }
}

// Row-major bf16 GEMV для малых n (≤512): блок на строку выхода, 8 варпов
// делят k (каждый лейн читает свой uint4-чанк, один проход по k-волнам) —
// вместо grid=n/8 блоков с 1 варпом на строку (недозагрузка GPU на n=256..512).
extern "C" __global__ void gemv_bf16_rows_small_n_f32(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int m, int row0)
{
    __shared__ float sh[8][8];
    const int row = blockIdx.x;
    if (row >= n) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nchunks = k >> 3;
    const __nv_bfloat16* wrow = w + (size_t)row * (size_t)k;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int ch = warp * 32 + lane; ch < nchunks; ch += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (size_t)ch * 8);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(bh[j]);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < m) {
                const float* xt = x + (size_t)(row0 + t) * (size_t)k + (size_t)ch * 8;
                const float4 x0 = *reinterpret_cast<const float4*>(xt);
                const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                const float* xf0 = reinterpret_cast<const float*>(&x0);
                const float* xf1 = reinterpret_cast<const float*>(&x1);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) s += wf[j] * xf0[j] + wf[4 + j] * xf1[j];
                acc[t] += s;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= m) continue;
        float a = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) sh[warp][t] = a;
    }
    __syncthreads();
    if ((int)threadIdx.x < m) {
        const int t = threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < 8; ++ww) s += sh[ww][t];
        y[(size_t)(row0 + t) * (size_t)n + (size_t)row] = s;
    }
}

// То же с эпилогом silu(scale·acc).
extern "C" __global__ void gemv_bf16_rows_small_n_scale_silu_f32(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int m, int row0, float c)
{
    __shared__ float sh[8][8];
    const int row = blockIdx.x;
    if (row >= n) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nchunks = k >> 3;
    const __nv_bfloat16* wrow = w + (size_t)row * (size_t)k;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int ch = warp * 32 + lane; ch < nchunks; ch += 256) {
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (size_t)ch * 8);
        const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __bfloat162float(bh[j]);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < m) {
                const float* xt = x + (size_t)(row0 + t) * (size_t)k + (size_t)ch * 8;
                const float4 x0 = *reinterpret_cast<const float4*>(xt);
                const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
                const float* xf0 = reinterpret_cast<const float*>(&x0);
                const float* xf1 = reinterpret_cast<const float*>(&x1);
                float s = 0.0f;
                #pragma unroll
                for (int j = 0; j < 4; ++j) s += wf[j] * xf0[j] + wf[4 + j] * xf1[j];
                acc[t] += s;
            }
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= m) continue;
        float a = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) sh[warp][t] = a;
    }
    __syncthreads();
    if ((int)threadIdx.x < m) {
        const int t = threadIdx.x;
        float s = 0.0f;
        #pragma unroll
        for (int ww = 0; ww < 8; ++ww) s += sh[ww][t];
        const float v = s * c;
        y[(size_t)(row0 + t) * (size_t)n + (size_t)row] = v / (1.0f + expf(-v));
    }
}

extern "C" __global__ void gemv_f16_kb_multi_f32(
    const float* __restrict__ x,
    const __half* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int m, int row0)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int nkb = k >> 5;
    const int kb0 = lane >> 2;
    const int j0 = (lane & 3) * 8;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int kb = kb0; kb < nkb; kb += 8) {
        const uint4 wv = *reinterpret_cast<const uint4*>(
            w + (size_t)(kb * n + row) * 32 + j0);
        const __half* bh = reinterpret_cast<const __half*>(&wv);
        float wf[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) wf[j] = __half2float(bh[j]);
        for (int t = 0; t < m; ++t) {
            const float* xt = x + (size_t)(row0 + t) * k + kb * 32 + j0;
            const float4 x0 = *reinterpret_cast<const float4*>(xt);
            const float4 x1 = *reinterpret_cast<const float4*>(xt + 4);
            const float* xf0 = reinterpret_cast<const float*>(&x0);
            const float* xf1 = reinterpret_cast<const float*>(&x1);
            float s = 0.0f;
            #pragma unroll
            for (int j = 0; j < 4; ++j) s += wf[j] * xf0[j];
            #pragma unroll
            for (int j = 0; j < 4; ++j) s += wf[4 + j] * xf1[j];
            acc[t] += s;
        }
    }
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= m) break;
        float a = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0) y[(size_t)(row0 + t) * n + row] = a;
    }
}
