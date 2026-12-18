// ── 08_attn ──
// ── fused attention ──────────────────────────────────────────────────────
/// f32 → bf16 cast (weights/activations for bf16 GEMMs).
extern "C" __global__ void cast_f32_bf16(
    const float* __restrict__ x,
    __nv_bfloat16* __restrict__ y,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __float2bfloat16(x[i]);
}

/// f32 → f16 со смещением по ВХОДУ (чанк Q-строк в attn_prefill_blas).
extern "C" __global__ void cast_f32_f16_slice(
    const float* __restrict__ x,
    __half* __restrict__ y,
    long long off,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __float2half(x[off + (long long)i]);
}

/// bf16 → f16 cast (row-major activations) — точное сохранение значений
/// bf16 в f16-диапазоне (для f16 GEMM с f16-проекциями GDN).
extern "C" __global__ void cast_bf16_f16(
    const __nv_bfloat16* __restrict__ x,
    __half* __restrict__ y,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __float2half_rn(__bfloat162float(x[i]));
}

/// f32 → fp16 cast (weights/activations for fp16 GEMMs).
extern "C" __global__ void cast_f32_f16(
    const float* __restrict__ x,
    __half* __restrict__ y,
    int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    y[i] = __float2half_rn(x[i]);
}

/// Parallel RMSNorm: one 256-thread block per row (block-reduce over cols).
extern "C" __global__ void rmsnorm_v2_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows,
    int cols,
    float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = x + r * cols;
    __shared__ float red[256];
    float acc = 0.0f;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) {
        float v = row[j];
        acc += v * v;
    }
    red[threadIdx.x] = acc;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (threadIdx.x < s) red[threadIdx.x] += red[threadIdx.x + s];
        __syncthreads();
    }
    float inv = rsqrtf(red[0] / cols + eps);
    float* out = y + r * cols;
    for (int j = threadIdx.x; j < cols; j += blockDim.x) out[j] = row[j] * inv * w[j];
}

/// Parallel autoregressive GQA attention: one 256-thread block per
/// (batch, head, query). Scores over the whole KV window are block-reduced
/// (each thread accumulates hd/256 partials), softmax in shared memory, then
/// the weighted V sum is spread over the hd threads. Fixes the 1-thread-per-
/// (b,h,t) kernel that made TTS decode O(tkv·hd) serial per head — the
/// dominant cost of generation (30..186 ms per token at pos 16..273).
/// Same contract as attn_ar_f32: mask is a bias (0 / -inf); tkv <= 4096.
// Type-erased KV readers (each branch is a no-op at runtime unless selected;
// the casts are only type-checked, not executed, in the dead branches).
__device__ inline float kv_read_f32(const float* p, const float* sc, int j) { return p[j]; }
__device__ inline float kv_read_f16(const __half* p, const float* sc, int j) { return __half2float(p[j]); }
__device__ inline float kv_read_q8(const signed char* p, const float* sc, int j) { return (float)p[j] * sc[j >> 5]; }

#define KV_READ(FMT, ptr, sc, j)                                            \
    ((FMT) == 0 ? kv_read_f32((const float*)(ptr), (sc), (j)) :             \
     (FMT) == 1 ? kv_read_f16((const __half*)(ptr), (sc), (j)) :            \
                 kv_read_q8((const signed char*)(ptr), (sc), (j)))

// attn_ar_v4 for all K/V storage pairs: F=0 f32, F=1 f16, F=2 q8_0.
// q/activations/mask stay f32; k/v are read through KV_READ (f16
// dequant inline, q8_0 block-dequant).
//
// Two-kernel warp-chunked attention. The v3 kernel still paid 2
// syncthreads per tk (~300 us at pos 1000 — 36 layers × that reaches the
// 46 ms/token real-time budget at pos ~2000). v4 splits the window into
// CHUNK-sized pieces: one block per (batch, head, query, chunk), each warp
// independently runs the ONLINE softmax over its chunk with warp shuffles
// ONLY — zero block-level syncs in the hot loop — and writes one partial
// (max, sum-exp, weighted-V[32 columns]) per warp. `attn_ar_v4_combine`
// merges the partials. No full-window score array: any tkv ≤ max_seq 32768.
#define ATTN_AR_V4_PARTIAL(NAME, KT, VT, KS, VS)                            \
extern "C" __global__ void NAME(                                           \
    const float* __restrict__ q,                                           \
    const KT* __restrict__ k,                                              \
    const VT* __restrict__ v,                                              \
    const float* __restrict__ mask,                                        \
    float* __restrict__ part,      /* (chunk, warp) slots of 34 f32 */     \
    int b, int tq, int tkv, int n_heads, int kv_heads, int hd, int n_rep,  \
    int has_mask, int nwarps, int nchunks,                                 \
    const float* __restrict__ ksc, const float* __restrict__ vsc)          \
{                                                                          \
    const int CHUNK = 64;                                                  \
    int bi = blockIdx.z / nchunks;                                         \
    int chunk = blockIdx.z % nchunks;                                      \
    int hh = blockIdx.y;                                                   \
    int t = blockIdx.x;                                                    \
    if (bi >= b || hh >= n_heads || t >= tq) return;                       \
    int kvh = hh / n_rep;                                                  \
    int tid = threadIdx.x;                                                 \
    int warp = tid >> 5;                                                   \
    int lane = tid & 31;                                                   \
    /* Q20: warps beyond nwarps must NOT return early — __syncthreads()     \
       below is a BLOCK-wide barrier and a divergent early return is UB     \
       (it can hang the whole pipeline on some hardware). Inactive warps    \
       just contribute nothing: they never write sh_p (their rows are never \
       read) and their partial slot is never written (combine reads only    \
       nwarps slots). */                                                    \
    int active = (warp < nwarps);                                           \
    int c0 = chunk * CHUNK;                                                \
    int cnt = tkv - c0;                                                    \
    if (cnt > CHUNK) cnt = CHUNK;                                          \
    const float* qrow = q + (bi * tq + t) * (n_heads * hd) + hh * hd;      \
    int col = warp * 32 + lane;                                            \
    float scale = rsqrtf((float)hd);                                       \
    /* Pass 1: warp-local partial dots for every tk of the chunk — a       \
       warp's shuffle only sums ITS 32 columns, so the full score needs    \
       all nwarps' partials. Store them to shared, one sync per chunk. */  \
    __shared__ float sh_p[8][64];                                          \
    for (int tk = 0; tk < cnt; ++tk) {                                     \
        float s = 0.0f;                                                    \
        if (active && col < hd) {                                          \
            const KT* krow = k + (bi * tkv + c0 + tk) * (kv_heads * hd) + kvh * hd; \
            const float* kscrow = ksc + ((bi * tkv + c0 + tk) * kv_heads + kvh) * (hd >> 5); \
            s = qrow[col] * KV_READ(KS, krow, kscrow, col);                \
        }                                                                  \
        for (int off = 16; off > 0; off >>= 1) {                           \
            s += __shfl_xor_sync(0xffffffffu, s, off);                     \
        }                                                                  \
        if (lane == 0 && active) sh_p[warp][tk] = s;                       \
    }                                                                      \
    __syncthreads();                                                       \
    /* Pass 2: full score = Σ warp partials, online softmax, warp-local    \
       (all lanes agree on m/sum; each lane owns its column's V sum). */   \
    float m = -INFINITY;                                                   \
    float sum = 0.0f;                                                      \
    float acc = 0.0f;                                                      \
    for (int tk = 0; tk < cnt; ++tk) {                                     \
        float sc = 0.0f;                                                   \
        for (int w = 0; w < nwarps; ++w) sc += sh_p[w][tk];                \
        float score = sc * scale;                                          \
        if (has_mask) score += mask[t * tkv + c0 + tk];                    \
        /* Masked (-inf) positions contribute nothing. Skipping them also  \
           avoids expf(-inf - -inf) = NaN when CONSECUTIVE masked keys     \
           follow an unmasked max (online-softmax rescale degenerates);    \
           the first finite score initializes m. */                        \
        if (score > -INFINITY) {                                           \
            float m_new = fmaxf(m, score);                                 \
            float rescale = __expf(m - m_new);                             \
            sum *= rescale;                                                \
            acc *= rescale;                                                \
            float e = __expf(score - m_new);                               \
            sum += e;                                                      \
            if (col < hd) {                                                \
                const VT* vrow = v + (bi * tkv + c0 + tk) * (kv_heads * hd) + kvh * hd; \
                const float* vscrow = vsc + ((bi * tkv + c0 + tk) * kv_heads + kvh) * (hd >> 5); \
                acc += e * KV_READ(VS, vrow, vscrow, col);                 \
            }                                                              \
            m = m_new;                                                     \
        }                                                                  \
    }                                                                      \
    if (active) {                                                          \
        float* slot = part + ((((bi * tq + t) * n_heads + hh) * nchunks + chunk) * nwarps + warp) * 34; \
        slot[0] = m;                                                       \
        slot[1] = sum;                                                     \
        slot[2 + lane] = acc;                                              \
    }                                                                      \
}

#define ATTN_AR_V4_COMBINE(NAME)                                           \
extern "C" __global__ void NAME(                                           \
    const float* __restrict__ part,      /* (chunk, warp) slots of 34 */   \
    float* __restrict__ y,               /* (b, tq, n_heads·hd) */         \
    int b, int tq, int n_heads, int hd, int nwarps, int nchunks)           \
{                                                                          \
    int bi = blockIdx.z;                                                   \
    int hh = blockIdx.y;                                                   \
    int t = blockIdx.x;                                                    \
    if (bi >= b || hh >= n_heads || t >= tq) return;                       \
    int tid = threadIdx.x;                                                 \
    int base = ((bi * tq + t) * n_heads + hh) * nchunks * nwarps * 34;     \
    int nslot = nchunks * nwarps;                                          \
    /* global max over the partials */                                     \
    float M = -INFINITY;                                                   \
    for (int i = tid; i < nslot; i += 256) M = fmaxf(M, part[base + i * 34]); \
    __shared__ float red[256];                                             \
    red[tid] = M;                                                          \
    __syncthreads();                                                       \
    for (int s = 256 / 2; s > 0; s >>= 1) {                                \
        if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);             \
        __syncthreads();                                                   \
    }                                                                      \
    M = red[0];                                                            \
    if (tid < hd) {                                                        \
        int col = tid;                                                     \
        int mywarp = col / 32;                                             \
        float l = 0.0f;                                                    \
        float acc = 0.0f;                                                  \
        /* Q25: if EVERY key was masked (or the window is empty), M stays   \
           -inf and __expf(s0[0] - M) = __expf(-inf - -inf) = NaN. Output   \
           zeros instead of NaN. */                                         \
        if (M > -INFINITY) {                                               \
            /* All warps of a chunk see the SAME scores, so their (m, sum) \
               are equal — count each chunk's sum ONCE (warp 0's slot).    \
               The V-sums live per warp: a column takes its acc only from  \
               its own warp's slot. */                                     \
            for (int c = 0; c < nchunks; ++c) {                            \
                const float* s0 = part + base + c * nwarps * 34;           \
                float e = __expf(s0[0] - M);                               \
                l += s0[1] * e;                                            \
                const float* sw = part + base + (c * nwarps + mywarp) * 34; \
                acc += sw[2 + (col & 31)] * e;                             \
            }                                                              \
        }                                                                  \
        y[(bi * tq + t) * (n_heads * hd) + hh * hd + col] = l > 0.0f ? acc / l : 0.0f; \
    }                                                                      \
}

// Name order is {K}{V} — matches the cuda.rs dispatch table
// ((kfmt, vfmt) → kernel name). SUF is the K storage, the suffix is V.
#define ATTN_K(SUF, KT, KS)                                                \
    ATTN_AR_V4_PARTIAL(ATTN_M(attn_ar_v4_, SUF, f32), KT, float, KS, 0)    \
    ATTN_AR_V4_PARTIAL(ATTN_M(attn_ar_v4_, SUF, f16), KT, __half, KS, 1)   \
    ATTN_AR_V4_PARTIAL(ATTN_M(attn_ar_v4_, SUF, q8), KT, signed char, KS, 2)

#define ATTN_M(A, B, C) ATTN_M_I(A, B, C)
#define ATTN_M_I(A, B, C) A##B##C

ATTN_K(f32, float, 0)
ATTN_K(f16, __half, 1)
ATTN_K(q8, signed char, 2)

ATTN_AR_V4_COMBINE(attn_ar_v4_combine)

// ─────────── префилл-внимание через тензорные ядра (cuBLAS) ───────────
// Тайловое ядро на FMA-ядрах даёт ~2 TFLOPS — в 50 раз ниже bf16-тензорных
// ядер. Поэтому оценка/сумма разложены на два cuBLAS-GEMM (f16×f16 → f32) с
// материализацией score: для чанков ≤ 2048 токенов буфер (tq×tkv×4 Б) влезает
// в VRAM и это дешевле, чем перечитывать K/V по головам.
//
// Softmax по строке с аддитивной маской → вероятности в f16 (вход второго
// GEMM). Блок — одна строка (запрос одной головы), 256 потоков.
extern "C" __global__ void attn_softmax_mask_f16(const float* __restrict__ sc,
                                                 const float* __restrict__ mask,
                                                 __half* __restrict__ p,
                                                 int cols, int has_mask,
                                                 long long sc_off, long long p_off,
                                                 int stride, int mask_row0,
                                                 int mask_stride) {
    extern __shared__ float red[];
    const int row = blockIdx.x;          // строка = запрос (одна голова)
    // stride — ведущая размерность буфера score/P (tkv, выровненный до 8);
    // значимых столбцов — cols (каузальная граница чанка).
    const float* r = sc + sc_off + (size_t)row * stride;
    __half* o = p + p_off + (size_t)row * stride;
    // Маска [tq, mask_stride]: строка маски — номер запроса (= blockIdx.x).
    const int qrow = (int)blockIdx.x;
    const float* mk = has_mask ? mask + (size_t)(mask_row0 + qrow) * mask_stride : nullptr;
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float s = r[i];
        if (s > -INFINITY && mk) s += mk[i];
        mx = fmaxf(mx, (s > -INFINITY) ? s : -INFINITY);
    }
    red[threadIdx.x] = mx;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) red[threadIdx.x] = fmaxf(red[threadIdx.x], red[threadIdx.x + off]);
        __syncthreads();
    }
    mx = red[0];
    float sum = 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float s = r[i];
        if (mk) s += mk[i];
        sum += (s > -INFINITY) ? __expf(s - mx) : 0.0f;
    }
    red[threadIdx.x] = sum;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) red[threadIdx.x] += red[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = (red[0] > 0.0f) ? 1.0f / red[0] : 0.0f;
    for (int i = threadIdx.x; i < cols; i += blockDim.x) {
        float s = r[i];
        if (mk) s += mk[i];
        o[i] = __float2half((s > -INFINITY) ? __expf(s - mx) * inv : 0.0f);
    }
}

// Копия выхода головы [tq, hd] в срез y[.., hoff..hoff+hd] (y — [tq, ystride]).
extern "C" __global__ void copy_head_f32(float* __restrict__ y,
                                         const float* __restrict__ src,
                                         int tq, int hd, int ystride, int hoff,
                                         long long src_off) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y;
    if (i >= hd || row >= tq) return;
    y[(size_t)row * ystride + (size_t)hoff + i] = src[src_off + (size_t)row * hd + i];
}

// ───────── префилл-внимание тайлами (8 запросов × 64 ключа) ─────────
// attn_ar_v4 написан под декод: каждая пара (запрос, голова) перечитывает
// ВЕСЬ KV-кэш из глобальной памяти — на префилле 4.8K это O(K²) трафика
// (~6 с из 9 с TTFT). Здесь блок = 8 запросов ОДНОЙ головы (8 warp'ов),
// K/V-тайл 64 ключей лежит в shared, softmax онлайн в регистрах:
//   score(lane) = Σ_dim q[dim]·Kt[dim][lane]   (q — broadcast из shared)
//   p = exp(s − m), acc[dim] += p·V[key][dim]  (dim = lane + 32e)
// Kt хранится транспонированным с шагом TK+2: и запись при транспозиции,
// и чтение в скалярном произведении идут без банк-конфликтов.
// Динамическая shared: Kt (hd·(TK+2)·2) + Vt (TK·hd·2); Qs/Ps — статика.
#define ATTN_TK 64
#define ATTN_TQ 16
#define ATTN_QW 2
extern "C" __global__ void attn_prefill_tiled_f16(
    const float* __restrict__ q,      // [tq, nh·hd] f32
    const __half* __restrict__ kc,    // [cap, nkv·hd] f16
    const __half* __restrict__ vc,    // [cap, nkv·hd] f16
    const float* __restrict__ mask,   // [tq, tkv] аддитивная или null
    float* __restrict__ y,            // [tq, nh·hd]
    int tq, int tkv, int nh, int nkv, int hd,
    int q_stride, int kv_stride, int has_mask)
{
    extern __shared__ __half smem[];
    __half* Kt = smem;                          // [hd][TK+2]
    __half* Vt = smem + hd * (ATTN_TK + 2);     // [TK][hd]
    __shared__ float Qs[ATTN_TQ * 256];         // строки запросов (broadcast)
    __shared__ float Ps[ATTN_TQ * ATTN_TK];     // вероятности тайла
    const int h = blockIdx.y;
    const int g = h / (nh / nkv);
    const int q0 = blockIdx.x * ATTN_TQ;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nd = hd >> 5;                     // значений на lane (≤ 8)
    // Два запроса на warp: K/V-тайл в shared читается один раз на ОБА.
    const int qa = q0 + warp * ATTN_QW;

    for (int i = tid; i < ATTN_TQ * hd; i += blockDim.x) {
        const int w = i / hd, d = i - w * hd;
        const int r = q0 + w;
        Qs[w * 256 + d] = (r < tq) ? q[(size_t)r * q_stride + h * hd + d] : 0.0f;
    }
    __syncthreads();

    float acc[ATTN_QW][8];
    float m[ATTN_QW], l[ATTN_QW];
    for (int qi = 0; qi < ATTN_QW; ++qi) {
        m[qi] = -INFINITY;
        l[qi] = 0.0f;
        for (int e = 0; e < 8; ++e) acc[qi][e] = 0.0f;
    }

    for (int k0 = 0; k0 < tkv; k0 += ATTN_TK) {
        // ── загрузка тайлов: uint4 (8 halfs) на поток — 8× меньше
        // инструкций, чем по одному элементу, и полные 128-Б линии.
        {
            const int nvec = (ATTN_TK * hd) >> 3;   // hd кратно 8 (инвариант)
            for (int i = tid; i < nvec; i += blockDim.x) {
                const int base = i * 8;
                const int kk = base / hd;
                const int d0 = base - kk * hd;
                const int key = k0 + kk;
                uint4 kv4 = make_uint4(0, 0, 0, 0), vv4 = kv4;
                if (key < tkv) {
                    kv4 = *(const uint4*)(kc + (size_t)key * kv_stride + g * hd + d0);
                    vv4 = *(const uint4*)(vc + (size_t)key * kv_stride + g * hd + d0);
                }
                const __half* kh = (const __half*)&kv4;
                const __half* vh = (const __half*)&vv4;
                for (int e = 0; e < 8; ++e) {
                    Kt[(d0 + e) * (ATTN_TK + 2) + kk] = kh[e];
                    Vt[kk * hd + d0 + e] = vh[e];
                }
            }
        }
        __syncthreads();
        if (qa < tq) {
            const float scale = 1.0f / sqrtf((float)hd);
            const int k1 = k0 + lane, k2 = k0 + lane + 32;
            const bool in1 = k1 < tkv, in2 = k2 < tkv;
            for (int qi = 0; qi < ATTN_QW; ++qi) {
                const int qt = qa + qi;
                if (qt >= tq) break;
                // ── скалярные произведения: lane = ключ (два ключа на lane),
                // 4 независимых аккумулятора на ключ (ILP против латентности). ──
                float s0a = 0.0f, s0b = 0.0f, s0c = 0.0f, s0d = 0.0f;
                float s1a = 0.0f, s1b = 0.0f, s1c = 0.0f, s1d = 0.0f;
                const float* qr = Qs + (warp * ATTN_QW + qi) * 256;
                const int lane2 = lane + 32;
                for (int d = 0; d < hd; d += 4) {
                    const int a1 = d * (ATTN_TK + 2);
                    const int a2 = a1 + (ATTN_TK + 2);
                    const int a3 = a2 + (ATTN_TK + 2);
                    const int a4 = a3 + (ATTN_TK + 2);
                    const float q0v = qr[d], q1v = qr[d + 1], q2v = qr[d + 2], q3v = qr[d + 3];
                    s0a += q0v * __half2float(Kt[a1 + lane]);
                    s0b += q1v * __half2float(Kt[a2 + lane]);
                    s0c += q2v * __half2float(Kt[a3 + lane]);
                    s0d += q3v * __half2float(Kt[a4 + lane]);
                    s1a += q0v * __half2float(Kt[a1 + lane2]);
                    s1b += q1v * __half2float(Kt[a2 + lane2]);
                    s1c += q2v * __half2float(Kt[a3 + lane2]);
                    s1d += q3v * __half2float(Kt[a4 + lane2]);
                }
                float s0 = ((s0a + s0b) + (s0c + s0d)) * scale;
                float s1 = ((s1a + s1b) + (s1c + s1d)) * scale;
                if (!in1) s0 = -INFINITY;
                else if (has_mask) s0 += mask[(size_t)qt * tkv + k1];
                if (!in2) s1 = -INFINITY;
                else if (has_mask) s1 += mask[(size_t)qt * tkv + k2];
                // ── онлайн-softmax ──
                float mx = fmaxf(s0, s1);
                for (int off = 16; off > 0; off >>= 1)
                    mx = fmaxf(mx, __shfl_xor_sync(0xffffffff, mx, off));
                const float m_new = fmaxf(m[qi], mx);
                const float sc = (m[qi] > -INFINITY) ? __expf(m[qi] - m_new) : 0.0f;
                const float p0 = (s0 > -INFINITY) ? __expf(s0 - m_new) : 0.0f;
                const float p1 = (s1 > -INFINITY) ? __expf(s1 - m_new) : 0.0f;
                float ps = p0 + p1;
                for (int off = 16; off > 0; off >>= 1)
                    ps += __shfl_xor_sync(0xffffffff, ps, off);
                Ps[(warp * ATTN_QW + qi) * ATTN_TK + lane] = p0;
                Ps[(warp * ATTN_QW + qi) * ATTN_TK + lane + 32] = p1;
                l[qi] = l[qi] * sc + ps;
                m[qi] = m_new;
                for (int e = 0; e < nd; ++e) acc[qi][e] *= sc;
            }
            __syncwarp();
            // ── взвешенная сумма V по своим dim (V читается один раз на
            // ATTN_QW запросов) ──
            for (int kk = 0; kk < ATTN_TK; ++kk) {
                float pv[ATTN_QW];
                bool any = false;
                for (int qi = 0; qi < ATTN_QW; ++qi) {
                    pv[qi] = Ps[(warp * ATTN_QW + qi) * ATTN_TK + kk];
                    any |= pv[qi] != 0.0f;
                }
                if (!any) continue;
                const __half* vrow = Vt + kk * hd + lane;
                for (int e = 0; e < nd; ++e) {
                    const float vv = __half2float(vrow[32 * e]);
                    for (int qi = 0; qi < ATTN_QW; ++qi) acc[qi][e] += pv[qi] * vv;
                }
            }
            __syncwarp();
        }
        __syncthreads();
    }
    for (int qi = 0; qi < ATTN_QW; ++qi) {
        const int qt = qa + qi;
        if (qt >= tq) return;
        const float inv = (l[qi] > 0.0f) ? 1.0f / l[qi] : 0.0f;
        for (int e = 0; e < nd; ++e)
            y[(size_t)qt * q_stride + h * hd + lane + 32 * e] = acc[qi][e] * inv;
    }
}

