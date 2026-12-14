// Групповой prefill-GEMM MoE по банку ModelOpt NVFP4 (nvfp4_rg16):
// для каждого эксперта e слоты slots[offs[e]..offs[e+1]) (slot = строка входа/
// выхода; входная строка = slot/div: для gate/up div=top_k → токен slot/top_k,
// для down div=1 → свой слот-вход). Тайл 64 слотов × 128 выходов, BK=32;
// 128 потоков (tx=0..15 по N, ty=0..7 по M), поток считает 8×8=64 выхода:
// 4 FMA на shared-загрузку (против 2 у 4×4) и layout shared [row][BK+1]
// (без банк-конфликтов, в отличие от прежнего [BK][row] с 32-way store).
#define MOG_BM 64
#define MOG_BN 128
#define MOG_BK 32
#define MOG_PAD 33

extern "C" __global__ void moe_grouped_gemm_nvfp4_rg16_f32(
    const float* __restrict__ a,          // [m_in, k]
    const unsigned char* __restrict__ w,  // bank [E, rows, row_bytes]
    const float* __restrict__ gs,         // [E] per-expert global scales
    const float* __restrict__ offs_f,     // [E+1] целые как f32
    const float* __restrict__ slots_f,    // [total] id слотов по группам
    float* __restrict__ c,                // [total, rows]
    int e_count, int rows, int k, int row_bytes, int div, int max_tiles)
{
    const int e = blockIdx.y;
    if (e >= e_count) return;
    const int n0 = blockIdx.x * MOG_BN;
    const int m_tile = blockIdx.z;
    const int start = (int)offs_f[e];
    const int end = (int)offs_f[e + 1];
    const int n_e = end - start;
    const int m0 = m_tile * MOG_BM;
    if (m0 >= n_e) return;
    const int nvalid = (n_e - m0 < MOG_BM) ? (n_e - m0) : MOG_BM;
    __shared__ float As[MOG_BM][MOG_PAD];
    __shared__ float Ws[MOG_BN][MOG_PAD];
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    const float g = gs[e];
    for (int k0 = 0; k0 < k; k0 += MOG_BK) {
        for (int idx = threadIdx.x; idx < MOG_BM * MOG_BK; idx += blockDim.x) {
            const int r = idx / MOG_BK;
            const int j = idx - r * MOG_BK;
            float v = 0.0f;
            if (r < nvalid) {
                const int slot = (int)__ldg(slots_f + start + m0 + r);
                const int src_row = slot / div;
                v = __ldg(a + (size_t)src_row * k + k0 + j);
            }
            As[r][j] = v;
        }
        for (int idx = threadIdx.x; idx < MOG_BN * 2; idx += blockDim.x) {
            const int r = idx >> 1;
            const int blk = idx & 1;
            const int gn = n0 + r;
            if (gn < rows) {
                const unsigned char* base =
                    w + ((size_t)e * rows + gn) * (size_t)row_bytes;
                const unsigned char* sp = base + (size_t)(k >> 1);
                const int b = (k0 >> 4) + blk;
                const unsigned char* wp = base + 8 * b;
                const unsigned int wlo =
                    __ldg(reinterpret_cast<const unsigned int*>(wp));
                const unsigned int whi =
                    __ldg(reinterpret_cast<const unsigned int*>(wp + 4));
                const unsigned long long w8 =
                    (unsigned long long)wlo | ((unsigned long long)whi << 32);
                const float s = fp8_e4m3_to_f32((unsigned int)sp[b]) * g;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned int byte = (unsigned int)(w8 >> (8 * j));
                    Ws[r][blk * 16 + 2 * j] = e2m1_to_f32(byte & 0xF) * s;
                    Ws[r][blk * 16 + 2 * j + 1] = e2m1_to_f32(byte >> 4) * s;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) Ws[r][blk * 16 + j] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < MOG_BK; ++kk) {
            float av[8], bv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) av[i] = As[ty + i * 8][kk];
            #pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = Ws[tx + j * 16][kk];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = ty + i * 8;
        if (r >= nvalid) continue;
        const int slot = (int)slots_f[start + m0 + r];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn = n0 + tx + j * 16;
            if (gn < rows) c[(size_t)slot * rows + gn] = acc[i][j];
        }
    }
}

// Взвешенная сумма слотов экспертов обратно в строки токенов:
// out[tok, col] = Σ_k wts[tok, k] · y[(tok·top_k + k), col].
extern "C" __global__ void moe_slots_combine_f32(
    const float* __restrict__ y,
    const float* __restrict__ wts,
    float* __restrict__ out,
    int t, int top_k, int h)
{
    const size_t total = (size_t)t * h;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / h);
    const int col = (int)(idx - (size_t)tok * h);
    const float* yb = y + (size_t)tok * top_k * h;
    const float* wb = wts + (size_t)tok * top_k;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += wb[k] * yb[(size_t)k * h + col];
    out[idx] = s;
}

// Батчевый слот-GEMV (малое t: верификация спека/декод): один запуск на
// все t токенов, сетка (rows, t), варп на слот-эксперта. Веса читаются те же
// (дубли экспертов между токенами не дедуплицируются), но уходят серийные
// запуски и растёт заполнение GPU.
extern "C" __global__ void moe_experts_mv_slots_batch_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    const float* __restrict__ gs,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int top)
{
    const int row = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (warp >= top) return;
    const int e = (int)ids[tok * top + warp];
    const size_t expert_bytes = (size_t)rows * (size_t)row_bytes;
    const unsigned char* base =
        w + (size_t)e * expert_bytes + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = base + (size_t)(k >> 1);
    const float* xs = x + (size_t)tok * (size_t)k;
    const float g = gs[e];
    const int nb = k >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < nb; b += 64) {
        a0 += nvfp4_rg16_block(base, sp, xs, b, g);
        const int b2 = b + 32;
        if (b2 < nb) a1 += nvfp4_rg16_block(base, sp, xs, b2, g);
    }
    float acc = a0 + a1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[((size_t)tok * top + warp) * rows + row] = acc;
    }
}

// Батчевый multi-x слот-GEMV (down-проекция): вход строки = слот; блок
// обрабатывает 8 слотов, сетка (rows, ceil(slots/8)).
extern "C" __global__ void moe_experts_mv_slots_multi_batch_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    const float* __restrict__ gs,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int slots)
{
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.y * 8 + warp;
    if (s >= slots) return;
    const int e = (int)ids[s];
    const size_t expert_bytes = (size_t)rows * (size_t)row_bytes;
    const unsigned char* base =
        w + (size_t)e * expert_bytes + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = base + (size_t)(k >> 1);
    const float* xs = x + (size_t)s * (size_t)k;
    const float g = gs[e];
    const int nb = k >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < nb; b += 64) {
        a0 += nvfp4_rg16_block(base, sp, xs, b, g);
        const int b2 = b + 32;
        if (b2 < nb) a1 += nvfp4_rg16_block(base, sp, xs, b2, g);
    }
    float acc = a0 + a1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[(size_t)s * rows + row] = acc;
}
