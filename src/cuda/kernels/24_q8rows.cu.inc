// ── 24_q8rows ──
// Плотные int8-веса в row-major раскладке: q[r·k + c] = round(w/s)",
// скейл на 32-блока s[r·(k/32) + kb] (f32). Горячий путь decode/verify:
// GEMV по строкам (один варп на строку, либо блок на строку для малых n),
// активации f32, без приведения активации к bf16. Для m>8 — dequant в bf16
// и cuBLAS (prefill), см. dequant_q8rows_bf16.

__device__ __forceinline__ float q8rows_dot16(const uint4& wv, const float* xp) {
    const signed char* q = reinterpret_cast<const signed char*>(&wv);
    const float4* xf = reinterpret_cast<const float4*>(xp);
    const float4 f0 = xf[0];
    const float4 f1 = xf[1];
    const float4 f2 = xf[2];
    const float4 f3 = xf[3];
    const float* p0 = reinterpret_cast<const float*>(&f0);
    const float* p1 = reinterpret_cast<const float*>(&f1);
    const float* p2 = reinterpret_cast<const float*>(&f2);
    const float* p3 = reinterpret_cast<const float*>(&f3);
    float s = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        s += (float)q[j] * p0[j] + (float)q[4 + j] * p1[j] +
             (float)q[8 + j] * p2[j] + (float)q[12 + j] * p3[j];
    }
    return s;
}

template <bool SILU>
__device__ __forceinline__ void q8rows_multi_body(
    const float* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ s,
    float* __restrict__ y,
    int n, int k, int m, int row0, float c)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const int nchunks = k >> 4;
    const int nblk = k >> 5;
    const signed char* wrow = w + (size_t)row * (size_t)k;
    const float* srow = s + (size_t)row * (size_t)nblk;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int ch = lane; ch < nchunks; ch += 32) {
        const float sc = srow[ch >> 1];
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (size_t)ch * 16);
        for (int t = 0; t < m; ++t) {
            const float* xt = x + (size_t)(row0 + t) * (size_t)k + (size_t)ch * 16;
            acc[t] += sc * q8rows_dot16(wv, xt);
        }
    }
    #pragma unroll
    for (int t = 8; t > 0; --t) {
        if (t > m) continue;
        float a = acc[t - 1];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) {
            if (SILU) {
                const float v = a * c;
                y[(size_t)(row0 + t - 1) * (size_t)n + (size_t)row] = v / (1.0f + expf(-v));
            } else {
                y[(size_t)(row0 + t - 1) * (size_t)n + (size_t)row] = a;
            }
        }
    }
}

extern "C" __global__ void gemv_q8rows_multi_f32(
    const float* __restrict__ x, const signed char* __restrict__ w,
    const float* __restrict__ s, float* __restrict__ y,
    int n, int k, int m, int row0)
{
    q8rows_multi_body<false>(x, w, s, y, n, k, m, row0, 1.0f);
}

extern "C" __global__ void gemv_q8rows_multi_scale_silu_f32(
    const float* __restrict__ x, const signed char* __restrict__ w,
    const float* __restrict__ s, float* __restrict__ y,
    int n, int k, int m, int row0, float c)
{
    q8rows_multi_body<true>(x, w, s, y, n, k, m, row0, c);
}

template <bool SILU>
__device__ __forceinline__ void q8rows_small_n_body(
    const float* __restrict__ x,
    const signed char* __restrict__ w,
    const float* __restrict__ s,
    float* __restrict__ y,
    int n, int k, int m, int row0, float c,
    float* sh)
{
    const int row = blockIdx.x;
    if (row >= n) return;
    const int tid = threadIdx.x;
    const int nchunks = k >> 4;
    const int nblk = k >> 5;
    const signed char* wrow = w + (size_t)row * (size_t)k;
    const float* srow = s + (size_t)row * (size_t)nblk;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int ch = tid; ch < nchunks; ch += blockDim.x) {
        const float sc = srow[ch >> 1];
        const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (size_t)ch * 16);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < m) {
                const float* xt = x + (size_t)(row0 + t) * (size_t)k + (size_t)ch * 16;
                acc[t] += sc * q8rows_dot16(wv, xt);
            }
        }
    }
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int nwarps = blockDim.x >> 5;
    #pragma unroll
    for (int t = 0; t < 8; ++t) {
        if (t >= m) continue;
        float a = acc[t];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) a += __shfl_down_sync(0xffffffffu, a, off);
        if (lane == 0) sh[warp * 8 + t] = a;
    }
    __syncthreads();
    if ((int)tid < m) {
        const int t = (int)tid;
        float a = 0.0f;
        for (int ww = 0; ww < nwarps; ++ww) a += sh[ww * 8 + t];
        if (SILU) {
            const float v = a * c;
            y[(size_t)(row0 + t) * (size_t)n + (size_t)row] = v / (1.0f + expf(-v));
        } else {
            y[(size_t)(row0 + t) * (size_t)n + (size_t)row] = a;
        }
    }
}

extern "C" __global__ void gemv_q8rows_small_n_f32(
    const float* __restrict__ x, const signed char* __restrict__ w,
    const float* __restrict__ s, float* __restrict__ y,
    int n, int k, int m, int row0)
{
    __shared__ float sh[8 * 8];
    q8rows_small_n_body<false>(x, w, s, y, n, k, m, row0, 1.0f, sh);
}

extern "C" __global__ void gemv_q8rows_small_n_scale_silu_f32(
    const float* __restrict__ x, const signed char* __restrict__ w,
    const float* __restrict__ s, float* __restrict__ y,
    int n, int k, int m, int row0, float c)
{
    __shared__ float sh[8 * 8];
    q8rows_small_n_body<true>(x, w, s, y, n, k, m, row0, c, sh);
}



// Раскрытие int8-строки в bf16 row-major для prefill-пути (cuBLAS bf16).
extern "C" __global__ void dequant_q8rows_bf16(
    const signed char* __restrict__ q,
    const float* __restrict__ s,
    __nv_bfloat16* __restrict__ w,
    long long n, int k)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const long long row = idx / (long long)k;
    const int col = (int)(idx - row * (long long)k);
    const int nblk = k >> 5;
    const float sc = s[row * (long long)nblk + (col >> 5)];
    w[idx] = __float2bfloat16((float)q[idx] * sc);
}
