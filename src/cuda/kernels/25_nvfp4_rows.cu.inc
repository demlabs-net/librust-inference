// ── 25_nvfp4_rows ──
// Плотные веса в NVFP4-раскладке строк: [k/2 байт E2M1 (2 веса/байт)] +
// [k/16 байт E4M3-скейлов на 16-блок] + [f32 row_scale] + выравнивание до 16.
// row_bytes = align16(9k/16 + 4). Декод — теми же e2m1_to_f32 /
// fp8_e4m3_to_f32 (16_quant_common), что у экспертов.

template <bool SILU>
__device__ __forceinline__ void nvfp4_rows_multi_body(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int row_bytes, int m, int row0, float c)
{
    const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const int lane = threadIdx.x & 31;
    if (row >= n) return;
    const unsigned char* wp = w + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = wp + (size_t)(k >> 1);
    const float g = *reinterpret_cast<const float*>(sp + (size_t)(k >> 4));
    const int nb = k >> 4;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const unsigned long long w8 =
            *reinterpret_cast<const unsigned long long*>(wp + (size_t)b * 8);
        const float sc = fp8_e4m3_to_f32((unsigned int)sp[b]) * g;
        float wf[16];
        e2m1x16_to_f32_scaled(w8, sc, wf);
        for (int t = 0; t < m; ++t) {
            const float* xb = x + (size_t)(row0 + t) * (size_t)k + (size_t)b * 16;
            const float4 x0 = *reinterpret_cast<const float4*>(xb);
            const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
            const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
            const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
            const float* f0 = reinterpret_cast<const float*>(&x0);
            const float* f1 = reinterpret_cast<const float*>(&x1);
            const float* f2 = reinterpret_cast<const float*>(&x2);
            const float* f3 = reinterpret_cast<const float*>(&x3);
            float s = 0.0f;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                s += wf[q] * f0[q] + wf[4 + q] * f1[q] +
                     wf[8 + q] * f2[q] + wf[12 + q] * f3[q];
            }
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
            if (SILU) {
                const float v = a * c;
                y[(size_t)(row0 + t - 1) * (size_t)n + (size_t)row] = v / (1.0f + expf(-v));
            } else {
                y[(size_t)(row0 + t - 1) * (size_t)n + (size_t)row] = a;
            }
        }
    }
}

extern "C" __global__ void gemv_nvfp4_rows_multi_f32(
    const float* __restrict__ x, const unsigned char* __restrict__ w,
    float* __restrict__ y, int n, int k, int row_bytes, int m, int row0)
{
    nvfp4_rows_multi_body<false>(x, w, y, n, k, row_bytes, m, row0, 1.0f);
}

extern "C" __global__ void gemv_nvfp4_rows_multi_scale_silu_f32(
    const float* __restrict__ x, const unsigned char* __restrict__ w,
    float* __restrict__ y, int n, int k, int row_bytes, int m, int row0, float c)
{
    nvfp4_rows_multi_body<true>(x, w, y, n, k, row_bytes, m, row0, c);
}

template <bool SILU>
__device__ __forceinline__ void nvfp4_rows_small_n_body(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    float* __restrict__ y,
    int n, int k, int row_bytes, int m, int row0, float c,
    float* sh)
{
    const int row = blockIdx.x;
    if (row >= n) return;
    const int tid = threadIdx.x;
    const unsigned char* wp = w + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = wp + (size_t)(k >> 1);
    const float g = *reinterpret_cast<const float*>(sp + (size_t)(k >> 4));
    const int nb = k >> 4;
    float acc[8];
    #pragma unroll
    for (int t = 0; t < 8; ++t) acc[t] = 0.0f;
    for (int b = tid; b < nb; b += blockDim.x) {
        const unsigned long long w8 =
            *reinterpret_cast<const unsigned long long*>(wp + (size_t)b * 8);
        const float sc = fp8_e4m3_to_f32((unsigned int)sp[b]) * g;
        float wf[16];
        e2m1x16_to_f32_scaled(w8, sc, wf);
        #pragma unroll
        for (int t = 0; t < 8; ++t) {
            if (t < m) {
                const float* xb = x + (size_t)(row0 + t) * (size_t)k + (size_t)b * 16;
                const float4 x0 = *reinterpret_cast<const float4*>(xb);
                const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
                const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
                const float* f0 = reinterpret_cast<const float*>(&x0);
                const float* f1 = reinterpret_cast<const float*>(&x1);
                const float* f2 = reinterpret_cast<const float*>(&x2);
                const float* f3 = reinterpret_cast<const float*>(&x3);
                float s = 0.0f;
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    s += wf[q] * f0[q] + wf[4 + q] * f1[q] +
                         wf[8 + q] * f2[q] + wf[12 + q] * f3[q];
                }
                acc[t] += s;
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

extern "C" __global__ void gemv_nvfp4_rows_small_n_f32(
    const float* __restrict__ x, const unsigned char* __restrict__ w,
    float* __restrict__ y, int n, int k, int row_bytes, int m, int row0)
{
    __shared__ float sh[8 * 8];
    nvfp4_rows_small_n_body<false>(x, w, y, n, k, row_bytes, m, row0, 1.0f, sh);
}

extern "C" __global__ void gemv_nvfp4_rows_small_n_scale_silu_f32(
    const float* __restrict__ x, const unsigned char* __restrict__ w,
    float* __restrict__ y, int n, int k, int row_bytes, int m, int row0, float c)
{
    __shared__ float sh[8 * 8];
    nvfp4_rows_small_n_body<true>(x, w, y, n, k, row_bytes, m, row0, c, sh);
}

// Раскрытие NVFP4-строк в bf16 row-major для prefill (cuBLAS bf16).
extern "C" __global__ void dequant_nvfp4_rows_bf16(
    const unsigned char* __restrict__ w,
    __nv_bfloat16* __restrict__ out,
    int rows, int k, int row_bytes)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (long long)rows * (long long)k) return;
    const int row = (int)(idx / (long long)k);
    const int col = (int)(idx - (long long)row * (long long)k);
    const unsigned char* wp = w + (size_t)row * (size_t)row_bytes;
    const int b = col >> 4;
    const int nib = col & 15;
    const unsigned char by = wp[(size_t)b * 8 + (size_t)(nib >> 1)];
    const unsigned int code = (nib & 1) ? (unsigned int)(by >> 4) : (unsigned int)(by & 0xF);
    const float g = *reinterpret_cast<const float*>(
        wp + (size_t)(k >> 1) + (size_t)(k >> 4));
    const float sc = fp8_e4m3_to_f32((unsigned int)wp[(size_t)(k >> 1) + (size_t)b]) * g;
    out[idx] = __float2bfloat16(e2m1_to_f32(code) * sc);
}
