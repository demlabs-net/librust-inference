// ── 26_i8row ──
// W8A8 per-row: активация f32 [m,k] → int8 + один f32-скейл на строку;
// веса int8 row-major + скейл на выходную строку; GEMM — cuBLAS INT8
// tensor cores (int32-выход), депост-скейл и опциональный silu — здесь.

extern "C" __global__ void quant_i8_rowwise_f32(
    const float* __restrict__ x,
    signed char* __restrict__ q,
    float* __restrict__ scale,
    int rows, int k)
{
    __shared__ float sh[256];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)r * (size_t)k;
    float mx = 0.0f;
    for (int i = tid; i < k; i += blockDim.x) {
        const float v = fabsf(xr[i]);
        if (v > mx) mx = v;
    }
    sh[tid] = mx;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (tid < off) {
            const float v = sh[tid + off];
            if (v > sh[tid]) sh[tid] = v;
        }
        __syncthreads();
    }
    const float s = (sh[0] > 0.0f) ? (sh[0] / 127.0f) : 1.0f;
    signed char* qr = q + (size_t)r * (size_t)k;
    const float inv = 1.0f / s;
    for (int i = tid; i < k; i += blockDim.x) {
        float v = roundf(xr[i] * inv);
        v = fminf(fmaxf(v, -127.0f), 127.0f);
        qr[i] = (signed char)(int)v;
    }
    if (tid == 0) scale[r] = s;
}

extern "C" __global__ void dequant_i8_gemm_f32(
    const int* __restrict__ c32,
    const float* __restrict__ xscale,
    const float* __restrict__ wscale,
    float* __restrict__ out,
    int m, int n, int silu, float cscale)
{
    const size_t total = (size_t)m * (size_t)n;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int t = (int)(idx / (size_t)n);
    const int r = (int)(idx - (size_t)t * (size_t)n);
    float v = (float)c32[idx] * xscale[t] * wscale[r];
    if (silu) {
        v *= cscale;
        v = v / (1.0f + expf(-v));
    }
    out[idx] = v;
}

// Раскрытие int8-строк (per-row scale) в bf16 row-major для prefill-фолбэка.
extern "C" __global__ void dequant_i8row_bf16(
    const signed char* __restrict__ q,
    const float* __restrict__ scale,
    __nv_bfloat16* __restrict__ w,
    long long n, int k)
{
    const long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n) return;
    const long long row = idx / (long long)k;
    w[idx] = __float2bfloat16((float)q[idx] * scale[row]);
}
