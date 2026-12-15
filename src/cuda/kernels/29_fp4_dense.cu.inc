// ── 29_fp4_dense ──
// Плотные NVFP4 GEMM через cuBLASLt block-scaled (W4A4, динамический
// per-tensor amax активации): amax → квантизация активации → alpha на
// устройстве (pointer mode DEVICE) → cublasLtMatmul.

__device__ __forceinline__ size_t fp4d_scale_off(int r, int b, int bk) {
    const int tr = r >> 7;
    const int o = r & 127;
    const int tb = b >> 2;
    const int ib = b & 3;
    return (size_t)tr * ((size_t)(bk >> 2) * 512u) + (size_t)tb * 512u
         + (size_t)((o & 31) * 16 + ((o >> 5) * 4) + ib);
}

extern "C" __global__ void fp4d_amax_f32(
    const float* __restrict__ x, int n, float* __restrict__ out)
{
    __shared__ float sh[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = blockDim.x * gridDim.x;
    const int nv = n >> 2;
    float mx = 0.0f;
    const float4* xv = reinterpret_cast<const float4*>(x);
    for (int i = blockIdx.x * blockDim.x + tid; i < nv; i += stride) {
        const float4 v = xv[i];
        mx = fmaxf(mx, fabsf(v.x));
        mx = fmaxf(mx, fabsf(v.y));
        mx = fmaxf(mx, fabsf(v.z));
        mx = fmaxf(mx, fabsf(v.w));
    }
    for (int i = (nv << 2) + blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        mx = fmaxf(mx, fabsf(x[i]));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) sh[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) m = fmaxf(m, sh[w]);
        atomicMax(reinterpret_cast<unsigned int*>(out), __float_as_uint(m));
    }
}

extern "C" __global__ void fp4d_amax_bf16(
    const __nv_bfloat16* __restrict__ x, int n, float* __restrict__ out)
{
    __shared__ float sh[8];
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int stride = blockDim.x * gridDim.x;
    const int nv = n >> 3;
    float mx = 0.0f;
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (int i = blockIdx.x * blockDim.x + tid; i < nv; i += stride) {
        const uint4 u = xv[i];
        const __nv_bfloat16* b = reinterpret_cast<const __nv_bfloat16*>(&u);
        #pragma unroll
        for (int j = 0; j < 8; ++j) mx = fmaxf(mx, fabsf(__bfloat162float(b[j])));
    }
    for (int i = (nv << 3) + blockIdx.x * blockDim.x + tid; i < n; i += stride) {
        mx = fmaxf(mx, fabsf(__bfloat162float(x[i])));
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        mx = fmaxf(mx, __shfl_down_sync(0xffffffffu, mx, off));
    if (lane == 0) sh[warp] = mx;
    __syncthreads();
    if (tid == 0) {
        float m = 0.0f;
        for (int w = 0; w < (int)(blockDim.x >> 5); ++w) m = fmaxf(m, sh[w]);
        atomicMax(reinterpret_cast<unsigned int*>(out), __float_as_uint(m));
    }
}

extern "C" __global__ void fp4d_alpha_f32(
    const float* __restrict__ amax_ptr, float w_gs, float* __restrict__ alpha)
{
    *alpha = (*amax_ptr) * (w_gs * (1.0f / 2688.0f));
}

extern "C" __global__ void fp4d_quant_dyn_f32(
    const float* __restrict__ x,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    int m, int k, const float* __restrict__ amax_ptr)
{
    const int row = blockIdx.x;
    if (row >= m) return;
    const float gmax = *amax_ptr;
    const int bk = k >> 4;
    const int hk = k >> 1;
    const float* xr = x + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    const float inv_scale = gmax > 0.0f ? 2688.0f / gmax : 0.0f;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        float v[16];
        const float4* xb = reinterpret_cast<const float4*>(xr + 16 * b);
        const float4 v0 = xb[0], v1 = xb[1], v2 = xb[2], v3 = xb[3];
        v[0]=v0.x; v[1]=v0.y; v[2]=v0.z; v[3]=v0.w;
        v[4]=v1.x; v[5]=v1.y; v[6]=v1.z; v[7]=v1.w;
        v[8]=v2.x; v[9]=v2.y; v[10]=v2.z; v[11]=v2.w;
        v[12]=v3.x; v[13]=v3.y; v[14]=v3.z; v[15]=v3.w;
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
        unsigned char sc = 0;
        unsigned long long w8 = 0ull;
        if (gmax > 0.0f && amax > 0.0f) {
            sc = lt_e4m3_code(amax * (inv_scale * (1.0f / 6.0f)));
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = inv_scale / sf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4)) << (8 * i);
                }
            }
        }
        sout[fp4d_scale_off(row, b, bk)] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}

extern "C" __global__ void fp4d_quant_dyn_bf16(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    int m, int k, const float* __restrict__ amax_ptr)
{
    const int row = blockIdx.x;
    if (row >= m) return;
    const float gmax = *amax_ptr;
    const int bk = k >> 4;
    const int hk = k >> 1;
    const __nv_bfloat16* xr = x + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    const float inv_scale = gmax > 0.0f ? 2688.0f / gmax : 0.0f;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = __bfloat162float(xr[16 * b + j]);
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
        unsigned char sc = 0;
        unsigned long long w8 = 0ull;
        if (gmax > 0.0f && amax > 0.0f) {
            sc = lt_e4m3_code(amax * (inv_scale * (1.0f / 6.0f)));
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = inv_scale / sf;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4)) << (8 * i);
                }
            }
        }
        sout[fp4d_scale_off(row, b, bk)] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}
