// ── 27_moe_lt ──
// Активационная квантизация NVFP4 (ModelOpt W4A4, static input_scale) для
// cuBLASLt FP4 block-scaled GEMM экспертов, сборка строк в групповом порядке,
// тайловая укладка скейлов (128 outer × 4 inner blocks) и combine MoE.

__device__ __forceinline__ unsigned char lt_e4m3_code(float v) {
    if (!(v > 0.0f)) return 0;
    if (v >= 448.0f) return 0x7eu;
    const unsigned bits = __float_as_uint(v);
    const int exp = (int)((bits >> 23) & 0xffu) - 127;
    if (exp < -6) {
        const float q = rintf(v * 512.0f);
        return (unsigned char)(q >= 8.0f ? 0x08 : (int)q);
    }
    unsigned e = (unsigned)(exp + 7);
    unsigned m = (bits >> 20) & 7u;
    const unsigned rem = bits & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (m & 1u))) m++;
    if (m >= 8u) { m -= 8u; e++; }
    if (e > 15u || (e == 15u && m >= 7u)) return 0x7eu;
    return (unsigned char)((e << 3) | m);
}

__device__ __forceinline__ float lt_e4m3_decode(unsigned b) {
    const int exp = (int)((b >> 3) & 15u);
    const float man = (float)(b & 7u);
    const float v = exp == 0 ? man * 0.001953125f
                             : (1.0f + man * 0.125f) * exp2f((float)(exp - 7));
    return (b & 0x80u) ? -v : v;
}

__device__ __forceinline__ unsigned lt_e2m1_code(float v) {
    const float m = fabsf(v);
    unsigned code = (unsigned)(m > 0.25f) + (unsigned)(m >= 0.75f)
                  + (unsigned)(m > 1.25f) + (unsigned)(m >= 1.75f)
                  + (unsigned)(m > 2.5f) + (unsigned)(m >= 3.5f)
                  + (unsigned)(m > 5.0f);
    if (v < 0.0f) code |= 8u;
    return code;
}

// Квантизация строк f32 [nrows, k] в E2M1-пары + E4M3-скейлы (row-major
// скейлы [nrows, k/16]), статический input_scale (ModelOpt NVFP4 W4A4).
extern "C" __global__ void nvfp4_quant_rows_f32(
    const float* __restrict__ x,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    int nrows, int k, float input_scale)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int bk = k >> 4;
    const int hk = k >> 1;
    const float* xr = x + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    unsigned char* sr = sout + (size_t)row * (size_t)bk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xr + 16 * b);
        float v[16];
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
        if (amax > 0.0f) {
            sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / input_scale);
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = 1.0f / (sf * input_scale);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4)) << (8 * i);
                }
            }
        }
        sr[b] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}

// То же для bf16-активаций (HC mixed в bf16 на prefill).
extern "C" __global__ void nvfp4_quant_rows_bf16_f32(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    int nrows, int k, float input_scale)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int bk = k >> 4;
    const int hk = k >> 1;
    const __nv_bfloat16* xr = x + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    unsigned char* sr = sout + (size_t)row * (size_t)bk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        float v[16];
        #pragma unroll
        for (int j = 0; j < 16; ++j) v[j] = __bfloat162float(xr[16 * b + j]);
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
        unsigned char sc = 0;
        unsigned long long w8 = 0ull;
        if (amax > 0.0f) {
            sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / input_scale);
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = 1.0f / (sf * input_scale);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4)) << (8 * i);
                }
            }
        }
        sr[b] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}

// Смещение байта скейла в тайловой раскладке cuBLASLt (VEC16_UE4M3):
// outer row r (внутри эксперта), inner block b, bk кратен 4.
__device__ __forceinline__ size_t lt_tiled_scale_off(int e, int r, int b, int bk,
                                                     const float* pad_off_f) {
    const size_t base = (size_t)(int)pad_off_f[e] * (size_t)bk;
    const int tr = r >> 7;
    const int o = r & 127;
    const int tb = b >> 2;
    const int ib = b & 3;
    return base + (size_t)tr * ((size_t)(bk >> 2) * 512u)
         + (size_t)tb * 512u
         + (size_t)((o & 31) * 16 + ((o >> 5) * 4) + ib);
}

__device__ __forceinline__ int lt_find_expert(const float* offs, int e_count, int pos) {
    int lo = 0, hi = e_count - 1;
    while (lo < hi) {
        const int mid = (lo + hi + 1) >> 1;
        if ((int)offs[mid] <= pos) lo = mid; else hi = mid - 1;
    }
    return lo;
}

// Квантизация строк [nrows, k] в групповом порядке (down-проекция): скейлы
// пишутся сразу в тайловый срез эксперта.
extern "C" __global__ void nvfp4_quant_rows_tiled_f32(
    const float* __restrict__ x,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    const float* __restrict__ offs_f,
    const float* __restrict__ pad_off_f,
    int nrows, int k, int e_count, float input_scale)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int e = lt_find_expert(offs_f, e_count, row);
    const int r = row - (int)offs_f[e];
    const int bk = k >> 4;
    const int hk = k >> 1;
    const float* xr = x + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        const float4* xb = reinterpret_cast<const float4*>(xr + 16 * b);
        float v[16];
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
        if (amax > 0.0f) {
            sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / input_scale);
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = 1.0f / (sf * input_scale);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4)) << (8 * i);
                }
            }
        }
        sout[lt_tiled_scale_off(e, r, b, bk, pad_off_f)] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}

// Сборка прокачанных строк активации в групповом порядке по slots_f:
// qout[p] = qsrc[slot/div], скейлы — в тайловый срез эксперта.
extern "C" __global__ void nvfp4_gather_quant(
    const unsigned char* __restrict__ qsrc,
    const unsigned char* __restrict__ ssrc,
    const float* __restrict__ slots_f,
    const float* __restrict__ offs_f,
    const float* __restrict__ pad_off_f,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    int total, int k, int div, int e_count)
{
    const int p = blockIdx.x;
    if (p >= total) return;
    const int bk = k >> 4;
    const int hk = k >> 1;
    const int slot = (int)slots_f[p];
    const int src = slot / div;
    const unsigned long long* qs =
        reinterpret_cast<const unsigned long long*>(qsrc + (size_t)src * (size_t)hk);
    unsigned long long* qd =
        reinterpret_cast<unsigned long long*>(qout + (size_t)p * (size_t)hk);
    const int nw = hk >> 3;
    for (int i = threadIdx.x; i < nw; i += blockDim.x) qd[i] = qs[i];
    const int e = lt_find_expert(offs_f, e_count, p);
    const int r = p - (int)offs_f[e];
    const unsigned char* srow = ssrc + (size_t)src * (size_t)bk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        sout[lt_tiled_scale_off(e, r, b, bk, pad_off_f)] = srow[b];
    }
}

// Combine группового выхода MoE: out[tok,h] = shared + Σ_k wts·down[inv[slot],:].
extern "C" __global__ void moe_combine_grouped_add_f32(
    const float* __restrict__ down,
    const float* __restrict__ wts,
    const float* __restrict__ inv,
    const float* __restrict__ shared,
    float* __restrict__ out,
    int t, int top, int h)
{
    const size_t total = (size_t)t * (size_t)h;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const float* wb = wts + (size_t)tok * (size_t)top;
    float s = shared[idx];
    for (int k = 0; k < top; ++k) {
        const int pos = (int)inv[(size_t)tok * (size_t)top + k];
        s += wb[k] * down[(size_t)pos * (size_t)h + (size_t)col];
    }
    out[idx] = s;
}

// silu(gate)*up с bf16-выходами cuBLASLt (prefill MoE: вчетверо меньше
// трафика gate/up, чем f32).
extern "C" __global__ void lt_silu_mul2_bf16_f32(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __bfloat162float(gate[i]);
    out[i] = (g / (1.0f + __expf(-g))) * __bfloat162float(up[i]);
}

// Combine с bf16 down-выходом экспертов (f32 accumulate в out).
// Combine слотов + shared-эксперт одним ядром: shared-масштаб
// (sdown·sigmoid(x·gate_w)) считается на месте, без промежуточного
// shared [t,h] (экономит 2×33 МБ на слой).
extern "C" __global__ void moe_combine_grouped_add_bf16down_sdownscale_f32(
    const __nv_bfloat16* __restrict__ down,
    const float* __restrict__ wts,
    const float* __restrict__ inv,
    const float* __restrict__ sdown,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    float* __restrict__ out,
    int t, int top, int h)
{
    __shared__ float sh[256];
    const int tok = blockIdx.x;
    if (tok >= t) return;
    const int tid = threadIdx.x;
    const __nv_bfloat16* xr = x + (size_t)tok * (size_t)h;
    float acc = 0.0f;
    for (int i = tid; i < h; i += 256) {
        acc += __bfloat162float(xr[i]) * __bfloat162float(gate_w[i]);
    }
    sh[tid] = acc;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    const float scale = 1.0f / (1.0f + expf(-sh[0]));
    const float* sd = sdown + (size_t)tok * (size_t)h;
    const float* wb = wts + (size_t)tok * (size_t)top;
    float* orow = out + (size_t)tok * (size_t)h;
    for (int col = tid; col < h; col += 256) {
        float s = sd[col] * scale;
        for (int k = 0; k < top; ++k) {
            const int pos = (int)inv[(size_t)tok * (size_t)top + k];
            s += wb[k] * __bfloat162float(
                down[(size_t)pos * (size_t)h + (size_t)col]);
        }
        orow[col] = s;
    }
}

extern "C" __global__ void moe_combine_grouped_add_bf16down_f32(
    const __nv_bfloat16* __restrict__ down,
    const float* __restrict__ wts,
    const float* __restrict__ inv,
    const float* __restrict__ shared,
    float* __restrict__ out,
    int t, int top, int h)
{
    const size_t total = (size_t)t * (size_t)h;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const float* wb = wts + (size_t)tok * (size_t)top;
    float s = shared[idx];
    for (int k = 0; k < top; ++k) {
        const int pos = (int)inv[(size_t)tok * (size_t)top + k];
        s += wb[k] * __bfloat162float(down[(size_t)pos * (size_t)h + (size_t)col]);
    }
    out[idx] = s;
}


extern "C" __global__ void lt_silu_mul2_bf16_bf16out(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = __bfloat162float(gate[i]);
    const float v = (g / (1.0f + __expf(-g))) * __bfloat162float(up[i]);
    out[i] = __float2bfloat16(v);
}

// Квантизация строк bf16 [nrows,k] в групповом порядке (down): скейлы в
// тайловый срез эксперта (act хранится bf16 — вдвое меньше трафика).
extern "C" __global__ void nvfp4_quant_rows_tiled_bf16_f32(
    const __nv_bfloat16* __restrict__ x,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    const float* __restrict__ offs_f,
    const float* __restrict__ pad_off_f,
    int nrows, int k, int e_count, float input_scale)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int e = lt_find_expert(offs_f, e_count, row);
    const int r = row - (int)offs_f[e];
    const int bk = k >> 4;
    const int hk = k >> 1;
    const __nv_bfloat16* xr = x + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) v[i] = __bfloat162float(xr[16 * b + i]);
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
        unsigned char sc = 0;
        unsigned long long w8 = 0ull;
        if (amax > 0.0f) {
            sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / input_scale);
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = 1.0f / (sf * input_scale);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4)) << (8 * i);
                }
            }
        }
        sout[lt_tiled_scale_off(e, r, b, bk, pad_off_f)] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}

// Fused silu(gate)*up → bf16 ─round─→ NVFP4 quant (down-активация):
// убирает материализацию act [nrows, k] bf16. Округление в bf16 перед
// квантизацией совпадает с отдельным lt_silu_mul2 + quant.
extern "C" __global__ void lt_silu_quant_rows_tiled_bf16_f32(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    const float* __restrict__ offs_f,
    const float* __restrict__ pad_off_f,
    int nrows, int k, int e_count, float input_scale)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int e = lt_find_expert(offs_f, e_count, row);
    const int r = row - (int)offs_f[e];
    const int bk = k >> 4;
    const int hk = k >> 1;
    const __nv_bfloat16* gr = gate + (size_t)row * (size_t)k;
    const __nv_bfloat16* ur = up + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = 16 * b + i;
            const float g = __bfloat162float(gr[idx]);
            const float u = __bfloat162float(ur[idx]);
            const float val = (g / (1.0f + __expf(-g))) * u;
            v[i] = __bfloat162float(__float2bfloat16(val));
        }
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
        unsigned char sc = 0;
        unsigned long long w8 = 0ull;
        if (amax > 0.0f) {
            sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / input_scale);
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = 1.0f / (sf * input_scale);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4)) << (8 * i);
                }
            }
        }
        sout[lt_tiled_scale_off(e, r, b, bk, pad_off_f)] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}
