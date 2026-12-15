// Hyper-connections Qwen4 (hc_count потоков остатка): свёртка потоков в один
// вход блока и раскладка выхода блока обратно по потокам (M2.cuda).

// y[i, j] = Σ_{c<groups} x[i*groups + c, j]  (X [rows, D], Y [rows/groups, D])
extern "C" __global__ void sum_rows_grouped_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int d, int groups)
{
    const int i = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= rows / groups || j >= d) return;
    float acc = 0.0f;
    for (int c = 0; c < groups; ++c) acc += x[(size_t)(i * groups + c) * d + j];
    y[(size_t)i * d + j] = acc;
}

// То же с масштабом результата (HC: mixed = mean потоков одним ядром).
extern "C" __global__ void sum_rows_grouped_scaled_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int rows, int d, int groups, float scale)
{
    const int i = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (i >= rows / groups || j >= d) return;
    float acc = 0.0f;
    for (int c = 0; c < groups; ++c) acc += x[(size_t)(i * groups + c) * d + j];
    y[(size_t)i * d + j] = acc * scale;
}

// y[t, c*D + k] = block[t, k] * w[t, c]  (block [T, D], w [T, groups])
extern "C" __global__ void hc_scatter_f32(
    const float* __restrict__ block,
    const float* __restrict__ w,
    float* __restrict__ y,
    int t, int d, int groups)
{
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    const int total = t * groups * d;
    if (idx >= total) return;
    const int tt = idx / (groups * d);
    const int rem = idx - tt * groups * d;
    const int c = rem / d;
    const int k = rem - c * d;
    y[idx] = block[(size_t)tt * d + k] * w[(size_t)tt * groups + c];
}

// Групповая RMSNorm Qwen4: x [rows, width] режется на группы по `group`
// (hc-поток/голова), каждая нормализуется отдельно, затем умножается на вес.
// `one_plus` = 1 — вес 1-центрированный (y = n·(1+w)), как у Qwen4ExpTextRMSNorm;
// 0 — обычный (GDN-норма). Нужно hyper-connections и PLE (вес пер-потоковый,
// поэтому отдельным ядром, а не rmsnorm с общим весом на строку).
extern "C" __global__ void rmsnorm_grouped_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows, int width, int group, float eps, int one_plus)
{
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    extern __shared__ float sh[];
    const int base = r * width + g * group;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = x[base + i];
        ss += v * v;
    }
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float wi = w[g * group + i];
        const float ww = one_plus ? (1.0f + wi) : wi;
        y[base + i] = x[base + i] * inv * ww;
    }
}

// RMSNorm по группам с выходом в bf16 (HC prefill: normed идёт только в
// bf16-потребители — вдвое меньше трафика, без cast-ядра).
extern "C" __global__ void rmsnorm_grouped_bf16_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int rows, int width, int group, float eps, int one_plus)
{
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    extern __shared__ float sh[];
    const int base = r * width + g * group;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = x[base + i];
        ss += v * v;
    }
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / (float)group + eps);
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float wi = w[g * group + i];
        const float ww = one_plus ? (1.0f + wi) : wi;
        y[base + i] = __float2bfloat16(x[base + i] * inv * ww);
    }
}

// Gather строк FP8 E4M3 (таблица PLE): y[r, j] = e4m3(table[idx[r]*d + j]).
// Таблица держится сырыми байтами (CudaPacked fmt=19): 160M×128 f32 не влезли бы.
extern "C" __global__ void embedding_f8e4m3_f32(
    const unsigned int* __restrict__ idx,
    const unsigned char* __restrict__ table,
    float* __restrict__ y,
    int n, int d)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    const int r = i / d;
    const int j = i - r * d;
    y[i] = fp8_e4m3_to_f32((unsigned int)table[(size_t)idx[r] * d + j]);
}

// Qwen4 residual-потоки: сразу писать embed-строку во все hc потоков
// (out[tt, c*d+j] = table[id, j]) — без D2H/H2D-круга и хост-копии.
extern "C" __global__ void embedding_hc_f32(
    const unsigned int* __restrict__ idx,
    const float* __restrict__ table,
    float* __restrict__ y,
    int n, int d, int hc)
{
    const int tt = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (tt >= n || j >= d) return;
    const int id = (int)idx[tt];
    const float v = table[(size_t)id * (size_t)d + (size_t)j];
    const int width = hc * d;
    for (int c = 0; c < hc; ++c) {
        y[(size_t)tt * (size_t)width + (size_t)c * (size_t)d + (size_t)j] = v;
    }
}

// HC up-проекция + sigmoid_mul + сумма потоков: для j (0..h-1) и всех t
// токенов смешивает hc потоков up-веса [width, lowrank] без промежуточных
// mix/prod [t,width]. Вес читается один раз на блок (не на токен).
template <int MT>
__device__ __forceinline__ void hc_up_mix_impl_bf16(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ up,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int m, int width, int h, int hc, int lowrank)
{
    extern __shared__ float sh[];
    const int nchunks = lowrank >> 3;
    // SoA [tt][q][chunk]: лейн читает sh[(tt*8+q)*nchunks + lane] —
    // соседние лейны попадают в соседние банки без конфликтов.
    for (int i = threadIdx.x; i < m * lowrank; i += blockDim.x) {
        const int tt = i / lowrank;
        const int rem = i - tt * lowrank;
        const int ch = rem >> 3;
        const int q = rem & 7;
        sh[(tt * 8 + q) * nchunks + ch] = ds[i];
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const int j = blockIdx.x * warps + warp;
    if (j >= h) return;
    float acc[4][MT];
    #pragma unroll
    for (int c = 0; c < 4; ++c)
        #pragma unroll
        for (int tt = 0; tt < MT; ++tt) acc[c][tt] = 0.0f;
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        if (c >= hc) break;
        const __nv_bfloat16* wrow =
            up + (size_t)(c * h + j) * (size_t)lowrank;
        for (int ch = lane; ch < nchunks; ch += 32) {
            const uint4 wv = *reinterpret_cast<const uint4*>(wrow + (size_t)ch * 8);
            const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&wv);
            float wf[8];
            #pragma unroll
            for (int q = 0; q < 8; ++q) wf[q] = __bfloat162float(bh[q]);
            #pragma unroll
            for (int tt = 0; tt < MT; ++tt) {
                if (tt < m) {
                    const float* dsp = sh + (size_t)(tt * 8) * (size_t)nchunks + (size_t)ch;
                    float s = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        s += wf[q] * dsp[(size_t)q * (size_t)nchunks];
                    }
                    acc[c][tt] += s;
                }
            }
        }
    }
    #pragma unroll
    for (int tt = 0; tt < MT; ++tt) {
        if (tt >= m) break;
        float total = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            if (c >= hc) break;
            float a = acc[c][tt];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                a += __shfl_down_sync(0xffffffffu, a, off);
            }
            if (lane == 0) {
                const float nn = normed[(size_t)tt * (size_t)width + (size_t)c * (size_t)h + (size_t)j];
                total += (1.0f / (1.0f + expf(-a))) * nn;
            }
        }
        if (lane == 0) {
            mixed[(size_t)tt * (size_t)h + (size_t)j] = total / (float)hc;
        }
    }
}

#define DEFINE_HC_UP_MIX_KERNEL(NAME, MT)                                      \
extern "C" __global__ void NAME(                                               \
    const float* __restrict__ ds,                                              \
    const __nv_bfloat16* __restrict__ up,                                      \
    const float* __restrict__ normed,                                          \
    float* __restrict__ mixed,                                                 \
    int t, int width, int h, int hc, int lowrank)                              \
{                                                                              \
    hc_up_mix_impl_bf16<MT>(ds, up, normed, mixed, t, width, h, hc, lowrank);  \
}

DEFINE_HC_UP_MIX_KERNEL(hc_up_mix_t1_bf16_f32, 1)
DEFINE_HC_UP_MIX_KERNEL(hc_up_mix_t8_bf16_f32, 8)

// HC up-mix epilogue (prefill): mixed = (1/hc)·Σ_c sigmoid(mix[t,c·h+j])·normed[t,c·h+j].
extern "C" __global__ void hc_mix_sigmoid_sum_f32(
    const float* __restrict__ mix,
    const float* __restrict__ normed,
    float* __restrict__ mixed,
    int t, int width, int h, int hc)
{
    const size_t total = (size_t)t * (size_t)h;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const float* mb = mix + (size_t)tok * (size_t)width + (size_t)col;
    const float* nb = normed + (size_t)tok * (size_t)width + (size_t)col;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = (size_t)c * (size_t)h;
        s += (1.0f / (1.0f + expf(-mb[off]))) * nb[off];
    }
    mixed[idx] = s / (float)hc;
}

// То же, normed в bf16 (HC prefill).
extern "C" __global__ void hc_mix_sigmoid_sum_normbf16_f32(
    const float* __restrict__ mix,
    const __nv_bfloat16* __restrict__ normed,
    float* __restrict__ mixed,
    int t, int width, int h, int hc)
{
    const size_t total = (size_t)t * (size_t)h;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const float* mb = mix + (size_t)tok * (size_t)width + (size_t)col;
    const __nv_bfloat16* nb = normed + (size_t)tok * (size_t)width + (size_t)col;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = (size_t)c * (size_t)h;
        s += (1.0f / (1.0f + expf(-mb[off]))) * __bfloat162float(nb[off]);
    }
    mixed[idx] = s / (float)hc;
}

// HC inject: inj[c] = 2·sigmoid((normed·inject_w[c])/hc);
// out[t, c*h+j] = x[t, c*h+j] + block[t,h j]·inj[c]. Один блок на токен,
// 8 варпов: по 2 варпа на поток (float4 normed × 4 bf16 веса), затем
// векторизованное обновление потоков.
extern "C" __global__ void hc_inject_add_f32(
    const float* __restrict__ normed,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ x,
    const float* __restrict__ block,
    float* __restrict__ out,
    int t, int h, int hc)
{
    __shared__ float sh[8];
    __shared__ float sinj[4];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h;
    const float* nrow = normed + (size_t)tt * (size_t)width;
    const float* xrow = x + (size_t)tt * (size_t)width;
    const float* brow = block + (size_t)tt * (size_t)h;
    float* orow = out + (size_t)tt * (size_t)width;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp < 2 * hc) {
        const int c = warp >> 1;
        const int half = warp & 1;
        const int seg = width >> 1;
        const int lo = half * seg;
        const int hi = lo + seg;
        const __nv_bfloat16* wrow = inject_w + (size_t)c * (size_t)width;
        float acc = 0.0f;
        for (int i = lo + lane * 4; i < hi; i += 128) {
            const float4 nv = *reinterpret_cast<const float4*>(nrow + i);
            const uint2 wv = *reinterpret_cast<const uint2*>(wrow + i);
            const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wv);
            const float* nf = reinterpret_cast<const float*>(&nv);
            acc += nf[0] * __bfloat162float(wh[0]) +
                   nf[1] * __bfloat162float(wh[1]) +
                   nf[2] * __bfloat162float(wh[2]) +
                   nf[3] * __bfloat162float(wh[3]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) sh[warp] = acc;
    }
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        const int c = threadIdx.x;
        const float s = sh[2 * c] + sh[2 * c + 1];
        sinj[c] = 2.0f / (1.0f + expf(-(s / (float)hc)));
    }
    __syncthreads();
    for (int i = (int)threadIdx.x * 4; i < width; i += (int)blockDim.x * 4) {
        const int c = i / h;
        const int j = i - c * h;
        const float4 xv = *reinterpret_cast<const float4*>(xrow + i);
        const float* xf = reinterpret_cast<const float*>(&xv);
        const float sc = sinj[c];
        float4 ov;
        ov.x = xf[0] + brow[j] * sc;
        ov.y = xf[1] + brow[j + 1] * sc;
        ov.z = xf[2] + brow[j + 2] * sc;
        ov.w = xf[3] + brow[j + 3] * sc;
        *reinterpret_cast<float4*>(orow + i) = ov;
    }
}

// HC inject с bf16-normed (HC prefill): те же вычисления, normed читается
// как bf16 (4 значения = 8 байт).
extern "C" __global__ void hc_inject_add_normbf16_f32(
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ x,
    const float* __restrict__ block,
    float* __restrict__ out,
    int t, int h, int hc)
{
    __shared__ float sh[8];
    __shared__ float sinj[4];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h;
    const __nv_bfloat16* nrow = normed + (size_t)tt * (size_t)width;
    const float* xrow = x + (size_t)tt * (size_t)width;
    const float* brow = block + (size_t)tt * (size_t)h;
    float* orow = out + (size_t)tt * (size_t)width;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    if (warp < 2 * hc) {
        const int c = warp >> 1;
        const int half = warp & 1;
        const int seg = width >> 1;
        const int lo = half * seg;
        const int hi = lo + seg;
        const __nv_bfloat16* wrow = inject_w + (size_t)c * (size_t)width;
        float acc = 0.0f;
        for (int i = lo + lane * 4; i < hi; i += 128) {
            const uint2 nv = *reinterpret_cast<const uint2*>(nrow + i);
            const uint2 wv = *reinterpret_cast<const uint2*>(wrow + i);
            const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
            const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wv);
            acc += __bfloat162float(nh[0]) * __bfloat162float(wh[0]) +
                   __bfloat162float(nh[1]) * __bfloat162float(wh[1]) +
                   __bfloat162float(nh[2]) * __bfloat162float(wh[2]) +
                   __bfloat162float(nh[3]) * __bfloat162float(wh[3]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
        if (lane == 0) sh[warp] = acc;
    }
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        const int c = threadIdx.x;
        const float s = sh[2 * c] + sh[2 * c + 1];
        sinj[c] = 2.0f / (1.0f + expf(-(s / (float)hc)));
    }
    __syncthreads();
    for (int i = (int)threadIdx.x * 4; i < width; i += (int)blockDim.x * 4) {
        const int c = i / h;
        const int j = i - c * h;
        const float4 xv = *reinterpret_cast<const float4*>(xrow + i);
        const float* xf = reinterpret_cast<const float*>(&xv);
        const float sc = sinj[c];
        float4 ov;
        ov.x = xf[0] + brow[j] * sc;
        ov.y = xf[1] + brow[j + 1] * sc;
        ov.z = xf[2] + brow[j + 2] * sc;
        ov.w = xf[3] + brow[j + 3] * sc;
        *reinterpret_cast<float4*>(orow + i) = ov;
    }
}
