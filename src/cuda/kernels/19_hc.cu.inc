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
    const int base = r * width + g * group;
    // Горячий путь HC: group=2048, 256 потоков → 2 float4 на поток.
    // x читается ОДИН раз (раньше дважды), редукция по варпам через shfl,
    // запись bf16 упакованными парами. Значения держим в регистрах.
    if (group == 2048 && blockDim.x == 256) {
        const int q = (int)threadIdx.x * 4;
        const float4 a0 = *reinterpret_cast<const float4*>(x + base + q);
        const float4 a1 = *reinterpret_cast<const float4*>(x + base + q + 1024);
        float ss = a0.x * a0.x + a0.y * a0.y + a0.z * a0.z + a0.w * a0.w
                 + a1.x * a1.x + a1.y * a1.y + a1.z * a1.z + a1.w * a1.w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, off);
        __shared__ float wsum[8];
        const int warp = (int)threadIdx.x >> 5;
        const int lane = (int)threadIdx.x & 31;
        if (lane == 0) wsum[warp] = ss;
        __syncthreads();
        if (threadIdx.x < 32) {
            float v = (threadIdx.x < 8) ? wsum[threadIdx.x] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (threadIdx.x == 0) wsum[0] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(wsum[0] / 2048.0f + eps);
        const float* wp = w + g * 2048;
        const float4 w0 = *reinterpret_cast<const float4*>(wp + q);
        const float4 w1 = *reinterpret_cast<const float4*>(wp + q + 1024);
        const float s0 = one_plus ? 1.0f : 0.0f;
        const float k = inv;
        __nv_bfloat16* yp = y + base + q;
        uint2 p0, p1;
        __nv_bfloat162 h0 = __floats2bfloat162_rn(a0.x * k * (s0 + w0.x), a0.y * k * (s0 + w0.y));
        __nv_bfloat162 h1 = __floats2bfloat162_rn(a0.z * k * (s0 + w0.z), a0.w * k * (s0 + w0.w));
        __nv_bfloat162 h2 = __floats2bfloat162_rn(a1.x * k * (s0 + w1.x), a1.y * k * (s0 + w1.y));
        __nv_bfloat162 h3 = __floats2bfloat162_rn(a1.z * k * (s0 + w1.z), a1.w * k * (s0 + w1.w));
        p0.x = *reinterpret_cast<unsigned*>(&h0);
        p0.y = *reinterpret_cast<unsigned*>(&h1);
        p1.x = *reinterpret_cast<unsigned*>(&h2);
        p1.y = *reinterpret_cast<unsigned*>(&h3);
        *reinterpret_cast<uint2*>(yp) = p0;
        *reinterpret_cast<uint2*>(yp + 1024) = p1;
        return;
    }
    extern __shared__ float sh[];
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
                total += (1.0f / (1.0f + __expf(-a))) * nn;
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
    if ((h & 3) == 0) {
        const size_t total4 = total >> 2;
        const size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= total4) return;
        const size_t idx = i4 << 2;
        const int tok = (int)(idx / (size_t)h);
        const int col = (int)(idx - (size_t)tok * (size_t)h);
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int c = 0; c < hc; ++c) {
            const size_t off = (size_t)tok * (size_t)width + (size_t)c * (size_t)h + (size_t)col;
            const float4 m = *reinterpret_cast<const float4*>(mix + off);
            const float4 n = *reinterpret_cast<const float4*>(normed + off);
            s.x += (1.0f / (1.0f + __expf(-m.x))) * n.x;
            s.y += (1.0f / (1.0f + __expf(-m.y))) * n.y;
            s.z += (1.0f / (1.0f + __expf(-m.z))) * n.z;
            s.w += (1.0f / (1.0f + __expf(-m.w))) * n.w;
        }
        const float inv = 1.0f / (float)hc;
        s.x *= inv; s.y *= inv; s.z *= inv; s.w *= inv;
        *reinterpret_cast<float4*>(mixed + idx) = s;
        return;
    }
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const float* mb = mix + (size_t)tok * (size_t)width + (size_t)col;
    const float* nb = normed + (size_t)tok * (size_t)width + (size_t)col;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = (size_t)c * (size_t)h;
        s += (1.0f / (1.0f + __expf(-mb[off]))) * nb[off];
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
    if ((h & 3) == 0) {
        const size_t total4 = total >> 2;
        const size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= total4) return;
        const size_t idx = i4 << 2;
        const int tok = (int)(idx / (size_t)h);
        const int col = (int)(idx - (size_t)tok * (size_t)h);
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int c = 0; c < hc; ++c) {
            const size_t off = (size_t)tok * (size_t)width + (size_t)c * (size_t)h + (size_t)col;
            const float4 m = *reinterpret_cast<const float4*>(mix + off);
            const uint2 nv = *reinterpret_cast<const uint2*>(normed + off);
            const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
            s.x += (1.0f / (1.0f + __expf(-m.x))) * __bfloat162float(nh[0]);
            s.y += (1.0f / (1.0f + __expf(-m.y))) * __bfloat162float(nh[1]);
            s.z += (1.0f / (1.0f + __expf(-m.z))) * __bfloat162float(nh[2]);
            s.w += (1.0f / (1.0f + __expf(-m.w))) * __bfloat162float(nh[3]);
        }
        const float inv = 1.0f / (float)hc;
        s.x *= inv; s.y *= inv; s.z *= inv; s.w *= inv;
        *reinterpret_cast<float4*>(mixed + idx) = s;
        return;
    }
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const float* mb = mix + (size_t)tok * (size_t)width + (size_t)col;
    const __nv_bfloat16* nb = normed + (size_t)tok * (size_t)width + (size_t)col;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = (size_t)c * (size_t)h;
        s += (1.0f / (1.0f + __expf(-mb[off]))) * __bfloat162float(nb[off]);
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
        sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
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
        sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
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


// ── bf16-остаток (prefill): x хранится bf16, вдвое меньше трафика HC/inject ──
extern "C" __global__ void embedding_hc_bf16(
    const unsigned int* __restrict__ idx,
    const float* __restrict__ table,
    __nv_bfloat16* __restrict__ y,
    int n, int d, int hc)
{
    const int tt = blockIdx.x;
    const int j = blockIdx.y * blockDim.x + threadIdx.x;
    if (tt >= n || j >= d) return;
    const int id = (int)idx[tt];
    const __nv_bfloat16 v = __float2bfloat16(table[(size_t)id * (size_t)d + (size_t)j]);
    const int width = hc * d;
    for (int c = 0; c < hc; ++c) {
        y[(size_t)tt * (size_t)width + (size_t)c * (size_t)d + (size_t)j] = v;
    }
}

extern "C" __global__ void add_f32_to_bf16_f32(
    const __nv_bfloat16* __restrict__ a,
    const float* __restrict__ b,
    __nv_bfloat16* __restrict__ out,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = __float2bfloat16(__bfloat162float(a[i]) + b[i]);
}

extern "C" __global__ void rmsnorm_grouped_bf16in_f32(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int rows, int width, int group, float eps, int one_plus)
{
    const int r = blockIdx.x;
    const int g = blockIdx.y;
    const int base = r * width + g * group;
    if (group == 2048 && blockDim.x == 256) {
        const int q = (int)threadIdx.x * 4;
        const uint2 b0 = *reinterpret_cast<const uint2*>(x + base + q);
        const uint2 b1 = *reinterpret_cast<const uint2*>(x + base + q + 1024);
        const __nv_bfloat16* p0 = reinterpret_cast<const __nv_bfloat16*>(&b0);
        const __nv_bfloat16* p1 = reinterpret_cast<const __nv_bfloat16*>(&b1);
        const float a0x = __bfloat162float(p0[0]), a0y = __bfloat162float(p0[1]);
        const float a0z = __bfloat162float(p0[2]), a0w = __bfloat162float(p0[3]);
        const float a1x = __bfloat162float(p1[0]), a1y = __bfloat162float(p1[1]);
        const float a1z = __bfloat162float(p1[2]), a1w = __bfloat162float(p1[3]);
        float ss = a0x * a0x + a0y * a0y + a0z * a0z + a0w * a0w
                 + a1x * a1x + a1y * a1y + a1z * a1z + a1w * a1w;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            ss += __shfl_down_sync(0xffffffffu, ss, off);
        __shared__ float wsum[8];
        const int warp = (int)threadIdx.x >> 5;
        const int lane = (int)threadIdx.x & 31;
        if (lane == 0) wsum[warp] = ss;
        __syncthreads();
        if (threadIdx.x < 32) {
            float v = (threadIdx.x < 8) ? wsum[threadIdx.x] : 0.0f;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (threadIdx.x == 0) wsum[0] = v;
        }
        __syncthreads();
        const float inv = rsqrtf(wsum[0] / 2048.0f + eps);
        const float* wp = w + g * 2048;
        const float4 w0 = *reinterpret_cast<const float4*>(wp + q);
        const float4 w1 = *reinterpret_cast<const float4*>(wp + q + 1024);
        const float s0 = one_plus ? 1.0f : 0.0f;
        __nv_bfloat16* yp = y + base + q;
        uint2 o0, o1;
        __nv_bfloat162 h0 = __floats2bfloat162_rn(a0x * inv * (s0 + w0.x), a0y * inv * (s0 + w0.y));
        __nv_bfloat162 h1 = __floats2bfloat162_rn(a0z * inv * (s0 + w0.z), a0w * inv * (s0 + w0.w));
        __nv_bfloat162 h2 = __floats2bfloat162_rn(a1x * inv * (s0 + w1.x), a1y * inv * (s0 + w1.y));
        __nv_bfloat162 h3 = __floats2bfloat162_rn(a1z * inv * (s0 + w1.z), a1w * inv * (s0 + w1.w));
        o0.x = *reinterpret_cast<unsigned*>(&h0);
        o0.y = *reinterpret_cast<unsigned*>(&h1);
        o1.x = *reinterpret_cast<unsigned*>(&h2);
        o1.y = *reinterpret_cast<unsigned*>(&h3);
        *reinterpret_cast<uint2*>(yp) = o0;
        *reinterpret_cast<uint2*>(yp + 1024) = o1;
        return;
    }
    extern __shared__ float sh[];
    float ss = 0.0f;
    for (int i = threadIdx.x; i < group; i += blockDim.x) {
        const float v = __bfloat162float(x[base + i]);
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
        y[base + i] = __float2bfloat16(__bfloat162float(x[base + i]) * inv * ww);
    }
}

extern "C" __global__ void hc_inject_add_bf16res_f32(
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ inject_w,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ block,
    __nv_bfloat16* __restrict__ out,
    int t, int h, int hc)
{
    __shared__ float sh[8];
    __shared__ float sinj[4];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h;
    const __nv_bfloat16* nrow = normed + (size_t)tt * (size_t)width;
    const __nv_bfloat16* xrow = x + (size_t)tt * (size_t)width;
    const float* brow = block + (size_t)tt * (size_t)h;
    __nv_bfloat16* orow = out + (size_t)tt * (size_t)width;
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
        sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
    }
    __syncthreads();
    for (int i = (int)threadIdx.x * 4; i < width; i += (int)blockDim.x * 4) {
        const int c = i / h;
        const int j = i - c * h;
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + i);
        const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const float sc = sinj[c];
        __nv_bfloat162 h0 = __floats2bfloat162_rn(
            __bfloat162float(xh[0]) + brow[j] * sc,
            __bfloat162float(xh[1]) + brow[j + 1] * sc);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(
            __bfloat162float(xh[2]) + brow[j + 2] * sc,
            __bfloat162float(xh[3]) + brow[j + 3] * sc);
        uint2 ov;
        ov.x = *reinterpret_cast<unsigned*>(&h0);
        ov.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(orow + i) = ov;
    }
}


// Fused HC up-проекция + sigmoid*mix-sum на bf16-MMA:
// up_c[r,j] = ds[r,:] · W_up[c*h+j,:]^T (K=lowrank=256);
// mixed[r,j] = (1/hc) Σ_c sigmoid(up_c[r,j]) * normed[r, c*h+j].
// Убирает запись/чтение промежуточного mix [t, hc*h] и отдельное ядро mix.
// Блок: 32 строк токенов × 32 j (h/32 по y), 2 варпа по 16 строк.
#define HC_UP_PADK 264
__device__ __forceinline__ void hc_mma_bf16_m16n8k16(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void hc_up_mix_tile_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr)
{
    extern __shared__ __nv_bfloat16 hc_smem[];
    __nv_bfloat16* As = hc_smem;
    __nv_bfloat16* Ws = hc_smem + 32 * HC_UP_PADK;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 32;
    const int jtile = blockIdx.y * 32;
    if (row0 >= t || jtile >= h || lr != 256) return;
    const int width = hc * h;
    // A: ds [32, 256] f32 -> bf16 shared с паддингом строки.
    for (int idx = tid; idx < 32 * lr; idx += 64) {
        const int r = idx / lr;
        const int k = idx - r * lr;
        const int gr = row0 + r;
        const float v = (gr < t) ? ds[(size_t)gr * lr + k] : 0.0f;
        As[r * HC_UP_PADK + k] = __float2bfloat16_rn(v);
    }
    __syncthreads();
    float mix_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) mix_acc[i] = 0.0f;
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int ra_local = warp * 16 + cr;
    const int ra_glob = row0 + ra_local;
    const int rb_glob = ra_glob + 8;
    for (int c = 0; c < hc; ++c) {
        for (int idx = tid; idx < 32 * lr; idx += 64) {
            const int r = idx / lr;
            const int k = idx - r * lr;
            const int wr = c * h + jtile + r;
            Ws[r * HC_UP_PADK + k] = w[(size_t)wr * lr + k];
        }
        __syncthreads();
        float acc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 256; ks += 16) {
            const int kc = ks + cc;
            const unsigned* ar0 = (const unsigned*)(As + ra_local * HC_UP_PADK + kc);
            const unsigned* ar1 = (const unsigned*)(As + (ra_local + 8) * HC_UP_PADK + kc);
            const unsigned a0 = ar0[0], a2 = ar0[4];
            const unsigned a1 = ar1[0], a3 = ar1[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const unsigned* br =
                    (const unsigned*)(Ws + (nt * 8 + cr) * HC_UP_PADK + kc);
                hc_mma_bf16_m16n8k16(&acc[nt * 4], a0, a1, a2, a3, br[0], br[4]);
            }
        }
        // sigmoid(acc) * normed_c -> mix_acc
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j = jtile + nt * 8 + cc;
            const int col = c * h + j;
            if (ra_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(
                    normed + (size_t)ra_glob * width + col);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                mix_acc[nt * 4 + 0] += (1.0f / (1.0f + __expf(-acc[nt * 4 + 0])))
                    * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 1] += (1.0f / (1.0f + __expf(-acc[nt * 4 + 1])))
                    * __bfloat162float(nh[1]);
            }
            if (rb_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(
                    normed + (size_t)rb_glob * width + col);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                mix_acc[nt * 4 + 2] += (1.0f / (1.0f + __expf(-acc[nt * 4 + 2])))
                    * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 3] += (1.0f / (1.0f + __expf(-acc[nt * 4 + 3])))
                    * __bfloat162float(nh[1]);
            }
        }
        __syncthreads();
    }
    const float inv = 1.0f / (float)hc;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int j = jtile + nt * 8 + cc;
        if (ra_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(
                mix_acc[nt * 4 + 0] * inv, mix_acc[nt * 4 + 1] * inv);
            *reinterpret_cast<__nv_bfloat162*>(
                mixed + (size_t)ra_glob * h + j) = o;
        }
        if (rb_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(
                mix_acc[nt * 4 + 2] * inv, mix_acc[nt * 4 + 3] * inv);
            *reinterpret_cast<__nv_bfloat162*>(
                mixed + (size_t)rb_glob * h + j) = o;
        }
    }
}

// Fused HC up+mix v2: блок 128 токенов × J_ITERS*32 j-колонок (8 варпов).
#define HC2_PADK 264
__device__ __forceinline__ void hc2_mma_bf16_m16n8k16(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void hc_up_mix_tile128_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr, int j_iters)
{
    extern __shared__ __align__(16) unsigned char hc2_smem[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(hc2_smem);
    __nv_bfloat16* Ws = As + 128 * HC2_PADK;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row0 = blockIdx.x * 128;
    const int jb0 = blockIdx.y * j_iters * 32;
    if (row0 >= t || lr != 256) return;
    const int width = hc * h;
    for (int i = tid; i < 128 * 256 / 4; i += 256) {
        const int r = i >> 6;
        const int c4 = (i & 63) << 2;
        const int gr = row0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < t) {
            v = *reinterpret_cast<const float4*>(
                ds + (size_t)gr * (size_t)lr + c4);
        }
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<unsigned*>(&h0);
        u.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(As + r * HC2_PADK + c4) = u;
    }
    __syncthreads();
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int ra_local = warp * 16 + cr;
    const int ra_glob = row0 + ra_local;
    const int rb_glob = ra_glob + 8;
    const float inv = 1.0f / (float)hc;
    for (int jt = 0; jt < j_iters; ++jt) {
        const int jtile = jb0 + jt * 32;
        if (jtile >= h) break;
        float mix_acc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) mix_acc[i] = 0.0f;
        for (int c = 0; c < hc; ++c) {
            for (int i = tid; i < 32 * 32; i += 256) {
                const int wr = i >> 5;
                const int k0 = (i & 31) << 3;
                const uint4 u = *reinterpret_cast<const uint4*>(
                    w + (size_t)(c * h + jtile + wr) * (size_t)lr + k0);
                *reinterpret_cast<uint4*>(Ws + wr * HC2_PADK + k0) = u;
            }
            __syncthreads();
            float acc[16];
            #pragma unroll
            for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 256; ks += 16) {
                const int kc = ks + cc;
                const unsigned* ar0 = reinterpret_cast<const unsigned*>(
                    As + ra_local * HC2_PADK + kc);
                const unsigned* ar1 = reinterpret_cast<const unsigned*>(
                    As + (ra_local + 8) * HC2_PADK + kc);
                const unsigned a0 = ar0[0], a2 = ar0[4];
                const unsigned a1 = ar1[0], a3 = ar1[4];
                #pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const unsigned* br = reinterpret_cast<const unsigned*>(
                        Ws + (nt * 8 + cr) * HC2_PADK + kc);
                    hc2_mma_bf16_m16n8k16(&acc[nt * 4], a0, a1, a2, a3,
                                          br[0], br[4]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int j = jtile + nt * 8 + cc;
                const int col = c * h + j;
                if (ra_glob < t) {
                    const unsigned nv = *reinterpret_cast<const unsigned*>(
                        normed + (size_t)ra_glob * (size_t)width + col);
                    const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                    float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 0]));
                    float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 1]));
                    mix_acc[nt * 4 + 0] += (1.0f / (1.0f + __expf(-u0)))
                        * __bfloat162float(nh[0]);
                    mix_acc[nt * 4 + 1] += (1.0f / (1.0f + __expf(-u1)))
                        * __bfloat162float(nh[1]);
                }
                if (rb_glob < t) {
                    const unsigned nv = *reinterpret_cast<const unsigned*>(
                        normed + (size_t)rb_glob * (size_t)width + col);
                    const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                    float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 2]));
                    float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 3]));
                    mix_acc[nt * 4 + 2] += (1.0f / (1.0f + __expf(-u0)))
                        * __bfloat162float(nh[0]);
                    mix_acc[nt * 4 + 3] += (1.0f / (1.0f + __expf(-u1)))
                        * __bfloat162float(nh[1]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j = jtile + nt * 8 + cc;
            if (ra_glob < t) {
                __nv_bfloat162 o = __floats2bfloat162_rn(
                    mix_acc[nt * 4 + 0] * inv, mix_acc[nt * 4 + 1] * inv);
                *reinterpret_cast<__nv_bfloat162*>(
                    mixed + (size_t)ra_glob * (size_t)h + j) = o;
            }
            if (rb_glob < t) {
                __nv_bfloat162 o = __floats2bfloat162_rn(
                    mix_acc[nt * 4 + 2] * inv, mix_acc[nt * 4 + 3] * inv);
                *reinterpret_cast<__nv_bfloat162*>(
                    mixed + (size_t)rb_glob * (size_t)h + j) = o;
            }
        }
    }
}

// Fused HC up+mix v3: блок 64 токена × 32 j (2 варпа делят j по 16),
// 8 варпов (4 группы строк × 2 j-половины), shared ровно 50688 Б →
// 2 блока/SM (16 варпов/SM). A ds[64,256] в shared, W-тайл [32,256].
extern "C" __global__ void hc_up_mix_tile64_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr, int j_iters)
{
    extern __shared__ __align__(16) unsigned char hc3_smem[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(hc3_smem);
    __nv_bfloat16* Ws = As + 64 * HC2_PADK;
    const int tid = threadIdx.x;         // 0..255
    const int warp = tid >> 5;           // 0..7
    const int lane = tid & 31;
    const int rg = warp >> 1;            // 0..3 группа 16 строк
    const int jsplit = warp & 1;         // 0..1 половина j-тайла (16)
    const int row0 = blockIdx.x * 64;
    const int jb0 = blockIdx.y * j_iters * 32;
    if (row0 >= t || lr != 256) return;
    const int width = hc * h;
    for (int i = tid; i < 64 * 256 / 4; i += 256) {
        const int r = i >> 6;
        const int c4 = (i & 63) << 2;
        const int gr = row0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < t) {
            v = *reinterpret_cast<const float4*>(
                ds + (size_t)gr * (size_t)lr + c4);
        }
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<unsigned*>(&h0);
        u.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(As + r * HC2_PADK + c4) = u;
    }
    __syncthreads();
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int ra_local = rg * 16 + cr;
    const int ra_glob = row0 + ra_local;
    const int rb_glob = ra_glob + 8;
    const float inv = 1.0f / (float)hc;
    for (int jt = 0; jt < j_iters; ++jt) {
        const int jtile = jb0 + jt * 32;
        if (jtile >= h) break;
        float mix_acc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) mix_acc[i] = 0.0f;
        for (int c = 0; c < hc; ++c) {
            for (int i = tid; i < 32 * 32; i += 256) {
                const int wr = i >> 5;
                const int k0 = (i & 31) << 3;
                const uint4 u = *reinterpret_cast<const uint4*>(
                    w + (size_t)(c * h + jtile + wr) * (size_t)lr + k0);
                *reinterpret_cast<uint4*>(Ws + wr * HC2_PADK + k0) = u;
            }
            __syncthreads();
            float acc[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 256; ks += 16) {
                const int kc = ks + cc;
                const unsigned* ar0 = reinterpret_cast<const unsigned*>(
                    As + ra_local * HC2_PADK + kc);
                const unsigned* ar1 = reinterpret_cast<const unsigned*>(
                    As + (ra_local + 8) * HC2_PADK + kc);
                const unsigned a0 = ar0[0], a2 = ar0[4];
                const unsigned a1 = ar1[0], a3 = ar1[4];
                #pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const unsigned* br = reinterpret_cast<const unsigned*>(
                        Ws + (jsplit * 16 + nt * 8 + cr) * HC2_PADK + kc);
                    hc2_mma_bf16_m16n8k16(&acc[nt * 4], a0, a1, a2, a3,
                                          br[0], br[4]);
                }
            }
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int j = jtile + jsplit * 16 + nt * 8 + cc;
                const int col = c * h + j;
                if (ra_glob < t) {
                    const unsigned nv = *reinterpret_cast<const unsigned*>(
                        normed + (size_t)ra_glob * (size_t)width + col);
                    const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                    float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 0]));
                    float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 1]));
                    mix_acc[nt * 4 + 0] += (1.0f / (1.0f + __expf(-u0)))
                        * __bfloat162float(nh[0]);
                    mix_acc[nt * 4 + 1] += (1.0f / (1.0f + __expf(-u1)))
                        * __bfloat162float(nh[1]);
                }
                if (rb_glob < t) {
                    const unsigned nv = *reinterpret_cast<const unsigned*>(
                        normed + (size_t)rb_glob * (size_t)width + col);
                    const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                    float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 2]));
                    float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 3]));
                    mix_acc[nt * 4 + 2] += (1.0f / (1.0f + __expf(-u0)))
                        * __bfloat162float(nh[0]);
                    mix_acc[nt * 4 + 3] += (1.0f / (1.0f + __expf(-u1)))
                        * __bfloat162float(nh[1]);
                }
            }
            __syncthreads();
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int j = jtile + jsplit * 16 + nt * 8 + cc;
            if (ra_glob < t) {
                __nv_bfloat162 o = __floats2bfloat162_rn(
                    mix_acc[nt * 4 + 0] * inv, mix_acc[nt * 4 + 1] * inv);
                *reinterpret_cast<__nv_bfloat162*>(
                    mixed + (size_t)ra_glob * (size_t)h + j) = o;
            }
            if (rb_glob < t) {
                __nv_bfloat162 o = __floats2bfloat162_rn(
                    mix_acc[nt * 4 + 2] * inv, mix_acc[nt * 4 + 3] * inv);
                *reinterpret_cast<__nv_bfloat162*>(
                    mixed + (size_t)rb_glob * (size_t)h + j) = o;
            }
        }
    }
}

// Fused HC up+mix v4: блок 32 строк × 32 j, 8 варпов (2 группы строк ×
// 4 j-половины по 8 колонок), shared 33792 Б → 2–3 блока/SM.
extern "C" __global__ void hc_up_mix_tile32_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr, int j_iters)
{
    extern __shared__ __align__(16) unsigned char hc4_smem[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(hc4_smem);
    __nv_bfloat16* Ws = As + 32 * HC2_PADK;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rg = warp >> 2;            // 0..1 группа 16 строк
    const int jsplit = warp & 3;         // 0..3 по 8 j-колонок
    const int row0 = blockIdx.x * 32;
    const int jb0 = blockIdx.y * j_iters * 32;
    if (row0 >= t || lr != 256) return;
    const int width = hc * h;
    for (int i = tid; i < 32 * 256 / 4; i += 256) {
        const int r = i >> 6;
        const int c4 = (i & 63) << 2;
        const int gr = row0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < t) {
            v = *reinterpret_cast<const float4*>(
                ds + (size_t)gr * (size_t)lr + c4);
        }
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<unsigned*>(&h0);
        u.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(As + r * HC2_PADK + c4) = u;
    }
    __syncthreads();
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int ra_local = rg * 16 + cr;
    const int ra_glob = row0 + ra_local;
    const int rb_glob = ra_glob + 8;
    const float inv = 1.0f / (float)hc;
    for (int jt = 0; jt < j_iters; ++jt) {
        const int jtile = jb0 + jt * 32;
        if (jtile >= h) break;
        float mix_acc[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) mix_acc[i] = 0.0f;
        for (int c = 0; c < hc; ++c) {
            for (int i = tid; i < 32 * 32; i += 256) {
                const int wr = i >> 5;
                const int k0 = (i & 31) << 3;
                const uint4 u = *reinterpret_cast<const uint4*>(
                    w + (size_t)(c * h + jtile + wr) * (size_t)lr + k0);
                *reinterpret_cast<uint4*>(Ws + wr * HC2_PADK + k0) = u;
            }
            __syncthreads();
            float acc[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) acc[i] = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < 256; ks += 16) {
                const int kc = ks + cc;
                const unsigned* ar0 = reinterpret_cast<const unsigned*>(
                    As + ra_local * HC2_PADK + kc);
                const unsigned* ar1 = reinterpret_cast<const unsigned*>(
                    As + (ra_local + 8) * HC2_PADK + kc);
                const unsigned a0 = ar0[0], a2 = ar0[4];
                const unsigned a1 = ar1[0], a3 = ar1[4];
                const unsigned* br = reinterpret_cast<const unsigned*>(
                    Ws + (jsplit * 8 + cr) * HC2_PADK + kc);
                hc2_mma_bf16_m16n8k16(acc, a0, a1, a2, a3, br[0], br[4]);
            }
            const int j = jtile + jsplit * 8 + cc;
            const int col = c * h + j;
            if (ra_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(
                    normed + (size_t)ra_glob * (size_t)width + col);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[0]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[1]));
                mix_acc[0] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[1] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
            if (rb_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(
                    normed + (size_t)rb_glob * (size_t)width + col);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[2]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[3]));
                mix_acc[2] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[3] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
            __syncthreads();
        }
        const int j = jtile + jsplit * 8 + cc;
        if (ra_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(
                mix_acc[0] * inv, mix_acc[1] * inv);
            *reinterpret_cast<__nv_bfloat162*>(
                mixed + (size_t)ra_glob * (size_t)h + j) = o;
        }
        if (rb_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(
                mix_acc[2] * inv, mix_acc[3] * inv);
            *reinterpret_cast<__nv_bfloat162*>(
                mixed + (size_t)rb_glob * (size_t)h + j) = o;
        }
    }
}

// HC mix: bf16 mix (up-GEMM выход в bf16) + bf16 normed → f32 mixed.
extern "C" __global__ void hc_mix_sigmoid_sum_bf16mix_f32(
    const __nv_bfloat16* __restrict__ mix,
    const __nv_bfloat16* __restrict__ normed,
    float* __restrict__ mixed,
    int t, int width, int h, int hc)
{
    const size_t total = (size_t)t * (size_t)h;
    if ((h & 3) == 0) {
        const size_t total4 = total >> 2;
        const size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= total4) return;
        const size_t idx = i4 << 2;
        const int tok = (int)(idx / (size_t)h);
        const int col = (int)(idx - (size_t)tok * (size_t)h);
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int c = 0; c < hc; ++c) {
            const size_t off = (size_t)tok * (size_t)width + (size_t)c * (size_t)h + (size_t)col;
            const uint2 mv = *reinterpret_cast<const uint2*>(mix + off);
            const uint2 nv = *reinterpret_cast<const uint2*>(normed + off);
            const __nv_bfloat16* mh = reinterpret_cast<const __nv_bfloat16*>(&mv);
            const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
            s.x += (1.0f / (1.0f + __expf(-__bfloat162float(mh[0])))) * __bfloat162float(nh[0]);
            s.y += (1.0f / (1.0f + __expf(-__bfloat162float(mh[1])))) * __bfloat162float(nh[1]);
            s.z += (1.0f / (1.0f + __expf(-__bfloat162float(mh[2])))) * __bfloat162float(nh[2]);
            s.w += (1.0f / (1.0f + __expf(-__bfloat162float(mh[3])))) * __bfloat162float(nh[3]);
        }
        const float inv = 1.0f / (float)hc;
        s.x *= inv; s.y *= inv; s.z *= inv; s.w *= inv;
        *reinterpret_cast<float4*>(mixed + idx) = s;
        return;
    }
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const __nv_bfloat16* mb = mix + (size_t)tok * (size_t)width + (size_t)col;
    const __nv_bfloat16* nb = normed + (size_t)tok * (size_t)width + (size_t)col;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = (size_t)c * (size_t)h;
        s += (1.0f / (1.0f + __expf(-__bfloat162float(mb[off])))) * __bfloat162float(nb[off]);
    }
    mixed[idx] = s / (float)hc;
}


// HC mix с bf16-выходом: up-выход и normed — bf16, сумма в f32, выход
// bf16 [t,h] (следующие GDN/attn/MoE-проекции всё равно кастуют mixed в
// bf16 — убираем f32-буфер и cast-ядро).
extern "C" __global__ void hc_mix_sigmoid_sum_bf16out_f32(
    const __nv_bfloat16* __restrict__ mix,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int t, int width, int h, int hc)
{
    const size_t total = (size_t)t * (size_t)h;
    if ((h & 3) == 0) {
        const size_t total4 = total >> 2;
        const size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
        if (i4 >= total4) return;
        const size_t idx = i4 << 2;
        const int tok = (int)(idx / (size_t)h);
        const int col = (int)(idx - (size_t)tok * (size_t)h);
        float4 s = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        for (int c = 0; c < hc; ++c) {
            const size_t off = (size_t)tok * (size_t)width + (size_t)c * (size_t)h + (size_t)col;
            const uint2 mv = *reinterpret_cast<const uint2*>(mix + off);
            const uint2 nv = *reinterpret_cast<const uint2*>(normed + off);
            const __nv_bfloat16* mh = reinterpret_cast<const __nv_bfloat16*>(&mv);
            const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
            s.x += (1.0f / (1.0f + __expf(-__bfloat162float(mh[0])))) * __bfloat162float(nh[0]);
            s.y += (1.0f / (1.0f + __expf(-__bfloat162float(mh[1])))) * __bfloat162float(nh[1]);
            s.z += (1.0f / (1.0f + __expf(-__bfloat162float(mh[2])))) * __bfloat162float(nh[2]);
            s.w += (1.0f / (1.0f + __expf(-__bfloat162float(mh[3])))) * __bfloat162float(nh[3]);
        }
        const float inv = 1.0f / (float)hc;
        __nv_bfloat162 o0 = __floats2bfloat162_rn(s.x * inv, s.y * inv);
        __nv_bfloat162 o1 = __floats2bfloat162_rn(s.z * inv, s.w * inv);
        uint2 ov;
        ov.x = *reinterpret_cast<unsigned*>(&o0);
        ov.y = *reinterpret_cast<unsigned*>(&o1);
        *reinterpret_cast<uint2*>(mixed + idx) = ov;
        return;
    }
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const __nv_bfloat16* mb = mix + (size_t)tok * (size_t)width + (size_t)col;
    const __nv_bfloat16* nb = normed + (size_t)tok * (size_t)width + (size_t)col;
    float s = 0.0f;
    for (int c = 0; c < hc; ++c) {
        const size_t off = (size_t)c * (size_t)h;
        s += (1.0f / (1.0f + __expf(-__bfloat162float(mb[off])))) * __bfloat162float(nb[off]);
    }
    mixed[idx] = __float2bfloat16_rn(s / (float)hc);
}

// Fused inject + RMSNorm следующего HC-блока: пишет bf16 out и сразу
// next_normed = RMSNorm_h(out-bf16)*(1+next_norm_w) — без отдельного ядра
// rmsnorm (экономит чтение x 66 МБ/блок). Только width=8192 (Qwen4: h=2048,
// hc=4), blockDim=256.
extern "C" __global__ void hc_inject_add_bf16res_norm_f32(
    const __nv_bfloat16* __restrict__ normed,
    const __nv_bfloat16* __restrict__ inject_w,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ block,
    __nv_bfloat16* __restrict__ out,
    const float* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ next_normed,
    int t, int h, int hc, float next_eps)
{
    __shared__ float sh[8];
    __shared__ float sinj[4];
    __shared__ float swsum[8][4];
    __shared__ float sinv[4];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h;
    const __nv_bfloat16* nrow = normed + (size_t)tt * (size_t)width;
    const __nv_bfloat16* xrow = x + (size_t)tt * (size_t)width;
    const float* brow = block + (size_t)tt * (size_t)h;
    __nv_bfloat16* orow = out + (size_t)tt * (size_t)width;
    __nv_bfloat16* nrow_out = next_normed + (size_t)tt * (size_t)width;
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
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sh[warp] = acc;
    }
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        const int c = threadIdx.x;
        const float s = sh[2 * c] + sh[2 * c + 1];
        sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
    }
    __syncthreads();
    uint2 saved[8];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int step = (int)blockDim.x * 4;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = (int)threadIdx.x * 4 + k * step;
        if (i >= width) break;
        const int c = i / h;
        const int j = i - c * h;
        const uint2 xv = *reinterpret_cast<const uint2*>(xrow + i);
        const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const float sc = sinj[c];
        const float v0 = __bfloat162float(xh[0]) + brow[j] * sc;
        const float v1 = __bfloat162float(xh[1]) + brow[j + 1] * sc;
        const float v2 = __bfloat162float(xh[2]) + brow[j + 2] * sc;
        const float v3 = __bfloat162float(xh[3]) + brow[j + 3] * sc;
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v0, v1);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v2, v3);
        uint2 ov;
        ov.x = *reinterpret_cast<unsigned*>(&h0);
        ov.y = *reinterpret_cast<unsigned*>(&h1);
        saved[k] = ov;
        *reinterpret_cast<uint2*>(orow + i) = ov;
        const float r0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(ov.x & 0xffffu)));
        const float r1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(ov.x >> 16)));
        const float r2 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(ov.y & 0xffffu)));
        const float r3 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(ov.y >> 16)));
        ss[c] += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
    }
    #pragma unroll
    for (int c = 0; c < 4; ++c) {
        float v = ss[c];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            v += __shfl_down_sync(0xffffffffu, v, off);
        if (lane == 0) swsum[warp][c] = v;
    }
    __syncthreads();
    if ((int)threadIdx.x < 4) {
        const int c = threadIdx.x;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += swsum[w][c];
        sinv[c] = rsqrtf(tot / (float)h + next_eps);
    }
    __syncthreads();
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = (int)threadIdx.x * 4 + k * step;
        if (i >= width) break;
        const int c = i / h;
        const uint2 sv = saved[k];
        const float r0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.x & 0xffffu)));
        const float r1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.x >> 16)));
        const float r2 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.y & 0xffffu)));
        const float r3 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.y >> 16)));
        const float4 wv = *reinterpret_cast<const float4*>(next_norm_w + i);
        const float inv = sinv[c];
        __nv_bfloat162 h0 = __floats2bfloat162_rn(
            r0 * inv * (1.0f + wv.x), r1 * inv * (1.0f + wv.y));
        __nv_bfloat162 h1 = __floats2bfloat162_rn(
            r2 * inv * (1.0f + wv.z), r3 * inv * (1.0f + wv.w));
        uint2 nv;
        nv.x = *reinterpret_cast<unsigned*>(&h0);
        nv.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(nrow_out + i) = nv;
    }
}

// Fused HC up+mix (bf16 mma): M=64 токена × N=64 колонки, 4 группы c;
// пишет bf16 mixed без материализации mix [t, 4h].
__device__ __forceinline__ void hcf_mma_bf16_m16n8k16(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

extern "C" __global__ void hc_up_mix_fused_m64n64_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * 64;
    const int jt = blockIdx.y * 64;
    if (m0 >= t || jt >= h || lr != 256) return;
    const int width = hc * h;
    extern __shared__ __align__(16) unsigned char hcf_smem[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(hcf_smem);          // [64][264]
    __nv_bfloat16* Ws = As + 64 * 264;                                       // [64][264]
    __nv_bfloat16* Ns = Ws + 64 * 264;                                       // [64][72]
    // A = ds[m0..m0+64, 0..256] f32 -> bf16
    for (int i = tid; i < 64 * 64; i += 512) {
        const int r = i >> 6;
        const int c4 = (i & 63) << 2;
        const int gr = m0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < t) {
            v = *reinterpret_cast<const float4*>(ds + (size_t)gr * (size_t)lr + c4);
        }
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u;
        u.x = *reinterpret_cast<unsigned*>(&h0);
        u.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(As + r * 264 + c4) = u;
    }
    __syncthreads();
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int mg = warp >> 2;
    const int ng = warp & 3;
    const int ra_local = mg * 16 + cr;
    const int ra_glob = m0 + ra_local;
    const int rb_glob = ra_glob + 8;
    float mix_acc[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) mix_acc[i] = 0.0f;
    for (int c = 0; c < hc; ++c) {
        // W tile [64 cols, 256 bf16] for this c
        for (int i = tid; i < 64 * 32; i += 512) {
            const int wr = i >> 5;
            const int k8 = (i & 31) << 3;
            const uint4 u = *reinterpret_cast<const uint4*>(
                w + (size_t)(c * h + jt + wr) * 256 + k8);
            *reinterpret_cast<uint4*>(Ws + wr * 264 + k8) = u;
        }
        // N tile [64 rows, 64 cols] for this c
        {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            uint4 u = make_uint4(0, 0, 0, 0);
            const int gr = m0 + r;
            if (gr < t) {
                u = *reinterpret_cast<const uint4*>(
                    normed + (size_t)gr * (size_t)width + (size_t)(c * h + jt + c8));
            }
            *reinterpret_cast<uint4*>(Ns + r * 72 + c8) = u;
        }
        __syncthreads();
        float acc[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[i] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 256; ks += 16) {
            const int kc = ks + cc;
            const unsigned* ar0 = reinterpret_cast<const unsigned*>(As + ra_local * 264 + kc);
            const unsigned* ar1 = reinterpret_cast<const unsigned*>(As + (ra_local + 8) * 264 + kc);
            const unsigned a0 = ar0[0], a2 = ar0[4];
            const unsigned a1 = ar1[0], a3 = ar1[4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int wr = ng * 16 + nt * 8 + cr;
                const unsigned* br = reinterpret_cast<const unsigned*>(Ws + wr * 264 + kc);
                hcf_mma_bf16_m16n8k16(&acc[nt * 4], a0, a1, a2, a3, br[0], br[4]);
            }
        }
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int j = ng * 16 + nt * 8 + cc;
            if (ra_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(Ns + ra_local * 72 + j);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 0]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 1]));
                mix_acc[nt * 4 + 0] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 1] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
            if (rb_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(Ns + (ra_local + 8) * 72 + j);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 2]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 3]));
                mix_acc[nt * 4 + 2] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 3] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
        }
        __syncthreads();
    }
    const float inv = 1.0f / (float)hc;
    #pragma unroll
    for (int nt = 0; nt < 2; ++nt) {
        const int j = jt + ng * 16 + nt * 8 + cc;
        if (ra_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(mix_acc[nt * 4 + 0] * inv, mix_acc[nt * 4 + 1] * inv);
            *reinterpret_cast<__nv_bfloat162*>(mixed + (size_t)ra_glob * (size_t)h + j) = o;
        }
        if (rb_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(mix_acc[nt * 4 + 2] * inv, mix_acc[nt * 4 + 3] * inv);
            *reinterpret_cast<__nv_bfloat162*>(mixed + (size_t)rb_glob * (size_t)h + j) = o;
        }
    }
}
