// Fused inject + RMSNorm следующего HC-блока без чтения materialized normed:
// текущая нормировка x восстанавливается из x и cur_norm_w тем же порядком
// редукции, что и fused-inject прошлого блока (rmspan по группам h=2048),
// поэтому dot(normed, inject_w) совпадает бит-в-бит. width=8192 (hc*h).
extern "C" __global__ void hc_inject_add_bf16res_inv_fromx_f32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ block,
    const float* __restrict__ cur_norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_out,
    int t, int h, int hc, float eps, float next_eps)
{
    __shared__ __align__(16) __nv_bfloat16 sx[8192];
    __shared__ float sh[8];
    __shared__ float sinj[4];
    __shared__ float swsum[8][4];
    __shared__ float sinv[4];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h; // 8192
    const __nv_bfloat16* xrow = x + (size_t)tt * (size_t)width;
    const float* brow = block + (size_t)tt * (size_t)h;
    __nv_bfloat16* orow = out + (size_t)tt * (size_t)width;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // 0) x row -> shared (16 КБ)
    for (int i = (int)threadIdx.x; i < width / 8; i += (int)blockDim.x) {
        const uint4 v = *reinterpret_cast<const uint4*>(xrow + (size_t)i * 8);
        *reinterpret_cast<uint4*>(sx + (size_t)i * 8) = v;
    }
    __syncthreads();
    // 1) RMS(x) по группам c — тем же порядком, что в fused-inject (ss[c] по k=0..7)
    {
        float ssx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int step = (int)blockDim.x * 4;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = (int)threadIdx.x * 4 + k * step;
            if (i >= width) break;
            const int c = i / h;
            const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const float r0 = __bfloat162float(xh[0]);
            const float r1 = __bfloat162float(xh[1]);
            const float r2 = __bfloat162float(xh[2]);
            const float r3 = __bfloat162float(xh[3]);
            ssx[c] += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = ssx[c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) swsum[warp][c] = v;
        }
        __syncthreads();
        if ((int)threadIdx.x < 4) {
            const int c = (int)threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += swsum[w][c];
            sinv[c] = rsqrtf(tot / (float)h + eps);
        }
        __syncthreads();
    }
    // 2) dot(normed(x), inject_w) — нормированные значения восстанавливаем
    //    из sx и округляем в bf16 (как сохранённый normed), порядок как в старом ядре.
    if (warp < 2 * hc) {
        const int c = warp >> 1;
        const int half = warp & 1;
        const int seg = width >> 1;
        const int lo = half * seg;
        const int hi = lo + seg;
        const __nv_bfloat16* wrow = inject_w + (size_t)c * (size_t)width;
        float acc = 0.0f;
        for (int i = lo + lane * 4; i < hi; i += 128) {
            const int g = i / h;
            const float inv = sinv[g];
            const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
            const float4 wv = *reinterpret_cast<const float4*>(cur_norm_w + i);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const float r0 = __bfloat162float(xh[0]);
            const float r1 = __bfloat162float(xh[1]);
            const float r2 = __bfloat162float(xh[2]);
            const float r3 = __bfloat162float(xh[3]);
            const __nv_bfloat162 nh0 = __floats2bfloat162_rn(
                r0 * inv * (1.0f + wv.x), r1 * inv * (1.0f + wv.y));
            const __nv_bfloat162 nh1 = __floats2bfloat162_rn(
                r2 * inv * (1.0f + wv.z), r3 * inv * (1.0f + wv.w));
            const float n0 = __bfloat162float(nh0.x);
            const float n1 = __bfloat162float(nh0.y);
            const float n2 = __bfloat162float(nh1.x);
            const float n3 = __bfloat162float(nh1.y);
            const uint2 wv2 = *reinterpret_cast<const uint2*>(wrow + i);
            const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wv2);
            acc += n0 * __bfloat162float(wh[0]) + n1 * __bfloat162float(wh[1]) +
                   n2 * __bfloat162float(wh[2]) + n3 * __bfloat162float(wh[3]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sh[warp] = acc;
    }
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        const int c = (int)threadIdx.x;
        const float s = sh[2 * c] + sh[2 * c + 1];
        sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
    }
    __syncthreads();
    // 3) out = x + block*sinj (x из shared), RMS(out), next_normed — как в старом ядре.
    uint2 saved[8];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int step = (int)blockDim.x * 4;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = (int)threadIdx.x * 4 + k * step;
        if (i >= width) break;
        const int c = i / h;
        const int j = i - c * h;
        const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
        const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const float sc = sinj[c];
        const float v0 = __bfloat162float(xh[0]) + brow[j] * sc;
        const float v1 = __bfloat162float(xh[1]) + brow[j + 1] * sc;
        const float v2 = __bfloat162float(xh[2]) + brow[j + 2] * sc;
        const float v3 = __bfloat162float(xh[3]) + brow[j + 3] * sc;
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(v2, v3);
        uint2 ov;
        ov.x = *reinterpret_cast<const unsigned*>(&h0);
        ov.y = *reinterpret_cast<const unsigned*>(&h1);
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
    if ((int)threadIdx.x < hc) {
        const int c = (int)threadIdx.x;
        float tot = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) tot += swsum[w][c];
        sinv[c] = rsqrtf(tot / (float)h + next_eps);
        inv_out[(size_t)tt * (size_t)hc + (size_t)c] = sinv[c];
    }
    __syncthreads();
}
extern "C" __global__ void hc_inject_add_bf16res_norm_fromx_f32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ block,
    const float* __restrict__ cur_norm_w,
    const float* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ next_normed,
    int t, int h, int hc, float eps, float next_eps)
{
    __shared__ __align__(16) __nv_bfloat16 sx[8192];
    __shared__ float sh[8];
    __shared__ float sinj[4];
    __shared__ float swsum[8][4];
    __shared__ float sinv[4];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h; // 8192
    const __nv_bfloat16* xrow = x + (size_t)tt * (size_t)width;
    const float* brow = block + (size_t)tt * (size_t)h;
    __nv_bfloat16* orow = out + (size_t)tt * (size_t)width;
    __nv_bfloat16* nrow_out = next_normed + (size_t)tt * (size_t)width;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    // 0) x row -> shared (16 КБ)
    for (int i = (int)threadIdx.x; i < width / 8; i += (int)blockDim.x) {
        const uint4 v = *reinterpret_cast<const uint4*>(xrow + (size_t)i * 8);
        *reinterpret_cast<uint4*>(sx + (size_t)i * 8) = v;
    }
    __syncthreads();
    // 1) RMS(x) по группам c — тем же порядком, что в fused-inject (ss[c] по k=0..7)
    {
        float ssx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int step = (int)blockDim.x * 4;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = (int)threadIdx.x * 4 + k * step;
            if (i >= width) break;
            const int c = i / h;
            const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const float r0 = __bfloat162float(xh[0]);
            const float r1 = __bfloat162float(xh[1]);
            const float r2 = __bfloat162float(xh[2]);
            const float r3 = __bfloat162float(xh[3]);
            ssx[c] += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
        }
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            float v = ssx[c];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                v += __shfl_down_sync(0xffffffffu, v, off);
            if (lane == 0) swsum[warp][c] = v;
        }
        __syncthreads();
        if ((int)threadIdx.x < 4) {
            const int c = (int)threadIdx.x;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += swsum[w][c];
            sinv[c] = rsqrtf(tot / (float)h + eps);
        }
        __syncthreads();
    }
    // 2) dot(normed(x), inject_w) — нормированные значения восстанавливаем
    //    из sx и округляем в bf16 (как сохранённый normed), порядок как в старом ядре.
    if (warp < 2 * hc) {
        const int c = warp >> 1;
        const int half = warp & 1;
        const int seg = width >> 1;
        const int lo = half * seg;
        const int hi = lo + seg;
        const __nv_bfloat16* wrow = inject_w + (size_t)c * (size_t)width;
        float acc = 0.0f;
        for (int i = lo + lane * 4; i < hi; i += 128) {
            const int g = i / h;
            const float inv = sinv[g];
            const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
            const float4 wv = *reinterpret_cast<const float4*>(cur_norm_w + i);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const float r0 = __bfloat162float(xh[0]);
            const float r1 = __bfloat162float(xh[1]);
            const float r2 = __bfloat162float(xh[2]);
            const float r3 = __bfloat162float(xh[3]);
            const __nv_bfloat162 nh0 = __floats2bfloat162_rn(
                r0 * inv * (1.0f + wv.x), r1 * inv * (1.0f + wv.y));
            const __nv_bfloat162 nh1 = __floats2bfloat162_rn(
                r2 * inv * (1.0f + wv.z), r3 * inv * (1.0f + wv.w));
            const float n0 = __bfloat162float(nh0.x);
            const float n1 = __bfloat162float(nh0.y);
            const float n2 = __bfloat162float(nh1.x);
            const float n3 = __bfloat162float(nh1.y);
            const uint2 wv2 = *reinterpret_cast<const uint2*>(wrow + i);
            const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wv2);
            acc += n0 * __bfloat162float(wh[0]) + n1 * __bfloat162float(wh[1]) +
                   n2 * __bfloat162float(wh[2]) + n3 * __bfloat162float(wh[3]);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1)
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        if (lane == 0) sh[warp] = acc;
    }
    __syncthreads();
    if ((int)threadIdx.x < hc) {
        const int c = (int)threadIdx.x;
        const float s = sh[2 * c] + sh[2 * c + 1];
        sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
    }
    __syncthreads();
    // 3) out = x + block*sinj (x из shared), RMS(out), next_normed — как в старом ядре.
    uint2 saved[8];
    float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int step = (int)blockDim.x * 4;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        const int i = (int)threadIdx.x * 4 + k * step;
        if (i >= width) break;
        const int c = i / h;
        const int j = i - c * h;
        const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
        const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
        const float sc = sinj[c];
        const float v0 = __bfloat162float(xh[0]) + brow[j] * sc;
        const float v1 = __bfloat162float(xh[1]) + brow[j + 1] * sc;
        const float v2 = __bfloat162float(xh[2]) + brow[j + 2] * sc;
        const float v3 = __bfloat162float(xh[3]) + brow[j + 3] * sc;
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0, v1);
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(v2, v3);
        uint2 ov;
        ov.x = *reinterpret_cast<const unsigned*>(&h0);
        ov.y = *reinterpret_cast<const unsigned*>(&h1);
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
        const int c = (int)threadIdx.x;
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
        const __nv_bfloat162 h0 = __floats2bfloat162_rn(
            r0 * inv * (1.0f + wv.x), r1 * inv * (1.0f + wv.y));
        const __nv_bfloat162 h1 = __floats2bfloat162_rn(
            r2 * inv * (1.0f + wv.z), r3 * inv * (1.0f + wv.w));
        uint2 nv;
        nv.x = *reinterpret_cast<const unsigned*>(&h0);
        nv.y = *reinterpret_cast<const unsigned*>(&h1);
        *reinterpret_cast<uint2*>(nrow_out + i) = nv;
    }
}
// Fused MoE-combine + inject+next-RMSNorm (без промежуточного block [t,h]
// f32): shared-эксперт/маршрутизированные эксперты комбинируются как в
// moe_combine_grouped_add_bf16down_sdownscale_f32, затем сразу считаются
// out=x_res+block*inj и next_normed. Арифметика порядка операций совпадает
// с парой ядер (combine пишет f32 block, inject его читает) бит-в-бит.
extern "C" __global__ void moe_combine_inject_add_bf16res_norm_fromx_f32(
    const __nv_bfloat16* __restrict__ down,
    const float* __restrict__ wts,
    const float* __restrict__ inv,
    const float* __restrict__ sdown,
    const __nv_bfloat16* __restrict__ gate_x,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ cur_norm_w,
    const float* __restrict__ next_norm_w,
    __nv_bfloat16* __restrict__ out,
    __nv_bfloat16* __restrict__ next_normed,
    int t, int top, int h, int hc, float eps, float next_eps)
{
    __shared__ __align__(16) __nv_bfloat16 sx[8192];
    __shared__ float shc[256];
    __shared__ float sh[8];
    __shared__ float sinj[4];
    __shared__ float swsum[8][4];
    __shared__ float sinv[4];
    float4 b_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 b_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xrow = x + (size_t)tt * (size_t)(width);
    __nv_bfloat16* orow = out + (size_t)tt * (size_t)(width);
    __nv_bfloat16* nrow_out = next_normed + (size_t)tt * (size_t)(width);
    const __nv_bfloat16* gxr = gate_x + (size_t)tt * (size_t)h;
    const float* sdr = sdown + (size_t)tt * (size_t)h;
    const float* wb = wts + (size_t)tt * (size_t)top;

    // 0) combine: shared scale (порядок редукции как в combine-ядре) + block[8]
    {
        float acc = 0.0f;
        for (int i = tid; i < h; i += 256)
            acc += __bfloat162float(gxr[i]) * __bfloat162float(gate_w[i]);
        shc[tid] = acc;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) shc[tid] += shc[tid + off];
            __syncthreads();
        }
        const float scale = 1.0f / (1.0f + expf(-shc[0]));
        // Коалесцированные 8-байтные чтения down: поток считает колонки
        // tid*4..+3 и tid*4+1024..+3 (ровно его доли в финальном маппинге).
        {
            const int b0 = tid * 4;
            const int b1 = tid * 4 + 1024;
            const float4 sd0 = *reinterpret_cast<const float4*>(sdr + b0);
            const float4 sd1 = *reinterpret_cast<const float4*>(sdr + b1);
            float v0 = sd0.x * scale, v1 = sd0.y * scale;
            float v2 = sd0.z * scale, v3 = sd0.w * scale;
            float v4 = sd1.x * scale, v5 = sd1.y * scale;
            float v6 = sd1.z * scale, v7 = sd1.w * scale;
            for (int k = 0; k < top; ++k) {
                const int pos = (int)inv[(size_t)tt * (size_t)top + k];
                const float wk = wb[k];
                const __nv_bfloat16* d0 = down
                    + (size_t)pos * (size_t)h + (size_t)b0;
                const __nv_bfloat16* d1 = down
                    + (size_t)pos * (size_t)h + (size_t)b1;
                const uint2 u0 = *reinterpret_cast<const uint2*>(d0);
                const uint2 u1 = *reinterpret_cast<const uint2*>(d1);
                const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
                const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
                v0 += wk * __bfloat162float(h0[0]);
                v1 += wk * __bfloat162float(h0[1]);
                v2 += wk * __bfloat162float(h0[2]);
                v3 += wk * __bfloat162float(h0[3]);
                v4 += wk * __bfloat162float(h1[0]);
                v5 += wk * __bfloat162float(h1[1]);
                v6 += wk * __bfloat162float(h1[2]);
                v7 += wk * __bfloat162float(h1[3]);
            }
            b_lo = make_float4(v0, v1, v2, v3);
            b_hi = make_float4(v4, v5, v6, v7);
        }
        // 1) x row -> shared
        for (int i = tid; i < width / 8; i += 256) {
            const uint4 v = *reinterpret_cast<const uint4*>(xrow + (size_t)i * 8);
            *reinterpret_cast<uint4*>(sx + (size_t)i * 8) = v;
        }
        __syncthreads();
        // 2) RMS(x) по группам c
        {
            float ssx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int step = 256 * 4;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = tid * 4 + k * step;
                if (i >= width) break;
                const int c = i / h;
                const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
                const float r0 = __bfloat162float(xh[0]);
                const float r1 = __bfloat162float(xh[1]);
                const float r2 = __bfloat162float(xh[2]);
                const float r3 = __bfloat162float(xh[3]);
                ssx[c] += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v = ssx[c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) swsum[warp][c] = v;
            }
            __syncthreads();
            if (tid < 4) {
                const int c = tid;
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += swsum[w][c];
                sinv[c] = rsqrtf(tot / (float)h + eps);
            }
            __syncthreads();
        }
        // 3) dot(normed(x), inject_w)
        if (warp < 2 * hc) {
            const int c = warp >> 1;
            const int half = warp & 1;
            const int seg = width >> 1;
            const int lo = half * seg;
            const int hi = lo + seg;
            const __nv_bfloat16* wrow = inject_w + (size_t)c * (size_t)width;
            float acc = 0.0f;
            for (int i = lo + lane * 4; i < hi; i += 128) {
                const int g = i / h;
                const float invg = sinv[g];
                const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
                const float4 wv = *reinterpret_cast<const float4*>(cur_norm_w + i);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
                const float r0 = __bfloat162float(xh[0]);
                const float r1 = __bfloat162float(xh[1]);
                const float r2 = __bfloat162float(xh[2]);
                const float r3 = __bfloat162float(xh[3]);
                const __nv_bfloat162 nh0 = __floats2bfloat162_rn(
                    r0 * invg * (1.0f + wv.x), r1 * invg * (1.0f + wv.y));
                const __nv_bfloat162 nh1 = __floats2bfloat162_rn(
                    r2 * invg * (1.0f + wv.z), r3 * invg * (1.0f + wv.w));
                const float n0 = __bfloat162float(nh0.x);
                const float n1 = __bfloat162float(nh0.y);
                const float n2 = __bfloat162float(nh1.x);
                const float n3 = __bfloat162float(nh1.y);
                const uint2 wv2 = *reinterpret_cast<const uint2*>(wrow + i);
                const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wv2);
                acc += n0 * __bfloat162float(wh[0]) + n1 * __bfloat162float(wh[1]) +
                       n2 * __bfloat162float(wh[2]) + n3 * __bfloat162float(wh[3]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) sh[warp] = acc;
        }
        __syncthreads();
        if (tid < hc) {
            const int c = tid;
            const float s = sh[2 * c] + sh[2 * c + 1];
            sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
        }
        __syncthreads();
        // 4) out = x + block*sinj (block — из локальных blk), RMS(out), next_normed
        uint2 saved[8];
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int step = 256 * 4;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid * 4 + k * step;
            if (i >= width) break;
            const int c = i / h;
            const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const float sc = sinj[c];
            const float* bp = (k & 1) ? &b_hi.x : &b_lo.x;
            const float v0 = __bfloat162float(xh[0]) + bp[0] * sc;
            const float v1 = __bfloat162float(xh[1]) + bp[1] * sc;
            const float v2 = __bfloat162float(xh[2]) + bp[2] * sc;
            const float v3 = __bfloat162float(xh[3]) + bp[3] * sc;
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0, v1);
            const __nv_bfloat162 h1 = __floats2bfloat162_rn(v2, v3);
            uint2 ov;
            ov.x = *reinterpret_cast<const unsigned*>(&h0);
            ov.y = *reinterpret_cast<const unsigned*>(&h1);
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
        if (tid < 4) {
            const int c = tid;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += swsum[w][c];
            sinv[c] = rsqrtf(tot / (float)h + next_eps);
        }
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid * 4 + k * step;
            if (i >= width) break;
            const int c = i / h;
            const uint2 sv = saved[k];
            const float r0 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.x & 0xffffu)));
            const float r1 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.x >> 16)));
            const float r2 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.y & 0xffffu)));
            const float r3 = __bfloat162float(__ushort_as_bfloat16((unsigned short)(sv.y >> 16)));
            const float4 wv = *reinterpret_cast<const float4*>(next_norm_w + i);
            const float invv = sinv[c];
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                r0 * invv * (1.0f + wv.x), r1 * invv * (1.0f + wv.y));
            const __nv_bfloat162 h1 = __floats2bfloat162_rn(
                r2 * invv * (1.0f + wv.z), r3 * invv * (1.0f + wv.w));
            uint2 nv;
            nv.x = *reinterpret_cast<const unsigned*>(&h0);
            nv.y = *reinterpret_cast<const unsigned*>(&h1);
            *reinterpret_cast<uint2*>(nrow_out + i) = nv;
        }
    }
}

extern "C" __global__ void moe_combine_inject_add_bf16res_inv_fromx_f32(
    const __nv_bfloat16* __restrict__ down,
    const float* __restrict__ wts,
    const float* __restrict__ inv,
    const float* __restrict__ sdown,
    const __nv_bfloat16* __restrict__ gate_x,
    const __nv_bfloat16* __restrict__ gate_w,
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ inject_w,
    const float* __restrict__ cur_norm_w,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ inv_out,
    int t, int top, int h, int hc, float eps, float next_eps)
{
    __shared__ __align__(16) __nv_bfloat16 sx[8192];
    __shared__ float shc[256];
    __shared__ float sh[8];
    __shared__ float sinj[4];
    __shared__ float swsum[8][4];
    __shared__ float sinv[4];
    float4 b_lo = make_float4(0.f, 0.f, 0.f, 0.f);
    float4 b_hi = make_float4(0.f, 0.f, 0.f, 0.f);
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const int width = hc * h;
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const __nv_bfloat16* xrow = x + (size_t)tt * (size_t)(width);
    __nv_bfloat16* orow = out + (size_t)tt * (size_t)(width);
    const __nv_bfloat16* gxr = gate_x + (size_t)tt * (size_t)h;
    const float* sdr = sdown + (size_t)tt * (size_t)h;
    const float* wb = wts + (size_t)tt * (size_t)top;

    // 0) combine: shared scale (порядок редукции как в combine-ядре) + block[8]
    {
        float acc = 0.0f;
        for (int i = tid; i < h; i += 256)
            acc += __bfloat162float(gxr[i]) * __bfloat162float(gate_w[i]);
        shc[tid] = acc;
        __syncthreads();
        for (int off = 128; off > 0; off >>= 1) {
            if (tid < off) shc[tid] += shc[tid + off];
            __syncthreads();
        }
        const float scale = 1.0f / (1.0f + expf(-shc[0]));
        // Коалесцированные 8-байтные чтения down: поток считает колонки
        // tid*4..+3 и tid*4+1024..+3 (ровно его доли в финальном маппинге).
        {
            const int b0 = tid * 4;
            const int b1 = tid * 4 + 1024;
            const float4 sd0 = *reinterpret_cast<const float4*>(sdr + b0);
            const float4 sd1 = *reinterpret_cast<const float4*>(sdr + b1);
            float v0 = sd0.x * scale, v1 = sd0.y * scale;
            float v2 = sd0.z * scale, v3 = sd0.w * scale;
            float v4 = sd1.x * scale, v5 = sd1.y * scale;
            float v6 = sd1.z * scale, v7 = sd1.w * scale;
            for (int k = 0; k < top; ++k) {
                const int pos = (int)inv[(size_t)tt * (size_t)top + k];
                const float wk = wb[k];
                const __nv_bfloat16* d0 = down
                    + (size_t)pos * (size_t)h + (size_t)b0;
                const __nv_bfloat16* d1 = down
                    + (size_t)pos * (size_t)h + (size_t)b1;
                const uint2 u0 = *reinterpret_cast<const uint2*>(d0);
                const uint2 u1 = *reinterpret_cast<const uint2*>(d1);
                const __nv_bfloat16* h0 = reinterpret_cast<const __nv_bfloat16*>(&u0);
                const __nv_bfloat16* h1 = reinterpret_cast<const __nv_bfloat16*>(&u1);
                v0 += wk * __bfloat162float(h0[0]);
                v1 += wk * __bfloat162float(h0[1]);
                v2 += wk * __bfloat162float(h0[2]);
                v3 += wk * __bfloat162float(h0[3]);
                v4 += wk * __bfloat162float(h1[0]);
                v5 += wk * __bfloat162float(h1[1]);
                v6 += wk * __bfloat162float(h1[2]);
                v7 += wk * __bfloat162float(h1[3]);
            }
            b_lo = make_float4(v0, v1, v2, v3);
            b_hi = make_float4(v4, v5, v6, v7);
        }
        // 1) x row -> shared
        for (int i = tid; i < width / 8; i += 256) {
            const uint4 v = *reinterpret_cast<const uint4*>(xrow + (size_t)i * 8);
            *reinterpret_cast<uint4*>(sx + (size_t)i * 8) = v;
        }
        __syncthreads();
        // 2) RMS(x) по группам c
        {
            float ssx[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int step = 256 * 4;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                const int i = tid * 4 + k * step;
                if (i >= width) break;
                const int c = i / h;
                const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
                const float r0 = __bfloat162float(xh[0]);
                const float r1 = __bfloat162float(xh[1]);
                const float r2 = __bfloat162float(xh[2]);
                const float r3 = __bfloat162float(xh[3]);
                ssx[c] += r0 * r0 + r1 * r1 + r2 * r2 + r3 * r3;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                float v = ssx[c];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1)
                    v += __shfl_down_sync(0xffffffffu, v, off);
                if (lane == 0) swsum[warp][c] = v;
            }
            __syncthreads();
            if (tid < 4) {
                const int c = tid;
                float tot = 0.0f;
                #pragma unroll
                for (int w = 0; w < 8; ++w) tot += swsum[w][c];
                sinv[c] = rsqrtf(tot / (float)h + eps);
            }
            __syncthreads();
        }
        // 3) dot(normed(x), inject_w)
        if (warp < 2 * hc) {
            const int c = warp >> 1;
            const int half = warp & 1;
            const int seg = width >> 1;
            const int lo = half * seg;
            const int hi = lo + seg;
            const __nv_bfloat16* wrow = inject_w + (size_t)c * (size_t)width;
            float acc = 0.0f;
            for (int i = lo + lane * 4; i < hi; i += 128) {
                const int g = i / h;
                const float invg = sinv[g];
                const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
                const float4 wv = *reinterpret_cast<const float4*>(cur_norm_w + i);
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
                const float r0 = __bfloat162float(xh[0]);
                const float r1 = __bfloat162float(xh[1]);
                const float r2 = __bfloat162float(xh[2]);
                const float r3 = __bfloat162float(xh[3]);
                const __nv_bfloat162 nh0 = __floats2bfloat162_rn(
                    r0 * invg * (1.0f + wv.x), r1 * invg * (1.0f + wv.y));
                const __nv_bfloat162 nh1 = __floats2bfloat162_rn(
                    r2 * invg * (1.0f + wv.z), r3 * invg * (1.0f + wv.w));
                const float n0 = __bfloat162float(nh0.x);
                const float n1 = __bfloat162float(nh0.y);
                const float n2 = __bfloat162float(nh1.x);
                const float n3 = __bfloat162float(nh1.y);
                const uint2 wv2 = *reinterpret_cast<const uint2*>(wrow + i);
                const __nv_bfloat16* wh = reinterpret_cast<const __nv_bfloat16*>(&wv2);
                acc += n0 * __bfloat162float(wh[0]) + n1 * __bfloat162float(wh[1]) +
                       n2 * __bfloat162float(wh[2]) + n3 * __bfloat162float(wh[3]);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1)
                acc += __shfl_down_sync(0xffffffffu, acc, off);
            if (lane == 0) sh[warp] = acc;
        }
        __syncthreads();
        if (tid < hc) {
            const int c = tid;
            const float s = sh[2 * c] + sh[2 * c + 1];
            sinj[c] = 2.0f / (1.0f + __expf(-(s / (float)hc)));
        }
        __syncthreads();
        // 4) out = x + block*sinj (block — из локальных blk), RMS(out), next_normed
        uint2 saved[8];
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const int step = 256 * 4;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            const int i = tid * 4 + k * step;
            if (i >= width) break;
            const int c = i / h;
            const uint2 xv = *reinterpret_cast<const uint2*>(sx + i);
            const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
            const float sc = sinj[c];
            const float* bp = (k & 1) ? &b_hi.x : &b_lo.x;
            const float v0 = __bfloat162float(xh[0]) + bp[0] * sc;
            const float v1 = __bfloat162float(xh[1]) + bp[1] * sc;
            const float v2 = __bfloat162float(xh[2]) + bp[2] * sc;
            const float v3 = __bfloat162float(xh[3]) + bp[3] * sc;
            const __nv_bfloat162 h0 = __floats2bfloat162_rn(v0, v1);
            const __nv_bfloat162 h1 = __floats2bfloat162_rn(v2, v3);
            uint2 ov;
            ov.x = *reinterpret_cast<const unsigned*>(&h0);
            ov.y = *reinterpret_cast<const unsigned*>(&h1);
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
        if (tid < hc) {
            const int c = tid;
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += swsum[w][c];
            sinv[c] = rsqrtf(tot / (float)h + next_eps);
            inv_out[(size_t)tt * (size_t)hc + (size_t)c] = sinv[c];
        }
        __syncthreads();
    }
}

