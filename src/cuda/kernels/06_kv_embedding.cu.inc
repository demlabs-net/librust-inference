// ── 06_kv_embedding ──
// ── KV cache, embedding, uniform attention ───────────────────────────────
/// dst (b, cap, d)[pos..pos+tq) = src (b, tq, d)
extern "C" __global__ void kv_update_f32(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int b,
    int tq,
    int pos,
    int d,
    int cap)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * tq * d) return;
    int bi = i / (tq * d);
    int rem = i % (tq * d);
    int ti = rem / d;
    int dj = rem % d;
    dst[(bi * cap + pos + ti) * d + dj] = src[i];
}

/// kv_update with f16 storage (KV quantization): src f32 (b, tq, d) →
/// dst half (b, cap, d) at pos. Attention dequantizes inline on read.
extern "C" __global__ void kv_update_f16(
    const float* __restrict__ src,
    __half* __restrict__ dst,
    int b,
    int tq,
    int pos,
    int d,
    int cap)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * tq * d) return;
    int bi = i / (tq * d);
    int rem = i % (tq * d);
    int ti = rem / d;
    int dj = rem % d;
    dst[(bi * cap + pos + ti) * d + dj] = __float2half_rn(src[i]);
}

/// kv_update copying f16 → f16 (KV grow: the old half cache rows are
/// copied into the grown buffer without precision loss).
extern "C" __global__ void kv_update_f16_f16(
    const __half* __restrict__ src,
    __half* __restrict__ dst,
    int b,
    int tq,
    int pos,
    int d,
    int cap)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * tq * d) return;
    int bi = i / (tq * d);
    int rem = i % (tq * d);
    int ti = rem / d;
    int dj = rem % d;
    dst[(bi * cap + pos + ti) * d + dj] = src[i];
}

/// kv_update copying f16 → f32 (mixed storage during a grow).
extern "C" __global__ void kv_update_f16_f32(
    const __half* __restrict__ src,
    float* __restrict__ dst,
    int b,
    int tq,
    int pos,
    int d,
    int cap)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * tq * d) return;
    int bi = i / (tq * d);
    int rem = i % (tq * d);
    int ti = rem / d;
    int dj = rem % d;
    dst[(bi * cap + pos + ti) * d + dj] = __half2float(src[i]);
}

/// kv_update with q8_0 storage: src f32 (b, tq, d) → i8 data + per-32-block
/// f32 scales at pos (d must be a multiple of 32). Quantize on write;
/// attention dequantizes inline (kv_read_q8).
extern "C" __global__ void kv_update_q8(
    const float* __restrict__ src,
    signed char* __restrict__ dst,
    float* __restrict__ dsc,
    int b,
    int tq,
    int pos,
    int d,
    int cap)
{
    int nb = d >> 5; // 32-value blocks per row
    int total = b * tq * nb;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int bi = i / (tq * nb);
    int rem = i % (tq * nb);
    int ti = rem / nb;
    int blk = rem % nb;
    const float* s = src + (bi * tq + ti) * d + (blk << 5);
    signed char* dd = dst + (bi * cap + pos + ti) * d + (blk << 5);
    float amax = 0.f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        float v = fabsf(s[j]);
        amax = fmaxf(amax, v);
    }
    dsc[(bi * cap + pos + ti) * nb + blk] = amax / 127.0f;
    if (amax == 0.f) {
#pragma unroll
        for (int j = 0; j < 32; ++j) dd[j] = 0;
        return;
    }
    float inv = 127.0f / amax;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        dd[j] = (signed char)__float2int_rn(s[j] * inv);
    }
}

/// kv_update copying q8_0 → q8_0 (KV grow: same format, copy i8 + scales).
extern "C" __global__ void kv_update_q8_q8(
    const signed char* __restrict__ src,
    const float* __restrict__ ssc,
    signed char* __restrict__ dst,
    float* __restrict__ dsc,
    int b,
    int tq,
    int pos,
    int d,
    int cap)
{
    int nb = d >> 5;
    int total = b * tq * d;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int bi = i / (tq * d);
    int rem = i % (tq * d);
    int ti = rem / d;
    int dj = rem % d;
    dst[(bi * cap + pos + ti) * d + dj] = src[(bi * tq + ti) * d + dj];
    // One lane per 32-block copies its scale (same index space).
    if ((dj & 31) == 0) {
        dsc[(bi * cap + pos + ti) * nb + (dj >> 5)] = ssc[(bi * tq + ti) * nb + (dj >> 5)];
    }
}

/// y (len(idx), d) = table (v, d)[idx[i]]
extern "C" __global__ void embedding_f32(
    const unsigned int* __restrict__ idx,
    const float* __restrict__ table,
    float* __restrict__ y,
    int n,
    int d)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int r = i / d;
    int j = i % d;
    y[i] = table[idx[r] * d + j];
}

/// Half-precision embedding tables (bf16/f16 — the TTS text/codebook
/// embeddings live in half to halve their VRAM; the OUTPUT stays f32 so
/// the downstream GEMMs are unchanged).
extern "C" __global__ void embedding_bf16(
    const unsigned int* __restrict__ idx,
    const __nv_bfloat16* __restrict__ table,
    float* __restrict__ y,
    int n,
    int d)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int r = i / d;
    int j = i % d;
    y[i] = __bfloat162float(table[idx[r] * d + j]);
}

extern "C" __global__ void embedding_f16(
    const unsigned int* __restrict__ idx,
    const __half* __restrict__ table,
    float* __restrict__ y,
    int n,
    int d)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * d) return;
    int r = i / d;
    int j = i % d;
    y[i] = __half2float(table[idx[r] * d + j]);
}

/// y (b, c) = mean over time of v (b, t, c)
extern "C" __global__ void uniform_attn_f32(
    const float* __restrict__ v,
    float* __restrict__ y,
    int b,
    int t,
    int c)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * c) return;
    int bi = i / c;
    int j = i % c;
    float sum = 0.0f;
    for (int ti = 0; ti < t; ++ti) sum += v[(bi * t + ti) * c + j];
    y[i] = sum / t;
}

/// codebook: idx (rows,) = argmin over table rows of L2. One thread per row.
extern "C" __global__ void codebook_search_f32(
    const float* __restrict__ x,
    const float* __restrict__ table,
    unsigned int* __restrict__ idx,
    int rows,
    int v,
    int d)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = x + r * d;
    float best = INFINITY;
    unsigned int best_i = 0;
    for (int vi = 0; vi < v; ++vi) {
        const float* trow = table + vi * d;
        float acc = 0.0f;
        for (int j = 0; j < d; ++j) {
            float diff = row[j] - trow[j];
            acc += diff * diff;
        }
        if (acc < best) { best = acc; best_i = vi; }
    }
    idx[r] = best_i;
}

