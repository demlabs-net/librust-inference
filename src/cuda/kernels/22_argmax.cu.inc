// GPU argmax_rows + logsumexp: строка логитов [vocab] → (argmax id, lse)
// одним блоком на строку (block 256). Нужен для верификации спека без
// скачивания [T, vocab] на хост (на GB10 D2H ~250 МБ/с).
extern "C" __global__ void argmax_rows_f32(
    const float* __restrict__ x,
    float* __restrict__ out,
    int rows,
    int vocab)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    const float* row = x + (size_t)r * (size_t)vocab;
    __shared__ float sv[256];
    __shared__ int si[256];
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (isfinite(v) && (v > best || (v == best && i < bi))) {
            best = v;
            bi = i;
        }
    }
    sv[tid] = best;
    si[tid] = bi;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) {
            const float v2 = sv[tid + stride];
            const int i2 = si[tid + stride];
            if (v2 > sv[tid] || (v2 == sv[tid] && i2 < si[tid])) {
                sv[tid] = v2;
                si[tid] = i2;
            }
        }
        __syncthreads();
    }
    const float mx = sv[0];
    const int idx = si[0];
    float sum = 0.0f;
    if (mx > -INFINITY) {
        for (int i = tid; i < vocab; i += blockDim.x) {
            const float v = row[i];
            if (isfinite(v)) sum += expf(v - mx);
        }
    }
    __shared__ float ss[256];
    ss[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) ss[tid] += ss[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        out[2 * r] = (float)idx;
        out[2 * r + 1] = (mx > -INFINITY) ? logf(ss[0]) : -INFINITY;
    }
}
