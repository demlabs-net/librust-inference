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

// Многоблочный argmax по строке для малого T и большого словаря (verify
// спека: t=8, vocab=248320 — старый одноблочный кернел занимал 8 SM и
// читал 16 МБ в два прохода). Каждый блок сканирует чанк vocab; партиалы
// сводятся детерминированно (tie → меньший индекс); lse считается вторым
// проходом по партиалам.
extern "C" __global__ void argmax_rows_part_f32(
    const float* __restrict__ x,
    float* __restrict__ part,
    int vocab, int chunks, int chunk)
{
    const int row = blockIdx.y;
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * (size_t)vocab;
    const int lo = c * chunk;
    const int hi = (lo + chunk < vocab) ? (lo + chunk) : vocab;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int i = lo + tid; i < hi; i += blockDim.x) {
        const float v = xr[i];
        if (isfinite(v) && (v > best || (v == best && i < bi))) {
            best = v;
            bi = i;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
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
    if (tid == 0) {
        const size_t o = ((size_t)row * (size_t)chunks + (size_t)c) * 2;
        part[o] = sv[0];
        part[o + 1] = (float)si[0];
    }
}

extern "C" __global__ void argmax_rows_reduce_f32(
    const float* __restrict__ part,
    float* __restrict__ out,
    int rows, int chunks)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* pr = part + (size_t)row * (size_t)chunks * 2;
    float best = -INFINITY;
    int bi = 0x7fffffff;
    for (int c = tid; c < chunks; c += blockDim.x) {
        const float v = pr[2 * c];
        const int idx = (int)pr[2 * c + 1];
        if (v > best || (v == best && idx < bi)) {
            best = v;
            bi = idx;
        }
    }
    __shared__ float sv[256];
    __shared__ int si[256];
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
    if (tid == 0) {
        out[2 * row] = (float)si[0];
        out[2 * row + 1] = sv[0];
    }
}

extern "C" __global__ void lse_rows_part_f32(
    const float* __restrict__ x,
    const float* __restrict__ out_max,
    float* __restrict__ lse_part,
    int vocab, int chunks, int chunk)
{
    const int row = blockIdx.y;
    const int c = blockIdx.x;
    const int tid = threadIdx.x;
    const float* xr = x + (size_t)row * (size_t)vocab;
    const float mx = out_max[2 * row + 1];
    const int lo = c * chunk;
    const int hi = (lo + chunk < vocab) ? (lo + chunk) : vocab;
    float sum = 0.0f;
    if (isfinite(mx)) {
        for (int i = lo + tid; i < hi; i += blockDim.x) {
            const float v = xr[i];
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
    if (tid == 0) lse_part[(size_t)row * (size_t)chunks + (size_t)c] = ss[0];
}

extern "C" __global__ void lse_rows_reduce_f32(
    const float* __restrict__ lse_part,
    float* __restrict__ out,
    int rows, int chunks)
{
    const int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const float* lp = lse_part + (size_t)row * (size_t)chunks;
    float sum = 0.0f;
    for (int c = tid; c < chunks; c += blockDim.x) sum += lp[c];
    __shared__ float ss[256];
    ss[tid] = sum;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if (tid < stride) ss[tid] += ss[tid + stride];
        __syncthreads();
    }
    if (tid == 0) {
        const float mx = out[2 * row + 1];
        out[2 * row + 1] = isfinite(mx) ? mx + logf(ss[0]) : -INFINITY;
    }
}
