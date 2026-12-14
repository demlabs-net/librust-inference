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
