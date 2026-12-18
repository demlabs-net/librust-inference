// ── 02_norm_kv ──
// ── norms ────────────────────────────────────────────────────────────────
// One thread per row (rows are small: 128..4096 elems; tuning is Phase 7).

/// y = (x - mean)/sqrt(var + eps) · w + b, row-wise. x (rows, cols).
extern "C" __global__ void layernorm_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows,
    int cols,
    float eps)
{
    int r = blockIdx.x;
    if (r >= rows) return;
    const float* row = x + r * cols;
    float mean = 0.0f;
    for (int j = 0; j < cols; ++j) mean += row[j];
    mean /= cols;
    float var = 0.0f;
    for (int j = 0; j < cols; ++j) { float d = row[j] - mean; var += d * d; }
    var /= cols;
    float inv = rsqrtf(var + eps);
    float* out = y + r * cols;
    for (int j = 0; j < cols; ++j) out[j] = (row[j] - mean) * inv * w[j] + b[j];
}

/// Per-head RMSNorm: x (rows, h·hd), w (hd); each head normalized separately.
// Zipformer BiasNorm (icefall): y[r,j] = x[r,j] * exp(log_scale) /
// sqrt(mean_j (x[r,j] - bias[j])^2), floor 1e-5 on the mean. One thread per
// row: the host oracle sums the row sequentially, and this keeps the CUDA
// result bit-identical (d <= 640, t ~1500 rows — launch-bound, not
// compute-bound).
extern "C" __global__ void bias_norm_zipformer_f32(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float log_scale,
    float* __restrict__ y,
    int t,
    int d)
{
    int row = blockIdx.x;
    if (row >= t) return;
    const float* xr = x + row * d;
    float s = 0.0f;
    for (int j = 0; j < d; ++j) {
        float v = xr[j] - bias[j];
        s += v * v;
    }
    float sc = expf(log_scale) / fmaxf(sqrtf(s / (float)d), 1e-5f);
    float* yr = y + row * d;
    for (int j = 0; j < d; ++j) yr[j] = xr[j] * sc;
}

// Silero VAD complex magnitude по последней оси: X [rows, 2n] (в КАЖДОЙ
// строке сначала re, затем im) → Y [rows, n]:
//   y[r*n + c] = sqrt(x[r*2n + c]^2 + x[r*2n + n + c]^2).
// Прежняя версия складывала половины ВСЕГО тензора (x[i] и x[i+n*rows]) —
// для [1, T, 258] это кадры 0–1 против кадров 2–3 (неверно). PTX в
// репозитории — пересобрать на машине с nvcc; до этого хостовая реализация
// (Backend::magnitude_sqrt по умолчанию) даёт верный результат.
extern "C" __global__ void magnitude_sqrt_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n,
    int rows)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n * rows) return;
    int r = i / n;
    int c = i % n;
    const float* row = x + (long)r * 2 * n;
    float re = row[c];
    float im = row[n + c];
    y[i] = sqrtf(re * re + im * im);
}

// Silero LSTM cell, fused (plan 7.7): gates = (x·W_ih + b_ih) + (h·W_hh +
// b_hh) with PyTorch i/f/g/o order, then c' = σ(f)·c + σ(i)·tanh(g),
// h' = σ(o)·tanh(c'). One 4·hidden-thread block; the gates land in shared
// memory, the first `hidden` threads do the cell. The host default keeps
// the op-composition (bit-identical to the old path); this kernel only
// changes the summation order (~1 ulp).
extern "C" __global__ void lstm_cell_f32(
    const float* __restrict__ x,
    const float* __restrict__ h,
    const float* __restrict__ c,
    const float* __restrict__ w_ih,
    const float* __restrict__ w_hh,
    const float* __restrict__ b_ih,
    const float* __restrict__ b_hh,
    float* __restrict__ h_new,
    float* __restrict__ c_new,
    int hidden)
{
    extern __shared__ float gates[];
    int gi = blockIdx.x * blockDim.x + threadIdx.x;
    if (gi < 4 * hidden) {
        const float* row_ih = w_ih + gi * hidden;
        const float* row_hh = w_hh + gi * hidden;
        float acc = b_ih[gi] + b_hh[gi];
        for (int j = 0; j < hidden; ++j) {
            acc += x[j] * row_ih[j] + h[j] * row_hh[j];
        }
        gates[gi] = acc;
    }
    __syncthreads();
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < hidden) {
        float gi_ = gates[i];
        float gf = gates[hidden + i];
        float gg = gates[2 * hidden + i];
        float go = gates[3 * hidden + i];
        float c2 = (1.0f / (1.0f + expf(-gf))) * c[i]
            + (1.0f / (1.0f + expf(-gi_))) * tanhf(gg);
        float h2 = (1.0f / (1.0f + expf(-go))) * tanhf(c2);
        c_new[i] = c2;
        h_new[i] = h2;
    }
}

// KV compaction shift (plan 1.6): rows [shift..pos) of the (B, cap, D)
// buffer move down to [0..pos-shift) in place. The regions are disjoint by
// construction (shift = pos/2), so the parallel copy is safe.
extern "C" __global__ void kv_shift_f32(
    float* __restrict__ buf,
    int b, int shift, int pos, int d, int cap)
{
    int n = (pos - shift) * d;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * n) return;
    int bi = i / n;
    int rem = i % n;
    buf[bi * cap * d + rem] = buf[bi * cap * d + rem + shift * d];
}

extern "C" __global__ void kv_shift_f16(
    __half* __restrict__ buf,
    int b, int shift, int pos, int d, int cap)
{
    int n = (pos - shift) * d;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * n) return;
    int bi = i / n;
    int rem = i % n;
    buf[bi * cap * d + rem] = buf[bi * cap * d + rem + shift * d];
}

// q8_0 shift: the i8 data AND the per-32-block f32 scales (d % 32 == 0
// enforced by make_kv_tensor, so shift*d is block-aligned).
extern "C" __global__ void kv_shift_q8(
    signed char* __restrict__ data,
    float* __restrict__ scales,
    int b, int shift, int pos, int d, int cap)
{
    int n = (pos - shift) * d;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * n) return;
    int bi = i / n;
    int rem = i % n;
    int base = bi * cap * d;
    data[base + rem] = data[base + rem + shift * d];
    int ns = (pos - shift) * (d / 32);
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j < b * ns) {
        int bj = j / ns;
        int rj = j % ns;
        int sbase = bj * cap * (d / 32);
        scales[sbase + rj] = scales[sbase + rj + shift * (d / 32)];
    }
}

// KV re-rotation (plan 1.6): the kept keys were stored rotated for their
// ORIGINAL absolute positions [shift..pos); after the compaction shift they
// must carry the rotations of [0..pos-shift). Every HALVES pair pi of every
// head rotates by -shift * theta^(-2pi/hd). The cos/sin table (hd/2
// entries) is passed in.
// The mrope-text pair filter (mirror of rope_mrope_text_f32): with
// sections the pairs in the "empty" (t) sector carry NO position rotation
// and must not be re-rotated; sect_dims == 0 means the plain rope (all
// pairs rotate).
__device__ inline bool mrope_pair_rotates(int pair, int s0, int s1, int s2, int sect_dims)
{
    if (sect_dims == 0) return true;
    int sector = pair % sect_dims;
    return (sector % 3 == 0 && sector < 3 * s0)
        || (sector % 3 == 1 && sector < 3 * s1)
        || (sector % 3 == 2 && sector < 3 * s2);
}

// The rope pair layout is INTERLEAVED HALVES (mirror of rmsnorm_head_rope
// / rope_mrope_text): pair pi of a head = (k[pi], k[pi + hd/2]) — the
// first hd/2 elements hold the first members, the second half the second.
extern "C" __global__ void kv_rerotate_f32(
    float* __restrict__ k,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int b, int cap, int hd, int nheads, int shift, int pairs_per_head,
    int s0, int s1, int s2, int sect_dims)
{
    int total = b * cap * nheads * pairs_per_head;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int row = i / (nheads * pairs_per_head);
    int rem = i % (nheads * pairs_per_head);
    int hh = rem / pairs_per_head;
    int pi = rem % pairs_per_head;
    if (!mrope_pair_rotates(pi, s0, s1, s2, sect_dims)) return;
    float c = cos_tab[pi];
    float s = sin_tab[pi];
    int hbase = row * (nheads * hd) + hh * hd;
    float x = k[hbase + pi];
    float y = k[hbase + pi + pairs_per_head];
    k[hbase + pi] = x * c - y * s;
    k[hbase + pi + pairs_per_head] = x * s + y * c;
}

extern "C" __global__ void kv_rerotate_f16(
    __half* __restrict__ k,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int b, int cap, int hd, int nheads, int shift, int pairs_per_head,
    int s0, int s1, int s2, int sect_dims)
{
    int total = b * cap * nheads * pairs_per_head;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int row = i / (nheads * pairs_per_head);
    int rem = i % (nheads * pairs_per_head);
    int hh = rem / pairs_per_head;
    int pi = rem % pairs_per_head;
    if (!mrope_pair_rotates(pi, s0, s1, s2, sect_dims)) return;
    float c = cos_tab[pi];
    float s = sin_tab[pi];
    int hbase = row * (nheads * hd) + hh * hd;
    float x = __half2float(k[hbase + pi]);
    float y = __half2float(k[hbase + pi + pairs_per_head]);
    k[hbase + pi] = __float2half_rn(x * c - y * s);
    k[hbase + pi + pairs_per_head] = __float2half_rn(x * s + y * c);
}

// q8_0 re-rotation: one thread per HEAD (the rope pairs cross the 32-block
// halves — the pair pi = (elem pi, elem pi + hd/2)), dequant, rotate,
// re-quantize per 32-block with recomputed scales.
extern "C" __global__ void kv_rerotate_q8(
    signed char* __restrict__ data,
    float* __restrict__ scales,
    const float* __restrict__ cos_tab,
    const float* __restrict__ sin_tab,
    int b, int cap, int hd, int nheads, int shift,
    int s0, int s1, int s2, int sect_dims)
{
    int blocks_per_row = hd / 32;
    int total = b * cap * nheads;
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int row = i / nheads;
    int hh = i % nheads;
    int hbase = row * (nheads * hd) + hh * hd;
    // hd <= 256 for the fixed local array (all LLM head dims are 64/128).
    if (hd > 256) return;
    float tmp[256];
    for (int j = 0; j < hd; ++j) {
        tmp[j] = data[hbase + j]
            * scales[row * (nheads * blocks_per_row) + hh * blocks_per_row + j / 32];
    }
    int pairs = hd / 2;
    for (int pi = 0; pi < pairs; ++pi) {
        if (!mrope_pair_rotates(pi, s0, s1, s2, sect_dims)) continue;
        float c = cos_tab[pi];
        float sn = sin_tab[pi];
        float x = tmp[pi];
        float y = tmp[pi + pairs];
        tmp[pi] = x * c - y * sn;
        tmp[pi + pairs] = x * sn + y * c;
    }
    for (int blk = 0; blk < blocks_per_row; ++blk) {
        float mx = 0.0f;
        for (int j = 0; j < 32; ++j) mx = fmaxf(mx, fabsf(tmp[blk * 32 + j]));
        float ns = mx / 127.0f;
        if (ns < 1e-8f) ns = 1e-8f;
        for (int j = 0; j < 32; ++j) {
            data[hbase + blk * 32 + j] = (signed char)__float2int_rn(tmp[blk * 32 + j] / ns);
        }
        scales[row * (nheads * blocks_per_row) + hh * blocks_per_row + blk] = ns;
    }
}

extern "C" __global__ void rmsnorm_head_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int rows,
    int h,
    int hd,
    float eps)
{
    int r = blockIdx.x;
    int hh = blockIdx.y;
    if (r >= rows || hh >= h) return;
    const float* row = x + r * h * hd + hh * hd;
    float sum = 0.0f;
    for (int j = 0; j < hd; ++j) sum += row[j] * row[j];
    float inv = rsqrtf(sum / hd + eps);
    float* out = y + r * h * hd + hh * hd;
    for (int j = 0; j < hd; ++j) out[j] = row[j] * inv * w[j];
}

/// Per-head LayerNorm: x (rows, h·hd), w/b (hd).
extern "C" __global__ void layernorm_head_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int rows,
    int h,
    int hd,
    float eps)
{
    int r = blockIdx.x;
    int hh = blockIdx.y;
    if (r >= rows || hh >= h) return;
    const float* row = x + r * h * hd + hh * hd;
    float mean = 0.0f;
    for (int j = 0; j < hd; ++j) mean += row[j];
    mean /= hd;
    float var = 0.0f;
    for (int j = 0; j < hd; ++j) { float d = row[j] - mean; var += d * d; }
    var /= hd;
    float inv = rsqrtf(var + eps);
    float* out = y + r * h * hd + hh * hd;
    for (int j = 0; j < hd; ++j) out[j] = (row[j] - mean) * inv * w[j] + b[j];
}


// Qwen4 attention: RMSNorm(head_dim, вес 1+w) + частичный RoPE одним
// кернелом (тот же порядок редукции, что rmsnorm_grouped_f32: блок 64).
extern "C" __global__ void rmsnorm_rope_head_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    float* __restrict__ y,
    int rows, int heads, int hd, int rot, float eps, int one_plus)
{
    __shared__ float sh[64];
    __shared__ float sn[256];
    const int rh = blockIdx.x;
    const int row = rh / heads;
    const int head = rh - row * heads;
    const int tid = threadIdx.x;
    const size_t base = (size_t)row * (size_t)heads * (size_t)hd + (size_t)head * (size_t)hd;
    float ss = 0.0f;
    for (int i = tid; i < hd; i += 64) {
        const float v = x[base + i];
        ss += v * v;
    }
    sh[tid] = ss;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / (float)hd + eps);
    for (int i = tid; i < hd; i += 64) {
        float wi = w[(size_t)head * (size_t)hd + (size_t)i];
        if (one_plus) wi = 1.0f + wi;
        sn[i] = x[base + i] * inv * wi;
    }
    __syncthreads();
    if (rot <= 0) {
        for (int i = tid; i < hd; i += 64) y[base + i] = sn[i];
        return;
    }
    const int half = rot >> 1;
    const float* cr = cos_buf + (size_t)row * (size_t)half;
    const float* sr = sin_buf + (size_t)row * (size_t)half;
    for (int i = tid; i < hd; i += 64) {
        if (i < rot) {
            if (i < half) {
                const float c = cr[i];
                const float s = sr[i];
                y[base + i] = sn[i] * c - sn[i + half] * s;
            } else {
                const int j = i - half;
                const float c = cr[j];
                const float s = sr[j];
                y[base + i] = sn[j] * s + sn[i] * c;
            }
        } else {
            y[base + i] = sn[i];
        }
    }
}

// Fused RMSNorm+RoPE, несколько голов на блок (точная арифметика старого
// rmsnorm_rope_head_f32: та же раскладка 64 потоков/голова и тот же порядок
// редукции; меньше блоков/барьеров на 64800 головных блоков префилла).
extern "C" __global__ void rmsnorm_rope_head_multi_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    float* __restrict__ y,
    int rows, int heads, int hd, int rot, float eps, int one_plus, int hpb,
    int in_stride, int in_off)
{
    __shared__ float sh_all[4 * 64];
    __shared__ float sn_all[4 * 256];
    const int row = blockIdx.x;
    const int group = (int)threadIdx.x >> 6;
    const int tid = (int)threadIdx.x & 63;
    const int head = (int)blockIdx.y * hpb + group;
    if (head >= heads) return;
    float* sh = sh_all + group * 64;
    float* sn = sn_all + group * 256;
    const size_t in_base = (size_t)row * (size_t)in_stride
        + (size_t)in_off + (size_t)head * (size_t)hd;
    const size_t base = (size_t)row * (size_t)heads * (size_t)hd + (size_t)head * (size_t)hd;
    float ss = 0.0f;
    for (int i = tid; i < hd; i += 64) {
        const float v = x[in_base + i];
        ss += v * v;
    }
    sh[tid] = ss;
    __syncthreads();
    for (int off = 32; off > 0; off >>= 1) {
        if (tid < off) sh[tid] += sh[tid + off];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / (float)hd + eps);
    for (int i = tid; i < hd; i += 64) {
        float wi = w[(size_t)head * (size_t)hd + (size_t)i];
        if (one_plus) wi = 1.0f + wi;
        sn[i] = x[in_base + i] * inv * wi;
    }
    __syncthreads();
    if (rot <= 0) {
        for (int i = tid; i < hd; i += 64) y[base + i] = sn[i];
        return;
    }
    const int half = rot >> 1;
    const float* cr = cos_buf + (size_t)row * (size_t)half;
    const float* sr = sin_buf + (size_t)row * (size_t)half;
    for (int i = tid; i < hd; i += 64) {
        if (i < rot) {
            if (i < half) {
                const float c = cr[i];
                const float s = sr[i];
                y[base + i] = sn[i] * c - sn[i + half] * s;
            } else {
                const int j = i - half;
                const float c = cr[j];
                const float s = sr[j];
                y[base + i] = sn[j] * s + sn[i] * c;
            }
        } else {
            y[base + i] = sn[i];
        }
    }
}
