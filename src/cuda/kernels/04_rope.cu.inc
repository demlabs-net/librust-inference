// ── 04_rope ──
// ── RoPE ─────────────────────────────────────────────────────────────────
/// Halved RoPE: x (t, hd), pairs (i, i + rope_dim/2), cos/sin (t, rope_dim/2).
extern "C" __global__ void rope_f32(
    const float* __restrict__ x,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    float* __restrict__ y,
    int t,
    int hd,
    int rope_dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= t * hd) return;
    int ti = i / hd;
    int j = i % hd;
    float v = x[i];
    if (j < rope_dim) {
        int half = rope_dim / 2;
        if (j < half) {
            float c = cos_buf[ti * half + j];
            float s = sin_buf[ti * half + j];
            float x1 = x[ti * hd + j + half];
            y[i] = v * c - x1 * s;
        } else {
            int h2 = j - half;
            float c = cos_buf[ti * half + h2];
            float s = sin_buf[ti * half + h2];
            float x0 = x[ti * hd + h2];
            y[i] = x0 * s + v * c;
        }
    } else {
        y[i] = v;
    }
}

/// Interleaved RoPE, per-head (Metal semantics): x (b, t, H·hd), pairs
/// (2i, 2i+1) INSIDE each head; cos/sin [max_seq, hd/2] shared across heads,
/// indexed at absolute (t + start).
extern "C" __global__ void rope_interleaved_f32(
    const float* __restrict__ x,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    float* __restrict__ y,
    int b,
    int t,
    int d,
    int hd,
    int start)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= b * t * d) return;
    int ti = (i / d) % t;
    int dr = i % d; // dim within the whole row
    int hf = hd / 2;
    int pair = (dr % hd) / 2;
    float c = cos_buf[(start + ti) * hf + pair];
    float s = sin_buf[(start + ti) * hf + pair];
    if (dr % 2 == 0) {
        y[i] = x[i] * c - x[i + 1] * s;
    } else {
        y[i] = x[i - 1] * s + x[i] * c;
    }
}

/// Rotate-half RoPE (HF/Qwen3) computed INLINE — no cos/sin tables, no host
/// round-trip. Exact CPU-reference semantics (NEOX halves: pairs (i, i+hd/2),
/// one thread per (t, head, pair); d = h·hd). N (iter-10): the CUDA backend
/// previously ran the trait default = to_cpu_f32 → host sin/cos loop →
/// from_cpu_f32, 2 full syncs × 36 layers per decode token.
extern "C" __global__ void rope_std_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int tq, int d, int hd, int pos, float theta)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = hd / 2;
    int per_t = (d / hd) * n_pairs;
    int t = i / per_t;
    if (t >= tq) return;
    int rem = i - t * per_t;
    int h = rem / n_pairs;
    int pair = rem - h * n_pairs;
    float p = (float)(pos + t);
    float inv = 1.0f / powf(theta, 2.0f * (float)pair / (float)hd);
    float c = cosf(p * inv);
    float s = sinf(p * inv);
    int base = t * d + h * hd + pair;
    float x0 = x[base];
    float x1 = x[base + n_pairs];
    y[base] = x0 * c - x1 * s;
    y[base + n_pairs] = x1 * c + x0 * s;
}

/// Fused per-head RMSNorm + rotate-half RoPE: Y = rope(rmsnorm_head(X)),
/// one thread per (t, head, pair). Matches the CPU default (rmsnorm_head:
/// y = x·rsqrt(mean(x²)+eps)·w, no mean subtraction) composed with
/// rope_std_f32 — in ONE kernel instead of 3 launches + 2 host round-trips.
extern "C" __global__ void rmsnorm_head_rope_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    float* __restrict__ y,
    int tq, int h, int hd, float eps, int pos, float theta)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = hd / 2;
    int per_t = h * n_pairs;
    int t = i / per_t;
    if (t >= tq) return;
    int rem = i - t * per_t;
    int hh = rem / n_pairs;
    int pair = rem - hh * n_pairs;
    const float* row = x + t * h * hd + hh * hd;
    float sum = 0.0f;
    for (int j = 0; j < hd; ++j) sum += row[j] * row[j];
    float inv = rsqrtf(sum / (float)hd + eps);
    float p = (float)(pos + t);
    float inv_f = 1.0f / powf(theta, 2.0f * (float)pair / (float)hd);
    float c = cosf(p * inv_f);
    float s = sinf(p * inv_f);
    float* out = y + t * h * hd + hh * hd;
    float x0 = row[pair] * inv * w[pair];
    float x1 = row[pair + n_pairs] * inv * w[pair + n_pairs];
    out[pair] = x0 * c - x1 * s;
    out[pair + n_pairs] = x1 * c + x0 * s;
}

/// M-RoPE text (Qwen3-VL IMROPE): halves pairs; the e-section (4th
/// position = 0 for text) is not rotated. Port of the CPU default.
extern "C" __global__ void rope_mrope_text_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int tq, int d, int hd, int pos, float theta,
    int s0, int s1, int s2, int sect_dims)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = hd / 2;
    int per_t = (d / hd) * n_pairs;
    int t = i / per_t;
    if (t >= tq) return;
    int rem = i - t * per_t;
    int h = rem / n_pairs;
    int pair = rem - h * n_pairs;
    int sector = pair % sect_dims;
    bool is_e = !((sector % 3 == 0 && sector < 3 * s0)
               || (sector % 3 == 1 && sector < 3 * s1)
               || (sector % 3 == 2 && sector < 3 * s2));
    int base = t * d + h * hd + pair;
    if (is_e) {
        y[base] = x[base];
        y[base + n_pairs] = x[base + n_pairs];
        return;
    }
    float p = (float)(pos + t);
    float inv = 1.0f / powf(theta, 2.0f * (float)pair / (float)hd);
    float c = cosf(p * inv);
    float s = sinf(p * inv);
    float x0 = x[base];
    float x1 = x[base + n_pairs];
    y[base] = x0 * c - x1 * s;
    y[base + n_pairs] = x1 * c + x0 * s;
}

/// IMROPE для текста с ЧАСТИЧНОЙ ротацией (Qwen3.5/3.8): в голове ширины
/// `hd` ротируется только первые `n_rot` элементов, пары (i, i + n_rot/2),
/// частота theta^(-2i/n_rot); сектор i % sect_dims выбирает ось (для текста
/// все позиции = pos), хвост [n_rot..hd) копируется как есть.
/// Один поток на элемент: элемент либо первый в паре (i < n_rot/2), либо
/// второй (n_rot/2 <= i < n_rot), либо хвост (копия).
extern "C" __global__ void rope_imrope_text_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int tq, int d, int hd, int n_rot, int pos, float theta,
    int s0, int s1, int s2, int sect_dims)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tq * d) return;
    int t = i / d;
    int rem = i - t * d;
    int head = rem / hd;
    int e = rem - head * hd;
    int half = n_rot / 2;
    if (e >= n_rot) {                 // хвост головы не ротируется
        y[i] = x[i];
        return;
    }
    int pair = (e < half) ? e : e - half;
    int sector = pair % sect_dims;
    bool is_e = !((sector % 3 == 0 && sector < 3 * s0)
               || (sector % 3 == 1 && sector < 3 * s1)
               || (sector % 3 == 2 && sector < 3 * s2));
    int base = t * d + head * hd + pair;
    if (is_e) {
        y[i] = x[i];
        return;
    }
    float p = (float)(pos + t);
    float inv = 1.0f / powf(theta, 2.0f * (float)pair / (float)n_rot);
    float c = cosf(p * inv);
    float s = sinf(p * inv);
    float x0 = x[base];
    float x1 = x[base + half];
    y[i] = (e < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
}

/// M-RoPE per-token 4D (Qwen3-VL IMROPE): pos4d [tq·4] = (t, h, w, e) as
/// FLOAT (positions < 2^24 are exact in f32); the per-pair position comes
/// from the category's axis (e = no rotation). Port of the CPU default.
extern "C" __global__ void rope_mrope_f32(
    const float* __restrict__ x,
    const float* __restrict__ pos4d,
    float* __restrict__ y,
    int tq, int d, int hd, float theta,
    int s0, int s1, int s2, int sect_dims)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int n_pairs = hd / 2;
    int per_t = (d / hd) * n_pairs;
    int t = i / per_t;
    if (t >= tq) return;
    int rem = i - t * per_t;
    int h = rem / n_pairs;
    int pair = rem - h * n_pairs;
    int sector = pair % sect_dims;
    int base = t * d + h * hd + pair;
    float p;
    if (sector % 3 == 0 && sector < 3 * s0) {
        p = pos4d[t * 4];
    } else if (sector % 3 == 1 && sector < 3 * s1) {
        p = pos4d[t * 4 + 1];
    } else if (sector % 3 == 2 && sector < 3 * s2) {
        p = pos4d[t * 4 + 2];
    } else {
        y[base] = x[base];
        y[base + n_pairs] = x[base + n_pairs];
        return;
    }
    float inv = 1.0f / powf(theta, 2.0f * (float)pair / (float)hd);
    float c = cosf(p * inv);
    float s = sinf(p * inv);
    float x0 = x[base];
    float x1 = x[base + n_pairs];
    y[base] = x0 * c - x1 * s;
    y[base + n_pairs] = x1 * c + x0 * s;
}

/// Per-head halved RoPE: x (b, t, h·hd), cos/sin global by t (same rotation
/// for every head, matching the Metal kernel).
extern "C" __global__ void rope_head_f32(
    const float* __restrict__ x,
    const float* __restrict__ cos_buf,
    const float* __restrict__ sin_buf,
    float* __restrict__ y,
    int b,
    int t,
    int h,
    int hd,
    int rope_dim)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int d = h * hd;
    if (i >= b * t * d) return;
    int ti = (i / d) % t;
    int j = i % d;
    int dr = j % hd;
    float v = x[i];
    if (dr < rope_dim) {
        int half = rope_dim / 2;
        if (dr < half) {
            float c = cos_buf[ti * half + dr];
            float s = sin_buf[ti * half + dr];
            float x1 = x[i + half];
            y[i] = v * c - x1 * s;
        } else {
            int h2 = dr - half;
            float c = cos_buf[ti * half + h2];
            float s = sin_buf[ti * half + h2];
            float x0 = x[i - dr + h2]; // element h2 inside the same head
            y[i] = x0 * s + v * c;
        }
    } else {
        y[i] = v;
    }
}

