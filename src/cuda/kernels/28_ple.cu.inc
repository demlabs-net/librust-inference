// ── 28_ple ──
// Фьюжны PLE-слоя Qwen4 (prefill): гейт-сигмоида из key/x без промежуточных
// [t,width] тензоров; scatter+norm_conv; conv+silu+residual-add без conv_in.

// sig[tok, c] = sigmoid(copysign(sqrt(|g|), g)),
// g = Σ_{i<h} (key_norm · q_norm) / sqrt(h), нормы — RMSNorm с 1+w по группе h.
extern "C" __global__ void ple_gate_sigmoid_f32(
    const float* __restrict__ key,
    const float* __restrict__ x,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    float* __restrict__ sig,
    int t, int width, int h, int hc, float eps)
{
    const int tok = blockIdx.x;
    const int c = blockIdx.y;
    if (tok >= t || c >= hc) return;
    const int base = tok * width + c * h;
    float sk = 0.0f, sx = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float kv = key[base + i];
        const float xv = x[base + i];
        sk += kv * kv;
        sx += xv * xv;
    }
    __shared__ float shk[256];
    __shared__ float shx[256];
    shk[threadIdx.x] = sk;
    shx[threadIdx.x] = sx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) {
            shk[threadIdx.x] += shk[threadIdx.x + o];
            shx[threadIdx.x] += shx[threadIdx.x + o];
        }
        __syncthreads();
    }
    const float invk = rsqrtf(shk[0] / (float)h + eps);
    const float invx = rsqrtf(shx[0] / (float)h + eps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float nk = key[base + i] * invk * (1.0f + norm_key[c * h + i]);
        const float nq = x[base + i] * invx * (1.0f + norm_query[c * h + i]);
        dot += nk * nq;
    }
    __shared__ float shd[256];
    shd[threadIdx.x] = dot;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) shd[threadIdx.x] += shd[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float g2 = shd[0] / sqrtf((float)h);
        const float ac = fmaxf(fabsf(g2), 1e-6f);
        const float gate = (g2 / ac) * sqrtf(ac);
        sig[(size_t)tok * (size_t)hc + (size_t)c] = 1.0f / (1.0f + expf(-gate));
    }
}

// normed[tok, c*h+i] = RMSNorm_h(val[tok,i]*sig[tok,c]) * (1+norm_w[c*h+i]).
extern "C" __global__ void ple_scatter_norm_f32(
    const float* __restrict__ val,
    const float* __restrict__ sig,
    const float* __restrict__ norm_w,
    float* __restrict__ normed,
    int t, int h, int hc, float eps)
{
    const int tok = blockIdx.x;
    const int c = blockIdx.y;
    if (tok >= t || c >= hc) return;
    const int width = hc * h;
    const float sc = sig[(size_t)tok * (size_t)hc + (size_t)c];
    const float* vr = val + (size_t)tok * (size_t)h;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float v = vr[i] * sc;
        ss += v * v;
    }
    __shared__ float sh[256];
    sh[threadIdx.x] = ss;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) sh[threadIdx.x] += sh[threadIdx.x + o];
        __syncthreads();
    }
    const float inv = rsqrtf(sh[0] / (float)h + eps);
    float* nr = normed + (size_t)tok * (size_t)width + (size_t)c * (size_t)h;
    const float* w = norm_w + (size_t)c * (size_t)h;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        nr[i] = vr[i] * sc * inv * (1.0f + w[i]);
    }
}

// out[tok,c] = silu(Σ_j conv_w[c,j]·at(tok+j*dil, c)) + val[tok,c%h]·sig[tok,c/h],
// где at(p) = p<pad ? ring[p] : normed[p-pad]. conv — depthwise k, groups=width.
extern "C" __global__ void ple_conv_silu_add_res_f32(
    const float* __restrict__ normed,
    const float* __restrict__ ring,
    const float* __restrict__ conv_w,
    const float* __restrict__ val,
    const float* __restrict__ sig,
    float* __restrict__ out,
    int t, int width, int h, int hc, int k, int dil)
{
    const size_t total = (size_t)t * (size_t)width;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)width);
    const int c = (int)(idx - (size_t)tok * (size_t)width);
    const int pad = (k - 1) * dil;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        const int p = tok + j * dil;
        const float v = (p < pad)
            ? ring[(size_t)p * (size_t)width + (size_t)c]
            : normed[(size_t)(p - pad) * (size_t)width + (size_t)c];
        acc += conv_w[(size_t)c * (size_t)k + (size_t)j] * v;
    }
    const float sil = acc / (1.0f + expf(-acc));
    const int s = c / h;
    const int j = c - s * h;
    const float res = val[(size_t)tok * (size_t)h + (size_t)j]
                    * sig[(size_t)tok * (size_t)hc + (size_t)s];
    out[idx] = sil + res;
}


// То же с bf16 x (prefill residual в bf16).
extern "C" __global__ void ple_gate_sigmoid_bf16x_f32(
    const float* __restrict__ key,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ norm_key,
    const float* __restrict__ norm_query,
    float* __restrict__ sig,
    int t, int width, int h, int hc, float eps)
{
    const int tok = blockIdx.x;
    const int c = blockIdx.y;
    if (tok >= t || c >= hc) return;
    const int base = tok * width + c * h;
    float sk = 0.0f, sx = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float kv = key[base + i];
        const float xv = __bfloat162float(x[base + i]);
        sk += kv * kv;
        sx += xv * xv;
    }
    __shared__ float shk[256];
    __shared__ float shx[256];
    shk[threadIdx.x] = sk;
    shx[threadIdx.x] = sx;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) {
            shk[threadIdx.x] += shk[threadIdx.x + o];
            shx[threadIdx.x] += shx[threadIdx.x + o];
        }
        __syncthreads();
    }
    const float invk = rsqrtf(shk[0] / (float)h + eps);
    const float invx = rsqrtf(shx[0] / (float)h + eps);
    float dot = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        const float nk = key[base + i] * invk * (1.0f + norm_key[c * h + i]);
        const float xv = __bfloat162float(x[base + i]);
        const float nq = xv * invx * (1.0f + norm_query[c * h + i]);
        dot += nk * nq;
    }
    __shared__ float shd[256];
    shd[threadIdx.x] = dot;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if ((int)threadIdx.x < o) shd[threadIdx.x] += shd[threadIdx.x + o];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        const float g2 = shd[0] / sqrtf((float)h);
        const float ac = fmaxf(fabsf(g2), 1e-6f);
        const float gate = (g2 / ac) * sqrtf(ac);
        sig[(size_t)tok * (size_t)hc + (size_t)c] = 1.0f / (1.0f + expf(-gate));
    }
}


// Потоковая конверсия сырых FP8 E4M3 байт (PLE-строки, собранные pread'ом)
// в f32 со скейлом — вместо CPU-декода десятков тысяч строк.
extern "C" __global__ void ple_e4m3_bytes_scale_f32(
    const unsigned char* __restrict__ src,
    float* __restrict__ dst,
    int n, float scale)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = fp8_e4m3_to_f32((unsigned int)src[i]) * scale;
}
