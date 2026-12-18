// ── 14_gdn ──
// ─────────────── GDN (gated delta net) ───────────────
// Три операции qwen35 до этого исполнялись дефолтными CPU-реализациями
// Backend (to_cpu_f32 → хост-циклы → from_cpu_f32) на КАЖДОМ слое: у 27B
// 48 GDN-слоёв из 64, и профиль дал 97 мс из 142 мс на токен (68 %) только
// на них. Семантика повторяет CPU-эталон (см. backend.rs).

// Гейты: BA [T, 2Hv] → g = softplus(alpha + dt_bias)·a, beta = sigmoid(beta_raw).
extern "C" __global__ void gdn_gates_f32(const float* __restrict__ ba,
                                         const float* __restrict__ dt_bias,
                                         const float* __restrict__ a,
                                         float* __restrict__ g,
                                         float* __restrict__ b,
                                         int n, int h) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int hh = i % h;
    const float x = ba[i] + dt_bias[hh];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    g[i] = sp * a[hh];
    b[i] = 1.0f / (1.0f + expf(-ba[n + i]));
}

// conv1d (k) + SiLU по каналам + сдвиг свёрточного стейта (k-1).
// Bulk-вариант предыдущего: B строк за ОДИН запуск (grid.z = строка),
// состояние свёртки стопкой [b, c, K−1]. Нужен пакетному шагу: по-слотовые
// мелкие ядра стоили 164 мс из 170 мс шага (см. docs/plugin-platform-plan.md,
// раздел bulk-пакета).
extern "C" __global__ void gdn_conv_silu_rows_f32(const float* __restrict__ x,
                                                  const float* __restrict__ w,
                                                  const float* __restrict__ state,
                                                  float* __restrict__ y,
                                                  float* __restrict__ ns,
                                                  int c, int k) {
    const int row = blockIdx.z;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    const float* wch = w + (size_t)ch * k;
    const float* st = state + (size_t)row * c * (k - 1) + (size_t)ch * (k - 1);
    const float xr = x[(size_t)row * c + ch];
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        const float v = (j < k - 1) ? st[j] : xr;
        acc += wch[j] * v;
    }
    y[(size_t)row * c + ch] = acc / (1.0f + expf(-acc));
    float* nsch = ns + (size_t)row * c * (k - 1) + (size_t)ch * (k - 1);
    for (int j = 0; j < k - 1; ++j) {
        nsch[j] = (j + 1 < k - 1) ? st[j + 1] : xr;
    }
}

extern "C" __global__ void gdn_conv_silu_f32(const float* __restrict__ x,
                                             const float* __restrict__ w,
                                             const float* __restrict__ state,
                                             float* __restrict__ y,
                                             float* __restrict__ ns,
                                             int c, int k) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    const float* wch = w + (size_t)ch * k;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        const float v = (j < k - 1) ? state[(size_t)ch * (k - 1) + j] : x[ch];
        acc += wch[j] * v;
    }
    y[ch] = acc / (1.0f + expf(-acc));
    float* nsch = ns + (size_t)ch * (k - 1);
    for (int j = 0; j < k - 1; ++j) {
        nsch[j] = (j + 1 < k - 1) ? state[(size_t)ch * (k - 1) + j + 1] : x[ch];
    }
}

// L2-нормировка сегментов длины hd (первый 2·qk выходa conv).
extern "C" __global__ void gdn_l2norm_seg_f32(float* __restrict__ y, float eps,
                                              int hd) {
    extern __shared__ float ssum[];
    const int seg = blockIdx.x;
    float* row = y + (size_t)seg * hd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) acc += row[i] * row[i];
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(ssum[0] + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) row[i] *= inv;
}

// GDN causal depthwise conv для префилла (t>1): y[t,c] = Σ_j w[c,j]·at(c,t+j),
// at(c,p) = p < K−1 ? state[c·(K−1)+p] : x[(p−(K−1))·C + c]. Один поток на
// (t, c). Раньше этой операции не было на CUDA — дефолтный Backend гонял
// 37 МБ на слой через хост (23 мс/слой из 48, весь префилл упирался в это).
extern "C" __global__ void gdn_conv_seq_f32(const float* __restrict__ x,
                                            const float* __restrict__ w,
                                            const float* __restrict__ state,
                                            float* __restrict__ y,
                                            int t, int c, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= t * c) return;
    int tt = idx / c;
    int ch = idx - tt * c;
    const float* wch = w + (size_t)ch * k;
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        int p = tt + j;
        float v = (p < k - 1) ? state[(size_t)ch * (k - 1) + p]
                              : x[(size_t)(p - (k - 1)) * c + ch];
        acc += wch[j] * v;
    }
    y[idx] = acc;
}

// Новый conv-стейт = последние K−1 входов окна.
extern "C" __global__ void gdn_conv_state_f32(const float* __restrict__ x,
                                              const float* __restrict__ state,
                                              float* __restrict__ ns,
                                              int t, int c, int k) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= c * (k - 1)) return;
    int ch = idx / (k - 1);
    int j = idx - ch * (k - 1);
    int p = t + j;
    ns[idx] = (p < k - 1) ? state[(size_t)ch * (k - 1) + p]
                          : x[(size_t)(p - (k - 1)) * c + ch];
}

// L2-нормировка out-of-place (префилл): y = x / sqrt(Σx² + eps) по отрезкам
// длины hd. Та же редукция и тот же 1/sqrtf, что у in-place версии.
extern "C" __global__ void gdn_l2norm_out_f32(const float* __restrict__ x,
                                              float* __restrict__ y,
                                              float eps, int hd) {
    extern __shared__ float ssum[];
    const int seg = blockIdx.x;
    const float* row = x + (size_t)seg * hd;
    float* out = y + (size_t)seg * hd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) acc += row[i] * row[i];
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(ssum[0] + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) out[i] = row[i] * inv;
}

// Gated delta rule для S=128: state [Hv,128,128] (транспонирован как в ggml),
// один token-блок 16 токенов в shared один раз на блок. Схема повторяет
// Metal gdn_delta_rule_chunk_f32: s *= e^g; delta = (v − s·k)·β;
// s += k·delta; out = s·q/√S. Строка стейта — warp (lane = 0..31,
// элементы lane + e·32), строки блока — threadIdx.y.
#define GDN_S 128
#define GDN_C 16
#define GDN_ROWS 16
extern "C" __global__ void gdn_delta_rule_chunk_f32(
    const float* __restrict__ Q, const float* __restrict__ Kx,
    const float* __restrict__ V, const float* __restrict__ G,
    const float* __restrict__ B, float* __restrict__ STATE,
    float* __restrict__ OUT, int T, int Hk, int Hv) {
    __shared__ float kt[GDN_C * GDN_S];
    __shared__ float qt[GDN_C * GDN_S];
    __shared__ float gb[2 * GDN_C];
    const int lane = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + lane;
    const int h = blockIdx.y;
    const int row = blockIdx.x * GDN_ROWS + ty;
    if (h >= Hv || row >= GDN_S) return;
    const int hk = h % Hk;
    const float scale = 1.0f / sqrtf((float)GDN_S);
    float* srow = STATE + ((size_t)h * GDN_S + row) * GDN_S;
    float ls0 = srow[lane], ls1 = srow[lane + 32], ls2 = srow[lane + 64],
          ls3 = srow[lane + 96];
    for (int t0 = 0; t0 < T; t0 += GDN_C) {
        const int c = min(GDN_C, T - t0);
        for (int i = tid; i < GDN_C * GDN_S; i += 32 * GDN_ROWS) {
            const int tt = i / GDN_S, rest = i % GDN_S;
            const int l = rest % 32, ee = rest / 32;
            const int off = tt * GDN_S + l + ee * 32;
            if (tt < c) {
                kt[off] = Kx[((size_t)(t0 + tt) * Hk + hk) * GDN_S + ee * 32 + l];
                qt[off] = Q[((size_t)(t0 + tt) * Hk + hk) * GDN_S + ee * 32 + l];
            } else {
                kt[off] = 0.0f;
                qt[off] = 0.0f;
            }
        }
        if (tid < GDN_C) {
            gb[tid] = (tid < c) ? G[(t0 + tid) * Hv + h] : 0.0f;
            gb[GDN_C + tid] = (tid < c) ? B[(t0 + tid) * Hv + h] : 0.0f;
        }
        __syncthreads();
        for (int tt = 0; tt < c; ++tt) {
            const float eg = expf(gb[tt]);
            const float beta = gb[GDN_C + tt];
            const int tb = tt * GDN_S;
            ls0 *= eg; ls1 *= eg; ls2 *= eg; ls3 *= eg;
            float kv = ls0 * kt[tb + lane] + ls1 * kt[tb + lane + 32] +
                       ls2 * kt[tb + lane + 64] + ls3 * kt[tb + lane + 96];
            for (int off = 16; off > 0; off >>= 1)
                kv += __shfl_down_sync(0xffffffffu, kv, off);
            kv = __shfl_sync(0xffffffffu, kv, 0);
            const float delta =
                (V[((size_t)(t0 + tt) * Hv + h) * GDN_S + row] - kv) * beta;
            ls0 += kt[tb + lane] * delta;
            ls1 += kt[tb + lane + 32] * delta;
            ls2 += kt[tb + lane + 64] * delta;
            ls3 += kt[tb + lane + 96] * delta;
            float y = ls0 * qt[tb + lane] + ls1 * qt[tb + lane + 32] +
                      ls2 * qt[tb + lane + 64] + ls3 * qt[tb + lane + 96];
            for (int off = 16; off > 0; off >>= 1)
                y += __shfl_down_sync(0xffffffffu, y, off);
            if (lane == 0)
                OUT[((size_t)(t0 + tt) * Hv + h) * GDN_S + row] = y * scale;
        }
        __syncthreads();
    }
    srow[lane] = ls0;
    srow[lane + 32] = ls1;
    srow[lane + 64] = ls2;
    srow[lane + 96] = ls3;
}

// Bulk-вариант delta-rule: B слотов за ОДИН запуск (grid.z = слот).
// Входы — ОДИН пакетный буфер QKV [b, cq]: q/k/v берутся срезами по
// смещениям (q_off/k_off/v_off), шаг строки — in_stride. Стейты слотов
// передаются массивом указателей (как grouped-GEMM): у слотов свои тензоры,
// переделывать владельца состояния не нужно, а по-слотовые запуски исчезают.
extern "C" __global__ void gdn_delta_rule_slots_f32(
    const float* __restrict__ QKV, int q_off, int k_off, int v_off,
    int in_stride, const float* __restrict__ G, const float* __restrict__ B,
    float* __restrict__ OUT, int out_stride,
    const float* const* __restrict__ STATES, int T, int Hk, int Hv) {
    __shared__ float kt[GDN_C * GDN_S];
    __shared__ float qt[GDN_C * GDN_S];
    __shared__ float gb[2 * GDN_C];
    const int slot = blockIdx.z;
    const int lane = threadIdx.x;
    const int ty = threadIdx.y;
    const int tid = ty * 32 + lane;
    const int h = blockIdx.y;
    const int row = blockIdx.x * GDN_ROWS + ty;
    if (h >= Hv || row >= GDN_S) return;
    const float* Qs = QKV + q_off + (size_t)slot * in_stride;
    const float* Ks = QKV + k_off + (size_t)slot * in_stride;
    const float* Vs = QKV + v_off + (size_t)slot * in_stride;
    const float* Gs = G + (size_t)slot * T * Hv;
    const float* Bs = B + (size_t)slot * T * Hv;
    float* Os = OUT + (size_t)slot * out_stride;
    const int hk = h % Hk;
    const float scale = 1.0f / sqrtf((float)GDN_S);
    float* srow = const_cast<float*>(STATES[slot]) + ((size_t)h * GDN_S + row) * GDN_S;
    float ls0 = srow[lane], ls1 = srow[lane + 32], ls2 = srow[lane + 64],
          ls3 = srow[lane + 96];
    for (int t0 = 0; t0 < T; t0 += GDN_C) {
        const int c = min(GDN_C, T - t0);
        for (int i = tid; i < GDN_C * GDN_S; i += 32 * GDN_ROWS) {
            const int tt = i / GDN_S, rest = i % GDN_S;
            const int l = rest % 32, ee = rest / 32;
            const int off = tt * GDN_S + l + ee * 32;
            if (tt < c) {
                kt[off] = Ks[(size_t)(t0 + tt) * in_stride + hk * GDN_S + ee * 32 + l];
                qt[off] = Qs[(size_t)(t0 + tt) * in_stride + hk * GDN_S + ee * 32 + l];
            } else {
                kt[off] = 0.0f;
                qt[off] = 0.0f;
            }
        }
        if (tid < GDN_C) {
            gb[tid] = (tid < c) ? Gs[(t0 + tid) * Hv + h] : 0.0f;
            gb[GDN_C + tid] = (tid < c) ? Bs[(t0 + tid) * Hv + h] : 0.0f;
        }
        __syncthreads();
        for (int tt = 0; tt < c; ++tt) {
            const float eg = expf(gb[tt]);
            const float beta = gb[GDN_C + tt];
            const int tb = tt * GDN_S;
            ls0 *= eg; ls1 *= eg; ls2 *= eg; ls3 *= eg;
            float kv = ls0 * kt[tb + lane] + ls1 * kt[tb + lane + 32] +
                       ls2 * kt[tb + lane + 64] + ls3 * kt[tb + lane + 96];
            for (int off = 16; off > 0; off >>= 1)
                kv += __shfl_down_sync(0xffffffffu, kv, off);
            kv = __shfl_sync(0xffffffffu, kv, 0);
            const float delta =
                (Vs[(size_t)(t0 + tt) * in_stride + h * GDN_S + row] - kv) * beta;
            ls0 += kt[tb + lane] * delta;
            ls1 += kt[tb + lane + 32] * delta;
            ls2 += kt[tb + lane + 64] * delta;
            ls3 += kt[tb + lane + 96] * delta;
            float y = ls0 * qt[tb + lane] + ls1 * qt[tb + lane + 32] +
                      ls2 * qt[tb + lane + 64] + ls3 * qt[tb + lane + 96];
            for (int off = 16; off > 0; off >>= 1)
                y += __shfl_down_sync(0xffffffffu, y, off);
            if (lane == 0)
                Os[(size_t)(t0 + tt) * out_stride + h * GDN_S + row] = y * scale;
        }
        __syncthreads();
    }
    srow[lane] = ls0;
    srow[lane + 32] = ls1;
    srow[lane + 64] = ls2;
    srow[lane + 96] = ls3;
}

// conv+silu по строкам пакета; состояние свёртки каждого слота — НА МЕСТЕ
// (массив указателей, как в delta-rule выше).
extern "C" __global__ void gdn_conv_silu_slots_f32(const float* __restrict__ x,
                                                   const float* __restrict__ w,
                                                   const float* const* __restrict__ STATES,
                                                   float* __restrict__ y,
                                                   int c, int k) {
    const int slot = blockIdx.z;
    const int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= c) return;
    const float* wch = w + (size_t)ch * k;
    float* st = const_cast<float*>(STATES[slot]) + (size_t)ch * (k - 1);
    const float xr = x[(size_t)slot * c + ch];
    float acc = 0.0f;
    for (int j = 0; j < k; ++j) {
        const float v = (j < k - 1) ? st[j] : xr;
        acc += wch[j] * v;
    }
    y[(size_t)slot * c + ch] = acc / (1.0f + expf(-acc));
    for (int j = 0; j < k - 1; ++j) {
        st[j] = (j + 1 < k - 1) ? st[j + 1] : xr;
    }
}

// L2-нормировка по строкам: каждая строка — `segs` отрезков длины hd.
extern "C" __global__ void gdn_l2norm_rows_f32(const float* __restrict__ x,
                                               float* __restrict__ y,
                                               int hd, int segs, int stride,
                                               float eps) {
    extern __shared__ float ssum[];
    const int row = blockIdx.y;
    const int seg = blockIdx.x;
    if (seg >= segs) return;
    const size_t base = (size_t)row * stride + (size_t)seg * hd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = x[base + i];
        acc += v * v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(ssum[0] + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) y[base + i] = x[base + i] * inv;
}

// Гейтовая RMS-норма GDN: y = x·inv·w·silu(z), inv = 1/√(mean(x²)+eps) по
// отрезкам hd. Один блок на строку (hd ≤ 1024).
extern "C" __global__ void gdn_norm_gated_f32(const float* __restrict__ x,
                                              const float* __restrict__ z,
                                              const float* __restrict__ w,
                                              float* __restrict__ y, int hd,
                                              float eps) {
    extern __shared__ float ssum[];
    const size_t base = (size_t)blockIdx.x * hd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = x[base + i];
        acc += v * v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(ssum[0] / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float zz = z[base + i];
        y[base + i] = x[base + i] * inv * w[i] * (zz / (1.0f + expf(-zz)));
    }
}


// Prefill-вариант gated delta rule: состояние головы [s, s] живёт в shared
// памяти блока (16 строк × s) на всю последовательность t — глобальный трафик
// состояния всего 2×s² на голову вместо O(t·s²). Блок = 16 строк состояния
// одной головы, 128 потоков = 8 потоков на строку (каждый свой срез d с шагом
// 8, суммы kv/o свёртываются shfl_xor внутри 8-полосной группы). Требует
// s == vdim и s % 16 == 0.
extern "C" __global__ void gdn_delta_rule_rpt_shared_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    int t, int hk, int hv, int s)
{
    const int ROWS = 16;
    const int h = blockIdx.x;
    const int j0 = blockIdx.y * ROWS;
    const int tid = threadIdx.x;
    extern __shared__ float sh[];
    float* sS = sh;                 // [ROWS, s]
    float* qs = sS + ROWS * s;      // [s]
    float* ks = qs + s;             // [s]
    float* gs = ks + s;             // [1]
    float* bs = gs + 1;             // [1]
    const int rep = hv / hk;
    const int hq = h / rep;
    const float qscale = rsqrtf((float)s);
    float* st_g = state + (size_t)h * s * s + (size_t)j0 * s;
    for (int i = tid; i < ROWS * s; i += blockDim.x) sS[i] = st_g[i];
    const int lane_in_row = tid & 7;
    const int rlocal = tid >> 3;
    if (rlocal >= ROWS) return;
    float* Srow = sS + rlocal * s;
    const int j = j0 + rlocal;
    for (int tt = 0; tt < t; ++tt) {
        for (int d = tid; d < s; d += blockDim.x) {
            qs[d] = q[(size_t)(tt * hk + hq) * s + d] * qscale;
            ks[d] = k[(size_t)(tt * hk + hq) * s + d];
        }
        if (tid == 0) {
            gs[0] = g[tt * hv + h];
            bs[0] = beta[tt * hv + h];
        }
        __syncthreads();
        const float eg = expf(gs[0]);
        const float b = bs[0];
        float kv = 0.0f;
        for (int d = lane_in_row; d < s; d += 8) kv += Srow[d] * ks[d];
        kv *= eg;
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        kv += __shfl_xor_sync(0xffffffffu, kv, 4);
        const float vv = v[((size_t)tt * hv + h) * s + j];
        const float delta = (vv - kv) * b;
        float o = 0.0f;
        for (int d = lane_in_row; d < s; d += 8) {
            const float sv = Srow[d] * eg + delta * ks[d];
            Srow[d] = sv;
            o += sv * qs[d];
        }
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        if (lane_in_row == 0) out[((size_t)tt * hv + h) * s + j] = o;
        __syncthreads();
    }
    for (int i = tid; i < ROWS * s; i += blockDim.x) st_g[i] = sS[i];
}

// Gated delta rule Qwen4 (repeat_interleave): v-голова h берёт q/k-голову
// h / (hv/hk) — в отличие от ggml-ядра (h % hk) это НЕ одна и та же
// перестановка при hv != hk, поэтому отдельное ядро. Состояние — транспонированное
// [v_dim, k_dim] на голову (строка j: S[j][d] = S_orig[d][j]); q/k уже
// l2-нормированы, масштаб q (1/√k_dim) — внутри.
// Точный порядок reference: S ← S·e^g; kv = Sᵀk; δ = (v−kv)·β; S += k⊗δ;
// o = Sᵀq. Один блок на v-голову, поток на строку v_dim.
extern "C" __global__ void gdn_delta_rule_rpt_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    float* __restrict__ state,
    float* __restrict__ out,
    int t, int hk, int hv, int s)
{
    extern __shared__ float sh[];
    float* qs = sh;
    float* ks = sh + s;
    float* gs = sh + 2 * s;
    float* bs = sh + 2 * s + 1;
    const int h = blockIdx.x;
    const int rep = hv / hk;
    const int hq = h / rep;
    const int j = threadIdx.x;
    const float qscale = rsqrtf((float)s);
    float* S = state + (size_t)h * s * s;
    for (int tt = 0; tt < t; ++tt) {
        __syncthreads();
        if (j == 0) {
            gs[0] = g[tt * hv + h];
            bs[0] = beta[tt * hv + h];
        }
        for (int d = j; d < s; d += blockDim.x) {
            qs[d] = q[(size_t)(tt * hk + hq) * s + d] * qscale;
            ks[d] = k[(size_t)(tt * hk + hq) * s + d];
        }
        __syncthreads();
        const float eg = expf(gs[0]);
        const float b = bs[0];
        float kv = 0.0f;
        for (int d = 0; d < s; ++d) kv += (S[j * s + d] * eg) * ks[d];
        const float delta = (v[(size_t)(tt * hv + h) * s + j] - kv) * b;
        float o = 0.0f;
        for (int d = 0; d < s; ++d) {
            const float sv = S[j * s + d] * eg + delta * ks[d];
            S[j * s + d] = sv;
            o += sv * qs[d];
        }
        out[(size_t)(tt * hv + h) * s + j] = o;
    }
}

// Qwen4 GDN output gate (sigmoid): y = rmsnorm(x)·w·sigmoid(z) по отрезкам hd.
extern "C" __global__ void gdn_norm_sigmoid_f32(
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ w,
    float* __restrict__ y,
    int hd, float eps)
{
    extern __shared__ float ssum[];
    const size_t base = (size_t)blockIdx.x * (size_t)hd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = x[base + i];
        acc += v * v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float zz = z[base + i];
        y[base + i] = x[base + i] * inv * w[i] * (1.0f / (1.0f + __expf(-zz)));
    }
}

// RMSNorm(x)·w·sigmoid(z) с bf16 x и z (GDN prefill: delta out/z bf16)
// → bf16 y. Один блок 128 потоков на строку hd=128.
extern "C" __global__ void gdn_norm_sigmoid_bf16io_f32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int hd, float eps)
{
    __shared__ float ssum[128];
    const size_t base = (size_t)blockIdx.x * (size_t)hd;
    float v = 0.0f;
    if ((int)threadIdx.x < hd) {
        v = __bfloat162float(x[base + threadIdx.x]);
    }
    float acc = v * v;
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = 64; off > 0; off >>= 1) {
        if ((int)threadIdx.x < off)
            ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / (float)hd + eps);
    if ((int)threadIdx.x < hd) {
        const float zz = __bfloat162float(z[base + threadIdx.x]);
        const float r = v * inv * w[threadIdx.x] * (1.0f / (1.0f + __expf(-zz)));
        y[base + threadIdx.x] = __float2bfloat16_rn(r);
    }
}

// RMSNorm(x)·w·sigmoid(z) сразу в bf16 (Qwen4 prefill: out_proj идёт
// bf16-GEMM, отдельный cast не нужен — вдвое меньше трафика).
extern "C" __global__ void gdn_norm_sigmoid_bf16_f32(
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int hd, float eps)
{
    extern __shared__ float ssum[];
    const size_t base = (size_t)blockIdx.x * (size_t)hd;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float v = x[base + i];
        acc += v * v;
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = rsqrtf(ssum[0] / (float)hd + eps);
    for (int i = threadIdx.x; i < hd; i += blockDim.x) {
        const float zz = z[base + i];
        const float v = x[base + i] * inv * w[i] * (1.0f / (1.0f + __expf(-zz)));
        y[base + i] = __float2bfloat16_rn(v);
    }
}

// Qwen4 GDN tail: causal depthwise conv + silu + сдвиг conv-стейта ОДНИМ
// кернелом (x [t, c] → y [t, c] = silu(conv), ns [c, k-1]).
extern "C" __global__ void gdn_qwen4_conv_silu_state_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ state,
    float* __restrict__ y,
    float* __restrict__ ns,
    int t, int c, int k)
{
    const int nconv = t * c;
    const int total = nconv + c * (k - 1);
    const int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    if (idx < nconv) {
        const int tt = idx / c;
        const int ch = idx - tt * c;
        const float* wch = w + (size_t)ch * (size_t)k;
        float acc = 0.0f;
        for (int j = 0; j < k; ++j) {
            const int p = tt + j;
            const float v = (p < k - 1) ? state[(size_t)ch * (size_t)(k - 1) + (size_t)p]
                                        : x[(size_t)(p - (k - 1)) * (size_t)c + (size_t)ch];
            acc += wch[j] * v;
        }
        y[idx] = acc / (1.0f + __expf(-acc));
    } else {
        const int j = idx - nconv;
        const int ch = j / (k - 1);
        const int s = j - ch * (k - 1);
        const int p = t + s;
        ns[j] = (p < k - 1) ? state[(size_t)ch * (size_t)(k - 1) + (size_t)p]
                            : x[(size_t)(p - (k - 1)) * (size_t)c + (size_t)ch];
    }
}

// Векторный conv+silu+state (4 канала на поток, float4): та же математика,
// но в 4 раза меньше потоков и 128-битные загрузки/записи. Сетка:
// (t + k - 1, ceil((c/4)/256)); block 256.
extern "C" __global__ void gdn_qwen4_conv_silu_state_v2_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ state,
    float* __restrict__ y,
    float* __restrict__ ns,
    int t, int c, int k)
{
    const int c4 = c >> 2;
    const int quad = blockIdx.y * blockDim.x + threadIdx.x;
    if (quad >= c4) return;
    const int ch = quad * 4;
    const int pos = blockIdx.x;
    const int st = k - 1;
    if (pos < t) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        const float* w0 = w + (size_t)(ch + 0) * k;
        const float* w1 = w + (size_t)(ch + 1) * k;
        const float* w2 = w + (size_t)(ch + 2) * k;
        const float* w3 = w + (size_t)(ch + 3) * k;
        for (int j = 0; j < k; ++j) {
            const int p = pos + j;
            float4 v;
            if (p < st) {
                const int si = p;
                v.x = state[(size_t)(ch + 0) * st + si];
                v.y = state[(size_t)(ch + 1) * st + si];
                v.z = state[(size_t)(ch + 2) * st + si];
                v.w = state[(size_t)(ch + 3) * st + si];
            } else {
                const int row = p - st;
                v = *reinterpret_cast<const float4*>(x + (size_t)row * c + ch);
            }
            a0 += w0[j] * v.x;
            a1 += w1[j] * v.y;
            a2 += w2[j] * v.z;
            a3 += w3[j] * v.w;
        }
        float4 o;
        o.x = a0 / (1.0f + __expf(-a0));
        o.y = a1 / (1.0f + __expf(-a1));
        o.z = a2 / (1.0f + __expf(-a2));
        o.w = a3 / (1.0f + __expf(-a3));
        *reinterpret_cast<float4*>(y + (size_t)pos * c + ch) = o;
    } else {
        const int s = pos - t;
        const int p = t + s;
        float4 v;
        if (p < st) {
            v.x = state[(size_t)(ch + 0) * st + p];
            v.y = state[(size_t)(ch + 1) * st + p];
            v.z = state[(size_t)(ch + 2) * st + p];
            v.w = state[(size_t)(ch + 3) * st + p];
        } else {
            const int row = p - st;
            v = *reinterpret_cast<const float4*>(x + (size_t)row * c + ch);
        }
        ns[(size_t)(ch + 0) * st + s] = v.x;
        ns[(size_t)(ch + 1) * st + s] = v.y;
        ns[(size_t)(ch + 2) * st + s] = v.z;
        ns[(size_t)(ch + 3) * st + s] = v.w;
    }
}

// Conv+silu+state с bf16-входом/выходом (GDN prefill: qkv-проекция bf16).
extern "C" __global__ void gdn_qwen4_conv_silu_state_v2_bf16(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ state,
    __nv_bfloat16* __restrict__ y,
    float* __restrict__ ns,
    int t, int c, int k)
{
    const int c4 = c >> 2;
    const int quad = blockIdx.y * blockDim.x + threadIdx.x;
    if (quad >= c4) return;
    const int ch = quad * 4;
    const int pos = blockIdx.x;
    const int st = k - 1;
    if (pos < t) {
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        const float* w0 = w + (size_t)(ch + 0) * k;
        const float* w1 = w + (size_t)(ch + 1) * k;
        const float* w2 = w + (size_t)(ch + 2) * k;
        const float* w3 = w + (size_t)(ch + 3) * k;
        for (int j = 0; j < k; ++j) {
            const int p = pos + j;
            float4 v;
            if (p < st) {
                const int si = p;
                v.x = state[(size_t)(ch + 0) * st + si];
                v.y = state[(size_t)(ch + 1) * st + si];
                v.z = state[(size_t)(ch + 2) * st + si];
                v.w = state[(size_t)(ch + 3) * st + si];
            } else {
                const int row = p - st;
                const uint2 u = *reinterpret_cast<const uint2*>(
                    x + (size_t)row * c + ch);
                const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&u);
                v.x = __bfloat162float(bh[0]);
                v.y = __bfloat162float(bh[1]);
                v.z = __bfloat162float(bh[2]);
                v.w = __bfloat162float(bh[3]);
            }
            a0 += w0[j] * v.x;
            a1 += w1[j] * v.y;
            a2 += w2[j] * v.z;
            a3 += w3[j] * v.w;
        }
        float4 o;
        o.x = a0 / (1.0f + __expf(-a0));
        o.y = a1 / (1.0f + __expf(-a1));
        o.z = a2 / (1.0f + __expf(-a2));
        o.w = a3 / (1.0f + __expf(-a3));
        __nv_bfloat162 h0 = __floats2bfloat162_rn(o.x, o.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(o.z, o.w);
        uint2 ov;
        ov.x = *reinterpret_cast<unsigned*>(&h0);
        ov.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(y + (size_t)pos * c + ch) = ov;
    } else {
        const int s = pos - t;
        const int p = t + s;
        float4 v;
        if (p < st) {
            v.x = state[(size_t)(ch + 0) * st + p];
            v.y = state[(size_t)(ch + 1) * st + p];
            v.z = state[(size_t)(ch + 2) * st + p];
            v.w = state[(size_t)(ch + 3) * st + p];
        } else {
            const int row = p - st;
            const uint2 u = *reinterpret_cast<const uint2*>(
                x + (size_t)row * c + ch);
            const __nv_bfloat16* bh = reinterpret_cast<const __nv_bfloat16*>(&u);
            v.x = __bfloat162float(bh[0]);
            v.y = __bfloat162float(bh[1]);
            v.z = __bfloat162float(bh[2]);
            v.w = __bfloat162float(bh[3]);
        }
        ns[(size_t)(ch + 0) * st + s] = v.x;
        ns[(size_t)(ch + 1) * st + s] = v.y;
        ns[(size_t)(ch + 2) * st + s] = v.z;
        ns[(size_t)(ch + 3) * st + s] = v.w;
    }
}

// Qwen4 delta rule по УПАКОВАННОМУ qkv [t, in_stride] (q|k|v в одной строке,
// q/k уже l2-нормированы): state инкрементируется НА МЕСТЕ (без копии 2 МБ).
extern "C" __global__ void gdn_qwen4_delta_packed_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    float* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride)
{
    const int ROWS = 16;
    const int h = blockIdx.x;
    const int j0 = blockIdx.y * ROWS;
    const int tid = threadIdx.x;
    extern __shared__ float sh[];
    float* sS = sh;
    float* qs = sS + ROWS * s;
    float* ks = qs + s;
    float* gs = ks + s;
    float* bs = gs + 1;
    const int rep = hv / hk;
    const int hq = h / rep;
    const float qscale = rsqrtf((float)s);
    const float* st_g = state + (size_t)h * (size_t)s * (size_t)s + (size_t)j0 * (size_t)s;
    for (int i = tid; i < ROWS * s; i += blockDim.x) sS[i] = st_g[i];
    const int lane_in_row = tid & 7;
    const int rlocal = tid >> 3;
    if (rlocal >= ROWS) return;
    float* Srow = sS + rlocal * s;
    const int j = j0 + rlocal;
    for (int tt = 0; tt < t; ++tt) {
        const float* row = qkv + (size_t)tt * (size_t)in_stride;
        for (int d = tid; d < s; d += blockDim.x) {
            qs[d] = row[q_off + hq * s + d] * qscale;
            ks[d] = row[k_off + hq * s + d];
        }
        if (tid == 0) {
            gs[0] = g[(size_t)tt * (size_t)hv + (size_t)h];
            bs[0] = beta[(size_t)tt * (size_t)hv + (size_t)h];
        }
        __syncthreads();
        const float eg = expf(gs[0]);
        const float b = bs[0];
        float kv = 0.0f;
        for (int d = lane_in_row; d < s; d += 8) kv += Srow[d] * ks[d];
        kv *= eg;
        kv += __shfl_xor_sync(0xffffffffu, kv, 1);
        kv += __shfl_xor_sync(0xffffffffu, kv, 2);
        kv += __shfl_xor_sync(0xffffffffu, kv, 4);
        const float vv = row[v_off + h * s + j];
        const float delta = (vv - kv) * b;
        float o = 0.0f;
        for (int d = lane_in_row; d < s; d += 8) {
            const float sv = Srow[d] * eg + delta * ks[d];
            Srow[d] = sv;
            o += sv * qs[d];
        }
        o += __shfl_xor_sync(0xffffffffu, o, 1);
        o += __shfl_xor_sync(0xffffffffu, o, 2);
        o += __shfl_xor_sync(0xffffffffu, o, 4);
        if (lane_in_row == 0) out[((size_t)tt * (size_t)hv + (size_t)h) * (size_t)s + (size_t)j] = o;
        __syncthreads();
    }
    float* ost_g = out_state + (size_t)h * (size_t)s * (size_t)s + (size_t)j0 * (size_t)s;
    for (int i = tid; i < ROWS * s; i += blockDim.x) ost_g[i] = sS[i];
}

// Qwen4 delta rule v2: состояние в РЕГИСТРАХ (4 строки на варп, 8 варпов,
// блок = 32 строки состояния), q/k — в shared на токен. Рассчитан на
// kdim=128 (4 элемента на lane); другие размерности идут старым путём.
extern "C" __global__ void gdn_qwen4_delta_packed_v2_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    float* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride)
{
    extern __shared__ float sh[];
    float* sq = sh;
    float* sk = sh + s;
    float* seg = sh + 2 * s;
    float* sbeta = seg + 1;
    const int h = blockIdx.x;
    if (h >= hv) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int jbase = blockIdx.y * 32 + warp * 4;
    const int rep = hv / hk;
    const int hq = h / rep;
    const float qscale = rsqrtf((float)s);
    float st[4][4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = jbase + r;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            st[r][k] = (j < s)
                ? state[(size_t)h * (size_t)s * (size_t)s + (size_t)j * (size_t)s
                        + (size_t)(lane + 32 * k)]
                : 0.0f;
        }
    }
    for (int tt = 0; tt < t; ++tt) {
        const float* row = qkv + (size_t)tt * (size_t)in_stride;
        if (threadIdx.x < s) {
            sq[threadIdx.x] = row[q_off + hq * s + threadIdx.x] * qscale;
        } else if (threadIdx.x < 2 * s) {
            sk[threadIdx.x - s] = row[k_off + hq * s + (threadIdx.x - s)];
        }
        if (threadIdx.x == 0) {
            seg[0] = expf(g[(size_t)tt * (size_t)hv + (size_t)h]);
            sbeta[0] = beta[(size_t)tt * (size_t)hv + (size_t)h];
        }
        __syncthreads();
        const float eg = seg[0];
        const float b = sbeta[0];
        const float q0 = sq[lane], q1 = sq[lane + 32], q2 = sq[lane + 64], q3 = sq[lane + 96];
        const float k0 = sk[lane], k1 = sk[lane + 32], k2 = sk[lane + 64], k3 = sk[lane + 96];
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            const int j = jbase + r;
            float kv = st[r][0] * k0 + st[r][1] * k1 + st[r][2] * k2 + st[r][3] * k3;
            kv += __shfl_xor_sync(0xffffffffu, kv, 16);
            kv += __shfl_xor_sync(0xffffffffu, kv, 8);
            kv += __shfl_xor_sync(0xffffffffu, kv, 4);
            kv += __shfl_xor_sync(0xffffffffu, kv, 2);
            kv += __shfl_xor_sync(0xffffffffu, kv, 1);
            const float vv = (j < s) ? row[v_off + (size_t)h * (size_t)s + (size_t)j] : 0.0f;
            const float delta = (vv - kv * eg) * b;
            st[r][0] = st[r][0] * eg + delta * k0;
            st[r][1] = st[r][1] * eg + delta * k1;
            st[r][2] = st[r][2] * eg + delta * k2;
            st[r][3] = st[r][3] * eg + delta * k3;
            float o = st[r][0] * q0 + st[r][1] * q1 + st[r][2] * q2 + st[r][3] * q3;
            o += __shfl_xor_sync(0xffffffffu, o, 16);
            o += __shfl_xor_sync(0xffffffffu, o, 8);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            if (lane == 0 && j < s) {
                out[((size_t)tt * (size_t)hv + (size_t)h) * (size_t)s + (size_t)j] = o;
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 4; ++r) {
        const int j = jbase + r;
        if (j >= s) continue;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            out_state[(size_t)h * (size_t)s * (size_t)s + (size_t)j * (size_t)s
                      + (size_t)(lane + 32 * k)] = st[r][k];
        }
    }
}

// Qwen4 delta rule v2 с тайлом токенов (CH=16): q/k всех 16 токенов грузятся
// в shared одним кооперативным проходом, внутри тайла нет __syncthreads на
// каждый токен (было 2 барьера/токен — главный латентностный сток).
extern "C" __global__ void gdn_qwen4_delta_packed_v2_tile_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    float* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride)
{
    const int CH = 16;
    extern __shared__ float gdn_smem[];
    // q/k: [tt][lane 0..7][20] (16 значений + 4 паддинга) — float4-загрузки
    // без банк-конфликтов; v: [tt][s].
    const int QS = 8 * 20;
    float* sq = gdn_smem;
    float* sk = sq + CH * QS;
    float* sv = sk + CH * QS;
    float* seg = sv + CH * s;
    float* sbeta = seg + CH;
    const int h = blockIdx.x;
    if (h >= hv) return;
    const int warp = threadIdx.x >> 5;
    const int nwarps = (int)(blockDim.x >> 5);
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 3;          // 0..3 — строка j внутри варпа
    const int l = lane & 7;             // 0..7 — срез из 16 измерений k
    const int jbase = blockIdx.y * (nwarps * 4) + warp * 4 + grp;
    const int rep = hv / hk;
    const int hq = h / rep;
    const float qscale = rsqrtf((float)s);
    // 8 потоков на строку состояния: каждому 16 последовательных измерений
    // (векторные float4 при загрузке/выгрузке). Раньше строка была размазана
    // по 32 lane → 10 shfl/строку/токен; теперь 3 shfl и broadcast.
    float st[16];
    if (jbase < s) {
        const float* src = state + ((size_t)h * (size_t)s + (size_t)jbase) * (size_t)s
                         + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = src[kk];
    } else {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = 0.0f;
    }
    // shared-раскладка q/k: [tt][kk][8] — поток l читает kk*8+l без конфликтов.
    for (int t0 = 0; t0 < t; t0 += CH) {
        const int c = (t - t0 < CH) ? (t - t0) : CH;
        for (int tt = warp; tt < c; tt += nwarps) {
            const float* row = qkv + (size_t)(t0 + tt) * (size_t)in_stride;
            const float* qr = row + q_off + hq * s;
            const float* kr = row + k_off + hq * s;
            const float* vr = row + v_off + h * s;
            float qv[4], kv[4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                qv[kk] = (d < s) ? qr[d] : 0.0f;
                kv[kk] = (d < s) ? kr[d] : 0.0f;
                if (d < s) sv[tt * s + d] = vr[d];
            }
            float qss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
            float kss = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qss += __shfl_xor_sync(0xffffffffu, qss, off);
                kss += __shfl_xor_sync(0xffffffffu, kss, off);
            }
            const float qinv = 1.0f / sqrtf(qss + 1e-6f);
            const float kinv = 1.0f / sqrtf(kss + 1e-6f);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                if (d < s) {
                    const int ll = d >> 4;
                    const int kk2 = d & 15;
                    sq[(tt * 8 + ll) * 20 + kk2] = (qv[kk] * qinv) * qscale;
                    sk[(tt * 8 + ll) * 20 + kk2] = kv[kk] * kinv;
                }
            }
        }
        if (threadIdx.x < c) {
            const int gtt = t0 + threadIdx.x;
            seg[threadIdx.x] = expf(g[(size_t)gtt * (size_t)hv + (size_t)h]);
            sbeta[threadIdx.x] = beta[(size_t)gtt * (size_t)hv + (size_t)h];
        }
        __syncthreads();
        for (int tt = 0; tt < c; ++tt) {
            const int gtt = t0 + tt;
            const float* row = qkv + (size_t)gtt * (size_t)in_stride;
            const float* qp = sq + (tt * 8 + l) * 20;
            const float* kp = sk + (tt * 8 + l) * 20;
            float kvv[16], qvv[16];
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 4) {
                const float4 q4 = *reinterpret_cast<const float4*>(qp + kk);
                const float4 k4 = *reinterpret_cast<const float4*>(kp + kk);
                qvv[kk + 0] = q4.x; qvv[kk + 1] = q4.y;
                qvv[kk + 2] = q4.z; qvv[kk + 3] = q4.w;
                kvv[kk + 0] = k4.x; kvv[kk + 1] = k4.y;
                kvv[kk + 2] = k4.z; kvv[kk + 3] = k4.w;
            }
            float dot = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) dot += st[kk] * kvv[kk];
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            const float eg = seg[tt];
            const float b = sbeta[tt];
            const float vv = (jbase < s) ? sv[tt * s + jbase] : 0.0f;
            const float delta = (vv - dot * eg) * b;
            float o = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                st[kk] = st[kk] * eg + delta * kvv[kk];
                o += st[kk] * qvv[kk];
            }
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            if (l == 0 && jbase < s) {
                out[((size_t)gtt * (size_t)hv + (size_t)h) * (size_t)s + (size_t)jbase] = o;
            }
        }
        __syncthreads();
    }
    if (jbase < s) {
        float* dst = out_state + ((size_t)h * (size_t)s + (size_t)jbase) * (size_t)s
                   + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) dst[kk] = st[kk];
    }
}

extern "C" __global__ void gdn_qwen4_delta_packed_v2_tile_bf16out_f32(
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    __nv_bfloat16* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride)
{
    const int CH = 16;
    extern __shared__ float gdn_smem[];
    // q/k: [tt][lane 0..7][20] (16 значений + 4 паддинга) — float4-загрузки
    // без банк-конфликтов; v: [tt][s].
    const int QS = 8 * 20;
    float* sq = gdn_smem;
    float* sk = sq + CH * QS;
    float* sv = sk + CH * QS;
    float* seg = sv + CH * s;
    float* sbeta = seg + CH;
    const int h = blockIdx.x;
    if (h >= hv) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 3;          // 0..3 — строка j внутри варпа
    const int l = lane & 7;             // 0..7 — срез из 16 измерений k
    const int jbase = blockIdx.y * 32 + warp * 4 + grp;
    const int rep = hv / hk;
    const int hq = h / rep;
    const float qscale = rsqrtf((float)s);
    // 8 потоков на строку состояния: каждому 16 последовательных измерений
    // (векторные float4 при загрузке/выгрузке). Раньше строка была размазана
    // по 32 lane → 10 shfl/строку/токен; теперь 3 shfl и broadcast.
    float st[16];
    if (jbase < s) {
        const float* src = state + ((size_t)h * (size_t)s + (size_t)jbase) * (size_t)s
                         + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = src[kk];
    } else {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = 0.0f;
    }
    // shared-раскладка q/k: [tt][kk][8] — поток l читает kk*8+l без конфликтов.
    for (int t0 = 0; t0 < t; t0 += CH) {
        const int c = (t - t0 < CH) ? (t - t0) : CH;
        for (int tt = warp; tt < c; tt += 8) {
            const float* row = qkv + (size_t)(t0 + tt) * (size_t)in_stride;
            const float* qr = row + q_off + hq * s;
            const float* kr = row + k_off + hq * s;
            const float* vr = row + v_off + h * s;
            float qv[4], kv[4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                qv[kk] = (d < s) ? qr[d] : 0.0f;
                kv[kk] = (d < s) ? kr[d] : 0.0f;
                if (d < s) sv[tt * s + d] = vr[d];
            }
            float qss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
            float kss = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qss += __shfl_xor_sync(0xffffffffu, qss, off);
                kss += __shfl_xor_sync(0xffffffffu, kss, off);
            }
            const float qinv = 1.0f / sqrtf(qss + 1e-6f);
            const float kinv = 1.0f / sqrtf(kss + 1e-6f);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                if (d < s) {
                    const int ll = d >> 4;
                    const int kk2 = d & 15;
                    sq[(tt * 8 + ll) * 20 + kk2] = (qv[kk] * qinv) * qscale;
                    sk[(tt * 8 + ll) * 20 + kk2] = kv[kk] * kinv;
                }
            }
        }
        if (threadIdx.x < c) {
            const int gtt = t0 + threadIdx.x;
            seg[threadIdx.x] = expf(g[(size_t)gtt * (size_t)hv + (size_t)h]);
            sbeta[threadIdx.x] = beta[(size_t)gtt * (size_t)hv + (size_t)h];
        }
        __syncthreads();
        for (int tt = 0; tt < c; ++tt) {
            const int gtt = t0 + tt;
            const float* row = qkv + (size_t)gtt * (size_t)in_stride;
            const float* qp = sq + (tt * 8 + l) * 20;
            const float* kp = sk + (tt * 8 + l) * 20;
            float kvv[16], qvv[16];
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 4) {
                const float4 q4 = *reinterpret_cast<const float4*>(qp + kk);
                const float4 k4 = *reinterpret_cast<const float4*>(kp + kk);
                qvv[kk + 0] = q4.x; qvv[kk + 1] = q4.y;
                qvv[kk + 2] = q4.z; qvv[kk + 3] = q4.w;
                kvv[kk + 0] = k4.x; kvv[kk + 1] = k4.y;
                kvv[kk + 2] = k4.z; kvv[kk + 3] = k4.w;
            }
            float dot = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) dot += st[kk] * kvv[kk];
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            const float eg = seg[tt];
            const float b = sbeta[tt];
            const float vv = (jbase < s) ? sv[tt * s + jbase] : 0.0f;
            const float delta = (vv - dot * eg) * b;
            float o = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                st[kk] = st[kk] * eg + delta * kvv[kk];
                o += st[kk] * qvv[kk];
            }
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            if (l == 0 && jbase < s) {
                out[((size_t)gtt * (size_t)hv + (size_t)h) * (size_t)s + (size_t)jbase] = __float2bfloat16_rn(o);
            }
        }
        __syncthreads();
    }
    if (jbase < s) {
        float* dst = out_state + ((size_t)h * (size_t)s + (size_t)jbase) * (size_t)s
                   + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) dst[kk] = st[kk];
    }
}

extern "C" __global__ void gdn_qwen4_delta_packed_v2_tile_bf16_f32(
    const __nv_bfloat16* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    __nv_bfloat16* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride)
{
    const int CH = 16;
    extern __shared__ float gdn_smem[];
    // q/k: [tt][lane 0..7][20] (16 значений + 4 паддинга) — float4-загрузки
    // без банк-конфликтов; v: [tt][s].
    const int QS = 8 * 20;
    float* sq = gdn_smem;
    float* sk = sq + CH * QS;
    float* sv = sk + CH * QS;
    float* seg = sv + CH * s;
    float* sbeta = seg + CH;
    const int h = blockIdx.x;
    if (h >= hv) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int grp = lane >> 3;          // 0..3 — строка j внутри варпа
    const int l = lane & 7;             // 0..7 — срез из 16 измерений k
    const int jbase = blockIdx.y * 32 + warp * 4 + grp;
    const int rep = hv / hk;
    const int hq = h / rep;
    const float qscale = rsqrtf((float)s);
    // 8 потоков на строку состояния: каждому 16 последовательных измерений
    // (векторные float4 при загрузке/выгрузке). Раньше строка была размазана
    // по 32 lane → 10 shfl/строку/токен; теперь 3 shfl и broadcast.
    float st[16];
    if (jbase < s) {
        const float* src = state + ((size_t)h * (size_t)s + (size_t)jbase) * (size_t)s
                         + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = src[kk];
    } else {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = 0.0f;
    }
    // shared-раскладка q/k: [tt][kk][8] — поток l читает kk*8+l без конфликтов.
    for (int t0 = 0; t0 < t; t0 += CH) {
        const int c = (t - t0 < CH) ? (t - t0) : CH;
        for (int tt = warp; tt < c; tt += 8) {
            const __nv_bfloat16* row = qkv + (size_t)(t0 + tt) * (size_t)in_stride;
            const __nv_bfloat16* qr = row + q_off + hq * s;
            const __nv_bfloat16* kr = row + k_off + hq * s;
            const __nv_bfloat16* vr = row + v_off + h * s;
            float qv[4], kv[4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                qv[kk] = (d < s) ? __bfloat162float(qr[d]) : 0.0f;
                kv[kk] = (d < s) ? __bfloat162float(kr[d]) : 0.0f;
                if (d < s) sv[tt * s + d] = __bfloat162float(vr[d]);
            }
            float qss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
            float kss = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qss += __shfl_xor_sync(0xffffffffu, qss, off);
                kss += __shfl_xor_sync(0xffffffffu, kss, off);
            }
            const float qinv = 1.0f / sqrtf(qss + 1e-6f);
            const float kinv = 1.0f / sqrtf(kss + 1e-6f);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                if (d < s) {
                    const int ll = d >> 4;
                    const int kk2 = d & 15;
                    sq[(tt * 8 + ll) * 20 + kk2] = (qv[kk] * qinv) * qscale;
                    sk[(tt * 8 + ll) * 20 + kk2] = kv[kk] * kinv;
                }
            }
        }
        if (threadIdx.x < c) {
            const int gtt = t0 + threadIdx.x;
            seg[threadIdx.x] = expf(g[(size_t)gtt * (size_t)hv + (size_t)h]);
            sbeta[threadIdx.x] = beta[(size_t)gtt * (size_t)hv + (size_t)h];
        }
        __syncthreads();
        for (int tt = 0; tt < c; ++tt) {
            const int gtt = t0 + tt;
            const __nv_bfloat16* row = qkv + (size_t)gtt * (size_t)in_stride;
            const float* qp = sq + (tt * 8 + l) * 20;
            const float* kp = sk + (tt * 8 + l) * 20;
            float kvv[16], qvv[16];
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 4) {
                const float4 q4 = *reinterpret_cast<const float4*>(qp + kk);
                const float4 k4 = *reinterpret_cast<const float4*>(kp + kk);
                qvv[kk + 0] = q4.x; qvv[kk + 1] = q4.y;
                qvv[kk + 2] = q4.z; qvv[kk + 3] = q4.w;
                kvv[kk + 0] = k4.x; kvv[kk + 1] = k4.y;
                kvv[kk + 2] = k4.z; kvv[kk + 3] = k4.w;
            }
            float dot = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) dot += st[kk] * kvv[kk];
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            const float eg = seg[tt];
            const float b = sbeta[tt];
            const float vv = (jbase < s) ? sv[tt * s + jbase] : 0.0f;
            const float delta = (vv - dot * eg) * b;
            float o = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                st[kk] = st[kk] * eg + delta * kvv[kk];
                o += st[kk] * qvv[kk];
            }
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            if (l == 0 && jbase < s) {
                out[((size_t)gtt * (size_t)hv + (size_t)h) * (size_t)s + (size_t)jbase] = __float2bfloat16_rn(o);
            }
        }
        __syncthreads();
    }
    if (jbase < s) {
        float* dst = out_state + ((size_t)h * (size_t)s + (size_t)jbase) * (size_t)s
                   + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) dst[kk] = st[kk];
    }
}

// Fused prefill GDN tail: conv1d+silu+l2norm(q/k) и delta-rule одним
// ядром без промежуточного y [t,conv_dim] (экономит 2×134 МБ на слой).
// Блок: одна value-голова (blockIdx.x) × 64 строк состояния (blockIdx.y),
// 16 варпов = 512 потоков: в загрузке чанка 16 токенов каждый варп считает
// conv+silu+l2norm своего токена из общего тайла proj в shared, затем все
// варпы ведут свои строки состояния. Мат. порядок операций совпадает с
// (conv-ядро + tile-delta), включая silu = a/(1+__expf(-a)) и l2-норму.
extern "C" __global__ void gdn_qwen4_conv_delta_fused_f32(
    const float* __restrict__ x,          // proj [t, conv_dim] f32
    const float* __restrict__ cw,         // conv_w [conv_dim, conv_k] f32
    const float* __restrict__ conv_state, // [conv_dim, conv_k-1] f32
    const float* __restrict__ state,      // [hv, s, s] f32
    float* __restrict__ out_state,        // [hv, s, s] f32
    const float* __restrict__ g,          // [t, hv] f32
    const float* __restrict__ beta,       // [t, hv] f32
    float* __restrict__ ns,               // новый conv_state [conv_dim, conv_k-1]
    float* __restrict__ out,              // [t, hv, s] f32
    int t, int hk, int hv, int s, int nk, int conv_dim, int conv_k)
{
    const int CH = 16;
    const int head = blockIdx.x;
    if (head >= hv) return;
    const int yblock = blockIdx.y;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int nwarps = (int)(blockDim.x >> 5);
    const int grp = lane >> 3;
    const int l = lane & 7;
    const int jbase = yblock * (nwarps * 4) + warp * 4 + grp;
    const int rep = hv / hk;
    const int hq = head / rep;
    const int k_last = conv_k - 1;
    const int nrows_max = CH + k_last;
    const int ch_per_head = 3 * s;
    const int s4 = s >> 2;
    const float qscale = rsqrtf((float)s);
    extern __shared__ __align__(16) unsigned char gdn_fused_smem[];
    float* sq = reinterpret_cast<float*>(gdn_fused_smem);
    float* sk = sq + CH * 8 * 20;
    float* sv = sk + CH * 8 * 20;
    float* seg = sv + CH * s;
    float* sbeta = seg + CH;
    float* sx = sbeta + CH;
    float* scw = sx + nrows_max * 3 * s;
    // Маска сегментов каналов головы в proj/conv_w.
    const int seg_off[3] = { hq * s, nk + hq * s, 2 * nk + head * s };
    // Веса свёртки головы → shared (3*s*conv_k floats).
    for (int i = threadIdx.x; i < 3 * s * conv_k; i += (int)blockDim.x) {
        const int seg_i = i / (s * conv_k);
        const int rem = i - seg_i * s * conv_k;
        const int d = rem / conv_k;
        const int j = rem - d * conv_k;
        scw[(size_t)(seg_i * conv_k + j) * (size_t)s + d] =
            cw[(size_t)(seg_off[seg_i] + d) * (size_t)conv_k + j];
    }
    // Состояние строки delta-rule.
    float st[16];
    if (jbase < s) {
        const float* src = state + ((size_t)head * (size_t)s + (size_t)jbase) * (size_t)s
                         + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = src[kk];
    } else {
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) st[kk] = 0.0f;
    }
    for (int t0 = 0; t0 < t; t0 += CH) {
        const int c = (t - t0 < CH) ? (t - t0) : CH;
        const int nr = c + k_last;
        // Тайл входов свёртки: позиции t0-k_last .. t0+c-1 (3 сегмента
        // головы), f32 в shared, float4-загрузками.
        const int chunks = nr * 3 * s4;
        for (int i = threadIdx.x; i < chunks; i += (int)blockDim.x) {
            const int row = i / (3 * s4);
            const int rem = i - row * (3 * s4);
            const int seg_i = rem / s4;
            const int c4 = (rem - seg_i * s4) * 4;
            const int pos = t0 - k_last + row;
            float4 v;
            if (pos >= 0) {
                const float* src = x + (size_t)pos * (size_t)conv_dim
                    + (size_t)(seg_off[seg_i] + c4);
                v = *reinterpret_cast<const float4*>(src);
            } else {
                const int si = pos + k_last;
                const int ch0 = seg_off[seg_i] + c4;
                v.x = conv_state[(size_t)(ch0 + 0) * k_last + si];
                v.y = conv_state[(size_t)(ch0 + 1) * k_last + si];
                v.z = conv_state[(size_t)(ch0 + 2) * k_last + si];
                v.w = conv_state[(size_t)(ch0 + 3) * k_last + si];
            }
            float* dst = sx + (size_t)row * (size_t)(3 * s) + (size_t)(seg_i * s + c4);
            *reinterpret_cast<float4*>(dst) = v;
        }
        if (threadIdx.x < c) {
            const int gtt = t0 + threadIdx.x;
            seg[threadIdx.x] = expf(g[(size_t)gtt * (size_t)hv + (size_t)head]);
            sbeta[threadIdx.x] = beta[(size_t)gtt * (size_t)hv + (size_t)head];
        }
        __syncthreads();
        // conv+silu+l2norm(q/k) по варпу на токен.
        for (int tt = warp; tt < c; tt += nwarps) {
            float qv[4], kv[4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                float aq = 0.0f, ak = 0.0f, av = 0.0f;
                for (int j = 0; j < conv_k; ++j) {
                    const float* rj = sx + (size_t)(tt + j) * (size_t)(3 * s);
                    aq += scw[(size_t)j * (size_t)s + d] * rj[d];
                    ak += scw[(size_t)(conv_k + j) * (size_t)s + d] * rj[s + d];
                    av += scw[(size_t)(2 * conv_k + j) * (size_t)s + d] * rj[2 * s + d];
                }
                qv[kk] = aq / (1.0f + __expf(-aq));
                kv[kk] = ak / (1.0f + __expf(-ak));
                const float yv = av / (1.0f + __expf(-av));
                sv[tt * s + d] = yv;
            }
            float qss = qv[0] * qv[0] + qv[1] * qv[1] + qv[2] * qv[2] + qv[3] * qv[3];
            float kss = kv[0] * kv[0] + kv[1] * kv[1] + kv[2] * kv[2] + kv[3] * kv[3];
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qss += __shfl_xor_sync(0xffffffffu, qss, off);
                kss += __shfl_xor_sync(0xffffffffu, kss, off);
            }
            const float qinv = 1.0f / sqrtf(qss + 1e-6f);
            const float kinv = 1.0f / sqrtf(kss + 1e-6f);
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int d = lane + 32 * kk;
                const int ll = d >> 4;
                const int kk2 = d & 15;
                sq[(tt * 8 + ll) * 20 + kk2] = (qv[kk] * qinv) * qscale;
                sk[(tt * 8 + ll) * 20 + kk2] = kv[kk] * kinv;
            }
        }
        __syncthreads();
        for (int tt = 0; tt < c; ++tt) {
            const int gtt = t0 + tt;
            const float* qp = sq + (tt * 8 + l) * 20;
            const float* kp = sk + (tt * 8 + l) * 20;
            float kvv[16], qvv[16];
            #pragma unroll
            for (int kk = 0; kk < 16; kk += 4) {
                const float4 q4 = *reinterpret_cast<const float4*>(qp + kk);
                const float4 k4 = *reinterpret_cast<const float4*>(kp + kk);
                qvv[kk + 0] = q4.x; qvv[kk + 1] = q4.y;
                qvv[kk + 2] = q4.z; qvv[kk + 3] = q4.w;
                kvv[kk + 0] = k4.x; kvv[kk + 1] = k4.y;
                kvv[kk + 2] = k4.z; kvv[kk + 3] = k4.w;
            }
            float dot = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) dot += st[kk] * kvv[kk];
            dot += __shfl_xor_sync(0xffffffffu, dot, 1);
            dot += __shfl_xor_sync(0xffffffffu, dot, 2);
            dot += __shfl_xor_sync(0xffffffffu, dot, 4);
            const float eg = seg[tt];
            const float b = sbeta[tt];
            const float vv = (jbase < s) ? sv[tt * s + jbase] : 0.0f;
            const float delta = (vv - dot * eg) * b;
            float o = 0.0f;
            #pragma unroll
            for (int kk = 0; kk < 16; ++kk) {
                st[kk] = st[kk] * eg + delta * kvv[kk];
                o += st[kk] * qvv[kk];
            }
            o += __shfl_xor_sync(0xffffffffu, o, 1);
            o += __shfl_xor_sync(0xffffffffu, o, 2);
            o += __shfl_xor_sync(0xffffffffu, o, 4);
            if (l == 0 && jbase < s) {
                out[((size_t)gtt * (size_t)hv + (size_t)head) * (size_t)s + (size_t)jbase] = o;
            }
        }
        __syncthreads();
    }
    if (jbase < s) {
        float* dst = out_state + ((size_t)head * (size_t)s + (size_t)jbase) * (size_t)s
                   + (size_t)l * 16;
        #pragma unroll
        for (int kk = 0; kk < 16; ++kk) dst[kk] = st[kk];
    }
    // Новый conv_state (только один блок на голову и один на пару q/k).
    if (yblock == 0) {
        const bool write_qk = (head % rep) == 0;
        const int nseg = write_qk ? 3 : 1;
        for (int i = threadIdx.x; i < nseg * s * k_last; i += (int)blockDim.x) {
            const int seg_i = (write_qk ? (i / (s * k_last)) : 2);
            const int rem = write_qk ? (i - seg_i * s * k_last) : i;
            const int d = rem / k_last;
            const int si = rem - d * k_last;
            const int ch = seg_off[seg_i] + d;
            const int p = t + si;
            float v;
            if (p < k_last) {
                v = conv_state[(size_t)ch * k_last + p];
            } else {
                v = x[(size_t)(p - k_last) * (size_t)conv_dim + (size_t)ch];
            }
            ns[(size_t)ch * k_last + si] = v;
        }
    }
}

// Гейты GDN по построчной раскладке [t, 2·Hv] ([a | b] в строке).
extern "C" __global__ void gdn_gates_row_f32(
    const float* __restrict__ ba,
    const float* __restrict__ dt_bias,
    const float* __restrict__ a,
    float* __restrict__ g,
    float* __restrict__ b,
    int n, int h)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const int tok = i / h;
    const int hh = i - tok * h;
    const float* row = ba + (size_t)tok * 2 * (size_t)h;
    const float x = row[hh] + dt_bias[hh];
    const float sp = x > 20.0f ? x : log1pf(expf(x));
    g[i] = sp * a[hh];
    b[i] = 1.0f / (1.0f + expf(-row[h + hh]));
}

// RMSNormGated (hd=128) по одному варпу на строку (8 строк/блок, без
// shared/барьеров). Порядок сложения squares бит-в-бит как в
// gdn_norm_sigmoid_bf16_f32: (x_l+x_{l+64}) + (x_{l+32}+x_{l+96}), затем
// shfl_down 16..1 = та же пара дерева.
extern "C" __global__ void gdn_norm_sigmoid_bf16_multirow_f32(
    const float* __restrict__ x,
    const float* __restrict__ z,
    const float* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int rows, float eps, int z_is_bf16)
{
    const int warp = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + warp;
    if (row >= rows) return;
    const size_t base = (size_t)row * 128;
    const float x0 = x[base + lane];
    const float x1 = x[base + lane + 32];
    const float x2 = x[base + lane + 64];
    const float x3 = x[base + lane + 96];
    float b = (x0 * x0 + x2 * x2) + (x1 * x1 + x3 * x3);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        b += __shfl_down_sync(0xffffffffu, b, off);
    const float inv = rsqrtf(__shfl_sync(0xffffffffu, b, 0) / 128.0f + eps);
    const int xs[4] = {lane, lane + 32, lane + 64, lane + 96};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const int i = xs[q];
        const float xv = (q == 0) ? x0 : (q == 1 ? x1 : (q == 2 ? x2 : x3));
        const float zz = (z_is_bf16 == 1)
            ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(z)[base + i])
            : ((z_is_bf16 == 2)
                ? __half2float(reinterpret_cast<const __half*>(z)[base + i])
                : z[base + i]);
        const float v = xv * inv * w[i] * (1.0f / (1.0f + __expf(-zz)));
        y[base + i] = __float2bfloat16_rn(v);
    }
}
