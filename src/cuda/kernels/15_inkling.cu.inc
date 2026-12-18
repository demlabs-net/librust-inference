// ── 15_inkling ──
// ─────────────────────────────────────────────────────────────────────────────
// Inkling-2 (циклический MoE; ADR-ИНК-1). Семантика — CPU-дефолты суиты
// `inkling_*` в src/backend.rs; тесты паритета — tests/cuda_smoke.rs.
// Раскладки: активации time-major [T, C]; table — [x_ext+1, h, T].
// ─────────────────────────────────────────────────────────────────────────────

// Таблица относительных позиций: table[(x·h+hh)·t + j] =
//   Σ_r bias[x·nr+r]·r[j·h·nr + hh·nr+r] (− sink[j·h+hh] для последнего бина).
// Один поток на элемент.
extern "C" __global__ void inkling_rel_table_f32(
    const float* __restrict__ r,
    const float* __restrict__ bias,
    const float* __restrict__ sink,
    float* __restrict__ table,
    int h, int nr, int t, int x_ext)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = (x_ext + 1) * h * t;
    if (idx >= total) return;
    int xrow = idx / (h * t);
    int rem = idx % (h * t);
    int hh = rem / t;
    int j = rem % t;
    float acc = 0.0f;
    if (xrow < x_ext) {
        for (int rr = 0; rr < nr; ++rr) {
            acc += bias[xrow * nr + rr] * r[(size_t)j * h * nr + hh * nr + rr];
        }
    }
    acc -= sink[j * h + hh];
    table[idx] = acc;
}

// Depthwise причинная свёртка: y[tt·c+ch] = (x + Σ_k w[ch·k+kk]·at(ch,tt+kk)
//   (+ Σ_lag dyn[tt·k·hkv + lag·hkv + head]·at(ch,tt+k−1−lag))) / √(k+k_dyn+1),
// at(ch,p) = p < k−1 ? state[ch·(k−1)+p] : x[(p−k+1)·c+ch].
// has_dyn = 0 — динамических кранов нет (SWA-слои, post-conv).
extern "C" __global__ void inkling_conv_f32(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ dyn,
    const float* __restrict__ state,
    float* __restrict__ y,
    int c, int k, int t, int hkv, int has_dyn)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = t * c;
    if (idx >= total) return;
    int tt = idx / c;
    int ch = idx % c;
    int k1 = k - 1;
    float acc = 0.0f;
    for (int kk = 0; kk < k; ++kk) {
        int p = tt + kk;
        float v = (p < k1) ? state[ch * k1 + p] : x[(size_t)(p - k1) * c + ch];
        acc += w[ch * k + kk] * v;
    }
    if (has_dyn) {
        int head = ch / (c / hkv);
        for (int lag = 0; lag < k; ++lag) {
            int p = tt + k - 1 - lag;
            float v = (p < k1) ? state[ch * k1 + p] : x[(size_t)(p - k1) * c + ch];
            // строка крана = lag + k*head (llama.cpp reshape_3d(dynamic, k, hkv))
            acc += dyn[(size_t)tt * k * hkv + head * k + lag] * v;
        }
    }
    float denom = (float)(k + (has_dyn ? k : 0) + 1);
    y[idx] = (x[idx] + acc) / sqrtf(denom);
}

// Новое состояние свёртки: последние k−1 столбцов xp = [old_state | x].
// Один поток на (ch, p). ВАЖНО: при t < k−1 (декод, t=1) хвост истории
// берётся из СТАРОГО состояния — запись нулей ломала следующий чанк.
extern "C" __global__ void inkling_conv_state_f32(
    const float* __restrict__ x,
    const float* __restrict__ state_old,
    float* __restrict__ state_out,
    int c, int k, int t)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int k1 = k - 1;
    int total = c * k1;
    if (idx >= total) return;
    int ch = idx / k1;
    int j = idx % k1;
    int p = t + j; // позиция в xp
    state_out[idx] = (p < k1) ? state_old[ch * k1 + p]
                              : x[(size_t)(p - k1) * c + ch];
}

// Cross-pass control: z = down·[rms(cur); rms(msg)] (eps 1e-6),
// out = cur − tanh(forget·z)·cur + tanh(gain·z)·msg.
// Один блок на токен: block-reduce сумм, z в разделяемой памяти, каналы
// распределены по потокам. shrank — длина z в разделяемой памяти.
extern "C" __global__ void inkling_control_f32(
    const float* __restrict__ cur,
    const float* __restrict__ msg,
    const float* __restrict__ down,
    const float* __restrict__ gain,
    const float* __restrict__ forget,
    float* __restrict__ y,
    int e, int rank)
{
    extern __shared__ float sh[];
    float* shz = sh;              // [rank]
    float* shsum = sh + rank;     // [blockDim.x]
    const int j = blockIdx.x;
    const size_t base = (size_t)j * e;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        acc += cur[base + i] * cur[base + i];
    }
    shsum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) shsum[threadIdx.x] += shsum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv_c = 1.0f / sqrtf(shsum[0] / (float)e + 1e-6f);
    __syncthreads();
    acc = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        acc += msg[base + i] * msg[base + i];
    }
    shsum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) shsum[threadIdx.x] += shsum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv_m = 1.0f / sqrtf(shsum[0] / (float)e + 1e-6f);
    __syncthreads();
    for (int r = threadIdx.x; r < rank; r += blockDim.x) {
        const float* wr = down + (size_t)r * 2 * e;
        float z = 0.0f;
        for (int i = 0; i < e; ++i) z += wr[i] * (cur[base + i] * inv_c);
        for (int i = 0; i < e; ++i) z += wr[e + i] * (msg[base + i] * inv_m);
        shz[r] = z;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        float gz = 0.0f, fz = 0.0f;
        for (int r = 0; r < rank; ++r) {
            gz += gain[(size_t)i * rank + r] * shz[r];
            fz += forget[(size_t)i * rank + r] * shz[r];
        }
        const float gv = tanhf(gz), fv = tanhf(fz);
        const float c0 = cur[base + i];
        y[base + i] = c0 - fv * c0 + gv * msg[base + i];
    }
}

// Нормировка состояний depth-mix: u[si][j][i] = s·inv, inv = 1/√(mean_e(s²)+eps).
// Один блок на (si, j).
extern "C" __global__ void inkling_mix_norm_f32(
    const float* __restrict__ states,
    float* __restrict__ u,
    int ns, int t, int e)
{
    extern __shared__ float ssum[];
    int row = blockIdx.x; // si*t + j
    if (row >= ns * t) return;
    const size_t base = (size_t)row * e;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        acc += states[base + i] * states[base + i];
    }
    ssum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) ssum[threadIdx.x] += ssum[threadIdx.x + off];
        __syncthreads();
    }
    const float inv = 1.0f / sqrtf(ssum[0] / (float)e + 1e-6f);
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        u[base + i] = states[base + i] * inv;
    }
}

// Depth-mix: для каждого (q, j) веса = softmax_s(<u_s[j], q_q>/√E),
// выход = Σ_s w_s·u_s[j]. Один блок на (q, j); ns ≤ 64.
// q0 — первый индекс запроса (pick), nq_out — сколько запросов писать
// (1 при pick; иначе nq).
extern "C" __global__ void inkling_mix_apply_f32(
    const float* __restrict__ u,
    const float* __restrict__ query,
    float* __restrict__ out,
    int ns, int t, int e, int q0, int nq_out)
{
    extern __shared__ float shmix[]; // [blockDim.x]
    __shared__ float shw[64];
    int idx = blockIdx.x; // локальный (ql, j): ql — слот ВЫХОДА
    if (idx >= nq_out * t) return;
    int ql = idx / t;
    int qq = q0 + ql; // индекс ЗАПРОСА (pick сдвигает его, выход — нет)
    int j = idx % t;
    const float scale = 1.0f / sqrtf((float)e);
    const float* qrow = query + (size_t)qq * e;
    for (int si = 0; si < ns; ++si) {
        const float* row = u + ((size_t)si * t + j) * e;
        float acc = 0.0f;
        for (int i = threadIdx.x; i < e; i += blockDim.x) acc += row[i] * qrow[i];
        shmix[threadIdx.x] = acc;
        __syncthreads();
        for (int off = blockDim.x / 2; off > 0; off >>= 1) {
            if (threadIdx.x < off) shmix[threadIdx.x] += shmix[threadIdx.x + off];
            __syncthreads();
        }
        if (threadIdx.x == 0) shw[si] = shmix[0] * scale;
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        float m = shw[0];
        for (int si = 1; si < ns; ++si) m = fmaxf(m, shw[si]);
        float z = 0.0f;
        for (int si = 0; si < ns; ++si) { shw[si] = expf(shw[si] - m); z += shw[si]; }
        const float zinv = 1.0f / z;
        for (int si = 0; si < ns; ++si) shw[si] *= zinv;
    }
    __syncthreads();
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        float acc = 0.0f;
        for (int si = 0; si < ns; ++si) acc += shw[si] * u[((size_t)si * t + j) * e + i];
        out[((size_t)ql * t + j) * e + i] = acc;
    }
}

// Внимание Inkling: GQA (kvh = hh·hkv/h), бины rel-таблицы (dist, зажим на
// x_ext), sink-логит 0, окно SWA. Один блок на (j, hh); потоки — по ключам
// (шаг blockDim). window = 0 — полный охват. Логиты — в разделяемой памяти
// [s_keys], затем нормируются на месте (сумма + exp(−m) от sink).
extern "C" __global__ void inkling_attn_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    const float* __restrict__ table,
    float* __restrict__ o,
    int h, int hkv, int d, int x_ext, int pos0, int t, int s_keys, int window)
{
    extern __shared__ float shatt[]; // [s_keys] логиты + [blockDim.x] суммы
    float* shl = shatt;
    float* shsum = shatt + s_keys;
    int idx = blockIdx.x; // j*h + hh
    int j = idx / h;
    int hh = idx % h;
    int kvh = hh * hkv / h;
    int g = hkv * d;
    // логиты (поток на ключ со шагом)
    for (int kv_pos = threadIdx.x; kv_pos < s_keys; kv_pos += blockDim.x) {
        int dist = pos0 + j - kv_pos;
        float sc = -INFINITY;
        if (dist >= 0 && (window == 0 || dist < window)) {
            const float* kp = k + (size_t)kv_pos * g + kvh * d;
            const float* qp = q + (size_t)j * h * d + hh * d;
            float acc = 0.0f;
            for (int i = 0; i < d; ++i) acc += qp[i] * kp[i];
            int bin = dist < x_ext ? dist : x_ext;
            // llama.cpp: таблица идёт в kq_mask, а soft_max масштабирует
            // только q·k — bias и sink НЕ масштабируются на 1/sqrt(d)
            sc = acc * rsqrtf((float)d) + table[((size_t)bin * h + hh) * t + j];
        }
        shl[kv_pos] = sc;
    }
    __syncthreads();
    // максимум (поток 0: s_keys log-ов; на декоде s_keys мал, на префилле
    // T-потоков параллелят по головам — этого достаточно для 1.3)
    __shared__ float shm[1];
    if (threadIdx.x == 0) {
        float m = 0.0f; // sink-логит 0 участвует в максимуме
        for (int kv_pos = 0; kv_pos < s_keys; ++kv_pos) m = fmaxf(m, shl[kv_pos]);
        shm[0] = m;
    }
    __syncthreads();
    const float m_logit = shm[0];
    float acc = 0.0f;
    for (int kv_pos = threadIdx.x; kv_pos < s_keys; kv_pos += blockDim.x) {
        float p = (shl[kv_pos] == -INFINITY) ? 0.0f : expf(shl[kv_pos] - m_logit);
        shl[kv_pos] = p;
        acc += p;
    }
    shsum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) shsum[threadIdx.x] += shsum[threadIdx.x + off];
        __syncthreads();
    }
    const float z_inv = 1.0f / (shsum[0] + expf(-m_logit));
    __syncthreads();
    for (int i = threadIdx.x; i < d; i += blockDim.x) {
        float sum = 0.0f;
        for (int kv_pos = 0; kv_pos < s_keys; ++kv_pos) {
            sum += shl[kv_pos] * v[(size_t)kv_pos * g + kvh * d + i];
        }
        o[(size_t)j * h * d + hh * d + i] = sum * z_inv;
    }
}

// Роутер MoE на устройстве (moe_route): softmax по всем E, top-k по
// убыванию (ничьи — меньший индекс), нормировка top-k (clamp 6.1035156e-5)
// и масштаб. Один блок на токен; E ≤ 4096. ids — u32 [T,k], weights — f32.
extern "C" __global__ void moe_route_f32(
    const float* __restrict__ logits,
    float* __restrict__ ids,
    float* __restrict__ weights,
    int e, int k, int norm, float scale)
{
    extern __shared__ float sh[];
    float* shp = sh;              // [e] вероятности
    float* shsum = sh + e;        // [blockDim.x]
    const int j = blockIdx.x;
    const float* row = logits + (size_t)j * e;
    // максимум для устойчивого softmax
    float mx = -INFINITY;
    for (int i = threadIdx.x; i < e; i += blockDim.x) mx = fmaxf(mx, row[i]);
    shsum[threadIdx.x] = mx;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) shsum[threadIdx.x] = fmaxf(shsum[threadIdx.x], shsum[threadIdx.x + off]);
        __syncthreads();
    }
    const float m = shsum[0];
    __syncthreads();
    float acc = 0.0f;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        float p = expf(row[i] - m);
        shp[i] = p;
        acc += p;
    }
    shsum[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) shsum[threadIdx.x] += shsum[threadIdx.x + off];
        __syncthreads();
    }
    const float zinv = 1.0f / shsum[0];
    for (int i = threadIdx.x; i < e; i += blockDim.x) shp[i] *= zinv;
    __syncthreads();
    // Быстрый параллельный top-k при e <= blockDim.x (Qwen4 E=256):
    // значения уже в регистрах, детерминированные ничьи — меньший индекс.
    if (e <= (int)blockDim.x) {
        __shared__ float swv[32];
        __shared__ int swi[32];
        float val = (threadIdx.x < e) ? shp[threadIdx.x] : -INFINITY;
        const int idx = (int)threadIdx.x;
        const int warp = idx >> 5;
        const int lane = idx & 31;
        const int nw = (int)blockDim.x >> 5;
        for (int s = 0; s < k; ++s) {
            float bv = val;
            int bi = idx;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(0xffffffffu, bv, off);
                const int oi = __shfl_down_sync(0xffffffffu, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (lane == 0) {
                swv[warp] = bv;
                swi[warp] = bi;
            }
            __syncthreads();
            float gv = swv[0];
            int gi = swi[0];
            for (int w = 1; w < nw; ++w) {
                const float v = swv[w];
                const int i = swi[w];
                if (v > gv || (v == gv && i < gi)) {
                    gv = v;
                    gi = i;
                }
            }
            if (idx == 0) {
                ids[(size_t)j * k + s] = (float)gi;
                weights[(size_t)j * k + s] = gv;
            }
            if (idx == gi) val = -INFINITY;
            __syncthreads();
        }
        if (idx == 0) {
            float sum = 0.0f;
            if (norm) {
                for (int s = 0; s < k; ++s) sum += weights[(size_t)j * k + s];
                sum = fmaxf(sum, 6.1035156e-5f);
            }
            for (int s = 0; s < k; ++s) {
                float w = weights[(size_t)j * k + s];
                if (norm) w /= sum;
                if (scale != 0.0f && scale != 1.0f) w *= scale;
                weights[(size_t)j * k + s] = w;
            }
        }
        return;
    }
    // top-k: поток 0 ведёт выбор по вероятностям (ничьи — меньший индекс)
    if (threadIdx.x == 0) {
        for (int s = 0; s < k; ++s) {
            int best = -1;
            float bv = -INFINITY;
            for (int i = 0; i < e; ++i) {
                if (shp[i] > bv) { bv = shp[i]; best = i; }
            }
            if (best < 0) best = 0;
            ids[(size_t)j * k + s] = (float)best;
            weights[(size_t)j * k + s] = bv;
            shp[best] = -INFINITY;
        }
        float sum = 0.0f;
        if (norm) {
            for (int s = 0; s < k; ++s) sum += weights[(size_t)j * k + s];
            sum = fmaxf(sum, 6.1035156e-5f);
        }
        for (int s = 0; s < k; ++s) {
            float w = weights[(size_t)j * k + s];
            if (norm) w /= sum;
            if (scale != 0.0f && scale != 1.0f) w *= scale;
            weights[(size_t)j * k + s] = w;
        }
    }
}

// Роутер Inkling-2: sigmoid-вероятности; bias (exp_probs_b) участвует ТОЛЬКО
// в выборе top-k; веса — из НЕсмещённых вероятностей, нормировка суммой
// (+1e-20), затем route_scale. Один блок на токен; E ≤ 4096.
extern "C" __global__ void inkling_route_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    float* __restrict__ ids,
    float* __restrict__ weights,
    int e, int k, float scale)
{
    extern __shared__ float sh[];
    float* shp = sh;         // [e] sigmoid-вероятности
    float* shsel = sh + e;   // [e] вероятности + bias (для выбора)
    const int j = blockIdx.x;
    const float* row = logits + (size_t)j * e;
    for (int i = threadIdx.x; i < e; i += blockDim.x) {
        const float p = 1.0f / (1.0f + expf(-row[i]));
        shp[i] = p;
        shsel[i] = bias ? p + bias[i] : p;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float wsum = 0.0f;
        for (int s = 0; s < k; ++s) {
            int best = -1;
            float bv = -INFINITY;
            for (int i = 0; i < e; ++i) {
                if (shsel[i] > bv) { bv = shsel[i]; best = i; }
            }
            if (best < 0) best = 0;
            ids[(size_t)j * k + s] = (float)best;
            weights[(size_t)j * k + s] = shp[best];
            wsum += shp[best];
            shsel[best] = -INFINITY;
        }
        const float inv = 1.0f / (wsum + 1e-20f);
        for (int s = 0; s < k; ++s) {
            weights[(size_t)j * k + s] = weights[(size_t)j * k + s] * inv * scale;
        }
    }
}

// L2-клип по головам (QK-клип Inkling): v = x·scale (None — без множителя),
// затем v·t/max(‖v‖,t) внутри головы длины dim. Один блок на голову строки.
// Вход может быть ШИРЕ выхода: окно головы начинается со `xoff` в строке
// длиной `xstride` (слитная проекция q‖rel — без вид-тензоров со смещением).
// Выход всегда [rows, heads·dim].
extern "C" __global__ void inkling_clip_heads_f32(
    const float* __restrict__ x,
    const float* __restrict__ scale,
    float* __restrict__ y,
    int heads, int dim, float t, int xstride, int xoff)
{
    extern __shared__ float shclip[];
    int row = blockIdx.x / heads;
    int hh = blockIdx.x % heads;
    const size_t ibase = (size_t)row * xstride + (size_t)hh * dim + (size_t)xoff;
    const size_t obase = (size_t)row * heads * dim + (size_t)hh * dim;
    const int off = hh * dim;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        float v = x[ibase + i] * (scale ? scale[off + i] : 1.0f);
        acc += v * v;
    }
    shclip[threadIdx.x] = acc;
    __syncthreads();
    for (int o = blockDim.x / 2; o > 0; o >>= 1) {
        if (threadIdx.x < o) shclip[threadIdx.x] += shclip[threadIdx.x + o];
        __syncthreads();
    }
    const float f = t / fmaxf(sqrtf(shclip[0]), t);
    for (int i = threadIdx.x; i < dim; i += blockDim.x) {
        y[obase + i] = x[ibase + i] * (scale ? scale[off + i] : 1.0f) * f;
    }
}

// situ-активация: act = β·tanh(g/β)·sigmoid(g) · λ·tanh(u/λ); вход [T,2F].
extern "C" __global__ void inkling_situ_f32(
    const float* __restrict__ gu,
    float* __restrict__ y,
    int rows, int f, float beta, float linear_beta)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * f;
    if (idx >= total) return;
    int r = idx / f;
    int i = idx % f;
    const float g = gu[(size_t)r * 2 * f + i];
    const float u = gu[(size_t)r * 2 * f + f + i];
    y[(size_t)r * f + i] = (beta * tanhf(g / beta) * (1.0f / (1.0f + expf(-g))))
                         * (linear_beta * tanhf(u / linear_beta));
}

// Проекция на одного эксперта: y[t, r] = Σ_i a[t, i]·w[id·N + r, i].
// Блок на строку токена, потоки по выходным строкам r (K-loop внутри).
extern "C" __global__ void inkling_expert_gemm_f32(
    const float* __restrict__ a,
    const float* __restrict__ w,
    float* __restrict__ y,
    int t, int row0, int k, int n, int id)
{
    int row = blockIdx.x; // строка токена (абсолютная)
    if (row >= t) return;
    const float* ar = a + (size_t)(row0 + row) * k;
    const float* wr = w + (size_t)id * n * k;
    for (int r = threadIdx.x; r < n; r += blockDim.x) {
        const float* wrow = wr + (size_t)r * k;
        float acc = 0.0f;
        for (int i = 0; i < k; ++i) acc += ar[i] * wrow[i];
        y[(size_t)row * n + r] = acc;
    }
}

