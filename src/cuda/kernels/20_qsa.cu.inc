// QSA (Qwen4 sparse attention): отбор блоков top-k и разреженное внимание
// по выбранным блокам KV-кэша (по 4 ключа) + хвостовой неполный блок.

// Детерминированный top-k блоков на строку (запрос): scores [rows, nb] f32,
// sel [rows, topk] f32 (индексы блоков). Для строки r видимы блоки
// [0, nvis), nvis = (pos0_abs + r + 1) / ratio. Если nvis <= topk — все блоки
// подряд (это каузальный случай); иначе radix-select порога kk-го по величине
// (неотрицательные f32 монотонны по битам) и запись: сначала все > порога,
// затем первые по индексу равные порогу — детерминированно, как сортировка
// «по убыванию, ничьи — меньший индекс» в host-эталоне.
extern "C" __global__ void qsa_select_f32(
    const float* __restrict__ scores,
    float* __restrict__ sel,
    int nb,
    int sb,
    int pos0_abs,
    int ratio,
    int topk)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const float* s = scores + (size_t)row * sb;
    float* out = sel + (size_t)row * topk;
    int vis = (pos0_abs + row + 1) / ratio;
    if (vis > nb) vis = nb;
    if (vis <= 0) return;
    if (vis <= topk) {
        for (int j = tid; j < vis; j += blockDim.x) out[j] = (float)j;
        return;
    }
    __shared__ unsigned hist[256];
    __shared__ int sh_gt[256];
    __shared__ int sh_eq[256];
    __shared__ unsigned sh_pref;
    __shared__ int sh_tot_gt;
    // Порог: kk-й по величине (kk=topk).
    int rem = topk;
    unsigned prefix = 0;
    for (int shift = 24; shift >= 0; shift -= 8) {
        hist[tid] = 0;
        __syncthreads();
        const unsigned hi_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const unsigned want = (shift == 24) ? 0u : (prefix & hi_mask);
        for (int b = tid; b < vis; b += blockDim.x) {
            unsigned bits = __float_as_uint(s[b]);
            if ((bits & hi_mask) == want) {
                atomicAdd(&hist[(bits >> shift) & 0xFFu], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            int chosen = 0;
            int above = 0;
            for (int v = 255; v >= 0; --v) {
                int c = (int)hist[v];
                if (acc + c >= rem) {
                    chosen = v;
                    above = acc;
                    break;
                }
                acc += c;
            }
            prefix |= ((unsigned)chosen) << shift;
            rem -= above;
            sh_pref = prefix;
        }
        __syncthreads();
        prefix = sh_pref;
    }
    const unsigned thr = prefix;
    // Детерминированная запись: потоки делят [0,vis) на непрерывные куски.
    const int chunk = (vis + blockDim.x - 1) / blockDim.x;
    const int lo = tid * chunk;
    const int hi = (lo + chunk < vis) ? (lo + chunk) : vis;
    int cg = 0, ce = 0;
    for (int b = lo; b < hi; ++b) {
        unsigned bits = __float_as_uint(s[b]);
        if (bits > thr) ++cg;
        else if (bits == thr) ++ce;
    }
    sh_gt[tid] = cg;
    sh_eq[tid] = ce;
    __syncthreads();
    if (tid == 0) {
        int a = 0, e = 0;
        for (int i = 0; i < 256; ++i) {
            int g = sh_gt[i];
            int q = sh_eq[i];
            sh_gt[i] = a;
            sh_eq[i] = e;
            a += g;
            e += q;
        }
        sh_tot_gt = a;
    }
    __syncthreads();
    const int base_gt = sh_gt[tid];
    const int base_eq = sh_eq[tid];
    const int tot_gt = sh_tot_gt;
    int wg = 0, we = 0;
    for (int b = lo; b < hi; ++b) {
        unsigned bits = __float_as_uint(s[b]);
        if (bits > thr) {
            out[base_gt + wg] = (float)b;
            ++wg;
        } else if (bits == thr) {
            int p = tot_gt + base_eq + we;
            if (p < topk) out[p] = (float)b;
            ++we;
        }
    }
}

template <typename KT>
__device__ __forceinline__ float qsa_kv_load(KT v);
template <>
__device__ __forceinline__ float qsa_kv_load<float>(float v) { return v; }
template <>
__device__ __forceinline__ float qsa_kv_load<__half>(__half v) { return __half2float(v); }

// Одна голова одного запроса: локальный онлайн-softmax по своей доле
// выбранных блоков (s = s0, s0+sstep, ...) и (для warp 0) по хвосту.
template <typename KT>
__device__ __forceinline__ void qsa_attend_head_part(
    const float* __restrict__ qrow,
    const KT* __restrict__ kc,
    const KT* __restrict__ vc,
    const float* __restrict__ selrow,
    int h, int kvh, int hd, int nkv,
    int ratio, int nsel, int tail_start, int visible,
    int s0, int sstep, int do_tail,
    float qv[8], float acc[8], float* mout, float* lout)
{
    const int lane = threadIdx.x & 31;
    _Pragma("unroll")
    for (int j = 0; j < 8; ++j) {
        const int d = lane + (j << 5);
        qv[j] = (d < hd) ? qrow[h * hd + d] : 0.0f;
        acc[j] = 0.0f;
    }
    const float inv_sqrt_hd = rsqrtf((float)hd);
    const int rowdim = nkv * hd;
    float m = -INFINITY;
    float l = 0.0f;
    const int nkeys_sel = nsel * ratio;
    // Свои блоки (по шагу sstep) + хвост у warp 0.
    for (int s = s0; s < nsel; s += sstep) {
        const int b = (int)selrow[s];
        for (int r = 0; r < ratio; ++r) {
            const int kp = b * ratio + r;
            const KT* krow = kc + (size_t)kp * (size_t)rowdim + (size_t)kvh * hd;
            float dot = 0.0f;
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) {
                const int d = lane + (j << 5);
                if (d < hd) dot += qv[j] * qsa_kv_load<KT>(krow[d]);
            }
            _Pragma("unroll")
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float sc = dot * inv_sqrt_hd;
            const float mn = fmaxf(m, sc);
            const float alpha = expf(m - mn);
            const float p = expf(sc - mn);
            l = l * alpha + p;
            m = mn;
            const KT* vrow = vc + (size_t)kp * (size_t)rowdim + (size_t)kvh * hd;
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) {
                const int d = lane + (j << 5);
                const float vv = (d < hd) ? qsa_kv_load<KT>(vrow[d]) : 0.0f;
                acc[j] = acc[j] * alpha + p * vv;
            }
        }
    }
    if (do_tail) {
        for (int kp = tail_start; kp < visible; ++kp) {
            const KT* krow = kc + (size_t)kp * (size_t)rowdim + (size_t)kvh * hd;
            float dot = 0.0f;
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) {
                const int d = lane + (j << 5);
                if (d < hd) dot += qv[j] * qsa_kv_load<KT>(krow[d]);
            }
            _Pragma("unroll")
            for (int off = 16; off > 0; off >>= 1) {
                dot += __shfl_xor_sync(0xffffffffu, dot, off);
            }
            const float sc = dot * inv_sqrt_hd;
            const float mn = fmaxf(m, sc);
            const float alpha = expf(m - mn);
            const float p = expf(sc - mn);
            l = l * alpha + p;
            m = mn;
            const KT* vrow = vc + (size_t)kp * (size_t)rowdim + (size_t)kvh * hd;
            _Pragma("unroll")
            for (int j = 0; j < 8; ++j) {
                const int d = lane + (j << 5);
                const float vv = (d < hd) ? qsa_kv_load<KT>(vrow[d]) : 0.0f;
                acc[j] = acc[j] * alpha + p * vv;
            }
        }
    }
    (void)nkeys_sel;
    *mout = m;
    *lout = l;
}

#define QSA_SPARSE_ATTN_KERNEL(NAME, KT)                                      \
extern "C" __global__ void NAME(                                              \
    const float* __restrict__ q,                                              \
    const KT* __restrict__ kc,                                                \
    const KT* __restrict__ vc,                                                \
    const float* __restrict__ sel,                                            \
    float* __restrict__ out,                                                  \
    int row0, int pos0_abs, int ratio, int topk,                              \
    int nh, int nkv, int hd)                                                  \
{                                                                             \
    const int row = blockIdx.x;                                               \
    const int h = blockIdx.y;                                                 \
    if (h >= nh) return;                                                      \
    const int tid = threadIdx.x;                                              \
    const int lane = tid & 31;                                                \
    const int warp = tid >> 5;                                                \
    const int wph = blockDim.x >> 5;                                          \
    const int pos = pos0_abs + row;                                           \
    const int visible = pos + 1;                                              \
    const int blk_vis = visible / ratio;                                      \
    const int nsel = (blk_vis < topk) ? blk_vis : topk;                       \
    const int tail_start = blk_vis * ratio;                                   \
    const float* qrow = q + (size_t)(row0 + row) * (size_t)(nh * hd);         \
    float* orow = out + (size_t)(row0 + row) * (size_t)(nh * hd);             \
    const float* selrow = sel + (size_t)row * (size_t)topk;                   \
    const int kv_rep = nh / nkv;                                              \
    const int kvh = h / kv_rep;                                               \
    float qv[8], acc[8];                                                      \
    float m, l;                                                               \
    qsa_attend_head_part<KT>(qrow, kc, vc, selrow, h, kvh, hd, nkv,           \
                             ratio, nsel, tail_start, visible,                \
                             warp, wph, (warp == 0) ? 1 : 0,                  \
                             qv, acc, &m, &l);                                \
    if (wph == 1) {                                                           \
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;                   \
        _Pragma("unroll")                                                        \
        for (int j = 0; j < 8; ++j) {                                         \
            const int d = lane + (j << 5);                                    \
            if (d < hd) orow[h * hd + d] = acc[j] * inv_l;                    \
        }                                                                     \
        return;                                                               \
    }                                                                         \
    extern __shared__ float sh[];                                             \
    float* sh_acc = sh;                     /* [wph][hd] */                    \
    float* sh_m = sh + (size_t)wph * hd;    /* [wph] */                       \
    float* sh_l = sh_m + wph;               /* [wph] */                       \
    _Pragma("unroll")                                                            \
    for (int j = 0; j < 8; ++j) {                                             \
        const int d = lane + (j << 5);                                        \
        if (d < hd) sh_acc[warp * hd + d] = acc[j];                           \
    }                                                                         \
    if (lane == 0) { sh_m[warp] = m; sh_l[warp] = l; }                        \
    __syncthreads();                                                          \
    if (warp == 0) {                                                          \
        float M = -INFINITY;                                                  \
        for (int w = 0; w < wph; ++w)                                         \
            if (sh_l[w] > 0.0f) M = fmaxf(M, sh_m[w]);                        \
        float fin[8];                                                         \
        _Pragma("unroll")                                                        \
        for (int j = 0; j < 8; ++j) fin[j] = 0.0f;                            \
        float lsum = 0.0f;                                                    \
        for (int w = 0; w < wph; ++w) {                                       \
            const float lw = sh_l[w];                                         \
            if (lw <= 0.0f) continue;                                         \
            const float a = expf(sh_m[w] - M);                                \
            lsum += a * lw;                                                   \
            _Pragma("unroll")                                                    \
            for (int j = 0; j < 8; ++j) {                                     \
                const int d = lane + (j << 5);                                \
                if (d < hd) fin[j] += a * sh_acc[w * hd + d];                 \
            }                                                                 \
        }                                                                     \
        const float inv = (lsum > 0.0f) ? (1.0f / lsum) : 0.0f;               \
        _Pragma("unroll")                                                        \
        for (int j = 0; j < 8; ++j) {                                         \
            const int d = lane + (j << 5);                                    \
            if (d < hd) orow[h * hd + d] = fin[j] * inv;                      \
        }                                                                     \
    }                                                                         \
}

QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_f32, float)
QSA_SPARSE_ATTN_KERNEL(qsa_sparse_attn_f16, __half)

// Оценки блоков QSA: scores[row, b] = (1/sqrt(idx_dim)) · Σ_h relu(q[row,h]·pooled[b]).
// Варп на блок (lane — d, stride 32), 8 варпов на CTA; scores имеет шаг строки
// sb (может быть больше nb — выровненная ёмкость пула).
extern "C" __global__ void qsa_scores_f32(
    const float* __restrict__ q,
    const float* __restrict__ pooled,
    float* __restrict__ scores,
    int nb,
    int sb,
    int heads,
    int idx_dim,
    float scale)
{
    const int lane = threadIdx.x & 31;
    const int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    const int row = blockIdx.y;
    if (b >= nb) return;
    const float* qr = q + (size_t)row * (size_t)heads * (size_t)idx_dim;
    const float* pr = pooled + (size_t)b * (size_t)idx_dim;
    float tot = 0.0f;
    for (int h = 0; h < heads; ++h) {
        float a = 0.0f;
        const float* qh = qr + (size_t)h * (size_t)idx_dim;
        for (int d = lane; d < idx_dim; d += 32) {
            a += __ldg(qh + d) * __ldg(pr + d);
        }
        _Pragma("unroll")
        for (int off = 16; off > 0; off >>= 1) {
            a += __shfl_down_sync(0xffffffffu, a, off);
        }
        if (lane == 0 && a > 0.0f) tot += a;
    }
    if (lane == 0) scores[(size_t)row * (size_t)sb + (size_t)b] = tot * scale;
}

// Построение плотной маски QSA [rows, tkv] для cuBLAS-префилла:
// -1e9 на невидимых/невыбранных ключах, 0 на выбранных блоках и хвосте.
// sel [rows, topk] (индексы блоков) — по подчанку c строк.
extern "C" __global__ void qsa_mask_dense_f32(
    const float* __restrict__ sel,
    float* __restrict__ mask,
    int rows, int row0, int tkv, int pos0_abs, int ratio, int topk)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    float* mrow = mask + (size_t)(row0 + r) * (size_t)tkv;
    for (int j = tid; j < tkv; j += blockDim.x) mrow[j] = -1e9f;
    __syncthreads();
    const int pos = pos0_abs + r;
    const int visible = pos + 1;
    const int blk_vis = visible / ratio;
    const int nsel = (blk_vis < topk) ? blk_vis : topk;
    const float* srow = sel + (size_t)r * (size_t)topk;
    for (int i = tid; i < nsel; i += blockDim.x) {
        const int b = (int)srow[i];
        for (int q = 0; q < ratio; ++q) {
            const int k = b * ratio + q;
            if (k >= 0 && k < visible && k < tkv) mrow[k] = 0.0f;
        }
    }
    const int tail = blk_vis * ratio;
    for (int k = tail + tid; k < visible && k < tkv; k += blockDim.x) {
        mrow[k] = 0.0f;
    }
}

// Битовая маска QSA: [rows, words] unsigned (в памяти f32-тензор, слова
// трактуются как uint32): бит k=1 — ключ виден. Заменяет f32-маску 64 МБ
// на 2 МБ и позволяет fused-вниманию читать её тайлами.
extern "C" __global__ void qsa_mask_bits_dense_f32(
    const float* __restrict__ sel,
    unsigned* __restrict__ bits,
    int rows, int row0, int tkv, int words,
    int pos0_abs, int ratio, int topk)
{
    extern __shared__ unsigned sw[];
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int tid = threadIdx.x;
    for (int w = tid; w < words; w += blockDim.x) sw[w] = 0u;
    __syncthreads();
    const int pos = pos0_abs + r;
    const int visible_raw = pos + 1;
    const int visible = (visible_raw < tkv) ? visible_raw : tkv;
    const int blk_vis = visible_raw / ratio;
    const int nsel = (blk_vis < topk) ? blk_vis : topk;
    const float* srow = sel + (size_t)r * (size_t)topk;
    for (int i = tid; i < nsel; i += blockDim.x) {
        const int b = (int)srow[i];
        const int k0 = b * ratio;
        for (int q = 0; q < ratio; ++q) {
            const int k = k0 + q;
            if (k >= 0 && k < visible) atomicOr(&sw[k >> 5], 1u << (k & 31));
        }
    }
    const int tail = blk_vis * ratio;
    for (int k = tail + tid; k < visible; k += blockDim.x)
        atomicOr(&sw[k >> 5], 1u << (k & 31));
    __syncthreads();
    unsigned* brow = bits + (size_t)(row0 + r) * (size_t)words;
    for (int w = tid; w < words; w += blockDim.x) brow[w] = sw[w];
}

extern "C" __global__ void qsa_mask_bits_causal_f32(
    unsigned* __restrict__ bits,
    int rows, int row0, int tkv, int words, int pos0_abs)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    const int visible = (pos0_abs + r + 1 < tkv) ? (pos0_abs + r + 1) : tkv;
    unsigned* brow = bits + (size_t)(row0 + r) * (size_t)words;
    for (int w = threadIdx.x; w < words; w += blockDim.x) {
        const int lo = w * 32;
        unsigned v = 0u;
        if (lo + 32 <= visible) {
            v = 0xFFFFFFFFu;
        } else if (lo < visible) {
            const int bits_in = visible - lo;
            v = (bits_in >= 32) ? 0xFFFFFFFFu : ((1u << bits_in) - 1u);
        }
        brow[w] = v;
    }
}

// Чисто каузальная маска [rows, tkv] (для случая, когда все блоки видны
// и выбор QSA не нужен).
extern "C" __global__ void qsa_mask_causal_f32(
    float* __restrict__ mask,
    int rows, int row0, int tkv, int pos0_abs)
{
    const int r = blockIdx.x;
    if (r >= rows) return;
    float* mrow = mask + (size_t)(row0 + r) * (size_t)tkv;
    const int visible = pos0_abs + r + 1;
    for (int j = threadIdx.x; j < tkv; j += blockDim.x) {
        mrow[j] = (j < visible) ? 0.0f : -1e9f;
    }
}

// Извлечь голову индексных q и кастовать в bf16: out[r,d] = bf16(q[r,head*idx_dim+d]).
extern "C" __global__ void qsa_extract_head_cast_bf16(
    const float* __restrict__ q,
    __nv_bfloat16* __restrict__ out,
    int rows, int heads, int idx_dim, int head)
{
    const size_t total = (size_t)rows * (size_t)idx_dim;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int)(idx / (size_t)idx_dim);
    const int d = (int)(idx - (size_t)r * (size_t)idx_dim);
    out[idx] = __float2bfloat16(
        q[(size_t)r * (size_t)heads * (size_t)idx_dim + (size_t)head * (size_t)idx_dim + (size_t)d]);
}

// scores += scale*relu(tmp) (или = при first=1).
extern "C" __global__ void qsa_relu_add_f32(
    const float* __restrict__ tmp,
    float* __restrict__ scores,
    int rows, int nb, int sb, float scale, int first)
{
    const size_t total = (size_t)rows * (size_t)nb;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int r = (int)(idx / (size_t)nb);
    const int b = (int)(idx - (size_t)r * (size_t)nb);
    float v = tmp[idx];
    if (v < 0.0f) v = 0.0f;
    v *= scale;
    const size_t o = (size_t)r * (size_t)sb + (size_t)b;
    scores[o] = first ? v : scores[o] + v;
}
