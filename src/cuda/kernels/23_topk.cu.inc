// Top-k по строкам логитов на GPU (селектор DFlash2): order-preserving ключ
// float→uint, 4-проходный radix-select порога k-го по величине, затем
// детерминированная запись > порога и добивка == порога (меньшие индексы).
__device__ __forceinline__ unsigned topk_order_key(float f) {
    if (isnan(f)) return 0u;
    const unsigned u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

extern "C" __global__ void topk_rows_f32(
    const float* __restrict__ x,
    float* __restrict__ out_ids,
    float* __restrict__ out_vals,
    int rows,
    int vocab,
    int k)
{
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= rows) return;
    const float* r = x + (size_t)row * (size_t)vocab;
    float* oi = out_ids + (size_t)row * (size_t)k;
    float* ov = out_vals + (size_t)row * (size_t)k;
    if (k >= vocab) {
        for (int i = tid; i < k; i += blockDim.x) {
            if (i < vocab) {
                oi[i] = (float)i;
                ov[i] = r[i];
            }
        }
        return;
    }
    __shared__ unsigned hist[256];
    __shared__ int sh_gt[1024];
    __shared__ int sh_eq[1024];
    __shared__ unsigned sh_pref;
    __shared__ int sh_tot_gt;
    int rem = k;
    unsigned prefix = 0u;
    for (int shift = 24; shift >= 0; shift -= 8) {
        if (tid < 256) hist[tid] = 0u;
        __syncthreads();
        const unsigned hi_mask = (shift == 24) ? 0u : (~0u << (shift + 8));
        const unsigned want = (shift == 24) ? 0u : (prefix & hi_mask);
        for (int b = tid; b < vocab; b += blockDim.x) {
            const unsigned key = topk_order_key(r[b]);
            if ((key & hi_mask) == want) {
                atomicAdd(&hist[(key >> shift) & 0xFFu], 1u);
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
    const int chunk = (vocab + blockDim.x - 1) / blockDim.x;
    const int lo = tid * chunk;
    const int hi = (lo + chunk < vocab) ? (lo + chunk) : vocab;
    int cg = 0, ce = 0;
    for (int b = lo; b < hi; ++b) {
        const unsigned key = topk_order_key(r[b]);
        if (key > thr) ++cg;
        else if (key == thr) ++ce;
    }
    sh_gt[tid] = cg;
    sh_eq[tid] = ce;
    __syncthreads();
    if (tid == 0) {
        int a = 0, e = 0;
        for (int i = 0; i < (int)blockDim.x; ++i) {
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
        const unsigned key = topk_order_key(r[b]);
        if (key > thr) {
            const int p = base_gt + wg;
            oi[p] = (float)b;
            ov[p] = r[b];
            ++wg;
        } else if (key == thr) {
            const int p = tot_gt + base_eq + we;
            if (p < k) {
                oi[p] = (float)b;
                ov[p] = r[b];
            }
            ++we;
        }
    }
}
