// ── 12_tts_topk ──
// ───────────────── TTS top-k sampling on GPU (N iter-10) ────────────────
// The TTS slow-AR path downloaded the full vocab row every token and did
// the repetition/RAS penalties + bias + softmax + top-k on the host
// (~0.5-5 ms/token, GPU idle). These kernels compute the EXACT same
// pipeline on the GPU and return only the top-k window + the softmax
// denominator, so the host just does the RNG draw over ≤ k candidates.
//
// Semantics mirrored from the CPU reference:
//   val = logits[v];  per-occurrence rep penalty (logit>0 ? /=pen^c :
//   *=pen^c); RAS: last ras_window tokens with count>1 → −ras·(cnt−1);
//   += bias[v] (−inf outside the semantic range); /= temperature;
//   probs = exp(val − max)/sum.

/// Per-vocab occurrence counts from the history (u32 histogram).
extern "C" __global__ void hist_counts_u32(
    const unsigned int* __restrict__ history,
    unsigned int* __restrict__ counts,
    int h)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < h) atomicAdd(&counts[history[i]], 1u);
}

/// Penalize + per-thread local top-k heap + block max/sum-exp. Scratch:
/// heap [256·k] (value,idx pairs), max [1], sum [1].
extern "C" __global__ void tts_topk_penalized_f32(
    const float* __restrict__ logits,
    const float* __restrict__ bias,
    const unsigned int* __restrict__ counts,
    const unsigned int* __restrict__ history,
    int h, int v, int k,
    float rep_pen, float ras_pen, int ras_window, float temperature,
    float* __restrict__ heap_val,
    unsigned int* __restrict__ heap_idx,
    float* __restrict__ out_max,
    float* __restrict__ out_sum)
{
    const int stride = blockDim.x;
    int n = (v + stride - 1) / stride;
    float hval[64];
    unsigned int hidx[64];
    for (int i = 0; i < k; ++i) { hval[i] = -INFINITY; hidx[i] = 0; }
    float local_max = -INFINITY;
    // Pass 1: penalize + heap insert + local max.
    for (int j = 0; j < n; ++j) {
        int gid = j * stride + threadIdx.x;
        if (gid >= v) continue;
        float val = logits[gid];
        unsigned int c = counts[gid];
        if (c > 0 && rep_pen != 1.0f) {
            float f = powf(rep_pen, (float)c);
            val = val > 0.0f ? val / f : val * f;
        }
        if (ras_pen != 1.0f && h >= 2) {
            int ws = h > ras_window ? h - ras_window : 0;
            unsigned int cnt = 0;
            for (int i = ws; i < h; ++i) if (history[i] == (unsigned int)gid) ++cnt;
            if (cnt > 1) val -= ras_pen * (float)(cnt - 1);
        }
        if (bias != NULL) val += bias[gid];
        val /= temperature;
        if (val > local_max) local_max = val;
        if (val > hval[k - 1]) {
            int pos = k - 1;
            hval[pos] = val; hidx[pos] = (unsigned int)gid;
            while (pos > 0 && hval[pos] > hval[pos - 1]) {
                float tv = hval[pos]; hval[pos] = hval[pos - 1]; hval[pos - 1] = tv;
                unsigned int ti = hidx[pos]; hidx[pos] = hidx[pos - 1]; hidx[pos - 1] = ti;
                --pos;
            }
        }
    }
    // Block max (tree reduce).
    __shared__ float sh[256];
    sh[threadIdx.x] = local_max;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s && sh[threadIdx.x + s] > sh[threadIdx.x])
            sh[threadIdx.x] = sh[threadIdx.x + s];
        __syncthreads();
    }
    float gmax = sh[0];
    // Pass 2: block sum of exp(val − gmax) (recompute val — cheap).
    float local_sum = 0.0f;
    for (int j = 0; j < n; ++j) {
        int gid = j * stride + threadIdx.x;
        if (gid >= v) continue;
        float val = logits[gid];
        unsigned int c = counts[gid];
        if (c > 0 && rep_pen != 1.0f) {
            float f = powf(rep_pen, (float)c);
            val = val > 0.0f ? val / f : val * f;
        }
        if (ras_pen != 1.0f && h >= 2) {
            int ws = h > ras_window ? h - ras_window : 0;
            unsigned int cnt = 0;
            for (int i = ws; i < h; ++i) if (history[i] == (unsigned int)gid) ++cnt;
            if (cnt > 1) val -= ras_pen * (float)(cnt - 1);
        }
        if (bias != NULL) val += bias[gid];
        val /= temperature;
        local_sum += expf(val - gmax);
    }
    sh[threadIdx.x] = local_sum;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        out_max[0] = gmax;
        out_sum[0] = sh[0];
    }
    // Dump the per-thread heaps to global scratch (one column per thread).
    for (int i = 0; i < k; ++i) {
        heap_val[threadIdx.x * k + i] = hval[i];
        heap_idx[threadIdx.x * k + i] = hidx[i];
    }
}

/// Merge 256·k heap entries → top-k (single block, k rounds of tree reduce;
/// each thread owns its 32-entry slice with a taken-mask in registers).
extern "C" __global__ void tts_topk_merge_f32(
    const float* __restrict__ heap_val,
    const unsigned int* __restrict__ heap_idx,
    int n,      // 256·k candidates
    int k,
    float* __restrict__ out_val,
    unsigned int* __restrict__ out_idx)
{
    const int per = (n + blockDim.x - 1) / blockDim.x; // ≤ 32 for n ≤ 8192
    float lv[32];
    unsigned int li[32];
    unsigned int taken = 0u; // bitmask of taken slots
    for (int i = 0; i < per; ++i) {
        int c = threadIdx.x + i * blockDim.x;
        if (c < n) {
            lv[i] = heap_val[c];
            li[i] = heap_idx[c];
        } else {
            lv[i] = -INFINITY;
            li[i] = 0;
        }
    }
    __shared__ float sh[256];
    __shared__ unsigned int shi[256];
    for (int r = 0; r < k; ++r) {
        // each thread: best untaken slot
        float best = -INFINITY;
        unsigned int best_i = 0;
        int best_slot = -1;
        for (int i = 0; i < per; ++i) {
            if (!(taken & (1u << i)) && lv[i] > best) {
                best = lv[i];
                best_i = li[i];
                best_slot = i;
            }
        }
        sh[threadIdx.x] = best;
        shi[threadIdx.x] = best_i;
        __syncthreads();
        for (int s = 128; s > 0; s >>= 1) {
            if (threadIdx.x < s && sh[threadIdx.x + s] > sh[threadIdx.x]) {
                sh[threadIdx.x] = sh[threadIdx.x + s];
                shi[threadIdx.x] = shi[threadIdx.x + s];
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            out_val[r] = sh[0];
            out_idx[r] = shi[0];
        }
        // mark the winner's slot taken (only the owner thread)
        if (best_slot >= 0 && best == sh[0] && best_i == shi[0]) {
            taken |= (1u << best_slot);
        }
        __syncthreads();
    }
}

