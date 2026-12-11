// ── 09_mhsa_rel ──
// ─────────────────── relative-position attention (NeMo/Zipformer) ───────
// Bidirectional MHSA with relative position scores:
//   ac = (q + u) · kᵀ                          content–content (over dk)
//   bd = (q + v) · pᵀ                          content–position (over dp)
//   mode 0 (GigaAM/NeMo Transformer-XL): bd [T, 2T−1] shifted with the XL
//     pad: shifted[q][k] = bd_pad[(q·(2T−1) + k + T) / (2T)]
//     [(q·(2T−1) + k + T) % (2T)] with bd_pad[r][0] = 0 (P17 — matches
//     gigaam_encoder.py rel_shift: pad(bd,(1,0)) → view(2T,T) → drop
//     row 0 → view(T,2T−1) → [:,:,:,:T]).
//   mode 1 (icefall zipformer): shifted[t][t'] = bd[t][T−1 + t' − t]
//     (no padding, no u/v biases — pass zeros).
// scores = (ac + bd)/√dk; softmax over keys; y = softmax·v (over dk cols).
// When `w0` is non-null the head-0 post-softmax weights [T, T] are written
// there (zipformer nonlin attention).
// One block per (head, query-chunk of Q); scores staged in shared
// (Q·T ≤ 32 KB → Q=4 at T ≤ 2048 — the STT frame cap).
extern "C" __global__ void mhsa_rel_pos_f32(
    const float* __restrict__ q,    // (T, H·dk) content queries
    const float* __restrict__ k,    // (T, H·dk)
    const float* __restrict__ v,    // (T, H·dk)
    const float* __restrict__ qp,   // (T, H·dp) position queries (zipformer p-slice; NeMo: = q)
    const float* __restrict__ p,    // (2T−1, H·dp)
    const float* __restrict__ u,    // (H·dk) pos_bias_u (flattened per head)
    const float* __restrict__ vb,   // (H·dp) pos_bias_v (flattened per head)
    float* __restrict__ y,          // (T, H·dk)
    float* __restrict__ wfull,      // (H, T, T) post-softmax weights or null
    int T,
    int dk,
    int dp,
    int H,
    int mode,
    float scale,
    int has_wfull)                  // O4: wfull pointer may be a dummy —
                                    // never dereference it without this flag
{
    const int Q = 4;
    __shared__ float scs[Q][2048];
    __shared__ float red[256];
    int hh = blockIdx.y;
    int t0 = blockIdx.x * Q;
    int tid = threadIdx.x;
    const float* qh = q + hh * dk;
    const float* kh = k + hh * dk;
    const float* vh = v + hh * dk;
    const float* qph = qp + hh * dp;
    const float* ph = p + hh * dp;
    const float* uh = u + hh * dk;
    const float* vbh = vb + hh * dp;
    // scale passed by the caller: NeMo divides by √dk (its scores use the
    // standard scaled-dot form), zipformer does NOT (the scale is baked into
    // its in_proj weights — icefall RelPositionMultiheadAttentionWeights).
    // ── scores for the chunk's Q query rows ──
    int pairs = Q * T;
    for (int i = tid; i < pairs; i += 256) {
        int ql = i / T;
        int t1 = i % T;
        int qt = t0 + ql;
        if (qt >= T) { scs[ql][t1] = 0.0f; continue; }
        const float* qrow = qh + qt * (H * dk);
        const float* krow = kh + t1 * (H * dk);
        float ac = 0.0f;
        for (int j = 0; j < dk; ++j) {
            ac += (qrow[j] + uh[j]) * krow[j];
        }
        float bd = 0.0f;
        if (mode == 0) {
            // P17: GigaAM rel_shift (gigaam_encoder.py): pad(bd,(1,0)) →
            // view(2T,T) → drop row 0 → view(T,2T−1)[:, :, :T], i.e.
            // pos[q][k] = bd[q][k−q+T−1] with the flat index
            // i = q·(2T−1) + k + T into the padded (2T)-wide matrix.
            // The old code used flat=(t1+1)·T+qt — the transposed index —
            // every (q,k) pair read the wrong p row.
            int flat = qt * (2 * T - 1) + t1 + T;
            int qrow_i = flat / (2 * T);
            int poff = flat % (2 * T);
            if (poff > 0) {
                const float* qr = qh + qrow_i * (H * dk);
                const float* pr = ph + (poff - 1) * (H * dp);
                // min(dk, dp): q rows stride dk, p rows stride dp (see the
                // CPU oracle — the old dp-bound loop read past the q row
                // when dk < dp).
                int jd = dk < dp ? dk : dp;
                for (int j = 0; j < jd; ++j) {
                    bd += (qr[j] + vbh[j]) * pr[j];
                }
            }
        } else {
            int poff = T - 1 + t1 - qt;
            const float* qpr = qph + qt * (H * dp);
            const float* pr = ph + poff * (H * dp);
            for (int j = 0; j < dp; ++j) {
                bd += (qpr[j] + vbh[j]) * pr[j];
            }
        }
        scs[ql][t1] = (ac + bd) * scale;
    }
    __syncthreads();
    // ── per-row softmax + weighted V ──
    for (int ql = 0; ql < Q; ++ql) {
        int qt = t0 + ql;
        if (qt >= T) continue;
        // row max
        float mx = -INFINITY;
        for (int i = tid; i < T; i += 256) mx = fmaxf(mx, scs[ql][i]);
        red[tid] = mx;
        __syncthreads();
        for (int s = 256 / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] = fmaxf(red[tid], red[tid + s]);
            __syncthreads();
        }
        float row_max = red[0];
        // exp → sum
        float sum = 0.0f;
        for (int i = tid; i < T; i += 256) {
            float e = __expf(scs[ql][i] - row_max);
            scs[ql][i] = e;
            sum += e;
        }
        red[tid] = sum;
        __syncthreads();
        for (int s = 256 / 2; s > 0; s >>= 1) {
            if (tid < s) red[tid] += red[tid + s];
            __syncthreads();
        }
        float inv = 1.0f / red[0];
        // post-softmax weights out (zipformer SelfAttention / NonlinAttention)
        // O4: guarded by an explicit FLAG, not by the pointer: the host used
        // to pass y's address as a dummy "null" — never NULL — so NeMo's
        // wfull=None (mode 0) wrote softmax weights into the OUTPUT buffer y
        // (concurrent blocks race it; OOB past y when T > d).
        if (has_wfull && wfull != NULL) {
            for (int i = tid; i < T; i += 256) {
                wfull[hh * T * T + qt * T + i] = scs[ql][i] * inv;
            }
        }
        // weighted V: thread j owns output column j of this row
        if (tid < dk) {
            float acc = 0.0f;
            const float* vcol = vh + tid;
            const float* srow = scs[ql];
            for (int t1 = 0; t1 < T; ++t1) {
                acc += srow[t1] * vcol[t1 * (H * dk)];
            }
            y[(qt) * (H * dk) + hh * dk + tid] = acc * inv;
        }
        __syncthreads();
    }
}

/// Per-head attention application (zipformer SelfAttention / NonlinAttention):
/// y (T, H·vh) = w (H, T, T) · x (T, H·vh), the post-softmax weights applied
/// over time. One block per head.
extern "C" __global__ void mhsa_apply_weights_f32(
    const float* __restrict__ w,    // (H, T, T) post-softmax weights
    const float* __restrict__ x,    // (T, H·vh)
    float* __restrict__ y,          // (T, H·vh)
    int T,
    int vh,
    int H)
{
    int hh = blockIdx.y;
    int n = T * vh;
    for (int i = threadIdx.x; i < n; i += 256) {
        int t = i / vh;
        int j = i % vh;
        const float* wrow = w + hh * T * T + t * T;
        const float* xcol = x + hh * vh + j;
        float acc = 0.0f;
        for (int t1 = 0; t1 < T; ++t1) {
            acc += wrow[t1] * xcol[t1 * (H * vh)];
        }
        y[t * (H * vh) + hh * vh + j] = acc;
    }
}
/// Autoregressive GQA attention (TTS): q (b, tq, n_heads·hd),
/// k/v (b, tkv, kv_heads·hd), mask (tq, tkv) bias (0 / -inf) or null.
/// One thread per (b, head, tq) — softmax over tkv in f32.
extern "C" __global__ void mhsa_f32(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ sc,
    const float* __restrict__ mask,
    float* __restrict__ y,
    int b,
    int t,
    int h,
    int hd,
    int mode,
    int has_mask)
{
    int bi = blockIdx.x;
    int hh = blockIdx.y;
    int tq = blockIdx.z;
    if (bi >= b || hh >= h || tq >= t) return;
    const float* qrow = q + (bi * t + tq) * (h * hd) + hh * hd;
    const float* vrow0 = v + bi * t * (h * hd) + hh * hd;
    float* scrow = sc + ((bi * h + hh) * t + tq) * t;
    if (mode == 0) {
        float inv = rsqrtf((float)hd);
        for (int tp = 0; tp < t; ++tp) {
            const float* krow = k + (bi * t + tp) * (h * hd) + hh * hd;
            float acc = 0.0f;
            for (int d = 0; d < hd; ++d) acc += qrow[d] * krow[d];
            float m = has_mask ? mask[tq * t + tp] : 0.0f;
            scrow[tp] = acc * inv + m;
        }
    }
    // mode 1: scrow already holds the leader's pre-masked scores.
    float mx = -INFINITY;
    for (int tp = 0; tp < t; ++tp) mx = fmaxf(mx, scrow[tp]);
    float sum = 0.0f;
    for (int tp = 0; tp < t; ++tp) sum += expf(scrow[tp] - mx);
    float* yrow = y + (bi * t + tq) * (h * hd) + hh * hd;
    if (mode == 2) {
        for (int d = 0; d < hd; ++d) {
            float acc = 0.0f;
            for (int tp = 0; tp < t; ++tp) acc += vrow0[tp * (h * hd) + d];
            yrow[d] = acc / t;
        }
        return;
    }
    for (int d = 0; d < hd; ++d) {
        float acc = 0.0f;
        for (int tp = 0; tp < t; ++tp) {
            acc += expf(scrow[tp] - mx) / sum * vrow0[tp * (h * hd) + d];
        }
        yrow[d] = acc;
    }
}

/// Autoregressive GQA attention (TTS): q (b, tq, n_heads·hd),
/// k/v (b, tkv, kv_heads·hd), mask (tq, tkv) bias (0 / -inf) or null.
/// One thread per (b, head, tq) — softmax over tkv in f32.

