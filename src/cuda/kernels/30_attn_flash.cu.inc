// ── 30_attn_flash ──
// Fused prefill FlashAttention (f16 MMA, online softmax) по битовой маске
// QSA: блок = 128 запросов × одна голова, 16 варпов (8 пар «16 строк»;
// в паре варпы делят 32 ключа тайла и 256 измерений головы пополам).
// Убирает материализацию score/P в глобальной памяти и f32-маску.
// Требования: hd=256, блок 512 потоков, Bk=32, shared ~98.5 КиБ.

__device__ __forceinline__ void attn_mma_f16_m16n8k16(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#define AF_BQ 128
#define AF_QP 264
#define AF_KP 264
#define AF_VP 34
#define AF_PP 40
#define AF_SMEM_BYTES (AF_BQ * AF_QP * 2 + 20480 + AF_BQ * AF_PP * 2 \
                       + AF_BQ * 4 + 16 * 16 * 4 * 2)

extern "C" __global__ void attn_prefill_flash_bits_f16(
    const float* __restrict__ q,       // [tq, nh*hd] f32 (batch=1)
    const __half* __restrict__ kc,     // [cap, nkv*hd] f16
    const __half* __restrict__ vc,
    const unsigned* __restrict__ bits, // [tq, bits_stride] битовая маска
    const float* __restrict__ gate,    // [tq, nh*hd] f32 (sigmoid-гейт)
    __nv_bfloat16* __restrict__ y,     // [tq, nh*hd] bf16 (o * sigmoid(gate))
    int tq, int tkv, int nh, int nkv,
    int q_stride, int kv_stride, int bits_stride, int p0,
    int gate_off, int gate_stride)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int grp = warp >> 1;          // 0..7 — группа из 16 строк запросов
    const int split = warp & 1;
    const int h = blockIdx.y;
    const int q0 = blockIdx.x * AF_BQ;
    if (h >= nh || q0 >= tq) return;
    const int g = h / (nh / nkv);

    extern __shared__ __align__(16) unsigned char af_smem[];
    __half* Qs = reinterpret_cast<__half*>(af_smem);
    unsigned char* kv_bytes = af_smem + AF_BQ * AF_QP * 2;
    __half* Ks = reinterpret_cast<__half*>(kv_bytes);
    __half* Vt = reinterpret_cast<__half*>(kv_bytes);
    unsigned char* p_bytes = kv_bytes + 20480;
    __half* Ps = reinterpret_cast<__half*>(p_bytes);
    unsigned char* mb_bytes = p_bytes + AF_BQ * AF_PP * 2;
    unsigned* mb = reinterpret_cast<unsigned*>(mb_bytes);
    float* smax = reinterpret_cast<float*>(mb_bytes + AF_BQ * 4);
    float* ssum = smax + 16 * 16;

    // ── Q tile [128,256] f32 → f16 padded ──
    {
        const int total = AF_BQ * 256 / 4;
        for (int i = tid; i < total; i += 512) {
            const int r = i >> 6;
            const int c4 = (i & 63) << 2;
            const int gr = q0 + r;
            float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
            if (gr < tq) {
                const float* src = q + (size_t)gr * (size_t)q_stride
                    + (size_t)h * 256 + c4;
                v = *reinterpret_cast<const float4*>(src);
            }
            __half2 h0 = __floats2half2_rn(v.x, v.y);
            __half2 h1 = __floats2half2_rn(v.z, v.w);
            uint2 u;
            u.x = *reinterpret_cast<unsigned*>(&h0);
            u.y = *reinterpret_cast<unsigned*>(&h1);
            *reinterpret_cast<uint2*>(Qs + r * AF_QP + c4) = u;
        }
    }
    __syncthreads();

    float O[64];
    #pragma unroll
    for (int i = 0; i < 64; ++i) O[i] = 0.0f;
    float mA = -INFINITY, lA = 0.0f;
    float mB = -INFINITY, lB = 0.0f;
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int qloc = grp * 16;
    const int qrow_a = qloc + cr;
    const int qrow_b = qrow_a + 8;
    const int rloc_a = cr;
    const int rloc_b = cr + 8;
    const int dim_base = split * 128;
    const int kmax = (p0 + q0 + AF_BQ < tkv) ? (p0 + q0 + AF_BQ) : tkv;
    const float qscale = 0.0625f;

    for (int k0 = 0; k0 < kmax; k0 += 32) {
        // ── load K tile [32,256] f16 padded ──
        for (int i = tid; i < 1024; i += 512) {
            const int key = i >> 5;
            const int d0 = (i & 31) << 3;
            uint4 u = make_uint4(0, 0, 0, 0);
            const int gkey = k0 + key;
            if (gkey < tkv) {
                u = *reinterpret_cast<const uint4*>(
                    kc + (size_t)gkey * (size_t)kv_stride + (size_t)g * 256 + d0);
            }
            *reinterpret_cast<uint4*>(Ks + key * AF_KP + d0) = u;
        }
        if (tid < AF_BQ) {
            const int gr = q0 + tid;
            mb[tid] = (gr < tq)
                ? bits[(size_t)gr * (size_t)bits_stride + (size_t)(k0 >> 5)]
                : 0u;
        }
        __syncthreads();

        // ── QK^T (f16 MMA) ──
        float qk[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) qk[i] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 256; ks += 16) {
            const int kcpos = ks + cc;
            const unsigned* arow_a = reinterpret_cast<const unsigned*>(
                Qs + qrow_a * AF_QP + kcpos);
            const unsigned* arow_b = reinterpret_cast<const unsigned*>(
                Qs + qrow_b * AF_QP + kcpos);
            const unsigned a0 = arow_a[0], a2 = arow_a[4];
            const unsigned a1 = arow_b[0], a3 = arow_b[4];
            #pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int nkey = split * 16 + nt * 8 + cr;
                const unsigned* brow = reinterpret_cast<const unsigned*>(
                    Ks + nkey * AF_KP + kcpos);
                attn_mma_f16_m16n8k16(&qk[nt * 4], a0, a1, a2, a3,
                                      brow[0], brow[4]);
            }
        }
        const unsigned mask_a = mb[qrow_a];
        const unsigned mask_b = mb[qrow_b];
        const int kpad = tkv - k0;
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int key = split * 16 + nt * 8 + cc;
            const bool e0 = (key < kpad);
            const bool e1 = (key + 1 < kpad);
            const float ba = (mask_a & (1u << (key & 31))) ? 0.0f : -1e9f;
            const float bb = (mask_b & (1u << (key & 31))) ? 0.0f : -1e9f;
            const float ba1 = (mask_a & (1u << ((key + 1) & 31))) ? 0.0f : -1e9f;
            const float bb1 = (mask_b & (1u << ((key + 1) & 31))) ? 0.0f : -1e9f;
            qk[nt * 4 + 0] = e0 ? qk[nt * 4 + 0] * qscale + ba : -INFINITY;
            qk[nt * 4 + 1] = e1 ? qk[nt * 4 + 1] * qscale + ba1 : -INFINITY;
            qk[nt * 4 + 2] = e0 ? qk[nt * 4 + 2] * qscale + bb : -INFINITY;
            qk[nt * 4 + 3] = e1 ? qk[nt * 4 + 3] * qscale + bb1 : -INFINITY;
        }
        float ta = fmaxf(fmaxf(qk[0], qk[1]), fmaxf(qk[4], qk[5]));
        float tb = fmaxf(fmaxf(qk[2], qk[3]), fmaxf(qk[6], qk[7]));
        ta = fmaxf(ta, __shfl_xor_sync(0xffffffffu, ta, 1));
        ta = fmaxf(ta, __shfl_xor_sync(0xffffffffu, ta, 2));
        tb = fmaxf(tb, __shfl_xor_sync(0xffffffffu, tb, 1));
        tb = fmaxf(tb, __shfl_xor_sync(0xffffffffu, tb, 2));
        if ((lane & 3) == 0) {
            smax[warp * 16 + rloc_a] = ta;
            smax[warp * 16 + rloc_b] = tb;
        }
        __syncthreads();
        const float tmax_a = fmaxf(smax[warp * 16 + rloc_a],
                                   smax[(warp ^ 1) * 16 + rloc_a]);
        const float tmax_b = fmaxf(smax[warp * 16 + rloc_b],
                                   smax[(warp ^ 1) * 16 + rloc_b]);
        const float new_mA = fmaxf(mA, tmax_a);
        const float new_mB = fmaxf(mB, tmax_b);
        const float alphaA = (mA > -INFINITY) ? __expf(mA - new_mA) : 0.0f;
        const float alphaB = (mB > -INFINITY) ? __expf(mB - new_mB) : 0.0f;
        float pa[4], pb[4];
        #pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pa[nt * 2 + 0] = (qk[nt * 4 + 0] > -INFINITY)
                ? __expf(qk[nt * 4 + 0] - new_mA) : 0.0f;
            pa[nt * 2 + 1] = (qk[nt * 4 + 1] > -INFINITY)
                ? __expf(qk[nt * 4 + 1] - new_mA) : 0.0f;
            pb[nt * 2 + 0] = (qk[nt * 4 + 2] > -INFINITY)
                ? __expf(qk[nt * 4 + 2] - new_mB) : 0.0f;
            pb[nt * 2 + 1] = (qk[nt * 4 + 3] > -INFINITY)
                ? __expf(qk[nt * 4 + 3] - new_mB) : 0.0f;
            const int key = split * 16 + nt * 8 + cc;
            __half2 ha = __floats2half2_rn(pa[nt * 2 + 0], pa[nt * 2 + 1]);
            __half2 hb = __floats2half2_rn(pb[nt * 2 + 0], pb[nt * 2 + 1]);
            *reinterpret_cast<unsigned*>(Ps + qrow_a * AF_PP + key) =
                *reinterpret_cast<unsigned*>(&ha);
            *reinterpret_cast<unsigned*>(Ps + qrow_b * AF_PP + key) =
                *reinterpret_cast<unsigned*>(&hb);
        }
        float sa = pa[0] + pa[1] + pa[2] + pa[3];
        float sb = pb[0] + pb[1] + pb[2] + pb[3];
        sa += __shfl_xor_sync(0xffffffffu, sa, 1);
        sa += __shfl_xor_sync(0xffffffffu, sa, 2);
        sb += __shfl_xor_sync(0xffffffffu, sb, 1);
        sb += __shfl_xor_sync(0xffffffffu, sb, 2);
        if ((lane & 3) == 0) {
            ssum[warp * 16 + rloc_a] = sa;
            ssum[warp * 16 + rloc_b] = sb;
        }
        __syncthreads();
        const float sum_a = ssum[warp * 16 + rloc_a]
                          + ssum[(warp ^ 1) * 16 + rloc_a];
        const float sum_b = ssum[warp * 16 + rloc_b]
                          + ssum[(warp ^ 1) * 16 + rloc_b];
        lA = lA * alphaA + sum_a;
        lB = lB * alphaB + sum_b;
        mA = new_mA;
        mB = new_mB;
        #pragma unroll
        for (int nt = 0; nt < 16; ++nt) {
            O[nt * 4 + 0] *= alphaA;
            O[nt * 4 + 1] *= alphaA;
            O[nt * 4 + 2] *= alphaB;
            O[nt * 4 + 3] *= alphaB;
        }

        // ── load V tile transposed [dim=256][key=32] (перезапись Ks) ──
        // Раскладка варпа: 8 ключей × 4 чанка по 8 half (64-Б сегменты),
        // AF_VP=34 даёт 2-полосный доступ при записи (было 32-полосно).
        for (int it = 0; it < 2; ++it) {
            const int instr = warp * 2 + it;         // 0..31
            const int kb = (instr >> 3) * 8;
            const int cb = (instr & 7) * 4;
            const int key = kb + (lane >> 2);
            const int chunk = cb + (lane & 3);
            const int d0 = chunk * 8;
            uint4 u = make_uint4(0, 0, 0, 0);
            const int gkey = k0 + key;
            if (gkey < tkv) {
                u = *reinterpret_cast<const uint4*>(
                    vc + (size_t)gkey * (size_t)kv_stride + (size_t)g * 256 + d0);
            }
            const __half* hh = reinterpret_cast<const __half*>(&u);
            #pragma unroll
            for (int e = 0; e < 8; ++e) Vt[(d0 + e) * AF_VP + key] = hh[e];
        }
        __syncthreads();

        // ── PV (f16 MMA): O[16 rows, 128 dims] ──
        #pragma unroll
        for (int ks = 0; ks < 32; ks += 16) {
            const int kcpos = ks + cc;
            const unsigned* arow_a = reinterpret_cast<const unsigned*>(
                Ps + qrow_a * AF_PP + kcpos);
            const unsigned* arow_b = reinterpret_cast<const unsigned*>(
                Ps + qrow_b * AF_PP + kcpos);
            const unsigned a0 = arow_a[0], a2 = arow_a[4];
            const unsigned a1 = arow_b[0], a3 = arow_b[4];
            #pragma unroll
            for (int nt = 0; nt < 16; ++nt) {
                const int dim = dim_base + nt * 8 + cr;
                const unsigned* brow = reinterpret_cast<const unsigned*>(
                    Vt + dim * AF_VP + kcpos);
                attn_mma_f16_m16n8k16(&O[nt * 4], a0, a1, a2, a3,
                                      brow[0], brow[4]);
            }
        }
        __syncthreads();
    }
    const float invA = (lA > 0.0f) ? 1.0f / lA : 0.0f;
    const float invB = (lB > 0.0f) ? 1.0f / lB : 0.0f;
    const int gr_a = q0 + qrow_a;
    const int gr_b = q0 + qrow_b;
    #pragma unroll
    for (int nt = 0; nt < 16; ++nt) {
        const int dim = dim_base + nt * 8 + cc;
        const int off = h * 256 + dim;
        if (gr_a < tq) {
            const size_t goff = (size_t)gr_a * (size_t)gate_stride
                + (size_t)gate_off + off;
            const size_t yoff = (size_t)gr_a * (size_t)q_stride + off;
            const float2 g = *reinterpret_cast<const float2*>(gate + goff);
            const float s0 = 1.0f / (1.0f + expf(-g.x));
            const float s1 = 1.0f / (1.0f + expf(-g.y));
            __nv_bfloat162 o = __floats2bfloat162_rn(
                s0 * (O[nt * 4 + 0] * invA), s1 * (O[nt * 4 + 1] * invA));
            *reinterpret_cast<unsigned*>(y + yoff) =
                *reinterpret_cast<unsigned*>(&o);
        }
        if (gr_b < tq) {
            const size_t goff = (size_t)gr_b * (size_t)gate_stride
                + (size_t)gate_off + off;
            const size_t yoff = (size_t)gr_b * (size_t)q_stride + off;
            const float2 g = *reinterpret_cast<const float2*>(gate + goff);
            const float s0 = 1.0f / (1.0f + expf(-g.x));
            const float s1 = 1.0f / (1.0f + expf(-g.y));
            __nv_bfloat162 o = __floats2bfloat162_rn(
                s0 * (O[nt * 4 + 2] * invB), s1 * (O[nt * 4 + 3] * invB));
            *reinterpret_cast<unsigned*>(y + yoff) =
                *reinterpret_cast<unsigned*>(&o);
        }
    }
}
