// ── Fused gate+up+silu+quant ──
// Тот же tile M=192, но BN=128 и сразу ДВЕ матрицы (gate и up) в одном
// блоке: 16 варпов = 2 M-половины × (4 gate + 4 up) n-групп по 32 столбца
// (агрегаты те же 96 f32/поток). Общий вход A читается один раз, gate-часть
// пишется в переиспользуемый shared (bf16 [192][128]) и up-варпы сразу
// делают silu(gate)*up → NVFP4 quant (точная арифметика старого gate+up).
#define MF_GU_BN 128
__device__ __forceinline__ void mf3_load_stage_gu(
    unsigned char* As, unsigned char* Bg, unsigned char* Bu,
    unsigned char* sAs, unsigned char* sBg, unsigned char* sBu,
    const unsigned char* act_q, const unsigned char* act_s,
    const unsigned char* gwbase, const unsigned char* uwbase,
    const float* slots, int top_k,
    int row_start, int m_valid, int hk, int bk, int kbyte, int ksbyte,
    int row_bytes, int tid)
{
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 512;
        if (idx < MF3_BM * 4) {
            const int r = idx >> 2;
            const int c16 = idx & 3;
            unsigned char* dst = As + r * MF3_WSTRIDE + c16 * 16;
            if (r < m_valid) {
                const int tok = (int)slots[row_start + r] / top_k;
                mf_cp16(dst, act_q + (size_t)tok * (size_t)hk
                                  + kbyte + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    // Bg и Bu: по 128 строк × 4 чанка = 512 чанков каждая (1/поток).
    {
        const int r = tid >> 2;
        const int c16 = tid & 3;
        mf_cp16(Bg + r * MF3_WSTRIDE + c16 * 16,
                gwbase + (size_t)r * (size_t)row_bytes + kbyte + c16 * 16);
        mf_cp16(Bu + r * MF3_WSTRIDE + c16 * 16,
                uwbase + (size_t)r * (size_t)row_bytes + kbyte + c16 * 16);
    }
    if (tid < MF3_BM * 2) {
        const int r = tid >> 1;
        const int cw = tid & 1;
        unsigned char* dst = sAs + r * MF3_SSTRIDE + cw * 4;
        if (r < m_valid) {
            const int tok = (int)slots[row_start + r] / top_k;
            mf_cp4(dst, act_s + (size_t)tok * (size_t)bk
                            + ksbyte + cw * 4);
        } else {
            *reinterpret_cast<unsigned*>(dst) = 0u;
        }
    }
    if (tid < MF_GU_BN * 2) {
        const int r = tid >> 1;
        const int cw = tid & 1;
        mf_cp4(sBg + r * MF3_SSTRIDE + cw * 4,
               gwbase + (size_t)r * (size_t)row_bytes + (size_t)hk
                     + ksbyte + cw * 4);
        mf_cp4(sBu + r * MF3_SSTRIDE + cw * 4,
               uwbase + (size_t)r * (size_t)row_bytes + (size_t)hk
                     + ksbyte + cw * 4);
    }
}

extern "C" __global__ __launch_bounds__(512, 1)
void moe_fp4_grouped_gemm_gate_up_silu_bf16(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_s,
    const unsigned char* __restrict__ gw,
    const unsigned char* __restrict__ uw,
    const float* __restrict__ ggs,
    const float* __restrict__ ugs,
    const float* __restrict__ tiles,
    const float* __restrict__ slots,
    int top_k,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ s_out,
    int e_count, int rows, int k, int row_bytes,
    float gate_input_scale, float up_input_scale, float down_input_scale)
{
    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * MF_GU_BN;
    if (n0 >= rows) return;
    const int e = (int)tiles[tile * 4 + 0];
    if (e < 0 || e >= e_count) return;
    const int row_start = (int)tiles[tile * 4 + 1];
    const int m_valid = (int)tiles[tile * 4 + 2];
    if (m_valid <= 0) return;

    extern __shared__ __align__(16) unsigned char mf3_sm[];
    unsigned char* buf0 = mf3_sm;
    unsigned char* buf1 = mf3_sm + MF3_STAGE_BYTES;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half = warp >> 3;      // 0/1 — M-половина (6 m16-плиток)
    const int wg = warp & 7;
    const int is_up = wg >> 2;       // 0 gate, 1 up
    const int ng = wg & 3;           // n-группа 32 столбца (4 n8-плитки)
    const int hk = k >> 1;
    const int bk = k >> 4;
    const unsigned char* gwbase =
        gw + ((size_t)e * (size_t)rows + (size_t)n0) * (size_t)row_bytes;
    const unsigned char* uwbase =
        uw + ((size_t)e * (size_t)rows + (size_t)n0) * (size_t)row_bytes;

    float acc[6][4][4];
    #pragma unroll
    for (int mi = 0; mi < 6; ++mi)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[mi][j][c] = 0.0f;

    auto issue = [&](unsigned char* buf, int k0) {
        unsigned char* As = buf;
        unsigned char* Bg = buf + MF3_BM * MF3_WSTRIDE;
        unsigned char* Bu = Bg + MF_GU_BN * MF3_WSTRIDE;
        unsigned char* sAs = Bu + MF_GU_BN * MF3_WSTRIDE;
        unsigned char* sBg = sAs + MF3_BM * MF3_SSTRIDE;
        unsigned char* sBu = sBg + MF_GU_BN * MF3_SSTRIDE;
        mf3_load_stage_gu(As, Bg, Bu, sAs, sBg, sBu, act_q, act_s,
                          gwbase, uwbase, slots, top_k,
                          row_start, m_valid, hk, bk,
                          k0 >> 1, k0 >> 4, row_bytes, tid);
        asm volatile("cp.async.commit_group;\n");
    };

    const int nstages = k / MF3_BK;
    issue(buf0, 0);
    for (int s = 0; s < nstages; ++s) {
        unsigned char* cur = (s & 1) ? buf1 : buf0;
        if (s + 1 < nstages) {
            issue((s & 1) ? buf0 : buf1, (s + 1) * MF3_BK);
            asm volatile("cp.async.wait_group 1;\n");
        } else {
            asm volatile("cp.async.wait_group 0;\n");
        }
        __syncthreads();
        unsigned char* As = cur;
        unsigned char* Bg = cur + MF3_BM * MF3_WSTRIDE;
        unsigned char* Bu = Bg + MF_GU_BN * MF3_WSTRIDE;
        unsigned char* sAs = Bu + MF_GU_BN * MF3_WSTRIDE;
        unsigned char* sBg = sAs + MF3_BM * MF3_SSTRIDE;
        unsigned char* sBu = sBg + MF_GU_BN * MF3_SSTRIDE;
        const unsigned char* Bs = is_up ? Bu : Bg;
        const unsigned char* sBs = is_up ? sBu : sBg;
        #pragma unroll 1
        for (int ks = 0; ks < MF3_BK / 64; ++ks) {
            const int kb = ks * 32;
            const int sk = ks * 4;
            unsigned b0[4], b1[4], sb[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int brow = (ng * 4 + j) * 8 + g;
                b0[j] = *reinterpret_cast<const unsigned*>(
                    Bs + brow * MF3_WSTRIDE + kb + t * 4);
                b1[j] = *reinterpret_cast<const unsigned*>(
                    Bs + brow * MF3_WSTRIDE + kb + t * 4 + 16);
                sb[j] = 0u;
                if (t == 0) {
                    sb[j] = *reinterpret_cast<const unsigned*>(
                        sBs + brow * MF3_SSTRIDE + sk);
                }
            }
            #pragma unroll
            for (int mi = 0; mi < 6; ++mi) {
                const int mt = (mi < 4) ? (half * 4 + mi)
                                         : (8 + 2 * half + (mi - 4));
                if (mt * 16 >= m_valid) continue;
                const int arow = mt * 16 + g;
                const unsigned a0 = *reinterpret_cast<const unsigned*>(
                    As + arow * MF3_WSTRIDE + kb + t * 4);
                const unsigned a1 = *reinterpret_cast<const unsigned*>(
                    As + (arow + 8) * MF3_WSTRIDE + kb + t * 4);
                const unsigned a2 = *reinterpret_cast<const unsigned*>(
                    As + arow * MF3_WSTRIDE + kb + t * 4 + 16);
                const unsigned a3 = *reinterpret_cast<const unsigned*>(
                    As + (arow + 8) * MF3_WSTRIDE + kb + t * 4 + 16);
                unsigned sa = 0u;
                if (t == 0) {
                    sa = *reinterpret_cast<const unsigned*>(
                        sAs + arow * MF3_SSTRIDE + sk);
                } else if (t == 1) {
                    sa = *reinterpret_cast<const unsigned*>(
                        sAs + (arow + 8) * MF3_SSTRIDE + sk);
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    mf_fp4_mma(acc[mi][j], a0, a1, a2, a3,
                               b0[j], b1[j], sa, sb[j]);
                }
            }
        }
        __syncthreads();
    }

    __nv_bfloat16* gsh = reinterpret_cast<__nv_bfloat16*>(mf3_sm);
    const float alpha = (is_up ? ugs[e] * up_input_scale
                               : ggs[e] * gate_input_scale);
    if (!is_up) {
        #pragma unroll
        for (int mi = 0; mi < 6; ++mi) {
            const int mt = (mi < 4) ? (half * 4 + mi)
                                     : (8 + 2 * half + (mi - 4));
            const int mrow_a = mt * 16 + g;
            const int mrow_b = mrow_a + 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int lcol = (ng * 4 + j) * 8 + t * 2;
                if (mrow_a < m_valid) {
                    __nv_bfloat162 v = __floats2bfloat162_rn(
                        acc[mi][j][0] * alpha, acc[mi][j][1] * alpha);
                    *reinterpret_cast<unsigned*>(gsh + mrow_a * MF_GU_BN + lcol)
                        = *reinterpret_cast<unsigned*>(&v);
                }
                if (mrow_b < m_valid) {
                    __nv_bfloat162 v = __floats2bfloat162_rn(
                        acc[mi][j][2] * alpha, acc[mi][j][3] * alpha);
                    *reinterpret_cast<unsigned*>(gsh + mrow_b * MF_GU_BN + lcol)
                        = *reinterpret_cast<unsigned*>(&v);
                }
            }
        }
    }
    __syncthreads();
    if (is_up) {
        const int hk_out = rows >> 1;
        const int bk_out = rows >> 4;
        #pragma unroll
        for (int mi = 0; mi < 6; ++mi) {
            const int mt = (mi < 4) ? (half * 4 + mi)
                                     : (8 + 2 * half + (mi - 4));
            if (mt * 16 >= m_valid) continue;
            #pragma unroll
            for (int rr = 0; rr < 2; ++rr) {
                const int mrow = mt * 16 + g + rr * 8;
                const bool valid = mrow < m_valid;
                const size_t gr = (size_t)(row_start + mrow) * (size_t)rows;
                const size_t qr = (size_t)(row_start + mrow) * (size_t)hk_out;
                const size_t sr = (size_t)(row_start + mrow) * (size_t)bk_out;
                #pragma unroll
                for (int jp = 0; jp < 2; ++jp) {
                    const int j0 = jp * 2;
                    const int j1 = j0 + 1;
                    const int a0i = rr * 2;
                    const float u0 = __bfloat162float(__float2bfloat16(
                        acc[mi][j0][a0i + 0] * alpha));
                    const float u1 = __bfloat162float(__float2bfloat16(
                        acc[mi][j0][a0i + 1] * alpha));
                    const float u2 = __bfloat162float(__float2bfloat16(
                        acc[mi][j1][a0i + 0] * alpha));
                    const float u3 = __bfloat162float(__float2bfloat16(
                        acc[mi][j1][a0i + 1] * alpha));
                    const int lcol0 = (ng * 4 + j0) * 8 + t * 2;
                    const int lcol1 = (ng * 4 + j1) * 8 + t * 2;
                    const int col0 = n0 + lcol0;
                    const int col1 = n0 + lcol1;
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    if (valid) {
                        const __nv_bfloat162 gp0 =
                            *reinterpret_cast<const __nv_bfloat162*>(
                                gsh + mrow * MF_GU_BN + lcol0);
                        const __nv_bfloat162 gp1 =
                            *reinterpret_cast<const __nv_bfloat162*>(
                                gsh + mrow * MF_GU_BN + lcol1);
                        const float g0 = __bfloat162float(gp0.x);
                        const float g1 = __bfloat162float(gp0.y);
                        const float g2 = __bfloat162float(gp1.x);
                        const float g3 = __bfloat162float(gp1.y);
                        s0 = __bfloat162float(__float2bfloat16(
                            __fdividef(g0, 1.0f + __expf(-g0)) * u0));
                        s1 = __bfloat162float(__float2bfloat16(
                            __fdividef(g1, 1.0f + __expf(-g1)) * u1));
                        s2 = __bfloat162float(__float2bfloat16(
                            __fdividef(g2, 1.0f + __expf(-g2)) * u2));
                        s3 = __bfloat162float(__float2bfloat16(
                            __fdividef(g3, 1.0f + __expf(-g3)) * u3));
                    }
                    float amax = fmaxf(fmaxf(fabsf(s0), fabsf(s1)),
                                       fmaxf(fabsf(s2), fabsf(s3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    unsigned char sc = 0;
                    unsigned char b0 = 0, b1 = 0;
                    if (amax > 0.0f) {
                        sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / down_input_scale);
                        const float sf = lt_e4m3_decode((unsigned)sc);
                        if (sf > 0.0f) {
                            const float inv = 1.0f / (sf * down_input_scale);
                            b0 = (unsigned char)((lt_e2m1_code(s0 * inv) & 0xFu)
                                | ((lt_e2m1_code(s1 * inv) & 0xFu) << 4));
                            b1 = (unsigned char)((lt_e2m1_code(s2 * inv) & 0xFu)
                                | ((lt_e2m1_code(s3 * inv) & 0xFu) << 4));
                        }
                    }
                    if (valid) {
                        q_out[qr + (col0 >> 1)] = b0;
                        q_out[qr + (col1 >> 1)] = b1;
                        if (t == 0) {
                            const int sb = (n0 >> 4) + ng * 2 + jp;
                            s_out[sr + sb] = sc;
                        }
                    }
                }
            }
        }
    }
}

