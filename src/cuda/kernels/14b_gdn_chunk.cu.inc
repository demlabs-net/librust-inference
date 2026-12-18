// ── 14b_gdn_chunk ──
// Чанковый delta-rule GDN (prefill) на TF32 tensor cores (mma.m16n8k8):
// блок = (value-голова h, срез 64 строк состояния), chunk C=32 токена.
// Мат. эквивалент последовательного delta-rule:
//   G_i = prod_{t<=i} g_t, U[i][r] = prod_{r<t<=i} g_t (r<=i)
//   KKT = K K^T, QKT = Q K^T
//   L D = b, L[i][i]=1, L[i][r]=beta_i U[i][r] KKT[r][i] (r<i)
//   b_i[j] = beta_i (v_i[j] - G_i (S0 k_i)_j)
//   O[i][j] = G_i (S0 q_i)_j + sum_{r<=i} U[i][r] QKT[i][r] D[r][j]
//   S_new = G_{C-1} S0 + sum_r U[C-1][r] D[r][j] K[r][k]
// (D хранится как [j][r] — 64 строк состояния × 32 токена).

__device__ __forceinline__ void gdn_mma_tf32_m16n8k8(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

#define GDNC_C 32
#define GDNC_VB 64
#define GDNC_S 128
#define GDNC_QP 132
#define GDNC_DP 36
#define GDNC_KS 36
#define GDNC_KTS 36

template <int PROJ_MODE>
__device__ __forceinline__ float gdn_proj_load_t(
    const float* __restrict__ p, size_t idx)
{
    if constexpr (PROJ_MODE == 1) {
        return __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(p)[idx]);
    } else if constexpr (PROJ_MODE == 2) {
        return __half2float(reinterpret_cast<const __half*>(p)[idx]);
    }
    return p[idx];
}

template <int PROJ_MODE>
__device__ __forceinline__ void gdn_qwen4_delta_chunk_body(
    float* gdn_c_smem,
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    float* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride,
    int use_conv, const float* __restrict__ proj,
    const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ conv_ns, int conv_dim, int conv_k, int proj_is_bf16)
{
    const int head = blockIdx.x;
    const int vb0 = blockIdx.y * GDNC_VB;
    if (head >= hv || s != GDNC_S || vb0 >= s) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int rep = hv / hk;
    const int hq = head / rep;
    const float qscale = rsqrtf((float)s);

    // Shared: Q/KT 4608 | K 4224 | State 8448 | D 2304 | scratch(V→KKT+U) 2176
    // | scalars g/beta/G 96 floats.
    float* Qbuf = gdn_c_smem;                       // Q[32][132], затем KT[128][36]
    float* Ks = Qbuf + 4608;                        // [32][132]
    float* Sst = Ks + 4224;                         // [64][132]
    float* D = Sst + 8448;                          // [64][36]
    float* Scr = D + 2304;                          // [2176]: V[32][64] → KKT[32][36] + U[32][32]
    float* Vst = Scr;
    float* KKT = Scr;                               // stride 36, 32*36=1152
    float* U = Scr + 1152;                          // stride 32, 32*32=1024
    float* gs = U + 1024;                           // 32
    float* bs = gs + 32;                            // 32
    float* Gcum = bs + 32;                          // 32
    float* Dt = Gcum + 32;                          // [32][64] транспонированный D
    float* Lmat = Dt + 2048;                        // [32][36] L[i][r]

    // Состояние в shared (строки vb0..vb0+63).
    for (int i = tid; i < GDNC_VB * GDNC_S; i += (int)blockDim.x) {
        const int j = i / GDNC_S;
        const int k = i - j * GDNC_S;
        Sst[j * GDNC_QP + k] = state[((size_t)head * (size_t)s + (size_t)(vb0 + j)) * (size_t)s + (size_t)k];
    }
    // Состояние conv1d на канал (только use_conv && conv_k==4): роль/канал/смещение.
    int cf_role = -1;
    int cf_ch = 0;
    int cf_proj_off = 0;
    float cf_p0 = 0.f, cf_p1 = 0.f, cf_p2 = 0.f;
    float cf_w0 = 0.f, cf_w1 = 0.f, cf_w2 = 0.f, cf_w3 = 0.f;
    if (use_conv && tid < 320) {
        if (tid < 128) {
            cf_role = 0;
            cf_ch = q_off + hq * s + tid;
            cf_proj_off = cf_ch;
        } else if (tid < 256) {
            cf_role = 1;
            const int c = tid - 128;
            cf_ch = k_off + hq * s + c;
            cf_proj_off = cf_ch;
        } else {
            cf_role = 2;
            const int c = tid - 256;
            cf_ch = v_off + head * s + vb0 + c;
            cf_proj_off = cf_ch;
        }
        const float* wrow = conv_w + (size_t)cf_ch * (size_t)conv_k;
        const float* srow = conv_state + (size_t)cf_ch * 3;
        cf_w0 = wrow[0]; cf_w1 = wrow[1]; cf_w2 = wrow[2]; cf_w3 = wrow[3];
        cf_p0 = srow[0]; cf_p1 = srow[1]; cf_p2 = srow[2];
    }
    __syncthreads();

    for (int t0 = 0; t0 < t; t0 += GDNC_C) {
        const int c = (t - t0 < GDNC_C) ? (t - t0) : GDNC_C;
        // ── 1) load Q/K/V; режим use_conv: conv1d+silu+state прямо здесь,
        //     затем l2-нормировка q/k в shared (без отдельного conv-ядра). ──
        if (!use_conv) {
            for (int tt = warp; tt < GDNC_C; tt += 16) {
                float qv[4], kv[4];
                if (tt < c) {
                    const float* row = qkv + (size_t)(t0 + tt) * (size_t)in_stride;
                    const float* qr = row + q_off + hq * s;
                    const float* kr = row + k_off + hq * s;
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) {
                        const int d = lane + 32 * kk;
                        qv[kk] = qr[d];
                        kv[kk] = kr[d];
                    }
                } else {
                    #pragma unroll
                    for (int kk = 0; kk < 4; ++kk) { qv[kk] = 0.f; kv[kk] = 0.f; }
                }
                float qss = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
                float kss = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    qss += __shfl_xor_sync(0xffffffffu, qss, off);
                    kss += __shfl_xor_sync(0xffffffffu, kss, off);
                }
                const float qinv = (tt < c) ? 1.0f / sqrtf(qss + 1e-6f) : 0.0f;
                const float kinv = (tt < c) ? 1.0f / sqrtf(kss + 1e-6f) : 0.0f;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lane + 32 * kk;
                    Qbuf[tt * GDNC_QP + d] = (qv[kk] * qinv) * qscale;
                    Ks[tt * GDNC_QP + d] = kv[kk] * kinv;
                }
            }
            for (int i = tid; i < GDNC_C * (GDNC_VB / 4); i += (int)blockDim.x) {
                const int tt = i / (GDNC_VB / 4);
                const int c4 = (i - tt * (GDNC_VB / 4)) * 4;
                float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
                if (tt < c) {
                    const float* vr = qkv + (size_t)(t0 + tt) * (size_t)in_stride
                        + v_off + (size_t)head * (size_t)s + (size_t)vb0 + c4;
                    v = *reinterpret_cast<const float4*>(vr);
                }
                *reinterpret_cast<float4*>(Vst + tt * GDNC_VB + c4) = v;
            }
        } else if (cf_role >= 0) {
            if (c == GDNC_C) {
                float xv[GDNC_C + 3];
                xv[0] = cf_p0;
                xv[1] = cf_p1;
                xv[2] = cf_p2;
                #pragma unroll
                for (int tt = 0; tt < GDNC_C; ++tt) {
                    const size_t pidx = (size_t)(t0 + tt) * (size_t)in_stride
                        + (size_t)cf_proj_off;
                    xv[3 + tt] = gdn_proj_load_t<PROJ_MODE>(proj, pidx);
                }
                #pragma unroll
                for (int tt = 0; tt < GDNC_C; ++tt) {
                    const float x0 = xv[tt];
                    const float x1 = xv[tt + 1];
                    const float x2 = xv[tt + 2];
                    const float x3 = xv[tt + 3];
                    float a = 0.f;
                    a += cf_w0 * x0;
                    a += cf_w1 * x1;
                    a += cf_w2 * x2;
                    a += cf_w3 * x3;
                    const float o = a / (1.0f + __expf(-a));
                    if (cf_role == 0) {
                        Qbuf[tt * GDNC_QP + tid] = o;
                    } else if (cf_role == 1) {
                        Ks[tt * GDNC_QP + (tid - 128)] = o;
                    } else {
                        Vst[tt * GDNC_VB + (tid - 256)] = o;
                    }
                }
                cf_p0 = xv[GDNC_C];
                cf_p1 = xv[GDNC_C + 1];
                cf_p2 = xv[GDNC_C + 2];
            } else {
                float pv[GDNC_C];
                #pragma unroll
                for (int tt = 0; tt < GDNC_C; ++tt) {
                    const size_t pidx = (size_t)(t0 + tt) * (size_t)in_stride
                        + (size_t)cf_proj_off;
                    pv[tt] = (tt < c)
                        ? gdn_proj_load_t<PROJ_MODE>(proj, pidx)
                        : 0.f;
                }
                #pragma unroll
                for (int tt = 0; tt < GDNC_C; ++tt) {
                    float o = 0.f;
                    if (tt < c) {
                        const float xv0 = pv[tt];
                        float a = 0.f;
                        a += cf_w0 * cf_p0;
                        a += cf_w1 * cf_p1;
                        a += cf_w2 * cf_p2;
                        a += cf_w3 * xv0;
                        o = a / (1.0f + __expf(-a));
                        cf_p0 = cf_p1;
                        cf_p1 = cf_p2;
                        cf_p2 = xv0;
                    }
                    if (cf_role == 0) {
                        Qbuf[tt * GDNC_QP + tid] = o;
                    } else if (cf_role == 1) {
                        Ks[tt * GDNC_QP + (tid - 128)] = o;
                    } else {
                        Vst[tt * GDNC_VB + (tid - 256)] = o;
                    }
                }
            }
        }
        if (tid < GDNC_C) {
            if (tid < c) {
                const int gtt = t0 + tid;
                gs[tid] = expf(g[(size_t)gtt * (size_t)hv + (size_t)head]);
                bs[tid] = beta[(size_t)gtt * (size_t)hv + (size_t)head];
            } else {
                gs[tid] = 1.0f;
                bs[tid] = 0.0f;
            }
        }
        __syncthreads();
        if (use_conv) {
            for (int tt = warp; tt < GDNC_C; tt += 16) {
                float qv[4], kv[4];
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lane + 32 * kk;
                    qv[kk] = Qbuf[tt * GDNC_QP + d];
                    kv[kk] = Ks[tt * GDNC_QP + d];
                }
                float qss = qv[0]*qv[0] + qv[1]*qv[1] + qv[2]*qv[2] + qv[3]*qv[3];
                float kss = kv[0]*kv[0] + kv[1]*kv[1] + kv[2]*kv[2] + kv[3]*kv[3];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    qss += __shfl_xor_sync(0xffffffffu, qss, off);
                    kss += __shfl_xor_sync(0xffffffffu, kss, off);
                }
                const float qinv = (tt < c) ? 1.0f / sqrtf(qss + 1e-6f) : 0.0f;
                const float kinv = (tt < c) ? 1.0f / sqrtf(kss + 1e-6f) : 0.0f;
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int d = lane + 32 * kk;
                    Qbuf[tt * GDNC_QP + d] = (qv[kk] * qinv) * qscale;
                    Ks[tt * GDNC_QP + d] = kv[kk] * kinv;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            float acc = 1.0f;
            for (int i = 0; i < GDNC_C; ++i) {
                acc *= gs[i];
                Gcum[i] = acc;
            }
        }
        __syncthreads();

        // ── 2) B[j][i] = S0 K^T, сразу b_i[j] = beta_i(V_i[j] - G_i B[j][i]) в D ──
        // 8 варпов × 2 i-тайла: A-фрагмент S0 переиспользуется на два n8-тайла
        // (LDS на mma падает 6→4); порядок mma по ks сохранён бит-в-бит.
        if (warp < 8) {
            const int jt = warp >> 1;       // 0..3 — плитка 16 строк j
            const int itp = warp & 1;       // 0/1 — пара i8-плиток
            const int j0 = jt * 16;
            const int i0a = itp * 16;
            const int lr = lane >> 2;
            const int lc = lane & 3;
            float accA[4] = {0.f, 0.f, 0.f, 0.f};
            float accB[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ks = 0; ks < GDNC_S; ks += 8) {
                const unsigned* ap0 = reinterpret_cast<const unsigned*>(
                    Sst + (j0 + lr) * GDNC_QP + ks + lc);
                const unsigned* ap1 = reinterpret_cast<const unsigned*>(
                    Sst + (j0 + lr + 8) * GDNC_QP + ks + lc);
                const unsigned a0 = ap0[0], a2 = ap0[4];
                const unsigned a1 = ap1[0], a3 = ap1[4];
                const unsigned* bpa = reinterpret_cast<const unsigned*>(
                    Ks + (i0a + lr) * GDNC_QP + ks + lc);
                const unsigned* bpb = reinterpret_cast<const unsigned*>(
                    Ks + (i0a + 8 + lr) * GDNC_QP + ks + lc);
                gdn_mma_tf32_m16n8k8(accA, a0, a1, a2, a3, bpa[0], bpa[4]);
                gdn_mma_tf32_m16n8k8(accB, a0, a1, a2, a3, bpb[0], bpb[4]);
            }
            const int cr = lane >> 2;
            const int cc = (lane & 3) * 2;
            const int jA = j0 + cr;
            const int jB = jA + 8;
            for (int e = 0; e < 4; ++e) {
                const int j = (e < 2) ? jA : jB;
                const float sgA = Gcum[i0a + cc + (e & 1)];
                const float sgB = Gcum[i0a + 8 + cc + (e & 1)];
                const int iA = i0a + cc + (e & 1);
                const int iB = i0a + 8 + cc + (e & 1);
                const float vvA = Vst[iA * GDNC_VB + j];
                const float vvB = Vst[iB * GDNC_VB + j];
                D[j * GDNC_DP + iA] = bs[iA] * (vvA - sgA * accA[e]);
                D[j * GDNC_DP + iB] = bs[iB] * (vvB - sgB * accB[e]);
            }
        }
        __syncthreads();

        // ── 3) KKT [C,C] + U [C,C] (перезапись V) ──
        for (int i = tid; i < 2176; i += (int)blockDim.x) Scr[i] = 0.0f;
        __syncthreads();
        if (warp < 4) {
            const int it = warp >> 1;       // m tile 0..1
            const int jp = warp & 1;        // пара n8-плиток
            const int i0 = it * 16;
            const int j0a = jp * 16;
            const int lr = lane >> 2;
            const int lc = lane & 3;
            float accA[4] = {0.f, 0.f, 0.f, 0.f};
            float accB[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ks = 0; ks < GDNC_S; ks += 8) {
                const unsigned* ap0 = reinterpret_cast<const unsigned*>(
                    Ks + (i0 + lr) * GDNC_QP + ks + lc);
                const unsigned* ap1 = reinterpret_cast<const unsigned*>(
                    Ks + (i0 + lr + 8) * GDNC_QP + ks + lc);
                const unsigned a0 = ap0[0], a2 = ap0[4];
                const unsigned a1 = ap1[0], a3 = ap1[4];
                const unsigned* bpa = reinterpret_cast<const unsigned*>(
                    Ks + (j0a + lr) * GDNC_QP + ks + lc);
                const unsigned* bpb = reinterpret_cast<const unsigned*>(
                    Ks + (j0a + 8 + lr) * GDNC_QP + ks + lc);
                gdn_mma_tf32_m16n8k8(accA, a0, a1, a2, a3, bpa[0], bpa[4]);
                gdn_mma_tf32_m16n8k8(accB, a0, a1, a2, a3, bpb[0], bpb[4]);
            }
            const int cr = lane >> 2;
            const int cc = (lane & 3) * 2;
            KKT[(i0 + cr) * GDNC_KS + j0a + cc] = accA[0];
            KKT[(i0 + cr) * GDNC_KS + j0a + cc + 1] = accA[1];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + cc] = accA[2];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + cc + 1] = accA[3];
            KKT[(i0 + cr) * GDNC_KS + j0a + 8 + cc] = accB[0];
            KKT[(i0 + cr) * GDNC_KS + j0a + 8 + cc + 1] = accB[1];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + 8 + cc] = accB[2];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + 8 + cc + 1] = accB[3];
        } else if (warp == 8) {
            const int r = lane; // 0..31 — столбец U[i][r]
            U[r * 32 + r] = 1.0f;
            float p = 1.0f;
            for (int i = r + 1; i < GDNC_C; ++i) {
                p *= gs[i];
                U[i * 32 + r] = p;
            }
        }
        __syncthreads();

        // ── 4) треугольное решение L D = b: точный порядок операций как
        //     в старой построчной версии, но через транспонированный Dt
        //     ([token i][строка j], банк = j — конфликт-фри). ──
        for (int idx = tid; idx < GDNC_VB * GDNC_C; idx += (int)blockDim.x) {
            const int i = idx >> 6;
            const int j = idx & 63;
            Dt[i * 64 + j] = D[j * GDNC_DP + i];
        }
        for (int idx = tid; idx < 32 * 36; idx += (int)blockDim.x) {
            const int i = idx / 36;
            const int r = idx - i * 36;
            Lmat[idx] = (r < i) ? bs[i] * U[i * 32 + r] * KKT[r * GDNC_KS + i] : 0.f;
        }
        __syncthreads();
        if (tid < GDNC_VB) {
            const int j = tid;
            float* dcol = Dt + j;
            float x[GDNC_C];
            #pragma unroll
            for (int i = 0; i < GDNC_C; ++i) x[i] = dcol[i * 64];
            // Паддинговые токены (i>=c) имеют bs=0 → их строка L нулевая,
            // x[i] остаётся исходным (нулевым), порядок операций для i<c
            // совпадает с построчным решением бит-в-бит.
            #pragma unroll
            for (int i = 1; i < GDNC_C; ++i) {
                float v = x[i];
                const float* lrow = Lmat + i * GDNC_KS;
                #pragma unroll
                for (int r = 0; r < i; ++r) {
                    v -= lrow[r] * x[r];
                }
                x[i] = v;
            }
            #pragma unroll
            for (int i = 0; i < GDNC_C; ++i) dcol[i * 64] = x[i];
        }
        __syncthreads();
        for (int idx = tid; idx < GDNC_VB * GDNC_C; idx += (int)blockDim.x) {
            const int i = idx >> 6;
            const int j = idx & 63;
            D[j * GDNC_DP + i] = Dt[i * 64 + j];
        }
        __syncthreads();

        // ── 5) QKT → A_hat в области KKT (U сохраняется) ──
        if (warp < 4) {
            const int it = warp >> 1;
            const int jp = warp & 1;
            const int i0 = it * 16;
            const int j0a = jp * 16;
            const int lr = lane >> 2;
            const int lc = lane & 3;
            float accA[4] = {0.f, 0.f, 0.f, 0.f};
            float accB[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ks = 0; ks < GDNC_S; ks += 8) {
                const unsigned* ap0 = reinterpret_cast<const unsigned*>(
                    Qbuf + (i0 + lr) * GDNC_QP + ks + lc);
                const unsigned* ap1 = reinterpret_cast<const unsigned*>(
                    Qbuf + (i0 + lr + 8) * GDNC_QP + ks + lc);
                const unsigned a0 = ap0[0], a2 = ap0[4];
                const unsigned a1 = ap1[0], a3 = ap1[4];
                const unsigned* bpa = reinterpret_cast<const unsigned*>(
                    Ks + (j0a + lr) * GDNC_QP + ks + lc);
                const unsigned* bpb = reinterpret_cast<const unsigned*>(
                    Ks + (j0a + 8 + lr) * GDNC_QP + ks + lc);
                gdn_mma_tf32_m16n8k8(accA, a0, a1, a2, a3, bpa[0], bpa[4]);
                gdn_mma_tf32_m16n8k8(accB, a0, a1, a2, a3, bpb[0], bpb[4]);
            }
            const int cr = lane >> 2;
            const int cc = (lane & 3) * 2;
            KKT[(i0 + cr) * GDNC_KS + j0a + cc] = accA[0];
            KKT[(i0 + cr) * GDNC_KS + j0a + cc + 1] = accA[1];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + cc] = accA[2];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + cc + 1] = accA[3];
            KKT[(i0 + cr) * GDNC_KS + j0a + 8 + cc] = accB[0];
            KKT[(i0 + cr) * GDNC_KS + j0a + 8 + cc + 1] = accB[1];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + 8 + cc] = accB[2];
            KKT[(i0 + cr + 8) * GDNC_KS + j0a + 8 + cc + 1] = accB[3];
        }
        __syncthreads();
        for (int idx = tid; idx < GDNC_C * GDNC_C; idx += (int)blockDim.x) {
            const int i = idx >> 5;
            const int r = idx & 31;
            KKT[i * GDNC_KS + r] = (r <= i)
                ? U[i * 32 + r] * KKT[i * GDNC_KS + r]
                : 0.0f;
        }
        __syncthreads();

        // ── 6) O = G_i (S0 Q^T) + A_hat D (в глобальный out) ──
        // 8 варпов × 2 n-тайла: A-фрагмент Q/A_hat общий для пары n8.
        if (warp < 8) {
            const int mi = warp >> 2;       // 0..1 — плитка 16 строк i
            const int np = warp & 3;        // 0..3 — пара n8-плиток
            const int i0 = mi * 16;
            const int j0a = np * 16;
            const int lr = lane >> 2;
            const int lc = lane & 3;
            float accA[4] = {0.f, 0.f, 0.f, 0.f};
            float accB[4] = {0.f, 0.f, 0.f, 0.f};
            for (int ks = 0; ks < GDNC_S; ks += 8) {
                const unsigned* ap0 = reinterpret_cast<const unsigned*>(
                    Qbuf + (i0 + lr) * GDNC_QP + ks + lc);
                const unsigned* ap1 = reinterpret_cast<const unsigned*>(
                    Qbuf + (i0 + lr + 8) * GDNC_QP + ks + lc);
                const unsigned a0 = ap0[0], a2 = ap0[4];
                const unsigned a1 = ap1[0], a3 = ap1[4];
                const unsigned* bpa = reinterpret_cast<const unsigned*>(
                    Sst + (j0a + lr) * GDNC_QP + ks + lc);
                const unsigned* bpb = reinterpret_cast<const unsigned*>(
                    Sst + (j0a + 8 + lr) * GDNC_QP + ks + lc);
                gdn_mma_tf32_m16n8k8(accA, a0, a1, a2, a3, bpa[0], bpa[4]);
                gdn_mma_tf32_m16n8k8(accB, a0, a1, a2, a3, bpb[0], bpb[4]);
            }
            const int cr = lane >> 2;
            const int cc = (lane & 3) * 2;
            const float gA = Gcum[i0 + cr];
            const float gB = Gcum[i0 + cr + 8];
            accA[0] *= gA; accA[1] *= gA; accA[2] *= gB; accA[3] *= gB;
            accB[0] *= gA; accB[1] *= gA; accB[2] *= gB; accB[3] *= gB;
            for (int ks = 0; ks < GDNC_C; ks += 8) {
                const unsigned* ap0 = reinterpret_cast<const unsigned*>(
                    KKT + (i0 + lr) * GDNC_KS + ks + lc);
                const unsigned* ap1 = reinterpret_cast<const unsigned*>(
                    KKT + (i0 + lr + 8) * GDNC_KS + ks + lc);
                const unsigned a0 = ap0[0], a2 = ap0[4];
                const unsigned a1 = ap1[0], a3 = ap1[4];
                const unsigned* bpa = reinterpret_cast<const unsigned*>(
                    D + (j0a + lr) * GDNC_DP + ks + lc);
                const unsigned* bpb = reinterpret_cast<const unsigned*>(
                    D + (j0a + 8 + lr) * GDNC_DP + ks + lc);
                gdn_mma_tf32_m16n8k8(accA, a0, a1, a2, a3, bpa[0], bpa[4]);
                gdn_mma_tf32_m16n8k8(accB, a0, a1, a2, a3, bpb[0], bpb[4]);
            }
            const int iA = i0 + cr;
            const int jAa = vb0 + j0a + cc;
            const int jBa = vb0 + j0a + 8 + cc;
            if (iA < c) {
                float* oa = out + ((size_t)(t0 + iA) * (size_t)hv + (size_t)head)
                    * (size_t)s + (size_t)jAa;
                oa[0] = accA[0]; oa[1] = accA[1];
                float* ob = out + ((size_t)(t0 + iA) * (size_t)hv + (size_t)head)
                    * (size_t)s + (size_t)jBa;
                ob[0] = accB[0]; ob[1] = accB[1];
            }
            if (iA + 8 < c) {
                float* oa = out + ((size_t)(t0 + iA + 8) * (size_t)hv + (size_t)head)
                    * (size_t)s + (size_t)jAa;
                oa[0] = accA[2]; oa[1] = accA[3];
                float* ob = out + ((size_t)(t0 + iA + 8) * (size_t)hv + (size_t)head)
                    * (size_t)s + (size_t)jBa;
                ob[0] = accB[2]; ob[1] = accB[3];
            }
        }
        __syncthreads();

        // ── 7) State update: S = G_last S + Dw K (Dw=D·U[C-1][r], KT из Qbuf) ──
        for (int idx = tid; idx < GDNC_VB * GDNC_C; idx += (int)blockDim.x) {
            const int j = idx >> 5;
            const int r = idx & 31;
            D[j * GDNC_DP + r] *= U[(GDNC_C - 1) * 32 + r];
        }
        #pragma unroll
        for (int it = 0; it < 8; ++it) {
            const int p0 = (int)warp + it * 16;
            const int r = lane;
            const int d = (p0 + lane) & 127;
            Qbuf[d * GDNC_KTS + r] = Ks[r * GDNC_QP + d];
        }
        const float glast = Gcum[GDNC_C - 1];
        __syncthreads();
        {
            const int mi = warp & 3;        // m tile 0..3 (64/16)
            const int nq = warp >> 2;       // 0..3 → 4 n-tiles each
            const int j0 = mi * 16;
            const int lr = lane >> 2;
            const int lc = lane & 3;
            const int cr = lane >> 2;
            const int cc = (lane & 3) * 2;
            // A-фрагменты D[j0..j0+15, ks..ks+7] не зависят от n-тайла q:
            // грузим 4×4 регистров один раз, затем 4 n-тайла только по B.
            unsigned af[4][4];
            #pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int ks = kk * 8;
                const unsigned* ap0 = reinterpret_cast<const unsigned*>(
                    D + (j0 + lr) * GDNC_DP + ks + lc);
                const unsigned* ap1 = reinterpret_cast<const unsigned*>(
                    D + (j0 + lr + 8) * GDNC_DP + ks + lc);
                af[kk][0] = ap0[0];
                af[kk][2] = ap0[4];
                af[kk][1] = ap1[0];
                af[kk][3] = ap1[4];
            }
            for (int q = 0; q < 4; ++q) {
                const int ni = nq * 4 + q;
                const int d0 = ni * 8;
                float acc[4] = {0.f, 0.f, 0.f, 0.f};
                #pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int ks = kk * 8;
                    const unsigned* bp = reinterpret_cast<const unsigned*>(
                        Qbuf + (d0 + lr) * GDNC_KTS + ks + lc);
                    gdn_mma_tf32_m16n8k8(acc, af[kk][0], af[kk][1], af[kk][2],
                                         af[kk][3], bp[0], bp[4]);
                }
                Sst[(j0 + cr) * GDNC_QP + d0 + cc] =
                    __fadd_rn(__fmul_rn(Sst[(j0 + cr) * GDNC_QP + d0 + cc], glast), acc[0]);
                Sst[(j0 + cr) * GDNC_QP + d0 + cc + 1] =
                    __fadd_rn(__fmul_rn(Sst[(j0 + cr) * GDNC_QP + d0 + cc + 1], glast), acc[1]);
                Sst[(j0 + cr + 8) * GDNC_QP + d0 + cc] =
                    __fadd_rn(__fmul_rn(Sst[(j0 + cr + 8) * GDNC_QP + d0 + cc], glast), acc[2]);
                Sst[(j0 + cr + 8) * GDNC_QP + d0 + cc + 1] =
                    __fadd_rn(__fmul_rn(Sst[(j0 + cr + 8) * GDNC_QP + d0 + cc + 1], glast), acc[3]);
            }
        }
        __syncthreads();
    }
    if (use_conv && cf_role >= 0) {
        // q/k-каналы общие для rep value-голов и двух срезов: пишет только
        // первый value-head/slice (значения идентичны); V-каналы уникальны.
        const bool write_ns = (cf_role == 2)
            || (blockIdx.y == 0 && head == hq * rep);
        if (write_ns) {
            float* dst = conv_ns + (size_t)cf_ch * 3;
            dst[0] = cf_p0;
            dst[1] = cf_p1;
            dst[2] = cf_p2;
        }
    }
    for (int i = tid; i < GDNC_VB * GDNC_S; i += (int)blockDim.x) {
        const int j = i / GDNC_S;
        const int k = i - j * GDNC_S;
        out_state[((size_t)head * (size_t)s + (size_t)(vb0 + j)) * (size_t)s + (size_t)k]
            = Sst[j * GDNC_QP + k];
    }
}

extern "C" __global__ void gdn_qwen4_delta_chunk_tf32(
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    float* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride,
    int use_conv, const float* __restrict__ proj,
    const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ conv_ns, int conv_dim, int conv_k, int proj_is_bf16)
{
    extern __shared__ __align__(16) float gdn_wrap_smem[];
    gdn_qwen4_delta_chunk_body<0>(
        gdn_wrap_smem, qkv, g, beta, state, out_state, out, t, hk, hv, s,
        q_off, k_off, v_off, in_stride, use_conv, proj, conv_w, conv_state,
        conv_ns, conv_dim, conv_k, proj_is_bf16);
}

extern "C" __global__ void gdn_qwen4_delta_chunk_tf32_bf16(
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    float* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride,
    int use_conv, const float* __restrict__ proj,
    const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ conv_ns, int conv_dim, int conv_k, int proj_is_bf16)
{
    extern __shared__ __align__(16) float gdn_wrap_smem[];
    gdn_qwen4_delta_chunk_body<1>(
        gdn_wrap_smem, qkv, g, beta, state, out_state, out, t, hk, hv, s,
        q_off, k_off, v_off, in_stride, use_conv, proj, conv_w, conv_state,
        conv_ns, conv_dim, conv_k, proj_is_bf16);
}

extern "C" __global__ void gdn_qwen4_delta_chunk_tf32_f16(
    const float* __restrict__ qkv,
    const float* __restrict__ g,
    const float* __restrict__ beta,
    const float* __restrict__ state,
    float* __restrict__ out_state,
    float* __restrict__ out,
    int t, int hk, int hv, int s,
    int q_off, int k_off, int v_off, int in_stride,
    int use_conv, const float* __restrict__ proj,
    const float* __restrict__ conv_w, const float* __restrict__ conv_state,
    float* __restrict__ conv_ns, int conv_dim, int conv_k, int proj_is_bf16)
{
    extern __shared__ __align__(16) float gdn_wrap_smem[];
    gdn_qwen4_delta_chunk_body<2>(
        gdn_wrap_smem, qkv, g, beta, state, out_state, out, t, hk, hv, s,
        q_off, k_off, v_off, in_stride, use_conv, proj, conv_w, conv_state,
        conv_ns, conv_dim, conv_k, proj_is_bf16);
}
