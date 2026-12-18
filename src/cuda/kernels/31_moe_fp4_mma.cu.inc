// ── 31_moe_fp4_mma ──
// Групповой prefill-GEMM MoE по банку ModelOpt NVFP4 (nvfp4_rg16) на
// блочно-масштабируемых FP4-инструкциях mma.sync.m16n8k64 (sm_120a/121a).
// Заменяет цепочку cuBLASLtMatmul по экспертам: веса читаются из банка
// [E, rows, row_bytes] (row = [packed k/2][E4M3 scales k/16]) напрямую,
// без тайлового паддинга M до 128 и без раскладки скейлов.
//
// Блок: BM=192 строк × BN=256 выхода, BK=128 по K, 512 потоков (16 варпов).
// Варп: half=warp>>3 (набор из 6 m16-плиток), ng=warp&7 (32 столбца =
// 4 n8-плитки); acc[6][4][4] f32. Двойной буфер стадии (2×39424 = 78848 Б):
//   для каждого буфера As [192][80] packed, Bs [256][80] packed,
//   sAs [192][8] scales, sBs [256][8] scales.
// 80 = 64+16 байт (шаг 20 слов: 20g mod32 даёт 8 различных остатков mod4);
// 8 = 8 байт скейлов (шаг 2 слова: 8 активных lane — 8 разных банков).
// Двойная буферизация cp.async перекрывает загрузку следующей стадии со
// счётом текущей; M-плитка 192 покрывает весь эксперт (≤192 строк на чанк),
// убирая дублирование чтения веса по M-плиткам.
//
// Раскладка фрагментов/скейлов проверена побитно на CPU-эталоне:
//  A (4×u32): a0 row g k=t*8; a1 row g+8; a2 row g k=t*8+32; a3 row g+8.
//  B (2×u32): b0 row n=g k=t*8; b1 row n=g k=t*8+32 (вес — row-major [N,K]).
//  scaleA: t0 -> row g (4 E4M3 блока), t1 -> row g+8; scaleB: t0 -> col g.
// Таблица плиток tiles[4] = {e, row_start, m_valid, 0} готовится на хосте.

#define MF_BM 64
#define MF_BN 256
#define MF_BK 512
#define MF_WSTRIDE (MF_BK / 2 + 16)
#define MF_SSTRIDE (MF_BK / 16 + 4)
#define MF_SMEM_BYTES \
    ((MF_BM * MF_WSTRIDE) + (MF_BN * MF_WSTRIDE) + \
     (MF_BM * MF_SSTRIDE) + (MF_BN * MF_SSTRIDE))

__device__ __forceinline__ void mf_cp16(void* dst, const void* src)
{
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(s), "l"(src));
}

__device__ __forceinline__ void mf_cp4(void* dst, const void* src)
{
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n"
                 :: "r"(s), "l"(src));
}

__device__ __forceinline__ void mf_fp4_mma(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1, unsigned sa, unsigned sb)
{
    unsigned short bid = 0, ta = 0, tb = 0;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, %10, {%11,%12}, %13, {%14,%15};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1),
          "r"(sa), "h"(bid), "h"(ta), "r"(sb), "h"(bid), "h"(tb));
}

#define MF3_BM 192
#define MF3_BN 256
#define MF3_BK 128
#define MF3_WSTRIDE 80
#define MF3_SSTRIDE 8
#define MF3_STAGE_BYTES ((MF3_BM * MF3_WSTRIDE) + (MF3_BN * MF3_WSTRIDE) + (MF3_BM * MF3_SSTRIDE) + (MF3_BN * MF3_SSTRIDE))
#define MF3_SMEM_BYTES (2 * MF3_STAGE_BYTES)

__device__ __forceinline__ void mf3_load_stage(
    unsigned char* As, unsigned char* Bs, unsigned char* sAs, unsigned char* sBs,
    const unsigned char* act_q, const unsigned char* act_s,
    const unsigned char* wbase, int row_start, int m_valid,
    int hk, int bk, int kbyte, int ksbyte, int row_bytes, int tid)
{
    // A packed: 192 строк × 4 чанка 16Б = 768 (512 потоков: 1-2/поток).
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 512;
        if (idx < MF3_BM * 4) {
            const int r = idx >> 2;
            const int c16 = idx & 3;
            unsigned char* dst = As + r * MF3_WSTRIDE + c16 * 16;
            if (r < m_valid) {
                mf_cp16(dst, act_q + (size_t)(row_start + r) * (size_t)hk
                                  + kbyte + c16 * 16);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    // B packed: 256 строк × 4 чанка = 1024 (2/поток).
    #pragma unroll
    for (int it = 0; it < 2; ++it) {
        const int idx = tid + it * 512;
        const int r = idx >> 2;
        const int c16 = idx & 3;
        mf_cp16(Bs + r * MF3_WSTRIDE + c16 * 16,
                wbase + (size_t)r * (size_t)row_bytes + kbyte + c16 * 16);
    }
    // Скейлы A: 384 слова (1/поток, guard).
    if (tid < MF3_BM * 2) {
        const int r = tid >> 1;
        const int cw = tid & 1;
        unsigned char* dst = sAs + r * MF3_SSTRIDE + cw * 4;
        if (r < m_valid) {
            mf_cp4(dst, act_s + (size_t)(row_start + r) * (size_t)bk
                            + ksbyte + cw * 4);
        } else {
            *reinterpret_cast<unsigned*>(dst) = 0u;
        }
    }
    // Скейлы B: 512 слов (1/поток).
    {
        const int r = tid >> 1;
        const int cw = tid & 1;
        mf_cp4(sBs + r * MF3_SSTRIDE + cw * 4,
               wbase + (size_t)r * (size_t)row_bytes + (size_t)hk
                     + ksbyte + cw * 4);
    }
}

template <bool FUSE>
__device__ __forceinline__ void moe_fp4_grouped_gemm_body(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_s,
    const unsigned char* __restrict__ w,
    const float* __restrict__ gs,
    const float* __restrict__ tiles,
    __nv_bfloat16* __restrict__ out,
    int e_count, int rows, int k, int row_bytes, float input_scale,
    const __nv_bfloat16* __restrict__ gate_y,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ s_out,
    float out_scale)
{
    const int tile = blockIdx.y;
    const int n0 = blockIdx.x * MF3_BN;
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
    const int warp = tid >> 5;       // 0..15
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int half = warp >> 3;      // 0/1
    const int ng = warp & 7;         // n-группа 32 столбца (4 n8-плитки)
    const int hk = k >> 1;
    const int bk = k >> 4;
    const unsigned char* wbase =
        w + ((size_t)e * rows + (size_t)n0) * (size_t)row_bytes;

    float acc[6][4][4];
    #pragma unroll
    for (int mi = 0; mi < 6; ++mi)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int c = 0; c < 4; ++c) acc[mi][j][c] = 0.0f;

    auto issue = [&](unsigned char* buf, int k0) {
        unsigned char* As = buf;
        unsigned char* Bs = buf + MF3_BM * MF3_WSTRIDE;
        unsigned char* sAs = Bs + MF3_BN * MF3_WSTRIDE;
        unsigned char* sBs = sAs + MF3_BM * MF3_SSTRIDE;
        mf3_load_stage(As, Bs, sAs, sBs, act_q, act_s, wbase, row_start, m_valid,
                       hk, bk, k0 >> 1, k0 >> 4, row_bytes, tid);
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
        unsigned char* Bs = cur + MF3_BM * MF3_WSTRIDE;
        unsigned char* sAs = Bs + MF3_BN * MF3_WSTRIDE;
        unsigned char* sBs = sAs + MF3_BM * MF3_SSTRIDE;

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

    const float alpha = gs[e] * input_scale;
    if (!FUSE) {
        #pragma unroll
        for (int mi = 0; mi < 6; ++mi) {
            const int mt = (mi < 4) ? (half * 4 + mi)
                                     : (8 + 2 * half + (mi - 4));
            const int mrow_a = mt * 16 + g;
            const int mrow_b = mrow_a + 8;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int col = n0 + (ng * 4 + j) * 8 + t * 2;
                if (mrow_a < m_valid) {
                    __nv_bfloat162 v = __floats2bfloat162_rn(
                        acc[mi][j][0] * alpha, acc[mi][j][1] * alpha);
                    *reinterpret_cast<unsigned*>(
                        out + (size_t)(row_start + mrow_a) * (size_t)rows + col)
                        = *reinterpret_cast<unsigned*>(&v);
                }
                if (mrow_b < m_valid) {
                    __nv_bfloat162 v = __floats2bfloat162_rn(
                        acc[mi][j][2] * alpha, acc[mi][j][3] * alpha);
                    *reinterpret_cast<unsigned*>(
                        out + (size_t)(row_start + mrow_b) * (size_t)rows + col)
                        = *reinterpret_cast<unsigned*>(&v);
                }
            }
        }
    } else {
        // Fused epilogue up-проекции: bf16-up → silu(gate)*up → bf16 →
        // NVFP4 quant (поблочно 16 столбцов, блочный паддинг 16 выровнен
        // внутри 64-столбцовой группы варпа). Точная арифметика совпадает с
        // отдельным lt_silu_quant_rows_bf16_simple_f32.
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
                    const int col0 = n0 + (ng * 4 + j0) * 8 + t * 2;
                    const int col1 = n0 + (ng * 4 + j1) * 8 + t * 2;
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    if (valid) {
                        const __nv_bfloat162 gp0 =
                            *reinterpret_cast<const __nv_bfloat162*>(gate_y + gr + col0);
                        const __nv_bfloat162 gp1 =
                            *reinterpret_cast<const __nv_bfloat162*>(gate_y + gr + col1);
                        const float g0 = __bfloat162float(gp0.x);
                        const float g1 = __bfloat162float(gp0.y);
                        const float g2 = __bfloat162float(gp1.x);
                        const float g3 = __bfloat162float(gp1.y);
                        s0 = __bfloat162float(__float2bfloat16(
                            (g0 / (1.0f + __expf(-g0))) * u0));
                        s1 = __bfloat162float(__float2bfloat16(
                            (g1 / (1.0f + __expf(-g1))) * u1));
                        s2 = __bfloat162float(__float2bfloat16(
                            (g2 / (1.0f + __expf(-g2))) * u2));
                        s3 = __bfloat162float(__float2bfloat16(
                            (g3 / (1.0f + __expf(-g3))) * u3));
                    }
                    float amax = fmaxf(fmaxf(fabsf(s0), fabsf(s1)),
                                       fmaxf(fabsf(s2), fabsf(s3)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
                    amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
                    unsigned char sc = 0;
                    unsigned char b0 = 0, b1 = 0;
                    if (amax > 0.0f) {
                        sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / out_scale);
                        const float sf = lt_e4m3_decode((unsigned)sc);
                        if (sf > 0.0f) {
                            const float inv = 1.0f / (sf * out_scale);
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

extern "C" __global__ __launch_bounds__(512, 1) void moe_fp4_grouped_gemm_bf16(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_s,
    const unsigned char* __restrict__ w,
    const float* __restrict__ gs,
    const float* __restrict__ tiles,
    __nv_bfloat16* __restrict__ out,
    int e_count, int rows, int k, int row_bytes, float input_scale)
{
    moe_fp4_grouped_gemm_body<false>(
        act_q, act_s, w, gs, tiles, out, e_count, rows, k, row_bytes,
        input_scale, (const __nv_bfloat16*)nullptr, (unsigned char*)nullptr,
        (unsigned char*)nullptr, 1.0f);
}

extern "C" __global__ __launch_bounds__(512, 1) void moe_fp4_grouped_gemm_up_silu_bf16(
    const unsigned char* __restrict__ act_q,
    const unsigned char* __restrict__ act_s,
    const unsigned char* __restrict__ w,
    const float* __restrict__ gs,
    const float* __restrict__ tiles,
    const __nv_bfloat16* __restrict__ gate_y,
    unsigned char* __restrict__ q_out,
    unsigned char* __restrict__ s_out,
    int e_count, int rows, int k, int row_bytes,
    float input_scale, float out_scale)
{
    moe_fp4_grouped_gemm_body<true>(
        act_q, act_s, w, gs, tiles, (__nv_bfloat16*)nullptr, e_count, rows,
        k, row_bytes, input_scale, gate_y, q_out, s_out, out_scale);
}

// Сборка квантизованных строк активации в групповом порядке с простой
// построчной раскладкой скейлов (для mma-ядра выше; без тайлов 128×4).
extern "C" __global__ void nvfp4_gather_quant_simple(
    const unsigned char* __restrict__ qsrc,
    const unsigned char* __restrict__ ssrc,
    const float* __restrict__ slots_f,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    int total, int k, int div)
{
    const int p = blockIdx.x;
    if (p >= total) return;
    const int hk = k >> 1;
    const int bk = k >> 4;
    const int slot = (int)slots_f[p];
    const int src = slot / div;
    const unsigned long long* qs =
        reinterpret_cast<const unsigned long long*>(qsrc + (size_t)src * (size_t)hk);
    unsigned long long* qd =
        reinterpret_cast<unsigned long long*>(qout + (size_t)p * (size_t)hk);
    const int nw = hk >> 3;
    for (int i = threadIdx.x; i < nw; i += blockDim.x) qd[i] = qs[i];
    const unsigned char* srow = ssrc + (size_t)src * (size_t)bk;
    unsigned char* drow = sout + (size_t)p * (size_t)bk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) drow[b] = srow[b];
}

// Fused silu(gate)*up → bf16 ─round─→ NVFP4 quant (down-активация) с простой
// построчной раскладкой скейлов. Математика совпадает с tiled-вариантом.
extern "C" __global__ void lt_silu_quant_rows_bf16_simple_f32(
    const __nv_bfloat16* __restrict__ gate,
    const __nv_bfloat16* __restrict__ up,
    unsigned char* __restrict__ qout,
    unsigned char* __restrict__ sout,
    int nrows, int k, float input_scale)
{
    const int row = blockIdx.x;
    if (row >= nrows) return;
    const int bk = k >> 4;
    const int hk = k >> 1;
    const __nv_bfloat16* gr = gate + (size_t)row * (size_t)k;
    const __nv_bfloat16* ur = up + (size_t)row * (size_t)k;
    unsigned char* qr = qout + (size_t)row * (size_t)hk;
    unsigned char* sr = sout + (size_t)row * (size_t)bk;
    for (int b = threadIdx.x; b < bk; b += blockDim.x) {
        float v[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = 16 * b + i;
            const float gv = __bfloat162float(gr[idx]);
            const float uv = __bfloat162float(ur[idx]);
            const float val = (gv / (1.0f + __expf(-gv))) * uv;
            v[i] = __bfloat162float(__float2bfloat16(val));
        }
        float amax = 0.0f;
        #pragma unroll
        for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(v[j]));
        unsigned char sc = 0;
        unsigned long long w8 = 0ull;
        if (amax > 0.0f) {
            sc = lt_e4m3_code((amax * (1.0f / 6.0f)) / input_scale);
            const float sf = lt_e4m3_decode((unsigned)sc);
            if (sf > 0.0f) {
                const float inv = 1.0f / (sf * input_scale);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const unsigned lo = lt_e2m1_code(v[2 * i] * inv);
                    const unsigned hi = lt_e2m1_code(v[2 * i + 1] * inv);
                    w8 |= (unsigned long long)((lo & 0xFu) | ((hi & 0xFu) << 4))
                        << (8 * i);
                }
            }
        }
        sr[b] = sc;
        *reinterpret_cast<unsigned long long*>(qr + 8 * b) = w8;
    }
}
