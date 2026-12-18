__device__ __forceinline__ void hcf2_cp16(void* dst, const void* src)
{
    const unsigned s = (unsigned)__cvta_generic_to_shared(dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                 :: "r"(s), "l"(src));
}

__device__ __forceinline__ void hcf2_mma_bf16_m16n8k16(
    float* c, unsigned a0, unsigned a1, unsigned a2, unsigned a3,
    unsigned b0, unsigned b1)
{
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
extern "C" __global__ void hc_up_mix_fused_m128n64_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * 128;
    const int jg = blockIdx.y * 8;
    if (m0 >= t || lr != 256) return;
    const int width = hc * h;
    extern __shared__ __align__(16) unsigned char hcf2_smem[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(hcf2_smem);   // [128][264]
    __nv_bfloat16* Ws = As + 128 * 264;                               // [64][264] / Ns [128][72]
    __nv_bfloat16* Ns = Ws;
    for (int i = tid; i < 128 * 64; i += 512) {
        const int r = i >> 6;
        const int c4 = (i & 63) << 2;
        const int gr = m0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < t) v = *reinterpret_cast<const float4*>(ds + (size_t)gr * (size_t)lr + c4);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u; u.x = *reinterpret_cast<unsigned*>(&h0); u.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(As + r * 264 + c4) = u;
    }
    __syncthreads();
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int mg = warp >> 1;   // 0..7
    const int ng = warp & 1;    // 0..1
    const int ra_local = mg * 16 + cr;
    const int ra_glob = m0 + ra_local;
    const int rb_glob = ra_glob + 8;
    for (int sub = 0; sub < 8; ++sub) {
        const int jt = (jg + sub) * 64;
        if (jt >= h) break;
    float mix_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) mix_acc[i] = 0.0f;
    for (int c = 0; c < hc; ++c) {
        for (int i = tid; i < 64 * 32; i += 512) {
            const int wr = i >> 5;
            const int k8 = (i & 31) << 3;
            hcf2_cp16(Ws + wr * 264 + k8,
                      w + (size_t)(c * h + jt + wr) * 256 + k8);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        float acc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 256; ks += 16) {
            const int kc = ks + cc;
            const unsigned* ar0 = reinterpret_cast<const unsigned*>(As + ra_local * 264 + kc);
            const unsigned* ar1 = reinterpret_cast<const unsigned*>(As + (ra_local + 8) * 264 + kc);
            const unsigned a0 = ar0[0], a2 = ar0[4];
            const unsigned a1 = ar1[0], a3 = ar1[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int wr = ng * 32 + nt * 8 + cr;
                const unsigned* br = reinterpret_cast<const unsigned*>(Ws + wr * 264 + kc);
                hcf2_mma_bf16_m16n8k16(&acc[nt * 4], a0, a1, a2, a3, br[0], br[4]);
            }
        }
        __syncthreads();
        // N tile [128 rows][64 cols] for this c into Ws buffer (row stride 72)
        for (int i = tid; i < 128 * 8; i += 512) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const int gr = m0 + r;
            if (gr < t) {
                hcf2_cp16(Ns + r * 72 + c8,
                          normed + (size_t)gr * (size_t)width
                                 + (size_t)(c * h + jt + c8));
            } else {
                *reinterpret_cast<uint4*>(Ns + r * 72 + c8) = make_uint4(0, 0, 0, 0);
            }
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j = ng * 32 + nt * 8 + cc;
            if (ra_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(Ns + ra_local * 72 + j);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 0]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 1]));
                mix_acc[nt * 4 + 0] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 1] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
            if (rb_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(Ns + (ra_local + 8) * 72 + j);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 2]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 3]));
                mix_acc[nt * 4 + 2] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 3] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
        }
        __syncthreads();
    }
    const float inv = 1.0f / (float)hc;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int j = jt + ng * 32 + nt * 8 + cc;
        if (ra_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(mix_acc[nt * 4 + 0] * inv, mix_acc[nt * 4 + 1] * inv);
            *reinterpret_cast<__nv_bfloat162*>(mixed + (size_t)ra_glob * (size_t)h + j) = o;
        }
        if (rb_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(mix_acc[nt * 4 + 2] * inv, mix_acc[nt * 4 + 3] * inv);
            *reinterpret_cast<__nv_bfloat162*>(mixed + (size_t)rb_glob * (size_t)h + j) = o;
        }
    }
    }
}


extern "C" __global__ void hc_up_mix_fused_m128n64_fromx_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ inv_rms,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr)
{
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = blockIdx.x * 128;
    const int jg = blockIdx.y * 8;
    if (m0 >= t || lr != 256) return;
    const int width = hc * h;
    extern __shared__ __align__(16) unsigned char hcf2_smem[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(hcf2_smem);   // [128][264]
    __nv_bfloat16* Ws = As + 128 * 264;                               // [64][264] / Ns [128][72]
    __nv_bfloat16* Ns = Ws;
    for (int i = tid; i < 128 * 64; i += 512) {
        const int r = i >> 6;
        const int c4 = (i & 63) << 2;
        const int gr = m0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < t) v = *reinterpret_cast<const float4*>(ds + (size_t)gr * (size_t)lr + c4);
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u; u.x = *reinterpret_cast<unsigned*>(&h0); u.y = *reinterpret_cast<unsigned*>(&h1);
        *reinterpret_cast<uint2*>(As + r * 264 + c4) = u;
    }
    __syncthreads();
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int mg = warp >> 1;   // 0..7
    const int ng = warp & 1;    // 0..1
    const int ra_local = mg * 16 + cr;
    const int ra_glob = m0 + ra_local;
    const int rb_glob = ra_glob + 8;
    for (int sub = 0; sub < 8; ++sub) {
        const int jt = (jg + sub) * 64;
        if (jt >= h) break;
    float mix_acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) mix_acc[i] = 0.0f;
    for (int c = 0; c < hc; ++c) {
        for (int i = tid; i < 64 * 32; i += 512) {
            const int wr = i >> 5;
            const int k8 = (i & 31) << 3;
            hcf2_cp16(Ws + wr * 264 + k8,
                      w + (size_t)(c * h + jt + wr) * 256 + k8);
        }
        asm volatile("cp.async.commit_group;\n");
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        float acc[16];
        #pragma unroll
        for (int i = 0; i < 16; ++i) acc[i] = 0.0f;
        #pragma unroll
        for (int ks = 0; ks < 256; ks += 16) {
            const int kc = ks + cc;
            const unsigned* ar0 = reinterpret_cast<const unsigned*>(As + ra_local * 264 + kc);
            const unsigned* ar1 = reinterpret_cast<const unsigned*>(As + (ra_local + 8) * 264 + kc);
            const unsigned a0 = ar0[0], a2 = ar0[4];
            const unsigned a1 = ar1[0], a3 = ar1[4];
            #pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int wr = ng * 32 + nt * 8 + cr;
                const unsigned* br = reinterpret_cast<const unsigned*>(Ws + wr * 264 + kc);
                hcf2_mma_bf16_m16n8k16(&acc[nt * 4], a0, a1, a2, a3, br[0], br[4]);
            }
        }
        __syncthreads();
        // N tile [128 rows][64 cols] for this c into Ws buffer (row stride 72)
        for (int i = tid; i < 128 * 8; i += 512) {
            const int r = i >> 3;
            const int c8 = (i & 7) << 3;
            const int gr = m0 + r;
            if (gr < t) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + (size_t)gr * (size_t)width
                      + (size_t)(c * h + jt + c8));
                const __nv_bfloat16* xh =
                    reinterpret_cast<const __nv_bfloat16*>(&xv);
                const float invr = inv_rms[(size_t)gr * (size_t)hc + (size_t)c];
                const float4 w0 = *reinterpret_cast<const float4*>(
                    norm_w + (size_t)(c * h + jt + c8));
                const float4 w1 = *reinterpret_cast<const float4*>(
                    norm_w + (size_t)(c * h + jt + c8 + 4));
                __nv_bfloat162 h0 = __floats2bfloat162_rn(
                    __bfloat162float(xh[0]) * invr * (1.0f + w0.x),
                    __bfloat162float(xh[1]) * invr * (1.0f + w0.y));
                __nv_bfloat162 h1 = __floats2bfloat162_rn(
                    __bfloat162float(xh[2]) * invr * (1.0f + w0.z),
                    __bfloat162float(xh[3]) * invr * (1.0f + w0.w));
                __nv_bfloat162 h2 = __floats2bfloat162_rn(
                    __bfloat162float(xh[4]) * invr * (1.0f + w1.x),
                    __bfloat162float(xh[5]) * invr * (1.0f + w1.y));
                __nv_bfloat162 h3 = __floats2bfloat162_rn(
                    __bfloat162float(xh[6]) * invr * (1.0f + w1.z),
                    __bfloat162float(xh[7]) * invr * (1.0f + w1.w));
                uint4 nv;
                nv.x = *reinterpret_cast<unsigned*>(&h0);
                nv.y = *reinterpret_cast<unsigned*>(&h1);
                nv.z = *reinterpret_cast<unsigned*>(&h2);
                nv.w = *reinterpret_cast<unsigned*>(&h3);
                *reinterpret_cast<uint4*>(Ns + r * 72 + c8) = nv;
            } else {
                *reinterpret_cast<uint4*>(Ns + r * 72 + c8) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int j = ng * 32 + nt * 8 + cc;
            if (ra_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(Ns + ra_local * 72 + j);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 0]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 1]));
                mix_acc[nt * 4 + 0] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 1] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
            if (rb_glob < t) {
                const unsigned nv = *reinterpret_cast<const unsigned*>(Ns + (ra_local + 8) * 72 + j);
                const __nv_bfloat16* nh = reinterpret_cast<const __nv_bfloat16*>(&nv);
                float u0 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 2]));
                float u1 = __bfloat162float(__float2bfloat16_rn(acc[nt * 4 + 3]));
                mix_acc[nt * 4 + 2] += (1.0f / (1.0f + __expf(-u0))) * __bfloat162float(nh[0]);
                mix_acc[nt * 4 + 3] += (1.0f / (1.0f + __expf(-u1))) * __bfloat162float(nh[1]);
            }
        }
        __syncthreads();
    }
    const float inv = 1.0f / (float)hc;
    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        const int j = jt + ng * 32 + nt * 8 + cc;
        if (ra_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(mix_acc[nt * 4 + 0] * inv, mix_acc[nt * 4 + 1] * inv);
            *reinterpret_cast<__nv_bfloat162*>(mixed + (size_t)ra_glob * (size_t)h + j) = o;
        }
        if (rb_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(mix_acc[nt * 4 + 2] * inv, mix_acc[nt * 4 + 3] * inv);
            *reinterpret_cast<__nv_bfloat162*>(mixed + (size_t)rb_glob * (size_t)h + j) = o;
        }
    }
    }
}


// HC down-проекция из (x, inv_rms, norm_w) без материализации normed:
// ds[t,256] = scale_silu_scale( normed(x)·w_down^T ), normed восстанавливается
// побитно как в inject (bf16(x*inv*(1+norm_w))). Tile M=64,N=256,K=8192,
// BK=64, 512 потоков (16 варпов = 4 m16 × 4 n64), shared 46080 Б.
extern "C" __global__ __launch_bounds__(512, 1)
void hc_down_fromx_bf16_f32(
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ inv_rms,
    const float* __restrict__ norm_w,
    const __nv_bfloat16* __restrict__ w,
    float* __restrict__ ds,
    int t, int h, int hc, int lr, float scale)
{
    const int tid = (int)threadIdx.x;
    const int m0 = (int)blockIdx.x * 64;
    const int width = hc * h;
    extern __shared__ __align__(16) unsigned char hcd_sm[];
    __nv_bfloat16* As = reinterpret_cast<__nv_bfloat16*>(hcd_sm);
    __nv_bfloat16* Bs = As + 64 * 72;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int ral = wm * 16 + cr;
    const int rbl = ral + 8;
    float acc[32];
    #pragma unroll
    for (int i = 0; i < 32; ++i) acc[i] = 0.0f;
    for (int k0 = 0; k0 < width; k0 += 64) {
        // B [256][64] bf16
        #pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 512;
            const int r = idx >> 3;
            const int c8 = (idx & 7) << 3;
            hcf2_cp16(Bs + r * 72 + c8,
                      w + (size_t)r * (size_t)width + (size_t)k0 + c8);
        }
        asm volatile("cp.async.commit_group;\n");
        // A [64][64] bf16 из x*inv*(1+norm_w) (побитно как inject)
        {
            const int r = tid >> 3;
            const int c8 = (tid & 7) << 3;
            const int gr = m0 + r;
            uint4 ov = make_uint4(0, 0, 0, 0);
            if (gr < t) {
                const uint4 xv = *reinterpret_cast<const uint4*>(
                    x + (size_t)gr * (size_t)width + (size_t)k0 + c8);
                const __nv_bfloat16* xh =
                    reinterpret_cast<const __nv_bfloat16*>(&xv);
                const int c = k0 / h;
                const float invr = inv_rms[(size_t)gr * (size_t)hc + (size_t)c];
                const float4 w0 = *reinterpret_cast<const float4*>(
                    norm_w + (size_t)k0 + c8);
                const float4 w1 = *reinterpret_cast<const float4*>(
                    norm_w + (size_t)k0 + c8 + 4);
                __nv_bfloat162 h0 = __floats2bfloat162_rn(
                    __bfloat162float(xh[0]) * invr * (1.0f + w0.x),
                    __bfloat162float(xh[1]) * invr * (1.0f + w0.y));
                __nv_bfloat162 h1 = __floats2bfloat162_rn(
                    __bfloat162float(xh[2]) * invr * (1.0f + w0.z),
                    __bfloat162float(xh[3]) * invr * (1.0f + w0.w));
                __nv_bfloat162 h2 = __floats2bfloat162_rn(
                    __bfloat162float(xh[4]) * invr * (1.0f + w1.x),
                    __bfloat162float(xh[5]) * invr * (1.0f + w1.y));
                __nv_bfloat162 h3 = __floats2bfloat162_rn(
                    __bfloat162float(xh[6]) * invr * (1.0f + w1.z),
                    __bfloat162float(xh[7]) * invr * (1.0f + w1.w));
                ov.x = *reinterpret_cast<unsigned*>(&h0);
                ov.y = *reinterpret_cast<unsigned*>(&h1);
                ov.z = *reinterpret_cast<unsigned*>(&h2);
                ov.w = *reinterpret_cast<unsigned*>(&h3);
            }
            *reinterpret_cast<uint4*>(As + r * 72 + c8) = ov;
        }
        asm volatile("cp.async.wait_group 0;\n");
        __syncthreads();
        #pragma unroll
        for (int ks = 0; ks < 64; ks += 16) {
            const int kc = ks + cc;
            const unsigned* ar0 = reinterpret_cast<const unsigned*>(
                As + ral * 72 + kc);
            const unsigned* ar1 = reinterpret_cast<const unsigned*>(
                As + rbl * 72 + kc);
            const unsigned a0 = ar0[0], a2 = ar0[4];
            const unsigned a1 = ar1[0], a3 = ar1[4];
            #pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                const int nrow = wn * 64 + nt * 8 + cr;
                const unsigned* br = reinterpret_cast<const unsigned*>(
                    Bs + nrow * 72 + kc);
                hcf2_mma_bf16_m16n8k16(&acc[nt * 4], a0, a1, a2, a3,
                                       br[0], br[4]);
            }
        }
        __syncthreads();
    }
    const int ra = m0 + ral;
    const int rb = m0 + rbl;
    #pragma unroll
    for (int nt = 0; nt < 8; ++nt) {
        const int col = wn * 64 + nt * 8 + cc;
        if (ra < t) {
            const float v0 = acc[nt * 4 + 0] * scale;
            const float v1 = acc[nt * 4 + 1] * scale;
            float* out = ds + (size_t)ra * (size_t)lr + col;
            out[0] = v0 / (1.0f + expf(-v0));
            out[1] = v1 / (1.0f + expf(-v1));
        }
        if (rb < t) {
            const float v2 = acc[nt * 4 + 2] * scale;
            const float v3 = acc[nt * 4 + 3] * scale;
            float* out = ds + (size_t)rb * (size_t)lr + col;
            out[0] = v2 / (1.0f + expf(-v2));
            out[1] = v3 / (1.0f + expf(-v3));
        }
    }
}


// HC up-mix из (ds, x, inv_rms, norm_w) с тайлом M=64, N=32 и 512 потоками
// (16 варпов: 4 m16 × 4 n8). Shared 50 688 Б → 2 блока/SM (32 варпа/SM),
// что скрывает латентность глобальных загрузок. Численно бит-в-бит с
// hc_up_mix_fused_m128n64_fromx_bf16_f32 (тот же порядок K и c).
extern "C" __global__ __launch_bounds__(512, 2)
void hc_up_mix_fused_m64n32_fromx_bf16_f32(
    const float* __restrict__ ds,
    const __nv_bfloat16* __restrict__ w,
    const __nv_bfloat16* __restrict__ x,
    const float* __restrict__ inv_rms,
    const float* __restrict__ norm_w,
    __nv_bfloat16* __restrict__ mixed,
    int t, int h, int hc, int lr)
{
    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int m0 = (int)blockIdx.x * 64;
    if (m0 >= t || lr != 256) return;
    const int width = hc * h;
    extern __shared__ __align__(16) unsigned char hcm64_sm[];
    // Layout без padding: 64×256 + 32×256 bf16 = 49 152 Б (+1 КиБ
    // reserved) → 2 блока/SM. Банк-конфликты сняты XOR-свайзлом слов
    // (сдвиг на (row&7)<<2 слов = 4 банка на строку).
    unsigned* Asu = reinterpret_cast<unsigned*>(hcm64_sm);          // [64][128] u32
    unsigned* Wsu = Asu + 64 * 128;                                 // [32][128] u32
    for (int i = tid; i < 64 * 64; i += 512) {
        const int r = i >> 6;
        const int c4 = (i & 63) << 2;
        const int gr = m0 + r;
        float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
        if (gr < t) {
            v = *reinterpret_cast<const float4*>(
                ds + (size_t)gr * (size_t)lr + c4);
        }
        __nv_bfloat162 h0 = __floats2bfloat162_rn(v.x, v.y);
        __nv_bfloat162 h1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 u; u.x = *reinterpret_cast<unsigned*>(&h0);
        u.y = *reinterpret_cast<unsigned*>(&h1);
        const int cw = c4 >> 1;
        *reinterpret_cast<uint2*>(Asu + r * 128 + (cw ^ ((r & 7) << 2))) = u;
    }
    __syncthreads();
    const int cr = lane >> 2;
    const int cc = (lane & 3) * 2;
    const int wm = warp >> 2;
    const int wn = warp & 3;
    const int ra_local = wm * 16 + cr;
    const int rb_local = ra_local + 8;
    const int ra_glob = m0 + ra_local;
    const int rb_glob = m0 + rb_local;
    const int jloc = wn * 8 + cc;
    const int jbase = (int)blockIdx.y * 512;
    for (int sub = 0; sub < 16; ++sub) {
        const int jt = jbase + sub * 32;
        if (jt >= h) break;
        float mix_acc[4] = {0.f, 0.f, 0.f, 0.f};
        for (int c = 0; c < hc; ++c) {
            for (int i = tid; i < 32 * 32; i += 512) {
                const int wr = i >> 5;
                const int k8 = (i & 31) << 3;
                const int cw = k8 >> 1;
                hcf2_cp16(Wsu + wr * 128 + (cw ^ ((wr & 7) << 2)),
                          w + (size_t)(c * h + jt + wr) * 256 + k8);
            }
            asm volatile("cp.async.commit_group;\n");
            asm volatile("cp.async.wait_group 0;\n");
            __syncthreads();
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            #pragma unroll
            for (int ks = 0; ks < 256; ks += 16) {
                const int kcw = (ks >> 1) + (lane & 3);
                const int swa = (ra_local & 7) << 2;
                const unsigned a0 = Asu[ra_local * 128 + (kcw ^ swa)];
                const unsigned a2 = Asu[ra_local * 128 + ((kcw + 4) ^ swa)];
                const unsigned a1 = Asu[rb_local * 128 + (kcw ^ swa)];
                const unsigned a3 = Asu[rb_local * 128 + ((kcw + 4) ^ swa)];
                const int brow = wn * 8 + cr;
                const int swb = (brow & 7) << 2;
                const unsigned b0 = Wsu[brow * 128 + (kcw ^ swb)];
                const unsigned b1 = Wsu[brow * 128 + ((kcw + 4) ^ swb)];
                hcf2_mma_bf16_m16n8k16(&acc[0], a0, a1, a2, a3, b0, b1);
            }
            __syncthreads();
            const int j = jt + jloc;
            const float2 w0 = *reinterpret_cast<const float2*>(
                norm_w + (size_t)(c * h + j));
            const float w0x = 1.0f + w0.x;
            const float w0y = 1.0f + w0.y;
            const float invra = (ra_glob < t)
                ? inv_rms[(size_t)ra_glob * (size_t)hc + (size_t)c] : 0.0f;
            const float invrb = (rb_glob < t)
                ? inv_rms[(size_t)rb_glob * (size_t)hc + (size_t)c] : 0.0f;
            if (ra_glob < t) {
                const unsigned xv = *reinterpret_cast<const unsigned*>(
                    x + (size_t)ra_glob * (size_t)width
                      + (size_t)(c * h + j));
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
                const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                    __bfloat162float(xh[0]) * invra * w0x,
                    __bfloat162float(xh[1]) * invra * w0y);
                const float n0 = __bfloat162float(h0.x);
                const float n1 = __bfloat162float(h0.y);
                const float u0 = __bfloat162float(__float2bfloat16_rn(acc[0]));
                const float u1 = __bfloat162float(__float2bfloat16_rn(acc[1]));
                mix_acc[0] += (1.0f / (1.0f + __expf(-u0))) * n0;
                mix_acc[1] += (1.0f / (1.0f + __expf(-u1))) * n1;
            }
            if (rb_glob < t) {
                const unsigned xv = *reinterpret_cast<const unsigned*>(
                    x + (size_t)rb_glob * (size_t)width
                      + (size_t)(c * h + j));
                const __nv_bfloat16* xh = reinterpret_cast<const __nv_bfloat16*>(&xv);
                const __nv_bfloat162 h0 = __floats2bfloat162_rn(
                    __bfloat162float(xh[0]) * invrb * w0x,
                    __bfloat162float(xh[1]) * invrb * w0y);
                const float n0 = __bfloat162float(h0.x);
                const float n1 = __bfloat162float(h0.y);
                const float u0 = __bfloat162float(__float2bfloat16_rn(acc[2]));
                const float u1 = __bfloat162float(__float2bfloat16_rn(acc[3]));
                mix_acc[2] += (1.0f / (1.0f + __expf(-u0))) * n0;
                mix_acc[3] += (1.0f / (1.0f + __expf(-u1))) * n1;
            }
        }
        const float inv = 1.0f / (float)hc;
        const int j = jt + jloc;
        if (ra_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(
                mix_acc[0] * inv, mix_acc[1] * inv);
            *reinterpret_cast<__nv_bfloat162*>(
                mixed + (size_t)ra_glob * (size_t)h + j) = o;
        }
        if (rb_glob < t) {
            __nv_bfloat162 o = __floats2bfloat162_rn(
                mix_acc[2] * inv, mix_acc[3] * inv);
            *reinterpret_cast<__nv_bfloat162*>(
                mixed + (size_t)rb_glob * (size_t)h + j) = o;
        }
    }
}


