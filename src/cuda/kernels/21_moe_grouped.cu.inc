// Групповой prefill-GEMM MoE по банку ModelOpt NVFP4 (nvfp4_rg16):
// для каждого эксперта e слоты slots[offs[e]..offs[e+1]) (slot = строка входа/
// выхода; входная строка = slot/div: для gate/up div=top_k → токен slot/top_k,
// для down div=1 → свой слот-вход). Тайл 64 слотов × 128 выходов, BK=32;
// 128 потоков (tx=0..15 по N, ty=0..7 по M), поток считает 8×8=64 выхода:
// 4 FMA на shared-загрузку (против 2 у 4×4) и layout shared [row][BK+1]
// (без банк-конфликтов, в отличие от прежнего [BK][row] с 32-way store).
#define MOG_BM 64
#define MOG_BN 128
#define MOG_BK 32
#define MOG_PAD 33

extern "C" __global__ void moe_grouped_gemm_nvfp4_rg16_f32(
    const float* __restrict__ a,          // [m_in, k]
    const unsigned char* __restrict__ w,  // bank [E, rows, row_bytes]
    const float* __restrict__ gs,         // [E] per-expert global scales
    const float* __restrict__ offs_f,     // [E+1] целые как f32
    const float* __restrict__ slots_f,    // [total] id слотов по группам
    float* __restrict__ c,                // [total, rows]
    int e_count, int rows, int k, int row_bytes, int div, int max_tiles)
{
    const int e = blockIdx.y;
    if (e >= e_count) return;
    const int n0 = blockIdx.x * MOG_BN;
    const int m_tile = blockIdx.z;
    const int start = (int)offs_f[e];
    const int end = (int)offs_f[e + 1];
    const int n_e = end - start;
    const int m0 = m_tile * MOG_BM;
    if (m0 >= n_e) return;
    const int nvalid = (n_e - m0 < MOG_BM) ? (n_e - m0) : MOG_BM;
    __shared__ float As[MOG_BM][MOG_PAD];
    __shared__ float Ws[MOG_BN][MOG_PAD];
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    float acc[8][8];
    #pragma unroll
    for (int i = 0; i < 8; ++i)
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[i][j] = 0.0f;
    const float g = gs[e];
    for (int k0 = 0; k0 < k; k0 += MOG_BK) {
        for (int idx = threadIdx.x; idx < MOG_BM * MOG_BK; idx += blockDim.x) {
            const int r = idx / MOG_BK;
            const int j = idx - r * MOG_BK;
            float v = 0.0f;
            if (r < nvalid) {
                const int slot = (int)__ldg(slots_f + start + m0 + r);
                const int src_row = slot / div;
                v = __ldg(a + (size_t)src_row * k + k0 + j);
            }
            As[r][j] = v;
        }
        for (int idx = threadIdx.x; idx < MOG_BN * 2; idx += blockDim.x) {
            const int r = idx >> 1;
            const int blk = idx & 1;
            const int gn = n0 + r;
            if (gn < rows) {
                const unsigned char* base =
                    w + ((size_t)e * rows + gn) * (size_t)row_bytes;
                const unsigned char* sp = base + (size_t)(k >> 1);
                const int b = (k0 >> 4) + blk;
                const unsigned char* wp = base + 8 * b;
                const unsigned int wlo =
                    __ldg(reinterpret_cast<const unsigned int*>(wp));
                const unsigned int whi =
                    __ldg(reinterpret_cast<const unsigned int*>(wp + 4));
                const unsigned long long w8 =
                    (unsigned long long)wlo | ((unsigned long long)whi << 32);
                const float s = fp8_e4m3_to_f32((unsigned int)sp[b]) * g;
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned int byte = (unsigned int)(w8 >> (8 * j));
                    Ws[r][blk * 16 + 2 * j] = e2m1_to_f32(byte & 0xF) * s;
                    Ws[r][blk * 16 + 2 * j + 1] = e2m1_to_f32(byte >> 4) * s;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) Ws[r][blk * 16 + j] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < MOG_BK; ++kk) {
            float av[8], bv[8];
            #pragma unroll
            for (int i = 0; i < 8; ++i) av[i] = As[ty + i * 8][kk];
            #pragma unroll
            for (int j = 0; j < 8; ++j) bv[j] = Ws[tx + j * 16][kk];
            #pragma unroll
            for (int i = 0; i < 8; ++i)
                #pragma unroll
                for (int j = 0; j < 8; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int r = ty + i * 8;
        if (r >= nvalid) continue;
        const int slot = (int)slots_f[start + m0 + r];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int gn = n0 + tx + j * 16;
            if (gn < rows) c[(size_t)slot * rows + gn] = acc[i][j];
        }
    }
}

// Взвешенная сумма слотов экспертов обратно в строки токенов:
// out[tok, col] = Σ_k wts[tok, k] · y[(tok·top_k + k), col].
extern "C" __global__ void moe_slots_combine_f32(
    const float* __restrict__ y,
    const float* __restrict__ wts,
    float* __restrict__ out,
    int t, int top_k, int h)
{
    const size_t total = (size_t)t * h;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / h);
    const int col = (int)(idx - (size_t)tok * h);
    const float* yb = y + (size_t)tok * top_k * h;
    const float* wb = wts + (size_t)tok * top_k;
    float s = 0.0f;
    for (int k = 0; k < top_k; ++k) s += wb[k] * yb[(size_t)k * h + col];
    out[idx] = s;
}

// Батчевый слот-GEMV (малое t: верификация спека/декод): один запуск на
// все t токенов, сетка (rows, t), варп на слот-эксперта. Веса читаются те же
// (дубли экспертов между токенами не дедуплицируются), но уходят серийные
// запуски и растёт заполнение GPU.
extern "C" __global__ void moe_experts_mv_slots_batch_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    const float* __restrict__ gs,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int top)
{
    const int row = blockIdx.x;
    const int tok = blockIdx.y;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (warp >= top) return;
    const int e = (int)ids[tok * top + warp];
    const size_t expert_bytes = (size_t)rows * (size_t)row_bytes;
    const unsigned char* base =
        w + (size_t)e * expert_bytes + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = base + (size_t)(k >> 1);
    const float* xs = x + (size_t)tok * (size_t)k;
    const float g = gs[e];
    const int nb = k >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < nb; b += 64) {
        a0 += nvfp4_rg16_block(base, sp, xs, b, g);
        const int b2 = b + 32;
        if (b2 < nb) a1 += nvfp4_rg16_block(base, sp, xs, b2, g);
    }
    float acc = a0 + a1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) {
        y[((size_t)tok * top + warp) * rows + row] = acc;
    }
}

// Батчевый multi-x слот-GEMV (down-проекция): вход строки = слот; блок
// обрабатывает 8 слотов, сетка (rows, ceil(slots/8)).
extern "C" __global__ void moe_experts_mv_slots_multi_batch_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    const float* __restrict__ gs,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int slots)
{
    const int row = blockIdx.x;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int s = blockIdx.y * 8 + warp;
    if (s >= slots) return;
    const int e = (int)ids[s];
    const size_t expert_bytes = (size_t)rows * (size_t)row_bytes;
    const unsigned char* base =
        w + (size_t)e * expert_bytes + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = base + (size_t)(k >> 1);
    const float* xs = x + (size_t)s * (size_t)k;
    const float g = gs[e];
    const int nb = k >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < nb; b += 64) {
        a0 += nvfp4_rg16_block(base, sp, xs, b, g);
        const int b2 = b + 32;
        if (b2 < nb) a1 += nvfp4_rg16_block(base, sp, xs, b2, g);
    }
    float acc = a0 + a1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[(size_t)s * rows + row] = acc;
}

// Shared-expert gate Qwen4: out[tt] = sdown[tt]·sigmoid(x[tt]·gate_w).
// Один блок на токен; gate_w — bf16-строка [h].
extern "C" __global__ void moe_shared_scale_bf16_f32(
    const float* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ sdown,
    float* __restrict__ out,
    int t, int h)
{
    __shared__ float sh[256];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const float* xr = x + (size_t)tt * (size_t)h;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        acc += xr[i] * __bfloat162float(gate_w[i]);
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    const float scale = 1.0f / (1.0f + expf(-sh[0]));
    const float* sr = sdown + (size_t)tt * (size_t)h;
    float* orow = out + (size_t)tt * (size_t)h;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        orow[i] = sr[i] * scale;
    }
}

// То же со входом bf16 x (HC mixed отдаётся в bf16).
extern "C" __global__ void moe_shared_scale_bf16x_f32(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ gate_w,
    const float* __restrict__ sdown,
    float* __restrict__ out,
    int t, int h)
{
    __shared__ float sh[256];
    const int tt = blockIdx.x;
    if (tt >= t) return;
    const __nv_bfloat16* xr = x + (size_t)tt * (size_t)h;
    float acc = 0.0f;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        acc += __bfloat162float(xr[i]) * __bfloat162float(gate_w[i]);
    }
    sh[threadIdx.x] = acc;
    __syncthreads();
    for (int off = blockDim.x / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) sh[threadIdx.x] += sh[threadIdx.x + off];
        __syncthreads();
    }
    const float scale = 1.0f / (1.0f + expf(-sh[0]));
    const float* sr = sdown + (size_t)tt * (size_t)h;
    float* orow = out + (size_t)tt * (size_t)h;
    for (int i = threadIdx.x; i < h; i += blockDim.x) {
        orow[i] = sr[i] * scale;
    }
}

// Combine слотов MoE + прибавление shared-эксперта одним ядром.
extern "C" __global__ void moe_slots_combine_add_f32(
    const float* __restrict__ y,
    const float* __restrict__ wts,
    const float* __restrict__ shared,
    float* __restrict__ out,
    int t, int top_k, int h)
{
    const size_t total = (size_t)t * (size_t)h;
    const size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    const int tok = (int)(idx / (size_t)h);
    const int col = (int)(idx - (size_t)tok * (size_t)h);
    const float* yb = y + (size_t)tok * (size_t)top_k * (size_t)h;
    const float* wb = wts + (size_t)tok * (size_t)top_k;
    float s = shared[idx];
    for (int k = 0; k < top_k; ++k) s += wb[k] * yb[(size_t)k * (size_t)h + (size_t)col];
    out[idx] = s;
}

// Группировка слотов MoE по активным экспертам на устройстве (без D2H):
// ids [total] f32 (tok*top+k), active_e/active_offs [E+1]/[total+1]?,
// active_cnt [1] f32, slots [total] f32 — исходные slot-id по группам.
extern "C" __global__ void moe_group_active_slots_f32(
    const float* __restrict__ ids,
    float* __restrict__ active_e,
    float* __restrict__ active_offs,
    float* __restrict__ active_cnt,
    float* __restrict__ slots,
    int total, int e_count)
{
    __shared__ int counts[256];
    __shared__ int cur[256];
    const int tid = threadIdx.x;
    for (int e = tid; e < e_count; e += blockDim.x) counts[e] = 0;
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        const int e = (int)ids[i];
        if (e >= 0 && e < e_count) atomicAdd(&counts[e], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int nact = 0;
        int pos = 0;
        for (int e = 0; e < e_count; ++e) {
            const int c = counts[e];
            cur[e] = pos;
            if (c > 0) {
                active_e[nact] = (float)e;
                active_offs[nact] = (float)pos;
                ++nact;
                pos += c;
            }
        }
        active_offs[nact] = (float)pos;
        active_cnt[0] = (float)nact;
    }
    __syncthreads();
    for (int i = tid; i < total; i += blockDim.x) {
        const int e = (int)ids[i];
        if (e >= 0 && e < e_count) {
            const int p = atomicAdd(&cur[e], 1);
            slots[p] = (float)i;
        }
    }
}

// Small-t grouped MoE (spec t=2..8): активный эксперт e — один блок-сетка
// по строкам; варп на строку читает строку веса ОДИН раз и считает
// скалярные произведения со всеми слотами эксперта (n_e ≤ 8).
// x — [t,k] при div=top (gate/up) или [total,k] при div=1 (down).
extern "C" __global__ void moe_experts_mv_nvfp4_grouped_small_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ gs,
    const float* __restrict__ active_e,
    const float* __restrict__ active_offs,
    const float* __restrict__ active_cnt,
    const float* __restrict__ slots,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int div, int max_active, int rpw)
{
    __shared__ int sslot[8];
    __shared__ int stok[8];
    const int a = (int)blockIdx.y;
    if (a >= max_active || a >= (int)active_cnt[0]) return;
    const int e = (int)active_e[a];
    const int start = (int)active_offs[a];
    const int ns = (int)active_offs[a + 1] - start;
    if (ns <= 0) return;
    const int cap = (ns < 8) ? ns : 8;
    if ((int)threadIdx.x < 8) {
        const int sl = ((int)threadIdx.x < cap) ? (int)slots[start + threadIdx.x] : 0;
        sslot[threadIdx.x] = sl;
        stok[threadIdx.x] = sl / div;
    }
    __syncthreads();
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int warps = blockDim.x >> 5;
    const unsigned long long expert_bytes = (unsigned long long)rows * (unsigned long long)row_bytes;
    const float g = gs[e];
    const int nb = k >> 4;
    const int row_base = ((int)blockIdx.x * warps + warp) * rpw;
    for (int rr = 0; rr < rpw; ++rr) {
        const int row = row_base + rr;
        if (row >= rows) break;
        const unsigned char* base =
            w + (unsigned long long)e * expert_bytes + (unsigned long long)row * (unsigned long long)row_bytes;
        const unsigned char* sp = base + (size_t)(k >> 1);
        float acc[8];
        #pragma unroll
        for (int j = 0; j < 8; ++j) acc[j] = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const unsigned long long w8 =
                *reinterpret_cast<const unsigned long long*>(base + (size_t)b * 8);
            const float sc = fp8_e4m3_to_f32((unsigned int)sp[b]) * g;
            float wf[16];
            e2m1x16_to_f32_scaled(w8, sc, wf);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (j < cap) {
                    const int tok = stok[j];
                    const float* xb = x + (size_t)tok * (size_t)k + (size_t)b * 16;
                    const float4 x0 = *reinterpret_cast<const float4*>(xb);
                    const float4 x1 = *reinterpret_cast<const float4*>(xb + 4);
                    const float4 x2 = *reinterpret_cast<const float4*>(xb + 8);
                    const float4 x3 = *reinterpret_cast<const float4*>(xb + 12);
                    const float* f0 = reinterpret_cast<const float*>(&x0);
                    const float* f1 = reinterpret_cast<const float*>(&x1);
                    const float* f2 = reinterpret_cast<const float*>(&x2);
                    const float* f3 = reinterpret_cast<const float*>(&x3);
                    float ssum = 0.0f;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        ssum += wf[q] * f0[q] + wf[4 + q] * f1[q] +
                                wf[8 + q] * f2[q] + wf[12 + q] * f3[q];
                    }
                    acc[j] += ssum;
                }
            }
        }
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < cap) {
                float a0 = acc[j];
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    a0 += __shfl_down_sync(0xffffffffu, a0, off);
                }
                if (lane == 0) {
                    const int slot = sslot[j];
                    y[(size_t)slot * (size_t)rows + (size_t)row] = a0;
                }
            }
        }
    }
}

