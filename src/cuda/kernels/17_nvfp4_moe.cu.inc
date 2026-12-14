// Модельно-специфичные ядра ModelOpt NVFP4 для MoE Qwen4 (M1.5).
// Включается ПОСЛЕ 16_quant_common (нужны nvfp4_rg16_block/fp8_e4m3_to_f32).

// Банковый декод-GEMV по выбранным экспертам:
//   y[row] = Σ_t top_w[t] · gs[id_t] · bank[id_t, row, :] · x
// ОДИН запуск на весь топ-8: блок = 256 потоков = 8 варпов, каждый варп — свой
// эксперт (свой id из router'а), x читается из L1 соседними варпами. Это
// снимает 960 запусков на токен у поэкспертного пути (6.1 мкс × 960 ≈ 5.9 мс)
// до 120 (по одному на проекцию слоя).
//
// Раскладка банка — [E, rows, k] с row_bytes = k/2 + k/16, как у одиночного
// GEMV; gs — массив [E] (per-expert global scale), ids/top_w — выход
// moe_route_f32 (f32).
extern "C" __global__ void moe_experts_mv_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    const float* __restrict__ tw,
    const float* __restrict__ gs,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int top)
{
    __shared__ float part[8];
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    float acc = 0.0f;
    if (warp < top) {
        const int e = (int)ids[warp];
        const size_t expert_bytes = (size_t)rows * (size_t)row_bytes;
        const unsigned char* base =
            w + (size_t)e * expert_bytes + (size_t)row * (size_t)row_bytes;
        const unsigned char* sp = base + (size_t)(k >> 1);
        // gs эксперта × вес роутера — скаляр на весь варп.
        const float g = gs[e] * tw[warp];
        const int nb = k >> 4;
        float a0 = 0.0f, a1 = 0.0f;
        for (int b = lane; b < nb; b += 64) {
            a0 += nvfp4_rg16_block(base, sp, x, b, g);
            const int b2 = b + 32;
            if (b2 < nb) a1 += nvfp4_rg16_block(base, sp, x, b2, g);
        }
        acc = a0 + a1;
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc += __shfl_down_sync(0xffffffffu, acc, off);
        }
    }
    if (lane == 0) part[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float s = 0.0f;
        for (int t = 0; t < top; ++t) s += part[t];
        y[row] = s;
    }
}

// Вариант «НЕ суммировать топ»: y[slot, row] = gs[id[slot]] · bank[id,row,:]·x.
// Один запуск на всю проекцию (gate/up/…): блок на строку, варп на слот.
// Нужен декоду MoE: silu·up применяется ПО ЭКСПЕРТУ, суммировать рано.
extern "C" __global__ void moe_experts_mv_slots_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    const float* __restrict__ gs,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int top)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (warp >= top) return;
    const int e = (int)ids[warp];
    const size_t expert_bytes = (size_t)rows * (size_t)row_bytes;
    const unsigned char* base =
        w + (size_t)e * expert_bytes + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = base + (size_t)(k >> 1);
    const float g = gs[e];
    const int nb = k >> 4;
    float a0 = 0.0f, a1 = 0.0f;
    for (int b = lane; b < nb; b += 64) {
        a0 += nvfp4_rg16_block(base, sp, x, b, g);
        const int b2 = b + 32;
        if (b2 < nb) a1 += nvfp4_rg16_block(base, sp, x, b2, g);
    }
    float acc = a0 + a1;
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_down_sync(0xffffffffu, acc, off);
    }
    if (lane == 0) y[(size_t)warp * rows + row] = acc;
}

// То же, но у каждого слота СВОЙ вход x[slot, k] (второй GEMM MoE: down по
// активации эксперта). y[slot, row] = gs[id[slot]] · bank[id,row,:]·x[slot].
extern "C" __global__ void moe_experts_mv_slots_multi_x_nvfp4_rg16_f32(
    const float* __restrict__ x,
    const unsigned char* __restrict__ w,
    const float* __restrict__ ids,
    const float* __restrict__ gs,
    float* __restrict__ y,
    int rows, int k, int row_bytes, int top)
{
    const int row = blockIdx.x;
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (warp >= top) return;
    const int e = (int)ids[warp];
    const size_t expert_bytes = (size_t)rows * (size_t)row_bytes;
    const unsigned char* base =
        w + (size_t)e * expert_bytes + (size_t)row * (size_t)row_bytes;
    const unsigned char* sp = base + (size_t)(k >> 1);
    const float* xs = x + (size_t)warp * (size_t)k;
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
    if (lane == 0) y[(size_t)warp * rows + row] = acc;
}
