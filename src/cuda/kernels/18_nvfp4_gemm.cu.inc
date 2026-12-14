// Prefill-GEMM по весам ModelOpt NVFP4 (M1.4): C[m,n] = gs · A[m,k] · Wᵀ,
// W — упакованные строки [n, row_bytes], row_bytes = k/2 + k/16.
//
// FFMA-тайлы (без MMA): плитка 64×64, шаг по k — 32; A и деквантованный W
// кладутся в shared в f32, каждый поток считает 4×4 в регистрах. Ворота
// M1.4 — ≥1.2K tok/s на GB10; MMA (FP4/tensor cores) — отдельный риск-трек.
#define NVG_BM 64
#define NVG_BN 64
#define NVG_BK 32

extern "C" __global__ void gemm_nvfp4_rg16_f32(
    const float* __restrict__ a,          // [m, k]
    const unsigned char* __restrict__ w,  // [n, row_bytes]
    float* __restrict__ c,                // [m, n]
    int m, int n, int k, int row_bytes, float gs)
{
    __shared__ float As[NVG_BM][NVG_BK];
    __shared__ float Ws[NVG_BN][NVG_BK];
    const int n0 = blockIdx.x * NVG_BN;
    const int m0 = blockIdx.y * NVG_BM;
    const int tx = threadIdx.x & 15;
    const int ty = threadIdx.x >> 4;
    float acc[4][4];
    #pragma unroll
    for (int i = 0; i < 4; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;

    for (int k0 = 0; k0 < k; k0 += NVG_BK) {
        // A: 64 строк × 32 столбца.
        for (int idx = threadIdx.x; idx < NVG_BM * NVG_BK; idx += blockDim.x) {
            const int r = idx / NVG_BK;
            const int j = idx - r * NVG_BK;
            const int gm = m0 + r;
            As[r][j] = (gm < m) ? a[(size_t)gm * k + k0 + j] : 0.0f;
        }
        // W: 64 строк × 2 блока по 16 весов; деквант сразу с gs.
        for (int idx = threadIdx.x; idx < NVG_BN * 2; idx += blockDim.x) {
            const int r = idx >> 1;
            const int blk = idx & 1;
            const int gn = n0 + r;
            float* dst = Ws[r] + blk * 16;
            if (gn < n) {
                const unsigned char* base = w + (size_t)gn * row_bytes;
                const unsigned char* sp = base + (size_t)(k >> 1);
                const int b = (k0 >> 4) + blk;
                const unsigned char* wp = base + 8 * b;
                const unsigned int wlo =
                    __ldg(reinterpret_cast<const unsigned int*>(wp));
                const unsigned int whi =
                    __ldg(reinterpret_cast<const unsigned int*>(wp + 4));
                const unsigned long long w8 =
                    (unsigned long long)wlo | ((unsigned long long)whi << 32);
                const float s = fp8_e4m3_to_f32((unsigned int)sp[b]) * gs;
                // 8 байт = 16 весов: байт j — элементы 2j (мл. ниббл) и 2j+1.
                #pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const unsigned int byte = (unsigned int)(w8 >> (8 * j));
                    dst[2 * j] = e2m1_to_f32(byte & 0xF) * s;
                    dst[2 * j + 1] = e2m1_to_f32(byte >> 4) * s;
                }
            } else {
                #pragma unroll
                for (int j = 0; j < 16; ++j) dst[j] = 0.0f;
            }
        }
        __syncthreads();
        #pragma unroll
        for (int kk = 0; kk < NVG_BK; ++kk) {
            float av[4], bv[4];
            #pragma unroll
            for (int i = 0; i < 4; ++i) av[i] = As[ty * 4 + i][kk];
            #pragma unroll
            for (int j = 0; j < 4; ++j) bv[j] = Ws[tx * 4 + j][kk];
            #pragma unroll
            for (int i = 0; i < 4; ++i)
                #pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] += av[i] * bv[j];
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int gm = m0 + ty * 4 + i;
        if (gm >= m) continue;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int gn = n0 + tx * 4 + j;
            if (gn < n) c[(size_t)gm * n + gn] = acc[i][j];
        }
    }
}
