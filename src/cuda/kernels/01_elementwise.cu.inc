// ── 01_elementwise ──

/// Generic elementwise kernel, one thread per element.
/// `op` selects the function (see ElemOp in cuda.rs); `c` is the scalar
/// operand for add_scalar/scale/max_scalar. `y` may alias `out` (in-place).
// Fused SwiGLU gate, row-major per-row gate|up halves — exactly the CPU
// oracle's indexing (cpu.rs silu_mul_fused): with x (rows, 2*ffn) row-major,
// element i of y maps to row i/ffn, col i%ffn and reads
// gate = x[row*2*ffn + col], up = x[row*2*ffn + ffn + col]. The old flat
// y[i] = silu(x[i]) * x[ffn + i] was only correct for row 0 — every row ≥ 1
// read across the row boundary (garbage FFN for all rows > 1).
extern "C" __global__ void silu_mul_fused_f32(
    const float* __restrict__ x,
    float* __restrict__ y,
    int n,
    int ffn)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        int row = i / ffn;
        int col = i % ffn;
        float g = x[row * 2 * ffn + col];
        float up = x[row * 2 * ffn + ffn + col];
        y[i] = (g / (1.0f + expf(-g))) * up;
    }
}

extern "C" __global__ void elementwise_f32(
    const float* __restrict__ x,
    const float* __restrict__ y,
    float* __restrict__ out,
    int n,
    int op,
    float c)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float a = x[i];
    float b = (y != nullptr) ? y[i] : 0.0f;
    float r;
    switch (op) {
        case 0:  r = a + b; break;                    // add
        case 1:  r = a - b; break;                    // sub
        case 2:  r = a * b; break;                    // mul
        case 3:  r = a / b; break;                    // div
        case 4:  r = a + c; break;                    // add_scalar
        case 5:  r = a * c; break;                    // scale
        case 6:  r = sqrtf(a); break;                 // sqrt
        case 7:  r = logf(a); break;                  // log
        case 8:  r = fmaxf(a, c); break;              // max_scalar
        case 9:  r = fmaxf(a, 0.0f); break;           // relu
        case 10: r = a > 0.0f ? a : 0.01f * a; break; // leaky_relu_clip
        case 11: r = 1.0f / (1.0f + expf(-a)); break; // sigmoid
        case 12: r = tanhf(a); break;                 // tanh
        case 13: r = a / (1.0f + expf(-a)); break;    // silu
        case 14: {                                    // gelu_tanh
            float t = tanhf(0.7978845608f * (a + 0.044715f * a * a * a));
            r = 0.5f * a * (1.0f + t);
            break;
        }
        case 15: {                                    // gelu_erf (точный)
            r = 0.5f * a * (1.0f + erff(a * 0.70710678118654752440f));
            break;
        }
        case 16: {                                    // swoosh_l (zipformer icefall):
            // log1p(exp(z)) - 0.08x - 0.035 with z = x-4, stable for z>0.
            float z = a - 4.0f;
            float sp = z > 0.0f ? z + log1pf(expf(-z)) : logf(expf(z) + 1.0f);
            r = sp - 0.08f * a - 0.035f;
            break;
        }
        case 17: {                                    // swoosh_r: x + swoosh_l(x)
            float z = a - 4.0f;
            float sp = z > 0.0f ? z + log1pf(expf(-z)) : logf(expf(z) + 1.0f);
            r = a + sp - 0.08f * a - 0.035f;
            break;
        }
        case 18: {                                    // scale_silu: silu(x*c)
            float v = a * c;
            r = v / (1.0f + expf(-v));
            break;
        }
        case 19:                                      // sigmoid(x) * y
            r = (1.0f / (1.0f + expf(-a))) * b;
            break;
        case 20:                                      // 2*sigmoid(x*c) (HC inject)
            r = 2.0f / (1.0f + expf(-a * c));
            break;
        default: r = a; break;
    }
    out[i] = r;
}

/// y = x + bias[i % cols] — bias broadcast over the last dim.
extern "C" __global__ void add_bias_f32(
    const float* __restrict__ x,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n,
    int cols)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = x[i] + bias[i % cols];
}

/// Naive GEMM, one thread per output element. C (M,N) = A (M,K) · B (K,N),
/// row-major. Fixed ascending reduction order (determinism convention).
extern "C" __global__ void gemm_naive_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int k,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * n;
    if (idx >= total) return;
    int i = idx / n;
    int j = idx % n;
    float acc = 0.0f;
    for (int l = 0; l < k; ++l) {
        acc += a[i * k + l] * b[l * n + j];
    }
    c[idx] = acc;
}

/// C (M,N) = A (M,K) · Bᵀ (N,K) — b is row-major (N,K).
extern "C" __global__ void gemm_nt_naive_f32(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ c,
    int m,
    int k,
    int n)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = m * n;
    if (idx >= total) return;
    int i = idx / n;
    int j = idx % n;
    float acc = 0.0f;
    for (int l = 0; l < k; ++l) {
        acc += a[i * k + l] * b[j * k + l];
    }
    c[idx] = acc;
}


// out = silu(gate) * up (Qwen4 MoE: gate/up — два отдельных тензора).
extern "C" __global__ void silu_mul2_f32(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float* __restrict__ out,
    int n)
{
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float g = gate[i];
    out[i] = (g / (1.0f + __expf(-g))) * up[i];
}
