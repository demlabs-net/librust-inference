// ── 13_copy ──
// ── Row copy without an offset view (CUDA has no nonzero elem_offset views) ──
// copy_tail_f32: dst[0..d) = src[off..off+d) — the read-only row_view.
extern "C" __global__ void copy_tail_f32(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         int off, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) dst[i] = src[off + i];
}

// copy_into_f32: dst[off..off+d) = src[0..d) — row_write into a batch tensor.
extern "C" __global__ void copy_into_f32(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         int off, int d) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < d) dst[off + i] = src[i];
}

// Построчная копия f32 с шагом/смещением dst (DFlash after_extract: тапы
// слоёв [rows, cols] → features [rows, n_layers*cols] токен-мажор).
extern "C" __global__ void copy_rows_f32(const float* __restrict__ src,
                                         float* __restrict__ dst,
                                         int src_row0, int rows, int cols,
                                         int dst_row0, int dst_col0,
                                         int dst_stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= rows * cols) return;
    int r = i / cols;
    int c = i - r * cols;
    dst[(size_t)(dst_row0 + r) * (size_t)dst_stride + (size_t)dst_col0 + (size_t)c] =
        src[(size_t)(src_row0 + r) * (size_t)cols + (size_t)c];
}
