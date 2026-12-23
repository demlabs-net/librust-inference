//! Backend abstraction — the single seam between the models/trainers and the
//! concrete GPU runtimes.
//!
//! [`Tensor`] is an opaque host-agnostic tensor handle; [`Backend`] is the
//! operation surface (gemm, convs, activations, elementwise, norms). The
//! Metal implementation lives in [`crate::metal::MetalBackend`] (`metal`
//! feature); future CUDA/Vulkan/WebGPU backends implement the same trait and
//! every consumer (NN layers, speech models, trainers) runs unchanged.
//!
//! Consumers take `&dyn Backend` — they never touch a concrete runtime type.
//!
//! # dtype & formats (Phase 1.2)
//!
//! The contract is f32-shaped today; [`crate::Dtype`] / quantized weight
//! formats / KV formats land with the dtype design. Ops must compute their
//! reductions/norms/softmax statistics in f32 regardless of the tensor dtype
//! (the f32-compute list in the contract doc).

#[cfg(feature = "metal")]
use crate::metal::GpuTensor;

#[cfg(any(feature = "cpu", feature = "cuda"))]
use std::sync::Arc;

use crate::dtype::Dtype;
use crate::error::BackendError;

/// Backend-owned tensor storage. Each backend attaches its native buffer
/// under its feature; the shape/dtype metadata lives on [`Tensor`] itself.
///
/// The CPU variant uses `Arc<RwLock<Vec<f32>>>` — interior mutability, since
/// the [`Backend`] contract passes every tensor as `&Tensor` (outputs are
/// mutated in place; the Metal engine does the same through its buffers).
mod gdn_host;
mod inkling_host;
mod rope_host;
mod util;

#[derive(Debug, Clone)]
pub(crate) enum TensorInner {
    #[cfg(feature = "metal")]
    Metal(GpuTensor),
    #[cfg(feature = "cpu")]
    Cpu(Arc<parking_lot::RwLock<Vec<f32>>>),
    #[cfg(feature = "cuda")]
    Cuda(Arc<crate::cuda::CudaBuffer>),
    /// fp16 weight storage (GEMM operands only — activations stay fp32).
    #[cfg(feature = "cuda")]
    CudaF16(cudarc::driver::CudaSlice<half::f16>),
    /// bf16 weight storage (GEMM operands only), kb-major layout for the
    /// custom FFMA/GEMV kernels of the GGUF path.
    #[cfg(feature = "cuda")]
    CudaBF16(cudarc::driver::CudaSlice<half::bf16>),
    /// bf16 weight storage in plain row-major layout: feeds cuBLAS bf16
    /// tensor-core GEMMs (prefill/verify of the Qwen4 NINFER path).
    #[cfg(feature = "cuda")]
    CudaBF16Rows(cudarc::driver::CudaSlice<half::bf16>),
    /// bf16 активации/скретчи row-major из пула (Arc: view-клон дешёвый,
    /// drop возвращает срез в pool_bf16).
    #[cfg(feature = "cuda")]
    CudaBF16RowsPooled(Arc<crate::cuda::CudaBf16Buf>),
    /// f16 активации/скретчи row-major из пула (Arc: drop возвращает срез).
    #[cfg(feature = "cuda")]
    CudaF16RowsPooled(Arc<crate::cuda::CudaF16Buf>),
    /// int8 weights + per-channel fp32 scale (GEMM operands only).
    #[cfg(feature = "cuda")]
    CudaI8 {
        data: cudarc::driver::CudaSlice<i8>,
        scale: cudarc::driver::CudaSlice<f32>,
    },
    /// int8 weights row-major + per-32-block f32 scales row-major [rows, k/32]
    /// (GEMM operands only): fast dense decode/verify GEMV path.
    #[cfg(feature = "cuda")]
    CudaI8Rows {
        data: cudarc::driver::CudaSlice<i8>,
        scale: cudarc::driver::CudaSlice<f32>,
        nblk: usize,
    },
    /// int8 weights row-major + per-row f32 scale [rows] (W8A8 cuBLAS int8
    /// tensor-core path; активация тоже per-row int8 в скретче).
    #[cfg(feature = "cuda")]
    CudaI8Row {
        data: cudarc::driver::CudaSlice<i8>,
        scale: cudarc::driver::CudaSlice<f32>,
    },
    /// Q6_K packed weights (GEMM operands only): canonical llama.cpp layout,
    /// 210 bytes per 256-weight super-block (ql[128] + qh[64] + scales[16] +
    /// f16 d) — dequantized inline in the fused GEMM kernel.
    #[cfg(feature = "cuda")]
    CudaQ6K(cudarc::driver::CudaSlice<u8>),
    /// Q5_K packed weights (GEMM operands only): canonical llama.cpp layout,
    /// 176 bytes per 256-weight super-block (d + dmin f16, scales[12], qh[32],
    /// qs[128]) — dequantized inline in the fused GEMM kernel.
    #[cfg(feature = "cuda")]
    CudaQ5K(cudarc::driver::CudaSlice<u8>),
    /// Q3_K packed weights (GEMM operands only): canonical llama.cpp layout,
    /// 110 bytes per 256-weight super-block (hmask[32] + qs[64] + scales[12] +
    /// f16 d) — dequantized inline in the fused GEMM kernel.
    #[cfg(feature = "cuda")]
    CudaQ3K(cudarc::driver::CudaSlice<u8>),
    /// IQ3_S packed weights (110 Б / 256 весов; эксперты IQ3_S-файла
    /// Inkling): деквант — в экспертном gemv-ядре, весь эксперт в f32 не
    /// разворачивается (128 экспертов = 3,8 ГБ на слой).
    #[cfg(feature = "cuda")]
    CudaIq3S(cudarc::driver::CudaSlice<u8>),
    /// IQ4_NL packed weights (18 Б / 32 веса) — down-эксперты IQ3_S-файла.
    #[cfg(feature = "cuda")]
    CudaIq4Nl(cudarc::driver::CudaSlice<u8>),
    /// Canonical Q4_K packed weights (GEMM operands only): llama.cpp
    /// block_q4_K, 144 bytes per 256-weight super-block (d + dmin f16,
    /// scales[12] get_scale_min_k4, chunk-major qs) — GGUF Q4_K tensors
    /// (N iter-10: previously dequantized to f32 on the host, ~7x DRAM).
    #[cfg(feature = "cuda")]
    CudaQ4KC(cudarc::driver::CudaSlice<u8>),
    /// Q4_0 packed weights (GEMM operands only): canonical llama.cpp layout,
    /// 18 bytes per 32-weight block (f16 d + 16 nibble bytes) — dequantized
    /// inline in the fused GEMM kernel.
    #[cfg(feature = "cuda")]
    CudaQ4K(cudarc::driver::CudaSlice<u8>),
    /// Универсальные упакованные веса: байты в родном формате + код
    /// (`deq_elem`) + байт на строку. Непрозрачное хранилище (ревью О8):
    /// новый квант = новый КОД формата, а не новый вариант enum и не
    /// разворачивание в f32 (32 бита/вес вместо 3–4).
    #[cfg(feature = "cuda")]
    CudaPacked(Box<CudaPackedWeights>),
    /// OpenCL-буфер в VRAM: активации и веса живут на устройстве, хост — только
    /// на границах (загрузка, финальные логиты). `elem_bytes`=1 — квантованные
    /// веса в родном формате.
    #[cfg(feature = "opencl")]
    Ocl(Arc<crate::opencl::tensor::OclTensor>),
    /// OpenCL: квантованные веса сырыми байтами + код формата и шаг строки
    /// (аналог `CudaPacked`; деквант живёт в ядре).
    #[cfg(feature = "opencl")]
    OclPacked(Box<crate::opencl::tensor::OclPacked>),
    /// Backend-less builds: no storage exists (contract skeleton only). Keeps
    /// the enum non-empty so `Tensor` methods compile without warnings.
    #[cfg(not(any(feature = "metal", feature = "cpu", feature = "cuda")))]
    #[allow(dead_code)] // never constructed — exists to keep the enum inhabited
    Unavailable,
}

/// Упакованные веса универсального пути: код формата понимает ядро
/// `deq_elem` (см. `dtype::WeightFormat::quant_fmt_code`), `row_bytes` —
/// шаг между строками матрицы в байтах.
#[cfg(feature = "cuda")]
#[derive(Debug, Clone)]
pub struct CudaPackedWeights {
    pub data: cudarc::driver::CudaSlice<u8>,
    pub fmt: u32,
    pub row_bytes: usize,
    /// Метаданные плотного NVFP4-веса для прямого cuBLASLt FP4 GEMM:
    /// тайловые E4M3-скейлы и per-tensor global scale веса.
    pub dense_fp4: Option<std::sync::Arc<CudaDenseFp4Meta>>,
}

#[cfg(feature = "cuda")]
pub struct CudaDenseFp4Meta {
    pub scales: cudarc::driver::CudaSlice<u8>,
    pub rows: usize,
    pub cols: usize,
    pub row_bytes: usize,
    pub w_gs: f32,
}

#[cfg(feature = "cuda")]
impl std::fmt::Debug for CudaDenseFp4Meta {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CudaDenseFp4Meta")
            .field("rows", &self.rows)
            .field("cols", &self.cols)
            .field("row_bytes", &self.row_bytes)
            .field("w_gs", &self.w_gs)
            .finish()
    }
}

/// An opaque tensor handle owned by the backend. Shape/numel/dtype are always
/// available; data moves through the [`Backend`] operations.
#[derive(Debug, Clone)]
pub struct Tensor {
    pub(crate) inner: TensorInner,
    pub(crate) shape: Vec<usize>,
    pub(crate) dtype: Dtype,
}

impl Tensor {
    #[cfg(feature = "metal")]
    pub(crate) fn from_gpu(t: GpuTensor) -> Self {
        let shape = t.shape.clone();
        let dtype = match t.dtype {
            crate::metal::GpuDtype::F32 => Dtype::F32,
            crate::metal::GpuDtype::F16 => Dtype::F16,
            crate::metal::GpuDtype::BF16 => Dtype::BF16,
            // Квантованные веса — сырое байтовое хранилище; используются
            // только через metal-специфичные quantized-API (не Backend-трейт).
            crate::metal::GpuDtype::Q4_0
            | crate::metal::GpuDtype::Q8_0
            | crate::metal::GpuDtype::Q4_K
            | crate::metal::GpuDtype::Q6_K
            | crate::metal::GpuDtype::Q5_K
            | crate::metal::GpuDtype::Q5_0
            | crate::metal::GpuDtype::Iq4Xs
            | crate::metal::GpuDtype::Iq4Nl
            | crate::metal::GpuDtype::Mxfp4
            | crate::metal::GpuDtype::Nvfp4
            | crate::metal::GpuDtype::Q2_K
            | crate::metal::GpuDtype::Q3_K
            | crate::metal::GpuDtype::Q4_1
            | crate::metal::GpuDtype::Q5_1
            | crate::metal::GpuDtype::Q8_1
            | crate::metal::GpuDtype::Q8_K
            | crate::metal::GpuDtype::Q1_0
            | crate::metal::GpuDtype::Q2_0
            | crate::metal::GpuDtype::TQ1_0
            | crate::metal::GpuDtype::TQ2_0
            | crate::metal::GpuDtype::Iq2Xxs
            | crate::metal::GpuDtype::Iq3Xxs
            | crate::metal::GpuDtype::Iq2Xs
            | crate::metal::GpuDtype::Iq2S
            | crate::metal::GpuDtype::Iq3S
            | crate::metal::GpuDtype::Iq1S
            | crate::metal::GpuDtype::Iq1M => Dtype::I8,
        };
        Self {
            inner: TensorInner::Metal(t),
            shape,
            dtype,
        }
    }

    #[cfg(feature = "metal")]
    pub(crate) fn as_gpu(&self) -> &GpuTensor {
        // let-else keeps the match exhaustive when several storage features
        // are enabled together (metal+cuda dev builds) — listing the arms
        // here broke the combination.
        let TensorInner::Metal(g) = &self.inner else {
            panic!("as_gpu() on a non-Metal tensor");
        };
        g
    }

    /// CPU-reference storage (Phase 2 backend). The CPU backend owns its data
    /// as plain f32 — this is the test oracle, not a production path.
    #[cfg(feature = "cpu")]
    pub(crate) fn from_cpu(data: Vec<f32>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::Cpu(Arc::new(parking_lot::RwLock::new(data))),
            shape,
            dtype: Dtype::F32,
        }
    }

    /// CPU-reference read guard (test oracle).
    #[cfg(feature = "cpu")]
    pub(crate) fn cpu_read(&self) -> parking_lot::RwLockReadGuard<'_, Vec<f32>> {
        match &self.inner {
            TensorInner::Cpu(v) => v.read(),
            #[cfg(feature = "metal")]
            TensorInner::Metal(_) => panic!("cpu_read() on a non-CPU tensor"),
            #[cfg(feature = "cuda")]
            TensorInner::Cuda(_)
            | TensorInner::CudaF16(_)
            | TensorInner::CudaBF16(_)
            | TensorInner::CudaBF16Rows(_)
            | TensorInner::CudaBF16RowsPooled(_)
            | TensorInner::CudaF16RowsPooled(_)
            | TensorInner::CudaI8 { .. }
            | TensorInner::CudaI8Rows { .. }
            | TensorInner::CudaI8Row { .. }
            | TensorInner::CudaQ6K(_)
            | TensorInner::CudaQ5K(_)
            | TensorInner::CudaQ3K(_)
            | TensorInner::CudaIq3S(_)
            | TensorInner::CudaIq4Nl(_)
            | TensorInner::CudaQ4KC(_)
            | TensorInner::CudaQ4K(_)
            | TensorInner::CudaPacked(_) => panic!("cpu_read() on a non-CPU tensor"),
            #[cfg(feature = "opencl")]
            TensorInner::Ocl(_) => panic!("cpu_read() on a non-CPU tensor"),
            #[cfg(feature = "opencl")]
            TensorInner::OclPacked(_) => panic!("cpu_read() on a non-CPU tensor"),
        }
    }

    /// CPU-reference write guard (test oracle).
    #[cfg(feature = "cpu")]
    pub(crate) fn cpu_write(&self) -> parking_lot::RwLockWriteGuard<'_, Vec<f32>> {
        match &self.inner {
            TensorInner::Cpu(v) => v.write(),
            #[cfg(feature = "metal")]
            TensorInner::Metal(_) => panic!("cpu_write() on a non-CPU tensor"),
            #[cfg(feature = "cuda")]
            TensorInner::Cuda(_)
            | TensorInner::CudaF16(_)
            | TensorInner::CudaBF16(_)
            | TensorInner::CudaBF16Rows(_)
            | TensorInner::CudaBF16RowsPooled(_)
            | TensorInner::CudaF16RowsPooled(_)
            | TensorInner::CudaI8 { .. }
            | TensorInner::CudaI8Rows { .. }
            | TensorInner::CudaI8Row { .. }
            | TensorInner::CudaQ6K(_)
            | TensorInner::CudaQ5K(_)
            | TensorInner::CudaQ3K(_)
            | TensorInner::CudaIq3S(_)
            | TensorInner::CudaIq4Nl(_)
            | TensorInner::CudaQ4KC(_)
            | TensorInner::CudaQ4K(_)
            | TensorInner::CudaPacked(_) => panic!("cpu_write() on a non-CPU tensor"),
            #[cfg(feature = "opencl")]
            TensorInner::Ocl(_) => panic!("cpu_write() on a non-CPU tensor"),
            #[cfg(feature = "opencl")]
            TensorInner::OclPacked(_) => panic!("cpu_write() on a non-CPU tensor"),
        }
    }

    /// Доступ к OpenCL-буферу (для кернел-диспетчеров бэкенда).
    #[cfg(feature = "opencl")]
    pub(crate) fn as_ocl(&self) -> &crate::opencl::tensor::OclTensor {
        match &self.inner {
            TensorInner::Ocl(t) => t,
            _ => panic!(
                "as_ocl() on a non-OpenCL tensor: shape={:?} ({} — упакованные веса читаются через as_ocl_packed)",
                self.shape(),
                if matches!(&self.inner, TensorInner::Cpu(_)) {
                    "CPU-хранилище"
                } else {
                    "иное хранилище"
                }
            ),
        }
    }

    /// Тензор с OpenCL-хранилищем.
    #[cfg(feature = "opencl")]
    pub(crate) fn from_ocl(t: crate::opencl::tensor::OclTensor, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::Ocl(Arc::new(t)),
            shape,
            dtype: Dtype::F32,
        }
    }

    /// Тензор с упакованными весами в VRAM (квантованный формат).
    #[cfg(feature = "opencl")]
    pub(crate) fn from_ocl_packed(t: crate::opencl::tensor::OclPacked, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::OclPacked(Box::new(t)),
            shape,
            dtype: Dtype::F32,
        }
    }

    /// Доступ к упакованным весам OpenCL.
    #[cfg(feature = "opencl")]
    pub(crate) fn as_ocl_packed(&self) -> &crate::opencl::tensor::OclPacked {
        match &self.inner {
            TensorInner::OclPacked(p) => p,
            _ => panic!("as_ocl_packed() on a non-packed tensor"),
        }
    }

    /// Признак: упакованные веса OpenCL.
    #[cfg(feature = "opencl")]
    pub(crate) fn is_ocl_packed(&self) -> bool {
        matches!(self.inner, TensorInner::OclPacked(_))
    }

    /// Доступ к Metal-тензору (для кернел-диспетчеров того же крейта).
    #[cfg(feature = "metal")]
    pub(crate) fn inner_metal(&self) -> &crate::metal::GpuTensor {
        match &self.inner {
            TensorInner::Metal(g) => g,
            _ => panic!("inner_metal() on a non-Metal tensor"),
        }
    }

    /// Whether both tensors share the same CPU storage (in-place aliasing).
    /// Ops like `silu(&a, &a)` or `add_bias(&y, bias, &y)` alias input and
    /// output — the CPU reference must not take a read+write lock on the
    /// same `Arc<RwLock>` (that would self-deadlock).
    #[cfg(feature = "cpu")]
    pub(crate) fn cpu_same_storage(&self, other: &Tensor) -> bool {
        match (&self.inner, &other.inner) {
            (TensorInner::Cpu(a), TensorInner::Cpu(b)) => Arc::ptr_eq(a, b),
            #[cfg(feature = "opencl")]
            (TensorInner::Ocl(a), TensorInner::Ocl(b)) => Arc::ptr_eq(a, b),
            #[allow(unreachable_patterns)]
            _ => false,
        }
    }

    /// CUDA storage (Phase 3 backend). `CudaBuffer` is an Arc'd pooled buffer
    /// that returns itself to the backend pool on last-drop.
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda(b: Arc<crate::cuda::CudaBuffer>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::Cuda(b),
            shape,
            dtype: Dtype::F32,
        }
    }

    /// fp16 tensor from a CUDA buffer (weights for fp16 GEMMs).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_f16(
        b: cudarc::driver::CudaSlice<half::f16>,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaF16(b),
            shape,
            dtype: Dtype::F16,
        }
    }

    /// bf16 tensor from a CUDA buffer (weights for bf16 GEMMs).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_bf16(
        b: cudarc::driver::CudaSlice<half::bf16>,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaBF16(b),
            shape,
            dtype: Dtype::BF16,
        }
    }

    /// bf16 tensor в row-major раскладке (cuBLAS bf16 GEMM).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_bf16_rows(
        b: cudarc::driver::CudaSlice<half::bf16>,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaBF16Rows(b),
            shape,
            dtype: Dtype::BF16,
        }
    }

    /// bf16 row-major активации из пула (Arc, shallow clone).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_bf16_rows_pooled(
        b: Arc<crate::cuda::CudaBf16Buf>,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaBF16RowsPooled(b),
            shape,
            dtype: Dtype::BF16,
        }
    }

    /// f16 row-major активации из пула (Arc, shallow clone).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_f16_rows_pooled(
        b: Arc<crate::cuda::CudaF16Buf>,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaF16RowsPooled(b),
            shape,
            dtype: Dtype::F16,
        }
    }

    /// int8 tensor with a per-channel fp32 scale (weights for int8 GEMMs).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_i8(
        data: cudarc::driver::CudaSlice<i8>,
        scale: cudarc::driver::CudaSlice<f32>,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaI8 { data, scale },
            shape,
            dtype: Dtype::I8,
        }
    }

    /// int8 row-major weights + per-row scale [rows].
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_i8_row(
        data: cudarc::driver::CudaSlice<i8>,
        scale: cudarc::driver::CudaSlice<f32>,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaI8Row { data, scale },
            shape,
            dtype: Dtype::I8,
        }
    }

    /// int8 row-major weights + per-32-block row-major scales [rows, k/32].
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_i8_rows(
        data: cudarc::driver::CudaSlice<i8>,
        scale: cudarc::driver::CudaSlice<f32>,
        nblk: usize,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaI8Rows { data, scale, nblk },
            shape,
            dtype: Dtype::I8,
        }
    }

    /// Q6_K packed-weight tensor (canonical 210 B / 256-weight blocks).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_q6k(data: cudarc::driver::CudaSlice<u8>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::CudaQ6K(data),
            shape,
            dtype: Dtype::I8,
        }
    }

    // Доступ к GPU-слоям K-квантов: ядро уже держит эти тензоры, а кернелы
    // (fused dequant-GEMM) подключаются отдельно, поэтому в lib-сборке
    // геттеры пока не вызываются. Осознанный задел, не мёртвый код.
    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn as_cuda_q6k(&self) -> &cudarc::driver::CudaSlice<u8> {
        match &self.inner {
            TensorInner::CudaQ6K(b) => b,
            _ => panic!("as_cuda_q6k() on a non-CudaQ6K tensor"),
        }
    }

    /// Q4_0 packed-weight tensor (canonical 18 B / 32-weight blocks).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_q4k(data: cudarc::driver::CudaSlice<u8>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::CudaQ4K(data),
            shape,
            dtype: Dtype::I8,
        }
    }

    /// Canonical Q4_K packed-weight tensor (144 B / 256-weight blocks).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_q4kc(data: cudarc::driver::CudaSlice<u8>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::CudaQ4KC(data),
            shape,
            dtype: Dtype::I8,
        }
    }

    /// Q5_K packed-weight tensor (canonical 176 B / 256-weight super-blocks).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_q5k(data: cudarc::driver::CudaSlice<u8>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::CudaQ5K(data),
            shape,
            dtype: Dtype::I8,
        }
    }

    /// Q3_K packed-weight tensor (canonical 110 B / 256-weight super-blocks).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_q3k(data: cudarc::driver::CudaSlice<u8>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::CudaQ3K(data),
            shape,
            dtype: Dtype::I8,
        }
    }

    /// IQ3_S packed-weight tensor (110 Б / 256 весов).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_iq3s(data: cudarc::driver::CudaSlice<u8>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::CudaIq3S(data),
            shape,
            dtype: Dtype::I8,
        }
    }

    /// IQ4_NL packed-weight tensor (18 Б / 32 веса).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_iq4nl(data: cudarc::driver::CudaSlice<u8>, shape: Vec<usize>) -> Self {
        Self {
            inner: TensorInner::CudaIq4Nl(data),
            shape,
            dtype: Dtype::I8,
        }
    }

    /// Универсальный упакованный тензор (3/4-битные форматы общего пути).
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_packed(
        data: cudarc::driver::CudaSlice<u8>,
        fmt: u32,
        row_bytes: usize,
        shape: Vec<usize>,
    ) -> Self {
        Self {
            inner: TensorInner::CudaPacked(Box::new(CudaPackedWeights {
                data,
                fmt,
                row_bytes,
                dense_fp4: None,
            })),
            shape,
            dtype: Dtype::I8,
        }
    }

    /// Упакованный плотный NVFP4-вес (fmt 0xFE) с тайловыми скейлами и
    /// per-tensor scale для cuBLASLt FP4 GEMM.
    #[cfg(feature = "cuda")]
    pub(crate) fn from_cuda_packed_dense_fp4(
        data: cudarc::driver::CudaSlice<u8>,
        scales: cudarc::driver::CudaSlice<u8>,
        row_bytes: usize,
        rows: usize,
        cols: usize,
        w_gs: f32,
    ) -> Self {
        let meta = std::sync::Arc::new(CudaDenseFp4Meta {
            scales,
            rows,
            cols,
            row_bytes,
            w_gs,
        });
        Self {
            inner: TensorInner::CudaPacked(Box::new(CudaPackedWeights {
                data,
                fmt: 0xFE,
                row_bytes,
                dense_fp4: Some(meta),
            })),
            shape: vec![rows, cols],
            dtype: Dtype::I8,
        }
    }

    /// Байты упакованного тензора ЛЮБОГО вида (специализированные IQ/K-квант
    /// варианты и универсальный `CudaPacked`) — для ядер, которым нужен только
    /// указатель + код формата снаружи.
    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_packed_bytes(&self) -> Option<&cudarc::driver::CudaSlice<u8>> {
        if let TensorInner::CudaPacked(w) = &self.inner {
            return Some(&w.data);
        }
        match &self.inner {
            TensorInner::CudaIq3S(b)
            | TensorInner::CudaIq4Nl(b)
            | TensorInner::CudaQ6K(b)
            | TensorInner::CudaQ5K(b)
            | TensorInner::CudaQ3K(b)
            | TensorInner::CudaQ4KC(b)
            | TensorInner::CudaQ4K(b) => Some(b),
            _ => None,
        }
    }

    /// Метаданные универсального упакованного тензора, если это он.
    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_generic_packed(&self) -> Option<&CudaPackedWeights> {
        match &self.inner {
            TensorInner::CudaPacked(w) => Some(w),
            _ => None,
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn as_cuda_q4k(&self) -> &cudarc::driver::CudaSlice<u8> {
        match &self.inner {
            TensorInner::CudaQ4K(b) => b,
            _ => panic!("as_cuda_q4k() on a non-CudaQ4K tensor"),
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn as_cuda_q5k(&self) -> &cudarc::driver::CudaSlice<u8> {
        match &self.inner {
            TensorInner::CudaQ5K(b) => b,
            _ => panic!("as_cuda_q5k() on a non-CudaQ5K tensor"),
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn as_cuda_q3k(&self) -> &cudarc::driver::CudaSlice<u8> {
        match &self.inner {
            TensorInner::CudaQ3K(b) => b,
            _ => panic!("as_cuda_q3k() on a non-CudaQ3K tensor"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda(&self) -> &cudarc::driver::CudaSlice<f32> {
        match &self.inner {
            TensorInner::Cuda(b) => b.as_slice(),
            TensorInner::CudaF16(_)
            | TensorInner::CudaBF16(_)
            | TensorInner::CudaBF16Rows(_)
            | TensorInner::CudaBF16RowsPooled(_)
            | TensorInner::CudaF16RowsPooled(_)
            | TensorInner::CudaI8 { .. }
            | TensorInner::CudaI8Rows { .. }
            | TensorInner::CudaI8Row { .. }
            | TensorInner::CudaQ6K(_)
            | TensorInner::CudaQ5K(_)
            | TensorInner::CudaQ3K(_)
            | TensorInner::CudaIq3S(_)
            | TensorInner::CudaIq4Nl(_)
            | TensorInner::CudaQ4KC(_)
            | TensorInner::CudaQ4K(_)
            | TensorInner::CudaPacked(_) => panic!(
                "as_cuda() on a half/int8/K-quant tensor: shape={:?} dtype={:?}",
                self.shape, self.dtype
            ),
            #[cfg(feature = "opencl")]
            TensorInner::Ocl(_) | TensorInner::OclPacked(_) => {
                panic!("as_cuda() on an OpenCL tensor")
            }
            #[cfg(feature = "metal")]
            TensorInner::Metal(_) => panic!("as_cuda() on a non-CUDA tensor"),
            #[cfg(feature = "cpu")]
            TensorInner::Cpu(_) => panic!("as_cuda() on a non-CUDA tensor"),
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn as_cuda_f16(&self) -> &cudarc::driver::CudaSlice<half::f16> {
        match &self.inner {
            TensorInner::CudaF16(b) => b,
            _ => panic!("as_cuda_f16() on a non-CudaF16 tensor"),
        }
    }

    /// Есть ли у тензора f16 row-major хранилище (активации/скретчи).
    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_f16_rows_opt(
        &self,
    ) -> Option<&cudarc::driver::CudaSlice<half::f16>> {
        match &self.inner {
            TensorInner::CudaF16RowsPooled(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn as_cuda_f16_rows(&self) -> &cudarc::driver::CudaSlice<half::f16> {
        match &self.inner {
            TensorInner::CudaF16RowsPooled(b) => b.as_slice(),
            _ => panic!("as_cuda_f16_rows() on a non-CudaF16Rows tensor"),
        }
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_bf16_rows(&self) -> &cudarc::driver::CudaSlice<half::bf16> {
        match &self.inner {
            TensorInner::CudaBF16Rows(b) => b,
            TensorInner::CudaBF16RowsPooled(b) => b.as_slice(),
            _ => panic!("as_cuda_bf16_rows() on a non-CudaBF16Rows tensor"),
        }
    }

    /// Есть ли у тензора bf16 row-major хранилище (активации/веса).
    #[cfg(feature = "cuda")]
    pub(crate) fn as_cuda_bf16_rows_opt(
        &self,
    ) -> Option<&cudarc::driver::CudaSlice<half::bf16>> {
        match &self.inner {
            TensorInner::CudaBF16Rows(b) => Some(b),
            TensorInner::CudaBF16RowsPooled(b) => Some(b.as_slice()),
            _ => None,
        }
    }

    /// bf16 row-major тензор? (для выбора bf16-пути без привязки к CUDA API)
    pub fn is_bf16_rows(&self) -> bool {
        #[cfg(feature = "cuda")]
        {
            self.as_cuda_bf16_rows_opt().is_some()
        }
        #[cfg(not(feature = "cuda"))]
        {
            false
        }
    }

    #[cfg(feature = "cuda")]
    #[allow(dead_code)]
    pub(crate) fn as_cuda_bf16(&self) -> &cudarc::driver::CudaSlice<half::bf16> {
        match &self.inner {
            TensorInner::CudaBF16(b) => b,
            _ => panic!("as_cuda_bf16() on a non-CudaBF16 tensor"),
        }
    }

    /// True when both tensors are the SAME CUDA allocation. Cloned tensors and
    /// pool-reused buffers share their `Arc<CudaBuffer>`, so this catches the
    /// aliasing that would otherwise turn a `&mut` built in
    /// [`Tensor::as_cuda_mut`] into undefined behaviour (two live references,
    /// one of them mutable, into the same slice).
    #[cfg(feature = "cuda")]
    pub(crate) fn shares_buffer_with(&self, other: &Tensor) -> bool {
        match (&self.inner, &other.inner) {
            (TensorInner::Cuda(a), TensorInner::Cuda(b)) => Arc::ptr_eq(a, b),
            _ => false,
        }
    }

    #[cfg(feature = "cuda")]
    // Осознанный контракт: &mut из &self с документированной SAFETY-границей
    // (единственный держатель аллокации на время опа + shares_buffer_with).
    #[allow(clippy::mut_from_ref)]
    pub(crate) fn as_cuda_mut(&self) -> &mut cudarc::driver::CudaSlice<f32> {
        // &mut through &self: the caller is the only holder of the backend
        // during an op (no concurrent mutation of this tensor's storage).
        // SAFETY: callers must also guarantee that no OTHER live reference to
        // this allocation exists for the duration — see
        // [`Tensor::shares_buffer_with`], which the GEMM path uses to reject
        // aliased operands.
        match &self.inner {
            TensorInner::Cuda(b) => unsafe {
                &mut *Arc::as_ptr(b).cast_mut().as_mut().unwrap().as_slice_mut()
            },
            TensorInner::CudaF16(_)
            | TensorInner::CudaBF16(_)
            | TensorInner::CudaBF16Rows(_)
            | TensorInner::CudaBF16RowsPooled(_)
            | TensorInner::CudaF16RowsPooled(_)
            | TensorInner::CudaI8 { .. }
            | TensorInner::CudaI8Rows { .. }
            | TensorInner::CudaI8Row { .. }
            | TensorInner::CudaQ6K(_)
            | TensorInner::CudaQ5K(_)
            | TensorInner::CudaQ3K(_)
            | TensorInner::CudaIq3S(_)
            | TensorInner::CudaIq4Nl(_)
            | TensorInner::CudaQ4KC(_)
            | TensorInner::CudaQ4K(_)
            | TensorInner::CudaPacked(_) => panic!("as_cuda_mut() on a half/int8/K-quant tensor"),
            #[cfg(feature = "opencl")]
            TensorInner::Ocl(_) | TensorInner::OclPacked(_) => {
                panic!("as_cuda_mut() on an OpenCL tensor")
            }
            #[cfg(feature = "metal")]
            TensorInner::Metal(_) => panic!("as_cuda_mut() on a non-CUDA tensor"),
            #[cfg(feature = "cpu")]
            TensorInner::Cpu(_) => panic!("as_cuda_mut() on a non-CUDA tensor"),
        }
    }

    pub fn shape(&self) -> &[usize] {
        &self.shape
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    pub fn dtype(&self) -> Dtype {
        self.dtype
    }

    /// A zero-copy view with a new shape (same buffer). The caller must keep
    /// the total element count (row-major reinterpretation).
    ///
    /// Metal note: the inner `GpuTensor` carries its own shape which the
    /// Metal wrappers read — the view REBUILDS it so both stay in sync
    /// (a stale inner shape made every view-using gemm fail shape checks).
    pub fn view(&self, shape: Vec<usize>) -> Tensor {
        // R30: a release build must not rely on debug_assert — an oversized
        // view silently corrupts downstream indexing. Panic with a message
        // (programming-error backstop, not a data path).
        let n = shape.iter().product::<usize>();
        assert!(n == self.numel(), "view: {n} != numel {}", self.numel());
        self.view_inner(shape)
    }

    /// Restricted zero-copy view: a window over a LARGER buffer (e.g. the
    /// KV cache exposing only the first `pos` rows). No numel check — the
    /// caller guarantees `product(shape) ≤ numel()`.
    pub fn view_restricted(&self, shape: Vec<usize>) -> Tensor {
        // R30: same as view — the debug_assert alone was a release-mode
        // silent-corruption hole.
        let n = shape.iter().product::<usize>();
        assert!(
            n <= self.numel(),
            "view_restricted: {n} > numel {}",
            self.numel()
        );
        self.view_inner(shape)
    }

    /// Zero-copy срез буфера, смещение — в БАЙТАХ. Нужен для блочно-
    /// квантованных тензоров (packed-раскладка: «элемент» хранилища — байт,
    /// а shape — логические строки/столбцы), в частности для среза эксперта
    /// MoE. Смещение обязано быть кратно блоку формата (иначе строка начнётся
    /// в середине блока и кернел прочитает мусор) — это ответственность
    /// вызывающего ([`crate::moe::ExpertTensor`] считает смещение по строкам).
    ///
    /// На не-paked тензорах — паника: у f32/f16 «элемент» не байт, и такой
    /// вызов означал бы смещение в 4/2 раза больше задуманного.
    pub fn view_offset_bytes(&self, shape: Vec<usize>, byte_offset: usize) -> Tensor {
        assert!(
            self.is_block_quantized(),
            "view_offset_bytes: тензор не блочно-квантован (dtype {:?})",
            self.dtype
        );
        self.view_offset(shape, byte_offset)
    }

    /// Хранится ли тензор в блочно-квантованном (packed) виде на СВОЁМ
    /// бэкенде. CPU-бэкенд держит веса в f32 — там срезов по байтам нет.
    pub fn is_block_quantized(&self) -> bool {
        #[cfg(feature = "metal")]
        if let TensorInner::Metal(g) = &self.inner {
            return g.dtype.block_elems().is_some();
        }
        #[cfg(feature = "cuda")]
        if matches!(
            self.inner,
            TensorInner::CudaQ4K(_)
                | TensorInner::CudaQ4KC(_)
                | TensorInner::CudaQ5K(_)
                | TensorInner::CudaQ3K(_)
                | TensorInner::CudaIq3S(_)
                | TensorInner::CudaPacked(_)
                | TensorInner::CudaIq4Nl(_)
                | TensorInner::CudaQ6K(_)
        ) {
            return true;
        }
        false
    }

    /// View starting `elem_offset` elements into the buffer. Metal — zero-copy
    /// view (offset через set_buffer); CPU/CUDA — contiguous КОПИЯ со сдвигом
    /// (та же семантика результата, без разделяемого хранилища). Используется
    /// KV compaction (Metal) и q/k/v-разрезкой fused-qkv (без slice-кернелов).
    ///
    /// D7: the offset is a real semantic (the old CUDA/CPU path silently
    /// IGNORED it and returned the buffer from 0). Bounds are checked at
    /// runtime, not just by debug_assert — an out-of-range offset is a
    /// programming error and must fail loudly, never return wrong data.
    pub fn view_offset(&self, shape: Vec<usize>, elem_offset: usize) -> Tensor {
        let n: usize = shape.iter().product();
        assert!(
            elem_offset + n <= self.numel(),
            "view_offset out of bounds: offset {elem_offset} + len {n} > numel {}",
            self.numel()
        );
        #[cfg(feature = "metal")]
        {
            if let TensorInner::Metal(g) = &self.inner {
                return Tensor {
                    inner: TensorInner::Metal(g.view_offset(shape.clone(), elem_offset)),
                    shape,
                    dtype: self.dtype,
                };
            }
        }
        // Только CPU-тензор: раньше блок стоял безусловно, и при сборке с
        // cpu+cuda view_offset ЛЮБОГО тензора уходил сюда — на CUDA-тензоре
        // это паника cpu_read() («non-CPU tensor»), а CUDA-хвост ниже был
        // недостижим (clippy: unreachable statement).
        #[cfg(feature = "cpu")]
        if matches!(self.inner, TensorInner::Cpu(_)) {
            let data = self.cpu_read();
            let mut v = Vec::with_capacity(n);
            v.extend_from_slice(&data[elem_offset..elem_offset + n]);
            drop(data);
            return Tensor::from_cpu(v, shape);
        }
        // O8: the CUDA fallthrough below used to IGNORE elem_offset and
        // return a view of element 0 — KvCache::compact then copied the
        // STALE half of the cache instead of [shift..pos) (silent long-
        // context corruption on Qwen3 roll). A real device-side offset copy
        // needs backend/stream access (a CUDA-backend task); until then a
        // nonzero offset is a loud programming error, not wrong data.
        if elem_offset != 0 {
            panic!(
                "view_offset: nonzero elem_offset {elem_offset} on CUDA is not supported \
                 (the old code silently returned data from element 0)"
            );
        }
        self.view_restricted(shape)
    }

    fn view_inner(&self, shape: Vec<usize>) -> Tensor {
        let dtype = self.dtype;
        #[cfg(feature = "metal")]
        {
            if let TensorInner::Metal(g) = &self.inner {
                return Tensor {
                    inner: TensorInner::Metal(GpuTensor {
                        buffer: g.buffer.clone(),
                        shape: shape.clone(),
                        dtype: g.dtype,
                        offset: g.offset,
                        pooled: g.pooled.clone(),
                    }),
                    shape,
                    dtype,
                };
            }
        }
        #[allow(unreachable_code)]
        Tensor {
            inner: self.inner.clone(),
            shape,
            dtype,
        }
    }
}

// Compute-surface operations. Every method dispatches its kernels through
// the backend; implementations are responsible for allocation and
// synchronization semantics. Errors cross the boundary as [`BackendError`].

pub use util::{default_backend, erf_approx};
pub(crate) use util::download_in_dtype;
use util::reupload_in_dtype;

/// Парность компонент в RoPE (см. [`Backend::rope_partial`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RopePairing {
    /// (k, k+n_rot/2) — llama.cpp NEOX/MROPE/IMROPE, HF rotate_half.
    Halves,
    /// (2k, 2k+1) — llama.cpp ROPE_TYPE_NORM (GLM-4/chatglm, GPT-J).
    Adjacent,
}

/// Геометрия bulk-шага GDN (см. [`Backend::gdn_batch_tail`]).
#[derive(Clone, Copy, Debug)]
pub struct GdnBatchGeom {
    /// Шаг строки пакетного QKV (2·hk·s + hv·s).
    pub cq: usize,
    /// Размер q (и k) в строке: hk·s.
    pub qk: usize,
    /// Размер v (и выхода) в строке: hv·s.
    pub inner: usize,
    /// Число q/k-голов.
    pub hk: usize,
    /// Число v-голов.
    pub hv: usize,
    /// Размер головы (ssm state), 128 у Qwen3.5/3.8.
    pub s: usize,
    /// Ядро свёртки.
    pub k: usize,
    /// eps l2-нормировки.
    pub eps: f32,
}

/// Запрос на быстрый W4A4-путь MoE Qwen4 через cuBLASLt FP4 block-scaled
/// (только CUDA sm120+; остальные бэкенды возвращают false и идут общим
/// путём). Все строки активаций/выходов — в групповом порядке экспертов
/// (offs_host[e]..offs_host[e+1]).
/// Контекст fused-режима MoE combine + HC inject (экономит промежуточный
/// block [t,h] f32): combine-ядро сразу пишет residual x и next_normed.
#[derive(Clone, Copy)]
pub struct MoeInjectFuse<'a> {
    pub x: &'a Tensor,
    pub inject_w: &'a Tensor,
    pub cur_norm_w: &'a Tensor,
    pub next_norm_w: &'a Tensor,
    pub out: &'a Tensor,
    pub norm_out: &'a Tensor,
    pub eps: f32,
    pub next_eps: f32,
}

pub struct MoeLtRequest<'a> {
    pub x: &'a Tensor, // [t, h] f32 (вход MoE)
    pub gate_bank: &'a Tensor,
    pub gate_scales: &'a Tensor,
    pub up_bank: &'a Tensor,
    pub up_scales: &'a Tensor,
    pub down_bank: &'a Tensor,
    pub down_scales: &'a Tensor,
    /// Пер-экспертные weight_scale_2 (device f32 [E]) для FP4-MMA пути.
    pub gate_gs: &'a Tensor,
    pub up_gs: &'a Tensor,
    pub down_gs: &'a Tensor,
    pub gate_alpha: &'a [f32],
    pub up_alpha: &'a [f32],
    pub down_alpha: &'a [f32],
    pub gate_input_scale: f32,
    pub up_input_scale: f32,
    pub down_input_scale: f32,
    pub offs: &'a Tensor, // f32 [E+1] границы групп (число слотов)
    pub slots: &'a Tensor, // f32 [total] slot id по группам
    pub inv: &'a Tensor, // f32 [total] slot id -> позиция в групповом порядке
    pub wts: &'a Tensor, // f32 [t, top_k]
    pub shared: Option<&'a Tensor>, // f32 [t, h] (готовый shared-эксперт)
    pub out: &'a Tensor, // f32 [t, h] (выход; уже с shared)
    /// Быстрый fused-вариант combine: shared считается из sdown и
    /// x·gate_w прямо в combine-ядре (shared тогда None).
    pub sdown: Option<&'a Tensor>,
    pub shared_gate_x: Option<&'a Tensor>,
    pub shared_gate_w: Option<&'a Tensor>,
    pub e_count: usize,
    pub t: usize,
    pub h: usize,
    pub inter: usize,
    pub top_k: usize,
    pub total: usize,
    pub offs_host: &'a [usize], // [E+1]
    pub pad_off: &'a [u64], // [E+1] префикс pad128(n_e)
    /// Fused combine+inject (None — обычный combine в req.out).
    pub inject_fuse: Option<MoeInjectFuse<'a>>,
}

/// Параметры fused-внимания Inkling по слитной проекции внимания:
/// `src[T, srcstride]` — сырые q (off 0), rel (off h·d), sink (off sink_off).
pub struct InklingAttnBundle<'a> {
    pub src: &'a Tensor,
    pub k: &'a Tensor,
    pub v: &'a Tensor,
    pub q_clip: &'a Tensor,
    pub rel_clip: &'a Tensor,
    pub rel_bias: &'a Tensor,
    /// Множитель tau на токен (full-слои); None — единицы/формула.
    pub tau: Option<&'a Tensor>,
    /// Формула tau на токен (full-слои): `(alpha, floor)` —
    /// `1 + alpha·ln(max(1, (pos0+j+1)/floor))`; считается в ядре, без
    /// блокирующей заливки крошечного tau-тензора на каждый слой.
    pub tau_formula: Option<(f32, f32)>,
    pub h: usize,
    pub hkv: usize,
    pub d: usize,
    pub nr: usize,
    pub x_ext: usize,
    pub pos0: usize,
    pub t: usize,
    pub window: Option<usize>,
    pub s_keys: usize,
    pub srcstride: usize,
    pub sink_off: usize,
    pub tq: f32,
    pub tr: f32,
}

pub trait Backend: Send + Sync {
    /// Allocate a zero-initialized tensor of `shape`.
    fn zeros(&self, shape: Vec<usize>) -> Result<Tensor, BackendError>;

    /// Буфер под ПОЛНОСТЬЮ перезаписываемый выход: содержимое не определено.
    /// CUDA берёт его из пула без memset-ядра (в декоде таких аллокаций
    /// ~2700 на токен — каждый memset это лишний GPU-запуск и CUDA API);
    /// бэкенды без такого разделения возвращают нули.
    fn empty(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        self.zeros(shape)
    }

    /// Аллокация, ГАРАНТИРОВАННО заполненная нулями. Нужна там, где буфер
    /// читается до полной записи (KV-кэш, состояния свёрток, аккумуляторы).
    /// Дефолт — `zeros` (у бэкендов, которые и так обнуляют, это одно и то же);
    /// OpenCL переопределяет: у него `zeros` — «память под полностью
    /// перезаписываемый выход» без запуска ядра зануления.
    fn zeros_clean(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        self.zeros(shape)
    }
    /// Upload host data (row-major) into a new tensor.
    fn from_cpu_f32(&self, data: &[f32], shape: Vec<usize>) -> Result<Tensor, BackendError>;

    /// Залить КВАНТОВАННЫЙ тензор как f32 ПОТОКОВО, блоками строк: пик
    /// памяти = device-тензор + один блок на хосте, без полной f32-копии.
    ///
    /// Нужен для `token_embd.weight` (201024×2304): двойная f32-копия — это
    /// 3,7 ГБ, и на телефоне с 5–6 ГБ она выбивала ION-кучу (паника ядра
    /// `ion_oom_notifier`). Дефолт — честный отказ: бэкенд, который не умеет
    /// потоковую заливку, получает старый путь через `dequant_f32`.
    fn upload_weight_as_f32_streamed(
        &self,
        _t: &crate::weights_map::WeightTensor<'_>,
    ) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "upload_weight_as_f32_streamed: бэкенд не умеет потоковую заливку".into(),
        ))
    }

    /// Upload fp16 data (GEMM weight storage; activations stay fp32).
    /// Default: convert to f32 and behave like `from_cpu_f32` (CPU reference,
    /// backend-less builds); CUDA stores true fp16.
    fn from_cpu_f16(&self, data: &[half::f16], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let f32s: Vec<f32> = data.iter().map(|h| f32::from(*h)).collect();
        self.from_cpu_f32(&f32s, shape)
    }

    /// Upload bf16 data (GEMM weight storage). Default: convert to f32.
    fn from_cpu_bf16(
        &self,
        data: &[half::bf16],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let f32s: Vec<f32> = data.iter().map(|h| f32::from(*h)).collect();
        self.from_cpu_f32(&f32s, shape)
    }

    /// bf16 веса в row-major (cuBLAS bf16 GEMM). Дефолт — как from_cpu_bf16
    /// (CPU/Metal: f32-копия; раскладка для их GEMM не важна).
    fn from_cpu_bf16_rows(
        &self,
        data: &[half::bf16],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        self.from_cpu_bf16(data, shape)
    }

    /// Upload int8 weights with a per-channel fp32 scale (GEMM storage).
    /// Default: dequantize to f32.
    /// Прочитать буфер как u32 (индексы MoE: id экспертов, записанные
    /// роутером на устройстве). Хранение — те же 4 байта на элемент, что у
    /// f32; тип буфера на бэкендах без U32-варианта остаётся f32.
    fn to_cpu_u32(&self, _t: &Tensor) -> Result<Vec<u32>, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "to_cpu_u32: бэкенд не умеет u32-буферы".into(),
        ))
    }

    /// Загрузить u32-буфер (индексы: id экспертов MoE, тесты). Дефолт —
    /// не поддержано: бэкенд без u32-буферов обязан сказать об этом.
    fn from_cpu_u32(&self, _data: &[u32], _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_u32: бэкенд не умеет u32-буферы".into(),
        ))
    }

    /// Загрузить упакованные квантованные веса СТРОКАМИ (row-major): строки
    /// идут подряд по `row_bytes`, блоки — как в GGUF. Нужно экспертам
    /// (gemv читает строки напрямую) и обобщённому dequant-GEMM: у
    /// специализированных хранилищ (Q4_K/Q6_K/Q8_0) байты переставлены в
    /// kb-major, и ядро `deq_elem` их читать не должно.
    fn from_cpu_packed(
        &self,
        _data: &[u8],
        _fmt: u32,
        _row_bytes: usize,
        _shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_packed: бэкенд не умеет упакованные веса".into(),
        ))
    }

    /// Поддерживает ли бэкенд быстрый W4A4 MoE через cuBLASLt FP4.
    fn supports_nvfp4_lt(&self) -> bool {
        false
    }

    /// Плотный NVFP4-вес (per-tensor scale + тайловые скейлы) для cuBLASLt
    /// FP4 GEMM; `Ok(None)` — бэкенд/форма не подходит (старый путь).
    fn from_bf16_dense_fp4(
        &self,
        _v: &[half::bf16],
        _rows: usize,
        _cols: usize,
    ) -> Result<Option<Tensor>, BackendError> {
        Ok(None)
    }

    /// Помечен ли вес как плотный FP4 (для группировки GEMM с общей активацией).
    fn dense_fp4_weight(&self, _w: &Tensor) -> bool {
        false
    }

    /// Плотные NVFP4 GEMM подряд с ОДНОЙ квантизацией активации `a`.
    /// `Ok(false)` — не поддержано/не все веса FP4 (вызывающий идёт gemm_nt).
    fn gemm_nt_dense_fp4_group(
        &self,
        _a: &Tensor,
        _weights: &[&Tensor],
        _outs: &[&Tensor],
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Быстрый prefill-MoE Qwen4 на cuBLASLt FP4 block-scaled (W4A4).
    /// `Ok(false)` — бэкенд/режим не подходит, вызывающий идёт общим путём.
    fn moe_experts_nvfp4_lt(
        &self,
        _req: &MoeLtRequest<'_>,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Поддерживает ли бэкенд fused combine+inject для данного контекста.
    fn moe_inject_fuse_supported(
        &self,
        _fuse: &MoeInjectFuse<'_>,
        _t: usize,
        _h: usize,
    ) -> bool {
        false
    }

    /// Эксперты MoE с дисковым тиром (Swiftlet-подход): тензор-хэндл, данные
    /// которого лежат в файле по `file_offset` и поднимаются по требованию
    /// (LRU-слоты, `pread` блобов). `slots` — вместимость кэша в экспертах.
    /// Форма `[n_experts·out_rows, k]`, `row_bytes` — шаг строки в файле.
    ///
    /// Дефолт — не поддержано: бэкенд без дискового тира обязан отказать
    /// громко, а не тянуть весь слой в память.
    fn from_experts_paged(
        &self,
        _path: &std::path::Path,
        _file_offset: u64,
        _fmt: u32,
        _row_bytes: usize,
        _shape: Vec<usize>,
        _n_experts: usize,
        _slots: usize,
    ) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_experts_paged: бэкенд не умеет дисковый тир экспертов".into(),
        ))
    }

    fn from_cpu_i8(
        &self,
        data: &[i8],
        scale: &[f32],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        // The int8 upload (rust-inference-speech::quant) packs kb-major:
        // block (kb, col) = 32 contiguous i8 at (kb·rows + col)·32, its
        // per-32-block scale at (kb·rows + col). The default dequant
        // mirrors the packing back into the standard row-major layout.
        let rows = shape[0];
        let per = shape[1..].iter().product::<usize>();
        let nblk = per / 32;
        let mut f32s = vec![0.0f32; rows * per];
        for r in 0..rows {
            for b in 0..nblk {
                let s = scale[b * rows + r];
                for j in 0..32 {
                    f32s[r * per + b * 32 + j] = data[(b * rows + r) * 32 + j] as f32 * s;
                }
            }
        }
        self.from_cpu_f32(&f32s, shape)
    }

    /// Плотные int8-веса row-major + скейлы на 32-блока row-major [rows, k/32].
    /// Дефолт раскрывает в f32 и грузит обычным путём (тестовый/QEMU бэкенд).
    fn from_cpu_i8_rows(
        &self,
        data: &[i8],
        scale: &[f32],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let rows = shape[0];
        let per = shape[1..].iter().product::<usize>();
        if rows == 0 || per == 0 || !per.is_multiple_of(32) {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_rows: shape {shape:?} не кратен 32 по последней оси"
            )));
        }
        let nblk = per / 32;
        if data.len() != rows * per || scale.len() != rows * nblk {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_rows: data {} scale {} для shape {shape:?}",
                data.len(),
                scale.len()
            )));
        }
        let mut f32s = vec![0.0f32; rows * per];
        for r in 0..rows {
            for b in 0..nblk {
                let s = scale[r * nblk + b];
                for j in 0..32 {
                    f32s[r * per + b * 32 + j] = data[r * per + b * 32 + j] as f32 * s;
                }
            }
        }
        self.from_cpu_f32(&f32s, shape)
    }

    /// Плотные int8-веса row-major + один f32-скейл на строку [rows].
    fn from_cpu_i8_row(
        &self,
        data: &[i8],
        scale: &[f32],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let rows = shape[0];
        let per = shape[1..].iter().product::<usize>();
        if rows == 0 || per == 0 || data.len() != rows * per || scale.len() != rows {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_row: data {} scale {} для shape {shape:?}",
                data.len(),
                scale.len()
            )));
        }
        let mut f32s = vec![0.0f32; rows * per];
        for r in 0..rows {
            let s = scale[r];
            for j in 0..per {
                f32s[r * per + j] = data[r * per + j] as f32 * s;
            }
        }
        self.from_cpu_f32(&f32s, shape)
    }

    /// Upload Q6_K packed weights (canonical llama.cpp layout — 210 bytes per
    /// 256-weight super-block; see `WeightFormat::Q6_K`). Only the CUDA
    /// backend stores the packed form; default: unsupported.
    fn from_cpu_q6k(&self, _data: &[u8], _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_q6k: only the CUDA backend stores packed Q6_K weights".into(),
        ))
    }

    /// Upload Q4_0 packed weights (canonical llama.cpp layout — 18 bytes per
    /// 32-weight block; see `WeightFormat::Int4`). Only the CUDA backend
    /// stores the packed form; default: unsupported.
    fn from_cpu_q4k(&self, _data: &[u8], _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_q4k: only the CUDA backend stores packed Q4_0 weights".into(),
        ))
    }

    /// Upload canonical Q4_K packed weights (llama.cpp block_q4_K — 144
    /// bytes per 256-weight super-block; GGUF Q4_K tensors). Only the CUDA
    /// backend stores the packed form; default: unsupported.
    fn from_cpu_q4kc(&self, _data: &[u8], _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_q4kc: only the CUDA backend stores packed Q4_K weights".into(),
        ))
    }

    /// Upload Q5_K packed weights (canonical llama.cpp layout — 176 bytes per
    /// 256-weight super-block). Only the CUDA backend stores the packed form.
    fn from_cpu_q5k(&self, _data: &[u8], _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_q5k: only the CUDA backend stores packed Q5_K weights".into(),
        ))
    }

    /// Upload Q3_K packed weights (canonical llama.cpp layout — 110 bytes per
    /// 256-weight super-block). Only the CUDA backend stores the packed form.
    fn from_cpu_q3k(&self, _data: &[u8], _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_q3k: only the CUDA backend stores packed Q3_K weights".into(),
        ))
    }

    /// Может ли бэкенд хранить GEMM-веса в f16 (halved VRAM/трафик)?
    /// Metal — да (кернелы gemm_nt_f16/bf16); CPU-референс — только f32.
    fn supports_f16_weights(&self) -> bool {
        false
    }

    /// KV storage format this backend's KV KERNELS actually implement.
    ///
    /// [`KvCache`](crate::nn::KvCache) coerces the requested format through
    /// this: the storage dtype must match the memory layout the kernels read
    /// and write, or every `kv_update` lays the values out in one dtype while
    /// `attn_ar` reads them in another. Metal is the case in point — its KV
    /// kernels are f32-only (`kv_update_f32`/`attn_ar_f32`; the true f16
    /// kernels are CUDA's `attn_ar_v4_f16f16`), so an f16-typed allocation
    /// left the f32 data with HALF the bytes it needs, and the attention ran
    /// off the end of the buffer past ~cap/2 rows. Default: as requested.
    fn supported_kv_format(&self, fmt: crate::dtype::KvFormat) -> crate::dtype::KvFormat {
        fmt
    }
    /// Стандартный rotate-half RoPE (HF/Qwen3): X (1, T, D) → Y, позиции
    /// pos..pos+T. CPU-референс — прямое вычисление; Metal — кернел.
    /// `yarn` — коррекция YaRN/линейного скалирования (см. [`crate::rope`]);
    /// `None`/тождество — прежний путь (частоты theta^(-2i/hd)).
    fn rope_standard(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        yarn: Option<&crate::rope::RopeYarn>,
    ) -> Result<Tensor, BackendError> {
        crate::backend::rope_host::rope_standard(self, x, pos, hd, theta, yarn)
    }
    /// Частичный RoPE с выбором парности: вращаются первые `n_rot` компонент
    /// каждой головы (частоты theta^(-2k/n_rot), k — индекс пары), хвост
    /// [n_rot, hd) копируется как есть. `n_rot == hd` — полный поворот.
    ///
    /// * `RopePairing::Halves` — пары (k, k+n_rot/2): llama.cpp
    ///   NEOX/MROPE/IMROPE (Qwen3/3.5, GLM-4.5), HF rotate_half;
    /// * `RopePairing::Adjacent` — пары (2k, 2k+1): llama.cpp
    ///   ROPE_TYPE_NORM (GLM-4/chatglm, GPT-J-стиль).
    ///
    /// Default — CPU-референс (CUDA наследует до пересборки PTX); Metal —
    /// кернел `rope_std_part_f32`.
    fn rope_partial(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        n_rot: usize,
        theta: f32,
        pairing: RopePairing,
    ) -> Result<Tensor, BackendError> {
        crate::backend::rope_host::rope_partial(self, x, pos, hd, n_rot, theta, pairing)
    }

    /// M-RoPE text (Qwen3-VL IMROPE, ТОЛЬКО текст): пары HALVES (i, i+hd/2),
    /// но e-секция (4-я позиция = 0 для текста) не ротируется. Категория
    /// пары i по llama.cpp IMROPE: sector = i % sum(sections):
    ///   sector % 3 == 0 && sector < 3*s0 → t (pos)
    ///   sector % 3 == 1 && sector < 3*s1 → h (pos)
    ///   sector % 3 == 2 && sector < 3*s2 → w (pos)
    ///   иначе → e (позиция 0 — без ротации).
    /// Для текста t=h=w=pos, поэтому ротируются все пары кроме e-категории.
    /// Default — CPU-референс; Metal — кернел.
    fn rope_mrope_text(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        sections: [usize; 4],
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        let xd = self.to_cpu_f32(x)?;
        let mut yd = vec![0.0f32; xd.len()];
        let half = hd / 2;
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let (s0, s1, s2) = (sections[0], sections[1], sections[2]);
        for tt in 0..tq {
            let p = (pos + tt) as f32;
            for h in 0..d / hd {
                for i in 0..half {
                    let sector = i % sect_dims;
                    let is_e = !((sector % 3 == 0 && sector < 3 * s0)
                        || (sector % 3 == 1 && sector < 3 * s1)
                        || (sector % 3 == 2 && sector < 3 * s2));
                    let inv = 1.0 / theta.powf(2.0 * i as f32 / hd as f32);
                    let idx = tt * d + h * hd + i;
                    if is_e {
                        yd[idx] = xd[idx];
                        yd[idx + half] = xd[idx + half];
                    } else {
                        let (c, s) = ((p * inv).cos(), (p * inv).sin());
                        let (x0, x1) = (xd[idx], xd[idx + half]);
                        yd[idx] = x0 * c - x1 * s;
                        yd[idx + half] = x0 * s + x1 * c;
                    }
                }
            }
        }
        self.from_cpu_f32(&yd, x.shape().to_vec())
    }

    /// M-RoPE (Qwen3-VL IMROPE, произвольные позиции на токен): pos4d —
    /// массив [tq*4] значений (t,h,w,e на токен; для текста t=h=w=pos, e=0;
    /// для картинки по llama.cpp mtmd: t=pos_0, h=pos_0+i/nx, w=pos_0+i%nx).
    /// Категория пары i — как в rope_mrope_text (mod-3 сектор); e-категория
    /// не ротируется. Default — CPU-референс; Metal — кернел rope_mrope_f32.
    fn rope_mrope(
        &self,
        x: &Tensor,
        pos4d: &[u32],
        hd: usize,
        theta: f32,
        sections: [usize; 4],
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        // Q27: release builds must not rely on debug_assert — a short pos4d
        // would index OOB below (panic inside the default impl).
        if pos4d.len() != tq * 4 {
            return Err(BackendError::Shape(format!(
                "rope_mrope: pos4d {} != tq·4 {}",
                pos4d.len(),
                tq * 4
            )));
        }
        let xd = self.to_cpu_f32(x)?;
        let mut yd = vec![0.0f32; xd.len()];
        let half = hd / 2;
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let (s0, s1, s2) = (sections[0], sections[1], sections[2]);
        for tt in 0..tq {
            let (pt, ph, pw) = (
                pos4d[tt * 4] as f32,
                pos4d[tt * 4 + 1] as f32,
                pos4d[tt * 4 + 2] as f32,
            );
            for h in 0..d / hd {
                for i in 0..half {
                    let sector = i % sect_dims;
                    let (is_e, p) = if sector % 3 == 0 && sector < 3 * s0 {
                        (false, pt)
                    } else if sector % 3 == 1 && sector < 3 * s1 {
                        (false, ph)
                    } else if sector % 3 == 2 && sector < 3 * s2 {
                        (false, pw)
                    } else {
                        (true, 0.0)
                    };
                    let inv = 1.0 / theta.powf(2.0 * i as f32 / hd as f32);
                    let idx = tt * d + h * hd + i;
                    if is_e {
                        yd[idx] = xd[idx];
                        yd[idx + half] = xd[idx + half];
                    } else {
                        let (c, s) = ((p * inv).cos(), (p * inv).sin());
                        let (x0, x1) = (xd[idx], xd[idx + half]);
                        yd[idx] = x0 * c - x1 * s;
                        yd[idx + half] = x0 * s + x1 * c;
                    }
                }
            }
        }
        self.from_cpu_f32(&yd, x.shape().to_vec())
    }

    /// Deepstack (Qwen3-VL): y[t] = x[t] + embd[t+shift] (для t+shift < T).
    fn deepstack(&self, x: &Tensor, embd: &Tensor, shift: usize) -> Result<Tensor, BackendError> {
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let xv = self.to_cpu_f32(x)?;
        let ev = self.to_cpu_f32(embd)?;
        let mut y = xv.clone();
        for tt in 0..t {
            let src = tt + shift;
            if src < t {
                for dd in 0..d {
                    y[tt * d + dd] += ev[src * d + dd];
                }
            }
        }
        self.from_cpu_f32(&y, vec![b, t, d])
    }

    // ── Ф9.4: гибрид Qwen3.5/3.8 (Gated DeltaNet) ──
    // Эталон — llama.cpp (qwen35.cpp, delta-net-base.cpp, CPU-опы ggml
    // ssm_conv / gated_delta_net). Default-реализации — CPU-референс
    // (оракул юнит-тестов кернелов); Metal переопределяет кернелами.

    /// Causal depthwise conv1d со стейтом (ggml_ssm_conv над [state | x] по
    /// времени канала). x [T, C] (любой ранг с последней осью C), w [C, K],
    /// state [C, K-1] (слот j — токен t-(K-1)+j) → (y [T, C], новый state).
    fn gdn_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        crate::backend::gdn_host::conv(self, x, w, state)
    }

    /// L2-нормировка голов (build_gdn_l2_norm): y = x / sqrt(Σx² + eps) по
    /// каждому отрезку длины `hd` последней оси.
    fn gdn_l2norm(&self, x: &Tensor, hd: usize, eps: f32) -> Result<Tensor, BackendError> {
        let xv = self.to_cpu_f32(x)?;
        let mut y = vec![0.0f32; xv.len()];
        for (row, out) in xv.chunks_exact(hd).zip(y.chunks_exact_mut(hd)) {
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() + eps).sqrt();
            for (o, v) in out.iter_mut().zip(row) {
                *o = v * inv;
            }
        }
        self.from_cpu_f32(&y, x.shape().to_vec())
    }

    /// Fused GDN-хвост decode-шага (t=1): causal conv (K тапов из
    /// [state | x]) → silu → split [q | k | v], где q и k нормированы по
    /// головам длины `hd` (v — без нормировки), + сдвиг conv-стейта.
    /// Возврат — (y [C] = q|k|v, new_state [C, K-1]). Арифметика каждого
    /// выхода побитово равна цепочке gdn_conv → silu → slice → gdn_l2norm.
    #[allow(clippy::too_many_arguments)]
    fn gdn_conv_silu_split_norm(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
        c: usize,
        k: usize,
        hd: usize,
        qk: usize,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        crate::backend::gdn_host::conv_silu_split_norm(self, x, w, state, c, k, hd, qk, eps)
    }

    /// Гейты GDN: BA [T, 2Hv] — склеенный выход одной GEMM (alpha = BA[t·2H+h],
    /// beta = BA[t·2H+H+h]); g = softplus(alpha + dt_bias)·a (a = −exp(A_log)
    /// уже в GGUF), beta = sigmoid(beta_raw).
    fn gdn_gates(
        &self,
        ba: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let bav = self.to_cpu_f32(ba)?;
        let (dv, aa) = (self.to_cpu_f32(dt_bias)?, self.to_cpu_f32(a)?);
        let h = dv.len();
        let mut g = vec![0.0f32; bav.len() / 2];
        let mut b = vec![0.0f32; bav.len() / 2];
        for i in 0..g.len() {
            let (t, hh) = (i / h, i % h);
            let row = &bav[t * 2 * h..];
            let x = row[hh] + dv[hh];
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            g[i] = sp * aa[hh];
            b[i] = 1.0 / (1.0 + (-row[h + hh]).exp());
        }
        let mut gs = ba.shape().to_vec();
        let l = gs.len();
        gs[l - 1] = h;
        Ok((
            self.from_cpu_f32(&g, gs.clone())?,
            self.from_cpu_f32(&b, gs)?,
        ))
    }

    /// Гейты GDN по построчной раскладке `ba [t, 2·Hv]` ([a | b] в строке):
    /// g = softplus(ba_a + dt_bias)·a, beta = sigmoid(ba_b).
    fn gdn_gates_row(
        &self,
        ba: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        self.gdn_gates_row_default(ba, dt_bias, a)
    }

    fn gdn_gates_row_default(
        &self,
        ba: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let bav = self.to_cpu_f32(ba)?;
        let (dv, aa) = (self.to_cpu_f32(dt_bias)?, self.to_cpu_f32(a)?);
        let h = dv.len();
        if h == 0 || bav.len() % (2 * h) != 0 {
            return Err(BackendError::Shape("gdn_gates_row: форма ba".into()));
        }
        let rows = bav.len() / (2 * h);
        let mut g = vec![0.0f32; rows * h];
        let mut b = vec![0.0f32; rows * h];
        for i in 0..rows * h {
            let (t, hh) = (i / h, i % h);
            let row = &bav[t * 2 * h..];
            let x = row[hh] + dv[hh];
            let sp = if x > 20.0 { x } else { (1.0 + x.exp()).ln() };
            g[i] = sp * aa[hh];
            b[i] = 1.0 / (1.0 + (-row[h + hh]).exp());
        }
        Ok((
            self.from_cpu_f32(&g, vec![rows, h])?,
            self.from_cpu_f32(&b, vec![rows, h])?,
        ))
    }

    /// Рекуррентный gated delta rule с маппингом голов Qwen4
    /// (repeat_interleave: v-голова h → q/k-голова h / (hv/hk)), в отличие от
    /// ggml-опа (`h % hk`). q/k уже l2-нормированы, масштаб q — внутри.
    /// state [hv, v_dim, k_dim] транспонированный; возврат — (out [t, hv, v_dim], state).
    fn gdn_delta_rule_rpt(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _g: &Tensor,
        _beta: &Tensor,
        _state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        crate::backend::gdn_host::delta_rule_rpt(self, _q, _k, _v, _g, _beta, _state)
    }

    /// Рекуррентный gated delta rule (ggml_gated_delta_net). q/k [T, Hk, S],
    /// v [T, Hv, S], g/b [T, Hv]; state [Hv, S, S] ТРАНСПОНИРОВАН как в ggml
    /// (s[j·S + i] = S[i][j]). Голова q/k для v-головы h — h % Hk. Возврат —
    /// (out [T, Hv, S], новый state); Metal обновляет стейт на месте.
    fn gdn_delta_rule(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        b: &Tensor,
        state: &Tensor,
        hk: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        crate::backend::gdn_host::delta_rule(self, q, k, v, g, b, state, hk)
    }

    /// Bulk-хвост GDN на B слотов (`t=1`, декод): conv+silu со стейтами
    /// на месте → l2norm q/k по головам → delta-rule, всё за минимум
    /// запусков, стейты слотов — массивом указателей.
    ///
    /// Default — `Ok(false)`: вызывающий идёт по-слотовым путём. CUDA
    /// переопределяет (три запуска на слой вместо 2·B мелких).
    #[allow(clippy::too_many_arguments)]
    fn gdn_batch_tail(
        &self,
        _qkv: &Tensor,
        _conv_w: &Tensor,
        _conv_states: &[&Tensor],
        _ssm_states: &[&Tensor],
        _gate: &Tensor,
        _beta: &Tensor,
        _out: &Tensor,
        _geom: &GdnBatchGeom,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Qwen4 GDN-хвост одним вызовом: conv+silu+новый conv-стейт, l2norm
    /// q/k на месте, delta-rule по упакованному q|k|v с обновлением ssm
    /// НА МЕСТЕ. Возврат `Some((out [t,hv,vd], new_conv_state))` или `None`
    /// (бэкенд не умеет — общий путь).
    #[allow(clippy::too_many_arguments)]
    fn gdn_qwen4_tail(
        &self,
        _proj: &Tensor,
        _conv_w: &Tensor,
        _conv_state: &Tensor,
        _ssm_state: &Tensor,
        _ssm_out: &Tensor,
        _g: &Tensor,
        _beta: &Tensor,
        _t: usize,
        _conv_dim: usize,
        _conv_k: usize,
        _k_dim: usize,
        _nk: usize,
        _hv: usize,
        _eps: f32,
    ) -> Result<Option<(Tensor, Tensor)>, BackendError> {
        Ok(None)
    }

    /// Qwen4: RMSNorm по головам (вес 1+w) + частичный rotate-half RoPE
    /// одним кернелом. `Ok(false)` — не поддержано.
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_rope_head(
        &self,
        _x: &Tensor,
        _w: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _heads: usize,
        _hd: usize,
        _rot: usize,
        _eps: f32,
        _one_plus: bool,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// То же, но вход `x` — строки со шагом `in_stride` и смещением `in_off`
    /// (без копии среза из объединённой проекции [q|gate]).
    #[allow(clippy::too_many_arguments)]
    fn rmsnorm_rope_head_strided(
        &self,
        _x: &Tensor,
        _w: &Tensor,
        _cos: &Tensor,
        _sin: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _heads: usize,
        _hd: usize,
        _rot: usize,
        _eps: f32,
        _one_plus: bool,
        _in_stride: usize,
        _in_off: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Гейтовая RMS-норма GDN: y = rmsnorm(x)·w·silu(z) по отрезкам длины
    /// hd = w.len() последней оси (x и z одной формы).
    fn gdn_norm_gated(
        &self,
        x: &Tensor,
        z: &Tensor,
        w: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        let (xv, zv, wv) = (
            self.to_cpu_f32(x)?,
            self.to_cpu_f32(z)?,
            self.to_cpu_f32(w)?,
        );
        let hd = wv.len();
        let mut y = vec![0.0f32; xv.len()];
        for r in 0..xv.len() / hd {
            let row = &xv[r * hd..(r + 1) * hd];
            let inv = 1.0 / (row.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps).sqrt();
            for i in 0..hd {
                let zz = zv[r * hd + i];
                y[r * hd + i] = row[i] * inv * wv[i] * (zz / (1.0 + (-zz).exp()));
            }
        }
        self.from_cpu_f32(&y, x.shape().to_vec())
    }

    // ── Inkling-2 (циклический MoE; ADR-ИНК-1, задача
    // inkling_2_mini_na_gpu_klastere_iz_4_telefonov, этап 1.3) ──
    //
    // Суита операций одного посещения слоя. Контракт — семантика
    // принятого host-f32 оракула `plugins::inkling` (golden 1/2/3
    // прохода); паритет опа с оракулом держат тесты в `plugins/inkling`.
    // Гейт внимания (sigmoid(attn_gate) ⊙ o) отдельного опа не имеет —
    // композиция `sigmoid` + `mul`.
    //
    // Все входы/выходы f32, time-major: строки — токены. Ссылки на строки
    // кода llama.cpp v1.1.0 — `inkling2.cpp`.

    /// Таблица относительных позиций [(X+1)·h, T]: строка (x·h+hh) — бин
    /// дистанции x для головы hh: Σ_r bias[x·nr+r]·r[t, hh·nr+r] −
    /// sink[t, hh]; последний бин x = `x_ext` — зажим «дальше окна/полного
    /// охвата» (только −sink). `r` [T, h·nr] — уже клипнутые проекции rel
    /// (l2_clip с rel_clip); `sink` [T, h]. inkling2.cpp:190-205.
    fn inkling_rel_table(
        &self,
        r: &Tensor,
        bias: &Tensor,
        sink: &Tensor,
        nr: usize,
        x_ext: usize,
    ) -> Result<Tensor, BackendError> {
        crate::backend::inkling_host::rel_table(self, r, bias, sink, nr, x_ext)
    }

    /// Depthwise причинная свёртка с состоянием и опциональными
    /// динамическими кранами (только K/V на full-слоях):
    /// `y[t,i] = Σ_j w[i,j]·xp[i,t+j] (+ Σ_lag dyn[lag·hkv+head, t] ·
    /// xp[i, t+k−1−lag])`, где xp = [state | x], head = i / (c/hkv);
    /// результат `(x + y) / sqrt(k + k_dyn + 1)`. Возврат — (y [T, c],
    /// новое состояние [c, k−1] = последние k−1 столбцов xp).
    /// inkling2.cpp:214-238; норм-знаменатель — inkling2.cpp:230.
    fn inkling_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        crate::backend::inkling_host::conv(self, x, w, dyn_taps, state)
    }

    /// Свёртка по ОКНУ входа: `x` [T, xstride], берём столбцы
    /// `[xoff, xoff + c)`, где `c = w.shape()[0]`. Нужна слитным проекциям
    /// k‖v (без вид-тензоров со смещением). Дефолт — вырезать окно через хост
    /// (CPU/CUDA; OpenCL считает окно прямо в ядре).
    #[allow(clippy::too_many_arguments)]
    fn inkling_conv_off(
        &self,
        x: &Tensor,
        xoff: usize,
        xstride: usize,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (t, c) = (x.shape()[0], w.shape()[0]);
        let row = x.shape()[1];
        if xstride != row || xoff + c > row {
            return Err(BackendError::Shape(format!(
                "inkling_conv_off: окно [{xoff}, {xoff}+{c}) при xstride={xstride}, ширина x={row}"
            )));
        }
        if xoff == 0 && c == row {
            return self.inkling_conv(x, w, dyn_taps, state);
        }
        let xv = self.to_cpu_f32(x)?;
        let mut win = vec![0.0f32; t * c];
        for tt in 0..t {
            for ch in 0..c {
                win[tt * c + ch] = xv[tt * row + xoff + ch];
            }
        }
        let sl = self.from_cpu_f32(&win, vec![t, c])?;
        self.inkling_conv(&sl, w, dyn_taps, state)
    }

    /// Fused-путь SWA: свёртка K и V из общего входа `x` (окна `[xoff_k/xoff_v,
    /// +hkv·d)`) + пост-обработка (QK-клип K, rmsnorm_head V с весом
    /// `v_weight`) + запись в KV-кэш одним проходом. Возвращает новые
    /// состояния свёрток; кэш `kck`/`vck` обновляется на месте.
    /// Дефолт — прежние три шага (conv K/V + inkling_post_kv_cache).
    #[allow(clippy::too_many_arguments)]
    fn inkling_conv_kv_post_cache(
        &self,
        x: &Tensor,
        xoff_k: usize,
        xoff_v: usize,
        xstride: usize,
        k_conv: &Tensor,
        v_conv: &Tensor,
        state_k: &Tensor,
        state_v: &Tensor,
        v_weight: &Tensor,
        kck: &Tensor,
        vck: &Tensor,
        hkv: usize,
        d: usize,
        pos0: usize,
        clip_t: f32,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (kc, kstate) = self.inkling_conv_off(x, xoff_k, xstride, k_conv, None, state_k)?;
        let (vc, vstate) = self.inkling_conv_off(x, xoff_v, xstride, v_conv, None, state_v)?;
        self.inkling_post_kv_cache(
            &kc, &vc, v_weight, kck, vck, hkv, d, clip_t, eps, pos0,
        )?;
        Ok((kstate, vstate))
    }

    /// Свёртка с опциональным остатком ПОСЛЕ нормировки: `y = conv(x) + add`.
    /// Дефолт — conv + отдельный add; OpenCL склеивает в одно ядро.
    fn inkling_conv_add(
        &self,
        x: &Tensor,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
        add: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (y, ns) = self.inkling_conv(x, w, dyn_taps, state)?;
        match add {
            Some(a) => {
                let out = self.zeros(y.shape().to_vec())?;
                self.add(&y, a, &out)?;
                Ok((out, ns))
            }
            None => Ok((y, ns)),
        }
    }

    /// Cross-pass управление (гейты цикла): z = W_down · [rms(cur); rms(msg)]
    /// (eps 1e-6, без веса), `out = cur − tanh(W_forget·z)⊙cur +
    /// tanh(W_gain·z)⊙msg`. Формы: cur/msg [T, e], down [rank, 2e],
    /// gain/forget [e, rank]. ВНИМАНИЕ: forget БЕЗ отрицания до tanh —
    /// знак из inkling2.cpp:255-265 (приёмка 1.2: лишний минус стоил
    /// расходимости проходов 2+).
    fn inkling_control(
        &self,
        cur: &Tensor,
        msg: &Tensor,
        down: &Tensor,
        gain: &Tensor,
        forget: &Tensor,
    ) -> Result<Tensor, BackendError> {
        crate::backend::inkling_host::control(self, cur, msg, down, gain, forget)
    }

    /// Depth-mix стека блоков: состояния = rms_norm(b) по каждому блоку
    /// (eps 1e-6, без веса, ось E), веса = softmax_s(<state_s, query_q> /
    /// sqrt(E)) по состояниям, запрос БЕЗ нормировки; выход — взвешенная
    /// сумма нормированных состояний. Формы: states [n_s, T, E] (time-major
    /// на состояние), query [nq, E] (запрос общий на все токены, как
    /// S @ queryᵀ в эталоне) → out [nq, T, E]; `pick = Some(p)` — вернуть
    /// только запрос p как [T, E] (уходит от смещённых видов на устройстве);
    /// нормировка rms_nw по E внутри каждого токена. inkling2.cpp:176-206.
    fn inkling_mix(
        &self,
        states: &Tensor,
        query: &Tensor,
        pick: Option<usize>,
    ) -> Result<Tensor, BackendError> {
        crate::backend::inkling_host::mix(self, states, query, pick)
    }

    /// Собрать стек block-start'ов и текущее состояние в буфер `[ns, t, e]`
    /// (новейший блок первым, текущее — последним), как ждёт `inkling_mix`.
    /// Дефолт — `kv_update` на каждый блок (по запуску на блок); OpenCL
    /// переопределяет одним ядром (на Adreno запуск через libhybris дорог).
    fn inkling_stack_blocks(
        &self,
        blocks: &[(usize, Tensor)],
        cur: &Tensor,
        t: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        let nb = blocks.len();
        let ns = nb + 1;
        let buf = self.zeros(vec![1, ns, t * e])?;
        for (si, (_, m)) in blocks.iter().enumerate() {
            let src = m.view(vec![1, 1, t * e]);
            self.kv_update(&buf, &src, nb - 1 - si)?;
        }
        let src = cur.view(vec![1, 1, t * e]);
        self.kv_update(&buf, &src, ns - 1)?;
        Ok(buf.view(vec![ns, t, e]))
    }

    /// Depth-mix по стеку block-start'ов и текущему состоянию без сборки
    /// промежуточного буфера. Дефолт — `inkling_stack_blocks` + `inkling_mix`;
    /// OpenCL склеивает всё в одно ядро (`mix_fused`).
    fn inkling_mix_stacked(
        &self,
        blocks: &[(usize, Tensor)],
        cur: &Tensor,
        query: &Tensor,
        pick: Option<usize>,
    ) -> Result<Tensor, BackendError> {
        let t = cur.shape()[0];
        let e = *cur.shape().last().unwrap_or(&0);
        let states = self.inkling_stack_blocks(blocks, cur, t, e)?;
        self.inkling_mix(&states, query, pick)
    }

    /// Depth-mix + rmsnorm одним опом (OpenCL: `mix_norm_fused`).
    /// Дефолт — `inkling_mix_stacked` + `rmsnorm`; нужен для этапов 1/5,
    /// когда после mix нет control-прохода.
    #[allow(clippy::too_many_arguments)]
    fn inkling_mix_norm_stacked(
        &self,
        blocks: &[(usize, Tensor)],
        cur: &Tensor,
        query: &Tensor,
        pick: usize,
        norm: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        let mixed = self.inkling_mix_stacked(blocks, cur, query, Some(pick))?;
        let t = mixed.shape()[0];
        let e = mixed.shape()[1];
        if norm.numel() != e {
            return Err(BackendError::Shape(format!(
                "inkling_mix_norm_stacked: norm {} != e={e}",
                norm.numel()
            )));
        }
        let y = self.zeros(vec![t, e])?;
        self.rmsnorm(&mixed, norm, &y, eps)?;
        Ok(y)
    }

    /// Внимание Inkling: GQA + относительная таблица + SINK-логит 0 +
    /// окно (SWA-слои, в том числе НА ДЕКОДЕ — ревью О4).
    ///
    /// * `q` [T, h·d] — уже клипнутые и (на full-слоях) tau-умноженные
    ///   запросы; `k`/`v` — кэш (g = hkv·d), читаются строки 0..`s_keys`
    ///   (кэш может быть длиннее: view не нужен);
    /// * `table` [(X+1)·h, T] — из [`Backend::inkling_rel_table`]; бин
    ///   дистанции x = min(dist, x_ext);
    /// * `window` — Some(W) для SWA-слоя: видны ключи dist < W; None —
    ///   полный охват.
    ///
    /// Логит ключа: q·k/√d + table[бин·h+hh, t]; sinks уже в таблице
    /// (последний бин), а неявный sink-логит 0 участвует в softmax:
    /// Fused-внимание по слитной проекции `src [T, srcstride]`:
    /// столбцы `[0, h·d)` — сырой q, `[h·d, h·d + h·nr)` — сырой rel,
    /// `sink_off + hh` — сырой sink (без клипа и без rel-таблицы).
    /// Дефолт — честный отказ: вызывающий идёт старым путём (clip + rel_table
    /// + inkling_attn).
    fn inkling_attn_bundle(
        &self,
        _req: &InklingAttnBundle<'_>,
    ) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "inkling_attn_bundle: fused-attention по слитной проекции не поддержан".into(),
        ))
    }

    /// `p = exp(s − m) / (Σ exp(s − m) + exp(−m))`, m = max(0, max s).
    /// inkling2.cpp:267-320.
    #[allow(clippy::too_many_arguments)]
    fn inkling_attn(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        table: &Tensor,
        h: usize,
        hkv: usize,
        d: usize,
        x_ext: usize,
        pos0: usize,
        t: usize,
        window: Option<usize>,
        s_keys: usize,
    ) -> Result<Tensor, BackendError> {
        crate::backend::inkling_host::attn(self, q, k, v, table, h, hkv, d, x_ext, pos0, t, window, s_keys)
    }

    fn rope_imrope_text(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        sections: [usize; 4],
        n_rot: usize,
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        let xd = self.to_cpu_f32(x)?;
        let mut yd = xd.clone();
        let half = n_rot / 2;
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let (s0, s1, s2) = (sections[0], sections[1], sections[2]);
        for tt in 0..tq {
            for h in 0..d / hd {
                for i in 0..half {
                    let sector = i % sect_dims;
                    let is_e = !((sector % 3 == 0 && sector < 3 * s0)
                        || (sector % 3 == 1 && sector < 3 * s1)
                        || (sector % 3 == 2 && sector < 3 * s2));
                    let p = if is_e { 0.0 } else { (pos + tt) as f32 };
                    let inv = theta.powf(-2.0 * i as f32 / n_rot as f32);
                    let (c, s) = ((p * inv).cos(), (p * inv).sin());
                    let idx = tt * d + h * hd + i;
                    let (x0, x1) = (xd[idx], xd[idx + half]);
                    yd[idx] = x0 * c - x1 * s;
                    yd[idx + half] = x0 * s + x1 * c;
                }
            }
        }
        self.from_cpu_f32(&yd, x.shape().to_vec())
    }

    /// Download a tensor to host memory.
    fn to_cpu_f32(&self, t: &Tensor) -> Result<Vec<f32>, BackendError>;

    /// Download fp16 storage to host memory (the f16 KV cache; f16 weights).
    ///
    /// `to_cpu_f32` cannot be reused for this: it REFUSES f16 storage by
    /// design (reading the buffer as f32 returns garbage), and backends whose
    /// `from_cpu_f16` widens to f32 (CPU) never report an f16 tensor anyway.
    /// Default: unsupported — backends that keep true f16 storage override it.
    /// The KV-roll defaults ([`kv_shifted`](Backend::kv_shifted) /
    /// [`kv_rerotated`](Backend::kv_rerotated)) are the only consumers.
    fn to_cpu_f16(&self, _t: &Tensor) -> Result<Vec<half::f16>, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "to_cpu_f16: backend does not expose fp16 storage".into(),
        ))
    }

    /// Activation compute dtype for GEMMs (the plan's activation axis:
    /// `TTS_ACTIVATION`/`STT_ACTIVATION` = fp32 | fp16 | bf16, default fp32).
    /// Backends that keep activations in a fixed dtype ignore it; the CUDA
    /// backend casts the GEMM A-operand accordingly (fp16/bf16: half-width
    /// A traffic; fp32: reference precision). Default: no-op.
    fn set_activation_dtype(&self, _d: Dtype) -> Result<(), BackendError> {
        Ok(())
    }

    // ── batching ──
    /// Start accumulating GPU kernels into ONE command buffer: many small
    /// ops (wake word, VAD) pay per-op commit+wait sync otherwise, which
    /// makes them slower than the audio arrives (observed: ~97 ms per 80 ms
    /// wake window — the engine could never keep up with the mic). Nested
    /// calls are allowed; [`Self::end_batch`] must be paired per call.
    /// Defaults are no-ops — only backends with per-op GPU sync (Metal)
    /// implement this.
    fn begin_batch(&self) -> Result<(), BackendError> {
        Ok(())
    }

    /// Дождаться завершения всей очереди устройства. Нужен диагностике
    /// (секции профайлера без него показывают только время запусков) и
    /// тестам; default — no-op для бэкендов без асинхронной очереди.
    fn synchronize(&self) -> Result<(), BackendError> {
        Ok(())
    }

    /// Отправить очередь на устройство без ожидания (clFlush): даёт
    /// перекрыть локальный GPU-счёт с сетевым обменом EP. Default — no-op.
    fn flush(&self) -> Result<(), BackendError> {
        Ok(())
    }

    /// N (iter-10): exact top-k over the FULL penalty pipeline of one logits
    /// row (the TTS slow-AR sampler): per-occurrence repetition penalty
    /// (logit>0 ? /=pen^count : *=pen^count), RAS window penalty (−ras·(cnt−1)
    /// for tokens repeated within the last `ras_window` of history),
    /// semantic bias add, temperature division, then the top-k (index,
    /// probability) pairs sorted descending — probabilities use the
    /// FULL-vocab softmax denominator, so the caller reproduces the
    /// reference `top_p_sample_vec` exactly with only the RNG draw over ≤ k
    /// candidates. `logits` is the last row of the LM head output (still on
    /// the device on CUDA — only the k window + denominator come back).
    /// Default: the exact host reference computation.
    #[allow(clippy::too_many_arguments)]
    fn penalized_topk(
        &self,
        logits: &Tensor,
        bias: &Tensor,
        history: &[u32],
        rep_penalty: f32,
        ras_penalty: f32,
        ras_window: usize,
        temperature: f32,
        k: usize,
    ) -> Result<Vec<(u32, f32)>, BackendError> {
        let v = logits.shape()[logits.shape().len() - 1];
        // N (plan 7.3): fused host path — the penalties mutate the
        // downloaded row IN PLACE (the old code cloned it into `pen`), and
        // the exp/sum/candidates build is ONE pass (the old code
        // materialized exp_vals, summed it, then built indexed). Same float
        // ops in the same order — bit-identical results, ~2 fewer full
        // passes and ~2 fewer 4·v allocations per token.
        let mut pen = self.to_cpu_f32(logits)?;
        let bv = self.to_cpu_f32(bias)?;
        if rep_penalty != 1.0 {
            for &t in history {
                let idx = t as usize;
                if idx < pen.len() {
                    if pen[idx] > 0.0 {
                        pen[idx] /= rep_penalty;
                    } else {
                        pen[idx] *= rep_penalty;
                    }
                }
            }
        }
        if ras_penalty != 1.0 && history.len() >= 2 {
            let ws = history.len().saturating_sub(ras_window);
            let mut counts: std::collections::HashMap<u32, u32> = std::collections::HashMap::new();
            for &t in &history[ws..] {
                *counts.entry(t).or_insert(0) += 1;
            }
            for (&t, &c) in &counts {
                if c > 1 {
                    let idx = t as usize;
                    if idx < pen.len() {
                        pen[idx] -= ras_penalty * (c - 1) as f32;
                    }
                }
            }
        }
        for i in 0..pen.len().min(bv.len()) {
            pen[i] += bv[i];
        }
        if temperature != 1.0 {
            for l in pen.iter_mut() {
                *l /= temperature;
            }
        }
        let max = pen.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        // Sequential exp + running sum (identical summation order to the old
        // exp_vals-then-sum, so the fallback trigger and probs are unchanged).
        let mut indexed: Vec<(usize, f32)> = Vec::with_capacity(v);
        indexed.extend(pen.iter().enumerate().map(|(i, &l)| {
            let e = (l - max).exp();
            sum += e;
            (i, e)
        }));
        if !sum.is_finite() || sum <= 0.0 {
            // Reference fallback: uniform over the vocab (unreachable with
            // the TTS temperature=1 path; kept for parity).
            let p = 1.0 / v.max(1) as f32;
            return Ok((0..k.min(v.max(1))).map(|i| (i as u32, p)).collect());
        }
        for (_, e) in indexed.iter_mut() {
            *e /= sum;
        }
        let kk = k.min(indexed.len());
        if kk < indexed.len() {
            let (head, pivot, _) =
                indexed.select_nth_unstable_by(kk - 1, |a, b| b.1.total_cmp(&a.1));
            let mut window: Vec<(usize, f32)> = head.to_vec();
            window.push(*pivot);
            window.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            Ok(window.into_iter().map(|(i, p)| (i as u32, p)).collect())
        } else {
            indexed.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));
            Ok(indexed.into_iter().map(|(i, p)| (i as u32, p)).collect())
        }
    }
    /// Flush the pending batch (one commit+wait) and leave batch mode.
    fn end_batch(&self) -> Result<(), BackendError> {
        Ok(())
    }
    /// Diagnostics: how many batches were opened (tests assert that
    /// latency-sensitive paths — the wake word — actually batch).
    fn batch_enter_count(&self) -> u64 {
        0
    }

    // ── gemm ──
    /// C (M,N) = A (M,K) · B (K,N).
    fn gemm(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError>;
    /// C (M,N) = A (M,K) · Bᵀ (N,K).
    fn gemm_nt(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError>;

    /// C (M,N) = A (M,K) · Bᵀ (N,K), где N-строки берутся из B начиная со
    /// строки `row_off` (слитные проекции внимания). Дефолт — полный B или
    /// честный отказ.
    fn gemm_nt_rows(
        &self,
        a: &Tensor,
        b: &Tensor,
        row_off: usize,
        n_rows: usize,
        c: &Tensor,
    ) -> Result<(), BackendError> {
        if row_off == 0 && b.shape().first().copied() == Some(n_rows) {
            return self.gemm_nt(a, b, c);
        }
        Err(BackendError::UnsupportedFormat(
            "gemm_nt_rows: срез строк тензора не поддержан этим бэкендом".into(),
        ))
    }

    /// Поддерживает ли бэкенд слитную проекцию внимания (q‖rel‖sink‖k‖v) и
    /// fused-attention по ней. Только OpenCL (см. `inkling_attn_bundle`).
    fn supports_attn_bundle(&self) -> bool {
        false
    }

    /// Upload квантованных весов (Q4_0/Q8_0/Q4_K/Q6_K) из сырых GGUF-байтов.
    /// Default (CPU/CUDA-оракул): деквант → f32; Metal — нативный формат.
    fn from_quantized(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        let tmp = crate::weights_map::WeightTensor {
            name: "q".into(),
            shape: shape.iter().map(|&d| d as u64).collect(),
            format,
            offset: 0,
            data,
        };
        // Q26: reject unsupported formats HERE with an Err — the old path
        // fell into dequant_f32's `unimplemented!()` (a panic from a pub
        // path reachable with a malformed checkpoint).
        if matches!(
            format,
            crate::dtype::WeightFormat::Int4 | crate::dtype::WeightFormat::Nf4
        ) {
            return Err(BackendError::UnsupportedFormat(format!(
                "from_quantized: {format:?} dequant not implemented"
            )));
        }
        let f = crate::weights_map::dequant_f32(&tmp);
        self.from_cpu_f32(&f, shape)
    }

    /// `y = sig ⊙ sigmoid(gemm_nt(a, b))` — гейт внимания Inkling: та же
    /// семантика, что `gemm_nt(a,b,gate)` + `sigmoid_mul(sig,&gate,y)`, но без
    /// промежуточного буфера gate на бэкендах с fused-эпилогом (OpenCL row-ядро).
    fn gemm_nt_sigmul(
        &self,
        a: &Tensor,
        b: &Tensor,
        sig: &Tensor,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let gate = self.zeros(y.shape().to_vec())?;
        self.gemm_nt(a, b, &gate)?;
        self.sigmoid_mul(sig, &gate, y)
    }

    /// Fused `attn_output` GEMM + post-conv (+остаток): `y, ns =
    /// conv_add(gemm_nt(x, w), w_conv, state, add)`. Дефолт — три шага;
    /// OpenCL на декоде (t=1) склеивает GEMM и свёртку в одно ядро.
    fn gemm_nt_conv_add(
        &self,
        x: &Tensor,
        w: &Tensor,
        w_conv: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (t, rows) = (x.shape()[0], w.shape()[0]);
        let wo = self.zeros(vec![t, rows])?;
        self.gemm_nt(x, w, &wo)?;
        self.inkling_conv_add(&wo, w_conv, None, state, add)
    }

    /// Загрузить квантованный тензор СЫРЫМИ байтами в РОДНОМ row-major
    /// порядке — для операций, читающих строки по одной (gather эмбеддингов,
    /// `embedding_quant`). Отличие от [`Self::from_quantized`]: тот вправе
    /// переложить суперблоки под GEMM (kb-major), после чего построчный доступ
    /// невозможен. Дефолт — обычный `from_quantized` (CPU/Metal/OpenCL хранят
    /// row-major и так).
    fn from_quantized_rowmajor(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        self.from_quantized(data, shape, format)
    }

    /// Transpose a 2D tensor (row-major (M,N) → (N,M)). Default: host
    /// round-trip — only the LoRA trainer uses it, on tiny tensors, so the
    /// Metal/CUDA backends inherit this without a kernel.
    fn transpose(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        if x.shape().len() != 2 {
            return Err(BackendError::Shape("transpose: 2D only".into()));
        }
        let (m, n) = (x.shape()[0], x.shape()[1]);
        let data = self.to_cpu_f32(x)?;
        let mut t = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                t[j * m + i] = data[i * n + j];
            }
        }
        self.from_cpu_f32(&t, vec![n, m])
    }

    // ── elementwise ──
    fn mul(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn add(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn sub(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn div(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn add_scalar(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError>;
    fn scale(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError>;
    /// Аргмакс по строкам логитов [T, V] и logsumexp каждой строки:
    /// `ids[t]` — первый максимум строки (порядок сравнений как у
    /// [`crate::inference::sampling::greedy_next`]: строго больше, не-конечные
    /// логиты → −∞), `lse[t] = log Σ exp(x − max)` по полному ряду.
    /// `history` + `penalty` — тот же штраф за повторы (один раз на уникальный
    /// токен), что у `greedy_next`; `None` — без штрафа (быстрый путь:
    /// ни одна строка логитов не скачивается на хост). Реализация по
    /// умолчанию — хостовая, побитово равная greedy_next.
    fn argmax_rows(
        &self,
        logits: &Tensor,
        history: Option<(&[u32], f32)>,
    ) -> Result<(Vec<u32>, Vec<f32>), BackendError> {
        let shape = logits.shape().to_vec();
        let v = *shape.last().unwrap_or(&0);
        let t = logits.numel() / v.max(1);
        let rows = self.to_cpu_f32(logits)?;
        let mut ids = Vec::with_capacity(t);
        let mut lse = Vec::with_capacity(t);
        let mut pen: Vec<f32> = Vec::new();
        for r in 0..t {
            let mut row = rows[r * v..(r + 1) * v].to_vec();
            if let Some((hist, penalty)) = history {
                crate::inference::sampling::apply_repetition_penalty_vec_unique(
                    &mut row, hist, penalty,
                );
            }
            let mut best: Option<(usize, f32)> = None;
            for (i, l) in row.iter().enumerate() {
                let l = if l.is_finite() { *l } else { f32::NEG_INFINITY };
                if best.is_none_or(|(_, bl)| l > bl) {
                    best = Some((i, l));
                }
            }
            let (bi, bv) = best.unwrap_or((0, f32::NEG_INFINITY));
            let mut sum = 0.0f32;
            if bv > f32::NEG_INFINITY {
                for l in &row {
                    if l.is_finite() {
                        sum += (l - bv).exp();
                    }
                }
            }
            pen.clear();
            ids.push(bi as u32);
            lse.push(if bv > f32::NEG_INFINITY {
                sum.ln()
            } else {
                f32::NEG_INFINITY
            });
        }
        Ok((ids, lse))
    }

    /// Построчная копия fp32 со сдвигом и шагом:
    /// `dst[(dst_row0+r)·dst_stride + dst_col0 + c] = src[r·cols + c]`.
    /// Сборка выходов extract-слоёв по блокам префилла и конкат фич драфтера
    /// (5 слоёв по последней оси) — на GPU. `src` читается как [rows, cols]
    /// от начала буфера (лишние строки не трогаются). Реализация по
    /// умолчанию — через хост (CPU-бэкенд): корректно, но медленно.
    #[allow(clippy::too_many_arguments)]
    fn copy_rows_into(
        &self,
        src: &Tensor,
        rows: usize,
        cols: usize,
        dst: Tensor,
        dst_row0: usize,
        dst_col0: usize,
        dst_stride: usize,
    ) -> Result<Tensor, BackendError> {
        if src.dtype() != Dtype::F32 {
            return Err(BackendError::UnsupportedFormat(
                "copy_rows_into: только fp32".into(),
            ));
        }
        let sv = self.to_cpu_f32(src)?;
        let mut dv = self.to_cpu_f32(&dst)?;
        for r in 0..rows {
            let s0 = r * cols;
            let d0 = (dst_row0 + r) * dst_stride + dst_col0;
            dv[d0..d0 + cols].copy_from_slice(&sv[s0..s0 + cols]);
        }
        self.from_cpu_f32(&dv, dst.shape().to_vec())
    }
    /// Построчная копия f32 с исходным смещением `src_row0` (DFlash:
    /// конкат слоёв из хвоста окна extract без полного CPU-круга).
    #[allow(clippy::too_many_arguments)]
    fn copy_rows_into_off(
        &self,
        src: &Tensor,
        src_row0: usize,
        rows: usize,
        cols: usize,
        dst: Tensor,
        dst_row0: usize,
        dst_col0: usize,
        dst_stride: usize,
    ) -> Result<Tensor, BackendError> {
        if src.dtype() != Dtype::F32 {
            return Err(BackendError::UnsupportedFormat(
                "copy_rows_into_off: только fp32".into(),
            ));
        }
        let sv = self.to_cpu_f32(src)?;
        let mut dv = self.to_cpu_f32(&dst)?;
        for r in 0..rows {
            let s0 = (src_row0 + r) * cols;
            let d0 = (dst_row0 + r) * dst_stride + dst_col0;
            if s0 + cols > sv.len() || d0 + cols > dv.len() {
                return Err(BackendError::Shape(
                    "copy_rows_into_off: выход за пределы буфера".into(),
                ));
            }
            dv[d0..d0 + cols].copy_from_slice(&sv[s0..s0 + cols]);
        }
        self.from_cpu_f32(&dv, dst.shape().to_vec())
            .map(|_| dst)
    }

    fn add_bias(&self, x: &Tensor, bias: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn sqrt(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn log(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn max_scalar(&self, x: &Tensor, y: &Tensor, floor: f32) -> Result<(), BackendError>;

    // ── activations ──
    fn relu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn leaky_relu_clip(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn sigmoid(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    /// `y = x · sigmoid(gate)` — гейт внимания Inkling одним проходом.
    /// Дефолт — два шага (sigmoid во временный, потом mul); бэкенд с ядром
    /// переопределяет, экономя запуск и буфер на КАЖДОЕ посещение.
    fn sigmoid_mul(&self, x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let tmp = self.zeros(x.shape().to_vec())?;
        self.sigmoid(gate, &tmp)?;
        self.mul(x, &tmp, y)
    }
    fn tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    fn silu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    /// Fused SwiGLU gate, row-major per-row gate|up halves: X is (rows, 2·ffn),
    /// and for row r / col c the op writes
    /// Y[r·ffn + c] = silu(X[r·2·ffn + c]) · X[r·2·ffn + ffn + c].
    /// (The gate and up halves are PER ROW, not one flat split of X.)
    fn silu_mul_fused(&self, x: &Tensor, y: &Tensor, ffn: usize) -> Result<(), BackendError>;

    /// DFlash2 two-tap dynamic conv (спека PR #27342):
    /// Y[t,i] = Σ_tap (DYN[(g·k+tap)·2+side, t] + BASE[i·k·2 + tap·2 + side]) · X[t−tap, i]
    /// где g = i/group_size, сдвиг ВНУТРИ блока (t−tap < 0 в блоке → 0).
    /// X/Y [n_tokens, n_embd], BASE [n_embd, kernel, 2], DYN [n_groups·kernel·2, n_tokens].
    fn dflash2_conv(
        &self,
        x: &Tensor,
        base: &Tensor,
        dynamic: &Tensor,
        y: &Tensor,
        kernel: usize,
        group_size: usize,
        block_size: usize,
        side: usize,
    ) -> Result<(), BackendError>;
    fn gelu_tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    /// Точный GELU (erf): 0.5·x·(1+erf(x/√2)) — vision (clip/Qwen3-VL)
    /// и аудио-энкодер (Qwen2.5-Omni) используют erf-вариант, не tanh.
    /// Обязательный: дефолт не может записать результат в `y` (нет доступа
    /// к стораджу) — см. историю мёртвого `let _ = &yt`.
    fn gelu_erf(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    /// Complex magnitude по ПОСЛЕДНЕЙ оси: X [..., 2n] (половина re, затем
    /// половина im В КАЖДОЙ строке) → Y [..., n], y[r, c] = sqrt(x[r, c]² +
    /// x[r, n+c]²). Silero STFT даёт [1, T, 258] = T строк по (re|im) на
    /// кадр — прежняя реализация (и CUDA-кернел) брали половины ВСЕГО
    /// тензора (x[i] ↔ x[i + numel/2]), то есть складывали кадры 0–1 с
    /// кадрами 2–3: вероятности VAD расходились с официальной моделью
    /// (сверка tests/silero_vad_golden.rs; |Δ| до 0.9).
    fn magnitude_sqrt(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        let mut shape = x.shape().to_vec();
        let last = *shape.last().unwrap_or(&2);
        let n = last / 2;
        let rows = x.numel() / last.max(1);
        let xh = self.to_cpu_f32(x)?;
        let mut yh = Vec::with_capacity(rows * n);
        for r in 0..rows {
            let row = &xh[r * last..(r + 1) * last];
            for c in 0..n {
                let (re, im) = (row[c], row[n + c]);
                yh.push((re * re + im * im).sqrt());
            }
        }
        *shape.last_mut().unwrap() = n;
        self.from_cpu_f32(&yh, shape)
    }

    /// Fused LSTM cell (silero, PyTorch i/f/g/o gate order):
    /// gates = (x·W_ih + b_ih) + (h·W_hh + b_hh);
    /// c' = σ(f)·c + σ(i)·tanh(g); h' = σ(o)·tanh(c').
    /// The default composes existing ops (bit-identical to the old silero
    /// path — Metal/CPU parity); CUDA runs one fused kernel (plan 7.7).
    fn lstm_cell(
        &self,
        x: &Tensor,
        h: &Tensor,
        c: &Tensor,
        w_ih: &Tensor,
        w_hh: &Tensor,
        b_ih: &Tensor,
        b_hh: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let hidden = x.shape()[x.shape().len() - 1];
        let gates = self.zeros(vec![1, 4 * hidden])?;
        self.gemm_nt(x, w_ih, &gates)?;
        self.add_bias(&gates, b_ih, &gates)?;
        let hg = self.zeros(vec![1, 4 * hidden])?;
        self.gemm_nt(h, w_hh, &hg)?;
        self.add_bias(&hg, b_hh, &hg)?;
        self.add(&gates, &hg, &gates)?;
        let slice = |off: usize| -> Result<Tensor, BackendError> {
            let s = self.zeros(vec![1, hidden])?;
            self.slice_last(&gates, &s, off)?;
            Ok(s)
        };
        let i = slice(0)?;
        let f = slice(hidden)?;
        let g = slice(2 * hidden)?;
        let o = slice(3 * hidden)?;
        let (i_sig, f_sig, o_sig, g_tanh) = (
            self.zeros(vec![1, hidden])?,
            self.zeros(vec![1, hidden])?,
            self.zeros(vec![1, hidden])?,
            self.zeros(vec![1, hidden])?,
        );
        self.sigmoid(&i, &i_sig)?;
        self.sigmoid(&f, &f_sig)?;
        self.sigmoid(&o, &o_sig)?;
        self.tanh(&g, &g_tanh)?;
        let fc = self.zeros(vec![1, hidden])?;
        let ig = self.zeros(vec![1, hidden])?;
        self.mul(&f_sig, c, &fc)?;
        self.mul(&i_sig, &g_tanh, &ig)?;
        let c_new = self.zeros(vec![1, hidden])?;
        self.add(&fc, &ig, &c_new)?;
        let c_tanh = self.zeros(vec![1, hidden])?;
        self.tanh(&c_new, &c_tanh)?;
        let h_new = self.zeros(vec![1, hidden])?;
        self.mul(&o_sig, &c_tanh, &h_new)?;
        Ok((h_new, c_new))
    }

    /// Zipformer SwooshL: log1p(exp(x−4)) − 0.08·x − 0.035 (icefall).
    /// Returns a NEW tensor (a write-into-`y` default is impossible — no
    /// storage access, see gelu_erf): the default is the exact host math
    /// (Metal/CPU parity), the CUDA backend fuses it into elementwise_f32.
    fn swoosh_l(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        let xh = self.to_cpu_f32(x)?;
        let mut yh = Vec::with_capacity(xh.len());
        for &v in &xh {
            let z = v - 4.0;
            let sp = if z > 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                (z.exp() + 1.0).ln()
            };
            yh.push(sp - 0.08 * v - 0.035);
        }
        self.from_cpu_f32(&yh, x.shape().to_vec())
    }

    /// Zipformer SwooshR: x + SwooshL(x). See [`Backend::swoosh_l`].
    fn swoosh_r(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        let xh = self.to_cpu_f32(x)?;
        let mut yh = Vec::with_capacity(xh.len());
        for &v in &xh {
            let z = v - 4.0;
            let sp = if z > 0.0 {
                z + (-z).exp().ln_1p()
            } else {
                (z.exp() + 1.0).ln()
            };
            yh.push(v + sp - 0.08 * v - 0.035);
        }
        self.from_cpu_f32(&yh, x.shape().to_vec())
    }

    /// Zipformer BiasNorm: y[r,j] = x[r,j]·exp(log_scale) /
    /// sqrt(mean_j (x[r,j]−bias[j])²) with a 1e-5 floor on the mean.
    /// Returns a NEW tensor (see [`Backend::swoosh_l`]); the default is the
    /// exact host math (Metal/CPU parity), CUDA runs a per-row kernel.
    fn bias_norm_zipformer(
        &self,
        x: &Tensor,
        bias: &Tensor,
        log_scale: f32,
    ) -> Result<Tensor, BackendError> {
        let shape = x.shape().to_vec();
        let d = *shape.last().unwrap();
        let rows = shape.iter().take(shape.len() - 1).product::<usize>();
        let xh = self.to_cpu_f32(x)?;
        let bh = self.to_cpu_f32(bias)?;
        let scale0 = log_scale.exp();
        let mut yh = vec![0.0f32; xh.len()];
        for r in 0..rows {
            let mut s = 0.0f32;
            for j in 0..d {
                let v = xh[r * d + j] - bh[j];
                s += v * v;
            }
            let sc = scale0 / (s / d as f32).sqrt().max(1e-5);
            for j in 0..d {
                yh[r * d + j] = xh[r * d + j] * sc;
            }
        }
        self.from_cpu_f32(&yh, shape)
    }

    fn snake(&self, x: &Tensor, a: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    /// Vision patch merge 2×2 + patch_bias + position_embd (Qwen3-VL):
    /// conv-сетка (per×per) → 4 токена на блок в порядке (c0a0,c1a0,c0a1,c1a1);
    /// pos_embd переставляется той же перестановкой. X/POS [per², d] → Y.
    /// CPU-референс в cpu.rs, Metal — кернел merge2x2_add_f32.
    fn merge2x2_add(
        &self,
        x: &Tensor,
        bias: &Tensor,
        pos: &Tensor,
        y: &Tensor,
        per: usize,
    ) -> Result<(), BackendError> {
        // O7: the old default COMPUTED the result and threw it away
        // (`let _ = &yt`) — silent garbage on any backend without a kernel
        // (CUDA!): Qwen3-VL vision inputs were zeros/stale pool data with
        // no error anywhere. Fail loudly until a real kernel exists.
        let _ = (x, bias, pos, y, per);
        Err(BackendError::UnsupportedFormat(
            "merge2x2_add: no kernel on this backend (CPU reference lives in cpu.rs, Metal has a kernel, CUDA does not)".into(),
        ))
    }

    /// Vision group 4 соседних токенов: [n, d] → [n/4, 4·d] (deepstack,
    /// post_ln). CPU-референс в cpu.rs; Metal — кернел group4_f32.
    fn group4(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        // O7: see merge2x2_add — the old default threw the result away.
        let _ = (x, y);
        Err(BackendError::UnsupportedFormat(
            "group4: no kernel on this backend (CPU reference lives in cpu.rs, Metal has a kernel, CUDA does not)".into(),
        ))
    }

    /// Vision merger concat: chunks ([nq, proj], ≤4) → [4·nq, proj], строки
    /// чередуются: out[q·4+j] = chunk_j[q]. CPU-референс в cpu.rs; Metal —
    /// кернел concat4_f32.
    fn concat4(&self, chunks: &[Tensor], y: &Tensor) -> Result<(), BackendError> {
        // O7: see merge2x2_add — the old default threw the result away.
        let _ = (chunks, y);
        Err(BackendError::UnsupportedFormat(
            "concat4: no kernel on this backend (CPU reference lives in cpu.rs, Metal has a kernel, CUDA does not)".into(),
        ))
    }

    // ── norms ──
    fn rmsnorm(&self, x: &Tensor, w: &Tensor, y: &Tensor, eps: f32) -> Result<(), BackendError>;
    fn layernorm(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        eps: f32,
    ) -> Result<(), BackendError>;

    // ── convs ──
    /// Dense 1D conv (groups=1): X (B,T,Cin), W (Cout,Cin,K), Y (B,Tout,Cout).
    /// `pad_l`/`pad_r` — left/right padding (causal = pad_r 0);
    /// `tout = (t + pad_l + pad_r − dil·(k−1) − 1)/stride + 1`.
    #[allow(clippy::too_many_arguments)]
    fn conv1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        y: &Tensor,
    ) -> Result<(), BackendError>;
    /// Grouped 1D conv (depthwise when groups == Cin): W (Cout, Cin_g, K);
    /// out channel `co` reads input channels [g·Cin_g, (g+1)·Cin_g),
    /// g = co / Cin_g. Same padding semantics as [`Backend::conv1d`].
    #[allow(clippy::too_many_arguments)]
    fn conv1d_groups(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        groups: usize,
        y: &Tensor,
    ) -> Result<(), BackendError>;
    /// 2D conv (NCHW): X (N,Ci,H,W), W (Co,Ci,KH,KW), Y (N,Co,OH,OW).
    /// `stride_t`/`stride_f` — strides over H/W; `time_major_out` produces
    /// Y (N, OH, Co·OW) instead of NCHW (the t-one subsampling layout).
    #[allow(clippy::too_many_arguments)]
    fn conv2d_nchw(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        pad_h: usize,
        pad_w: usize,
        stride_t: usize,
        stride_f: usize,
        time_major_out: bool,
        y: &Tensor,
    ) -> Result<(), BackendError>;
    /// MaxPool2d (kernel == stride): X/Y (N,C,H,W).
    fn maxpool2d(&self, x: &Tensor, y: &Tensor, kh: usize, kw: usize) -> Result<(), BackendError>;
    /// Transposed 1D conv: W (Cin, Cout, K), X (B,T,Cin), Y (B,Tout,Cout).
    fn conv_transpose1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        y: &Tensor,
    ) -> Result<(), BackendError>;

    /// im2col for a dense 1D conv (groups=1): X (B,T,Cin) → Xc
    /// (B,Tout,Cin·K): Xc[t, ci·K+kk] = X[t·stride + kk·dil − pad_l, ci]
    /// (zero outside). Turns convs into GEMMs (cuBLAS fp16/bf16), which
    /// also lets conv WEIGHTS take the model quantization.
    #[allow(clippy::too_many_arguments)]
    fn im2col1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        pad_l: usize,
        dil: usize,
        tout: usize,
    ) -> Result<(), BackendError>;
    /// im2col for a transposed 1D conv: X (B,Tin,Cin) → Xc (B,Tout,Cin·K)
    /// with Xc[t, ci·K+kk] = X[(t−kk)/stride, ci] when divisible, else 0.
    fn im2col_t1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        tout: usize,
    ) -> Result<(), BackendError>;

    // ── slices ──
    /// Last-dim slice: X (rows, D) → Y (rows, d0), starting at `off`.
    fn slice_last(&self, x: &Tensor, y: &Tensor, off: usize) -> Result<(), BackendError>;
    /// Time slice: drops the LAST `u` frames: X (B,T,C) → Y (B,T-u,C).
    fn slice_time(&self, x: &Tensor, y: &Tensor, u: usize) -> Result<(), BackendError>;

    // ── softmax (f32-compute) ──
    /// Row-wise softmax over the last dim: X (rows, D) → Y (rows, D).
    /// Internal max/exp/sum statistics are ALWAYS computed in f32 regardless
    /// of the tensor dtype (f32-compute contract).
    fn softmax_last_dim(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    // ── embedding ──
    /// Gather rows of `table` (V, D) by `idx` → Y (len(idx), D). f32-compute.
    /// Загрузить таблицу FP8 E4M3 сырыми байтами (без декванта): [rows, cols].
    /// Нужна PLE-таблице Qwen4 (160M×128 = 20 ГиБ; f32-копия невозможна).
    fn from_cpu_f8e4m3(&self, _data: &[u8], _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "from_cpu_f8e4m3: бэкенд не держит FP8-таблицы сырыми байтами".into(),
        ))
    }

    /// Выделить packed-тензор (fmt-код + row_bytes) без хост-копии: байты
    /// пишутся частями через [`copy_bytes_into`]. Нужно PLE-таблице 20 ГиБ,
    /// чтобы не держать в памяти хоста весь буфер сразу (co-run с vLLM).
    fn alloc_packed(
        &self,
        _shape: Vec<usize>,
        _fmt: u32,
        _row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "alloc_packed: бэкенд не умеет".into(),
        ))
    }

    /// Записать сырые байты в packed-тензор по смещению (H2D).
    fn copy_bytes_into(
        &self,
        _dst: &Tensor,
        _byte_offset: usize,
        _data: &[u8],
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "copy_bytes_into: бэкенд не умеет".into(),
        ))
    }

    /// Gather строк таблицы FP8 E4M3: y[r, :] = e4m3(table[idx[r], :]).
    fn embedding_f8(&self, _idx: &[u32], _table: &Tensor, _y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "embedding_f8: бэкенд не умеет gather FP8".into(),
        ))
    }

    fn embedding(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    /// Эмбеддинги из таблицы, загруженной через [`Backend::from_quantized`]
    /// (Ф9.4): Metal держит её в родном формате GGUF и деквантует строку на
    /// лету; бэкенды, у которых from_quantized — деквант в f32 (CPU/CUDA-
    /// фоллбэк), читают таблицу обычным [`Backend::embedding`].
    fn embedding_quant(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.embedding(idx, table, y)
    }

    /// Embedding with vision-token override (Ф1.11): токены == override_id
    /// заменяются строками из `vision` (по порядку появления). Всё на GPU.
    fn embedding_override(
        &self,
        idx: &[u32],
        table: &Tensor,
        vision: &Tensor,
        y: &Tensor,
        override_id: u32,
    ) -> Result<(), BackendError> {
        // O7: the old default COMPUTED the result and threw it away
        // (`let _ = &out`) — silent garbage on CUDA (the CPU reference is
        // overridden in cpu.rs, Metal has a kernel). Fail loudly instead.
        let _ = (idx, table, vision, y, override_id);
        Err(BackendError::UnsupportedFormat(
            "embedding_override: no kernel on this backend (CPU reference lives in cpu.rs, Metal has a kernel, CUDA does not)".into(),
        ))
    }

    // ── RoPE ──
    /// Halved RoPE: X (T, head_dim) rotated by (cos, sin) buffers, applying to
    /// the first `rope_dim` columns. Angles computed in f32.
    fn rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
    ) -> Result<(), BackendError>;
    /// Interleaved RoPE (fishaudio convention): pairs (x0, x1) rotate together.
    /// `start` is the absolute position offset — cos/sin are indexed at
    /// (t + start) so cached tokens keep their original rotation.
    fn rope_interleaved(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
        start: usize,
    ) -> Result<(), BackendError>;
    /// Per-head RoPE: X (B, T, h·hd) with `h` heads of `hd` dims; rotates the
    /// first `rope_dim` columns of every head.
    fn rope_head(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        h: usize,
        rope_dim: usize,
    ) -> Result<(), BackendError>;

    // ── head norms (f32-compute) ──
    /// RMSNorm applied per head: X (rows, h·hd), w per head-dim (hd), h heads.
    fn rmsnorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError>;
    /// Fused per-head RMSNorm + rotate-half RoPE (Ф8): Y = rope(rmsnorm_head(X)).
    /// X (1, T, h·hd), w [hd], позиции токенов pos..pos+T.
    /// Default — два шага (rmsnorm_head + rope_standard); Metal — fused-кернел
    /// (qk_norm+rope в attn — 4 кернела на слой → 2).
    fn rmsnorm_head_rope(
        &self,
        x: &Tensor,
        w: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        h: usize,
        eps: f32,
        yarn: Option<&crate::rope::RopeYarn>,
    ) -> Result<Tensor, BackendError> {
        let tmp = self.zeros(x.shape().to_vec())?;
        self.rmsnorm_head(x, w, &tmp, h, eps)?;
        self.rope_standard(&tmp, pos, hd, theta, yarn)
    }
    /// Разбор fused-qkv decode-шага (Ф8.2b): qkv [T, (H+2·KVH)·HD] →
    /// q = rope(rmsnorm_head(q)) — возвращается [1, T, H·HD];
    /// k = rope(rmsnorm_head(k)) и v — пишутся прямо в строки [pos_kv..pos_kv+T)
    /// KV-буферов kbuf/vbuf [1, cap, KVH·HD] (f32). Заменяет slice ×3 +
    /// norm/rope ×2 + kv_update ×2 одним проходом. Default — составной путь
    /// из тех же примитивов; Metal — один кернел.
    #[allow(clippy::too_many_arguments)]
    fn qkv_norm_rope_kv(
        &self,
        qkv: &Tensor,
        q_norm: &Tensor,
        k_norm: &Tensor,
        kbuf: &Tensor,
        vbuf: &Tensor,
        h: usize,
        kvh: usize,
        hd: usize,
        rope_pos: usize,
        pos_kv: usize,
        theta: f32,
        eps: f32,
        yarn: Option<&crate::rope::RopeYarn>,
    ) -> Result<Tensor, BackendError> {
        let t = qkv.numel() / ((h + 2 * kvh) * hd);
        let rows = qkv.view(vec![t, (h + 2 * kvh) * hd]);
        let part = |width: usize, off: usize| -> Result<Tensor, BackendError> {
            let y = self.zeros(vec![t, width])?;
            self.slice_last(&rows, &y, off)?;
            Ok(y.view(vec![1, t, width]))
        };
        let q = part(h * hd, 0)?;
        let k = part(kvh * hd, h * hd)?;
        let v = part(kvh * hd, (h + kvh) * hd)?;
        let q = self.rmsnorm_head_rope(&q, q_norm, rope_pos, hd, theta, h, eps, yarn)?;
        let k = self.rmsnorm_head_rope(&k, k_norm, rope_pos, hd, theta, kvh, eps, yarn)?;
        self.kv_update(kbuf, &k, pos_kv)?;
        self.kv_update(vbuf, &v, pos_kv)?;
        Ok(q)
    }
    /// LayerNorm applied per head: X (rows, h·hd), w/b per head-dim (hd).
    fn layernorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError>;

    // ── row/vec products ──
    /// D2D-копия диапазона f32-элементов: `dst[dst_off..dst_off+n) =
    /// src[src_off..src_off+n)`. Нужна для чанков префилла (срезы строк
    /// активаций/селекта QSA без host-круга).
    fn copy_range(
        &self,
        _src: &Tensor,
        _src_off: usize,
        _dst: &Tensor,
        _dst_off: usize,
        _n: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "copy_range: бэкенд не умеет".into(),
        ))
    }

    /// Оценки блоков QSA: `q` [rows, heads·idx_dim], `pooled` [nb, idx_dim] →
    /// `scores` [rows, stride] f32: `(1/√idx_dim)·Σ_h relu(q_h·pooled_b)`
    /// для b < nb (столбцы nb..stride не определены).
    #[allow(clippy::too_many_arguments)]
    fn qsa_scores(
        &self,
        _q: &Tensor,
        _pooled: &Tensor,
        _scores: &Tensor,
        _nb: usize,
        _heads: usize,
        _idx_dim: usize,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "qsa_scores: бэкенд не умеет".into(),
        ))
    }

    /// Детерминированный top-k блоков QSA: `scores` [rows, stride] f32
    /// (значимы первые `nb` столбцов) → `sel` [rows, topk] f32 (индексы
    /// блоков; для строки r видимы блоки `< (pos0_abs+r+1)/ratio`; если их
    /// ≤ topk — идут подряд).
    fn qsa_select(
        &self,
        _scores: &Tensor,
        _nb: usize,
        _sel: &Tensor,
        _pos0_abs: usize,
        _ratio: usize,
        _topk: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "qsa_select: бэкенд не умеет".into(),
        ))
    }

    /// Разреженное внимание QSA по выбранным блокам KV-кэша:
    /// q/out — [T_total, nh·hd] f32 (пишутся строки `row0..row0+rows`),
    /// k/v — KV-кэш [1, cap, nkv·hd] f32 или f16, sel — [rows, topk] f32,
    /// pos0_abs — абсолютная позиция строки row0.
    #[allow(clippy::too_many_arguments)]
    fn qsa_attn(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _sel: &Tensor,
        _out: &Tensor,
        _row0: usize,
        _pos0_abs: usize,
        _ratio: usize,
        _topk: usize,
        _nh: usize,
        _nkv: usize,
        _hd: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "qsa_attn: бэкенд не умеет".into(),
        ))
    }

    /// Оценки блоков QSA через тензорные ядра (bf16 cuBLAS): scores = scale·Σ_h relu(q_h·pooledᵀ).
    #[allow(clippy::too_many_arguments)]
    fn qsa_scores_gemm(
        &self,
        _q: &Tensor,
        _pooled: &Tensor,
        _scores: &Tensor,
        _nb: usize,
        _sb: usize,
        _heads: usize,
        _idx_dim: usize,
        _scale: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Плотная маска QSA [rows, tkv] для cuBLAS-внимания: -1e9 кроме
    /// выбранных блоков sel [rows, topk] и хвоста [blk_vis*ratio, visible).
    #[allow(clippy::too_many_arguments)]
    fn qsa_mask_dense(
        &self,
        _sel: &Tensor,
        _mask: &Tensor,
        _rows: usize,
        _row0: usize,
        _tkv: usize,
        _pos0_abs: usize,
        _ratio: usize,
        _topk: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "qsa_mask_dense: бэкенд не умеет".into(),
        ))
    }

    /// Чисто каузальная маска [rows, tkv] (все блоки видны, выбор не нужен).
    fn qsa_mask_causal(
        &self,
        _mask: &Tensor,
        _rows: usize,
        _row0: usize,
        _tkv: usize,
        _pos0_abs: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "qsa_mask_causal: бэкенд не умеет".into(),
        ))
    }

    /// Битовая маска QSA (см. qsa_mask_dense): bits [rows, words] f32-буфер,
    /// трактуемый как uint32; бит k — ключ виден.
    #[allow(clippy::too_many_arguments)]
    fn qsa_mask_bits_dense(
        &self,
        _sel: &Tensor,
        _bits: &Tensor,
        _rows: usize,
        _row0: usize,
        _tkv: usize,
        _words: usize,
        _pos0_abs: usize,
        _ratio: usize,
        _topk: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Чисто каузальная битовая маска [rows, tkv].
    fn qsa_mask_bits_causal(
        &self,
        _bits: &Tensor,
        _rows: usize,
        _row0: usize,
        _tkv: usize,
        _words: usize,
        _pos0_abs: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Fused FlashAttention по битовой маске: q f32 [1,tq,nh*hd], K/V f16
    /// кэш [1,tkv,nkv*hd], маска bits [tq, ceil(tkv/32)] f32-буфер (uint32),
    /// y f32 [1,tq,nh*hd]. false — нет реализации.
    #[allow(clippy::too_many_arguments)]
    fn attn_ar_prefill_flash_bits(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _bits: &Tensor,
        _gate: &Tensor,
        _y: &Tensor,
        _n_heads: usize,
        _kv_heads: usize,
        _hd: usize,
        _q_pos0: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// FlashAttention с gate, читаемым с шагом `gate_stride` и смещением
    /// `gate_off` (без материализации среза gate из [q|gate]).
    #[allow(clippy::too_many_arguments)]
    fn attn_ar_prefill_flash_bits_strided(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _bits: &Tensor,
        _gate: &Tensor,
        _y: &Tensor,
        _n_heads: usize,
        _kv_heads: usize,
        _hd: usize,
        _q_pos0: usize,
        _gate_off: usize,
        _gate_stride: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Поддерживает ли бэкенд fused FlashAttention по битовой маске.
    fn attn_prefill_flash_bits_supported(&self, _hd: usize, _n_heads: usize, _kv_heads: usize) -> bool {
        false
    }

    /// PLE-гейт: sig = sigmoid(copysign(sqrt(|g|),g)), g = mean_h norm_key(key)·norm_query(x)/sqrt(h).
    #[allow(clippy::too_many_arguments)]
    fn ple_gate_sigmoid(
        &self,
        _key: &Tensor,
        _x: &Tensor,
        _norm_key: &Tensor,
        _norm_query: &Tensor,
        _sig: &Tensor,
        _t: usize,
        _width: usize,
        _h: usize,
        _hc: usize,
        _eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// PLE scatter+norm: normed[t,c*h+i] = RMSNorm_h(val[t,i]*sig[t,c])*(1+w).
    #[allow(clippy::too_many_arguments)]
    fn ple_scatter_norm(
        &self,
        _val: &Tensor,
        _sig: &Tensor,
        _norm_w: &Tensor,
        _normed: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// PLE conv+silu+residual: out = silu(conv(normed, ring)) + val*sig.
    #[allow(clippy::too_many_arguments)]
    fn ple_conv_silu_add_res(
        &self,
        _normed: &Tensor,
        _ring: &Tensor,
        _conv_w: &Tensor,
        _val: &Tensor,
        _sig: &Tensor,
        _out: &Tensor,
        _t: usize,
        _width: usize,
        _h: usize,
        _hc: usize,
        _k: usize,
        _dil: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// HC up-mix эпилог: mixed = (1/hc)·Σ_c sigmoid(mix)·normed.
    /// `Ok(false)` — не поддержано (старый путь sigmoid_mul + sum_rows).
    fn hc_mix_sigmoid_sum(
        &self,
        _mix: &Tensor,
        _normed: &Tensor,
        _mixed: &Tensor,
        _t: usize,
        _width: usize,
        _h: usize,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Батч-эмбеддинг Qwen4: out[t, c*h + j] = table[ids[t], j] для всех hc
    /// потоков (раскладка residual-потоков). `Ok(false)` — бэкенд не умеет,
    /// вызывающий делает старый путь через хост.
    fn embed_hc(
        &self,
        _ids: &[u32],
        _table: &Tensor,
        _out: &Tensor,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `out = silu(scale · (a·wᵀ))` (HC down-проекция с эпилогом).
    /// `Ok(false)` — не поддержано (вызывающий делает gemm + scale_silu).
    fn gemm_nt_scale_silu(
        &self,
        _a: &Tensor,
        _w: &Tensor,
        _out: &Tensor,
        _scale: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `mixed[tt, j] = (1/hc) Σ_c sigmoid(ds·up[c*h+j]) · normed[tt, c*h+j]`
    /// (HC up-проекция + sigmoid_mul + сумма потоков одним ядром).
    #[allow(clippy::too_many_arguments)]
    fn hc_up_mix(
        &self,
        _ds: &Tensor,
        _up: &Tensor,
        _normed: &Tensor,
        _mixed: &Tensor,
        _t: usize,
        _width: usize,
        _h: usize,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `out = x_res + hc_scatter(block, 2·sigmoid(pre·(normed·inject_wᵀ)))`
    /// (inject-проекция + sigmoid_scale2 + scatter + add одним ядром).
    #[allow(clippy::too_many_arguments)]
    fn hc_inject_add(
        &self,
        _normed: &Tensor,
        _inject_w: &Tensor,
        _x: &Tensor,
        _block: &Tensor,
        _out: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `out = silu(gate) · up` по элементам (два отдельных тензора MoE).
    fn silu_mul_tensors(&self, gate: &Tensor, up: &Tensor, out: &Tensor) -> Result<(), BackendError> {
        self.silu_mul_tensors_default(gate, up, out)
    }

    /// Общий фолбэк `silu_mul_tensors` (нужен CUDA-ветке для не-CUDA тензоров).
    fn silu_mul_tensors_default(&self, gate: &Tensor, up: &Tensor, out: &Tensor) -> Result<(), BackendError> {
        let mut sg = self.zeros(gate.shape().to_vec())?;
        self.silu(gate, &sg)?;
        self.mul(&sg, up, out)
    }

    /// Shared-expert gate Qwen4: `out[tt] = sdown[tt] · sigmoid(x[tt]·gate_w)`.
    fn moe_shared_scale(
        &self,
        _sdown: &Tensor,
        _x: &Tensor,
        _gate_w: &Tensor,
        _out: &Tensor,
        _t: usize,
        _h: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Разложить слоты MoE по активным экспертам на устройстве (без D2H):
    /// active_e [nact], active_offs [nact+1], active_cnt [1], slots [total]
    /// (исходные индексы слотов tok*top+k, сгруппированные по экспертам).
    #[allow(clippy::too_many_arguments)]
    fn moe_group_active_slots(
        &self,
        _ids: &Tensor,
        _active_e: &Tensor,
        _active_offs: &Tensor,
        _active_cnt: &Tensor,
        _slots: &Tensor,
        _total: usize,
        _e_count: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Групповой small-t MoE по NVFP4-банку (spec-верификация t=2..8):
    /// для активного эксперта e его веса читаются ОДИН раз на все его слоты.
    /// `x` [t, k] (div=top) или [total, k] (div=1, down); `y` [total, rows].
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_mv_nvfp4_grouped_small(
        &self,
        _x: &Tensor,
        _bank: &Tensor,
        _gs: &Tensor,
        _active_e: &Tensor,
        _active_offs: &Tensor,
        _active_cnt: &Tensor,
        _slots: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _k: usize,
        _div: usize,
        _total: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Combine слотов MoE + прибавление shared-эксперта одним ядром:
    /// `out[tok,col] = shared[tok,col] + Σ_k wts[tok,k]·y[tok·top+k, col]`.
    #[allow(clippy::too_many_arguments)]
    fn moe_slots_combine_add(
        &self,
        _y: &Tensor,
        _wts: &Tensor,
        _shared: &Tensor,
        _out: &Tensor,
        _t: usize,
        _top_k: usize,
        _h: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// RMSNorm(x)·w·sigmoid(z) по отрезкам длины group (Qwen4 GDN output gate).
    fn gdn_norm_gated_sigmoid(
        &self,
        _x: &Tensor,
        _z: &Tensor,
        _w: &Tensor,
        _y: &Tensor,
        _eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// То же, но сразу в bf16-строки (prefill: следующий GEMM читает bf16).
    fn gdn_norm_gated_sigmoid_bf16(
        &self,
        _x: &Tensor,
        _z: &Tensor,
        _w: &Tensor,
        _y: &Tensor,
        _eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// `out = silu(scale · (a·wᵀ))` (Qwen4 HC: масштаб + активация одним ядром).
    fn scale_silu(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        let t = self.zeros(x.shape().to_vec())?;
        self.scale(x, &t, c)?;
        self.silu(&t, y)
    }

    /// y = 2·sigmoid(x·pre) (HC inject: масштаб+sigmoid+×2 одним ядром).
    fn sigmoid_scale2(&self, x: &Tensor, y: &Tensor, pre: f32) -> Result<(), BackendError> {
        let t = self.zeros(x.shape().to_vec())?;
        let t2 = self.zeros(x.shape().to_vec())?;
        self.scale(x, &t, pre)?;
        self.sigmoid(&t, &t2)?;
        self.scale(&t2, y, 2.0)
    }

    /// Fused HC up+mix: up=ds·W_upᵀ по потокам c, mixed=(1/hc)Σ sigmoid(up)·normed
    /// (bf16-выход; ds f32, веса/normed bf16). false — фолбэк.
    fn hc_up_mix_bf16_out(
        &self,
        _ds: &Tensor,
        _w: &Tensor,
        _normed: &Tensor,
        _mixed: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _lr: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Fused HC up+mix (bf16 MMA): mixed[t,h] = mean_c sigmoid(ds·w_cᵀ)*normed_c.
    fn hc_up_mix_fused_m64_bf16_out(
        &self,
        _ds: &Tensor,
        _w: &Tensor,
        _normed: &Tensor,
        _mixed: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _lr: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// HC mix с bf16-выходом: mixed[t,h] = sum_c sigmoid(mix)*normed / hc,
    /// mix/normed bf16, результат bf16.
    fn hc_mix_sigmoid_sum_bf16_out(
        &self,
        _mix: &Tensor,
        _normed: &Tensor,
        _mixed: &Tensor,
        _t: usize,
        _width: usize,
        _h: usize,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Row-wise scale: X (rows, D) · w (rows,) → Y (rows, D) (each row scaled
    /// by its scalar). Used for per-sample weights.
    fn mul_rows(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError>;
    /// Column-wise scale: X (rows, D) · w (D,) → Y (rows, D).
    fn mul_vec(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    /// Декод-GEMV по весам ModelOpt NVFP4 (`WeightFormat::Nvfp4Rg16`):
    /// `y[n] = gs · W[n,k] · x[k]`, W — упакованные строки
    /// [k/2 байт E2M1][k/16 байт скейлов E4M3], `gs` — per-tensor global scale.
    ///
    /// Скаляр глобального скейла сюда передаётся явно: он НЕ входит в байты
    /// строки (иначе E4M3-скейлы пришлось бы переквантовать — потеря точности
    /// относительно чекпойнта). Для экспертов банк зовёт это на эксперта со
    /// своим gs[e].
    fn mul_vec_nvfp4(
        &self,
        _x: &Tensor,
        _w: &Tensor,
        _y: &Tensor,
        _global_scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "mul_vec_nvfp4: бэкенд не умеет декод по nvfp4_rg16".into(),
        ))
    }

    /// GEMV по ОДНОМУ эксперту банка `nvfp4_rg16`: `y[row] = gs ·
    /// bank[e,row,:]·x` (для декода MoE: эксперты выбираются по топ-8).
    /// `rows` — строк на эксперта (colt = x.numel()).
    fn mul_vec_nvfp4_bank(
        &self,
        _x: &Tensor,
        _bank: &Tensor,
        _expert: usize,
        _rows: usize,
        _gs: f32,
        _y: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "mul_vec_nvfp4_bank: бэкенд не умеет GEMV по эксперту банка".into(),
        ))
    }

    /// Слот-декод MoE по банку `nvfp4_rg16` (без суммирования топ-весами):
    /// `y[slot,row] = gs[id[slot]] · bank[id[slot],row,:]·x`, x — один вектор
    /// `[k]`, `y` — `[top, rows]`. Для gate/up декода: silu применяется
    /// поэкспертно ДО суммирования.
    fn moe_experts_mv_nvfp4_slots(
        &self,
        _x: &Tensor,
        _bank: &Tensor,
        _ids: &Tensor,
        _gs: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _top: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_experts_mv_nvfp4_slots: бэкенд не умеет".into(),
        ))
    }

    /// То же, но у каждого слота свой вход `x[slot, k]` (down-проекция:
    /// активация своего эксперта). `y` — `[top, rows]`.
    fn moe_experts_mv_nvfp4_slots_multi(
        &self,
        _x: &Tensor,
        _bank: &Tensor,
        _ids: &Tensor,
        _gs: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _top: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_experts_mv_nvfp4_slots_multi: бэкенд не умеет".into(),
        ))
    }

    /// Батчевый слот-GEMV (t токенов за один запуск; Qwen4 spec-верификация
    /// и декод): `x` [t, k], `ids` [t, top], `y` [t·top, rows].
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_mv_nvfp4_slots_batch(
        &self,
        _x: &Tensor,
        _bank: &Tensor,
        _ids: &Tensor,
        _gs: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _top: usize,
        _t: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_experts_mv_nvfp4_slots_batch: бэкенд не умеет".into(),
        ))
    }

    /// Батчевый multi-x слот-GEMV: `x` [slots, k], `ids` [slots],
    /// `y` [slots, rows] (down-проекция).
    fn moe_experts_mv_nvfp4_slots_multi_batch(
        &self,
        _x: &Tensor,
        _bank: &Tensor,
        _ids: &Tensor,
        _gs: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _slots: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_experts_mv_nvfp4_slots_multi_batch: бэкенд не умеет".into(),
        ))
    }

    /// Банковый декод-GEMV MoE по `nvfp4_rg16` (Qwen4):
    /// `y[row] = Σ_t top_w[t] · gs[id_t] · bank[id_t, row, :] · x`.
    /// `bank` — упакованные строки `[E·rows, k]`, `ids`/`top_w` — выход
    /// роутера (f32 `[top]`), `gs` — `[E]` глобальных скейлов. Один запуск на
    /// весь топ: поэкспертный путь стоил 6 мкс на вызов × 960 вызовов/токен.
    fn moe_experts_mv_nvfp4(
        &self,
        _x: &Tensor,
        _bank: &Tensor,
        _ids: &Tensor,
        _top_w: &Tensor,
        _gs: &Tensor,
        _y: &Tensor,
        _rows: usize,
        _top: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_experts_mv_nvfp4: бэкенд не умеет банковый декод nvfp4_rg16".into(),
        ))
    }

    /// Prefill-GEMM по `nvfp4_rg16`: `C[m,n] = gs · A[m,k] · Wᵀ`, W —
    /// упакованные строки `[n, k]`. FFMA-плитки (риск-трек M1.4: FP4-MMA
    /// отдельно; ворота FFMA — ≥1.2K tok/s префилла на GB10).
    fn gemm_nvfp4(
        &self,
        _a: &Tensor,
        _w: &Tensor,
        _c: &Tensor,
        _global_scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "gemm_nvfp4: бэкенд не умеет префилл-GEMM по nvfp4_rg16".into(),
        ))
    }

    /// Групповой prefill-GEMM по банку экспертов `nvfp4_rg16` (Qwen4 MoE):
    /// для эксперта e слоты `slots[offs[e]..offs[e+1])` (целые в f32):
    /// `c[slot, row] = gs[e] · a[slot/div, :] · bank[e,row,:]`.
    #[allow(clippy::too_many_arguments)]
    fn moe_grouped_gemm_nvfp4(
        &self,
        _a: &Tensor,
        _bank: &Tensor,
        _gs: &Tensor,
        _offs: &Tensor,
        _slots: &Tensor,
        _c: &Tensor,
        _e_count: usize,
        _rows: usize,
        _div: usize,
        _max_tiles: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_grouped_gemm_nvfp4: бэкенд не умеет".into(),
        ))
    }

    /// Top-k по строкам f32 [rows, vocab] → `ids_out`/`vals_out` [rows, k] f32
    /// (селектор DFlash2 без D2H всего словаря). Детерминированный radix-select.
    fn topk_rows(
        &self,
        _logits: &Tensor,
        _k: usize,
        _ids_out: &Tensor,
        _vals_out: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "topk_rows: бэкенд не умеет".into(),
        ))
    }

    /// Тот же top-k, но смотреть только первые `limit` столбцов строки
    /// (например, срез lm_head с padding-строками в конце словаря).
    /// Дефолт — topk_rows, если limit совпадает с шириной строки.
    fn topk_rows_limited(
        &self,
        logits: &Tensor,
        limit: usize,
        k: usize,
        ids_out: &Tensor,
        vals_out: &Tensor,
    ) -> Result<(), BackendError> {
        let cols = *logits.shape().last().unwrap_or(&0);
        if limit == cols {
            self.topk_rows(logits, k, ids_out, vals_out)
        } else {
            Err(BackendError::UnsupportedFormat(
                "topk_rows_limited: бэкенд не умеет частичный top-k".into(),
            ))
        }
    }

    /// Свернуть слоты экспертов MoE: `out[tok, col] = Σ_k wts[tok,k] ·
    /// y[tok·top_k + k, col]`.
    fn moe_slots_combine(
        &self,
        _y: &Tensor,
        _wts: &Tensor,
        _out: &Tensor,
        _t: usize,
        _top_k: usize,
        _h: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_slots_combine: бэкенд не умеет".into(),
        ))
    }

    /// Групповая RMSNorm Qwen4: X (rows, width) режется на группы по `group`,
    /// каждая нормализуется отдельно; `one_plus` — 1-центрированный вес
    /// (y = x̂·(1+w), как Qwen4ExpTextRMSNorm), иначе y = x̂·w.
    /// Дефолт — не поддержано (CUDA считает ядром; host-эталон живёт в
    /// `qwen4_ops::rmsnorm_grouped_1p`).
    /// Аллокация bf16 row-major активаций из пула (view/клон — shallow Arc).
    fn empty_bf16_rows(&self, _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "empty_bf16_rows: бэкенд не умеет".into(),
        ))
    }

    /// Аллокация f16 row-major активаций из пула.
    fn empty_f16_rows(&self, _shape: Vec<usize>) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "empty_f16_rows: бэкенд не умеет".into(),
        ))
    }

    /// GEMM NT с выходом в f16 row-major (A f16-rows, W f16 row-major).
    fn gemm_nt_f16_out(
        &self,
        _a: &Tensor,
        _w: &Tensor,
        _c: &Tensor,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Загрузить f16-вес/тензор в row-major (без kb-перепаковки).
    fn from_cpu_f16_rows(
        &self,
        _data: &[half::f16],
        _shape: Vec<usize>,
    ) -> Result<Option<Tensor>, BackendError> {
        Ok(None)
    }

    /// Привести активацию к f16 row-major (для f16 GEMM).
    fn cast_to_f16_rows(&self, _x: &Tensor) -> Result<Option<Tensor>, BackendError> {
        Ok(None)
    }

    /// RMSNorm по группам с выходом в bf16 (`y` — bf16 row-major).
    /// `Ok(false)` — не поддержано, вызывающий идёт f32-путём.
    fn rmsnorm_grouped_bf16(
        &self,
        _x: &Tensor,
        _w: &Tensor,
        _y: &Tensor,
        _group: usize,
        _eps: f32,
        _one_plus: bool,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// RMSNorm по группам с bf16-входом и bf16-выходом (prefill-остаток bf16).
    fn rmsnorm_grouped_bf16_in(
        &self,
        _x: &Tensor,
        _w: &Tensor,
        _y: &Tensor,
        _group: usize,
        _eps: f32,
        _one_plus: bool,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Embedding сразу в bf16-остаток [t, hc*d].
    fn embed_hc_bf16(
        &self,
        _ids: &[u32],
        _table: &Tensor,
        _out: &Tensor,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Сырые FP8 E4M3 байты [rows*hd] → f32-тензор [rows,hd] со скейлом (GPU).
    fn fp8_bytes_to_f32(
        &self,
        _bytes: &[u8],
        _rows: usize,
        _hd: usize,
        _scale: f32,
    ) -> Result<Option<Tensor>, BackendError> {
        Ok(None)
    }

    /// HC inject из x без materialized normed, выход — inv_rms [t,hc] f32
    /// (normed следующего HC-блока восстанавливается из x·inv·(1+norm_w)).
    fn hc_inject_add_bf16res_inv_fromx(
        &self,
        _x: &Tensor,
        _inject_w: &Tensor,
        _block: &Tensor,
        _cur_norm_w: &Tensor,
        _out: &Tensor,
        _inv_out: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _eps: f32,
        _next_eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// HC down из (x, inv_rms, norm_w): ds = scale_silu_scale(normed·w_downᵀ).
    fn hc_down_fromx_ds(
        &self,
        _x: &Tensor,
        _inv_rms: &Tensor,
        _norm_w: &Tensor,
        _w_down: &Tensor,
        _ds: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _scale: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// HC up+mix из (ds, x, inv_rms, norm_w) в bf16 mixed.
    fn hc_up_mix_fused_m128n64_fromx_bf16_out(
        &self,
        _ds: &Tensor,
        _w: &Tensor,
        _x: &Tensor,
        _inv_rms: &Tensor,
        _norm_w: &Tensor,
        _mixed: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _lr: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Привести активацию к bf16 row-major (`Some` — готовый или
    /// закэшированный bf16-тензор) для переиспользования в нескольких GEMM.
    fn cast_to_bf16(&self, _x: &Tensor) -> Result<Option<Tensor>, BackendError> {
        Ok(None)
    }

    /// Занулить f32-тензор на месте (сброс состояния сессии без реаллокации).
    fn zero_in_place(&self, _t: &Tensor) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// GEMM NT с выходом в bf16 row-major (A f32 или bf16, W bf16-rows).
    fn gemm_nt_bf16_out(
        &self,
        _a: &Tensor,
        _w: &Tensor,
        _c: &Tensor,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// HC mix с bf16 mix и bf16 normed → f32 mixed.
    fn hc_mix_sigmoid_sum_bf16mix(
        &self,
        _mix: &Tensor,
        _normed: &Tensor,
        _mixed: &Tensor,
        _t: usize,
        _width: usize,
        _h: usize,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// x_bf16 += b_f32 (поэлементно, выход bf16).
    fn add_f32_to_bf16(
        &self,
        _a: &Tensor,
        _b: &Tensor,
        _out: &Tensor,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Fused inject + RMSNorm следующего HC-блока (bf16 out + next_normed).
    #[allow(clippy::too_many_arguments)]
    fn hc_inject_add_bf16_normnext(
        &self,
        _normed: &Tensor,
        _inject_w: &Tensor,
        _x: &Tensor,
        _block: &Tensor,
        _out: &Tensor,
        _next_norm_w: &Tensor,
        _next_normed: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _next_eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Fused inject + RMSNorm следующего HC-блока без materialized normed:
    /// текущая нормировка восстанавливается из x и cur_norm_w.
    #[allow(clippy::too_many_arguments)]
    fn hc_inject_add_bf16_normnext_fromx(
        &self,
        _x: &Tensor,
        _inject_w: &Tensor,
        _block: &Tensor,
        _cur_norm_w: &Tensor,
        _next_norm_w: &Tensor,
        _out: &Tensor,
        _next_normed: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
        _eps: f32,
        _next_eps: f32,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    /// Fused inject с bf16-остатком: out_bf16 = x_bf16 + scatter(block, inj).
    #[allow(clippy::too_many_arguments)]
    fn hc_inject_add_bf16(
        &self,
        _normed: &Tensor,
        _inject_w: &Tensor,
        _x: &Tensor,
        _block: &Tensor,
        _out: &Tensor,
        _t: usize,
        _h: usize,
        _hc: usize,
    ) -> Result<bool, BackendError> {
        Ok(false)
    }

    fn rmsnorm_grouped(
        &self,
        _x: &Tensor,
        _w: &Tensor,
        _y: &Tensor,
        _group: usize,
        _eps: f32,
        _one_plus: bool,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "rmsnorm_grouped: бэкенд не умеет".into(),
        ))
    }

    /// Сумма групп подряд идущих строк: X (rows, D) → Y (rows/groups, D),
    /// `y[i] = Σ_{c<groups} x[i*groups + c]`. Опора hyper-connections
    /// qwen4exp: остаточный поток — hc строк [hc, dim] на токен, свёртка
    /// потоков в один и есть эта сумма.
    ///
    /// Дефолт — не поддержано: у hyper.rs есть честный host-фолбэк, а
    /// CUDA/Metal-ядра добавятся вместе с fused-HC (Э3.3).
    fn sum_rows_grouped(
        &self,
        _x: &Tensor,
        _y: &Tensor,
        _groups: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "sum_rows_grouped: бэкенд не умеет".into(),
        ))
    }

    /// Как sum_rows_grouped, но с умножением результата на скаляр `scale`.
    fn sum_rows_grouped_scaled(
        &self,
        x: &Tensor,
        y: &Tensor,
        groups: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let t = self.zeros(y.shape().to_vec())?;
        self.sum_rows_grouped(x, &t, groups)?;
        self.scale(&t, y, scale)
    }

    /// Раскладка выхода блока по потокам hyper-connections:
    /// block (T, D) × w (T, groups) → Y (T, groups·D),
    /// `y[t, c·D + k] = block[t, k] · w[t, c]`.
    fn hc_scatter(&self, _block: &Tensor, _w: &Tensor, _y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "hc_scatter: бэкенд не умеет".into(),
        ))
    }

    /// Роутер MoE НА УСТРОЙСТВЕ: softmax по всем экспертам, top-k (ничьи —
    /// меньший индекс), при `norm` — нормировка top-k (clamp 6.1e-5), затем
    /// масштаб. Пишет `ids` (u32 [T, k]) и `weights` (f32 [T, k]).
    ///
    /// Зачем: host-роутинг требует чтения логитов на CPU — по одной
    /// синхронизации GPU→CPU на слой на токен, и декод MoE упирается в это.
    /// Дефолт — не поддержано (тогда остаётся честный host-путь).
    fn moe_route(
        &self,
        _logits: &Tensor,
        _ids: &Tensor,
        _weights: &Tensor,
        _k: usize,
        _norm: bool,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_route: бэкенд не умеет роутер на устройстве".into(),
        ))
    }

    /// Парный клип q и rel из слитной проекции q‖rel одним запуском:
    /// q — столбцы `[0, h·d)`, rel — `[h·d, h·d + h·nr)`. Дефолт — два
    /// вызова `inkling_clip_heads_off`; OpenCL переопределяет одним ядром.
    #[allow(clippy::too_many_arguments)]
    fn inkling_clip_qr(
        &self,
        x: &Tensor,
        q_scale: &Tensor,
        rel_scale: &Tensor,
        h: usize,
        d: usize,
        nr: usize,
        tq: f32,
        tr: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let q = self.inkling_clip_heads_off(x, Some(q_scale), h, d, tq, 0)?;
        let r = self.inkling_clip_heads_off(x, Some(rel_scale), h, nr, tr, h * d)?;
        Ok((q, r))
    }

    /// L2-клип по головам (QK-клип Inkling): v = x·scale (по каналу, если
    /// задан), затем v · t/max(‖v‖, t) — норма головы длины `dim`.
    /// `scale: None` — клип без per-channel множителя (K-путь эталона).
    /// Формы: x [T, heads·dim]; scale [heads·dim] или None; выход [T, heads·dim].
    ///
    /// 08.12: вариант со СМЕЩЕНИЕМ СТОЛБЦА — для слитных проекций (q‖rel,
    /// k‖v), чтобы не заводить вид-тензоры (у OpenCL нет вида со смещением,
    /// а наивный `clCreateSubBuffer` ломает владение буфером в пуле).
    /// Дефолт: `off == 0` делегирует в обычный клип; `off != 0` — честный
    /// отказ (GPU-бэкенд не считает на CPU). Реализация — в OpenCL.
    /// Пост-обработка K/V после свёрток одним шагом: QK-клип K
    /// (`scale=None`, порог `clip_t`) и `rmsnorm_head` V (вес `w`, eps `eps`).
    /// Дефолт — два вызова (`inkling_clip_heads` + `rmsnorm_head`); OpenCL
    /// склеивает в одно ядро `post_kv`.
    #[allow(clippy::too_many_arguments)]
    fn inkling_post_kv(
        &self,
        kc: &Tensor,
        vc: &Tensor,
        w: &Tensor,
        hkv: usize,
        d: usize,
        clip_t: f32,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let k = self.inkling_clip_heads(kc, None, hkv, d, clip_t)?;
        let v = self.zeros(vc.shape().to_vec())?;
        self.rmsnorm_head(vc, w, &v, hkv, eps)?;
        Ok((k, v))
    }

    /// `inkling_post_kv` + запись сразу в KV-кэш `[1, cap, hkv*d]` в позиции
    /// `pos .. pos+t-1`. Дефолт — post_kv + `kv_update2`; OpenCL пишет сразу
    /// в кэш одним ядром (`post_kv_cache`), без промежуточных K/V.
    #[allow(clippy::too_many_arguments)]
    fn inkling_post_kv_cache(
        &self,
        kc: &Tensor,
        vc: &Tensor,
        w: &Tensor,
        kck: &Tensor,
        vck: &Tensor,
        hkv: usize,
        d: usize,
        clip_t: f32,
        eps: f32,
        pos: usize,
    ) -> Result<(), BackendError> {
        let (rows, c) = (kc.shape()[0], kc.shape()[1]);
        let g = hkv * d;
        if vc.shape() != kc.shape()
            || c != g
            || kck.shape().len() != 3
            || kck.shape()[0] != 1
            || kck.shape()[2] != g
            || vck.shape() != kck.shape()
        {
            return Err(BackendError::Shape(format!(
                "inkling_post_kv_cache: kc{:?} vc{:?} kck{:?} vck{:?} при hkv={hkv} d={d}",
                kc.shape(),
                vc.shape(),
                kck.shape(),
                vck.shape()
            )));
        }
        if pos + rows > kck.shape()[1] {
            return Err(BackendError::Shape(format!(
                "inkling_post_kv_cache: pos={pos}+rows={rows} > cap={}",
                kck.shape()[1]
            )));
        }
        let (k, v) = self.inkling_post_kv(kc, vc, w, hkv, d, clip_t, eps)?;
        let ksrc = k.view(vec![1, rows, g]);
        let vsrc = v.view(vec![1, rows, g]);
        self.kv_update2(kck, vck, &ksrc, &vsrc, pos)
    }

    fn inkling_clip_heads_off(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        heads: usize,
        dim: usize,
        t: f32,
        off: usize,
    ) -> Result<Tensor, BackendError> {
        let _ = off;
        if off != 0 {
            return Err(BackendError::UnsupportedFormat(
                "inkling_clip_heads_off: смещение столбца не реализовано на этом бэкенде".into(),
            ));
        }
        self.inkling_clip_heads(x, scale, heads, dim, t)
    }

    fn inkling_clip_heads(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        heads: usize,
        dim: usize,
        t: f32,
    ) -> Result<Tensor, BackendError> {
        let (rows, cols) = (x.shape()[0], x.shape()[1]);
        if cols != heads * dim {
            return Err(BackendError::Shape(format!(
                "inkling_clip_heads: cols={cols} != heads·dim={}",
                heads * dim
            )));
        }
        let xv = self.to_cpu_f32(x)?;
        let sv = match scale {
            Some(sc) => Some(self.to_cpu_f32(sc)?),
            None => None,
        };
        let mut y = vec![0.0f32; rows * cols];
        for r in 0..rows {
            for hh in 0..heads {
                let base = r * cols + hh * dim;
                let mut nrm = 0.0f32;
                for i in 0..dim {
                    let v = xv[base + i] * sv.as_ref().map(|s| s[hh * dim + i]).unwrap_or(1.0);
                    nrm += v * v;
                }
                let f = t / nrm.sqrt().max(t);
                for i in 0..dim {
                    let v = xv[base + i] * sv.as_ref().map(|s| s[hh * dim + i]).unwrap_or(1.0);
                    y[base + i] = v * f;
                }
            }
        }
        self.from_cpu_f32(&y, x.shape().to_vec())
    }

    /// Активация «situ» Inkling (ADR-ИНК-1): для пары (gate g, up u)
    ///   act = β·tanh(g/β)·sigmoid(g) · λ·tanh(u/λ),
    /// где β = situ_beta, λ = situ_linear_beta. Вход [T, 2F] (g — первая
    /// половина строки, u — вторая), выход [T, F].
    fn inkling_situ(
        &self,
        gu: &Tensor,
        f: usize,
        beta: f32,
        linear_beta: f32,
    ) -> Result<Tensor, BackendError> {
        let (rows, cols) = (gu.shape()[0], gu.shape()[1]);
        if cols != 2 * f {
            return Err(BackendError::Shape(format!(
                "inkling_situ: cols={cols} != 2·F={}",
                2 * f
            )));
        }
        let gv = self.to_cpu_f32(gu)?;
        let mut y = vec![0.0f32; rows * f];
        for r in 0..rows {
            for i in 0..f {
                let g = gv[r * cols + i];
                let u = gv[r * cols + f + i];
                y[r * f + i] = (beta * (g / beta).tanh() * (1.0 / (1.0 + (-g).exp())))
                    * (linear_beta * (u / linear_beta).tanh());
            }
        }
        self.from_cpu_f32(&y, vec![rows, f])
    }

    /// Проекция на ОДНОГО эксперта по его id: y [n_rows, N] = a [row0..row0+
    /// n_rows, K] · experts[id]ᵀ, где `experts` — плоский тензор `[E·N, K]`
    /// (эксперт id занимает строки id·N..(id+1)·N). Нужен device-пути Inkling: срез
    /// эксперта как отдельный тензор на CUDA невозможен без смещённых видов
    /// (`view_offset` с ненулевым смещением — громкая паника по ревью О8),
    /// а копировать срез на каждый токен дороже, чем один запуск с id.
    /// Дефолт — host-путь (эталон); CUDA/Metal переопределяют кернелом.
    fn inkling_expert_gemm(
        &self,
        a: &Tensor,
        experts: &Tensor,
        id: usize,
        out_rows: usize,
        row0: usize,
        n_rows: usize,
    ) -> Result<Tensor, BackendError> {
        let (t_all, k) = (a.shape()[0], a.shape()[1]);
        if row0 + n_rows > t_all {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm: строки [{row0}, {}) вне {t_all}",
                row0 + n_rows
            )));
        }
        let av = self.to_cpu_f32(a)?;
        let wv = self.to_cpu_f32(experts)?;
        let e = experts.shape()[0] / out_rows;
        if id >= e {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm: id={id} вне [0, {e})"
            )));
        }
        let w = &wv[id * out_rows * k..(id + 1) * out_rows * k];
        let mut y = vec![0.0f32; n_rows * out_rows];
        for j in 0..n_rows {
            let src = (row0 + j) * k;
            for r in 0..out_rows {
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += av[src + i] * w[r * k + i];
                }
                y[j * out_rows + r] = acc;
            }
        }
        self.from_cpu_f32(&y, vec![n_rows, out_rows])
    }

    /// Квантованный варианта [`Backend::inkling_expert_gemm`]: строка
    /// эксперта `id` читается из ПЛОТНОГО тензора `[E·N, K]` по формату
    /// (`fmt`: 0=f32, 1=Q8_0, 2=IQ4_NL, 3=IQ3_S) с деквантом в ядре.
    /// `row_bytes` — байт на строку хранения (для f32 = 4·K).
    /// Дефолт — не поддержано: host-путь деквантует весь тензор, что для
    /// 128 экспертов IQ3_S = 3,8 ГБ на слой.
    #[allow(clippy::too_many_arguments)]
    fn inkling_expert_gemm_q(
        &self,
        _a: &Tensor,
        _experts: &Tensor,
        _id: usize,
        _out_rows: usize,
        _row0: usize,
        _n_rows: usize,
        _fmt: u32,
        _row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "inkling_expert_gemm_q: бэкенд не умеет квантованный экспертный gemv".into(),
        ))
    }

    /// Батчевый экспертный gemv (mul_mat_id, этап 1.6): ОДИН запуск на все
    /// пары (токен, слот). `a` — активации, `ids` — id экспертов (числа в
    /// f32-тензоре, как у `inkling_route`), `experts` — упакованный
    /// `[E·N, K]` (`fmt`/`row_bytes` как у `inkling_expert_gemm_q`).
    /// `per_slot = true` — у каждой пары своя строка `a` (`[k·T, K]`, down);
    /// иначе строка общая на токен (`[T, K]`, gate/up), номер строки = p / k_used
    /// (`k_used` передаётся явно: по сплюснутому ids его не восстановить).
    /// Выход `[n_pairs, N]`.
    #[allow(clippy::too_many_arguments)]
    fn inkling_experts_mv_q(
        &self,
        a: &Tensor,
        experts: &Tensor,
        ids: &Tensor,
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        per_slot: bool,
        fmt: u32,
        _row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        // Host-эталон — только f32-веса (упакованные требуют декванта,
        // который на CPU делает загрузчик, а не оп).
        if fmt != 0 {
            return Err(BackendError::UnsupportedFormat(
                "inkling_experts_mv_q: host-эталон только для fmt=0 (f32)".into(),
            ));
        }
        let k = a.shape()[1];
        let n = out_rows;
        let av = self.to_cpu_f32(a)?;
        let ev = self.to_cpu_f32(experts)?;
        let iv = self.to_cpu_f32(ids)?;
        let e_total = ev.len() / (n * k);
        let mut y = vec![0.0f32; n_pairs * n];
        for p in 0..n_pairs {
            let id = iv[p] as usize;
            if id >= e_total {
                return Err(BackendError::Shape(format!(
                    "inkling_experts_mv_q: id={id} вне [0, {e_total})"
                )));
            }
            let row = if per_slot { p } else { p / k_used };
            let src = &av[row * k..(row + 1) * k];
            let wbase = id * n * k;
            for r in 0..n {
                let wr = &ev[wbase + r * k..wbase + (r + 1) * k];
                let mut acc = 0.0f32;
                for i in 0..k {
                    acc += src[i] * wr[i];
                }
                y[p * n + r] = acc;
            }
        }
        self.from_cpu_f32(&y, vec![n_pairs, n])
    }

    /// То же, что [`Backend::inkling_experts_mv_q`], но ids уже на хосте:
    /// бэкенд не делает повторное блокирующее чтение ids с устройства (OpenCL
    /// строит план прямо из `ids_host`, без readback). Дефолт поднимает ids
    /// в f32-тензор и зовёт `inkling_experts_mv_q`.
    #[allow(clippy::too_many_arguments)]
    fn inkling_experts_mv_q_host(
        &self,
        a: &Tensor,
        experts: &Tensor,
        ids_host: &[i32],
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        per_slot: bool,
        fmt: u32,
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        let v: Vec<f32> = ids_host.iter().map(|&x| x as f32).collect();
        let ids = self.from_cpu_f32(&v, vec![v.len()])?;
        self.inkling_experts_mv_q(
            a, experts, &ids, n_pairs, k_used, out_rows, per_slot, fmt, row_bytes,
        )
    }

    /// Взвешенная сумма слотов: acc[t, :] = Σ_s w[t·k + s] · src[t·k + s, :].
    /// Порядок сложения — слоты по возрастанию (детерминизм).
    fn inkling_moe_acc(
        &self,
        src: &Tensor,
        w: &Tensor,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        let sv = self.to_cpu_f32(src)?;
        let wv = self.to_cpu_f32(w)?;
        if sv.len() != t * k * e || wv.len() != t * k {
            return Err(BackendError::Shape(format!(
                "inkling_moe_acc: src {} != t·k·e {}, w {} != t·k {}",
                sv.len(),
                t * k * e,
                wv.len(),
                t * k
            )));
        }
        let mut acc = vec![0.0f32; t * e];
        for j in 0..t {
            for s in 0..k {
                let ww = wv[j * k + s];
                let base = (j * k + s) * e;
                for i in 0..e {
                    acc[j * e + i] += ww * sv[base + i];
                }
            }
        }
        self.from_cpu_f32(&acc, vec![t, e])
    }

    /// Fused-финал MoE: взвешенная сумма слотов + post-conv (+остаток).
    /// `src` — dn_batch [t·k, e], `w` — веса слотов [t·k], `w_conv` [e, kc],
    /// `state` [e, kc−1], `add` — остаток [t, e]. Дефолт — `inkling_moe_acc`
    /// + `inkling_conv_add`; OpenCL на декоде (t=1) делает это одним ядром.
    #[allow(clippy::too_many_arguments)]
    fn inkling_moe_acc_conv_add(
        &self,
        src: &Tensor,
        w: &Tensor,
        w_conv: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let acc = self.inkling_moe_acc(src, w, t, k, e)?;
        self.inkling_conv_add(&acc, w_conv, None, state, add)
    }

    /// Fused `(a + b) → conv_add`: сложение двух векторов MoE (локальный +
    /// сосед) сразу внутри post-conv. Дефолт — `add` + `inkling_conv_add`.
    fn inkling_add_conv_add(
        &self,
        a: &Tensor,
        b: &Tensor,
        w: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let y = self.zeros(a.shape().to_vec())?;
        self.add(a, b, &y)?;
        self.inkling_conv_add(&y, w, None, state, add)
    }

    /// Финальный fused-шаг MoE: down-проекция слотов экспертов + взвешенная
    /// сумма + post-conv (+остаток) за один проход. Дефолт — прежние шаги:
    /// `inkling_experts_mv_q_host(..., per_slot=true)` + `inkling_moe_acc_conv_add`.
    #[allow(clippy::too_many_arguments)]
    fn inkling_moe_down_final(
        &self,
        act: &Tensor,
        experts: &Tensor,
        ids_host: &[i32],
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        fmt: u32,
        row_bytes: usize,
        w: &Tensor,
        w_conv: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let dn = self.inkling_experts_mv_q_host(
            act, experts, ids_host, n_pairs, k_used, out_rows, true, fmt, row_bytes,
        )?;
        self.inkling_moe_acc_conv_add(&dn, w, w_conv, state, add, t, k, e)
    }

    /// EP-партиал (t=1): down-проекция своих пар (`ids_host`) с per-slot
    /// входом `act [n_pairs, f]` + взвешенная сумма в один вектор `[1, out_rows]`.
    /// Дефолт — прежние два шага; OpenCL на IQ4_NL фьюзит в одно ядро.
    #[allow(clippy::too_many_arguments)]
    fn inkling_moe_down_sum(
        &self,
        act: &Tensor,
        experts: &Tensor,
        ids_host: &[i32],
        n_pairs: usize,
        out_rows: usize,
        fmt: u32,
        row_bytes: usize,
        w: &Tensor,
    ) -> Result<Tensor, BackendError> {
        let dn = self.inkling_experts_mv_q_host(
            act, experts, ids_host, n_pairs, n_pairs, out_rows, true, fmt, row_bytes,
        )?;
        self.inkling_moe_acc(&dn, w, 1, n_pairs, out_rows)
    }

    /// Роутер Inkling-2 НА УСТРОЙСТВЕ (ADR-ИНК-1, этап 1.4): sigmoid по
    /// всем экспертам, `bias` (`exp_probs_b`) участвует ТОЛЬКО в выборе
    /// top-k, веса — из несмещённых вероятностей, нормировка их суммой
    /// (+1e-20) и × `scale` (route_scale = 8). Ничьи — меньший индекс.
    ///
    /// Пишет `ids` ([T, k]) и `weights` (f32 [T, k]). Хранение ids: бэкенд
    /// с u32-тензорами пишет u32; бэкенд без них — ТЕ ЖЕ числа в f32-тензоре
    /// (id < 2²⁴ представляется точно; чтение — to_cpu_f32). Зачем: host-путь
    /// требует чтения [T, E] логитов на CPU — синхронизация на КАЖДОЕ
    /// посещение слоя; норма плана — ≤1 на посещение.
    ///
    /// Дефолт — не поддержано: эталон семантики (`MoeConfig::
    /// route_row_with_bias`) живёт на хосте, и молчаливый host-редирект
    /// вернул бы ту самую синхронизацию, которую оп убирает. Вызывающий
    /// (forward плагина) при отказе уходит на host-путь явно.
    fn inkling_route(
        &self,
        _logits: &Tensor,
        _bias: Option<&Tensor>,
        _ids: &Tensor,
        _weights: &Tensor,
        _k: usize,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "inkling_route: бэкенд не умеет роутер на устройстве".into(),
        ))
    }

    /// MoE-проекция по идентификаторам экспертов (порт идеи llama.cpp
    /// `mul_mat_id`, декод): один вызов обслуживает все слоты top-k вместо
    /// отдельного matvec на эксперта.
    ///
    /// * `a` — активации: `[K]` при `per_slot = false` (проекции up/gate,
    ///   строка общая для всех слотов) или `[k, K]` при `per_slot = true`
    ///   (проекция down: у каждого слота свой вход);
    /// * `ids` — идентификаторы выбранных экспертов (u32, len = k),
    ///   `weights` — их веса роутера (f32; используются при `per_slot = true`);
    /// * `b` — плоские веса экспертов `[n_expert * n_rows, K]` (нативный
    ///   квант), `c` — выход: `[k, n_rows]` при `per_slot = false` или
    ///   `[n_rows]` (сумма `Σ w_j · dot_j`) при `per_slot = true`.
    ///
    /// Дефолт — не поддержано: MoE-путь обязан падать громко на бэкенде без
    /// реализации, а не считать по одному эксперту молча.
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_mv(
        &self,
        _a: &Tensor,
        _ids: &Tensor,
        _weights: &Tensor,
        _b: &Tensor,
        _c: &Tensor,
        _n_rows: usize,
        _per_slot: bool,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_experts_mv: бэкенд не умеет mul_mat_id".into(),
        ))
    }

    /// Непрямой sgemm `mul_mat_id` — путь ЭТАЛОНА при ≥32 токенах ubatch
    /// (ggml_metal_op_mul_mat_id_use_mm: has_simdgroup_mm && ne00>=64 &&
    /// ne21>=32). Порядок суммирования отличается от mv_id ⇒ для побитового
    /// паритета префилла MoE обязателен.
    ///
    /// * `a` — src1: `[t, K]` при `ne11 = 1` (вещание по слотам, gate/up) или
    ///   `[t*k, ffn]` при `ne11 = k` (down); `nb11`/`nb12` — байтовые шаги
    ///   слота и токена;
    /// * `ids` — `[t*k]` u32 (слот быстрее токена, как `nb21 = k` у оркала);
    /// * `b` — плоские веса экспертов `[E, n_rows, K]`;
    /// * `c` — выход `[t, k, n_rows]` f32 БЕЗ весов (веса — `moe_acc_slots`).
    #[allow(clippy::too_many_arguments)]
    fn moe_experts_mm(
        &self,
        _a: &Tensor,
        _ids: &Tensor,
        _b: &Tensor,
        _c: &Tensor,
        _n_rows: usize,
        _n_expert: usize,
        _t: usize,
        _k: usize,
        _ne11: usize,
        _nb11: u64,
        _nb12: u64,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_experts_mm: бэкенд не умеет mul_mm_id".into(),
        ))
    }

    /// Взвешенная сумма слотов: `acc[t, d] += Σ_j w[t*k + j] · src[(t*k + j), d]`.
    /// Порядок сложения — слоты по возрастанию из нуля (тот же, что
    /// последовательных `add_scaled` в по-слотовом пути).
    fn moe_acc_slots(
        &self,
        _src: &Tensor,
        _w: &Tensor,
        _acc: &Tensor,
        _t: usize,
        _k: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "moe_acc_slots: бэкенд не умеет".into(),
        ))
    }

    /// SwiGLU оркального графа MoE: `y = (x / (1 + exp(-x))) · u` ОДНИМ
    /// кернелом (ggml GGML_OP_GLU/SWIGLU). Двухпроходный silu+mul не битуется
    /// из-за регистровой свёртки деления в кернеле оркала.
    fn swiglu(&self, _x: &Tensor, _u: &Tensor, _y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "swiglu: бэкенд не умеет".into(),
        ))
    }

    // ── GLU ──
    /// Gated linear unit: X (rows, 2d) → Y (rows, d), y = a·sigmoid(b).
    fn glu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    // ── repeat (broadcast in time) ──
    /// Time-axis ×2 upsampling: X (B, T, D) → Y (B, 2T, D), each frame
    /// duplicated: y[b, 2t + {0,1}, d] = x[b, t, d].
    fn repeat(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    // ── fused add forms ──
    /// Y = A + scale·B (elementwise, same shapes).
    fn add_scaled(
        &self,
        a: &Tensor,
        b: &Tensor,
        y: &Tensor,
        scale: f32,
    ) -> Result<(), BackendError>;
    /// 2D bias add — ELEMENTWISE (x + b, same shapes; legacy Metal name).
    /// Use [`Backend::add`] for the same semantics; kept for parity with the
    /// Metal engine's `add_bias2d_f32` kernel.
    fn add_bias2d(&self, x: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    // ── fused attention kernels ──
    /// Autoregressive GQA attention (TTS DualAR), fused: softmax(QKᵀ/√hd)·V
    /// with optional causal mask. Q (B,Tq,D), K/V (B,Tkv,D), y (B,Tq,D);
    /// n_heads query heads, kv_heads key/value heads (GQA repeat), hd head dim.
    /// Softmax statistics in f32 (f32-compute).
    #[allow(clippy::too_many_arguments)]
    fn attn_ar(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<(), BackendError>;
    /// Prefill-внимание с каузальной границей: запросы [0..tq) имеют
    /// абсолютные позиции [q_pos0..q_pos0+tq), ключи за максимальной видимой
    /// позицией чанка не читаются (точное сокращение работы для causal/QSA).
    /// Дефолт — общий attn_ar (маска уже содержит -inf).
    #[allow(clippy::too_many_arguments)]
    fn attn_ar_prefill_causal(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
        _q_pos0: usize,
    ) -> Result<(), BackendError> {
        self.attn_ar(q, k, v, mask, y, n_heads, kv_heads, hd)
    }
    /// Fused multi-head self-attention (STT Conformer): Q/K/V (B,T,D) with
    /// D = H·HD (H = sc.shape[1]). `sc` (B,H,T,T) is the scores workspace —
    /// the leader (mode 0) writes scores, non-leaders (mode 1) read them
    /// (pre-masked); mode 2 = uniform. `mask` (T,T) bias (0 / -10000) or
    /// null. Softmax statistics in f32 (f32-compute).
    #[allow(clippy::too_many_arguments)]
    fn mhsa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sc: &Tensor,
        mask: Option<&Tensor>,
        mode: u32,
        y: &Tensor,
    ) -> Result<(), BackendError>;
    /// Uniform attention (STT): Y = mean over the time axis of V (B,T,C) → (B,C).
    fn uniform_attn(&self, v: &Tensor, y: &Tensor) -> Result<(), BackendError>;

    /// Bidirectional MHSA with relative positions (NeMo conformer rel_pos /
    /// icefall zipformer): q/k/v (T, H·dk), p (2T−1, H·dp), u/vb (H·dk, the
    /// per-head pos biases flattened), y (T, H·dk).
    /// scores = ((q+u)·kᵀ + shift((q+v)·pᵀ)) / √dk; softmax over keys;
    /// y = softmax·v. `mode` 0 = NeMo Transformer-XL shift, 1 = zipformer
    /// direct shift. When `w0` is Some the head-0 post-softmax weights
    /// (T, T) are written there (zipformer nonlin attention). f32-compute.
    #[allow(clippy::too_many_arguments)]
    fn mhsa_rel_pos(
        &self,
        _q: &Tensor,
        _k: &Tensor,
        _v: &Tensor,
        _qp: &Tensor,
        _p: &Tensor,
        _u: &Tensor,
        _vb: &Tensor,
        _y: &Tensor,
        _wfull: Option<&Tensor>,
        _dk: usize,
        _dp: usize,
        _mode: u32,
        _scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "mhsa_rel_pos: backend does not implement relative-position attention".into(),
        ))
    }

    /// Per-head attention application over time (zipformer SelfAttention):
    /// y (T, H·vh) = w (H, T, T) · x (T, H·vh). f32-compute.
    fn mhsa_apply_weights(
        &self,
        _w: &Tensor,
        _x: &Tensor,
        _y: &Tensor,
        _vh: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "mhsa_apply_weights: backend does not implement attention-weight application".into(),
        ))
    }

    // ── KV cache ──
    /// Write SRC (B, Tq, D) into DST (B, cap, D) starting at position `pos`.
    /// Quantized KV formats quantize on write here; fused attention
    /// dequantizes inline on read (per-component KV config).
    fn kv_update(&self, dst: &Tensor, src: &Tensor, pos: usize) -> Result<(), BackendError>;

    /// Запись ПАРЫ KV одним опом: у Inkling K и V всегда пишутся вместе в
    /// одном визите, и два запуска ядра подряд стоят лишние ~5 мс у Adreno.
    /// Дефолт — два отдельных `kv_update` (поведение идентично).
    #[allow(clippy::too_many_arguments)]
    fn kv_update2(
        &self,
        dst_k: &Tensor,
        dst_v: &Tensor,
        src_k: &Tensor,
        src_v: &Tensor,
        pos: usize,
    ) -> Result<(), BackendError> {
        self.kv_update(dst_k, src_k, pos)?;
        self.kv_update(dst_v, src_v, pos)
    }

    /// Пакетный шаг (слоты): строка `row` приёмника DST (1, cap, D) ← SRC
    /// (1, 1, D). Сборка строк разных слотов в один батч-тензор.
    ///
    /// Отдельный оп, а не `scale` по `view_offset`: на CPU `view_offset`
    /// КОПИРУЕТ (запись через него теряется), поэтому CPU-ветка пишет в
    /// хранилище напрямую. f32-only: строки пакета — активации.
    fn row_write(&self, dst: &Tensor, src: &Tensor, row: usize) -> Result<(), BackendError> {
        let d = dst.shape()[2];
        if src.shape() != [1, 1, d] {
            return Err(BackendError::Shape(format!(
                "row_write: src {:?} не (1,1,{d})",
                src.shape()
            )));
        }
        if row * d + d > dst.shape()[1] * d {
            return Err(BackendError::Shape(format!(
                "row_write: строка {row} за пределами (1,{},{d})",
                dst.shape()[1]
            )));
        }
        #[cfg(feature = "cpu")]
        if matches!(dst.inner, TensorInner::Cpu(_)) {
            let s = self.to_cpu_f32(src)?;
            dst.cpu_write()[row * d..row * d + d].copy_from_slice(&s);
            return Ok(());
        }
        // Metal: view_offset — реальный вид на буфер, запись попадает по
        // смещению. CUDA упадёт громко в view_offset (нужен свой оп — Ф9).
        self.scale(src, &dst.view_offset(vec![1, 1, d], row * d), 1.0)
    }

    /// Read row `row` of a (rows, d) activation tensor as (1, 1, d).
    ///
    /// Read-only counterpart of `row_write`: CPU/Metal take a `view_offset`,
    /// while CUDA has no offset views (a nonzero `elem_offset` panics), so its
    /// impl copies the row device-side. Used by the chunked prefill's last-row
    /// logits and by the batch MTP hidden-row feed.
    fn row_view(
        &self,
        x: &Tensor,
        rows: usize,
        d: usize,
        row: usize,
    ) -> Result<Tensor, BackendError> {
        let n: usize = x.shape().iter().product();
        if n != rows * d || row >= rows {
            return Err(BackendError::Shape(format!(
                "row_view: {:?} is not ({rows}, {d}) or row {row} out of range",
                x.shape()
            )));
        }
        // view_offset takes the shape and the offset itself; a plain `view`
        // first would demand the same numel and panic (CPU 1024 != 9216).
        Ok(x.view_offset(vec![1, 1, d], row * d))
    }

    /// KV compaction shift (plan 1.6): rows [shift..pos) of the (B, cap, D)
    /// buffer → a NEW tensor with them at [0..pos−shift) (the rest zeroed),
    /// storage-dtype-preserving (f32 / f16 / q8_0 with the per-32-block
    /// scales). The source/destination regions are disjoint by construction
    /// (shift = pos/2). Returns a new tensor (a write-into-`buf` default is
    /// impossible — no storage access); CUDA shifts in place.
    fn kv_shifted(&self, buf: &Tensor, shift: usize, pos: usize) -> Result<Tensor, BackendError> {
        let (b, cap, d) = (buf.shape()[0], buf.shape()[1], buf.shape()[2]);
        let xh = download_in_dtype(self, buf)?;
        let n = (pos - shift) * d;
        let mut yh = vec![0.0f32; b * cap * d];
        for bi in 0..b {
            let src = bi * cap * d + shift * d;
            yh[bi * cap * d..bi * cap * d + n].copy_from_slice(&xh[src..src + n]);
        }
        reupload_in_dtype(self, buf, &yh)
    }

    /// KV re-rotation after a compaction shift (plan 1.6): the kept keys
    /// were stored rotated for their ORIGINAL absolute positions
    /// [shift..pos); after the shift they must carry the rotations of
    /// [0..pos−shift). Rotates every pair (2i, 2i+1) of every head by
    /// −shift·theta^(−2i/hd). Returns a new tensor; CUDA rotates in place.
    fn kv_rerotated(
        &self,
        k: &Tensor,
        shift: usize,
        head_dim: usize,
        theta: f32,
        // M-RoPE sections (mirror of rope_mrope_text): the pairs in the
        // "empty" (t) sector carry no position rotation; None = the plain
        // rope (all pairs rotate).
        mrope_sections: Option<[usize; 4]>,
    ) -> Result<Tensor, BackendError> {
        let (b, cap, d) = (k.shape()[0], k.shape()[1], k.shape()[2]);
        let nheads = d / head_dim;
        let pairs = head_dim / 2;
        let mut xh = download_in_dtype(self, k)?;
        let sect_dims = mrope_sections.map(|s| s[0] + s[1] + s[2]).unwrap_or(0);
        let rotates = |pi: usize| -> bool {
            if sect_dims == 0 {
                return true;
            }
            let (s0, s1, s2) = {
                let s = mrope_sections.unwrap();
                (s[0], s[1], s[2])
            };
            let sector = pi % sect_dims;
            (sector.is_multiple_of(3) && sector < 3 * s0)
                || (sector % 3 == 1 && sector < 3 * s1)
                || (sector % 3 == 2 && sector < 3 * s2)
        };
        for row in 0..b * cap {
            for hh in 0..nheads {
                let hbase = row * d + hh * head_dim;
                for pi in 0..pairs {
                    if !rotates(pi) {
                        continue;
                    }
                    let ang = -(shift as f32) * theta.powf(-2.0 * pi as f32 / head_dim as f32);
                    let (c, s) = (ang.cos(), ang.sin());
                    // HALVES layout — mirror of `rope_standard`, `rope_mrope_text`
                    // and the CUDA/Metal rerotate kernels: pair `pi` is
                    // (elem pi, elem pi + hd/2). The previous adjacent-pair
                    // access (2*pi, 2*pi+1) rotated a different pairing than
                    // the forward rope, so it was not the inverse operation.
                    let half = head_dim / 2;
                    let (x, y) = (xh[hbase + pi], xh[hbase + pi + half]);
                    xh[hbase + pi] = x * c - y * s;
                    xh[hbase + pi + half] = x * s + y * c;
                }
            }
        }
        reupload_in_dtype(self, k, &xh)
    }

    // ── codebook search (DAC) ──
    /// For every row of X (B·T, D) find the nearest row of `table` (V, D)
    /// (L2) and write its index into `idx` (host buffer, len B·T).
    fn codebook_search(
        &self,
        x: &Tensor,
        table: &Tensor,
        idx: &mut [u32],
    ) -> Result<(), BackendError>;
}

#[cfg(test)]
mod inkling_ops_tests {
    //! Семантика суиты `inkling_*` на CPU-дефолтах. Возможности из ревью
    //! О4: окно НА ДЕКОДЕ, sinks, rel-pos бины, conv-KV состояние. Паритет
    //! с принятым оракулом (visit/ссылочные функции плагина) — тесты
    //! `plugins::inkling::model::tests::backend_ops_match_oracle`.

    use super::*;
    use crate::cpu::CpuBackend;

    fn b() -> CpuBackend {
        CpuBackend
    }

    fn t1(data: &[f32], shape: &[usize]) -> Tensor {
        CpuBackend.from_cpu_f32(data, shape.to_vec()).unwrap()
    }

    /// Внимание на ДЕКОДЕ (T=1) с окном: видны только dist < W, плюс
    /// sink-логит 0 в знаменателе. q·k = 0 (k=0), table = 0 ⇒ все видимые
    /// логиты 0, m = 0 ⇒ каждый видимый ключ и sink весят поровну:
    /// p = 1/(n_vis + 1). W=3, pos0=10 ⇒ видны kv_pos 8, 9, 10.
    #[test]
    fn attn_window_applies_on_decode() {
        let bb = b();
        let (h, hkv, d, s) = (1usize, 1, 2, 11);
        let g = hkv * d;
        let q = t1(&[1.0, 1.0], &[1, h * d]); // T=1
        let k = vec![0.0f32; s * g]; // все dot = 0
        let v: Vec<f32> = (0..s)
            .flat_map(|p| [(p + 1) as f32, (p + 2) as f32])
            .collect();
        // table: [(x_ext+1)=5, h, t=1] — все бины нулевые
        let table = t1(&[0.0; 5], &[5, h, 1]);
        let y = bb
            .inkling_attn(
                &q,
                &t1(&k, &[s, g]),
                &t1(&v, &[s, g]),
                &table,
                h,
                hkv,
                d,
                4,
                10,
                1,
                Some(3),
                s,
            )
            .unwrap();
        let yv = bb.to_cpu_f32(&y).unwrap();
        // видимые v: (9,10), (10,11), (11,12); знаменатель 3 видимых + sink
        let exp0 = (9.0 + 10.0 + 11.0) / 4.0;
        let exp1 = (10.0 + 11.0 + 12.0) / 4.0;
        assert!((yv[0] - exp0).abs() < 1e-6, "o0={} exp={exp0}", yv[0]);
        assert!((yv[1] - exp1).abs() < 1e-6, "o1={} exp={exp1}", yv[1]);
    }

    /// Без окна (полный слой) — причинность на префилле: позиция j видит
    /// ключи 0..pos0+j+1; будущее не утекает.
    #[test]
    fn attn_causal_without_window() {
        let bb = b();
        let (h, hkv, d, s) = (1usize, 1, 1, 3);
        let q = t1(&[1.0, 1.0], &[2, h * d]);
        let k = vec![0.0f32; s * g1(hkv, d)];
        let g = g1(hkv, d);
        // v-строки помечены номером ключа: вклад невидимого ключа дал бы
        // завышенный номер в среднем
        let v: Vec<f32> = (0..s).map(|p| p as f32).collect();
        let table = t1(&[0.0; 10], &[5, h, 2]);
        let y = bb
            .inkling_attn(
                &q,
                &t1(&k, &[s, g]),
                &t1(&v, &[s, g]),
                &table,
                h,
                hkv,
                d,
                4,
                1,
                2,
                None,
                s,
            )
            .unwrap();
        let yv = bb.to_cpu_f32(&y).unwrap();
        // j=0 (абс. позиция 1): ключи 0,1 → p=1/3 + sink → o=(0+1)/3
        assert!((yv[0] - 1.0 / 3.0).abs() < 1e-6, "o(j0)={}", yv[0]);
        // j=1 (абс. позиция 2): ключи 0,1,2 → p=1/4 + sink → o=(0+1+2)/4
        assert!((yv[1] - 0.75).abs() < 1e-6, "o(j1)={}", yv[1]);
    }

    fn g1(hkv: usize, d: usize) -> usize {
        hkv * d
    }

    /// Rel-pos бины: дистанция > x_ext зажимается на последний бин
    /// (у llama.cpp — bin «дальше охвата»); sinks уже в таблице.
    #[test]
    fn attn_rel_bins_clamp_at_extent() {
        let bb = b();
        let (h, hkv, d, s) = (1usize, 1, 1, 4);
        let g = g1(hkv, d);
        let q = t1(&[1.0; 4], &[4, h * d]); // dot=1, scale=1 (d=1)
        let k = t1(&vec![1.0f32; s * g], &[s, g]);
        let v = t1(&[1.0, 2.0, 3.0, 4.0], &[s, g]);
        // бины: dist 0 → 10, dist 1 → 20, dist ≥2 → 30 (зажим на x_ext=2);
        // строки бинов, каждая на все T
        let table = t1(
            &[
                10.0, 10.0, 10.0, 10.0, 20.0, 20.0, 20.0, 20.0, 30.0, 30.0, 30.0, 30.0,
            ],
            &[3, h, 4],
        );
        let y = bb
            .inkling_attn(&q, &k, &v, &table, h, hkv, d, 2, 3, 4, None, s)
            .unwrap();
        let yv = bb.to_cpu_f32(&y).unwrap();
        // логиты по kv_pos: 31, 31, 21, 11 (dist 3,2,1,0 → бины 2,2,1,0);
        // m=31 ⇒ p = (1, 1, e^-10, e^-20)/z
        let z = 2.0 + (-10.0f32).exp() + (-20.0f32).exp();
        let exp = (1.0 + 2.0 + 3.0 * (-10.0f32).exp() + 4.0 * (-20.0f32).exp()) / z;
        assert!((yv[0] - exp).abs() < 1e-6, "o={} exp={exp}", yv[0]);
    }

    /// Sink держит массу вероятностей: если все логиты сильно отрицательны
    /// (m = 0 от sink), сумма вероятностей по ключам + sink = 1.
    #[test]
    fn attn_sink_holds_probability_mass() {
        let bb = b();
        let (h, hkv, d, s) = (1usize, 1, 1, 2);
        let g = g1(hkv, d);
        let q = t1(&[0.0], &[1, h * d]); // dot = 0
        let k = t1(&[1.0, 1.0], &[s, g]);
        let v = t1(&[5.0, 7.0], &[s, g]);
        // таблица = −50 на всех бинах (x_ext=1: 2 бина) ⇒ логиты ≈ −50,
        // sink (логит 0) доминирует
        let table = t1(&[-50.0, -50.0], &[2, h, 1]);
        let _ = table.shape();
        let y = bb
            .inkling_attn(&q, &k, &v, &table, h, hkv, d, 1, 1, 1, None, s)
            .unwrap();
        let yv = bb.to_cpu_f32(&y).unwrap();
        // p_ключей = e^-50 / (2·e^-50 + 1) ≈ 0 → o ≈ 0, а не среднее v
        assert!(yv[0].abs() < 1e-10, "sink не доминирует: {}", yv[0]);
    }

    /// Conv-KV состояние: чанковый прогон (2+2) == одношаговому (4) и по
    /// выходу, и по финальному состоянию (инвариант инкрементального декода).
    #[test]
    fn conv_state_chunked_equals_oneshot() {
        let bb = b();
        let (c, k, t) = (3usize, 3, 4usize);
        let x: Vec<f32> = (0..t * c)
            .map(|i| (i as f32 * 0.37 - 0.5).clamp(-1.0, 1.0))
            .collect();
        let w: Vec<f32> = (0..c * k).map(|i| ((i % 5) as f32 - 0.3) * 0.4).collect();
        let st0: Vec<f32> = (0..c * (k - 1))
            .map(|i| (i as f32 * 0.11 - 0.2).clamp(-1.0, 1.0))
            .collect();
        let (y1, s1) = bb
            .inkling_conv(
                &t1(&x, &[t, c]),
                &t1(&w, &[c, k]),
                None,
                &t1(&st0, &[c, k - 1]),
            )
            .unwrap();
        // чанк 1
        let (ya, sa) = bb
            .inkling_conv(
                &t1(&x[..2 * c], &[2, c]),
                &t1(&w, &[c, k]),
                None,
                &t1(&st0, &[c, k - 1]),
            )
            .unwrap();
        // чанк 2 от состояния sa
        let sav = bb.to_cpu_f32(&sa).unwrap();
        let (yb, sb) = bb
            .inkling_conv(
                &t1(&x[2 * c..], &[2, c]),
                &t1(&w, &[c, k]),
                None,
                &t1(&sav, &[c, k - 1]),
            )
            .unwrap();
        let (y1v, yav, ybv, s1v, sbv) = (
            bb.to_cpu_f32(&y1).unwrap(),
            bb.to_cpu_f32(&ya).unwrap(),
            bb.to_cpu_f32(&yb).unwrap(),
            bb.to_cpu_f32(&s1).unwrap(),
            bb.to_cpu_f32(&sb).unwrap(),
        );
        for (i, (p, q)) in yav.iter().zip(&y1v[..2 * c]).enumerate() {
            assert!((p - q).abs() < 1e-6, "чанк1 y[{i}]");
        }
        for (i, (p, q)) in ybv.iter().zip(&y1v[2 * c..]).enumerate() {
            assert!((p - q).abs() < 1e-6, "чанк2 y[{i}]");
        }
        for (i, (p, q)) in sbv.iter().zip(&s1v).enumerate() {
            assert!((p - q).abs() < 1e-6, "состояние [{i}]");
        }
    }

    /// Гейты кросс-прохода: hand-вычисление для e=2, rank=1; forget без
    /// отрицания (приёмка 1.2).
    #[test]
    fn control_hand_computed() {
        let bb = b();
        let e = 2usize;
        let t1_ = |d: &[f32], sh: &[usize]| t1(d, sh);
        // cur=[1, -2], msg=[3, 0.5]
        let cur = t1_(&[1.0, -2.0], &[1, e]);
        let msg = t1_(&[3.0, 0.5], &[1, e]);
        let down = t1_(&[1.0, 0.5, -0.25, 2.0], &[1, 2 * e]); // rank=1
        let gain = t1_(&[0.7, -0.1], &[e, 1]);
        let forget = t1_(&[0.3, 0.4], &[e, 1]);
        let down_v = bb.to_cpu_f32(&down).unwrap();
        let gv = bb.to_cpu_f32(&gain).unwrap();
        let fv = bb.to_cpu_f32(&forget).unwrap();
        let y = bb
            .inkling_control(&cur, &msg, &down, &gain, &forget)
            .unwrap();
        let yv = bb.to_cpu_f32(&y).unwrap();
        // z = down·[rms(cur); rms(msg)]; out = cur − tanh(Wf·z)·cur + tanh(Wg·z)·msg
        let inv_c = 1.0f32 / (5.0f32 / 2.0 + 1e-6).sqrt();
        let inv_m = 1.0f32 / (9.25f32 / 2.0 + 1e-6).sqrt();
        let z: f32 = down_v[0] * (1.0 * inv_c)
            + down_v[1] * (-2.0 * inv_c)
            + down_v[2] * (3.0 * inv_m)
            + down_v[3] * (0.5 * inv_m);
        let e0 = 1.0 - (fv[0] * z).tanh() * 1.0 + (gv[0] * z).tanh() * 3.0;
        let e1 = -2.0 - (fv[1] * z).tanh() * (-2.0) + (gv[1] * z).tanh() * 0.5;
        assert!((yv[0] - e0).abs() < 1e-5, "y0={} exp={e0}", yv[0]);
        assert!((yv[1] - e1).abs() < 1e-5, "y1={} exp={e1}", yv[1]);
    }

    /// Depth-mix: нормировка по E на токен, softmax по слотам.
    #[test]
    fn mix_softmax_over_states() {
        let bb = b();
        // e=2, t=1, n_s=2, nq=1; форма [n, T, E]
        let s1 = [3.0, 4.0]; // rms: ss=25 → inv=1/sqrt(12.5+eps) → ~[0.4243, 0.5657]
        let s2 = [-1.0, 0.0]; // ss=1 → inv≈1
        let states = t1(&[s1.as_slice(), s2.as_slice()].concat(), &[2, 1, 2]);
        let q = [1.0, 0.5];
        let query = t1(&q, &[1, 2]);
        let y = bb.inkling_mix(&states, &query, None).unwrap();
        let yv = bb.to_cpu_f32(&y).unwrap();
        let n1 = 1.0f32 / (25.0f32 / 2.0 + 1e-6).sqrt();
        let n2 = 1.0f32 / (1.0f32 / 2.0 + 1e-6).sqrt();
        let dot1 = (3.0 * n1) * 1.0 + (4.0 * n1) * 0.5;
        let dot2 = -n2;
        let sc = 1.0 / (2.0f32).sqrt();
        let (l1, l2) = (dot1 * sc, dot2 * sc);
        let m = l1.max(l2);
        let (p1, p2) = ((l1 - m).exp(), (l2 - m).exp());
        let zinv = 1.0 / (p1 + p2);
        let (w1, w2) = (p1 * zinv, p2 * zinv);
        let e0 = w1 * 3.0 * n1 - w2 * n2;
        let e1 = w1 * 4.0 * n1 + 0.0;
        assert!((yv[0] - e0).abs() < 1e-5, "o0={} exp={e0}", yv[0]);
        assert!((yv[1] - e1).abs() < 1e-5, "o1={} exp={e1}", yv[1]);
    }

    /// Rel-таблица: последний бин — только −sink (зажим), бины ниже —
    /// bias·r − sink.
    #[test]
    fn rel_table_last_bin_is_sink_only() {
        let bb = b();
        let (h, nr, x_ext, t) = (1usize, 2usize, 1usize, 2usize);
        let r = [1.0, 2.0, 3.0, 4.0]; // [t, h*nr]
        let bias = [10.0, 0.0]; // [x_ext, nr]: бин 0, канал 0 активен
        let sink = [1.0, 2.0]; // [t, h]
        let y = bb
            .inkling_rel_table(
                &t1(&r, &[t, h * nr]),
                &t1(&bias, &[x_ext, nr]),
                &t1(&sink, &[t, h]),
                nr,
                x_ext,
            )
            .unwrap();
        let yv = bb.to_cpu_f32(&y).unwrap();
        // бин 0: t0: 10·1 − 1 = 9; t1: 10·3 − 2 = 28 (r[t, 0])
        assert!((yv[0] - 9.0).abs() < 1e-6, "{}", yv[0]);
        assert!((yv[1] - 28.0).abs() < 1e-6, "{}", yv[1]);
        // бин 1 (x_ext): только −sink
        assert!((yv[2] - (-1.0)).abs() < 1e-6, "{}", yv[2]);
        assert!((yv[3] - (-2.0)).abs() < 1e-6, "{}", yv[3]);
    }
}
