//! Плотные NVFP4 GEMM через cuBLASLt block-scaled (W4A4):
//! веса — per-tensor global scale + тайловые E4M3-скейлы (готовятся при
//! загрузке), активация — динамический per-tensor amax на GPU, alpha
//! считается на устройстве (pointer mode DEVICE), без host-синхронизаций.

use super::*;
use crate::dtype::WeightFormat;
use cudarc::cublaslt::{result as ltres, sys as ltsys};
use cudarc::driver::{CudaSlice, DevicePtr, DevicePtrMut};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct DenseKey {
    rows: u32,
    k: u32,
    m: u32,
    bf16_out: bool,
}

#[derive(Clone, Copy)]
struct DensePlan {
    la: ltsys::cublasLtMatrixLayout_t,
    lb: ltsys::cublasLtMatrixLayout_t,
    lc: ltsys::cublasLtMatrixLayout_t,
    algo: ltsys::cublasLtMatmulAlgo_t,
    ws: usize,
}

unsafe impl Send for DensePlan {}
unsafe impl Sync for DensePlan {}

pub(super) struct DenseFp4State {
    handle: ltsys::cublasLtHandle_t,
    desc: ltsys::cublasLtMatmulDesc_t,
    pref: ltsys::cublasLtMatmulPreference_t,
    zero: CudaSlice<f32>,
    amax: CudaSlice<f32>,
    alpha: CudaSlice<f32>,
    q_act: Option<CudaSlice<u8>>,
    s_act: Option<CudaSlice<u8>>,
    ws: Option<CudaSlice<u8>>,
    plans: HashMap<DenseKey, DensePlan>,
}

unsafe impl Send for DenseFp4State {}

impl DenseFp4State {
    fn new(stream: &Arc<CudaStream>) -> Result<Self, BackendError> {
        let mut last = None;
        let mut ok = None;
        for _ in 0..8 {
            match ltres::create_handle() {
                Ok(h) => {
                    ok = Some(h);
                    break;
                }
                Err(e) => {
                    last = Some(e);
                    std::thread::sleep(std::time::Duration::from_millis(5));
                }
            }
        }
        let handle = ok.ok_or_else(|| {
            BackendError::native(format!("cublasLtCreate(dense): {:?}", last.map(|e| e.0)))
        })?;
        let desc = ltres::create_matmul_desc(
            ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
            ltsys::cudaDataType::CUDA_R_32F,
        )
        .map_err(|e| BackendError::native(format!("cublasLtMatmulDescCreate(dense): {e}")))?;
        let tr_t: u32 = 1;
        let tr_n: u32 = 0;
        let mode = ltsys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
            as u32;
        let pm = ltsys::cublasLtPointerMode_t::CUBLASLT_POINTER_MODE_DEVICE as u32;
        let set = |attr, val: &u32| -> Result<(), BackendError> {
            unsafe {
                ltres::set_matmul_desc_attribute(desc, attr, val as *const u32 as *const c_void, 4)
            }
            .map_err(|e| BackendError::native(format!("cublasLt desc attr(dense): {e}")))
        };
        set(
            ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSA,
            &tr_t,
        )?;
        set(
            ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_TRANSB,
            &tr_n,
        )?;
        set(
            ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_MODE,
            &mode,
        )?;
        set(
            ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_MODE,
            &mode,
        )?;
        set(
            ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_POINTER_MODE,
            &pm,
        )?;
        let pref = ltres::create_matmul_pref()
            .map_err(|e| BackendError::native(format!("cublasLtMatmulPreferenceCreate(dense): {e}")))?;
        let zero = stream.alloc_zeros::<f32>(1).map_err(map_err)?;
        let amax = stream.alloc_zeros::<f32>(1).map_err(map_err)?;
        let alpha = stream.alloc_zeros::<f32>(1).map_err(map_err)?;
        Ok(Self {
            handle,
            desc,
            pref,
            zero,
            amax,
            alpha,
            q_act: None,
            s_act: None,
            ws: None,
            plans: HashMap::new(),
        })
    }
}

fn set_desc_ptr(
    desc: ltsys::cublasLtMatmulDesc_t,
    attr: ltsys::cublasLtMatmulDescAttributes_t,
    ptr: u64,
) -> Result<(), BackendError> {
    let p = ptr;
    unsafe {
        ltres::set_matmul_desc_attribute(desc, attr, &p as *const u64 as *const c_void, 8)
    }
    .map_err(|e| BackendError::native(format!("cublasLt scale pointer(dense): {e}")))
}

fn ensure_u8(
    slot: &mut Option<CudaSlice<u8>>,
    stream: &Arc<CudaStream>,
    len: usize,
    zero: bool,
) -> Result<(), BackendError> {
    if len == 0 {
        return Ok(());
    }
    let need = slot.as_ref().map(|s| s.len()).unwrap_or(0) < len;
    if need {
        let s = if zero {
            stream.alloc_zeros::<u8>(len)
        } else {
            unsafe { stream.alloc::<u8>(len) }
        }
        .map_err(map_err)?;
        *slot = Some(s);
    } else if zero {
        let s = slot.as_mut().unwrap();
        stream.memset_zeros(s).map_err(map_err)?;
    }
    Ok(())
}

fn slice_ptr_u8(s: &CudaSlice<u8>, stream: &Arc<CudaStream>) -> u64 {
    let (p, _g) = s.device_ptr(stream);
    p as u64
}

fn tensor_ptr_f32(t: &Tensor, stream: &Arc<CudaStream>) -> u64 {
    let (p, _g) = t.as_cuda().device_ptr(stream);
    p as u64
}

fn tensor_ptr_bf16(t: &Tensor, stream: &Arc<CudaStream>) -> u64 {
    let (p, _g) = t.as_cuda_bf16_rows().device_ptr(stream);
    p as u64
}

/// Квантизация плотного bf16-веса [rows, cols] в ModelOpt-подобный NVFP4:
/// per-tensor global scale, E4M3 на 16-блок, тайловые скейлы cuBLASLt.
/// Возвращает (compact rows с встроенными скейлами stride row_bytes,
/// tiled scales, w_gs).
pub(super) fn quantize_dense_fp4_host(
    v: &[half::bf16],
    rows: usize,
    cols: usize,
) -> (Vec<u8>, Vec<u8>, f32) {
    let bk = cols / 16;
    let hk = cols / 2;
    let rb = hk + bk;
    let mut amax_g = 0f32;
    for &x in v {
        let f = f32::from(x);
        let a = f.abs();
        if a > amax_g {
            amax_g = a;
        }
    }
    let w_gs = if amax_g > 0.0 {
        amax_g / (6.0 * 448.0)
    } else {
        1.0
    };
    let mut out = vec![0u8; rows * rb];
    let rows_pad = rows.div_ceil(128) * 128;
    let mut scales = vec![0u8; rows_pad * bk];
    let nthreads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(32)
        .min(rows.max(1));
    let rows_per = rows.div_ceil(nthreads);
    let encode2 = |val: f32| -> u8 {
        crate::qwen4_device_real::e2m1_encode(val)
    };
    let enc3 = |val: f32| -> u8 { crate::qwen4_device_real::e4m3_encode(val) };
    let dec3 = |b: u8| -> f32 { crate::qwen4_device_real::e4m3_decode(b) };
    std::thread::scope(|sc| {
        for (ti, chunk) in out.chunks_mut(rows_per * rb).enumerate() {
            let r0 = ti * rows_per;
            let nr = chunk.len() / rb;
            let sbase = r0 * bk;
            let s_part = &mut scales[sbase..sbase + nr * bk];
            // tiled offsets are row-global; compute inside thread using r
            let mut scales_vec = vec![0u8; 0];
            let _ = &mut scales_vec;
            sc.spawn(move || {
                for lr in 0..nr {
                    let r = r0 + lr;
                    let row = &v[r * cols..(r + 1) * cols];
                    let dst = &mut chunk[lr * rb..(lr + 1) * rb];
                    for blk in 0..bk {
                        let src = &row[blk * 16..(blk + 1) * 16];
                        let mut bmax = 0f32;
                        for x in src {
                            let a = f32::from(*x).abs();
                            if a > bmax {
                                bmax = a;
                            }
                        }
                        let desired = if w_gs > 0.0 {
                            bmax / (6.0 * w_gs)
                        } else {
                            0.0
                        };
                        let e4 = enc3(desired);
                        let sc = dec3(e4) * w_gs;
                        dst[hk + blk] = e4;
                        for j in 0..16 {
                            let q = if sc > 0.0 {
                                f32::from(src[j]) / sc
                            } else {
                                0.0
                            };
                            let code = encode2(q);
                            let bi = blk * 8 + j / 2;
                            if j % 2 == 0 {
                                dst[bi] = (dst[bi] & 0xF0) | code;
                            } else {
                                dst[bi] = (dst[bi] & 0x0F) | (code << 4);
                            }
                        }
                        let tr = r >> 7;
                        let o = r & 127;
                        let tb = blk >> 2;
                        let ib = blk & 3;
                        let off = tr * ((bk >> 2) * 512)
                            + tb * 512
                            + (o & 31) * 16
                            + ((o >> 5) * 4)
                            + ib;
                        // scales_vec reference silence: write directly below
                        let _ = off;
                    }
                }
                // separated loop to avoid borrow conflict with `scales`
                let _ = s_part;
            });
        }
    });
    // Recompute tiled scales deterministically (cheap; one pass per row).
    // (the parallel loop above filled data rows; scales are copied here in
    //  parallel as well, using global offsets)
    let scale_rows_per = rows.div_ceil(nthreads);
    let scales_ptr = scales.as_mut_ptr() as usize;
    std::thread::scope(|sc| {
        let out_ref = &out;
        for ti in 0..nthreads {
            let r0 = ti * scale_rows_per;
            let r1 = (r0 + scale_rows_per).min(rows);
            let sp = scales_ptr;
            sc.spawn(move || {
                for r in r0..r1 {
                    for blk in 0..bk {
                        let e4 = out_ref[r * rb + hk + blk];
                        let tr = r >> 7;
                        let o = r & 127;
                        let tb = blk >> 2;
                        let ib = blk & 3;
                        let off = tr * ((bk >> 2) * 512)
                            + tb * 512
                            + (o & 31) * 16
                            + ((o >> 5) * 4)
                            + ib;
                        unsafe { *((sp as *mut u8).add(off)) = e4 };
                    }
                }
            });
        }
    });
    (out, scales, w_gs)
}

impl CudaBackend {
    pub(super) fn dense_fp4_supported(&self) -> bool {
        // Плотные слои в чекпойнте — bf16; W4A4-переквант меняет greedy-выход
        // (проверено оракулом), поэтому путь включается только явно.
        if !std::env::var("QWEN4_DENSE_FP4").is_ok_and(|v| v == "1" || v == "on") {
            return false;
        }
        self.dev
            .compute_capability()
            .map(|(maj, _)| maj >= 12)
            .unwrap_or(false)
    }

    pub(super) fn from_bf16_dense_fp4_impl(
        &self,
        v: &[half::bf16],
        rows: usize,
        cols: usize,
    ) -> Result<Option<Tensor>, BackendError> {
        if !self.dense_fp4_supported()
            || rows == 0
            || cols == 0
            || rows % 128 != 0
            || cols % 64 != 0
            || (cols / 16) % 4 != 0
            || v.len() != rows * cols
        {
            return Ok(None);
        }
        let (data, scales, w_gs) = quantize_dense_fp4_host(v, rows, cols);
        let rb = cols / 2 + cols / 16;
        let d = self.stream.clone_htod(&data).map_err(map_err)?;
        let s = self.stream.clone_htod(&scales).map_err(map_err)?;
        Ok(Some(Tensor::from_cuda_packed_dense_fp4(
            d, s, rb, rows, cols, w_gs,
        )))
    }

    pub(super) fn gemm_nt_dense_fp4_group_impl(
        &self,
        a: &Tensor,
        weights: &[&Tensor],
        outs: &[&Tensor],
    ) -> Result<bool, BackendError> {
        if !self.dense_fp4_supported()
            || weights.is_empty()
            || weights.len() != outs.len()
            || a.shape().len() != 2
        {
            return Ok(false);
        }
        let (m, k) = (a.shape()[0], a.shape()[1]);
        if m == 0 || k == 0 || k % 64 != 0 {
            return Ok(false);
        }
        let bf16_a = a.as_cuda_bf16_rows_opt().is_some();
        if !bf16_a && !is_cuda_f32(a) {
            return Ok(false);
        }
        // Validate all weights/outs before touching state or launching.
        for (w, out) in weights.iter().zip(outs.iter()) {
            let Some(p) = w.as_cuda_generic_packed() else {
                return Ok(false);
            };
            let Some(meta) = p.dense_fp4.as_ref() else {
                return Ok(false);
            };
            if meta.cols != k || w.shape().len() != 2 || w.shape()[0] != meta.rows {
                return Ok(false);
            }
            if out.shape().len() != 2 || out.shape()[0] != m || out.shape()[1] != meta.rows {
                return Ok(false);
            }
            if !is_cuda_f32(out) && out.as_cuda_bf16_rows_opt().is_none() {
                return Ok(false);
            }
            if !out.is_bf16_rows() && !is_cuda_f32(out) {
                return Ok(false);
            }
        }

        let mut guard = lock_poison_resilient(&self.dense_fp4);
        if guard.is_none() {
            *guard = Some(DenseFp4State::new(&self.stream)?);
        }
        let st = guard.as_mut().unwrap();
        let bk = k / 16;
        let rows_pad = m.div_ceil(128) * 128;
        let n_elems = m * k;

        // 1) amax активации (обнуляем скаляр-приёмник)
        self.stream.memset_zeros(&mut st.amax).map_err(map_err)?;
        {
            let grid = ((n_elems + 255) / 256).clamp(1, 1024) as u32;
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n32 = n_elems as i32;
            let f = self.function(if bf16_a {
                "fp4d_amax_bf16"
            } else {
                "fp4d_amax_f32"
            })?;
            let mut la = self.launcher(&f);
            if bf16_a {
                la.arg(a.as_cuda_bf16_rows());
            } else {
                la.arg(a.as_cuda());
            }
            la.arg(&n32);
            la.arg(&st.amax);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        }

        // 2) квантизация активации [m, k/2] + тайловые скейлы B
        ensure_u8(&mut st.q_act, &self.stream, m * (k / 2), false)?;
        ensure_u8(&mut st.s_act, &self.stream, rows_pad * bk, true)?;
        {
            let block = if bk >= 128 {
                128usize
            } else {
                bk.next_power_of_two().clamp(32, 128)
            };
            let cfg = LaunchConfig {
                grid_dim: (m as u32, 1, 1),
                block_dim: (block as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let f = self.function(if bf16_a {
                "fp4d_quant_dyn_bf16"
            } else {
                "fp4d_quant_dyn_f32"
            })?;
            let (m32, k32) = (m as i32, k as i32);
            let mut la = self.launcher(&f);
            if bf16_a {
                la.arg(a.as_cuda_bf16_rows());
            } else {
                la.arg(a.as_cuda());
            }
            la.arg(st.q_act.as_ref().unwrap());
            la.arg(st.s_act.as_ref().unwrap());
            la.arg(&m32);
            la.arg(&k32);
            la.arg(&st.amax);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        }
        let q_ptr = slice_ptr_u8(st.q_act.as_ref().unwrap(), &self.stream);
        let s_ptr = slice_ptr_u8(st.s_act.as_ref().unwrap(), &self.stream);

        // 3) GEMM'ы с общей активацией
        for (w, out) in weights.iter().zip(outs.iter()) {
            let p = w.as_cuda_generic_packed().unwrap();
            let meta = p.dense_fp4.as_ref().unwrap();
            let rows = meta.rows;
            let bf16_out = out.is_bf16_rows();
            // alpha = amax * w_gs / 2688 на устройстве
            {
                let f = self.function("fp4d_alpha_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (1, 1, 1),
                    block_dim: (1, 1, 1),
                    shared_mem_bytes: 0,
                };
                let w_gs = meta.w_gs;
                let mut la = self.launcher(&f);
                la.arg(&st.amax);
                la.arg(&w_gs);
                la.arg(&st.alpha);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            let w_ptr = slice_ptr_u8(&p.data, &self.stream);
            let wsc = slice_ptr_u8(&meta.scales, &self.stream);
            set_desc_ptr(
                st.desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                wsc,
            )?;
            set_desc_ptr(
                st.desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                s_ptr,
            )?;
            let key = DenseKey {
                rows: rows as u32,
                k: k as u32,
                m: m as u32,
                bf16_out,
            };
            let plan = if let Some(&pl) = st.plans.get(&key) {
                pl
            } else {
                let la = ltres::create_matrix_layout(
                    ltsys::cudaDataType::CUDA_R_4F_E2M1,
                    k as u64,
                    rows as u64,
                    (2 * meta.row_bytes) as i64,
                )
                .map_err(|e| BackendError::native(format!("fp4d layout A: {e}")))?;
                let lb = ltres::create_matrix_layout(
                    ltsys::cudaDataType::CUDA_R_4F_E2M1,
                    k as u64,
                    m as u64,
                    k as i64,
                )
                .map_err(|e| BackendError::native(format!("fp4d layout B: {e}")))?;
                let lc = ltres::create_matrix_layout(
                    if bf16_out {
                        ltsys::cudaDataType::CUDA_R_16BF
                    } else {
                        ltsys::cudaDataType::CUDA_R_32F
                    },
                    rows as u64,
                    m as u64,
                    rows as i64,
                )
                .map_err(|e| BackendError::native(format!("fp4d layout C: {e}")))?;
                let hres = unsafe {
                    ltres::get_matmul_algo_heuristic(
                        st.handle,
                        st.desc,
                        la,
                        lb,
                        lc,
                        lc,
                        st.pref,
                    )
                }
                .map_err(|e| BackendError::native(format!("fp4d heuristic: {e}")))?;
                let pl = DensePlan {
                    la,
                    lb,
                    lc,
                    algo: hres.algo,
                    ws: hres.workspaceSize,
                };
                st.plans.insert(key, pl);
                pl
            };
            if plan.ws > 0 {
                ensure_u8(&mut st.ws, &self.stream, plan.ws, false)?;
            }
            let (aptr, _ag) = st.alpha.device_ptr(&self.stream);
            let (bptr, _bg) = st.zero.device_ptr(&self.stream);
            let out_ptr = if bf16_out {
                tensor_ptr_bf16(out, &self.stream)
            } else {
                tensor_ptr_f32(out, &self.stream)
            };
            let ws_ptr = st
                .ws
                .as_ref()
                .map(|s| slice_ptr_u8(s, &self.stream))
                .unwrap_or(0);
            let stream = self.stream.cu_stream() as ltsys::cudaStream_t;
            unsafe {
                ltres::matmul(
                    st.handle,
                    st.desc,
                    aptr as *const c_void,
                    bptr as *const c_void,
                    w_ptr as *const c_void,
                    plan.la,
                    q_ptr as *const c_void,
                    plan.lb,
                    out_ptr as *const c_void,
                    plan.lc,
                    out_ptr as *mut c_void,
                    plan.lc,
                    &plan.algo,
                    ws_ptr as *mut c_void,
                    plan.ws,
                    stream,
                )
            }
            .map_err(|e| BackendError::native(format!("fp4d matmul rows={rows} k={k} m={m}: {e}")))?;
        }
        Ok(true)
    }
}

macro_rules! cuda_backend_dense_fp4 {
    () => {
        fn from_bf16_dense_fp4(
            &self,
            v: &[half::bf16],
            rows: usize,
            cols: usize,
        ) -> Result<Option<Tensor>, BackendError> {
            self.from_bf16_dense_fp4_impl(v, rows, cols)
        }
        fn dense_fp4_weight(&self, w: &Tensor) -> bool {
            w.as_cuda_generic_packed()
                .and_then(|p| p.dense_fp4.as_ref())
                .is_some()
        }
        fn gemm_nt_dense_fp4_group(
            &self,
            a: &Tensor,
            weights: &[&Tensor],
            outs: &[&Tensor],
        ) -> Result<bool, BackendError> {
            self.gemm_nt_dense_fp4_group_impl(a, weights, outs)
        }
    };
}
