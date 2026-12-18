//! Быстрый prefill-MoE Qwen4-35B-A3B на cuBLASLt FP4 block-scaled
//! (ModelOpt NVFP4 W4A4: E2M1 веса/активации + E4M3 скейлы на 16-блок).
//!
//! Схема: активации квантизуются статическим `input_scale` из чекпойнта
//! (как vLLM), строки собираются в групповом порядке экспертов, веса и
//! скейлы банка подаются «как есть» (веса — row-major строки с lda=2·rb,
//! скейлы — тайловая раскладка VEC16_UE4M3, подготовленная при загрузке).
//! Матричное умножение каждого эксперта идёт на cutlass3x block-scaled
//! тензорных ядрах через `cublasLtMatmul`; эксперты распределяются по
//! нескольким non-blocking стримам (каждый вызов использует мало SM),
//! синхронизация с основным стримом — событиями. `alpha` каждого эксперта =
//! input_scale·weight_scale_2 (host-скаляр).
//!
//! Если форма/режим не подходят или `QWEN4_MOE_LT=0` — возвращаем false,
//! вызывающий идёт прежним путём.

use super::*;
use crate::dtype::WeightFormat;
use cudarc::cublaslt::{result as ltres, sys as ltsys};
use cudarc::driver::{CudaEvent, CudaSlice, DevicePtr};
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct PlanKey {
    rows: u32,
    k: u32,
    m: u32,
    bf16_out: bool,
}

#[derive(Clone, Copy)]
struct LtPlan {
    la: ltsys::cublasLtMatrixLayout_t,
    lb: ltsys::cublasLtMatrixLayout_t,
    lc: ltsys::cublasLtMatrixLayout_t,
    algo: ltsys::cublasLtMatmulAlgo_t,
    ws: usize,
}

unsafe impl Send for LtPlan {}
unsafe impl Sync for LtPlan {}

/// Один вызов cublasLtMatmul для параллельной постановки в очередь.
#[derive(Clone, Copy)]
struct LtCall {
    stream: usize,
    plan: LtPlan,
    a: u64,
    b: u64,
    c: u64,
    wscale: u64,
    ascale: u64,
    alpha: f32,
}

enum LtWorkerMsg {
    Job {
        calls: Arc<Vec<LtCall>>,
        done: std::sync::mpsc::Sender<Result<(), String>>,
    },
    Stop,
}

struct LtPool {
    senders: Vec<std::sync::mpsc::Sender<LtWorkerMsg>>,
    joins: Vec<std::thread::JoinHandle<()>>,
    workers: usize,
}

impl LtPool {
    fn new(
        ctx: &Arc<CudaContext>,
        handles: &[usize],
        descs: &[usize],
        streams: &[usize],
        workers: usize,
    ) -> Self {
        let workers = workers.max(1).min(streams.len().max(1));
        let mut senders = Vec::with_capacity(workers);
        let mut joins = Vec::with_capacity(workers);
        let handles_a = Arc::new(handles.to_vec());
        let descs_a = Arc::new(descs.to_vec());
        let streams_a = Arc::new(streams.to_vec());
        for tid in 0..workers {
            let (tx, rx) = std::sync::mpsc::channel::<LtWorkerMsg>();
            let ctx_w = ctx.clone();
            let handles_w = handles_a.clone();
            let descs_w = descs_a.clone();
            let streams_w = streams_a.clone();
            let dirty = workers;
            let join = std::thread::spawn(move || {
                let bound = ctx_w.bind_to_thread().is_ok();
                while let Ok(msg) = rx.recv() {
                    match msg {
                        LtWorkerMsg::Stop => break,
                        LtWorkerMsg::Job { calls, done } => {
                            if !bound {
                                let _ = done.send(Err("lt worker: bind_to_thread failed".into()));
                                continue;
                            }
                            let mut first_err: Option<String> = None;
                            for c in calls.iter() {
                                let si = c.stream;
                                if si % dirty != tid {
                                    continue;
                                }
                                let desc = descs_w[si] as ltsys::cublasLtMatmulDesc_t;
                                if let Err(e) = (|| -> Result<(), BackendError> {
                                    set_desc_ptr(
                                        desc,
                                        ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                        c.wscale,
                                    )?;
                                    set_desc_ptr(
                                        desc,
                                        ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                        c.ascale,
                                    )?;
                                    let mut alpha = c.alpha;
                                    let beta: f32 = 0.0;
                                    let stream = streams_w[si] as ltsys::cudaStream_t;
                                    let h = handles_w[si] as ltsys::cublasLtHandle_t;
                                    unsafe {
                                        ltres::matmul(
                                            h,
                                            desc,
                                            &mut alpha as *mut f32 as *const c_void,
                                            &beta as *const f32 as *const c_void,
                                            c.a as *const c_void,
                                            c.plan.la,
                                            c.b as *const c_void,
                                            c.plan.lb,
                                            c.c as *const c_void,
                                            c.plan.lc,
                                            c.c as *mut c_void,
                                            c.plan.lc,
                                            &c.plan.algo as *const ltsys::cublasLtMatmulAlgo_t,
                                            std::ptr::null_mut(),
                                            0,
                                            stream,
                                        )
                                    }
                                    .map_err(|e| {
                                        BackendError::native(format!("cublasLtMatmul: {e}"))
                                    })?;
                                    Ok(())
                                })() {
                                    if first_err.is_none() {
                                        first_err = Some(e.to_string());
                                    }
                                }
                            }
                            let res = match first_err {
                                Some(e) => Err(e),
                                None => Ok(()),
                            };
                            let _ = done.send(res);
                        }
                    }
                }
            });
            senders.push(tx);
            joins.push(join);
        }
        Self { senders, joins, workers }
    }

    fn run(&self, calls: &[LtCall]) -> Result<(), BackendError> {
        if calls.is_empty() {
            return Ok(());
        }
        let shared = Arc::new(calls.to_vec());
        let (tx_done, rx_done) =
            std::sync::mpsc::channel::<Result<(), String>>();
        for tx in &self.senders {
            tx.send(LtWorkerMsg::Job {
                calls: shared.clone(),
                done: tx_done.clone(),
            })
            .map_err(|_| BackendError::native("lt pool: worker channel closed"))?;
        }
        drop(tx_done);
        let mut first_err: Option<String> = None;
        for _ in 0..self.senders.len() {
            match rx_done.recv() {
                Ok(Ok(())) => {}
                Ok(Err(e)) => {
                    if first_err.is_none() {
                        first_err = Some(e);
                    }
                }
                Err(_) => {
                    return Err(BackendError::native(
                        "lt pool: worker dropped without reply",
                    ));
                }
            }
        }
        if let Some(e) = first_err {
            return Err(BackendError::native(e));
        }
        Ok(())
    }
}

impl Drop for LtPool {
    fn drop(&mut self) {
        for tx in &self.senders {
            let _ = tx.send(LtWorkerMsg::Stop);
        }
        for h in self.joins.drain(..) {
            let _ = h.join();
        }
    }
}

/// Разложить вызовы по потокам-воркерам (stream % workers): каждый воркер
/// владеет своими cublasLt-хэндлами/дескрипторами/стримами (CUDA API не
/// потокобезопасен на общий handle). CPU-стоимость cublasLtMatmul ~4.5 мкс
/// на вызов: один хост-поток не успевал кормить GPU на 768 вызовах слоя.
fn run_lt_calls(
    ctx: &CudaContext,
    handles: &[usize],
    descs: &[usize],
    streams: &[usize],
    calls: &[LtCall],
    workers: usize,
) -> Result<(), BackendError> {
    if calls.is_empty() {
        return Ok(());
    }
    let workers = workers.max(1).min(calls.len());
    let run_range = |tid: usize, slice: &[LtCall]| -> Result<(), BackendError> {
        // CUDA-контекст привязан к создавшему потоку; воркерам нужен свой bind.
        ctx.bind_to_thread().map_err(map_err)?;
        let beta: f32 = 0.0;
        for c in slice {
            let si = c.stream;
            if si % workers != tid {
                continue;
            }
            let desc = descs[si] as ltsys::cublasLtMatmulDesc_t;
            set_desc_ptr(
                desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                c.wscale,
            )?;
            set_desc_ptr(
                desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                c.ascale,
            )?;
            let mut alpha = c.alpha;
            let stream = streams[si] as ltsys::cudaStream_t;
            unsafe {
                ltres::matmul(
                    handles[si] as ltsys::cublasLtHandle_t,
                    desc,
                    &mut alpha as *mut f32 as *const c_void,
                    &beta as *const f32 as *const c_void,
                    c.a as *const c_void,
                    c.plan.la,
                    c.b as *const c_void,
                    c.plan.lb,
                    c.c as *const c_void,
                    c.plan.lc,
                    c.c as *mut c_void,
                    c.plan.lc,
                    &c.plan.algo as *const ltsys::cublasLtMatmulAlgo_t,
                    std::ptr::null_mut(),
                    0,
                    stream,
                )
            }
            .map_err(|e| BackendError::native(format!("cublasLtMatmul: {e}")))?;
        }
        Ok(())
    };
    if workers == 1 {
        return run_range(0, calls);
    }
    let mut errs: Vec<Result<(), BackendError>> = Vec::new();
    std::thread::scope(|sc| {
        let mut hs = Vec::new();
        for tid in 1..workers {
            hs.push(sc.spawn(move || run_range(tid, calls)));
        }
        errs.push(run_range(0, calls));
        for h in hs {
            errs.push(h.join().expect("lt worker panic"));
        }
    });
    for e in errs {
        e?;
    }
    Ok(())
}

pub(super) struct LtScratch {
    pub(super) q_tokens: Option<CudaSlice<u8>>,
    pub(super) s_tokens: Option<CudaSlice<u8>>,
    pub(super) q_group_g: Option<CudaSlice<u8>>,
    pub(super) s_group_g: Option<CudaSlice<u8>>,
    pub(super) q_group_u: Option<CudaSlice<u8>>,
    pub(super) s_group_u: Option<CudaSlice<u8>>,
    pub(super) q_down: Option<CudaSlice<u8>>,
    pub(super) s_down: Option<CudaSlice<u8>>,
    pub(super) pad: Option<CudaSlice<f32>>,
    pub(super) tiles: Option<CudaSlice<f32>>,
    workspaces: Vec<Option<CudaSlice<u8>>>,
}

impl LtScratch {
    fn new(streams: usize) -> Self {
        Self {
            q_tokens: None,
            s_tokens: None,
            q_group_g: None,
            s_group_g: None,
            q_group_u: None,
            s_group_u: None,
            q_down: None,
            s_down: None,
            pad: None,
            tiles: None,
            workspaces: (0..streams).map(|_| None).collect(),
        }
    }
}

pub(super) struct LtState {
    pool: Option<LtPool>,
    streams: Vec<Arc<CudaStream>>,
    handles: Vec<ltsys::cublasLtHandle_t>,
    descs: Vec<ltsys::cublasLtMatmulDesc_t>,
    pref: ltsys::cublasLtMatmulPreference_t,
    ready_ev: CudaEvent,
    done_ev: Vec<CudaEvent>,
    plans: HashMap<PlanKey, LtPlan>,
    shape_algos: HashMap<(u32, u32, bool), (ltsys::cublasLtMatmulAlgo_t, usize)>,
    pub(super) scratch: LtScratch,
}

unsafe impl Send for LtState {}

impl Drop for LtState {
    fn drop(&mut self) {
        // Сначала останавливаем воркеров пула, пока дескрипторы/стримы живы.
        let _ = self.pool.take();
    }
}

impl LtState {
    fn run_calls(&self, calls: &[LtCall]) -> Result<(), BackendError> {
        if let Some(p) = self.pool.as_ref() {
            if p.workers <= 1 {
                // single worker: всё равно через пул (без thread spawn на вызов)
                return p.run(calls);
            }
            return p.run(calls);
        }
        Err(BackendError::native("lt pool не создан"))
    }

    fn new(dev: &Arc<CudaContext>, nstreams: usize) -> Result<Self, BackendError> {
        let mut streams = Vec::with_capacity(nstreams);
        for _ in 0..nstreams {
            streams.push(dev.new_stream().map_err(map_err)?);
        }
        let mut handles = Vec::with_capacity(nstreams);
        for _ in 0..nstreams {
            let mut last = None;
            let mut ok = None;
            for _try in 0..8 {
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
            let h = ok.ok_or_else(|| {
                BackendError::native(format!(
                    "cublasLtCreate: {:?}",
                    last.map(|e| e.0)
                ))
            })?;
            handles.push(h);
        }
        let mut descs = Vec::with_capacity(nstreams);
        for &h in &handles {
            let d = ltres::create_matmul_desc(
                ltsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                ltsys::cudaDataType::CUDA_R_32F,
            )
            .map_err(|e| BackendError::native(format!("cublasLtMatmulDescCreate: {e}")))?;
            // transa = T (вес [n,k] row-major = col-major k×n), transb = N (акт)
            let tr_t: u32 = 1;
            let tr_n: u32 = 0;
            let mode = ltsys::cublasLtMatmulMatrixScale_t::CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
                as u32;
            let set = |attr, val: &u32| -> Result<(), BackendError> {
                unsafe {
                    ltres::set_matmul_desc_attribute(
                        d,
                        attr,
                        val as *const u32 as *const c_void,
                        4,
                    )
                }
                .map_err(|e| BackendError::native(format!("cublasLt desc attr: {e}")))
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
            let _ = h;
            descs.push(d);
        }
        let pref = ltres::create_matmul_pref()
            .map_err(|e| BackendError::native(format!("cublasLtMatmulPreferenceCreate: {e}")))?;
        let ready_ev = dev.new_event(None).map_err(map_err)?;
        let mut done_ev = Vec::with_capacity(nstreams);
        for _ in 0..nstreams {
            done_ev.push(dev.new_event(None).map_err(map_err)?);
        }
        let nworkers = std::env::var("QWEN4_MOE_LT_WORKERS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(4)
            .clamp(1, nstreams.max(1));
        let hraw: Vec<usize> = handles.iter().map(|&h| h as usize).collect();
        let draw: Vec<usize> = descs.iter().map(|&d| d as usize).collect();
        let sraw: Vec<usize> = streams.iter().map(|st| st.cu_stream() as usize).collect();
        let pool = Some(LtPool::new(dev, &hraw, &draw, &sraw, nworkers));
        Ok(Self {
            pool,
            streams,
            handles,
            descs,
            pref,
            ready_ev,
            done_ev,
            plans: HashMap::new(),
            shape_algos: HashMap::new(),
            scratch: LtScratch::new(nstreams),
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
    .map_err(|e| BackendError::native(format!("cublasLt scale pointer: {e}")))
}

pub(super) fn ensure_u8(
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

impl CudaBackend {
    pub(super) fn lt_supported(&self) -> bool {
        if std::env::var("QWEN4_MOE_LT").is_ok_and(|v| v == "0" || v == "off") {
            return false;
        }
        self.dev
            .compute_capability()
            .map(|(maj, _)| maj >= 12)
            .unwrap_or(false)
    }

    pub(super) fn lt_quant_rows(
        &self,
        x: &Tensor,
        q: &CudaSlice<u8>,
        s: &CudaSlice<u8>,
        nrows: usize,
        k: usize,
        input_scale: f32,
    ) -> Result<(), BackendError> {
        let bk = k / 16;
        let block = if bk >= 128 {
            128usize
        } else {
            bk.next_power_of_two().clamp(32, 128)
        };
        let x_bf = x.as_cuda_bf16_rows_opt().is_some();
        let f = self.function(if x_bf {
            "nvfp4_quant_rows_bf16_f32"
        } else {
            "nvfp4_quant_rows_f32"
        })?;
        let cfg = LaunchConfig {
            grid_dim: (nrows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32) = (nrows as i32, k as i32);
        let mut la = self.launcher(&f);
        if x_bf {
            la.arg(x.as_cuda_bf16_rows());
        } else {
            la.arg(x.as_cuda());
        }
        la.arg(q);
        la.arg(s);
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&input_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lt_gather_quant(
        &self,
        qsrc: &CudaSlice<u8>,
        ssrc: &CudaSlice<u8>,
        slots: &Tensor,
        offs: &Tensor,
        pad: &CudaSlice<f32>,
        qout: &CudaSlice<u8>,
        sout: &CudaSlice<u8>,
        total: usize,
        k: usize,
        div: usize,
        e_count: usize,
    ) -> Result<(), BackendError> {
        let f = self.function("nvfp4_gather_quant")?;
        let cfg = LaunchConfig {
            grid_dim: (total as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t32, k32, d32, e32) = (total as i32, k as i32, div as i32, e_count as i32);
        let mut la = self.launcher(&f);
        la.arg(qsrc);
        la.arg(ssrc);
        la.arg(slots.as_cuda());
        la.arg(offs.as_cuda());
        la.arg(pad);
        la.arg(qout);
        la.arg(sout);
        la.arg(&t32);
        la.arg(&k32);
        la.arg(&d32);
        la.arg(&e32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lt_quant_rows_tiled(
        &self,
        x: &Tensor,
        qout: &CudaSlice<u8>,
        sout: &CudaSlice<u8>,
        offs: &Tensor,
        pad: &CudaSlice<f32>,
        nrows: usize,
        k: usize,
        e_count: usize,
        input_scale: f32,
    ) -> Result<(), BackendError> {
        let bk = k / 16;
        let block = if bk >= 128 {
            128usize
        } else {
            bk.next_power_of_two().clamp(32, 128)
        };
        let f = self.function("nvfp4_quant_rows_tiled_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (nrows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32, e32) = (nrows as i32, k as i32, e_count as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(qout);
        la.arg(sout);
        la.arg(offs.as_cuda());
        la.arg(pad);
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&e32);
        la.arg(&input_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    fn lt_silu_mul_bf16(
        &self,
        gate: &Tensor,
        up: &Tensor,
        out: &Tensor,
        n: usize,
    ) -> Result<(), BackendError> {
        let f = self.function("lt_silu_mul2_bf16_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let n32 = n as i32;
        let mut la = self.launcher(&f);
        la.arg(gate.as_cuda_bf16_rows());
        la.arg(up.as_cuda_bf16_rows());
        la.arg(out.as_cuda_mut());
        la.arg(&n32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    fn lt_silu_mul_bf16_bf16out(
        &self,
        gate: &Tensor,
        up: &Tensor,
        out: &Tensor,
        n: usize,
    ) -> Result<(), BackendError> {
        let f = self.function("lt_silu_mul2_bf16_bf16out")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let n32 = n as i32;
        let mut la = self.launcher(&f);
        la.arg(gate.as_cuda_bf16_rows());
        la.arg(up.as_cuda_bf16_rows());
        la.arg(out.as_cuda_bf16_rows());
        la.arg(&n32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lt_quant_rows_tiled_bf16(
        &self,
        x: &Tensor,
        qout: &CudaSlice<u8>,
        sout: &CudaSlice<u8>,
        offs: &Tensor,
        pad: &CudaSlice<f32>,
        nrows: usize,
        k: usize,
        e_count: usize,
        input_scale: f32,
    ) -> Result<(), BackendError> {
        let bk = k / 16;
        let block = if bk >= 128 {
            128usize
        } else {
            bk.next_power_of_two().clamp(32, 128)
        };
        let f = self.function("nvfp4_quant_rows_tiled_bf16_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (nrows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32, e32) = (nrows as i32, k as i32, e_count as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda_bf16_rows());
        la.arg(qout);
        la.arg(sout);
        la.arg(offs.as_cuda());
        la.arg(pad);
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&e32);
        la.arg(&input_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lt_silu_quant_rows_tiled_bf16(
        &self,
        gate: &Tensor,
        up: &Tensor,
        qout: &CudaSlice<u8>,
        sout: &CudaSlice<u8>,
        offs: &Tensor,
        pad: &CudaSlice<f32>,
        nrows: usize,
        k: usize,
        e_count: usize,
        input_scale: f32,
    ) -> Result<(), BackendError> {
        let bk = k / 16;
        let block = if bk >= 128 {
            128usize
        } else {
            bk.next_power_of_two().clamp(32, 128)
        };
        let f = self.function("lt_silu_quant_rows_tiled_bf16_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (nrows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32, e32) = (nrows as i32, k as i32, e_count as i32);
        let mut la = self.launcher(&f);
        la.arg(gate.as_cuda_bf16_rows());
        la.arg(up.as_cuda_bf16_rows());
        la.arg(qout);
        la.arg(sout);
        la.arg(offs.as_cuda());
        la.arg(pad);
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&e32);
        la.arg(&input_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    pub(super) fn lt_combine(
        &self,
        down: &Tensor,
        wts: &Tensor,
        inv: &Tensor,
        shared: &Tensor,
        out: &Tensor,
        t: usize,
        top: usize,
        h: usize,
    ) -> Result<(), BackendError> {
        let n = t * h;
        let bf16_down = down.as_cuda_bf16_rows_opt().is_some();
        let f = self.function(if bf16_down {
            "moe_combine_grouped_add_bf16down_f32"
        } else {
            "moe_combine_grouped_add_f32"
        })?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let (t32, top32, h32) = (t as i32, top as i32, h as i32);
        let mut la = self.launcher(&f);
        if bf16_down {
            la.arg(down.as_cuda_bf16_rows());
        } else {
            la.arg(down.as_cuda());
        }
        la.arg(wts.as_cuda());
        la.arg(inv.as_cuda());
        la.arg(shared.as_cuda());
        la.arg(out.as_cuda_mut());
        la.arg(&t32);
        la.arg(&top32);
        la.arg(&h32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    /// Получить/создать план (layout+algo) для (rows,k,m). Устанавливает
    /// scale-указатели дескриптора текущего стрима ПЕРЕД возможным heuristic.
    #[allow(clippy::too_many_arguments)]
    fn lt_get_plan(
        &self,
        lt: &mut LtState,
        s: usize,
        rows: usize,
        k: usize,
        m: usize,
        rb: usize,
        wscale_ptr: u64,
        ascale_ptr: u64,
        bf16_out: bool,
    ) -> Result<LtPlan, BackendError> {
        let desc = lt.descs[s];
        let key = PlanKey {
            rows: rows as u32,
            k: k as u32,
            m: m as u32,
            bf16_out,
        };
        if let Some(p) = lt.plans.get(&key) {
            return Ok(*p);
        }
        let la = ltres::create_matrix_layout(
            ltsys::cudaDataType::CUDA_R_4F_E2M1,
            k as u64,
            rows as u64,
            (2 * rb) as i64,
        )
        .map_err(|e| BackendError::native(format!("cublasLt layout A: {e}")))?;
        let lb = ltres::create_matrix_layout(
            ltsys::cudaDataType::CUDA_R_4F_E2M1,
            k as u64,
            m as u64,
            k as i64,
        )
        .map_err(|e| BackendError::native(format!("cublasLt layout B: {e}")))?;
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
        .map_err(|e| BackendError::native(format!("cublasLt layout C: {e}")))?;
        // Алгоритм ищем ОДИН раз на форму (rows,k) с m=64: для остальных m
        // тот же tile-алгоритм валиден (проверено 16..1024), а сам heuristic
        // на каждый новый m стоил сотни мс холодного префилла.
        let skey = (rows as u32, k as u32, bf16_out);
        let (algo, ws) = if let Some(&v) = lt.shape_algos.get(&skey) {
            v
        } else {
            let cand_m = 64usize.min(m.max(1));
            let probe_lb = if cand_m == m {
                lb
            } else {
                ltres::create_matrix_layout(
                    ltsys::cudaDataType::CUDA_R_4F_E2M1,
                    k as u64,
                    cand_m as u64,
                    k as i64,
                )
                .map_err(|e| BackendError::native(format!("cublasLt probe layout: {e}")))?
            };
            let probe_lc = if cand_m == m {
                lc
            } else {
                ltres::create_matrix_layout(
                    if bf16_out {
                        ltsys::cudaDataType::CUDA_R_16BF
                    } else {
                        ltsys::cudaDataType::CUDA_R_32F
                    },
                    rows as u64,
                    cand_m as u64,
                    rows as i64,
                )
                .map_err(|e| BackendError::native(format!("cublasLt probe layout C: {e}")))?
            };
            set_desc_ptr(
                desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                wscale_ptr,
            )?;
            set_desc_ptr(
                desc,
                ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                ascale_ptr,
            )?;
            let hres = unsafe {
                ltres::get_matmul_algo_heuristic(
                    lt.handles[s],
                    desc,
                    la,
                    probe_lb,
                    probe_lc,
                    probe_lc,
                    lt.pref,
                )
            }
            .map_err(|e| BackendError::native(format!(
                "cublasLt heuristic rows={rows} k={k} m={cand_m}: {e}"
            )))?;
            let v = (hres.algo, hres.workspaceSize);
            lt.shape_algos.insert(skey, v);
            v
        };
        let plan = LtPlan {
            la,
            lb,
            lc,
            algo,
            ws,
        };
        lt.plans.insert(key, plan);
        Ok(plan)
    }

    #[allow(clippy::too_many_arguments)]
    fn lt_enqueue_expert(
        &self,
        lt: &mut LtState,
        stream_idx: usize,
        plan: LtPlan,
        wdata_ptr: u64,
        adata_ptr: u64,
        out_ptr: u64,
        alpha: f32,
        wscale_ptr: u64,
        ascale_ptr: u64,
    ) -> Result<(), BackendError> {
        let desc = lt.descs[stream_idx];
        set_desc_ptr(
            desc,
            ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            wscale_ptr,
        )?;
        set_desc_ptr(
            desc,
            ltsys::cublasLtMatmulDescAttributes_t::CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            ascale_ptr,
        )?;
        let h = lt.handles[stream_idx];
        let mut alpha = alpha;
        let beta: f32 = 0.0;
        let (ws_ptr, ws_sz) = if plan.ws > 0 {
            let slot = &mut lt.scratch.workspaces[stream_idx];
            ensure_u8(slot, &self.stream, plan.ws, false)?;
            let s = slot.as_ref().unwrap();
            (slice_ptr_u8(s, &self.stream) as *mut c_void, plan.ws)
        } else {
            (std::ptr::null_mut(), 0usize)
        };
        let stream = lt.streams[stream_idx].cu_stream() as ltsys::cudaStream_t;
        let cptr = out_ptr;
        unsafe {
            ltres::matmul(
                h,
                desc,
                &mut alpha as *mut f32 as *const c_void,
                &beta as *const f32 as *const c_void,
                wdata_ptr as *const c_void,
                plan.la,
                adata_ptr as *const c_void,
                plan.lb,
                cptr as *const c_void,
                plan.lc,
                out_ptr as *mut c_void,
                plan.lc,
                &plan.algo as *const ltsys::cublasLtMatmulAlgo_t,
                ws_ptr,
                ws_sz,
                stream,
            )
        }
        .map_err(|e| BackendError::native(format!("cublasLtMatmul: {e}")))?;
        Ok(())
    }
}

impl CudaBackend {
    pub(super) fn moe_inject_fuse_supported_impl(
        &self,
        f: &crate::backend::MoeInjectFuse<'_>,
        t: usize,
        h: usize,
    ) -> bool {
        if t == 0 || h != 2048 {
            return false;
        }
        if f.inject_w.shape().len() != 2 || f.inject_w.shape()[0] != 4 {
            return false;
        }
        let width = 4 * h;
        if f.inject_w.shape()[1] != width {
            return false;
        }
        let shape_ok = |x: &crate::backend::Tensor| {
            x.shape() == [t, width]
                && x.as_cuda_bf16_rows_opt().is_some()
        };
        let norm_ok = (f.norm_out.shape() == [t, width]
            && f.norm_out.as_cuda_bf16_rows_opt().is_some())
            || (f.norm_out.shape() == [t, 4] && is_cuda_f32(f.norm_out));
        shape_ok(f.x)
            && shape_ok(f.out)
            && norm_ok
            && is_cuda_f32(f.cur_norm_w)
            && is_cuda_f32(f.next_norm_w)
            && f.cur_norm_w.numel() >= width
            && f.next_norm_w.numel() >= width
    }

    pub(super) fn moe_experts_nvfp4_lt_impl(
        &self,
        req: &crate::backend::MoeLtRequest<'_>,
    ) -> Result<bool, BackendError> {
        if !self.lt_supported()
            || req.t == 0
            || req.total != req.t * req.top_k
            || req.e_count == 0
            || req.offs_host.len() != req.e_count + 1
            || req.pad_off.len() != req.e_count + 1
            || req.gate_alpha.len() < req.e_count
            || req.up_alpha.len() < req.e_count
            || req.down_alpha.len() < req.e_count
        {
            return Ok(false);
        }
        let (h, inter, e_count, total) = (req.h, req.inter, req.e_count, req.total);
        if h == 0 || inter == 0 || h % 16 != 0 || inter % 16 != 0 {
            return Ok(false);
        }
        let bk_g = h / 16;
        let bk_d = inter / 16;
        if bk_g % 4 != 0 || bk_d % 4 != 0 {
            return Ok(false);
        }
        let rb_g = WeightFormat::Nvfp4Rg16.row_bytes(h);
        let rb_d = WeightFormat::Nvfp4Rg16.row_bytes(inter);
        let Some(gp) = req.gate_bank.as_cuda_generic_packed() else {
            return Ok(false);
        };
        let Some(up) = req.up_bank.as_cuda_generic_packed() else {
            return Ok(false);
        };
        let Some(dp) = req.down_bank.as_cuda_generic_packed() else {
            return Ok(false);
        };
        if gp.fmt != 18
            || up.fmt != 18
            || dp.fmt != 18
            || gp.row_bytes != rb_g
            || up.row_bytes != rb_g
            || dp.row_bytes != rb_d
        {
            return Ok(false);
        }
        let Some(gsp) = req.gate_scales.as_cuda_generic_packed() else {
            return Ok(false);
        };
        let Some(usp) = req.up_scales.as_cuda_generic_packed() else {
            return Ok(false);
        };
        let Some(dsp) = req.down_scales.as_cuda_generic_packed() else {
            return Ok(false);
        };
        let need_g_scales = e_count * inter * bk_g;
        let need_d_scales = e_count * h * bk_d;
        if gsp.data.len() < need_g_scales
            || usp.data.len() < need_g_scales
            || dsp.data.len() < need_d_scales
        {
            return Ok(false);
        }

        // Поднять/инициализировать состояние cuBLASLt (стримы/хэндлы/события).
        {
            let mut g = lock_poison_resilient(&self.lt);
            if g.is_none() {
                let n = std::env::var("QWEN4_MOE_LT_STREAMS")
                    .ok()
                    .and_then(|v| v.parse::<usize>().ok())
                    .unwrap_or(8)
                    .clamp(1, 32);
                *g = Some(LtState::new(&self.dev, n)?);
            }
        }
        let mut lt_guard = lock_poison_resilient(&self.lt);
        let lt = lt_guard.as_mut().unwrap();
        // Новый путь: собственное групповое FP4-MMA ядро (см. moe_fp4.rs).
        // При отказе/неподходящей форме молча идём прежним cuBLASLt-путём.
        if self.moe_experts_nvfp4_fp4mma(req, lt)? {
            return Ok(true);
        }
        let ns = lt.streams.len();
        let prof3 = std::env::var("QWEN4_PROF3").is_ok();
        let moe_time = std::env::var("QWEN4_MOE_TIME").is_ok();
        let mut pt = std::time::Instant::now();
        let self_stream = self.stream.clone();
        let mut ht = std::time::Instant::now();
        let mut mark = |_lt: &LtState, label: &str| {
            if prof3 || moe_time {
                let _ = self_stream.synchronize();
                eprintln!("P3 {} {:.3}", label, pt.elapsed().as_secs_f64() * 1e3);
                pt = std::time::Instant::now();
            }
        };

        // Паддинг-офсеты строк скейлов (device): [E+1] f32; persistent-буфер
        // в LtState, чтобы не делать alloc на каждый слой.
        let pad_f: Vec<f32> = req.pad_off.iter().map(|&v| v as f32).collect();
        {
            let need = pad_f.len();
            let slot = &mut lt.scratch.pad;
            if slot.as_ref().map(|s| s.len()).unwrap_or(0) < need {
                *slot = Some(self.stream.alloc_zeros::<f32>(need).map_err(map_err)?);
            }
            self.stream
                .memcpy_htod(&pad_f, slot.as_mut().unwrap())
                .map_err(map_err)?;
        }
        let scale_bytes_g = (req.pad_off[e_count] as usize) * bk_g;
        let scale_bytes_d = (req.pad_off[e_count] as usize) * bk_d;
        let q_tok_bytes = req.t * (h / 2);
        let s_tok_bytes = req.t * bk_g;
        let q_group_bytes = total * (h / 2);
        let q_down_bytes = total * (inter / 2);

        // Скретчи: q-буферы без зануления, s-буферы с занулением (паддинг
        // строк должен быть нулевым — скейлы 0 дают 0, без NaN из мусора).
        {
            let sc = &mut lt.scratch;
            ensure_u8(&mut sc.q_tokens, &self.stream, q_tok_bytes, false)?;
            ensure_u8(&mut sc.s_tokens, &self.stream, s_tok_bytes, false)?;
            ensure_u8(&mut sc.q_group_g, &self.stream, q_group_bytes, false)?;
            ensure_u8(&mut sc.s_group_g, &self.stream, scale_bytes_g, true)?;
            ensure_u8(&mut sc.q_group_u, &self.stream, q_group_bytes, false)?;
            ensure_u8(&mut sc.s_group_u, &self.stream, scale_bytes_g, true)?;
            ensure_u8(&mut sc.q_down, &self.stream, q_down_bytes, false)?;
            ensure_u8(&mut sc.s_down, &self.stream, scale_bytes_d, true)?;
        }

        // 1) Квантизация токенов + сборка в групповом порядке (gate, up).
        // У ModelOpt input_scale у gate/up совпадает — тогда квантизуем и
        // собираем один раз, up читает те же упакованные активации/скейлы.
        let share_gu_act = req.gate_input_scale == req.up_input_scale;
        {
            let sc = &lt.scratch;
            let pad_ref = sc.pad.as_ref().unwrap();
            let q_tok = sc.q_tokens.as_ref().unwrap();
            let s_tok = sc.s_tokens.as_ref().unwrap();
            self.lt_quant_rows(
                req.x,
                q_tok,
                s_tok,
                req.t,
                h,
                req.gate_input_scale,
            )?;
            self.lt_gather_quant(
                q_tok,
                s_tok,
                req.slots,
                req.offs,
                pad_ref,
                sc.q_group_g.as_ref().unwrap(),
                sc.s_group_g.as_ref().unwrap(),
                total,
                h,
                req.top_k,
                e_count,
            )?;
            if !share_gu_act {
                self.lt_quant_rows(req.x, q_tok, s_tok, req.t, h, req.up_input_scale)?;
                self.lt_gather_quant(
                    q_tok,
                    s_tok,
                    req.slots,
                    req.offs,
                    pad_ref,
                    sc.q_group_u.as_ref().unwrap(),
                    sc.s_group_u.as_ref().unwrap(),
                    total,
                    h,
                    req.top_k,
                    e_count,
                )?;
            }
        }

        mark(lt, "moelt_quant");
        // 2) Выходы экспертов/активации (групповой порядок строк). bf16
        // выходы cuBLASLt вдвое режут трафик gate/up/down (и silu/combine).
        let bf16_out = std::env::var("QWEN4_MOE_LT_BF16OUT")
            .map(|v| !(v == "0" || v == "off"))
            .unwrap_or(true);
        let gate_y = if bf16_out {
            <Self as Backend>::empty_bf16_rows(self, vec![total, inter])?
        } else {
            <Self as Backend>::empty(self, vec![total, inter])?
        };
        let up_y = if bf16_out {
            <Self as Backend>::empty_bf16_rows(self, vec![total, inter])?
        } else {
            <Self as Backend>::empty(self, vec![total, inter])?
        };
        let act: Option<Tensor> = if bf16_out {
            None
        } else {
            Some(<Self as Backend>::empty(self, vec![total, inter])?)
        };
        let down_y = if bf16_out {
            <Self as Backend>::empty_bf16_rows(self, vec![total, h])?
        } else {
            <Self as Backend>::empty(self, vec![total, h])?
        };

        // Базовые указатели (память живёт до конца вызова; синхронизация
        // стримов — событиями ниже).
        let gate_w_ptr = slice_ptr_u8(&gp.data, &self.stream);
        let up_w_ptr = slice_ptr_u8(&up.data, &self.stream);
        let down_w_ptr = slice_ptr_u8(&dp.data, &self.stream);
        let gate_s_ptr = slice_ptr_u8(&gsp.data, &self.stream);
        let up_s_ptr = slice_ptr_u8(&usp.data, &self.stream);
        let down_s_ptr = slice_ptr_u8(&dsp.data, &self.stream);
        let gate_y_ptr = if bf16_out {
            tensor_ptr_bf16(&gate_y, &self.stream)
        } else {
            tensor_ptr_f32(&gate_y, &self.stream)
        };
        let up_y_ptr = if bf16_out {
            tensor_ptr_bf16(&up_y, &self.stream)
        } else {
            tensor_ptr_f32(&up_y, &self.stream)
        };
        let down_y_ptr = if bf16_out {
            tensor_ptr_bf16(&down_y, &self.stream)
        } else {
            tensor_ptr_f32(&down_y, &self.stream)
        };
        let (qg_ptr, qdown_ptr) = {
            let sc = &lt.scratch;
            (
                slice_ptr_u8(sc.q_group_g.as_ref().unwrap(), &self.stream),
                slice_ptr_u8(sc.q_down.as_ref().unwrap(), &self.stream),
            )
        };
        let (qgu_ptr, sg_ptr, sdown_ptr) = {
            let sc = &lt.scratch;
            (
                if share_gu_act {
                    qg_ptr
                } else {
                    slice_ptr_u8(sc.q_group_u.as_ref().unwrap(), &self.stream)
                },
                slice_ptr_u8(sc.s_group_g.as_ref().unwrap(), &self.stream),
                slice_ptr_u8(sc.s_down.as_ref().unwrap(), &self.stream),
            )
        };
        let sgu_ptr = if share_gu_act {
            sg_ptr
        } else {
            let sc = &lt.scratch;
            slice_ptr_u8(sc.s_group_u.as_ref().unwrap(), &self.stream)
        };

        // 3) gate+up по экспертам на aux-стримах.
        lt.ready_ev.record(&self.stream).map_err(map_err)?;
        for st in &lt.streams {
            st.wait(&lt.ready_ev).map_err(map_err)?;
        }
        let mut calls_gu: Vec<LtCall> = Vec::with_capacity(e_count * 2);
        let mut any_ws = false;
        for e in 0..e_count {
            let start = req.offs_host[e];
            let m = req.offs_host[e + 1] - start;
            if m == 0 {
                continue;
            }
            let s = e % ns;
            // gate
            let wsc = gate_s_ptr + (e * inter * bk_g) as u64;
            let asc = sg_ptr + (req.pad_off[e] as usize * bk_g) as u64;
            let plan = self.lt_get_plan(lt, s, inter, h, m, rb_g, wsc, asc, bf16_out)?;
            any_ws |= plan.ws > 0;
            let a_data = gate_w_ptr + (e * inter * rb_g) as u64;
            let b_data = qg_ptr + (start * (h / 2)) as u64;
            let c_data = gate_y_ptr + (start * inter * if bf16_out { 2 } else { 4 }) as u64;
            calls_gu.push(LtCall {
                stream: s,
                plan,
                a: a_data,
                b: b_data,
                c: c_data,
                wscale: wsc,
                ascale: asc,
                alpha: req.gate_alpha[e],
            });
            // up (те же layout/algo: rows=inter,k=h,m; свой scale-буфер)
            let usc = up_s_ptr + (e * inter * bk_g) as u64;
            let asc_u = sgu_ptr + (req.pad_off[e] as usize * bk_g) as u64;
            let plan_u = self.lt_get_plan(lt, s, inter, h, m, rb_g, usc, asc_u, bf16_out)?;
            any_ws |= plan_u.ws > 0;
            let au_data = up_w_ptr + (e * inter * rb_g) as u64;
            let bu_data = qgu_ptr + (start * (h / 2)) as u64;
            let cu_data = up_y_ptr + (start * inter * if bf16_out { 2 } else { 4 }) as u64;
            calls_gu.push(LtCall {
                stream: s,
                plan: plan_u,
                a: au_data,
                b: bu_data,
                c: cu_data,
                wscale: usc,
                ascale: asc_u,
                alpha: req.up_alpha[e],
            });
        }
        if moe_time {
            eprintln!("P3 moelt_gu_host {:.3}", ht.elapsed().as_secs_f64() * 1e3);
            ht = std::time::Instant::now();
        }
        if any_ws {
            for c in &calls_gu {
                self.lt_enqueue_expert(
                    lt, c.stream, c.plan, c.a, c.b, c.c, c.alpha, c.wscale, c.ascale,
                )?;
            }
        } else {
            lt.run_calls(&calls_gu)?;
        }
        for s in 0..ns {
            lt.done_ev[s].record(&lt.streams[s]).map_err(map_err)?;
            self.stream.wait(&lt.done_ev[s]).map_err(map_err)?;
        }
        mark(lt, if any_ws { "moelt_gu_ws" } else { "moelt_gu" });

        // 4) silu(gate)*up → act (bf16: сразу fused silu+NVFP4-quant, без материализации act).
        if bf16_out {
            let sc = &lt.scratch;
            self.lt_silu_quant_rows_tiled_bf16(
                &gate_y,
                &up_y,
                sc.q_down.as_ref().unwrap(),
                sc.s_down.as_ref().unwrap(),
                req.offs,
                sc.pad.as_ref().unwrap(),
                total,
                inter,
                e_count,
                req.down_input_scale,
            )?;
            mark(lt, "moelt_silu");
        } else {
            let act_t = act.as_ref().unwrap();
            <Self as Backend>::silu_mul_tensors(self, &gate_y, &up_y, act_t)?;
            mark(lt, "moelt_silu");
            let sc = &lt.scratch;
            self.lt_quant_rows_tiled(
                act_t,
                sc.q_down.as_ref().unwrap(),
                sc.s_down.as_ref().unwrap(),
                req.offs,
                sc.pad.as_ref().unwrap(),
                total,
                inter,
                e_count,
                req.down_input_scale,
            )?;
            mark(lt, "moelt_quantd");
        }
        lt.ready_ev.record(&self.stream).map_err(map_err)?;
        for st in &lt.streams {
            st.wait(&lt.ready_ev).map_err(map_err)?;
        }
        let mut calls_d: Vec<LtCall> = Vec::with_capacity(e_count);
        let mut any_ws_d = false;
        for e in 0..e_count {
            let start = req.offs_host[e];
            let m = req.offs_host[e + 1] - start;
            if m == 0 {
                continue;
            }
            let s = e % ns;
            let wsc = down_s_ptr + (e * h * bk_d) as u64;
            let asc = sdown_ptr + (req.pad_off[e] as usize * bk_d) as u64;
            let plan = self.lt_get_plan(lt, s, h, inter, m, rb_d, wsc, asc, bf16_out)?;
            any_ws_d |= plan.ws > 0;
            let a_data = down_w_ptr + (e * h * rb_d) as u64;
            let b_data = qdown_ptr + (start * (inter / 2)) as u64;
            let c_data = down_y_ptr + (start * h * if bf16_out { 2 } else { 4 }) as u64;
            calls_d.push(LtCall {
                stream: s,
                plan,
                a: a_data,
                b: b_data,
                c: c_data,
                wscale: wsc,
                ascale: asc,
                alpha: req.down_alpha[e],
            });
        }
        if moe_time {
            eprintln!("P3 moelt_down_host {:.3}", ht.elapsed().as_secs_f64() * 1e3);
            ht = std::time::Instant::now();
        }
        if any_ws_d {
            for c in &calls_d {
                self.lt_enqueue_expert(
                    lt, c.stream, c.plan, c.a, c.b, c.c, c.alpha, c.wscale, c.ascale,
                )?;
            }
        } else {
            lt.run_calls(&calls_d)?;
        }
        for s in 0..ns {
            lt.done_ev[s].record(&lt.streams[s]).map_err(map_err)?;
            self.stream.wait(&lt.done_ev[s]).map_err(map_err)?;
        }
        mark(lt, if any_ws_d { "moelt_down_ws" } else { "moelt_down" });

        // 6) Combine + shared → out.
        if !self.lt_finish_combine(req, &down_y)? {
            return Ok(false);
        }
        mark(lt, "moelt_combine");
        Ok(true)
    }

    /// Финальный combine слотов MoE + shared → out (общий для LT и FP4-MMA).
    /// `Ok(false)` — нечем комбинировать (нет fused-входа и req.shared).
    pub(super) fn lt_finish_combine(
        &self,
        req: &crate::backend::MoeLtRequest<'_>,
        down_y: &Tensor,
    ) -> Result<bool, BackendError> {
        let h = req.h;
        let fused_combine = match (req.sdown, req.shared_gate_x, req.shared_gate_w) {
            (Some(sd), Some(gx), Some(gw)) => {
                if let crate::backend::TensorInner::CudaBF16Rows(gwb) = &gw.inner {
                    if is_cuda_f32(sd)
                        && is_cuda_f32(req.out)
                        && gx.as_cuda_bf16_rows_opt().is_some()
                        && down_y.as_cuda_bf16_rows_opt().is_some()
                    {
                        // При inject_fuse старый combine не запускаем: его
                        // работу целиком делает fused combine+inject ниже.
                        if req.inject_fuse.is_none() {
                            let f = self.function(
                                "moe_combine_grouped_add_bf16down_sdownscale_f32",
                            )?;
                            let cfg = LaunchConfig {
                                grid_dim: (req.t as u32, 1, 1),
                                block_dim: (256, 1, 1),
                                shared_mem_bytes: 0,
                            };
                            let (t32, top32, h32) =
                                (req.t as i32, req.top_k as i32, h as i32);
                            let mut la = self.launcher(&f);
                            la.arg(down_y.as_cuda_bf16_rows());
                            la.arg(req.wts.as_cuda());
                            la.arg(req.inv.as_cuda());
                            la.arg(sd.as_cuda());
                            la.arg(gx.as_cuda_bf16_rows());
                            la.arg(gwb);
                            la.arg(req.out.as_cuda());
                            la.arg(&t32);
                            la.arg(&top32);
                            la.arg(&h32);
                            unsafe { la.launch(cfg) }.map_err(map_err)?;
                        }
                        true
                    } else {
                        false
                    }
                } else {
                    false
                }
            }
            _ => false,
        };
        if fused_combine {
            if let Some(f) = req.inject_fuse {
                let h = req.h;
                let hc = f.inject_w.shape()[0];
                let width = hc * h;
                let Some(down_b) = down_y.as_cuda_bf16_rows_opt() else {
                    return Err(BackendError::UnsupportedFormat(
                        "fused combine+inject: down_y не bf16".into(),
                    ));
                };
                let Some(xb) = f.x.as_cuda_bf16_rows_opt() else {
                    return Err(BackendError::UnsupportedFormat(
                        "fused combine+inject: x не bf16".into(),
                    ));
                };
                let Some(injb) = f.inject_w.as_cuda_bf16_rows_opt() else {
                    return Err(BackendError::UnsupportedFormat(
                        "fused combine+inject: inject_w не bf16".into(),
                    ));
                };
                let Some(ob) = f.out.as_cuda_bf16_rows_opt() else {
                    return Err(BackendError::UnsupportedFormat(
                        "fused combine+inject: out не bf16".into(),
                    ));
                };
                let inv_mode = f.norm_out.shape() == [req.t, hc]
                    && is_cuda_f32(f.norm_out);
                let nob = if inv_mode {
                    None
                } else {
                    Some(f.norm_out.as_cuda_bf16_rows_opt().ok_or_else(|| {
                        BackendError::UnsupportedFormat(
                            "fused combine+inject: norm_out не bf16".into(),
                        )
                    })?)
                };
                if h != 2048
                    || hc != 4
                    || width != f.inject_w.shape()[1]
                    || !is_cuda_f32(f.cur_norm_w)
                    || !is_cuda_f32(f.next_norm_w)
                {
                    return Err(BackendError::UnsupportedFormat(
                        "fused combine+inject: форма/типы".into(),
                    ));
                }
                // Down/общие входы проверены выше в fused_combine-ветке.
                let Some(gxb) = req.shared_gate_x.unwrap().as_cuda_bf16_rows_opt() else {
                    return Err(BackendError::UnsupportedFormat(
                        "fused combine+inject: gate_x не bf16".into(),
                    ));
                };
                let crate::backend::TensorInner::CudaBF16Rows(gwb) =
                    &req.shared_gate_w.unwrap().inner
                else {
                    return Err(BackendError::UnsupportedFormat(
                        "fused combine+inject: gate_w не bf16".into(),
                    ));
                };
                let (t32, top32, h32, hc32) = (
                    req.t as i32,
                    req.top_k as i32,
                    h as i32,
                    hc as i32,
                );
                if inv_mode {
                    let fk = self.function(
                        "moe_combine_inject_add_bf16res_inv_fromx_f32",
                    )?;
                    let cfg = LaunchConfig {
                        grid_dim: (req.t as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut la = self.launcher(&fk);
                    la.arg(down_b);
                    la.arg(req.wts.as_cuda());
                    la.arg(req.inv.as_cuda());
                    la.arg(req.sdown.unwrap().as_cuda());
                    la.arg(gxb);
                    la.arg(gwb);
                    la.arg(xb);
                    la.arg(injb);
                    la.arg(f.cur_norm_w.as_cuda());
                    la.arg(ob);
                    la.arg(f.norm_out.as_cuda());
                    la.arg(&t32);
                    la.arg(&top32);
                    la.arg(&h32);
                    la.arg(&hc32);
                    la.arg(&f.eps);
                    la.arg(&f.next_eps);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                } else {
                    let fk = self.function(
                        "moe_combine_inject_add_bf16res_norm_fromx_f32",
                    )?;
                    let cfg = LaunchConfig {
                        grid_dim: (req.t as u32, 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let mut la = self.launcher(&fk);
                    la.arg(down_b);
                    la.arg(req.wts.as_cuda());
                    la.arg(req.inv.as_cuda());
                    la.arg(req.sdown.unwrap().as_cuda());
                    la.arg(gxb);
                    la.arg(gwb);
                    la.arg(xb);
                    la.arg(injb);
                    la.arg(f.cur_norm_w.as_cuda());
                    la.arg(f.next_norm_w.as_cuda());
                    la.arg(ob);
                    la.arg(nob.unwrap());
                    la.arg(&t32);
                    la.arg(&top32);
                    la.arg(&h32);
                    la.arg(&hc32);
                    la.arg(&f.eps);
                    la.arg(&f.next_eps);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                }
                return Ok(true);
            }
            return Ok(true);
        }
        let Some(shared) = req.shared else {
            return Ok(false);
        };
        self.lt_combine(
            down_y,
            req.wts,
            req.inv,
            shared,
            req.out,
            req.t,
            req.top_k,
            h,
        )?;
        Ok(true)
    }
}

macro_rules! cuda_backend_lt {
    () => {
        fn supports_nvfp4_lt(&self) -> bool {
            self.lt_supported()
        }
        fn moe_experts_nvfp4_lt(
            &self,
            req: &crate::backend::MoeLtRequest<'_>,
        ) -> Result<bool, BackendError> {
            self.moe_experts_nvfp4_lt_impl(req)
        }
        fn moe_inject_fuse_supported(
            &self,
            fuse: &crate::backend::MoeInjectFuse<'_>,
            t: usize,
            h: usize,
        ) -> bool {
            self.moe_inject_fuse_supported_impl(fuse, t, h)
        }
    };
}
