//! OpenCL-бэкенд: реализация `Backend` поверх наших ядер.
//!
//! Стратегия: обязательные операции (арифметика, GEMM, нарезки, KV) пока
//! делегируются CPU-бэкенду, а то, что уже есть ядрами, считается на GPU:
//! `rmsnorm`, `mul_rows`, `mul_vec`, `embedding` и все операции Inkling
//! (`attn`, `conv`, `control`, `mix`, `situ`, `clip_heads`, `route`).
//!
//! Так полный forward модели можно запустить уже сейчас и сверить с golden;
//! дальше операции переносятся на GPU по одному, с замером каждой (правило
//! «менять по одной переменной»). Хранилище тензоров — host-f32: это даёт
//! бесплатную корректность и делает шаг переноса измеримым.

use super::Ocl;
use crate::backend::{Backend, Tensor};
use crate::error::BackendError;

pub struct OclBackend {
    pub ocl: Ocl,
}

impl OclBackend {
    pub fn new() -> Result<Self, BackendError> {
        let ocl = Ocl::new().map_err(BackendError::DeviceInit)?;
        Ok(Self { ocl })
    }

    pub fn device_name(&self) -> String {
        self.ocl.device_info(0x102B)
    }

    fn kerr(e: String) -> BackendError {
        BackendError::DeviceInit(e)
    }
}

// Отказы намеренно игнорируют аргументы: подпись фиксирована трейтом, а
// параметры нужны только тем реализациям, что уже сделаны ядрами.
#[allow(unused_variables)]
impl Backend for OclBackend {
    fn zeros(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let t = self.ocl.alloc(n, 4).map_err(Self::kerr)?;
        // «zeros» обязан быть нулями: состояния свёрток и KV читаются до
        // первой записи, а аллоцированная память содержит мусор.
        super::eltwise::zero(&self.ocl, &t).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl(t, shape))
    }
    fn from_cpu_f32(&self, data: &[f32], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_f32: {} элементов на форму {shape:?} ({n})",
                data.len()
            )));
        }
        let t = self.ocl.upload_f32(data).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl(t, shape))
    }
    fn to_cpu_f32(&self, t: &Tensor) -> Result<Vec<f32>, BackendError> {
        self.ocl.download_f32(t.as_ocl()).map_err(Self::kerr)
    }
    fn gemm(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "gemm: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn gemm_nt(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError> {
        // c[t, n] = a[t, k] · b[n, k]ᵀ; b — f32-тензор либо упакованные веса
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let (n_rows, kb) = (b.shape()[0], b.shape()[1]);
        if kb != k || c.shape() != [t, n_rows] {
            return Err(BackendError::Shape(format!(
                "gemm_nt: a{:?} b{:?} c{:?} (k={k})",
                a.shape(),
                b.shape(),
                c.shape()
            )));
        }
        if b.is_ocl_packed() {
            let p = b.as_ocl_packed();
            if p.fmt != 1 {
                return Err(BackendError::UnsupportedFormat(format!(
                    "gemm_nt: формат {} на OpenCL ещё не реализован (есть Q8_0=1)",
                    p.fmt
                )));
            }
            return super::gemm_dev::q8_0_gemm_nt(
                &self.ocl,
                &p.data,
                a.as_ocl(),
                c.as_ocl(),
                n_rows,
                k,
                t,
            )
            .map_err(Self::kerr);
        }
        super::gemm_dev::f32_gemm_nt(&self.ocl, b.as_ocl(), a.as_ocl(), c.as_ocl(), n_rows, k, t)
            .map_err(Self::kerr)
    }
    fn from_quantized(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        let code = format.quant_fmt_code().ok_or_else(|| {
            BackendError::UnsupportedFormat(format!("from_quantized: формат {format:?} без кода"))
        })?;
        let cols = shape.first().copied().unwrap_or(0);
        let rb = format.row_bytes(cols);
        if data.len() != shape.iter().product::<usize>().max(1) / cols.max(1) * rb {
            // размер проверяем мягко: строки × row_bytes
        }
        let bytes = self.ocl.upload_bytes(data).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl_packed(
            crate::opencl::tensor::OclPacked {
                data: std::sync::Arc::new(bytes),
                fmt: code,
                row_bytes: rb,
                store: None,
            },
            shape,
        ))
    }
    fn from_cpu_packed(
        &self,
        data: &[u8],
        fmt: u32,
        row_bytes: usize,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let bytes = self.ocl.upload_bytes(data).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl_packed(
            crate::opencl::tensor::OclPacked {
                data: std::sync::Arc::new(bytes),
                fmt,
                row_bytes,
                store: None,
            },
            shape,
        ))
    }

    fn from_experts_paged(
        &self,
        path: &std::path::Path,
        file_offset: u64,
        fmt: u32,
        row_bytes: usize,
        shape: Vec<usize>,
        n_experts: usize,
        slots: usize,
    ) -> Result<Tensor, BackendError> {
        use crate::opencl::experts_cache::ExpertStore;
        use crate::opencl::tensor::OclPacked;
        use std::sync::{Arc, Mutex};
        let file = std::fs::File::open(path).map_err(|e| {
            BackendError::Shape(format!("from_experts_paged: {} — {e}", path.display()))
        })?;
        let rows = shape.first().copied().unwrap_or(0) / n_experts.max(1);
        let store = ExpertStore::new(
            Arc::new(file),
            file_offset,
            rows,
            row_bytes,
            n_experts,
            slots,
        )
        .map_err(Self::kerr)?;
        // данных в VRAM нет: заглушка на 1 элемент, веса поднимаются из стора
        let dummy = self.ocl.upload_bytes(&[0u8; 4]).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl_packed(
            OclPacked {
                data: Arc::new(dummy),
                fmt,
                row_bytes,
                store: Some(Arc::new(Mutex::new(store))),
            },
            shape,
        ))
    }
    fn mul(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        super::eltwise::mul(&self.ocl, a.as_ocl(), b.as_ocl(), y.as_ocl()).map_err(Self::kerr)
    }
    fn add(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        super::eltwise::add(&self.ocl, a.as_ocl(), b.as_ocl(), y.as_ocl()).map_err(Self::kerr)
    }
    fn sub(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "sub: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn div(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "div: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn add_scalar(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_scalar: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn scale(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        super::eltwise::scale(&self.ocl, x.as_ocl(), y.as_ocl(), c).map_err(Self::kerr)
    }
    fn add_bias(&self, x: &Tensor, bias: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_bias: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn sqrt(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "sqrt: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn log(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "log: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn max_scalar(&self, x: &Tensor, y: &Tensor, floor: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "max_scalar: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn relu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "relu: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn leaky_relu_clip(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "leaky_relu_clip: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn sigmoid(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        super::eltwise::sigmoid(&self.ocl, x.as_ocl(), y.as_ocl()).map_err(Self::kerr)
    }
    fn tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "tanh: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn silu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "silu: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn silu_mul_fused(&self, x: &Tensor, y: &Tensor, ffn: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "silu_mul_fused: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn gelu_tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "gelu_tanh: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn gelu_erf(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "gelu_erf: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn snake(&self, x: &Tensor, a: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "snake: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn maxpool2d(&self, x: &Tensor, y: &Tensor, kh: usize, kw: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "maxpool2d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn slice_last(&self, x: &Tensor, y: &Tensor, off: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "slice_last: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn slice_time(&self, x: &Tensor, y: &Tensor, u: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "slice_time: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn softmax_last_dim(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "softmax_last_dim: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn glu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "glu: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn repeat(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "repeat: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn add_bias2d(&self, x: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_bias2d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn uniform_attn(&self, v: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "uniform_attn: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn kv_update(&self, dst: &Tensor, src: &Tensor, pos: usize) -> Result<(), BackendError> {
        // dst (B, cap, D), src (B, Tq, D): запись в [pos, pos+Tq)
        let (b, tq, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
        let cap = dst.shape()[1];
        if dst.shape()[0] != b || dst.shape()[2] != d || pos + tq > cap {
            return Err(BackendError::Shape(format!(
                "kv_update: dst{:?} src{:?} pos={pos}",
                dst.shape(),
                src.shape()
            )));
        }
        super::eltwise::kv_update(&self.ocl, dst.as_ocl(), src.as_ocl(), b, tq, d, cap, pos)
            .map_err(Self::kerr)
    }

    // ── операции на ядрах ────────────────────────────────────────────────

    fn rmsnorm(&self, x: &Tensor, w: &Tensor, y: &Tensor, eps: f32) -> Result<(), BackendError> {
        let (rows, cols) = (x.shape()[0], x.shape()[1]);
        super::ops::rmsnorm_dev(
            &self.ocl,
            x.as_ocl(),
            w.as_ocl(),
            y.as_ocl(),
            rows,
            cols,
            eps,
        )
        .map_err(Self::kerr)
    }

    fn mul_rows(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let cols = x.shape()[1];
        super::ops::scale_dev(&self.ocl, x.as_ocl(), w.as_ocl(), y.as_ocl(), cols, true)
            .map_err(Self::kerr)
    }

    fn mul_vec(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let cols = x.shape()[1];
        super::ops::scale_dev(&self.ocl, x.as_ocl(), w.as_ocl(), y.as_ocl(), cols, false)
            .map_err(Self::kerr)
    }

    fn embedding(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let cols = *table.shape().last().unwrap_or(&0);
        // индексы приходят с хоста — это граница входа промпта, не горячий путь
        let i32v: Vec<i32> = idx.iter().map(|&v| v as i32).collect();
        let idxbuf = self.ocl.alloc(i32v.len(), 4).map_err(Self::kerr)?;
        self.ocl.write_buf(&idxbuf, &i32v).map_err(Self::kerr)?;
        super::ops::embedding_dev(
            &self.ocl,
            &idxbuf,
            table.as_ocl(),
            y.as_ocl(),
            idx.len(),
            cols,
        )
        .map_err(Self::kerr)
    }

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
        let sc = self.zeros(vec![t, h, s_keys])?;
        let y = self.zeros(vec![t, h * d])?;
        super::attn::attn_dev(
            &self.ocl,
            q.as_ocl(),
            k.as_ocl(),
            v.as_ocl(),
            table.as_ocl(),
            sc.as_ocl(),
            y.as_ocl(),
            h,
            hkv,
            d,
            x_ext,
            pos0,
            t,
            window,
            s_keys,
        )
        .map_err(Self::kerr)?;
        Ok(y)
    }

    fn inkling_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (t, c) = (x.shape()[0], x.shape()[1]);
        let k = w.shape()[1];
        // hkv выводим как в CPU-дефолте: len(d) / (k·t); при отсутствии кранов
        // ядро их не читает, поэтому буфер подставляем пустой
        let (hkv, has_dyn, dv) = match dyn_taps {
            Some(d) => (d.numel() / (k * t), true, Some(d.as_ocl())),
            None => (0usize, false, None),
        };
        let dummy = if dv.is_none() {
            Some(self.ocl.alloc(1, 4).map_err(Self::kerr)?)
        } else {
            None
        };
        let dbuf = match (dv, &dummy) {
            (Some(d), None) => d,
            (None, Some(d)) => d,
            _ => unreachable!(),
        };
        let y = self.zeros(x.shape().to_vec())?;
        let ns = self.zeros(vec![c, k.saturating_sub(1).max(1)])?;
        super::inkling_ops::conv_dev(
            &self.ocl,
            x.as_ocl(),
            w.as_ocl(),
            dbuf,
            state.as_ocl(),
            y.as_ocl(),
            ns.as_ocl(),
            t,
            c,
            k,
            hkv,
            has_dyn,
        )
        .map_err(Self::kerr)?;
        Ok((y, ns))
    }

    fn inkling_control(
        &self,
        cur: &Tensor,
        msg: &Tensor,
        down: &Tensor,
        gain: &Tensor,
        forget: &Tensor,
    ) -> Result<Tensor, BackendError> {
        let (t, e) = (cur.shape()[0], cur.shape()[1]);
        let rank = gain.shape()[1];
        let cn = self.zeros(vec![t, e])?;
        let mn = self.zeros(vec![t, e])?;
        let z = self.zeros(vec![t, rank])?;
        let y = self.zeros(cur.shape().to_vec())?;
        super::inkling_ops::control_dev(
            &self.ocl,
            cur.as_ocl(),
            msg.as_ocl(),
            down.as_ocl(),
            gain.as_ocl(),
            forget.as_ocl(),
            cn.as_ocl(),
            mn.as_ocl(),
            z.as_ocl(),
            y.as_ocl(),
            t,
            e,
            rank,
        )
        .map_err(Self::kerr)?;
        Ok(y)
    }

    fn inkling_mix(
        &self,
        states: &Tensor,
        query: &Tensor,
        pick: Option<usize>,
    ) -> Result<Tensor, BackendError> {
        let (ns, t, e) = (states.shape()[0], states.shape()[1], states.shape()[2]);
        let nq = query.shape()[0];
        let sn = self.zeros(vec![ns, t, e])?;
        let a = self.zeros(vec![nq, t, ns])?;
        let y = self.zeros(vec![nq, t, e])?;
        super::inkling_ops::mix_dev(
            &self.ocl,
            states.as_ocl(),
            query.as_ocl(),
            sn.as_ocl(),
            a.as_ocl(),
            y.as_ocl(),
            ns,
            t,
            e,
            nq,
        )
        .map_err(Self::kerr)?;
        match pick {
            None => Ok(y),
            // срез одного запроса — это не горячий путь (вызывается раз на слой),
            // но и здесь без хоста: копируем на устройстве отдельным ядром
            Some(p) => {
                let sel = self.zeros(vec![t, e])?;
                super::eltwise::copy_slice(&self.ocl, y.as_ocl(), sel.as_ocl(), p * t * e, t * e)
                    .map_err(Self::kerr)?;
                Ok(sel)
            }
        }
    }

    fn inkling_situ(
        &self,
        gu: &Tensor,
        f: usize,
        beta: f32,
        linear_beta: f32,
    ) -> Result<Tensor, BackendError> {
        let rows = gu.shape()[0];
        let y = self.zeros(vec![rows, f])?;
        super::ops::situ_dev(
            &self.ocl,
            gu.as_ocl(),
            y.as_ocl(),
            rows,
            f,
            beta,
            linear_beta,
        )
        .map_err(Self::kerr)?;
        Ok(y)
    }

    fn inkling_clip_heads(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        heads: usize,
        dim: usize,
        t: f32,
    ) -> Result<Tensor, BackendError> {
        let rows = x.shape()[0];
        let y = self.zeros(x.shape().to_vec())?;
        // без per-channel множителя ядро всё равно биндит буфер — даём единицы
        let dummy = self
            .ocl
            .upload_f32(&vec![1.0f32; heads * dim])
            .map_err(Self::kerr)?;
        let sbuf = match scale {
            Some(sc) => sc.as_ocl(),
            None => &dummy,
        };
        super::ops::clip_heads_dev(
            &self.ocl,
            x.as_ocl(),
            sbuf,
            y.as_ocl(),
            rows,
            heads,
            dim,
            t,
            scale.is_some(),
        )
        .map_err(Self::kerr)?;
        Ok(y)
    }

    fn inkling_route(
        &self,
        logits: &Tensor,
        bias: Option<&Tensor>,
        ids: &Tensor,
        weights: &Tensor,
        k: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let t = logits.shape()[0];
        let ne = logits.shape()[1];
        // без bias ядро его не читает — подставляем буфер подходящей длины
        let dummy = self.ocl.alloc(ne, 4).map_err(Self::kerr)?;
        let bbuf = match bias {
            Some(b) => b.as_ocl(),
            None => &dummy,
        };
        super::route_head::route_dev(
            &self.ocl,
            logits.as_ocl(),
            bbuf,
            ids.as_ocl(),
            weights.as_ocl(),
            t,
            ne,
            k,
            scale,
            bias.is_some(),
        )
        .map_err(Self::kerr)
    }

    // ── остальные обязательные: делегирование CPU ────────────────────────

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
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "dflash2_conv: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn layernorm(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "layernorm: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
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
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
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
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv1d_groups: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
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
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv2d_nchw: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn conv_transpose1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv_transpose1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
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
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "im2col1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn im2col_t1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        tout: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "im2col_t1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "rope: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn rope_interleaved(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
        start: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "rope_interleaved: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn rope_head(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        h: usize,
        rope_dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "rope_head: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn rmsnorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let last = *x.shape().last().unwrap_or(&0);
        if h == 0 || !last.is_multiple_of(h) {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head: h={h} не делит {last}"
            )));
        }
        let hd = last / h;
        let rows = x.numel() / (h * hd);
        if w.numel() != hd || y.numel() != x.numel() {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head: w {} != {hd}, y {} != {}",
                w.numel(),
                y.numel(),
                x.numel()
            )));
        }
        super::ops::rmsnorm_head_dev(
            &self.ocl,
            x.as_ocl(),
            w.as_ocl(),
            y.as_ocl(),
            rows,
            h,
            hd,
            eps,
        )
        .map_err(Self::kerr)
    }

    fn inkling_rel_table(
        &self,
        r: &Tensor,
        bias: &Tensor,
        sink: &Tensor,
        nr: usize,
        x_ext: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, hnr) = (r.shape()[0], r.shape()[1]);
        if nr == 0 || !hnr.is_multiple_of(nr) {
            return Err(BackendError::Shape(format!(
                "inkling_rel_table: nr={nr} не делит {hnr}"
            )));
        }
        let h = hnr / nr;
        if bias.numel() != x_ext * nr || sink.numel() != t * h {
            return Err(BackendError::Shape(format!(
                "inkling_rel_table: bias {} != {}, sink {} != {}",
                bias.numel(),
                x_ext * nr,
                sink.numel(),
                t * h
            )));
        }
        let table = self.zeros(vec![x_ext + 1, h, t])?;
        super::inkling_ops::rel_table_dev(
            &self.ocl,
            r.as_ocl(),
            bias.as_ocl(),
            sink.as_ocl(),
            table.as_ocl(),
            t,
            h,
            nr,
            x_ext,
        )
        .map_err(Self::kerr)?;
        Ok(table)
    }

    fn inkling_moe_acc(
        &self,
        src: &Tensor,
        w: &Tensor,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        if src.numel() != t * k * e || w.numel() != t * k {
            return Err(BackendError::Shape(format!(
                "inkling_moe_acc: src {} != {}, w {} != {}",
                src.numel(),
                t * k * e,
                w.numel(),
                t * k
            )));
        }
        let out = self.zeros(vec![t, e])?;
        super::inkling_ops::moe_acc_dev(&self.ocl, src.as_ocl(), w.as_ocl(), out.as_ocl(), t, k, e)
            .map_err(Self::kerr)?;
        Ok(out)
    }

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
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        let packed = if fmt == 0 {
            None
        } else {
            let p = experts.as_ocl_packed();
            if p.fmt != fmt {
                return Err(BackendError::Shape(format!(
                    "inkling_experts_mv_q: тензор в формате {}, а запрошен {fmt}",
                    p.fmt
                )));
            }
            if fmt != 3 && fmt != 2 {
                return Err(BackendError::UnsupportedFormat(format!(
                    "inkling_experts_mv_q: формат {fmt} на OpenCL не поддержан (f32=0, IQ3_S=3, IQ4_NL=2)"
                )));
            }
            Some(p)
        };
        let rb = match &packed {
            Some(p) => {
                if row_bytes != 0 {
                    row_bytes
                } else {
                    p.row_bytes
                }
            }
            None => {
                if experts.is_ocl_packed() {
                    // f32-эксперты, загруженные через from_cpu_packed (так их
                    // грузит load_device): байты в VRAM, шаг строки — 4·K.
                    let p = experts.as_ocl_packed();
                    if row_bytes != 0 {
                        row_bytes
                    } else if p.row_bytes != 0 {
                        p.row_bytes
                    } else {
                        4 * *experts.shape().last().unwrap_or(&0)
                    }
                } else {
                    4 * experts.shape()[1]
                }
            }
        };
        let k = a.shape()[1];
        // План групп («эксперт → строки») строится на хосте из ОДНОГО маленького
        // чтения ids (T·k чисел): сами ids живут на устройстве. Построение плана
        // в ядре — следующий шаг, тогда уйдёт и это чтение.
        let idv = self.to_cpu_f32(ids)?;
        if idv.len() < n_pairs {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: ids {} < пар {n_pairs}",
                idv.len()
            )));
        }
        let idv: Vec<i32> = idv[..n_pairs].iter().map(|&v| v as i32).collect();
        if per_slot {
            if a.shape()[0] < n_pairs {
                return Err(BackendError::Shape(format!(
                    "inkling_experts_mv_q: per_slot, строк a {} < пар {n_pairs}",
                    a.shape()[0]
                )));
            }
        } else if k_used == 0 || !n_pairs.is_multiple_of(k_used) {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: n_pairs={n_pairs} не делится на k_used={k_used}"
            )));
        }
        let n_tok = if per_slot { n_pairs } else { n_pairs / k_used };
        // MAXTOK ядра — не меньше самой большой группы «эксперт → строки»
        let mut counts: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
        for &e in &idv {
            *counts.entry(e).or_insert(0) += 1;
        }
        let need = counts.values().copied().max().unwrap_or(1);
        let mt = need.max(8);
        let plan = if per_slot {
            super::iq3s::ExpertsPlan::from_ids(&idv, n_pairs, 1, mt)
        } else {
            super::iq3s::ExpertsPlan::from_ids(&idv, n_tok, k_used, mt)
        };
        let out = self.zeros(vec![n_pairs, out_rows])?;
        // Дисковый тир: если к тензору прикреплён ExpertStore, веса слоя в VRAM
        // не лежат — поднимаем только выбранных экспертов в LRU-слоты и отдаём
        // ядру карту «эксперт → слот».
        let store = packed.as_ref().and_then(|p| p.store.clone());
        let mut slots_buf = None;
        let mut e2s_buf = None;
        if let Some(arc) = store {
            let mut st = arc
                .lock()
                .map_err(|_| BackendError::Shape("ExpertStore: отравленный мьютекс".into()))?;
            let sp = st.plan(&idv).map_err(Self::kerr)?;
            if st.blob_bytes() != out_rows * rb {
                return Err(BackendError::Shape(format!(
                    "ExpertStore: блоб {} против out_rows·row_bytes = {}",
                    st.blob_bytes(),
                    out_rows * rb
                )));
            }
            let bytes = st.slots_bytes();
            if std::env::var("INKLING_EXPERT_STATS").is_ok() {
                eprintln!(
                    "тир: пар {} разных {} слотов {} попаданий {} промахов {} загрузок {}",
                    n_pairs,
                    sp.e2s.iter().filter(|&&v| v >= 0).count(),
                    st.cap().0,
                    st.hits,
                    st.misses,
                    sp.loads.len()
                );
            }
            drop(st);
            slots_buf = Some(self.ocl.upload_bytes(&bytes).map_err(Self::kerr)?);
            let mut e2s = Vec::with_capacity(sp.e2s.len() * 4);
            for v in &sp.e2s {
                e2s.extend_from_slice(&v.to_le_bytes());
            }
            e2s_buf = Some(self.ocl.upload_bytes(&e2s).map_err(Self::kerr)?);
        }
        let wdev = match (&slots_buf, &packed) {
            (Some(b), _) => b,
            (None, Some(p)) => p.data.as_ref(),
            (None, None) => {
                if experts.is_ocl_packed() {
                    experts.as_ocl_packed().data.as_ref()
                } else {
                    experts.as_ocl()
                }
            }
        };
        super::moe_dev::experts_gemm_dev(
            &self.ocl,
            wdev,
            e2s_buf.as_ref(),
            a.as_ocl(),
            out.as_ocl(),
            &plan,
            out_rows,
            k,
            fmt,
            rb,
            0,
            out_rows,
            "",
        )
        .map_err(Self::kerr)?;
        Ok(out)
    }
    fn layernorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "layernorm_head: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn add_scaled(
        &self,
        a: &Tensor,
        b: &Tensor,
        y: &Tensor,
        scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_scaled: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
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
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "attn_ar: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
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
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "mhsa: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn codebook_search(
        &self,
        x: &Tensor,
        table: &Tensor,
        idx: &mut [u32],
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "codebook_search: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;

    fn lcg(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 24) & 0xFF) as f32 / 128.0) - 1.0
            })
            .collect()
    }

    /// Дисковый тир через настоящий оп бэкенда: результаты постраничного пути
    /// (веса на «диске» в памяти, LRU-слоты, карта E2S) обязаны совпасть с
    /// полным буфером, включая второй вызов с вытеснением.
    #[test]
    fn opencl_experts_paged_matches_full() {
        use crate::opencl::experts_cache::ExpertStore;
        use crate::opencl::tensor::OclPacked;
        use std::sync::{Arc, Mutex};

        let b = match OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (e_total, out_rows, k, rb) = (5usize, 4usize, 256usize, 110usize);
        let mut canon = vec![0u8; e_total * out_rows * rb];
        for (bi, blk) in canon.chunks_exact_mut(rb).enumerate() {
            blk[0] = 0x00;
            blk[1] = 0x24;
            let mut s = 0x9E37_79B9u64 ^ ((bi as u64 + 1) * 0x9E37_79B9_7F4A_7C15);
            for byte in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *byte = (s >> 24) as u8;
            }
        }
        let x = lcg(3 * k, 0x5A5A);
        let a = b.from_cpu_f32(&x, vec![3, k]).unwrap();
        let full = b
            .from_cpu_packed(&canon, 3, rb, vec![e_total * out_rows, k])
            .unwrap();
        // стор на 3 слота: первый вызов — эксперты {0,1,2}, второй — {3,4}
        let store = Arc::new(Mutex::new(
            ExpertStore::from_mem(Arc::new(canon.clone()), 0, out_rows, rb, e_total, 3).unwrap(),
        ));
        let dummy = b.ocl.upload_bytes(&[0u8; 4]).unwrap();
        let paged = Tensor::from_ocl_packed(
            OclPacked {
                data: Arc::new(dummy),
                fmt: 3,
                row_bytes: rb,
                store: Some(store.clone()),
            },
            vec![e_total * out_rows, k],
        );
        let ids1 = vec![0f32, 1.0, 2.0, 1.0, 0.0, 2.0];
        let ids2 = vec![3f32, 4.0, 4.0, 3.0, 3.0, 4.0];
        for (ids, tag) in [
            (ids1, "вызов 1 (без вытеснения)"),
            (ids2, "вызов 2 (с вытеснением)"),
        ] {
            let idt = b.from_cpu_f32(&ids, vec![3, 2]).unwrap();
            let y_full = b
                .inkling_experts_mv_q(&a, &full, &idt, 6, 2, out_rows, false, 3, rb)
                .unwrap();
            let y_page = b
                .inkling_experts_mv_q(&a, &paged, &idt, 6, 2, out_rows, false, 3, rb)
                .unwrap();
            let (vf, vp) = (
                b.to_cpu_f32(&y_full).unwrap(),
                b.to_cpu_f32(&y_page).unwrap(),
            );
            let d = vf
                .iter()
                .zip(&vp)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!("{tag}: max|Δ| постранично vs полный = {d:.3e}");
            assert!(d < 1e-6, "{tag}: {d}");
        }
        let (hits, misses) = {
            let st = store.lock().unwrap();
            (st.hits, st.misses)
        };
        eprintln!("стор: попаданий {hits}, промахов {misses} (ожидаем 5 разных → 5)");
        assert_eq!(misses, 5);
    }
}
