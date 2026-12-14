//! элементпойнт, активации, нормы, LSTM/zipformer — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

use super::*;

impl CudaBackend {
    /// One-shot elementwise (in-place safe: `out` may alias `x`).
    pub(super) fn elementwise(
        &self,
        op: ElemOp,
        x: &Tensor,
        y: Option<&Tensor>,
        out: &Tensor,
        c: f32,
    ) -> Result<(), BackendError> {
        let n = x.numel();
        // Length guards: the kernel indexes `x[i]`, `y[i]` and writes `out[i]`
        // for i in 0..n, but `n` is taken from `x` alone. A short `out` (or a
        // short `y`) therefore produced a device out-of-bounds write/read —
        // reachable through the safe public API, e.g. scale(&x[4096], &out[1]).
        // Sizes must agree exactly; aliasing `out` with `x` stays allowed.
        if out.numel() != n {
            return Err(BackendError::Shape(format!(
                "elementwise: output has {} elements, input has {n}",
                out.numel()
            )));
        }
        if let Some(y) = y
            && y.numel() != n
        {
            return Err(BackendError::Shape(format!(
                "elementwise: second operand has {} elements, first has {n}",
                y.numel()
            )));
        }
        let xd = x.as_cuda();
        let yd = y.map(|t| t.as_cuda()).unwrap_or(xd);
        let od = out.as_cuda();
        let n32 = n as i32;
        let opc = op as i32;
        let f = self.function("elementwise_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(xd);
        la.arg(yd);
        la.arg(od);
        la.arg(&n32);
        la.arg(&opc);
        la.arg(&c);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
}

macro_rules! cuda_backend_elementwise {
    () => {

    fn set_activation_dtype(&self, d: crate::dtype::Dtype) -> Result<(), BackendError> {
        self.activation.store(
            match d {
                crate::dtype::Dtype::F16 => 1,
                crate::dtype::Dtype::BF16 => 2,
                _ => 0,
            },
            std::sync::atomic::Ordering::Relaxed,
        );
        Ok(())
    }

    fn mul(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Mul, a, Some(b), y, 0.0)
    }
    fn add(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Add, a, Some(b), y, 0.0)
    }
    fn sub(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Sub, a, Some(b), y, 0.0)
    }
    fn div(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Div, a, Some(b), y, 0.0)
    }
    fn add_scalar(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::AddScalar, x, None, y, c)
    }
    fn scale(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Scale, x, None, y, c)
    }
    fn scale_silu(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::ScaleSilu, x, None, y, c)
    }
    fn sigmoid_mul(&self, x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        // y = x · sigmoid(gate): kernel case 19 = sigmoid(a)·b.
        self.elementwise(ElemOp::SigmoidMul, gate, Some(x), y, 0.0)
    }
    fn sigmoid_scale2(&self, x: &Tensor, y: &Tensor, pre: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::SigmoidScale2, x, None, y, pre)
    }
    fn add_bias(&self, x: &Tensor, bias: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let n = x.numel();
        let cols = bias.numel() as i32;
        // Mirror of the CPU oracle's guard: cols == 0 divides by zero in the
        // kernel (i % cols) and a non-multiple n would bias the wrong
        // columns / run off the tail.
        if cols == 0 || !n.is_multiple_of(cols as usize) {
            return Err(BackendError::Shape(format!(
                "add_bias: bias {} does not divide x {n}",
                cols
            )));
        }
        let n32 = n as i32;
        let f = self.function("add_bias_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(bias.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&cols);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    fn sqrt(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Sqrt, x, None, y, 0.0)
    }
    fn log(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Log, x, None, y, 0.0)
    }
    fn max_scalar(&self, x: &Tensor, y: &Tensor, floor: f32) -> Result<(), BackendError> {
        self.elementwise(ElemOp::MaxScalar, x, None, y, floor)
    }

    fn relu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Relu, x, None, y, 0.0)
    }
    fn leaky_relu_clip(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::LeakyReluClip, x, None, y, 0.0)
    }
    fn sigmoid(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Sigmoid, x, None, y, 0.0)
    }
    fn tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Tanh, x, None, y, 0.0)
    }
    fn silu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::Silu, x, None, y, 0.0)
    }
    fn swoosh_l(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        let shape = x.shape().to_vec();
        let mut s = self.take_pooled(x.numel())?;
        let f = self.function("elementwise_f32")?;
        let cfg = LaunchConfig::for_num_elems(x.numel() as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(x.as_cuda());
        la.arg(&mut s);
        let n = x.numel() as i32;
        la.arg(&n);
        let op = ElemOp::SwooshL as i32;
        la.arg(&op);
        la.arg(&0.0f32);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }
    fn swoosh_r(&self, x: &Tensor) -> Result<Tensor, BackendError> {
        let shape = x.shape().to_vec();
        let mut s = self.take_pooled(x.numel())?;
        let f = self.function("elementwise_f32")?;
        let cfg = LaunchConfig::for_num_elems(x.numel() as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(x.as_cuda());
        la.arg(&mut s);
        let n = x.numel() as i32;
        la.arg(&n);
        let op = ElemOp::SwooshR as i32;
        la.arg(&op);
        la.arg(&0.0f32);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }
    // CUDA-кернел magnitude_sqrt_f32 переписан на построчную семантику
    // (см. kernels.cu), но PTX в репозитории собран из старой версии —
    // оверрайд снят до пересборки PTX на машине с nvcc: хостовая
    // реализация верна для любой раскладки, а тензор VAD мал (T×258).
    // Вернуть оверрайд после `cargo build --features cuda` с nvcc.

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
        let n = 4 * hidden;
        let mut h_new = self.take_pooled(hidden)?;
        let mut c_new = self.take_pooled(hidden)?;
        let f = self.function("lstm_cell_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (n as u32, 1, 1),
            shared_mem_bytes: (n * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(h.as_cuda());
        la.arg(c.as_cuda());
        la.arg(w_ih.as_cuda());
        la.arg(w_hh.as_cuda());
        la.arg(b_ih.as_cuda());
        la.arg(b_hh.as_cuda());
        la.arg(&mut h_new);
        la.arg(&mut c_new);
        let hi = hidden as i32;
        la.arg(&hi);
        unsafe { la.launch(cfg).map_err(map_err)? };
        let shape = vec![1, hidden];
        Ok((
            Tensor::from_cuda(self.wrap_pooled(h_new), shape.clone()),
            Tensor::from_cuda(self.wrap_pooled(c_new), shape),
        ))
    }

    fn bias_norm_zipformer(
        &self,
        x: &Tensor,
        bias: &Tensor,
        log_scale: f32,
    ) -> Result<Tensor, BackendError> {
        let shape = x.shape().to_vec();
        // (1, t, d) or (t, d) — one row per (t) slice.
        let (t, d) = if shape.len() == 3 {
            (shape[1], shape[2])
        } else if shape.len() == 2 {
            (shape[0], shape[1])
        } else {
            return Err(BackendError::Shape(format!(
                "bias_norm_zipformer: x shape {shape:?} must be 2D or 3D"
            )));
        };
        let n: usize = shape.iter().product();
        let mut s = self.take_pooled(n)?;
        let f = self.function("bias_norm_zipformer_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(bias.as_cuda());
        la.arg(&log_scale);
        la.arg(&mut s);
        let (ti, di) = (t as i32, d as i32);
        la.arg(&ti);
        la.arg(&di);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }
    fn silu_mul_fused(&self, x: &Tensor, y: &Tensor, ffn: usize) -> Result<(), BackendError> {
        let numel = y.numel();
        // Mirror of the CPU oracle's guard: the row-major kernel computes
        // row = i / ffn, col = i % ffn — ffn == 0 divides by zero and a
        // non-multiple numel would mis-slice the last row.
        if ffn == 0 || !numel.is_multiple_of(ffn) {
            return Err(BackendError::Shape(format!(
                "silu_mul_fused: ffn={ffn} does not divide y numel {numel}"
            )));
        }
        let n = numel as i32;
        let ffn_i = ffn as i32;
        let xd = x.as_cuda();
        let od = y.as_cuda();
        let f = self.function("silu_mul_fused_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(xd);
        la.arg(od);
        la.arg(&n);
        la.arg(&ffn_i);
        unsafe { la.launch(cfg).map_err(map_err)? };
        Ok(())
    }
    fn gelu_tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::GeluTanh, x, None, y, 0.0)
    }
    fn gelu_erf(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        self.elementwise(ElemOp::GeluErf, x, None, y, 0.0)
    }
    fn snake(&self, x: &Tensor, a: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        // Per-channel (Metal semantics): A (C,), X flattened (n·c).
        let c = a.numel() as i32;
        // Q21/R28 (mirror of the CPU reference): c == 0 divides by zero
        // (x.numel() / c — host and kernel); c not dividing x.numel() would
        // truncate the tail. (a == 0 is fine — the kernel treats it as the
        // sin²(ax)/a → 0 limit.)
        if c == 0 || !x.numel().is_multiple_of(c as usize) {
            return Err(BackendError::Shape(format!(
                "snake: channel count {c} does not divide x ({})",
                x.numel()
            )));
        }
        let n = (x.numel() / c as usize) as i32;
        let f = self.function("snake_f32")?;
        let cfg = LaunchConfig::for_num_elems((n * c) as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(a.as_cuda());
        la.arg(y.as_cuda());
        let __a1 = n;
        la.arg(&__a1);
        la.arg(&c);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn rmsnorm(&self, x: &Tensor, w: &Tensor, y: &Tensor, eps: f32) -> Result<(), BackendError> {
        // Contract: X (rows, cols) — 2D (callers flatten (B,T) into rows).
        let rows = x.shape()[0];
        let cols = x.shape()[1] as i32;
        let f = self.function("rmsnorm_v2_f32")?;
        // One 256-thread block per row — block-reduce over cols.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a2 = rows as i32;
        la.arg(&__a2);
        la.arg(&cols);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    fn layernorm(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        eps: f32,
    ) -> Result<(), BackendError> {
        // Contract: X (rows, cols) — 2D (callers flatten (B,T) into rows).
        let rows = x.shape()[0];
        let cols = x.shape()[1] as i32;
        let f = self.function("layernorm_f32")?;
        // One block per row — the kernel indexes rows via blockIdx.x.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a3 = rows as i32;
        la.arg(&__a3);
        la.arg(&cols);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Дождаться очереди устройства (inherent `CudaBackend::synchronize`).
    fn synchronize(&self) -> Result<(), BackendError> {
        CudaBackend::synchronize(self)
    }
    };
}
