//! срезы и softmax — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_slicing {
    () => {

    fn slice_last(&self, x: &Tensor, y: &Tensor, off: usize) -> Result<(), BackendError> {
        // Contract: X (rows, D) → Y (rows, d0) — 2D, like Metal/CPU (callers
        // flatten (B,T) into rows via view).
        let rows = x.shape()[0];
        let d = x.shape()[1];
        let d0 = y.shape()[1];
        // Mirror of the CPU oracle's guard: off + d0 past D (or a mismatched
        // y) would read/write OOB device memory — the GPU has no panic to
        // catch it.
        if off + d0 > d || y.shape() != [rows, d0] {
            return Err(BackendError::Shape(format!(
                "slice_last: x {:?} y {:?} off {off}",
                x.shape(),
                y.shape()
            )));
        }
        let n = rows * d0;
        let f = self.function("slice_last_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a41 = rows as i32;
        la.arg(&__a41);
        let __a42 = d as i32;
        la.arg(&__a42);
        let __a43 = d0 as i32;
        la.arg(&__a43);
        let __a44 = off as i32;
        la.arg(&__a44);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn slice_time(&self, x: &Tensor, y: &Tensor, u: usize) -> Result<(), BackendError> {
        let (b, t, c) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        // Mirror of the CPU oracle's guards (Q22): u > t underflows
        // `t - u` (wrap in release, panic in debug), and a mismatched
        // output shape would read/write past the buffers.
        if u > t {
            return Err(BackendError::Shape(format!("slice_time: u={u} > t={t}")));
        }
        if y.shape() != [b, t - u, c] {
            return Err(BackendError::Shape(
                "slice_time: output shape mismatch".into(),
            ));
        }
        let keep = t - u;
        let n = b * keep * c;
        let f = self.function("slice_time_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a45 = b as i32;
        la.arg(&__a45);
        let __a46 = t as i32;
        la.arg(&__a46);
        let __a47 = keep as i32;
        la.arg(&__a47);
        let __a48 = c as i32;
        la.arg(&__a48);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn softmax_last_dim(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let rows = x.shape()[0];
        let cols = x.shape()[1] as i32;
        let f = self.function("softmax_last_dim_f32")?;
        // One block per row — the kernel indexes rows via blockIdx.x.
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a49 = rows as i32;
        la.arg(&__a49);
        la.arg(&cols);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    };
}
