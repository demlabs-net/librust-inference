//! top-k с пенальти (TTS) — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_topk {
    () => {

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
        // N (iter-10): the full penalty pipeline + softmax denominator + top-k
        // run on the GPU (hist_counts_u32 + tts_topk_penalized_f32 +
        // tts_topk_merge_f32); only k candidates and the denominator come
        // back. The old path downloaded the whole vocab row and did 4 host
        // passes per token (the TTS sampler's dominant cost).
        let v = logits.shape()[logits.shape().len() - 1];
        let kk = k.clamp(1, 32);
        if v == 0 {
            return Err(BackendError::Shape(
                "penalized_topk: empty logits row".into(),
            ));
        }
        let h = history.len();
        // History + histogram counts (u32).
        let mut hist_g: Option<cudarc::driver::CudaSlice<u32>> = None;
        if h > 0 {
            let mut hg = unsafe { self.stream.alloc::<u32>(h) }.map_err(map_err)?;
            self.stream.memcpy_htod(history, &mut hg).map_err(map_err)?;
            hist_g = Some(hg);
        }
        let mut counts = unsafe { self.stream.alloc::<u32>(v) }.map_err(map_err)?;
        self.stream.memset_zeros(&mut counts).map_err(map_err)?;
        if let Some(hg) = &hist_g {
            let f = self.function("hist_counts_u32")?;
            let cfg = LaunchConfig::for_num_elems(h as u32);
            let mut la = self.launcher(&f);
            la.arg(hg);
            la.arg(&counts);
            let hi = h as i32;
            la.arg(&hi);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        }
        // Scratch: per-thread heaps (256 × kk), max, sum.
        let mut heap_val = unsafe { self.stream.alloc::<f32>(256 * kk) }.map_err(map_err)?;
        let mut heap_idx = unsafe { self.stream.alloc::<u32>(256 * kk) }.map_err(map_err)?;
        let mut out_max = unsafe { self.stream.alloc::<f32>(1) }.map_err(map_err)?;
        let mut out_sum = unsafe { self.stream.alloc::<f32>(1) }.map_err(map_err)?;
        {
            let f = self.function("tts_topk_penalized_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let mut la = self.launcher(&f);
            la.arg(logits.as_cuda());
            la.arg(bias.as_cuda());
            la.arg(&counts);
            // The kernel only dereferences the history pointer when
            // ras_penalty applies AND h >= 2; pass a dummy when empty.
            let empty_hist: cudarc::driver::CudaSlice<u32> =
                unsafe { self.stream.alloc::<u32>(1) }.map_err(map_err)?;
            la.arg(hist_g.as_ref().unwrap_or(&empty_hist));
            let (vi, ki) = (v as i32, kk as i32);
            let hi = h as i32;
            let rw = ras_window as i32;
            la.arg(&hi);
            la.arg(&vi);
            la.arg(&ki);
            la.arg(&rep_penalty);
            la.arg(&ras_penalty);
            la.arg(&rw);
            la.arg(&temperature);
            la.arg(&mut heap_val);
            la.arg(&mut heap_idx);
            la.arg(&mut out_max);
            la.arg(&mut out_sum);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
        }
        {
            let f = self.function("tts_topk_merge_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let n = 256 * kk;
            let mut topk_val = unsafe { self.stream.alloc::<f32>(kk) }.map_err(map_err)?;
            let mut topk_idx = unsafe { self.stream.alloc::<u32>(kk) }.map_err(map_err)?;
            let mut la = self.launcher(&f);
            la.arg(&heap_val);
            la.arg(&heap_idx);
            let ni = n as i32;
            la.arg(&ni);
            let ki = kk as i32;
            la.arg(&ki);
            la.arg(&mut topk_val);
            la.arg(&mut topk_idx);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            let vals = self.stream.clone_dtoh(&topk_val).map_err(map_err)?;
            let idxs = self.stream.clone_dtoh(&topk_idx).map_err(map_err)?;
            let max = self.stream.clone_dtoh(&out_max).map_err(map_err)?[0];
            let sum = self.stream.clone_dtoh(&out_sum).map_err(map_err)?[0];
            let mut out: Vec<(u32, f32)> = Vec::with_capacity(kk);
            if !sum.is_finite() || sum <= 0.0 {
                let p = 1.0 / v as f32;
                for i in 0..kk.min(v) {
                    out.push((i as u32, p));
                }
                return Ok(out);
            }
            for i in 0..kk {
                let p = ((vals[i] - max).exp() / sum).max(0.0);
                out.push((idxs[i], p));
            }
            Ok(out)
        }
    }
    };
}
