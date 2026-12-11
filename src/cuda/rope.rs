//! RoPE (halved/interleaved/mrope) и нормы голов — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_rope {
    () => {

    fn rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
    ) -> Result<(), BackendError> {
        let (t, hd) = (x.shape()[0], x.shape()[1]);
        let n = t * hd;
        // F16: cos/sin indexed [ti·half + i] — short tables (past max_seq_len)
        // read OOB on the GPU; fail loudly like the CPU oracle.
        let half = rope_dim / 2;
        if cos.numel() < t * half || sin.numel() < t * half {
            return Err(BackendError::Shape(format!(
                "rope: cos/sin {} elements < t·half {} (t={t}, rope_dim={rope_dim})",
                cos.numel().min(sin.numel()),
                t * half
            )));
        }
        let f = self.function("rope_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(cos.as_cuda());
        la.arg(sin.as_cuda());
        la.arg(y.as_cuda());
        let __a51 = t as i32;
        la.arg(&__a51);
        let __a52 = hd as i32;
        la.arg(&__a52);
        let __a53 = rope_dim as i32;
        la.arg(&__a53);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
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
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let n = b * t * d;
        // F16: cos/sin indexed at absolute position (start + ti) — the table
        // must cover (start + t) positions.
        let half = rope_dim / 2;
        if cos.numel() < (start + t) * half || sin.numel() < (start + t) * half {
            return Err(BackendError::Shape(format!(
                "rope_interleaved: cos/sin {} < (start+t)·half {} (start={start}, t={t})",
                cos.numel().min(sin.numel()),
                (start + t) * half
            )));
        }
        let f = self.function("rope_interleaved_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(cos.as_cuda());
        la.arg(sin.as_cuda());
        la.arg(y.as_cuda());
        let __a54 = b as i32;
        la.arg(&__a54);
        let __a55 = t as i32;
        la.arg(&__a55);
        let __a56 = d as i32;
        la.arg(&__a56);
        let __a57 = rope_dim as i32;
        la.arg(&__a57);
        let __a58 = start as i32;
        la.arg(&__a58);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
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
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let hd = d / h;
        let n = b * t * d;
        let half = rope_dim / 2;
        if cos.numel() < t * half || sin.numel() < t * half {
            return Err(BackendError::Shape(format!(
                "rope_head: cos/sin {} elements < t·half {} (t={t}, rope_dim={rope_dim})",
                cos.numel().min(sin.numel()),
                t * half
            )));
        }
        let f = self.function("rope_head_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(cos.as_cuda());
        la.arg(sin.as_cuda());
        la.arg(y.as_cuda());
        let __a59 = b as i32;
        la.arg(&__a59);
        let __a60 = t as i32;
        la.arg(&__a60);
        let __a61 = h as i32;
        la.arg(&__a61);
        let __a62 = hd as i32;
        la.arg(&__a62);
        let __a63 = rope_dim as i32;
        la.arg(&__a63);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn rmsnorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        // Как CPU-эталон: X может быть 2D/3D (батч токенов) — нормируем по
        // последней оси, строки = все ведущие измерения. Раньше здесь брались
        // shape()[0]/shape()[1], и 3D-активации qwen35 ([1, T, nh*hd]) падали
        // «h=24 does not divide x dim T» на первом же forward 27B.
        let last = x.shape().len() - 1;
        let dim = x.shape()[last];
        if h == 0 || !dim.is_multiple_of(h) {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head: head count h={h} does not divide x dim {dim} (shape {:?})",
                x.shape()
            )));
        }
        let hd = dim / h;
        let rows = x.numel() / (h * hd);
        let f = self.function("rmsnorm_head_f32")?;
        // One block per (row, head) — kernel indexes via blockIdx.(x, y).
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, h as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a64 = rows as i32;
        la.arg(&__a64);
        let __a65 = h as i32;
        la.arg(&__a65);
        let __a66 = hd as i32;
        la.arg(&__a66);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    // N (iter-10): GPU implementations of rope/rmsnorm_head_rope — the trait
    // defaults ran to_cpu_f32 → host sin/cos → from_cpu_f32 (2 full device
    // syncs × 2 per layer per decode token = 72 syncs/token for 36 layers,
    // the loop's dominant host cost). The kernels compute theta/cos/sin
    // inline with the EXACT CPU-reference semantics (halves pairing, e-
    // section skip, per-token 4D positions).

    fn rope_standard(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        yarn: Option<&crate::rope::RopeYarn>,
    ) -> Result<Tensor, BackendError> {
        // YaRN в CUDA-кернеле — Ф9; честная ошибка вместо молчаливого игнора
        if let Some(y) = yarn
            && !y.is_identity()
        {
            return Err(BackendError::Shape(
                "rope_standard: YaRN/линейное скалирование в CUDA ещё не реализовано (Ф9)".into(),
            ));
        }
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if d % hd != 0 || !hd.is_multiple_of(2) || hd == 0 {
            return Err(BackendError::Shape(format!(
                "rope_standard: hd={hd} does not divide d={d} (and must be even)"
            )));
        }
        let y = self.zeros(vec![1, tq, d])?;
        let n = tq * (d / hd) * (hd / 2);
        let f = self.function("rope_std_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let (tq, d, hd, pos) = (tq as i32, d as i32, hd as i32, pos as i32);
        la.arg(&tq);
        la.arg(&d);
        la.arg(&hd);
        la.arg(&pos);
        la.arg(&theta);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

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
        // YaRN в CUDA-кернеле — Ф9; честная ошибка вместо молчаливого игнора
        if let Some(y) = yarn
            && !y.is_identity()
        {
            return Err(BackendError::Shape(
                "rmsnorm_head_rope: YaRN/линейное скалирование в CUDA ещё не реализовано (Ф9)"
                    .into(),
            ));
        }
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if h == 0 || d != h * hd || !hd.is_multiple_of(2) {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head_rope: h={h}, hd={hd} vs d={d}"
            )));
        }
        let y = self.zeros(vec![1, tq, d])?;
        let n = tq * h * (hd / 2);
        let f = self.function("rmsnorm_head_rope_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let (tq, h, hd, pos) = (tq as i32, h as i32, hd as i32, pos as i32);
        la.arg(&tq);
        la.arg(&h);
        la.arg(&hd);
        la.arg(&eps);
        la.arg(&pos);
        la.arg(&theta);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn rope_mrope_text(
        &self,
        x: &Tensor,
        pos: usize,
        hd: usize,
        theta: f32,
        sections: [usize; 4],
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if d % hd != 0 || !hd.is_multiple_of(2) || hd == 0 {
            return Err(BackendError::Shape(format!(
                "rope_mrope_text: hd={hd} does not divide d={d}"
            )));
        }
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let y = self.zeros(vec![1, tq, d])?;
        let n = tq * (d / hd) * (hd / 2);
        let f = self.function("rope_mrope_text_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let (tq, d, hd, pos) = (tq as i32, d as i32, hd as i32, pos as i32);
        let (s0, s1, s2) = (sections[0] as i32, sections[1] as i32, sections[2] as i32);
        let sd = sect_dims as i32;
        la.arg(&tq);
        la.arg(&d);
        la.arg(&hd);
        la.arg(&pos);
        la.arg(&theta);
        la.arg(&s0);
        la.arg(&s1);
        la.arg(&s2);
        la.arg(&sd);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    /// IMROPE текста с частичной ротацией (n_rot из hd): раньше шёл
    /// CPU-дефолтом через хост — в пакетном шаге это 4 синхронизации на
    /// слой и на строку (замер: 10 мс на слой при B=2 против 0.1 у attn).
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
        if hd == 0 || n_rot == 0 || !n_rot.is_multiple_of(2) || n_rot > hd || d % hd != 0 {
            return Err(BackendError::Shape(format!(
                "rope_imrope_text: hd={hd} n_rot={n_rot} d={d}"
            )));
        }
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let y = self.zeros(vec![1, tq, d])?;
        let f = self.function("rope_imrope_text_f32")?;
        let cfg = LaunchConfig::for_num_elems((tq * d) as u32);
        let (tq32, d32, hd32, nr32, pos32) =
            (tq as i32, d as i32, hd as i32, n_rot as i32, pos as i32);
        let (s0, s1, s2) = (sections[0] as i32, sections[1] as i32, sections[2] as i32);
        let sd = sect_dims as i32;
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&tq32);
        la.arg(&d32);
        la.arg(&hd32);
        la.arg(&nr32);
        la.arg(&pos32);
        la.arg(&theta);
        la.arg(&s0);
        la.arg(&s1);
        la.arg(&s2);
        la.arg(&sd);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn rope_mrope(
        &self,
        x: &Tensor,
        pos4d: &[u32],
        hd: usize,
        theta: f32,
        sections: [usize; 4],
    ) -> Result<Tensor, BackendError> {
        let (tq, d) = (x.shape()[1], x.shape()[2]);
        if pos4d.len() != tq * 4 {
            return Err(BackendError::Shape(format!(
                "rope_mrope: pos4d {} != tq·4 {}",
                pos4d.len(),
                tq * 4
            )));
        }
        if d % hd != 0 || !hd.is_multiple_of(2) || hd == 0 {
            return Err(BackendError::Shape(format!(
                "rope_mrope: hd={hd} does not divide d={d}"
            )));
        }
        let sect_dims = sections.iter().sum::<usize>().max(1);
        let y = self.zeros(vec![1, tq, d])?;
        // Positions as f32 (exact below 2^24) — avoids a u32 buffer type.
        let pos_f32: Vec<f32> = pos4d.iter().map(|&v| v as f32).collect();
        let pos_gpu = self.from_cpu_f32(&pos_f32, vec![tq * 4])?;
        let n = tq * (d / hd) * (hd / 2);
        let f = self.function("rope_mrope_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(pos_gpu.as_cuda());
        la.arg(y.as_cuda());
        let (tq, d, hd) = (tq as i32, d as i32, hd as i32);
        let (s0, s1, s2) = (sections[0] as i32, sections[1] as i32, sections[2] as i32);
        let sd = sect_dims as i32;
        la.arg(&tq);
        la.arg(&d);
        la.arg(&hd);
        la.arg(&theta);
        la.arg(&s0);
        la.arg(&s1);
        la.arg(&s2);
        la.arg(&sd);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }
    };
}
