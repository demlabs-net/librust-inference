//! gather строк таблицы (f32/bf16/f16 и упакованной) — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_embedding {
    () => {

    fn embedding(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let n = idx.len();
        let d = table.shape()[1] as i32;
        // The CPU oracle rejects out-of-range indices (Err); the GPU kernels
        // read table[idx·d .. ] — guard BEFORE launch so a bad codebook/token
        // index cannot silently read OOB memory.
        let rows = table.shape()[0];
        if let Some(&bad) = idx.iter().find(|&&i| i as usize >= rows) {
            return Err(BackendError::Shape(format!(
                "embedding: index {bad} >= rows {rows}"
            )));
        }
        let idx_dev = self.stream.clone_htod(idx).map_err(map_err)?;
        let cfg = LaunchConfig::for_num_elems((n * d as usize) as u32);
        let n32 = n as i32;
        macro_rules! launch_embedding {
            ($fname:literal, $table:expr) => {{
                let f = self.function($fname)?;
                let mut la = self.launcher(&f);
                la.arg(&idx_dev);
                la.arg($table);
                la.arg(y.as_cuda());
                la.arg(&n32);
                la.arg(&d);
                unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
            }};
        }
        // Half-precision tables (TTS embeddings): the dedicated kernels
        // convert to f32 on read — the output tensor stays f32.
        match &table.inner {
            crate::backend::TensorInner::CudaBF16(t) => launch_embedding!("embedding_bf16", t),
            crate::backend::TensorInner::CudaF16(t) => launch_embedding!("embedding_f16", t),
            _ => launch_embedding!("embedding_f32", table.as_cuda()),
        }
    }

    /// Gather строк КВАНТОВАННОЙ таблицы: упакованные строки деквантуются
    /// ядром `embedding_q_f32` (row-major, fmt — код `deq_elem`). Таблица
    /// обязана быть загружена через `from_quantized_rowmajor` — у kb-major
    /// раскладки построчный доступ неверен. Для f32/bf16/f16 — обычный
    /// `embedding`.
    fn embedding_quant(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let Some(packed) = table.as_cuda_generic_packed() else {
            return self.embedding(idx, table, y);
        };
        if packed.fmt == 18 {
            return Err(BackendError::UnsupportedFormat(
                "embedding_quant: fmt 18 (nvfp4_rg16) — плоскостной gather не реализован".into(),
            ));
        }
        let rows = table.shape()[0];
        if let Some(&bad) = idx.iter().find(|&&i| i as usize >= rows) {
            return Err(BackendError::Shape(format!(
                "embedding_quant: index {bad} >= rows {rows}"
            )));
        }
        let n = idx.len();
        let d = *y.shape().last().unwrap_or(&0);
        if y.shape().first().copied().unwrap_or(0) != n {
            return Err(BackendError::Shape(format!(
                "embedding_quant: y {:?} для {n} токенов",
                y.shape()
            )));
        }
        let idx_dev = self.stream.clone_htod(idx).map_err(map_err)?;
        let f = self.function("embedding_q_f32")?;
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (n32, d32) = (n as i32, d as i32);
        let (fmt32, rb32) = (packed.fmt as i32, packed.row_bytes as i32);
        let mut la = self.launcher(&f);
        la.arg(&idx_dev);
        la.arg(&packed.data);
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&d32);
        la.arg(&fmt32);
        la.arg(&rb32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Gather строк таблицы FP8 E4M3 (fmt=19): деквант на чтении.
    fn embedding_f8(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let Some(p) = table.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "embedding_f8: таблица не в packed-представлении".into(),
            ));
        };
        if p.fmt != 19 {
            return Err(BackendError::UnsupportedFormat(format!(
                "embedding_f8: fmt {} вместо 19 (f8e4m3)",
                p.fmt
            )));
        }
        let d = table.shape()[1];
        let n = idx.len();
        if let Some(&bad) = idx.iter().find(|&&i| i as usize >= table.shape()[0]) {
            return Err(BackendError::Shape(format!(
                "embedding_f8: index {bad} >= rows {}",
                table.shape()[0]
            )));
        }
        let idx_dev = self.stream.clone_htod(idx).map_err(map_err)?;
        let f = self.function("embedding_f8e4m3_f32")?;
        let cfg = LaunchConfig::for_num_elems((n * d) as u32);
        let (n32, d32) = (n as i32, d as i32);
        let mut la = self.launcher(&f);
        la.arg(&idx_dev);
        la.arg(&p.data);
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&d32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }
    };
}
