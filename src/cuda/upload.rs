//! загрузка весов/активаций и выгрузка тензоров — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_upload {
    () => {

    /// Аллокация без возврата в пул (крупные/редкие чанки QSA: пул по точному
    /// размеру накопил бы тысячи уникальных размеров при длинном декоде).
    fn zeros_clean(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let slice = self
            .stream
            .alloc_zeros::<f32>(n)
            .map_err(|e| BackendError::Kernel(format!("zeros_clean: {e}")))?;
        let buf = Arc::new(CudaBuffer {
            slice: Some(slice),
            pool: None,
        });
        Ok(Tensor::from_cuda(buf, shape))
    }

    fn zeros(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let mut s = self.take_pooled(n)?;
        self.stream.memset_zeros(&mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }

    fn empty(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let s = self.take_pooled_uninit(n)?;
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }

    fn empty_bf16_rows(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        self.empty_bf16_rows_impl(shape)
    }

    fn empty_f16_rows(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        self.empty_f16_rows_impl(shape)
    }

    fn from_cpu_f32(&self, data: &[f32], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_f32: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        let mut s = self.take_pooled_uninit(n)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda(self.wrap_pooled(s), shape))
    }

    /// N (iter-10): GGUF Q6_K/Q4_K tensors now upload PACKED (kb-major, one
    /// host-side block transpose — no dequant) and run through the fused
    /// dequant-in-kernel GEMMs instead of the trait default (dequant→f32:
    /// 32 B/weight VRAM and DRAM traffic vs 6.56/4.5 bits — ~5-7x). Q4_0 and
    /// Q8_0 keep the f32 path (the speech-dialect pairing / scale-format
    /// mismatches would silently misdecode; documented).
    fn from_quantized(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        let blk_bytes = match format {
            // IQ-форматы: экспертный gemv Inkling читает байты напрямую
            // (деквант в ядре), в f32 не разворачиваются.
            crate::dtype::WeightFormat::Iq3S | crate::dtype::WeightFormat::Iq4Nl => {
                let bytes: Vec<u8> = data.to_vec();
                let slice = self
                    .stream
                    .clone_htod(&bytes)
                    .map_err(|e| BackendError::Kernel(format!("from_quantized IQ: {e}")))?;
                return Ok(if matches!(format, crate::dtype::WeightFormat::Iq3S) {
                    Tensor::from_cuda_iq3s(slice, shape)
                } else {
                    Tensor::from_cuda_iq4nl(slice, shape)
                });
            }
            // Универсальный упакованный путь: любой 3/4/5/6-битный формат с
            // кодом `deq_elem` грузится БАЙТАМИ (не в f32: 32 бита/вес вместо
            // 3–4). Специализированные ниже (Q4_K/Q6_K/Q8_0/IQ3_S/IQ4_NL)
            // остаются на своих быстрых ядрах.
            f if f.quant_fmt_code().is_some()
                && !matches!(
                    f,
                    crate::dtype::WeightFormat::Plain(_)
                        | crate::dtype::WeightFormat::Q8_0
                        | crate::dtype::WeightFormat::Iq3S
                        | crate::dtype::WeightFormat::Iq4Nl
                        | crate::dtype::WeightFormat::Q4_K
                        | crate::dtype::WeightFormat::Q6_K
                ) =>
            {
                let fmt = f.quant_fmt_code().expect("checked above");
                let cols: usize = shape[1..].iter().product();
                let row_bytes = f.row_bytes(cols);
                let rows = shape[0];
                if data.len() != rows * row_bytes {
                    return Err(BackendError::Shape(format!(
                        "from_quantized {f:?}: {} байт для {rows}×{cols} (ждали {})",
                        data.len(),
                        rows * row_bytes
                    )));
                }
                let bytes: Vec<u8> = data.to_vec();
                let slice = self
                    .stream
                    .clone_htod(&bytes)
                    .map_err(|e| BackendError::Kernel(format!("from_quantized packed: {e}")))?;
                return Ok(Tensor::from_cuda_packed(slice, fmt, row_bytes, shape));
            }
            crate::dtype::WeightFormat::Q6_K => 210usize,
            crate::dtype::WeightFormat::Q4_K => 144usize,
            // GGUF Q8_0: 34 Б/32 (f16 scale + коды) → int8-ядро (коды + f32
            // scale). Раньше падал в f32-fallback: 4 байта/вес ломали
            // загрузку 27B Q4_K_M (7.2 ГБ Q8_0 → 28.6 ГБ VRAM, CUDA OOM).
            crate::dtype::WeightFormat::Q8_0 => {
                // 2D GEMM-веса: kb-major раскладка int8-ядра.
                if shape.len() == 2 {
                    let (rows, cols) = (shape[0], shape[1]);
                    if let Some((codes, scales)) = crate::weights_map::q8_0_to_i8(data, rows, cols)
                    {
                        return self.from_cpu_i8(&codes, &scales, shape);
                    }
                }
                let tmp = crate::weights_map::WeightTensor {
                    name: "q".into(),
                    shape: shape.iter().map(|&d| d as u64).collect(),
                    format,
                    offset: 0,
                    data,
                };
                let f = crate::weights_map::dequant_f32(&tmp);
                return self.from_cpu_f32(&f, shape);
            }
            _ => {
                // Fall back to the reference path (dequant → f32).
                let tmp = crate::weights_map::WeightTensor {
                    name: "q".into(),
                    shape: shape.iter().map(|&d| d as u64).collect(),
                    format,
                    offset: 0,
                    data,
                };
                if matches!(
                    format,
                    crate::dtype::WeightFormat::Int4 | crate::dtype::WeightFormat::Nf4
                ) {
                    return Err(BackendError::UnsupportedFormat(format!(
                        "from_quantized: {format:?} dequant not implemented"
                    )));
                }
                let f = crate::weights_map::dequant_f32(&tmp);
                return self.from_cpu_f32(&f, shape);
            }
        };
        // 2D GEMM weights (incl. fused qkv/w13 — the concatenated sub-tensors
        // are row-major over the fused rows, so a single transpose holds).
        if shape.len() != 2 {
            return Err(BackendError::Shape(format!(
                "from_quantized packed: shape {shape:?} must be 2D"
            )));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if cols % 256 != 0 {
            // Not super-block aligned — dequant fallback.
            let tmp = crate::weights_map::WeightTensor {
                name: "q".into(),
                shape: shape.iter().map(|&d| d as u64).collect(),
                format,
                offset: 0,
                data,
            };
            let f = crate::weights_map::dequant_f32(&tmp);
            return self.from_cpu_f32(&f, shape);
        }
        let nsuper = cols / 256;
        let expect = rows * nsuper * blk_bytes;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_quantized: {} bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        // GGUF row-major super-blocks (r·nsuper + kb) → kb-major
        // (kb·rows + r) — the packed kernels' layout.
        let mut kb_major = vec![0u8; data.len()];
        for r in 0..rows {
            for kb in 0..nsuper {
                let src = (r * nsuper + kb) * blk_bytes;
                let dst = (kb * rows + r) * blk_bytes;
                kb_major[dst..dst + blk_bytes].copy_from_slice(&data[src..src + blk_bytes]);
            }
        }
        match format {
            crate::dtype::WeightFormat::Q6_K => self.from_cpu_q6k(&kb_major, shape),
            crate::dtype::WeightFormat::Q4_K => self.from_cpu_q4kc(&kb_major, shape),
            _ => unreachable!(),
        }
    }

    /// Квантованный тензор СЫРЫМИ row-major байтами (`CudaPacked`).
    ///
    /// Нужен там, где строки читаются по одной: gather эмбеддингов
    /// (`embedding_quant`). Обычный `from_quantized` для Q4_K/Q6_K/Q8_0
    /// перекладывает суперблоки в kb-major под GEMM — построчный доступ
    /// после этого неверен.
    /// FP8 E4M3 сырыми байтами: CudaPacked с fmt=19 и row_bytes=cols.
    fn from_cpu_f8e4m3(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        if shape.len() != 2 {
            return Err(BackendError::Shape(format!(
                "from_cpu_f8e4m3: форма {shape:?} не [rows, cols]"
            )));
        }
        let cols = shape[1];
        if data.len() != shape[0] * cols {
            return Err(BackendError::Shape(format!(
                "from_cpu_f8e4m3: {} байт для {:?}",
                data.len(),
                shape
            )));
        }
        let slice = self
            .stream
            .clone_htod(data)
            .map_err(|e| BackendError::Kernel(format!("from_cpu_f8e4m3: {e}")))?;
        Ok(Tensor::from_cuda_packed(slice, 19, cols, shape))
    }

    /// Выделить packed-буфер без хост-данных (для пошаговой заливки PLE).
    fn alloc_packed(
        &self,
        shape: Vec<usize>,
        fmt: u32,
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        if shape.is_empty() {
            return Err(BackendError::Shape("alloc_packed: пустая форма".into()));
        }
        let cols: usize = shape[1..].iter().product();
        let len = shape[0]
            .checked_mul(row_bytes)
            .ok_or_else(|| BackendError::Shape("alloc_packed: overflow".into()))?;
        let _ = cols;
        let slice = unsafe { self.stream.alloc::<u8>(len) }
            .map_err(|e| BackendError::Kernel(format!("alloc_packed: {e}")))?;
        Ok(Tensor::from_cuda_packed(slice, fmt, row_bytes, shape))
    }

    /// H2D-копия сырых байтов в packed-тензор по байтовому смещению.
    fn copy_bytes_into(
        &self,
        dst: &Tensor,
        byte_offset: usize,
        data: &[u8],
    ) -> Result<(), BackendError> {
        let crate::backend::TensorInner::CudaPacked(p) = &dst.inner else {
            return Err(BackendError::UnsupportedFormat(
                "copy_bytes_into: тензор не CudaPacked".into(),
            ));
        };
        if byte_offset + data.len() > p.data.len() {
            return Err(BackendError::Shape(format!(
                "copy_bytes_into: [{}..{}) за буфером {} Б",
                byte_offset,
                byte_offset + data.len(),
                p.data.len()
            )));
        }
        // Сырой H2D по указателю буфера (без &mut на CudaSlice).
        use cudarc::driver::DevicePtr;
        let (base, _sync) = p.data.device_ptr(&self.stream);
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                base + byte_offset as u64,
                data,
                self.stream.cu_stream(),
            )
        }
        .map_err(map_err)?;
        Ok(())
    }

    /// D2D-копия диапазона f32 (copy_into_f32 с CudaView-источником).
    fn copy_range(
        &self,
        src: &Tensor,
        src_off: usize,
        dst: &Tensor,
        dst_off: usize,
        n: usize,
    ) -> Result<(), BackendError> {
        if src_off + n > src.numel() || dst_off + n > dst.numel() {
            return Err(BackendError::Shape(format!(
                "copy_range: [{src_off}..+{n}) / [{dst_off}..+{n}) вне {:?}/{:?}",
                src.shape(),
                dst.shape()
            )));
        }
        if n == 0 {
            return Ok(());
        }
        if n > i32::MAX as usize {
            return Err(BackendError::Shape("copy_range: n > i32::MAX".into()));
        }
        let src_slice = src.as_cuda();
        let view = src_slice.slice(src_off..src_off + n);
        let f = self.function("copy_into_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let (off32, n32) = (dst_off as i32, n as i32);
        let mut la = self.launcher(&f);
        la.arg(&view);
        la.arg(dst.as_cuda());
        la.arg(&off32);
        la.arg(&n32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn from_quantized_rowmajor(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        let fmt = match format {
            crate::dtype::WeightFormat::Plain(_) => {
                return self.from_quantized(data, shape, format);
            }
            crate::dtype::WeightFormat::Nvfp4Rg16 => {
                // У формата ДВЕ плоскости в строке: gather по строкам — своё
                // ядро (появится с MoE-путём), в общий deq_elem он не влезает.
                return Err(BackendError::UnsupportedFormat(
                    "from_quantized_rowmajor: nvfp4_rg16 — плоскостной формат, нужен отдельный gather"
                        .into(),
                ));
            }
            f => f.quant_fmt_code().ok_or_else(|| {
                BackendError::UnsupportedFormat(format!(
                    "from_quantized_rowmajor: {f:?} без кода deq_elem"
                ))
            })?,
        };
        if shape.len() < 2 {
            return Err(BackendError::Shape(format!(
                "from_quantized_rowmajor: форма {shape:?} не матрица"
            )));
        }
        let cols: usize = shape[1..].iter().product();
        let row_bytes = format.row_bytes(cols);
        let rows: usize = shape[0];
        if data.len() != rows * row_bytes {
            return Err(BackendError::Shape(format!(
                "from_quantized_rowmajor {format:?}: {} байт для {rows}×{cols} (ждали {})",
                data.len(),
                rows * row_bytes
            )));
        }
        let slice = self
            .stream
            .clone_htod(data)
            .map_err(|e| BackendError::Kernel(format!("from_quantized_rowmajor: {e}")))?;
        Ok(Tensor::from_cuda_packed(slice, fmt, row_bytes, shape))
    }

    fn from_cpu_f16(&self, data: &[half::f16], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_f16: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        // Half WEIGHTS are stored kb-major — block (kb, col) = 32 contiguous
        // halves at (kb·rows + col)·32, the same packing as the int8 path:
        // 4 neighbouring columns share one 128 B L1 line per k-block, while
        // row-major pulls a separate line per column (measured 30-50% DRAM/
        // L2 efficiency on the big lmh/w12 forms vs 85%+ kb-major).
        // Non-2D tensors and k%32!=0 shapes (biases, non-GEMM uses) stay
        // raw row-major — consumers must agree on the layout.
        let packed: std::borrow::Cow<[half::f16]> =
            if shape.len() == 2 && n > 0 && shape[1].is_multiple_of(32) {
                let (rows, per) = (shape[0], shape[1]);
                let nblk = per / 32;
                let mut p = vec![half::f16::default(); n];
                for r in 0..rows {
                    for b in 0..nblk {
                        for j in 0..32 {
                            p[(b * rows + r) * 32 + j] = data[r * per + b * 32 + j];
                        }
                    }
                }
                std::borrow::Cow::Owned(p)
            } else {
                std::borrow::Cow::Borrowed(data)
            };
        let mut s = unsafe { self.stream.alloc::<half::f16>(n) }.map_err(map_err)?;
        self.stream
            .memcpy_htod(packed.as_ref(), &mut s)
            .map_err(map_err)?;
        Ok(Tensor::from_cuda_f16(s, shape))
    }

    fn from_cpu_f16_rows(
        &self,
        data: &[half::f16],
        shape: Vec<usize>,
    ) -> Result<Option<Tensor>, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_f16_rows: {} элементов для формы {shape:?}",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<half::f16>(n) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Some(Tensor::from_cuda_f16(s, shape)))
    }

    fn from_cpu_bf16_rows(
        &self,
        data: &[half::bf16],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_bf16_rows: {} элементов для формы {shape:?}",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<half::bf16>(n) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_bf16_rows(s, shape))
    }

    fn from_cpu_bf16(
        &self,
        data: &[half::bf16],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_bf16: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        let packed: std::borrow::Cow<[half::bf16]> =
            if shape.len() == 2 && n > 0 && shape[1].is_multiple_of(32) {
                let (rows, per) = (shape[0], shape[1]);
                let nblk = per / 32;
                let mut p = vec![half::bf16::default(); n];
                for r in 0..rows {
                    for b in 0..nblk {
                        for j in 0..32 {
                            p[(b * rows + r) * 32 + j] = data[r * per + b * 32 + j];
                        }
                    }
                }
                std::borrow::Cow::Owned(p)
            } else {
                std::borrow::Cow::Borrowed(data)
            };
        let mut s = unsafe { self.stream.alloc::<half::bf16>(n) }.map_err(map_err)?;
        self.stream
            .memcpy_htod(packed.as_ref(), &mut s)
            .map_err(map_err)?;
        Ok(Tensor::from_cuda_bf16(s, shape))
    }

    fn from_cpu_packed(
        &self,
        data: &[u8],
        fmt: u32,
        row_bytes: usize,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let rows = shape[0];
        let cols: usize = shape[1..].iter().product();
        if row_bytes == 0 || cols == 0 {
            return Err(BackendError::Shape(format!(
                "from_cpu_packed: shape {shape:?}, row_bytes {row_bytes}"
            )));
        }
        let expect = rows * row_bytes;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_packed: {} байт для {rows} строк по {row_bytes} (ждали {expect})",
                data.len()
            )));
        }
        let bytes: Vec<u8> = data.to_vec();
        let slice = self
            .stream
            .clone_htod(&bytes)
            .map_err(|e| BackendError::Kernel(format!("from_cpu_packed: {e}")))?;
        Ok(Tensor::from_cuda_packed(slice, fmt, row_bytes, shape))
    }

    fn from_cpu_i8(
        &self,
        data: &[i8],
        scale: &[f32],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8: {} elements for shape {shape:?}",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<i8>(n) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        let mut sc = unsafe { self.stream.alloc::<f32>(scale.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(scale, &mut sc).map_err(map_err)?;
        Ok(Tensor::from_cuda_i8(s, sc, shape))
    }

    fn from_cpu_i8_row(
        &self,
        data: &[i8],
        scale: &[f32],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        if shape.len() != 2 {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_row: нужна 2-D форма, дано {shape:?}"
            )));
        }
        let (rows, per) = (shape[0], shape[1]);
        if rows == 0 || per == 0 || data.len() != rows * per || scale.len() != rows {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_row: data {} scale {} для shape {shape:?}",
                data.len(),
                scale.len()
            )));
        }
        let n = rows * per;
        let mut s = unsafe { self.stream.alloc::<i8>(n) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        let mut sc = unsafe { self.stream.alloc::<f32>(rows) }.map_err(map_err)?;
        self.stream.memcpy_htod(scale, &mut sc).map_err(map_err)?;
        Ok(Tensor::from_cuda_i8_row(s, sc, shape))
    }

    fn from_cpu_i8_rows(
        &self,
        data: &[i8],
        scale: &[f32],
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        if shape.len() != 2 {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_rows: нужна 2-D форма, дано {shape:?}"
            )));
        }
        let (rows, per) = (shape[0], shape[1]);
        if rows == 0 || per == 0 || !per.is_multiple_of(32) {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_rows: k={per} не кратно 32 (shape {shape:?})"
            )));
        }
        let nblk = per / 32;
        let n = rows * per;
        if data.len() != n || scale.len() != rows * nblk {
            return Err(BackendError::Shape(format!(
                "from_cpu_i8_rows: data {} scale {} для shape {shape:?}",
                data.len(),
                scale.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<i8>(n) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        let mut sc = unsafe { self.stream.alloc::<f32>(scale.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(scale, &mut sc).map_err(map_err)?;
        Ok(Tensor::from_cuda_i8_rows(s, sc, nblk, shape))
    }

    fn from_cpu_q6k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q6k: per-dim {per} not a multiple of 256 (Q6_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 210;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q6k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q6k(s, shape))
    }

    fn from_cpu_q4k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(32) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4k: per-dim {per} not a multiple of 32 (Q4_0 blocks)"
            )));
        }
        let expect = shape[0] * (per / 32) * 18;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q4k(s, shape))
    }

    fn from_cpu_q4kc(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4kc: per-dim {per} not a multiple of 256 (Q4_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 144;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q4kc: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q4kc(s, shape))
    }

    fn from_cpu_q5k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q5k: per-dim {per} not a multiple of 256 (Q5_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 176;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q5k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q5k(s, shape))
    }

    fn from_cpu_q3k(&self, data: &[u8], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let per: usize = shape[1..].iter().product();
        if !per.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "from_cpu_q3k: per-dim {per} not a multiple of 256 (Q3_K super-blocks)"
            )));
        }
        let expect = shape[0] * (per / 256) * 110;
        if data.len() != expect {
            return Err(BackendError::Shape(format!(
                "from_cpu_q3k: {} packed bytes for shape {shape:?} (expected {expect})",
                data.len()
            )));
        }
        let mut s = unsafe { self.stream.alloc::<u8>(data.len()) }.map_err(map_err)?;
        self.stream.memcpy_htod(data, &mut s).map_err(map_err)?;
        Ok(Tensor::from_cuda_q3k(s, shape))
    }

    /// fp16 storage download (f16 KV caches, half weights). Signed-off
    /// counterpart of `to_cpu_f32`: the roll/parity diagnostics download KV in
    /// its storage dtype instead of widening, so a real f16 cache can be
    /// compared bit-for-bit with the reference.
    fn to_cpu_f16(&self, t: &Tensor) -> Result<Vec<half::f16>, BackendError> {
        if let crate::backend::TensorInner::CudaF16(b) = &t.inner {
            return self.stream.clone_dtoh(b).map_err(map_err);
        }
        let f = self.to_cpu_f32(t)?;
        Ok(f.into_iter().map(half::f16::from_f32).collect())
    }

    fn to_cpu_f32(&self, t: &Tensor) -> Result<Vec<f32>, BackendError> {
        // Half-precision storage (f16/bf16 KV, fp16 weights) downloads the
        // raw bits and widens on the CPU — same result as a device-side cast.
        // Half weights are kb-major (from_cpu_*) — un-packed back to the
        // standard row-major layout here. q8_0 (CudaI8) dequantizes with
        // its per-32-block scales.
        match &t.inner {
            // Универсальные упакованные веса лежат СТРОКАМИ (row-major) —
            // ровно как в GGUF, поэтому деквант делаем host-функцией.
            crate::backend::TensorInner::CudaPacked(w) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(&w.data).map_err(map_err)?;
                let fmt =
                    crate::dtype::WeightFormat::from_quant_fmt_code(w.fmt).ok_or_else(|| {
                        BackendError::UnsupportedFormat(format!(
                            "to_cpu_f32: неизвестный код формата {}",
                            w.fmt
                        ))
                    })?;
                let rows = t.shape()[0];
                let cols = t.shape()[1..].iter().product::<usize>();
                let wt = crate::weights_map::WeightTensor {
                    name: "packed".into(),
                    shape: vec![rows as u64, cols as u64],
                    format: fmt,
                    offset: 0,
                    data: &raw,
                };
                Ok(crate::weights_map::dequant_f32(&wt))
            }
            crate::backend::TensorInner::CudaF16(b) => {
                let mut raw: Vec<half::f16> = self.stream.clone_dtoh(b).map_err(map_err)?;
                raw.truncate(t.numel());
                let shape = t.shape();
                if shape.len() == 2 && !raw.is_empty() && shape[1].is_multiple_of(32) {
                    let (rows, per) = (shape[0], shape[1]);
                    let nblk = per / 32;
                    let mut out = vec![0f32; raw.len()];
                    for r in 0..rows {
                        for b in 0..nblk {
                            for j in 0..32 {
                                out[r * per + b * 32 + j] = f32::from(raw[(b * rows + r) * 32 + j]);
                            }
                        }
                    }
                    Ok(out)
                } else {
                    Ok(raw.into_iter().map(f32::from).collect())
                }
            }
            crate::backend::TensorInner::CudaBF16(b) => {
                let mut raw: Vec<half::bf16> = self.stream.clone_dtoh(b).map_err(map_err)?;
                raw.truncate(t.numel());
                let shape = t.shape();
                if shape.len() == 2 && !raw.is_empty() && shape[1].is_multiple_of(32) {
                    let (rows, per) = (shape[0], shape[1]);
                    let nblk = per / 32;
                    let mut out = vec![0f32; raw.len()];
                    for r in 0..rows {
                        for b in 0..nblk {
                            for j in 0..32 {
                                out[r * per + b * 32 + j] = f32::from(raw[(b * rows + r) * 32 + j]);
                            }
                        }
                    }
                    Ok(out)
                } else {
                    Ok(raw.into_iter().map(f32::from).collect())
                }
            }
            crate::backend::TensorInner::CudaBF16Rows(b) => {
                let mut raw: Vec<half::bf16> = self.stream.clone_dtoh(b).map_err(map_err)?;
                raw.truncate(t.numel());
                Ok(raw.into_iter().map(f32::from).collect())
            }
            crate::backend::TensorInner::CudaI8Row { data, scale } => {
                let raw: Vec<i8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let sc: Vec<f32> = self.stream.clone_dtoh(scale).map_err(map_err)?;
                let rows = t.shape()[0];
                let per = t.shape()[1..].iter().product::<usize>();
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    let s = sc[r];
                    for j in 0..per {
                        out[r * per + j] = raw[r * per + j] as f32 * s;
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaI8Rows { data, scale, nblk } => {
                let raw: Vec<i8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let sc: Vec<f32> = self.stream.clone_dtoh(scale).map_err(map_err)?;
                let rows = t.shape()[0];
                let per = t.shape()[1..].iter().product::<usize>();
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for b in 0..*nblk {
                        let s = sc[r * *nblk + b];
                        for j in 0..32 {
                            out[r * per + b * 32 + j] =
                                raw[r * per + b * 32 + j] as f32 * s;
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaI8 { data, scale } => {
                let raw: Vec<i8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let sc: Vec<f32> = self.stream.clone_dtoh(scale).map_err(map_err)?;
                // kb-major packing: block (kb, col) = 32 i8 at
                // (kb·rows + col)·32, scale at (kb·rows + col).
                let rows = t.shape()[0];
                let per: usize = t.shape()[1..].iter().product();
                let nblk = per / 32;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for b in 0..nblk {
                        let s = sc[b * rows + r];
                        let blk = &raw[(b * rows + r) * 32..(b * rows + r + 1) * 32];
                        for j in 0..32 {
                            out[r * per + b * 32 + j] = f32::from(blk[j]) * s;
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ6K(data) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsuper = per / 256;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsuper {
                        // kb-major: block (sb, r) at (sb·rows + r)·210.
                        let blk = &raw[(sb * rows + r) * 210..(sb * rows + r + 1) * 210];
                        let d = f32::from(half::f16::from_bits(u16::from_le_bytes([
                            blk[208], blk[209],
                        ])));
                        for nchunk in 0..2 {
                            for lane in 0..32 {
                                let ql0 = blk[nchunk * 64 + lane];
                                let ql1 = blk[nchunk * 64 + lane + 32];
                                let qh = blk[128 + nchunk * 32 + lane];
                                let base = r * per + sb * 256 + nchunk * 128 + lane;
                                let sc0 = blk[192 + nchunk * 8 + (lane >> 4)] as i8 as f32;
                                let sc1 = blk[192 + nchunk * 8 + (lane >> 4) + 2] as i8 as f32;
                                let sc2 = blk[192 + nchunk * 8 + (lane >> 4) + 4] as i8 as f32;
                                let sc3 = blk[192 + nchunk * 8 + (lane >> 4) + 6] as i8 as f32;
                                let q1 = (((ql0 & 0xF) | ((qh & 3) << 4)) as i32 - 32) as f32;
                                let q2 =
                                    (((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) as i32 - 32) as f32;
                                let q3 = ((((ql0 >> 4) & 0xF) | (((qh >> 4) & 3) << 4)) as i32 - 32)
                                    as f32;
                                let q4 = ((((ql1 >> 4) & 0xF) | (((qh >> 6) & 3) << 4)) as i32 - 32)
                                    as f32;
                                out[base] = d * sc0 * q1;
                                out[base + 32] = d * sc1 * q2;
                                out[base + 64] = d * sc2 * q3;
                                out[base + 96] = d * sc3 * q4;
                            }
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ5K(data) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsuper = per / 256;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsuper {
                        // kb-major: block (sb, r) at (sb·rows + r)·176.
                        let blk = &raw[(sb * rows + r) * 176..(sb * rows + r + 1) * 176];
                        let d =
                            f32::from(half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])));
                        let mn =
                            f32::from(half::f16::from_bits(u16::from_le_bytes([blk[2], blk[3]])));
                        for j in 0..256 {
                            let b = j >> 5;
                            let l = j & 31;
                            // Per-32-block scales — the odd block of a pair
                            // has its OWN scale (kernel parity; the old
                            // (b>>1)*2 applied the even block's scale to
                            // both halves).
                            let is = b;
                            let (sc, m) = if is < 4 {
                                (blk[4 + is] & 63, blk[4 + is + 4] & 63)
                            } else {
                                (
                                    (blk[4 + is + 4] & 0xF) | ((blk[4 + is - 4] >> 6) << 4),
                                    (blk[4 + is + 4] >> 4) | ((blk[4 + is] >> 6) << 4),
                                )
                            };
                            let dl = d * sc as f32;
                            let ml = mn * m as f32;
                            let half = b & 1;
                            // qs is chunk-major (16 + 32·c + l); the old
                            // `blk[16 + l]` read chunk 0's bytes for blocks
                            // 2..7 (kernel-parity fix).
                            let qsb = 32 * (b >> 1);
                            let mut q = if half == 0 {
                                blk[16 + qsb + l] & 0xF
                            } else {
                                blk[16 + qsb + l] >> 4
                            };
                            let u = 1 << (2 * (b >> 1) + half);
                            if blk[144 + l] & u != 0 {
                                q += 16;
                            }
                            out[r * per + sb * 256 + j] = dl * q as f32 - ml;
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ3K(data) => {
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsuper = per / 256;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsuper {
                        // kb-major: block (sb, r) at (sb·rows + r)·110.
                        let blk = &raw[(sb * rows + r) * 110..(sb * rows + r + 1) * 110];
                        let d = f32::from(half::f16::from_bits(u16::from_le_bytes([
                            blk[108], blk[109],
                        ])));
                        // scales[12] → 16 int8 via the ggml aux permutation.
                        let a0 = u32::from_le_bytes([blk[96], blk[97], blk[98], blk[99]]);
                        let a1 = u32::from_le_bytes([blk[100], blk[101], blk[102], blk[103]]);
                        let tmp = u32::from_le_bytes([blk[104], blk[105], blk[106], blk[107]]);
                        let k1 = 0x03030303u32;
                        let k2 = 0x0f0f0f0fu32;
                        let b0 = (a0 & k2) | ((tmp & k1) << 4);
                        let b1 = (a1 & k2) | (((tmp >> 2) & k1) << 4);
                        let b2 = ((a0 >> 4) & k2) | (((tmp >> 4) & k1) << 4);
                        let b3 = ((a1 >> 4) & k2) | (((tmp >> 6) & k1) << 4);
                        let scs: [i8; 16] = [
                            b0 as i8,
                            (b0 >> 8) as i8,
                            (b0 >> 16) as i8,
                            (b0 >> 24) as i8,
                            b1 as i8,
                            (b1 >> 8) as i8,
                            (b1 >> 16) as i8,
                            (b1 >> 24) as i8,
                            b2 as i8,
                            (b2 >> 8) as i8,
                            (b2 >> 16) as i8,
                            (b2 >> 24) as i8,
                            b3 as i8,
                            (b3 >> 8) as i8,
                            (b3 >> 16) as i8,
                            (b3 >> 24) as i8,
                        ];
                        for j in 0..256 {
                            let s = j >> 4;
                            let l = j & 15;
                            let dl = d * (scs[s] as f32 - 32.0);
                            let qbase = (s % 2) * 16 + (s / 8) * 32;
                            let shift = ((s / 2) % 4) * 2;
                            let hbase = (s % 2) * 16;
                            // Canonical hmask bit s/2 (kernel + encoder
                            // parity — the old (s/2)%4 collided sub-blocks
                            // s and s+8 on the same bit).
                            let mbit = 1 << (s / 2);
                            let q2 = ((blk[32 + qbase + l] >> shift) & 3) as i32;
                            let h = if blk[hbase + l] & mbit != 0 { 0 } else { 4 };
                            out[r * per + sb * 256 + j] = dl * (q2 - h) as f32;
                        }
                    }
                }
                Ok(out)
            }
            crate::backend::TensorInner::CudaQ4K(data) => {
                // N (iter-9): this is the SPEECH-crate fused-kernel dialect
                // ((2j, 2j+1) pairing — from_cpu_q4k only receives the speech
                // quantizer's output), NOT the canonical ggml Q4_0 layout
                // (j, j+16) used by the GGUF path. GGUF Q4_0 never reaches
                // this branch (it flows dequant→f32 via from_quantized).
                let raw: Vec<u8> = self.stream.clone_dtoh(data).map_err(map_err)?;
                let per: usize = t.shape()[1..].iter().product();
                let rows = t.shape()[0];
                let nsup = per / 32;
                let mut out = vec![0f32; rows * per];
                for r in 0..rows {
                    for sb in 0..nsup {
                        // kb-major: block (sb, r) at (sb·rows + r)·18.
                        let blk = &raw[(sb * rows + r) * 18..(sb * rows + r + 1) * 18];
                        let d =
                            f32::from(half::f16::from_bits(u16::from_le_bytes([blk[0], blk[1]])));
                        for j in 0..32 {
                            let nib = blk[2 + (j >> 1)];
                            let q = if j & 1 == 1 { nib >> 4 } else { nib & 0xF };
                            out[r * per + sb * 32 + j] = (q as i32 - 8) as f32 * d;
                        }
                    }
                }
                Ok(out)
            }
            _ => {
                let mut v = self.stream.clone_dtoh(t.as_cuda()).map_err(map_err)?;
                v.truncate(t.numel());
                Ok(v)
            }
        }
    }
    };
}
