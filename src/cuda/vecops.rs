//! построчные/постолбцовые произведения, GLU, repeat, add_scaled — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_vecops {
    () => {

    fn layernorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let rows = x.shape()[0];
        let hd = x.shape()[1] / h;
        let f = self.function("layernorm_head_f32")?;
        // One block per (row, head) — kernel indexes via blockIdx.(x, y).
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, h as u32, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a67 = rows as i32;
        la.arg(&__a67);
        let __a68 = h as i32;
        la.arg(&__a68);
        let __a69 = hd as i32;
        la.arg(&__a69);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn mul_rows(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (rows, d) = (x.shape()[0], x.shape()[1]);
        let n = rows * d;
        let f = self.function("mul_rows_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a70 = rows as i32;
        la.arg(&__a70);
        let __a71 = d as i32;
        la.arg(&__a71);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn mul_vec(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (rows, d) = (x.shape()[0], x.shape()[1]);
        let n = rows * d;
        let f = self.function("mul_vec_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        let __a72 = rows as i32;
        la.arg(&__a72);
        let __a73 = d as i32;
        la.arg(&__a73);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Декод-GEMV по весам ModelOpt NVFP4 (`nvfp4_rg16`, fmt 18): блок на
    /// выходную строку, потоки — по 16-элементным блокам строки. Веса уже
    /// лежат в device-памяти упакованными (`from_quantized`), `gs` — скаляр
    /// глобального скейла (для экспертов — свой на эксперта).
    fn mul_vec_nvfp4(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        global_scale: f32,
    ) -> Result<(), BackendError> {
        let Some(p) = w.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "mul_vec_nvfp4: веса не в packed-представлении".into(),
            ));
        };
        if p.fmt != 18 {
            return Err(BackendError::UnsupportedFormat(format!(
                "mul_vec_nvfp4: fmt {} вместо 18 (nvfp4_rg16)",
                p.fmt
            )));
        }
        let k = x.numel();
        let n = y.numel();
        // 32 веса на итерацию: uint4 (16 Б) по весам + u16 по скейлам.
        // Строка из k весов = 9k/16 байт; 16-байтное выравнивание строки
        // требует k % 256 == 0 (все формы Qwen4: 512/1024/2048/4096).
        if !k.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4: k={k} не кратен 256 (16-байтные загрузки строки)"
            )));
        }
        let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
        if p.row_bytes != want_rb {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4: row_bytes {} != {want_rb} для k={k}",
                p.row_bytes
            )));
        }
        let f = self.function("gemv_nvfp4_rg16_f32")?;
        // Один варп на строку: 8 варпов в блоке, сетка по строкам.
        const WARPS_PER_BLOCK: usize = 8;
        let grid = n.div_ceil(WARPS_PER_BLOCK);
        let block = 32 * WARPS_PER_BLOCK;
        let cfg = LaunchConfig {
            grid_dim: (grid as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32, rb32) = (n as i32, k as i32, p.row_bytes as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&p.data);
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&global_scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// GEMV по одному эксперту банка `nvfp4_rg16`: тот же декод-GEMV, но
    /// база весов сдвинута на `expert · rows · row_bytes` (CudaView без
    /// копирования банка). Для декода MoE: 24 запуска на слой вместо
    /// 960 поэкспертных host-синхронизаций.
    fn mul_vec_nvfp4_bank(
        &self,
        x: &Tensor,
        bank: &Tensor,
        expert: usize,
        rows: usize,
        gs: f32,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let Some(p) = bank.as_cuda_generic_packed() else {
            return Err(BackendError::UnsupportedFormat(
                "mul_vec_nvfp4_bank: банк не в packed-представлении".into(),
            ));
        };
        if p.fmt != 18 {
            return Err(BackendError::UnsupportedFormat(format!(
                "mul_vec_nvfp4_bank: fmt {} вместо 18 (nvfp4_rg16)",
                p.fmt
            )));
        }
        let k = x.numel();
        if !k.is_multiple_of(256) {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4_bank: k={k} не кратен 256"
            )));
        }
        let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
        if p.row_bytes != want_rb {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4_bank: row_bytes {} != {want_rb} для k={k}",
                p.row_bytes
            )));
        }
        if y.numel() != rows {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4_bank: y {} != rows {rows}",
                y.numel()
            )));
        }
        let per = rows * p.row_bytes;
        let lo = expert
            .checked_mul(per)
            .ok_or_else(|| BackendError::Shape("mul_vec_nvfp4_bank: offset overflow".into()))?;
        let hi = lo + per;
        if hi > p.data.len() {
            return Err(BackendError::Shape(format!(
                "mul_vec_nvfp4_bank: expert {expert} [{lo}, {hi}) за банком {} Б",
                p.data.len()
            )));
        }
        let view = p.data.slice(lo..hi);
        let f = self.function("gemv_nvfp4_rg16_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(8) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32, rb32) = (rows as i32, k as i32, p.row_bytes as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(&view);
        la.arg(y.as_cuda());
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&gs);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn glu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (rows, d) = (x.shape()[0], x.shape()[1] / 2);
        let n = rows * d;
        let f = self.function("glu_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a74 = rows as i32;
        la.arg(&__a74);
        let __a75 = d as i32;
        la.arg(&__a75);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn repeat(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let (b, t, d) = (x.shape()[0], x.shape()[1], x.shape()[2]);
        let t_out = y.shape()[1];
        let n = b * t * d;
        let f = self.function("repeat_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        let __a76 = b as i32;
        la.arg(&__a76);
        let __a77 = t as i32;
        la.arg(&__a77);
        let __a78 = t_out as i32;
        la.arg(&__a78);
        let __a79 = d as i32;
        la.arg(&__a79);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn add_scaled(
        &self,
        a: &Tensor,
        b: &Tensor,
        y: &Tensor,
        scale: f32,
    ) -> Result<(), BackendError> {
        let n = a.numel();
        let f = self.function("add_scaled_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a80 = n as i32;
        la.arg(&__a80);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn add_bias2d(&self, x: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let n = x.numel();
        let f = self.function("add_bias2d_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(b.as_cuda());
        la.arg(y.as_cuda());
        let __a81 = n as i32;
        la.arg(&__a81);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    // ── GDN: свои ядра вместо CPU-фолбэка ────────────────────────────────
    // Дефолтные реализации Backend гоняли тензоры на хост и обратно на
    // каждом GDN-слое (48 из 64 у 27B): профиль дал 97 мс из 142 мс на
    // токен. Семантика — как у CPU-эталона в backend.rs.

    /// Сумма групп строк (hyper-connections): X [rows, D] → Y [rows/groups, D].
    fn sum_rows_grouped(&self, x: &Tensor, y: &Tensor, groups: usize) -> Result<(), BackendError> {
        if groups == 0 || !x.shape()[0].is_multiple_of(groups) {
            return Err(BackendError::Shape(format!(
                "sum_rows_grouped: rows {} не кратны {groups}",
                x.shape()[0]
            )));
        }
        let rows = x.shape()[0];
        let d = x.shape()[1];
        let f = self.function("sum_rows_grouped_f32")?;
        const BLOCK: usize = 128;
        let cfg = LaunchConfig {
            grid_dim: ((rows / groups) as u32, d.div_ceil(BLOCK) as u32, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (r32, d32, g32) = (rows as i32, d as i32, groups as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&r32);
        la.arg(&d32);
        la.arg(&g32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// sum_rows_grouped с итоговым масштабом (HC mixed = mean потоков).
    fn sum_rows_grouped_scaled(
        &self,
        x: &Tensor,
        y: &Tensor,
        groups: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (rows, d) = (x.shape()[0], x.shape()[1]);
        if groups == 0 || !rows.is_multiple_of(groups) || y.numel() != (rows / groups) * d {
            return Err(BackendError::Shape(format!(
                "sum_rows_grouped_scaled: rows={rows} groups={groups} d={d} y={}",
                y.numel()
            )));
        }
        let f = self.function("sum_rows_grouped_scaled_f32")?;
        const BLOCK: usize = 128;
        let cfg = LaunchConfig {
            grid_dim: ((rows / groups) as u32, d.div_ceil(BLOCK) as u32, 1),
            block_dim: (BLOCK as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (r32, d32, g32) = (rows as i32, d as i32, groups as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&r32);
        la.arg(&d32);
        la.arg(&g32);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Раскладка выхода блока по потокам HC: block [T, D] × w [T, groups] → Y [T, groups·D].
    fn hc_scatter(&self, block: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let t = block.shape()[0];
        let d = block.shape()[1];
        let groups = w.shape()[1];
        if y.numel() != t * groups * d {
            return Err(BackendError::Shape(format!(
                "hc_scatter: y {} != {t}×{groups}×{d}",
                y.numel()
            )));
        }
        let f = self.function("hc_scatter_f32")?;
        let total = t * groups * d;
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let (t32, d32, g32) = (t as i32, d as i32, groups as i32);
        let mut la = self.launcher(&f);
        la.arg(block.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&t32);
        la.arg(&d32);
        la.arg(&g32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Групповая RMSNorm (HC/PLE Qwen4): группы по `group`, `one_plus` — (1+w).
    fn rmsnorm_grouped(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        group: usize,
        eps: f32,
        one_plus: bool,
    ) -> Result<(), BackendError> {
        let (rows, width) = (x.shape()[0], x.shape()[1]);
        if group == 0 || !width.is_multiple_of(group) {
            return Err(BackendError::Shape(format!(
                "rmsnorm_grouped: width {width} не кратна {group}"
            )));
        }
        let f = self.function("rmsnorm_grouped_f32")?;
        // Группы 2048 (HC norm) на блоке 64 давали лишь 20 блоков×2 варпа
        // и ~14 мкс/вызов; до 256 потоков на группу — заметно меньше.
        let block = group.next_power_of_two().clamp(64, 256);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, (width / group) as u32, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block * 4) as u32,
        };
        let (r32, w32, g32) = (rows as i32, width as i32, group as i32);
        let one32 = i32::from(one_plus);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda());
        la.arg(&r32);
        la.arg(&w32);
        la.arg(&g32);
        la.arg(&eps);
        la.arg(&one32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// Построчная копия f32 с шагом dst (DFlash after_extract; на GPU без
    /// CPU-круга — иначе 5×[T,D] шли D2H+H2D на каждый draft/префилл).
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
        self.copy_rows_into_off(
            src, 0, rows, cols, dst, dst_row0, dst_col0, dst_stride,
        )
    }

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
        if src.dtype() != crate::dtype::Dtype::F32
            || dst.dtype() != crate::dtype::Dtype::F32
            || !matches!(src.inner, crate::backend::TensorInner::Cuda(_))
            || !matches!(dst.inner, crate::backend::TensorInner::Cuda(_))
        {
            return Err(BackendError::UnsupportedFormat(
                "copy_rows_into_off: нужны CUDA f32 тензоры".into(),
            ));
        }
        if rows == 0 || cols == 0 {
            return Ok(dst);
        }
        let n = rows * cols;
        let src_need = (src_row0 + rows) * cols;
        if src_need > src.numel() {
            return Err(BackendError::Shape(format!(
                "copy_rows_into_off: src range {src_row0}+{rows}×{cols} > numel {}",
                src.numel()
            )));
        }
        if dst_col0 + cols > dst_stride
            || (dst_row0 + rows - 1) * dst_stride + dst_col0 + cols > dst.numel()
        {
            return Err(BackendError::Shape(format!(
                "copy_rows_into_off: dst {:?} вне {rows}×{cols} @({dst_row0},{dst_col0}) stride {dst_stride}",
                dst.shape()
            )));
        }
        let f = self.function("copy_rows_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let (sr32, r32, c32, dr32, dc32, ds32) = (
            src_row0 as i32,
            rows as i32,
            cols as i32,
            dst_row0 as i32,
            dst_col0 as i32,
            dst_stride as i32,
        );
        let mut la = self.launcher(&f);
        la.arg(src.as_cuda());
        la.arg(dst.as_cuda_mut());
        la.arg(&sr32);
        la.arg(&r32);
        la.arg(&c32);
        la.arg(&dr32);
        la.arg(&dc32);
        la.arg(&ds32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(dst)
    }

    /// GPU top-k по строкам f32 [rows, vocab] (radix-select порога).
    fn topk_rows(
        &self,
        logits: &Tensor,
        k: usize,
        ids_out: &Tensor,
        vals_out: &Tensor,
    ) -> Result<(), BackendError> {
        let shape = logits.shape().to_vec();
        let v = *shape.last().unwrap_or(&0);
        let rows = logits.numel() / v.max(1);
        if k == 0 || rows == 0 || v == 0 {
            return Ok(());
        }
        if !matches!(logits.inner, crate::backend::TensorInner::Cuda(_)) {
            return Err(BackendError::UnsupportedFormat(
                "topk_rows: логиты не CUDA f32".into(),
            ));
        }
        if ids_out.numel() != rows * k || vals_out.numel() != rows * k {
            return Err(BackendError::Shape(format!(
                "topk_rows: out ids {} vals {} != {rows}·{k}",
                ids_out.numel(),
                vals_out.numel()
            )));
        }
        if rows > 65535 {
            return Err(BackendError::Shape(format!(
                "topk_rows: rows={rows} > 65535"
            )));
        }
        let f = self.function("topk_rows_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        let (r32, v32, k32) = (rows as i32, v as i32, k as i32);
        let mut la = self.launcher(&f);
        la.arg(logits.as_cuda());
        la.arg(ids_out.as_cuda());
        la.arg(vals_out.as_cuda());
        la.arg(&r32);
        la.arg(&v32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    /// GPU argmax+logsumexp по строкам [rows, vocab] без D2H всего тензора.
    /// history Some (repetition penalty) — CPU-фолбэк как в дефолте трейта.
    fn argmax_rows(
        &self,
        logits: &Tensor,
        history: Option<(&[u32], f32)>,
    ) -> Result<(Vec<u32>, Vec<f32>), BackendError> {
        let shape = logits.shape().to_vec();
        let v = *shape.last().unwrap_or(&0);
        let t = logits.numel() / v.max(1);
        if t == 0 || v == 0 {
            return Ok((Vec::new(), Vec::new()));
        }
        if history.is_some() || !matches!(logits.inner, crate::backend::TensorInner::Cuda(_)) {
            let rows = self.to_cpu_f32(logits)?;
            let mut ids = Vec::with_capacity(t);
            let mut lse = Vec::with_capacity(t);
            let mut row = vec![0f32; v];
            for r in 0..t {
                row.copy_from_slice(&rows[r * v..(r + 1) * v]);
                if let Some((hist, penalty)) = history {
                    crate::inference::sampling::apply_repetition_penalty_vec_unique(
                        &mut row, hist, penalty,
                    );
                }
                let mut best: Option<(usize, f32)> = None;
                for (i, &l) in row.iter().enumerate() {
                    let l = if l.is_finite() { l } else { f32::NEG_INFINITY };
                    if best.is_none_or(|(_, bl)| l > bl) {
                        best = Some((i, l));
                    }
                }
                let (bi, bv) = best.unwrap_or((0, f32::NEG_INFINITY));
                let mut sum = 0.0f32;
                if bv > f32::NEG_INFINITY {
                    for &l in row.iter() {
                        if l.is_finite() {
                            sum += (l - bv).exp();
                        }
                    }
                }
                ids.push(bi as u32);
                lse.push(if bv > f32::NEG_INFINITY {
                    sum.ln()
                } else {
                    f32::NEG_INFINITY
                });
            }
            return Ok((ids, lse));
        }
        if t > 65535 {
            return Err(BackendError::Shape(format!(
                "argmax_rows: rows={t} > 65535 (grid.x)"
            )));
        }
        // Малый T + большой словарь (verify спека): один блок на строку
        // оставляет GPU почти пустым. Режем vocab на чанки (несколько
        // блоков на строку), партиалы сводим вторым ядром; lse — вторым
        // проходом по чанкам.
        const CHUNK_ELEMS: usize = 8192;
        let use_chunked = t < 64 && v > CHUNK_ELEMS;
        if use_chunked {
            let chunks = v.div_ceil(CHUNK_ELEMS);
            let chunk = CHUNK_ELEMS;
            let part_len = t * chunks * 2;
            let lse_len = t * chunks;
            let part = self.take_pooled(part_len)?;
            let lse_part = self.take_pooled(lse_len)?;
            let tmp = self.take_pooled(2 * t)?;
            let fpart = self.function("argmax_rows_part_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (chunks as u32, t as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (v32, c32, ch32) = (v as i32, chunks as i32, chunk as i32);
            let mut la = self.launcher(&fpart);
            la.arg(logits.as_cuda());
            la.arg(&part);
            la.arg(&v32);
            la.arg(&c32);
            la.arg(&ch32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;

            let freduce = self.function("argmax_rows_reduce_f32")?;
            let cfg_r = LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let t32 = t as i32;
            let mut lb = self.launcher(&freduce);
            lb.arg(&part);
            lb.arg(&tmp);
            lb.arg(&t32);
            lb.arg(&c32);
            unsafe { lb.launch(cfg_r) }.map_err(map_err)?;

            let flse = self.function("lse_rows_part_f32")?;
            let mut lc = self.launcher(&flse);
            lc.arg(logits.as_cuda());
            lc.arg(&tmp);
            lc.arg(&lse_part);
            lc.arg(&v32);
            lc.arg(&c32);
            lc.arg(&ch32);
            unsafe { lc.launch(cfg) }.map_err(map_err)?;

            let flser = self.function("lse_rows_reduce_f32")?;
            let mut ld = self.launcher(&flser);
            ld.arg(&lse_part);
            ld.arg(&tmp);
            ld.arg(&t32);
            ld.arg(&c32);
            unsafe { ld.launch(cfg_r) }.map_err(map_err)?;

            let got = self.stream.clone_dtoh(&tmp).map_err(map_err)?;
            push_capped(&self.pool, part, std::mem::size_of::<f32>());
            push_capped(&self.pool, lse_part, std::mem::size_of::<f32>());
            push_capped(&self.pool, tmp, std::mem::size_of::<f32>());
            let mut ids = Vec::with_capacity(t);
            let mut lse = Vec::with_capacity(t);
            for r in 0..t {
                ids.push(got[2 * r].round() as u32);
                lse.push(got[2 * r + 1]);
            }
            return Ok((ids, lse));
        }
        let tmp = self.take_pooled(2 * t)?;
        let f = self.function("argmax_rows_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t32, v32) = (t as i32, v as i32);
        let mut la = self.launcher(&f);
        la.arg(logits.as_cuda());
        la.arg(&tmp);
        la.arg(&t32);
        la.arg(&v32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        let got = self.stream.clone_dtoh(&tmp).map_err(map_err)?;
        push_capped(&self.pool, tmp, std::mem::size_of::<f32>());
        let mut ids = Vec::with_capacity(t);
        let mut lse = Vec::with_capacity(t);
        for r in 0..t {
            ids.push(got[2 * r].round() as u32);
            lse.push(got[2 * r + 1]);
        }
        Ok((ids, lse))
    }
    };
}
