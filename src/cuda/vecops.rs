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
    };
}
