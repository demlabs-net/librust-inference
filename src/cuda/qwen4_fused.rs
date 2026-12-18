//! Фьюжны горячего пути Qwen4 (HC, эмбеддинг с потоками, MoE-эпилоги,
//! GDN output-gate). Каждый метод — часть `impl Backend for CudaBackend`;
//! если раскладка/форма не подходит (фикстуры f32, CPU/Metal-тесты), оп
//! возвращает `Ok(false)` и вызывающий идёт общим путём.

use super::*;
use crate::backend::TensorInner;

pub(super) fn is_cuda_f32(t: &Tensor) -> bool {
    matches!(t.inner, TensorInner::Cuda(_))
}

macro_rules! cuda_backend_qwen4_fused {
    () => {
        /// CUDA хранит f16-веса (CudaF16, kb-major) и умеет их gemm_nt
        /// (gemv_f16_kb_multi / gemm_halfw_*) — DFlash-драфтер на f16 вдвое
        /// меньше по памяти и читает вдвое меньше байт на черновик.
        fn supports_f16_weights(&self) -> bool {
            true
        }

        fn embed_hc(
            &self,
            ids: &[u32],
            table: &Tensor,
            out: &Tensor,
            hc: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(table) || !is_cuda_f32(out) || hc == 0 || ids.is_empty() {
                return Ok(false);
            }
            let (rows, d) = (table.shape()[0], table.shape()[1]);
            if out.numel() != ids.len() * hc * d {
                return Err(BackendError::Shape(format!(
                    "embed_hc: out {} != {}*{hc}*{d}",
                    out.numel(),
                    ids.len()
                )));
            }
            if let Some(&bad) = ids.iter().find(|&&i| i as usize >= rows) {
                return Err(BackendError::Shape(format!(
                    "embed_hc: index {bad} >= rows {rows}"
                )));
            }
            let idx_dev = self.stream.clone_htod(ids).map_err(map_err)?;
            let f = self.function("embedding_hc_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (ids.len() as u32, (d as u32).div_ceil(256), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (n32, d32, hc32) = (ids.len() as i32, d as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(&idx_dev);
            la.arg(table.as_cuda());
            la.arg(out.as_cuda());
            la.arg(&n32);
            la.arg(&d32);
            la.arg(&hc32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn gemm_nt_scale_silu(
            &self,
            a: &Tensor,
            w: &Tensor,
            out: &Tensor,
            scale: f32,
        ) -> Result<bool, BackendError> {
            if let Some(p) = w.as_cuda_generic_packed() {
                if !is_cuda_f32(a) || !is_cuda_f32(out) || a.shape().len() != 2 {
                    return Ok(false);
                }
                let (m, k) = (a.shape()[0], a.shape()[1]);
                let n = w.shape()[0];
                if m == 0 || m > 8 || out.numel() != m * n
                    || !CudaBackend::is_nvfp4_dense_packed(p, k)
                {
                    return Ok(false);
                }
                self.gemm_nt_nvfp4_dense(a, p, out, m, k, n, Some(scale))?;
                return Ok(true);
            }
            if let TensorInner::CudaI8Row { data, scale: wscale } = &w.inner {
                if !is_cuda_f32(a) || !is_cuda_f32(out) || a.shape().len() != 2 {
                    return Ok(false);
                }
                let (m, k) = (a.shape()[0], a.shape()[1]);
                let n = w.shape()[0];
                if m == 0 || m > 8 || out.numel() != m * n {
                    return Ok(false);
                }
                self.gemm_nt_i8row(a, data, wscale, out, m, k, n, Some(scale))?;
                return Ok(true);
            }
            if let TensorInner::CudaI8Rows { data, scale: wscale, nblk } = &w.inner {
                if !is_cuda_f32(a) || !is_cuda_f32(out) || a.shape().len() != 2 {
                    return Ok(false);
                }
                let (m, k) = (a.shape()[0], a.shape()[1]);
                let n = w.shape()[0];
                if m == 0 || m > 8 || k % 32 != 0 || out.numel() != m * n {
                    return Ok(false);
                }
                self.gemm_nt_i8rows(a, data, wscale, *nblk, out, m, k, n, Some(scale))?;
                return Ok(true);
            }
            let TensorInner::CudaBF16Rows(wb) = &w.inner else {
                return Ok(false);
            };
            if !is_cuda_f32(a) || !is_cuda_f32(out) || a.shape().len() != 2 || w.shape().len() != 2 {
                return Ok(false);
            }
            let (m, k) = (a.shape()[0], a.shape()[1]);
            let (n, wk) = (w.shape()[0], w.shape()[1]);
            if m == 0 || m > 8 || wk != k || k < 8 || !k.is_multiple_of(8)
                || out.numel() != m * n
            {
                return Ok(false);
            }
            if n <= 1024 && k >= 1024 {
                let f = self.function("gemv_bf16_rows_small_n_scale_silu_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (n as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (n32, k32, m32) = (n as i32, k as i32, m as i32);
                let r0 = 0i32;
                let mut la = self.launcher(&f);
                la.arg(a.as_cuda());
                la.arg(wb);
                la.arg(out.as_cuda());
                la.arg(&n32);
                la.arg(&k32);
                la.arg(&m32);
                la.arg(&r0);
                la.arg(&scale);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                return Ok(true);
            }
            let f = self.function("gemv_bf16_rows_multi_scale_silu_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (n.div_ceil(8) as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (n32, k32) = (n as i32, k as i32);
            for row0 in (0..m).step_by(8) {
                let mc = (m - row0).min(8);
                let (mc32, r032) = (mc as i32, row0 as i32);
                let mut la = self.launcher(&f);
                la.arg(a.as_cuda());
                la.arg(wb);
                la.arg(out.as_cuda());
                la.arg(&n32);
                la.arg(&k32);
                la.arg(&mc32);
                la.arg(&r032);
                la.arg(&scale);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
            }
            Ok(true)
        }

        fn hc_up_mix(
            &self,
            ds: &Tensor,
            up: &Tensor,
            normed: &Tensor,
            mixed: &Tensor,
            t: usize,
            width: usize,
            h: usize,
            hc: usize,
        ) -> Result<bool, BackendError> {
            let TensorInner::CudaBF16Rows(wb) = &up.inner else {
                return Ok(false);
            };
            if !is_cuda_f32(ds) || !is_cuda_f32(normed) || !is_cuda_f32(mixed) {
                return Ok(false);
            }
            if t == 0 || t > 8 || hc == 0 || hc > 4 || h == 0 || width != hc * h {
                return Ok(false);
            }
            if up.shape().len() != 2 || up.shape()[0] != width {
                return Ok(false);
            }
            let lowrank = up.shape()[1];
            if lowrank < 8 || !lowrank.is_multiple_of(8) || lowrank % 8 != 0 {
                return Ok(false);
            }
            if ds.numel() < t * lowrank || normed.numel() < t * width || mixed.numel() < t * h {
                return Ok(false);
            }
            let name = if t == 1 {
                "hc_up_mix_t1_bf16_f32"
            } else {
                "hc_up_mix_t8_bf16_f32"
            };
            let f = self.function(name)?;
            let cfg = LaunchConfig {
                grid_dim: (h.div_ceil(4) as u32, 1, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: (t * lowrank * 4) as u32,
            };
            let (t32, w32, h32, hc32, lr32) = (
                t as i32,
                width as i32,
                h as i32,
                hc as i32,
                lowrank as i32,
            );
            let mut la = self.launcher(&f);
            la.arg(ds.as_cuda());
            la.arg(wb);
            la.arg(normed.as_cuda());
            la.arg(mixed.as_cuda());
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&lr32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn hc_inject_add(
            &self,
            normed: &Tensor,
            inject_w: &Tensor,
            x: &Tensor,
            block: &Tensor,
            out: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
        ) -> Result<bool, BackendError> {
            let TensorInner::CudaBF16Rows(wb) = &inject_w.inner else {
                return Ok(false);
            };
            let norm_bf = normed.as_cuda_bf16_rows_opt();
            if (!is_cuda_f32(normed) && norm_bf.is_none())
                || !is_cuda_f32(x)
                || !is_cuda_f32(block)
                || !is_cuda_f32(out)
            {
                return Ok(false);
            }
            if t == 0 || hc == 0 || hc > 4 || h == 0 || !h.is_multiple_of(4) {
                return Ok(false);
            }
            let width = hc * h;
            if !width.is_multiple_of(8) {
                return Ok(false);
            }
            if inject_w.shape() != [hc, width] {
                return Ok(false);
            }
            if normed.numel() < t * width || x.numel() < t * width || out.numel() < t * width {
                return Ok(false);
            }
            if block.numel() < t * h {
                return Ok(false);
            }
            let f = self.function(if norm_bf.is_some() {
                "hc_inject_add_normbf16_f32"
            } else {
                "hc_inject_add_f32"
            })?;
            let cfg = LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, h32, hc32) = (t as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            if let Some(nb) = norm_bf {
                la.arg(nb);
            } else {
                la.arg(normed.as_cuda());
            }
            la.arg(wb);
            la.arg(x.as_cuda());
            la.arg(block.as_cuda());
            la.arg(out.as_cuda());
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn silu_mul_tensors(
            &self,
            gate: &Tensor,
            up: &Tensor,
            out: &Tensor,
        ) -> Result<(), BackendError> {
            if !is_cuda_f32(gate) || !is_cuda_f32(up) || !is_cuda_f32(out) {
                return Backend::silu_mul_tensors_default(self, gate, up, out);
            }
            let n = out.numel();
            if gate.numel() != n || up.numel() != n {
                return Err(BackendError::Shape(format!(
                    "silu_mul_tensors: gate {} up {} out {n}",
                    gate.numel(),
                    up.numel()
                )));
            }
            if n == 0 {
                return Ok(());
            }
            let f = self.function("silu_mul2_f32")?;
            let cfg = LaunchConfig::for_num_elems(n as u32);
            let n32 = n as i32;
            let mut la = self.launcher(&f);
            la.arg(gate.as_cuda());
            la.arg(up.as_cuda());
            la.arg(out.as_cuda());
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
        }

        fn moe_shared_scale(
            &self,
            sdown: &Tensor,
            x: &Tensor,
            gate_w: &Tensor,
            out: &Tensor,
            t: usize,
            h: usize,
        ) -> Result<bool, BackendError> {
            let TensorInner::CudaBF16Rows(wb) = &gate_w.inner else {
                return Ok(false);
            };
            let x_bf = x.as_cuda_bf16_rows_opt().is_some();
            if !is_cuda_f32(sdown) || !(is_cuda_f32(x) || x_bf) || !is_cuda_f32(out) {
                return Ok(false);
            }
            if gate_w.shape() != [1, h] || sdown.numel() < t * h || x.numel() < t * h || out.numel() < t * h {
                return Ok(false);
            }
            let f = self.function(if x_bf {
                "moe_shared_scale_bf16x_f32"
            } else {
                "moe_shared_scale_bf16_f32"
            })?;
            let cfg = LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, h32) = (t as i32, h as i32);
            let mut la = self.launcher(&f);
            if x_bf {
                la.arg(x.as_cuda_bf16_rows());
            } else {
                la.arg(x.as_cuda());
            }
            la.arg(wb);
            la.arg(sdown.as_cuda());
            la.arg(out.as_cuda());
            la.arg(&t32);
            la.arg(&h32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn moe_slots_combine_add(
            &self,
            y: &Tensor,
            wts: &Tensor,
            shared: &Tensor,
            out: &Tensor,
            t: usize,
            top_k: usize,
            h: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(y) || !is_cuda_f32(wts) || !is_cuda_f32(shared) || !is_cuda_f32(out) {
                return Ok(false);
            }
            let total = t * h;
            if y.numel() < t * top_k * h || wts.numel() < t * top_k || shared.numel() < total || out.numel() != total {
                return Ok(false);
            }
            let f = self.function("moe_slots_combine_add_f32")?;
            let cfg = LaunchConfig::for_num_elems(total as u32);
            let (t32, k32, h32) = (t as i32, top_k as i32, h as i32);
            let mut la = self.launcher(&f);
            la.arg(y.as_cuda());
            la.arg(wts.as_cuda());
            la.arg(shared.as_cuda());
            la.arg(out.as_cuda());
            la.arg(&t32);
            la.arg(&k32);
            la.arg(&h32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn gdn_norm_gated_sigmoid(
            &self,
            x: &Tensor,
            z: &Tensor,
            w: &Tensor,
            y: &Tensor,
            eps: f32,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(x) || !is_cuda_f32(z) || !is_cuda_f32(w) || !is_cuda_f32(y) {
                return Ok(false);
            }
            let hd = w.numel();
            if hd == 0 || !x.numel().is_multiple_of(hd) || z.numel() < x.numel() || y.numel() < x.numel() {
                return Ok(false);
            }
            let rows = x.numel() / hd;
            let f = self.function("gdn_norm_sigmoid_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 256 * 4,
            };
            let hd32 = hd as i32;
            let mut la = self.launcher(&f);
            la.arg(x.as_cuda());
            la.arg(z.as_cuda());
            la.arg(w.as_cuda());
            la.arg(y.as_cuda());
            la.arg(&hd32);
            la.arg(&eps);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn gdn_norm_gated_sigmoid_bf16(
            &self,
            x: &Tensor,
            z: &Tensor,
            w: &Tensor,
            y: &Tensor,
            eps: f32,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(w) {
                return Ok(false);
            }
            let Some(yb) = y.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let hd = w.numel();
            if hd == 0
                || !x.numel().is_multiple_of(hd)
                || z.numel() < x.numel()
                || yb.len() < x.numel()
            {
                return Ok(false);
            }
            let rows = x.numel() / hd;
            let x_bf = x.as_cuda_bf16_rows_opt();
            let z_bf = z.as_cuda_bf16_rows_opt();
            let z_f16 = z.as_cuda_f16_rows_opt();
            if x_bf.is_some() && z_bf.is_some() && hd == 128 {
                let f = self.function("gdn_norm_sigmoid_bf16io_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (rows as u32, 1, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: 0,
                };
                let hd32 = hd as i32;
                let mut la = self.launcher(&f);
                la.arg(x_bf.unwrap());
                la.arg(z_bf.unwrap());
                la.arg(w.as_cuda());
                la.arg(yb);
                la.arg(&hd32);
                la.arg(&eps);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                return Ok(true);
            }
            if hd == 128 && is_cuda_f32(x) && (is_cuda_f32(z) || z_bf.is_some() || z_f16.is_some()) {
                let zmode = if z_bf.is_some() { 1 } else if z_f16.is_some() { 2 } else { 0 };
                let f = self.function("gdn_norm_sigmoid_bf16_multirow_f32")?;
                let cfg = LaunchConfig {
                    grid_dim: (rows.div_ceil(8) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                let (rows32, eps) = (rows as i32, eps);
                let zbf32 = zmode;
                let mut la = self.launcher(&f);
                la.arg(x.as_cuda());
                if let Some(zb) = z_bf {
                    la.arg(zb);
                } else if let Some(zf) = z_f16 {
                    la.arg(zf);
                } else {
                    la.arg(z.as_cuda());
                }
                la.arg(w.as_cuda());
                la.arg(yb);
                la.arg(&rows32);
                la.arg(&eps);
                la.arg(&zbf32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                return Ok(true);
            }
            if !is_cuda_f32(x) || !is_cuda_f32(z) {
                return Ok(false);
            }
            let f = self.function("gdn_norm_sigmoid_bf16_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 256 * 4,
            };
            let hd32 = hd as i32;
            let mut la = self.launcher(&f);
            la.arg(x.as_cuda());
            la.arg(z.as_cuda());
            la.arg(w.as_cuda());
            la.arg(yb);
            la.arg(&hd32);
            la.arg(&eps);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn gdn_gates_row(
            &self,
            ba: &Tensor,
            dt_bias: &Tensor,
            a: &Tensor,
        ) -> Result<(Tensor, Tensor), BackendError> {
            if !is_cuda_f32(ba) || !is_cuda_f32(dt_bias) || !is_cuda_f32(a) {
                return Backend::gdn_gates_row_default(self, ba, dt_bias, a);
            }
            let h = dt_bias.numel();
            if h == 0 || ba.shape().len() != 2 || ba.shape()[1] != 2 * h || a.numel() < h {
                return Backend::gdn_gates_row_default(self, ba, dt_bias, a);
            }
            let t = ba.shape()[0];
            let n = t * h;
            let g = self.empty(vec![t, h])?;
            let b = self.empty(vec![t, h])?;
            let f = self.function("gdn_gates_row_f32")?;
            let cfg = LaunchConfig::for_num_elems(n as u32);
            let (n32, h32) = (n as i32, h as i32);
            let mut la = self.launcher(&f);
            la.arg(ba.as_cuda());
            la.arg(dt_bias.as_cuda());
            la.arg(a.as_cuda());
            la.arg(g.as_cuda());
            la.arg(b.as_cuda());
            la.arg(&n32);
            la.arg(&h32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok((g, b))
        }

        #[allow(clippy::too_many_arguments)]
        fn rmsnorm_rope_head(
            &self,
            x: &Tensor,
            w: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
            y: &Tensor,
            rows: usize,
            heads: usize,
            hd: usize,
            rot: usize,
            eps: f32,
            one_plus: bool,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(x)
                || !is_cuda_f32(w)
                || !is_cuda_f32(cos)
                || !is_cuda_f32(sin)
                || !is_cuda_f32(y)
            {
                return Ok(false);
            }
            if rows == 0 || heads == 0 || hd == 0 || hd > 256 || rot > hd {
                return Ok(false);
            }
            let half = rot / 2;
            if x.numel() < rows * heads * hd
                || y.numel() < rows * heads * hd
                || w.numel() < heads * hd
                || cos.numel() < rows * half
                || sin.numel() < rows * half
            {
                return Ok(false);
            }
            let hpb = if heads % 4 == 0 {
                4usize
            } else if heads % 2 == 0 {
                2usize
            } else {
                1usize
            };
            let f = self.function("rmsnorm_rope_head_multi_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, (heads / hpb) as u32, 1),
                block_dim: ((64 * hpb) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (r32, h32, d32, rot32) =
                (rows as i32, heads as i32, hd as i32, rot as i32);
            let one32 = i32::from(one_plus);
            let hpb32 = hpb as i32;
            let mut la = self.launcher(&f);
            la.arg(x.as_cuda());
            la.arg(w.as_cuda());
            la.arg(cos.as_cuda());
            la.arg(sin.as_cuda());
            la.arg(y.as_cuda());
            la.arg(&r32);
            la.arg(&h32);
            la.arg(&d32);
            la.arg(&rot32);
            la.arg(&eps);
            la.arg(&one32);
            la.arg(&hpb32);
            let is32 = (heads * hd) as i32;
            let io32 = 0i32;
            la.arg(&is32);
            la.arg(&io32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn rmsnorm_rope_head_strided(
            &self,
            x: &Tensor,
            w: &Tensor,
            cos: &Tensor,
            sin: &Tensor,
            y: &Tensor,
            rows: usize,
            heads: usize,
            hd: usize,
            rot: usize,
            eps: f32,
            one_plus: bool,
            in_stride: usize,
            in_off: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(x)
                || !is_cuda_f32(w)
                || !is_cuda_f32(cos)
                || !is_cuda_f32(sin)
                || !is_cuda_f32(y)
            {
                return Ok(false);
            }
            if rows == 0 || heads == 0 || hd == 0 || hd > 256 || rot > hd
                || in_stride < heads * hd || in_off + heads * hd > in_stride
            {
                return Ok(false);
            }
            let half = rot / 2;
            if x.numel() < rows * in_stride
                || y.numel() < rows * heads * hd
                || w.numel() < heads * hd
                || cos.numel() < rows * half
                || sin.numel() < rows * half
            {
                return Ok(false);
            }
            let hpb = if heads % 4 == 0 {
                4usize
            } else if heads % 2 == 0 {
                2usize
            } else {
                1usize
            };
            let f = self.function("rmsnorm_rope_head_multi_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, (heads / hpb) as u32, 1),
                block_dim: ((64 * hpb) as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (r32, h32, d32, rot32) =
                (rows as i32, heads as i32, hd as i32, rot as i32);
            let one32 = i32::from(one_plus);
            let hpb32 = hpb as i32;
            let is32 = in_stride as i32;
            let io32 = in_off as i32;
            let mut la = self.launcher(&f);
            la.arg(x.as_cuda());
            la.arg(w.as_cuda());
            la.arg(cos.as_cuda());
            la.arg(sin.as_cuda());
            la.arg(y.as_cuda());
            la.arg(&r32);
            la.arg(&h32);
            la.arg(&d32);
            la.arg(&rot32);
            la.arg(&eps);
            la.arg(&one32);
            la.arg(&hpb32);
            la.arg(&is32);
            la.arg(&io32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn gdn_qwen4_tail(
            &self,
            proj: &Tensor,
            conv_w: &Tensor,
            conv_state: &Tensor,
            ssm_state: &Tensor,
            ssm_out: &Tensor,
            g: &Tensor,
            beta: &Tensor,
            t: usize,
            conv_dim: usize,
            conv_k: usize,
            k_dim: usize,
            nk: usize,
            hv: usize,
            eps: f32,
        ) -> Result<Option<(Tensor, Tensor)>, BackendError> {
            let proj_bf = proj.as_cuda_bf16_rows_opt();
            let proj_f16 = proj.as_cuda_f16_rows_opt();
            if (!is_cuda_f32(proj) && proj_bf.is_none() && proj_f16.is_none())
                || !is_cuda_f32(conv_w)
                || !is_cuda_f32(conv_state)
                || !is_cuda_f32(ssm_state)
                || !is_cuda_f32(ssm_out)
                || !is_cuda_f32(g)
                || !is_cuda_f32(beta)
            {
                return Ok(None);
            }
            if t == 0 || conv_dim == 0 || conv_k < 2 || k_dim == 0 || nk == 0 || hv == 0 {
                return Ok(None);
            }
            if ssm_state.shape().len() != 3 {
                return Ok(None);
            }
            let (shv, vdim, skd) = (
                ssm_state.shape()[0],
                ssm_state.shape()[1],
                ssm_state.shape()[2],
            );
            if shv != hv || vdim != k_dim || skd != k_dim || !vdim.is_multiple_of(16) || vdim > 512 {
                return Ok(None);
            }
            let use_tile_pre = vdim == 128 && vdim % 32 == 0 && t >= 32;
            if (proj_bf.is_some() || proj_f16.is_some())
                && (!use_tile_pre || vdim != 128 || conv_dim % 4 != 0)
            {
                return Ok(None);
            }
            // Fused prefill: conv+silu+l2norm+delta одним ядром без y [t,c]
            // (экспериментально: медленнее раздельного conv+chunked-delta).
            if std::env::var("QWEN4_GDN_FUSED").is_ok()
                && proj_bf.is_none()
                && use_tile_pre
                && nk % k_dim == 0
                && conv_dim == 2 * nk + hv * vdim
                && conv_k >= 2
                && conv_k <= 8
            {
                let hk_local = nk / k_dim;
                if hk_local == 0 || hv % hk_local != 0 {
                    return Ok(None);
                }
                let out = self.empty(vec![t, hv, vdim])?;
                let nc = self.empty(vec![conv_dim, conv_k - 1])?;
                let smem = (2 * 16 * 8 * 20
                    + 16 * vdim
                    + 16 * 2
                    + (16 + conv_k - 1) * 3 * vdim
                    + 3 * vdim * conv_k)
                    * 4;
                let f = self.function("gdn_qwen4_conv_delta_fused_f32")?;
                let _ = f.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                );
                let cfg = LaunchConfig {
                    grid_dim: (hv as u32, (vdim / 64).max(1) as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: smem as u32,
                };
                let (t32, hk32, hv32, s32) = (t as i32, hk_local as i32, hv as i32, vdim as i32);
                let (nk32, cd32, ck32) = (nk as i32, conv_dim as i32, conv_k as i32);
                let mut la = self.launcher(&f);
                la.arg(proj.as_cuda());
                la.arg(conv_w.as_cuda());
                la.arg(conv_state.as_cuda());
                la.arg(ssm_state.as_cuda());
                la.arg(ssm_out.as_cuda());
                la.arg(g.as_cuda());
                la.arg(beta.as_cuda());
                la.arg(nc.as_cuda());
                la.arg(out.as_cuda());
                la.arg(&t32);
                la.arg(&hk32);
                la.arg(&hv32);
                la.arg(&s32);
                la.arg(&nk32);
                la.arg(&cd32);
                la.arg(&ck32);
                unsafe { la.launch(cfg) }.map_err(map_err)?;
                return Ok(Some((out, nc)));
            }
            let nv = hv * vdim;
            if conv_dim < 2 * nk + nv || !nk.is_multiple_of(k_dim) {
                return Ok(None);
            }
            let hk = nk / k_dim;
            if hk == 0 || hv % hk != 0 {
                return Ok(None);
            }
            if proj.numel() < t * conv_dim
                || conv_state.numel() < conv_dim * (conv_k - 1)
                || g.numel() < t * hv
                || beta.numel() < t * hv
                || conv_w.numel() < conv_dim * conv_k
            {
                return Ok(None);
            }
            // Fused prefill (conv1d+silu+state + l2norm + chunked delta) одним
            // ядром по proj: без промежуточного y [t,conv_dim] и отдельного
            // conv-ядра. Численно совпадает с conv_v2 + chunked delta.
            let out_bf16_env = std::env::var("QWEN4_GDN_BF16")
                .map(|v| v != "0" && v != "off")
                .unwrap_or(false);
            let convfuse = use_tile_pre
                && conv_k == 4
                && k_dim == 128
                && vdim == 128
                && conv_dim == 2 * nk + nv
                && !out_bf16_env
                && std::env::var("QWEN4_GDN_CONVFUSE")
                    .map(|v| v != "0" && v != "off")
                    .unwrap_or(true);
            if proj_f16.is_some() && !convfuse {
                return Ok(None);
            }
            if convfuse {
                let out = self.empty(vec![t, hv, vdim])?;
                let ns = self.empty(vec![conv_dim, 3])?;
                let smem = (4608 + 4224 + 8448 + 2304 + 2176 + 96 + 2048 + 1152) * 4;
                let proj_mode = if proj_bf.is_some() {
                    1i32
                } else if proj_f16.is_some() {
                    2i32
                } else {
                    0i32
                };
                let kernel_name = match proj_mode {
                    1 => "gdn_qwen4_delta_chunk_tf32_bf16",
                    2 => "gdn_qwen4_delta_chunk_tf32_f16",
                    _ => "gdn_qwen4_delta_chunk_tf32",
                };
                let fc = self.function(kernel_name)?;
                let _ = fc.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                );
                let cfg = LaunchConfig {
                    grid_dim: (hv as u32, (vdim / 64).max(1) as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: smem as u32,
                };
                let (t32, hk32, hv32, s32) = (t as i32, hk as i32, hv as i32, vdim as i32);
                let (qo32, ko32, vo32, ins32) =
                    (0i32, nk as i32, (2 * nk) as i32, conv_dim as i32);
                let use_conv = 1i32;
                let (cd32, ck32) = (conv_dim as i32, conv_k as i32);
                let pbf32 = proj_mode;
                let mut lc = self.launcher(&fc);
                if let Some(pb) = proj_bf {
                    lc.arg(pb);
                } else if let Some(pf) = proj_f16 {
                    lc.arg(pf);
                } else {
                    lc.arg(proj.as_cuda());
                }
                lc.arg(g.as_cuda());
                lc.arg(beta.as_cuda());
                lc.arg(ssm_state.as_cuda());
                lc.arg(ssm_out.as_cuda());
                lc.arg(out.as_cuda());
                lc.arg(&t32);
                lc.arg(&hk32);
                lc.arg(&hv32);
                lc.arg(&s32);
                lc.arg(&qo32);
                lc.arg(&ko32);
                lc.arg(&vo32);
                lc.arg(&ins32);
                lc.arg(&use_conv);
                if let Some(pb) = proj_bf {
                    lc.arg(pb);
                } else if let Some(pf) = proj_f16 {
                    lc.arg(pf);
                } else {
                    lc.arg(proj.as_cuda());
                }
                lc.arg(conv_w.as_cuda());
                lc.arg(conv_state.as_cuda());
                lc.arg(ns.as_cuda());
                lc.arg(&cd32);
                lc.arg(&ck32);
                lc.arg(&pbf32);
                unsafe { lc.launch(cfg) }.map_err(map_err)?;
                let _ = eps;
                return Ok(Some((out, ns)));
            }
            // 1) conv+silu + новый conv-стейт
            let used_y_bf16 = proj_bf.is_some();
            let y = if used_y_bf16 {
                <Self as Backend>::empty_bf16_rows(self, vec![t, conv_dim])?
            } else {
                self.empty(vec![t, conv_dim])?
            };
            let ns = self.empty(vec![conv_dim, conv_k - 1])?;
            let conv_v2 = conv_dim % 4 == 0 && conv_dim >= 4 && conv_k >= 2;
            let fa = self.function(if proj_bf.is_some() {
                "gdn_qwen4_conv_silu_state_v2_bf16"
            } else if conv_v2 {
                "gdn_qwen4_conv_silu_state_v2_f32"
            } else {
                "gdn_qwen4_conv_silu_state_f32"
            })?;
            let (t32, c32, k32) = (t as i32, conv_dim as i32, conv_k as i32);
            let cfg_a = if conv_v2 {
                LaunchConfig {
                    grid_dim: (
                        (t + conv_k - 1) as u32,
                        ((conv_dim / 4 + 255) / 256) as u32,
                        1,
                    ),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }
            } else {
                let total = t * conv_dim + conv_dim * (conv_k - 1);
                LaunchConfig::for_num_elems(total as u32)
            };
            let mut la = self.launcher(&fa);
            if let Some(pb) = proj_bf {
                la.arg(pb);
            } else {
                la.arg(proj.as_cuda());
            }
            la.arg(conv_w.as_cuda());
            la.arg(conv_state.as_cuda());
            if used_y_bf16 {
                la.arg(y.as_cuda_bf16_rows());
            } else {
                la.arg(y.as_cuda());
            }
            la.arg(ns.as_cuda());
            la.arg(&t32);
            la.arg(&c32);
            la.arg(&k32);
            let _prof3 = std::env::var("QWEN4_PROF3").is_ok();
            let mut _pt = std::time::Instant::now();
            unsafe { la.launch(cfg_a) }.map_err(map_err)?;
            if _prof3 {
                let _ = self.stream.synchronize();
                eprintln!("P3 gdn_conv {:.3}", _pt.elapsed().as_secs_f64() * 1e3);
                _pt = std::time::Instant::now();
            }
            // 2) l2norm q/k на месте (первые 2*nk каналов = segs*hd). Для
            // тайлового ядра нормировка встроена в загрузку q/k — отдельное
            // ядро не запускаем.
            let use_tile = vdim == 128 && vdim % 32 == 0 && t >= 32;
            if !use_tile {
                let segs = 2 * hk;
                self.gdn_l2norm_rows(&y, &y, t, k_dim, segs, conv_dim, 1e-6)?;
            }
            // 3) delta-rule по упакованному q|k|v, ssm на месте.
            // Prefill (tile) пишет out bf16 (norm читает bf16) даже при f32 proj.
            let out_bf16 = used_y_bf16
                || (use_tile_pre
                    && conv_dim % 4 == 0
                    && std::env::var("QWEN4_GDN_BF16").is_ok());
            let out = if out_bf16 {
                <Self as Backend>::empty_bf16_rows(self, vec![t, hv, vdim])?
            } else {
                self.empty(vec![t, hv, vdim])?
            };
            let (hk32, hv32, s32) = (hk as i32, hv as i32, vdim as i32);
            let (qo, ko, vo, ins) = (0i32, nk as i32, (2 * nk) as i32, conv_dim as i32);
            let use_v2 = vdim == 128 && vdim % 32 == 0;
            let use_chunk = use_tile
                && !used_y_bf16
                && out_bf16 == false
                && vdim == 128
                && std::env::var("QWEN4_GDN_CHUNK")
                    .map(|v| v != "0" && v != "off")
                    .unwrap_or(true);
            if use_chunk {
                let smem = (4608 + 4224 + 8448 + 2304 + 2176 + 96 + 2048 + 1152) * 4;
                let fc = self.function("gdn_qwen4_delta_chunk_tf32")?;
                let _ = fc.set_attribute(
                    cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    smem as i32,
                );
                let cfg = LaunchConfig {
                    grid_dim: (hv as u32, (vdim / 64).max(1) as u32, 1),
                    block_dim: (512, 1, 1),
                    shared_mem_bytes: smem as u32,
                };
                let (t32, hk32, hv32, s32) = (t as i32, hk as i32, hv as i32, vdim as i32);
                let (qo32, ko32, vo32, ins32) =
                    (0i32, nk as i32, (2 * nk) as i32, conv_dim as i32);
                let mut lc = self.launcher(&fc);
                lc.arg(y.as_cuda());
                lc.arg(g.as_cuda());
                lc.arg(beta.as_cuda());
                lc.arg(ssm_state.as_cuda());
                lc.arg(ssm_out.as_cuda());
                lc.arg(out.as_cuda());
                lc.arg(&t32);
                lc.arg(&hk32);
                lc.arg(&hv32);
                lc.arg(&s32);
                lc.arg(&qo32);
                lc.arg(&ko32);
                lc.arg(&vo32);
                lc.arg(&ins32);
                let use_conv = 0i32;
                let (cd32, ck32) = (conv_dim as i32, conv_k as i32);
                lc.arg(&use_conv);
                lc.arg(y.as_cuda());
                lc.arg(y.as_cuda());
                lc.arg(y.as_cuda());
                lc.arg(ns.as_cuda());
                lc.arg(&cd32);
                lc.arg(&ck32);
                let pbf32 = 0i32;
                lc.arg(&pbf32);
                unsafe { lc.launch(cfg) }.map_err(map_err)?;
                let _ = eps;
                return Ok(Some((out, ns)));
            }
            let fb = self.function(if use_tile && used_y_bf16 {
                "gdn_qwen4_delta_packed_v2_tile_bf16_f32"
            } else if use_tile && out_bf16 {
                "gdn_qwen4_delta_packed_v2_tile_bf16out_f32"
            } else if use_tile {
                "gdn_qwen4_delta_packed_v2_tile_f32"
            } else if use_v2 {
                "gdn_qwen4_delta_packed_v2_f32"
            } else {
                "gdn_qwen4_delta_packed_f32"
            })?;
            let cfg_b = if use_tile {
                // 16 варпов (512 потоков) × 4 строки = 64 строки состояния
                // на блок: q/k-чтение из y дублируется вдвое меньше.
                let rows_per_blk = 64usize;
                let nwarps = rows_per_blk / 4;
                LaunchConfig {
                    grid_dim: (hv as u32, (vdim / rows_per_blk).max(1) as u32, 1),
                    block_dim: ((nwarps * 32) as u32, 1, 1),
                    shared_mem_bytes: (16 * 2 * 8 * 20 * 4
                        + 16 * vdim * 4
                        + 16 * 2 * 4) as u32,
                }
            } else if use_v2 {
                LaunchConfig {
                    grid_dim: (hv as u32, (vdim / 32) as u32, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: ((2 * vdim + 2) * 4) as u32,
                }
            } else {
                LaunchConfig {
                    grid_dim: (hv as u32, (vdim / 16) as u32, 1),
                    block_dim: (128, 1, 1),
                    shared_mem_bytes: ((16 * vdim + 2 * vdim + 2) * 4) as u32,
                }
            };
            let mut lb = self.launcher(&fb);
            if used_y_bf16 {
                lb.arg(y.as_cuda_bf16_rows());
            } else {
                lb.arg(y.as_cuda());
            }
            lb.arg(g.as_cuda());
            lb.arg(beta.as_cuda());
            lb.arg(ssm_state.as_cuda());
            lb.arg(ssm_out.as_cuda());
            if out_bf16 {
                lb.arg(out.as_cuda_bf16_rows());
            } else {
                lb.arg(out.as_cuda());
            }
            lb.arg(&t32);
            lb.arg(&hk32);
            lb.arg(&hv32);
            lb.arg(&s32);
            lb.arg(&qo);
            lb.arg(&ko);
            lb.arg(&vo);
            lb.arg(&ins);
            unsafe { lb.launch(cfg_b) }.map_err(map_err)?;
            if _prof3 {
                let _ = self.stream.synchronize();
                eprintln!("P3 gdn_delta {:.3}", _pt.elapsed().as_secs_f64() * 1e3);
            }
            let _ = eps;
            Ok(Some((out, ns)))
        }

        #[allow(clippy::too_many_arguments)]
        fn moe_group_active_slots(
            &self,
            ids: &Tensor,
            active_e: &Tensor,
            active_offs: &Tensor,
            active_cnt: &Tensor,
            slots: &Tensor,
            total: usize,
            e_count: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(ids)
                || !is_cuda_f32(active_e)
                || !is_cuda_f32(active_offs)
                || !is_cuda_f32(active_cnt)
                || !is_cuda_f32(slots)
            {
                return Ok(false);
            }
            if total == 0 || e_count == 0 || e_count > 256 {
                return Ok(false);
            }
            if ids.numel() < total
                || active_e.numel() < e_count
                || active_offs.numel() < e_count + 1
                || active_cnt.numel() < 1
                || slots.numel() < total
            {
                return Ok(false);
            }
            let f = self.function("moe_group_active_slots_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, e32) = (total as i32, e_count as i32);
            let mut la = self.launcher(&f);
            la.arg(ids.as_cuda());
            la.arg(active_e.as_cuda());
            la.arg(active_offs.as_cuda());
            la.arg(active_cnt.as_cuda());
            la.arg(slots.as_cuda());
            la.arg(&t32);
            la.arg(&e32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn moe_experts_mv_nvfp4_grouped_small(
            &self,
            x: &Tensor,
            bank: &Tensor,
            gs: &Tensor,
            active_e: &Tensor,
            active_offs: &Tensor,
            active_cnt: &Tensor,
            slots: &Tensor,
            y: &Tensor,
            rows: usize,
            k: usize,
            div: usize,
            total: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(x)
                || !is_cuda_f32(gs)
                || !is_cuda_f32(active_e)
                || !is_cuda_f32(active_offs)
                || !is_cuda_f32(active_cnt)
                || !is_cuda_f32(slots)
                || !is_cuda_f32(y)
            {
                return Ok(false);
            }
            if rows == 0 || k == 0 || div == 0 || total == 0 || !k.is_multiple_of(128) {
                return Ok(false);
            }
            let Some(p) = bank.as_cuda_generic_packed() else {
                return Ok(false);
            };
            if p.fmt != 18 {
                return Ok(false);
            }
            let want_rb = crate::dtype::WeightFormat::Nvfp4Rg16.row_bytes(k);
            if p.row_bytes != want_rb || y.numel() < total * rows {
                return Ok(false);
            }
            let need_x = if div == 1 { total * k } else { 1 };
            if x.numel() < need_x && div == 1 {
                return Ok(false);
            }
            // Узкий k (down k=512 → nb=32) даёт всего 1 чанк на lane и
            // 4× больше блоков: варп обрабатывает rpw строк подряд, чтобы
            // не тонуть в планировщике блоков.
            let nb = k >> 4;
            let rpw = if nb < 128 {
                (128 / nb.max(1)).clamp(1, 4)
            } else {
                1
            };
            let f = self.function("moe_experts_mv_nvfp4_grouped_small_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows.div_ceil(8 * rpw) as u32, total as u32, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (r32, k32, rb32, d32, ma32, rpw32) = (
                rows as i32,
                k as i32,
                p.row_bytes as i32,
                div as i32,
                total as i32,
                rpw as i32,
            );
            let mut la = self.launcher(&f);
            la.arg(x.as_cuda());
            la.arg(&p.data);
            la.arg(gs.as_cuda());
            la.arg(active_e.as_cuda());
            la.arg(active_offs.as_cuda());
            la.arg(active_cnt.as_cuda());
            la.arg(slots.as_cuda());
            la.arg(y.as_cuda());
            la.arg(&r32);
            la.arg(&k32);
            la.arg(&rb32);
            la.arg(&d32);
            la.arg(&ma32);
            la.arg(&rpw32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }
        fn ple_gate_sigmoid(
            &self,
            key: &Tensor,
            x: &Tensor,
            norm_key: &Tensor,
            norm_query: &Tensor,
            sig: &Tensor,
            t: usize,
            width: usize,
            h: usize,
            hc: usize,
            eps: f32,
        ) -> Result<bool, BackendError> {
            let x_bf = x.as_cuda_bf16_rows_opt();
            if !is_cuda_f32(key)
                || (!is_cuda_f32(x) && x_bf.is_none())
                || !is_cuda_f32(norm_key)
                || !is_cuda_f32(norm_query)
                || !is_cuda_f32(sig)
            {
                return Ok(false);
            }
            if t == 0 || h == 0 || hc == 0 || width != hc * h || h > 65535 {
                return Ok(false);
            }
            if key.numel() < t * width || x.numel() < t * width
                || norm_key.numel() < width || norm_query.numel() < width
                || sig.numel() < t * hc
            {
                return Ok(false);
            }
            let f = self.function(if x_bf.is_some() {
                "ple_gate_sigmoid_bf16x_f32"
            } else {
                "ple_gate_sigmoid_f32"
            })?;
            let block = h.next_power_of_two().clamp(64, 256);
            let cfg = LaunchConfig {
                grid_dim: (t as u32, hc as u32, 1),
                block_dim: (block as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, w32, h32, hc32) = (t as i32, width as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(key.as_cuda());
            if let Some(xb) = x_bf {
                la.arg(xb);
            } else {
                la.arg(x.as_cuda());
            }
            la.arg(norm_key.as_cuda());
            la.arg(norm_query.as_cuda());
            la.arg(sig.as_cuda());
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&eps);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn ple_scatter_norm(
            &self,
            val: &Tensor,
            sig: &Tensor,
            norm_w: &Tensor,
            normed: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            eps: f32,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(val) || !is_cuda_f32(sig) || !is_cuda_f32(norm_w)
                || !is_cuda_f32(normed)
            {
                return Ok(false);
            }
            let width = hc * h;
            if t == 0 || h == 0 || hc == 0 || h > 65535 {
                return Ok(false);
            }
            if val.numel() < t * h || sig.numel() < t * hc || norm_w.numel() < width
                || normed.numel() < t * width
            {
                return Ok(false);
            }
            let f = self.function("ple_scatter_norm_f32")?;
            let block = h.next_power_of_two().clamp(64, 256);
            let cfg = LaunchConfig {
                grid_dim: (t as u32, hc as u32, 1),
                block_dim: (block as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, h32, hc32) = (t as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(val.as_cuda());
            la.arg(sig.as_cuda());
            la.arg(norm_w.as_cuda());
            la.arg(normed.as_cuda());
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&eps);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn ple_conv_silu_add_res(
            &self,
            normed: &Tensor,
            ring: &Tensor,
            conv_w: &Tensor,
            val: &Tensor,
            sig: &Tensor,
            out: &Tensor,
            t: usize,
            width: usize,
            h: usize,
            hc: usize,
            k: usize,
            dil: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(normed) || !is_cuda_f32(ring) || !is_cuda_f32(conv_w)
                || !is_cuda_f32(val) || !is_cuda_f32(sig) || !is_cuda_f32(out)
            {
                return Ok(false);
            }
            if t == 0 || width != hc * h || k < 2 || dil == 0 || conv_w.numel() < width * k {
                return Ok(false);
            }
            let pad = (k - 1) * dil;
            if ring.numel() < pad * width || normed.numel() < t * width
                || val.numel() < t * h || sig.numel() < t * hc || out.numel() < t * width
            {
                return Ok(false);
            }
            let f = self.function("ple_conv_silu_add_res_f32")?;
            let cfg = LaunchConfig::for_num_elems((t * width) as u32);
            let (t32, w32, h32, hc32, k32, d32) = (
                t as i32,
                width as i32,
                h as i32,
                hc as i32,
                k as i32,
                dil as i32,
            );
            let mut la = self.launcher(&f);
            la.arg(normed.as_cuda());
            la.arg(ring.as_cuda());
            la.arg(conv_w.as_cuda());
            la.arg(val.as_cuda());
            la.arg(sig.as_cuda());
            la.arg(out.as_cuda());
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&k32);
            la.arg(&d32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn rmsnorm_grouped_bf16(
            &self,
            x: &Tensor,
            w: &Tensor,
            y: &Tensor,
            group: usize,
            eps: f32,
            one_plus: bool,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(x) || !is_cuda_f32(w) {
                return Ok(false);
            }
            let Some(yb) = y.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if x.shape().len() != 2 || y.shape() != x.shape() || w.numel() < x.shape()[1] {
                return Ok(false);
            }
            let (rows, width) = (x.shape()[0], x.shape()[1]);
            if group == 0 || !width.is_multiple_of(group) || y.numel() < rows * width {
                return Ok(false);
            }
            let f = self.function("rmsnorm_grouped_bf16_f32")?;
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
            la.arg(yb);
            la.arg(&r32);
            la.arg(&w32);
            la.arg(&g32);
            la.arg(&eps);
            la.arg(&one32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn fp8_bytes_to_f32(
            &self,
            bytes: &[u8],
            rows: usize,
            hd: usize,
            scale: f32,
        ) -> Result<Option<Tensor>, BackendError> {
            if rows == 0 || hd == 0 {
                return Ok(None);
            }
            if bytes.len() != rows * hd {
                return Err(BackendError::Shape(format!(
                    "fp8_bytes_to_f32: {} байт вместо {rows}*{hd}",
                    bytes.len()
                )));
            }
            let src = self.stream.clone_htod(bytes).map_err(map_err)?;
            let out = <Self as Backend>::empty(self, vec![rows, hd])?;
            let f = self.function("ple_e4m3_bytes_scale_f32")?;
            let cfg = LaunchConfig::for_num_elems(bytes.len() as u32);
            let n32 = bytes.len() as i32;
            let mut la = self.launcher(&f);
            la.arg(&src);
            la.arg(out.as_cuda());
            la.arg(&n32);
            la.arg(&scale);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(Some(out))
        }

        fn hc_up_mix_bf16_out(
            &self,
            ds: &Tensor,
            w: &Tensor,
            normed: &Tensor,
            mixed: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            lr: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(ds) || lr != 256 || h == 0 || h % 32 != 0 || hc == 0 || hc > 4 {
                return Ok(false);
            }
            let TensorInner::CudaBF16Rows(wb) = &w.inner else {
                return Ok(false);
            };
            let Some(nb) = normed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(mb) = mixed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let width = hc * h;
            if w.shape() != [width, lr]
                || ds.numel() < t * lr
                || normed.numel() < t * width
                || mixed.numel() < t * h
            {
                return Ok(false);
            }
            let j_iters = if h % 128 == 0 { 4 } else if h % 64 == 0 { 2 } else { 1 };
            let smem = 64 * 264 * 2 + 32 * 264 * 2;
            let f = self.function("hc_up_mix_tile64_bf16_f32")?;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: (
                    t.div_ceil(64) as u32,
                    (h / (j_iters * 32)) as u32,
                    1,
                ),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            let (t32, h32, hc32, lr32, ji32) =
                (t as i32, h as i32, hc as i32, lr as i32, j_iters as i32);
            let mut la = self.launcher(&f);
            la.arg(ds.as_cuda());
            la.arg(wb);
            la.arg(nb);
            la.arg(mb);
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&lr32);
            la.arg(&ji32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn hc_mix_sigmoid_sum_bf16_out(
            &self,
            mix: &Tensor,
            normed: &Tensor,
            mixed: &Tensor,
            t: usize,
            width: usize,
            h: usize,
            hc: usize,
        ) -> Result<bool, BackendError> {
            let (Some(mx), Some(nm)) = (
                mix.as_cuda_bf16_rows_opt(),
                normed.as_cuda_bf16_rows_opt(),
            ) else {
                return Ok(false);
            };
            let Some(out) = mixed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if t == 0 || h == 0 || width != hc * h {
                return Ok(false);
            }
            let total = t * h;
            if mx.len() < t * width || nm.len() < t * width || out.len() < total {
                return Ok(false);
            }
            let f = self.function("hc_mix_sigmoid_sum_bf16out_f32")?;
            let cfg = if h % 4 == 0 {
                LaunchConfig::for_num_elems((total / 4) as u32)
            } else {
                LaunchConfig::for_num_elems(total as u32)
            };
            let (t32, w32, h32, hc32) = (t as i32, width as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(mx);
            la.arg(nm);
            la.arg(out);
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&h32);
            la.arg(&hc32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn cast_to_bf16(&self, x: &Tensor) -> Result<Option<Tensor>, BackendError> {
            if x.is_bf16_rows() {
                return Ok(Some(x.clone()));
            }
            if !is_cuda_f32(x) {
                return Ok(None);
            }
            let n = x.numel();
            let y = <Self as Backend>::empty_bf16_rows(self, x.shape().to_vec())?;
            let f = self.function("cast_f32_bf16")?;
            let cfg = LaunchConfig::for_num_elems(n as u32);
            let n32 = n as i32;
            let mut la = self.launcher(&f);
            la.arg(x.as_cuda());
            la.arg(y.as_cuda_bf16_rows());
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(Some(y))
        }

        fn cast_to_f16_rows(&self, x: &Tensor) -> Result<Option<Tensor>, BackendError> {
            if x.as_cuda_f16_rows_opt().is_some() {
                return Ok(Some(x.clone()));
            }
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(None);
            };
            let n = x.numel();
            let y = self.empty_f16_rows_impl(x.shape().to_vec())?;
            let f = self.function("cast_bf16_f16")?;
            let cfg = LaunchConfig::for_num_elems(n as u32);
            let n32 = n as i32;
            let mut la = self.launcher(&f);
            la.arg(xb);
            la.arg(y.as_cuda_f16_rows());
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(Some(y))
        }

        fn zero_in_place(&self, t: &Tensor) -> Result<bool, BackendError> {
            if !is_cuda_f32(t) {
                return Ok(false);
            }
            self.stream.memset_zeros(t.as_cuda_mut()).map_err(map_err)?;
            Ok(true)
        }

        fn gemm_nt_bf16_out(
            &self,
            a: &Tensor,
            w: &Tensor,
            c: &Tensor,
        ) -> Result<bool, BackendError> {
            let TensorInner::CudaBF16Rows(wb) = &w.inner else {
                return Ok(false);
            };
            let Some(cb) = c.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if !is_cuda_f32(a) && a.as_cuda_bf16_rows_opt().is_none() {
                return Ok(false);
            }
            if a.shape().len() != 2 || w.shape().len() != 2 || c.shape().len() != 2 {
                return Ok(false);
            }
            let (m, k) = (a.shape()[0], a.shape()[1]);
            let n = w.shape()[0];
            if w.shape()[1] != k || c.shape()[0] < m || c.shape()[1] < n {
                return Ok(false);
            }
            self.gemm_nt_bf16_out_impl(a, wb, cb, m, k, n)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn hc_inject_add_bf16res_inv_fromx(
            &self,
            x: &Tensor,
            inject_w: &Tensor,
            block: &Tensor,
            cur_norm_w: &Tensor,
            out: &Tensor,
            inv_out: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            eps: f32,
            next_eps: f32,
        ) -> Result<bool, BackendError> {
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let TensorInner::CudaBF16Rows(ib) = &inject_w.inner else {
                return Ok(false);
            };
            let Some(ob) = out.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if !is_cuda_f32(block)
                || !is_cuda_f32(cur_norm_w)
                || !is_cuda_f32(inv_out)
                || t == 0
                || h != 2048
                || hc != 4
            {
                return Ok(false);
            }
            let width = hc * h;
            if inject_w.shape() != [hc, width]
                || cur_norm_w.numel() < width
                || x.numel() < t * width
                || out.numel() < t * width
                || inv_out.shape() != [t, hc]
                || block.numel() < t * h
            {
                return Ok(false);
            }
            let f = self.function("hc_inject_add_bf16res_inv_fromx_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, h32, hc32) = (t as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(xb);
            la.arg(ib);
            la.arg(block.as_cuda());
            la.arg(cur_norm_w.as_cuda());
            la.arg(ob);
            la.arg(inv_out.as_cuda());
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&eps);
            la.arg(&next_eps);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn hc_down_fromx_ds(
            &self,
            x: &Tensor,
            inv_rms: &Tensor,
            norm_w: &Tensor,
            w_down: &Tensor,
            ds: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            scale: f32,
        ) -> Result<bool, BackendError> {
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let TensorInner::CudaBF16Rows(wb) = &w_down.inner else {
                return Ok(false);
            };
            if !is_cuda_f32(inv_rms)
                || !is_cuda_f32(norm_w)
                || !is_cuda_f32(ds)
                || t == 0
                || h != 2048
                || hc != 4
            {
                return Ok(false);
            }
            let width = hc * h;
            if w_down.shape().len() != 2
                || w_down.shape()[0] != 256
                || w_down.shape()[1] != width
                || x.shape() != [t, width]
                || ds.shape() != [t, 256]
                || inv_rms.numel() < t * hc
                || norm_w.numel() < width
            {
                return Ok(false);
            }
            const SMEM: usize = (64 * 72 + 256 * 72) * 2;
            let f = self.function("hc_down_fromx_bf16_f32")?;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                SMEM as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: (t.div_ceil(64) as u32, 1, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: SMEM as u32,
            };
            let (t32, h32, hc32, lr32) = (t as i32, h as i32, hc as i32, 256i32);
            let mut la = self.launcher(&f);
            la.arg(xb);
            la.arg(inv_rms.as_cuda());
            la.arg(norm_w.as_cuda());
            la.arg(wb);
            la.arg(ds.as_cuda());
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&lr32);
            la.arg(&scale);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn hc_up_mix_fused_m128n64_fromx_bf16_out(
            &self,
            ds: &Tensor,
            w: &Tensor,
            x: &Tensor,
            inv_rms: &Tensor,
            norm_w: &Tensor,
            mixed: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            lr: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(ds)
                || !is_cuda_f32(inv_rms)
                || !is_cuda_f32(norm_w)
                || lr != 256
                || t == 0
                || h == 0
                || h % 64 != 0
                || hc != 4
            {
                return Ok(false);
            }
            let TensorInner::CudaBF16Rows(wb) = &w.inner else {
                return Ok(false);
            };
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(mb) = mixed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let width = hc * h;
            if ds.numel() < t * lr
                || w.shape() != [width, lr]
                || x.numel() < t * width
                || inv_rms.numel() < t * hc
                || norm_w.numel() < width
                || mixed.numel() < t * h
            {
                return Ok(false);
            }
            let mode = std::env::var("QWEN4_HC_UP_KERNEL").unwrap_or_default();
            let (kname, smem, grid) = if mode == "0"
                || mode == "off"
                || mode == "old"
                || h % 512 != 0
            {
                (
                    "hc_up_mix_fused_m128n64_fromx_bf16_f32",
                    (128 * 264 + 64 * 264) * 2,
                    (
                        t.div_ceil(128) as u32,
                        (h / 64).div_ceil(8) as u32,
                        1,
                    ),
                )
            } else {
                (
                    "hc_up_mix_fused_m64n32_fromx_bf16_f32",
                    (64 * 256 + 32 * 256) * 2,
                    (
                        t.div_ceil(64) as u32,
                        (h / 512) as u32,
                        1,
                    ),
                )
            };
            let f = self.function(kname)?;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: grid,
                block_dim: (512, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            let (t32, h32, hc32, lr32) = (t as i32, h as i32, hc as i32, lr as i32);
            let mut la = self.launcher(&f);
            la.arg(ds.as_cuda());
            la.arg(wb);
            la.arg(xb);
            la.arg(inv_rms.as_cuda());
            la.arg(norm_w.as_cuda());
            la.arg(mb);
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&lr32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn hc_up_mix_fused_m64_bf16_out(
            &self,
            ds: &Tensor,
            w: &Tensor,
            normed: &Tensor,
            mixed: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            lr: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(ds) || lr != 256 || t == 0 || h == 0 || h % 64 != 0 {
                return Ok(false);
            }
            let TensorInner::CudaBF16Rows(wb) = &w.inner else {
                return Ok(false);
            };
            let Some(nb) = normed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(mb) = mixed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let width = hc * h;
            if ds.numel() < t * lr
                || w.shape() != [width, lr]
                || normed.numel() < t * width
                || mixed.numel() < t * h
            {
                return Ok(false);
            }
            let smem = (128 * 264 + 64 * 264) * 2;
            let f = self.function("hc_up_mix_fused_m128n64_bf16_f32")?;
            let _ = f.set_attribute(
                cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                smem as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: (t.div_ceil(128) as u32, (h / 64).div_ceil(8) as u32, 1),
                block_dim: (512, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            let (t32, h32, hc32, lr32) = (t as i32, h as i32, hc as i32, lr as i32);
            let mut la = self.launcher(&f);
            la.arg(ds.as_cuda());
            la.arg(wb);
            la.arg(nb);
            la.arg(mb);
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&lr32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn hc_mix_sigmoid_sum_bf16mix(
            &self,
            mix: &Tensor,
            normed: &Tensor,
            mixed: &Tensor,
            t: usize,
            width: usize,
            h: usize,
            hc: usize,
        ) -> Result<bool, BackendError> {
            let Some(mb) = mix.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(nb) = normed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if !is_cuda_f32(mixed) || t == 0 || h == 0 || hc == 0 || width != hc * h {
                return Ok(false);
            }
            if mix.numel() < t * width || normed.numel() < t * width || mixed.numel() < t * h {
                return Ok(false);
            }
            let f = self.function("hc_mix_sigmoid_sum_bf16mix_f32")?;
            let cfg = if h.is_multiple_of(4) {
                LaunchConfig {
                    grid_dim: ((t * h / 4).div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }
            } else {
                LaunchConfig::for_num_elems((t * h) as u32)
            };
            let (t32, w32, h32, hc32) = (t as i32, width as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(mb);
            la.arg(nb);
            la.arg(mixed.as_cuda_mut());
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&h32);
            la.arg(&hc32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn hc_inject_add_bf16_normnext(
            &self,
            normed: &Tensor,
            inject_w: &Tensor,
            x: &Tensor,
            block: &Tensor,
            out: &Tensor,
            next_norm_w: &Tensor,
            next_normed: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            next_eps: f32,
        ) -> Result<bool, BackendError> {
            let Some(norm_bf) = normed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let TensorInner::CudaBF16Rows(wb) = &inject_w.inner else {
                return Ok(false);
            };
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(ob) = out.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(nnb) = next_normed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if !is_cuda_f32(block)
                || !is_cuda_f32(next_norm_w)
                || t == 0
                || h != 2048
                || hc != 4
            {
                return Ok(false);
            }
            let width = hc * h;
            if inject_w.shape() != [hc, width]
                || next_norm_w.numel() < width
                || normed.numel() < t * width
                || x.numel() < t * width
                || out.numel() < t * width
                || next_normed.numel() < t * width
                || block.numel() < t * h
            {
                return Ok(false);
            }
            let f = self.function("hc_inject_add_bf16res_norm_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, h32, hc32) = (t as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(norm_bf);
            la.arg(wb);
            la.arg(xb);
            la.arg(block.as_cuda());
            la.arg(ob);
            la.arg(next_norm_w.as_cuda());
            la.arg(nnb);
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&next_eps);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn hc_inject_add_bf16_normnext_fromx(
            &self,
            x: &Tensor,
            inject_w: &Tensor,
            block: &Tensor,
            cur_norm_w: &Tensor,
            next_norm_w: &Tensor,
            out: &Tensor,
            next_normed: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
            eps: f32,
            next_eps: f32,
        ) -> Result<bool, BackendError> {
            let TensorInner::CudaBF16Rows(wb) = &inject_w.inner else {
                return Ok(false);
            };
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(ob) = out.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(nnb) = next_normed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if !is_cuda_f32(block)
                || !is_cuda_f32(cur_norm_w)
                || !is_cuda_f32(next_norm_w)
                || t == 0
                || h != 2048
                || hc != 4
            {
                return Ok(false);
            }
            let width = hc * h;
            if inject_w.shape() != [hc, width]
                || cur_norm_w.numel() < width
                || next_norm_w.numel() < width
                || x.numel() < t * width
                || out.numel() < t * width
                || next_normed.numel() < t * width
                || block.numel() < t * h
            {
                return Ok(false);
            }
            let f = self.function("hc_inject_add_bf16res_norm_fromx_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, h32, hc32) = (t as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(xb);
            la.arg(wb);
            la.arg(block.as_cuda());
            la.arg(cur_norm_w.as_cuda());
            la.arg(next_norm_w.as_cuda());
            la.arg(ob);
            la.arg(nnb);
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            la.arg(&eps);
            la.arg(&next_eps);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn rmsnorm_grouped_bf16_in(
            &self,
            x: &Tensor,
            w: &Tensor,
            y: &Tensor,
            group: usize,
            eps: f32,
            one_plus: bool,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(w) {
                return Ok(false);
            }
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(yb) = y.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if x.shape().len() != 2 || y.shape() != x.shape() || w.numel() < x.shape()[1] {
                return Ok(false);
            }
            let (rows, width) = (x.shape()[0], x.shape()[1]);
            if group == 0 || !width.is_multiple_of(group) || y.numel() < rows * width {
                return Ok(false);
            }
            let f = self.function("rmsnorm_grouped_bf16in_f32")?;
            let block = group.next_power_of_two().clamp(64, 256);
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, (width / group) as u32, 1),
                block_dim: (block as u32, 1, 1),
                shared_mem_bytes: (block * 4) as u32,
            };
            let (r32, w32, g32) = (rows as i32, width as i32, group as i32);
            let one32 = i32::from(one_plus);
            let mut la = self.launcher(&f);
            la.arg(xb);
            la.arg(w.as_cuda());
            la.arg(yb);
            la.arg(&r32);
            la.arg(&w32);
            la.arg(&g32);
            la.arg(&eps);
            la.arg(&one32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn embed_hc_bf16(
            &self,
            ids: &[u32],
            table: &Tensor,
            out: &Tensor,
            hc: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(table) || hc == 0 || ids.is_empty() {
                return Ok(false);
            }
            let Some(ob) = out.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let (rows, d) = (table.shape()[0], table.shape()[1]);
            if out.numel() != ids.len() * hc * d {
                return Err(BackendError::Shape(format!(
                    "embed_hc_bf16: out {} != {}*{hc}*{d}",
                    out.numel(),
                    ids.len()
                )));
            }
            let idx_dev = self.stream.clone_htod(ids).map_err(map_err)?;
            let f = self.function("embedding_hc_bf16")?;
            let cfg = LaunchConfig {
                grid_dim: (ids.len() as u32, (d as u32).div_ceil(256), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (n32, d32, hc32) = (ids.len() as i32, d as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(&idx_dev);
            la.arg(table.as_cuda());
            la.arg(ob);
            la.arg(&n32);
            la.arg(&d32);
            la.arg(&hc32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn add_f32_to_bf16(
            &self,
            a: &Tensor,
            b: &Tensor,
            out: &Tensor,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(b) {
                return Ok(false);
            }
            let Some(ab) = a.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(ob) = out.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let n = b.numel();
            if a.numel() < n || out.numel() < n || n == 0 {
                return Ok(false);
            }
            let f = self.function("add_f32_to_bf16_f32")?;
            let cfg = LaunchConfig::for_num_elems(n as u32);
            let n32 = n as i32;
            let mut la = self.launcher(&f);
            la.arg(ab);
            la.arg(b.as_cuda());
            la.arg(ob);
            la.arg(&n32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        #[allow(clippy::too_many_arguments)]
        fn hc_inject_add_bf16(
            &self,
            normed: &Tensor,
            inject_w: &Tensor,
            x: &Tensor,
            block: &Tensor,
            out: &Tensor,
            t: usize,
            h: usize,
            hc: usize,
        ) -> Result<bool, BackendError> {
            let Some(norm_bf) = normed.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let TensorInner::CudaBF16Rows(wb) = &inject_w.inner else {
                return Ok(false);
            };
            let Some(xb) = x.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            let Some(ob) = out.as_cuda_bf16_rows_opt() else {
                return Ok(false);
            };
            if !is_cuda_f32(block)
                || t == 0
                || hc == 0
                || hc > 4
                || h == 0
                || !h.is_multiple_of(4)
            {
                return Ok(false);
            }
            let width = hc * h;
            if !width.is_multiple_of(8) || inject_w.shape() != [hc, width] {
                return Ok(false);
            }
            if normed.numel() < t * width
                || x.numel() < t * width
                || out.numel() < t * width
                || block.numel() < t * h
            {
                return Ok(false);
            }
            let f = self.function("hc_inject_add_bf16res_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (t as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (t32, h32, hc32) = (t as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(norm_bf);
            la.arg(wb);
            la.arg(xb);
            la.arg(block.as_cuda());
            la.arg(ob);
            la.arg(&t32);
            la.arg(&h32);
            la.arg(&hc32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

        fn qsa_scores_gemm(
            &self,
            q: &Tensor,
            pooled: &Tensor,
            scores: &Tensor,
            nb: usize,
            sb: usize,
            heads: usize,
            idx_dim: usize,
            scale: f32,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(q) || !is_cuda_f32(pooled) || !is_cuda_f32(scores) {
                return Ok(false);
            }
            if q.shape().len() != 2 || pooled.shape().len() != 2 {
                return Ok(false);
            }
            let rows = q.shape()[0];
            if q.shape()[1] != heads * idx_dim
                || pooled.shape()[1] != idx_dim
                || pooled.shape()[0] < nb
                || nb == 0
                || rows == 0
                || scores.numel() < rows * sb
                || sb < nb
                || idx_dim % 8 != 0
            {
                return Ok(false);
            }
            // pooled [nb, idx_dim] -> bf16 (в пуле); временный score [rows, nb].
            let pooled_bf = self.cast_bf16(pooled)?;
            let tmp = <Self as Backend>::empty(self, vec![rows, nb])?;
            let mut qhead = self.take_pooled_bf16(rows * idx_dim)?;
            let mut ok = true;
            for head in 0..heads {
                let f = self.function("qsa_extract_head_cast_bf16")?;
                let cfg = LaunchConfig::for_num_elems((rows * idx_dim) as u32);
                let (r32, h32, d32, hh32) =
                    (rows as i32, heads as i32, idx_dim as i32, head as i32);
                {
                    let mut la = self.launcher(&f);
                    la.arg(q.as_cuda());
                    la.arg(&mut qhead);
                    la.arg(&r32);
                    la.arg(&h32);
                    la.arg(&d32);
                    la.arg(&hh32);
                    unsafe { la.launch(cfg) }.map_err(map_err)?;
                }
                self.gemm_bf16_rows_raw(&qhead, &pooled_bf, &tmp, rows, idx_dim, nb)?;
                let f2 = self.function("qsa_relu_add_f32")?;
                let cfg2 = LaunchConfig::for_num_elems((rows * nb) as u32);
                let (nb32, sb32, first) =
                    (nb as i32, sb as i32, if head == 0 { 1i32 } else { 0i32 });
                let mut la = self.launcher(&f2);
                la.arg(tmp.as_cuda());
                la.arg(scores.as_cuda());
                la.arg(&r32);
                la.arg(&nb32);
                la.arg(&sb32);
                la.arg(&scale);
                la.arg(&first);
                unsafe { la.launch(cfg2) }.map_err(map_err)?;
            }
            let _ = &mut ok;
            self.pool_a_scratch(KernA::BF16(qhead));
            self.pool_a_scratch(KernA::BF16(pooled_bf));
            Ok(true)
        }

        fn qsa_mask_dense(
            &self,
            sel: &Tensor,
            mask: &Tensor,
            rows: usize,
            row0: usize,
            tkv: usize,
            pos0_abs: usize,
            ratio: usize,
            topk: usize,
        ) -> Result<(), BackendError> {
            if !is_cuda_f32(sel) || !is_cuda_f32(mask) || rows == 0 || tkv == 0 {
                return Err(BackendError::UnsupportedFormat(
                    "qsa_mask_dense: нужны f32 CUDA sel/mask".into(),
                ));
            }
            if mask.numel() < (row0 + rows) * tkv || sel.numel() < rows * topk {
                return Err(BackendError::Shape(format!(
                    "qsa_mask_dense: mask {} sel {} rows={rows} row0={row0} tkv={tkv}",
                    mask.numel(),
                    sel.numel()
                )));
            }
            let f = self.function("qsa_mask_dense_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (r32, r032, t32, p32, rat32, tk32) = (
                rows as i32,
                row0 as i32,
                tkv as i32,
                pos0_abs as i32,
                ratio as i32,
                topk as i32,
            );
            let mut la = self.launcher(&f);
            la.arg(sel.as_cuda());
            la.arg(mask.as_cuda());
            la.arg(&r32);
            la.arg(&r032);
            la.arg(&t32);
            la.arg(&p32);
            la.arg(&rat32);
            la.arg(&tk32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
        }

        fn qsa_mask_bits_dense(
            &self,
            sel: &Tensor,
            bits: &Tensor,
            rows: usize,
            row0: usize,
            tkv: usize,
            words: usize,
            pos0_abs: usize,
            ratio: usize,
            topk: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(sel) || !is_cuda_f32(bits) || rows == 0 || tkv == 0 || words == 0 {
                return Ok(false);
            }
            if bits.numel() < (row0 + rows) * words || sel.numel() < rows * topk {
                return Ok(false);
            }
            let smem = words * 4;
            if smem > 48 * 1024 {
                return Ok(false);
            }
            let f = self.function("qsa_mask_bits_dense_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem as u32,
            };
            let (r32, r032, t32, w32, p32, rat32, tk32) = (
                rows as i32,
                row0 as i32,
                tkv as i32,
                words as i32,
                pos0_abs as i32,
                ratio as i32,
                topk as i32,
            );
            let mut la = self.launcher(&f);
            la.arg(sel.as_cuda());
            la.arg(bits.as_cuda_mut());
            la.arg(&r32);
            la.arg(&r032);
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&p32);
            la.arg(&rat32);
            la.arg(&tk32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn qsa_mask_bits_causal(
            &self,
            bits: &Tensor,
            rows: usize,
            row0: usize,
            tkv: usize,
            words: usize,
            pos0_abs: usize,
        ) -> Result<bool, BackendError> {
            if !is_cuda_f32(bits) || rows == 0 || tkv == 0 || words == 0 {
                return Ok(false);
            }
            if bits.numel() < (row0 + rows) * words {
                return Ok(false);
            }
            let f = self.function("qsa_mask_bits_causal_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (r32, r032, t32, w32, p32) = (
                rows as i32,
                row0 as i32,
                tkv as i32,
                words as i32,
                pos0_abs as i32,
            );
            let mut la = self.launcher(&f);
            la.arg(bits.as_cuda_mut());
            la.arg(&r32);
            la.arg(&r032);
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&p32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            Ok(true)
        }

        fn qsa_mask_causal(
            &self,
            mask: &Tensor,
            rows: usize,
            row0: usize,
            tkv: usize,
            pos0_abs: usize,
        ) -> Result<(), BackendError> {
            if !is_cuda_f32(mask) {
                return Err(BackendError::UnsupportedFormat(
                    "qsa_mask_causal: нужен f32 CUDA mask".into(),
                ));
            }
            if mask.numel() < (row0 + rows) * tkv {
                return Err(BackendError::Shape(format!(
                    "qsa_mask_causal: mask {} rows={rows} row0={row0} tkv={tkv}",
                    mask.numel()
                )));
            }
            let f = self.function("qsa_mask_causal_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (rows as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let (r32, r032, t32, p32) = (
                rows as i32,
                row0 as i32,
                tkv as i32,
                pos0_abs as i32,
            );
            let mut la = self.launcher(&f);
            la.arg(mask.as_cuda_mut());
            la.arg(&r32);
            la.arg(&r032);
            la.arg(&t32);
            la.arg(&p32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
        }

        fn hc_mix_sigmoid_sum(
            &self,
            mix: &Tensor,
            normed: &Tensor,
            mixed: &Tensor,
            t: usize,
            width: usize,
            h: usize,
            hc: usize,
        ) -> Result<bool, BackendError> {
            let norm_bf = normed.as_cuda_bf16_rows_opt();
            if !is_cuda_f32(mix)
                || (!is_cuda_f32(normed) && norm_bf.is_none())
                || !is_cuda_f32(mixed)
            {
                return Ok(false);
            }
            if t == 0 || h == 0 || hc == 0 || width != hc * h {
                return Ok(false);
            }
            if mix.numel() < t * width || normed.numel() < t * width || mixed.numel() < t * h {
                return Ok(false);
            }
            let f = self.function(if norm_bf.is_some() {
                "hc_mix_sigmoid_sum_normbf16_f32"
            } else {
                "hc_mix_sigmoid_sum_f32"
            })?;
            let cfg = if h.is_multiple_of(4) {
                LaunchConfig {
                    grid_dim: ((t * h / 4).div_ceil(256) as u32, 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                }
            } else {
                LaunchConfig::for_num_elems((t * h) as u32)
            };
            let (t32, w32, h32, hc32) = (t as i32, width as i32, h as i32, hc as i32);
            let mut la = self.launcher(&f);
            la.arg(mix.as_cuda());
            if let Some(nb) = norm_bf {
                la.arg(nb);
            } else {
                la.arg(normed.as_cuda());
            }
            la.arg(mixed.as_cuda_mut());
            la.arg(&t32);
            la.arg(&w32);
            la.arg(&h32);
            la.arg(&hc32);
            unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)?;
            Ok(true)
        }

    };
}
