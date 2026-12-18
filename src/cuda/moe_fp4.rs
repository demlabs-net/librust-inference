//! Групповой prefill-MoE Qwen4 на собственном FP4-MMA ядре
//! (`31_moe_fp4_mma.cu.inc`): веса читаются из банка `nvfp4_rg16` напрямую,
//! без per-expert cuBLASLtMatmul, без M-паддинга до 128 и тайловых скейлов.
//! Активации квантизуются тем же ModelOpt-квантизатором; скейлы — в простой
//! построчной раскладке. При любой неподходящей форме возвращает Ok(false)
//! — вызывающий идёт прежним cuBLASLt-путём.

use super::lt::ensure_u8;
use super::*;
use crate::dtype::WeightFormat;
use cudarc::driver::CudaSlice;

const MF_SMEM_BYTES: usize = 78_848; // 2 стадии по 39 424 Б (BM192×BN256×BK128)

impl CudaBackend {
    fn moe_fp4_mma_enabled(&self) -> bool {
        if std::env::var("QWEN4_MOE_FP4MMA").is_ok_and(|v| v == "0" || v == "off") {
            return false;
        }
        if std::env::var("QWEN4_MOE_LT_BF16OUT").is_ok_and(|v| v == "0" || v == "off") {
            return false;
        }
        true
    }

    pub(super) fn moe_experts_nvfp4_fp4mma(
        &self,
        req: &crate::backend::MoeLtRequest<'_>,
        lt: &mut lt::LtState,
    ) -> Result<bool, BackendError> {
        if !self.moe_fp4_mma_enabled() {
            return Ok(false);
        }
        let (h, inter, e_count, total, t, top_k) =
            (req.h, req.inter, req.e_count, req.total, req.t, req.top_k);
        if t == 0
            || total != t * top_k
            || e_count == 0
            || h == 0
            || inter == 0
            || req.offs_host.len() != e_count + 1
        {
            return Ok(false);
        }
        // Ядро: стадии BK=128, блок N=256, M-плитка 192; формы Qwen4
        // (2048/512) удовлетворяют, остальные — в старый путь.
        if h % 128 != 0 || inter % 128 != 0 || h % 256 != 0 || inter % 256 != 0 {
            return Ok(false);
        }
        let rb_g = WeightFormat::Nvfp4Rg16.row_bytes(h);
        let rb_d = WeightFormat::Nvfp4Rg16.row_bytes(inter);
        let Some(gp) = req.gate_bank.as_cuda_generic_packed() else {
            return Ok(false);
        };
        let Some(up) = req.up_bank.as_cuda_generic_packed() else {
            return Ok(false);
        };
        let Some(dp) = req.down_bank.as_cuda_generic_packed() else {
            return Ok(false);
        };
        if gp.fmt != 18
            || up.fmt != 18
            || dp.fmt != 18
            || gp.row_bytes != rb_g
            || up.row_bytes != rb_g
            || dp.row_bytes != rb_d
            || gp.data.len() < e_count * inter * rb_g
            || up.data.len() < e_count * inter * rb_g
            || dp.data.len() < e_count * h * rb_d
        {
            return Ok(false);
        }
        if !is_cuda_f32(req.gate_gs)
            || !is_cuda_f32(req.up_gs)
            || !is_cuda_f32(req.down_gs)
            || req.gate_gs.numel() != e_count
            || req.up_gs.numel() != e_count
            || req.down_gs.numel() != e_count
        {
            return Ok(false);
        }

        // Таблица M-плиток: [e, row_start, m_valid, 0] на плитку ≤192.
        let mut tiles_vec: Vec<f32> = Vec::new();
        for e in 0..e_count {
            let start = req.offs_host[e];
            let m = req.offs_host[e + 1] - start;
            let mut m0 = 0usize;
            while m0 < m {
                let mv = (m - m0).min(192);
                tiles_vec.push(e as f32);
                tiles_vec.push((start + m0) as f32);
                tiles_vec.push(mv as f32);
                tiles_vec.push(0.0);
                m0 += 192;
            }
        }
        if tiles_vec.is_empty() {
            return Ok(false);
        }
        let prof3 = std::env::var("QWEN4_PROF3").is_ok();
        let mut pt = std::time::Instant::now();
        macro_rules! p3mark {
            ($label:expr) => {
                if prof3 {
                    let _ = self.stream.synchronize();
                    eprintln!("P3 mf_{} {:.3}", $label, pt.elapsed().as_secs_f64() * 1e3);
                    pt = std::time::Instant::now();
                }
            };
        }
        let num_tiles = tiles_vec.len() / 4;
        {
            let need = tiles_vec.len();
            let slot = &mut lt.scratch.tiles;
            if slot.as_ref().map(|s| s.len()).unwrap_or(0) < need {
                *slot = Some(self.stream.alloc_zeros::<f32>(need).map_err(map_err)?);
            }
            self.stream
                .memcpy_htod(&tiles_vec, slot.as_mut().unwrap())
                .map_err(map_err)?;
        }

        let bk_g = h / 16;
        let bk_d = inter / 16;
        {
            let sc = &mut lt.scratch;
            ensure_u8(&mut sc.q_tokens, &self.stream, t * (h / 2), false)?;
            ensure_u8(&mut sc.s_tokens, &self.stream, t * bk_g, false)?;
            ensure_u8(&mut sc.q_group_g, &self.stream, total * (h / 2), false)?;
            ensure_u8(&mut sc.s_group_g, &self.stream, total * bk_g, false)?;
            ensure_u8(&mut sc.q_group_u, &self.stream, total * (h / 2), false)?;
            ensure_u8(&mut sc.s_group_u, &self.stream, total * bk_g, false)?;
            ensure_u8(&mut sc.q_down, &self.stream, total * (inter / 2), false)?;
            ensure_u8(&mut sc.s_down, &self.stream, total * bk_d, false)?;
        }

        p3mark!("prep");
        let share_gu = req.gate_input_scale == req.up_input_scale;
        let gate_up_fused = share_gu
            && std::env::var("QWEN4_MOE_GATEUP_FUSE")
                .map(|v| v != "0" && v != "off")
                .unwrap_or(true);
        let gate_y_opt = if gate_up_fused {
            None
        } else {
            Some(<Self as Backend>::empty_bf16_rows(self, vec![total, inter])?)
        };
        let down_y = <Self as Backend>::empty_bf16_rows(self, vec![total, h])?;
        let share_gu0 = req.gate_input_scale == req.up_input_scale;
        let gate_up_fused0 = share_gu0
            && std::env::var("QWEN4_MOE_GATEUP_FUSE")
                .map(|v| v != "0" && v != "off")
                .unwrap_or(true);
        {
            let sc = &lt.scratch;
            let q_tok = sc.q_tokens.as_ref().unwrap();
            let s_tok = sc.s_tokens.as_ref().unwrap();
            self.lt_quant_rows(req.x, q_tok, s_tok, t, h, req.gate_input_scale)?;
            if !gate_up_fused0 {
                self.lt_gather_simple(
                    q_tok,
                    s_tok,
                    req.slots,
                    sc.q_group_g.as_ref().unwrap(),
                    sc.s_group_g.as_ref().unwrap(),
                    total,
                    h,
                    top_k,
                )?;
            }
            if !share_gu0 {
                self.lt_quant_rows(req.x, q_tok, s_tok, t, h, req.up_input_scale)?;
                self.lt_gather_simple(
                    q_tok,
                    s_tok,
                    req.slots,
                    sc.q_group_u.as_ref().unwrap(),
                    sc.s_group_u.as_ref().unwrap(),
                    total,
                    h,
                    top_k,
                )?;
            }
        }
        p3mark!("quant");

        // gate + up по своим банкам (одна и та же группировка активаций).
        if gate_up_fused {
            let sc = &lt.scratch;
            let tiles = sc.tiles.as_ref().unwrap();
            let qg = sc.q_group_g.as_ref().unwrap();
            let sg = sc.s_group_g.as_ref().unwrap();
            let gate_gs = req.gate_gs.as_cuda();
            let up_gs = req.up_gs.as_cuda();
            let q_tok = sc.q_tokens.as_ref().unwrap();
            let s_tok = sc.s_tokens.as_ref().unwrap();
            self.launch_moe_fp4_mma_gate_up_silu(
                q_tok,
                s_tok,
                &gp.data,
                &up.data,
                gate_gs,
                up_gs,
                tiles,
                req.slots.as_cuda(),
                top_k,
                sc.q_down.as_ref().unwrap(),
                sc.s_down.as_ref().unwrap(),
                num_tiles,
                e_count,
                inter,
                h,
                rb_g,
                req.gate_input_scale,
                req.up_input_scale,
                req.down_input_scale,
            )?;
            p3mark!("gateup");
        } else {
            let gate_y = gate_y_opt.as_ref().unwrap();
            let sc = &lt.scratch;
            let tiles = sc.tiles.as_ref().unwrap();
            let qg = sc.q_group_g.as_ref().unwrap();
            let sg = sc.s_group_g.as_ref().unwrap();
            let (qu, su) = if share_gu {
                (qg, sg)
            } else {
                (
                    sc.q_group_u.as_ref().unwrap(),
                    sc.s_group_u.as_ref().unwrap(),
                )
            };
            let gate_gs = req.gate_gs.as_cuda();
            let up_gs = req.up_gs.as_cuda();
            self.launch_moe_fp4_mma(
                qg,
                sg,
                &gp.data,
                gate_gs,
                tiles,
                gate_y,
                num_tiles,
                e_count,
                inter,
                h,
                rb_g,
                req.gate_input_scale,
            )?;
            p3mark!("gate");
            let q_down = sc.q_down.as_ref().unwrap();
            let s_down = sc.s_down.as_ref().unwrap();
            self.launch_moe_fp4_mma_up_silu(
                qu,
                su,
                &up.data,
                up_gs,
                tiles,
                gate_y,
                q_down,
                s_down,
                num_tiles,
                e_count,
                inter,
                h,
                rb_g,
                req.up_input_scale,
                req.down_input_scale,
            )?;
            p3mark!("up");
        }

        // down по банку [E, h, inter].
        {
            let sc = &lt.scratch;
            let down_gs = req.down_gs.as_cuda();
            self.launch_moe_fp4_mma(
                sc.q_down.as_ref().unwrap(),
                sc.s_down.as_ref().unwrap(),
                &dp.data,
                down_gs,
                sc.tiles.as_ref().unwrap(),
                &down_y,
                num_tiles,
                e_count,
                h,
                inter,
                rb_d,
                req.down_input_scale,
            )?;
        }
        p3mark!("down");
        if !self.lt_finish_combine(req, &down_y)? {
            return Ok(false);
        }
        p3mark!("combine");
        Ok(true)
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_fp4_mma(
        &self,
        act_q: &CudaSlice<u8>,
        act_s: &CudaSlice<u8>,
        w: &CudaSlice<u8>,
        gs: &CudaSlice<f32>,
        tiles: &CudaSlice<f32>,
        out: &Tensor,
        n_tiles: usize,
        e_count: usize,
        rows: usize,
        k: usize,
        row_bytes: usize,
        input_scale: f32,
    ) -> Result<(), BackendError> {
        let f = self.function("moe_fp4_grouped_gemm_bf16")?;
        let _ = f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            MF_SMEM_BYTES as i32,
        );
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(256) as u32, n_tiles as u32, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: MF_SMEM_BYTES as u32,
        };
        let (ec32, rows32, k32, rb32) = (
            e_count as i32,
            rows as i32,
            k as i32,
            row_bytes as i32,
        );
        let mut la = self.launcher(&f);
        la.arg(act_q);
        la.arg(act_s);
        la.arg(w);
        la.arg(gs);
        la.arg(tiles);
        la.arg(out.as_cuda_bf16_rows());
        la.arg(&ec32);
        la.arg(&rows32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&input_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_fp4_mma_up_silu(
        &self,
        act_q: &CudaSlice<u8>,
        act_s: &CudaSlice<u8>,
        w: &CudaSlice<u8>,
        gs: &CudaSlice<f32>,
        tiles: &CudaSlice<f32>,
        gate_y: &Tensor,
        q_out: &CudaSlice<u8>,
        s_out: &CudaSlice<u8>,
        n_tiles: usize,
        e_count: usize,
        rows: usize,
        k: usize,
        row_bytes: usize,
        input_scale: f32,
        out_scale: f32,
    ) -> Result<(), BackendError> {
        let f = self.function("moe_fp4_grouped_gemm_up_silu_bf16")?;
        let _ = f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            MF_SMEM_BYTES as i32,
        );
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(256) as u32, n_tiles as u32, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: MF_SMEM_BYTES as u32,
        };
        let (ec32, rows32, k32, rb32) = (
            e_count as i32,
            rows as i32,
            k as i32,
            row_bytes as i32,
        );
        let mut la = self.launcher(&f);
        la.arg(act_q);
        la.arg(act_s);
        la.arg(w);
        la.arg(gs);
        la.arg(tiles);
        la.arg(gate_y.as_cuda_bf16_rows());
        la.arg(q_out);
        la.arg(s_out);
        la.arg(&ec32);
        la.arg(&rows32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&input_scale);
        la.arg(&out_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn launch_moe_fp4_mma_gate_up_silu(
        &self,
        act_q: &CudaSlice<u8>,
        act_s: &CudaSlice<u8>,
        gate_w: &CudaSlice<u8>,
        up_w: &CudaSlice<u8>,
        gate_gs: &CudaSlice<f32>,
        up_gs: &CudaSlice<f32>,
        tiles: &CudaSlice<f32>,
        slots: &CudaSlice<f32>,
        top_k: usize,
        q_out: &CudaSlice<u8>,
        s_out: &CudaSlice<u8>,
        n_tiles: usize,
        e_count: usize,
        rows: usize,
        k: usize,
        row_bytes: usize,
        gate_input_scale: f32,
        up_input_scale: f32,
        down_input_scale: f32,
    ) -> Result<(), BackendError> {
        let f = self.function("moe_fp4_grouped_gemm_gate_up_silu_bf16")?;
        let _ = f.set_attribute(
            cudarc::driver::sys::CUfunction_attribute_enum::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
            MF_SMEM_BYTES as i32,
        );
        let cfg = LaunchConfig {
            grid_dim: (rows.div_ceil(128) as u32, n_tiles as u32, 1),
            block_dim: (512, 1, 1),
            shared_mem_bytes: MF_SMEM_BYTES as u32,
        };
        let (ec32, rows32, k32, rb32, tk32) = (
            e_count as i32,
            rows as i32,
            k as i32,
            row_bytes as i32,
            top_k as i32,
        );
        let mut la = self.launcher(&f);
        la.arg(act_q);
        la.arg(act_s);
        la.arg(gate_w);
        la.arg(up_w);
        la.arg(gate_gs);
        la.arg(up_gs);
        la.arg(tiles);
        la.arg(slots);
        la.arg(&tk32);
        la.arg(q_out);
        la.arg(s_out);
        la.arg(&ec32);
        la.arg(&rows32);
        la.arg(&k32);
        la.arg(&rb32);
        la.arg(&gate_input_scale);
        la.arg(&up_input_scale);
        la.arg(&down_input_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lt_gather_simple(
        &self,
        qsrc: &CudaSlice<u8>,
        ssrc: &CudaSlice<u8>,
        slots: &Tensor,
        qout: &CudaSlice<u8>,
        sout: &CudaSlice<u8>,
        total: usize,
        k: usize,
        div: usize,
    ) -> Result<(), BackendError> {
        let f = self.function("nvfp4_gather_quant_simple")?;
        let cfg = LaunchConfig {
            grid_dim: (total as u32, 1, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        let (t32, k32, d32) = (total as i32, k as i32, div as i32);
        let mut la = self.launcher(&f);
        la.arg(qsrc);
        la.arg(ssrc);
        la.arg(slots.as_cuda());
        la.arg(qout);
        la.arg(sout);
        la.arg(&t32);
        la.arg(&k32);
        la.arg(&d32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn lt_silu_simple(
        &self,
        gate: &Tensor,
        up: &Tensor,
        qout: &CudaSlice<u8>,
        sout: &CudaSlice<u8>,
        nrows: usize,
        k: usize,
        input_scale: f32,
    ) -> Result<(), BackendError> {
        let bk = k / 16;
        let block = if bk >= 128 {
            128usize
        } else {
            bk.next_power_of_two().clamp(32, 128)
        };
        let f = self.function("lt_silu_quant_rows_bf16_simple_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (nrows as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: 0,
        };
        let (n32, k32) = (nrows as i32, k as i32);
        let mut la = self.launcher(&f);
        la.arg(gate.as_cuda_bf16_rows());
        la.arg(up.as_cuda_bf16_rows());
        la.arg(qout);
        la.arg(sout);
        la.arg(&n32);
        la.arg(&k32);
        la.arg(&input_scale);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }
}
