//! GDN (gated delta net): ворота, свёртки, дельта-правило, состояния — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

use super::*;

impl CudaBackend {
    /// Bulk-fused GDN (conv → silu → split → l2norm) на B строк: состояние
    /// свёртки стопкой [b, c, K-1], один запуск на все строки. Снимает
    /// по-слотовые мелкие запуски, которые при B=2 съедали 164 мс из 170 мс
    /// пакетного шага (docs/plugin-platform-plan.md, раздел bulk-пакета).
    pub fn gdn_conv_silu_rows(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
        rows: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let c = w.shape()[0];
        let k = w.shape()[1];
        let y = self.zeros(vec![rows, c])?;
        let ns = self.zeros(vec![rows, c, k - 1])?;
        let f = self.function("gdn_conv_silu_rows_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (c.div_ceil(256) as u32, 1, rows as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (c32, k32) = (c as i32, k as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(ns.as_cuda_mut());
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok((y, ns))
    }

    /// Bulk delta-rule GDN: B слотов за ОДИН запуск (`grid.z` = слот).
    /// Вход — пакетный QKV [b, T, cq] (q/k/v срезами по смещениям), стейты
    /// слотов — массив указателей (у слотов свои тензоры). Пишет прямо в
    /// `out` [1, b, inner] со шагом `out_stride` — лишней копии нет.
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_delta_rule_slots(
        &self,
        qkv: &Tensor,
        q_off: usize,
        k_off: usize,
        v_off: usize,
        in_stride: usize,
        gate: &Tensor,
        beta: &Tensor,
        states: &cudarc::driver::CudaSlice<u64>,
        out: &Tensor,
        out_stride: usize,
        slots: usize,
        t: usize,
        hk: usize,
        hv: usize,
    ) -> Result<(), BackendError> {
        if hv == 0 || t == 0 || slots == 0 {
            return Err(BackendError::Shape(format!(
                "gdn_delta_rule_slots: пустые размерности (slots={slots} t={t} hv={hv})"
            )));
        }
        let f = self.function("gdn_delta_rule_slots_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (8, hv as u32, slots as u32),
            block_dim: (32, 16, 1),
            shared_mem_bytes: 0,
        };
        let (qo, ko, vo) = (q_off as i32, k_off as i32, v_off as i32);
        let (is, os) = (in_stride as i32, out_stride as i32);
        let (t32, hk32, hv32) = (t as i32, hk as i32, hv as i32);
        let mut la = self.launcher(&f);
        la.arg(qkv.as_cuda());
        la.arg(&qo);
        la.arg(&ko);
        la.arg(&vo);
        la.arg(&is);
        la.arg(gate.as_cuda());
        la.arg(beta.as_cuda());
        la.arg(out.as_cuda_mut());
        la.arg(&os);
        la.arg(states);
        la.arg(&t32);
        la.arg(&hk32);
        la.arg(&hv32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    /// Bulk-свёртка GDN: B строк за ОДИН запуск, состояние свёртки каждого
    /// слота сдвигается НА МЕСТЕ (массив указателей). x [b, c] — строка
    /// пакета, y [b, c] — conv+silu без нормировки.
    pub fn gdn_conv_silu_slots(
        &self,
        x: &Tensor,
        w: &Tensor,
        states: &cudarc::driver::CudaSlice<u64>,
        y: &Tensor,
        rows: usize,
        c: usize,
        k: usize,
    ) -> Result<(), BackendError> {
        if rows == 0 || c == 0 || k < 2 {
            return Err(BackendError::Shape(format!(
                "gdn_conv_silu_slots: размерности (rows={rows} c={c} k={k})"
            )));
        }
        let f = self.function("gdn_conv_silu_slots_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (c.div_ceil(256) as u32, 1, rows as u32),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let (c32, k32) = (c as i32, k as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(states);
        la.arg(y.as_cuda_mut());
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

    /// L2-нормировка по отрезкам длины `hd` в каждой из `rows` строк шага
    /// `stride` (x и y могут совпадать — элемент читается до записи).
    #[allow(clippy::too_many_arguments)]
    pub fn gdn_l2norm_rows(
        &self,
        x: &Tensor,
        y: &Tensor,
        rows: usize,
        hd: usize,
        segs: usize,
        stride: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        if rows == 0 || hd == 0 || segs == 0 {
            return Err(BackendError::Shape(format!(
                "gdn_l2norm_rows: размерности (rows={rows} hd={hd} segs={segs})"
            )));
        }
        let f = self.function("gdn_l2norm_rows_f32")?;
        let block = hd.next_power_of_two().clamp(32, 256);
        let cfg = LaunchConfig {
            grid_dim: (segs as u32, rows as u32, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block * 4) as u32,
        };
        let (hd32, sg32, st32) = (hd as i32, segs as i32, stride as i32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(&hd32);
        la.arg(&sg32);
        la.arg(&st32);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(())
    }

}

macro_rules! cuda_backend_gdn {
    () => {

    fn gdn_gates(
        &self,
        ba: &Tensor,
        dt_bias: &Tensor,
        a: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let shape = ba.shape().to_vec();
        let last = *shape
            .last()
            .ok_or_else(|| BackendError::Shape("gdn_gates: пустой вход".into()))?;
        if last % 2 != 0 {
            return Err(BackendError::Shape(format!(
                "gdn_gates: последняя ось {last} не 2·Hv"
            )));
        }
        let h = last / 2;
        let n = ba.numel() / 2;
        let mut out_shape = shape;
        let l = out_shape.len();
        out_shape[l - 1] = h;
        let g = self.zeros(out_shape.clone())?;
        let b = self.zeros(out_shape)?;
        let f = self.function("gdn_gates_f32")?;
        let cfg = LaunchConfig::for_num_elems(n as u32);
        let mut la = self.launcher(&f);
        la.arg(ba.as_cuda());
        la.arg(dt_bias.as_cuda());
        la.arg(a.as_cuda());
        la.arg(g.as_cuda_mut());
        la.arg(b.as_cuda_mut());
        let (n32, h32) = (n as i32, h as i32);
        la.arg(&n32);
        la.arg(&h32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok((g, b))
    }

    /// GDN causal depthwise conv (составной путь t>1: conv → silu → split →
    /// l2norm). На CUDA раньше не было — дефолтный Backend гонял 37 МБ на
    /// слой через хост, и весь префилл упирался в 23 мс/слой.
    fn gdn_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let c = w.shape()[0];
        let k = w.shape()[1];
        if k < 2 {
            return Err(BackendError::Shape(format!("gdn_conv: свёртка k={k} < 2")));
        }
        let t = x.numel() / c;
        let y = self.zeros(x.shape().to_vec())?;
        let ns = self.zeros(vec![c, k - 1])?;
        let f = self.function("gdn_conv_seq_f32")?;
        let cfg = LaunchConfig::for_num_elems((t * c) as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        let (t32, c32, k32) = (t as i32, c as i32, k as i32);
        la.arg(&t32);
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        let f2 = self.function("gdn_conv_state_f32")?;
        let cfg2 = LaunchConfig::for_num_elems((c * (k - 1)) as u32);
        let mut la2 = self.launcher(&f2);
        la2.arg(x.as_cuda());
        la2.arg(state.as_cuda());
        la2.arg(ns.as_cuda_mut());
        la2.arg(&t32);
        la2.arg(&c32);
        la2.arg(&k32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok((y, ns))
    }

    /// Bulk-хвост GDN на B слотов: conv+silu со стейтами на месте (в самом
    /// пакетном буфере) → l2norm q/k по головам → delta-rule со стейтами
    /// массивом указателей. Три запуска на слой на весь пакет вместо
    /// 2·B мелких (замер: по-слотовая секция при B=2 164 мс против 26 мс).
    fn gdn_batch_tail(
        &self,
        qkv: &Tensor,
        conv_w: &Tensor,
        conv_states: &[&Tensor],
        ssm_states: &[&Tensor],
        gate: &Tensor,
        beta: &Tensor,
        out: &Tensor,
        geom: &GdnBatchGeom,
    ) -> Result<bool, BackendError> {
        let b = conv_states.len();
        // S=128 — геометрия ядра; остальное уходит на по-слотовый путь.
        if b == 0 || ssm_states.len() != b || geom.s != 128 {
            return Ok(false);
        }
        let y = qkv.view(vec![b, geom.cq]);
        let conv_ptrs = self.ptr_array(conv_states)?;
        let ssm_ptrs = self.ptr_array(ssm_states)?;
        self.gdn_conv_silu_slots(&y, conv_w, &conv_ptrs, &y, b, geom.cq, geom.k)?;
        self.gdn_l2norm_rows(&y, &y, b, geom.s, 2 * geom.hk, geom.cq, geom.eps)?;
        self.gdn_delta_rule_slots(
            &y,
            0,
            geom.qk,
            2 * geom.qk,
            geom.cq,
            gate,
            beta,
            &ssm_ptrs,
            out,
            geom.inner,
            b,
            1,
            geom.hk,
            geom.hv,
        )?;
        Ok(true)
    }

    /// L2-нормировка по отрезкам длины hd (out-of-place, как CPU-эталон).
    fn gdn_l2norm(&self, x: &Tensor, hd: usize, eps: f32) -> Result<Tensor, BackendError> {
        let n = x.numel();
        if hd == 0 || !n.is_multiple_of(hd) {
            return Err(BackendError::Shape(format!(
                "gdn_l2norm: hd={hd} не делит numel={n}"
            )));
        }
        let y = self.zeros(x.shape().to_vec())?;
        let f = self.function("gdn_l2norm_out_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((n / hd) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(&eps);
        let hd32 = hd as i32;
        la.arg(&hd32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn gdn_conv_silu_split_norm(
        &self,
        x: &Tensor,
        w: &Tensor,
        state: &Tensor,
        c: usize,
        k: usize,
        hd: usize,
        qk: usize,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        if k < 2 {
            return Err(BackendError::Shape(format!(
                "gdn_conv_silu_split_norm: свёртка k={k} < 2"
            )));
        }
        if hd == 0 || !(2 * qk).is_multiple_of(hd) {
            return Err(BackendError::Shape(format!(
                "gdn_conv_silu_split_norm: hd={hd} не делит 2·qk={}",
                2 * qk
            )));
        }
        let y = self.zeros(vec![c])?;
        let ns = self.zeros(vec![c, k - 1])?;
        let f = self.function("gdn_conv_silu_f32")?;
        let cfg = LaunchConfig::for_num_elems(c as u32);
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        la.arg(ns.as_cuda_mut());
        let (c32, k32) = (c as i32, k as i32);
        la.arg(&c32);
        la.arg(&k32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // L2-нормировка по сегментам длины hd (первый 2·qk выходa).
        let segs = (2 * qk) / hd;
        let f2 = self.function("gdn_l2norm_seg_f32")?;
        let cfg2 = LaunchConfig {
            grid_dim: (segs as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la2 = self.launcher(&f2);
        la2.arg(y.as_cuda_mut());
        la2.arg(&eps);
        let hd32 = hd as i32;
        la2.arg(&hd32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok((y, ns))
    }

    fn gdn_delta_rule(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        b: &Tensor,
        state: &Tensor,
        hk: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (hv, s) = (state.shape()[0], state.shape()[1]);
        if s != 128 {
            return Err(BackendError::Shape(format!(
                "gdn_delta_rule: CUDA-ядро реализовано для S=128 (state {s}); \
                 модель с другой геометрией GDN на CUDA пока не поддержана"
            )));
        }
        let t = v.numel() / (hv * s);
        let out = self.zeros(vec![t, hv, s])?;
        let f = self.function("gdn_delta_rule_chunk_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((s / 16) as u32, hv as u32, 1),
            block_dim: (32, 16, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(g.as_cuda());
        la.arg(b.as_cuda());
        la.arg(state.as_cuda_mut());
        la.arg(out.as_cuda_mut());
        let (t32, hk32, hv32) = (t as i32, hk as i32, hv as i32);
        la.arg(&t32);
        la.arg(&hk32);
        la.arg(&hv32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        // f32-тензор клонируется по Arc — это тот же буфер с обновлённым стейтом.
        Ok((out, state.clone()))
    }

    fn gdn_norm_gated(
        &self,
        x: &Tensor,
        z: &Tensor,
        w: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        let hd = w.numel();
        if hd == 0 || !x.numel().is_multiple_of(hd) {
            return Err(BackendError::Shape(format!(
                "gdn_norm_gated: hd={hd} не делит {} элементов",
                x.numel()
            )));
        }
        let rows = x.numel() / hd;
        let y = self.zeros(x.shape().to_vec())?;
        let f = self.function("gdn_norm_gated_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(z.as_cuda());
        la.arg(w.as_cuda());
        la.arg(y.as_cuda_mut());
        let hd32 = hd as i32;
        la.arg(&hd32);
        la.arg(&eps);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    // ── Inkling-2 (ADR-ИНК-1, этап 1.3): пять операций посещения ──
    // Раскладки и семантика — контракт CPU-дефолтов (src/backend.rs).

    /// Qwen4 delta rule (repeat_interleave голов): блок на v-голову.
    fn gdn_delta_rule_rpt(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        g: &Tensor,
        beta: &Tensor,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (hv, vdim, kdim) = (state.shape()[0], state.shape()[1], state.shape()[2]);
        if vdim != kdim {
            return Err(BackendError::Shape(format!(
                "gdn_delta_rule_rpt: состояние {vdim}×{kdim} не квадрат"
            )));
        }
        let s = kdim;
        let hk = q.shape()[1];
        let t = v.shape()[0];
        if hv % hk != 0 {
            return Err(BackendError::Shape(format!(
                "gdn_delta_rule_rpt: hv {hv} не кратно hk {hk}"
            )));
        }
        let out = self.zeros(vec![t, hv, vdim])?;
        // состояние копируем device-копией (scale=1): оп не мутирует вход,
        // а ядро обновляет `state` на месте — хост-круг 2 МБ на слой/токен
        // (был to_cpu/from_cpu) для декода неприемлем.
        let st = self.zeros(vec![hv, vdim, kdim])?;
        self.scale(state, &st, 1.0)?;
        let (t32, hk32, hv32, s32) = (t as i32, hk as i32, hv as i32, s as i32);
        if vdim == s && s % 16 == 0 && s <= 512 {
            // Shared-состояние: 16 строк на блок, состояние головы не
            // перечитывается из глобала на каждом токене.
            let f = self.function("gdn_delta_rule_rpt_shared_f32")?;
            let cfg = LaunchConfig {
                grid_dim: (hv as u32, (s / 16) as u32, 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: ((16 * s + 2 * s + 2) * 4) as u32,
            };
            let mut la = self.launcher(&f);
            la.arg(q.as_cuda());
            la.arg(k.as_cuda());
            la.arg(v.as_cuda());
            la.arg(g.as_cuda());
            la.arg(beta.as_cuda());
            la.arg(st.as_cuda());
            la.arg(out.as_cuda());
            la.arg(&t32);
            la.arg(&hk32);
            la.arg(&hv32);
            la.arg(&s32);
            unsafe { la.launch(cfg) }.map_err(map_err)?;
            return Ok((out, st));
        }
        let f = self.function("gdn_delta_rule_rpt_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (hv as u32, 1, 1),
            block_dim: (vdim.min(256) as u32, 1, 1),
            shared_mem_bytes: ((2 * s + 2) * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(g.as_cuda());
        la.arg(beta.as_cuda());
        la.arg(st.as_cuda());
        la.arg(out.as_cuda());
        la.arg(&t32);
        la.arg(&hk32);
        la.arg(&hv32);
        la.arg(&s32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok((out, st))
    }
    };
}
