//! операции Inkling: rel-table, свёртки, mix, clip, situ, эксперты, роутинг — часть `CudaBackend`/`Backend` для CUDA.
//!
//! Кусок одного impl-набора: приватные поля и хелперы родителя
//! (`mod.rs`) видны потомкам, поэтому здесь только `use super::*`.

macro_rules! cuda_backend_inkling {
    () => {

    fn inkling_rel_table(
        &self,
        r: &Tensor,
        bias: &Tensor,
        sink: &Tensor,
        nr: usize,
        x_ext: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, hnr) = (r.shape()[0], r.shape()[1]);
        let h = hnr / nr;
        let table = self.zeros(vec![x_ext + 1, h, t])?;
        let total = (x_ext + 1) * h * t;
        let f = self.function("inkling_rel_table_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(r.as_cuda());
        la.arg(bias.as_cuda());
        la.arg(sink.as_cuda());
        la.arg(table.as_cuda_mut());
        let (h32, nr32, t32, x32) = (h as i32, nr as i32, t as i32, x_ext as i32);
        la.arg(&h32);
        la.arg(&nr32);
        la.arg(&t32);
        la.arg(&x32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(table)
    }

    fn inkling_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (t, c) = (x.shape()[0], x.shape()[1]);
        let k = w.shape()[1];
        // hkv из формы dyn_taps [t, k·hkv]; без кранов передаём hkv = 1.
        let hkv = match dyn_taps {
            Some(d) => d.shape()[1] / k,
            None => 1,
        };
        let y = self.zeros(vec![t, c])?;
        let out_state = self.zeros(vec![c, k - 1])?;
        let total = t * c;
        let f = self.function("inkling_conv_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((total as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        la.arg(w.as_cuda());
        // Нулевой указатель на месте отсутствующих кранов — контракт ядра.
        match dyn_taps {
            Some(d) => la.arg(d.as_cuda()),
            None => la.arg(&0u64),
        };
        la.arg(state.as_cuda());
        la.arg(y.as_cuda_mut());
        let (c32, k32, t32, hkv32) = (c as i32, k as i32, t as i32, hkv as i32);
        let has_dyn: i32 = if dyn_taps.is_some() { 1 } else { 0 };
        la.arg(&c32);
        la.arg(&k32);
        la.arg(&t32);
        la.arg(&hkv32);
        la.arg(&has_dyn);
        unsafe { la.launch(cfg) }.map_err(map_err)?;

        let st_total = c * (k - 1);
        let fr = self.function("inkling_conv_state_f32")?;
        let cfg2 = LaunchConfig {
            grid_dim: ((st_total as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la2 = self.launcher(&fr);
        la2.arg(x.as_cuda());
        la2.arg(state.as_cuda());
        la2.arg(out_state.as_cuda_mut());
        la2.arg(&c32);
        la2.arg(&k32);
        la2.arg(&t32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok((y, out_state))
    }

    fn inkling_control(
        &self,
        cur: &Tensor,
        msg: &Tensor,
        down: &Tensor,
        gain: &Tensor,
        forget: &Tensor,
    ) -> Result<Tensor, BackendError> {
        let (t, e) = (cur.shape()[0], cur.shape()[1]);
        let rank = gain.shape()[1];
        let y = self.zeros(vec![t, e])?;
        let f = self.function("inkling_control_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: ((rank + 256) * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(cur.as_cuda());
        la.arg(msg.as_cuda());
        la.arg(down.as_cuda());
        la.arg(gain.as_cuda());
        la.arg(forget.as_cuda());
        la.arg(y.as_cuda_mut());
        let (e32, r32) = (e as i32, rank as i32);
        la.arg(&e32);
        la.arg(&r32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn inkling_mix(
        &self,
        states: &Tensor,
        query: &Tensor,
        pick: Option<usize>,
    ) -> Result<Tensor, BackendError> {
        let (ns, t, e) = (states.shape()[0], states.shape()[1], states.shape()[2]);
        let nq = query.shape()[0];
        let (q0, nq_out) = match pick {
            Some(p) => {
                if p >= nq {
                    return Err(BackendError::Shape(format!(
                        "inkling_mix: pick={p} при nq={nq}"
                    )));
                }
                (p, 1usize)
            }
            None => (0, nq),
        };
        let u = self.zeros(vec![ns, t, e])?;
        let f = self.function("inkling_mix_norm_f32")?;
        let cfg = LaunchConfig {
            grid_dim: ((ns * t) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la = self.launcher(&f);
        la.arg(states.as_cuda());
        la.arg(u.as_cuda_mut());
        let (ns32, t32, e32) = (ns as i32, t as i32, e as i32);
        la.arg(&ns32);
        la.arg(&t32);
        la.arg(&e32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;

        let out = self.zeros(vec![nq_out, t, e])?;
        let fa = self.function("inkling_mix_apply_f32")?;
        let cfg2 = LaunchConfig {
            grid_dim: ((nq_out * t) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 256 * 4,
        };
        let mut la2 = self.launcher(&fa);
        la2.arg(u.as_cuda());
        la2.arg(query.as_cuda());
        la2.arg(out.as_cuda_mut());
        let (q0_32, nqo32) = (q0 as i32, nq_out as i32);
        la2.arg(&ns32);
        la2.arg(&t32);
        la2.arg(&e32);
        la2.arg(&q0_32);
        la2.arg(&nqo32);
        unsafe { la2.launch(cfg2) }.map_err(map_err)?;
        Ok(if pick.is_some() {
            out.view(vec![t, e])
        } else {
            out
        })
    }

    fn inkling_clip_heads(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        heads: usize,
        dim: usize,
        t: f32,
    ) -> Result<Tensor, BackendError> {
        self.inkling_clip_heads_off(x, scale, heads, dim, t, 0)
    }

    /// Клип со смещением столбца (слитная проекция q‖rel): вход [rows, xstride],
    /// окно головы начинается с `off`, выход всегда [rows, heads·dim].
    /// Тот же контракт, что у OpenCL-реализации.
    fn inkling_clip_heads_off(
        &self,
        x: &Tensor,
        scale: Option<&Tensor>,
        heads: usize,
        dim: usize,
        t: f32,
        off: usize,
    ) -> Result<Tensor, BackendError> {
        let rows = x.shape()[0];
        let xstride = *x.shape().last().unwrap_or(&0);
        if off >= xstride || off + heads * dim > xstride {
            return Err(BackendError::Shape(format!(
                "inkling_clip_heads_off: окно [{off}, {off}+{}) вне входа шириной {xstride}",
                heads * dim
            )));
        }
        let y = self.zeros(vec![rows, heads * dim])?;
        let f = self.function("inkling_clip_heads_f32")?;
        let block = 256usize.min(dim.next_power_of_two().max(32));
        let cfg = LaunchConfig {
            grid_dim: ((rows * heads) as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (block * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(x.as_cuda());
        match scale {
            Some(sc) => la.arg(sc.as_cuda()),
            None => la.arg(&0u64),
        };
        la.arg(y.as_cuda_mut());
        let (h32, d32, xs32, off32) = (heads as i32, dim as i32, xstride as i32, off as i32);
        la.arg(&h32);
        la.arg(&d32);
        la.arg(&t);
        la.arg(&xs32);
        la.arg(&off32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn inkling_situ(
        &self,
        gu: &Tensor,
        f: usize,
        beta: f32,
        linear_beta: f32,
    ) -> Result<Tensor, BackendError> {
        let rows = gu.shape()[0];
        let y = self.zeros(vec![rows, f])?;
        let fk = self.function("inkling_situ_f32")?;
        let total = rows * f;
        let cfg = LaunchConfig::for_num_elems(total as u32);
        let mut la = self.launcher(&fk);
        la.arg(gu.as_cuda());
        la.arg(y.as_cuda_mut());
        let (r32, f32v) = (rows as i32, f as i32);
        la.arg(&r32);
        la.arg(&f32v);
        la.arg(&beta);
        la.arg(&linear_beta);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn moe_route(
        &self,
        logits: &Tensor,
        ids: &Tensor,
        weights: &Tensor,
        k: usize,
        norm: bool,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (t, e) = (logits.shape()[0], logits.shape()[1]);
        if k == 0 || k > e || e > 4096 {
            return Err(BackendError::Shape(format!(
                "moe_route: k={k}, E={e} вне пределов (E ≤ 4096, 1 ≤ k ≤ E)"
            )));
        }
        let f = self.function("moe_route_f32")?;
        let block = 256usize;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: ((e + block) * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(logits.as_cuda());
        la.arg(ids.as_cuda_mut()); // ids — числа экспертов в f32-тензоре (см. контракт опа)
        la.arg(weights.as_cuda_mut());
        let (e32, k32) = (e as i32, k as i32);
        let norm32: i32 = if norm { 1 } else { 0 };
        la.arg(&e32);
        la.arg(&k32);
        la.arg(&norm32);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    fn inkling_expert_gemm(
        &self,
        a: &Tensor,
        experts: &Tensor,
        id: usize,
        out_rows: usize,
        row0: usize,
        n_rows: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let e = experts.shape()[0] / out_rows;
        if id >= e {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm: id={id} вне [0, {e})"
            )));
        }
        let y = self.zeros(vec![n_rows, out_rows])?;
        let f = self.function("inkling_expert_gemm_f32")?;
        // Этот f32-путь не менялся: блок на строку активации, поток на строку.
        let cfg = LaunchConfig {
            grid_dim: (n_rows as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(experts.as_cuda());
        la.arg(y.as_cuda_mut());
        let (t32, k32, n32, id32) = (t as i32, k as i32, out_rows as i32, id as i32);
        let r0 = row0 as i32;
        la.arg(&t32);
        la.arg(&r0);
        la.arg(&k32);
        la.arg(&n32);
        la.arg(&id32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_expert_gemm_q(
        &self,
        a: &Tensor,
        experts: &Tensor,
        id: usize,
        out_rows: usize,
        row0: usize,
        n_rows: usize,
        fmt: u32,
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let e = experts.shape()[0] / out_rows;
        if id >= e {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm_q: id={id} вне [0, {e})"
            )));
        }
        // Шаг строки — из общей таблицы форматов (см. inkling_experts_mv_q).
        let need = crate::dtype::WeightFormat::from_quant_fmt_code(fmt)
            .map(|f| f.row_bytes(k))
            .ok_or_else(|| {
                BackendError::UnsupportedFormat(format!(
                    "inkling_expert_gemm_q: неизвестный код формата {fmt}"
                ))
            })?;
        if row_bytes != need {
            return Err(BackendError::Shape(format!(
                "inkling_expert_gemm_q: row_bytes={row_bytes} != {need} для fmt={fmt}, k={k}"
            )));
        }
        let y = self.zeros(vec![n_rows, out_rows])?;
        let f = self.function("inkling_expert_gemm_q_f32")?;
        // Блок на (строку весов, строку активации): out_rows×n_rows блоков.
        let cfg = LaunchConfig {
            grid_dim: (out_rows as u32, n_rows as u32, 1),
            block_dim: (256, 1, 1),
            // динамическая shared под выкладку строки весов (см. ядро)
            shared_mem_bytes: if fmt == 0 {
                0
            } else {
                row_bytes.min(32768) as u32
            },
        };
        // Плотный тензор экспертов должен быть в f32-обёртке ради указателя:
        // байты упакованного тензора идут через as_cuda_bytes.
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        la.arg(experts.as_cuda_packed_bytes().ok_or_else(|| {
            BackendError::UnsupportedFormat("inkling_expert_gemm_q: эксперты не упакованы".into())
        })?);
        la.arg(y.as_cuda_mut());
        let (t32, r0, k32, n32) = (t as i32, row0 as i32, k as i32, out_rows as i32);
        let (id32, fmt32, rb32) = (id as i32, fmt as i32, row_bytes as i32);
        la.arg(&t32);
        la.arg(&r0);
        la.arg(&k32);
        la.arg(&n32);
        la.arg(&id32);
        la.arg(&fmt32);
        la.arg(&rb32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_experts_mv_q(
        &self,
        a: &Tensor,
        experts: &Tensor,
        ids: &Tensor,
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        per_slot: bool,
        fmt: u32,
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        let k = a.shape()[1];
        let e = experts.shape()[0] / out_rows;
        if ids.numel() < n_pairs {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: ids {} < {n_pairs}",
                ids.numel()
            )));
        }
        // Ожидаемый шаг строки — из общей таблицы форматов (dtype::block),
        // а не из локального match: иначе каждый новый формат надо
        // прописывать в двух местах и легко получить тихий рассинхрон.
        let need = crate::dtype::WeightFormat::from_quant_fmt_code(fmt)
            .map(|f| f.row_bytes(k))
            .ok_or_else(|| {
                BackendError::UnsupportedFormat(format!(
                    "inkling_experts_mv_q: неизвестный код формата {fmt}"
                ))
            })?;
        if row_bytes != need {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: row_bytes={row_bytes} != {need} для fmt={fmt}, k={k}"
            )));
        }
        let _ = e;
        let y = self.zeros(vec![n_pairs, out_rows])?;
        // f32-веса — отдельное ядро с типизированным указателем (PTX не
        // принимает байтовый параметр для float-данных).
        let f = self.function(if fmt == 0 {
            "inkling_experts_mv_plain_f32"
        } else {
            "inkling_experts_mv_q_f32"
        })?;
        // Блок на СТРОКУ весов (RPB=1 в ядре: 8 строк на блок пробовал —
        // чуть хуже), поток на k: n×n_pairs блоков. Прежняя схема (блок на
        // пару, поток на строку, весь k в одном потоке) давала на декоде
        // 8 блоков — 0.02% пика. Динамическая shared — под коалесцированную
        // выкладку строки весов (ядро решает: ≤32 КБ и fmt != 0).
        let cfg = LaunchConfig {
            grid_dim: (out_rows as u32, n_pairs as u32, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: if fmt == 0 {
                0
            } else {
                row_bytes.min(32768) as u32
            },
        };
        // ids для роутера лежат в f32-тензоре (см. контракт inkling_route).
        let mut la = self.launcher(&f);
        la.arg(a.as_cuda());
        if fmt != 0 {
            la.arg(experts.as_cuda_packed_bytes().ok_or_else(|| {
                BackendError::UnsupportedFormat(
                    "inkling_expert_gemm_q: эксперты не упакованы".into(),
                )
            })?);
        } else {
            la.arg(experts.as_cuda());
        }
        la.arg(ids.as_cuda());
        la.arg(y.as_cuda_mut());
        let (ku32, k32, n32) = (k_used as i32, k as i32, out_rows as i32);
        let per32 = if per_slot { 1i32 } else { 0 };
        la.arg(&ku32);
        la.arg(&k32);
        la.arg(&n32);
        la.arg(&per32);
        let (fmt32, rb32) = (fmt as i32, row_bytes as i32);
        if fmt != 0 {
            la.arg(&fmt32);
            la.arg(&rb32);
        }
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(y)
    }

    fn inkling_moe_acc(
        &self,
        src: &Tensor,
        w: &Tensor,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        let acc = self.zeros(vec![t, e])?;
        let f = self.function("inkling_moe_acc_f32")?;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let mut la = self.launcher(&f);
        la.arg(src.as_cuda());
        la.arg(w.as_cuda());
        la.arg(acc.as_cuda_mut());
        let (k32, e32) = (k as i32, e as i32);
        la.arg(&k32);
        la.arg(&e32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(acc)
    }

    fn inkling_route(
        &self,
        logits: &Tensor,
        bias: Option<&Tensor>,
        ids: &Tensor,
        weights: &Tensor,
        k: usize,
        scale: f32,
    ) -> Result<(), BackendError> {
        let (t, e) = (logits.shape()[0], logits.shape()[1]);
        if k == 0 || k > e || e > 4096 {
            return Err(BackendError::Shape(format!(
                "inkling_route: k={k}, E={e} вне пределов (E ≤ 4096, 1 ≤ k ≤ E)"
            )));
        }
        let f = self.function("inkling_route_f32")?;
        let block = 256usize;
        let cfg = LaunchConfig {
            grid_dim: (t as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: (2 * e * 4) as u32,
        };
        let mut la = self.launcher(&f);
        la.arg(logits.as_cuda());
        match bias {
            Some(b) => la.arg(b.as_cuda()),
            None => la.arg(&0u64),
        };
        la.arg(ids.as_cuda_mut()); // ids — числа экспертов в f32-тензоре (см. контракт опа)
        la.arg(weights.as_cuda_mut());
        let (e32, k32) = (e as i32, k as i32);
        la.arg(&e32);
        la.arg(&k32);
        la.arg(&scale);
        unsafe { la.launch(cfg) }.map(|_| ()).map_err(map_err)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_attn(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        table: &Tensor,
        h: usize,
        hkv: usize,
        d: usize,
        x_ext: usize,
        pos0: usize,
        t: usize,
        window: Option<usize>,
        s_keys: usize,
    ) -> Result<Tensor, BackendError> {
        if s_keys < pos0 + t {
            return Err(BackendError::Shape(format!(
                "inkling_attn: KV {s_keys} короче pos0+t = {}",
                pos0 + t
            )));
        }
        let o = self.zeros(vec![t, h * d])?;
        let f = self.function("inkling_attn_f32")?;
        // Блок ≥ 128 потоков (d обычно 128) и ≥ s_keys не требуется —
        // ключи идут шагом blockDim; shared: логиты + суммы.
        let block = 256usize;
        let cfg = LaunchConfig {
            grid_dim: ((t * h) as u32, 1, 1),
            block_dim: (block as u32, 1, 1),
            shared_mem_bytes: ((s_keys + block) * 4) as u32,
        };
        if cfg.shared_mem_bytes as usize > 48 * 1024 {
            return Err(BackendError::UnsupportedFormat(format!(
                "inkling_attn: shared {} Б при s_keys={s_keys} больше 48 КБ — \
                 нужен чанковый вариант (этап 1.4)",
                cfg.shared_mem_bytes
            )));
        }
        let mut la = self.launcher(&f);
        la.arg(q.as_cuda());
        la.arg(k.as_cuda());
        la.arg(v.as_cuda());
        la.arg(table.as_cuda());
        la.arg(o.as_cuda_mut());
        let (h32, hkv32, d32, x32) = (h as i32, hkv as i32, d as i32, x_ext as i32);
        let (pos32, t32, s32, w32) = (
            pos0 as i32,
            t as i32,
            s_keys as i32,
            window.unwrap_or(0) as i32,
        );
        la.arg(&h32);
        la.arg(&hkv32);
        la.arg(&d32);
        la.arg(&x32);
        la.arg(&pos32);
        la.arg(&t32);
        la.arg(&s32);
        la.arg(&w32);
        unsafe { la.launch(cfg) }.map_err(map_err)?;
        Ok(o)
    }
    };
}
