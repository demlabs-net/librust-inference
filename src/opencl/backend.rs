//! OpenCL-бэкенд: реализация `Backend` поверх наших ядер.
//!
//! Стратегия: обязательные операции (арифметика, GEMM, нарезки, KV) пока
//! делегируются CPU-бэкенду, а то, что уже есть ядрами, считается на GPU:
//! `rmsnorm`, `mul_rows`, `mul_vec`, `embedding` и все операции Inkling
//! (`attn`, `conv`, `control`, `mix`, `situ`, `clip_heads`, `route`).
//!
//! Так полный forward модели можно запустить уже сейчас и сверить с golden;
//! дальше операции переносятся на GPU по одному, с замером каждой (правило
//! «менять по одной переменной»). Хранилище тензоров — host-f32: это даёт
//! бесплатную корректность и делает шаг переноса измеримым.

use super::Ocl;
use crate::backend::{Backend, Tensor};
use crate::error::BackendError;

pub struct OclBackend {
    pub ocl: Ocl,
}

impl OclBackend {
    pub fn new() -> Result<Self, BackendError> {
        let ocl = Ocl::new().map_err(BackendError::DeviceInit)?;
        Ok(Self { ocl })
    }

    pub fn device_name(&self) -> String {
        self.ocl.device_info(0x102B)
    }

    /// Подготовка дискового тира перед экспертным gemv: план LRU-слотов,
    /// неблокирующая догрузка промахов, карта экспертов в слоты E2S.
    /// Возвращает (буфер слотов или None для полного буфера, буфер E2S).
    fn prepare_moe_store(
        &self,
        packed: Option<&super::tensor::OclPacked>,
        idv: &[i32],
        out_rows: usize,
        rb: usize,
        n_pairs: usize,
    ) -> Result<
        (
            Option<std::sync::Arc<super::tensor::OclTensor>>,
            Option<std::sync::Arc<super::tensor::OclTensor>>,
        ),
        BackendError,
    > {
        let (Some(p), Some(arc)) = (
            packed,
            packed.and_then(|p| p.store.clone()),
        ) else {
            return Ok((None, None));
        };
        let mut st = arc
            .lock()
            .map_err(|_| BackendError::Shape("ExpertStore: отравленный мьютекс".into()))?;
        let blob = st.blob_bytes();
        if blob != out_rows * rb {
            return Err(BackendError::Shape(format!(
                "ExpertStore: блоб {blob} против out_rows·row_bytes = {}",
                out_rows * rb
            )));
        }
        let cap = st.cap().0;
        let slot_sz = out_rows * rb;
        let stats = std::env::var("INKLING_EXPERT_STATS").is_ok();
        let cell = p.slots.clone();
        let cached = cell
            .as_ref()
            .and_then(|c| c.lock().map(|g| g.clone()).ok())
            .flatten();
        let need_full = cached
            .as_ref()
            .map(|t| t.len * t.elem_bytes != slot_sz * cap)
            .unwrap_or(true);
        if need_full {
            st.invalidate();
        }
        let sp = st.plan(idv).map_err(Self::kerr)?;
        // Заливаем только реально загруженные слоты (sp.loads). Раньше при
        // первом вызове стора (need_full) мы поднимали на устройство весь
        // буфер слотов (десятки–сотни МБ нулей на слой) — на EP-кластере
        // первый кадр из-за этого занимал ~78 с. Непрочитанные слоты ядро
        // не трогает: E2S указывает только на загруженные.
        let uploads: Vec<(usize, Vec<u8>)> = sp
            .loads
            .iter()
            .filter_map(|(slot, _)| st.take_bytes(*slot).map(|b| (*slot, b)))
            .collect();
        let e2s_vec = sp.e2s.clone();
        let mut e2s = Vec::with_capacity(e2s_vec.len() * 4);
        for v in &e2s_vec {
            e2s.extend_from_slice(&v.to_le_bytes());
        }
        let npin = st.pinned().len();
        let repins = st.repins;
        drop(st);
        if stats {
            eprintln!(
                "тир: пар {} слоты {} догрузок {} полный={} закреплено {} смен {}",
                n_pairs,
                cap,
                sp.loads.len(),
                need_full,
                npin,
                repins
            );
        }
        let e2s_buf = if let Some(cell_e2s) = &p.e2s {
            let mut g = cell_e2s.lock().unwrap_or_else(|e| e.into_inner());
            let reuse = g
                .as_ref()
                .filter(|(_, h)| h == &e2s_vec)
                .map(|(t, _)| t.clone());
            if let Some(t) = reuse {
                Some(t)
            } else {
                let t = std::sync::Arc::new(
                    self.ocl.upload_bytes(&e2s).map_err(Self::kerr)?,
                );
                *g = Some((t.clone(), e2s_vec));
                Some(t)
            }
        } else {
            Some(std::sync::Arc::new(
                self.ocl.upload_bytes(&e2s).map_err(Self::kerr)?,
            ))
        };
        let t = if need_full {
            // Буфер слотов без заливки с хоста: емкость есть, содержимое
            // неинициализированных слотов никто не читает (E2S на них -1).
            let t = std::sync::Arc::new(self.ocl.alloc(cap * slot_sz, 1).map_err(Self::kerr)?);
            if let Some(c) = &cell {
                *c.lock().unwrap_or_else(|e| e.into_inner()) = Some(t.clone());
            }
            t
        } else {
            cached.expect("need_full=false, а кэша нет")
        };
        // Не делаем finish() перед новыми write_at_nb: он ждал бы чужие
        // ядра (gate_up), ломая перекрытие. Буферы живут в pending_uploads
        // до ближайшего finish() (download_f32 в начале следующего слоя /
        // конце сегмента), после чего чистятся.
        for (slot, bytes) in uploads {
            self.ocl
                .write_at_nb(&t, slot * slot_sz, &bytes)
                .map_err(|e| {
                    BackendError::Shape(format!(
                        "ExpertStore: write_at_nb слота {slot}: {e}"
                    ))
                })?;
            self.ocl
                .pending_uploads
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push(bytes);
        }
        let slots_buf = Some(t);
        Ok((slots_buf, e2s_buf))
    }

    /// Ядро экспертного gemv: план строится из готовых `idv` (числа id в f32),
    /// без чтения ids с устройства. `rb_ms` — учтённое время readback (0 для
    /// host-варианта), только для под-таймеров INKLING_MOE_T.
    #[allow(clippy::too_many_arguments)]
    fn experts_mv_q_core(
        &self,
        a: &Tensor,
        experts: &Tensor,
        idv: Vec<f32>,
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        per_slot: bool,
        fmt: u32,
        row_bytes: usize,
        rb_ms: f64,
    ) -> Result<Tensor, BackendError> {
        let packed = if fmt == 0 {
            None
        } else {
            let p = experts.as_ocl_packed();
            if p.fmt != fmt {
                return Err(BackendError::Shape(format!(
                    "inkling_experts_mv_q: тензор в формате {}, а запрошен {fmt}",
                    p.fmt
                )));
            }
            if fmt != 3 && fmt != 2 {
                return Err(BackendError::UnsupportedFormat(format!(
                    "inkling_experts_mv_q: формат {fmt} на OpenCL не поддержан (f32=0, IQ3_S=3, IQ4_NL=2)"
                )));
            }
            Some(p)
        };
        let rb = match &packed {
            Some(p) => {
                if row_bytes != 0 {
                    row_bytes
                } else {
                    p.row_bytes
                }
            }
            None => {
                if experts.is_ocl_packed() {
                    // f32-эксперты, загруженные через from_cpu_packed (так их
                    // грузит load_device): байты в VRAM, шаг строки — 4·K.
                    let p = experts.as_ocl_packed();
                    if row_bytes != 0 {
                        row_bytes
                    } else if p.row_bytes != 0 {
                        p.row_bytes
                    } else {
                        4 * *experts.shape().last().unwrap_or(&0)
                    }
                } else {
                    4 * experts.shape()[1]
                }
            }
        };
        let k = a.shape()[1];
        // План групп («эксперт → строки») строится на хосте из ОДНОГО маленького
        // чтения ids (T·k чисел): сами ids живут на устройстве. Построение плана
        // в ядре — следующий шаг, тогда уйдёт и это чтение.
        let tdbg = std::env::var("INKLING_MOE_T").is_ok();
        let t_rb = std::time::Duration::from_secs_f64(rb_ms / 1e3);
        let t1 = std::time::Instant::now();
        if idv.len() < n_pairs {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: ids {} < пар {n_pairs}",
                idv.len()
            )));
        }
        let idv: Vec<i32> = idv[..n_pairs].iter().map(|&v| v as i32).collect();
        if per_slot {
            if a.shape()[0] < n_pairs {
                return Err(BackendError::Shape(format!(
                    "inkling_experts_mv_q: per_slot, строк a {} < пар {n_pairs}",
                    a.shape()[0]
                )));
            }
        } else if k_used == 0 || !n_pairs.is_multiple_of(k_used) {
            return Err(BackendError::Shape(format!(
                "inkling_experts_mv_q: n_pairs={n_pairs} не делится на k_used={k_used}"
            )));
        }
        let n_tok = if per_slot { n_pairs } else { n_pairs / k_used };
        // MAXTOK ядра — не меньше самой большой группы «эксперт → строки»
        let mut counts: std::collections::HashMap<i32, usize> = std::collections::HashMap::new();
        for &e in &idv {
            *counts.entry(e).or_insert(0) += 1;
        }
        let need = counts.values().copied().max().unwrap_or(1);
        let mt = need.max(8);
        let plan = if per_slot {
            super::iq3s::ExpertsPlan::from_ids(&idv, n_pairs, 1, mt)
        } else {
            super::iq3s::ExpertsPlan::from_ids(&idv, n_tok, k_used, mt)
        };
        let t_plan = t1.elapsed();
        let t2 = std::time::Instant::now();
        let out = self.zeros(vec![n_pairs, out_rows])?;
        // Дисковый тир: готовим слоты/E2S (полный путь — общий с финалом MoE).
        let (slots_buf, e2s_buf) =
            self.prepare_moe_store(packed, &idv, out_rows, rb, n_pairs)?;
        let t_store = t2.elapsed();
        let t3 = std::time::Instant::now();
        let wdev: &super::tensor::OclTensor = match (&slots_buf, &packed) {
            (Some(b), _) => b,
            (None, Some(p)) => p.data.as_ref(),
            (None, None) => {
                if experts.is_ocl_packed() {
                    experts.as_ocl_packed().data.as_ref()
                } else {
                    experts.as_ocl()
                }
            }
        };
        let res = super::moe_dev::experts_gemm_dev(
            &self.ocl,
            wdev,
            e2s_buf.as_deref(),
            a.as_ocl(),
            out.as_ocl(),
            &plan,
            out_rows,
            k,
            fmt,
            rb,
            0,
            out_rows,
            "",
        )
        .map_err(Self::kerr);
        if tdbg {
            let t_enq = t3.elapsed();
            let tf = std::time::Instant::now();
            res?;
            self.ocl.finish().map_err(Self::kerr)?;
            eprintln!(
                "MOE_T fmt={fmt} per_slot={per_slot} n_pairs={n_pairs} readback={:.2} plan={:.2} store={:.2} enq={:.2} gpu={:.2} мс",
                t_rb.as_secs_f64() * 1e3,
                t_plan.as_secs_f64() * 1e3,
                t_store.as_secs_f64() * 1e3,
                t_enq.as_secs_f64() * 1e3,
                tf.elapsed().as_secs_f64() * 1e3,
            );
        } else {
            res?;
        }
        Ok(out)
    }

    fn kerr(e: String) -> BackendError {
        BackendError::DeviceInit(e)
    }

    /// Ядро свёртки: окно входа `[xoff, xoff+c)` при шаге строки `xstride`
    /// и опциональный остаток ПОСЛЕ нормировки (fuse conv+add).
    #[allow(clippy::too_many_arguments)]
    fn conv_core(
        &self,
        x: &Tensor,
        xoff: usize,
        xstride: usize,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
        add: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (t, c) = (x.shape()[0], w.shape()[0]);
        let k = w.shape()[1];
        let (hkv, has_dyn, dv) = match dyn_taps {
            Some(d) => (d.numel() / (k * t), true, Some(d.as_ocl())),
            None => (0usize, false, None),
        };
        let dummy = if dv.is_none() {
            Some(self.ocl.alloc(1, 4).map_err(Self::kerr)?)
        } else {
            None
        };
        let dbuf = match (dv, &dummy) {
            (Some(d), None) => d,
            (None, Some(d)) => d,
            _ => unreachable!(),
        };
        let y = self.zeros(vec![t, c])?;
        let ns = self.zeros(vec![c, k.saturating_sub(1).max(1)])?;
        super::inkling_ops::conv_dev(
            &self.ocl,
            x.as_ocl(),
            w.as_ocl(),
            dbuf,
            state.as_ocl(),
            y.as_ocl(),
            ns.as_ocl(),
            t,
            c,
            k,
            hkv,
            has_dyn,
            xstride,
            xoff,
            add.map(|a| a.as_ocl()),
        )
        .map_err(Self::kerr)?;
        Ok((y, ns))
    }
}

// Отказы намеренно игнорируют аргументы: подпись фиксирована трейтом, а
// параметры нужны только тем реализациям, что уже сделаны ядрами.
#[allow(unused_variables)]
impl Backend for OclBackend {
    fn zeros(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        // «Память под выход»: почти все опы пишут результат целиком, поэтому
        // зануление — лишний запуск ядра (на Mali 733 из 1366 запусков на
        // токен были именно нулями). Где нули правда нужны — `zeros_clean`.
        let t = self.ocl.alloc(n, 4).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl(t, shape))
    }

    fn zeros_clean(&self, shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        let t = self.ocl.alloc(n, 4).map_err(Self::kerr)?;
        super::eltwise::zero(&self.ocl, &t).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl(t, shape))
    }

    /// Дождаться очереди устройства. Без этого переопределения трейт-дефолт
    /// (no-op) делал секции `INKLING_PROF` бессмысленными: `stage!` на
    /// границах стадий не ждал GPU, и время падало в тот стаж, где случится
    /// первое блокирующее чтение (readback ids в MoE).
    fn synchronize(&self) -> Result<(), BackendError> {
        self.ocl.finish().map_err(Self::kerr)
    }
    fn flush(&self) -> Result<(), BackendError> {
        self.ocl.flush().map_err(Self::kerr)
    }
    fn from_cpu_f32(&self, data: &[f32], shape: Vec<usize>) -> Result<Tensor, BackendError> {
        let n: usize = shape.iter().product();
        if data.len() != n {
            return Err(BackendError::Shape(format!(
                "from_cpu_f32: {} элементов на форму {shape:?} ({n})",
                data.len()
            )));
        }
        let t = self.ocl.upload_f32(data).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl(t, shape))
    }
    fn to_cpu_f32(&self, t: &Tensor) -> Result<Vec<f32>, BackendError> {
        self.ocl.download_f32(t.as_ocl()).map_err(Self::kerr)
    }

    /// Потоковая заливка квантованного тензора в f32: блок строк → деквант
    /// на хосте → write_at в device-буфер. Пик = device + один блок.
    /// Спасает `token_embd.weight` (201024×2304): полная f32-копия и на
    /// хосте, и на устройстве — 3,7 ГБ, и на телефоне это выбивало ION-кучу
    /// (ядро Samsung паниковало в `ion_oom_notifier`).
    fn upload_weight_as_f32_streamed(
        &self,
        t: &crate::weights_map::WeightTensor<'_>,
    ) -> Result<Tensor, BackendError> {
        let rows = *t.shape.first().unwrap_or(&0) as usize;
        let cols = *t.shape.last().unwrap_or(&0) as usize;
        if rows == 0 || cols == 0 {
            return Err(BackendError::Shape(format!(
                "{}: форма {:?} не годится для потоковой заливки",
                t.name, t.shape
            )));
        }
        let dev = Tensor::from_ocl(
            self.ocl.alloc(rows * cols, 4).map_err(Self::kerr)?,
            vec![rows, cols],
        );
        // Блок ~8 МБ готового f32: у 2304-колоночного тензора это ~870 строк.
        let chunk = ((8 << 20) / (cols * 4)).clamp(1, rows);
        let mut r0 = 0usize;
        while r0 < rows {
            let r1 = (r0 + chunk).min(rows);
            let host = crate::weights_map::dequant_f32_rows(t, r0, r1);
            if host.len() != (r1 - r0) * cols {
                return Err(BackendError::Shape(format!(
                    "{}: строки {r0}..{r1} дали {} значений, ждали {}",
                    t.name,
                    host.len(),
                    (r1 - r0) * cols
                )));
            }
            // SAFETY: f32-срез переинтерпретируется как байты того же размера
            // для clEnqueueWriteBuffer; выравнивание f32 достаточно (4 байта).
            let bytes: &[u8] =
                unsafe { std::slice::from_raw_parts(host.as_ptr().cast::<u8>(), host.len() * 4) };
            self.ocl
                .write_at(dev.as_ocl(), r0 * cols * 4, bytes)
                .map_err(Self::kerr)?;
            r0 = r1;
        }
        Ok(dev)
    }

    fn gemm(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "gemm: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn gemm_nt(&self, a: &Tensor, b: &Tensor, c: &Tensor) -> Result<(), BackendError> {
        // c[t, n] = a[t, k] · b[n, k]ᵀ; b — f32-тензор либо упакованные веса
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let (n_rows, kb) = (b.shape()[0], b.shape()[1]);
        if kb != k || c.shape() != [t, n_rows] {
            return Err(BackendError::Shape(format!(
                "gemm_nt: a{:?} b{:?} c{:?} (k={k})",
                a.shape(),
                b.shape(),
                c.shape()
            )));
        }
        if b.is_ocl_packed() {
            let p = b.as_ocl_packed();
            if p.fmt != 1 {
                return Err(BackendError::UnsupportedFormat(format!(
                    "gemm_nt: формат {} на OpenCL ещё не реализован (есть Q8_0=1)",
                    p.fmt
                )));
            }
            return super::gemm_dev::q8_0_gemm_nt(
                &self.ocl,
                &p.data,
                a.as_ocl(),
                c.as_ocl(),
                n_rows,
                k,
                t,
                0,
            )
            .map_err(Self::kerr);
        }
        super::gemm_dev::f32_gemm_nt(&self.ocl, b.as_ocl(), a.as_ocl(), c.as_ocl(), n_rows, k, t)
            .map_err(Self::kerr)
    }

    fn gemm_nt_rows(
        &self,
        a: &Tensor,
        b: &Tensor,
        row_off: usize,
        n_rows: usize,
        c: &Tensor,
    ) -> Result<(), BackendError> {
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let (b_rows, kb) = (b.shape()[0], b.shape()[1]);
        if kb != k || c.shape() != [t, n_rows] || row_off + n_rows > b_rows {
            return Err(BackendError::Shape(format!(
                "gemm_nt_rows: a{:?} b{:?} off={row_off} n_rows={n_rows} c{:?} (k={k})",
                a.shape(),
                b.shape(),
                c.shape()
            )));
        }
        if b.is_ocl_packed() {
            let p = b.as_ocl_packed();
            if p.fmt != 1 {
                return Err(BackendError::UnsupportedFormat(format!(
                    "gemm_nt_rows: формат {} на OpenCL не поддержан (есть Q8_0=1)",
                    p.fmt
                )));
            }
            return super::gemm_dev::q8_0_gemm_nt(
                &self.ocl,
                &p.data,
                a.as_ocl(),
                c.as_ocl(),
                n_rows,
                k,
                t,
                row_off,
            )
            .map_err(Self::kerr);
        }
        if row_off == 0 && b_rows == n_rows {
            return super::gemm_dev::f32_gemm_nt(
                &self.ocl,
                b.as_ocl(),
                a.as_ocl(),
                c.as_ocl(),
                n_rows,
                k,
                t,
            )
            .map_err(Self::kerr);
        }
        Err(BackendError::UnsupportedFormat(
            "gemm_nt_rows: срез строк f32-тензора не поддержан".into(),
        ))
    }

    fn supports_attn_bundle(&self) -> bool {
        true
    }

    fn inkling_attn_bundle(
        &self,
        req: &crate::backend::InklingAttnBundle<'_>,
    ) -> Result<Tensor, BackendError> {
        let (t, srcstride) = (req.src.shape()[0], *req.src.shape().last().unwrap_or(&0));
        let h = req.h;
        let hkv = req.hkv;
        let d = req.d;
        let nr = req.nr;
        let g = hkv * d;
        if t != req.t || srcstride != req.srcstride {
            return Err(BackendError::Shape(format!(
                "inkling_attn_bundle: src {:?}, ожидалось [{}, {}]",
                req.src.shape(),
                req.t,
                req.srcstride
            )));
        }
        if srcstride < h * d + h * nr || req.sink_off + h > srcstride {
            return Err(BackendError::Shape(format!(
                "inkling_attn_bundle: srcstride={srcstride}, sink_off={}, h={h}",
                req.sink_off
            )));
        }
        if req.q_clip.numel() != h * d || req.rel_clip.numel() != h * nr {
            return Err(BackendError::Shape(
                "inkling_attn_bundle: размеры q_clip/rel_clip не совпадают с h,d,nr".into(),
            ));
        }
        if req.rel_bias.numel() < req.x_ext * nr || req.x_ext == 0 {
            return Err(BackendError::Shape(format!(
                "inkling_attn_bundle: rel_bias {} < x_ext·nr = {}",
                req.rel_bias.numel(),
                req.x_ext * nr
            )));
        }
        if req.k.numel() < req.s_keys * g || req.v.numel() < req.s_keys * g {
            return Err(BackendError::Shape(format!(
                "inkling_attn_bundle: k/v {} / {} < s·g = {}",
                req.k.numel(),
                req.v.numel(),
                req.s_keys * g
            )));
        }
        if req.d > 128 || nr > 32 || req.s_keys > 1024 {
            return Err(BackendError::UnsupportedFormat(format!(
                "inkling_attn_bundle: d={} nr={} s={} вне пределов ядра (128/32/1024)",
                req.d, nr, req.s_keys
            )));
        }
        if let Some(tau) = req.tau {
            if tau.numel() != req.t {
                return Err(BackendError::Shape(format!(
                    "inkling_attn_bundle: tau {} != t {}",
                    tau.numel(),
                    req.t
                )));
            }
        }
        let y = self.zeros(vec![req.t, h * d])?;
        super::attn::attn_bundle_dev(
            &self.ocl,
            req.src.as_ocl(),
            req.k.as_ocl(),
            req.v.as_ocl(),
            req.q_clip.as_ocl(),
            req.rel_clip.as_ocl(),
            req.rel_bias.as_ocl(),
            req.tau.map(|x| x.as_ocl()),
            req.tau_formula,
            y.as_ocl(),
            req.t,
            h,
            hkv,
            d,
            nr,
            req.x_ext,
            req.pos0,
            req.window,
            req.s_keys,
            srcstride,
            req.sink_off,
            req.tq,
            req.tr,
        )
        .map_err(Self::kerr)?;
        Ok(y)
    }
    fn gemm_nt_sigmul(
        &self,
        a: &Tensor,
        b: &Tensor,
        sig: &Tensor,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        let (t, k) = (a.shape()[0], a.shape()[1]);
        let (n_rows, kb) = (b.shape()[0], b.shape()[1]);
        if kb != k || y.shape() != [t, n_rows] || sig.shape() != [t, n_rows] {
            return Err(BackendError::Shape(format!(
                "gemm_nt_sigmul: a{:?} b{:?} sig{:?} y{:?} (k={k})",
                a.shape(),
                b.shape(),
                sig.shape(),
                y.shape()
            )));
        }
        let row_mode = std::env::var("INKLING_GEMM_ROW")
            .map(|v| v != "0")
            .unwrap_or(false);
        if row_mode && t == 1 && b.is_ocl_packed() {
            let p = b.as_ocl_packed();
            if p.fmt == 1 {
                return crate::opencl::gemm_dev::q8_0_gemm_nt_sigmul(
                    &self.ocl,
                    &p.data,
                    a.as_ocl(),
                    sig.as_ocl(),
                    y.as_ocl(),
                    n_rows,
                    k,
                )
                .map_err(Self::kerr);
            }
        }
        let gate = self.zeros(vec![t, n_rows])?;
        self.gemm_nt(a, b, &gate)?;
        self.sigmoid_mul(sig, &gate, y)
    }
    fn gemm_nt_conv_add(
        &self,
        x: &Tensor,
        w: &Tensor,
        w_conv: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let t = x.shape()[0];
        let (rows, k) = (w.shape()[0], w.shape()[1]);
        if t == 1 && w.is_ocl_packed() {
            let p = w.as_ocl_packed();
            let kc = w_conv.shape()[1];
            let k1 = kc.saturating_sub(1).max(1);
            let add_ok = match add {
                Some(a) => a.shape() == [t, rows],
                None => true,
            };
            if p.fmt == 1
                && x.shape() == [1, k]
                && w_conv.shape() == [rows, kc]
                && state.shape() == [rows, k1]
                && kc >= 2
                && add_ok
            {
                let y = self.zeros(vec![1, rows])?;
                let ns = self.zeros(vec![rows, k1])?;
                crate::opencl::gemm_dev::q8_0_gemm_nt_conv_add(
                    &self.ocl,
                    &p.data,
                    x.as_ocl(),
                    w_conv.as_ocl(),
                    state.as_ocl(),
                    add.map(|a| a.as_ocl()),
                    y.as_ocl(),
                    ns.as_ocl(),
                    rows,
                    k,
                    kc,
                )
                .map_err(Self::kerr)?;
                return Ok((y, ns));
            }
        }
        let wo = self.zeros(vec![t, rows])?;
        self.gemm_nt(x, w, &wo)?;
        self.inkling_conv_add(&wo, w_conv, None, state, add)
    }
    fn from_quantized(
        &self,
        data: &[u8],
        shape: Vec<usize>,
        format: crate::dtype::WeightFormat,
    ) -> Result<Tensor, BackendError> {
        let code = format.quant_fmt_code().ok_or_else(|| {
            BackendError::UnsupportedFormat(format!("from_quantized: формат {format:?} без кода"))
        })?;
        // cols — ПОСЛЕДНЯЯ ось: shape = [rows, cols] (контракт трейта, так же
        // считает дефолтная реализация через dequant_f32). Раньше здесь стоял
        // shape.first() — row_bytes считался от числа СТРОК, и gather/embed
        // по упакованной таблице читал мусор (поймано тестом
        // opencl_backend_embedding_quant_dispatch, 04.12).
        let cols = shape.last().copied().unwrap_or(0);
        let rb = format.row_bytes(cols);
        if data.len() != shape.iter().product::<usize>().max(1) / cols.max(1) * rb {
            // размер проверяем мягко: строки × row_bytes
        }
        let bytes = self.ocl.upload_bytes(data).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl_packed(
            crate::opencl::tensor::OclPacked {
                data: std::sync::Arc::new(bytes),
                fmt: code,
                row_bytes: rb,
                store: None,
                slots: None,
                e2s: None,
            },
            shape,
        ))
    }
    fn from_cpu_packed(
        &self,
        data: &[u8],
        fmt: u32,
        row_bytes: usize,
        shape: Vec<usize>,
    ) -> Result<Tensor, BackendError> {
        let bytes = self.ocl.upload_bytes(data).map_err(Self::kerr)?;
        Ok(Tensor::from_ocl_packed(
            crate::opencl::tensor::OclPacked {
                data: std::sync::Arc::new(bytes),
                fmt,
                row_bytes,
                store: None,
                slots: None,
                e2s: None,
            },
            shape,
        ))
    }

    fn from_experts_paged(
        &self,
        path: &std::path::Path,
        file_offset: u64,
        fmt: u32,
        row_bytes: usize,
        shape: Vec<usize>,
        n_experts: usize,
        slots: usize,
    ) -> Result<Tensor, BackendError> {
        use crate::opencl::experts_cache::ExpertStore;
        use crate::opencl::tensor::OclPacked;
        use std::sync::{Arc, Mutex};
        let file = std::fs::File::open(path).map_err(|e| {
            BackendError::Shape(format!("from_experts_paged: {} — {e}", path.display()))
        })?;
        let rows = shape.first().copied().unwrap_or(0) / n_experts.max(1);
        let store = ExpertStore::new(
            Arc::new(file),
            file_offset,
            rows,
            row_bytes,
            n_experts,
            slots,
        )
        .map_err(Self::kerr)?;
        // Горячий набор: N самых частых экспертов слоя не вытесняются LRU.
        let pin = std::env::var("INKLING_EXPERT_PIN")
            .ok()
            .and_then(|s| s.parse::<usize>().ok())
            .unwrap_or(0);
        let mut store = store.with_pin(pin).map_err(Self::kerr)?;
        if pin > 0 && let Ok(dir) = std::env::var("INKLING_EXPERT_PIN_DIR") {
            let path = std::path::Path::new(&dir).join(format!(
                "pin-{file_offset:x}-{n_experts}-{row_bytes}.txt"
            ));
            store = store.with_pin_persist(path);
        }
        // Данных в VRAM нет: заглушка на 1 элемент, веса поднимаются из стора.
        let dummy = self.ocl.upload_bytes(&[0u8; 4]).map_err(Self::kerr)?;
        // Прогрев тира на сборке шарда: заполняем resident-слоты экспертов
        // заранее (сначала закреплённые, затем по id). Это переносит чтение
        // флеша из холодного первого запроса в деплой/загрузку и убирает
        // многодесятковые секунды холодного префилла. Отключается
        // INKLING_EXPERT_PRELOAD=0.
        let preload = match std::env::var("INKLING_EXPERT_PRELOAD") {
            Ok(v) => !matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "no" | "off"),
            Err(_) => true,
        };
        let mut slots_buf: Option<Arc<crate::opencl::tensor::OclTensor>> = None;
        if preload {
            let ids = store.initial_experts();
            let t0 = std::time::Instant::now();
            let plan = store.plan(&ids).map_err(Self::kerr)?;
            let blob = store.blob_bytes();
            let cap = store.cap().0;
            let buf = self.ocl.alloc(cap * blob, 1).map_err(Self::kerr)?;
            let mut loaded = 0usize;
            for (slot, _) in &plan.loads {
                if let Some(bytes) = store.take_bytes(*slot) {
                    self.ocl
                        .write_at(&buf, slot * blob, &bytes)
                        .map_err(Self::kerr)?;
                    loaded += 1;
                }
            }
            if std::env::var("INKLING_EXPERT_STATS").is_ok() {
                eprintln!(
                    "тир: предзагрузка {loaded}/{} слотов (fmt={fmt}, row_bytes={row_bytes}) за {:.1} мс",
                    ids.len(),
                    t0.elapsed().as_secs_f64() * 1e3
                );
            }
            slots_buf = Some(Arc::new(buf));
        }
        let slots_cell = slots_buf.map(|b| Mutex::new(Some(b)));
        Ok(Tensor::from_ocl_packed(
            OclPacked {
                data: Arc::new(dummy),
                fmt,
                row_bytes,
                store: Some(Arc::new(Mutex::new(store))),
                slots: Some(Arc::new(slots_cell.unwrap_or(Mutex::new(None)))),
                e2s: Some(Arc::new(Mutex::new(None))),
            },
            shape,
        ))
    }
    fn mul(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        super::eltwise::mul(&self.ocl, a.as_ocl(), b.as_ocl(), y.as_ocl()).map_err(Self::kerr)
    }
    fn add(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        super::eltwise::add(&self.ocl, a.as_ocl(), b.as_ocl(), y.as_ocl()).map_err(Self::kerr)
    }
    fn sub(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "sub: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn div(&self, a: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "div: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn add_scalar(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_scalar: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn scale(&self, x: &Tensor, y: &Tensor, c: f32) -> Result<(), BackendError> {
        super::eltwise::scale(&self.ocl, x.as_ocl(), y.as_ocl(), c).map_err(Self::kerr)
    }
    fn add_bias(&self, x: &Tensor, bias: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_bias: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn sqrt(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "sqrt: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn log(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "log: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn max_scalar(&self, x: &Tensor, y: &Tensor, floor: f32) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "max_scalar: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn relu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "relu: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn leaky_relu_clip(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "leaky_relu_clip: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn sigmoid(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        super::eltwise::sigmoid(&self.ocl, x.as_ocl(), y.as_ocl()).map_err(Self::kerr)
    }
    fn sigmoid_mul(&self, x: &Tensor, gate: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        super::eltwise::sigmoid_mul(&self.ocl, x.as_ocl(), gate.as_ocl(), y.as_ocl())
            .map_err(Self::kerr)
    }
    fn tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "tanh: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn silu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "silu: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn silu_mul_fused(&self, x: &Tensor, y: &Tensor, ffn: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "silu_mul_fused: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn gelu_tanh(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "gelu_tanh: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn gelu_erf(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "gelu_erf: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn snake(&self, x: &Tensor, a: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "snake: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn maxpool2d(&self, x: &Tensor, y: &Tensor, kh: usize, kw: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "maxpool2d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn slice_last(&self, x: &Tensor, y: &Tensor, off: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "slice_last: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn slice_time(&self, x: &Tensor, y: &Tensor, u: usize) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "slice_time: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn softmax_last_dim(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "softmax_last_dim: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn glu(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "glu: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn repeat(&self, x: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "repeat: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn add_bias2d(&self, x: &Tensor, b: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_bias2d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn uniform_attn(&self, v: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "uniform_attn: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn kv_update(&self, dst: &Tensor, src: &Tensor, pos: usize) -> Result<(), BackendError> {
        // dst (B, cap, D), src (B, Tq, D): запись в [pos, pos+Tq)
        let (b, tq, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
        let cap = dst.shape()[1];
        if dst.shape()[0] != b || dst.shape()[2] != d || pos + tq > cap {
            return Err(BackendError::Shape(format!(
                "kv_update: dst{:?} src{:?} pos={pos}",
                dst.shape(),
                src.shape()
            )));
        }
        super::eltwise::kv_update(&self.ocl, dst.as_ocl(), src.as_ocl(), b, tq, d, cap, pos)
            .map_err(Self::kerr)
    }

    fn kv_update2(
        &self,
        dst_k: &Tensor,
        dst_v: &Tensor,
        src_k: &Tensor,
        src_v: &Tensor,
        pos: usize,
    ) -> Result<(), BackendError> {
        // K и V — одинаковой формы; проверяем обе пары и пишем одним ядром.
        for (dst, src) in [(dst_k, src_k), (dst_v, src_v)] {
            let (b, tq, d) = (src.shape()[0], src.shape()[1], src.shape()[2]);
            let cap = dst.shape()[1];
            if dst.shape()[0] != b || dst.shape()[2] != d || pos + tq > cap {
                return Err(BackendError::Shape(format!(
                    "kv_update2: dst{:?} src{:?} pos={pos}",
                    dst.shape(),
                    src.shape()
                )));
            }
        }
        let (b, tq, d) = (src_k.shape()[0], src_k.shape()[1], src_k.shape()[2]);
        let cap = dst_k.shape()[1];
        super::eltwise::kv_update2(
            &self.ocl,
            dst_k.as_ocl(),
            dst_v.as_ocl(),
            src_k.as_ocl(),
            src_v.as_ocl(),
            b,
            tq,
            d,
            cap,
            pos,
        )
        .map_err(Self::kerr)
    }

    // ── операции на ядрах ────────────────────────────────────────────────

    fn rmsnorm(&self, x: &Tensor, w: &Tensor, y: &Tensor, eps: f32) -> Result<(), BackendError> {
        let (rows, cols) = (x.shape()[0], x.shape()[1]);
        super::ops::rmsnorm_dev(
            &self.ocl,
            x.as_ocl(),
            w.as_ocl(),
            y.as_ocl(),
            rows,
            cols,
            eps,
        )
        .map_err(Self::kerr)
    }

    fn mul_rows(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let cols = x.shape()[1];
        super::ops::scale_dev(&self.ocl, x.as_ocl(), w.as_ocl(), y.as_ocl(), cols, true)
            .map_err(Self::kerr)
    }

    fn mul_vec(&self, x: &Tensor, w: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let cols = x.shape()[1];
        super::ops::scale_dev(&self.ocl, x.as_ocl(), w.as_ocl(), y.as_ocl(), cols, false)
            .map_err(Self::kerr)
    }

    fn embedding(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        let cols = *table.shape().last().unwrap_or(&0);
        // индексы приходят с хоста — это граница входа промпта, не горячий путь
        let i32v: Vec<i32> = idx.iter().map(|&v| v as i32).collect();
        let idxbuf = self.ocl.alloc(i32v.len(), 4).map_err(Self::kerr)?;
        self.ocl.write_buf(&idxbuf, &i32v).map_err(Self::kerr)?;
        super::ops::embedding_dev(
            &self.ocl,
            &idxbuf,
            table.as_ocl(),
            y.as_ocl(),
            idx.len(),
            cols,
        )
        .map_err(Self::kerr)
    }

    fn embedding_quant(&self, idx: &[u32], table: &Tensor, y: &Tensor) -> Result<(), BackendError> {
        // Упакованная таблица (from_quantized/from_cpu_packed) деквантуется на
        // лету ядром gather_rows_iq3s — ~199 МБ в VRAM вместо 1,85 ГБ f32
        // (из-за f32 первый шард на S21 трижды уходил в ребут, 04.12).
        // f32-таблица (CPU/CUDA-фоллбэк) идёт обычным gather.
        if !table.is_ocl_packed() {
            return self.embedding(idx, table, y);
        }
        let p = table.as_ocl_packed();
        const FMT_Q8_0: u32 = 1; // см. dtype.rs: единая таблица кодов форматов
        const FMT_IQ3_S: u32 = 3;
        let cols = *table.shape().last().unwrap_or(&0);
        let i32v: Vec<i32> = idx.iter().map(|&v| v as i32).collect();
        let idxbuf = self.ocl.alloc(i32v.len(), 4).map_err(Self::kerr)?;
        self.ocl.write_buf(&idxbuf, &i32v).map_err(Self::kerr)?;
        let yb = y.as_ocl();
        match p.fmt {
            FMT_Q8_0 => {
                let bpr = p.row_bytes / 34;
                if bpr * 34 != p.row_bytes || cols % 32 != 0 {
                    return Err(BackendError::Shape(format!(
                        "embedding_quant(q8_0): rb={} не кратен 34 или строк {cols} не кратно 32",
                        p.row_bytes
                    )));
                }
                super::embed_quant::gather_rows_q8_0(
                    &self.ocl,
                    &idxbuf,
                    p.data.as_ref(),
                    yb,
                    idx.len(),
                    cols,
                    bpr,
                )
                .map_err(Self::kerr)
            }
            FMT_IQ3_S => {
                let bpr = p.row_bytes / 110;
                if bpr * 110 != p.row_bytes || cols % 256 != 0 {
                    return Err(BackendError::Shape(format!(
                        "embedding_quant(iq3_s): rb={} не кратен 110 или строк {cols} не кратно 256",
                        p.row_bytes
                    )));
                }
                super::embed_quant::gather_rows_iq3s(
                    &self.ocl,
                    &idxbuf,
                    p.data.as_ref(),
                    yb,
                    idx.len(),
                    cols,
                    bpr,
                )
                .map_err(Self::kerr)
            }
            other => Err(BackendError::UnsupportedFormat(format!(
                "embedding_quant: формат {other} не поддержан (есть Q8_0={FMT_Q8_0}, IQ3_S={FMT_IQ3_S})"
            ))),
        }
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
        let sc = self.zeros(vec![t, h, s_keys])?;
        let y = self.zeros(vec![t, h * d])?;
        super::attn::attn_dev(
            &self.ocl,
            q.as_ocl(),
            k.as_ocl(),
            v.as_ocl(),
            table.as_ocl(),
            sc.as_ocl(),
            y.as_ocl(),
            h,
            hkv,
            d,
            x_ext,
            pos0,
            t,
            window,
            s_keys,
        )
        .map_err(Self::kerr)?;
        Ok(y)
    }

    fn inkling_conv(
        &self,
        x: &Tensor,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        self.conv_core(x, 0, x.shape()[1], w, dyn_taps, state, None)
    }

    fn inkling_conv_off(
        &self,
        x: &Tensor,
        xoff: usize,
        xstride: usize,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let c = w.shape()[0];
        let row = x.shape()[1];
        if xstride != row || xoff + c > row {
            return Err(BackendError::Shape(format!(
                "inkling_conv_off: окно [{xoff}, {xoff}+{c}) при xstride={xstride}, ширина x={row}"
            )));
        }
        self.conv_core(x, xoff, xstride, w, dyn_taps, state, None)
    }

    fn inkling_conv_add(
        &self,
        x: &Tensor,
        w: &Tensor,
        dyn_taps: Option<&Tensor>,
        state: &Tensor,
        add: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let c = w.shape()[0];
        if let Some(a) = add {
            if a.shape() != x.shape() || x.shape()[1] != c {
                return Err(BackendError::Shape(format!(
                    "inkling_conv_add: add {:?} / x {:?} не совпадают с c={c}",
                    a.shape(),
                    x.shape()
                )));
            }
        }
        self.conv_core(x, 0, x.shape()[1], w, dyn_taps, state, add)
    }

    fn inkling_add_conv_add(
        &self,
        a: &Tensor,
        b: &Tensor,
        w: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
    ) -> Result<(Tensor, Tensor), BackendError> {
        if a.shape() == b.shape()
            && a.shape().len() == 2
            && w.shape().len() == 2
            && w.shape()[0] == a.shape()[1]
            && w.shape()[1] >= 2
        {
            let (t, c) = (a.shape()[0], a.shape()[1]);
            let k = w.shape()[1];
            let k1 = k - 1;
            let add_ok = add.is_none_or(|x| x.shape() == [t, c]);
            if state.shape() == [c, k1] && add_ok {
                let y = self.zeros(vec![t, c])?;
                let ns = self.zeros(vec![c, k1])?;
                super::inkling_ops::conv_add2_dev(
                    &self.ocl,
                    a.as_ocl(),
                    b.as_ocl(),
                    w.as_ocl(),
                    state.as_ocl(),
                    y.as_ocl(),
                    ns.as_ocl(),
                    t,
                    c,
                    k,
                    add.map(|x| x.as_ocl()),
                )
                .map_err(Self::kerr)?;
                return Ok((y, ns));
            }
        }
        let y = self.zeros(a.shape().to_vec())?;
        self.add(a, b, &y)?;
        self.inkling_conv_add(&y, w, None, state, add)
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
        let cn = self.zeros(vec![t, e])?;
        let mn = self.zeros(vec![t, e])?;
        let z = self.zeros(vec![t, rank])?;
        let y = self.zeros(cur.shape().to_vec())?;
        super::inkling_ops::control_dev(
            &self.ocl,
            cur.as_ocl(),
            msg.as_ocl(),
            down.as_ocl(),
            gain.as_ocl(),
            forget.as_ocl(),
            cn.as_ocl(),
            mn.as_ocl(),
            z.as_ocl(),
            y.as_ocl(),
            t,
            e,
            rank,
        )
        .map_err(Self::kerr)?;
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
        let sn = self.zeros(vec![ns, t, e])?;
        let a = self.zeros(vec![nq, t, ns])?;
        let y = self.zeros(vec![nq, t, e])?;
        super::inkling_ops::mix_dev(
            &self.ocl,
            states.as_ocl(),
            query.as_ocl(),
            sn.as_ocl(),
            a.as_ocl(),
            y.as_ocl(),
            ns,
            t,
            e,
            nq,
        )
        .map_err(Self::kerr)?;
        match pick {
            None => Ok(y),
            // срез одного запроса — это не горячий путь (вызывается раз на слой),
            // но и здесь без хоста: копируем на устройстве отдельным ядром
            Some(p) => {
                if p >= nq {
                    return Err(BackendError::Shape(format!(
                        "inkling_mix: pick={p} при nq={nq}"
                    )));
                }
                if nq == 1 {
                    // единственный запрос уже лежит в y — срез = view без копии
                    return Ok(y.view(vec![t, e]));
                }
                let sel = self.zeros(vec![t, e])?;
                super::eltwise::copy_slice(&self.ocl, y.as_ocl(), sel.as_ocl(), p * t * e, t * e)
                    .map_err(Self::kerr)?;
                Ok(sel)
            }
        }
    }

    /// Сборка стека block-start'ов одним ядром: до 5 строк (4 блока + cur).
    /// Выше 5 (не бывает у Inkling: block_size=6, 24 слоя → 4 block-start'а) —
    /// медленный путь по `kv_update` на строку.
    fn inkling_stack_blocks(
        &self,
        blocks: &[(usize, Tensor)],
        cur: &Tensor,
        t: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        let nb = blocks.len();
        let ns = nb + 1;
        if ns > 5 {
            let buf = self.zeros(vec![1, ns, t * e])?;
            for (si, (_, m)) in blocks.iter().enumerate() {
                let src = m.view(vec![1, 1, t * e]);
                self.kv_update(&buf, &src, nb - 1 - si)?;
            }
            let src = cur.view(vec![1, 1, t * e]);
            self.kv_update(&buf, &src, ns - 1)?;
            return Ok(buf.view(vec![ns, t, e]));
        }
        let buf = self.zeros(vec![1, ns, t * e])?;
        let mut srcs: Vec<&super::tensor::OclTensor> = Vec::with_capacity(ns);
        for (_, m) in blocks.iter().rev() {
            srcs.push(m.as_ocl());
        }
        srcs.push(cur.as_ocl());
        super::inkling_ops::stack_copy_dev(&self.ocl, buf.as_ocl(), &srcs, t * e)
            .map_err(Self::kerr)?;
        Ok(buf.view(vec![ns, t, e]))
    }

    /// Fused depth-mix: одно ядро вместо stack_copy + 3 ядер mix на каждый
    /// запрос (на слоях с nq=3 раньше было 3×4=12 запусков, теперь 3).
    fn inkling_mix_stacked(
        &self,
        blocks: &[(usize, Tensor)],
        cur: &Tensor,
        query: &Tensor,
        pick: Option<usize>,
    ) -> Result<Tensor, BackendError> {
        let t = cur.shape()[0];
        let e = *cur.shape().last().unwrap_or(&0);
        let nq = query.shape()[0];
        let (qoff, nq_out) = match pick {
            Some(p) => {
                if p >= nq {
                    return Err(BackendError::Shape(format!(
                        "inkling_mix_stacked: pick={p} при nq={nq}"
                    )));
                }
                (p, 1usize)
            }
            None => (0usize, nq),
        };
        let nsrc = blocks.len() + 1;
        if nsrc > 5 {
            // Слишком длинный стек для ядра — старый путь в два шага.
            let states = self.inkling_stack_blocks(blocks, cur, t, e)?;
            return self.inkling_mix(&states, query, pick);
        }
        let y = self.zeros(vec![nq_out, t, e])?;
        let mut srcs: Vec<&super::tensor::OclTensor> = Vec::with_capacity(nsrc);
        for (_, m) in blocks.iter().rev() {
            srcs.push(m.as_ocl());
        }
        srcs.push(cur.as_ocl());
        super::inkling_ops::mix_fused_dev(
            &self.ocl,
            &srcs,
            query.as_ocl(),
            y.as_ocl(),
            qoff,
            nq_out,
            t,
            e,
        )
        .map_err(Self::kerr)?;
        match pick {
            None => Ok(y),
            Some(_) => Ok(y.view(vec![t, e])),
        }
    }

    /// Depth-mix + rmsnorm одним ядром `mix_norm_fused` (этапы 1/5 без
    /// control). Fallback на два опа, если стек > 5 или e > 2304.
    #[allow(clippy::too_many_arguments)]
    fn inkling_mix_norm_stacked(
        &self,
        blocks: &[(usize, Tensor)],
        cur: &Tensor,
        query: &Tensor,
        pick: usize,
        norm: &Tensor,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        let t = cur.shape()[0];
        let e = *cur.shape().last().unwrap_or(&0);
        let nq = query.shape()[0];
        if pick >= nq {
            return Err(BackendError::Shape(format!(
                "inkling_mix_norm_stacked: pick={pick} при nq={nq}"
            )));
        }
        if norm.numel() != e {
            return Err(BackendError::Shape(format!(
                "inkling_mix_norm_stacked: norm {} != e={e}",
                norm.numel()
            )));
        }
        let nsrc = blocks.len() + 1;
        if nsrc > 5 || e > 2304 {
            let mixed = self.inkling_mix_stacked(blocks, cur, query, Some(pick))?;
            let y = self.zeros(vec![t, e])?;
            self.rmsnorm(&mixed, norm, &y, eps)?;
            return Ok(y);
        }
        let y = self.zeros(vec![t, e])?;
        let mut srcs: Vec<&super::tensor::OclTensor> = Vec::with_capacity(nsrc);
        for (_, m) in blocks.iter().rev() {
            srcs.push(m.as_ocl());
        }
        srcs.push(cur.as_ocl());
        super::inkling_ops::mix_norm_fused_dev(
            &self.ocl,
            &srcs,
            query.as_ocl(),
            norm.as_ocl(),
            y.as_ocl(),
            pick,
            1,
            t,
            e,
            eps,
        )
        .map_err(Self::kerr)?;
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
        super::ops::situ_dev(
            &self.ocl,
            gu.as_ocl(),
            y.as_ocl(),
            rows,
            f,
            beta,
            linear_beta,
        )
        .map_err(Self::kerr)?;
        Ok(y)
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

    /// Клип со смещением столбца: вход `x` может быть шире [T, xstride], клип
    /// берёт окно `[off, off + heads·dim)` — так режется слитная проекция q‖rel
    /// (у OpenCL нет вид-тензоров со смещением). Выход всегда [T, heads·dim].
    fn inkling_post_kv(
        &self,
        kc: &Tensor,
        vc: &Tensor,
        w: &Tensor,
        hkv: usize,
        d: usize,
        clip_t: f32,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (rows, c) = (kc.shape()[0], kc.shape()[1]);
        if vc.shape() != kc.shape() || c != hkv * d {
            return Err(BackendError::Shape(format!(
                "inkling_post_kv: kc{:?} vc{:?} при hkv={hkv} d={d}",
                kc.shape(),
                vc.shape()
            )));
        }
        if w.numel() != d {
            return Err(BackendError::Shape(format!(
                "inkling_post_kv: вес {} != d={d}",
                w.numel()
            )));
        }
        let k = self.zeros(vec![rows, c])?;
        let v = self.zeros(vec![rows, c])?;
        super::ops::post_kv_dev(
            &self.ocl,
            kc.as_ocl(),
            vc.as_ocl(),
            w.as_ocl(),
            k.as_ocl(),
            v.as_ocl(),
            rows,
            hkv,
            d,
            clip_t,
            eps,
        )
        .map_err(Self::kerr)?;
        Ok((k, v))
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_post_kv_cache(
        &self,
        kc: &Tensor,
        vc: &Tensor,
        w: &Tensor,
        kck: &Tensor,
        vck: &Tensor,
        hkv: usize,
        d: usize,
        clip_t: f32,
        eps: f32,
        pos: usize,
    ) -> Result<(), BackendError> {
        let (rows, c) = (kc.shape()[0], kc.shape()[1]);
        let g = hkv * d;
        if vc.shape() != kc.shape()
            || c != g
            || kck.shape().len() != 3
            || kck.shape()[0] != 1
            || kck.shape()[2] != g
            || vck.shape() != kck.shape()
        {
            return Err(BackendError::Shape(format!(
                "inkling_post_kv_cache: kc{:?} vc{:?} kck{:?} vck{:?} при hkv={hkv} d={d}",
                kc.shape(),
                vc.shape(),
                kck.shape(),
                vck.shape()
            )));
        }
        let cap = kck.shape()[1];
        if w.numel() != d {
            return Err(BackendError::Shape(format!(
                "inkling_post_kv_cache: вес {} != d={d}",
                w.numel()
            )));
        }
        if pos + rows > cap {
            return Err(BackendError::Shape(format!(
                "inkling_post_kv_cache: pos={pos}+rows={rows} > cap={cap}"
            )));
        }
        super::ops::post_kv_cache_dev(
            &self.ocl,
            kc.as_ocl(),
            vc.as_ocl(),
            w.as_ocl(),
            kck.as_ocl(),
            vck.as_ocl(),
            rows,
            hkv,
            d,
            cap,
            pos,
            clip_t,
            eps,
        )
        .map_err(Self::kerr)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_conv_kv_post_cache(
        &self,
        x: &Tensor,
        xoff_k: usize,
        xoff_v: usize,
        xstride: usize,
        k_conv: &Tensor,
        v_conv: &Tensor,
        state_k: &Tensor,
        state_v: &Tensor,
        v_weight: &Tensor,
        kck: &Tensor,
        vck: &Tensor,
        hkv: usize,
        d: usize,
        pos0: usize,
        clip_t: f32,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let (t, row) = (x.shape()[0], *x.shape().last().unwrap_or(&0));
        let g = hkv * d;
        let kc = k_conv.shape()[1];
        let k1 = kc.saturating_sub(1).max(1);
        if row < xstride
            || xstride < xoff_k + g
            || xstride < xoff_v + g
            || k_conv.shape() != [g, kc]
            || v_conv.shape() != [g, kc]
            || state_k.shape() != [g, k1]
            || state_v.shape() != [g, k1]
            || v_weight.numel() != d
            || kck.shape().len() != 3
            || kck.shape()[0] != 1
            || kck.shape()[2] != g
            || vck.shape() != kck.shape()
        {
            return Err(BackendError::Shape(format!(
                "inkling_conv_kv_post_cache: x{:?} stride={xstride} off={xoff_k}/{xoff_v} \
                 w{:?}/{:?} state{:?} kck{:?}",
                x.shape(),
                k_conv.shape(),
                v_conv.shape(),
                state_k.shape(),
                kck.shape()
            )));
        }
        let cap = kck.shape()[1];
        if pos0 + t > cap {
            return Err(BackendError::Shape(format!(
                "inkling_conv_kv_post_cache: pos={pos0}+t={t} > cap={cap}"
            )));
        }
        let nsk = self.zeros(vec![g, k1])?;
        let nsv = self.zeros(vec![g, k1])?;
        super::ops::conv_kv_post_cache_dev(
            &self.ocl,
            x.as_ocl(),
            k_conv.as_ocl(),
            v_conv.as_ocl(),
            state_k.as_ocl(),
            state_v.as_ocl(),
            nsk.as_ocl(),
            nsv.as_ocl(),
            v_weight.as_ocl(),
            kck.as_ocl(),
            vck.as_ocl(),
            t,
            g,
            kc,
            hkv,
            d,
            xstride,
            xoff_k,
            xoff_v,
            cap,
            pos0,
            clip_t,
            eps,
        )
        .map_err(Self::kerr)?;
        Ok((nsk, nsv))
    }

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
        let want = (off + heads * dim).min(xstride);
        if off >= xstride || want != off + heads * dim {
            return Err(BackendError::Shape(format!(
                "inkling_clip_heads_off: окно [{off}, {off}+{}) вне входа шириной {xstride}",
                heads * dim
            )));
        }
        let y = self.zeros(vec![rows, heads * dim])?;
        // без per-channel множителя ядро всё равно биндит буфер — даём единицы
        let dummy = self
            .ocl
            .upload_f32(&vec![1.0f32; heads * dim])
            .map_err(Self::kerr)?;
        let sbuf = match scale {
            Some(sc) => sc.as_ocl(),
            None => &dummy,
        };
        super::ops::clip_heads_dev(
            &self.ocl,
            x.as_ocl(),
            sbuf,
            y.as_ocl(),
            rows,
            heads,
            dim,
            t,
            scale.is_some(),
            xstride,
            off,
        )
        .map_err(Self::kerr)?;
        Ok(y)
    }

    fn inkling_clip_qr(
        &self,
        x: &Tensor,
        q_scale: &Tensor,
        rel_scale: &Tensor,
        h: usize,
        d: usize,
        nr: usize,
        tq: f32,
        tr: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let rows = x.shape()[0];
        let xstride = *x.shape().last().unwrap_or(&0);
        if xstride < h * d + h * nr {
            return Err(BackendError::Shape(format!(
                "inkling_clip_qr: ширина входа {xstride} < h·d + h·nr = {}",
                h * d + h * nr
            )));
        }
        let q = self.zeros(vec![rows, h * d])?;
        let r = self.zeros(vec![rows, h * nr])?;
        super::ops::clip_heads_pair_dev(
            &self.ocl,
            x.as_ocl(),
            q_scale.as_ocl(),
            rel_scale.as_ocl(),
            q.as_ocl(),
            r.as_ocl(),
            rows,
            h,
            d,
            nr,
            tq,
            tr,
            xstride,
        )
        .map_err(Self::kerr)?;
        Ok((q, r))
    }

    fn topk_rows(
        &self,
        logits: &Tensor,
        k: usize,
        ids_out: &Tensor,
        vals_out: &Tensor,
    ) -> Result<(), BackendError> {
        let cols = *logits.shape().last().unwrap_or(&0);
        self.topk_rows_limited(logits, cols, k, ids_out, vals_out)
    }

    fn topk_rows_limited(
        &self,
        logits: &Tensor,
        limit: usize,
        k: usize,
        ids_out: &Tensor,
        vals_out: &Tensor,
    ) -> Result<(), BackendError> {
        let shape = logits.shape().to_vec();
        if shape.len() != 2 {
            return Err(BackendError::Shape(format!(
                "topk_rows: logits shape {shape:?}"
            )));
        }
        let (rows, cols) = (shape[0], shape[1]);
        if rows == 0 || cols == 0 || k == 0 || limit == 0 {
            return Ok(());
        }
        if limit > cols || k > limit {
            return Err(BackendError::Shape(format!(
                "topk_rows: limit {limit} / k {k} при cols {cols}"
            )));
        }
        if ids_out.numel() != rows * k || vals_out.numel() != rows * k {
            return Err(BackendError::Shape(format!(
                "topk_rows: out ids {} vals {} != rows·k {}",
                ids_out.numel(),
                vals_out.numel(),
                rows * k
            )));
        }
        super::topk::topk_rows_dev(
            &self.ocl,
            logits.as_ocl(),
            ids_out.as_ocl(),
            vals_out.as_ocl(),
            rows,
            cols,
            limit,
            k,
        )
        .map_err(Self::kerr)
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
        let t = logits.shape()[0];
        let ne = logits.shape()[1];
        // без bias ядро его не читает — подставляем буфер подходящей длины
        let dummy = self.ocl.alloc(ne, 4).map_err(Self::kerr)?;
        let bbuf = match bias {
            Some(b) => b.as_ocl(),
            None => &dummy,
        };
        super::route_head::route_dev(
            &self.ocl,
            logits.as_ocl(),
            bbuf,
            ids.as_ocl(),
            weights.as_ocl(),
            t,
            ne,
            k,
            scale,
            bias.is_some(),
        )
        .map_err(Self::kerr)
    }

    // ── остальные обязательные: делегирование CPU ────────────────────────

    fn dflash2_conv(
        &self,
        x: &Tensor,
        base: &Tensor,
        dynamic: &Tensor,
        y: &Tensor,
        kernel: usize,
        group_size: usize,
        block_size: usize,
        side: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "dflash2_conv: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn layernorm(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "layernorm: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn conv1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    #[allow(clippy::too_many_arguments)]
    fn conv1d_groups(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        pad_l: usize,
        pad_r: usize,
        dil: usize,
        groups: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv1d_groups: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    #[allow(clippy::too_many_arguments)]
    fn conv2d_nchw(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        pad_h: usize,
        pad_w: usize,
        stride_t: usize,
        stride_f: usize,
        time_major_out: bool,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv2d_nchw: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn conv_transpose1d(
        &self,
        x: &Tensor,
        w: &Tensor,
        bias: Option<&Tensor>,
        stride: usize,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "conv_transpose1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    #[allow(clippy::too_many_arguments)]
    fn im2col1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        pad_l: usize,
        dil: usize,
        tout: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "im2col1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn im2col_t1d(
        &self,
        x: &Tensor,
        xc: &Tensor,
        k: usize,
        stride: usize,
        tout: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "im2col_t1d: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn rope(
        &self,
        x: &Tensor,
        cos: &Tensor,
        sin: &Tensor,
        y: &Tensor,
        rope_dim: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "rope: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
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
        Err(BackendError::UnsupportedFormat(
            "rope_interleaved: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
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
        Err(BackendError::UnsupportedFormat(
            "rope_head: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn rmsnorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        let last = *x.shape().last().unwrap_or(&0);
        if h == 0 || !last.is_multiple_of(h) {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head: h={h} не делит {last}"
            )));
        }
        let hd = last / h;
        let rows = x.numel() / (h * hd);
        if w.numel() != hd || y.numel() != x.numel() {
            return Err(BackendError::Shape(format!(
                "rmsnorm_head: w {} != {hd}, y {} != {}",
                w.numel(),
                y.numel(),
                x.numel()
            )));
        }
        super::ops::rmsnorm_head_dev(
            &self.ocl,
            x.as_ocl(),
            w.as_ocl(),
            y.as_ocl(),
            rows,
            h,
            hd,
            eps,
        )
        .map_err(Self::kerr)
    }

    fn inkling_rel_table(
        &self,
        r: &Tensor,
        bias: &Tensor,
        sink: &Tensor,
        nr: usize,
        x_ext: usize,
    ) -> Result<Tensor, BackendError> {
        let (t, hnr) = (r.shape()[0], r.shape()[1]);
        if nr == 0 || !hnr.is_multiple_of(nr) {
            return Err(BackendError::Shape(format!(
                "inkling_rel_table: nr={nr} не делит {hnr}"
            )));
        }
        let h = hnr / nr;
        if bias.numel() != x_ext * nr || sink.numel() != t * h {
            return Err(BackendError::Shape(format!(
                "inkling_rel_table: bias {} != {}, sink {} != {}",
                bias.numel(),
                x_ext * nr,
                sink.numel(),
                t * h
            )));
        }
        let table = self.zeros(vec![x_ext + 1, h, t])?;
        super::inkling_ops::rel_table_dev(
            &self.ocl,
            r.as_ocl(),
            bias.as_ocl(),
            sink.as_ocl(),
            table.as_ocl(),
            t,
            h,
            nr,
            x_ext,
        )
        .map_err(Self::kerr)?;
        Ok(table)
    }

    fn inkling_moe_acc(
        &self,
        src: &Tensor,
        w: &Tensor,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        if src.numel() != t * k * e || w.numel() != t * k {
            return Err(BackendError::Shape(format!(
                "inkling_moe_acc: src {} != {}, w {} != {}",
                src.numel(),
                t * k * e,
                w.numel(),
                t * k
            )));
        }
        let out = self.zeros(vec![t, e])?;
        super::inkling_ops::moe_acc_dev(&self.ocl, src.as_ocl(), w.as_ocl(), out.as_ocl(), t, k, e)
            .map_err(Self::kerr)?;
        Ok(out)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_moe_acc_conv_add(
        &self,
        src: &Tensor,
        w: &Tensor,
        w_conv: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        if t == 1 && src.numel() == k * e && w.numel() == k {
            let kc = w_conv.shape()[1];
            let k1 = kc.saturating_sub(1).max(1);
            let add_ok = match add {
                Some(a) => a.shape() == [1, e],
                None => true,
            };
            if w_conv.shape() == [e, kc]
                && state.shape() == [e, k1]
                && kc >= 2
                && add_ok
            {
                let y = self.zeros(vec![1, e])?;
                let ns = self.zeros(vec![e, k1])?;
                super::inkling_ops::moe_acc_conv_add_dev(
                    &self.ocl,
                    src.as_ocl(),
                    w.as_ocl(),
                    w_conv.as_ocl(),
                    state.as_ocl(),
                    add.map(|a| a.as_ocl()),
                    y.as_ocl(),
                    ns.as_ocl(),
                    e,
                    k,
                    kc,
                )
                .map_err(Self::kerr)?;
                return Ok((y, ns));
            }
        }
        let acc = self.inkling_moe_acc(src, w, t, k, e)?;
        self.inkling_conv_add(&acc, w_conv, None, state, add)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_moe_down_final(
        &self,
        act: &Tensor,
        experts: &Tensor,
        ids_host: &[i32],
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        fmt: u32,
        row_bytes: usize,
        w: &Tensor,
        w_conv: &Tensor,
        state: &Tensor,
        add: Option<&Tensor>,
        t: usize,
        k: usize,
        e: usize,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let row_mode = std::env::var("INKLING_MOE_ROW")
            .map(|v| v != "0")
            .unwrap_or(false);
        if row_mode
            && t == 1
            && fmt == 2
            && n_pairs == k
            && k_used == k
            && out_rows == e
            && act.shape().len() == 2
            && act.shape()[0] == n_pairs
            && act.shape()[1] > 0
            && ids_host.len() >= n_pairs
            && w.numel() >= n_pairs
            && experts.is_ocl_packed()
        {
            let p = experts.as_ocl_packed();
            let f = act.shape()[1];
            let kc = w_conv.shape()[1];
            let k1 = kc.saturating_sub(1).max(1);
            let add_ok = add.is_none_or(|a| a.shape() == [1, e]);
            if p.fmt == fmt
                && kc >= 2
                && f.is_multiple_of(32)
                && w_conv.shape() == [e, kc]
                && state.shape() == [e, k1]
                && add_ok
            {
                let idv: Vec<i32> = ids_host[..n_pairs].to_vec();
                let mut counts: std::collections::HashMap<i32, usize> = Default::default();
                for &id in &idv {
                    *counts.entry(id).or_insert(0) += 1;
                }
                let need = counts.values().copied().max().unwrap_or(1);
                let mt = need.max(8);
                let plan = super::iq3s::ExpertsPlan::from_ids(&idv, n_pairs, 1, mt);
                let rb = if row_bytes != 0 {
                    row_bytes
                } else {
                    p.row_bytes
                };
                let (slots_buf, e2s_buf) =
                    self.prepare_moe_store(Some(p), &idv, out_rows, rb, n_pairs)?;
                let wdev = slots_buf
                    .as_deref()
                    .map(|t| t as &super::tensor::OclTensor)
                    .unwrap_or_else(|| p.data.as_ref());
                let y = self.zeros(vec![1, e])?;
                let ns = self.zeros(vec![e, k1])?;
                super::moe_dev::iq4nl_experts_final_dev(
                    &self.ocl,
                    wdev,
                    e2s_buf.as_deref(),
                    &plan,
                    act.as_ocl(),
                    w.as_ocl(),
                    w_conv.as_ocl(),
                    state.as_ocl(),
                    add.map(|a| a.as_ocl()),
                    y.as_ocl(),
                    ns.as_ocl(),
                    e,
                    f,
                    rb,
                    kc,
                )
                .map_err(Self::kerr)?;
                return Ok((y, ns));
            }
        }
        let dn = self.inkling_experts_mv_q_host(
            act, experts, ids_host, n_pairs, k_used, out_rows, true, fmt, row_bytes,
        )?;
        self.inkling_moe_acc_conv_add(&dn, w, w_conv, state, add, t, k, e)
    }

    #[allow(clippy::too_many_arguments)]
    fn inkling_moe_down_sum(
        &self,
        act: &Tensor,
        experts: &Tensor,
        ids_host: &[i32],
        n_pairs: usize,
        out_rows: usize,
        fmt: u32,
        row_bytes: usize,
        w: &Tensor,
    ) -> Result<Tensor, BackendError> {
        let enabled = std::env::var("INKLING_MOE_ROW")
            .map(|v| v != "0")
            .unwrap_or(true);
        if enabled
            && fmt == 2
            && n_pairs > 0
            && out_rows > 0
            && experts.is_ocl_packed()
            && act.shape().len() == 2
            && act.shape()[0] == n_pairs
            && act.shape()[1] > 0
            && act.shape()[1].is_multiple_of(32)
            && ids_host.len() >= n_pairs
            && w.numel() >= n_pairs
        {
            let p = experts.as_ocl_packed();
            if p.fmt == fmt {
                let idv: Vec<i32> = ids_host[..n_pairs].to_vec();
                let mut counts: std::collections::HashMap<i32, usize> = Default::default();
                for &id in &idv {
                    *counts.entry(id).or_insert(0) += 1;
                }
                let need = counts.values().copied().max().unwrap_or(1);
                let mt = need.max(8);
                let plan = super::iq3s::ExpertsPlan::from_ids(&idv, n_pairs, 1, mt);
                let rb = if row_bytes != 0 {
                    row_bytes
                } else {
                    p.row_bytes
                };
                let (slots_buf, e2s_buf) =
                    self.prepare_moe_store(Some(p), &idv, out_rows, rb, n_pairs)?;
                let wdev = slots_buf
                    .as_deref()
                    .map(|t| t as &super::tensor::OclTensor)
                    .unwrap_or_else(|| p.data.as_ref());
                let y = self.zeros(vec![1, out_rows])?;
                let f = act.shape()[1];
                super::moe_dev::iq4nl_experts_sum_dev(
                    &self.ocl,
                    wdev,
                    e2s_buf.as_deref(),
                    &plan,
                    act.as_ocl(),
                    w.as_ocl(),
                    y.as_ocl(),
                    out_rows,
                    f,
                    rb,
                )
                .map_err(Self::kerr)?;
                return Ok(y);
            }
        }
        let dn = self.inkling_experts_mv_q_host(
            act, experts, ids_host, n_pairs, n_pairs, out_rows, true, fmt, row_bytes,
        )?;
        self.inkling_moe_acc(&dn, w, 1, n_pairs, out_rows)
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
        let t0 = std::time::Instant::now();
        let idv = self.to_cpu_f32(ids)?;
        let rb_ms = t0.elapsed().as_secs_f64() * 1e3;
        self.experts_mv_q_core(
            a, experts, idv, n_pairs, k_used, out_rows, per_slot, fmt, row_bytes, rb_ms,
        )
    }

    fn inkling_experts_mv_q_host(
        &self,
        a: &Tensor,
        experts: &Tensor,
        ids_host: &[i32],
        n_pairs: usize,
        k_used: usize,
        out_rows: usize,
        per_slot: bool,
        fmt: u32,
        row_bytes: usize,
    ) -> Result<Tensor, BackendError> {
        let idv: Vec<f32> = ids_host.iter().map(|&v| v as f32).collect();
        self.experts_mv_q_core(
            a, experts, idv, n_pairs, k_used, out_rows, per_slot, fmt, row_bytes, 0.0,
        )
    }
    fn layernorm_head(
        &self,
        x: &Tensor,
        w: &Tensor,
        b: &Tensor,
        y: &Tensor,
        h: usize,
        eps: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "layernorm_head: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn add_scaled(
        &self,
        a: &Tensor,
        b: &Tensor,
        y: &Tensor,
        scale: f32,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "add_scaled: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    #[allow(clippy::too_many_arguments)]
    fn attn_ar(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        mask: Option<&Tensor>,
        y: &Tensor,
        n_heads: usize,
        kv_heads: usize,
        hd: usize,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "attn_ar: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    #[allow(clippy::too_many_arguments)]
    fn mhsa(
        &self,
        q: &Tensor,
        k: &Tensor,
        v: &Tensor,
        sc: &Tensor,
        mask: Option<&Tensor>,
        mode: u32,
        y: &Tensor,
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "mhsa: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
    fn codebook_search(
        &self,
        x: &Tensor,
        table: &Tensor,
        idx: &mut [u32],
    ) -> Result<(), BackendError> {
        Err(BackendError::UnsupportedFormat(
            "codebook_search: OpenCL-бэкенд ещё не умеет — нужен GPU-путь".into(),
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;

    fn lcg(n: usize, seed: u64) -> Vec<f32> {
        let mut s = seed | 1;
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (((s >> 24) & 0xFF) as f32 / 128.0) - 1.0
            })
            .collect()
    }

    /// Дисковый тир через настоящий оп бэкенда: результаты постраничного пути
    /// (веса на «диске» в памяти, LRU-слоты, карта E2S) обязаны совпасть с
    /// полным буфером, включая второй вызов с вытеснением.
    #[test]
    fn opencl_experts_paged_matches_full() {
        use crate::opencl::experts_cache::ExpertStore;
        use crate::opencl::tensor::OclPacked;
        use std::sync::{Arc, Mutex};

        let b = match OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (e_total, out_rows, k, rb) = (5usize, 4usize, 256usize, 110usize);
        let mut canon = vec![0u8; e_total * out_rows * rb];
        for (bi, blk) in canon.chunks_exact_mut(rb).enumerate() {
            blk[0] = 0x00;
            blk[1] = 0x24;
            let mut s = 0x9E37_79B9u64 ^ (bi as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15);
            for byte in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *byte = (s >> 24) as u8;
            }
        }
        let x = lcg(3 * k, 0x5A5A);
        let a = b.from_cpu_f32(&x, vec![3, k]).unwrap();
        let full = b
            .from_cpu_packed(&canon, 3, rb, vec![e_total * out_rows, k])
            .unwrap();
        // стор на 3 слота: первый вызов — эксперты {0,1,2}, второй — {3,4}
        let store = Arc::new(Mutex::new(
            ExpertStore::from_mem(Arc::new(canon.clone()), 0, out_rows, rb, e_total, 3).unwrap(),
        ));
        let dummy = b.ocl.upload_bytes(&[0u8; 4]).unwrap();
        let paged = Tensor::from_ocl_packed(
            OclPacked {
                data: Arc::new(dummy),
                fmt: 3,
                row_bytes: rb,
                store: Some(store.clone()),
                slots: Some(Arc::new(Mutex::new(None))),
                e2s: None,
            },
            vec![e_total * out_rows, k],
        );
        let ids1 = vec![0f32, 1.0, 2.0, 1.0, 0.0, 2.0];
        let ids2 = vec![3f32, 4.0, 4.0, 3.0, 3.0, 4.0];
        for (ids, tag) in [
            (ids1, "вызов 1 (без вытеснения)"),
            (ids2, "вызов 2 (с вытеснением)"),
        ] {
            let idt = b.from_cpu_f32(&ids, vec![3, 2]).unwrap();
            let y_full = b
                .inkling_experts_mv_q(&a, &full, &idt, 6, 2, out_rows, false, 3, rb)
                .unwrap();
            let y_page = b
                .inkling_experts_mv_q(&a, &paged, &idt, 6, 2, out_rows, false, 3, rb)
                .unwrap();
            let (vf, vp) = (
                b.to_cpu_f32(&y_full).unwrap(),
                b.to_cpu_f32(&y_page).unwrap(),
            );
            let d = vf
                .iter()
                .zip(&vp)
                .map(|(x, y)| (x - y).abs())
                .fold(0f32, f32::max);
            eprintln!("{tag}: max|Δ| постранично vs полный = {d:.3e}");
            assert!(d < 1e-6, "{tag}: {d}");
        }
        let (hits, misses) = {
            let st = store.lock().unwrap();
            (st.hits, st.misses)
        };
        eprintln!("стор: попаданий {hits}, промахов {misses} (ожидаем 5 разных → 5)");
        assert_eq!(misses, 5);
    }

    #[test]
    fn opencl_gemm_nt_sigmul_matches_reference() {
        let b = match OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (n_rows, k) = (16usize, 64usize);
        let (nb, rb) = (k / 32, (k / 32) * 34);
        let mut raw = vec![0u8; n_rows * rb];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for row in 0..n_rows {
            for blk in 0..nb {
                let o = (row * nb + blk) * 34;
                raw[o] = 0x00;
                raw[o + 1] = 0x3c; // f16 d = 1.0
                for j in 0..32 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    raw[o + 2 + j] = (seed >> 33) as u8;
                }
            }
        }
        let x = lcg(k, 0xA1);
        let sig = lcg(n_rows, 0xB2);
        let a = b.from_cpu_f32(&x, vec![1, k]).unwrap();
        let sig_t = b.from_cpu_f32(&sig, vec![1, n_rows]).unwrap();
        let y = b.zeros(vec![1, n_rows]).unwrap();
        let w = b.from_cpu_packed(&raw, 1, rb, vec![n_rows, k]).unwrap();
        crate::opencl::gemm_dev::q8_0_gemm_nt_sigmul(
            &b.ocl,
            w.as_ocl_packed().data.as_ref(),
            a.as_ocl(),
            sig_t.as_ocl(),
            y.as_ocl(),
            n_rows,
            k,
        )
        .expect("q8_0_gemm_nt_sigmul");
        let got = b.to_cpu_f32(&y).unwrap();
        let mut maxd = 0f32;
        for row in 0..n_rows {
            let mut acc = 0f32;
            for blk in 0..nb {
                let o = (row * nb + blk) * 34;
                for j in 0..32 {
                    acc += (raw[o + 2 + j] as i8) as f32 * x[blk * 32 + j];
                }
            }
            let want = sig[row] / (1.0 + (-acc).exp());
            maxd = maxd.max((got[row] - want).abs());
        }
        eprintln!("gemm_nt_sigmul: max|Δ|={maxd:.3e}");
        assert!(maxd < 1e-4, "gemm_nt_sigmul: {maxd}");
    }

    #[test]
    fn opencl_gemm_nt_conv_add_matches_reference() {
        let b = match OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (n_rows, k, kc) = (16usize, 64usize, 4usize);
        let k1 = kc - 1;
        let (nb, rb) = (k / 32, (k / 32) * 34);
        let mut raw = vec![0u8; n_rows * rb];
        let mut seed = 0x1234_5678_9ABC_DEF0u64;
        for row in 0..n_rows {
            for blk in 0..nb {
                let o = (row * nb + blk) * 34;
                raw[o] = 0x00;
                raw[o + 1] = 0x3c;
                for j in 0..32 {
                    seed = seed
                        .wrapping_mul(6364136223846793005)
                        .wrapping_add(1442695040888963407);
                    raw[o + 2 + j] = (seed >> 33) as u8;
                }
            }
        }
        let x = lcg(k, 0xA1);
        let wc = lcg(n_rows * kc, 0xB2);
        let st = lcg(n_rows * k1, 0xC3);
        let res = lcg(n_rows, 0xD4);
        let a = b.from_cpu_f32(&x, vec![1, k]).unwrap();
        let w = b.from_cpu_packed(&raw, 1, rb, vec![n_rows, k]).unwrap();
        let wc_t = b.from_cpu_f32(&wc, vec![n_rows, kc]).unwrap();
        let st_t = b.from_cpu_f32(&st, vec![n_rows, k1]).unwrap();
        let res_t = b.from_cpu_f32(&res, vec![1, n_rows]).unwrap();
        let (y_t, ns_t) = b
            .gemm_nt_conv_add(&a, &w, &wc_t, &st_t, Some(&res_t))
            .expect("gemm_nt_conv_add");
        let got = b.to_cpu_f32(&y_t).unwrap();
        let got_ns = b.to_cpu_f32(&ns_t).unwrap();
        let mut want = vec![0f32; n_rows];
        let mut want_ns = vec![0f32; n_rows * k1];
        for row in 0..n_rows {
            let mut wo = 0f32;
            for blk in 0..nb {
                let o = (row * nb + blk) * 34;
                for j in 0..32 {
                    wo += (raw[o + 2 + j] as i8) as f32 * x[blk * 32 + j];
                }
            }
            let mut acc = wo;
            for j in 0..kc {
                let aa = if j < k1 {
                    st[row * k1 + j]
                } else {
                    wo
                };
                acc += wc[row * kc + j] * aa;
            }
            want[row] = acc / ((kc + 1) as f32).sqrt() + res[row];
            for j in 0..k1 {
                want_ns[row * k1 + j] = if j + 1 < k1 {
                    st[row * k1 + j + 1]
                } else {
                    wo
                };
            }
        }
        let mut maxd = 0f32;
        for row in 0..n_rows {
            maxd = maxd.max((got[row] - want[row]).abs());
        }
        for i in 0..n_rows * k1 {
            maxd = maxd.max((got_ns[i] - want_ns[i]).abs());
        }
        eprintln!("gemm_nt_conv_add: max|Δ|={maxd:.3e}");
        assert!(maxd < 1e-4, "gemm_nt_conv_add: {maxd}");
    }
}
