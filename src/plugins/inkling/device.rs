//! Forward Inkling-2 НА УСТРОЙСТВЕ (этап 1.5): та же математика, что в
//! host-оракуле [`super::model`], но композицией опов [`Backend`] — веса и
//! активации остаются в памяти GPU, на хост не читается ничего, кроме
//! финальных логитов (и то по требованию вызывающего).
//!
//! Раскладки — time-major `[T, C]` (строка — токен), как у inkling-опов;
//! host-оракул держит `[C][T]` — это осознанно: device-путь независим от
//! оракула и сверяется с ним тестами (`device_matches_golden`).
//!
//! Состояние на слот (посещение) — KV `[cap, G]` и четыре conv-состояния
//! `[C, K−1]`; на чанк — стек блоков и банк прохода (как в оракуле).

use crate::Tensor;
use crate::backend::Backend;
use crate::error::BackendError;

use super::config::InklingConfig;

/// Веса модели на устройстве. Порядок и имена — как у `LayerWeights`
/// (host); квантованные веса лежат в родном формате (gemm_nt деквантует в
/// ядре), активации — f32.
pub struct DeviceWeights {
    pub embed: Tensor,
    pub embed_norm: Tensor,
    pub out: Tensor,
    pub out_norm: Tensor,
    pub out_res_query: Tensor,
    pub layers: Vec<DeviceLayer>,
    pub loops: Vec<DeviceLoop>,
}

pub struct DeviceLayer {
    pub attn_q: Tensor,
    pub attn_k: Tensor,
    pub attn_v: Tensor,
    pub attn_output: Tensor,
    pub attn_gate: Tensor,
    pub attn_rel: Tensor,
    pub attn_rel_bias: Tensor,
    pub q_clip: Tensor,
    pub rel_clip: Tensor,
    pub sink_proj: Tensor,
    pub k_conv: Tensor,
    pub v_conv: Tensor,
    pub k_conv_proj: Option<Tensor>,
    pub v_conv_proj: Option<Tensor>,
    pub attn_post_conv: Tensor,
    pub ffn_post_conv: Tensor,
    pub attn_norm: Option<Tensor>,
    pub q_inp_norm: Option<Tensor>,
    pub k_inp_norm: Option<Tensor>,
    pub v_inp_norm: Option<Tensor>,
    pub attn_res_query: Option<Tensor>,
    pub ffn_res_query: Tensor,
    pub ffn_norm: Tensor,
    pub gate_inp: Tensor,
    pub exp_probs_bias: Option<Tensor>,
    pub gate_up_exps: Tensor,
    pub down_exps: Tensor,
    /// Формат и байт-на-строку экспертных тензоров: 0 — f32 (фикстура),
    /// 1 — Q8_0, 2 — IQ4_NL, 3 — IQ3_S (боевой IQ3_S-файл: gate_up IQ3_S,
    /// down IQ4_NL). Деквант — в экспертном gemv-ядре.
    pub gu_fmt: u32,
    pub gu_row_bytes: usize,
    pub dn_fmt: u32,
    pub dn_row_bytes: usize,
}

pub struct DeviceLoop {
    pub msg_query: Tensor,
    pub ctrl_down: [Tensor; 4],
    pub ctrl_gain: [Tensor; 4],
    pub ctrl_forget: [Tensor; 4],
}

/// Состояние device-forward: слои KV/conv по слотам посещений.
pub struct DeviceState {
    pub pos: usize,
    /// Слот → (K, V) кэши `[cap, G]`.
    kv: Vec<(Tensor, Tensor)>,
    /// Слот → четыре conv-состояния (k_conv, v_conv, attn_post, ffn_post).
    conv: Vec<[Tensor; 4]>,
    /// per-чанк: стек block-start'ов (слой, `[T, E]`), порядок вставки.
    blocks: Vec<(usize, Tensor)>,
    /// банк прохода: состояния блоков и финальный выход.
    bank_prev: Option<(Vec<Tensor>, Tensor)>,
}

impl DeviceState {
    pub fn new(
        b: &dyn Backend,
        cfg: &InklingConfig,
        n_visits: usize,
        cap: usize,
    ) -> Result<Self, BackendError> {
        let g = cfg.key_length as usize * cfg.head_count_kv[0] as usize;
        let e = cfg.embedding_length as usize;
        let k1 = (cfg.shortconv_l_cache - 1) as usize;
        let hkv = cfg.head_count_kv[0] as usize;
        let mut kv = Vec::with_capacity(n_visits);
        let mut conv = Vec::with_capacity(n_visits);
        for _ in 0..n_visits {
            // kv_update ждёт (B, cap, D) — держим [1, cap, g]
            kv.push((b.zeros(vec![1, cap, g])?, b.zeros(vec![1, cap, g])?));
            conv.push([
                b.zeros(vec![g, k1])?,
                b.zeros(vec![g, k1])?,
                b.zeros(vec![e, k1])?,
                b.zeros(vec![e, k1])?,
            ]);
        }
        let _ = hkv;
        Ok(Self {
            pos: 0,
            kv,
            conv,
            blocks: Vec::new(),
            bank_prev: None,
        })
    }
}

/// Модель на устройстве.
/// Постадийный профайлер посещения (тесты, `INKLING_PROF=1`): время с
/// синхронизацией на границах стадий — точная разбивка, но без перекрытия
/// стадий (для замера долей этого достаточно).
pub mod prof {
    use std::collections::BTreeMap;
    use std::sync::Mutex;

    static ACC: Mutex<Option<BTreeMap<&'static str, (f64, u64)>>> = Mutex::new(None);

    pub fn enabled() -> bool {
        crate::flags::inkling_prof()
    }

    pub fn add(stage: &'static str, secs: f64) {
        let mut g = ACC.lock().unwrap_or_else(|e| e.into_inner());
        let m = g.get_or_insert_with(BTreeMap::new);
        let e = m.entry(stage).or_insert((0.0, 0));
        e.0 += secs;
        e.1 += 1;
    }

    pub fn reset() {
        let mut g = ACC.lock().unwrap_or_else(|e| e.into_inner());
        *g = None;
    }

    /// Печать разбивки: стадия, сумма мс, число вызовов, мс на вызов.
    pub fn report() -> String {
        let g = ACC.lock().unwrap_or_else(|e| e.into_inner());
        let Some(m) = g.as_ref() else {
            return String::from("нет данных профиля");
        };
        let total: f64 = m.values().map(|v| v.0).sum();
        let mut out = String::new();
        for (k, (secs, n)) in m {
            out.push_str(&format!(
                "  {k:<14} {:>8.1} мс  ({n:>4}×, {:>6.2} мс/раз, {:>5.1}%)\n",
                secs * 1e3,
                secs * 1e3 / (*n as f64),
                100.0 * secs / total.max(1e-12)
            ));
        }
        out.push_str(&format!("  ИТОГО          {:>8.1} мс\n", total * 1e3));
        out
    }
}

pub struct InklingDevice<'a> {
    pub b: &'a dyn Backend,
    pub cfg: InklingConfig,
    pub w: DeviceWeights,
    /// Единицы для нормы без веса (v-norm по головам): `rmsnorm_head`
    /// требует тензор веса.
    ones: Tensor,
    passes: u32,
}

/// Маркер стадии: при выключенном `INKLING_PROF` — один атомарный флаг.
macro_rules! stage {
    ($b:expr, $last:expr, $name:literal) => {
        if prof::enabled() {
            $b.synchronize()?;
            let now = std::time::Instant::now();
            prof::add($name, (now - $last).as_secs_f64());
            $last = now;
        }
    };
}

impl<'a> InklingDevice<'a> {
    pub fn new(
        b: &'a dyn Backend,
        cfg: InklingConfig,
        w: DeviceWeights,
    ) -> Result<Self, BackendError> {
        let d = cfg.key_length as usize;
        let ones = b.from_cpu_f32(&vec![1.0f32; d], vec![d])?;
        let passes = cfg.loop_count;
        Ok(Self {
            b,
            cfg,
            w,
            ones,
            passes,
        })
    }

    pub fn set_passes(&mut self, passes: u32) {
        self.passes = passes.clamp(1, self.cfg.loop_count.max(1));
    }

    pub fn n_visits(&self) -> u32 {
        self.cfg.block_count + self.passes.saturating_sub(1) * self.cfg.loop_len()
    }

    /// Один чанк токенов: логиты `[T, vocab]` (f32, на устройстве).
    pub fn forward_chunk(
        &self,
        st: &mut DeviceState,
        tokens: &[u32],
    ) -> Result<Tensor, BackendError> {
        let b = self.b;
        let cfg = &self.cfg;
        let t = tokens.len();
        if t == 0 {
            return Err(BackendError::UnsupportedFormat(
                "Inkling: пустой чанк".into(),
            ));
        }
        let e = cfg.embedding_length as usize;
        let pos0 = st.pos;
        st.blocks.clear();
        st.bank_prev = None;

        // ── эмбеддинги + emb-норма ──
        let y = b.zeros(vec![t, e])?;
        b.embedding(tokens, &self.w.embed, &y)?;
        let x0 = b.zeros(vec![t, e])?;
        b.rmsnorm(&y, &self.w.embed_norm, &x0, cfg.rms_eps)?;

        let start = cfg.loop_start as usize;
        let end = cfg.loop_end as usize;
        let n_layer = cfg.block_count as usize;
        let core = end - start;

        // ── три цикла: прелюдия → проходы ядра → кода ──
        // Трасса по посещениям ВСЕХ проходов (для бисекта OCL↔CUDA): пишется
        // в файл `INKLING_VISIT_DUMP`, по одному e-вектору последней позиции.
        let dump_path = std::env::var("INKLING_VISIT_DUMP").ok();
        let mut trace: Vec<f32> = Vec::new();
        let rec = |x: &Tensor, tr: &mut Vec<f32>| -> Result<(), BackendError> {
            if dump_path.is_some() {
                let v = b.to_cpu_f32(x)?;
                tr.extend_from_slice(&v[(t - 1) * e..t * e]);
            }
            Ok(())
        };
        let mut cur = x0;
        for il in 0..start {
            cur = self.visit(st, il, il, 0, &cur, t, pos0, None)?;
            rec(&cur, &mut trace)?;
        }
        let prelude_x = cur.clone();
        let prelude_blocks = st.blocks.clone();
        // Банк прохода: состояния core-block-start'ов после прелюдии + выход
        // прохода. Проход 0 банка не имеет; проходы 1+ читают банк прошлого.
        let mut bank: Option<(Vec<Tensor>, Tensor)> = None;
        for pas in 0..self.passes as usize {
            if pas > 0 {
                cur = prelude_x.clone();
                st.blocks = prelude_blocks.clone();
            }
            st.bank_prev = bank.clone();
            for ip in start..end {
                let slot = if pas == 0 {
                    ip
                } else {
                    n_layer + (pas - 1) * core + (ip - start)
                };
                cur = self.visit(st, ip, slot, pas, &cur, t, pos0, st.bank_prev.clone())?;
                rec(&cur, &mut trace)?;
            }
            // Оракул: `st.blocks[prelude_len + 1 ..]` — пропускается ПЕРВЫЙ
            // core block-start (слой loop_start), остальные идут в банк.
            let skip = (prelude_blocks.len() + 1).min(st.blocks.len());
            let states: Vec<Tensor> = st.blocks[skip..].iter().map(|(_, m)| m.clone()).collect();
            bank = Some((states, cur.clone()));
        }
        let mut y = cur.clone();
        for il in end..n_layer {
            y = self.visit(st, il, il, 0, &y, t, pos0, None)?;
            rec(&y, &mut trace)?;
        }
        if let Some(p) = &dump_path {
            let mut bytes = Vec::with_capacity(trace.len() * 4);
            for v in &trace {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(p, &bytes);
        }

        // ── выход: out_norm → depth-mix с out_res_query → lm_head ──
        let nrm = self.stack_blocks(st, &y, t, e)?;
        let q = &self.w.out_res_query;
        let nq = q.numel() / e;
        let mixed = self.take_mixed(&nrm, q, nq, e)?;
        let normed = b.zeros(vec![t, e])?;
        b.rmsnorm(&mixed, &self.w.out_norm, &normed, cfg.rms_eps)?;
        let vocab = self.w.out.shape()[0]; // padded
        let logits = b.zeros(vec![t, vocab])?;
        b.gemm_nt(&normed, &self.w.out, &logits)?;
        st.pos += t;
        // Softcap логитов (s·tanh(l/s)) и обрезка до неполного словаря —
        // ровно как host-оракул. Softcap пока на хосте: T·vocab чисел на
        // чанк, это не горячий путь (на декоде T=1).
        let unpadded = cfg.vocab_size_unpadded as usize;
        if cfg.final_logit_softcapping > 0.0 || unpadded != vocab {
            let lv = b.to_cpu_f32(&logits)?;
            let mut out = Vec::with_capacity(t * unpadded);
            for j in 0..t {
                let row = &lv[j * vocab..(j + 1) * vocab];
                let mut r: Vec<f32> = row[..unpadded].to_vec();
                if cfg.final_logit_softcapping > 0.0 {
                    let sc = cfg.final_logit_softcapping;
                    for v in r.iter_mut() {
                        *v = sc * (*v / sc).tanh();
                    }
                }
                out.extend_from_slice(&r);
            }
            return b.from_cpu_f32(&out, vec![t, unpadded]);
        }
        Ok(logits)
    }

    /// Стек блоков + текущее состояние → `[ns, T, E]` (newest first), как в
    /// оракуле (`mix_states` сам разворачивает порядок).
    pub(crate) fn stack_blocks(
        &self,
        st: &DeviceState,
        cur: &Tensor,
        t: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        let b = self.b;
        let ns = st.blocks.len() + 1;
        // kv_update-строки: (1, ns, T·E) — строка слота целиком
        let buf = b.zeros(vec![1, ns, t * e])?;
        // Строка слота — T·E подряд: пишем поблочно через kv_update
        // (dst [1, ns, T·E] ← src [1, 1, T·E] в строку si) — 1 запуск на блок.
        // порядок слотов — как в оракуле `mix_states`: новейший блок первым,
        // текущее состояние последним (mix_states идёт по states.rev()).
        let nb = st.blocks.len();
        for (si, (_, m)) in st.blocks.iter().enumerate() {
            let src = m.view(vec![1, 1, t * e]);
            b.kv_update(&buf, &src, nb - 1 - si)?;
        }
        let src = cur.view(vec![1, 1, t * e]);
        b.kv_update(&buf, &src, ns - 1)?;
        Ok(buf.view(vec![ns, t, e]))
    }

    /// `inkling_mix` по стеку: возвращает первый запрос (`[T, E]`).
    pub(crate) fn take_mixed(
        &self,
        states: &Tensor,
        query: &Tensor,
        nq: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        let q = query.view(vec![nq, e]);
        // первый запрос напрямую: [T, E] без смещённых видов
        self.b.inkling_mix(states, &q, Some(0))
    }

    /// Тестовая обёртка одного посещения (см. `parity::parity_visit_real`).
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn visit_pub(
        &self,
        st: &mut DeviceState,
        phys: usize,
        slot: usize,
        pas: usize,
        x: &crate::Tensor,
        t: usize,
        pos0: usize,
        msg: Option<(Vec<crate::Tensor>, crate::Tensor)>,
    ) -> Result<crate::Tensor, BackendError> {
        self.visit(st, phys, slot, pas, x, t, pos0, msg)
    }

    /// Одно посещение слоя (аналог `InklingModel::visit`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn visit(
        &self,
        st: &mut DeviceState,
        phys: usize,
        slot: usize,
        pas: usize,
        x: &Tensor,
        t: usize,
        pos0: usize,
        msg: Option<(Vec<Tensor>, Tensor)>,
    ) -> Result<Tensor, BackendError> {
        let b = self.b;
        let cfg = &self.cfg;
        let e = cfg.embedding_length as usize;
        let h = cfg.head_count[phys] as usize;
        let hkv = cfg.head_count_kv[phys] as usize;
        let d = cfg.key_length as usize;
        let nr = cfg.relative_length as usize;
        let g = hkv * d;
        let k_conv = cfg.shortconv_l_cache as usize;
        let f = cfg.expert_ff[phys] as usize;
        let s_exp = cfg.expert_count as usize;
        let k_used = cfg.expert_used_count as usize;
        let swa = cfg.is_swa(phys as u32);
        let lw = &self.w.layers[phys];

        let mut stage_t = std::time::Instant::now();
        #[cfg(test)]
        if prof::enabled() {
            b.synchronize()?;
            stage_t = std::time::Instant::now();
        }
        // ── вход: depth-mix (+ control кросс-прохода) ──
        let mut iq;
        let mut ik;
        let mut iv;
        if phys > 0 {
            let states = self.stack_blocks(st, x, t, e)?;
            let rq = lw.attn_res_query.as_ref().ok_or_else(|| {
                BackendError::Shape(format!("Inkling: blk.{phys} без attn_res_query"))
            })?;
            let nq = rq.numel() / e;
            let rqv = rq.view(vec![nq, e]);
            // [nq, T, E]: 1 — q=k=v, 3 — три отдельных входа (pick — без видов)
            iq = self.b.inkling_mix(&states, &rqv, Some(0))?;
            ik = if nq >= 2 {
                self.b.inkling_mix(&states, &rqv, Some(1))?
            } else {
                iq.clone()
            };
            iv = if nq >= 3 {
                self.b.inkling_mix(&states, &rqv, Some(2))?
            } else {
                iq.clone()
            };
        } else {
            iq = x.clone();
            ik = x.clone();
            iv = x.clone();
        }
        if let (Some((states, out)), true) = (&msg, pas > 0) {
            let lw_loop = &self.w.loops[phys - cfg.loop_start as usize];
            let m = self.messages(lw_loop, states, out, e, t)?;
            iq = b.inkling_control(
                &iq,
                &m[0],
                &lw_loop.ctrl_down[0],
                &lw_loop.ctrl_gain[0],
                &lw_loop.ctrl_forget[0],
            )?;
            ik = b.inkling_control(
                &ik,
                &m[1],
                &lw_loop.ctrl_down[1],
                &lw_loop.ctrl_gain[1],
                &lw_loop.ctrl_forget[1],
            )?;
            iv = b.inkling_control(
                &iv,
                &m[2],
                &lw_loop.ctrl_down[2],
                &lw_loop.ctrl_gain[2],
                &lw_loop.ctrl_forget[2],
            )?;
        }

        // ── входные нормы ──
        if swa {
            let norm = lw.attn_norm.as_ref().unwrap();
            iq = self.rms(&iq, norm, t, e)?;
            if msg.is_some() && pas > 0 {
                ik = self.rms(&ik, norm, t, e)?;
                iv = self.rms(&iv, norm, t, e)?;
            } else {
                ik = iq.clone();
                iv = iq.clone();
            }
        } else {
            iq = self.rms(&iq, lw.q_inp_norm.as_ref().unwrap(), t, e)?;
            ik = self.rms(&ik, lw.k_inp_norm.as_ref().unwrap(), t, e)?;
            iv = self.rms(&iv, lw.v_inp_norm.as_ref().unwrap(), t, e)?;
        }
        stage!(b, stage_t, "1_mix+norm");
        // ── проекции ──
        let qp = b.zeros(vec![t, h * d])?;
        b.gemm_nt(&iq, &lw.attn_q, &qp)?;
        let kp = b.zeros(vec![t, g])?;
        b.gemm_nt(&ik, &lw.attn_k, &kp)?;
        let vp = b.zeros(vec![t, g])?;
        b.gemm_nt(&iv, &lw.attn_v, &vp)?;
        let rp = b.zeros(vec![t, h * nr])?;
        b.gemm_nt(&iq, &lw.attn_rel, &rp)?;

        let mut q = b.inkling_clip_heads(&qp, Some(&lw.q_clip), h, d, cfg.qk_clip)?;
        let mut r = b.inkling_clip_heads(&rp, Some(&lw.rel_clip), h, nr, cfg.relative_clip)?;

        // ── conv K/V (с динамическими кранами на full-слоях) ──
        let (kdyn, vdyn) = if swa {
            (None, None)
        } else {
            let kd = b.zeros(vec![t, k_conv * hkv])?;
            b.gemm_nt(&ik, lw.k_conv_proj.as_ref().unwrap(), &kd)?;
            let vd = b.zeros(vec![t, k_conv * hkv])?;
            b.gemm_nt(&iv, lw.v_conv_proj.as_ref().unwrap(), &vd)?;
            (Some(kd), Some(vd))
        };
        let (kc, kstate) = b.inkling_conv(&kp, &lw.k_conv, kdyn.as_ref(), &st.conv[slot][0])?;
        let k = b.inkling_clip_heads(&kc, None, hkv, d, cfg.qk_clip)?;
        let (vc, vstate) = b.inkling_conv(&vp, &lw.v_conv, vdyn.as_ref(), &st.conv[slot][1])?;
        // v: RMS без веса по головам (единичный вес)
        let v = b.zeros(vec![t, g])?;
        b.rmsnorm_head(&vc, &self.ones, &v, hkv, cfg.rms_eps)?;

        // ── tau на full-слоях: q и r растягиваются по позиции ──
        if !swa {
            let mut tau = vec![0.0f32; t];
            for (j, tv) in tau.iter_mut().enumerate() {
                *tv = 1.0
                    + cfg.log_scale_alpha
                        * (((pos0 + j + 1) as f32 / cfg.log_scale_floor as f32).max(1.0)).ln();
            }
            let tau_t = b.from_cpu_f32(&tau, vec![t])?;
            let q2 = b.zeros(vec![t, h * d])?;
            b.mul_rows(&q, &tau_t, &q2)?;
            q = q2;
            let r2 = b.zeros(vec![t, h * nr])?;
            b.mul_rows(&r, &tau_t, &r2)?;
            r = r2;
        }

        // ── KV-кэш: дописать текущий чанк ──
        let s_now = pos0 + t;
        {
            let (kck, vck) = &st.kv[slot];
            let ksrc = k.view(vec![1, t, g]);
            let vsrc = v.view(vec![1, t, g]);
            b.kv_update(kck, &ksrc, pos0)?;
            b.kv_update(vck, &vsrc, pos0)?;
        }
        let (kck, vck) = &st.kv[slot];

        stage!(b, stage_t, "2_proj+conv");
        // ── таблица относительных позиций + внимание ──
        let x_ext = if swa {
            cfg.sliding_window as usize
        } else {
            cfg.relative_extent as usize
        };
        let sink = b.zeros(vec![t, h])?;
        b.gemm_nt(&iq, &lw.sink_proj, &sink)?;
        let table = b.inkling_rel_table(&r, &lw.attn_rel_bias, &sink, nr, x_ext)?;
        let window = if swa {
            Some(cfg.sliding_window as usize)
        } else {
            None
        };
        let o = b.inkling_attn(
            &q, kck, vck, &table, h, hkv, d, x_ext, pos0, t, window, s_now,
        )?;

        #[cfg(test)]
        if std::env::var("INKLING_TRACE2").is_ok() {
            let n = |x: &crate::Tensor| -> f32 {
                b.to_cpu_f32(x)
                    .unwrap()
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt()
            };
            eprintln!(
                "D{phys}: |iq|={:.8} |qp|={:.6} |q|={:.8} |r|={:.6} |k|={:.6} |v|={:.6} |o|={:.6} |sink|={:.6} |tab|={:.6}",
                n(&iq),
                n(&qp),
                n(&q),
                n(&r),
                n(&k),
                n(&v),
                n(&o),
                n(&sink),
                n(&table)
            );
        }
        stage!(b, stage_t, "3_attn");
        // ── выходной гейт + post-conv ──
        let gate = b.zeros(vec![t, h * d])?;
        b.gemm_nt(&iq, &lw.attn_gate, &gate)?;
        let sig = b.zeros(vec![t, h * d])?;
        b.sigmoid(&gate, &sig)?;
        let og = b.zeros(vec![t, h * d])?;
        b.mul(&o, &sig, &og)?;
        let wo = b.zeros(vec![t, e])?;
        b.gemm_nt(&og, &lw.attn_output, &wo)?;
        let (a, astate) = b.inkling_conv(&wo, &lw.attn_post_conv, None, &st.conv[slot][2])?;
        st.conv[slot][0] = kstate;
        st.conv[slot][1] = vstate;
        st.conv[slot][2] = astate;

        // ── блок: первый слой блока не прибавляет остаток ──
        let block_start = phys.is_multiple_of(cfg.attn_res_block_size as usize);
        #[cfg(test)]
        if std::env::var("INKLING_TRACE2").is_ok() {
            let n = |x: &crate::Tensor| -> f32 {
                b.to_cpu_f32(x)
                    .unwrap()
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt()
            };
            eprintln!("D{phys}: |a|={:.4}", n(&a));
        }
        let h_mid = if block_start {
            stack_push_dev(&mut st.blocks, phys, x.clone());
            a
        } else {
            let add = b.zeros(vec![t, e])?;
            b.add(x, &a, &add)?;
            add
        };

        stage!(b, stage_t, "4_attn_out");
        // ── FFN: mix → control → norm → MoE ──
        let states = self.stack_blocks(st, &h_mid, t, e)?;
        let mq = &lw.ffn_res_query;
        let nq = mq.numel() / e;
        let mut m_in = self
            .b
            .inkling_mix(&states, &mq.view(vec![nq, e]), Some(0))?;
        if let (Some((bstates, out)), true) = (&msg, pas > 0) {
            let lw_loop = &self.w.loops[phys - cfg.loop_start as usize];
            let msgs = self.messages(lw_loop, bstates, out, e, t)?;
            m_in = b.inkling_control(
                &m_in,
                &msgs[3],
                &lw_loop.ctrl_down[3],
                &lw_loop.ctrl_gain[3],
                &lw_loop.ctrl_forget[3],
            )?;
        }
        m_in = self.rms(&m_in, &lw.ffn_norm, t, e)?;
        stage!(b, stage_t, "5_ffn_in");
        let f_moe = self.moe(lw, &m_in, s_exp, k_used, f, e, t)?;
        stage!(b, stage_t, "6_moe");
        #[cfg(test)]
        if std::env::var("INKLING_TRACE2").is_ok() {
            let n = |x: &crate::Tensor| -> f32 {
                b.to_cpu_f32(x)
                    .unwrap()
                    .iter()
                    .map(|v| v * v)
                    .sum::<f32>()
                    .sqrt()
            };
            eprintln!(
                "D{phys}: |h_mid|={:.4} |m_in|={:.4} |f|={:.4}",
                n(&h_mid),
                n(&m_in),
                n(&f_moe)
            );
        }
        let (f_post, fstate) =
            b.inkling_conv(&f_moe, &lw.ffn_post_conv, None, &st.conv[slot][3])?;
        st.conv[slot][3] = fstate;
        let y_out = b.zeros(vec![t, e])?;
        b.add(&h_mid, &f_post, &y_out)?;
        stage!(b, stage_t, "7_ffn_out");
        let _ = stage_t;

        Ok(y_out)
    }

    fn rms(&self, x: &Tensor, w: &Tensor, t: usize, e: usize) -> Result<Tensor, BackendError> {
        let y = self.b.zeros(vec![t, e])?;
        self.b.rmsnorm(x, w, &y, self.cfg.rms_eps)?;
        Ok(y)
    }

    /// Cross-pass сообщения: 4 depth-mix по банку прошлого прохода.
    fn messages(
        &self,
        lw_loop: &DeviceLoop,
        states: &[Tensor],
        out: &Tensor,
        e: usize,
        t: usize,
    ) -> Result<[Tensor; 4], BackendError> {
        let b = self.b;
        // стек: состояния (как есть) + выход прохода, порядок — как в оракуле
        let ns = states.len() + 1;
        let buf = b.zeros(vec![1, ns, t * e])?;
        for (si, m) in states.iter().enumerate() {
            let src = m.view(vec![1, 1, t * e]);
            b.kv_update(&buf, &src, si)?;
        }
        let src = out.view(vec![1, 1, t * e]);
        b.kv_update(&buf, &src, ns - 1)?;
        let nq = lw_loop.msg_query.numel() / e;
        let states_view = buf.view(vec![ns, t, e]);
        let qv = lw_loop.msg_query.view(vec![nq, e]);
        let mut out_msgs: Vec<Tensor> = Vec::with_capacity(4);
        for i in 0..4 {
            out_msgs.push(b.inkling_mix(&states_view, &qv, Some(i))?);
        }
        Ok([
            out_msgs[0].clone(),
            out_msgs[1].clone(),
            out_msgs[2].clone(),
            out_msgs[3].clone(),
        ])
    }

    /// MoE посещения: роутер на устройстве + эксперты по слотам.
    #[allow(clippy::too_many_arguments)]
    fn moe(
        &self,
        lw: &DeviceLayer,
        m_in: &Tensor,
        s_exp: usize,
        k_used: usize,
        f: usize,
        e: usize,
        t: usize,
    ) -> Result<Tensor, BackendError> {
        let b = self.b;
        let cfg = &self.cfg;
        // логиты роутера [T, S]
        let logits = b.zeros(vec![t, s_exp])?;
        b.gemm_nt(m_in, &lw.gate_inp, &logits)?;
        let ids = b.zeros(vec![t, k_used])?;
        let wts = b.zeros(vec![t, k_used])?;
        let dev_route = b
            .inkling_route(
                &logits,
                lw.exp_probs_bias.as_ref(),
                &ids,
                &wts,
                k_used,
                cfg.expert_weights_scale,
            )
            .is_ok();
        // Host-фолбэк (бэкенд без роутера на устройстве, напр. CPU-эталон):
        // явный. При работающем роутере на устройстве ids/weights остаются в
        // VRAM — раньше они всё равно копировались на хост и обратно, что давало
        // ДВЕ полные синхронизации потока на каждое посещение (главная статья
        // 4.2 мс в профиле MoE).
        let (ids_v, _wts_v): (Vec<usize>, Vec<f32>) = if dev_route {
            (Vec::new(), Vec::new())
        } else {
            let lv = b.to_cpu_f32(&logits)?;
            let bv = match lw.exp_probs_bias.as_ref() {
                Some(bb) => Some(b.to_cpu_f32(bb)?),
                None => None,
            };
            let mc = crate::moe::MoeConfig {
                n_expert: s_exp,
                n_expert_used: k_used,
                ffn_dim: f,
                gating: crate::moe::Gating::Sigmoid,
                norm_topk_prob: false,
                expert_weights_scale: cfg.expert_weights_scale,
                n_expert_groups: 0,
                n_group_used: 0,
                n_expert_shared: 0,
                shared_ffn: 0,
            };
            let mut iv = vec![0u32; t * k_used];
            let mut wv = vec![0.0f32; t * k_used];
            let mut eids = Vec::with_capacity(k_used);
            let mut ews = Vec::with_capacity(k_used);
            for j in 0..t {
                mc.route_row_with_bias(
                    &lv[j * s_exp..(j + 1) * s_exp],
                    bv.as_ref().map(|v| &v[..]),
                    &mut eids,
                    &mut ews,
                );
                for sl in 0..k_used {
                    iv[j * k_used + sl] = eids[sl];
                    wv[j * k_used + sl] = ews[sl];
                }
            }
            (iv.into_iter().map(|x| x as usize).collect(), wv)
        };
        // Батчевый путь (mul_mat_id): пары (токен, слот) считаются одним
        // запуском на проекцию — было 4 запуска НА ПАРУ (32 при k=8).
        // В host-фолбэке device-тензоры ids/wts не заполнены — поднимаем их
        // из посчитанных векторов (числа id < 2^24 в f32 точны).
        let n_pairs = t * k_used;
        let (ids_dev, wts_dev) = if dev_route {
            (ids, wts)
        } else {
            let iv32: Vec<f32> = ids_v.iter().map(|&i| i as f32).collect();
            (
                b.from_cpu_f32(&iv32, vec![t, k_used])?,
                b.from_cpu_f32(&_wts_v, vec![t, k_used])?,
            )
        };
        let ids_flat = ids_dev.view(vec![n_pairs]);
        let w_flat = wts_dev.view(vec![n_pairs]);
        let mut moe_t = std::time::Instant::now();
        if prof::enabled() {
            b.synchronize()?;
            moe_t = std::time::Instant::now();
        }
        stage!(b, moe_t, "6a_router");
        // gate/up: строка активации общая на токен (per_slot = false)
        // gate/up: строка активации общая на токен (per_slot = false);
        // fmt=0 (f32) батчевое ядро тоже умеет — фолбэков нет.
        let gu_batch = b.inkling_experts_mv_q(
            m_in,
            &lw.gate_up_exps,
            &ids_flat,
            n_pairs,
            k_used,
            2 * f,
            false,
            lw.gu_fmt,
            lw.gu_row_bytes,
        )?;
        stage!(b, moe_t, "6b_gate_up");
        let act = b.inkling_situ(&gu_batch, f, cfg.situ_beta, cfg.situ_linear_beta)?;
        stage!(b, moe_t, "6c_situ");
        // down: у каждой пары своя строка активации (per_slot = true)
        let dn_batch = b.inkling_experts_mv_q(
            &act,
            &lw.down_exps,
            &ids_flat,
            n_pairs,
            k_used,
            e,
            true,
            lw.dn_fmt,
            lw.dn_row_bytes,
        )?;
        // взвешенная сумма слотов: 1 запуск вместо k на токен
        let out = b.inkling_moe_acc(&dn_batch, &w_flat, t, k_used, e)?;
        stage!(b, moe_t, "6d_down+acc");
        let _ = moe_t;
        Ok(out)
    }
}

fn stack_push_dev(blocks: &mut Vec<(usize, Tensor)>, layer: usize, x: Tensor) {
    if let Some(pos) = blocks.iter().position(|(l, _)| *l == layer) {
        blocks.remove(pos);
    }
    blocks.push((layer, x));
}

/// Загрузить веса на устройство из host-f32 (оракульный путь; боевой
/// квантованный загрузчик — `load_device` ниже, этап 1.6).
pub fn upload_from_host(
    b: &dyn Backend,
    cfg: &InklingConfig,
    w: &super::load::InklingWeights,
) -> Result<DeviceWeights, BackendError> {
    let e = cfg.embedding_length as usize;
    let up = |v: &[f32], rows: usize, cols: usize| -> Result<Tensor, BackendError> {
        b.from_cpu_f32(v, vec![rows, cols])
    };
    let mut layers = Vec::with_capacity(w.layers.len());
    for (i, l) in w.layers.iter().enumerate() {
        let h = cfg.head_count[i] as usize;
        let hkv = cfg.head_count_kv[i] as usize;
        let d = cfg.key_length as usize;
        let nr = cfg.relative_length as usize;
        let f = cfg.expert_ff[i] as usize;
        let s_exp = cfg.expert_count as usize;
        let n_out = |rows: usize| rows;
        layers.push(DeviceLayer {
            attn_q: up(&l.attn_q, h * d, e)?,
            attn_k: up(&l.attn_k, hkv * d, e)?,
            attn_v: up(&l.attn_v, hkv * d, e)?,
            attn_output: up(&l.attn_output, e, h * d)?,
            attn_gate: up(&l.attn_gate, h * d, e)?,
            attn_rel: up(&l.attn_rel, h * nr, e)?,
            // [X_rows, nr]: строк бинов столько, сколько в тензоре (X = W
            // для SWA, Xf для full; в модели они совпадают)
            attn_rel_bias: up(&l.attn_rel_bias, l.attn_rel_bias.len() / nr, nr)?,
            q_clip: up(&l.q_clip, h * d, 1)?,
            rel_clip: up(&l.rel_clip, h * nr, 1)?,
            sink_proj: up(&l.sink_proj, h, e)?,
            k_conv: up(&l.k_conv, hkv * d, cfg.shortconv_l_cache as usize)?,
            v_conv: up(&l.v_conv, hkv * d, cfg.shortconv_l_cache as usize)?,
            k_conv_proj: match &l.k_conv_proj {
                Some(v) => Some(up(v, cfg.shortconv_l_cache as usize * hkv, e)?),
                None => None,
            },
            v_conv_proj: match &l.v_conv_proj {
                Some(v) => Some(up(v, cfg.shortconv_l_cache as usize * hkv, e)?),
                None => None,
            },
            attn_post_conv: up(&l.attn_post_conv, e, cfg.shortconv_l_cache as usize)?,
            ffn_post_conv: up(&l.ffn_post_conv, e, cfg.shortconv_l_cache as usize)?,
            attn_norm: match &l.attn_norm {
                Some(v) => Some(up(v, e, 1)?),
                None => None,
            },
            q_inp_norm: match &l.q_inp_norm {
                Some(v) => Some(up(v, e, 1)?),
                None => None,
            },
            k_inp_norm: match &l.k_inp_norm {
                Some(v) => Some(up(v, e, 1)?),
                None => None,
            },
            v_inp_norm: match &l.v_inp_norm {
                Some(v) => Some(up(v, e, 1)?),
                None => None,
            },
            attn_res_query: match &l.attn_res_query {
                Some(v) => Some(up(v, n_out(v.len() / e), e)?),
                None => None,
            },
            ffn_res_query: up(&l.ffn_res_query, l.ffn_res_query.len() / e, e)?,
            ffn_norm: up(&l.ffn_norm, e, 1)?,
            gate_inp: up(&l.gate_inp, s_exp, e)?,
            exp_probs_bias: match &l.exp_probs_bias {
                Some(v) => Some(up(v, s_exp, 1)?),
                None => None,
            },
            gate_up_exps: up(&l.gate_up_exps, s_exp * 2 * f, e)?,
            down_exps: up(&l.down_exps, s_exp * e, f)?,
            gu_fmt: 0,
            gu_row_bytes: 4 * e,
            dn_fmt: 0,
            dn_row_bytes: 4 * f,
        });
    }
    let mut loops = Vec::with_capacity(w.loops.len());
    let rank = cfg.gate_rank as usize;
    for l in &w.loops {
        loops.push(DeviceLoop {
            msg_query: up(&l.msg_query, 4, e)?,
            ctrl_down: [
                up(&l.ctrl_down[0], rank, 2 * e)?,
                up(&l.ctrl_down[1], rank, 2 * e)?,
                up(&l.ctrl_down[2], rank, 2 * e)?,
                up(&l.ctrl_down[3], rank, 2 * e)?,
            ],
            ctrl_gain: [
                up(&l.ctrl_gain[0], e, rank)?,
                up(&l.ctrl_gain[1], e, rank)?,
                up(&l.ctrl_gain[2], e, rank)?,
                up(&l.ctrl_gain[3], e, rank)?,
            ],
            ctrl_forget: [
                up(&l.ctrl_forget[0], e, rank)?,
                up(&l.ctrl_forget[1], e, rank)?,
                up(&l.ctrl_forget[2], e, rank)?,
                up(&l.ctrl_forget[3], e, rank)?,
            ],
        });
    }
    let vocab = cfg.vocab_size as usize;
    Ok(DeviceWeights {
        embed: up(&w.embed, vocab, e)?,
        embed_norm: up(&w.embed_norm, e, 1)?,
        out: up(&w.out, cfg.vocab_size as usize, e)?,
        out_norm: up(&w.out_norm, e, 1)?,
        out_res_query: up(&w.out_res_query, w.out_res_query.len() / e, e)?,
        layers,
        loops,
    })
}

/// Загрузка БОЕВОГО GGUF прямо в device-тензоры (этап 1.5/1.6): не-эксперты
/// — через `upload_q` (нативный квант там, где бэкенд умеет; Q8_0 идёт
/// int8-ядром), эксперты — упакованными как есть (IQ3_S/IQ4_NL читаются
/// экспертным gemv-ядром с деквантом), f32 — как есть.
pub fn load_device(
    b: &dyn Backend,
    cfg: &InklingConfig,
    wm: &crate::weights_map::WeightsMap<'_>,
) -> Result<DeviceWeights, BackendError> {
    let e = cfg.embedding_length as usize;
    // Не-экспертный тензор: нативный квант через upload_q (Q8_0 → int8,
    // Q4_K/Q6_K/… → свои ядра, остальное — деквант в f32).
    let q = |name: &str, rows: usize, cols: usize| -> Result<Tensor, BackendError> {
        crate::qwen3::Qwen3Model::upload_q(b, wm, name, vec![rows, cols])
    };
    // Тензоры, которые читают НЕ-gemm опы (нормы, гейты цикла, клипы,
    // свёртки, depth-mix запросы) обязаны быть f32: опа конвертирует их в
    // host-эмуляциях или читает element-wise. Квант там недопустим.
    let f32t = |name: &str, rows: usize, cols: usize| -> Result<Tensor, BackendError> {
        let wt = wm
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("missing {name}")))?;
        b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![rows, cols])
    };
    // Экспертный тензор: плоский [E·rows, cols] в родном формате + метаданные
    // для квантованного gemv (fmt, байт-на-строку).
    let exp = |name: &str,
               n_exp: usize,
               rows: usize,
               cols: usize|
     -> Result<(Tensor, u32, usize), BackendError> {
        let wt = wm
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("missing {name}")))?;
        let rb = wt.format.row_bytes(cols);
        // Код формата — общая таблица `quant_fmt_code` (та же, что у
        // обобщённого dequant-GEMM): экспертный gemv понимает все 3/4-битные
        // форматы GGML, а не только IQ3_S/IQ4_NL.
        let fmt = match wt.format.quant_fmt_code() {
            Some(c) => c,
            None => {
                return Err(BackendError::UnsupportedFormat(format!(
                    "{name}: формат экспертов {:?} не поддержан (нет кода deq_elem)",
                    wt.format
                )));
            }
        };
        let plain_f32 = matches!(
            wt.format,
            crate::dtype::WeightFormat::Plain(crate::dtype::Dtype::F32)
        );
        // ВАЖНО: квантованные эксперты грузим СТРОКАМИ (from_cpu_packed), а
        // не через from_quantized: у специализированных хранилищ (Q4_K/Q6_K/
        // Q8_0) байты переставлены в kb-major под их быстрые ядра, а
        // экспертный gemv читает строки row-major. f32-эксперты идут
        // обычным путём (их читает plain-ядро через as_cuda()).
        // Дисковый тир (Swiftlet-подход): если заданы слоты и путь к GGUF,
        // эксперты не поднимаются в VRAM целиком — тензор читает их pread'ом
        // в LRU-слоты по требованию. Иначе — прежний полный буфер.
        let paged_slots: usize = std::env::var("INKLING_EXPERT_SLOTS")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let gguf_path = std::env::var("INFER_INKLING_TEST_GGUF").ok();
        let t = if !plain_f32
            && paged_slots > 0
            && let Some(p) = &gguf_path
        {
            b.from_experts_paged(
                std::path::Path::new(p),
                wt.offset,
                fmt,
                rb,
                vec![n_exp * rows, cols],
                n_exp,
                paged_slots,
            )?
        } else if plain_f32 {
            b.from_quantized(wt.raw(), vec![n_exp * rows, cols], wt.format)?
        } else {
            b.from_cpu_packed(wt.raw(), fmt, rb, vec![n_exp * rows, cols])?
        };
        Ok((t, fmt, rb))
    };

    let mut layers = Vec::with_capacity(cfg.block_count as usize);
    for i in 0..cfg.block_count {
        let iu = i as usize;
        let nm = |t: &str| format!("blk.{i}.{t}");
        let h = cfg.head_count[iu] as usize;
        let hkv = cfg.head_count_kv[iu] as usize;
        let d = cfg.key_length as usize;
        let nr = cfg.relative_length as usize;
        let f = cfg.expert_ff[iu] as usize;
        let s_exp = cfg.expert_count as usize;
        let kc = cfg.shortconv_l_cache as usize;
        let swa = cfg.is_swa(i);
        let (gu, gu_fmt, gu_rb) = exp(&nm("ffn_gate_up_exps.weight"), s_exp, 2 * f, e)?;
        let (dn, dn_fmt, dn_rb) = exp(&nm("ffn_down_exps.weight"), s_exp, e, f)?;
        let gate_inp = q(&nm("ffn_gate_inp.weight"), s_exp, e)?;
        layers.push(DeviceLayer {
            attn_q: q(&nm("attn_q.weight"), h * d, e)?,
            attn_k: q(&nm("attn_k.weight"), hkv * d, e)?,
            attn_v: q(&nm("attn_v.weight"), hkv * d, e)?,
            attn_output: q(&nm("attn_output.weight"), e, h * d)?,
            attn_gate: q(&nm("attn_gate.weight"), h * d, e)?,
            attn_rel: q(&nm("attn_rel.weight"), h * nr, e)?,
            attn_rel_bias: {
                let wt = wm.get(&nm("attn_rel_bias.weight")).ok_or_else(|| {
                    BackendError::Shape(format!("missing {}", nm("attn_rel_bias.weight")))
                })?;
                let rows = (wt.numel() as usize) / nr;
                b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![rows, nr])?
            },
            q_clip: {
                let wt = wm.get(&nm("attn_q_clip.weight")).unwrap();
                b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![h * d])?
            },
            rel_clip: {
                let wt = wm.get(&nm("attn_rel_clip.weight")).unwrap();
                b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![h * nr])?
            },
            sink_proj: q(&nm("attn_sink_proj.weight"), h, e)?,
            k_conv: {
                b.from_cpu_f32(
                    &crate::weights_map::dequant_f32(wm.get(&nm("attn_k_conv.weight")).unwrap()),
                    vec![hkv * d, kc],
                )?
            },
            v_conv: {
                b.from_cpu_f32(
                    &crate::weights_map::dequant_f32(wm.get(&nm("attn_v_conv.weight")).unwrap()),
                    vec![hkv * d, kc],
                )?
            },
            k_conv_proj: if swa {
                None
            } else {
                Some(q(&nm("attn_k_conv_proj.weight"), kc * hkv, e)?)
            },
            v_conv_proj: if swa {
                None
            } else {
                Some(q(&nm("attn_v_conv_proj.weight"), kc * hkv, e)?)
            },
            attn_post_conv: {
                b.from_cpu_f32(
                    &crate::weights_map::dequant_f32(wm.get(&nm("attn_post_conv.weight")).unwrap()),
                    vec![e, kc],
                )?
            },
            ffn_post_conv: {
                b.from_cpu_f32(
                    &crate::weights_map::dequant_f32(wm.get(&nm("ffn_post_conv.weight")).unwrap()),
                    vec![e, kc],
                )?
            },
            attn_norm: if swa {
                Some(f32t(&nm("attn_norm.weight"), e, 1)?)
            } else {
                None
            },
            q_inp_norm: if swa {
                None
            } else {
                Some(f32t(&nm("attn_q_inp_norm.weight"), e, 1)?)
            },
            k_inp_norm: if swa {
                None
            } else {
                Some(f32t(&nm("attn_k_inp_norm.weight"), e, 1)?)
            },
            v_inp_norm: if swa {
                None
            } else {
                Some(f32t(&nm("attn_v_inp_norm.weight"), e, 1)?)
            },
            attn_res_query: if i > 0 {
                let wt = wm.get(&nm("attn_res_query.weight")).unwrap();
                let nq = (wt.numel() as usize) / e;
                // f32: от него зависит роутинг глубины (точность весов)
                Some(b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![nq, e])?)
            } else {
                None
            },
            ffn_res_query: {
                let wt = wm.get(&nm("ffn_res_query.weight")).unwrap();
                let nq = (wt.numel() as usize) / e;
                b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![nq, e])?
            },
            ffn_norm: f32t(&nm("ffn_norm.weight"), e, 1)?,
            gate_inp,
            exp_probs_bias: {
                let wt = wm.get(&nm("exp_probs_b.bias")).ok_or_else(|| {
                    BackendError::Shape(format!("missing {}", nm("exp_probs_b.bias")))
                })?;
                Some(b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![s_exp])?)
            },
            gate_up_exps: gu,
            down_exps: dn,
            gu_fmt,
            gu_row_bytes: gu_rb,
            dn_fmt,
            dn_row_bytes: dn_rb,
        });
    }
    let rank = cfg.gate_rank as usize;
    let mut loops = Vec::with_capacity(cfg.loop_len() as usize);
    if cfg.loop_count > 1 {
        for i in cfg.loop_start..cfg.loop_end {
            let nm = |t: &str| format!("blk.{i}.{t}");
            let mut down = Vec::with_capacity(4);
            let mut gain = Vec::with_capacity(4);
            let mut forget = Vec::with_capacity(4);
            for tag in ["q", "k", "v", "ffn"] {
                down.push(f32t(
                    &nm(&format!("loop_{tag}_ctrl_down.weight")),
                    rank,
                    2 * e,
                )?);
                gain.push(f32t(&nm(&format!("loop_{tag}_ctrl_gain.weight")), e, rank)?);
                forget.push(f32t(
                    &nm(&format!("loop_{tag}_ctrl_forget.weight")),
                    e,
                    rank,
                )?);
            }
            let arr = |v: Vec<Tensor>, what: &str| -> Result<[Tensor; 4], BackendError> {
                v.try_into().map_err(|_| {
                    BackendError::Shape(format!("{what}: ожидалось 4 тензора контроллера"))
                })
            };
            loops.push(DeviceLoop {
                msg_query: f32t(&nm("loop_msg_query.weight"), 4, e)?,
                ctrl_down: arr(down, "loop ctrl_down")?,
                ctrl_gain: arr(gain, "loop ctrl_gain")?,
                ctrl_forget: arr(forget, "loop ctrl_forget")?,
            });
        }
    }
    let vocab = cfg.vocab_size as usize;
    Ok(DeviceWeights {
        embed: q("token_embd.weight", vocab, e)?,
        embed_norm: f32t("token_embd_norm.weight", e, 1)?,
        // lm_head — полный (padded) словарь; логиты обрезаются в forward
        out: q("output.weight", vocab, e)?,
        out_norm: f32t("output_norm.weight", e, 1)?,
        out_res_query: {
            let wt = wm.get("output_res_query.weight").unwrap();
            let nq = (wt.numel() as usize) / e;
            b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![nq, e])?
        },
        layers,
        loops,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::Backend;
    use crate::cpu::CpuBackend;
    use crate::gguf;
    use crate::plugins::inkling::golden as g;
    use crate::plugins::inkling::load as l;
    use crate::weights_map::WeightsMap;

    /// Тот же бисект, но на OpenCL: печатает Δ входа каждого посещения против
    /// host-оракула и останавливается на первом расхождении — так видно, какое
    /// ИМЕННО ядро врёт на реальных данных фикстуры.
    #[cfg(feature = "opencl")]
    #[test]
    fn zz_opencl_visit_bisect() {
        let (cfg, w) = fixture();
        let b = match crate::opencl::backend::OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let e = cfg.embedding_length as usize;
        let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
        let g = &gp[0];
        let t = g.prompt.len();
        let host = crate::plugins::inkling::model::InklingModel::new(cfg.clone(), w.clone())
            .clone_for_passes(1);
        let mut hst = host.new_state();
        let hout = host.forward_chunk(&mut hst, &g.prompt).unwrap();
        let dw = upload_from_host(&b, &cfg, &w).unwrap();
        let mut model = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
        model.set_passes(1);
        let mut st = DeviceState::new(&b, &cfg, model.n_visits() as usize, t + 4).unwrap();
        let emb = b.zeros(vec![t, e]).unwrap();
        b.embedding(&g.prompt, &model.w.embed, &emb).unwrap();
        let mut cur = b.zeros(vec![t, e]).unwrap();
        b.rmsnorm(&emb, &model.w.embed_norm, &cur, cfg.rms_eps)
            .unwrap();
        let (start_l, end_l) = (cfg.loop_start as usize, cfg.loop_end as usize);
        // Параллельно — тот же device-путь на CPU (он воспроизводит golden):
        // расхождение OCL↔CPU локализует ИМЕННО ядро, без вопросов к оракулу.
        let cb = CpuBackend;
        let cdw = upload_from_host(&cb, &cfg, &w).unwrap();
        let mut cmodel = InklingDevice::new(&cb, cfg.clone(), cdw).unwrap();
        cmodel.set_passes(1);
        let mut cst = DeviceState::new(&cb, &cfg, cmodel.n_visits() as usize, t + 4).unwrap();
        let cemb = cb.zeros(vec![t, e]).unwrap();
        cb.embedding(&g.prompt, &cmodel.w.embed, &cemb).unwrap();
        let mut ccur = cb.zeros(vec![t, e]).unwrap();
        cb.rmsnorm(&cemb, &cmodel.w.embed_norm, &ccur, cfg.rms_eps)
            .unwrap();
        let order: Vec<usize> = (0..start_l)
            .chain(start_l..end_l)
            .chain(end_l..cfg.block_count as usize)
            .collect();
        for (v_i, il) in order.into_iter().enumerate() {
            let xv = b.to_cpu_f32(&cur).unwrap();
            let got = &xv[(t - 1) * e..t * e];
            let want = &hout.last_layer_inputs[v_i];
            let d = got
                .iter()
                .zip(want)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            let cv = cb.to_cpu_f32(&ccur).unwrap();
            let dc = cv
                .iter()
                .zip(&xv)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            eprintln!("visit {il} (idx {v_i}): Δin = {d:.3e}  OCL↔CPU = {dc:.3e}");
            if d > 1e-2 {
                panic!("первое расхождение на посещении {il}: Δ={d:.3e} (OCL↔CPU {dc:.3e})");
            }
            cur = model.visit(&mut st, il, il, 0, &cur, t, 0, None).unwrap();
            ccur = cmodel
                .visit(&mut cst, il, il, 0, &ccur, t, 0, None)
                .unwrap();
        }
    }

    fn fixture() -> (InklingConfig, crate::plugins::inkling::load::InklingWeights) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("mini-inkling.gguf");
        let f = std::fs::File::open(&path).unwrap();
        let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let file = gguf::parse(&buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let map = WeightsMap::from_gguf(&file).unwrap();
        let w = l::load_f32(&map, &cfg).unwrap();
        (cfg, w)
    }

    #[test]
    fn zz_cfg_probe() {
        let (cfg, _w) = fixture();
        eprintln!(
            "block_count={} loop={}..{}x{}",
            cfg.block_count, cfg.loop_start, cfg.loop_end, cfg.loop_count
        );
        eprintln!("head_count={:?}", cfg.head_count);
        eprintln!("head_count_kv={:?}", cfg.head_count_kv);
        eprintln!("expert_ff={:?}", cfg.expert_ff);
        eprintln!(
            "res_block={} swa={:?}",
            cfg.attn_res_block_size,
            (0..cfg.block_count)
                .map(|i| cfg.is_swa(i))
                .collect::<Vec<_>>()
        );
    }

    /// Диагностика: device и host идут по одному промпту; сверяем ВХОДЫ
    /// посещений (последний токен) — первое расхождение локализует слой.
    #[test]
    fn zz_device_visit_bisect() {
        let (cfg, w) = fixture();
        let b = CpuBackend;
        let e = cfg.embedding_length as usize;
        let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
        let g = &gp[0];
        let t = g.prompt.len();
        // host-эталон: входы посещений из ChunkOut
        let host = crate::plugins::inkling::model::InklingModel::new(cfg.clone(), w.clone())
            .clone_for_passes(1);
        let mut hst = host.new_state();
        let hout = host.forward_chunk(&mut hst, &g.prompt).unwrap();
        // device: те же токены
        let dw = upload_from_host(&b, &cfg, &w).unwrap();
        let mut model = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
        model.set_passes(1);
        let cap = t + 4;
        let mut st = DeviceState::new(&b, &cfg, model.n_visits() as usize, cap).unwrap();
        let emb = b.zeros(vec![t, e]).unwrap();
        b.embedding(&g.prompt, &model.w.embed, &emb).unwrap();
        let mut cur = b.zeros(vec![t, e]).unwrap();
        b.rmsnorm(&emb, &model.w.embed_norm, &cur, cfg.rms_eps)
            .unwrap();
        let start_l = cfg.loop_start as usize;
        let end_l = cfg.loop_end as usize;
        let mut v_i = 0usize;
        let report = |x: &crate::Tensor, v: usize, v_i: &mut usize| {
            let xv = b.to_cpu_f32(x).unwrap();
            let got = &xv[(t - 1) * e..t * e];
            let want = &hout.last_layer_inputs[*v_i];
            let d = got
                .iter()
                .zip(want)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            eprintln!(
                "visit {v} (idx {v_i}): Δin = {d:.3e}  got0={:.6} want0={:.6}",
                got[0], want[0]
            );
            *v_i += 1;
        };
        for il in 0..start_l {
            report(&cur, il, &mut v_i);
            cur = model.visit(&mut st, il, il, 0, &cur, t, 0, None).unwrap();
        }
        for ip in start_l..end_l {
            report(&cur, ip, &mut v_i);
            cur = model.visit(&mut st, ip, ip, 0, &cur, t, 0, None).unwrap();
        }
        for il in end_l..cfg.block_count as usize {
            report(&cur, il, &mut v_i);
            cur = model.visit(&mut st, il, il, 0, &cur, t, 0, None).unwrap();
        }
    }

    /// Device-композиция на CPU-бэкенде воспроизводит golden приёмки 1.2:
    /// логиты префилла и двух декодов на проходах 1/2/3. Это доказывает,
    /// что device-путь (опы + раскладки) == host-оракул.
    #[test]
    fn device_matches_golden() {
        let (cfg, w) = fixture();
        let b = CpuBackend;
        let e = cfg.embedding_length as usize;
        let vocab = cfg.vocab_size_unpadded as usize;
        let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
        for (p, g) in gp.iter().enumerate() {
            let dw = upload_from_host(&b, &cfg, &w).unwrap();
            let mut model = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
            model.set_passes(p as u32 + 1);
            let cap = g.prompt.len() + g.decode_tokens.len() + 1;
            let mut st = DeviceState::new(&b, &cfg, model.n_visits() as usize, cap).unwrap();
            let logits = model.forward_chunk(&mut st, &g.prompt).unwrap();
            let lv = b.to_cpu_f32(&logits).unwrap();
            let mut worst = 0.0f32;
            for j in 0..g.prompt.len() {
                for i in 0..vocab {
                    let d = (lv[j * vocab + i] - g.logits_prefill[j * vocab + i]).abs();
                    worst = worst.max(d);
                }
            }
            assert!(worst < 1e-3, "pass {} prefill: Δlogits = {worst}", p + 1);
            for (step, &tok) in g.decode_tokens.iter().enumerate() {
                let logits = model.forward_chunk(&mut st, &[tok]).unwrap();
                let lv = b.to_cpu_f32(&logits).unwrap();
                let mut worst = 0.0f32;
                for i in 0..vocab {
                    let d = (lv[i] - g.logits_decode[step * vocab + i]).abs();
                    worst = worst.max(d);
                }
                assert!(
                    worst < 1e-3,
                    "pass {} decode {step}: Δlogits = {worst}",
                    p + 1
                );
            }
            let _ = e;
        }
    }

    /// Полный forward мини-модели на OpenCL-бэкенде против того же golden, что
    /// и CPU-тест: проверяет связку ядер (norm/attn/conv/control/mix/route/MoE).
    /// Все операции идут на устройстве; нереализованная даёт громкий
    /// `UnsupportedFormat` — CPU-фолбэков у бэкенда нет по решению проекта.
    #[cfg(feature = "opencl")]
    #[test]
    fn opencl_device_matches_golden() {
        let (cfg, w) = fixture();
        let b = match crate::opencl::backend::OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        eprintln!("OpenCL GPU: {}", b.device_name());
        let vocab = cfg.vocab_size_unpadded as usize;
        let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
        for (p, g) in gp.iter().enumerate() {
            let dw = upload_from_host(&b, &cfg, &w).unwrap();
            let mut model = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
            model.set_passes(p as u32 + 1);
            let cap = g.prompt.len() + g.decode_tokens.len() + 1;
            let mut st = DeviceState::new(&b, &cfg, model.n_visits() as usize, cap).unwrap();
            let logits = model.forward_chunk(&mut st, &g.prompt).unwrap();
            let lv = b.to_cpu_f32(&logits).unwrap();
            let mut worst = 0.0f32;
            for j in 0..g.prompt.len() {
                for i in 0..vocab {
                    worst = worst.max((lv[j * vocab + i] - g.logits_prefill[j * vocab + i]).abs());
                }
            }
            let am = |v: &[f32]| -> usize {
                v.iter()
                    .enumerate()
                    .max_by(|a, c| a.1.total_cmp(c.1))
                    .unwrap()
                    .0
            };
            let n = g.prompt.len();
            eprintln!(
                "pass {}: промпт {:?}, argmax последней позиции {}",
                p + 1,
                g.prompt,
                am(&lv[(n - 1) * vocab..n * vocab])
            );
            eprintln!("pass {}: префилл Δlogits = {worst:.3e}", p + 1);
            assert!(worst < 1e-3, "pass {} opencl prefill: Δ = {worst}", p + 1);
            for (step, &tok) in g.decode_tokens.iter().enumerate() {
                let logits = model.forward_chunk(&mut st, &[tok]).unwrap();
                let lv = b.to_cpu_f32(&logits).unwrap();
                let mut worst = 0.0f32;
                for i in 0..vocab {
                    worst = worst.max((lv[i] - g.logits_decode[step * vocab + i]).abs());
                }
                assert!(
                    worst < 1e-3,
                    "pass {} opencl decode {step}: Δ = {worst}",
                    p + 1
                );
            }
        }
    }
}
