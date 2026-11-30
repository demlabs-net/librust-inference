//! Forward Inkling-2 (ADR-ИНК-1 §3–4) — host-f32 оракул-путь этапа 1.2.
//!
//! Матрицы row-major, длина строки = ne0 (= in у матмулов). Состояние
//! последовательности: KV (post-conv/клип/норм) и conv-состояние (pre-conv
//! входы) на каждый слот посещения; банк сообщений цикла. Блок-стек `mix` —
//! пер-чанковый, записи заменяются при повторном посещении block-start'а и
//! двигаются в конец (mix читает стек в обратном порядке: newest → in0 → cur).
//!
//! Приёмка 1.2: логиты/hidden/layer_inputs против `mini-inkling.golden.bin`
//! на проходах 1/2/3.

use crate::error::BackendError;

use super::config::InklingConfig;
use super::load::InklingWeights;

/// EPS нормировок `mix`/`control` (без веса) — отличается от eps_rms.
const EPS_NW: f32 = 1e-6;

type Mat = Vec<Vec<f32>>;

/// Выход чанка forward.
pub struct ChunkOut {
    /// `[T][vocab_unpadded]`.
    pub logits: Vec<Vec<f32>>,
    /// Входы всех визитов на ПОСЛЕДНЕЙ позиции чанка `[n_visits][E]`
    /// (сырой residual на входе слоя).
    pub last_layer_inputs: Vec<Vec<f32>>,
    /// Нормированный финальный hidden на последней позиции `[E]`.
    pub final_hidden: Vec<f32>,
}

/// Состояние последовательности.
pub struct InklingState {
    pub pos: usize,
    /// Номер текущего прохода цикла внутри чанка.
    pass: usize,
    /// На слот: (K, V), каждое `[pos × G]` (строка — позиция).
    kv: Vec<(Vec<f32>, Vec<f32>)>,
    /// На слот: плоское `[n_sconv_channels × (K−1)]`.
    conv: Vec<Vec<f32>>,
    /// Стек block-start'ов текущего чанка: (слой, [E][T]) в порядке вставки;
    /// повторное посещение заменяет значение и двигает в конец.
    blocks: Vec<(usize, Mat)>,
    /// Банк предыдущего прохода: (состояния, финальный выход).
    bank_prev: Option<(Vec<Mat>, Mat)>,
    /// Банк собираемого прохода (core block-start'ы после первого).
    bank_cur: Vec<Mat>,
}

pub struct InklingModel {
    cfg: InklingConfig,
    w: InklingWeights,
    /// Активное число проходов цикла (флаг режимов 1/2/3; по умолчанию —
    /// `loop.count` из файла).
    passes: u32,
}

impl InklingModel {
    pub fn new(cfg: InklingConfig, w: InklingWeights) -> Self {
        let passes = cfg.loop_count;
        Self { cfg, w, passes }
    }

    /// Переопределить число проходов цикла (режимы 1/2/3 по флагу API).
    pub fn set_passes(&mut self, passes: u32) {
        assert!(passes >= 1 && passes <= self.cfg.loop_count.max(1));
        self.passes = passes;
    }

    pub fn passes(&self) -> u32 {
        self.passes
    }

    /// Клон с другим числом проходов (режимы 1/2/3 — этап 1.9; тесты golden p1/p2/p3).
    pub fn clone_for_passes(&self, passes: u32) -> Self {
        let mut m = Self {
            cfg: self.cfg.clone(),
            w: self.w.clone(),
            passes: self.passes,
        };
        m.set_passes(passes);
        m
    }

    /// Число посещений слоёв при текущем `passes`.
    pub fn n_visits(&self) -> u32 {
        self.cfg.block_count + (self.passes.saturating_sub(1)) * self.cfg.loop_len()
    }

    pub fn cfg(&self) -> &InklingConfig {
        &self.cfg
    }

    pub fn new_state(&self) -> InklingState {
        let n = self.n_visits() as usize;
        let k1 = (self.cfg.shortconv_l_cache - 1) as usize;
        let chans = self.cfg.n_sconv_channels() as usize;
        InklingState {
            pos: 0,
            pass: 0,
            kv: vec![(Vec::new(), Vec::new()); n],
            conv: vec![vec![0.0; chans * k1]; n],
            blocks: Vec::new(),
            bank_prev: None,
            bank_cur: Vec::new(),
        }
    }

    pub fn reset_state(&self, st: &mut InklingState) {
        *st = self.new_state();
    }

    /// Forward чанка из `tokens` на позициях `[st.pos, st.pos + T)`.
    pub fn forward_chunk(
        &self,
        st: &mut InklingState,
        tokens: &[u32],
    ) -> Result<ChunkOut, BackendError> {
        let cfg = &self.cfg;
        let t = tokens.len();
        if t == 0 {
            return Err(BackendError::UnsupportedFormat(
                "Inkling: пустой чанк forward".into(),
            ));
        }
        let e = cfg.embedding_length as usize;
        let pos0 = st.pos;

        // Проходное состояние — пер-чанковое.
        st.pass = 0;
        st.blocks.clear();
        st.bank_cur.clear();
        st.bank_prev = None;

        let mut y: Mat = vec![vec![0.0; t]; e];
        for (j, &tok) in tokens.iter().enumerate() {
            if tok as usize >= cfg.vocab_size as usize {
                return Err(BackendError::UnsupportedFormat(format!(
                    "Inkling: токен {tok} вне словаря {}",
                    cfg.vocab_size
                )));
            }
            // Входы-эмбеддинги: lookup + RMSNorm с token_embd_norm
            // (inkling2.cpp:279-284; ADR §9.11 — про image-входы).
            let row = tok as usize * e;
            for i in 0..e {
                y[i][j] = self.w.embed[row + i];
            }
        }
        rms_w_cols(&mut y, &self.w.embed_norm, cfg.rms_eps, e, t);

        // Три цикла inkling2-loop.cpp:87-120: прелюдия → `passes` × ядро → кода.
        // (inkling_ref.py forward: каждый проход ядра стартует заново от выхода
        // прелюдии; стек блоков копируется из прелюдии и копится append'ом.)
        let start = cfg.loop_start as usize;
        let end = cfg.loop_end as usize;
        let core = end - start;
        let n_layer = cfg.block_count as usize;
        let n_visits = self.n_visits() as usize;
        let mut layer_inputs = vec![vec![0.0f32; e]; n_visits];
        let mut visit_i = 0usize;

        let mut bank_states: Vec<Mat> = Vec::new();
        let mut bank_out: Option<Mat> = None;

        let visit = |phys: usize,
                     slot: usize,
                     pas: usize,
                     y: &mut Mat,
                     st: &mut InklingState,
                     layer_inputs: &mut Vec<Vec<f32>>,
                     visit_i: &mut usize|
         -> Result<(), BackendError> {
            let msg = if pas > 0 {
                let (states, out) = st.bank_prev.as_ref().ok_or_else(|| {
                    BackendError::UnsupportedFormat("Inkling: банк прохода пуст".into())
                })?;
                let m = self.messages_for(phys, states, out, t);
                Some(m)
            } else {
                None
            };
            layer_inputs[*visit_i].copy_from_slice(&col(y, t - 1, e));
            let lw = &self.w.layers[phys];
            let swa = cfg.is_swa(phys as u32);
            let new_y = self.visit(
                lw,
                swa,
                phys,
                slot,
                std::mem::take(y),
                msg.as_ref(),
                st,
                pos0,
                t,
            )?;
            *y = new_y;
            *visit_i += 1;
            Ok(())
        };

        // Прелюдия.
        for il in 0..start {
            visit(il, il, 0, &mut y, st, &mut layer_inputs, &mut visit_i)?;
        }
        let prelude_y = y.clone();
        let prelude_blocks = st.blocks.clone();

        // Ядро × passes.
        for pas in 0..self.passes as usize {
            if pas > 0 {
                bank_states = st.blocks[prelude_blocks.len() + 1..]
                    .iter()
                    .map(|(_, m)| m.clone())
                    .collect();
                bank_out = Some(y.clone());
                y = prelude_y.clone();
                st.blocks = prelude_blocks.clone();
            }
            st.bank_prev = Some((
                std::mem::take(&mut bank_states),
                bank_out.clone().unwrap_or_default(),
            ));
            for ip in start..end {
                let slot = if pas == 0 {
                    ip
                } else {
                    n_layer + (pas - 1) * core + (ip - start)
                };
                visit(ip, slot, pas, &mut y, st, &mut layer_inputs, &mut visit_i)?;
            }
        }

        // Кода.
        for il in end..n_layer {
            visit(il, il, 0, &mut y, st, &mut layer_inputs, &mut visit_i)?;
        }

        // Финал: mix стека + out_res_query, out_norm, lm_head на каждую позицию.
        let refs: Vec<&Mat> = st.blocks.iter().map(|(_, m)| m).collect();
        let mut hidden = self
            .mix_states(&refs, &y, &self.w.out_res_query, t)
            .pop()
            .unwrap();
        rms_w_cols(&mut hidden, &self.w.out_norm, cfg.rms_eps, e, t);
        let mut logits = Vec::with_capacity(t);
        for j in 0..t {
            let mut l = matvec(&self.w.out, &col(&hidden, j, e), cfg.vocab_size as usize, e);
            if cfg.final_logit_softcapping > 0.0 {
                let s = cfg.final_logit_softcapping;
                for v in l.iter_mut() {
                    *v = s * (*v / s).tanh();
                }
            }
            l.truncate(cfg.vocab_size_unpadded as usize);
            logits.push(l);
        }

        st.pos += t;
        Ok(ChunkOut {
            logits,
            last_layer_inputs: layer_inputs,
            final_hidden: col(&hidden, t - 1, e),
        })
    }

    // ---------- внутренности ----------

    /// Тестовая обвязка: подставить стек block-start'ов ДО посещения
    /// (сверка отдельного слоя с дампом llama.cpp, `parity_llama_layer`).
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn seed_blocks(&self, st: &mut InklingState, blocks: Vec<(usize, Mat)>) {
        st.blocks = blocks;
    }

    fn in_core(&self, layer: usize) -> bool {
        self.cfg.loop_count > 1
            && layer >= self.cfg.loop_start as usize
            && layer < self.cfg.loop_end as usize
    }

    /// Сообщения кросс-прохода одного слоя: mix(банк, финальный выход банка,
    /// loop_msg_query слоя) → 4 сообщения [q, k, v, ffn].
    fn messages_for(&self, layer: usize, states: &[Mat], out: &Mat, t: usize) -> [Mat; 4] {
        let lw = &self.w.loops[layer - self.cfg.loop_start as usize];
        let refs: Vec<&Mat> = states.iter().collect();
        let m = self.mix_states(&refs, out, &lw.msg_query, t);
        [m[0].clone(), m[1].clone(), m[2].clone(), m[3].clone()]
    }

    #[allow(clippy::too_many_arguments)]
    /// Тестовая обёртка одного посещения (сверка device ↔ host на
    /// реальных тензорах: `parity::parity_visit_real`).
    #[cfg(all(test, feature = "cuda"))]
    pub(crate) fn visit_pub(
        &self,
        st: &mut InklingState,
        phys: usize,
        slot: usize,
        pas: usize,
        x: &Mat,
        pos0: usize,
        msg: Option<(Vec<Mat>, Mat)>,
    ) -> Result<Mat, BackendError> {
        let _ = pas;
        let lw = &self.w.layers[phys];
        let swa = self.cfg.is_swa(phys as u32);
        let m = msg.map(|(s, o)| self.messages_for(phys, &s, &o, x[0].len()));
        self.visit(
            lw,
            swa,
            phys,
            slot,
            x.clone(),
            m.as_ref(),
            st,
            pos0,
            x[0].len(),
        )
    }

    fn visit(
        &self,
        lw: &super::load::LayerWeights,
        swa: bool,
        layer: usize,
        slot: usize,
        x: Mat,
        msg: Option<&[Mat; 4]>,
        st: &mut InklingState,
        pos0: usize,
        t: usize,
    ) -> Result<Mat, BackendError> {
        let cfg = &self.cfg;
        let e = cfg.embedding_length as usize;
        let h = cfg.head_count[layer] as usize;
        let hkv = cfg.head_count_kv[layer] as usize;
        let d = cfg.key_len_for(layer as u32) as usize;
        let dv = cfg.value_len_for(layer as u32) as usize;
        let g = hkv * dv;
        let nr = cfg.relative_length as usize;
        let k_conv = cfg.shortconv_l_cache as usize;
        let f = cfg.expert_ff[layer] as usize;
        let s_exp = cfg.expert_count as usize;
        let k_used = cfg.expert_used_count as usize;

        // --- вход: глубинный микс + контроллеры кросс-прохода ---
        let (mut iq, mut ik, mut iv);
        if layer > 0 {
            let q = lw
                .attn_res_query
                .as_ref()
                .ok_or_else(|| BackendError::UnsupportedFormat("нет attn_res_query".into()))?;
            let refs: Vec<&Mat> = st.blocks.iter().map(|(_, m)| m).collect();
            let m = self.mix_states(&refs, &x, q, t);
            iq = m[0].clone();
            ik = if m.len() >= 2 {
                m[1].clone()
            } else {
                m[0].clone()
            };
            iv = if m.len() >= 3 {
                m[2].clone()
            } else {
                m[0].clone()
            };
        } else {
            iq = x.clone();
            ik = x.clone();
            iv = x.clone();
        }
        if let Some(msg) = msg {
            let lw_loop = &self.w.loops[layer - self.cfg.loop_start as usize];
            iq = control(
                &iq,
                &msg[0],
                &lw_loop.ctrl_down[0],
                &lw_loop.ctrl_gain[0],
                &lw_loop.ctrl_forget[0],
                e,
                cfg.gate_rank as usize,
                t,
            );
            ik = control(
                &ik,
                &msg[1],
                &lw_loop.ctrl_down[1],
                &lw_loop.ctrl_gain[1],
                &lw_loop.ctrl_forget[1],
                e,
                cfg.gate_rank as usize,
                t,
            );
            iv = control(
                &iv,
                &msg[2],
                &lw_loop.ctrl_down[2],
                &lw_loop.ctrl_gain[2],
                &lw_loop.ctrl_forget[2],
                e,
                cfg.gate_rank as usize,
                t,
            );
        }
        if swa {
            let norm = lw.attn_norm.as_ref().unwrap();
            rms_w_cols(&mut iq, norm, cfg.rms_eps, e, t);
            if msg.is_some() {
                rms_w_cols(&mut ik, norm, cfg.rms_eps, e, t);
                rms_w_cols(&mut iv, norm, cfg.rms_eps, e, t);
            } else {
                ik = iq.clone();
                iv = iq.clone();
            }
        } else {
            rms_w_cols(&mut iq, lw.q_inp_norm.as_ref().unwrap(), cfg.rms_eps, e, t);
            rms_w_cols(&mut ik, lw.k_inp_norm.as_ref().unwrap(), cfg.rms_eps, e, t);
            rms_w_cols(&mut iv, lw.v_inp_norm.as_ref().unwrap(), cfg.rms_eps, e, t);
        }

        #[cfg(test)]
        {
            dbg_put(&format!("norm-{layer}"), &iq, e, t);
        }
        // --- проекции и внимание ---
        let mut q = mat(&lw.attn_q, h * d, e, &iq, t);
        let k_proj = mat(&lw.attn_k, g, e, &ik, t);
        let v_proj = mat(&lw.attn_v, g, e, &iv, t);
        let mut r = mat(&lw.attn_rel, nr * h, e, &iq, t);

        clip_heads(&mut q, &lw.q_clip, h, d, t, cfg.qk_clip);
        let k_dyn = if swa {
            None
        } else {
            Some(mat(
                lw.k_conv_proj.as_ref().unwrap(),
                k_conv * hkv,
                e,
                &ik,
                t,
            ))
        };
        let mut k = self.conv_depthwise(
            st,
            &k_proj,
            &lw.k_conv,
            k_dyn.as_ref(),
            g,
            k_conv,
            slot,
            0,
            t,
            hkv,
        )?;
        // K клипится без per-channel scale (inkling_ref l2_clip(k, None, qk_clip)).
        clip_none(&mut k, hkv, d, t, cfg.qk_clip);
        let v_dyn = if swa {
            None
        } else {
            Some(mat(
                lw.v_conv_proj.as_ref().unwrap(),
                k_conv * hkv,
                e,
                &iv,
                t,
            ))
        };
        let mut v = self.conv_depthwise(
            st,
            &v_proj,
            &lw.v_conv,
            v_dyn.as_ref(),
            g,
            k_conv,
            slot,
            g,
            t,
            hkv,
        )?;
        // V: per-head RMS-норма без веса — по D внутри каждой KV-головы.
        rms_nw_heads(&mut v, cfg.rms_eps, hkv, dv, t);
        clip_heads(&mut r, &lw.rel_clip, h, nr, t, cfg.relative_clip);

        if !swa {
            for j in 0..t {
                let tau = 1.0
                    + cfg.log_scale_alpha
                        * (((pos0 + j + 1) as f32 / cfg.log_scale_floor as f32).max(1.0)).ln();
                for i2 in 0..h * d {
                    q[i2][j] *= tau;
                }
                for i2 in 0..h * nr {
                    r[i2][j] *= tau;
                }
            }
        }

        #[cfg(test)]
        {
            dbg_put(&format!("Qcur-{layer}"), &q, h * d, t);
            dbg_put(&format!("Kcur-{layer}"), &k, g, t);
            dbg_put(&format!("Vcur-{layer}"), &v, g, t);
            dbg_put(&format!("Rcur-{layer}"), &r, h * nr, t);
        }

        // --- KV: post-conv/клип/норм ---
        let (kv_k, kv_v) = &mut st.kv[slot];
        for j in 0..t {
            for i2 in 0..g {
                kv_k.push(k[i2][j]);
                kv_v.push(v[i2][j]);
            }
        }

        // --- rel-bias таблица [X+1][h][t] = pad(bias)ᵀ·R − sink ---
        let x_ext = if swa {
            cfg.sliding_window as usize
        } else {
            cfg.relative_extent as usize
        };
        let sink = mat(&lw.sink_proj, h, e, &iq, t);
        let table = rel_table_ref(&r, &lw.attn_rel_bias, &sink, x_ext, h, nr, t);

        // --- attention: softmax по ключам + sink-логит 0 ---
        let window = if swa {
            Some(cfg.sliding_window as usize)
        } else {
            None
        };
        let mut o = attn_ref(&q, kv_k, kv_v, &table, h, hkv, d, x_ext, pos0, t, window);

        // выходной гейт + post-conv
        let gate = mat(&lw.attn_gate, h * d, e, &iq, t);
        for i2 in 0..h * d {
            for j in 0..t {
                o[i2][j] *= sigmoid(gate[i2][j]);
            }
        }
        let wo = mat(&lw.attn_output, e, h * d, &o, t);
        let a = self.conv_depthwise(
            st,
            &wo,
            &lw.attn_post_conv,
            None,
            e,
            k_conv,
            slot,
            2 * g,
            t,
            hkv,
        )?;

        #[cfg(test)]
        let tr = std::env::var("INKLING_TRACE2").is_ok();
        #[cfg(test)]
        if tr {
            let n = |m: &Mat| -> f32 {
                m.iter()
                    .map(|r| r.iter().map(|v| v * v).sum::<f32>())
                    .sum::<f32>()
                    .sqrt()
            };
            eprintln!(
                "H{layer}: |iq|={:.4} |q|={:.4} |r|={:.4} |k|={:.4} |v|={:.4} |o|={:.4} |sink|={:.4} |tab|={:.4}",
                n(&iq),
                n(&q),
                n(&r),
                n(&k),
                n(&v),
                n(&o),
                n(&sink),
                table.iter().map(|v| v * v).sum::<f32>().sqrt()
            );
        }
        // блок: первый слой блока не прибавляет остаток и пушит вход в стек
        let block_start = layer.is_multiple_of(cfg.attn_res_block_size as usize);
        #[cfg(test)]
        if std::env::var("INKLING_TRACE2").is_ok() {
            let n = |m: &Mat| -> f32 {
                m.iter()
                    .map(|r| r.iter().map(|v| v * v).sum::<f32>())
                    .sum::<f32>()
                    .sqrt()
            };
            eprintln!("H{layer}: |a|={:.4}", n(&a));
        }
        let h_mid = if block_start {
            stack_push(&mut st.blocks, layer, x.clone());
            a
        } else {
            add(&x, &a)
        };

        // --- FFN ---
        let refs: Vec<&Mat> = st.blocks.iter().map(|(_, m)| m).collect();
        let m = self.mix_states(&refs, &h_mid, &lw.ffn_res_query, t);
        let mut m_in = m[0].clone();
        if let Some(msg) = msg {
            let lw_loop = &self.w.loops[layer - self.cfg.loop_start as usize];
            m_in = control(
                &m_in,
                &msg[3],
                &lw_loop.ctrl_down[3],
                &lw_loop.ctrl_gain[3],
                &lw_loop.ctrl_forget[3],
                e,
                cfg.gate_rank as usize,
                t,
            );
        }
        rms_w_cols(&mut m_in, &lw.ffn_norm, cfg.rms_eps, e, t);

        #[cfg(test)]
        {
            dbg_put(&format!("ffn_inp-{layer}"), &h_mid, e, t);
            dbg_put(&format!("ffn_norm-{layer}"), &m_in, e, t);
        }
        let f_moe = self.moe(lw, &m_in, s_exp, k_used, f, e, t, layer)?;
        #[cfg(test)]
        if std::env::var("INKLING_TRACE2").is_ok() {
            let n = |m: &Mat| -> f32 {
                m.iter()
                    .map(|r| r.iter().map(|v| v * v).sum::<f32>())
                    .sum::<f32>()
                    .sqrt()
            };
            eprintln!(
                "H{layer}: |h_mid|={:.4} |m_in|={:.4} |f|={:.4}",
                n(&h_mid),
                n(&m_in),
                n(&f_moe)
            );
        }
        let f_post = self.conv_depthwise(
            st,
            &f_moe,
            &lw.ffn_post_conv,
            None,
            e,
            k_conv,
            slot,
            2 * g + e,
            t,
            hkv,
        )?;
        let y_out = add(&h_mid, &f_post);
        #[cfg(test)]
        {
            dbg_put(&format!("ffn_out-{layer}"), &f_post, e, t);
            dbg_put(&format!("l_out-{layer}"), &y_out, e, t);
        }

        // банк: core block-start'ы после первого
        if self.in_core(layer) && block_start && layer != cfg.loop_start as usize {
            st.bank_cur.push(x.clone());
        }
        Ok(y_out)
    }

    /// Depthwise causal conv с состоянием: xp = [hist K−1 | x]; y[t,c] =
    /// Σ_k W[c,k]·xp[c,t+k] (+ динамические краны на full-слоях);
    /// результат (x + y)/sqrt(K + K_dyn + 1); состояние ← последние K−1 столбцов xp.
    #[allow(clippy::too_many_arguments)]
    fn conv_depthwise(
        &self,
        st: &mut InklingState,
        x: &Mat,
        w: &[f32],
        dyn_w: Option<&Mat>,
        c: usize,
        k: usize,
        slot: usize,
        ch_off: usize,
        t: usize,
        hkv: usize,
    ) -> Result<Mat, BackendError> {
        // Состояние слота — один плоский буфер каналов [ch_off .. ch_off+c):
        // срез k−1 истории на канал; математика — в conv_ref (паритет с
        // бэкенд-опом inkling_conv держат тесты).
        let k1 = k - 1;
        let hist: Vec<f32> = {
            let srow = &st.conv[slot];
            let mut hist = vec![0.0f32; c * k1];
            for i in 0..c {
                let off = ch_off * k1 + i * k1;
                hist[i * k1..(i + 1) * k1].copy_from_slice(&srow[off..off + k1]);
            }
            hist
        };
        let (y, new_hist) = conv_ref(x, w, dyn_w, &hist, k, c, t, hkv);
        let srow = &mut st.conv[slot];
        for i in 0..c {
            let off = ch_off * k1 + i * k1;
            srow[off..off + k1].copy_from_slice(&new_hist[i * k1..(i + 1) * k1]);
        }
        Ok(y)
    }

    #[allow(clippy::too_many_arguments)]
    #[cfg_attr(not(test), allow(unused_variables))] // layer — только для дампов
    fn moe(
        &self,
        lw: &super::load::LayerWeights,
        m: &Mat,
        s_exp: usize,
        k_used: usize,
        f: usize,
        e: usize,
        t: usize,
        layer: usize,
    ) -> Result<Mat, BackendError> {
        let cfg = &self.cfg;
        let mut out: Mat = vec![vec![0.0; t]; e];
        // дампы внутренностей MoE для сверки с llama.cpp (parity_llama_layer)
        #[cfg(test)]
        let dumpon = std::env::var_os("INKLING_DUMP_DIR").is_some();
        #[cfg(test)]
        let mut d_logits: Mat = vec![vec![0.0; t]; s_exp];
        #[cfg(test)]
        let mut d_probs: Mat = vec![vec![0.0; t]; s_exp];
        #[cfg(test)]
        let mut d_biased: Mat = vec![vec![0.0; t]; s_exp];
        #[cfg(test)]
        let mut d_topk: Mat = vec![vec![0.0; t]; k_used];
        #[cfg(test)]
        let mut d_wraw: Mat = vec![vec![0.0; t]; k_used];
        #[cfg(test)]
        let mut d_wnorm: Mat = vec![vec![0.0; t]; k_used];
        #[cfg(test)]
        let mut d_wscaled: Mat = vec![vec![0.0; t]; k_used];
        #[cfg(test)]
        let mut d_gate: Mat = vec![vec![0.0; t]; k_used * f];
        #[cfg(test)]
        let mut d_up: Mat = vec![vec![0.0; t]; k_used * f];
        #[cfg(test)]
        let mut d_situ: Mat = vec![vec![0.0; t]; k_used * f];
        #[cfg(test)]
        let mut d_down: Mat = vec![vec![0.0; t]; k_used * e];
        for j in 0..t {
            let col_m = col(m, j, e);
            // Чистые вероятности роутера (веса топ-k — из них, без смещения).
            let mut probs = matvec(&lw.gate_inp, &col_m, s_exp, e);
            #[cfg(test)]
            if dumpon {
                for i in 0..s_exp {
                    d_logits[i][j] = probs[i];
                }
            }
            for v in probs.iter_mut() {
                *v = sigmoid(*v);
            }
            #[cfg(test)]
            if dumpon {
                for i in 0..s_exp {
                    d_probs[i][j] = probs[i];
                }
            }
            // Смещение участвует только в выборе топ-k (inkling_ref _moe).
            let mut sel_scores = probs.clone();
            if let Some(bias) = &lw.exp_probs_bias {
                for (v, b) in sel_scores.iter_mut().zip(bias.iter()) {
                    *v += b;
                }
            }
            #[cfg(test)]
            if dumpon {
                for i in 0..s_exp {
                    d_biased[i][j] = sel_scores[i];
                }
            }
            let mut sel: Vec<usize> = (0..s_exp).collect();
            sel.sort_by(|a, b| {
                sel_scores[*b]
                    .partial_cmp(&sel_scores[*a])
                    .unwrap_or(std::cmp::Ordering::Equal)
                    .then(a.cmp(b))
            });
            sel.truncate(k_used);
            let mut wsum = 0.0f32;
            let weights: Vec<f32> = sel
                .iter()
                .map(|&i| {
                    wsum += probs[i];
                    probs[i]
                })
                .collect();
            #[cfg(test)]
            if dumpon {
                for (kk, &si) in sel.iter().enumerate() {
                    d_topk[kk][j] = si as f32;
                    d_wraw[kk][j] = weights[kk];
                    d_wnorm[kk][j] = weights[kk] / (wsum + 1e-20);
                }
            }
            for (kk, &si) in sel.iter().enumerate() {
                let w_k = weights[kk] / (wsum + 1e-20) * cfg.expert_weights_scale;
                #[cfg(test)]
                if dumpon {
                    d_wscaled[kk][j] = w_k;
                }
                let gslice = &lw.gate_up_exps[si * 2 * f * e..(si + 1) * 2 * f * e];
                let gu = matrow(gslice, 2 * f, e, &col_m);
                let mut act = vec![0.0f32; f];
                for i in 0..f {
                    let gv = gu[i];
                    let uv = gu[f + i];
                    act[i] = (cfg.situ_beta * (gv / cfg.situ_beta).tanh() * sigmoid(gv))
                        * (cfg.situ_linear_beta * (uv / cfg.situ_linear_beta).tanh());
                    #[cfg(test)]
                    if dumpon {
                        d_gate[kk * f + i][j] = gv;
                        d_up[kk * f + i][j] = uv;
                        d_situ[kk * f + i][j] = act[i];
                    }
                }
                let dslice = &lw.down_exps[si * e * f..(si + 1) * e * f];
                let dn = matvec(dslice, &act, e, f);
                #[cfg(test)]
                if dumpon {
                    for i in 0..e {
                        d_down[kk * e + i][j] = dn[i];
                    }
                }
                for (o_row, d) in out.iter_mut().zip(dn.iter()) {
                    o_row[j] += w_k * d;
                }
            }
        }
        #[cfg(test)]
        if dumpon {
            dbg_put(&format!("ffn_moe_logits-{layer}"), &d_logits, s_exp, t);
            dbg_put(&format!("ffn_moe_probs-{layer}"), &d_probs, s_exp, t);
            dbg_put(
                &format!("ffn_moe_probs_biased-{layer}"),
                &d_biased,
                s_exp,
                t,
            );
            dbg_put(&format!("ffn_moe_topk-{layer}"), &d_topk, k_used, t);
            dbg_put(&format!("ffn_moe_weights-{layer}"), &d_wraw, k_used, t);
            dbg_put(
                &format!("ffn_moe_weights_norm-{layer}"),
                &d_wnorm,
                k_used,
                t,
            );
            dbg_put(
                &format!("ffn_moe_weights_scaled-{layer}"),
                &d_wscaled,
                k_used,
                t,
            );
            dbg_put(&format!("ffn_moe_gate-{layer}"), &d_gate, k_used * f, t);
            dbg_put(&format!("ffn_moe_up-{layer}"), &d_up, k_used * f, t);
            dbg_put(&format!("ffn_moe_situ-{layer}"), &d_situ, k_used * f, t);
            dbg_put(&format!("ffn_moe_down-{layer}"), &d_down, k_used * e, t);
            dbg_put(&format!("ffn_moe_out-{layer}"), &out, e, t);
        }
        Ok(out)
    }

    /// Глубинный микс: U = [rms_nw(состояния, newest first…), rms_nw(x)];
    /// softmax по слотам от Sᵀ·Q/√E; взвешенная сумма — по одному [E][T]
    /// на запрос.
    fn mix_states(&self, states: &[&Mat], x: &Mat, q: &[f32], t: usize) -> Vec<Mat> {
        let e = self.cfg.embedding_length as usize;
        // слоты newest first: стек наоборот + текущее состояние; математика
        // — в mix_ref (паритет с бэкенд-опом inkling_mix держат тесты).
        let mut slots: Vec<Mat> = Vec::with_capacity(states.len() + 1);
        for b in states.iter().rev() {
            slots.push((*b).clone());
        }
        slots.push(x.clone());
        mix_ref(&slots, q, t, e)
    }
}

fn stack_push(blocks: &mut Vec<(usize, Mat)>, layer: usize, x: Mat) {
    if let Some(pos) = blocks.iter().position(|(l, _)| *l == layer) {
        blocks.remove(pos);
    }
    blocks.push((layer, x));
}

// ---------- ссылочные примитивы forward (pub(crate)) ----------
//
// Математика посещения вынесена из `visit()` в функции ниже; бэкенд-опы
// `inkling_*` (src/backend.rs) держат паритет с НИМИ тестами, а golden-тесты
// плагина гарантируют, что visit() == оракул приёмки 1.2. Все формы —
// [rows][cols], столбцы — токены (Mat), как в остальном файле.

/// Таблица относительных позиций [(X+1)·h][t]: строка (x·h+hh) — бин
/// дистанции x головы hh: Σ_r bias[x·nr+r]·r[hh·nr+r][j] − sink[hh][j];
/// последний бин x = x_ext — только −sink (зажим «дальше охвата»).
pub(crate) fn rel_table_ref(
    r: &Mat,
    bias: &[f32],
    sink: &Mat,
    x_ext: usize,
    h: usize,
    nr: usize,
    t: usize,
) -> Vec<f32> {
    let mut table = vec![0.0f32; (x_ext + 1) * h * t];
    for xrow in 0..=x_ext {
        for hh in 0..h {
            for j in 0..t {
                let mut acc = if xrow < x_ext {
                    let mut a = 0.0f32;
                    for rr in 0..nr {
                        a += bias[xrow * nr + rr] * r[hh * nr + rr][j];
                    }
                    a
                } else {
                    0.0
                };
                acc -= sink[hh][j];
                table[(xrow * h + hh) * t + j] = acc;
            }
        }
    }
    table
}

/// Depthwise причинная свёртка с состоянием: xp = [hist k−1 | x];
/// y[t,i] = Σ_k W[i,k]·xp[i,t+k] (+ динамические краны dynw[head·k+lag][j]
/// ·xp[i, t+k−1−lag] на full-слоях); результат (x + y)/√(K + K_dyn + 1).
/// Возврат — (y [c][t], новое состояние [c·(k−1)] = последние k−1 столбцов xp).
pub(crate) fn conv_ref(
    x: &Mat,
    w: &[f32],
    dyn_w: Option<&Mat>,
    hist: &[f32],
    k: usize,
    c: usize,
    t: usize,
    hkv: usize,
) -> (Mat, Vec<f32>) {
    let k1 = k - 1;
    let mut xp: Mat = vec![vec![0.0; k1 + t]; c];
    for i in 0..c {
        xp[i][..k1].copy_from_slice(&hist[i * k1..(i + 1) * k1]);
        for j in 0..t {
            xp[i][k1 + j] = x[i][j];
        }
    }
    let mut y: Mat = vec![vec![0.0; t]; c];
    for i in 0..c {
        for j in 0..t {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += w[i * k + kk] * xp[i][j + kk];
            }
            if let Some(dynw) = dyn_w {
                let head = i / (c / hkv);
                for lag in 0..k {
                    acc += xp[i][j + k - 1 - lag] * dynw[head * k + lag][j];
                }
            }
            y[i][j] = acc;
        }
    }
    let denom = ((k + if dyn_w.is_some() { k } else { 0 }) + 1) as f32;
    for i in 0..c {
        for j in 0..t {
            y[i][j] = (x[i][j] + y[i][j]) / denom.sqrt();
        }
    }
    let mut ns = vec![0.0f32; c * k1];
    for i in 0..c {
        ns[i * k1..(i + 1) * k1].copy_from_slice(&xp[i][t..t + k1]);
    }
    (y, ns)
}

/// Depth-mix: слоты (нормировка rms по E на токен, eps 1e-6, newest first —
/// нормируется КАЖДЫЙ слот, включая текущее состояние); веса — softmax по
/// слотам от Sᵀ·Q/√E (запрос БЕЗ нормировки); выход — взвешенная сумма
/// нормированных слотов, один [e][t] на запрос.
pub(crate) fn mix_ref(states: &[Mat], q: &[f32], t: usize, e: usize) -> Vec<Mat> {
    let nq = q.len() / e;
    let n_s = states.len();
    let mut slots: Vec<Mat> = Vec::with_capacity(n_s);
    for b in states {
        let mut u = b.clone();
        rms_nw_cols(&mut u, EPS_NW, e, t);
        slots.push(u);
    }
    let mut out: Vec<Mat> = Vec::with_capacity(nq);
    for hh in 0..nq {
        let mut oq: Mat = vec![vec![0.0; t]; e];
        for j in 0..t {
            let mut m_logit = f32::NEG_INFINITY;
            let mut scores = vec![0.0f32; n_s];
            for (s_i, sx) in slots.iter().enumerate() {
                let mut dot = 0.0f32;
                for i in 0..e {
                    dot += sx[i][j] * q[hh * e + i];
                }
                let sc = dot / (e as f32).sqrt();
                scores[s_i] = sc;
                m_logit = m_logit.max(sc);
            }
            let mut z = 0.0f32;
            let mut ps = vec![0.0f32; n_s];
            for (s_i, sc) in scores.iter().enumerate() {
                let p = (*sc - m_logit).exp();
                ps[s_i] = p;
                z += p;
            }
            for (s_i, sx) in slots.iter().enumerate() {
                let p = ps[s_i] / z;
                for i in 0..e {
                    oq[i][j] += p * sx[i][j];
                }
            }
        }
        out.push(oq);
    }
    out
}

/// Внимание Inkling: GQA (kvh = hh·hkv/h), бины rel-таблицы (dist,
/// зажим на x_ext), sink-логит 0 (знаменатель exp(−m), m = max(0, max s))
/// и окно SWA (dist < W; НА ДЕКОДЕ тоже — ревью О4). q [h·d][t]; k/v —
/// кэш [S·g], строки 0..pos0+t; table — из rel_table_ref. Выход o [h·d][t].
#[allow(clippy::too_many_arguments)]
pub(crate) fn attn_ref(
    q: &Mat,
    kv_k: &[f32],
    kv_v: &[f32],
    table: &[f32],
    h: usize,
    hkv: usize,
    d: usize,
    x_ext: usize,
    pos0: usize,
    t: usize,
    window: Option<usize>,
) -> Mat {
    let g = hkv * d;
    let pos_max = kv_k.len() / g;
    let mut o = vec![vec![0.0f32; t]; h * d];
    let scale = 1.0 / (d as f32).sqrt();
    let mut scores = vec![0.0f32; pos_max];
    for hh in 0..h {
        let kvh = hh * hkv / h; // GQA: голова KV для этой головы запроса
        for j in 0..t {
            let pos_q = pos0 + j;
            let mut m_logit = f32::NEG_INFINITY;
            for kv_pos in 0..pos_max {
                let dist = pos_q as i64 - kv_pos as i64;
                let visible = dist >= 0 && !window.map(|w| (dist as usize) >= w).unwrap_or(false);
                let s = if visible {
                    let base = kv_pos * g + kvh * d;
                    let mut dot = 0.0f32;
                    for i2 in 0..d {
                        dot += q[hh * d + i2][j] * kv_k[base + i2];
                    }
                    let idx = if (dist as usize) < x_ext {
                        dist as usize
                    } else {
                        x_ext
                    };
                    // llama.cpp (src/llama-graph.cpp:3186-3237): таблица идёт
                    // НЕ в kq_b, а в dense_bias_mask() — складывается с
                    // kq_mask, а ggml_soft_max_ext умножает на 1/sqrt(d)
                    // ТОЛЬКО x (не маску). Значит bias и sink НЕ масштабируются.
                    let sc = dot * scale + table[(idx * h + hh) * t + j];
                    m_logit = m_logit.max(sc);
                    sc
                } else {
                    f32::NEG_INFINITY
                };
                scores[kv_pos] = s;
            }
            m_logit = m_logit.max(0.0);
            let mut sum = 0.0f32;
            let mut ps = vec![0.0f32; pos_max];
            for kv_pos in 0..pos_max {
                let s = scores[kv_pos];
                let p = if s == f32::NEG_INFINITY {
                    0.0
                } else {
                    (s - m_logit).exp()
                };
                ps[kv_pos] = p;
                sum += p;
            }
            // sink-логит 0 после вычитания максимума даёт exp(-m_logit),
            // а не 1.
            let z_inv = 1.0 / (sum + (-m_logit).exp());
            for kv_pos in 0..pos_max {
                let p = ps[kv_pos] * z_inv;
                if p > 0.0 {
                    let base = kv_pos * g + kvh * d;
                    for i2 in 0..d {
                        o[hh * d + i2][j] += p * kv_v[base + i2];
                    }
                }
            }
        }
    }
    o
}

/// Дамп промежуточных тензоров посещения в раскладке llama.cpp (ne0 быстрее
/// всего, т.е. токен — внешний индекс): сверка `parity_llama_layer`.
/// Включается `INKLING_DUMP_DIR`; имена файлов — `ours_<имя>.f32`.
#[cfg(test)]
pub(crate) fn dbg_put(name: &str, m: &Mat, rows_per_token: usize, t: usize) {
    let Some(dir) = std::env::var_os("INKLING_DUMP_DIR") else {
        return;
    };
    let mut bytes = Vec::with_capacity(rows_per_token * t * 4);
    for j in 0..t {
        for r in 0..rows_per_token {
            bytes.extend_from_slice(&m[r][j].to_le_bytes());
        }
    }
    let _ = std::fs::write(
        std::path::Path::new(&dir).join(format!("ours_{name}.f32")),
        bytes,
    );
}

// ---------- host-хелперы ----------

fn col(m: &Mat, j: usize, rows: usize) -> Vec<f32> {
    (0..rows).map(|i| m[i][j]).collect()
}

fn add(a: &Mat, b: &Mat) -> Mat {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| x.iter().zip(y.iter()).map(|(p, q)| p + q).collect())
        .collect()
}

fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// y = w·x, w row-major [rows][cols].
fn mat(w: &[f32], rows: usize, cols: usize, x: &Mat, t: usize) -> Mat {
    let mut y: Mat = vec![vec![0.0; t]; rows];
    for r in 0..rows {
        let wr = &w[r * cols..(r + 1) * cols];
        for j in 0..t {
            let mut acc = 0.0f32;
            for (cc, &wv) in wr.iter().enumerate() {
                acc += wv * x[cc][j];
            }
            y[r][j] = acc;
        }
    }
    y
}

fn matrow(w: &[f32], rows: usize, cols: usize, x: &[f32]) -> Vec<f32> {
    (0..rows)
        .map(|r| {
            let wr = &w[r * cols..(r + 1) * cols];
            wr.iter().zip(x.iter()).map(|(a, b)| a * b).sum()
        })
        .collect()
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    matrow(w, rows, cols, x)
}

/// Столбцовая нормировка: x[e][t] · g[e] / sqrt(mean_e x² + eps).
fn rms_w_cols(x: &mut Mat, g: &[f32], eps: f32, e: usize, t: usize) {
    for j in 0..t {
        let mut ss = 0.0f32;
        for i in 0..e {
            ss += x[i][j] * x[i][j];
        }
        let inv = 1.0 / (ss / e as f32 + eps).sqrt();
        for i in 0..e {
            x[i][j] *= inv * g[i];
        }
    }
}

/// Норма без веса.
fn rms_nw_cols(x: &mut Mat, eps: f32, e: usize, t: usize) {
    for j in 0..t {
        let mut ss = 0.0f32;
        for i in 0..e {
            ss += x[i][j] * x[i][j];
        }
        let inv = 1.0 / (ss / e as f32 + eps).sqrt();
        for i in 0..e {
            x[i][j] *= inv;
        }
    }
}

/// L2-клип по головам: v = x·scale(по каналу); v · t/max(‖v‖, t).
fn clip_heads(x: &mut Mat, scale: &[f32], heads: usize, dim: usize, t: usize, clip: f32) {
    for hh in 0..heads {
        for j in 0..t {
            let mut v = vec![0.0f32; dim];
            for i in 0..dim {
                v[i] = x[hh * dim + i][j] * scale[hh * dim + i];
            }
            let n = v.iter().map(|v| v * v).sum::<f32>().sqrt();
            let factor = clip / n.max(clip);
            for i in 0..dim {
                x[hh * dim + i][j] = v[i] * factor;
            }
        }
    }
}

/// L2-клип без per-channel scale.
fn clip_none(x: &mut Mat, heads: usize, dim: usize, t: usize, clip: f32) {
    for hh in 0..heads {
        for j in 0..t {
            let n = (0..dim)
                .map(|i| {
                    let v = x[hh * dim + i][j];
                    v * v
                })
                .sum::<f32>()
                .sqrt();
            let factor = clip / n.max(clip);
            for i in 0..dim {
                x[hh * dim + i][j] *= factor;
            }
        }
    }
}

/// Per-head RMS-норма без веса: по dim внутри каждой головы.
fn rms_nw_heads(x: &mut Mat, eps: f32, heads: usize, dim: usize, t: usize) {
    for hh in 0..heads {
        for j in 0..t {
            let ss: f32 = (0..dim)
                .map(|i| {
                    let v = x[hh * dim + i][j];
                    v * v
                })
                .sum();
            let inv = 1.0 / (ss / dim as f32 + eps).sqrt();
            for i in 0..dim {
                x[hh * dim + i][j] *= inv;
            }
        }
    }
}

pub(crate) fn control(
    c: &Mat,
    m: &Mat,
    down: &[f32],
    gain: &[f32],
    forget: &[f32],
    e: usize,
    rank: usize,
    t: usize,
) -> Mat {
    let mut out: Mat = vec![vec![0.0; t]; e];
    for j in 0..t {
        let mut g = vec![0.0f32; 2 * e];
        let mut ss = 0.0f32;
        for i in 0..e {
            ss += c[i][j] * c[i][j];
        }
        let inv = 1.0 / (ss / e as f32 + EPS_NW).sqrt();
        for i in 0..e {
            g[i] = c[i][j] * inv;
        }
        let mut ss = 0.0f32;
        for i in 0..e {
            ss += m[i][j] * m[i][j];
        }
        let inv = 1.0 / (ss / e as f32 + EPS_NW).sqrt();
        for i in 0..e {
            g[e + i] = m[i][j] * inv;
        }
        let mut z = vec![0.0f32; rank];
        for r in 0..rank {
            let wr = &down[r * 2 * e..(r + 1) * 2 * e];
            z[r] = wr.iter().zip(g.iter()).map(|(a, b)| a * b).sum();
        }
        let gain_v = matrow(gain, e, rank, &z);
        let forget_v = matrow(forget, e, rank, &z);
        for i in 0..e {
            let f_v = forget_v[i].tanh();
            let g_v = gain_v[i].tanh();
            out[i][j] = c[i][j] - f_v * c[i][j] + g_v * m[i][j];
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf;
    use crate::plugins::inkling::golden as g;
    use crate::plugins::inkling::load as l;
    use crate::weights_map::WeightsMap;

    fn build() -> (InklingConfig, InklingModel) {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("mini-inkling.gguf");
        let f = std::fs::File::open(&path).unwrap();
        let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let file = gguf::parse(&buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let map = WeightsMap::from_gguf(&file).unwrap();
        let w = l::load_f32(&map, &cfg).unwrap();
        (cfg.clone(), InklingModel::new(cfg, w))
    }

    fn max_abs(a: &[f32], b: &[f32]) -> f32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max)
    }

    #[test]
    fn golden_matches() {
        let (cfg, model) = build();
        let e = cfg.embedding_length as usize;
        let vocab = cfg.vocab_size_unpadded as usize;
        let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
        assert_eq!(gp.len(), 3);
        for (p, g) in gp.iter().enumerate() {
            let model = model.clone_for_passes(p as u32 + 1);
            let mut st = model.new_state();
            let nv = g.n_visits as usize;

            // префилл
            let out = model.forward_chunk(&mut st, &g.prompt).unwrap();
            assert_eq!(out.logits.len(), g.prompt.len());
            assert_eq!(out.last_layer_inputs.len() as u32, g.n_visits);
            for j in 0..g.prompt.len() {
                let d = max_abs(
                    &out.logits[j],
                    &g.logits_prefill[j * vocab..(j + 1) * vocab],
                );
                assert!(d < 1e-3, "pass {} prefill pos {j}: Δlogits = {d}", p + 1);
            }
            let dh = max_abs(&out.final_hidden, &g.final_hidden[..e]);
            assert!(dh < 1e-4, "pass {} prefill hidden Δ={dh}", p + 1);
            for v in 0..nv {
                let gl = &g.layer_inputs[v * e..(v + 1) * e];
                let d = max_abs(&out.last_layer_inputs[v], gl);
                assert!(d < 1e-3, "pass {} prefill visit {v}: Δinputs = {d}", p + 1);
            }

            // декоды
            for (step, &tok) in g.decode_tokens.iter().enumerate() {
                let out = model.forward_chunk(&mut st, &[tok]).unwrap();
                let d = max_abs(
                    &out.logits[0],
                    &g.logits_decode[step * vocab..(step + 1) * vocab],
                );
                eprintln!("pass {} decode {step}: Δlogits = {d:.3e}", p + 1);
                assert!(d < 1e-3, "pass {} decode {step}: Δlogits = {d}", p + 1);
                let dh = max_abs(
                    &out.final_hidden,
                    &g.final_hidden[(step + 1) * e..(step + 2) * e],
                );
                assert!(dh < 2e-3, "pass {} decode {step}: hidden Δ={dh}", p + 1);
                for v in 0..nv {
                    let gl =
                        &g.layer_inputs[((step + 1) * nv + v) * e..((step + 1) * nv + v + 1) * e];
                    let d = max_abs(&out.last_layer_inputs[v], gl);
                    assert!(
                        d < 2e-2,
                        "pass {} decode {step} visit {v}: Δinputs = {d}",
                        p + 1
                    );
                }
                // правило golden: следующий токен = (argmax + 7) % 90
                let am = out.logits[0]
                    .iter()
                    .enumerate()
                    .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
                    .unwrap()
                    .0 as u32;
                if let Some(&next) = g.decode_tokens.get(step + 1) {
                    assert_eq!(
                        (am + 7) % vocab as u32,
                        next,
                        "pass {} цепочка argmax",
                        p + 1
                    );
                }
            }
        }
    }

    /// Паритет бэкенд-опов `inkling_*` с оракулом: те же входы (случайные,
    /// детерминированный LCG) → одинаковый выход. Оракул — ссылочные
    /// функции этого файла (их эквивалентность visit() гарантируют
    /// golden-тесты выше). Бэкенд-опы time-major [T, C], оракул — [C][T].
    /// Раскладка динамических кранов свёртки: llama.cpp делает
    /// `reshape_3d(dynamic, n_conv, n_head_kv)` → строка = lag + K·head
    /// (lag быстрее всего). Ошибка «head·hkv + lag» давала cos≈0.9 на
    /// full-слоях (боевая модель «сходилась», но врала в K/V).
    #[test]
    fn conv_dynamic_taps_layout() {
        let (k, hkv, c, t) = (4usize, 2usize, 4usize, 3usize);
        let d_ch = c / hkv; // каналов на голову
        let k1 = k - 1;
        let hist: Vec<f32> = (0..c * k1).map(|i| 0.1 * (i as f32 - 3.0)).collect();
        let x: Mat = (0..c)
            .map(|ch| {
                (0..t)
                    .map(|j| 10.0 * (ch as f32 + 1.0) + j as f32)
                    .collect()
            })
            .collect();
        let w: Vec<f32> = (0..c * k).map(|i| 1.0 + i as f32).collect();
        // taps[lag][head][j], упакованные как строка = head*k + lag
        let taps3 =
            |lag: usize, head: usize, j: usize| 100.0 * (1 + lag + k * head) as f32 + j as f32;
        let dyn_m: Mat = (0..k * hkv)
            .map(|row| {
                let head = row / k;
                let lag = row % k;
                (0..t).map(|j| taps3(lag, head, j)).collect()
            })
            .collect();

        let (y, ns) = conv_ref(&x, &w, Some(&dyn_m), &hist, k, c, t, hkv);

        // независимая реализация по спецификации llama.cpp
        let mut xp = vec![vec![0.0f32; k1 + t]; c];
        for ch in 0..c {
            xp[ch][..k1].copy_from_slice(&hist[ch * k1..(ch + 1) * k1]);
            xp[ch][k1..].copy_from_slice(&x[ch]);
        }
        let denom = (2 * k + 1) as f32;
        for ch in 0..c {
            let head = ch / d_ch;
            for j in 0..t {
                let mut acc = 0.0f32;
                for kk in 0..k {
                    acc += w[ch * k + kk] * xp[ch][j + kk];
                }
                for lag in 0..k {
                    acc += xp[ch][j + k - 1 - lag] * taps3(lag, head, j);
                }
                let want = (x[ch][j] + acc) / denom.sqrt();
                assert!(
                    (y[ch][j] - want).abs() < 1e-4,
                    "ch={ch} j={j}: {} vs {want}",
                    y[ch][j]
                );
            }
        }
        // состояние — последние k−1 столбцов xp
        for ch in 0..c {
            for i in 0..k1 {
                assert_eq!(ns[ch * k1 + i], xp[ch][t + i], "hist ch={ch} i={i}");
            }
        }
    }

    #[test]
    fn backend_ops_match_oracle() {
        use crate::backend::Backend;
        use crate::cpu::CpuBackend;
        struct Lcg(u64);
        impl Lcg {
            fn next_f32(&mut self) -> f32 {
                self.0 = self
                    .0
                    .wrapping_mul(6364136223846793005)
                    .wrapping_add(1442695040888963407);
                ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
            }
        }
        let b = CpuBackend;
        let mut rng = Lcg(0x1a4b_2026);
        // функции, а не замыкания: rng не заимствуется на всю жизнь
        fn rvec(rng: &mut Lcg, n: usize) -> Vec<f32> {
            (0..n).map(|_| rng.next_f32()).collect()
        }
        fn mat_of(rng: &mut Lcg, c: usize, t: usize) -> Mat {
            (0..c)
                .map(|_| (0..t).map(|_| rng.next_f32()).collect())
                .collect()
        }
        // Mat [C][T] → time-major плоский [T, C]
        let to_tc = |m: &Mat| -> (Vec<f32>, Vec<usize>) {
            let (c, t) = (m.len(), m[0].len());
            let flat: Vec<f32> = (0..t).flat_map(|j| (0..c).map(move |i| m[i][j])).collect();
            (flat, vec![t, c])
        };
        let close = |a: &[f32], bb: &[f32], tol: f32, what: &str| {
            let d = a
                .iter()
                .zip(bb)
                .map(|(x, y)| (x - y).abs())
                .fold(0.0f32, f32::max);
            assert!(d < tol, "{what}: Δ = {d}");
        };

        let (h, hkv, d, nr, x_ext, t, e, rank, k_conv, c_ch) = (4usize, 2, 4, 3, 6, 5, 8, 2, 4, 6);
        let g = hkv * d;

        // rel-таблица
        let r = mat_of(&mut rng, h * nr, t);
        let bias = rvec(&mut rng, x_ext * nr); // [x_ext, nr]
        let sink = mat_of(&mut rng, h, t);
        let table = rel_table_ref(&r, &bias, &sink, x_ext, h, nr, t);
        let (rf, rsh) = to_tc(&r);
        let (sf, ssh) = to_tc(&sink);
        let y = b
            .inkling_rel_table(
                &b.from_cpu_f32(&rf, rsh).unwrap(),
                &b.from_cpu_f32(&bias, vec![x_ext, nr]).unwrap(),
                &b.from_cpu_f32(&sf, ssh).unwrap(),
                nr,
                x_ext,
            )
            .unwrap();
        close(&b.to_cpu_f32(&y).unwrap(), &table, 1e-5, "rel_table");

        // conv (с динамическими кранами — худший случай)
        let x = mat_of(&mut rng, c_ch, t);
        let w = rvec(&mut rng, c_ch * k_conv);
        let dynw = mat_of(&mut rng, k_conv * hkv, t);
        let hist = rvec(&mut rng, c_ch * (k_conv - 1));
        let (y_ref, ns_ref) = conv_ref(&x, &w, Some(&dynw), &hist, k_conv, c_ch, t, hkv);
        let (xf, xsh) = to_tc(&x);
        let (df, dsh) = to_tc(&dynw);
        let (y_op, ns_op) = b
            .inkling_conv(
                &b.from_cpu_f32(&xf, xsh).unwrap(),
                &b.from_cpu_f32(&w, vec![c_ch, k_conv]).unwrap(),
                Some(&b.from_cpu_f32(&df, dsh).unwrap()),
                &b.from_cpu_f32(&hist, vec![c_ch, k_conv - 1]).unwrap(),
            )
            .unwrap();
        let (y_opf, _) = to_tc(&y_ref);
        close(&b.to_cpu_f32(&y_op).unwrap(), &y_opf, 1e-5, "conv y");
        close(&b.to_cpu_f32(&ns_op).unwrap(), &ns_ref, 1e-6, "conv state");

        // control
        let cur = mat_of(&mut rng, e, t);
        let msg = mat_of(&mut rng, e, t);
        let down = rvec(&mut rng, rank * 2 * e);
        let gain = rvec(&mut rng, e * rank);
        let forget = rvec(&mut rng, e * rank);
        let y_ref = control(&cur, &msg, &down, &gain, &forget, e, rank, t);
        let (cf, csh) = to_tc(&cur);
        let (mf, msh) = to_tc(&msg);
        let y_op = b
            .inkling_control(
                &b.from_cpu_f32(&cf, csh).unwrap(),
                &b.from_cpu_f32(&mf, msh).unwrap(),
                &b.from_cpu_f32(&down, vec![rank, 2 * e]).unwrap(),
                &b.from_cpu_f32(&gain, vec![e, rank]).unwrap(),
                &b.from_cpu_f32(&forget, vec![e, rank]).unwrap(),
            )
            .unwrap();
        let (cf2, _) = to_tc(&y_ref);
        close(&b.to_cpu_f32(&y_op).unwrap(), &cf2, 1e-5, "control");

        // mix
        let n_s = 3usize;
        let states: Vec<Mat> = (0..n_s).map(|_| mat_of(&mut rng, e, t)).collect();
        let q = rvec(&mut rng, 2 * e); // nq=2, форма [nq, E] — общий на токены
        let y_ref = mix_ref(&states, &q, t, e);
        let mut flat = Vec::new();
        for m in &states {
            let (f, _) = to_tc(m);
            flat.extend(f);
        }
        let y_op = b
            .inkling_mix(
                &b.from_cpu_f32(&flat, vec![n_s, t, e]).unwrap(),
                &b.from_cpu_f32(&q, vec![2, e]).unwrap(),
                None,
            )
            .unwrap();
        // плоский порядок опа — [nq][t][e]
        let mut ref_tc = Vec::with_capacity(2 * e * t);
        for qq in 0..2 {
            for j in 0..t {
                for i in 0..e {
                    ref_tc.push(y_ref[qq][i][j]);
                }
            }
        }
        close(&b.to_cpu_f32(&y_op).unwrap(), &ref_tc, 1e-5, "mix");

        // внимание: полный слой и SWA (окно на декоде проверяют
        // семантические тесты бэкенда; здесь — паритет формул)
        for (pos0, window) in [(0usize, None), (7, Some(3)), (12, None)] {
            let qv = mat_of(&mut rng, h * d, t);
            let s = pos0 + t;
            let kv_k = rvec(&mut rng, s * g);
            let kv_v = rvec(&mut rng, s * g);
            let table = rvec(&mut rng, (x_ext + 1) * h * t);
            let o_ref = attn_ref(&qv, &kv_k, &kv_v, &table, h, hkv, d, x_ext, pos0, t, window);
            let (qf, qsh) = to_tc(&qv);
            let y_op = b
                .inkling_attn(
                    &b.from_cpu_f32(&qf, qsh).unwrap(),
                    &b.from_cpu_f32(&kv_k, vec![s, g]).unwrap(),
                    &b.from_cpu_f32(&kv_v, vec![s, g]).unwrap(),
                    &b.from_cpu_f32(&table, vec![x_ext + 1, h, t]).unwrap(),
                    h,
                    hkv,
                    d,
                    x_ext,
                    pos0,
                    t,
                    window,
                    s,
                )
                .unwrap();
            let (of, _) = to_tc(&o_ref);
            close(&b.to_cpu_f32(&y_op).unwrap(), &of, 1e-5, "attn");
        }
    }

    /// Инвариант: чанковый префилл [3]+[2] == одношаговый [5] (логиты
    /// последних двух позиций и финальный hidden).
    #[test]
    fn chunked_equals_oneshot() {
        let (_cfg, model) = build();
        let prompt: Vec<u32> = vec![3, 17, 40, 5, 88];
        let mut st1 = model.new_state();
        let one = model.forward_chunk(&mut st1, &prompt).unwrap();

        let mut st2 = model.new_state();
        let a = model.forward_chunk(&mut st2, &prompt[..3]).unwrap();
        let b = model.forward_chunk(&mut st2, &prompt[3..]).unwrap();

        for j in 0..2 {
            let d = max_abs(&one.logits[3 + j], &b.logits[j]);
            assert!(d < 1e-3, "позиция {j}: Δlogits = {d}");
        }
        let dh = max_abs(&one.final_hidden, &b.final_hidden);
        assert!(dh < 1e-3, "hidden Δ={dh}");
        let _ = a;
    }
}
