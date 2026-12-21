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
    /// Слои шарда: `layers[phys - layer_base]`. Для полной модели base = 0.
    pub layers: Vec<DeviceLayer>,
    /// Цикловые тензоры ядра: `loops[phys - loop_base]`.
    pub loops: Vec<DeviceLoop>,
    /// Первый физический слой, лежащий в этом шарде (конвейер по узлам).
    pub layer_base: usize,
    /// Первый физический слой ядра, лежащий в этом шарде.
    pub loop_base: usize,
    /// Распределённая голова (lm_head): срез строк `output.weight` на этом
    /// узле и полный словарь. При `head_rows_total > out.rows()` или
    /// `head_row_off != 0` голова собирается через EP-соседей.
    pub head_row_off: usize,
    pub head_rows_total: usize,
}

pub struct DeviceLayer {
    pub attn_q: Tensor,
    pub attn_k: Tensor,
    pub attn_v: Tensor,
    pub attn_output: Tensor,
    pub attn_gate: Tensor,
    pub attn_rel: Tensor,
    /// Слитная проекция q‖rel: [h·d + h·nr, e] одним gemm-вызовом (важно для
    /// Adreno, где запуск ядра ~5 мс). `Some` — слои с той же шириной строки,
    /// разрезы — `inkling_clip_heads_off` (off = h·d для rel-части).
    pub qrel: Option<Tensor>,
    /// Слитная проекция k‖v: [2·hkv·d, e]. На SWA-слоях однопассового
    /// режима ik == iv == iq, поэтому k и v считаются одним gemm; окна
    /// режутся в свёртке (`inkling_conv_off`). `None` — формат не совпал.
    pub kv: Option<Tensor>,
    /// 20.12: слитная проекция внимания q‖rel‖sink‖k‖v (Q8_0) для OpenCL:
    /// строки [q(h·d), rel(h·nr), sink(h), k(g), v(g)]. Один GEMM на слой
    /// (SWA без cross — весь бандл, иначе срезы) и fused-attention читают
    /// сырые q/rel/sink прямо из выхода (клип и rel-таблица на месте).
    pub attn_bundle: Option<Tensor>,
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
    /// Гостевые копии роутера для EP: на EP id/веса нужны на хосте, и
    /// скачивать logits+bias с устройства на каждый слой — лишний sync.
    /// Считаем gate·m_in на CPU из уже скачанного m_host (он всё равно нужен
    /// соседям), без отдельного GPU GEMM и readback.
    pub gate_inp_host: Option<Vec<f32>>,
    pub exp_probs_bias_host: Option<Vec<f32>>,
    pub gate_up_exps: Tensor,
    pub down_exps: Tensor,
    /// Формат и байт-на-строку экспертных тензоров: 0 — f32 (фикстура),
    /// 1 — Q8_0, 2 — IQ4_NL, 3 — IQ3_S (боевой IQ3_S-файл: gate_up IQ3_S,
    /// down IQ4_NL). Деквант — в экспертном gemv-ядре.
    pub gu_fmt: u32,
    pub gu_row_bytes: usize,
    pub dn_fmt: u32,
    pub dn_row_bytes: usize,
    /// EP (expert parallelism): глобальный id первого ЛОКАЛЬНОГО эксперта и
    /// их число. `n_local == expert_count` (по умолчанию) — узел держит все
    /// эксперты слоя. Меньше — узел владеет только `[e_base, e_base+n_local)`,
    /// остальные приходят партиалами от участников EP-группы.
    pub e_base: usize,
    pub n_local: usize,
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
    /// Публично только для чтения — конвейер переносит его между узлами.
    pub blocks: Vec<(usize, Tensor)>,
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
            // kv_update ждёт (B, cap, D) — держим [1, cap, g]. Эти буферы
            // читаются ДО полной записи (KV-строки, состояние свёртки), поэтому
            // именно здесь нужны честные нули.
            kv.push((
                b.zeros_clean(vec![1, cap, g])?,
                b.zeros_clean(vec![1, cap, g])?,
            ));
            conv.push([
                b.zeros_clean(vec![g, k1])?,
                b.zeros_clean(vec![g, k1])?,
                b.zeros_clean(vec![e, k1])?,
                b.zeros_clean(vec![e, k1])?,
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

/// Журнал выбора экспертов для статистики роутера (`INKLING_EXPERT_LOG=<путь>`):
/// одна строка на визит — слой, t, k и id экспертов роутера. Только для
/// замеров (перекос, ко-активация, промахи тира): добавляет чтение ids на
/// хост в каждом визите, на скорость не ориентирован.
fn expert_log() -> Option<std::sync::MutexGuard<'static, std::fs::File>> {
    static CELL: std::sync::OnceLock<Option<std::sync::Mutex<std::fs::File>>> =
        std::sync::OnceLock::new();
    CELL.get_or_init(|| {
        std::env::var_os("INKLING_EXPERT_LOG").and_then(|p| {
            std::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(p)
                .ok()
                .map(std::sync::Mutex::new)
        })
    })
    .as_ref()
    .and_then(|m| m.lock().ok())
}

pub struct InklingDevice<'a> {
    pub b: &'a dyn Backend,
    pub cfg: InklingConfig,
    pub w: DeviceWeights,
    /// Единицы для нормы без веса (v-norm по головам): `rmsnorm_head`
    /// требует тензор веса.
    ones: Tensor,
    passes: u32,
    /// Границы шарда по физическим слоям `[lo, hi)`: узел конвейера считает
    /// только свои посещения и передаёт скрытое состояние дальше.
    pub lo: usize,
    pub hi: usize,
    /// EP-группа: если задана, MoE считает свой диапазон экспертов локально,
    /// а вклады соседей забирает через этот интерфейс (реализация — сервер).
    ep: Option<std::sync::Arc<dyn EpClient>>,
}

/// Вклады соседей по EP-группе для одного MoE-вызова.
///
/// Контракт: `ids`/`wts` — ГЛОБАЛЬНЫЕ (от роутера владельца визита), вход
/// `m_in [t, e]`. Реализация обязана вернуть либо `None` (соседей нет),
/// либо `dn_batch [t·k, e]` — строки чужих экспертов нулевые, своих —
/// посчитаны. Суммирование по возрастанию `e_base` даёт полный MoE
/// (гейт `ep_partials_sum_to_full`).
pub trait EpClient: Send + Sync {
    fn partials(
        &self,
        layer: usize,
        ids: &[u32],
        wts: &[f32],
        t: usize,
        k: usize,
        e: usize,
        f: usize,
        m_in: &Tensor,
    ) -> Result<Option<Tensor>, BackendError>;

    /// Компактный взвешенный вклад своих экспертов за один вызов:
    /// возвращает [t, e] (сумма w[p]·down_expert(ids[p])) вместо полного
    /// dn_batch [t·k, e] с нулями. Дефолт — не поддержано (владелец уходит
    /// на старый `partials`).
    #[allow(clippy::too_many_arguments)]
    fn partial_sum(
        &self,
        _layer: usize,
        _ids: &[u32],
        _wts: &[f32],
        _t: usize,
        _k: usize,
        _e: usize,
        _f: usize,
        _m_host: &[f32],
    ) -> Result<Option<Tensor>, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "EpClient::partial_sum: компактный EP-обмен не поддержан".into(),
        ))
    }

    /// Распределённая голова: отдать нормализованный last-row вектор [t·e]
    /// соседям, они считают свои срезы vocab и возвращают top-k (глобальные
    /// lexical id, сырые значения до softcap). None — соседей нет.
    fn head_topk(
        &self,
        _normed_host: &[f32],
        _t: usize,
        _e: usize,
    ) -> Result<Option<Vec<(u32, f32)>>, BackendError> {
        Err(BackendError::UnsupportedFormat(
            "EpClient::head_topk: распределённая голова не поддержана".into(),
        ))
    }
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
        let lo = 0usize;
        let hi = cfg.block_count as usize;
        Ok(Self {
            b,
            cfg,
            w,
            ones,
            passes,
            lo,
            hi,
            ep: None,
        })
    }

    /// Включить EP-группу: вклады соседей по экспертам забирает `ep`.
    /// Свои эксперты слоя уже ограничены `INKLING_EXPERT_RANGE` при загрузке.
    pub fn set_ep(&mut self, ep: Option<std::sync::Arc<dyn EpClient>>) {
        self.ep = ep;
    }

    /// Шард конвейера: модель содержит только слои `[lo, hi)` (см.
    /// `load_device_range`). Полная модель — частный случай `[0, block_count)`.
    pub fn shard(
        b: &'a dyn Backend,
        cfg: InklingConfig,
        w: DeviceWeights,
        lo: usize,
        hi: usize,
    ) -> Result<Self, BackendError> {
        if w.layer_base != lo {
            return Err(BackendError::Shape(format!(
                "InklingDevice::shard: веса с base {}, а диапазон с {lo}",
                w.layer_base
            )));
        }
        let mut m = Self::new(b, cfg, w)?;
        m.lo = lo;
        m.hi = hi;
        Ok(m)
    }

    pub fn set_passes(&mut self, passes: u32) {
        self.passes = passes.clamp(1, self.cfg.loop_count.max(1));
    }

    pub fn n_visits(&self) -> u32 {
        self.cfg.block_count + self.passes.saturating_sub(1) * self.cfg.loop_len()
    }

    /// Голова модели: depth-mix стека → out_norm → lm_head. Вызывается на
    /// ПОСЛЕДНЕМ шарде конвейера (или на полной модели).
    pub fn head(&self, st: &DeviceState, y: &Tensor, t: usize) -> Result<Tensor, BackendError> {
        let b = self.b;
        let e = self.cfg.embedding_length as usize;
        let nrm = self.stack_blocks(st, y, t, e)?;
        let q = &self.w.out_res_query;
        let nq = q.numel() / e;
        let mixed = self.take_mixed(&nrm, q, nq, e)?;
        let normed = b.zeros(vec![t, e])?;
        b.rmsnorm(&mixed, &self.w.out_norm, &normed, self.cfg.rms_eps)?;
        let vocab = self.w.out.shape()[0];
        let logits = b.zeros(vec![t, vocab])?;
        b.gemm_nt(&normed, &self.w.out, &logits)?;
        // Тот же хвост, что у полной модели: softcap + обрезка словаря.
        self.finish_logits(logits, t, vocab)
    }

    /// Голова для конвейера: считает depth-mix → out_norm → lm_head и
    /// возвращает ТОЛЬКО последнюю строку логитов (усечённую до
    /// `vocab_size_unpadded`, с softcap), уже на хосте.
    /// Убирает round-trip `to_cpu→softcap→from_cpu` из `finish_logits` и
    /// повторное скачивание полного вектора в `segment_sync`.
    pub fn head_last_row_host(
        &self,
        st: &DeviceState,
        y: &Tensor,
        t: usize,
    ) -> Result<Vec<f32>, BackendError> {
        let b = self.b;
        let e = self.cfg.embedding_length as usize;
        let nrm = self.stack_blocks(st, y, t, e)?;
        let q = &self.w.out_res_query;
        let nq = q.numel() / e;
        let mixed = self.take_mixed(&nrm, q, nq, e)?;
        let normed = b.zeros(vec![t, e])?;
        b.rmsnorm(&mixed, &self.w.out_norm, &normed, self.cfg.rms_eps)?;
        let vocab = self.w.out.shape()[0];
        let logits = b.zeros(vec![t, vocab])?;
        b.gemm_nt(&normed, &self.w.out, &logits)?;
        let lv = b.to_cpu_f32(&logits)?;
        if lv.len() != t * vocab {
            return Err(BackendError::Shape(format!(
                "head_last_row_host: логитов {} != t·vocab {}",
                lv.len(),
                t * vocab
            )));
        }
        let unpadded = (self.cfg.vocab_size_unpadded as usize).min(vocab);
        let base = (t - 1) * vocab;
        let mut row = lv[base..base + unpadded].to_vec();
        let sc = self.cfg.final_logit_softcapping;
        if sc > 0.0 {
            for v in row.iter_mut() {
                *v = sc * (*v / sc).tanh();
            }
        }
        Ok(row)
    }

    /// Top-k по строке логитов среза: глобальные lexical id (off+i, <unpadded),
    /// сырые значения до softcap.
    fn topk_pairs(row: &[f32], off: usize, unpadded: usize, k: usize) -> Vec<(u32, f32)> {
        let avail = row.len().min(unpadded.saturating_sub(off));
        if avail == 0 || k == 0 {
            return Vec::new();
        }
        let kk = k.min(avail);
        let mut best: Vec<(u32, f32)> = Vec::with_capacity(kk);
        for i in 0..kk {
            best.push(((off + i) as u32, row[i]));
        }
        let mut min_pos = 0usize;
        let mut min_val = best[0].1;
        for (j, p) in best.iter().enumerate().skip(1) {
            if p.1 < min_val {
                min_val = p.1;
                min_pos = j;
            }
        }
        for i in kk..avail {
            let v = row[i];
            if v > min_val {
                best[min_pos] = ((off + i) as u32, v);
                min_pos = 0;
                min_val = best[0].1;
                for (j, p) in best.iter().enumerate().skip(1) {
                    if p.1 < min_val {
                        min_val = p.1;
                        min_pos = j;
                    }
                }
            }
        }
        best
    }

    fn merge_top_pairs(mut all: Vec<(u32, f32)>, k: usize) -> Vec<(u32, f32)> {
        all.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
        all.truncate(k);
        all.sort_unstable_by_key(|p| p.0);
        all
    }

    /// Локальный срез lm_head на узле-соседе: normed [t,e] на хосте → top-k
    /// по своему срезу `self.w.out` (сырые значения, global lexical id).
    pub fn head_slice_topk_host(
        &self,
        normed_host: &[f32],
        t: usize,
        e: usize,
    ) -> Result<Vec<(u32, f32)>, BackendError> {
        if t == 0 || e == 0 || normed_host.len() != t * e {
            return Err(BackendError::Shape(format!(
                "head_slice_topk_host: normed {} != t·e {}",
                normed_host.len(),
                t * e
            )));
        }
        let b = self.b;
        let rows = self.w.out.shape()[0];
        let dbg = std::env::var_os("INFER_EP_DBG").is_some();
        let t0 = std::time::Instant::now();
        let nt = b.from_cpu_f32(normed_host, vec![t, e])?;
        let up_ms = t0.elapsed().as_secs_f64() * 1e3;
        let logits = b.zeros(vec![t, rows])?;
        let t1 = std::time::Instant::now();
        b.gemm_nt(&nt, &self.w.out, &logits)?;
        let enq_ms = t1.elapsed().as_secs_f64() * 1e3;
        let t2 = std::time::Instant::now();
        let lv = b.to_cpu_f32(&logits)?;
        let down_ms = t2.elapsed().as_secs_f64() * 1e3;
        if lv.len() != t * rows {
            return Err(BackendError::Shape(format!(
                "head_slice_topk_host: логитов {} != t·rows {}",
                lv.len(),
                t * rows
            )));
        }
        let base = (t - 1) * rows;
        let unpadded = (self.cfg.vocab_size_unpadded as usize).min(self.w.head_rows_total);
        let t3 = std::time::Instant::now();
        let pairs = Self::topk_pairs(
            &lv[base..base + rows],
            self.w.head_row_off,
            unpadded,
            64,
        );
        if dbg {
            eprintln!(
                "[head_slice] off={} rows={rows} up={up_ms:.2} enq={enq_ms:.2} down={down_ms:.2} topk={:.2} total={:.2}",
                self.w.head_row_off,
                t3.elapsed().as_secs_f64() * 1e3,
                t0.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok(pairs)
    }

    /// Голова конвейера (last shard) с распределением по EP-соседям:
    /// локальный срез lm_head считается параллельно с соседями, на выходе
    /// top-64 пар (lexical id в [0,unpadded), softcap-значения) + unpadded.
    pub fn head_topk_last(
        &self,
        st: &DeviceState,
        y: &Tensor,
        t: usize,
    ) -> Result<(Vec<(u32, f32)>, usize), BackendError> {
        let b = self.b;
        let e = self.cfg.embedding_length as usize;
        let nrm = self.stack_blocks(st, y, t, e)?;
        let q = &self.w.out_res_query;
        let nq = q.numel() / e;
        let mixed = self.take_mixed(&nrm, q, nq, e)?;
        let normed = b.zeros(vec![t, e])?;
        b.rmsnorm(&mixed, &self.w.out_norm, &normed, self.cfg.rms_eps)?;
        let rows = self.w.out.shape()[0];
        let dbg = std::env::var_os("INFER_EP_DBG").is_some();
        let th = std::time::Instant::now();
        let unpadded = (self.cfg.vocab_size_unpadded as usize).min(self.w.head_rows_total);
        let split = self.w.head_rows_total > rows || self.w.head_row_off != 0;
        let mut pairs: Vec<(u32, f32)> = Vec::new();
        if split {
            let Some(ep) = &self.ep else {
                return Err(BackendError::UnsupportedFormat(
                    "head_topk_last: голова разделена, но EP-клиент не подключён".into(),
                ));
            };
            let nh = b.to_cpu_f32(&normed)?;
            let local_logits = b.zeros(vec![t, rows])?;
            b.gemm_nt(&normed, &self.w.out, &local_logits)?;
            b.flush()?;
            let remote = ep.head_topk(&nh, t, e)?;
            let Some(remote) = remote else {
                return Err(BackendError::UnsupportedFormat(
                    "head_topk_last: EP-соседи не вернули вклады головы".into(),
                ));
            };
            let lv = b.to_cpu_f32(&local_logits)?;
            let base = (t - 1) * rows;
            pairs.extend(Self::topk_pairs(
                &lv[base..base + rows],
                self.w.head_row_off,
                unpadded,
                64,
            ));
            pairs.extend(remote);
        } else {
            let logits = b.zeros(vec![t, rows])?;
            b.gemm_nt(&normed, &self.w.out, &logits)?;
            let lv = b.to_cpu_f32(&logits)?;
            let base = (t - 1) * rows;
            pairs.extend(Self::topk_pairs(
                &lv[base..base + rows],
                self.w.head_row_off,
                unpadded,
                64,
            ));
        }
        pairs.retain(|p| (p.0 as usize) < unpadded);
        let mut pairs = Self::merge_top_pairs(pairs, 64);
        let sc = self.cfg.final_logit_softcapping;
        if sc > 0.0 {
            for p in pairs.iter_mut() {
                p.1 = sc * (p.1 / sc).tanh();
            }
        }
        if dbg {
            eprintln!(
                "[head_last] split={split} rows={rows} off={} pairs={} ms={:.2}",
                self.w.head_row_off,
                pairs.len(),
                th.elapsed().as_secs_f64() * 1e3
            );
        }
        Ok((pairs, unpadded))
    }

    /// Считает ТОЛЬКО свои слои `[lo, hi)` конвейера: вход — скрытое состояние
    /// от предыдущего узла (или эмбеддинги на первом), выход — состояние для
    /// следующего узла. Без lm_head (его делает последний узел через `head`).
    ///
    /// `carry_in` — входы block-start слоёв от предыдущих узлов (банк depth-mix
    /// стека): на границе шарда следующий узел обязан знать ВСЕ предыдущие
    /// block-start входы, иначе его depth-mix увидит неполный стек. На декоде
    /// это ~9 КБ на вектор — по NCM незаметно.
    ///
    /// Проходы 2–3 требуют банка состояний всех core-блоков, то есть обмена
    /// между узлами; пока шард работает в режиме одного прохода.
    pub fn forward_segment(
        &self,
        st: &mut DeviceState,
        x: &Tensor,
        pos0: usize,
        t: usize,
        carry_in: &[(usize, Tensor)],
    ) -> Result<Tensor, BackendError> {
        if self.passes > 1
            && self.lo < self.cfg.loop_end as usize
            && self.hi > self.cfg.loop_start as usize
        {
            return Err(BackendError::UnsupportedFormat(
                "шард конвейера: режимы 2–3 проходов требуют банка состояний между узлами \
                 (пока поддерживается 1 проход)"
                    .into(),
            ));
        }
        let start = self.cfg.loop_start as usize;
        let end = self.cfg.loop_end as usize;
        st.pos = pos0;
        // ВАЖНО: st.blocks наполняет сам `visit` (входы block-start слоёв,
        // `stack_push_dev`) — здесь ничего пушить нельзя, иначе стек depth-mix
        // задвоится и выход разойдётся с полной моделью.
        st.blocks.clear();
        // банк от предыдущих узлов: только их block-start входы
        for (layer, x) in carry_in {
            stack_push_dev(&mut st.blocks, *layer, x.clone());
        }
        st.bank_prev = None;
        // Дамп посещений сегмента (бисект кросс-драйверных расхождений):
        // тот же формат, что у forward_chunk — по одному e-вектору последней
        // позиции на посещение, файл перезаписывается каждым forward.
        let dump_path = std::env::var("INKLING_VISIT_DUMP").ok();
        let mut trace: Vec<f32> = Vec::new();
        let e_seg = self.cfg.embedding_length as usize;
        let rec = |x: &Tensor, tr: &mut Vec<f32>| -> Result<(), BackendError> {
            if dump_path.is_some() {
                let v = self.b.to_cpu_f32(x)?;
                tr.extend_from_slice(&v[(t - 1) * e_seg..t * e_seg]);
            }
            Ok(())
        };
        let mut cur = x.clone();
        for il in self.lo..self.hi.min(start) {
            cur = self.visit(st, il, il, 0, &cur, t, pos0, None)?;
            rec(&cur, &mut trace)?;
        }
        if self.lo < end && self.hi > start {
            for ip in self.lo.max(start)..self.hi.min(end) {
                cur = self.visit(st, ip, ip, 0, &cur, t, pos0, None)?;
                rec(&cur, &mut trace)?;
            }
        }
        for il in self.lo.max(end)..self.hi {
            cur = self.visit(st, il, il, 0, &cur, t, pos0, None)?;
            rec(&cur, &mut trace)?;
        }
        if let Some(p) = &dump_path {
            let mut bytes = Vec::with_capacity(trace.len() * 4);
            for v in &trace {
                bytes.extend_from_slice(&v.to_le_bytes());
            }
            let _ = std::fs::write(p, &bytes);
        }
        // Профиль стадий сегмента в лог узла (INKLING_PROF=1, диагностика:
        // синхронизация на границах стадий замедляет, это для замеров долей).
        if prof::enabled() {
            eprintln!(
                "PROF сегмент [{}..{}) t={t} pos0={pos0}:\n{}",
                self.lo,
                self.hi,
                prof::report()
            );
            prof::reset();
        }
        Ok(cur)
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
        // embedding_quant: упакованная IQ3_S-таблица деквантуется построчно
        // на устройстве (f32-таблица на OpenCL — 1,85 ГБ, неподъёмно для S21).
        b.embedding_quant(tokens, &self.w.embed, &y)?;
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
        let logits = self.finish_logits(logits, t, vocab)?;
        Ok(logits)
    }

    /// Хвост логитов: softcap + обрезка до неполного словаря. ОДНА
    /// реализация для полной модели (`forward_chunk`) и `head()` шарда:
    /// шард-копия без этих шагов давала на последнем узле цепочки логиты,
    /// отличные от полной модели (в т.ч. padded-строки словаря могли выиграть
    /// argmax) — шов цепочки расходился с оракулом.
    fn finish_logits(
        &self,
        logits: Tensor,
        t: usize,
        vocab: usize,
    ) -> Result<Tensor, BackendError> {
        let b = self.b;
        let unpadded = self.cfg.vocab_size_unpadded as usize;
        if self.cfg.final_logit_softcapping <= 0.0 && unpadded == vocab {
            return Ok(logits);
        }
        let lv = b.to_cpu_f32(&logits)?;
        let mut out = Vec::with_capacity(t * unpadded);
        for j in 0..t {
            let row = &lv[j * vocab..(j + 1) * vocab];
            let mut r: Vec<f32> = row[..unpadded].to_vec();
            if self.cfg.final_logit_softcapping > 0.0 {
                let sc = self.cfg.final_logit_softcapping;
                for v in r.iter_mut() {
                    *v = sc * (*v / sc).tanh();
                }
            }
            out.extend_from_slice(&r);
        }
        b.from_cpu_f32(&out, vec![t, unpadded])
    }

    /// Стек блоков + текущее состояние → `[ns, T, E]` (newest first), как в
    /// оракуле (`mix_states` сам разворачивает порядок). Сборку делает бэкенд
    /// (`inkling_stack_blocks`: на OpenCL — одно ядро вместо запуска на блок).
    pub(crate) fn stack_blocks(
        &self,
        st: &DeviceState,
        cur: &Tensor,
        t: usize,
        e: usize,
    ) -> Result<Tensor, BackendError> {
        self.b.inkling_stack_blocks(&st.blocks, cur, t, e)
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

    /// Одно посещение слоя (аналог `InklingModel::visit`). Публичный: это
    /// единица работы узла конвейера (host-оркестратор гоняет visit'ы сам).
    #[allow(clippy::too_many_arguments)]
    pub fn visit(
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
        let lw = &self.w.layers[phys - self.w.layer_base];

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
        let cross = msg.is_some() && pas > 0;
        let mut fused_norms = false;
        if phys > 0 {
            let rq = lw.attn_res_query.as_ref().ok_or_else(|| {
                BackendError::Shape(format!("Inkling: blk.{phys} без attn_res_query"))
            })?;
            let nq = rq.numel() / e;
            let rqv = rq.view(vec![nq, e]);
            // [nq, T, E]: 1 — q=k=v, 3 — три отдельных входа (pick — без видов).
            // На OpenCL depth-mix идёт ОДНИМ ядром прямо по блокам стека+cur.
            if !cross && (swa || nq >= 3) {
                // 20.12: без control-прохода depth-mix и входная норма — одним
                // ядром (mix_norm_fused): без отдельного запуска rmsnorm.
                if swa {
                    iq = self.b.inkling_mix_norm_stacked(
                        &st.blocks,
                        x,
                        &rqv,
                        0,
                        lw.attn_norm.as_ref().unwrap(),
                        cfg.rms_eps,
                    )?;
                    ik = iq.clone();
                    iv = iq.clone();
                } else {
                    iq = self.b.inkling_mix_norm_stacked(
                        &st.blocks,
                        x,
                        &rqv,
                        0,
                        lw.q_inp_norm.as_ref().unwrap(),
                        cfg.rms_eps,
                    )?;
                    ik = self.b.inkling_mix_norm_stacked(
                        &st.blocks,
                        x,
                        &rqv,
                        1,
                        lw.k_inp_norm.as_ref().unwrap(),
                        cfg.rms_eps,
                    )?;
                    iv = self.b.inkling_mix_norm_stacked(
                        &st.blocks,
                        x,
                        &rqv,
                        2,
                        lw.v_inp_norm.as_ref().unwrap(),
                        cfg.rms_eps,
                    )?;
                }
                fused_norms = true;
            } else {
                iq = self.b.inkling_mix_stacked(&st.blocks, x, &rqv, Some(0))?;
                ik = if nq >= 2 {
                    self.b.inkling_mix_stacked(&st.blocks, x, &rqv, Some(1))?
                } else {
                    iq.clone()
                };
                iv = if nq >= 3 {
                    self.b.inkling_mix_stacked(&st.blocks, x, &rqv, Some(2))?
                } else {
                    iq.clone()
                };
            }
        } else {
            iq = x.clone();
            ik = x.clone();
            iv = x.clone();
        }
        if let (Some((states, out)), true) = (&msg, pas > 0) {
            let lw_loop = &self.w.loops[phys - self.w.loop_base];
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
        if !fused_norms {
            if swa {
                let norm = lw.attn_norm.as_ref().unwrap();
                iq = self.rms(&iq, norm, t, e)?;
                if cross {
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
        }
        stage!(b, stage_t, "1_mix+norm");
        // ── проекции ──
        #[cfg(test)]
        let trace2 = std::env::var("INKLING_TRACE2").is_ok();
        #[cfg(not(test))]
        let trace2 = false;
        let kv_same = swa && !(msg.is_some() && pas > 0);
        // Раскладка слитного бандла внимания (см. `attn_bundle`).
        let b_sink_off = h * d + h * nr;
        let b_k_off = b_sink_off + h;
        let b_v_off = b_k_off + g;
        let b_total = b_v_off + g;
        let mut attn_src: Option<Tensor> = None;
        let mut attn_src_stride = 0usize;
        let mut attn_sink_off = b_sink_off;
        let mut q_opt: Option<Tensor> = None;
        let mut r_opt: Option<Tensor> = None;
        let mut kv_cache_done = false;
        let fused_attn = lw.attn_bundle.is_some();
        let (kc_opt, vc_opt, kstate, vstate): (Option<Tensor>, Option<Tensor>, Tensor, Tensor) =
            if let Some(bundle) = lw.attn_bundle.as_ref() {
            if kv_same {
                // SWA без cross: весь бандл (q,rel,sink,k,v) одним GEMM.
                let both = b.zeros(vec![t, b_total])?;
                b.gemm_nt(&iq, bundle, &both)?;
                attn_src_stride = b_total;
                attn_sink_off = b_sink_off;
                if !trace2 {
                    // 20.12: свёртка K/V + клип/rmsnorm + запись в KV-кэш
                    // одним ядром (минус два запуска на визит).
                    let (ks, vs) = b.inkling_conv_kv_post_cache(
                        &both,
                        b_k_off,
                        b_v_off,
                        b_total,
                        &lw.k_conv,
                        &lw.v_conv,
                        &st.conv[slot][0],
                        &st.conv[slot][1],
                        &self.ones,
                        &st.kv[slot].0,
                        &st.kv[slot].1,
                        hkv,
                        d,
                        pos0,
                        cfg.qk_clip,
                        cfg.rms_eps,
                    )?;
                    kv_cache_done = true;
                    attn_src = Some(both);
                    (None, None, ks, vs)
                } else {
                    let (kc, ks) = b.inkling_conv_off(
                        &both,
                        b_k_off,
                        b_total,
                        &lw.k_conv,
                        None,
                        &st.conv[slot][0],
                    )?;
                    let (vc, vs) = b.inkling_conv_off(
                        &both,
                        b_v_off,
                        b_total,
                        &lw.v_conv,
                        None,
                        &st.conv[slot][1],
                    )?;
                    attn_src = Some(both);
                    (Some(kc), Some(vc), ks, vs)
                }
            } else {
                // Срезы бандла: q‖rel‖sink от iq, k и v — от своих входов.
                let qrs_rows = b_k_off;
                let qrs = b.zeros(vec![t, qrs_rows])?;
                b.gemm_nt_rows(&iq, bundle, 0, qrs_rows, &qrs)?;
                let kp = b.zeros(vec![t, g])?;
                b.gemm_nt_rows(&ik, bundle, b_k_off, g, &kp)?;
                let vp = b.zeros(vec![t, g])?;
                b.gemm_nt_rows(&iv, bundle, b_v_off, g, &vp)?;
                let (kdyn, vdyn) = if swa {
                    (None, None)
                } else {
                    let kd = b.zeros(vec![t, k_conv * hkv])?;
                    b.gemm_nt(&ik, lw.k_conv_proj.as_ref().unwrap(), &kd)?;
                    let vd = b.zeros(vec![t, k_conv * hkv])?;
                    b.gemm_nt(&iv, lw.v_conv_proj.as_ref().unwrap(), &vd)?;
                    (Some(kd), Some(vd))
                };
                let (kc, kstate) =
                    b.inkling_conv(&kp, &lw.k_conv, kdyn.as_ref(), &st.conv[slot][0])?;
                let (vc, vstate) =
                    b.inkling_conv(&vp, &lw.v_conv, vdyn.as_ref(), &st.conv[slot][1])?;
                attn_src_stride = qrs_rows;
                attn_sink_off = b_sink_off;
                attn_src = Some(qrs);
                (Some(kc), Some(vc), kstate, vstate)
            }
        } else {
            // 08.12: q‖rel — ОДНИМ gemm. Слитная матрица есть только на
            // квантованных весах с равной шириной строки; иначе — два вызова.
            let (mut q, mut r) = if let Some(qrel) = lw.qrel.as_ref() {
                let both = b.zeros(vec![t, h * d + h * nr])?;
                b.gemm_nt(&iq, qrel, &both)?;
                // 16.12: оба клипа (q и rel) одним ядром
                b.inkling_clip_qr(
                    &both,
                    &lw.q_clip,
                    &lw.rel_clip,
                    h,
                    d,
                    nr,
                    cfg.qk_clip,
                    cfg.relative_clip,
                )?
            } else {
                let qp = b.zeros(vec![t, h * d])?;
                b.gemm_nt(&iq, &lw.attn_q, &qp)?;
                let rp = b.zeros(vec![t, h * nr])?;
                b.gemm_nt(&iq, &lw.attn_rel, &rp)?;
                (
                    b.inkling_clip_heads(&qp, Some(&lw.q_clip), h, d, cfg.qk_clip)?,
                    b.inkling_clip_heads(&rp, Some(&lw.rel_clip), h, nr, cfg.relative_clip)?,
                )
            };
            // ── проекции K/V + conv ──
            // 16.12: на SWA-слоях без кросс-прохода ik == iv == iq, поэтому k‖v
            // считаются ОДНИМ gemm по склеенной матрице (как q‖rel), а свёртки
            // читают свои окна (xoff 0 / g) прямо из слитного выхода.
            let (kc, vc, kstate, vstate) = if let (true, Some(kv)) = (kv_same, lw.kv.as_ref()) {
                let both = b.zeros(vec![t, 2 * g])?;
                b.gemm_nt(&iq, kv, &both)?;
                let (kc, kstate) =
                    b.inkling_conv_off(&both, 0, 2 * g, &lw.k_conv, None, &st.conv[slot][0])?;
                let (vc, vstate) =
                    b.inkling_conv_off(&both, g, 2 * g, &lw.v_conv, None, &st.conv[slot][1])?;
                (kc, vc, kstate, vstate)
            } else {
                let kp = b.zeros(vec![t, g])?;
                b.gemm_nt(&ik, &lw.attn_k, &kp)?;
                let vp = b.zeros(vec![t, g])?;
                b.gemm_nt(&iv, &lw.attn_v, &vp)?;
                // conv K/V (с динамическими кранами на full-слоях)
                let (kdyn, vdyn) = if swa {
                    (None, None)
                } else {
                    let kd = b.zeros(vec![t, k_conv * hkv])?;
                    b.gemm_nt(&ik, lw.k_conv_proj.as_ref().unwrap(), &kd)?;
                    let vd = b.zeros(vec![t, k_conv * hkv])?;
                    b.gemm_nt(&iv, lw.v_conv_proj.as_ref().unwrap(), &vd)?;
                    (Some(kd), Some(vd))
                };
                let (kc, kstate) =
                    b.inkling_conv(&kp, &lw.k_conv, kdyn.as_ref(), &st.conv[slot][0])?;
                let (vc, vstate) =
                    b.inkling_conv(&vp, &lw.v_conv, vdyn.as_ref(), &st.conv[slot][1])?;
                (kc, vc, kstate, vstate)
            };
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
            q_opt = Some(q);
            r_opt = Some(r);
            (Some(kc), Some(vc), kstate, vstate)
        };

        // ── KV-кэш: пост-обработка K/V и запись в кэш ──
        let s_now = pos0 + t;
        #[cfg(test)]
        let mut k_trace: Option<Tensor> = None;
        #[cfg(test)]
        let mut v_trace: Option<Tensor> = None;
        if !kv_cache_done {
            let (kck, vck) = &st.kv[slot];
            let kc = kc_opt.as_ref().expect("K/V без kc (kv_cache_done=false)");
            let vc = vc_opt.as_ref().expect("K/V без vc (kv_cache_done=false)");
            if trace2 {
                // Только для INKLING_TRACE2: прежний путь с промежуточными K/V.
                let (k, v) =
                    b.inkling_post_kv(kc, vc, &self.ones, hkv, d, cfg.qk_clip, cfg.rms_eps)?;
                let ksrc = k.view(vec![1, t, g]);
                let vsrc = v.view(vec![1, t, g]);
                b.kv_update2(kck, vck, &ksrc, &vsrc, pos0)?;
                #[cfg(test)]
                {
                    k_trace = Some(k);
                    v_trace = Some(v);
                }
            } else {
                // 20.12: клип K + rmsnorm V + запись в KV-кэш одним ядром.
                b.inkling_post_kv_cache(
                    kc,
                    vc,
                    &self.ones,
                    kck,
                    vck,
                    hkv,
                    d,
                    cfg.qk_clip,
                    cfg.rms_eps,
                    pos0,
                )?;
            }
        }
        let (kck, vck) = &st.kv[slot];

        stage!(b, stage_t, "2_proj+conv");
        // ── таблица относительных позиций + внимание ──
        let x_ext = if swa {
            cfg.sliding_window as usize
        } else {
            cfg.relative_extent as usize
        };
        let window = if swa {
            Some(cfg.sliding_window as usize)
        } else {
            None
        };
        let o = if fused_attn {
            let src = attn_src.as_ref().expect("fused_attn без attn_src");
            // tau full-слоёв считается прямо в ядре по формуле: раньше
            // from_cpu_f32(tau) был blocking-write посреди слоя и сливал
            // очередь GPU (полный drain на каждом full-слое).
            let tau_formula = if swa {
                None
            } else {
                Some((cfg.log_scale_alpha, cfg.log_scale_floor as f32))
            };
            let req = crate::backend::InklingAttnBundle {
                src,
                k: kck,
                v: vck,
                q_clip: &lw.q_clip,
                rel_clip: &lw.rel_clip,
                rel_bias: &lw.attn_rel_bias,
                tau: None,
                tau_formula,
                h,
                hkv,
                d,
                nr,
                x_ext,
                pos0,
                t,
                window,
                s_keys: s_now,
                srcstride: attn_src_stride,
                sink_off: attn_sink_off,
                tq: cfg.qk_clip,
                tr: cfg.relative_clip,
            };
            b.inkling_attn_bundle(&req)?
        } else {
            let q = q_opt.as_ref().expect("old путь без q");
            let r = r_opt.as_ref().expect("old путь без r");
            let sink = b.zeros(vec![t, h])?;
            b.gemm_nt(&iq, &lw.sink_proj, &sink)?;
            let table = b.inkling_rel_table(r, &lw.attn_rel_bias, &sink, nr, x_ext)?;
            let o = b.inkling_attn(
                q, kck, vck, &table, h, hkv, d, x_ext, pos0, t, window, s_now,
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
                    n(q),
                    n(q),
                    n(r),
                    k_trace.as_ref().map(&n).unwrap_or(0.0),
                    v_trace.as_ref().map(&n).unwrap_or(0.0),
                    n(&o),
                    n(&sink),
                    n(&table)
                );
            }
            o
        };
        stage!(b, stage_t, "3_attn");
        // ── выходной гейт + post-conv ──
        // 17.12: гейт внимания одним ядром (gemm + sigmoid-эпилог, без gate-буфера)
        let og = b.zeros(vec![t, h * d])?;
        b.gemm_nt_sigmul(&iq, &lw.attn_gate, &o, &og)?;
        // ── блок: первый слой блока не прибавляет остаток ──
        let block_start = phys.is_multiple_of(cfg.attn_res_block_size as usize);
        // 16.12: на остальных слоях остаток прибавляет ядро свёртки (conv+add).
        // 20.12: attn_output GEMM + post-conv на декоде — одним ядром.
        let (a, astate) = if block_start {
            b.gemm_nt_conv_add(
                &og,
                &lw.attn_output,
                &lw.attn_post_conv,
                &st.conv[slot][2],
                None,
            )?
        } else {
            b.gemm_nt_conv_add(
                &og,
                &lw.attn_output,
                &lw.attn_post_conv,
                &st.conv[slot][2],
                Some(x),
            )?
        };
        st.conv[slot][0] = kstate;
        st.conv[slot][1] = vstate;
        st.conv[slot][2] = astate;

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
        if block_start {
            stack_push_dev(&mut st.blocks, phys, x.clone());
        }
        let h_mid = a;

        stage!(b, stage_t, "4_attn_out");
        // ── FFN: mix → control → norm → MoE ──
        let mq = &lw.ffn_res_query;
        let nq = mq.numel() / e;
        let mut m_in;
        if msg.is_some() && pas > 0 {
            m_in = self.b.inkling_mix_stacked(
                &st.blocks,
                &h_mid,
                &mq.view(vec![nq, e]),
                Some(0),
            )?;
            let lw_loop = &self.w.loops[phys - self.w.loop_base];
            let bstates = msg.as_ref().unwrap();
            let msgs = self.messages(lw_loop, &bstates.0, &bstates.1, e, t)?;
            m_in = b.inkling_control(
                &m_in,
                &msgs[3],
                &lw_loop.ctrl_down[3],
                &lw_loop.ctrl_gain[3],
                &lw_loop.ctrl_forget[3],
            )?;
            m_in = self.rms(&m_in, &lw.ffn_norm, t, e)?;
        } else {
            // 20.12: без control-прохода depth-mix + ffn_norm одним ядром.
            m_in = self.b.inkling_mix_norm_stacked(
                &st.blocks,
                &h_mid,
                &mq.view(vec![nq, e]),
                0,
                &lw.ffn_norm,
                cfg.rms_eps,
            )?;
        }
        stage!(b, stage_t, "5_ffn_in");
        // 20.12: на декоде финал MoE (acc + post-conv с остатком) — одним
        // ядром; при отладочной трассе оставляем прежний путь.
        let post_fuse = if trace2 {
            None
        } else {
            Some((&lw.ffn_post_conv, &st.conv[slot][3], Some(&h_mid)))
        };
        let (f_moe, fstate_opt) =
            self.moe(lw, &m_in, s_exp, k_used, f, e, t, phys, post_fuse)?;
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
        let (y_out, fstate) = if let Some(fs) = fstate_opt {
            (f_moe, fs)
        } else {
            b.inkling_conv_add(
                &f_moe,
                &lw.ffn_post_conv,
                None,
                &st.conv[slot][3],
                Some(&h_mid),
            )?
        };
        st.conv[slot][3] = fstate;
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
    /// `post` — опциональный fused-финал `(w_conv, state, add)`: тогда выход
    /// сразу после post-conv (+остаток), а вторым элементом — новое состояние.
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
        layer: usize,
        post: Option<(&Tensor, &Tensor, Option<&Tensor>)>,
    ) -> Result<(Tensor, Option<Tensor>), BackendError> {
        let b = self.b;
        let cfg = &self.cfg;
        // EP: узел владеет только частью экспертов. Роутер по-прежнему видит
        // все s_exp (gate_inp полный), свои пары считаем локально, вклады
        // соседей (их диапазоны e_base) забираем через EpClient. Без клиента
        // — честный отказ: молча недосчитанный MoE хуже любого падения.
        if lw.n_local != s_exp {
            let Some(ep) = &self.ep else {
                return Err(BackendError::UnsupportedFormat(format!(
                    "EP: локальные эксперты [{},{}) из {s_exp}, а EP-клиент не \
                     подключён — либо полный диапазон, либо INFER_EP_PEER у соседей",
                    lw.e_base,
                    lw.e_base + lw.n_local
                )));
            };
            // 1) Роутер на хост: id нужны соседям. m_host всё равно нужен
            // для запроса к соседям, поэтому при наличии гостевых весов
            // роутер считаем на CPU из него — без GPU GEMM и лишнего readback.
            let dbg = std::env::var_os("INFER_EP_DBG").is_some();
            let t_mh = std::time::Instant::now();
            let m_host = b.to_cpu_f32(m_in)?;
            let mh_ms = t_mh.elapsed().as_secs_f64() * 1e3;
            let t_rt = std::time::Instant::now();
            let (ids, wts) = if lw.gate_inp_host.is_some() {
                self.moe_route_host(lw, &m_host, s_exp, k_used, f, t)?
            } else {
                self.moe_route(lw, m_in, s_exp, k_used, f, t)?
            };
            let rt_ms = t_rt.elapsed().as_secs_f64() * 1e3;
            // 2) Компактный взвешенный вклад: локальный счёт ставим в
            // очередь GPU, затем параллельно спрашиваем соседей (их
            // запросы идут в потоках) — сеть перекрывается с GPU.
            let t_loc = std::time::Instant::now();
            let local = moe_partial_sum_impl(
                b,
                &lw.gate_up_exps,
                &lw.down_exps,
                (lw.e_base, lw.e_base + lw.n_local),
                lw.gu_fmt,
                lw.gu_row_bytes,
                lw.dn_fmt,
                lw.dn_row_bytes,
                cfg.situ_beta,
                cfg.situ_linear_beta,
                m_in,
                &ids,
                &wts,
                k_used,
                f,
                e,
                t,
            )?;
            let loc_ms = t_loc.elapsed().as_secs_f64() * 1e3;
            // Отправляем локальные ядра в очередь устройства ДО сети: иначе
            // драйвер держит их до первого блокирующего вызова (upload
            // ответа), и локальный счёт не перекрывается с обменом.
            b.flush()?;
            let t_net = std::time::Instant::now();
            let remote_res = ep.partial_sum(layer, &ids, &wts, t, k_used, e, f, &m_host);
            let net_ms = t_net.elapsed().as_secs_f64() * 1e3;
            match remote_res {
                Ok(remote) => {
                    let out = match (local, remote) {
                        (Some(l), Some(r)) => {
                            if let Some((wc, state, add)) = post {
                                let (y, ns) =
                                    b.inkling_add_conv_add(&l, &r, wc, state, add)?;
                                Ok((y, Some(ns)))
                            } else {
                                let y = b.zeros(vec![t, e])?;
                                b.add(&l, &r, &y)?;
                                Ok((y, None))
                            }
                        }
                        (Some(l), None) => {
                            if let Some((wc, state, add)) = post {
                                let (y, ns) = b.inkling_conv_add(&l, wc, None, state, add)?;
                                Ok((y, Some(ns)))
                            } else {
                                Ok((l, None))
                            }
                        }
                        (None, Some(r)) => {
                            if let Some((wc, state, add)) = post {
                                let (y, ns) = b.inkling_conv_add(&r, wc, None, state, add)?;
                                Ok((y, Some(ns)))
                            } else {
                                Ok((r, None))
                            }
                        }
                        (None, None) => {
                            let z = b.zeros_clean(vec![t, e])?;
                            if let Some((wc, state, add)) = post {
                                let (y, ns) = b.inkling_conv_add(&z, wc, None, state, add)?;
                                Ok((y, Some(ns)))
                            } else {
                                Ok((z, None))
                            }
                        }
                    };
                    if dbg {
                        eprintln!(
                            "[ep_moe] layer={layer} t={t} mh={mh_ms:.2} rt={rt_ms:.2} loc={loc_ms:.2} net={net_ms:.2} tot={:.2}",
                            mh_ms + rt_ms + loc_ms + net_ms
                        );
                    }
                    return out;
                }
                Err(BackendError::UnsupportedFormat(_)) => {
                    // старый клиент/бэкенд: падаем на полный partials ниже
                }
                Err(err) => return Err(err),
            }
            // 2b) Старый путь (клиент без partial_sum): полный dn_batch
            // [t·k,e] с маской, чужие строки нулевые.
            let (mut sum, _mask) = moe_partial_impl(
                b,
                &lw.gate_up_exps,
                &lw.down_exps,
                (lw.e_base, lw.e_base + lw.n_local),
                lw.gu_fmt,
                lw.gu_row_bytes,
                lw.dn_fmt,
                lw.dn_row_bytes,
                cfg.situ_beta,
                cfg.situ_linear_beta,
                m_in,
                &ids,
                &wts,
                k_used,
                f,
                e,
                t,
            )?;
            // 3) Вклады соседей: детерминированный порядок суммирования —
            // их диапазоны идут по возрастанию e_base (контракт EpClient).
            if let Some(remote) = ep.partials(layer, &ids, &wts, t, k_used, e, f, m_in)? {
                let y = b.zeros(vec![t * k_used, e])?;
                b.add(&sum, &remote, &y)?;
                sum = y;
            }
            // 4) Взвешенная сумма слотов — как в обычном пути.
            let w_dev = b.from_cpu_f32(&wts, vec![t * k_used])?;
            return if let Some((wc, state, add)) = post {
                let (y, ns) =
                    b.inkling_moe_acc_conv_add(&sum, &w_dev, wc, state, add, t, k_used, e)?;
                Ok((y, Some(ns)))
            } else {
                Ok((b.inkling_moe_acc(&sum, &w_dev, t, k_used, e)?, None))
            };
        }
        // логиты роутера [T, S]
        let logits = b.zeros(vec![t, s_exp])?;
        b.gemm_nt(m_in, &lw.gate_inp, &logits)?;
        let ids = b.zeros(vec![t, k_used])?;
        let wts = b.zeros(vec![t, k_used])?;
        // Хост-роутер разрешён ТОЛЬКО бэкенду без устройства-роутера
        // (CPU-эталон отвечает UnsupportedFormat). Отказ ядра на GPU-бэкенде —
        // это отказ: тихо уйти считать на CPU нельзя (политика «без
        // CPU-фолбэков»). Раньше любая ошибка `.is_ok()` включала хост-путь.
        let dev_route = match b.inkling_route(
            &logits,
            lw.exp_probs_bias.as_ref(),
            &ids,
            &wts,
            k_used,
            cfg.expert_weights_scale,
        ) {
            Ok(()) => true,
            Err(BackendError::UnsupportedFormat(_)) => false,
            Err(e) => return Err(e),
        };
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
        let wts_dev = if dev_route {
            wts
        } else {
            b.from_cpu_f32(&_wts_v, vec![t, k_used])?
        };
        let ids_flat = ids.view(vec![n_pairs]);
        let w_flat = wts_dev.view(vec![n_pairs]);
        // 17.12: ids читаем на хост ОДИН раз на визит — оба вызова экспертов
        // получают готовый вектор (`inkling_experts_mv_q_host`); раньше второй
        // blocking-readback ids в down блокировал хост до конца gate_up.
        let ids_i32: Vec<i32> = if dev_route {
            let v = b.to_cpu_f32(&ids_flat)?;
            v.iter().map(|&x| x as i32).collect()
        } else {
            ids_v.iter().map(|&x| x as i32).collect()
        };
        if let Some(mut f) = expert_log() {
            use std::io::Write as _;
            let _ = writeln!(
                f,
                "V {layer} {t} {k_used} {}",
                ids_i32
                    .iter()
                    .map(|x| x.to_string())
                    .collect::<Vec<_>>()
                    .join(" ")
            );
        }
        let mut moe_t = std::time::Instant::now();
        if prof::enabled() {
            b.synchronize()?;
            moe_t = std::time::Instant::now();
        }
        stage!(b, moe_t, "6a_router");
        // gate/up: строка активации общая на токен (per_slot = false);
        // fmt=0 (f32) батчевое ядро тоже умеет — фолбэков нет.
        let gu_batch = b.inkling_experts_mv_q_host(
            m_in,
            &lw.gate_up_exps,
            &ids_i32,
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
        if let Some((wc, state, add)) = post {
            // 21.12: down-проекция + взвешенная сумма + post-conv одним
            // ядром на декоде (OpenCL IQ4_NL); прочие бэкенды — фолбэк.
            let (y, ns) = b.inkling_moe_down_final(
                &act,
                &lw.down_exps,
                &ids_i32,
                n_pairs,
                k_used,
                e,
                lw.dn_fmt,
                lw.dn_row_bytes,
                &w_flat,
                wc,
                state,
                add,
                t,
                k_used,
                e,
            )?;
            stage!(b, moe_t, "6d_down+acc");
            let _ = moe_t;
            return Ok((y, Some(ns)));
        }
        // down: у каждой пары своя строка активации (per_slot = true)
        let dn_batch = b.inkling_experts_mv_q_host(
            &act,
            &lw.down_exps,
            &ids_i32,
            n_pairs,
            k_used,
            e,
            true,
            lw.dn_fmt,
            lw.dn_row_bytes,
        )?;
        let out = b.inkling_moe_acc(&dn_batch, &w_flat, t, k_used, e)?;
        stage!(b, moe_t, "6d_down+acc");
        let _ = moe_t;
        Ok((out, None))
    }

    /// Маршрутизация MoE на ХОСТ: глобальные id топ-k и веса слотов.
    /// Нужна EP-оркестрации (id уходят соседям группы) и отладке; в обычном
    /// пути роутер остаётся на устройстве (два readback'а на визит дорого).
    pub fn moe_route(
        &self,
        lw: &DeviceLayer,
        m_in: &Tensor,
        s_exp: usize,
        k_used: usize,
        f: usize,
        t: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), BackendError> {
        let b = self.b;
        let cfg = &self.cfg;
        let logits = b.zeros(vec![t, s_exp])?;
        b.gemm_nt(m_in, &lw.gate_inp, &logits)?;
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
        let mut ids = Vec::with_capacity(t * k_used);
        let mut wts = Vec::with_capacity(t * k_used);
        let mut eids = Vec::with_capacity(k_used);
        let mut ews = Vec::with_capacity(k_used);
        for j in 0..t {
            mc.route_row_with_bias(
                &lv[j * s_exp..(j + 1) * s_exp],
                bv.as_ref().map(|v| &v[..]),
                &mut eids,
                &mut ews,
            );
            ids.extend(eids.iter().copied());
            wts.extend(ews.iter().copied());
        }
        Ok((ids, wts))
    }

    /// Маршрутизация MoE по уже скачанному вектору на хост (`m_host [t, e]`)
    /// и гостевым весам `gate_inp_host`. То же, что `moe_route`, но без
    /// GPU GEMM и двух blocking-readback'ов (logits и bias).
    #[allow(clippy::too_many_arguments)]
    pub fn moe_route_host(
        &self,
        lw: &DeviceLayer,
        m_host: &[f32],
        s_exp: usize,
        k_used: usize,
        f: usize,
        t: usize,
    ) -> Result<(Vec<u32>, Vec<f32>), BackendError> {
        let e = self.cfg.embedding_length as usize;
        if m_host.len() != t * e {
            return Err(BackendError::Shape(format!(
                "moe_route_host: m_host {} != t·e {}",
                m_host.len(),
                t * e
            )));
        }
        let hw = lw.gate_inp_host.as_ref().ok_or_else(|| {
            BackendError::UnsupportedFormat("moe_route_host: нет host-весов роутера".into())
        })?;
        if hw.len() != s_exp * e {
            return Err(BackendError::Shape(format!(
                "moe_route_host: gate_inp_host {} != s_exp·e {}",
                hw.len(),
                s_exp * e
            )));
        }
        let mut logits = vec![0f32; t * s_exp];
        for j in 0..t {
            let x = &m_host[j * e..(j + 1) * e];
            let y = &mut logits[j * s_exp..(j + 1) * s_exp];
            for (r, yr) in y.iter_mut().enumerate() {
                let w = &hw[r * e..(r + 1) * e];
                // 4 независимых аккумулятора: зависимая цепочка f32-сложения
                // в скалярном цикле упиралась в латентность (~1.0–1.9 мс на
                // слой у S21); ILP вчетверо короче.
                let mut a0 = 0f32;
                let mut a1 = 0f32;
                let mut a2 = 0f32;
                let mut a3 = 0f32;
                let mut i = 0usize;
                while i + 4 <= e {
                    a0 += x[i] * w[i];
                    a1 += x[i + 1] * w[i + 1];
                    a2 += x[i + 2] * w[i + 2];
                    a3 += x[i + 3] * w[i + 3];
                    i += 4;
                }
                let mut acc = (a0 + a1) + (a2 + a3);
                while i < e {
                    acc += x[i] * w[i];
                    i += 1;
                }
                *yr = acc;
            }
        }
        let mc = crate::moe::MoeConfig {
            n_expert: s_exp,
            n_expert_used: k_used,
            ffn_dim: f,
            gating: crate::moe::Gating::Sigmoid,
            norm_topk_prob: false,
            expert_weights_scale: self.cfg.expert_weights_scale,
            n_expert_groups: 0,
            n_group_used: 0,
            n_expert_shared: 0,
            shared_ffn: 0,
        };
        let mut ids = Vec::with_capacity(t * k_used);
        let mut wts = Vec::with_capacity(t * k_used);
        let mut eids = Vec::with_capacity(k_used);
        let mut ews = Vec::with_capacity(k_used);
        let bv = lw.exp_probs_bias_host.as_deref();
        for j in 0..t {
            mc.route_row_with_bias(
                &logits[j * s_exp..(j + 1) * s_exp],
                bv,
                &mut eids,
                &mut ews,
            );
            ids.extend(eids.iter().copied());
            wts.extend(ews.iter().copied());
        }
        Ok((ids, wts))
    }

    /// Применить MoE по ГОТОВЫМ (глобальным) id/весам — локальные эксперты
    /// слоя. Владелец визита складывает результат с партиалами соседей.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_apply(
        &self,
        lw: &DeviceLayer,
        m_in: &Tensor,
        ids: &[u32],
        wts: &[f32],
        k_used: usize,
        f: usize,
        e: usize,
        t: usize,
    ) -> Result<Tensor, BackendError> {
        let b = self.b;
        let n_pairs = t * k_used;
        if ids.len() != n_pairs || wts.len() != n_pairs {
            return Err(BackendError::Shape(format!(
                "moe_apply: ids {} / wts {} при t·k = {n_pairs}",
                ids.len(),
                wts.len()
            )));
        }
        let iv: Vec<f32> = ids.iter().map(|&i| i as f32).collect();
        let ids_dev = b.from_cpu_f32(&iv, vec![n_pairs])?;
        let w_dev = b.from_cpu_f32(wts, vec![n_pairs])?;
        let ids_flat = ids_dev.view(vec![n_pairs]);
        let w_flat = w_dev.view(vec![n_pairs]);
        let gu = b.inkling_experts_mv_q(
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
        let act = b.inkling_situ(&gu, f, self.cfg.situ_beta, self.cfg.situ_linear_beta)?;
        let dn = b.inkling_experts_mv_q(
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
        b.inkling_moe_acc(&dn, &w_flat, t, k_used, e)
    }

    /// ЧАСТИЧНЫЙ MoE для EP: считает вклад ТОЛЬКО своих экспертов
    /// `[e_base, e_base+n_local)`. Вход — готовые `ids`/`wts` владельца
    /// визита (глобальные id, `[t*k]`). Выход — `dn_batch [t*k, e]` и маска
    /// `[t*k]`: `true` — пара посчитана локально, `false` — нулевая строка
    /// (её вклад придёт от другого участника EP-группы).
    ///
    /// Ядра — те же, что у полного `moe()` (никаких новых шейдеров): чужие
    /// пары подменяются локальным id 0 и обнуляются после down-gemv. Для v1
    /// обнуление идёт через хост (37 КБ на визит) — потом уйдёт в ядро.
    #[allow(clippy::too_many_arguments)]
    pub fn moe_partial(
        &self,
        lw: &DeviceLayer,
        m_in: &Tensor,
        ids: &[u32],
        wts: &[f32],
        k_used: usize,
        f: usize,
        e: usize,
        t: usize,
    ) -> Result<(Tensor, Vec<bool>), BackendError> {
        moe_partial_impl(
            self.b,
            &lw.gate_up_exps,
            &lw.down_exps,
            (lw.e_base, lw.n_local),
            lw.gu_fmt,
            lw.gu_row_bytes,
            lw.dn_fmt,
            lw.dn_row_bytes,
            self.cfg.situ_beta,
            self.cfg.situ_linear_beta,
            m_in,
            ids,
            wts,
            k_used,
            f,
            e,
            t,
        )
    }
}

/// Тело частичного MoE без привязки к `DeviceLayer` — так его можно
/// проверить на срезах тензоров (тест EP-идентности) и переиспользовать
/// будущими путями (DP/батч).
#[allow(clippy::too_many_arguments)]
pub fn moe_partial_impl(
    b: &dyn Backend,
    gate_up_exps: &Tensor,
    down_exps: &Tensor,
    range: (usize, usize),
    gu_fmt: u32,
    gu_rb: usize,
    dn_fmt: u32,
    dn_rb: usize,
    situ_beta: f32,
    situ_linear_beta: f32,
    m_in: &Tensor,
    ids: &[u32],
    wts: &[f32],
    k_used: usize,
    f: usize,
    e: usize,
    t: usize,
) -> Result<(Tensor, Vec<bool>), BackendError> {
    let n_pairs = t * k_used;
    if ids.len() != n_pairs || wts.len() != n_pairs {
        return Err(BackendError::Shape(format!(
            "moe_partial: ids {} / wts {} при t·k = {n_pairs}",
            ids.len(),
            wts.len()
        )));
    }
    let (lo, hi) = range;
    let mut local = Vec::with_capacity(n_pairs);
    let mut mask = Vec::with_capacity(n_pairs);
    for &g in ids {
        let g = g as usize;
        let own = g >= lo && g < hi;
        mask.push(own);
        // Чужие пары считаем по локальному id 0 (безопасная строка) —
        // их строки всё равно обнулятся маской.
        local.push(if own { (g - lo) as f32 } else { 0.0 });
    }
    let ids_dev = b.from_cpu_f32(&local, vec![n_pairs])?;
    let gu = b.inkling_experts_mv_q(
        m_in,
        gate_up_exps,
        &ids_dev,
        n_pairs,
        k_used,
        2 * f,
        false,
        gu_fmt,
        gu_rb,
    )?;
    let act = b.inkling_situ(&gu, f, situ_beta, situ_linear_beta)?;
    let dn = b.inkling_experts_mv_q(
        &act, down_exps, &ids_dev, n_pairs, k_used, e, true, dn_fmt, dn_rb,
    )?;
    // Обнуляем строки чужих пар (v1: через хост, 37 КБ на визит).
    if mask.iter().any(|m| !m) {
        let mut host = b.to_cpu_f32(&dn)?;
        for (i, own) in mask.iter().enumerate() {
            if !own {
                for v in &mut host[i * e..(i + 1) * e] {
                    *v = 0.0;
                }
            }
        }
        let masked = b.from_cpu_f32(&host, vec![n_pairs, e])?;
        return Ok((masked, mask));
    }
    Ok((dn, mask))
}

/// Компактный взвешенный вклад своих экспертов (t≥1): считает только пары,
/// чьи глобальные id попали в `range`, и возвращает сумму
/// `Σ_s w_s · down_expert(ids_s)(act)` в виде `[t, e]` (None — своих пар нет).
/// Экономит и вычисления (m≈t·k·share/128 вместо t·k), и сеть (один вектор
/// [t,e] вместо dn_batch [t·k, e] с нулями).
#[allow(clippy::too_many_arguments)]
pub fn moe_partial_sum_impl(
    b: &dyn Backend,
    gate_up_exps: &Tensor,
    down_exps: &Tensor,
    range: (usize, usize),
    gu_fmt: u32,
    gu_rb: usize,
    dn_fmt: u32,
    dn_rb: usize,
    situ_beta: f32,
    situ_linear_beta: f32,
    m_in: &Tensor,
    ids: &[u32],
    wts: &[f32],
    k_used: usize,
    f: usize,
    e: usize,
    t: usize,
) -> Result<Option<Tensor>, BackendError> {
    if t == 0 || k_used == 0 {
        return Err(BackendError::Shape(format!(
            "moe_partial_sum: пустые t={t} k={k_used}"
        )));
    }
    let n_pairs = t * k_used;
    if ids.len() != n_pairs || wts.len() != n_pairs {
        return Err(BackendError::Shape(format!(
            "moe_partial_sum: ids {} / wts {} при t·k={n_pairs}",
            ids.len(),
            wts.len()
        )));
    }
    let (lo, hi) = range;
    let mut local_ids: Vec<i32> = Vec::new();
    let mut w_owned: Vec<f32> = Vec::new();
    let mut tok_of: Vec<usize> = Vec::new();
    for (p, &g) in ids.iter().enumerate() {
        let g = g as usize;
        if g >= lo && g < hi {
            local_ids.push((g - lo) as i32);
            w_owned.push(wts[p]);
            tok_of.push(p / k_used);
        }
    }
    let m = local_ids.len();
    if m == 0 {
        return Ok(None);
    }
    if t == 1 {
        // Веса заливаем ДО ядер: upload blocking, иначе он дождётся локальных
        // ядер и не даст перекрыть локальный счёт с сетевым обменом с соседями.
        let w_dev = b.from_cpu_f32(&w_owned, vec![m])?;
        let gu = b.inkling_experts_mv_q_host(
            m_in,
            gate_up_exps,
            &local_ids,
            m,
            m,
            2 * f,
            false,
            gu_fmt,
            gu_rb,
        )?;
        let act = b.inkling_situ(&gu, f, situ_beta, situ_linear_beta)?;
        let out = b.inkling_moe_down_sum(
            &act,
            down_exps,
            &local_ids,
            m,
            e,
            dn_fmt,
            dn_rb,
            &w_dev,
        )?;
        return Ok(Some(out));
    }
    // t>1: свои пары разрежены по токенам. Собираем строки активаций для
    // каждой своей пары (token_of[j] → строка m_in), считаем их одним
    // per-pair проходом и складываем обратно в [t,e] на хосте (m и e малы).
    let m_host = b.to_cpu_f32(m_in)?;
    if m_host.len() != t * e {
        return Err(BackendError::Shape(format!(
            "moe_partial_sum: m_in {} != t·e {}",
            m_host.len(),
            t * e
        )));
    }
    let mut a_owned = Vec::with_capacity(m * e);
    for &tok in &tok_of {
        a_owned.extend_from_slice(&m_host[tok * e..(tok + 1) * e]);
    }
    let a_dev = b.from_cpu_f32(&a_owned, vec![m, e])?;
    let gu = b.inkling_experts_mv_q_host(
        &a_dev,
        gate_up_exps,
        &local_ids,
        m,
        1,
        2 * f,
        false,
        gu_fmt,
        gu_rb,
    )?;
    let act = b.inkling_situ(&gu, f, situ_beta, situ_linear_beta)?;
    let dn = b.inkling_experts_mv_q_host(
        &act,
        down_exps,
        &local_ids,
        m,
        m,
        e,
        true,
        dn_fmt,
        dn_rb,
    )?;
    let vals = b.to_cpu_f32(&dn)?;
    if vals.len() != m * e {
        return Err(BackendError::Shape(format!(
            "moe_partial_sum: dn {} != m·e {}",
            vals.len(),
            m * e
        )));
    }
    let mut out = vec![0.0f32; t * e];
    for (j, &tok) in tok_of.iter().enumerate() {
        let w = w_owned[j];
        for i in 0..e {
            out[tok * e + i] += w * vals[j * e + i];
        }
    }
    Ok(Some(b.from_cpu_f32(&out, vec![t, e])?))
}

/// Экспертный тензор слоя на узле-соседе EP-группы: только `gate_up`/`down`
/// своего диапазона. Владелец визита присылает `ids`+`m_in`, сосед считает
/// свой вклад через [`moe_partial_impl`]. Attention/ffn соседу не нужны —
/// поэтому такой узел тратит память ТОЛЬКО на экспертов.
pub struct EpLayerExperts {
    /// Глобальный индекс слоя (`blk.{layer}.*`).
    pub layer: usize,
    pub gate_up_exps: Tensor,
    pub down_exps: Tensor,
    pub gu_fmt: u32,
    pub gu_row_bytes: usize,
    pub dn_fmt: u32,
    pub dn_row_bytes: usize,
    /// Глобальные границы локальных экспертов `[e_base, e_base+n_local)`.
    pub e_base: usize,
    pub n_local: usize,
    /// Ширина экспертного FFN (для форм партиалов).
    pub f: usize,
}

/// Загрузить эксперты ТОЛЬКО указанных слоёв и ТОЛЬКО диапазона
/// `[e_lo, e_hi)` — путь узла-соседа EP-группы.
pub fn load_ep_peer(
    b: &dyn Backend,
    cfg: &InklingConfig,
    wm: &crate::weights_map::WeightsMap<'_>,
    layers: &[usize],
    e_lo: usize,
    e_hi: usize,
) -> Result<Vec<EpLayerExperts>, BackendError> {
    let e = cfg.embedding_length as usize;
    let s_exp = cfg.expert_count as usize;
    if e_lo >= e_hi || e_hi > s_exp {
        return Err(BackendError::Shape(format!(
            "load_ep_peer: диапазон экспертов [{e_lo},{e_hi}) вне [0,{s_exp})"
        )));
    }
    let paged_slots: usize = std::env::var("INKLING_EXPERT_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    let gguf_path = std::env::var("INFER_PIPELINE_GGUF")
        .or_else(|_| std::env::var("INFER_INKLING_TEST_GGUF"))
        .ok();
    let mut out = Vec::with_capacity(layers.len());
    for &i in layers {
        if i >= cfg.block_count as usize {
            return Err(BackendError::Shape(format!(
                "load_ep_peer: слой {i} вне [0,{})",
                cfg.block_count
            )));
        }
        let f = cfg.expert_ff[i] as usize;
        let nm = |t: &str| format!("blk.{i}.{t}");
        let load = |name: &str, rows: usize, cols: usize| {
            let wt = wm
                .get(&nm(name))
                .ok_or_else(|| BackendError::Shape(format!("missing {}", nm(name))))?;
            let fmt = wt.format.quant_fmt_code().ok_or_else(|| {
                BackendError::UnsupportedFormat(format!(
                    "{}: формат {:?} без кода deq_elem",
                    nm(name),
                    wt.format
                ))
            })?;
            let rb = wt.format.row_bytes(cols);
            let (r0, r1) = (e_lo * rows * rb, e_hi * rows * rb);
            // f32 (фикстура/эталон) — обычный путь; квант — упакованными
            // строками, как в `exp()` у шарда. При заданном тире (слоты) —
            // paged-стор на срез экспертов [e_lo,e_hi) без резидентной копии.
            let plain = matches!(
                wt.format,
                crate::dtype::WeightFormat::Plain(crate::dtype::Dtype::F32)
            );
            let t = if !plain && paged_slots > 0 && gguf_path.is_some() {
                let p = gguf_path.as_ref().unwrap();
                let off = wt.offset + (e_lo * rows * rb) as u64;
                b.from_experts_paged(
                    std::path::Path::new(p),
                    off,
                    fmt,
                    rb,
                    vec![(e_hi - e_lo) * rows, cols],
                    e_hi - e_lo,
                    paged_slots,
                )?
            } else {
                let raw = wt.raw().get(r0..r1).ok_or_else(|| {
                    BackendError::Shape(format!(
                        "{}: срез [{e_lo},{e_hi}) вне тензора",
                        nm(name)
                    ))
                })?;
                if plain {
                    b.from_quantized(raw, vec![(e_hi - e_lo) * rows, cols], wt.format)?
                } else {
                    b.from_cpu_packed(raw, fmt, rb, vec![(e_hi - e_lo) * rows, cols])?
                }
            };
            Ok::<(Tensor, u32, usize), BackendError>((t, fmt, rb))
        };
        let (gu, gu_fmt, gu_rb) = load("ffn_gate_up_exps.weight", 2 * f, e)?;
        let (dn, dn_fmt, dn_rb) = load("ffn_down_exps.weight", e, f)?;
        out.push(EpLayerExperts {
            layer: i,
            gate_up_exps: gu,
            down_exps: dn,
            gu_fmt,
            gu_row_bytes: gu_rb,
            dn_fmt,
            dn_row_bytes: dn_rb,
            e_base: e_lo,
            n_local: e_hi - e_lo,
            f,
        });
    }
    Ok(out)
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
            // f32-фикстура: слитная матрица не строится (путь для тестов).
            qrel: None,
            kv: None,
            attn_bundle: None,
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
            gate_inp_host: Some(l.gate_inp.clone()),
            exp_probs_bias: match &l.exp_probs_bias {
                Some(v) => Some(up(v, s_exp, 1)?),
                None => None,
            },
            exp_probs_bias_host: l.exp_probs_bias.clone(),
            gate_up_exps: up(&l.gate_up_exps, s_exp * 2 * f, e)?,
            down_exps: up(&l.down_exps, s_exp * e, f)?,
            gu_fmt: 0,
            gu_row_bytes: 4 * e,
            dn_fmt: 0,
            dn_row_bytes: 4 * f,
            e_base: 0,
            n_local: s_exp,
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
        layer_base: 0,
        loop_base: cfg.loop_start as usize,
        head_row_off: 0,
        head_rows_total: cfg.vocab_size as usize,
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
    load_device_range(b, cfg, wm, 0, cfg.block_count as usize)
}

/// Доступная память из `/proc/meminfo` (кБ). На телефоне GPU делит RAM с
/// системой, поэтому бюджет считаем по ней.
fn mem_available_kb() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.split_whitespace().next()?.parse().ok()?;
            return Some(kb);
        }
    }
    None
}

/// Оценка того, что шард положит в память устройства: не-экспертные тензоры
/// диапазона + (для экспертов) либо слоты тира, либо весь слой.
fn estimate_shard_bytes(
    cfg: &InklingConfig,
    wm: &crate::weights_map::WeightsMap<'_>,
    lo: usize,
    hi: usize,
    paged_slots: usize,
) -> u64 {
    let mut total = 0u64;
    let in_range = |name: &str| -> bool {
        if let Some(rest) = name.strip_prefix("blk.") {
            let idx: usize = rest
                .split('.')
                .next()
                .and_then(|s| s.parse().ok())
                .unwrap_or(usize::MAX);
            idx >= lo && idx < hi
        } else {
            // не-слоевые тензоры (эмбеддинги, lm_head) — только на своих шардах
            name.starts_with("token_embd") && lo == 0
                || name.starts_with("output") && hi == cfg.block_count as usize
        }
    };
    for wt in &wm.tensors {
        if !in_range(&wt.name) {
            continue;
        }
        let raw = wt.raw().len() as u64;
        if wt.name.contains("_exps.weight") && paged_slots > 0 {
            let e_total = cfg.expert_count as u64;
            let blob = raw / e_total.max(1);
            total += (blob * paged_slots.min(e_total as usize) as u64).min(raw);
        } else {
            total += raw;
        }
    }
    total
}

/// Сброс page cache прочитанного диапазона GGUF (Linux/Android). На телефоне
/// GPU-буферы и кэш файла едят одну и ту же RAM: без этого ~2 ГБ кэша весов
/// поверх GPU-аллокаций сажают узел в reclaim-трэш (фриз во время загрузки —
/// Пиксель 01.12, дважды). POSIX_FADV_DONTNEED роняет чистые страницы файла,
/// включая замапленные; мапа остаётся валидной (повторное чтение — рефорт).
#[cfg(any(target_os = "linux", target_os = "android"))]
fn drop_page_cache_range(f: Option<&std::fs::File>, off: u64, len: usize) {
    if let Some(f) = f {
        use std::os::unix::io::AsRawFd;
        const POSIX_FADV_DONTNEED: i32 = 4;
        // Ошибки игнорируем намеренно: сброс кэша — оптимизация, не инвариант.
        let _ = unsafe {
            libc::posix_fadvise(
                f.as_raw_fd(),
                off as libc::off_t,
                len as libc::off_t,
                POSIX_FADV_DONTNEED,
            )
        };
    }
}

#[cfg(not(any(target_os = "linux", target_os = "android")))]
fn drop_page_cache_range(_f: Option<&std::fs::File>, _off: u64, _len: usize) {}

/// Загрузка ШАРДА модели: только слои `[lo, hi)`. Эмбеддинги грузятся на
/// первом шарде, lm_head — на последнем; цикловые тензоры ядра — если ядро
/// попадает в диапазон. Это единица раскладки по узлам (этап 3.6).
pub fn load_device_range(
    b: &dyn Backend,
    cfg: &InklingConfig,
    wm: &crate::weights_map::WeightsMap<'_>,
    lo: usize,
    hi: usize,
) -> Result<DeviceWeights, BackendError> {
    if lo >= hi || hi > cfg.block_count as usize {
        return Err(BackendError::Shape(format!(
            "load_device_range: диапазон [{lo}, {hi}) вне [0, {}]",
            cfg.block_count
        )));
    }
    let paged_slots: usize = std::env::var("INKLING_EXPERT_SLOTS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(0);
    // Бюджет: не даём узлу уйти в OOM (на телефоне GPU ест ту же RAM).
    if std::env::var("INFER_MEM_FORCE").is_err() {
        let need = estimate_shard_bytes(cfg, wm, lo, hi, paged_slots);
        if let Some(avail_kb) = mem_available_kb() {
            let avail = avail_kb * 1024;
            // запас 35 % на KV, контексты, программы и систему
            if need > avail / 100 * 65 {
                return Err(BackendError::UnsupportedFormat(format!(
                    "шард [{lo},{hi}) требует ≈{:.2} ГБ, доступно {:.2} ГБ (бюджет 65 %) — \
                     уменьшите диапазон слоёв, включите INKLING_EXPERT_SLOTS или INFER_MEM_FORCE=1",
                    need as f64 / 1e9,
                    avail as f64 / 1e9
                )));
            }
        }
    }
    let e = cfg.embedding_length as usize;
    let has_embed = lo == 0;
    let has_head = hi == cfg.block_count as usize;
    // fd GGUF для сброса page cache по диапазонам (тот же путь, что у
    // дискового тира экспертов; нет пути — сброс тихо отключён).
    let fadvise_file = std::env::var("INFER_INKLING_TEST_GGUF")
        .or_else(|_| std::env::var("INFER_PIPELINE_GGUF"))
        .ok()
        .and_then(|p| std::fs::File::open(p).ok());
    // Не-экспертный тензор: нативный квант через upload_q (Q8_0 → int8,
    // Q4_K/Q6_K/… → свои ядра, остальное — деквант в f32).
    let q = |name: &str, rows: usize, cols: usize| -> Result<Tensor, BackendError> {
        let t = crate::qwen3::Qwen3Model::upload_q(b, wm, name, vec![rows, cols])?;
        if let Some(wt) = wm.get(name) {
            drop_page_cache_range(fadvise_file.as_ref(), wt.offset, wt.raw().len());
        }
        Ok(t)
    };
    // Тензор ОСТАЁТСЯ УПАКОВАННЫМ в VRAM как есть: нужен для таблицы
    // эмбеддингов, которую читает embedding_quant. upload_q здесь не годится —
    // он для token_embd гонит f32-копию (1,85 ГБ) стримом, и первый шард на
    // S21 (8 ГБ) уходил из-за неё в ребут (04.12). Именно
    // `from_quantized_rowmajor`: обычный `from_quantized` для Q4_K/Q6_K/Q8_0
    // перекладывает суперблоки под GEMM (kb-major), и построчный gather
    // эмбеддингов читал бы мусор (CUDA-падение 11.12).
    let q_packed = |name: &str, rows: usize, cols: usize| -> Result<Tensor, BackendError> {
        let wt = wm
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("missing {name}")))?;
        let t = b.from_quantized_rowmajor(wt.raw(), vec![rows, cols], wt.format)?;
        drop_page_cache_range(fadvise_file.as_ref(), wt.offset, wt.raw().len());
        Ok(t)
    };
    // Тензоры, которые читают НЕ-gemm опы (нормы, гейты цикла, клипы,
    // свёртки, depth-mix запросы) обязаны быть f32: опа конвертирует их в
    // host-эмуляциях или читает element-wise. Квант там недопустим.
    let f32t = |name: &str, rows: usize, cols: usize| -> Result<Tensor, BackendError> {
        let wt = wm
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("missing {name}")))?;
        let t = b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![rows, cols]);
        drop_page_cache_range(fadvise_file.as_ref(), wt.offset, wt.raw().len());
        t
    };
    // Экспертный тензор: плоский [E·rows, cols] в родном формате + метаданные
    // для квантованного gemv (fmt, байт-на-строку).
    // EP: диапазон экспертов узла `INKLING_EXPERT_RANGE=lo,hi` (глобальные id).
    // По умолчанию — все. Загрузка идёт СРЕЗОМ СЫРЫХ БАЙТОВ: строка эксперта
    // в файле непрерывна, поэтому срез `[lo*rows*rb, hi*rows*rb)` — ровно
    // тензор локального диапазона, без декванта чужих экспертов.
    let ep_range = |n_exp: usize| -> (usize, usize) {
        let raw = std::env::var("INKLING_EXPERT_RANGE").ok();
        let Some(s) = raw else {
            return (0, n_exp);
        };
        let mut it = s.split(',').filter_map(|x| x.trim().parse::<usize>().ok());
        match (it.next(), it.next()) {
            (Some(lo), Some(hi)) if lo < hi && hi <= n_exp => (lo, hi),
            _ => (0, n_exp),
        }
    };
    let exp = |name: &str,
               n_exp: usize,
               rows: usize,
               cols: usize|
     -> Result<(Tensor, u32, usize, usize, usize), BackendError> {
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
        let paged = !plain_f32 && paged_slots > 0 && gguf_path.is_some();
        let (e_lo, e_hi) = ep_range(n_exp);
        let n_loc = e_hi - e_lo;
        if e_lo != 0 || n_loc != n_exp {
            // Локальный диапазон экспертов: срез СЫРЫХ БАЙТОВ тензора
            // (строки эксперта непрерывны), без декванта чужих. При тире —
            // paged-стор на этот срез (n_experts = n_loc, offset сдвинут).
            let t = if !plain_f32 && paged_slots > 0 && gguf_path.is_some() {
                let p = gguf_path.as_ref().unwrap();
                let off = wt.offset + (e_lo * rows * rb) as u64;
                b.from_experts_paged(
                    std::path::Path::new(p),
                    off,
                    fmt,
                    rb,
                    vec![n_loc * rows, cols],
                    n_loc,
                    paged_slots,
                )?
            } else {
                let (r0, r1) = (e_lo * rows * rb, e_hi * rows * rb);
                let raw = wt.raw().get(r0..r1).ok_or_else(|| {
                    BackendError::Shape(format!(
                        "{name}: срез экспертов [{e_lo},{e_hi}) вне тензора ({} Б, rb={rb})",
                        wt.raw().len()
                    ))
                })?;
                let t = b.from_cpu_packed(raw, fmt, rb, vec![n_loc * rows, cols])?;
                drop_page_cache_range(fadvise_file.as_ref(), wt.offset, wt.raw().len());
                t
            };
            return Ok((t, fmt, rb, e_lo, n_loc));
        }
        let t = if paged && let Some(p) = &gguf_path {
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
        // Полная загрузка экспертов читает весь диапазон файла — кэш роняем.
        // Paged-ветка файл целиком не читает (pread в LRU-слоты по требованию).
        if !paged {
            drop_page_cache_range(fadvise_file.as_ref(), wt.offset, wt.raw().len());
        }
        Ok((t, fmt, rb, 0, n_exp))
    };

    let mut layers = Vec::with_capacity(hi - lo);
    for i in lo..hi {
        let i = i as u32;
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
        let (gu, gu_fmt, gu_rb, e_base, n_local) =
            exp(&nm("ffn_gate_up_exps.weight"), s_exp, 2 * f, e)?;
        let (dn, dn_fmt, dn_rb, _, _) = exp(&nm("ffn_down_exps.weight"), s_exp, e, f)?;
        let gate_inp = q(&nm("ffn_gate_inp.weight"), s_exp, e)?;
        let gate_inp_host = wm
            .get(&nm("ffn_gate_inp.weight"))
            .map(|wt| crate::weights_map::dequant_f32(wt));
        let exp_probs_bias_host = wm
            .get(&nm("exp_probs_b.bias"))
            .map(|wt| crate::weights_map::dequant_f32(wt));
        // 20.12: слитная проекция внимания q‖rel‖sink‖k‖v. На OpenCL все
        // пять — Q8_0 с общей шириной строки; склейка сырых байтов даёт одну
        // матрицу, из которой q/rel/sink/k/v читаются срезами строк. На
        // SWA без cross весь бандл считается ОДНИМ gemm, а fused-attention
        // читает сырые q/rel/sink прямо из выхода.
        let attn_bundle = if b.supports_attn_bundle() {
            let names = [
                nm("attn_q.weight"),
                nm("attn_rel.weight"),
                nm("attn_sink_proj.weight"),
                nm("attn_k.weight"),
                nm("attn_v.weight"),
            ];
            let rows = [h * d, h * nr, h, hkv * d, hkv * d];
            let wts: Vec<_> = names.iter().map(|n| wm.get(n)).collect();
            let ok = wts.iter().enumerate().all(|(k, w)| {
                w.is_some_and(|w| {
                    w.format == crate::dtype::WeightFormat::Q8_0
                        && w.raw().len() == rows[k] * e / 32 * 34
                })
            });
            if ok {
                let mut bytes = Vec::with_capacity(rows.iter().sum::<usize>() * e / 32 * 34);
                for w in wts.iter().flatten() {
                    bytes.extend_from_slice(w.raw());
                    drop_page_cache_range(fadvise_file.as_ref(), w.offset, w.raw().len());
                }
                let total: usize = rows.iter().sum();
                b.from_cpu_packed(&bytes, 1, e / 32 * 34, vec![total, e])
                    .ok()
            } else {
                None
            }
        } else {
            None
        };
        let use_bundle = attn_bundle.is_some();
        // 08.12: слитная q‖rel. Склейка валидна только при ОДНОМ квант-формате
        // и одинаковой ширине строки: строки row-major, поэтому конкатенация
        // сырых байтов = матрица [(h·d + h·nr), e] того же формата.
        let qrel = if use_bundle {
            None
        } else {
            let (an, rn) = (nm("attn_q.weight"), nm("attn_rel.weight"));
            match (wm.get(&an), wm.get(&rn)) {
                (Some(qa), Some(qr)) if qa.format == qr.format => {
                    let rb = qa.format.row_bytes(e);
                    match qa.format.quant_fmt_code() {
                        Some(code) if rb > 0 => {
                            let mut bytes = Vec::with_capacity(qa.raw().len() + qr.raw().len());
                            bytes.extend_from_slice(qa.raw());
                            bytes.extend_from_slice(qr.raw());
                            b.from_cpu_packed(&bytes, code, rb, vec![h * d + h * nr, e])
                                .ok()
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        // 16.12: слитная k‖v тем же приёмом; на SWA-слоях (20 из 24) в
        // однопассовом режиме ik == iv == iq — один gemm вместо двух.
        let kv = if use_bundle {
            None
        } else {
            let (kn, vn) = (nm("attn_k.weight"), nm("attn_v.weight"));
            match (wm.get(&kn), wm.get(&vn)) {
                (Some(ka), Some(kv_)) if ka.format == kv_.format => {
                    let rb = ka.format.row_bytes(e);
                    match ka.format.quant_fmt_code() {
                        Some(code) if rb > 0 => {
                            let mut bytes = Vec::with_capacity(ka.raw().len() + kv_.raw().len());
                            bytes.extend_from_slice(ka.raw());
                            bytes.extend_from_slice(kv_.raw());
                            b.from_cpu_packed(&bytes, code, rb, vec![2 * hkv * d, e])
                                .ok()
                        }
                        _ => None,
                    }
                }
                _ => None,
            }
        };
        layers.push(DeviceLayer {
            attn_q: if use_bundle || qrel.is_some() {
                b.zeros(vec![1, 1])?
            } else {
                q(&nm("attn_q.weight"), h * d, e)?
            },
            attn_k: if use_bundle {
                b.zeros(vec![1, 1])?
            } else {
                q(&nm("attn_k.weight"), hkv * d, e)?
            },
            attn_v: if use_bundle {
                b.zeros(vec![1, 1])?
            } else {
                q(&nm("attn_v.weight"), hkv * d, e)?
            },
            attn_output: q(&nm("attn_output.weight"), e, h * d)?,
            attn_gate: q(&nm("attn_gate.weight"), h * d, e)?,
            attn_rel: if use_bundle || qrel.is_some() {
                b.zeros(vec![1, 1])?
            } else {
                q(&nm("attn_rel.weight"), h * nr, e)?
            },
            qrel,
            kv,
            attn_bundle,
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
            sink_proj: if use_bundle {
                b.zeros(vec![1, 1])?
            } else {
                q(&nm("attn_sink_proj.weight"), h, e)?
            },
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
            gate_inp_host,
            exp_probs_bias: {
                let wt = wm.get(&nm("exp_probs_b.bias")).ok_or_else(|| {
                    BackendError::Shape(format!("missing {}", nm("exp_probs_b.bias")))
                })?;
                Some(b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![s_exp])?)
            },
            exp_probs_bias_host,
            gate_up_exps: gu,
            down_exps: dn,
            gu_fmt,
            gu_row_bytes: gu_rb,
            dn_fmt,
            dn_row_bytes: dn_rb,
            e_base,
            n_local,
        });
    }
    let rank = cfg.gate_rank as usize;
    let mut loops = Vec::with_capacity(cfg.loop_len() as usize);
    if cfg.loop_count > 1 {
        let clo = (cfg.loop_start as usize).max(lo);
        let chi = (cfg.loop_end as usize).min(hi);
        for i in clo as u32..chi as u32 {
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
    let loop_base = (cfg.loop_start as usize).max(lo);
    // Распределённая голова: INFER_HEAD_RANGE=start,end — этот узел держит
    // срез строк output.weight [start,end) (в узлах покрывается весь словарь).
    let head_range: Option<(usize, usize)> = match std::env::var("INFER_HEAD_RANGE") {
        Ok(v) if !v.trim().is_empty() => {
            let mut it = v.split(',').filter_map(|x| x.trim().parse::<usize>().ok());
            match (it.next(), it.next()) {
                (Some(a), Some(b)) if a < b && b <= vocab => Some((a, b)),
                _ => {
                    return Err(BackendError::Shape(format!(
                        "INFER_HEAD_RANGE={v}: жду start,end в пределах [0,{vocab})"
                    )));
                }
            }
        }
        _ => None,
    };
    let head_row_off = head_range.map(|(a, _)| a).unwrap_or(0);
    let head_rows_total = vocab;
    let q_head = |name: &str, off: usize, rows: usize, cols: usize| -> Result<Tensor, BackendError> {
        let wt = wm
            .get(name)
            .ok_or_else(|| BackendError::Shape(format!("missing {name}")))?;
        let rb = wt.format.row_bytes(cols);
        let raw = wt.raw();
        let s = off * rb;
        let end = (off + rows) * rb;
        let slice = raw.get(s..end).ok_or_else(|| {
            BackendError::Shape(format!(
                "{name}: срез строк [{off},{}) вне тензора ({} Б, rb={rb})",
                off + rows,
                raw.len()
            ))
        })?;
        let t = b.from_quantized(slice, vec![rows, cols], wt.format)?;
        drop_page_cache_range(fadvise_file.as_ref(), wt.offset, wt.raw().len());
        Ok(t)
    };
    // эмбеддинги нужны только первому шарду, lm_head — только последнему
    // (или всем узлам при распределённой голове).
    let dummy =
        |rows: usize, cols: usize| -> Result<Tensor, BackendError> { b.zeros(vec![rows, cols]) };
    Ok(DeviceWeights {
        embed: if has_embed {
            // Квантованная таблица — упакованной (embedding_quant деквантует
            // строки ядром); f32-таблица (фикстуры/тесты) — прежним путём.
            match wm.get("token_embd.weight").map(|w| w.format) {
                Some(f) if !matches!(f, crate::dtype::WeightFormat::Plain(_)) => {
                    q_packed("token_embd.weight", vocab, e)?
                }
                _ => q("token_embd.weight", vocab, e)?,
            }
        } else {
            dummy(1, e)?
        },
        embed_norm: if has_embed {
            f32t("token_embd_norm.weight", e, 1)?
        } else {
            dummy(1, 1)?
        },
        // lm_head — полный (padded) словарь или срез при INFER_HEAD_RANGE.
        out: if let Some((a, b)) = head_range {
            q_head("output.weight", a, b - a, e)?
        } else if has_head {
            q("output.weight", vocab, e)?
        } else {
            dummy(1, e)?
        },
        out_norm: if has_head {
            f32t("output_norm.weight", e, 1)?
        } else {
            dummy(1, 1)?
        },
        out_res_query: if has_head {
            let wt = wm.get("output_res_query.weight").unwrap();
            let nq = (wt.numel() as usize) / e;
            b.from_cpu_f32(&crate::weights_map::dequant_f32(wt), vec![nq, e])?
        } else {
            dummy(1, e)?
        },
        layers,
        loops,
        layer_base: lo,
        loop_base,
        head_row_off,
        head_rows_total,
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

    #[test]
    fn ep_partials_sum_to_full() {
        // Идентичность EP: dn([0,4)) + dn([4,8)) == dn([0,8)) построчно.
        // Это и есть гейт шардинга экспертов — если он держится, обмен
        // партиалами по сети ничего не меняет в математике.
        let (cfg, w) = fixture();
        let b = CpuBackend;
        let e = cfg.embedding_length as usize;
        let f = cfg.expert_ff[0] as usize;
        let s_exp = cfg.expert_count as usize;
        let k = cfg.expert_used_count as usize;
        let t = 2;
        let dw = upload_from_host(&b, &cfg, &w).unwrap();
        let dev = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
        let lw = &dev.w.layers[0];
        let (gu, dn) = (
            b.to_cpu_f32(&lw.gate_up_exps).unwrap(),
            b.to_cpu_f32(&lw.down_exps).unwrap(),
        );
        // Вход [t, e] — детерминированные значения.
        let m_in_v: Vec<f32> = (0..t * e).map(|i| ((i * 37 % 101) as f32) * 0.01).collect();
        let m_in = b.from_cpu_f32(&m_in_v, vec![t, e]).unwrap();
        // id/веса: по паре (t·k), накрывающие оба диапазона.
        let ids: Vec<u32> = (0..t * k).map(|i| ((i * 3) % s_exp) as u32).collect();
        let wts: Vec<f32> = (0..t * k).map(|i| 0.1 + (i as f32) * 0.01).collect();
        let half = s_exp / 2;
        let mk = |lo: usize, hi: usize| -> (Tensor, Tensor) {
            let gu_s = gu[lo * 2 * f * e..hi * 2 * f * e].to_vec();
            let dn_s = dn[lo * e * f..hi * e * f].to_vec();
            (
                b.from_cpu_f32(&gu_s, vec![(hi - lo) * 2 * f, e]).unwrap(),
                b.from_cpu_f32(&dn_s, vec![(hi - lo) * e, f]).unwrap(),
            )
        };
        let run = |range: (usize, usize), gut: &Tensor, dnt: &Tensor| {
            moe_partial_impl(
                &b,
                gut,
                dnt,
                range,
                0,
                4 * e,
                0,
                4 * f,
                1.5,
                1.2,
                &m_in,
                &ids,
                &wts,
                k,
                f,
                e,
                t,
            )
            .unwrap()
        };
        let d_full = b
            .to_cpu_f32(&run((0, s_exp), &lw.gate_up_exps, &lw.down_exps).0)
            .unwrap();
        let (ga, da) = mk(0, half);
        let (gb, db) = mk(half, s_exp);
        let (ra, ma) = run((0, half), &ga, &da);
        let (rb_, mb) = run((half, s_exp), &gb, &db);
        let va = b.to_cpu_f32(&ra).unwrap();
        let vb = b.to_cpu_f32(&rb_).unwrap();
        // Маски дополняют друг друга и покрывают всё.
        for i in 0..t * k {
            assert_ne!(ma[i], mb[i], "пара {i}: маски должны дополнять друг друга");
        }
        let worst = (0..t * k * e)
            .map(|i| (va[i] + vb[i] - d_full[i]).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-6, "Σ партиалов ≠ полный MoE: Δ = {worst}");
    }

    #[test]
    fn ep_partial_sums_sum_to_full() {
        // Компактный EP-вклад (t=1 и t>1): Σ по диапазонам w_s·down_s(act_s)
        // == полный MoE [t,e] (эквивалент старого dn_batch-обмена, но без
        // чужих пар и без [t·k,e] на проводе).
        let (cfg, w) = fixture();
        let b = CpuBackend;
        let e = cfg.embedding_length as usize;
        let f = cfg.expert_ff[0] as usize;
        let s_exp = cfg.expert_count as usize;
        let k = cfg.expert_used_count as usize;
        let dw = upload_from_host(&b, &cfg, &w).unwrap();
        let dev = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
        let lw = &dev.w.layers[0];
        let gu = b.to_cpu_f32(&lw.gate_up_exps).unwrap();
        let dn = b.to_cpu_f32(&lw.down_exps).unwrap();
        let third = s_exp / 3;
        let ranges = vec![(0, third), (third, 2 * third), (2 * third, s_exp)];
        let parts: Vec<(Tensor, Tensor)> = ranges
            .iter()
            .map(|&(lo, hi)| {
                let gu_s = gu[lo * 2 * f * e..hi * 2 * f * e].to_vec();
                let dn_s = dn[lo * e * f..hi * e * f].to_vec();
                (
                    b.from_cpu_f32(&gu_s, vec![(hi - lo) * 2 * f, e]).unwrap(),
                    b.from_cpu_f32(&dn_s, vec![(hi - lo) * e, f]).unwrap(),
                )
            })
            .collect();
        for t in [1usize, 2usize] {
            let m_in_v: Vec<f32> = (0..t * e)
                .map(|i| (((i * 37 + t * 11) % 101) as f32) * 0.01)
                .collect();
            let m_in = b.from_cpu_f32(&m_in_v, vec![t, e]).unwrap();
            let ids: Vec<u32> = (0..t * k)
                .map(|p| ((p * 3 + p / k) % s_exp) as u32)
                .collect();
            let wts: Vec<f32> = (0..t * k)
                .map(|p| 0.1 + (p as f32) * 0.01)
                .collect();
            let want = b
                .to_cpu_f32(
                    &dev.moe_apply(lw, &m_in, &ids, &wts, k, f, e, t)
                        .unwrap(),
                )
                .unwrap();
            let mut sum = vec![0.0f32; t * e];
            for (r, (lo, hi)) in ranges.iter().copied().enumerate() {
                let (gt, dt) = &parts[r];
                if let Some(tn) = moe_partial_sum_impl(
                    &b,
                    gt,
                    dt,
                    (lo, hi),
                    0,
                    4 * e,
                    0,
                    4 * f,
                    1.5,
                    1.2,
                    &m_in,
                    &ids,
                    &wts,
                    k,
                    f,
                    e,
                    t,
                )
                .unwrap()
                {
                    let v = b.to_cpu_f32(&tn).unwrap();
                    for (s, x) in sum.iter_mut().zip(&v) {
                        *s += *x;
                    }
                }
            }
            let worst = sum
                .iter()
                .zip(&want)
                .map(|(a, c)| (a - c).abs())
                .fold(0.0f32, f32::max);
            assert!(
                worst < 1e-5,
                "t={t}: Σ взвешенных партиалов ≠ MoE: Δ = {worst}"
            );
        }
    }

    #[test]
    fn ep_route_then_apply_matches_moe() {
        // Оркестрация EP: router-на-хост + apply по готовым id обязан давать
        // ТО ЖЕ, что штатный moe() с роутером на устройстве. Иначе EP-путь
        // расходился бы с обычным ещё до всякой сети.
        let (cfg, w) = fixture();
        let b = CpuBackend;
        let e = cfg.embedding_length as usize;
        let f = cfg.expert_ff[0] as usize;
        let s_exp = cfg.expert_count as usize;
        let k = cfg.expert_used_count as usize;
        let t = 2;
        let dw = upload_from_host(&b, &cfg, &w).unwrap();
        let dev = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
        let lw = &dev.w.layers[0];
        let m_in_v: Vec<f32> = (0..t * e).map(|i| ((i * 29 % 97) as f32) * 0.01).collect();
        let m_in = b.from_cpu_f32(&m_in_v, vec![t, e]).unwrap();
        let want = b
            .to_cpu_f32(&dev.moe(lw, &m_in, s_exp, k, f, e, t, 0, None).unwrap().0)
            .unwrap();
        let (ids, wts) = dev.moe_route(lw, &m_in, s_exp, k, f, t).unwrap();
        let (ids_h, wts_h) = dev
            .moe_route_host(lw, &m_in_v, s_exp, k, f, t)
            .unwrap();
        assert_eq!(ids, ids_h, "host-роутер дал другие id");
        let dworst = wts
            .iter()
            .zip(&wts_h)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(dworst < 1e-6, "host-роутер дал другие веса: Δ = {dworst}");
        let got = b
            .to_cpu_f32(&dev.moe_apply(lw, &m_in, &ids, &wts, k, f, e, t).unwrap())
            .unwrap();
        let worst = want
            .iter()
            .zip(&got)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-6, "route+apply ≠ moe: Δ = {worst}");
    }

    #[test]
    fn ep_peer_loads_only_its_experts() {
        // Сосед по EP-группе грузит только экспертов нужных слоёв и только
        // своего диапазона — и данные совпадают со срезом полной загрузки.
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("fixtures")
            .join("mini-inkling.gguf");
        let f = std::fs::File::open(&path).unwrap();
        let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
        let file = gguf::parse(&buf).unwrap();
        let cfg = InklingConfig::from_gguf(&file).unwrap();
        let wm = WeightsMap::from_gguf(&file).unwrap();
        let b = CpuBackend;
        let s_exp = cfg.expert_count as usize;
        let half = s_exp / 2;
        let peers = load_ep_peer(&b, &cfg, &wm, &[0, 1], half, s_exp).unwrap();
        assert_eq!(peers.len(), 2);
        for p in &peers {
            assert_eq!(p.layer, p.layer); // слой на месте
            assert_eq!(p.e_base, half);
            assert_eq!(p.n_local, s_exp - half);
            let f = cfg.expert_ff[p.layer] as usize;
            let e = cfg.embedding_length as usize;
            assert_eq!(p.gate_up_exps.shape()[0], (s_exp - half) * 2 * f);
            assert_eq!(p.down_exps.shape()[0], (s_exp - half) * e);
        }
        // Полная загрузка того же слоя: строки [half..) совпадают с партиалом.
        let (cfg2, w) = fixture();
        let dw = upload_from_host(&b, &cfg2, &w).unwrap();
        let full_gu = b.to_cpu_f32(&dw.layers[0].gate_up_exps).unwrap();
        let part_gu = b.to_cpu_f32(&peers[0].gate_up_exps).unwrap();
        let e = cfg.embedding_length as usize;
        let f0 = cfg.expert_ff[0] as usize;
        let row_from = half * 2 * f0 * e;
        let worst = part_gu
            .iter()
            .zip(&full_gu[row_from..])
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            worst < 1e-6,
            "партиал соседа ≠ срез полной загрузки: Δ = {worst}"
        );
    }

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

    /// Замер декода на устройстве: префилл, затем N шагов по одному токену
    /// (finish на шаг — как в сервисе). Даёт базовую цену токена без
    /// компиляции ядер (она теперь кэшируется).
    #[cfg(feature = "opencl")]
    #[test]
    #[ignore = "замер на устройстве: нужен GPU"]
    fn opencl_decode_timing() {
        let (cfg, w) = fixture();
        let b = match crate::opencl::backend::OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        eprintln!("OpenCL GPU: {}", b.device_name());
        let dw = upload_from_host(&b, &cfg, &w).unwrap();
        let mut m = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
        let t = 8usize;
        let mut st = DeviceState::new(&b, &cfg, m.n_visits() as usize, t + 32).unwrap();
        let prompt: Vec<u32> = (0..t as u32).map(|i| 3 + i * 7).collect();
        let t0 = std::time::Instant::now();
        let _ = m.forward_chunk(&mut st, &prompt).unwrap();
        b.synchronize().unwrap();
        let prefill = t0.elapsed().as_secs_f32() * 1000.0;
        let n = 16usize;
        let l0 = crate::opencl::launches();
        let z0 = crate::opencl::eltwise::zeros_count();
        let r0 = crate::opencl::read_bytes();
        let f0 = crate::opencl::finishes();
        let t1 = std::time::Instant::now();
        for i in 0..n {
            let tok = [1u32 + (i as u32 % 5)];
            let _ = m.forward_chunk(&mut st, &tok).unwrap();
            b.synchronize().unwrap();
        }
        let per = t1.elapsed().as_secs_f32() * 1000.0 / n as f32;
        let ln = crate::opencl::launches() - l0;
        let zn = crate::opencl::eltwise::zeros_count() - z0;
        let rn = crate::opencl::read_bytes() - r0;
        let fn_ = crate::opencl::finishes() - f0;
        eprintln!(
            "декод: префилл {t} ток. = {prefill:.1} мс; токен = {per:.2} мс ({:.1} ток/с), запусков {:.0}, zeros {:.0}, чтений {:.1} МБ, finish {:.0} (на токен)",
            1000.0 / per,
            ln as f32 / n as f32,
            zn as f32 / n as f32,
            rn as f32 / n as f32 / 1e6,
            fn_ as f32 / n as f32
        );
        if prof::enabled() {
            eprintln!("{}", prof::report());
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

    /// Шов последнего узла цепочки: сегмент `[0, block_count)` + `head()`
    /// обязан давать ТЕ ЖЕ логиты, что полный `forward_chunk`. Раньше
    /// `head()` повторял хвост копипастой БЕЗ softcap и обрезки неполного
    /// словаря — последний узел отдавал другие логиты (и padded-строки
    /// словаря могли выиграть argmax).
    #[test]
    fn shard_head_matches_full_forward_logits() {
        let (cfg, w) = fixture();
        let b = CpuBackend;
        let e = cfg.embedding_length as usize;
        let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
        let gg = &gp[0];
        let t = gg.prompt.len();
        let n_vis = cfg.block_count as usize;

        // Полная модель: логиты эталона этого теста.
        let dw = upload_from_host(&b, &cfg, &w).unwrap();
        let mut full = InklingDevice::new(&b, cfg.clone(), dw).unwrap();
        full.set_passes(1);
        let mut st1 = DeviceState::new(&b, &cfg, full.n_visits() as usize, t + 2).unwrap();
        let l1 = b
            .to_cpu_f32(&full.forward_chunk(&mut st1, &gg.prompt).unwrap())
            .unwrap();

        // Сегмент на весь диапазон визитов + голова (как последний узел).
        let dw2 = upload_from_host(&b, &cfg, &w).unwrap();
        let mut sh = InklingDevice::shard(&b, cfg.clone(), dw2, 0, n_vis).unwrap();
        sh.set_passes(1);
        let mut st2 = DeviceState::new(&b, &cfg, sh.n_visits() as usize, t + 2).unwrap();
        let emb = b.zeros(vec![t, e]).unwrap();
        b.embedding(&gg.prompt, &sh.w.embed, &emb).unwrap();
        let x = b.zeros(vec![t, e]).unwrap();
        b.rmsnorm(&emb, &sh.w.embed_norm, &x, cfg.rms_eps).unwrap();
        let y = sh.forward_segment(&mut st2, &x, 0, t, &[]).unwrap();
        let l2 = b.to_cpu_f32(&sh.head(&st2, &y, t).unwrap()).unwrap();

        assert_eq!(l1.len(), l2.len(), "форма логитов шва ≠ полной модели");
        let worst = l1
            .iter()
            .zip(&l2)
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(worst < 1e-4, "head() vs forward_chunk: Δ = {worst}");
    }
}
