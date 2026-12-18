//! Device-forward Qwen4 (M2.6b): та же проводка, что в HostModel, но на опах
//! `Backend`. Цель первого шага — побитово-близкий паритет с хост-эталоном на
//! малой фикстуре (устройство vs host), затем тот же код с банками NVFP4 и
//! реальными весами.
//!
//! Устройство-специфика:
//! * q_proj переупорядочивается при загрузке в [q_all | gate_all] — в
//!   чекпойнте строки идут [head: q|gate], а `slice_last` режет только по
//!   непрерывному диапазону последней оси;
//! * GDN: `gdn_conv`/`gdn_gates`/`gdn_l2norm`/`gdn_delta_rule_rpt` (маппинг
//!   repeat_interleave Qwen4) + RMSNormGated композицией rmsnorm_grouped,
//!   sigmoid и mul (репо-оп `gdn_norm_gated` даёт z·σ(z) — это Silu-гейт qwen35);
//! * MoE на первом шаге — f32-эксперты через gemm_nt (проводка), продакшн —
//!   банки `moe_experts_mv_nvfp4` + роутер `moe_route`.

use crate::backend::{Backend, Tensor};
use crate::error::BackendError;
use crate::{qwen4::Qwen4Config, qwen4_ple::Qwen4Ngram, qwen4_qsa::DevQsaState};

/// Гипер-связь на устройстве.
pub struct DevHc {
    pub norm: Tensor, // 1-центрированный вес
    pub down: Tensor,
    pub up: Tensor,
    pub inject: Option<Tensor>,
}

pub struct DevPle {
    pub key_proj: Tensor,
    pub value_proj: Tensor,
    pub norm_key: Tensor,
    pub norm_query: Tensor,
    pub norm_conv: Tensor,
    pub conv: Tensor, // [C, 1, K]
}

pub struct DevGdn {
    pub qkv: Tensor,
    pub z: Tensor,
    /// Роу-мажорные f16-копии проекций (экспериментальный prefill-путь).
    pub qkv_f16: Option<Tensor>,
    pub z_f16: Option<Tensor>,
    pub bproj: Tensor,
    pub aproj: Tensor,
    /// Совмещённая проекция [a; b] ([2·Hv, h]) — гейты одним GEMM вместо двух.
    pub ab: Option<Tensor>,
    pub conv: Tensor, // [C, K] (из [C,1,K])
    pub a_neg: Tensor, // -exp(A_log) [Hv]
    pub dt_bias: Tensor,
    pub norm: Tensor,
    pub out_proj: Tensor,
    pub k_heads: usize,
    pub v_heads: usize,
    pub k_dim: usize,
    pub v_dim: usize,
    pub conv_k: usize,
    pub gate_sigmoid: bool,
}

pub struct DevAttn {
    pub q_proj: Tensor, // переупорядочен: [q_all | gate_all]
    pub k_proj: Tensor,
    pub v_proj: Tensor,
    pub o_proj: Tensor,
    pub q_norm: Tensor,
    pub k_norm: Tensor,
    pub idx_qk: Tensor,
    pub idx_q_ln: Tensor,
    pub idx_k_ln: Tensor,
    pub n_heads: usize,
    pub n_kv: usize,
    pub hd: usize,
    pub idx_heads: usize,
    pub idx_dim: usize,
    pub partial: f32,
    pub theta: f64,
}

/// Таблица PLE: малая фикстура — f32, реальная модель — FP8 E4M3 (+ skейл).
pub enum DevPleTable {
    F32(Tensor),
    /// Таблица целиком на устройстве (f8e4m3 + масштаб); для маленьких
    /// моделей/тестов.
    Fp8 { table: Tensor, scale: f32 },
    /// Большая PLE-таблица (20 ГиБ) остаётся в mmap NINFER-файла: строки
    /// собираются на хосте по ngram-id (page-cache, вытесняемый; RAM не
    /// занят 20 ГиБ — критично для co-run с vLLM на 121 ГиБ unified).
    HostMmap {
        shards: Vec<HostPleShard>,
        head_dim: usize,
        scale: f32,
    },
    /// Пле-таблица читается pread'ом из файла (без mmap-фолтов на каждую
    /// случайную страницу: 32k случайных строк на чанк = десятки мс фолтов).
    HostPread {
        shards: Vec<HostPleShardFile>,
        head_dim: usize,
        scale: f32,
        /// Кэш уже прочитанных строк PLE (ngram-id → сырые FP8-байты строки):
        /// у промптов/истории много общих n-грамм; decode-токен почти целиком
        /// берёт строки из кэша. Ограничен по числу строк, без вытеснения
        /// (ранние токены системного промпта остаются).
        cache: std::sync::Arc<std::sync::Mutex<std::collections::HashMap<u32, Box<[u8]>>>>,
    },
}

pub struct HostPleShard {
    pub map: std::sync::Arc<memmap2::Mmap>,
    /// Сегменты объекта в файле (обычно один): (file_offset, len).
    pub segments: Vec<(usize, usize)>,
}

pub struct HostPleShardFile {
    pub file: std::sync::Arc<std::fs::File>,
    pub segments: Vec<(u64, u64)>,
}

enum HostGatherKind<'a> {
    Mmap(&'a [HostPleShard]),
    Pread(&'a [HostPleShardFile]),
}

impl DevPleTable {
    /// Сырые FP8-строки [len(ids), head_dim] из файла (HostPread) без
    /// CPU-декода: конверсию делает GPU-ядро. `None` — таблица не HostPread.
    pub fn gather_emb_fp8(
        &self,
        ngram: &Qwen4Ngram,
        ids: &[u32],
    ) -> Result<Option<Vec<u8>>, BackendError> {
        let DevPleTable::HostPread {
            shards,
            head_dim,
            cache,
            ..
        } = self
        else {
            return Ok(None);
        };
        let hd = *head_dim;
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            let total = ids.len() * hd;
            // Много повторяющихся ngram-id (особенно в длинном префилле):
            // читаем каждую уникальную строку один раз, потом раскладываем.
            let mut map: std::collections::HashMap<u32, u32> =
                std::collections::HashMap::with_capacity(ids.len().min(1 << 16));
            let mut uniq: Vec<u32> = Vec::with_capacity(ids.len().min(1 << 16));
            let mut slots: Vec<u32> = Vec::with_capacity(ids.len());
            for &id in ids {
                let slot = *map.entry(id).or_insert_with(|| {
                    let s = uniq.len() as u32;
                    uniq.push(id);
                    s
                });
                slots.push(slot);
            }
            let nu = uniq.len();
            if std::env::var("QWEN4_PROF2").is_ok() && ids.len() >= 64 {
                eprintln!("ple_gather: ids {} unique {} shards {}", ids.len(), nu, shards.len());
            }
            let read_one = |id: u32, dst: &mut [u8]| -> Result<(), BackendError> {
                let (si, row) = ngram.locate(id);
                let sh = shards.get(si).ok_or_else(|| {
                    BackendError::Shape(format!(
                        "PLE: шард {si} вне {} шардов",
                        shards.len()
                    ))
                })?;
                let mut byte_off = row * hd as u64;
                let mut copied = 0usize;
                while copied < hd {
                    let mut rem = byte_off;
                    let mut seg = None;
                    for &(off, len) in &sh.segments {
                        if rem < len {
                            seg = Some((off + rem, len - rem));
                            break;
                        }
                        rem -= len;
                    }
                    let Some((start, avail)) = seg else {
                        return Err(BackendError::Shape(format!(
                            "PLE: строка {row} вне шарда {si} (offset {byte_off})"
                        )));
                    };
                    let take = (hd - copied).min(avail as usize);
                    sh.file
                        .read_exact_at(&mut dst[copied..copied + take], start)
                        .map_err(|e| {
                            BackendError::Shape(format!(
                                "PLE pread шард {si} offset {start}: {e}"
                            ))
                        })?;
                    copied += take;
                    byte_off += take as u64;
                }
                Ok(())
            };
            let mut udata = vec![0u8; nu * hd];
            let mut missing: Vec<(usize, u32)> = Vec::new();
            {
                let c = cache.lock().unwrap_or_else(|e| e.into_inner());
                for (slot, &id) in uniq.iter().enumerate() {
                    if let Some(row) = c.get(&id) {
                        if row.len() == hd {
                            udata[slot * hd..(slot + 1) * hd].copy_from_slice(row);
                            continue;
                        }
                    }
                    missing.push((slot, id));
                }
            }
            if !missing.is_empty() {
                let nm = missing.len();
                let mut mdata = vec![0u8; nm * hd];
                let mt = if nm >= 512 {
                    (nm / 256).clamp(2, 32)
                } else if nm >= 2 {
                    nm.min(8)
                } else {
                    1
                };
                if mt <= 1 {
                    for (i, &(_, id)) in missing.iter().enumerate() {
                        read_one(id, &mut mdata[i * hd..(i + 1) * hd])?;
                    }
                } else {
                    let per = nm.div_ceil(mt);
                    let mut err: Option<BackendError> = None;
                    std::thread::scope(|sc| {
                        let mut handles = Vec::new();
                        for (ic, oc) in missing.chunks(per).zip(mdata.chunks_mut(per * hd)) {
                            handles.push(sc.spawn(move || -> Result<(), BackendError> {
                                for (i, &(_, id)) in ic.iter().enumerate() {
                                    read_one(id, &mut oc[i * hd..(i + 1) * hd])?;
                                }
                                Ok(())
                            }));
                        }
                        for h in handles {
                            if let Err(e) = h.join().expect("PLE pread thread") {
                                err = Some(e);
                            }
                        }
                    });
                    if let Some(e) = err {
                        return Err(e);
                    }
                }
                {
                    let mut c = cache.lock().unwrap_or_else(|e| e.into_inner());
                    const PLE_CACHE_MAX_ROWS: usize = 1 << 19;
                    for (i, &(slot, id)) in missing.iter().enumerate() {
                        let src = &mdata[i * hd..(i + 1) * hd];
                        udata[slot * hd..(slot + 1) * hd].copy_from_slice(src);
                        if c.len() < PLE_CACHE_MAX_ROWS {
                            c.insert(id, src.to_vec().into_boxed_slice());
                        }
                    }
                }
            }
            let mut out = vec![0u8; total];
            for (i, &slot) in slots.iter().enumerate() {
                let s = slot as usize * hd;
                out[i * hd..(i + 1) * hd].copy_from_slice(&udata[s..s + hd]);
            }
            Ok(Some(out))
        }
        #[cfg(not(unix))]
        {
            let _ = (shards, ids, hd);
            Ok(None)
        }
    }

    /// Собрать PLE-эмбеддинги [len(ids), head_dim] f32 (с учётом scale).
    /// F32/Fp8 — через device-gather, HostMmap — чтение строк из mmap.
    pub fn gather_emb(
        &self,
        ngram: &Qwen4Ngram,
        ids: &[u32],
    ) -> Result<Option<Vec<f32>>, BackendError> {
        let (head_dim, scale, kind) = match self {
            DevPleTable::HostMmap {
                shards,
                head_dim,
                scale,
            } => {
                let k = HostGatherKind::Mmap(shards);
                (*head_dim, *scale, k)
            }
            DevPleTable::HostPread {
                shards,
                head_dim,
                scale,
                ..
            } => {
                let k = HostGatherKind::Pread(shards);
                (*head_dim, *scale, k)
            }
            _ => return Ok(None),
        };
        let hd = head_dim;
        let scale = scale;
        // FP8 E4M3 LUT: прежний e4m3_to_f32 звал powi на каждый элемент —
        // 8M вызовов на чанк 4К (~40 мс CPU в gather_emb).
        let mut e4lut = [0.0f32; 256];
        for (i, v) in e4lut.iter_mut().enumerate() {
            *v = crate::weights_map::e4m3_to_f32(i as u8);
        }
        let decode = |ids: &[u32], out: &mut [f32]| -> Result<(), BackendError> {
            match &kind {
                HostGatherKind::Mmap(shards) => {
                    for (i, &id) in ids.iter().enumerate() {
                        let (si, row) = ngram.locate(id);
                        let sh = shards.get(si).ok_or_else(|| {
                            BackendError::Shape(format!(
                                "PLE: шард {si} вне {} шардов",
                                shards.len()
                            ))
                        })?;
                        let mut byte_off = row * hd as u64;
                        let dst = i * hd;
                        let mut copied = 0usize;
                        while copied < hd {
                            let mut rem = byte_off;
                            let mut seg = None;
                            for &(off, len) in &sh.segments {
                                if rem < len as u64 {
                                    seg = Some((off + rem as usize, len - rem as usize));
                                    break;
                                }
                                rem -= len as u64;
                            }
                            let Some((start, avail)) = seg else {
                                return Err(BackendError::Shape(format!(
                                    "PLE: строка {row} вне шарда {si} (offset {byte_off})"
                                )));
                            };
                            let take = (hd - copied).min(avail);
                            let bytes = &sh.map[start..start + take];
                            for j in 0..take {
                                out[dst + copied + j] = e4lut[bytes[j] as usize] * scale;
                            }
                            copied += take;
                            byte_off += take as u64;
                        }
                    }
                }
                HostGatherKind::Pread(shards) => {
                    #[cfg(unix)]
                    {
                        use std::os::unix::fs::FileExt;
                        let mut rowbuf = vec![0u8; hd];
                        for (i, &id) in ids.iter().enumerate() {
                            let (si, row) = ngram.locate(id);
                            let sh = shards.get(si).ok_or_else(|| {
                                BackendError::Shape(format!(
                                    "PLE: шард {si} вне {} шардов",
                                    shards.len()
                                ))
                            })?;
                            let mut byte_off = row * hd as u64;
                            let dst = i * hd;
                            let mut copied = 0usize;
                            while copied < hd {
                                let mut rem = byte_off;
                                let mut seg = None;
                                for &(off, len) in &sh.segments {
                                    if rem < len {
                                        seg = Some((off + rem, len - rem));
                                        break;
                                    }
                                    rem -= len;
                                }
                                let Some((start, avail)) = seg else {
                                    return Err(BackendError::Shape(format!(
                                        "PLE: строка {row} вне шарда {si} (offset {byte_off})"
                                    )));
                                };
                                let take = (hd - copied).min(avail as usize);
                                sh.file
                                    .read_exact_at(&mut rowbuf[copied..copied + take], start)
                                    .map_err(|e| {
                                        BackendError::Shape(format!(
                                            "PLE pread шард {si} offset {start}: {e}"
                                        ))
                                    })?;
                                copied += take;
                                byte_off += take as u64;
                            }
                            for j in 0..hd {
                                out[dst + j] = e4lut[rowbuf[j] as usize] * scale;
                            }
                        }
                    }
                    #[cfg(not(unix))]
                    {
                        let _ = (shards, ids);
                        return Err(BackendError::UnsupportedFormat(
                            "PLE HostPread: только unix".into(),
                        ));
                    }
                }
            }
            Ok(())
        };
        let total = ids.len() * hd;
        // Префилл собирает десятки тысяч случайных строк из 20 ГиБ файла:
        // один поток упирается в последовательные page-major-fault'ы (~3 с
        // на 2100 токенов), потоки параллелят подкачку страниц.
        let nthreads = if ids.len() >= 512 {
            (ids.len() / 256).clamp(2, 16)
        } else if ids.len() >= 2 {
            ids.len().min(8)
        } else {
            1
        };
        if nthreads <= 1 {
            let mut out = vec![0.0f32; total];
            decode(ids, &mut out)?;
            return Ok(Some(out));
        }
        let per = ids.len().div_ceil(nthreads);
        let mut out = vec![0.0f32; total];
        let mut err: Option<BackendError> = None;
        std::thread::scope(|sc| {
            let mut handles = Vec::new();
            for (ic, oc) in ids.chunks(per).zip(out.chunks_mut(per * hd)) {
                handles.push(sc.spawn(move || decode(ic, oc)));
            }
            for h in handles {
                if let Err(e) = h.join().expect("PLE gather thread") {
                    err = Some(e);
                }
            }
        });
        if let Some(e) = err {
            return Err(e);
        }
        Ok(Some(out))
    }
}

/// Эксперты MoE: малая фикстура — f32-матрицы на эксперта, реальная
/// модель — банки `nvfp4_rg16` [E·rows, cols] + per-expert global scales.
pub enum DevExperts {
    F32 {
        gate_up: Vec<Tensor>, // на эксперта [2*inter, h]
        down: Vec<Tensor>,    // на эксперта [h, inter]
    },
    Nvfp4 {
        gate: Tensor, // [E*inter, h]
        up: Tensor,   // [E*inter, h]
        down: Tensor, // [E*h, inter]
        gate_gs: Tensor, // [E] f32
        up_gs: Tensor,
        down_gs: Tensor,
    },
}

/// Метаданные быстрого W4A4-пути MoE (cuBLASLt FP4 block-scaled, CUDA sm120+):
/// тайловые скейлы весов, host-альфы (input_scale*weight_scale_2) и
/// статические input_scale (None — у экспертов разные, путь выключается).
pub struct DevMoeLt {
    pub gate_scales: Tensor,
    pub up_scales: Tensor,
    pub down_scales: Tensor,
    pub gate_alpha: Vec<f32>,
    pub up_alpha: Vec<f32>,
    pub down_alpha: Vec<f32>,
    pub gate_input_scale: f32,
    pub up_input_scale: f32,
    pub down_input_scale: f32,
}

pub struct DevMoe {
    pub gate: Tensor, // роутер [E, h]
    pub experts: DevExperts,
    /// Быстрый prefill-путь W4A4 (CUDA sm120+); None — общий путь.
    pub lt: Option<DevMoeLt>,
    pub shared_gate: Tensor, // [si, h]
    pub shared_up: Tensor,
    /// Совмещённые [gate; up] ([2·si, h]) — один GEMM + silu_mul_fused.
    pub shared_gu: Option<Tensor>,
    pub shared_down: Tensor, // [h, si]
    pub shared_expert_gate: Tensor, // [1, h]
    pub top_k: usize,
    pub inter: usize,
    pub shared_inter: usize,
}

pub struct DevLayer {
    pub attn_hc: DevHc,
    pub mlp_hc: DevHc,
    pub gdn: Option<DevGdn>,
    pub attn: Option<DevAttn>,
    pub moe: DevMoe,
    pub ple: Option<DevPle>,
}

pub struct DevModel {
    pub cfg: Qwen4Config,
    pub embed: Tensor,
    pub final_hc: DevHc,
    pub layers: Vec<DevLayer>,
    pub ngram: Qwen4Ngram,
    pub ple_table: DevPleTable,
    pub lm_head: Tensor, // [vocab, h] (f32-фикстура или bf16-веса gemm_nt)
}

/// Состояние GDN-слоя для инкрементального декода: хвост свёртки
/// [conv_dim, k−1] и рекуррентное состояние S [hv, vd, kd] (f32).
pub struct DevGdnState {
    pub conv: Tensor,
    pub ssm: Tensor,
    /// Последние входы state-update (для отката спек-верификации:
    /// переигровка conv/ssm на принятом префиксе без полного forward).
    pub last_proj: Option<Tensor>,
    pub last_q: Option<Tensor>,
    pub last_k: Option<Tensor>,
    pub last_v: Option<Tensor>,
    pub last_g: Option<Tensor>,
    pub last_beta: Option<Tensor>,
}

/// Состояние PLE-conv: кольцо последних `pad = (k−1)·dil` строк normed
/// на устройстве ([pad, hc·h] f32) — conv и его история не уходят на хост.
pub struct DevPleState {
    pub ring: Tensor,
    /// Последние normed-строки PLE-conv (для отката после отбраковки черновиков).
    pub last_normed: Option<Tensor>,
}

/// Сдвинуть кольцо PLE-conv на `t` новых normed-строк [t, width].
pub fn ple_advance_ring(
    b: &dyn Backend,
    ring: &mut Tensor,
    normed: &Tensor,
    t: usize,
    width: usize,
    pad: usize,
) -> Result<(), BackendError> {
    let pad_rows = pad * width;
    if t >= pad {
        b.copy_range(normed, (t - pad) * width, ring, 0, pad_rows)?;
    } else {
        let mut nr = b.empty(vec![pad, width])?;
        let keep = (pad - t) * width;
        if keep > 0 {
            b.copy_range(ring, t * width, &nr, 0, keep)?;
        }
        b.copy_range(normed, 0, &nr, keep, t * width)?;
        *ring = nr;
    }
    Ok(())
}

fn gemm_nt(b: &dyn Backend, x: &Tensor, w: &Tensor, out: &Tensor) -> Result<(), BackendError> {
    b.gemm_nt(x, w, out)
}

/// Плотный GEMM: если вес помечен как NVFP4 (cuBLASLt FP4), идём быстрым
/// путём, иначе — прежний gemm_nt.
fn gemm_dense(
    b: &dyn Backend,
    x: &Tensor,
    w: &Tensor,
    out: &Tensor,
) -> Result<(), BackendError> {
    if b.dense_fp4_weight(w) && b.gemm_nt_dense_fp4_group(x, &[w], &[out])? {
        return Ok(());
    }
    b.gemm_nt(x, w, out)
}

/// Несколько плотных проекций с ОДНОЙ квантизацией активации (FP4-веса
/// группируются в один вызов; не-FP4 — обычным gemm_nt).
fn gemm_dense_many(
    b: &dyn Backend,
    x: &Tensor,
    items: &[(&Tensor, &Tensor)],
) -> Result<(), BackendError> {
    let mut fp4: Vec<(&Tensor, &Tensor)> = Vec::with_capacity(items.len());
    for &(w, out) in items {
        if b.dense_fp4_weight(w) {
            fp4.push((w, out));
        } else {
            gemm_nt(b, x, w, out)?;
        }
    }
    if !fp4.is_empty() {
        let ws: Vec<&Tensor> = fp4.iter().map(|p| p.0).collect();
        let outs: Vec<&Tensor> = fp4.iter().map(|p| p.1).collect();
        if !b.gemm_nt_dense_fp4_group(x, &ws, &outs)? {
            for (w, out) in fp4 {
                gemm_nt(b, x, w, out)?;
            }
        }
    }
    Ok(())
}

fn prof3_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var("QWEN4_PROF3").is_ok())
}

fn hc_inv_on() -> bool {
    std::env::var("QWEN4_HC_INV_RMS")
        .is_ok_and(|v| v != "0" && v != "off")
}

/// `y = silu(x·Wᵀ)` с 1-центрированным весом, группами `group`.
fn norm_grouped(
    b: &dyn Backend,
    x: &Tensor,
    w: &Tensor,
    y: &Tensor,
    group: usize,
    eps: f32,
    one_plus: bool,
) -> Result<(), BackendError> {
    b.rmsnorm_grouped(x, w, y, group, eps, one_plus)
}

impl DevModel {
    /// Скрытые состояния последнего слоя: Tensor [t, hidden] f32.
    pub fn hidden(&self, b: &dyn Backend, ids: &[u32]) -> Result<Tensor, BackendError> {
        let t = ids.len();
        let h = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        let width = hc * h;
        let eps = self.cfg.eps;
        // embed [t, h] → потоки [t, hc*h]
        let mut emb = b.empty(vec![t, h])?;
        b.embedding(ids, &self.embed, &mut emb)?;
        let mut x = b.empty(vec![t, width])?;
        {
            // раскладка по потокам: каждый поток = копия строки
            let row = b.to_cpu_f32(&emb)?;
            let mut buf = vec![0.0f32; t * width];
            for r in 0..t {
                for s in 0..hc {
                    buf[r * width + s * h..r * width + (s + 1) * h]
                        .copy_from_slice(&row[r * h..(r + 1) * h]);
                }
            }
            x = b.from_cpu_f32(&buf, vec![t, width])?;
        }
        // PLE-эмбеддинги (общие на последовательность)
        let ngram_ids = self.ngram.ids(ids);
        let nheads = self.ngram.ngram_heads;
        let hd = self.ngram.head_dim;
        let ple_dim = nheads * hd;
        let ple_emb = match &self.ple_table {
            DevPleTable::F32(tbl) => {
                let mut e = b.empty(vec![t * nheads, hd])?;
                b.embedding(&ngram_ids, tbl, &mut e)?;
                e
            }
            DevPleTable::Fp8 { table, scale } => {
                let mut e = b.empty(vec![t * nheads, hd])?;
                b.embedding_f8(&ngram_ids, table, &mut e)?;
                let mut e2 = b.empty(vec![t * nheads, hd])?;
                b.scale(&e, &mut e2, *scale)?;
                e2
            }
            DevPleTable::HostMmap { .. } | DevPleTable::HostPread { .. } => {
                let host = self
                    .ple_table
                    .gather_emb(&self.ngram, &ngram_ids)?
                    .expect("host PLE gather");
                b.from_cpu_f32(&host, vec![t * nheads, hd])?
            }
        };
        // [t*nheads, hd] тот же буфер, но опы ниже ждут ФОРМУ [t, ple_dim]
        // (gemm_nt берёт m,k из формы, а не из numel).
        let ple_emb = ple_emb.view_offset(vec![t, ple_dim], 0);

        for layer in &self.layers {
            // ── PLE ──
            if let Some(ple) = layer.ple.as_ref() {
                let ple_add = self.ple_forward(b, ple, &x, &ple_emb, t, h, hc, ple_dim, eps)?;
                let mut nx = b.empty(vec![t, width])?;
                b.add(&x, &ple_add, &mut nx)?;
                x = nx;
            }
            // ── attn блок ──
            let (mixed, inj) = self.hc(b, &layer.attn_hc, &x, t, h, hc, eps)?;
            let block = if let Some(g) = layer.gdn.as_ref() {
                self.gdn_forward(b, g, &mixed, t, h, eps)?
            } else if let Some(a) = layer.attn.as_ref() {
                self.attn_forward(b, a, &mixed, t, h, eps)?
            } else {
                return Err(BackendError::Shape("слой без GDN и attention".into()));
            };
            x = self.inject(b, &x, &block, &inj, t, h, hc)?;
            // ── MoE блок ──
            let (mixed, inj) = self.hc(b, &layer.mlp_hc, &x, t, h, hc, eps)?;
            let cls = self.moe_forward(b, &layer.moe, &mixed, t, h)?;
            x = self.inject(b, &x, &cls, &inj, t, h, hc)?;
        }
        // финальный микшер
        let (hidden, _) = self.hc(b, &self.final_hc, &x, t, h, hc, eps)?;
        Ok(hidden)
    }

    /// Логиты последней позиции: hidden[t-1] · lm_headᵀ (gemm_nt на устройстве;
    /// lm_head может быть f32-фикстурой или bf16-весами реальной модели).
    pub fn logits_last(&self, b: &dyn Backend, hidden: &Tensor, t: usize) -> Result<Vec<f32>, BackendError> {
        let h = self.cfg.hidden;
        let last = b.row_view(hidden, t, h, t - 1)?;
        let last2 = last.view(vec![1, h]);
        let mut logits = b.empty(vec![1, self.cfg.vocab])?;
        gemm_nt(b, &last2, &self.lm_head, &mut logits)?;
        b.to_cpu_f32(&logits)
    }

    /// Гипер-связь: mixed [t,h] и injection [t,hc].
    pub fn hc(
        &self,
        b: &dyn Backend,
        w: &DevHc,
        x: &Tensor,
        t: usize,
        h: usize,
        hc: usize,
        eps: f32,
    ) -> Result<(Tensor, Tensor), BackendError> {
        let width = hc * h;
        let lowrank = self.cfg.hc_lowrank;
        let mut normed = b.empty(vec![t, width])?;
        norm_grouped(b, x, &w.norm, &mut normed, h, eps, true)?;
        let mut d = b.empty(vec![t, lowrank])?;
        gemm_dense(b, &normed, &w.down, &mut d)?;
        // d/hc → silu (одним ядром)
        let mut ds = b.empty(vec![t, lowrank])?;
        b.scale_silu(&d, &mut ds, 1.0 / hc as f32)?;
        let mut mix = b.empty(vec![t, width])?;
        gemm_dense(b, &ds, &w.up, &mut mix)?;
        // sigmoid(mix)·normed одним ядром
        let mut prod = b.empty(vec![t, width])?;
        b.sigmoid_mul(&normed, &mix, &mut prod)?;
        // Потоки — это ГРУППЫ КОЛОНОК строки [t, hc*h] (как unflatten(hc, h) в
        // reference). sum_rows_grouped суммирует группы СТРОК — поэтому
        // смотрим тот же буфер как [t*hc, h]: строки (t,s), группы по hc.
        let prod2 = prod.view_offset(vec![t * hc, h], 0);
        let mut mixed = b.empty(vec![t, h])?;
        b.sum_rows_grouped_scaled(&prod2, &mut mixed, hc, 1.0 / hc as f32)?;
        let Some(inject_w) = w.inject.as_ref() else {
            // финальный микшер: инъекции нет
            return Ok((mixed, b.zeros_clean(vec![t, hc])?));
        };
        let mut inj = b.empty(vec![t, hc])?;
        gemm_dense(b, &normed, inject_w, &mut inj)?;
        let mut inj4 = b.empty(vec![t, hc])?;
        b.sigmoid_scale2(&inj, &mut inj4, 1.0 / hc as f32)?;
        Ok((mixed, inj4))
    }

    /// x += hc_scatter(block, inj)
    pub fn inject(
        &self,
        b: &dyn Backend,
        x: &Tensor,
        block: &Tensor,
        inj: &Tensor,
        t: usize,
        h: usize,
        hc: usize,
    ) -> Result<Tensor, BackendError> {
        let mut scat = b.empty(vec![t, hc * h])?;
        b.hc_scatter(block, inj, &mut scat)?;
        let mut out = b.empty(vec![t, hc * h])?;
        b.add(x, &scat, &mut out)?;
        Ok(out)
    }

    /// HC горячего пути: norm → down (silu-эпилог) → up+sigmoid_mul+sum.
    /// Возвращает mixed и normed (второй нужен fused-inject после блока).
    pub fn hc_forward_fused(
        &self,
        b: &dyn Backend,
        w: &DevHc,
        x: &Tensor,
        t: usize,
        h: usize,
        hc: usize,
        eps: f32,
        pre_normed: Option<&Tensor>,
        out_bf16: bool,
    ) -> Result<(Tensor, Option<Tensor>), BackendError> {
        let mut __pt = std::time::Instant::now();
        let mut __p3 = |b: &dyn Backend, label: &str| {
            if prof3_on() {
                let _ = b.synchronize();
                eprintln!("P3 {} {:.3}", label, __pt.elapsed().as_secs_f64() * 1e3);
                __pt = std::time::Instant::now();
            }
        };
        let width = hc * h;
        let lowrank = self.cfg.hc_lowrank;
        let scale = 1.0 / hc as f32;
        // Prefill: normed храним в bf16 (вдвое меньше трафика в down-микшере
        // и inject; без отдельного cast-ядра под cuBLAS). Decode остаётся f32.
        let mut normed_bf: Option<Tensor> = None;
        let mut normed_f32: Option<Tensor> = None;
        let mut inv_rms: Option<Tensor> = None;
        if let Some(p) = pre_normed {
            if p.is_bf16_rows() {
                normed_bf = Some(p.clone());
            } else if hc_inv_on() && p.shape() == [t, hc] {
                inv_rms = Some(p.clone());
            }
        }
        if let Some(inv) = inv_rms.as_ref() {
            if !out_bf16
                || t < 32
                || h != 2048
                || hc != 4
                || lowrank != 256
                || !x.is_bf16_rows()
            {
                return Err(BackendError::UnsupportedFormat(
                    "hc_forward_fused(inv_rms): неподходящие параметры".into(),
                ));
            }
            let mut ds = b.empty(vec![t, lowrank])?;
            if !b.hc_down_fromx_ds(
                x, inv, &w.norm, &w.down, &ds, t, h, hc, scale,
            )? {
                return Err(BackendError::UnsupportedFormat(
                    "hc_down_fromx_ds: бэкенд не умеет".into(),
                ));
            }
            __p3(b, "hc_down");
            let mb = b.empty_bf16_rows(vec![t, h])?;
            if !b.hc_up_mix_fused_m128n64_fromx_bf16_out(
                &ds, &w.up, x, inv, &w.norm, &mb, t, h, hc, lowrank,
            )? {
                return Err(BackendError::UnsupportedFormat(
                    "hc_up_mix_fused_m128n64_fromx: бэкенд не умеет".into(),
                ));
            }
            __p3(b, "hc_up");
            if w.inject.is_none() {
                return Ok((mb, None));
            }
            return Ok((mb, Some(inv.clone())));
        }
        if normed_bf.is_none() && t >= 32 {
            if let Ok(tb) = b.empty_bf16_rows(vec![t, width]) {
                let ok = if x.is_bf16_rows() {
                    b.rmsnorm_grouped_bf16_in(x, &w.norm, &tb, h, eps, true)?
                } else {
                    b.rmsnorm_grouped_bf16(x, &w.norm, &tb, h, eps, true)?
                };
                if ok {
                    normed_bf = Some(tb);
                } else if x.is_bf16_rows() {
                    return Err(BackendError::UnsupportedFormat(
                        "rmsnorm_grouped_bf16_in: бэкенд не умеет".into(),
                    ));
                }
            }
        }
        if normed_bf.is_none() {
            let mut normed = b.empty(vec![t, width])?;
            norm_grouped(b, x, &w.norm, &mut normed, h, eps, true)?;
            normed_f32 = Some(normed);
        }
        let normed_ref: &Tensor = normed_bf.as_ref().or(normed_f32.as_ref()).unwrap();
        __p3(b, "hc_norm");
        let mut ds = b.empty(vec![t, lowrank])?;
        if normed_bf.is_some() {
            let mut d = b.empty(vec![t, lowrank])?;
            gemm_dense(b, normed_ref, &w.down, &mut d)?;
            b.scale_silu(&d, &mut ds, scale)?;
        } else if !b.gemm_nt_scale_silu(normed_ref, &w.down, &mut ds, scale)? {
            let mut d = b.empty(vec![t, lowrank])?;
            gemm_dense(b, normed_ref, &w.down, &mut d)?;
            b.scale_silu(&d, &mut ds, scale)?;
        }
        __p3(b, "hc_down");
        let mut mixed_bf: Option<Tensor> = if out_bf16 {
            Some(b.empty_bf16_rows(vec![t, h])?)
        } else {
            None
        };
        let mut mixed_f32: Option<Tensor> = if out_bf16 {
            None
        } else {
            Some(b.empty(vec![t, h])?)
        };
        // bf16 mix: up-выход в bf16 вдвое меньше пишется и читается.
        let mut up_mix_done = false;
        if std::env::var("QWEN4_HC_FUSED_M64")
            .map(|v| v != "0" && v != "off")
            .unwrap_or(true)
        {
            if let (Some(mb), Some(norm_bf)) = (mixed_bf.as_ref(), normed_bf.as_ref()) {
                if b.hc_up_mix_fused_m64_bf16_out(
                    &ds, &w.up, norm_bf, mb, t, h, hc, lowrank,
                )? {
                    up_mix_done = true;
                    __p3(b, "hc_up");
                }
            }
        }
        if std::env::var("QWEN4_HC_FUSED").is_ok() {
            if let (Some(mb), Some(norm_bf)) = (mixed_bf.as_ref(), normed_bf.as_ref()) {
                if b.hc_up_mix_bf16_out(&ds, &w.up, norm_bf, mb, t, h, hc, lowrank)? {
                    up_mix_done = true;
                    __p3(b, "hc_up");
                }
            }
        }
        if !up_mix_done && normed_bf.is_some() {
            if let Ok(mix_bf) = b.empty_bf16_rows(vec![t, width]) {
                let up_ok = if b.dense_fp4_weight(&w.up) {
                    b.gemm_nt_dense_fp4_group(&ds, &[&w.up], &[&mix_bf])?
                } else {
                    b.gemm_nt_bf16_out(&ds, &w.up, &mix_bf)?
                };
                if up_ok {
                    if let Some(mb) = mixed_bf.as_ref() {
                        if b.hc_mix_sigmoid_sum_bf16_out(
                            &mix_bf,
                            normed_ref,
                            mb,
                            t,
                            width,
                            h,
                            hc,
                        )? {
                            up_mix_done = true;
                        }
                    } else if let Some(mf) = mixed_f32.as_mut() {
                        if b.hc_mix_sigmoid_sum_bf16mix(
                            &mix_bf,
                            normed_ref,
                            mf,
                            t,
                            width,
                            h,
                            hc,
                        )? {
                            up_mix_done = true;
                        }
                    }
                }
            }
        }
        if !up_mix_done {
            __p3(b, "hc_up");
        }
        if !up_mix_done {
            // Фолбэк всегда в f32-выход (если просили bf16 — вернём f32).
            mixed_bf = None;
            if mixed_f32.is_none() {
                mixed_f32 = Some(b.empty(vec![t, h])?);
            }
            let mixed = mixed_f32.as_mut().unwrap();
            if !b.hc_up_mix(&ds, &w.up, normed_ref, mixed, t, width, h, hc)? {
                let mut mix = b.empty(vec![t, width])?;
                gemm_dense(b, &ds, &w.up, &mut mix)?;
                if !b.hc_mix_sigmoid_sum(&mix, normed_ref, mixed, t, width, h, hc)? {
                    if normed_bf.is_some() {
                        return Err(BackendError::UnsupportedFormat(
                            "hc_mix_sigmoid_sum(bf16 normed): бэкенд не умеет".into(),
                        ));
                    }
                    let mut prod = b.empty(vec![t, width])?;
                    b.sigmoid_mul(normed_ref, &mix, &mut prod)?;
                    let prod2 = prod.view_offset(vec![t * hc, h], 0);
                    b.sum_rows_grouped_scaled(&prod2, mixed, hc, scale)?;
                }
            }
        }
        __p3(b, "hc_mix");
        let mixed = match mixed_bf {
            Some(mb) => mb,
            None => mixed_f32.unwrap(),
        };
        if w.inject.is_none() {
            return Ok((mixed, None));
        }
        Ok((mixed, Some(normed_ref.clone())))
    }

    /// Fused inject: x + hc_scatter(block, 2·sigmoid((normed·inject_wᵀ)/hc)).
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn inject_forward_fused(
        &self,
        b: &dyn Backend,
        x: &Tensor,
        block: &Tensor,
        normed: &Tensor,
        inject_w: &Tensor,
        t: usize,
        h: usize,
        hc: usize,
        cur_norm_w: Option<&Tensor>,
        normed_from_inject: bool,
        next_norm_w: Option<&Tensor>,
        next_eps: f32,
        allow_inv: bool,
    ) -> Result<(Tensor, Option<Tensor>), BackendError> {
        let mut __pt = std::time::Instant::now();
        let mut __p3 = |b: &dyn Backend, label: &str| {
            if prof3_on() {
                let _ = b.synchronize();
                eprintln!("P3 {} {:.3}", label, __pt.elapsed().as_secs_f64() * 1e3);
                __pt = std::time::Instant::now();
            }
        };
        if x.is_bf16_rows() {
            let out = b.empty_bf16_rows(vec![t, hc * h])?;
            if allow_inv
                && hc_inv_on()
                && normed_from_inject
                && t >= 512
                && h == 2048
                && hc == 4
            {
                if let (Some(cnw), Ok(inv)) =
                    (cur_norm_w, b.empty(vec![t, hc]))
                {
                    if b.hc_inject_add_bf16res_inv_fromx(
                        x, inject_w, block, cnw, &out, &inv, t, h, hc,
                        next_eps, next_eps,
                    )? {
                        __p3(b, "inj_kernel");
                        return Ok((out, Some(inv)));
                    }
                }
            }
            if let Some(nw) = next_norm_w {
                if let Ok(nn) = b.empty_bf16_rows(vec![t, hc * h]) {
                    let did_fromx = if normed_from_inject {
                        if let Some(cnw) = cur_norm_w {
                            b.hc_inject_add_bf16_normnext_fromx(
                                x, inject_w, block, cnw, nw, &out, &nn, t, h, hc,
                                next_eps, next_eps,
                            )?
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if did_fromx {
                        __p3(b, "inj_kernel");
                        return Ok((out, Some(nn)));
                    }
                    if b.hc_inject_add_bf16_normnext(
                        normed, inject_w, x, block, &out, nw, &nn, t, h, hc, next_eps,
                    )? {
                        __p3(b, "inj_kernel");
                        return Ok((out, Some(nn)));
                    }
                }
            }
            if b.hc_inject_add_bf16(normed, inject_w, x, block, &out, t, h, hc)? {
                return Ok((out, None));
            }
            return Err(BackendError::UnsupportedFormat(
                "hc_inject_add_bf16: бэкенд не умеет (bf16-остаток)".into(),
            ));
        }
        let mut out = b.empty(vec![t, hc * h])?;
        if b.hc_inject_add(normed, inject_w, x, block, &mut out, t, h, hc)? {
            return Ok((out, None));
        }
        let mut inj = b.empty(vec![t, hc])?;
        gemm_dense(b, normed, inject_w, &mut inj)?;
        let mut inj4 = b.empty(vec![t, hc])?;
        b.sigmoid_scale2(&inj, &mut inj4, 1.0 / hc as f32)?;
        let mut scat = b.empty(vec![t, hc * h])?;
        b.hc_scatter(block, &inj4, &mut scat)?;
        b.add(x, &scat, &mut out)?;
        Ok((out, None))
    }

    pub fn ple_forward(
        &self,
        b: &dyn Backend,
        w: &DevPle,
        x: &Tensor,
        emb: &Tensor,
        t: usize,
        h: usize,
        hc: usize,
        ple_dim: usize,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        self.ple_forward_state(b, w, x, emb, t, h, hc, ple_dim, eps, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn ple_forward_state(
        &self,
        b: &dyn Backend,
        w: &DevPle,
        x: &Tensor,
        emb: &Tensor,
        t: usize,
        h: usize,
        hc: usize,
        _ple_dim: usize,
        eps: f32,
        mut st: Option<&mut DevPleState>,
    ) -> Result<Tensor, BackendError> {
        let width = hc * h;
        // key = norm_key(Wk·emb); q = norm_query(x)
        let mut key = b.empty(vec![t, width])?;
        gemm_dense(b, emb, &w.key_proj, &mut key)?;
        if t >= 32 && st.is_some() {
            let mut sig = b.empty(vec![t, hc])?;
            if b.ple_gate_sigmoid(
                &key,
                x,
                &w.norm_key,
                &w.norm_query,
                &sig,
                t,
                width,
                h,
                hc,
                eps,
            )? {
                let mut val = b.empty(vec![t, h])?;
                gemm_dense(b, emb, &w.value_proj, &mut val)?;
                let mut normed = b.empty(vec![t, width])?;
                if !b.ple_scatter_norm(
                    &val,
                    &sig,
                    &w.norm_conv,
                    &mut normed,
                    t,
                    h,
                    hc,
                    eps,
                )? {
                    return Err(BackendError::UnsupportedFormat(
                        "ple_scatter_norm: бэкенд не умеет (а ple_gate_sigmoid умеет)".into(),
                    ));
                }
                let k = w.conv.shape()[2];
                let dil = self.cfg.ngram_size;
                let pad = (k - 1) * dil;
                let mut out = b.empty(vec![t, width])?;
                {
                    let s = st.as_deref_mut().unwrap();
                    if let Some(prev) = s.last_normed.as_ref() {
                        let _ = prev;
                    }
                    if !b.ple_conv_silu_add_res(
                        &normed,
                        &s.ring,
                        &w.conv,
                        &val,
                        &sig,
                        &mut out,
                        t,
                        width,
                        h,
                        hc,
                        k,
                        dil,
                    )? {
                        return Err(BackendError::UnsupportedFormat(
                            "ple_conv_silu_add_res: бэкенд не умеет".into(),
                        ));
                    }
                    s.last_normed = Some(normed.clone());
                    ple_advance_ring(b, &mut s.ring, &normed, t, width, pad)?;
                }
                return Ok(out);
            }
        }
        // Fallback (CPU/Metal/малые t/тесты): прежняя цепочка.
        let mut key_n = b.empty(vec![t, width])?;
        norm_grouped(b, &key, &w.norm_key, &mut key_n, h, eps, true)?;
        let mut val = b.empty(vec![t, h])?;
        gemm_dense(b, emb, &w.value_proj, &mut val)?;
        let mut q = b.empty(vec![t, width])?;
        norm_grouped(b, x, &w.norm_query, &mut q, h, eps, true)?;
        let mut prod = b.empty(vec![t, width])?;
        b.mul(&key_n, &q, &mut prod)?;
        let prod2 = prod.view_offset(vec![t * hc, h], 0);
        let ones = b.from_cpu_f32(&vec![1.0f32; h], vec![1, h])?;
        let mut g2 = b.empty(vec![t * hc, 1])?;
        gemm_nt(b, &prod2, &ones, &mut g2)?;
        let mut g2s = b.empty(vec![t * hc, 1])?;
        b.scale(&g2, &mut g2s, 1.0 / (h as f32).sqrt())?;
        let mut sq = b.empty(vec![t * hc, 1])?;
        b.mul(&g2s, &g2s, &mut sq)?;
        let mut a = b.empty(vec![t * hc, 1])?;
        b.sqrt(&sq, &mut a)?;
        let mut ac = b.empty(vec![t * hc, 1])?;
        b.max_scalar(&a, &mut ac, 1e-6)?;
        let mut sign = b.empty(vec![t * hc, 1])?;
        b.div(&g2s, &ac, &mut sign)?;
        let mut sq2 = b.empty(vec![t * hc, 1])?;
        b.sqrt(&ac, &mut sq2)?;
        let mut gate = b.empty(vec![t * hc, 1])?;
        b.mul(&sign, &sq2, &mut gate)?;
        let mut sig1 = b.empty(vec![t * hc, 1])?;
        b.sigmoid(&gate, &mut sig1)?;
        let sig = sig1.view_offset(vec![t, hc], 0);
        let mut gated = b.empty(vec![t, width])?;
        b.hc_scatter(&val, &sig, &mut gated)?;
        let mut normed = b.empty(vec![t, width])?;
        norm_grouped(b, &gated, &w.norm_conv, &mut normed, h, eps, true)?;
        if let Some(s) = st.as_deref_mut() {
            s.last_normed = Some(normed.clone());
        }
        let k = w.conv.shape()[2];
        let dil = self.cfg.ngram_size;
        let pad = (k - 1) * dil;
        let pad_rows = pad * width;
        let mut conv_in = b.empty(vec![1, t + pad, width])?;
        if let Some(s) = st.as_deref() {
            b.copy_range(&s.ring, 0, &conv_in, 0, pad_rows)?;
        }
        b.copy_range(&normed, 0, &conv_in, pad_rows, t * width)?;
        if let Some(s) = st.as_deref_mut() {
            ple_advance_ring(b, &mut s.ring, &normed, t, width, pad)?;
        }
        let mut conv_out = b.empty(vec![1, t, width])?;
        b.conv1d_groups(&conv_in, &w.conv, None, 1, 0, 0, dil, width, &mut conv_out)?;
        let mut conv_s = b.empty(vec![1, t, width])?;
        b.silu(&conv_out, &mut conv_s)?;
        let conv_flat = conv_s.view_offset(vec![t, width], 0);
        let mut out = b.empty(vec![t, width])?;
        b.add(&gated, &conv_flat, &mut out)?;
        Ok(out)
    }

    pub fn gdn_forward(
        &self,
        b: &dyn Backend,
        w: &DevGdn,
        x: &Tensor,
        t: usize,
        h: usize,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        self.gdn_forward_state(b, w, x, t, h, eps, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn gdn_forward_state(
        &self,
        b: &dyn Backend,
        w: &DevGdn,
        x: &Tensor,
        t: usize,
        h: usize,
        eps: f32,
        mut st: Option<&mut DevGdnState>,
    ) -> Result<Tensor, BackendError> {
        let key_dim = w.k_heads * w.k_dim;
        let value_dim = w.v_heads * w.v_dim;
        let conv_dim = 2 * key_dim + value_dim;
        let mut __pt = std::time::Instant::now();
        let mut __p3 = |b: &dyn Backend, label: &str| {
            if prof3_on() {
                let _ = b.synchronize();
                eprintln!("P3 {} {:.3}", label, __pt.elapsed().as_secs_f64() * 1e3);
                __pt = std::time::Instant::now();
            }
        };
        // Один bf16-каст входа на qkv/z/ab (NVFP4-путь принимает bf16 A).
        // Малые f32-фикстуры (веса F32) оставляем в f32.
        let x_bf = if matches!(w.qkv.dtype(), crate::dtype::Dtype::BF16) {
            b.cast_to_bf16(x)?
        } else {
            None
        };
        __p3(b, "gdn_cast");
        let xr: &Tensor = x_bf.as_ref().unwrap_or(x);
        // mixed = conv(x·Wqkv) с переносом conv-хвоста.
        // Prefill (t>=32, kdim=vdim=128): проекции и промежуточные буферы
        // GDN идут в bf16 — вдвое меньше трафика conv/delta/norm без
        // отдельного cast-ядра; decode/малые фикстуры остаются f32.
        let use_bf16_gdn = std::env::var("QWEN4_GDN_BF16").is_ok()
            && t >= 32
            && w.k_dim == 128
            && w.v_dim == 128;
        let use_z_bf = (use_bf16_gdn
            || std::env::var("QWEN4_GDN_Z_BF16").is_ok_and(|v| v != "0" && v != "off"))
            && t >= 32
            && w.k_dim == 128
            && w.v_dim == 128;
        let use_z_f16 = std::env::var("QWEN4_GDN_Z_F16")
            .is_ok_and(|v| v != "0" && v != "off")
            && t >= 32
            && w.k_dim == 128
            && w.v_dim == 128
            && w.z_f16.is_some();
        let need_xf16 = t >= 32
            && w.k_dim == 128
            && w.v_dim == 128
            && (w.qkv_f16.is_some() || (use_z_f16 && w.z_f16.is_some()))
            && xr.is_bf16_rows();
        let xf16_opt = if need_xf16 {
            b.cast_to_f16_rows(xr)?
        } else {
            None
        };
        let mut z_bf_opt: Option<Tensor> = None;
        if use_z_bf {
            if let Ok(zb) = b.empty_bf16_rows(vec![t, value_dim]) {
                if b.gemm_nt_bf16_out(xr, &w.z, &zb)? {
                    z_bf_opt = Some(zb);
                }
            }
        }
        let mut z_f16_opt: Option<Tensor> = None;
        if z_bf_opt.is_none() && use_z_f16 {
            if let (Some(xf), Some(wzf)) = (xf16_opt.as_ref(), w.z_f16.as_ref()) {
                if let Ok(zf) = b.empty_f16_rows(vec![t, value_dim]) {
                    if b.gemm_nt_f16_out(xf, wzf, &zf)? {
                        z_f16_opt = Some(zf);
                    }
                }
            }
        }
        let bf16_z = z_bf_opt.is_some();
        let nk = w.k_heads * w.k_dim;
        let nv = w.v_heads * w.v_dim;
        let want_proj_bf = std::env::var("QWEN4_GDN_PROJ_BF16")
            .is_ok_and(|v| v != "0" && v != "off")
            && t >= 32
            && w.k_dim == 128
            && w.v_dim == 128
            && w.conv_k == 4
            && conv_dim == 2 * nk + nv
            && std::env::var("QWEN4_GDN_CONVFUSE")
                .map(|v| v != "0" && v != "off")
                .unwrap_or(true)
            && !std::env::var("QWEN4_GDN_BF16").is_ok();
        let mut proj_bf_opt: Option<Tensor> = None;
        if want_proj_bf {
            if let Ok(pb) = b.empty_bf16_rows(vec![t, conv_dim]) {
                if b.gemm_nt_bf16_out(xr, &w.qkv, &pb)? {
                    proj_bf_opt = Some(pb);
                }
            }
        }
        let want_proj_f16 = std::env::var("QWEN4_GDN_PROJ_F16")
            .is_ok_and(|v| v != "0" && v != "off")
            && t >= 32
            && w.k_dim == 128
            && w.v_dim == 128
            && w.conv_k == 4
            && conv_dim == 2 * nk + nv
            && std::env::var("QWEN4_GDN_CONVFUSE")
                .map(|v| v != "0" && v != "off")
                .unwrap_or(true)
            && proj_bf_opt.is_none()
            && w.qkv_f16.is_some();
        let mut proj_f16_opt: Option<Tensor> = None;
        if want_proj_f16 {
            if let (Some(xf), Some(wqf)) = (xf16_opt.as_ref(), w.qkv_f16.as_ref()) {
                if let Ok(pf) = b.empty_f16_rows(vec![t, conv_dim]) {
                    if b.gemm_nt_f16_out(xf, wqf, &pf)? {
                        proj_f16_opt = Some(pf);
                    }
                }
            }
        }
        let mut proj_f32_opt: Option<Tensor> = None;
        if proj_bf_opt.is_none() && proj_f16_opt.is_none() {
            let mut proj = b.empty(vec![t, conv_dim])?;
            gemm_dense(b, xr, &w.qkv, &mut proj)?;
            proj_f32_opt = Some(proj);
        }
        let proj_ref: &Tensor = proj_f16_opt
            .as_ref()
            .or(proj_bf_opt.as_ref())
            .or(proj_f32_opt.as_ref())
            .unwrap();
        if let Some(s) = st.as_deref_mut() {
            // На prefill (t>=32) last_proj не нужен: откат спека работает по
            // последнему decode-forward (t<32), и хранение 30×128 МБ
            // prefill-буферов только засоряет пул и вызывает cudaMalloc на
            // каждом слое следующего запроса.
            if t < 32 {
                s.last_proj = proj_f32_opt.as_ref().map(|p| p.clone());
            } else {
                s.last_proj = None;
            }
        }
        // z [t, value_dim]; a/b [t, Hv]
        let z = if let Some(zf16) = z_f16_opt {
            zf16
        } else if let Some(zb) = z_bf_opt {
            zb
        } else {
            let mut zf = b.empty(vec![t, value_dim])?;
            gemm_dense(b, xr, &w.z, &mut zf)?;
            zf
        };
        let hv = w.v_heads;
        let (g, beta) = if let Some(ab) = w.ab.as_ref() {
            // Совмещённая проекция: один GEMM [t, 2·Hv] и row-гейты.
            let mut bar = b.empty(vec![t, 2 * hv])?;
            gemm_dense_many(b, xr, &[(ab, &bar)])?;
            __p3(b, "gdn_proj");
            b.gdn_gates_row(&bar, &w.dt_bias, &w.a_neg)?
        } else {
            let mut a = b.empty(vec![t, hv])?;
            let mut bb = b.empty(vec![t, hv])?;
            gemm_dense_many(b, xr, &[(&w.aproj, &a), (&w.bproj, &bb)])?;
            // ba: CUDA-ядро gdn_gates ждёт ПЛОСКУЮ раскладку [a_all | b_all]
            // (первая половина буфера — a, вторая — b), а не построчное [a|b].
            let mut ba = b.empty(vec![t, 2 * hv])?;
            {
                let ba2 = ba.view(vec![1, 2, t * hv]);
                let a3 = a.view(vec![1, 1, t * hv]);
                let b3 = bb.view(vec![1, 1, t * hv]);
                b.row_write(&ba2, &a3, 0)?;
                b.row_write(&ba2, &b3, 1)?;
            }
            b.gdn_gates(&ba, &w.dt_bias, &w.a_neg)?
        };
        // Fused хвост (CUDA): conv+silu+state → l2norm q/k → delta packed.
        // ssm пишется в НОВЫЙ буфер (ssm_out), старый не мутируется — снимок
        // для отката спека тогда zero-copy (clone Tensor-хендла), без
        // копирования 60 МБ состояний на каждом окне.
        let mut fused: Option<(Tensor, Tensor, Tensor)> = None;
        if let Some(s) = st.as_deref() {
            let ns = b.empty(vec![w.v_heads, w.v_dim, w.k_dim])?;
            if let Some((o, nc)) = b.gdn_qwen4_tail(
                proj_ref,
                &w.conv,
                &s.conv,
                &s.ssm,
                &ns,
                &g,
                &beta,
                t,
                conv_dim,
                w.conv_k,
                w.k_dim,
                nk,
                w.v_heads,
                1e-6,
            )? {
                fused = Some((o, nc, ns));
            }
        } else {
            let zc = b.zeros_clean(vec![conv_dim, w.conv_k - 1])?;
            let zs = b.zeros_clean(vec![w.v_heads, w.v_dim, w.k_dim])?;
            let ns = b.empty(vec![w.v_heads, w.v_dim, w.k_dim])?;
            if let Some((o, nc)) = b.gdn_qwen4_tail(
                proj_ref,
                &w.conv,
                &zc,
                &zs,
                &ns,
                &g,
                &beta,
                t,
                conv_dim,
                w.conv_k,
                w.k_dim,
                nk,
                w.v_heads,
                1e-6,
            )? {
                fused = Some((o, nc, ns));
            }
        }
        let out3 = if let Some((o, nc, ns)) = fused {
            if let Some(s) = st.as_deref_mut() {
                s.conv = nc;
                s.ssm = ns;
                s.last_q = None;
                s.last_k = None;
                s.last_v = None;
                s.last_g = Some(g.clone());
                s.last_beta = Some(beta.clone());
            }
            o
        } else {
            let proj = proj_f32_opt.as_ref().ok_or_else(|| {
                BackendError::UnsupportedFormat(
                    "GDN: bf16 proj без convfuse-пути не поддержан".into(),
                )
            })?;
            let (conv, new_conv) = match st.as_deref() {
                Some(s) => {
                    let (y, ns) = b.gdn_conv(&proj, &w.conv, &s.conv)?;
                    (y, Some(ns))
                }
                None => {
                    let z = b.zeros_clean(vec![conv_dim, w.conv_k - 1])?;
                    let (y, _) = b.gdn_conv(&proj, &w.conv, &z)?;
                    (y, None)
                }
            };
            if let (Some(s), Some(ns)) = (st.as_deref_mut(), new_conv) {
                s.conv = ns;
            }
            let mut conv_s = b.empty(vec![t, conv_dim])?;
            b.silu(&conv, &mut conv_s)?;
            let conv = conv_s;
            // split conv → q,k,v: непрерывные срезы последней оси (device)
            let qf = b.empty(vec![t, nk])?;
            let kf = b.empty(vec![t, nk])?;
            let vf = b.empty(vec![t, nv])?;
            b.slice_last(&conv, &qf, 0)?;
            b.slice_last(&conv, &kf, nk)?;
            b.slice_last(&conv, &vf, 2 * nk)?;
            let q = qf.view(vec![t, w.k_heads, w.k_dim]);
            let k = kf.view(vec![t, w.k_heads, w.k_dim]);
            let v = vf.view(vec![t, w.v_heads, w.v_dim]);
            // l2-норма голов
            let q = b.gdn_l2norm(&q, w.k_dim, 1e-6)?;
            let k = b.gdn_l2norm(&k, w.k_dim, 1e-6)?;
            let (out3, new_ssm) = match st.as_deref() {
                Some(s) => {
                    let (o, ns) = b.gdn_delta_rule_rpt(&q, &k, &v, &g, &beta, &s.ssm)?;
                    (o, Some(ns))
                }
                None => {
                    let z = b.zeros_clean(vec![w.v_heads, w.v_dim, w.k_dim])?;
                    let (o, _) = b.gdn_delta_rule_rpt(&q, &k, &v, &g, &beta, &z)?;
                    (o, None)
                }
            };
            if let (Some(s), Some(ns)) = (st.as_deref_mut(), new_ssm) {
                s.ssm = ns;
            }
            if let Some(s) = st.as_deref_mut() {
                s.last_q = Some(q.clone());
                s.last_k = Some(k.clone());
                s.last_v = Some(v.clone());
                s.last_g = Some(g.clone());
                s.last_beta = Some(beta.clone());
            }
            out3
        };
        __p3(b, "gdn_tail");
        // norm_gated: те же буферы в форме [t·hv, vd] (zero-copy view)
        let flat = out3.view(vec![t * w.v_heads, w.v_dim]);
        let zflat = z.view(vec![t * w.v_heads, w.v_dim]);
        // RMSNormGated Qwen4 = RMSNorm(вес БЕЗ 1+; одна группа = vd) ⊙ sigmoid(z).
        // Опа `gdn_norm_gated` не используем: его ядро/дефолт считают
        // z·σ(z) (гейт qwen35), а в Qwen4 reference — просто σ(z).
        if t >= 32 {
            if let Ok(mut gb) = b.empty_bf16_rows(vec![t * w.v_heads, w.v_dim]) {
                if b.gdn_norm_gated_sigmoid_bf16(&flat, &zflat, &w.norm, &gb, eps)? {
                    __p3(b, "gdn_norm");
                    let gn2b = gb.view_offset(vec![t, value_dim], 0);
                    let mut yb = b.empty(vec![t, h])?;
                    gemm_dense(b, &gn2b, &w.out_proj, &mut yb)?;
                    __p3(b, "gdn_out");
                    return Ok(yb);
                }
            }
        }
        let mut gn = b.empty(vec![t * w.v_heads, w.v_dim])?;
        if !b.gdn_norm_gated_sigmoid(&flat, &zflat, &w.norm, &mut gn, eps)? {
            let mut nrm = b.empty(vec![t * w.v_heads, w.v_dim])?;
            b.rmsnorm_grouped(&flat, &w.norm, &mut nrm, w.v_dim, eps, false)?;
            b.sigmoid_mul(&nrm, &zflat, &mut gn)?;
        }
        // out_proj ждёт [t, hv·vd] (головы подряд в строке), а norm_gated дал
        // [t·hv, vd]: тот же буфер, другая форма.
        __p3(b, "gdn_norm");
        let gn2 = gn.view_offset(vec![t, value_dim], 0);
        let mut y = b.empty(vec![t, h])?;
        gemm_dense(b, &gn2, &w.out_proj, &mut y)?;
        __p3(b, "gdn_out");
        Ok(y)
    }

    pub fn attn_forward(
        &self,
        b: &dyn Backend,
        w: &DevAttn,
        x: &Tensor,
        t: usize,
        h: usize,
        eps: f32,
    ) -> Result<Tensor, BackendError> {
        self.attn_forward_state(b, w, x, t, h, eps, None, None)
    }

    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn attn_forward_state(
        &self,
        b: &dyn Backend,
        w: &DevAttn,
        x: &Tensor,
        t: usize,
        h: usize,
        eps: f32,
        kv: Option<&mut crate::nn::KvCache>,
        qsa: Option<&mut DevQsaState>,
    ) -> Result<Tensor, BackendError> {
        self.attn_forward_state_rope(b, w, x, t, h, eps, kv, qsa, None)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn attn_forward_state_rope(
        &self,
        b: &dyn Backend,
        w: &DevAttn,
        x: &Tensor,
        t: usize,
        h: usize,
        eps: f32,
        kv: Option<&mut crate::nn::KvCache>,
        qsa: Option<&mut DevQsaState>,
        rope: Option<(&Tensor, &Tensor, usize)>,
    ) -> Result<Tensor, BackendError> {
        let nh = w.n_heads;
        let hd = w.hd;
        let mut __pt = std::time::Instant::now();
        let mut __p3 = |b: &dyn Backend, label: &str| {
            if prof3_on() {
                let _ = b.synchronize();
                eprintln!("P3 {} {:.3}", label, __pt.elapsed().as_secs_f64() * 1e3);
                __pt = std::time::Instant::now();
            }
        };
        let kindex = kv.as_deref().map(|c| c.pos).unwrap_or(0);
        let x_bf = if matches!(w.q_proj.dtype(), crate::dtype::Dtype::BF16) {
            b.cast_to_bf16(x)?
        } else {
            None
        };
        let xr: &Tensor = x_bf.as_ref().unwrap_or(x);
        let mut qg = b.empty(vec![t, nh * 2 * hd])?;
        let mut kk = b.empty(vec![t, w.n_kv * hd])?;
        let mut vv = b.empty(vec![t, w.n_kv * hd])?;
        gemm_dense_many(
            b,
            xr,
            &[
                (&w.q_proj, &qg),
                (&w.k_proj, &kk),
                (&w.v_proj, &vv),
            ],
        )?;
        __p3(b, "attn_proj");
        // Срезы q/gate из [q|gate] не материализуем на быстром пути:
        // RMSNorm+RoPE читает q со шагом 2·nh·hd, flash — gate со смещением
        // nh·hd; копии создаются только фолбэк-веткам (не-CUDA/без flash).
        let mut gate_opt: Option<Tensor> = None;
        // Нормы голов: вес в чекпойнте — [hd] и ОДИН на все головы (reference:
        // RMSNorm(head_dim)), а групповая норма индексирует w[g*group+i] —
        // поэтому реплицируем вес по головам.
        let rep_w = |src: &Tensor, heads: usize| -> Result<Tensor, BackendError> {
            let v = b.to_cpu_f32(src)?;
            let mut full = vec![0.0f32; heads * hd];
            for hh in 0..heads {
                full[hh * hd..(hh + 1) * hd].copy_from_slice(&v);
            }
            b.from_cpu_f32(&full, vec![heads * hd])
        };
        // В реальной модели нормы уже реплицированы при загрузке; в малой
        // фикстуре вес [hd] — реплицируем здесь (только там).
        let q_owned;
        let q_norm_full: &Tensor = if w.q_norm.numel() == nh * hd {
            &w.q_norm
        } else {
            q_owned = rep_w(&w.q_norm, nh)?;
            &q_owned
        };
        let k_owned;
        let k_norm_full: &Tensor = if w.k_norm.numel() == w.n_kv * hd {
            &w.k_norm
        } else {
            k_owned = rep_w(&w.k_norm, w.n_kv)?;
            &k_owned
        };
        // Частичный RoPE по головам (rotate_half): первые hd·partial каналов.
        // Таблица может быть предвычислена сессией один раз на forward (одна
        // и та же для всех full-attention слоёв позиции kindex).
        let ct_owned;
        let st_owned;
        let rot;
        let (ct, st): (&Tensor, &Tensor) = if let Some((c, s, r)) = rope {
            rot = r;
            (c, s)
        } else {
            let (cos, sin) =
                crate::qwen4_attn::rope_tables_at(kindex, t, hd, w.partial, w.theta);
            let rr = cos.len() / t;
            let half = rr / 2;
            let mut ch = vec![0.0f32; t * half];
            let mut sh = vec![0.0f32; t * half];
            for r in 0..t {
                ch[r * half..(r + 1) * half].copy_from_slice(&cos[r * rr..r * rr + half]);
                sh[r * half..(r + 1) * half].copy_from_slice(&sin[r * rr..r * rr + half]);
            }
            ct_owned = b.from_cpu_f32(&ch, vec![t, half])?;
            st_owned = b.from_cpu_f32(&sh, vec![t, half])?;
            rot = rr;
            (&ct_owned, &st_owned)
        };
        let half = rot / 2;
        // Fused norm+RoPE (одно ядро на q/k/idx-q; фолбэк — старые два).
        let mut qn = b.empty(vec![t, nh * hd])?;
        if !b.rmsnorm_rope_head_strided(
            &qg,
            q_norm_full,
            &ct,
            &st,
            &qn,
            t,
            nh,
            hd,
            rot,
            eps,
            true,
            2 * nh * hd,
            0,
        )? {
            let mut q = b.empty(vec![t, nh * hd])?;
            b.slice_last(&qg, &mut q, 0)?;
            if !b.rmsnorm_rope_head(&q, q_norm_full, &ct, &st, &qn, t, nh, hd, rot, eps, true)?
            {
                let mut qt = b.empty(vec![t, nh * hd])?;
                norm_grouped(b, &q, q_norm_full, &mut qt, hd, eps, true)?;
                let qt3 = qt.view_offset(vec![1, t, nh * hd], 0);
                let qn3 = qn.view_offset(vec![1, t, nh * hd], 0);
                b.rope_head(&qt3, &ct, &st, &qn3, nh, rot)?;
            }
        }
        let mut kn = b.empty(vec![t, w.n_kv * hd])?;
        if !b.rmsnorm_rope_head(
            &kk,
            k_norm_full,
            &ct,
            &st,
            &kn,
            t,
            w.n_kv,
            hd,
            rot,
            eps,
            true,
        )? {
            let mut kt = b.empty(vec![t, w.n_kv * hd])?;
            norm_grouped(b, &kk, k_norm_full, &mut kt, hd, eps, true)?;
            let kt3 = kt.view_offset(vec![1, t, w.n_kv * hd], 0);
            let kn3 = kn.view_offset(vec![1, t, w.n_kv * hd], 0);
            b.rope_head(&kt3, &ct, &st, &kn3, w.n_kv, rot)?;
        }
        __p3(b, "attn_norm");
        if let Some(cache) = kv {
            let block_topk = self.cfg.idx_budget / self.cfg.idx_ratio;
            let causal_limit = (block_topk + 1) * self.cfg.idx_ratio - 1;
            let tkv = kindex + t;
            let mut qsa = qsa;
            // Индексная проекция + пул QSA обновляется на любой длине (блоки
            // копятся для будущих длинных шагов/декода).
            let mut idx_opt: Option<Tensor> = None;
            if let Some(qs) = qsa.as_deref_mut() {
                let mut idx = b.empty(vec![t, (w.idx_heads + 1) * w.idx_dim])?;
                gemm_dense(b, xr, &w.idx_qk, &mut idx)?;
                let mut ik = b.empty(vec![t, w.idx_dim])?;
                b.slice_last(&idx, &mut ik, w.idx_heads * w.idx_dim)?;
                qs.last_idx_k = Some(ik.clone());
                qs.update_pooled(
                    b,
                    &self.cfg,
                    &ik,
                    kindex,
                    t,
                    &w.idx_k_ln,
                    w.idx_dim,
                    hd,
                    w.partial,
                    w.theta,
                )?;
                idx_opt = Some(idx);
                __p3(b, "attn_idx");
            }
            let force_sparse = qsa.as_deref().is_some_and(|q| q.force_sparse);
            let force_dense = qsa.as_deref().is_some_and(|q| q.force_dense);
            // Префилл (t>1) с индексером идёт разреженным путём ВСЕГДА, а не
            // только после causal_limit: dense-ветка для t≤2051 считала
            // QSA-маску на CPU (O(t²·heads·idx_dim), 3.5 с на чанк 2048) и
            // гоняла q/k/v через хост. При nb_use ≤ block_topk выбор возвращает
            // все видимые блоки — результат тот же (паритет проверен тестом
            // qsa_force_sparse_matches_dense_short).
            let sparse_mode = !force_dense
                && (tkv > causal_limit
                    || force_sparse
                    || (qsa.is_some() && t > 1));
            if sparse_mode && qsa.is_none() {
                return Err(BackendError::UnsupportedFormat(format!(
                    "QSA sparse: visible={tkv} > {causal_limit}, состояния индексера нет"
                )));
            }
            // k/v — в кэш (f32→f16 на записи), attn читает весь префикс
            let k3 = kn.view(vec![1, t, w.n_kv * hd]);
            let v3 = vv.view(vec![1, t, w.n_kv * hd]);
            cache.update(b, &k3, &v3)?;
            __p3(b, "attn_kv");
            let o2: Tensor = if sparse_mode {
                let qs = qsa.as_deref().unwrap();
                let idx = idx_opt.expect("idx в sparse-режиме");
                let ratio = self.cfg.idx_ratio;
                let idx_dim = w.idx_dim;
                // q индексера: норма по головам + RoPE абсолютных позиций
                let mut iq = b.empty(vec![t, w.idx_heads * idx_dim])?;
                b.slice_last(&idx, &mut iq, 0)?;
                let iq_ln_owned;
                let iq_ln: &Tensor = if w.idx_q_ln.numel() == w.idx_heads * idx_dim {
                    &w.idx_q_ln
                } else {
                    let v = b.to_cpu_f32(&w.idx_q_ln)?;
                    let mut full = vec![0.0f32; w.idx_heads * idx_dim];
                    for hh in 0..w.idx_heads {
                        full[hh * idx_dim..(hh + 1) * idx_dim].copy_from_slice(&v);
                    }
                    iq_ln_owned = b.from_cpu_f32(&full, vec![w.idx_heads * idx_dim])?;
                    &iq_ln_owned
                };
                let mut iqr = b.empty(vec![t, w.idx_heads * idx_dim])?;
                if !b.rmsnorm_rope_head(
                    &iq,
                    iq_ln,
                    &ct,
                    &st,
                    &iqr,
                    t,
                    w.idx_heads,
                    idx_dim,
                    rot,
                    eps,
                    true,
                )? {
                    let mut iqn = b.empty(vec![t, w.idx_heads * idx_dim])?;
                    norm_grouped(b, &iq, iq_ln, &mut iqn, idx_dim, eps, true)?;
                    let iqn3 = iqn.view_restricted(vec![1, t, w.idx_heads * idx_dim]);
                    let iqr3 = iqr.view_restricted(vec![1, t, w.idx_heads * idx_dim]);
                    b.rope_head(&iqn3, &ct, &st, &iqr3, w.idx_heads, rot)?;
                }
                let q_idx = iqr;
                __p3(b, "attn_iqn");
                let qw = w.idx_heads * idx_dim;
                let nb_total = qs.nblocks;
                let chunk = 256usize.min(t.max(1));
                // Префилл на cuBLAS-внимании с плотной маской (выбранные
                // блоки QSA + каузальный хвост): тензорные ядра вместо
                // скалярного qsa_sparse_attn. Бюджет маски/скоринга — до
                // 24M ячеек (~96 МБ маски); дальше — прежний разреженный путь.
                let dense_ok = t >= 32
                    && (t as u64).saturating_mul(tkv as u64) <= 24_000_000;
                if dense_ok {
                    // Fused FlashAttention по битовой маске (CUDA, hd=256):
                    // без f32-маски [t,tkv] и без материализации score/P;
                    // сразу гасит sigmoid(gate) и отдаёт bf16 под out_proj.
                    if b.attn_prefill_flash_bits_supported(hd, nh, w.n_kv) {
                        let words = tkv.div_ceil(32);
                        if let Ok(bits) = b.empty(vec![t, words]) {
                            let all_visible = (kindex + t) / ratio <= block_topk;
                            let mut built = true;
                            if all_visible {
                                built = b.qsa_mask_bits_causal(
                                    &bits, t, 0, tkv, words, kindex,
                                )?;
                            } else {
                                for c0 in (0..t).step_by(chunk) {
                                    let c1 = (c0 + chunk).min(t);
                                    let c = c1 - c0;
                                    let pos0_abs = kindex + c0;
                                    let nb_use = ((pos0_abs + c) / ratio).min(nb_total);
                                    // Если в этом чанке все видимые блоки попадают
                                    // в бюджет topk — выбор QSA тождественен каузальной
                                    // маске (первые ~2048 позиций на 4K), скоринг не нужен.
                                    if nb_use <= block_topk {
                                        if !b.qsa_mask_bits_causal(
                                            &bits, c, c0, tkv, words, pos0_abs,
                                        )? {
                                            built = false;
                                            break;
                                        }
                                        continue;
                                    }
                                    let q_chunk_owned;
                                    let q_chunk: &Tensor = if c0 == 0 && c == t {
                                        &q_idx
                                    } else {
                                        q_chunk_owned = b.empty(vec![c, qw])?;
                                        b.copy_range(&q_idx, c0 * qw, &q_chunk_owned, 0, c * qw)?;
                                        &q_chunk_owned
                                    };
                                    let sel = b.empty(vec![c, block_topk])?;
                                    if nb_use > 0 {
                                        let pooled_use = qs.pooled.view_restricted(vec![nb_use, idx_dim]);
                                        let nb_alloc = nb_use.div_ceil(256) * 256;
                                        let scores = b.empty(vec![c, nb_alloc])?;
                                        if !b.qsa_scores_gemm(
                                            q_chunk,
                                            &pooled_use,
                                            &scores,
                                            nb_use,
                                            nb_alloc,
                                            w.idx_heads,
                                            idx_dim,
                                            1.0 / (idx_dim as f32).sqrt(),
                                        )? {
                                            b.qsa_scores(
                                                q_chunk,
                                                &pooled_use,
                                                &scores,
                                                nb_use,
                                                w.idx_heads,
                                                idx_dim,
                                                1.0 / (idx_dim as f32).sqrt(),
                                            )?;
                                        }
                                        b.qsa_select(
                                            &scores,
                                            nb_use,
                                            &sel,
                                            pos0_abs,
                                            ratio,
                                            block_topk,
                                        )?;
                                    }
                                    if !b.qsa_mask_bits_dense(
                                        &sel, &bits, c, c0, tkv, words,
                                        pos0_abs, ratio, block_topk,
                                    )? {
                                        built = false;
                                        break;
                                    }
                                }
                            }
                            if built {
                                __p3(b, "attn_mask");
                                let q3 = qn.view(vec![1, t, nh * hd]);
                                let mut gated_bf = b.empty_bf16_rows(vec![t, nh * hd])?;
                                if b.attn_ar_prefill_flash_bits_strided(
                                    &q3,
                                    &cache.view(),
                                    &cache.view_v(),
                                    &bits,
                                    &qg,
                                    &mut gated_bf,
                                    nh,
                                    w.n_kv,
                                    hd,
                                    kindex,
                                    nh * hd,
                                    2 * nh * hd,
                                )? {
                                    __p3(b, "attn_core");
                                    let mut y = b.empty(vec![t, h])?;
                                    gemm_dense(b, &gated_bf, &w.o_proj, &mut y)?;
                                    __p3(b, "attn_out");
                                    return Ok(y);
                                }
                            }
                        }
                    }
                    let mut mask = b.empty(vec![t, tkv])?;
                    let all_visible = (kindex + t) / ratio <= block_topk;
                    if all_visible {
                        b.qsa_mask_causal(&mask, t, 0, tkv, kindex)?;
                    } else {
                        for c0 in (0..t).step_by(chunk) {
                            let c1 = (c0 + chunk).min(t);
                            let c = c1 - c0;
                            let pos0_abs = kindex + c0;
                            let nb_use = ((pos0_abs + c) / ratio).min(nb_total);
                            let q_chunk_owned;
                            let q_chunk: &Tensor = if c0 == 0 && c == t {
                                &q_idx
                            } else {
                                q_chunk_owned = b.empty(vec![c, qw])?;
                                b.copy_range(&q_idx, c0 * qw, &q_chunk_owned, 0, c * qw)?;
                                &q_chunk_owned
                            };
                            let sel = b.empty(vec![c, block_topk])?;
                            if nb_use > 0 {
                                let pooled_use = qs.pooled.view_restricted(vec![nb_use, idx_dim]);
                                let nb_alloc = nb_use.div_ceil(256) * 256;
                                let scores = b.empty(vec![c, nb_alloc])?;
                                if !b.qsa_scores_gemm(
                                    q_chunk,
                                    &pooled_use,
                                    &scores,
                                    nb_use,
                                    nb_alloc,
                                    w.idx_heads,
                                    idx_dim,
                                    1.0 / (idx_dim as f32).sqrt(),
                                )? {
                                    b.qsa_scores(
                                        q_chunk,
                                        &pooled_use,
                                        &scores,
                                        nb_use,
                                        w.idx_heads,
                                        idx_dim,
                                        1.0 / (idx_dim as f32).sqrt(),
                                    )?;
                                }
                                b.qsa_select(
                                    &scores,
                                    nb_use,
                                    &sel,
                                    pos0_abs,
                                    ratio,
                                    block_topk,
                                )?;
                            }
                            b.qsa_mask_dense(
                                &sel,
                                &mask,
                                c,
                                c0,
                                tkv,
                                pos0_abs,
                                ratio,
                                block_topk,
                            )?;
                        }
                    }
                    __p3(b, "attn_mask");
                    let q3 = qn.view(vec![1, t, nh * hd]);
                    let mut o = b.empty(vec![1, t, nh * hd])?;
                    b.attn_ar_prefill_causal(
                        &q3,
                        &cache.view(),
                        &cache.view_v(),
                        Some(&mask),
                        &mut o,
                        nh,
                        w.n_kv,
                        hd,
                        kindex,
                    )?;
                    __p3(b, "attn_core");
                    o.view(vec![t, nh * hd])
                } else {
                // выбор блоков и разреженное внимание по чанкам запросов
                let mut out_sp = b.empty(vec![t, nh * hd])?;
                for c0 in (0..t).step_by(chunk) {
                    let c1 = (c0 + chunk).min(t);
                    let c = c1 - c0;
                    let pos0_abs = kindex + c0;
                    let nb_use = ((pos0_abs + c) / ratio).min(nb_total);
                    let q_chunk_owned;
                    let q_chunk: &Tensor = if c0 == 0 && c == t {
                        &q_idx
                    } else {
                        q_chunk_owned = b.empty(vec![c, qw])?;
                        b.copy_range(&q_idx, c0 * qw, &q_chunk_owned, 0, c * qw)?;
                        &q_chunk_owned
                    };
                    let sel = b.empty(vec![c, block_topk])?;
                    if nb_use > 0 {
                        let pooled_use = qs.pooled.view_restricted(vec![nb_use, idx_dim]);
                        // Выровненный шаг строк пула, чтобы размер буфера
                        // брался из пула и не аллоцировался на каждый токен.
                        let nb_alloc = nb_use.div_ceil(256) * 256;
                        let scores = b.empty(vec![c, nb_alloc])?;
                        if !b.qsa_scores_gemm(
                            q_chunk,
                            &pooled_use,
                            &scores,
                            nb_use,
                            nb_alloc,
                            w.idx_heads,
                            idx_dim,
                            1.0 / (idx_dim as f32).sqrt(),
                        )? {
                            b.qsa_scores(
                                q_chunk,
                                &pooled_use,
                                &scores,
                                nb_use,
                                w.idx_heads,
                                idx_dim,
                                1.0 / (idx_dim as f32).sqrt(),
                            )?;
                        }
                        b.qsa_select(&scores, nb_use, &sel, pos0_abs, ratio, block_topk)?;
                    }
                    b.qsa_attn(
                        &qn,
                        cache.k_ref(),
                        cache.v_ref(),
                        &sel,
                        &mut out_sp,
                        c0,
                        pos0_abs,
                        ratio,
                        block_topk,
                        nh,
                        w.n_kv,
                        hd,
                    )?;
                }
                out_sp
                }
            } else {
                let q3 = qn.view(vec![1, t, nh * hd]);
                let mask_t = if t > 1 {
                    let mut buf = vec![0.0f32; t * tkv];
                    for i in 0..t {
                        for j in 0..tkv {
                            if j > kindex + i {
                                buf[i * tkv + j] = -1e9;
                            }
                        }
                    }
                    Some(b.from_cpu_f32(&buf, vec![t, tkv])?)
                } else {
                    None
                };
                let mut o = b.empty(vec![1, t, nh * hd])?;
                b.attn_ar_prefill_causal(
                    &q3,
                    &cache.view(),
                    &cache.view_v(),
                    mask_t.as_ref(),
                    &mut o,
                    nh,
                    w.n_kv,
                    hd,
                    kindex,
                )?;
                o.view(vec![t, nh * hd])
            };
            if gate_opt.is_none() {
                let mut g = b.empty(vec![t, nh * hd])?;
                b.slice_last(&qg, &mut g, nh * hd)?;
                gate_opt = Some(g);
            }
            let gate = gate_opt.as_ref().unwrap();
            let mut gated = b.empty(vec![t, nh * hd])?;
            b.sigmoid_mul(&o2, gate, &mut gated)?;
            __p3(b, "attn_gate");
            let mut y = b.empty(vec![t, h])?;
            gemm_dense(b, &gated, &w.o_proj, &mut y)?;
            __p3(b, "attn_out");
            return Ok(y);
        }
        // индексные q/k
        let mut idx = b.empty(vec![t, (w.idx_heads + 1) * w.idx_dim])?;
        gemm_dense(b, xr, &w.idx_qk, &mut idx)?;
        let mut iq = b.empty(vec![t, w.idx_heads * w.idx_dim])?;
        b.slice_last(&idx, &mut iq, 0)?;
        let mut iqn = b.empty(vec![t, w.idx_heads * w.idx_dim])?;
        let iq_ln_owned;
        let iq_ln_full: &Tensor = if w.idx_q_ln.numel() == w.idx_heads * w.idx_dim {
            &w.idx_q_ln
        } else {
            let v = b.to_cpu_f32(&w.idx_q_ln)?;
            let mut full = vec![0.0f32; w.idx_heads * w.idx_dim];
            for hh in 0..w.idx_heads {
                full[hh * w.idx_dim..(hh + 1) * w.idx_dim].copy_from_slice(&v);
            }
            iq_ln_owned = b.from_cpu_f32(&full, vec![w.idx_heads * w.idx_dim])?;
            &iq_ln_owned
        };
        norm_grouped(b, &iq, iq_ln_full, &mut iqn, w.idx_dim, eps, true)?;
        let mut ik = b.empty(vec![t, w.idx_dim])?;
        b.slice_last(&idx, &mut ik, w.idx_heads * w.idx_dim)?;
        // QSA-маска: host (малая t); на больших — ядро (M2.cuda)
        let mask = self.qsa_mask_host(b, &iqn, &ik, t, h, w)?;
        // attention: attn_ar ждёт q [B,T,D]; mask — bias (0/-1e9)
        let mut q3 = b.empty(vec![1, t, nh * hd])?;
        {
            let qv = b.to_cpu_f32(&qn)?;
            q3 = b.from_cpu_f32(&qv, vec![1, t, nh * hd])?;
        }
        let mut k3 = b.empty(vec![1, t, w.n_kv * hd])?;
        {
            let kv = b.to_cpu_f32(&kn)?;
            k3 = b.from_cpu_f32(&kv, vec![1, t, w.n_kv * hd])?;
        }
        let mut v3 = b.empty(vec![1, t, w.n_kv * hd])?;
        {
            let vv2 = b.to_cpu_f32(&vv)?;
            v3 = b.from_cpu_f32(&vv2, vec![1, t, w.n_kv * hd])?;
        }
        let mut mask_t = b.empty(vec![t, t])?;
        {
            let mut buf = vec![0.0f32; t * t];
            for r in 0..t {
                for c in 0..t {
                    buf[r * t + c] = if c > r || !mask[r * t + c] { -1e9 } else { 0.0 };
                }
            }
            mask_t = b.from_cpu_f32(&buf, vec![t, t])?;
        }
        let mut o = b.empty(vec![1, t, nh * hd])?;
        b.attn_ar(&q3, &k3, &v3, Some(&mask_t), &mut o, nh, w.n_kv, hd)?;
        // o * sigmoid(gate) → o_proj
        let mut ov = b.empty(vec![t, nh * hd])?;
        {
            let oo = b.to_cpu_f32(&o)?;
            ov = b.from_cpu_f32(&oo, vec![t, nh * hd])?;
        }
        if gate_opt.is_none() {
            let mut g = b.empty(vec![t, nh * hd])?;
            b.slice_last(&qg, &mut g, nh * hd)?;
            gate_opt = Some(g);
        }
        let gate = gate_opt.as_ref().unwrap();
        let mut gated = b.empty(vec![t, nh * hd])?;
        b.sigmoid_mul(&ov, gate, &mut gated)?;
        let mut y = b.empty(vec![t, h])?;
        gemm_dense(b, &gated, &w.o_proj, &mut y)?;
        Ok(y)
    }

    /// QSA-маска через host-эталон (нужны сырые idx-ключи и cos/sin по q).
    fn qsa_mask_host(
        &self,
        b: &dyn Backend,
        iq: &Tensor,
        ik: &Tensor,
        t: usize,
        _h: usize,
        w: &DevAttn,
    ) -> Result<Vec<bool>, BackendError> {
        // q уже l2-нормирован? нет: qsa_mask ждёт q ПОСЛЕ q_layernorm — iq уже
        // нормирован; RoPE не применён (в QSA маске RoPE нужен на q и pooled k).
        // Для первой итерации device-теста маску считаем host-эталоном по тем
        // же числам с RoPE — переносим через to_vec.
        let iqv = b.to_cpu_f32(&iq)?;
        let ikv = b.to_cpu_f32(&ik)?;
        let (cos, sin) = crate::qwen4_attn::rope_tables(t, w.hd, w.partial, w.theta);
        // RoPE на q индексных (rot = hd*partial — как у основных голов)
        let rot = cos.len() / t;
        let idx_heads = w.idx_heads;
        let idx_dim = w.idx_dim;
        let mut q = iqv.clone();
        for r in 0..t {
            for hh in 0..idx_heads {
                let off = (r * idx_heads + hh) * idx_dim;
                let half = rot / 2;
                for j in 0..half {
                    let a = q[off + j];
                    let bb = q[off + j + half];
                    q[off + j] = a * cos[r * rot + j] - bb * sin[r * rot + j];
                    q[off + j + half] = bb * cos[r * rot + j + half] + a * sin[r * rot + j + half];
                }
            }
        }
        let mask = crate::qwen4_attn::qsa_mask(
            &q,
            &ikv,
            &b.to_cpu_f32(&w.idx_k_ln)?,
            &cos,
            &sin,
            t,
            idx_heads,
            idx_dim,
            self.cfg.idx_ratio,
            self.cfg.idx_budget,
            self.cfg.eps,
        );
        Ok(mask)
    }

    pub fn moe_forward(
        &self,
        b: &dyn Backend,
        w: &DevMoe,
        x: &Tensor,
        t: usize,
        h: usize,
    ) -> Result<Tensor, BackendError> {
        self.moe_forward_opt(b, w, x, t, h, None)?
            .ok_or_else(|| BackendError::Shape("moe_forward: fused без fuse".into()))
    }

    pub(crate) fn moe_forward_opt(
        &self,
        b: &dyn Backend,
        w: &DevMoe,
        x: &Tensor,
        t: usize,
        h: usize,
        fuse: Option<&crate::backend::MoeInjectFuse<'_>>,
    ) -> Result<Option<Tensor>, BackendError> {
        let mut __pt = std::time::Instant::now();
        let mut __p3 = |b: &dyn Backend, label: &str| {
            if prof3_on() {
                let _ = b.synchronize();
                eprintln!("P3 {} {:.3}", label, __pt.elapsed().as_secs_f64() * 1e3);
                __pt = std::time::Instant::now();
            }
        };
        let e_count = w.gate.shape()[0];
        let inter = w.inter;
        let si = w.shared_inter;
        let x_bf = if w.lt.is_some()
            || matches!(w.gate.dtype(), crate::dtype::Dtype::BF16)
        {
            b.cast_to_bf16(x)?
        } else {
            None
        };
        let xr: &Tensor = x_bf.as_ref().unwrap_or(x);
        // роутер: логиты на устройстве, разбор строк — на хосте
        let mut logits = b.empty(vec![t, e_count])?;
        let lv = match &w.experts {
            DevExperts::F32 { .. } => Some(b.to_cpu_f32(&logits)?),
            DevExperts::Nvfp4 { .. } => None,
        };
        let mut routings: Vec<(Vec<usize>, Vec<f32>)> = Vec::with_capacity(t);
        if let Some(lv) = lv.as_ref() {
        for r in 0..t {
            let mut probs = vec![0.0f32; e_count];
            let mut mx = f32::NEG_INFINITY;
            for e in 0..e_count {
                let v = lv[r * e_count + e];
                probs[e] = v;
                mx = mx.max(v);
            }
            let mut sum = 0.0f32;
            for v in probs.iter_mut() {
                *v = (*v - mx).exp();
                sum += *v;
            }
            for v in probs.iter_mut() {
                *v /= sum;
            }
            let mut order: Vec<usize> = (0..e_count).collect();
            order.sort_by(|&a, &bb| probs[bb].total_cmp(&probs[a]).then(a.cmp(&bb)));
            let sel: Vec<usize> = order[..w.top_k].to_vec();
            let wsum: f32 = sel.iter().map(|&e| probs[e]).sum();
            let ws: Vec<f32> = sel.iter().map(|&e| probs[e] / wsum).collect();
            routings.push((sel, ws));
        }
        }

        // shared-эксперт — весь на устройстве (роутер + shared_gu — одной
        // квантизацией активации в FP4-группе)
        let mut sact = b.empty(vec![t, si])?;
        if let Some(gu) = w.shared_gu.as_ref() {
            let mut gou = b.empty(vec![t, 2 * si])?;
            gemm_dense_many(b, xr, &[(&w.gate, &logits), (gu, &gou)])?;
            b.silu_mul_fused(&gou, &mut sact, si)?;
        } else {
            let mut sg_t = b.empty(vec![t, si])?;
            let mut su_t = b.empty(vec![t, si])?;
            gemm_dense_many(
                b,
                xr,
                &[
                    (&w.gate, &logits),
                    (&w.shared_gate, &sg_t),
                    (&w.shared_up, &su_t),
                ],
            )?;
            b.silu_mul_tensors(&sg_t, &su_t, &mut sact)?;
        }
        let mut sdown = b.empty(vec![t, h])?;
        gemm_dense(b, &sact, &w.shared_down, &mut sdown)?;
        #[cfg(feature = "cuda")]
        let gate_is_bf16_rows = matches!(
            &w.shared_expert_gate.inner,
            crate::backend::TensorInner::CudaBF16Rows(_)
        );
        #[cfg(not(feature = "cuda"))]
        let gate_is_bf16_rows = false;
        let prefer_fused_combine = w.lt.is_some()
            && t * w.top_k >= e_count * 16
            && x.is_bf16_rows()
            && gate_is_bf16_rows;
        let make_shared = |b: &dyn Backend| -> Result<Tensor, BackendError> {
            let mut shared = b.empty(vec![t, h])?;
            if !b.moe_shared_scale(&sdown, x, &w.shared_expert_gate, &mut shared, t, h)? {
                let mut gtw = b.empty(vec![t, 1])?;
                gemm_dense(b, xr, &w.shared_expert_gate, &mut gtw)?;
                let mut gsig = b.empty(vec![t, 1])?;
                b.sigmoid(&gtw, &mut gsig)?;
                b.mul_rows(&sdown, &gsig.view(vec![t]), &mut shared)?;
            }
            Ok(shared)
        };
        let mut shared_opt: Option<Tensor> = if prefer_fused_combine {
            None
        } else {
            Some(make_shared(b)?)
        };
        __p3(b, "moe_shared");

        // маршрутизированные эксперты → [1, t, h]
        let mut routed = b.empty(vec![1, t, h])?;
        match &w.experts {
            DevExperts::F32 { gate_up, down } => {
                // все эксперты батчем (малая фикстура)
                let mut expert_out: Vec<Vec<f32>> = Vec::with_capacity(e_count);
                for (gu, dn) in gate_up.iter().zip(down.iter()) {
                    let mut gu_t = b.empty(vec![t, 2 * inter])?;
                    gemm_nt(b, x, gu, &mut gu_t)?;
                    let mut g = b.empty(vec![t, inter])?;
                    let mut u = b.empty(vec![t, inter])?;
                    b.slice_last(&gu_t, &mut g, 0)?;
                    b.slice_last(&gu_t, &mut u, inter)?;
                    let mut sg = b.empty(vec![t, inter])?;
                    b.silu(&g, &mut sg)?;
                    let mut act = b.empty(vec![t, inter])?;
                    b.mul(&sg, &u, &mut act)?;
                    let mut oe = b.empty(vec![t, h])?;
                    gemm_nt(b, &act, dn, &mut oe)?;
                    expert_out.push(b.to_cpu_f32(&oe)?);
                }
                for r in 0..t {
                    let (sel, ws) = &routings[r];
                    let mut acc = vec![0.0f32; h];
                    for (k, &e) in sel.iter().enumerate() {
                        let wt = ws[k];
                        for i in 0..h {
                            acc[i] += wt * expert_out[e][r * h + i];
                        }
                    }
                    let row = b.from_cpu_f32(&acc, vec![1, 1, h])?;
                    b.row_write(&routed, &row, r)?;
                }
            }
            DevExperts::Nvfp4 {
                gate,
                up,
                down,
                gate_gs,
                up_gs,
                down_gs,
            } => {
                // Роутер на устройстве (ids/weights f32 [t, top]).
                let mut ids = b.empty(vec![t, w.top_k])?;
                let mut wts = b.empty(vec![t, w.top_k])?;
                b.moe_route(&logits, &ids, &wts, w.top_k, true, 1.0)?;
                __p3(b, "moe_route");
                let total = t * w.top_k;
                let mut small_done: Option<(Tensor, Tensor, Tensor, Tensor)> = None;
                if t >= 2 && t <= 8 && total <= e_count {
                    let mut active_e = b.empty(vec![e_count])?;
                    let mut active_offs = b.empty(vec![e_count + 1])?;
                    let mut active_cnt = b.empty(vec![1])?;
                    let mut slots_g = b.empty(vec![total])?;
                    if b.moe_group_active_slots(
                        &ids,
                        &active_e,
                        &active_offs,
                        &active_cnt,
                        &slots_g,
                        total,
                        e_count,
                    )? {
                        let mut gate_y = b.empty(vec![total, inter])?;
                        let mut up_y = b.empty(vec![total, inter])?;
                        let ok_g = b.moe_experts_mv_nvfp4_grouped_small(
                            x,
                            gate,
                            gate_gs,
                            &active_e,
                            &active_offs,
                            &active_cnt,
                            &slots_g,
                            &mut gate_y,
                            inter,
                            h,
                            w.top_k,
                            total,
                        )?;
                        let mut act = b.empty(vec![total, inter])?;
                        let mut down_y = b.empty(vec![total, h])?;
                        let mut ok_gu = false;
                        if ok_g {
                            let ok_u = b.moe_experts_mv_nvfp4_grouped_small(
                                x,
                                up,
                                up_gs,
                                &active_e,
                                &active_offs,
                                &active_cnt,
                                &slots_g,
                                &mut up_y,
                                inter,
                                h,
                                w.top_k,
                                total,
                            )?;
                            if ok_u {
                                b.silu_mul_tensors(&gate_y, &up_y, &mut act)?;
                                ok_gu = true;
                            }
                        }
                        if ok_gu {
                            let ok_d = b.moe_experts_mv_nvfp4_grouped_small(
                                &act,
                                down,
                                down_gs,
                                &active_e,
                                &active_offs,
                                &active_cnt,
                                &slots_g,
                                &mut down_y,
                                h,
                                inter,
                                1,
                                total,
                            )?;
                            if ok_d {
                                small_done = Some((gate_y, up_y, act, down_y));
                            }
                        }
                    }
                }
                let (gate_y, up_y, act, down_y) = if let Some(v) = small_done {
                    v
                } else if t * w.top_k >= e_count * 16 {
                    // Prefill: группируем слоты по экспертам и гоняем
                    // тайловый GEMM — веса эксперта читаются раз на тайл
                    // слотов, а не на каждый токен (прежний путь читал
                    // ~14 МБ/токен → 1.2 ТБ на 2100 токенов).
                    let ids_v = b.to_cpu_f32(&ids)?;
                    __p3(b, "moe_d2h");
                    let mut counts = vec![0usize; e_count];
                    for &id in &ids_v {
                        let e = id as usize;
                        if e >= e_count {
                            return Err(BackendError::Shape(format!(
                                "moe: id эксперта {e} >= {e_count}"
                            )));
                        }
                        counts[e] += 1;
                    }
                    let mut offs_f = vec![0.0f32; e_count + 1];
                    let mut offs_host = vec![0usize; e_count + 1];
                    let mut acc = 0usize;
                    for e in 0..e_count {
                        offs_f[e] = acc as f32;
                        offs_host[e] = acc;
                        acc += counts[e];
                    }
                    offs_f[e_count] = acc as f32;
                    offs_host[e_count] = acc;
                    let mut cur: Vec<usize> =
                        offs_f[..e_count].iter().map(|&v| v as usize).collect();
                    let mut slots_f = vec![0.0f32; total];
                    let mut inv_f = vec![0.0f32; total];
                    for (slot, &id) in ids_v.iter().enumerate() {
                        let e = id as usize;
                        let pos = cur[e];
                        slots_f[pos] = slot as f32;
                        inv_f[slot] = pos as f32;
                        cur[e] += 1;
                    }
                    let max_n = counts.iter().copied().max().unwrap_or(0);
                    let max_tiles = max_n.div_ceil(64).max(1);
                    let offs_t = b.from_cpu_f32(&offs_f, vec![e_count + 1])?;
                    let slots_t = b.from_cpu_f32(&slots_f, vec![total])?;
                    __p3(b, "moe_hostprep");
                    // Быстрый prefill-путь W4A4 (cuBLASLt FP4 block-scaled):
                    // результат сразу включает shared-эксперта.
                    if let Some(lt) = w.lt.as_ref() {
                        let mut pad_off = vec![0u64; e_count + 1];
                        for e in 0..e_count {
                            let np = counts[e].div_ceil(128) * 128;
                            pad_off[e + 1] = pad_off[e] + np as u64;
                        }
                        let inv_t = b.from_cpu_f32(&inv_f, vec![total])?;
                        __p3(b, "moe_upload");
                        let out = b.empty(vec![t, h])?;
                        let inject_fuse = if prefer_fused_combine {
                            fuse.copied().filter(|f| {
                                b.moe_inject_fuse_supported(f, t, h)
                            })
                        } else {
                            None
                        };
                        let req = crate::backend::MoeLtRequest {
                            x,
                            gate_bank: gate,
                            gate_scales: &lt.gate_scales,
                            up_bank: up,
                            up_scales: &lt.up_scales,
                            down_bank: down,
                            down_scales: &lt.down_scales,
                            gate_gs,
                            up_gs,
                            down_gs,
                            gate_alpha: &lt.gate_alpha,
                            up_alpha: &lt.up_alpha,
                            down_alpha: &lt.down_alpha,
                            gate_input_scale: lt.gate_input_scale,
                            up_input_scale: lt.up_input_scale,
                            down_input_scale: lt.down_input_scale,
                            offs: &offs_t,
                            slots: &slots_t,
                            inv: &inv_t,
                            wts: &wts,
                            shared: shared_opt.as_ref(),
                            out: &out,
                            sdown: if shared_opt.is_none() {
                                Some(&sdown)
                            } else {
                                None
                            },
                            shared_gate_x: if shared_opt.is_none() {
                                Some(x)
                            } else {
                                None
                            },
                            shared_gate_w: if shared_opt.is_none() {
                                Some(&w.shared_expert_gate)
                            } else {
                                None
                            },
                            e_count,
                            t,
                            h,
                            inter,
                            top_k: w.top_k,
                            total,
                            offs_host: &offs_host,
                            pad_off: &pad_off,
                            inject_fuse,
                        };
                        if b.moe_experts_nvfp4_lt(&req)? {
                            __p3(b, "moe_lt");
                            return Ok(if inject_fuse.is_some() {
                                None
                            } else {
                                Some(out)
                            });
                        }
                    }
                    let mut gate_y = b.empty(vec![total, inter])?;
                    b.moe_grouped_gemm_nvfp4(
                        x, gate, gate_gs, &offs_t, &slots_t, &gate_y, e_count, inter,
                        w.top_k, max_tiles,
                    )?;
                    let mut up_y = b.empty(vec![total, inter])?;
                    b.moe_grouped_gemm_nvfp4(
                        x, up, up_gs, &offs_t, &slots_t, &up_y, e_count, inter,
                        w.top_k, max_tiles,
                    )?;
                    let mut act = b.empty(vec![total, inter])?;
                    b.silu_mul_tensors(&gate_y, &up_y, &mut act)?;
                    let mut down_y = b.empty(vec![total, h])?;
                    b.moe_grouped_gemm_nvfp4(
                        &act, down, down_gs, &offs_t, &slots_t, &down_y, e_count, h, 1,
                        max_tiles,
                    )?;
                    (gate_y, up_y, act, down_y)
                } else {
                    // Батчевый слот-путь (декод/малое t/верификация спека):
                    // один запуск на проекцию по всем токенам, combine одним
                    // вызовом (вместо 3·t слот-запусков и inkling/row_write).
                    let mut gate_y = b.empty(vec![total, inter])?;
                    b.moe_experts_mv_nvfp4_slots_batch(
                        x, gate, &ids, gate_gs, &gate_y, inter, w.top_k, t,
                    )?;
                    let mut up_y = b.empty(vec![total, inter])?;
                    b.moe_experts_mv_nvfp4_slots_batch(
                        x, up, &ids, up_gs, &up_y, inter, w.top_k, t,
                    )?;
                    let mut act = b.empty(vec![total, inter])?;
                    b.silu_mul_tensors(&gate_y, &up_y, &mut act)?;
                    let mut down_y = b.empty(vec![total, h])?;
                    b.moe_experts_mv_nvfp4_slots_multi_batch(
                        &act, down, &ids, down_gs, &down_y, h, total,
                    )?;
                    (gate_y, up_y, act, down_y)
                };
                let _ = (gate_y, up_y, act);
                if shared_opt.is_none() {
                    shared_opt = Some(make_shared(b)?);
                }
                let shared_ref = shared_opt.as_ref().unwrap();
                let mut routed_v = routed.view_restricted(vec![t, h]);
                if b.moe_slots_combine_add(
                    &down_y,
                    &wts,
                    shared_ref,
                    &mut routed_v,
                    t,
                    w.top_k,
                    h,
                )? {
                    return Ok(Some(routed.view(vec![t, h])));
                }
                b.moe_slots_combine(&down_y, &wts, &mut routed_v, t, w.top_k, h)?;
            }
        }

        let shared = match shared_opt {
            Some(s) => s,
            None => make_shared(b)?,
        };
        let mut out = b.empty(vec![1, t, h])?;
        b.add(&shared.view(vec![1, t, h]), &routed, &mut out)?;
        Ok(Some(out.view(vec![t, h])))
    }
}
