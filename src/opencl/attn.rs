//! Внимание Inkling на OpenCL: GQA + бины относительных позиций + sink-логит 0
//! + окно SWA на декоде.
//!
//! Семантика — точная копия CPU-дефолта `Backend::inkling_attn` (а он сверен
//! с llama.cpp): таблица и sink НЕ масштабируются на 1/√d, маска окна —
//! `dist >= window`.
//!
//! Два ядра, чтобы был параллелизм по ключам (иначе декод упирается в одну
//! дорожку на голову). Первое `attn_scores` — одна работа на (j, hh, kv),
//! точка d-мерная. Второе `attn_reduce` — work-group на (j, hh), потоки по
//! каналам d: max по ключам, z = Σexp + exp(−m), acc_i = Σ p·v.

use super::Ocl;
use std::ffi::c_void;

const SRC: &str = r#"
#ifndef NTD
#define NTD 128
#endif

// scores[j, hh, kv] = dot(q[j,hh], k[kv,kvh])·scale + table[bin,hh,j]
//                    либо −inf, если ключ невидим (маска/окно)
__kernel void attn_scores(__global const float* Q, __global const float* K,
                          __global const float* TBL, __global float* SC,
                          const int t, const int h, const int hkv, const int d,
                          const int s, const int x_ext, const int pos0,
                          const int window, const float scale)
{
    const int total = t * h * s;
    const int idx = (int)get_global_id(0);
    if (idx >= total) return;
    const int kv = idx % s;
    const int hh = (idx / s) % h;
    const int j  = idx / (s * h);
    const int kvh = hh * hkv / h;      // GQA-отображение
    const int pos_q = pos0 + j;
    const int dist = pos_q - kv;
    if (dist < 0 || (window > 0 && dist >= window)) {
        SC[idx] = -INFINITY;
        return;
    }
    const __global float* qp = Q + (size_t)j * (size_t)(h * d) + (size_t)hh * (size_t)d;
    const __global float* kp = K + (size_t)kv * (size_t)(hkv * d) + (size_t)kvh * (size_t)d;
    float dot = 0.0f;
    for (int i = 0; i < d; ++i) dot += qp[i] * kp[i];
    const int bin = (dist < x_ext) ? dist : x_ext;
    // раскладка таблицы: [(bin·h + hh)·t + j]
    const float bias = TBL[((size_t)bin * h + hh) * (size_t)t + j];
    SC[idx] = dot * scale + bias;
}

// y[j, hh, :] = Σ_kv p·v / (Σ p + exp(−m)), m = max(scores, 0)
__kernel __attribute__((reqd_work_group_size(NTD, 1, 1)))
void attn_reduce(__global const float* SC, __global const float* V, __global float* Y,
                 const int t, const int h, const int hkv, const int d, const int s)
{
    const int j  = (int)get_group_id(0);
    const int hh = (int)get_group_id(1);
    const int i  = (int)get_local_id(0);
    const int kvh = hh * hkv / h;
    __global const float* sc = SC + ((size_t)j * h + hh) * (size_t)s;

    float m = 0.0f;                    // sink-логит 0 участвует в максимуме
    for (int kv = 0; kv < s; ++kv) m = fmax(m, sc[kv]);
    float z = 0.0f;
    for (int kv = 0; kv < s; ++kv) z += (sc[kv] == -INFINITY) ? 0.0f : exp(sc[kv] - m);
    z += exp(-m);
    if (i >= d) return;
    float acc = 0.0f;
    for (int kv = 0; kv < s; ++kv) {
        if (sc[kv] == -INFINITY) continue;
        const float p = exp(sc[kv] - m);
        acc += p * V[(size_t)kv * (size_t)(hkv * d) + (size_t)kvh * (size_t)d + i];
    }
    Y[(size_t)j * (size_t)(h * d) + (size_t)hh * (size_t)d + i] = acc / z;
}
"#;

/// `o = attn(q, k, v, table)` — см. контракт `Backend::inkling_attn`.
#[allow(clippy::too_many_arguments)]
pub fn attn(
    o: &Ocl,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    table: &[f32],
    h: usize,
    hkv: usize,
    d: usize,
    x_ext: usize,
    pos0: usize,
    t: usize,
    window: Option<usize>,
    s: usize,
) -> Result<Vec<f32>, String> {
    assert_eq!(q.len(), t * h * d, "q: [t, h·d]");
    assert_eq!(k.len(), s * hkv * d, "k: [s, hkv·d]");
    assert_eq!(v.len(), s * hkv * d, "v: [s, hkv·d]");
    assert_eq!(table.len(), (x_ext + 1) * h * t, "table: [(x_ext+1), h, t]");
    assert!(d <= 128, "это ядро рассчитано на d ≤ 128");
    let prog = o.program(SRC)?;
    let k_score = o.kernel(prog, "attn_scores")?;
    let k_reduce = o.kernel(prog, "attn_reduce")?;

    let qb = o.buffer(q, false)?;
    let kb = o.buffer(k, false)?;
    let vb = o.buffer(v, false)?;
    let tb = o.buffer(table, false)?;
    let sbuf = o.buffer_out::<f32>(t * h * s)?;
    let yb = o.buffer_out::<f32>(t * h * d)?;

    let sz = std::mem::size_of::<super::ClMem>();
    let (ti, hi, hkvi, di) = (t as i32, h as i32, hkv as i32, d as i32);
    let (si, xe, p0) = (s as i32, x_ext as i32, pos0 as i32);
    let win = window.map(|w| w as i32).unwrap_or(0);
    let scale = 1.0f32 / (d as f32).sqrt();
    let args: [(usize, *const c_void); 12] = [
        (sz, &qb as *const _ as *const _),
        (sz, &kb as *const _ as *const _),
        (sz, &tb as *const _ as *const _),
        (sz, &sbuf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hkvi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &si as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xe as *const _ as *const _),
        (std::mem::size_of::<i32>(), &p0 as *const _ as *const _),
        (std::mem::size_of::<i32>(), &win as *const _ as *const _),
    ];
    o.set_args(k_score, &args)?;
    // 13-й аргумент — scale (float)
    o.set_arg_f32(k_score, 12, scale)?;
    let total = t * h * s;
    o.run(k_score, total.div_ceil(256) * 256, 256)?;

    let args2: [(usize, *const c_void); 6] = [
        (sz, &sbuf as *const _ as *const _),
        (sz, &vb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hkvi as *const _ as *const _),
    ];
    let mut all2 = args2.to_vec();
    all2.push((std::mem::size_of::<i32>(), &di as *const _ as *const _));
    all2.push((std::mem::size_of::<i32>(), &si as *const _ as *const _));
    o.set_args(k_reduce, &all2)?;
    // один work-group = одна (j, hh): по dim0 нужно t × 128
    o.run2d(k_reduce, t * 128, h, &[128, 1])?;

    let mut y = vec![0f32; t * h * d];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

/// Внимание по буферам VRAM: `sc` — рабочий буфер оценок `[t, h, s]`,
/// `y` — выход `[t, h·d]`. Никаких копий на хост.
#[allow(clippy::too_many_arguments)]
pub fn attn_dev(
    o: &Ocl,
    q: &super::tensor::OclTensor,
    k: &super::tensor::OclTensor,
    v: &super::tensor::OclTensor,
    table: &super::tensor::OclTensor,
    sc: &super::tensor::OclTensor,
    y: &super::tensor::OclTensor,
    h: usize,
    hkv: usize,
    d: usize,
    x_ext: usize,
    pos0: usize,
    t: usize,
    window: Option<usize>,
    s: usize,
) -> Result<(), String> {
    assert!(d <= 128, "это ядро рассчитано на d ≤ 128");
    let prog = o.program(SRC)?;
    let k_score = o.kernel(prog, "attn_scores")?;
    let k_reduce = o.kernel(prog, "attn_reduce")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (ti, hi, hkvi, di) = (t as i32, h as i32, hkv as i32, d as i32);
    let (si, xe, p0) = (s as i32, x_ext as i32, pos0 as i32);
    let win = window.map(|w| w as i32).unwrap_or(0);
    let scale = 1.0f32 / (d as f32).sqrt();
    let args: [(usize, *const c_void); 12] = [
        (sz, &q.buf as *const _ as *const _),
        (sz, &k.buf as *const _ as *const _),
        (sz, &table.buf as *const _ as *const _),
        (sz, &sc.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hkvi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &si as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xe as *const _ as *const _),
        (std::mem::size_of::<i32>(), &p0 as *const _ as *const _),
        (std::mem::size_of::<i32>(), &win as *const _ as *const _),
    ];
    o.set_args(k_score, &args)?;
    o.set_arg_f32(k_score, 12, scale)?;
    o.run(k_score, (t * h * s).div_ceil(256) * 256, 256)?;

    let args2: [(usize, *const c_void); 8] = [
        (sz, &sc.buf as *const _ as *const _),
        (sz, &v.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hkvi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &si as *const _ as *const _),
    ];
    o.set_args(k_reduce, &args2)?;
    o.run2d(k_reduce, t * 128, h, &[128, 1])
}

#[cfg(test)]
mod tests {
    use super::*;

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

    /// Эталон — дословно CPU-дефолт `inkling_attn`.
    fn reference(
        q: &[f32],
        k: &[f32],
        v: &[f32],
        table: &[f32],
        h: usize,
        hkv: usize,
        d: usize,
        x_ext: usize,
        pos0: usize,
        t: usize,
        window: Option<usize>,
        s: usize,
    ) -> Vec<f32> {
        let g = hkv * d;
        let scale = 1.0 / (d as f32).sqrt();
        let mut o = vec![0.0f32; t * h * d];
        for hh in 0..h {
            let kvh = hh * hkv / h;
            for j in 0..t {
                let pos_q = pos0 + j;
                let mut scores = vec![0.0f32; s];
                let mut m = f32::NEG_INFINITY;
                for kv_pos in 0..s {
                    let dist = pos_q as i64 - kv_pos as i64;
                    let visible =
                        dist >= 0 && !window.map(|w| (dist as usize) >= w).unwrap_or(false);
                    let sc = if visible {
                        let base = kv_pos * g + kvh * d;
                        let mut dot = 0.0f32;
                        for i in 0..d {
                            dot += q[j * h * d + hh * d + i] * k[base + i];
                        }
                        let bin = (dist as usize).min(x_ext);
                        dot * scale + table[(bin * h + hh) * t + j]
                    } else {
                        f32::NEG_INFINITY
                    };
                    scores[kv_pos] = sc;
                    m = m.max(sc);
                }
                m = m.max(0.0);
                let mut z = 0.0f32;
                for kv_pos in 0..s {
                    z += if scores[kv_pos] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (scores[kv_pos] - m).exp()
                    };
                }
                z += (-m).exp();
                for kv_pos in 0..s {
                    let p = if scores[kv_pos] == f32::NEG_INFINITY {
                        0.0
                    } else {
                        (scores[kv_pos] - m).exp()
                    } / z;
                    let base = kv_pos * g + kvh * d;
                    for i in 0..d {
                        o[j * h * d + hh * d + i] += p * v[base + i];
                    }
                }
            }
        }
        o
    }

    #[test]
    fn opencl_attn_matches_cpu_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (h, hkv, d, x_ext) = (4usize, 2usize, 16usize, 8usize);
        // три режима: свежий префилл (все видны), декод в окне, зажим бинов
        let cases: [(usize, usize, Option<usize>); 4] = [
            (1, 6, None),     // декод, 6 ключей
            (3, 10, Some(4)), // t=3, s=10, окно 4 → часть ключей отсечена
            (2, 20, None),    // бины упираются в x_ext
            (1, 79, None),    // длинный контекст (промпт 79 токенов)
        ];
        for (t, s, window) in cases {
            let q = lcg(t * h * d, 0x1234 + s as u64);
            let k = lcg(s * hkv * d, 0x5678 + s as u64);
            let v = lcg(s * hkv * d, 0x9abc + s as u64);
            let table = lcg((x_ext + 1) * h * t, 0xdef0 + s as u64);
            let pos0 = s.saturating_sub(t); // последние t позиций контекста
            let got =
                attn(&o, &q, &k, &v, &table, h, hkv, d, x_ext, pos0, t, window, s).expect("attn");
            let want = reference(&q, &k, &v, &table, h, hkv, d, x_ext, pos0, t, window, s);
            let mut max = 0f32;
            for (a, b) in got.iter().zip(&want) {
                max = max.max((a - b).abs());
            }
            let mut scale = 0f32;
            for w in &want {
                scale = scale.max(w.abs());
            }
            eprintln!("attn t={t} s={s} окно={window:?}: max|Δ|={max:.3e} (|y|max={scale:.2})");
            assert!(max < 1e-6, "attn: {max}");
        }
    }
}
