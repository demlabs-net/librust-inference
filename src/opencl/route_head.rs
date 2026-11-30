//! Роутер Inkling (сигмоид + bias только в выборе) и `lm_head` по Q8_0.
//!
//! Роутер — дословный порт `MoeConfig::route_row_with_bias`: probs = sigmoid,
//! выбор топ-k по `probs + bias` (ничьи — меньший индекс), веса — из
//! НЕсмещённых probs, нормировка `1/(Σ+1e-20)`, затем × `expert_weights_scale`.
//!
//! Q8_0 (34 Б / 32 веса: f16 d + 32 int8) — то, в чём лежит `lm_head` и
//! не-экспертные проекции боевого файла. Матвек — блок на строку весов,
//! потоки делят k, блочная редукция.

use super::Ocl;
use std::ffi::c_void;

// Исходник отдаётся наружу: device-обёртка использует ТЕ ЖЕ ядра.
pub(crate) const SRC: &str = r#"
#ifndef NT
#define NT 64
#endif

// ── роутер: одна работа на строку логитов
__kernel void inkling_route(__global const float* LOGITS, __global const float* BIAS,
                            __global int* IDS, __global float* W,
                            const int t, const int ne, const int k, const float scale,
                            const int has_bias)
{
    const int row = (int)get_global_id(0);
    if (row >= t) return;
    __global const float* lg = LOGITS + (size_t)row * (size_t)ne;
    __global int* ids = IDS + (size_t)row * (size_t)k;
    __global float* w = W + (size_t)row * (size_t)k;
    // probs и sel — в private: ne ≤ 128 у Inkling
    float probs[128];
    float sel[128];
    for (int e = 0; e < ne; ++e) {
        const float p = 1.0f / (1.0f + exp(-lg[e]));
        probs[e] = p;
        sel[e] = p + (has_bias ? BIAS[e] : 0.0f);
    }
    // top-k: на каждом шаге берём максимум, ничьи — меньший индекс
    int used[128];
    for (int e = 0; e < ne; ++e) used[e] = 0;
    for (int s = 0; s < k; ++s) {
        int best = -1;
        float bv = 0.0f;
        for (int e = 0; e < ne; ++e) {
            if (used[e]) continue;
            if (best < 0 || sel[e] > bv) { best = e; bv = sel[e]; }
        }
        used[best] = 1;
        ids[s] = best;
    }
    float wsum = 0.0f;
    for (int s = 0; s < k; ++s) wsum += probs[ids[s]];
    const float inv = 1.0f / (wsum + 1e-20f);
    for (int s = 0; s < k; ++s) w[s] = probs[ids[s]] * inv * scale;
}

// ── Q8_0 матвек: y[m] = Σ_k deq(b[m,k])·x[k]
// блок 32 веса = f16 d + 32 int8 (34 Б)
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void q8_0_mv(__global const uchar* B, __global const float* X, __global float* Y,
             const int n_rows, const int k)
{
    __local float red[NT];
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int nb = k / 32;
    const __global uchar* rowp = B + (size_t)m * (size_t)nb * 34u;
    float acc = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const __global uchar* blk = rowp + b * 34;
        // f16 (LE) → f32
        const uint hb = (uint)blk[0] | ((uint)blk[1] << 8);
        const uint sign = (hb & 0x8000u) << 16;
        const uint ex = (hb >> 10) & 0x1Fu;
        const uint mant = hb & 0x3FFu;
        float d;
        if (ex == 0u) {
            // субнормаль f16 = mant·2^-24. В боевом файле такие d ЕСТЬ
            // (93 блока в attn_output/conv_proj), а трюк mant<<13 читал их
            // как ~0 — систематическая ошибка порядка 1e-5 по проекциям.
            const float v = (float)mant * 5.9604644775390625e-8f;
            d = (sign != 0u) ? -v : v;
        } else if (ex == 31u) {
            d = as_float(sign | 0x7F800000u | (mant << 13));
        } else {
            d = as_float(sign | ((ex + 112u) << 23) | (mant << 13));
        }
        const int base = b * 32;
        for (int j = lid; j < 32; j += NT) {
            const int q = (int)((signed char)blk[2 + j]);
            acc += d * (float)q * X[base + j];
        }
    }
    red[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NT / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) Y[m] = red[0];
}

// Роутер по буферам VRAM; ids пишутся как f32 — так их ждёт forward
// (у OpenCL нет u32-тензоров, id < 2^24 представимы точно, как и на CUDA).
__kernel void inkling_route_dev(__global const float* LOGITS, __global const float* BIAS,
                                __global float* IDS, __global float* W,
                                const int t, const int ne, const int k, const float scale,
                                const int has_bias)
{
    const int row = (int)get_global_id(0);
    if (row >= t) return;
    __global const float* lg = LOGITS + (size_t)row * (size_t)ne;
    __global float* ids = IDS + (size_t)row * (size_t)k;
    __global float* w = W + (size_t)row * (size_t)k;
    float probs[128];
    float sel[128];
    for (int e = 0; e < ne; ++e) {
        const float p = 1.0f / (1.0f + exp(-lg[e]));
        probs[e] = p;
        sel[e] = p + (has_bias ? BIAS[e] : 0.0f);
    }
    int used[128];
    for (int e = 0; e < ne; ++e) used[e] = 0;
    for (int s = 0; s < k; ++s) {
        int best = -1;
        float bv = 0.0f;
        for (int e = 0; e < ne; ++e) {
            if (used[e]) continue;
            if (best < 0 || sel[e] > bv) { best = e; bv = sel[e]; }
        }
        used[best] = 1;
        ids[s] = (float)best;
    }
    float wsum = 0.0f;
    for (int s = 0; s < k; ++s) wsum += probs[(int)ids[s]];
    const float inv = 1.0f / (wsum + 1e-20f);
    for (int s = 0; s < k; ++s) w[s] = probs[(int)ids[s]] * inv * scale;
}
"#;

/// Роутер: `logits [t, ne]` (+ необязательный bias `[ne]`) → `ids [t, k]`, `w [t, k]`.
#[allow(clippy::too_many_arguments)]
pub fn route(
    o: &Ocl,
    logits: &[f32],
    bias: Option<&[f32]>,
    t: usize,
    ne: usize,
    k: usize,
    scale: f32,
) -> Result<(Vec<i32>, Vec<f32>), String> {
    assert_eq!(logits.len(), t * ne);
    assert!(ne <= 128, "ядро роутера держит до 128 экспертов");
    if let Some(b) = bias {
        assert_eq!(b.len(), ne);
    }
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "inkling_route")?;
    let lg = o.buffer(logits, false)?;
    let dummy = vec![0f32; ne];
    let bb = o.buffer(bias.unwrap_or(&dummy), false)?;
    let ib = o.buffer_out::<i32>(t * k)?;
    let wb = o.buffer_out::<f32>(t * k)?;
    let (ti, nei, ki) = (t as i32, ne as i32, k as i32);
    let has = i32::from(bias.is_some());
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 8] = [
        (sz, &lg as *const _ as *const _),
        (sz, &bb as *const _ as *const _),
        (sz, &ib as *const _ as *const _),
        (sz, &wb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<f32>(), &scale as *const _ as *const _),
    ];
    let mut all = args.to_vec();
    all.push((std::mem::size_of::<i32>(), &has as *const _ as *const _));
    o.set_args(kern, &all)?;
    o.run(kern, t.div_ceil(64) * 64, 64)?;
    let mut ids = vec![0i32; t * k];
    let mut w = vec![0f32; t * k];
    o.read(ib, &mut ids)?;
    o.read(wb, &mut w)?;
    o.finish()?;
    Ok((ids, w))
}

/// Роутер по буферам VRAM: `ids`/`w` пишутся на месте (ids — как f32).
#[allow(clippy::too_many_arguments)]
pub fn route_dev(
    o: &Ocl,
    logits: &super::tensor::OclTensor,
    bias: &super::tensor::OclTensor,
    ids: &super::tensor::OclTensor,
    w: &super::tensor::OclTensor,
    t: usize,
    ne: usize,
    k: usize,
    scale: f32,
    has_bias: bool,
) -> Result<(), String> {
    assert!(ne <= 128, "ядро роутера держит до 128 экспертов");
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "inkling_route_dev")?;
    let (ti, nei, ki) = (t as i32, ne as i32, k as i32);
    let has = i32::from(has_bias);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 9] = [
        (sz, &logits.buf as *const _ as *const _),
        (sz, &bias.buf as *const _ as *const _),
        (sz, &ids.buf as *const _ as *const _),
        (sz, &w.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nei as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
        (std::mem::size_of::<f32>(), &scale as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, t.div_ceil(64) * 64, 64)
}

/// Q8_0-матвек: `b` — плоские веса `[n_rows, k]` (34 Б на 32 веса).
pub fn q8_0_mv(o: &Ocl, b: &[u8], x: &[f32], n_rows: usize, k: usize) -> Result<Vec<f32>, String> {
    assert_eq!(b.len(), n_rows * (k / 32) * 34, "Q8_0: 34 Б на 32 веса");
    assert_eq!(x.len(), k);
    assert_eq!(k % 32, 0);
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "q8_0_mv")?;
    let bb = o.buffer(b, false)?;
    let xb = o.buffer(x, false)?;
    let yb = o.buffer_out::<f32>(n_rows)?;
    let (nr, kk) = (n_rows as i32, k as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 5] = [
        (sz, &bb as *const _ as *const _),
        (sz, &xb as *const _ as *const _),
        (sz, &yb as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, n_rows * 64, 64)?;
    let mut y = vec![0f32; n_rows];
    o.read(yb, &mut y)?;
    o.finish()?;
    Ok(y)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::weights_map::dequant_q8_0;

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

    #[test]
    fn opencl_route_matches_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (t, ne, k) = (3usize, 16usize, 4usize);
        let logits = lcg(t * ne, 0x1234);
        let bias = lcg(ne, 0x5678);
        let scale = 8.0f32;
        for with_bias in [false, true] {
            let (ids, w) = route(
                &o,
                &logits,
                if with_bias { Some(&bias) } else { None },
                t,
                ne,
                k,
                scale,
            )
            .expect("route");
            // эталон — route_row_with_bias
            let mut maxw = 0f32;
            for r in 0..t {
                let probs: Vec<f32> = logits[r * ne..(r + 1) * ne]
                    .iter()
                    .map(|v| 1.0 / (1.0 + (-v).exp()))
                    .collect();
                let sel: Vec<f32> = (0..ne)
                    .map(|e| probs[e] + if with_bias { bias[e] } else { 0.0 })
                    .collect();
                let mut order: Vec<u32> = (0..ne as u32).collect();
                order.sort_by(|&a, &b| sel[b as usize].total_cmp(&sel[a as usize]).then(a.cmp(&b)));
                let want_ids = &order[..k];
                let wsum: f32 = want_ids.iter().map(|&i| probs[i as usize]).sum();
                let inv = 1.0 / (wsum + 1e-20);
                for (s, &wi) in want_ids.iter().enumerate() {
                    assert_eq!(ids[r * k + s], wi as i32, "id на позиции {s} строки {r}");
                    maxw = maxw.max((w[r * k + s] - probs[wi as usize] * inv * scale).abs());
                }
            }
            eprintln!("route(bias={with_bias}): id-порядок совпал, max|Δw|={maxw:.3e}");
            assert!(maxw < 1e-6, "route: {maxw}");
        }
    }

    #[test]
    fn opencl_q8_0_mv_matches_host_dequant() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (n_rows, k) = (34usize, 128usize); // 4 блока по 32
        let nb = k / 32;
        // синтетические валидные блоки: d ≈ 2^-6, случайные int8
        let mut data = vec![0u8; n_rows * nb * 34];
        let mut s = 0x9E37u64;
        for blk in data.chunks_exact_mut(34) {
            blk[0] = 0x00;
            blk[1] = 0x24; // d ≈ 2^-6
            for b in blk[2..].iter_mut() {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                *b = (s >> 24) as u8;
            }
        }
        let x = lcg(k, 0xBEEF);
        let y = q8_0_mv(&o, &data, &x, n_rows, k).expect("q8_0_mv");
        let mut max = 0f32;
        for r in 0..n_rows {
            let row = &data[r * nb * 34..(r + 1) * nb * 34];
            let w = dequant_q8_0(row);
            let want: f32 = w.iter().zip(&x).map(|(a, b)| a * b).sum();
            max = max.max((y[r] - want).abs());
        }
        eprintln!("q8_0_mv {n_rows}×{k}: max|Δ|={max:.3e}");
        assert!(max < 1e-4, "q8_0_mv: {max}");
    }
}
