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

// Fused-внимание по слитной проекции: clip q/rel, rel-таблица на месте и
// softmax+V одним запуском. Одна work-group на (j, hh). SRC[T, srcstride]:
// q — [0, h*d), rel — [h*d, h*d+h*nr), sink — [sink_off, sink_off+h)
// (сырые проекции; клип и tau применяются здесь).
#define AB_MAXD 128
#define AB_MAXNR 32
#define AB_MAXS 1024
__kernel __attribute__((reqd_work_group_size(NTD, 1, 1)))
void attn_bundle(__global const float* SRC, __global const float* KC,
                 __global const float* VC, __global const float* SQ,
                 __global const float* SR, __global const float* BIAS,
                 __global const float* TAU, __global float* Y,
                 const int t, const int h, const int hkv, const int d,
                 const int nr, const int s, const int x_ext, const int pos0,
                 const int window, const int srcstride, const int sink_off,
                 const float tq, const float tr, const float scale,
                 const float tau_alpha, const float tau_floor,
                 const int has_tau)
{
    __local float ql[AB_MAXD];
    __local float rl[AB_MAXNR];
    __local float sc[AB_MAXS];
    __local float red[NTD];
    const int j = (int)get_group_id(0);
    const int hh = (int)get_group_id(1);
    const int lid = (int)get_local_id(0);
    const int kvh = hh * hkv / h;
    const size_t base = (size_t)j * (size_t)srcstride;
    const __global float* qp = SRC + base;
    const __global float* rp = SRC + base + (size_t)h * (size_t)d;
    const float sink = SRC[base + (size_t)sink_off + (size_t)hh];
    float tau = 1.0f;
    if (has_tau == 1) {
        tau = TAU[j];
    } else if (has_tau == 2) {
        const float srel = (float)(pos0 + j + 1) / tau_floor;
        tau = 1.0f + tau_alpha * log(fmax(srel, 1.0f));
    }

    // клип q по головам (dim=d)
    float qs = 0.0f;
    if (lid < d) {
        const float v = qp[hh * d + lid] * SQ[hh * d + lid];
        qs = v * v;
    }
    red[lid] = qs;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NTD / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float nq = sqrt(red[0]);
    const float fq = tq / fmax(nq, tq);
    if (lid < d) {
        ql[lid] = qp[hh * d + lid] * SQ[hh * d + lid] * fq * tau;
    }
    // клип rel по головам (dim=nr)
    float rs = 0.0f;
    if (lid < nr) {
        const float v = rp[hh * nr + lid] * SR[hh * nr + lid];
        rs = v * v;
    }
    red[lid] = rs;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NTD / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float nrnorm = sqrt(red[0]);
    const float fr = tr / fmax(nrnorm, tr);
    if (lid < nr) {
        rl[lid] = rp[hh * nr + lid] * SR[hh * nr + lid] * fr * tau;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const int pos_q = pos0 + j;
    for (int kv = lid; kv < s; kv += NTD) {
        const int dist = pos_q - kv;
        float sv = -INFINITY;
        if (!(dist < 0 || (window > 0 && dist >= window))) {
            const __global float* kp =
                KC + (size_t)kv * (size_t)(hkv * d) + (size_t)kvh * (size_t)d;
            float dot = 0.0f;
            for (int i = 0; i < d; ++i) dot += ql[i] * kp[i];
            const int bin = (dist < x_ext) ? dist : x_ext;
            float bias = 0.0f;
            if (bin < x_ext) {
                const __global float* bp = BIAS + (size_t)bin * (size_t)nr;
                for (int r = 0; r < nr; ++r) bias += bp[r] * rl[r];
            }
            sv = dot * scale + bias - sink;
        }
        sc[kv] = sv;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // m = max(0, max scores) — sink-логит 0 участвует в максимуме
    float lm = 0.0f;
    for (int kv = lid; kv < s; kv += NTD) lm = fmax(lm, sc[kv]);
    red[lid] = lm;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NTD / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] = fmax(red[lid], red[lid + step]);
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float m = red[0];

    float lz = 0.0f;
    for (int kv = lid; kv < s; kv += NTD) {
        const float v = sc[kv];
        if (v != -INFINITY) lz += exp(v - m);
    }
    red[lid] = lz;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (int step = NTD / 2; step > 0; step >>= 1) {
        if (lid < step) red[lid] += red[lid + step];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) red[0] += exp(-m);
    barrier(CLK_LOCAL_MEM_FENCE);
    const float z = red[0];

    for (int kv = lid; kv < s; kv += NTD) {
        const float v = sc[kv];
        sc[kv] = (v == -INFINITY) ? 0.0f : exp(v - m);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < d) {
        float acc = 0.0f;
        for (int kv = 0; kv < s; ++kv) {
            const float p = sc[kv];
            if (p != 0.0f) {
                acc += p * VC[(size_t)kv * (size_t)(hkv * d) +
                              (size_t)kvh * (size_t)d + (size_t)lid];
            }
        }
        Y[(size_t)j * (size_t)(h * d) + (size_t)hh * (size_t)d + (size_t)lid] = acc / z;
    }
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

/// Fused-внимание по слитной проекции (см. `Backend::inkling_attn_bundle`).
#[allow(clippy::too_many_arguments)]
pub fn attn_bundle_dev(
    o: &Ocl,
    src: &super::tensor::OclTensor,
    kc: &super::tensor::OclTensor,
    vc: &super::tensor::OclTensor,
    sq: &super::tensor::OclTensor,
    sr: &super::tensor::OclTensor,
    bias: &super::tensor::OclTensor,
    tau: Option<&super::tensor::OclTensor>,
    tau_formula: Option<(f32, f32)>,
    y: &super::tensor::OclTensor,
    t: usize,
    h: usize,
    hkv: usize,
    d: usize,
    nr: usize,
    x_ext: usize,
    pos0: usize,
    window: Option<usize>,
    s: usize,
    srcstride: usize,
    sink_off: usize,
    tq: f32,
    tr: f32,
) -> Result<(), String> {
    assert!(d <= 128, "attn_bundle: d ≤ 128");
    assert!(nr <= 32, "attn_bundle: nr ≤ 32");
    assert!(s <= 1024, "attn_bundle: s ≤ 1024");
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "attn_bundle")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let (ti, hi, hkvi, di) = (t as i32, h as i32, hkv as i32, d as i32);
    let (nri, si, xe, p0) = (nr as i32, s as i32, x_ext as i32, pos0 as i32);
    let win = window.map(|w| w as i32).unwrap_or(0);
    let (sstride, soff) = (srcstride as i32, sink_off as i32);
    let (has_tau, tau_alpha, tau_floor) = match (tau.is_some(), tau_formula) {
        (true, _) => (1i32, 0.0f32, 1.0f32),
        (false, Some((a, fl))) => (2i32, a, fl),
        (false, None) => (0i32, 0.0f32, 1.0f32),
    };
    let tau_buf = tau.unwrap_or(src);
    let scale = 1.0f32 / (d as f32).sqrt();
    let args: [(usize, *const c_void); 25] = [
        (sz, &src.buf as *const _ as *const _),
        (sz, &kc.buf as *const _ as *const _),
        (sz, &vc.buf as *const _ as *const _),
        (sz, &sq.buf as *const _ as *const _),
        (sz, &sr.buf as *const _ as *const _),
        (sz, &bias.buf as *const _ as *const _),
        (sz, &tau_buf.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &hkvi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nri as *const _ as *const _),
        (std::mem::size_of::<i32>(), &si as *const _ as *const _),
        (std::mem::size_of::<i32>(), &xe as *const _ as *const _),
        (std::mem::size_of::<i32>(), &p0 as *const _ as *const _),
        (std::mem::size_of::<i32>(), &win as *const _ as *const _),
        (std::mem::size_of::<i32>(), &sstride as *const _ as *const _),
        (std::mem::size_of::<i32>(), &soff as *const _ as *const _),
        (std::mem::size_of::<f32>(), &tq as *const _ as *const _),
        (std::mem::size_of::<f32>(), &tr as *const _ as *const _),
        (std::mem::size_of::<f32>(), &scale as *const _ as *const _),
        (std::mem::size_of::<f32>(), &tau_alpha as *const _ as *const _),
        (std::mem::size_of::<f32>(), &tau_floor as *const _ as *const _),
        (std::mem::size_of::<i32>(), &has_tau as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run2d(kern, t * 128, h, &[128, 1])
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

    /// Fused-внимание по слитной проекции (clip q/rel, rel-таблица на месте,
    /// softmax+V одним ядром) сверяется с эталоном: клип → tau → таблица →
    /// `reference` (тот же CPU-эталон, что у двухъядерного пути).
    #[test]
    fn opencl_attn_bundle_matches_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (h, hkv, d, nr, x_ext) = (4usize, 2usize, 16usize, 8usize, 8usize);
        let (tq, tr) = (6.0f32, 2.5f32);
        let cases: [(usize, usize, Option<usize>, bool); 3] = [
            (1, 6, None, false),
            (3, 10, Some(4), false),
            (2, 20, None, true),
        ];
        for (t, s, window, with_tau) in cases {
            let hd = h * d;
            let hnr = h * nr;
            let g = hkv * d;
            let sink_off = hd + hnr;
            let stride = sink_off + h + g; // +запас, чтобы поймать ошибки шага
            let pos0 = s.saturating_sub(t);
            let q_raw = lcg(t * hd, 0x1111 + s as u64);
            let r_raw = lcg(t * hnr, 0x2222 + s as u64);
            let sink_raw = lcg(t * h, 0x3333 + s as u64);
            let sq = lcg(hd, 0x4444 + s as u64);
            let sr = lcg(hnr, 0x5555 + s as u64);
            let bias = lcg((x_ext + 1) * nr, 0x6666 + s as u64);
            let k = lcg(s * g, 0x7777 + s as u64);
            let v = lcg(s * g, 0x8888 + s as u64);
            let mut src = vec![0f32; t * stride];
            for j in 0..t {
                src[j * stride..j * stride + hd].copy_from_slice(&q_raw[j * hd..(j + 1) * hd]);
                src[j * stride + hd..j * stride + hd + hnr]
                    .copy_from_slice(&r_raw[j * hnr..(j + 1) * hnr]);
                src[j * stride + sink_off..j * stride + sink_off + h]
                    .copy_from_slice(&sink_raw[j * h..(j + 1) * h]);
            }
            let tau: Vec<f32> = (0..t)
                .map(|j| {
                    if with_tau {
                        1.0 + 0.1 * (((pos0 + j + 1) as f32 / 64.0).max(1.0)).ln()
                    } else {
                        1.0
                    }
                })
                .collect();
            // CPU-эталон: клип по головам, tau, таблица, attention.
            let clip = |x: &[f32], sc: &[f32], heads: usize, dim: usize, thr: f32| -> Vec<f32> {
                let mut y = vec![0f32; x.len()];
                for row in 0..t {
                    for hh in 0..heads {
                        let mut nrm = 0f32;
                        for i in 0..dim {
                            let z = x[row * heads * dim + hh * dim + i] * sc[hh * dim + i];
                            nrm += z * z;
                        }
                        let f = thr / nrm.sqrt().max(thr);
                        for i in 0..dim {
                            let z = x[row * heads * dim + hh * dim + i] * sc[hh * dim + i];
                            y[row * heads * dim + hh * dim + i] = z * f * tau[row];
                        }
                    }
                }
                y
            };
            let q = clip(&q_raw, &sq, h, d, tq);
            let r = clip(&r_raw, &sr, h, nr, tr);
            let mut table = vec![0f32; (x_ext + 1) * h * t];
            for x in 0..x_ext {
                for hh in 0..h {
                    for j in 0..t {
                        let mut acc = 0f32;
                        for rr in 0..nr {
                            acc += bias[x * nr + rr] * r[j * hnr + hh * nr + rr];
                        }
                        table[(x * h + hh) * t + j] = acc - sink_raw[j * h + hh];
                    }
                }
            }
            for hh in 0..h {
                for j in 0..t {
                    table[(x_ext * h + hh) * t + j] = -sink_raw[j * h + hh];
                }
            }
            let want = reference(&q, &k, &v, &table, h, hkv, d, x_ext, pos0, t, window, s);

            let src_b = o.upload_f32(&src).unwrap();
            let k_b = o.upload_f32(&k).unwrap();
            let v_b = o.upload_f32(&v).unwrap();
            let sq_b = o.upload_f32(&sq).unwrap();
            let sr_b = o.upload_f32(&sr).unwrap();
            let bias_b = o.upload_f32(&bias).unwrap();
            let tau_b = if with_tau {
                Some(o.upload_f32(&tau).unwrap())
            } else {
                None
            };
            let y_b = o.alloc(t * hd, 4).unwrap();
            attn_bundle_dev(
                &o,
                &src_b,
                &k_b,
                &v_b,
                &sq_b,
                &sr_b,
                &bias_b,
                tau_b.as_ref(),
                None,
                &y_b,
                t,
                h,
                hkv,
                d,
                nr,
                x_ext,
                pos0,
                window,
                s,
                stride,
                sink_off,
                tq,
                tr,
            )
            .expect("attn_bundle_dev");
            let got = o.download_f32(&y_b).unwrap();
            let mut max = 0f32;
            for (a, b) in got.iter().zip(&want) {
                max = max.max((a - b).abs());
            }
            let mut acc = 0f32;
            for w in &want {
                acc = acc.max(w.abs());
            }
            eprintln!(
                "attn_bundle t={t} s={s} окно={window:?} tau={with_tau}: max|Δ|={max:.3e} (|y|max={acc:.2})"
            );
            assert!(max < 2e-5, "attn_bundle: {max}");
        }
    }
}
