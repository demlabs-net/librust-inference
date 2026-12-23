//! Top-k по строкам f32 на устройстве (радикс-выбор порога, без D2H словаря).
//!
//! Порт CUDA-ядра `topk_rows_f32` на OpenCL 1.2: order-preserving ключ
//! float→uint, 8 проходов по 4 бита, затем детерминированная запись
//! `key > thr` и добивка `key == thr` меньшими индексами. Нужен голове
//! Inkling: срез lm_head считает логиты и сразу отдаёт на хост только k пар.

use super::Ocl;
use super::tensor::OclTensor;
use std::ffi::c_void;

const TKNT: usize = 128;

pub(crate) const SRC: &str = r#"
#ifndef TKNT
#define TKNT 128
#endif

inline unsigned topk_order_key(float f)
{
    if (isnan(f)) return 0u;
    const unsigned u = as_uint(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

__kernel __attribute__((reqd_work_group_size(TKNT, 1, 1)))
void topk_rows_k(__global const float* X, __global float* IDS, __global float* VALS,
                 const int rows, const int cols, const int limit, const int k)
{
    const int lid = (int)get_local_id(0);
    const int row = (int)get_group_id(0);
    if (row >= rows) return;
    if (limit <= 0 || k <= 0) return;

    __local unsigned lh[TKNT * 16];
    __local unsigned ghist[16];
    __local int sh_gt[TKNT];
    __local int sh_eq[TKNT];
    __local int sh_tot_gt;
    __local unsigned sh_prefix;
    __local int sh_rem;

    const __global float* r = X + (size_t)row * (size_t)cols;
    __global float* oi = IDS + (size_t)row * (size_t)k;
    __global float* ov = VALS + (size_t)row * (size_t)k;

    if (k >= limit) {
        for (int i = lid; i < k; i += TKNT) {
            if (i < limit) {
                oi[i] = (float)i;
                ov[i] = r[i];
            }
        }
        return;
    }

    int rem = k;
    unsigned prefix = 0u;
    for (int shift = 28; shift >= 0; shift -= 4) {
        int ph[16];
        for (int d = 0; d < 16; ++d) ph[d] = 0;
        const unsigned hi_mask = (shift == 28) ? 0u : (~0u << (shift + 4));
        const unsigned want = (shift == 28) ? 0u : (prefix & hi_mask);
        for (int b = lid; b < limit; b += TKNT) {
            const unsigned key = topk_order_key(r[b]);
            if ((key & hi_mask) == want) {
                const int digit = (int)((key >> shift) & 15u);
                ph[digit]++;
            }
        }
        for (int d = 0; d < 16; ++d) lh[lid * 16 + d] = (unsigned)ph[d];
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid < 16) {
            unsigned s = 0u;
            for (int t = 0; t < TKNT; ++t) s += lh[t * 16 + lid];
            ghist[lid] = s;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        if (lid == 0) {
            int acc = 0;
            int chosen = 0;
            int above = 0;
            for (int d = 15; d >= 0; --d) {
                const int c = (int)ghist[d];
                if (acc + c >= rem) {
                    chosen = d;
                    above = acc;
                    break;
                }
                acc += c;
            }
            prefix |= ((unsigned)chosen) << shift;
            rem -= above;
            sh_prefix = prefix;
            sh_rem = rem;
        }
        barrier(CLK_LOCAL_MEM_FENCE);
        prefix = sh_prefix;
        rem = sh_rem;
    }

    const unsigned thr = prefix;
    const int chunk = (limit + TKNT - 1) / TKNT;
    const int lo = lid * chunk;
    const int hi = (lo + chunk < limit) ? (lo + chunk) : limit;
    int cg = 0;
    int ce = 0;
    for (int b = lo; b < hi; ++b) {
        const unsigned key = topk_order_key(r[b]);
        if (key > thr) ++cg;
        else if (key == thr) ++ce;
    }
    sh_gt[lid] = cg;
    sh_eq[lid] = ce;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
        int a = 0;
        int e = 0;
        for (int i = 0; i < TKNT; ++i) {
            const int g = sh_gt[i];
            const int q = sh_eq[i];
            sh_gt[i] = a;
            sh_eq[i] = e;
            a += g;
            e += q;
        }
        sh_tot_gt = a;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const int base_gt = sh_gt[lid];
    const int base_eq = sh_eq[lid];
    const int tot_gt = sh_tot_gt;
    int wg = 0;
    int we = 0;
    for (int b = lo; b < hi; ++b) {
        const unsigned key = topk_order_key(r[b]);
        if (key > thr) {
            const int p = base_gt + wg;
            oi[p] = (float)b;
            ov[p] = r[b];
            ++wg;
        } else if (key == thr) {
            const int p = tot_gt + base_eq + we;
            if (p < k) {
                oi[p] = (float)b;
                ov[p] = r[b];
            }
            ++we;
        }
    }
}
"#;

/// `logits [rows, cols]` → `ids_out`/`vals_out [rows, k]` (ids — f32-индексы
/// внутри `[0, limit)`, vals — сырые значения логитов).
pub fn topk_rows_dev(
    o: &Ocl,
    logits: &OclTensor,
    ids_out: &OclTensor,
    vals_out: &OclTensor,
    rows: usize,
    cols: usize,
    limit: usize,
    k: usize,
) -> Result<(), String> {
    if rows == 0 || cols == 0 || limit == 0 || k == 0 {
        return Ok(());
    }
    if limit > cols {
        return Err(format!("topk_rows_dev: limit {limit} > cols {cols}"));
    }
    if k > limit {
        return Err(format!("topk_rows_dev: k {k} > limit {limit}"));
    }
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "topk_rows_k")?;
    let (ri, ci, li, ki) = (rows as i32, cols as i32, limit as i32, k as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 7] = [
        (sz, &logits.buf as *const _ as *const _),
        (sz, &ids_out.buf as *const _ as *const _),
        (sz, &vals_out.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ri as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ci as *const _ as *const _),
        (std::mem::size_of::<i32>(), &li as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ki as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, rows * TKNT, TKNT)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn order_key(f: f32) -> u32 {
        if f.is_nan() {
            0
        } else {
            let u = f.to_bits();
            if u & 0x8000_0000 != 0 { !u } else { u | 0x8000_0000 }
        }
    }

    #[test]
    fn opencl_topk_rows_matches_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (rows, cols, limit, k) = (2usize, 1000usize, 900usize, 64usize);
        let mut data = vec![0f32; rows * cols];
        let mut s = 0x1234_5678u64;
        for v in data.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 4.0;
        }
        // Ничьи, отрицательные и значения за limit.
        for i in 0..100 {
            data[i] = 2.5;
            data[200 + i] = -1.25;
        }
        data[500] = 100.0; // валидный топ-1
        data[950] = 1e9; // за limit — не должен попасть
        data[cols + 950] = 1e9;
        let xb = o.upload_f32(&data).unwrap();
        let ib = o.alloc(rows * k, 4).unwrap();
        let vb = o.alloc(rows * k, 4).unwrap();
        topk_rows_dev(&o, &xb, &ib, &vb, rows, cols, limit, k).unwrap();
        let iv = o.download_f32(&ib).unwrap();
        let vv = o.download_f32(&vb).unwrap();
        for r in 0..rows {
            let mut want: Vec<(u32, f32)> = (0..limit)
                .map(|i| (i as u32, data[r * cols + i]))
                .collect();
            want.sort_by(|a, b| {
                order_key(b.1)
                    .cmp(&order_key(a.1))
                    .then(a.0.cmp(&b.0))
            });
            want.truncate(k);
            let mut got: Vec<(u32, f32)> = (0..k)
                .map(|s| (iv[r * k + s].round() as u32, vv[r * k + s]))
                .collect();
            assert!(got.iter().all(|&(id, _)| (id as usize) < limit));
            got.sort_by_key(|p| p.0);
            want.sort_by_key(|p| p.0);
            assert_eq!(
                got.iter().map(|p| p.0).collect::<Vec<_>>(),
                want.iter().map(|p| p.0).collect::<Vec<_>>(),
                "row {r}: набор id"
            );
            for (g, w) in got.iter().zip(&want) {
                assert_eq!(g.1.to_bits(), w.1.to_bits(), "row {r} id {}", g.0);
            }
        }
        eprintln!("topk_rows_dev: 2×1000 limit=900 k=64 — совпал с эталоном");
    }

    #[test]
    fn opencl_topk_rows_large_limit() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (cols, limit, k) = (67_008usize, 66_042usize, 64usize);
        let mut data = vec![0f32; cols];
        let mut s = 0x9E37_79B9u64;
        for v in data.iter_mut() {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            *v = ((s >> 40) as f32 / 16_777_216.0 - 0.5) * 8.0;
        }
        data[66000] = 50.0; // валидный максимум
        data[67000] = 1e9; // padding за limit
        let xb = o.upload_f32(&data).unwrap();
        let ib = o.alloc(k, 4).unwrap();
        let vb = o.alloc(k, 4).unwrap();
        topk_rows_dev(&o, &xb, &ib, &vb, 1, cols, limit, k).unwrap();
        o.finish().unwrap();
        let reps = 10;
        let t0 = std::time::Instant::now();
        for _ in 0..reps {
            topk_rows_dev(&o, &xb, &ib, &vb, 1, cols, limit, k).unwrap();
            o.finish().unwrap();
        }
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let iv = o.download_f32(&ib).unwrap();
        let vv = o.download_f32(&vb).unwrap();
        assert!(iv.iter().all(|&id| (id as usize) < limit));
        let got_max = vv.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        assert!((got_max - 50.0).abs() < 1e-6, "max={got_max}");
        let mut want: Vec<(u32, f32)> = (0..limit)
            .map(|i| (i as u32, data[i]))
            .collect();
        want.sort_by(|a, b| {
            order_key(b.1)
                .cmp(&order_key(a.1))
                .then(a.0.cmp(&b.0))
        });
        want.truncate(k);
        let mut got: Vec<(u32, f32)> = (0..k)
            .map(|s| (iv[s].round() as u32, vv[s]))
            .collect();
        got.sort_by_key(|p| p.0);
        want.sort_by_key(|p| p.0);
        assert_eq!(
            got.iter().map(|p| p.0).collect::<Vec<_>>(),
            want.iter().map(|p| p.0).collect::<Vec<_>>(),
            "набор id"
        );
        for (g, w) in got.iter().zip(&want) {
            assert_eq!(g.1.to_bits(), w.1.to_bits(), "id {}", g.0);
        }
        eprintln!("topk_rows_dev: 1×67008 limit=66042 k=64 — {ms:.3} мс");
    }
}
