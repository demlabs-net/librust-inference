//! Проекции на устройстве: `gemm_nt` по Q8_0-весам (то, в чём лежат
//! не-экспертные тензоры боевого файла) и по f32.
//!
//! Всё device→device: веса уже в VRAM сырыми квантованными байтами, активации
//! тоже; хост в горячем пути не участвует.
//!
//! Q8_0: блок 34 Б на 32 веса (f16 d + 32 int8). Сетка — блок на строку
//! весов, потоки делят k, блочная редукция, токены обрабатываются внутри
//! (вес читается один раз на все токены батча — как в fused MoE).

use super::Ocl;
use super::tensor::OclTensor;
use std::ffi::c_void;

/// Размер work-group из опций замера (`-DNT=`), по умолчанию 64.
fn nt() -> usize {
    for tok in super::opts_override().split_whitespace() {
        if let Some(v) = tok.strip_prefix("-DNT=")
            && let Ok(n) = v.parse()
        {
            return n;
        }
    }
    64
}

fn prog(o: &Ocl) -> Result<super::ClProgram, String> {
    let ov = super::opts_override();
    if ov.is_empty() {
        o.program(SRC)
    } else {
        o.program_opts(SRC, &ov)
    }
}

const SRC: &str = r#"
#ifndef NT
#define NT 64
#endif

// y[t, m] = Σ_k deqQ8_0(b[m,k])·x[t,k]
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void q8_0_gemm_nt(__global const uchar* B, __global const float* X, __global float* Y,
                  const int n_rows, const int k, const int t)
{
    __local float red[NT];
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const int nb = k / 32;
    const __global uchar* rowp = B + (size_t)m * (size_t)nb * 34u;
    for (int tt = 0; tt < t; ++tt) {
        const __global float* x = X + (size_t)tt * (size_t)k;
        float acc = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const __global uchar* blk = rowp + b * 34;
            const uint hb = (uint)blk[0] | ((uint)blk[1] << 8);
            const uint sign = (hb & 0x8000u) << 16;
            const uint ex = (hb >> 10) & 0x1Fu;
            const uint mant = hb & 0x3FFu;
            float d;
            if (ex == 0u) {
                // субнормаль f16 = mant·2^-24: в боевом файле такие d есть
                // (93 блока в attn_output/conv_proj); mant<<13 читал их как ~0.
                const float v = (float)mant * 5.9604644775390625e-8f;
                d = (sign != 0u) ? -v : v;
            } else if (ex == 31u) {
                d = as_float(sign | 0x7F800000u | (mant << 13));
            } else {
                d = as_float(sign | ((ex + 112u) << 23) | (mant << 13));
            }
            const int base = b * 32;
            for (int j = lid; j < 32; j += NT) {
                acc += d * (float)((signed char)blk[2 + j]) * x[base + j];
            }
        }
        red[lid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = NT / 2; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) Y[(size_t)tt * (size_t)n_rows + (size_t)m] = red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}

// то же по f32-весам (отладочные и «не-квантованные» тензоры)
__kernel __attribute__((reqd_work_group_size(NT, 1, 1)))
void f32_gemm_nt(__global const float* B, __global const float* X, __global float* Y,
                 const int n_rows, const int k, const int t)
{
    __local float red[NT];
    const int m = (int)get_group_id(0);
    const int lid = (int)get_local_id(0);
    const __global float* rowp = B + (size_t)m * (size_t)k;
    for (int tt = 0; tt < t; ++tt) {
        const __global float* x = X + (size_t)tt * (size_t)k;
        float acc = 0.0f;
        for (int j = lid; j < k; j += NT) acc += rowp[j] * x[j];
        red[lid] = acc;
        barrier(CLK_LOCAL_MEM_FENCE);
        for (int step = NT / 2; step > 0; step >>= 1) {
            if (lid < step) red[lid] += red[lid + step];
            barrier(CLK_LOCAL_MEM_FENCE);
        }
        if (lid == 0) Y[(size_t)tt * (size_t)n_rows + (size_t)m] = red[0];
        barrier(CLK_LOCAL_MEM_FENCE);
    }
}
"#;

/// Q8_0-проекция device→device: `y[t, n] = W[n, k]·x[t, k]ᵀ`.
pub fn q8_0_gemm_nt(
    o: &Ocl,
    w: &OclTensor,
    x: &OclTensor,
    y: &OclTensor,
    n_rows: usize,
    k: usize,
    t: usize,
) -> Result<(), String> {
    if w.len != n_rows * (k / 32) * 34 {
        return Err(format!(
            "q8_0_gemm_nt: веса {} Б, ожидалось {}",
            w.len,
            n_rows * (k / 32) * 34
        ));
    }
    let prog = prog(o)?;
    let kern = o.kernel(prog, "q8_0_gemm_nt")?;
    let (nr, kk, ti) = (n_rows as i32, k as i32, t as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &w.buf as *const _ as *const _),
        (sz, &x.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let nt = nt();
    o.run(kern, n_rows * nt, nt)
}

/// f32-проекция device→device.
pub fn f32_gemm_nt(
    o: &Ocl,
    w: &OclTensor,
    x: &OclTensor,
    y: &OclTensor,
    n_rows: usize,
    k: usize,
    t: usize,
) -> Result<(), String> {
    if w.len != n_rows * k {
        return Err(format!("f32_gemm_nt: веса {} против {}", w.len, n_rows * k));
    }
    let prog = prog(o)?;
    let kern = o.kernel(prog, "f32_gemm_nt")?;
    let (nr, kk, ti) = (n_rows as i32, k as i32, t as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &w.buf as *const _ as *const _),
        (sz, &x.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &nr as *const _ as *const _),
        (std::mem::size_of::<i32>(), &kk as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ti as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let nt = nt();
    o.run(kern, n_rows * nt, nt)
}
