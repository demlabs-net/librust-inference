//! Элементарные операции и KV-запись на устройстве (device→device).
//!
//! Это те операции горячего пути forward, у которых нет своей математики:
//! масштабы, суммы, сигмоида и запись KV-кэша. Все — один проход по буферам,
//! без подъёма на хост.
//!
//! `kv_update` копирует `src` (B, Tq, D) в `dst` (B, cap, D) начиная со
//! строки `pos` — ровно как CPU-дефолт (там это `dst[bi·cap + pos + t, :]`).

use super::Ocl;
use super::tensor::OclTensor;
use std::ffi::c_void;

const SRC: &str = r#"
// y = 0 — «zeros» обязан быть нулями: буферы драйвер не зануляет, а
// состояния свёрток/KV читаются до первой записи.
__kernel void zero_k(__global float* Y, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) Y[i] = 0.0f;
}

// y = a ⊙ b
__kernel void mul_k(__global const float* A, __global const float* B, __global float* Y,
                    const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) Y[i] = A[i] * B[i];
}

// y = a + b
__kernel void add_k(__global const float* A, __global const float* B, __global float* Y,
                    const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) Y[i] = A[i] + B[i];
}

// y = 1/(1+exp(−x))
__kernel void sigmoid_k(__global const float* X, __global float* Y, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) Y[i] = 1.0f / (1.0f + exp(-X[i]));
}

// y = x·c
__kernel void scale_k(__global const float* X, __global float* Y, const int n, const float c)
{
    const int i = (int)get_global_id(0);
    if (i < n) Y[i] = X[i] * c;
}

// dst[b·cap + pos + t, :] = src[b·tq + t, :]
__kernel void kv_update_k(__global float* DST, __global const float* SRC,
                          const int b, const int tq, const int d,
                          const int cap, const int pos)
{
    const int total = b * tq * d;
    const int i = (int)get_global_id(0);
    if (i >= total) return;
    const int col = i % d;
    const int t = (i / d) % tq;
    const int bi = i / (d * tq);
    DST[((size_t)bi * cap + pos + t) * d + col] = SRC[i];
}

// dst[i] = src[off + i] — срез по устройству (без хоста)
__kernel void copy_slice_k(__global const float* SRC, __global float* DST,
                           const int off, const int n)
{
    const int i = (int)get_global_id(0);
    if (i < n) DST[i] = SRC[off + i];
}
"#;

fn grid(n: usize) -> usize {
    n.div_ceil(256) * 256
}

fn run_2buf(
    o: &Ocl,
    name: &str,
    a: &OclTensor,
    b: &OclTensor,
    y: &OclTensor,
) -> Result<(), String> {
    let n = y.len as i32;
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, name)?;
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 4] = [
        (sz, &a.buf as *const _ as *const _),
        (sz, &b.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &n as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, grid(y.len), 256)
}

/// `y = 0` — для `zeros`: драйвер память не зануляет.
pub fn zero(o: &Ocl, y: &OclTensor) -> Result<(), String> {
    let n = y.len as i32;
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "zero_k")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 2] = [
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &n as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, grid(y.len), 256)
}

/// `y = a ⊙ b` (одна и та же длина).
pub fn mul(o: &Ocl, a: &OclTensor, b: &OclTensor, y: &OclTensor) -> Result<(), String> {
    run_2buf(o, "mul_k", a, b, y)
}

/// `y = a + b`.
pub fn add(o: &Ocl, a: &OclTensor, b: &OclTensor, y: &OclTensor) -> Result<(), String> {
    run_2buf(o, "add_k", a, b, y)
}

/// `y = sigmoid(x)`.
pub fn sigmoid(o: &Ocl, x: &OclTensor, y: &OclTensor) -> Result<(), String> {
    let n = y.len as i32;
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "sigmoid_k")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 3] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &n as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, grid(y.len), 256)
}

/// `y = x·c`.
pub fn scale(o: &Ocl, x: &OclTensor, y: &OclTensor, c: f32) -> Result<(), String> {
    let n = y.len as i32;
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "scale_k")?;
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 4] = [
        (sz, &x.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &n as *const _ as *const _),
        (std::mem::size_of::<f32>(), &c as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, grid(y.len), 256)
}

/// `dst[i] = src[off + i]` — срез на устройстве.
pub fn copy_slice(
    o: &Ocl,
    src: &OclTensor,
    dst: &OclTensor,
    off: usize,
    n: usize,
) -> Result<(), String> {
    if off + n > src.len || n > dst.len {
        return Err(format!(
            "copy_slice: off {off} + {n} вне источника {} / приёмника {}",
            src.len, dst.len
        ));
    }
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "copy_slice_k")?;
    let (oi, ni) = (off as i32, n as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 4] = [
        (sz, &src.buf as *const _ as *const _),
        (sz, &dst.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &oi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &ni as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, grid(n), 256)
}

/// Запись KV: `dst[b, pos+t, :] = src[b, t, :]`.
pub fn kv_update(
    o: &Ocl,
    dst: &OclTensor,
    src: &OclTensor,
    b: usize,
    tq: usize,
    d: usize,
    cap: usize,
    pos: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "kv_update_k")?;
    let (bi, tqi, di, capi, posi) = (b as i32, tq as i32, d as i32, cap as i32, pos as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 7] = [
        (sz, &dst.buf as *const _ as *const _),
        (sz, &src.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &bi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &tqi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &di as *const _ as *const _),
        (std::mem::size_of::<i32>(), &capi as *const _ as *const _),
        (std::mem::size_of::<i32>(), &posi as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    o.run(kern, grid(b * tq * d), 256)
}
