//! Микробенч арифметики Mali: сколько даёт `arm_dot_acc` (int8 × int8 → int32,
//! 4 MAC за инструкцию) против fp32 FMA. Нужен, чтобы решить, стоит ли
//! переводить IQ3_S GEMV на целочисленные dot-продукты (этап 2.5): в текущем
//! ядре ~43% времени — деквант+индексация, то есть арифметика.
//!
//! Ядра считают ИЗ ОДНИХ И ТЕХ ЖЕ объёмов данных: N итераций по 8 «весов» на
//! поток, разница только в типе операции.

use super::Ocl;

const SRC: &str = r#"
#pragma OPENCL EXTENSION cl_arm_integer_dot_product_int8 : enable

// fp32-путь: 8 FMA на итерацию
__kernel void bench_fma(__global const uchar* W, __global const float* x, __global float* out,
                        const int iters)
{
    const int gid = get_global_id(0);
    const __global uchar* w = W + (size_t)(gid & 1023) * 256u;
    float a = 0.0f;
    for (int i = 0; i < iters; ++i) {
        const int k = (i & 31) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float wv = (float)w[k + j];
            a += wv * x[k + j];
        }
    }
    out[gid] = a;
}

// int8-dot путь: 2 arm_dot_acc на те же 8 «весов»
__kernel void bench_dp4a(__global const uchar* W, __global const char* q8, __global int* out,
                         const int iters)
{
    const int gid = get_global_id(0);
    const __global uchar* w = W + (size_t)(gid & 1023) * 256u;
    int a = 0;
    for (int i = 0; i < iters; ++i) {
        const int k = (i & 31) * 8;
        const uchar4 g0 = (uchar4)(w[k + 0] ^ 0x80, w[k + 1] ^ 0x80,
                                   w[k + 2] ^ 0x80, w[k + 3] ^ 0x80);
        const uchar4 g1 = (uchar4)(w[k + 4] ^ 0x80, w[k + 5] ^ 0x80,
                                   w[k + 6] ^ 0x80, w[k + 7] ^ 0x80);
        const char4 q0 = vload4(0, q8 + k);
        const char4 q1 = vload4(0, q8 + k + 4);
        a = arm_dot_acc(g0, as_uchar4(q0), a);
        a = arm_dot_acc(g1, as_uchar4(q1), a);
    }
    out[gid] = a;
}

// только чтение (нижняя граница: сколько стоит сама выборка)
__kernel void bench_load(__global const uchar* W, __global const float* x, __global float* out,
                         const int iters)
{
    const int gid = get_global_id(0);
    const __global uchar* w = W + (size_t)(gid & 1023) * 256u;
    float a = 0.0f;
    for (int i = 0; i < iters; ++i) {
        const int k = (i & 31) * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) a += (float)w[k + j] + x[k + j];    }
    out[gid] = a;
}

// ---- чистая арифметика: данные один раз в регистры, цикл без чтений ----

__kernel void bench_fma_reg(__global const uchar* W, __global const float* x, __global float* out,
                            const int iters)
{
    const int gid = get_global_id(0);
    const int k = (gid & 31) * 8;
    float wv[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) wv[j] = (float)W[k + j];
    float a = 0.0f;
    for (int i = 0; i < iters; ++i) {
        #pragma unroll
        for (int j = 0; j < 8; ++j) a += wv[j] * x[k + j];
    }
    out[gid] = a;
}

__kernel void bench_dp4a_reg(__global const uchar* W, __global const char* q8, __global int* out,
                             const int iters)
{
    const int gid = get_global_id(0);
    const int k = (gid & 31) * 8;
    const uchar4 g0 = (uchar4)(W[k + 0] ^ 0x80, W[k + 1] ^ 0x80, W[k + 2] ^ 0x80, W[k + 3] ^ 0x80);
    const uchar4 g1 = (uchar4)(W[k + 4] ^ 0x80, W[k + 5] ^ 0x80, W[k + 6] ^ 0x80, W[k + 7] ^ 0x80);
    const uchar4 q0 = as_uchar4(vload4(0, q8 + k));
    const uchar4 q1 = as_uchar4(vload4(0, q8 + k + 4));
    int a = 0;
    for (int i = 0; i < iters; ++i) {
        a = arm_dot_acc(g0, q0, a);
        a = arm_dot_acc(g1, q1, a);
    }
    out[gid] = a;
}
"#;

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::c_void;

    fn time(
        o: &Ocl,
        prog: super::super::ClProgram,
        name: &str,
        threads: usize,
        iters: i32,
        wbuf: &super::super::ClMem,
        xbuf: &super::super::ClMem,
        outbuf: &super::super::ClMem,
    ) -> Option<f64> {
        let k = o.kernel(prog, name).ok()?;
        let it = iters;
        let args: [(usize, *const c_void); 4] = [
            (
                std::mem::size_of::<super::super::ClMem>(),
                wbuf as *const _ as *const _,
            ),
            (
                std::mem::size_of::<super::super::ClMem>(),
                xbuf as *const _ as *const _,
            ),
            (
                std::mem::size_of::<super::super::ClMem>(),
                outbuf as *const _ as *const _,
            ),
            (std::mem::size_of::<i32>(), &it as *const _ as *const _),
        ];
        o.set_args(k, &args).ok()?;
        let mut best = f64::INFINITY;
        for _ in 0..5 {
            let t0 = std::time::Instant::now();
            for _ in 0..10 {
                o.run(k, threads, 32).ok()?;
            }
            o.finish().ok()?;
            best = best.min(t0.elapsed().as_secs_f64() / 10.0);
        }
        Some(best)
    }

    #[test]
    fn opencl_int8_dot_vs_fma() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let ext = o.device_info(0x1030);
        if !ext.contains("cl_arm_integer_dot_product_int8") {
            eprintln!("нет cl_arm_integer_dot_product_int8 — тест пропущен");
            return;
        }
        let prog = match o.program(SRC) {
            Ok(p) => p,
            Err(e) => {
                eprintln!("сборка микробенча не удалась: {e}");
                return;
            }
        };
        let threads = 8192usize;
        let iters = 256i32;
        let w = vec![7u8; 1024 * 256];
        let x = vec![0.5f32; 256];
        let q8 = vec![3i8; 256];
        let out_f = vec![0f32; threads];
        let out_i = vec![0i32; threads];

        let wbuf = o.buffer(&w, false).unwrap();
        let xbuf = o.buffer(&x, false).unwrap();
        let qbuf = o.buffer(&q8, false).unwrap();
        let ofbuf = o.buffer_out::<f32>(threads).unwrap();
        let oibuf = o.buffer_out::<i32>(threads).unwrap();

        // MAC-ов за запуск: threads × iters × 8
        let macs = (threads * iters as usize * 8) as f64;
        let tf = time(&o, prog, "bench_fma", threads, iters, &wbuf, &xbuf, &ofbuf).unwrap();
        let td = time(&o, prog, "bench_dp4a", threads, iters, &wbuf, &qbuf, &oibuf).unwrap();
        let tl = time(&o, prog, "bench_load", threads, iters, &wbuf, &xbuf, &ofbuf).unwrap();
        let tfr = time(
            &o,
            prog,
            "bench_fma_reg",
            threads,
            iters,
            &wbuf,
            &xbuf,
            &ofbuf,
        )
        .unwrap();
        let tdr = time(
            &o,
            prog,
            "bench_dp4a_reg",
            threads,
            iters,
            &wbuf,
            &qbuf,
            &oibuf,
        )
        .unwrap();
        eprintln!(
            "с чтениями:   fp32 FMA {:7.1} мкс ({:6.1} GMAC/с) | dp4a {:7.1} мкс ({:6.1}) | чтение {:7.1} мкс",
            tf * 1e6,
            macs / tf / 1e9,
            td * 1e6,
            macs / td / 1e9,
            tl * 1e6
        );
        eprintln!(
            "в регистрах:  fp32 FMA {:7.1} мкс ({:6.1} GMAC/с) | dp4a {:7.1} мкс ({:6.1})",
            tfr * 1e6,
            macs / tfr / 1e9,
            tdr * 1e6,
            macs / tdr / 1e9
        );
        eprintln!(
            "ускорение dp4a против FMA: с чтениями ×{:.2}, в регистрах ×{:.2}",
            tf / td,
            tfr / tdr
        );
        let _ = out_f;
        let _ = out_i;
    }
}
