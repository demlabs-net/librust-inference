//! Микро-бенч bf16-весовых GEMM (gemm_nt, kb-major half) для форм Qwen4 prefill.
#![cfg(feature = "cuda")]

use rust_inference::backend::Backend;
use rust_inference::cuda::CudaBackend;
use std::time::Instant;

fn main() {
    let gpu = CudaBackend::new(0).expect("cuda");
    let shapes: Vec<(usize, usize, usize)> = vec![
        (2100, 8192, 256),   // HC up [t,8192] = [t,256]·W^T
        (2100, 256, 8192),   // HC down
        (2100, 8192, 2048),  // GDN qkv
        (2100, 4096, 2048),  // GDN z/out
        (2100, 512, 2048),   // MoE shared gate
        (28, 8192, 256),
        (28, 256, 8192),
        (8, 248320, 2048),  // lm_head draft block
        (1, 248320, 2048),
        (8, 8192, 2048),    // GDN qkv
        (8, 4096, 2048),    // GDN z / out
        (8, 2048, 4096),    // GDN out
        (8, 512, 2048),     // MoE shared gate
        (8, 2048, 8192),    // HC down m=8
        (8, 8192, 256),     // HC up m=8
    ];
    for (m, n, k) in shapes {
        let wb: Vec<half::bf16> = (0..n * k).map(|i| half::bf16::from_f32(((i % 17) as f32 - 8.0) * 0.01)).collect();
        let w = gpu.from_cpu_bf16(&wb, vec![n, k]).expect("w");
        let a: Vec<f32> = (0..m * k).map(|i| ((i % 13) as f32 - 6.0) * 0.02).collect();
        let at = gpu.from_cpu_f32(&a, vec![m, k]).expect("a");
        let c = gpu.zeros(vec![m, n]).expect("c");
        for _ in 0..2 {
            gpu.gemm_nt(&at, &w, &c).expect("warm");
        }
        gpu.synchronize().expect("sync");
        let reps = if m > 100 { 3 } else { 20 };
        let t0 = Instant::now();
        for _ in 0..reps {
            gpu.gemm_nt(&at, &w, &c).expect("gemm");
        }
        gpu.synchronize().expect("sync");
        let ms = t0.elapsed().as_secs_f64() * 1e3 / reps as f64;
        let flops = 2.0 * m as f64 * n as f64 * k as f64;
        eprintln!(
            "gemm_nt m={m} n={n} k={k}: {:.2} ms, {:.1} GFLOP/s",
            ms,
            flops / (ms * 1e6)
        );
        if (m, n, k) == (8, 248320, 2048) {
            let t_cl = Instant::now();
            let wc = w.clone();
            gpu.synchronize().unwrap();
            eprintln!("  clone bf16 weight: {:.2} ms", t_cl.elapsed().as_secs_f64() * 1e3);
            let cc = gpu.zeros(vec![m, n]).unwrap();
            for _ in 0..2 { gpu.gemm_nt(&at, &wc, &cc).unwrap(); }
            gpu.synchronize().unwrap();
            let t2 = Instant::now();
            for _ in 0..reps { gpu.gemm_nt(&at, &wc, &cc).unwrap(); }
            gpu.synchronize().unwrap();
            let ms3 = t2.elapsed().as_secs_f64() * 1e3 / reps as f64;
            eprintln!("  cloned w gemm: {:.2} ms", ms3);
        }
        // с аллокацией выходного тензора на каждый вызов (как в модели)
        let t1 = Instant::now();
        for _ in 0..reps {
            let c2 = gpu.zeros(vec![m, n]).expect("c2");
            gpu.gemm_nt(&at, &w, &c2).expect("gemm2");
        }
        gpu.synchronize().expect("sync");
        let ms2 = t1.elapsed().as_secs_f64() * 1e3 / reps as f64;
        eprintln!(
            "  +alloc c: {:.2} ms ({:.1} GFLOP/s)",
            ms2,
            flops / (ms2 * 1e6)
        );
    }
}
