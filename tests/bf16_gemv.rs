//! m=1 GEMV по bf16-весам (kb-major): паритет с ручным f32-эталоном на
//! реальных формах Qwen4 (k=2048/8192, n=256…65536).

#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::Backend;
use rust_inference::cuda::CudaBackend;

#[test]
fn gemv_bf16_kb_matches_reference() {
    let Ok(gpu) = CudaBackend::new(0) else {
        eprintln!("CUDA недоступен — пропуск");
        return;
    };
    let shapes = [
        (256usize, 8192usize),
        (8192, 2048),
        (4096, 2048),
        (1, 2048),
        (65536, 2048),
    ];
    for (n, k) in shapes {
        let w32: Vec<f32> = (0..n * k)
            .map(|i| (((i * 37 + 11) % 101) as f32 / 50.0) - 1.0)
            .collect();
        let wb: Vec<half::bf16> = w32.iter().map(|&v| half::bf16::from_f32(v)).collect();
        let x: Vec<f32> = (0..k).map(|i| ((i * 13 + 7) % 71) as f32 / 35.0 - 1.0).collect();
        let wt = gpu.from_cpu_bf16(&wb, vec![n, k]).unwrap();
        let xt = gpu.from_cpu_f32(&x, vec![1, k]).unwrap();
        let ct = gpu.zeros(vec![1, n]).unwrap();
        gpu.gemm_nt(&xt, &wt, &ct).unwrap();
        let got = gpu.to_cpu_f32(&ct).unwrap();
        let mut worst = 0.0f32;
        let mut scale = 0.0f32;
        for r in 0..n {
            let mut acc = 0.0f32;
            for i in 0..k {
                acc += x[i] * f32::from(wb[r * k + i]);
            }
            worst = worst.max((acc - got[r]).abs());
            scale = scale.max(acc.abs());
        }
        let rel = worst / scale.max(1e-30);
        eprintln!("n={n} k={k}: Δmax {worst:.3e} при |y|max {scale:.3e} (отн {rel:.2e})");
        assert!(rel < 1e-5, "n={n} k={k}: отн {rel:.2e}");
    }
}
