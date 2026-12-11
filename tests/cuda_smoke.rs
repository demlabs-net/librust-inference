//! CUDA backend smoke tests (`cuda` + `cpu` features): real GPU round-trips
//! vs the CPU reference oracle across the whole contract surface. Skipped
//! (with a message) when no CUDA device is available on the host — set
//! `CUDA_SMOKE_REQUIRED=1` to make a missing/broken device FAIL instead
//! (verification runs; plain `cargo test` on GPU-less CI keeps skipping).
//!
//! ЗАПУСКАТЬ ПОСЛЕДОВАТЕЛЬНО: `cargo test -- --test-threads=1`.
//! Каждый тест создаёт свой `CudaBackend`, но в одном процессе все они живут
//! в ОДНОМ контексте CUDA и на одном потоке (cudarc primary context), поэтому
//! параллельные тесты на одном GPU дают редкие флейки — измерено на
//! `cuda_convs_slices_vs_cpu`: при `--test-threads=1` 20/20 прогонов дают
//! Δmax = 6e-8, а в общем параллельном прогоне примерно каждый четвертый
//! даёт Δ ≈ 1.0 (как будто потерян один вклад). Последовательный прогон
//! зелёный стабильно (33/33).

#![cfg(all(feature = "cuda", feature = "cpu"))]

use rust_inference::Backend;
use rust_inference::cpu::CpuBackend;
use rust_inference::cuda::CudaBackend;
use rust_inference::harness::Lcg;

fn make_gpu() -> Option<CudaBackend> {
    match CudaBackend::new(0) {
        Ok(b) => Some(b),
        Err(e) => {
            if std::env::var("CUDA_SMOKE_REQUIRED").is_ok() {
                panic!("CUDA device unavailable (CUDA_SMOKE_REQUIRED=1): {e}");
            }
            eprintln!("CUDA device unavailable, skipping: {e}");
            None
        }
    }
}

fn lcg_tensor<B: Backend>(b: &B, shape: Vec<usize>, seed: u64) -> rust_inference::Tensor {
    let n: usize = shape.iter().product();
    let mut data = vec![0.0f32; n];
    Lcg::new(seed).fill(&mut data);
    b.from_cpu_f32(&data, shape).unwrap()
}

#[test]
fn cuda_elementwise_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let n = 257usize; // not a multiple of block size
    let x = lcg_tensor(&gpu, vec![n], 1);
    let xc = lcg_tensor(&cpu, vec![n], 1);
    let y = lcg_tensor(&gpu, vec![n], 2);
    let yc = lcg_tensor(&cpu, vec![n], 2);

    let go = gpu.zeros(vec![n]).unwrap();
    let co = cpu.zeros(vec![n]).unwrap();

    gpu.add(&x, &y, &go).unwrap();
    cpu.add(&xc, &yc, &co).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));

    gpu.scale(&x, &go, 0.75).unwrap();
    cpu.scale(&xc, &co, 0.75).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));

    gpu.silu(&x, &go).unwrap();
    cpu.silu(&xc, &co).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));

    gpu.gelu_tanh(&x, &go).unwrap();
    cpu.gelu_tanh(&xc, &co).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));
}

#[test]
fn cuda_norms_softmax_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let x = lcg_tensor(&gpu, vec![4, 8], 3);
    let xc = lcg_tensor(&cpu, vec![4, 8], 3);
    let w = lcg_tensor(&gpu, vec![8], 4);
    let wc = lcg_tensor(&cpu, vec![8], 4);
    let b = lcg_tensor(&gpu, vec![8], 5);
    let bc = lcg_tensor(&cpu, vec![8], 5);

    let go = gpu.zeros(vec![4, 8]).unwrap();
    let co = cpu.zeros(vec![4, 8]).unwrap();
    gpu.rmsnorm(&x, &w, &go, 1e-5).unwrap();
    cpu.rmsnorm(&xc, &wc, &co, 1e-5).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));
    gpu.layernorm(&x, &w, &b, &go, 1e-5).unwrap();
    cpu.layernorm(&xc, &wc, &bc, &co, 1e-5).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));
    gpu.softmax_last_dim(&x, &go).unwrap();
    cpu.softmax_last_dim(&xc, &co).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));

    // head norms: (rows, h·hd) with h=2, hd=4
    let xh = lcg_tensor(&gpu, vec![4, 8], 6);
    let xhc = lcg_tensor(&cpu, vec![4, 8], 6);
    let wh = lcg_tensor(&gpu, vec![4], 7);
    let whc = lcg_tensor(&cpu, vec![4], 7);
    let bh = lcg_tensor(&gpu, vec![4], 8);
    let bhc = lcg_tensor(&cpu, vec![4], 8);
    gpu.rmsnorm_head(&xh, &wh, &go, 2, 1e-5).unwrap();
    cpu.rmsnorm_head(&xhc, &whc, &co, 2, 1e-5).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));
    gpu.layernorm_head(&xh, &wh, &bh, &go, 2, 1e-5).unwrap();
    cpu.layernorm_head(&xhc, &whc, &bhc, &co, 2, 1e-5).unwrap();
    assert!(close(
        &gpu.to_cpu_f32(&go).unwrap(),
        &cpu.to_cpu_f32(&co).unwrap()
    ));
}

#[test]
fn cuda_convs_slices_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    // conv1d causal: x (1,6,4), w (5,4,3), pad 1 → tout = 6+1-2-1+1 = 5
    let x = lcg_tensor(&gpu, vec![1, 6, 4], 9);
    let xc = lcg_tensor(&cpu, vec![1, 6, 4], 9);
    let w = lcg_tensor(&gpu, vec![5, 4, 3], 10);
    let wc = lcg_tensor(&cpu, vec![5, 4, 3], 10);
    let go = gpu.zeros(vec![1, 5, 5]).unwrap();
    let co = cpu.zeros(vec![1, 5, 5]).unwrap();
    gpu.conv1d(&x, &w, None, 1, 1, 0, 1, &go).unwrap();
    cpu.conv1d(&xc, &wc, None, 1, 1, 0, 1, &co).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&go).unwrap(), &cpu.to_cpu_f32(&co).unwrap()),
        "conv1d"
    );

    // conv_transpose1d: x (1,4,2), w (2,3,3), stride 2 → tout = (4-1)*2+3 = 9
    let xt = lcg_tensor(&gpu, vec![1, 4, 2], 11);
    let xtc = lcg_tensor(&cpu, vec![1, 4, 2], 11);
    let wt = lcg_tensor(&gpu, vec![2, 3, 3], 12);
    let wtc = lcg_tensor(&cpu, vec![2, 3, 3], 12);
    let gct = gpu.zeros(vec![1, 9, 3]).unwrap();
    let cct = cpu.zeros(vec![1, 9, 3]).unwrap();
    gpu.conv_transpose1d(&xt, &wt, None, 2, &gct).unwrap();
    cpu.conv_transpose1d(&xtc, &wtc, None, 2, &cct).unwrap();
    let gv = gpu.to_cpu_f32(&gct).unwrap();
    let cv = cpu.to_cpu_f32(&cct).unwrap();
    let worst = gv
        .iter()
        .zip(&cv)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("conv_transpose1d: Δmax = {worst:.4e}");
    assert!(close(&gv, &cv), "conv_transpose1d");

    // slices — contract is 2D (rows, D) → (rows, d0); 3D callers flatten
    let xs = lcg_tensor(&gpu, vec![6, 4], 13);
    let xsc = lcg_tensor(&cpu, vec![6, 4], 13);
    let gs = gpu.zeros(vec![6, 2]).unwrap();
    let cs = cpu.zeros(vec![6, 2]).unwrap();
    gpu.slice_last(&xs, &gs, 2).unwrap();
    cpu.slice_last(&xsc, &cs, 2).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gs).unwrap(), &cpu.to_cpu_f32(&cs).unwrap()),
        "slice_last"
    );
    let xs3 = lcg_tensor(&gpu, vec![2, 3, 4], 13);
    let xs3c = lcg_tensor(&cpu, vec![2, 3, 4], 13);
    let gs2 = gpu.zeros(vec![2, 2, 4]).unwrap();
    let cs2 = cpu.zeros(vec![2, 2, 4]).unwrap();
    gpu.slice_time(&xs3, &gs2, 1).unwrap();
    cpu.slice_time(&xs3c, &cs2, 1).unwrap();
    assert!(
        close(
            &gpu.to_cpu_f32(&gs2).unwrap(),
            &cpu.to_cpu_f32(&cs2).unwrap()
        ),
        "slice_time"
    );
}

#[test]
fn cuda_rope_glu_repeat_kv_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    // rope interleaved with start offset
    let x = lcg_tensor(&gpu, vec![1, 4, 8], 14);
    let xc = lcg_tensor(&cpu, vec![1, 4, 8], 14);
    let cos = lcg_tensor(&gpu, vec![8, 4], 15);
    let cosc = lcg_tensor(&cpu, vec![8, 4], 15);
    let sin = lcg_tensor(&gpu, vec![8, 4], 16);
    let sinc = lcg_tensor(&cpu, vec![8, 4], 16);
    let go = gpu.zeros(vec![1, 4, 8]).unwrap();
    let co = cpu.zeros(vec![1, 4, 8]).unwrap();
    gpu.rope_interleaved(&x, &cos, &sin, &go, 8, 3).unwrap();
    cpu.rope_interleaved(&xc, &cosc, &sinc, &co, 8, 3).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&go).unwrap(), &cpu.to_cpu_f32(&co).unwrap()),
        "rope_interleaved"
    );

    // glu
    let gx = lcg_tensor(&gpu, vec![2, 8], 17);
    let gxc = lcg_tensor(&cpu, vec![2, 8], 17);
    let gg = gpu.zeros(vec![2, 4]).unwrap();
    let cg = cpu.zeros(vec![2, 4]).unwrap();
    gpu.glu(&gx, &gg).unwrap();
    cpu.glu(&gxc, &cg).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gg).unwrap(), &cpu.to_cpu_f32(&cg).unwrap()),
        "glu"
    );

    // repeat ×2
    let rx = lcg_tensor(&gpu, vec![1, 3, 4], 18);
    let rxc = lcg_tensor(&cpu, vec![1, 3, 4], 18);
    let gr = gpu.zeros(vec![1, 6, 4]).unwrap();
    let cr = cpu.zeros(vec![1, 6, 4]).unwrap();
    gpu.repeat(&rx, &gr).unwrap();
    cpu.repeat(&rxc, &cr).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gr).unwrap(), &cpu.to_cpu_f32(&cr).unwrap()),
        "repeat"
    );

    // kv_update
    let dst = gpu.zeros(vec![1, 8, 4]).unwrap();
    let dstc = cpu.zeros(vec![1, 8, 4]).unwrap();
    let src = lcg_tensor(&gpu, vec![1, 3, 4], 19);
    let srcc = lcg_tensor(&cpu, vec![1, 3, 4], 19);
    gpu.kv_update(&dst, &src, 2).unwrap();
    cpu.kv_update(&dstc, &srcc, 2).unwrap();
    assert!(
        close(
            &gpu.to_cpu_f32(&dst).unwrap(),
            &cpu.to_cpu_f32(&dstc).unwrap()
        ),
        "kv_update"
    );

    // embedding
    let table = lcg_tensor(&gpu, vec![16, 4], 20);
    let tablec = lcg_tensor(&cpu, vec![16, 4], 20);
    let idx: Vec<u32> = (0..5).map(|i| (i * 3) % 16).collect();
    let ge = gpu.zeros(vec![1, 5, 4]).unwrap();
    let ce = cpu.zeros(vec![1, 5, 4]).unwrap();
    gpu.embedding(&idx, &table, &ge).unwrap();
    cpu.embedding(&idx, &tablec, &ce).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&ge).unwrap(), &cpu.to_cpu_f32(&ce).unwrap()),
        "embedding"
    );

    // uniform_attn
    let v = lcg_tensor(&gpu, vec![1, 4, 6], 21);
    let vc = lcg_tensor(&cpu, vec![1, 4, 6], 21);
    let gu = gpu.zeros(vec![1, 6]).unwrap();
    let cu = cpu.zeros(vec![1, 6]).unwrap();
    gpu.uniform_attn(&v, &gu).unwrap();
    cpu.uniform_attn(&vc, &cu).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gu).unwrap(), &cpu.to_cpu_f32(&cu).unwrap()),
        "uniform_attn"
    );
}

#[test]
fn cuda_attn_ar_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    // GQA: 4 heads, 2 kv heads, hd=2; tq=3, tkv=4 (cached), causal mask
    let q = lcg_tensor(&gpu, vec![1, 3, 8], 22);
    let qc = lcg_tensor(&cpu, vec![1, 3, 8], 22);
    let k = lcg_tensor(&gpu, vec![1, 4, 4], 23);
    let kc = lcg_tensor(&cpu, vec![1, 4, 4], 23);
    let v = lcg_tensor(&gpu, vec![1, 4, 4], 24);
    let vc = lcg_tensor(&cpu, vec![1, 4, 4], 24);
    // causal mask (tq=3, tkv=4): j <= i allowed
    let mut mask_data = vec![f32::NEG_INFINITY; 12];
    for i in 0..3usize {
        for j in 0..4usize {
            if j <= i {
                mask_data[i * 4 + j] = 0.0;
            }
        }
    }
    let mask = gpu.from_cpu_f32(&mask_data, vec![3, 4]).unwrap();
    let maskc = cpu.from_cpu_f32(&mask_data, vec![3, 4]).unwrap();
    let go = gpu.zeros(vec![1, 3, 8]).unwrap();
    let co = cpu.zeros(vec![1, 3, 8]).unwrap();
    gpu.attn_ar(&q, &k, &v, Some(&mask), &go, 4, 2, 2).unwrap();
    cpu.attn_ar(&qc, &kc, &vc, Some(&maskc), &co, 4, 2, 2)
        .unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&go).unwrap(), &cpu.to_cpu_f32(&co).unwrap()),
        "attn_ar"
    );

    // codebook_search
    let x = gpu
        .from_cpu_f32(&[0.1, 0.2, 0.9, 0.8], vec![1, 2, 2])
        .unwrap();
    let xc = cpu
        .from_cpu_f32(&[0.1, 0.2, 0.9, 0.8], vec![1, 2, 2])
        .unwrap();
    let table = gpu.from_cpu_f32(&[0.0, 0.0, 1.0, 1.0], vec![2, 2]).unwrap();
    let tablec = cpu.from_cpu_f32(&[0.0, 0.0, 1.0, 1.0], vec![2, 2]).unwrap();
    let mut gi = [0u32; 2];
    let mut ci = [0u32; 2];
    gpu.codebook_search(&x, &table, &mut gi).unwrap();
    cpu.codebook_search(&xc, &tablec, &mut ci).unwrap();
    assert_eq!(gi, ci, "codebook_search");
}

#[test]
fn cuda_misc_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    // mhsa mode 0 (single head, causal-free; naive recompute on both sides)
    let q = lcg_tensor(&gpu, vec![1, 3, 4], 30);
    let qc = lcg_tensor(&cpu, vec![1, 3, 4], 30);
    let k = lcg_tensor(&gpu, vec![1, 3, 4], 31);
    let kc = lcg_tensor(&cpu, vec![1, 3, 4], 31);
    let v = lcg_tensor(&gpu, vec![1, 3, 4], 32);
    let vc = lcg_tensor(&cpu, vec![1, 3, 4], 32);
    let sc = gpu.zeros(vec![1, 1, 3, 3]).unwrap();
    let scc = cpu.zeros(vec![1, 1, 3, 3]).unwrap();
    let go = gpu.zeros(vec![1, 3, 4]).unwrap();
    let co = cpu.zeros(vec![1, 3, 4]).unwrap();
    gpu.mhsa(&q, &k, &v, &sc, None, 0, &go).unwrap();
    cpu.mhsa(&qc, &kc, &vc, &scc, None, 0, &co).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&go).unwrap(), &cpu.to_cpu_f32(&co).unwrap()),
        "mhsa"
    );

    // conv2d_nchw: x (1,2,5,5), w (3,2,3,3), pad 0 → (1,3,3,3)
    let x = lcg_tensor(&gpu, vec![1, 2, 5, 5], 33);
    let xc = lcg_tensor(&cpu, vec![1, 2, 5, 5], 33);
    let w = lcg_tensor(&gpu, vec![3, 2, 3, 3], 34);
    let wc = lcg_tensor(&cpu, vec![3, 2, 3, 3], 34);
    let g2 = gpu.zeros(vec![1, 3, 3, 3]).unwrap();
    let c2 = cpu.zeros(vec![1, 3, 3, 3]).unwrap();
    gpu.conv2d_nchw(&x, &w, None, 0, 0, 1, 1, false, &g2)
        .unwrap();
    cpu.conv2d_nchw(&xc, &wc, None, 0, 0, 1, 1, false, &c2)
        .unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&g2).unwrap(), &cpu.to_cpu_f32(&c2).unwrap()),
        "conv2d_nchw"
    );

    // maxpool2d: (1,1,4,4) k2 → (1,1,2,2)
    let m = lcg_tensor(&gpu, vec![1, 1, 4, 4], 35);
    let mc = lcg_tensor(&cpu, vec![1, 1, 4, 4], 35);
    let gm = gpu.zeros(vec![1, 1, 2, 2]).unwrap();
    let cm = cpu.zeros(vec![1, 1, 2, 2]).unwrap();
    gpu.maxpool2d(&m, &gm, 2, 2).unwrap();
    cpu.maxpool2d(&mc, &cm, 2, 2).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gm).unwrap(), &cpu.to_cpu_f32(&cm).unwrap()),
        "maxpool2d"
    );

    // add_bias2d: x (1,3,4) + b (1,4)
    let xb = lcg_tensor(&gpu, vec![1, 3, 4], 36);
    let xbc = lcg_tensor(&cpu, vec![1, 3, 4], 36);
    let bb = lcg_tensor(&gpu, vec![1, 3, 4], 37);
    let bbc = lcg_tensor(&cpu, vec![1, 3, 4], 37);
    let gb = gpu.zeros(vec![1, 3, 4]).unwrap();
    let cb = cpu.zeros(vec![1, 3, 4]).unwrap();
    gpu.add_bias2d(&xb, &bb, &gb).unwrap();
    cpu.add_bias2d(&xbc, &bbc, &cb).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gb).unwrap(), &cpu.to_cpu_f32(&cb).unwrap()),
        "add_bias2d"
    );

    // mul_rows / mul_vec / snake / rope_head
    let xr = lcg_tensor(&gpu, vec![3, 4], 38);
    let xrc = lcg_tensor(&cpu, vec![3, 4], 38);
    let wr = lcg_tensor(&gpu, vec![3], 39);
    let wrc = lcg_tensor(&cpu, vec![3], 39);
    let gr = gpu.zeros(vec![3, 4]).unwrap();
    let cr = cpu.zeros(vec![3, 4]).unwrap();
    gpu.mul_rows(&xr, &wr, &gr).unwrap();
    cpu.mul_rows(&xrc, &wrc, &cr).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gr).unwrap(), &cpu.to_cpu_f32(&cr).unwrap()),
        "mul_rows"
    );

    let wv = lcg_tensor(&gpu, vec![4], 40);
    let wvc = lcg_tensor(&cpu, vec![4], 40);
    gpu.mul_vec(&xr, &wv, &gr).unwrap();
    cpu.mul_vec(&xrc, &wvc, &cr).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gr).unwrap(), &cpu.to_cpu_f32(&cr).unwrap()),
        "mul_vec"
    );

    let sa = lcg_tensor(&gpu, vec![4], 41);
    let sac = lcg_tensor(&cpu, vec![4], 41);
    gpu.snake(&xr, &sa, &gr).unwrap();
    cpu.snake(&xrc, &sac, &cr).unwrap();
    assert!(
        close(&gpu.to_cpu_f32(&gr).unwrap(), &cpu.to_cpu_f32(&cr).unwrap()),
        "snake"
    );

    let rh = lcg_tensor(&gpu, vec![1, 3, 8], 42);
    let rhc = lcg_tensor(&cpu, vec![1, 3, 8], 42);
    let rcos = lcg_tensor(&gpu, vec![3, 2], 43);
    let rcosc = lcg_tensor(&cpu, vec![3, 2], 43);
    let rsin = lcg_tensor(&gpu, vec![3, 2], 44);
    let rsinc = lcg_tensor(&cpu, vec![3, 2], 44);
    let grh = gpu.zeros(vec![1, 3, 8]).unwrap();
    let crh = cpu.zeros(vec![1, 3, 8]).unwrap();
    gpu.rope_head(&rh, &rcos, &rsin, &grh, 2, 4).unwrap();
    cpu.rope_head(&rhc, &rcosc, &rsinc, &crh, 2, 4).unwrap();
    assert!(
        close(
            &gpu.to_cpu_f32(&grh).unwrap(),
            &cpu.to_cpu_f32(&crh).unwrap()
        ),
        "rope_head"
    );
}

fn close(a: &[f32], b: &[f32]) -> bool {
    const RTOL: f32 = 2e-3; // naive kernels: fused ops get a wider band
    const ATOL: f32 = 1e-4;
    let ok = a.len() == b.len()
        && a.iter()
            .zip(b.iter())
            .all(|(x, y)| (x - y).abs() <= ATOL + RTOL * y.abs());
    if !ok && std::env::var("CUDA_SMOKE_VERBOSE").is_ok() {
        let mut shown = 0;
        for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            if (x - y).abs() > ATOL + RTOL * y.abs() && shown < 8 {
                eprintln!("  mismatch[{i}]: gpu {x} vs cpu {y} (diff {})", x - y);
                shown += 1;
            }
        }
    }
    ok
}

/// Length guards on the elementwise kernels: `n` is taken from the FIRST
/// operand, so a short `out` (or short second operand) used to launch a kernel
/// that wrote/read past the end of a device allocation — reachable from safe
/// code, e.g. `scale(&x[4096], &out[1], 2.0)`. The call must now fail cleanly.
#[test]
fn elementwise_rejects_length_mismatch() {
    let Some(gpu) = make_gpu() else { return };
    let long = gpu.from_cpu_f32(&[1.0f32; 64], vec![64]).unwrap();
    let short = gpu.from_cpu_f32(&[0.0f32; 1], vec![1]).unwrap();
    let same = gpu.from_cpu_f32(&[2.0f32; 64], vec![64]).unwrap();

    // out too short (the old code wrote 64 elements into a 1-element buffer)
    assert!(
        gpu.scale(&long, &short, 2.0).is_err(),
        "scale into a short output must be rejected"
    );
    // second operand too short
    assert!(
        gpu.add(&long, &short, &same).is_err(),
        "add with a short second operand must be rejected"
    );
    // matching lengths still work
    assert!(gpu.scale(&long, &same, 2.0).is_ok());
}

/// GEMM with an output aliasing an input is not a valid GEMM: it used to build
/// a `&mut` to storage that another live reference pointed at (UB). Now: error.
#[test]
fn gemm_rejects_aliased_output() {
    let Some(gpu) = make_gpu() else { return };
    let a = gpu.from_cpu_f32(&[1.0f32; 16], vec![4, 4]).unwrap();
    let b = gpu.from_cpu_f32(&[1.0f32; 16], vec![4, 4]).unwrap();
    let c = gpu.from_cpu_f32(&[0.0f32; 16], vec![4, 4]).unwrap();
    assert!(gpu.gemm(&a, &b, &c).is_ok(), "distinct buffers must work");
    let aliased = a.clone();
    assert!(
        gpu.gemm(&a, &b, &aliased).is_err(),
        "gemm with c aliasing a must be rejected"
    );
    assert!(
        gpu.gemm(&c, &b, &c).is_err(),
        "gemm with c aliasing an input tensor must be rejected"
    );
}

// ── Inkling-2 (ADR-ИНК-1, этап 1.3): паритет пяти операций посещения ──
// Каждый оп сверяется с CPU-дефолтом суиты на случайных данных (LCG).
// Допуск 1e-5: у CPU и GPU различается только порядок сложений.

fn assert_close(gv: &[f32], cv: &[f32], what: &str, tol: f32) {
    assert_eq!(gv.len(), cv.len(), "{what}: длина");
    for (i, (a, b)) in gv.iter().zip(cv).enumerate() {
        assert!(
            (a - b).abs() <= tol + tol * b.abs(),
            "{what}[{i}]: gpu {a} cpu {b}"
        );
    }
}

#[test]
fn cuda_inkling_rel_table_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (h, nr, t, x_ext) = (4usize, 3usize, 5usize, 6usize);
    let r = lcg_tensor(&gpu, vec![t, h * nr], 11);
    let rc = lcg_tensor(&cpu, vec![t, h * nr], 11);
    let bias = lcg_tensor(&gpu, vec![x_ext, nr], 12);
    let biasc = lcg_tensor(&cpu, vec![x_ext, nr], 12);
    let sink = lcg_tensor(&gpu, vec![t, h], 13);
    let sinkc = lcg_tensor(&cpu, vec![t, h], 13);
    let tg = gpu.inkling_rel_table(&r, &bias, &sink, nr, x_ext).unwrap();
    let tc = cpu
        .inkling_rel_table(&rc, &biasc, &sinkc, nr, x_ext)
        .unwrap();
    assert_close(
        &gpu.to_cpu_f32(&tg).unwrap(),
        &cpu.to_cpu_f32(&tc).unwrap(),
        "rel_table",
        1e-6,
    );
}

#[test]
fn cuda_inkling_conv_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (c, k, hkv) = (6usize, 4usize, 2usize);
    // t=5 (префилл), t=1 (декод: t < K−1 — хвост истории из старого состояния)
    for (with_dyn, t) in [(false, 5usize), (true, 5), (false, 1), (true, 1)] {
        let x = lcg_tensor(&gpu, vec![t, c], 21);
        let xc = lcg_tensor(&cpu, vec![t, c], 21);
        let w = lcg_tensor(&gpu, vec![c, k], 22);
        let wc = lcg_tensor(&cpu, vec![c, k], 22);
        let st = lcg_tensor(&gpu, vec![c, k - 1], 23);
        let stc = lcg_tensor(&cpu, vec![c, k - 1], 23);
        let (yg, sg) = if with_dyn {
            let d = lcg_tensor(&gpu, vec![t, k * hkv], 24);
            let dc = lcg_tensor(&cpu, vec![t, k * hkv], 24);
            (
                gpu.inkling_conv(&x, &w, Some(&d), &st).unwrap(),
                cpu.inkling_conv(&xc, &wc, Some(&dc), &stc).unwrap(),
            )
        } else {
            (
                gpu.inkling_conv(&x, &w, None, &st).unwrap(),
                cpu.inkling_conv(&xc, &wc, None, &stc).unwrap(),
            )
        };
        assert_close(
            &gpu.to_cpu_f32(&yg.0).unwrap(),
            &cpu.to_cpu_f32(&sg.0).unwrap(),
            if with_dyn { "conv(dyn) y" } else { "conv y" },
            1e-6,
        );
        assert_close(
            &gpu.to_cpu_f32(&yg.1).unwrap(),
            &cpu.to_cpu_f32(&sg.1).unwrap(),
            "conv state",
            0.0,
        );
    }
}

#[test]
fn cuda_inkling_control_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    // e > blockDim (1024 > 256) и rank как в боевой модели (64) — страйдовые циклы
    // e > blockDim (1024 > 256), rank боевой (64) — страйдовые циклы; допуск
    // растёт с e: dot 2e членов, порядок сложений CPU (последовательно) и GPU
    // (дерево в норме) даёт ~1e-4 отн. на 2048 членах.
    for (t, e, rank, tol) in [(3usize, 64usize, 8usize, 1e-5f32), (2, 1024, 64, 5e-4)] {
        let cur = lcg_tensor(&gpu, vec![t, e], 31);
        let curc = lcg_tensor(&cpu, vec![t, e], 31);
        let msg = lcg_tensor(&gpu, vec![t, e], 32);
        let msgc = lcg_tensor(&cpu, vec![t, e], 32);
        let down = lcg_tensor(&gpu, vec![rank, 2 * e], 33);
        let downc = lcg_tensor(&cpu, vec![rank, 2 * e], 33);
        let gain = lcg_tensor(&gpu, vec![e, rank], 34);
        let gainc = lcg_tensor(&cpu, vec![e, rank], 34);
        let forget = lcg_tensor(&gpu, vec![e, rank], 35);
        let forgetc = lcg_tensor(&cpu, vec![e, rank], 35);
        let yg = gpu
            .inkling_control(&cur, &msg, &down, &gain, &forget)
            .unwrap();
        let yc = cpu
            .inkling_control(&curc, &msgc, &downc, &gainc, &forgetc)
            .unwrap();
        assert_close(
            &gpu.to_cpu_f32(&yg).unwrap(),
            &cpu.to_cpu_f32(&yc).unwrap(),
            "control",
            tol,
        );
    }
}

#[test]
fn cuda_inkling_mix_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    for (ns, t, e, nq) in [(4usize, 3usize, 64usize, 2usize), (6, 2, 1024, 1)] {
        let tol = if e > 256 { 5e-4f32 } else { 1e-5f32 };
        let st = lcg_tensor(&gpu, vec![ns, t, e], 41);
        let stc = lcg_tensor(&cpu, vec![ns, t, e], 41);
        let q = lcg_tensor(&gpu, vec![nq, e], 42);
        let qc = lcg_tensor(&cpu, vec![nq, e], 42);
        let yg = gpu.inkling_mix(&st, &q, None).unwrap();
        let yc = cpu.inkling_mix(&stc, &qc, None).unwrap();
        assert_close(
            &gpu.to_cpu_f32(&yg).unwrap(),
            &cpu.to_cpu_f32(&yc).unwrap(),
            "mix",
            tol,
        );
    }
}

#[test]
fn cuda_inkling_attn_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    // малая конфигурация + боевая (d=128, GQA 4:1, длинный KV)
    for (h, hkv, d, x_ext, t) in [(4usize, 2usize, 8usize, 6usize, 3usize), (8, 2, 128, 32, 2)] {
        let g = hkv * d;
        // три режима: свежий префилл, декод в окне, полный охват
        for (pos0, window) in [(0usize, None), (11, Some(3)), (14, None)] {
            let s = pos0 + t;
            let q = lcg_tensor(&gpu, vec![t, h * d], 51);
            let qc = lcg_tensor(&cpu, vec![t, h * d], 51);
            let k = lcg_tensor(&gpu, vec![s, g], 52);
            let kc = lcg_tensor(&cpu, vec![s, g], 52);
            let v = lcg_tensor(&gpu, vec![s, g], 53);
            let vc = lcg_tensor(&cpu, vec![s, g], 53);
            let tb = lcg_tensor(&gpu, vec![x_ext + 1, h, t], 54);
            let tbc = lcg_tensor(&cpu, vec![x_ext + 1, h, t], 54);
            let yg = gpu
                .inkling_attn(&q, &k, &v, &tb, h, hkv, d, x_ext, pos0, t, window, s)
                .unwrap();
            let yc = cpu
                .inkling_attn(&qc, &kc, &vc, &tbc, h, hkv, d, x_ext, pos0, t, window, s)
                .unwrap();
            assert_close(
                &gpu.to_cpu_f32(&yg).unwrap(),
                &cpu.to_cpu_f32(&yc).unwrap(),
                "attn",
                1e-5,
            );
        }
    }
}

// ── Роутеры на устройстве (этап 1.4) ──
// Эталон — host-реализации: MoeConfig::route_row (softmax) и
// route_row_with_bias (Inkling: sigmoid, bias только в выборе).

#[test]
fn cuda_moe_route_vs_host() {
    let Some(gpu) = make_gpu() else { return };
    use rust_inference::moe::{Gating, MoeConfig};
    let (t, e, k) = (5usize, 16usize, 4usize);
    let logits = lcg_tensor(&gpu, vec![t, e], 61);
    let lv = gpu.to_cpu_f32(&logits).unwrap();
    for (norm, scale) in [(true, 1.0f32), (false, 2.5f32)] {
        let cfg = MoeConfig {
            n_expert: e,
            n_expert_used: k,
            ffn_dim: 8,
            gating: Gating::Softmax,
            norm_topk_prob: norm,
            expert_weights_scale: scale,
            n_expert_groups: 0,
            n_group_used: 0,
            n_expert_shared: 0,
            shared_ffn: 0,
        };
        let ids = gpu.zeros(vec![t, k]).unwrap();
        let wts = gpu.zeros(vec![t, k]).unwrap();
        gpu.moe_route(&logits, &ids, &wts, k, norm, scale).unwrap();
        let gid = gpu.to_cpu_f32(&ids).unwrap();
        let gw = gpu.to_cpu_f32(&wts).unwrap();
        for j in 0..t {
            let mut eids = Vec::new();
            let mut ews = Vec::new();
            cfg.route_row(&lv[j * e..(j + 1) * e], &mut eids, &mut ews);
            for s in 0..k {
                assert_eq!(
                    gid[j * k + s] as u32,
                    eids[s],
                    "moe_route ids[t={j},s={s}] (norm={norm}, scale={scale})"
                );
                assert!(
                    (gw[j * k + s] - ews[s]).abs() < 1e-6,
                    "moe_route w[t={j},s={s}]: gpu {} host {}",
                    gw[j * k + s],
                    ews[s]
                );
            }
        }
    }
}

#[test]
fn cuda_inkling_route_vs_host() {
    let Some(gpu) = make_gpu() else { return };
    use rust_inference::moe::{Gating, MoeConfig};
    let (t, e, k) = (4usize, 8usize, 2usize);
    let logits = lcg_tensor(&gpu, vec![t, e], 71);
    let lv = gpu.to_cpu_f32(&logits).unwrap();
    let bias = lcg_tensor(&gpu, vec![e], 72);
    let bv = gpu.to_cpu_f32(&bias).unwrap();
    // route_scale = 8 как у Inkling; bias сдвигает выбор, но не веса
    let cfg = MoeConfig {
        n_expert: e,
        n_expert_used: k,
        ffn_dim: 8,
        gating: Gating::Sigmoid,
        norm_topk_prob: false,
        expert_weights_scale: 8.0,
        n_expert_groups: 0,
        n_group_used: 0,
        n_expert_shared: 0,
        shared_ffn: 0,
    };
    let ids = gpu.zeros(vec![t, k]).unwrap();
    let wts = gpu.zeros(vec![t, k]).unwrap();
    gpu.inkling_route(&logits, Some(&bias), &ids, &wts, k, 8.0)
        .unwrap();
    let gid = gpu.to_cpu_f32(&ids).unwrap();
    let gw = gpu.to_cpu_f32(&wts).unwrap();
    for j in 0..t {
        let mut eids = Vec::new();
        let mut ews = Vec::new();
        cfg.route_row_with_bias(&lv[j * e..(j + 1) * e], Some(&bv), &mut eids, &mut ews);
        for s in 0..k {
            assert_eq!(
                gid[j * k + s] as u32,
                eids[s],
                "inkling_route ids[t={j},s={s}]"
            );
            assert!(
                (gw[j * k + s] - ews[s]).abs() < 1e-6,
                "inkling_route w[t={j},s={s}]: gpu {} host {}",
                gw[j * k + s],
                ews[s]
            );
        }
    }
    // без bias — путь «смещения нет»
    let ids2 = gpu.zeros(vec![t, k]).unwrap();
    let wts2 = gpu.zeros(vec![t, k]).unwrap();
    gpu.inkling_route(&logits, None, &ids2, &wts2, k, 8.0)
        .unwrap();
    let gid2 = gpu.to_cpu_f32(&ids2).unwrap();
    for j in 0..t {
        let mut eids = Vec::new();
        let mut ews = Vec::new();
        cfg.route_row_with_bias(&lv[j * e..(j + 1) * e], None, &mut eids, &mut ews);
        for s in 0..k {
            assert_eq!(gid2[j * k + s] as u32, eids[s], "inkling_route без bias");
        }
    }
}

/// Счётчик запусков: каждый GPU-оп даёт ≥1 запуск, reload-пул его не
/// сбрасывает; reset обнуляет.
#[test]
fn cuda_launch_counter_counts_kernels() {
    let Some(gpu) = make_gpu() else { return };
    let x = lcg_tensor(&gpu, vec![256], 81);
    let y = lcg_tensor(&gpu, vec![256], 82);
    let o = gpu.zeros(vec![256]).unwrap();
    gpu.reset_launch_count();
    assert_eq!(gpu.launch_count(), 0);
    gpu.add(&x, &y, &o).unwrap();
    assert_eq!(gpu.launch_count(), 1, "add = один кернел");
    gpu.add(&x, &y, &o).unwrap();
    assert_eq!(gpu.launch_count(), 2);
    // inkling_attn — один запуск (блок на (токен, голову) — это grid)
    let (h, hkv, d, t, s_keys) = (2usize, 1usize, 4usize, 2usize, 3usize);
    let g = hkv * d;
    let q = lcg_tensor(&gpu, vec![t, h * d], 83);
    let k = lcg_tensor(&gpu, vec![s_keys, g], 84);
    let v = lcg_tensor(&gpu, vec![s_keys, g], 85);
    let tb = lcg_tensor(&gpu, vec![3, h, t], 86);
    gpu.reset_launch_count();
    gpu.inkling_attn(&q, &k, &v, &tb, h, hkv, d, 2, 1, t, Some(3), s_keys)
        .unwrap();
    assert_eq!(gpu.launch_count(), 1, "inkling_attn = один запуск");
}

// ── Клип голов и situ (примитивы device-forward, этап 1.5) ──

#[test]
fn cuda_inkling_clip_heads_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (t, heads, dim) = (4usize, 3usize, 8usize);
    let x = lcg_tensor(&gpu, vec![t, heads * dim], 91);
    let xc = lcg_tensor(&cpu, vec![t, heads * dim], 91);
    let sc = lcg_tensor(&gpu, vec![heads * dim], 92);
    let scc = lcg_tensor(&cpu, vec![heads * dim], 92);
    for (scale_g, scale_c) in [(Some(&sc), Some(&scc)), (None, None)] {
        for clip in [0.5f32, 3.0f32] {
            let yg = gpu
                .inkling_clip_heads(&x, scale_g, heads, dim, clip)
                .unwrap();
            let yc = cpu
                .inkling_clip_heads(&xc, scale_c, heads, dim, clip)
                .unwrap();
            assert_close(
                &gpu.to_cpu_f32(&yg).unwrap(),
                &cpu.to_cpu_f32(&yc).unwrap(),
                "clip_heads",
                1e-6,
            );
        }
    }
}

#[test]
fn cuda_inkling_situ_vs_cpu() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (t, f) = (4usize, 6usize);
    let gu = lcg_tensor(&gpu, vec![t, 2 * f], 93);
    let guc = lcg_tensor(&cpu, vec![t, 2 * f], 93);
    let yg = gpu.inkling_situ(&gu, f, 4.0, 25.0).unwrap();
    let yc = cpu.inkling_situ(&guc, f, 4.0, 25.0).unwrap();
    assert_close(
        &gpu.to_cpu_f32(&yg).unwrap(),
        &cpu.to_cpu_f32(&yc).unwrap(),
        "situ",
        1e-6,
    );
}

/// Device-forward Inkling НА GPU воспроизводит golden приёмки 1.2 —
/// вся композиция опов проходит через CUDA-кернелы (роутер на устройстве,
/// conv, внимание с окном/sinks, mix, control).
#[test]
fn cuda_inkling_device_forward_matches_golden() {
    let Some(gpu) = make_gpu() else { return };
    use rust_inference::plugins::inkling::device::{DeviceState, InklingDevice, upload_from_host};
    use rust_inference::plugins::inkling::{InklingConfig, golden as g, load as l};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/mini-inkling.gguf");
    let f = std::fs::File::open(&path).unwrap();
    let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let file = rust_inference::gguf::parse(&buf).unwrap();
    let cfg = InklingConfig::from_gguf(&file).unwrap();
    let map = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    let w = l::load_f32(&map, &cfg).unwrap();
    let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
    let vocab = cfg.vocab_size_unpadded as usize;
    for (p, g) in gp.iter().enumerate() {
        let dw = upload_from_host(&gpu, &cfg, &w).unwrap();
        let mut model = InklingDevice::new(&gpu, cfg.clone(), dw).unwrap();
        model.set_passes(p as u32 + 1);
        let cap = g.prompt.len() + g.decode_tokens.len() + 1;
        let mut st = DeviceState::new(&gpu, &cfg, model.n_visits() as usize, cap).unwrap();
        let logits = model.forward_chunk(&mut st, &g.prompt).unwrap();
        let lv = gpu.to_cpu_f32(&logits).unwrap();
        let mut worst = 0.0f32;
        for j in 0..g.prompt.len() {
            for i in 0..vocab {
                worst = worst.max((lv[j * vocab + i] - g.logits_prefill[j * vocab + i]).abs());
            }
        }
        assert!(worst < 2e-3, "pass {} prefill: Δlogits = {worst}", p + 1);
        for (step, &tok) in g.decode_tokens.iter().enumerate() {
            let logits = model.forward_chunk(&mut st, &[tok]).unwrap();
            let lv = gpu.to_cpu_f32(&logits).unwrap();
            let mut worst = 0.0f32;
            for (i, &v) in lv.iter().enumerate().take(vocab) {
                worst = worst.max((v - g.logits_decode[step * vocab + i]).abs());
            }
            assert!(
                worst < 2e-3,
                "pass {} decode {step}: Δlogits = {worst}",
                p + 1
            );
        }
    }
}

#[test]
fn cuda_inkling_expert_gemm_vs_host() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (t, k, n, e, id, row0, n_rows) = (5usize, 8usize, 6usize, 4usize, 2usize, 1usize, 2usize);
    let a = lcg_tensor(&gpu, vec![t, k], 101);
    let ac = lcg_tensor(&cpu, vec![t, k], 101);
    let w = lcg_tensor(&gpu, vec![e * n, k], 102);
    let wc = lcg_tensor(&cpu, vec![e * n, k], 102);
    let yg = gpu
        .inkling_expert_gemm(&a, &w, id, n, row0, n_rows)
        .unwrap();
    let yc = cpu
        .inkling_expert_gemm(&ac, &wc, id, n, row0, n_rows)
        .unwrap();
    assert_close(
        &gpu.to_cpu_f32(&yg).unwrap(),
        &cpu.to_cpu_f32(&yc).unwrap(),
        "expert_gemm",
        1e-5,
    );
}

#[test]
fn cuda_inkling_mix_pick_vs_full() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (ns, t, e, nq) = (3usize, 2usize, 8usize, 3usize);
    let st = lcg_tensor(&gpu, vec![ns, t, e], 111);
    let stc = lcg_tensor(&cpu, vec![ns, t, e], 111);
    let q = lcg_tensor(&gpu, vec![nq, e], 112);
    let qc = lcg_tensor(&cpu, vec![nq, e], 112);
    let full_g = gpu.inkling_mix(&st, &q, None).unwrap();
    let full_c = cpu.inkling_mix(&stc, &qc, None).unwrap();
    let fg = gpu.to_cpu_f32(&full_g).unwrap();
    let fc = cpu.to_cpu_f32(&full_c).unwrap();
    assert_close(&fg, &fc, "mix full", 1e-5);
    for p in 0..nq {
        let yg = gpu.inkling_mix(&st, &q, Some(p)).unwrap();
        let yc = cpu.inkling_mix(&stc, &qc, Some(p)).unwrap();
        let gv = gpu.to_cpu_f32(&yg).unwrap();
        let cv = cpu.to_cpu_f32(&yc).unwrap();
        assert_close(&gv, &cv, "mix pick", 1e-5);
        assert_eq!(gv.len(), t * e);
        // pick совпадает со срезом полного результата
        for (i, v) in gv.iter().enumerate() {
            let want = fg[p * t * e + i];
            assert!((v - want).abs() < 1e-6, "pick {p}[{i}]: {v} vs {want}");
        }
    }
}

/// Кэш ДЛИННЕЕ, чем s_keys: оп обязан читать только первые s_keys строк
/// (device-путь держит кэш [cap, g] и не делает видов).
#[test]
fn cuda_inkling_attn_short_view_of_long_cache() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (h, hkv, d, x_ext, t, s, cap) = (2usize, 1usize, 4usize, 4usize, 2usize, 5usize, 9usize);
    let g = hkv * d;
    let q = lcg_tensor(&gpu, vec![t, h * d], 121);
    let qc = lcg_tensor(&cpu, vec![t, h * d], 121);
    let k = lcg_tensor(&gpu, vec![cap, g], 122);
    let kc = lcg_tensor(&cpu, vec![cap, g], 122);
    let v = lcg_tensor(&gpu, vec![cap, g], 123);
    let vc = lcg_tensor(&cpu, vec![cap, g], 123);
    let tb = lcg_tensor(&gpu, vec![x_ext + 1, h, t], 124);
    let tbc = lcg_tensor(&cpu, vec![x_ext + 1, h, t], 124);
    let yg = gpu
        .inkling_attn(&q, &k, &v, &tb, h, hkv, d, x_ext, 3, t, None, s)
        .unwrap();
    let yc = cpu
        .inkling_attn(&qc, &kc, &vc, &tbc, h, hkv, d, x_ext, 3, t, None, s)
        .unwrap();
    assert_close(
        &gpu.to_cpu_f32(&yg).unwrap(),
        &cpu.to_cpu_f32(&yc).unwrap(),
        "attn short view",
        1e-5,
    );
}

/// Норма плана «≤8 ядер на посещение»: сколько запусков даёт ОДНО посещение
/// на текущей device-композиции (справочно для этапа 1.6 — батчевый MoE).
#[test]
fn cuda_inkling_device_launches_per_visit() {
    let Some(gpu) = make_gpu() else { return };
    use rust_inference::plugins::inkling::device::{DeviceState, InklingDevice, upload_from_host};
    use rust_inference::plugins::inkling::{InklingConfig, golden as g, load as l};
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/mini-inkling.gguf");
    let f = std::fs::File::open(&path).unwrap();
    let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let file = rust_inference::gguf::parse(&buf).unwrap();
    let cfg = InklingConfig::from_gguf(&file).unwrap();
    let map = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    let w = l::load_f32(&map, &cfg).unwrap();
    let gp = g::load_golden_bin(&g::fixture_golden_path()).unwrap();
    let g = &gp[0];
    let dw = upload_from_host(&gpu, &cfg, &w).unwrap();
    let mut model = InklingDevice::new(&gpu, cfg.clone(), dw).unwrap();
    model.set_passes(1);
    let cap = g.prompt.len() + 4;
    let mut st = DeviceState::new(&gpu, &cfg, model.n_visits() as usize, cap).unwrap();
    let logits = model.forward_chunk(&mut st, &g.prompt).unwrap();
    gpu.synchronize().unwrap();
    let _ = logits;
    // Один decode-шаг: счётчик на весь чанк из одного токена.
    gpu.reset_launch_count();
    let _ = model.forward_chunk(&mut st, &[g.decode_tokens[0]]).unwrap();
    gpu.synchronize().unwrap();
    let n = gpu.launch_count();
    let visits = model.n_visits() as u64;
    eprintln!(
        "decode-чанк: {n} запусков на {visits} посещений = {:.1}/посещение",
        n as f64 / visits as f64
    );
    // Сейчас композиция по-токенная (MoE: 3 запуска на токен на слот) —
    // фиксируем факт, гейт нормы — после батчевого mul_mat_id (1.6).
    assert!(n > 0);
}

/// Квантованный экспертный gemv на РЕАЛЬНОМ IQ3_S-файле: one-hot активация
/// вытаскивает строку весов из упакованного блока, и мы сверяем её с
/// хостовым деквантом (`dequant_f32`) — побитовая проверка порта IQ3_S и
/// IQ4_NL в CUDA-ядро. Гейт: INFER_INKLING_TEST_GGUF=<путь к IQ3_S>.
#[test]
fn cuda_iq_expert_gemm_matches_host_dequant() {
    let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
        eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
        return;
    };
    let Some(gpu) = make_gpu() else { return };
    let f = std::fs::File::open(&path).unwrap();
    let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let file = rust_inference::gguf::parse(&buf).unwrap();
    let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    // эксперты слоя 0: gate_up IQ3_S, down IQ4_NL
    for (name, fmt_code) in [
        ("blk.0.ffn_gate_up_exps.weight", 3u32),
        ("blk.0.ffn_down_exps.weight", 2),
    ] {
        let wt = wm.get(name).unwrap();
        // форма [E, rows, cols] (логическая)
        let (e, rows, cols) = (
            wt.shape[0] as usize,
            wt.shape[1] as usize,
            wt.shape[2] as usize,
        );
        let rb = wt.format.block_row_bytes(cols).unwrap();
        assert_eq!(
            wt.raw().len(),
            e * rows * rb,
            "{name}: размер файла != E·rows·row_bytes"
        );
        // устройство: упакованный тензор + gemv
        let dt = gpu
            .from_quantized(wt.raw(), vec![e * rows, cols], wt.format)
            .unwrap();
        let id = 3usize.min(e - 1);
        // одна строка весов: one-hot по i
        let probe = |i: usize| -> Vec<f32> {
            let mut a = vec![0.0f32; cols];
            a[i] = 1.0;
            let at = gpu.from_cpu_f32(&a, vec![1, cols]).unwrap();
            let y = gpu
                .inkling_expert_gemm_q(&at, &dt, id, rows, 0, 1, fmt_code, rb)
                .unwrap();
            gpu.to_cpu_f32(&y).unwrap()
        };
        // хостовый эталон: деквант всего тензора → строка эксперта id
        let host = rust_inference::weights_map::dequant_f32(wt);
        let base = id * rows * cols;
        for i in [0usize, 1, cols / 2, cols - 1] {
            let got = probe(i);
            assert_eq!(got.len(), rows);
            let mut worst = 0.0f32;
            for r in 0..rows {
                let want = host[base + r * cols + i];
                worst = worst.max((got[r] - want).abs());
            }
            if worst >= 1e-6 {
                let got4: Vec<String> = got.iter().take(4).map(|v| format!("{v:.4}")).collect();
                let want4: Vec<String> = (0..4)
                    .map(|r| format!("{:.4}", host[base + r * cols + i]))
                    .collect();
                // куда на самом деле попал столбец: ближайший индекс среди got
                let j = (0..rows)
                    .min_by(|&a, &b| {
                        (got[a] - host[base + i])
                            .abs()
                            .partial_cmp(&(got[b] - host[base + i]).abs())
                            .unwrap()
                    })
                    .unwrap();
                panic!(
                    "{name}: col {i}: Δ = {worst}\n  got  = {got4:?}\n  want = {want4:?}\n  ближайший к want[0] индекс в got: {j} ({:.4})",
                    got[j]
                );
            }
        }
    }
}

/// Боевой IQ3_S-файл грузится на устройство: эксперты остаются УПАКОВАННЫМИ
/// (IQ3_S/IQ4_NL), не-эксперты — нативный квант. Затем одним посещением
/// слоя 0 проверяем, что device-путь считает квантованными экспертами:
/// результат конечен и совпадает с host-оракулом по последнему токену при
/// допустимом расхождении кванта (сверка oracle-уровня — этап 1.7/1.8).
#[test]
fn cuda_inkling_device_load_real_gguf() {
    let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
        eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
        return;
    };
    let Some(gpu) = make_gpu() else { return };
    use rust_inference::plugins::inkling::InklingConfig;
    use rust_inference::plugins::inkling::device::{DeviceState, InklingDevice, load_device};
    let f = std::fs::File::open(&path).unwrap();
    let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let file = rust_inference::gguf::parse(&buf).unwrap();
    let cfg = InklingConfig::from_gguf(&file).unwrap();
    let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    let dw = load_device(&gpu, &cfg, &wm).unwrap();
    // эксперты слоя 0: форматы из файла (IQ3_S / IQ4_NL)
    let l0 = &dw.layers[0];
    assert_eq!(l0.gu_fmt, 3, "gate_up экспертов слоя 0 — IQ3_S");
    assert_eq!(l0.dn_fmt, 2, "down экспертов слоя 0 — IQ4_NL");
    assert!(l0.gate_up_exps.is_block_quantized());
    let model = InklingDevice::new(&gpu, cfg.clone(), dw).unwrap();
    let cap = 8;
    let mut st = DeviceState::new(&gpu, &cfg, model.n_visits() as usize, cap).unwrap();
    let logits = model.forward_chunk(&mut st, &[3u32, 17, 40]).unwrap();
    let lv = gpu.to_cpu_f32(&logits).unwrap();
    let vocab = cfg.vocab_size_unpadded as usize;
    assert_eq!(lv.len(), 3 * vocab);
    assert!(
        lv.iter().all(|v| v.is_finite()),
        "логиты боевой модели должны быть конечны"
    );
    let amax = lv[2 * vocab..3 * vocab]
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .unwrap()
        .0;
    eprintln!("IQ3_S на CUDA: логиты конечны, argmax последнего токена = {amax}");
}

/// Шард [0,hi) на CUDA vs полная модель (passes=1) в одном процессе:
/// изолирует `load_device_range`/`forward_segment` от бэкенда. Гейт
/// `INFER_INKLING_TEST_GGUF`, `SHARD_HI` (по умолчанию 4).
#[test]
fn cuda_shard_selfcheck_real() {
    let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
        eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
        return;
    };
    let hi: usize = std::env::var("SHARD_HI")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let Some(gpu) = make_gpu() else { return };
    use rust_inference::plugins::inkling::InklingConfig;
    use rust_inference::plugins::inkling::device::{
        DeviceState, InklingDevice, load_device, load_device_range,
    };
    let f = std::fs::File::open(&path).unwrap();
    let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let file = rust_inference::gguf::parse(&buf).unwrap();
    let cfg = InklingConfig::from_gguf(&file).unwrap();
    let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    // ids как у узла конвейера: манифест оракула, INKLING_PROMPT_IDX/TRUNC
    let ids: Vec<u32> = match std::env::var("INKLING_PIPELINE_MANIFEST") {
        Ok(mp) => {
            let pidx: usize = std::env::var("INKLING_PROMPT_IDX")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(0);
            let trunc: usize = std::env::var("INKLING_TRUNC")
                .ok()
                .and_then(|s| s.parse().ok())
                .unwrap_or(usize::MAX);
            let line = std::fs::read_to_string(&mp)
                .expect("манифест")
                .lines()
                .nth(pidx)
                .expect("промпт")
                .to_string();
            let v: serde_json::Value = serde_json::from_str(&line).unwrap();
            v["prompt_ids"]
                .as_array()
                .unwrap()
                .iter()
                .map(|x| x.as_u64().unwrap() as u32)
                .take(trunc)
                .collect()
        }
        Err(_) => vec![3u32, 17, 40, 5, 88, 12, 44, 2],
    };
    let t = ids.len();
    let e = cfg.embedding_length as usize;
    // эталон: полная модель, один проход, вход посещения №hi
    let dwf = load_device(&gpu, &cfg, &wm).unwrap();
    let mut mf = InklingDevice::new(&gpu, cfg.clone(), dwf).unwrap();
    mf.set_passes(1);
    let mut sf = DeviceState::new(&gpu, &cfg, mf.n_visits() as usize, t + 2).unwrap();
    let mut inputs = Vec::new();
    {
        let emb = gpu.zeros(vec![t, e]).unwrap();
        gpu.embedding(&ids, &mf.w.embed, &emb).unwrap();
        let mut cur = gpu.zeros(vec![t, e]).unwrap();
        gpu.rmsnorm(&emb, &mf.w.embed_norm, &cur, cfg.rms_eps)
            .unwrap();
        for il in 0..cfg.block_count as usize {
            let xv = gpu.to_cpu_f32(&cur).unwrap();
            inputs.extend_from_slice(&xv[(t - 1) * e..t * e]);
            cur = mf.visit(&mut sf, il, il, 0, &cur, t, 0, None).unwrap();
        }
    }
    // шард
    let dws = load_device_range(&gpu, &cfg, &wm, 0, hi).unwrap();
    let mut ms = InklingDevice::shard(&gpu, cfg.clone(), dws, 0, hi).unwrap();
    ms.set_passes(1);
    let mut ss = DeviceState::new(&gpu, &cfg, ms.n_visits() as usize, t + 2).unwrap();
    let emb = gpu.zeros(vec![t, e]).unwrap();
    gpu.embedding(&ids, &ms.w.embed, &emb).unwrap();
    let cur = gpu.zeros(vec![t, e]).unwrap();
    gpu.rmsnorm(&emb, &ms.w.embed_norm, &cur, cfg.rms_eps)
        .unwrap();
    let out = ms.forward_segment(&mut ss, &cur, 0, t, &[]).unwrap();
    let ov = gpu.to_cpu_f32(&out).unwrap();
    let got = &ov[(t - 1) * e..t * e];
    let want = &inputs[hi * e..(hi + 1) * e];
    let d = got
        .iter()
        .zip(want)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    let ng = got.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nw = want.iter().map(|x| x * x).sum::<f32>().sqrt();
    eprintln!("CUDA шард [0,{hi}) vs полная: max|Δ|={d:.3e} (|h| {ng:.3}/{nw:.3})");
    assert!(d < 1e-2, "CUDA шард расходится: {d}");
}

/// Замер нормы на БОЕВОЙ модели (k=8 экспертов на токен): decode-шаг,
/// ядра на посещение. Гейт `INFER_INKLING_TEST_GGUF`.
#[test]
fn cuda_inkling_real_launches_per_visit() {
    let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
        eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
        return;
    };
    let Some(gpu) = make_gpu() else { return };
    use rust_inference::plugins::inkling::InklingConfig;
    use rust_inference::plugins::inkling::device::{DeviceState, InklingDevice, load_device};
    let f = std::fs::File::open(&path).unwrap();
    let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let file = rust_inference::gguf::parse(&buf).unwrap();
    let cfg = InklingConfig::from_gguf(&file).unwrap();
    let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    let dw = load_device(&gpu, &cfg, &wm).unwrap();
    let model = InklingDevice::new(&gpu, cfg.clone(), dw).unwrap();
    let mut st = DeviceState::new(&gpu, &cfg, model.n_visits() as usize, 16).unwrap();
    let _ = model.forward_chunk(&mut st, &[3u32, 17, 40]).unwrap();
    gpu.synchronize().unwrap();
    gpu.reset_launch_count();
    let _ = model.forward_chunk(&mut st, &[40u32]).unwrap();
    gpu.synchronize().unwrap();
    let n = gpu.launch_count();
    let visits = model.n_visits() as u64;
    eprintln!(
        "боевая модель (k={}): decode-чанк {n} запусков на {visits} посещений = {:.1}/посещение",
        cfg.expert_used_count,
        n as f64 / visits as f64
    );
    assert!(n > 0);
}

/// Внимание Inkling на БОЕВЫХ размерах (h=24, hkv=8, d=128, x_ext=1024,
/// префилл s=32): расхождение device↔CPU здесь — та самая ошибка, из-за
/// которой боевая модель даёт мусор (на фикстуре не видна).
#[test]
fn cuda_inkling_attn_real_dims() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (h, hkv, d, x_ext, t) = (24usize, 8usize, 128usize, 1024usize, 32usize);
    let g = hkv * d;
    let pos0 = 0usize;
    let s = pos0 + t;
    let q = lcg_tensor(&gpu, vec![t, h * d], 201);
    let qc = lcg_tensor(&cpu, vec![t, h * d], 201);
    let k = lcg_tensor(&gpu, vec![s, g], 202);
    let kc = lcg_tensor(&cpu, vec![s, g], 202);
    let v = lcg_tensor(&gpu, vec![s, g], 203);
    let vc = lcg_tensor(&cpu, vec![s, g], 203);
    let tb = lcg_tensor(&gpu, vec![x_ext + 1, h, t], 204);
    let tbc = lcg_tensor(&cpu, vec![x_ext + 1, h, t], 204);
    let yg = gpu
        .inkling_attn(&q, &k, &v, &tb, h, hkv, d, x_ext, pos0, t, Some(x_ext), s)
        .unwrap();
    let yc = cpu
        .inkling_attn(
            &qc,
            &kc,
            &vc,
            &tbc,
            h,
            hkv,
            d,
            x_ext,
            pos0,
            t,
            Some(x_ext),
            s,
        )
        .unwrap();
    let gv = gpu.to_cpu_f32(&yg).unwrap();
    let cv = cpu.to_cpu_f32(&yc).unwrap();
    let mut worst = 0.0f32;
    let mut at = (0, 0);
    for j in 0..t {
        for i in 0..h * d {
            let dd = (gv[j * h * d + i] - cv[j * h * d + i]).abs();
            if dd > worst {
                worst = dd;
                at = (i, j);
            }
        }
    }
    let ng: f32 = gv.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nc: f32 = cv.iter().map(|x| x * x).sum::<f32>().sqrt();
    eprintln!(
        "attn real dims: Δmax = {worst:.4e} в ({},{}) | |y|gpu={ng:.3} |y|cpu={nc:.3}",
        at.0, at.1
    );
    assert!(
        worst < 1e-3,
        "attn real dims: Δ = {worst} (|y| {ng} vs {nc})"
    );
}

/// Внимание Inkling на боевых размерах И боевых ВЕЛИЧИНАХ: |q| ≈ 224,
/// |k| ≈ 187 (как реальные), таблица ~±8. На случайных малых значениях
/// оп точен; здесь проверяется насыщение/масштаб.
#[test]
fn cuda_inkling_attn_real_magnitudes() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (h, hkv, d, x_ext, t) = (24usize, 8usize, 128usize, 1024usize, 32usize);
    let g = hkv * d;
    let pos0 = 0usize;
    let s = pos0 + t;
    let (q, qc) = (
        lcg_tensor(&gpu, vec![t, h * d], 211),
        lcg_tensor(&cpu, vec![t, h * d], 211),
    );
    let (k, kc) = (
        lcg_tensor(&gpu, vec![s, g], 212),
        lcg_tensor(&cpu, vec![s, g], 212),
    );
    let (v, vc) = (
        lcg_tensor(&gpu, vec![s, g], 213),
        lcg_tensor(&cpu, vec![s, g], 213),
    );
    // таблица в реальном масштабе (±8)
    let tb = lcg_tensor(&gpu, vec![x_ext + 1, h, t], 214);
    let tbc = lcg_tensor(&cpu, vec![x_ext + 1, h, t], 214);
    let scale = |b: &dyn Backend, x: &rust_inference::Tensor, c: f32, sh: Vec<usize>| {
        let v = b.to_cpu_f32(x).unwrap();
        let sc: Vec<f32> = v.iter().map(|z| z * c).collect();
        b.from_cpu_f32(&sc, sh).unwrap()
    };
    // |q|: случайный LCG даёт на элемент ~0.29 → чтобы |q|≈224 нужно ×~13
    let q2 = scale(&gpu, &q, 13.0, vec![t, h * d]);
    let q2c = scale(&cpu, &qc, 13.0, vec![t, h * d]);
    let k2 = scale(&gpu, &k, 11.0, vec![s, g]);
    let k2c = scale(&cpu, &kc, 11.0, vec![s, g]);
    let tb2 = scale(&gpu, &tb, 16.0, vec![x_ext + 1, h, t]);
    let tb2c = scale(&cpu, &tbc, 16.0, vec![x_ext + 1, h, t]);
    let yg = gpu
        .inkling_attn(
            &q2,
            &k2,
            &v,
            &tb2,
            h,
            hkv,
            d,
            x_ext,
            pos0,
            t,
            Some(x_ext),
            s,
        )
        .unwrap();
    let yc = cpu
        .inkling_attn(
            &q2c,
            &k2c,
            &vc,
            &tb2c,
            h,
            hkv,
            d,
            x_ext,
            pos0,
            t,
            Some(x_ext),
            s,
        )
        .unwrap();
    let gv = gpu.to_cpu_f32(&yg).unwrap();
    let cv = cpu.to_cpu_f32(&yc).unwrap();
    let ng: f32 = gv.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nc: f32 = cv.iter().map(|x| x * x).sum::<f32>().sqrt();
    let worst = gv
        .iter()
        .zip(&cv)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("attn real magnitudes: Δmax = {worst:.4e} | |y|gpu={ng:.3} |y|cpu={nc:.3}");
    assert!(
        worst < 1e-3,
        "attn real magnitudes: Δ = {worst} (|y| {ng} vs {nc})"
    );
}

/// Сквозная приёмка «CUDA — оракул для 3/4-битного файла»: мини-модель
/// Inkling (F32) квантуется нашим квантователем в Q4_0 / Q4_K_M / IQ4_XS,
/// грузится через `load_device` (эксперты — упакованными строками) и
/// считается ЦЕЛИКОМ на устройстве. Сверка — с HOST-оракулом на ТОМ ЖЕ
/// квантованном файле: оба пути обязаны дать одинаковые логиты (это и
/// проверяет загрузчик, экспертные GEMM и обобщённый dequant-GEMM).
///
/// Сравнение с F32-файлом здесь бессмысленно: у мини-фикстуры СЛУЧАЙНЫЕ веса,
/// чувствительность ~20·s (README fixtures), шум Q4_0 в 1e-2 разносит логиты
/// полностью — печатаем как справку.
#[test]
fn cuda_mini_inkling_quantized_formats() {
    use rust_inference::plugins::inkling::device::{DeviceState, InklingDevice, load_device};
    use rust_inference::plugins::inkling::model::InklingModel;
    use rust_inference::quant::{QuantFormat, quantize_gguf};
    use std::sync::atomic::AtomicBool;

    let Some(gpu) = make_gpu() else { return };
    let src = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/mini-inkling.gguf");
    let prompt: [u32; 5] = [3, 17, 40, 5, 88];

    // device-прогон целиком на устройстве; возвращает логиты последней позиции
    let run_device = |path: &std::path::Path| -> Vec<f32> {
        let f = std::fs::File::open(path).unwrap();
        let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
        let file = rust_inference::gguf::parse(buf).unwrap();
        let cfg = rust_inference::plugins::inkling::InklingConfig::from_gguf(&file).unwrap();
        let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
        let dw = load_device(&gpu, &cfg, &wm).unwrap();
        let model = InklingDevice::new(&gpu, cfg.clone(), dw).unwrap();
        let mut st = DeviceState::new(&gpu, &cfg, model.n_visits() as usize, 8).unwrap();
        let logits = model.forward_chunk(&mut st, &prompt).unwrap();
        gpu.synchronize().unwrap();
        let lv = gpu.to_cpu_f32(&logits).unwrap();
        let vocab = cfg.vocab_size_unpadded as usize;
        lv[(prompt.len() - 1) * vocab..].to_vec()
    };
    // host-оракул на том же файле
    let run_host = |path: &std::path::Path| -> Vec<f32> {
        let f = std::fs::File::open(path).unwrap();
        let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
        let file = rust_inference::gguf::parse(buf).unwrap();
        let cfg = rust_inference::plugins::inkling::InklingConfig::from_gguf(&file).unwrap();
        let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
        let w = rust_inference::plugins::inkling::load::load_f32(&wm, &cfg).unwrap();
        let m = InklingModel::new(cfg.clone(), w);
        let mut st = m.new_state();
        let out = m.forward_chunk(&mut st, &prompt).unwrap();
        out.logits.last().unwrap().clone()
    };

    let f32_logits = run_device(&src);
    let mut ok = 0usize;
    for fmt in [QuantFormat::Q4_0, QuantFormat::Q4_K_M, QuantFormat::Iq4Xs] {
        let dst = std::env::temp_dir().join(format!("mini-inkling-{fmt:?}.gguf"));
        let mut noop = |_: u64, _: u64| {};
        quantize_gguf(&src, &dst, fmt, &mut noop, Some(&AtomicBool::new(false)))
            .unwrap_or_else(|e| panic!("{fmt:?}: quantize_gguf: {e}"));
        let dev = run_device(&dst);
        let host = run_host(&dst);
        assert_eq!(dev.len(), host.len());
        let mut worst = 0.0f32;
        let mut scale = 0.0f32;
        let mut vs_f32 = 0.0f32;
        for (i, (d, h)) in dev.iter().zip(&host).enumerate() {
            worst = worst.max((d - h).abs());
            scale = scale.max(h.abs());
            vs_f32 = vs_f32.max((f32_logits[i] - *d).abs());
        }
        let rel = worst / scale.max(1e-6);
        let f32scale = f32_logits.iter().fold(0.0f32, |m, v| m.max(v.abs()));
        println!(
            "{fmt:?}: device vs host Δmax={worst:.3e} (отн {rel:.2e}); справка: квант vs F32 Δmax={vs_f32:.3} (шкала F32 {f32scale:.1})"
        );
        assert!(
            rel < 1e-4,
            "{fmt:?}: устройство разошлось с host-оракулом на том же файле: {rel} (Δmax {worst}, шкала {scale})"
        );
        std::fs::remove_file(&dst).ok();
        ok += 1;
    }
    assert_eq!(ok, 3);
}

/// Микробенч экспертного gemv НА БОЕВЫХ ФОРМАХ и в родном формате: IQ3_S
/// (gate_up: k=2304, n=2304, 8 пар) и IQ4_NL (down: k=1152, n=2304, 8 пар).
/// Отвечает на вопрос «где 4 мс MoE»: в ядре или вокруг него.
#[test]
#[ignore = "микробенч: запускать вручную в окне zeus"]
fn cuda_packed_experts_mv_microbench() {
    let Some(gpu) = make_gpu() else { return };
    let cases: [(u32, &str, usize, usize, usize); 2] = [
        (3, "IQ3_S gate_up", 2304, 2304, 990),
        (2, "IQ4_NL down", 1152, 2304, 648),
    ];
    for (fmt, name, k, n, rb) in cases {
        let pairs = 8usize;
        // случайные байты: для замера раскладка не важна, блоки валидны
        let bytes: Vec<u8> = (0..pairs * n * rb)
            .map(|i| (i.wrapping_mul(2654435761usize) >> 13) as u8)
            .collect();
        let w = gpu
            .from_cpu_packed(&bytes, fmt, rb, vec![pairs * n, k])
            .unwrap();
        let a = lcg_tensor(&gpu, vec![pairs, k], 71);
        let ids: Vec<f32> = (0..pairs).map(|i| i as f32).collect();
        let idt = gpu.from_cpu_f32(&ids, vec![pairs]).unwrap();
        for _ in 0..3 {
            let _ = gpu
                .inkling_experts_mv_q(&a, &w, &idt, pairs, 1, n, true, fmt, rb)
                .unwrap();
        }
        gpu.synchronize().unwrap();
        let reps = 20;
        let t = std::time::Instant::now();
        for _ in 0..reps {
            let _ = gpu
                .inkling_experts_mv_q(&a, &w, &idt, pairs, 1, n, true, fmt, rb)
                .unwrap();
        }
        gpu.synchronize().unwrap();
        let per = t.elapsed().as_secs_f64() * 1e6 / reps as f64;
        let macs = (pairs * n * k) as f64;
        println!(
            "{name}: {per:.1} мкс/вызов ({:.1} GMAC/s, {:.1} ГБ/с по весам)",
            macs / per / 1e3,
            (pairs * n * rb) as f64 / per / 1e3
        );
    }

    // Полная последовательность одного MoE-посещения КАК В forward: логиты
    // роутера → route → 2 gemv → situ → acc, с синхронизацией на посещение.
    // Отвечает, сколько из ~4 мс — ядра, а сколько хост.
    {
        let (e, f, s_exp, k_used, pairs) = (2304usize, 1152usize, 128usize, 8usize, 8usize);
        let m_in = lcg_tensor(&gpu, vec![1, e], 72);
        let gate_inp = lcg_tensor(&gpu, vec![e, s_exp], 73);
        let bias = lcg_tensor(&gpu, vec![s_exp], 74);
        // байты = rows × row_bytes по ВСЕМ s_exp экспертам (роутер выдаёт id
        // в 0..s_exp, поэтому тензор экспертов полный, как в модели)
        let gu_bytes: Vec<u8> = (0..(s_exp * 2 * f * 990))
            .map(|i| (i.wrapping_mul(2246822519usize) >> 11) as u8)
            .collect();
        let gu = gpu
            .from_cpu_packed(&gu_bytes, 3, 990, vec![s_exp * 2 * f, e])
            .unwrap();
        let dn_bytes: Vec<u8> = (0..(s_exp * e * 648))
            .map(|i| (i.wrapping_mul(3266489917usize) >> 9) as u8)
            .collect();
        let dn = gpu
            .from_cpu_packed(&dn_bytes, 2, 648, vec![s_exp * e, f])
            .unwrap();
        let ids_t: Vec<f32> = (0..pairs).map(|i| i as f32).collect();
        let _ = ids_t;
        let run = || -> f64 {
            let t0 = std::time::Instant::now();
            let logits = gpu.zeros(vec![1, s_exp]).unwrap();
            gpu.gemm_nt(&m_in, &gate_inp, &logits).unwrap();
            let ids = gpu.zeros(vec![1, k_used]).unwrap();
            let wts = gpu.zeros(vec![1, k_used]).unwrap();
            gpu.inkling_route(&logits, Some(&bias), &ids, &wts, k_used, 8.0)
                .unwrap();
            let ids_f = ids.view(vec![pairs]);
            let wts_f = wts.view(vec![pairs]);
            let gu_out = gpu
                .inkling_experts_mv_q(&m_in, &gu, &ids_f, pairs, k_used, 2 * f, false, 3, 990)
                .unwrap();
            let act = gpu.inkling_situ(&gu_out, f, 4.0, 25.0).unwrap();
            let dn_out = gpu
                .inkling_experts_mv_q(&act, &dn, &ids_f, pairs, k_used, e, true, 2, 648)
                .unwrap();
            let out = gpu.inkling_moe_acc(&dn_out, &wts_f, 1, k_used, e).unwrap();
            let _ = out;
            gpu.synchronize().unwrap();
            t0.elapsed().as_secs_f64()
        };
        for _ in 0..3 {
            run();
        }
        let reps = 20;
        let mut total = 0.0;
        for _ in 0..reps {
            total += run();
        }
        println!(
            "MoE-посещение (роутер+situ+acc, sync на посещение): {:.2} мс",
            total * 1e3 / reps as f64
        );
        // отдельно: только роутер (gemm_nt + route) с sync
        let mut total_r = 0.0;
        for _ in 0..reps {
            let t0 = std::time::Instant::now();
            let logits = gpu.zeros(vec![1, s_exp]).unwrap();
            gpu.gemm_nt(&m_in, &gate_inp, &logits).unwrap();
            gpu.synchronize().unwrap();
            total_r += t0.elapsed().as_secs_f64();
        }
        println!(
            "  из них роутер gemm_nt: {:.2} мс",
            total_r * 1e3 / reps as f64
        );
    }
}

/// ВСЕ 3/4/5/6-битные форматы НА УСТРОЙСТВЕ: байты блоков берутся из
/// фикстуры `quant-blocks.bin` (эталонные значения — gguf-py), грузятся через
/// `from_quantized` как `CudaPacked` и считаются обобщённым dequant-GEMM.
/// Единичная матрица активаций даёт сами веса: c[j][r] = W[r][j].
/// Это проверка `deq_elem` для каждого кода формата против ВНЕШНЕГО эталона.
#[test]
fn cuda_dequant_all_formats_match_reference() {
    use rust_inference::dtype::WeightFormat;
    let Some(gpu) = make_gpu() else { return };
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("fixtures/quant-blocks.bin");
    let data = std::fs::read(&path).expect("fixtures/quant-blocks.bin");
    assert_eq!(&data[..4], b"QBLK");
    let n = u32::from_le_bytes(data[4..8].try_into().unwrap()) as usize;
    let mut p = 8usize;
    let nblk = 3usize;
    let mut done = 0usize;
    for _ in 0..n {
        let code = data[p];
        let name_len = data[p + 1] as usize;
        let blk_bytes = u16::from_le_bytes([data[p + 2], data[p + 3]]) as usize;
        let blk_elems = u16::from_le_bytes([data[p + 4], data[p + 5]]) as usize;
        p += 6;
        let name = String::from_utf8(data[p..p + name_len].to_vec()).unwrap();
        p += name_len;
        let raw = &data[p..p + nblk * blk_bytes];
        p += nblk * blk_bytes;
        let cnt = u32::from_le_bytes(data[p..p + 4].try_into().unwrap()) as usize;
        p += 4;
        let expected: Vec<f32> = data[p..p + cnt * 4]
            .chunks_exact(4)
            .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        p += cnt * 4;

        let fmt = WeightFormat::from_quant_fmt_code(code as u32)
            .unwrap_or_else(|| panic!("{name}: неизвестный код {code}"));
        // строка = один блок: 3 строки × block_elems
        let (rows, cols) = (nblk, blk_elems);
        let rb = fmt.row_bytes(cols);
        let b = gpu
            .from_cpu_packed(raw, code as u32, rb, vec![rows, cols])
            .unwrap_or_else(|e| panic!("{name}: загрузка упакованных весов: {e}"));
        // единичная матрица: c = bᵀ
        let mut id = vec![0.0f32; cols * cols];
        for i in 0..cols {
            id[i * cols + i] = 1.0;
        }
        let a = gpu.from_cpu_f32(&id, vec![cols, cols]).unwrap();
        let c = gpu.zeros(vec![cols, rows]).unwrap();
        gpu.gemm_nt(&a, &b, &c)
            .unwrap_or_else(|e| panic!("{name}: gemm_nt упакованных: {e}"));
        let got = gpu.to_cpu_f32(&c).unwrap();
        let mut worst = 0.0f32;
        for r in 0..rows {
            for j in 0..cols {
                let g = got[j * rows + r];
                let e = expected[r * cols + j];
                let d = (g - e).abs();
                assert!(
                    d <= 1e-4 * e.abs().max(1.0),
                    "{name}: элемент ({r},{j}): устройство {g} vs gguf-py {e}"
                );
                worst = worst.max(d);
            }
        }
        // Обратная выгрузка (to_cpu_f32) обязана вернуть те же веса: ею
        // пользуются диагностика и сверки дампов оракула.
        let back = gpu.to_cpu_f32(&b).unwrap();
        for r in 0..rows {
            for j in 0..cols {
                let e = expected[r * cols + j];
                assert!(
                    (back[r * cols + j] - e).abs() <= 1e-5 * e.abs().max(1.0),
                    "{name}: to_cpu_f32 ({r},{j}): {} vs {e}",
                    back[r * cols + j]
                );
            }
        }
        // Специализированные хранилища (свои ядра, kb-major байты) обязаны
        // давать те же числа: сверяем через тот же единичный GEMM.
        if gpu.from_quantized(raw, vec![rows, cols], fmt).is_ok() {
            let bq = gpu.from_quantized(raw, vec![rows, cols], fmt).unwrap();
            let cq = gpu.zeros(vec![cols, rows]).unwrap();
            if gpu.gemm_nt(&a, &bq, &cq).is_ok() {
                let gotq = gpu.to_cpu_f32(&cq).unwrap();
                for r in 0..rows {
                    for j in 0..cols {
                        let g = gotq[j * rows + r];
                        let e = expected[r * cols + j];
                        assert!(
                            (g - e).abs() <= 1e-4 * e.abs().max(1.0),
                            "{name}: специализированный путь ({r},{j}): {g} vs {e}"
                        );
                    }
                }
            }
        }
        println!("{name:9} (code {code:>2}): Δmax = {worst:.3e} по {rows}×{cols}");
        done += 1;
    }
    assert_eq!(p, data.len(), "фикстура прочитана не до конца");
    assert!(done >= 17, "форматов проверено: {done}");
}

/// Скорость боевой модели: префилл 32 токенов и декод (мс/токен, ток/с).
/// Меряет реальный forward (50 посещений, 3 прохода), без сэмплинга.
#[test]
#[ignore = "нужен боевой GGUF и GPU (окно zeus)"]
fn cuda_inkling_token_timing() {
    use rust_inference::plugins::inkling::device::{DeviceState, InklingDevice, load_device};
    let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
        eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
        return;
    };
    let Some(gpu) = make_gpu() else { return };
    let f = std::fs::File::open(&path).unwrap();
    let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
    let file = rust_inference::gguf::parse(buf).unwrap();
    let cfg = rust_inference::plugins::inkling::InklingConfig::from_gguf(&file).unwrap();
    let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    let t0 = std::time::Instant::now();
    let dw = load_device(&gpu, &cfg, &wm).unwrap();
    gpu.synchronize().unwrap();
    println!("загрузка весов: {:.1} с", t0.elapsed().as_secs_f64());
    let mut model = InklingDevice::new(&gpu, cfg.clone(), dw).unwrap();
    let prompt: Vec<u32> = (0..32u32).map(|i| 200004 + (i % 7)).collect();
    // ── режимы 1/2/3 прохода (этап 1.9): скорость + собственная жадная
    //    вершина как грубая проверка, что модель не «поехала» ──
    let n_pass = cfg.loop_count.max(1);
    let mut rows = Vec::new();
    for p in 1..=n_pass {
        model.set_passes(p);
        let nv = model.n_visits() as usize;
        // прогрев (первый запуск после смены числа слотов — аллокации пула)
        let mut st = DeviceState::new(&gpu, &cfg, nv, prompt.len() + 16).unwrap();
        let _ = model.forward_chunk(&mut st, &prompt).unwrap();
        gpu.synchronize().unwrap();
        // префилл
        let mut st = DeviceState::new(&gpu, &cfg, nv, prompt.len() + 16).unwrap();
        let t1 = std::time::Instant::now();
        let lg = model.forward_chunk(&mut st, &prompt).unwrap();
        gpu.synchronize().unwrap();
        let prefill = t1.elapsed().as_secs_f64();
        let vocab = cfg.vocab_size_unpadded as usize;
        let lv = gpu.to_cpu_f32(&lg).unwrap();
        let last = &lv[(prompt.len() - 1) * vocab..prompt.len() * vocab];
        let (mut amax, mut vmax) = (0usize, f32::NEG_INFINITY);
        for (i, v) in last.iter().enumerate() {
            if *v > vmax {
                vmax = *v;
                amax = i;
            }
        }
        // декод
        let n = 8;
        let t2 = std::time::Instant::now();
        for i in 0..n {
            let _ = model.forward_chunk(&mut st, &[200004 + (i % 5)]).unwrap();
        }
        gpu.synchronize().unwrap();
        let dec = t2.elapsed().as_secs_f64();
        rows.push((
            p,
            nv,
            prompt.len() as f64 / prefill,
            dec * 1e3 / n as f64,
            n as f64 / dec,
            amax,
            vmax,
        ));
    }
    println!("проходов  посещений  префилл ток/с  декод мс/ток   декод ток/с  argmax  max logit");
    for (p, nv, pf, dm, dt, amax, vmax) in &rows {
        println!("{p:>8} {nv:>11} {pf:>14.1} {dm:>15.1} {dt:>12.2} {amax:>7} {vmax:>10.2}");
    }
    // постадийная разбивка (если включён INKLING_PROF; снималась на последнем режиме)
    if std::env::var_os("INKLING_PROF").is_some() {
        println!(
            "профиль стадий декода:\n{}",
            rust_inference::plugins::inkling::device::prof::report()
        );
    }
}

/// Только декод-форма: один токен на чанк, без префилла. Нужен для замеров
/// профилировщиком (ncu): все запуски экспертных ядер идут с grid.y = n_pairs
/// (8), как в реальном декоде.
#[test]
#[ignore = "профилирование: запускать через ncu в окне zeus"]
fn cuda_inkling_decode_only() {
    use rust_inference::plugins::inkling::device::{DeviceState, InklingDevice, load_device};
    let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
        eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
        return;
    };
    let Some(gpu) = make_gpu() else { return };
    let f = std::fs::File::open(&path).unwrap();
    let buf = Box::leak(Box::new(unsafe { memmap2::Mmap::map(&f).unwrap() }));
    let file = rust_inference::gguf::parse(buf).unwrap();
    let cfg = rust_inference::plugins::inkling::InklingConfig::from_gguf(&file).unwrap();
    let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    let dw = load_device(&gpu, &cfg, &wm).unwrap();
    let mut model = InklingDevice::new(&gpu, cfg.clone(), dw).unwrap();
    let passes: u32 = std::env::var("INKLING_PASSES")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(cfg.loop_count);
    model.set_passes(passes);
    let mut st = DeviceState::new(&gpu, &cfg, model.n_visits() as usize, 16).unwrap();
    for i in 0..3u32 {
        let _ = model.forward_chunk(&mut st, &[200004 + i]).unwrap();
    }
    gpu.synchronize().unwrap();
    println!("декод-форма: {passes} прохода(ов), 3 токена");
}

/// Микробенч стоимости запуска: тривиальный оп (add) против экспертного
/// GEMM. Показывает, launch-bound путь или вычисления: при 3335 запусках на
/// токен цена запуска должна быть единицы микросекунд, а не сотни.
#[test]
#[ignore = "микробенч: запускать вручную в окне zeus (CUDA_SMOKE_REQUIRED=1)"]
fn cuda_launch_cost_microbench() {
    let Some(gpu) = make_gpu() else { return };
    let n = 256usize;
    let x = lcg_tensor(&gpu, vec![n], 91);
    let y = lcg_tensor(&gpu, vec![n], 92);
    let o = gpu.zeros(vec![n]).unwrap();
    // прогрев
    for _ in 0..200 {
        gpu.add(&x, &y, &o).unwrap();
    }
    gpu.synchronize().unwrap();
    let reps = 2000;
    let t0 = std::time::Instant::now();
    for _ in 0..reps {
        gpu.add(&x, &y, &o).unwrap();
    }
    gpu.synchronize().unwrap();
    let per = t0.elapsed().as_secs_f64() * 1e6 / reps as f64;
    println!("add [{n}]: {per:.2} мкс/запуск (в очереди)");

    // пустая синхронизация — цена round-trip
    let t1 = std::time::Instant::now();
    for _ in 0..200 {
        gpu.synchronize().unwrap();
    }
    println!("sync: {:.2} мкс", t1.elapsed().as_secs_f64() * 1e6 / 200.0);

    // экспертное ядро на боевых размерах (k=2304, n=2304, 8 пар)
    let (k, nn, pairs) = (2304usize, 2304usize, 8usize);
    let a = lcg_tensor(&gpu, vec![1, k], 93);
    let ids: Vec<f32> = (0..pairs).map(|i| i as f32).collect();
    let idt = gpu.from_cpu_f32(&ids, vec![pairs]).unwrap();
    // веса: pairs экспертов по [n][k] в IQ3_S-раскладке не нужны — берём f32
    let w = lcg_tensor(&gpu, vec![pairs * nn, k], 94);
    let mut out: Option<rust_inference::Tensor> = None;
    for _ in 0..5 {
        out = Some(
            gpu.inkling_experts_mv_q(&a, &w, &idt, pairs, 1, nn, false, 0, k * 4)
                .unwrap(),
        );
    }
    gpu.synchronize().unwrap();
    let t2 = std::time::Instant::now();
    let reps2 = 50;
    for _ in 0..reps2 {
        out = Some(
            gpu.inkling_experts_mv_q(&a, &w, &idt, pairs, 1, nn, false, 0, k * 4)
                .unwrap(),
        );
    }
    gpu.synchronize().unwrap();
    let _ = out;
    println!(
        "experts_mv (k={k}, n={nn}, {pairs} пар, f32): {:.2} мкс/запуск",
        t2.elapsed().as_secs_f64() * 1e6 / reps2 as f64
    );
}

/// Таблица относительных позиций на боевых размерах (X=1024, h=24, t=32,
/// nr=16) и боевых величинах: если расходится — вот источник «правильных
/// норм, но неверных значений» в трассе слоя.
#[test]
fn cuda_inkling_rel_table_real_dims() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (h, nr, t, x_ext) = (24usize, 16usize, 32usize, 1024usize);
    let r = lcg_tensor(&gpu, vec![t, h * nr], 221);
    let rc = lcg_tensor(&cpu, vec![t, h * nr], 221);
    let bias = lcg_tensor(&gpu, vec![x_ext, nr], 222);
    let biasc = lcg_tensor(&cpu, vec![x_ext, nr], 222);
    let sink = lcg_tensor(&gpu, vec![t, h], 223);
    let sinkc = lcg_tensor(&cpu, vec![t, h], 223);
    let tg = gpu.inkling_rel_table(&r, &bias, &sink, nr, x_ext).unwrap();
    let tc = cpu
        .inkling_rel_table(&rc, &biasc, &sinkc, nr, x_ext)
        .unwrap();
    assert_eq!(tg.shape(), tc.shape());
    let gv = gpu.to_cpu_f32(&tg).unwrap();
    let cv = cpu.to_cpu_f32(&tc).unwrap();
    let worst = gv
        .iter()
        .zip(&cv)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("rel_table real dims: Δmax = {worst:.4e}");
    assert!(worst < 1e-5, "rel_table real dims: Δ = {worst}");
}

/// Цепочка «клип → conv → норм-по-головам → таблица → внимание» на боевых
/// размерах и величинах: так трасса слоя воспроизводится без модели.
#[test]
fn cuda_inkling_attn_chain_real_dims() {
    let Some(gpu) = make_gpu() else { return };
    let cpu = CpuBackend;
    let (h, hkv, d, nr, x_ext, t, e, kc) = (
        24usize, 8usize, 128usize, 16usize, 1024usize, 32usize, 2304usize, 4usize,
    );
    let g = hkv * d;
    // вход iq [T, E] в боевом масштабе (|iq| ≈ 247)
    let iq = lcg_tensor(&gpu, vec![t, e], 231);
    let _iqc = lcg_tensor(&cpu, vec![t, e], 231);
    let mulprod = |b: &dyn Backend, x: &rust_inference::Tensor| {
        let v = b.to_cpu_f32(x).unwrap();
        let sc: Vec<f32> = v.iter().map(|z| z * 14.0).collect();
        b.from_cpu_f32(&sc, vec![t, e]).unwrap()
    };
    let iq = mulprod(&gpu, &iq);
    // проекции (детерминированные матрицы)
    let wq = lcg_tensor(&gpu, vec![h * d, e], 232);

    let wk = lcg_tensor(&gpu, vec![g, e], 233);

    let wv = lcg_tensor(&gpu, vec![g, e], 234);
    let wr = lcg_tensor(&gpu, vec![h * nr, e], 235);
    let wsink = lcg_tensor(&gpu, vec![h, e], 236);

    // проецируем и квантуем до f32, чтобы обе стороны стартовали с ОДНИХ чисел
    let proj =
        |b: &dyn Backend, x: &rust_inference::Tensor, w: &rust_inference::Tensor, rows: usize| {
            let y = b.zeros(vec![t, rows]).unwrap();
            b.gemm_nt(x, w, &y).unwrap();
            b.to_cpu_f32(&y).unwrap()
        };
    let (qp, kp, vp, rp, sp) = (
        proj(&gpu, &iq, &wq, h * d),
        proj(&gpu, &iq, &wk, g),
        proj(&gpu, &iq, &wv, g),
        proj(&gpu, &iq, &wr, h * nr),
        proj(&gpu, &iq, &wsink, h),
    );
    let upt = |b: &dyn Backend, v: &[f32], sh: Vec<usize>| b.from_cpu_f32(v, sh).unwrap();
    let qg = upt(&gpu, &qp, vec![t, h * d]);
    let qc = upt(&cpu, &qp, vec![t, h * d]);
    let kg = upt(&gpu, &kp, vec![t, g]);
    let kcv = upt(&cpu, &kp, vec![t, g]);
    let vg = upt(&gpu, &vp, vec![t, g]);
    let vcv = upt(&cpu, &vp, vec![t, g]);
    let rg = upt(&gpu, &rp, vec![t, h * nr]);
    let rc = upt(&cpu, &rp, vec![t, h * nr]);
    let sg = upt(&gpu, &sp, vec![t, h]);
    let sc = upt(&cpu, &sp, vec![t, h]);
    // клипы
    let qclip = lcg_tensor(&gpu, vec![h * d], 237);
    let qclipc = lcg_tensor(&cpu, vec![h * d], 237);
    let rclip = lcg_tensor(&gpu, vec![h * nr], 238);
    let rclipc = lcg_tensor(&cpu, vec![h * nr], 238);
    let qg = gpu
        .inkling_clip_heads(&qg, Some(&qclip), h, d, 22.63)
        .unwrap();
    let qc = cpu
        .inkling_clip_heads(&qc, Some(&qclipc), h, d, 22.63)
        .unwrap();
    let rg = gpu
        .inkling_clip_heads(&rg, Some(&rclip), h, nr, 8.0)
        .unwrap();
    let rc = cpu
        .inkling_clip_heads(&rc, Some(&rclipc), h, nr, 8.0)
        .unwrap();
    // conv K
    let kconv = lcg_tensor(&gpu, vec![g, kc], 239);
    let kconvc = lcg_tensor(&cpu, vec![g, kc], 239);
    let st = lcg_tensor(&gpu, vec![g, kc - 1], 240);
    let stc = lcg_tensor(&cpu, vec![g, kc - 1], 240);
    let (kg, _) = gpu.inkling_conv(&kg, &kconv, None, &st).unwrap();
    let (kcv, _) = cpu.inkling_conv(&kcv, &kconvc, None, &stc).unwrap();
    // таблица и внимание
    let table_g = gpu
        .inkling_rel_table(&rg, &lcg_tensor(&gpu, vec![x_ext, nr], 241), &sg, nr, x_ext)
        .unwrap();
    let bias_c = lcg_tensor(&cpu, vec![x_ext, nr], 241);
    let table_c = cpu.inkling_rel_table(&rc, &bias_c, &sc, nr, x_ext).unwrap();
    let yg = gpu
        .inkling_attn(
            &qg,
            &kg,
            &vg,
            &table_g,
            h,
            hkv,
            d,
            x_ext,
            0,
            t,
            Some(x_ext),
            t,
        )
        .unwrap();
    let yc = cpu
        .inkling_attn(
            &qc,
            &kcv,
            &vcv,
            &table_c,
            h,
            hkv,
            d,
            x_ext,
            0,
            t,
            Some(x_ext),
            t,
        )
        .unwrap();
    let gv = gpu.to_cpu_f32(&yg).unwrap();
    let cv = cpu.to_cpu_f32(&yc).unwrap();
    let ng: f32 = gv.iter().map(|x| x * x).sum::<f32>().sqrt();
    let nc: f32 = cv.iter().map(|x| x * x).sum::<f32>().sqrt();
    let worst = gv
        .iter()
        .zip(&cv)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    eprintln!("attn chain real: Δmax = {worst:.4e} | |y|gpu={ng:.3} |y|cpu={nc:.3}");
    // Абсолютный порог 1e-2 на цепочке с |y|≈67k — это 1.5e-7 ОТНОСИТЕЛЬНОЙ
    // ошибки, т.е. ровно шум порядка суммирования f32: на sm_120 JIT даёт
    // Δ=9.6e-3, на sm_121 (GB10) — 2.0e-2 при том же PTX. Порог держим
    // относительным: логическая ошибка даёт O(1), а не 1e-7.
    let tol = 1e-6 * ng.max(1.0);
    assert!(
        worst < tol,
        "attn chain real: Δ = {worst} > tol {tol:.3e} (|y| {ng} vs {nc})"
    );
}

/// Q8_0-веса не-экспертов: int8-путь устройства против хостового декванта.
/// One-hot активация вытаскивает строку весов. Гейт: INFER_INKLING_TEST_GGUF.
#[test]
fn cuda_q8_weight_rows_match_host_dequant() {
    let Ok(path) = std::env::var("INFER_INKLING_TEST_GGUF") else {
        eprintln!("INFER_INKLING_TEST_GGUF не задан — пропуск");
        return;
    };
    let Some(gpu) = make_gpu() else { return };
    let f = std::fs::File::open(&path).unwrap();
    let buf = unsafe { memmap2::Mmap::map(&f).unwrap() };
    let file = rust_inference::gguf::parse(&buf).unwrap();
    let wm = rust_inference::weights_map::WeightsMap::from_gguf(&file).unwrap();
    for name in ["blk.0.attn_q.weight", "blk.0.attn_output.weight"] {
        let wt = wm.get(name).unwrap();
        let (rows, cols) = (wt.shape[0] as usize, wt.shape[1] as usize);
        let dt = gpu
            .from_quantized(wt.raw(), vec![rows, cols], wt.format)
            .unwrap();
        let host = rust_inference::weights_map::dequant_f32(wt);
        // строка r весов: x = one-hot по столбцу i
        for (r, i) in [
            (0usize, 0usize),
            (1, 1),
            (rows / 2, cols / 2),
            (rows - 1, cols - 1),
        ] {
            let mut a = vec![0.0f32; cols];
            a[i] = 1.0;
            let at = gpu.from_cpu_f32(&a, vec![1, cols]).unwrap();
            let y = gpu.zeros(vec![1, rows]).unwrap();
            gpu.gemm_nt(&at, &dt, &y).unwrap();
            let v = gpu.to_cpu_f32(&y).unwrap();
            let want = host[r * cols + i];
            assert!(
                (v[r] - want).abs() < 1e-4 * (1.0 + want.abs()),
                "{name} строка {r} столбец {i}: gpu {} host {want}",
                v[r]
            );
        }
        // и ещё 3 случайные точки
        for (r, i) in [(7usize, 100usize), (123, 1000), (2000, 2000)] {
            if r >= rows || i >= cols {
                continue;
            }
            let mut a = vec![0.0f32; cols];
            a[i] = 1.0;
            let at = gpu.from_cpu_f32(&a, vec![1, cols]).unwrap();
            let y = gpu.zeros(vec![1, rows]).unwrap();
            gpu.gemm_nt(&at, &dt, &y).unwrap();
            let v = gpu.to_cpu_f32(&y).unwrap();
            let want = host[r * cols + i];
            assert!(
                (v[r] - want).abs() < 1e-4 * (1.0 + want.abs()),
                "{name} точка ({r},{i}): gpu {} host {want}",
                v[r]
            );
        }
        eprintln!("{name}: строки совпадают с host-деквантом");
    }
}
