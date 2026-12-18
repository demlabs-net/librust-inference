//! Build script: compiles the CUDA kernels to one PTX per GPU target our
//! fleet runs — SM120 (RTX 5090 on zeus/atlant) and SM121 (GB10/DGX Spark) —
//! plus the legacy compute_86 PTX kept as the no-toolkit fallback.
//!
//! The runtime picks the file that matches the device's compute capability
//! (`CudaBackend::new`). A compute_86 PTX also JITs onto newer GPUs, so a host
//! without nvcc still starts; it just misses arch-specific kernels.
//!
//! Policy: the committed `src/cuda/kernels.ptx` is the source of truth for CI
//! and hosts without the CUDA toolkit; when nvcc is available every target is
//! regenerated. The sm_120 CUBIN and the mma.sync tensor-core kernels were
//! removed (2026-08-25) after the investigation: the ptxas miscompiled the
//! mma.sync fragment loads on sm_120 (out-of-bounds shared reads), the wmma
//! API is gone from CUDA 13, and tcgen05 is datacenter-only (sm_100a) — the
//! f32-accumulating tiled kernels are the production path.

use std::path::{Path, PathBuf};
use std::process::Command;

/// (nvcc arch, output file name). `kernels_sm86.ptx` keeps the historical
/// name the fallback always had; the two Blackwell targets are new.
const TARGETS: &[(&str, &str)] = &[
    ("compute_86", "kernels_sm86.ptx"),
    // Архитектурно-специфичные цели: блочно-масштабируемые FP4 MMA
    // (mxf4nvf4.block_scale) требуют sm_120a/sm_121a.
    ("compute_120a", "kernels_sm120.ptx"),
    ("compute_121a", "kernels_sm121.ptx"),
];

fn compile(nvcc: &str, arch: &str, kernels: &Path, out: &Path) -> bool {
    // Вывод nvcc не выбрасываем: молчаливый откат на committed PTX иначе
    // маскирует сломанные ядра (тесты идут на СТАРОМ PTX и «зеленеют»).
    match Command::new(nvcc)
        .args(["-arch", arch, "-ptx", "-o"])
        .arg(out)
        .arg(kernels)
        .output()
    {
        Ok(o) if o.status.success() => true,
        Ok(o) => {
            let err = String::from_utf8_lossy(&o.stderr);
            for line in err.lines().filter(|l| l.contains("error")).take(10) {
                println!("cargo:warning=nvcc {arch}: {line}");
            }
            false
        }
        Err(e) => {
            println!("cargo:warning=nvcc не запускается: {e}");
            false
        }
    }
}

fn main() {
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").expect("OUT_DIR"));
    let kernels_cu = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/cuda/kernels.cu");
    let committed_ptx = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/cuda/kernels.ptx");

    println!("cargo:rerun-if-changed=src/cuda/kernels.cu");
    // Ядра разложены по доменам (src/cuda/kernels/*.cu.inc) и включаются
    // мастером как один TU: правка любого домена обязана пересобирать PTX.
    println!("cargo:rerun-if-changed=src/cuda/kernels");
    // Cargo отслеживает mtime КАТАЛОГА (меняется только при add/remove), а не
    // содержимое вложенных .cu.inc; без явного списка правка ядер не
    // пересобирала PTX и тесты/инферд шли на старом бинаре.
    if let Ok(rd) = std::fs::read_dir(
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src/cuda/kernels"),
    ) {
        for e in rd.flatten() {
            println!("cargo:rerun-if-changed={}", e.path().display());
        }
    }
    println!("cargo:rerun-if-changed=src/cuda/kernels.ptx");
    println!("cargo:rerun-if-env-changed=NVCC");

    let nvcc = std::env::var("NVCC").unwrap_or_else(|_| "nvcc".into());
    for (arch, name) in TARGETS {
        let target_ptx = out_dir.join(name);
        if !compile(&nvcc, arch, &kernels_cu, &target_ptx) {
            // Fallback: the committed PTX is the source of truth. compute_86
            // JITs upward, so a toolkit-less host still runs on any GPU.
            println!("cargo:warning=nvcc {arch} unavailable — using committed kernels.ptx");
            std::fs::copy(&committed_ptx, &target_ptx)
                .expect("committed kernels.ptx missing — run: nvcc -arch=compute_86 -ptx -o src/cuda/kernels.ptx src/cuda/kernels.cu");
        }
    }
}
