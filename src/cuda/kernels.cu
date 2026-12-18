#include <cuda_bf16.h>
#include <cuda_fp4.h>
// CUDA kernels for the rust-inference CudaBackend (Phase 3).
//
// Compiled to PTX at build time (build.rs, nvcc -arch=compute_86) — one PTX
// binary JITs onto sm_86 (RTX 3090), sm_89 (RTX 4090) and sm_120 (RTX 5090).
// The committed `kernels.ptx` is the source of truth for CI/other hosts.
//
// Determinism: reductions iterate in ascending index order (fixed order —
// the same convention as the CPU reference backend).
//
// NOTE: these are the FIRST-ITERATION kernels (correctness over speed). The
// memory-bound tuning (tiled GEMM, vectorized loads, fused ops, MMA) is the
// Phase 7 work; the op surface is what matters now.

// Ядра разложены по доменам: порядок включения = порядок исходного
// файла, поэтому видимость device-хелперов сохраняется (один TU, один
// PTX). Новые ядра — в файл своего домена, не сюда.
#include "kernels/01_elementwise.cu.inc"
#include "kernels/02_norm_kv.cu.inc"
#include "kernels/03_softmax_slices.cu.inc"
#include "kernels/04_rope.cu.inc"
#include "kernels/05_vecops.cu.inc"
#include "kernels/06_kv_embedding.cu.inc"
#include "kernels/07_conv.cu.inc"
#include "kernels/08_attn.cu.inc"
#include "kernels/09_mhsa_rel.cu.inc"
#include "kernels/10_quant_gemm.cu.inc"
#include "kernels/11_im2col.cu.inc"
#include "kernels/12_tts_topk.cu.inc"
#include "kernels/13_copy.cu.inc"
#include "kernels/14_gdn.cu.inc"
#include "kernels/14b_gdn_chunk.cu.inc"
#include "kernels/15_inkling.cu.inc"
#include "kernels/16_quant_common.cu.inc"
#include "kernels/17_nvfp4_moe.cu.inc"
#include "kernels/18_nvfp4_gemm.cu.inc"
#include "kernels/19_hc.cu.inc"
#include "kernels/19c_hc_upmix_fromx.cu.inc"
#include "kernels/19b_hc_inject.cu.inc"
#include "kernels/20_qsa.cu.inc"
#include "kernels/21_moe_grouped.cu.inc"
#include "kernels/22_argmax.cu.inc"
#include "kernels/23_topk.cu.inc"
#include "kernels/24_q8rows.cu.inc"
#include "kernels/25_nvfp4_rows.cu.inc"
#include "kernels/26_i8row.cu.inc"
#include "kernels/27_moe_lt.cu.inc"
#include "kernels/28_ple.cu.inc"

#include "kernels/29_fp4_dense.cu.inc"
#include "kernels/30_attn_flash.cu.inc"
#include "kernels/31_moe_fp4_mma.cu.inc"
#include "kernels/31b_moe_fp4_gateup.cu.inc"
