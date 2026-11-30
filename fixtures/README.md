# mini-inkling fixtures

Reference data for validating an Inkling-2 (`inkling2_loop`) implementation on CPU, without a GPU.

| file | content |
|---|---|
| `mini-inkling.gguf` | tiny random all-F32 `inkling2_loop` model, GGUF v3, 170 tensors, 541 296 parameters, 2 179 744 bytes |
| `mini-inkling.golden.npz` | golden vectors of the float64 reference for loop passes = 1, 2, 3, 84 528 bytes |
| `mini-inkling.golden.bin` | тот же golden в бинарном виде для тестов (`scripts/inkling_golden_to_bin.py`) |
| `iq3s-blocks.bin` | три РЕАЛЬНЫХ IQ3_S-блока из боевой модели + эталонный деквант `gguf-py` (`quants.dequantize`); тест `iq3_s_matches_reference_dequant` ловит ошибки раскладки блока (группа/половина/пара/элемент) |
| `quant-blocks.bin` | 17 форматов (Q8_0, IQ4_NL, IQ3_S, Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q3_K, IQ4_XS, MXFP4, NVFP4, IQ3_XXS, Q5_0, Q5_1, F16, BF16) — по 3 блока случайных байт с конечными d/dmin и эталонный деквант `gguf-py`. Тесты: `quant_blocks_match_gguf_py_reference` (host) и `cuda_dequant_all_formats_match_reference` (устройство, через `from_cpu_packed` + единичный GEMM) |

`mini-*` генерируются `scripts/gen_mini_inkling.py` и `scripts/inkling_ref.py` (независимый
NumPy-эталон forward; конвенции и отличия — в его docstring). `quant-blocks.bin` — однократно
снятый эталон `gguf-py` (`quants.dequantize`) на случайных блоках: внешняя правда для раскладок,
которую наши host и CUDA обязаны воспроизводить побитово.

## Regenerate

From the repository root (needs Python 3 and NumPy only):

```sh
python3 scripts/gen_mini_inkling.py
python3 scripts/inkling_ref.py --golden librust-inference/fixtures/mini-inkling.gguf \
    --out librust-inference/fixtures/mini-inkling.golden.npz
python3 scripts/inkling_ref.py --selftest librust-inference/fixtures/mini-inkling.gguf
```

The generator seeds its RNG (`--seed`, default 20261127), so both files are reproducible byte for byte:
sha256 `997af625a8048ad5...` for the GGUF and `5a797ce5a76bb477...` for the npz.

## The model

| | |
|---|---|
| layers / loop | 6 physical layers, `attn_res.block_size` 2, core `[2, 4)` x 3 passes, `loop.gate_rank` 4, `loop.varying` true |
| dimensions | E = 64, H = 4, Hkv = 2, D = 32 (G = D·Hkv = 64), K = `shortconv.l_cache` 4 |
| attention | `sliding_window_pattern` `[1,1,0,0,1,1]`, W = 8, Nr = 8, Xf = 16 |
| MoE | 8 experts, top-2, F = 32, `expert_weights_scale` 2.0, situ 1.5 / 1.2 |
| norms, clips | rms eps 1e-5, `qk_clip` 20, `relative_clip` 8, log-scale floor 64 / alpha 1.0 |
| logits | `final_logit_softcapping` 30, vocab 96 padded / 90 used, `context_length` 64 |

Cache slots and visits (`layer:slot:pass`): `0:0:0 1:1:0 2:2:0 3:3:0 2:6:1 3:7:1 2:8:2 3:9:2 4:4:0 5:5:0`.
Layers 2 and 3 are full-attention layers and are visited three times with shared weights; each visit
has its own KV cache and conv state.  The conv state of a slot is `n_sconv_channels` x (K - 1) =
256 x 3 = 768 floats: per channel the last K - 1 pre-conv inputs, channel regions
`[0,G)` K, `[G,2G)` V, `[2G,2G+E)` attention output, `[2G+E,2G+2E)` MoE output.

## The golden file

Per pass count `pN/` (N = 1, 2, 3 -> 6, 8, 10 visits).  The prompt is `[3, 17, 40, 5, 88]`; the two
decode tokens follow `(argmax(logits) + 7) % 90` of the previous step.

| key | shape | meaning |
|---|---|---|
| `prompt` | `[5]` int64 | prefill tokens |
| `decode_tokens` | `[2]` int64 | token fed to each decode step |
| `logits_prefill` | `[5, 90]` float64 | causal: row i depends on `prompt[:i+1]` only |
| `logits_decode` | `[2, 90]` float64 | logits after each decode token |
| `final_hidden` | `[3, 64]` float64 | output of the final RMSNorm: last prefill position, then each decode position |
| `layer_inputs` | `[3, n_visits, 64]` float64 | raw, un-normalised input of every visit, same three positions |
| `final_config` | JSON string | the resolved configuration, visit plan and conventions |

## Notes for comparisons

* The reference computes in float64; float hyper-parameters are the F32 values stored in the GGUF.
* Expert ties (equal selection scores) are broken by the lowest expert index.
* The 7-token golden sequence cannot reach three behaviours: W = 8 never truncates, the log-scaled
  positions equal 1 whenever `pos + 1 <= floor` (so for the whole 64-token context), and no visible
  key lies beyond Xf = 16.  It also runs only full-attention layers inside the loop and only
  sliding-window layers outside it, and its loop core is a single block, so the four cross-pass
  messages are identical and `loop_msg_query` has no effect.  `inkling_ref.py --selftest` exercises
  the long-context paths for self-consistency.
* Sensitivity: relative weight noise `s` changes layer inputs by about `20 s` (measured up to
  `s = 1e-3`).  Top-2 routing is discrete, though: bf16-level noise can flip a few of the routing
  decisions.  The experts of a layer share a common component so that a flip stays a small change.
