//! Хостовый forward Qwen4 на РЕАЛЬНЫХ весах из NINFER (M2.6a).
//!
//! Собирает уже проверенные блоки (`qwen4_ops`/`qwen4_gdn`/`qwen4_attn`) с
//! ленивым чтением весов из артефакта: плотные тензоры — по мере слоя,
//! эксперты — только выбранные роутером (ссылкой в банк через
//! `Ninfer::read_bytes`), PLE-таблица — только нужные строки из 128 шардов.
//! Никакой полной копии модели в RAM: пик — один слой.
//!
//! Это мост к device-пути: числа не трогаются, проверяется ВЕСЬ конвейер на
//! настоящих весах против оракула (первый жадный токен). GDN пока на хосте —
//! device-вариант требует своей раскладки голов (ggml h%Hk ≠ repeat_interleave
//! Qwen4) и появится отдельным ядром.

use std::collections::HashMap;

use crate::ninfer::Ninfer;
use crate::qwen4::Qwen4Config;
use crate::qwen4_attn::{AttnWeights, attention_forward};
use crate::qwen4_gdn::{GateAct, GdnWeights, gdn_forward};
use crate::qwen4_ops::{GatedResidualW, PleWeights, gated_residual_w, ple_forward};
use crate::qwen4_ple::Qwen4Ngram;
use crate::weights_map::{dequant_nvfp4_rg16, e4m3_to_f32};

/// Провайдер весов поверх NINFER.
pub struct RealQwen4<'a> {
    pub n: &'a Ninfer,
    pub cfg: Qwen4Config,
    pub ngram: Qwen4Ngram,
    pub shard_rows: u64,
    pub head_dim: usize,
    lname: String,
}

/// Эксперт, деквантованный в f32 (кэш на слой): gate/up и down.
struct ExpertF32 {
    gate_up: Vec<f32>, // [2*inter, hidden]
    down: Vec<f32>,    // [hidden, inter]
}

impl<'a> RealQwen4<'a> {
    pub fn new(n: &'a Ninfer, cfg: Qwen4Config) -> Result<Self, String> {
        let ngram = Qwen4Ngram::from_artifact(n, &cfg)?;
        let base = format!(
            "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding",
            cfg.ple_layer
        );
        let first = format!("{base}.shard_0.weight");
        let obj = n
            .object_by_name(&first)
            .ok_or_else(|| format!("нет {first}"))?;
        let shard_rows = obj.shape[0];
        let head_dim = obj.shape[1] as usize;
        let lname = "model.language_model.layers.".to_string();
        Ok(Self {
            n,
            cfg,
            ngram,
            shard_rows,
            head_dim,
            lname,
        })
    }

    fn layer_name(&self, i: usize, rest: &str) -> String {
        format!("{}{i}.{rest}", self.lname)
    }

    /// Плотный тензор → f32 (host). bf16/f32.
    fn dense(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), String> {
        let obj = self
            .n
            .object_by_name(name)
            .ok_or_else(|| format!("нет {name}"))?;
        let shape: Vec<usize> = obj.shape.iter().map(|&v| v as usize).collect();
        let numel: usize = shape.iter().product();
        let bytes = self
            .n
            .read_name_blocks(name, 1, match obj.format.as_str() {
                "bf16" | "fp16" => 2,
                "fp32" => 4,
                other => return Err(format!("{name}: формат {other} не плотный")),
            })
            .map_err(|e| format!("{name}: {e}"))?;
        let v: Vec<f32> = match obj.format.as_str() {
            "bf16" => bytes
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect(),
            "fp16" => bytes
                .chunks_exact(2)
                .map(|b| {
                    let h = u16::from_le_bytes([b[0], b[1]]);
                    crate::ninfer_layout::f16_to_f32(h)
                })
                .collect(),
            "fp32" => bytes
                .chunks_exact(4)
                .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
                .collect(),
            _ => unreachable!(),
        };
        if v.len() != numel {
            return Err(format!("{name}: {} элементов вместо {numel}", v.len()));
        }
        Ok((shape, v))
    }


    fn bank_name(&self, layer: usize, proj: &str) -> String {
        self.layer_name(layer, &format!("mlp.experts.{proj}.weight"))
    }

    /// Эксперт из банка: деквант строк `rows × cols` с per-expert gs.
    fn expert(
        &self,
        layer: usize,
        proj: &str,
        e: usize,
        rows: usize,
        cols: usize,
        gs: f32,
    ) -> Result<Vec<f32>, String> {
        let name = self.bank_name(layer, proj);
        let row_bytes = cols / 2 + cols / 16;
        let per = (rows * row_bytes) as u64;
        let bytes = self
            .n
            .read_bytes(&name, e as u64 * per, per)
            .map_err(|err| format!("{name}[{e}]: {err}"))?;
        let w = dequant_nvfp4_rg16(&bytes, rows, cols, gs);
        if w.len() != rows * cols {
            return Err(format!("{name}[{e}]: деквант {} элементов", w.len()));
        }
        Ok(w)
    }

    /// per-expert глобальные скейлы банка `[E]` f32.
    fn bank_gs(&self, layer: usize, proj: &str) -> Result<Vec<f32>, String> {
        let name = self.layer_name(layer, &format!("mlp.experts.{proj}.weight_scale_2"));
        let bytes = self
            .n
            .read_name_blocks(&name, 1, 4)
            .map_err(|e| format!("{name}: {e}"))?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect())
    }

    /// PLE-эмбеддинги: строки ngram-таблицы (FP8) по id'шникам.
    pub fn ple_embeddings(&self, ngram_ids: &[u32], t: usize) -> Result<Vec<f32>, String> {
        let base = format!(
            "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding",
            self.cfg.ple_layer
        );
        let nheads = self.ngram.ngram_heads;
        let hd = self.head_dim;
        // FP8-таблица чекпойнта сериализована со СВОИМ глобальным скейлом
        // (vLLM: dequantize = e4m3 * weight_scale); без него PLE в разы больше.
        let scale_name = format!("{base}.weight_scale");
        let scale = self
            .n
            .read_name_blocks(&scale_name, 1, 4)
            .map_err(|e| format!("{scale_name}: {e}"))?;
        let scale = f32::from_le_bytes(scale[0..4].try_into().unwrap());
        let mut out = vec![0.0f32; t * nheads * hd];
        for r in 0..t {
            for h in 0..nheads {
                let id = ngram_ids[r * nheads + h] as u64;
                let shard = id / self.shard_rows;
                let row = id % self.shard_rows;
                let name = format!("{base}.shard_{shard}.weight");
                let bytes = self
                    .n
                    .read_bytes(&name, row * hd as u64, hd as u64)
                    .map_err(|e| format!("{name}[{row}]: {e}"))?;
                for (d, &b) in bytes.iter().enumerate() {
                    out[(r * nheads + h) * hd + d] = e4m3_to_f32(b) * scale;
                }
            }
        }
        Ok(out)
    }

    /// Матрица × вектор: `x [t, in] · Wᵀ [out, in]` → [t, out].
    fn mv(x: &[f32], t: usize, w: &[f32], out_dim: usize, in_dim: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; t * out_dim];
        for r in 0..t {
            let row = &x[r * in_dim..(r + 1) * in_dim];
            for o in 0..out_dim {
                let wr = &w[o * in_dim..(o + 1) * in_dim];
                let mut acc = 0.0f32;
                for i in 0..in_dim {
                    acc += row[i] * wr[i];
                }
                y[r * out_dim + o] = acc;
            }
        }
        y
    }

    fn silu(v: f32) -> f32 {
        v / (1.0 + (-v).exp())
    }

    fn sigmoid(v: f32) -> f32 {
        1.0 / (1.0 + (-v).exp())
    }

    /// Логиты последней позиции для последовательности токенов.
    pub fn forward_last(&self, ids: &[u32]) -> Result<Vec<f32>, String> {
        let t = ids.len();
        let h = self.cfg.hidden;
        let hc = self.cfg.hc_count;
        let width = hc * h;
        let eps = self.cfg.eps;
        // эмбеддинг (только нужные строки) → потоки
        let emb_name = "model.language_model.embed_tokens.weight";
        let mut x = vec![0.0f32; t * width];
        for (r, &id) in ids.iter().enumerate() {
            let bytes = self
                .n
                .read_bytes(emb_name, id as u64 * h as u64 * 2, h as u64 * 2)
                .map_err(|e| format!("{emb_name}[{id}]: {e}"))?;
            let row: Vec<f32> = bytes
                .chunks_exact(2)
                .map(|b| f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16))
                .collect();
            for s in 0..hc {
                x[r * width + s * h..r * width + (s + 1) * h].copy_from_slice(&row);
            }
        }
        // PLE-эмбеддинги (один раз на последовательность)
        let ple_dim = self.ngram.ngram_heads * self.head_dim;
        let emb = self.ple_embeddings(&self.ngram.ids(ids), t)?;

        for layer in 0..self.cfg.n_layers {
            // ── PLE ──
            if layer == self.cfg.ple_layer {
                let lp = format!("{}{layer}.ple.", self.lname);
                let key_proj = self.dense(&format!("{lp}key_proj.weight"))?.1;
                let value_proj = self.dense(&format!("{lp}value_proj.weight"))?.1;
                let norm_key = self.dense(&format!("{lp}norm_key.weight"))?.1;
                let norm_query = self.dense(&format!("{lp}norm_query.weight"))?.1;
                let norm_conv = self.dense(&format!("{lp}norm_conv.weight"))?.1;
                let conv = self.dense(&format!("{lp}conv1d.weight"))?.1;
                let out = ple_forward(
                    &PleWeights {
                        key_proj: &key_proj,
                        value_proj: &value_proj,
                        norm_key: &norm_key,
                        norm_query: &norm_query,
                        norm_conv: &norm_conv,
                        conv: &conv,
                        conv_k: self.cfg.conv_k.max(4),
                        conv_dilation: self.cfg.ngram_size,
                    },
                    &x,
                    &emb,
                    t,
                    h,
                    hc,
                    ple_dim,
                    eps,
                );
                for (a, b) in x.iter_mut().zip(&out) {
                    *a += b;
                }
            }
            let ln = format!("{}{layer}.", self.lname);
            // ── attn-гипер-связь ──
            let a_norm = self.dense(&format!("{ln}attn_hyper_connection.hc_norm.weight"))?.1;
            let a_down = self.dense(&format!("{ln}attn_hyper_connection.input_mix_weight_down.weight"))?.1;
            let a_up = self.dense(&format!("{ln}attn_hyper_connection.input_mix_weight_up.weight"))?.1;
            let a_inj = self.dense(&format!("{ln}attn_hyper_connection.block_inject_weight.weight"))?.1;
            let (mixed, inj) = gated_residual_w(
                &GatedResidualW {
                    hc_norm: &a_norm,
                    down: &a_down,
                    up: &a_up,
                    inject: Some(&a_inj),
                },
                &x,
                t,
                h,
                hc,
                self.cfg.hc_lowrank,
                eps,
            );
            let inj = inj.unwrap();
            let block_out = if self.cfg.is_full_attention(layer) {
                let q_proj = self.dense(&format!("{ln}self_attn.q_proj.weight"))?.1;
                let k_proj = self.dense(&format!("{ln}self_attn.k_proj.weight"))?.1;
                let v_proj = self.dense(&format!("{ln}self_attn.v_proj.weight"))?.1;
                let o_proj = self.dense(&format!("{ln}self_attn.o_proj.weight"))?.1;
                let q_norm = self.dense(&format!("{ln}self_attn.q_norm.weight"))?.1;
                let k_norm = self.dense(&format!("{ln}self_attn.k_norm.weight"))?.1;
                let idx = format!("{ln}self_attn.indexer.");
                let idx_qk = self.dense(&format!("{idx}index_qk_proj.weight"))?.1;
                let idx_q_ln = self.dense(&format!("{idx}q_layernorm.weight"))?.1;
                let idx_k_ln = self.dense(&format!("{idx}k_layernorm.weight"))?.1;
                attention_forward(
                    &AttnWeights {
                        q_proj: &q_proj,
                        k_proj: &k_proj,
                        v_proj: &v_proj,
                        o_proj: &o_proj,
                        q_norm: &q_norm,
                        k_norm: &k_norm,
                        index_qk_proj: &idx_qk,
                        index_q_ln: &idx_q_ln,
                        index_k_ln: &idx_k_ln,
                        n_heads: self.cfg.n_heads,
                        n_kv: self.cfg.n_kv,
                        hd: self.cfg.head_dim,
                        idx_heads: self.cfg.idx_n_heads,
                        idx_kv: self.cfg.idx_kv_heads,
                        idx_dim: self.cfg.idx_head_dim,
                        idx_budget: self.cfg.idx_budget,
                        idx_ratio: self.cfg.idx_ratio,
                        partial: self.cfg.partial_rotary,
                        theta: self.cfg.rope_theta,
                        eps,
                    },
                    &mixed,
                    t,
                    h,
                )
            } else {
                let qkv = self.dense(&format!("{ln}linear_attn.in_proj_qkv.weight"))?.1;
                let z = self.dense(&format!("{ln}linear_attn.in_proj_z.weight"))?.1;
                let bproj = self.dense(&format!("{ln}linear_attn.in_proj_b.weight"))?.1;
                let aproj = self.dense(&format!("{ln}linear_attn.in_proj_a.weight"))?.1;
                let conv = self.dense(&format!("{ln}linear_attn.conv1d.weight"))?.1;
                let a_log = self.dense(&format!("{ln}linear_attn.A_log"))?.1;
                let dt_bias = self.dense(&format!("{ln}linear_attn.dt_bias"))?.1;
                let norm = self.dense(&format!("{ln}linear_attn.norm.weight"))?.1;
                let out_proj = self.dense(&format!("{ln}linear_attn.out_proj.weight"))?.1;
                gdn_forward(
                    &GdnWeights {
                        in_proj_qkv: &qkv,
                        in_proj_z: &z,
                        in_proj_b: &bproj,
                        in_proj_a: &aproj,
                        conv: &conv,
                        a_log: &a_log,
                        dt_bias: &dt_bias,
                        norm: &norm,
                        out_proj: &out_proj,
                        k_heads: self.cfg.lin_k_heads,
                        v_heads: self.cfg.lin_v_heads,
                        k_dim: self.cfg.lin_k_dim,
                        v_dim: self.cfg.lin_v_dim,
                        conv_k: self.cfg.conv_k,
                        gate: if self.cfg.output_gate_sigmoid {
                            GateAct::Sigmoid
                        } else {
                            GateAct::Silu
                        },
                    },
                    &mixed,
                    t,
                    h,
                    eps,
                    64,
                )
            };
            for r in 0..t {
                for s in 0..hc {
                    let w = inj[r * hc + s];
                    for i in 0..h {
                        x[r * width + s * h + i] += block_out[r * h + i] * w;
                    }
                }
            }
            // ── MoE через mlp-гипер-связь ──
            let m_norm = self.dense(&format!("{ln}mlp_hyper_connection.hc_norm.weight"))?.1;
            let m_down = self.dense(&format!("{ln}mlp_hyper_connection.input_mix_weight_down.weight"))?.1;
            let m_up = self.dense(&format!("{ln}mlp_hyper_connection.input_mix_weight_up.weight"))?.1;
            let m_inj = self.dense(&format!("{ln}mlp_hyper_connection.block_inject_weight.weight"))?.1;
            let (mixed, inj) = gated_residual_w(
                &GatedResidualW {
                    hc_norm: &m_norm,
                    down: &m_down,
                    up: &m_up,
                    inject: Some(&m_inj),
                },
                &x,
                t,
                h,
                hc,
                self.cfg.hc_lowrank,
                eps,
            );
            let inj = inj.unwrap();
            let moe_out = self.moe_forward(layer, &mixed, t)?;
            for r in 0..t {
                for s in 0..hc {
                    let w = inj[r * hc + s];
                    for i in 0..h {
                        x[r * width + s * h + i] += moe_out[r * h + i] * w;
                    }
                }
            }
        }
        // финальный микшер
        let f_norm = self.dense("model.language_model.hyper_connection_mixer.hc_norm.weight")?.1;
        let f_down = self
            .dense("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")?
            .1;
        let f_up = self
            .dense("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")?
            .1;
        let (hidden, _) = gated_residual_w(
            &GatedResidualW {
                hc_norm: &f_norm,
                down: &f_down,
                up: &f_up,
                inject: None,
            },
            &x,
            t,
            h,
            hc,
            self.cfg.hc_lowrank,
            eps,
        );
        // lm_head: только последний токен, потоково по словарю
        let last = &hidden[(t - 1) * h..t * h];
        let name = "lm_head.weight";
        let vocab = self.cfg.vocab;
        let mut logits = vec![0.0f32; vocab];
        let chunk_rows = 8192usize;
        for lo in (0..vocab).step_by(chunk_rows) {
            let hi = (lo + chunk_rows).min(vocab);
            let bytes = self
                .n
                .read_bytes(name, lo as u64 * h as u64 * 2, (hi - lo) as u64 * h as u64 * 2)
                .map_err(|e| format!("{name}: {e}"))?;
            for (k, row) in bytes.chunks_exact(h * 2).enumerate() {
                let mut acc = 0.0f32;
                for (i, b) in row.chunks_exact(2).enumerate() {
                    let w = f32::from_bits((u16::from_le_bytes([b[0], b[1]]) as u32) << 16);
                    acc += last[i] * w;
                }
                logits[lo + k] = acc;
            }
        }
        Ok(logits)
    }

    /// MoE слоя: роутер softmax→top-k→ренорм, эксперты из банка, shared.
    fn moe_forward(&self, layer: usize, x: &[f32], t: usize) -> Result<Vec<f32>, String> {
        let h = self.cfg.hidden;
        let inter = self.cfg.moe_inter;
        let e_count = self.cfg.n_experts;
        let top = self.cfg.top_k;
        let ln = format!("{}{layer}.", self.lname);
        let gate = self.dense(&format!("{ln}mlp.gate.weight"))?.1;
        let shared_gate = self.dense(&format!("{ln}mlp.shared_expert.gate_proj.weight"))?.1;
        let shared_up = self.dense(&format!("{ln}mlp.shared_expert.up_proj.weight"))?.1;
        let shared_down = self.dense(&format!("{ln}mlp.shared_expert.down_proj.weight"))?.1;
        let shared_gate_w = self.dense(&format!("{ln}mlp.shared_expert_gate.weight"))?.1;
        // банки и per-expert gs
        let gs_gu = self.bank_gs(layer, "gate_proj")?;
        let gs_up = self.bank_gs(layer, "up_proj")?;
        let gs_dn = self.bank_gs(layer, "down_proj")?;
        // кэш деквантованных экспертов на слой
        let mut cache: HashMap<usize, ExpertF32> = HashMap::new();
        let mut out = vec![0.0f32; t * h];
        for r in 0..t {
            let row = &x[r * h..(r + 1) * h];
            // роутер
            let mut probs = vec![0.0f32; e_count];
            let mut maxl = f32::NEG_INFINITY;
            for e in 0..e_count {
                let gr = &gate[e * h..(e + 1) * h];
                let mut acc = 0.0f32;
                for i in 0..h {
                    acc += row[i] * gr[i];
                }
                probs[e] = acc;
                maxl = maxl.max(acc);
            }
            let mut sum = 0.0f32;
            for v in probs.iter_mut() {
                *v = (*v - maxl).exp();
                sum += *v;
            }
            for v in probs.iter_mut() {
                *v /= sum;
            }
            let mut order: Vec<usize> = (0..e_count).collect();
            order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]).then(a.cmp(&b)));
            let sel = &order[..top];
            let wsum: f32 = sel.iter().map(|&e| probs[e]).sum();
            // эксперты
            let mut acc = vec![0.0f32; h];
            for &e in sel {
                let wt = probs[e] / wsum;
                let ex = cache.entry(e).or_insert_with(|| ExpertF32 {
                    gate_up: Vec::new(),
                    down: Vec::new(),
                });
                if ex.gate_up.is_empty() {
                    let g = self.expert(layer, "gate_proj", e, inter, h, gs_gu[e])?;
                    let u = self.expert(layer, "up_proj", e, inter, h, gs_up[e])?;
                    let mut gu = Vec::with_capacity(2 * inter * h);
                    gu.extend_from_slice(&g);
                    gu.extend_from_slice(&u);
                    ex.gate_up = gu;
                    ex.down = self.expert(layer, "down_proj", e, h, inter, gs_dn[e])?;
                }
                // act = silu(gate)·up; y = down·act
                let mut act = vec![0.0f32; inter];
                for j in 0..inter {
                    let gr = &ex.gate_up[j * h..(j + 1) * h];
                    let ur = &ex.gate_up[(inter + j) * h..(inter + j + 1) * h];
                    let (mut gv, mut uv) = (0.0f32, 0.0f32);
                    for i in 0..h {
                        gv += row[i] * gr[i];
                        uv += row[i] * ur[i];
                    }
                    act[j] = Self::silu(gv) * uv;
                }
                for o in 0..h {
                    let dr = &ex.down[o * inter..(o + 1) * inter];
                    let mut v = 0.0f32;
                    for j in 0..inter {
                        v += act[j] * dr[j];
                    }
                    acc[o] += wt * v;
                }
            }
            // shared-эксперт
            let mut sg = vec![0.0f32; self.cfg.shared_inter];
            for j in 0..self.cfg.shared_inter {
                let gr = &shared_gate[j * h..(j + 1) * h];
                let ur = &shared_up[j * h..(j + 1) * h];
                let (mut gv, mut uv) = (0.0f32, 0.0f32);
                for i in 0..h {
                    gv += row[i] * gr[i];
                    uv += row[i] * ur[i];
                }
                sg[j] = Self::silu(gv) * uv;
            }
            let mut gsc = 0.0f32;
            for i in 0..h {
                gsc += row[i] * shared_gate_w[i];
            }
            let gsc = Self::sigmoid(gsc);
            for o in 0..h {
                let dr = &shared_down[o * self.cfg.shared_inter..(o + 1) * self.cfg.shared_inter];
                let mut v = 0.0f32;
                for j in 0..self.cfg.shared_inter {
                    v += sg[j] * dr[j];
                }
                acc[o] += gsc * v;
            }
            out[r * h..(r + 1) * h].copy_from_slice(&acc);
        }
        Ok(out)
    }
}
