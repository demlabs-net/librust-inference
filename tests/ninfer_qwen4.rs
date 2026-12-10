//! Артефакт NINFER Qwen4-35B-A3B: чтение контейнера нашим `Ninfer` и сверка
//! банка экспертов с эталонной фикстурой (`real_expert_sample.json`).
//!
//! Гейт по `QWEN4_NINFER` (путь к артефакту): 44 ГиБ в CI не тащим, но на
//! машине с конвертированным чекпойнтом тест проходит end-to-end:
//! конвертер → контейнер → Ninfer → деквант нашего формата → torch-эталон.
//!
//!   QWEN4_NINFER=~/models/qwen4-35b-a3b/ninfer/qwen4-35b-a3b.ninfer \
//!     cargo test --test ninfer_qwen4 -- --nocapture

use std::path::Path;

use rust_inference::dtype::WeightFormat;
use rust_inference::ninfer::Ninfer;
use rust_inference::weights_map::dequant_nvfp4_rg16;

const LAYER: u32 = 3;

fn hex_decode(s: &str) -> Vec<u8> {
    assert!(s.len() % 2 == 0, "hex нечётной длины");
    s.as_bytes()
        .chunks_exact(2)
        .map(|p| {
            let hi = (p[0] as char).to_digit(16).expect("hex") as u8;
            let lo = (p[1] as char).to_digit(16).expect("hex") as u8;
            (hi << 4) | lo
        })
        .collect()
}

fn open_artifact() -> Option<Ninfer> {
    let Ok(path) = std::env::var("QWEN4_NINFER") else {
        eprintln!("QWEN4_NINFER не задан — пропуск (нужен сконвертированный артефакт)");
        return None;
    };
    Some(Ninfer::open(Path::new(&path)).expect("NINFER открывается"))
}

#[test]
fn artifact_layout_and_bindings() {
    let Some(n) = open_artifact() else { return };
    assert!(n.objects().len() > 200, "объектов {}", n.objects().len());

    // Плотные тензоры и PLE на месте, банки под своими именами.
    for name in [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.mlp.gate.weight",
        "model.language_model.layers.3.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.3.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight",
        "model.language_model.layers.3.mlp.experts.gate_proj.weight",
        "model.language_model.layers.3.mlp.experts.gate_proj.weight_scale_2",
        "model.language_model.layers.3.mlp.experts.down_proj.input_scale",
        "mtp.fc_embedding.weight",
    ] {
        let obj = n.object_by_name(name).unwrap_or_else(|| panic!("нет {name}"));
        assert!(obj.is_tensor(), "{name} не тензор");
        assert!(!obj.shape.is_empty(), "{name}: пустая форма");
    }

    // Конфиг модели лежит в components.text.config манифеста.
    let cfg = &n.manifest()["components"]["text"]["config"];
    assert_eq!(cfg["num_hidden_layers"].as_u64(), Some(40));
    assert_eq!(cfg["num_experts"].as_u64(), Some(256));
    assert_eq!(cfg["hidden_size"].as_u64(), Some(2048));

    // Банк: [E, rows, cols] и ровно rows*(cols/2+cols/16) байт на эксперта.
    let gate = n
        .object_by_name("model.language_model.layers.3.mlp.experts.gate_proj.weight")
        .unwrap();
    assert_eq!(gate.shape, vec![256, 512, 2048]);
    let (be, bb) = WeightFormat::Nvfp4Rg16.ninfer_block(2048);
    assert_eq!((be, bb), (2048, 2048 / 2 + 2048 / 16));
    assert_eq!(gate.bytes, 256 * 512 * bb);
}

#[test]
fn artifact_expert_matches_torch_fixture() {
    let Some(n) = open_artifact() else { return };
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("data/nvfp4/real_expert_sample.json"))
            .expect("fixture json");

    for sample in fixture["samples"].as_array().unwrap() {
        let proj = if sample["name"].as_str().unwrap().contains("gate_proj") {
            "gate_proj"
        } else {
            "down_proj"
        };
        let rows = sample["rows"].as_u64().unwrap() as usize;
        let cols = sample["cols"].as_u64().unwrap() as usize;
        let reference: Vec<f32> = hex_decode(sample["reference_f32_hex"].as_str().unwrap())
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();

        let bank = format!("model.language_model.layers.{LAYER}.mlp.experts.{proj}.weight");
        let gs_name = format!("model.language_model.layers.{LAYER}.mlp.experts.{proj}.weight_scale_2");
        let (be, bb) = WeightFormat::Nvfp4Rg16.ninfer_block(cols);
        let bytes = n
            .read_name_blocks(&bank, be, bb)
            .unwrap_or_else(|e| panic!("{bank}: {e}"));
        let gs_bytes = n
            .read_name_blocks(&gs_name, 1, 4)
            .unwrap_or_else(|e| panic!("{gs_name}: {e}"));
        let gs = f32::from_le_bytes(gs_bytes[0..4].try_into().unwrap());
        let want_gs = sample["global_scale"].as_f64().unwrap() as f32;
        assert_eq!(gs, want_gs, "{proj}: global scale в артефакте другой");

        let row_bytes = cols / 2 + cols / 16;
        let ours = dequant_nvfp4_rg16(&bytes[..rows * row_bytes], rows, cols, gs);
        assert_eq!(ours.len(), reference.len(), "{proj}: пустой деквант");
        let mut max_rel = 0f32;
        for (a, b) in ours.iter().zip(reference.iter()) {
            max_rel = max_rel.max((a - b).abs() / b.abs().max(1e-30));
        }
        assert!(max_rel < 1e-5, "{proj}: max rel {max_rel:.3e} против torch-эталона");
        eprintln!("{bank}: {rows}×{cols} против эталона, max rel {max_rel:.2e}, gs={gs}");
    }
}
