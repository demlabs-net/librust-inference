//! ModelOpt NVFP4 на РЕАЛЬНОМ чекпойнте: наш деквант против независимого
//! PyTorch-эталона.
//!
//! Фикстура `tests/data/nvfp4/real_expert_sample.json` снята
//! `scripts/qwen4_nvfp4_sample.py` из чекпойнта RadixArk Qwen4-35B-A3B (эксперт
//! 0 слоя 3, gate_proj [512,2048] и down_proj [2048,512], по 2 строки). В ней
//! упакованные байты в нашей раскладке (две плоскости на строку) и значения,
//! посчитанные отдельной torch-реализацией спецификации. Тест ловит ошибки
//! раскладки (порядок нибблов, индекс скейла, плоскости, глобальный скейл) —
//! синтетика такие ошибки маскирует.
//!
//! GPU и путей к машинам не требует: только закоммиченная фикстура.

use rust_inference::dtype::WeightFormat;
use rust_inference::weights_map::{dequant_f32, dequant_nvfp4_rg16, WeightTensor};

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

#[test]
fn real_expert_matches_torch_reference() {
    let raw = include_str!("data/nvfp4/real_expert_sample.json");
    let doc: serde_json::Value = serde_json::from_str(raw).expect("fixture json");
    let samples = doc["samples"].as_array().expect("samples");
    assert_eq!(samples.len(), 2, "ожидались gate_proj и down_proj");

    for sample in samples {
        let name = sample["name"].as_str().unwrap();
        let rows = sample["rows"].as_u64().unwrap() as usize;
        let cols = sample["cols"].as_u64().unwrap() as usize;
        let gs = sample["global_scale"].as_f64().unwrap() as f32;
        let packed = hex_decode(sample["packed_hex"].as_str().unwrap());
        let reference: Vec<f32> = hex_decode(sample["reference_f32_hex"].as_str().unwrap())
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes(b.try_into().unwrap()))
            .collect();

        assert_eq!(packed.len(), rows * WeightFormat::Nvfp4Rg16.row_bytes(cols), "{name}");
        assert_eq!(reference.len(), rows * cols, "{name}");

        let ours = dequant_nvfp4_rg16(&packed, rows, cols, gs);
        assert_eq!(ours.len(), reference.len(), "{name}: пустой/короткий деквант");

        let mut max_rel = 0f32;
        let mut worst = 0usize;
        for (i, (a, b)) in ours.iter().zip(reference.iter()).enumerate() {
            let rel = (a - b).abs() / b.abs().max(1e-30);
            if rel > max_rel {
                max_rel = rel;
                worst = i;
            }
        }
        // Различие допустимо только в порядке умножения (e2m1·(s·gs) против
        // (e2m1·s)·gs) — единицы ulp, не проценты.
        assert!(
            max_rel < 1e-5,
            "{name}: max rel {max_rel:.3e} в элементе {worst} (наш {} против {}), gs={gs}",
            ours[worst],
            reference[worst]
        );

        // Тот же тензор через WeightTensor: scaled == scaled(1.0) * gs.
        let t = WeightTensor::from_parts(
            name,
            vec![rows as u64, cols as u64],
            WeightFormat::Nvfp4Rg16,
            &packed,
        );
        let scaled = t.dequant_f32_scaled(gs);
        assert_eq!(scaled, ours);
        for (a, b) in dequant_f32(&t).iter().zip(ours.iter()) {
            assert!((a * gs - b).abs() <= 1e-6 * b.abs().max(1e-30));
        }
    }
}

/// Глобальный скейл обязан быть множителем: без него значения в 10^3–10^4 раз
/// больше (реальный gs чекпойнта ~1e-4). Ловит «забыл глобальный скейл».
#[test]
fn real_expert_global_scale_is_applied() {
    let raw = include_str!("data/nvfp4/real_expert_sample.json");
    let doc: serde_json::Value = serde_json::from_str(raw).expect("fixture json");
    let sample = &doc["samples"][0];
    let rows = sample["rows"].as_u64().unwrap() as usize;
    let cols = sample["cols"].as_u64().unwrap() as usize;
    let gs = sample["global_scale"].as_f64().unwrap() as f32;
    assert!(gs < 0.01, "gs реального чекпойнта должен быть малым: {gs}");
    let packed = hex_decode(sample["packed_hex"].as_str().unwrap());
    let t = WeightTensor::from_parts(
        "w",
        vec![rows as u64, cols as u64],
        WeightFormat::Nvfp4Rg16,
        &packed,
    );
    let with = t.dequant_f32_scaled(gs);
    let without = dequant_f32(&t);
    let max = |v: &[f32]| v.iter().fold(0f32, |m, x| m.max(x.abs()));
    assert!(
        max(&without) > 10.0 * max(&with),
        "без глобального скейла значения того же порядка — скейл не применяется"
    );
}
