//! Артефакт NINFER Qwen4-35B-A3B: конфиг и карта весов (M2.1).
//!
//! Проверяет, что каждая ожидаемая картой биндинг-запись существует с
//! ожидаемой формой/форматом. Гейт `QWEN4_NINFER` (44 ГиБ в CI не тащим):
//!
//!   QWEN4_NINFER=~/models/qwen4-35b-a3b/ninfer/qwen4-35b-a3b.ninfer \
//!     cargo test --test qwen4_artifact -- --nocapture

use std::path::Path;

use rust_inference::ninfer::Ninfer;
use rust_inference::qwen4::{
    Qwen4Config, expert_bindings, full_layer_bindings, global_bindings, gdn_layer_bindings,
    ple_bindings,
};

fn open() -> Option<Ninfer> {
    let Ok(p) = std::env::var("QWEN4_NINFER") else {
        eprintln!("QWEN4_NINFER не задан — пропуск");
        return None;
    };
    Some(Ninfer::open(Path::new(&p)).expect("NINFER открывается"))
}

/// Форма из `Expect`: ноль в размерности — «любой» (шарды PLE и offsets —
/// факты чекпойнта, а не вывод из конфига).
fn shape_ok(want: &[usize], got: &[u64]) -> bool {
    want.len() == got.len()
        && want
            .iter()
            .zip(got)
            .all(|(w, g)| *w == 0 || *w as u64 == *g)
}

#[test]
fn config_matches_known_architecture() {
    let Some(n) = open() else { return };
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг из манифеста");
    assert_eq!(cfg.hidden, 2048);
    assert_eq!(cfg.n_layers, 40);
    assert_eq!((cfg.n_heads, cfg.n_kv, cfg.head_dim), (16, 2, 256));
    assert_eq!(cfg.full_interval, 4);
    assert_eq!((cfg.n_experts, cfg.top_k, cfg.moe_inter), (256, 8, 512));
    assert_eq!(cfg.shared_inter, 512);
    assert_eq!((cfg.hc_count, cfg.hc_lowrank), (4, 256));
    assert_eq!((cfg.idx_budget, cfg.idx_ratio), (2048, 4));
    assert_eq!((cfg.lin_k_heads, cfg.lin_v_heads), (16, 32));
    assert_eq!((cfg.lin_k_dim, cfg.lin_v_dim, cfg.conv_k), (128, 128, 4));
    assert_eq!(cfg.rope_theta, 10_000_000.0);
    assert_eq!(cfg.partial_rotary, 0.25);
    assert_eq!(cfg.mrope_section, [11, 11, 10]);
    assert_eq!(cfg.vocab, 248320);
    assert_eq!(cfg.eos, 248044);
    assert_eq!((cfg.ple_layer, cfg.ple_dim), (1, 2048));
    assert_eq!(cfg.ngram_parts, 128);
    assert!(!cfg.tie_embeddings);
    assert_eq!(cfg.mtp_layers, 1);
    // Правило интервала совпадает с layer_types конфига.
    let full = (0..cfg.n_layers).filter(|i| cfg.is_full_attention(*i)).count();
    assert_eq!(full, 10, "полных слоёв по интервалу {full}, ждали 10");
    eprintln!(
        "config: 40 слоёв ({} GDN + 10 full), {} экспертов top-{}, PLE на слое {}",
        cfg.n_layers - full,
        cfg.n_experts,
        cfg.top_k,
        cfg.ple_layer
    );
}

#[test]
fn every_expected_binding_exists_with_shape() {
    let Some(n) = open() else { return };
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let mut checked = 0usize;
    let mut check = |list: Vec<rust_inference::qwen4::Expect>, what: &str| {
        for ex in list {
            let obj = n
                .object_by_name(&ex.name)
                .unwrap_or_else(|| panic!("{what}: нет биндинга {}", ex.name));
            assert!(
                shape_ok(&ex.shape, &obj.shape),
                "{what}: {} — форма {:?}, ждали {:?}",
                ex.name,
                obj.shape,
                ex.shape
            );
            if let Some(fmt) = ex.fmt {
                assert_eq!(obj.format, fmt, "{what}: {} — формат {}", ex.name, obj.format);
            }
            checked += 1;
        }
    };
    check(global_bindings(&cfg), "global");
    check(ple_bindings(&cfg), "ple");
    for i in 0..cfg.n_layers {
        if cfg.is_full_attention(i) {
            check(full_layer_bindings(&cfg, i), "full");
        } else {
            check(gdn_layer_bindings(&cfg, i), "gdn");
        }
        check(expert_bindings(&cfg, i), "experts");
    }
    eprintln!("проверено {checked} биндингов на 40 слоёв + PLE + global");
    // 22 плотных тензора на слой (13 общих HC/роутер/shared + 9 своих:
    // linear_attn либо self_attn) + 9 экспертных (3 проекции × банк/gs/input)
    // + PLE (10 + 128 шардов) + global (embed, финальный микшер ×3, lm_head).
    let expected = cfg.n_layers * 22 + cfg.n_layers * 9 + (10 + cfg.ngram_parts) + 5;
    assert_eq!(checked, expected, "карта неполная: {checked} из {expected}");
}

#[test]
fn mtp_bindings_present() {
    let Some(n) = open() else { return };
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    if cfg.mtp_layers == 0 {
        eprintln!("MTP в конфиге нет — пропуск");
        return;
    }
    for name in [
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    ] {
        assert!(n.object_by_name(name).is_some(), "нет {name}");
    }
    // MTP-слой: self-attn + MoE (в чекпойнте эксперты MTP — слитные BF16
    // 3-Д тензоры, а не NVFP4-банки).
    let mut names: Vec<&str> = n.names_with_prefix("mtp.layers.0");
    names.sort_unstable();
    eprintln!("MTP: {} тензоров слоя, напр. {:?}", names.len(), &names[..names.len().min(4)]);
    assert!(names.len() >= 15, "MTP-слой: {} тензоров", names.len());
}
