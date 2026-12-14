//! Golden PLE-нарезки ngram-id: наш Rust против reference-модели
//! transformers.qwen4_exp (M2.3).
//!
//! Фикстура `tests/data/qwen4/ngram.json` снята `scripts/qwen4_ngram_ref.py`
//! в образе референсного сервера: настоящий `Qwen4ExpTextNGramEmbedding` с
//! заглушкой вместо 20-гигабайтной таблицы. Тест не требует GPU и артефакта.
//!
//! Отдельный гейт `QWEN4_NINFER` сверяет, что I64-тензоры артефакта равны
//! числам из фикстуры (и что шарды покрывают total_vocab).

use rust_inference::qwen4_ple::Qwen4Ngram;

fn fixture() -> (serde_json::Value, Qwen4Ngram) {
    let raw = include_str!("data/qwen4/ngram.json");
    let doc: serde_json::Value = serde_json::from_str(raw).expect("fixture json");
    let i64s = |k: &str| -> Vec<i64> {
        doc[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect()
    };
    let ng = Qwen4Ngram::new(
        doc["ngram_size"].as_u64().unwrap() as usize,
        doc["heads_per_ngram"].as_u64().unwrap() as usize,
        doc["eos"].as_u64().unwrap() as u32,
        i64s("layer_multipliers"),
        i64s("head_offsets"),
        i64s("head_vocab_sizes"),
        2048,
        128,
        512,
    )
    .expect("конструктор");
    (doc, ng)
}

#[test]
fn ngram_ids_match_reference_model() {
    let (doc, ng) = fixture();
    assert_eq!(ng.ngram_heads, 16);
    assert_eq!(ng.head_dim, 128);
    assert_eq!(ng.total_vocab, doc["total_vocab"].as_u64().unwrap());
    let mut checked = 0usize;
    for seq in doc["sequences"].as_array().unwrap() {
        let tokens: Vec<u32> = seq["tokens"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_u64().unwrap() as u32)
            .collect();
        let want: Vec<u32> = seq["ngram_ids"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u32))
            .collect();
        let got = ng.ids(&tokens);
        assert_eq!(got.len(), tokens.len() * 16);
        assert_eq!(got.len(), want.len(), "длина id");
        if got != want {
            let first = got.iter().zip(&want).position(|(a, b)| a != b).unwrap();
            panic!(
                "seq {:?}: разошлось на элементе {first} (токен {}): got {} want {}",
                tokens,
                first / 16,
                got[first],
                want[first]
            );
        }
        checked += tokens.len();
    }
    eprintln!("ngram-id: {} токенов сверено с reference-моделью", checked);
    assert!(checked >= 50);
}

#[test]
fn ids_last_matches_full_ids_every_position() {
    let (_doc, ng) = fixture();
    // последовательности с EOS внутри (сброс контекста) и в начале
    let eos = ng.eos;
    let seqs: Vec<Vec<u32>> = vec![
        vec![3, 17, 41, 999, 5, 8],
        vec![eos, 7, 11, eos, 2, 300, 4],
        vec![9, eos, eos, 55, 66],
        vec![123],
        vec![1, 2, 3, 4, 5, 6, 7, 8],
        vec![400, 500, 600, eos, eos, eos, 777, eos],
    ];
    let mut checked = 0usize;
    for toks in &seqs {
        let full = ng.ids(toks);
        for pos in 0..toks.len() {
            let got = ng.ids_last(&toks[..=pos]);
            let want = &full[pos * ng.ngram_heads..(pos + 1) * ng.ngram_heads];
            assert_eq!(got, want, "ids_last разошёлся на pos={pos} в {toks:?}");
            checked += 1;
        }
    }
    eprintln!("ids_last: {checked} позиций совпали с ids()");
    assert!(checked >= 20);
}

#[test]
fn ids_append_matches_ids_for_splits() {
    let (_doc, ng) = fixture();
    let eos = ng.eos;
    let seqs: Vec<Vec<u32>> = vec![
        vec![3, 17, 41, 999, 5, 8],
        vec![eos, 7, 11, eos, 2, 300, 4],
        vec![9, eos, eos, 55, 66],
        vec![1, 2, 3, 4, 5, 6, 7, 8],
        vec![400, 500, 600, eos, eos, eos, 777, eos],
    ];
    let mut checked = 0usize;
    for toks in &seqs {
        let full = ng.ids(toks);
        for p in 0..=toks.len() {
            let got = ng.ids_append(&toks[..p], &toks[p..]);
            let want = &full[p * ng.ngram_heads..];
            assert_eq!(got, want, "ids_append разошёлся на split={p} в {toks:?}");
            checked += 1;
        }
    }
    eprintln!("ids_append: {checked} разрезов совпали с ids()");
    assert!(checked >= 20);
}

#[test]
fn shard_layout_covers_table() {
    let (_doc, ng) = fixture();
    // 128 шардов по 1_250_028 строк из чекпойнта.
    let rows: Vec<u64> = vec![1_250_028; 128];
    ng.check_shards(&rows).expect("шарды покрывают total_vocab");
    let total: u64 = rows.iter().sum();
    assert!(total >= ng.total_vocab, "{total} < {}", ng.total_vocab);
    // Локация строки: последний id попадает в последний шард.
    let (shard, off) = ng.locate((ng.total_vocab - 1) as u32);
    assert_eq!(shard, 127);
    assert!(off < 1_250_028);
    assert_eq!(ng.locate(0), (0, 0));
}

#[test]
fn artifact_tensors_match_fixture() {
    let Ok(path) = std::env::var("QWEN4_NINFER") else {
        eprintln!("QWEN4_NINFER не задан — пропуск");
        return;
    };
    use rust_inference::ninfer::Ninfer;
    use rust_inference::qwen4::Qwen4Config;
    let n = Ninfer::open(std::path::Path::new(&path)).expect("NINFER");
    let cfg = Qwen4Config::from_ninfer(&n).expect("конфиг");
    let ng = Qwen4Ngram::from_artifact(&n, &cfg).expect("ngram из артефакта");
    let (doc, _) = fixture();
    let i64s = |k: &str| -> Vec<i64> {
        doc[k]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_i64().unwrap())
            .collect()
    };
    assert_eq!(ng.multipliers, i64s("layer_multipliers"), "layer_multipliers");
    assert_eq!(ng.offsets, i64s("head_offsets"), "head_offsets");
    assert_eq!(ng.vocab_sizes, i64s("head_vocab_sizes"), "head_vocab_sizes");
    // Шарды таблицы из артефакта: 128 × [1250028, 128].
    let base = format!(
        "model.language_model.layers.{}.ple.ple_embedding.ngram_embedding",
        cfg.ple_layer
    );
    let mut rows = Vec::new();
    for s in 0..cfg.ngram_parts {
        let name = format!("{base}.shard_{s}.weight");
        let obj = n.object_by_name(&name).unwrap_or_else(|| panic!("нет {name}"));
        assert_eq!(obj.shape.len(), 2, "{name}: ранг {}", obj.shape.len());
        assert_eq!(obj.shape[1] as usize, ng.head_dim, "{name}: ширина");
        rows.push(obj.shape[0]);
    }
    ng.check_shards(&rows).expect("шарды");
    eprintln!(
        "артефакт: multipliers={:?}, total_vocab={}, шардов {} × {} строк",
        ng.multipliers, ng.total_vocab, cfg.ngram_parts, rows[0]
    );
}
