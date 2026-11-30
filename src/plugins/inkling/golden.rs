//! Парсер бинарного golden-файла (`mini-inkling.golden.bin`) для тестов
//! плагина. Формат — `scripts/inkling_golden_to_bin.py` (магия `INKLG1`).

use crate::error::BackendError;

/// Один проход цикла из golden.
#[derive(Debug, Clone)]
pub struct GoldenPass {
    pub n_visits: u32,
    pub prompt: Vec<u32>,
    pub decode_tokens: Vec<u32>,
    pub logits_prefill: Vec<f32>,
    pub logits_decode: Vec<f32>,
    pub final_hidden: Vec<f32>,
    pub layer_inputs: Vec<f32>,
}

pub fn fixture_golden_path() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("fixtures")
        .join("mini-inkling.golden.bin")
}

pub fn load_golden_bin(path: &std::path::Path) -> Result<Vec<GoldenPass>, BackendError> {
    let data = std::fs::read(path)
        .map_err(|e| BackendError::UnsupportedFormat(format!("golden.bin не читается: {e}")))?;
    if data.len() < 10 || &data[0..6] != b"INKLG1" {
        return Err(BackendError::UnsupportedFormat(
            "golden.bin: магия ≠ INKLG1 (короткий файл?)".into(),
        ));
    }
    struct Rd<'a> {
        data: &'a [u8],
        pos: usize,
    }
    impl Rd<'_> {
        fn u32(&mut self) -> Result<u32, BackendError> {
            let b = self.slice(4)?;
            Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        }
        fn vec_u32(&mut self, cnt: usize) -> Result<Vec<u32>, BackendError> {
            let b = self.slice(cnt * 4)?;
            Ok(b.chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        fn vec_f32(&mut self, cnt: usize) -> Result<Vec<f32>, BackendError> {
            let b = self.slice(cnt * 4)?;
            Ok(b.chunks_exact(4)
                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect())
        }
        fn slice(&mut self, len: usize) -> Result<&[u8], BackendError> {
            let s = self
                .data
                .get(self.pos..self.pos + len)
                .ok_or_else(|| BackendError::UnsupportedFormat("golden.bin: обрыв".into()))?;
            self.pos += len;
            Ok(s)
        }
    }

    let mut rd = Rd {
        data: &data[..],
        pos: 6,
    };
    let n_passes = rd.u32()? as usize;
    let mut passes = Vec::with_capacity(n_passes);
    for _ in 0..n_passes {
        let n_visits = rd.u32()?;
        let prompt_len = rd.u32()? as usize;
        let n_decode = rd.u32()? as usize;
        let e = rd.u32()? as usize;
        let vocab = rd.u32()? as usize;
        passes.push(GoldenPass {
            n_visits,
            prompt: rd.vec_u32(prompt_len)?,
            decode_tokens: rd.vec_u32(n_decode)?,
            logits_prefill: rd.vec_f32(prompt_len * vocab)?,
            logits_decode: rd.vec_f32(n_decode * vocab)?,
            final_hidden: rd.vec_f32(3 * e)?,
            layer_inputs: rd.vec_f32(3 * n_visits as usize * e)?,
        });
    }
    Ok(passes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn golden_bin_parses() {
        let passes = load_golden_bin(&fixture_golden_path()).expect("golden.bin");
        assert_eq!(passes.len(), 3);
        assert_eq!(
            (passes[0].n_visits, passes[1].n_visits, passes[2].n_visits),
            (6, 8, 10)
        );
        assert_eq!(passes[0].prompt, vec![3, 17, 40, 5, 88]);
        // Правило golden: следующий токен = (argmax + 7) % 90.
        // rel-таблица входит в МАСКУ (dense_bias_mask в llama.cpp), т.е. ПОСЛЕ
        // умножения q·k на 1/sqrt(d): bias и sink не масштабируются.
        assert_eq!(passes[0].decode_tokens, vec![38, 31]);
        assert_eq!(passes[1].decode_tokens, vec![86, 62]);
        assert_eq!(passes[2].decode_tokens, vec![86, 62]);
        assert_eq!(passes[0].logits_prefill.len(), 5 * 90);
        assert_eq!(passes[0].layer_inputs.len(), 3 * 6 * 64);
        assert_eq!(passes[2].layer_inputs.len(), 3 * 10 * 64);
    }
}
