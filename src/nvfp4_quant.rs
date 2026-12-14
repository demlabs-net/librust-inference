//! Динамическая квантизация активаций NVFP4 (ModelOpt/FlashInfer, W4A4) —
//! эмуляция того, что делает vLLM-оракул перед FP4-GEMM экспертов:
//! global scale = 1/input_scale (из чекпойнта), per-16 блоки: E4M3-скейл
//! (round-to-nearest-even, satfinite 448), коды E2M1 (cvt.rn.satfinite),
//! затем деквант `code · sf · input_scale`.
//!
//! Зачем: эксперты в чекпойнте W4A4 (веса И активации 4 бита). Наш прежний
//! путь считал активации в f32 (W4A16) — он «точнее», но на близких
//! вероятностях давал другой жадный токен, чем оракул vLLM (напр. кейс
//! reasoning_math: «А» против «An», разница логитов ~1).

use crate::weights_map::e4m3_to_f32;

/// Округление f32 → E4M3 (FN, satfinite, round-to-nearest-even).
pub fn f32_to_e4m3(v: f32) -> u8 {
    if v <= 0.0 {
        return if v == 0.0 { 0 } else { 0x80 };
    }
    if v.is_nan() {
        return 0x7f;
    }
    if v >= 448.0 {
        return 0x7e;
    }
    let bits = v.to_bits();
    let exp = ((bits >> 23) & 0xff) as i32;
    let mant = bits & 0x7fffff;
    // Субнормали E4M3: шаг 2^-9.
    if exp < 127 - 6 {
        let q = (v * 512.0).round_ties_even() as u32;
        return if q >= 8 { 0x08 } else { q as u8 };
    }
    let e4 = (exp - 120) as u32; // bias 7
    let mut code = (e4 << 3) | (mant >> 20);
    let rem = mant & 0xfffff;
    let half = 0x80000;
    if rem > half || (rem == half && (code & 1) == 1) {
        code += 1;
    }
    if code > 0x7e {
        code = 0x7e; // satfinite: выше 448 → 448 (0x7f — NaN)
    }
    code as u8
}

/// Ближайшее к `v` значение сетки E2M1 {0, ±.5, ±1, ±1.5, ±2, ±3, ±4, ±6},
/// round-to-nearest-even, satfinite — арифметика cvt.rn.satfinite.e2m1x2.f32.
pub fn e2m1_round(v: f32) -> f32 {
    const LUT: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let m = v.abs();
    let code = (m > 0.25) as u8
        + (m >= 0.75) as u8
        + (m > 1.25) as u8
        + (m >= 1.75) as u8
        + (m > 2.5) as u8
        + (m >= 3.5) as u8
        + (m > 5.0) as u8;
    let val = LUT[code as usize];
    if v.is_sign_negative() {
        -val
    } else {
        val
    }
}

/// Фейк-квант строки активаций NVFP4 с заданным input_scale (per-tensor
/// статический глобальный масштаб из чекпойнта): возвращает деквантированные
/// значения `code · sf · input_scale` (длина кратна 16).
pub fn nvfp4_act_fake_quant_row(x: &[f32], input_scale: f32) -> Vec<f32> {
    assert!(x.len().is_multiple_of(16), "длина {} не кратна 16", x.len());
    let global = 1.0f32 / input_scale;
    let inv6 = 1.0f32 / 6.0f32;
    let mut out = vec![0.0f32; x.len()];
    for (ci, chunk) in x.chunks_exact(16).enumerate() {
        let amax = chunk.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
        let sf_code = f32_to_e4m3(global * (amax * inv6));
        let sf_f = e4m3_to_f32(sf_code);
        if sf_f == 0.0 {
            continue;
        }
        let out_scale = 1.0f32 / (sf_f * (1.0f32 / global));
        let dq = sf_f * input_scale;
        for (i, &v) in chunk.iter().enumerate() {
            out[ci * 16 + i] = e2m1_round(v * out_scale) * dq;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn e4m3_rounding_table() {
        for b in 0u8..=0x7e {
            let f = e4m3_to_f32(b);
            assert_eq!(f32_to_e4m3(f), b, "round-trip code {b:#x} ({f})");
        }
        assert_eq!(f32_to_e4m3(448.0), 0x7e);
        assert_eq!(f32_to_e4m3(1e9), 0x7e);
        assert_eq!(f32_to_e4m3(0.0), 0);
        // 0.5 ulp субнормали → чётный код
        assert_eq!(f32_to_e4m3(0.5 * 2f32.powi(-9)), 0);
        assert_eq!(f32_to_e4m3(1.5 * 2f32.powi(-9)), 0x02);
        assert_eq!(f32_to_e4m3(2.5 * 2f32.powi(-9)), 0x02);
    }

    #[test]
    fn e2m1_rounding_thresholds() {
        assert_eq!(e2m1_round(0.24), 0.0);
        assert_eq!(e2m1_round(0.25), 0.0);
        assert_eq!(e2m1_round(0.26), 0.5);
        assert_eq!(e2m1_round(0.75), 1.0);
        assert_eq!(e2m1_round(1.25), 1.0);
        assert_eq!(e2m1_round(1.26), 1.5);
        assert_eq!(e2m1_round(1.75), 2.0);
        assert_eq!(e2m1_round(2.5), 2.0);
        assert_eq!(e2m1_round(3.5), 4.0);
        assert_eq!(e2m1_round(5.0), 4.0);
        assert_eq!(e2m1_round(5.1), 6.0);
        assert_eq!(e2m1_round(100.0), 6.0);
        assert_eq!(e2m1_round(-1.26), -1.5);
    }

    #[test]
    fn fake_quant_block_matches_definition() {
        // input_scale = 1/448*6/amax_expected? Возьмём input_scale так, чтобы
        // global_scale=1/input_scale=448*6/6=448: амплитуды до 6.
        let input_scale = 6.0 / (448.0 * 6.0);
        let x: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) * 0.4).collect();
        let q = nvfp4_act_fake_quant_row(&x, input_scale);
        // значения на сетке E2M1 * dq (dq = sf * input_scale)
        for (a, b) in x.iter().zip(&q) {
            // E2M1: шаг ~25-33% от значения; ошибка кванта не больше полушага
            assert!((a - b).abs() <= a.abs() * 0.3 + 0.05, "{a} vs {b}");
        }
        // нулевой вход даёт нулевой блок (sf=0)
        let z = nvfp4_act_fake_quant_row(&[0.0f32; 16], input_scale);
        assert!(z.iter().all(|&v| v == 0.0));
    }
}
