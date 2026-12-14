//! Эмбеддинги из УПАКОВАННОЙ (IQ3_S) таблицы: gather строк с деквантом на лету.
//!
//! Зачем: `token_embd.weight` боевой Inkling — 201024×2304. В f32 это 1,85 ГБ
//! на ПЕРВОМ шарде конвейера, и S21 (8 ГБ) на сборке такого шарда трижды ушёл
//! в ребут (04.12). В IQ3_S та же таблица — ~199 МБ; строка деквантуется
//! по 256-весовым блокам тем же кодом, что GEMV (`iq3s.rs`), поэтому вторая
//! копия раскладки не заводится — формула блока здесь ровно одна.
//!
//! Зовётся из `Backend::embedding_quant` (OpenCL), когда таблица загружена
//! через `from_quantized`/`from_cpu_packed` и лежит в VRAM как есть.

use super::Ocl;
use super::tensor::OclTensor;
use crate::weights_map::IQ3S_GRID;
use std::ffi::c_void;

const SRC: &str = r#"
// f16 -> f32 без cl_khr_fp16 (Mali-расширения не везде включены)
static inline float f16f(uint h) {
    const uint sign = (h & 0x8000u) << 16;
    const uint exp  = (h >> 10) & 0x1Fu;
    const uint mant = h & 0x3FFu;
    uint bits;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int e = -1;
            uint m = mant;
            do { m <<= 1; e++; } while ((m & 0x400u) == 0u);
            bits = sign | ((uint)(127 - 15 - e) << 23) | ((m & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return as_float(bits);
}

// y[r, k] = deq(W[idx[r], k]); W — IQ3_S (110 Б / 256 весов), строка bpr*110 Б.
// Один поток на элемент (T строк × K — это единицы тысяч, не горячий путь).
__kernel void gather_rows_iq3s(__global const ulong* IQ3S_GRID,
                               __global const uchar* W,
                               __global const int* idx,
                               __global float* y,
                               const int rows, const int K, const int bpr)
{    const int gid = get_global_id(0);
    if (gid >= rows * K) return;
    const int r = gid / K;
    const int k = gid - r * K;
    const int row = idx[r];
    const int nb = bpr * 110;
    const __global uchar* rowp = W + (size_t)row * (size_t)nb;
    // Раскладка элемента внутри блока — как в scalar-ветке iq3s_gemv:
    // blk = k>>8, gi = (k&255)>>3 (группа из 8), j = k&7 (вес в группе).
    const int blk = k >> 8;
    const int gi  = (k & 255) >> 3;
    const int j   = k & 7;
    const __global uchar* b = rowp + (size_t)blk * 110;
    const int g64 = gi >> 3;
    const int hf  = (gi >> 2) & 1;
    const int l   = gi & 3;
    const uint hqv = (uint)b[66 + 2 * g64 + hf];
    const int scv = (hf == 0) ? (int)(b[106 + g64] & 0xFu)
                              : (int)(b[106 + g64] >> 4);
    const float db = f16f((uint)b[0] | ((uint)b[1] << 8)) * (float)(1 + 2 * scv);
    const int base = g64 * 16 + hf * 8 + 2 * l;
    const uint sb = (uint)b[74 + g64 * 8 + hf * 4 + l];
    uint gidx;
    int bytepos;
    if (j < 4) {
        gidx = (uint)b[2 + base] | ((hqv << (8 - 2 * l)) & 256u);
        bytepos = j;
    } else {
        gidx = (uint)b[2 + base + 1] | ((hqv << (7 - 2 * l)) & 256u);
        bytepos = j - 4;
    }
    const ulong v = IQ3S_GRID[gidx];
    const float mag = (float)((v >> (8 * bytepos)) & 0xFFu);
    const float sgn = ((sb >> j) & 1u) ? -1.0f : 1.0f;
    y[gid] = db * mag * sgn;
}

// y[r, k] = deq(W[idx[r], k]); W — Q8_0 (34 Б / 32 веса: d f16 + 32 int8).
// Именно Q8_0 у боевой Inkling-таблицы token_embd (поймано 04.12:
// «embedding_quant: формат 1 не поддержан» — IQ3_S был только у экспертов).
__kernel void gather_rows_q8_0(__global const uchar* W,
                               __global const int* idx,
                               __global float* y,
                               const int rows, const int K, const int bpr)
{
    const int gid = get_global_id(0);
    if (gid >= rows * K) return;
    const int r = gid / K;
    const int k = gid - r * K;
    const int row = idx[r];
    const __global uchar* rowp = W + (size_t)row * (size_t)(bpr * 34);
    const __global uchar* b = rowp + (size_t)(k >> 5) * 34;
    const float d = f16f((uint)b[0] | ((uint)b[1] << 8));
    const float q = (float)((char)b[2 + (k & 31)]);
    y[gid] = d * q;
}
"#;

/// Gather строк упакованной IQ3_S-таблицы: `y[r, :] = deq(W[idx[r], :])`.
/// `bpr` — блоков на строку (row_bytes / 110). Всё на устройстве: на хост
/// уходят только индексы (вход промпта), как и у f32-варианта.
#[allow(clippy::too_many_arguments)]
pub fn gather_rows_iq3s(
    o: &Ocl,
    idx: &OclTensor,
    packed: &OclTensor,
    y: &OclTensor,
    rows: usize,
    cols: usize,
    bpr: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "gather_rows_iq3s")?;
    let gridb = o.buffer(IQ3S_GRID.as_slice(), false)?;
    let (r, c, bp) = (rows as i32, cols as i32, bpr as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 7] = [
        (sz, &gridb as *const _ as *const _),
        (sz, &packed.buf as *const _ as *const _),
        (sz, &idx.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &r as *const _ as *const _),
        (std::mem::size_of::<i32>(), &c as *const _ as *const _),
        (std::mem::size_of::<i32>(), &bp as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let gws = (rows * cols).max(1).div_ceil(64) * 64;
    o.run(kern, gws, 64)
}

/// Gather строк упакованной Q8_0-таблицы: `y[r, :] = deq(W[idx[r], :])`.
/// `bpr` — блоков на строку (row_bytes / 34).
pub fn gather_rows_q8_0(
    o: &Ocl,
    idx: &OclTensor,
    packed: &OclTensor,
    y: &OclTensor,
    rows: usize,
    cols: usize,
    bpr: usize,
) -> Result<(), String> {
    let prog = o.program(SRC)?;
    let kern = o.kernel(prog, "gather_rows_q8_0")?;
    let (r, c, bp) = (rows as i32, cols as i32, bpr as i32);
    let sz = std::mem::size_of::<super::ClMem>();
    let args: [(usize, *const c_void); 6] = [
        (sz, &packed.buf as *const _ as *const _),
        (sz, &idx.buf as *const _ as *const _),
        (sz, &y.buf as *const _ as *const _),
        (std::mem::size_of::<i32>(), &r as *const _ as *const _),
        (std::mem::size_of::<i32>(), &c as *const _ as *const _),
        (std::mem::size_of::<i32>(), &bp as *const _ as *const _),
    ];
    o.set_args(kern, &args)?;
    let gws = (rows * cols).max(1).div_ceil(64) * 64;
    o.run(kern, gws, 64)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::opencl::iq3s::Iq3sMatrix;
    use crate::weights_map::dequant_iq3_s;

    /// gather из упакованной таблицы == построчный хостовый деквант.
    #[test]
    fn opencl_gather_rows_iq3s_matches_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (v, k) = (16usize, 512usize);
        let mat = Iq3sMatrix::pseudo_random(v, k, 0x5EED);
        let rb = (k / 256) * 110;
        let want: Vec<Vec<f32>> = (0..v)
            .map(|r| dequant_iq3_s(&mat.data[r * rb..(r + 1) * rb]))
            .collect();
        let table = o.upload_bytes(&mat.data).expect("upload таблицы");
        let idx_host: Vec<i32> = vec![3, 0, 15];
        let idx = o.alloc(idx_host.len(), 4).expect("idx");
        o.write_buf(&idx, &idx_host).expect("write idx");
        let rows = idx_host.len();
        let y = o.alloc(rows * k, 4).expect("y");
        gather_rows_iq3s(&o, &idx, &table, &y, rows, k, k / 256).expect("gather");
        let mut got = vec![0f32; rows * k];
        o.read(y.buf, &mut got).expect("read y");
        let mut max_abs = 0f32;
        for (r, &row) in idx_host.iter().enumerate() {
            for c in 0..k {
                max_abs = max_abs.max((got[r * k + c] - want[row as usize][c]).abs());
            }
        }
        eprintln!("gather_rows_iq3s: max|Δ|={max_abs:.3e}");
        assert!(max_abs < 1e-3, "деквант при gather расходится: {max_abs}");
    }

    /// Q8_0-gather: значение = f16(d) * int8(q), блок 34 Б / 32 веса.
    #[test]
    fn opencl_gather_rows_q8_0_matches_reference() {
        let o = match Ocl::new() {
            Ok(o) => o,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (v, k) = (8usize, 64usize);
        let bpr = k / 32;
        let mut data = vec![0u8; v * bpr * 34];
        let mut want = vec![vec![0f32; k]; v];
        for (r, row) in want.iter_mut().enumerate() {
            for b in 0..bpr {
                let off = (r * bpr + b) * 34;
                data[off] = 0x00; // f16 = 0.5
                data[off + 1] = 0x38;
                for j in 0..32 {
                    let q = ((r * 7 + b * 13 + j) % 251) as i32 - 125;
                    data[off + 2 + j] = (q as i8) as u8;
                    row[b * 32 + j] = 0.5 * q as f32;
                }
            }
        }
        let table = o.upload_bytes(&data).expect("upload таблицы");
        let idx_host: Vec<i32> = vec![5, 0, 7];
        let idx = o.alloc(idx_host.len(), 4).expect("idx");
        o.write_buf(&idx, &idx_host).expect("write idx");
        let rows = idx_host.len();
        let y = o.alloc(rows * k, 4).expect("y");
        gather_rows_q8_0(&o, &idx, &table, &y, rows, k, bpr).expect("gather");
        let mut got = vec![0f32; rows * k];
        o.read(y.buf, &mut got).expect("read y");
        let mut max_abs = 0f32;
        for (r, &row) in idx_host.iter().enumerate() {
            for c in 0..k {
                max_abs = max_abs.max((got[r * k + c] - want[row as usize][c]).abs());
            }
        }
        eprintln!("gather_rows_q8_0: max|Δ|={max_abs:.3e}");
        assert!(max_abs < 1e-6, "Q8_0 gather расходится: {max_abs}");
    }

    /// Production-путь: from_quantized (упакованная таблица) + трейт-метод
    /// embedding_quant. Ловит рассинхрон диспетчеризации: 04.12 на боевом
    /// первом шарде паника шла из `embedding` (f32-gather) по упакованной
    /// таблице — значит трейт уходил в дефолт, а не в OpenCL-реализацию.
    #[test]
    fn opencl_backend_embedding_quant_dispatch() {
        use crate::backend::Backend;
        let b = match crate::opencl::backend::OclBackend::new() {
            Ok(b) => b,
            Err(e) => {
                eprintln!("OpenCL недоступен ({e}) — тест пропущен");
                return;
            }
        };
        let (v, k) = (32usize, 512usize);
        let mat = Iq3sMatrix::pseudo_random(v, k, 0xB0B);
        let table = b
            .from_quantized(&mat.data, vec![v, k], crate::dtype::WeightFormat::Iq3S)
            .expect("from_quantized");
        assert!(table.is_ocl_packed(), "таблица должна остаться упакованной");
        let rb = (k / 256) * 110;
        let want: Vec<Vec<f32>> = (0..v)
            .map(|r| dequant_iq3_s(&mat.data[r * rb..(r + 1) * rb]))
            .collect();
        let idx_host: Vec<u32> = vec![7, 1, 31];
        let y = b.zeros(vec![idx_host.len(), k]).expect("zeros");
        b.embedding_quant(&idx_host, &table, &y)
            .expect("embedding_quant через трейт");
        let got = b.to_cpu_f32(&y).expect("to_cpu_f32");
        let mut max_abs = 0f32;
        for (r, &row) in idx_host.iter().enumerate() {
            for c in 0..k {
                max_abs = max_abs.max((got[r * k + c] - want[row as usize][c]).abs());
            }
        }
        eprintln!("embedding_quant(dispatch): max|Δ|={max_abs:.3e}");
        assert!(max_abs < 1e-3, "трейт-путь расходится: {max_abs}");
    }
}
