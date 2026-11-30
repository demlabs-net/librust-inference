//! Дисковый тир экспертов MoE (по образцу Swiftlet / PR #33248).
//!
//! Эксперт слоя — непрерывный блоб `out_rows × row_bytes` в GGUF-файле.
//! В память поднимаются только выбранные роутером эксперты: `pread`
//! (`File::read_at`) фиксированного блоба в staging-буфер, затем upload в
//! VRAM-слот. **Без mmap** — на флеше mmap даёт случайные чтения и деградацию
//! (решение пользователя 30.11.2026).
//!
//! Кэш — LRU фиксированной ёмкости (число слотов = бюджет / размер блоба).
//! Ядру отдаётся карта `E2S` (эксперт → слот) и компактный буфер слотов;
//! отсутствие кэша (фикстура, CUDA) означает identity-карту и полный буфер.

use std::fs::File;
use std::os::unix::fs::FileExt;
use std::sync::Arc;

/// Что нужно сделать перед запуском ядра: какие блобы догрузить и какая карта
/// «эксперт → слот» актуальна.
#[derive(Debug, PartialEq, Eq)]
pub struct Plan {
    /// длина = n_experts; `-1` — эксперт не резидент (в план не должен попадать)
    pub e2s: Vec<i32>,
    /// (слот, эксперт) — блобы, которые надо прочитать и загрузить в слот
    pub loads: Vec<(usize, usize)>,
    /// попали ли все запрошенные эксперты в кэш без вытеснения
    pub all_hits: bool,
}

/// Откуда берутся блобы: файл (боевой GGUF, pread) или уже загруженные байты
/// (фикстура/тесты). Оба варианта читаются одинаково — одним куском по offset.
pub enum Source {
    File { file: Arc<File>, base: u64 },
    Mem { data: Arc<Vec<u8>>, base: usize },
}

impl Source {
    fn read_at(&self, off: u64, buf: &mut [u8]) -> Result<(), String> {
        match self {
            Source::File { file, base } => file
                .read_exact_at(buf, base + off)
                .map_err(|e| format!("pread по {}: {e}", base + off)),
            Source::Mem { data, base } => {
                let s = *base + off as usize;
                if s + buf.len() > data.len() {
                    return Err(format!(
                        "Mem-источник: {s}+{} за концом {}",
                        buf.len(),
                        data.len()
                    ));
                }
                buf.copy_from_slice(&data[s..s + buf.len()]);
                Ok(())
            }
        }
    }
}

/// Дисковый тир: источник блобов + раскладка + LRU-слоты.
pub struct ExpertStore {
    src: Source,
    row_bytes: usize,
    out_rows: usize,
    n_experts: usize,
    /// слоты: (эксперт, тик последнего использования)
    slots: Vec<Option<(usize, u64)>>,
    /// данные резидентных блобов на хосте (для сборки буфера слотов без
    /// повторных pread); индекс — слот
    host: Vec<Option<Vec<u8>>>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
}

impl ExpertStore {
    /// Боевой путь: блобы читаются pread из файла по `base + e·blob`.
    pub fn new(
        file: Arc<File>,
        base: u64,
        out_rows: usize,
        row_bytes: usize,
        n_experts: usize,
        slots: usize,
    ) -> Result<Self, String> {
        Self::with_source(
            Source::File { file, base },
            out_rows,
            row_bytes,
            n_experts,
            slots,
        )
    }

    /// Тесты/фикстуры: блобы берутся из уже загруженных байтов.
    pub fn from_mem(
        data: Arc<Vec<u8>>,
        base: usize,
        out_rows: usize,
        row_bytes: usize,
        n_experts: usize,
        slots: usize,
    ) -> Result<Self, String> {
        Self::with_source(
            Source::Mem { data, base },
            out_rows,
            row_bytes,
            n_experts,
            slots,
        )
    }

    pub fn with_source(
        src: Source,
        out_rows: usize,
        row_bytes: usize,
        n_experts: usize,
        slots: usize,
    ) -> Result<Self, String> {
        if slots == 0 || out_rows == 0 || row_bytes == 0 || n_experts == 0 {
            return Err("ExpertStore: пустые параметры".into());
        }
        Ok(Self {
            src,
            row_bytes,
            out_rows,
            n_experts,
            slots: vec![None; slots],
            host: vec![None; slots],
            tick: 0,
            hits: 0,
            misses: 0,
        })
    }

    /// Байт на одного эксперта (блоб целиком — то, что читается одним pread).
    pub fn blob_bytes(&self) -> usize {
        self.out_rows * self.row_bytes
    }

    /// Сколько слотов и сколько экспертов.
    pub fn cap(&self) -> (usize, usize) {
        (self.slots.len(), self.n_experts)
    }

    fn slot_of(&self, e: usize) -> Option<usize> {
        self.slots
            .iter()
            .position(|s| matches!(s, Some((x, _)) if *x == e))
    }

    /// Свободный слот или жертва LRU.
    fn alloc_slot(&mut self) -> usize {
        if let Some(i) = self.slots.iter().position(|s| s.is_none()) {
            return i;
        }
        let (mut best, mut best_tick) = (0usize, u64::MAX);
        for (i, s) in self.slots.iter().enumerate() {
            if let Some((_, t)) = s
                && *t < best_tick
            {
                best_tick = *t;
                best = i;
            }
        }
        best
    }

    /// Привести набор экспертов (в порядке ids) в кэш. Возвращает план загрузки.
    /// `ids` — эксперты, которые выбрал роутер (могут повторяться).
    pub fn plan(&mut self, ids: &[i32]) -> Result<Plan, String> {
        self.tick += 1;
        let mut loads = Vec::new();
        let mut all_hits = true;
        // ёмкость кэша обязана покрывать число РАЗНЫХ экспертов на вызов,
        // иначе собственный LRU вытеснит только что загруженного
        let mut distinct: Vec<usize> = Vec::new();
        for &id in ids {
            if id < 0 || id as usize >= self.n_experts {
                return Err(format!("ExpertStore: id={id} вне [0, {})", self.n_experts));
            }
            if !distinct.contains(&(id as usize)) {
                distinct.push(id as usize);
            }
        }
        if distinct.len() > self.slots.len() {
            return Err(format!(
                "ExpertStore: на вызов {} разных экспертов, а слотов {} — увеличь бюджет",
                distinct.len(),
                self.slots.len()
            ));
        }
        for &id in ids {
            let e = id as usize;
            if let Some(slot) = self.slot_of(e) {
                self.hits += 1;
                self.slots[slot] = Some((e, self.tick));
                continue;
            }
            self.misses += 1;
            all_hits = false;
            let slot = self.alloc_slot();
            // pread фиксированного блоба сразу в host-кэш слота
            let n = self.blob_bytes();
            let mut buf = vec![0u8; n];
            self.read_blob(e, &mut buf)?;
            self.host[slot] = Some(buf);
            self.slots[slot] = Some((e, self.tick));
            if !loads.iter().any(|&(_, x)| x == e) {
                loads.push((slot, e));
            }
        }
        let mut e2s = vec![-1i32; self.n_experts];
        for (i, s) in self.slots.iter().enumerate() {
            if let Some((e, _)) = s {
                e2s[*e] = i as i32;
            }
        }
        Ok(Plan {
            e2s,
            loads,
            all_hits,
        })
    }

    /// Собрать содержимое буфера слотов (слот × блоб) из host-кэша: один
    /// upload на вызов, без повторных pread резидентов. Пустые слоты — нули.
    pub fn slots_bytes(&self) -> Vec<u8> {
        let n = self.blob_bytes();
        let mut out = vec![0u8; self.slots.len() * n];
        for (i, h) in self.host.iter().enumerate() {
            if let Some(b) = h {
                out[i * n..(i + 1) * n].copy_from_slice(b);
            }
        }
        out
    }

    /// Прочитать блоб эксперта `e` в `buf` (длина — `blob_bytes()`), одним
    /// чтением по offset (pread для файла, срез для Mem).
    pub fn read_blob(&self, e: usize, buf: &mut [u8]) -> Result<(), String> {
        let n = self.blob_bytes();
        if buf.len() != n {
            return Err(format!("read_blob: буфер {} против {n}", buf.len()));
        }
        self.src
            .read_at((e * n) as u64, buf)
            .map_err(|e2| format!("эксперт {e}: {e2}"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    /// Файл из `n` блобов; байт блоба `e` с индексом `i` = (e*31 + i) & 0xFF.
    fn fake_file(n: usize, blob: usize) -> (Arc<File>, std::path::PathBuf) {
        let p =
            std::env::temp_dir().join(format!("ri-experts-{}-{n}-{blob}.bin", std::process::id()));
        let mut f = File::create(&p).unwrap();
        let mut data = vec![0u8; n * blob];
        for e in 0..n {
            for i in 0..blob {
                data[e * blob + i] = ((e * 31 + i) & 0xFF) as u8;
            }
        }
        f.write_all(&data).unwrap();
        f.sync_all().unwrap();
        (Arc::new(File::open(&p).unwrap()), p)
    }

    #[test]
    fn store_pread_and_lru() {
        let (rows, rb, n) = (4usize, 8usize, 6usize);
        let blob = rows * rb;
        let (file, path) = fake_file(n, blob);
        let mut st = ExpertStore::new(file, 0, rows, rb, n, 2).unwrap();
        assert_eq!(st.blob_bytes(), blob);

        // два эксперта влезают
        let p = st.plan(&[1, 3]).unwrap();
        assert!(p.all_hits == false);
        assert_eq!(p.loads.len(), 2);
        assert_eq!(p.e2s[1] >= 0 && p.e2s[3] >= 0, true);
        let mut buf = vec![0u8; blob];
        for (slot, e) in &p.loads {
            st.read_blob(*e, &mut buf).unwrap();
            for i in 0..blob {
                assert_eq!(
                    buf[i],
                    ((e * 31 + i) & 0xFF) as u8,
                    "эксперт {e} слот {slot}"
                );
            }
        }
        // повтор — всё из кэша
        let before = st.hits;
        let p2 = st.plan(&[3, 1]).unwrap();
        assert!(p2.all_hits);
        assert!(p2.loads.is_empty());
        assert_eq!(st.hits, before + 2);
        // третий эксперт вытесняет LRU (1 использовался раньше 3? нет — 3 последний)
        let p3 = st.plan(&[5]).unwrap();
        assert_eq!(p3.loads.len(), 1);
        let evicted = p3.loads[0].1;
        assert_eq!(evicted, 5);
        // один из прежних вытеснен
        let resident = p3.e2s.iter().filter(|&&x| x >= 0).count();
        assert_eq!(resident, 2);
        let _ = std::fs::remove_file(path);
    }

    /// Ёмкость обязана покрывать число разных экспертов на вызов, а буфер
    /// слотов — содержать именно блобы резидентов в их слотах.
    #[test]
    fn store_capacity_guard_and_slots_bytes() {
        let (rows, rb, n) = (2usize, 4usize, 4usize);
        let blob = rows * rb;
        let (file, path) = fake_file(n, blob);
        let mut small = ExpertStore::new(file.clone(), 0, rows, rb, n, 2).unwrap();
        let err = small.plan(&[0, 1, 2]).unwrap_err();
        assert!(err.contains("увеличь бюджет"), "{err}");

        let mut st = ExpertStore::new(file, 0, rows, rb, n, 3).unwrap();
        let p = st.plan(&[0, 2, 3]).unwrap();
        assert!(p.loads.len() == 3);
        let sb = st.slots_bytes();
        assert_eq!(sb.len(), 3 * blob);
        for (slot, e) in &p.loads {
            for i in 0..blob {
                assert_eq!(
                    sb[slot * blob + i],
                    ((e * 31 + i) & 0xFF) as u8,
                    "слот {slot} эксперт {e}"
                );
            }
        }
        // третий вызов: эксперт 1 вытесняет самый старый слот, буфер обновляется
        let p2 = st.plan(&[1]).unwrap();
        assert_eq!(p2.loads.len(), 1);
        let (slot, e) = p2.loads[0];
        assert_eq!(e, 1);
        let sb2 = st.slots_bytes();
        for i in 0..blob {
            assert_eq!(sb2[slot * blob + i], ((e * 31 + i) & 0xFF) as u8);
        }
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn store_rejects_bad_ids() {
        let (file, path) = fake_file(2, 8);
        let mut st = ExpertStore::new(file, 0, 2, 4, 2, 1).unwrap();
        assert!(st.plan(&[2]).is_err());
        assert!(st.plan(&[-1]).is_err());
        let _ = std::fs::remove_file(path);
    }
}
