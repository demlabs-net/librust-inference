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
//!
//! **Горячий набор** (10.12, `INKLING_EXPERT_PIN=N`). Чистый LRU на бою даёт
//! ~1,09 промаха на визит (32 слота), а холодный промах — это чтение 3,4 МБ
//! с флеша: 15–27 мс, т.е. +18–31 мс к визиту Mali (замер 10.12: визит 38 →
//! 55–69 мс). Роутер перекошен: 32 частых эксперта слоя покрывают 84 %
//! активаций, и их выгодно держать постоянно. Слоты `[0, N)` — закреплённые,
//! LRU работает только по остальным. Состав набора считается онлайн: счётчики
//! выборов за окно, в конце окна — топ-N с ограничением на число замен.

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

/// Вызовов `plan()` в окне учёта горячего набора: 128 визитов слоя — за это
/// время каждый эксперт слоя выбирается в среднем 8 раз, частые — 30–40.
const PIN_WINDOW: usize = 128;
/// Сколько экспертов горячего набора могут смениться за одно окно (кроме
/// первого набора): каждая смена — холодный промах, вспышка недопустима.
const PIN_MAX_SWAPS: usize = 8;

/// Дисковый тир: источник блобов + раскладка + LRU-слоты.
pub struct ExpertStore {
    src: Source,
    row_bytes: usize,
    out_rows: usize,
    n_experts: usize,
    /// слоты: (эксперт, тик последнего использования); индексы
    /// `[0, pinned.len())` — закреплённые, остальные — LRU
    slots: Vec<Option<(usize, u64)>>,
    /// блоки, прочитанные в последнем `plan()` (только промахи этого вызова);
    /// индекс — слот, после следующего `plan()` или `take_bytes` — пусто
    host: Vec<Option<Vec<u8>>>,
    tick: u64,
    pub hits: u64,
    pub misses: u64,
    /// размер горячего набора (0 — выключен)
    n_pin: usize,
    /// горячий набор: `pinned[i]` — эксперт в слоте `i`, по возрастанию id
    pinned: Vec<usize>,
    /// выборы эксперта за окно
    counts: Vec<u32>,
    /// вызовов `plan()` с начала окна
    calls: usize,
    /// сколько раз состав горячего набора менялся (диагностика)
    pub repins: u64,
    /// Файл персистентности горячего набора (None — не сохраняем).
    pin_file: Option<std::path::PathBuf>,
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
            n_pin: 0,
            pinned: Vec::new(),
            counts: vec![0; n_experts],
            calls: 0,
            repins: 0,
            pin_file: None,
        })
    }

    /// Включить горячий набор из `n_pin` самых частых экспертов. Громкий
    /// отказ, если закреплять нечего: LRU-слотов должен остаться хотя бы один.
    pub fn with_pin(mut self, n_pin: usize) -> Result<Self, String> {
        if n_pin >= self.slots.len() {
            return Err(format!(
                "INKLING_EXPERT_PIN={n_pin}: нужно меньше числа слотов ({})",
                self.slots.len()
            ));
        }
        self.n_pin = n_pin;
        Ok(self)
    }

    /// Включить персистентность горячего набора: при старте подхватить
    /// сохранённый набор из `path` (если валиден), а при смене набора —
    /// перезаписать его. Убирает холодный старт и вспышку догрузок после
    /// перезапуска inferd.
    pub fn with_pin_persist(mut self, path: std::path::PathBuf) -> Self {
        if self.n_pin > 0 && let Ok(s) = std::fs::read_to_string(&path) {
            let mut ids: Vec<usize> = s
                .split_whitespace()
                .filter_map(|x| x.parse::<usize>().ok())
                .collect();
            ids.sort_unstable();
            // Достаточно непустого подмножества целевого набора: старые
            // полнодиапазонные пины после перехода на EP-срезы содержат
            // только часть горячих экспертов диапазона. Остальные добираются
            // онлайн за окно учёта.
            let valid = !ids.is_empty()
                && ids.len() <= self.n_pin
                && ids.iter().all(|&e| e < self.n_experts)
                && ids.windows(2).all(|w| w[0] != w[1]);
            if valid {
                self.pinned = ids;
            }
        }
        self.pin_file = Some(path);
        self
    }

    fn save_pins(&self) {
        if let Some(p) = &self.pin_file {
            if let Some(dir) = p.parent() {
                let _ = std::fs::create_dir_all(dir);
            }
            let mut s = String::new();
            for e in &self.pinned {
                s.push_str(&format!("{e} "));
            }
            s.push('\n');
            let _ = std::fs::write(p, s);
        }
    }

    /// Состав горячего набора (по возрастанию id; индекс = слот).
    pub fn pinned(&self) -> &[usize] {
        &self.pinned
    }

    /// Начальный набор экспертов для прогрева всех слотов: сначала
    /// закреплённый (если есть), затем остальные по возрастанию id. Ровно
    /// `min(slots, n_experts)` различных id — после `plan(initial_experts())`
    /// все слоты заняты, и первый запрос не читает их с флеша.
    pub fn initial_experts(&self) -> Vec<i32> {
        let mut out: Vec<i32> = self.pinned.iter().map(|&e| e as i32).collect();
        for e in 0..self.n_experts {
            if out.len() >= self.slots.len() {
                break;
            }
            if !out.iter().any(|&x| x == e as i32) {
                out.push(e as i32);
            }
        }
        out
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

    /// Свободный слот (в любой части) или жертва — самый давно не
    /// использовавшийся среди НЕ закреплённых. Если там таких не осталось,
    /// вытесняется закреплённый (вернётся по первому требованию). Жертвой
    /// бывает только «старый» резидент: эксперт, поднятый в этом же вызове
    /// (тик = текущий), не трогается — иначе ядро посчитает без него.
    /// `None` — свободных и старых слотов нет вообще (не бывает: разных
    /// экспертов на вызов не больше слотов).
    fn alloc_slot(&self) -> Option<usize> {
        let first = self.pinned.len();
        // Сначала свободные/старые LRU-слоты ВНЕ закреплённой зоны: иначе
        // не-закреплённый эксперт займёт слот, куда в этом же вызове должен
        // встать закреплённый (важно при старте с загруженным набором).
        if let Some(i) = self.slots.iter().enumerate().skip(first).find_map(|(i, s)| s.is_none().then_some(i)) {
            return Some(i);
        }
        let stale = |from: usize| -> Option<usize> {
            self.slots
                .iter()
                .enumerate()
                .skip(from)
                .filter_map(|(i, s)| s.filter(|(_, t)| *t < self.tick).map(|_| i))
                .min_by_key(|i| self.slots[*i].map_or(u64::MAX, |(_, t)| t))
        };
        stale(first)
            .or_else(|| self.slots.iter().position(|s| s.is_none()))
            .or_else(|| stale(0))
    }

    /// Учёт выборов и пересмотр горячего набора в конце окна. Слоты, чей
    /// закреплённый эксперт сменился, освобождаются — новый загрузится при
    /// первом обращении.
    fn note_usage(&mut self, distinct: &[usize]) {
        if self.n_pin == 0 {
            return;
        }
        for &e in distinct {
            self.counts[e] += 1;
        }
        self.calls += 1;
        if self.calls < PIN_WINDOW {
            return;
        }
        self.calls = 0;
        // Топ по счётчику; при равенстве — меньший id (детерминированно).
        let mut top: Vec<usize> = (0..self.n_experts)
            .filter(|&e| self.counts[e] > 0)
            .collect();
        top.sort_by(|&a, &b| self.counts[b].cmp(&self.counts[a]).then(a.cmp(&b)));
        top.truncate(self.n_pin);
        // Кто входит (по убыванию счётчика) и кто выбывает (по возрастанию).
        let mut join: Vec<usize> = top
            .iter()
            .copied()
            .filter(|e| !self.pinned.contains(e))
            .collect();
        let mut out: Vec<usize> = self
            .pinned
            .iter()
            .copied()
            .filter(|e| !top.contains(e))
            .collect();
        out.sort_by(|&a, &b| self.counts[a].cmp(&self.counts[b]).then(a.cmp(&b)));
        let mut next: Vec<usize> = self
            .pinned
            .iter()
            .copied()
            .filter(|e| top.contains(e))
            .collect();
        let first = self.pinned.is_empty();
        let room = (self.n_pin - next.len()) + out.len();
        let n = join
            .len()
            .min(room)
            .min(if first { usize::MAX } else { PIN_MAX_SWAPS });
        next.extend(join.drain(..n));
        next.sort_unstable();
        if next != self.pinned {
            for (i, s) in self.slots.iter_mut().enumerate() {
                if next.get(i) != self.pinned.get(i) {
                    *s = None;
                    self.host[i] = None;
                }
            }
            self.pinned = next;
            self.repins += 1;
            self.save_pins();
        }
        // История тает: счётчики делятся пополам — дрейф виден за 1–2 окна.
        for c in self.counts.iter_mut() {
            *c >>= 1;
        }
    }

    /// Привести набор экспертов (в порядке ids) в кэш. Возвращает план загрузки.
    /// `ids` — эксперты, которые выбрал роутер (могут повторяться).
    pub fn plan(&mut self, ids: &[i32]) -> Result<Plan, String> {
        self.tick += 1;
        // Буферы промахов живут один вызов: предыдущие уже залиты в устройство.
        self.host.iter_mut().for_each(|h| *h = None);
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
        self.note_usage(&distinct);
        // Сначала раздаём слоты (LRU-состояние должно меняться
        // последовательно), затем читаем блобы. Чтения с флеша независимы —
        // на холодном старте в одном вызове бывает 4–16 промахов, и
        // последовательные pread'ы складываются в десятки секунд. Читаем
        // параллельно (до 4 потоков; File::read_at потокобезопасен).
        let mut pending: Vec<(usize, usize)> = Vec::new();
        for &id in ids {
            let e = id as usize;
            if let Some(slot) = self.slot_of(e) {
                self.hits += 1;
                self.slots[slot] = Some((e, self.tick));
                continue;
            }
            self.misses += 1;
            all_hits = false;
            // закреплённый всегда живёт в «своём» слоте — по рангу в наборе;
            // если тот занят экспертом из этого же вызова — берём любой
            let rank = self.pinned.iter().position(|&x| x == e);
            let slot = match rank {
                Some(r) if !self.slots[r].is_some_and(|(_, t)| t == self.tick) => r,
                _ => self.alloc_slot().ok_or_else(|| {
                    format!(
                        "ExpertStore: некуда положить эксперта {e} (слотов {}, разных {}) — \
                         увеличьте INKLING_EXPERT_SLOTS",
                        self.slots.len(),
                        distinct.len()
                    )
                })?,
            };
            self.slots[slot] = Some((e, self.tick));
            pending.push((slot, e));
            if !loads.iter().any(|&(_, x)| x == e) {
                loads.push((slot, e));
            }
        }
        let n = self.blob_bytes();
        if pending.len() == 1 {
            let (slot, e) = pending[0];
            let mut buf = vec![0u8; n];
            self.read_blob(e, &mut buf)?;
            self.host[slot] = Some(buf);
        } else if pending.len() > 1 {
            let nthreads = pending.len().min(4);
            let per = pending.len().div_ceil(nthreads);
            let src = &self.src;
            let mut results: Vec<Result<Vec<(usize, Vec<u8>)>, String>> = Vec::new();
            std::thread::scope(|sc| {
                let mut hs = Vec::new();
                for chunk in pending.chunks(per) {
                    hs.push(sc.spawn(move || -> Result<Vec<(usize, Vec<u8>)>, String> {
                        let mut out = Vec::with_capacity(chunk.len());
                        for &(slot, e) in chunk {
                            let mut buf = vec![0u8; n];
                            src.read_at((e * n) as u64, &mut buf)
                                .map_err(|e2| format!("эксперт {e}: {e2}"))?;
                            out.push((slot, buf));
                        }
                        Ok(out)
                    }));
                }
                for h in hs {
                    results.push(h.join().unwrap_or_else(|_| {
                        Err("ExpertStore: поток чтения экспертов упал".into())
                    }));
                }
            });
            for part in results {
                for (slot, buf) in part? {
                    self.host[slot] = Some(buf);
                }
            }
        }
        let mut e2s = vec![-1i32; self.n_experts];
        for (i, s) in self.slots.iter().enumerate() {
            if let Some((e, _)) = s {
                e2s[*e] = i as i32;
            }
        }
        // Каждый запрошенный эксперт обязан оказаться резидентным: иначе
        // ядро тихо посчитает без него.
        if let Some(id) = ids.iter().find(|&&id| e2s[id as usize] < 0) {
            return Err(format!(
                "ExpertStore: эксперт {id} вытеснен в том же вызове (слотов {}, разных {}) — \
                 увеличьте INKLING_EXPERT_SLOTS",
                self.slots.len(),
                distinct.len()
            ));
        }
        Ok(Plan {
            e2s,
            loads,
            all_hits,
        })
    }

    /// Байты, прочитанные для слота `slot` в ПОСЛЕДНЕМ `plan()` (промах):
    /// их и заливаем в устройство — второй pread не нужен. Буфер переезжает
    /// к вызывающему: до следующего `plan()` стор его не держит (10.12 —
    /// иначе тир занимал вдвое больше памяти).
    pub fn take_bytes(&mut self, slot: usize) -> Option<Vec<u8>> {
        self.host.get_mut(slot).and_then(|h| h.take())
    }

    /// Сбросить резидентов: их больше нет в буфере слотов устройства.
    pub fn invalidate(&mut self) {
        self.slots.iter_mut().for_each(|s| *s = None);
        self.host.iter_mut().for_each(|h| *h = None);
    }

    /// Собрать буфер слотов (слот × блоб) из блоков последнего `plan()`:
    /// один upload на вызов. Остальное — нули: резиденты прежних вызовов в
    /// устройстве и так на месте, а после `invalidate()` они перечитаются.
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

    /// Прогрев: initial_experts заполняет все слоты валидными id, а ближайший
    /// plan по ним не читает ни одного блоба и видит их резидентными.
    #[test]
    fn initial_experts_preloads_all_slots() {
        let (rows, rb, n) = (2usize, 4usize, 6usize);
        let blob = rows * rb;
        let (file, path) = fake_file(n, blob);
        let mut st = ExpertStore::new(file, 0, rows, rb, n, 4).unwrap();
        let ids = st.initial_experts();
        assert_eq!(ids.len(), 4);
        assert!(ids.windows(2).all(|w| w[0] < w[1]), "{ids:?}");
        let p = st.plan(&ids).unwrap();
        assert_eq!(p.loads.len(), 4);
        assert!(p.e2s.iter().filter(|&&x| x >= 0).count() == 4);
        // Слоты заняты; повторный plan по подмножеству — одни попадания.
        let p2 = st.plan(&ids[..2]).unwrap();
        assert!(p2.all_hits, "{p2:?}");
        assert!(p2.loads.is_empty());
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

    /// Источник в памяти: `slots` слотов, горячий набор из `pin`.
    fn mem_store(n: usize, slots: usize, pin: usize) -> ExpertStore {
        let (rows, rb) = (2usize, 4usize);
        ExpertStore::from_mem(Arc::new(vec![0u8; n * rows * rb]), 0, rows, rb, n, slots)
            .unwrap()
            .with_pin(pin)
            .unwrap()
    }

    /// Одно окно учёта: в каждом вызове — `hot` и `cold` экспертов из остальных.
    fn run_window(st: &mut ExpertStore, hot: &[usize], cold: usize) {
        let rest: Vec<usize> = (0..st.n_experts).filter(|e| !hot.contains(e)).collect();
        for i in 0..PIN_WINDOW {
            let mut ids: Vec<i32> = hot.iter().map(|&e| e as i32).collect();
            for j in 0..cold {
                ids.push(rest[(i + j) % rest.len()] as i32);
            }
            if let Err(e) = st.plan(&ids) {
                panic!(
                    "вызов {i}: ids={ids:?} до вызова slots={:?} pinned={:?}: {e}",
                    st.slots, st.pinned
                );
            }
        }
    }

    #[test]
    fn pin_keeps_hot_experts_resident_under_lru_churn() {
        let mut st = mem_store(16, 6, 4);
        let hot = [2usize, 5, 9, 13];
        run_window(&mut st, &hot, 2);
        assert_eq!(st.pinned(), &hot[..]);
        // закреплённый живёт в слоте своего ранга
        for (rank, &e) in hot.iter().enumerate() {
            assert_eq!(st.plan(&[e as i32]).unwrap().e2s[e], rank as i32);
        }
        // вьюга холодных: 200 вызовов по два — закреплённых не вытесняют
        let rest: Vec<usize> = (0..16).filter(|e| !hot.contains(e)).collect();
        let before = st.misses;
        for i in 0..200 {
            let ids = [
                rest[2 * i % rest.len()] as i32,
                rest[(2 * i + 1) % rest.len()] as i32,
            ];
            st.plan(&ids).unwrap();
        }
        assert!(st.misses > before, "холодные должны промахиваться");
        let m = st.misses;
        let p = st.plan(&[2, 5, 9, 13]).unwrap();
        assert!(p.all_hits && p.loads.is_empty());
        assert_eq!(st.misses, m);
        for (rank, &e) in hot.iter().enumerate() {
            assert_eq!(p.e2s[e], rank as i32);
        }
    }

    #[test]
    fn pin_swaps_are_limited_per_window() {
        let mut st = mem_store(24, 12, 10);
        let hot1: Vec<usize> = (0..10).collect();
        run_window(&mut st, &hot1, 2);
        assert_eq!(st.pinned(), &hot1[..]);
        // Совсем другой горячий набор: за окно меняется не больше PIN_MAX_SWAPS.
        let hot2: Vec<usize> = (10..20).collect();
        run_window(&mut st, &hot2, 2);
        assert_eq!(st.pinned().len(), PIN_MAX_SWAPS);
        assert!(st.pinned().iter().all(|&e| hot2.contains(&e)));
        run_window(&mut st, &hot2, 2);
        assert_eq!(st.pinned(), &hot2[..]);
        assert_eq!(st.repins, 3);
    }

    #[test]
    fn pin_needs_an_lru_slot() {
        let err = ExpertStore::from_mem(Arc::new(vec![0u8; 16]), 0, 2, 2, 4, 2)
            .unwrap()
            .with_pin(2)
            .err()
            .expect("закреплять всё нельзя");
        assert!(err.contains("INKLING_EXPERT_PIN"), "{err}");
    }

    /// Холодных на вызов больше, чем LRU-слотов: вытесняется закреплённый,
    /// но каждый запрошенный эксперт остаётся резидентным.
    #[test]
    fn overflow_keeps_every_requested_expert_resident() {
        let mut st = mem_store(16, 6, 4);
        let hot = [2usize, 5, 9, 13];
        run_window(&mut st, &hot, 2);
        st.plan(&[2, 5, 9, 13]).unwrap();
        let p = st.plan(&[0, 1, 3]).unwrap();
        assert_eq!(p.loads.len(), 3);
        assert_eq!(p.e2s[0], 4);
        assert_eq!(p.e2s[1], 5);
        assert_eq!(p.e2s[3], 0, "жертва — самый давно не использовавшийся");
        assert_eq!(p.e2s.iter().filter(|&&x| x >= 0).count(), 6);
        // закреплённые возвращаются по первому требованию — в свои слоты
        let p2 = st.plan(&[2, 5, 9, 13]).unwrap();
        assert_eq!(p2.loads.len(), 1);
        assert_eq!((p2.e2s[2], p2.e2s[5], p2.e2s[9], p2.e2s[13]), (0, 1, 2, 3));
        assert_eq!(st.pinned(), &hot[..]);
    }

    /// Буферы промахов живут один вызов: стор не держит зеркало слотов.
    #[test]
    fn read_buffers_live_one_call_only_and_invalidate_reloads() {
        let mut st = ExpertStore::from_mem(Arc::new(vec![0u8; 4 * 8]), 0, 2, 4, 4, 4).unwrap();
        let p = st.plan(&[0, 1]).unwrap();
        assert_eq!(p.loads.len(), 2);
        let (slot0, _) = p.loads[0];
        assert!(st.take_bytes(slot0).is_some());
        assert!(st.take_bytes(slot0).is_none(), "буфер отдаётся один раз");
        // следующий вызов без промахов: буферов нет, резиденты на месте
        let p2 = st.plan(&[1, 0]).unwrap();
        assert!(p2.all_hits);
        assert!(st.host.iter().all(Option::is_none));
        assert!(st.slots_bytes().iter().all(|&b| b == 0));
        // буфера слотов в устройстве больше нет — резиденты перечитываются
        st.invalidate();
        let p3 = st.plan(&[0]).unwrap();
        assert_eq!(p3.loads.len(), 1);
        assert!(!p3.all_hits);
    }

    /// Персистентность горячего набора: после окна набор сохранён, новый стор
    /// стартует с ним (без 128 холодных вызовов) и кладёт закреплённых в их
    /// слоты, не сталкивая с LRU-экспертами первого вызова.
    #[test]
    fn pin_persist_roundtrip_and_seeded_slots() {
        let path = std::env::temp_dir().join(format!(
            "ri-pins-{}-{:?}.txt",
            std::process::id(),
            std::thread::current().id()
        ));
        let _ = std::fs::remove_file(&path);
        let hot = [1usize, 4, 7];
        let mut st = mem_store(20, 8, 3).with_pin_persist(path.clone());
        run_window(&mut st, &hot, 2);
        assert_eq!(st.pinned(), &hot[..]);
        let saved = std::fs::read_to_string(&path).expect("файл набора");
        assert_eq!(
            saved.split_whitespace().collect::<Vec<_>>(),
            vec!["1", "4", "7"]
        );

        let mut st2 = mem_store(20, 8, 3).with_pin_persist(path.clone());
        assert_eq!(st2.pinned(), &hot[..]);
        // первый вызов: закреплённые — в слоты своих рангов, холодные — вне зоны
        let p = st2.plan(&[1, 4, 7, 9, 11]).unwrap();
        for (rank, &e) in hot.iter().enumerate() {
            assert_eq!(p.e2s[e], rank as i32, "эксперт {e} ранг {rank}");
        }
        assert!(p.e2s[9] >= 3 && p.e2s[11] >= 3, "холодные не в закреплённой зоне");
        let p2 = st2.plan(&[1, 4, 7]).unwrap();
        assert!(p2.all_hits && p2.loads.is_empty());
        assert_eq!(st2.repins, 0);
        let _ = std::fs::remove_file(&path);
    }
}
