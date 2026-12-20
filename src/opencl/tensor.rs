//! Device-хранилище OpenCL: тензоры живут в VRAM, а не на хосте.
//!
//! Зачем отдельный тип, а не host-f32: любая операция «через хост» стоит
//! копирования в обе стороны и убивает смысл GPU-ядер. Здесь буфер остаётся
//! на устройстве, host — только на границах (загрузка весов, финальные
//! логиты, тесты).
//!
//! Освобождение буфера делает владелец: `OclTensor` держит указатели на
//! `clReleaseMemObject` своего контекста, поэтому живёт независимо от `Ocl`
//! (тот же приём, что в `iq3s::Iq3sGemv`).

use super::{ClMem, ReleaseMemFn};
use std::sync::{Arc, Mutex};

/// Пул буферов устройства, привязанный к контексту `Ocl`.
///
/// Причина: forward создаёт СОТНИ тензоров на посещение, и `clCreateBuffer`
/// на Mali стоит ~100 мкс — замер декода дал 477 мс/токен на мини-модели,
/// почти целиком из этого. Пул возвращает `clCreateBuffer` к нулю: буфер того
/// же размера переиспользуется, а содержимое всё равно зануляется вызывающим
/// (`zeros` → ядро `zero_k`).
///
/// Привязка к контексту — через `Arc`: `OclTensor` держит пул своего `Ocl`,
/// поэтому буфер никогда не уедет в чужой контекст (тесты создают по
/// нескольку `Ocl` на процесс).
pub struct BufferPool {
    rel: ReleaseMemFn,
    free: Mutex<Vec<(usize, ClMem)>>,
    /// сколько байт разрешено держать в пуле
    budget: usize,
    used: Mutex<usize>,
}

impl BufferPool {
    pub fn new(rel: ReleaseMemFn, budget_bytes: usize) -> Self {
        Self {
            rel,
            free: Mutex::new(Vec::new()),
            budget: budget_bytes,
            used: Mutex::new(0),
        }
    }
}

// SAFETY: пул хранит только хендлы буферов OpenCL (по спецификации
// потокобезопасны, доступ сериализует очередь) и разделяется между тензорами
// одного контекста; освобождение идёт через `clReleaseMemObject`.
unsafe impl Send for BufferPool {}
unsafe impl Sync for BufferPool {}

impl BufferPool {
    pub(super) fn take(&self, bytes: usize) -> Option<ClMem> {
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let pos = g.iter().position(|(b, _)| *b == bytes)?;
        let (b, buf) = g.swap_remove(pos);
        let mut u = self.used.lock().unwrap_or_else(|e| e.into_inner());
        *u = u.saturating_sub(b);
        Some(buf)
    }

    pub(super) fn give(&self, bytes: usize, buf: ClMem) {
        let mut u = self.used.lock().unwrap_or_else(|e| e.into_inner());
        if *u + bytes > self.budget {
            drop(u);
            unsafe { (self.rel)(buf) };
            return;
        }
        *u += bytes;
        drop(u);
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        g.push((bytes, buf));
    }
}

impl Drop for BufferPool {
    fn drop(&mut self) {
        let mut g = self.free.lock().unwrap_or_else(|e| e.into_inner());
        for (_, b) in g.drain(..) {
            unsafe { (self.rel)(b) };
        }
    }
}

/// Буфер на устройстве. `len` — число элементов f32 (для байтовых весов —
/// число байт), чтобы проверять размеры без обращения к драйверу.
pub struct OclTensor {
    pub buf: ClMem,
    pub len: usize,
    pub elem_bytes: usize,
    /// пул контекста, которому принадлежит буфер (возврат при `drop`)
    pub(super) pool: Arc<BufferPool>,
}

// SAFETY: хендл OpenCL-буфера по спецификации потокобезопасен (доступ
// сериализует очередь); `Backend` требует Send+Sync от типа с хранилищем.
unsafe impl Send for OclTensor {}
unsafe impl Sync for OclTensor {}

impl std::fmt::Debug for OclTensor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OclTensor")
            .field("len", &self.len)
            .field("elem_bytes", &self.elem_bytes)
            .finish()
    }
}

impl Drop for OclTensor {
    fn drop(&mut self) {
        // возврат в пул своего контекста; если бюджет исчерпан — пул сам
        // освободит буфер (clReleaseMemObject)
        self.pool.give(self.len * self.elem_bytes, self.buf);
    }
}

impl OclTensor {
    pub(super) fn new(buf: ClMem, len: usize, elem_bytes: usize, pool: Arc<BufferPool>) -> Self {
        Self {
            buf,
            len,
            elem_bytes,
            pool,
        }
    }
}

/// Квантованные веса в VRAM: сырые байты в родном формате + код формата
/// (`dtype::WeightFormat::quant_fmt_code`) и шаг строки. Раскладку байтов
/// знает только ядро — на хост они не поднимаются.
pub struct OclPacked {
    pub data: std::sync::Arc<OclTensor>,
    pub fmt: u32,
    pub row_bytes: usize,
    /// Дисковый тир экспертов: если задан, `data` не используется — веса
    /// поднимаются по требованию (LRU-слоты) из источника стора.
    pub store: Option<std::sync::Arc<std::sync::Mutex<crate::opencl::experts_cache::ExpertStore>>>,
    /// Постоянный буфер слотов тира (cap × блоб): догружаем в него только
    /// пришедшие блобы, а не весь буфер на каждый вызов.
    #[allow(clippy::type_complexity)]
    pub slots: Option<std::sync::Arc<std::sync::Mutex<Option<std::sync::Arc<OclTensor>>>>>,
    /// Кэш карты эксперт→слот (E2S): после прогрева раскладка слотов не
    /// меняется, и буфер с host-копией переиспользуется без blocking-заливки
    /// на каждый вызов экспертного gemv.
    #[allow(clippy::type_complexity)]
    pub e2s: Option<
        std::sync::Arc<
            std::sync::Mutex<Option<(std::sync::Arc<OclTensor>, Vec<i32>)>>,
        >,
    >,
}

impl Clone for OclPacked {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            fmt: self.fmt,
            row_bytes: self.row_bytes,
            store: self.store.clone(),
            slots: self.slots.clone(),
            e2s: self.e2s.clone(),
        }
    }
}

impl std::fmt::Debug for OclPacked {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OclPacked")
            .field("fmt", &self.fmt)
            .field("row_bytes", &self.row_bytes)
            .field("bytes", &self.data.len)
            .finish()
    }
}
