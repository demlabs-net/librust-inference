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

/// Буфер на устройстве. `len` — число элементов f32 (для байтовых весов —
/// число байт), чтобы проверять размеры без обращения к драйверу.
pub struct OclTensor {
    pub buf: ClMem,
    pub len: usize,
    pub elem_bytes: usize,
    pub(super) rel: ReleaseMemFn,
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
        unsafe {
            (self.rel)(self.buf);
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
}

impl Clone for OclPacked {
    fn clone(&self) -> Self {
        Self {
            data: self.data.clone(),
            fmt: self.fmt,
            row_bytes: self.row_bytes,
            store: self.store.clone(),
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
