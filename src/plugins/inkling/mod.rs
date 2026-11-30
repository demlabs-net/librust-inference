//! Плагин Inkling-2 (`inkling2_loop`): циклический MoE-трансформер
//! (Thinking Machines, ADR-ИНК-1 в SLC).
//!
//! Статус: forward на host-f32 сверен с golden-векторами на мини-фикстуре
//! (приёмка 1.2). Дальшие шаги — возможности Backend и CUDA (этапы 1.3–1.6
//! задачи `inkling_2_mini_na_gpu_klastere_iz_4_telefonov`).

pub mod config;
pub mod device;
pub mod golden;
pub mod load;
pub mod model;
#[cfg(all(test, feature = "opencl"))]
mod oracle_opencl;
pub mod parity;

use std::borrow::Cow;

use crate::arch::Family;
use crate::dtype::KvFormat;
use crate::plugin::{
    Capabilities, EnginePlugin, ModelVersion, Offload, PluginKind, SpecBackend, Version,
};

pub use config::InklingConfig;

/// Архитектура файлов (циклический вариант).
pub const ARCH: &str = config::ARCH_LOOP;

/// Модельная версия плагина.
pub const VERSION: ModelVersion = ModelVersion {
    name: "inkling-2",
    arch: ARCH,
    implemented: true,
    plan: Some(
        "ADR-ИНК-1 (adr_ink_1_inkling2_spec); задача inkling_2_mini_na_gpu_klastere_iz_4_telefonov, этап 1",
    ),
};

/// Версия плагина (не модели).
pub const PLUGIN_VERSION: Version = Version::new(0, 1, 0);

const CAPS: Capabilities = Capabilities {
    family: Family::Moe,
    implemented: true,
    kv_formats: &[KvFormat::F16, KvFormat::F32],
    speculative: &[SpecBackend::Off, SpecBackend::NGramLookup],
    offload: Offload::NONE,
    batch_slots: 1,
    max_context: 1_048_576,
    note: "Inkling-2: циклический MoE (24 слоя, ядро 6..18 ×3, 128 топ-8 \
           экспертов, SWA 5+1, относительная позиция без RoPE, sinks, \
           короткие свёртки K=4); DSpark-драфтер — этап D2",
};

/// Плагин движка Inkling-2.
#[derive(Debug, Clone, Copy, Default)]
pub struct InklingPlugin;

impl EnginePlugin for InklingPlugin {
    fn id(&self) -> &str {
        "inkling"
    }

    fn kind(&self) -> PluginKind {
        PluginKind::Native
    }

    fn version(&self) -> Version {
        PLUGIN_VERSION
    }

    fn model_versions(&self) -> Cow<'static, [ModelVersion]> {
        Cow::Borrowed(&[VERSION])
    }

    fn capabilities(&self, _v: &ModelVersion) -> Capabilities {
        CAPS
    }
}

/// Экземпляр реестра.
pub static PLUGIN: InklingPlugin = InklingPlugin;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::plugin::{NATIVE_REGISTRY, lookup_arch};

    #[test]
    fn inkling_is_registered_and_implemented() {
        // Плагин найден в реестре по архитектуре файла.
        let plugin = lookup_arch(ARCH).expect("inkling2_loop должен находиться");
        assert_eq!(plugin.id(), "inkling");
        let versions = plugin.model_versions();
        assert!(versions.iter().any(|m| m.arch == ARCH));
        assert!(
            versions[0].implemented,
            "после приёмки 1.2 модель implemented"
        );

        // Способности объявлены честно: MoE; prompt-lookup уместен сразу
        // (драфтер по истории, фичи цели не нужны), DSpark появится на D2.
        let caps = plugin.capabilities(&versions[0]);
        assert_eq!(caps.family, Family::Moe);
        assert_eq!(caps.max_context, 1_048_576);
        assert!(caps.speculative.contains(&SpecBackend::NGramLookup));
        assert!(!caps.speculative.contains(&SpecBackend::Mtp));
        assert!(!caps.speculative.contains(&SpecBackend::DFlash2));
    }

    #[test]
    fn registry_lists_all_native_plugins() {
        let ids: Vec<&str> = NATIVE_REGISTRY.iter().map(|p| p.id()).collect();
        assert!(ids.contains(&"inkling"), "реестр: {ids:?}");
        assert!(ids.contains(&"qwen"));
    }
}
