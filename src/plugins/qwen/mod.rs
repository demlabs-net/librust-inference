//! Плагин `qwen` — движки Qwen3 (dense `v3`) и Qwen3.5/3.8 (гибрид `v3.5`).
//!
//! Один каталог на семейство: контракт плагина и его модельные версии
//! ([`QwenVersion`], [`QwenPlugin`]) + сами движки ([`qwen3`], [`qwen35`]).
//! Flash-Next (`qwen4exp`) сюда НЕ входит: у него свой каталог и свой плагин
//! (`crate::plugins::qwen4exp`).

pub mod qwen3;
pub mod qwen35;

use std::borrow::Cow;
use std::fmt;

use crate::arch::Family;
use crate::dtype::KvFormat;
use crate::plugin::{
    Capabilities, EnginePlugin, ModelVersion, Offload, PluginKind, SpecBackend, Version,
};

/// Qwen: dense `v3` и гибрид `v3.5` (GDN; включая Qwen3.8-27B).
///
/// Flash-Next (`qwen4exp`) сюда НЕ входит: у него свой каталог и свой плагин
/// (`crate::plugins::qwen4exp`) — MoE с hyper-connections, индексером и PLE
/// не помещается в «версию dense/hybrid-движка».
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QwenVersion {
    V3,
    V35,
}

impl QwenVersion {
    pub const ALL: [Self; 2] = [Self::V3, Self::V35];

    pub fn name(self) -> &'static str {
        match self {
            Self::V3 => "v3",
            Self::V35 => "v3.5",
        }
    }

    pub fn arch(self) -> &'static str {
        match self {
            Self::V3 => "qwen3",
            Self::V35 => "qwen35",
        }
    }

    pub const fn model_version(self) -> ModelVersion {
        match self {
            Self::V3 => ModelVersion::new("v3", "qwen3", true),
            Self::V35 => ModelVersion::new("v3.5", "qwen35", true),
        }
    }
}

impl fmt::Display for QwenVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// Версия qwen-плагина по GGUF-архитектуре (`qwen3` → V3 и т.д.).
pub fn qwen_version_for_arch(arch: &str) -> Option<QwenVersion> {
    QwenVersion::ALL.into_iter().find(|v| v.arch() == arch)
}

/// Плагин движка Qwen. Один плагин, две модельные версии; способности
/// каждой объявлены явно, чтобы сервис мог маршрутизировать до загрузки.
pub struct QwenPlugin {
    pub engine_version: Version,
}

impl Default for QwenPlugin {
    fn default() -> Self {
        Self {
            engine_version: Version::new(1, 0, 0),
        }
    }
}

const QWEN_V3_CAPS: Capabilities = Capabilities {
    family: Family::Dense,
    implemented: true,
    kv_formats: &[KvFormat::F32, KvFormat::F16, KvFormat::Q8_0],
    speculative: &[
        SpecBackend::Off,
        SpecBackend::DFlash,
        SpecBackend::NGramLookup,
    ],
    offload: Offload::NONE,
    batch_slots: 4,
    max_context: 131_072,
    note: "Qwen3 dense: GQA, QK-norm, RoPE; 0.6–8B, vision на qwen3vl",
};

const QWEN_V35_CAPS: Capabilities = Capabilities {
    family: Family::Hybrid,
    implemented: true,
    kv_formats: &[KvFormat::F32, KvFormat::F16, KvFormat::Q8_0],
    speculative: &[
        SpecBackend::Off,
        SpecBackend::DFlash,
        SpecBackend::Mtp,
        SpecBackend::NGramLookup,
    ],
    offload: Offload::NONE,
    batch_slots: 4,
    max_context: 262_144,
    note: "Qwen3.5/3.8 hybrid (GDN-миксер + внимание): включает Qwen3.8-27B",
};

impl EnginePlugin for QwenPlugin {
    fn id(&self) -> &str {
        "qwen"
    }

    fn kind(&self) -> PluginKind {
        PluginKind::Native
    }

    fn version(&self) -> Version {
        self.engine_version
    }

    fn model_versions(&self) -> Cow<'static, [ModelVersion]> {
        const VERSIONS: [ModelVersion; 2] = [
            QwenVersion::V3.model_version(),
            QwenVersion::V35.model_version(),
        ];
        Cow::Borrowed(&VERSIONS)
    }

    fn capabilities(&self, v: &ModelVersion) -> Capabilities {
        match qwen_version_for_arch(v.arch) {
            Some(QwenVersion::V3) => QWEN_V3_CAPS,
            Some(QwenVersion::V35) => QWEN_V35_CAPS,
            None => Capabilities::unknown("неизвестная версия"),
        }
    }
}

/// Единственный статический экземпляр плагина (реестр [`crate::plugin::NATIVE_REGISTRY`]).
pub static QWEN: QwenPlugin = QwenPlugin {
    engine_version: Version::new(1, 0, 0),
};
