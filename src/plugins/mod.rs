//! Встроенные плагины движков.
//!
//! Правило раскладки: всё, что относится к одной архитектуре, живёт в ОДНОМ
//! каталоге `plugins/<arch>/` — конфиг/схема файла, слои forward, загрузчик
//! весов этого формата. Плагин объявляет себя через [`crate::plugin::EnginePlugin`]
//! и попадает в [`crate::plugin::NATIVE_REGISTRY`]; сервис и балансировщик
//! видят его способности, не зная имён модулей.
//!
//! Сейчас встроены (идут в комплекте с крейтом):
//! * `qwen` — dense `v3` ([`qwen::qwen3`]) и гибрид `v3.5` ([`qwen::qwen35`], GDN, включая Qwen3.8-27B);
//! * `qwen4exp` — Qwen3.8-Flash-Next (MoE 512/top-10 + shared, hyper-connections,
//!   QSA-индексер, PLE): forward в работе, веса читаются из контейнера NINFER.
//! * `inkling` — Inkling-2 (`inkling2_loop`, циклический MoE Thinking Machines):
//!   конфиг и план тензоров по ADR-ИНК-1, forward в работе.
//!
//! Внешние движки (Infernix/Basalt/Strata/vLLM/…) плагинами не считаются:
//! это адаптеры [`crate::plugin::ExternalEngine`], которые сервис создаёт в
//! рантайме по манифесту.

pub mod inkling;
pub mod qwen;
pub mod qwen4exp;
