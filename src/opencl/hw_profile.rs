//! Профили оптимизаций под железо (OpenCL GPU).
//!
//! Зачем: разные GPU требуют разной формы горячих ядер (work-group, число
//! строк на item, способ h2f, row-режим и т.д.), а часть экспериментов,
//! проигравших на текущих телефонах, может выиграть на новых GPU. Поэтому
//! все варианты сохраняются в коде и выбираются профилем, а не удаляются.
//!
//! Выбор:
//!   - по умолчанию (`INKLING_HW_PROFILE` не задан / `auto`) — профиль по
//!     `CL_DEVICE_NAME`: точные модели (`mali-g77`, `mali-g78`, `adreno-660`),
//!     затем семейства (`mali-generic`, `adreno-generic`), иначе `default`;
//!   - явно: `INKLING_HW_PROFILE=<id>` (например, `experimental` для проверки
//!     сохранённых, но выключенных по умолчанию вариантов на новой трубке);
//!   - любую ручку можно переопределить точечно env-переменной (см.
//!     `apply_env`), не меняя профиль.
//!
//! Текущие замеры (2026-12-24):
//!   - Mali-G78 (S21), Mali-G77 (мастер): row-режимы Q8/IQ3, 4/2 строки,
//!     honest h2f (exp2/fast варианты сохранены, но на этих GPU не выиграли);
//!   - Adreno 660 (Flip3): fast h2f (по бенчу ×2.1 на Q8), row-режимы,
//!     IQ4 rows=2;
//!   - `experimental`: включает сохранённые варианты, проигравшие на RMC:
//!     q8_row2 (2 строки/item), IQ3 db-factor, IQ3 grid __constant,
//!     а также fast h2f (для проверки на новых GPU).

use std::env;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum H2fMode {
    /// Честный бит-путь (текущий дефолт для Mali).
    Honest,
    /// Гибрид быстрых битов + честная ветка субнормалей (Adreno).
    Fast,
    /// exp2-путь из stream_bench (сохранён для других GPU).
    Exp2,
}

impl H2fMode {
    pub fn as_str(self) -> &'static str {
        match self {
            H2fMode::Honest => "honest",
            H2fMode::Fast => "fast",
            H2fMode::Exp2 => "exp2",
        }
    }
    /// Пары макросов `-DH2F_FAST=.. -DH2F_EXP2=..`.
    pub fn macros(self) -> (u8, u8) {
        match self {
            H2fMode::Honest => (0, 0),
            H2fMode::Fast => (1, 0),
            H2fMode::Exp2 => (0, 1),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct HwProfile {
    pub name: &'static str,
    pub description: &'static str,
    /// Все подстроки (в нижнем регистре) должны встретиться в имени GPU.
    pub match_all: &'static [&'static str],
    pub h2f_mode: H2fMode,
    // Q8_0 gemm / проекции / голова.
    pub gemm_row: bool,
    pub gemm_rows: usize,
    pub gemm_nt: usize,
    pub gemm_row_local: usize,
    pub gemm_row2: bool,
    // Экспертный MoE gemv.
    pub moe_row: bool,
    /// Fused EP-ядро IQ4_NL down+sum (по умолчанию исторически включено).
    pub moe_down_sum: bool,
    pub moe_rows: usize,
    pub moe_rows_iq4: usize,
    pub moe_nt: usize,
    pub moe_row_local: usize,
    // Сохранённые варианты IQ3_S row-ядра.
    pub iq3_db_factor: bool,
    pub iq3_grid_const: bool,
}

const BASE: HwProfile = HwProfile {
    name: "default",
    description: "безопасный дефолт: без экспериментальных вариантов",
    match_all: &[],
    h2f_mode: H2fMode::Honest,
    gemm_row: false,
    gemm_rows: 1,
    gemm_nt: 64,
    gemm_row_local: 64,
    gemm_row2: false,
    moe_row: false,
    moe_down_sum: true,
    moe_rows: 1,
    moe_rows_iq4: 1,
    moe_nt: 32,
    moe_row_local: 64,
    iq3_db_factor: false,
    iq3_grid_const: false,
};

const MALI_G78: HwProfile = HwProfile {
    name: "mali-g78",
    description: "Mali-G78 (S21): row Q8/IQ3, 4/2 строки, honest h2f",
    match_all: &["mali-g78"],
    h2f_mode: H2fMode::Honest,
    gemm_row: true,
    gemm_rows: 4,
    gemm_nt: 64,
    gemm_row_local: 64,
    gemm_row2: false,
    moe_row: true,
    moe_down_sum: true,
    moe_rows: 2,
    moe_rows_iq4: 1,
    moe_nt: 32,
    moe_row_local: 64,
    iq3_db_factor: false,
    iq3_grid_const: false,
};

const MALI_G77: HwProfile = HwProfile {
    name: "mali-g77",
    description: "Mali-G77 (мастер): row Q8/IQ3, 4/2 строки, honest h2f",
    match_all: &["mali-g77"],
    ..MALI_G78
};

const MALI_GENERIC: HwProfile = HwProfile {
    name: "mali-generic",
    description: "семейство Mali: проверенные на RMC значения",
    match_all: &["mali"],
    ..MALI_G78
};

const ADRENO_660: HwProfile = HwProfile {
    name: "adreno-660",
    description: "Adreno 660 (Flip3): fast h2f, row Q8/IQ3, IQ4 rows=2",
    match_all: &["adreno", "660"],
    h2f_mode: H2fMode::Fast,
    gemm_row: true,
    gemm_rows: 4,
    gemm_nt: 64,
    gemm_row_local: 64,
    gemm_row2: false,
    moe_row: true,
    moe_down_sum: true,
    moe_rows: 2,
    moe_rows_iq4: 2,
    moe_nt: 32,
    moe_row_local: 64,
    iq3_db_factor: false,
    iq3_grid_const: false,
};

const ADRENO_GENERIC: HwProfile = HwProfile {
    name: "adreno-generic",
    description: "семейство Adreno: проверенные на RMC значения",
    match_all: &["adreno"],
    ..ADRENO_660
};

const EXPERIMENTAL: HwProfile = HwProfile {
    name: "experimental",
    description: "сохранённые варианты включены (новые GPU / A-B)",
    match_all: &[],
    h2f_mode: H2fMode::Fast,
    gemm_row: true,
    gemm_rows: 4,
    gemm_nt: 64,
    gemm_row_local: 64,
    gemm_row2: true,
    moe_row: true,
    moe_down_sum: true,
    moe_rows: 2,
    moe_rows_iq4: 2,
    moe_nt: 32,
    moe_row_local: 64,
    iq3_db_factor: true,
    iq3_grid_const: true,
};

/// Порядок важен: точные модели раньше семейств.
pub const PROFILES: &[HwProfile] = &[
    MALI_G78,
    MALI_G77,
    ADRENO_660,
    MALI_GENERIC,
    ADRENO_GENERIC,
    EXPERIMENTAL,
    BASE,
];

pub fn by_name(name: &str) -> Option<HwProfile> {
    let n = name.trim().to_ascii_lowercase();
    PROFILES.iter().copied().find(|p| p.name == n)
}

/// Подбор профиля по имени GPU и (опционально) явному имени.
/// Чистая функция для тестов; env читает `resolve_env`.
pub fn resolve(device_name: &str, forced: Option<&str>) -> HwProfile {
    let lower = device_name.to_ascii_lowercase();
    if let Some(f) = forced.map(str::trim).filter(|s| !s.is_empty()) {
        if !f.eq_ignore_ascii_case("auto") {
            if let Some(p) = by_name(f) {
                return p;
            }
            eprintln!(
                "OpenCL hw-profile: неизвестный профиль '{f}' — беру auto по устройству '{device_name}'"
            );
        }
    }
    for p in PROFILES {
        if !p.match_all.is_empty()
            && p.match_all.iter().all(|pat| lower.contains(pat))
        {
            return *p;
        }
    }
    BASE
}

fn env_str(name: &str) -> Option<String> {
    env::var(name).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn env_bool(name: &str, cur: bool) -> bool {
    let Some(v) = env_str(name) else { return cur };
    match v.to_ascii_lowercase().as_str() {
        "1" | "true" | "on" | "yes" => true,
        "0" | "false" | "off" | "no" => false,
        _ => {
            eprintln!("OpenCL hw-profile: {name}={v} не bool — оставляю {cur}");
            cur
        }
    }
}

fn env_usize(name: &str, cur: usize) -> usize {
    let Some(v) = env_str(name) else { return cur };
    match v.parse::<usize>() {
        Ok(n) if n > 0 => n,
        _ => {
            eprintln!("OpenCL hw-profile: {name}={v} не положительное число — оставляю {cur}");
            cur
        }
    }
}

fn apply_env(mut p: HwProfile) -> HwProfile {
    if let Some(v) = env_str("INKLING_H2F_MODE") {
        match v.to_ascii_lowercase().as_str() {
            "honest" | "bit" => p.h2f_mode = H2fMode::Honest,
            "fast" | "hack" => p.h2f_mode = H2fMode::Fast,
            "exp2" => p.h2f_mode = H2fMode::Exp2,
            _ => eprintln!("OpenCL hw-profile: INKLING_H2F_MODE={v} неизвестен"),
        }
    }
    p.gemm_row = env_bool("INKLING_GEMM_ROW", p.gemm_row);
    p.gemm_rows = env_usize("INKLING_GEMM_ROWS", p.gemm_rows);
    p.gemm_nt = env_usize("INKLING_GEMM_NT", p.gemm_nt);
    p.gemm_row_local = env_usize("INKLING_GEMM_ROW_LOCAL", p.gemm_row_local);
    p.gemm_row2 = env_bool("INKLING_GEMM_ROW2", p.gemm_row2);
    p.moe_row = env_bool("INKLING_MOE_ROW", p.moe_row);
    p.moe_down_sum = env_bool("INKLING_MOE_ROW", p.moe_down_sum);
    p.moe_rows = env_usize("INKLING_MOE_ROWS", p.moe_rows);
    p.moe_rows_iq4 = env_usize("INKLING_MOE_ROWS_IQ4", p.moe_rows_iq4);
    p.moe_nt = env_usize("INKLING_MOE_NT", p.moe_nt);
    p.moe_row_local = env_usize("INKLING_MOE_ROW_LOCAL", p.moe_row_local);
    p.iq3_db_factor = env_bool("INKLING_IQ3_DB_FACTOR", p.iq3_db_factor);
    p.iq3_grid_const = env_bool("INKLING_IQ3_GRID_CONST", p.iq3_grid_const);
    p
}

/// Выбор профиля с учётом `INKLING_HW_PROFILE` и точечных env-переопределений.
pub fn resolve_env(device_name: &str) -> HwProfile {
    let forced = env_str("INKLING_HW_PROFILE");
    let p = resolve(device_name, forced.as_deref());
    let e = apply_env(p);
    eprintln!(
        "OpenCL hw-profile: {} ({}) [gpu='{}'; h2f={} gemm_row={} rows={} nt={} local={} row2={} moe_row={} down_sum={} moe_rows={}/{} nt={} local={} iq3_db_factor={} iq3_grid_const={}]",
        e.name,
        e.description,
        device_name,
        e.h2f_mode.as_str(),
        e.gemm_row,
        e.gemm_rows,
        e.gemm_nt,
        e.gemm_row_local,
        e.gemm_row2,
        e.moe_row,
        e.moe_down_sum,
        e.moe_rows,
        e.moe_rows_iq4,
        e.moe_nt,
        e.moe_row_local,
        e.iq3_db_factor,
        e.iq3_grid_const,
    );
    e
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn profile_matching_and_overrides() {
        assert_eq!(resolve("Mali-G78 MP14", None).name, "mali-g78");
        assert_eq!(resolve("Mali-G77 MP11", None).name, "mali-g77");
        assert_eq!(resolve("Adreno (TM) 660", None).name, "adreno-660");
        assert_eq!(resolve("Adreno 730", None).name, "adreno-generic");
        assert_eq!(resolve("Mali-G720", None).name, "mali-generic");
        assert_eq!(resolve("NVIDIA GeForce RTX 5090", None).name, "default");
        assert_eq!(
            resolve("Mali-G78", Some("experimental")).name,
            "experimental"
        );
        assert_eq!(resolve("Mali-G78", Some("auto")).name, "mali-g78");
        assert!(resolve("", Some("no-such-profile")).name == "default");
        let m = resolve("Mali-G78", None);
        assert_eq!(m.h2f_mode, H2fMode::Honest);
        assert!(m.gemm_row && m.moe_row && !m.gemm_row2 && !m.iq3_db_factor);
        let a = resolve("Adreno 660", None);
        assert_eq!(a.h2f_mode, H2fMode::Fast);
        assert_eq!(a.moe_rows_iq4, 2);
        let ex = resolve("whatever", Some("experimental"));
        assert!(ex.gemm_row2 && ex.iq3_db_factor && ex.iq3_grid_const);
    }
}
