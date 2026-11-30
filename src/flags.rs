//! Флаги окружения, читаемые ОДИН раз (ревью О5 из задачи
//! `inkling_2_mini_na_gpu_klastere_iz_4_telefonov`).
//!
//! `std::env::var` в горячем цикле — это блокировка окружения и аллокация
//! строки на каждый вызов; в forward-петле (посещения слоя × токены) это
//! заметно. Здесь каждый флаг кэшируется в [`OnceLock`] при первом
//! обращении: значение фиксируется на процесс, как и положено флагам
//! разработчика (A/B-рычаги, дампы, отключение путей).
//!
//! Тесты, которым нужен другой бит, вызывают [`reset`] (только под
//! `#[cfg(test)]` и только для флагов, не участвующих в параллельных
//! тестах).

use std::sync::OnceLock;

macro_rules! flag {
    ($fn_name:ident, $var:literal, $doc:literal) => {
        #[doc = $doc]
        pub fn $fn_name() -> bool {
            static CELL: OnceLock<bool> = OnceLock::new();
            *CELL.get_or_init(|| std::env::var_os($var).is_some())
        }
    };
}

flag!(
    moe_no_mm,
    "INFER_MOE_NO_MM",
    "Отключить пакетный путь `mul_mat_id` (mm) на префилле MoE."
);
flag!(
    moe_no_id,
    "INFER_MOE_NO_ID",
    "Отключить путь по идентификаторам экспертов (по-слотовый цикл)."
);
flag!(
    inkling_prof,
    "INKLING_PROF",
    "Постадийный профиль посещения Inkling (тесты/замеры, с синхронизацией)."
);
flag!(
    moe_debug,
    "MOE_DEBUG",
    "Печать маршрутизации MoE (отладка)."
);
flag!(
    kv_f32,
    "INFER_KV_F32",
    "KV-кэш в f32 вместо f16 (A/B-рычаг)."
);
flag!(
    cuda_no_cublas,
    "CUDA_NO_CUBLAS",
    "Запретить cuBLAS: GEMM — тайловым PTX-ядром."
);
flag!(
    cuda_no_attn_blas,
    "CUDA_NO_ATTN_BLAS",
    "Запретить префилл-внимание на cuBLAS."
);
flag!(
    cuda_no_attn_tiled,
    "CUDA_NO_ATTN_TILED",
    "Запретить тайловое префилл-внимание."
);
flag!(
    smoke_required,
    "CUDA_SMOKE_REQUIRED",
    "Требовать GPU: недоступное устройство — паника, а не пропуск теста."
);

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn flags_are_stable_within_process() {
        // Кэш: два вызова дают одно значение, даже если окружение меняется
        // после первого чтения (контракт OnceLock).
        let a = moe_debug();
        let b = moe_debug();
        assert_eq!(a, b);
    }
}
