//! Laguna (Poolside, `general.architecture = "laguna"`) building blocks for the own engine.
//!
//! * `router.rs`: the sigmoid expert router with a selection bias, the weight normalisation and scale (generic: GLM-5.3 and
//!   Qwen3.8-Flash-Next reuse it);
//! * the forward pass and the loader are `lag.rs` (a child module of `model.rs`, which is where the private items of the model
//!   live), and its tests `lag_tests.rs`.
//!
//! Test-only planted defects (CLAUDE.md principle 3): `PLANT` holds the id of ONE defect (0 = none) and `planted(id)` is
//! `false` outside the tests, so the checks disappear from the release build. The tests of `lag_tests.rs` run every id and
//! require the comparison with the f64 reference to fail. Ids: 1 to 4 are in `router.rs`, 10 and up in `lag.rs`.
#![allow(dead_code)]

pub(crate) mod router;

#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The tests that touch `PLANT` (or run the engine, which reads it) take turns on this lock.
#[cfg(test)]
pub(crate) static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[inline(always)]
pub(crate) fn planted(id: u32) -> bool {
    // the atomic is set by the tests; BURITI_LAG_PLANT=<id> plants one defect for a whole run of the built test executable (no recompile)
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_LAG_PLANT").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || env == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}
