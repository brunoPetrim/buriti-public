//! Mistral 5 Nano (`general.architecture = "nemochonk"`, 95B-A7B) for the own engine: gated delta products (a recurrent mixer), multi-query attention with
//! an indexer, latent mixture of experts and three residual streams. EXPERIMENTAL: written from sources read as text, checked against an independent f64
//! reference on synthetic models; see `nc.rs` for what ran on real weights and what did not.
//!
//! The loader, the forward pass and the session state are `nc.rs` (a child module of `model.rs`); its tests are `nc_tests.rs`.
//!
//! Test-only planted defects (CLAUDE.md principle 3): `BURITI_PLANT_A66_CHONK=<id>` (or the `PLANT` atomic) switches ONE defect on; `planted(id)` is `false`
//! outside the tests. `tools/plants.js` holds the table.
#![allow(dead_code)]

#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The tests that touch `PLANT` (or run the engine, which reads it) take turns on this lock.
#[cfg(test)]
pub(crate) static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[inline(always)]
pub(crate) fn planted(id: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A66_CHONK").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || env == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}
