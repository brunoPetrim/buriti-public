//! NVIDIA Nemotron-H family (`general.architecture = "nemotron_h"` and `"nemotron_h_moe"`; Nemotron 3.5 Lightning 30B-A3B and relatives) for the own
//! engine: hybrid Mamba-2 / attention / MoE (or plain MLP) layers. EXPERIMENTAL: written from the llama.cpp sources and the Hugging Face model files read as
//! text, checked against an independent f64 reference on synthetic models, NEVER run on real weights and never compared with llama.cpp.
//!
//! The loader, the forward pass and the session state are `nh.rs` (a child module of `model.rs`, which is where the private items of the model live);
//! its tests are `nh_tests.rs`.
//!
//! Test-only planted defects (CLAUDE.md principle 3): `BURITI_PLANT_A34_NEMO=<id>` (or the `PLANT` atomic) switches ONE defect on for a whole run of the
//! built test executable; `planted(id)` is `false` outside the tests, so the checks disappear from the release build. Every id is caught by at least one
//! test of `nh_tests.rs` (`tools/plants.js` holds the table).
#![allow(dead_code)]

#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
/// The tests that touch `PLANT` (or run the engine, which reads it) take turns on this lock.
#[cfg(test)]
pub(crate) static LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

#[cfg(test)]
#[inline(always)]
pub(crate) fn planted(id: u32) -> bool {
    // read once per process: the hot loops call this
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A34_NEMO").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id || env == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}
