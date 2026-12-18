//! gpt-oss (OpenAI, `general.architecture = "gpt-oss"`) building blocks for the own engine (D169 Phase A, D171 Phase B).
//!
//! Float references of the parts of the model that no existing architecture of this engine has, plus the Harmony chat
//! format. Everything here is pure functions on slices, with unit tests whose expected numbers were worked out by hand
//! or by `tools/gptoss-ref.js` (an independent node implementation). The forward pass that uses them is `oss.rs`
//! (a child module of `model.rs`, so that it sees the private items of the model); see docs/GPT-OSS-SPEC.md.
#![allow(dead_code)]

pub(crate) mod attn;
pub(crate) mod harmony;
pub(crate) mod moe;
pub(crate) mod yarn;
#[cfg(test)]
mod tools_tests;
#[cfg(test)]
mod effort_tests;

/// Test-only planted defects (CLAUDE.md principle 3). Outside the tests `planted` is always false and disappears.
#[cfg(test)]
pub(crate) static PLANT: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
#[cfg(test)]
#[inline(always)]
pub(crate) fn planted(id: u32) -> bool {
    PLANT.load(std::sync::atomic::Ordering::Relaxed) == id
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn planted(_id: u32) -> bool {
    false
}
