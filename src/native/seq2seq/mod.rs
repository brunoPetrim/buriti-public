//! Dedicated translation models in the own engine (ROADMAP item 94, round a64): encoder-decoder transformers.
//!
//! First family: **T5 with a gated-GELU feed forward** as MADLAD-400 uses it (`t5.rs`), its tokenizer rules (`tok.rs`), the language
//! tags (`langs.rs`), the text side (`text.rs`: lines, sentences, long sentences), the translation loop (`run.rs`: greedy, optional
//! small beam, stop, progress) and the `Engine` the translation window talks to (`engine.rs`).
//!
//! A model of this module is NOT a chat model: the chat engine refuses the architecture `t5` as before.

pub(crate) mod engine;
pub(crate) mod langs;
pub(crate) mod run;
pub(crate) mod t5;
pub(crate) mod text;
pub(crate) mod tok;

#[cfg(test)]
mod t5_tests;
#[cfg(test)]
mod text_tests;

// ------------------------------------------------------------------ planted defects (tests only)

#[cfg(test)]
thread_local! {
    /// The defect switched on by the running test. Per thread: the forward pass reads it on the calling thread, before any parallel work.
    pub(crate) static PLANT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `BURITI_PLANT_A64_MT=<n>` (or the test-side cell) turns defect `n` on. Always false in the program.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A64_MT").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    env == n || PLANT.with(|p| p.get()) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}
