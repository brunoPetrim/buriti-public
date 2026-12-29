//! Dedicated translation models in the own engine (ROADMAP item 94, round a64): encoder-decoder transformers.
//!
//! First family: **T5 with a gated-GELU feed forward** as MADLAD-400 uses it (`t5.rs`), its tokenizer rules (`tok.rs`), the language
//! tags (`langs.rs`), the text side (`text.rs`: lines, sentences, long sentences), the translation loop (`run.rs`: greedy, optional
//! small beam, stop, progress) and the `Engine` the translation window talks to (`engine.rs`).
//!
//! Second family (a71): **Marian**, the Opus-MT models of the University of Helsinki: `marian.rs` (forward pass), `marian_tok.rs` and `spm.rs`
//! (tokenizer), `marian_convert.rs` (the downloaded folder -> one GGUF of our own). Both families share the loop of `run.rs` through
//! the trait `run::Seq2Seq`.
//!
//! A model of this module is NOT a chat model: the chat engine refuses the architecture `t5` as before.

pub(crate) mod engine;
pub(crate) mod langs;
pub(crate) mod marian;
pub(crate) mod marian_convert;
pub(crate) mod marian_tok;
pub(crate) mod run;
pub(crate) mod spm;
pub(crate) mod t5;
pub(crate) mod text;
pub(crate) mod tok;

#[cfg(test)]
pub(crate) mod marian_tests;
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

#[cfg(test)]
thread_local! {
    pub(crate) static OPUS_PLANT: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

/// `BURITI_PLANT_A71_OPUS=<n>` (or the test-side cell) turns defect `n` of the Marian side on. Always false in the program.
#[cfg(test)]
pub(crate) fn opus_plant(n: u32) -> bool {
    static ENV: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A71_OPUS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    env == n || OPUS_PLANT.with(|p| p.get()) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn opus_plant(_n: u32) -> bool {
    false
}
