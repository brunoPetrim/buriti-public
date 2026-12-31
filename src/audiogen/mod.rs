//! Audio generation (text to speech) in the own engine: the Kitten TTS 2 family (Nano, Pico, Mini) first.
//!
//! Pipeline (written from `docs/studies-2026-12-22/tts-models.md` and from the Kitten repository's `model.py`, read as TEXT,
//! never run): text -> sentences (`split.rs`) -> Portuguese phonemes (`front.rs`, which calls the front end of `src/tts/`)
//! -> model symbol ids (`vocab.rs`, the 178-id phoneme vocabulary) -> one graph run per chunk (`engine.rs`, through the pure
//! Rust ONNX interpreter of `src/onnx/`) -> trim, fade and join -> WAV bytes (`wav.rs`). The voice files are `.npz` packs of
//! style vectors (`npy.rs`, `voices.rs`).
//!
//! WHAT WAS NOT PROVEN (read before trusting it): nothing here has run on a real graph, a real voice file or a real
//! sentence. The pieces are tested on synthetic files and with a fake graph runner. The conventions that decide whether the
//! audio is right (the padding tokens `[0] + ids + [10] + [0]`, the row of the style pack, the 600 samples per duration
//! frame, the trimming of the end token, the 0.15 s gap) are copied from the vendor's text and are a reading, not a
//! measurement.
//!
//! Planted defects (tests only, `BURITI_PLANT_A40_TTS=<n>`, ids 1 to 20): the table is in `engine_tests.rs`
//! (`PLANTS`), and `tools/plants.js` runs the family with the filter `a40_tts_`.
#![allow(dead_code)] // the routes and the tab (another hand) are the callers

pub(crate) mod engine;
pub(crate) mod front;
pub(crate) mod front_langs;
pub(crate) mod kokoro;
pub(crate) mod npy;
pub(crate) mod split;
pub(crate) mod supertonic;
pub(crate) mod types;
pub(crate) mod vits; // single-language VITS voices: characters in, one graph (a74)
pub(crate) mod vocab;
pub(crate) mod voices;
pub(crate) mod wav;

#[cfg(test)]
mod engine_tests;
#[cfg(test)]
mod kokoro_tests;
#[cfg(test)]
mod kokoro_zh_tests;
#[cfg(test)]
mod npy_tests;
#[cfg(test)]
mod split_tests;
#[cfg(test)]
mod supertonic_tests;
#[cfg(test)]
mod vits_tests;
#[cfg(test)]
mod vocab_tests;
#[cfg(test)]
mod wav_tests;

pub(crate) use engine::{AudioModel, Report, StreamEvent, StreamPiece};
pub(crate) use types::{Audio, SpeakRequest, VoiceInfo};

/// In-process switch of the planted defects (tests only), PER THREAD: the one test that flips it runs its checks in its own
/// thread, so no other test of the program (also not the ones of the routes) ever sees a defect that is not planted for it.
#[cfg(test)]
thread_local! {
    pub(crate) static PLANT_TEST: std::cell::Cell<u32> = std::cell::Cell::new(0);
}

/// True when the planted defect `n` is on: `BURITI_PLANT_A40_TTS=<n>` (read once per process, so the lead can run the test
/// executable with a defect planted) or the switch of this thread. Outside the tests it is always false and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    let env = *V.get_or_init(|| std::env::var("BURITI_PLANT_A40_TTS").ok().and_then(|v| v.parse().ok()).unwrap_or(0));
    env == n || PLANT_TEST.with(|c| c.get()) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}
