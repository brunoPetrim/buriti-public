//! A small pure-Rust ONNX interpreter (a40, TTS lot, 2026-12-22). It runs the graphs of Kitten TTS 2 (and later Canora/Kokoro): weight-only
//! DequantizeLinear (int8, uint8, int4 with blocks), float activations, one eager pass, no sub-graphs, no custom domains. The file is
//! read as DATA and nothing in it is executed.
//!
//! a41 (Canora, 2026-12-23) added what the Canora (Kokoro-style) fp16 graph needs: sub-graphs (`Loop`, `If`), a sequence value
//! (`Value::S` in `exec.rs`, the `Sequence*` operators in `ops_seq.rs`), InstanceNormalization, TopK, ScatterND, ScatterElements,
//! ReduceProd, RandomUniformLike, Pad edge, Resize linear, and float16 computation by promotion (`fp16.rs`).
//!
//! The API is `Session::load(path)`, `inputs()`, `outputs()` and `run(inputs, seed, cancel)` (see `types.rs` for the contract).
//!
//! Pieces: `proto` (the protobuf and ONNX reader), `graph` (checks, topological order, when to free a value), `exec` (the executor
//! and the operator table), `ops_basic` (the basic operators), `ops_nn` (convolutions, LSTM, Resize, LayerNormalization,
//! DequantizeLinear, Pad: another hand), `wire` (attributes and shapes in front of `ops_nn`), `session` (the public API),
//! `testkit` (tests only: it WRITES tiny ONNX files so no real model is needed).
//!
//! float16 tensors are carried as raw bits (`TensorData::F16`); the int4 graphs keep their scales and their dequantized weights in
//! float16 and a `Cast` turns them into float32, so DequantizeLinear gives a float16 result when its scale is float16.
//!
//! Planted defects (tests only, `BURITI_PLANT_A40_ONNX=<n>`, ids 1 to 25): the list is in `ops_basic_tests.rs` and `graph_tests.rs`.

// a56 (conv2d, 2026-12-25): the 2-D image operators (Conv, ConvTranspose, pools, Resize on NCHW, DepthToSpace, ...) in their own files
pub(crate) mod conv2d;
pub(crate) mod exec;
// a70 (BEN3, SAM 2.1): weights in a second file, the blocked matrix product, OneHot, Flatten and Size
pub(crate) mod external;
pub(crate) mod mm_fast;
pub(crate) mod ops_seg;
pub(crate) mod fp16;
pub(crate) mod pool;
pub(crate) mod resize2d;
pub(crate) mod shuffle;
pub(crate) mod graph;
pub(crate) mod ops_basic;
pub(crate) mod ops_diar; // LogSoftmax, Flatten, 1-D MaxPool for the speaker models (a70)
pub(crate) mod ops_extra;
pub(crate) mod ops_nn;
pub(crate) mod ops_seq;
pub(crate) mod ops_stft; // STFT and NonZero for the Kokoro graph (a71)
pub(crate) mod ops_tts;
pub(crate) mod ops_vits; // Ceil, GatherND, GatherElements, ReduceL2 for the single-language VITS voices (a74)
pub(crate) mod proto;
pub(crate) mod session;
pub(crate) mod tensor;
pub(crate) mod types;
pub(crate) mod wire;

#[cfg(test)]
pub(crate) mod testkit;
#[cfg(test)]
mod canora_tests;
#[cfg(test)]
mod conv2d_tests;
#[cfg(test)]
mod graph_tests;
#[cfg(test)]
mod ops_basic_tests;
#[cfg(test)]
mod ops_diar_tests;
#[cfg(test)]
mod ops_seg_tests;
#[cfg(test)]
mod ops_stft_tests;
#[cfg(test)]
mod ops_tts_tests;
#[cfg(test)]
mod ops_vits_tests;

pub use session::Session;
pub use types::{IoSpec, Tensor, TensorData};

/// True when the planted defect `n` is on: `BURITI_PLANT_A40_ONNX=<n>` (read once per process). Outside the tests it is always false
/// and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn a40_onnx_plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A40_ONNX").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a40_onnx_plant(_n: u32) -> bool {
    false
}

/// True when the planted defect `n` of the family A41_CANORA is on: `BURITI_PLANT_A41_CANORA=<n>` (read once per process). Outside the
/// tests it is always false and disappears. The list of ids is in `canora_tests.rs`.
#[cfg(test)]
#[inline]
pub(crate) fn a41_canora_plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_CANORA").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a41_canora_plant(_n: u32) -> bool {
    false
}

/// True when the planted defect `n` of the family A43_TTS is on: `BURITI_PLANT_A43_TTS=<n>` (read once per process). Outside the tests it is
/// always false and disappears. The operators of `ops_tts.rs` use ids 1 to 5.
#[cfg(test)]
#[inline]
pub(crate) fn a43_tts_plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A43_TTS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a43_tts_plant(_n: u32) -> bool {
    false
}

/// True when the planted defect `n` of the family A71_STFT is on: `BURITI_PLANT_A71_STFT=<n>` (read once per process). Outside the tests it is
/// always false and disappears. The operators of `ops_stft.rs` use ids 1 to 4.
#[cfg(test)]
#[inline]
pub(crate) fn a71_stft_plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A71_STFT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a71_stft_plant(_n: u32) -> bool {
    false
}
