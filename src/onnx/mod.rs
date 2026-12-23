//! A small pure-Rust ONNX interpreter (a40, TTS lot, 2026-12-22). It runs the graphs of Kitten TTS 2 (and later Canora/Kokoro): weight-only
//! DequantizeLinear (int8, uint8, int4 with blocks), float activations, one eager pass, no sub-graphs, no custom domains. The file is
//! read as DATA and nothing in it is executed.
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

pub(crate) mod exec;
pub(crate) mod graph;
pub(crate) mod ops_basic;
pub(crate) mod ops_nn;
pub(crate) mod proto;
pub(crate) mod session;
pub(crate) mod tensor;
pub(crate) mod types;
pub(crate) mod wire;

#[cfg(test)]
pub(crate) mod testkit;
#[cfg(test)]
mod graph_tests;
#[cfg(test)]
mod ops_basic_tests;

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
