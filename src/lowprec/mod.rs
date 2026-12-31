//! "Low precision" (docs/ROADMAP-DEEPSEEK.md, item DS-7; round a72): what 8-bit floating point (FP8) would do to the weights of the
//! model file chosen in Settings, shown as a read-only explanation panel of the Chat screen (`web/lowprec.js`).
//!
//! * `fp8.rs`: the two layouts E4M3 and E5M2 in software (encode with round to nearest even, decode, saturation, the special values),
//!   written from the ONNX document and the paper it cites; the test compares it with a table of all 256 codes of each layout built by
//!   another route.
//! * `measure.rs`: for a sample of rows of every weight tensor of a GGUF, the relative change (root mean square of the change over root
//!   mean square of the weights) of a trip through E4M3 and through E5M2 with one scale per tensor, and the bytes each format takes.
//!   The model is not run.
//! * `api.rs`: `GET /api/lowprec/model`, owner only (the row `/api/lowprec` of `lan::ROUTE_CLASSES`).
//! * `act.rs` (round a74): the ACTIVATIONS. The model is run on one short sentence, in a child process, with the input of every
//!   matrix product rounded to FP8 through the existing hook of `imatrix/collect.rs`, and the change of the logits of the last token
//!   is reported next to the weights-only number (`POST /api/lowprec/activations`). Planted bugs `BURITI_PLANT_A74_FP8ACT`.
//!
//! What this is NOT: an FP8 kernel, a loader or a file format. Nothing in the engine computes in FP8 and no processor the project targets
//! has FP8 arithmetic; the numbers say nothing about speed, and nothing about the quality of the answers of a model stored that way (only
//! how far the weights move).
//!
//! Planted bugs (test builds only, read once per process): `BURITI_PLANT_A72_FP8=n`.
//!  1 E4M3 with exponent bias 8; 2 E5M2 with exponent bias 16; 3 ties rounded away from zero; 4 truncation instead of rounding;
//!  5 the saturating conversion does not saturate; 6 negative zero loses its sign; 7 the top exponent of E4M3 read like IEEE (infinity and
//!  NaNs, largest value 240); 8 a NaN written as the infinity of E5M2; 9 the codes with exponent field zero read as normal numbers;
//!  10 the error divided by the number of weights instead of by their energy; 11 no scale per tensor; 12 the FP8 size forgets the tensors
//!  that are not weight matrices; 13 a quantized tensor is reported as compared with the file's own floating-point numbers;
//!  14 the error of the whole file is the plain mean of the tensors (a small tensor counts like a large one).

pub mod act; // what rounding the activations to FP8 changes in the logits of one sentence, in a child process (a74)
pub mod api;
#[allow(dead_code)] // `encode`, the strict conversion and the names are used by the tests only
pub mod fp8;
pub mod measure;

/// True when the planted defect `n` is on (read once per process, so that the per-weight loops cost nothing). Outside the tests it is
/// always false and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A72_FP8").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod tests;
