//! A mini-DeepSeek trained from zero (ROADMAP-DEEPSEEK item DS-8, parts DS-8a and DS-8b; round a72).
//!
//! What is here: the forward and the hand-written backward of every block of the DeepSeek-V2 family, a small model made of them
//! (`TinyModel`), and the optimizer with its state (`Trainer`): AdamW, global-norm clipping, warm-up and cosine schedule, gradient
//! accumulation, f32 master weights and a checkpoint. No tokenizer, no data loader, no GGUF export and no screen: those are the later
//! parts (DS-8c, DS-8d, DS-8e).
//!
//! The formulas are the ones of the engine's forward, so that the trained weights can be written as a `deepseek2` GGUF and run by the
//! same engine (file and line of each formula is in the comment of the function that mirrors it):
//! - layer order, the query projection, the `[latent | k_pe]` split, the dense first layers: `src/native/deepseek2/ds2.rs:428-485`;
//! - MLA: `src/native/mla.rs:156-207` (the engine runs the ABSORBED form; this module runs the EXPANDED form, the keys and values of
//!   every head built from the latent, which is the same function and lets the plain attention block be reused; the test against the
//!   engine proves the equality once more);
//! - the router: `moe_select`, `src/native/model.rs:312`; RMSNorm: `rmsnorm`, `src/native/model.rs:2723`; RoPE on adjacent pairs:
//!   `rot_pair`, `src/native/model.rs:2733`, with the table of `Yarn::cos_sin` (`src/native/gptoss/yarn.rs:55`) for a file without YaRN.
//!
//! One code for two precisions: every block is generic over `Real` (f32 for training, f64 for the checks), so the f64 twin of the
//! finite-difference tests IS the training code. What that cannot prove (that the forward is the right function) is proved against a
//! naive per-token reference and against the engine itself on a synthetic model (`tests_model.rs`).
//!
//! Determinism: a sequence is computed by one thread, in a fixed order; a batch is cut into a fixed number of gradient slots (a
//! setting, not the number of threads) and the slots are summed in order. The same seed gives the same bits with rayon or without.
//!
//! Round a72, part DS-8d, added: `export.rs` (the trained model and the vocabulary of `tinydata` as one `deepseek2` GGUF file),
//! `run.rs` (the driver of a whole run, resumable) and `child.rs` (the run in a child process). The command `buriti tinytrain`
//! (`src/cli/tinytrain_cmd.rs`) is the only caller; there is no route and no screen.
#![allow(dead_code)]

pub(crate) mod blocks;
pub(crate) mod mla;
pub(crate) mod model;
pub(crate) mod moe;
pub(crate) mod optim;
pub(crate) mod api; // the job and the routes of the screen (DS-8e)
pub(crate) mod child; // the run in a child process (DS-8d)
pub(crate) mod export; // the trained model as one deepseek2 GGUF file (DS-8d)
pub(crate) mod run; // the driver: text -> vocabulary -> tokens -> steps -> checkpoints -> samples -> export (DS-8d)
pub(crate) mod saved; // an unfinished run of the screen kept on disk, so that it comes back after a restart (a74)

#[cfg(test)]
mod tests_blocks;
#[cfg(test)]
mod tests_model;
#[cfg(test)]
mod tests_optim;
#[cfg(test)]
mod tests_train;
#[cfg(test)]
mod tests_export;
#[cfg(test)]
mod tests_run;

use std::ops::{Add, AddAssign, Div, Mul, MulAssign, Neg, Sub, SubAssign};

/// The float type of a computation: f32 (training) or f64 (the twin of the gradient checks).
pub(crate) trait Real:
    Copy + Send + Sync + PartialOrd + std::fmt::Debug + 'static + Add<Output = Self> + Sub<Output = Self> + Mul<Output = Self> + Div<Output = Self> + Neg<Output = Self> + AddAssign + SubAssign + MulAssign
{
    const ZERO: Self;
    const ONE: Self;
    fn from_f64(x: f64) -> Self;
    fn from_f32(x: f32) -> Self;
    fn to_f64(self) -> f64;
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
    fn ln(self) -> Self;
    /// The scalar product. For f32 it is the engine's `dot_f32` (eight accumulators, `src/native/quant.rs:201`): a sum in strict order
    /// does not vectorise.
    fn dot(a: &[Self], b: &[Self]) -> Self;
}

impl Real for f32 {
    const ZERO: f32 = 0.0;
    const ONE: f32 = 1.0;
    fn from_f64(x: f64) -> f32 {
        x as f32
    }
    fn from_f32(x: f32) -> f32 {
        x
    }
    fn to_f64(self) -> f64 {
        self as f64
    }
    fn sqrt(self) -> f32 {
        f32::sqrt(self)
    }
    fn exp(self) -> f32 {
        f32::exp(self)
    }
    fn ln(self) -> f32 {
        f32::ln(self)
    }
    fn dot(a: &[f32], b: &[f32]) -> f32 {
        crate::native::quant::dot_f32(a, b)
    }
}

impl Real for f64 {
    const ZERO: f64 = 0.0;
    const ONE: f64 = 1.0;
    fn from_f64(x: f64) -> f64 {
        x
    }
    fn from_f32(x: f32) -> f64 {
        x as f64
    }
    fn to_f64(self) -> f64 {
        self
    }
    fn sqrt(self) -> f64 {
        f64::sqrt(self)
    }
    fn exp(self) -> f64 {
        f64::exp(self)
    }
    fn ln(self) -> f64 {
        f64::ln(self)
    }
    fn dot(a: &[f64], b: &[f64]) -> f64 {
        let mut s = 0.0f64;
        for (x, y) in a.iter().zip(b) {
            s += x * y;
        }
        s
    }
}

/// `y += a * x`.
#[inline(always)]
pub(crate) fn axpy<T: Real>(a: T, x: &[T], y: &mut [T]) {
    for (yy, xx) in y.iter_mut().zip(x) {
        *yy += a * *xx;
    }
}

/// A matrix (or a vector: one row) inside the flat parameter vector: `rows * cols` values from `off`, row-major.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct Span {
    pub off: usize,
    pub rows: usize,
    pub cols: usize,
}

impl Span {
    pub(crate) fn len(&self) -> usize {
        self.rows * self.cols
    }
    /// The index range in the flat vector.
    pub(crate) fn r(&self) -> std::ops::Range<usize> {
        self.off..self.off + self.rows * self.cols
    }
}

/// The generator of the initial weights and of the tests: xorshift64* (the one of `src/native/lora_p0.rs:1299`), uniform in [-1, 1).
pub(crate) struct Rng(u64);

impl Rng {
    pub(crate) fn new(seed: u64) -> Rng {
        let s = seed ^ 0x9E37_79B9_7F4A_7C15;
        Rng(if s == 0 { 1 } else { s })
    }
    pub(crate) fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    /// uniform in [-1, 1)
    pub(crate) fn f(&mut self) -> f32 {
        ((self.next() >> 40) as f32 / 16_777_216.0) * 2.0 - 1.0
    }
}

/// Test-only planted defects, `BURITI_PLANT_A72_TT=<n>` (read once per process); never true outside the tests. Every one makes at
/// least one test of `tests_blocks`, `tests_model` or `tests_optim` fail:
/// 1 RMSNorm backward without the term of the normaliser; 2 RMSNorm weight gradient without the normaliser; 3 linear backward without the
/// weight gradient; 4 RoPE backward rotates forward instead of back; 5 attention backward without the mean term of the softmax; 6 attention
/// backward without the gradient of the keys; 7 the attention sees the future; 8 MLA backward: the rotary key gets the gradient of the first
/// head only; 9 MLA backward: the latent gets no gradient from the values; 10 MLA backward: the norm of the low-rank query is skipped;
/// 11 SwiGLU backward: the derivative of SiLU is the sigmoid alone; 12 SwiGLU backward: no gradient for the `up` branch; 13 MoE backward: no
/// router gradient; 14 MoE backward: the router gradient without the term of the softmax normaliser; 15 MoE backward: no gradient for the
/// shared expert; 16 MoE backward: the chosen experts are not scaled by their routing weight; 17 cross-entropy gradient not divided by the
/// number of targets; 18 tied head: the embedding gets no gradient from the head; 19 the embedding lookup gets no gradient; 20 AdamW
/// without the bias correction of the second moment; 21 AdamW without the bias correction of the first moment; 22 weight decay also on
/// norms and embeddings; 23 weight decay coupled (added to the gradient); 24 the clip never clips; 25 no warm-up; 26 no cosine decay;
/// 27 accumulated gradients are summed, not averaged; 28 the checkpoint saves the second moment as zeros; 29 the checkpoint does not
/// restore the step; 30 the checksum of a checkpoint is not checked; 31 the routing weights are renormalised when the model says they are
/// not; 32 the softmax scale counts only the dimensions without rotation.
pub(crate) fn tt_plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("BURITI_PLANT_A72_TT").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

/// Test-only planted defects of the export and of the driver (DS-8d), `BURITI_PLANT_A72_TX=<n>` (read once per process); never true
/// outside the tests. Every one makes at least one test of `tests_export` or `tests_run` fail:
/// 1 the tensor table gives offsets without the padding between tensors; 2 the MLA head sizes (`key_length_mla`, `value_length_mla`) are
/// not written; 3 the merges are written in the reverse order; 4 the BOS and EOS ids are swapped; 5 the F16 values lose their mantissa;
/// 6 a resumed run does not go back to its place in the data; 7 the saved place in the data forgets the epoch; 8 the seeded sample
/// does not depend on the seed alone; 9 a checkpoint that cannot be read is silently replaced by a new run; 10 the held-out loss is
/// computed on the training part; 11 the exported weights are the ones the run started with; 12 the greedy sample takes the least
/// likely token.
pub(crate) fn tx_plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static ON: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
        *ON.get_or_init(|| std::env::var("BURITI_PLANT_A72_TX").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}
