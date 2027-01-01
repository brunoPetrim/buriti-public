//! Prompt reading through Apple's Accelerate library (macOS only, round a65), OFF by default: `BURITI_ACCELERATE=1` (environment only).
//!
//! Why: on the Apple M1 of the CI, llama.cpp reads the prompt faster than this engine only when its BLAS back end is in use (91 against
//! 35 tok/s with batches too small for BLAS, Llama 3.2 1B IQ2_S, run 2026-12-26). Accelerate reaches the matrix unit of the Apple chips, which
//! has no public instruction set. It is a framework of the operating system: nothing to install, no crate, no C code, no build script.
//!
//! How: the same scheme as the BLAS back end of llama.cpp. A block of weight rows is turned into floats and multiplied by all the tokens of
//! the batch with one `cblas_sgemm`. Turning weights into floats costs the same for 32 or 256 tokens, so the prompt goes in batches of
//! [`BATCH`] tokens when this is on. The scratch memory is a few MB (one block of rows), never the whole model.
//!
//! **Not bit-identical to the token-by-token path.** The activations stay in float here, while the int8 kernels round them; the result is the
//! one of `BURITI_FLOAT_ACT` up to the order of the sums. That is why a batch smaller than [`MIN_TOKENS`] (generation, prompt lookup, the draft
//! model) never comes here, and why the switch stays off until a measurement says it is worth it.
//!
//! Round a72: the measurement came (a real Apple M1 Pro read a prompt 1.5 to 2.5 times faster, the virtual M1 of the CI not at all), so on
//! macOS on Apple Silicon each chat model is now tried when it loads and carries its own choice (`macauto.rs`, `use_for_way`). The switch
//! `BURITI_ACCELERATE` still decides for the whole process when it is set (1 = on, 0 = off) and then no trial runs.

use rayon::prelude::*;
use std::sync::OnceLock;

use super::super::{gguf::Dtype, quant::dequant_row};

/// Fewer tokens (or rows, or columns) than this stay on the int8 kernels.
pub(crate) const MIN_TOKENS: usize = 32;
/// Tokens per prompt batch while the library is in use.
pub(crate) const BATCH: usize = 256;
/// Tokens per prompt batch without it.
pub(crate) const BATCH_INT8: usize = 32;
/// Weights turned into floats at a time: 1 Mi values, 4 MB.
const BLOCK_VALUES: usize = 1 << 20;

#[cfg(target_os = "macos")]
mod sys {
    #[link(name = "Accelerate", kind = "framework")]
    extern "C" {
        /// The classic CBLAS entry point (32-bit integers).
        #[allow(clippy::too_many_arguments)]
        pub fn cblas_sgemm(order: i32, trans_a: i32, trans_b: i32, m: i32, n: i32, k: i32, alpha: f32, a: *const f32, lda: i32, b: *const f32, ldb: i32, beta: f32, c: *mut f32, ldc: i32);
    }
    pub const ROW_MAJOR: i32 = 101;
    pub const NO_TRANS: i32 = 111;
    pub const TRANS: i32 = 112;
}

/// `out[i * stride + first + r] = xs[i] . w[r]` for `n` activations and `rows` weight rows of `cols` floats, in plain Rust: what the library is checked
/// against, and what the tests run on the systems that have no Accelerate.
fn reference(xs: &[f32], w: &[f32], cols: usize, out: &mut [f32], stride: usize, first: usize) {
    for (x, o) in xs.chunks_exact(cols).zip(out.chunks_mut(stride)) {
        for (r, wr) in w.chunks_exact(cols).enumerate() {
            o[first + r] = x.iter().zip(wr).map(|(a, b)| a * b).sum();
        }
    }
}

/// [`reference`] through the library.
#[cfg(target_os = "macos")]
fn multiply(xs: &[f32], w: &[f32], cols: usize, out: &mut [f32], stride: usize, first: usize) {
    let (n, rows) = (xs.len() / cols, w.len() / cols);
    if n == 0 || rows == 0 {
        return;
    }
    assert!(first + rows <= stride && out.len() >= n * stride, "the output is too small");
    let i = |v: usize| i32::try_from(v).expect("matrix too large for the library");
    // SAFETY: xs is n x cols, w is rows x cols (lengths divided above); every written element is at i*stride + first + r, inside `out` by the assert.
    unsafe {
        sys::cblas_sgemm(sys::ROW_MAJOR, sys::NO_TRANS, sys::TRANS, i(n), i(rows), i(cols), 1.0, xs.as_ptr(), i(cols), w.as_ptr(), i(cols), 0.0, out.as_mut_ptr().add(first), i(stride))
    }
}

#[cfg(not(target_os = "macos"))]
fn multiply(xs: &[f32], w: &[f32], cols: usize, out: &mut [f32], stride: usize, first: usize) {
    reference(xs, w, cols, out, stride, first)
}

/// Largest difference between the library and [`reference`] on a small product with every shape different, relative to the largest value.
/// The untouched columns of the output are checked too (infinity when one changed).
fn self_test_error() -> f32 {
    let (n, rows, cols, stride, first) = (37usize, 41usize, 53usize, 47usize, 3usize);
    let v = |i: usize| ((i * 7919 + 13) % 2003) as f32 / 1001.5 - 1.0;
    let xs: Vec<f32> = (0..n * cols).map(v).collect();
    let w: Vec<f32> = (0..rows * cols).map(|i| v(i + 100_003)).collect();
    let (mut a, mut b) = (vec![9.0f32; n * stride], vec![9.0f32; n * stride]);
    multiply(&xs, &w, cols, &mut a, stride, first);
    reference(&xs, &w, cols, &mut b, stride, first);
    let mut worst = 0f32;
    let mut top = 0f32;
    for (i, (p, q)) in a.iter().zip(&b).enumerate() {
        if !(first..first + rows).contains(&(i % stride)) {
            if *p != 9.0 {
                return f32::INFINITY;
            }
            continue;
        }
        if !p.is_finite() {
            return f32::INFINITY;
        }
        worst = worst.max((p - q).abs());
        top = top.max(q.abs());
    }
    worst / top.max(1e-9)
}

fn asked(v: Option<&str>) -> bool {
    matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("true") | Some("on") | Some("yes")) || plant() == 4
}

/// Can the library be used at all in this process? macOS, not `BURITI_FORCE_GENERIC`, and its self-test passed (run once; a failure is said
/// once in the log). The environment switch is not looked at here: `macauto.rs` (a72) asks this before its trial at the load of a model.
pub(crate) fn available() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        if !cfg!(target_os = "macos") || super::super::force_generic() {
            return false;
        }
        let e = self_test_error();
        let ok = e < 1e-4;
        if !ok {
            eprintln!("[native] Accelerate failed its self-test (relative error {e}): the engine's own kernels are used");
        }
        ok
    })
}

/// Whether this process reads prompts through the library because the environment asks for it: decided once, said once in the log.
fn process_on() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| {
        if !cfg!(target_os = "macos") || super::super::force_generic() || !asked(std::env::var("BURITI_ACCELERATE").ok().as_deref()) {
            return false;
        }
        let ok = available();
        if ok {
            // a75: the batch really used (BURITI_PREFILL_BATCH wins; the log printed the constant). Read here, not through
            // `prefill_batch()`, which comes back to this same once-only decision.
            let batch = std::env::var("BURITI_PREFILL_BATCH").ok().and_then(|s| s.trim().parse::<usize>().ok()).filter(|n| (1..=1024).contains(n)).unwrap_or(BATCH);
            eprintln!("[native] prompt reading through Apple's Accelerate library (BURITI_ACCELERATE=1), {batch} tokens per batch");
        }
        ok
    })
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with this path on for the calls made by this thread, on every system.
#[cfg(test)]
pub(crate) fn with_on<R>(f: impl FnOnce() -> R) -> R {
    struct Back(bool);
    impl Drop for Back {
        fn drop(&mut self) {
            FORCED.with(|c| c.set(self.0));
        }
    }
    let _back = Back(FORCED.with(|c| c.replace(true)));
    f()
}

fn on() -> bool {
    #[cfg(test)]
    if FORCED.with(|c| c.get()) {
        return true;
    }
    process_on()
}

/// Whether a product of this shape goes through the library.
pub(crate) fn use_for(rows: usize, cols: usize, n: usize) -> bool {
    let min_tokens = if plant() == 3 { 1 } else { MIN_TOKENS };
    n >= min_tokens && rows >= MIN_TOKENS && cols >= MIN_TOKENS && on()
}

/// `use_for` for a product of a loaded model that may carry its own choice (`macauto::Slot::library_for`, a72): `None` = the process decides,
/// exactly as `use_for`; `Some(false)` = never; `Some(true)` = the model asked for the library for this number of activations (it already
/// compared `n` with its own threshold, which is never under `MIN_TOKENS`; the shapes and the self-test are still checked here). In a test
/// build `Some(true)` works on every system (the product is then the plain Rust one), so the path is covered without a Mac.
pub(crate) fn use_for_way(rows: usize, cols: usize, n: usize, lib: Option<bool>) -> bool {
    match lib {
        None => use_for(rows, cols, n),
        Some(false) => false,
        Some(true) => n >= MIN_TOKENS && rows >= MIN_TOKENS && cols >= MIN_TOKENS && (cfg!(test) || available()),
    }
}

/// The prompt batch when `BURITI_PREFILL_BATCH` does not name one.
pub(crate) fn default_batch() -> usize {
    if on() && plant() != 6 {
        BATCH
    } else {
        BATCH_INT8
    }
}

/// The line of the problem report.
pub(crate) fn state_line() -> String {
    let s = if !cfg!(target_os = "macos") {
        "not on this system"
    } else if process_on() {
        "on"
    } else if cfg!(target_arch = "aarch64") && std::env::var_os("BURITI_ACCELERATE").is_none() {
        // a72: without the switch each chat model is tried at its load (`macauto.rs`); its own line says what was chosen
        "chosen for each model when it loads"
    } else {
        "off"
    };
    format!("Prompt reading through Accelerate: {s}")
}

/// `out = W . xs` for `n` activations: `row(r)` gives the stored bytes of weight row `r` in the format `dt`; `out` is token by token, `rows` values each.
pub(crate) fn matmat<'a>(dt: Dtype, row: &(dyn Fn(usize) -> &'a [u8] + Sync), rows: usize, cols: usize, xs: &[f32], n: usize, out: &mut [f32]) {
    assert!(xs.len() == n * cols && out.len() == n * rows, "matrix shapes do not match");
    let block = (BLOCK_VALUES / cols.max(1)).clamp(MIN_TOKENS, rows.max(MIN_TOKENS));
    matmat_blocks(dt, row, rows, cols, xs, out, block)
}

fn matmat_blocks<'a>(dt: Dtype, row: &(dyn Fn(usize) -> &'a [u8] + Sync), rows: usize, cols: usize, xs: &[f32], out: &mut [f32], block: usize) {
    std::thread_local! {
        static SCRATCH: std::cell::Cell<Vec<f32>> = const { std::cell::Cell::new(Vec::new()) };
    }
    // taken out of the cell while in use: rayon may run another product on this thread while it waits for the rows of this one
    let mut w = SCRATCH.with(|c| c.take());
    if w.len() < block * cols {
        w.resize(block * cols, 0.0);
    }
    let mut r0 = 0;
    while r0 < rows {
        let mut nr = block.min(rows - r0);
        if plant() == 1 && r0 + nr == rows && nr > 1 {
            nr -= 1; // planted: the last block loses a row
        }
        let part = &mut w[..nr * cols];
        if !(plant() == 5 && r0 > 0) {
            // planted 5: the second block multiplies the weights of the first
            part.par_chunks_mut(cols).with_min_len(4).enumerate().for_each(|(j, d)| dequant_row(dt, row(r0 + j), d));
        }
        let first = if plant() == 2 && r0 > 0 { r0 - 1 } else { r0 }; // planted: the second block lands one column early
        multiply(xs, part, cols, out, rows, first);
        r0 += block;
    }
    SCRATCH.with(|c| c.set(w));
}

/// Planted defects (tests only, `BURITI_PLANT_A65_BLAS=<n>`): 1 the last block loses a row, 2 the second block lands one column early, 3 a
/// single token goes through the library, 4 the switch is on by default, 5 the second block reuses the weights of the first, 6 the batch is not raised.
#[cfg(test)]
fn plant() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A65_BLAS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

#[cfg(not(test))]
#[inline(always)]
fn plant() -> u32 {
    0
}

#[cfg(test)]
#[path = "blas_tests.rs"]
mod tests;
