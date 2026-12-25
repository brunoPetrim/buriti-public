//! The Q2_0 writer (A55-QUANT, ROADMAP R119): groups of 64 weights, 18-byte blocks, the format of `Ternary-Bonsai-8B-Q2_0_g64.gguf`.
//!
//! Layout (the one `native/lowbit.rs` reads): bytes 0..2 the f16 scale `d`, bytes 2..18 sixteen bytes of 2-bit codes; weight `j` is
//! `(qs[j / 4] >> (2 * (j % 4))) & 3` and means `(code - 1) * d`. The writer only produces the codes 0, 1 and 2 (-d, 0, +d); the
//! code 3 (+2d) is read by the engine but never written, as the comment of `lowbit.rs` says about the ggml quantizer.
//!
//! THE RULE, found by comparing with `llama-quantize` b13683 on the F16 source of Qwen3 0.6B (2026-12-25, ROADMAP R119; the first version of this
//! writer, from memory, differed in 7% of the blocks of every weight tensor): the scale is `d = max |x|` of the group (equal in 2000 of 2000
//! blocks of one tensor), `id = 1 / d` in f32, `v = x * id` in f32, and the code is `clamp(round(v) + 1, 0, 2)` with `round` = half away
//! from zero (`roundf`). The first version used `floor(v + 1.5)`, which differs on the values that sit on a tie after the f32 product.
//! The importance weights are not used (the reference has no use of them for this type in the run that was compared).

use super::{errplan::plant55, kernels::put_f16};

/// Quantizes ONE group of 64 weights into an 18-byte block.
pub(super) fn q2_0(x: &[f32], y: &mut [u8]) {
    debug_assert!(x.len() == 64 && y.len() == 18);
    let mut amax = 0.0f32;
    for &v in x {
        amax = amax.max(v.abs());
    }
    let d = amax;
    let id = if d != 0.0 { 1.0 / d } else { 0.0 };
    if plant55(10) {
        // planted: the scale goes to the end of the block instead of the start
        put_f16(&mut y[16..], d);
    } else {
        put_f16(y, d);
    }
    // planted 11: the level is cut toward zero instead of rounded; planted 12: the levels are shifted by one code (the code 3 would be written)
    let shift: i32 = if plant55(12) { 2 } else { 1 };
    for b in 0..16 {
        let mut byte = 0u8;
        for c in 0..4 {
            let v = x[b * 4 + c] * id;
            let r = if plant55(11) { v.trunc() } else { v.round() };
            let code = (r as i32 + shift).clamp(0, 3) as u8;
            byte |= code << (2 * c);
        }
        if plant55(10) {
            y[b] = byte; // the codes overwrite the scale bytes 0..2 (the layout is wrong on purpose)
        } else {
            y[2 + b] = byte;
        }
    }
}
