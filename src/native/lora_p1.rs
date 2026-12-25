//! LoRA training, step P1 (`docs/LORA-TRAINING.md`): the loss only on the assistant tokens and a faster output head.
//! Part of the program since A24-LORAP1 (tests and planted-bug hooks stay `#[cfg(test)]`). Child module of `lora_p0` (it reuses the private P0 pieces: the layer
//! forward and backward, the LoRA pair, the tile helpers, the synthetic layers).
//!
//! The two levers named by D278 (the 152k-word head cost about 61 ms per position in P0 and dominated the step):
//!
//! 1. **The loss mask.** A training example is a chat rendered by the model's own template. Only the tokens the model must
//!    WRITE count: the content of each assistant turn AND its end-of-turn token (`<|im_end|>`, `<|eot_id|>`); the header that
//!    opens the turn (`<|im_start|>assistant\n`) is given to the model at inference time and does not count, and neither does
//!    anything after the end-of-turn token (the `\n` that ChatML puts after `<|im_end|>`, system and user turns). The rule is
//!    the pure function [`assistant_targets`] over token ids and two token sequences ([`TurnMarkers`]); [`loss_plan`] turns the
//!    counted tokens into (hidden position, target) pairs: the hidden state of position j-1 predicts token j. The head, its
//!    softmax and its backward run ONLY on those positions. The layers still run over every token (the context is needed), but
//!    nothing after the last counted position is run at all (`t_run`): causal attention makes those positions irrelevant.
//! 2. **A faster head** ([`head_masked`]). P0 did three products per position and vocabulary row (logits for the log-sum-exp,
//!    the logits again for the probabilities, then `dh = W^T (p - y)`); here the logits of a block of positions are KEPT
//!    (`pos_block x vocab` floats, 19 MB at 32 positions and 152k words), so a block costs two products: logits, then `dh`.
//!    The softmax is the safe form (log-sum-exp with the maximum subtracted, summed in f64 across tiles). The logits of
//!    several positions are produced per pass over a weight row with a kernel whose result for one position does not depend
//!    on the other positions or on the group size (1, 4, 8: bit-identical, the same rule as the engine kernels), and the
//!    backward is deterministic whatever the thread count (fixed groups of tiles, partial sums added in group order).
//!    OPTIONAL, `int8_fwd`: the logits use the engine's own int8 kernels (`dot_row_q`, `dot_row_q_x4`, `dot_row_q_x8` over the
//!    stored weight rows, no dequantization). That is NOT exact against the float path: the activation is quantized to int8
//!    (the ~0.5% noise the engine always has, D39); its results are batch-invariant (the engine invariant). What stays in
//!    float on purpose: the backward `dh = W^T g` (the engine has no transposed quantized kernel; the weights are dequantized
//!    in tiles with `dequant_row`, exact), the softmax, the loss, everything of the layers, the LoRA matrices and the gradients.
//!
//! Tests (all `#[test]`, no model file, the synthetic models of P0): the pure mask rule on hand-made token lists, the head
//! against an f64 reference (moderate and huge logits) and against the P0 head, batch and thread invariance (bit equality),
//! "the mask only selects" (masked run bit-equal to a run over the gathered rows), the int8 path (kernel identity 1/4/8, close to
//! float, batch invariant), finite differences of the masked loss on a two-layer synthetic model for EVERY LoRA matrix, and a set
//! of equalities (checkpointing, trimming, per-position average). `BURITI_PLANT_A19_LORAP1=<1..11>` plants a bug; every one is
//! caught (the test `a19_lorap1_planted_bugs_are_caught` plants them in process). The ignored `a19_lorap1_real_*` tests need the
//! Qwen 2.5 0.5B Q4_0 file: see their doc comments.
#![allow(dead_code)]

use super::*;
use crate::native::kernels::{dot_row_q, dot_row_q_x4, dot_row_q_x8, Act};
use rayon::prelude::*;
use std::borrow::Cow;
#[cfg(test)]
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::path::Path;

// ---------------------------------------------------------------------------------------------------------------------
// 1. The loss mask (pure functions)
// ---------------------------------------------------------------------------------------------------------------------

/// The token sequences that open and close an assistant turn in a chat rendered by the model's template.
/// ChatML (Qwen): start = `<|im_start|>` + the tokens of `assistant\n`, end = `<|im_end|>`.
/// Llama 3: start = `<|start_header_id|>` `assistant` `<|end_header_id|>` + the tokens of `\n\n`, end = `<|eot_id|>`.
#[derive(Clone, Debug, PartialEq)]
struct TurnMarkers {
    start: Vec<u32>,
    end: Vec<u32>,
}

/// The tokens that count for the loss.
#[derive(Clone, Debug, PartialEq)]
struct Spans {
    /// indices j (ascending, each at least 1) of the tokens the model is trained to write
    targets: Vec<usize>,
    /// assistant turns that have at least one counted token
    turns: usize,
    /// the last assistant turn has no end-of-turn token (the example was cut by the context length)
    unterminated: bool,
}

/// THE RULE. Scan the token list; every occurrence of `start` opens an assistant turn; the turn lasts up to the next occurrence
/// of `end`; the tokens after `start` up to and INCLUDING the `end` tokens count. A turn that never closes counts up to the end
/// of the list (a cut example) and is flagged; a `start` at the very end (the generation prompt that the template appends) counts
/// nothing. Text never becomes a special token in this engine (the tokenizer refuses it), so a user message cannot fake a marker.
/// Planted bugs: 1 the span starts one token early (the last header token counts), 2 the end-of-turn token is dropped.
fn assistant_targets(tokens: &[u32], m: &TurnMarkers, plant: u32) -> Result<Spans, String> {
    if m.start.is_empty() || m.end.is_empty() {
        return Err("the assistant start and end markers must not be empty".to_string());
    }
    let n = tokens.len();
    let mut targets: Vec<usize> = Vec::new();
    let (mut turns, mut unterminated) = (0usize, false);
    let mut i = 0usize;
    while i < n {
        if !tokens[i..].starts_with(&m.start) {
            i += 1;
            continue;
        }
        let begin = i + m.start.len();
        let mut found: Option<usize> = None;
        let mut k = begin;
        while k < n {
            if tokens[k..].starts_with(&m.end) {
                found = Some(k);
                break;
            }
            k += 1;
        }
        let (to, next) = match found {
            Some(k) => (if plant == 2 { k } else { k + m.end.len() }, k + m.end.len()),
            None => (n, n),
        };
        if found.is_none() && begin < n {
            unterminated = true;
        }
        if to > begin {
            turns += 1;
        }
        let from = if plant == 1 { begin.saturating_sub(1) } else { begin };
        for j in from..to {
            if j >= 1 {
                targets.push(j);
            }
        }
        i = next;
    }
    Ok(Spans { targets, turns, unterminated })
}

/// What the head has to do for one example.
#[derive(Clone, Debug, PartialEq)]
struct LossPlan {
    /// hidden positions whose logits are used
    pos: Vec<usize>,
    /// the token each of them must predict
    target: Vec<usize>,
    /// tokens that have to run through the layers: positions after the last counted one cannot change the loss (causal attention)
    t_run: usize,
    /// A56-GRPO (the hook): an optional weight per counted position (same order as `pos`). With `Some(w)` the gradient of counted position `o`
    /// is `w[o] * (softmax - onehot) / n` instead of `(softmax - onehot) / n`; `None` is the old arithmetic, bit for bit.
    weights: Option<Vec<f32>>,
}

/// (position, target) pairs: the hidden state of position j-1 predicts token j.
/// Planted bugs: 7 position j instead of j-1 (an off-by-one that trains the model to copy), 11 `t_run` one short.
fn loss_plan(tokens: &[u32], targets: &[usize], plant: u32) -> LossPlan {
    let mut pos = Vec::with_capacity(targets.len());
    let mut target = Vec::with_capacity(targets.len());
    for &j in targets {
        assert!(j >= 1 && j < tokens.len(), "target index {j} is outside the token list");
        pos.push(if plant == 7 { j } else { j - 1 });
        target.push(tokens[j] as usize);
    }
    let t_run = match pos.iter().max() {
        Some(&mx) => {
            if plant == 11 {
                mx
            } else {
                mx + 1
            }
        }
        None => 0,
    };
    LossPlan { pos, target, t_run, weights: None }
}

/// The P0 behaviour: every token after the first is a target.
fn unmasked_targets(n: usize) -> Vec<usize> {
    (1..n).collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Head kernels: a dot product whose result for one position does not depend on the group size
// ---------------------------------------------------------------------------------------------------------------------

/// `N` dot products with the same weight row `w` (the loads of `w` are shared). Per position the arithmetic is: 8 lane
/// accumulators over the multiples of 8, the lanes summed in order, then the remainder: the SAME for every `N`, so a position
/// gives bit-identical results in a group of 1, 4 or 8.
#[inline(always)]
fn dot_n<const N: usize>(xs: [&[f32]; N], w: &[f32]) -> [f32; N] {
    let n = w.len();
    let mut acc = [[0f32; 8]; N];
    let nc = n / 8 * 8;
    let mut i = 0;
    while i < nc {
        for q in 0..N {
            let x = &xs[q][..n];
            for l in 0..8 {
                acc[q][l] += x[i + l] * w[i + l];
            }
        }
        i += 8;
    }
    let mut r = [0f32; N];
    for q in 0..N {
        r[q] = acc[q].iter().sum::<f32>();
    }
    for j in nc..n {
        let wv = w[j];
        for q in 0..N {
            r[q] += xs[q][j] * wv;
        }
    }
    r
}

/// `y[q * n + o] = dot(hb[q], tile[o])` for `q` in `0..p`, `o` in `0..n` (`hb` is `[p, k]`, `tile` is `[n, k]`).
#[inline(always)]
fn fwd_float_impl(hb: &[f32], p: usize, k: usize, tile: &[f32], n: usize, y: &mut [f32]) {
    for o in 0..n {
        let w = &tile[o * k..(o + 1) * k];
        let mut i = 0;
        while i + 8 <= p {
            let xs: [&[f32]; 8] = std::array::from_fn(|q| &hb[(i + q) * k..(i + q + 1) * k]);
            let r = dot_n::<8>(xs, w);
            for q in 0..8 {
                y[(i + q) * n + o] = r[q];
            }
            i += 8;
        }
        while i + 4 <= p {
            let xs: [&[f32]; 4] = std::array::from_fn(|q| &hb[(i + q) * k..(i + q + 1) * k]);
            let r = dot_n::<4>(xs, w);
            for q in 0..4 {
                y[(i + q) * n + o] = r[q];
            }
            i += 4;
        }
        while i < p {
            let xs: [&[f32]; 1] = [&hb[i * k..(i + 1) * k]];
            y[i * n + o] = dot_n::<1>(xs, w)[0];
            i += 1;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn fwd_float_avx2(hb: &[f32], p: usize, k: usize, tile: &[f32], n: usize, y: &mut [f32]) {
    fwd_float_impl(hb, p, k, tile, n, y)
}

fn fwd_float(hb: &[f32], p: usize, k: usize, tile: &[f32], n: usize, y: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::native::quant::has_avx2_fma_for_test() {
            // SAFETY: the CPU has AVX2 and FMA (checked at run time).
            unsafe { fwd_float_avx2(hb, p, k, tile, n, y) };
            return;
        }
    }
    fwd_float_impl(hb, p, k, tile, n, y)
}

/// The logits of one tile with the engine's int8 kernels over the STORED weight rows (no dequantization): 8, then 4, then 1
/// activations per pass over a row (the engine guarantees the same bits for every grouping). Planted bug 9: in a group of 4 or
/// 8 the second position uses the first position's activation.
fn fwd_int8(w: &Mat, acts: &[Act], r0: usize, n: usize, plant: u32, y: &mut [f32]) {
    let p = acts.len();
    for o in 0..n {
        let row = &w.bytes[(r0 + o) * w.row_bytes..(r0 + o + 1) * w.row_bytes];
        let mut i = 0;
        while i + 8 <= p {
            let a: [&Act; 8] = std::array::from_fn(|q| &acts[i + if plant == 9 && q == 1 { 0 } else { q }]);
            let r = dot_row_q_x8(w.dtype, row, a);
            for q in 0..8 {
                y[(i + q) * n + o] = r[q];
            }
            i += 8;
        }
        while i + 4 <= p {
            let a: [&Act; 4] = std::array::from_fn(|q| &acts[i + if plant == 9 && q == 1 { 0 } else { q }]);
            let r = dot_row_q_x4(w.dtype, row, a);
            for q in 0..4 {
                y[(i + q) * n + o] = r[q];
            }
            i += 4;
        }
        while i < p {
            y[i * n + o] = dot_row_q(w.dtype, row, &acts[i]);
            i += 1;
        }
    }
}

/// `acc[i] += sum_o g[o] * tile[o * k + i]` (the backward of the head for one position over one tile of vocabulary rows):
/// four rows per pass, the rows in ascending order, so the sum order is fixed.
#[inline(always)]
fn bwd_row_impl(g: &[f32], tile: &[f32], n: usize, k: usize, acc: &mut [f32]) {
    let acc = &mut acc[..k];
    let mut o = 0;
    while o + 4 <= n {
        let w0 = &tile[o * k..(o + 1) * k];
        let w1 = &tile[(o + 1) * k..(o + 2) * k];
        let w2 = &tile[(o + 2) * k..(o + 3) * k];
        let w3 = &tile[(o + 3) * k..(o + 4) * k];
        let (g0, g1, g2, g3) = (g[o], g[o + 1], g[o + 2], g[o + 3]);
        for i in 0..k {
            acc[i] += g0 * w0[i] + g1 * w1[i] + g2 * w2[i] + g3 * w3[i];
        }
        o += 4;
    }
    while o < n {
        let w = &tile[o * k..(o + 1) * k];
        let g0 = g[o];
        for i in 0..k {
            acc[i] += g0 * w[i];
        }
        o += 1;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn bwd_row_avx2(g: &[f32], tile: &[f32], n: usize, k: usize, acc: &mut [f32]) {
    bwd_row_impl(g, tile, n, k, acc)
}

fn bwd_row(g: &[f32], tile: &[f32], n: usize, k: usize, acc: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    {
        if crate::native::quant::has_avx2_fma_for_test() {
            // SAFETY: the CPU has AVX2 and FMA (checked at run time).
            unsafe { bwd_row_avx2(g, tile, n, k, acc) };
            return;
        }
    }
    bwd_row_impl(g, tile, n, k, acc)
}

/// Planted bug 4: the tile (`[n, k]` row-major) read as if it were `[k, n]` (the wrong transpose of the head backward).
fn bwd_row_wrong(g: &[f32], tile: &[f32], n: usize, k: usize, acc: &mut [f32]) {
    for o in 0..n {
        for i in 0..k {
            acc[i] += g[o] * tile[i * n + o];
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. The masked head
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct HeadCfg {
    /// vocabulary rows per tile (one f32 tile of `tile_rows x k` floats is dequantized at a time)
    tile_rows: usize,
    /// tiles per group of the backward: a FIXED number, so that the sum order does not depend on the thread count
    group_tiles: usize,
    /// positions per block (the logits of a block are kept: `pos_block x vocab` floats)
    pos_block: usize,
    /// logits with the engine's int8 kernels when the head's format allows (NOT exact against float, see the module doc)
    int8_fwd: bool,
}

impl HeadCfg {
    fn standard(k: usize) -> HeadCfg {
        HeadCfg { tile_rows: (32768 / k.max(1)).clamp(4, 512), group_tiles: 128, pos_block: 32, int8_fwd: false }
    }
}

#[derive(Clone, Debug)]
struct HeadOut {
    /// mean cross-entropy over the counted positions
    loss: f64,
    /// counted positions
    n: usize,
    /// positions the head actually ran on (equals `n`: the saving of the mask is `1 - n / t`)
    positions_run: usize,
    /// the logits came from the int8 kernels
    int8_used: bool,
}

struct TileFwd {
    /// `[p, n]` logits of the block for this tile
    logits: Vec<f32>,
    mx: Vec<f32>,
    se: Vec<f32>,
    tgt: Vec<f32>,
}

/// Mean cross-entropy over the counted positions `pos` (rows of `h`, `[t_h, k]`) with the frozen head `w` (`[vocab, k]`), and
/// `dh += dL/dh` at those rows (all other rows of `dh` are untouched). Blocks of `pos_block` positions: pass A computes the
/// logits tile by tile and keeps them, with the per-tile maximum and sum of exponentials; the log-sum-exp is combined in f64 in
/// tile order; pass B recomputes only the dequantized tile and forms `g = (softmax - onehot) / n` from the kept logits, then
/// `dh += g W`. Planted bugs: 3 no maximum subtraction in the softmax, 4 wrong transpose in the backward, 5 the `-1` of the
/// target missing, 6 the mean taken over `t_h` instead of the counted positions, 8 the last partial block dropped, 9 see
/// `fwd_int8`.
fn head_masked(cx: Cx, hc: &HeadCfg, w: &Mat, h: &[f32], t_h: usize, pos: &[usize], targets: &[usize], dh: &mut [f32], plant: u32) -> HeadOut {
    head_masked_w(cx, hc, w, h, t_h, pos, targets, dh, plant, None)
}

/// [`head_masked`] with the A56-GRPO hook: `weights` (one finite number per counted position, same order as `pos`) multiplies the gradient
/// of each position, `g[o] = weights[q] * (softmax - onehot) / n`. The REPORTED loss is still the plain mean cross-entropy (the weights only
/// shape the gradient). `None` runs exactly the arithmetic of `head_masked` before the hook (`pr * inv_n`, no extra multiplication), and a
/// weight of exactly 1.0 gives the same bits too (`inv_n * 1.0 == inv_n`). Planted (`grpo::plant56`): 1 the block-relative index is used for
/// the weight (right for the first block only), 2 the weights are ignored.
fn head_masked_w(cx: Cx, hc: &HeadCfg, w: &Mat, h: &[f32], t_h: usize, pos: &[usize], targets: &[usize], dh: &mut [f32], plant: u32, weights: Option<&[f32]>) -> HeadOut {
    let weights = if crate::grpo::plant56(2) { None } else { weights };
    if let Some(ws) = weights {
        assert_eq!(ws.len(), pos.len(), "one weight per counted position");
        assert!(ws.iter().all(|x| x.is_finite()), "a weight is not finite");
    }
    let (v, k) = (w.rows, w.cols);
    assert_eq!(h.len(), t_h * k);
    assert_eq!(dh.len(), t_h * k);
    assert_eq!(pos.len(), targets.len());
    assert!(pos.iter().all(|&p| p < t_h), "a loss position is outside the hidden states");
    assert!(targets.iter().all(|&x| x < v), "a target is outside the vocabulary");
    let n_tot = pos.len();
    if n_tot == 0 {
        return HeadOut { loss: 0.0, n: 0, positions_run: 0, int8_used: false };
    }
    let tr = hc.tile_rows.max(1);
    let starts: Vec<usize> = (0..v).step_by(tr).collect();
    let inv_n = if plant == 6 { 1.0 / t_h as f32 } else { 1.0 / n_tot as f32 };
    let loss_div = if plant == 6 { t_h as f64 } else { n_tot as f64 };
    let (be, _) = w.dtype.block();
    let int8_ok = hc.int8_fwd && k % be == 0 && !matches!(w.dtype, Dtype::F32 | Dtype::F16 | Dtype::BF16);
    let pb = hc.pos_block.max(1);
    let mut loss_sum = 0f64;
    let mut positions_run = 0usize;
    let mut int8_used = false;
    let mut start_i = 0usize;
    while start_i < n_tot {
        let end_i = (start_i + pb).min(n_tot);
        if plant == 8 && end_i - start_i < pb {
            break;
        }
        let p = end_i - start_i;
        let mut hb = vec![0f32; p * k];
        for q in 0..p {
            let row = pos[start_i + q];
            hb[q * k..(q + 1) * k].copy_from_slice(&h[row * k..(row + 1) * k]);
        }
        let tg: Vec<usize> = targets[start_i..end_i].to_vec();
        let acts: Option<Vec<Act>> = if int8_ok {
            let all: Vec<Option<Act>> = (0..p).map(|q| Act::new(w.dtype, &hb[q * k..(q + 1) * k])).collect();
            if all.iter().all(|a| a.is_some()) {
                Some(all.into_iter().map(|a| a.unwrap()).collect())
            } else {
                None
            }
        } else {
            None
        };
        if acts.is_some() {
            int8_used = true;
        }
        // pass A: logits per tile
        let fwd = |&r0: &usize| -> TileFwd {
            let r1 = (r0 + tr).min(v);
            let n = r1 - r0;
            let mut logits = vec![0f32; p * n];
            match &acts {
                Some(a) => fwd_int8(w, a, r0, n, plant, &mut logits),
                None => {
                    let mut tile = vec![0f32; n * k];
                    w.dequant_rows(r0, r1, &mut tile);
                    fwd_float(&hb, p, k, &tile, n, &mut logits);
                }
            }
            let mut mx = vec![0f32; p];
            let mut se = vec![0f32; p];
            let mut tgt = vec![f32::NEG_INFINITY; p];
            for q in 0..p {
                let row = &logits[q * n..(q + 1) * n];
                // planted bug 3: the maximum is not subtracted
                let m = if plant == 3 { 0.0 } else { row.iter().cloned().fold(f32::NEG_INFINITY, f32::max) };
                mx[q] = m;
                se[q] = row.iter().map(|l| (*l - m).exp()).sum::<f32>();
                if tg[q] >= r0 && tg[q] < r1 {
                    tgt[q] = row[tg[q] - r0];
                }
            }
            TileFwd { logits, mx, se, tgt }
        };
        let fw: Vec<TileFwd> = if cx.par { starts.par_iter().map(fwd).collect() } else { starts.iter().map(fwd).collect() };
        // the log-sum-exp in f64, tiles in order
        let mut gm = vec![f32::NEG_INFINITY; p];
        for f in &fw {
            for q in 0..p {
                gm[q] = gm[q].max(f.mx[q]);
            }
        }
        let mut gs = vec![0f64; p];
        let mut tgt = vec![f32::NEG_INFINITY; p];
        for f in &fw {
            for q in 0..p {
                gs[q] += f.se[q] as f64 * ((f.mx[q] - gm[q]) as f64).exp();
                tgt[q] = tgt[q].max(f.tgt[q]);
            }
        }
        let lse64: Vec<f64> = (0..p).map(|q| gm[q] as f64 + gs[q].ln()).collect();
        let lse32: Vec<f32> = lse64.iter().map(|&x| x as f32).collect();
        for q in 0..p {
            loss_sum += lse64[q] - tgt[q] as f64;
        }
        // pass B: dh from the kept logits, groups of tiles of a fixed size
        let groups: Vec<&[usize]> = starts.chunks(hc.group_tiles.max(1)).collect();
        let bwd = |grp: &&[usize]| -> Vec<f32> {
            let mut acc = vec![0f32; p * k];
            let mut g = vec![0f32; tr];
            for &r0 in grp.iter() {
                let r1 = (r0 + tr).min(v);
                let n = r1 - r0;
                let mut tile = vec![0f32; n * k];
                w.dequant_rows(r0, r1, &mut tile);
                let tf = &fw[r0 / tr];
                for q in 0..p {
                    let l = &tf.logits[q * n..(q + 1) * n];
                    // the A56-GRPO hook: the scale of this position (`1 / n` alone without weights: the old arithmetic)
                    let inv_q = match weights {
                        None => inv_n,
                        Some(ws) => inv_n * ws[if crate::grpo::plant56(1) { q } else { start_i + q }],
                    };
                    for o in 0..n {
                        let mut pr = (l[o] - lse32[q]).exp();
                        // planted bug 5: no `- onehot`
                        if plant != 5 && tg[q] == r0 + o {
                            pr -= 1.0;
                        }
                        g[o] = pr * inv_q;
                    }
                    let a = &mut acc[q * k..(q + 1) * k];
                    if plant == 4 {
                        bwd_row_wrong(&g[..n], &tile, n, k, a);
                    } else {
                        bwd_row(&g[..n], &tile, n, k, a);
                    }
                }
            }
            acc
        };
        let parts: Vec<Vec<f32>> = if cx.par { groups.par_iter().map(bwd).collect() } else { groups.iter().map(bwd).collect() };
        let mut blk = vec![0f32; p * k];
        for part in &parts {
            for (a, b) in blk.iter_mut().zip(part.iter()) {
                *a += *b;
            }
        }
        for q in 0..p {
            let row = pos[start_i + q];
            for (a, b) in dh[row * k..(row + 1) * k].iter_mut().zip(blk[q * k..(q + 1) * k].iter()) {
                *a += *b;
            }
        }
        positions_run += p;
        start_i = end_i;
    }
    HeadOut { loss: loss_sum / loss_div, n: n_tot, positions_run, int8_used }
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. A synthetic model: embeddings, layers (the P0 layer with its LoRA pairs), output norm, head
// ---------------------------------------------------------------------------------------------------------------------

struct TinyModel {
    c: Cfg,
    layers: Vec<LayerW<'static>>,
    lora: Vec<LayerLora>,
    emb: Vec<f32>,
    out_norm: Vec<f32>,
    head: Mat<'static>,
    scale: f32,
    vocab: usize,
}

fn tiny_model(c: &Cfg, n_layer: usize, vocab: usize, r: usize, seed: u64) -> TinyModel {
    let mut layers = Vec::new();
    let mut lora = Vec::new();
    for li in 0..n_layer {
        let s = synth(c, 1, r, seed + 17 * li as u64);
        layers.push(s.w);
        lora.push(s.lo);
    }
    let mut rng = Rng((seed ^ 0xABCDEF) | 1);
    let emb: Vec<f32> = (0..vocab * c.d).map(|_| rng.f()).collect();
    let out_norm: Vec<f32> = (0..c.d).map(|_| 1.0 + 0.2 * rng.f()).collect();
    let hs = 3.0 / (c.d as f32).sqrt();
    let hv: Vec<f32> = (0..vocab * c.d).map(|_| rng.f() * hs).collect();
    TinyModel { c: c.clone(), layers, lora, emb, out_norm, head: Mat::from_f32(&hv, vocab, c.d), scale: 2.0, vocab }
}

struct StepOut {
    loss: f64,
    n: usize,
    t: usize,
    positions_run: usize,
    grads: Vec<LayerGrad>,
}

/// One masked training step on the synthetic model: forward over `t` tokens (`t_run` when `trim`, else every token), the masked
/// head, and (when `want_grad`) the backward through the output norm and the layers, with or without gradient checkpointing
/// (`ckpt`: only the layer inputs are kept and each layer is run again in the backward). Planted bug 10: the recomputation
/// of a layer starts from the input of the layer before it.
fn step(cx: Cx, m: &TinyModel, tokens: &[u32], plan: &LossPlan, ckpt: bool, trim: bool, want_grad: bool, hc: &HeadCfg, plant: u32) -> StepOut {
    let c = &m.c;
    let d = c.d;
    let t = if trim { plan.t_run } else { tokens.len() };
    assert!(t <= tokens.len());
    let cs = rope_table(c, t);
    let mut x = vec![0f32; t * d];
    for ti in 0..t {
        let id = tokens[ti] as usize;
        x[ti * d..(ti + 1) * d].copy_from_slice(&m.emb[id * d..(id + 1) * d]);
    }
    let nl = m.layers.len();
    let mut xs: Vec<Vec<f32>> = Vec::new();
    let mut tapes: Vec<Tape> = Vec::new();
    for li in 0..nl {
        if ckpt {
            xs.push(x.clone());
        }
        let (y, tp) = layer_fwd(cx, c, &m.layers[li], Some(&m.lora[li]), m.scale, &x, t, &cs);
        if want_grad && !ckpt {
            tapes.push(tp);
        }
        x = y;
    }
    let mut hn = vec![0f32; t * d];
    let mut rs = vec![0f32; t];
    rmsnorm_fwd(&x, &m.out_norm, d, c.eps, &mut hn, &mut rs);
    let mut dh = vec![0f32; t * d];
    let out = head_masked(cx, hc, &m.head, &hn, t, &plan.pos, &plan.target, &mut dh, plant);
    let mut grads: Vec<LayerGrad> = m.lora.iter().map(|l| l.zeros_like()).collect();
    if want_grad {
        let mut dy = vec![0f32; t * d];
        rmsnorm_bwd(&x, &m.out_norm, &rs, &dh, d, &mut dy, 0);
        for li in (0..nl).rev() {
            let tp = if ckpt {
                let src = if plant == 10 { li.saturating_sub(1) } else { li };
                layer_fwd(cx, c, &m.layers[li], Some(&m.lora[li]), m.scale, &xs[src], t, &cs).1
            } else {
                tapes.pop().expect("one tape per layer")
            };
            dy = layer_bwd(cx, c, &m.layers[li], Some(&m.lora[li]), m.scale, &tp, &dy, t, &cs, &mut grads[li], 0);
        }
    }
    StepOut { loss: out.loss, n: out.n, t, positions_run: out.positions_run, grads }
}

fn pv(m: &mut TinyModel, li: usize, mi: usize, which: usize) -> &mut Vec<f32> {
    let l = m.lora[li].m[mi].as_mut().expect("adapted matrix");
    if which == 0 {
        &mut l.a
    } else {
        &mut l.bt
    }
}

fn grad_of(g: &[LayerGrad], li: usize, mi: usize, which: usize) -> &Vec<f32> {
    let x = g[li].g[mi].as_ref().expect("gradient of an adapted matrix");
    if which == 0 {
        &x.da
    } else {
        &x.dbt
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. Helpers of the checks
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
fn plant_a19() -> u32 {
    std::env::var("BURITI_PLANT_A19_LORAP1").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

/// A hand-made chat: 0..6 user turn, 7..13 assistant turn (`30 31 | 8 9 10 | 32 | 34`), 14..18 user, 19..24 assistant
/// (`30 31 | 13 14 | 32 | 34`), 25..26 the generation prompt that the template appends (no content). `30` = the turn opener,
/// `31` = the assistant role (and its newline), `33` = the user role, `32` = the end-of-turn token, `34` = the newline after it.
const TOK: [u32; 27] = [30, 33, 5, 6, 7, 32, 34, 30, 31, 8, 9, 10, 32, 34, 30, 33, 12, 32, 34, 30, 31, 13, 14, 32, 34, 30, 31];

fn chatml_markers() -> TurnMarkers {
    TurnMarkers { start: vec![30, 31], end: vec![32] }
}

fn int8_available() -> bool {
    Act::new(Dtype::Q8_0, &[0.5f32; 32]).is_some()
}

/// A random head and its f32 values.
fn synth_head(rng: &mut Rng, v: usize, k: usize) -> (Vec<f32>, Mat<'static>) {
    let s = 1.7 / (k as f32).sqrt();
    let wv: Vec<f32> = (0..v * k).map(|_| rng.f() * s).collect();
    let m = Mat::from_f32(&wv, v, k);
    (wv, m)
}

/// A head in Q8_0 or Q4_0 built from raw blocks (scales are powers of two that f16 holds exactly: 1/64, 1/32, 1/128).
fn quant_head(rng: &mut Rng, v: usize, k: usize, dtype: Dtype) -> Mat<'static> {
    let (be, bb) = dtype.block();
    assert!(k % be == 0);
    let nb = k / be;
    let rb = nb * bb;
    let scales: [u16; 3] = [0x2400, 0x2800, 0x2000];
    let mut bytes: Vec<u8> = Vec::with_capacity(v * rb);
    for _ in 0..v {
        for _ in 0..nb {
            let sc = scales[(rng.next() % 3) as usize];
            bytes.extend_from_slice(&sc.to_le_bytes());
            if dtype == Dtype::Q8_0 {
                for _ in 0..32 {
                    bytes.push(((rng.next() % 255) as i32 - 127) as i8 as u8);
                }
            } else {
                for _ in 0..16 {
                    bytes.push((rng.next() & 0xFF) as u8);
                }
            }
        }
    }
    assert_eq!(bytes.len(), v * rb);
    Mat { dtype, bytes: Cow::Owned(bytes), rows: v, cols: k, row_bytes: rb }
}

/// f64 reference: (mean loss over the counted positions, dh `[t_h, k]`, the largest |logit|).
fn ref_head(wv: &[f32], v: usize, k: usize, h: &[f32], pos: &[usize], tg: &[usize]) -> (f64, Vec<f64>, f64) {
    let n = pos.len();
    let t_h = h.len() / k;
    let mut dh = vec![0f64; t_h * k];
    let (mut loss, mut maxl) = (0f64, 0f64);
    for (i, &p) in pos.iter().enumerate() {
        let hr = &h[p * k..(p + 1) * k];
        let logits: Vec<f64> = (0..v).map(|o| (0..k).map(|j| hr[j] as f64 * wv[o * k + j] as f64).sum::<f64>()).collect();
        let m = logits.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let s: f64 = logits.iter().map(|l| (l - m).exp()).sum::<f64>();
        let lse = m + s.ln();
        loss += lse - logits[tg[i]];
        for l in &logits {
            maxl = maxl.max(l.abs());
        }
        for o in 0..v {
            let mut pr = (logits[o] - lse).exp();
            if o == tg[i] {
                pr -= 1.0;
            }
            let g = pr / n as f64;
            for j in 0..k {
                dh[p * k + j] += g * wv[o * k + j] as f64;
            }
        }
    }
    (loss / n as f64, dh, maxl)
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// The 11 counted positions of the head checks over 20 hidden rows.
const HPOS: [usize; 11] = [1, 2, 3, 5, 8, 9, 10, 13, 15, 17, 19];

fn rand_targets(rng: &mut Rng, n: usize, v: usize) -> Vec<usize> {
    (0..n).map(|_| (rng.next() % v as u64) as usize).collect()
}

fn gather_rows(h: &[f32], k: usize, pos: &[usize]) -> Vec<f32> {
    let mut out = Vec::with_capacity(pos.len() * k);
    for &p in pos {
        out.extend_from_slice(&h[p * k..(p + 1) * k]);
    }
    out
}

fn small_cfg(pos_block: usize) -> HeadCfg {
    HeadCfg { tile_rows: 7, group_tiles: 3, pos_block, int8_fwd: false }
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. The checks (each takes the planted-bug number, 0 = none, and returns a text or an error)
// ---------------------------------------------------------------------------------------------------------------------

/// The pure mask rule and the plan, on hand-checked token lists.
fn chk_mask_rule(plant: u32) -> Result<String, String> {
    let m = chatml_markers();
    let sp = assistant_targets(&TOK, &m, plant)?;
    if sp.targets != vec![9usize, 10, 11, 12, 21, 22, 23] || sp.turns != 2 || sp.unterminated {
        return Err(format!("chatml spans wrong: {sp:?}"));
    }
    let lp = loss_plan(&TOK, &sp.targets, plant);
    if lp.pos != vec![8usize, 9, 10, 11, 20, 21, 22] || lp.target != vec![8usize, 9, 10, 32, 13, 14, 32] || lp.t_run != 23 {
        return Err(format!("chatml plan wrong: {lp:?}"));
    }
    // a cut example: the turn has no end token
    let cut = [5u32, 30, 31, 8, 9];
    let sp = assistant_targets(&cut, &m, plant)?;
    if sp.targets != vec![3usize, 4] || sp.turns != 1 || !sp.unterminated {
        return Err(format!("cut example wrong: {sp:?}"));
    }
    // an empty answer still counts its end-of-turn token; a lone generation prompt counts nothing
    let sp = assistant_targets(&[30u32, 31, 32], &m, plant)?;
    if sp.targets != vec![2usize] {
        return Err(format!("empty answer wrong: {sp:?}"));
    }
    let sp = assistant_targets(&[7u32, 30, 31], &m, plant)?;
    if !sp.targets.is_empty() || sp.turns != 0 || sp.unterminated {
        return Err(format!("generation prompt wrong: {sp:?}"));
    }
    // a partial opener is not an opener
    let sp = assistant_targets(&[30u32, 5, 30, 31, 6, 32], &m, plant)?;
    if sp.targets != vec![4usize, 5] {
        return Err(format!("partial opener wrong: {sp:?}"));
    }
    // multi-token markers (Llama 3 style)
    let l3 = TurnMarkers { start: vec![10, 11, 12], end: vec![13, 14] };
    let toks = [1u32, 10, 11, 12, 7, 8, 13, 14, 9, 10, 11, 12, 20, 13, 14];
    let sp = assistant_targets(&toks, &l3, plant)?;
    if sp.targets != vec![4usize, 5, 6, 7, 12, 13, 14] || sp.turns != 2 {
        return Err(format!("multi-token markers wrong: {sp:?}"));
    }
    if assistant_targets(&toks, &TurnMarkers { start: vec![], end: vec![1] }, plant).is_ok() {
        return Err("an empty marker must be refused".to_string());
    }
    if unmasked_targets(5) != vec![1usize, 2, 3, 4] {
        return Err("unmasked targets wrong".to_string());
    }
    Ok("mask rule ok (chatml, cut example, empty answer, generation prompt, partial opener, multi-token markers)".to_string())
}

/// The masked head against an f64 reference (moderate and huge logits, so the max subtraction matters) and against the P0 head.
fn chk_head_reference(plant: u32) -> Result<String, String> {
    let mut rng = Rng(0xA19_0001);
    let (v, k, t_h) = (53usize, 24usize, 20usize);
    let (wv, w) = synth_head(&mut rng, v, k);
    let mut text = String::new();
    for &(sc, tol, name) in &[(1.0f32, 1e-4f64, "moderate"), (120.0f32, 2e-3f64, "huge")] {
        let h: Vec<f32> = (0..t_h * k).map(|_| rng.f() * sc).collect();
        let tg = rand_targets(&mut rng, HPOS.len(), v);
        let (rl, rdh, maxl) = ref_head(&wv, v, k, &h, &HPOS, &tg);
        if sc > 100.0 && maxl < 100.0 {
            return Err(format!("the huge case has no teeth: largest logit {maxl:.1}"));
        }
        let rdh32: Vec<f32> = rdh.iter().map(|x| *x as f32).collect();
        for par in [false, true] {
            let mut dh = vec![0f32; t_h * k];
            let out = head_masked(Cx { par }, &small_cfg(4), &w, &h, t_h, &HPOS, &tg, &mut dh, plant);
            let el = (out.loss - rl).abs() / rl.abs().max(1e-9);
            let ed = max_rel_vec(&dh, &rdh32);
            text.push_str(&format!("  {name} par={par}: loss rel err {el:.2e}, dh rel err {ed:.2e} (largest logit {maxl:.1})\n"));
            if !(el <= tol) || !(ed <= tol) {
                return Err(format!("{name} par={par}: loss rel err {el:e}, dh rel err {ed:e}, tolerance {tol:e} (loss {} vs {rl})\n{text}", out.loss));
            }
            if name == "moderate" {
                // the P0 head (3 products, other tiling and kernels) on the gathered rows gives the same numbers
                let hg = gather_rows(&h, k, &HPOS);
                let mut dhg = vec![0f32; HPOS.len() * k];
                let l0 = head_loss_bwd(Cx { par }, &w, &hg, &tg, HPOS.len(), &mut dhg);
                let e0 = (out.loss - l0).abs() / l0.abs().max(1e-9);
                let mine = gather_rows(&dh, k, &HPOS);
                let ed0 = max_rel_vec(&mine, &dhg);
                text.push_str(&format!("  vs the P0 head par={par}: loss rel diff {e0:.2e}, dh rel diff {ed0:.2e}\n"));
                if !(e0 <= 1e-4) || !(ed0 <= 1e-4) {
                    return Err(format!("differs from the P0 head: loss {e0:e}, dh {ed0:e}\n{text}"));
                }
            }
        }
    }
    Ok(text)
}

/// Bit equality: the result of a position does not depend on the block size (so not on the 1/4/8 grouping), nor on the thread
/// count; another tiling agrees to float noise.
fn chk_batch_invariance(plant: u32) -> Result<String, String> {
    let mut rng = Rng(0xA19_0002);
    let (v, k, t_h) = (53usize, 24usize, 20usize);
    let (_, w) = synth_head(&mut rng, v, k);
    let h: Vec<f32> = (0..t_h * k).map(|_| rng.f()).collect();
    let tg = rand_targets(&mut rng, HPOS.len(), v);
    let run = |par: bool, hc: &HeadCfg| {
        let mut dh = vec![0f32; t_h * k];
        let out = head_masked(Cx { par }, hc, &w, &h, t_h, &HPOS, &tg, &mut dh, plant);
        (out.loss, dh)
    };
    let (l0, d0) = run(false, &small_cfg(11));
    for &pb in &[1usize, 2, 3, 4, 5, 8, 11, 32] {
        for par in [false, true] {
            let (l, d) = run(par, &small_cfg(pb));
            if l.to_bits() != l0.to_bits() || !bits_equal(&d, &d0) {
                return Err(format!("pos_block {pb} par={par}: not bit-identical to pos_block 11 (loss {l} vs {l0})"));
            }
        }
    }
    let other = HeadCfg { tile_rows: 5, group_tiles: 1, pos_block: 8, int8_fwd: false };
    let (l, d) = run(true, &other);
    let (el, ed) = ((l - l0).abs() / l0.abs().max(1e-9), max_rel_vec(&d, &d0));
    if !(el <= 1e-5) || !(ed <= 1e-4) {
        return Err(format!("another tiling differs beyond float noise: loss {el:e}, dh {ed:e}"));
    }
    Ok(format!("bit-identical for 8 block sizes x {{seq, par}}; other tiling: loss rel {el:.1e}, dh rel {ed:.1e}"))
}

/// The mask only selects: a run over the counted positions of the full sequence is bit-identical to a run over the gathered
/// rows (so the loss of the unmasked computation over the same positions is the same number), the other rows of dh stay
/// exactly zero, and the head ran on the counted positions only.
fn chk_mask_selects(plant: u32) -> Result<String, String> {
    let mut rng = Rng(0xA19_0003);
    let (v, k, t_h) = (53usize, 24usize, 20usize);
    let (_, w) = synth_head(&mut rng, v, k);
    let h: Vec<f32> = (0..t_h * k).map(|_| rng.f()).collect();
    let tg = rand_targets(&mut rng, HPOS.len(), v);
    let hc = small_cfg(4);
    let mut dh_a = vec![0f32; t_h * k];
    let out_a = head_masked(Cx { par: false }, &hc, &w, &h, t_h, &HPOS, &tg, &mut dh_a, plant);
    let hg = gather_rows(&h, k, &HPOS);
    let pos_g: Vec<usize> = (0..HPOS.len()).collect();
    let mut dh_b = vec![0f32; HPOS.len() * k];
    let out_b = head_masked(Cx { par: false }, &hc, &w, &hg, HPOS.len(), &pos_g, &tg, &mut dh_b, plant);
    if out_a.loss.to_bits() != out_b.loss.to_bits() {
        return Err(format!("masked loss {} is not the loss over the gathered rows {}", out_a.loss, out_b.loss));
    }
    for (i, &p) in HPOS.iter().enumerate() {
        if !bits_equal(&dh_a[p * k..(p + 1) * k], &dh_b[i * k..(i + 1) * k]) {
            return Err(format!("dh row of position {p} differs from the gathered run"));
        }
    }
    for r in 0..t_h {
        if !HPOS.contains(&r) && dh_a[r * k..(r + 1) * k].iter().any(|x| *x != 0.0) {
            return Err(format!("row {r} is not a counted position but dh is not zero"));
        }
    }
    if out_a.positions_run != HPOS.len() || out_a.n != HPOS.len() || !(out_a.positions_run < t_h) {
        return Err(format!("the head ran on {} positions, expected {} of {t_h}", out_a.positions_run, HPOS.len()));
    }
    let all: Vec<usize> = (0..t_h).collect();
    let tg_all = rand_targets(&mut rng, t_h, v);
    let mut dh_c = vec![0f32; t_h * k];
    let out_c = head_masked(Cx { par: false }, &hc, &w, &h, t_h, &all, &tg_all, &mut dh_c, plant);
    if out_c.positions_run != t_h {
        return Err(format!("an unmasked run must use all {t_h} positions, used {}", out_c.positions_run));
    }
    Ok(format!("masked run bit-equal to the gathered run; head positions {} of {} ({:.0}% of the unmasked head work)", out_a.positions_run, t_h, 100.0 * out_a.positions_run as f64 / t_h as f64))
}

/// The int8 logits: the engine kernels are bit-identical for 1, 4 and 8 activations, the head with them is batch invariant
/// and close to the float head (activation noise only). Skipped when `BURITI_FLOAT_ACT` turns the int8 activations off.
fn chk_int8(plant: u32) -> Result<String, String> {
    if !int8_available() {
        return Ok("skipped: BURITI_FLOAT_ACT is set, the engine has no int8 activations".to_string());
    }
    let mut text = String::new();
    for dtype in [Dtype::Q8_0, Dtype::Q4_0] {
        let name = Dtype::NAMES[dtype as usize];
        let mut rng = Rng(0xA19_0004 + dtype as u64);
        let (v, k, t_h) = (45usize, 64usize, 16usize);
        let w = quant_head(&mut rng, v, k, dtype);
        // (a) the engine invariant: x1 == x4 == x8, bit for bit
        let xs: Vec<Vec<f32>> = (0..8).map(|_| (0..k).map(|_| rng.f() * 2.0).collect()).collect();
        let acts: Vec<Act> = xs.iter().map(|x| Act::new(dtype, x).expect("int8 activation")).collect();
        for r in [0usize, 7, 20, 44] {
            let row = &w.bytes[r * w.row_bytes..(r + 1) * w.row_bytes];
            let one: Vec<f32> = acts.iter().map(|a| dot_row_q(dtype, row, a)).collect();
            let r4 = dot_row_q_x4(dtype, row, [&acts[0], &acts[1], &acts[2], &acts[3]]);
            let r8 = dot_row_q_x8(dtype, row, [&acts[0], &acts[1], &acts[2], &acts[3], &acts[4], &acts[5], &acts[6], &acts[7]]);
            for q in 0..4 {
                if r4[q].to_bits() != one[q].to_bits() {
                    return Err(format!("{name} row {r}: x4 differs from x1 at {q}"));
                }
            }
            for q in 0..8 {
                if r8[q].to_bits() != one[q].to_bits() {
                    return Err(format!("{name} row {r}: x8 differs from x1 at {q}"));
                }
            }
        }
        // (b) the head: int8 against float, and batch invariance of the int8 head
        let h: Vec<f32> = (0..t_h * k).map(|_| rng.f()).collect();
        let pos: Vec<usize> = (0..13).collect();
        let tg = rand_targets(&mut rng, pos.len(), v);
        let run = |int8: bool, pb: usize| {
            let hc = HeadCfg { tile_rows: 7, group_tiles: 3, pos_block: pb, int8_fwd: int8 };
            let mut dh = vec![0f32; t_h * k];
            let out = head_masked(Cx { par: false }, &hc, &w, &h, t_h, &pos, &tg, &mut dh, plant);
            (out, dh)
        };
        let (of, df) = run(false, 13);
        let (oi, di) = run(true, 13);
        if !oi.int8_used || of.int8_used {
            return Err(format!("{name}: int8_used is {} for the int8 run and {} for the float run", oi.int8_used, of.int8_used));
        }
        let el = (oi.loss - of.loss).abs() / of.loss.abs().max(1e-9);
        let ed = max_rel_vec(&di, &df);
        text.push_str(&format!("  {name}: int8 vs float loss rel diff {el:.2e}, dh rel diff {ed:.2e} (loss {:.3})\n", of.loss));
        if !(el <= 5e-2) || !(ed <= 5e-2) {
            return Err(format!("{name}: the int8 head is far from the float head: loss {el:e}, dh {ed:e}\n{text}"));
        }
        for &pb in &[1usize, 4, 8, 13] {
            let (o, d) = run(true, pb);
            if o.loss.to_bits() != oi.loss.to_bits() || !bits_equal(&d, &di) {
                return Err(format!("{name}: the int8 head with pos_block {pb} is not bit-identical to pos_block 13"));
            }
        }
    }
    Ok(text)
}

/// The tiny models of the gradient check: Qwen3-like (QK norm) and Qwen2-like (biases), two layers.
fn model_cfgs() -> Vec<(&'static str, Cfg)> {
    vec![("qwen3-like", tiny(true, false, false)), ("qwen2-like", tiny(false, true, false))]
}

fn head_cfg_model() -> HeadCfg {
    HeadCfg { tile_rows: 6, group_tiles: 2, pos_block: 4, int8_fwd: false }
}

fn model_plan(plant: u32) -> Result<LossPlan, String> {
    let sp = assistant_targets(&TOK, &chatml_markers(), plant)?;
    Ok(loss_plan(&TOK, &sp.targets, plant))
}

/// Finite differences of the masked loss against the analytic gradients of EVERY LoRA matrix (A and B of the seven matrices of
/// both layers), in two shapes. Step 4e-2 (larger than in P0: the loss is a cross-entropy of size ~3 whose gradients are
/// small, and the f32 forward noise must stay far under the difference).
fn chk_model_grad(plant: u32) -> Result<String, String> {
    let mut text = String::new();
    let hc = head_cfg_model();
    let cx = Cx { par: false };
    for (name, c) in model_cfgs() {
        let plan = model_plan(plant)?;
        let mut model = tiny_model(&c, 2, 40, 2, 0xA19_5EED);
        let out = step(cx, &model, &TOK, &plan, false, false, true, &hc, plant);
        let eps = 4e-2f32;
        let mut worst = 0f64;
        for li in 0..2 {
            for mi in 0..7 {
                for which in 0..2 {
                    let len = pv(&mut model, li, mi, which).len();
                    let mut num = Vec::with_capacity(len);
                    for j in 0..len {
                        let old = pv(&mut model, li, mi, which)[j];
                        let (up, dn) = (old + eps, old - eps);
                        pv(&mut model, li, mi, which)[j] = up;
                        let lp = step(cx, &model, &TOK, &plan, false, false, false, &hc, plant).loss;
                        pv(&mut model, li, mi, which)[j] = dn;
                        let lm = step(cx, &model, &TOK, &plan, false, false, false, &hc, plant).loss;
                        pv(&mut model, li, mi, which)[j] = old;
                        num.push((lp - lm) / (up as f64 - dn as f64));
                    }
                    let (e, nrm) = rel(grad_of(&out.grads, li, mi, which), &num);
                    if !(nrm > 1e-5) {
                        return Err(format!("{name} layer {li} {} {}: gradient norm {nrm:e} is too small, the check would be vacuous", MAT_NAMES[mi], if which == 0 { "A" } else { "B" }));
                    }
                    worst = if worst.is_nan() || e.is_nan() { f64::NAN } else { worst.max(e) };
                    if !(e <= 3e-2) {
                        return Err(format!("{name} layer {li} {} {}: relative error {e:e} (norm {nrm:.3e}), tolerance 3e-2", MAT_NAMES[mi], if which == 0 { "A" } else { "B" }));
                    }
                }
            }
        }
        text.push_str(&format!("  {name}: worst relative error {worst:.2e} over 2 layers x 7 matrices x (A, B), loss {:.4} on {} of {} positions\n", out.loss, out.n, TOK.len()));
    }
    Ok(text)
}

/// Equalities of the masked step: checkpointing gives the same bits, trimming the tokens after the last counted position gives the
/// same loss and gradients (to float noise), the masked loss is the mean of the single-position losses and the gradient the
/// mean of their gradients, and the mask really changes the gradient.
fn chk_model_equalities(plant: u32) -> Result<String, String> {
    let c = tiny(true, false, false);
    let model = tiny_model(&c, 2, 40, 2, 0xA19_77);
    let plan = model_plan(plant)?;
    let hc = head_cfg_model();
    let cx = Cx { par: false };
    let base = step(cx, &model, &TOK, &plan, false, false, true, &hc, plant);
    // checkpointing: bit-identical
    let ck = step(cx, &model, &TOK, &plan, true, false, true, &hc, plant);
    if base.loss.to_bits() != ck.loss.to_bits() {
        return Err("checkpointing changed the loss".to_string());
    }
    for li in 0..2 {
        for mi in 0..7 {
            for which in 0..2 {
                if !bits_equal(grad_of(&base.grads, li, mi, which), grad_of(&ck.grads, li, mi, which)) {
                    return Err(format!("checkpointing changed the gradient of layer {li} {} {}", MAT_NAMES[mi], if which == 0 { "A" } else { "B" }));
                }
            }
        }
    }
    // trimming
    let tr = step(cx, &model, &TOK, &plan, false, true, true, &hc, plant);
    if !(tr.t < base.t) {
        return Err(format!("trimming did not shorten the run: {} of {}", tr.t, base.t));
    }
    let el = (tr.loss - base.loss).abs() / base.loss.abs().max(1e-9);
    if !(el <= 1e-5) {
        return Err(format!("trimmed loss {} differs from the full run {} (rel {el:e})", tr.loss, base.loss));
    }
    for li in 0..2 {
        for mi in 0..7 {
            for which in 0..2 {
                let e = max_rel_vec(grad_of(&tr.grads, li, mi, which), grad_of(&base.grads, li, mi, which));
                if !(e <= 1e-4) {
                    return Err(format!("trimmed gradient of layer {li} {} {} differs: {e:e}", MAT_NAMES[mi], if which == 0 { "A" } else { "B" }));
                }
            }
        }
    }
    // the masked loss is the mean of the single-position losses; the gradient is the mean of theirs
    let n = plan.pos.len();
    let mut loss_sum = 0f64;
    let mut gsum: Vec<Vec<f32>> = Vec::new();
    for li in 0..2 {
        for mi in 0..7 {
            for which in 0..2 {
                gsum.push(vec![0f32; grad_of(&base.grads, li, mi, which).len()]);
            }
        }
    }
    for i in 0..n {
        let one = LossPlan { pos: vec![plan.pos[i]], target: vec![plan.target[i]], t_run: plan.pos[i] + 1, weights: None };
        let o = step(cx, &model, &TOK, &one, false, false, true, &hc, plant);
        loss_sum += o.loss;
        let mut idx = 0;
        for li in 0..2 {
            for mi in 0..7 {
                for which in 0..2 {
                    for (a, b) in gsum[idx].iter_mut().zip(grad_of(&o.grads, li, mi, which).iter()) {
                        *a += *b;
                    }
                    idx += 1;
                }
            }
        }
    }
    let avg = loss_sum / n as f64;
    let el = (avg - base.loss).abs() / base.loss.abs().max(1e-9);
    if !(el <= 1e-6) {
        return Err(format!("the masked loss {} is not the mean of the single-position losses {avg} (rel {el:e})", base.loss));
    }
    let mut idx = 0;
    for li in 0..2 {
        for mi in 0..7 {
            for which in 0..2 {
                let mean: Vec<f32> = gsum[idx].iter().map(|x| x / n as f32).collect();
                let e = max_rel_vec(&mean, grad_of(&base.grads, li, mi, which));
                if !(e <= 1e-4) {
                    return Err(format!("the masked gradient of layer {li} {} {} is not the mean of the single-position gradients: {e:e}", MAT_NAMES[mi], if which == 0 { "A" } else { "B" }));
                }
                idx += 1;
            }
        }
    }
    // the mask matters: the gradient of the all-positions loss is another vector
    let all_t = unmasked_targets(TOK.len());
    let all_plan = loss_plan(&TOK, &all_t, 0);
    let full = step(cx, &model, &TOK, &all_plan, false, false, true, &hc, 0);
    let diff = max_rel_vec(grad_of(&base.grads, 1, M_Q, 0), grad_of(&full.grads, 1, M_Q, 0));
    if !(diff > 1e-3) {
        return Err(format!("the masked and unmasked gradients are the same vector ({diff:e}): the mask does nothing"));
    }
    Ok(format!("checkpointing bit-equal; trimming {} -> {} tokens equal (loss rel {el:.1e}); mean of {n} single-position steps equal; masked vs unmasked gradient differ by {diff:.2}", base.t, tr.t))
}

// ---------------------------------------------------------------------------------------------------------------------
// 7. The tests
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(test)]
fn run_chk(f: fn(u32) -> Result<String, String>) {
    let p = plant_a19();
    match f(p) {
        Ok(s) => println!("a19 lorap1 (plant {p}): {s}"),
        Err(e) => panic!("{e} (plant {p})"),
    }
}

/// `BURITI_PLANT_A19_LORAP1=<1|2|7|11>` must make this fail.
#[test]
fn a19_lorap1_mask_rule() {
    run_chk(chk_mask_rule);
}

/// `BURITI_PLANT_A19_LORAP1=<3|4|5|6|8>` must make this fail.
#[test]
fn a19_lorap1_head_matches_reference() {
    run_chk(chk_head_reference);
}

/// `BURITI_PLANT_A19_LORAP1=<8>` must make this fail.
#[test]
fn a19_lorap1_head_batch_and_thread_invariant() {
    run_chk(chk_batch_invariance);
}

#[test]
fn a19_lorap1_mask_only_selects() {
    run_chk(chk_mask_selects);
}

/// `BURITI_PLANT_A19_LORAP1=9` must make this fail.
#[test]
fn a19_lorap1_int8_head() {
    run_chk(chk_int8);
}

/// Finite differences of the masked loss, every LoRA matrix.
#[test]
fn a19_lorap1_gradcheck_with_mask() {
    run_chk(chk_model_grad);
}

/// `BURITI_PLANT_A19_LORAP1=<10|11|6>` must make this fail.
#[test]
fn a19_lorap1_step_equalities() {
    run_chk(chk_model_equalities);
}

/// Teeth: every planted bug (1 span starts one token early, 2 end-of-turn token dropped, 3 softmax without the maximum,
/// 4 wrong transpose in the head backward, 5 no `-onehot`, 6 mean over t instead of the counted positions, 7 position j instead of
/// j-1, 8 last partial block dropped, 9 wrong activation in an int8 group, 10 checkpoint recomputation from the wrong input,
/// 11 `t_run` one short) must be caught by at least one check, and the unplanted run must pass them all.
#[test]
fn a19_lorap1_planted_bugs_are_caught() {
    let checks: [(&str, fn(u32) -> Result<String, String>); 7] = [
        ("mask_rule", chk_mask_rule),
        ("head_reference", chk_head_reference),
        ("batch_invariance", chk_batch_invariance),
        ("mask_selects", chk_mask_selects),
        ("int8", chk_int8),
        ("model_grad", chk_model_grad),
        ("equalities", chk_model_equalities),
    ];
    for &(name, f) in checks.iter() {
        if let Err(e) = f(0) {
            panic!("baseline check {name} fails: {e}");
        }
    }
    let have_int8 = int8_available();
    for plant in 1..=11u32 {
        if plant == 9 && !have_int8 {
            println!("planted bug 9: skipped (BURITI_FLOAT_ACT is set)");
            continue;
        }
        let mut caught: Vec<&str> = Vec::new();
        for &(name, f) in checks.iter() {
            let r = catch_unwind(AssertUnwindSafe(|| f(plant)));
            match r {
                Ok(Ok(_)) => {}
                _ => caught.push(name),
            }
        }
        println!("planted bug {plant}: caught by {caught:?}");
        assert!(!caught.is_empty(), "planted bug {plant} was NOT caught by any check");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 8. The arithmetic of the levers (labelled "arithmetic, not measured")
// ---------------------------------------------------------------------------------------------------------------------

/// Hours per epoch of `tokens` positions when the layers cost `layer_ms` per position and the head costs
/// `head_ms_full * head_factor` per COUNTED position, with a fraction `frac` of the positions counted. Inputs are P0 numbers or
/// assumptions, never a measurement of P1.
fn epoch_hours_arith(layer_ms: f64, head_ms_full: f64, head_factor: f64, frac: f64, tokens: f64) -> f64 {
    tokens * (layer_ms + frac * head_ms_full * head_factor) / 1000.0 / 3600.0
}

/// Reproduces the P0 headline from its own components (layers 105 ms + head 61 ms per position = 4.6 h per 100,000 positions) and
/// prints the table of D-doc `LORA-TRAINING.md` (P1 section). Head factors: 1.0 = P0 (three products); 2/3 = two products (logits
/// kept); 0.4 = two products with the logits in int8 at an ASSUMED 5x the float kernel (1/3 + 1/3/5 of the P0 head).
#[test]
fn a19_lorap1_epoch_arithmetic() {
    let p0 = epoch_hours_arith(105.0, 61.0, 1.0, 1.0, 100_000.0);
    assert!((p0 - 4.61).abs() < 0.02, "the P0 headline is not reproduced: {p0}");
    let ck = epoch_hours_arith(187.0, 61.0, 1.0, 1.0, 100_000.0);
    assert!((ck - 6.89).abs() < 0.05, "the P0 checkpointing headline is not reproduced: {ck}");
    println!("arithmetic, not measured: layers 105 ms (187 with checkpointing) + head 61 ms per position (P0, D278)");
    for &(label, factor) in &[("P0 head (3 products)", 1.0f64), ("2 products, logits kept", 2.0 / 3.0), ("2 products, int8 logits (assumed 5x)", 0.4)] {
        let row: Vec<String> = [1.0f64, 0.6, 0.5, 0.4, 0.25].iter().map(|&f| format!("f={f}: {:.2} h", epoch_hours_arith(105.0, 61.0, factor, f, 100_000.0))).collect();
        println!("  {label}: {}", row.join(", "));
    }
    // monotone: a smaller fraction and a cheaper head never cost more
    assert!(epoch_hours_arith(105.0, 61.0, 0.4, 0.5, 1e5) < epoch_hours_arith(105.0, 61.0, 2.0 / 3.0, 0.5, 1e5));
    assert!(epoch_hours_arith(105.0, 61.0, 1.0, 0.5, 1e5) < p0);
}

// ---------------------------------------------------------------------------------------------------------------------
// 9. Real-file measurements (ignored): the lead runs them
// ---------------------------------------------------------------------------------------------------------------------

/// Real mask on the real tokenizer: renders three conversations with the model's own chat template, applies the rule and prints
/// the counted fraction and the counted text. Needs a ChatML (qwen2, qwen3) or Llama 3 GGUF; reads the file only (tokenizer).
/// Run (about a minute, one model file, nothing else heavy running):
/// `$env:BURITI_TEST_MODEL="<folder of the test models>/qwen2.5-0.5b-instruct-q4_0.gguf"; cargo test --bin buriti a19_lorap1_real_mask -- --ignored --nocapture --test-threads=1`
#[test]
#[ignore]
fn a19_lorap1_real_mask() {
    use crate::engine::ChatMsg;
    let path = match std::env::var("BURITI_TEST_MODEL") {
        Ok(p) => p,
        Err(_) => {
            println!("set BURITI_TEST_MODEL to a qwen2 / qwen3 / llama .gguf");
            return;
        }
    };
    let g = Gguf::open(Path::new(&path)).expect("open the model");
    let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
    let arch = g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string();
    let m = if arch == "llama" {
        let mut start = vec![tok.lookup_text("<|start_header_id|>").expect("<|start_header_id|>")];
        start.extend(tok.encode_plain("assistant"));
        start.push(tok.lookup_text("<|end_header_id|>").expect("<|end_header_id|>"));
        start.extend(tok.encode_plain("\n\n"));
        TurnMarkers { start, end: vec![tok.lookup_text("<|eot_id|>").expect("<|eot_id|>")] }
    } else {
        let mut start = vec![tok.lookup_text("<|im_start|>").expect("<|im_start|>")];
        start.extend(tok.encode_plain("assistant\n"));
        TurnMarkers { start, end: vec![tok.lookup_text("<|im_end|>").expect("<|im_end|>")] }
    };
    println!("P1 mask arch={arch} start={:?} end={:?}", m.start, m.end);
    let msg = |r: &str, c: &str| ChatMsg { role: r.to_string(), content: c.to_string() };
    let convs: Vec<Vec<ChatMsg>> = vec![
        vec![msg("user", "What is the capital of France?"), msg("assistant", "The capital of France is Paris.")],
        vec![msg("system", "You are a terse assistant."), msg("user", "Name two primes."), msg("assistant", "2 and 3."), msg("user", "And one more?"), msg("assistant", "5.")],
        vec![
            msg("user", "Write a short note thanking a colleague for covering my shift, in a warm tone, and mention that I will return the favour next week."),
            msg("assistant", "Thank you so much for covering my shift. I really appreciate it, and I will happily return the favour next week. Just tell me the day."),
        ],
    ];
    let (mut all_tokens, mut all_counted) = (0usize, 0usize);
    for (ci, conv) in convs.iter().enumerate() {
        let ids = tok.chat_prompt(conv);
        let sp = assistant_targets(&ids, &m, 0).expect("spans");
        let plan = loss_plan(&ids, &sp.targets, 0);
        let counted_ids: Vec<u32> = sp.targets.iter().map(|&j| ids[j]).collect();
        let text = tok.render_all(&counted_ids);
        let n_asst = conv.iter().filter(|x| x.role == "assistant").count();
        println!(
            "P1 mask conv {ci}: {} tokens, {} counted ({:.0}%), turns {} (assistant messages {n_asst}), unterminated {}, t_run {} (saves {} trailing tokens); counted text: {text:?}",
            ids.len(),
            sp.targets.len(),
            100.0 * sp.targets.len() as f64 / ids.len() as f64,
            sp.turns,
            sp.unterminated,
            plan.t_run,
            ids.len() - plan.t_run
        );
        assert_eq!(sp.turns, n_asst, "conv {ci}: one counted span per assistant message");
        assert!(!sp.unterminated, "conv {ci}: every assistant turn must close");
        assert_eq!(ids[*sp.targets.last().unwrap()], m.end[m.end.len() - 1], "conv {ci}: the last counted token is the end-of-turn token");
        for x in conv.iter().filter(|x| x.role == "assistant") {
            assert!(text.contains(x.content.trim()), "conv {ci}: the counted text lacks the assistant message {:?}", x.content);
        }
        for x in conv.iter().filter(|x| x.role == "user" || x.role == "system") {
            assert!(!text.contains(x.content.trim()), "conv {ci}: the counted text contains a {} message", x.role);
        }
        all_tokens += ids.len();
        all_counted += sp.targets.len();
    }
    println!("P1 mask fraction over the {} sample chats: {:.2} (counted {all_counted} of {all_tokens}); these are short samples, a real dataset decides", convs.len(), all_counted as f64 / all_tokens as f64);
}

/// Per-position cost of the head on the real file, without and with the mask, float and int8, against the P0 head; also the
/// agreement of the three. Needs the Qwen 2.5 0.5B Q4_0 file (any dense qwen2/qwen3/llama). One model, nothing else heavy running
/// (about 3 minutes; the 0.5B head is 136M weights; the file is mapped). Run from the compiled test executable:
/// `$env:BURITI_TEST_MODEL="<folder of the test models>/qwen2.5-0.5b-instruct-q4_0.gguf"; [$env:BURITI_TEST_T="128"; $env:BURITI_TEST_FRACS="1.0,0.5,0.3"]; cargo test --bin buriti a19_lorap1_real_head_cost -- --ignored --nocapture --test-threads=1`
/// (through `night/safe-run.ps1`, as every model job). Hidden states are token embeddings through the output norm (a realistic
/// scale; the cost does not depend on the values; the int8 agreement does, a little).
#[test]
#[ignore]
fn a19_lorap1_real_head_cost() {
    let path = match std::env::var("BURITI_TEST_MODEL") {
        Ok(p) => p,
        Err(_) => {
            println!("set BURITI_TEST_MODEL to a dense qwen2 / qwen3 / llama .gguf");
            return;
        }
    };
    let t = env_list("BURITI_TEST_T", "128").first().copied().unwrap_or(128).max(8);
    let fracs: Vec<f64> = std::env::var("BURITI_TEST_FRACS").unwrap_or_else(|_| "1.0,0.5,0.3".to_string()).split(',').filter_map(|s| s.trim().parse().ok()).collect();
    let g = Gguf::open(Path::new(&path)).expect("open the model");
    let (c, _n_layer, vocab) = real_cfg(&g).expect("model configuration");
    let head_w = Mat::from_gguf(&g, "output.weight").or_else(|_| Mat::from_gguf(&g, "token_embd.weight")).expect("output head");
    let emb = Mat::from_gguf(&g, "token_embd.weight").expect("token_embd");
    let out_norm = read_vec(&g, "output_norm.weight").expect("output_norm");
    let nth = rayon::current_num_threads();
    let k = c.d;
    println!("P1 head model {path}\nP1 head vocab={vocab} d={k} dtype={} threads={nth} T={t}; one run, noisy machine (clock throttles, D33)", Dtype::NAMES[head_w.dtype as usize]);
    let mut rng = Rng(777);
    let mut x = vec![0f32; t * k];
    for ti in 0..t {
        let id = (rng.next() % vocab as u64) as usize;
        emb.dequant_rows(id, id + 1, &mut x[ti * k..(ti + 1) * k]);
    }
    let mut hn = vec![0f32; t * k];
    let mut rs = vec![0f32; t];
    rmsnorm_fwd(&x, &out_norm, k, c.eps, &mut hn, &mut rs);
    let targets: Vec<usize> = (0..t).map(|_| (rng.next() % vocab as u64) as usize).collect();
    let cx = Cx { par: true };
    // baseline: the P0 head, all positions are targets
    let mut dh0 = vec![0f32; t * k];
    let mut l0 = 0f64;
    let ms0 = best_ms(2, || {
        dh0.iter_mut().for_each(|v| *v = 0.0);
        l0 = head_loss_bwd(cx, &head_w, &hn, &targets, t, &mut dh0);
    });
    println!("P1 head P0 (3 products, all {t} positions): {ms0:.0} ms = {:.1} ms per position, loss {l0:.4}", ms0 / t as f64);
    let pos_all: Vec<usize> = (0..t).collect();
    let mut hc = HeadCfg::standard(k);
    let mut dhf = vec![0f32; t * k];
    let mut lf = 0f64;
    let msf = best_ms(2, || {
        dhf.iter_mut().for_each(|v| *v = 0.0);
        lf = head_masked(cx, &hc, &head_w, &hn, t, &pos_all, &targets, &mut dhf, 0).loss;
    });
    let e_loss = (lf - l0).abs() / l0.abs().max(1e-9);
    let e_dh = max_rel_vec(&dhf, &dh0);
    println!("P1 head float, all {t} positions (2 products, logits kept): {msf:.0} ms = {:.1} ms per position ({:.2}x of P0); agreement with the P0 head: loss rel {e_loss:.1e}, dh rel {e_dh:.1e}", msf / t as f64, msf / ms0);
    assert!(e_loss < 1e-3 && e_dh < 1e-3, "the float P1 head disagrees with the P0 head");
    hc.int8_fwd = true;
    let mut dhi = vec![0f32; t * k];
    let mut oi = HeadOut { loss: 0.0, n: 0, positions_run: 0, int8_used: false };
    let msi = best_ms(2, || {
        dhi.iter_mut().for_each(|v| *v = 0.0);
        oi = head_masked(cx, &hc, &head_w, &hn, t, &pos_all, &targets, &mut dhi, 0);
    });
    println!(
        "P1 head int8 logits (used: {}), all {t} positions: {msi:.0} ms = {:.1} ms per position ({:.2}x of P0); vs float: loss rel {:.1e}, dh rel {:.1e} (activation noise of the int8 kernels, NOT an error of the kernels)",
        oi.int8_used,
        msi / t as f64,
        msi / ms0,
        (oi.loss - lf).abs() / lf.abs().max(1e-9),
        max_rel_vec(&dhi, &dhf)
    );
    for &f in &fracs {
        let n = ((t as f64 * f).round() as usize).clamp(1, t);
        let start = (t - n) / 2;
        let pos: Vec<usize> = (start..start + n).collect();
        let tg: Vec<usize> = pos.iter().map(|&p| targets[p]).collect();
        for int8 in [false, true] {
            let mut hcx = HeadCfg::standard(k);
            hcx.int8_fwd = int8;
            let mut dh = vec![0f32; t * k];
            let mut out = HeadOut { loss: 0.0, n: 0, positions_run: 0, int8_used: false };
            let ms = best_ms(2, || {
                dh.iter_mut().for_each(|v| *v = 0.0);
                out = head_masked(cx, &hcx, &head_w, &hn, t, &pos, &tg, &mut dh, 0);
            });
            println!(
                "P1 head mask fraction {f}: counted {n} of {t}, {} logits (int8 used: {}): {ms:.0} ms = {:.1} ms per counted position, {:.1} ms per input position (P0 without mask: {:.1} ms per input position); head positions run {}",
                if int8 { "int8" } else { "float" },
                out.int8_used,
                ms / n as f64,
                ms / t as f64,
                ms0 / t as f64,
                out.positions_run
            );
        }
    }
    println!("P1 head done: feed the per-counted-position numbers to the arithmetic of docs/LORA-TRAINING.md (layers ~105 ms per position, P0)");
}

// Step P1 proper (training loop, optimizer, checkpoints, adapter export): a child module of this one (see lora_train.rs).
#[path = "lora_train.rs"]
pub(crate) mod lora_train;
