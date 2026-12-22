//! The IQ2 quantizers: IQ2_XXS (2.0625 bpw, 66 bytes per 256), IQ2_XS (2.3125 bpw, 74 bytes) and IQ2_S (2.5625 bpw, 82 bytes).
//!
//! Ports of `quantize_row_iq2_xxs_impl`, `quantize_row_iq2_xs_impl` and `quantize_row_iq2_s_impl` of ggml/src/ggml-quants.c (llama.cpp
//! tag b13526, MIT licence, (c) 2023-2026 The ggml authors; see THIRD-PARTY-NOTICES.txt). The float operations keep the order and the
//! f32 precision of the C code (no fused multiply-add, no reassociation); every block of 256 is independent, so any split of the
//! rows across threads gives the same bytes.
//!
//! One deliberate difference: b13526 searches the neighbours of a pattern with a cache of double-precision scores
//! (`iq2_find_best_neighbour_cached`) that returns the winner of the exact float search or, when two candidates are too close to
//! tell, runs the exact search. Here only the exact search (`iq_tab::best_neighbour`) runs: the winner is the same, the cost per
//! pattern is a few times larger (the lists are short: one to three distance levels).
//!
//! Where the C code aborts (`GGML_ABORT("fatal error")`, a grid point that is not on the grid, only reachable with non-finite
//! data or an all-zero importance row) this code takes grid point 0 instead of stopping the whole conversion.

use super::{
    iq_plant::a38_iqq_plant,
    iq_tab::{self, best_neighbour, pattern},
    kernels::{nearest_int, put_f16, GROUP_MAX_EPS},
    kernels_more::make_qp_quants,
};

const KMAXQ: i32 = 3;
const GROUP_MAX_EPS_IQ2_S: f32 = 1e-8;

/// `MAX` of ggml-quants.c: `(a) > (b) ? (a) : (b)`.
#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// The sign handling shared by the three formats: the values of the 8 elements at `xb` become their absolute values in `xval` and
/// the sign bits go to the returned byte (bit i set = element i negative). With `parity` (IQ2_XXS and IQ2_XS) only 7 bits are stored: the
/// 8th is the parity of the other seven, so when the number of negatives is odd the element that costs least (`weight * x^2`) has its sign
/// flipped in `xval` (it is quantized as if it had the opposite sign) and the parity bit is the only difference the decoder can see.
fn signs8(xb: &[f32], weight: &[f32], xval: &mut [f32], parity: bool) -> u8 {
    let mut nflip = 0;
    let mut s: u8 = 0;
    for i in 0..8 {
        if xb[i] >= 0.0 {
            xval[i] = xb[i];
        } else {
            xval[i] = -xb[i];
            nflip += 1;
            s |= 1 << i;
        }
    }
    if parity && nflip % 2 == 1 && !a38_iqq_plant(1) {
        let mut imin = 0usize;
        let mut min = weight[imin] * xb[imin] * xb[imin];
        for i in 1..8 {
            let ax = weight[i] * xb[i] * xb[i];
            if ax < min {
                min = ax;
                imin = i;
            }
        }
        xval[imin] = -xval[imin];
        s ^= 1 << imin;
    }
    if parity {
        s & 127
    } else {
        s
    }
}

/// `sumqx`, `sumq2` of a candidate: `q = 2 * level + 1` against the folded values.
#[inline(always)]
fn sums(weight: &[f32], xval: &[f32], levels: &[u8]) -> (f32, f32) {
    let (mut sumqx, mut sumq2) = (0f32, 0f32);
    for i in 0..levels.len() {
        let w = weight[i];
        let q = (2 * levels[i] as i32 + 1) as f32;
        sumqx += w * xval[i] * q;
        sumq2 += w * q * q;
    }
    (sumqx, sumq2)
}

/// The levels of the 8 values at `xv` for the inverse scale `id` (clamped to the levels the grids use).
#[inline(always)]
fn levels8(id: f32, xv: &[f32], out: &mut [u8]) {
    for i in 0..8 {
        let l = nearest_int(0.5f32 * (id * xv[i] - 1.0));
        out[i] = l.min(KMAXQ - 1).max(0) as u8;
    }
}

/// The 4-bit sub-block scale of `scale` for the block scale `d` (`id = 1/d`).
#[inline(always)]
fn scale4(id: f32, scale: f32) -> u32 {
    let l = nearest_int(0.5f32 * (id * scale - 1.0));
    l.min(15).max(0) as u32
}

// ------------------------------------------------------------------------------------------------ IQ2_XXS

/// One row of IQ2_XXS (`x.len()` a multiple of 256, `qw` the importance weights of the row, same length).
pub(super) fn xxs_row(x: &[f32], qw: &[f32], y: &mut [u8]) {
    let tab = iq_tab::iq2_xxs();
    for (ibl, yb) in y.chunks_exact_mut(66).enumerate() {
        yb.fill(0);
        let xbl = &x[256 * ibl..256 * ibl + 256];
        let qwl = &qw[256 * ibl..256 * ibl + 256];
        let mut q2 = [0u32; 16];
        let mut scales = [0f32; 8];
        let mut max_scale = 0f32;
        let mut sumx2 = 0f32;
        for &v in xbl {
            sumx2 += v * v;
        }
        let sigma2 = sumx2 / 256.0;
        for ib in 0..8 {
            let xb = &xbl[32 * ib..32 * ib + 32];
            let qwb = &qwl[32 * ib..32 * ib + 32];
            let mut weight = [0f32; 32];
            let mut waux = [0f32; 32];
            for i in 0..32 {
                weight[i] = qwb[i] * (sigma2 + xb[i] * xb[i]).sqrt();
            }
            for i in 0..32 {
                waux[i] = weight[i].sqrt();
            }
            let mut xval = [0f32; 32];
            let mut block_signs = [0u8; 4];
            for k in 0..4 {
                block_signs[k] = signs8(&xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], &mut xval[8 * k..8 * k + 8], true);
            }
            let mut max = xval[0];
            for i in 1..32 {
                max = fmax(max, xval[i]);
            }
            if max < GROUP_MAX_EPS {
                scales[ib] = 0.0;
                continue;
            }
            let mut l = [0u8; 32];
            let mut scale = make_qp_quants(32, KMAXQ + 1, &xval, &mut l, &weight);
            let eff_max = scale * KMAXQ as f32;
            if eff_max <= 0.0 {
                scales[ib] = 0.0;
                continue;
            }
            let mut best = 0f32;
            let mut laux = [0u8; 32];
            let mut laux_prev = [0u8; 32];
            for is in -6..=6 {
                let id = ((2 * KMAXQ - 1) as f32 + is as f32 * 0.1f32) / eff_max;
                let this_scale = 1.0 / id;
                for k in 0..4 {
                    levels8(id, &xval[8 * k..8 * k + 8], &mut laux[8 * k..8 * k + 8]);
                    let u = pattern(&laux[8 * k..8 * k + 8], 2);
                    if tab.on_grid(u) < 0 {
                        if let Some(nb) = tab.neighbours(u) {
                            best_neighbour(tab, nb, &xval[8 * k..8 * k + 8], &waux[8 * k..8 * k + 8], this_scale, &mut laux[8 * k..8 * k + 8]);
                        }
                    }
                }
                // same candidate as for the previous scale: it cannot change the result
                if is > -6 && laux == laux_prev {
                    continue;
                }
                laux_prev = laux;
                let (sumqx, sumq2) = sums(&weight, &xval, &laux);
                if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                    scale = sumqx / sumq2;
                    best = scale * sumqx;
                    l = laux;
                }
            }
            if scale > 0.0 {
                let id = 1.0 / scale;
                for k in 0..4 {
                    let mut lk = [0u8; 8];
                    levels8(id, &xval[8 * k..8 * k + 8], &mut lk);
                    let u = pattern(&lk, 2);
                    let mut gi = tab.on_grid(u);
                    if gi < 0 {
                        gi = match tab.neighbours(u) {
                            Some(nb) => best_neighbour(tab, nb, &xval[8 * k..8 * k + 8], &waux[8 * k..8 * k + 8], scale, &mut l[8 * k..8 * k + 8]) as i32,
                            None => 0,
                        };
                    }
                    let pg = tab.point(gi as usize);
                    for i in 0..8 {
                        l[8 * k + i] = ((pg[i] - 1) / 2) as u8;
                    }
                }
                let (sumqx, sumq2) = sums(&weight, &xval, &l);
                if sumq2 > 0.0 {
                    scale = sumqx / sumq2;
                }
            }
            if scale < 0.0 {
                // This should never happen, but just in case, flip scale so that it is positive (the scale is stored unsigned)
                // and correspondingly flip quant signs.
                scale = -scale;
                for b in block_signs.iter_mut() {
                    *b = !*b & 127;
                }
            }
            for k in 0..4 {
                let u = pattern(&l[8 * k..8 * k + 8], 2);
                let gi = tab.on_grid(u).max(0) as u32;
                q2[2 * ib] |= gi << (8 * k);
                q2[2 * ib + 1] |= (block_signs[k] as u32) << (7 * k);
            }
            scales[ib] = scale;
            max_scale = fmax(max_scale, scale);
        }
        if max_scale == 0.0 {
            continue; // d = 0 and every byte zero, as memset(y[ibl].qs, 0, ...) does
        }
        let d = max_scale / if a38_iqq_plant(2) { 30.0 } else { 31.0 };
        put_f16(yb, d);
        let id = 1.0 / d;
        for ib in 0..8 {
            let l = if a38_iqq_plant(3) { nearest_int(0.5f32 * (id * scales[ib])).min(15).max(0) as u32 } else { scale4(id, scales[ib]) };
            q2[2 * ib + 1] |= l << 28;
        }
        for (i, w) in q2.iter().enumerate() {
            yb[2 + 4 * i..6 + 4 * i].copy_from_slice(&w.to_le_bytes());
        }
    }
}

// ------------------------------------------------------------------------------------------------ IQ2_XS and IQ2_S

/// One row of IQ2_XS (`xs` true: 74 bytes per block, importance weights required) or IQ2_S (`xs` false: 82 bytes per block, the weights
/// are optional). The two share the search; they differ in the sign byte (7 bits with parity, or 8 bits), in the packing of the grid
/// index and of the sign, in the weights without a matrix and in the fudge factor of `d`.
pub(super) fn row16(xs: bool, x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let tab = if xs { iq_tab::iq2_xs() } else { iq_tab::iq2_s() };
    let bb = if xs { 74 } else { 82 };
    let eps = if xs { GROUP_MAX_EPS } else { GROUP_MAX_EPS_IQ2_S };
    for (ibl, yb) in y.chunks_exact_mut(bb).enumerate() {
        yb.fill(0);
        let xbl = &x[256 * ibl..256 * ibl + 256];
        let mut q2 = [0u16; 32];
        let mut scales = [0f32; 16];
        let mut max_scale = 0f32;
        let mut sumx2 = 0f32;
        for &v in xbl {
            sumx2 += v * v;
        }
        let sigma2 = if xs { sumx2 / 256.0 } else { 2.0f32 * sumx2 / 256.0 };
        for ib in 0..16 {
            let xb = &xbl[16 * ib..16 * ib + 16];
            let mut weight = [0f32; 16];
            let mut waux = [0f32; 16];
            match qw {
                Some(w) => {
                    let qwb = &w[256 * ibl + 16 * ib..256 * ibl + 16 * ib + 16];
                    for i in 0..16 {
                        weight[i] = qwb[i] * (sigma2 + xb[i] * xb[i]).sqrt();
                    }
                }
                None => {
                    for i in 0..16 {
                        weight[i] = 0.25f32 * sigma2 + xb[i] * xb[i];
                    }
                }
            }
            for i in 0..16 {
                waux[i] = weight[i].sqrt();
            }
            let mut xval = [0f32; 16];
            let mut block_signs = [0u8; 2];
            for k in 0..2 {
                block_signs[k] = signs8(&xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], &mut xval[8 * k..8 * k + 8], xs);
            }
            if xs && a38_iqq_plant(4) {
                block_signs[1] = block_signs[0];
            }
            let mut max = xval[0];
            for i in 1..16 {
                max = fmax(max, xval[i]);
            }
            let mut l = [0u8; 16];
            if max < eps {
                scales[ib] = 0.0;
                continue;
            }
            let mut best = 0f32;
            let mut scale = max / (2 * KMAXQ - 1) as f32;
            let mut is_on_grid = [true; 2];
            let mut laux = [0u8; 16];
            let mut laux_prev = [0u8; 16];
            let mut grid_prev = [false; 2];
            for is in -9..=9 {
                let id = ((2 * KMAXQ - 1) as f32 + is as f32 * 0.1f32) / max;
                let this_scale = 1.0 / id;
                let mut grid_aux = [true; 2];
                for k in 0..2 {
                    levels8(id, &xval[8 * k..8 * k + 8], &mut laux[8 * k..8 * k + 8]);
                    let u = pattern(&laux[8 * k..8 * k + 8], 2);
                    if tab.on_grid(u) < 0 {
                        grid_aux[k] = false;
                        if let Some(nb) = tab.neighbours(u) {
                            best_neighbour(tab, nb, &xval[8 * k..8 * k + 8], &waux[8 * k..8 * k + 8], this_scale, &mut laux[8 * k..8 * k + 8]);
                        }
                    }
                }
                // same candidate as for the previous scale: it cannot change the result
                if is > -9 && laux == laux_prev && grid_aux == grid_prev {
                    continue;
                }
                laux_prev = laux;
                grid_prev = grid_aux;
                let (sumqx, sumq2) = sums(&weight, &xval, &laux);
                if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
                    scale = sumqx / sumq2;
                    best = scale * sumqx;
                    l = laux;
                    is_on_grid = grid_aux;
                }
            }
            let n_not_ongrid = is_on_grid.iter().filter(|g| !**g).count();
            if n_not_ongrid > 0 && scale > 0.0 {
                let id = 1.0 / scale;
                for k in 0..2 {
                    if is_on_grid[k] {
                        continue;
                    }
                    let mut lk = [0u8; 8];
                    levels8(id, &xval[8 * k..8 * k + 8], &mut lk);
                    l[8 * k..8 * k + 8].copy_from_slice(&lk);
                    let u = pattern(&lk, 2);
                    if tab.on_grid(u) < 0 {
                        if let Some(nb) = tab.neighbours(u) {
                            best_neighbour(tab, nb, &xval[8 * k..8 * k + 8], &waux[8 * k..8 * k + 8], scale, &mut l[8 * k..8 * k + 8]);
                        }
                    }
                }
                let (sumqx, sumq2) = sums(&weight, &xval, &l);
                if sumq2 > 0.0 {
                    scale = sumqx / sumq2;
                }
            }
            if scale < 0.0 {
                scale = -scale;
                for b in block_signs.iter_mut() {
                    *b = if xs { !*b & 127 } else { !*b };
                }
            }
            for k in 0..2 {
                let u = pattern(&l[8 * k..8 * k + 8], 2);
                let gi = tab.on_grid(u).max(0) as u32;
                if xs {
                    q2[2 * ib + k] = (gi | ((block_signs[k] as u32) << 9)) as u16;
                } else {
                    let pos8 = 2 * ib + k;
                    yb[2 + pos8] = (gi & 255) as u8;
                    let slot = if a38_iqq_plant(7) { 2 * ((pos8 + 1) % 4) } else { 2 * (pos8 % 4) };
                    yb[66 + pos8 / 4] |= ((gi >> 8) << slot) as u8;
                    yb[2 + 32 + pos8] = block_signs[k];
                }
            }
            scales[ib] = scale;
            max_scale = fmax(max_scale, scale);
        }
        if max_scale == 0.0 {
            continue; // XS: all qs bytes zero; S: whatever was written stays, with d = 0 (as in the C code)
        }
        let d = max_scale / 31.0;
        put_f16(yb, if xs || a38_iqq_plant(27) { d } else { d * 0.9875f32 });
        let id = 1.0 / d;
        let sc0 = if xs { 66 } else { 74 };
        for ib in 0..16 {
            let l = scale4(id, scales[ib]) as u8;
            if (ib % 2 == 0) != a38_iqq_plant(28) {
                yb[sc0 + ib / 2] = l;
            } else {
                yb[sc0 + ib / 2] |= l << 4;
            }
        }
        if xs {
            for (i, w) in q2.iter().enumerate() {
                yb[2 + 2 * i..4 + 2 * i].copy_from_slice(&w.to_le_bytes());
            }
        }
    }
}
