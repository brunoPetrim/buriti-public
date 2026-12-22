//! The IQ3 quantizers: IQ3_XXS (3.0625 bpw, 98 bytes per 256) and IQ3_S (3.4375 bpw, 110 bytes).
//!
//! Ports of `quantize_row_iq3_xxs_impl` (grid size 256) and `quantize_row_iq3_s_impl` of ggml/src/ggml-quants.c (llama.cpp tag
//! b13526, MIT licence, (c) 2023-2026 The ggml authors; see THIRD-PARTY-NOTICES.txt). The float operations keep the order and the
//! f32 precision of the C code; every block of 256 is independent. `quantize_row_iq3_xxs_impl` can also write IQ3_S blocks when
//! called with grid size 512, but `quantize_iq3_s` never does that (it has its own function), so only the 256 variant is here.
//!
//! Quirk kept on purpose (IQ3_S): the C code advances the `qs` and `signs` write positions only at the END of a 32-block's work, so a
//! block of exactly zero values (`!max`, the early `continue`) leaves a hole: the next block's grid indexes and signs are written where
//! the zero block's would be, and the last positions of the row stay zero. The `qh` bits are indexed by the block number and do not
//! move. `iq3_s_a_zero_block_does_not_advance_the_write_position` pins it.

use super::{
    iq_plant::a38_iqq_plant,
    iq_tab::{self, best_neighbour, pattern},
    kernels::{nearest_int, put_f16},
};

const KMAXQ: i32 = 8;
const GROUP_MAX_EPS_IQ3_XXS: f32 = 1e-8;

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// The weights of a 32-block: `qw * sqrt(sigma2 + x^2)`, or `x^2` without a matrix.
fn weights32(xb: &[f32], qw: Option<&[f32]>, sigma2: f32, weight: &mut [f32; 32]) {
    match qw {
        Some(q) => {
            for i in 0..32 {
                weight[i] = q[i] * (sigma2 + xb[i] * xb[i]).sqrt();
            }
        }
        None => {
            for i in 0..32 {
                weight[i] = xb[i] * xb[i];
            }
        }
    }
}

/// The signs of the 8 values at `xb` as in the IQ2 quantizers (`parity`: only 7 bits are stored, see `iq2::signs8`).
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
    if parity && nflip % 2 == 1 && !a38_iqq_plant(26) {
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

/// The levels of the 4 values at `xv` for the inverse scale `id`.
#[inline(always)]
fn levels4(id: f32, xv: &[f32], out: &mut [u8]) {
    for i in 0..4 {
        let l = nearest_int(0.5f32 * (id * xv[i] - 1.0));
        out[i] = l.min(KMAXQ - 1).max(0) as u8;
    }
}

#[inline(always)]
fn sums(weight: &[f32], xval: &[f32], levels: &[u8]) -> (f32, f32) {
    let (mut sumqx, mut sumq2) = (0f32, 0f32);
    for i in 0..32 {
        let w = weight[i];
        let q = (2 * levels[i] as i32 + 1) as f32;
        sumqx += w * xval[i] * q;
        sumq2 += w * q * q;
    }
    (sumqx, sumq2)
}

/// The search of one 32-block, shared by IQ3_XXS and IQ3_S: tries the scales `max / 15 .. ` around `(15 + 0.2 * is) / max`, keeps the
/// best candidate and refines the groups that are off the grid. Returns the levels `l`, the scale and the per-group on-grid flags.
/// `steps`: the last `is` (15 for IQ3_XXS, 9 for IQ3_S, both starting at `-steps`); `skip_on_grid`: IQ3_XXS leaves the groups that are on
/// the grid alone in the refinement, IQ3_S redoes all of them.
fn search32(tab: &iq_tab::IqTab, max: f32, xval: &[f32; 32], weight: &[f32; 32], waux: &[f32; 32], steps: i32, skip_on_grid: bool, l: &mut [u8; 32]) -> f32 {
    let mut best = 0f32;
    let mut scale = max / (2 * KMAXQ - 1) as f32;
    let mut is_on_grid = [skip_on_grid; 8]; // IQ3_XXS starts with every group on the grid, IQ3_S with none
    let mut laux = [0u8; 32];
    for is in -steps..=steps {
        let id = ((2 * KMAXQ - 1) as f32 + is as f32 * 0.2f32) / max;
        let this_scale = 1.0 / id;
        let mut grid_aux = [true; 8];
        for k in 0..8 {
            levels4(id, &xval[4 * k..4 * k + 4], &mut laux[4 * k..4 * k + 4]);
            let u = pattern(&laux[4 * k..4 * k + 4], 3);
            if tab.on_grid(u) < 0 {
                grid_aux[k] = false;
                if let Some(nb) = tab.neighbours(u) {
                    best_neighbour(tab, nb, &xval[4 * k..4 * k + 4], &waux[4 * k..4 * k + 4], this_scale, &mut laux[4 * k..4 * k + 4]);
                }
            }
        }
        let (sumqx, sumq2) = sums(weight, xval, &laux);
        if sumq2 > 0.0 && sumqx * sumqx > best * sumq2 {
            scale = sumqx / sumq2;
            best = scale * sumqx;
            *l = laux;
            is_on_grid = grid_aux;
        }
    }
    let n_not_ongrid = is_on_grid.iter().filter(|g| !**g).count();
    if n_not_ongrid > 0 && scale > 0.0 {
        let id = 1.0 / scale;
        for k in 0..8 {
            if skip_on_grid && is_on_grid[k] {
                continue;
            }
            let mut lk = [0u8; 4];
            levels4(id, &xval[4 * k..4 * k + 4], &mut lk);
            let u = pattern(&lk, 3);
            let mut gi = tab.on_grid(u);
            if gi < 0 {
                gi = match tab.neighbours(u) {
                    Some(nb) => best_neighbour(tab, nb, &xval[4 * k..4 * k + 4], &waux[4 * k..4 * k + 4], scale, &mut l[4 * k..4 * k + 4]) as i32,
                    None => 0,
                };
            }
            let pg = tab.point(gi as usize);
            for i in 0..4 {
                l[4 * k + i] = ((pg[i] - 1) / 2) as u8;
            }
        }
        let (sumqx, sumq2) = sums(weight, xval, &l[..]);
        if sumq2 > 0.0 {
            scale = sumqx / sumq2;
        }
    }
    scale
}

/// The 4-bit sub-block scale of `scale` for the block scale `d`.
#[inline(always)]
fn scale4(id: f32, scale: f32) -> u32 {
    nearest_int(0.5f32 * (id * scale - 1.0)).min(15).max(0) as u32
}

// ------------------------------------------------------------------------------------------------ IQ3_XXS

/// One row of IQ3_XXS (`qw`: the importance weights of the row, or `None`: the weights are then `x^2`).
pub(super) fn xxs_row(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let tab = iq_tab::iq3_xxs();
    for (ibl, yb) in y.chunks_exact_mut(98).enumerate() {
        yb.fill(0);
        let xbl = &x[256 * ibl..256 * ibl + 256];
        let mut q3 = [0u8; 96]; // 64 grid indexes, then 8 words of scale and signs
        let mut ss = [0u32; 8];
        let mut scales = [0f32; 8];
        let mut max_scale = 0f32;
        let mut sumx2 = 0f32;
        for &v in xbl {
            sumx2 += v * v;
        }
        let sigma2 = 2.0f32 * sumx2 / 256.0;
        for ib in 0..8 {
            let xb = &xbl[32 * ib..32 * ib + 32];
            let mut weight = [0f32; 32];
            weights32(xb, qw.map(|w| &w[256 * ibl + 32 * ib..256 * ibl + 32 * ib + 32]), sigma2, &mut weight);
            let mut waux = [0f32; 32];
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
            if max < GROUP_MAX_EPS_IQ3_XXS {
                scales[ib] = 0.0;
                continue;
            }
            let mut l = [0u8; 32];
            let mut scale = search32(tab, max, &xval, &weight, &waux, 15, true, &mut l);
            if scale < 0.0 {
                // This should never happen, but just in case, flip scale so that it is positive (the scale is stored unsigned)
                // and correspondingly flip quant signs.
                scale = -scale;
                for b in block_signs.iter_mut() {
                    *b = !*b & 127;
                }
            }
            for k in 0..8 {
                let u = pattern(&l[4 * k..4 * k + 4], 3);
                q3[8 * ib + k] = tab.on_grid(u).max(0) as u8;
            }
            let shift = if a38_iqq_plant(9) { 6 } else { 7 };
            ss[ib] = block_signs[0] as u32 | ((block_signs[1] as u32) << shift) | ((block_signs[2] as u32) << (2 * shift)) | ((block_signs[3] as u32) << (3 * shift));
            scales[ib] = scale;
            max_scale = fmax(max_scale, scale);
        }
        if max_scale == 0.0 {
            continue; // d = 0 and every byte zero
        }
        let d = max_scale / 31.0;
        put_f16(yb, if a38_iqq_plant(8) { d } else { d * 1.0125f32 }); // small improvement via this fudge factor
        let id = 1.0 / d;
        for ib in 0..8 {
            ss[ib] |= scale4(id, scales[ib]) << 28;
        }
        for ib in 0..8 {
            q3[64 + 4 * ib..68 + 4 * ib].copy_from_slice(&ss[ib].to_le_bytes());
        }
        yb[2..98].copy_from_slice(&q3);
    }
}

// ------------------------------------------------------------------------------------------------ IQ3_S

/// One row of IQ3_S (`qw`: the importance weights of the row, or `None`: the weights are then `x^2`).
pub(super) fn s_row(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let tab = iq_tab::iq3_s();
    for (ibl, yb) in y.chunks_exact_mut(110).enumerate() {
        yb.fill(0);
        // layout: d (2), qs (64), qh (8), signs (32), scales (4)
        let mut scales = [0f32; 8];
        let mut max_scale = 0f32;
        let (mut qs_off, mut signs_off) = (0usize, 0usize);
        let xbl = &x[256 * ibl..256 * ibl + 256];
        let mut sumx2 = 0f32;
        for &v in xbl {
            sumx2 += v * v;
        }
        let sigma2 = 2.0f32 * sumx2 / 256.0;
        for ib in 0..8 {
            let xb = &xbl[32 * ib..32 * ib + 32];
            let mut weight = [0f32; 32];
            weights32(xb, qw.map(|w| &w[256 * ibl + 32 * ib..256 * ibl + 32 * ib + 32]), sigma2, &mut weight);
            let mut waux = [0f32; 32];
            for i in 0..32 {
                waux[i] = weight[i].sqrt();
            }
            let mut xval = [0f32; 32];
            let mut block_signs = [0u8; 4];
            for k in 0..4 {
                block_signs[k] = signs8(&xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], &mut xval[8 * k..8 * k + 8], false);
            }
            let mut max = xval[0];
            for i in 1..32 {
                max = fmax(max, xval[i]);
            }
            if max == 0.0 {
                scales[ib] = 0.0;
                if a38_iqq_plant(11) {
                    qs_off += 8;
                    signs_off += 4;
                }
                continue; // the C code does not advance qs and signs here
            }
            let mut l = [0u8; 32];
            let mut scale = search32(tab, max, &xval, &weight, &waux, 9, false, &mut l);
            if scale < 0.0 {
                scale = -scale;
                for b in block_signs.iter_mut() {
                    *b = !*b;
                }
            }
            for k in 0..8 {
                let u = pattern(&l[4 * k..4 * k + 4], 3);
                let gi = tab.on_grid(u).max(0) as u32;
                yb[2 + qs_off + k] = (gi & 255) as u8;
                let bit = if a38_iqq_plant(12) { (k + 1) % 8 } else { k };
                yb[66 + ib] |= ((gi >> 8) << bit) as u8;
            }
            qs_off += 8;
            for k in 0..4 {
                yb[74 + signs_off + k] = block_signs[k];
            }
            signs_off += 4;
            scales[ib] = scale;
            max_scale = fmax(max_scale, scale);
        }
        if max_scale == 0.0 {
            continue;
        }
        let d = max_scale / 31.0;
        put_f16(yb, if a38_iqq_plant(10) { d } else { d * 1.033f32 });
        let id = 1.0 / d;
        for ib in (0..8).step_by(2) {
            let l1 = scale4(id, scales[ib]) as u8;
            let l2 = scale4(id, scales[ib + 1]) as u8;
            yb[106 + ib / 2] = l1 | (l2 << 4);
        }
    }
}
