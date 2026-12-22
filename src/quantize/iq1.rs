//! The IQ1 quantizers: IQ1_S (1.5625 bpw, 50 bytes per 256) and IQ1_M (1.75 bpw, 56 bytes).
//!
//! Ports of `quantize_row_iq1_s_impl` and `quantize_row_iq1_m_impl` of ggml/src/ggml-quants.c (llama.cpp tag b13526, MIT licence,
//! (c) 2023-2026 The ggml authors; see THIRD-PARTY-NOTICES.txt). The float operations keep the order and the f32 precision of the C
//! code (no fused multiply-add: a C build that contracts `a*b + c*d` into fused operations, the default of GCC and clang on ARM64, can
//! round the split scores differently); every block of 256 is independent.
//!
//! The values of a block are sorted ascending with `qsort(pairs, n, 2*sizeof(float), iq1_sort_helper)`, a comparison of the value
//! ALONE: two equal values (an exact tie is common in rows that came from 16-bit weights) are ordered however the C library's `qsort`
//! orders them (glibc's merge sort keeps the original order, other libraries do not). This code sorts stably, which gives the order of
//! the glibc merge sort. A tie only matters when the best split of the sorted values falls between two equal values AND their
//! importance weights differ; then the file can differ from one made with another C library by the grid choice of those two values.

use super::{
    iq_plant::a38_iqq_plant,
    iq_tab::{self, pattern, IqTab},
    kernels::{nearest_int, put_f16},
};

const IQ1S_DELTA: f32 = 0.125;
const IQ1M_DELTA: f32 = 0.125;
const GROUP_MAX_EPS_IQ1_S: f32 = 1e-12;
const GROUP_MAX_EPS_IQ1_M: f32 = 1e-7;

#[inline(always)]
fn fmax(a: f32, b: f32) -> f32 {
    if a > b {
        a
    } else {
        b
    }
}

/// `iq1_sort_helper`: a comparison of the values only (equal values, and NaN against anything, compare equal).
#[inline(always)]
fn sort_cmp(a: f32, b: f32) -> std::cmp::Ordering {
    if a < b {
        std::cmp::Ordering::Less
    } else if a > b {
        std::cmp::Ordering::Greater
    } else {
        std::cmp::Ordering::Equal
    }
}

/// The IQ1_S and IQ1_M value sort uses C `qsort` with a comparator that looks at the value only, so equal values end in an order that depends
/// on the C library. Byte comparison on 2026-12-22 (Qwen3 0.6B, llama-quantize b13526 built for Windows): with a stable order 34 (IQ1_S) and 137
/// (IQ1_M) tensors differed in a few blocks; with the emulation of the Microsoft runtime `qsort` all 310 tensors of both types were identical.
/// So the default follows the platform: the Microsoft order on Windows, the stable order elsewhere (glibc sorts stably in practice).
/// `BURITI_IQ1_QSORT=msvc|stable` overrides it (environment only, read once, never from the web).
fn msvc_mode() -> bool {
    static MODE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *MODE.get_or_init(|| match std::env::var("BURITI_IQ1_QSORT") {
        Ok(v) if v.eq_ignore_ascii_case("msvc") => true,
        Ok(v) if v.eq_ignore_ascii_case("stable") => false,
        _ => cfg!(windows),
    })
}

/// The `qsort` of the Microsoft C runtime (the classic median-of-three quicksort with a cut-off of 8 and a selection `shortsort` below it), written
/// from the published CRT source as I remember it, comparing the values only (`iq1_sort_helper`). Unstable: equal values end in the order this
/// algorithm leaves them. NOT checked against a real MSVC binary.
fn msvc_qsort(a: &mut [(f32, usize)]) {
    let n = a.len() as isize;
    if n < 2 {
        return;
    }
    let cmp = |a: &[(f32, usize)], x: isize, y: isize| -> i32 {
        let (p, q) = (a[x as usize].0, a[y as usize].0);
        if p < q {
            -1
        } else if p > q {
            1
        } else {
            0
        }
    };
    let mut stack: Vec<(isize, isize)> = Vec::new();
    let (mut lo, mut hi) = (0isize, n - 1);
    loop {
        let size = hi - lo + 1;
        if size <= 8 {
            // shortsort: repeatedly move the maximum to the end
            let mut h = hi;
            while h > lo {
                let mut max = lo;
                for p in lo + 1..=h {
                    if cmp(a, p, max) > 0 {
                        max = p;
                    }
                }
                a.swap(max as usize, h as usize);
                h -= 1;
            }
        } else {
            let mut mid = lo + size / 2;
            if cmp(a, lo, mid) > 0 {
                a.swap(lo as usize, mid as usize);
            }
            if cmp(a, lo, hi) > 0 {
                a.swap(lo as usize, hi as usize);
            }
            if cmp(a, mid, hi) > 0 {
                a.swap(mid as usize, hi as usize);
            }
            let (mut loguy, mut higuy) = (lo, hi);
            loop {
                if mid > loguy {
                    loop {
                        loguy += 1;
                        if !(loguy < mid && cmp(a, loguy, mid) <= 0) {
                            break;
                        }
                    }
                }
                if mid <= loguy {
                    loop {
                        loguy += 1;
                        if !(loguy <= hi && cmp(a, loguy, mid) <= 0) {
                            break;
                        }
                    }
                }
                loop {
                    higuy -= 1;
                    if !(higuy > mid && cmp(a, higuy, mid) > 0) {
                        break;
                    }
                }
                if higuy < loguy {
                    break;
                }
                a.swap(loguy as usize, higuy as usize);
                if mid == higuy {
                    mid = loguy;
                }
            }
            higuy += 1;
            if mid < higuy {
                loop {
                    higuy -= 1;
                    if !(higuy > mid && cmp(a, higuy, mid) == 0) {
                        break;
                    }
                }
            }
            if mid >= higuy {
                loop {
                    higuy -= 1;
                    if !(higuy > lo && cmp(a, higuy, mid) == 0) {
                        break;
                    }
                }
            }
            if higuy - lo >= hi - loguy {
                if lo < higuy {
                    stack.push((lo, higuy));
                }
                if loguy < hi {
                    lo = loguy;
                    continue;
                }
            } else {
                if loguy < hi {
                    stack.push((loguy, hi));
                }
                if lo < higuy {
                    hi = higuy;
                    continue;
                }
            }
        }
        match stack.pop() {
            Some((l, h)) => {
                lo = l;
                hi = h;
            }
            None => return,
        }
    }
}

/// The values of `xb` ascending, each with its position in the block (stable: equal values keep their order).
fn sorted_pairs(xb: &[f32], descending: bool) -> Vec<(f32, usize)> {
    let mut pairs: Vec<(f32, usize)> = xb.iter().copied().enumerate().map(|(j, v)| (v, j)).collect();
    if descending {
        pairs.sort_by(|a, b| sort_cmp(b.0, a.0));
    } else if msvc_mode() {
        msvc_qsort(&mut pairs);
    } else {
        pairs.sort_by(|a, b| sort_cmp(a.0, b.0));
    }
    pairs
}

/// ggml's `iq1_find_best_neighbour2`: among the neighbours of a pattern, the grid point with the smallest weighted squared error at
/// `scale` (the levels map to the three values of `xg`). Writes the levels of the winner to `l`; returns its grid index. When no
/// neighbour is finite the whole grid is searched, and then the first neighbour is taken (the C code aborts there).
fn find_best_neighbour2(tab: &IqTab, nb: &[u16], xval: &[f32], weight: &[f32], scale: f32, xg: &[f32; 3], l: &mut [u8]) -> usize {
    let mut best_score = f32::MAX;
    let mut grid_index: i64 = -1;
    for &j in nb {
        let pg = tab.point(j as usize);
        let mut d2 = 0f32;
        for i in 0..8 {
            let q = xg[((pg[i] - 1) / 2) as usize];
            let w = weight[i];
            let diff = scale * q - xval[i];
            d2 += w * diff * diff;
        }
        if d2 < best_score {
            best_score = d2;
            grid_index = j as i64;
        }
    }
    if grid_index < 0 {
        // the C code reads `xval[i]` with the grid index `i` here (a typo of its own: out of the block); the indexes of the block are used
        for i in 0..(tab.grid.len() / tab.dim) {
            let grid_i = tab.point(i);
            let mut d2 = 0f32;
            for j in 0..8 {
                let w = weight[j];
                let q = xg[((grid_i[j] - 1) / 2) as usize];
                let diff = scale * q - xval[j];
                d2 += w * diff * diff;
            }
            if d2 < best_score {
                best_score = d2;
                grid_index = i as i64;
            }
        }
    }
    if grid_index < 0 {
        grid_index = nb.first().copied().unwrap_or(0) as i64;
    }
    let pg = tab.point(grid_index as usize);
    for i in 0..8 {
        l[i] = ((pg[i] - 1) / 2) as u8;
    }
    grid_index as usize
}

// ------------------------------------------------------------------------------------------------ IQ1_S

/// One row of IQ1_S (`qw`: the importance weights of the row; the C code requires them).
pub(super) fn s_row(x: &[f32], qw: &[f32], y: &mut [u8]) {
    let tab = iq_tab::iq1();
    const BS: usize = 32;
    let x_p = [-1.0f32 + IQ1S_DELTA, IQ1S_DELTA, 1.0f32 + IQ1S_DELTA];
    let x_m = [-1.0f32 - IQ1S_DELTA, -IQ1S_DELTA, 1.0f32 - IQ1S_DELTA];
    for (ibl, yb) in y.chunks_exact_mut(50).enumerate() {
        yb.fill(0); // d = 0, qs and qh zero; layout: d (2), qs (32), qh (8 words of 16 bits)
        let xbl = &x[256 * ibl..256 * ibl + 256];
        let mut scales = [0f32; 8];
        let mut shifts = [0i8; 8];
        let mut max_scale = 0f32;
        let mut sumx2 = 0f32;
        for &v in xbl {
            sumx2 += v * v;
        }
        let sigma2 = 2.0f32 * sumx2 / 256.0;
        for ib in 0..8 {
            let xb = &xbl[BS * ib..BS * ib + BS];
            let qwb = &qw[256 * ibl + BS * ib..256 * ibl + BS * ib + BS];
            let mut weight = [0f32; BS];
            for i in 0..BS {
                weight[i] = qwb[i] * (sigma2 + xb[i] * xb[i]).sqrt();
            }
            let mut max = xb[0].abs();
            for i in 1..BS {
                max = fmax(max, xb[i].abs());
            }
            if max < GROUP_MAX_EPS_IQ1_S {
                scales[ib] = 0.0;
                shifts[ib] = 1;
                continue;
            }
            // Solve the weighted squared-difference problem exactly: with three values (-1, 0, 1) the best split of the sorted values
            // into three runs is found by trying every pair of boundaries with prefix sums.
            let pairs = sorted_pairs(xb, a38_iqq_plant(13));
            let mut sumx = [0f32; BS + 1];
            let mut sumw = [0f32; BS + 1];
            for j in 0..BS {
                let i = pairs[j].1;
                sumx[j + 1] = sumx[j] + weight[i] * xb[i];
                sumw[j + 1] = sumw[j] + weight[i];
            }
            let mut best_score = -f32::MAX;
            let mut scale = max;
            let (mut besti1, mut besti2, mut best_shift) = (-1i32, -1i32, 0i32);
            for i1 in 0..=BS {
                for i2 in i1..=BS {
                    let sumqx = (sumx[i1] - sumx[0]) * x_p[0] + (sumx[i2] - sumx[i1]) * x_p[1] + (sumx[BS] - sumx[i2]) * x_p[2];
                    let sumq2 = (sumw[i1] - sumw[0]) * x_p[0] * x_p[0] + (sumw[i2] - sumw[i1]) * x_p[1] * x_p[1] + (sumw[BS] - sumw[i2]) * x_p[2] * x_p[2];
                    if sumq2 > 0.0 && sumqx * sumqx > best_score * sumq2 {
                        scale = sumqx / sumq2;
                        best_score = scale * sumqx;
                        besti1 = i1 as i32;
                        besti2 = i2 as i32;
                        best_shift = 1;
                    }
                    let sumqx = (sumx[i1] - sumx[0]) * x_m[0] + (sumx[i2] - sumx[i1]) * x_m[1] + (sumx[BS] - sumx[i2]) * x_m[2];
                    let sumq2 = (sumw[i1] - sumw[0]) * x_m[0] * x_m[0] + (sumw[i2] - sumw[i1]) * x_m[1] * x_m[1] + (sumw[BS] - sumw[i2]) * x_m[2] * x_m[2];
                    if sumq2 > 0.0 && sumqx * sumqx > best_score * sumq2 {
                        scale = sumqx / sumq2;
                        best_score = scale * sumqx;
                        besti1 = i1 as i32;
                        besti2 = i2 as i32;
                        best_shift = -1;
                    }
                }
            }
            if besti1 < 0 || besti2 < 0 || best_shift == 0 {
                scales[ib] = 0.0;
                shifts[ib] = 1;
                continue;
            }
            let (b1, b2) = (besti1 as usize, besti2 as usize);
            let mut l = [1u8; BS];
            for j in 0..b1 {
                l[pairs[j].1] = 0;
            }
            for j in b1..b2 {
                l[pairs[j].1] = 1;
            }
            for j in b2..BS {
                l[pairs[j].1] = 2;
            }
            if scale < 0.0 {
                for v in l.iter_mut() {
                    *v = 2 - *v;
                }
                scale = -scale;
                best_shift = -best_shift;
            }
            let mut all_on_grid = true;
            let xx = if best_shift == 1 { &x_p } else { &x_m };
            let mut index = [0usize; BS / 8];
            for k in 0..BS / 8 {
                let u = pattern(&l[8 * k..8 * k + 8], 2);
                let mut gi = tab.on_grid(u);
                if gi < 0 {
                    all_on_grid = false;
                    gi = match tab.neighbours(u) {
                        Some(nb) => find_best_neighbour2(tab, nb, &xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], scale, xx, &mut l[8 * k..8 * k + 8]) as i32,
                        None => 0,
                    };
                }
                index[k] = gi as usize;
            }
            if !all_on_grid {
                let (mut sumqx, mut sumq2) = (0f32, 0f32);
                for k in 0..BS / 8 {
                    let pg = tab.point(index[k]);
                    for j in 0..8 {
                        let w = weight[8 * k + j];
                        let q = xx[((pg[j] - 1) / 2) as usize];
                        sumqx += w * q * xb[8 * k + j];
                        sumq2 += w * q * q;
                    }
                }
                if sumqx > 0.0 && sumq2 > 0.0 {
                    scale = sumqx / sumq2;
                }
            }
            let mut h = 0u16;
            for k in 0..BS / 8 {
                yb[2 + (BS / 8) * ib + k] = (index[k] & 255) as u8;
                h |= ((index[k] >> 8) as u16) << (3 * k);
            }
            yb[34 + 2 * ib..36 + 2 * ib].copy_from_slice(&h.to_le_bytes());
            scales[ib] = scale;
            shifts[ib] = best_shift as i8;
            max_scale = fmax(max_scale, scale);
        }
        if max_scale == 0.0 {
            continue;
        }
        let d = max_scale / 15.0;
        put_f16(yb, if a38_iqq_plant(14) { d } else { d * 1.125f32 }); // 1.125 is another fudge factor of the C code
        let id = 1.0 / d;
        for ib in 0..8 {
            let mut l = nearest_int(0.5f32 * (id * scales[ib] - 1.0)).min(7).max(0) as u16;
            if shifts[ib] == -1 && !a38_iqq_plant(15) {
                l |= 8;
            }
            let at = 34 + 2 * ib;
            let qh = u16::from_le_bytes([yb[at], yb[at + 1]]) | (l << 12);
            yb[at..at + 2].copy_from_slice(&qh.to_le_bytes());
        }
    }
}

// ------------------------------------------------------------------------------------------------ IQ1_M

/// The weights of a 16-block: `qw * sqrt(sigma2 + x^2)`, or `x^2` without a matrix.
fn weights16(xb: &[f32], qw: Option<&[f32]>, sigma2: f32) -> [f32; 16] {
    let mut weight = [0f32; 16];
    match qw {
        Some(q) => {
            for i in 0..16 {
                weight[i] = q[i] * (sigma2 + xb[i] * xb[i]).sqrt();
            }
        }
        None => {
            for i in 0..16 {
                weight[i] = xb[i] * xb[i];
            }
        }
    }
    weight
}

/// One row of IQ1_M (`qw`: the importance weights of the row, or `None`: the weights are then `x^2`).
pub(super) fn m_row(x: &[f32], qw: Option<&[f32]>, y: &mut [u8]) {
    let tab = iq_tab::iq1();
    const BS: usize = 16;
    let x_p = [-1.0f32 + IQ1M_DELTA, IQ1M_DELTA, 1.0f32 + IQ1M_DELTA];
    let x_m = [-1.0f32 - IQ1M_DELTA, -IQ1M_DELTA, 1.0f32 - IQ1M_DELTA];
    let masks: [u8; 4] = if a38_iqq_plant(17) { [0x00, 0x08, 0x80, 0x88] } else { [0x00, 0x80, 0x08, 0x88] };
    // which table of levels a 8-group uses for the shift `k` of its 16-block: the first group follows the high bit, the second the low bit
    let table_of = |k: usize, best_k: usize| -> [f32; 3] {
        if k == 0 {
            if best_k < 2 {
                x_p
            } else {
                x_m
            }
        } else if best_k % 2 == 0 {
            x_p
        } else {
            x_m
        }
    };
    for (ibl, yb) in y.chunks_exact_mut(56).enumerate() {
        yb.fill(0); // layout: qs (32), qh (16), scales (4 words of 16 bits)
        let xbl = &x[256 * ibl..256 * ibl + 256];
        let mut scales = [0f32; 16];
        let mut shifts = [0usize; 16];
        let mut max_scale = 0f32;
        let mut sumx2 = 0f32;
        for &v in xbl {
            sumx2 += v * v;
        }
        let sigma2 = 2.0f32 * sumx2 / 256.0;
        for ib in 0..16 {
            let xb = &xbl[BS * ib..BS * ib + BS];
            let weight = weights16(xb, qw.map(|w| &w[256 * ibl + BS * ib..256 * ibl + BS * ib + BS]), sigma2);
            let mut max = xb[0].abs();
            for i in 1..BS {
                max = fmax(max, xb[i].abs());
            }
            if max < GROUP_MAX_EPS_IQ1_M {
                scales[ib] = 0.0;
                shifts[ib] = 0;
                continue;
            }
            let pairs = sorted_pairs(xb, false);
            let mut best_score = -f32::MAX;
            let mut scale = max;
            let (mut besti1, mut besti2, mut best_k) = (-1i32, -1i32, -1i32);
            // 0: +, +   1: +, -   2: -, +   3: -, -   (the sign of each half of the block)
            // prefix sums are kept per half of the block because each half can use a different table (x_p or x_m); since
            // v[0]-v[1] = v[1]-v[2] = -1 for both tables, the three-run sum of a split collapses to T*v[2] - px[i1] - px[i2]
            {
                let mut px = [[0f32; BS + 1]; 2];
                let mut pw = [[0f32; BS + 1]; 2];
                for j in 0..BS {
                    let i = pairs[j].1;
                    let h = if i < BS / 2 { 0 } else { 1 };
                    px[h][j + 1] = px[h][j] + weight[i] * xb[i];
                    px[1 - h][j + 1] = px[1 - h][j];
                    pw[h][j + 1] = pw[h][j] + weight[i];
                    pw[1 - h][j + 1] = pw[1 - h][j];
                }
                let txs = [px[0][BS], px[1][BS]];
                let tws = [pw[0][BS], pw[1][BS]];
                let p2 = x_p[2];
                let m2 = x_m[2];
                let cp1 = x_p[0] * x_p[0] - x_p[1] * x_p[1];
                let cp2 = x_p[1] * x_p[1] - x_p[2] * x_p[2];
                let cm1 = x_m[0] * x_m[0] - x_m[1] * x_m[1];
                let cm2 = x_m[1] * x_m[1] - x_m[2] * x_m[2];
                for i1 in 0..=BS {
                    for i2 in i1..=BS {
                        let (mut qx_p, mut qx_m, mut q2_p, mut q2_m) = ([0f32; 2], [0f32; 2], [0f32; 2], [0f32; 2]);
                        for h in 0..2 {
                            let sx = px[h][i1] + px[h][i2];
                            qx_p[h] = txs[h] * p2 - sx;
                            qx_m[h] = txs[h] * m2 - sx;
                            q2_p[h] = tws[h] * p2 * p2 + pw[h][i1] * cp1 + pw[h][i2] * cp2;
                            q2_m[h] = tws[h] * m2 * m2 + pw[h][i1] * cm1 + pw[h][i2] * cm2;
                        }
                        let sumqx = [qx_p[0] + qx_p[1], qx_p[0] + qx_m[1], qx_m[0] + qx_p[1], qx_m[0] + qx_m[1]];
                        let sumq2 = [q2_p[0] + q2_p[1], q2_p[0] + q2_m[1], q2_m[0] + q2_p[1], q2_m[0] + q2_m[1]];
                        for k in 0..4 {
                            if sumq2[k] > 0.0 && sumqx[k] * sumqx[k] > best_score * sumq2[k] {
                                scale = sumqx[k] / sumq2[k];
                                best_score = scale * sumqx[k];
                                besti1 = i1 as i32;
                                besti2 = i2 as i32;
                                best_k = k as i32;
                            }
                        }
                    }
                }
            }
            if besti1 < 0 || besti2 < 0 || best_k < 0 {
                scales[ib] = 0.0;
                shifts[ib] = 0;
                continue;
            }
            let (b1, b2) = (besti1 as usize, besti2 as usize);
            let mut l = [1u8; BS];
            for j in 0..b1 {
                l[pairs[j].1] = 0;
            }
            for j in b1..b2 {
                l[pairs[j].1] = 1;
            }
            for j in b2..BS {
                l[pairs[j].1] = 2;
            }
            let mut best_k = best_k as usize;
            if scale < 0.0 {
                for v in l.iter_mut() {
                    *v = 2 - *v;
                }
                scale = -scale;
                best_k = 3 - best_k;
            }
            let mut all_on_grid = true;
            let mut index = [0usize; 2];
            for k in 0..2 {
                let xx = table_of(k, best_k);
                let u = pattern(&l[8 * k..8 * k + 8], 2);
                let mut gi = tab.on_grid(u);
                if gi < 0 {
                    all_on_grid = false;
                    gi = match tab.neighbours(u) {
                        Some(nb) => find_best_neighbour2(tab, nb, &xb[8 * k..8 * k + 8], &weight[8 * k..8 * k + 8], scale, &xx, &mut l[8 * k..8 * k + 8]) as i32,
                        None => 0,
                    };
                }
                index[k] = gi as usize;
            }
            if !all_on_grid {
                let (mut sumqx_f, mut sumq2_f) = (0f32, 0f32);
                for k in 0..2 {
                    let xx = table_of(k, best_k);
                    let pg = tab.point(index[k]);
                    for j in 0..8 {
                        let w = weight[8 * k + j];
                        let q = xx[((pg[j] - 1) / 2) as usize];
                        sumqx_f += w * q * xb[8 * k + j];
                        sumq2_f += w * q * q;
                    }
                }
                if sumqx_f > 0.0 && sumq2_f > 0.0 {
                    scale = sumqx_f / sumq2_f;
                }
            }
            yb[2 * ib] = (index[0] & 255) as u8;
            yb[2 * ib + 1] = (index[1] & 255) as u8;
            yb[32 + ib] = ((index[0] >> 8) | ((index[1] >> 8) << 4)) as u8;
            scales[ib] = scale;
            shifts[ib] = best_k;
            max_scale = fmax(max_scale, scale);
        }
        if max_scale == 0.0 {
            continue;
        }
        let mut sc = [0u16; 4];
        let mut d = max_scale / 15.0;
        let id = 1.0 / d;
        let (mut sumqx_f, mut sumq2_f) = (0f32, 0f32);
        for ib in 0..16 {
            let l = nearest_int(0.5f32 * (id * scales[ib] - 1.0)).min(7).max(0);
            let shift = if a38_iqq_plant(18) { 3 * (3 - ib % 4) } else { 3 * (ib % 4) };
            sc[ib / 4] |= (l << shift) as u16;
            yb[32 + ib] |= masks[shifts[ib]];
            let xb = &xbl[BS * ib..BS * ib + BS];
            let weight = weights16(xb, qw.map(|w| &w[256 * ibl + BS * ib..256 * ibl + BS * ib + BS]), sigma2);
            for k in 0..2 {
                let xx = table_of(k, shifts[ib]);
                let qh = yb[32 + ib] as usize;
                let pg = tab.point(yb[2 * ib + k] as usize + ((qh << (8 - 4 * k)) & 0x700));
                for j in 0..8 {
                    let w = weight[8 * k + j];
                    let q = xx[((pg[j] - 1) / 2) as usize] * (2 * l + 1) as f32;
                    sumqx_f += w * q * xb[8 * k + j];
                    sumq2_f += w * q * q;
                }
            }
        }
        if sumq2_f > 0.0 && !a38_iqq_plant(16) {
            d = sumqx_f / sumq2_f;
        }
        let bits = crate::native::f16::f32_to_f16(d * 1.1125f32); // 1.1125 is another fudge factor of the C code
        sc[0] |= (bits & 0x000f) << 12;
        sc[1] |= (bits & 0x00f0) << 8;
        sc[2] |= (bits & 0x0f00) << 4;
        sc[3] |= bits & 0xf000;
        for (i, w) in sc.iter().enumerate() {
            yb[48 + 2 * i..50 + 2 * i].copy_from_slice(&w.to_le_bytes());
        }
    }
}
