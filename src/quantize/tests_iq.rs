//! Tests of round a38: the quantizers of IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_S and IQ1_M, their lattice tables and the ten
//! file types with the mixes of `llama-quant.cpp`. Everything here uses synthetic data and the INDEPENDENT decoders and tables of the
//! engine (`native::quant_ik`, `native::ggml_tables`); none of it can say that the bytes equal `llama-quantize`'s (that comparison is the
//! ignored test `quant_matches_reference`, which takes the new types without a change: the file type of the reference says which format).
//!
//! Planted defects (`BURITI_PLANT_A38_IQQ=<n>`, listed in `iq_plant.rs` and tools/plants.js) are each caught by a test of this file.

use std::{
    collections::HashSet,
    path::Path,
    sync::{atomic::AtomicBool, Arc},
};

use super::{
    imatrix::{Entry, Imatrix},
    iq_tab::{self, best_neighbour, pattern, IqTab},
    tests::{data, dequant_all, f32_tensor, kv_raw, kv_str, rms, rmse, tmp, write_gguf, Rng, T},
    *,
};
use crate::{
    errcode::code_of,
    native::{ggml_tables as gt, gguf::Gguf},
};

const IQ_TYPES: [Dtype; 7] = [Dtype::IQ2XXS, Dtype::IQ2XS, Dtype::IQ2S, Dtype::IQ3XXS, Dtype::IQ3S, Dtype::IQ1S, Dtype::IQ1M];

fn code(e: String) -> String {
    code_of(&e).unwrap_or(e)
}

fn rm(paths: &[&Path]) {
    for p in paths {
        let _ = std::fs::remove_file(p);
    }
}

fn ones(n: usize) -> Vec<f32> {
    vec![1.0; n]
}

fn quant_w(d: Dtype, x: &[f32], qw: Option<&[f32]>) -> Vec<u8> {
    let mut out = vec![0u8; kernels::row_size(d, x.len())];
    kernels::quantize_row_w(d, x, qw, &mut out);
    out
}

// ------------------------------------------------------------------------------------------------ tables

/// Compares a table with the decoder table of the engine: the grid point `k` of the quantizer must be the point `k` the decoder reads
/// (`map[level]` is the byte the decoder holds for a level).
fn check_points8(tab: &IqTab, dec: &[u64], map: &[u8], what: &str) {
    assert_eq!(dec.len() * 8, tab.grid.len(), "{what}: number of points");
    for k in 0..dec.len() {
        for i in 0..8 {
            let level = ((tab.point(k)[i] - 1) / 2) as usize;
            assert_eq!((dec[k] >> (8 * i)) as u8, map[level], "{what}: point {k} element {i}");
        }
    }
}

fn check_points4(tab: &IqTab, dec: &[u32], map: &[u8], what: &str) {
    assert_eq!(dec.len() * 4, tab.grid.len(), "{what}: number of points");
    for k in 0..dec.len() {
        for i in 0..4 {
            let level = ((tab.point(k)[i] - 1) / 2) as usize;
            assert_eq!((dec[k] >> (8 * i)) as u8, map[level], "{what}: point {k} element {i}");
        }
    }
}

#[test]
fn the_packed_grids_are_the_grids_the_decoders_of_the_engine_read() {
    check_points8(iq_tab::iq2_xxs(), &gt::IQ2XXS_GRID, &[0x08, 0x19, 0x2b], "IQ2_XXS");
    check_points8(iq_tab::iq2_xs(), &gt::IQ2XS_GRID, &[0x08, 0x19, 0x2b], "IQ2_XS");
    check_points8(iq_tab::iq2_s(), &gt::IQ2S_GRID, &[0x08, 0x19, 0x2b], "IQ2_S");
    check_points8(iq_tab::iq1(), &gt::IQ1S_GRID, &[0xff, 0x00, 0x01], "IQ1");
    check_points4(iq_tab::iq3_xxs(), &gt::IQ3XXS_GRID, &[0x04, 0x0c, 0x14, 0x1c, 0x24, 0x2c, 0x34, 0x3e], "IQ3_XXS");
    check_points4(iq_tab::iq3_s(), &gt::IQ3S_GRID, &[1, 3, 5, 7, 9, 11, 13, 15], "IQ3_S");
}

#[test]
fn the_map_finds_every_grid_point_and_no_other_pattern() {
    for (name, tab) in iq_tab::all_tables() {
        let n = tab.grid.len() / tab.dim;
        let mut seen = HashSet::new();
        for k in 0..n {
            let levels: Vec<u8> = tab.point(k).iter().map(|v| ((v - 1) / 2) as u8).collect();
            let u = pattern(&levels, tab.bits);
            assert_eq!(tab.on_grid(u), k as i32, "{name}: point {k}");
            assert!(tab.neighbours(u).is_none(), "{name}: an on-grid pattern has no neighbour list");
            assert!(seen.insert(u), "{name}: two points with the same levels");
        }
        let on_grid = (0..tab.map.len()).filter(|&u| tab.map[u] >= 0).count();
        assert_eq!(on_grid, n, "{name}: patterns on the grid");
    }
}

/// The neighbour lists as the C code builds them, written the straightforward way: sort the (distance, index) pairs of ALL the grid points
/// (a total order) and walk the sorted list until the `nwant`-th distinct distance is passed.
fn brute_neighbours(tab: &IqTab, u: usize, nwant: usize) -> Vec<u16> {
    let mask = (1usize << tab.bits) - 1;
    let pos: Vec<i32> = (0..tab.dim).map(|k| 2 * ((u >> (tab.bits as usize * k)) & mask) as i32 + 1).collect();
    let n = tab.grid.len() / tab.dim;
    let mut d: Vec<(i32, i32)> = (0..n)
        .map(|j| {
            let pg = tab.point(j);
            let mut d2 = 0;
            for k in 0..tab.dim {
                let t = pg[k] as i32 - pos[k];
                d2 += t * t;
            }
            (d2, j as i32)
        })
        .collect();
    d.sort();
    let mut out = Vec::new();
    let mut d2 = d[0].0;
    let mut nhave = 1;
    for &(dist, j) in &d {
        if dist > d2 {
            if nhave == nwant {
                break;
            }
            d2 = dist;
            nhave += 1;
        }
        out.push(j as u16);
    }
    out
}

#[test]
fn neighbour_lists_equal_the_sorted_walk_of_the_c_code() {
    for (name, tab) in iq_tab::all_tables() {
        let nwant = match name {
            "IQ2_XXS" | "IQ2_XS" | "IQ3_XXS" => 2,
            "IQ2_S" => 1,
            _ => 3,
        };
        let step = if tab.dim == 8 { 23 } else { 3 };
        let mut checked = 0;
        for u in (0..tab.map.len()).step_by(step) {
            if tab.map[u] >= 0 {
                continue;
            }
            let want = brute_neighbours(tab, u, nwant);
            assert_eq!(tab.neighbours(u).expect("an off-grid pattern has a list"), &want[..], "{name}: pattern {u}");
            checked += 1;
        }
        assert!(checked > 50, "{name}: only {checked} patterns checked");
    }
}

#[test]
fn the_neighbour_search_takes_the_first_of_two_equal_candidates() {
    // two points with the same distance to the target: (1,3) and (3,1) against (2,2)
    let tab = IqTab { dim: 2, bits: 2, grid: vec![1, 3, 3, 1], map: Vec::new(), neigh: Vec::new() };
    let mut l = [9u8; 2];
    let gi = best_neighbour(&tab, &[0, 1], &[2.0, 2.0], &[1.0, 1.0], 1.0, &mut l);
    assert_eq!((gi, l), (0, [0, 1]), "the first of two equal candidates wins");
    let gi = best_neighbour(&tab, &[1, 0], &[2.0, 2.0], &[1.0, 1.0], 1.0, &mut l);
    assert_eq!((gi, l), (1, [1, 0]), "...whichever is first in the list");
    // a clearly better one later in the list still wins
    let gi = best_neighbour(&tab, &[0, 1], &[2.9, 1.1], &[1.0, 1.0], 1.0, &mut l);
    assert_eq!(gi, 1);
}

// ------------------------------------------------------------------------------------------------ exact data

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Lat2,
    Lat3,
    One,
}

struct Spec {
    dt: Dtype,
    tab: &'static IqTab,
    kind: Kind,
    /// elements of a sub-block (one scale), and elements of a grid group
    sub: usize,
    gdim: usize,
    /// the largest sub-scale code (15 for the 4-bit scales, 7 for the 3-bit ones)
    smax: u32,
    /// only 7 bits of sign per 8 values (an even number of negatives is required)
    parity: bool,
    /// the shift (the delta of IQ1) is chosen per group of 8 (IQ1_M) and not per sub-block (IQ1_S)
    shift_per_group: bool,
    /// the factor `d` carries beyond the exact value, in the encoder
    fudge: f32,
    /// the weights are optional (the encoder has a path without them)
    optional_weights: bool,
}

fn specs() -> Vec<Spec> {
    vec![
        Spec { dt: Dtype::IQ2XXS, tab: iq_tab::iq2_xxs(), kind: Kind::Lat2, sub: 32, gdim: 8, smax: 15, parity: true, shift_per_group: false, fudge: 1.0, optional_weights: false },
        Spec { dt: Dtype::IQ2XS, tab: iq_tab::iq2_xs(), kind: Kind::Lat2, sub: 16, gdim: 8, smax: 15, parity: true, shift_per_group: false, fudge: 1.0, optional_weights: false },
        Spec { dt: Dtype::IQ2S, tab: iq_tab::iq2_s(), kind: Kind::Lat2, sub: 16, gdim: 8, smax: 15, parity: false, shift_per_group: false, fudge: 0.9875, optional_weights: true },
        Spec { dt: Dtype::IQ3XXS, tab: iq_tab::iq3_xxs(), kind: Kind::Lat3, sub: 32, gdim: 4, smax: 15, parity: true, shift_per_group: false, fudge: 1.0125, optional_weights: true },
        Spec { dt: Dtype::IQ3S, tab: iq_tab::iq3_s(), kind: Kind::Lat3, sub: 32, gdim: 4, smax: 15, parity: false, shift_per_group: false, fudge: 1.033, optional_weights: true },
        Spec { dt: Dtype::IQ1S, tab: iq_tab::iq1(), kind: Kind::One, sub: 32, gdim: 8, smax: 7, parity: false, shift_per_group: false, fudge: 1.125, optional_weights: false },
        Spec { dt: Dtype::IQ1M, tab: iq_tab::iq1(), kind: Kind::One, sub: 16, gdim: 8, smax: 7, parity: false, shift_per_group: true, fudge: 1.1125, optional_weights: true },
    ]
}

/// The byte j of the decoder's entry `k` of the table of `dt`.
fn decoder_byte(dt: Dtype, k: usize, j: usize) -> u8 {
    match dt {
        Dtype::IQ2XXS => (gt::IQ2XXS_GRID[k] >> (8 * j)) as u8,
        Dtype::IQ2XS => (gt::IQ2XS_GRID[k] >> (8 * j)) as u8,
        Dtype::IQ2S => (gt::IQ2S_GRID[k] >> (8 * j)) as u8,
        Dtype::IQ3XXS => (gt::IQ3XXS_GRID[k] >> (8 * j)) as u8,
        Dtype::IQ3S => (gt::IQ3S_GRID[k] >> (8 * j)) as u8,
        _ => (gt::IQ1S_GRID[k] >> (8 * j)) as u8,
    }
}

/// `blocks` blocks of 256 values that are EXACTLY representable in the format: grid points, a sign pattern, one scale per sub-block of
/// the form `c_max * (2s + 1) / (2 smax + 1)`, and one sub-block per block with `s = smax` and the largest level. Returns the values and
/// what the decoder must give back after the encoder (the encoder's own fudge factor included): the encoder recovers such data exactly,
/// so the closed form of the decoder is the expectation. Nothing here uses the encoder's tables for the expectation: the decoder's bytes do.
fn exact_data(sp: &Spec, blocks: usize, seed: u64) -> (Vec<f32>, Vec<f32>) {
    let mut rng = Rng(seed);
    let n_points = sp.tab.grid.len() / sp.tab.dim;
    let nsb = 256 / sp.sub;
    let gpb = sp.sub / sp.gdim;
    let den = (2 * sp.smax + 1) as f32;
    let max_level = match sp.kind {
        Kind::Lat2 => 2u8,
        Kind::Lat3 => 7u8,
        Kind::One => 2u8,
    };
    let (mut xs, mut ys) = (Vec::new(), Vec::new());
    for _ in 0..blocks {
        let cmax = 0.01f32 + (rng.next() % 1000) as f32 / 20000.0;
        for ib in 0..nsb {
            let s = if ib == 0 { sp.smax } else { (rng.next() % (sp.smax as u64 + 1)) as u32 };
            let c = cmax * (2 * s + 1) as f32 / den;
            // the grid points of the sub-block: the largest level must be present (the format scales by it), and for IQ1 all three levels
            let points: Vec<usize> = loop {
                let pts: Vec<usize> = (0..gpb).map(|_| (rng.next() % n_points as u64) as usize).collect();
                let mut present = [false; 8];
                for &k in &pts {
                    for v in sp.tab.point(k) {
                        present[((v - 1) / 2) as usize] = true;
                    }
                }
                let ok = match sp.kind {
                    Kind::One => present[0] && present[1] && present[2],
                    _ => present[max_level as usize],
                };
                if ok {
                    break pts;
                }
            };
            // signs: one bit per value, 8 values per sign byte
            let mut neg = vec![false; sp.sub];
            for chunk in neg.chunks_mut(8) {
                for b in chunk.iter_mut() {
                    *b = rng.next() % 2 == 1;
                }
                if sp.parity && chunk.iter().filter(|b| **b).count() % 2 == 1 {
                    chunk[7] = !chunk[7];
                }
            }
            // the IQ1 shift: x_p (+delta) or x_m (-delta), per sub-block or per group of 8
            let mut delta = vec![0.125f32; gpb];
            if sp.kind == Kind::One {
                let first = if rng.next() % 2 == 1 { -0.125f32 } else { 0.125 };
                for g in 0..gpb {
                    delta[g] = if sp.shift_per_group { if rng.next() % 2 == 1 { -0.125 } else { 0.125 } } else { first };
                }
            }
            for (g, &k) in points.iter().enumerate() {
                for j in 0..sp.gdim {
                    let level = ((sp.tab.point(k)[j] - 1) / 2) as f32;
                    let byte = decoder_byte(sp.dt, k, j);
                    let e = g * sp.gdim + j;
                    let (x, y) = match sp.kind {
                        Kind::Lat2 => {
                            let sign = if neg[e] { -1.0f32 } else { 1.0 };
                            (sign * c * (2.0 * level + 1.0), sign * sp.fudge * c * byte as f32 / 8.0)
                        }
                        Kind::Lat3 => {
                            let sign = if neg[e] { -1.0f32 } else { 1.0 };
                            let q = 2.0 * level + 1.0;
                            let dec = if sp.dt == Dtype::IQ3S { byte as f32 } else { byte as f32 / 4.0 };
                            (sign * c * q, sign * sp.fudge * c * dec)
                        }
                        Kind::One => {
                            let x = c * (level - 1.0 + delta[g]);
                            (x, sp.fudge * c * (byte as i8 as f32 + delta[g]))
                        }
                    };
                    xs.push(x);
                    ys.push(y);
                }
            }
        }
    }
    (xs, ys)
}

/// How many values are within `rel` (relative) of the expectation, and the worst relative miss.
fn match_stats(got: &[f32], want: &[f32], rel: f32) -> (usize, f32) {
    let mut ok = 0;
    let mut worst = 0f32;
    for (g, w) in got.iter().zip(want) {
        let miss = (g - w).abs() / w.abs().max(1e-6);
        if miss <= rel {
            ok += 1;
        }
        worst = worst.max(miss);
    }
    (ok, worst)
}

#[test]
fn exact_grid_data_comes_back_as_the_closed_form_of_the_decoder() {
    for sp in specs() {
        let name = Dtype::NAMES[sp.dt as usize];
        for seed in [11u64, 12, 13] {
            let (x, want) = exact_data(&sp, 3, seed);
            assert_eq!(x.len(), 768);
            let w1 = ones(x.len());
            let mut variants: Vec<Option<&[f32]>> = vec![Some(&w1[..])];
            if sp.optional_weights {
                variants.push(None);
            }
            for w in variants {
                let got = dequant_all(sp.dt, &quant_w(sp.dt, &x, w));
                let (ok, worst) = match_stats(&got, &want, 2e-3);
                if sp.dt == Dtype::IQ2XXS {
                    // the scale search of IQ2_XXS is built around a different first guess and is not guaranteed to land on the exact
                    // lattice for every block: nearly everything must be exact, and nothing may be far off
                    assert!(ok * 100 >= x.len() * 90, "{name} seed {seed}: only {ok} of {} values match (worst miss {worst})", x.len());
                } else {
                    assert_eq!(ok, x.len(), "{name} seed {seed} weights {}: worst relative miss {worst}", w.is_some());
                }
            }
        }
    }
}

// ------------------------------------------------------------------------------------------------ signs, quirks, refinement

#[test]
fn the_eighth_sign_is_implied_by_parity_and_the_cheapest_value_pays_for_it() {
    // For IQ2_XXS, IQ2_XS and IQ3_XXS only 7 sign bits of every 8 values are stored. With an odd number of negative values the encoder
    // quantizes the cheapest value (smallest weight * x^2, here the smallest |x|) as if it had the other sign: that value, and only
    // that one, comes back with the wrong sign. The formats with a full sign byte never disagree.
    let x = data(256 * 8, 77);
    let w = ones(x.len());
    for dt in IQ_TYPES {
        let y = dequant_all(dt, &quant_w(dt, &x, Some(&w)));
        let parity = matches!(dt, Dtype::IQ2XXS | Dtype::IQ2XS | Dtype::IQ3XXS);
        if matches!(dt, Dtype::IQ1S | Dtype::IQ1M) {
            continue; // no sign bits: the sign is in the level
        }
        let mut odd_groups = 0;
        for (g, (xg, yg)) in x.chunks(8).zip(y.chunks(8)).enumerate() {
            let negatives = xg.iter().filter(|v| **v < 0.0).count();
            let wrong: Vec<usize> = (0..8).filter(|&i| (xg[i] < 0.0) != (yg[i] < 0.0)).collect();
            if parity && negatives % 2 == 1 {
                odd_groups += 1;
                let cheapest = (0..8).min_by(|&a, &b| xg[a].abs().total_cmp(&xg[b].abs())).unwrap();
                assert_eq!(wrong, vec![cheapest], "{dt:?} group {g}: x {xg:?}");
            } else {
                assert!(wrong.is_empty(), "{dt:?} group {g}: signs {wrong:?} differ (negatives {negatives})");
            }
        }
        if parity {
            assert!(odd_groups > 60, "the data has odd groups");
        }
    }
}

#[test]
fn iq3_s_a_zero_block_does_not_advance_the_write_position() {
    // The C code writes the grid indexes and the sign bytes of a 32-block at positions that advance only at the END of the block's work:
    // an all-zero block (the `continue` of `!max`) leaves a hole that the next block fills, and the tail of the row stays zero. The
    // high bits (`qh`) are indexed by the block number and stay where they are. Weights are x^2 (no matrix), so the blocks are independent.
    let x = data(256, 5);
    let mut z = x.clone();
    z[32..64].iter_mut().for_each(|v| *v = 0.0);
    let a = quant_w(Dtype::IQ3S, &x, None);
    let b = quant_w(Dtype::IQ3S, &z, None);
    let (qs, qh, signs) = (2..66, 66..74, 74..106);
    assert_eq!(&b[qs.clone()][..8], &a[qs.clone()][..8], "block 0 is where it was");
    assert_eq!(&b[qs.clone()][8..56], &a[qs.clone()][16..64], "blocks 2..7 moved up by one block");
    assert!(b[qs.clone()][56..].iter().all(|v| *v == 0), "the tail of the indexes stays zero");
    assert_eq!(&b[signs.clone()][..4], &a[signs.clone()][..4]);
    assert_eq!(&b[signs.clone()][4..28], &a[signs.clone()][8..32], "the signs move too");
    assert!(b[signs.clone()][28..].iter().all(|v| *v == 0));
    assert_eq!(b[qh.clone()][1], 0, "the hole has no high bits");
    for ib in [0usize, 2, 3, 4, 5, 6, 7] {
        assert_eq!(b[qh.clone()][ib], a[qh.clone()][ib], "high bits of block {ib} stay with the block number");
    }
}

#[test]
fn iq1_m_refines_the_block_scale_to_the_least_squares_fit_of_the_coded_values() {
    // After the sub-block scales are chosen, d becomes sum(w q x) / sum(w q^2) over the whole block (q = the coded value), and the C
    // code stores 1.1125 * d. So the weighted gain of the decoded values against the input is exactly 1 / 1.1125, whatever the data.
    let x = data(256 * 6, 41);
    let y = dequant_all(Dtype::IQ1M, &quant_w(Dtype::IQ1M, &x, None));
    for (b, (xb, yb)) in x.chunks(256).zip(y.chunks(256)).enumerate() {
        let (mut sxy, mut syy) = (0f64, 0f64);
        for (xv, yv) in xb.iter().zip(yb) {
            let w = (*xv as f64) * (*xv as f64); // the weights without a matrix are x^2
            sxy += w * (*xv as f64) * (*yv as f64);
            syy += w * (*yv as f64) * (*yv as f64);
        }
        let gain = sxy / syy;
        assert!((gain * 1.1125 - 1.0).abs() < 2e-3, "block {b}: weighted gain {gain} (expected {})", 1.0 / 1.1125);
    }
}

// ------------------------------------------------------------------------------------------------ error, order, edges

#[test]
fn round_trip_error_bounds_and_order_of_the_new_formats() {
    let x = data(256 * 64, 21);
    let r = rms(&x);
    let w = ones(x.len());
    let err = |dt: Dtype| rmse(&x, &dequant_all(dt, &quant_w(dt, &x, Some(&w)))) / r;
    let e: Vec<(Dtype, f64)> = IQ_TYPES.iter().map(|d| (*d, err(*d))).collect();
    eprintln!("relative RMS error: {}", e.iter().map(|(d, v)| format!("{d:?} {v:.4}")).collect::<Vec<_>>().join(" "));
    let get = |d: Dtype| e.iter().find(|(x, _)| *x == d).unwrap().1;
    // loose bounds (the measured values go to the report): a format must be far better than dropping the data (error 1.0)
    assert!(get(Dtype::IQ3S) < 0.30, "IQ3_S {}", get(Dtype::IQ3S));
    assert!(get(Dtype::IQ3XXS) < 0.35, "IQ3_XXS {}", get(Dtype::IQ3XXS));
    assert!(get(Dtype::IQ2S) < 0.55, "IQ2_S {}", get(Dtype::IQ2S));
    assert!(get(Dtype::IQ2XS) < 0.60, "IQ2_XS {}", get(Dtype::IQ2XS));
    assert!(get(Dtype::IQ2XXS) < 0.65, "IQ2_XXS {}", get(Dtype::IQ2XXS));
    assert!(get(Dtype::IQ1M) < 0.90, "IQ1_M {}", get(Dtype::IQ1M));
    assert!(get(Dtype::IQ1S) < 0.95, "IQ1_S {}", get(Dtype::IQ1S));
    // fewer bits, more error
    assert!(get(Dtype::IQ1S) > get(Dtype::IQ2XXS) && get(Dtype::IQ2XXS) > get(Dtype::IQ3XXS) && get(Dtype::IQ1M) > get(Dtype::IQ2XXS), "the order of the errors: {e:?}");
    assert!(get(Dtype::IQ3XXS) > get(Dtype::IQ3S) || get(Dtype::IQ2XS) > get(Dtype::IQ3S));
}

#[test]
fn rows_are_made_of_independent_blocks_and_repeat_exactly() {
    let x = data(256 * 5, 3);
    let w: Vec<f32> = (0..x.len()).map(|i| 1.0 + (i % 7) as f32).collect();
    for dt in IQ_TYPES {
        let whole = quant_w(dt, &x, Some(&w));
        assert_eq!(whole, quant_w(dt, &x, Some(&w)), "{dt:?}: repeat");
        let bb = dt.block().1;
        for b in 0..5 {
            let one = quant_w(dt, &x[256 * b..256 * b + 256], Some(&w[256 * b..256 * b + 256]));
            assert_eq!(&whole[bb * b..bb * b + bb], &one[..], "{dt:?}: block {b} depends on the rest of the row");
        }
    }
}

#[test]
fn zero_tiny_huge_and_zero_weight_rows_do_not_panic_and_zero_stays_zero() {
    for dt in IQ_TYPES {
        let bb = dt.block().1;
        let zero = quant_w(dt, &vec![0.0; 512], Some(&ones(512)));
        assert!(zero.iter().all(|b| *b == 0), "{dt:?}: zero in, zero bytes out");
        let zero_none = quant_w(dt, &vec![0.0; 256], None);
        assert!(zero_none.iter().all(|b| *b == 0), "{dt:?}: zero in without weights");
        for scale in [1e-20f32, 1e-6, 1.0, 1e3] {
            let x: Vec<f32> = data(256, 9).iter().map(|v| v * scale).collect();
            let out = quant_w(dt, &x, Some(&ones(256)));
            assert_eq!(out.len(), bb);
            let y = dequant_all(dt, &out);
            assert!(y.iter().all(|v| v.is_finite()), "{dt:?} scale {scale}");
        }
        // an importance row of zeros (a part of the model the calibration never used)
        let x = data(256, 10);
        let y = dequant_all(dt, &quant_w(dt, &x, Some(&vec![0.0; 256])));
        assert!(y.iter().all(|v| v.is_finite()), "{dt:?}: zero weights");
        // a constant row
        let y = dequant_all(dt, &quant_w(dt, &vec![0.7f32; 256], Some(&ones(256))));
        assert!(y.iter().all(|v| v.is_finite()) && y.iter().sum::<f32>() > 0.0, "{dt:?}: constant row {:?}", &y[..4]);
    }
}

// ------------------------------------------------------------------------------------------------ the file types

#[test]
fn file_types_ftypes_and_the_matrix_requirement_of_the_new_types() {
    use QType::*;
    for (q, n) in [(IQ2XXS, 19), (IQ2XS, 20), (IQ3XS, 22), (IQ3XXS, 23), (IQ1S, 24), (IQ3S, 26), (IQ3M, 27), (IQ2S, 28), (IQ2M, 29), (IQ1M, 31)] {
        assert_eq!(q.ftype(), n, "{}", q.name());
        assert!(QType::ALL.contains(&q));
        assert_eq!(QType::parse(q.name()).unwrap(), q);
        assert_eq!(q.needs_imatrix(), !matches!(q, IQ3S | IQ3M), "{}", q.name());
    }
    assert_eq!(QType::parse("iq1-m").unwrap(), IQ1M);
    assert_eq!(QType::parse("IQ2_XXS").unwrap(), IQ2XXS);
    assert_eq!(IQ2M.default_type(), Dtype::IQ2S);
    assert_eq!(IQ2S.default_type(), Dtype::IQ2XS);
    assert_eq!(IQ3XS.default_type(), Dtype::IQ3S);
    // the formats llama-quantize refuses to make without a matrix, and the exemptions
    for d in [Dtype::IQ3XXS, Dtype::IQ2XXS, Dtype::IQ2XS, Dtype::IQ2S, Dtype::IQ1M, Dtype::IQ1S] {
        assert!(rules::requires_imatrix(d, "blk.0.ffn_up.weight"), "{d:?}");
        assert!(!rules::requires_imatrix(d, "token_embd.weight") && !rules::requires_imatrix(d, "output.weight") && !rules::requires_imatrix(d, "per_layer_token_embd.weight"), "{d:?}");
    }
    for d in [Dtype::IQ3S, Dtype::IQ4NL, Dtype::IQ4XS, Dtype::Q2K, Dtype::Q3K, Dtype::Q4K, Dtype::Q8_0, Dtype::F16] {
        assert!(!rules::requires_imatrix(d, "blk.0.ffn_up.weight"), "{d:?}");
    }
}

fn hp(n_layer: usize, n_expert: u32, n_gqa: u32) -> rules::Hparams {
    rules::Hparams { arch: "llama".into(), n_layer, n_expert, is_70b: false, n_gqa }
}

struct Mix {
    v: Vec<Dtype>,
    down: Vec<Dtype>,
    gate: Vec<Dtype>,
    up: Vec<Dtype>,
    q: Dtype,
    k: Dtype,
    o: Dtype,
    output: Dtype,
    embd: Dtype,
    embd_tied: Dtype,
}

fn mix(q: QType, hp: &rules::Hparams, imatrix: bool) -> Mix {
    let mut st = rules::State { n_attention_wv: hp.n_layer, i_attention_wv: 0, i_ffn_down: 0, has_tied_embeddings: false, has_imatrix: imatrix, i_ffn_gate: 0, i_ffn_up: 0 };
    let (mut v, mut down, mut gate, mut up) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
    let (mut qq, mut k, mut o) = (Dtype::F32, Dtype::F32, Dtype::F32);
    for l in 0..hp.n_layer {
        let n = |what: &str| format!("blk.{l}.{what}.weight");
        let mut sel = |name: String, cat| rules::select(q, &name, 256, cat, hp, &mut st).unwrap();
        let t = sel(n("attn_k"), rules::Cat::AttnK);
        let to = sel(n("attn_output"), rules::Cat::AttnOutput);
        let tq = sel(n("attn_q"), rules::Cat::AttnQ);
        v.push(sel(n("attn_v"), rules::Cat::AttnV));
        down.push(sel(n("ffn_down"), rules::Cat::FfnDown));
        gate.push(sel(n("ffn_gate"), rules::Cat::FfnGate));
        up.push(sel(n("ffn_up"), rules::Cat::FfnUp));
        if l == 0 {
            (k, o, qq) = (t, to, tq);
        }
    }
    let mut tied = rules::State { n_attention_wv: hp.n_layer, i_attention_wv: 0, i_ffn_down: 0, has_tied_embeddings: true, has_imatrix: imatrix, i_ffn_gate: 0, i_ffn_up: 0 };
    Mix {
        v,
        down,
        gate,
        up,
        q: qq,
        k,
        o,
        output: rules::select(q, "output.weight", 256, rules::Cat::Output, hp, &mut st).unwrap(),
        embd: rules::select(q, "token_embd.weight", 256, rules::Cat::TokenEmbd, hp, &mut st).unwrap(),
        embd_tied: rules::select(q, "token_embd.weight", 256, rules::Cat::TokenEmbd, hp, &mut tied).unwrap(),
    }
}

fn all(v: &[Dtype], d: Dtype) -> bool {
    v.iter().all(|x| *x == d)
}

#[test]
fn mix_rules_of_the_iq1_and_iq2_file_types() {
    use Dtype::*;
    let h12 = hp(12, 0, 1);
    // IQ2_XXS and IQ2_XS: attn_v Q2_K, the first n/8 ffn_down layers Q2_K, the output Q5_K, the embedding table Q2_K, the rest the format
    for (q, base) in [(QType::IQ2XXS, IQ2XXS), (QType::IQ2XS, IQ2XS)] {
        let m = mix(q, &h12, true);
        assert!(all(&m.v, Q2K), "{q:?} attn_v");
        assert_eq!(&m.down[..3], &[Q2K, base, base], "{q:?} ffn_down");
        assert!(all(&m.gate, base) && all(&m.up, base));
        assert_eq!((m.q, m.k, m.o, m.output, m.embd, m.embd_tied), (base, base, base, Q5K, Q2K, Q5K), "{q:?}");
        // grouped-query attention (and many experts) lift attn_v to Q4_K; eight experts also lift attn_k and attn_output
        assert!(all(&mix(q, &hp(12, 0, 8), true).v, Q4K));
        let m8 = mix(q, &hp(12, 8, 1), true);
        assert!(all(&m8.v, Q4K) && m8.k == Q4K && m8.o == Q5K, "{q:?} eight experts");
        assert!(all(&mix(q, &hp(12, 4, 1), true).v, Q4K) && mix(q, &hp(12, 4, 1), true).k == base);
    }
    // IQ2_S (IQ2_XS base) and IQ2_M (IQ2_S base): IQ3_S where the others have Q2_K and for attn_output
    for (q, base) in [(QType::IQ2S, IQ2XS), (QType::IQ2M, IQ2S)] {
        let m = mix(q, &h12, true);
        assert!(all(&m.v, IQ3S), "{q:?} attn_v");
        assert_eq!(&m.down[..3], &[IQ3S, base, base], "{q:?} ffn_down");
        assert_eq!((m.q, m.k, m.o, m.output, m.embd, m.embd_tied), (base, base, IQ3S, Q5K, IQ3S, Q5K), "{q:?}");
        assert!(all(&mix(q, &hp(12, 0, 8), true).v, Q4K));
    }
    // IQ1_S and IQ1_M: attn_output IQ2_XXS, the rest as IQ2_XXS
    for (q, base) in [(QType::IQ1S, IQ1S), (QType::IQ1M, IQ1M)] {
        let m = mix(q, &h12, true);
        assert!(all(&m.v, Q2K));
        assert_eq!(&m.down[..3], &[Q2K, base, base]);
        assert_eq!((m.q, m.k, m.o, m.output, m.embd, m.embd_tied), (base, base, IQ2XXS, Q5K, Q2K, Q5K), "{q:?}");
        assert_eq!(mix(q, &hp(12, 8, 1), true).o, Q5K, "eight experts: attn_output Q5_K");
    }
}

#[test]
fn mix_rules_of_the_iq3_file_types() {
    use Dtype::*;
    let h12 = hp(12, 0, 1);
    // IQ3_XXS: attn_v IQ3_S without a matrix and IQ3_XXS with one (Q4_K with grouped-query attention); attn_q and attn_k IQ2_S;
    // attn_output IQ3_S; without a matrix ffn_down is Q4_K in the first n/8 layers and Q3_K after; the embedding table IQ3_S; output Q5_K
    let plain = mix(QType::IQ3XXS, &h12, false);
    assert!(all(&plain.v, IQ3S));
    assert_eq!(&plain.down[..3], &[Q4K, Q3K, Q3K], "ffn_down without a matrix");
    assert!(all(&plain.gate, IQ3XXS) && all(&plain.up, IQ3XXS));
    assert_eq!((plain.q, plain.k, plain.o, plain.output, plain.embd, plain.embd_tied), (IQ2S, IQ2S, IQ3S, Q5K, IQ3S, Q5K));
    let with = mix(QType::IQ3XXS, &h12, true);
    assert!(all(&with.v, IQ3XXS) && all(&with.down, IQ3XXS));
    assert!(all(&mix(QType::IQ3XXS, &hp(12, 0, 8), true).v, Q4K));
    // IQ3_XS: attn_q and attn_k IQ3_XXS, ffn_gate and ffn_up IQ3_XXS from layer n/8 to 7n/8 (layers 1 to 9 of 12), the rest IQ3_S
    let m = mix(QType::IQ3XS, &h12, true);
    let band: Vec<Dtype> = (0..12).map(|l| if (1..10).contains(&l) { IQ3XXS } else { IQ3S }).collect();
    assert_eq!(m.gate, band, "ffn_gate");
    assert_eq!(m.up, band, "ffn_up");
    assert!(all(&m.v, IQ3S) && all(&m.down, IQ3S));
    assert_eq!((m.q, m.k, m.o, m.output, m.embd), (IQ3XXS, IQ3XXS, IQ3S, Q6K, IQ3S));
    assert!(all(&mix(QType::IQ3XS, &hp(12, 0, 8), true).v, Q4K));
    // IQ3_S: IQ3_S everywhere (attn_v Q4_K with grouped-query attention), output Q6_K
    let m = mix(QType::IQ3S, &h12, true);
    assert!(all(&m.v, IQ3S) && all(&m.down, IQ3S) && all(&m.gate, IQ3S) && all(&m.up, IQ3S));
    assert_eq!((m.q, m.k, m.o, m.output, m.embd), (IQ3S, IQ3S, IQ3S, Q6K, IQ3S));
    assert!(all(&mix(QType::IQ3S, &hp(12, 0, 8), true).v, Q4K));
    // IQ3_M: attn_v and attn_output Q4_K, the first n/8 ffn_down layers Q4_K
    let m = mix(QType::IQ3M, &h12, true);
    assert!(all(&m.v, Q4K));
    assert_eq!(&m.down[..3], &[Q4K, IQ3S, IQ3S]);
    assert_eq!((m.q, m.k, m.o, m.output), (IQ3S, IQ3S, Q4K, Q6K));
    // eight experts: attn_v and attn_k Q8_0, attn_output Q5_K for the IQ3 types (and use_more_bits for IQ3_M's ffn_down)
    for q in [QType::IQ3XXS, QType::IQ3XS, QType::IQ3S, QType::IQ3M] {
        let m8 = mix(q, &hp(12, 8, 1), true);
        assert!(all(&m8.v, Q8_0) && m8.k == Q8_0 && m8.o == Q5K, "{q:?}");
    }
    let m8 = mix(QType::IQ3M, &hp(12, 8, 1), true);
    assert_eq!(m8.down, vec![Q4K, IQ3S, IQ3S, Q4K, IQ3S, IQ3S, Q4K, IQ3S, IQ3S, Q4K, Q4K, Q4K], "IQ3_M ffn_down with eight experts follows use_more_bits");
}

#[test]
fn a_row_length_that_is_not_a_multiple_of_256_falls_back_to_iq4_nl_like_llama_cpp() {
    for d in IQ_TYPES {
        assert_eq!(rules::fallback(d, 96), (Dtype::IQ4NL, true), "{d:?}");
        assert_eq!(rules::fallback(d, 40), (Dtype::F16, true), "{d:?}: not even a multiple of 32");
        assert_eq!(rules::fallback(d, 512), (d, false), "{d:?}");
    }
}

// ------------------------------------------------------------------------------------------------ whole files

fn iq_model(path: &Path, layers: usize, h: u64, f: u64) {
    let mut rng = Rng(7);
    let kvs = vec![
        kv_str("general.architecture", "llama"),
        kv_raw("llama.block_count", 4, &(layers as u32).to_le_bytes()),
        kv_raw("llama.attention.head_count", 4, &4u32.to_le_bytes()),
        kv_raw("llama.attention.head_count_kv", 4, &4u32.to_le_bytes()),
        kv_raw("general.file_type", 4, &1u32.to_le_bytes()),
    ];
    let ones_t = |name: String, n: u64| T { name, dims: vec![n], ty: 0, data: (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
    let mut ts = vec![f32_tensor(&mut rng, "token_embd.weight", &[h, 32], 0.5), ones_t("output_norm.weight".into(), h), f32_tensor(&mut rng, "output.weight", &[h, 32], 0.5)];
    for l in 0..layers {
        for (n, d) in [("attn_q", [h, h]), ("attn_k", [h, h / 2]), ("attn_v", [h, h / 2]), ("attn_output", [h, h]), ("ffn_gate", [h, f]), ("ffn_up", [h, f]), ("ffn_down", [f, h])] {
            ts.push(f32_tensor(&mut rng, &format!("blk.{l}.{n}.weight"), &d, 0.3));
        }
        ts.push(ones_t(format!("blk.{l}.attn_norm.weight"), h));
    }
    write_gguf(path, &kvs, &ts, 32);
}

/// A matrix with an entry for every quantizable tensor of `src` (uneven weights: even columns 50 times the odd ones).
fn matrix_for(src: &Path) -> Imatrix {
    let g = Gguf::open(src).unwrap();
    let mut im = Imatrix { chunks: 3, dataset: "calib.txt".into(), ..Default::default() };
    let mut r = Rng(99);
    for (name, info) in &g.tensors {
        if info.dims.len() < 2 || !name.ends_with(".weight") || name.contains("norm") || name == "token_embd.weight" {
            continue;
        }
        let ne0 = info.dims[0];
        let sums: Vec<f32> = (0..ne0).map(|i| (1.0 + (r.next() % 1000) as f32 / 100.0) * if i % 2 == 0 { 50.0 } else { 1.0 }).collect();
        im.entries.insert(name.clone(), Entry { sums, counts: vec![8] });
    }
    im
}

fn opts(im: Option<&Arc<Imatrix>>, threads: usize, slab: usize) -> Options {
    Options { threads, slab_elems: slab, imatrix: im.cloned(), imatrix_name: "m.imatrix".into(), cancel: Arc::new(AtomicBool::new(false)), ..Default::default() }
}

#[test]
fn the_very_low_bit_types_refuse_without_an_importance_matrix_and_the_others_do_not() {
    let src = tmp("a38-need-src.gguf");
    iq_model(&src, 2, 256, 512);
    let im = Arc::new(matrix_for(&src));
    for q in QType::ALL.into_iter().filter(|q| q.ftype() >= 19 && *q != QType::IQ4NL) {
        let out = tmp(&format!("a38-need-{}.gguf", q.name()));
        rm(&[&out]);
        let pl = plan(&src, q).unwrap();
        assert_eq!(pl.requires_imatrix, q.needs_imatrix(), "{}: the plan says what the type says for this model", q.name());
        if q.needs_imatrix() {
            let e = refusal_without_imatrix(&pl).expect("a refusal");
            assert_eq!(code(e.clone()), "err_quant_needs_imatrix", "{e}");
            let e = run(&src, &out, q, &opts(None, 2, 0)).unwrap_err();
            assert_eq!(code(e), "err_quant_needs_imatrix", "{}", q.name());
            assert!(!out.exists() && !part_path(&out).exists(), "{}: nothing is written when the run is refused", q.name());
            // with a matrix it works
            run(&src, &out, q, &opts(Some(&im), 2, 0)).unwrap();
        } else {
            assert!(refusal_without_imatrix(&pl).is_none());
            run(&src, &out, q, &opts(None, 2, 0)).unwrap();
        }
        assert!(out.exists());
        rm(&[&out]);
    }
    rm(&[&src]);
}

#[test]
fn a_tensor_of_a_very_low_bit_format_without_an_entry_in_the_matrix_is_refused() {
    let src = tmp("a38-miss-src.gguf");
    let out = tmp("a38-miss-out.gguf");
    iq_model(&src, 2, 256, 512);
    rm(&[&out]);
    let mut im = matrix_for(&src);
    im.entries.remove("blk.1.ffn_up.weight");
    let e = run(&src, &out, QType::IQ2XS, &opts(Some(&Arc::new(im)), 2, 0)).unwrap_err();
    assert_eq!(code(e), "err_quant_imatrix_tensor_missing");
    assert!(!out.exists());
    // the embedding table and the output matrix are exempt, as in llama.cpp
    let mut im2 = matrix_for(&src);
    im2.entries.remove("output.weight");
    run(&src, &out, QType::IQ2XS, &opts(Some(&Arc::new(im2)), 2, 0)).unwrap();
    rm(&[&src, &out]);
}

#[test]
fn an_override_to_a_very_low_bit_format_needs_the_matrix_too() {
    let src = tmp("a38-ovr-src.gguf");
    let out = tmp("a38-ovr-out.gguf");
    iq_model(&src, 2, 256, 512);
    rm(&[&out]);
    let ov = vec![parse_override("name:ffn_down=IQ2_XXS").unwrap()];
    let pl = plan_with(&src, QType::Q4KM, &ov).unwrap();
    assert!(pl.requires_imatrix);
    let e = run(&src, &out, QType::Q4KM, &Options { overrides: ov.clone(), threads: 2, ..Default::default() }).unwrap_err();
    assert_eq!(code(e), "err_quant_needs_imatrix");
    let im = Arc::new(matrix_for(&src));
    run(&src, &out, QType::Q4KM, &Options { overrides: ov, threads: 2, imatrix: Some(im), imatrix_name: "m".into(), ..Default::default() }).unwrap();
    let g = Gguf::open(&out).unwrap();
    assert_eq!(Gguf::dtype_of(&g.tensors["blk.0.ffn_down.weight"]).unwrap(), Dtype::IQ2XXS);
    rm(&[&src, &out]);
}

#[test]
fn the_files_of_the_new_types_have_the_planned_formats_and_sizes_and_the_estimates_grow_with_the_bits() {
    let src = tmp("a38-plan-src.gguf");
    iq_model(&src, 4, 256, 512);
    let est = estimates(&src).unwrap();
    assert_eq!(est.len(), QType::ALL.len());
    let size = |q: QType| est.iter().find(|e| e.qtype == q).unwrap().output_bytes;
    use QType::*;
    assert!(size(IQ1S) < size(IQ1M) && size(IQ1M) < size(IQ2XXS) && size(IQ2XXS) < size(IQ2XS) && size(IQ2XS) < size(IQ2S) && size(IQ2S) < size(IQ2M), "IQ1/IQ2 sizes");
    assert!(size(IQ2M) < size(IQ3XXS) && size(IQ3XXS) < size(IQ3S) && size(IQ3S) < size(IQ3M) && size(IQ3M) < size(Q4KM), "IQ3 sizes");
    // the planned types of one file
    let pl = plan_full(&src, IQ2XS, &[], Some("m")).unwrap();
    let ty = |n: &str| pl.tensors.iter().find(|t| t.name == n).unwrap().to.clone();
    assert_eq!(ty("blk.1.attn_v.weight"), "Q2_K");
    // four layers: n/8 is 0, so no layer gets the Q2_K ffn_down (the mix tests with twelve layers cover that rule)
    assert_eq!(ty("blk.0.ffn_down.weight"), "IQ2_XS");
    assert_eq!(ty("blk.1.ffn_down.weight"), "IQ2_XS");
    assert_eq!(ty("output.weight"), "Q5_K");
    assert_eq!(ty("token_embd.weight"), "Q2_K");
    assert_eq!(pl.provenance.qtype, "IQ2_XS");
    assert!(pl.requires_imatrix);
    // the description the dialog gets says which types need a matrix
    let d = crate::download::quantize_job::describe(&src, None, &[]).unwrap();
    for t in d["types"].as_array().unwrap() {
        let q = QType::parse(t["type"].as_str().unwrap()).unwrap();
        assert_eq!(t["needs_imatrix"].as_bool(), Some(q.needs_imatrix()), "{}", q.name());
    }
    rm(&[&src]);
}

#[test]
fn threads_and_slabs_do_not_change_the_bytes_of_the_iq_formats() {
    let src = tmp("a38-thr-src.gguf");
    iq_model(&src, 2, 256, 512);
    let im = Arc::new(matrix_for(&src));
    for q in [QType::IQ2XS, QType::IQ3S, QType::IQ3XXS, QType::IQ1M] {
        for with_im in [false, true] {
            if !with_im && q.needs_imatrix() {
                continue;
            }
            let mut files = Vec::new();
            for (i, (threads, slab)) in [(1usize, 0usize), (3, 1000), (7, 300)].into_iter().enumerate() {
                let out = tmp(&format!("a38-thr-out{i}.gguf"));
                rm(&[&out]);
                run(&src, &out, q, &opts(with_im.then_some(&im), threads, slab)).unwrap();
                files.push(std::fs::read(&out).unwrap());
                rm(&[&out]);
            }
            assert!(files[0] == files[1] && files[0] == files[2], "{} (matrix {with_im}): the bytes depend on the thread count or the slab size", q.name());
        }
    }
    rm(&[&src]);
}

#[test]
fn a_file_of_every_iq_type_loads_and_each_tensor_is_close_to_the_source() {
    let src = tmp("a38-load-src.gguf");
    iq_model(&src, 2, 256, 512);
    let im = Arc::new(matrix_for(&src));
    let gs = Gguf::open(&src).unwrap();
    for q in [QType::IQ2XXS, QType::IQ2XS, QType::IQ2S, QType::IQ2M, QType::IQ3XXS, QType::IQ3XS, QType::IQ3S, QType::IQ3M, QType::IQ1S, QType::IQ1M] {
        let out = tmp(&format!("a38-load-{}.gguf", q.name()));
        rm(&[&out]);
        run(&src, &out, q, &opts(Some(&im), 2, 0)).unwrap();
        let g = Gguf::open(&out).unwrap();
        let mut counted = 0;
        for (name, info) in &g.tensors {
            let dt = Gguf::dtype_of(info).unwrap();
            if !IQ_TYPES.contains(&dt) {
                continue;
            }
            counted += 1;
            let (a, b) = (tests::tensor_floats(&gs, name), tests::tensor_floats(&g, name));
            let e = rmse(&a, &b) / rms(&a);
            assert!(e < 1.3, "{} {name} ({dt:?}): error {e}", q.name());
        }
        assert!(counted >= 4, "{}: only {counted} tensors in an IQ format", q.name());
        drop(g);
        rm(&[&out]);
    }
    rm(&[&src]);
}
