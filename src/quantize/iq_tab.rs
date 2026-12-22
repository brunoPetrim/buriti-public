//! The lattice tables of the IQ quantizers: the grid points, the map from a pattern of levels to its grid point and the
//! neighbour lists of the patterns that are not on the grid. Ports of `iq2xs_init_impl` and `iq3xs_init_impl` of ggml/src/ggml-quants.c
//! (llama.cpp tag b13526, MIT licence, (c) 2023-2026 The ggml authors; see THIRD-PARTY-NOTICES.txt).
//!
//! The C code builds a table once per process (`iq2_data`, `iq3_data`) and sorts, for every pattern off the grid, the distances to all
//! grid points with `qsort` on the pair (distance, index): the key is total (no two pairs are equal), so the order is the same on every
//! libc and the neighbour lists below are exactly the ones of `llama-quantize`. Here the sort is replaced by a histogram of the (small,
//! integer) squared distances: the neighbours are the grid points whose distance is one of the `nwant` smallest distinct distances,
//! ordered by (distance, index), which is what the C loop collects. The tables are built once per process (`OnceLock`), by every
//! CPU thread (the work per pattern is independent and the result is placed by pattern number, so the thread count changes nothing).

use std::sync::OnceLock;

use super::{iq_grids::*, iq_plant::a38_iqq_plant};

/// One lattice: `grid` holds `dim` signed values (`2*level+1`) per point; `map[pattern]` is the index of the grid point when the
/// pattern is on the grid, and `-(offset + 1)` into `neigh` when it is not (`neigh[offset]` is the count, then that many indexes).
pub(super) struct IqTab {
    pub dim: usize,
    /// bits per element of a pattern (read by the tests)
    #[cfg_attr(not(test), allow(dead_code))]
    pub bits: u32,
    pub grid: Vec<i8>,
    pub map: Vec<i32>,
    pub neigh: Vec<u16>,
}

impl IqTab {
    /// The values of grid point `k`.
    #[inline(always)]
    pub fn point(&self, k: usize) -> &[i8] {
        &self.grid[k * self.dim..(k + 1) * self.dim]
    }

    /// The index of the grid point of `pattern`, or a negative number when it is off the grid. A pattern outside the table (only
    /// possible for levels the encoders never produce) counts as off the grid with no neighbours (`None` from `neighbours`).
    #[inline(always)]
    pub fn on_grid(&self, pattern: usize) -> i32 {
        self.map.get(pattern).copied().unwrap_or(i32::MIN)
    }

    /// The neighbours of an off-grid pattern, best-first by (distance, index) as in the C table.
    pub fn neighbours(&self, pattern: usize) -> Option<&[u16]> {
        let m = *self.map.get(pattern)?;
        if m >= 0 {
            return None;
        }
        let off = (-(m + 1)) as usize;
        let n = *self.neigh.get(off)? as usize;
        self.neigh.get(off + 1..off + 1 + n)
    }
}

/// Packs `levels` (values below `1 << bits`) into the pattern number the maps use: element `i` at bit `bits * i`.
#[inline(always)]
pub(super) fn pattern(levels: &[u8], bits: u32) -> usize {
    let mut u = 0usize;
    for (i, &l) in levels.iter().enumerate() {
        u |= (l as usize) << (bits as usize * i);
    }
    u
}

/// ggml's `iq2_find_best_neighbour` and `iq3_find_best_neighbour` (the exact search; the cached variant of b13526 returns the same
/// winner or falls back to this one): the neighbour with the smallest weighted squared error at `scale`, the first one winning a
/// tie. Writes the levels of the winner to `l` and returns its grid index. `weight` here is the `waux` of the C code.
/// A list without a finite candidate (the C code aborts there) takes its first entry.
pub(super) fn best_neighbour(tab: &IqTab, nb: &[u16], xval: &[f32], weight: &[f32], scale: f32, l: &mut [u8]) -> usize {
    let mut best_d2 = f32::MAX;
    let mut grid_index: i64 = -1;
    for &j in nb {
        let pg = tab.point(j as usize);
        let mut d2 = 0f32;
        for i in 0..tab.dim {
            let q = pg[i] as f32;
            let diff = scale * q - xval[i];
            d2 += weight[i] * diff * diff;
        }
        // a tie goes to the first candidate (planted 5: to the last)
        if d2 < best_d2 || (a38_iqq_plant(5) && d2 <= best_d2) {
            best_d2 = d2;
            grid_index = j as i64;
        }
    }
    if grid_index < 0 {
        grid_index = nb.first().copied().unwrap_or(0) as i64;
    }
    let pg = tab.point(grid_index as usize);
    for i in 0..tab.dim {
        l[i] = ((pg[i] - 1) / 2) as u8;
    }
    grid_index as usize
}

/// Builds one table. `kgrid`: the packed grid; `bits`: bits per element of a pattern (2 or 3); `dim`: elements per point;
/// `kmap_size`: number of patterns; `nwant`: how many distinct distances the neighbour list reaches.
fn build(kgrid: &[u16], bits: u32, dim: usize, kmap_size: usize, nwant: usize) -> IqTab {
    let mask = (1u32 << bits) - 1;
    let grid_size = kgrid.len();
    let mut grid = vec![0i8; grid_size * dim];
    for (k, &packed) in kgrid.iter().enumerate() {
        for i in 0..dim {
            let l = (packed as u32 >> (bits as usize * i)) & mask;
            grid[k * dim + i] = (2 * l + 1) as i8;
        }
    }
    let mut map = vec![-1i32; kmap_size];
    for k in 0..grid_size {
        let mut index = 0usize;
        for i in 0..dim {
            let q = ((grid[k * dim + i] - 1) / 2) as usize;
            index |= q << (bits as usize * i);
        }
        map[index] = k as i32;
    }
    let off_grid: Vec<usize> = (0..kmap_size).filter(|&i| map[i] < 0).collect();
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 16).min(off_grid.len().max(1));
    let per = off_grid.len().div_ceil(threads).max(1);
    let grid_ref = &grid;
    let lists: Vec<Vec<Vec<u16>>> = std::thread::scope(|s| {
        let handles: Vec<_> = off_grid
            .chunks(per)
            .map(|chunk| {
                s.spawn(move || {
                    let mut out = Vec::with_capacity(chunk.len());
                    let mut d2s = vec![0u16; grid_size];
                    let mut hist = vec![0u32; 1024];
                    let mut pos = vec![0i32; dim];
                    for &i in chunk {
                        for (k, p) in pos.iter_mut().enumerate() {
                            *p = 2 * (((i >> (bits as usize * k)) & mask as usize) as i32) + 1;
                        }
                        hist.iter_mut().for_each(|h| *h = 0);
                        for j in 0..grid_size {
                            let pg = &grid_ref[j * dim..(j + 1) * dim];
                            let mut d2 = 0i32;
                            for k in 0..dim {
                                let d = pg[k] as i32 - pos[k];
                                d2 += d * d;
                            }
                            d2s[j] = d2 as u16;
                            hist[d2 as usize] += 1;
                        }
                        // the distance of the nwant-th distinct level (or the largest one when there are fewer levels)
                        let (mut have, mut limit) = (0usize, 0usize);
                        for (d, &c) in hist.iter().enumerate() {
                            if c > 0 {
                                have += 1;
                                limit = d;
                                if have == nwant + a38_iqq_plant(19) as usize {
                                    break;
                                }
                            }
                        }
                        let mut list: Vec<(u16, u16)> = (0..grid_size).filter(|&j| (d2s[j] as usize) <= limit).map(|j| (d2s[j], j as u16)).collect();
                        if a38_iqq_plant(20) {
                            list.sort_unstable_by(|a, b| a.0.cmp(&b.0).then(b.1.cmp(&a.1)));
                        } else {
                            list.sort_unstable();
                        }
                        out.push(list.into_iter().map(|(_, j)| j).collect::<Vec<u16>>());
                    }
                    out
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().expect("neighbour table thread")).collect()
    });
    let total: usize = lists.iter().flatten().map(|l| l.len() + 1).sum();
    let mut neigh = Vec::with_capacity(total);
    let mut it = off_grid.iter();
    for list in lists.iter().flatten() {
        let i = *it.next().expect("one list per off-grid pattern");
        map[i] = -(neigh.len() as i32 + 1);
        neigh.push(list.len() as u16);
        neigh.extend_from_slice(list);
    }
    IqTab { dim, bits, grid, map, neigh }
}

static IQ2XXS: OnceLock<IqTab> = OnceLock::new();
static IQ2XS: OnceLock<IqTab> = OnceLock::new();
static IQ1: OnceLock<IqTab> = OnceLock::new();
static IQ2S: OnceLock<IqTab> = OnceLock::new();
static IQ3XXS: OnceLock<IqTab> = OnceLock::new();
static IQ3S: OnceLock<IqTab> = OnceLock::new();

/// The table of IQ2_XXS (256 points, two distance levels).
pub(super) fn iq2_xxs() -> &'static IqTab {
    IQ2XXS.get_or_init(|| build(&KGRID_2BIT_256, 2, 8, 43692, 2))
}
/// The table of IQ2_XS (512 points, two distance levels).
pub(super) fn iq2_xs() -> &'static IqTab {
    IQ2XS.get_or_init(|| build(&KGRID_2BIT_512, 2, 8, 43692, 2))
}
/// The table of IQ1_S and IQ1_M (2048 points, three distance levels).
pub(super) fn iq1() -> &'static IqTab {
    IQ1.get_or_init(|| build(&KGRID_1BIT_2048, 2, 8, 43692, 3))
}
/// The table of IQ2_S (1024 points, one distance level).
pub(super) fn iq2_s() -> &'static IqTab {
    IQ2S.get_or_init(|| build(&KGRID_2BIT_1024, 2, 8, 43692, 1))
}
/// The table of IQ3_XXS (256 points of 4 elements, two distance levels).
pub(super) fn iq3_xxs() -> &'static IqTab {
    IQ3XXS.get_or_init(|| build(&KGRID3_256, 3, 4, 4096, 2))
}
/// The table of IQ3_S (512 points of 4 elements, three distance levels).
pub(super) fn iq3_s() -> &'static IqTab {
    IQ3S.get_or_init(|| build(&KGRID3_512, 3, 4, 4096, 3))
}

/// Every table with the name of its format: the tests walk them.
#[cfg(test)]
pub(super) fn all_tables() -> Vec<(&'static str, &'static IqTab)> {
    vec![("IQ2_XXS", iq2_xxs()), ("IQ2_XS", iq2_xs()), ("IQ1", iq1()), ("IQ2_S", iq2_s()), ("IQ3_XXS", iq3_xxs()), ("IQ3_S", iq3_s())]
}
