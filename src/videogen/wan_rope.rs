//! 3D rotary position embedding of the Wan video transformer, exactly as upstream (`wan/modules/model.py`, read on 2026-12-18).
//!
//! * `rope_params(1024, dim)`: for an axis of `dim` real dimensions, pair `j` has the frequency `1 / theta^(2j/dim)` (theta
//!   10000) and the angle `position * frequency`; the position is the grid index (starting at 0), computed in float64.
//! * The head dimension `d` is split in three axes: `d - 4*(d/6)`, `2*(d/6)`, `2*(d/6)` real dimensions for frame, height and
//!   width (head dim 128: 44, 42, 42, that is 22, 21, 21 complex pairs). The pairs of the three axes are laid one after the
//!   other in the head, and the pairing is INTERLEAVED (elements `2p` and `2p+1` are the real and imaginary part).
//! * Only q and k are rotated (after the RMS norm), the same rotation for every head. The multiplication is done in float64
//!   and rounded to f32 (upstream rounds to float32 at the end).

use rayon::prelude::*;

use super::wan_weights::plant;

pub const ROPE_THETA: f64 = 10000.0;

/// Real dimensions of the (frame, height, width) axes inside one head of `d` dimensions.
pub fn axis_dims(d: usize) -> [usize; 3] {
    let d6 = d / 6;
    if plant(2) {
        return [2 * d6, d - 4 * d6, 2 * d6];
    }
    [d - 4 * d6, 2 * d6, 2 * d6]
}

pub struct Rope {
    head_dim: usize,
    grid: [usize; 3],
    pairs: [usize; 3],
    /// per axis: `[position][pair] -> (cos, sin)` flattened
    tab: [Vec<(f64, f64)>; 3],
}

impl Rope {
    /// `grid` = (frames, height, width) in tokens. The head dimension must be even and at least 6.
    pub fn new(head_dim: usize, grid: [usize; 3]) -> Result<Rope, String> {
        if head_dim < 6 || head_dim % 2 != 0 {
            return Err(format!("RoPE: head dimension {head_dim} must be even and at least 6"));
        }
        let da = axis_dims(head_dim);
        let mut pairs = [0usize; 3];
        let mut tab: [Vec<(f64, f64)>; 3] = [Vec::new(), Vec::new(), Vec::new()];
        for a in 0..3 {
            pairs[a] = da[a] / 2;
            let mut v = Vec::with_capacity(grid[a] * pairs[a]);
            for pos in 0..grid[a] {
                for j in 0..pairs[a] {
                    let freq = 1.0 / ROPE_THETA.powf((2 * j) as f64 / da[a] as f64);
                    let ang = pos as f64 * freq;
                    v.push((ang.cos(), ang.sin()));
                }
            }
            tab[a] = v;
        }
        Ok(Rope { head_dim, grid, pairs, tab })
    }

    pub fn pairs(&self) -> [usize; 3] {
        self.pairs
    }

    /// The (cos, sin) used for `pair` of `axis` at `pos` (tests).
    pub fn angle(&self, axis: usize, pos: usize, pair: usize) -> (f64, f64) {
        self.tab[axis][pos * self.pairs[axis] + pair]
    }

    /// Rotates `x [tokens, heads*head_dim]` in place; token `t` is grid position (f, h, w) with `t = (f*H + h)*W + w`.
    pub fn apply(&self, x: &mut [f32], heads: usize) -> Result<(), String> {
        let d = self.head_dim;
        let dim = heads * d;
        let [gf, gh, gw] = self.grid;
        let n = gf * gh * gw;
        if dim == 0 || x.len() != n * dim {
            return Err(format!("RoPE: {} values do not fill {n} tokens x {dim}", x.len()));
        }
        let half_split = plant(9);
        x.par_chunks_mut(dim).enumerate().for_each(|(t, row)| {
            let pos = [t / (gh * gw), (t / gw) % gh, t % gw];
            for hd in 0..heads {
                let base = hd * d;
                let mut p = 0usize;
                for a in 0..3 {
                    for j in 0..self.pairs[a] {
                        let (c, s) = self.tab[a][pos[a] * self.pairs[a] + j];
                        let (i0, i1) = if half_split { (base + p, base + p + d / 2) } else { (base + 2 * p, base + 2 * p + 1) };
                        let (x0, x1) = (row[i0] as f64, row[i1] as f64);
                        row[i0] = (x0 * c - x1 * s) as f32;
                        row[i1] = (x0 * s + x1 * c) as f32;
                        p += 1;
                    }
                }
            }
        });
        Ok(())
    }
}
