//! Tiled inference for the upscaler: the planner (which tiles cover the picture), the blend weights (linear ramps over the overlaps) and the
//! stitcher (accumulates the weighted tiles and divides by the weight sum, so no seam shows). Pure code, exact tests in `tiling_tests.rs`.

use super::{pixels::to_u8, plant};

/// The start of every tile along one axis of `n` pixels for tiles of `tile` pixels that overlap by `overlap` (input pixels).
/// The tiles cover `[0, n)` exactly: the last one is moved back so that it ends at `n` (its overlap with the one before is larger).
/// `tile` larger than `n` gives one tile at 0 (the caller makes the tile no larger than the axis, or pads it).
pub fn plan_axis(n: usize, tile: usize, overlap: usize) -> Result<Vec<usize>, String> {
    if n == 0 || tile == 0 {
        return Err("an empty picture or tile".to_string());
    }
    if overlap >= tile {
        return Err("the overlap must be smaller than the tile".to_string());
    }
    if n <= tile {
        return Ok(vec![0]);
    }
    let stride = tile - overlap;
    let mut v = vec![0usize];
    // the last tile ends exactly at n; a planted off-by-one stops one pixel early
    let end = if plant(7) { n - 1 } else { n };
    loop {
        let last = *v.last().unwrap_or(&0);
        if last + tile >= end {
            break;
        }
        v.push((last + stride).min(n - tile));
    }
    Ok(v)
}

/// The tiles of a whole picture: the starts along x and y and the size of a tile (`tw * th`, input pixels).
#[derive(Clone, Debug, PartialEq)]
pub struct Plan {
    pub w: usize,
    pub h: usize,
    pub tw: usize,
    pub th: usize,
    pub xs: Vec<usize>,
    pub ys: Vec<usize>,
    pub scale: usize,
}

impl Plan {
    /// `tile`: the wanted tile side; `fixed`: a network that takes one size only (the tile is that size, padded by the caller where the
    /// picture is smaller). Without `fixed` a tile is never larger than the picture.
    pub fn new(w: usize, h: usize, tile: usize, overlap: usize, scale: usize, fixed: Option<(usize, usize)>) -> Result<Plan, String> {
        let (tw, th) = fixed.unwrap_or((tile.min(w), tile.min(h)));
        let ov = |t: usize| overlap.min(t.saturating_sub(1) / 2);
        let xs = plan_axis(w, tw, ov(tw))?;
        let ys = plan_axis(h, th, ov(th))?;
        Ok(Plan { w, h, tw, th, xs, ys, scale })
    }

    pub fn count(&self) -> usize {
        self.xs.len() * self.ys.len()
    }

    /// The weights along x of tile column `kx` (`tw * scale` values), along y of tile row `ky` (`th * scale`).
    pub fn weights_x(&self, kx: usize) -> Vec<f32> {
        axis_window(&self.xs, kx, self.tw, self.scale)
    }

    pub fn weights_y(&self, ky: usize) -> Vec<f32> {
        axis_window(&self.ys, ky, self.th, self.scale)
    }
}

/// The weight of each output pixel of tile `k` along one axis. Tile `k` overlaps tile `k - 1` over `L` output pixels and tile `k + 1` over
/// `R`: the weight rises linearly over the `L` pixels at its start and falls over the `R` pixels at its end (so that two neighbours' weights
/// add up to 1 at every pixel of their overlap), and it is 1 elsewhere. No ramp at the border of the picture.
pub fn axis_window(starts: &[usize], k: usize, tile: usize, scale: usize) -> Vec<f32> {
    let t = tile * scale;
    let left = if k > 0 { (starts[k - 1] + tile).saturating_sub(starts[k]) * scale } else { 0 };
    let right = if k + 1 < starts.len() { (starts[k] + tile).saturating_sub(starts[k + 1]) * scale } else { 0 };
    (0..t)
        .map(|i| {
            let mut w = 1.0f32;
            if left > 0 {
                // the pixel i of this tile is the pixel i of the overlap: it weighs (i + 0.5) / left
                let up = if plant(5) { i as f32 / left as f32 } else { (i as f32 + 0.5) / left as f32 }; // planted: zero at the edge
                w = w.min(up);
            }
            if right > 0 {
                let down = (t - i) as f32 - 0.5;
                w = w.min(down / right as f32);
            }
            w.clamp(0.0, 1.0)
        })
        .collect()
}

/// Accumulates weighted tiles into the output picture and divides by the weight sum at the end.
pub struct Stitcher {
    pub ow: usize,
    pub oh: usize,
    /// interleaved RGB, 0..1, weighted sums
    acc: Vec<f32>,
    wsum: Vec<f32>,
}

impl Stitcher {
    pub fn new(ow: usize, oh: usize) -> Stitcher {
        Stitcher { ow, oh, acc: vec![0.0; ow * oh * 3], wsum: vec![0.0; ow * oh] }
    }

    /// Adds a tile: `tile_out` is `3 * toh * tow` floats (CHW), placed with its top-left corner at `(ox0, oy0)` of the output; only the
    /// first `valid_w * valid_h` pixels count (a tile larger than the picture is cropped); `wx` and `wy` are the axis weights.
    #[allow(clippy::too_many_arguments)]
    pub fn add(&mut self, ox0: usize, oy0: usize, tile_out: &[f32], tow: usize, toh: usize, valid_w: usize, valid_h: usize, wx: &[f32], wy: &[f32]) -> Result<(), String> {
        if tile_out.len() != 3 * tow * toh || wx.len() < valid_w || wy.len() < valid_h {
            return Err("a tile of the network has the wrong size".to_string());
        }
        if ox0 + valid_w > self.ow || oy0 + valid_h > self.oh || valid_w > tow || valid_h > toh {
            return Err("a tile falls outside the picture".to_string());
        }
        for y in 0..valid_h {
            for x in 0..valid_w {
                let w = wx[x] * wy[y];
                let at = (oy0 + y) * self.ow + ox0 + x;
                self.wsum[at] += w;
                for c in 0..3 {
                    self.acc[at * 3 + c] += w * tile_out[(c * toh + y) * tow + x];
                }
            }
        }
        Ok(())
    }

    /// The smallest weight sum over the picture (0 = a pixel no tile reached).
    pub fn min_weight(&self) -> f32 {
        self.wsum.iter().copied().fold(f32::INFINITY, f32::min)
    }

    /// Interleaved RGB bytes: the weighted mean of the tiles at every pixel.
    pub fn finish(self) -> Result<Vec<u8>, String> {
        if self.min_weight() <= 0.0 {
            return Err("some pixels were not reached by any tile".to_string());
        }
        let mut out = Vec::with_capacity(self.ow * self.oh * 3);
        for (px, &w) in self.acc.chunks_exact(3).zip(&self.wsum) {
            let d = if plant(6) { 1.0 } else { w }; // planted: not normalised, the overlaps come out too bright
            out.extend(px.iter().map(|&v| to_u8(v / d)));
        }
        Ok(out)
    }
}
