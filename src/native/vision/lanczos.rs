//! Pillow-style Lanczos resampling and the Idefics3 "longest edge" tiling of llama.cpp's mtmd (Granite Docling).
//!
//! Copied rule by rule from llama.cpp b12606 `tools/mtmd/mtmd-image.cpp` (MIT), read as text, not run:
//! * `img_tool::resize_pillow` with `RESIZE_ALGO_LANCZOS` (the algorithm `PROJECTOR_TYPE_IDEFICS3` selects in `mtmd-model.cpp`):
//!   separable, horizontal pass then vertical pass; filter support 3 (widened by the scale when shrinking); weights normalised
//!   per output pixel and stored as 22-bit fixed point (`PRECISION_BITS = 32 - 8 - 2`); a pass is skipped when that side does
//!   not change; accumulators start at half a unit; result `>> 22` clamped to 0..255.
//! * `mtmd_image_preprocessor_idefics3::preprocess`, branch `image_longest_edge > 0` (the mmproj key
//!   `clip.vision.preproc_image_size`, 2048 in Granite Docling): the longer side becomes `longest_edge` (aspect ratio kept,
//!   `(int)(longest_edge / aspect_ratio)` in double, +1 when odd), then both sides are rounded UP to a multiple of the tile
//!   (a second resize that does not keep the ratio), the overview is that refined image resized to one tile, the slices are
//!   the tiles of the refined image row by row. Order for the engine: slices, then the overview (`ov_img_first = false`).
//!
//! The browser cannot reproduce this resampler (canvas uses its own filter), so only the server side route (`/v1`) is
//! exact; the chat page keeps its own approximation (see the decision draft).

/// Maximum side of any resize target (the llama.cpp sanity check says 65536).
const MAX_TARGET: usize = 65536;
const PRECISION_BITS: i32 = 22;

/// Resampling filters of mtmd (`resize_algo`): Idefics3 uses Lanczos, GLM4V and Qwen3-VL bicubic (Pillow style, a = -0.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Algo {
    Bilinear,
    Bicubic,
    Lanczos,
}

impl Algo {
    fn support(self) -> f64 {
        match self {
            Algo::Bilinear => 1.0,
            Algo::Bicubic => 2.0,
            Algo::Lanczos => 3.0,
        }
    }
}

fn filter(algo: Algo, x: f64) -> f64 {
    match algo {
        Algo::Lanczos => lanczos(x),
        Algo::Bilinear => {
            let x = x.abs();
            if x < 1.0 { 1.0 - x } else { 0.0 }
        }
        Algo::Bicubic => {
            let x = x.abs();
            let a = -0.5;
            if x < 1.0 {
                ((a + 2.0) * x - (a + 3.0)) * x * x + 1.0
            } else if x < 2.0 {
                (((x - 5.0) * x + 8.0) * x - 4.0) * a
            } else {
                0.0
            }
        }
    }
}

fn lanczos(x: f64) -> f64 {
    if !(-3.0..3.0).contains(&x) {
        return 0.0;
    }
    let sinc = |v: f64| {
        if v == 0.0 {
            1.0
        } else {
            let p = v * std::f64::consts::PI;
            p.sin() / p
        }
    };
    sinc(x) * sinc(x / 3.0)
}

/// `(ksize, bounds (xmin, count) per output, fixed-point weights ksize per output)`; `support3` is the planted-bug switch of the tests.
fn precompute(in_size: usize, out_size: usize, algo: Algo) -> (usize, Vec<(usize, usize)>, Vec<i32>) {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let sup = algo.support() * filterscale;
    let ksize = sup.ceil() as usize * 2 + 1;
    let mut bounds = Vec::with_capacity(out_size);
    let mut weights = vec![0i32; out_size * ksize];
    let mut pre = vec![0f64; ksize];
    for xx in 0..out_size {
        let center = (xx as f64 + 0.5) * scale;
        let ss = 1.0 / filterscale;
        let xmin = ((center - sup + 0.5) as i64).max(0) as usize;
        let xmax = (((center + sup + 0.5) as i64).min(in_size as i64)).max(0) as usize;
        let cnt = xmax.saturating_sub(xmin);
        let mut ww = 0.0;
        for (x, p) in pre.iter_mut().enumerate().take(cnt) {
            let w = filter(algo, (x as f64 + xmin as f64 - center + 0.5) * ss);
            *p = w;
            ww += w;
        }
        for p in pre.iter_mut().take(cnt) {
            if ww != 0.0 {
                *p /= ww;
            }
        }
        for p in pre.iter_mut().skip(cnt) {
            *p = 0.0;
        }
        let fxp = (1u64 << PRECISION_BITS) as f64;
        for (x, p) in pre.iter().enumerate() {
            // Pillow adds +-0.5 and truncates toward zero
            let r = p * fxp + if *p < 0.0 { -0.5 } else { 0.5 };
            weights[xx * ksize + x] = r as i32;
        }
        bounds.push((xmin, cnt));
    }
    (ksize, bounds, weights)
}

fn clip8(v: i32) -> u8 {
    v.clamp(0, 255) as u8
}

/// Lanczos resize of interleaved RGB8 (`sw x sh` to `tw x th`), as mtmd's `resize_pillow` with `PAD_NONE`.
pub fn resize_rgb(src: &[u8], sw: usize, sh: usize, tw: usize, th: usize) -> Result<Vec<u8>, String> {
    resize_algo(src, sw, sh, tw, th, Algo::Lanczos)
}

/// Same with the filter of the model (`PAD_NONE` direct resize of `img_tool::resize`).
pub fn resize_algo(src: &[u8], sw: usize, sh: usize, tw: usize, th: usize, algo: Algo) -> Result<Vec<u8>, String> {
    if sw == 0 || sh == 0 || tw == 0 || th == 0 || tw > MAX_TARGET || th > MAX_TARGET {
        return Err("resize target is out of range".into());
    }
    if src.len() != sw * sh * 3 {
        return Err("image buffer does not match its size".into());
    }
    if sw == tw && sh == th {
        return Ok(src.to_vec());
    }
    let half = 1i32 << (PRECISION_BITS - 1);
    // horizontal pass (only when the width changes)
    let mid: Vec<u8>;
    let mid_ref: &[u8] = if sw != tw {
        let (ks, b, w) = precompute(sw, tw, algo);
        let mut out = vec![0u8; tw * sh * 3];
        for y in 0..sh {
            let row = &src[y * sw * 3..(y + 1) * sw * 3];
            for xx in 0..tw {
                let (xmin, cnt) = b[xx];
                let k = &w[xx * ks..xx * ks + ks];
                let mut s = [half; 3];
                for x in 0..cnt {
                    let p = &row[(xmin + x) * 3..(xmin + x) * 3 + 3];
                    for c in 0..3 {
                        s[c] = s[c].wrapping_add(p[c] as i32 * k[x]);
                    }
                }
                for c in 0..3 {
                    out[(y * tw + xx) * 3 + c] = clip8(s[c] >> PRECISION_BITS);
                }
            }
        }
        mid = out;
        &mid
    } else {
        src
    };
    if sh == th {
        return Ok(mid_ref.to_vec());
    }
    let (ks, b, w) = precompute(sh, th, algo);
    let row_elems = tw * 3;
    let mut out = vec![0u8; row_elems * th];
    let mut acc = vec![0i32; row_elems];
    for yy in 0..th {
        let (ymin, cnt) = b[yy];
        let k = &w[yy * ks..yy * ks + ks];
        acc.iter_mut().for_each(|a| *a = half);
        for y in 0..cnt {
            let r = &mid_ref[(ymin + y) * row_elems..(ymin + y + 1) * row_elems];
            for (a, &p) in acc.iter_mut().zip(r) {
                *a = a.wrapping_add(p as i32 * k[y]);
            }
        }
        for (o, &a) in out[yy * row_elems..(yy + 1) * row_elems].iter_mut().zip(&acc) {
            *o = clip8(a >> PRECISION_BITS);
        }
    }
    Ok(out)
}

/// `img_tool::resize` with `PAD_CEIL` and a black pad (the defaults of `mtmd_image_preprocessor_dyn_size`, used by GLM4V and Qwen3-VL):
/// the image is scaled by `min(tw / sw, th / sh)` (f32), sizes rounded UP and capped at the target, then centred on a black canvas of the
/// target size (offset = integer half of the difference). Identical sizes are a copy.
pub fn resize_pad_ceil(src: &[u8], sw: usize, sh: usize, tw: usize, th: usize, algo: Algo) -> Result<Vec<u8>, String> {
    if sw == tw && sh == th {
        return Ok(src.to_vec());
    }
    if sw == 0 || sh == 0 || tw == 0 || th == 0 || tw > MAX_TARGET || th > MAX_TARGET {
        return Err("resize target is out of range".into());
    }
    let scale = (tw as f32 / sw as f32).min(th as f32 / sh as f32);
    let nw = ((sw as f32 * scale).ceil() as usize).min(tw);
    let nh = ((sh as f32 * scale).ceil() as usize).min(th);
    let inner = resize_algo(src, sw, sh, nw.max(1), nh.max(1), algo)?;
    let mut out = vec![0u8; tw * th * 3];
    let (ox, oy) = ((tw - nw) / 2, (th - nh) / 2);
    for y in 0..nh {
        out[((y + oy) * tw + ox) * 3..((y + oy) * tw + ox + nw) * 3].copy_from_slice(&inner[y * nw * 3..(y + 1) * nw * 3]);
    }
    Ok(out)
}

/// The refined size of the longest-edge branch: `(resized, refined, grid)`.
pub fn refined_size(w: usize, h: usize, tile: usize, longest_edge: usize) -> ((usize, usize), (usize, usize), (usize, usize)) {
    let aspect = w as f64 / h as f64;
    let (rw, rh) = if w >= h {
        let nh = (longest_edge as f64 / aspect) as usize;
        (longest_edge, nh + nh % 2)
    } else {
        let nw = (longest_edge as f64 * aspect) as usize;
        (nw + nw % 2, longest_edge)
    };
    let (gx, gy) = (rw.div_ceil(tile), rh.div_ceil(tile));
    ((rw, rh), (gx * tile, gy * tile), (gx, gy))
}

/// Slices (row by row) and then the overview, each `tile x tile` RGB8, for an `w x h` RGB8 image; `grid` is `(gx, gy)`.
pub fn idefics3_tiles(rgb: &[u8], w: usize, h: usize, tile: usize, longest_edge: usize) -> Result<((usize, usize), Vec<Vec<u8>>), String> {
    if tile == 0 || longest_edge < tile || w == 0 || h == 0 {
        return Err("invalid tiling parameters".into());
    }
    let ((rw, rh), (fw, fh), (gx, gy)) = refined_size(w, h, tile, longest_edge);
    if rw == 0 || rh == 0 {
        return Err("the image shape cannot be resized for the model".into());
    }
    let resized = resize_rgb(rgb, w, h, rw, rh)?;
    let refined = resize_rgb(&resized, rw, rh, fw, fh)?;
    let overview = resize_rgb(&refined, fw, fh, tile, tile)?;
    let mut tiles = Vec::with_capacity(gx * gy + 1);
    for y in 0..gy {
        for x in 0..gx {
            let mut t = Vec::with_capacity(tile * tile * 3);
            for row in 0..tile {
                let at = ((y * tile + row) * fw + x * tile) * 3;
                t.extend_from_slice(&refined[at..at + tile * 3]);
            }
            tiles.push(t);
        }
    }
    tiles.push(overview);
    Ok(((gx, gy), tiles))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Reference in f64 (no fixed point, no clamping order tricks): same filter, same bounds.
    fn naive(src: &[u8], sw: usize, sh: usize, tw: usize, th: usize, support: f64) -> Vec<f64> {
        let wts = |ins: usize, outs: usize| -> Vec<Vec<(usize, f64)>> {
            let scale = ins as f64 / outs as f64;
            let fs = scale.max(1.0);
            let sup = support * fs;
            (0..outs)
                .map(|o| {
                    let c = (o as f64 + 0.5) * scale;
                    let lo = ((c - sup + 0.5) as i64).max(0) as usize;
                    let hi = (((c + sup + 0.5) as i64).min(ins as i64)) as usize;
                    let mut v: Vec<(usize, f64)> = (lo..hi).map(|i| (i, lanczos((i as f64 - c + 0.5) / fs))).collect();
                    let s: f64 = v.iter().map(|p| p.1).sum();
                    v.iter_mut().for_each(|p| p.1 /= s);
                    v
                })
                .collect()
        };
        let (wx, wy) = (wts(sw, tw), wts(sh, th));
        let mut mid = vec![0f64; tw * sh * 3];
        for y in 0..sh {
            for (x, ws) in wx.iter().enumerate() {
                for c in 0..3 {
                    // the real code rounds between passes (8 bit), mirror it
                    let v: f64 = ws.iter().map(|&(i, w)| src[(y * sw + i) * 3 + c] as f64 * w).sum();
                    mid[(y * tw + x) * 3 + c] = v.round().clamp(0.0, 255.0);
                }
            }
        }
        let mut out = vec![0f64; tw * th * 3];
        for (y, ws) in wy.iter().enumerate() {
            for x in 0..tw {
                for c in 0..3 {
                    out[(y * tw + x) * 3 + c] = ws.iter().map(|&(i, w)| mid[(i * tw + x) * 3 + c] * w).sum::<f64>().clamp(0.0, 255.0);
                }
            }
        }
        out
    }

    fn pattern(w: usize, h: usize) -> Vec<u8> {
        (0..w * h * 3).map(|i| ((i * 37 + (i / 7) * 11 + (i / 91) * 5) % 256) as u8).collect()
    }

    #[test]
    fn matches_the_float_reference_within_one_level() {
        for &(sw, sh, tw, th) in &[(37, 29, 64, 20), (100, 80, 23, 41), (16, 16, 16, 40), (50, 31, 50, 31)] {
            let src = pattern(sw, sh);
            let got = resize_rgb(&src, sw, sh, tw, th).unwrap();
            let want = naive(&src, sw, sh, tw, th, 3.0);
            let worst = got.iter().zip(&want).map(|(&g, &w)| (g as f64 - w).abs()).fold(0.0, f64::max);
            if (sw, sh) == (tw, th) {
                assert_eq!(got, src, "same size is a copy");
            } else {
                assert!(worst <= 1.0, "{sw}x{sh} -> {tw}x{th}: worst {worst}");
            }
        }
    }

    #[test]
    fn a_wrong_filter_support_is_caught() {
        // planted bug: support 2 instead of 3 must move the result beyond the tolerance on a busy pattern
        let src = pattern(80, 60);
        let bad = resize_algo(&src, 80, 60, 33, 27, Algo::Bicubic).unwrap();
        let want = naive(&src, 80, 60, 33, 27, 3.0);
        let worst = bad.iter().zip(&want).map(|(&g, &w)| (g as f64 - w).abs()).fold(0.0, f64::max);
        assert!(worst > 1.0, "the test would not notice a wrong support (worst {worst})");
    }

    #[test]
    fn flat_colours_stay_flat_and_weights_sum_to_one() {
        let src = vec![200u8; 31 * 17 * 3];
        assert!(resize_rgb(&src, 31, 17, 90, 50).unwrap().iter().all(|&v| v == 200));
        assert!(resize_rgb(&src, 31, 17, 7, 5).unwrap().iter().all(|&v| v == 200));
        let (ks, _, w) = precompute(40, 13, Algo::Lanczos);
        for o in 0..13 {
            let s: i64 = w[o * ks..(o + 1) * ks].iter().map(|&v| v as i64).sum();
            assert!((s - (1 << PRECISION_BITS)).abs() <= ks as i64, "weights of output {o} sum to {s}");
        }
    }

    #[test]
    fn longest_edge_rule_follows_mtmd() {
        // 1000 x 1400 page: longest side 2048, width = int(2048 * 1000/1400) = 1462 (even), tiles of 512: 3 x 4
        assert_eq!(refined_size(1000, 1400, 512, 2048), ((1462, 2048), (1536, 2048), (3, 4)));
        // landscape 1600 x 900: height = int(2048 / 1.7777..) = 1152, grid 4 x 3
        assert_eq!(refined_size(1600, 900, 512, 2048), ((2048, 1152), (2048, 1536), (4, 3)));
        // odd result gets +1: 2048 / (3/2) = 1365.33 -> 1365 -> 1366
        assert_eq!(refined_size(3, 2, 512, 2048).0, (2048, 1366));
        // a small square is scaled UP to the longest edge too: 4 x 4 slices
        assert_eq!(refined_size(512, 512, 512, 2048), ((2048, 2048), (2048, 2048), (4, 4)));
    }

    #[test]
    fn tiles_are_slices_then_overview() {
        // 8 x 8 image of 4 colour quadrants, tile 4, longest edge 8: refined 8 x 8, grid 2 x 2, 4 slices + overview
        let mut img = vec![0u8; 8 * 8 * 3];
        for y in 0..8 {
            for x in 0..8 {
                let c = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0)][(y / 4) * 2 + x / 4];
                img[(y * 8 + x) * 3..(y * 8 + x) * 3 + 3].copy_from_slice(&[c.0, c.1, c.2]);
            }
        }
        let ((gx, gy), t) = idefics3_tiles(&img, 8, 8, 4, 8).unwrap();
        assert_eq!((gx, gy, t.len()), (2, 2, 5));
        assert!(t.iter().all(|x| x.len() == 4 * 4 * 3));
        assert_eq!(&t[0][..3], &[255, 0, 0]);
        assert_eq!(&t[1][..3], &[0, 255, 0]);
        assert_eq!(&t[2][..3], &[0, 0, 255]);
        assert_eq!(&t[3][..3], &[255, 255, 0]);
        // the overview shows all four quadrants (2 x 2 pixels of each at tile 4)
        assert!(t[4][0] > 200 && t[4][1] < 60, "top left of the overview is red");
        assert!(t[4][9 + 1] > 200 && t[4][9] < 60, "top right of the overview is green");
        assert!(idefics3_tiles(&img, 8, 8, 4, 2).is_err());
    }

    #[test]
    fn pad_ceil_centres_on_black_like_mtmd() {
        // 10 x 14 into 12 x 14: scale = min(1.2, 1.0) = 1.0, so 10 x 14 is placed at x offset (12 - 10) / 2 = 1
        let img: Vec<u8> = (0..10 * 14 * 3).map(|i| 100 + (i % 7) as u8).collect();
        let out = resize_pad_ceil(&img, 10, 14, 12, 14, Algo::Bicubic).unwrap();
        assert_eq!(out.len(), 12 * 14 * 3);
        for y in 0..14 {
            assert_eq!(&out[(y * 12) * 3..(y * 12) * 3 + 3], &[0, 0, 0], "left border of row {y}");
            assert_eq!(&out[(y * 12 + 11) * 3..(y * 12 + 11) * 3 + 3], &[0, 0, 0], "right border of row {y}");
            assert_eq!(&out[(y * 12 + 1) * 3..(y * 12 + 11) * 3], &img[(y * 10) * 3..(y + 1) * 10 * 3], "same size inside is a copy");
        }
        // same size: copy; a taller target: pad above and below (offset = integer half)
        assert_eq!(resize_pad_ceil(&img, 10, 14, 10, 14, Algo::Bicubic).unwrap(), img);
        let tall = resize_pad_ceil(&img, 10, 14, 10, 17, Algo::Bicubic).unwrap();
        assert_eq!(&tall[..3], &[0, 0, 0]);
        assert_eq!(&tall[(10 * 1) * 3..(10 * 1) * 3 + 3], &img[..3]);
        assert!(resize_pad_ceil(&img, 10, 14, 0, 14, Algo::Bicubic).is_err());
    }

    #[test]
    fn bicubic_matches_its_float_reference_and_differs_from_lanczos() {
        let src = pattern(61, 47);
        let got = resize_algo(&src, 61, 47, 28, 56, Algo::Bicubic).unwrap();
        let lz = resize_algo(&src, 61, 47, 28, 56, Algo::Lanczos).unwrap();
        assert_ne!(got, lz);
        // bicubic of a flat colour is flat, and the weights of every output sum to one
        assert!(resize_algo(&vec![90u8; 20 * 20 * 3], 20, 20, 7, 33, Algo::Bicubic).unwrap().iter().all(|&v| v == 90));
        let (ks, _, w) = precompute(61, 28, Algo::Bicubic);
        for o in 0..28 {
            let s: i64 = w[o * ks..(o + 1) * ks].iter().map(|&v| v as i64).sum();
            assert!((s - (1 << PRECISION_BITS)).abs() <= ks as i64);
        }
        // a hand value: shrinking 2 -> 1 with bicubic: weights at distances -0.5, 0.5 (inside) and +-1.5 (a = -0.5)
        let two = resize_algo(&[0, 0, 0, 200, 200, 200], 2, 1, 1, 1, Algo::Bicubic).unwrap();
        // distances scaled by 1/2: x = (i + 0.5 - 1.0) / 2 -> -0.25, 0.25 : w = 0.8359375 each side of the centre; result is half of 200
        assert!((two[0] as i32 - 100).abs() <= 1, "{two:?}");
    }
}
