//! Pure pre and post processing of the two tools: resizing a plane, the U2-Netp input, the mask to alpha, the tile input of the upscaler.
//! Every function here is a plain function of its arguments (exact tests in `pixels_tests.rs`).

use crate::v1_images::Rgb;

use super::{plant, U2_SIDE};

/// ImageNet mean and standard deviation (RGB order), the normalisation of U2-Net.
pub const U2_MEAN: [f32; 3] = [0.485, 0.456, 0.406];
pub const U2_STD: [f32; 3] = [0.229, 0.224, 0.225];

/// Bilinear resize of one plane of `sw * sh` values to `dw * dh` (half-pixel centres, the edge is repeated).
pub fn resize_plane(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    debug_assert_eq!(src.len(), sw * sh);
    if sw == dw && sh == dh {
        return src.to_vec();
    }
    let (kx, ky) = (sw as f32 / dw as f32, sh as f32 / dh as f32);
    // the source position of each output column / row: the lower index, the upper index and the weight of the upper one
    let axis = |n_out: usize, n_in: usize, k: f32| -> Vec<(usize, usize, f32)> {
        (0..n_out)
            .map(|o| {
                let f = ((o as f32 + 0.5) * k - 0.5).max(0.0);
                let lo = (f.floor() as usize).min(n_in - 1);
                let hi = (lo + 1).min(n_in - 1);
                (lo, hi, (f - lo as f32).clamp(0.0, 1.0))
            })
            .collect()
    };
    let (xs, ys) = (axis(dw, sw, kx), axis(dh, sh, ky));
    let mut out = vec![0f32; dw * dh];
    for (y, &(y0, y1, ty)) in ys.iter().enumerate() {
        let (r0, r1) = (&src[y0 * sw..(y0 + 1) * sw], &src[y1 * sw..(y1 + 1) * sw]);
        for (x, &(x0, x1, tx)) in xs.iter().enumerate() {
            let a = r0[x0] + (r0[x1] - r0[x0]) * tx;
            let b = r1[x0] + (r1[x1] - r1[x0]) * tx;
            out[y * dw + x] = a + (b - a) * ty;
        }
    }
    out
}

/// One colour channel of an RGB picture as a float plane (0..255). `c` is the channel in the FILE order (0 = red).
fn channel_plane(img: &Rgb, c: usize) -> Vec<f32> {
    img.data.chunks_exact(3).map(|p| p[c] as f32).collect()
}

/// The input of U2-Netp: `3 * 320 * 320` floats, NCHW, RGB. Resize to 320 x 320 (bilinear), divide by the largest value of the resized
/// picture (at least 1e-6 after the division by 255 as the reference does: values stay in 0..1), then `(v - mean) / std` per channel.
pub fn u2net_input(img: &Rgb) -> Vec<f32> {
    let side = U2_SIDE;
    let mut planes: Vec<Vec<f32>> = (0..3).map(|c| resize_plane(&channel_plane(img, c), img.w, img.h, side, side)).collect();
    if plant(2) {
        planes.swap(0, 2); // planted: red and blue swapped (BGR)
    }
    let max = planes.iter().flat_map(|p| p.iter().copied()).fold(0f32, f32::max).max(1e-6);
    let mut out = Vec::with_capacity(3 * side * side);
    for (c, p) in planes.iter().enumerate() {
        let (mean, std) = if plant(1) { (0.5, 0.5) } else { (U2_MEAN[c], U2_STD[c]) };
        out.extend(p.iter().map(|v| (v / max - mean) / std));
    }
    out
}

/// Min-max normalises the fused output `d0` (`side * side` values) to 0..1. A flat map (no range) becomes all zeros.
pub fn normalise_mask(d0: &[f32], side: usize) -> Result<Vec<f32>, String> {
    if d0.len() != side * side || side == 0 {
        return Err(format!("the model output has {} values, expected {}", d0.len(), side * side));
    }
    if d0.iter().any(|v| !v.is_finite()) {
        return Err("the model output has values that are not numbers".to_string());
    }
    let (mn, mx) = d0.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let range = mx - mn;
    if range <= 1e-12 {
        return Ok(vec![0.0; d0.len()]);
    }
    Ok(d0.iter().map(|v| (v - mn) / range).collect())
}

/// The mask of `side * side` values (0..1) as an 8-bit alpha plane of the size of the picture (`w * h`): bilinear resize back, then 0..255.
pub fn alpha_for(mask: &[f32], side: usize, w: usize, h: usize) -> Vec<u8> {
    let plane = if plant(3) { mask.to_vec() } else { resize_plane(mask, side, side, w, h) }; // planted: not resized back
    plane
        .iter()
        .map(|&v| {
            let a = (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8;
            if plant(4) {
                255 - a // planted: inverted
            } else {
                a
            }
        })
        .collect()
}

/// The picture with the alpha plane as its fourth channel (RGBA, `w * h * 4` bytes). A pixel that is fully transparent loses its colour: the part a
/// person removed must not stay in the file, where any program that ignores the transparency would show it again.
pub fn compose_rgba(img: &Rgb, alpha: &[u8]) -> Result<Vec<u8>, String> {
    if alpha.len() != img.w * img.h {
        return Err(format!("the mask has {} pixels, the picture {}", alpha.len(), img.w * img.h));
    }
    let mut out = Vec::with_capacity(img.w * img.h * 4);
    for (p, &a) in img.data.chunks_exact(3).zip(alpha) {
        if a == 0 && !plant(11) {
            out.extend_from_slice(&[0; 4]);
        } else {
            out.extend_from_slice(&[p[0], p[1], p[2], a]);
        }
    }
    Ok(out)
}

/// The input of the upscaler for the tile whose top-left corner is `(x0, y0)` and whose size is `tw * th`: `3 * th * tw` floats in 0..1,
/// NCHW, RGB. A pixel outside the picture (a tile larger than the picture, for a network of a fixed size) repeats the nearest edge pixel.
pub fn esrgan_tile_input(img: &Rgb, x0: usize, y0: usize, tw: usize, th: usize) -> Vec<f32> {
    let mut out = vec![0f32; 3 * tw * th];
    for c in 0..3 {
        let src_c = if plant(2) { 2 - c } else { c }; // planted: red and blue swapped
        for y in 0..th {
            let sy = (y0 + y).min(img.h - 1);
            for x in 0..tw {
                let sx = (x0 + x).min(img.w - 1);
                out[(c * th + y) * tw + x] = img.data[(sy * img.w + sx) * 3 + src_c] as f32 / 255.0;
            }
        }
    }
    out
}

/// A float 0..1 value as a byte (clamped, rounded).
#[inline]
pub fn to_u8(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0 + 0.5) as u8
}
