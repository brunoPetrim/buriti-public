//! Upscaling: Real-ESRGAN realesr-general-x4v3 over overlapping tiles, with a memory estimate that decides the tile size and refuses a
//! picture that does not fit.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::v1_images::Rgb;

use super::{
    net::Net,
    pixels,
    plant,
    tiling::{Plan, Stitcher},
    NET_SCALE,
};

/// The tile sides the planner may pick, smallest first.
pub const TILE_CHOICES: [usize; 8] = [32, 48, 64, 96, 128, 192, 256, 384];
/// The overlap between two tiles, in input pixels (the network needs context at a tile border).
pub const OVERLAP: usize = 16;
/// Float activations the interpreter holds at once for one tile, in units of one 64-channel plane (an ESTIMATE, not measured: a few
/// 64-channel maps of the tile, plus the 48-channel map before the pixel shuffle and the output).
const PLANES_64: u64 = 5;

/// An estimate of the bytes ONE tile of `side * side` input pixels needs inside the network (activations only, weights are small).
pub fn tile_bytes(side: usize) -> u64 {
    let px = (side as u64) * (side as u64);
    let act = PLANES_64 * 64 * px * 4; // the 64-channel maps, f32
    let out = 3 * (NET_SCALE as u64) * (NET_SCALE as u64) * px * 4 * 2; // 48 channels before the shuffle + the 3 x 16 x px output
    act + out + 3 * px * 4 // the input
}

/// An estimate of the bytes the whole job needs: the decoded picture, the float accumulators and weights of the output, the final bytes, the
/// PNG, and one tile in the network.
pub fn estimate_bytes(w: usize, h: usize, tile: usize) -> u64 {
    let (w, h, t) = (w as u64, h as u64, tile as u64);
    let (ow, oh) = (w * NET_SCALE as u64, h * NET_SCALE as u64);
    let input = w * h * 3;
    let acc = if plant(9) { 0 } else { ow * oh * 3 * 4 + ow * oh * 4 }; // planted: the accumulators are forgotten
    let out_u8 = ow * oh * 3;
    let png = ow * oh * 3 / 2; // the encoder's buffer (a guess: photographs compress by about half)
    input + acc + out_u8 + png + tile_bytes(t as usize)
}

/// The largest tile of `TILE_CHOICES` whose job fits in `budget` bytes and that is not larger than the longest side of the picture
/// (rounded up to the next choice). `wanted` (the user's choice) caps it. `Err((needed, budget))` when even the smallest tile does not fit.
pub fn choose_tile(w: usize, h: usize, budget: u64, wanted: Option<usize>) -> Result<usize, (u64, u64)> {
    let longest = w.max(h);
    let cap = wanted.unwrap_or(usize::MAX);
    let mut best: Option<usize> = None;
    for &t in TILE_CHOICES.iter() {
        if t > cap && best.is_some() {
            break;
        }
        if estimate_bytes(w, h, t.min(longest)) > budget {
            break;
        }
        best = Some(t);
        if t >= longest {
            break;
        }
    }
    best.ok_or_else(|| (estimate_bytes(w, h, TILE_CHOICES[0].min(longest)), budget))
}

pub struct Options {
    /// the tile side (input pixels)
    pub tile: usize,
    /// 2 or 4
    pub scale: usize,
}

fn cancelled() -> String {
    crate::errcode::coded("err_cancelled", &[], "Cancelled.")
}

/// Upscales `img` by `opts.scale` (the network gives x4; 2 shrinks the x4 result by two). `progress(done, total)` counts tiles.
pub fn upscale(img: &Rgb, net: &dyn Net, opts: &Options, cancel: &AtomicBool, progress: &dyn Fn(usize, usize)) -> Result<Rgb, String> {
    if img.w == 0 || img.h == 0 || img.data.len() != img.w * img.h * 3 {
        return Err("the picture has the wrong size".to_string());
    }
    if opts.scale != 2 && opts.scale != 4 {
        return Err("the scale must be 2 or 4".to_string());
    }
    let plan = Plan::new(img.w, img.h, opts.tile, OVERLAP, NET_SCALE, net.fixed_size())?;
    let (ow, oh) = (img.w * NET_SCALE, img.h * NET_SCALE);
    let mut st = Stitcher::new(ow, oh);
    let total = plan.count();
    progress(0, total);
    let (tow, toh) = (plan.tw * NET_SCALE, plan.th * NET_SCALE);
    for (ky, &y0) in plan.ys.iter().enumerate() {
        let wy = plan.weights_y(ky);
        for (kx, &x0) in plan.xs.iter().enumerate() {
            if cancel.load(Ordering::SeqCst) {
                return Err(cancelled());
            }
            let wx = plan.weights_x(kx);
            let input = pixels::esrgan_tile_input(img, x0, y0, plan.tw, plan.th);
            let (out, shape) = net.infer(input, [1, 3, plan.th, plan.tw], cancel).map_err(|e| if cancel.load(Ordering::SeqCst) { cancelled() } else { e })?;
            if shape != [1, 3, toh, tow] || out.len() != 3 * toh * tow {
                return Err(format!("the model output has shape {shape:?}, expected [1, 3, {toh}, {tow}]"));
            }
            let (vw, vh) = (plan.tw.min(img.w - x0), plan.th.min(img.h - y0));
            st.add(x0 * NET_SCALE, y0 * NET_SCALE, &out, tow, toh, vw * NET_SCALE, vh * NET_SCALE, &wx, &wy)?;
            progress(kx + ky * plan.xs.len() + 1, total);
        }
    }
    let data = st.finish()?;
    let big = Rgb { w: ow, h: oh, data };
    if opts.scale == 4 || plant(10) {
        return Ok(big);
    }
    Ok(crate::v1_images::resize(&big, img.w * 2, img.h * 2))
}
