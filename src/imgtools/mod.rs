//! Image tools besides generation (a56, ROADMAP item 96): background removal and upscaling, both run by the own engine through the
//! project's own ONNX interpreter (`src/onnx/`). No other engine, no new crate.
//!
//! * background removal: U2-Netp (`u2netp.onnx`, Apache 2.0). The picture is resized to 320 x 320 (bilinear), scaled by its largest
//!   value, normalised with the ImageNet mean and standard deviation and run as NCHW float32. The first output (the fused map) is
//!   min-max normalised, resized back to the size of the picture and written as the alpha channel of a PNG (the mask alone on request).
//! * upscaling: Real-ESRGAN `realesr-general-x4v3` (SRVGGNetCompact, BSD 3-Clause), scale 4, RGB 0..1 NCHW. The picture is cut into
//!   overlapping tiles (bounded by a memory budget), every tile goes through the network, and the tiles are blended with weights that
//!   sum to one, so no seam shows. `scale` 2 runs the x4 network and shrinks the result by two.
//!
//! Pieces: `pixels` (pure pre and post processing), `tiling` (the planner, the blend weights, the stitcher), `net` (the `Net` trait the
//! pipelines call, and the ONNX implementation), `removebg` and `upscale` (the pipelines), `pngout` (PNG with alpha), `outfile` (a result
//! file is never overwritten), `decode` (the picture is decoded in the isolated image child), `catalog` (the two models), `api` (routes and jobs).
//!
//! a70 (2026-12-28): `ben3` is a second model for the background (BEN3, 1024 x 1024) and `select` + `select_api` select one object of a photo with
//! points (SAM 2.1 tiny). Neither ran on its real weights when it was written; the ignored tests `a70_seg_real_*` do that.
//!
//! WHAT WAS NOT PROVEN (when a56 was written): nothing here ran on a real model. The pieces are tested with exact values, with a fake network (a trait object
//! that tests inject) and a synthetic gradient. The tensor names, the output order of U2-Netp and the exact preprocessing are readings of the
//! model cards, not measurements (see the decision draft).
//!
//! Planted defects (tests only, `BURITI_PLANT_A56_IMGTOOLS=<n>`, ids 1 to 10): the table is in `pipeline_tests.rs` (`PLANTS`).
#![allow(dead_code)]

pub(crate) mod api;
pub(crate) mod ben3;
pub(crate) mod catalog;
pub(crate) mod decode;
pub(crate) mod net;
pub(crate) mod outfile;
pub(crate) mod pixels;
pub(crate) mod pngout;
pub(crate) mod removebg;
pub(crate) mod select;
pub(crate) mod select_api;
pub(crate) mod tiling;
pub(crate) mod upscale;

#[cfg(test)]
mod api_tests;
#[cfg(test)]
mod ben3_tests;
#[cfg(test)]
mod pipeline_tests;
#[cfg(test)]
mod pixels_tests;
#[cfg(test)]
mod select_tests;
#[cfg(test)]
mod tiling_tests;

/// The side of the square the background model sees.
pub const U2_SIDE: usize = 320;
/// The scale of the upscaling network.
pub const NET_SCALE: usize = 4;
/// The largest file the tools read, in bytes (the image child reads the same in its full mode).
pub const MAX_FILE_BYTES: usize = crate::v1_images::FULL_FILE_BYTES;
/// Upscaling takes pictures up to this many pixels (2.1 megapixels: the output has 16 times more).
pub const UPSCALE_MAX_PIXELS: usize = 2_100_000;
/// Background removal takes what the image decoder takes.
pub const REMOVEBG_MAX_PIXELS: usize = crate::v1_images::MAX_PIXELS;

/// True when the planted defect `n` is on: `BURITI_PLANT_A56_IMGTOOLS=<n>` (read once per process). Always false outside the tests.
///   1 wrong mean and standard deviation   2 red and blue swapped          3 the mask is not resized back to the picture
///   4 the alpha is inverted               5 the overlap weights are wrong  6 the blended tiles are not normalised (a seam)
///   7 the last tile is one pixel short    8 a result overwrites an existing file
///   9 the memory estimate forgets the accumulators   10 the 2x result is not shrunk (stays 4x)
///   11 the removed background stays in the file under the transparency
#[cfg(test)]
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A56_IMGTOOLS").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}
