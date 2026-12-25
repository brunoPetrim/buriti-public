//! Background removal: the U2-Netp pipeline on top of the pure functions of `pixels`.

use std::sync::atomic::{AtomicBool, Ordering};

use crate::v1_images::Rgb;

use super::{net::Net, pixels, U2_SIDE};

#[derive(Debug)]
pub struct Removed {
    /// the picture with the alpha channel, `w * h * 4` bytes
    pub rgba: Vec<u8>,
    /// the alpha plane alone, `w * h` bytes (the mask)
    pub alpha: Vec<u8>,
}

fn cancelled() -> String {
    crate::errcode::coded("err_cancelled", &[], "Cancelled.")
}

/// Runs the model once over the whole picture (320 x 320) and returns the picture with its background made transparent.
pub fn remove_background(img: &Rgb, net: &dyn Net, cancel: &AtomicBool) -> Result<Removed, String> {
    if img.w == 0 || img.h == 0 || img.data.len() != img.w * img.h * 3 {
        return Err("the picture has the wrong size".to_string());
    }
    if cancel.load(Ordering::SeqCst) {
        return Err(cancelled());
    }
    let input = pixels::u2net_input(img);
    let (out, shape) = net.infer(input, [1, 3, U2_SIDE, U2_SIDE], cancel).map_err(|e| if cancel.load(Ordering::SeqCst) { cancelled() } else { e })?;
    // the fused map: 1 x 1 x 320 x 320 (or 1 x 320 x 320)
    if out.len() != U2_SIDE * U2_SIDE || shape.iter().product::<usize>() != out.len() {
        return Err(format!("the model output has shape {shape:?}, expected 320 x 320"));
    }
    let mask = pixels::normalise_mask(&out, U2_SIDE)?;
    let alpha = pixels::alpha_for(&mask, U2_SIDE, img.w, img.h);
    let rgba = pixels::compose_rgba(img, &alpha)?;
    Ok(Removed { rgba, alpha })
}
