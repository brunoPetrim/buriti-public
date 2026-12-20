//! The starting picture of image-to-video (Wan 2.2 TI2V): an untrusted PNG or JPEG becomes exactly `width * height * 3` bytes of RGB.
//!
//! The rule of upstream `wan/textimage2video.py` (`i2v`): scale = max(ow / iw, oh / ih), resize to (round(iw * scale), round(ih * scale))
//! with Lanczos, then cut the middle (x1 = (w - ow) // 2, y1 = (h - oh) // 2). One difference: upstream chooses the OUTPUT size from the
//! picture's aspect ratio (`best_output_size`); here the user chooses one of the model's sizes, so a picture of another shape loses its edges.
//! The resampler is the Pillow-style Lanczos of `native::vision::lanczos` (not compared with Pillow on this path).
//!
//! The decoding runs in the image child process of `/v1` (`v1_images`), so a broken file cannot take the server down.

use crate::v1_images::{self, Rgb};

/// Largest target side and intermediate pixel count of the cover resize (a very long, thin picture would need a huge one).
const MAX_SIDE_OUT: usize = 4096;
const MAX_COVER_PIXELS: usize = 24_000_000;

/// Test-only: `BURITI_PLANT_A27_V86=<n>` plants defect `n` in image-to-video and the `/v1/videos` routes. 1 = the picture is ignored,
/// 2 = the crop is not centred, 3 = the picture is stretched instead of cropped, 4 = the latent of frame 0 is copied with the wrong
/// channel stride, 5 = `/v1/videos` accepts unknown fields, 6 = `/v1/videos` is not owner only, 7 = `/v1/videos/{id}` answers for any id,
/// 8 = a length above the maximum is cut instead of refused, 9 = the recipe does not say it started from a picture, 10 = DELETE does not
/// stop the job. Never true outside tests.
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_V86").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Cover resize and centre crop of a decoded picture to `ow x oh`.
pub(crate) fn cover_crop(img: &Rgb, ow: usize, oh: usize) -> Result<Vec<u8>, String> {
    if ow == 0 || oh == 0 || ow > MAX_SIDE_OUT || oh > MAX_SIDE_OUT || img.w == 0 || img.h == 0 {
        return Err("unsupported picture size".into());
    }
    let scale = (ow as f64 / img.w as f64).max(oh as f64 / img.h as f64);
    let (mut rw, mut rh) = (((img.w as f64 * scale).round() as usize).max(ow), ((img.h as f64 * scale).round() as usize).max(oh));
    if plant(3) {
        (rw, rh) = (ow, oh);
    }
    if rw.saturating_mul(rh) > MAX_COVER_PIXELS {
        return Err("the picture is too long and thin for this video size".into());
    }
    let resized = crate::native::vision::lanczos::resize_rgb(&img.data, img.w, img.h, rw, rh)?;
    let (mut x1, mut y1) = ((rw - ow) / 2, (rh - oh) / 2);
    if plant(2) {
        (x1, y1) = (0, 0);
    }
    let mut out = Vec::with_capacity(ow * oh * 3);
    for y in 0..oh {
        let at = ((y1 + y) * rw + x1) * 3;
        out.extend_from_slice(&resized[at..at + ow * 3]);
    }
    Ok(out)
}

/// The child's side: the file bytes in, `[w u32][h u32][RGB]` out.
pub(crate) fn child_exact(file: &[u8], ow: usize, oh: usize) -> Result<Vec<u8>, String> {
    let img = v1_images::decode(file)?;
    let rgb = cover_crop(&img, ow, oh)?;
    let mut out = Vec::with_capacity(8 + rgb.len());
    out.extend_from_slice(&(ow as u32).to_le_bytes());
    out.extend_from_slice(&(oh as u32).to_le_bytes());
    out.extend(rgb);
    Ok(out)
}

/// The parent's side (blocking): the picture file decoded in the child and cut to the video size. The error is the decoder's reason.
pub fn prepare(file: &[u8], width: u32, height: u32) -> Result<Vec<u8>, String> {
    let (w, h) = (width as usize, height as usize);
    if w == 0 || h == 0 || w > MAX_SIDE_OUT || h > MAX_SIDE_OUT {
        return Err("unsupported picture size".into());
    }
    let mut input = Vec::with_capacity(v1_images::HEADER + file.len());
    // the header of the image child: width, height, flags (bit 1 = exact picture), then three unused words
    for v in [w, h, v1_images::FLAG_EXACT, 0, 0, 0] {
        input.extend_from_slice(&(v as u32).to_le_bytes());
    }
    input.extend_from_slice(file);
    let want = 8 + w * h * 3;
    let out = v1_images::run_decoder(&input, want + 1)?;
    if out.len() != want || out[..4] != (w as u32).to_le_bytes() || out[4..8] != (h as u32).to_le_bytes() {
        return Err("the decoder gave an unexpected answer".into());
    }
    Ok(out[8..].to_vec())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A `w x h` picture whose red is the column and green the row (times 20), so a crop shows where it was cut.
    fn ramp(w: usize, h: usize) -> Rgb {
        let mut data = vec![];
        for y in 0..h {
            for x in 0..w {
                data.extend_from_slice(&[(x * 20) as u8, (y * 20) as u8, 7]);
            }
        }
        Rgb { w, h, data }
    }

    /// Fails with `=2` (the crop starts at the corner).
    #[test]
    fn a_wider_picture_loses_both_sides_equally_and_a_taller_one_top_and_bottom() {
        // same height: no resampling, only the crop
        let out = cover_crop(&ramp(8, 4), 4, 4).unwrap();
        assert_eq!(out.len(), 4 * 4 * 3);
        assert_eq!(&out[..3], &[40, 0, 7], "x starts at (8 - 4) / 2");
        assert_eq!(&out[9..12], &[100, 0, 7]);
        let out = cover_crop(&ramp(4, 8), 4, 4).unwrap();
        assert_eq!(&out[..3], &[0, 40, 7], "y starts at (8 - 4) / 2");
    }

    /// Fails with `=3` (stretched: the left edge of the source would still be there).
    #[test]
    fn the_picture_is_not_stretched() {
        let out = cover_crop(&ramp(12, 4), 4, 4).unwrap();
        assert_eq!(out[0], 80, "columns 4..8 of the source");
    }

    #[test]
    fn small_pictures_are_enlarged_and_impossible_shapes_are_refused() {
        assert_eq!(cover_crop(&ramp(2, 2), 64, 32).unwrap().len(), 64 * 32 * 3);
        assert!(cover_crop(&ramp(1, 4000), 832, 480).unwrap_err().contains("long and thin"));
        assert!(cover_crop(&ramp(4, 4), 0, 4).is_err());
        assert!(cover_crop(&ramp(4, 4), 5000, 4).is_err());
    }

    #[test]
    fn prepare_reads_a_png_and_refuses_what_is_not_a_picture() {
        let data: Vec<u8> = ramp(8, 4).data;
        let png = v1_images::tests::png_bytes(8, 4, png::ColorType::Rgb, png::BitDepth::Eight, &data);
        let out = prepare(&png, 4, 4).unwrap();
        assert_eq!(&out[..3], &[40, 0, 7]);
        assert!(prepare(b"not a picture", 4, 4).is_err());
        assert!(prepare(&png[..20], 4, 4).is_err(), "a cut file");
    }
}
