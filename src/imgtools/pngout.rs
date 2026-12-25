//! PNG files of the tools: RGBA (the picture with its background removed), 8-bit grey (the mask alone) and RGB (the upscaled picture). The writers here keep no text chunks:
//! nothing of the picture or its name goes into the file. The `png` crate is already a dependency (it also decodes the pictures of `/v1`).

fn check(len: usize, w: usize, h: usize, per: usize) -> Result<(), String> {
    if w == 0 || h == 0 || w > u32::MAX as usize || h > u32::MAX as usize || len != w * h * per {
        return Err("The picture has the wrong size.".into());
    }
    Ok(())
}

fn encode_with(data: &[u8], w: usize, h: usize, color: png::ColorType) -> Result<Vec<u8>, String> {
    let mut out = Vec::with_capacity(data.len() / 2 + 1024);
    {
        let mut enc = png::Encoder::new(&mut out, w as u32, h as u32);
        enc.set_color(color);
        enc.set_depth(png::BitDepth::Eight);
        let mut wr = enc.write_header().map_err(|e| format!("Could not write the picture: {e}"))?;
        wr.write_image_data(data).map_err(|e| format!("Could not write the picture: {e}"))?;
        wr.finish().map_err(|e| format!("Could not write the picture: {e}"))?;
    }
    Ok(out)
}

/// `rgba`: `w * h * 4` bytes (straight, not premultiplied alpha).
pub fn encode_rgba(rgba: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    check(rgba.len(), w, h, 4)?;
    encode_with(rgba, w, h, png::ColorType::Rgba)
}

/// `grey`: `w * h` bytes.
pub fn encode_gray(grey: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    check(grey.len(), w, h, 1)?;
    encode_with(grey, w, h, png::ColorType::Grayscale)
}

/// `rgb`: `w * h * 3` bytes.
pub fn encode_rgb(rgb: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    check(rgb.len(), w, h, 3)?;
    encode_with(rgb, w, h, png::ColorType::Rgb)
}
