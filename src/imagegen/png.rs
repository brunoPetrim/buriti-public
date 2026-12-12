//! PNG encoding of a generated picture (8-bit RGB). The prompt goes into the file only when the caller passes it (the user ticked
//! "keep the prompt in the file"): as a `tEXt` chunk when it is Latin-1 (what every reader understands) and as an `iTXt` chunk
//! (UTF-8) otherwise, cut to `PROMPT_MAX` characters, control characters removed.

/// The longest prompt written into a file, in characters.
pub const PROMPT_MAX: usize = 200;

/// Keyword of the text chunk.
pub const KEYWORD: &str = "Description";

/// The prompt as it is written into the file: control characters turned into spaces, cut to `PROMPT_MAX` characters.
pub fn clean_prompt(p: &str) -> String {
    p.chars().map(|c| if c.is_control() { ' ' } else { c }).take(PROMPT_MAX).collect::<String>().trim().to_string()
}

/// Encodes `rgb` (`width * height * 3` bytes) as a PNG. `prompt` = `Some` writes it into a text chunk.
pub fn encode(rgb: &[u8], width: u32, height: u32, prompt: Option<&str>) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 || rgb.len() as u64 != width as u64 * height as u64 * 3 {
        return Err("The picture has the wrong size.".into());
    }
    let mut out = Vec::with_capacity(rgb.len() / 2 + 1024);
    {
        let mut enc = png::Encoder::new(&mut out, width, height);
        enc.set_color(png::ColorType::Rgb);
        enc.set_depth(png::BitDepth::Eight);
        if let Some(p) = prompt {
            let p = clean_prompt(p);
            if !p.is_empty() {
                // tEXt is Latin-1 by definition: anything else is written as UTF-8 in an iTXt chunk
                let r = if p.chars().all(|c| (c as u32) < 256 && c as u32 != 0) { enc.add_text_chunk(KEYWORD.into(), p) } else { enc.add_itxt_chunk(KEYWORD.into(), p) };
                r.map_err(|e| format!("Could not write the picture: {e}"))?;
            }
        }
        let mut w = enc.write_header().map_err(|e| format!("Could not write the picture: {e}"))?;
        w.write_image_data(rgb).map_err(|e| format!("Could not write the picture: {e}"))?;
        w.finish().map_err(|e| format!("Could not write the picture: {e}"))?;
    }
    Ok(out)
}
