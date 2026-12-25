//! Decoding the picture. The file is untrusted data: it is decoded in the isolated image child of Buriti (`--image-decode`, the same one the chat
//! uses) in its FULL mode, which returns the picture at its own size (`[w u32][h u32][RGB]`). A panic of a decoder cannot take the server down.
//! In unit tests the decoder runs in process (`v1_images::run_decoder` does that under `cfg(test)`).

use crate::v1_images::{self, Rgb, FLAG_FULL, HEADER};

use super::MAX_FILE_BYTES;

/// A PNG or a JPEG as RGB (alpha over white, the EXIF orientation applied). Blocking.
pub fn decode_full(file: &[u8]) -> Result<Rgb, String> {
    if file.is_empty() || file.len() > MAX_FILE_BYTES {
        return Err("the file is empty or too large".to_string());
    }
    let mut input = Vec::with_capacity(HEADER + file.len());
    for v in [0usize, 0, FLAG_FULL, 0, 0, 0] {
        input.extend_from_slice(&(v as u32).to_le_bytes());
    }
    input.extend_from_slice(file);
    let cap = 8 + v1_images::MAX_PIXELS * 3 + 1;
    let out = v1_images::run_decoder(&input, cap)?;
    if out.len() < 8 {
        return Err("the decoder gave an unexpected answer".to_string());
    }
    let at = |o: usize| u32::from_le_bytes([out[o], out[o + 1], out[o + 2], out[o + 3]]) as usize;
    let (w, h) = (at(0), at(4));
    if w == 0 || h == 0 || w.checked_mul(h).and_then(|p| p.checked_mul(3)).map(|n| n + 8) != Some(out.len()) {
        return Err("the decoder gave an unexpected answer".to_string());
    }
    Ok(Rgb { w, h, data: out[8..].to_vec() })
}

/// True when the bytes start like a PNG or a JPEG (the check of the request before the child is started).
pub fn looks_like_image(file: &[u8]) -> bool {
    file.starts_with(&[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]) || file.starts_with(&[0xFF, 0xD8, 0xFF])
}

/// The content type of a PNG or a JPEG, by its first bytes.
pub fn content_type(file: &[u8]) -> &'static str {
    if file.starts_with(&[0x89, b'P', b'N', b'G']) {
        "image/png"
    } else {
        "image/jpeg"
    }
}
