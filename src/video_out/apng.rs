//! Animated PNG (APNG) writer. Written by hand (acTL, fcTL, IDAT, fdAT chunks) over `flate2` and our own CRC-32: the chunk layout is
//! small, fully specified and testable byte by byte, which an unverified use of the `png` crate's animation API is not.
//! Every frame is a full-canvas frame (no sub-rectangles, dispose none, blend source), rows use the PNG `Sub` filter.
//! The loop count is 0 (forever). The delay of every frame is `1/fps` second (`delay_num = 1`, `delay_den = fps`).

use super::{be32, crc32, plant, Frame};
use flate2::write::ZlibEncoder;
use flate2::Compression;
use std::io::Write;

const SIGNATURE: [u8; 8] = [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];

/// Appends one chunk: length, type, data, CRC over type and data.
fn chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(&be32(data.len() as u32));
    let start = out.len();
    out.extend_from_slice(kind);
    out.extend_from_slice(data);
    let crc = crc32(&out[start..]);
    out.extend_from_slice(&be32(crc));
}

/// The zlib stream of one frame: every row prefixed by filter type 1 (Sub, left neighbour 3 bytes back).
fn compress_frame(f: &Frame) -> Result<Vec<u8>, String> {
    let stride = f.width as usize * 3;
    let mut raw = Vec::with_capacity((stride + 1) * f.height as usize);
    for row in f.rgb.chunks_exact(stride) {
        raw.push(1);
        for (i, &b) in row.iter().enumerate() {
            let left = if i >= 3 { row[i - 3] } else { 0 };
            raw.push(b.wrapping_sub(left));
        }
    }
    let mut z = ZlibEncoder::new(Vec::with_capacity(raw.len() / 3), Compression::default());
    z.write_all(&raw).map_err(|e| format!("Could not compress a video frame: {e}"))?;
    z.finish().map_err(|e| format!("Could not compress a video frame: {e}"))
}

/// Writes the clip as an animated PNG. The caller validated the frames (`super::validate`).
pub fn write(frames: &[Frame], fps: u32) -> Result<Vec<u8>, String> {
    let (w, h) = (frames[0].width, frames[0].height);
    let mut out = Vec::new();
    out.extend_from_slice(&SIGNATURE);
    // IHDR: width, height, depth 8, colour type 2 (RGB), compression 0, filter 0, interlace 0
    let mut ihdr = Vec::with_capacity(13);
    ihdr.extend_from_slice(&be32(w));
    ihdr.extend_from_slice(&be32(h));
    ihdr.extend_from_slice(&[8, 2, 0, 0, 0]);
    chunk(&mut out, b"IHDR", &ihdr);
    // acTL: number of frames, number of plays (0 = infinite)
    let mut actl = Vec::with_capacity(8);
    actl.extend_from_slice(&be32(frames.len() as u32));
    actl.extend_from_slice(&be32(if plant(2) { 1 } else { 0 }));
    chunk(&mut out, b"acTL", &actl);
    let mut seq = 0u32;
    for (i, f) in frames.iter().enumerate() {
        // fcTL: sequence, width, height, x offset, y offset, delay numerator, delay denominator, dispose op, blend op
        let mut fc = Vec::with_capacity(26);
        fc.extend_from_slice(&be32(seq));
        seq += 1;
        fc.extend_from_slice(&be32(w));
        fc.extend_from_slice(&be32(h));
        fc.extend_from_slice(&be32(0));
        fc.extend_from_slice(&be32(0));
        fc.extend_from_slice(&1u16.to_be_bytes());
        let den = if plant(1) { 1000u16 } else { fps as u16 };
        fc.extend_from_slice(&den.to_be_bytes());
        fc.extend_from_slice(&[0, 0]);
        chunk(&mut out, b"fcTL", &fc);
        if plant(3) && i == 0 {
            // a wrong CRC on the first fcTL
            let n = out.len();
            out[n - 1] ^= 0x01;
        }
        let z = compress_frame(f)?;
        if i == 0 {
            chunk(&mut out, b"IDAT", &z);
        } else {
            let mut d = Vec::with_capacity(z.len() + 4);
            d.extend_from_slice(&be32(seq));
            seq += 1;
            d.extend_from_slice(&z);
            chunk(&mut out, b"fdAT", &d);
        }
    }
    chunk(&mut out, b"IEND", &[]);
    Ok(out)
}
