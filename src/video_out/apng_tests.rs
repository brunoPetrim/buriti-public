//! Tests of the APNG writer against an independent chunk parser and decoder (written here, sharing no code with the writer
//! except `flate2` for the zlib layer). Planted defects (`BURITI_PLANT_A23_VIDEOOUT`): 1 delay unit, 2 loop count, 3 chunk CRC.

use super::testutil::frame;
use super::*;
use std::io::Read;

/// Independent bitwise CRC-32 (no table, not the writer's function).
fn crc_ref(data: &[u8]) -> u32 {
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c ^= b as u32;
        for _ in 0..8 {
            c = if c & 1 == 1 { (c >> 1) ^ 0xEDB8_8320 } else { c >> 1 };
        }
    }
    !c
}

/// Splits a PNG into (type, data) chunks, checking the signature, every length and every CRC.
fn parse(bytes: &[u8]) -> Result<Vec<([u8; 4], Vec<u8>)>, String> {
    if bytes.len() < 8 || bytes[..8] != [0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A] {
        return Err("bad signature".into());
    }
    let mut p = 8;
    let mut out = Vec::new();
    while p < bytes.len() {
        if p + 12 > bytes.len() {
            return Err("truncated chunk".into());
        }
        let len = u32::from_be_bytes(bytes[p..p + 4].try_into().unwrap()) as usize;
        if p + 12 + len > bytes.len() {
            return Err("chunk longer than the file".into());
        }
        let kind: [u8; 4] = bytes[p + 4..p + 8].try_into().unwrap();
        let data = bytes[p + 8..p + 8 + len].to_vec();
        let crc = u32::from_be_bytes(bytes[p + 8 + len..p + 12 + len].try_into().unwrap());
        if crc != crc_ref(&bytes[p + 4..p + 8 + len]) {
            return Err(format!("bad CRC in {}", String::from_utf8_lossy(&kind)));
        }
        out.push((kind, data));
        p += 12 + len;
    }
    Ok(out)
}

/// Inflates a zlib stream and removes the filters (0 None and 1 Sub, the ones the writer may use).
fn unfilter(z: &[u8], w: usize, h: usize) -> Result<Vec<u8>, String> {
    let mut raw = Vec::new();
    flate2::read::ZlibDecoder::new(z).read_to_end(&mut raw).map_err(|e| e.to_string())?;
    let stride = w * 3;
    if raw.len() != (stride + 1) * h {
        return Err("wrong decompressed size".into());
    }
    let mut out = Vec::with_capacity(stride * h);
    for r in 0..h {
        let row = &raw[r * (stride + 1)..(r + 1) * (stride + 1)];
        let ft = row[0];
        let start = out.len();
        for i in 0..stride {
            let left = if i >= 3 { out[start + i - 3] } else { 0 };
            let v = match ft {
                0 => row[1 + i],
                1 => row[1 + i].wrapping_add(left),
                _ => return Err("unsupported filter".into()),
            };
            out.push(v);
        }
    }
    Ok(out)
}

struct Decoded {
    plays: u32,
    delays: Vec<(u16, u16)>,
    frames: Vec<Vec<u8>>,
}

/// Decodes the whole animation: checks the chunk order, the sequence numbers and the frame count.
fn decode(bytes: &[u8]) -> Result<(u32, u32, Decoded), String> {
    let ch = parse(bytes)?;
    if ch.first().map(|c| &c.0) != Some(b"IHDR") || ch.last().map(|c| &c.0) != Some(b"IEND") {
        return Err("IHDR first and IEND last".into());
    }
    let ih = &ch[0].1;
    let (w, h) = (u32::from_be_bytes(ih[0..4].try_into().unwrap()), u32::from_be_bytes(ih[4..8].try_into().unwrap()));
    if ih[8..13] != [8, 2, 0, 0, 0] {
        return Err("not 8-bit RGB".into());
    }
    if &ch[1].0 != b"acTL" {
        return Err("acTL must follow IHDR".into());
    }
    let nframes = u32::from_be_bytes(ch[1].1[0..4].try_into().unwrap()) as usize;
    let plays = u32::from_be_bytes(ch[1].1[4..8].try_into().unwrap());
    let mut d = Decoded { plays, delays: vec![], frames: vec![] };
    let mut seq = 0u32;
    let mut cur: Option<Vec<u8>> = None;
    for (k, data) in &ch[2..ch.len() - 1] {
        match k {
            b"fcTL" => {
                if let Some(z) = cur.take() {
                    d.frames.push(unfilter(&z, w as usize, h as usize)?);
                }
                if u32::from_be_bytes(data[0..4].try_into().unwrap()) != seq {
                    return Err("fcTL sequence".into());
                }
                seq += 1;
                d.delays.push((u16::from_be_bytes(data[20..22].try_into().unwrap()), u16::from_be_bytes(data[22..24].try_into().unwrap())));
                cur = Some(Vec::new());
            }
            b"IDAT" => cur.as_mut().ok_or("IDAT before fcTL")?.extend_from_slice(data),
            b"fdAT" => {
                if u32::from_be_bytes(data[0..4].try_into().unwrap()) != seq {
                    return Err("fdAT sequence".into());
                }
                seq += 1;
                cur.as_mut().ok_or("fdAT before fcTL")?.extend_from_slice(&data[4..]);
            }
            _ => return Err("unexpected chunk".into()),
        }
    }
    if let Some(z) = cur.take() {
        d.frames.push(unfilter(&z, w as usize, h as usize)?);
    }
    if d.frames.len() != nframes {
        return Err("frame count differs from acTL".into());
    }
    Ok((w, h, d))
}

#[test]
fn bytes_of_a_three_frame_clip_are_exact() {
    let fr: Vec<Frame> = (0..3).map(|i| Frame { width: 2, height: 1, rgb: vec![10 + i, 20, 30, 40, 50, 60 + i] }).collect();
    let out = write(&fr, 25, Format::Apng).unwrap();
    // signature + IHDR header (length 13) up to its CRC
    assert_eq!(&out[..8], &[0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A]);
    assert_eq!(&out[8..29], &[0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0, 0, 2, 0, 0, 0, 1, 8, 2, 0, 0, 0]);
    // the file ends with the well known IEND chunk
    assert_eq!(&out[out.len() - 12..], &[0, 0, 0, 0, 0x49, 0x45, 0x4E, 0x44, 0xAE, 0x42, 0x60, 0x82]);
    let ch = parse(&out).unwrap();
    let kinds: Vec<[u8; 4]> = ch.iter().map(|c| c.0).collect();
    assert_eq!(kinds, vec![*b"IHDR", *b"acTL", *b"fcTL", *b"IDAT", *b"fcTL", *b"fdAT", *b"fcTL", *b"fdAT", *b"IEND"]);
    // acTL: 3 frames, loop forever (0)
    assert_eq!(ch[1].1, vec![0, 0, 0, 3, 0, 0, 0, 0]);
    // sequence numbers in order: fcTL(0) IDAT, fcTL(1) fdAT(2), fcTL(3) fdAT(4)
    assert_eq!(ch[2].1, vec![0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 25, 0, 0]);
    assert_eq!(ch[4].1, vec![0, 0, 0, 1, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 25, 0, 0]);
    assert_eq!(&ch[5].1[..4], &[0, 0, 0, 2]);
    assert_eq!(ch[6].1, vec![0, 0, 0, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 25, 0, 0]);
    assert_eq!(&ch[7].1[..4], &[0, 0, 0, 4]);
}

#[test]
fn round_trip_returns_every_frame_unchanged() {
    let fr: Vec<Frame> = (0..4).map(|i| frame(7, 5, i)).collect();
    let out = write(&fr, 16, Format::Apng).unwrap();
    let (w, h, d) = decode(&out).unwrap();
    assert_eq!((w, h), (7, 5));
    assert_eq!(d.plays, 0);
    assert_eq!(d.delays, vec![(1, 16); 4]);
    for (a, b) in fr.iter().zip(&d.frames) {
        assert_eq!(&a.rgb, b);
    }
}

#[test]
fn a_single_frame_and_a_realistic_size_round_trip() {
    let one = vec![frame(1, 1, 3)];
    let (_, _, d) = decode(&write(&one, 1, Format::Apng).unwrap()).unwrap();
    assert_eq!(d.frames[0], one[0].rgb);
    assert_eq!(d.delays, vec![(1, 1)]);
    let fr = vec![frame(480, 256, 0), frame(480, 256, 1)];
    let out = write(&fr, 24, Format::Apng).unwrap();
    let (w, h, d) = decode(&out).unwrap();
    assert_eq!((w, h), (480, 256));
    assert_eq!(d.frames[1], fr[1].rgb);
    assert!(out.len() < 2 * 480 * 256 * 3, "the gradient must compress");
}

#[test]
fn the_decoder_refuses_a_flipped_byte_and_a_cut_file() {
    let fr = vec![frame(6, 4, 0), frame(6, 4, 1)];
    let out = write(&fr, 8, Format::Apng).unwrap();
    for pos in [12usize, 40, out.len() / 2, out.len() - 14] {
        let mut bad = out.clone();
        bad[pos] ^= 0x40;
        assert!(decode(&bad).is_err(), "flip at {pos}");
    }
    assert!(decode(&out[..out.len() - 5]).is_err());
    assert!(decode(&out[..30]).is_err());
    assert!(decode(b"not a png").is_err());
}

#[test]
fn the_writer_refuses_malformed_clips() {
    assert!(write(&[], 8, Format::Apng).is_err());
    let a = frame(4, 4, 0);
    let mut b = frame(4, 4, 1);
    b.rgb.truncate(10);
    assert!(write(&[a, b], 8, Format::Apng).is_err());
}
