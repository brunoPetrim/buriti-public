//! ISO BMFF (MP4) muxer for AV1. The input is ALREADY ENCODED: temporal units in the AV1 "low overhead" format (every OBU carries its
//! size field) from an encoder (rav1e) that is not a dependency yet; see `VideoEncoder` in `mod.rs`.
//!
//! Layout (faststart): `ftyp`, `moov`, `mdat`. One video track: `tkhd`, `mdhd`, `hdlr` (vide), `vmhd`, `dinf`, `stbl` with `stsd`
//! (`av01` + `av1C` carrying the sequence header OBU), `stts` (every sample lasts 1 tick, the media timescale is the frame rate),
//! `stss` (the key frames, 1-based), `stsc` (all samples in one chunk), `stsz`, `stco` (one chunk; 32-bit offsets, so the file is
//! limited to 4 GB, far above a clip of 81 small frames). Creation and modification times are 0 (nothing about the machine or the day
//! goes into the file). A leading temporal-delimiter OBU is dropped from each sample, as ISO BMFF requires.

use super::{be32, plant, Av1Unit};

/// The fields of the `av1C` box that describe the stream. The defaults are what rav1e writes for 8-bit 4:2:0: profile 0, level 4.0
/// (a ceiling for every size of this project, informational: decoders read the sequence header), 4:2:0 with unknown chroma position.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Av1Config {
    pub profile: u8,
    pub level_idx: u8,
    pub tier: u8,
    pub high_bitdepth: bool,
    pub twelve_bit: bool,
    pub monochrome: bool,
    pub subsampling_x: bool,
    pub subsampling_y: bool,
    pub chroma_sample_position: u8,
}

impl Default for Av1Config {
    fn default() -> Self {
        Av1Config { profile: 0, level_idx: 8, tier: 0, high_bitdepth: false, twelve_bit: false, monochrome: false, subsampling_x: true, subsampling_y: true, chroma_sample_position: 0 }
    }
}

/// One parsed OBU: type, and the byte range of the whole OBU (header, size field, payload) in the input.
struct Obu {
    kind: u8,
    start: usize,
    end: usize,
    payload_len: usize,
}

/// Reads a LEB128 value (at most 8 bytes). Returns the value and the number of bytes used.
fn leb128(d: &[u8]) -> Result<(u64, usize), String> {
    let mut v = 0u64;
    for i in 0..8 {
        let b = *d.get(i).ok_or("Truncated AV1 data (size field).")?;
        v |= ((b & 0x7F) as u64) << (7 * i);
        if b & 0x80 == 0 {
            return Ok((v, i + 1));
        }
    }
    Err("Malformed AV1 data (size field).".into())
}

/// Splits a buffer into OBUs, requiring the low-overhead format (a size field in every OBU) and no trailing bytes.
fn parse_obus(d: &[u8]) -> Result<Vec<Obu>, String> {
    let mut out = Vec::new();
    let mut p = 0;
    while p < d.len() {
        let b = d[p];
        if b & 0x80 != 0 {
            return Err("Malformed AV1 data (forbidden bit set).".into());
        }
        let kind = (b >> 3) & 0x0F;
        let ext = (b >> 2) & 1;
        if (b >> 1) & 1 == 0 {
            return Err("Malformed AV1 data (an OBU without a size field).".into());
        }
        let hdr = 1 + ext as usize;
        if p + hdr > d.len() {
            return Err("Truncated AV1 data (OBU header).".into());
        }
        let (len, n) = leb128(&d[p + hdr..])?;
        let end = (p + hdr + n) as u64 + len;
        if end > d.len() as u64 {
            return Err("Truncated AV1 data (OBU payload).".into());
        }
        out.push(Obu { kind, start: p, end: end as usize, payload_len: len as usize });
        p = end as usize;
    }
    Ok(out)
}

/// A box: 32-bit size, fourcc, payload.
fn bx(kind: &[u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(payload.len() + 8);
    v.extend_from_slice(&be32(payload.len() as u32 + 8));
    v.extend_from_slice(kind);
    v.extend_from_slice(payload);
    v
}

/// A full box: version (0) and flags in the first 4 payload bytes.
fn full(kind: &[u8; 4], flags: u32, payload: &[u8]) -> Vec<u8> {
    let mut p = Vec::with_capacity(payload.len() + 4);
    p.extend_from_slice(&be32(flags));
    p.extend_from_slice(payload);
    bx(kind, &p)
}

fn cat(parts: &[&[u8]]) -> Vec<u8> {
    parts.concat()
}

/// The `moov` box for the given samples. `chunk_offset` is the file offset of the first sample byte (the `stco` entry).
fn moov(sizes: &[u32], keyframes: &[u32], w: u32, h: u32, fps: u32, seq_header: &[u8], cfg: &Av1Config, chunk_offset: u32) -> Vec<u8> {
    let n = sizes.len() as u32;
    let movie_ms = ((n as u64 * 1000 + fps as u64 / 2) / fps as u64) as u32;
    let matrix: [u32; 9] = [0x0001_0000, 0, 0, 0, 0x0001_0000, 0, 0, 0, 0x4000_0000];
    let mut mat = Vec::with_capacity(36);
    for m in matrix {
        mat.extend_from_slice(&be32(m));
    }
    // mvhd: creation, modification, timescale 1000, duration, rate 1.0, volume 1.0, reserved, matrix, 6 pre-defined, next track id
    let mvhd = full(
        b"mvhd",
        0,
        &cat(&[&be32(0), &be32(0), &be32(1000), &be32(movie_ms), &be32(0x0001_0000), &[0x01, 0x00], &[0; 2], &[0; 8], &mat, &[0; 24], &be32(2)]),
    );
    // tkhd: flags 3 (enabled, in movie), creation, modification, track id 1, reserved, duration, reserved, layer, group, volume 0, reserved, matrix, size 16.16
    let tkhd = full(
        b"tkhd",
        3,
        &cat(&[&be32(0), &be32(0), &be32(1), &be32(0), &be32(movie_ms), &[0; 8], &[0; 2], &[0; 2], &[0; 2], &[0; 2], &mat, &be32(w << 16), &be32(h << 16)]),
    );
    // mdhd: timescale = frame rate, duration = frame count, language 'und', pre-defined
    let mdhd = full(b"mdhd", 0, &cat(&[&be32(0), &be32(0), &be32(fps), &be32(n), &[0x55, 0xC4], &[0; 2]]));
    let hdlr = full(b"hdlr", 0, &cat(&[&be32(0), b"vide", &[0; 12], b"VideoHandler\0"]));
    let vmhd = full(b"vmhd", 1, &[0; 8]);
    let url = full(b"url ", 1, &[]);
    let dref = full(b"dref", 0, &cat(&[&be32(1), &url]));
    let dinf = bx(b"dinf", &dref);
    // av01 sample entry: 6 reserved, data reference 1, 16 reserved, width, height, 72 dpi twice, reserved, 1 frame, 32 byte name, depth 24, -1
    let mut name = [0u8; 32];
    name[0] = 6;
    name[1..7].copy_from_slice(b"Buriti");
    let av1c_cfg = [
        0x81,
        (cfg.profile << 5) | (cfg.level_idx & 0x1F),
        (cfg.tier << 7)
            | ((cfg.high_bitdepth as u8) << 6)
            | ((cfg.twelve_bit as u8) << 5)
            | ((cfg.monochrome as u8) << 4)
            | ((cfg.subsampling_x as u8) << 3)
            | ((cfg.subsampling_y as u8) << 2)
            | (cfg.chroma_sample_position & 3),
        0x00,
    ];
    let av1c = bx(b"av1C", &cat(&[&av1c_cfg, seq_header]));
    let av01 = bx(
        b"av01",
        &cat(&[&[0; 6], &[0, 1], &[0; 16], &(w as u16).to_be_bytes(), &(h as u16).to_be_bytes(), &be32(0x0048_0000), &be32(0x0048_0000), &be32(0), &[0, 1], &name, &[0, 24], &[0xFF, 0xFF], &av1c]),
    );
    let stsd = full(b"stsd", 0, &cat(&[&be32(1), &av01]));
    let stts = full(b"stts", 0, &cat(&[&be32(1), &be32(n), &be32(1)]));
    let mut stss_list = Vec::new();
    for k in keyframes {
        stss_list.extend_from_slice(&be32(*k));
    }
    let stss = full(b"stss", 0, &cat(&[&be32(keyframes.len() as u32), &stss_list]));
    let stsc = full(b"stsc", 0, &cat(&[&be32(1), &be32(1), &be32(n), &be32(1)]));
    let mut sz = Vec::with_capacity(sizes.len() * 4);
    for s in sizes {
        sz.extend_from_slice(&be32(*s));
    }
    let stsz = full(b"stsz", 0, &cat(&[&be32(0), &be32(n), &sz]));
    let stco = full(b"stco", 0, &cat(&[&be32(1), &be32(chunk_offset)]));
    let mut stbl_parts: Vec<&[u8]> = vec![stsd.as_slice(), stts.as_slice()];
    if !plant(5) {
        stbl_parts.push(stss.as_slice());
    }
    stbl_parts.extend_from_slice(&[stsc.as_slice(), stsz.as_slice(), stco.as_slice()]);
    let stbl = bx(b"stbl", &stbl_parts.concat());
    let minf = bx(b"minf", &cat(&[&vmhd, &dinf, &stbl]));
    let mdia = bx(b"mdia", &cat(&[&mdhd, &hdlr, &minf]));
    let trak = bx(b"trak", &cat(&[&tkhd, &mdia]));
    bx(b"moov", &cat(&[&mvhd, &trak]))
}

/// Wraps AV1 temporal units into a faststart MP4. `seq_header` is the sequence header OBU (low overhead format) that goes into `av1C`.
pub fn mux_av1(units: &[Av1Unit], width: u32, height: u32, fps: u32, seq_header: &[u8]) -> Result<Vec<u8>, String> {
    mux_av1_cfg(units, width, height, fps, seq_header, &Av1Config::default())
}

/// `mux_av1` with an explicit `av1C` description.
pub fn mux_av1_cfg(units: &[Av1Unit], width: u32, height: u32, fps: u32, seq_header: &[u8], cfg: &Av1Config) -> Result<Vec<u8>, String> {
    if units.is_empty() {
        return Err("The video has no frames.".into());
    }
    if fps == 0 || fps > super::MAX_FPS {
        return Err("The frame rate must be between 1 and 240.".into());
    }
    if width == 0 || height == 0 || width > 65535 || height > 65535 {
        return Err("The video frame size is out of range.".into());
    }
    if cfg.profile > 7 || cfg.level_idx > 31 || cfg.tier > 1 || cfg.chroma_sample_position > 3 {
        return Err("Invalid AV1 configuration.".into());
    }
    let sh = parse_obus(seq_header)?;
    if sh.len() != 1 || sh[0].kind != 1 || sh[0].payload_len == 0 {
        return Err("The AV1 sequence header is missing or malformed.".into());
    }
    if !units[0].keyframe {
        return Err("The first AV1 frame must be a key frame.".into());
    }
    let mut samples: Vec<&[u8]> = Vec::with_capacity(units.len());
    let mut keyframes = Vec::new();
    for (i, u) in units.iter().enumerate() {
        let obus = parse_obus(&u.data)?;
        if obus.is_empty() {
            return Err("An AV1 frame is empty.".into());
        }
        // ISO BMFF samples do not carry the temporal delimiter: drop a leading one, refuse one in the middle
        let skip = if obus[0].kind == 2 && !plant(10) {
            if obus[0].payload_len != 0 {
                return Err("Malformed AV1 data (temporal delimiter with a payload).".into());
            }
            1
        } else {
            0
        };
        if obus[skip..].iter().any(|o| o.kind == 2) {
            return Err("An AV1 frame holds more than one temporal unit.".into());
        }
        if obus.len() == skip {
            return Err("An AV1 frame is empty.".into());
        }
        samples.push(&u.data[obus[skip].start..]);
        if u.keyframe {
            keyframes.push(i as u32 + 1);
        }
    }
    let total: u64 = samples.iter().map(|s| s.len() as u64).sum();
    if total + 8 + 4096 + 8 * samples.len() as u64 > 0xFFFF_0000 {
        return Err("The video is too large for an MP4 file.".into());
    }
    let sizes: Vec<u32> = samples.iter().map(|s| s.len() as u32).collect();
    let ftyp = bx(b"ftyp", &cat(&[b"isom", &be32(0x200), b"isom", b"iso2", b"av01", b"mp41"]));
    let probe = moov(&sizes, &keyframes, width, height, fps, seq_header, cfg, 0);
    let mdat_payload = (ftyp.len() + probe.len() + 8) as u32;
    let offset = if plant(4) { mdat_payload - 8 } else { mdat_payload };
    let moov = moov(&sizes, &keyframes, width, height, fps, seq_header, cfg, offset);
    debug_assert_eq!(moov.len(), probe.len());
    let mut out = Vec::with_capacity(ftyp.len() + moov.len() + 8 + total as usize);
    out.extend_from_slice(&ftyp);
    out.extend_from_slice(&moov);
    out.extend_from_slice(&be32(total as u32 + 8));
    out.extend_from_slice(b"mdat");
    for s in &samples {
        out.extend_from_slice(s);
    }
    Ok(out)
}
