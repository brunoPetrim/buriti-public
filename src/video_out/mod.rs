//! Video output writers of the own engine (a23, item 71 of the ROADMAP; study `VIDEO-OUTPUT-FORMAT.md`).
//!
//! A clip is a list of small RGB8 frames (480x256 .. 832x480, up to 81 frames). Three containers:
//! - `Format::Apng`: animated PNG (acTL/fcTL/fdAT), written by hand over `flate2`; plays in every browser as an image (no seek bar).
//!   This is the format that is guaranteed from the first day.
//! - `Format::WebpAnim`: animated WebP (RIFF, VP8X, ANIM, ANMF) with LOSSLESS `VP8L` frames from a small encoder of ours
//!   (`webp.rs`: subtract-green plus canonical prefix codes, no LZ77, no colour cache).
//! - `Format::Mp4Av1`: ISO BMFF muxer for AV1 temporal units that an encoder (rav1e, not a dependency yet) already produced
//!   (`mp4.rs`: ftyp, moov before mdat so the file is "faststart", av01 + av1C, stts, stss, stsc, stsz, stco).
//!
//! `write(frames, fps, format)` covers the first two. `Mp4Av1` needs an encoder: plug a `VideoEncoder` into `write_with_encoder`.
//! Nothing here touches the network or a model. Errors are in English (they do not go through `tm()` until a route shows them).

pub mod apng;
pub mod mp4;
pub mod webp;

#[cfg(test)]
mod apng_tests;
#[cfg(test)]
mod mp4_tests;
#[cfg(test)]
mod webp_tests;

/// The largest edge a frame may have (the VP8L header holds 14 bits: 16384).
pub const MAX_EDGE: u32 = 16384;
/// The most frames in a clip (the roadmap asks for up to 81; a generous cap that still keeps the arithmetic in 32 bits).
pub const MAX_FRAMES: usize = 4096;
/// The highest frame rate accepted.
pub const MAX_FPS: u32 = 240;

/// One picture of the clip: `rgb.len() == width * height * 3`, rows top to bottom, R G B per pixel.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub width: u32,
    pub height: u32,
    pub rgb: Vec<u8>,
}

/// The output container.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    Apng,
    WebpAnim,
    Mp4Av1,
}

impl Format {
    /// The `Content-Type` of the bytes.
    pub fn mime(self) -> &'static str {
        match self {
            Format::Apng => "image/apng",
            Format::WebpAnim => "image/webp",
            Format::Mp4Av1 => "video/mp4",
        }
    }
    /// The file extension, without the dot.
    pub fn extension(self) -> &'static str {
        match self {
            Format::Apng => "png",
            Format::WebpAnim => "webp",
            Format::Mp4Av1 => "mp4",
        }
    }
    /// The name the catalog's `format` field carries.
    pub fn name(self) -> &'static str {
        match self {
            Format::Apng => "apng",
            Format::WebpAnim => "webp",
            Format::Mp4Av1 => "mp4",
        }
    }
}

/// Picks the best format among those that can be written on this machine: `Mp4Av1` when an encoder exists, else `WebpAnim`,
/// else `Apng` (which is always possible, even when `available` is empty).
pub fn pick(available: &[Format]) -> Format {
    if available.contains(&Format::Mp4Av1) && !plant(9) {
        Format::Mp4Av1
    } else if available.contains(&Format::WebpAnim) {
        Format::WebpAnim
    } else {
        Format::Apng
    }
}

/// One AV1 temporal unit as the muxer wants it: OBUs in the "low overhead" format (every OBU has `obu_has_size_field` = 1).
/// A leading temporal-delimiter OBU is dropped by the muxer (ISO BMFF samples do not carry it).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Av1Unit {
    pub data: Vec<u8>,
    /// A key frame (a random access point): goes into the `stss` table.
    pub keyframe: bool,
}

/// What an encoder returns: the units in display order and the sequence header OBU (goes into `av1C`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Encoded {
    pub units: Vec<Av1Unit>,
    pub seq_header: Vec<u8>,
}

/// A video encoder that rav1e (or anything else) can implement later; it lives behind this trait so the muxer has no dependency.
pub trait VideoEncoder {
    /// Encodes the frames (all of the same size, validated by the caller) at `fps` into AV1 temporal units.
    fn encode(&mut self, frames: &[Frame], fps: u32) -> Result<Encoded, String>;
}

/// Checks a clip: at least one frame, every frame of the same size and well formed, a sane frame rate.
pub fn validate(frames: &[Frame], fps: u32) -> Result<(u32, u32), String> {
    if frames.is_empty() {
        return Err("The video has no frames.".into());
    }
    if frames.len() > MAX_FRAMES {
        return Err("The video has too many frames.".into());
    }
    if fps == 0 || fps > MAX_FPS {
        return Err("The frame rate must be between 1 and 240.".into());
    }
    let (w, h) = (frames[0].width, frames[0].height);
    if w == 0 || h == 0 || w > MAX_EDGE || h > MAX_EDGE {
        return Err("The video frame size is out of range.".into());
    }
    let want = w as usize * h as usize * 3;
    for f in frames {
        if f.width != w || f.height != h {
            return Err("The video frames have different sizes.".into());
        }
        if f.rgb.len() != want {
            return Err("A video frame has the wrong number of bytes.".into());
        }
    }
    Ok((w, h))
}

/// Writes the clip as `format`. `Mp4Av1` needs an encoder and is refused here: use `write_with_encoder`.
pub fn write(frames: &[Frame], fps: u32, format: Format) -> Result<Vec<u8>, String> {
    validate(frames, fps)?;
    match format {
        Format::Apng => apng::write(frames, fps),
        Format::WebpAnim => webp::write(frames, fps),
        Format::Mp4Av1 => Err("The MP4 format needs a video encoder, which this build does not have.".into()),
    }
}

/// Writes the clip as an MP4 with AV1: the encoder makes the units, the muxer wraps them.
pub fn write_with_encoder(frames: &[Frame], fps: u32, enc: &mut dyn VideoEncoder) -> Result<Vec<u8>, String> {
    let (w, h) = validate(frames, fps)?;
    let e = enc.encode(frames, fps)?;
    mp4::mux_av1(&e.units, w, h, fps, &e.seq_header)
}

/// Test only: `BURITI_PLANT_A23_VIDEOOUT=<n>` plants defect `n` in the writers; never true outside the tests.
/// 1 APNG delay unit (denominator 1000), 2 APNG loop count 1, 3 APNG wrong fcTL CRC, 4 MP4 stco off by the mdat header,
/// 5 MP4 without stss, 6 WebP duration in the wrong unit, 7 WebP loop count 1, 8 VP8L red/blue swapped, 9 `pick` prefers WebP over MP4,
/// 10 MP4 stsz sizes include the temporal delimiter that must be dropped.
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A23_VIDEOOUT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// A little-endian / big-endian byte helper shared by the writers.
pub(crate) fn be32(v: u32) -> [u8; 4] {
    v.to_be_bytes()
}

/// CRC-32 (IEEE, the PNG one), bitwise with a table built on the first call.
pub(crate) fn crc32(data: &[u8]) -> u32 {
    use std::sync::OnceLock;
    static T: OnceLock<[u32; 256]> = OnceLock::new();
    let t = T.get_or_init(|| {
        let mut t = [0u32; 256];
        for (i, e) in t.iter_mut().enumerate() {
            let mut c = i as u32;
            for _ in 0..8 {
                c = if c & 1 != 0 { 0xEDB8_8320 ^ (c >> 1) } else { c >> 1 };
            }
            *e = c;
        }
        t
    });
    let mut c = 0xFFFF_FFFFu32;
    for &b in data {
        c = t[((c ^ b as u32) & 0xFF) as usize] ^ (c >> 8);
    }
    c ^ 0xFFFF_FFFF
}

#[cfg(test)]
pub(crate) mod testutil {
    use super::*;

    /// A deterministic test picture: a gradient with a moving bar, different per `seed` (so frames differ and rows are not uniform).
    pub fn frame(w: u32, h: u32, seed: u32) -> Frame {
        let mut rgb = Vec::with_capacity((w * h * 3) as usize);
        for y in 0..h {
            for x in 0..w {
                let r = (x * 255 / w.max(1)) as u8;
                let g = (y * 255 / h.max(1)) as u8;
                let b = ((x + y + seed * 7) % 251) as u8;
                let bar = x == (seed * 3) % w;
                rgb.extend_from_slice(&if bar { [255, 255 - r, g] } else { [r, g, b] });
            }
        }
        Frame { width: w, height: h, rgb }
    }
}

#[cfg(test)]
mod tests {
    use super::testutil::frame;
    use super::*;

    #[test]
    fn crc32_matches_the_known_check_value() {
        // the standard CRC-32 check: "123456789" -> 0xCBF43926; the empty input -> 0
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
        assert_eq!(crc32(b""), 0);
        // IEND chunk type alone is the CRC every PNG ends with
        assert_eq!(crc32(b"IEND"), 0xAE42_6082);
    }

    #[test]
    fn pick_prefers_mp4_then_webp_then_apng() {
        assert_eq!(pick(&[Format::Apng, Format::WebpAnim, Format::Mp4Av1]), Format::Mp4Av1);
        assert_eq!(pick(&[Format::Mp4Av1]), Format::Mp4Av1);
        assert_eq!(pick(&[Format::WebpAnim, Format::Apng]), Format::WebpAnim);
        assert_eq!(pick(&[Format::WebpAnim]), Format::WebpAnim);
        assert_eq!(pick(&[Format::Apng]), Format::Apng);
        assert_eq!(pick(&[]), Format::Apng);
    }

    #[test]
    fn mime_and_extension() {
        assert_eq!(Format::Apng.mime(), "image/apng");
        assert_eq!(Format::WebpAnim.mime(), "image/webp");
        assert_eq!(Format::Mp4Av1.mime(), "video/mp4");
        assert_eq!(Format::Apng.extension(), "png");
        assert_eq!(Format::WebpAnim.extension(), "webp");
        assert_eq!(Format::Mp4Av1.extension(), "mp4");
        assert_eq!(Format::Mp4Av1.name(), "mp4");
    }

    #[test]
    fn validate_refuses_malformed_clips() {
        let f = frame(4, 4, 0);
        assert!(validate(&[], 8).unwrap_err().contains("no frames"));
        assert!(validate(&[f.clone()], 0).is_err());
        assert!(validate(&[f.clone()], 241).is_err());
        assert_eq!(validate(&[f.clone()], 240).unwrap(), (4, 4));
        let other = frame(5, 4, 0);
        assert!(validate(&[f.clone(), other], 8).unwrap_err().contains("different sizes"));
        let mut short = f.clone();
        short.rgb.pop();
        assert!(validate(&[short], 8).unwrap_err().contains("wrong number of bytes"));
        let zero = Frame { width: 0, height: 4, rgb: vec![] };
        assert!(validate(&[zero], 8).is_err());
        let wide = Frame { width: MAX_EDGE + 1, height: 1, rgb: vec![0; (MAX_EDGE as usize + 1) * 3] };
        assert!(validate(&[wide], 8).is_err());
    }

    #[test]
    fn write_dispatches_and_refuses_mp4_without_an_encoder() {
        let fr = vec![frame(4, 3, 0), frame(4, 3, 1)];
        let a = write(&fr, 8, Format::Apng).unwrap();
        assert_eq!(&a[..8], &[0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A]);
        let w = write(&fr, 8, Format::WebpAnim).unwrap();
        assert_eq!(&w[..4], b"RIFF");
        assert_eq!(&w[8..12], b"WEBP");
        assert!(write(&fr, 8, Format::Mp4Av1).unwrap_err().contains("encoder"));
        assert!(write(&[], 8, Format::Apng).is_err());
    }

    struct Fake;
    impl VideoEncoder for Fake {
        fn encode(&mut self, frames: &[Frame], _fps: u32) -> Result<Encoded, String> {
            // one tiny frame OBU per input frame (header 0x32 = type 6, has_size; size 1; one payload byte)
            let units = frames.iter().enumerate().map(|(i, _)| Av1Unit { data: vec![0x32, 0x01, i as u8], keyframe: i == 0 }).collect();
            Ok(Encoded { units, seq_header: vec![0x0A, 0x01, 0x00] })
        }
    }

    #[test]
    fn write_with_encoder_muxes_the_encoder_units() {
        let fr = vec![frame(4, 4, 0), frame(4, 4, 1), frame(4, 4, 2)];
        let out = write_with_encoder(&fr, 8, &mut Fake).unwrap();
        assert_eq!(&out[4..8], b"ftyp");
        // the three sample payloads are inside the file
        let n = out.len();
        assert_eq!(&out[n - 9..], &[0x32, 0x01, 0, 0x32, 0x01, 1, 0x32, 0x01, 2]);
    }
}
