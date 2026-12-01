//! WAV files sent to `POST /v1/audio/transcriptions` (D103): read the common uncompressed variants and turn them into
//! the one shape the engines take (16 kHz mono 16-bit PCM, `audio.rs`). Compressed audio is never decoded here: it is
//! refused with a message that says so.
//!
//! Accepted: RIFF/WAVE with PCM (8, 16, 24 or 32 bits) or IEEE float (32 or 64 bits), plain or `WAVE_FORMAT_EXTENSIBLE`,
//! 1 to 8 channels (averaged into one), 8 to 192 kHz (resampled with a windowed-sinc filter). Everything in the header is
//! untrusted: sizes are checked against the file and the duration limit is checked before any large allocation.

use crate::audio::{MAX_SECONDS, MIN_SAMPLES, SAMPLE_RATE};

pub const MIN_RATE: u32 = 8_000;
pub const MAX_RATE: u32 = 192_000;
pub const MAX_CHANNELS: u16 = 8;

/// Zero crossings of the sinc kernel on each side.
const ZEROS: f64 = 16.0;
/// Cutoff as a fraction of the lower Nyquist frequency (leaves room for the transition band).
const ROLLOFF: f64 = 0.95;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Kind {
    U8,
    I16,
    I24,
    I32,
    F32,
    F64,
}

impl Kind {
    fn bytes(self) -> usize {
        match self {
            Kind::U8 => 1,
            Kind::I16 => 2,
            Kind::I24 => 3,
            Kind::I32 | Kind::F32 => 4,
            Kind::F64 => 8,
        }
    }
}

/// The name of a compressed (or otherwise unsupported) container, recognised by its first bytes.
fn foreign_format(b: &[u8]) -> Option<&'static str> {
    if b.starts_with(b"ID3") || (b.len() > 1 && b[0] == 0xFF && b[1] & 0xE0 == 0xE0) {
        Some("MP3 or AAC")
    } else if b.starts_with(b"OggS") {
        Some("Ogg (Opus or Vorbis)")
    } else if b.starts_with(b"fLaC") {
        Some("FLAC")
    } else if b.len() > 11 && &b[4..8] == b"ftyp" {
        Some("MP4/M4A")
    } else if b.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
        Some("WebM/Matroska")
    } else {
        None
    }
}

const ONLY_WAV: &str = "Only uncompressed WAV is accepted (PCM or float): this server does not decode compressed audio. Convert the file first, for example `ffmpeg -i input -ac 1 -ar 16000 audio.wav`.";

struct Wav<'a> {
    kind: Kind,
    channels: usize,
    rate: u32,
    data: &'a [u8],
}

fn parse(b: &[u8]) -> Result<Wav<'_>, String> {
    if let Some(f) = foreign_format(b) {
        return Err(format!("The file is {f}. {ONLY_WAV}"));
    }
    if b.len() < 12 || &b[0..4] != b"RIFF" || &b[8..12] != b"WAVE" {
        return Err(format!("The file is not a WAV file. {ONLY_WAV}"));
    }
    let bad = |what: &str| format!("Invalid WAV file: {what}.");
    let u16le = |c: &[u8], o: usize| u16::from_le_bytes([c[o], c[o + 1]]);
    let u32le = |c: &[u8], o: usize| u32::from_le_bytes([c[o], c[o + 1], c[o + 2], c[o + 3]]);
    let (mut at, mut fmt, mut data) = (12usize, None, None);
    while at + 8 <= b.len() && data.is_none() {
        let id = &b[at..at + 4];
        let len = u32le(b, at + 4) as usize;
        let body = &b[at + 8..];
        if len > body.len() {
            return Err(bad("a chunk is longer than the file (truncated upload?)"));
        }
        let chunk = &body[..len];
        match id {
            b"fmt " => {
                if chunk.len() < 16 {
                    return Err(bad("the format chunk is too short"));
                }
                let mut tag = u16le(chunk, 0);
                let channels = u16le(chunk, 2);
                let rate = u32le(chunk, 4);
                let align = u16le(chunk, 12) as usize;
                let bits = u16le(chunk, 14);
                if tag == 0xFFFE {
                    // WAVE_FORMAT_EXTENSIBLE: the real format is the start of the sub-format GUID
                    const GUID_TAIL: [u8; 14] = [0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71];
                    if chunk.len() < 40 || chunk[26..40] != GUID_TAIL {
                        return Err(bad("unknown extensible format"));
                    }
                    tag = u16le(chunk, 24);
                }
                let kind = match (tag, bits) {
                    (1, 8) => Kind::U8,
                    (1, 16) => Kind::I16,
                    (1, 24) => Kind::I24,
                    (1, 32) => Kind::I32,
                    (3, 32) => Kind::F32,
                    (3, 64) => Kind::F64,
                    _ => return Err(format!("This WAV uses an encoding that is not supported (format {tag}, {bits} bits; for example ADPCM, A-law or mu-law). {ONLY_WAV}")),
                };
                if channels == 0 || channels > MAX_CHANNELS {
                    return Err(format!("Unsupported number of channels: {channels} (1 to {MAX_CHANNELS} are accepted)."));
                }
                if !(MIN_RATE..=MAX_RATE).contains(&rate) {
                    return Err(format!("Unsupported sample rate: {rate} Hz ({MIN_RATE} to {MAX_RATE} Hz are accepted)."));
                }
                if align != channels as usize * kind.bytes() {
                    return Err(bad("the block alignment does not match the channels and sample size"));
                }
                fmt = Some((kind, channels as usize, rate));
            }
            b"data" => data = Some(chunk),
            _ => {}
        }
        at += 8 + len + (len & 1); // chunks are padded to even sizes
    }
    let (kind, channels, rate) = fmt.ok_or_else(|| bad("no format chunk before the data"))?;
    let data = data.ok_or_else(|| bad("no data chunk"))?;
    if data.len() % (channels * kind.bytes()) != 0 {
        return Err(bad("the data does not end on a whole frame"));
    }
    Ok(Wav { kind, channels, rate, data })
}

/// The mono samples in [-1, 1] (channels averaged).
fn mono(w: &Wav) -> Result<Vec<f32>, String> {
    let step = w.kind.bytes();
    let frame = step * w.channels;
    let mut out = Vec::with_capacity(w.data.len() / frame);
    for f in w.data.chunks_exact(frame) {
        let mut sum = 0.0f64;
        for s in f.chunks_exact(step) {
            sum += match w.kind {
                Kind::U8 => (s[0] as f64 - 128.0) / 128.0,
                Kind::I16 => i16::from_le_bytes([s[0], s[1]]) as f64 / 32768.0,
                Kind::I24 => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f64 / 8_388_608.0,
                Kind::I32 => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64 / 2_147_483_648.0,
                Kind::F32 => f32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64,
                Kind::F64 => f64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
            };
        }
        let v = sum / w.channels as f64;
        if !v.is_finite() {
            return Err("Invalid WAV file: a sample is not a finite number.".into());
        }
        out.push(v.clamp(-1.0, 1.0) as f32);
    }
    Ok(out)
}

fn gcd(a: u64, b: u64) -> u64 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// Band-limited resampling from `from` Hz to `to` Hz: a polyphase windowed sinc (Blackman window). The cutoff follows
/// the lower of the two rates, so frequencies the new rate cannot hold are removed instead of folding back.
pub fn resample(x: &[f32], from: u32, to: u32) -> Vec<f32> {
    if from == to || x.is_empty() {
        return x.to_vec();
    }
    let g = gcd(from as u64, to as u64);
    let (up, down) = (to as u64 / g, from as u64 / g);
    let cutoff = (to as f64 / from as f64).min(1.0) * ROLLOFF; // relative to the input Nyquist frequency
    let half = ZEROS / cutoff; // kernel half-width, in input samples
    let taps_side = half.ceil() as i64;
    let n_taps = (2 * taps_side) as usize;
    // one row of taps per phase (position of the output sample between two input samples)
    let mut table = vec![0.0f32; up as usize * n_taps];
    for (p, row) in table.chunks_exact_mut(n_taps).enumerate() {
        let frac = p as f64 / up as f64;
        let mut sum = 0.0f64;
        let mut taps = vec![0.0f64; n_taps];
        for (j, t) in taps.iter_mut().enumerate() {
            let d = (j as i64 - taps_side + 1) as f64 - frac; // distance of the input sample to the output time
            if d.abs() < half {
                let a = std::f64::consts::PI * d * cutoff;
                let sinc = if a == 0.0 { 1.0 } else { a.sin() / a };
                let w = std::f64::consts::PI * d / half;
                *t = sinc * (0.42 + 0.5 * w.cos() + 0.08 * (2.0 * w).cos());
                sum += *t;
            }
        }
        for (o, t) in row.iter_mut().zip(&taps) {
            *o = (*t / sum) as f32; // unit gain at DC
        }
    }
    let n_out = (x.len() as u64 * up / down) as usize;
    let last = x.len() as i64 - 1;
    (0..n_out as u64)
        .map(|n| {
            let t = n * down;
            let (base, p) = ((t / up) as i64, (t % up) as usize);
            let row = &table[p * n_taps..(p + 1) * n_taps];
            let first = base - taps_side + 1;
            let mut acc = 0.0f32;
            for (j, c) in row.iter().enumerate() {
                acc += c * x[(first + j as i64).clamp(0, last) as usize]; // the edges repeat the first/last sample
            }
            acc
        })
        .collect()
}

/// An uploaded WAV as the engines take it: 16 kHz mono 16-bit samples.
pub fn to_16k_mono(file: &[u8]) -> Result<Vec<i16>, String> {
    let w = parse(file)?;
    let frames = w.data.len() / (w.channels * w.kind.bytes());
    if frames as u64 > MAX_SECONDS as u64 * w.rate as u64 {
        return Err(format!("The audio is too long (limit of {} minutes).", MAX_SECONDS / 60));
    }
    if (frames as u64) * (SAMPLE_RATE as u64) < MIN_SAMPLES as u64 * w.rate as u64 {
        return Err("The audio is too short (at least 0.1 s).".into());
    }
    let x = resample(&mono(&w)?, w.rate, SAMPLE_RATE);
    Ok(x.iter().map(|&v| (v * 32768.0).round().clamp(-32768.0, 32767.0) as i16).collect())
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    /// A WAV with the given format tag, bits, channels, rate and raw sample bytes.
    pub fn wav(tag: u16, bits: u16, channels: u16, rate: u32, data: &[u8]) -> Vec<u8> {
        let align = channels * (bits / 8);
        let mut fmt = Vec::new();
        for v in [tag, channels] {
            fmt.extend_from_slice(&v.to_le_bytes());
        }
        fmt.extend_from_slice(&rate.to_le_bytes());
        fmt.extend_from_slice(&(rate * align as u32).to_le_bytes());
        fmt.extend_from_slice(&align.to_le_bytes());
        fmt.extend_from_slice(&bits.to_le_bytes());
        riff(&[(b"fmt ", &fmt), (b"data", data)])
    }

    fn riff(chunks: &[(&[u8; 4], &[u8])]) -> Vec<u8> {
        let mut body = b"WAVE".to_vec();
        for (id, c) in chunks {
            body.extend_from_slice(*id);
            body.extend_from_slice(&(c.len() as u32).to_le_bytes());
            body.extend_from_slice(c);
            if c.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = b"RIFF".to_vec();
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend(body);
        out
    }

    fn le16(v: &[i16]) -> Vec<u8> {
        v.iter().flat_map(|s| s.to_le_bytes()).collect()
    }

    #[test]
    fn the_native_shape_passes_through_bit_for_bit() {
        let s: Vec<i16> = (0..4000).map(|i| (i * 7919 % 65536 - 32768) as i16).collect();
        assert_eq!(to_16k_mono(&wav(1, 16, 1, 16000, &le16(&s))).unwrap(), s);
    }

    #[test]
    fn every_sample_format_gives_the_same_values() {
        // a constant -0.5 in each encoding, stereo where the two channels average to it
        let n = 2000;
        let cases: Vec<(u16, u16, Vec<u8>)> = vec![
            (1, 8, vec![64u8]),
            (1, 16, (-16384i16).to_le_bytes().to_vec()),
            (1, 24, (-4_194_304i32).to_le_bytes()[..3].to_vec()),
            (1, 32, (-1_073_741_824i32).to_le_bytes().to_vec()),
            (3, 32, (-0.5f32).to_le_bytes().to_vec()),
            (3, 64, (-0.5f64).to_le_bytes().to_vec()),
        ];
        for (tag, bits, one) in cases {
            let data: Vec<u8> = one.iter().copied().cycle().take(one.len() * n).collect();
            let out = to_16k_mono(&wav(tag, bits, 1, 16000, &data)).unwrap();
            assert_eq!(out, vec![-16384i16; n], "format {tag} {bits}");
        }
        // channels are averaged, not picked or interleaved
        let st: Vec<i16> = (0..n).flat_map(|_| [1000i16, 3000]).collect();
        assert_eq!(to_16k_mono(&wav(1, 16, 2, 16000, &le16(&st))).unwrap(), vec![2000i16; n]);
    }

    #[test]
    fn extensible_headers_and_extra_chunks_are_read() {
        let s = vec![123i16; 2000];
        let mut fmt = Vec::new();
        for v in [0xFFFEu16, 1] {
            fmt.extend_from_slice(&v.to_le_bytes());
        }
        fmt.extend_from_slice(&16000u32.to_le_bytes());
        fmt.extend_from_slice(&32000u32.to_le_bytes());
        for v in [2u16, 16, 22, 16] {
            fmt.extend_from_slice(&v.to_le_bytes());
        }
        fmt.extend_from_slice(&4u32.to_le_bytes()); // channel mask
        fmt.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0x10, 0, 0x80, 0, 0, 0xAA, 0, 0x38, 0x9B, 0x71]);
        let f = riff(&[(b"JUNK", b"odd"), (b"fmt ", &fmt), (b"LIST", b"INFOx"), (b"data", &le16(&s))]);
        assert_eq!(to_16k_mono(&f).unwrap(), s);
    }

    /// Amplitude of the `freq` component of `x` (Goertzel-like projection on a stretch away from the edges).
    fn amplitude(x: &[i16], freq: f64, rate: f64) -> f64 {
        let cut = x.len() / 10;
        let mid = &x[cut..x.len() - cut];
        let (mut re, mut im) = (0.0, 0.0);
        for (i, &v) in mid.iter().enumerate() {
            let a = 2.0 * std::f64::consts::PI * freq * i as f64 / rate;
            re += v as f64 * a.cos();
            im += v as f64 * a.sin();
        }
        2.0 * (re * re + im * im).sqrt() / mid.len() as f64
    }

    fn sine(freq: f64, rate: u32, n: usize) -> Vec<u8> {
        le16(&(0..n).map(|i| (16000.0 * (2.0 * std::f64::consts::PI * freq * i as f64 / rate as f64).sin()).round() as i16).collect::<Vec<_>>())
    }

    #[test]
    fn resampling_keeps_the_tone_and_removes_what_cannot_be_kept() {
        for rate in [8000u32, 22050, 44100, 48000, 96000, 11025, 44101] {
            let out = to_16k_mono(&wav(1, 16, 1, rate, &sine(1000.0, rate, rate as usize))).unwrap();
            assert!((out.len() as i64 - 16000).abs() <= 1, "{rate}: {}", out.len());
            let a = amplitude(&out, 1000.0, 16000.0);
            assert!((a - 16000.0).abs() < 200.0, "{rate}: the 1 kHz tone has amplitude {a}");
        }
        // 12 kHz does not fit in 16 kHz: without the low-pass it would come back as a 4 kHz tone at full level
        let out = to_16k_mono(&wav(1, 16, 1, 48000, &sine(12000.0, 48000, 48000))).unwrap();
        let alias = amplitude(&out, 4000.0, 16000.0);
        assert!(alias < 100.0, "alias amplitude {alias}");
    }

    #[test]
    fn compressed_and_broken_files_are_refused_with_a_reason() {
        let err = |f: &[u8]| to_16k_mono(f).unwrap_err();
        for (head, name) in [(&b"ID3\x04\0\0\0\0"[..], "MP3"), (&[0xFF, 0xFB, 0x90, 0x00], "MP3"), (b"OggS\0\x02\0\0", "Ogg"), (b"fLaC\0\0\0\x22", "FLAC"), (b"\0\0\0\x20ftypM4A \0\0", "M4A"), (&[0x1A, 0x45, 0xDF, 0xA3, 0, 0], "WebM")] {
            let e = err(head);
            assert!(e.contains(name) && e.contains("does not decode compressed audio"), "{e}");
        }
        assert!(err(b"hello, not audio").contains("not a WAV"));
        assert!(err(&[]).contains("not a WAV"));
        let ok = wav(1, 16, 1, 16000, &le16(&vec![0; 2000]));
        assert!(err(&ok[..ok.len() - 10]).contains("longer than the file"));
        assert!(err(&wav(6, 8, 1, 8000, &vec![0; 2000])).contains("not supported"), "A-law");
        assert!(err(&wav(2, 4, 1, 8000, &vec![0; 2000])).contains("not supported"), "ADPCM");
        assert!(err(&wav(1, 16, 9, 16000, &vec![0; 18000])).contains("channels"));
        assert!(err(&wav(1, 16, 0, 16000, &[])).contains("channels"));
        assert!(err(&wav(1, 16, 1, 4000, &vec![0; 2000])).contains("sample rate"));
        assert!(err(&wav(1, 16, 1, 400_000, &vec![0; 2000])).contains("sample rate"));
        assert!(err(&wav(1, 16, 2, 16000, &vec![0; 4002])).contains("whole frame"));
        assert!(err(&wav(3, 32, 1, 16000, &f32::NAN.to_le_bytes().repeat(2000))).contains("finite"));
        assert!(err(&riff(&[(b"data", &[0; 4])])).contains("no format"));
        // duration limits, checked on the header's own rate
        assert!(err(&wav(1, 16, 1, 16000, &vec![0; (MIN_SAMPLES - 1) * 2])).contains("too short"));
        assert!(to_16k_mono(&wav(1, 16, 1, 16000, &vec![0; MIN_SAMPLES * 2])).is_ok());
        assert!(err(&wav(1, 8, 1, 8000, &vec![128; (MAX_SECONDS as usize * 8000) + 1])).contains("too long"));
    }
}
