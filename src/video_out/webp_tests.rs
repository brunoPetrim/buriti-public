//! Tests of the animated WebP writer against an independent decoder (written here from the container and VP8L descriptions for
//! the subset the writer emits: subtract green, no colour cache, one prefix group, literals only). Planted defects
//! (`BURITI_PLANT_A23_VIDEOOUT`): 6 duration unit, 7 loop count, 8 red/blue codes swapped.

use super::testutil::frame;
use super::webp::{build_lengths, canonical_codes, encode_vp8l, frame_ms};
use super::*;

struct Br<'a> {
    d: &'a [u8],
    pos: usize,
}

impl Br<'_> {
    fn get(&mut self, n: u32) -> Result<u32, String> {
        let mut v = 0u32;
        for i in 0..n {
            let byte = self.pos / 8;
            if byte >= self.d.len() {
                return Err("read past the end".into());
            }
            let bit = (self.d[byte] >> (self.pos % 8)) & 1;
            v |= (bit as u32) << i;
            self.pos += 1;
        }
        Ok(v)
    }
}

/// A decoder for a complete prefix code (the deflate "puff" way), or a single symbol that costs no bits.
enum Dec {
    Single(usize),
    Table { count: [u32; 16], sorted: Vec<usize> },
}

impl Dec {
    fn from_lens(lens: &[u8]) -> Result<Dec, String> {
        let used = lens.iter().filter(|&&l| l != 0).count();
        if used == 0 {
            return Err("empty code".into());
        }
        let mut count = [0u32; 16];
        for &l in lens {
            if l > 15 {
                return Err("length over 15".into());
            }
            count[l as usize] += 1;
        }
        // completeness: sum of 2^-len must be exactly 1
        let mut kraft = 0u64;
        for l in 1..16 {
            kraft += (count[l] as u64) << (15 - l);
        }
        if kraft != 1 << 15 {
            return Err("the code is not complete".into());
        }
        let mut sorted = Vec::new();
        for l in 1..16u8 {
            for (s, &x) in lens.iter().enumerate() {
                if x == l {
                    sorted.push(s);
                }
            }
        }
        Ok(Dec::Table { count, sorted })
    }
    fn sym(&self, br: &mut Br) -> Result<usize, String> {
        match self {
            Dec::Single(s) => Ok(*s),
            Dec::Table { count, sorted } => {
                let (mut code, mut first, mut index) = (0i64, 0i64, 0i64);
                for l in 1..16 {
                    code |= br.get(1)? as i64;
                    let c = count[l] as i64;
                    if code - c < first {
                        return Ok(sorted[(index + (code - first)) as usize]);
                    }
                    index += c;
                    first += c;
                    first <<= 1;
                    code <<= 1;
                }
                Err("no such code".into())
            }
        }
    }
}

fn read_code(br: &mut Br, alphabet: usize) -> Result<Dec, String> {
    if br.get(1)? == 1 {
        let two = br.get(1)? == 1;
        let first8 = br.get(1)? == 1;
        let s0 = br.get(if first8 { 8 } else { 1 })? as usize;
        if !two {
            return Ok(Dec::Single(s0));
        }
        let s1 = br.get(8)? as usize;
        if s0 >= alphabet || s1 >= alphabet || s0 == s1 {
            return Err("bad simple code".into());
        }
        let mut lens = vec![0u8; alphabet];
        lens[s0] = 1;
        lens[s1] = 1;
        return Dec::from_lens(&lens);
    }
    const ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];
    let num = 4 + br.get(4)? as usize;
    let mut cl = [0u8; 19];
    for &o in ORDER.iter().take(num) {
        cl[o] = br.get(3)? as u8;
    }
    let cld = Dec::from_lens(&cl)?;
    let mut max_tokens = usize::MAX;
    if br.get(1)? == 1 {
        let nb = 2 + 2 * br.get(3)?;
        max_tokens = 2 + br.get(nb)? as usize;
    }
    let mut lens = vec![0u8; alphabet];
    let (mut i, mut prev, mut tokens) = (0usize, 8u8, 0usize);
    while i < alphabet {
        if tokens >= max_tokens {
            break;
        }
        tokens += 1;
        let s = cld.sym(br)?;
        let (val, rep) = match s {
            0..=15 => {
                lens[i] = s as u8;
                if s != 0 {
                    prev = s as u8;
                }
                i += 1;
                continue;
            }
            16 => (prev, 3 + br.get(2)? as usize),
            17 => (0, 3 + br.get(3)? as usize),
            _ => (0, 11 + br.get(7)? as usize),
        };
        if i + rep > alphabet {
            return Err("repeat runs past the alphabet".into());
        }
        for _ in 0..rep {
            lens[i] = val;
            i += 1;
        }
    }
    Dec::from_lens(&lens)
}

/// Decodes a VP8L payload to (w, h, rgb).
fn decode_vp8l(d: &[u8]) -> Result<(u32, u32, Vec<u8>), String> {
    let mut br = Br { d, pos: 0 };
    if br.get(8)? != 0x2F {
        return Err("bad VP8L signature".into());
    }
    let w = br.get(14)? + 1;
    let h = br.get(14)? + 1;
    let alpha_used = br.get(1)?;
    if br.get(3)? != 0 {
        return Err("bad version".into());
    }
    let mut sub_green = false;
    while br.get(1)? == 1 {
        if br.get(2)? != 2 || sub_green {
            return Err("unsupported transform".into());
        }
        sub_green = true;
    }
    if br.get(1)? != 0 {
        return Err("colour cache not supported".into());
    }
    if br.get(1)? != 0 {
        return Err("meta prefix not supported".into());
    }
    let sizes = [280usize, 256, 256, 256, 40];
    let mut codes = Vec::new();
    for &s in &sizes {
        codes.push(read_code(&mut br, s)?);
    }
    let mut rgb = Vec::with_capacity((w * h * 3) as usize);
    for _ in 0..w * h {
        let g = codes[0].sym(&mut br)?;
        if g >= 256 {
            return Err("back reference not supported".into());
        }
        let r = codes[1].sym(&mut br)? as u8;
        let b = codes[2].sym(&mut br)? as u8;
        let a = codes[3].sym(&mut br)? as u8;
        if alpha_used == 0 && a != 255 {
            return Err("alpha must be opaque".into());
        }
        let (r, b) = if sub_green { (r.wrapping_add(g as u8), b.wrapping_add(g as u8)) } else { (r, b) };
        rgb.extend_from_slice(&[r, g as u8, b]);
    }
    Ok((w, h, rgb))
}

struct Clip {
    w: u32,
    h: u32,
    loops: u16,
    frames: Vec<(u32, Vec<u8>)>,
}

fn le(d: &[u8]) -> u32 {
    d.iter().rev().fold(0, |a, &b| (a << 8) | b as u32)
}

fn decode_webp(b: &[u8]) -> Result<Clip, String> {
    if b.len() < 12 || &b[..4] != b"RIFF" || &b[8..12] != b"WEBP" {
        return Err("not a RIFF WEBP".into());
    }
    if le(&b[4..8]) as usize != b.len() - 8 {
        return Err("RIFF size differs from the file".into());
    }
    let mut chunks: Vec<([u8; 4], &[u8])> = Vec::new();
    let mut p = 12;
    while p < b.len() {
        if p + 8 > b.len() {
            return Err("truncated chunk header".into());
        }
        let n = le(&b[p + 4..p + 8]) as usize;
        if p + 8 + n > b.len() {
            return Err("chunk past the end".into());
        }
        chunks.push((b[p..p + 4].try_into().unwrap(), &b[p + 8..p + 8 + n]));
        p += 8 + n + (n & 1);
    }
    if p != b.len() {
        return Err("missing pad byte".into());
    }
    if chunks.len() < 3 || &chunks[0].0 != b"VP8X" || &chunks[1].0 != b"ANIM" {
        return Err("VP8X then ANIM expected".into());
    }
    let x = chunks[0].1;
    if x.len() != 10 || x[0] != 0x02 || x[1..4] != [0, 0, 0] {
        return Err("bad VP8X".into());
    }
    let (w, h) = (le(&x[4..7]) + 1, le(&x[7..10]) + 1);
    if chunks[1].1.len() != 6 {
        return Err("bad ANIM".into());
    }
    let loops = le(&chunks[1].1[4..6]) as u16;
    let mut frames = Vec::new();
    for (k, d) in &chunks[2..] {
        if k != b"ANMF" || d.len() < 16 + 8 {
            return Err("ANMF expected".into());
        }
        if le(&d[0..3]) != 0 || le(&d[3..6]) != 0 || le(&d[6..9]) + 1 != w || le(&d[9..12]) + 1 != h {
            return Err("frame rectangle".into());
        }
        let dur = le(&d[12..15]);
        if d[15] != 0x02 {
            return Err("frame flags".into());
        }
        if &d[16..20] != b"VP8L" || le(&d[20..24]) as usize + 24 + (le(&d[20..24]) as usize & 1) != d.len() {
            return Err("VP8L chunk does not fill the ANMF".into());
        }
        let (fw, fh, rgb) = decode_vp8l(&d[24..24 + le(&d[20..24]) as usize])?;
        if (fw, fh) != (w, h) {
            return Err("frame size differs from the canvas".into());
        }
        frames.push((dur, rgb));
    }
    Ok(Clip { w, h, loops, frames })
}

#[test]
fn container_bytes_are_exact() {
    let fr = vec![frame(3, 2, 0), frame(3, 2, 1)];
    let out = write(&fr, 25, Format::WebpAnim).unwrap();
    assert_eq!(&out[..4], b"RIFF");
    assert_eq!(u32::from_le_bytes(out[4..8].try_into().unwrap()) as usize, out.len() - 8);
    assert_eq!(&out[8..12], b"WEBP");
    // VP8X: size 10, animation flag, canvas 3x2 stored as 2 and 1
    assert_eq!(&out[12..30], &[b'V', b'P', b'8', b'X', 10, 0, 0, 0, 0x02, 0, 0, 0, 2, 0, 0, 1, 0, 0]);
    // ANIM: size 6, background 0, loop count 0 (forever)
    assert_eq!(&out[30..44], &[b'A', b'N', b'I', b'M', 6, 0, 0, 0, 0, 0, 0, 0, 0, 0]);
    // first ANMF: fourcc, then its fields after the 8 byte header
    assert_eq!(&out[44..48], b"ANMF");
    assert_eq!(&out[52..68], &[0, 0, 0, 0, 0, 0, 2, 0, 0, 1, 0, 0, 40, 0, 0, 0x02]);
    assert_eq!(&out[68..72], b"VP8L");
    // VP8L: signature 0x2F, then width-1 = 2 and height-1 = 1 in 14 bits each, alpha 0, version 0
    assert_eq!(&out[76..81], &[0x2F, 0x02, 0x40, 0x00, 0x00]);
    // next bits: transform present (1), type subtract green (2 = bits 0,1), no more transforms, no cache, no meta
    assert_eq!(out[81] & 0x3F, 0b000101);
}

#[test]
fn frame_duration_is_rounded_milliseconds() {
    assert_eq!(frame_ms(1), 1000);
    assert_eq!(frame_ms(8), 125);
    assert_eq!(frame_ms(24), 42);
    assert_eq!(frame_ms(25), 40);
    assert_eq!(frame_ms(240), 4);
}

#[test]
fn round_trip_gives_back_every_pixel_and_the_timing() {
    let fr: Vec<Frame> = (0..3).map(|i| frame(33, 17, i)).collect();
    let c = decode_webp(&write(&fr, 24, Format::WebpAnim).unwrap()).unwrap();
    assert_eq!((c.w, c.h, c.loops), (33, 17, 0));
    assert_eq!(c.frames.len(), 3);
    for (a, (dur, rgb)) in fr.iter().zip(&c.frames) {
        assert_eq!(*dur, 42);
        assert_eq!(&a.rgb, rgb);
    }
    let big = vec![frame(480, 256, 0), frame(480, 256, 9)];
    let c = decode_webp(&write(&big, 16, Format::WebpAnim).unwrap()).unwrap();
    assert_eq!(c.frames[1].1, big[1].rgb);
    assert_eq!(c.frames[0].0, 63);
}

#[test]
fn degenerate_alphabets_use_the_simple_codes() {
    // a solid colour: one symbol per channel (zero bits per pixel); an odd size so the byte padding is exercised
    let solid = Frame { width: 5, height: 3, rgb: [200u8, 100, 50].iter().cycle().take(45).copied().collect() };
    let (w, h, rgb) = decode_vp8l(&encode_vp8l(&solid).unwrap()).unwrap();
    assert_eq!((w, h), (5, 3));
    assert_eq!(rgb, solid.rgb);
    // two colours: two symbols per channel, with values above 1 (the 8-bit first symbol form)
    let mut two = solid.clone();
    for p in two.rgb.chunks_exact_mut(3).skip(7).step_by(2) {
        p.copy_from_slice(&[10, 240, 99]);
    }
    assert_eq!(decode_vp8l(&encode_vp8l(&two).unwrap()).unwrap().2, two.rgb);
    // black and white: symbols 0 and 1 (the 1-bit first symbol form) in the green channel
    let bw: Vec<u8> = (0..12).flat_map(|i| if i % 2 == 0 { [0u8, 0, 0] } else { [1, 1, 1] }).collect();
    let f = Frame { width: 4, height: 3, rgb: bw };
    assert_eq!(decode_vp8l(&encode_vp8l(&f).unwrap()).unwrap().2, f.rgb);
    // a 1x1 picture
    let one = Frame { width: 1, height: 1, rgb: vec![1, 2, 3] };
    assert_eq!(decode_vp8l(&encode_vp8l(&one).unwrap()).unwrap().2, one.rgb);
}

#[test]
fn a_flat_histogram_takes_the_repeat_symbol_path() {
    // 256x1: green = x, red = 2x, blue = 2x, so after subtract green every channel uses all 256 values exactly once (all lengths 8)
    let rgb: Vec<u8> = (0..=255u32).flat_map(|x| [(2 * x) as u8, x as u8, (2 * x) as u8]).collect();
    let f = Frame { width: 256, height: 1, rgb };
    let v = encode_vp8l(&f).unwrap();
    assert_eq!(decode_vp8l(&v).unwrap().2, f.rgb);
}

#[test]
fn noise_and_a_skewed_histogram_round_trip() {
    // pseudo-random content: nearly flat histograms with unequal counts
    let mut s = 12345u32;
    let rgb: Vec<u8> = (0..64 * 48 * 3).map(|_| { s = s.wrapping_mul(1664525).wrapping_add(1013904223); (s >> 24) as u8 }).collect();
    let f = Frame { width: 64, height: 48, rgb };
    assert_eq!(decode_vp8l(&encode_vp8l(&f).unwrap()).unwrap().2, f.rgb);
    // Fibonacci counts for the green values: the unconstrained Huffman tree is 19 deep, the writer must limit it to 15
    let mut fib = vec![1u32, 1];
    while fib.len() < 20 {
        let n = fib[fib.len() - 1] + fib[fib.len() - 2];
        fib.push(n);
    }
    let mut greens: Vec<u8> = Vec::new();
    for (v, &c) in fib.iter().enumerate() {
        greens.extend(std::iter::repeat(v as u8).take(c as usize));
    }
    let n = greens.len();
    let w = 100usize;
    let h = (n + w - 1) / w;
    greens.resize(w * h, 19);
    let rgb: Vec<u8> = greens.iter().flat_map(|&g| [g, g, g]).collect();
    let f = Frame { width: w as u32, height: h as u32, rgb };
    assert_eq!(decode_vp8l(&encode_vp8l(&f).unwrap()).unwrap().2, f.rgb);
}

#[test]
fn length_limited_huffman_lengths_and_canonical_codes() {
    // counts 1 1 2 4: depths 3 3 2 1 (hand computed); canonical codes 110 111 10 0
    let lens = build_lengths(&[1, 1, 2, 4], 15);
    assert_eq!(lens, vec![3, 3, 2, 1]);
    assert_eq!(canonical_codes(&lens), vec![6, 7, 2, 0]);
    // zero counts get length 0
    assert_eq!(build_lengths(&[0, 5, 0, 5], 15), vec![0, 1, 0, 1]);
    // Fibonacci counts exceed the limit and are flattened; the result is a complete code within the limit
    let mut fib = vec![1u32, 1];
    while fib.len() < 24 {
        let n = fib[fib.len() - 1] + fib[fib.len() - 2];
        fib.push(n);
    }
    let l = build_lengths(&fib, 15);
    assert!(l.iter().all(|&x| (1..=15).contains(&x)));
    let kraft: u64 = l.iter().map(|&x| 1u64 << (15 - x as u32)).sum();
    assert_eq!(kraft, 1 << 15);
    let l7 = build_lengths(&fib[..19], 7);
    assert!(l7.iter().all(|&x| x <= 7));
}

#[test]
fn the_decoder_and_the_writer_refuse_bad_input() {
    let fr = vec![frame(6, 4, 0), frame(6, 4, 1)];
    let out = write(&fr, 8, Format::WebpAnim).unwrap();
    assert!(decode_webp(&out[..out.len() - 3]).is_err());
    let mut bad = out.clone();
    bad[8] = b'X';
    assert!(decode_webp(&bad).is_err());
    let mut bad = out.clone();
    bad[76] = 0x2E; // VP8L signature
    assert!(decode_webp(&bad).is_err());
    assert!(decode_webp(b"RIFF").is_err());
    // the writer: wrong byte count, empty clip, a frame over the VP8L limit
    let short = Frame { width: 4, height: 4, rgb: vec![0; 10] };
    assert!(encode_vp8l(&short).is_err());
    assert!(write(&[], 8, Format::WebpAnim).is_err());
    let huge = Frame { width: 16385, height: 1, rgb: vec![0; 16385 * 3] };
    assert!(write(&[huge], 8, Format::WebpAnim).is_err());
}
