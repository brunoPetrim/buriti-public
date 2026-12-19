//! Animated WebP writer with LOSSLESS frames. The container (RIFF `WEBP`, `VP8X`, `ANIM`, one `ANMF` per frame) and the frame
//! encoder (`VP8L`) are ours: no WebP crate is a dependency, and the C `libwebp` is out by the all-Rust rule.
//!
//! The VP8L encoder is deliberately minimal: the subtract-green transform, no predictor, no colour cache, no LZ77 (every pixel is
//! four literals), one prefix-code group, canonical length-limited Huffman codes written with the "normal" code-length code
//! (with the 16/17/18 repeat symbols) or the "simple" code when an alphabet has one or two symbols. It is exact (lossless) and valid
//! by the format description, but it only squeezes the symbol statistics: on smooth picture content expect a file of roughly
//! 50 to 80 percent of the raw RGB size, often LARGER than the APNG of the same clip (deflate there finds repeats). Its value is
//! the container (the browser's own animation player) and being the base for a lossy VP8 path later; it is not a size win.
//! Not checked against libwebp or a browser (nothing may be run in this round): the tests use an independent decoder written
//! from the format description.

use super::{plant, Frame};

/// LSB-first bit writer (the order VP8L uses).
pub(crate) struct BitWriter {
    out: Vec<u8>,
    acc: u64,
    n: u32,
}

impl BitWriter {
    pub fn new() -> Self {
        BitWriter { out: Vec::new(), acc: 0, n: 0 }
    }
    /// Writes the low `nbits` (at most 32) bits of `v`, the lowest bit first.
    pub fn put(&mut self, v: u32, nbits: u32) {
        debug_assert!(nbits <= 32);
        let v = if nbits == 32 { v as u64 } else { (v as u64) & ((1u64 << nbits) - 1) };
        self.acc |= v << self.n;
        self.n += nbits;
        while self.n >= 8 {
            self.out.push((self.acc & 0xFF) as u8);
            self.acc >>= 8;
            self.n -= 8;
        }
    }
    pub fn finish(mut self) -> Vec<u8> {
        if self.n > 0 {
            self.out.push((self.acc & 0xFF) as u8);
        }
        self.out
    }
}

/// Code lengths of a Huffman code over `counts`, no longer than `limit`. Symbols with a zero count get length 0. When the longest
/// code is too long the counts are halved (never below 1) and the tree is rebuilt: this ends, since equal counts give a balanced tree.
/// With one used symbol its length is 1 (the callers handle that case before relying on it).
pub(crate) fn build_lengths(counts: &[u32], limit: u8) -> Vec<u8> {
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    let mut c: Vec<u64> = counts.iter().map(|&x| x as u64).collect();
    loop {
        let used: Vec<usize> = (0..c.len()).filter(|&i| c[i] > 0).collect();
        let mut lens = vec![0u8; c.len()];
        if used.len() == 1 {
            lens[used[0]] = 1;
            return lens;
        }
        if used.is_empty() {
            return lens;
        }
        // nodes: leaves 0..used.len(), then the internal ones; `parent[i]` for the depth
        let mut parent: Vec<usize> = vec![usize::MAX; used.len()];
        let mut heap: BinaryHeap<Reverse<(u64, usize)>> = used.iter().enumerate().map(|(k, &s)| Reverse((c[s], k))).collect();
        while heap.len() > 1 {
            let Reverse((c1, a)) = heap.pop().unwrap();
            let Reverse((c2, b)) = heap.pop().unwrap();
            let id = parent.len();
            parent.push(usize::MAX);
            parent[a] = id;
            parent[b] = id;
            heap.push(Reverse((c1 + c2, id)));
        }
        let mut max = 0u32;
        for (k, &s) in used.iter().enumerate() {
            let mut d = 0u32;
            let mut p = k;
            while parent[p] != usize::MAX {
                p = parent[p];
                d += 1;
            }
            max = max.max(d);
            lens[s] = d.min(255) as u8;
        }
        if max <= limit as u32 {
            return lens;
        }
        for x in c.iter_mut() {
            if *x > 0 {
                *x = (*x + 1) / 2;
            }
        }
    }
}

/// Canonical code values (MSB-first meaning, as in deflate) for the code lengths.
pub(crate) fn canonical_codes(lens: &[u8]) -> Vec<u32> {
    let maxl = lens.iter().copied().max().unwrap_or(0) as usize;
    let mut bl = vec![0u32; maxl + 2];
    for &l in lens {
        if l > 0 {
            bl[l as usize] += 1;
        }
    }
    let mut next = vec![0u32; maxl + 2];
    let mut code = 0u32;
    for l in 1..=maxl {
        code = (code + bl[l - 1]) << 1;
        next[l] = code;
    }
    let mut out = vec![0u32; lens.len()];
    for (i, &l) in lens.iter().enumerate() {
        if l > 0 {
            out[i] = next[l as usize];
            next[l as usize] += 1;
        }
    }
    out
}

fn reverse_bits(v: u32, n: u32) -> u32 {
    let mut r = 0;
    for i in 0..n {
        if v & (1 << i) != 0 {
            r |= 1 << (n - 1 - i);
        }
    }
    r
}

/// A prefix code ready to write symbols: `rev[s]` is the canonical code with its bits reversed (the first bit of the code
/// is the lowest bit written). `single` = one symbol only, which costs no bits per symbol.
struct Code {
    lens: Vec<u8>,
    rev: Vec<u32>,
    single: bool,
}

impl Code {
    fn put(&self, bw: &mut BitWriter, sym: usize) {
        if !self.single {
            bw.put(self.rev[sym], self.lens[sym] as u32);
        }
    }
    fn from_lens(lens: Vec<u8>, single: bool) -> Code {
        let codes = canonical_codes(&lens);
        let rev = codes.iter().zip(&lens).map(|(&c, &l)| reverse_bits(c, l as u32)).collect();
        Code { lens, rev, single }
    }
}

/// The order in which the lengths of the code-length code are stored.
const CL_ORDER: [usize; 19] = [17, 18, 0, 1, 2, 3, 4, 5, 16, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

/// Tokens of the code-length code: (symbol, extra value, extra bits).
fn tokenize(lens: &[u8]) -> Vec<(usize, u32, u32)> {
    let mut t = Vec::new();
    let mut i = 0;
    while i < lens.len() {
        let v = lens[i];
        let mut j = i;
        while j < lens.len() && lens[j] == v {
            j += 1;
        }
        let run = j - i;
        if v == 0 {
            let mut z = run;
            while z > 0 {
                if z >= 11 {
                    let k = z.min(138);
                    t.push((18, (k - 11) as u32, 7));
                    z -= k;
                } else if z >= 3 {
                    t.push((17, (z - 3) as u32, 3));
                    z = 0;
                } else {
                    t.push((0, 0, 0));
                    z -= 1;
                }
            }
        } else {
            t.push((v as usize, 0, 0));
            let mut rem = run - 1;
            while rem >= 3 {
                let k = rem.min(6);
                t.push((16, (k - 3) as u32, 2));
                rem -= k;
            }
            while rem > 0 {
                t.push((v as usize, 0, 0));
                rem -= 1;
            }
        }
        i = j;
    }
    t
}

/// Writes the prefix code for `counts` (alphabet size = `counts.len()`) and returns it ready for the pixel data.
fn write_code(bw: &mut BitWriter, counts: &[u32]) -> Result<Code, String> {
    let n = counts.len();
    let used: Vec<usize> = (0..n).filter(|&i| counts[i] > 0).collect();
    if used.len() <= 2 && used.iter().all(|&s| s < 256) {
        // simple code: 1 symbol (0 bits per symbol) or 2 symbols (1 bit each); an unused alphabet gets the symbol 0
        let (s0, s1) = (used.first().copied().unwrap_or(0), used.get(1).copied());
        bw.put(1, 1);
        bw.put(if s1.is_some() { 1 } else { 0 }, 1);
        if s0 > 1 {
            bw.put(1, 1);
            bw.put(s0 as u32, 8);
        } else {
            bw.put(0, 1);
            bw.put(s0 as u32, 1);
        }
        let mut lens = vec![0u8; n];
        lens[s0] = 1;
        if let Some(s) = s1 {
            bw.put(s as u32, 8);
            lens[s] = 1;
        }
        return Ok(Code::from_lens(lens, s1.is_none()));
    }
    let lens = build_lengths(counts, 15);
    let toks = tokenize(&lens);
    let mut cl_counts = [0u32; 19];
    for t in &toks {
        cl_counts[t.0] += 1;
    }
    if cl_counts.iter().filter(|&&c| c > 0).count() < 2 {
        return Err("Could not write the video frame (internal code table).".into());
    }
    let cl_lens = build_lengths(&cl_counts, 7);
    let cl = Code::from_lens(cl_lens.clone(), false);
    bw.put(0, 1);
    let mut last = 0;
    for (i, &s) in CL_ORDER.iter().enumerate() {
        if cl_lens[s] != 0 {
            last = i;
        }
    }
    let num = (last + 1).max(4);
    bw.put((num - 4) as u32, 4);
    for &s in CL_ORDER.iter().take(num) {
        bw.put(cl_lens[s] as u32, 3);
    }
    bw.put(0, 1); // max_symbol: use the whole alphabet
    for t in &toks {
        cl.put(bw, t.0);
        if t.2 > 0 {
            bw.put(t.1, t.2);
        }
    }
    Ok(Code::from_lens(lens, false))
}

/// The VP8L bitstream of one frame (the payload of a `VP8L` chunk).
pub fn encode_vp8l(f: &Frame) -> Result<Vec<u8>, String> {
    let (w, h) = (f.width as usize, f.height as usize);
    if w == 0 || h == 0 || w > 16384 || h > 16384 || f.rgb.len() != w * h * 3 {
        return Err("The video frame has the wrong size.".into());
    }
    // subtract green: red and blue lose the green value (mod 256); keep (g, r, b) per pixel
    let mut px: Vec<[u8; 3]> = Vec::with_capacity(w * h);
    let mut cg = vec![0u32; 280];
    let mut cr = vec![0u32; 256];
    let mut cb = vec![0u32; 256];
    for p in f.rgb.chunks_exact(3) {
        let g = p[1];
        let r = p[0].wrapping_sub(g);
        let b = p[2].wrapping_sub(g);
        cg[g as usize] += 1;
        cr[r as usize] += 1;
        cb[b as usize] += 1;
        px.push([g, r, b]);
    }
    let mut ca = vec![0u32; 256];
    ca[255] = (w * h) as u32; // alpha is always opaque
    let cd = vec![0u32; 40];
    let mut bw = BitWriter::new();
    bw.put(0x2F, 8);
    bw.put((w - 1) as u32, 14);
    bw.put((h - 1) as u32, 14);
    bw.put(0, 1); // alpha_is_used = 0
    bw.put(0, 3); // version
    bw.put(1, 1); // a transform follows
    bw.put(2, 2); // subtract green
    bw.put(0, 1); // no more transforms
    bw.put(0, 1); // no colour cache
    bw.put(0, 1); // one prefix-code group (no meta prefix image)
    let green = write_code(&mut bw, &cg)?;
    let red = write_code(&mut bw, &cr)?;
    let blue = write_code(&mut bw, &cb)?;
    let alpha = write_code(&mut bw, &ca)?;
    let _dist = write_code(&mut bw, &cd)?;
    for p in &px {
        green.put(&mut bw, p[0] as usize);
        if plant(8) {
            // planted: red and blue written with each other's code
            blue.put(&mut bw, p[1] as usize);
            red.put(&mut bw, p[2] as usize);
        } else {
            red.put(&mut bw, p[1] as usize);
            blue.put(&mut bw, p[2] as usize);
        }
        alpha.put(&mut bw, 255);
    }
    Ok(bw.finish())
}

/// A RIFF chunk: fourcc, little-endian size, data, one zero pad byte when the size is odd.
fn chunk(out: &mut Vec<u8>, fourcc: &[u8; 4], data: &[u8]) {
    out.extend_from_slice(fourcc);
    out.extend_from_slice(&(data.len() as u32).to_le_bytes());
    out.extend_from_slice(data);
    if data.len() % 2 == 1 {
        out.push(0);
    }
}

fn le24(v: u32) -> [u8; 3] {
    [(v & 0xFF) as u8, ((v >> 8) & 0xFF) as u8, ((v >> 16) & 0xFF) as u8]
}

/// The duration of one frame in milliseconds (the ANMF unit): `round(1000 / fps)`, at least 1.
pub fn frame_ms(fps: u32) -> u32 {
    ((1000 + fps / 2) / fps).max(1)
}

/// Writes the clip as an animated lossless WebP. The caller validated the frames (`super::validate`).
pub fn write(frames: &[Frame], fps: u32) -> Result<Vec<u8>, String> {
    let (w, h) = (frames[0].width, frames[0].height);
    let mut body = Vec::new();
    body.extend_from_slice(b"WEBP");
    // VP8X: flags (animation bit), 3 reserved bytes, canvas width - 1, canvas height - 1 (24 bits each)
    let mut vp8x = vec![0x02, 0, 0, 0];
    vp8x.extend_from_slice(&le24(w - 1));
    vp8x.extend_from_slice(&le24(h - 1));
    chunk(&mut body, b"VP8X", &vp8x);
    // ANIM: background colour (B, G, R, A), loop count (0 = forever)
    let mut anim = vec![0, 0, 0, 0];
    anim.extend_from_slice(&(if plant(7) { 1u16 } else { 0u16 }).to_le_bytes());
    chunk(&mut body, b"ANIM", &anim);
    let dur = if plant(6) { fps } else { frame_ms(fps) };
    for f in frames {
        let v = encode_vp8l(f)?;
        let mut anmf = Vec::with_capacity(v.len() + 32);
        anmf.extend_from_slice(&le24(0)); // x / 2
        anmf.extend_from_slice(&le24(0)); // y / 2
        anmf.extend_from_slice(&le24(w - 1));
        anmf.extend_from_slice(&le24(h - 1));
        anmf.extend_from_slice(&le24(dur));
        anmf.push(0x02); // reserved 0, blending method 1 (do not blend), disposal 0 (none)
        chunk(&mut anmf, b"VP8L", &v);
        chunk(&mut body, b"ANMF", &anmf);
    }
    if body.len() as u64 > u32::MAX as u64 - 8 {
        return Err("The video is too large for a WebP file.".into());
    }
    let mut out = Vec::with_capacity(body.len() + 8);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(body.len() as u32).to_le_bytes());
    out.extend_from_slice(&body);
    Ok(out)
}
