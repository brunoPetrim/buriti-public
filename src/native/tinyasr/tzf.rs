//! The model file of a TinyASR pack: `<pack>.tzf.gz`, the gzip of a TZF file.
//!
//! Layout (little endian), as `train/support/export_tzf2.py` of the model repository writes it and `train/model_io.py` and
//! `src/model.rs` of the library read it: the mark `TZF3`; the integer settings (u32 count, then u16 length + name and an i32); the
//! text settings (u32 count, then two u16 length + text); the tensors (u32 count; each: u16 length + name, u8 kind, u8 number of
//! dimensions, a u32 per dimension, and for kind 1 also u8 bits, u32 group and u8 scale type; zeros up to a multiple of 4; the
//! data); the pieces of the vocabulary (u32 count, u16 length + text each).
//!
//! Data of kind 0: f32 values. Kind 1: integer codes for `rows x padded row` (rows = the first dimension, the row = the product of
//! the others rounded up to a multiple of `group`), 8 bits = one i8 each, 4 bits = two per byte, the low half first, code + 8; zeros
//! up to a multiple of 4; then one scale for each group of every row, f16 (scale type 1) or f32 (0). A weight is its code times the
//! scale of its group.
//!
//! Every weight is expanded to f32 here (correctness before speed in this first version). Every size is checked against the bytes
//! that are really there: a damaged file is an error, never a panic and never a huge allocation.

use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

use super::plant;

/// The largest model file read (the packs are 30 to 40 MB).
const MAX_FILE: u64 = 256 << 20;
/// The largest file after gzip (the packs are about 40 MB there).
const MAX_PLAIN: u64 = 512 << 20;

/// One tensor, as f32 values in the order of the file (row major).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Tensor {
    pub dims: Vec<usize>,
    pub data: Vec<f32>,
}

pub(super) struct Tzf {
    pub cfg: BTreeMap<String, i32>,
    pub text: BTreeMap<String, String>,
    pub pieces: Vec<String>,
    t: BTreeMap<String, Tensor>,
}

impl std::fmt::Debug for Tzf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tzf({} settings, {} tensors, {} pieces)", self.cfg.len(), self.t.len(), self.pieces.len())
    }
}

fn truncated() -> String {
    "the model file ends too early".to_string()
}

fn bad(what: &str) -> String {
    format!("the model file is damaged: {what}")
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).filter(|&e| e <= self.b.len()).ok_or_else(truncated)?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8, String> {
        Ok(self.take(1)?[0])
    }

    fn u16(&mut self) -> Result<usize, String> {
        let b = self.take(2)?;
        Ok(u16::from_le_bytes([b[0], b[1]]) as usize)
    }

    fn u32(&mut self) -> Result<usize, String> {
        let b = self.take(4)?;
        usize::try_from(u32::from_le_bytes([b[0], b[1], b[2], b[3]])).map_err(|_| bad("a count does not fit this machine"))
    }

    fn i32(&mut self) -> Result<i32, String> {
        let b = self.take(4)?;
        Ok(i32::from_le_bytes([b[0], b[1], b[2], b[3]]))
    }

    fn text(&mut self) -> Result<String, String> {
        let n = self.u16()?;
        String::from_utf8(self.take(n)?.to_vec()).map_err(|_| bad("a name is not UTF-8"))
    }

    fn align4(&mut self) -> Result<(), String> {
        self.take((4 - self.p % 4) % 4).map(|_| ())
    }
}

/// 2^k for k in -126..=127, exactly.
fn pow2(k: i32) -> f32 {
    f32::from_bits(((k + 127) as u32) << 23)
}

/// The value of an IEEE half.
pub(super) fn half(h: u16) -> f32 {
    let sign = if h & 0x8000 != 0 { -1.0f32 } else { 1.0 };
    let e = i32::from((h >> 10) & 31);
    let m = f32::from(h & 1023);
    sign * match e {
        0 => m * pow2(-24),
        31 => {
            if m == 0.0 {
                f32::INFINITY
            } else {
                f32::NAN
            }
        }
        _ => (1.0 + m / 1024.0) * pow2(e - 15),
    }
}

fn f32s(raw: &[u8]) -> Vec<f32> {
    raw.chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// The bytes of a `.tzf` or `.tzf.gz` file (told apart by the gzip mark, not by the name).
pub(super) fn read_file(path: &Path) -> Result<Vec<u8>, String> {
    let f = std::fs::File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut raw = Vec::new();
    f.take(MAX_FILE + 1).read_to_end(&mut raw).map_err(|e| format!("{}: {e}", path.display()))?;
    if raw.len() as u64 > MAX_FILE {
        return Err(format!("the model file is larger than {} MB", MAX_FILE >> 20));
    }
    gunzip(raw, MAX_PLAIN)
}

/// `raw` itself, or what it holds when it is a gzip (at most `limit` bytes: more is an error).
pub(super) fn gunzip(raw: Vec<u8>, limit: u64) -> Result<Vec<u8>, String> {
    if raw.len() < 2 || raw[0] != 0x1f || raw[1] != 0x8b {
        return Ok(raw);
    }
    let mut plain = Vec::new();
    flate2::read::GzDecoder::new(raw.as_slice()).take(limit + 1).read_to_end(&mut plain).map_err(|e| format!("the model file does not unpack: {e}"))?;
    if plain.len() as u64 > limit {
        return Err(format!("the model file unpacks to more than {} MB", limit >> 20));
    }
    Ok(plain)
}

impl Tzf {
    pub fn parse(b: &[u8]) -> Result<Tzf, String> {
        let mut r = Cur { b, p: 0 };
        let magic: [u8; 4] = r.take(4)?.try_into().map_err(|_| truncated())?;
        match &magic {
            b"TZF3" => {}
            // the same layout with rules this version does not have (1 and 2: no text settings; 4: a language vector in the decoder;
            // 5: another block rule; 6: units inside words; 7: thresholds of the voice detection)
            b"TZF1" | b"TZF2" | b"TZF4" | b"TZF5" | b"TZF6" | b"TZF7" => {
                return Err(format!("this is a {} file, and this version reads TZF3 packs only", String::from_utf8_lossy(&magic)));
            }
            _ => return Err("this is not a TinyASR model file (it does not start with TZF)".to_string()),
        }
        let mut cfg = BTreeMap::new();
        for _ in 0..r.u32()? {
            let k = r.text()?;
            let v = r.i32()?;
            if cfg.insert(k, v).is_some() {
                return Err(bad("a setting is there twice"));
            }
        }
        let mut text = BTreeMap::new();
        for _ in 0..r.u32()? {
            let k = r.text()?;
            let v = r.text()?;
            if text.insert(k, v).is_some() {
                return Err(bad("a text setting is there twice"));
            }
        }
        let mut t = BTreeMap::new();
        for _ in 0..r.u32()? {
            let name = r.text()?;
            let tensor = read_tensor(&mut r).map_err(|e| format!("{e} (tensor {name})"))?;
            if t.insert(name, tensor).is_some() {
                return Err(bad("a tensor is there twice"));
            }
        }
        let mut pieces = Vec::new();
        for _ in 0..r.u32()? {
            pieces.push(r.text()?);
        }
        if r.p != b.len() && !plant(5) {
            return Err(bad("there are bytes after the vocabulary"));
        }
        Ok(Tzf { cfg, text, pieces, t })
    }

    /// A setting, which must lie in `lo..=hi`.
    pub fn setting(&self, k: &str, lo: usize, hi: usize) -> Result<usize, String> {
        let v = *self.cfg.get(k).ok_or_else(|| format!("the model file has no setting {k}"))?;
        usize::try_from(v).ok().filter(|v| (lo..=hi).contains(v)).ok_or_else(|| format!("the setting {k} of the model file is out of range ({v})"))
    }

    pub fn has(&self, k: &str) -> bool {
        self.t.contains_key(k)
    }

    /// Is there a tensor whose name starts with `prefix`?
    pub fn has_prefix(&self, prefix: &str) -> bool {
        self.t.range(prefix.to_string()..).next().is_some_and(|(k, _)| k.starts_with(prefix))
    }

    /// The tensor, taken out of the file (each is used once).
    pub fn take(&mut self, k: &str) -> Result<Tensor, String> {
        self.t.remove(k).ok_or_else(|| format!("the model file has no tensor {k}"))
    }

    /// A tensor of exactly `n` values, whatever its shape.
    pub fn vec(&mut self, k: &str, n: usize) -> Result<Vec<f32>, String> {
        let t = self.take(k)?;
        if t.data.len() != n {
            return Err(format!("the tensor {k} has {} values, not {n}", t.data.len()));
        }
        Ok(t.data)
    }

    pub fn scalar(&mut self, k: &str) -> Result<f32, String> {
        Ok(self.vec(k, 1)?[0])
    }

    /// A tensor read as rows: the first dimension (which must be `rows` when given) by the product of the others, which must be `cols`.
    pub fn rows(&mut self, k: &str, rows: Option<usize>, cols: usize) -> Result<(usize, Vec<f32>), String> {
        let t = self.take(k)?;
        let n = t.dims.first().copied().unwrap_or(0);
        if n == 0 || cols == 0 || rows.is_some_and(|r| r != n) || t.data.len() != n * cols {
            return Err(format!("the tensor {k} has the shape {:?}, which is not {} x {cols}", t.dims, rows.map_or("n".to_string(), |r| r.to_string())));
        }
        Ok((n, t.data))
    }

    #[cfg(test)]
    pub fn get(&self, k: &str) -> &Tensor {
        self.t.get(k).unwrap_or_else(|| panic!("no tensor {k}"))
    }
}

fn read_tensor(r: &mut Cur) -> Result<Tensor, String> {
    let kind = r.u8()?;
    let nd = usize::from(r.u8()?);
    let mut dims = Vec::new();
    let mut n = 1usize;
    for _ in 0..nd {
        let d = r.u32()?;
        if d == 0 {
            return Err(bad("a dimension is zero"));
        }
        n = n.checked_mul(d).ok_or_else(|| bad("the shape is too large"))?;
        dims.push(d);
    }
    let data = match kind {
        0 => {
            r.align4()?;
            f32s(r.take(n.checked_mul(4).ok_or_else(|| bad("the shape is too large"))?)?)
        }
        1 => {
            let (bits, group, scale_type) = (r.u8()?, r.u32()?, r.u8()?);
            if dims.is_empty() || group == 0 || !matches!(bits, 4 | 8) || scale_type > 1 {
                return Err(bad("unknown integer storage"));
            }
            r.align4()?;
            let rows = dims[0];
            let cols = n / rows;
            let row = cols.div_ceil(group).checked_mul(group).ok_or_else(|| bad("the shape is too large"))?;
            let total = rows.checked_mul(row).ok_or_else(|| bad("the shape is too large"))?;
            let raw = r.take(if bits == 8 { total } else { total.div_ceil(2) })?;
            r.align4()?;
            let per_row = row / group;
            let sraw = r.take((rows * per_row).checked_mul(if scale_type == 1 { 2 } else { 4 }).ok_or_else(|| bad("the shape is too large"))?)?;
            let scale: Vec<f32> = if scale_type == 1 { sraw.chunks_exact(2).map(|c| half(u16::from_le_bytes([c[0], c[1]]))).collect() } else { f32s(sraw) };
            let mut out = Vec::with_capacity(n);
            for y in 0..rows {
                for c in 0..cols {
                    let i = if plant(4) { y * cols + c } else { y * row + c };
                    let code = if bits == 8 {
                        f32::from(raw[i] as i8)
                    } else {
                        let byte = raw[i / 2];
                        let low = (i % 2 == 0) != plant(1);
                        f32::from(if low { byte & 15 } else { byte >> 4 }) - if plant(2) { 7.0 } else { 8.0 }
                    };
                    out.push(code * scale[y * per_row + if plant(3) { 0 } else { c / group }]);
                }
            }
            out
        }
        _ => return Err(bad("unknown tensor storage")),
    };
    if data.iter().any(|v| !v.is_finite()) {
        return Err(bad("a weight is not a number"));
    }
    Ok(Tensor { dims, data })
}

/// A writer of the same format, for the tests: it makes the tiny synthetic packs.
#[cfg(test)]
pub(super) mod write {
    use crate::native::f16::f32_to_f16;

    use super::half;

    pub enum Data {
        F32(Vec<f32>),
        /// codes of `rows x padded row` (the padding included) and one scale for each group of every row
        Codes { bits: u8, group: usize, half_scales: bool, codes: Vec<i8>, scales: Vec<f32> },
    }

    #[derive(Default)]
    pub struct Writer {
        pub magic: Option<[u8; 4]>,
        pub cfg: Vec<(String, i32)>,
        pub text: Vec<(String, String)>,
        pub tensors: Vec<(String, Vec<usize>, Data)>,
        pub pieces: Vec<String>,
    }

    /// The exporter's rounding (`quant` of export_tzf2.py): `group` 0 = one f32 scale for the row, else one f16 scale for each `group`
    /// weights of the row, the row completed with zeros. `bits` 4 or 8.
    pub fn quantize(w: &[f32], rows: usize, bits: u8, group: usize) -> Data {
        let q = f32::from((1u8 << (bits - 1)) - 1);
        let cols = w.len() / rows;
        let g = if group == 0 { cols } else { group };
        let row = cols.div_ceil(g) * g;
        let (mut codes, mut scales) = (Vec::with_capacity(rows * row), Vec::new());
        for y in 0..rows {
            let mut padded = w[y * cols..(y + 1) * cols].to_vec();
            padded.resize(row, 0.0);
            for part in padded.chunks(g) {
                let s = (part.iter().fold(0f32, |m, v| m.max(v.abs())) / q).max(1e-12);
                let s = if group == 0 { s } else { half(f32_to_f16(s)) };
                scales.push(s);
                codes.extend(part.iter().map(|v| if s > 0.0 { (v / s).round_ties_even().clamp(-q, q) as i8 } else { 0 }));
            }
        }
        Data::Codes { bits, group: g, half_scales: group != 0, codes, scales }
    }

    fn name(out: &mut Vec<u8>, s: &str) {
        out.extend((s.len() as u16).to_le_bytes());
        out.extend(s.as_bytes());
    }

    fn align(out: &mut Vec<u8>) {
        while out.len() % 4 != 0 {
            out.push(0);
        }
    }

    impl Writer {
        pub fn bytes(&self) -> Vec<u8> {
            let mut out = self.magic.unwrap_or(*b"TZF3").to_vec();
            out.extend((self.cfg.len() as u32).to_le_bytes());
            for (k, v) in &self.cfg {
                name(&mut out, k);
                out.extend(v.to_le_bytes());
            }
            out.extend((self.text.len() as u32).to_le_bytes());
            for (k, v) in &self.text {
                name(&mut out, k);
                name(&mut out, v);
            }
            out.extend((self.tensors.len() as u32).to_le_bytes());
            for (k, dims, data) in &self.tensors {
                name(&mut out, k);
                out.push(u8::from(matches!(data, Data::Codes { .. })));
                out.push(dims.len() as u8);
                for d in dims {
                    out.extend((*d as u32).to_le_bytes());
                }
                match data {
                    Data::F32(v) => {
                        align(&mut out);
                        v.iter().for_each(|v| out.extend(v.to_le_bytes()));
                    }
                    Data::Codes { bits, group, half_scales, codes, scales } => {
                        out.push(*bits);
                        out.extend((*group as u32).to_le_bytes());
                        out.push(u8::from(*half_scales));
                        align(&mut out);
                        if *bits == 4 {
                            for pair in codes.chunks(2) {
                                let nib = |c: i8| (i16::from(c) + 8) as u8;
                                out.push(nib(pair[0]) | pair.get(1).map_or(0, |&c| nib(c) << 4));
                            }
                        } else {
                            out.extend(codes.iter().map(|&c| c as u8));
                        }
                        align(&mut out);
                        for s in scales {
                            if *half_scales {
                                out.extend(f32_to_f16(*s).to_le_bytes());
                            } else {
                                out.extend(s.to_le_bytes());
                            }
                        }
                    }
                }
            }
            out.extend((self.pieces.len() as u32).to_le_bytes());
            for p in &self.pieces {
                name(&mut out, p);
            }
            out
        }
    }
}
