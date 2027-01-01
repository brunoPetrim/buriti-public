//! Weight access for the image engine: one memory-mapped `.safetensors` file, tensors read by name, rows converted to f32
//! on the fly (f16 / bf16 / f32). Nothing here expands a whole model: callers convert one tile at a time.
//!
//! The header is parsed by the project's hardened reader (`hfmodel::safetensors::parse_header`): every number is bounds
//! checked, a malformed file is an error, never a panic.

use std::{borrow::Cow, collections::HashMap, fs::File, path::Path};

use memmap2::Mmap;

use crate::hfmodel::safetensors::{parse_header, StDtype};
use crate::native::quant::f16_to_f32;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum WDtype {
    F32,
    F16,
    BF16,
}

impl WDtype {
    pub fn size(self) -> usize {
        match self {
            WDtype::F32 => 4,
            _ => 2,
        }
    }
}

/// A tensor view: dtype, shape and the little-endian bytes (borrowed from the mmap, or owned in tests).
#[derive(Clone)]
pub struct WTensor<'a> {
    pub dtype: WDtype,
    pub shape: Vec<usize>,
    bytes: Cow<'a, [u8]>,
}

#[inline(always)]
fn bf16_to_f32(h: u16) -> f32 {
    f32::from_bits((h as u32) << 16)
}

/// f32 -> f16, round to nearest even (handles subnormals, overflow to inf, NaN).
pub fn f32_to_f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32;
    let man = b & 0x7f_ffff;
    if exp == 0xff {
        return sign | 0x7c00 | if man != 0 { 0x200 } else { 0 };
    }
    let e = exp - 127 + 15;
    if e >= 31 {
        return sign | 0x7c00;
    }
    if e <= 0 {
        if e < -10 {
            return sign;
        }
        let m = man | 0x80_0000;
        let shift = (14 - e) as u32;
        let mut h = m >> shift;
        let rem = m & ((1 << shift) - 1);
        let half = 1 << (shift - 1);
        if rem > half || (rem == half && (h & 1) == 1) {
            h += 1;
        }
        return sign | h as u16;
    }
    let mut h = ((e as u32) << 10) | (man >> 13);
    let rem = man & 0x1fff;
    if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
        h += 1; // may carry into the exponent: correct (rounds up to the next binade or to inf)
    }
    sign | h as u16
}

/// f32 -> bf16, round to nearest even.
pub fn f32_to_bf16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    if (b & 0x7fff_ffff) > 0x7f80_0000 {
        return ((b >> 16) | 0x40) as u16; // NaN stays NaN
    }
    let r = 0x7fff + ((b >> 16) & 1);
    ((b.wrapping_add(r)) >> 16) as u16
}

impl<'a> WTensor<'a> {
    fn checked(dtype: WDtype, shape: Vec<usize>, bytes: Cow<'a, [u8]>) -> Result<WTensor<'a>, String> {
        let n = shape.iter().try_fold(1usize, |a, d| a.checked_mul(*d)).ok_or("tensor shape overflows")?;
        if n.checked_mul(dtype.size()) != Some(bytes.len()) {
            return Err("tensor byte size does not match its shape".into());
        }
        Ok(WTensor { dtype, shape, bytes })
    }

    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    /// Same bytes under another shape (a 1x1 convolution weight `[o,i,1,1]` read as a linear weight `[o,i]`).
    pub fn reshaped(&self, shape: &[usize]) -> Result<WTensor<'_>, String> {
        if shape.iter().product::<usize>() != self.numel() {
            return Err(format!("cannot view {:?} as {:?}", self.shape, shape));
        }
        Ok(WTensor { dtype: self.dtype, shape: shape.to_vec(), bytes: Cow::Borrowed(&self.bytes[..]) })
    }

    pub fn from_f32(shape: &[usize], data: &[f32]) -> WTensor<'static> {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
        WTensor { dtype: WDtype::F32, shape: shape.to_vec(), bytes: Cow::Owned(bytes) }
    }

    pub fn from_f16(shape: &[usize], data: &[f32]) -> WTensor<'static> {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        let bytes: Vec<u8> = data.iter().flat_map(|v| f32_to_f16_bits(*v).to_le_bytes()).collect();
        WTensor { dtype: WDtype::F16, shape: shape.to_vec(), bytes: Cow::Owned(bytes) }
    }

    pub fn from_bf16(shape: &[usize], data: &[f32]) -> WTensor<'static> {
        assert_eq!(shape.iter().product::<usize>(), data.len());
        let bytes: Vec<u8> = data.iter().flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes()).collect();
        WTensor { dtype: WDtype::BF16, shape: shape.to_vec(), bytes: Cow::Owned(bytes) }
    }

    /// Elements `start..start + out.len()` as f32 (out of range is a programming error of the caller: ops check shapes first).
    pub fn read_f32(&self, start: usize, out: &mut [f32]) {
        let n = out.len();
        match self.dtype {
            WDtype::F32 => {
                for (o, c) in out.iter_mut().zip(self.bytes[start * 4..(start + n) * 4].chunks_exact(4)) {
                    *o = f32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                }
            }
            WDtype::F16 => {
                for (o, c) in out.iter_mut().zip(self.bytes[start * 2..(start + n) * 2].chunks_exact(2)) {
                    *o = f16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
            WDtype::BF16 => {
                for (o, c) in out.iter_mut().zip(self.bytes[start * 2..(start + n) * 2].chunks_exact(2)) {
                    *o = bf16_to_f32(u16::from_le_bytes([c[0], c[1]]));
                }
            }
        }
    }

    pub fn to_f32(&self) -> Vec<f32> {
        let mut v = vec![0f32; self.numel()];
        self.read_f32(0, &mut v);
        v
    }
}

enum Store {
    Mapped { map: Mmap, tensors: HashMap<String, (WDtype, Vec<usize>, usize, usize)> },
    Memory(HashMap<String, WTensor<'static>>),
}

pub struct Weights {
    store: Store,
}

fn map_dtype(d: StDtype) -> Option<WDtype> {
    match d {
        StDtype::F32 => Some(WDtype::F32),
        StDtype::F16 => Some(WDtype::F16),
        StDtype::BF16 => Some(WDtype::BF16),
        _ => None,
    }
}

impl Weights {
    /// Opens one `.safetensors` file (a folder is accepted when it holds exactly one such file).
    pub fn open(path: &Path) -> Result<Weights, String> {
        let mut path = path.to_path_buf();
        if path.is_dir() {
            let mut files: Vec<_> = std::fs::read_dir(&path)
                .map_err(|e| format!("cannot read the folder: {e}"))?
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && p.extension().is_some_and(|x| x.eq_ignore_ascii_case("safetensors")))
                .collect();
            if files.len() != 1 {
                return Err(format!("the folder must hold exactly one .safetensors file (found {})", files.len()));
            }
            path = files.remove(0);
        }
        crate::native::readahead::before_use(&path); // a75: read in order before the engine walks the mapping
        let file = File::open(&path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        let len = file.metadata().map(|m| m.len()).unwrap_or(0);
        if len < 8 {
            return Err("safetensors file truncated".into());
        }
        // SAFETY: read only; a file truncated by someone else during use is the same accepted risk as for the GGUF mmap.
        let map = unsafe { Mmap::map(&file) }.map_err(|e| format!("mmap: {e}"))?;
        let mut tensors = HashMap::new();
        for t in parse_header(&map, 0)? {
            if let Some(d) = map_dtype(t.dtype) {
                tensors.insert(t.name.clone(), (d, t.shape.clone(), t.begin, t.end));
            }
        }
        Ok(Weights { store: Store::Mapped { map, tensors } })
    }

    pub fn from_tensors(list: Vec<(String, WTensor<'static>)>) -> Weights {
        Weights { store: Store::Memory(list.into_iter().collect()) }
    }

    pub fn names(&self) -> Vec<String> {
        match &self.store {
            Store::Mapped { tensors, .. } => tensors.keys().cloned().collect(),
            Store::Memory(m) => m.keys().cloned().collect(),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        match &self.store {
            Store::Mapped { tensors, .. } => tensors.contains_key(name),
            Store::Memory(m) => m.contains_key(name),
        }
    }

    pub fn get(&self, name: &str) -> Result<WTensor<'_>, String> {
        match &self.store {
            Store::Mapped { map, tensors } => {
                let (d, shape, b, e) = tensors.get(name).ok_or_else(|| format!("missing weight tensor {name}"))?;
                let bytes = map.get(*b..*e).ok_or_else(|| format!("tensor {name} lies outside its file"))?;
                WTensor::checked(*d, shape.clone(), Cow::Borrowed(bytes))
            }
            Store::Memory(m) => m.get(name).cloned().ok_or_else(|| format!("missing weight tensor {name}")),
        }
    }

    /// Shape of a tensor without touching its bytes.
    pub fn shape(&self, name: &str) -> Option<Vec<usize>> {
        match &self.store {
            Store::Mapped { tensors, .. } => tensors.get(name).map(|t| t.1.clone()),
            Store::Memory(m) => m.get(name).map(|t| t.shape.clone()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hfmodel::safetensors::{write_safetensors, StDtype};

    #[test]
    fn f16_bf16_roundtrip_and_rounding() {
        for v in [0.0f32, 1.0, -1.0, 0.5, 3.14159, 65504.0, 1e-5, -2.5e-7, 123.456] {
            let h = f16_to_f32(f32_to_f16_bits(v));
            let tol = (v.abs() * 1e-3).max(6e-8);
            assert!((h - v).abs() <= tol, "{v} -> {h}");
            let b = bf16_to_f32(f32_to_bf16_bits(v));
            assert!((b - v).abs() <= v.abs() * 8e-3 + 1e-30, "{v} -> {b}");
        }
        assert_eq!(f32_to_f16_bits(1e9), 0x7c00); // overflow -> inf
        assert_eq!(f16_to_f32(f32_to_f16_bits(1.0)), 1.0);
        // round to nearest even at the tie: 1 + 2^-11 is halfway between 1.0 and 1+2^-10
        assert_eq!(f32_to_f16_bits(1.0 + 1.0 / 2048.0), f32_to_f16_bits(1.0));
        assert!(f32_to_f16_bits(f32::NAN) & 0x3ff != 0);
    }

    fn tmp(name: &str) -> std::path::PathBuf {
        let d = std::env::temp_dir().join(format!("buriti-ig1-{}-{name}", std::process::id()));
        let _ = std::fs::remove_file(&d);
        d
    }

    #[test]
    fn open_reads_dtypes_and_rejects_garbage() {
        let a: Vec<f32> = (0..6).map(|i| i as f32 * 0.25).collect();
        let a16: Vec<u8> = a.iter().flat_map(|v| f32_to_f16_bits(*v).to_le_bytes()).collect();
        let a32: Vec<u8> = a.iter().flat_map(|v| v.to_le_bytes()).collect();
        let abf: Vec<u8> = a.iter().flat_map(|v| f32_to_bf16_bits(*v).to_le_bytes()).collect();
        let p = tmp("w.safetensors");
        write_safetensors(&p, &[("a16", StDtype::F16, &[2, 3], &a16), ("a32", StDtype::F32, &[6], &a32), ("abf", StDtype::BF16, &[3, 2], &abf)], None);
        let w = Weights::open(&p).unwrap();
        assert!(w.has("a16") && !w.has("zz"));
        for n in ["a16", "a32", "abf"] {
            assert_eq!(w.get(n).unwrap().to_f32(), a, "{n}");
        }
        assert_eq!(w.get("a16").unwrap().shape, vec![2, 3]);
        let mut part = [0f32; 2];
        w.get("a16").unwrap().read_f32(2, &mut part);
        assert_eq!(part, [0.5, 0.75]);
        assert!(w.get("zz").err().unwrap().contains("zz"));
        // truncated file: error, not a panic
        let bytes = std::fs::read(&p).unwrap();
        for cut in [0usize, 4, 9, bytes.len() / 2, bytes.len() - 1] {
            let q = tmp("cut.safetensors");
            std::fs::write(&q, &bytes[..cut]).unwrap();
            assert!(Weights::open(&q).is_err(), "cut {cut}");
            let _ = std::fs::remove_file(&q);
        }
        // garbage header length
        let q = tmp("bad.safetensors");
        std::fs::write(&q, [0xffu8; 64]).unwrap();
        assert!(Weights::open(&q).is_err());
        let _ = std::fs::remove_file(&q);
        let _ = std::fs::remove_file(&p);
    }

    #[test]
    fn in_memory_weights() {
        let w = Weights::from_tensors(vec![("x".into(), WTensor::from_f32(&[2], &[1.0, 2.0]))]);
        assert_eq!(w.get("x").unwrap().to_f32(), vec![1.0, 2.0]);
        assert!(w.get("y").is_err());
    }
}
