//! Weights of the Wan DiT: a small GGUF reader of its own, a borrowed tensor view, and the quantised matrix product.
//!
//! Why a reader of its own: the community GGUF of Wan 2.2 TI2V-5B (QuantStack) stores `patch_embedding.weight` as a FIVE
//! dimensional tensor `[2,2,1,48,3072]` (header read on 2026-12-18, see the report), and the language-model reader
//! (`native::gguf`) refuses more than four dimensions on purpose. The LLM path is not touched; this reader accepts up to
//! eight dimensions, checks every number and never panics on a malformed file.
//!
//! Dimension order: GGUF lists the dimensions fastest-first (`ne0` = the row length). The views here use the PyTorch order
//! (reversed), so a linear weight is `[out, in]` and a Conv3d weight is `[out, in, kt, kh, kw]`.
//!
//! Matrices stay quantised in the (mapped) file; `linear` dequantises 64 output rows at a time into f32 and runs the
//! register-blocked matrix product of the image engine (`gemm_serial`). Activations are always f32.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

use memmap2::Mmap;
use rayon::prelude::*;

use crate::imagegen::ops::gemm_serial;
use crate::native::gguf::Dtype;
use crate::native::quant::dequant_row;

// ---------------------------------------------------------------------------------------------------------------------
// planted bugs (tests only): BURITI_PLANT_A23_WANDIT=<n>, read once per process, always false in the program

#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A23_WANDIT").ok().and_then(|v| v.parse::<u32>().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[derive(Clone, Copy)]
pub(crate) struct SendPtr(pub *mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

pub(crate) fn cancelled(c: &AtomicBool) -> bool {
    c.load(Ordering::Relaxed)
}

// ---------------------------------------------------------------------------------------------------------------------
// the GGUF file

/// Every weight type the own engine can dequantise (the order only matters for the id lookup below).
const ALL_DTYPES: [Dtype; 30] = [
    Dtype::F32,
    Dtype::F16,
    Dtype::Q4_0,
    Dtype::Q5_0,
    Dtype::Q8_0,
    Dtype::Q4K,
    Dtype::Q6K,
    Dtype::Q4_1,
    Dtype::Q5_1,
    Dtype::Q5K,
    Dtype::BF16,
    Dtype::MXFP4,
    Dtype::Q1_0,
    Dtype::Q2_0,
    Dtype::PTQ1_0,
    Dtype::PQ2_0,
    Dtype::TQ1_0,
    Dtype::TQ2_0,
    Dtype::NVFP4,
    Dtype::Q2K,
    Dtype::Q3K,
    Dtype::IQ4NL,
    Dtype::IQ4XS,
    Dtype::IQ3XXS,
    Dtype::IQ3S,
    Dtype::IQ2XXS,
    Dtype::IQ2XS,
    Dtype::IQ2S,
    Dtype::IQ1S,
    Dtype::IQ1M,
];

pub(crate) fn dtype_from_ggml(id: u32) -> Option<Dtype> {
    ALL_DTYPES.iter().copied().find(|d| d.ggml_id() == id)
}

enum Backing {
    Map(Mmap),
    Owned(Vec<u8>),
}

impl std::ops::Deref for Backing {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            Backing::Map(m) => m,
            Backing::Owned(v) => v,
        }
    }
}

struct Info {
    dtype: Dtype,
    /// PyTorch order (reversed GGUF order)
    shape: Vec<usize>,
    offset: usize,
    len: usize,
}

/// A parsed Wan GGUF (header only is interpreted; the data stays in the mapping).
pub struct WanGguf {
    data: Backing,
    infos: HashMap<String, Info>,
    /// tensors whose ggml type this engine does not know (name -> type id): reported if one of them is needed
    unknown: HashMap<String, u32>,
    pub architecture: Option<String>,
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Cur<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).filter(|e| *e <= self.b.len()).ok_or("GGUF: the header ends early")?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }
    fn u64(&mut self) -> Result<u64, String> {
        let s = self.take(8)?;
        Ok(u64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()?;
        if n > 1 << 16 {
            return Err("GGUF: a string is too long".into());
        }
        Ok(String::from_utf8_lossy(self.take(n as usize)?).into_owned())
    }
    /// Skips (or reads, for the two keys we use) one metadata value of type `t`.
    fn value(&mut self, t: u32, depth: u32) -> Result<Option<MetaVal>, String> {
        let fixed = |n: usize, me: &mut Cur<'a>| me.take(n).map(|_| None);
        match t {
            0 | 1 | 7 => fixed(1, self),
            2 | 3 => fixed(2, self),
            4 | 5 | 6 => {
                let s = self.take(4)?;
                Ok(Some(MetaVal::U(u32::from_le_bytes([s[0], s[1], s[2], s[3]]) as u64)))
            }
            10 | 11 | 12 => fixed(8, self),
            8 => Ok(Some(MetaVal::S(self.string()?))),
            9 => {
                if depth > 1 {
                    return Err("GGUF: arrays nested too deep".into());
                }
                let et = self.u32()?;
                let n = self.u64()?;
                if n > self.b.len() as u64 {
                    return Err("GGUF: an array is longer than the file".into());
                }
                for _ in 0..n {
                    self.value(et, depth + 1)?;
                }
                Ok(None)
            }
            _ => Err(format!("GGUF: unknown metadata type {t}")),
        }
    }
}

enum MetaVal {
    U(u64),
    S(String),
}

impl WanGguf {
    pub fn open(path: &Path) -> Result<WanGguf, String> {
        crate::native::readahead::before_use(path); // a75: read in order before the transformer walks the mapping
        let f = File::open(path).map_err(|e| format!("cannot open {}: {e}", path.display()))?;
        // SAFETY: read-only mapping of a file the user chose; a concurrent truncation is the usual mmap caveat of the project.
        let m = unsafe { Mmap::map(&f) }.map_err(|e| format!("cannot map {}: {e}", path.display()))?;
        Self::parse(Backing::Map(m))
    }

    /// A GGUF held in memory (tests, converters).
    pub fn from_bytes(bytes: Vec<u8>) -> Result<WanGguf, String> {
        Self::parse(Backing::Owned(bytes))
    }

    fn parse(data: Backing) -> Result<WanGguf, String> {
        let mut c = Cur { b: &data, p: 0 };
        if c.take(4)? != b"GGUF" {
            return Err("not a GGUF file".into());
        }
        let ver = c.u32()?;
        if ver != 2 && ver != 3 {
            return Err(format!("GGUF version {ver} is not supported"));
        }
        let n_t = c.u64()?;
        let n_kv = c.u64()?;
        if n_t > 1 << 20 || n_kv > 1 << 20 {
            return Err("GGUF: implausible tensor or key count".into());
        }
        let mut align = 32u64;
        let mut architecture = None;
        for _ in 0..n_kv {
            let k = c.string()?;
            let t = c.u32()?;
            let v = c.value(t, 0)?;
            match (k.as_str(), v) {
                ("general.alignment", Some(MetaVal::U(a))) => align = a,
                ("general.architecture", Some(MetaVal::S(s))) => architecture = Some(s),
                _ => {}
            }
        }
        if align == 0 || align > 1 << 20 || !align.is_power_of_two() {
            return Err("GGUF: bad alignment".into());
        }
        let mut raw: Vec<(String, Vec<usize>, u32, u64)> = Vec::new();
        for _ in 0..n_t {
            let name = c.string()?;
            let nd = c.u32()?;
            if nd == 0 || nd > 8 {
                return Err(format!("GGUF: tensor {name} has {nd} dimensions"));
            }
            let mut dims = Vec::new();
            for _ in 0..nd {
                dims.push(c.u64()? as usize);
            }
            let ty = c.u32()?;
            let off = c.u64()?;
            raw.push((name, dims, ty, off));
        }
        let data_start = (c.p as u64).div_ceil(align).checked_mul(align).ok_or("GGUF: header too large")? as usize;
        let mut infos = HashMap::new();
        let mut unknown = HashMap::new();
        for (name, dims, ty, off) in raw {
            let Some(dtype) = dtype_from_ggml(ty) else {
                unknown.insert(name, ty);
                continue;
            };
            let (be, bb) = dtype.block();
            if dims.contains(&0) || dims[0] % be != 0 {
                return Err(format!("GGUF: tensor {name} has shape {dims:?} that does not tile into {be}-element blocks"));
            }
            let mut len = (dims[0] / be).checked_mul(bb).ok_or_else(|| format!("GGUF: tensor {name} is too large"))?;
            for d in &dims[1..] {
                len = len.checked_mul(*d).ok_or_else(|| format!("GGUF: tensor {name} is too large"))?;
            }
            let start = usize::try_from(off).ok().and_then(|o| o.checked_add(data_start)).ok_or("GGUF: bad tensor offset")?;
            if start.checked_add(len).map_or(true, |e| e > data.len()) {
                return Err(format!("GGUF: tensor {name} lies beyond the end of the file"));
            }
            let mut shape = dims;
            shape.reverse();
            infos.insert(name, Info { dtype, shape, offset: start, len });
        }
        Ok(WanGguf { data, infos, unknown, architecture })
    }

    pub fn tensor_names(&self) -> Vec<&str> {
        self.infos.keys().map(|s| s.as_str()).collect()
    }

    /// Total bytes of the tensors (what must be resident, the mapping is paged by the OS).
    pub fn weight_bytes(&self) -> u64 {
        self.infos.values().map(|i| i.len as u64).sum()
    }

    pub fn store(&self) -> WanStore<'_> {
        let mut m = HashMap::new();
        for (n, i) in &self.infos {
            m.insert(n.clone(), TView { dtype: i.dtype, shape: i.shape.clone(), bytes: &self.data[i.offset..i.offset + i.len] });
        }
        WanStore { map: m, unknown: &self.unknown }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// views

/// A tensor view: type, PyTorch-order shape, the raw (possibly quantised) bytes.
#[derive(Clone)]
pub struct TView<'a> {
    pub dtype: Dtype,
    pub shape: Vec<usize>,
    pub bytes: &'a [u8],
}

impl<'a> TView<'a> {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }

    fn cols(&self) -> usize {
        *self.shape.last().unwrap_or(&0)
    }

    /// Bytes of one row (the last dimension), or an error when the row does not tile into whole blocks.
    pub fn row_bytes(&self) -> Result<usize, String> {
        let (be, bb) = self.dtype.block();
        let c = self.cols();
        if c == 0 || c % be != 0 {
            return Err("tensor row does not tile into whole blocks".into());
        }
        Ok(c / be * bb)
    }

    /// The whole tensor as f32 (for the small non-matrix tensors: biases, norms, modulation, the patch weight).
    pub fn to_f32(&self) -> Result<Vec<f32>, String> {
        let rb = self.row_bytes()?;
        let c = self.cols();
        let rows = self.numel() / c;
        if rb * rows != self.bytes.len() {
            return Err("tensor byte size does not match its shape".into());
        }
        let mut out = vec![0f32; self.numel()];
        for r in 0..rows {
            dequant_row(self.dtype, &self.bytes[r * rb..(r + 1) * rb], &mut out[r * c..(r + 1) * c]);
        }
        Ok(out)
    }

    /// Same bytes under another shape with the same last dimension rule (a Conv3d weight read as a matrix).
    pub fn reshaped(&self, shape: &[usize]) -> Result<TView<'a>, String> {
        if shape.iter().product::<usize>() != self.numel() {
            return Err(format!("cannot view {:?} as {:?}", self.shape, shape));
        }
        Ok(TView { dtype: self.dtype, shape: shape.to_vec(), bytes: self.bytes })
    }
}

/// All tensors of a file by name.
pub struct WanStore<'a> {
    map: HashMap<String, TView<'a>>,
    unknown: &'a HashMap<String, u32>,
}

impl<'a> WanStore<'a> {
    pub fn has(&self, name: &str) -> bool {
        self.map.contains_key(name)
    }

    pub fn get(&self, name: &str) -> Result<&TView<'a>, String> {
        match self.map.get(name) {
            Some(t) => Ok(t),
            None => match self.unknown.get(name) {
                Some(id) => Err(format!("tensor {name} has ggml type {id}, which this engine cannot read")),
                None => Err(format!("missing tensor {name}")),
            },
        }
    }

    /// The tensor, which must have exactly this PyTorch-order shape.
    pub fn expect(&self, name: &str, shape: &[usize]) -> Result<&TView<'a>, String> {
        let t = self.get(name)?;
        if t.shape != shape && !plant(14) {
            return Err(format!("tensor {name} has shape {:?}, expected {shape:?}", t.shape));
        }
        Ok(t)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the matrix product

/// `out[t, outn] = x[t, inn] * W^T + bias` with `W [outn, inn]` in any weight type. Activations f32. One parallel task per
/// block of 64 output rows of W and 512 input rows (the 64 weight rows are dequantised once per task into a transposed
/// panel of `inn * 64` floats, 3.7 MB for the 14336-wide FFN), then the AVX2/FMA (or scalar) blocked product.
pub fn linear(x: &[f32], t: usize, w: &TView, bias: Option<&[f32]>, out: &mut [f32]) -> Result<(), String> {
    let (outn, inn) = match w.shape.as_slice() {
        [o, i] => (*o, *i),
        s => return Err(format!("linear: weight must be [out,in], got {s:?}")),
    };
    if x.len() != t * inn {
        return Err(format!("linear: input has {} values, expected {t} x {inn}", x.len()));
    }
    if out.len() != t * outn {
        return Err(format!("linear: output has {} values, expected {t} x {outn}", out.len()));
    }
    if let Some(b) = bias {
        if b.len() != outn {
            return Err(format!("linear: bias has {} values for {outn} outputs", b.len()));
        }
    }
    let rb = w.row_bytes()?;
    if rb * outn != w.bytes.len() {
        return Err("linear: weight byte size does not match its shape".into());
    }
    if t == 0 || outn == 0 {
        return Ok(());
    }
    const OC: usize = 64;
    let tb = if t >= 1024 { 512 } else { t };
    let n_oc = outn.div_ceil(OC);
    let n_tb = t.div_ceil(tb);
    let op = SendPtr(out.as_mut_ptr());
    (0..n_oc * n_tb).into_par_iter().for_each(move |task| {
        let op = op;
        let (oci, tbi) = (task % n_oc, task / n_oc);
        let o0 = oci * OC;
        let cw = OC.min(outn - o0);
        let t0 = tbi * tb;
        let rows = tb.min(t - t0);
        let mut wt = vec![0f32; inn * cw];
        let mut rowbuf = vec![0f32; inn];
        for oo in 0..cw {
            let r = o0 + oo;
            dequant_row(w.dtype, &w.bytes[r * rb..(r + 1) * rb], &mut rowbuf);
            for (kk, v) in rowbuf.iter().enumerate() {
                wt[kk * cw + oo] = *v;
            }
        }
        // SAFETY: tasks write disjoint (row block, column chunk) rectangles of `out`; the bounds were checked above.
        unsafe {
            let cptr = op.0.add(t0 * outn + o0);
            gemm_serial(x.as_ptr().add(t0 * inn), inn, wt.as_ptr(), cw, cptr, outn, rows, inn, cw);
            if let Some(b) = bias {
                for r in 0..rows {
                    for oo in 0..cw {
                        *cptr.add(r * outn + oo) += b[o0 + oo];
                    }
                }
            }
        }
    });
    Ok(())
}
