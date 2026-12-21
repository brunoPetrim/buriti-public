//! Byte-level view of a GGUF header: where each metadata entry sits, and the tensor-info table, so the metadata can be
//! copied to the output byte for byte (every integer width, array element type and string stays exactly as it was).
//! Buriti's own parser (`native::gguf::Gguf`) keeps only decoded values, which is not enough to rewrite a file.
//! Every read is checked against the buffer size: a malformed file gives an error, never a panic.

use crate::errcode::coded;

pub struct RawKv {
    pub key: String,
    /// bytes of the whole entry (key, type and value) inside the header buffer
    pub start: usize,
    pub end: usize,
    pub value_type: u32,
}

pub struct RawTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    /// offset relative to the start of the data section
    pub offset: u64,
}

pub struct RawHeader {
    pub version: u32,
    pub kvs: Vec<RawKv>,
    pub tensors: Vec<RawTensor>,
    /// absolute offset of the data section
    pub data_start: usize,
}

struct Rd<'a> {
    b: &'a [u8],
    p: usize,
}

fn bad() -> String {
    coded("err_quant_bad_input", &[], "The model file is truncated or corrupted.")
}

impl<'a> Rd<'a> {
    fn take(&mut self, n: usize) -> Result<&'a [u8], String> {
        let end = self.p.checked_add(n).filter(|e| *e <= self.b.len()).ok_or_else(bad)?;
        let s = &self.b[self.p..end];
        self.p = end;
        Ok(s)
    }
    fn u32(&mut self) -> Result<u32, String> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into().unwrap()))
    }
    fn u64(&mut self) -> Result<u64, String> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into().unwrap()))
    }
    fn string(&mut self) -> Result<String, String> {
        let n = self.u64()? as usize;
        if n > 1 << 28 {
            return Err(bad());
        }
        Ok(String::from_utf8_lossy(self.take(n)?).into_owned())
    }
    /// Skips one value of GGUF type `ty`.
    fn skip(&mut self, ty: u32, depth: u8) -> Result<(), String> {
        let fixed = match ty {
            0 | 1 | 7 => 1,
            2 | 3 => 2,
            4..=6 => 4,
            10..=12 => 8,
            8 => {
                let n = self.u64()? as usize;
                self.take(n)?;
                return Ok(());
            }
            9 => {
                if depth > 3 {
                    return Err(bad());
                }
                let et = self.u32()?;
                let n = self.u64()? as usize;
                match et {
                    0 | 1 | 7 | 2 | 3 | 4..=6 | 10..=12 => {
                        let sz = match et {
                            0 | 1 | 7 => 1,
                            2 | 3 => 2,
                            4..=6 => 4,
                            _ => 8,
                        };
                        self.take(n.checked_mul(sz).ok_or_else(bad)?)?;
                    }
                    _ => {
                        for _ in 0..n {
                            self.skip(et, depth + 1)?;
                        }
                    }
                }
                return Ok(());
            }
            _ => return Err(bad()),
        };
        self.take(fixed)?;
        Ok(())
    }
}

/// Scans the header of `b` (the whole file or just its beginning). `alignment` is `general.alignment` (default 32).
pub fn scan(b: &[u8], alignment: usize) -> Result<RawHeader, String> {
    let mut r = Rd { b, p: 0 };
    if r.take(4)? != b"GGUF" {
        return Err(coded("err_not_gguf_file", &[], "not a GGUF file"));
    }
    let version = r.u32()?;
    if !(2..=3).contains(&version) {
        return Err(coded("err_gguf_version", &[&version.to_string()], format!("unsupported GGUF version: {version}")));
    }
    let n_tensors = r.u64()? as usize;
    let n_kv = r.u64()? as usize;
    if n_tensors > 1_000_000 || n_kv > 1_000_000 {
        return Err(bad());
    }
    let mut kvs = Vec::with_capacity(n_kv);
    for _ in 0..n_kv {
        let start = r.p;
        let key = r.string()?;
        let ty = r.u32()?;
        r.skip(ty, 0)?;
        kvs.push(RawKv { key, start, end: r.p, value_type: ty });
    }
    let mut tensors = Vec::with_capacity(n_tensors);
    for _ in 0..n_tensors {
        let name = r.string()?;
        let nd = r.u32()? as usize;
        if nd == 0 || nd > 4 {
            return Err(bad());
        }
        let mut dims = Vec::with_capacity(nd);
        for _ in 0..nd {
            dims.push(r.u64()?);
        }
        let ty = r.u32()?;
        let offset = r.u64()?;
        tensors.push(RawTensor { name, dims, ty, offset });
    }
    let align = alignment.max(1);
    let data_start = r.p.div_ceil(align) * align;
    Ok(RawHeader { version, kvs, tensors, data_start })
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// A metadata entry holding one u32.
pub fn kv_u32(key: &str, v: u32) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, key);
    e.extend_from_slice(&4u32.to_le_bytes());
    e.extend_from_slice(&v.to_le_bytes());
    e
}

/// A metadata entry holding one string.
pub fn kv_str(key: &str, v: &str) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, key);
    e.extend_from_slice(&8u32.to_le_bytes());
    put_str(&mut e, v);
    e
}

/// A metadata entry holding an array of strings.
pub fn kv_arr_str(key: &str, items: &[&str]) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, key);
    e.extend_from_slice(&9u32.to_le_bytes());
    e.extend_from_slice(&8u32.to_le_bytes());
    e.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for s in items {
        put_str(&mut e, s);
    }
    e
}

/// The value of a string metadata entry (`None` for any other type or a malformed entry).
pub fn string_value(b: &[u8], kv: &RawKv) -> Option<String> {
    if kv.value_type != 8 || kv.end > b.len() || kv.start > kv.end {
        return None;
    }
    let e = &b[kv.start..kv.end];
    let klen = u64::from_le_bytes(e.get(..8)?.try_into().ok()?) as usize;
    if klen > e.len() {
        return None;
    }
    let p = 8usize.checked_add(klen)?.checked_add(4)?; // key, type
    let vlen = u64::from_le_bytes(e.get(p..p + 8)?.try_into().ok()?) as usize;
    let v = e.get(p + 8..p.checked_add(8)?.checked_add(vlen)?)?;
    Some(String::from_utf8_lossy(v).into_owned())
}

/// The value of a u32 metadata entry.
pub fn u32_value(b: &[u8], kv: &RawKv) -> Option<u32> {
    if kv.value_type != 4 || kv.end > b.len() || kv.start > kv.end {
        return None;
    }
    let e = &b[kv.start..kv.end];
    let klen = u64::from_le_bytes(e.get(..8)?.try_into().ok()?) as usize;
    if klen > e.len() {
        return None;
    }
    let p = 8usize.checked_add(klen)?.checked_add(4)?;
    Some(u32::from_le_bytes(e.get(p..p + 4)?.try_into().ok()?))
}

/// The items of an array-of-strings metadata entry.
pub fn string_array(b: &[u8], kv: &RawKv) -> Option<Vec<String>> {
    if kv.value_type != 9 || kv.end > b.len() || kv.start > kv.end {
        return None;
    }
    let e = &b[kv.start..kv.end];
    let klen = u64::from_le_bytes(e.get(..8)?.try_into().ok()?) as usize;
    if klen > e.len() {
        return None;
    }
    let mut p = 8usize.checked_add(klen)?.checked_add(4)?;
    let et = u32::from_le_bytes(e.get(p..p + 4)?.try_into().ok()?);
    let n = u64::from_le_bytes(e.get(p + 4..p + 12)?.try_into().ok()?) as usize;
    if et != 8 || n > e.len() {
        return None;
    }
    p += 12;
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let l = u64::from_le_bytes(e.get(p..p + 8)?.try_into().ok()?) as usize;
        let v = e.get(p + 8..p.checked_add(8)?.checked_add(l)?)?;
        out.push(String::from_utf8_lossy(v).into_owned());
        p = p.checked_add(8)?.checked_add(l)?;
    }
    Some(out)
}

/// Output tensor description for `build`.
pub struct OutTensor<'a> {
    pub name: &'a str,
    pub dims: &'a [u64],
    pub ty: u32,
    pub offset: u64,
}

/// Builds the output header (up to and including the padding that aligns the data section).
/// `kv_entries` are the raw metadata entries in output order.
pub fn build(version: u32, kv_entries: &[Vec<u8>], tensors: &[OutTensor], alignment: usize) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&version.to_le_bytes());
    out.extend_from_slice(&(tensors.len() as u64).to_le_bytes());
    out.extend_from_slice(&(kv_entries.len() as u64).to_le_bytes());
    for e in kv_entries {
        out.extend_from_slice(e);
    }
    for t in tensors {
        put_str(&mut out, t.name);
        out.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in t.dims {
            out.extend_from_slice(&d.to_le_bytes());
        }
        out.extend_from_slice(&t.ty.to_le_bytes());
        out.extend_from_slice(&t.offset.to_le_bytes());
    }
    let align = alignment.max(1);
    let padded = out.len().div_ceil(align) * align;
    out.resize(padded, 0);
    out
}
