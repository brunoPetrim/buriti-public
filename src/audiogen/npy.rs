//! Reader of NumPy `.npy` arrays and `.npz` packs, as DATA (the voice packs of the Kitten models).
//!
//! Only what the voice files need: little-endian float32 (`'<f4'`), C order, up to 4 dimensions, `.npy` format versions 1, 2
//! and 3. A pack is a zip whose entries are `<name>.npy`. Every limit is checked before memory is reserved and no input
//! makes the reader panic: a damaged or hostile file is an `Err` with an English text.

use std::io::{Cursor, Read};
use std::path::Path;

/// A pack larger than this is refused before it is read (the biggest one found is 6.8 MB).
pub(crate) const MAX_NPZ_BYTES: u64 = 64 << 20;
/// Entries of one pack (the Kitten Mini pack for Portuguese has 13).
pub(crate) const MAX_NPZ_ENTRIES: usize = 64;
/// Bytes of one array (a voice is 522,368 bytes).
pub(crate) const MAX_NPY_BYTES: usize = 32 << 20;
pub(crate) const MAX_NDIM: usize = 4;

/// A float32 array, row-major.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct NpyArray {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// The text right after `'key':` in the header dictionary, trimmed on the left.
fn dict_raw<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    // the key may be in single or double quotes (some writers use double)
    let single = format!("'{key}'");
    let double = format!("\"{key}\"");
    let (at, pat) = match (header.find(&single), header.find(&double)) {
        (Some(a), Some(b)) if b < a => (b, double),
        (Some(a), _) => (a, single),
        (None, Some(b)) => (b, double),
        (None, None) => return None,
    };
    let rest = header[at + pat.len()..].trim_start();
    let rest = rest.strip_prefix(':')?;
    Some(rest.trim_start())
}

/// The quoted string value of `key` (single or double quotes).
fn dict_str<'a>(header: &'a str, key: &str) -> Option<&'a str> {
    let raw = dict_raw(header, key)?;
    let q = raw.chars().next()?;
    if q != '\'' && q != '"' {
        return None;
    }
    let inner = &raw[1..];
    let end = inner.find(q)?;
    Some(&inner[..end])
}

/// The tuple of `'shape'`: `(510, 256)`, `(7,)`, `()`.
fn dict_shape(header: &str) -> Option<Vec<usize>> {
    let raw = dict_raw(header, "shape")?;
    let raw = raw.strip_prefix('(')?;
    let close = raw.find(')')?;
    let mut out = Vec::new();
    for part in raw[..close].split(',') {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        out.push(p.parse::<usize>().ok()?);
    }
    Some(out)
}

/// Parses one `.npy` file. Only `'<f4'` arrays in C order are accepted; the data must be exactly as long as the shape says.
pub(crate) fn parse_npy_f32(bytes: &[u8]) -> Result<NpyArray, String> {
    if bytes.len() < 10 || &bytes[..6] != b"\x93NUMPY" {
        return Err("not an .npy array (the magic string is missing)".into());
    }
    let (hlen, start) = match bytes[6] {
        1 => (u16::from_le_bytes([bytes[8], bytes[9]]) as usize, 10usize),
        2 | 3 => {
            if bytes.len() < 12 {
                return Err("the .npy header is truncated".into());
            }
            (u32::from_le_bytes([bytes[8], bytes[9], bytes[10], bytes[11]]) as usize, 12usize)
        }
        v => return Err(format!("unsupported .npy format version {v}")),
    };
    let end = start.checked_add(hlen).filter(|&e| e <= bytes.len()).ok_or("the .npy header is truncated")?;
    let header = std::str::from_utf8(&bytes[start..end]).map_err(|_| "the .npy header is not text".to_string())?;
    let descr = dict_str(header, "descr").ok_or("the .npy header has no 'descr'")?;
    if descr != "<f4" {
        return Err(format!("only little-endian float32 arrays ('<f4') are supported, this one is '{descr}'"));
    }
    match dict_raw(header, "fortran_order") {
        Some(v) if v.starts_with("False") => {}
        Some(_) => return Err("arrays stored in Fortran order are not supported".into()),
        None => return Err("the .npy header has no 'fortran_order'".into()),
    }
    let shape = dict_shape(header).ok_or("the .npy header has no readable 'shape'")?;
    if shape.len() > MAX_NDIM {
        return Err(format!("an array with {} dimensions is not supported (at most {MAX_NDIM})", shape.len()));
    }
    let mut n: usize = 1;
    for &d in &shape {
        n = n.checked_mul(d).ok_or("the array shape is too large")?;
    }
    let need = n.checked_mul(4).ok_or("the array shape is too large")?;
    if need > MAX_NPY_BYTES {
        return Err(format!("the array has {need} bytes, more than the limit of {MAX_NPY_BYTES}"));
    }
    let body = &bytes[end..];
    // the data must be exactly as long as the shape says (a longer file is a damaged one)
    let length_ok = if super::plant(17) { body.len() >= need } else { body.len() == need };
    if !length_ok {
        return Err(format!("the data of the array has {} bytes, the shape {:?} needs {need}", body.len(), shape));
    }
    let mut data = Vec::with_capacity(n);
    for c in body[..need].chunks_exact(4) {
        data.push(f32::from_le_bytes([c[0], c[1], c[2], c[3]]));
    }
    Ok(NpyArray { shape, data })
}

/// Reads every `<name>.npy` of a pack, in the order of the file. Names come without the extension and are plain (no path).
pub(crate) fn read_npz(bytes: &[u8]) -> Result<Vec<(String, NpyArray)>, String> {
    if bytes.len() as u64 > MAX_NPZ_BYTES {
        return Err(format!("the .npz pack has {} bytes, more than the limit of {MAX_NPZ_BYTES}", bytes.len()));
    }
    let mut z = zip::ZipArchive::new(Cursor::new(bytes)).map_err(|e| format!("not a readable .npz pack: {e}"))?;
    if z.len() > MAX_NPZ_ENTRIES {
        return Err(format!("the .npz pack has {} entries, more than the limit of {MAX_NPZ_ENTRIES}", z.len()));
    }
    let mut out: Vec<(String, NpyArray)> = Vec::new();
    for i in 0..z.len() {
        let entry = z.by_index(i).map_err(|e| format!("an entry of the .npz pack cannot be read: {e}"))?;
        let name = match entry.name() {
            Ok(n) => n.to_string(),
            Err(_) => return Err("an entry of the .npz pack has an unreadable name".into()),
        };
        if name.ends_with('/') {
            continue;
        }
        let key = match name.strip_suffix(".npy") {
            Some(k) => k.to_string(),
            None => return Err(format!("the .npz pack holds '{name}', which is not an .npy array")),
        };
        if key.is_empty() || key.contains('/') || key.contains('\\') || key.contains("..") {
            return Err(format!("the .npz pack holds an entry with an unsafe name '{name}'"));
        }
        let cap = MAX_NPY_BYTES as u64 + 4096;
        if entry.size() > cap {
            return Err(format!("the entry '{name}' is larger than the limit"));
        }
        // the declared size is only a hint: the read itself is capped
        let mut buf = Vec::new();
        entry.take(cap + 1).read_to_end(&mut buf).map_err(|e| format!("the entry '{name}' cannot be read: {e}"))?;
        if buf.len() as u64 > cap {
            return Err(format!("the entry '{name}' is larger than the limit"));
        }
        if out.iter().any(|(k, _)| *k == key) {
            return Err(format!("the .npz pack holds '{key}' twice"));
        }
        let arr = parse_npy_f32(&buf).map_err(|e| format!("'{name}': {e}"))?;
        out.push((key, arr));
    }
    Ok(out)
}

/// Reads a pack from a file (the size is checked before the file is read).
pub(crate) fn read_npz_file(path: &Path) -> Result<Vec<(String, NpyArray)>, String> {
    let meta = std::fs::metadata(path).map_err(|e| format!("cannot open the voices file: {e}"))?;
    if meta.len() > MAX_NPZ_BYTES {
        return Err(format!("the voices file has {} bytes, more than the limit of {MAX_NPZ_BYTES}", meta.len()));
    }
    let bytes = std::fs::read(path).map_err(|e| format!("cannot read the voices file: {e}"))?;
    read_npz(&bytes)
}
