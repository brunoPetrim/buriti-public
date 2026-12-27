//! Importance matrices (imatrix): reader and writer of the two file formats of llama.cpp tag b13526 and the rules that turn an
//! entry into per-column weights for the quantizer.
//!
//! * GGUF imatrix (`llama-imatrix` default): metadata `general.type = "imatrix"`, `imatrix.datasets` (strings),
//!   `imatrix.chunk_count`, `imatrix.chunk_size`, `imatrix.stats_schema`; per weight tensor `<name>` the F32 tensors
//!   `<name>.in_sum2` (`[ne0, n_expert]`: sum of the squared inputs per column and expert) and `<name>.counts`
//!   (`[1, n_expert]`: how many rows each expert saw). The tool also writes `<name>.stats` and optional `<name>.in_sum`;
//!   this module reads past them and does NOT write `.stats` (only `llama-quantize --target-bpw` uses them).
//! * the legacy `.dat`: i32 entry count; per entry i32 name length, name, i32 ncall, i32 nval, nval f32 (already
//!   `sum / count * ncall`); then optionally i32 chunk count and i32 length + name of the dataset.
//!
//! Sources: tools/imatrix/imatrix.cpp (writer), common/imatrix-loader.cpp (reader) and tools/quantize/quantize.cpp
//! (`load_imatrix`, the division by the counts), all b13526, MIT licence, (c) 2023-2026 The ggml authors.

use std::{collections::HashMap, path::Path};

use super::{header, plant};
use crate::errcode::{coded, coded_owned};

pub const KEY_DATASETS: &str = "imatrix.datasets";
pub const KEY_CHUNK_COUNT: &str = "imatrix.chunk_count";
pub const KEY_CHUNK_SIZE: &str = "imatrix.chunk_size";
pub const KEY_STATS_SCHEMA: &str = "imatrix.stats_schema";
/// `imatrix.chunk_size` written by `write_gguf` (the context length of the default run of `buriti imatrix`).
pub const DEFAULT_CHUNK_SIZE: u32 = 512;

/// One weight tensor: `sums.len() == ne0 * counts.len()` (expert-major, as llama.cpp stores them).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Entry {
    /// sum of squared inputs per column
    pub sums: Vec<f32>,
    /// calls per expert (1 element for a dense tensor)
    pub counts: Vec<u32>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Imatrix {
    pub entries: HashMap<String, Entry>,
    pub chunks: u32,
    pub dataset: String,
}

fn invalid(detail: &str) -> String {
    coded("err_imatrix_invalid", &[detail], format!("This is not a valid importance matrix file: {detail}."))
}

fn read_err(e: impl std::fmt::Display) -> String {
    let d = e.to_string();
    coded_owned("err_imatrix_read", vec![d.clone()], format!("Could not read the importance matrix: {d}"))
}

fn write_err(e: impl std::fmt::Display) -> String {
    let d = e.to_string();
    coded_owned("err_imatrix_write", vec![d.clone()], format!("Could not write the importance matrix: {d}"))
}

impl Imatrix {
    /// The weights `llama-quantize` passes to the kernels for `name`: `sums / counts` per expert (all ones for an expert
    /// that saw no data). `None` when the entry is missing or empty.
    pub fn values_of(&self, name: &str) -> Option<Vec<f32>> {
        let e = self.entries.get(name)?;
        values(e)
    }

    /// Fails when any weight is not finite (llama-quantize refuses such a matrix).
    pub fn check_finite(&self) -> Result<(), String> {
        for e in self.entries.values() {
            if let Some(v) = values(e) {
                if v.iter().any(|f| !f.is_finite()) {
                    return Err(coded("err_imatrix_nonfinite", &[], "The importance matrix contains a value that is not a finite number."));
                }
            }
        }
        Ok(())
    }
}

fn values(e: &Entry) -> Option<Vec<f32>> {
    let (nc, ns) = (e.counts.len(), e.sums.len());
    if nc == 0 || ns == 0 {
        return None;
    }
    let ne0 = ns / nc;
    let mut v = vec![0f32; ns];
    for j in 0..nc {
        let count = e.counts[j] as f32;
        for i in 0..ne0 {
            v[j * ne0 + i] = if count > 0.0 { e.sums[j * ne0 + i] / count } else { 1.0 };
        }
    }
    if plant(12) {
        // planted: the division by the counts is skipped
        v.copy_from_slice(&e.sums);
    }
    Some(v)
}

// ------------------------------------------------------------------------------------------------ read

/// Reads an importance matrix, GGUF or legacy `.dat` (told apart by the magic, as llama.cpp does).
pub fn read(path: &Path) -> Result<Imatrix, String> {
    let len = std::fs::metadata(path).map_err(read_err)?.len();
    // a matrix holds one number per row of each tensor: a few hundred megabytes for the largest models, and it is read whole
    if len > (1u64 << 30) {
        return Err(invalid("the file is too large"));
    }
    let bytes = std::fs::read(path).map_err(read_err)?;
    parse_bytes(&bytes)
}

/// `read` on the bytes of a file.
pub(super) fn parse_bytes(bytes: &[u8]) -> Result<Imatrix, String> {
    if bytes.len() >= 4 && &bytes[..4] == b"GGUF" {
        read_gguf(bytes)
    } else {
        read_legacy(bytes)
    }
}

fn read_gguf(b: &[u8]) -> Result<Imatrix, String> {
    let probe = header::scan(b, 32).map_err(|_| invalid("damaged header"))?;
    let align = probe
        .kvs
        .iter()
        .find(|k| k.key == "general.alignment")
        .and_then(|k| header::u32_value(b, k))
        .filter(|a| *a > 0 && a.is_power_of_two())
        .unwrap_or(32) as usize;
    let h = if align == 32 { probe } else { header::scan(b, align).map_err(|_| invalid("damaged header"))? };
    if h.tensors.is_empty() {
        return Err(invalid("no data"));
    }
    let kv = |k: &str| h.kvs.iter().find(|x| x.key == k);
    let datasets = kv(KEY_DATASETS).and_then(|x| header::string_array(b, x));
    let chunk_count = kv(KEY_CHUNK_COUNT).and_then(|x| header::u32_value(b, x));
    let chunk_size = kv(KEY_CHUNK_SIZE);
    // llama-quantize refuses a GGUF imatrix without these three entries
    if kv(KEY_DATASETS).is_none() || chunk_count.is_none() || chunk_size.is_none() {
        return Err(invalid("missing imatrix metadata"));
    }

    #[derive(Default)]
    struct Group {
        sums: Option<Vec<f32>>,
        counts: Option<Vec<f32>>,
        other: bool,
    }
    let mut groups: std::collections::BTreeMap<String, Group> = std::collections::BTreeMap::new();
    for t in &h.tensors {
        let (name, kind) = if let Some(n) = t.name.strip_suffix(".in_sum2") {
            (n, 2)
        } else if let Some(n) = t.name.strip_suffix(".counts") {
            (n, 3)
        } else if let Some(n) = t.name.strip_suffix(".in_sum") {
            (n, 1)
        } else if let Some(n) = t.name.strip_suffix(".stats") {
            (n, 4)
        } else {
            continue;
        };
        let g = groups.entry(name.to_string()).or_default();
        if kind == 1 || kind == 4 {
            g.other = true;
            continue;
        }
        if t.ty != 0 {
            return Err(invalid("sums and counts must be F32"));
        }
        let mut n: u64 = 1;
        for d in &t.dims {
            n = n.checked_mul(*d).ok_or_else(|| invalid("damaged tensor sizes"))?;
        }
        let start = (h.data_start as u64).checked_add(t.offset).ok_or_else(|| invalid("damaged tensor offset"))?;
        let end = n.checked_mul(4).and_then(|x| x.checked_add(start)).ok_or_else(|| invalid("damaged tensor offset"))?;
        if end > b.len() as u64 {
            return Err(invalid("the file is truncated"));
        }
        let data: Vec<f32> = b[start as usize..end as usize].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if kind == 2 {
            g.sums = Some(data);
        } else {
            g.counts = Some(data);
        }
    }
    let mut im = Imatrix { entries: HashMap::new(), chunks: chunk_count.unwrap_or(0), dataset: datasets.map(|d| d.join("; ")).unwrap_or_default() };
    for (name, g) in groups {
        let _ = g.other;
        match (g.sums, g.counts) {
            (Some(s), Some(c)) => {
                let counts = c.iter().map(|f| f.round().clamp(0.0, u32::MAX as f32) as u32).collect();
                im.entries.insert(name, Entry { sums: s, counts });
            }
            _ => return Err(invalid(&format!("mismatched sums and counts for {name}"))),
        }
    }
    Ok(im)
}

struct Cur<'a> {
    b: &'a [u8],
    p: usize,
}

impl Cur<'_> {
    fn take(&mut self, n: usize) -> Option<&[u8]> {
        let e = self.p.checked_add(n).filter(|e| *e <= self.b.len())?;
        let s = &self.b[self.p..e];
        self.p = e;
        Some(s)
    }
    fn i32(&mut self) -> Option<i32> {
        Some(i32::from_le_bytes(self.take(4)?.try_into().ok()?))
    }
}

fn read_legacy(b: &[u8]) -> Result<Imatrix, String> {
    let bad = || invalid("not a GGUF or legacy importance matrix, or damaged");
    let mut c = Cur { b, p: 0 };
    let n_entries = c.i32().ok_or_else(bad)?;
    if n_entries < 1 {
        return Err(invalid("no data"));
    }
    let mut im = Imatrix::default();
    for _ in 0..n_entries {
        let len = c.i32().ok_or_else(bad)?;
        if !(0..=(1 << 16)).contains(&len) {
            return Err(bad());
        }
        let name = String::from_utf8_lossy(c.take(len as usize).ok_or_else(bad)?).into_owned();
        let ncall = c.i32().ok_or_else(bad)?;
        let nval = c.i32().ok_or_else(bad)?;
        if nval < 1 {
            return Err(bad());
        }
        let raw = c.take((nval as usize).checked_mul(4).ok_or_else(bad)?).ok_or_else(bad)?;
        let sums: Vec<f32> = raw.chunks_exact(4).map(|x| f32::from_le_bytes([x[0], x[1], x[2], x[3]])).collect();
        // llama-quantize divides by ncall when it is positive and uses the values as they are otherwise: a count of 1 does the same
        let counts = vec![if ncall > 0 && !plant(17) { ncall as u32 } else { 1 }];
        im.entries.insert(name, Entry { sums, counts });
    }
    // the trailing chunk count and dataset name are optional
    if let Some(n) = c.i32() {
        im.chunks = n.max(0) as u32;
        if let Some(l) = c.i32() {
            if l > 0 {
                if let Some(s) = c.take(l as usize) {
                    im.dataset = String::from_utf8_lossy(s).into_owned();
                }
            }
        }
    }
    Ok(im)
}

// ------------------------------------------------------------------------------------------------ write

/// Writes the GGUF imatrix (`imatrix.chunk_size` = `DEFAULT_CHUNK_SIZE`). Entries are sorted by name, as llama.cpp does.
pub fn write_gguf(path: &Path, im: &Imatrix) -> Result<(), String> {
    write_gguf_ctx(path, im, DEFAULT_CHUNK_SIZE)
}

/// Same, with the `imatrix.chunk_size` (the context length of the calibration run) given.
pub fn write_gguf_ctx(path: &Path, im: &Imatrix, chunk_size: u32) -> Result<(), String> {
    let mut names: Vec<&String> = im.entries.keys().collect();
    names.sort();
    let mut tensors: Vec<(String, Vec<u64>, Vec<u8>)> = Vec::new();
    for name in names {
        let e = &im.entries[name];
        // llama.cpp skips an entry without data
        if e.sums.is_empty() || e.counts.is_empty() {
            continue;
        }
        if e.sums.len() % e.counts.len() != 0 {
            return Err(invalid(&format!("{name}: {} sums do not divide among {} experts", e.sums.len(), e.counts.len())));
        }
        let nmat = e.counts.len() as u64;
        let ne0 = (e.sums.len() / e.counts.len()) as u64;
        let sums: Vec<u8> = e.sums.iter().flat_map(|f| f.to_le_bytes()).collect();
        let counts: Vec<u8> = e.counts.iter().flat_map(|c| (*c as f32).to_le_bytes()).collect();
        let dims = if plant(16) { vec![nmat, ne0] } else { vec![ne0, nmat] }; // planted 16: the dims are swapped
        tensors.push((format!("{name}.in_sum2"), dims, sums));
        tensors.push((format!("{name}.counts"), vec![1, nmat], counts));
    }
    if tensors.is_empty() {
        return Err(invalid("no data"));
    }
    let datasets: Vec<&str> = if im.dataset.is_empty() { vec![] } else { vec![im.dataset.as_str()] };
    let kvs = vec![
        header::kv_str("general.type", "imatrix"),
        header::kv_arr_str(KEY_DATASETS, &datasets),
        header::kv_u32(KEY_CHUNK_COUNT, im.chunks),
        header::kv_u32(KEY_CHUNK_SIZE, chunk_size),
        header::kv_arr_str(
            KEY_STATS_SCHEMA,
            &["sum_sq", "mean", "elements", "std_deviation", "skewness", "kurtosis", "gain", "h_norm", "l2_dist", "cossim", "pearson", "covariance"],
        ),
    ];
    let align = 32usize;
    let pad = |n: usize| n.div_ceil(align) * align;
    let mut offs = Vec::with_capacity(tensors.len());
    let mut o = 0u64;
    for (_, _, d) in &tensors {
        offs.push(o);
        o += pad(d.len()) as u64;
    }
    let out: Vec<header::OutTensor> = tensors.iter().zip(&offs).map(|((n, dims, _), off)| header::OutTensor { name: n, dims, ty: 0, offset: *off }).collect();
    let mut bytes = header::build(3, &kvs, &out, align);
    for (_, _, d) in &tensors {
        bytes.extend_from_slice(d);
        bytes.resize(bytes.len() + (pad(d.len()) - d.len()), 0);
    }
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".part");
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, &bytes).map_err(write_err)?;
    std::fs::rename(&tmp, path).map_err(|e| {
        let _ = std::fs::remove_file(&tmp);
        write_err(e)
    })
}

/// Per-column weights for a tensor of `ne0` columns and `n_slices` expert matrices (1 for a dense tensor), or `None` when the
/// matrix has no entry for it. A size that does not match is `err_imatrix_size`, as in llama-quantize.
pub(super) fn weights_for(im: &Imatrix, name: &str, ne0: usize, n_slices: usize) -> Result<Option<Vec<f32>>, String> {
    let Some(v) = im.values_of(name) else { return Ok(None) };
    let want = ne0 * n_slices;
    if v.len() != want {
        let (g, w) = (v.len().to_string(), want.to_string());
        return Err(coded_owned(
            "err_imatrix_size",
            vec![name.to_string(), g.clone(), w.clone()],
            format!("The importance matrix does not match this model: {name} has {g} values, the tensor needs {w}."),
        ));
    }
    Ok(Some(v))
}
