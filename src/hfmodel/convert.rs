//! Float Hugging Face folder (config.json + tokenizer.json + safetensors) -> a real GGUF FILE (D151).
//!
//! It is a child module of `arch`, so it reuses the loader's private pieces instead of copying them: `parse_hp`/`plan` (names,
//! shapes, dtypes validated before a byte is written), `set_meta`, the vocabulary padding, the Q/K row permutation, `rope_freqs`
//! and the tokenizer adapter. What is new here is only the file writer: the header is computed from the plan (every tensor
//! size and offset is known up front), then the tensors are written one by one in slabs of rows, so memory use is bounded by
//! the largest tensor that needs a row permutation (a Q/K projection), never by the model size. The output is written to
//! `<output>.part` and renamed at the end; an existing file is never replaced.
//!
//! Quantized output (Q8_0, Q4_K_M, ...) is two steps: this module writes a temporary float GGUF next to the output, then the
//! existing quantizer (`crate::quantize`) rewrites it, and the temporary file is deleted.

use std::{
    fs::File,
    io::{BufWriter, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use super::*;
use crate::{
    errcode::{coded, coded_owned},
    quantize::{self, QType},
};

const ALIGN: usize = 32;

/// What to write.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    /// float weights as stored (BF16 stays BF16, F16 stays F16, F32 stays F32); 1-D tensors are always F32
    Keep,
    F16,
    BF16,
    F32,
    Quant(QType),
}

impl Target {
    /// "keep", "F16", "BF16", "F32" or a quantizer type ("Q8_0", "Q4_K_M", ...).
    pub fn parse(s: &str) -> Result<Target, String> {
        match s.trim() {
            "keep" | "KEEP" => Ok(Target::Keep),
            "F16" => Ok(Target::F16),
            "BF16" => Ok(Target::BF16),
            "F32" => Ok(Target::F32),
            o => QType::parse(o).map(Target::Quant).map_err(|_| coded("err_convert_type", &[o], format!("unknown output type: {o}"))),
        }
    }

    pub fn name(self) -> String {
        match self {
            Target::Keep => "keep".into(),
            Target::F16 => "F16".into(),
            Target::BF16 => "BF16".into(),
            Target::F32 => "F32".into(),
            Target::Quant(q) => q.name().into(),
        }
    }

    fn float_as(self) -> Option<Dtype> {
        match self {
            Target::F16 => Some(Dtype::F16),
            Target::BF16 => Some(Dtype::BF16),
            Target::F32 => Some(Dtype::F32),
            Target::Keep | Target::Quant(_) => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Progress {
    pub done: u64,
    pub total: u64,
    pub tensor: usize,
    pub tensors: usize,
    pub name: String,
}

#[derive(Clone, Debug)]
pub struct Report {
    pub output_bytes: u64,
    pub tensors: usize,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

pub struct ConvertOpts {
    pub target: Target,
    /// set to true to stop; every partial file is deleted
    pub cancel: Arc<AtomicBool>,
    pub progress: Option<Arc<dyn Fn(Progress) + Send + Sync>>,
    /// `general.name` of the file (the folder name when `None`)
    pub name: Option<String>,
    /// tests: `tokenizer.*` metadata to use instead of reading `tokenizer.json`
    pub tokenizer_meta: Option<Vec<(String, Value)>>,
    /// bytes per slab of rows (0 = 16 MiB); tests use tiny values
    pub slab_bytes: usize,
    /// worker threads of the quantizer (0 = all)
    pub threads: usize,
}

impl Default for ConvertOpts {
    fn default() -> Self {
        ConvertOpts { target: Target::Keep, cancel: Arc::new(AtomicBool::new(false)), progress: None, name: None, tokenizer_meta: None, slab_bytes: 0, threads: 0 }
    }
}

fn io_err(e: std::io::Error) -> String {
    coded("err_convert_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))
}

fn cancelled() -> String {
    coded("err_convert_cancelled", &[], "Conversion cancelled.")
}

fn pad_to(n: u64) -> u64 {
    n.div_ceil(ALIGN as u64) * ALIGN as u64
}

fn part_path(out: &Path, suffix: &str) -> PathBuf {
    let mut s = out.as_os_str().to_os_string();
    s.push(suffix);
    PathBuf::from(s)
}

struct FileGuard {
    path: PathBuf,
    armed: bool,
}

impl Drop for FileGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// metadata -> GGUF bytes
// ---------------------------------------------------------------------------------------------------------------------

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// The GGUF value type of a scalar (`U` fits u32 -> UINT32, else UINT64; `I` fits i32 -> INT32, else INT64; floats are FLOAT32).
fn scalar_type(v: &Value) -> Result<u32, String> {
    Ok(match v {
        Value::U(u) => {
            if *u <= u32::MAX as u64 {
                4
            } else {
                10
            }
        }
        Value::I(_) if fault(9) => 4, // planted bug of the tests: a signed value written as UINT32
        Value::I(i) => {
            if i32::try_from(*i).is_ok() {
                5
            } else {
                11
            }
        }
        Value::F(_) => 6,
        Value::B(_) => 7,
        Value::S(_) => 8,
        Value::A(_) | Value::N(_) => return Err(coded("err_convert_meta", &["nested array"], "metadata not representable in GGUF: nested array")),
    })
}

fn put_scalar(out: &mut Vec<u8>, v: &Value, ty: u32) -> Result<(), String> {
    match (v, ty) {
        (Value::U(u), 4) => out.extend_from_slice(&(*u as u32).to_le_bytes()),
        (Value::U(u), 10) => out.extend_from_slice(&u.to_le_bytes()),
        (Value::I(i), 4) => out.extend_from_slice(&(*i as u32).to_le_bytes()),
        (Value::I(i), 5) => out.extend_from_slice(&(*i as i32).to_le_bytes()),
        (Value::I(i), 11) => out.extend_from_slice(&i.to_le_bytes()),
        (Value::F(f), 6) => out.extend_from_slice(&(*f as f32).to_le_bytes()),
        (Value::B(b), 7) => out.push(*b as u8),
        (Value::S(s), 8) => put_str(out, s),
        _ => return Err(coded("err_convert_meta", &["mixed array"], "metadata not representable in GGUF: mixed array")),
    }
    Ok(())
}

/// One metadata entry (key, type, value) as stored in a GGUF header.
pub(super) fn kv_bytes(key: &str, v: &Value) -> Result<Vec<u8>, String> {
    if let Value::N(n) = v {
        return kv_bytes(key, &Value::A(n.iter().collect()));
    }
    let mut e = Vec::new();
    put_str(&mut e, key);
    match v {
        Value::A(a) => {
            // one element type for the whole array: the widest one any element needs
            let mut ty = a.first().map(scalar_type).transpose()?.unwrap_or(8);
            for x in a {
                let t = scalar_type(x)?;
                ty = match (ty, t) {
                    (4, 10) | (10, 4) => 10,
                    (5, 11) | (11, 5) => 11,
                    (a, b) if a == b => a,
                    _ => return Err(coded("err_convert_meta", &[key], format!("metadata {key} mixes value types"))),
                };
            }
            e.extend_from_slice(&9u32.to_le_bytes());
            e.extend_from_slice(&ty.to_le_bytes());
            e.extend_from_slice(&(a.len() as u64).to_le_bytes());
            for x in a {
                put_scalar(&mut e, x, ty)?;
            }
        }
        s => {
            let ty = scalar_type(s)?;
            e.extend_from_slice(&ty.to_le_bytes());
            put_scalar(&mut e, s, ty)?;
        }
    }
    Ok(e)
}

/// Header of the output file: metadata (sorted by key, `general.architecture` first) and the tensor table with the offsets
/// the writer will use (each tensor padded to the alignment). Returns the header bytes and the file size.
fn header_bytes(meta: &[(String, Value)], items: &[Item]) -> Result<(Vec<u8>, u64), String> {
    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&3u32.to_le_bytes());
    out.extend_from_slice(&(items.len() as u64).to_le_bytes());
    out.extend_from_slice(&(meta.len() as u64).to_le_bytes());
    for (k, v) in meta {
        out.extend_from_slice(&kv_bytes(k, v)?);
    }
    let mut off = 0u64;
    for (idx, it) in items.iter().enumerate() {
        put_str(&mut out, &it.name);
        out.extend_from_slice(&(it.dims.len() as u32).to_le_bytes());
        for d in &it.dims {
            out.extend_from_slice(&(*d as u64).to_le_bytes());
        }
        out.extend_from_slice(&it.dtype.ggml_id().to_le_bytes());
        out.extend_from_slice(&(if fault(7) && idx == 1 { off + 32 } else { off }).to_le_bytes());
        off += pad_to(it.bytes()? as u64);
    }
    let padded = pad_to(out.len() as u64) as usize;
    out.resize(padded, 0);
    let total = out.len() as u64 + off;
    Ok((out, total))
}

/// `general.file_type` of an all-float file (the converter's values: F32 0, F16 1, BF16 32); `None` for a mix.
fn file_type_of(items: &[Item]) -> Option<u32> {
    let mut ty = None;
    // the Qwen3.5 convolution is a 2-D tensor that is always F32
    for it in items.iter().filter(|i| i.dims.len() == 2 && !i.name.ends_with("ssm_conv1d.weight")) {
        let t = match it.dtype {
            Dtype::F32 => 0,
            Dtype::F16 => 1,
            Dtype::BF16 => 32,
            _ => return None,
        };
        if ty.is_some_and(|x| x != t) {
            return None;
        }
        ty = Some(t);
    }
    ty
}

// ---------------------------------------------------------------------------------------------------------------------
// the planned conversion
// ---------------------------------------------------------------------------------------------------------------------

struct Prepared {
    st: StDir,
    items: Vec<Item>,
    header: Vec<u8>,
    total_file: u64,
}

fn prepare(dir: &Path, float_as: Option<Dtype>, opts: &ConvertOpts) -> Result<Prepared, String> {
    let cfg = read_config(dir)?;
    let hp = parse_hp(&cfg)?;
    if hp.moe.is_some() {
        // the stacked-expert tensors are read by the loader only (`moe.rs`); a GGUF written from them is not validated against llama.cpp
        return Err(coded("err_mlx_moe", &[hp.arch], "converting a mixture-of-experts folder to GGUF is not supported"));
    }
    let qdef = quant_default(&cfg)?;
    let st = StDir::open(dir)?;
    let items = plan(&hp, &st, qdef, float_as)?;
    if items.iter().any(|i| matches!(i.kind, Kind::Quant { .. })) {
        return Err(coded("err_convert_quantized_source", &[], "This folder is already quantized (MLX). Only float models (BF16, F16, F32) can be converted to GGUF."));
    }
    let mut tk = match &opts.tokenizer_meta {
        Some(v) => v.clone(),
        None => crate::hfmodel::tokenizer::tokenizer_meta(dir, hp.arch, hp.vocab)?,
    };
    pad_vocab(&mut tk, hp.vocab)?;
    let mut b = GgufBuilder::with_capacity(0);
    set_meta(&mut b, &hp);
    let name = opts.name.clone().or_else(|| dir.file_name().map(|n| n.to_string_lossy().to_string())).unwrap_or_default();
    if !name.is_empty() {
        b.set("general.name", Value::S(name));
    }
    if let Some(ft) = file_type_of(&items) {
        b.set("general.file_type", Value::U(ft as u64));
    }
    for (k, v) in tk {
        b.set(&k, v);
    }
    let g = b.finish();
    let mut meta: Vec<(String, Value)> = g.meta.into_iter().collect();
    meta.sort_by(|a, b| ((a.0 != "general.architecture"), &a.0).cmp(&((b.0 != "general.architecture"), &b.0)));
    let (header, total_file) = header_bytes(&meta, &items)?;
    Ok(Prepared { st, items, header, total_file })
}

/// The exact size of the float GGUF that `dir` converts to for `target` float types (a quantized target gives the size of the
/// temporary float file), and the number of tensors. Reads headers only (and the tokenizer when `read_tokenizer`).
pub fn float_size(dir: &Path, target: Target, tokenizer_meta: Option<Vec<(String, Value)>>) -> Result<(u64, usize), String> {
    let opts = ConvertOpts { target, tokenizer_meta, ..Default::default() };
    let p = prepare(dir, target.float_as(), &opts)?;
    Ok((p.total_file, p.items.len()))
}

/// Writes the float GGUF (`target` is a float type) to `output` through `<output>.part`.
fn write_float(dir: &Path, output: &Path, float_as: Option<Dtype>, opts: &ConvertOpts, scale: &dyn Fn(u64, u64) -> (u64, u64)) -> Result<(u64, usize), String> {
    if output.exists() {
        return Err(coded_owned("err_convert_output_exists", vec![output.display().to_string()], format!("The output file already exists: {}", output.display())));
    }
    let p = prepare(dir, float_as, opts)?;
    let part = part_path(output, ".part");
    let mut guard = FileGuard { path: part.clone(), armed: true };
    let mut w = BufWriter::with_capacity(1 << 20, File::create(&part).map_err(io_err)?);
    w.write_all(&p.header).map_err(io_err)?;
    let slab = if opts.slab_bytes == 0 { 16 << 20 } else { opts.slab_bytes };
    let total: u64 = p.items.iter().map(|i| i.bytes().unwrap_or(0) as u64).sum();
    let ntens = p.items.len();
    let mut done = 0u64;
    let report = |done: u64, i: usize, name: &str| {
        if let Some(cb) = &opts.progress {
            let (d, t) = scale(done, total);
            cb(Progress { done: d, total: t, tensor: i + 1, tensors: ntens, name: name.to_string() });
        }
    };
    let zeros = [0u8; ALIGN];
    for (i, it) in p.items.iter().enumerate() {
        if opts.cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        report(done, i, &it.name);
        let nbytes = it.bytes()?;
        match &it.kind {
            Kind::Float { t, rows, cols, perm } => {
                let src = p.st.bytes(t);
                let (se, oe) = (t.dtype.size().ok_or_else(|| bad_cfg("unreadable dtype"))?, it.dtype.block().1);
                if perm.is_some() {
                    // a row permutation needs the whole tensor (a Q/K projection, a few MB)
                    let mut out = vec![0u8; nbytes];
                    fill_rows(src, t.dtype, *rows, *cols, perm.as_deref(), it.dtype, &mut out)?;
                    w.write_all(&out).map_err(io_err)?;
                    done += nbytes as u64;
                } else {
                    let per = (slab / (cols * se.max(oe)).max(1)).clamp(1, (*rows).max(1));
                    let mut out = vec![0u8; per * cols * oe];
                    let mut r0 = 0;
                    while r0 < *rows {
                        if opts.cancel.load(Ordering::Relaxed) {
                            return Err(cancelled());
                        }
                        let n = per.min(rows - r0);
                        let s = src.get(r0 * cols * se..(r0 + n) * cols * se).ok_or_else(|| bad_cfg("tensor size does not match its shape"))?;
                        fill_rows(s, t.dtype, n, *cols, None, it.dtype, &mut out[..n * cols * oe])?;
                        if fault(8) && r0 > 0 {
                            out[..cols * oe].fill(0); // planted bug of the tests
                        }
                        w.write_all(&out[..n * cols * oe]).map_err(io_err)?;
                        r0 += n;
                        done += (n * cols * oe) as u64;
                        report(done, i, &it.name);
                    }
                }
            }
            Kind::Gen(v) => {
                let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
                w.write_all(&bytes).map_err(io_err)?;
                done += bytes.len() as u64;
            }
            Kind::Cols { inner, order } => {
                // like a row permutation: the whole tensor (one projection)
                let mut out = vec![0u8; nbytes];
                qwen35_dir::fill_cols(&p.st, inner, order, it.dtype, &mut out)?;
                w.write_all(&out).map_err(io_err)?;
                done += nbytes as u64;
            }
            Kind::Quant { .. } | Kind::Deq { .. } => return Err(bad_cfg("quantized tensor in a float conversion")),
        }
        let pad = (pad_to(nbytes as u64) - nbytes as u64) as usize;
        w.write_all(&zeros[..pad]).map_err(io_err)?;
    }
    w.flush().map_err(io_err)?;
    let file = w.into_inner().map_err(|e| io_err(e.into_error()))?;
    file.sync_all().map_err(io_err)?;
    let written = file.metadata().map_err(io_err)?.len();
    drop(file);
    if written != p.total_file {
        return Err(coded("err_convert_size_mismatch", &[], "The converted file has an unexpected size; it was discarded."));
    }
    if output.exists() {
        return Err(coded_owned("err_convert_output_exists", vec![output.display().to_string()], format!("The output file already exists: {}", output.display())));
    }
    std::fs::rename(&part, output).map_err(io_err)?;
    guard.armed = false;
    Ok((written, ntens))
}

/// Converts the float model folder `dir` to the GGUF file `output` (see the module doc). Nothing is written when the folder
/// or the architecture is refused. `output` must not exist.
pub fn convert(dir: &Path, output: &Path, opts: &ConvertOpts) -> Result<Report, String> {
    let t0 = Instant::now();
    if output.exists() {
        return Err(coded_owned("err_convert_output_exists", vec![output.display().to_string()], format!("The output file already exists: {}", output.display())));
    }
    match opts.target {
        Target::Quant(q) => {
            // step 1: the float file (as stored), step 2: the quantizer; progress is shown as one bar over both steps
            let tmp = part_path(output, ".float.tmp");
            let guard = FileGuard { path: tmp.clone(), armed: true };
            if tmp.exists() {
                std::fs::remove_file(&tmp).map_err(io_err)?;
            }
            let scale1 = |d: u64, t: u64| (d, t.saturating_mul(2));
            let (float_bytes, _) = write_float(dir, &tmp, None, opts, &scale1)?;
            let total = float_bytes.saturating_mul(2);
            let qopts = quantize::Options {
                threads: opts.threads,
                allow_requantize: false,
                cancel: opts.cancel.clone(),
                progress: opts.progress.clone().map(|cb| {
                    Arc::new(move |pr: quantize::Progress| {
                        let frac = if pr.total == 0 { 0 } else { pr.done.min(pr.total) as u128 * float_bytes as u128 / pr.total as u128 } as u64;
                        cb(Progress { done: float_bytes + frac, total, tensor: pr.tensor, tensors: pr.tensors, name: pr.name });
                    }) as Arc<dyn Fn(quantize::Progress) + Send + Sync>
                }),
                slab_elems: 0,
                // the provenance names the folder the model came from, not the temporary float file
                source_name: dir.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default(),
                ..Default::default()
            };
            let rep = quantize::run(&tmp, output, q, &qopts).map_err(|e| {
                if crate::errcode::code_of(&e).as_deref() == Some("err_quant_cancelled") {
                    cancelled()
                } else {
                    e
                }
            })?;
            drop(guard); // the temporary float file is always removed
            Ok(Report { output_bytes: rep.output_bytes, tensors: rep.converted + rep.copied, elapsed_ms: t0.elapsed().as_millis() as u64, warnings: rep.warnings })
        }
        t => {
            let id = |d: u64, t: u64| (d, t);
            let (bytes, n) = write_float(dir, output, t.float_as(), opts, &id)?;
            Ok(Report { output_bytes: bytes, tensors: n, elapsed_ms: t0.elapsed().as_millis() as u64, warnings: Vec::new() })
        }
    }
}

/// Approximate size of a quantized output: bits per weight of each format on the 2-D tensors, F32 for the rest. Only an
/// estimate for the dialog (the exact size is known after the float step).
pub fn approx_quant_bytes(float_total: u64, dir: &Path, q: QType) -> Result<u64, String> {
    let cfg = read_config(dir)?;
    let hp = parse_hp(&cfg)?;
    let st = StDir::open(dir)?;
    let items = plan(&hp, &st, quant_default(&cfg)?, None)?;
    let bpw = q.approx_bpw();
    let (mut two_d, mut rest) = (0f64, 0f64);
    for it in &items {
        let n: usize = it.dims.iter().product();
        if it.dims.len() == 2 {
            two_d += n as f64;
        } else {
            rest += it.bytes().unwrap_or(0) as f64;
        }
    }
    let _ = float_total;
    Ok((two_d * bpw / 8.0 + rest) as u64)
}

#[cfg(test)]
#[path = "convert_tests.rs"]
pub(crate) mod tests;
