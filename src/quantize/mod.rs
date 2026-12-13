//! "Make this model smaller" (D123): Buriti's own GGUF quantizer, no `llama-quantize` involved.
//!
//! `plan` reads only the header and says what would happen (format of each tensor, output size, warnings); `run` rewrites
//! the file tensor by tensor (at most a few slabs of rows are in memory at once, never the whole model), writes to
//! `<output>.part` and renames it only when everything succeeded. The formats and the rules that choose the format of
//! each tensor are ports of ggml's (see `kernels.rs` and `rules.rs`), so a file made here can be compared byte for byte
//! with one made by `llama-quantize` (no importance matrix on either side).
//!
//! Errors and warnings are coded strings (`errcode::coded`): the UI translates them by their `err_quant_*` /
//! `warn_quant_*` code. Pure Rust, no platform-specific API: it compiles on Windows, Linux, macOS and ARM.

pub(crate) mod header;
pub(crate) mod kernels;
mod rules;
#[cfg(test)]
mod tests;

use std::{
    fs::File,
    io::{BufWriter, Read, Seek, SeekFrom, Write},
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Instant,
};

use serde::Serialize;

use crate::{
    errcode::{coded, coded_owned},
    native::{
        gguf::{Dtype, Gguf, Value},
        quant::dequant_row,
    },
};

/// The files this module can write.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Serialize)]
pub enum QType {
    Q8_0,
    Q4_0,
    Q5_0,
    #[serde(rename = "Q4_K_M")]
    Q4KM,
    #[serde(rename = "Q5_K_M")]
    Q5KM,
}

impl QType {
    pub const ALL: [QType; 5] = [QType::Q8_0, QType::Q4_0, QType::Q5_0, QType::Q4KM, QType::Q5KM];

    pub fn name(self) -> &'static str {
        match self {
            QType::Q8_0 => "Q8_0",
            QType::Q4_0 => "Q4_0",
            QType::Q5_0 => "Q5_0",
            QType::Q4KM => "Q4_K_M",
            QType::Q5KM => "Q5_K_M",
        }
    }

    pub fn parse(s: &str) -> Result<QType, String> {
        let t = s.trim().to_ascii_uppercase().replace('-', "_");
        QType::ALL
            .into_iter()
            .find(|q| q.name() == t || q.name().replace('_', "") == t.replace('_', ""))
            .ok_or_else(|| coded("err_quant_unknown_type", &[s], format!("Unknown quantization type: {s}")))
    }

    /// `general.file_type` value (llama.cpp's `llama_ftype`).
    pub fn ftype(self) -> u32 {
        match self {
            QType::Q8_0 => 7,
            QType::Q4_0 => 2,
            QType::Q5_0 => 8,
            QType::Q4KM => 15,
            QType::Q5KM => 17,
        }
    }

    fn default_type(self) -> Dtype {
        match self {
            QType::Q8_0 => Dtype::Q8_0,
            QType::Q4_0 => Dtype::Q4_0,
            QType::Q5_0 => Dtype::Q5_0,
            QType::Q4KM => Dtype::Q4K,
            QType::Q5KM => Dtype::Q5K,
        }
    }
}

/// A tensor format: one of Buriti's `Dtype`s, or a plain type this module only copies (I8..I64, F64).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Fmt {
    Dt(Dtype),
    Raw { id: u32, elem: usize },
}

impl Fmt {
    fn from_id(id: u32) -> Option<Fmt> {
        if let Some(d) = kernels::from_ggml_id(id) {
            return Some(Fmt::Dt(d));
        }
        match id {
            24 => Some(Fmt::Raw { id, elem: 1 }),
            25 => Some(Fmt::Raw { id, elem: 2 }),
            26 => Some(Fmt::Raw { id, elem: 4 }),
            27 | 28 => Some(Fmt::Raw { id, elem: 8 }),
            _ => None,
        }
    }
    fn id(self) -> u32 {
        match self {
            Fmt::Dt(d) => kernels::ggml_id(d),
            Fmt::Raw { id, .. } => id,
        }
    }
    fn name(self) -> String {
        match self {
            Fmt::Dt(d) => Dtype::NAMES[d as usize].to_string(),
            Fmt::Raw { id, .. } => ["I8", "I16", "I32", "I64", "F64"][(id - 24) as usize].to_string(),
        }
    }
    /// bytes of `n` elements (`None` when `n` does not fill whole blocks)
    fn bytes(self, n: u64) -> Option<u64> {
        match self {
            Fmt::Dt(d) => {
                let (be, bb) = d.block();
                (n % be as u64 == 0).then(|| n / be as u64 * bb as u64)
            }
            Fmt::Raw { elem, .. } => n.checked_mul(elem as u64),
        }
    }
    fn quantized(self) -> bool {
        matches!(self, Fmt::Dt(d) if kernels::is_quantized(d))
    }
}

#[derive(Clone, Serialize, Debug)]
pub struct TensorPlan {
    pub name: String,
    pub dims: Vec<u64>,
    pub from: String,
    pub to: String,
    pub from_bytes: u64,
    pub to_bytes: u64,
    /// "copy" (bytes untouched) or "convert" (re-encoded)
    pub action: &'static str,
    /// the row length does not fit the block of the wanted format, so a compatible one is used
    pub fallback: bool,
    #[serde(skip)]
    to_id: u32,
    #[serde(skip)]
    from_id: u32,
}

#[derive(Clone, Serialize, Debug)]
pub struct Plan {
    pub qtype: QType,
    pub arch: String,
    pub tensors: Vec<TensorPlan>,
    /// size of the input file
    pub input_bytes: u64,
    /// exact size of the output file
    pub output_bytes: u64,
    pub converted: usize,
    pub copied: usize,
    pub fallbacks: usize,
    /// some tensor to convert is already quantized: needs `Options::allow_requantize`
    pub needs_requantize: bool,
    /// coded warnings (`warn_quant_*`)
    pub warnings: Vec<String>,
}

#[derive(Clone, Serialize, Debug)]
pub struct Estimate {
    pub qtype: QType,
    pub output_bytes: u64,
}

#[derive(Clone, Serialize, Debug)]
pub struct Progress {
    /// input bytes processed so far / in total
    pub done: u64,
    pub total: u64,
    /// 1-based index of the tensor being processed, and how many there are
    pub tensor: usize,
    pub tensors: usize,
    pub name: String,
}

#[derive(Clone, Serialize, Debug)]
pub struct Report {
    pub input_bytes: u64,
    pub output_bytes: u64,
    pub converted: usize,
    pub copied: usize,
    pub fallbacks: usize,
    pub elapsed_ms: u64,
    pub warnings: Vec<String>,
}

pub struct Options {
    /// worker threads; 0 = all the CPU threads
    pub threads: usize,
    /// accept a source that is already quantized (loses quality)
    pub allow_requantize: bool,
    /// set to true to stop; the partial file is deleted
    pub cancel: Arc<AtomicBool>,
    pub progress: Option<Arc<dyn Fn(Progress) + Send + Sync>>,
    /// elements per slab of rows (0 = default, 8M); only tests change it
    pub slab_elems: usize,
}

impl Default for Options {
    fn default() -> Self {
        Options { threads: 0, allow_requantize: false, cancel: Arc::new(AtomicBool::new(false)), progress: None, slab_elems: 0 }
    }
}

// ------------------------------------------------------------------------------------------------ source and plan

struct Source {
    path: PathBuf,
    len: u64,
    gguf: Gguf,
    hdr: header::RawHeader,
    alignment: usize,
}

fn nelements(dims: &[u64]) -> Option<u64> {
    dims.iter().try_fold(1u64, |a, d| a.checked_mul(*d))
}

impl Source {
    fn open(path: &Path) -> Result<Source, String> {
        let gguf = Gguf::open(path)?;
        if !gguf.shards.is_empty() {
            let n = gguf.shards.len().to_string();
            return Err(coded("err_split_native", &[&n], format!("This model is split in {n} files and this tool reads one file. Use the llama.cpp engine.")));
        }
        let len = gguf.mmap.len() as u64;
        let alignment = gguf.meta.get("general.alignment").and_then(Value::as_u64).unwrap_or(32).max(1) as usize;
        let hdr = header::scan(&gguf.mmap, alignment)?;
        let s = Source { path: path.to_path_buf(), len, gguf, hdr, alignment };
        // every tensor must be known and lie inside the file
        for t in &s.hdr.tensors {
            let fmt = Fmt::from_id(t.ty).ok_or_else(|| coded_owned("err_quant_unsupported_tensor", vec![t.name.clone(), t.ty.to_string()], format!("Tensor {} has a type this tool cannot handle (ggml type {}).", t.name, t.ty)))?;
            let bad = || coded("err_quant_bad_input", &[], "The model file is truncated or corrupted.");
            let n = nelements(&t.dims).ok_or_else(bad)?;
            let bytes = fmt.bytes(n).ok_or_else(bad)?;
            let end = (s.hdr.data_start as u64).checked_add(t.offset).and_then(|o| o.checked_add(bytes)).ok_or_else(bad)?;
            if end > len {
                return Err(bad());
            }
        }
        Ok(s)
    }

    fn meta_u64(&self, key: &str) -> Option<u64> {
        match self.gguf.meta.get(key)? {
            Value::A(a) => a.first().and_then(Value::as_u64),
            v => v.as_u64(),
        }
    }
}

fn pad_to(n: u64, align: usize) -> u64 {
    let a = align as u64;
    n.div_ceil(a) * a
}

fn build_plan(src: &Source, q: QType) -> Result<Plan, String> {
    let arch = src.gguf.meta.get("general.architecture").and_then(Value::as_str).unwrap_or("").to_string();
    let n_layer = src.meta_u64(&format!("{arch}.block_count")).unwrap_or(0) as usize;
    let n_head = src.meta_u64(&format!("{arch}.attention.head_count")).unwrap_or(0);
    let n_head_kv = src.meta_u64(&format!("{arch}.attention.head_count_kv")).unwrap_or(n_head);
    let hp = rules::Hparams {
        n_expert: src.meta_u64(&format!("{arch}.expert_count")).unwrap_or(0) as u32,
        // llama.cpp calls a 80-layer Llama with grouped-query attention "70B" (it gets more bits for attn_v)
        is_70b: arch == "llama" && n_layer == 80 && n_head != n_head_kv,
        arch: arch.clone(),
        n_layer,
    };
    let tensors = &src.hdr.tensors;
    // ggml visits the tensors sorted by (layer, name); its counters depend on that order
    let mut order: Vec<usize> = (0..tensors.len()).collect();
    order.sort_by(|&a, &b| (rules::layer_of(&tensors[a].name), &tensors[a].name).cmp(&(rules::layer_of(&tensors[b].name), &tensors[b].name)));
    let cats: Vec<rules::Cat> = tensors.iter().map(|t| rules::category(&t.name)).collect();
    let mut st = rules::State {
        n_attention_wv: cats.iter().filter(|c| matches!(c, rules::Cat::AttnV | rules::Cat::AttnQkv | rules::Cat::AttnKvB)).count(),
        i_attention_wv: 0,
        i_ffn_down: 0,
        has_tied_embeddings: !cats.contains(&rules::Cat::Output),
    };
    let mut plans: Vec<Option<TensorPlan>> = vec![None; tensors.len()];
    let (mut fallbacks, mut converted, mut copied) = (0usize, 0usize, 0usize);
    let mut needs_requantize = false;
    for &i in &order {
        let t = &tensors[i];
        let from = Fmt::from_id(t.ty).expect("checked in Source::open");
        let n = nelements(&t.dims).unwrap();
        let ne0 = t.dims[0];
        let from_bytes = from.bytes(n).unwrap();
        let mut to = from;
        let mut fb = false;
        if rules::allows_quantization(&t.name, t.dims.len()) && matches!(from, Fmt::Dt(_)) {
            let sel = rules::select(q, &t.name, ne0, cats[i], &hp, &mut st)?;
            let (d, f) = rules::fallback(sel, ne0);
            to = Fmt::Dt(d);
            fb = f;
        }
        if fb {
            fallbacks += 1;
        }
        let (action, to_bytes) = if to == from {
            copied += 1;
            ("copy", from_bytes)
        } else {
            converted += 1;
            if from.quantized() {
                needs_requantize = true;
            }
            ("convert", to.bytes(n).expect("row length fits the block of the target"))
        };
        plans[i] = Some(TensorPlan {
            name: t.name.clone(),
            dims: t.dims.clone(),
            from: from.name(),
            to: to.name(),
            from_bytes,
            to_bytes,
            action,
            fallback: fb,
            to_id: to.id(),
            from_id: from.id(),
        });
    }
    let plans: Vec<TensorPlan> = plans.into_iter().map(|p| p.unwrap()).collect();
    let (hdr_bytes, _) = out_header(src, q, &plans);
    let output_bytes = hdr_bytes.len() as u64 + plans.iter().map(|p| pad_to(p.to_bytes, src.alignment)).sum::<u64>();
    let mut warnings = Vec::new();
    if fallbacks > 0 {
        warnings.push(coded_owned(
            "warn_quant_fallback",
            vec![fallbacks.to_string()],
            format!("{fallbacks} tensor(s) have a row length that does not fit the chosen format and use a compatible one instead (llama.cpp does the same)."),
        ));
    }
    if needs_requantize {
        warnings.push(coded("warn_quant_requantize", &[], "The model is already quantized: converting it again loses quality."));
    }
    if output_bytes > src.len {
        warnings.push(coded("warn_quant_bigger", &[], "The result is larger than the original file."));
    }
    Ok(Plan {
        qtype: q,
        arch,
        tensors: plans,
        input_bytes: src.len,
        output_bytes,
        converted,
        copied,
        fallbacks,
        needs_requantize,
        warnings,
    })
}

/// The output header and the data offset of each tensor.
fn out_header(src: &Source, q: QType, plans: &[TensorPlan]) -> (Vec<u8>, Vec<u64>) {
    let mut entries: Vec<Vec<u8>> = Vec::with_capacity(src.hdr.kvs.len() + 2);
    let (mut has_ft, mut has_qv) = (false, false);
    for kv in &src.hdr.kvs {
        match kv.key.as_str() {
            "general.file_type" => {
                has_ft = true;
                entries.push(header::kv_u32(&kv.key, q.ftype()));
            }
            "general.quantization_version" => {
                has_qv = true;
                entries.push(header::kv_u32(&kv.key, 2));
            }
            _ => entries.push(src.gguf.mmap[kv.start..kv.end].to_vec()),
        }
    }
    if !has_qv {
        entries.push(header::kv_u32("general.quantization_version", 2));
    }
    if !has_ft {
        entries.push(header::kv_u32("general.file_type", q.ftype()));
    }
    let mut offsets = Vec::with_capacity(plans.len());
    let mut off = 0u64;
    for p in plans {
        offsets.push(off);
        off += pad_to(p.to_bytes, src.alignment);
    }
    let out: Vec<header::OutTensor> =
        plans.iter().zip(&offsets).map(|(p, o)| header::OutTensor { name: &p.name, dims: &p.dims, ty: p.to_id, offset: *o }).collect();
    (header::build(src.hdr.version, &entries, &out, src.alignment), offsets)
}

/// What would happen if `input` were converted to `q`: format of every tensor, exact output size, warnings.
/// Reads only the header.
pub fn plan(input: &Path, q: QType) -> Result<Plan, String> {
    build_plan(&Source::open(input)?, q)
}

/// The output size for each of the offered formats (one header read).
pub fn estimates(input: &Path) -> Result<Vec<Estimate>, String> {
    let src = Source::open(input)?;
    QType::ALL.into_iter().map(|q| build_plan(&src, q).map(|p| Estimate { qtype: q, output_bytes: p.output_bytes })).collect()
}

// ------------------------------------------------------------------------------------------------ run

struct PartGuard {
    path: PathBuf,
    armed: bool,
}

impl Drop for PartGuard {
    fn drop(&mut self) {
        if self.armed {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

fn io_err(e: std::io::Error) -> String {
    coded("err_quant_io", &[&e.to_string()], format!("Could not read or write the file: {e}"))
}

fn cancelled() -> String {
    coded("err_quant_cancelled", &[], "Quantization cancelled.")
}

fn norm_path(p: &Path) -> String {
    let s = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf()).to_string_lossy().to_string();
    if cfg!(windows) {
        s.to_lowercase()
    } else {
        s
    }
}

fn part_path(out: &Path) -> PathBuf {
    let mut s = out.as_os_str().to_os_string();
    s.push(".part");
    PathBuf::from(s)
}

/// Converts `input` to `output` in format `q`. Writes `<output>.part` and renames it at the end; any error or
/// cancellation deletes the partial file.
pub fn run(input: &Path, output: &Path, q: QType, opts: &Options) -> Result<Report, String> {
    let t0 = Instant::now();
    if norm_path(input) == norm_path(output) {
        return Err(coded("err_quant_same_file", &[], "The output file must be different from the input file."));
    }
    if output.exists() {
        return Err(coded_owned(
            "err_quant_output_exists",
            vec![output.display().to_string()],
            format!("The output file already exists: {}", output.display()),
        ));
    }
    let src = Source::open(input)?;
    let plan = build_plan(&src, q)?;
    if plan.needs_requantize && !opts.allow_requantize {
        return Err(coded("err_quant_already_quantized", &[], "This model is already quantized. Converting it again loses quality; allow it explicitly to continue."));
    }
    if plan.converted == 0 {
        return Err(coded("err_quant_nothing_to_do", &[], "The model already has this format; there is nothing to convert."));
    }
    let threads = if opts.threads == 0 { std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1) } else { opts.threads }.clamp(1, 256);
    let slab_elems = if opts.slab_elems == 0 { 8 << 20 } else { opts.slab_elems };

    let part = part_path(output);
    let mut guard = PartGuard { path: part.clone(), armed: true };
    let mut w = BufWriter::with_capacity(1 << 20, File::create(&part).map_err(io_err)?);
    let (hdr_bytes, _offsets) = out_header(&src, q, &plan.tensors);
    w.write_all(&hdr_bytes).map_err(io_err)?;
    let mut f = File::open(input).map_err(io_err)?;

    let total: u64 = plan.tensors.iter().map(|p| p.from_bytes).sum();
    let mut done = 0u64;
    let ntens = plan.tensors.len();
    let report = |done: u64, i: usize, name: &str| {
        if let Some(cb) = &opts.progress {
            cb(Progress { done, total, tensor: i + 1, tensors: ntens, name: name.to_string() });
        }
    };
    let zeros = [0u8; 4096];
    for (i, (p, rt)) in plan.tensors.iter().zip(&src.hdr.tensors).enumerate() {
        if opts.cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        let abs = src.hdr.data_start as u64 + rt.offset;
        f.seek(SeekFrom::Start(abs)).map_err(io_err)?;
        report(done, i, &p.name);
        if p.action == "copy" {
            let mut left = p.from_bytes;
            let mut buf = vec![0u8; (8usize << 20).min(left.max(1) as usize)];
            while left > 0 {
                if opts.cancel.load(Ordering::Relaxed) {
                    return Err(cancelled());
                }
                let n = (buf.len() as u64).min(left) as usize;
                f.read_exact(&mut buf[..n]).map_err(io_err)?;
                w.write_all(&buf[..n]).map_err(io_err)?;
                left -= n as u64;
                done += n as u64;
                report(done, i, &p.name);
            }
        } else {
            let from = match Fmt::from_id(p.from_id) {
                Some(Fmt::Dt(d)) => d,
                _ => unreachable!("only Dtype tensors are converted"),
            };
            let to = match Fmt::from_id(p.to_id) {
                Some(Fmt::Dt(d)) => d,
                _ => unreachable!(),
            };
            let ne0 = p.dims[0] as usize;
            let nrows = (nelements(&p.dims).unwrap() / p.dims[0].max(1)) as usize;
            let (rs, rd) = (kernels::row_size(from, ne0), kernels::row_size(to, ne0));
            let rps = (slab_elems / ne0.max(1)).clamp(1, nrows.max(1));
            let mut inb = vec![0u8; rps * rs];
            let mut outb = vec![0u8; rps * rd];
            let mut r0 = 0;
            while r0 < nrows {
                let rows = rps.min(nrows - r0);
                f.read_exact(&mut inb[..rows * rs]).map_err(io_err)?;
                convert_rows(from, to, ne0, &inb[..rows * rs], &mut outb[..rows * rd], threads, &opts.cancel);
                if opts.cancel.load(Ordering::Relaxed) {
                    return Err(cancelled());
                }
                w.write_all(&outb[..rows * rd]).map_err(io_err)?;
                r0 += rows;
                done += (rows * rs) as u64;
                report(done, i, &p.name);
            }
        }
        // padding up to the alignment
        let mut pad = (pad_to(p.to_bytes, src.alignment) - p.to_bytes) as usize;
        while pad > 0 {
            let n = pad.min(zeros.len());
            w.write_all(&zeros[..n]).map_err(io_err)?;
            pad -= n;
        }
    }
    w.flush().map_err(io_err)?;
    let file = w.into_inner().map_err(|e| io_err(e.into_error()))?;
    file.sync_all().map_err(io_err)?;
    let written = file.metadata().map_err(io_err)?.len();
    drop(file);
    if written != plan.output_bytes {
        return Err(coded("err_quant_size_mismatch", &[], "The converted file has an unexpected size; it was discarded."));
    }
    std::fs::rename(&part, output).map_err(io_err)?;
    guard.armed = false;
    Ok(Report {
        input_bytes: src.len,
        output_bytes: written,
        converted: plan.converted,
        copied: plan.copied,
        fallbacks: plan.fallbacks,
        elapsed_ms: t0.elapsed().as_millis() as u64,
        warnings: plan.warnings,
    })
}

/// Re-encodes `rows` whole rows from `from` to `to`, splitting the rows among `threads` threads. The blocks are
/// independent, so the bytes do not depend on the thread count.
fn convert_rows(from: Dtype, to: Dtype, ne0: usize, input: &[u8], output: &mut [u8], threads: usize, cancel: &AtomicBool) {
    let (rs, rd) = (kernels::row_size(from, ne0), kernels::row_size(to, ne0));
    let rows = input.len() / rs;
    let nt = threads.min(rows).max(1);
    let per = rows.div_ceil(nt);
    let work = |inb: &[u8], outb: &mut [u8]| {
        let mut scratch = vec![0f32; ne0];
        for (ri, ro) in inb.chunks_exact(rs).zip(outb.chunks_exact_mut(rd)) {
            if cancel.load(Ordering::Relaxed) {
                return;
            }
            dequant_row(from, ri, &mut scratch);
            if to == Dtype::F16 {
                for (x, o) in scratch.iter().zip(ro.chunks_exact_mut(2)) {
                    o.copy_from_slice(&crate::native::f16::f32_to_f16(*x).to_le_bytes());
                }
            } else {
                kernels::quantize_row(to, &scratch, ro);
            }
        }
    };
    if nt == 1 {
        work(input, output);
        return;
    }
    std::thread::scope(|s| {
        for (inb, outb) in input.chunks(per * rs).zip(output.chunks_mut(per * rd)) {
            s.spawn(|| work(inb, outb));
        }
    });
}
