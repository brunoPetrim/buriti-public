//! What FP8 would do to the weights of a GGUF file, measured on a sample of rows, without running the model.
//!
//! For every weight tensor (two or more dimensions) a few rows are turned into f32 with the engine's own decoder (`quant::dequant_row`),
//! scaled so that the largest sampled weight becomes the largest finite value of the layout (one scale per tensor), rounded to FP8 and
//! back, and compared with the f32 row: `sqrt(sum((w - w')^2) / sum(w^2))`, the root mean square of the change over the root mean
//! square of the weights.
//!
//! WHAT THE REFERENCE IS (the page must say it): a tensor stored as F32, F16 or BF16 is compared with the file's own floating-point
//! numbers. A QUANTIZED tensor (Q4_K, IQ2_S, ...) has no floating-point original in the file, so the comparison is with the weights as
//! the file stores them, after decoding: the number is an EXTRA error on top of the file's own error against the original model, and
//! that own error cannot be measured from the file alone (`reference` = `dequantized`).
//!
//! Bounded time, stated as arithmetic (EXPECTED, never timed: nothing here has run). With `Limits::page()` a tensor gives at most
//! 2 runs of 12 rows (or every row when it has 36 or fewer) and at most about 65,536 weights. A 0.6B file (Qwen3 0.6B: 28 layers,
//! about 200 weight matrices of rows of 1,024 or 3,072 weights, and the token table) gives at most 200 * 24 * 3,072 = 14.7 million
//! weights. Each costs one decode and two encode/decode trips in f64, some 50 to 100 ns: 0.7 to 1.5 s on one core. The disk: 2 runs per
//! tensor are 400 places of the file; cold on a hard disk at 10 ms a seek that is 4 s, and nothing when the file is in the page cache
//! (the model is usually loaded). So about 1 to 6 s, and `Limits::time` (10 s) ends the scan early with `partial` set. The rows of a run
//! are next to each other so that a run is one seek; the price is a sample less spread than one of scattered rows.
//!
//! Not covered: activations (the model is not run), the effect on the answers, a scale per row or per channel, a scale chosen by a
//! search (the largest-weight rule is the simplest one), the full tensor (the scale comes from the sampled rows only, so a real
//! conversion, whose scale follows the largest weight of the WHOLE tensor, can differ a little).

use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::fp8::{self, Layout};
use super::plant;
use crate::native::gguf::{Dtype, Gguf, TensorInfo};
use crate::native::quant::dequant_row;

/// How much of a file is read.
#[derive(Clone, Copy, Debug)]
pub struct Limits {
    /// groups of neighbouring rows per tensor
    pub runs: usize,
    /// rows of a group
    pub rows_per_run: usize,
    /// about this many weights per tensor at most (long rows give fewer rows; never less than one row per run)
    pub max_weights: usize,
    /// the scan stops after this long and answers with what it has (`partial`)
    pub time: Duration,
}

impl Limits {
    /// The limits of the page (see the arithmetic at the top of the file).
    pub fn page() -> Limits {
        Limits { runs: 2, rows_per_run: 12, max_weights: 65_536, time: Duration::from_secs(10) }
    }
}

/// A row longer than this is not sampled (no weight matrix of a language model is this wide; it keeps the buffer of a malformed file small).
const MAX_ROW: usize = 1 << 20;

/// Sum of the squared change and of the squared weights over `n` weights.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Sums {
    pub err2: f64,
    pub ref2: f64,
    pub n: u64,
}

/// The largest magnitude among the finite weights (0 when there is none).
pub fn amax(w: &[f32]) -> f32 {
    w.iter().filter(|x| x.is_finite()).fold(0f32, |m, x| m.max(x.abs()))
}

/// The scale of a tensor: its largest weight becomes the largest finite value of the layout. 1 for a tensor of zeros.
pub fn scale(l: Layout, amax: f32) -> f64 {
    if plant(11) || !(amax > 0.0) {
        return 1.0;
    }
    l.max_finite() as f64 / amax as f64
}

/// The change of `w` after a trip through FP8 with the scale of `amax`. Weights that are not finite are left out.
pub fn fp8_sums(l: Layout, w: &[f32], amax: f32) -> Sums {
    let s = scale(l, amax);
    let mut out = Sums::default();
    for &x in w {
        if !x.is_finite() {
            continue;
        }
        let d = fp8::round_trip(l, x, s) - x as f64;
        out.err2 += d * d;
        out.ref2 += x as f64 * x as f64;
        out.n += 1;
    }
    out
}

/// Root mean square of the change over root mean square of the weights. `None` when the weights are all zero (nothing to compare with).
pub fn rel(s: &Sums) -> Option<f64> {
    if !(s.ref2 > 0.0) || s.n == 0 {
        return None;
    }
    // plant 10: an absolute error (divided by the count), which depends on the size of the weights
    Some(if plant(10) { (s.err2 / s.n as f64).sqrt() } else { (s.err2 / s.ref2).sqrt() })
}

/// Where a tensor sits and how it is cut into rows. `None` for a type the engine does not read, a shape that does not tile into whole
/// blocks, or bytes outside the file.
#[derive(Clone, Copy, Debug)]
struct Geo {
    dtype: Dtype,
    ne0: usize,
    nrows: usize,
    row_bytes: usize,
    elements: u64,
    bytes: u64,
    /// two or more dimensions: a weight matrix (a table, a projection, a convolution kernel); one dimension: a norm weight or a bias
    matrix: bool,
}

fn geometry(info: &TensorInfo, file_len: usize) -> Option<Geo> {
    let dtype = Gguf::dtype_of(info)?;
    if info.dims.is_empty() || info.dims.contains(&0) {
        return None;
    }
    let (be, bb) = dtype.block();
    let ne0 = info.dims[0];
    if ne0 % be != 0 {
        return None;
    }
    let row_bytes = (ne0 / be).checked_mul(bb)?;
    let mut nrows = 1usize;
    for d in &info.dims[1..] {
        nrows = nrows.checked_mul(*d)?;
    }
    let bytes = nrows.checked_mul(row_bytes)?;
    let end = info.offset.checked_add(bytes)?;
    if end > file_len {
        return None;
    }
    let elements = (nrows as u64).checked_mul(ne0 as u64)?;
    Some(Geo { dtype, ne0, nrows, row_bytes, elements, bytes: bytes as u64, matrix: info.dims.len() >= 2 })
}

fn is_float(d: Dtype) -> bool {
    matches!(d, Dtype::F32 | Dtype::F16 | Dtype::BF16)
}

/// The rows to read, as `(first row, count)`: every row of a small tensor, else `runs` groups of neighbouring rows spread over it.
pub fn sample_rows(nrows: usize, ne0: usize, lim: &Limits) -> Vec<(usize, usize)> {
    let runs = lim.runs.max(1);
    let k = lim.rows_per_run.min(lim.max_weights / (ne0.max(1) * runs)).max(1);
    if nrows <= (runs + 1) * k {
        return vec![(0, nrows)];
    }
    (0..runs).map(|r| (((r + 1) * nrows / (runs + 1)).min(nrows - k), k)).collect()
}

/// Weighted sums of one layout over many tensors.
#[derive(Clone, Copy, Debug, Default)]
struct Acc {
    err2: f64,
    ref2: f64,
    rel_sum: f64,
    k: u32,
}

impl Acc {
    /// `s` are the sums of the sample of a tensor of `elements` weights: the sample stands for the whole tensor.
    fn add(&mut self, s: &Sums, elements: u64) {
        let Some(r) = rel(s) else { return };
        let w = elements as f64 / s.n as f64;
        self.err2 += w * s.err2;
        self.ref2 += w * s.ref2;
        self.rel_sum += r;
        self.k += 1;
    }

    fn value(&self) -> Option<f64> {
        if self.k == 0 || !(self.ref2 > 0.0) {
            return None;
        }
        // plant 14: the plain mean of the tensors, where a bias-sized tensor counts like the token table
        Some(if plant(14) { self.rel_sum / self.k as f64 } else { (self.err2 / self.ref2).sqrt() })
    }
}

/// The tensors of one storage format of the file.
#[derive(Clone, Debug)]
pub struct Row {
    pub format: &'static str,
    /// F32, F16 or BF16: the comparison is with the file's own floating-point numbers
    pub float: bool,
    pub tensors: u32,
    pub elements: u64,
    pub bytes: u64,
    pub fp8_bytes: u64,
    e4: Acc,
    e5: Acc,
}

impl Row {
    pub fn e4m3(&self) -> Option<f64> {
        self.e4.value()
    }
    pub fn e5m2(&self) -> Option<f64> {
        self.e5.value()
    }
    /// What the numbers of this row were compared with.
    pub fn reference(&self) -> &'static str {
        if self.float || plant(13) {
            "file"
        } else {
            "dequantized"
        }
    }
}

/// The answer of a scan.
#[derive(Clone, Debug)]
pub struct Report {
    pub rows: Vec<Row>,
    /// tensors of the file, the ones whose rows were sampled, and the ones that could not be read (unknown type or shape)
    pub tensors: u32,
    pub measured: u32,
    pub skipped: u32,
    pub elements: u64,
    pub file_bytes: u64,
    /// every weight matrix as one byte per weight plus a 4-byte scale, the other tensors as they are in the file
    pub fp8_bytes: u64,
    pub e4m3: Option<f64>,
    pub e5m2: Option<f64>,
    /// the weight tensor that E4M3 changes most: name, E4M3, E5M2
    pub worst: Option<(String, f64, f64)>,
    /// the time limit ended the scan before the last tensor
    pub partial: bool,
    pub ms: u64,
    pub limits: Limits,
}

/// Scans the file. `None` when `cancel` was set. Reads `g.mmap` only at the sampled rows; the order is the order of the file, so the
/// result is the same on every run that is not cut by the time limit.
pub fn measure(g: &Gguf, lim: &Limits, cancel: &AtomicBool) -> Option<Report> {
    let t0 = Instant::now();
    let file_len = g.mmap.len();
    let mut list: Vec<(&String, &TensorInfo)> = g.tensors.iter().collect();
    list.sort_by(|a, b| (a.1.offset, a.0).cmp(&(b.1.offset, b.0)));

    // pass 1, header only: sizes of the whole file (complete even when the time limit cuts pass 2)
    let mut rep = Report { rows: Vec::new(), tensors: list.len() as u32, measured: 0, skipped: 0, elements: 0, file_bytes: 0, fp8_bytes: 0, e4m3: None, e5m2: None, worst: None, partial: false, ms: 0, limits: *lim };
    let mut geos: Vec<Option<Geo>> = Vec::with_capacity(list.len());
    for (_, info) in &list {
        let geo = geometry(info, file_len);
        geos.push(geo);
        let Some(q) = geo else {
            rep.skipped += 1;
            continue;
        };
        let fp8 = if q.matrix {
            q.elements + 4
        } else if plant(12) {
            0
        } else {
            q.bytes
        };
        rep.elements += q.elements;
        rep.file_bytes += q.bytes;
        rep.fp8_bytes += fp8;
        let name = Dtype::NAMES[q.dtype as usize];
        let at = match rep.rows.iter().position(|r| r.format == name) {
            Some(i) => i,
            None => {
                rep.rows.push(Row { format: name, float: is_float(q.dtype), tensors: 0, elements: 0, bytes: 0, fp8_bytes: 0, e4: Acc::default(), e5: Acc::default() });
                rep.rows.len() - 1
            }
        };
        let row = &mut rep.rows[at];
        row.tensors += 1;
        row.elements += q.elements;
        row.bytes += q.bytes;
        row.fp8_bytes += fp8;
    }

    // pass 2: the sampled rows of every weight matrix
    let (mut all4, mut all5) = (Acc::default(), Acc::default());
    let mut buf: Vec<f32> = Vec::new();
    for ((name, info), geo) in list.iter().zip(&geos) {
        if cancel.load(Ordering::Relaxed) {
            return None;
        }
        let Some(q) = geo else { continue };
        if !q.matrix || q.ne0 > MAX_ROW {
            continue;
        }
        if t0.elapsed() >= lim.time {
            rep.partial = true;
            break;
        }
        buf.clear();
        for (first, count) in sample_rows(q.nrows, q.ne0, lim) {
            for r in first..first + count {
                let off = info.offset + r * q.row_bytes;
                let at = buf.len();
                buf.resize(at + q.ne0, 0.0);
                dequant_row(q.dtype, &g.mmap[off..off + q.row_bytes], &mut buf[at..]);
            }
        }
        let top = amax(&buf);
        let (s4, s5) = (fp8_sums(Layout::E4M3, &buf, top), fp8_sums(Layout::E5M2, &buf, top));
        rep.measured += 1;
        all4.add(&s4, q.elements);
        all5.add(&s5, q.elements);
        let fmt = Dtype::NAMES[q.dtype as usize];
        if let Some(row) = rep.rows.iter_mut().find(|r| r.format == fmt) {
            row.e4.add(&s4, q.elements);
            row.e5.add(&s5, q.elements);
        }
        if let (Some(a), Some(b)) = (rel(&s4), rel(&s5)) {
            if rep.worst.as_ref().map_or(true, |w| a > w.1) {
                rep.worst = Some((name.to_string(), a, b));
            }
        }
    }
    rep.e4m3 = all4.value();
    rep.e5m2 = all5.value();
    rep.rows.sort_by(|a, b| b.bytes.cmp(&a.bytes).then(a.format.cmp(&b.format)));
    rep.ms = t0.elapsed().as_millis() as u64;
    Some(rep)
}

fn bpw(bytes: u64, elements: u64) -> Option<f64> {
    (elements > 0).then(|| bytes as f64 * 8.0 / elements as f64)
}

/// The JSON the page reads (`web/lowprec.js`; `tools/lowprec.test.js` uses the same field names).
pub fn to_json(model: &str, r: &Report) -> Value {
    json!({
        "available": true,
        "model": model,
        "tensors": r.tensors,
        "measured": r.measured,
        "skipped": r.skipped,
        "partial": r.partial,
        "ms": r.ms,
        "elements": r.elements,
        "file_bytes": r.file_bytes,
        "bpw": bpw(r.file_bytes, r.elements),
        "fp8_bytes": r.fp8_bytes,
        "e4m3": r.e4m3,
        "e5m2": r.e5m2,
        "worst": r.worst.as_ref().map(|(n, a, b)| json!({ "name": n, "e4m3": a, "e5m2": b })),
        "sample": { "runs": r.limits.runs, "rows": r.limits.rows_per_run },
        "rows": r.rows.iter().map(|x| json!({
            "format": x.format,
            "reference": x.reference(),
            "tensors": x.tensors,
            "elements": x.elements,
            "bytes": x.bytes,
            "bpw": bpw(x.bytes, x.elements),
            "fp8_bytes": x.fp8_bytes,
            "e4m3": x.e4m3(),
            "e5m2": x.e5m2(),
        })).collect::<Vec<_>>(),
    })
}

pub fn unavailable(reason: &str) -> Value {
    json!({ "available": false, "reason": reason })
}
