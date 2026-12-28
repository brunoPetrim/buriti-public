//! "Plan by measured error" (A55-QUANT, ROADMAP-PERFORMANCE P16): uneven quantization chosen by measuring each tensor.
//!
//! The mix rules of `rules.rs` copy `llama-quantize` (one file type, a few hand-picked exceptions). This module does the other thing the
//! owner asked for: for a source model it MEASURES, per tensor, the reconstruction error of a short list of candidate formats, and picks
//! per tensor the format that gives the least total error for a size the user chooses ("about 4.5 bits per weight").
//!
//! * Error of one candidate on one tensor: a sample of rows (evenly spaced, `SAMPLE_ROWS`, deterministic) is quantized and dequantized;
//!   the score is the mean of `w_j * (x_j - y_j)^2`, where `w_j` is the importance weight of the column from the importance matrix
//!   (all ones without one, and then it is the plain mean squared error). The absolute error is the right quantity here because the
//!   damage a tensor does to the output grows with `|dW|^2` (weighted by how much each input column matters), not with the error
//!   relative to the size of the weights: a tensor with a few huge outliers has a large absolute error at low bit counts (the outliers
//!   inflate the scale of their groups) and so it is given the higher format.
//! * Allocation: for each tensor the candidates that are not worse in both size and error than another one are kept and reduced to
//!   their convex hull (error against bytes); then the steps of all the tensors are taken in the order of "error removed per extra
//!   byte", best first, until the size target is used up (the classic greedy of the Lagrangian relaxation; it is optimal for the
//!   points on the hulls). A step that would pass the target is skipped for that tensor and the others go on.
//! * Output: `name:<tensor>=<FORMAT>` choices (`Override`s) that the existing per-tensor machinery accepts as they are. A tensor
//!   whose name is part of another tensor's name (`output.weight` inside `attn_output.weight`) is given by category (`output`,
//!   `token_embd`) when that is possible and is otherwise left to the mix rules (listed in `unplanned`).
//! * Deterministic: the sample rows, the order of the candidates, the tie breaks (lowest tensor index) and the single-threaded
//!   evaluation of each tensor do not depend on the number of threads, so the same input gives the same plan.
//!
//! WHAT THIS DOES NOT PROVE: that the plan gives a better model than the mix rules at the same size. It minimizes the proxy above;
//! nothing here measured perplexity or the answers of a model.

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
};

use serde_json::{json, Value};

use super::{
    imatrix::{self, Imatrix},
    kernels, nelements, rules, Fmt, Override, Source,
};
use crate::{
    errcode::{coded, coded_owned},
    native::{gguf::Dtype, quant::dequant_row},
};

/// Test-only planted defects of this part (`BURITI_PLANT_A55_QUANT=<n>`, read once per process; always off in the program).
///   1 the importance weights are ignored in the score   2 the greedy takes the WORST step first   3 the size target is not enforced
///   4 candidates whose block does not fit the row length are not skipped   5 the sample takes the FIRST rows, not evenly spaced ones
///   6 the uniqueness check of `name:` choices is off   8 the hull is not built (dominated steps stay)   9 the plan id ignores the choices
///   10..12 the Q2_0 writer (see `q2_0.rs`)
#[cfg(test)]
pub(super) fn plant55(n: u32) -> bool {
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A55_QUANT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(super) fn plant55(_n: u32) -> bool {
    false
}

/// Rows measured per tensor and candidate.
pub const SAMPLE_ROWS: usize = 16;
/// The size targets the program accepts, in bits per weight.
pub const MIN_BPW: f64 = 1.5;
pub const MAX_BPW: f64 = 16.0;

/// The short list of candidates. IQ2_S and IQ3_S need the importance matrix to be good (and IQ2_S to be allowed at all).
pub fn default_candidates(has_imatrix: bool) -> Vec<Dtype> {
    let mut v = vec![Dtype::Q2K, Dtype::Q3K, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K, Dtype::Q8_0];
    if has_imatrix {
        v.push(Dtype::IQ2S);
        v.push(Dtype::IQ3S);
    }
    v
}

/// What a bit is spent for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Aim {
    /// the least total (weighted) squared error of the weights
    Absolute,
    /// the least total noise-to-signal ratio: the error of each tensor against the size of its own output, so a tensor of small weights in
    /// a late layer counts as much as one of large weights (the norms of the model rescale both)
    Relative,
}

#[derive(Clone, Debug)]
pub struct Request {
    /// size target: average bits per weight over the tensors that are planned
    pub target_bpw: f64,
    pub candidates: Vec<Dtype>,
    pub sample_rows: usize,
    pub aim: Aim,
    /// leave the word table and the output matrix to the mix rules. The error of a weight says little about them: in a model that uses one
    /// matrix for both, the plan gave it 2 bits (it is the largest one) and the answers got worse than those of the usual mix (D529)
    pub keep_output: bool,
}

impl Request {
    pub fn new(target_bpw: f64, has_imatrix: bool) -> Request {
        Request { target_bpw, candidates: default_candidates(has_imatrix), sample_rows: SAMPLE_ROWS, aim: Aim::Absolute, keep_output: false }
    }

    /// What the window asks for: the error of each tensor against its own output, without the word table and the output matrix.
    pub fn for_page(target_bpw: f64, has_imatrix: bool) -> Request {
        Request { aim: Aim::Relative, keep_output: true, ..Request::new(target_bpw, has_imatrix) }
    }
}

/// One tensor of the plan.
#[derive(Clone, Debug)]
pub struct Choice {
    pub name: String,
    pub to: Dtype,
    pub weights: u64,
    pub bytes: u64,
    /// the score that was minimized (weighted mean squared error of the sample)
    pub score: f64,
    /// plain `sqrt(sum d^2 / sum x^2)` of the sample, to show
    pub rel_rms: f64,
    /// the `Override` target that applies it (`name:<tensor>`, `output` or `token_embd`)
    pub target: String,
}

#[derive(Clone, Debug)]
pub struct ErrPlan {
    pub source: PathBuf,
    pub choices: Vec<Choice>,
    /// the choices as overrides, in the order of the tensors in the file
    pub overrides: Vec<Override>,
    pub target_bpw: f64,
    pub achieved_bpw: f64,
    pub weights: u64,
    pub bytes: u64,
    /// false when even the cheapest candidates are above the target
    pub reached: bool,
    /// tensors left to the mix rules (fewer than two usable candidates, or a name that cannot be given as a choice)
    pub unplanned: Vec<String>,
}

#[derive(Clone, Debug)]
pub(super) struct Step {
    pub(super) d: Dtype,
    pub(super) bytes: u64,
    pub(super) score: f64,
    pub(super) rel: f64,
}

fn cancelled() -> String {
    coded("err_quant_cancelled", &[], "Quantization cancelled.")
}

/// The steps (hull of error against bytes, cheapest first) of one tensor; empty for a tensor that is not planned.
fn eval_tensor(data: &[u8], data_start: usize, t: &super::header::RawTensor, cands: &[Dtype], im: Option<&Imatrix>, sample_rows: usize, aim: Aim, cancel: &AtomicBool) -> Result<Vec<Step>, String> {
    let from = match Fmt::from_id(t.ty) {
        Some(Fmt::Dt(d)) => d,
        _ => return Ok(Vec::new()),
    };
    let ne0 = t.dims[0] as usize;
    let n = nelements(&t.dims).unwrap_or(0);
    let nrows = (n / t.dims[0].max(1)) as usize;
    if ne0 == 0 || nrows == 0 {
        return Ok(Vec::new());
    }
    let nrpe = (t.dims.get(1).copied().unwrap_or(1) as usize).max(1);
    let qw: Option<Vec<f32>> = match im {
        Some(im) => imatrix::weights_for(im, &t.name, ne0, nrows / nrpe)?,
        None => None,
    };
    // the sample: evenly spaced rows (a plant takes the first ones)
    let r = sample_rows.min(nrows).max(1);
    let rs = kernels::row_size(from, ne0);
    let mut rows: Vec<(usize, Vec<f32>)> = Vec::with_capacity(r);
    for k in 0..r {
        let row = if plant55(5) { k } else { k * nrows / r };
        let start = data_start + t.offset as usize + row * rs;
        let mut x = vec![0f32; ne0];
        dequant_row(from, &data[start..start + rs], &mut x);
        rows.push((row, x));
    }
    let mut steps: Vec<Step> = Vec::new();
    for &d in cands {
        if cancel.load(Ordering::Relaxed) {
            return Err(cancelled());
        }
        if !kernels::can_produce(d) {
            continue;
        }
        let (_, fb) = rules::fallback(d, ne0 as u64);
        if fb && !plant55(4) {
            continue; // the row length does not fit the block: the quantizer would use another format
        }
        if qw.is_none() && rules::requires_imatrix(d, &t.name) {
            continue; // llama-quantize (and this program) refuse these formats for a tensor without importance data
        }
        let rd = kernels::row_size(d, ne0);
        let mut q = vec![0u8; rd];
        let mut y = vec![0f32; ne0];
        let (mut wsum, mut plain, mut sig, mut wsig) = (0f64, 0f64, 0f64, 0f64);
        for (row, x) in &rows {
            let w: Option<&[f32]> = qw.as_deref().map(|q| {
                let e = row / nrpe;
                &q[e * ne0..(e + 1) * ne0]
            });
            kernels::quantize_row_w(d, x, w, &mut q);
            dequant_row(d, &q, &mut y);
            let wt: Option<&[f32]> = if plant55(1) { None } else { w };
            for j in 0..ne0 {
                let diff = (x[j] - y[j]) as f64;
                let wj = wt.map_or(1.0, |w| w[j] as f64);
                wsum += wj * diff * diff;
                plain += diff * diff;
                sig += (x[j] as f64) * (x[j] as f64);
                wsig += wj * (x[j] as f64) * (x[j] as f64);
            }
        }
        let score = match aim {
            Aim::Absolute => wsum / (rows.len() * ne0) as f64,
            // divided by the weights because the greedy multiplies by them: the total is the sum of the ratios of the tensors
            Aim::Relative if wsig > 0.0 => wsum / wsig / n as f64,
            Aim::Relative => 0.0,
        };
        if !score.is_finite() {
            continue;
        }
        let rel = if sig > 0.0 { (plain / sig).sqrt() } else { 0.0 };
        steps.push(Step { d, bytes: rd as u64 * nrows as u64, score, rel });
    }
    Ok(hull(steps))
}

/// Cheapest first; same size: the lower error (the first one on a tie); then only the steps that lower the error; then the convex hull.
pub(super) fn hull(mut steps: Vec<Step>) -> Vec<Step> {
    steps.sort_by(|a, b| a.bytes.cmp(&b.bytes).then((a.d as usize).cmp(&(b.d as usize))));
    let mut dedup: Vec<Step> = Vec::new();
    for s in steps {
        if let Some(last) = dedup.last_mut() {
            if last.bytes == s.bytes {
                if s.score < last.score {
                    *last = s;
                }
                continue;
            }
        }
        dedup.push(s);
    }
    let mut nd: Vec<Step> = Vec::new();
    for s in dedup {
        if nd.last().is_none_or(|l| s.score < l.score) {
            nd.push(s);
        }
    }
    if plant55(8) {
        return nd;
    }
    let mut out: Vec<Step> = Vec::new();
    for s in nd {
        while out.len() >= 2 {
            let (a, b) = (&out[out.len() - 2], &out[out.len() - 1]);
            let s1 = (a.score - b.score) / (b.bytes - a.bytes) as f64;
            let s2 = (b.score - s.score) / (s.bytes - b.bytes) as f64;
            if s1 < s2 {
                out.pop();
            } else {
                break;
            }
        }
        out.push(s);
    }
    out
}

/// The `Override` target that gives exactly this tensor, or `None` when the name cannot be told apart from another tensor's.
fn override_target(name: &str, names: &[&str]) -> Option<String> {
    let unique = plant55(6) || !names.iter().any(|o| *o != name && o.contains(name));
    if unique {
        return Some(format!("name:{name}"));
    }
    match rules::category(name) {
        rules::Cat::Output => Some("output".to_string()),
        rules::Cat::TokenEmbd => Some("token_embd".to_string()),
        _ => None,
    }
}

struct Planned {
    idx: usize,
    weights: u64,
    target: String,
    hull: Vec<Step>,
    pos: usize,
    done: bool,
}

/// Measures the tensors of `input` and plans the formats for `req.target_bpw` bits per weight. Reads only the sampled rows.
pub fn plan_by_error(input: &Path, req: &Request, im: Option<&Imatrix>, cancel: &AtomicBool) -> Result<ErrPlan, String> {
    if !(MIN_BPW..=MAX_BPW).contains(&req.target_bpw) || !req.target_bpw.is_finite() {
        return Err(coded_owned(
            "err_quant_plan_bpw",
            vec![MIN_BPW.to_string(), MAX_BPW.to_string()],
            format!("The size target must be between {MIN_BPW} and {MAX_BPW} bits per weight."),
        ));
    }
    let src = Source::open(input)?;
    let tensors = &src.hdr.tensors;
    let names: Vec<&str> = tensors.iter().map(|t| t.name.as_str()).collect();
    let candidates: Vec<usize> = (0..tensors.len())
        .filter(|&i| rules::allows_quantization(&tensors[i].name, tensors[i].dims.len()) && matches!(Fmt::from_id(tensors[i].ty), Some(Fmt::Dt(_))))
        .collect();
    let (kept, candidates): (Vec<usize>, Vec<usize>) =
        candidates.into_iter().partition(|&i| req.keep_output && matches!(rules::category(&tensors[i].name), rules::Cat::Output | rules::Cat::TokenEmbd));
    if candidates.is_empty() {
        return Err(coded("err_quant_plan_nothing", &[], "This model has no tensor the plan can measure."));
    }
    // measure, a few tensors at a time (each tensor is evaluated by one thread, in a fixed order: the result does not depend on the threads)
    let data: &[u8] = &src.gguf.mmap;
    let data_start = src.hdr.data_start;
    let nt = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1).clamp(1, 4).min(candidates.len());
    let mut results: Vec<Option<Result<Vec<Step>, String>>> = (0..candidates.len()).map(|_| None).collect();
    std::thread::scope(|s| {
        let handles: Vec<_> = (0..nt)
            .map(|w| {
                let (cands_idx, cl, rq, aim) = (&candidates, &req.candidates, req.sample_rows, req.aim);
                s.spawn(move || {
                    let mut out = Vec::new();
                    for k in (w..cands_idx.len()).step_by(nt) {
                        out.push((k, eval_tensor(data, data_start, &tensors[cands_idx[k]], cl, im, rq, aim, cancel)));
                    }
                    out
                })
            })
            .collect();
        for h in handles {
            match h.join() {
                Ok(list) => {
                    for (k, r) in list {
                        results[k] = Some(r);
                    }
                }
                Err(_) => {
                    for r in results.iter_mut().filter(|r| r.is_none()) {
                        *r = Some(Err(coded("err_quant_io", &["internal failure"], "Could not read or write the file: internal failure")));
                    }
                }
            }
        }
    });
    let mut planned: Vec<Planned> = Vec::new();
    let mut unplanned: Vec<String> = kept.iter().map(|&i| tensors[i].name.clone()).collect();
    for (k, r) in results.into_iter().enumerate() {
        let i = candidates[k];
        let hull = r.unwrap_or_else(|| Ok(Vec::new()))?;
        let t = &tensors[i];
        let target = override_target(&t.name, &names);
        match (hull.len() >= 2, target) {
            (true, Some(target)) => {
                let w = nelements(&t.dims).unwrap_or(0);
                planned.push(Planned { idx: i, weights: w, target, hull, pos: 0, done: false });
            }
            _ => unplanned.push(t.name.clone()),
        }
    }
    if planned.is_empty() {
        return Err(coded("err_quant_plan_nothing", &[], "This model has no tensor the plan can measure."));
    }
    let total_weights: u64 = planned.iter().map(|p| p.weights).sum();
    let budget = (req.target_bpw * total_weights as f64 / 8.0).floor() as u64;
    let mut cur: u64 = planned.iter().map(|p| p.hull[0].bytes).sum();
    let reached = cur <= budget;
    // greedy: the step that removes the most error per extra byte, while it fits
    loop {
        let mut best: Option<(usize, f64)> = None;
        for (k, p) in planned.iter().enumerate() {
            if p.done || p.pos + 1 >= p.hull.len() {
                continue;
            }
            let (a, b) = (&p.hull[p.pos], &p.hull[p.pos + 1]);
            let ratio = (a.score - b.score) * p.weights as f64 / (b.bytes - a.bytes) as f64;
            let better = match best {
                None => true,
                Some((_, r)) => {
                    if plant55(2) {
                        ratio < r
                    } else {
                        ratio > r
                    }
                }
            };
            if better {
                best = Some((k, ratio));
            }
        }
        let Some((k, _)) = best else { break };
        let p = &mut planned[k];
        let extra = p.hull[p.pos + 1].bytes - p.hull[p.pos].bytes;
        if cur + extra > budget && !plant55(3) {
            p.done = true;
            continue;
        }
        p.pos += 1;
        cur += extra;
    }
    let mut choices = Vec::with_capacity(planned.len());
    let mut overrides = Vec::with_capacity(planned.len());
    for p in &planned {
        let s = &p.hull[p.pos];
        let name = tensors[p.idx].name.clone();
        overrides.push(Override { target: p.target.clone(), to: Dtype::NAMES[s.d as usize].to_string() });
        choices.push(Choice { name, to: s.d, weights: p.weights, bytes: s.bytes, score: s.score, rel_rms: s.rel, target: p.target.clone() });
    }
    let bytes: u64 = choices.iter().map(|c| c.bytes).sum();
    Ok(ErrPlan {
        source: input.to_path_buf(),
        achieved_bpw: bytes as f64 * 8.0 / total_weights as f64,
        choices,
        overrides,
        target_bpw: req.target_bpw,
        weights: total_weights,
        bytes,
        reached,
        unplanned,
    })
}

// ------------------------------------------------------------------------------------------------ the plans the window asked for

fn fnv64(h: &mut u64, b: &[u8]) {
    for x in b {
        *h ^= *x as u64;
        *h = h.wrapping_mul(0x100000001b3);
    }
}

/// The id of a plan: a hash of the source path, the target and the choices, so the same plan always has the same id.
pub fn plan_id(plan: &ErrPlan) -> String {
    let mut h = 0xcbf29ce484222325u64;
    fnv64(&mut h, plan.source.to_string_lossy().as_bytes());
    fnv64(&mut h, &plan.target_bpw.to_bits().to_le_bytes());
    if !plant55(9) {
        fnv64(&mut h, super::render_overrides(&plan.overrides).as_bytes());
    }
    format!("{h:016x}")
}

/// How many plans stay in memory (the window asks for one at a time; a few are kept so a restart of the dialog finds its plan).
pub const CACHE_MAX: usize = 4;

fn cache() -> &'static Mutex<Vec<(String, Arc<ErrPlan>)>> {
    static C: OnceLock<Mutex<Vec<(String, Arc<ErrPlan>)>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(Vec::new()))
}

/// Remembers a plan and returns its id (the oldest plan is dropped when `CACHE_MAX` is passed).
pub fn store(plan: ErrPlan) -> (String, Arc<ErrPlan>) {
    let id = plan_id(&plan);
    let arc = Arc::new(plan);
    let mut c = cache().lock().unwrap_or_else(|e| e.into_inner());
    c.retain(|(i, _)| *i != id);
    c.push((id.clone(), arc.clone()));
    while c.len() > CACHE_MAX {
        c.remove(0);
    }
    (id, arc)
}

/// The plan with this id, if it is still remembered.
pub fn lookup(id: &str) -> Option<Arc<ErrPlan>> {
    cache().lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(i, _)| i == id).map(|(_, p)| p.clone())
}

/// `true` for the text of a plan id (what the window sends as `plan_id=<id>`).
pub fn valid_id(id: &str) -> bool {
    id.len() == 16 && id.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// The plan of a start request: the choices of the remembered plan `id` for `source`, or the coded refusal.
pub fn overrides_of(id: &str, source: &Path) -> Result<Vec<Override>, String> {
    match lookup(id) {
        Some(p) if p.source == source => Ok(p.overrides.clone()),
        _ => Err(coded("err_quant_plan_gone", &[], "The size plan is no longer available. Make it again.")),
    }
}

/// What the window shows: sizes, how the formats are spread and the tensors with the largest error.
pub fn summary(id: &str, p: &ErrPlan) -> Value {
    let mut spread: Vec<(Dtype, u64, u64)> = Vec::new();
    for c in &p.choices {
        match spread.iter_mut().find(|(d, _, _)| *d == c.to) {
            Some(e) => {
                e.1 += 1;
                e.2 += c.weights;
            }
            None => spread.push((c.to, 1, c.weights)),
        }
    }
    spread.sort_by(|a, b| (a.0 as usize).cmp(&(b.0 as usize)));
    let mut worst: Vec<&Choice> = p.choices.iter().collect();
    worst.sort_by(|a, b| b.rel_rms.total_cmp(&a.rel_rms).then(a.name.cmp(&b.name)));
    json!({
        "id": id,
        "target_bpw": p.target_bpw,
        "achieved_bpw": (p.achieved_bpw * 1000.0).round() / 1000.0,
        "bytes": p.bytes,
        "weights": p.weights,
        "reached": p.reached,
        "planned": p.choices.len(),
        "unplanned": p.unplanned.len(),
        "formats": spread.iter().map(|(d, n, w)| json!({ "type": Dtype::NAMES[*d as usize], "tensors": n, "weights": w })).collect::<Vec<_>>(),
        "worst": worst.iter().take(6).map(|c| json!({ "name": c.name, "type": Dtype::NAMES[c.to as usize], "rel_rms": (c.rel_rms * 10000.0).round() / 10000.0 })).collect::<Vec<_>>(),
    })
}
