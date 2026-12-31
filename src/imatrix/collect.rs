//! The collection hook of the own engine (A33-IMATRIX).
//!
//! The engine multiplies weights in exactly two places: `Model::matvec` (one activation vector, the token-by-token path) and
//! `matmat_mm` (`n` activation vectors, the prefill and the MoE experts). Both call [`hook`] FIRST, with the float activations
//! (before the int8 quantization), the mapped file, the file offset and the width of the tensor that is about to be multiplied.
//! While no [`Collector`] is installed the hook is ONE relaxed atomic load and returns `None`: nothing else changes, so the
//! results (and the bit-for-bit equality of the 1, 4 and 8 activation kernels and of the prefill batch) are untouched. While one is
//! installed the hook only READS the activations; it never writes them (the one exception is a planted bug of the tests).
//!
//! The tensor is found from its file offset: the collector is built from the tensor table of the model's GGUF, so a slice of a
//! tensor (the three parts of a fused `attn_qkv`, the two parts of a fused `ffn_up`, one expert of a `*_exps` tensor) maps back to
//! the GGUF name. For a 3D expert tensor the expert index is `(offset - start) / bytes per expert` and the sums are kept per expert
//! (`n_expert * ne0` values, expert-major, and one count per expert), as llama.cpp does for `MUL_MAT_ID`. For the fused 2D tensors
//! only the FIRST slice is recorded: the other slices see the same input and llama.cpp runs one matmul for the whole tensor.
//!
//! The collector is bound to the memory map of ONE model (its address): matrix products of any other model in the process (the
//! tests run many) are ignored.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering},
        Mutex,
    },
};

use crate::{
    native::gguf::{Gguf, TensorInfo},
    quantize::imatrix::{Entry, Imatrix},
};

static ACTIVE: AtomicBool = AtomicBool::new(false);
static COLLECTOR: Mutex<Option<Collector>> = Mutex::new(None);

/// Is a collector installed? One relaxed load.
#[inline(always)]
pub fn active() -> bool {
    ACTIVE.load(Ordering::Relaxed)
}

/// The call placed at the top of `Model::matvec` and `matmat_mm`.
///
/// `xs` holds `n` vectors of `cols` floats. Returns `None` always, except under a planted bug of the tests (`BURITI_PLANT_A33_IMATRIX=4`),
/// where it returns a changed copy of the activations for the caller to use instead: the proof that "the hook never changes results" has teeth.
#[inline(always)]
pub fn hook(mm: &[u8], off: usize, cols: usize, xs: &[f32], n: usize) -> Option<Vec<f32>> {
    if !ACTIVE.load(Ordering::Relaxed) {
        return None;
    }
    hook_active(mm, off, cols, xs, n)
}

#[cold]
#[inline(never)]
fn hook_active(mm: &[u8], off: usize, cols: usize, xs: &[f32], n: usize) -> Option<Vec<f32>> {
    let matched = {
        let mut g = COLLECTOR.lock().unwrap_or_else(|e| e.into_inner());
        match g.as_mut() {
            Some(c) => c.record(mm.as_ptr() as usize, off, cols, xs, n),
            None => false,
        }
    };
    if matched && super::plant(4) {
        return Some(xs.iter().map(|v| v * 1.001).collect()); // planted: the hook changes what the engine multiplies
    }
    round_active(mm, cols, xs, n)
}

// ---------------------------------------------------------------------------------------------------------------------
// A second use of the same hook (round a74): a ROUNDER, for the low-precision panel (`src/lowprec/act.rs`)
// ---------------------------------------------------------------------------------------------------------------------

/// While a rounder is installed, EVERY matrix product of ONE model (the one whose mapped file starts at `base`) is given a copy of
/// its input vectors changed by `round`, and multiplies that copy. Every product of the model, whatever the tensor: the engine keeps
/// the quantized form of an input for the next products on the same vector (`ActCache`), so rounding some products of a vector and
/// not others would give a number that depends on the order of the products. Products of other models are untouched.
///
/// This is a MEASURING tool. It is installed only by `lowprec::act` inside its own child process (and by its tests); nothing in the
/// program installs it for a chat. The cost when nothing is installed is the one relaxed load of `hook`, as before.
struct Rounder {
    base: usize,
    round: Box<dyn Fn(&mut [f32]) + Send>,
    /// matrix products that were given a rounded input
    products: u64,
    /// input vectors rounded (a batched product has several)
    vectors: u64,
}

static ROUNDER: Mutex<Option<Rounder>> = Mutex::new(None);

#[cold]
#[inline(never)]
fn round_active(mm: &[u8], cols: usize, xs: &[f32], n: usize) -> Option<Vec<f32>> {
    let mut g = ROUNDER.lock().unwrap_or_else(|e| e.into_inner());
    let r = g.as_mut()?;
    if r.base != mm.as_ptr() as usize || n == 0 || cols == 0 || xs.len() < n * cols {
        return None;
    }
    let mut out = xs.to_vec();
    for v in out[..n * cols].chunks_mut(cols) {
        (r.round)(v);
    }
    r.products += 1;
    r.vectors += n as u64;
    Some(out)
}

/// Keeps a rounder installed; dropping it (also while unwinding) uninstalls it.
pub struct RoundInstalled(());

/// Installs `round` for the model whose mapped file is `mm`. The hook is one per process: `Err` when a collector or another
/// rounder is installed.
pub fn install_rounder(mm: &[u8], round: Box<dyn Fn(&mut [f32]) + Send>) -> Result<RoundInstalled, &'static str> {
    let c = COLLECTOR.lock().unwrap_or_else(|e| e.into_inner());
    let mut g = ROUNDER.lock().unwrap_or_else(|e| e.into_inner());
    if c.is_some() || g.is_some() {
        return Err("the activation hook is already in use");
    }
    *g = Some(Rounder { base: mm.as_ptr() as usize, round, products: 0, vectors: 0 });
    ACTIVE.store(true, Ordering::SeqCst);
    Ok(RoundInstalled(()))
}

impl RoundInstalled {
    /// `(matrix products, input vectors)` rounded so far.
    pub fn counts(&self) -> (u64, u64) {
        let g = ROUNDER.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map_or((0, 0), |r| (r.products, r.vectors))
    }
}

impl Drop for RoundInstalled {
    fn drop(&mut self) {
        ACTIVE.store(false, Ordering::SeqCst);
        *ROUNDER.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}

/// One tensor of the model that can be multiplied.
struct Span {
    start: usize,
    end: usize,
    cols: usize,
    /// bytes of one expert (3D tensor) or of the whole tensor (2D)
    per_expert: usize,
    n_expert: usize,
    acc: usize,
}

/// What is summed for one tensor.
struct Acc {
    name: String,
    n_expert: usize,
    /// `n_expert * ne0` sums of squares, expert-major
    sums: Vec<f64>,
    counts: Vec<u64>,
    /// rows left out because they held a NaN or an infinity
    skipped: u64,
}

pub struct Collector {
    /// address of the mapped file of the model this collector listens to
    base: usize,
    /// sorted by `start`
    spans: Vec<Span>,
    accs: Vec<Acc>,
}

impl Collector {
    /// The collector of one model: `mm` is its mapped file, `tensors` its tensor table (offsets absolute into `mm`).
    /// Only the weight matrices that the engine multiplies are listed: `blk.*.weight`, `output.weight` and `token_embd.weight`
    /// (the last one is the output matrix of a model with tied embeddings).
    pub fn for_model(mm: &[u8], tensors: &HashMap<String, TensorInfo>) -> Collector {
        let mut spans = Vec::new();
        let mut accs = Vec::new();
        let mut names: Vec<&String> = tensors.keys().collect();
        names.sort();
        for name in names {
            let info = &tensors[name];
            if !(name.starts_with("blk.") || name == "output.weight" || name == "token_embd.weight") || !name.ends_with(".weight") {
                continue;
            }
            if info.dims.len() < 2 || info.dims.len() > 3 {
                continue;
            }
            let Some(dt) = Gguf::dtype_of(info) else { continue };
            let (be, bb) = dt.block();
            let cols = info.dims[0];
            if cols == 0 || cols % be != 0 {
                continue;
            }
            let row_bytes = cols / be * bb;
            let per_expert = info.dims[1].saturating_mul(row_bytes);
            let n_expert = if info.dims.len() == 3 { info.dims[2].max(1) } else { 1 };
            let end = info.offset.saturating_add(per_expert.saturating_mul(n_expert));
            if per_expert == 0 || end > mm.len() {
                continue;
            }
            accs.push(Acc { name: name.clone(), n_expert, sums: vec![0.0; cols * n_expert], counts: vec![0; n_expert], skipped: 0 });
            spans.push(Span { start: info.offset, end, cols, per_expert, n_expert, acc: accs.len() - 1 });
        }
        spans.sort_by_key(|s| s.start);
        Collector { base: mm.as_ptr() as usize, spans, accs }
    }

    /// Adds `n` activation vectors to the tensor that owns the file offset `off`. Returns whether a tensor was found.
    pub fn record(&mut self, base: usize, off: usize, cols: usize, xs: &[f32], n: usize) -> bool {
        if base != self.base || n == 0 || cols == 0 || xs.len() < n * cols {
            return false;
        }
        let k = self.spans.partition_point(|s| s.start <= off);
        if k == 0 {
            return false;
        }
        let sp = &self.spans[k - 1];
        if off >= sp.end || sp.cols != cols {
            return false;
        }
        let rel = off - sp.start;
        let mut expert = if sp.n_expert > 1 {
            if rel % sp.per_expert != 0 {
                return false;
            }
            rel / sp.per_expert
        } else {
            // a fused tensor (attn_qkv, a fused ffn_up): the first slice counts, the others see the same input
            if rel != 0 && !super::plant(6) {
                return false;
            }
            0
        };
        if super::plant(2) {
            expert = (expert + 1) % sp.n_expert; // planted: the expert index is off by one
        }
        let acc = &mut self.accs[sp.acc];
        let sums = &mut acc.sums[expert * cols..(expert + 1) * cols];
        let mut rows_done = 0u64;
        for r in 0..n {
            let x = &xs[r * cols..(r + 1) * cols];
            if !x.iter().all(|v| v.is_finite()) {
                acc.skipped += 1;
                continue;
            }
            if super::plant(1) {
                for (s, v) in sums.iter_mut().zip(x) {
                    *s += *v as f64; // planted: the plain value instead of its square
                }
            } else {
                for (s, v) in sums.iter_mut().zip(x) {
                    let v = *v as f64;
                    *s += v * v;
                }
            }
            rows_done += 1;
        }
        acc.counts[expert] += if super::plant(3) {
            0 // planted: the count is never incremented
        } else if super::plant(5) {
            1 // planted: one count per call instead of one per row
        } else {
            rows_done
        };
        true
    }

    /// Rows left out because they were not finite.
    pub fn skipped_rows(&self) -> u64 {
        self.accs.iter().map(|a| a.skipped).sum()
    }

    /// The matrix of everything recorded so far. A tensor that was never multiplied is left out.
    pub fn finish(&self, chunks: u32, dataset: &str) -> Imatrix {
        let mut entries = HashMap::new();
        for a in &self.accs {
            if a.counts.iter().all(|&c| c == 0) && a.sums.iter().all(|&s| s == 0.0) {
                continue;
            }
            entries.insert(
                a.name.clone(),
                Entry { sums: a.sums.iter().map(|&s| s as f32).collect(), counts: a.counts.iter().map(|&c| c.min(u32::MAX as u64) as u32).collect() },
            );
        }
        Imatrix { entries, chunks, dataset: dataset.to_string() }
    }

    #[cfg(test)]
    pub(crate) fn ne0_of(&self, name: &str) -> Option<(usize, usize)> {
        self.accs.iter().find(|a| a.name == name).map(|a| (a.sums.len() / a.n_expert, a.n_expert))
    }
}

/// Keeps a collector installed; dropping it (also while unwinding) uninstalls it, so a failed run never leaves the hook on.
pub struct Installed(());

/// Installs `c` as THE collector. Only one can exist at a time (the hook is global): `Err(c)` gives it back when one is already installed.
pub fn install(c: Collector) -> Result<Installed, Collector> {
    let mut g = COLLECTOR.lock().unwrap_or_else(|e| e.into_inner());
    // the hook is one per process: not while a rounder of the low-precision panel is installed either (lock order: collector, rounder)
    if g.is_some() || ROUNDER.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return Err(c);
    }
    *g = Some(c);
    ACTIVE.store(true, Ordering::SeqCst);
    Ok(Installed(()))
}

impl Installed {
    /// A copy of what is recorded so far as a matrix (the collector stays installed).
    pub fn snapshot(&self, chunks: u32, dataset: &str) -> Imatrix {
        let g = COLLECTOR.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|c| c.finish(chunks, dataset)).unwrap_or(Imatrix { entries: HashMap::new(), chunks, dataset: dataset.to_string() })
    }

    /// Rows left out because they were not finite.
    pub fn skipped_rows(&self) -> u64 {
        let g = COLLECTOR.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref().map(|c| c.skipped_rows()).unwrap_or(0)
    }
}

impl Drop for Installed {
    fn drop(&mut self) {
        ACTIVE.store(false, Ordering::SeqCst);
        *COLLECTOR.lock().unwrap_or_else(|e| e.into_inner()) = None;
    }
}
