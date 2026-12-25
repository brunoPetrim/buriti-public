//! A25-LORAGPU (P4 of docs/LORA-TRAINING.md): LoRA training on the GPU. WRITTEN, TESTED ONLY AGAINST THE CPU MIRRORS; the WGSL kernels have not run (see `tests.rs`,
//! the `#[ignore]` GPU tests, and the notes in DECISION-DRAFT).
//!
//! What runs where. The forward and the backward of the transformer layers, with the LoRA pairs on the seven matrices, run on the GPU as one program of
//! small kernels (`ops.rs`, `shaders/*.wgsl`): tiled matrix products (NT, NN, TN) for the frozen weights (dequantized to f32 once and kept in video
//! memory) and for the LoRA pairs and their gradients, RMSNorm forward and backward, RoPE (and its inverse), causal GQA attention forward and
//! backward (flash-free, three passes over the keys), SwiGLU forward and backward. The embedding lookup, the output norm, the output head with the cross-entropy over the
//! answer tokens (the existing vocabulary-tiled head) and the AdamW update stay on the CPU, which keeps the checkpoints and the resume bit-exact with the
//! CPU trainer and keeps the vocabulary out of video memory. A cross-entropy kernel and an AdamW kernel are written, mirrored and tested as well (`ce.wgsl`,
//! `adam.wgsl`) for the next step (the head and the optimizer on the GPU); the training loop does not call them yet.
//!
//! The same program is run by two executors (`Backend`): the CPU mirrors (`MirrorBackend`, in the normal test suite, compared with the CPU trainer) and
//! the GPU (`GpuBackend`). Entry point for the trainer: `try_batch_grad`, called at the top of `batch_grad` of `lora_train.rs`; it answers `NotUsed` (the
//! CPU path runs, as before) unless the user asked for the GPU (`BURITI_LORA_GPU=1` in the training child process, or `set_requested`), the model and the
//! sequence fit the memory plan (`plan.rs`), and the GPU worked. After any GPU error the GPU is switched off for the rest of the process (a message goes to
//! stderr and `last_reason()`), and the CPU trainer continues. The GPU runs ONLY in the training child process (D229: one `GpuDevice` per process, never in the server).

#![allow(dead_code)]

use super::*;
use self::ops::{Dims, Layout, Op};
use std::sync::Mutex;

#[path = "mirror.rs"]
pub mod mirror;
#[path = "ops.rs"]
pub mod ops;
#[path = "plan.rs"]
pub mod plan;
#[cfg(feature = "gpu")]
#[path = "gpu_exec.rs"]
pub mod gpu_exec;
#[cfg(test)]
#[path = "tests.rs"]
mod tests;

// ---------------------------------------------------------------------------------------------------------------------
// The switch and the reason
// ---------------------------------------------------------------------------------------------------------------------

static REQUESTED: AtomicBool = AtomicBool::new(false);
static DISABLED: AtomicBool = AtomicBool::new(false);
static WHY: Mutex<String> = Mutex::new(String::new());

/// Asks for the GPU path (the setting `lora_use_gpu`, default off; the training child also reads `BURITI_LORA_GPU=1`).
pub fn set_requested(on: bool) {
    REQUESTED.store(on, Ordering::Relaxed);
    if on {
        DISABLED.store(false, Ordering::Relaxed);
    }
}

pub fn requested() -> bool {
    REQUESTED.load(Ordering::Relaxed) || std::env::var("BURITI_LORA_GPU").map(|v| v.trim() == "1").unwrap_or(false)
}

/// Why the last GPU attempt was not used (empty when it worked or was never tried).
pub fn last_reason() -> String {
    WHY.lock().map(|g| g.clone()).unwrap_or_default()
}

fn note(msg: &str) {
    eprintln!("[lora-gpu] {msg}");
    if let Ok(mut g) = WHY.lock() {
        *g = msg.to_string();
    }
}

/// What the GPU path did with one batch.
pub(super) enum Outcome {
    Done(BatchOut),
    /// the cancel flag was seen between two examples (nothing is kept)
    Cancelled,
    /// the GPU path did not run: the caller runs the CPU path
    NotUsed,
}

// ---------------------------------------------------------------------------------------------------------------------
// The executors
// ---------------------------------------------------------------------------------------------------------------------

pub trait Backend {
    fn run(&mut self, ops: &[Op]) -> Result<(), String>;
    fn upload(&mut self, id: usize, data: &[f32]) -> Result<(), String>;
    fn read(&mut self, id: usize, n: usize) -> Result<Vec<f32>, String>;
}

/// The CPU executor: every buffer is a `Vec<f32>`, every op runs its mirror.
pub struct MirrorBackend {
    pub st: Vec<Vec<f32>>,
}

impl MirrorBackend {
    pub fn new(sizes: &[usize]) -> MirrorBackend {
        MirrorBackend { st: sizes.iter().map(|&n| vec![0f32; n]).collect() }
    }
}

impl Backend for MirrorBackend {
    fn run(&mut self, ops: &[Op]) -> Result<(), String> {
        ops::exec_mirror(ops, &mut self.st);
        Ok(())
    }
    fn upload(&mut self, id: usize, data: &[f32]) -> Result<(), String> {
        let b = self.st.get_mut(id).ok_or("no such buffer")?;
        if data.len() > b.len() {
            return Err(format!("upload of {} floats into a buffer of {}", data.len(), b.len()));
        }
        b[..data.len()].copy_from_slice(data);
        Ok(())
    }
    fn read(&mut self, id: usize, n: usize) -> Result<Vec<f32>, String> {
        let b = self.st.get(id).ok_or("no such buffer")?;
        if n > b.len() {
            return Err(format!("read of {n} floats from a buffer of {}", b.len()));
        }
        Ok(b[..n].to_vec())
    }
}

#[cfg(feature = "gpu")]
pub struct GpuBackend {
    pub ctx: gpu_exec::GpuCtx,
    pub store: gpu_exec::GpuStore,
}

#[cfg(feature = "gpu")]
impl Backend for GpuBackend {
    fn run(&mut self, ops: &[Op]) -> Result<(), String> {
        self.ctx.run_ops(ops, &self.store)
    }
    fn upload(&mut self, id: usize, data: &[f32]) -> Result<(), String> {
        self.ctx.upload(&self.store, id, data)
    }
    fn read(&mut self, id: usize, n: usize) -> Result<Vec<f32>, String> {
        self.ctx.read(&self.store, id, n)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The model on the backend
// ---------------------------------------------------------------------------------------------------------------------

fn dims_of(m: &TModel) -> Dims {
    let c = &m.c;
    Dims { d: c.d, nh: c.nh, nkv: c.nkv, hd: c.hd, ff: c.ff, eps: c.eps, rope_norm: c.rope_norm, qk_norm: c.qk_norm, bias: c.bias, r: rank_of(&m.lora), scale: m.scale }
}

/// The model has what the program needs: an adapter pair of one rank on every matrix, frozen matrices of the shapes the config says, the norm
/// vectors and biases the config switches on.
fn check_model(m: &TModel) -> Result<(), String> {
    if m.layers.is_empty() || m.layers.len() != m.lora.len() {
        return Err("the model has no layers, or no adapter for some layer".to_string());
    }
    let r = rank_of(&m.lora);
    for (li, (lw, ll)) in m.layers.iter().zip(m.lora.iter()).enumerate() {
        for i in 0..7 {
            let (inn, out) = m.c.dims(i);
            let lo = ll.m[i].as_ref().ok_or_else(|| format!("layer {li}: the adapter has no pair on matrix {}", MAT_NAMES[i]))?;
            if lo.r != r || lo.inn != inn || lo.out != out {
                return Err(format!("layer {li}: the adapter pair on {} has another shape than the model", MAT_NAMES[i]));
            }
            let w = lw.mat(i);
            if w.rows != out || w.cols != inn {
                return Err(format!("layer {li}: matrix {} is {} x {}, expected {out} x {inn}", MAT_NAMES[i], w.rows, w.cols));
            }
        }
        if m.c.qk_norm && (lw.q_norm.is_none() || lw.k_norm.is_none()) {
            return Err(format!("layer {li}: the QK norm weights are missing"));
        }
        if m.c.bias && (lw.bq.is_none() || lw.bk.is_none() || lw.bv.is_none()) {
            return Err(format!("layer {li}: the q, k, v biases are missing"));
        }
    }
    Ok(())
}

fn weight_f32(w: &Mat) -> Vec<f32> {
    let mut v = vec![0f32; w.rows * w.cols];
    w.dequant_rows(0, w.rows, &mut v);
    v
}

fn cs_flat(c: &Cfg, t: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(t * c.hd);
    for (s, co) in rope_table(c, t) {
        out.push(s);
        out.push(co);
    }
    out
}

/// Uploads what never changes during a run for one layer: the frozen weights (f32), the norms and the biases.
pub(super) fn upload_layer(be: &mut dyn Backend, lay: &Layout, li: usize, lw: &LayerW) -> Result<(), String> {
    let ids = &lay.layers[li];
    for i in 0..7 {
        be.upload(ids.w[i], &weight_f32(lw.mat(i)))?;
    }
    be.upload(ids.attn_norm, &lw.attn_norm)?;
    be.upload(ids.ffn_norm, &lw.ffn_norm)?;
    if let (Some(id), Some(v)) = (ids.q_norm, lw.q_norm.as_ref()) {
        be.upload(id, v)?;
    }
    if let (Some(id), Some(v)) = (ids.k_norm, lw.k_norm.as_ref()) {
        be.upload(id, v)?;
    }
    if let (Some(id), Some(v)) = (ids.bq, lw.bq.as_ref()) {
        be.upload(id, v)?;
    }
    if let (Some(id), Some(v)) = (ids.bk, lw.bk.as_ref()) {
        be.upload(id, v)?;
    }
    if let (Some(id), Some(v)) = (ids.bv, lw.bv.as_ref()) {
        be.upload(id, v)?;
    }
    Ok(())
}

/// Uploads what never changes during a run: every layer (`upload_layer`) and the RoPE table.
pub(super) fn upload_static(be: &mut dyn Backend, lay: &Layout, m: &TModel) -> Result<(), String> {
    for (li, lw) in m.layers.iter().enumerate() {
        upload_layer(be, lay, li, lw)?;
    }
    upload_rope(be, lay, m)
}

fn upload_rope(be: &mut dyn Backend, lay: &Layout, m: &TModel) -> Result<(), String> {
    be.upload(lay.s.cs, &cs_flat(&m.c, lay.t_cap))
}

/// The adapter of ONE layer (A and B^T of the seven pairs).
pub(super) fn upload_layer_lora(be: &mut dyn Backend, lay: &Layout, li: usize, ll: &LayerLora) -> Result<(), String> {
    for i in 0..7 {
        let lo = ll.m[i].as_ref().ok_or("the adapter has no pair on a matrix")?;
        be.upload(lay.layers[li].a[i], &lo.a)?;
        be.upload(lay.layers[li].bt[i], &lo.bt)?;
    }
    Ok(())
}

/// Uploads the current adapter (A and B^T of every pair): done at the start of every batch.
fn upload_params(be: &mut dyn Backend, lay: &Layout, m: &TModel) -> Result<(), String> {
    for (li, ll) in m.lora.iter().enumerate() {
        upload_layer_lora(be, lay, li, ll)?;
    }
    Ok(())
}

/// One example: forward over its `t_run` tokens (layer inputs kept), the CPU head, then the backward layer by layer (each layer recomputed from its
/// kept input). The gradient entering the backward is scaled by the example's weight `w` (counted / total counted of the batch), so the adapter
/// gradients accumulate already weighted. Returns the example's mean loss.
fn run_example(be: &mut dyn Backend, lay: &Layout, m: &TModel, e: &Example, w: f64, cx: Cx, hc: &HeadCfg) -> Result<f64, String> {
    let c = &m.c;
    let d = c.d;
    let t = e.plan.t_run;
    let nl = lay.nl;
    if t == 0 || t > lay.t_cap || t > e.tokens.len() {
        return Err(format!("an example of {t} tokens does not fit the sequence capacity {}", lay.t_cap));
    }
    let s = &lay.s;
    let mut x = vec![0f32; t * d];
    for ti in 0..t {
        let id = e.tokens[ti] as usize;
        if id >= m.vocab {
            return Err(format!("token id {id} is outside the vocabulary of {}", m.vocab));
        }
        m.emb.dequant_rows(id, id + 1, &mut x[ti * d..(ti + 1) * d]);
    }
    be.upload(s.xs[0], &x)?;
    for li in 0..nl {
        be.run(&ops::layer_fwd(lay, li, s.xs[li], s.xs[li + 1], t))?;
    }
    let xf = be.read(s.xs[nl], t * d)?;
    let mut hn = vec![0f32; t * d];
    let mut rs = vec![0f32; t];
    rmsnorm_fwd(&xf, &m.out_norm, d, c.eps, &mut hn, &mut rs);
    let mut dh = vec![0f32; t * d];
    let out = head_masked(cx, hc, &m.head, &hn, t, &e.plan.pos, &e.plan.target, &mut dh, 0);
    let wf = w as f32;
    for v in dh.iter_mut() {
        *v *= wf;
    }
    let mut dy = vec![0f32; t * d];
    rmsnorm_bwd(&xf, &m.out_norm, &rs, &dh, d, &mut dy, 0);
    be.upload(s.dya, &dy)?;
    let (mut cur, mut oth) = (s.dya, s.dyb);
    for li in (0..nl).rev() {
        be.run(&ops::layer_fwd(lay, li, s.xs[li], s.xtmp, t))?;
        be.run(&ops::layer_bwd(lay, li, s.xs[li], cur, oth, t))?;
        std::mem::swap(&mut cur, &mut oth);
    }
    Ok(out.loss)
}

/// The batch gradient (the same contract as `batch_grad`: the gradient of the mean cross-entropy over all counted tokens of the batch, in the order of
/// `flatten_params`) computed through a backend. The static data (`upload_static`) must be on the backend already.
pub(super) fn batch_flow(be: &mut dyn Backend, lay: &Layout, m: &TModel, exs: &[&Example], hc: &HeadCfg, cx: Cx, cancel: &AtomicBool) -> Result<Outcome, String> {
    upload_params(be, lay, m)?;
    be.run(&ops::zero_grads(lay))?;
    let total: usize = exs.iter().map(|e| e.counted).sum();
    if total == 0 {
        return Err("the batch has no counted tokens".to_string());
    }
    let mut loss = 0f64;
    for e in exs {
        if cancel.load(Ordering::Relaxed) {
            return Ok(Outcome::Cancelled);
        }
        let w = e.counted as f64 / total as f64;
        loss += w * run_example(be, lay, m, e, w, cx, hc)?;
    }
    let mut grad: Vec<f32> = Vec::with_capacity(param_count(&m.lora));
    for (li, ll) in m.lora.iter().enumerate() {
        for i in 0..7 {
            let lo = ll.m[i].as_ref().ok_or("the adapter has no pair on a matrix")?;
            grad.extend(be.read(lay.layers[li].ga[i], lo.a.len())?);
            grad.extend(be.read(lay.layers[li].gbt[i], lo.bt.len())?);
        }
    }
    Ok(Outcome::Done(BatchOut { loss, grad, counted: total, examples: exs.len() }))
}

// ---------------------------------------------------------------------------------------------------------------------
// The GPU trainer (cached for the process: the weights go to video memory once per run)
// ---------------------------------------------------------------------------------------------------------------------

#[cfg(feature = "gpu")]
struct Trainer {
    be: GpuBackend,
    lay: Layout,
    key: (u64, usize, Dims),
}

#[cfg(feature = "gpu")]
static TRAINER: Mutex<Option<Trainer>> = Mutex::new(None);

/// Frees the video memory of the cached trainer (call it when a run ends).
pub fn release() {
    #[cfg(feature = "gpu")]
    {
        if let Ok(mut g) = TRAINER.lock() {
            *g = None;
        }
    }
}

fn fnv(mut h: u64, b: &[u8]) -> u64 {
    for x in b {
        h ^= *x as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

/// Identifies the weights of a model cheaply: a few hundred bytes of the first and the last matrix and their lengths.
fn model_fingerprint(m: &TModel) -> u64 {
    let first = &m.layers[0].wq.bytes;
    let last = &m.layers[m.layers.len() - 1].wd.bytes;
    let mut h = fnv(0xcbf2_9ce4_8422_2325, &first[..first.len().min(512)]);
    h = fnv(h, &last[last.len().saturating_sub(512)..]);
    h = fnv(h, &(first.len() as u64).to_le_bytes());
    fnv(h, &(last.len() as u64).to_le_bytes())
}

#[cfg(feature = "gpu")]
fn run_gpu(cx: Cx, m: &TModel, exs: &[&Example], cfg: &TrainCfg, cancel: &AtomicBool) -> Result<Outcome, String> {
    check_model(m)?;
    let dims = dims_of(m);
    plan::eligible(&dims)?;
    let nl = m.layers.len();
    let t_need = exs.iter().map(|e| e.plan.t_run).max().unwrap_or(0);
    let key = (model_fingerprint(m), nl, dims.clone());
    let mut guard = TRAINER.lock().map_err(|_| "the GPU trainer state is poisoned".to_string())?;
    if guard.as_ref().map(|t| t.key != key).unwrap_or(false) {
        *guard = None;
    }
    if guard.is_none() {
        let selector = std::env::var("BURITI_LORA_GPU_DEVICE").unwrap_or_else(|_| "best".to_string());
        let ctx = gpu_exec::GpuCtx::open(&selector)?;
        let pl = plan::plan(&dims, nl, t_need, plan::budget_bytes(), ctx.dev.caps.max_storage_buffer_binding_size)?;
        let lay = Layout::new(&dims, nl, pl.t_cap);
        let store = ctx.new_store(&lay.sizes, lay.n_persist)?;
        let mut be = GpuBackend { ctx, store };
        upload_static(&mut be, &lay, m)?;
        eprintln!("[lora-gpu] training on {} ({} MB planned, sequences up to {} tokens)", be.ctx.dev.name(), pl.bytes >> 20, pl.t_cap);
        *guard = Some(Trainer { be, lay, key });
    }
    let tr = guard.as_mut().ok_or("the GPU trainer is not ready")?;
    if t_need > tr.lay.t_cap {
        let pl = plan::plan(&tr.lay.dims, nl, t_need, plan::budget_bytes(), tr.be.ctx.dev.caps.max_storage_buffer_binding_size)?;
        let lay = Layout::new(&tr.lay.dims, nl, pl.t_cap);
        tr.be.ctx.renew_scratch(&mut tr.be.store, &lay.sizes)?;
        tr.lay = lay;
        upload_rope(&mut tr.be, &tr.lay, m)?;
    }
    let lay = tr.lay.clone();
    batch_flow(&mut tr.be, &lay, m, exs, &cfg.head, cx, cancel)
}

/// The hook of `batch_grad`: the GPU gradient of the batch, or `NotUsed` (the CPU path runs). Never an error: a GPU failure is noted, the GPU is
/// switched off for the rest of the process and the CPU trainer takes over.
pub(super) fn try_batch_grad(cx: Cx, m: &TModel, exs: &[&Example], cfg: &TrainCfg, cancel: &AtomicBool) -> Outcome {
    // the GPU head has no per-position weights (A56-GRPO hook): an example that carries them runs on the CPU
    if cfg.plant != 0 || exs.is_empty() || !requested() || DISABLED.load(Ordering::Relaxed) || exs.iter().any(|e| e.plan.weights.is_some()) {
        return Outcome::NotUsed;
    }
    #[cfg(feature = "gpu")]
    {
        match run_gpu(cx, m, exs, cfg, cancel) {
            Ok(o) => return o,
            Err(e) => {
                note(&format!("the GPU trainer is not used: {e}"));
                DISABLED.store(true, Ordering::Relaxed);
            }
        }
    }
    #[cfg(not(feature = "gpu"))]
    {
        let _ = (cx, m, cfg, cancel);
        note("this build has no GPU support");
        DISABLED.store(true, Ordering::Relaxed);
    }
    Outcome::NotUsed
}
