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
//! Since A70-GPUTRAIN the matrix products use the tile of the prefill kernel and the steps are joined (`fused.rs`), and a pass is submitted without waiting
//! between its parts (`gpu_queue.rs`). The new kernels are proved and timed on the card when a run starts (`pick.rs`); the plain program of `ops.rs` stays as
//! the fallback and `BURITI_LORA_GPU_PLAIN=1` brings the old path back whole (`clock.rs`, with the time breakdown).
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

#[path = "clock.rs"]
pub mod clock;
#[path = "fused.rs"]
pub mod fused;
#[path = "mirror.rs"]
pub mod mirror;
#[path = "ops.rs"]
pub mod ops;
#[path = "plan.rs"]
pub mod plan;
#[cfg(feature = "gpu")]
#[path = "gpu_exec.rs"]
pub mod gpu_exec;
#[cfg(feature = "gpu")]
#[path = "gpu_queue.rs"]
pub mod gpu_queue;
#[cfg(feature = "gpu")]
#[path = "pick.rs"]
pub mod pick;
#[cfg(test)]
#[path = "tests.rs"]
mod tests;
#[cfg(test)]
#[path = "tests_fused.rs"]
mod tests_fused;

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

    /// A whole pass: the lists run in order. `key` names the pass (its kernels and buffers are the same every time, only sizes change).
    fn run_program(&mut self, key: usize, lists: &[Vec<Op>]) -> Result<(), String> {
        let _ = key;
        lists.iter().try_for_each(|l| self.run(l))
    }
    /// Sets whole buffers to zero.
    fn clear(&mut self, ids: &[(usize, usize)]) -> Result<(), String> {
        self.run(&ops::zero_ops(ids))
    }
    /// The first floats of several buffers, one after the other.
    fn read_many(&mut self, parts: &[(usize, usize)]) -> Result<Vec<f32>, String> {
        let mut out = Vec::with_capacity(parts.iter().map(|p| p.1).sum());
        for &(id, n) in parts {
            out.extend(self.read(id, n)?);
        }
        Ok(out)
    }
    /// Runs the CPU's own part of the batch.
    fn while_cpu(&mut self, work: &mut dyn FnMut()) {
        work()
    }
    /// The batch is over: its timers can be read.
    fn end_batch(&mut self) -> Result<(), String> {
        Ok(())
    }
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
    queue: gpu_queue::Queue,
    /// submissions are not waited for one by one (`clock::Mode::queued`)
    queued: bool,
}

#[cfg(feature = "gpu")]
impl GpuBackend {
    pub fn new(ctx: gpu_exec::GpuCtx, store: gpu_exec::GpuStore, queued: bool) -> GpuBackend {
        GpuBackend { ctx, store, queue: Default::default(), queued }
    }
}

#[cfg(feature = "gpu")]
impl Backend for GpuBackend {
    fn run(&mut self, ops: &[Op]) -> Result<(), String> {
        self.ctx.run_ops(ops, &self.store)
    }
    fn upload(&mut self, id: usize, data: &[f32]) -> Result<(), String> {
        clock::span(|t| &mut t.upload, || self.ctx.upload(&self.store, id, data))
    }
    fn read(&mut self, id: usize, n: usize) -> Result<Vec<f32>, String> {
        let r = self.ctx.read(&self.store, id, n)?;
        self.queue.settled();
        Ok(r)
    }
    fn run_program(&mut self, key: usize, lists: &[Vec<Op>]) -> Result<(), String> {
        if !self.queued {
            return lists.iter().try_for_each(|l| self.ctx.run_ops(l, &self.store));
        }
        self.queue.run(&self.ctx, &self.store, key, &lists.concat())
    }
    fn clear(&mut self, ids: &[(usize, usize)]) -> Result<(), String> {
        if !self.queued {
            return self.ctx.run_ops(&ops::zero_ops(ids), &self.store);
        }
        self.queue.clear(&self.ctx, &self.store, ids)
    }
    fn read_many(&mut self, parts: &[(usize, usize)]) -> Result<Vec<f32>, String> {
        if !self.queued {
            let mut out = Vec::with_capacity(parts.iter().map(|p| p.1).sum());
            for &(id, n) in parts {
                out.extend(self.ctx.read(&self.store, id, n)?);
            }
            return Ok(out);
        }
        self.queue.read_many(&self.ctx, &self.store, parts)
    }
    fn while_cpu(&mut self, work: &mut dyn FnMut()) {
        if self.queued {
            self.queue.while_cpu(&self.ctx.dev, work)
        } else {
            work()
        }
    }
    fn end_batch(&mut self) -> Result<(), String> {
        self.queue.read_timers(&self.ctx)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The model on the backend
// ---------------------------------------------------------------------------------------------------------------------

fn dims_of(m: &TModel) -> Dims {
    let c = &m.c;
    Dims { d: c.d, nh: c.nh, nkv: c.nkv, hd: c.hd, ff: c.ff, eps: c.eps, rope_norm: c.rope_norm, qk_norm: c.qk_norm, bias: c.bias, r: rank_of(&m.lora), scale: m.scale }
}

/// The program is the layer of Qwen2, Qwen3 and Llama. The trainer knows more architectures (`ArchX`), and on those the program would return wrong
/// gradients without any error, so they are refused here and train on the CPU. The RoPE frequencies are not a reason: they arrive in the table.
fn covered(c: &Cfg) -> Result<(), String> {
    let x = &c.x;
    let base = 1.0 / (c.hd as f32).sqrt();
    let extra = [
        (x.gelu, "a GELU feed-forward"),
        (x.post_norms, "norms after the blocks"),
        (x.embed_scale != 1.0, "a scaled embedding"),
        (x.residual_scale != 1.0, "scaled residuals"),
        (x.logit_scale != 0.0 && x.logit_scale != 1.0, "scaled logits"),
        ((c.att_scale() - base).abs() > 1e-6 * base, "its own attention scale"),
        (x.window > 0, "a sliding window"),
        (x.nope_every > 0, "layers without RoPE"),
        (c.n_rot() != c.hd, "a partial RoPE"),
        (!x.rope_inv_local.is_empty(), "two RoPE tables"),
        (x.fused_qkv || x.fused_gate_up, "joined matrices"),
    ];
    match extra.iter().find(|e| e.0) {
        Some((_, what)) if !fused::plant70(8) => Err(format!("the model has {what}, which the GPU trainer does not compute")),
        _ => Ok(()),
    }
}

/// The model has what the program needs: an adapter pair of one rank on every matrix, frozen matrices of the shapes the config says, the norm
/// vectors and biases the config switches on.
fn check_model(m: &TModel) -> Result<(), String> {
    covered(&m.c)?;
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

/// Names of the two passes for `Backend::run_program`.
const PASS_FWD: usize = 0;
const PASS_BWD: usize = 1;

/// One example: forward over its `t_run` tokens (layer inputs kept), the CPU head, then the backward layer by layer (each layer recomputed from its
/// kept input). The gradient entering the backward is scaled by the example's weight `w` (counted / total counted of the batch), so the adapter
/// gradients accumulate already weighted. Returns the example's mean loss.
fn run_example(be: &mut dyn Backend, lay: &Layout, m: &TModel, e: &Example, w: f64, cx: Cx, hc: &HeadCfg) -> Result<f64, String> {
    let c = &m.c;
    let d = c.d;
    let t = e.plan.t_run;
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
    be.run_program(PASS_FWD, &ops::forward_program(lay, t))?;
    let xf = be.read(s.xs[lay.nl], t * d)?;
    let mut dy = vec![0f32; t * d];
    let mut loss = 0f64;
    let mut head = || {
        let mut hn = vec![0f32; t * d];
        let mut rs = vec![0f32; t];
        rmsnorm_fwd(&xf, &m.out_norm, d, c.eps, &mut hn, &mut rs);
        let mut dh = vec![0f32; t * d];
        let out = head_masked(cx, hc, &m.head, &hn, t, &e.plan.pos, &e.plan.target, &mut dh, 0);
        let wf = w as f32;
        for v in dh.iter_mut() {
            *v *= wf;
        }
        rmsnorm_bwd(&xf, &m.out_norm, &rs, &dh, d, &mut dy, 0);
        loss = out.loss;
    };
    clock::span(|t| &mut t.head, || be.while_cpu(&mut head));
    be.upload(s.dya, &dy)?;
    be.run_program(PASS_BWD, &ops::backward_program(lay, t))?;
    Ok(loss)
}

/// The batch gradient (the same contract as `batch_grad`: the gradient of the mean cross-entropy over all counted tokens of the batch, in the order of
/// `flatten_params`) computed through a backend. The static data (`upload_static`) must be on the backend already.
pub(super) fn batch_flow(be: &mut dyn Backend, lay: &Layout, m: &TModel, exs: &[&Example], hc: &HeadCfg, cx: Cx, cancel: &AtomicBool) -> Result<Outcome, String> {
    clock::reset();
    let t0 = Instant::now();
    upload_params(be, lay, m)?;
    let grads = lay.grads();
    be.clear(&grads)?;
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
    let grad = be.read_many(&grads)?;
    if grad.len() != param_count(&m.lora) {
        return Err(format!("the card returned {} gradient values for {} parameters", grad.len(), param_count(&m.lora)));
    }
    let total_s = t0.elapsed().as_secs_f64();
    clock::note(|t| t.total = total_s);
    be.end_batch()?;
    if clock::level() > 0 {
        for l in clock::last().lines() {
            eprintln!("[lora-gpu] {l}");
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
    key: (u64, usize, Dims, clock::Mode),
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
    let mode = clock::mode();
    let key = (model_fingerprint(m), nl, dims.clone(), mode);
    let mut guard = TRAINER.lock().map_err(|_| "the GPU trainer state is poisoned".to_string())?;
    if guard.as_ref().map(|t| t.key != key).unwrap_or(false) {
        *guard = None;
    }
    if guard.is_none() {
        let selector = std::env::var("BURITI_LORA_GPU_DEVICE").unwrap_or_else(|_| "best".to_string());
        let mut ctx = gpu_exec::GpuCtx::open(&selector)?;
        let pl = plan::plan(&dims, nl, t_need, plan::budget_bytes(), ctx.dev.caps.max_storage_buffer_binding_size)?;
        let fused = mode.fused && {
            let c = pick::choose(&mut ctx, &dims);
            eprintln!("[lora-gpu] {}", c.text);
            c.fused
        };
        let lay = Layout::with_program(&dims, nl, pl.t_cap, fused);
        let store = ctx.new_store(&lay.sizes, lay.n_persist)?;
        let mut be = GpuBackend::new(ctx, store, mode.queued);
        upload_static(&mut be, &lay, m)?;
        eprintln!("[lora-gpu] training on {} ({} MB planned, sequences up to {} tokens)", be.ctx.dev.name(), pl.bytes >> 20, pl.t_cap);
        *guard = Some(Trainer { be, lay, key });
    }
    let tr = guard.as_mut().ok_or("the GPU trainer is not ready")?;
    if t_need > tr.lay.t_cap {
        let pl = plan::plan(&tr.lay.dims, nl, t_need, plan::budget_bytes(), tr.be.ctx.dev.caps.max_storage_buffer_binding_size)?;
        let lay = Layout::with_program(&tr.lay.dims, nl, pl.t_cap, tr.lay.fused);
        tr.be.queue.forget();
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
