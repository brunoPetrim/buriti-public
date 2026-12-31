//! The optimizer and the state of a run (DS-8b): AdamW with bias correction and decoupled weight decay (not on norms nor on the
//! embedding), global-norm clipping, linear warm-up and cosine decay, gradient accumulation, f32 master weights, and a checkpoint
//! from which the run continues with the same bits.
//!
//! The formulas are the ones the LoRA trainer already uses and tests (`src/native/lora_train.rs`: `lr_at` at line 390,
//! `clip_global_norm` at 411, `adamw_chunk_t` at 432, the checkpoint at 795-905). Those functions are private to that module and
//! take its own settings struct, so they are written again here, operation for operation, instead of being called.

use std::path::Path;

use super::model::{batch_grad, check_batch, Example, Layout, Slot, TinyConfig, TinyModel};
use super::tt_plant;

/// The settings that fix the path of a run.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct TrainCfg {
    /// peak learning rate
    pub lr: f32,
    /// the rate at the end of the cosine, as a share of the peak
    pub min_lr_ratio: f32,
    pub warmup_steps: u64,
    /// optimizer steps of the whole run (the cosine ends there)
    pub total_steps: u64,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    /// largest global gradient norm (0 = no clipping)
    pub clip_norm: f32,
    /// micro-batches per optimizer step (their gradients are averaged)
    pub accum: usize,
    /// gradient slots of a micro-batch (`batch_grad`); changes the last bits of a gradient, never with the number of threads
    pub grad_slots: usize,
    /// run the slots on the rayon pool (same bits either way)
    pub par: bool,
}

impl TrainCfg {
    /// Rate 3e-3 with a warm-up of a tenth of the run (at most 100 steps) and a cosine to 10%, betas 0.9 and 0.999, decay 0.01,
    /// clipping at 1.0, no accumulation, 4 gradient slots.
    pub(crate) fn basic(total_steps: u64) -> TrainCfg {
        TrainCfg { lr: 3e-3, min_lr_ratio: 0.1, warmup_steps: (total_steps / 10).clamp(1, 100), total_steps, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, clip_norm: 1.0, accum: 1, grad_slots: 4, par: true }
    }

    pub(crate) fn check(&self) -> Result<(), String> {
        let ok = self.lr.is_finite() && self.lr > 0.0 && (0.0..=1.0).contains(&self.min_lr_ratio) && self.total_steps >= 1 && (0.0..1.0).contains(&self.beta1) && (0.0..1.0).contains(&self.beta2) && self.eps > 0.0 && self.weight_decay >= 0.0 && self.clip_norm >= 0.0 && self.accum >= 1 && self.grad_slots >= 1;
        if ok {
            Ok(())
        } else {
            Err("the training settings are not valid".to_string())
        }
    }
}

/// The learning rate of optimizer step `step` (0-based): linear warm-up to the peak over `warmup_steps` (the first step already has
/// `lr / warmup`), then a cosine that reaches `min_lr_ratio * lr` on the last step. `lr_at` of `src/native/lora_train.rs:390`.
pub(crate) fn lr_at(c: &TrainCfg, step: u64) -> f32 {
    let base = c.lr as f64;
    let min = base * c.min_lr_ratio as f64;
    let lr = if c.warmup_steps > 0 && step < c.warmup_steps {
        let w = if tt_plant(25) { 1.0 } else { (step + 1) as f64 / c.warmup_steps as f64 };
        base * w
    } else {
        let decay_total = c.total_steps.saturating_sub(c.warmup_steps);
        let denom = decay_total.saturating_sub(1).max(1) as f64;
        let prog = ((step - c.warmup_steps.min(step)) as f64 / denom).clamp(0.0, 1.0);
        if tt_plant(26) {
            base
        } else {
            min + (base - min) * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos())
        }
    };
    lr as f32
}

/// Scales `g` so that its global L2 norm is at most `max_norm` (PyTorch's rule: the factor is `max / (norm + 1e-6)` when the norm is
/// larger). Returns the norm BEFORE the clip, summed in f64 in order. `max_norm <= 0` only measures. `clip_global_norm` of
/// `src/native/lora_train.rs:411`.
pub(crate) fn clip_global_norm(g: &mut [f32], max_norm: f32) -> f64 {
    let mut sq = 0f64;
    for x in g.iter() {
        sq += (*x as f64) * (*x as f64);
    }
    let norm = sq.sqrt();
    if !tt_plant(24) && max_norm > 0.0 && norm > max_norm as f64 {
        let s = (max_norm as f64 / (norm + 1e-6)) as f32;
        for x in g.iter_mut() {
            *x *= s;
        }
    }
    norm
}

/// The two moments of AdamW and the number of optimizer steps done.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Adam {
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub step: u64,
}

impl Adam {
    pub(crate) fn new(n: usize) -> Adam {
        Adam { m: vec![0.0; n], v: vec![0.0; n], step: 0 }
    }
}

/// One AdamW step at the rate `lr`: `m = b1 m + (1 - b1) g`, `v = b2 v + (1 - b2) g^2`, `p -= lr * (m_hat / (sqrt(v_hat) + eps) + wd p)`
/// with `m_hat = m / (1 - b1^t)`, `v_hat = v / (1 - b2^t)` and `t` counted from 1 (`adamw_chunk_t`, `src/native/lora_train.rs:432`).
/// The decay is decoupled (it never enters the moments) and applies only to the tensors marked `decay` (the matrices; not the norms,
/// not the embedding). Every element is independent of the others.
pub(crate) fn adamw_step(p: &mut [f32], g: &[f32], st: &mut Adam, slots: &[Slot], c: &TrainCfg, lr: f32) {
    assert!(p.len() == g.len() && p.len() == st.m.len() && p.len() == st.v.len(), "tinytrain: optimizer shapes");
    let t = st.step + 1;
    let bc1 = if tt_plant(21) { 1.0 } else { (1.0 - (c.beta1 as f64).powi(t as i32)) as f32 };
    let bc2 = if tt_plant(20) { 1.0 } else { (1.0 - (c.beta2 as f64).powi(t as i32)) as f32 };
    let (everywhere, coupled) = (tt_plant(22), tt_plant(23));
    let (b1, b2, eps) = (c.beta1, c.beta2, c.eps);
    for s in slots {
        let wd = if s.decay || everywhere { c.weight_decay } else { 0.0 };
        for i in s.span.r() {
            let gi = if coupled { g[i] + wd * p[i] } else { g[i] };
            st.m[i] = b1 * st.m[i] + (1.0 - b1) * gi;
            st.v[i] = b2 * st.v[i] + (1.0 - b2) * gi * gi;
            let mh = st.m[i] / bc1;
            let vh = st.v[i] / bc2;
            let dec = if coupled { 0.0 } else { wd * p[i] };
            p[i] -= lr * (mh / (vh.sqrt() + eps) + dec);
        }
    }
    st.step = t;
}

/// What one optimizer step reports.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StepLog {
    /// optimizer steps done, this one included
    pub step: u64,
    /// mean loss per counted target, averaged over the micro-batches of the step (before the update)
    pub loss: f64,
    /// global gradient norm before the clip
    pub grad_norm: f64,
    pub lr: f32,
    /// counted targets of the step
    pub tokens: usize,
}

/// A run: the model (f32 master weights), the optimizer state and the gradient being accumulated.
pub(crate) struct Trainer {
    pub model: TinyModel<f32>,
    pub cfg: TrainCfg,
    pub adam: Adam,
    /// a number of the caller's that travels in the checkpoint: where the data loader must continue
    pub data_cursor: u64,
    acc: Vec<f32>,
    acc_n: usize,
    acc_loss: f64,
    acc_tokens: usize,
}

impl Trainer {
    pub(crate) fn new(model: TinyModel<f32>, cfg: TrainCfg) -> Result<Trainer, String> {
        cfg.check()?;
        let n = model.p.len();
        Ok(Trainer { model, cfg, adam: Adam::new(n), data_cursor: 0, acc: Vec::new(), acc_n: 0, acc_loss: 0.0, acc_tokens: 0 })
    }

    /// Every optimizer step of the run was done.
    pub(crate) fn done(&self) -> bool {
        self.adam.step >= self.cfg.total_steps
    }

    /// Micro-batches already accumulated towards the next optimizer step (0 = at a step boundary, where a checkpoint can be taken).
    pub(crate) fn pending(&self) -> usize {
        self.acc_n
    }

    /// One micro-batch: its gradient joins the accumulator; after `accum` of them the optimizer steps (average, clip, schedule,
    /// AdamW) and the log of the step comes back. `Ok(None)` = accumulated, no step yet. An error leaves the weights untouched.
    pub(crate) fn micro_step(&mut self, batch: &[Example]) -> Result<Option<StepLog>, String> {
        if self.done() {
            return Err("the run already did all its steps".to_string());
        }
        check_batch(&self.model.cfg, batch)?;
        let (loss, g, n) = batch_grad(&self.model, batch, self.cfg.grad_slots, self.cfg.par);
        if !loss.is_finite() {
            return Err(format!("the loss is not finite at step {}", self.adam.step + 1));
        }
        if self.acc_n == 0 {
            self.acc = g;
        } else {
            for (a, b) in self.acc.iter_mut().zip(&g) {
                *a += *b;
            }
        }
        self.acc_n += 1;
        self.acc_loss += loss;
        self.acc_tokens += n;
        if self.acc_n < self.cfg.accum {
            return Ok(None);
        }
        if self.acc_n > 1 && !tt_plant(27) {
            let inv = 1.0 / self.acc_n as f32;
            for x in self.acc.iter_mut() {
                *x *= inv;
            }
        }
        let grad_norm = clip_global_norm(&mut self.acc, self.cfg.clip_norm);
        if !grad_norm.is_finite() {
            self.reset_acc();
            return Err(format!("the gradient is not finite at step {}", self.adam.step + 1));
        }
        let lr = lr_at(&self.cfg, self.adam.step);
        adamw_step(&mut self.model.p, &self.acc, &mut self.adam, &self.model.lay.slots, &self.cfg, lr);
        let log = StepLog { step: self.adam.step, loss: self.acc_loss / self.acc_n as f64, grad_norm, lr, tokens: self.acc_tokens };
        self.reset_acc();
        Ok(Some(log))
    }

    fn reset_acc(&mut self) {
        self.acc = Vec::new();
        self.acc_n = 0;
        self.acc_loss = 0.0;
        self.acc_tokens = 0;
    }

    /// The bytes of a checkpoint: magic, fingerprint, step, data cursor, parameter count, then the weights and the two moments as f32
    /// (little endian), then the FNV-1a checksum of everything before it. Only at a step boundary (`pending() == 0`).
    pub(crate) fn checkpoint_bytes(&self) -> Result<Vec<u8>, String> {
        if self.acc_n != 0 {
            return Err("a checkpoint can only be taken between two optimizer steps".to_string());
        }
        let n = self.model.p.len();
        let mut b = Vec::with_capacity(CKPT_HEADER + 12 * n + 8);
        b.extend_from_slice(CKPT_MAGIC);
        for x in [fingerprint(&self.model.cfg, &self.cfg, n), self.adam.step, self.data_cursor, n as u64] {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.model.p {
            b.extend_from_slice(&x.to_le_bytes());
        }
        for x in &self.adam.m {
            b.extend_from_slice(&x.to_le_bytes());
        }
        let zero_v = tt_plant(28);
        for x in &self.adam.v {
            let y = if zero_v { 0.0f32 } else { *x };
            b.extend_from_slice(&y.to_le_bytes());
        }
        let h = fnv_bytes(FNV0, &b);
        b.extend_from_slice(&h.to_le_bytes());
        Ok(b)
    }

    /// Writes the checkpoint to `<path>.tmp` and renames it over `path` (a crash leaves the previous checkpoint whole).
    pub(crate) fn save(&self, path: &Path) -> Result<(), String> {
        let bytes = self.checkpoint_bytes()?;
        let mut tmp = path.as_os_str().to_os_string();
        tmp.push(".tmp");
        let tmp = std::path::PathBuf::from(tmp);
        std::fs::write(&tmp, &bytes).map_err(|e| format!("could not write the checkpoint: {e}"))?;
        std::fs::rename(&tmp, path).map_err(|e| format!("could not finish the checkpoint: {e}"))
    }

    /// A run from the bytes of a checkpoint of the SAME model shape and training settings. Checks the magic, the size, the checksum,
    /// the fingerprint and the parameter count; a damaged or foreign file is an error in plain English, never a panic.
    pub(crate) fn restore(model_cfg: TinyConfig, cfg: TrainCfg, b: &[u8]) -> Result<Trainer, String> {
        cfg.check()?;
        model_cfg.check()?;
        if b.len() < CKPT_HEADER + 8 || &b[..8] != CKPT_MAGIC {
            return Err("this file is not a checkpoint of the tiny model trainer".to_string());
        }
        let n_params = Layout::new(&model_cfg).n_params;
        let n = rd_u64(b, 32);
        if n != n_params as u64 {
            return Err(format!("the checkpoint holds {n} parameters, this model has {n_params}"));
        }
        let n = n_params;
        let size = n.checked_mul(12).and_then(|x| x.checked_add(CKPT_HEADER + 8));
        if size != Some(b.len()) {
            return Err("the checkpoint is truncated or has the wrong size".to_string());
        }
        let body = b.len() - 8;
        if !tt_plant(30) && fnv_bytes(FNV0, &b[..body]) != rd_u64(b, body) {
            return Err("the checkpoint is corrupt (the checksum does not match)".to_string());
        }
        if rd_u64(b, 8) != fingerprint(&model_cfg, &cfg, n) {
            return Err("the checkpoint belongs to another run (the model shape or the training settings changed)".to_string());
        }
        let step = if tt_plant(29) { 0 } else { rd_u64(b, 16) };
        let data_cursor = rd_u64(b, 24);
        let off = CKPT_HEADER;
        let model = TinyModel::from_params(model_cfg, rd_f32s(b, off, n))?;
        let adam = Adam { m: rd_f32s(b, off + 4 * n, n), v: rd_f32s(b, off + 8 * n, n), step };
        Ok(Trainer { model, cfg, adam, data_cursor, acc: Vec::new(), acc_n: 0, acc_loss: 0.0, acc_tokens: 0 })
    }

    pub(crate) fn load(model_cfg: TinyConfig, cfg: TrainCfg, path: &Path) -> Result<Trainer, String> {
        let b = std::fs::read(path).map_err(|e| format!("could not read the checkpoint: {e}"))?;
        Trainer::restore(model_cfg, cfg, &b)
    }
}

/// The step a checkpoint file was taken at, read from its header alone (round a74). NOTHING else is checked here (not the checksum,
/// not the shape): it only tells the screen where a run found on disk would continue; `Trainer::load` decides if it can.
/// `None` = the file is not there or does not start like a checkpoint.
pub(crate) fn checkpoint_step(path: &Path) -> Option<u64> {
    use std::io::Read;
    let mut h = [0u8; CKPT_HEADER];
    std::fs::File::open(path).ok()?.read_exact(&mut h).ok()?;
    (&h[..8] == CKPT_MAGIC).then(|| rd_u64(&h, 16))
}

// ---------------------------------------------------------------------------------------------------------------------
// The checkpoint bytes
// ---------------------------------------------------------------------------------------------------------------------

const CKPT_MAGIC: &[u8; 8] = b"BTINYCK1";
/// magic, fingerprint, step, data cursor, parameter count
const CKPT_HEADER: usize = 8 + 4 * 8;
const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv_bytes(mut h: u64, b: &[u8]) -> u64 {
    for x in b {
        h = (h ^ *x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

fn rd_u64(b: &[u8], off: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[off..off + 8]);
    u64::from_le_bytes(a)
}

fn rd_f32s(b: &[u8], off: usize, n: usize) -> Vec<f32> {
    b[off..off + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// A hash of everything that fixes the path of a run: the shape of the model and the training settings (not `par`: it does not
/// change the bits). A checkpoint of another run is refused.
pub(crate) fn fingerprint(m: &TinyConfig, c: &TrainCfg, n_params: usize) -> u64 {
    let mut b: Vec<u8> = Vec::new();
    let mut u = |x: u64| b.extend_from_slice(&x.to_le_bytes());
    for x in [m.n_vocab, m.n_ctx, m.n_layer, m.n_dense, m.n_embd, m.n_head, m.qk_nope, m.qk_rope, m.v_head, m.kv_rank, m.q_rank, m.n_ff, m.n_expert, m.n_expert_used, m.n_shared, m.n_ff_exp, m.moe_norm as usize, m.tied as usize] {
        u(x as u64);
    }
    for x in [m.moe_scale, m.eps, m.rope_base, c.lr, c.min_lr_ratio, c.beta1, c.beta2, c.eps, c.weight_decay, c.clip_norm] {
        u(x.to_bits() as u64);
    }
    for x in [c.warmup_steps, c.total_steps, c.accum as u64, c.grad_slots as u64, n_params as u64] {
        u(x);
    }
    fnv_bytes(FNV0, &b)
}
