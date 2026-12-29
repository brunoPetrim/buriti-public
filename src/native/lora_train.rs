//! LoRA training, step P1 proper (`docs/LORA-TRAINING.md`): the TRAINING LOOP and the ADAPTER EXPORT. Part of the program since A24-LORAP1
//! (a child module of `lora_p1`, which is a child of `lora_p0`); the product interface is `product` (section 8), the tests are in `tests`. It reuses the private P0/P1 pieces (the layer forward and backward, the LoRA pair, the masked head).
//!
//! What is here:
//! - `TModel`: a model made of frozen layers (borrowed from a GGUF or owned f32), the embedding, the output norm and the head.
//!   `tstep` is the P1 `step` with the embedding read through `Mat` (a real vocabulary is never held in f32).
//! - Data: `make_example` (tokens, the assistant-only mask of P1, optional cut to a maximum length), `epoch_order` (a
//!   deterministic shuffle from `(seed, epoch)`), `batch_grad` (token-weighted gradient of a batch of examples).
//! - The optimizer: AdamW on the LoRA matrices only (`adamw_update`, decoupled weight decay), a learning-rate schedule with linear
//!   warm-up and constant / linear / cosine decay (`lr_at`), global gradient-norm clipping (`clip_global_norm`).
//! - The loop `train`: batches, loss log through a callback, a cancel flag (checked between examples; a cancelled step changes
//!   nothing), a step limit (pause), a non-finite loss or gradient stops the run WITHOUT touching the parameters.
//! - The best epoch (A70-TRAIN): after every epoch the validation loss is computed and the parameters of the epoch with the lowest one are kept
//!   (`Best`, `note_valid`); the export writes THOSE, not the last ones, and a run can end early after N epochs without a gain (`stop_early`).
//!   Without validation examples the last state is exported, as before.
//! - Checkpoints (`save_checkpoint`, `load_checkpoint`): the adapter parameters AND the optimizer state (m, v), the best epoch so far, the step,
//!   the epoch and the position in the epoch, a checksum and a fingerprint of the settings and the data; written to a temporary file and
//!   renamed. A run resumed from a checkpoint is bit-identical to an uninterrupted run (the shuffle depends only on seed and
//!   epoch, never on a stream that would have to be saved).
//! - Export: `export_adapter_gguf` writes the file llama.cpp and the own engine load (`general.type = adapter`, `adapter.type =
//!   lora`, `adapter.lora.alpha`, tensors `blk.N.<kind>.weight.lora_a` with dims `[in, r]` and `.lora_b` with dims `[r, out]`, F32 or
//!   F16), written to match `native/lora.rs` (the loader) exactly; `export_peft` writes the Hugging Face PEFT layout
//!   (`adapter_model.safetensors` with `base_model.model.model.layers.N.<module>.lora_A.weight` / `lora_B.weight` and
//!   `adapter_config.json`). `lora_from_adapter` reads a loaded adapter back into trainer layout (used by the tests, and later by
//!   "continue training an adapter").
//!
//! Layout (see P0): a LoRA pair is `a: [r, in]` and `bt: [r, out]` (B transposed). The GGUF `lora_a` data is `a` as it is; the GGUF
//! `lora_b` data is `B = bt^T`, `[out, r]` row-major (dims `[r, out]` in GGUF order, the first dimension varies fastest). The
//! effective scale is `alpha / r`, the same as the loader (`user_scale * alpha / rank`, user scale 1).
//!
//! Tests (no model file): AdamW against a hand-computed step and an f64 reference, the schedule and the clipping, the data order and
//! the mask, the flat parameter layout, the token-weighted batch gradient, convergence on a toy dataset (the loss is strictly lower
//! after training, deterministic), resume from a checkpoint bit by bit (after a pause and after a cancel), refusal of a corrupt or
//! foreign checkpoint, export then load (the loader gets the same numbers; the trainer branch and the engine branch agree),
//! F16 export, PEFT export read back, and the real engine (`Model` + `attach_lora`) against the trainer's float forward on a
//! synthetic llama. `BURITI_PLANT_A21_LORATRAIN=<1..22>` plants a bug (list at `chk_*` and in the test
//! `a21_loratrain_planted_bugs_are_caught`). The ignored `a21_lorafit_real_epoch` runs a tiny epoch on the Qwen 2.5 0.5B Q4_0
//! file: see its doc comment.
#![allow(dead_code)]

use super::*;
use crate::native::lora as lora_io;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};

// The GPU path of the gradient (A25-LORAGPU): off unless asked for, falls back to the CPU path below (see lora_gpu/mod.rs).
#[path = "lora_gpu/mod.rs"]
pub(crate) mod lora_gpu;

// What the trainer sees for the first example of a data file, with the student's own chat template (A55-TEACH, DS-3).
#[path = "lora_teach.rs"]
pub(crate) mod lora_teach;

// GRPO on the trainer (A56-GRPO, DS-4 of `docs/ROADMAP-DEEPSEEK.md`): the policy of `crate::grpo` over the trainer's model and the engine.
#[path = "lora_grpo.rs"]
pub(crate) mod lora_grpo;

// ---------------------------------------------------------------------------------------------------------------------
// 1. The model (frozen layers, embedding, output norm, head) and the flat parameter vector
// ---------------------------------------------------------------------------------------------------------------------

/// Names of the seven adapted matrices in GGUF (the order of `M_Q`..`M_D`, which is the order of `lora::Kind`).
const KIND_GGUF: [&str; 7] = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];
/// The same in the Hugging Face layout (module path inside a decoder layer).
const KIND_PEFT: [&str; 7] = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"];
/// The slot numbers as a table (so that a one-element slice of a slot can be taken).
static MAT_SLOTS: [usize; 7] = [M_Q, M_K, M_V, M_O, M_G, M_U, M_D];

/// How an architecture names and groups the adapted matrices in the exported files (A25-LORAARCH).
///
/// Names (read from the Hugging Face modeling files, not from memory): Llama, Mistral, Granite, SmolLM3 and Gemma 3 use
/// `model.layers.N.self_attn.{q,k,v,o}_proj` and `model.layers.N.mlp.{gate,up,down}_proj`; Phi-3 keeps ONE `self_attn.qkv_proj` (output
/// `[q; k; v]`) and ONE `mlp.gate_up_proj` (output `[gate; up]`, gate first: `gate, up = x.chunk(2, dim=-1)`), so its LoRA has one pair on each
/// fused module, exactly what PEFT makes. `Gemma3ForCausalLM` (the 1B) holds the layers at `model.layers`; `Gemma3ForConditionalGeneration`
/// (4B and up, a vision tower in the checkpoint) holds them at `model.language_model.layers`, which gives the PEFT key prefix
/// `base_model.model.model.language_model.layers`. The GGUF names follow `gguf-py`'s tensor map: `attn_qkv` for `qkv_proj`, `ffn_up` for
/// `gate_up_proj` (the engine and llama.cpp apply the pair to the fused matrix).
#[derive(Clone, Debug)]
struct ExportLayout {
    arch: String,
    fused_qkv: bool,
    fused_gate_up: bool,
    /// PEFT key prefix up to and including `layers` (no trailing dot)
    peft_prefix: String,
}

impl ExportLayout {
    /// The separate-matrix layout of an architecture (no fused matrices).
    fn for_arch(arch: &str) -> ExportLayout {
        ExportLayout { arch: arch.to_string(), fused_qkv: false, fused_gate_up: false, peft_prefix: "base_model.model.model.layers".to_string() }
    }
    fn of(c: &Cfg, arch: &str) -> ExportLayout {
        // Gemma 3 1B (width 1152) is a causal LM without a vision tower; the larger ones are the conditional-generation class
        let prefix = if arch == "gemma3" && c.d != 1152 { "base_model.model.model.language_model.layers" } else { "base_model.model.model.layers" };
        ExportLayout { arch: arch.to_string(), fused_qkv: c.x.fused_qkv, fused_gate_up: c.x.fused_gate_up, peft_prefix: prefix.to_string() }
    }
    /// Is there a LoRA pair in slot `mi` (the k, v and up slots are empty when fused)?
    fn has_slot(&self, mi: usize) -> bool {
        !((self.fused_qkv && (mi == M_K || mi == M_V)) || (self.fused_gate_up && mi == M_U))
    }
    fn gguf_kind(&self, mi: usize) -> &'static str {
        match mi {
            M_Q if self.fused_qkv => "attn_qkv",
            M_G if self.fused_gate_up => "ffn_up",
            _ => KIND_GGUF[mi],
        }
    }
    fn peft_kind(&self, mi: usize) -> &'static str {
        match mi {
            M_Q if self.fused_qkv => "self_attn.qkv_proj",
            M_G if self.fused_gate_up => "mlp.gate_up_proj",
            _ => KIND_PEFT[mi],
        }
    }
}

struct TModel<'a> {
    c: Cfg,
    layers: Vec<LayerW<'a>>,
    lora: Vec<LayerLora>,
    emb: Mat<'a>,
    out_norm: Vec<f32>,
    head: Mat<'a>,
    /// `alpha / rank`
    scale: f32,
    vocab: usize,
}

/// Moves a P1 synthetic model into the trainer's model (the embedding becomes an f32 `Mat`).
fn tmodel_from_tiny(t: TinyModel) -> TModel<'static> {
    let (d, vocab) = (t.c.d, t.vocab);
    let emb = Mat::from_f32(&t.emb, vocab, d);
    TModel { c: t.c, layers: t.layers, lora: t.lora, emb, out_norm: t.out_norm, head: t.head, scale: t.scale, vocab }
}

/// Builds the trainer's model from a dense qwen2 / qwen3 / llama GGUF: frozen layers borrowed from the mapping, a fresh adapter
/// (A uniform in +-1/sqrt(in), B zero: the adapter starts as the identity).
fn tmodel_from_gguf<'a>(g: &'a Gguf, rank: usize, alpha: f32, seed: u64) -> Result<TModel<'a>, String> {
    if rank == 0 {
        return Err("the LoRA rank must be at least 1".to_string());
    }
    let (c, n_layer, vocab) = real_cfg(g)?;
    let mut layers = Vec::with_capacity(n_layer);
    for i in 0..n_layer {
        layers.push(load_layer(g, &c, i)?);
    }
    let emb = Mat::from_gguf(g, "token_embd.weight")?;
    let head = Mat::from_gguf(g, "output.weight").or_else(|_| Mat::from_gguf(g, "token_embd.weight"))?;
    let out_norm = read_vec(g, "output_norm.weight")?;
    if out_norm.len() != c.d {
        return Err(format!("output_norm.weight has {} values, expected {}", out_norm.len(), c.d));
    }
    let lora = init_lora(&c, n_layer, rank, seed);
    Ok(TModel { lora, scale: alpha / rank as f32, c, layers, emb, out_norm, head, vocab })
}

fn arch_of(g: &Gguf) -> String {
    g.meta.get("general.architecture").and_then(|v| v.as_str()).unwrap_or("").to_string()
}

fn mix_seed(seed: u64, k: u64) -> u64 {
    let mut z = seed ^ k.wrapping_mul(0x9E37_79B9_7F4A_7C15).wrapping_add(0x632B_E59B_D9B4_E019);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A fresh adapter on all seven matrices of every layer: A uniform in +-1/sqrt(in) (the bound of PEFT's Kaiming uniform with
/// a = sqrt(5)), B zero. Deterministic in `seed`.
fn init_lora(c: &Cfg, n_layer: usize, r: usize, seed: u64) -> Vec<LayerLora> {
    let mut rng = Rng(mix_seed(seed, 0xA21) | 1);
    let mut out = Vec::with_capacity(n_layer);
    for _ in 0..n_layer {
        let m: [Option<Lora>; 7] = std::array::from_fn(|i| {
            if !c.has_slot(i) {
                return None;
            }
            let (inn, outd) = c.dims(i);
            let bound = 1.0 / (inn as f32).sqrt();
            let a: Vec<f32> = (0..r * inn).map(|_| rng.f() * bound).collect();
            Some(Lora { r, inn, out: outd, a, bt: vec![0.0; r * outd] })
        });
        out.push(LayerLora { m });
    }
    out
}

fn rank_of(l: &[LayerLora]) -> usize {
    l.iter().flat_map(|ll| ll.m.iter().flatten()).map(|x| x.r).next().unwrap_or(0)
}

fn param_count(l: &[LayerLora]) -> usize {
    l.iter().flat_map(|ll| ll.m.iter().flatten()).map(|x| x.a.len() + x.bt.len()).sum()
}

/// Parameters in the fixed order: layer, matrix (q, k, v, o, gate, up, down), A then B^T.
fn flatten_params(l: &[LayerLora]) -> Vec<f32> {
    let mut out = Vec::with_capacity(param_count(l));
    for ll in l {
        for x in ll.m.iter().flatten() {
            out.extend_from_slice(&x.a);
            out.extend_from_slice(&x.bt);
        }
    }
    out
}

fn load_params(l: &mut [LayerLora], p: &[f32]) -> Result<(), String> {
    let n = param_count(l);
    if p.len() != n {
        return Err(format!("the parameter vector has {} values, the adapter has {n}", p.len()));
    }
    let mut off = 0usize;
    for ll in l.iter_mut() {
        for x in ll.m.iter_mut().flatten() {
            let na = x.a.len();
            x.a.copy_from_slice(&p[off..off + na]);
            off += na;
            let nb = x.bt.len();
            x.bt.copy_from_slice(&p[off..off + nb]);
            off += nb;
        }
    }
    Ok(())
}

/// The gradients in the same order as `flatten_params`. Planted bug 10: B^T first, then A.
fn flatten_grads(g: &[LayerGrad], l: &[LayerLora], plant: u32) -> Vec<f32> {
    let mut out = Vec::with_capacity(param_count(l));
    for (gl, ll) in g.iter().zip(l) {
        for (gm, lm) in gl.g.iter().zip(ll.m.iter()) {
            if lm.is_some() {
                let gg = gm.as_ref().expect("gradient buffer of an adapted matrix");
                if plant == 10 {
                    out.extend_from_slice(&gg.dbt);
                    out.extend_from_slice(&gg.da);
                } else {
                    out.extend_from_slice(&gg.da);
                    out.extend_from_slice(&gg.dbt);
                }
            }
        }
    }
    out
}

/// One masked training step (the P1 `step` with the embedding read through `Mat`): the forward over `t` tokens (`t_run` when
/// `trim`), the masked head, and with `want_grad` the backward through the output norm and the layers (with or without
/// checkpointing of the layer inputs). The result of this function equals the P1 `step` bit for bit on the same model (a test).
fn tstep(cx: Cx, m: &TModel, tokens: &[u32], plan: &LossPlan, ckpt: bool, trim: bool, want_grad: bool, hc: &HeadCfg, plant: u32) -> StepOut {
    let c = &m.c;
    let d = c.d;
    let t = if trim { plan.t_run } else { tokens.len() };
    assert!(t <= tokens.len());
    let cs = rope_table(c, t);
    let mut x = vec![0f32; t * d];
    for ti in 0..t {
        let id = tokens[ti] as usize;
        assert!(id < m.vocab, "token id {id} is outside the vocabulary of {}", m.vocab);
        m.emb.dequant_rows(id, id + 1, &mut x[ti * d..(ti + 1) * d]);
    }
    if c.x.embed_scale != 1.0 {
        x.iter_mut().for_each(|v| *v *= c.x.embed_scale);
    }
    let nl = m.layers.len();
    let mut xs: Vec<Vec<f32>> = Vec::new();
    let mut tapes: Vec<Tape> = Vec::new();
    for li in 0..nl {
        if ckpt {
            xs.push(x.clone());
        }
        let (y, tp) = layer_fwd(cx, c, &m.layers[li], Some(&m.lora[li]), m.scale, &x, t, &cs);
        if want_grad && !ckpt {
            tapes.push(tp);
        }
        x = y;
    }
    let mut hn = vec![0f32; t * d];
    let mut rs = vec![0f32; t];
    rmsnorm_fwd(&x, &m.out_norm, d, c.eps, &mut hn, &mut rs);
    // Granite divides the logits by `logit_scale`: the head sees `hn / logit_scale`, and the gradient comes back through the same factor
    let ls = if c.x.logit_scale > 0.0 { 1.0 / c.x.logit_scale } else { 1.0 };
    if ls != 1.0 {
        hn.iter_mut().for_each(|v| *v *= ls);
    }
    let mut dh = vec![0f32; t * d];
    let out = head_masked_w(cx, hc, &m.head, &hn, t, &plan.pos, &plan.target, &mut dh, plant, plan.weights.as_deref());
    // planted A25 bug 109: the logit scale is missing in the gradient
    if ls != 1.0 && plant != 109 {
        dh.iter_mut().for_each(|v| *v *= ls);
    }
    let mut grads: Vec<LayerGrad> = m.lora.iter().map(|l| l.zeros_like()).collect();
    if want_grad {
        let mut dy = vec![0f32; t * d];
        rmsnorm_bwd(&x, &m.out_norm, &rs, &dh, d, &mut dy, 0);
        for li in (0..nl).rev() {
            let tp = if ckpt {
                layer_fwd(cx, c, &m.layers[li], Some(&m.lora[li]), m.scale, &xs[li], t, &cs).1
            } else {
                tapes.pop().expect("one tape per layer")
            };
            dy = layer_bwd(cx, c, &m.layers[li], Some(&m.lora[li]), m.scale, &tp, &dy, t, &cs, &mut grads[li], 0);
        }
    }
    StepOut { loss: out.loss, n: out.n, t, positions_run: out.positions_run, grads }
}

/// The logits of every position (no loss, no mask): the float forward of the trainer, for the comparison with the engine.
fn forward_logits(cx: Cx, m: &TModel, tokens: &[u32]) -> Vec<Vec<f32>> {
    let c = &m.c;
    let (d, t) = (c.d, tokens.len());
    let cs = rope_table(c, t);
    let mut x = vec![0f32; t * d];
    for ti in 0..t {
        let id = tokens[ti] as usize;
        assert!(id < m.vocab, "token id {id} is outside the vocabulary of {}", m.vocab);
        m.emb.dequant_rows(id, id + 1, &mut x[ti * d..(ti + 1) * d]);
    }
    if c.x.embed_scale != 1.0 {
        x.iter_mut().for_each(|v| *v *= c.x.embed_scale);
    }
    for li in 0..m.layers.len() {
        x = layer_fwd(cx, c, &m.layers[li], Some(&m.lora[li]), m.scale, &x, t, &cs).0;
    }
    let mut hn = vec![0f32; t * d];
    let mut rs = vec![0f32; t];
    rmsnorm_fwd(&x, &m.out_norm, d, c.eps, &mut hn, &mut rs);
    let v = m.head.rows;
    let mut w = vec![0f32; v * d];
    m.head.dequant_rows(0, v, &mut w);
    let ls = if c.x.logit_scale > 0.0 { 1.0 / c.x.logit_scale } else { 1.0 };
    (0..t).map(|ti| (0..v).map(|o| dot_f32(&hn[ti * d..(ti + 1) * d], &w[o * d..(o + 1) * d]) * ls).collect()).collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// 2. Settings, the optimizer, the schedule, clipping
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum Sched {
    Constant,
    Linear,
    Cosine,
}

#[derive(Clone, Debug)]
struct TrainCfg {
    rank: usize,
    /// the scale is `alpha / rank`
    alpha: f32,
    /// peak learning rate
    lr: f32,
    /// the rate at the end of the decay, as a fraction of the peak
    min_lr_ratio: f32,
    warmup_steps: u64,
    sched: Sched,
    beta1: f32,
    beta2: f32,
    eps: f32,
    weight_decay: f32,
    /// maximum global gradient norm (0 = no clipping)
    clip_norm: f32,
    /// examples per optimizer step (the last batch of an epoch may be smaller)
    batch_size: usize,
    epochs: usize,
    seed: u64,
    /// recompute each layer in the backward (memory) instead of keeping every tape
    ckpt_layers: bool,
    head: HeadCfg,
    /// planted bug number (tests only; 0 in the program)
    plant: u32,
}

impl TrainCfg {
    /// Sensible defaults for a small LoRA (rank 8, alpha 16, rate 2e-4 with 10 warm-up steps and a cosine decay to 10%, clipping 1.0).
    fn basic(rank: usize, alpha: f32, head: HeadCfg) -> TrainCfg {
        TrainCfg { rank, alpha, lr: 2e-4, min_lr_ratio: 0.1, warmup_steps: 10, sched: Sched::Cosine, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, clip_norm: 1.0, batch_size: 4, epochs: 1, seed: 1, ckpt_layers: false, head, plant: 0 }
    }
    fn steps_per_epoch(&self, n_examples: usize) -> u64 {
        n_examples.div_ceil(self.batch_size.max(1)) as u64
    }
    fn total_steps(&self, n_examples: usize) -> u64 {
        self.epochs as u64 * self.steps_per_epoch(n_examples)
    }
}

/// The learning rate of optimizer step `step` (0-based) in a run of `total` steps: linear warm-up to the peak over
/// `warmup_steps` (the first step already has `lr / warmup`), then the decay to `min_lr_ratio * lr` that is reached on the last step.
/// Planted bug 4: no warm-up (the peak from the first step).
fn lr_at(c: &TrainCfg, step: u64, total: u64) -> f32 {
    let base = c.lr as f64;
    let min = base * c.min_lr_ratio as f64;
    let lr = if c.warmup_steps > 0 && step < c.warmup_steps {
        let w = if c.plant == 4 { 1.0 } else { (step + 1) as f64 / c.warmup_steps as f64 };
        base * w
    } else {
        let decay_total = total.saturating_sub(c.warmup_steps);
        let denom = decay_total.saturating_sub(1).max(1) as f64;
        let prog = ((step - c.warmup_steps.min(step)) as f64 / denom).clamp(0.0, 1.0);
        match c.sched {
            Sched::Constant => base,
            Sched::Linear => base + (min - base) * prog,
            Sched::Cosine => min + (base - min) * 0.5 * (1.0 + (std::f64::consts::PI * prog).cos()),
        }
    };
    lr as f32
}

/// Scales `g` so that its global L2 norm is at most `max_norm` (PyTorch's rule: factor `max / (norm + 1e-6)` when the norm is
/// larger); returns the norm BEFORE clipping (accumulated in f64, in order). `max_norm <= 0` only measures. Planted bug 5: never clips.
fn clip_global_norm(g: &mut [f32], max_norm: f32, plant: u32) -> f64 {
    let sq: f64 = g.iter().map(|x| (*x as f64) * (*x as f64)).sum();
    let norm = sq.sqrt();
    if plant != 5 && max_norm > 0.0 && norm > max_norm as f64 {
        let s = (max_norm as f64 / (norm + 1e-6)) as f32;
        for x in g.iter_mut() {
            *x *= s;
        }
    }
    norm
}

#[derive(Clone, Copy, Debug)]
struct AdamHp {
    b1: f32,
    b2: f32,
    eps: f32,
    wd: f32,
}

#[inline(always)]
fn adamw_chunk_t(p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], hp: &AdamHp, bc1: f32, bc2: f32, wd: f32, sign: f32, lr: f32) {
    for i in 0..p.len() {
        m[i] = hp.b1 * m[i] + (1.0 - hp.b1) * g[i];
        v[i] = hp.b2 * v[i] + (1.0 - hp.b2) * g[i] * g[i];
        let mh = m[i] / bc1;
        let vh = v[i] / bc2;
        p[i] -= sign * lr * (mh / (vh.sqrt() + hp.eps) + wd * p[i]);
    }
}

/// One AdamW step (decoupled weight decay, bias correction) at the 1-based optimizer step `t`. Every element is independent, so the
/// result does not depend on the thread count. Planted bugs: 1 the update has the wrong sign, 2 no bias correction of `v`, 3 no weight decay.
fn adamw_update(cx: Cx, p: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32], hp: &AdamHp, t: u64, lr: f32, plant: u32) {
    assert!(t >= 1, "AdamW steps are counted from 1");
    assert!(p.len() == g.len() && p.len() == m.len() && p.len() == v.len());
    let bc1 = (1.0 - (hp.b1 as f64).powi(t as i32)) as f32;
    let bc2 = if plant == 2 { 1.0 } else { (1.0 - (hp.b2 as f64).powi(t as i32)) as f32 };
    let wd = if plant == 3 { 0.0 } else { hp.wd };
    let sign = if plant == 1 { -1.0f32 } else { 1.0f32 };
    if cx.par {
        p.par_chunks_mut(4096)
            .zip(g.par_chunks(4096))
            .zip(m.par_chunks_mut(4096))
            .zip(v.par_chunks_mut(4096))
            .for_each(|(((p, g), m), v)| adamw_chunk_t(p, g, m, v, hp, bc1, bc2, wd, sign, lr));
    } else {
        adamw_chunk_t(p, g, m, v, hp, bc1, bc2, wd, sign, lr);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 3. Data: examples, the epoch order, the batch gradient
// ---------------------------------------------------------------------------------------------------------------------

/// One training example: the tokens of a chat rendered by the model's template, with the loss plan of P1 (assistant tokens only).
#[derive(Clone, Debug)]
struct Example {
    tokens: Vec<u32>,
    plan: LossPlan,
    /// tokens that count for the loss
    counted: usize,
    /// the example was cut inside an assistant turn (by `max_len` or because the end-of-turn token is missing)
    unterminated: bool,
}

/// Turns the tokens of a rendered chat into an example. `max_len > 0` cuts the tokens to that length first. `Ok(None)`: nothing
/// counts (no assistant turn survives the cut). Errors: a token outside the vocabulary. Planted bug 9: every token counts (no mask).
fn make_example(tokens: &[u32], mk: &TurnMarkers, max_len: usize, vocab: usize, plant: u32) -> Result<Option<Example>, String> {
    if let Some(&bad) = tokens.iter().find(|&&t| t as usize >= vocab) {
        return Err(format!("token id {bad} is outside the vocabulary of {vocab}"));
    }
    let cut: &[u32] = if max_len > 0 && tokens.len() > max_len { &tokens[..max_len] } else { tokens };
    let sp = assistant_targets(cut, mk, 0)?;
    let targets: Vec<usize> = if plant == 9 { unmasked_targets(cut.len()) } else { sp.targets.clone() };
    if targets.is_empty() {
        return Ok(None);
    }
    let plan = loss_plan(cut, &targets, 0);
    Ok(Some(Example { tokens: cut.to_vec(), counted: targets.len(), plan, unterminated: sp.unterminated }))
}

/// Builds the examples of a list of rendered chats; returns them and the number of chats that count nothing.
fn make_examples(chats: &[Vec<u32>], mk: &TurnMarkers, max_len: usize, vocab: usize) -> Result<(Vec<Example>, usize), String> {
    let mut out = Vec::new();
    let mut skipped = 0usize;
    for (i, t) in chats.iter().enumerate() {
        match make_example(t, mk, max_len, vocab, 0).map_err(|e| format!("chat {i}: {e}"))? {
            Some(e) => out.push(e),
            None => skipped += 1,
        }
    }
    Ok((out, skipped))
}

/// The order in which the examples of epoch `epoch` are visited: a Fisher-Yates shuffle seeded by `(seed, epoch)` ONLY, so a run
/// that resumes at an epoch gets the order it would have had. Planted bug 6: the epoch is ignored (the same order every epoch).
fn epoch_order(n: usize, seed: u64, epoch: u64, plant: u32) -> Vec<usize> {
    let mut idx: Vec<usize> = (0..n).collect();
    let e = if plant == 6 { 0 } else { epoch };
    let mut rng = Rng(mix_seed(seed, e) | 1);
    for i in (1..n).rev() {
        let j = (rng.next() % (i as u64 + 1)) as usize;
        idx.swap(i, j);
    }
    idx
}

struct BatchOut {
    /// mean cross-entropy over the counted tokens of the whole batch
    loss: f64,
    /// the gradient of that mean, in the order of `flatten_params`
    grad: Vec<f32>,
    counted: usize,
    examples: usize,
}

/// The gradient of the mean cross-entropy over ALL counted tokens of the batch: the examples are run in order, each one weighted by
/// `counted_i / counted_total` (a long answer weighs more than a short one, like a flat token average). `None`: the cancel flag was
/// seen between two examples (nothing is kept). Planted bugs: 8 every example weighs 1/B, 11 the cancel flag is ignored.
fn batch_grad(cx: Cx, m: &TModel, exs: &[&Example], cfg: &TrainCfg, cancel: &AtomicBool) -> Option<BatchOut> {
    match lora_gpu::try_batch_grad(cx, m, exs, cfg, cancel) {
        lora_gpu::Outcome::Done(o) => return Some(o),
        lora_gpu::Outcome::Cancelled => return None,
        lora_gpu::Outcome::NotUsed => {}
    }
    let total: usize = exs.iter().map(|e| e.counted).sum();
    let mut acc = vec![0f32; param_count(&m.lora)];
    let mut loss = 0f64;
    for e in exs {
        if cfg.plant != 11 && cancel.load(Ordering::Relaxed) {
            return None;
        }
        let o = tstep(cx, m, &e.tokens, &e.plan, cfg.ckpt_layers, true, true, &cfg.head, 0);
        let w = if cfg.plant == 8 { 1.0 / exs.len() as f64 } else { e.counted as f64 / total as f64 };
        loss += w * o.loss;
        let g = flatten_grads(&o.grads, &m.lora, cfg.plant);
        let wf = w as f32;
        for (a, b) in acc.iter_mut().zip(g.iter()) {
            *a += wf * *b;
        }
    }
    Some(BatchOut { loss, grad: acc, counted: total, examples: exs.len() })
}

/// The mean loss over the counted tokens of `ex` (no gradient).
fn eval_loss(cx: Cx, m: &TModel, ex: &[Example], hc: &HeadCfg) -> f64 {
    let (mut s, mut n) = (0f64, 0usize);
    for e in ex {
        let o = tstep(cx, m, &e.tokens, &e.plan, false, true, false, hc, 0);
        s += o.loss * e.counted as f64;
        n += e.counted;
    }
    s / n.max(1) as f64
}

// ---------------------------------------------------------------------------------------------------------------------
// 4. The training loop
// ---------------------------------------------------------------------------------------------------------------------

/// The parameters of the epoch with the lowest validation loss so far.
#[derive(Clone, Debug)]
struct Best {
    /// 1-based epoch
    epoch: u64,
    loss: f64,
    p: Vec<f32>,
}

/// Takes the validation loss of epoch `epoch` (1-based): the parameters are kept when it is the lowest so far. A tie keeps the earlier epoch
/// (less trained, nothing lost); a loss that is not a number never wins. Returns whether it is a new best. Planted bug A70 4: a later epoch always wins.
fn note_valid(best: &mut Option<Best>, epoch: u64, loss: f64, p: &[f32]) -> bool {
    if !loss.is_finite() {
        return false;
    }
    let gain = best.as_ref().is_none_or(|b| loss < b.loss) || crate::lora_data::a70_plant(4);
    if gain {
        *best = Some(Best { epoch, loss, p: p.to_vec() });
    }
    gain
}

/// Has the run gone `patience` finished epochs without a lower validation loss? 0 = never stop early. Without a best epoch (no validation
/// examples) it never stops. It depends only on the state, so a resumed run decides the same. Planted bug A70 3.
fn stop_early(best: &Option<Best>, epochs_done: u64, patience: u64) -> bool {
    patience > 0 && !crate::lora_data::a70_plant(3) && best.as_ref().is_some_and(|b| epochs_done >= b.epoch + patience)
}

/// Everything that changes during a run and must survive a restart.
#[derive(Clone, Debug)]
struct TrainState {
    /// optimizer steps done
    step: u64,
    /// the epoch of the next step
    epoch: u64,
    /// the position in the order of that epoch
    cursor: usize,
    p: Vec<f32>,
    m: Vec<f32>,
    v: Vec<f32>,
    /// finished epochs whose validation loss was computed (an epoch end can be left without one by a pause; the resumed run computes it first)
    evaluated: u64,
    /// the validation loss of the last evaluated epoch
    last_valid: Option<f64>,
    /// the best epoch so far (None: no validation examples, or no epoch finished yet)
    best: Option<Best>,
}

impl TrainState {
    fn fresh(p: Vec<f32>) -> TrainState {
        let n = p.len();
        TrainState { step: 0, epoch: 0, cursor: 0, p, m: vec![0.0; n], v: vec![0.0; n], evaluated: 0, last_valid: None, best: None }
    }
}

#[derive(Clone, Debug)]
struct LogRec {
    /// optimizer steps done including this one
    step: u64,
    /// the epoch this step ran in
    epoch: u64,
    /// mean cross-entropy over the counted tokens of the batch (before the update)
    loss: f64,
    /// gradient norm before clipping
    grad_norm: f64,
    lr: f32,
    /// counted tokens in the batch
    tokens: usize,
    examples: usize,
    /// wall-clock seconds since this call of `train` began (not part of any equality test)
    secs: f64,
}

#[derive(Clone, Debug)]
enum TrainEnd {
    /// every step of the schedule is done
    Done,
    /// the cancel flag was seen; the state is the one after the last completed step
    Cancelled,
    /// `max_steps` of this call were done; the number is the step reached
    PausedAt(u64),
    /// a non-finite loss or gradient, or a settings error; the state was not touched by the failing step
    Failed(String),
}

/// Runs optimizer steps until the schedule ends, the cancel flag is set, `max_steps` steps of this call are done, or a numeric
/// failure. `on_step` is called after every step with its record and the new state (save a checkpoint there when wanted). The model's
/// adapter is loaded from `st.p` before every step, so a state that was just read from a checkpoint is used as it is. Planted
/// bugs: 7 the cursor does not advance, 18 a non-finite loss or gradient is not detected.
fn train(cx: Cx, m: &mut TModel, ex: &[Example], cfg: &TrainCfg, st: &mut TrainState, cancel: &AtomicBool, max_steps: Option<u64>, on_step: &mut dyn FnMut(&LogRec, &TrainState)) -> TrainEnd {
    if ex.is_empty() {
        return TrainEnd::Failed("there are no training examples".to_string());
    }
    if cfg.batch_size == 0 || cfg.epochs == 0 {
        return TrainEnd::Failed("the batch size and the number of epochs must be at least 1".to_string());
    }
    let np = param_count(&m.lora);
    if st.p.len() != np || st.m.len() != np || st.v.len() != np {
        return TrainEnd::Failed(format!("the state has {} parameters, the adapter has {np}", st.p.len()));
    }
    if st.cursor > ex.len() {
        return TrainEnd::Failed("the position in the epoch is outside the data".to_string());
    }
    let rank = rank_of(&m.lora);
    if rank == 0 || rank != cfg.rank {
        return TrainEnd::Failed(format!("the adapter has rank {rank}, the settings say {}", cfg.rank));
    }
    m.scale = cfg.alpha / cfg.rank as f32;
    let total = cfg.total_steps(ex.len());
    let hp = AdamHp { b1: cfg.beta1, b2: cfg.beta2, eps: cfg.eps, wd: cfg.weight_decay };
    let t0 = Instant::now();
    let mut order = epoch_order(ex.len(), cfg.seed, st.epoch, cfg.plant);
    let mut order_epoch = st.epoch;
    let mut done_here = 0u64;
    loop {
        if st.step >= total {
            return TrainEnd::Done;
        }
        if cancel.load(Ordering::Relaxed) {
            return TrainEnd::Cancelled;
        }
        if let Some(mx) = max_steps {
            if done_here >= mx {
                return TrainEnd::PausedAt(st.step);
            }
        }
        if order_epoch != st.epoch {
            order = epoch_order(ex.len(), cfg.seed, st.epoch, cfg.plant);
            order_epoch = st.epoch;
        }
        let end = (st.cursor + cfg.batch_size).min(ex.len());
        let refs: Vec<&Example> = order[st.cursor..end].iter().map(|&i| &ex[i]).collect();
        if let Err(e) = load_params(&mut m.lora, &st.p) {
            return TrainEnd::Failed(e);
        }
        let out = match batch_grad(cx, m, &refs, cfg, cancel) {
            Some(o) => o,
            None => return TrainEnd::Cancelled,
        };
        if cfg.plant != 18 && !out.loss.is_finite() {
            return TrainEnd::Failed(format!("the loss is not finite at step {}", st.step + 1));
        }
        let mut g = out.grad;
        let gn = clip_global_norm(&mut g, cfg.clip_norm, cfg.plant);
        if cfg.plant != 18 && !gn.is_finite() {
            return TrainEnd::Failed(format!("the gradient is not finite at step {}", st.step + 1));
        }
        let lr = lr_at(cfg, st.step, total);
        adamw_update(cx, &mut st.p, &g, &mut st.m, &mut st.v, &hp, st.step + 1, lr, cfg.plant);
        let epoch_run = st.epoch;
        st.step += 1;
        st.cursor = if cfg.plant == 7 { 0 } else { end };
        if st.cursor >= ex.len() {
            st.epoch += 1;
            st.cursor = 0;
        }
        if let Err(e) = load_params(&mut m.lora, &st.p) {
            return TrainEnd::Failed(e);
        }
        done_here += 1;
        let rec = LogRec { step: st.step, epoch: epoch_run, loss: out.loss, grad_norm: gn, lr, tokens: out.counted, examples: out.examples, secs: t0.elapsed().as_secs_f64() };
        on_step(&rec, st);
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 5. Checkpoints
// ---------------------------------------------------------------------------------------------------------------------

const FNV0: u64 = 0xcbf2_9ce4_8422_2325;

fn fnv_bytes(mut h: u64, b: &[u8]) -> u64 {
    for x in b {
        h = (h ^ *x as u64).wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

struct ByteBuf(Vec<u8>);

impl ByteBuf {
    fn u(&mut self, x: u64) {
        self.0.extend_from_slice(&x.to_le_bytes());
    }
}

/// A hash of the settings that fix the trajectory (rank, alpha, rates, batch, epochs, seed, ...) and of the data (every token and
/// every loss position). A checkpoint of another run is refused.
fn fingerprint(cfg: &TrainCfg, ex: &[Example], n_params: usize) -> u64 {
    let mut b = ByteBuf(Vec::new());
    b.u(cfg.rank as u64);
    b.u(cfg.alpha.to_bits() as u64);
    b.u(cfg.lr.to_bits() as u64);
    b.u(cfg.min_lr_ratio.to_bits() as u64);
    b.u(cfg.warmup_steps);
    b.u(match cfg.sched {
        Sched::Constant => 0,
        Sched::Linear => 1,
        Sched::Cosine => 2,
    });
    b.u(cfg.beta1.to_bits() as u64);
    b.u(cfg.beta2.to_bits() as u64);
    b.u(cfg.eps.to_bits() as u64);
    b.u(cfg.weight_decay.to_bits() as u64);
    b.u(cfg.clip_norm.to_bits() as u64);
    b.u(cfg.batch_size as u64);
    b.u(cfg.epochs as u64);
    b.u(cfg.seed);
    b.u(n_params as u64);
    b.u(ex.len() as u64);
    for e in ex {
        b.u(e.tokens.len() as u64);
        for &t in &e.tokens {
            b.u(t as u64);
        }
        b.u(e.plan.pos.len() as u64);
        for (&p, &t) in e.plan.pos.iter().zip(&e.plan.target) {
            b.u(p as u64);
            b.u(t as u64);
        }
    }
    fnv_bytes(FNV0, &b.0)
}

const CKPT_MAGIC: &[u8; 8] = b"BLRACK02";
const CKPT_HEADER: usize = 8 + 9 * 8;

/// The bytes of a checkpoint: magic, fingerprint, step, epoch, cursor, parameter count, evaluated epochs, best epoch (0 = none), best loss and last
/// validation loss (bits of an f64, NaN = none), then p, m, v as f32 (little endian), then the parameters of the best epoch when there is one, then
/// the FNV-1a checksum of everything before it. Planted bugs: 12 `v` is saved as zeros; A70 2: the best epoch is not saved.
fn checkpoint_bytes(st: &TrainState, fp: u64, plant: u32) -> Vec<u8> {
    let n = st.p.len();
    let best = st.best.as_ref().filter(|_| !crate::lora_data::a70_plant(2));
    let mut b = Vec::with_capacity(CKPT_HEADER + 16 * n + 8);
    b.extend_from_slice(CKPT_MAGIC);
    let bits = |x: Option<f64>| x.unwrap_or(f64::NAN).to_bits();
    for x in [fp, st.step, st.epoch, st.cursor as u64, n as u64, st.evaluated, best.map_or(0, |x| x.epoch), bits(best.map(|x| x.loss)), bits(st.last_valid)] {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in &st.p {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in &st.m {
        b.extend_from_slice(&x.to_le_bytes());
    }
    for x in &st.v {
        let y = if plant == 12 { 0.0f32 } else { *x };
        b.extend_from_slice(&y.to_le_bytes());
    }
    if let Some(x) = best {
        for y in &x.p {
            b.extend_from_slice(&y.to_le_bytes());
        }
    }
    let h = fnv_bytes(FNV0, &b);
    b.extend_from_slice(&h.to_le_bytes());
    b
}

/// Writes the checkpoint to `<path>.tmp` and renames it over `path` (a crash leaves the previous checkpoint intact).
fn save_checkpoint(path: &Path, st: &TrainState, fp: u64, plant: u32) -> Result<(), String> {
    let bytes = checkpoint_bytes(st, fp, plant);
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, &bytes).map_err(|e| format!("could not write the checkpoint: {e}"))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("could not finish the checkpoint: {e}"))?;
    Ok(())
}

fn rd_u64(b: &[u8], off: usize) -> u64 {
    let mut a = [0u8; 8];
    a.copy_from_slice(&b[off..off + 8]);
    u64::from_le_bytes(a)
}

fn rd_f32s(b: &[u8], off: usize, n: usize) -> Vec<f32> {
    b[off..off + 4 * n].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

/// Reads and checks a checkpoint: magic, size, checksum, fingerprint, parameter count, cursor. Errors are plain English.
/// Planted bugs: 13 the cursor is not restored, 14 the step is not restored, 15 the epoch is not restored, 16 the checksum is not
/// checked, 17 the fingerprint is not checked.
fn parse_checkpoint(b: &[u8], fp: u64, n_params: usize, n_examples: usize, plant: u32) -> Result<TrainState, String> {
    if b.len() < CKPT_HEADER + 8 || &b[..8] != CKPT_MAGIC {
        return Err("this file is not a LoRA training checkpoint".to_string());
    }
    let n = rd_u64(b, 40) as usize;
    if n != n_params {
        return Err(format!("the checkpoint holds {n} parameters, this adapter has {n_params}"));
    }
    let best_epoch = rd_u64(b, 56);
    let per_param = if best_epoch > 0 { 16 } else { 12 };
    if b.len() != CKPT_HEADER + per_param * n + 8 {
        return Err("the checkpoint is truncated or has the wrong size".to_string());
    }
    let body = b.len() - 8;
    if plant != 16 && fnv_bytes(FNV0, &b[..body]) != rd_u64(b, body) {
        return Err("the checkpoint is corrupt (the checksum does not match)".to_string());
    }
    if plant != 17 && rd_u64(b, 8) != fp {
        return Err("the checkpoint belongs to another run (the settings or the data changed)".to_string());
    }
    let cursor = rd_u64(b, 32) as usize;
    if cursor > n_examples {
        return Err("the checkpoint position is outside the data".to_string());
    }
    let off = CKPT_HEADER;
    let num = |at: usize| Some(f64::from_bits(rd_u64(b, at))).filter(|x| !x.is_nan());
    Ok(TrainState {
        step: if plant == 14 { 0 } else { rd_u64(b, 16) },
        epoch: if plant == 15 { 0 } else { rd_u64(b, 24) },
        cursor: if plant == 13 { 0 } else { cursor },
        p: rd_f32s(b, off, n),
        m: rd_f32s(b, off + 4 * n, n),
        v: rd_f32s(b, off + 8 * n, n),
        evaluated: rd_u64(b, 48),
        last_valid: num(72),
        best: if best_epoch > 0 { num(64).map(|loss| Best { epoch: best_epoch, loss, p: rd_f32s(b, off + 12 * n, n) }) } else { None },
    })
}

fn load_checkpoint(path: &Path, fp: u64, n_params: usize, n_examples: usize, plant: u32) -> Result<TrainState, String> {
    let b = std::fs::read(path).map_err(|e| format!("could not read the checkpoint: {e}"))?;
    parse_checkpoint(&b, fp, n_params, n_examples, plant)
}

// ---------------------------------------------------------------------------------------------------------------------
// 6. Adapter export: GGUF (llama.cpp and the own engine) and Hugging Face PEFT
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
enum ExpType {
    F32,
    F16,
}

fn ggml_of(t: ExpType) -> u32 {
    match t {
        ExpType::F32 => 0,
        ExpType::F16 => 1,
    }
}

/// One tensor of an output file: name, dims in GGUF order (the first varies fastest), ggml type, raw bytes.
struct OutTensor {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    data: Vec<u8>,
}

fn enc_values(vals: &[f32], ty: ExpType) -> Result<Vec<u8>, String> {
    let mut b = Vec::with_capacity(vals.len() * if ty == ExpType::F32 { 4 } else { 2 });
    for &v in vals {
        if !v.is_finite() {
            return Err("the adapter contains values that are not finite numbers; it was not written".to_string());
        }
        match ty {
            ExpType::F32 => b.extend_from_slice(&v.to_le_bytes()),
            ExpType::F16 => {
                if v.abs() > 65000.0 {
                    return Err("a value of the adapter does not fit in F16; export it as F32".to_string());
                }
                b.extend_from_slice(&crate::native::f16::f32_to_f16(v).to_le_bytes());
            }
        }
    }
    Ok(b)
}

/// `B = bt^T`: `[out, r]` row-major from `[r, out]` row-major.
fn transpose_bt(l: &Lora) -> Vec<f32> {
    let mut b = vec![0f32; l.out * l.r];
    for k in 0..l.r {
        for o in 0..l.out {
            b[o * l.r + k] = l.bt[k * l.out + o];
        }
    }
    b
}

/// `[rows, cols]` row-major to `[cols, rows]` row-major.
fn transpose_rows(v: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut o = vec![0f32; v.len()];
    for r in 0..rows {
        for c in 0..cols {
            o[c * rows + r] = v[r * cols + c];
        }
    }
    o
}

fn check_lora_shapes(l: &Lora) -> Result<(), String> {
    if l.r == 0 || l.a.len() != l.r * l.inn || l.bt.len() != l.r * l.out {
        return Err("an adapter matrix has an inconsistent shape".to_string());
    }
    Ok(())
}

/// The tensors of the GGUF adapter: for every adapted matrix `blk.<layer>.<kind>.weight.lora_a` (dims `[in, r]`, the data of `a`) and
/// `.lora_b` (dims `[r, out]`, the data of `B = bt^T`). Planted bugs: 19 `lora_b` is written untransposed, 21 the layer number is one too high.
fn adapter_tensors(lora: &[LayerLora], ty: ExpType, lay: &ExportLayout, plant: u32) -> Result<Vec<OutTensor>, String> {
    let mut out = Vec::new();
    for (li, ll) in lora.iter().enumerate() {
        let layer_id = if plant == 21 { li + 1 } else { li };
        for (mi, lm) in ll.m.iter().enumerate() {
            let Some(l) = lm else { continue };
            if !lay.has_slot(mi) {
                return Err(format!("the adapter has a pair on the {} matrix, which this architecture fuses into another", MAT_NAMES[mi]));
            }
            check_lora_shapes(l)?;
            let base = format!("blk.{layer_id}.{}.weight", lay.gguf_kind(mi));
            let bdata = if plant == 19 { enc_values(&l.bt, ty)? } else { enc_values(&transpose_bt(l), ty)? };
            // planted A25 bug 110: the A data is written transposed (`[in, r]` instead of `[r, in]` row-major)
            let adata = if plant == 110 { enc_values(&transpose_rows(&l.a, l.r, l.inn), ty)? } else { enc_values(&l.a, ty)? };
            out.push(OutTensor { name: format!("{base}.lora_a"), dims: vec![l.inn as u64, l.r as u64], ty: ggml_of(ty), data: adata });
            out.push(OutTensor { name: format!("{base}.lora_b"), dims: vec![l.r as u64, l.out as u64], ty: ggml_of(ty), data: bdata });
        }
    }
    if out.is_empty() {
        return Err("the adapter has no matrices to write".to_string());
    }
    Ok(out)
}

/// Metadata of a GGUF file being written.
struct Kv {
    buf: Vec<u8>,
    n: u64,
}

impl Kv {
    fn new() -> Kv {
        Kv { buf: Vec::new(), n: 0 }
    }
    fn key(&mut self, k: &str, ty: u32) {
        self.n += 1;
        self.buf.extend_from_slice(&(k.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(k.as_bytes());
        self.buf.extend_from_slice(&ty.to_le_bytes());
    }
    fn str(&mut self, k: &str, v: &str) {
        self.key(k, 8);
        self.buf.extend_from_slice(&(v.len() as u64).to_le_bytes());
        self.buf.extend_from_slice(v.as_bytes());
    }
    fn u32(&mut self, k: &str, v: u32) {
        self.key(k, 4);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
    fn f32(&mut self, k: &str, v: f32) {
        self.key(k, 6);
        self.buf.extend_from_slice(&v.to_le_bytes());
    }
}

/// A GGUF v3 file in memory: header, metadata, tensor infos, then the tensor data, each start aligned to 32 bytes.
fn gguf_file_bytes(kv: &Kv, ts: &[OutTensor]) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(b"GGUF");
    b.extend_from_slice(&3u32.to_le_bytes());
    b.extend_from_slice(&(ts.len() as u64).to_le_bytes());
    b.extend_from_slice(&kv.n.to_le_bytes());
    b.extend_from_slice(&kv.buf);
    let mut off = 0u64;
    for t in ts {
        b.extend_from_slice(&(t.name.len() as u64).to_le_bytes());
        b.extend_from_slice(t.name.as_bytes());
        b.extend_from_slice(&(t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            b.extend_from_slice(&d.to_le_bytes());
        }
        b.extend_from_slice(&t.ty.to_le_bytes());
        b.extend_from_slice(&off.to_le_bytes());
        off += (t.data.len() as u64).div_ceil(32) * 32;
    }
    b.resize(b.len().div_ceil(32) * 32, 0);
    for t in ts {
        b.extend_from_slice(&t.data);
        b.resize(b.len().div_ceil(32) * 32, 0);
    }
    b
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    let tmp = std::path::PathBuf::from(tmp);
    std::fs::write(&tmp, bytes).map_err(|e| format!("could not write {}: {e}", path.display()))?;
    std::fs::rename(&tmp, path).map_err(|e| format!("could not finish {}: {e}", path.display()))
}

/// Writes the adapter as a GGUF LoRA file that `lora::load` (own engine) and llama.cpp read: `general.architecture` (the model's),
/// `general.type = adapter`, `adapter.type = lora`, `adapter.lora.alpha`, and the tensors of `adapter_tensors`. The scale applied at
/// run time is `alpha / rank`, which equals the trainer's `TModel::scale` when `alpha` is the training alpha. Refuses values that are
/// not finite and architectures the trainer does not cover (qwen2, qwen3, llama). Planted bug 20: `alpha / rank` is written as alpha.
fn export_adapter_gguf(path: &Path, arch: &str, alpha: f32, lora: &[LayerLora], ty: ExpType, plant: u32) -> Result<(), String> {
    export_adapter_gguf_with(path, &ExportLayout::for_arch(arch), alpha, lora, ty, plant)
}

/// `export_adapter_gguf` with the layout of the architecture (the fused Phi-3 names). Refuses the architectures the trainer does not cover.
fn export_adapter_gguf_with(path: &Path, lay: &ExportLayout, alpha: f32, lora: &[LayerLora], ty: ExpType, plant: u32) -> Result<(), String> {
    export_adapter_gguf_noted(path, lay, alpha, lora, ty, plant, None)
}

/// `export_adapter_gguf_with`, and the file says which epoch it holds (`buriti.lora.*` keys; other programs ignore them).
fn export_adapter_gguf_noted(path: &Path, lay: &ExportLayout, alpha: f32, lora: &[LayerLora], ty: ExpType, plant: u32, note: Option<(&product::Kept, Option<f64>)>) -> Result<(), String> {
    let arch = lay.arch.as_str();
    if !COVERED_ARCHS.contains(&arch) {
        return Err(format!("adapters are written for {} models only, not \"{arch}\"", COVERED_ARCHS.join(", ")));
    }
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err("the LoRA alpha must be a positive number".to_string());
    }
    let r = rank_of(lora);
    if r == 0 {
        return Err("the adapter has no matrices to write".to_string());
    }
    let ts = adapter_tensors(lora, ty, lay, plant)?;
    let alpha_w = if plant == 20 { alpha / r as f32 } else { alpha };
    let mut kv = Kv::new();
    kv.str("general.architecture", arch);
    kv.str("general.type", "adapter");
    kv.str("adapter.type", "lora");
    kv.f32("adapter.lora.alpha", alpha_w);
    if let Some((k, loss)) = note {
        kv.u32("buriti.lora.epochs_run", k.epochs_run as u32);
        // 0 = the last state (there were no validation examples to choose by)
        kv.u32("buriti.lora.kept_epoch", k.epoch as u32);
        if let Some(l) = loss {
            kv.f32("buriti.lora.loss_valid", l as f32);
        }
        if let Some(l) = k.loss_last {
            kv.f32("buriti.lora.loss_valid_last", l as f32);
        }
        kv.u32("buriti.lora.stopped_early", k.stopped_early as u32);
    }
    write_atomic(path, &gguf_file_bytes(&kv, &ts))
}

/// A GGUF with only the metadata and the zero-valued adapted matrices of a base model (the part of a base file that
/// `lora::inspect_against` and `lora::load` look at); for the tests.
fn write_min_base(path: &Path, arch: &str, c: &Cfg, n_layer: usize) -> Result<(), String> {
    let lay = ExportLayout::of(c, arch);
    let mut kv = Kv::new();
    kv.str("general.architecture", arch);
    kv.u32(&format!("{arch}.block_count"), n_layer as u32);
    // what the loader needs to cut a fused matrix into its parts
    kv.u32(&format!("{arch}.embedding_length"), c.d as u32);
    kv.u32(&format!("{arch}.attention.head_count"), c.nh as u32);
    kv.u32(&format!("{arch}.attention.head_count_kv"), c.nkv as u32);
    kv.u32(&format!("{arch}.attention.key_length"), c.hd as u32);
    kv.u32(&format!("{arch}.feed_forward_length"), c.ff as u32);
    let mut ts = Vec::new();
    for li in 0..n_layer {
        for mi in 0..7 {
            if !lay.has_slot(mi) {
                continue;
            }
            let (inn, out) = c.dims(mi);
            ts.push(OutTensor { name: format!("blk.{li}.{}.weight", lay.gguf_kind(mi)), dims: vec![inn as u64, out as u64], ty: 0, data: vec![0u8; inn * out * 4] });
        }
    }
    write_atomic(path, &gguf_file_bytes(&kv, &ts))
}

/// A safetensors file (all F32) from `(name, shape, values)` sorted by name.
fn safetensors_bytes(ts: &[(String, Vec<usize>, Vec<f32>)]) -> Vec<u8> {
    let mut hdr = serde_json::Map::new();
    let mut off = 0usize;
    for (name, shape, vals) in ts {
        let end = off + vals.len() * 4;
        hdr.insert(name.clone(), serde_json::json!({ "dtype": "F32", "shape": shape, "data_offsets": [off, end] }));
        off = end;
    }
    hdr.insert("__metadata__".to_string(), serde_json::json!({ "format": "pt" }));
    let mut h = serde_json::to_vec(&serde_json::Value::Object(hdr)).expect("a JSON object serializes");
    while h.len() % 8 != 0 {
        h.push(b' ');
    }
    let mut out = Vec::with_capacity(8 + h.len() + off);
    out.extend_from_slice(&(h.len() as u64).to_le_bytes());
    out.extend_from_slice(&h);
    for (_, _, vals) in ts {
        for v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

/// Reads an F32 safetensors file back: name -> (shape, values). Bounds-checked; refuses other dtypes.
fn parse_safetensors(b: &[u8]) -> Result<BTreeMap<String, (Vec<usize>, Vec<f32>)>, String> {
    if b.len() < 8 {
        return Err("the safetensors file is too short".to_string());
    }
    let hl = rd_u64(b, 0) as usize;
    let data_start = 8usize.checked_add(hl).filter(|&e| e <= b.len()).ok_or("the safetensors header goes past the end of the file")?;
    let v: serde_json::Value = serde_json::from_slice(&b[8..data_start]).map_err(|e| format!("the safetensors header is not JSON: {e}"))?;
    let obj = v.as_object().ok_or("the safetensors header is not an object")?;
    let mut out = BTreeMap::new();
    for (name, e) in obj {
        if name == "__metadata__" {
            continue;
        }
        if e.get("dtype").and_then(|x| x.as_str()) != Some("F32") {
            return Err(format!("tensor {name}: only F32 is read here"));
        }
        let shape: Vec<usize> = e.get("shape").and_then(|x| x.as_array()).ok_or("a tensor has no shape")?.iter().filter_map(|x| x.as_u64()).map(|x| x as usize).collect();
        let offs = e.get("data_offsets").and_then(|x| x.as_array()).ok_or("a tensor has no data_offsets")?;
        if offs.len() != 2 {
            return Err(format!("tensor {name}: bad data_offsets"));
        }
        let (s, t) = (offs[0].as_u64().unwrap_or(u64::MAX) as usize, offs[1].as_u64().unwrap_or(u64::MAX) as usize);
        let (s, t) = (data_start.checked_add(s), data_start.checked_add(t));
        let (Some(s), Some(t)) = (s, t) else { return Err(format!("tensor {name}: offsets overflow")) };
        if s > t || t > b.len() || (t - s) % 4 != 0 {
            return Err(format!("tensor {name}: data goes past the end of the file"));
        }
        let vals: Vec<f32> = b[s..t].chunks_exact(4).map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect();
        if vals.len() != shape.iter().product::<usize>() {
            return Err(format!("tensor {name}: the shape does not match the data"));
        }
        out.insert(name.clone(), (shape, vals));
    }
    Ok(out)
}

/// Writes the adapter in the Hugging Face PEFT layout into `dir`: `adapter_model.safetensors` (tensors
/// `base_model.model.model.layers.N.<module>.lora_A.weight` of shape `[r, in]` and `.lora_B.weight` of shape `[out, r]`) and
/// `adapter_config.json`. Not checked against the real `peft` library (no Python here); the layout follows its documented names.
/// Planted bug 22: `lora_B` is written untransposed.
fn export_peft(dir: &Path, base_model: &str, alpha: f32, lora: &[LayerLora], plant: u32) -> Result<(), String> {
    export_peft_with(dir, base_model, &ExportLayout::for_arch("llama"), alpha, lora, plant)
}

/// `export_peft` with the layout of the architecture (fused Phi-3 modules, the Gemma 3 prefix). Planted A25 bug 111: `lora_A` is written
/// transposed.
fn export_peft_with(dir: &Path, base_model: &str, lay: &ExportLayout, alpha: f32, lora: &[LayerLora], plant: u32) -> Result<(), String> {
    if !(alpha.is_finite() && alpha > 0.0) {
        return Err("the LoRA alpha must be a positive number".to_string());
    }
    let r = rank_of(lora);
    if r == 0 {
        return Err("the adapter has no matrices to write".to_string());
    }
    let mut ts: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut modules: Vec<&str> = Vec::new();
    for (li, ll) in lora.iter().enumerate() {
        for (mi, lm) in ll.m.iter().enumerate() {
            let Some(l) = lm else { continue };
            check_lora_shapes(l)?;
            for v in l.a.iter().chain(l.bt.iter()) {
                if !v.is_finite() {
                    return Err("the adapter contains values that are not finite numbers; it was not written".to_string());
                }
            }
            if !lay.has_slot(mi) {
                return Err(format!("the adapter has a pair on the {} matrix, which this architecture fuses into another", MAT_NAMES[mi]));
            }
            let base = format!("{}.{li}.{}", lay.peft_prefix, lay.peft_kind(mi));
            let bdata = if plant == 22 { l.bt.clone() } else { transpose_bt(l) };
            let adata = if plant == 111 { transpose_rows(&l.a, l.r, l.inn) } else { l.a.clone() };
            ts.push((format!("{base}.lora_A.weight"), vec![l.r, l.inn], adata));
            ts.push((format!("{base}.lora_B.weight"), vec![l.out, l.r], bdata));
            let short = lay.peft_kind(mi).rsplit('.').next().unwrap_or("");
            if !modules.contains(&short) {
                modules.push(short);
            }
        }
    }
    ts.sort_by(|a, b| a.0.cmp(&b.0));
    std::fs::create_dir_all(dir).map_err(|e| format!("could not create {}: {e}", dir.display()))?;
    write_atomic(&dir.join("adapter_model.safetensors"), &safetensors_bytes(&ts))?;
    let cfg = serde_json::json!({
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "base_model_name_or_path": base_model,
        "r": r,
        "lora_alpha": alpha,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": modules,
        "fan_in_fan_out": false,
        "inference_mode": true
    });
    let text = serde_json::to_string_pretty(&cfg).map_err(|e| format!("could not write the PEFT configuration: {e}"))?;
    write_atomic(&dir.join("adapter_config.json"), text.as_bytes())
}

/// Reads a loaded adapter (own engine layout: `a` `[r, in]`, `b` `[out, r]`) back into trainer layout, for `n_layer` layers of the
/// configuration `c`; returns the adapter and the scale the loader computed (all matrices must agree).
fn lora_from_adapter(ad: &lora_io::Adapter, c: &Cfg, n_layer: usize) -> Result<(Vec<LayerLora>, f32), String> {
    let mut scale: Option<f32> = None;
    let mut out = Vec::with_capacity(n_layer);
    let mut check_scale = |s: f32| -> Result<(), String> {
        match scale {
            None => scale = Some(s),
            Some(p) if p.to_bits() != s.to_bits() => return Err("the matrices of the adapter have different scales".to_string()),
            _ => {}
        }
        Ok(())
    };
    // `B` of the engine layout (`[out, r]` row-major) as the trainer's `bt` (`[r, out]`)
    let to_bt = |b: &[f32], r: usize, outd: usize| -> Vec<f32> {
        let mut bt = vec![0f32; r * outd];
        for o in 0..outd {
            for k in 0..r {
                bt[k * outd + o] = b[o * r + k];
            }
        }
        bt
    };
    for li in 0..n_layer {
        let mut m: [Option<Lora>; 7] = Default::default();
        for mi in 0..7 {
            if !c.has_slot(mi) {
                continue;
            }
            // the parts of the base matrix this slot adapts: one for a separate matrix, three for the fused q, k, v and two for gate, up
            let parts: &[usize] = match mi {
                M_Q if c.x.fused_qkv => &[M_Q, M_K, M_V],
                M_G if c.x.fused_gate_up => &[M_G, M_U],
                _ => std::slice::from_ref(&MAT_SLOTS[mi]),
            };
            let (inn, outd) = c.dims(mi);
            let mut loaded: Vec<&lora_io::Mat> = Vec::new();
            for &pi in parts {
                if let Some(x) = ad.mat(li, pi) {
                    loaded.push(x);
                }
            }
            if loaded.is_empty() {
                continue;
            }
            if loaded.len() != parts.len() {
                return Err(format!("layer {li} {}: the adapter changes only some of the parts of a fused matrix", KIND_GGUF[mi]));
            }
            let r = loaded[0].rank;
            let mut b_all: Vec<f32> = Vec::with_capacity(outd * r);
            let mut out_sum = 0usize;
            for (j, x) in loaded.iter().enumerate() {
                let (pin, pout) = c.mat_dims(parts[j]);
                if x.in_dim != pin || x.out_dim != pout || x.rank != r {
                    return Err(format!("layer {li} {}: the adapter shape does not match the model", KIND_GGUF[mi]));
                }
                // the parts of one fused pair share A (the loader copies it); different A means this is not a fused pair
                if j > 0 && !bits_equal(&x.a, &loaded[0].a) {
                    return Err(format!("layer {li} {}: the parts of a fused matrix do not share their A matrix", KIND_GGUF[mi]));
                }
                check_scale(x.scale)?;
                b_all.extend_from_slice(&x.b);
                out_sum += pout;
            }
            if out_sum != outd {
                return Err(format!("layer {li} {}: the adapter shape does not match the model", KIND_GGUF[mi]));
            }
            m[mi] = Some(Lora { r, inn, out: outd, a: loaded[0].a.clone(), bt: to_bt(&b_all, r, outd) });
        }
        out.push(LayerLora { m });
    }
    let s = scale.ok_or("the adapter has no matrices")?;
    Ok((out, s))
}

// ---------------------------------------------------------------------------------------------------------------------
// 8. The product interface (A24-LORAP1): what the server (`lora_job.rs`, `lora_train_api.rs`) asks of the trainer
// ---------------------------------------------------------------------------------------------------------------------

/// The trainer as the rest of the program sees it: plain types, no private item of this file leaks. Dense GGUF files of the
/// architectures in `SUPPORTED` only (the export refuses the others); everything runs on the CPU, on its own thread (the caller's), and never touches
/// the engine that serves the chat: the model is opened from the file by `run`, `inspect` and `compare`.
pub(crate) mod product {
    use super::*;
    use crate::engine::ChatMsg;

    /// The architectures the trainer covers (the dense text models; Mistral v0.3 is stored as `llama`). Mixture-of-experts and hybrid
    /// models (Qwen3.5, LFM, gpt-oss, the MoE families) are refused.
    pub const SUPPORTED: [&str; 7] = ["llama", "qwen2", "qwen3", "gemma3", "phi3", "granite", "smollm3"];

    /// What the interface and the CLI say the trainer covers (English; the interface texts carry their own).
    pub const COVERED_TEXT: &str = "dense Llama, Mistral, Qwen2, Qwen3, Gemma 3, Phi-3, Phi-4-mini, Granite 4.2 and SmolLM3 files";

    /// The most steps between two checkpoints.
    pub const CKPT_EVERY_MAX: u64 = 10;
    /// The checkpoint is also written when this many seconds have passed.
    pub const CKPT_SECS: f64 = 120.0;

    /// Does the trainer cover this model file? `Ok(arch)`, or `Err(why_key)` (an interface key) saying why not. Reads the header only.
    pub fn supports(path: &Path) -> Result<String, &'static str> {
        let name = path.file_name().map(|n| n.to_string_lossy().to_lowercase()).unwrap_or_default();
        if name.contains("-of-0") {
            return Err("lora_why_split");
        }
        let g = Gguf::open_header(path).map_err(|_| "lora_why_unreadable")?;
        let arch = arch_of(&g);
        if !SUPPORTED.contains(&arch.as_str()) {
            return Err("lora_why_arch");
        }
        let has_attn = g.tensors.contains_key("blk.0.attn_q.weight") || (arch == "phi3" && g.tensors.contains_key("blk.0.attn_qkv.weight"));
        let has_ffn = g.tensors.contains_key("blk.0.ffn_gate.weight") || (arch == "phi3" && g.tensors.contains_key("blk.0.ffn_up.weight"));
        if !has_attn || !has_ffn || g.tensors.contains_key("blk.0.ffn_gate_exps.weight") || g.tensors.contains_key("blk.0.ffn_up_exps.weight") {
            return Err("lora_why_arch");
        }
        Ok(arch)
    }

    /// The tokens that open and close an assistant turn of the model's chat format (ChatML for Qwen and SmolLM3, the Llama 3 headers,
    /// (Granite 4.2 dense is ChatML too), and for Gemma 3, Phi-3 and Mistral the opening as the model's own template renders it after a user message: the
    /// generation prompt from the last role token on, so a newline that one template has and another does not is never guessed).
    /// Written from the chat templates of these families; no real file of them was run.
    pub(super) fn turn_markers(g: &Gguf, tok: &crate::native::tokenizer::Tokenizer) -> Result<TurnMarkers, String> {
        let miss = |t: &str| format!("the model has no {t} token: its chat format is not covered by the trainer");
        let arch = arch_of(g);
        let from_template = |anchor: &str, end: &str| -> Result<TurnMarkers, String> {
            let a = tok.lookup_text(anchor).ok_or_else(|| miss(anchor))?;
            let e = tok.lookup_text(end).ok_or_else(|| miss(end))?;
            let gp = tok.chat_prompt(&[ChatMsg { role: "user".to_string(), content: "hi".to_string() }]);
            let at = gp.iter().rposition(|&t| t == a).ok_or_else(|| format!("the chat template of this model does not end with {anchor}: its chat format is not covered by the trainer"))?;
            Ok(TurnMarkers { start: gp[at..].to_vec(), end: vec![e] })
        };
        match arch.as_str() {
            "gemma3" => return from_template("<start_of_turn>", "<end_of_turn>"),
            "phi3" => return from_template("<|assistant|>", "<|end|>"),
            "llama" if tok.lookup_text("<|start_header_id|>").is_none() && tok.lookup_text("[/INST]").is_some() => return from_template("[/INST]", "</s>"),
            _ => {}
        }
        if arch == "llama" {
            let mut start = vec![tok.lookup_text("<|start_header_id|>").ok_or_else(|| miss("<|start_header_id|>"))?];
            start.extend(tok.encode_plain("assistant"));
            start.push(tok.lookup_text("<|end_header_id|>").ok_or_else(|| miss("<|end_header_id|>"))?);
            start.extend(tok.encode_plain("\n\n"));
            Ok(TurnMarkers { start, end: vec![tok.lookup_text("<|eot_id|>").ok_or_else(|| miss("<|eot_id|>"))?] })
        } else {
            let mut start = vec![tok.lookup_text("<|im_start|>").ok_or_else(|| miss("<|im_start|>"))?];
            start.extend(tok.encode_plain("assistant\n"));
            Ok(TurnMarkers { start, end: vec![tok.lookup_text("<|im_end|>").ok_or_else(|| miss("<|im_end|>"))?] })
        }
    }

    /// Refuses a context longer than the one the model's short RoPE factors cover (Phi-3.5, Phi-4-mini switch to a `long` set above the
    /// original context, which the trainer does not build).
    fn ctx_check(c: &Cfg, ctx: usize) -> Result<(), String> {
        if c.x.ctx_limit > 0 && ctx > c.x.ctx_limit {
            return Err(crate::errcode::coded("err_lora_ctx_rope", &[&c.x.ctx_limit.to_string()], format!("This model changes its position encoding above {} tokens, which the trainer does not cover: use a context of {} or less.", c.x.ctx_limit, c.x.ctx_limit)));
        }
        Ok(())
    }

    /// The settings of one run (the screen's "advanced" box and the three modes fill them).
    #[derive(Clone, Debug, PartialEq)]
    pub struct Params {
        pub rank: usize,
        pub alpha: f32,
        pub lr: f32,
        pub epochs: usize,
        pub ctx: usize,
        pub batch: usize,
        pub seed: u64,
        /// stop after this many epochs in a row without a lower validation loss (0 = always run every epoch); means nothing without validation examples
        pub early_stop: usize,
    }

    /// The patience used when the person does not choose one. The validation set is a tenth of the data, often a handful of examples, so its loss
    /// jumps: one or two epochs without a gain are ordinary, three in a row are not. It can only end a run of five epochs or more (the best is epoch
    /// 1 at the earliest), so the three modes of the screen (1, 2 and 3 epochs) always run to their end.
    pub const EARLY_STOP: usize = 3;
    /// The largest patience accepted (the largest number of epochs).
    pub const EARLY_STOP_MAX: usize = 20;

    /// What `inspect` found out about a model and a data set (the data tokenized with the model's own template).
    #[derive(Clone, Debug)]
    pub struct Inspect {
        pub arch: String,
        pub n_layer: usize,
        pub vocab: usize,
        pub d: usize,
        /// parameters of the layers (the seven adapted matrices' families) and of the output head
        pub layer_params: u64,
        pub head_params: u64,
        pub file_bytes: u64,
        pub examples: usize,
        /// examples that count nothing (no assistant answer inside the context)
        pub skipped: usize,
        /// examples longer than the context (cut)
        pub cut: usize,
        pub tokens: u64,
        pub counted: u64,
        /// (context, peak GiB without checkpointing the layers, peak GiB with it) for a ladder of contexts
        pub mem: Vec<(usize, f64, f64)>,
        pub threads: usize,
    }

    /// The chat messages of an example. An ordinary one is its messages as they are; a function-calling one (a44) is written by the planner
    /// of the chat route for the tool family of THIS model (`lora_tools::render_example`), so the model learns what the engine reads back.
    fn to_msgs(sup: &crate::tools::ToolSupport, e: &crate::lora_data::Example) -> Result<Vec<ChatMsg>, String> {
        crate::lora_tools::render_example(sup, e)
    }

    /// The contexts the memory plan is computed for (the asked one first).
    pub fn ctx_ladder(ctx: usize) -> Vec<usize> {
        let mut v = vec![ctx];
        for c in [1024usize, 768, 512, 384, 256, 192, 128, 96, 64] {
            if c < ctx {
                v.push(c);
            }
        }
        v
    }

    /// Opens the model file, tokenizes (at most `sample` examples, spread evenly) with its own chat template, applies the assistant-only
    /// mask and computes the numbers of the estimate. No weight is read besides the header and the tokenizer.
    pub fn inspect(path: &Path, data: &[crate::lora_data::Example], p: &Params, sample: usize) -> Result<Inspect, String> {
        let arch = supports(path).map_err(|k| crate::errcode::coded("err_lora_arch", &[k], format!("This model cannot be trained here ({k}): only {} are covered.", COVERED_TEXT)))?;
        let g = Gguf::open(path)?;
        let (c, n_layer, vocab) = real_cfg(&g)?;
        ctx_check(&c, p.ctx)?;
        let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g)?;
        let mk = turn_markers(&g, &tok)?;
        let sup = tok.tool_support();
        let step = (data.len() / sample.max(1)).max(1);
        let picked: Vec<&crate::lora_data::Example> = data.iter().step_by(step).take(sample).collect();
        let (mut tokens, mut counted, mut skipped, mut cut) = (0u64, 0u64, 0usize, 0usize);
        for e in &picked {
            let ids = tok.chat_prompt(&to_msgs(&sup, e)?);
            if p.ctx > 0 && ids.len() > p.ctx {
                cut += 1;
            }
            match make_example(&ids, &mk, p.ctx, vocab, 0)? {
                Some(ex) => {
                    tokens += ex.tokens.len() as u64;
                    counted += ex.counted as u64;
                }
                None => skipped += 1,
            }
        }
        // scale the sample up to the whole set
        let k = data.len() as f64 / picked.len().max(1) as f64;
        let up = |x: u64| (x as f64 * k).round() as u64;
        let file_bytes = crate::fit::weights_bytes_of(path);
        let threads = rayon::current_num_threads();
        let mem = ctx_ladder(p.ctx).into_iter().map(|t| {
            let (_, no, ck) = memory_plan(&c, n_layer, vocab, t, p.rank, file_bytes as usize, threads);
            (t, no, ck)
        }).collect();
        let layer_params = n_layer as u64 * (2 * c.d * c.qd() + 2 * c.d * c.kvd() + 3 * c.d * c.ff) as u64;
        Ok(Inspect {
            arch,
            n_layer,
            vocab,
            d: c.d,
            layer_params,
            head_params: vocab as u64 * c.d as u64,
            file_bytes,
            examples: data.len(),
            skipped: (skipped as f64 * k).round() as usize,
            cut: (cut as f64 * k).round() as usize,
            tokens: up(tokens),
            counted: up(counted),
            mem,
            threads,
        })
    }

    /// Everything one run needs. The data is the text of the conversations; the tokens are made here, the same way every time, so
    /// a resumed run builds the very same examples (the checkpoint carries a fingerprint of them).
    #[derive(Clone, Debug)]
    pub struct RunSpec {
        pub model_path: std::path::PathBuf,
        pub train: Vec<crate::lora_data::Example>,
        pub valid: Vec<crate::lora_data::Example>,
        pub params: Params,
        /// the checkpoint file: read when it exists (resume), written every few steps
        pub ckpt_path: std::path::PathBuf,
        pub ckpt_every: u64,
        /// recompute each layer in the backward (less memory, about a third more time)
        pub ckpt_layers: bool,
        /// the folder where `adapter.gguf` is written when the run is done
        pub out_dir: std::path::PathBuf,
    }

    /// A progress report (after every step, and once more when a checkpoint or a validation loss is made).
    #[derive(Clone, Debug, Default)]
    pub struct Update {
        pub phase: &'static str,
        pub step: u64,
        pub steps: u64,
        /// 1-based epoch of the step
        pub epoch: u64,
        pub epochs: u64,
        pub loss_train: Option<f64>,
        pub loss_valid: Option<f64>,
        pub tokens_per_s: f64,
        pub eta_s: Option<u64>,
        pub checkpoint: bool,
        /// `loss_valid` was computed just now (not carried over from an earlier epoch)
        pub valid_fresh: bool,
        /// the epoch with the lowest validation loss so far (1-based, 0 = none yet): the one that would be exported now
        pub best_epoch: u64,
        pub best_loss: Option<f64>,
    }

    /// Which state of a finished run is in the adapter file.
    #[derive(Clone, Debug, Default, PartialEq)]
    pub struct Kept {
        /// 1-based epoch whose parameters were exported; 0 = the last state (no validation examples to choose by)
        pub epoch: u64,
        /// epochs that were really run (fewer than asked after an early stop)
        pub epochs_run: u64,
        /// the validation loss of the last epoch run (compare it with the `loss_valid` of the kept one)
        pub loss_last: Option<f64>,
        pub stopped_early: bool,
    }

    #[derive(Clone, Debug)]
    pub enum RunEnd {
        /// the training is over and the adapter written to `out_dir/adapter.gguf`; `loss_valid` is the one of the exported epoch
        Done { steps: u64, loss_train: Option<f64>, loss_valid: Option<f64>, examples: usize, kept: Kept },
        /// the cancel flag was seen; a checkpoint at `step` was written
        Interrupted { step: u64 },
    }

    fn train_cfg(p: &Params, c_d: usize, n_ex: usize, ckpt_layers: bool) -> TrainCfg {
        let mut cfg = TrainCfg::basic(p.rank, p.alpha, HeadCfg::standard(c_d));
        cfg.lr = p.lr;
        cfg.batch_size = p.batch.max(1);
        cfg.epochs = p.epochs.max(1);
        cfg.seed = p.seed;
        cfg.ckpt_layers = ckpt_layers;
        let total = cfg.total_steps(n_ex);
        cfg.warmup_steps = (total / 10).clamp(1, 30);
        cfg
    }

    /// Trains (or resumes) and writes the adapter. Blocking: call it on a thread of its own. `cancel` is checked between examples; when
    /// it is set the state after the last finished step is written to the checkpoint and `Interrupted` is returned.
    pub fn run(spec: &RunSpec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        let p = &spec.params;
        let arch = supports(&spec.model_path).map_err(|k| crate::errcode::coded("err_lora_arch", &[k], format!("This model cannot be trained here ({k}): only {} are covered.", COVERED_TEXT)))?;
        let mut up = Update { phase: "loading", epochs: p.epochs as u64, ..Default::default() };
        on(&up);
        let g = Gguf::open(&spec.model_path)?;
        let (c, _n_layer, vocab) = real_cfg(&g)?;
        ctx_check(&c, p.ctx)?;
        let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g)?;
        let mk = turn_markers(&g, &tok)?;
        let sup = tok.tool_support();
        let render = |xs: &[crate::lora_data::Example]| -> Result<Vec<Vec<u32>>, String> { xs.iter().map(|e| Ok(tok.chat_prompt(&to_msgs(&sup, e)?))).collect() };
        let (ex, _) = make_examples(&render(&spec.train)?, &mk, p.ctx, vocab)?;
        let (vex, _) = make_examples(&render(&spec.valid)?, &mk, p.ctx, vocab)?;
        if ex.is_empty() {
            return Err(crate::errcode::coded("err_lora_no_answers", &[], "None of the examples has an answer that fits in the context. Raise the context or check the data."));
        }
        let cfg = train_cfg(p, c.d, ex.len(), spec.ckpt_layers);
        let cx = Cx { par: true };
        let mut m = tmodel_from_gguf(&g, p.rank, p.alpha, p.seed)?;
        let np = param_count(&m.lora);
        // the validation examples choose what is exported, so a checkpoint of a run with other ones is another run
        let fp = fingerprint(&cfg, &ex, np) ^ fingerprint(&cfg, &vex, np).rotate_left(1);
        let total = cfg.total_steps(ex.len());
        let spe = cfg.steps_per_epoch(ex.len()).max(1);
        let mut st = if spec.ckpt_path.is_file() && !crate::lora_data::plant(38) { load_checkpoint(&spec.ckpt_path, fp, np, ex.len(), 0)? } else { TrainState::fresh(flatten_params(&m.lora)) };
        let avg_len = (ex.iter().map(|e| e.tokens.len()).sum::<usize>() as f64 / ex.len() as f64).max(1.0);
        let t0 = Instant::now();
        let step0 = st.step;
        let mut last_loss: Option<f64> = None;
        let validating = !vex.is_empty() && !crate::lora_data::plant(40);
        let patience = p.early_stop as u64;
        let every = spec.ckpt_every.clamp(1, CKPT_EVERY_MAX);
        up.phase = "training";
        up.steps = total;
        up.step = st.step;
        // a pause can fall exactly on an epoch end, before its validation: it is done first, or that epoch could never be the kept one
        if validating && st.cursor == 0 && st.epoch > st.evaluated && !crate::lora_data::a70_plant(5) {
            validate_epoch(cx, &mut m, &vex, &cfg, &mut st)?;
            save_checkpoint(&spec.ckpt_path, &st, fp, 0)?;
            up.epoch = st.epoch;
            up.valid_fresh = true;
        }
        up.loss_valid = st.last_valid;
        (up.best_epoch, up.best_loss) = best_of(&st);
        on(&up);
        up.valid_fresh = false;
        let mut stopped_early = false;
        loop {
            if st.step >= total {
                break;
            }
            if stop_early(&st.best, st.epoch, patience) {
                stopped_early = true;
                break;
            }
            let secs = t0.elapsed().as_secs_f64();
            let done_here = st.step - step0;
            let per_step = if done_here > 0 { secs / done_here as f64 } else { 0.0 };
            let to_epoch_end = spe - (st.step % spe);
            let by_time = if per_step > 0.0 { ((CKPT_SECS / per_step).floor() as u64).clamp(1, every) } else { 1 };
            let chunk = by_time.min(to_epoch_end).min(total - st.step).max(1);
            let end = {
                let mut cb = |rec: &LogRec, s: &TrainState| {
                    last_loss = Some(rec.loss);
                    let secs = t0.elapsed().as_secs_f64();
                    let n = (s.step - step0).max(1) as f64;
                    let per = secs / n;
                    let pos_per_step = cfg.batch_size as f64 * avg_len;
                    let (best_epoch, best_loss) = best_of(s);
                    on(&Update {
                        phase: "training",
                        step: s.step,
                        steps: total,
                        epoch: rec.epoch + 1,
                        epochs: p.epochs as u64,
                        loss_train: Some(rec.loss),
                        loss_valid: None,
                        tokens_per_s: if per > 0.0 { pos_per_step / per } else { 0.0 },
                        eta_s: Some((per * (total - s.step) as f64).round() as u64),
                        checkpoint: false,
                        valid_fresh: false,
                        best_epoch,
                        best_loss,
                    });
                };
                train(cx, &mut m, &ex, &cfg, &mut st, cancel, Some(chunk), &mut cb)
            };
            match end {
                TrainEnd::Failed(e) => return Err(e),
                TrainEnd::Cancelled => {
                    save_checkpoint(&spec.ckpt_path, &st, fp, 0)?;
                    return Ok(RunEnd::Interrupted { step: st.step });
                }
                TrainEnd::Done | TrainEnd::PausedAt(_) => {}
            }
            let epoch_end = st.step % spe == 0;
            let mut valid_fresh = false;
            if epoch_end && validating {
                validate_epoch(cx, &mut m, &vex, &cfg, &mut st)?;
                valid_fresh = true;
            }
            let (best_epoch, best_loss) = best_of(&st);
            // the chunk is the checkpoint interval (at most `every` steps, about `CKPT_SECS` seconds, never across an epoch end); the
            // last state is written too, so a failed export can be retried from the checkpoint
            save_checkpoint(&spec.ckpt_path, &st, fp, 0)?;
            let secs = t0.elapsed().as_secs_f64();
            let per = if st.step > step0 { secs / (st.step - step0) as f64 } else { 0.0 };
            on(&Update {
                phase: "training",
                step: st.step,
                steps: total,
                epoch: (st.step.saturating_sub(1) / spe + 1).min(p.epochs as u64),
                epochs: p.epochs as u64,
                loss_train: last_loss,
                loss_valid: st.last_valid,
                tokens_per_s: if per > 0.0 { cfg.batch_size as f64 * avg_len / per } else { 0.0 },
                eta_s: Some((per * (total - st.step) as f64).round() as u64),
                checkpoint: true,
                valid_fresh,
                best_epoch,
                best_loss,
            });
        }
        up.phase = "saving";
        up.step = st.step;
        up.epoch = st.epoch;
        up.loss_valid = st.last_valid;
        (up.best_epoch, up.best_loss) = best_of(&st);
        on(&up);
        let mut kept = Kept { epoch: 0, epochs_run: st.epoch, loss_last: st.last_valid, stopped_early };
        let mut loss_valid = st.last_valid;
        // planted bug A70 1: the last state is exported while the report still names the best epoch
        match &st.best {
            Some(b) => {
                kept.epoch = b.epoch;
                loss_valid = Some(b.loss);
                load_params(&mut m.lora, if crate::lora_data::a70_plant(1) { &st.p } else { &b.p })?;
            }
            None => load_params(&mut m.lora, &st.p)?,
        }
        std::fs::create_dir_all(&spec.out_dir).map_err(|e| format!("could not create {}: {e}", spec.out_dir.display()))?;
        export_adapter_gguf_noted(&spec.out_dir.join(if crate::lora_data::plant(39) { "adapter.bin" } else { "adapter.gguf" }), &ExportLayout::of(&c, &arch), p.alpha, &m.lora, ExpType::F32, 0, Some((&kept, loss_valid)))?;
        Ok(RunEnd::Done { steps: st.step, loss_train: last_loss, loss_valid, examples: ex.len(), kept })
    }

    /// The loss of an adapter file on `data`, by the trainer's own forward: the test of "which epoch is in the file".
    #[cfg(test)]
    pub(super) fn loss_of_adapter(base: &Path, adapter: &Path, data: &[crate::lora_data::Example], p: &Params) -> Result<f64, String> {
        let g = Gguf::open(base)?;
        let (c, n_layer, vocab) = real_cfg(&g)?;
        let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g)?;
        let mk = turn_markers(&g, &tok)?;
        let sup = tok.tool_support();
        let chats = data.iter().map(|e| Ok(tok.chat_prompt(&to_msgs(&sup, e)?))).collect::<Result<Vec<Vec<u32>>, String>>()?;
        let (ex, _) = make_examples(&chats, &mk, p.ctx, vocab)?;
        let mut m = tmodel_from_gguf(&g, p.rank, p.alpha, p.seed)?;
        let ad = lora_io::load(adapter, &g, 1.0)?;
        let (layers, scale) = lora_from_adapter(&ad, &c, n_layer)?;
        m.lora = layers;
        m.scale = scale;
        Ok(eval_loss(Cx { par: true }, &m, &ex, &HeadCfg::standard(c.d)))
    }

    fn best_of(st: &TrainState) -> (u64, Option<f64>) {
        st.best.as_ref().map_or((0, None), |b| (b.epoch, Some(b.loss)))
    }

    /// The validation loss of the epoch that has just ended, written into the state (with the parameters, when it is the lowest so far).
    fn validate_epoch(cx: Cx, m: &mut TModel, vex: &[Example], cfg: &TrainCfg, st: &mut TrainState) -> Result<(), String> {
        load_params(&mut m.lora, &st.p)?;
        let loss = eval_loss(cx, m, vex, &cfg.head);
        st.evaluated = st.epoch;
        st.last_valid = Some(loss).filter(|l| l.is_finite());
        note_valid(&mut st.best, st.epoch, loss, &st.p);
        Ok(())
    }

    /// The adapter in the Hugging Face PEFT layout, as a zip of its two files (`adapter_model.safetensors`, `adapter_config.json`).
    /// `base` is the model file the adapter was trained on (its shapes are needed to read the adapter back).
    pub fn export_peft_zip(adapter: &Path, base: &Path) -> Result<Vec<u8>, String> {
        use std::io::Write;
        let g = Gguf::open(base)?;
        let (c, n_layer, _) = real_cfg(&g)?;
        let ad = lora_io::load(adapter, &g, 1.0)?;
        let (layers, scale) = lora_from_adapter(&ad, &c, n_layer)?;
        let alpha = scale * rank_of(&layers) as f32;
        let mut id = [0u8; 8];
        let _ = getrandom::fill(&mut id);
        let dir = std::env::temp_dir().join(format!("buriti-peft-{}-{}", std::process::id(), u64::from_le_bytes(id)));
        let name = base.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "base-model".to_string());
        let res = (|| -> Result<Vec<u8>, String> {
            export_peft_with(&dir, &name, &ExportLayout::of(&c, &arch_of(&g)), alpha, &layers, 0)?;
            let mut z = zip::ZipWriter::new(std::io::Cursor::new(Vec::new()));
            for f in ["adapter_config.json", "adapter_model.safetensors"] {
                let bytes = std::fs::read(dir.join(f)).map_err(|e| format!("could not read {f}: {e}"))?;
                z.start_file(f, zip::write::SimpleFileOptions::default()).map_err(|e| e.to_string())?;
                z.write_all(&bytes).map_err(|e| e.to_string())?;
            }
            Ok(z.finish().map_err(|e| e.to_string())?.into_inner())
        })();
        let _ = std::fs::remove_dir_all(&dir);
        res
    }

    fn argmax_of(v: &[f32]) -> usize {
        let mut b = 0usize;
        for (i, x) in v.iter().enumerate() {
            if *x > v[b] {
                b = i;
            }
        }
        b
    }

    /// Greedy answer of `me` to the chat prompt `prompt` (at most `n` new tokens, stops at `end` or when `cancel` is set).
    fn greedy_text(me: &crate::native::model::Model, tok: &crate::native::tokenizer::Tokenizer, prompt: &[u32], end: u32, n: usize, cancel: &AtomicBool) -> String {
        let mut s = me.new_session(prompt.len() + n + 8);
        for (i, &t) in prompt.iter().enumerate() {
            me.forward(&mut s, t, i, i + 1 == prompt.len());
        }
        let mut bytes: Vec<u8> = Vec::new();
        let mut pos = prompt.len();
        for _ in 0..n {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let next = argmax_of(&s.logits) as u32;
            if next == end {
                break;
            }
            bytes.extend(tok.token_bytes(next));
            me.forward(&mut s, next, pos, true);
            pos += 1;
        }
        String::from_utf8_lossy(&bytes).trim().to_string()
    }

    /// What `buriti lora toolcheck` found: the tool family of the model and one score per held-out example.
    pub struct ToolCheck {
        pub family: String,
        pub scores: Vec<crate::lora_tools::CallScore>,
    }

    /// Function-calling check (a44): for each example of `data` whose first assistant turn calls a function, writes the prompt with the planner of
    /// the chat route for the tool family of the model, generates greedily (at most `max_new` tokens; with `adapter` the LoRA is attached) and scores the
    /// text with the parser of the engine. `family` (optional) must equal the family the file's template gives; it is a check, not a switch.
    /// One example at a time, in this thread. Written from the code of `compare`; not run on a real file by its author.
    pub fn toolcheck(base: &Path, adapter: Option<&Path>, data: &[crate::lora_data::Example], family: Option<&str>, max_new: usize, cancel: &AtomicBool) -> Result<ToolCheck, String> {
        supports(base).map_err(|k| crate::errcode::coded("err_lora_arch", &[k], format!("This model cannot be used here ({k}).")))?;
        let g = Gguf::open(base)?;
        let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g)?;
        let mk = turn_markers(&g, &tok)?;
        let end = *mk.end.last().ok_or("no end-of-turn token")?;
        drop(g);
        let sup = tok.tool_support();
        let fam = crate::lora_tools::family_name(&sup);
        if matches!(sup, crate::tools::ToolSupport::No(_)) {
            return Err(crate::errcode::coded("err_lora_tools_family", &[], "This model's chat format has no function calling in Buriti, so it cannot be checked with function-calling examples."));
        }
        if let Some(w) = family {
            if !w.trim().eq_ignore_ascii_case(&fam) {
                return Err(crate::errcode::coded("err_lora_toolcheck_family", &[w, fam.as_str()], format!("The tool family of this model is \"{fam}\", not \"{w}\".")));
            }
        }
        let mut model = crate::native::model::Model::load_with(base, false)?;
        if let Some(a) = adapter {
            let skipped = model.attach_lora(&[(a.to_path_buf(), 1.0)]);
            if let Some((_, why)) = skipped.first() {
                return Err(why.clone());
            }
        }
        let mut scores = Vec::new();
        for ex in data {
            if cancel.load(Ordering::Relaxed) {
                break;
            }
            let Some(case) = crate::lora_tools::case_of(ex) else { continue };
            let plan = case.plan(&sup)?;
            let ids = tok.chat_prompt(&plan.messages);
            let text = greedy_text(&model, &tok, &ids, end, max_new, cancel);
            scores.push(crate::lora_tools::score_call(&case.tools, &case.gold, crate::lora_tools::cut_at_stop(&text), &plan.fmt));
        }
        Ok(ToolCheck { family: fam, scores })
    }

    /// The same question to the base model and to the base model with the adapter, greedy, short, one after the other (the base is
    /// freed before the adapted copy is loaded). Returns `(base answer, adapted answer)`.
    pub fn compare(base: &Path, adapter: &Path, prompt: &str, max_new: usize, cancel: &AtomicBool) -> Result<(String, String), String> {
        supports(base).map_err(|k| crate::errcode::coded("err_lora_arch", &[k], format!("This model cannot be used here ({k}).")))?;
        let g = Gguf::open(base)?;
        let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g)?;
        let mk = turn_markers(&g, &tok)?;
        let end = *mk.end.last().ok_or("no end-of-turn token")?;
        drop(g);
        let ids = tok.chat_prompt(&[ChatMsg { role: "user".into(), content: prompt.to_string() }]);
        let plain = crate::native::model::Model::load_with(base, false)?;
        let a = greedy_text(&plain, &tok, &ids, end, max_new, cancel);
        drop(plain);
        let mut with = crate::native::model::Model::load_with(base, false)?;
        let skipped = with.attach_lora(&[(adapter.to_path_buf(), 1.0)]);
        if let Some((_, why)) = skipped.first() {
            return Err(why.clone());
        }
        let b = greedy_text(&with, &tok, &ids, end, max_new, cancel);
        Ok((a, b))
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Tests (test builds only: nothing below is part of the program)
// ---------------------------------------------------------------------------------------------------------------------
#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::model::lora_tests as lt;

// ---------------------------------------------------------------------------------------------------------------------
// 7. Fixtures of the tests
// ---------------------------------------------------------------------------------------------------------------------

fn plant_a21() -> u32 {
    std::env::var("BURITI_PLANT_A21_LORATRAIN").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}

fn toy_cfg() -> Cfg {
    tiny(true, false, false)
}

/// Eight chats in the token vocabulary of `TOK` (30 = turn opener, 31 = assistant role, 33 = user role, 32 = end of turn, 34 =
/// newline), counted tokens 7, 4, 3, 4, 3, 5, 5, 6 = 37 in all.
fn toy_chats() -> Vec<Vec<u32>> {
    vec![
        TOK.to_vec(),
        vec![30, 33, 15, 16, 32, 34, 30, 31, 17, 18, 19, 32, 34, 30, 31],
        vec![30, 33, 20, 32, 34, 30, 31, 21, 22, 32, 34],
        vec![30, 31, 8, 9, 10, 32],
        vec![30, 33, 25, 26, 27, 32, 34, 30, 31, 28, 29, 32, 34, 30, 31],
        vec![30, 33, 10, 32, 34, 30, 31, 11, 12, 13, 14, 32],
        vec![30, 31, 5, 6, 32, 34, 30, 31, 7, 32],
        vec![30, 33, 1, 2, 3, 4, 32, 34, 30, 31, 9, 8, 7, 6, 5, 32, 34],
    ]
}

const TOY_COUNTED: [usize; 8] = [7, 4, 3, 4, 3, 5, 5, 6];

fn toy_examples(plant: u32) -> Vec<Example> {
    let mk = chatml_markers();
    toy_chats().iter().filter_map(|s| make_example(s, &mk, 64, 40, plant).expect("the toy tokens are inside the vocabulary")).collect()
}

/// A 2-layer model with a fresh adapter (B zero) of rank `r`.
fn toy_model(seed: u64, r: usize, alpha: f32) -> TModel<'static> {
    let c = toy_cfg();
    let mut m = tmodel_from_tiny(tiny_model(&c, 2, 40, r, 0xA21_0001));
    let l = init_lora(&m.c, 2, r, seed);
    m.lora = l;
    m.scale = alpha / r as f32;
    m
}

fn toy_train_cfg(plant: u32) -> TrainCfg {
    TrainCfg { rank: 4, alpha: 8.0, lr: 0.03, min_lr_ratio: 0.1, warmup_steps: 2, sched: Sched::Cosine, beta1: 0.9, beta2: 0.999, eps: 1e-8, weight_decay: 0.01, clip_norm: 1.0, batch_size: 2, epochs: 4, seed: 0xA21, ckpt_layers: false, head: head_cfg_model(), plant }
}

fn f32_bits_eq(a: &[f32], b: &[f32]) -> bool {
    bits_equal(a, b)
}

fn rec_eq(a: &LogRec, b: &LogRec) -> bool {
    a.step == b.step && a.epoch == b.epoch && a.loss.to_bits() == b.loss.to_bits() && a.grad_norm.to_bits() == b.grad_norm.to_bits() && a.lr.to_bits() == b.lr.to_bits() && a.tokens == b.tokens && a.examples == b.examples
}

fn state_eq(a: &TrainState, b: &TrainState) -> bool {
    let best = match (&a.best, &b.best) {
        (None, None) => true,
        (Some(x), Some(y)) => x.epoch == y.epoch && x.loss.to_bits() == y.loss.to_bits() && f32_bits_eq(&x.p, &y.p),
        _ => false,
    };
    a.step == b.step && a.epoch == b.epoch && a.cursor == b.cursor && f32_bits_eq(&a.p, &b.p) && f32_bits_eq(&a.m, &b.m) && f32_bits_eq(&a.v, &b.v) && best && a.evaluated == b.evaluated && a.last_valid.map(f64::to_bits) == b.last_valid.map(f64::to_bits)
}

fn max_abs_logits(a: &[Vec<f32>], b: &[Vec<f32>]) -> f32 {
    a.iter().zip(b).flat_map(|(x, y)| x.iter().zip(y).map(|(p, q)| (p - q).abs())).fold(0.0, f32::max)
}

// ---------------------------------------------------------------------------------------------------------------------
// 8. The checks (each takes the planted-bug number, 0 = none, and returns a text or an error)
// ---------------------------------------------------------------------------------------------------------------------

/// (b) AdamW against a hand-computed first step and against an f64 reference over two steps. Planted: 1, 2, 3.
fn chk_adamw(plant: u32) -> Result<String, String> {
    let hp = AdamHp { b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.1 };
    let lr = 0.01f32;
    let cx = Cx { par: false };
    let p0 = [0.5f32, -0.25, 1.0, 0.0];
    let g1 = [0.1f32, -0.2, 0.3, 0.0];
    let g2 = [-0.05f32, 0.4, 0.3, 0.2];
    let mut p = p0.to_vec();
    let (mut m, mut v) = (vec![0f32; 4], vec![0f32; 4]);
    adamw_update(cx, &mut p, &g1, &mut m, &mut v, &hp, 1, lr, plant);
    // Step 1 by hand: m^ = g, v^ = g^2, so the update is g / (|g| + eps) = sign(g) (0 for g = 0): p - lr (sign + wd p).
    // 0.5 - 0.01 (1 + 0.05) = 0.4895; -0.25 - 0.01 (-1 - 0.025) = -0.23975; 1 - 0.01 (1 + 0.1) = 0.989; 0 stays 0.
    let hand = [0.4895f32, -0.23975, 0.989, 0.0];
    for i in 0..4 {
        if !((p[i] - hand[i]).abs() <= 1e-6) {
            return Err(format!("AdamW step 1, parameter {i}: got {}, the hand-computed value is {}", p[i], hand[i]));
        }
    }
    adamw_update(cx, &mut p, &g2, &mut m, &mut v, &hp, 2, lr, plant);
    // the same two steps in f64
    let (b1, b2, eps, wd, lrd) = (hp.b1 as f64, hp.b2 as f64, hp.eps as f64, hp.wd as f64, lr as f64);
    let mut pr: Vec<f64> = p0.iter().map(|&x| x as f64).collect();
    let (mut mr, mut vr) = (vec![0f64; 4], vec![0f64; 4]);
    for (t, g) in [(1i32, &g1), (2i32, &g2)] {
        for i in 0..4 {
            let gi = g[i] as f64;
            mr[i] = b1 * mr[i] + (1.0 - b1) * gi;
            vr[i] = b2 * vr[i] + (1.0 - b2) * gi * gi;
            let mh = mr[i] / (1.0 - b1.powi(t));
            let vh = vr[i] / (1.0 - b2.powi(t));
            pr[i] -= lrd * (mh / (vh.sqrt() + eps) + wd * pr[i]);
        }
    }
    let mut worst = 0f64;
    for i in 0..4 {
        let ep = (p[i] as f64 - pr[i]).abs();
        let em = (m[i] as f64 - mr[i]).abs() / mr[i].abs().max(1e-3);
        let ev = (v[i] as f64 - vr[i]).abs() / vr[i].abs().max(1e-6);
        worst = worst.max(ep.max(em * 1e-2).max(ev * 1e-2));
        if !(ep <= 1e-6) {
            return Err(format!("AdamW step 2, parameter {i}: {} against the f64 reference {} (|diff| {ep:e})", p[i], pr[i]));
        }
        if !(em <= 1e-4 && ev <= 1e-4) {
            return Err(format!("AdamW step 2, parameter {i}: moments differ from the f64 reference (m rel {em:e}, v rel {ev:e})"));
        }
    }
    // the thread count does not change the bits
    let big: Vec<f32> = (0..10000).map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0).collect();
    let gbig: Vec<f32> = (0..10000).map(|i| ((i * 13 % 97) as f32 - 48.0) / 97.0).collect();
    let (mut pa, mut pb) = (big.clone(), big.clone());
    let (mut ma, mut va, mut mb, mut vb) = (vec![0f32; 10000], vec![0f32; 10000], vec![0f32; 10000], vec![0f32; 10000]);
    adamw_update(Cx { par: false }, &mut pa, &gbig, &mut ma, &mut va, &hp, 3, lr, plant);
    adamw_update(Cx { par: true }, &mut pb, &gbig, &mut mb, &mut vb, &hp, 3, lr, plant);
    if !(bits_equal(&pa, &pb) && bits_equal(&ma, &mb) && bits_equal(&va, &vb)) {
        return Err("AdamW gives other bits with the parallel version".to_string());
    }
    Ok(format!("step 1 equals the hand values (1e-6), step 2 equals the f64 reference (worst scaled error {worst:.1e}), parallel equals sequential"))
}

/// The schedule and the clipping. Planted: 4, 5.
fn chk_schedule_clip(plant: u32) -> Result<String, String> {
    let mut c = toy_train_cfg(plant);
    c.lr = 0.1;
    c.warmup_steps = 4;
    c.min_lr_ratio = 0.1;
    c.sched = Sched::Cosine;
    let total = 20u64;
    let near = |a: f32, b: f64, what: &str| -> Result<(), String> {
        if (a as f64 - b).abs() <= 1e-6 {
            Ok(())
        } else {
            Err(format!("learning rate {what}: got {a}, expected {b}"))
        }
    };
    near(lr_at(&c, 0, total), 0.025, "at step 0 (a quarter of the warm-up)")?;
    near(lr_at(&c, 1, total), 0.05, "at step 1")?;
    near(lr_at(&c, 3, total), 0.1, "at the last warm-up step")?;
    near(lr_at(&c, 4, total), 0.1, "at the first decay step")?;
    near(lr_at(&c, 19, total), 0.01, "at the last step (10% of the peak)")?;
    let expect11 = 0.01 + 0.09 * 0.5 * (1.0 + (std::f64::consts::PI * 7.0 / 15.0).cos());
    near(lr_at(&c, 11, total), expect11, "at step 11 (cosine)")?;
    let mut prev = f32::MAX;
    for s in 4..20u64 {
        let x = lr_at(&c, s, total);
        if x > prev {
            return Err(format!("the cosine decay rises at step {s}"));
        }
        prev = x;
    }
    c.sched = Sched::Linear;
    near(lr_at(&c, 11, total), 0.1 + (0.01 - 0.1) * 7.0 / 15.0, "at step 11 (linear)")?;
    c.sched = Sched::Constant;
    near(lr_at(&c, 15, total), 0.1, "constant")?;
    // clipping
    let mut g = vec![3.0f32, 4.0];
    let n0 = clip_global_norm(&mut g, 1.0, plant);
    if (n0 - 5.0).abs() > 1e-9 {
        return Err(format!("the norm before clipping is {n0}, expected 5"));
    }
    let n1 = ((g[0] as f64).powi(2) + (g[1] as f64).powi(2)).sqrt();
    if !((n1 - 1.0).abs() < 1e-5) {
        return Err(format!("after clipping to 1.0 the norm is {n1}"));
    }
    let mut small = vec![0.3f32, 0.4];
    let keep = small.clone();
    let n2 = clip_global_norm(&mut small, 1.0, plant);
    if !bits_equal(&small, &keep) || (n2 - 0.5).abs() > 1e-7 {
        return Err("a gradient under the limit was changed".to_string());
    }
    let mut off = vec![3.0f32, 4.0];
    clip_global_norm(&mut off, 0.0, plant);
    if off != vec![3.0f32, 4.0] {
        return Err("clipping with a limit of 0 must not change anything".to_string());
    }
    Ok("warm-up, cosine, linear and constant schedules and the global-norm clip equal the closed forms".to_string())
}

/// The data order and the examples. Planted: 6, 9.
fn chk_data_order(plant: u32) -> Result<String, String> {
    let o0 = epoch_order(10, 5, 0, plant);
    let mut sorted = o0.clone();
    sorted.sort();
    if sorted != (0..10).collect::<Vec<usize>>() {
        return Err("the epoch order is not a permutation".to_string());
    }
    if o0 != epoch_order(10, 5, 0, plant) {
        return Err("the epoch order is not deterministic".to_string());
    }
    let o1 = epoch_order(10, 5, 1, plant);
    if o0 == o1 {
        return Err("two epochs have the same order".to_string());
    }
    if o0 == epoch_order(10, 6, 0, plant) {
        return Err("two seeds have the same order".to_string());
    }
    if epoch_order(1, 5, 3, plant) != vec![0] || !epoch_order(0, 5, 3, plant).is_empty() {
        return Err("the order of one or zero examples is wrong".to_string());
    }
    let mk = chatml_markers();
    let ex = make_example(&TOK, &mk, 0, 40, plant)?.ok_or("the sample chat counts nothing")?;
    if ex.counted != 7 {
        return Err(format!("the sample chat counts {} tokens, expected 7 (the assistant turns only)", ex.counted));
    }
    if ex.plan.target != vec![8usize, 9, 10, 32, 13, 14, 32] || ex.plan.pos != vec![8usize, 9, 10, 11, 20, 21, 22] || ex.plan.t_run != 23 {
        return Err(format!("the loss plan is wrong: pos {:?} target {:?} t_run {}", ex.plan.pos, ex.plan.target, ex.plan.t_run));
    }
    if make_example(&[1, 2, 3, 99], &mk, 0, 40, plant).is_ok() {
        return Err("a token outside the vocabulary was accepted".to_string());
    }
    if make_example(&[30, 33, 5, 6, 32], &mk, 0, 40, plant)?.is_some() {
        return Err("a chat without an assistant turn must count nothing".to_string());
    }
    // cut inside the first answer: three counted tokens (8 9 10), flagged as unterminated
    let cut = make_example(&TOK, &mk, 12, 40, plant)?.ok_or("the cut chat counts nothing")?;
    if plant != 9 && (cut.counted != 3 || !cut.unterminated || cut.tokens.len() != 12) {
        return Err(format!("the cut chat: counted {} unterminated {} len {}", cut.counted, cut.unterminated, cut.tokens.len()));
    }
    let all = toy_examples(plant);
    let counts: Vec<usize> = all.iter().map(|e| e.counted).collect();
    if counts != TOY_COUNTED.to_vec() {
        return Err(format!("the toy chats count {counts:?}, expected {TOY_COUNTED:?}"));
    }
    Ok("shuffle is a deterministic permutation per (seed, epoch); the mask counts the assistant turns only; bad ids refused; cut flagged".to_string())
}

/// The flat parameter layout, the flat gradient layout, and `tstep` against the P1 `step`. Planted: 10.
fn chk_flat_and_step(plant: u32) -> Result<String, String> {
    let c = toy_cfg();
    let hc = head_cfg_model();
    let cx = Cx { par: false };
    let plan = model_plan(0)?;
    let mut m = tmodel_from_tiny(tiny_model(&c, 2, 40, 2, 0xA21_00F1));
    let p = flatten_params(&m.lora);
    if p.len() != param_count(&m.lora) {
        return Err("the flat parameter vector has the wrong length".to_string());
    }
    let mut p2 = p.clone();
    for (i, x) in p2.iter_mut().enumerate() {
        *x += (i % 7) as f32 * 0.25;
    }
    load_params(&mut m.lora, &p2)?;
    if !bits_equal(&flatten_params(&m.lora), &p2) {
        return Err("load_params then flatten_params is not the identity".to_string());
    }
    if load_params(&mut m.lora, &p2[1..]).is_ok() {
        return Err("a parameter vector of the wrong length was accepted".to_string());
    }
    load_params(&mut m.lora, &p)?;
    let out = tstep(cx, &m, &TOK, &plan, false, false, true, &hc, 0);
    let flat = flatten_grads(&out.grads, &m.lora, plant);
    if flat.len() != p.len() {
        return Err("the flat gradient has the wrong length".to_string());
    }
    let mut off = 0usize;
    let mut nonzero = 0usize;
    for li in 0..2 {
        for mi in 0..7 {
            for which in 0..2 {
                let g = grad_of(&out.grads, li, mi, which);
                if !bits_equal(&flat[off..off + g.len()], g) {
                    return Err(format!("the flat gradient of layer {li} {} {} is not at its place", MAT_NAMES[mi], if which == 0 { "A" } else { "B" }));
                }
                nonzero += g.iter().filter(|x| **x != 0.0).count();
                off += g.len();
            }
        }
    }
    if nonzero < flat.len() / 2 {
        return Err("most gradients are zero: the layout check would prove little".to_string());
    }
    // tstep == P1 step, bit for bit (plain, checkpointed and trimmed)
    for (ckpt, trim) in [(false, false), (true, true), (false, true)] {
        let tm = tmodel_from_tiny(tiny_model(&c, 2, 40, 2, 0xA21_00F1));
        let tiny = tiny_model(&c, 2, 40, 2, 0xA21_00F1);
        let a = tstep(cx, &tm, &TOK, &plan, ckpt, trim, true, &hc, 0);
        let b = step(cx, &tiny, &TOK, &plan, ckpt, trim, true, &hc, 0);
        if a.loss.to_bits() != b.loss.to_bits() || a.t != b.t {
            return Err(format!("tstep and the P1 step differ in the loss (ckpt {ckpt}, trim {trim})"));
        }
        for li in 0..2 {
            for mi in 0..7 {
                for which in 0..2 {
                    if !bits_equal(grad_of(&a.grads, li, mi, which), grad_of(&b.grads, li, mi, which)) {
                        return Err(format!("tstep and the P1 step differ in a gradient (ckpt {ckpt}, trim {trim})"));
                    }
                }
            }
        }
    }
    Ok("flat parameters and gradients are in the documented order; tstep equals the P1 step bit for bit".to_string())
}

/// (e) The mask in the gradient, the token weights of a batch, the cancel flag. Planted: 8, 9, 11.
fn chk_batch_mask(plant: u32) -> Result<String, String> {
    let c = toy_cfg();
    let cx = Cx { par: false };
    let m = tmodel_from_tiny(tiny_model(&c, 2, 40, 2, 0xA21_00B1));
    let mut cfg = toy_train_cfg(plant);
    cfg.rank = 2;
    cfg.alpha = 4.0;
    let ex = toy_examples(plant);
    let no_cancel = AtomicBool::new(false);
    // weights: counted 7 and 4 -> 7/11 and 4/11, against an f64 combination of the single-example gradients
    let two = [&ex[0], &ex[1]];
    let out = batch_grad(cx, &m, &two, &cfg, &no_cancel).ok_or("the batch was cancelled without a flag")?;
    if out.counted != ex[0].counted + ex[1].counted || out.examples != 2 {
        return Err(format!("the batch counts {} tokens in {} examples", out.counted, out.examples));
    }
    let hc = &cfg.head;
    let s0 = tstep(cx, &m, &ex[0].tokens, &ex[0].plan, false, true, true, hc, 0);
    let s1 = tstep(cx, &m, &ex[1].tokens, &ex[1].plan, false, true, true, hc, 0);
    let (g0, g1) = (flatten_grads(&s0.grads, &m.lora, 0), flatten_grads(&s1.grads, &m.lora, 0));
    let (n0, n1) = (ex[0].counted as f64, ex[1].counted as f64);
    let exp: Vec<f32> = g0.iter().zip(&g1).map(|(a, b)| ((n0 * *a as f64 + n1 * *b as f64) / (n0 + n1)) as f32).collect();
    let e = max_rel_vec(&out.grad, &exp);
    if !(e <= 1e-5) {
        return Err(format!("the batch gradient is not the token-weighted mean of the example gradients (rel {e:e})"));
    }
    let el = (out.loss - (n0 * s0.loss + n1 * s1.loss) / (n0 + n1)).abs() / out.loss.abs().max(1e-9);
    if !(el <= 1e-9) {
        return Err(format!("the batch loss is not the token-weighted mean (rel {el:e})"));
    }
    // the cancel flag is seen between examples and nothing is returned
    let yes = AtomicBool::new(true);
    if batch_grad(cx, &m, &two, &cfg, &yes).is_some() {
        return Err("a set cancel flag was ignored by the batch".to_string());
    }
    // tokens after the last counted one change NOTHING (they are not targets and not run): the opener of the generation prompt, etc.
    let mut alt = TOK.to_vec();
    alt[24] = 20;
    alt[25] = 21;
    alt[26] = 22;
    let mk = chatml_markers();
    let ex_alt = make_example(&alt, &mk, 0, 40, plant)?.ok_or("the altered chat counts nothing")?;
    if ex_alt.counted != 7 && plant != 9 {
        return Err(format!("the altered chat counts {} tokens, expected 7", ex_alt.counted));
    }
    let a = batch_grad(cx, &m, &[&ex[0]], &cfg, &no_cancel).ok_or("cancelled")?;
    let b = batch_grad(cx, &m, &[&ex_alt], &cfg, &no_cancel).ok_or("cancelled")?;
    if a.loss.to_bits() != b.loss.to_bits() || !bits_equal(&a.grad, &b.grad) {
        return Err("changing tokens after the last assistant token changed the loss or the gradient: the mask leaks".to_string());
    }
    // the mask matters: with every token counted the gradient is another vector
    let all_t = unmasked_targets(TOK.len());
    let all_plan = loss_plan(&TOK, &all_t, 0);
    let full = tstep(cx, &m, &TOK, &all_plan, false, true, true, hc, 0);
    let g_full = flatten_grads(&full.grads, &m.lora, 0);
    let diff = max_rel_vec(&a.grad, &g_full);
    if !(diff > 1e-3) {
        return Err(format!("the masked and the unmasked gradients are the same vector ({diff:e})"));
    }
    Ok(format!("batch gradient = token-weighted mean ({e:.1e}); cancel seen; tokens after the last answer are inert (bits); the mask changes the gradient ({diff:.2})"))
}

/// (a) Convergence on a toy dataset and the behaviour of the loop. Planted: 1, 7, 18 (and 2, 3, 4, 5 through the loss).
fn chk_train_converges(plant: u32) -> Result<String, String> {
    let cx = Cx { par: false };
    let ex = toy_examples(0);
    let total_counted: usize = ex.iter().map(|e| e.counted).sum();
    let cfg = toy_train_cfg(plant);
    let spe = cfg.steps_per_epoch(ex.len());
    let total = cfg.total_steps(ex.len());
    let run = |seed: u64| -> Result<(TModel<'static>, TrainState, Vec<LogRec>, f64), String> {
        let mut m = toy_model(seed, cfg.rank, cfg.alpha);
        let before = eval_loss(cx, &m, &ex, &cfg.head);
        let mut st = TrainState::fresh(flatten_params(&m.lora));
        let mut recs: Vec<LogRec> = Vec::new();
        let cancel = AtomicBool::new(false);
        let end = train(cx, &mut m, &ex, &cfg, &mut st, &cancel, None, &mut |r, _| recs.push(r.clone()));
        match end {
            TrainEnd::Done => Ok((m, st, recs, before)),
            other => Err(format!("the toy run ended with {other:?}")),
        }
    };
    let (m1, st1, recs, before) = run(1)?;
    if st1.step != total || recs.len() as u64 != total {
        return Err(format!("the toy run did {} steps ({} records), expected {total}", st1.step, recs.len()));
    }
    let after = eval_loss(cx, &m1, &ex, &cfg.head);
    if !after.is_finite() || !(after < before - 0.01) {
        return Err(format!("the loss did not fall: before {before:.4}, after {after:.4}"));
    }
    let first: f64 = recs[..spe as usize].iter().map(|r| r.loss).sum::<f64>() / spe as f64;
    let last: f64 = recs[recs.len() - spe as usize..].iter().map(|r| r.loss).sum::<f64>() / spe as f64;
    if !(last < first) {
        return Err(format!("the logged loss of the last epoch ({last:.4}) is not below the first ({first:.4})"));
    }
    // every example is visited once per epoch
    for e in 0..cfg.epochs as u64 {
        let sum: usize = recs.iter().filter(|r| r.epoch == e).map(|r| r.tokens).sum();
        if sum != total_counted {
            return Err(format!("epoch {e} counted {sum} tokens, expected {total_counted}: some examples were skipped or repeated"));
        }
    }
    if recs[0].lr.to_bits() != lr_at(&cfg, 0, total).to_bits() || !(recs[0].lr < cfg.lr) {
        return Err("the first step does not run at the warm-up rate".to_string());
    }
    // deterministic: the same run twice gives the same bits
    let (_, st2, _, _) = run(1)?;
    if !state_eq(&st1, &st2) {
        return Err("two identical runs gave different results".to_string());
    }
    // the model holds the final parameters
    if !bits_equal(&flatten_params(&m1.lora), &st1.p) {
        return Err("the model does not hold the final parameters".to_string());
    }
    // a pause after 3 steps
    let mut m = toy_model(1, cfg.rank, cfg.alpha);
    let mut st = TrainState::fresh(flatten_params(&m.lora));
    let cancel = AtomicBool::new(false);
    match train(cx, &mut m, &ex, &cfg, &mut st, &cancel, Some(3), &mut |_, _| {}) {
        TrainEnd::PausedAt(3) if st.step == 3 => {}
        other => return Err(format!("a limit of 3 steps ended with {other:?} at step {}", st.step)),
    }
    // a non-finite loss stops the run before any update
    let mut bad = toy_model(1, cfg.rank, cfg.alpha);
    bad.out_norm[0] = f32::NAN;
    let mut stb = TrainState::fresh(flatten_params(&bad.lora));
    let p_before = stb.p.clone();
    match train(cx, &mut bad, &ex, &cfg, &mut stb, &cancel, None, &mut |_, _| {}) {
        TrainEnd::Failed(_) if stb.step == 0 && bits_equal(&stb.p, &p_before) => {}
        other => return Err(format!("a non-finite loss ended with {other:?}, step {} (expected Failed at step 0 with the parameters untouched)", stb.step)),
    }
    Ok(format!("loss {before:.4} -> {after:.4} in {total} steps (last epoch {last:.4} < first {first:.4}); every example once per epoch; deterministic; pause and failure stops behave"))
}

/// Runs the toy training split in two parts: the first part ends by `first` (a cancel after `k` steps or a pause of `k`
/// steps), a checkpoint is written, a NEW model (with another initial adapter) is resumed from the file. Returns the final state and
/// the concatenated records.
fn run_split(cx: Cx, ex: &[Example], cfg: &TrainCfg, by_cancel: bool, k: u64, dir: &lt::Files, tag: &str) -> Result<(TrainState, Vec<LogRec>), String> {
    let n = param_count(&toy_model(1, cfg.rank, cfg.alpha).lora);
    let fp = fingerprint(cfg, ex, n);
    let path = dir.path(&format!("{tag}.ckpt"));
    let mut recs: Vec<LogRec> = Vec::new();
    let mut m1 = toy_model(1, cfg.rank, cfg.alpha);
    let mut st1 = TrainState::fresh(flatten_params(&m1.lora));
    let cancel = AtomicBool::new(false);
    let end = if by_cancel {
        train(cx, &mut m1, ex, cfg, &mut st1, &cancel, None, &mut |r, _| {
            recs.push(r.clone());
            if r.step == k {
                cancel.store(true, Ordering::Relaxed);
            }
        })
    } else {
        train(cx, &mut m1, ex, cfg, &mut st1, &cancel, Some(k), &mut |r, _| recs.push(r.clone()))
    };
    match (&end, by_cancel) {
        (TrainEnd::Cancelled, true) => {}
        (TrainEnd::PausedAt(s), false) if *s == k => {}
        _ => return Err(format!("the first part ended with {end:?}")),
    }
    if st1.step != k {
        return Err(format!("the first part stopped at step {}, expected {k}", st1.step));
    }
    save_checkpoint(&path, &st1, fp, cfg.plant)?;
    let mut tmp = path.as_os_str().to_os_string();
    tmp.push(".tmp");
    if std::path::Path::new(&tmp).exists() {
        return Err("the temporary checkpoint file was left behind".to_string());
    }
    // a new process would start here: another model with another initial adapter, everything else from the file
    let mut m2 = toy_model(99, cfg.rank, cfg.alpha);
    let mut st2 = load_checkpoint(&path, fp, n, ex.len(), cfg.plant)?;
    let cancel2 = AtomicBool::new(false);
    match train(cx, &mut m2, ex, cfg, &mut st2, &cancel2, None, &mut |r, _| recs.push(r.clone())) {
        TrainEnd::Done => {}
        other => return Err(format!("the resumed part ended with {other:?}")),
    }
    if !bits_equal(&flatten_params(&m2.lora), &st2.p) {
        return Err("the resumed model does not hold the final parameters".to_string());
    }
    Ok((st2, recs))
}

/// (d) Resume equals an uninterrupted run bit by bit; a corrupt or foreign checkpoint is refused. Planted: 12 to 17.
fn chk_resume(plant: u32) -> Result<String, String> {
    let cx = Cx { par: false };
    let ex = toy_examples(0);
    let mut cfg = toy_train_cfg(plant);
    cfg.batch_size = 3; // 8 examples: batches of 3, 3 and 2 (a partial last batch)
    cfg.epochs = 3; // 9 steps
    let dir = lt::Files::new("a21resume");
    // the uninterrupted run
    let mut ma = toy_model(1, cfg.rank, cfg.alpha);
    let mut sta = TrainState::fresh(flatten_params(&ma.lora));
    let mut recs_a: Vec<LogRec> = Vec::new();
    let cancel = AtomicBool::new(false);
    match train(cx, &mut ma, &ex, &cfg, &mut sta, &cancel, None, &mut |r, _| recs_a.push(r.clone())) {
        TrainEnd::Done => {}
        other => return Err(format!("the uninterrupted run ended with {other:?}")),
    }
    if recs_a.len() != 9 {
        return Err(format!("the uninterrupted run did {} steps, expected 9", recs_a.len()));
    }
    // step 4 is in epoch 1 after one batch: not at an epoch boundary, not in epoch 0
    for (by_cancel, tag) in [(true, "cancel"), (false, "pause")] {
        let (st, recs) = run_split(cx, &ex, &cfg, by_cancel, 4, &dir, tag)?;
        if !state_eq(&st, &sta) {
            return Err(format!("the run resumed after a {tag} at step 4 does not equal the uninterrupted run (state)"));
        }
        if recs.len() != recs_a.len() || !recs.iter().zip(&recs_a).all(|(a, b)| rec_eq(a, b)) {
            return Err(format!("the run resumed after a {tag} at step 4 does not equal the uninterrupted run (log)"));
        }
    }
    // refusals
    let n = param_count(&ma.lora);
    let fp = fingerprint(&cfg, &ex, n);
    let path = dir.path("refuse.ckpt");
    let mut st = TrainState::fresh(flatten_params(&ma.lora));
    st.step = 2;
    st.cursor = 3;
    save_checkpoint(&path, &st, fp, cfg.plant)?;
    load_checkpoint(&path, fp, n, ex.len(), cfg.plant)?;
    let good = std::fs::read(&path).map_err(|e| e.to_string())?;
    let mut bad = good.clone();
    let mid = CKPT_HEADER + 4 * n + 2;
    bad[mid] ^= 0x5A;
    if parse_checkpoint(&bad, fp, n, ex.len(), plant).is_ok() {
        return Err("a corrupt checkpoint (one flipped byte) was accepted".to_string());
    }
    if parse_checkpoint(&good[..good.len() - 9], fp, n, ex.len(), plant).is_ok() {
        return Err("a truncated checkpoint was accepted".to_string());
    }
    if parse_checkpoint(&good, fp ^ 1, n, ex.len(), plant).is_ok() {
        return Err("a checkpoint of another run (other fingerprint) was accepted".to_string());
    }
    if parse_checkpoint(&good, fp, n + 1, ex.len(), plant).is_ok() {
        return Err("a checkpoint with another parameter count was accepted".to_string());
    }
    if parse_checkpoint(b"not a checkpoint at all, just some bytes of text", fp, n, ex.len(), plant).is_ok() {
        return Err("a foreign file was accepted as a checkpoint".to_string());
    }
    let mut cfg2 = cfg.clone();
    cfg2.lr *= 2.0;
    if fingerprint(&cfg2, &ex, n) == fp || fingerprint(&cfg, &ex[1..], n) == fp {
        return Err("the fingerprint ignores the settings or the data".to_string());
    }
    Ok("resume after a cancel and after a pause equals the uninterrupted run (parameters, m, v, step, epoch, cursor and the log, bit by bit); corrupt, truncated, foreign and mismatched checkpoints refused".to_string())
}

/// (c) Export then load. The loader reads the same numbers; the trainer's branch and the engine's branch agree on the same input; F16
/// and PEFT files read back; bad input refused. Planted: 19, 20, 21, 22.
fn chk_export_roundtrip(plant: u32) -> Result<String, String> {
    let cx = Cx { par: false };
    let c = toy_cfg();
    let hc = head_cfg_model();
    let mut m = tmodel_from_tiny(tiny_model(&c, 2, 40, 2, 0xA21_00C1));
    let alpha = m.scale * 2.0; // rank 2
    let dir = lt::Files::new("a21export");
    let (base, ad) = (dir.path("base.gguf"), dir.path("ad.gguf"));
    write_min_base(&base, "llama", &c, 2)?;
    export_adapter_gguf(&ad, "llama", alpha, &m.lora, ExpType::F32, plant)?;
    let g = Gguf::open(&base)?;
    let info = lora_io::inspect_against(&ad, &g, true)?;
    if info.tensors != 14 || info.layers != 2 || info.rank_min != 2 || info.rank_max != 2 || info.arch != "llama" || info.alpha != alpha {
        return Err(format!("the loader reads {} matrices, {} layers, rank {}..{}, alpha {}, arch {}", info.tensors, info.layers, info.rank_min, info.rank_max, info.alpha, info.arch));
    }
    let adp = lora_io::load(&ad, &g, 1.0)?;
    let (back, sc) = lora_from_adapter(&adp, &c, 2)?;
    if sc.to_bits() != m.scale.to_bits() {
        return Err(format!("the loader's scale is {sc}, the trainer's is {}", m.scale));
    }
    for li in 0..2 {
        for mi in 0..7 {
            let (x, y) = (m.lora[li].m[mi].as_ref().unwrap(), back[li].m[mi].as_ref().unwrap());
            if !bits_equal(&x.a, &y.a) || !bits_equal(&x.bt, &y.bt) {
                return Err(format!("layer {li} {}: the loaded numbers differ from the exported ones", MAT_NAMES[mi]));
            }
        }
    }
    // the engine's branch (Mat::apply) against the trainer's branch (lora_fwd) on the same input
    let mut rng = Rng(0xFEED | 1);
    let mut worst = 0f64;
    for li in 0..2 {
        for mi in 0..7 {
            let l = m.lora[li].m[mi].as_ref().unwrap();
            let x: Vec<f32> = (0..3 * l.inn).map(|_| rng.f()).collect();
            let mut y_t = vec![0f32; 3 * l.out];
            lora_fwd(cx, l, m.scale, &x, 3, &mut y_t);
            let mut y_e = vec![0f32; 3 * l.out];
            adp.mat(li, mi).ok_or("the loader lost a matrix")?.apply(&x, 3, &mut y_e);
            let e = max_rel_vec(&y_e, &y_t);
            worst = worst.max(e);
            if !(e <= 1e-5) {
                return Err(format!("layer {li} {}: the engine's LoRA branch differs from the trainer's (rel {e:e})", MAT_NAMES[mi]));
            }
        }
    }
    // the trainer run on the loaded adapter gives the same bits (loss and logits)
    let plan = model_plan(0)?;
    let l0 = tstep(cx, &m, &TOK, &plan, false, true, false, &hc, 0).loss;
    let lg0 = forward_logits(cx, &m, &TOK);
    let orig = std::mem::replace(&mut m.lora, back);
    let l1 = tstep(cx, &m, &TOK, &plan, false, true, false, &hc, 0).loss;
    let lg1 = forward_logits(cx, &m, &TOK);
    m.lora = orig;
    if l0.to_bits() != l1.to_bits() || lg0.iter().zip(&lg1).any(|(a, b)| !bits_equal(a, b)) {
        return Err("export then load gave other loss or logits bits".to_string());
    }
    // F16: the loader gets exactly the values F16 stores
    let adh = dir.path("ad16.gguf");
    export_adapter_gguf(&adh, "llama", alpha, &m.lora, ExpType::F16, plant)?;
    let adp16 = lora_io::load(&adh, &g, 1.0)?;
    let (b16, _) = lora_from_adapter(&adp16, &c, 2)?;
    for li in 0..2 {
        for mi in 0..7 {
            let (x, y) = (m.lora[li].m[mi].as_ref().unwrap(), b16[li].m[mi].as_ref().unwrap());
            let rt = |v: &[f32]| -> Vec<f32> { v.iter().map(|&q| crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(q))).collect() };
            if !bits_equal(&rt(&x.a), &y.a) || !bits_equal(&rt(&x.bt), &y.bt) {
                return Err(format!("F16 export, layer {li} {}: the loaded values are not the F16 values", MAT_NAMES[mi]));
            }
        }
    }
    // PEFT
    let pdir = dir.path("peft");
    export_peft(&pdir, "synthetic-base", alpha, &m.lora, plant)?;
    let st = parse_safetensors(&std::fs::read(pdir.join("adapter_model.safetensors")).map_err(|e| e.to_string())?)?;
    if st.len() != 28 {
        return Err(format!("the PEFT file holds {} tensors, expected 28", st.len()));
    }
    for li in 0..2 {
        for mi in 0..7 {
            let l = m.lora[li].m[mi].as_ref().unwrap();
            let base_name = format!("base_model.model.model.layers.{li}.{}", KIND_PEFT[mi]);
            let (sa, va) = st.get(&format!("{base_name}.lora_A.weight")).ok_or_else(|| format!("missing {base_name}.lora_A.weight"))?;
            let (sb, vb) = st.get(&format!("{base_name}.lora_B.weight")).ok_or_else(|| format!("missing {base_name}.lora_B.weight"))?;
            if sa != &vec![l.r, l.inn] || sb != &vec![l.out, l.r] {
                return Err(format!("{base_name}: wrong shapes {sa:?} {sb:?}"));
            }
            if !bits_equal(va, &l.a) || !bits_equal(vb, &transpose_bt(l)) {
                return Err(format!("{base_name}: the PEFT values differ from the adapter"));
            }
        }
    }
    let cfgj: serde_json::Value = serde_json::from_slice(&std::fs::read(pdir.join("adapter_config.json")).map_err(|e| e.to_string())?).map_err(|e| e.to_string())?;
    if cfgj["r"].as_u64() != Some(2) || cfgj["lora_alpha"].as_f64() != Some(alpha as f64) || cfgj["peft_type"] != "LORA" || !cfgj["target_modules"].as_array().is_some_and(|a| a.iter().any(|x| x == "q_proj") && a.len() == 7) {
        return Err(format!("the PEFT configuration is wrong: {cfgj}"));
    }
    // refusals
    if export_adapter_gguf(&dir.path("x.gguf"), "qwen35", alpha, &m.lora, ExpType::F32, plant).is_ok() {
        return Err("an unsupported architecture was exported".to_string());
    }
    if export_adapter_gguf(&dir.path("x.gguf"), "llama", 0.0, &m.lora, ExpType::F32, plant).is_ok() {
        return Err("alpha 0 was exported".to_string());
    }
    let keep = m.lora[0].m[0].as_ref().unwrap().a[0];
    m.lora[0].m[0].as_mut().unwrap().a[0] = f32::NAN;
    let nan_ok = export_adapter_gguf(&dir.path("nan.gguf"), "llama", alpha, &m.lora, ExpType::F32, plant).is_ok() || export_peft(&dir.path("peftnan"), "b", alpha, &m.lora, plant).is_ok();
    m.lora[0].m[0].as_mut().unwrap().a[0] = keep;
    if nan_ok {
        return Err("an adapter with a NaN was written".to_string());
    }
    Ok(format!("the loader reads the exported numbers (bits), scale {sc}; the engine branch equals the trainer branch (worst rel {worst:.1e}); loss and logits bit-equal after export and load; F16 exact; PEFT read back"))
}

/// (c, end to end) The real engine (`Model` + `attach_lora`) on a synthetic llama GGUF against the trainer's float forward, with and
/// without the exported adapter. The first comparison of the P0 layer against the engine: if the no-adapter difference is large the
/// problem is not the exporter. Planted: 19, 20, 21.
fn chk_engine_e2e(plant: u32) -> Result<String, String> {
    let cx = Cx { par: false };
    let dir = lt::Files::new("a21engine");
    let path = dir.path("base.gguf");
    let w = lt::base_weights("llama", 0x1234_5678);
    lt::write_base(&w, lt::F32, "llama", &path);
    let g = Gguf::open(&path)?;
    let mut m = tmodel_from_gguf(&g, 4, 8.0, 3)?;
    let mut rng = Rng(0xE2E | 1);
    let n_layer = m.layers.len();
    let r = 4usize;
    m.lora = (0..n_layer).map(|_| LayerLora::random(&m.c, r, &mut rng, 0.2, 0.2)).collect();
    m.scale = 8.0 / r as f32;
    let ad_path = dir.path("ad.gguf");
    export_adapter_gguf(&ad_path, &arch_of(&g), 8.0, &m.lora, ExpType::F32, plant)?;
    let toks: Vec<u32> = lt::prompt().into_iter().take(24).collect();
    // the trainer's float forward
    let mine_lora = forward_logits(cx, &m, &toks);
    let saved = m.scale;
    m.scale = 0.0;
    let mine_base = forward_logits(cx, &m, &toks);
    m.scale = saved;
    // the engine
    let engine = |attach: bool| -> Result<Vec<Vec<f32>>, String> {
        let mut me = crate::native::model::Model::load_with(&path, false)?;
        if attach {
            let skipped = me.attach_lora(&[(ad_path.clone(), 1.0)]);
            if !skipped.is_empty() {
                return Err(format!("the engine refused the exported adapter: {skipped:?}"));
            }
        }
        let mut s = me.new_session(128);
        let mut out = Vec::with_capacity(toks.len());
        for (i, &t) in toks.iter().enumerate() {
            me.forward(&mut s, t, i, true);
            out.push(s.logits.clone());
        }
        Ok(out)
    };
    let eng_base = engine(false)?;
    let eng_lora = engine(true)?;
    let scale_ref = mine_lora.iter().flat_map(|v| v.iter()).fold(0f32, |a, b| a.max(b.abs()));
    let base_err = max_abs_logits(&eng_base, &mine_base);
    let lora_err = max_abs_logits(&eng_lora, &mine_lora);
    let effect = max_abs_logits(&mine_lora, &mine_base);
    let eff_engine = max_abs_logits(&eng_lora, &eng_base);
    if !(base_err <= 0.02 * scale_ref + 1e-3) {
        return Err(format!("WITHOUT an adapter the engine and the trainer's float forward differ by {base_err} (logit scale {scale_ref}): the P0 layer and the engine disagree, this is not an export problem"));
    }
    if !(effect > 0.05 && effect > 5.0 * (base_err + 1e-3)) {
        return Err(format!("the adapter has little effect ({effect}) against the base mismatch ({base_err}): the comparison would prove nothing"));
    }
    if !(lora_err <= 3.0 * base_err + 0.01 * scale_ref) {
        return Err(format!("WITH the exported adapter the engine differs from the trainer by {lora_err} (base mismatch {base_err}, effect {effect}): the exported file is not what the trainer trained"));
    }
    if !(eff_engine > 0.5 * effect) {
        return Err(format!("the engine barely moved with the adapter ({eff_engine} against {effect} in the trainer)"));
    }
    Ok(format!("logit scale {scale_ref:.2}: engine vs trainer without adapter {base_err:.1e}, with the exported adapter {lora_err:.1e}; adapter effect {effect:.2} (engine {eff_engine:.2})"))
}

// ---------------------------------------------------------------------------------------------------------------------
// 9. The tests
// ---------------------------------------------------------------------------------------------------------------------

fn run_chk21(f: fn(u32) -> Result<String, String>) {
    let p = plant_a21();
    match f(p) {
        Ok(s) => println!("a21 loratrain (plant {p}): {s}"),
        Err(e) => panic!("{e} (plant {p})"),
    }
}

/// `BURITI_PLANT_A21_LORATRAIN=<1|2|3>` must make this fail.
#[test]
fn a21_loratrain_adamw_matches_hand_and_f64() {
    run_chk21(chk_adamw);
}

/// `BURITI_PLANT_A21_LORATRAIN=<4|5>` must make this fail.
#[test]
fn a21_loratrain_schedule_and_clip() {
    run_chk21(chk_schedule_clip);
}

/// `BURITI_PLANT_A21_LORATRAIN=<6|9>` must make this fail.
#[test]
fn a21_loratrain_data_order_and_mask() {
    run_chk21(chk_data_order);
}

/// `BURITI_PLANT_A21_LORATRAIN=10` must make this fail.
#[test]
fn a21_loratrain_flat_layout_and_step() {
    run_chk21(chk_flat_and_step);
}

/// (e) `BURITI_PLANT_A21_LORATRAIN=<8|9|11>` must make this fail.
#[test]
fn a21_loratrain_mask_in_the_gradient() {
    run_chk21(chk_batch_mask);
}

/// (a) `BURITI_PLANT_A21_LORATRAIN=<1|7|18>` must make this fail.
#[test]
fn a21_loratrain_loss_falls() {
    run_chk21(chk_train_converges);
}

/// (d) `BURITI_PLANT_A21_LORATRAIN=<12|13|14|15|16|17>` must make this fail.
#[test]
fn a21_loratrain_resume_is_bit_identical() {
    run_chk21(chk_resume);
}

/// (c) `BURITI_PLANT_A21_LORATRAIN=<19|20|21|22>` must make this fail.
#[test]
fn a21_loratrain_export_then_load() {
    run_chk21(chk_export_roundtrip);
}

/// (c) `BURITI_PLANT_A21_LORATRAIN=<19|20|21>` must make this fail.
#[test]
fn a21_loratrain_engine_end_to_end() {
    run_chk21(chk_engine_e2e);
}

/// Teeth: every planted bug (1 AdamW sign, 2 no v bias correction, 3 no weight decay, 4 no warm-up, 5 no clipping, 6 same order every
/// epoch, 7 cursor not advanced, 8 uniform batch weights, 9 no mask, 10 flat gradient order, 11 cancel ignored in the batch, 12 v not
/// checkpointed, 13 cursor not restored, 14 step not restored, 15 epoch not restored, 16 checksum not checked, 17 fingerprint not
/// checked, 18 non-finite not detected, 19 lora_b untransposed, 20 alpha written wrong, 21 layer index off by one, 22 PEFT lora_B
/// untransposed) must be caught by at least one check, and the unplanted run must pass them all.
#[test]
fn a21_loratrain_planted_bugs_are_caught() {
    let checks: [(&str, fn(u32) -> Result<String, String>); 9] = [
        ("adamw", chk_adamw),
        ("schedule_clip", chk_schedule_clip),
        ("data_order", chk_data_order),
        ("flat_and_step", chk_flat_and_step),
        ("batch_mask", chk_batch_mask),
        ("converges", chk_train_converges),
        ("resume", chk_resume),
        ("export", chk_export_roundtrip),
        ("engine_e2e", chk_engine_e2e),
    ];
    // The engine check is the FIRST comparison of the P0 layer against the real engine: if its baseline fails for a reason outside the
    // trainer's own code, say so loudly and keep proving the other checks (the engine check is then reported by its own test).
    let mut active: Vec<(&str, fn(u32) -> Result<String, String>)> = Vec::new();
    for &(name, f) in checks.iter() {
        match f(0) {
            Ok(_) => active.push((name, f)),
            Err(e) if name == "engine_e2e" => println!("WARNING: the baseline of the engine check fails ({e}); its planted bugs are not proven by this test"),
            Err(e) => panic!("baseline check {name} fails: {e}"),
        }
    }
    for plant in 1..=22u32 {
        let mut caught: Vec<&str> = Vec::new();
        for &(name, f) in active.iter() {
            let r = catch_unwind(AssertUnwindSafe(|| f(plant)));
            match r {
                Ok(Ok(_)) => {}
                _ => caught.push(name),
            }
        }
        println!("planted bug {plant}: caught by {caught:?}");
        assert!(!caught.is_empty(), "planted bug {plant} was NOT caught by any check");
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// 10. The real file (ignored): a tiny epoch on the Qwen 2.5 0.5B Q4_0 file
// ---------------------------------------------------------------------------------------------------------------------

fn real_markers(g: &Gguf, tok: &crate::native::tokenizer::Tokenizer) -> TurnMarkers {
    if arch_of(g) == "llama" {
        let mut start = vec![tok.lookup_text("<|start_header_id|>").expect("<|start_header_id|>")];
        start.extend(tok.encode_plain("assistant"));
        start.push(tok.lookup_text("<|end_header_id|>").expect("<|end_header_id|>"));
        start.extend(tok.encode_plain("\n\n"));
        TurnMarkers { start, end: vec![tok.lookup_text("<|eot_id|>").expect("<|eot_id|>")] }
    } else {
        let mut start = vec![tok.lookup_text("<|im_start|>").expect("<|im_start|>")];
        start.extend(tok.encode_plain("assistant\n"));
        TurnMarkers { start, end: vec![tok.lookup_text("<|im_end|>").expect("<|im_end|>")] }
    }
}

fn argmax(v: &[f32]) -> usize {
    let mut b = 0usize;
    for (i, x) in v.iter().enumerate() {
        if *x > v[b] {
            b = i;
        }
    }
    b
}

/// Greedy decoding of up to `n` tokens after the chat prompt `prompt` (no sampling, no template logic beyond the prompt).
fn greedy(me: &crate::native::model::Model, prompt: &[u32], end: u32, n: usize) -> Vec<u32> {
    let mut s = me.new_session(prompt.len() + n + 8);
    for (i, &t) in prompt.iter().enumerate() {
        me.forward(&mut s, t, i, i + 1 == prompt.len());
    }
    let mut out = Vec::new();
    let mut pos = prompt.len();
    for _ in 0..n {
        let next = argmax(&s.logits) as u32;
        if next == end {
            break;
        }
        out.push(next);
        me.forward(&mut s, next, pos, true);
        pos += 1;
    }
    out
}

/// One tiny epoch of real LoRA training on the Qwen 2.5 0.5B Q4_0 file (or any dense qwen2 / qwen3 / llama GGUF under 5 GB): six short
/// chats whose answers end with a fixed signature, rank 8, alpha 16, batch 2, 3 epochs (9 steps), checkpoint after 4 steps and a resume
/// from the file, then the adapter is written as GGUF and as PEFT, read back by the loader of the own engine, attached to the engine,
/// and the engine decodes the same prompt without and with it (greedy). Prints the loss before and after, seconds per step, tokens per
/// second, the counted fraction and the memory arithmetic. ONE heavy job: nothing else running, free RAM at least 5 GB above the
/// file (the machine rule), through `night/safe-run.ps1`. About 5 to 15 minutes on the development machine (ARITHMETIC from D321 and
/// D278, not measured: 6 chats of about 60 tokens, 25% counted: 360 positions x (105 ms layers + 0.25 x 187 ms head) x 3 epochs, plus
/// the evaluations and the two engine loads).
///
/// Run from the compiled test executable (the lead decides when; this is the only command that touches a model):
/// `$env:BURITI_TEST_MODEL="<folder of the test models>/qwen2.5-0.5b-instruct-q4_0.gguf"; cargo test --bin buriti a21_lorafit_real_epoch -- --ignored --nocapture --test-threads=1`
/// Optional: `BURITI_TEST_OUT` (a folder for the adapter files; default the system temp folder), `BURITI_TEST_STEPS_EPOCHS` (epochs, default 3).
#[test]
#[ignore]
fn a21_lorafit_real_epoch() {
    use crate::engine::ChatMsg;
    let path = match std::env::var("BURITI_TEST_MODEL") {
        Ok(p) => p,
        Err(_) => {
            println!("set BURITI_TEST_MODEL to a dense qwen2 / qwen3 / llama .gguf under 5 GB");
            return;
        }
    };
    let len = std::fs::metadata(&path).map(|m| m.len()).expect("the model file");
    assert!(len < 5u64 << 30, "the model file is {} GB: the machine rule is 5 GB at most", len >> 30);
    let epochs: usize = std::env::var("BURITI_TEST_STEPS_EPOCHS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    let out_dir = std::env::var("BURITI_TEST_OUT").map(std::path::PathBuf::from).unwrap_or_else(|_| std::env::temp_dir().join("buriti-a21-lorafit"));
    std::fs::create_dir_all(&out_dir).expect("the output folder");
    let g = Gguf::open(Path::new(&path)).expect("open the model");
    let arch = arch_of(&g);
    let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g).expect("tokenizer");
    let mk = real_markers(&g, &tok);
    let msg = |r: &str, c: &str| ChatMsg { role: r.to_string(), content: c.to_string() };
    let sig = " -- Buriti";
    let qa: [(&str, &str); 6] = [
        ("What is the capital of France?", "The capital of France is Paris."),
        ("Name a primary colour.", "Red is a primary colour."),
        ("How many days are in a week?", "There are seven days in a week."),
        ("What do bees make?", "Bees make honey."),
        ("Which planet is known as the red planet?", "Mars is known as the red planet."),
        ("What is two plus two?", "Two plus two is four."),
    ];
    let chats: Vec<Vec<u32>> = qa.iter().map(|(q, a)| tok.chat_prompt(&[msg("user", q), msg("assistant", &format!("{a}{sig}"))])).collect();
    let (_, n_layer, vocab) = real_cfg(&g).expect("configuration");
    let (ex, skipped) = make_examples(&chats, &mk, 256, vocab).expect("examples");
    let tokens_all: usize = ex.iter().map(|e| e.tokens.len()).sum();
    let counted_all: usize = ex.iter().map(|e| e.counted).sum();
    println!("A21 real: {path} ({:.2} GB), arch {arch}, {n_layer} layers; {} examples ({skipped} skipped), {tokens_all} tokens, {counted_all} counted ({:.0}%)", len as f64 / 1e9, ex.len(), 100.0 * counted_all as f64 / tokens_all as f64);
    let rank = 8usize;
    let mut cfg = TrainCfg::basic(rank, 16.0, HeadCfg::standard(real_cfg(&g).unwrap().0.d));
    cfg.lr = 5e-4;
    cfg.warmup_steps = 1;
    cfg.batch_size = 2;
    cfg.epochs = epochs;
    cfg.seed = 7;
    let cx = Cx { par: true };
    let mut m = tmodel_from_gguf(&g, rank, 16.0, 11).expect("the model");
    let np = param_count(&m.lora);
    println!("A21 real: {np} adapter parameters; parameters + gradient + m + v = {:.0} MB; one checkpoint file = {:.0} MB; threads {}", 4.0 * np as f64 * 4.0 / 1e6, (CKPT_HEADER + 12 * np + 8) as f64 / 1e6, rayon::current_num_threads());
    let before = eval_loss(cx, &m, &ex, &cfg.head);
    println!("A21 real: loss before training {before:.4}");
    let total = cfg.total_steps(ex.len());
    let fp = fingerprint(&cfg, &ex, np);
    let ckpt = out_dir.join("train.ckpt");
    let mut st = TrainState::fresh(flatten_params(&m.lora));
    let cancel = AtomicBool::new(false);
    let t_all = Instant::now();
    let mut log = |r: &LogRec, _: &TrainState| {
        println!("A21 step {}/{total} epoch {} loss {:.4} grad_norm {:.3} lr {:.2e} counted {} tokens in {} examples, {:.1} s since the start of this part", r.step, r.epoch, r.loss, r.grad_norm, r.lr, r.tokens, r.examples, r.secs);
    };
    let first = 4u64.min(total);
    let end1 = train(cx, &mut m, &ex, &cfg, &mut st, &cancel, Some(first), &mut log);
    println!("A21 real: first part ended with {end1:?}");
    save_checkpoint(&ckpt, &st, fp, 0).expect("save the checkpoint");
    let mut st2 = load_checkpoint(&ckpt, fp, np, ex.len(), 0).expect("load the checkpoint");
    assert!(state_eq(&st, &st2), "the checkpoint did not give the same state back");
    let end2 = train(cx, &mut m, &ex, &cfg, &mut st2, &cancel, None, &mut log);
    println!("A21 real: second part (resumed from the file) ended with {end2:?}; {:.1} s in all", t_all.elapsed().as_secs_f64());
    assert!(matches!(end2, TrainEnd::Done), "the run did not finish: {end2:?}");
    assert_eq!(st2.step, total);
    let after = eval_loss(cx, &m, &ex, &cfg.head);
    println!("A21 real: loss {before:.4} -> {after:.4} ({})", if after < before { "fell" } else { "did NOT fall: say so, do not hide it" });
    assert!(before.is_finite() && after.is_finite());
    // export
    let gguf_path = out_dir.join("adapter.gguf");
    export_adapter_gguf(&gguf_path, &arch, 16.0, &m.lora, ExpType::F32, 0).expect("the GGUF adapter");
    export_peft(&out_dir.join("peft"), "qwen2.5-0.5b-instruct", 16.0, &m.lora, 0).expect("the PEFT adapter");
    let info = lora_io::inspect_against(&gguf_path, &g, true).expect("the own engine's loader accepts the adapter");
    println!("A21 real: adapter file {} bytes, {} matrices, {} layers, rank {}, alpha {}, warnings {:?}", info.file_bytes, info.tensors, info.layers, info.rank_max, info.alpha, info.warnings);
    // the engine, without and with the adapter, greedy on a training question and on a new one
    let end_id = *mk.end.last().unwrap();
    let plain = crate::native::model::Model::load_with(Path::new(&path), false).expect("engine without adapter");
    let mut with = crate::native::model::Model::load_with(Path::new(&path), false).expect("engine with adapter");
    let skipped = with.attach_lora(&[(gguf_path.clone(), 1.0)]);
    assert!(skipped.is_empty(), "the engine refused the adapter: {skipped:?}");
    for q in ["What is the capital of France?", "What is the largest ocean?"] {
        let prompt = tok.chat_prompt(&[msg("user", q)]);
        let a = greedy(&plain, &prompt, end_id, 24);
        let b = greedy(&with, &prompt, end_id, 24);
        println!("A21 engine, prompt {q:?}\n  without adapter: {:?}\n  with adapter:    {:?}", tok.render_all(&a), tok.render_all(&b));
    }
    println!("A21 real done: the adapter is in {}; judge the text above (the signature {sig:?} is what the data teaches)", out_dir.display());
}
// ---------------------------------------------------------------------------------------------------------------------
// A24-LORAP1: the product interface (`product`) on a synthetic qwen2 file (the one of `native/lora_tests.rs`), no download.
// Planted bugs (`BURITI_PLANT_A24_LORAP1=<n>`, read by `crate::lora_data::plant`):
//   38 a resume ignores the checkpoint file       -> a24_product_trains_resumes_from_its_checkpoint_bit_identically_and_exports
//   39 the adapter is written to another file name -> a24_product_trains_resumes_from_its_checkpoint_bit_identically_and_exports
//   40 the validation loss is never computed       -> a24_product_trains_resumes_from_its_checkpoint_bit_identically_and_exports
// ---------------------------------------------------------------------------------------------------------------------

fn a24_chats(from: usize, n: usize) -> Vec<crate::lora_data::Example> {
    (from..from + n)
        .map(|i| crate::lora_data::Example {
            // a short system message of its own: without one the Qwen2 chat format injects the 68-character default, which this byte-level
            // synthetic vocabulary turns into 68 tokens, and a 96-token context then ends before the first answer
            msgs: vec![
                crate::lora_data::Msg { role: "system".into(), content: "Be brief.".into() },
                crate::lora_data::Msg { role: "user".into(), content: format!("What is {i} plus one?") },
                crate::lora_data::Msg { role: "assistant".into(), content: format!("It is {}.", i + 1) },
            ],
        })
        .collect()
}

fn a24_base(f: &lt::Files) -> std::path::PathBuf {
    let p = f.path("base.gguf");
    lt::write_base(&lt::base_weights("qwen2", 11), lt::F32, "qwen2", &p);
    p
}

fn a24_params() -> product::Params {
    product::Params { rank: 4, alpha: 8.0, lr: 2e-2, epochs: 4, ctx: 96, batch: 2, seed: 3, early_stop: 0 }
}

fn a24_spec(base: &Path, f: &lt::Files, tag: &str) -> product::RunSpec {
    product::RunSpec { model_path: base.to_path_buf(), train: a24_chats(0, 10), valid: a24_chats(10, 3), params: a24_params(), ckpt_path: f.path(&format!("{tag}.ckpt")), ckpt_every: 3, ckpt_layers: false, out_dir: f.path(tag) }
}

#[test]
fn a24_product_supports_inspects_and_finds_the_turn_markers() {
    let f = lt::Files::new("a24inspect");
    let base = a24_base(&f);
    assert_eq!(product::supports(&base), Ok("qwen2".to_string()));
    assert_eq!(product::supports(Path::new("model-00001-of-00002.gguf")), Err("lora_why_split"));
    assert_eq!(product::supports(&f.path("missing.gguf")), Err("lora_why_unreadable"));
    let g = Gguf::open(&base).unwrap();
    let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    let mk = product::turn_markers(&g, &tok).unwrap();
    assert_eq!(mk.end.len(), 1);
    assert_eq!(mk.start[0], tok.lookup_text("<|im_start|>").unwrap());
    assert_eq!(mk.start.len(), 1 + tok.encode_plain("assistant\n").len());
    let ins = product::inspect(&base, &a24_chats(0, 13), &a24_params(), 100).unwrap();
    assert_eq!((ins.arch.as_str(), ins.n_layer, ins.vocab, ins.d, ins.examples), ("qwen2", 2, 259, 64, 13));
    // 2 layers of q (64x64), k and v (64x32), o (64x64), gate, up (64x96) and down (96x64)
    assert_eq!(ins.layer_params, 2 * (2 * 64 * 64 + 2 * 64 * 32 + 3 * 64 * 96));
    assert_eq!(ins.head_params, 259 * 64);
    assert!(ins.tokens > 0 && ins.counted > 0 && ins.counted < ins.tokens, "the mask counts only the answers: {} of {}", ins.counted, ins.tokens);
    assert_eq!((ins.skipped, ins.cut), (0, 0));
    assert_eq!(ins.mem.iter().map(|m| m.0).collect::<Vec<_>>(), vec![96, 64], "the ladder starts at the asked context");
    assert!(ins.mem[0].1 > 0.0 && ins.mem[0].2 > 0.0 && ins.mem[0].1 >= ins.mem[1].1, "{:?}", ins.mem);
    // a context too short for any answer: nothing counts
    let short = product::inspect(&base, &a24_chats(0, 13), &product::Params { ctx: 5, ..a24_params() }, 100).unwrap();
    assert_eq!(short.counted, 0);
    assert_eq!(product::ctx_ladder(1024), vec![1024, 768, 512, 384, 256, 192, 128, 96, 64]);
    assert_eq!(product::ctx_ladder(64), vec![64]);
}

#[test]
fn a24_product_trains_resumes_from_its_checkpoint_bit_identically_and_exports() {
    let f = lt::Files::new("a24run");
    let base = a24_base(&f);
    let never = AtomicBool::new(false);
    // run A: straight through
    let spec_a = a24_spec(&base, &f, "a");
    let mut ups: Vec<product::Update> = Vec::new();
    let end = product::run(&spec_a, &never, &mut |u| ups.push(u.clone())).expect("run A");
    match end {
        product::RunEnd::Done { steps, loss_train, loss_valid, examples, kept: _ } => {
            assert_eq!((steps, examples), (20, 10));
            assert!(loss_train.is_some_and(|l| l.is_finite()) && loss_valid.is_some_and(|l| l.is_finite()), "{loss_train:?} {loss_valid:?}");
        }
        other => panic!("run A did not finish: {other:?}"),
    }
    assert_eq!(ups.first().map(|u| u.phase), Some("loading"));
    assert!(ups.iter().any(|u| u.phase == "saving"));
    let trained: Vec<&product::Update> = ups.iter().filter(|u| u.phase == "training" && u.loss_train.is_some()).collect();
    assert!(trained.windows(2).all(|w| w[0].step <= w[1].step), "the steps never go back");
    assert_eq!(trained.last().unwrap().step, 20);
    assert!((trained.last().unwrap().epoch, trained.last().unwrap().epochs) == (4, 4));
    let fresh = ups.iter().filter(|u| u.valid_fresh && u.loss_valid.is_some()).count();
    assert!(fresh >= 4, "the validation loss is computed at the end of every epoch: {fresh}");
    assert!(ups.iter().any(|u| u.checkpoint), "checkpoints are reported");
    // the mean loss of the steps of the first epoch against the last epoch (the steps, not the checkpoint reports that repeat the last one)
    let per_step: Vec<f64> = trained.iter().filter(|u| !u.checkpoint).map(|u| u.loss_train.unwrap()).collect();
    assert_eq!(per_step.len(), 20, "one report per step");
    let mean = |x: &[f64]| x.iter().sum::<f64>() / x.len() as f64;
    let (first, last) = (mean(&per_step[..5]), mean(&per_step[15..]));
    println!("a24 product run: mean loss of the first epoch {first:.4}, of the last {last:.4}");
    assert!(last < first, "the loss must fall on a toy set it can memorise: {first} -> {last}");
    let adapter_a = spec_a.out_dir.join("adapter.gguf");
    assert!(adapter_a.is_file(), "the adapter is written to out_dir/adapter.gguf");
    let g = Gguf::open(&base).unwrap();
    let info = lora_io::inspect_against(&adapter_a, &g, true).expect("the own engine's loader accepts the adapter");
    assert_eq!((info.rank_max, info.layers), (4, 2));

    // run B: stopped after 7 steps, then resumed from the checkpoint file
    let spec_b = a24_spec(&base, &f, "b");
    let cancel = AtomicBool::new(false);
    let end = product::run(&spec_b, &cancel, &mut |u| {
        if u.phase == "training" && u.step >= 7 {
            cancel.store(true, Ordering::SeqCst);
        }
    })
    .expect("run B");
    assert!(matches!(end, product::RunEnd::Interrupted { step: 7 }), "{end:?}");
    assert!(spec_b.ckpt_path.is_file(), "a stop writes the checkpoint");
    assert!(!spec_b.out_dir.join("adapter.gguf").exists(), "no adapter from a stopped run");
    let mut ups_c: Vec<product::Update> = Vec::new();
    let end = product::run(&spec_b, &never, &mut |u| ups_c.push(u.clone())).expect("run C");
    assert!(matches!(end, product::RunEnd::Done { steps: 20, .. }), "{end:?}");
    let first_training = ups_c.iter().find(|u| u.phase == "training").unwrap();
    assert_eq!(first_training.step, 7, "the resumed run must start from the checkpoint, not from step 0");
    assert_eq!(std::fs::read(&adapter_a).unwrap(), std::fs::read(spec_b.out_dir.join("adapter.gguf")).unwrap(), "a stopped and resumed run gives the very same adapter, bit for bit");

    // a checkpoint of other settings is refused, not used
    let mut other = spec_b.clone();
    other.params.epochs = 5;
    let e = product::run(&other, &never, &mut |_| {}).unwrap_err();
    assert!(e.contains("another run"), "{e}");

    // no answer inside the context, and a model that is not covered: coded errors
    let mut tiny_ctx = a24_spec(&base, &f, "c5");
    tiny_ctx.params.ctx = 5;
    let e = product::run(&tiny_ctx, &never, &mut |_| {}).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_no_answers"), "{e}");
    let mut gone = a24_spec(&base, &f, "gone");
    gone.model_path = f.path("missing.gguf");
    let e = product::run(&gone, &never, &mut |_| {}).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_lora_arch"), "{e}");
}

#[test]
fn a24_product_exports_peft_and_compares_the_base_with_the_adapter() {
    let f = lt::Files::new("a24export");
    let base = a24_base(&f);
    let never = AtomicBool::new(false);
    let mut spec = a24_spec(&base, &f, "x");
    spec.params.epochs = 1;
    product::run(&spec, &never, &mut |_| {}).expect("a short run");
    let adapter = spec.out_dir.join("adapter.gguf");
    // PEFT: a zip with the two files; the configuration carries the rank and the alpha of the run
    let bytes = product::export_peft_zip(&adapter, &base).expect("peft zip");
    let mut z = zip::ZipArchive::new(std::io::Cursor::new(bytes)).expect("a zip");
    let mut names: Vec<String> = z.file_names().map(|n| n.expect("a readable name").to_string()).collect();
    names.sort();
    assert_eq!(names, vec!["adapter_config.json", "adapter_model.safetensors"]);
    let mut cfg = String::new();
    std::io::Read::read_to_string(&mut z.by_name("adapter_config.json").unwrap(), &mut cfg).unwrap();
    let v: serde_json::Value = serde_json::from_str(&cfg).unwrap();
    assert_eq!((v["r"].as_u64(), v["lora_alpha"].as_f64()), (Some(4), Some(8.0)), "{cfg}");
    let mut st = Vec::new();
    std::io::Read::read_to_end(&mut z.by_name("adapter_model.safetensors").unwrap(), &mut st).unwrap();
    let ts = parse_safetensors(&st).expect("safetensors");
    assert!(ts.contains_key("base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"), "{:?}", ts.keys().take(3).collect::<Vec<_>>());
    assert_eq!(ts["base_model.model.model.layers.1.mlp.down_proj.lora_B.weight"].0, vec![64, 4]);
    // the zip of an adapter that does not fit the base is an error, not a broken file
    assert!(product::export_peft_zip(&f.path("missing.gguf"), &base).is_err());
    // compare: greedy, so the same question gives the same two answers twice, each short
    let (a1, b1) = product::compare(&base, &adapter, "What is 3 plus one?", 6, &never).expect("compare");
    let (a2, b2) = product::compare(&base, &adapter, "What is 3 plus one?", 6, &never).expect("compare again");
    assert_eq!((a1.as_str(), b1.as_str()), (a2.as_str(), b2.as_str()), "greedy answers are repeatable");
    assert!(a1.len() < 400 && b1.len() < 400);
    println!("a24 compare: base {a1:?}, adapted {b1:?}");
    // a stopped comparison answers with what it has
    let stop = AtomicBool::new(true);
    let (a3, b3) = product::compare(&base, &adapter, "hi", 6, &stop).expect("a stopped compare");
    assert!(a3.is_empty() && b3.is_empty());
}
}

/// A70-TRAIN: which epoch is exported, the early stop, and both across a pause.
#[cfg(test)]
#[path = "lora_best_tests.rs"]
mod best_tests;

/// A25-LORAARCH: the trainer and the export on more architectures (Llama 3 factors, Gemma 3, Phi-3, Granite 4.2, SmolLM3).
#[cfg(test)]
#[path = "lora_arch_tests.rs"]
mod arch_tests;
