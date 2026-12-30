//! The driver of a tiny from-scratch run (ROADMAP-DEEPSEEK DS-8d, round a72): one text file in, one `deepseek2` GGUF file out.
//!
//! `run(spec, cancel, progress)`: text file -> vocabulary (trained once and kept in the work folder) -> token file (written once) ->
//! shuffled batches -> `Trainer` steps -> a checkpoint every N steps, at a pause and at the end -> a sample of text every N steps
//! (greedy, and drawn with a fixed seed; both through the trainer's own forward) -> the held-out loss -> the final export.
//!
//! **Resuming.** Everything a run needs to continue is in the work folder: `vocab.bin`, `tokens.bin`, `run.json` (what the folder
//! was made from) and `checkpoint.bin` (weights, the two moments, the step and the place in the data). The place in the data is
//! `(epoch, cursor)` of `Batches`, packed into the one number the checkpoint carries (`Trainer::data_cursor`). The samples draw
//! their seed from the run seed and the step, so they need no saved state. A run that was stopped (Ctrl+C, the time limit, low
//! memory, a killed process) and resumed gives the same bits as one that was never stopped, on the same machine.
//!
//! **Guards** (the LoRA trainer is the model): the run is meant to live in a child process (`child.rs`); before it starts the
//! memory it needs is compared with the free memory, and while it runs it stops by itself, with a checkpoint, when the free
//! memory falls under `min_free_mb` or when `max_seconds` have passed. A stop of this kind is not an error: `--resume` continues.
//!
//! Nothing here ever ran with a real text: the sizes and the times of the presets are arithmetic (see `Plan::tiny`, `Plan::small`).

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicBool, Ordering},
    time::Instant,
};

use rayon::prelude::*;
use serde_json::{json, Value};

use super::export::{self, ExportOpts, FloatKind};
use super::model::{Example, Layout, TinyConfig, TinyModel};
use super::optim::{TrainCfg, Trainer};
use super::{tx_plant, Rng};
use crate::tinydata::{self, Batch, Batches, Split, TokenFile, Vocab, VocabOptions};

// ---------------------------------------------------------------------------------------------------------------------
// The plan of a run: the size of the model and how it is trained
// ---------------------------------------------------------------------------------------------------------------------

/// Everything that fixes the path of a run except the text and the seed.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Plan {
    /// "tiny", "small", or "custom" (the tests)
    pub name: String,
    /// the shape; `n_vocab` is replaced by the size of the trained vocabulary and `n_ctx` is the sequence length
    pub model: TinyConfig,
    /// the size asked of the vocabulary trainer (it stops earlier when the text has no more pairs to merge)
    pub vocab_size: usize,
    /// sequences per micro-batch
    pub batch: usize,
    /// optimizer steps when the caller gives none
    pub steps: u64,
    pub lr: f32,
    pub accum: usize,
    pub grad_slots: usize,
    pub ckpt_every: u64,
    pub eval_every: u64,
    pub sample_every: u64,
    /// at most this many held-out batches per evaluation
    pub eval_batches: usize,
    /// tokens of a sample
    pub sample_tokens: usize,
    /// documents per 10 000 that are kept out of the training
    pub heldout_per_10k: u32,
    /// the vocabulary is trained on at most this many bytes of the text (0 = all)
    pub vocab_max_bytes: u64,
}

impl Plan {
    /// About 0.35 million parameters with its full vocabulary of 1024 tokens: 4 layers (the first one dense), hidden 64, 4 heads, a
    /// low-rank query, 4 routed experts and 1 shared, 2 used; sequences of 64 tokens, 16 per step, 300 steps.
    ///
    /// Every matrix has rows of a multiple of 32 values, so a Q8_0 copy of the file has no float fallback (`export::q8_ready`).
    ///
    /// **Time, by arithmetic only (never measured):** `forward_macs_per_token` gives about 0.31 million multiply-adds for the
    /// forward of a token, about three times that with the backward; a step is 16 x 64 = 1024 tokens, so about 0.95 thousand
    /// million multiply-adds. At the 1 thousand million per second and core that the overfit test of this module also assumes,
    /// on 2 cores: about half a second per step, 300 steps in 2 to 3 minutes, plus three evaluations and samples (seconds).
    pub(crate) fn tiny() -> Plan {
        let model = TinyConfig {
            n_vocab: 1024,
            n_ctx: 64,
            n_layer: 4,
            n_dense: 1,
            n_embd: 64,
            n_head: 4,
            qk_nope: 32,
            qk_rope: 8,
            v_head: 16,
            kv_rank: 32,
            q_rank: 32,
            n_ff: 128,
            n_expert: 4,
            n_expert_used: 2,
            n_shared: 1,
            n_ff_exp: 64,
            moe_norm: false,
            moe_scale: 1.0,
            tied: true,
            eps: 1e-6,
            rope_base: 10000.0,
        };
        Plan { name: "tiny".to_string(), model, vocab_size: 1024, batch: 16, steps: 300, lr: 3e-3, accum: 1, grad_slots: 4, ckpt_every: 50, eval_every: 100, sample_every: 100, eval_batches: 8, sample_tokens: 48, heldout_per_10k: 500, vocab_max_bytes: 64 << 20, }
    }

    /// The model of the roadmap, about 25.6 million parameters with a vocabulary of 4096 tokens: 6 layers (the first one dense),
    /// hidden 384, 6 heads, MLA with a latent of 128, 8 routed experts and 1 shared, 2 used; sequences of 256 tokens, 8 per step.
    ///
    /// **Time and memory, by arithmetic only (never measured):** about 13 million multiply-adds for the forward of a token, 40
    /// million with the backward; a step is 2048 tokens, about 80 thousand million multiply-adds: around 40 seconds per step on 2
    /// cores at the same assumed rate, so the 2000 default steps are about a day, and a model that writes simple stories needs many
    /// times that. Memory: 4 bytes x 25.6 million x (weights + two moments + two gradient slots + the sum) is about 0.6 GB, plus
    /// 0.3 GB while a checkpoint is written; a checkpoint file is 0.3 GB.
    pub(crate) fn small() -> Plan {
        let model = TinyConfig {
            n_vocab: 4096,
            n_ctx: 256,
            n_layer: 6,
            n_dense: 1,
            n_embd: 384,
            n_head: 6,
            qk_nope: 64,
            qk_rope: 32,
            v_head: 64,
            kv_rank: 128,
            q_rank: 192,
            n_ff: 1024,
            n_expert: 8,
            n_expert_used: 2,
            n_shared: 1,
            n_ff_exp: 384,
            moe_norm: false,
            moe_scale: 1.0,
            tied: true,
            eps: 1e-6,
            rope_base: 10000.0,
        };
        Plan { name: "small".to_string(), model, vocab_size: 4096, batch: 8, steps: 2000, lr: 1e-3, accum: 1, grad_slots: 2, ckpt_every: 50, eval_every: 100, sample_every: 100, eval_batches: 4, sample_tokens: 64, heldout_per_10k: 100, vocab_max_bytes: 64 << 20, }
    }

    pub(crate) fn by_name(name: &str) -> Option<Plan> {
        match name {
            "tiny" => Some(Plan::tiny()),
            "small" => Some(Plan::small()),
            _ => None,
        }
    }

    /// Tokens of one sequence.
    pub(crate) fn seq(&self) -> usize {
        self.model.n_ctx
    }

    fn check(&self) -> Result<(), String> {
        if self.batch == 0 || self.steps == 0 || self.accum == 0 || self.grad_slots == 0 || self.seq() < 2 || self.vocab_size < tinydata_min_vocab() {
            return Err("the plan of the run is not valid".to_string());
        }
        Ok(())
    }

    /// The model shape for a vocabulary of `n_vocab` tokens.
    pub(crate) fn model_cfg(&self, n_vocab: usize) -> TinyConfig {
        let mut c = self.model.clone();
        c.n_vocab = n_vocab;
        c
    }

    /// The training settings for `steps` optimizer steps.
    pub(crate) fn train_cfg(&self, steps: u64) -> TrainCfg {
        let mut t = TrainCfg::basic(steps);
        t.lr = self.lr;
        t.accum = self.accum;
        t.grad_slots = self.grad_slots;
        t
    }
}

/// The smallest vocabulary of `tinydata`: the 256 bytes and the two text marks.
fn tinydata_min_vocab() -> usize {
    258
}

/// Multiply-adds of the FORWARD of one token inside a sequence of `t` tokens (the attention is counted at the middle position).
/// The backward costs about twice the forward, so a training token is about three times this. An estimate for the time shown before
/// a run starts, nothing else.
pub(crate) fn forward_macs_per_token(c: &TinyConfig, t: usize) -> f64 {
    let (e, nh, qh, vh, r) = (c.n_embd, c.n_head, c.q_head(), c.v_head, c.kv_rank);
    let q = if c.q_rank > 0 { e * c.q_rank + c.q_rank * nh * qh } else { e * nh * qh };
    let kv = e * (r + c.qk_rope);
    // the trainer builds the keys and the values of every head from the latent (the expanded form of MLA)
    let up = nh * r * (c.qk_nope + vh);
    let attn = (t / 2).max(1) * nh * (qh + vh);
    let wo = nh * vh * e;
    let dense = 3 * e * c.n_ff;
    let moe = c.n_expert * e + c.n_expert_used * 3 * e * c.n_ff_exp + 3 * e * c.n_ff_exp * c.n_shared;
    let layers = c.n_layer * (q + kv + up + attn + wo) + c.n_dense * dense + (c.n_layer - c.n_dense.min(c.n_layer)) * moe;
    (layers + c.n_vocab * e) as f64
}

/// The rate the estimates assume, multiply-adds per second and core. Never measured for this trainer.
pub(crate) const ASSUMED_MACS_PER_SECOND_PER_CORE: f64 = 1.0e9;

/// Seconds of `steps` training steps of this plan on `cores` cores, by the arithmetic above.
pub(crate) fn estimate_seconds(p: &Plan, steps: u64, cores: usize) -> f64 {
    let per_token = 3.0 * forward_macs_per_token(&p.model, p.seq());
    let tokens = (p.batch * p.accum * p.seq()) as f64;
    let used = cores.clamp(1, p.grad_slots.max(1)) as f64;
    per_token * tokens * steps as f64 / (ASSUMED_MACS_PER_SECOND_PER_CORE * used)
}

/// Bytes of memory a run of this shape needs: the weights, the two moments of AdamW, one gradient per slot and their sum (4 bytes
/// per parameter each), the bytes of a checkpoint while it is written (12 per parameter) and a rough figure for the activations
/// that the backward keeps for the sequences computed at the same time.
pub(crate) fn estimate_memory(c: &TinyConfig, grad_slots: usize) -> u64 {
    let n = Layout::new(c).n_params as u64;
    let slots = grad_slots.max(1) as u64;
    let t = c.n_ctx as u64;
    let per_layer = t * (16 * c.n_embd as u64 + 4 * c.n_head as u64 * (c.q_head() + c.v_head) as u64 + 8 * c.n_ff.max(c.n_ff_exp * (c.n_expert_used + c.n_shared)) as u64) + c.n_head as u64 * t * t;
    let tape = 4 * slots * (c.n_layer as u64 * per_layer + t * c.n_vocab as u64 * 2);
    4 * n * (4 + slots) + 12 * n + tape
}

// ---------------------------------------------------------------------------------------------------------------------
// The job
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Spec {
    /// the text to learn from
    pub text: PathBuf,
    /// the folder of the run: vocabulary, token file, checkpoint
    pub work: PathBuf,
    /// the GGUF file written at the end
    pub out: PathBuf,
    pub plan: Plan,
    /// optimizer steps; 0 = the plan's (a resumed run: the number it was started with)
    pub steps: u64,
    pub seed: u64,
    /// continue the checkpoint of the work folder
    pub resume: bool,
    /// write the matrices as F16 instead of F32
    pub f16: bool,
    /// stop with a checkpoint after this many seconds (0 = no limit)
    pub max_seconds: u64,
    /// stop with a checkpoint when the free memory falls under this (0 = never look)
    pub min_free_mb: u64,
    /// threads of the run (0 = the pool as it is)
    pub threads: usize,
}

impl Spec {
    pub(crate) fn new(text: &Path, work: &Path, out: &Path, plan: Plan) -> Spec {
        Spec { text: text.to_path_buf(), work: work.to_path_buf(), out: out.to_path_buf(), plan, steps: 0, seed: 1, resume: false, f16: false, max_seconds: 0, min_free_mb: 1024, threads: 0 }
    }
}

/// What the driver tells while it works.
#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Update {
    /// "vocabulary", "tokenizing", "training" or "exporting"; `done` of `total` bytes of text (0 of 0 when there is nothing to count)
    Phase { phase: &'static str, done: u64, total: u64 },
    Step(StepInfo),
    Sample { step: u64, greedy: String, sampled: String },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct StepInfo {
    pub step: u64,
    pub total: u64,
    /// mean loss per token of the step (before its update)
    pub loss: f64,
    /// the last held-out loss, when the text has a held-out part and one was computed
    pub heldout: Option<f64>,
    pub lr: f32,
    pub grad_norm: f64,
    pub tokens_per_s: f64,
    /// seconds left at the pace of this session
    pub eta_s: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum RunEnd {
    Done(Done),
    /// stopped with a checkpoint at `step`; `reason` is "cancelled", "time limit" or "low memory"
    Interrupted { step: u64, reason: &'static str },
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Done {
    pub steps: u64,
    /// the loss of the last step (not a number when this session did no step)
    pub loss: f64,
    pub heldout: Option<f64>,
    pub out: PathBuf,
    pub params: usize,
    pub bytes: u64,
    pub vocab: usize,
}

pub(crate) fn vocab_path(work: &Path) -> PathBuf {
    work.join("vocab.bin")
}
pub(crate) fn tokens_path(work: &Path) -> PathBuf {
    work.join("tokens.bin")
}
pub(crate) fn checkpoint_path(work: &Path) -> PathBuf {
    work.join("checkpoint.bin")
}
pub(crate) fn stamp_path(work: &Path) -> PathBuf {
    work.join("run.json")
}

/// What a work folder was made from. A resumed run must match it; a new run reuses the vocabulary and the token file when the
/// data part matches.
#[derive(Clone, Debug, PartialEq)]
struct Stamp {
    text_bytes: u64,
    text_modified: u64,
    vocab_size: usize,
    heldout_per_10k: u32,
    vocab_max_bytes: u64,
    plan: String,
    seed: u64,
    steps: u64,
    batch: usize,
    seq: usize,
}

impl Stamp {
    fn same_data(&self, o: &Stamp) -> bool {
        self.text_bytes == o.text_bytes && self.text_modified == o.text_modified && self.vocab_size == o.vocab_size && self.heldout_per_10k == o.heldout_per_10k && self.vocab_max_bytes == o.vocab_max_bytes
    }
    fn to_json(&self) -> Value {
        json!({ "v": 1, "text_bytes": self.text_bytes, "text_modified": self.text_modified, "vocab_size": self.vocab_size, "heldout_per_10k": self.heldout_per_10k, "vocab_max_bytes": self.vocab_max_bytes, "plan": self.plan, "seed": self.seed, "steps": self.steps, "batch": self.batch, "seq": self.seq })
    }
    fn from_json(v: &Value) -> Option<Stamp> {
        if v.get("v").and_then(Value::as_u64) != Some(1) {
            return None;
        }
        let u = |k: &str| v.get(k).and_then(Value::as_u64);
        Some(Stamp {
            text_bytes: u("text_bytes")?,
            text_modified: u("text_modified")?,
            vocab_size: u("vocab_size")? as usize,
            heldout_per_10k: u32::try_from(u("heldout_per_10k")?).ok()?,
            vocab_max_bytes: u("vocab_max_bytes")?,
            plan: v.get("plan").and_then(Value::as_str)?.to_string(),
            seed: u("seed")?,
            steps: u("steps")?,
            batch: u("batch")? as usize,
            seq: u("seq")? as usize,
        })
    }
    fn read(work: &Path) -> Option<Stamp> {
        let text = std::fs::read_to_string(stamp_path(work)).ok()?;
        Stamp::from_json(&serde_json::from_str(&text).ok()?)
    }
    fn write(&self, work: &Path) -> Result<(), String> {
        std::fs::write(stamp_path(work), self.to_json().to_string()).map_err(|e| format!("could not write into the folder of the run: {e}"))
    }
}

/// `(epoch, cursor)` of the batches in the one number a checkpoint carries: the epoch in the high half. The cursor is a number of
/// sequences, which `Batches` keeps under 2^32.
pub(crate) fn pack_position(epoch: u64, cursor: u64) -> u64 {
    // planted defect 7: the epoch is forgotten
    if tx_plant(7) {
        return cursor & 0xFFFF_FFFF;
    }
    (epoch << 32) | (cursor & 0xFFFF_FFFF)
}

pub(crate) fn unpack_position(x: u64) -> (u64, u64) {
    (x >> 32, x & 0xFFFF_FFFF)
}

/// The rows of a batch as the examples the trainer reads.
pub(crate) fn examples(b: &Batch) -> Vec<Example> {
    (0..b.rows).map(|r| Example { tokens: b.inputs[r * b.seq..(r + 1) * b.seq].to_vec(), targets: b.targets[r * b.seq..(r + 1) * b.seq].to_vec() }).collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// Held-out loss and samples
// ---------------------------------------------------------------------------------------------------------------------

/// The mean loss per token over the first `max_batches` batches of the held-out part, in file order. `None` when the text has no
/// held-out part long enough for one sequence. The losses of the sequences are computed on the pool and summed in order.
pub(crate) fn heldout_loss(model: &TinyModel<f32>, tokens: &Path, vocab: &Vocab, seq: usize, batch: usize, max_batches: usize) -> Result<Option<f64>, String> {
    let file = TokenFile::open(tokens, vocab)?;
    // planted defect 10: the training part is measured instead
    let split = if tx_plant(10) { Split::Train } else { Split::HeldOut };
    let mut it = match Batches::in_order(file, split, seq, batch) {
        Ok(b) => b,
        Err(_) => return Ok(None),
    };
    let (mut sum, mut n) = (0f64, 0usize);
    for _ in 0..max_batches {
        let Some(b) = it.next_batch()? else { break };
        let ex = examples(&b);
        let losses: Vec<f64> = ex.par_iter().map(|e| model.loss_grad(e, 1.0f32, None)).collect();
        for l in losses {
            sum += l;
        }
        n += b.rows * b.seq;
    }
    Ok(if n == 0 { None } else { Some(sum / n as f64) })
}

/// How the next token of a sample is chosen.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Pick {
    /// the most likely token (the lowest id on a tie)
    Greedy,
    /// drawn from the `top_k` most likely tokens at `temperature`, with a generator started from `seed`
    Seeded { seed: u64, temperature: f64, top_k: usize },
}

/// Up to `n` tokens written by the model after the beginning-of-text mark, through the trainer's own forward (the whole sequence is
/// computed again for every token: fine for a sample). Stops at an end or a beginning of text and at the model's sequence length.
pub(crate) fn sample_ids(model: &TinyModel<f32>, bos: u32, eos: u32, n: usize, pick: Pick) -> Vec<u32> {
    let v = model.cfg.n_vocab;
    let mut seq: Vec<u32> = vec![bos];
    let mut rng = match pick {
        Pick::Seeded { seed, .. } => Some(Rng::new(seed)),
        Pick::Greedy => None,
    };
    while seq.len() <= n && seq.len() < model.cfg.n_ctx {
        let tape = model.forward(&seq);
        let row = &tape.logits[(seq.len() - 1) * v..seq.len() * v];
        let id = match pick {
            Pick::Greedy => {
                let mut best = 0usize;
                for (i, &x) in row.iter().enumerate() {
                    // planted defect 12: the least likely token
                    let better = if tx_plant(12) { x < row[best] } else { x > row[best] };
                    if better {
                        best = i;
                    }
                }
                best as u32
            }
            Pick::Seeded { temperature, top_k, .. } => {
                let mut order: Vec<usize> = (0..v).collect();
                order.sort_by(|&a, &b| row[b].partial_cmp(&row[a]).unwrap_or(std::cmp::Ordering::Equal).then(a.cmp(&b)));
                order.truncate(top_k.clamp(1, v));
                let temp = if temperature > 0.0 { temperature } else { 1.0 };
                let top = row[order[0]] as f64;
                let w: Vec<f64> = order.iter().map(|&i| ((row[i] as f64 - top) / temp).exp()).collect();
                let total: f64 = w.iter().sum();
                // 53 random bits as a number in [0, 1)
                let u = rng.as_mut().map(|r| (r.next() >> 11) as f64 / 9_007_199_254_740_992.0).unwrap_or(0.0) * total;
                let mut acc = 0f64;
                let mut chosen = order[order.len() - 1];
                for (k, &i) in order.iter().enumerate() {
                    acc += w[k];
                    if u < acc {
                        chosen = i;
                        break;
                    }
                }
                chosen as u32
            }
        };
        if id == eos || id == bos {
            break;
        }
        seq.push(id);
    }
    seq.split_off(1)
}

/// The seed of the drawn sample of a step: the run seed and the step, nothing else (so a resumed run draws the same text).
pub(crate) fn sample_seed(seed: u64, step: u64) -> u64 {
    let s = seed ^ step.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0x5A17_E5ED;
    // planted defect 8: the seed also depends on how many samples this process already drew
    if tx_plant(8) {
        static CALLS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        return s.wrapping_add(CALLS.fetch_add(1, Ordering::SeqCst).wrapping_mul(0x1234_5678_9ABC_DEF1));
    }
    s
}

/// The two sample texts of a step: greedy, and drawn (temperature 0.8, the 40 most likely tokens). Bytes that are not UTF-8 are
/// shown as the replacement character.
pub(crate) fn sample_texts(model: &TinyModel<f32>, vocab: &Vocab, n: usize, seed: u64, step: u64) -> (String, String) {
    let text = |ids: &[u32]| String::from_utf8_lossy(&vocab.decode(ids)).into_owned();
    let greedy = sample_ids(model, vocab.bos(), vocab.eos(), n, Pick::Greedy);
    let drawn = sample_ids(model, vocab.bos(), vocab.eos(), n, Pick::Seeded { seed: sample_seed(seed, step), temperature: 0.8, top_k: 40 });
    (text(&greedy), text(&drawn))
}

// ---------------------------------------------------------------------------------------------------------------------
// The driver
// ---------------------------------------------------------------------------------------------------------------------

fn text_identity(text: &Path) -> Result<(u64, u64), String> {
    let md = std::fs::metadata(text).map_err(|e| format!("cannot open the text file: {e}"))?;
    if !md.is_file() {
        return Err("the text must be a file".to_string());
    }
    if md.len() == 0 {
        return Err("the text file is empty".to_string());
    }
    let modified = md.modified().ok().and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok()).map(|d| d.as_secs()).unwrap_or(0);
    Ok((md.len(), modified))
}

/// Free memory in bytes; 0 = unknown.
fn free_memory() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    crate::memavail::available_bytes(&sys)
}

/// True when the free memory is known and under `min_free_mb`.
fn memory_is_low(min_free_mb: u64) -> bool {
    let free = free_memory();
    free > 0 && free < (min_free_mb << 20)
}

/// The vocabulary and the token file of the work folder: the ones already there when they were made from this text with these
/// settings, else made now.
fn prepare_data(spec: &Spec, stamp: &Stamp, have_checkpoint: bool, on: &mut dyn FnMut(&Update)) -> Result<Vocab, String> {
    let (vp, tp) = (vocab_path(&spec.work), tokens_path(&spec.work));
    let old = Stamp::read(&spec.work);
    if old.as_ref().is_some_and(|o| o.same_data(stamp)) {
        if let Ok(vocab) = Vocab::load(&vp) {
            if TokenFile::open(&tp, &vocab).is_ok() {
                return Ok(vocab);
            }
        }
    }
    if have_checkpoint {
        // the checkpoint was trained on other tokens than the ones that would be made now
        return Err("the text file changed (or the vocabulary and the token file of this run are gone) since the run started; it cannot be resumed. Start a new run with another output file".to_string());
    }
    let layout = tinydata::detect_layout(&spec.text)?;
    let total = stamp.text_bytes;
    let mut last = Instant::now();
    on(&Update::Phase { phase: "vocabulary", done: 0, total });
    let o = VocabOptions { vocab_size: spec.plan.vocab_size, min_count: 2, max_bytes: spec.plan.vocab_max_bytes, heldout_per_10k: spec.plan.heldout_per_10k };
    let vocab = tinydata::train_vocab(&spec.text, &layout, &o, &mut |bytes: u64| {
        if last.elapsed().as_millis() >= 500 {
            last = Instant::now();
            on(&Update::Phase { phase: "vocabulary", done: bytes, total });
        }
    })?;
    vocab.save(&vp)?;
    let mut last = Instant::now();
    on(&Update::Phase { phase: "tokenizing", done: 0, total });
    tinydata::tokenize_file(&spec.text, &layout, &vocab, &tp, spec.plan.heldout_per_10k, &mut |bytes: u64| {
        if last.elapsed().as_millis() >= 500 {
            last = Instant::now();
            on(&Update::Phase { phase: "tokenizing", done: bytes, total });
        }
    })?;
    Ok(vocab)
}

/// Runs (or continues) a job to its end, to a cancel or to one of its limits. See the top of this file.
pub(crate) fn run(spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
    spec.plan.check()?;
    let (text_bytes, text_modified) = text_identity(&spec.text)?;
    if spec.out.exists() {
        return Err(format!("The output file already exists: {}", spec.out.display()));
    }
    std::fs::create_dir_all(&spec.work).map_err(|e| format!("could not create the folder of the run: {e}"))?;
    let ckpt = checkpoint_path(&spec.work);
    let have_checkpoint = ckpt.exists();
    let old = Stamp::read(&spec.work);
    let steps = if spec.resume {
        if !have_checkpoint {
            return Err(format!("there is no run to resume in {}", spec.work.display()));
        }
        let Some(o) = old.as_ref() else {
            return Err(format!("the folder {} has a checkpoint but not the description of its run; it cannot be resumed", spec.work.display()));
        };
        if spec.steps != 0 && spec.steps != o.steps {
            return Err(format!("this run was started with {} steps and its learning-rate schedule depends on that number; resume it without another number of steps", o.steps));
        }
        if o.plan != spec.plan.name || o.seed != spec.seed || o.batch != spec.plan.batch || o.seq != spec.plan.seq() {
            return Err(format!("the run in {} was started with other settings (size {}, seed {}); resume it with the same ones", spec.work.display(), o.plan, o.seed));
        }
        o.steps
    } else {
        if have_checkpoint {
            return Err(format!("the folder {} already holds a run; continue it with --resume or choose another output file", spec.work.display()));
        }
        if spec.steps != 0 {
            spec.steps
        } else {
            spec.plan.steps
        }
    };
    let stamp = Stamp { text_bytes, text_modified, vocab_size: spec.plan.vocab_size, heldout_per_10k: spec.plan.heldout_per_10k, vocab_max_bytes: spec.plan.vocab_max_bytes, plan: spec.plan.name.clone(), seed: spec.seed, steps, batch: spec.plan.batch, seq: spec.plan.seq() };

    let vocab = prepare_data(spec, &stamp, have_checkpoint, on)?;
    stamp.write(&spec.work)?;
    let tokens = tokens_path(&spec.work);

    let cfg = spec.plan.model_cfg(vocab.len());
    cfg.engine_loadable()?;
    export::llama_cpp_loadable(&cfg)?;
    let tcfg = spec.plan.train_cfg(steps);
    if spec.min_free_mb > 0 {
        let (need, free) = (estimate_memory(&cfg, tcfg.grad_slots), free_memory());
        if free > 0 && need + (spec.min_free_mb << 20) > free {
            return Err(format!("this size needs about {} MB of memory and {} MB are free (with {} MB kept free for the rest of the computer); close other programs or choose a smaller size", need >> 20, free >> 20, spec.min_free_mb));
        }
    }

    let (seq, batch) = (spec.plan.seq(), spec.plan.batch);
    let mut trainer = if spec.resume {
        match Trainer::load(cfg.clone(), tcfg.clone(), &ckpt) {
            Ok(t) => t,
            // planted defect 9: a checkpoint that does not load is replaced by a new run without a word
            Err(_) if tx_plant(9) => Trainer::new(TinyModel::init(cfg.clone(), spec.seed)?, tcfg.clone())?,
            Err(e) => return Err(e),
        }
    } else {
        Trainer::new(TinyModel::init(cfg.clone(), spec.seed)?, tcfg.clone())?
    };
    let train_tokens = TokenFile::open(&tokens, &vocab)?;
    let n_train = train_tokens.len(Split::Train);
    let mut train = Batches::shuffled(train_tokens, Split::Train, seq, batch, spec.seed).map_err(|e| format!("{e} (the text gives {n_train} training tokens; this size needs at least {})", batch * seq + 1))?;
    // planted defect 6: a resumed run starts the data again from its beginning
    if spec.resume && !tx_plant(6) {
        let (epoch, cursor) = unpack_position(trainer.data_cursor);
        train.set_position(epoch, cursor)?;
    }
    // planted defect 11: the file that is written at the end holds the weights the run started with
    let first_weights: Option<Vec<f32>> = if tx_plant(11) { Some(trainer.model.p.clone()) } else { None };

    on(&Update::Phase { phase: "training", done: 0, total: 0 });
    let t0 = Instant::now();
    let first_step = trainer.adam.step;
    let mut heldout: Option<f64> = None;
    let mut last_loss = f64::NAN;
    while !trainer.done() {
        let step_now = trainer.adam.step;
        let stop: Option<&'static str> = if cancel.load(Ordering::SeqCst) {
            Some("cancelled")
        } else if spec.max_seconds > 0 && t0.elapsed().as_secs() >= spec.max_seconds {
            Some("time limit")
        } else if spec.min_free_mb > 0 && step_now % 16 == 0 && step_now != first_step && memory_is_low(spec.min_free_mb) {
            Some("low memory")
        } else {
            None
        };
        if let Some(reason) = stop {
            trainer.save(&ckpt)?;
            return Ok(RunEnd::Interrupted { step: step_now, reason });
        }
        let ts = Instant::now();
        let log = loop {
            let Some(b) = train.next_batch()? else {
                return Err("the training data ended unexpectedly".to_string());
            };
            if let Some(log) = trainer.micro_step(&examples(&b))? {
                break log;
            }
        };
        let (epoch, cursor) = train.position();
        trainer.data_cursor = pack_position(epoch, cursor);
        last_loss = log.loss;
        let last = trainer.done();
        if log.step % spec.plan.eval_every.max(1) == 0 || last {
            heldout = heldout_loss(&trainer.model, &tokens, &vocab, seq, batch, spec.plan.eval_batches)?;
        }
        if log.step % spec.plan.ckpt_every.max(1) == 0 || last {
            trainer.save(&ckpt)?;
        }
        let done_here = (log.step - first_step).max(1) as f64;
        let eta_s = (steps.saturating_sub(log.step)) as f64 * t0.elapsed().as_secs_f64() / done_here;
        let tokens_per_s = log.tokens as f64 / ts.elapsed().as_secs_f64().max(1e-9);
        on(&Update::Step(StepInfo { step: log.step, total: steps, loss: log.loss, heldout, lr: log.lr, grad_norm: log.grad_norm, tokens_per_s, eta_s }));
        if log.step % spec.plan.sample_every.max(1) == 0 || last {
            let (greedy, sampled) = sample_texts(&trainer.model, &vocab, spec.plan.sample_tokens, spec.seed, log.step);
            on(&Update::Sample { step: log.step, greedy, sampled });
        }
    }
    // a run that was already complete when it was resumed has no held-out number of this session yet
    if heldout.is_none() {
        heldout = heldout_loss(&trainer.model, &tokens, &vocab, seq, batch, spec.plan.eval_batches)?;
    }
    trainer.save(&ckpt)?;

    on(&Update::Phase { phase: "exporting", done: 0, total: 0 });
    if let Some(p) = first_weights {
        trainer.model.p = p;
    }
    let name = spec.out.file_stem().map(|s| s.to_string_lossy().to_string()).filter(|s| !s.is_empty()).unwrap_or_else(|| "tiny-deepseek".to_string());
    let opts = ExportOpts { float: if spec.f16 { FloatKind::F16 } else { FloatKind::F32 }, name };
    let rep = export::export(&trainer.model, &vocab, &spec.out, &opts)?;
    Ok(RunEnd::Done(Done { steps: trainer.adam.step, loss: last_loss, heldout, out: spec.out.clone(), params: rep.params, bytes: rep.bytes, vocab: vocab.len() }))
}

// ---------------------------------------------------------------------------------------------------------------------
// The job as JSON (the child process reads it)
// ---------------------------------------------------------------------------------------------------------------------

pub(crate) fn spec_to_json(s: &Spec) -> Value {
    json!({
        "v": 1,
        "text": s.text.to_string_lossy(), "work": s.work.to_string_lossy(), "out": s.out.to_string_lossy(),
        "size": s.plan.name, "steps": s.steps, "seed": s.seed, "resume": s.resume, "f16": s.f16,
        "max_seconds": s.max_seconds, "min_free_mb": s.min_free_mb, "threads": s.threads,
    })
}

/// Only the two named sizes travel as JSON: a custom plan exists in the tests, in one process.
pub(crate) fn spec_from_json(v: &Value) -> Result<Spec, String> {
    let bad = |what: &str| format!("the job of the tiny training process is unreadable ({what})");
    if v.get("v").and_then(Value::as_u64) != Some(1) {
        return Err(bad("version"));
    }
    let path = |k: &str| v.get(k).and_then(Value::as_str).filter(|s| !s.is_empty()).map(PathBuf::from).ok_or_else(|| bad(k));
    let num = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| bad(k));
    let flag = |k: &str| v.get(k).and_then(Value::as_bool).unwrap_or(false);
    let plan = v.get("size").and_then(Value::as_str).and_then(Plan::by_name).ok_or_else(|| bad("size"))?;
    Ok(Spec {
        text: path("text")?,
        work: path("work")?,
        out: path("out")?,
        plan,
        steps: num("steps")?,
        seed: num("seed")?,
        resume: flag("resume"),
        f16: flag("f16"),
        max_seconds: v.get("max_seconds").and_then(Value::as_u64).unwrap_or(0),
        min_free_mb: v.get("min_free_mb").and_then(Value::as_u64).unwrap_or(1024),
        threads: v.get("threads").and_then(Value::as_u64).unwrap_or(0) as usize,
    })
}
