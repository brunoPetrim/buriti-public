//! A56-GRPO (DS-4 of `docs/ROADMAP-DEEPSEEK.md`, ROADMAP 121): the policy of `crate::grpo` over the LoRA trainer and the own engine.
//! Child module of `lora_train` (it reaches the private pieces: the trainer's model, the layer forward and backward, the optimizer, the export).
//!
//! What is here:
//! - THE HOOK is in `lora_p1.rs` (`head_masked_w`, `LossPlan::weights`): the gradient of counted position `o` is `weights[o] * (p - onehot) / n`.
//!   `crate::grpo::update::ce_weights` turns the GRPO coefficients `d loss / d logp` into those weights, so ONE backward of the trainer gives the
//!   gradient of `sum_t coef_t * logp_t` (the GRPO loss) with respect to the LoRA matrices.
//! - [`Gen`]: what writes the answers (the own engine in production, a script in the tests).
//! - [`RealPolicy`]: `Sampler` and `Policy` of the GRPO loop. `sample_group` writes G answers with `Gen` at the temperature of the run and
//!   computes, with the TRAINER's float forward, the log-probability of every sampled token under the current adapter and under the reference
//!   (the adapter switched off: scale 0); `apply` takes one AdamW step on the weighted gradient. The temperature is applied the way the trainer
//!   applies Granite's `logit_scale` (the head sees `hidden / T`, the gradient comes back through the same factor), so the policy that is
//!   trained is exactly the distribution the answers were drawn from, up to the int8 noise of the engine's activations.
//! - [`run_real`]: the body of the child process (`--grpo-child`): opens the model twice (trainer view and engine), runs the loop, writes
//!   `adapter.gguf` into a NEW folder.
//!
//! Proof (tests in `lora_grpo_tests.rs`, no model file): weights absent = the old head bit for bit, weights all 1 = the same bits, weights
//! from `ce_weights` = a finite-difference check of `sum coef * logp` on a tiny two-layer model (with a temperature other than 1), the reference
//! policy is the adapter switched off, the gradient accumulator is reset, the sampler of the engine and the whole loop over a scripted `Gen`.
//! NOT covered: no real model was run; the engine sampler and the adapter swap through `attach_lora` were not run.

use super::*;
use crate::grpo::{
    reward::Task,
    update::ce_weights,
    spec::{RunEnd, Spec, Update},
    Policy, Sample, Sampler, StepStat, WeightedAnswer,
};
use crate::grpo::child::ChildFlags;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, Instant};

/// The error of a run that was cancelled in the middle of a step (the child turns it into an `interrupted` end).
const CANCELLED: &str = "cancelled";

/// Writes the answers. The engine in production; a script in the tests.
trait Gen {
    /// The token ids of the chat prompt for `prompt` (the generation prompt of the model's template included).
    fn prompt_ids(&self, prompt: &str) -> Vec<u32>;
    /// The text of some generated tokens.
    fn text_of(&self, ids: &[u32]) -> String;
    /// The end-of-turn token (counted in the loss; the text does not show it).
    fn end_id(&self) -> u32;
    /// From now on the answers are written with the adapter of `m` (called after every optimizer step, before the next sampling).
    fn use_adapter(&mut self, m: &TModel) -> Result<(), String>;
    /// At most `max_new` tokens drawn at `temperature`, the end-of-turn token last when it was drawn.
    /// `stop` is looked at between tokens: when it says true the call returns `Err(CANCELLED)`.
    fn generate(&mut self, prompt: &[u32], max_new: usize, temperature: f64, rng: &mut Rng, stop: &dyn Fn() -> bool) -> Result<Vec<u32>, String>;
}

/// One token drawn from `softmax(logits / temperature)`; `u` is a uniform number in [0, 1) (a parameter so that a test can choose it).
fn sample_token(logits: &[f32], temperature: f64, u: f64) -> u32 {
    let inv = 1.0 / temperature.max(1e-6);
    let mx = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max) as f64;
    let sum: f64 = logits.iter().map(|&l| ((l as f64 - mx) * inv).exp()).sum();
    let target = u.clamp(0.0, 1.0 - 1e-12) * sum;
    let mut acc = 0.0;
    for (i, &l) in logits.iter().enumerate() {
        acc += ((l as f64 - mx) * inv).exp();
        if acc > target {
            return i as u32;
        }
    }
    (logits.len().saturating_sub(1)) as u32
}

fn uniform(rng: &mut Rng) -> f64 {
    (rng.next() >> 11) as f64 / (1u64 << 53) as f64
}

// ---------------------------------------------------------------------------------------------------------------------
// The trainer's view of one answer: log-probabilities and the weighted gradient
// ---------------------------------------------------------------------------------------------------------------------

/// The final normalised hidden states of the first `t` tokens, with the adapter at `scale` (0 = the base model).
fn hidden_norm(cx: Cx, m: &TModel, tokens: &[u32], t: usize, scale: f32) -> Vec<f32> {
    let c = &m.c;
    let d = c.d;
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
        x = layer_fwd(cx, c, &m.layers[li], Some(&m.lora[li]), scale, &x, t, &cs).0;
    }
    let mut hn = vec![0f32; t * d];
    let mut rs = vec![0f32; t];
    rmsnorm_fwd(&x, &m.out_norm, d, c.eps, &mut hn, &mut rs);
    hn
}

/// `log softmax(logits / T)[token]` of every token `tokens[start..]` (the hidden state of position j-1 predicts token j), with the adapter at
/// `scale`. The temperature is the one in `m.c.x.logit_scale` (see `RealPolicy::set_temp`). The head is read in tiles, so the whole
/// `positions x vocabulary` table never exists; the log-sum-exp is combined in f64.
fn token_logps(cx: Cx, m: &TModel, hc: &HeadCfg, tokens: &[u32], start: usize, scale: f32) -> Vec<f64> {
    assert!(start >= 1 && start < tokens.len(), "the answer must have at least one token after the prompt");
    let n = tokens.len() - start;
    let d = m.c.d;
    let hn = hidden_norm(cx, m, tokens, tokens.len() - 1, scale);
    let ls: f64 = if m.c.x.logit_scale > 0.0 { (1.0 / m.c.x.logit_scale) as f64 } else { 1.0 };
    let v = m.head.rows;
    let tr = hc.tile_rows.max(1);
    let mut tile = vec![0f32; tr * d];
    let mut mx = vec![f64::NEG_INFINITY; n];
    let mut se = vec![0f64; n];
    let mut tg = vec![f64::NEG_INFINITY; n];
    let mut r0 = 0usize;
    while r0 < v {
        let r1 = (r0 + tr).min(v);
        let rows = r1 - r0;
        m.head.dequant_rows(r0, r1, &mut tile[..rows * d]);
        let tile_ref = &tile[..rows * d];
        let one = |q: usize| -> (f64, f64, Option<f64>) {
            let j = start + q;
            let h = &hn[(j - 1) * d..j * d];
            let lg: Vec<f64> = (0..rows).map(|o| dot_f32(h, &tile_ref[o * d..(o + 1) * d]) as f64 * ls).collect();
            let tmax = lg.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            let s: f64 = lg.iter().map(|x| (x - tmax).exp()).sum();
            let tok = tokens[j] as usize;
            (tmax, s, (tok >= r0 && tok < r1).then(|| lg[tok - r0]))
        };
        let res: Vec<(f64, f64, Option<f64>)> = if cx.par { (0..n).into_par_iter().map(one).collect() } else { (0..n).map(one).collect() };
        for (q, (tmax, s, t)) in res.into_iter().enumerate() {
            let nm = mx[q].max(tmax);
            se[q] = se[q] * (mx[q] - nm).exp() + s * (tmax - nm).exp();
            mx[q] = nm;
            if let Some(x) = t {
                tg[q] = x;
            }
        }
        r0 = r1;
    }
    (0..n).map(|q| tg[q] - (mx[q] + se[q].ln())).collect()
}

/// The loss plan of an answer: the hidden state of position j-1 predicts token j, for every token of the answer (`start..`), each with its
/// weight (the hook of `head_masked_w`).
fn answer_plan(tokens: &[u32], start: usize, weights: Option<Vec<f32>>) -> LossPlan {
    let n = tokens.len() - start;
    let pos: Vec<usize> = (start..tokens.len()).map(|j| j - 1).collect();
    let target: Vec<usize> = (start..tokens.len()).map(|j| tokens[j] as usize).collect();
    assert!(weights.as_ref().map_or(true, |w| w.len() == n));
    LossPlan { t_run: tokens.len() - 1, pos, target, weights }
}

// ---------------------------------------------------------------------------------------------------------------------
// The policy
// ---------------------------------------------------------------------------------------------------------------------

struct RealPolicy<'a, G: Gen> {
    m: TModel<'a>,
    wr: G,
    cx: Cx,
    hc: HeadCfg,
    hp: AdamHp,
    st: TrainState,
    max_new: usize,
    temperature: f64,
    /// the model's own `logit_scale` (0 = none)
    base_logit_scale: f32,
    clip: f32,
    ckpt: bool,
    rng: Rng,
    /// the adapter changed since the generator got it
    dirty: bool,
    /// the gradient of the last `gradient` call (reset at the start of every call)
    acc: Vec<f32>,
    /// set by the person: the sampling and the gradient stop at the next token or answer
    cancel: Option<&'a AtomicBool>,
}

impl<'a, G: Gen> RealPolicy<'a, G> {
    fn new(m: TModel<'a>, wr: G, cx: Cx, max_new: usize, seed: u64, ckpt: bool) -> RealPolicy<'a, G> {
        let np = param_count(&m.lora);
        let st = TrainState::fresh(flatten_params(&m.lora));
        let hc = HeadCfg::standard(m.c.d);
        let base = m.c.x.logit_scale;
        RealPolicy {
            m,
            wr,
            cx,
            hc,
            hp: AdamHp { b1: 0.9, b2: 0.999, eps: 1e-8, wd: 0.0 },
            st,
            max_new,
            temperature: 1.0,
            base_logit_scale: base,
            clip: 1.0,
            ckpt,
            rng: Rng(mix_seed(seed, 0xA56) | 1),
            dirty: true,
            acc: vec![0.0; np],
            cancel: None,
        }
    }

    fn with_cancel(mut self, c: &'a AtomicBool) -> Self {
        self.cancel = Some(c);
        self
    }

    fn stopped(&self) -> bool {
        self.cancel.is_some_and(|c| c.load(Ordering::SeqCst))
    }

    /// Sets the temperature the sampled distribution has: the head sees `hidden / T` (the trainer's own way of dividing the logits).
    fn set_temp(&mut self, t: f64) {
        self.temperature = t;
        self.m.c.x.logit_scale = (if self.base_logit_scale > 0.0 { self.base_logit_scale } else { 1.0 }) * t as f32;
    }

    fn ids_of(&self, task: &Task, tokens: &[u32]) -> (Vec<u32>, usize) {
        let prompt = self.wr.prompt_ids(&task.prompt);
        let start = prompt.len();
        let mut ids = prompt;
        ids.extend_from_slice(tokens);
        (ids, start)
    }

    /// The summed gradient of `sum_t coef_t * logp_t` over the answers, with respect to the adapter, in the order of `flatten_params`. The
    /// accumulator is reset at the start of every call. Planted (A56-GRPO): 4 it is not reset, 12 the temperature is missing in the gradient.
    fn gradient(&mut self, items: &[WeightedAnswer]) -> Result<Vec<f32>, String> {
        if !crate::grpo::plant56(4) {
            self.acc.iter_mut().for_each(|x| *x = 0.0);
        }
        let keep = self.m.c.x.logit_scale;
        if crate::grpo::plant56(12) {
            self.m.c.x.logit_scale = if self.base_logit_scale > 0.0 { self.base_logit_scale } else { 1.0 };
        }
        let r = self.gradient_inner(items);
        self.m.c.x.logit_scale = keep;
        r?;
        Ok(self.acc.clone())
    }

    fn gradient_inner(&mut self, items: &[WeightedAnswer]) -> Result<(), String> {
        for it in items {
            if self.stopped() {
                return Err(CANCELLED.to_string());
            }
            let n = it.sample.tokens.len();
            if n == 0 || it.coef.len() != n {
                return Err("an answer has no tokens, or its coefficients do not match its tokens".to_string());
            }
            let (ids, start) = self.ids_of(it.task, &it.sample.tokens);
            let w: Vec<f32> = ce_weights(it.coef, n).iter().map(|x| *x as f32).collect();
            let plan = answer_plan(&ids, start, Some(w));
            let out = tstep(self.cx, &self.m, &ids, &plan, self.ckpt, true, true, &self.hc, 0);
            let flat = flatten_grads(&out.grads, &self.m.lora, 0);
            for (a, b) in self.acc.iter_mut().zip(flat.iter()) {
                *a += *b;
            }
        }
        Ok(())
    }

    /// One AdamW step on `g` (clipped to a global norm of 1). The adapter changed: the generator gets it before the next sampling.
    fn step_adam(&mut self, mut g: Vec<f32>, lr: f64) -> Result<(), String> {
        if g.iter().any(|x| !x.is_finite()) {
            return Err("the gradient is not finite".to_string());
        }
        clip_global_norm(&mut g, self.clip, 0);
        self.st.step += 1;
        adamw_update(self.cx, &mut self.st.p, &g, &mut self.st.m, &mut self.st.v, &self.hp, self.st.step, lr as f32, 0);
        load_params(&mut self.m.lora, &self.st.p)?;
        // planted (A56-GRPO 13): the generator keeps writing with the old adapter
        if !crate::grpo::plant56(13) {
            self.dirty = true;
        }
        Ok(())
    }

    /// Writes the adapter as a GGUF LoRA file (the same writer as the trainer's; the scale at run time is `alpha / rank`).
    fn export(&self, path: &Path, arch: &str) -> Result<(), String> {
        let alpha = self.m.scale * rank_of(&self.m.lora) as f32;
        export_adapter_gguf_with(path, &ExportLayout::of(&self.m.c, arch), alpha, &self.m.lora, ExpType::F32, 0)
    }
}

impl<'a, G: Gen> Sampler for RealPolicy<'a, G> {
    fn sample_group(&mut self, task: &Task, g: usize, temperature: f64) -> Result<Vec<Sample>, String> {
        self.set_temp(temperature);
        if self.dirty {
            self.wr.use_adapter(&self.m)?;
            self.dirty = false;
        }
        let prompt = self.wr.prompt_ids(&task.prompt);
        if prompt.is_empty() {
            return Err("the prompt has no tokens".to_string());
        }
        let end = self.wr.end_id();
        let mut out = Vec::with_capacity(g);
        let cancel = self.cancel;
        let stop = move || cancel.is_some_and(|c| c.load(Ordering::SeqCst));
        for _ in 0..g {
            let toks = self.wr.generate(&prompt, self.max_new, temperature, &mut self.rng, &stop)?;
            if toks.is_empty() {
                return Err("the model wrote nothing".to_string());
            }
            let shown: &[u32] = if toks.last() == Some(&end) { &toks[..toks.len() - 1] } else { &toks };
            let text = self.wr.text_of(shown);
            let mut ids = prompt.clone();
            ids.extend_from_slice(&toks);
            let logp = token_logps(self.cx, &self.m, &self.hc, &ids, prompt.len(), self.m.scale);
            // the reference is the BASE model: the adapter switched off. Planted (A56-GRPO 3): the reference is the current policy.
            let ref_scale = if crate::grpo::plant56(3) { self.m.scale } else { 0.0 };
            let ref_logp = token_logps(self.cx, &self.m, &self.hc, &ids, prompt.len(), ref_scale);
            out.push(Sample { tokens: toks, text, logp, ref_logp });
        }
        Ok(out)
    }
}

impl<'a, G: Gen> Policy for RealPolicy<'a, G> {
    fn score(&mut self, task: &Task, sample: &Sample) -> Result<Vec<f64>, String> {
        let (ids, start) = self.ids_of(task, &sample.tokens);
        Ok(token_logps(self.cx, &self.m, &self.hc, &ids, start, self.m.scale))
    }

    fn apply(&mut self, items: &[WeightedAnswer], lr: f64) -> Result<(), String> {
        let g = self.gradient(items)?;
        self.step_adam(g, lr)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The engine as the generator
// ---------------------------------------------------------------------------------------------------------------------

/// Writes the answers with the own engine (CPU) and the trainer's current adapter: after every optimizer step the adapter is exported to a
/// file of the work folder and attached to the engine's model.
struct EngineGen {
    model: crate::native::model::Model,
    tok: crate::native::tokenizer::Tokenizer,
    end: u32,
    arch: String,
    work: std::path::PathBuf,
    n_files: u64,
    last: Option<std::path::PathBuf>,
    /// the prompt already computed with the current adapter: the other answers of its group start from it
    ready: Option<Ready>,
}

/// A computed prompt. An answer writes only the positions after the prompt, so the same session serves the next answer; the logits of the
/// last prompt token are kept apart because an answer overwrites those of the session.
struct Ready {
    prompt: Vec<u32>,
    sess: crate::native::model::Session,
    logits: Vec<f32>,
}

/// Tokens per batch of the prompt (that of the engine's own prefill).
const PROMPT_BATCH: usize = 32;

impl EngineGen {
    fn new(model: crate::native::model::Model, tok: crate::native::tokenizer::Tokenizer, end: u32, arch: String, work: std::path::PathBuf) -> EngineGen {
        EngineGen { model, tok, end, arch, work, n_files: 0, last: None, ready: None }
    }

    /// Attaches an adapter file. The computed prompt belongs to the adapter that was there before, so it goes.
    /// Planted (A56-GRPO 14): it stays.
    fn attach(&mut self, path: &Path) -> Result<(), String> {
        if !crate::grpo::plant56(14) {
            self.ready = None;
        }
        match self.model.attach_lora(&[(path.to_path_buf(), 1.0)]).first() {
            Some((_, why)) => Err(why.clone()),
            None => Ok(()),
        }
    }

    /// The session with `prompt` computed and its logits in place, computed in batches (equal to token by token, bit for bit) and only when
    /// it is not there already. Planted (A56-GRPO 15): the logits of the last answer are left in the session.
    fn start(&mut self, prompt: &[u32], max_new: usize) {
        let ctx = prompt.len() + max_new + 8;
        if !self.ready.as_ref().is_some_and(|r| r.prompt == prompt && r.sess.ctx() >= ctx) {
            let mut sess = self.model.new_session(ctx);
            let mut at = 0;
            for part in prompt.chunks(PROMPT_BATCH) {
                self.model.forward_batch(&mut sess, part, at, at + part.len() == prompt.len());
                at += part.len();
            }
            let logits = sess.logits.clone();
            self.ready = Some(Ready { prompt: prompt.to_vec(), sess, logits });
        }
        let r = self.ready.as_mut().expect("just set");
        if !crate::grpo::plant56(15) {
            r.sess.logits.clone_from(&r.logits);
        }
    }
}

impl Gen for EngineGen {
    fn prompt_ids(&self, prompt: &str) -> Vec<u32> {
        self.tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".to_string(), content: prompt.to_string() }])
    }

    fn text_of(&self, ids: &[u32]) -> String {
        let mut bytes: Vec<u8> = Vec::new();
        for &i in ids {
            bytes.extend(self.tok.token_bytes(i));
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    fn end_id(&self) -> u32 {
        self.end
    }

    fn use_adapter(&mut self, m: &TModel) -> Result<(), String> {
        std::fs::create_dir_all(&self.work).map_err(|e| format!("could not create the work folder: {e}"))?;
        self.n_files += 1;
        let path = self.work.join(format!("current-{}.gguf", self.n_files));
        let alpha = m.scale * rank_of(&m.lora) as f32;
        export_adapter_gguf_with(&path, &ExportLayout::of(&m.c, &self.arch), alpha, &m.lora, ExpType::F32, 0)?;
        self.attach(&path)?;
        if let Some(old) = self.last.replace(path) {
            let _ = std::fs::remove_file(old);
        }
        Ok(())
    }

    fn generate(&mut self, prompt: &[u32], max_new: usize, temperature: f64, rng: &mut Rng, stop: &dyn Fn() -> bool) -> Result<Vec<u32>, String> {
        self.start(prompt, max_new);
        let s = &mut self.ready.as_mut().expect("start leaves the prompt ready").sess;
        let mut out: Vec<u32> = Vec::new();
        let mut pos = prompt.len();
        while out.len() < max_new {
            if stop() {
                return Err(CANCELLED.to_string());
            }
            let next = sample_token(&s.logits, temperature, uniform(rng));
            out.push(next);
            if next == self.end || out.len() == max_new {
                break;
            }
            self.model.forward(s, next, pos, true);
            pos += 1;
        }
        Ok(out)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The body of the child process
// ---------------------------------------------------------------------------------------------------------------------

/// Waits while the person paused the run, or while the free memory is below the limit (the run goes on by itself when it is back). Returns at
/// once when the run is cancelled. One `paused` report for each reason.
fn wait_turn(flags: &ChildFlags, free: &dyn Fn() -> Option<u64>, min_free_mb: u64, steps: u64, step: u64, t0: Instant, on: &mut dyn FnMut(&Update)) {
    let mut said: Option<&'static str> = None;
    loop {
        if flags.cancel.load(Ordering::SeqCst) {
            return;
        }
        let why: Option<&'static str> = if flags.pause.load(Ordering::SeqCst) {
            Some("user")
        } else if free().is_some_and(|f| f < min_free_mb) {
            Some("memory")
        } else {
            None
        };
        match why {
            None => {
                if said.is_some() {
                    let mut u = Update::phase("running", steps);
                    u.step = step;
                    u.secs = t0.elapsed().as_secs_f64();
                    on(&u);
                }
                return;
            }
            Some(w) => {
                if said != Some(w) {
                    let mut u = Update::phase("paused", steps);
                    u.step = step;
                    u.paused_for = Some(w);
                    u.secs = t0.elapsed().as_secs_f64();
                    on(&u);
                    said = Some(w);
                }
                std::thread::sleep(Duration::from_millis(300));
            }
        }
    }
}

/// The whole run in the child: loads the model for the trainer and for the engine, runs the GRPO loop, writes `out_dir/adapter.gguf`.
pub(crate) fn run_real(spec: &Spec, flags: &ChildFlags, free: &dyn Fn() -> Option<u64>, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
    let steps = spec.cfg.steps as u64;
    let t0 = Instant::now();
    let arch = product::supports(&spec.model_path).map_err(|k| crate::errcode::coded("err_lora_arch", &[k], format!("This model cannot be trained here ({k}): only {} are covered.", product::COVERED_TEXT)))?;
    on(&Update::phase("loading", steps));
    let g = Gguf::open(&spec.model_path)?;
    let (c, _n_layer, _vocab) = real_cfg(&g)?;
    let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g)?;
    let mk = product::turn_markers(&g, &tok)?;
    let end = *mk.end.last().ok_or("the model has no end-of-turn token")?;
    // every prompt and its answer must fit the model's context (and the position encoding the trainer builds)
    let mut longest = 0usize;
    for t in &spec.tasks {
        longest = longest.max(tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".to_string(), content: t.prompt.clone() }]).len());
    }
    let ctx_need = longest + spec.max_new + 8;
    if ctx_need > 2048 || (c.x.ctx_limit > 0 && ctx_need > c.x.ctx_limit) {
        return Err(crate::errcode::coded("err_grpo_ctx", &[&ctx_need.to_string()], format!("The longest task and its answer need {ctx_need} tokens, more than this model can be trained on here. Shorten the tasks or the answer length.")));
    }
    let m = tmodel_from_gguf(&g, spec.rank, spec.alpha, spec.seed)?;
    let model = crate::native::model::Model::load_with(&spec.model_path, false)?;
    let wr = EngineGen::new(model, tok, end, arch.clone(), spec.work_dir.clone());
    let mut pol = RealPolicy::new(m, wr, Cx { par: true }, spec.max_new, spec.seed, spec.ckpt_layers).with_cancel(&flags.cancel);
    // the first step takes minutes on a laptop: from here on the screen says that the run is working, not that the model is loading
    let mut u = Update::phase("running", steps);
    u.secs = t0.elapsed().as_secs_f64();
    on(&u);
    wait_turn(flags, free, spec.min_free_mb, steps, 0, t0, on);
    let stats = {
        let mut on_step = |st: &StepStat| {
            let mut u = Update::phase("running", steps);
            u.step = st.step as u64 + 1;
            u.mean_reward = Some(st.mean_reward);
            u.loss = Some(st.loss);
            u.mean_kl = Some(st.mean_kl);
            u.clip_fraction = Some(st.clip_fraction);
            u.zero_std_groups = Some(st.zero_std_groups);
            u.best = st.best.clone();
            u.secs = t0.elapsed().as_secs_f64();
            on(&u);
            wait_turn(flags, free, spec.min_free_mb, steps, st.step as u64 + 1, t0, on);
        };
        match crate::grpo::run(&mut pol, &spec.tasks, &spec.reward, &spec.cfg, &flags.cancel, &mut on_step) {
            Ok(v) => v,
            // a cancel in the middle of a step is not a failure
            Err(_) if flags.cancel.load(Ordering::SeqCst) => return Ok(RunEnd::Interrupted { step: pol.st.step }),
            Err(e) => return Err(e),
        }
    };
    if flags.cancel.load(Ordering::SeqCst) {
        return Ok(RunEnd::Interrupted { step: stats.len() as u64 });
    }
    let mut u = Update::phase("saving", steps);
    u.step = stats.len() as u64;
    on(&u);
    std::fs::create_dir_all(&spec.out_dir).map_err(|e| format!("could not create {}: {e}", spec.out_dir.display()))?;
    let out = spec.out_dir.join("adapter.gguf");
    // never overwrite: the folder is new, and a file in it means something went wrong
    if out.exists() {
        return Err(crate::errcode::coded("err_grpo_exists", &[], "The adapter file already exists, so nothing was written. Start again."));
    }
    pol.export(&out, &arch)?;
    let (first_mean, last_mean) = crate::grpo::ends_mean(&stats);
    Ok(RunEnd::Done { steps: stats.len() as u64, first_mean, last_mean })
}

#[cfg(test)]
#[path = "lora_grpo_tests.rs"]
mod tests;
