//! Running ONE model across several computers by pipeline split: the orchestrator (ROADMAP item 77, round a23).
//!
//! A `Pipeline` is a list of stages in layer order. Stage 0 is on THIS computer (it holds the chat, the tokenizer and the embedding);
//! the others are a local `LocalRun` or a `RemoteStage` of a helper (`stage_client.rs`, served by `stage_service.rs`). Both have the
//! same call, `forward(input, start, want_logits)`, so the loop below does not know where a stage is:
//!
//! - prefill: the prompt goes through every stage in chunks of `CHUNK` tokens; the logits are asked for on the last chunk only;
//! - decode: one token through every stage in turn, the logits of the last stage come back, the caller samples, and so on;
//! - the KV cache of each stage lives on its own computer (a helper keeps it between the calls, in its session);
//! - between two answers the tokens already computed are remembered (`committed`): the next prompt that starts with the same tokens
//!   continues from there on every stage (like the whole-model engine); anything that fails clears that memory, so the next call
//!   starts from position 0 (a helper accepts a rewrite from any position it already holds).
//!
//! The arithmetic is the whole-model loop of the engine cut between layers, with f32 hidden vectors that are never rounded, so
//! the tokens (greedy) and the logits are those of the whole model when every machine runs the same build with the same kernels
//! (proved by the tests over loopback HTTP; NOT proved across different CPUs, see `native/model/stage.rs`).
//!
//! `Split` is the running split: the pipeline, the tokenizer stage, the plan shown on the screen and the failure, if any. One at a time
//! per program (`active()`); `NativeEngine` answers chat requests through it while it is active (`native/split_chat.rs`).
//! A helper that disappears ends the answer with an error that names it (`StageErr::Machine`); the split is then marked broken until
//! the owner stops and starts it again (no silent reconnect: the owner is told).

use std::{
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use crate::{
    native::model::{
        stage::{Stage, StageIn, StageOut},
        Session,
    },
    stage_client::{RemoteSpec, RemoteStage, StageErr},
};

/// Tokens per call while the prompt goes through (the prefill batch of the engine; the result does not depend on it).
pub const CHUNK: usize = 32;

/// Test-only planted defects (`BURITI_PLANT_A23_PIPERUN=<n>`). Always false in the program.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A23_PIPERUN").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// One stage as the orchestrator sees it.
pub trait StageRun: Send {
    /// the name of the computer (for errors and the screen)
    fn name(&self) -> String;
    fn forward(&mut self, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, StageErr>;
    /// frees what the stage holds (a remote session is closed on the helper)
    fn close(&mut self) {}
}

/// A stage on this computer: the layers, and the KV cache of those layers.
pub struct LocalRun {
    name: String,
    stage: Arc<Stage>,
    session: Session,
}

impl LocalRun {
    pub fn new(name: &str, stage: Arc<Stage>, ctx: usize, q8: bool) -> LocalRun {
        let session = stage.new_session(ctx, q8);
        LocalRun { name: name.to_string(), stage, session }
    }
}

impl StageRun for LocalRun {
    fn name(&self) -> String {
        self.name.clone()
    }
    fn forward(&mut self, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, StageErr> {
        self.stage.forward(&mut self.session, input, start, want_logits).map_err(StageErr::Local)
    }
}

impl StageRun for RemoteStage {
    fn name(&self) -> String {
        self.spec.name.clone()
    }
    fn forward(&mut self, input: StageIn<'_>, start: usize, want_logits: bool) -> Result<StageOut, StageErr> {
        RemoteStage::forward(self, input, start, want_logits)
    }
    fn close(&mut self) {
        RemoteStage::close(self)
    }
}

pub struct Pipeline {
    pub stages: Vec<Box<dyn StageRun>>,
    pub ctx: usize,
    /// the tokens whose KV is written on EVERY stage, positions `0..committed.len()`
    pub committed: Vec<u32>,
}

impl Pipeline {
    pub fn new(stages: Vec<Box<dyn StageRun>>, ctx: usize) -> Pipeline {
        Pipeline { stages, ctx, committed: Vec::new() }
    }

    /// One batch through every stage; the logits of its last token come back when asked for (and the last stage gives them).
    fn step(&mut self, toks: &[u32], start: usize, want: bool) -> Result<Option<Vec<f32>>, StageErr> {
        let n = self.stages.len();
        let mut out = self.stages[0].forward(StageIn::Tokens(toks), start, want)?;
        for k in 1..n {
            let h = match out {
                StageOut::Hidden(h) => h,
                _ => return Err(StageErr::Local(format!("stage {} did not return hidden vectors", k - 1))),
            };
            out = self.stages[k].forward(StageIn::Hidden(&h), start, want)?;
        }
        match out {
            StageOut::Logits(l) => Ok(Some(l)),
            StageOut::Done => Ok(None),
            StageOut::Hidden(_) => Err(StageErr::Local("the last stage returned hidden vectors instead of logits".into())),
        }
    }

    /// The prompt through the stages; returns the logits of its last token. Continues from the common start with `committed`
    /// (at least the last token is always computed, so there are logits).
    pub fn prefill(&mut self, prompt: &[u32]) -> Result<Vec<f32>, StageErr> {
        self.prefill_until(prompt, &|| false)?.ok_or_else(|| StageErr::Local("the prefill was stopped".into()))
    }

    /// `prefill` that looks at `stop` before every chunk: when it says yes the work ends with `Ok(None)` (the chunks already done stay
    /// committed, the next prompt reuses them).
    pub fn prefill_until(&mut self, prompt: &[u32], stop: &dyn Fn() -> bool) -> Result<Option<Vec<f32>>, StageErr> {
        if prompt.is_empty() || prompt.len() >= self.ctx {
            return Err(StageErr::Local(format!("the prompt of {} tokens does not fit the context of {}", prompt.len(), self.ctx)));
        }
        let mut common = self.committed.iter().zip(prompt).take_while(|(a, b)| a == b).count().min(prompt.len() - 1);
        if plant(1) {
            common = self.committed.len().min(prompt.len() - 1); // planted: the old tokens are trusted without comparing them
        }
        self.committed.truncate(common);
        let mut i = common;
        let mut logits = None;
        while i < prompt.len() {
            if stop() {
                return Ok(None);
            }
            let end = (i + CHUNK).min(prompt.len());
            let last = end == prompt.len();
            match self.step(&prompt[i..end], i, last) {
                Ok(l) => logits = l.or(logits),
                Err(e) => {
                    self.committed.clear();
                    return Err(e);
                }
            }
            self.committed.extend_from_slice(&prompt[i..end]);
            i = end;
        }
        logits.map(Some).ok_or_else(|| StageErr::Local("the last stage gave no logits".into()))
    }

    /// One more token: its KV is written on every stage and the logits of the next one come back.
    pub fn decode(&mut self, tok: u32) -> Result<Vec<f32>, StageErr> {
        let pos = self.committed.len();
        match self.step(&[tok], pos, true) {
            Ok(Some(l)) => {
                self.committed.push(tok);
                Ok(l)
            }
            Ok(None) => {
                self.committed.clear();
                Err(StageErr::Local("the last stage gave no logits".into()))
            }
            Err(e) => {
                self.committed.clear();
                Err(e)
            }
        }
    }

    pub fn close(&mut self) {
        for s in self.stages.iter_mut() {
            s.close();
        }
        self.committed.clear();
    }
}

// ------------------------------------------------------------------------------------------------ the running split

/// One stage of the plan, for the screen and the health check.
#[derive(Clone, Debug)]
pub struct StageInfo {
    /// `self` for this computer, the helper's device id otherwise
    pub device_id: String,
    pub name: String,
    pub lo: usize,
    pub hi: usize,
    pub remote: Option<RemoteSpec>,
}

#[derive(Default, Clone, Debug)]
pub struct Stats {
    pub answers: u64,
    pub last_tokens_per_s: Option<f64>,
}

pub struct Split {
    pub pipe: Mutex<Pipeline>,
    /// stage 0: the tokenizer and the chat template come from it
    pub first: Arc<Stage>,
    pub model: String,
    pub ctx: usize,
    pub stages: Vec<StageInfo>,
    /// what the plan said (JSON for the screen)
    pub plan: serde_json::Value,
    pub tps_estimate: f64,
    pub stats: Mutex<Stats>,
    /// the coded error that broke the split (a helper that left)
    pub broken: Mutex<Option<String>>,
    /// set by `stop`: an answer in progress ends at its next token
    pub cancel: AtomicBool,
}

impl Split {
    pub fn mark_broken(&self, coded: String) {
        *self.broken.lock().unwrap_or_else(|e| e.into_inner()) = Some(coded);
    }

    pub fn broken(&self) -> Option<String> {
        self.broken.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

static ACTIVE: Mutex<Option<Arc<Split>>> = Mutex::new(None);

/// The split that answers chat requests now, if any.
pub fn active() -> Option<Arc<Split>> {
    ACTIVE.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

pub fn set_active(s: Option<Arc<Split>>) -> Option<Arc<Split>> {
    std::mem::replace(&mut *ACTIVE.lock().unwrap_or_else(|e| e.into_inner()), s)
}

/// Ends the split: the answer in progress stops, every stage is closed (the helpers drop their sessions and give the memory back).
pub async fn stop_active() -> bool {
    let Some(s) = set_active(None) else { return false };
    s.cancel.store(true, Ordering::SeqCst);
    let _ = tokio::task::spawn_blocking(move || {
        let mut p = s.pipe.lock().unwrap_or_else(|e| e.into_inner());
        p.close();
    })
    .await;
    true
}

/// A stage of the plan to open.
#[derive(Clone, Debug)]
pub struct Target {
    pub device_id: String,
    pub name: String,
    pub lo: usize,
    pub hi: usize,
    /// `None` = this computer (only the first stage may be)
    pub remote: Option<RemoteSpec>,
}

pub struct BuildArgs {
    pub model_path: PathBuf,
    pub model_id: String,
    pub sha256: String,
    pub ctx: usize,
    pub q8: bool,
    pub targets: Vec<Target>,
    pub open_timeout: Duration,
    pub call_timeout: Duration,
}

/// Opens every stage (the local one by loading only its layers, the remote ones by asking the helpers) and returns the pipeline and the
/// tokenizer stage. When one stage fails the ones already open are closed and the error says which computer failed.
pub async fn build(a: BuildArgs) -> Result<(Pipeline, Arc<Stage>), StageErr> {
    let Some(t0) = a.targets.first() else { return Err(StageErr::Local("the plan has no stages".into())) };
    if t0.remote.is_some() || t0.lo != 0 {
        return Err(StageErr::Local("the first stage must be this computer, starting at layer 0".into()));
    }
    for w in a.targets.windows(2) {
        if w[1].lo != w[0].hi || w[1].remote.is_none() {
            return Err(StageErr::Local("the stages of the plan are not consecutive layer ranges, or a later stage is not a helper".into()));
        }
    }
    // this computer: the file is the catalog's file (read once per process), then only the layers of this stage are loaded
    let (path, sha, lo, hi) = (a.model_path.clone(), a.sha256.clone(), t0.lo, t0.hi);
    let first = tokio::task::spawn_blocking(move || -> Result<Stage, StageErr> {
        crate::stage_service::verify_model(&path, &sha).map_err(|e| StageErr::Local(e.1))?;
        Stage::load(&path, lo, hi, true).map_err(StageErr::Local)
    })
    .await
    .map_err(|e| StageErr::Local(e.to_string()))??;
    let n_layer = first.n_layer();
    let last_hi = a.targets.last().map(|t| t.hi).unwrap_or(0);
    if last_hi != n_layer {
        return Err(StageErr::Local(format!("the plan ends at layer {last_hi} but the model has {n_layer} layers")));
    }
    if a.ctx > first.model().cfg.n_ctx_train {
        return Err(StageErr::Local(format!("the context {} is longer than the {} the model was trained for", a.ctx, first.model().cfg.n_ctx_train)));
    }
    let first = Arc::new(first);
    let mut stages: Vec<Box<dyn StageRun>> = vec![Box::new(LocalRun::new(&t0.name, first.clone(), a.ctx, a.q8))];
    for t in &a.targets[1..] {
        let Some(spec) = t.remote.clone() else { unreachable!("checked above") };
        match RemoteStage::open(spec, &a.model_id, &a.sha256, t.lo, t.hi, a.ctx, a.q8, a.open_timeout).await {
            Ok(mut r) => {
                r.timeout = a.call_timeout;
                stages.push(Box::new(r));
            }
            Err(e) => {
                // close what is open, on a blocking thread (the remote close blocks on the runtime handle)
                let _ = tokio::task::spawn_blocking(move || {
                    for s in stages.iter_mut() {
                        s.close();
                    }
                })
                .await;
                return Err(e);
            }
        }
    }
    Ok((Pipeline::new(stages, a.ctx), first))
}

#[cfg(test)]
#[path = "pipeline_run_tests.rs"]
mod tests;
