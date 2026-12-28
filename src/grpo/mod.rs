//! GRPO: learning a small model from rule-based rewards (A55-GRPO, ROADMAP-DEEPSEEK DS-4, FIRST SLICE: no screen, no route).
//!
//! - `reward.rs`: the reward as DATA (`RewardSpec`, shown to the person before a run): exact answer, format, length penalty. Never a
//!   model, never executes anything.
//! - `update.rs`: the GRPO update as a pure f64 function (advantage, clipped ratio, KL to the reference) returning the loss and the
//!   per-token coefficients `d loss / d logp` that a LoRA backward needs.
//! - this file: the [`Sampler`] and [`Policy`] traits (the model side; implemented here only by a fake in the tests) and the
//!   step loop [`run`] (sample G answers per task, reward them, update).
//!
//! A56-GRPO (second slice): the per-position weight in the trainer's head (`native/lora_p1.rs`, `head_masked_w`), the real `Policy` over the
//! trainer and the own engine (`native/lora_grpo.rs`), the child process (`child.rs`, `spec.rs`), the job and the routes (`api.rs`:
//! `POST /api/grpo/start|pause|resume|cancel`, `GET /api/grpo/status`, loopback owner only) and the screen (`web/grpo.js`).
//! NOT done: a run on a real model (nothing here ever ran one), a GPU path, more than one update per batch.

pub mod api;
pub mod child;
pub mod reward;
pub mod spec;
pub mod update;
#[cfg(test)]
mod api_tests;
#[cfg(test)]
mod tests;

use std::sync::atomic::{AtomicBool, Ordering};

use reward::{RewardSpec, Task};
use update::{grpo_update, GrpoConfig, GroupData, TokenLogps};

/// Test hook: `BURITI_PLANT_A55_GRPO=<n>` switches on planted bug number `n` (test builds only; list at the top of `tests.rs`).
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A55_GRPO").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

/// Test hook of round A56 (the hook of the trainer, the real policy, the job and the routes): `BURITI_PLANT_A56_GRPO=<n>` switches on planted
/// bug number `n` (test builds only; the list is at the top of `native/lora_grpo_tests.rs` and `grpo/api_tests.rs`).
#[cfg(test)]
pub(crate) fn plant56(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A56_GRPO").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant56(_n: u32) -> bool {
    false
}

/// One sampled answer. `logp` and `ref_logp` have one number per token in `tokens`, both under the SAME distribution the token was
/// drawn from (the temperature applied), the first under the policy being trained (adapter on), the second under the reference
/// (the base model, adapter off).
#[derive(Clone, Debug)]
pub struct Sample {
    pub tokens: Vec<u32>,
    pub text: String,
    pub logp: Vec<f64>,
    pub ref_logp: Vec<f64>,
}

/// Draws answers. The real implementation runs the model with the LoRA adapter; the tests use a fake.
pub trait Sampler {
    /// `g` answers to `task` at `temperature`.
    fn sample_group(&mut self, task: &Task, g: usize, temperature: f64) -> Result<Vec<Sample>, String>;
}

/// A sampler whose parameters can be moved.
pub trait Policy: Sampler {
    /// Log-probability of each token of `sample` under the CURRENT parameters (used when one batch is updated more than once).
    fn score(&mut self, task: &Task, sample: &Sample) -> Result<Vec<f64>, String>;
    /// One gradient step of size `lr` on `loss`, given for every answer `d loss / d logp` per token (`coef`, see `update::grpo_update`).
    /// The real implementation turns it into the per-token weights of a cross-entropy backward (`update::ce_weights`).
    fn apply(&mut self, items: &[WeightedAnswer], lr: f64) -> Result<(), String>;
}

pub struct WeightedAnswer<'a> {
    pub task: &'a Task,
    pub sample: &'a Sample,
    pub coef: &'a [f64],
}

#[derive(Clone, Debug)]
pub struct RunConfig {
    pub group_size: usize,
    pub temperature: f64,
    pub tasks_per_step: usize,
    pub steps: usize,
    pub lr: f64,
    pub grpo: GrpoConfig,
}

impl RunConfig {
    pub fn checked(&self) -> Result<(), String> {
        if !(2..=16).contains(&self.group_size) {
            return Err("the group size must be between 2 and 16".to_string());
        }
        if !(self.temperature > 0.0) || !self.temperature.is_finite() {
            return Err("the temperature must be above 0".to_string());
        }
        if self.tasks_per_step == 0 || self.steps == 0 {
            return Err("tasks per step and steps must be at least 1".to_string());
        }
        if !(self.lr > 0.0) || !self.lr.is_finite() {
            return Err("the learning rate must be above 0".to_string());
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StepStat {
    pub step: usize,
    pub mean_reward: f64,
    pub loss: f64,
    pub mean_kl: f64,
    pub clip_fraction: f64,
    pub zero_std_groups: f64,
    /// the answer of this step with the highest score, and its score: the screen shows what the model really writes
    pub best: Option<(f64, String)>,
}

/// The most characters of an answer that travel to the screen.
pub const BEST_CHARS: usize = 400;

/// The two numbers of the result line: the average of the first and of the last quarter of the steps (at least one step each). Every step
/// draws other tasks, so the first step alone against the last one compares two handfuls of tasks more than it compares the model.
/// `web/grpo.js` (`resultNote`) says how many steps each number averages, with the same rule.
pub fn ends_mean(stats: &[StepStat]) -> (Option<f64>, Option<f64>) {
    if stats.is_empty() {
        return (None, None);
    }
    // planted bug 14: one step each
    let k = if plant(14) { 1 } else { (stats.len() / 4).max(1) };
    let mean = |v: &[StepStat]| Some(v.iter().map(|s| s.mean_reward).sum::<f64>() / v.len() as f64);
    (mean(&stats[..k]), mean(&stats[stats.len() - k..]))
}

/// Draws exactly `g` answers (a sampler that returns another number is an error, not silently accepted).
pub fn draw_group<S: Sampler + ?Sized>(s: &mut S, task: &Task, g: usize, temperature: f64) -> Result<Vec<Sample>, String> {
    // planted bug 5: one answer fewer than asked
    let ask = if plant(5) { g - 1 } else { g };
    let v = s.sample_group(task, ask, temperature)?;
    if v.len() != g {
        return Err(format!("the sampler returned {} answers, {g} were asked", v.len()));
    }
    Ok(v)
}

/// The step loop: for every step take `tasks_per_step` tasks (round robin over `tasks`), draw G answers each, reward them, update.
/// `cancel` is looked at before every step. `on_step` gets the numbers of each finished step (the screen will draw the curve).
pub fn run<P: Policy + ?Sized>(
    p: &mut P,
    tasks: &[Task],
    spec: &RewardSpec,
    cfg: &RunConfig,
    cancel: &AtomicBool,
    on_step: &mut dyn FnMut(&StepStat),
) -> Result<Vec<StepStat>, String> {
    cfg.checked()?;
    spec.validate()?;
    if tasks.is_empty() {
        return Err("no task".to_string());
    }
    let mut stats = Vec::new();
    let mut cursor = 0usize;
    for step in 0..cfg.steps {
        if cancel.load(Ordering::SeqCst) {
            break;
        }
        let mut batch: Vec<(&Task, Vec<Sample>)> = Vec::new();
        let mut groups: Vec<GroupData> = Vec::new();
        let mut best: Option<(f64, String)> = None;
        for _ in 0..cfg.tasks_per_step {
            let task = &tasks[cursor % tasks.len()];
            cursor += 1;
            let samples = draw_group(p, task, cfg.group_size, cfg.temperature)?;
            let rewards: Vec<f64> = samples.iter().map(|s| spec.score(task, &s.text, s.tokens.len()).total).collect();
            for (r, s) in rewards.iter().zip(&samples) {
                if best.as_ref().is_none_or(|b| *r > b.0) {
                    best = Some((*r, s.text.chars().take(BEST_CHARS).collect()));
                }
            }
            let answers: Vec<TokenLogps> =
                samples.iter().map(|s| TokenLogps { old: s.logp.clone(), new: s.logp.clone(), reference: s.ref_logp.clone() }).collect();
            groups.push(GroupData { rewards, answers });
            batch.push((task, samples));
        }
        let out = grpo_update(&cfg.grpo, &groups)?;
        let mut items: Vec<WeightedAnswer> = Vec::new();
        for (gi, (task, samples)) in batch.iter().enumerate() {
            for (si, s) in samples.iter().enumerate() {
                items.push(WeightedAnswer { task: *task, sample: s, coef: &out.coef[gi][si] });
            }
        }
        p.apply(&items, cfg.lr)?;
        let st = StepStat {
            step,
            mean_reward: out.mean_reward,
            loss: out.loss,
            mean_kl: out.mean_kl,
            clip_fraction: out.clip_fraction,
            zero_std_groups: out.zero_std_groups,
            best,
        };
        on_step(&st);
        stats.push(st);
    }
    Ok(stats)
}
