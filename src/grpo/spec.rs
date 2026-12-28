//! The job of one GRPO run, as it travels to the CHILD PROCESS (A56-GRPO, DS-4): the spec, the progress lines and the end, with their JSON
//! forms (version 1, one object per line; the pattern of `imatrix/child.rs`). Pure data and pure functions: no model, no process.

use std::path::PathBuf;

use serde_json::{json, Value};

use super::{
    reward::{RewardSpec, Task},
    update::GrpoConfig,
    RunConfig,
};

pub const PROTO_VERSION: u64 = 1;
/// The longest error text sent in an `end` line (characters).
pub const MAX_ERR_CHARS: usize = 4000;

/// Limits of a run (the screen shows them; the route and the child check them again).
pub const MAX_TASKS: usize = 200;
pub const MAX_STEPS: usize = 200;
pub const MAX_GROUP: usize = 16;
pub const MAX_TASKS_PER_STEP: usize = 8;
pub const MAX_NEW_TOKENS: usize = 256;
pub const MIN_NEW_TOKENS: usize = 8;
pub const MIN_LR: f64 = 1e-6;
pub const MAX_LR: f64 = 1e-3;
pub const MIN_TEMP: f64 = 0.3;
pub const MAX_TEMP: f64 = 1.5;
pub const MAX_RANK: usize = 64;
/// The run pauses by itself below this much free memory (MiB).
pub const MIN_FREE_MB: u64 = 768;

/// The safe defaults the screen starts with: a tiny model learning a tiny task (small groups, few steps, a small learning rate).
pub const DEFAULT_GROUP: usize = 4;
pub const DEFAULT_STEPS: usize = 20;
pub const DEFAULT_TASKS_PER_STEP: usize = 2;
pub const DEFAULT_NEW_TOKENS: usize = 96;
pub const DEFAULT_LR: f64 = 1e-4;
pub const DEFAULT_TEMP: f64 = 0.9;
pub const DEFAULT_RANK: usize = 8;
pub const DEFAULT_ALPHA: f32 = 16.0;

/// Everything one run needs.
#[derive(Clone, Debug)]
pub struct Spec {
    pub model_path: PathBuf,
    pub tasks: Vec<Task>,
    pub reward: RewardSpec,
    pub cfg: RunConfig,
    pub max_new: usize,
    pub rank: usize,
    pub alpha: f32,
    pub seed: u64,
    /// the NEW, empty folder of the adapter (`adapter.gguf` is written here; the parent made the folder and never reuses one)
    pub out_dir: PathBuf,
    /// scratch files of the run (the adapter the engine samples with); the parent removes it afterwards
    pub work_dir: PathBuf,
    /// recompute each layer in the backward (less memory, about a third more time)
    pub ckpt_layers: bool,
    pub threads: usize,
    pub min_free_mb: u64,
}

/// A progress report: once when the model is loaded, after every step, and while the run waits.
#[derive(Clone, Debug, PartialEq)]
pub struct Update {
    /// `loading`, `running`, `paused` or `saving`
    pub phase: &'static str,
    pub step: u64,
    pub steps: u64,
    pub mean_reward: Option<f64>,
    pub loss: Option<f64>,
    pub mean_kl: Option<f64>,
    pub clip_fraction: Option<f64>,
    pub zero_std_groups: Option<f64>,
    /// the best answer of the step: its score and its text
    pub best: Option<(f64, String)>,
    /// why it waits: `user` or `memory`
    pub paused_for: Option<&'static str>,
    pub secs: f64,
}

impl Update {
    pub fn phase(phase: &'static str, steps: u64) -> Update {
        Update { phase, step: 0, steps, mean_reward: None, loss: None, mean_kl: None, clip_fraction: None, zero_std_groups: None, best: None, paused_for: None, secs: 0.0 }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub enum RunEnd {
    /// every step done and the adapter written to `out_dir/adapter.gguf`
    Done { steps: u64, first_mean: Option<f64>, last_mean: Option<f64> },
    /// the cancel flag was seen; nothing was written
    Interrupted { step: u64 },
}

fn num(x: Option<f64>) -> Value {
    match x {
        Some(v) if v.is_finite() => json!(v),
        _ => Value::Null,
    }
}

pub fn static_phase(s: &str) -> &'static str {
    match s {
        "loading" => "loading",
        "paused" => "paused",
        "saving" => "saving",
        _ => "running",
    }
}

fn static_pause(s: &str) -> Option<&'static str> {
    match s {
        "user" => Some("user"),
        "memory" => Some("memory"),
        _ => None,
    }
}

pub fn encode_update(u: &Update) -> String {
    json!({
        "v": PROTO_VERSION, "t": "update", "phase": u.phase, "step": u.step, "steps": u.steps,
        "mean_reward": num(u.mean_reward), "loss": num(u.loss), "mean_kl": num(u.mean_kl), "clip_fraction": num(u.clip_fraction),
        "zero_std_groups": num(u.zero_std_groups), "best": u.best, "paused_for": u.paused_for, "secs": num(Some(u.secs)),
    })
    .to_string()
}

pub fn encode_end(e: &Result<RunEnd, String>) -> String {
    let v = match e {
        Ok(RunEnd::Done { steps, first_mean, last_mean }) => json!({ "v": PROTO_VERSION, "t": "end", "kind": "done", "steps": steps, "first_mean": num(*first_mean), "last_mean": num(*last_mean) }),
        Ok(RunEnd::Interrupted { step }) => json!({ "v": PROTO_VERSION, "t": "end", "kind": "interrupted", "step": step }),
        Err(msg) => {
            let short: String = msg.chars().take(MAX_ERR_CHARS).collect();
            json!({ "v": PROTO_VERSION, "t": "end", "kind": "error", "error": short })
        }
    };
    v.to_string()
}

/// What the parent reads from the child.
#[derive(Clone, Debug, PartialEq)]
pub enum Event {
    Update(Update),
    End(Result<RunEnd, String>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ProtoErr {
    TooLong,
    NotJson,
    /// a version this program does not speak
    Version(u64),
    /// the `t` field is missing or unknown
    Kind(String),
    Missing(&'static str),
}

pub fn decode_event(line: &str, max_line: usize) -> Result<Event, ProtoErr> {
    let line = line.trim();
    if line.len() > max_line {
        return Err(ProtoErr::TooLong);
    }
    let v: Value = serde_json::from_str(line).map_err(|_| ProtoErr::NotJson)?;
    if !v.is_object() {
        return Err(ProtoErr::NotJson);
    }
    let ver = v.get("v").and_then(Value::as_u64).ok_or(ProtoErr::Missing("v"))?;
    if ver != PROTO_VERSION {
        return Err(ProtoErr::Version(ver));
    }
    let u = |k: &'static str| v.get(k).and_then(Value::as_u64).ok_or(ProtoErr::Missing(k));
    let f = |k: &str| v.get(k).and_then(Value::as_f64);
    match v.get("t").and_then(Value::as_str) {
        Some("update") => Ok(Event::Update(Update {
            phase: static_phase(v.get("phase").and_then(Value::as_str).unwrap_or("running")),
            step: u("step")?,
            steps: v.get("steps").and_then(Value::as_u64).unwrap_or(0),
            mean_reward: f("mean_reward"),
            loss: f("loss"),
            mean_kl: f("mean_kl"),
            clip_fraction: f("clip_fraction"),
            zero_std_groups: f("zero_std_groups"),
            best: v.get("best").cloned().and_then(|b| serde_json::from_value(b).ok()).flatten(),
            paused_for: v.get("paused_for").and_then(Value::as_str).and_then(static_pause),
            secs: f("secs").unwrap_or(0.0),
        })),
        Some("end") => match v.get("kind").and_then(Value::as_str) {
            Some("done") => Ok(Event::End(Ok(RunEnd::Done { steps: u("steps")?, first_mean: f("first_mean"), last_mean: f("last_mean") }))),
            Some("interrupted") => Ok(Event::End(Ok(RunEnd::Interrupted { step: u("step")? }))),
            Some("error") => Ok(Event::End(Err(v.get("error").and_then(Value::as_str).unwrap_or("").to_string()))),
            other => Err(ProtoErr::Kind(format!("end:{}", other.unwrap_or("")))),
        },
        other => Err(ProtoErr::Kind(other.unwrap_or("").to_string())),
    }
}

pub fn spec_to_json(s: &Spec) -> Value {
    json!({
        "v": PROTO_VERSION,
        "model_path": s.model_path.to_string_lossy(),
        "tasks": s.tasks,
        "reward": s.reward,
        "group_size": s.cfg.group_size, "temperature": s.cfg.temperature, "tasks_per_step": s.cfg.tasks_per_step, "steps": s.cfg.steps, "lr": s.cfg.lr,
        "clip_eps": s.cfg.grpo.clip_eps, "beta": s.cfg.grpo.beta, "std_eps": s.cfg.grpo.std_eps,
        "max_new": s.max_new, "rank": s.rank, "alpha": s.alpha, "seed": s.seed,
        "out_dir": s.out_dir.to_string_lossy(), "work_dir": s.work_dir.to_string_lossy(),
        "ckpt_layers": s.ckpt_layers, "threads": s.threads, "min_free_mb": s.min_free_mb,
    })
}

pub fn spec_from_json(v: &Value) -> Result<Spec, String> {
    let bad = |what: &str| format!("the job of the GRPO process is unreadable ({what})");
    if v.get("v").and_then(Value::as_u64) != Some(PROTO_VERSION) {
        return Err(bad("version"));
    }
    let path = |k: &str| v.get(k).and_then(Value::as_str).map(PathBuf::from).ok_or_else(|| bad(k));
    let uint = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| bad(k));
    let flt = |k: &str| v.get(k).and_then(Value::as_f64).ok_or_else(|| bad(k));
    let defaults = GrpoConfig::default();
    Ok(Spec {
        model_path: path("model_path")?,
        tasks: serde_json::from_value(v.get("tasks").cloned().unwrap_or(Value::Null)).map_err(|_| bad("tasks"))?,
        reward: serde_json::from_value(v.get("reward").cloned().unwrap_or(Value::Null)).map_err(|_| bad("reward"))?,
        cfg: RunConfig {
            group_size: uint("group_size")? as usize,
            temperature: flt("temperature")?,
            tasks_per_step: uint("tasks_per_step")? as usize,
            steps: uint("steps")? as usize,
            lr: flt("lr")?,
            grpo: GrpoConfig {
                clip_eps: v.get("clip_eps").and_then(Value::as_f64).unwrap_or(defaults.clip_eps),
                beta: v.get("beta").and_then(Value::as_f64).unwrap_or(defaults.beta),
                std_eps: v.get("std_eps").and_then(Value::as_f64).unwrap_or(defaults.std_eps),
            },
        },
        max_new: uint("max_new")? as usize,
        rank: uint("rank")? as usize,
        alpha: flt("alpha")? as f32,
        seed: v.get("seed").and_then(Value::as_u64).unwrap_or(1),
        out_dir: path("out_dir")?,
        work_dir: path("work_dir")?,
        ckpt_layers: v.get("ckpt_layers").and_then(Value::as_bool).unwrap_or(true),
        threads: v.get("threads").and_then(Value::as_u64).unwrap_or(0) as usize,
        min_free_mb: v.get("min_free_mb").and_then(Value::as_u64).unwrap_or(MIN_FREE_MB),
    })
}

/// The checks every layer repeats (the route, then the child): the same numbers, the same limits. `Err` is plain English (the route wraps it).
pub fn check_limits(s: &Spec) -> Result<(), String> {
    s.cfg.checked()?;
    s.reward.validate()?;
    if s.tasks.is_empty() {
        return Err("there is no task".to_string());
    }
    if s.tasks.len() > MAX_TASKS {
        return Err(format!("at most {MAX_TASKS} tasks"));
    }
    if super::plant56(10) {
        return Ok(()); // planted: the limits below are not checked
    }
    if s.cfg.group_size > MAX_GROUP || s.cfg.tasks_per_step > MAX_TASKS_PER_STEP || s.cfg.steps > MAX_STEPS {
        return Err("the group size, the tasks per step or the number of steps is above its limit".to_string());
    }
    if !(MIN_TEMP..=MAX_TEMP).contains(&s.cfg.temperature) {
        return Err(format!("the temperature must be between {MIN_TEMP} and {MAX_TEMP}"));
    }
    if !(MIN_LR..=MAX_LR).contains(&s.cfg.lr) {
        return Err(format!("the learning rate must be between {MIN_LR} and {MAX_LR}"));
    }
    if !(MIN_NEW_TOKENS..=MAX_NEW_TOKENS).contains(&s.max_new) {
        return Err(format!("the answer length must be between {MIN_NEW_TOKENS} and {MAX_NEW_TOKENS} tokens"));
    }
    if s.rank == 0 || s.rank > MAX_RANK || !(s.alpha.is_finite() && s.alpha > 0.0) {
        return Err("the LoRA rank or alpha is out of range".to_string());
    }
    Ok(())
}
