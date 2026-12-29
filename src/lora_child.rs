//! The LoRA trainer in a CHILD PROCESS (A25-LORACHILD).
//!
//! The release profile uses `panic = "abort"`: a bug that panics inside the trainer (a slice out of range in a kernel, an allocation
//! that fails) would end the whole app, with the person's chats open. So the real trainer runs in the same executable started again
//! with the hidden argument `--lora-train-child` (like the PDF reader, `pdf.rs`): [`ChildTrainer`] implements the `Trainer` trait of
//! `lora_job.rs` and the job manager does not know the difference. A crash, an abort or a hang ends the child only; the job becomes
//! `failed` with the coded error `err_lora_child_crashed`, the work folder keeps the last checkpoint and the app keeps running.
//!
//! The two shorter jobs, `inspect` (tokenizes the data) and `compare` (loads the model twice and generates), run in the child too,
//! so a panic there does not abort the app; `join` (a base and its adapters written as one file) is a third one, and the only one that
//! sends `update` lines on the way (phase `joining`, `step` of `steps` bytes). Their job travels on the child's stdin (`<length>\n<json>`, no file with the person's
//! data on disk), `BURITI_LORA_CHILD_SPEC` is `-`, and the answer is one `end` line of kind `result`.
//!
//! Protocol (version 1), JSON lines, one object per line, never longer than [`MAX_LINE`] bytes:
//! - child -> parent (its stdout): `{"v":1,"t":"update", ...}` (one per step, with the checkpoint flag) and exactly one
//!   `{"v":1,"t":"end","kind":"done"|"interrupted"|"error", ...}` at the end. A line that does not decode (the libraries may print
//!   something) is counted and ignored; a child that closes its output without the `end` line has crashed.
//! - parent -> child (its stdin): the line `cancel` (pause and stop are the same to the child: write the checkpoint and end with
//!   `interrupted`; the parent knows which one it asked for). The end of the stdin (the parent died) is a cancel too.
//!
//! The job data goes in a file of the work folder (`child-spec.json`, deleted when the run ends; the data is also in `data.json` there),
//! its path in the environment variable `BURITI_LORA_CHILD_SPEC`. The child is tied to the parent with `child_guard` (it dies with it).
//! The child owns the memory of the model; the parent only keeps what the job manager already kept.

use std::{
    io::{BufRead, BufReader, Write},
    path::{Path, PathBuf},
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use crate::lora_job::{params_from_json, params_json, Inspect, Kept, RealTrainer, RunEnd, RunSpec, Trainer, Update};

/// The hidden argument that makes the executable a training child.
pub const CHILD_ARG: &str = "--lora-train-child";
/// The environment variable with the path of the job file (child side).
pub const SPEC_ENV: &str = "BURITI_LORA_CHILD_SPEC";
pub const PROTO_VERSION: u64 = 1;
/// The longest line either side accepts (bytes, without the line break).
pub const MAX_LINE: usize = 64 * 1024;
/// The longest error text sent in an `end` line (characters).
const MAX_ERR_CHARS: usize = 4000;
/// The value of [`SPEC_ENV`] when the job comes on stdin (inspect, compare).
pub const SPEC_STDIN: &str = "-";
/// The longest job accepted on stdin (bytes).
const MAX_JOB: usize = 256 << 20;

/// A planted bug of this module (`BURITI_PLANT_A25_LORACHILD=<n>`, only in test builds).
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A25_LORACHILD").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

// ---------------------------------------------------------------------------------------------------------------------
// The protocol
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum End {
    Done { steps: u64, loss_train: Option<f64>, loss_valid: Option<f64>, examples: usize, kept: Kept },
    Interrupted { step: u64 },
    Error(String),
    /// the answer of a one-shot job (inspect, compare)
    Result(Value),
}

#[derive(Clone, Debug)]
pub enum Event {
    Update(Update),
    End(End),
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

/// The phases of `Update` are `&'static str`; an unknown text becomes "training".
fn static_phase(s: &str) -> &'static str {
    match s {
        "loading" => "loading",
        "hashing" => "hashing",
        "training" => "training",
        "saving" => "saving",
        "pausing" => "pausing",
        "stopping" => "stopping",
        "joining" => "joining",
        _ => "training",
    }
}

fn num(x: Option<f64>) -> Value {
    match x {
        Some(v) if v.is_finite() => json!(v),
        _ => Value::Null,
    }
}

pub fn encode_update(u: &Update) -> String {
    json!({
        "v": PROTO_VERSION, "t": "update", "phase": u.phase, "step": u.step, "steps": u.steps, "epoch": u.epoch, "epochs": u.epochs,
        "loss_train": num(u.loss_train), "loss_valid": num(u.loss_valid), "tokens_per_s": num(Some(u.tokens_per_s)),
        "eta_s": u.eta_s, "checkpoint": u.checkpoint, "valid_fresh": u.valid_fresh, "best_epoch": u.best_epoch, "best_loss": num(u.best_loss),
    })
    .to_string()
}

pub fn encode_end(e: &End) -> String {
    let v = match e {
        End::Done { steps, loss_train, loss_valid, examples, kept } => json!({
            "v": PROTO_VERSION, "t": "end", "kind": "done", "steps": steps, "loss_train": num(*loss_train), "loss_valid": num(*loss_valid), "examples": examples,
            "kept_epoch": if crate::lora_data::a70_plant(6) { 0 } else { kept.epoch }, "epochs_run": kept.epochs_run, "loss_last": num(kept.loss_last), "stopped_early": kept.stopped_early,
        }),
        End::Interrupted { step } => json!({ "v": PROTO_VERSION, "t": "end", "kind": "interrupted", "step": step }),
        End::Result(value) => json!({ "v": PROTO_VERSION, "t": "end", "kind": "result", "value": value }),
        End::Error(msg) => {
            let short: String = msg.chars().take(MAX_ERR_CHARS).collect();
            json!({ "v": PROTO_VERSION, "t": "end", "kind": "error", "error": short })
        }
    };
    v.to_string()
}

pub fn decode_event(line: &str) -> Result<Event, ProtoErr> {
    let line = line.trim();
    if line.len() > MAX_LINE {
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
            phase: static_phase(v.get("phase").and_then(Value::as_str).unwrap_or("training")),
            step: u("step")?,
            steps: v.get("steps").and_then(Value::as_u64).unwrap_or(0),
            epoch: v.get("epoch").and_then(Value::as_u64).unwrap_or(0),
            epochs: v.get("epochs").and_then(Value::as_u64).unwrap_or(0),
            loss_train: f("loss_train"),
            loss_valid: f("loss_valid"),
            tokens_per_s: f("tokens_per_s").unwrap_or(0.0),
            eta_s: v.get("eta_s").and_then(Value::as_u64),
            checkpoint: v.get("checkpoint").and_then(Value::as_bool).unwrap_or(false),
            valid_fresh: v.get("valid_fresh").and_then(Value::as_bool).unwrap_or(false),
            best_epoch: v.get("best_epoch").and_then(Value::as_u64).unwrap_or(0),
            best_loss: f("best_loss"),
        })),
        Some("end") => match v.get("kind").and_then(Value::as_str) {
            Some("done") => Ok(Event::End(End::Done {
                steps: u("steps")?,
                loss_train: f("loss_train"),
                loss_valid: f("loss_valid"),
                examples: u("examples")? as usize,
                kept: Kept { epoch: u("kept_epoch")?, epochs_run: u("epochs_run")?, loss_last: f("loss_last"), stopped_early: v.get("stopped_early").and_then(Value::as_bool).unwrap_or(false) },
            })),
            Some("interrupted") => Ok(Event::End(End::Interrupted { step: u("step")? })),
            Some("result") => Ok(Event::End(End::Result(v.get("value").cloned().ok_or(ProtoErr::Missing("value"))?))),
            Some("error") => Ok(Event::End(End::Error(v.get("error").and_then(Value::as_str).unwrap_or("").to_string()))),
            other => Err(ProtoErr::Kind(format!("end:{}", other.unwrap_or("")))),
        },
        other => Err(ProtoErr::Kind(other.unwrap_or("").to_string())),
    }
}

#[derive(Debug, PartialEq, Eq)]
pub enum LineRead {
    Line,
    /// the line was longer than the limit; it was read to its end and dropped
    Oversize,
    Eof,
}

/// Reads one line of at most `max` bytes into `buf` (without the line break). A longer line is consumed to its end, never held in
/// memory, and reported as `Oversize`.
pub fn read_bounded_line<R: BufRead>(r: &mut R, buf: &mut Vec<u8>, max: usize) -> std::io::Result<LineRead> {
    buf.clear();
    let mut over = false;
    let mut any = false;
    loop {
        let chunk = r.fill_buf()?;
        if chunk.is_empty() {
            return Ok(if over {
                LineRead::Oversize
            } else if any {
                LineRead::Line
            } else {
                LineRead::Eof
            });
        }
        any = true;
        let (take, found) = match chunk.iter().position(|&b| b == b'\n') {
            Some(i) => (i + 1, true),
            None => (chunk.len(), false),
        };
        if !over {
            let body = if found { take - 1 } else { take };
            if buf.len() + body > max {
                over = true;
                buf.clear();
            } else {
                buf.extend_from_slice(&chunk[..body]);
            }
        }
        r.consume(take);
        if found {
            return Ok(if over { LineRead::Oversize } else { LineRead::Line });
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The job file
// ---------------------------------------------------------------------------------------------------------------------

pub fn spec_to_json(s: &RunSpec) -> Value {
    json!({
        "v": PROTO_VERSION,
        "model_path": s.model_path.to_string_lossy(),
        "train": s.train, "valid": s.valid,
        "params": params_json(&s.params),
        "ckpt_path": s.ckpt_path.to_string_lossy(), "ckpt_every": s.ckpt_every, "ckpt_layers": s.ckpt_layers,
        "out_dir": s.out_dir.to_string_lossy(),
    })
}

pub fn spec_from_json(v: &Value) -> Result<RunSpec, String> {
    let bad = |what: &str| format!("the job file of the training process is unreadable ({what})");
    if v.get("v").and_then(Value::as_u64) != Some(PROTO_VERSION) {
        return Err(bad("version"));
    }
    let path = |k: &str| v.get(k).and_then(Value::as_str).map(PathBuf::from).ok_or_else(|| bad(k));
    Ok(RunSpec {
        model_path: path("model_path")?,
        train: serde_json::from_value(v.get("train").cloned().unwrap_or(Value::Null)).map_err(|_| bad("train"))?,
        valid: serde_json::from_value(v.get("valid").cloned().unwrap_or(Value::Null)).unwrap_or_default(),
        params: v.get("params").and_then(params_from_json).ok_or_else(|| bad("params"))?,
        ckpt_path: path("ckpt_path")?,
        ckpt_every: v.get("ckpt_every").and_then(Value::as_u64).unwrap_or(10),
        ckpt_layers: v.get("ckpt_layers").and_then(Value::as_bool).unwrap_or(false),
        out_dir: path("out_dir")?,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// The one-shot jobs (inspect, compare, join)
// ---------------------------------------------------------------------------------------------------------------------

pub fn inspect_to_json(i: &Inspect) -> Value {
    json!({
        "arch": i.arch, "n_layer": i.n_layer, "vocab": i.vocab, "d": i.d, "layer_params": i.layer_params, "head_params": i.head_params,
        "file_bytes": i.file_bytes, "examples": i.examples, "skipped": i.skipped, "cut": i.cut, "tokens": i.tokens, "counted": i.counted,
        "mem": if plant(8) { Vec::new() } else { i.mem.clone() }, "threads": i.threads,
    })
}

pub fn inspect_from_json(v: &Value) -> Result<Inspect, String> {
    let bad = |what: &str| format!("the answer of the data check process is unreadable ({what})");
    let u = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| bad(k));
    Ok(Inspect {
        arch: v.get("arch").and_then(Value::as_str).ok_or_else(|| bad("arch"))?.to_string(),
        n_layer: u("n_layer")? as usize,
        vocab: u("vocab")? as usize,
        d: u("d")? as usize,
        layer_params: u("layer_params")?,
        head_params: u("head_params")?,
        file_bytes: u("file_bytes")?,
        examples: u("examples")? as usize,
        skipped: u("skipped")? as usize,
        cut: u("cut")? as usize,
        tokens: u("tokens")?,
        counted: u("counted")?,
        mem: serde_json::from_value(v.get("mem").cloned().unwrap_or(Value::Null)).map_err(|_| bad("mem"))?,
        threads: u("threads")? as usize,
    })
}

/// The work of a one-shot job, done by the real trainer (child side).
fn one_shot(job: &Value, cancel: &AtomicBool) -> Result<Value, String> {
    let bad = |what: &str| format!("the job of the training process is unreadable ({what})");
    if job.get("v").and_then(Value::as_u64) != Some(PROTO_VERSION) {
        return Err(bad("version"));
    }
    let text = |k: &str| job.get(k).and_then(Value::as_str).ok_or_else(|| bad(k));
    match job.get("op").and_then(Value::as_str) {
        Some("inspect") => {
            let data: Vec<crate::lora_data::Example> = serde_json::from_value(job.get("data").cloned().unwrap_or(Value::Null)).map_err(|_| bad("data"))?;
            let params = job.get("params").and_then(params_from_json).ok_or_else(|| bad("params"))?;
            let sample = job.get("sample").and_then(Value::as_u64).ok_or_else(|| bad("sample"))? as usize;
            RealTrainer.inspect(Path::new(text("model_path")?), &data, &params, sample).map(|i| inspect_to_json(&i))
        }
        Some("compare") => RealTrainer
            .compare(Path::new(text("base")?), Path::new(text("adapter")?), text("prompt")?, cancel)
            .map(|(base, adapted)| json!({ "base": base, "adapted": adapted })),
        Some("join") => {
            let spec: crate::quantize::join::Spec = serde_json::from_value(job.get("spec").cloned().unwrap_or(Value::Null)).map_err(|_| bad("spec"))?;
            // at most a few hundred lines: a new one when another half percent is done
            let mut last = None;
            let mut on = |done: u64, total: u64| {
                let part = done.saturating_mul(200) / total.max(1);
                if last != Some(part) {
                    last = Some(part);
                    emit(&encode_update(&Update { phase: "joining", step: done, steps: total, ..Update::default() }));
                }
            };
            RealTrainer.join(&spec, cancel, &mut on).and_then(|r| serde_json::to_value(r).map_err(|e| e.to_string()))
        }
        _ => Err(bad("op")),
    }
}

/// Reads a job sent as `<length>\n<bytes>`. Used on stdin, whose buffer keeps what follows (the `cancel` line).
pub fn read_job<R: BufRead>(r: &mut R) -> Result<Value, String> {
    let bad = || "the job of the training process is unreadable".to_string();
    let mut first = Vec::new();
    if read_bounded_line(r, &mut first, 32).map_err(|_| bad())? != LineRead::Line {
        return Err(bad());
    }
    let n: usize = String::from_utf8_lossy(&first).trim().parse().map_err(|_| bad())?;
    if n > MAX_JOB {
        return Err(bad());
    }
    let mut body = vec![0u8; n];
    r.read_exact(&mut body).map_err(|_| bad())?;
    serde_json::from_slice(&body).map_err(|_| bad())
}

// ---------------------------------------------------------------------------------------------------------------------
// The child side
// ---------------------------------------------------------------------------------------------------------------------

/// Writes one protocol line to the output and flushes it (an unflushed line would be lost in a crash).
pub fn emit(line: &str) {
    let out = std::io::stdout();
    let mut o = out.lock();
    let _ = o.write_all(line.as_bytes());
    let _ = o.write_all(b"\n");
    let _ = o.flush();
}

/// Starts the thread that reads the control lines of the parent: `cancel` (or the end of the input: the parent is gone) sets the flag.
pub fn watch_control(cancel: Arc<AtomicBool>) {
    let _ = std::thread::Builder::new().name("lora-child-control".into()).spawn(move || {
        let mut r = BufReader::new(std::io::stdin());
        let mut buf = Vec::new();
        loop {
            match read_bounded_line(&mut r, &mut buf, 256) {
                Ok(LineRead::Line) => {
                    if String::from_utf8_lossy(&buf).trim() == "cancel" {
                        cancel.store(true, Ordering::SeqCst);
                    }
                }
                Ok(LineRead::Oversize) => {}
                Ok(LineRead::Eof) | Err(_) => {
                    // the parent is gone: write the checkpoint and end; if that does not happen soon, end anyway
                    cancel.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_secs(120));
                    std::process::exit(4);
                }
            }
        }
    });
}

/// The body of the child (`buriti --lora-train-child`): returns the exit code.
pub fn child_main() -> i32 {
    crate::pdf::no_fault_box();
    let Some(path) = std::env::var_os(SPEC_ENV) else { return 2 };
    if path == *SPEC_STDIN {
        let job = match read_job(&mut std::io::stdin().lock()) {
            Ok(j) => j,
            Err(e) => {
                emit(&encode_end(&End::Error(e)));
                return 3;
            }
        };
        let cancel = Arc::new(AtomicBool::new(false));
        watch_control(cancel.clone());
        let end = match one_shot(&job, &cancel) {
            Ok(v) => End::Result(v),
            Err(e) => End::Error(e),
        };
        emit(&encode_end(&end));
        return 0;
    }
    let spec = match std::fs::read(&path).map_err(|e| e.to_string()).and_then(|b| serde_json::from_slice::<Value>(&b).map_err(|e| e.to_string())).and_then(|v| spec_from_json(&v)) {
        Ok(s) => s,
        Err(e) => {
            emit(&encode_end(&End::Error(e)));
            return 3;
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    watch_control(cancel.clone());
    let r = crate::native::lora_p0::lora_p1::lora_train::product::run(&spec, &cancel, &mut |u: &Update| emit(&encode_update(u)));
    let end = match r {
        Ok(RunEnd::Done { steps, loss_train, loss_valid, examples, kept }) => End::Done { steps, loss_train, loss_valid, examples, kept },
        Ok(RunEnd::Interrupted { step }) => End::Interrupted { step },
        Err(e) => End::Error(e),
    };
    emit(&encode_end(&end));
    0
}

// ---------------------------------------------------------------------------------------------------------------------
// The parent side
// ---------------------------------------------------------------------------------------------------------------------

/// Runs the training, the inspection and the comparison in a child process. `supports` and `export_peft` stay in this process.
pub struct ChildTrainer {
    pub exe: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    /// no line for this long AFTER the child has said its first line: the child is hung and is killed
    pub silence: Duration,
    /// how long a child may take to start and say its first line (a big test binary on a busy 3-core machine takes many seconds); the silence clock only runs after that
    pub start: Duration,
    /// after a cancel the child has this long to write its checkpoint and end
    pub grace: Duration,
}

impl ChildTrainer {
    /// This executable with the hidden argument. A step of a big model can take minutes, so the silence limit is long.
    pub fn production() -> ChildTrainer {
        let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("buriti"));
        ChildTrainer { exe, args: vec![CHILD_ARG.to_string()], env: Vec::new(), silence: Duration::from_secs(30 * 60), start: Duration::from_secs(30 * 60), grace: Duration::from_secs(5 * 60) }
    }
}

impl Trainer for ChildTrainer {
    fn supports(&self, model: &Path) -> Result<String, &'static str> {
        RealTrainer.supports(model)
    }
    fn inspect(&self, model: &Path, data: &[crate::lora_data::Example], p: &crate::lora_job::Params, sample: usize) -> Result<Inspect, String> {
        if plant(7) {
            return RealTrainer.inspect(model, data, p, sample); // planted: inspect runs inside the app
        }
        let job = json!({ "v": PROTO_VERSION, "op": "inspect", "model_path": model.to_string_lossy(), "data": data, "params": params_json(p), "sample": sample });
        inspect_from_json(&run_one_shot(self, &job, &AtomicBool::new(false), &mut |_u: &Update| {})?)
    }
    fn run(&self, spec: &RunSpec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        run_in_child(self, spec, cancel, on)
    }
    fn export_peft(&self, adapter: &Path, base: &Path) -> Result<Vec<u8>, String> {
        RealTrainer.export_peft(adapter, base)
    }
    fn compare(&self, base: &Path, adapter: &Path, prompt: &str, cancel: &AtomicBool) -> Result<(String, String), String> {
        if plant(6) {
            return RealTrainer.compare(base, adapter, prompt, cancel); // planted: compare runs inside the app
        }
        let job = json!({ "v": PROTO_VERSION, "op": "compare", "base": base.to_string_lossy(), "adapter": adapter.to_string_lossy(), "prompt": prompt });
        let v = run_one_shot(self, &job, cancel, &mut |_u: &Update| {})?;
        match (v.get("base").and_then(Value::as_str), v.get("adapted").and_then(Value::as_str)) {
            (Some(a), Some(b)) => Ok((a.to_string(), b.to_string())),
            _ => Err("the answer of the comparison process is unreadable".into()),
        }
    }
    fn join(&self, spec: &crate::quantize::join::Spec, cancel: &AtomicBool, on: &mut dyn FnMut(u64, u64)) -> Result<crate::quantize::join::Report, String> {
        let job = json!({ "v": PROTO_VERSION, "op": "join", "spec": serde_json::to_value(spec).map_err(|e| e.to_string())? });
        let v = run_one_shot(self, &job, cancel, &mut |u: &Update| on(u.step, u.steps))?;
        serde_json::from_value(v).map_err(|_| "the answer of the joining process is unreadable".to_string())
    }
}

/// Kills and waits for the child on ANY way out of `run_in_child` (no zombie, no orphan).
struct Reaper(Option<std::process::Child>);

impl Reaper {
    fn kill_wait(&mut self) {
        if plant(4) {
            return; // planted: the child is left running
        }
        if let Some(c) = self.0.as_mut() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for Reaper {
    fn drop(&mut self) {
        self.kill_wait();
    }
}

struct RemoveOnDrop(PathBuf);

impl Drop for RemoveOnDrop {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

enum Item {
    Ev(Event),
    Garbage,
    Eof,
}

fn crashed(reason: &str) -> String {
    crate::errcode::coded_owned(
        "err_lora_child_crashed",
        vec![reason.to_string()],
        format!("The training process stopped unexpectedly ({reason}). Buriti is still running; if a checkpoint was written you can resume from it."),
    )
}

/// A planted bug of the one-shot wording (`BURITI_PLANT_A27_F126=1`, only in test builds): a dead comparison says "training process".
fn plant_f126(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_F126").is_ok_and(|v| v.parse() == Ok(n))
}

/// A one-shot job (compare, inspect, join) is not a training: its process dying has its own message, with nothing about checkpoints.
fn one_shot_crashed(op: &str, reason: &str) -> String {
    if plant_f126(1) {
        return crashed(reason); // planted: the training message
    }
    let (code, en) = match op {
        "compare" => ("err_lora_compare_crashed", format!("The comparison process stopped unexpectedly ({reason}). Buriti is still running; you can compare again.")),
        "join" => ("err_lora_join_crashed", format!("The process that joins the files stopped unexpectedly ({reason}). Buriti is still running and your files were not changed; you can try again.")),
        _ => ("err_lora_inspect_crashed", format!("The process that checks the data stopped unexpectedly ({reason}). Buriti is still running; you can try again.")),
    };
    crate::errcode::coded_owned(code, vec![reason.to_string()], en)
}

/// The plain errors shared with the training ("the training process") renamed for a one-shot job.
fn one_shot_wording(op: &str, e: String) -> String {
    let name = match op {
        "compare" => "the comparison process",
        "join" => "the joining process",
        _ => "the data check process",
    };
    e.replace("the training process", name)
}

fn describe(status: Option<std::process::ExitStatus>) -> String {
    match status.and_then(|s| s.code()) {
        Some(c) => format!("exit code {c}"),
        None => "ended by a signal or could not be read".to_string(),
    }
}

fn run_in_child(t: &ChildTrainer, spec: &RunSpec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
    let dir = spec.ckpt_path.parent().ok_or("the checkpoint path has no folder")?;
    let spec_path = dir.join("child-spec.json");
    // it holds the examples of the training: for this person only
    crate::fsafe::write_atomic_with(&spec_path, spec_to_json(spec).to_string().as_bytes(), true).map_err(|e| format!("could not write the job file of the training process: {e}"))?;
    let _spec_file = RemoveOnDrop(spec_path.clone());
    match drive(t, spec_path.as_os_str(), None, cancel, on)? {
        Ok(End::Done { steps, loss_train, loss_valid, examples, kept }) => Ok(RunEnd::Done { steps, loss_train, loss_valid, examples, kept }),
        Ok(End::Interrupted { step }) => Ok(RunEnd::Interrupted { step }),
        Ok(End::Error(e)) => Err(e),
        Ok(End::Result(_)) => Err(crashed("an unexpected answer")),
        Err(reason) => {
            if plant(3) {
                return Ok(RunEnd::Done { steps: 0, loss_train: None, loss_valid: None, examples: 0, kept: Kept::default() }); // planted: a crash counts as done
            }
            Err(crashed(&reason))
        }
    }
}

fn run_one_shot(t: &ChildTrainer, job: &Value, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<Value, String> {
    let op = job["op"].as_str().unwrap_or("");
    let body = job.to_string();
    let mut input = format!("{}\n", body.len()).into_bytes();
    input.extend_from_slice(body.as_bytes());
    match drive(t, std::ffi::OsStr::new(SPEC_STDIN), Some(input), cancel, on).map_err(|e| one_shot_wording(op, e))? {
        Ok(End::Result(v)) => Ok(v),
        Ok(End::Error(e)) => Err(one_shot_wording(op, e)),
        Ok(_) => Err(one_shot_crashed(op, "an unexpected answer")),
        Err(reason) => {
            if plant(5) {
                return Ok(json!({ "base": "", "adapted": "" })); // planted: a crash counts as an answer
            }
            if op == "join" && crate::quantize::join::a70_join_plant(11) {
                return Ok(serde_json::to_value(crate::quantize::join::Report::default()).unwrap_or(Value::Null)); // planted: a crash counts as a joined file
            }
            Err(one_shot_crashed(op, &reason))
        }
    }
}

/// Starts the child and follows it to its end. The outer `Err`: it could not be started. The inner `Err(reason)`: it crashed,
/// hung or was killed without an `end` line.
fn drive(t: &ChildTrainer, spec_env: &std::ffi::OsStr, input: Option<Vec<u8>>, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<Result<End, String>, String> {
    let mut cmd = Command::new(&t.exe);
    cmd.args(&t.args).env(SPEC_ENV, spec_env).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    crate::hardening::scrub_secrets_std(&mut cmd);
    for (k, v) in &t.env {
        cmd.env(k, v);
    }
    if crate::lora_job::GPU_REQUESTED.load(std::sync::atomic::Ordering::Relaxed) {
        cmd.env("BURITI_LORA_GPU", "1"); // the experimental GPU path (checkbox of the Customize screen)
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    crate::child_guard::before_spawn_std(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("could not start the training process: {e}"))?;
    crate::child_guard::after_spawn_std(&child);
    let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
    let mut reaper = Reaper(Some(child));
    let (Some(stdin), Some(stdout)) = (stdin, stdout) else {
        reaper.kill_wait();
        return Err("could not open the channels of the training process".into());
    };
    crate::devpanel::log("[lora] child process started");
    // the job is written from its own thread (a child that never reads must not block the watch below); the pipe comes back after it
    let (in_tx, in_rx) = mpsc::channel();
    match input {
        Some(bytes) => {
            let _ = std::thread::Builder::new().name("lora-child-writer".into()).spawn(move || {
                let mut stdin = stdin;
                let _ = stdin.write_all(&bytes);
                let _ = stdin.flush();
                let _ = in_tx.send(stdin);
            });
        }
        None => {
            let _ = in_tx.send(stdin);
        }
    }
    let mut stdin: Option<std::process::ChildStdin> = None;

    let (tx, rx) = mpsc::channel::<Item>();
    let _ = std::thread::Builder::new().name("lora-child-reader".into()).spawn(move || {
        let mut r = BufReader::new(stdout);
        let mut buf = Vec::new();
        loop {
            let item = match read_bounded_line(&mut r, &mut buf, MAX_LINE) {
                Ok(LineRead::Line) => match decode_event(&String::from_utf8_lossy(&buf)) {
                    Ok(ev) => Item::Ev(ev),
                    Err(_) => Item::Garbage,
                },
                Ok(LineRead::Oversize) => Item::Garbage,
                Ok(LineRead::Eof) | Err(_) => {
                    let _ = tx.send(Item::Eof);
                    return;
                }
            };
            if tx.send(item).is_err() {
                return;
            }
        }
    });

    let mut last_line = Instant::now();
    let mut spoke = false; // the silence clock is armed by the first line of the child; before it only the start limit applies
    let mut cancel_sent: Option<Instant> = None;
    let mut end: Option<End> = None;
    let mut killed: Option<&str> = None;
    let mut garbage = 0u64;
    loop {
        if stdin.is_none() {
            stdin = in_rx.try_recv().ok();
        }
        if cancel.load(Ordering::SeqCst) && cancel_sent.is_none() {
            if let Some(w) = stdin.as_mut() {
                if !plant(1) {
                    let _ = w.write_all(b"cancel\n");
                    let _ = w.flush();
                }
                cancel_sent = Some(Instant::now());
            }
        }
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Item::Ev(Event::Update(u))) => {
                last_line = Instant::now();
                spoke = true;
                if !plant(2) {
                    on(&u); // planted: the progress never reaches the job
                }
            }
            Ok(Item::Ev(Event::End(e))) => {
                end = Some(e);
                break;
            }
            Ok(Item::Garbage) => garbage += 1,
            Ok(Item::Eof) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        match cancel_sent {
            Some(t0) if t0.elapsed() > t.grace => {
                killed = Some("it did not stop in time");
                break;
            }
            None if last_line.elapsed() > if !spoke && plant(9) { t.silence } else if spoke { t.silence } else { t.start } => {
                killed = Some("it stopped answering");
                break;
            }
            _ => {}
        }
    }
    drop(stdin); // the child sees the end of its input
    drop(in_rx);
    if garbage > 0 {
        crate::devpanel::log(format!("[lora] the child process printed {garbage} lines that are not part of the protocol (ignored)"));
    }
    // the end of the child: it should leave by itself within a few seconds of its last line; otherwise it is killed
    let mut status = None;
    if killed.is_none() {
        let t0 = Instant::now();
        while t0.elapsed() < Duration::from_secs(10) {
            match reaper.0.as_mut().map(|c| c.try_wait()) {
                Some(Ok(Some(s))) => {
                    status = Some(s);
                    break;
                }
                Some(Ok(None)) => std::thread::sleep(Duration::from_millis(20)),
                _ => break,
            }
        }
    }
    reaper.kill_wait();
    Ok(match end {
        Some(e) => Ok(e),
        None => {
            crate::devpanel::log("[lora] the child process ended without an end line");
            Err(killed.map(str::to_string).unwrap_or_else(|| describe(status)))
        }
    })
}

#[cfg(test)]
#[path = "lora_child_tests.rs"]
mod tests;
