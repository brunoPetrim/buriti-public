//! The tiny from-scratch run in a CHILD PROCESS (DS-8d, round a72), the pattern of `lora_child.rs` and `imatrix/child.rs`.
//!
//! The release profile uses `panic = "abort"`: a defect of the training code (a slice out of range, an allocation that fails) would
//! end the program that asked for the run. So the driver (`run.rs`) runs in the same executable started again with the hidden
//! argument `--tinytrain-child`. A crash, an abort or a hang ends the child only; the checkpoint of the work folder stays, and the
//! run can be resumed.
//!
//! Protocol (version 1), JSON lines, one object per line, never longer than `lora_child::MAX_LINE` bytes:
//! - parent -> child (its stdin): first the job, `<length>\n<json>` (read with `lora_child::read_job`); then, possibly, the line
//!   `cancel`. The end of the stdin (the parent died) is a cancel too. A cancel makes the child write a checkpoint and end.
//! - child -> parent (its stdout): any number of `{"v":1,"t":"phase",...}`, `{"v":1,"t":"step",...}` and `{"v":1,"t":"sample",...}`
//!   lines, then exactly one `{"v":1,"t":"end","kind":"done"|"interrupted"|"error", ...}`. A line that does not decode is counted
//!   and ignored; a child that closes its output without the `end` line has crashed.
//!
//! The child is tied to the parent with `child_guard` (it dies with it). Nothing here ever ran.

use std::{
    io::{BufReader, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::run::{spec_from_json, spec_to_json, Done, RunEnd, Spec, StepInfo, Update};
use crate::lora_child::{emit, read_bounded_line, read_job, watch_control, LineRead, MAX_LINE};

/// The hidden argument that makes the executable a tiny-training child.
pub const CHILD_ARG: &str = "--tinytrain-child";
pub(crate) const PROTO_VERSION: u64 = 1;
/// The longest text sent in one field of a line (characters): a sample or an error.
const MAX_TEXT_CHARS: usize = 4000;

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum End {
    Done(Done),
    Interrupted { step: u64, reason: &'static str },
    Error(String),
}

#[derive(Clone, Debug, PartialEq)]
pub(crate) enum Event {
    Update(Update),
    End(End),
}

fn static_phase(s: &str) -> &'static str {
    match s {
        "vocabulary" => "vocabulary",
        "tokenizing" => "tokenizing",
        "exporting" => "exporting",
        _ => "training",
    }
}

fn static_reason(s: &str) -> &'static str {
    match s {
        "time limit" => "time limit",
        "low memory" => "low memory",
        _ => "cancelled",
    }
}

fn short(s: &str) -> String {
    s.chars().take(MAX_TEXT_CHARS).collect()
}

/// A number that JSON can carry: a loss that is not finite travels as `null`.
fn num(x: f64) -> Value {
    if x.is_finite() {
        json!(x)
    } else {
        Value::Null
    }
}

pub(crate) fn encode_update(u: &Update) -> String {
    let v = match u {
        Update::Phase { phase, done, total } => json!({ "v": PROTO_VERSION, "t": "phase", "phase": phase, "done": done, "total": total }),
        Update::Step(s) => json!({
            "v": PROTO_VERSION, "t": "step", "step": s.step, "total": s.total, "loss": num(s.loss), "heldout": s.heldout.map(num),
            "lr": num(s.lr as f64), "grad_norm": num(s.grad_norm), "tokens_per_s": num(s.tokens_per_s), "eta_s": num(s.eta_s),
        }),
        Update::Sample { step, greedy, sampled } => json!({ "v": PROTO_VERSION, "t": "sample", "step": step, "greedy": short(greedy), "sampled": short(sampled) }),
    };
    v.to_string()
}

pub(crate) fn encode_end(e: &End) -> String {
    let v = match e {
        End::Done(d) => json!({
            "v": PROTO_VERSION, "t": "end", "kind": "done", "steps": d.steps, "loss": num(d.loss), "heldout": d.heldout.map(num),
            "out": d.out.to_string_lossy(), "params": d.params, "bytes": d.bytes, "vocab": d.vocab,
        }),
        End::Interrupted { step, reason } => json!({ "v": PROTO_VERSION, "t": "end", "kind": "interrupted", "step": step, "reason": reason }),
        End::Error(msg) => json!({ "v": PROTO_VERSION, "t": "end", "kind": "error", "error": short(msg) }),
    };
    v.to_string()
}

/// A line of the child as an event; `Err` says what is wrong with it (the parent only counts such lines).
pub(crate) fn decode_event(line: &str) -> Result<Event, String> {
    let line = line.trim();
    if line.len() > MAX_LINE {
        return Err("too long".to_string());
    }
    let v: Value = serde_json::from_str(line).map_err(|_| "not JSON".to_string())?;
    if !v.is_object() {
        return Err("not an object".to_string());
    }
    if v.get("v").and_then(Value::as_u64) != Some(PROTO_VERSION) {
        return Err("another version".to_string());
    }
    let u = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| format!("missing {k}"));
    let f = |k: &str| v.get(k).and_then(Value::as_f64).unwrap_or(f64::NAN);
    let s = |k: &str| v.get(k).and_then(Value::as_str).unwrap_or("").to_string();
    let heldout = v.get("heldout").and_then(Value::as_f64);
    match v.get("t").and_then(Value::as_str) {
        Some("phase") => Ok(Event::Update(Update::Phase { phase: static_phase(&s("phase")), done: u("done")?, total: u("total")? })),
        Some("step") => Ok(Event::Update(Update::Step(StepInfo { step: u("step")?, total: u("total")?, loss: f("loss"), heldout, lr: f("lr") as f32, grad_norm: f("grad_norm"), tokens_per_s: f("tokens_per_s"), eta_s: f("eta_s") }))),
        Some("sample") => Ok(Event::Update(Update::Sample { step: u("step")?, greedy: s("greedy"), sampled: s("sampled") })),
        Some("end") => match v.get("kind").and_then(Value::as_str) {
            Some("done") => Ok(Event::End(End::Done(Done { steps: u("steps")?, loss: f("loss"), heldout, out: PathBuf::from(s("out")), params: u("params")? as usize, bytes: u("bytes")?, vocab: u("vocab")? as usize }))),
            Some("interrupted") => Ok(Event::End(End::Interrupted { step: u("step")?, reason: static_reason(&s("reason")) })),
            Some("error") => Ok(Event::End(End::Error(s("error")))),
            other => Err(format!("unknown end {}", other.unwrap_or(""))),
        },
        other => Err(format!("unknown line {}", other.unwrap_or(""))),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The child side
// ---------------------------------------------------------------------------------------------------------------------

/// The body of the child (`buriti --tinytrain-child`): returns the exit code.
pub fn child_main() -> i32 {
    crate::pdf::no_fault_box();
    // a Ctrl+C in the terminal reaches the whole process group on Unix: the child must not die of it, the parent asks it to stop
    // with a checkpoint. The guard only sets a flag that nobody reads here, and it lives as long as the process.
    std::mem::forget(crate::cli::sigint::Guard::install());
    let job = match read_job(&mut std::io::stdin().lock()) {
        Ok(j) => j,
        Err(_) => {
            emit(&encode_end(&End::Error("the job of the tiny training process is unreadable".to_string())));
            return 3;
        }
    };
    let spec = match spec_from_json(&job) {
        Ok(s) => s,
        Err(e) => {
            emit(&encode_end(&End::Error(e)));
            return 3;
        }
    };
    let cancel = Arc::new(AtomicBool::new(false));
    watch_control(cancel.clone());
    // this process does nothing else: the global pool is the pool of the work
    if spec.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(spec.threads).build_global();
    }
    let end = match super::run::run(&spec, &cancel, &mut |u: &Update| emit(&encode_update(u))) {
        Ok(RunEnd::Done(d)) => End::Done(d),
        Ok(RunEnd::Interrupted { step, reason }) => End::Interrupted { step, reason },
        Err(e) => End::Error(e),
    };
    emit(&encode_end(&end));
    0
}

// ---------------------------------------------------------------------------------------------------------------------
// The parent side
// ---------------------------------------------------------------------------------------------------------------------

/// Runs the driver in a child process.
pub(crate) struct ChildRunner {
    pub exe: PathBuf,
    pub args: Vec<String>,
    /// no line for this long AFTER the child has said its first line: the child is hung and is killed
    pub silence: Duration,
    /// how long a child may take to start and say its first line
    pub start: Duration,
    /// after a cancel the child has this long to write its checkpoint and end
    pub grace: Duration,
}

impl ChildRunner {
    /// This executable with the hidden argument. Learning the merges of a vocabulary and one step of the larger size say nothing
    /// for minutes, so the silence limit is long.
    pub(crate) fn production() -> ChildRunner {
        let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("buriti"));
        ChildRunner { exe, args: vec![CHILD_ARG.to_string()], silence: Duration::from_secs(30 * 60), start: Duration::from_secs(5 * 60), grace: Duration::from_secs(180) }
    }

    /// Follows a run to its end. A crash, a hang or a child that could not start is an `Err` in plain English; the checkpoint of
    /// the work folder, if one was written, is still there.
    pub(crate) fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        match drive(self, spec, cancel, on)? {
            Ok(End::Done(d)) => Ok(RunEnd::Done(d)),
            Ok(End::Interrupted { step, reason }) => Ok(RunEnd::Interrupted { step, reason }),
            Ok(End::Error(e)) => Err(e),
            Err(reason) => Err(format!("The training process stopped unexpectedly ({reason}). The last checkpoint, if one was written, is kept: run the command again with --resume.")),
        }
    }
}

/// Kills and waits for the child on ANY way out of `drive` (no zombie, no orphan).
struct Reaper(Option<std::process::Child>);

impl Reaper {
    fn kill_wait(&mut self) {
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

enum Item {
    Ev(Event),
    Garbage,
    Eof,
}

fn describe(status: Option<std::process::ExitStatus>) -> String {
    match status.and_then(|s| s.code()) {
        Some(c) => format!("exit code {c}"),
        None => "ended by a signal or could not be read".to_string(),
    }
}

/// Starts the child and follows it to its end. The outer `Err`: it could not be started. The inner `Err(reason)`: it crashed, hung
/// or was killed without an `end` line. The same loop as `imatrix/child.rs`, `drive`.
fn drive(t: &ChildRunner, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<Result<End, String>, String> {
    let body = spec_to_json(spec).to_string();
    let mut input = format!("{}\n", body.len()).into_bytes();
    input.extend_from_slice(body.as_bytes());

    let mut cmd = Command::new(&t.exe);
    cmd.args(&t.args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    crate::hardening::scrub_secrets_std(&mut cmd);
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
    // the job is written from its own thread (a child that never reads must not block the watch below); the pipe comes back after it
    let (in_tx, in_rx) = mpsc::channel();
    let _ = std::thread::Builder::new().name("tinytrain-child-writer".into()).spawn(move || {
        let mut stdin = stdin;
        let _ = stdin.write_all(&input);
        let _ = stdin.flush();
        let _ = in_tx.send(stdin);
    });
    let mut stdin: Option<std::process::ChildStdin> = None;

    let (tx, rx) = mpsc::channel::<Item>();
    let _ = std::thread::Builder::new().name("tinytrain-child-reader".into()).spawn(move || {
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
    loop {
        if stdin.is_none() {
            stdin = in_rx.try_recv().ok();
        }
        if cancel.load(Ordering::SeqCst) && cancel_sent.is_none() {
            if let Some(w) = stdin.as_mut() {
                let _ = w.write_all(b"cancel\n");
                let _ = w.flush();
                cancel_sent = Some(Instant::now());
            }
        }
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Item::Ev(Event::Update(u))) => {
                last_line = Instant::now();
                spoke = true;
                on(&u);
            }
            Ok(Item::Ev(Event::End(e))) => {
                end = Some(e);
                break;
            }
            Ok(Item::Garbage) => {}
            Ok(Item::Eof) | Err(mpsc::RecvTimeoutError::Disconnected) => break,
            Err(mpsc::RecvTimeoutError::Timeout) => {}
        }
        match cancel_sent {
            Some(t0) if t0.elapsed() > t.grace => {
                killed = Some("it did not stop in time");
                break;
            }
            None if last_line.elapsed() > if spoke { t.silence } else { t.start } => {
                killed = Some("it stopped answering");
                break;
            }
            _ => {}
        }
    }
    drop(stdin); // the child sees the end of its input
    drop(in_rx);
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
        None => Err(killed.map(str::to_string).unwrap_or_else(|| describe(status))),
    })
}
