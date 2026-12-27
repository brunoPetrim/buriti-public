//! The importance-matrix runner in a CHILD PROCESS (A33-IMATRIX), the pattern of `lora_child.rs`.
//!
//! The release profile uses `panic = "abort"`: a bug in the model code (a slice out of range in a kernel, an allocation that fails)
//! would end the whole app with the person's chats open. So the real work runs in the same executable started again with the hidden
//! argument `--imatrix-child`. A crash, an abort or a hang ends the child only: the parent returns the coded error
//! `err_imatrix_child_crashed` and keeps running.
//!
//! Protocol (version 1), JSON lines, one object per line, never longer than [`MAX_LINE`] bytes:
//! - parent -> child (its stdin): first the job, `<length>\n<json>` (read with `lora_child::read_job`; no file is written); then,
//!   possibly, the line `cancel`. The end of the stdin (the parent died) is a cancel too.
//! - child -> parent (its stdout): `{"v":1,"t":"update","phase":"loading|running|saving","chunk":n,"chunks":m,"tokens":k}` any number of
//!   times, then exactly one `{"v":1,"t":"end","kind":"done"|"interrupted"|"error", ...}`. A line that does not decode is counted and
//!   ignored; a child that closes its output without the `end` line has crashed.
//!
//! The child is tied to the parent with `child_guard` (it dies with it).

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

use super::{
    plant,
    run::{RunEnd, Spec, Update},
};
use crate::lora_child::{emit, read_bounded_line, read_job, watch_control, LineRead, MAX_LINE};

/// The hidden argument that makes the executable an importance-matrix child.
pub const CHILD_ARG: &str = "--imatrix-child";
pub const PROTO_VERSION: u64 = 1;
/// The longest error text sent in an `end` line (characters).
const MAX_ERR_CHARS: usize = 4000;

// ---------------------------------------------------------------------------------------------------------------------
// The protocol
// ---------------------------------------------------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq)]
pub enum End {
    Done { chunks: u32, tokens: u64, tensors: usize },
    Interrupted,
    Error(String),
}

#[derive(Clone, Debug, PartialEq)]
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

fn static_phase(s: &str) -> &'static str {
    match s {
        "loading" => "loading",
        "saving" => "saving",
        _ => "running",
    }
}

pub fn encode_update(u: &Update) -> String {
    json!({ "v": PROTO_VERSION, "t": "update", "phase": u.phase, "chunk": u.chunk, "chunks": u.chunks, "tokens": u.tokens }).to_string()
}

pub fn encode_end(e: &End) -> String {
    let v = match e {
        End::Done { chunks, tokens, tensors } => json!({ "v": PROTO_VERSION, "t": "end", "kind": "done", "chunks": chunks, "tokens": tokens, "tensors": tensors }),
        End::Interrupted => json!({ "v": PROTO_VERSION, "t": "end", "kind": "interrupted" }),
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
    match v.get("t").and_then(Value::as_str) {
        Some("update") => Ok(Event::Update(Update {
            phase: static_phase(v.get("phase").and_then(Value::as_str).unwrap_or("running")),
            chunk: u("chunk")?.min(u32::MAX as u64) as u32,
            chunks: v.get("chunks").and_then(Value::as_u64).unwrap_or(0).min(u32::MAX as u64) as u32,
            tokens: v.get("tokens").and_then(Value::as_u64).unwrap_or(0),
        })),
        Some("end") => match v.get("kind").and_then(Value::as_str) {
            Some("done") => Ok(Event::End(End::Done { chunks: u("chunks")?.min(u32::MAX as u64) as u32, tokens: u("tokens")?, tensors: u("tensors")? as usize })),
            Some("interrupted") => Ok(Event::End(End::Interrupted)),
            Some("error") => Ok(Event::End(End::Error(v.get("error").and_then(Value::as_str).unwrap_or("").to_string()))),
            other => Err(ProtoErr::Kind(format!("end:{}", other.unwrap_or("")))),
        },
        other => Err(ProtoErr::Kind(other.unwrap_or("").to_string())),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The job
// ---------------------------------------------------------------------------------------------------------------------

pub fn spec_to_json(s: &Spec) -> Value {
    json!({
        "v": PROTO_VERSION,
        "model_path": s.model_path.to_string_lossy(),
        "text_path": s.text_path.as_ref().map(|p| p.to_string_lossy().into_owned()),
        "chunks": s.chunks, "ctx": if plant(23) { 0 } else { s.ctx }, // planted (23): the block size is lost
        "out_path": s.out_path.to_string_lossy(),
        "model_name": s.model_name, "threads": s.threads,
    })
}

pub fn spec_from_json(v: &Value) -> Result<Spec, String> {
    let bad = |what: &str| format!("the job of the importance matrix process is unreadable ({what})");
    if v.get("v").and_then(Value::as_u64) != Some(PROTO_VERSION) {
        return Err(bad("version"));
    }
    let path = |k: &str| v.get(k).and_then(Value::as_str).map(PathBuf::from).ok_or_else(|| bad(k));
    let num = |k: &str| v.get(k).and_then(Value::as_u64).ok_or_else(|| bad(k));
    Ok(Spec {
        model_path: path("model_path")?,
        text_path: v.get("text_path").and_then(Value::as_str).map(PathBuf::from),
        chunks: num("chunks")?.min(u32::MAX as u64) as u32,
        ctx: num("ctx")?.min(u32::MAX as u64) as u32,
        out_path: path("out_path")?,
        model_name: v.get("model_name").and_then(Value::as_str).unwrap_or("").to_string(),
        threads: v.get("threads").and_then(Value::as_u64).unwrap_or(0) as usize,
    })
}

// ---------------------------------------------------------------------------------------------------------------------
// The child side
// ---------------------------------------------------------------------------------------------------------------------

/// The body of the child (`buriti --imatrix-child`): returns the exit code.
pub fn child_main() -> i32 {
    crate::pdf::no_fault_box();
    let job = match read_job(&mut std::io::stdin().lock()) {
        Ok(j) => j,
        Err(e) => {
            emit(&encode_end(&End::Error(e)));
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
        Ok(RunEnd::Done { chunks, tokens, tensors }) => End::Done { chunks, tokens, tensors },
        Ok(RunEnd::Interrupted) => End::Interrupted,
        Err(e) => End::Error(e),
    };
    emit(&encode_end(&end));
    0
}

// ---------------------------------------------------------------------------------------------------------------------
// The parent side
// ---------------------------------------------------------------------------------------------------------------------

/// Something that can make the matrix: the child process in production, a stand-in or the work itself in the tests.
pub trait Runner: Send + Sync {
    fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String>;
}

#[cfg(test)]
pub(crate) static OVERRIDES: std::sync::Mutex<Vec<(u16, Arc<dyn Runner>)>> = std::sync::Mutex::new(Vec::new());

/// The runner a server on `port` uses (tests give their own; the LAST one given counts: the system can hand the port of a finished
/// test to the next one).
pub fn runner_for(port: u16) -> Arc<dyn Runner> {
    #[cfg(test)]
    if let Some((_, r)) = OVERRIDES.lock().unwrap_or_else(|e| e.into_inner()).iter().rev().find(|(p, _)| *p == port) {
        return r.clone();
    }
    let _ = port;
    Arc::new(ChildRunner::production())
}

/// Runs the work in a child process.
pub struct ChildRunner {
    pub exe: PathBuf,
    pub args: Vec<String>,
    pub env: Vec<(String, String)>,
    /// no line for this long AFTER the child has said its first line: the child is hung and is killed
    pub silence: Duration,
    /// how long a child may take to start and say its first line; the silence clock only runs after that
    pub start: Duration,
    /// after a cancel the child has this long to end
    pub grace: Duration,
}

impl ChildRunner {
    /// This executable with the hidden argument. Loading a big model from a slow disk or one block of a big model can take minutes,
    /// so the silence limit is long.
    pub fn production() -> ChildRunner {
        let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("buriti"));
        ChildRunner { exe, args: vec![CHILD_ARG.to_string()], env: Vec::new(), silence: Duration::from_secs(30 * 60), start: Duration::from_secs(30 * 60), grace: Duration::from_secs(120) }
    }
}

/// Kills and waits for the child on ANY way out of `run` (no zombie, no orphan).
struct Reaper(Option<std::process::Child>);

impl Reaper {
    fn kill_wait(&mut self) {
        if plant(13) {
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

enum Item {
    Ev(Event),
    Garbage,
    Eof,
}

fn crashed(reason: &str) -> String {
    crate::errcode::coded_owned(
        "err_imatrix_child_crashed",
        vec![reason.to_string()],
        format!("The importance matrix process stopped unexpectedly ({reason}). Buriti is still running; you can try again."),
    )
}

fn describe(status: Option<std::process::ExitStatus>) -> String {
    match status.and_then(|s| s.code()) {
        Some(c) => format!("exit code {c}"),
        None => "ended by a signal or could not be read".to_string(),
    }
}

impl Runner for ChildRunner {
    fn run(&self, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        match drive(self, spec, cancel, on)? {
            Ok(End::Done { chunks, tokens, tensors }) => Ok(RunEnd::Done { chunks, tokens, tensors }),
            Ok(End::Interrupted) => Ok(RunEnd::Interrupted),
            Ok(End::Error(e)) => Err(e),
            Err(reason) => {
                if plant(12) {
                    return Ok(RunEnd::Done { chunks: 0, tokens: 0, tensors: 0 }); // planted: a crash counts as done
                }
                Err(crashed(&reason))
            }
        }
    }
}

/// Starts the child and follows it to its end. The outer `Err`: it could not be started. The inner `Err(reason)`: it crashed, hung or was
/// killed without an `end` line.
fn drive(t: &ChildRunner, spec: &Spec, cancel: &AtomicBool, on: &mut dyn FnMut(&Update)) -> Result<Result<End, String>, String> {
    let body = spec_to_json(spec).to_string();
    let mut input = format!("{}\n", body.len()).into_bytes();
    input.extend_from_slice(body.as_bytes());

    let mut cmd = Command::new(&t.exe);
    cmd.args(&t.args).stdin(Stdio::piped()).stdout(Stdio::piped()).stderr(Stdio::null());
    crate::hardening::scrub_secrets_std(&mut cmd);
    for (k, v) in &t.env {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
    }
    crate::child_guard::before_spawn_std(&mut cmd);
    let mut child = cmd.spawn().map_err(|e| format!("could not start the importance matrix process: {e}"))?;
    crate::child_guard::after_spawn_std(&child);
    let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
    let mut reaper = Reaper(Some(child));
    let (Some(stdin), Some(stdout)) = (stdin, stdout) else {
        reaper.kill_wait();
        return Err("could not open the channels of the importance matrix process".into());
    };
    crate::devpanel::log("[imatrix] child process started");
    // the job is written from its own thread (a child that never reads must not block the watch below); the pipe comes back after it
    let (in_tx, in_rx) = mpsc::channel();
    let _ = std::thread::Builder::new().name("imatrix-child-writer".into()).spawn(move || {
        let mut stdin = stdin;
        let _ = stdin.write_all(&input);
        let _ = stdin.flush();
        let _ = in_tx.send(stdin);
    });
    let mut stdin: Option<std::process::ChildStdin> = None;

    let (tx, rx) = mpsc::channel::<Item>();
    let _ = std::thread::Builder::new().name("imatrix-child-reader".into()).spawn(move || {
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
                if !plant(10) {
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
                if !plant(11) {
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
            None if last_line.elapsed() > if spoke { t.silence } else { t.start } => {
                killed = Some("it stopped answering");
                break;
            }
            _ => {}
        }
    }
    drop(stdin); // the child sees the end of its input
    drop(in_rx);
    if garbage > 0 {
        crate::devpanel::log(format!("[imatrix] the child process printed {garbage} lines that are not part of the protocol (ignored)"));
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
            crate::devpanel::log("[imatrix] the child process ended without an end line");
            Err(killed.map(str::to_string).unwrap_or_else(|| describe(status)))
        }
    })
}

#[cfg(test)]
#[path = "child_tests.rs"]
mod tests;
