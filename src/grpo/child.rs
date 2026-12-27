//! The GRPO run in a CHILD PROCESS (A56-GRPO), the pattern of `imatrix/child.rs` and `lora_child.rs` (D377).
//!
//! The release profile uses `panic = "abort"`: a bug in the model code (a slice out of range in a kernel, an allocation that fails) would end
//! the whole app with the person's chats open. So the real work (the engine that writes the answers AND the trainer that learns from them)
//! runs in the same executable started again with the hidden argument `--grpo-child`. A crash, an abort or a hang ends the child only: the
//! parent returns the coded error `err_grpo_child_crashed` and keeps running.
//!
//! Protocol (version 1, `spec.rs`), JSON lines, never longer than [`MAX_LINE`] bytes:
//! - parent -> child (its stdin): first the job, `<length>\n<json>` (read with `lora_child::read_job`; no file with the person's tasks is
//!   written); then, possibly, the lines `pause`, `resume` and `cancel`. The end of the stdin (the parent died) is a cancel too.
//! - child -> parent (its stdout): `{"v":1,"t":"update",...}` any number of times, then exactly one `{"v":1,"t":"end","kind":"done"|
//!   "interrupted"|"error", ...}`. A line that does not decode is counted and ignored; a child that closes its output without the `end`
//!   line has crashed.
//!
//! The child is tied to the parent with `child_guard` (it dies with it).

use std::{
    io::{BufRead, BufReader, Write},
    path::PathBuf,
    process::{Command, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        mpsc, Arc,
    },
    time::{Duration, Instant},
};

use super::spec::{decode_event, encode_end, encode_update, spec_from_json, spec_to_json, Event, RunEnd, Spec, Update};
use crate::lora_child::{emit, read_bounded_line, read_job, LineRead, MAX_LINE};

/// The hidden argument that makes the executable a GRPO child.
pub const CHILD_ARG: &str = "--grpo-child";

/// The two switches a person has on a running job (the parent side; the child gets them as lines on its stdin).
#[derive(Debug, Default)]
pub struct Control {
    pub cancel: AtomicBool,
    pub pause: AtomicBool,
}

// ---------------------------------------------------------------------------------------------------------------------
// The child side
// ---------------------------------------------------------------------------------------------------------------------

/// The flags of the child, set by the thread that reads the control lines.
#[derive(Debug, Default)]
pub struct ChildFlags {
    pub cancel: AtomicBool,
    pub pause: AtomicBool,
}

/// Applies one control line. Returns false for a line that means nothing.
pub fn apply_control_line(flags: &ChildFlags, line: &str) -> bool {
    match line.trim() {
        "cancel" => {
            flags.cancel.store(true, Ordering::SeqCst);
            true
        }
        "pause" => {
            flags.pause.store(true, Ordering::SeqCst);
            true
        }
        "resume" => {
            flags.pause.store(false, Ordering::SeqCst);
            true
        }
        _ => false,
    }
}

/// Starts the thread that reads the control lines of the parent. The end of the input (the parent is gone) is a cancel; if the child does not
/// end soon after that, it ends anyway.
fn watch_control(flags: Arc<ChildFlags>) {
    let _ = std::thread::Builder::new().name("grpo-child-control".into()).spawn(move || {
        let mut r = BufReader::new(std::io::stdin());
        let mut buf = Vec::new();
        loop {
            match read_bounded_line(&mut r, &mut buf, 256) {
                Ok(LineRead::Line) => {
                    apply_control_line(&flags, &String::from_utf8_lossy(&buf));
                }
                Ok(LineRead::Oversize) => {}
                Ok(LineRead::Eof) | Err(_) => {
                    flags.cancel.store(true, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_secs(120));
                    std::process::exit(4);
                }
            }
        }
    });
}

/// The body of the child (`buriti --grpo-child`): returns the exit code.
pub fn child_main() -> i32 {
    crate::pdf::no_fault_box();
    let job = match read_job(&mut std::io::stdin().lock()) {
        Ok(j) => j,
        Err(e) => {
            emit(&encode_end(&Err(e)));
            return 3;
        }
    };
    let spec = match spec_from_json(&job).and_then(|s| super::spec::check_limits(&s).map(|_| s)) {
        Ok(s) => s,
        Err(e) => {
            emit(&encode_end(&Err(e)));
            return 3;
        }
    };
    let flags = Arc::new(ChildFlags::default());
    watch_control(flags.clone());
    // this process does nothing else: the global pool is the pool of the work
    if spec.threads > 0 {
        let _ = rayon::ThreadPoolBuilder::new().num_threads(spec.threads).build_global();
    }
    let free = || crate::fit::machine_ram(0).1;
    let end = crate::native::lora_p0::lora_p1::lora_train::lora_grpo::run_real(&spec, &flags, &free, &mut |u: &Update| emit(&encode_update(u)));
    emit(&encode_end(&end));
    0
}

// ---------------------------------------------------------------------------------------------------------------------
// The parent side
// ---------------------------------------------------------------------------------------------------------------------

/// Something that can run a GRPO job: the child process in production, a stand-in in the tests.
pub trait Runner: Send + Sync {
    /// Does the trainer cover this model file? `Ok(arch)`, or `Err(why_key)` (an interface key).
    fn supports(&self, model: &std::path::Path) -> Result<String, &'static str>;
    fn run(&self, spec: &Spec, ctl: &Control, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String>;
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
    /// no line at all for this long: the child is hung and is killed (a step of a big model on a slow computer can take many minutes)
    pub silence: Duration,
    /// after a cancel the child has this long to end
    pub grace: Duration,
}

impl ChildRunner {
    pub fn production() -> ChildRunner {
        let exe = std::env::current_exe().unwrap_or_else(|_| PathBuf::from("buriti"));
        ChildRunner { exe, args: vec![CHILD_ARG.to_string()], env: Vec::new(), silence: Duration::from_secs(60 * 60), grace: Duration::from_secs(120) }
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

fn crashed(reason: &str) -> String {
    crate::errcode::coded_owned(
        "err_grpo_child_crashed",
        vec![reason.to_string()],
        format!("The training process stopped unexpectedly ({reason}). Buriti is still running; you can try again."),
    )
}

fn describe(status: Option<std::process::ExitStatus>) -> String {
    match status.and_then(|s| s.code()) {
        Some(c) => format!("exit code {c}"),
        None => "ended by a signal or could not be read".to_string(),
    }
}

impl Runner for ChildRunner {
    fn supports(&self, model: &std::path::Path) -> Result<String, &'static str> {
        crate::native::lora_p0::lora_p1::lora_train::product::supports(model)
    }
    fn run(&self, spec: &Spec, ctl: &Control, on: &mut dyn FnMut(&Update)) -> Result<RunEnd, String> {
        match drive(self, spec, ctl, on)? {
            Ok(Ok(end)) => Ok(end),
            Ok(Err(e)) => Err(e),
            Err(reason) => Err(crashed(&reason)),
        }
    }
}

/// Starts the child and follows it to its end. The outer `Err`: it could not be started. The inner `Err(reason)`: it crashed, hung or was
/// killed without an `end` line.
fn drive(t: &ChildRunner, spec: &Spec, ctl: &Control, on: &mut dyn FnMut(&Update)) -> Result<Result<Result<RunEnd, String>, String>, String> {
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
    let mut child = cmd.spawn().map_err(|e| format!("could not start the GRPO process: {e}"))?;
    crate::child_guard::after_spawn_std(&child);
    let (stdin, stdout) = (child.stdin.take(), child.stdout.take());
    let mut reaper = Reaper(Some(child));
    let (Some(stdin), Some(stdout)) = (stdin, stdout) else {
        reaper.kill_wait();
        return Err("could not open the channels of the GRPO process".into());
    };
    crate::devpanel::log("[grpo] child process started");
    // the job is written from its own thread (a child that never reads must not block the watch below); the pipe comes back after it
    let (in_tx, in_rx) = mpsc::channel();
    let _ = std::thread::Builder::new().name("grpo-child-writer".into()).spawn(move || {
        let mut stdin = stdin;
        let _ = stdin.write_all(&input);
        let _ = stdin.flush();
        let _ = in_tx.send(stdin);
    });
    let mut stdin: Option<std::process::ChildStdin> = None;

    let (tx, rx) = mpsc::channel::<Item>();
    let _ = std::thread::Builder::new().name("grpo-child-reader".into()).spawn(move || {
        let mut r = BufReader::new(stdout);
        let mut buf = Vec::new();
        loop {
            let item = match read_bounded_line(&mut r, &mut buf, MAX_LINE) {
                Ok(LineRead::Line) => match decode_event(&String::from_utf8_lossy(&buf), MAX_LINE) {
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
    let mut cancel_sent: Option<Instant> = None;
    let mut paused_sent = false;
    let mut end: Option<Result<RunEnd, String>> = None;
    let mut killed: Option<&str> = None;
    let mut garbage = 0u64;
    loop {
        if stdin.is_none() {
            stdin = in_rx.try_recv().ok();
        }
        if let Some(w) = stdin.as_mut() {
            if ctl.cancel.load(Ordering::SeqCst) && cancel_sent.is_none() {
                let _ = w.write_all(b"cancel\n");
                let _ = w.flush();
                cancel_sent = Some(Instant::now());
            }
            let want_pause = ctl.pause.load(Ordering::SeqCst);
            if want_pause != paused_sent {
                let _ = w.write_all(if want_pause { b"pause\n" } else { b"resume\n" });
                let _ = w.flush();
                paused_sent = want_pause;
            }
        }
        match rx.recv_timeout(Duration::from_millis(50)) {
            Ok(Item::Ev(Event::Update(u))) => {
                last_line = Instant::now();
                on(&u);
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
            None if last_line.elapsed() > t.silence && !paused_sent => {
                killed = Some("it stopped answering");
                break;
            }
            _ => {}
        }
    }
    drop(stdin); // the child sees the end of its input
    drop(in_rx);
    if garbage > 0 {
        crate::devpanel::log(format!("[grpo] the child process printed {garbage} lines that are not part of the protocol (ignored)"));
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
            crate::devpanel::log("[grpo] the child process ended without an end line");
            Err(killed.map(str::to_string).unwrap_or_else(|| describe(status)))
        }
    })
}

/// Reads the lines of a reader as the parent would read the child's output (for the tests of the protocol): the events in order, and how
/// many lines were not part of it.
pub fn read_events<R: BufRead>(r: &mut R) -> (Vec<Event>, u64) {
    let mut out = Vec::new();
    let (mut garbage, mut buf) = (0u64, Vec::new());
    loop {
        match read_bounded_line(r, &mut buf, MAX_LINE) {
            Ok(LineRead::Line) => match decode_event(&String::from_utf8_lossy(&buf), MAX_LINE) {
                Ok(ev) => out.push(ev),
                Err(_) => garbage += 1,
            },
            Ok(LineRead::Oversize) => garbage += 1,
            Ok(LineRead::Eof) | Err(_) => return (out, garbage),
        }
    }
}
