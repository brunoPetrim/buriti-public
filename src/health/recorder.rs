//! The flight recorder: while a model works, one line of readings every few seconds and one line BEFORE each stage, written through to the
//! disk, so that the last lines are still there when the computer stops. One small ring of files in `<data>/health/`.
//!
//! What a line never has: the text of a prompt or an answer, a file name of the person, a path, the name of the computer or of the user. A
//! model is its catalogue id, or "" when it is not in the catalogue.
//!
//! One thread does everything here; the work only sends it a message. A stage waits for its mark at most `WAIT`: a disk that does not
//! answer delays one stage a little and never stops the work. Nothing is written while no model works.

use std::{
    collections::BTreeMap,
    fs::File,
    io::Write,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc::{Receiver, RecvTimeoutError, SyncSender},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use super::{plant, value::Table};

/// The owner of the project decides; the switch is in Settings either way.
pub const ON_BY_DEFAULT: bool = true;
pub const EVERY: Duration = Duration::from_secs(3);
/// Longer in the tests: they check that the mark was written, on a computer that may be busy with other tests.
const WAIT: Duration = Duration::from_millis(if cfg!(test) { 10_000 } else { 250 });
pub const FILES: usize = 4;
pub const FILE_BYTES: u64 = 256 * 1024;

pub const STAGES: [&str; 9] = ["load", "encoder", "prompt", "answer", "transcription", "picture", "voice", "video", "training"];

/// What begins. Everything here is safe to write down.
#[derive(Clone, Debug, Default)]
pub struct Start {
    pub stage: &'static str,
    /// "own", "llama.cpp" or "other"
    pub engine: &'static str,
    /// the catalogue id, or ""
    pub model: String,
    /// size of the model file
    pub mb: u64,
    /// 0 = all of them
    pub threads: u32,
    /// the settings let it use a graphics card
    pub gpu: bool,
}

/// Letters, digits and `. _ - /` only, at most 80 characters: an id, never a sentence.
pub fn id_only(s: &str) -> String {
    if s.len() > 80 || !s.bytes().all(|b| b.is_ascii_alphanumeric() || b"._-/".contains(&b)) || s.starts_with('/') {
        return String::new();
    }
    s.to_string()
}

pub enum Ack {
    None,
    Thread(SyncSender<()>),
    Task(tokio::sync::oneshot::Sender<()>),
}

impl Ack {
    fn done(self) {
        match self {
            Ack::None => {}
            Ack::Thread(t) => drop(t.try_send(())),
            Ack::Task(t) => drop(t.send(())),
        }
    }
}

enum Msg {
    Begin(u64, Start, Ack),
    Stage(u64, &'static str),
    Done(u64),
    On(bool),
    End(Ack),
}

/// The lowest and highest values seen since `Recorder::since_now`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Extremes {
    pub readings: u32,
    pub min: BTreeMap<&'static str, f64>,
    pub max: BTreeMap<&'static str, f64>,
}

impl Extremes {
    fn add(&mut self, t: &Table) {
        self.readings += 1;
        for &(k, ref v) in t.rows() {
            if let Some(n) = v.num() {
                let lo = self.min.entry(k).or_insert(n);
                *lo = lo.min(n);
                let hi = self.max.entry(k).or_insert(n);
                *hi = hi.max(n);
            }
        }
    }
}

pub struct Recorder {
    tx: SyncSender<Msg>,
    on: AtomicBool,
    next: AtomicU64,
    /// marks sent and not written yet: while one is late nobody waits for another
    late: Arc<AtomicU64>,
    seen: Arc<Mutex<Extremes>>,
}

/// What the head of a file says about this run of the program.
#[derive(Clone, Debug)]
pub struct Head {
    pub session: String,
    pub pid: u32,
    /// start of the system (Unix) and, where the system has one, the first characters of the random id of that start
    pub boot: u64,
    pub boot_id: String,
}

/// Takes one reading; `true` = some work may use the graphics card.
pub type Probe = Box<dyn FnMut(bool) -> Table + Send>;

impl Recorder {
    pub fn open(dir: PathBuf, head: Head, on: bool, every: Duration, probe: Probe) -> Arc<Recorder> {
        let (tx, rx) = std::sync::mpsc::sync_channel(256);
        let (late, seen) = (Arc::new(AtomicU64::new(0)), Arc::new(Mutex::new(Extremes::default())));
        let w = Writer { dir, head, on, every, probe, file: None, size: 0, active: BTreeMap::new(), late: late.clone(), seen: seen.clone(), next: Instant::now() };
        // without the thread every send fails, and the work goes on without a recorder
        let _ = std::thread::Builder::new().name("health-recorder".into()).spawn(move || w.run(rx));
        Arc::new(Recorder { tx, on: AtomicBool::new(on), next: AtomicU64::new(1), late, seen })
    }

    pub fn is_on(&self) -> bool {
        self.on.load(Ordering::Relaxed)
    }

    pub fn set_on(&self, on: bool) {
        self.on.store(on, Ordering::Relaxed);
        let _ = self.tx.try_send(Msg::On(on));
    }

    fn send(self: &Arc<Self>, s: Start, ack: Ack) -> Work {
        if !self.is_on() {
            return Work(None);
        }
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.late.fetch_add(1, Ordering::SeqCst);
        if self.tx.try_send(Msg::Begin(id, s, ack)).is_err() {
            self.late.fetch_sub(1, Ordering::SeqCst);
            return Work(None);
        }
        Work(Some((self.clone(), id)))
    }

    fn may_wait(&self) -> bool {
        self.late.load(Ordering::SeqCst) == 0
    }

    /// The mark is on the disk (or `WAIT` passed) when this returns. For a thread of its own, never for an async task.
    pub fn begin(self: &Arc<Self>, s: Start) -> Work {
        if !self.may_wait() {
            return self.send(s, Ack::None);
        }
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        let stage = s.stage;
        let w = self.send(s, Ack::Thread(tx));
        if w.0.is_some() {
            let _ = rx.recv_timeout(WAIT);
            if let Some(d) = hold(stage) {
                std::thread::sleep(d);
            }
        }
        w
    }

    pub async fn begin_wait(self: &Arc<Self>, s: Start) -> Work {
        if !self.may_wait() {
            return self.send(s, Ack::None);
        }
        let (tx, rx) = tokio::sync::oneshot::channel();
        let stage = s.stage;
        let w = self.send(s, Ack::Task(tx));
        if w.0.is_some() {
            let _ = tokio::time::timeout(WAIT, rx).await;
            if let Some(d) = hold(stage) {
                tokio::time::sleep(d).await;
            }
        }
        w
    }

    /// The program is stopping as it should.
    pub fn end(&self) {
        let (tx, rx) = std::sync::mpsc::sync_channel(1);
        if self.tx.try_send(Msg::End(Ack::Thread(tx))).is_ok() {
            let _ = rx.recv_timeout(Duration::from_secs(2));
        }
    }

    pub fn since_now(&self) {
        *self.seen.lock().unwrap_or_else(|e| e.into_inner()) = Extremes::default();
    }
    pub fn seen(&self) -> Extremes {
        self.seen.lock().unwrap_or_else(|e| e.into_inner()).clone()
    }
}

/// Only for the check that kills the program in the middle of a stage (`tools/ci-health.js`): the stage waits this long after its mark, so
/// that there is a middle to kill it in, however fast the model is. An environment variable, never a setting.
/// `BURITI_HEALTH_HOLD=prompt:30000`.
fn hold(stage: &str) -> Option<Duration> {
    static V: std::sync::OnceLock<Option<(String, Duration)>> = std::sync::OnceLock::new();
    let v = V.get_or_init(|| hold_of(&std::env::var("BURITI_HEALTH_HOLD").ok()?));
    v.as_ref().filter(|(s, _)| s == stage).map(|(_, d)| *d)
}

pub fn hold_of(v: &str) -> Option<(String, Duration)> {
    let (stage, ms) = v.split_once(':')?;
    let ms = ms.parse::<u64>().ok().filter(|m| *m > 0)?.min(60_000);
    STAGES.contains(&stage).then(|| (stage.to_string(), Duration::from_millis(ms)))
}

/// Work in progress; dropping it is its end. Empty when the recorder is off.
pub struct Work(Option<(Arc<Recorder>, u64)>);

impl Work {
    pub fn none() -> Work {
        Work(None)
    }
    pub fn is_none(&self) -> bool {
        self.0.is_none()
    }
    /// The same work goes on to its next stage. Never waits: it is called from the stream of an answer.
    pub fn stage(&self, stage: &'static str) {
        if let Some((r, id)) = &self.0 {
            let _ = r.tx.try_send(Msg::Stage(*id, stage));
        }
    }
}

impl Drop for Work {
    fn drop(&mut self) {
        if let Some((r, id)) = self.0.take() {
            // the only message that must arrive: without it the readings would go on for ever
            if let Err(std::sync::mpsc::TrySendError::Full(m)) = r.tx.try_send(Msg::Done(id)) {
                let tx = r.tx.clone();
                let _ = std::thread::Builder::new().spawn(move || tx.send(m));
            }
        }
    }
}

struct Writer {
    dir: PathBuf,
    head: Head,
    on: bool,
    every: Duration,
    probe: Probe,
    file: Option<File>,
    size: u64,
    active: BTreeMap<u64, Start>,
    late: Arc<AtomicU64>,
    seen: Arc<Mutex<Extremes>>,
    next: Instant,
}

pub fn now() -> u64 {
    std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_secs()).unwrap_or(0)
}

/// The files of the ring, oldest first, with their numbers.
pub fn files(dir: &Path) -> Vec<(u64, PathBuf)> {
    let mut v: Vec<(u64, PathBuf)> = std::fs::read_dir(dir)
        .map(|d| d.flatten().filter_map(|e| Some((e.file_name().to_str()?.strip_prefix("flight-")?.strip_suffix(".jsonl")?.parse().ok()?, e.path()))).collect())
        .unwrap_or_default();
    v.sort();
    v
}

fn work_line(id: u64, s: &Start) -> Value {
    json!({ "t": "work", "id": id, "at": now(), "stage": s.stage, "engine": s.engine, "model": id_only(&s.model), "mb": s.mb, "threads": s.threads, "gpu": s.gpu })
}

impl Writer {
    fn run(mut self, rx: Receiver<Msg>) {
        loop {
            let m = if self.active.is_empty() && !plant(1) {
                match rx.recv() {
                    Ok(m) => Some(m),
                    Err(_) => return,
                }
            } else {
                match rx.recv_timeout(self.next.saturating_duration_since(Instant::now())) {
                    Ok(m) => Some(m),
                    Err(RecvTimeoutError::Timeout) => None,
                    Err(RecvTimeoutError::Disconnected) => return,
                }
            };
            match m {
                Some(Msg::Begin(id, s, ack)) => {
                    let first = self.active.is_empty();
                    if self.on {
                        if plant(2) {
                            ack.done(); // planted: the stage goes on before its mark is on the disk
                            std::thread::sleep(Duration::from_millis(40));
                            self.line(&work_line(id, &s));
                        } else {
                            self.line(&work_line(id, &s));
                            ack.done();
                        }
                        self.active.insert(id, s);
                    } else {
                        ack.done();
                    }
                    self.late.fetch_sub(1, Ordering::SeqCst);
                    if first {
                        self.next = Instant::now(); // the first reading: how the computer was when the work began
                    }
                }
                Some(Msg::Stage(id, stage)) => {
                    if let Some(s) = self.active.get_mut(&id) {
                        s.stage = stage;
                        self.line(&json!({ "t": "stage", "id": id, "at": now(), "stage": stage }));
                    }
                }
                Some(Msg::Done(id)) => {
                    if self.active.remove(&id).is_some() {
                        self.line(&json!({ "t": "done", "id": id, "at": now() }));
                    }
                }
                Some(Msg::On(on)) => {
                    if !on {
                        self.active.clear();
                        self.close();
                    }
                    self.on = on;
                }
                Some(Msg::End(ack)) => {
                    self.active.clear();
                    self.close();
                    self.on = false; // nothing after the end mark
                    ack.done();
                }
                None => {
                    let gpu = self.active.values().any(|s| s.gpu);
                    let t = (self.probe)(gpu);
                    self.seen.lock().unwrap_or_else(|e| e.into_inner()).add(&t);
                    self.line(&json!({ "t": "read", "at": now(), "v": t.values() }));
                    self.next = Instant::now() + self.every;
                }
            }
        }
    }

    /// The end mark. Nothing is written when nothing was written before.
    fn close(&mut self) {
        if self.file.is_some() {
            if !plant(3) {
                self.line(&json!({ "t": "end", "at": now() }));
            }
            self.file = None;
        }
    }

    /// One line, written through. A failure closes the file; the next line tries a new one.
    fn line(&mut self, v: &Value) {
        if self.file.is_none() || self.size >= FILE_BYTES {
            self.file = self.new_file();
        }
        if !self.put(v) {
            self.file = None;
        }
    }

    fn put(&mut self, v: &Value) -> bool {
        let Some(f) = self.file.as_mut() else { return false };
        let mut b = v.to_string().into_bytes();
        b.push(b'\n');
        self.size += b.len() as u64;
        f.write_all(&b).is_ok() && f.sync_data().is_ok()
    }

    fn new_file(&mut self) -> Option<File> {
        std::fs::create_dir_all(&self.dir).ok()?;
        let old = files(&self.dir);
        let n = old.last().map_or(1, |f| f.0 + 1);
        for (_, p) in old.iter().take((old.len() + 1).saturating_sub(FILES)) {
            if !plant(4) {
                let _ = std::fs::remove_file(p);
            }
        }
        let mut o = std::fs::OpenOptions::new();
        o.write(true).create_new(true);
        crate::fsafe::owner_only_mode(&mut o);
        self.file = Some(o.open(self.dir.join(format!("flight-{n:08}.jsonl"))).ok()?);
        self.size = 0;
        let h = &self.head;
        let head = json!({ "t": "head", "v": 1, "session": h.session, "pid": h.pid, "boot": h.boot, "boot_id": h.boot_id, "at": now(), "app": env!("CARGO_PKG_VERSION"), "os": std::env::consts::OS, "arch": std::env::consts::ARCH });
        let mut ok = self.put(&head);
        // a new file in the middle of a work says again what is running
        for l in self.active.iter().map(|(id, s)| work_line(*id, s)).collect::<Vec<_>>() {
            ok = ok && self.put(&l);
        }
        if ok {
            self.file.take()
        } else {
            None
        }
    }
}
