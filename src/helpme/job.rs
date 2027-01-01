//! The state of one battery job: what the page shows (`/api/helpme/status`), the report being written, the stop flag.
//!
//! One job at a time per server. The job itself is `run::run` on a Tokio task; this file only holds the shared state, so a status request
//! never waits for a step (the lock is held for the length of a push, never across an await).

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};
use tokio::sync::Notify;

use super::{
    eyes,
    report::{now_unix, Item, Report, Status},
    saved,
};
use crate::report::{redact, Private};

const LOG_KEEP: usize = 4000;
const TAIL: usize = 40;
/// Between two writes of the report that no step asked for.
const SAVE_EVERY: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, Default)]
pub struct Options {
    /// installed models to test (the ids of `plan`: the file name, or `current`)
    pub models: Vec<String>,
    /// catalog ids to download first
    pub download: Vec<String>,
    pub llama: bool,
    pub gpu: bool,
    /// installed MLX folders to test (`mlx/<folder>`; only where the gate lets MLX run)
    pub mlx: Vec<String>,
    /// catalog MLX ids to download first
    pub mlx_download: Vec<String>,
    /// test the photo search model (CLIP), downloading it if missing
    pub clip: bool,
    /// installed image models to draw one picture with
    pub images: Vec<String>,
    /// installed video models to make one tiny clip with
    pub videos: Vec<String>,
    /// measure one small model with several settings and say which are the fastest here
    pub speed: bool,
    /// the fixed small tasks of the agent on one tested model
    pub tasks: bool,
    /// memory after unloading, load time, file permissions, secure connections, speech with the installed models
    pub checks: bool,
    /// models of `steps::bigger` (`gguf:<id>`, `mlx:<id>`, `image:<id>`): downloaded, tested and, with `delete_after`, deleted one at a time
    pub bigger: Vec<String>,
    /// one small model of each kind this computer did not have (`whisper:`, `voice:`, `image:`, `gguf:` for an embedding model), for the button "everything"
    pub add: Vec<String>,
    /// every model this battery downloads is deleted again (a bigger one right after its test, the others at the end)
    pub delete_after: bool,
}

#[derive(Clone, Debug)]
pub struct ModelRow {
    pub name: String,
    /// queued | downloading | loading | testing | done | skipped | failed | stopped
    pub state: String,
    pub verdict: String,
}

pub struct Inner {
    pub state: &'static str,
    pub step_id: String,
    pub step_title: String,
    pub done: u32,
    pub total: u32,
    pub models: Vec<ModelRow>,
    pub log: Vec<String>,
    pub report: Report,
    pub finished: Option<Duration>,
}

pub struct Job {
    pub id: String,
    pub opts: Options,
    pub started: Instant,
    pub started_unix: u64,
    stop: AtomicBool,
    notify: Notify,
    pub inner: Mutex<Inner>,
    /// where the report is kept while it is written (`saved.rs`). Locked before `inner`, never the other way round.
    disk: Mutex<Option<Disk>>,
    /// the memory of the program after each unload of this battery (`steps/memory.rs`, "memory after unload"). Never held together with another lock.
    pub mem: Mutex<super::steps::memory::Levels>,
}

struct Disk {
    home: PathBuf,
    private: Private,
    last: Option<Instant>,
}

fn jobs() -> &'static Mutex<HashMap<u16, Arc<Job>>> {
    static J: OnceLock<Mutex<HashMap<u16, Arc<Job>>>> = OnceLock::new();
    J.get_or_init(|| Mutex::new(HashMap::new()))
}

/// The job of the server on this port (the last one, running or over).
pub fn current(port: u16) -> Option<Arc<Job>> {
    jobs().lock().unwrap_or_else(|e| e.into_inner()).get(&port).cloned()
}

const RECORDER_NOTE: &str = "flight recorder: ";

/// The job of this server or, when the program was restarted since, the report the last battery left on disk.
pub fn current_or_saved(port: u16, home: &Path, private: &Private) -> Option<Arc<Job>> {
    if let Some(j) = current(port) {
        return Some(j);
    }
    let mut s = saved::read(home)?;
    // cut in the middle: what the flight recorder has of that moment. Once: the report is written again with these lines in it
    if s.state == "interrupted" && !s.report.notes.iter().any(|n| n.starts_with(RECORDER_NOTE)) {
        s.report.notes.extend(crate::health::cut_battery(s.started_unix).into_iter().map(|l| format!("{RECORDER_NOTE}{l}")));
    }
    let j = Job::from_saved(s);
    j.keep_at(home, private.clone());
    let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
    Some(m.entry(port).or_insert(j).clone())
}

/// Test-only: the program was restarted (its memory is empty, the file is still there).
#[cfg(test)]
pub fn forget(port: u16) {
    jobs().lock().unwrap_or_else(|e| e.into_inner()).remove(&port);
}

/// Registers a new job unless one is still running. `Err` = a job is running.
pub fn register(port: u16, job: Arc<Job>) -> Result<(), ()> {
    let mut m = jobs().lock().unwrap_or_else(|e| e.into_inner());
    if m.get(&port).is_some_and(|j| j.is_active()) {
        return Err(());
    }
    m.insert(port, job);
    Ok(())
}

/// Asks every running job to stop (the shutdown path of the server calls this).
pub fn stop_all() {
    for j in jobs().lock().unwrap_or_else(|e| e.into_inner()).values() {
        j.request_stop();
    }
}

impl Job {
    pub fn new(opts: Options) -> Arc<Job> {
        let mut raw = [0u8; 6];
        let _ = getrandom::fill(&mut raw);
        let id: String = raw.iter().map(|b| format!("{b:02x}")).collect();
        Arc::new(Job {
            id,
            opts,
            started: Instant::now(),
            started_unix: now_unix(),
            stop: AtomicBool::new(false),
            notify: Notify::new(),
            inner: Mutex::new(Inner { state: "running", step_id: String::new(), step_title: String::new(), done: 0, total: 0, models: vec![], log: vec![], report: Report::new(), finished: None }),
            disk: Mutex::new(None),
            mem: Mutex::new(Default::default()),
        })
    }

    fn from_saved(s: saved::Saved) -> Arc<Job> {
        let mut j = Arc::into_inner(Job::new(Options::default())).expect("just made");
        j.started_unix = s.started_unix;
        {
            let g = j.inner.get_mut().unwrap_or_else(|e| e.into_inner());
            g.state = s.state;
            g.report = s.report;
            g.finished = Some(Duration::from_secs(s.elapsed_s));
        }
        Arc::new(j)
    }

    // ---- the copy on disk

    /// From now on the report is also written to the data folder.
    pub fn keep_at(&self, home: &Path, private: Private) {
        *self.disk.lock().unwrap_or_else(|e| e.into_inner()) = Some(Disk { home: home.to_path_buf(), private, last: None });
    }

    /// Writes the report as it is. `now` = a step begins or ends; otherwise at most every few seconds. A disk that refuses is only logged.
    fn save(&self, now: bool) {
        let mut d = self.disk.lock().unwrap_or_else(|e| e.into_inner());
        let Some(d) = d.as_mut() else { return };
        if !now && d.last.is_some_and(|t| t.elapsed() < SAVE_EVERY) {
            return;
        }
        let v = {
            let g = self.lock();
            if saved::plant(1) && g.finished.is_none() {
                return;
            }
            saved::to_value(&saved::Now { state: g.state, step: &g.step_title, started_unix: self.started_unix, elapsed_s: g.finished.unwrap_or_else(|| self.started.elapsed()).as_secs(), log: &g.log, report: &g.report }, &d.private)
        };
        if let Err(e) = saved::write(&d.home, &v) {
            crate::devpanel::log(format!("the test report could not be saved: {e}"));
        }
        d.last = Some(Instant::now());
    }

    // ---- the questions for the person

    pub fn answer(&self, a: eyes::Answer) {
        eyes::merge(&mut self.lock().report.answers, a);
        self.save(true);
    }

    pub fn answers(&self) -> Vec<eyes::Answer> {
        self.lock().report.answers.clone()
    }

    pub fn set_answers(&self, l: Vec<eyes::Answer>) {
        self.lock().report.answers = l;
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, Inner> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Not over yet (a new job must wait).
    pub fn is_active(&self) -> bool {
        matches!(self.lock().state, "downloading" | "running" | "stopping")
    }

    pub fn state(&self) -> &'static str {
        self.lock().state
    }

    // ---- stop

    pub fn stopped(&self) -> bool {
        !super::plant(1) && self.stop.load(Ordering::SeqCst)
    }

    /// Sets the flag every safe point reads and wakes whoever waits on it. The state becomes `stopping` until the job really ends.
    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::SeqCst);
        {
            let mut g = self.lock();
            if matches!(g.state, "downloading" | "running") {
                g.state = "stopping";
            }
        }
        self.notify.notify_waiters();
        self.log("Stop requested: the job ends at the next safe point.");
        self.save(true);
    }

    /// Resolves when a stop is requested.
    pub async fn wait_stop(&self) {
        loop {
            let n = self.notify.notified();
            tokio::pin!(n);
            n.as_mut().enable();
            if self.stopped() {
                return;
            }
            n.await;
        }
    }

    /// A pause that a stop cuts short. `true` = the job was stopped.
    pub async fn sleep(&self, d: Duration) -> bool {
        tokio::select! {
            _ = tokio::time::sleep(d) => self.stopped(),
            _ = self.wait_stop() => true,
        }
    }

    /// Runs a future unless a stop comes first (the future is dropped then: a request is closed, a child with `kill_on_drop` dies).
    pub async fn or_stop<T>(&self, f: impl std::future::Future<Output = T>) -> Option<T> {
        tokio::select! {
            r = f => Some(r),
            _ = self.wait_stop() => None,
        }
    }

    // ---- what the steps write

    pub fn log(&self, line: &str) {
        let el = self.started.elapsed().as_secs();
        let l = format!("[{:02}:{:02}] {}", el / 60, el % 60, line.replace(['\r', '\n'], " "));
        let mut g = self.lock();
        if g.log.len() >= LOG_KEEP {
            g.log.remove(0);
        }
        g.log.push(l);
    }

    pub fn set_state(&self, s: &'static str) {
        let over = matches!(s, "done" | "stopped" | "failed");
        {
            let mut g = self.lock();
            // a stop in progress is only left by ending
            if g.state == "stopping" && !over {
                return;
            }
            g.state = s;
            if over {
                g.finished = Some(self.started.elapsed());
            }
        }
        if over {
            self.save(true);
        }
    }

    pub fn step(&self, id: &str, title: &str) {
        {
            let mut g = self.lock();
            g.step_id = id.to_string();
            g.step_title = title.to_string();
        }
        self.log(&format!("Step: {title}"));
        self.save(true); // before the step does anything: a crash in it leaves its name
    }

    pub fn progress(&self, done: u32, total: u32) {
        let mut g = self.lock();
        g.done = done;
        g.total = total;
    }

    pub fn add_total(&self, n: u32) {
        self.lock().total += n;
    }

    pub fn tick(&self) {
        {
            let mut g = self.lock();
            g.done += 1;
            if g.done > g.total {
                g.total = g.done;
            }
        }
        self.save(true);
    }

    /// One result line of a section, also written to the log.
    pub fn item(&self, section: &str, status: Status, name: &str, detail: &str, group: Option<&str>) {
        {
            let mut g = self.lock();
            g.report.section(section).items.push(Item { status, name: name.to_string(), detail: detail.to_string(), group: group.map(str::to_string) });
        }
        self.log(&format!("{} {}{}{}", status.word(), group.map(|g| format!("[{g}] ")).unwrap_or_default(), name, if detail.is_empty() { String::new() } else { format!(": {detail}") }));
        self.save(false);
    }

    /// A free line of a section (a measured number, a fact).
    pub fn line(&self, section: &str, text: &str) {
        self.lock().report.section(section).lines.push(text.to_string());
    }

    pub fn touch(&self, section: &str) {
        self.lock().report.section(section);
    }

    /// Has nothing been written in this section yet?
    pub fn is_empty(&self, section: &str) -> bool {
        self.lock().report.sections.iter().find(|s| s.id == section).map_or(true, |s| s.lines.is_empty() && s.items.is_empty())
    }

    pub fn note(&self, text: &str) {
        self.lock().report.notes.push(text.to_string());
    }

    pub fn set_models(&self, names: &[String]) {
        self.lock().models = names.iter().map(|n| ModelRow { name: n.clone(), state: "queued".into(), verdict: String::new() }).collect();
    }

    pub fn model_state(&self, name: &str, state: &str, verdict: &str) {
        let mut g = self.lock();
        if let Some(m) = g.models.iter_mut().find(|m| m.name == name) {
            m.state = state.to_string();
            if !verdict.is_empty() {
                m.verdict = verdict.to_string();
            }
        }
    }

    pub fn set_header(&self, lines: Vec<String>) {
        self.lock().report.header = lines;
    }

    // ---- what the routes read

    pub fn elapsed(&self) -> u64 {
        self.lock().finished.unwrap_or_else(|| self.started.elapsed()).as_secs()
    }

    pub fn status_json(&self, p: &Private) -> Value {
        let g = self.lock();
        let tail: Vec<String> = g.log.iter().rev().take(TAIL).rev().map(|l| redact(l, p)).collect();
        json!({
            "state": g.state,
            "step": { "id": g.step_id, "title": g.step_title },
            "done": g.done,
            "total": g.total,
            "models": g.models.iter().map(|m| json!({ "name": redact(&m.name, p), "state": m.state, "verdict": m.verdict })).collect::<Vec<_>>(),
            "log_tail": tail,
            "started_at": super::report::utc_iso(self.started_unix),
            "elapsed_s": g.finished.unwrap_or_else(|| self.started.elapsed()).as_secs(),
            "can_stop": matches!(g.state, "downloading" | "running"),
            "job_id": self.id,
            // what only a person can see: the questions of this system and the answers so far
            "eyes": eyes::for_os(std::env::consts::OS).map(|e| e.id).collect::<Vec<_>>(),
            "answers": g.report.answers.iter().map(|a| json!({ "id": a.id, "value": a.value, "comment": a.comment })).collect::<Vec<_>>(),
            "comment_max": eyes::COMMENT_MAX,
        })
    }

    /// The report text so far (partial while the job runs).
    pub fn report_txt(&self, p: &Private) -> String {
        let g = self.lock();
        super::report::render_txt(&g.report, p, matches!(g.state, "downloading" | "running" | "stopping"))
    }

    pub fn report_json(&self, p: &Private) -> Value {
        let g = self.lock();
        super::report::render_json(&g.report, p, matches!(g.state, "downloading" | "running" | "stopping"))
    }

    pub fn set_final(&self, text: &str) {
        self.lock().report.final_state = text.to_string();
    }
}
