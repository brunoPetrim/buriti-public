//! Keep an index up to date by itself (D148). An index may carry the "watch" flag (in its sealed meta); a slow background
//! loop then compares the folder with the index by name, size and modification time (the same check as a question
//! does, no file watcher, no extra dependency), and only the files that changed are read and embedded again.
//!
//! Everything that decides is here and takes the clock, the "is the machine busy" question and the pauses as inputs, so
//! the tests run without waiting; `mod.rs` only wires it to the real clock, the engine and the screen.

use std::{
    collections::HashMap,
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering::SeqCst},
        LazyLock, Mutex,
    },
    time::Duration,
};

use serde::Serialize;

use super::{
    store::{self, Index, Progress, Stale, Store, VecModel},
    walk::{self, Kind, Limits},
};

/// Seconds between two scans of one folder on an ordinary computer.
pub const DEFAULT_INTERVAL: u64 = 600;

/// The interval adapts to the machine: a weak computer looks less often (nobody should pay for a convenience).
pub fn interval_for(ram_total_mb: u64, threads: usize) -> u64 {
    if ram_total_mb < 4096 {
        3600
    } else if ram_total_mb < 8192 || threads <= 2 {
        1200
    } else {
        DEFAULT_INTERVAL
    }
}

/// Pause between the units of work of a scan (a file, a batch of passages), also longer on a weak computer.
pub fn pause_for(ram_total_mb: u64, threads: usize) -> Duration {
    if ram_total_mb < 8192 || threads <= 2 {
        Duration::from_millis(1000)
    } else {
        Duration::from_millis(250)
    }
}

// ------------------------------------------------------------------ battery

/// `Some(true)` = running on battery, `Some(false)` = on mains, `None` = this system does not say (the scan then runs).
pub fn on_battery() -> Option<bool> {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct PowerStatus {
            ac_line: u8,
            battery_flag: u8,
            percent: u8,
            saver: u8,
            life_time: u32,
            full_life_time: u32,
        }
        #[link(name = "kernel32")]
        extern "system" {
            fn GetSystemPowerStatus(status: *mut PowerStatus) -> i32;
        }
        let mut s = PowerStatus { ac_line: 255, battery_flag: 0, percent: 0, saver: 0, life_time: 0, full_life_time: 0 };
        // SAFETY: `s` is a valid, writable struct of the layout Windows documents for SYSTEM_POWER_STATUS.
        if unsafe { GetSystemPowerStatus(&mut s) } == 0 {
            return None;
        }
        match s.ac_line {
            0 => Some(true),
            1 => Some(false),
            _ => None,
        }
    }
    #[cfg(target_os = "linux")]
    {
        let rd = std::fs::read_dir("/sys/class/power_supply").ok()?;
        let supplies: Vec<(String, String)> = rd
            .flatten()
            .map(|e| {
                let read = |f: &str| std::fs::read_to_string(e.path().join(f)).unwrap_or_default().trim().to_string();
                (read("type"), read("status"))
            })
            .collect();
        linux_on_battery(&supplies)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        None // macOS and others: no cheap way without a new dependency
    }
}

/// From the (type, status) of each power supply: on battery when a battery discharges and no mains supply is online.
#[cfg_attr(not(target_os = "linux"), allow(dead_code))]
pub fn linux_on_battery(supplies: &[(String, String)]) -> Option<bool> {
    let has_battery = supplies.iter().any(|(t, _)| t == "Battery");
    if !has_battery {
        return None;
    }
    let discharging = supplies.iter().any(|(t, s)| t == "Battery" && s == "Discharging");
    Some(discharging)
}

// ------------------------------------------------------------------ state shown on the screen

/// What the Documents screen says about one watched index.
#[derive(Clone, Serialize, Debug, PartialEq, Default)]
pub struct Status {
    /// unix seconds of the last scan that finished (or found the folder missing)
    pub last_scan: Option<u64>,
    /// "waiting" (not scanned yet), "ok", "updated", "scanning", "missing", "error", "stopped",
    /// "wait_chat" (a chat is being answered), "wait_battery" (on battery)
    pub state: &'static str,
    /// files that differ from the index (found by the last check)
    pub pending: usize,
    /// files read again by the last update
    pub updated_files: usize,
    pub error: Option<String>,
}

pub struct Watcher {
    items: Mutex<HashMap<String, Status>>,
    paused: AtomicBool,
    running: AtomicBool,
    /// unix seconds when watching began: an index never scanned is first looked at one interval after it
    born: u64,
}

/// Two scans never overlap: this is held while one runs.
pub struct Lease<'a>(&'a AtomicBool);

impl Drop for Lease<'_> {
    fn drop(&mut self) {
        self.0.store(false, SeqCst);
    }
}

pub static WATCHER: LazyLock<Watcher> = LazyLock::new(|| Watcher::new(crate::history::now()));

impl Watcher {
    pub fn new(born: u64) -> Watcher {
        Watcher { items: Mutex::new(HashMap::new()), paused: AtomicBool::new(false), running: AtomicBool::new(false), born }
    }

    fn items(&self) -> std::sync::MutexGuard<'_, HashMap<String, Status>> {
        self.items.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn paused(&self) -> bool {
        self.paused.load(SeqCst)
    }
    pub fn set_paused(&self, p: bool) {
        self.paused.store(p, SeqCst);
    }

    /// `None` = another scan is running.
    pub fn lease(&self) -> Option<Lease<'_>> {
        self.running.compare_exchange(false, true, SeqCst, SeqCst).ok().map(|_| Lease(&self.running))
    }

    pub fn status(&self, id: &str) -> Status {
        self.items().get(id).cloned().unwrap_or(Status { state: "waiting", ..Status::default() })
    }

    pub fn all(&self, ids: &[String]) -> HashMap<String, Status> {
        ids.iter().map(|i| (i.clone(), self.status(i))).collect()
    }

    pub fn set_state(&self, id: &str, state: &'static str) {
        let mut m = self.items();
        let s = m.entry(id.to_string()).or_insert(Status { state: "waiting", ..Status::default() });
        s.state = state;
    }

    fn put(&self, id: &str, s: Status) {
        self.items().insert(id.to_string(), s);
    }

    /// Records the result of a look that found nothing to update.
    pub fn note(&self, id: &str, now: u64, p: &Peek) {
        match p {
            Peek::Missing => self.put(id, Status { last_scan: Some(now), state: "missing", ..Status::default() }),
            Peek::Unchanged => self.put(id, Status { last_scan: Some(now), state: "ok", ..Status::default() }),
            Peek::Changed(_) => {}
        }
    }

    pub fn note_error(&self, id: &str, now: u64, error: String) {
        self.put(id, Status { last_scan: Some(now), state: "error", error: Some(error), ..Status::default() });
    }

    /// Forgets an index that was deleted or is no longer watched.
    pub fn forget(&self, id: &str) {
        self.items().remove(id);
    }

    /// Is it time to look at this index again?
    pub fn due(&self, id: &str, now: u64, interval: u64) -> bool {
        let last = self.items().get(id).and_then(|s| s.last_scan).unwrap_or(self.born);
        now.saturating_sub(last) >= interval
    }
}

// ------------------------------------------------------------------ one scan

/// What a scan needs from the outside.
pub struct Env<'a> {
    pub store: &'a Store,
    pub exclude: &'a [PathBuf],
    /// reader of PDF and DOCX
    pub doc: &'a dyn Fn(&[u8], Kind) -> Result<String, String>,
    /// true while the machine should be left alone (a chat is being answered, on battery): the scan waits
    pub busy: &'a dyn Fn() -> bool,
    /// pause after each unit of work
    pub pause: Duration,
    /// how often `busy` is asked while waiting
    pub tick: Duration,
    /// unix seconds
    pub now: u64,
}

#[derive(Debug, PartialEq)]
pub enum Outcome {
    /// not watched (the flag is off)
    NotWatched,
    /// the folder is not there (unplugged drive, renamed): the index is untouched
    Missing,
    Unchanged,
    /// files were read again and the index was saved
    Updated(Stale),
    /// the user cancelled: what was done is saved (the partial-index rule)
    Stopped(Stale),
}

#[derive(Debug, PartialEq)]
pub enum Peek {
    Missing,
    Unchanged,
    Changed(Stale),
}

/// The cheap look: names, sizes and dates only; no file is read.
pub fn peek(env: &Env, id: &str) -> Result<Peek, String> {
    let meta = env.store.meta(id)?;
    let Ok(w) = walk::walk_with(&meta.path, env.exclude, Limits::default(), meta.images) else { return Ok(Peek::Missing) };
    let index = env.store.load(id)?;
    let s = store::stale(&index, &w);
    Ok(if s.any() { Peek::Changed(s) } else { Peek::Unchanged })
}

fn wait_idle(env: &Env, progress: &Progress) {
    while (env.busy)() && !progress.cancel.load(SeqCst) {
        std::thread::sleep(env.tick);
    }
}

/// The model of the index with the scan's courtesy: wait while the machine is busy, rest between batches.
struct Polite<'a> {
    inner: &'a mut dyn VecModel,
    env: &'a Env<'a>,
    progress: &'a Progress,
}

impl VecModel for Polite<'_> {
    fn name(&self) -> &str {
        self.inner.name()
    }
    fn size(&self) -> u64 {
        self.inner.size()
    }
    fn document_input(&self, rel: &str, passage: &str) -> String {
        self.inner.document_input(rel, passage)
    }
    fn embed(&mut self, texts: Vec<String>) -> Result<Vec<Vec<f32>>, String> {
        wait_idle(self.env, self.progress);
        std::thread::sleep(self.env.pause);
        self.inner.embed(texts)
    }
}

/// Scans one index: finds what changed and updates it. `save` writes the new index (the caller holds the lock of the
/// disk and refuses to write an index that is being deleted). Only one scan at a time (`lease`).
///
/// - the embedder of the index is the only one used: another model would mix vectors (D142); an index whose model is
///   not at hand keeps its vectors and the new passages get none, as in a manual update;
/// - a missing folder, an unreadable index or an error while reading never delete anything.
pub fn scan(
    w: &Watcher,
    env: &Env,
    id: &str,
    model: Option<&mut dyn VecModel>,
    progress: &Progress,
    save: &dyn Fn(Index) -> Result<(), String>,
) -> Result<Outcome, String> {
    let Some(_lease) = w.lease() else {
        return Err(crate::errcode::coded("err_search_busy", &[], "Another index is being built. Wait for it or cancel it."));
    };
    let record_err = |e: String| {
        let prev = w.status(id);
        w.put(id, Status { last_scan: Some(env.now), state: "error", error: Some(e.clone()), ..prev });
        e
    };
    let meta = env.store.meta(id).map_err(&record_err)?;
    if !meta.watch {
        w.forget(id);
        return Ok(Outcome::NotWatched);
    }
    let found = walk::walk_with(&meta.path, env.exclude, Limits::default(), meta.images);
    let Ok(walked) = found else {
        w.put(id, Status { last_scan: Some(env.now), state: "missing", ..Status::default() });
        return Ok(Outcome::Missing);
    };
    let index = env.store.load(id).map_err(&record_err)?;
    let stale = store::stale(&index, &walked);
    if !stale.any() {
        w.put(id, Status { last_scan: Some(env.now), state: "ok", ..Status::default() });
        return Ok(Outcome::Unchanged);
    }
    let pending = stale.changed + stale.added + stale.removed;
    w.put(id, Status { last_scan: w.status(id).last_scan, state: "scanning", pending, ..Status::default() });

    // the embedder is the index's own (G5); a different one is not used
    let model = model.filter(|m| index.meta.model.as_deref().is_none_or(|n| n == m.name() && index.meta.model_size == m.size()));
    let mut polite = model.map(|inner| Polite { inner, env, progress });
    let doc = |bytes: &[u8], kind: Kind| {
        wait_idle(env, progress);
        std::thread::sleep(env.pause);
        (env.doc)(bytes, kind)
    };
    let input = store::BuildInput { id: id.to_string(), path: meta.path.clone(), walk: walked, old: Some(&index), words_only: meta.words_only, verify: false };
    let built = store::build(input, polite.as_mut().map(|m| m as &mut dyn VecModel), &doc, progress);
    let built = match built {
        Ok(b) => b,
        // everything removed or unreadable: nothing is written, the index stays as it was
        Err(e) => {
            let st = Status { last_scan: Some(env.now), state: "error", pending, error: Some(e.clone()), ..Status::default() };
            w.put(id, st);
            return Err(e);
        }
    };
    let stopped = built.meta.partial;
    save(built).map_err(&record_err)?;
    if stopped {
        w.put(id, Status { last_scan: Some(env.now), state: "stopped", pending, ..Status::default() });
        return Ok(Outcome::Stopped(stale));
    }
    w.put(id, Status { last_scan: Some(env.now), state: "updated", updated_files: pending, ..Status::default() });
    Ok(Outcome::Updated(stale))
}
