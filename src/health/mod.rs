//! Hardware health (ROADMAP 157, round a72): what the computer is, how it is now, and what was going on when it stopped.
//!
//! - `value.rs`     every fact is a value or "not available" with a reason; nothing is left out in silence
//! - `reading.rs`, `info.rs`   one reading and the description of the computer; `win.rs`, `linux.rs`, `mac.rs` read each system
//! - `events.rs`    the slow sources (graphics cards, the system's own record), once per start, in the background
//! - `findings.rs`  what the numbers say, as codes; never a diagnosis
//! - `recorder.rs`  the flight recorder; `incident.rs` reads it back after a stop
//! - `gentle.rs`    fewer threads and short rests, on request
//! - `api.rs`       `/api/health`, owner only
//!
//! Three systems, x86 and ARM, with and without a graphics card; no administrator, no new dependency. The parsers of the three systems are
//! compiled and tested on all of them, so each is tested on text of the others.

pub mod api;
pub mod events;
pub mod findings;
pub mod gentle;
pub mod incident;
pub mod info;
#[allow(dead_code)] // the parsers of the other systems are used by the tests only
pub mod linux;
#[allow(dead_code)]
pub mod mac;
pub mod reading;
pub mod recorder;
pub mod value;
#[allow(dead_code)]
pub mod win;
#[cfg(test)]
mod tests;

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

use serde_json::{json, Value};

use crate::{
    config::{Paths, Settings},
    engine::Engine,
};
pub use recorder::{Start, Work};
use value::{Table, Val};

/// Test-only planted bugs, `BURITI_PLANT_A72_HEALTH=<n>`: 1 readings while no model works, 2 the stage goes on before its mark is on the disk,
/// 3 no end mark on a normal stop, 4 the ring never deletes a file, 5 restarted and killed swapped, 6 a dismissed card comes back, 7 the
/// recorder writes the file name of a model, 8 the routes answer the network, 9 every start of a Linux computer counts as unexpected, 10 an idle
/// processor is called slow, 11 the gentle mode keeps every thread. Never true outside tests.
pub fn plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static ON: OnceLock<u32> = OnceLock::new();
        *ON.get_or_init(|| std::env::var("BURITI_PLANT_A72_HEALTH").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

struct Health {
    rec: Arc<recorder::Recorder>,
    store: Mutex<incident::Store>,
    models: PathBuf,
    sampler: Mutex<Option<reading::Sampler>>,
    /// catalogue id and size of the model that was loaded last (its file is not looked at again for every answer)
    model: Mutex<(String, u64)>,
}

static HEALTH: OnceLock<Health> = OnceLock::new();

pub const HEALTH_ARG: &str = "--health";

/// Folder of the recorder.
pub fn dir_of(home: &Path) -> PathBuf {
    home.join("health")
}

/// The start of the system this program runs on.
fn boot() -> incident::Boot {
    #[cfg(target_os = "linux")]
    let id = linux::sys::boot_id();
    #[cfg(target_os = "macos")]
    let id = mac::sys::boot_id();
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    let id: Option<String> = None;
    // the first characters are enough to tell two starts apart
    let id = id.map(|s| s.chars().filter(char::is_ascii_hexdigit).take(8).collect()).unwrap_or_default();
    incident::Boot { at: sysinfo::System::boot_time(), id }
}

/// At the start of the program, before a model is loaded: looks at the ring of the last run, then opens the recorder.
pub fn init(paths: &Paths, s: &Settings) {
    gentle::set(s.gentle);
    let dir = dir_of(&paths.home);
    let models = paths.models.clone();
    let on = s.health_recorder;
    HEALTH.get_or_init(|| {
        let b = boot();
        let mut store = incident::Store::open(&dir);
        if store.look(&dir, &b, &|pid| pid != std::process::id() && crate::instance::pid_alive(pid)) {
            eprintln!("[health] the last run ended while a model was working: see the run log screen");
        }
        let head = recorder::Head { session: crate::lan::random_hex(8), pid: std::process::id(), boot: b.at, boot_id: b.id };
        let folder = models.clone();
        // made on the thread of the recorder, at the first reading: a program that runs no model reads nothing
        let mut sampler: Option<reading::Sampler> = None;
        let probe = Box::new(move |gpu: bool| {
            let mut t = sampler.get_or_insert_with(|| reading::Sampler::new(&folder)).read(true);
            if gpu {
                card::ask();
            }
            card::fill(&mut t);
            t
        });
        let rec = recorder::Recorder::open(dir, head, on, recorder::EVERY, probe);
        Health { rec, store: Mutex::new(store), models, sampler: Mutex::new(None), model: Mutex::default() }
    });
}

/// The switch of Settings.
pub fn set_recorder(on: bool) {
    if let Some(h) = HEALTH.get() {
        h.rec.set_on(on);
    }
}

/// The last thing a normal stop does.
pub fn end_at_exit() {
    if let Some(h) = HEALTH.get() {
        h.rec.end();
    }
}

// ------------------------------------------------------------------------------------------------ the marks of the work

/// The mark of a work that has a thread of its own (a picture, a voice, a video, a training). Returns when it is on the disk.
pub fn begin(stage: &'static str, model: &str) -> Work {
    match HEALTH.get() {
        Some(h) => h.rec.begin(Start { stage, engine: "own", model: recorder::id_only(model), ..Default::default() }),
        None => Work::none(),
    }
}

/// The same for an async task.
pub async fn begin_wait(stage: &'static str, engine: &'static str, model: &str, threads: u32) -> Work {
    match HEALTH.get() {
        Some(h) => h.rec.begin_wait(Start { stage, engine, model: recorder::id_only(model), threads, ..Default::default() }).await,
        None => Work::none(),
    }
}

/// What is written about the chat model of the settings: its id in the catalogue and its size, never its file name.
pub fn model_facts(s: &Settings, models: &Path) -> (String, u64) {
    let path = if s.model_path.is_empty() { models.join(&s.model) } else { PathBuf::from(&s.model_path) };
    let name = path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    let mb = std::fs::metadata(&path).ok().filter(|m| m.is_file()).map_or(0, |m| m.len() / 1_048_576);
    let id = if plant(7) { name } else { crate::runlog::catalog_id(&name).to_string() };
    (id, mb)
}

fn may_use_gpu(engine: &str, s: &Settings) -> bool {
    if engine == "llama.cpp" {
        s.gpu_layers > 0
    } else {
        s.processor != "cpu"
    }
}

/// Before the chat model is loaded.
pub async fn loading(e: &dyn Engine, s: &Settings) -> Work {
    let Some(h) = HEALTH.get() else { return Work::none() };
    if !h.rec.is_on() {
        return Work::none();
    }
    let facts = model_facts(s, &h.models);
    *h.model.lock().unwrap_or_else(|e| e.into_inner()) = facts;
    of_chat(h, e, s, "load").await
}

/// Before an answer, a completion or a transcription of the chat model.
pub async fn asking(e: &dyn Engine, s: Option<&Settings>, stage: &'static str) -> Work {
    match (HEALTH.get(), s) {
        (Some(h), Some(s)) if h.rec.is_on() => of_chat(h, e, s, stage).await,
        _ => Work::none(),
    }
}

async fn of_chat(h: &Health, e: &dyn Engine, s: &Settings, stage: &'static str) -> Work {
    let engine = crate::runlog::engine_word(e.name());
    let (model, mb) = h.model.lock().unwrap_or_else(|e| e.into_inner()).clone();
    let threads = gentle::apply(s).threads;
    h.rec.begin_wait(Start { stage, engine, model, mb, threads, gpu: may_use_gpu(engine, s) }).await
}

/// `Engine::start` returns while the model is still being read: the mark stays until the engine says something else than "starting".
pub fn until_loaded(work: Work, e: Arc<dyn Engine>) {
    if work.is_none() {
        return;
    }
    tokio::spawn(async move {
        let _work = work;
        while e.status().await.state == "starting" {
            tokio::time::sleep(Duration::from_millis(500)).await;
        }
    });
}

// ------------------------------------------------------------------------------------------------ the graphics card (NVIDIA's own tool)

/// `nvidia-smi` answers in tenths of a second, or never when the driver is stuck: it runs on a thread of its own, one at a time, only while a
/// work may use the card, and a computer without it is asked once.
mod card {
    use super::*;

    const EVERY: Duration = Duration::from_secs(15);
    const LIMIT: Duration = Duration::from_secs(3);
    static LAST: Mutex<Option<(Instant, [Option<f64>; 3])>> = Mutex::new(None);
    static ASKED: Mutex<Option<Instant>> = Mutex::new(None);
    static RUNNING: AtomicBool = AtomicBool::new(false);
    static ABSENT: AtomicBool = AtomicBool::new(false);

    pub fn ask() {
        let mut asked = ASKED.lock().unwrap_or_else(|e| e.into_inner());
        if ABSENT.load(Ordering::Relaxed) || asked.is_some_and(|t| t.elapsed() < EVERY) || RUNNING.swap(true, Ordering::SeqCst) {
            return;
        }
        *asked = Some(Instant::now());
        let r = std::thread::Builder::new().name("health-card".into()).spawn(|| {
            match run() {
                Some(v) => *LAST.lock().unwrap_or_else(|e| e.into_inner()) = Some((Instant::now(), v)),
                None => ABSENT.store(true, Ordering::Relaxed),
            }
            RUNNING.store(false, Ordering::SeqCst);
        });
        if r.is_err() {
            RUNNING.store(false, Ordering::SeqCst);
        }
    }

    fn run() -> Option<[Option<f64>; 3]> {
        use std::{io::Read, process::Stdio};
        let mut c = std::process::Command::new(crate::hardening::system_exe(if cfg!(windows) { "nvidia-smi.exe" } else { "nvidia-smi" }));
        c.args(["--query-gpu=utilization.gpu,temperature.gpu,memory.used", "--format=csv,noheader,nounits"]).stdin(Stdio::null()).stdout(Stdio::piped()).stderr(Stdio::null());
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            c.creation_flags(0x0800_0000); // no console window
        }
        let mut child = c.spawn().ok()?;
        let t0 = Instant::now();
        // a few dozen bytes: they fit the pipe, so the child never waits for a reader
        while child.try_wait().ok()?.is_none() {
            if t0.elapsed() > LIMIT {
                let _ = child.kill();
                let _ = child.wait();
                return None;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        let mut s = String::new();
        child.stdout.take()?.take(4096).read_to_string(&mut s).ok()?;
        reading::nvidia(&s)
    }

    /// Puts the last answer in the table, unless it is old.
    pub fn fill(t: &mut Table) {
        let last = *LAST.lock().unwrap_or_else(|e| e.into_inner());
        let Some((_, v)) = last.filter(|(at, _)| at.elapsed() < Duration::from_secs(45)) else { return };
        for (k, n) in ["gpu_load_pct", "gpu_temp_c", "gpu_mem_used_mb"].into_iter().zip(v) {
            t.set(k, Val::of(n, value::NOT_REPORTED));
        }
    }
}

// ------------------------------------------------------------------------------------------------ one look at everything

/// Everything the screen, the report and the command line show.
pub struct View {
    pub info: Table,
    pub reading: Table,
    pub slow: Option<events::Slow>,
    pub incident: Option<Value>,
}

/// Two readings a moment apart, because the load and the disk are differences. Blocks for less than a second: not for an async task.
fn read_twice(s: &mut reading::Sampler) -> Table {
    s.read(false);
    std::thread::sleep(Duration::from_millis(500));
    let mut t = s.read(false);
    card::fill(&mut t);
    t
}

/// `None` before `init` (only in tests).
pub fn look() -> Option<View> {
    let h = HEALTH.get()?;
    let slow = events::known();
    let info = info::read(&h.models, slow.as_ref().map(|s| s.gpus.as_slice()));
    let reading = {
        let mut g = h.sampler.lock().unwrap_or_else(|e| e.into_inner());
        read_twice(g.get_or_insert_with(|| reading::Sampler::new(&h.models)))
    };
    let incident = h.store.lock().unwrap_or_else(|e| e.into_inner()).open_one().cloned();
    Some(View { info, reading, slow, incident })
}

/// The run that was cut, if the person did not dismiss it, and whether the system recorded an unexpected stop too.
pub fn last_stop() -> (Option<Value>, Option<bool>) {
    let i = HEALTH.get().and_then(|h| h.store.lock().unwrap_or_else(|e| e.into_inner()).open_one().cloned());
    let sure = i.as_ref().and_then(|i| incident::confirmed(i, events::known().as_ref().map(|s| &s.log)));
    (i, sure)
}

pub fn dismiss() {
    if let Some(h) = HEALTH.get() {
        h.store.lock().unwrap_or_else(|e| e.into_inner()).dismiss();
    }
}

impl View {
    pub fn findings(&self) -> Vec<findings::Finding> {
        findings::find(&self.reading, self.slow.as_ref().map(|s| &s.log))
    }

    fn sure(&self) -> Option<bool> {
        incident::confirmed(self.incident.as_ref()?, self.slow.as_ref().map(|s| &s.log))
    }

    pub fn json(&self) -> Value {
        json!({
            "info": self.info.json(),
            "reading": self.reading.json(),
            "log": self.slow.as_ref().map(|s| s.log.json()),
            "findings": self.findings().iter().map(findings::Finding::json).collect::<Vec<_>>(),
            "incident": self.incident,
            "confirmed": self.sure(),
            "text": self.text(),
        })
    }

    /// The report to copy: English, with every key. The name of the computer, of the user and of files are never read, so they cannot be here.
    pub fn text(&self) -> String {
        let mut v = vec![format!("Buriti {} hardware report", env!("CARGO_PKG_VERSION")), String::new(), "Computer:".into()];
        v.extend(self.info.rows().iter().map(|(k, x)| format!("- {}: {}", k.replace('_', " "), x.words())));
        v.extend([String::new(), "Now:".into()]);
        v.extend(self.reading.rows().iter().map(|(k, x)| format!("- {}: {}", k.replace('_', " "), x.words())));
        v.extend([String::new(), format!("Recorded by the system in the last {} days:", events::DAYS)]);
        let none = events::Log::empty(value::NOT_YET);
        let log = self.slow.as_ref().map_or(&none, |s| &s.log);
        v.push(format!("- unexpected stops: {}", log.shutdowns.words()));
        v.push(format!("- disk operations with an error or repeated: {}", log.disk.words()));
        v.extend([String::new(), "What was read:".into()]);
        let f = self.findings();
        if f.is_empty() {
            v.push("- nothing unusual".into());
        }
        v.extend(f.iter().map(|f| format!("- {}", f.words())));
        if let Some(i) = &self.incident {
            v.extend([String::new(), "The last run:".into()]);
            v.extend(incident::words(i, self.sure()).into_iter().map(|l| format!("- {l}")));
        }
        v.join("\n") + "\n"
    }
}

// ------------------------------------------------------------------------------------------------ "Help us"

/// The readings of the "Help us" report, in one line.
fn short(t: &Table) -> String {
    t.rows().iter().filter(|(_, v)| !matches!(v, Val::No(_))).map(|(k, v)| format!("{k}={}", v.words())).collect::<Vec<_>>().join(" ")
}

/// Before a model of the battery: one reading; the extremes start again.
pub async fn battery_before() -> Option<String> {
    let h = HEALTH.get()?;
    h.rec.since_now();
    let v = tokio::task::spawn_blocking(look).await.ok()??;
    Some(short(&v.reading))
}

/// After it: the extremes while it worked, and one reading.
pub async fn battery_after() -> Option<(String, String)> {
    let h = HEALTH.get()?;
    let during = extremes(&h.rec.seen());
    let v = tokio::task::spawn_blocking(look).await.ok()??;
    Some((during, short(&v.reading)))
}

/// The values where the lowest or the highest one matters.
pub fn extremes(e: &recorder::Extremes) -> String {
    if e.readings == 0 {
        return "not read (the recorder is off, or no model worked)".into();
    }
    let mut v = vec![format!("{} readings", e.readings)];
    for (k, low) in [("mem_free_mb", true), ("cpu_mhz", true), ("cpu_limit_pct", true), ("cpu_load_pct", false), ("temp_c", false), ("throttle_events", false), ("swap_used_mb", false), ("disk_busy_pct", false), ("gpu_temp_c", false), ("gpu_mem_used_mb", false)] {
        let of = if low { &e.min } else { &e.max };
        if let Some(n) = of.get(k) {
            v.push(format!("{} {k}={n}", if low { "lowest" } else { "highest" }));
        }
    }
    v.join(", ")
}

/// The computer and the system's own record, for the first lines of the section. Waits for the slow sources (each has a limit).
pub async fn battery_facts() -> Vec<String> {
    let slow = events::wait().await;
    let Some(v) = tokio::task::spawn_blocking(look).await.ok().flatten() else { return vec!["not started".into()] };
    let mut out: Vec<String> = v.info.rows().iter().map(|(k, x)| format!("{}: {}", k.replace('_', " "), x.words())).collect();
    out.push(format!("unexpected stops recorded by the system in {} days: {}", events::DAYS, slow.log.shutdowns.words()));
    out.push(format!("disk operations with an error or repeated in {} days: {}", events::DAYS, slow.log.disk.words()));
    // which readings this system does not give, once, instead of in every line
    let missing: Vec<String> = v.reading.rows().iter().filter_map(|(k, x)| if let Val::No(w) = x { Some(format!("{k} ({})", w.replace('_', " "))) } else { None }).collect();
    out.push(format!("readings this computer does not give now: {}", if missing.is_empty() { "none".into() } else { missing.join(", ") }));
    out
}

/// The last lines of the recorder, for the report of a battery that was cut. Only when that stop is the newest one and not older than the battery.
pub fn cut_battery(started_unix: u64) -> Vec<String> {
    let Some(h) = HEALTH.get() else { return vec![] };
    let i = h.store.lock().unwrap_or_else(|e| e.into_inner()).last().cloned();
    i.filter(|i| i["at"].as_u64().unwrap_or(0) >= started_unix).map(|i| incident::words(&i, None)).unwrap_or_default()
}

// ------------------------------------------------------------------------------------------------ `buriti --health [--json]`

/// One reading on the terminal, for a person and for the CI. No server, nothing written, no model.
pub fn cli_main() -> i32 {
    let models = Paths::from_env().models;
    let Ok(rt) = tokio::runtime::Builder::new_current_thread().enable_all().build() else { return 1 };
    let slow = rt.block_on(events::wait());
    let info = info::read(&models, Some(&slow.gpus));
    let reading = read_twice(&mut reading::Sampler::new(&models));
    let v = View { info, reading, slow: Some(slow), incident: None };
    if std::env::args_os().any(|a| a == "--json") {
        println!("{}", v.json());
    } else {
        print!("{}", v.text());
    }
    0
}
