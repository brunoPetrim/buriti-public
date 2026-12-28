//! One running Buriti per data folder (round a24, with start with the system), and the two small routes that go with it.
//!
//! **The guard.** `serve` takes `instance.lock` in the data folder (`BURITI_HOME`, so every home has its own lock and tests, CI and
//! side-by-side copies with their own homes never see each other). The file is created with `create_new` (atomic: exactly one process
//! wins) and holds `{"pid":N,"port":P}`; the port is written once the web port is bound. A lock whose pid is not alive is stale (a crash,
//! a power cut) and is taken over. A second instance does NOT start another server:
//! - a normal start opens the browser at the instance that runs (the session file of that instance has the token) and exits;
//! - a `--background` start (the login copy) asks the running instance to open its page (`POST /api/instance/open`) and exits quietly.
//!
//! `BURITI_ALLOW_MULTI=1` skips the guard (diagnostics, scripts that start two servers on purpose). The pid test cannot tell a Buriti
//! from another program that got the same pid after a crash: the second instance therefore also connects to the recorded port, and a
//! lock whose port does not answer is treated as stale.
//!
//! **ui_lang.** `POST /api/ui-lang` records the language the page shows, so the native tray menu can speak it (`tray.rs`).
//!
//! Both routes are owner only (loopback, classified `Manage` in `lan.rs`).

use std::path::{Path, PathBuf};
use std::time::Duration;

use axum::{extract::State, http::StatusCode, routing::post, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::server::Shared;

// ------------------------------------------------------------------------------------------------ the lock

pub fn lock_path(home: &Path) -> PathBuf {
    home.join("instance.lock")
}

/// The lock of this process; the file is removed when it is dropped (only if it still names this process).
#[derive(Debug)]
pub struct InstanceLock {
    path: PathBuf,
    pid: u32,
}

#[derive(Debug)]
pub enum Take {
    Got(InstanceLock),
    /// Another live process holds it (`port` 0 = not bound yet).
    Held { pid: u32, port: u16 },
}

fn body(pid: u32, port: u16) -> String {
    json!({ "pid": pid, "port": port }).to_string()
}

/// `(pid, port)` of a lock file's text; `None` when it is empty or not ours.
pub fn parse_lock(text: &str) -> Option<(u32, u16)> {
    let v: Value = serde_json::from_str(text.trim()).ok()?;
    let pid = u32::try_from(v["pid"].as_u64()?).ok()?;
    let port = v["port"].as_u64().and_then(|p| u16::try_from(p).ok()).unwrap_or(0);
    (pid != 0).then_some((pid, port))
}

/// Takes the lock of a data folder. Exactly one of several simultaneous callers gets `Got`.
pub fn take(home: &Path) -> Result<Take, String> {
    take_as(home, std::process::id())
}

/// `take` for a given pid (the tests stand in for other processes).
pub(crate) fn take_as(home: &Path, pid: u32) -> Result<Take, String> {
    let path = lock_path(home);
    std::fs::create_dir_all(home).map_err(|e| format!("could not create {}: {e}", home.display()))?;
    let mut unreadable = 0;
    for _ in 0..12 {
        let mut o = std::fs::OpenOptions::new();
        o.write(true);
        crate::fsafe::owner_only_mode(&mut o);
        if crate::tray::plant(21) {
            o.create(true).truncate(true); // planted: not exclusive, a second instance takes over a live lock
        } else {
            o.create_new(true);
        }
        match o.open(&path) {
            Ok(mut f) => {
                use std::io::Write;
                f.write_all(body(pid, 0).as_bytes()).and_then(|_| f.flush()).map_err(|e| format!("could not write {}: {e}", path.display()))?;
                return Ok(Take::Got(InstanceLock { path, pid }));
            }
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => {
                let text = std::fs::read_to_string(&path).unwrap_or_default();
                match parse_lock(&text) {
                    Some((p, port)) if pid_alive(p) => return Ok(Take::Held { pid: p, port }),
                    Some(_) => {
                        // stale: the process is gone
                        let _ = std::fs::remove_file(&path);
                    }
                    None => {
                        // empty (its owner is between create and write) or garbage: give it a moment, then call it stale
                        unreadable += 1;
                        if unreadable < 4 {
                            std::thread::sleep(Duration::from_millis(60));
                        } else {
                            let _ = std::fs::remove_file(&path);
                        }
                    }
                }
            }
            Err(e) => return Err(format!("could not take {}: {e}", path.display())),
        }
    }
    Err(format!("could not take {} (another start keeps changing it)", path.display()))
}

impl InstanceLock {
    /// Records the port once it is bound (so a second instance knows where to look).
    pub fn set_port(&self, port: u16) {
        let port = if crate::tray::plant(24) { 0 } else { port };
        let _ = crate::fsafe::write_atomic_with(&self.path, body(self.pid, port).as_bytes(), true);
    }
}

impl Drop for InstanceLock {
    fn drop(&mut self) {
        let mine = std::fs::read_to_string(&self.path).ok().and_then(|t| parse_lock(&t)).map(|(p, _)| p == self.pid).unwrap_or(false);
        if mine || crate::tray::plant(23) {
            let _ = std::fs::remove_file(&self.path);
        }
    }
}

/// Is a process with this pid running? (Not proof that it is a Buriti: see the header.)
pub fn pid_alive(pid: u32) -> bool {
    if crate::tray::plant(22) {
        return true;
    }
    alive_os(pid)
}

#[cfg(windows)]
fn alive_os(pid: u32) -> bool {
    use std::ffi::c_void;
    #[link(name = "kernel32")]
    extern "system" {
        fn OpenProcess(access: u32, inherit: i32, pid: u32) -> *mut c_void;
        fn GetExitCodeProcess(h: *mut c_void, code: *mut u32) -> i32;
        fn CloseHandle(h: *mut c_void) -> i32;
    }
    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: i32 = 5;
    if pid == 0 {
        return false;
    }
    // SAFETY: plain calls; the handle is closed; the exit code is written to a local.
    unsafe {
        let h = OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid);
        if h.is_null() {
            // a process of another user that we may not query is still alive
            return std::io::Error::last_os_error().raw_os_error() == Some(ERROR_ACCESS_DENIED);
        }
        let mut code = 0u32;
        let ok = GetExitCodeProcess(h, &mut code);
        CloseHandle(h);
        ok == 0 || code == STILL_ACTIVE
    }
}

#[cfg(unix)]
fn alive_os(pid: u32) -> bool {
    extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const EPERM: i32 = 1;
    let Ok(p) = i32::try_from(pid) else { return false };
    if p <= 0 {
        return false; // 0 and negative values would signal a whole group
    }
    // SAFETY: signal 0 only checks that the process exists.
    if unsafe { kill(p, 0) } == 0 {
        return true;
    }
    std::io::Error::last_os_error().raw_os_error() == Some(EPERM) // exists, owned by someone else
}

#[cfg(not(any(windows, unix)))]
fn alive_os(_pid: u32) -> bool {
    true
}

// ------------------------------------------------------------------------------------------------ entering `serve`

/// What `serve` does after looking at the lock.
pub enum Entry {
    /// Start the server; keep the lock (None with `BURITI_ALLOW_MULTI=1`) until the server stops.
    Run(Option<InstanceLock>),
    /// An instance of this data folder runs and was told to show its page: this process ends.
    AlreadyRunning,
}

/// The address that the terminal shows (the token is the one of the session file). The browser is never started with it: `one_time.rs`.
pub fn page_url(port: u16, token: &str) -> String {
    format!("http://127.0.0.1:{port}/#token={token}")
}

fn session_token(dir: &Path, port: u16) -> Option<String> {
    let text = std::fs::read_to_string(crate::cli::client::session_path(dir, port)).ok()?;
    let v: Value = serde_json::from_str(&text).ok()?;
    (v["port"].as_u64() == Some(u64::from(port))).then(|| v["token"].as_str().map(str::to_string)).flatten().filter(|t| !t.is_empty())
}

async fn answers(port: u16) -> bool {
    matches!(tokio::time::timeout(Duration::from_millis(1500), tokio::net::TcpStream::connect(("127.0.0.1", port))).await, Ok(Ok(_)))
}

/// Takes the lock or, when another instance of this data folder runs, shows its page and says so.
pub async fn enter(paths: &crate::config::Paths, background: bool, no_browser: bool) -> Result<Entry, String> {
    enter_in(paths, &crate::cli::client::session_dir(paths), background, no_browser).await
}

/// Same, with the folder of the session files given (the tests use their own).
pub(crate) async fn enter_in(paths: &crate::config::Paths, sess_dir: &Path, background: bool, no_browser: bool) -> Result<Entry, String> {
    if std::env::var_os("BURITI_ALLOW_MULTI").is_some() {
        return Ok(Entry::Run(None));
    }
    let mut reclaimed = false;
    loop {
        let (pid, port) = match take(&paths.home)? {
            Take::Got(l) => return Ok(Entry::Run(Some(l))),
            Take::Held { pid, port } => (pid, port),
        };
        // the holder may still be binding its port: wait for a port that answers and a session file
        let mut found: Option<(u16, String)> = None;
        for _ in 0..50 {
            let cur = std::fs::read_to_string(lock_path(&paths.home)).ok().and_then(|t| parse_lock(&t)).map(|(_, p)| p).unwrap_or(port);
            if cur != 0 && answers(cur).await {
                if let Some(tok) = session_token(sess_dir, cur) {
                    found = Some((cur, tok));
                    break;
                }
            }
            if !pid_alive(pid) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(200)).await;
        }
        let Some((port, token)) = found else {
            if !reclaimed && pid_alive(pid) {
                // alive but silent for 10 s: most likely another program that got the pid of a crashed Buriti; take the lock over once
                reclaimed = true;
                let _ = std::fs::remove_file(lock_path(&paths.home));
                continue;
            }
            if !pid_alive(pid) {
                continue; // it ended meanwhile: take the lock
            }
            return Err(format!("another Buriti (process {pid}) holds {} but does not answer; remove that file if it is not running", lock_path(&paths.home).display()));
        };
        let url = page_url(port, &token);
        let skip_browser = no_browser || std::env::var_os("BURITI_NO_BROWSER").is_some();
        if background {
            // the login copy: ask the running instance to open its page, quietly
            if !skip_browser && !ask_to_open(port, &token).await {
                if let Some(code) = ask_for_code(port, &token).await {
                    crate::cli::boot::open_code(port, &code);
                }
            }
        } else {
            println!("Buriti is already running for this data folder (process {pid}, port {port}).");
            let code = if skip_browser { None } else { ask_for_code(port, &token).await };
            match code {
                Some(code) => {
                    println!("Opening it in the browser.");
                    crate::cli::boot::open_code(port, &code);
                }
                None => println!("Open it at:\n\n  {url}\n"),
            }
        }
        return Ok(Entry::AlreadyRunning);
    }
}

async fn ask_to_open(port: u16, token: &str) -> bool {
    let Ok(http) = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(5)).build() else { return false };
    match http.post(format!("http://127.0.0.1:{port}/api/instance/open")).header("X-Buriti-Token", token).send().await {
        Ok(r) => r.status().is_success(),
        Err(_) => false,
    }
}

/// A one-time code for the browser, from the instance that runs (`one_time.rs`). `None`: it did not answer, or refused the token.
pub(crate) async fn ask_for_code(port: u16, token: &str) -> Option<String> {
    let http = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(5)).build().ok()?;
    let r = http.post(format!("http://127.0.0.1:{port}/api/instance/code")).header("X-Buriti-Token", token).send().await.ok()?;
    if !r.status().is_success() {
        return None;
    }
    let v: Value = serde_json::from_str(&r.text().await.ok()?).ok()?;
    v["code"].as_str().filter(|c| crate::one_time::looks_like_a_code(c)).map(str::to_string)
}

// ------------------------------------------------------------------------------------------------ routes

pub fn routes() -> Router<Shared> {
    Router::new().route("/ui-lang", post(post_ui_lang)).route("/instance/open", post(post_open))
}

type ApiErr = (StatusCode, String);

#[derive(Deserialize)]
struct LangBody {
    lang: String,
}

/// Records the page language in the settings; `Ok(true)` when it changed (nothing is written when it did not).
pub fn apply_ui_lang(s: &mut crate::config::Settings, lang: &str) -> Result<bool, String> {
    let code = if crate::tray::plant(25) { lang.to_string() } else { crate::tray::normalize_ui_lang(lang) };
    if code.is_empty() {
        return Err(format!("unknown interface language \"{}\"", lang.chars().take(20).collect::<String>()));
    }
    if s.ui_lang == code {
        return Ok(false);
    }
    s.ui_lang = code;
    Ok(true)
}

async fn post_ui_lang(State(st): State<Shared>, Json(b): Json<LangBody>) -> Result<Json<Value>, ApiErr> {
    let mut s = st.settings.write().await;
    let changed = apply_ui_lang(&mut s, &b.lang).map_err(|e| (StatusCode::BAD_REQUEST, e))?;
    if changed {
        st.paths.save_settings(&s).map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, format!("could not save the settings: {e}")))?;
    }
    Ok(Json(json!({ "ui_lang": s.ui_lang, "changed": changed })))
}

/// A second start (the login copy) asks this instance to show its page.
async fn post_open(State(st): State<Shared>) -> Json<Value> {
    let skip = std::env::var_os("BURITI_NO_BROWSER").is_some();
    if !skip {
        crate::cli::boot::open_page(st.port);
    }
    Json(json!({ "opened": !skip }))
}

// ------------------------------------------------------------------------------------------------ tests

#[cfg(test)]
mod tests {
    use super::*;

    const DEAD_PID: u32 = 2_000_000_000;

    fn home(name: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("buriti-a24-inst-{}-{name}", std::process::id()));
        let _ = std::fs::remove_dir_all(&d);
        std::fs::create_dir_all(&d).unwrap();
        d
    }

    fn got(t: Take) -> InstanceLock {
        match t {
            Take::Got(l) => l,
            Take::Held { pid, port } => panic!("expected the lock, it is held by {pid} on port {port}"),
        }
    }

    #[test]
    fn a_second_instance_of_the_same_home_is_held_and_knows_the_port() {
        let h = home("same");
        let a = got(take(&h).unwrap());
        match take(&h).unwrap() {
            Take::Held { pid, port } => {
                assert_eq!(pid, std::process::id());
                assert_eq!(port, 0, "not bound yet");
            }
            Take::Got(_) => panic!("a live lock was taken twice"),
        }
        a.set_port(8431);
        match take(&h).unwrap() {
            Take::Held { port, .. } => assert_eq!(port, 8431, "the recorded port"),
            Take::Got(_) => panic!("a live lock was taken twice"),
        }
        drop(a);
        assert!(!lock_path(&h).exists(), "the lock goes away with its owner");
        drop(got(take(&h).unwrap())); // free again
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn every_home_has_its_own_lock() {
        let (h1, h2) = (home("own1"), home("own2"));
        let a = got(take(&h1).unwrap());
        let b = got(take(&h2).unwrap()); // tests and CI start instances with their own BURITI_HOME
        drop((a, b));
        let _ = (std::fs::remove_dir_all(&h1), std::fs::remove_dir_all(&h2));
    }

    #[test]
    fn two_homes_two_instances_in_one_test_and_a_third_of_the_first_is_held() {
        let (h1, h2) = (home("pair1"), home("pair2"));
        let a = got(take(&h1).unwrap());
        let b = got(take(&h2).unwrap());
        assert!(matches!(take(&h1).unwrap(), Take::Held { .. }));
        assert!(matches!(take(&h2).unwrap(), Take::Held { .. }));
        drop(a);
        assert!(matches!(take(&h2).unwrap(), Take::Held { .. }), "the other home is untouched");
        drop(got(take(&h1).unwrap()));
        drop(b);
        let _ = (std::fs::remove_dir_all(&h1), std::fs::remove_dir_all(&h2));
    }

    #[test]
    fn a_lock_of_a_dead_process_is_taken_over() {
        let h = home("stale");
        std::fs::write(lock_path(&h), body(DEAD_PID, 8421)).unwrap();
        let l = got(take(&h).unwrap());
        let (pid, port) = parse_lock(&std::fs::read_to_string(lock_path(&h)).unwrap()).unwrap();
        assert_eq!((pid, port), (std::process::id(), 0), "the new owner is recorded");
        drop(l);
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn an_empty_or_garbage_lock_is_taken_over_after_a_moment() {
        let h = home("garbage");
        std::fs::write(lock_path(&h), "").unwrap();
        drop(got(take(&h).unwrap()));
        std::fs::write(lock_path(&h), "not json at all").unwrap();
        drop(got(take(&h).unwrap()));
        std::fs::write(lock_path(&h), "{\"pid\":0,\"port\":1}").unwrap();
        drop(got(take(&h).unwrap()));
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn the_lock_is_atomic_exactly_one_of_many_wins() {
        let h = home("race");
        for round in 0..5 {
            let barrier = std::sync::Arc::new(std::sync::Barrier::new(8));
            let mut hs = Vec::new();
            for _ in 0..8 {
                let (b, h) = (barrier.clone(), h.clone());
                hs.push(std::thread::spawn(move || {
                    b.wait();
                    take(&h).unwrap()
                }));
            }
            let all: Vec<Take> = hs.into_iter().map(|t| t.join().unwrap()).collect();
            let winners = all.iter().filter(|t| matches!(t, Take::Got(_))).count();
            assert_eq!(winners, 1, "round {round}: {winners} instances took the same lock");
            drop(all);
            assert!(!lock_path(&h).exists());
        }
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn a_dropped_lock_never_removes_the_file_of_another_owner() {
        let h = home("other");
        let a = got(take(&h).unwrap());
        std::fs::write(lock_path(&h), body(DEAD_PID, 1)).unwrap(); // somebody else took over meanwhile
        drop(a);
        assert!(lock_path(&h).exists(), "the file of another owner stays");
        let _ = std::fs::remove_dir_all(&h);
    }

    #[test]
    fn pid_alive_knows_this_process_and_not_a_missing_one() {
        assert!(pid_alive(std::process::id()));
        assert!(!pid_alive(DEAD_PID));
        assert!(!pid_alive(0));
    }

    #[test]
    fn lock_text_round_trips_and_rejects_foreign_text() {
        assert_eq!(parse_lock(&body(1234, 8421)), Some((1234, 8421)));
        assert_eq!(parse_lock("  {\"pid\":7}\n"), Some((7, 0)));
        assert_eq!(parse_lock(""), None);
        assert_eq!(parse_lock("{\"pid\":-3}"), None);
        assert_eq!(parse_lock("{\"port\":9}"), None);
        assert_eq!(page_url(8421, "abc"), "http://127.0.0.1:8421/#token=abc");
    }

    #[test]
    fn the_page_language_is_recorded_normalised_and_only_when_it_changes() {
        let mut s = crate::config::Settings::default();
        assert_eq!(s.ui_lang, "");
        assert_eq!(apply_ui_lang(&mut s, "pt-BR"), Ok(true));
        assert_eq!(s.ui_lang, "pt", "stored as a code of the table");
        assert_eq!(apply_ui_lang(&mut s, "pt"), Ok(false), "nothing to save when it did not change");
        assert_eq!(apply_ui_lang(&mut s, "tl"), Ok(true));
        assert_eq!(s.ui_lang, "fil");
        assert!(apply_ui_lang(&mut s, "klingon").is_err());
        assert!(apply_ui_lang(&mut s, "").is_err());
        assert_eq!(s.ui_lang, "fil", "a refused value changes nothing");
        // the setting survives the settings file, and an old file without it loads
        let back: crate::config::Settings = serde_json::from_str(&serde_json::to_string(&s).unwrap()).unwrap();
        assert_eq!(back.ui_lang, "fil");
        let old: crate::config::Settings = serde_json::from_str("{}").unwrap();
        assert_eq!(old.ui_lang, "");
        // a made-up value in the file is dropped by the normal sanitising
        let bad = crate::config::Settings { ui_lang: "zz".into(), ..Default::default() }.sanitize().unwrap();
        assert_eq!(bad.ui_lang, "");
        let good = crate::config::Settings { ui_lang: "AR-EG".into(), ..Default::default() }.sanitize().unwrap();
        assert_eq!(good.ui_lang, "ar");
    }

    #[tokio::test]
    async fn enter_runs_with_a_free_home_and_reports_a_running_one_without_a_second_server() {
        let h = home("enter");
        let paths = crate::config::Paths { home: h.clone(), ..crate::config::Paths::from_env() };
        let first = match enter_in(&paths, &h, true, true).await.unwrap() {
            Entry::Run(Some(l)) => l,
            _ => panic!("a free home must run"),
        };
        // an answering port and a session file: the second start finds the first and ends (no browser: no_browser = true)
        let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
        let port = listener.local_addr().unwrap().port();
        first.set_port(port);
        let sess = home("enter-sess");
        crate::cli::client::write_session_in(&sess, port, "tok123").unwrap();
        assert!(matches!(enter_in(&paths, &sess, true, true).await.unwrap(), Entry::AlreadyRunning));
        assert!(matches!(enter_in(&paths, &sess, false, true).await.unwrap(), Entry::AlreadyRunning));
        drop(first);
        assert!(matches!(enter_in(&paths, &sess, true, true).await.unwrap(), Entry::Run(Some(_))), "free again after the first ends");
        let _ = (std::fs::remove_dir_all(&h), std::fs::remove_dir_all(&sess));
    }
}
