//! Whisper through whisper.cpp as an alternative engine for transcription (D122).
//!
//! `whisper-server` (from the official whisper.cpp release, downloaded by the UI with its SHA-256 checked, see
//! `download.rs`) runs as a child process of Buriti. Buriti is its only client:
//!  - it listens on `127.0.0.1` on a port Buriti picked (ephemeral, never shown to the user, never in a URL of the UI);
//!  - RESIDUAL RISK, accepted by the owner (2026-12-01): the server answers CORS `*` and has no authentication, so a web
//!    page in the user's browser could in theory find the port and call it. Mitigations are only these: ephemeral port
//!    per run, loopback only, started on demand and stopped when idle and on exit, never `/load`, never `--convert`,
//!    the port never shown to the user. A token proxy is on the ROADMAP, not built;
//!  - it starts with an empty working directory of its own (ggml loads `ggml-*.dll` from the working directory: never a
//!    user or download folder), `--public` pointing at another empty directory, without `--convert` (no ffmpeg: Buriti sends
//!    16 kHz mono WAV), `--tmp-dir` or `--vad`, with GGML_BACKEND_PATH, WHISPER_ARG_DEVICE and WHISPER_COMMON_MINIAUDIO_SKIP
//!    removed from its environment; Buriti never calls `/load`;
//!  - it is stopped when idle (like the chat model, D85/D117) and when Buriti ends (`child_guard`).
//!
//! Only the multilingual models of `models.rs` are offered. Timestamps are the real ones of the segments (no 30 s blocks).

pub mod models;

use std::{
    ffi::OsString,
    process::Stdio,
    sync::{
        atomic::{AtomicUsize, Ordering},
        Arc, Mutex as StdMutex,
    },
    time::{Duration, Instant},
};

use serde_json::Value;
use tokio::{process::Child, process::Command, sync::Mutex};

use crate::{
    config::{Paths, Settings},
    errcode::{coded, english},
};

/// How long the server may take to load the model and answer `/health`.
const READY_TIMEOUT: Duration = Duration::from_secs(120);
const READY_POLL: Duration = Duration::from_millis(200);
/// Minutes without a request after which the server is stopped when the setting is `auto` (the model reloads in seconds).
pub const AUTO_IDLE_MINUTES: u64 = 15;

/// Is whisper.cpp offered for this system, and which asset of its release is the package? `None` = not available
/// (macOS has no binary in the official release, 32-bit and other systems neither).
pub fn asset_name(os: &str, arch: &str) -> Option<&'static str> {
    match (os, arch) {
        ("windows", "x86_64") => Some("whisper-bin-x64.zip"),
        ("linux", "x86_64") => Some("whisper-bin-ubuntu-x64.tar.gz"),
        ("linux", "aarch64") => Some("whisper-bin-ubuntu-arm64.tar.gz"),
        _ => None,
    }
}

/// The asset of this system.
pub fn this_asset() -> Option<&'static str> {
    asset_name(std::env::consts::OS, std::env::consts::ARCH)
}

/// The idle limit for the `idle_unload` setting: `never` keeps it, `now` stops it right after each answer, minutes are minutes,
/// anything else is the automatic mode.
pub fn idle_limit(setting: &str) -> Option<Duration> {
    match setting {
        "never" => None,
        "now" => Some(Duration::ZERO),
        s => Some(Duration::from_secs(s.parse::<u64>().ok().filter(|m| *m > 0).unwrap_or(AUTO_IDLE_MINUTES) * 60)),
    }
}

/// What the user asked of one transcription.
#[derive(Debug, Clone)]
pub struct Job {
    /// 16 kHz mono 16-bit WAV (what Buriti already produces for every engine)
    pub wav: Vec<u8>,
    /// two-letter code; `None` = let Whisper detect it
    pub language: Option<String>,
    pub temperature: f32,
    /// segments with their real times are needed (`srt`, `vtt`, `verbose_json`)
    pub timed: bool,
    /// word times are needed (`timestamp_granularities[]=word`): asks the server for token timestamps (A21-S26)
    pub words: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Transcript {
    pub text: String,
    /// as the server says it (`verbose_json` only)
    pub language: Option<String>,
    /// (start, end, text) in seconds; empty unless `Job::timed`
    pub segments: Vec<(f64, f64, String)>,
    /// (start, end, word) in seconds, from the `words` of each segment of `verbose_json`; empty when the server gave none
    pub words: Vec<(f64, f64, String)>,
}

fn random_hex(bytes: usize) -> String {
    let mut raw = vec![0u8; bytes];
    // no randomness source is not a state we can continue from: the secret prefix is the protection of the port
    getrandom::fill(&mut raw).expect("random source");
    raw.iter().map(|b| format!("{b:02x}")).collect()
}

/// The arguments of `whisper-server`. Everything it is NOT given matters as much: no `--convert`, no `--public`.
pub fn server_args(model: &std::path::Path, port: u16, prefix: &str, threads: u32, public_dir: &std::path::Path) -> Vec<OsString> {
    let mut a: Vec<OsString> = vec!["-m".into(), model.as_os_str().to_owned(), "--host".into(), "127.0.0.1".into(), "--port".into(), port.to_string().into()];
    if !prefix.is_empty() {
        a.extend(["--request-path".into(), prefix.into()]);
    }
    // `-l auto`: the server's own default language is English; `-nlp`: no language probabilities in the answers
    a.extend(["-l".into(), "auto".into()]);
    if threads > 0 {
        a.extend(["-t".into(), threads.to_string().into()]);
    }
    a.extend(["-nlp".into(), "--public".into(), public_dir.as_os_str().to_owned()]);
    a
}

/// Variables that change where whisper-server looks for code or which device it uses: never inherited.
pub const CLEARED_ENV: [&str; 3] = ["GGML_BACKEND_PATH", "WHISPER_ARG_DEVICE", "WHISPER_COMMON_MINIAUDIO_SKIP"];

/// Windows exit codes of a program whose DLLs are missing (0xC0000135 not found, 0xC000007B bad image, 0xC0000139 entry
/// point not found): the Visual C++ runtime that the whisper.cpp zip does not contain.
pub fn exit_means_missing_runtime(code: Option<i32>) -> bool {
    matches!(code.map(|c| c as u32), Some(0xC000_0135 | 0xC000_007B | 0xC000_0139))
}

/// Time allowed for one request: generous for a slow CPU (several times real time), never unbounded.
pub fn request_timeout(wav_len: usize) -> Duration {
    let seconds = wav_len as u64 / 32_000; // 16 kHz, 16 bit, mono
    Duration::from_secs((120 + seconds * 3).min(30 * 60))
}

fn http_error_text(bytes: &[u8]) -> String {
    if let Some(e) = serde_json::from_slice::<Value>(bytes).ok().and_then(|v| v.get("error").and_then(Value::as_str).map(str::to_string)) {
        return e.chars().take(300).collect();
    }
    String::from_utf8_lossy(bytes).chars().take(300).collect()
}

/// A free port picked by the system (only the probe: another program could take it before the child does).
fn ephemeral_port() -> Result<u16, String> {
    std::net::TcpListener::bind(("127.0.0.1", 0))
        .and_then(|l| l.local_addr())
        .map(|a| a.port())
        .map_err(|e| coded("err_no_port", &[&e.to_string()], format!("could not open any local port: {e}")))
}

/// The `multipart/form-data` body of `/inference`: the WAV as `file` and the other fields as text.
pub fn build_multipart(boundary: &str, fields: &[(&str, &str)], wav: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(wav.len() + 512);
    out.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n").bytes());
    out.extend_from_slice(wav);
    out.extend_from_slice(b"\r\n");
    for (name, value) in fields {
        out.extend(format!("--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{value}\r\n").bytes());
    }
    out.extend(format!("--{boundary}--\r\n").bytes());
    out
}

/// The text fields sent with a job. `language` is always sent: without it whisper-server assumes English.
pub fn job_fields(job: &Job) -> Vec<(&'static str, String)> {
    let mut f = vec![
        ("response_format", if job.timed { "verbose_json" } else { "json" }.to_string()),
        ("language", job.language.clone().unwrap_or_else(|| "auto".to_string())),
        ("temperature", format!("{}", job.temperature)),
        // 0 would become 60 and cut the segments every 60 characters
        ("max_len", "100000".to_string()),
        ("no_timestamps", "false".to_string()),
    ];
    if job.words && !plant_words(3) {
        // the server merges the tokens into the `words` of each segment only with token timestamps on (`verbose_json` turns them on too)
        f.push(("token_timestamps", "true".to_string()));
    }
    f
}

fn bad_reply(why: impl AsRef<str>) -> String {
    let why = why.as_ref();
    coded("err_whisper_reply", &[why], format!("whisper-server sent an answer Buriti cannot read: {why}"))
}
/// Whisper writes tags for stretches without speech. A tag that only says "there is nothing here" is not text the user said, so
/// it is removed (a segment that only held it disappears): `[BLANK_AUDIO]` (exact case) and `[ Silence ]` / `[SILENCE]` /
/// `(silence)` (any case, spaces inside the brackets allowed). Tags that DESCRIBE a sound (`[MUSIC]`, `[Applause]`, `[ Inaudible ]`,
/// `(laughs)`) carry information and are kept, as is any other bracketed text and every word that merely contains these names.
fn is_silence_tag(inner: &str) -> bool {
    let t = inner.trim();
    t == "BLANK_AUDIO" || t.eq_ignore_ascii_case("silence")
}

fn strip_blank(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(i) = rest.find(['[', '(']) {
        let close = if rest.as_bytes()[i] == b'[' { ']' } else { ')' };
        let after = &rest[i + 1..];
        // the tag ends at the first closer, with no other opener in between and a short body (a real tag is a few words)
        let body_end = after.find([close, '[', '(']).filter(|&j| after[j..].starts_with(close) && j <= 24);
        match body_end {
            Some(j) if is_silence_tag(&after[..j]) && (close == ']' || after[..j].trim().eq_ignore_ascii_case("silence")) => {
                out.push_str(&rest[..i]);
                out.push(' ');
                rest = &after[j + 1..];
            }
            _ => {
                out.push_str(&rest[..=i]);
                rest = after;
            }
        }
    }
    out.push_str(rest);
    out.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// The same for a text with several lines (one segment per line): the lines are kept, the empty ones dropped.
fn strip_blank_keep_lines(text: &str) -> String {
    text.lines().map(strip_blank).filter(|l| !l.is_empty()).collect::<Vec<_>>().join("\n")
}

/// Reads the answer of `/inference`: `json` (`{"text"}`) or `verbose_json` (`{"text","language","segments":[{"start","end","text"}]}`,
/// times in seconds). Anything else is an error, never a guess.
pub fn map_response(timed: bool, body: &[u8]) -> Result<Transcript, String> {
    let v: Value = serde_json::from_slice(body).map_err(|e| bad_reply(format!("not JSON ({e})")))?;
    if let Some(e) = v.get("error").filter(|e| !e.is_null()) {
        let msg = e.as_str().map(str::to_string).unwrap_or_else(|| e.to_string());
        return Err(coded("err_whisper_failed", &[&msg], format!("whisper-server failed: {msg}")));
    }
    let top = v.get("text").and_then(Value::as_str).map(strip_blank_keep_lines);
    if !timed {
        return Ok(Transcript { text: top.ok_or_else(|| bad_reply("no `text`"))?, language: None, segments: vec![], words: vec![] });
    }
    let list = v.get("segments").and_then(Value::as_array).ok_or_else(|| bad_reply("no `segments`"))?;
    let mut segments = Vec::with_capacity(list.len());
    let mut words = Vec::new();
    let mut last_end = 0.0f64;
    for s in list {
        if let Some(l) = s.get("words").and_then(Value::as_array) {
            words.extend(words_of(l));
        }
        let text = s.get("text").and_then(Value::as_str).ok_or_else(|| bad_reply("a segment has no `text`")).map(strip_blank)?;
        let time = |k: &str| s.get(k).and_then(Value::as_f64).filter(|t| t.is_finite() && *t >= 0.0).ok_or_else(|| bad_reply(format!("a segment has no valid `{k}`")));
        let (start, end) = (time("start")?, time("end")?);
        if end < start || start + 1e-6 < last_end {
            return Err(bad_reply("the segment times are out of order"));
        }
        last_end = end;
        if !text.is_empty() {
            segments.push((start, end, text));
        }
    }
    let text = top.unwrap_or_else(|| segments.iter().map(|s| s.2.as_str()).collect::<Vec<_>>().join(" "));
    let language = v.get("language").and_then(Value::as_str).filter(|l| !l.is_empty()).map(str::to_string);
    Ok(Transcript { text, language, segments, words })
}

/// The `words` of one segment. whisper-server's entries are TOKENS (it only joins the pieces of one UTF-8 character): a token whose
/// text starts with a space begins a word, one without (`ing`, `.`, `,`) continues the previous word, whose end time becomes its own.
/// Entries without valid times are skipped (never guessed); the special tokens never arrive (the server drops them), and words that
/// only hold a silence tag are removed after the merge.
/// Planted defects of the word times (tests only; always false in the program): 1 = continuation tokens are not merged, 2 = the end
/// of a merged word stays the end of its first token, 3 = `token_timestamps` is not sent.
#[cfg(test)]
pub(crate) fn plant_words(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A21_WORDS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant_words(_n: u32) -> bool {
    false
}

fn words_of(list: &[Value]) -> Vec<(f64, f64, String)> {
    let mut out: Vec<(f64, f64, String)> = Vec::new();
    for w in list {
        let time = |k: &str| w.get(k).and_then(Value::as_f64).filter(|t| t.is_finite() && *t >= 0.0);
        let (Some(start), Some(end), Some(raw)) = (time("start"), time("end"), w.get("word").and_then(Value::as_str)) else { continue };
        if end < start || raw.trim().is_empty() {
            continue;
        }
        match out.last_mut() {
            Some(last) if !raw.starts_with(char::is_whitespace) && !plant_words(1) => {
                last.2.push_str(raw);
                if !plant_words(2) {
                    last.1 = end;
                }
            }
            _ => out.push((start, end, raw.to_string())),
        }
    }
    out.into_iter().map(|(a, z, t)| (a, z, strip_blank(&t))).filter(|w| !w.2.is_empty()).collect()
}

struct Running {
    /// `None` only for a server somebody else runs (tests)
    child: Option<Child>,
    port: u16,
    prefix: String,
    model_id: String,
    threads: u32,
}

/// The whisper-server process and the client that talks to it.
pub struct Whisper {
    paths: Paths,
    run: Mutex<Option<Running>>,
    /// requests being served now (the idle stop never runs while one is)
    busy: AtomicUsize,
    last_use: StdMutex<Instant>,
    /// idle limit of the latest request (`None` = never stop)
    limit: StdMutex<Option<Duration>>,
    watcher: std::sync::Once,
    http: reqwest::Client,
    probe: reqwest::Client,
}

struct Busy<'a>(&'a Whisper);

impl<'a> Busy<'a> {
    fn new(w: &'a Whisper) -> Self {
        w.busy.fetch_add(1, Ordering::SeqCst);
        Busy(w)
    }
}

impl Drop for Busy<'_> {
    fn drop(&mut self) {
        *self.0.last_use.lock().unwrap_or_else(|e| e.into_inner()) = Instant::now();
        self.0.busy.fetch_sub(1, Ordering::SeqCst);
    }
}

/// Is an error one the user fixes in Settings (not installed, no model) rather than a failure of the server?
pub fn is_setup_error(e: &str) -> bool {
    matches!(crate::errcode::code_of(e).as_deref(), Some("err_whisper_unsupported" | "err_whisper_not_installed" | "err_whisper_no_model" | "err_whisper_model_missing"))
}

impl Whisper {
    pub fn new(paths: Paths) -> Arc<Self> {
        Arc::new(Self {
            paths,
            run: Mutex::new(None),
            busy: AtomicUsize::new(0),
            last_use: StdMutex::new(Instant::now()),
            limit: StdMutex::new(None),
            watcher: std::sync::Once::new(),
            http: reqwest::Client::builder().connect_timeout(Duration::from_secs(3)).timeout(Duration::from_secs(30 * 60)).build().expect("http client"),
            probe: reqwest::Client::builder().timeout(Duration::from_millis(800)).build().expect("http client"),
        })
    }

    /// The model to run: the chosen one (it must be installed) or, with no choice, the first installed one.
    pub fn resolve_model(&self, s: &Settings) -> Result<(&'static models::WhisperModel, std::path::PathBuf), String> {
        let dir = self.paths.whisper_models_dir();
        if !s.whisper_model.is_empty() {
            let m = models::find(&s.whisper_model).ok_or_else(|| coded("err_whisper_bad_model", &[], "Unknown Whisper model."))?;
            let p = dir.join(m.file);
            return if p.is_file() { Ok((m, p)) } else { Err(coded("err_whisper_model_missing", &[m.file], format!("The Whisper model {} is not downloaded. Download it in Settings.", m.file))) };
        }
        models::MODELS
            .iter()
            .map(|m| (m, dir.join(m.file)))
            .find(|(_, p)| p.is_file())
            .ok_or_else(|| coded("err_whisper_no_model", &[], "No Whisper model is downloaded. Choose and download one in Settings."))
    }

    /// Transcribes one audio: starts the server if needed, sends the job, maps the answer.
    pub async fn transcribe(self: &Arc<Self>, s: &Settings, job: Job) -> Result<Transcript, String> {
        self.transcribe_keep(s, job, None).await
    }

    /// `transcribe` with the `keep_alive` of the request (same meaning as for the chat model: seconds or a duration, 0 = stop the
    /// server right after the answer, -1 = keep it running; none = the `idle_unload` setting). It stays in force until the next
    /// request, which goes back to the setting if it gives none. The idle watcher still ticks every 15 s, so a time is exact to
    /// about that much (0 is exact: the server is stopped when the answer is over).
    pub async fn transcribe_keep(self: &Arc<Self>, s: &Settings, job: Job, keep: Option<crate::idle::KeepAlive>) -> Result<Transcript, String> {
        let keep = if crate::idle::plant(3) { None } else { keep }; // planted defect: the request value is ignored
        let limit = match keep {
            None => idle_limit(&s.idle_unload),
            Some(crate::idle::KeepAlive::Forever) => None,
            Some(crate::idle::KeepAlive::For(d)) => Some(d),
        };
        let r = {
            let _busy = Busy::new(self);
            *self.limit.lock().unwrap_or_else(|e| e.into_inner()) = limit;
            self.transcribe_job(s, job).await
        };
        if limit == Some(Duration::ZERO) {
            self.stop_if_idle().await;
        }
        r
    }

    async fn transcribe_job(self: &Arc<Self>, s: &Settings, job: Job) -> Result<Transcript, String> {
        let (port, prefix) = self.ensure(s).await?;
        let boundary = format!("buriti-{}", random_hex(12));
        let fields = job_fields(&job);
        let refs: Vec<(&str, &str)> = fields.iter().map(|(k, v)| (*k, v.as_str())).collect();
        let body = build_multipart(&boundary, &refs, &job.wav);
        let url = format!("http://127.0.0.1:{port}{prefix}/inference");
        let resp = match self.http.post(url).timeout(request_timeout(job.wav.len())).header("Content-Type", format!("multipart/form-data; boundary={boundary}")).body(body).send().await {
            Ok(r) => r,
            Err(e) => {
                // the process died or hung up: the next request starts a new one
                self.stop().await;
                return Err(coded("err_whisper_net", &[&e.to_string()], format!("whisper-server did not answer: {e}")));
            }
        };
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| bad_reply(e.to_string()))?;
        if !status.is_success() {
            let text = http_error_text(&bytes);
            return Err(coded("err_whisper_http", &[&status.as_u16().to_string(), &text], format!("whisper-server answered {}: {text}", status.as_u16())));
        }
        map_response(job.timed, &bytes)
    }

    /// The server is running for the model and threads of `s`; starts it (or restarts it) if not. Returns port and prefix.
    async fn ensure(self: &Arc<Self>, s: &Settings) -> Result<(u16, String), String> {
        let (model, model_path) = self.resolve_model(s)?;
        let mut guard = self.run.lock().await;
        if let Some(r) = guard.as_mut() {
            let alive = match r.child.as_mut() {
                Some(c) => matches!(c.try_wait(), Ok(None)),
                None => true,
            };
            if alive && r.model_id == model.id && r.threads == s.threads {
                return Ok((r.port, r.prefix.clone()));
            }
            if let Some(mut c) = r.child.take() {
                let _ = c.kill().await;
            }
            *guard = None;
        }
        let running = self.spawn(model, &model_path, s.threads).await?;
        let out = (running.port, running.prefix.clone());
        *guard = Some(running);
        drop(guard);
        self.start_watcher();
        Ok(out)
    }

    async fn spawn(&self, model: &models::WhisperModel, model_path: &std::path::Path, threads: u32) -> Result<Running, String> {
        let bin = self.paths.whisper_binary();
        if !bin.is_file() {
            return Err(coded("err_whisper_not_installed", &[&bin.display().to_string()], format!("whisper-server not found: {}. Install the Whisper package in Settings.", bin.display())));
        }
        let work = self.paths.whisper_work_dir();
        std::fs::create_dir_all(&work).map_err(|e| e.to_string())?;
        let log_path = self.paths.home.join("whisper.log");
        let log = std::fs::File::create(&log_path).map_err(|e| format!("whisper.log: {e}"))?;
        let log_err = log.try_clone().map_err(|e| format!("whisper.log: {e}"))?;
        let port = ephemeral_port()?;
        // no secret route prefix: it needs a whisper-server flag nobody has run here, and the owner chose the plain mitigations
        let prefix = String::new();
        let mut cmd = Command::new(&bin);
        std::fs::create_dir_all(self.paths.whisper_public_dir()).map_err(|e| e.to_string())?;
        cmd.args(server_args(model_path, port, &prefix, threads, &self.paths.whisper_public_dir())).current_dir(&work).stdin(Stdio::null()).stdout(Stdio::from(log)).stderr(Stdio::from(log_err)).kill_on_drop(true);
        for var in CLEARED_ENV {
            cmd.env_remove(var);
        }
        // shared libraries next to the binary (the Windows loader already looks there)
        #[cfg(unix)]
        if let Some(dir) = bin.parent() {
            let old = std::env::var("LD_LIBRARY_PATH").unwrap_or_default();
            cmd.env("LD_LIBRARY_PATH", if old.is_empty() { dir.display().to_string() } else { format!("{}:{old}", dir.display()) });
        }
        #[cfg(windows)]
        cmd.creation_flags(0x0800_0000); // CREATE_NO_WINDOW
        crate::child_guard::before_spawn(&mut cmd);
        let mut child = cmd.spawn().map_err(|e| coded("err_whisper_start", &[&e.to_string()], format!("Failed to start whisper-server: {e}")))?;
        crate::child_guard::after_spawn(&child);
        let health = format!("http://127.0.0.1:{port}{prefix}/health");
        let started = Instant::now();
        loop {
            if let Ok(Some(code)) = child.try_wait() {
                if exit_means_missing_runtime(code.code()) {
                    return Err(coded("err_whisper_vcredist", &[], "whisper-server could not start: the Microsoft Visual C++ Redistributable 2015-2022 (x64) is missing. Install it from Microsoft (vc_redist.x64.exe) and try again."));
                }
                return Err(coded("err_whisper_exit", &[&code.to_string()], format!("whisper-server exited ({code}). See whisper.log")));
            }
            if matches!(self.probe.get(&health).send().await, Ok(r) if r.status().is_success()) {
                break;
            }
            if started.elapsed() > READY_TIMEOUT {
                let _ = child.kill().await;
                return Err(coded("err_whisper_timeout", &[], "whisper-server did not become ready in time. See whisper.log"));
            }
            tokio::time::sleep(READY_POLL).await;
        }
        eprintln!("[whisper] server ready (model {}, {} s to load)", model.id, started.elapsed().as_secs());
        Ok(Running { child: Some(child), port, prefix, model_id: model.id.to_string(), threads })
    }

    /// Stops the server (the next request starts it again).
    pub async fn stop(&self) {
        let taken = self.run.lock().await.take();
        if let Some(mut r) = taken {
            if let Some(mut c) = r.child.take() {
                let _ = c.kill().await;
            }
        }
    }

    /// Is a server process alive now? (does not wait for a request in progress to start one)
    pub fn is_running(&self) -> bool {
        self.run.try_lock().map(|g| g.is_some()).unwrap_or(true)
    }

    /// One step of the idle watcher: stops the server when no request is running and the limit has passed.
    pub async fn stop_if_idle(&self) -> bool {
        let Some(limit) = *self.limit.lock().unwrap_or_else(|e| e.into_inner()) else { return false };
        if self.busy.load(Ordering::SeqCst) > 0 || self.last_use.lock().unwrap_or_else(|e| e.into_inner()).elapsed() < limit || !self.is_running() {
            return false;
        }
        self.stop().await;
        eprintln!("[whisper] server stopped after {} s without requests; it starts again on the next one", limit.as_secs());
        true
    }

    fn start_watcher(self: &Arc<Self>) {
        let weak = Arc::downgrade(self);
        self.watcher.call_once(|| {
            tokio::spawn(async move {
                loop {
                    tokio::time::sleep(Duration::from_secs(15)).await;
                    let Some(w) = weak.upgrade() else { return };
                    w.stop_if_idle().await;
                }
            });
        });
    }

    #[cfg(test)]
    pub async fn attach_for_test(&self, port: u16, prefix: &str, model_id: &str, threads: u32) {
        *self.run.lock().await = Some(Running { child: None, port, prefix: prefix.to_string(), model_id: model_id.to_string(), threads });
    }

    #[cfg(test)]
    pub fn set_last_use_for_test(&self, t: Instant) {
        *self.last_use.lock().unwrap() = t;
    }

    #[cfg(test)]
    pub fn set_limit_for_test(&self, l: Option<Duration>) {
        *self.limit.lock().unwrap() = l;
    }
}

/// English text of an error for the `/v1` API (which does not go through the UI translations).
pub fn api_text(e: &str) -> String {
    english(e)
}

#[cfg(test)]
pub(crate) mod tests;
