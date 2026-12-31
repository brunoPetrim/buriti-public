//! Whisper through whisper.cpp as an alternative engine for transcription (D122).
//!
//! `whisper-server` (from the official whisper.cpp release, downloaded by the UI with its SHA-256 checked, see
//! `download.rs`) runs as a child process of Buriti. Buriti is its only client:
//!  - it listens on `127.0.0.1` on a port Buriti picked (ephemeral, never shown to the user, never in a URL of the UI);
//!  - the server answers CORS `*` and has no authentication of its own, so every route lives under a SECRET ROUTE PREFIX:
//!    Buriti starts it with `--request-path /<32 random hex digits>` (new at each start) and is the only program that knows
//!    it. A web page that finds the port gets 404 on `/inference`, `/health`, `/load` and `/` (all of them are under the
//!    prefix). A separate proxy process was NOT built (A24-WHISPER-1): its only client would be Buriti itself, and the secret
//!    prefix is enforced by the child, which a proxy in front of an open child port is not. Other mitigations: ephemeral port
//!    per run, loopback only, started on demand and stopped when idle and on exit, never `/load`, never `--convert`, the
//!    port never shown to the user. REMAINING exposure: the prefix is in the child's command line, so a program of the same
//!    user on this machine can read it (it could also read the history key); the flag is honoured by the whisper.cpp
//!    server, which was not run here: a probe after start warns if the bare `/health` still answers;
//!  - it starts with an empty working directory of its own (ggml loads `ggml-*.dll` from the working directory: never a
//!    user or download folder), `--public` pointing at another empty directory, without `--convert` (no ffmpeg: Buriti sends
//!    16 kHz mono WAV), `--tmp-dir` or `--vad`, with GGML_BACKEND_PATH, WHISPER_ARG_DEVICE and WHISPER_COMMON_MINIAUDIO_SKIP
//!    removed from its environment; Buriti never calls `/load`;
//!  - it is stopped when idle (like the chat model, D85/D117) and when Buriti ends (`child_guard`).
//!
//! Only the multilingual models of `models.rs` are offered. Timestamps are the real ones of the segments (no 30 s blocks).
//!
//! BUILT-IN ENGINE (ROADMAP item 34): the setting `whisper_engine` (`auto`, `native`, `server`) chooses who runs the model. `native`
//! runs it inside Buriti (`native::whisper`, the same ggml `.bin` files and checks): no package, no child process, no port. `auto`
//! (the default) uses the built-in engine whenever the model file loads and the whisper-server only as the fallback when the user
//! already has it installed. `server` is the old behaviour. The
//! built-in engine is cut out in `native.rs`; its loop and rules are in `native::whisper`.

pub mod cohere;
pub mod models;
pub mod native;
pub mod qwen_asr;
pub mod tinyasr;

use std::{
    ffi::OsString,
    process::Stdio,
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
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
#[derive(Debug, Clone, Default)]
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
    /// text that conditions the start of the transcription (the OpenAI `prompt` field)
    pub prompt: Option<String>,
    /// translate into English instead of transcribing
    pub translate: bool,
    /// beam width; 0 or 1 = greedy
    pub beam_size: usize,
    /// skip the silent parts first (`crate::vad`); the built-in engine only
    pub vad: bool,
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
    /// why the text is empty (voice detection found no speech)
    pub note: Option<&'static str>,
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

/// The secret route prefix of one run: `/` and 32 random hex digits (128 bits). Never logged, never in an error text, never shown.
pub fn secret_prefix() -> String {
    if plant_port(3) {
        return "/whisper".to_string(); // planted defect: a guessable prefix
    }
    format!("/{}", random_hex(16))
}

/// Planted defects of the port hardening (tests only; always false in the program): 1 = no prefix is used, 2 = the network error
/// keeps the URL (and so the secret), 3 = the prefix is a fixed word.
#[cfg(test)]
pub(crate) fn plant_port(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A24_WHISPERPORT").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant_port(_n: u32) -> bool {
    false
}

/// The text of a network error WITHOUT the URL (the URL carries the secret prefix).
fn net_text(e: &reqwest::Error) -> String {
    if plant_port(2) {
        return e.to_string();
    }
    // the URL carries the secret prefix: write the error without it (`without_url` consumes the error, and this one is borrowed)
    let text = e.to_string();
    match e.url() {
        Some(u) => text.replace(u.as_str(), "<url>"),
        None => text,
    }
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
    let extra = !crate::native::whisper::tokens::plant26(15);
    if let Some(p) = job.prompt.as_ref().filter(|_| extra) {
        f.push(("prompt", p.clone()));
    }
    if job.translate && extra {
        f.push(("translate", "true".to_string()));
    }
    if job.beam_size > 1 && extra {
        f.push(("beam_size", job.beam_size.to_string()));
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
        return Ok(Transcript { text: top.ok_or_else(|| bad_reply("no `text`"))?, language: None, segments: vec![], words: vec![], note: None });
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
    Ok(Transcript { text, language, segments, words, note: None })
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
    /// the model loaded in the built-in engine (`None` = not loaded); released with the server by `stop` and the idle watcher
    native: StdMutex<Option<NativeSlot>>,
    /// one built-in transcription at a time (the model's threads are the machine's threads)
    native_turn: Mutex<()>,
    loader: StdMutex<native::Loader>,
}

struct NativeSlot {
    model_id: String,
    backend: Arc<dyn native::SpeechBackend>,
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
    matches!(crate::errcode::code_of(e).as_deref(), Some("err_whisper_unsupported" | "err_whisper_not_installed" | "err_whisper_no_model" | "err_whisper_model_missing" | "err_whisper_native_load" | "err_cohere_missing" | "err_cohere_load" | "err_cohere_align" | "err_qasr_missing" | "err_qasr_load" | "err_tasr_missing" | "err_tasr_load"))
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
            native: StdMutex::new(None),
            native_turn: Mutex::new(()),
            loader: StdMutex::new(native::real_loader()),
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
            let id = if s.transcribe_engine == "whisper" { &s.whisper_model } else { &s.transcribe_engine };
            let _work = crate::health::begin_wait("transcription", "other", id, s.threads).await; // the mark of the flight recorder
            self.transcribe_job(s, job).await
        };
        if limit == Some(Duration::ZERO) {
            self.stop_if_idle().await;
        }
        r
    }

    /// Chooses the engine (`whisper_engine`, see the module comment) and runs the job on it.
    async fn transcribe_job(self: &Arc<Self>, s: &Settings, job: Job) -> Result<Transcript, String> {
        if s.transcribe_engine == cohere::ENGINE {
            return self.transcribe_cohere(s, job).await;
        }
        if let Some(m) = qwen_asr::find(&s.transcribe_engine) {
            return self.transcribe_qwen(m, s, job).await;
        }
        if s.transcribe_engine == tinyasr::ENGINE {
            return self.transcribe_tinyasr(s, job).await;
        }
        let mode = native::clean_mode(&s.whisper_engine);
        if mode == "server" {
            return self.transcribe_server(s, job).await;
        }
        // the same errors as before for "no model" and "model not downloaded", whichever engine runs
        let (model, path) = self.resolve_model(s)?;
        let server_ready = self.server_ready();
        if native::choose_engine(&mode, true, server_ready) == native::Pick::Server {
            return self.transcribe_server(s, job).await;
        }
        match self.native_backend(model.id, &path).await {
            Ok(backend) => self.transcribe_native(backend, job, s.threads).await,
            Err(e) if native::choose_engine(&mode, false, server_ready) == native::Pick::Server => {
                eprintln!("[whisper] built-in engine unavailable ({}); using the installed whisper-server{}", crate::errcode::english(&e), if job.vad { " (it does not skip the silent parts)" } else { "" });
                self.transcribe_server(s, job).await
            }
            Err(e) => Err(e),
        }
    }

    /// A whisper-server is running or its package is installed (the user already has it).
    fn server_ready(&self) -> bool {
        self.run.try_lock().map(|g| g.is_some()).unwrap_or(true) || self.paths.whisper_binary().is_file()
    }

    /// The model in the built-in engine: the loaded one if it is this model, else the file is opened (on a blocking thread: it
    /// reads a few hundred MB) and kept until `stop` or the idle watcher releases it.
    async fn native_backend(self: &Arc<Self>, id: &str, path: &std::path::Path) -> Result<Arc<dyn native::SpeechBackend>, String> {
        if let Some(slot) = self.native.lock().unwrap_or_else(|e| e.into_inner()).as_ref() {
            if slot.model_id == id {
                return Ok(slot.backend.clone());
            }
        }
        let loader = self.loader.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let p = path.to_path_buf();
        let started = Instant::now();
        let backend = tokio::task::spawn_blocking(move || loader(&p)).await.map_err(|_| native::failed_error("the model loader stopped unexpectedly"))?.map_err(|e| if id == cohere::ID { cohere::load_error(&e) } else if id == tinyasr::ID { tinyasr::load_error(&e) } else if qwen_asr::find(id).is_some() { qwen_asr::load_error(&e) } else { native::load_error(&e) })?;
        eprintln!("[whisper] built-in engine ready (model {id}, {} s to load)", started.elapsed().as_secs());
        *self.native.lock().unwrap_or_else(|e| e.into_inner()) = Some(NativeSlot { model_id: id.to_string(), backend: backend.clone() });
        self.start_watcher();
        Ok(backend)
    }

    /// One transcription in the built-in engine: the WAV is read with the strict reader every engine uses (16 kHz mono 16-bit,
    /// 0.1 s to 5 min), the work runs on a blocking thread, and it stops when this future is dropped (the client went away).
    async fn transcribe_native(self: &Arc<Self>, backend: Arc<dyn native::SpeechBackend>, job: Job, threads: u32) -> Result<Transcript, String> {
        let samples = crate::audio::parse_wav(&job.wav)?;
        let flag = Arc::new(AtomicBool::new(false));
        let _stop_on_drop = native::CancelOnDrop(flag.clone());
        let _turn = self.native_turn.lock().await;
        let opt = native::options_for(&job);
        let vad_file = (job.vad || crate::vad::plant_vad(30)).then(|| self.paths.whisper_models_dir().join(crate::vad::MODEL.file));
        let seen = flag.clone();
        let done = tokio::task::spawn_blocking(move || {
            let cancel = move || seen.load(Ordering::SeqCst);
            let run = || crate::vad::transcribe_with(&samples, vad_file.as_deref(), &cancel, &|s: &[f32]| backend.transcribe(s, &opt, &cancel));
            // the `threads` setting (0 = automatic: the shared pool)
            let n = if crate::native::whisper::tokens::plant26(14) { 0 } else { threads as usize };
            match (n > 0).then(|| rayon::ThreadPoolBuilder::new().num_threads(n).build()) {
                Some(Ok(pool)) => pool.install(run),
                _ => run(),
            }
        })
        .await;
        match done {
            Ok(Ok((t, no_speech))) => {
                let mut t = native::to_transcript(t);
                t.note = (no_speech && !crate::vad::plant_vad(31)).then_some(crate::vad::NO_SPEECH_NOTE);
                Ok(t)
            }
            Ok(Err(e)) => Err(e),
            Err(_) => Err(native::failed_error("the transcription thread stopped unexpectedly")),
        }
    }

    async fn transcribe_server(self: &Arc<Self>, s: &Settings, job: Job) -> Result<Transcript, String> {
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
                let why = net_text(&e);
                return Err(coded("err_whisper_net", &[&why], format!("whisper-server did not answer: {why}")));
            }
        };
        let status = resp.status();
        let bytes = resp.bytes().await.map_err(|e| bad_reply(net_text(&e)))?;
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
        // every route of the child lives under this secret (`--request-path`); only Buriti knows it
        let prefix = if plant_port(1) { String::new() } else { secret_prefix() };
        let mut cmd = Command::new(&bin);
        std::fs::create_dir_all(self.paths.whisper_public_dir()).map_err(|e| e.to_string())?;
        cmd.args(server_args(model_path, port, &prefix, threads, &self.paths.whisper_public_dir())).current_dir(&work).stdin(Stdio::null()).stdout(Stdio::from(log)).stderr(Stdio::from(log_err)).kill_on_drop(true);
        crate::hardening::scrub_secrets_tokio(&mut cmd);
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
        // the flag must really hide the routes: the bare path has to be refused (never print the prefix)
        if !prefix.is_empty() && matches!(self.probe.get(format!("http://127.0.0.1:{port}/health")).send().await, Ok(r) if r.status().is_success()) {
            eprintln!("[whisper] WARNING: this whisper-server answers without the secret route prefix; its port is open to any local page");
        }
        eprintln!("[whisper] server ready (model {}, {} s to load)", model.id, started.elapsed().as_secs());
        Ok(Running { child: Some(child), port, prefix, model_id: model.id.to_string(), threads })
    }

    /// Stops the server and releases the built-in model (the next request starts / loads again).
    pub async fn stop(&self) {
        self.native.lock().unwrap_or_else(|e| e.into_inner()).take();
        let taken = self.run.lock().await.take();
        if let Some(mut r) = taken {
            if let Some(mut c) = r.child.take() {
                let _ = c.kill().await;
            }
        }
    }

    /// Is a server process alive, or a model loaded in the built-in engine? (does not wait for a request in progress to start one)
    pub fn is_running(&self) -> bool {
        self.run.try_lock().map(|g| g.is_some()).unwrap_or(true) || self.native_loaded()
    }

    /// Is a model loaded in the built-in engine now?
    pub fn native_loaded(&self) -> bool {
        self.native.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }

    /// One step of the idle watcher: stops the server when no request is running and the limit has passed.
    pub async fn stop_if_idle(&self) -> bool {
        let Some(limit) = *self.limit.lock().unwrap_or_else(|e| e.into_inner()) else { return false };
        if self.busy.load(Ordering::SeqCst) > 0 || self.last_use.lock().unwrap_or_else(|e| e.into_inner()).elapsed() < limit || !self.is_running() {
            return false;
        }
        self.stop().await;
        eprintln!("[whisper] engine stopped after {} s without requests; it starts again on the next one", limit.as_secs());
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
    pub fn set_loader_for_test(&self, l: native::Loader) {
        *self.loader.lock().unwrap() = l;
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
#[cfg(test)]
pub(crate) mod native_tests;
