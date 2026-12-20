//! D122: the Whisper engine without the real whisper-server. A fake server written here (axum, canned answers) stands in
//! for the HTTP side; a stand-in child program (compiled from source in this file with `rustc`) stands in for the process
//! side. Nothing downloaded is ever run.

use super::*;
use crate::transcribe::{boundary, parse_multipart};
use axum::{body::Bytes, extract::State, http::HeaderMap, http::Uri, response::IntoResponse, Router};

/// What the fake server saw in one request.
#[derive(Debug, Clone)]
pub(crate) struct Seen {
    pub path: String,
    pub content_type: String,
    /// (field name, bytes)
    pub parts: Vec<(String, Vec<u8>)>,
}

impl Seen {
    pub fn field(&self, name: &str) -> Option<String> {
        self.parts.iter().find(|p| p.0 == name).map(|p| String::from_utf8_lossy(&p.1).into_owned())
    }
}

/// What whisper-server answers with token timestamps: its `words` are tokens (a token without a leading space continues the word).
const VERBOSE_WORDS: &str = r#"{"task":"transcribe","language":"english","duration":6.5,"text":" Hello there. General Kenobi.","segments":[
  {"id":0,"start":0.0,"end":2.5,"text":" Hello there.","words":[{"word":" Hello","start":0.0,"end":1.0},{"word":" there","start":1.0,"end":2.4},{"word":".","start":2.4,"end":2.5}]},
  {"id":1,"start":2.5,"end":6.5,"text":" General Kenobi.","words":[{"word":" General","start":2.5,"end":3.5},{"word":" Ken","start":3.5,"end":4.0},{"word":"obi","start":4.0,"end":5.0},{"word":".","start":5.0,"end":5.2},{"word":" [","start":5.2,"end":5.3},{"word":"BLANK","start":5.3,"end":5.4},{"word":"_","start":5.4,"end":5.5},{"word":"AUDIO","start":5.5,"end":5.6},{"word":"]","start":5.6,"end":6.5},{"word":" bad","start":-1.0,"end":6.6}]}]}"#;

const VERBOSE: &str = r#"{"task":"transcribe","language":"english","duration":6.5,"text":" Hello there. General Kenobi.","segments":[
  {"id":0,"start":0.0,"end":2.5,"text":" Hello there."},
  {"id":1,"start":2.5,"end":6.5,"text":" General Kenobi."}]}"#;

async fn fake_handler(State(seen): State<Arc<StdMutex<Vec<Seen>>>>, uri: Uri, headers: HeaderMap, body: Bytes) -> axum::response::Response {
    let content_type = headers.get("content-type").and_then(|h| h.to_str().ok()).unwrap_or("").to_string();
    let parts = boundary(&content_type).and_then(|b| parse_multipart(&body, &b).ok()).map(|p| p.into_iter().map(|p| (p.name, p.data.to_vec())).collect()).unwrap_or_default();
    let s = Seen { path: uri.path().to_string(), content_type, parts };
    let (format, lang) = (s.field("response_format").unwrap_or_default(), s.field("language").unwrap_or_default());
    let token_ts = s.field("token_timestamps").as_deref() == Some("true");
    seen.lock().unwrap().push(s);
    if uri.path().ends_with("/health") {
        return (axum::http::StatusCode::OK, r#"{"status":"ok"}"#).into_response();
    }
    match (lang.as_str(), format.as_str()) {
        ("ee", _) => (axum::http::StatusCode::BAD_REQUEST, r#"{"error":"failed to read audio data"}"#).into_response(),
        ("xx", _) => (axum::http::StatusCode::INTERNAL_SERVER_ERROR, "boom: model exploded").into_response(),
        ("yy", _) => (axum::http::StatusCode::OK, r#"{"error":"failed to process audio"}"#).into_response(),
        ("zz", _) => (axum::http::StatusCode::OK, "not json at all").into_response(),
        (_, "verbose_json") if token_ts => ([("content-type", "application/json")], VERBOSE_WORDS).into_response(),
        (_, "verbose_json") => ([("content-type", "application/json")], VERBOSE).into_response(),
        (_, "json") => ([("content-type", "application/json")], r#"{"text":" Hello there. General Kenobi.\n"}"#).into_response(),
        _ => (axum::http::StatusCode::BAD_REQUEST, "unexpected response_format").into_response(),
    }
}

/// Starts the fake whisper-server; returns its port and everything it saw.
pub(crate) async fn fake_whisper() -> (u16, Arc<StdMutex<Vec<Seen>>>) {
    let seen = Arc::new(StdMutex::new(Vec::new()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let app = Router::new().fallback(fake_handler).with_state(seen.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, seen)
}

fn temp_home(tag: &str) -> Paths {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-whisper-{tag}-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") }
}

fn with_models(paths: &Paths, ids: &[&str]) {
    std::fs::create_dir_all(paths.whisper_models_dir()).unwrap();
    for id in ids {
        std::fs::write(paths.whisper_models_dir().join(models::find(id).unwrap().file), b"model").unwrap();
    }
}

fn settings(model: &str) -> Settings {
    Settings { transcribe_engine: "whisper".into(), whisper_model: model.into(), ..Settings::default() }
}

fn job(timed: bool, language: Option<&str>) -> Job {
    // bytes that look like a multipart boundary and a CRLF inside the file must survive
    let mut wav = b"RIFF....WAVE".to_vec();
    wav.extend_from_slice(b"\r\n--buriti-0000\r\n\r\n\x00\xff");
    Job { wav, language: language.map(str::to_string), temperature: 0.25, timed, words: false, ..Default::default() }
}

// ---------------------------------------------------------------- pure pieces

#[test]
fn the_server_is_started_with_the_safe_arguments_only() {
    let model = std::path::Path::new("/m/ggml-tiny.bin");
    let public = std::path::Path::new("/h/whisper-public");
    let a: Vec<String> = server_args(model, 5151, "", 3, public).iter().map(|s| s.to_string_lossy().into_owned()).collect();
    assert_eq!(a, ["-m", "/m/ggml-tiny.bin", "--host", "127.0.0.1", "--port", "5151", "-l", "auto", "-t", "3", "-nlp", "--public", "/h/whisper-public"]);
    // automatic threads: no -t at all
    assert!(!server_args(model, 1, "", 0, public).iter().any(|s| s == "-t"));
    for bad in ["--convert", "--tmp-dir", "--vad", "--request-path", "--inference-path", "/load", "0.0.0.0"] {
        assert!(!a.iter().any(|x| x.contains(bad)), "{bad}");
    }
    // a prefix, when one is given, goes with its flag
    assert!(server_args(model, 1, "/abc", 0, public).windows(2).any(|w| w[0] == "--request-path" && w[1] == "/abc"));
    assert_eq!(CLEARED_ENV, ["GGML_BACKEND_PATH", "WHISPER_ARG_DEVICE", "WHISPER_COMMON_MINIAUDIO_SKIP"]);
}

#[test]
fn a_missing_runtime_and_the_request_timeout_are_recognised() {
    assert!(exit_means_missing_runtime(Some(0xC000_0135u32 as i32)) && exit_means_missing_runtime(Some(-1073741515)));
    assert!(exit_means_missing_runtime(Some(0xC000_007Bu32 as i32)));
    assert!(!exit_means_missing_runtime(Some(3)) && !exit_means_missing_runtime(Some(1)) && !exit_means_missing_runtime(None));
    assert_eq!(request_timeout(0), Duration::from_secs(120));
    assert_eq!(request_timeout(32_000 * 60), Duration::from_secs(300));
    assert_eq!(request_timeout(usize::MAX / 2), Duration::from_secs(1800), "never unbounded")
}

#[test]
fn this_system_has_a_package_only_where_the_release_has_one() {
    assert_eq!(asset_name("windows", "x86_64"), Some("whisper-bin-x64.zip"));
    assert_eq!(asset_name("linux", "x86_64"), Some("whisper-bin-ubuntu-x64.tar.gz"));
    assert_eq!(asset_name("linux", "aarch64"), Some("whisper-bin-ubuntu-arm64.tar.gz"));
    for (os, arch) in [("macos", "aarch64"), ("macos", "x86_64"), ("windows", "aarch64"), ("freebsd", "x86_64")] {
        assert_eq!(asset_name(os, arch), None, "{os}/{arch}");
    }
}

#[test]
fn idle_limit_follows_the_setting() {
    assert_eq!(idle_limit("never"), None);
    assert_eq!(idle_limit("5"), Some(Duration::from_secs(300)));
    assert_eq!(idle_limit("auto"), Some(Duration::from_secs(AUTO_IDLE_MINUTES * 60)));
    assert_eq!(idle_limit("0"), Some(Duration::from_secs(AUTO_IDLE_MINUTES * 60)));
}

#[test]
fn the_multipart_body_carries_the_wav_byte_for_byte() {
    let j = job(false, Some("pt"));
    let fields = job_fields(&j);
    let refs: Vec<(&str, &str)> = fields.iter().map(|(k, v)| (*k, v.as_str())).collect();
    let body = build_multipart("buriti-abc", &refs, &j.wav);
    let parts = parse_multipart(&body, "buriti-abc").unwrap();
    assert_eq!(parts[0].name, "file");
    assert_eq!(parts[0].data, &j.wav[..]);
    let get = |n: &str| parts.iter().find(|p| p.name == n).map(|p| String::from_utf8_lossy(p.data).into_owned());
    assert_eq!(get("response_format").as_deref(), Some("json"));
    assert_eq!(get("language").as_deref(), Some("pt"));
    assert_eq!(get("temperature").as_deref(), Some("0.25"));
    assert_eq!((get("max_len").as_deref(), get("no_timestamps").as_deref()), (Some("100000"), Some("false")));
    // no language: the server must be told to detect it (its own default is English)
    let auto = job_fields(&job(true, None));
    assert!(auto.contains(&("language", "auto".to_string())));
    assert!(auto.contains(&("response_format", "verbose_json".to_string())));
    // no fields that would make the server run other programs or touch other files
    let names: Vec<&str> = auto.iter().map(|f| f.0).collect();
    assert!(!names.contains(&"convert") && !names.contains(&"model"), "{names:?}");
}

#[test]
fn word_times_merge_the_tokens_of_the_server_into_words() {
    let t = map_response(true, VERBOSE_WORDS.as_bytes()).unwrap();
    let w: Vec<(f64, f64, &str)> = t.words.iter().map(|w| (w.0, w.1, w.2.as_str())).collect();
    // "Ken"+"obi"+"." is one word ending at the last token; the silence tag and the entry without a valid time are dropped
    assert_eq!(w, vec![(0.0, 1.0, "Hello"), (1.0, 2.5, "there."), (2.5, 3.5, "General"), (3.5, 5.2, "Kenobi.")]);
    assert!(map_response(true, VERBOSE.as_bytes()).unwrap().words.is_empty(), "no `words` from the server: none invented");
    assert!(job_fields(&Job { words: true, ..job(true, None) }).contains(&("token_timestamps", "true".to_string())));
    assert!(!job_fields(&job(true, None)).iter().any(|f| f.0 == "token_timestamps"));
}

#[test]
fn answers_are_mapped_with_real_times_and_bad_ones_are_errors() {
    let t = map_response(false, br#"{"text":" hello\n"}"#).unwrap();
    assert_eq!((t.text.as_str(), t.segments.len()), ("hello", 0));
    let t = map_response(true, VERBOSE.as_bytes()).unwrap();
    assert_eq!(t.segments, vec![(0.0, 2.5, "Hello there.".to_string()), (2.5, 6.5, "General Kenobi.".to_string())]);
    assert_eq!((t.text.as_str(), t.language.as_deref()), ("Hello there. General Kenobi.", Some("english")));
    // an empty segment is dropped, the text falls back to the segments when the server sent none
    let t = map_response(true, br#"{"segments":[{"start":0,"end":1,"text":"  "},{"start":1,"end":2,"text":" a"},{"start":2,"end":3,"text":"b "}]}"#).unwrap();
    assert_eq!((t.text.as_str(), t.segments.len()), ("a b", 2));
    // the marker Whisper writes for silence is not text: it is removed, and a segment that only had it disappears
    let t = map_response(false, br#"{"text":" [BLANK_AUDIO]\n"}"#).unwrap();
    assert_eq!(t.text, "", "a silent clip gives an empty text");
    let t = map_response(true, br#"{"text":" Hi.\n [BLANK_AUDIO]\n there","segments":[{"start":0,"end":1,"text":" Hi."},{"start":1,"end":2,"text":" [BLANK_AUDIO]"},{"start":2,"end":3,"text":" there [BLANK_AUDIO]"}]}"#).unwrap();
    assert_eq!(t.segments, vec![(0.0, 1.0, "Hi.".to_string()), (2.0, 3.0, "there".to_string())]);
    assert_eq!(t.text, "Hi.\nthere");
    // only that exact marker is touched
    let t = map_response(false, br#"{"text":"[MUSIC] [blank_audio] ok"}"#).unwrap();
    assert_eq!(t.text, "[MUSIC] [blank_audio] ok");
    let code = |r: Result<Transcript, String>| crate::errcode::code_of(&r.unwrap_err()).unwrap_or_default();
    assert_eq!(code(map_response(false, b"nope")), "err_whisper_reply");
    assert_eq!(code(map_response(false, br#"{"nothing":1}"#)), "err_whisper_reply");
    assert_eq!(code(map_response(false, br#"{"error":"bad audio"}"#)), "err_whisper_failed");
    assert_eq!(code(map_response(true, br#"{"text":"x"}"#)), "err_whisper_reply", "timed answer without segments");
    for bad in [
        r#"{"segments":[{"start":0,"end":1}]}"#,                                                  // no text
        r#"{"segments":[{"start":0,"text":"a"}]}"#,                                               // no end
        r#"{"segments":[{"start":-1,"end":1,"text":"a"}]}"#,                                      // negative
        r#"{"segments":[{"start":2,"end":1,"text":"a"}]}"#,                                       // ends before it starts
        r#"{"segments":[{"start":0,"end":3,"text":"a"},{"start":1,"end":4,"text":"b"}]}"#,        // overlap backwards
    ] {
        assert_eq!(code(map_response(true, bad.as_bytes())), "err_whisper_reply", "{bad}");
    }
}

#[test]
fn the_model_comes_from_the_choice_or_the_first_installed() {
    let paths = temp_home("model");
    let w = Whisper::new(paths.clone());
    let code = |r: Result<_, String>| crate::errcode::code_of(&r.err().unwrap()).unwrap_or_default();
    assert_eq!(code(w.resolve_model(&settings(""))), "err_whisper_no_model");
    with_models(&paths, &["base", "medium"]);
    assert_eq!(w.resolve_model(&settings("")).unwrap().0.id, "base", "table order, not directory order");
    assert_eq!(w.resolve_model(&settings("medium")).unwrap().0.id, "medium");
    assert_eq!(code(w.resolve_model(&settings("small"))), "err_whisper_model_missing", "a chosen model that is not there is an error, not a silent swap");
    assert_eq!(code(w.resolve_model(&settings("huge"))), "err_whisper_bad_model");
    assert!(is_setup_error(&w.resolve_model(&settings("small")).err().unwrap()));
    assert!(!is_setup_error(&coded("err_whisper_http", &["500", "x"], "x")));
    let _ = std::fs::remove_dir_all(&paths.home);
}

// ------------------------------------------------------------- HTTP, fake server

#[tokio::test]
async fn a_job_reaches_the_server_and_the_answer_comes_back_mapped() {
    let (port, seen) = fake_whisper().await;
    let paths = temp_home("http");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    w.attach_for_test(port, "/pfx", "tiny", 0).await;
    let s = settings("tiny");

    let t = w.transcribe(&s, job(false, Some("pt"))).await.unwrap();
    assert_eq!(t.text, "Hello there. General Kenobi.");
    let t = w.transcribe(&s, job(true, None)).await.unwrap();
    assert_eq!(t.segments.len(), 2);
    assert_eq!(t.segments[1], (2.5, 6.5, "General Kenobi.".to_string()), "the real times of the server, not 30 s blocks");

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|r| r.path == "/pfx/inference"), "{:?}", seen.iter().map(|r| &r.path).collect::<Vec<_>>());
    assert!(seen.iter().all(|r| r.content_type.starts_with("multipart/form-data; boundary=buriti-")));
    assert!(seen.iter().all(|r| !r.path.contains("load")), "/load is never called");
    assert_eq!((seen[0].field("response_format").as_deref(), seen[0].field("language").as_deref()), (Some("json"), Some("pt")));
    assert_eq!((seen[1].field("response_format").as_deref(), seen[1].field("language").as_deref()), (Some("verbose_json"), Some("auto")));
    assert_eq!(seen[0].field("temperature").as_deref(), Some("0.25"));
    assert_eq!(seen[0].parts[0].1, job(false, None).wav, "the file part is the WAV, untouched");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn a_failing_server_is_an_error_with_a_code_and_a_dead_one_is_dropped() {
    let (port, _seen) = fake_whisper().await;
    let paths = temp_home("err");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    w.attach_for_test(port, "/p", "tiny", 0).await;
    let s = settings("tiny");
    let code = |e: String| crate::errcode::code_of(&e).unwrap_or_default();
    let e = w.transcribe(&s, job(false, Some("xx"))).await.unwrap_err();
    assert_eq!(code(e.clone()), "err_whisper_http");
    assert!(english(&e).contains("500") && english(&e).contains("boom"), "{e}");
    let e = w.transcribe(&s, job(false, Some("ee"))).await.unwrap_err();
    assert!(code(e.clone()) == "err_whisper_http" && english(&e).contains("400: failed to read audio data"), "{e}");
    assert_eq!(code(w.transcribe(&s, job(false, Some("yy"))).await.unwrap_err()), "err_whisper_failed");
    assert_eq!(code(w.transcribe(&s, job(false, Some("zz"))).await.unwrap_err()), "err_whisper_reply");
    // a port nobody listens on: a network error, and the dead server is forgotten
    let closed = ephemeral_port().unwrap();
    w.attach_for_test(closed, "/p", "tiny", 0).await;
    assert_eq!(code(w.transcribe(&s, job(false, None)).await.unwrap_err()), "err_whisper_net");
    assert!(!w.is_running(), "after a network failure the next request starts a new server");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn nothing_is_started_without_the_package_or_a_model() {
    let paths = temp_home("setup");
    let w = Whisper::new(paths.clone());
    let code = |e: String| crate::errcode::code_of(&e).unwrap_or_default();
    assert_eq!(code(w.transcribe(&settings(""), job(false, None)).await.unwrap_err()), "err_whisper_no_model");
    with_models(&paths, &["tiny"]);
    // this test is about the server path: the built-in engine would say the file ("model") is not a Whisper model
    let e = w.transcribe(&Settings { whisper_engine: "server".into(), ..settings("tiny") }, job(false, None)).await.unwrap_err();
    assert_eq!(code(e.clone()), "err_whisper_not_installed");
    assert!(is_setup_error(&e));
    assert!(!w.is_running());
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn idle_stop_respects_busy_never_and_the_clock() {
    let (port, _s) = fake_whisper().await;
    let paths = temp_home("idle");
    let w = Whisper::new(paths.clone());
    w.attach_for_test(port, "/p", "tiny", 0).await;
    w.set_limit_for_test(Some(Duration::from_secs(60)));
    assert!(!w.stop_if_idle().await, "used a moment ago");
    w.set_last_use_for_test(Instant::now() - Duration::from_secs(120));
    w.set_limit_for_test(None);
    assert!(!w.stop_if_idle().await, "never");
    w.set_limit_for_test(Some(Duration::from_secs(60)));
    w.busy.fetch_add(1, Ordering::SeqCst);
    assert!(!w.stop_if_idle().await, "a request is running");
    w.busy.fetch_sub(1, Ordering::SeqCst);
    assert!(w.is_running());
    assert!(w.stop_if_idle().await);
    assert!(!w.is_running());
    assert!(!w.stop_if_idle().await, "nothing left to stop");
    let _ = std::fs::remove_dir_all(&paths.home);
}

// --------------------------------------------------- the process, with a stand-in child

/// A stand-in for whisper-server written for this test: records what it was started with, then answers `/health` and
/// `/inference` on the port it was given. It is compiled from this text; nothing downloaded is involved.
const STUB: &str = r#"
use std::io::{Read, Write};
use std::net::TcpListener;
fn main() {
    let args: Vec<String> = std::env::args().collect();
    let get = |k: &str| args.iter().position(|a| a == k).map(|i| args[i + 1].clone());
    let port: u16 = get("--port").unwrap().parse().unwrap();
    let prefix = get("--request-path").unwrap_or_default();
    std::fs::write("args.txt", args[1..].join("\n")).unwrap();
    std::fs::write("pid.txt", std::process::id().to_string()).unwrap();
    std::fs::write("env.txt", format!("{:?}", std::env::var("GGML_BACKEND_PATH").ok())).unwrap();
    std::fs::write("cwd.txt", std::env::current_dir().unwrap().display().to_string()).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(400));
    let l = TcpListener::bind(("127.0.0.1", port)).unwrap();
    for s in l.incoming() {
        let mut s = match s { Ok(s) => s, Err(_) => continue };
        let mut buf: Vec<u8> = Vec::new();
        let mut chunk = [0u8; 8192];
        loop {
            let n = s.read(&mut chunk).unwrap_or(0);
            if n == 0 { break; }
            buf.extend_from_slice(&chunk[..n]);
            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                let head = String::from_utf8_lossy(&buf[..p]).to_lowercase();
                let len = head.lines().find_map(|l| l.strip_prefix("content-length:").map(|v| v.trim().parse::<usize>().unwrap_or(0))).unwrap_or(0);
                if buf.len() >= p + 4 + len { break; }
            }
        }
        let head = String::from_utf8_lossy(&buf).to_string();
        let first = head.lines().next().unwrap_or("").to_string();
        let (status, body) = if first.starts_with(&format!("GET {}/health ", prefix)) {
            ("200 OK", "{\"status\":\"ok\"}")
        } else if first.starts_with(&format!("POST {}/inference ", prefix)) {
            ("200 OK", "{\"text\":\" stub says hi\"}")
        } else { ("404 Not Found", "{}") };
        let _ = write!(s, "HTTP/1.1 {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}", status, body.len(), body);
    }
}
"#;

const EXITS: &str = "fn main() { std::process::exit(3); }";

fn compile(src: &str, out: &std::path::Path) {
    let dir = out.parent().unwrap();
    std::fs::create_dir_all(dir).unwrap();
    let rs = dir.join("stand_in.rs");
    std::fs::write(&rs, src).unwrap();
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let r = std::process::Command::new(rustc).arg("--edition=2021").arg(&rs).arg("-o").arg(out).output().expect("rustc must be on PATH for this test");
    assert!(r.status.success(), "stand-in did not compile: {}", String::from_utf8_lossy(&r.stderr));
    let _ = std::fs::remove_file(rs);
}

fn stand_in_path(paths: &Paths) -> std::path::PathBuf {
    paths.whisper_engine_dir().join(if cfg!(windows) { "whisper-server.exe" } else { "whisper-server" })
}

async fn refuses(port: u16) -> bool {
    for _ in 0..40 {
        if tokio::net::TcpStream::connect(("127.0.0.1", port)).await.is_err() {
            return true;
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    false
}

fn read(paths: &Paths, f: &str) -> String {
    std::fs::read_to_string(paths.whisper_work_dir().join(f)).unwrap_or_else(|e| panic!("{f}: {e}"))
}

#[tokio::test]
async fn the_server_process_is_started_reused_restarted_and_stopped() {
    let paths = temp_home("proc");
    compile(STUB, &stand_in_path(&paths));
    with_models(&paths, &["tiny", "base"]);
    let w = Whisper::new(paths.clone());
    let s = Settings { threads: 3, ..settings("tiny") };
    std::env::set_var("GGML_BACKEND_PATH", "C:/somewhere/else");

    // started on demand, and the answer comes through the real HTTP path of the stand-in
    assert!(!w.is_running());
    let t = tokio::time::timeout(Duration::from_secs(60), w.transcribe(&s, job(false, Some("en")))).await.expect("start timeout").unwrap();
    assert_eq!(t.text, "stub says hi");
    assert!(w.is_running());

    let args: Vec<String> = read(&paths, "args.txt").lines().map(str::to_string).collect();
    assert_eq!(&args[2..4], ["--host", "127.0.0.1"]);
    assert!(args.windows(2).any(|w| w == ["-l", "auto"]) && args.contains(&"-nlp".to_string()));
    let pub_dir = &args[args.iter().position(|a| a == "--public").unwrap() + 1];
    assert!(std::path::Path::new(pub_dir).is_dir() && std::fs::read_dir(pub_dir).unwrap().count() == 0, "--public is an empty directory: {pub_dir}");
    assert_ne!(std::path::Path::new(pub_dir), paths.whisper_work_dir());
    let port: u16 = args[args.iter().position(|a| a == "--port").unwrap() + 1].parse().unwrap();
    assert!(port >= 1024 && ![8421, 8431, 8441, 8442, 8451, 8081].contains(&port), "{port}");
    assert!(args.iter().any(|a| a.ends_with("ggml-tiny.bin")) && args.windows(2).any(|p| p[0] == "-t" && p[1] == "3"), "{args:?}");
    assert!(!args.iter().any(|a| a.contains("convert") || a.contains("tmp-dir") || a.contains("vad")), "{args:?}");
    assert_eq!(read(&paths, "env.txt"), "None", "GGML_BACKEND_PATH must not reach the child");
    std::env::remove_var("GGML_BACKEND_PATH");
    // the working directory is the empty directory of its own
    assert!(read(&paths, "cwd.txt").ends_with("whisper-work"));
    let pid1 = read(&paths, "pid.txt");

    // the same server serves the next request
    w.transcribe(&s, job(false, None)).await.unwrap();
    assert_eq!(read(&paths, "pid.txt"), pid1, "no restart for the same model and threads");

    // a different model restarts it and the old process is gone
    let s2 = Settings { threads: 3, ..settings("base") };
    w.transcribe(&s2, job(false, None)).await.unwrap();
    assert_ne!(read(&paths, "pid.txt"), pid1);
    assert!(read(&paths, "args.txt").contains("ggml-base-q5_1.bin"));
    assert!(refuses(port).await, "the first server must be dead");

    // stop: the process is gone, and a later request starts a new one
    let port2: u16 = {
        let a = read(&paths, "args.txt");
        let l: Vec<&str> = a.lines().collect();
        l[l.iter().position(|x| *x == "--port").unwrap() + 1].parse().unwrap()
    };
    w.stop().await;
    assert!(!w.is_running());
    assert!(refuses(port2).await, "stop must end the process");
    w.transcribe(&s2, job(false, None)).await.unwrap();
    assert!(w.is_running());

    // idle: stopped by the watcher step, process gone
    w.set_last_use_for_test(Instant::now() - Duration::from_secs(3600));
    w.set_limit_for_test(Some(Duration::from_secs(1)));
    assert!(w.stop_if_idle().await);
    w.stop().await;
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn a_server_that_exits_while_loading_is_reported_with_its_code() {
    let paths = temp_home("exit");
    compile(EXITS, &stand_in_path(&paths));
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let e = tokio::time::timeout(Duration::from_secs(30), w.transcribe(&settings("tiny"), job(false, None))).await.expect("must not hang").unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_whisper_exit"), "{e}");
    assert!(english(&e).contains('3'), "{e}");
    assert!(!w.is_running());
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[cfg(windows)]
#[tokio::test]
async fn a_missing_visual_cpp_runtime_gets_its_own_error() {
    let paths = temp_home("vcr");
    compile("fn main() { std::process::exit(0xC0000135u32 as i32); }", &stand_in_path(&paths));
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let e = tokio::time::timeout(Duration::from_secs(30), w.transcribe(&settings("tiny"), job(false, None))).await.expect("must not hang").unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_whisper_vcredist"), "{e}");
    assert!(english(&e).contains("Visual C++"));
    let _ = std::fs::remove_dir_all(&paths.home);
}

/// m25 (ROADMAP item 12): the silence tags are dropped in every position, the sound-describing ones and ordinary words stay.
#[test]
fn silence_tags_are_dropped_everywhere_and_other_text_is_kept() {
    for (input, want) in [
        ("[BLANK_AUDIO]", ""),
        ("  [BLANK_AUDIO]  ", ""),
        ("[ Silence ]", ""),
        ("[SILENCE]", ""),
        ("[silence]", ""),
        ("(silence)", ""),
        ("(Silence)", ""),
        ("[BLANK_AUDIO] [BLANK_AUDIO] [ Silence ]", ""),
        ("[BLANK_AUDIO]hello", "hello"),
        ("hello [BLANK_AUDIO]", "hello"),
        ("hello [BLANK_AUDIO] world", "hello world"),
        ("hello[BLANK_AUDIO]world", "hello world"),
        ("[BLANK_AUDIO] hello [ Silence ] world [BLANK_AUDIO]", "hello world"),
        // kept: sounds are information, other brackets are text, a word is not a tag
        ("[MUSIC] hello", "[MUSIC] hello"),
        ("[Applause] [ Inaudible ] (laughs)", "[Applause] [ Inaudible ] (laughs)"),
        ("[blank_audio] [BLANK_AUDIO_2] [BLANK AUDIO]", "[blank_audio] [BLANK_AUDIO_2] [BLANK AUDIO]"),
        ("Silence is golden", "Silence is golden"),
        ("the silence [of the lambs] and BLANK_AUDIO", "the silence [of the lambs] and BLANK_AUDIO"),
        ("[silencer] (silent) [ silence now ]", "[silencer] (silent) [ silence now ]"),
        ("a [ unclosed silence", "a [ unclosed silence"),
        ("array[0] f(x) [Silence", "array[0] f(x) [Silence"),
        ("[[BLANK_AUDIO]]", "[ ]"),
        ("Olá [BLANK_AUDIO] não é", "Olá não é"),
    ] {
        assert_eq!(strip_blank(input), want, "{input:?}");
    }
    // a pure-silence clip: empty text; speech with a silent part loses only the tag (several lines, one segment each)
    let t = map_response(false, br#"{"text":" [BLANK_AUDIO]\n [ Silence ]\n"}"#).unwrap();
    assert_eq!(t.text, "");
    let t = map_response(true, br#"{"language":"en","segments":[{"start":0,"end":1,"text":" [ Silence ]"},{"start":1,"end":2,"text":" Hello [BLANK_AUDIO]"},{"start":2,"end":3,"text":" [BLANK_AUDIO]"}]}"#).unwrap();
    assert_eq!((t.text.as_str(), t.segments.len()), ("Hello", 1));
    assert_eq!(strip_blank_keep_lines("[BLANK_AUDIO]\nHello [ Silence ]\n\n[MUSIC]\n"), "Hello\n[MUSIC]");
}

// ------------------------------------------------------------- keep_alive (n2)

#[test]
fn the_setting_now_stops_the_server_after_each_answer() {
    assert_eq!(idle_limit("now"), Some(Duration::ZERO));
}

#[tokio::test]
async fn keep_alive_of_the_request_sets_the_idle_limit_and_zero_stops_the_server_after_the_answer() {
    use crate::idle::KeepAlive;
    let (port, _seen) = fake_whisper().await;
    let paths = temp_home("keep");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    w.attach_for_test(port, "/p", "tiny", 0).await;
    let s = settings("tiny");
    let limit = |w: &Arc<Whisper>| *w.limit.lock().unwrap();
    // no value: the setting (`auto` here)
    w.transcribe(&s, job(false, None)).await.unwrap();
    assert_eq!(limit(&w), Some(Duration::from_secs(AUTO_IDLE_MINUTES * 60)));
    assert!(w.is_running());
    // a time: that is the limit after this answer, and the server stays
    w.transcribe_keep(&s, job(false, None), Some(KeepAlive::For(Duration::from_secs(300)))).await.unwrap();
    assert_eq!(limit(&w), Some(Duration::from_secs(300)));
    assert!(w.is_running());
    // -1: never stopped by the watcher
    w.transcribe_keep(&s, job(false, None), Some(KeepAlive::Forever)).await.unwrap();
    assert_eq!(limit(&w), None);
    assert!(!w.stop_if_idle().await && w.is_running());
    // the next request that gives nothing goes back to the setting
    w.transcribe(&s, job(false, None)).await.unwrap();
    assert_eq!(limit(&w), Some(Duration::from_secs(AUTO_IDLE_MINUTES * 60)));
    // 0: the answer is returned, then the server is stopped
    let t = w.transcribe_keep(&s, job(false, None), Some(KeepAlive::For(Duration::ZERO))).await.unwrap();
    assert_eq!(t.text, "Hello there. General Kenobi.");
    assert!(!w.is_running(), "keep_alive 0 must leave no server running");
    // the setting `now` does the same without a per-request value
    w.attach_for_test(port, "/p", "tiny", 0).await;
    let now = Settings { idle_unload: "now".into(), ..s.clone() };
    w.transcribe(&now, job(false, None)).await.unwrap();
    assert!(!w.is_running(), "idle_unload `now` stops the server after the answer");
    // an answer that fails still ends the stop: nothing is left running after a keep_alive of 0
    w.attach_for_test(port, "/p", "tiny", 0).await;
    let _ = w.transcribe_keep(&s, job(false, Some("xx")), Some(KeepAlive::For(Duration::ZERO))).await.unwrap_err();
    assert!(!w.is_running());
    let _ = std::fs::remove_dir_all(&paths.home);
}

// ---------------------------------------------------------------- A24: the secret route prefix (port hardening)

#[test]
fn the_secret_prefix_is_random_long_and_new_every_time() {
    let (a, b) = (secret_prefix(), secret_prefix());
    for p in [&a, &b] {
        assert!(p.starts_with('/') && p.len() == 33 && p[1..].chars().all(|c| c.is_ascii_hexdigit()), "{p}");
    }
    assert_ne!(a, b, "a new secret at every call");
}

#[test]
fn a_network_error_never_carries_the_secret() {
    // a request to a closed port fails; its text must not hold the URL with the prefix
    let rt = tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap();
    let closed = ephemeral_port().unwrap();
    let e = rt.block_on(reqwest::Client::new().get(format!("http://127.0.0.1:{closed}/s3cretprefix/inference")).send()).unwrap_err();
    let t = net_text(&e);
    assert!(!t.contains("s3cretprefix") && !t.contains(&closed.to_string()), "{t}");
}

#[tokio::test]
async fn the_request_goes_under_the_prefix_and_a_failure_does_not_leak_it() {
    let (port, seen) = fake_whisper().await;
    let paths = temp_home("prefix");
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    w.attach_for_test(port, "/s3cretprefix", "tiny", 0).await;
    let s = settings("tiny");
    w.transcribe(&s, job(false, Some("en"))).await.unwrap();
    assert_eq!(seen.lock().unwrap().last().unwrap().path, "/s3cretprefix/inference");
    // a dead server: the error text (also what goes to the screen and the API) has no prefix
    let closed = ephemeral_port().unwrap();
    w.attach_for_test(closed, "/s3cretprefix", "tiny", 0).await;
    let e = w.transcribe(&s, job(false, None)).await.unwrap_err();
    assert!(!e.contains("s3cretprefix") && !english(&e).contains("s3cretprefix"), "{e}");
    let _ = std::fs::remove_dir_all(&paths.home);
}

#[tokio::test]
async fn the_started_server_gets_a_secret_prefix_and_the_bare_routes_are_refused() {
    let paths = temp_home("secretproc");
    compile(STUB, &stand_in_path(&paths));
    with_models(&paths, &["tiny"]);
    let w = Whisper::new(paths.clone());
    let s = settings("tiny");
    let t = tokio::time::timeout(Duration::from_secs(60), w.transcribe(&s, job(false, Some("en")))).await.expect("start timeout").unwrap();
    assert_eq!(t.text, "stub says hi");
    let args: Vec<String> = read(&paths, "args.txt").lines().map(str::to_string).collect();
    let prefix = args[args.iter().position(|a| a == "--request-path").expect("the child is started with --request-path") + 1].clone();
    assert!(prefix.len() == 33 && prefix.starts_with('/'), "{prefix}");
    let port: u16 = args[args.iter().position(|a| a == "--port").unwrap() + 1].parse().unwrap();
    // what a web page that found the port would try: the bare routes (the stand-in answers like the real server under a prefix)
    let c = reqwest::Client::new();
    for (m, path) in [("GET", "/health"), ("POST", "/inference"), ("POST", "/load"), ("GET", "/")] {
        let r = c.request(m.parse().unwrap(), format!("http://127.0.0.1:{port}{path}")).send().await.unwrap();
        assert_eq!(r.status().as_u16(), 404, "{m} {path}");
    }
    assert!(c.get(format!("http://127.0.0.1:{port}{prefix}/health")).send().await.unwrap().status().is_success());
    // a restart picks a NEW secret
    w.stop().await;
    w.transcribe(&s, job(false, None)).await.unwrap();
    let args2: Vec<String> = read(&paths, "args.txt").lines().map(str::to_string).collect();
    let prefix2 = &args2[args2.iter().position(|a| a == "--request-path").unwrap() + 1];
    assert_ne!(*prefix2, prefix);
    w.stop().await;
    let _ = std::fs::remove_dir_all(&paths.home);
}
