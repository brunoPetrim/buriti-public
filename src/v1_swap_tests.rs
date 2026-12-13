//! D146: the `/v1` model switch. HTTP tests with a fake engine that remembers which model it was started with, plus pure tests of
//! the name rules. `Bug` plants a defect in the real code (a switch that does not wait for the requests in flight, a failed load
//! that does not restore) to prove the tests reprove it.

use std::sync::{
    atomic::{AtomicBool, AtomicUsize, Ordering::SeqCst},
    Arc, Mutex,
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::{Notify, RwLock};

use super::*;
use crate::{
    config::{Paths, Settings, MAX_IDLE_MODELS},
    engine::{ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, Engines},
};

#[derive(Default)]
struct Fake {
    loaded: Arc<Mutex<Option<String>>>,
    starts: Mutex<Vec<String>>,
    fail_for: Mutex<Option<String>>,
    /// while true, a chat stream stays silent until `release` fires
    hold: AtomicBool,
    release: Arc<Notify>,
    inflight: AtomicUsize,
}

impl Fake {
    fn loaded(&self) -> Option<String> {
        self.loaded.lock().unwrap().clone()
    }
    fn starts(&self) -> Vec<String> {
        self.starts.lock().unwrap().clone()
    }
}

#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.starts.lock().unwrap().push(s.model.clone());
        if self.fail_for.lock().unwrap().as_deref() == Some(s.model.as_str()) {
            *self.loaded.lock().unwrap() = None;
            return Err("could not load".into());
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await; // a load takes a moment
        *self.loaded.lock().unwrap() = Some(s.model.clone());
        Ok(())
    }
    async fn stop(&self) {
        *self.loaded.lock().unwrap() = None;
    }
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: if self.loaded().is_some() { "ready" } else { "stopped" }, message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        let name = self.loaded().ok_or("not loaded")?;
        self.inflight.fetch_add(1, SeqCst);
        let hold = self.hold.load(SeqCst);
        let (loaded, release) = (self.loaded.clone(), self.release.clone());
        // the answer is the model that was loaded when the request STARTED being answered, read again at the end: a model
        // replaced under a running request shows up as a different name
        let s = stream::once(async move {
            if hold {
                release.notified().await;
            }
            let now = loaded.lock().unwrap().clone().unwrap_or_default();
            let text = if now == name { name } else { format!("{name}->{now}") };
            let c = json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": "stop" }] });
            Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(format!("data: {c}\n\ndata: [DONE]\n\n")))
        });
        Ok(Box::pin(s))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    fake: Arc<Fake>,
    state: Shared,
    dir: std::path::PathBuf,
}

const MAGIC: &[u8] = b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0";

async fn rig() -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-swap-{}-{}", std::process::id(), HistoryStore::new_id()));
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    for f in ["a.gguf", "b.gguf", "c.gguf"] {
        std::fs::write(models.join(f), MAGIC).unwrap();
    }
    std::fs::write(models.join("notes.txt"), b"x").unwrap();
    std::fs::write(models.join("fake.gguf"), b"not a model").unwrap(); // no GGUF header
    let paths = Paths { home: dir.clone(), models, engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake::default());
    let engine: Arc<dyn Engine> = fake.clone();
    let settings = Settings { model: "a.gguf".into(), engine_kind: "native".into(), processor: "cpu".into(), ..Settings::default() };
    fake.start(&settings).await.unwrap();
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    let s2 = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(s2)).await;
    });
    Rig { port, fake, state, dir }
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(std::time::Duration::from_secs(170)).no_proxy().build().unwrap()
}

fn body(model: Option<&str>, stream: bool) -> Value {
    let mut b = json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": stream });
    if let Some(m) = model {
        b["model"] = json!(m);
    }
    b
}

/// `(status, text of the answer, error code)` of a non-stream chat request.
async fn chat(port: u16, model: Option<&str>) -> (u16, String, String) {
    let r = client().post(format!("http://127.0.0.1:{port}/v1/chat/completions")).header("Authorization", "Bearer testkey").json(&body(model, false)).send().await.unwrap();
    let status = r.status().as_u16();
    let v: Value = r.json().await.unwrap();
    (status, v["choices"][0]["message"]["content"].as_str().unwrap_or("").to_string(), v["error"]["code"].as_str().unwrap_or("").to_string())
}

async fn settle() {
    tokio::time::sleep(std::time::Duration::from_millis(300)).await;
}

// ---------------------------------------------------------------------------------- behaviour that must not change

#[tokio::test]
async fn no_model_or_the_loaded_one_changes_nothing() {
    let r = rig().await;
    assert_eq!(chat(r.port, None).await, (200, "a.gguf".into(), "".into()));
    assert_eq!(chat(r.port, Some("a.gguf")).await, (200, "a.gguf".into(), "".into()));
    assert_eq!(chat(r.port, Some("  a.gguf ")).await.0, 200);
    assert_eq!(r.fake.starts(), vec!["a.gguf"], "the engine was only started by the rig");
    // the settings file is untouched too
    assert!(!r.state.paths.settings_file.exists());
}

#[tokio::test]
async fn switches_a_to_b_to_a_and_answers_with_the_named_model() {
    let r = rig().await;
    assert_eq!(chat(r.port, Some("b.gguf")).await, (200, "b.gguf".into(), "".into()));
    assert_eq!(r.fake.loaded().as_deref(), Some("b.gguf"));
    // a request without `model` now runs on the loaded one (b), as before
    assert_eq!(chat(r.port, None).await.1, "b.gguf");
    assert_eq!(chat(r.port, Some("a.gguf")).await, (200, "a.gguf".into(), "".into()));
    assert_eq!(r.fake.starts(), vec!["a.gguf", "b.gguf", "a.gguf"]);
    assert_eq!(r.state.settings.read().await.model, "a.gguf");
    // the choice is saved, so "start" in the app and a restart load the same model
    let saved: Settings = serde_json::from_str(&std::fs::read_to_string(&r.state.paths.settings_file).unwrap()).unwrap();
    assert_eq!(saved.model, "a.gguf");
}

#[tokio::test]
async fn models_list_names_what_a_request_can_ask_for() {
    let r = rig().await;
    let v: Value = client().get(format!("http://127.0.0.1:{}/v1/models", r.port)).header("Authorization", "Bearer testkey").send().await.unwrap().json().await.unwrap();
    let ids: Vec<&str> = v["data"].as_array().unwrap().iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(ids, vec!["a.gguf", "b.gguf", "c.gguf"], "the loaded one first; no notes.txt, no file without the GGUF header");
    assert_eq!(v["data"][1]["buriti_loaded"], json!(false));
}

#[tokio::test]
async fn completions_and_responses_switch_too() {
    let r = rig().await;
    // /v1/responses goes through the same chat path
    let resp = client().post(format!("http://127.0.0.1:{}/v1/responses", r.port)).header("Authorization", "Bearer testkey").json(&json!({ "model": "c.gguf", "input": "hi" })).send().await.unwrap();
    assert_eq!(resp.status().as_u16(), 200, "{}", resp.text().await.unwrap());
    assert_eq!(r.fake.loaded().as_deref(), Some("c.gguf"));
    // /v1/completions: the fake has no raw completion ("not used" -> 502), but the model was switched before the call
    let resp = client().post(format!("http://127.0.0.1:{}/v1/completions", r.port)).header("Authorization", "Bearer testkey").json(&json!({ "model": "b.gguf", "prompt": "hi" })).send().await.unwrap();
    assert_eq!(resp.status().as_u16(), 502);
    assert_eq!(r.fake.loaded().as_deref(), Some("b.gguf"));
}

// ---------------------------------------------------------------------------------- refusals

#[tokio::test]
async fn refuses_unknown_not_installed_and_unsafe_names_without_touching_the_engine() {
    let r = rig().await;
    let cases: &[(&str, u16, &str)] = &[
        ("gpt-4o", 404, "model_unknown"),
        ("a", 404, "model_unknown"),               // no prefix matching
        ("a.gguf.bak", 404, "model_unknown"),
        ("A.GGUF", 404, "model_not_installed"),    // exact name, even where the file system ignores case
        ("missing.gguf", 404, "model_not_installed"),
        ("fake.gguf", 404, "model_not_installed"), // a .gguf name without the GGUF header is no model
        ("../a.gguf", 404, "model_unknown"),
        ("sub/a.gguf", 404, "model_unknown"),
        ("sub\\a.gguf", 404, "model_unknown"),
        ("C:\\Windows\\a.gguf", 404, "model_unknown"),
        ("/etc/a.gguf", 404, "model_unknown"),
        ("mlx/../a", 404, "model_unknown"),
        ("mlx/nothere", 404, "model_not_installed"),
        ("qwen2.5-0.5b", 404, "model_not_installed"), // a catalog id whose file is not installed
    ];
    for (name, status, code) in cases {
        let (s, _, c) = chat(r.port, Some(name)).await;
        assert_eq!((s, c.as_str()), (*status, *code), "{name}");
    }
    assert_eq!(r.fake.starts(), vec!["a.gguf"], "a refusal never touches the engine");
    assert_eq!(r.fake.loaded().as_deref(), Some("a.gguf"));
}

#[tokio::test]
async fn catalog_id_of_an_installed_file_is_accepted() {
    let r = rig().await;
    let e = catalog::CATALOG.iter().find(|e| !e.embedding && !e.file.contains("-0000")).expect("a catalog entry");
    std::fs::write(r.state.paths.models.join(e.file), MAGIC).unwrap();
    assert_eq!(chat(r.port, Some(e.id)).await, (200, e.file.to_string(), "".into()));
    // and the next request by the file name finds it loaded
    assert_eq!(chat(r.port, Some(e.file)).await.1, e.file);
    assert_eq!(r.fake.starts().len(), 2);
}

#[test]
fn name_rules_are_pure_and_strict() {
    let dir = std::env::temp_dir().join(format!("buriti-swap-names-{}-{}", std::process::id(), HistoryStore::new_id()));
    let models = dir.join("models");
    std::fs::create_dir_all(models.join("mlx").join("m1")).unwrap();
    std::fs::write(models.join("mlx").join("m1").join("config.json"), b"{}").unwrap();
    std::fs::write(models.join("mlx").join("m1").join("w.safetensors"), b"x").unwrap();
    std::fs::write(models.join("a.gguf"), MAGIC).unwrap();
    let paths = Paths { home: dir.clone(), models, engine_dir: dir.join("e"), history: dir.join("h"), settings_file: dir.join("s.json") };
    let native = Settings { model: "a.gguf".into(), engine_kind: "native".into(), ..Default::default() };
    let llama = Settings { engine_kind: "llama".into(), ..native.clone() };
    assert_eq!(resolve_with(&paths, &native, None, true), Ok(Resolved::Current));
    assert_eq!(resolve_with(&paths, &native, Some(""), true), Ok(Resolved::Current));
    assert_eq!(resolve_with(&paths, &native, Some("a.gguf"), true), Ok(Resolved::Current));
    // MLX: platform first, then the engine kind (refused, never switched), then it is a target
    assert_eq!(resolve_with(&paths, &native, Some("mlx/m1"), false), Err(SwapErr::MlxPlatform));
    assert_eq!(resolve_with(&paths, &llama, Some("mlx/m1"), false), Err(SwapErr::MlxPlatform));
    assert_eq!(resolve_with(&paths, &llama, Some("mlx/m1"), true), Err(SwapErr::EngineMismatch("mlx/m1".into())));
    assert!(matches!(resolve_with(&paths, &native, Some("mlx/m1"), true), Ok(Resolved::Other(t)) if t.mlx && t.model == "mlx/m1"));
    assert_eq!(resolve_with(&paths, &native, Some("mlx/m2"), true), Err(SwapErr::NotInstalled("mlx/m2".into())));
    assert_eq!(resolve_with(&paths, &native, Some("MLX/m1"), true), Err(SwapErr::Unknown("MLX/m1".into())));
    // the loaded model's own id is "current" even when it lives outside the models folder
    let outside = Settings { model: String::new(), model_path: dir.join("elsewhere.gguf").display().to_string(), engine_kind: "native".into(), ..Default::default() };
    assert_eq!(resolve_with(&paths, &outside, Some("elsewhere.gguf"), true), Ok(Resolved::Current));
    // an unrelated file name of the models folder is a target, but a file outside the folder is never one
    assert!(matches!(resolve_with(&paths, &outside, Some("a.gguf"), true), Ok(Resolved::Other(_))));
    assert_eq!(resolve_with(&paths, &outside, Some("nowhere.gguf"), true), Err(SwapErr::NotInstalled("nowhere.gguf".into())));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn only_a_clear_no_fit_stops_a_switch() {
    assert!(refuses(Verdict::NoFit));
    for v in [Verdict::Fits, Verdict::Tight, Verdict::Unknown] {
        assert!(!refuses(v), "{v:?}");
    }
}

// ---------------------------------------------------------------------------------- serialisation

/// B is asked for while A has a request in flight (a stream or not): the switch waits for it; nothing is replaced under it.
async fn check_waits_for_active(stream: bool, bug: Bug) -> Result<(), String> {
    let r = rig().await;
    gate(&r.state).bug.store(bug as u8, SeqCst);
    r.fake.hold.store(true, SeqCst);
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", r.port);
    let first = client().post(&url).header("Authorization", "Bearer testkey").json(&body(Some("a.gguf"), stream)).send();
    let first = tokio::spawn(first);
    for _ in 0..100 {
        if r.fake.inflight.load(SeqCst) == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let second = tokio::spawn(chat(r.port, Some("b.gguf")));
    settle().await;
    if r.fake.loaded().as_deref() != Some("a.gguf") {
        return Err(format!("the model was replaced under a running request: {:?}", r.fake.loaded()));
    }
    if second.is_finished() {
        return Err("the request for B did not wait".into());
    }
    r.fake.hold.store(false, SeqCst);
    r.fake.release.notify_waiters();
    r.fake.release.notify_one();
    let first = first.await.unwrap().map_err(|e| e.to_string())?;
    let text = first.text().await.map_err(|e| e.to_string())?;
    if !text.contains("\"content\":\"a.gguf\"") {
        return Err(format!("A's answer was not from A: {text}"));
    }
    let (s, content, _) = second.await.unwrap();
    if (s, content.as_str()) != (200, "b.gguf") {
        return Err(format!("B's answer: {s} {content}"));
    }
    Ok(())
}

#[tokio::test]
async fn a_switch_waits_for_the_requests_in_flight() {
    check_waits_for_active(false, Bug::None).await.unwrap();
    check_waits_for_active(true, Bug::None).await.unwrap();
}

/// TEETH: a switch that does not wait for the requests in flight is caught by the test above.
#[tokio::test]
async fn the_wait_test_has_teeth() {
    assert!(check_waits_for_active(false, Bug::NoWait).await.is_err(), "a switch that does not wait must fail the test");
    assert!(check_waits_for_active(true, Bug::NoWait).await.is_err());
}

/// Nine requests for three models at once: each is answered by the model it named, and each loads AT MOST one model (the request that
/// swapped keeps the lease of the model it loaded). Without that handover the same run made 26 loads for 9 requests, and a slow runner
/// (macOS, 3 cores) went past the 60 s timeout of the client.
async fn check_concurrent_swaps(bug: Bug) -> Result<(), String> {
    let r = rig().await;
    gate(&r.state).bug.store(bug as u8, SeqCst);
    let t0 = std::time::Instant::now();
    let mut tasks = Vec::new();
    for i in 0..9 {
        let name = ["a.gguf", "b.gguf", "c.gguf"][i % 3];
        let port = r.port;
        tasks.push(tokio::spawn(async move { (name, chat(port, Some(name)).await) }));
    }
    for (i, t) in tasks.into_iter().enumerate() {
        // a request that never comes back is told apart from a slow one: the report says how long the others took and how many loads ran
        let (name, (status, content, code)) = match tokio::time::timeout(std::time::Duration::from_secs(150), t).await {
            Ok(x) => x.map_err(|e| e.to_string())?,
            Err(_) => return Err(format!("request {i} was not answered after {:?}; {} loads so far: {:?}", t0.elapsed(), r.fake.starts().len(), r.fake.starts())),
        };
        if (status, content.as_str(), code.as_str()) != (200, name, "") {
            return Err(format!("a request was answered by a model that was swapped under it (request {i}, {:?} after the start): {status} {content} {code}", t0.elapsed()));
        }
    }
    eprintln!("[v1_swap] 9 concurrent requests answered in {:?} with {} loads", t0.elapsed(), r.fake.starts().len());
    // a request loads at most ONE model (it keeps the lease of the one it loaded; one that waited as "already loaded" and found the
    // model replaced loads once too): at most 9 loads besides the one of the rig. Without the handover the same run made 26.
    let loads = r.fake.starts().len();
    if !(2..=10).contains(&loads) {
        return Err(format!("{loads} loads for 9 requests: {:?}", r.fake.starts()));
    }
    Ok(())
}

#[tokio::test]
async fn concurrent_requests_for_different_models_each_get_their_own() {
    check_concurrent_swaps(Bug::None).await.unwrap();
}

#[tokio::test]
async fn the_concurrent_swap_check_has_teeth() {
    assert!(check_concurrent_swaps(Bug::NoKeep).await.is_err(), "a swapper that queues again must fail the test");
}

#[tokio::test]
async fn too_many_waiting_switches_are_refused_with_a_code() {
    let r = rig().await;
    r.fake.hold.store(true, SeqCst);
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", r.port);
    let first = tokio::spawn(client().post(&url).header("Authorization", "Bearer testkey").json(&body(Some("a.gguf"), false)).send());
    for _ in 0..100 {
        if r.fake.inflight.load(SeqCst) == 1 {
            break;
        }
        tokio::time::sleep(std::time::Duration::from_millis(20)).await;
    }
    let mut waiting = Vec::new();
    for _ in 0..MAX_WAITING {
        waiting.push(tokio::spawn(chat(r.port, Some("b.gguf"))));
        tokio::time::sleep(std::time::Duration::from_millis(60)).await;
    }
    let (s, _, code) = chat(r.port, Some("b.gguf")).await;
    assert_eq!((s, code.as_str()), (429, "model_swap_busy"));
    r.fake.hold.store(false, SeqCst);
    r.fake.release.notify_waiters();
    r.fake.release.notify_one();
    first.await.unwrap().unwrap().text().await.unwrap();
    for w in waiting {
        let (s, content, _) = w.await.unwrap();
        assert_eq!((s, content.as_str()), (200, "b.gguf"));
    }
}

// ---------------------------------------------------------------------------------- a failed load

async fn check_failed_load_restores(bug: Bug) -> Result<(), String> {
    let r = rig().await;
    gate(&r.state).bug.store(bug as u8, SeqCst);
    *r.fake.fail_for.lock().unwrap() = Some("c.gguf".into());
    let (s, _, code) = chat(r.port, Some("c.gguf")).await;
    if (s, code.as_str()) != (502, "model_load_failed") {
        return Err(format!("failed load answered {s} {code}"));
    }
    if r.state.settings.read().await.model != "a.gguf" {
        return Err("the settings keep the model that failed".into());
    }
    if r.fake.loaded().as_deref() != Some("a.gguf") {
        return Err(format!("the previous model was not restored: {:?}", r.fake.loaded()));
    }
    let saved: Settings = serde_json::from_str(&std::fs::read_to_string(&r.state.paths.settings_file).unwrap()).unwrap();
    if saved.model != "a.gguf" {
        return Err("the saved settings keep the model that failed".into());
    }
    let (s, content, _) = chat(r.port, None).await;
    if (s, content.as_str()) != (200, "a.gguf") {
        return Err(format!("after the failure a plain request got {s} {content}"));
    }
    Ok(())
}

#[tokio::test]
async fn a_failed_load_restores_the_previous_model() {
    check_failed_load_restores(Bug::None).await.unwrap();
}

/// TEETH: without the restore the test above fails.
#[tokio::test]
async fn the_restore_test_has_teeth() {
    assert!(check_failed_load_restores(Bug::NoRestore).await.is_err());
}

// ---------------------------------------------------------------------------------- the per-model keep-loaded time

#[test]
fn per_model_keep_loaded_overrides_the_default() {
    let mut s = Settings { model: "a.gguf".into(), idle_unload: "30".into(), ..Default::default() };
    assert_eq!(crate::idle::setting_for(&s), "30");
    s.idle_models.insert("a.gguf".into(), "never".into());
    assert_eq!(crate::idle::setting_for(&s), "never");
    s.idle_models.insert("b.gguf".into(), "5".into());
    assert_eq!(crate::idle::setting_for(&s), "never", "another model's entry does not apply");
    s.model = "b.gguf".into();
    assert_eq!(crate::idle::setting_for(&s), "5");
    // the id is the file name even for a model chosen by path
    let p = Settings { model_path: "/x/y/b.gguf".into(), idle_models: s.idle_models.clone(), ..Default::default() };
    assert_eq!(crate::idle::setting_for(&p), "5");
}

#[test]
fn idle_models_are_sanitized() {
    let with = |k: &str, v: &str| Settings { idle_models: [(k.to_string(), v.to_string())].into(), ..Default::default() }.sanitize();
    let ok = with("a.gguf", " 007 ").unwrap();
    assert_eq!(ok.idle_models["a.gguf"], "7");
    assert_eq!(with("a.gguf", "NEVER").unwrap().idle_models["a.gguf"], "never");
    assert_eq!(with("mlx/m1", "1440").unwrap().idle_models["mlx/m1"], "1440");
    for (k, v, code) in [
        ("a.gguf", "0", "err_idle_model_value"),
        ("a.gguf", "1441", "err_idle_model_value"),
        ("a.gguf", "auto", "err_idle_model_value"),
        ("a.gguf", "-5", "err_idle_model_value"),
        ("a.gguf", "", "err_idle_model_value"),
        ("../a.gguf", "5", "err_idle_model_key"),
        ("sub/a.gguf", "5", "err_idle_model_key"),
        ("", "5", "err_idle_model_key"),
        ("a.txt", "5", "err_idle_model_key"),
    ] {
        let e = with(k, v).unwrap_err();
        assert_eq!(crate::errcode::code_of(&e).as_deref(), Some(code), "{k:?} {v:?}");
        if code == "err_idle_model_value" {
            assert!(e.contains("never, now, or 1 to 1440"), "the value error must list `now` (D219): {e}");
        }
    }
    let many: std::collections::BTreeMap<String, String> = (0..=MAX_IDLE_MODELS).map(|i| (format!("m{i}.gguf"), "5".to_string())).collect();
    let e = Settings { idle_models: many, ..Default::default() }.sanitize().unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_idle_model_many"));
    // old settings files have no `idle_models`
    let old: Settings = serde_json::from_str(r#"{"model":"a.gguf"}"#).unwrap();
    assert!(old.idle_models.is_empty());
}
