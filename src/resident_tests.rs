//! Several resident models (ROADMAP item 17): the real routes over fake engines and a fake machine (`TestEnv`).
//!
//! Planted bugs (`BURITI_PLANT_A27_RESIDENT=<n>`): 1 a lease never ends, 2 a primary on the GPU still gets extras, 3 an extra
//! loaded with old settings is kept, 4 a refused plan loads anyway, 5 an evicted model is not stopped, 6 a load the user
//! cancelled stays, 7 stopping the engine keeps the extras, 8 a model in use is deleted, 9 the request runs on the engine of the
//! settings, 10 the answer names the model of the settings.

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, Ordering::SeqCst},
        Arc, Mutex,
    },
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::{Notify, RwLock};

use super::{test_envs, TestEnv};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    idle::KeepAlive,
    server::{router, AppState, Engines, Shared},
};

/// What all the fake engines of one rig share.
#[derive(Default)]
struct World {
    /// the extras, in the order they were made
    extras: Mutex<Vec<Arc<Fake>>>,
    /// a load of this model fails
    fail_for: Mutex<Option<String>>,
    /// a load waits for `release_load`
    hold_load: AtomicBool,
    loading: AtomicBool,
    release_load: Notify,
    /// answers wait for `release`
    hold: AtomicBool,
    release: Arc<Notify>,
}

#[derive(Default)]
struct Fake {
    world: Arc<World>,
    loaded: Arc<Mutex<Option<String>>>,
    starts: Mutex<Vec<String>>,
    keeps: Mutex<Vec<Option<KeepAlive>>>,
    sleeping: AtomicBool,
}

impl Fake {
    fn loaded(&self) -> Option<String> {
        self.loaded.lock().unwrap().clone()
    }
}

#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.starts.lock().unwrap().push(s.model.clone());
        if self.world.hold_load.load(SeqCst) {
            self.world.loading.store(true, SeqCst);
            self.world.release_load.notified().await;
        }
        if self.world.fail_for.lock().unwrap().as_deref() == Some(s.model.as_str()) {
            return Err("could not load".into());
        }
        *self.loaded.lock().unwrap() = Some(s.model.clone());
        Ok(())
    }
    async fn stop(&self) {
        *self.loaded.lock().unwrap() = None;
    }
    async fn status(&self) -> EngineStatus {
        let state = match self.loaded() {
            None => "stopped",
            Some(_) if self.sleeping.load(SeqCst) => "sleeping",
            Some(_) => "ready",
        };
        EngineStatus { state, message: None }
    }
    fn set_keep_alive(&self, k: Option<KeepAlive>) {
        self.keeps.lock().unwrap().push(k);
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        let name = self.loaded().ok_or("not loaded")?;
        let hold = self.world.hold.load(SeqCst);
        let (loaded, release) = (self.loaded.clone(), self.world.release.clone());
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
    world: Arc<World>,
    primary: Arc<Fake>,
    state: Shared,
    dir: std::path::PathBuf,
}

impl Drop for Rig {
    fn drop(&mut self) {
        test_envs().lock().unwrap_or_else(|e| e.into_inner()).remove(&self.dir);
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

const MAGIC: &[u8] = b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0";

/// `a.gguf` is the model of the settings; `need` = MB of each model on a 16 GB machine with 12 GB free.
async fn rig_with(resident: u32, need: &[(&str, u64)], gpu: bool) -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-resident-{}-{}", std::process::id(), HistoryStore::new_id()));
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    for f in ["a.gguf", "b.gguf", "c.gguf"] {
        std::fs::write(models.join(f), MAGIC).unwrap();
    }
    let paths = Paths { home: dir.clone(), models, engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let world = Arc::new(World::default());
    let primary = Arc::new(Fake { world: world.clone(), ..Fake::default() });
    let engine: Arc<dyn Engine> = primary.clone();
    let settings = Settings { model: "a.gguf".into(), engine_kind: "native".into(), processor: "cpu".into(), resident_models: resident, ..Settings::default() };
    primary.start(&settings).await.unwrap();
    let w = world.clone();
    let env = TestEnv {
        factory: Arc::new(move || {
            let f = Arc::new(Fake { world: w.clone(), ..Fake::default() });
            w.extras.lock().unwrap().push(f.clone());
            f as Arc<dyn Engine>
        }),
        need: need.iter().map(|(m, n)| (m.to_string(), *n)).collect::<HashMap<_, _>>(),
        ram_total_mb: 16384,
        ram_available_mb: Some(12000),
        gpu,
    };
    test_envs().lock().unwrap_or_else(|e| e.into_inner()).insert(dir.clone(), env);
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
    Rig { port, world, primary, state, dir }
}

async fn rig(resident: u32) -> Rig {
    rig_with(resident, &[("a.gguf", 3000), ("b.gguf", 3000), ("c.gguf", 3000)], false).await
}

impl Rig {
    fn extra(&self, i: usize) -> Arc<Fake> {
        self.world.extras.lock().unwrap()[i].clone()
    }
    fn made(&self) -> usize {
        self.world.extras.lock().unwrap().len()
    }
    async fn model(&self) -> String {
        self.state.settings.read().await.model.clone()
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(std::time::Duration::from_secs(170)).no_proxy().build().unwrap()
}

/// `(status, text, the model field of the answer, error code)`.
async fn ask(port: u16, model: Option<&str>, keep: Option<&str>) -> (u16, String, String, String) {
    let mut b = json!({ "messages": [{ "role": "user", "content": "hi" }] });
    if let Some(m) = model {
        b["model"] = json!(m);
    }
    if let Some(k) = keep {
        b["keep_alive"] = json!(k);
    }
    let r = client().post(format!("http://127.0.0.1:{port}/v1/chat/completions")).header("Authorization", "Bearer testkey").json(&b).send().await.unwrap();
    let status = r.status().as_u16();
    let v: Value = r.json().await.unwrap();
    let s = |v: &Value| v.as_str().unwrap_or("").to_string();
    (status, s(&v["choices"][0]["message"]["content"]), s(&v["model"]), s(&v["error"]["code"]))
}

async fn chat(r: &Rig, model: &str) -> String {
    let (status, text, _, code) = ask(r.port, Some(model), None).await;
    assert_eq!(status, 200, "{code}");
    text
}

/// Names of `/api/ps` (the Ollama list).
async fn ps(r: &Rig) -> Vec<String> {
    let v: Value = client().get(format!("http://127.0.0.1:{}/api/ps", r.port)).header("Authorization", "Bearer testkey").send().await.unwrap().json().await.unwrap();
    v["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap().to_string()).collect()
}

async fn own(r: &Rig, method: reqwest::Method, path: &str, body: Option<Value>) -> (u16, Value) {
    let mut q = client().request(method, format!("http://127.0.0.1:{}/api{path}", r.port)).header("X-Buriti-Token", "t");
    if let Some(b) = body {
        q = q.json(&b);
    }
    let a = q.send().await.unwrap();
    let status = a.status().as_u16();
    let text = a.text().await.unwrap();
    (status, serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

async fn delete_b(r: &Rig) -> (u16, Value) {
    own(r, reqwest::Method::POST, "/models/delete", Some(json!({ "name": "b.gguf" }))).await
}

#[tokio::test]
async fn the_default_keeps_one_model_and_swaps_as_before() {
    let r = rig(1).await;
    assert_eq!(chat(&r, "b.gguf").await, "b.gguf");
    assert_eq!(r.made(), 0, "no extra engine with the default setting");
    assert_eq!(r.model().await, "b.gguf");
    assert_eq!(r.primary.loaded().as_deref(), Some("b.gguf"));
    assert_eq!(ps(&r).await, vec!["b.gguf"]);
    assert_eq!(Settings::default().resident_models, 1);
}

#[tokio::test]
async fn a_second_model_is_loaded_next_to_the_first_and_reused() {
    let r = rig(2).await;
    let (status, text, model, _) = ask(r.port, Some("b.gguf"), None).await;
    assert_eq!((status, text.as_str(), model.as_str()), (200, "b.gguf", "b.gguf"));
    assert_eq!(r.model().await, "a.gguf", "the chosen model stays");
    assert_eq!(*r.primary.starts.lock().unwrap(), vec!["a.gguf"]);
    assert_eq!(chat(&r, "b.gguf").await, "b.gguf");
    assert_eq!(r.made(), 1, "the loaded extra is reused");
    assert_eq!(ask(r.port, None, None).await.1, "a.gguf");
    assert_eq!(ps(&r).await, vec!["a.gguf", "b.gguf"]);
    let v: Value = client().get(format!("http://127.0.0.1:{}/v1/models", r.port)).header("Authorization", "Bearer testkey").send().await.unwrap().json().await.unwrap();
    let flags: Vec<(String, Value)> = v["data"].as_array().unwrap().iter().skip(1).map(|m| (m["id"].as_str().unwrap().to_string(), m["buriti_loaded"].clone())).collect();
    assert_eq!(flags, vec![("b.gguf".to_string(), json!(true)), ("c.gguf".to_string(), json!(false))]);
    let (status, dev) = own(&r, reqwest::Method::GET, "/loaded", None).await;
    assert_eq!(status, 200);
    let names: Vec<&str> = dev["models"].as_array().unwrap().iter().map(|m| m["name"].as_str().unwrap()).collect();
    assert_eq!(names, vec!["a.gguf", "b.gguf"]);
}

#[tokio::test]
async fn keep_alive_goes_to_the_model_that_answers() {
    let r = rig(2).await;
    assert_eq!(ask(r.port, Some("b.gguf"), Some("5m")).await.0, 200);
    assert_eq!(*r.extra(0).keeps.lock().unwrap(), vec![Some(KeepAlive::For(std::time::Duration::from_secs(300)))]);
    assert!(r.primary.keeps.lock().unwrap().is_empty());
}

#[tokio::test]
async fn at_the_limit_the_least_recently_used_extra_is_stopped() {
    let r = rig(2).await;
    chat(&r, "b.gguf").await;
    assert_eq!(chat(&r, "c.gguf").await, "c.gguf");
    assert_eq!(r.extra(0).loaded(), None, "b left memory");
    assert_eq!(r.extra(1).loaded().as_deref(), Some("c.gguf"));
    assert_eq!(ps(&r).await, vec!["a.gguf", "c.gguf"]);
}

#[tokio::test]
async fn what_does_not_fit_next_to_the_model_replaces_it() {
    let r = rig_with(3, &[("a.gguf", 8000), ("b.gguf", 8000), ("c.gguf", 1000)], false).await;
    chat(&r, "c.gguf").await;
    assert_eq!(r.made(), 1);
    assert_eq!(chat(&r, "b.gguf").await, "b.gguf");
    assert_eq!(r.made(), 1, "b is never an extra: it does not fit next to a");
    assert_eq!(r.model().await, "b.gguf");
    assert_eq!(r.primary.loaded().as_deref(), Some("b.gguf"));
    assert_eq!(r.extra(0).loaded(), None, "the swap starts with the memory free");
}

#[tokio::test]
async fn a_model_on_the_gpu_stays_alone() {
    let r = rig_with(3, &[("a.gguf", 1000), ("b.gguf", 1000)], true).await;
    assert_eq!(chat(&r, "b.gguf").await, "b.gguf");
    assert_eq!(r.made(), 0);
    assert_eq!(r.model().await, "b.gguf");
}

#[tokio::test]
async fn a_change_of_settings_reloads_the_extra() {
    let r = rig(2).await;
    chat(&r, "b.gguf").await;
    r.state.settings.write().await.ctx_size = 4096;
    assert_eq!(chat(&r, "b.gguf").await, "b.gguf");
    assert_eq!(r.made(), 2);
    assert_eq!(r.extra(0).loaded(), None);
}

#[tokio::test]
async fn a_sleeping_extra_is_dropped_when_another_one_loads() {
    let r = rig(3).await;
    chat(&r, "b.gguf").await;
    r.extra(0).sleeping.store(true, SeqCst);
    assert_eq!(ps(&r).await, vec!["a.gguf"], "a model unloaded for being idle is not listed");
    chat(&r, "c.gguf").await;
    assert_eq!(r.extra(0).loaded(), None);
    assert_eq!(ps(&r).await, vec!["a.gguf", "c.gguf"]);
}

#[tokio::test]
async fn a_failed_load_leaves_the_loaded_model_alone() {
    let r = rig(2).await;
    *r.world.fail_for.lock().unwrap() = Some("b.gguf".into());
    let (status, _, _, code) = ask(r.port, Some("b.gguf"), None).await;
    assert_eq!((status, code.as_str()), (502, "model_load_failed"));
    assert_eq!(r.primary.loaded().as_deref(), Some("a.gguf"));
    assert_eq!(ps(&r).await, vec!["a.gguf"]);
}

#[tokio::test]
async fn stopping_the_engine_and_saving_the_settings_drop_the_extras() {
    let r = rig(2).await;
    chat(&r, "b.gguf").await;
    let (status, mut s) = own(&r, reqwest::Method::GET, "/settings", None).await;
    assert_eq!((status, s["resident_models"].clone()), (200, json!(2)));
    s["resident_models"] = json!(9);
    let (status, saved) = own(&r, reqwest::Method::PUT, "/settings", Some(s)).await;
    assert_eq!((status, saved["settings"]["resident_models"].clone()), (200, json!(4)), "{saved}");
    assert_eq!(r.extra(0).loaded(), None);
    chat(&r, "b.gguf").await;
    assert_eq!(own(&r, reqwest::Method::POST, "/engine/stop", Some(json!({}))).await.0, 200);
    assert_eq!(r.extra(1).loaded(), None);
    assert!(ps(&r).await.is_empty());
}

#[tokio::test]
async fn a_load_the_user_stopped_is_thrown_away() {
    let r = rig(2).await;
    r.world.hold_load.store(true, SeqCst);
    let port = r.port;
    let pending = tokio::spawn(async move { ask(port, Some("b.gguf"), None).await });
    while !r.world.loading.load(SeqCst) {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    assert_eq!(own(&r, reqwest::Method::POST, "/engine/stop", Some(json!({}))).await.0, 200);
    r.world.hold_load.store(false, SeqCst);
    r.world.release_load.notify_one();
    let (status, text, _, _) = pending.await.unwrap();
    // the request still answers, through the ordinary swap, and only one copy of b is in memory
    assert_eq!((status, text.as_str()), (200, "b.gguf"));
    assert_eq!(r.extra(0).loaded(), None);
    assert_eq!(r.primary.loaded().as_deref(), Some("b.gguf"));
}

#[tokio::test]
async fn a_model_in_use_is_not_deleted_and_an_idle_one_is_unloaded_first() {
    let r = rig(2).await;
    r.world.hold.store(true, SeqCst);
    let port = r.port;
    let pending = tokio::spawn(async move { ask(port, Some("b.gguf"), None).await });
    while r.made() == 0 || r.extra(0).loaded().is_none() {
        tokio::time::sleep(std::time::Duration::from_millis(10)).await;
    }
    tokio::time::sleep(std::time::Duration::from_millis(200)).await;
    let (status, body) = delete_b(&r).await;
    assert_eq!(status, 400, "{body}");
    assert!(r.dir.join("models/b.gguf").exists());
    r.world.hold.store(false, SeqCst);
    r.world.release.notify_one();
    assert_eq!(pending.await.unwrap().1, "b.gguf");
    let (status, body) = delete_b(&r).await;
    assert_eq!(status, 200, "{body}");
    assert_eq!(r.extra(0).loaded(), None);
    assert!(!r.dir.join("models/b.gguf").exists());
}

#[tokio::test]
async fn many_requests_at_once_load_each_model_once_and_answer_with_their_own() {
    let r = rig(3).await;
    let port = r.port;
    let all: Vec<_> = (0..12)
        .map(|i| {
            let m = ["a.gguf", "b.gguf", "c.gguf"][i % 3];
            tokio::spawn(async move { (m, ask(port, Some(m), None).await) })
        })
        .collect();
    for t in all {
        let (m, (status, text, model, code)) = t.await.unwrap();
        assert_eq!((status, text.as_str(), model.as_str()), (200, m, m), "{code}");
    }
    assert_eq!(r.made(), 2, "one extra engine for b and one for c");
    assert_eq!(*r.primary.starts.lock().unwrap(), vec!["a.gguf"]);
}

#[tokio::test]
async fn compare_keeps_one_model_in_memory() {
    let r = rig(2).await;
    chat(&r, "c.gguf").await;
    let lease = crate::v1_swap::acquire_single(&r.state, Some("b.gguf")).await.map_err(|_| "refused").unwrap();
    drop(lease);
    assert_eq!(r.model().await, "b.gguf");
    assert_eq!(r.extra(0).loaded(), None);
    assert_eq!(r.made(), 1);
}
