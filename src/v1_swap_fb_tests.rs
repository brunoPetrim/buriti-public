//! m25 (D203 follow-up, ROADMAP item 15): a model swap by name through `/v1` starts the engine the same way the Settings page does
//! (the built-in engine may fall back to llama.cpp, visibly), waits for the engine that really serves, and the `fit`, `parallel` and
//! `lora` routes describe that engine and not the saved one. Scripted fake engines only: no real llama.cpp is ever started.

use std::{
    sync::{Arc, Mutex},
    time::Duration,
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    errcode,
    history::HistoryStore,
    server::{router, AppState, Engines, Shared},
};

struct Eng {
    label: &'static str,
    state: Mutex<(&'static str, Option<String>)>,
    model: Mutex<String>,
    starts: Mutex<Vec<String>>,
    /// models this engine refuses at load, as "not supported" (the built-in engine does that for an unknown architecture)
    refuse: Mutex<Vec<String>>,
}

impl Eng {
    fn new(label: &'static str) -> Arc<Eng> {
        Arc::new(Eng { label, state: Mutex::new(("stopped", None)), model: Mutex::new(String::new()), starts: Mutex::new(vec![]), refuse: Mutex::new(vec![]) })
    }
    fn starts(&self) -> Vec<String> {
        self.starts.lock().unwrap().clone()
    }
}

fn arch_err() -> String {
    errcode::coded("err_arch", &["mamba"], "Architecture 'mamba' is not supported by the own engine yet. Use the llama.cpp engine.")
}

#[async_trait]
impl Engine for Arc<Eng> {
    fn name(&self) -> &'static str {
        self.label
    }
    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.starts.lock().unwrap().push(s.model.clone());
        *self.model.lock().unwrap() = s.model.clone();
        *self.state.lock().unwrap() = ("starting", None);
        let refuses = self.refuse.lock().unwrap().contains(&s.model);
        let me = self.clone();
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(80)).await;
            let mut st = me.state.lock().unwrap();
            if st.0 == "starting" {
                *st = if refuses { ("error", Some(arch_err())) } else { ("ready", None) };
            }
        });
        Ok(())
    }
    async fn stop(&self) {
        *self.state.lock().unwrap() = ("stopped", None);
    }
    async fn status(&self) -> EngineStatus {
        let s = self.state.lock().unwrap().clone();
        EngineStatus { state: s.0, message: s.1 }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        if self.state.lock().unwrap().0 != "ready" {
            return Err("not loaded".into());
        }
        let text = format!("{}:{}", self.label, self.model.lock().unwrap());
        let s = stream::once(async move {
            let c = json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": "stop" }] });
            Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(format!("data: {c}\n\ndata: [DONE]\n\n")))
        });
        Ok(Box::pin(s))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

const MAGIC: &[u8] = b"GGUF\x03\0\0\0\0\0\0\0\0\0\0\0";

struct Rig {
    port: u16,
    native: Arc<Eng>,
    llama: Arc<Eng>,
    state: Shared,
    dir: std::path::PathBuf,
    /// a catalog file the built-in engine is known not to run (`native_state == "no"`)
    catalog_no: String,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

async fn rig(llama_installed: bool) -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-swapfb-{}-{}", std::process::id(), HistoryStore::new_id()));
    let models = dir.join("models");
    std::fs::create_dir_all(&models).unwrap();
    let catalog_no = crate::catalog::CATALOG
        .iter()
        .find(|e| crate::catalog::native_state(e) == "no" && !e.embedding && !e.rerank && crate::config::valid_model_name(e.file) && !crate::split::is_later_shard(e.file))
        .expect("a catalog entry the built-in engine does not run")
        .file
        .to_string();
    // since 2026-12-13 every non-split entry of the catalog is at least experimental, so the "no" entry may be the first shard of a split model: write every shard of its group
    let mut files: Vec<String> = vec!["a.gguf".to_string(), "b.gguf".to_string(), catalog_no.clone()];
    if let Some(all) = crate::split::names_of(&catalog_no) {
        files.extend(all);
    }
    for f in files {
        std::fs::write(models.join(f), MAGIC).unwrap();
    }
    let paths = Paths { home: dir.clone(), models, engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    if llama_installed {
        std::fs::create_dir_all(&paths.engine_dir).unwrap();
        std::fs::write(paths.engine_binary(), b"not a real program, never run").unwrap();
    }
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let (native, llama) = (Eng::new("native"), Eng::new("llama"));
    native.refuse.lock().unwrap().push("b.gguf".into());
    let settings = Settings { model: "a.gguf".into(), engine_kind: "native".into(), processor: "cpu".into(), ..Settings::default() };
    native.start(&settings).await.unwrap();
    tokio::time::sleep(Duration::from_millis(150)).await;
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: Arc::new(llama.clone()), native: Arc::new(native.clone()) },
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
    Rig { port, native, llama, state, dir, catalog_no }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(60)).no_proxy().build().unwrap()
}

/// `(status, answer text, error code, error message)` of a non-stream chat request.
async fn chat(r: &Rig, model: Option<&str>) -> (u16, String, String, String) {
    let mut b = json!({ "messages": [{ "role": "user", "content": "hi" }], "stream": false });
    if let Some(m) = model {
        b["model"] = json!(m);
    }
    let resp = client().post(format!("http://127.0.0.1:{}/v1/chat/completions", r.port)).header("Authorization", "Bearer testkey").json(&b).send().await.unwrap();
    let status = resp.status().as_u16();
    let v: Value = resp.json().await.unwrap();
    let s = |p: &Value| p.as_str().unwrap_or("").to_string();
    (status, s(&v["choices"][0]["message"]["content"]), s(&v["error"]["code"]), s(&v["error"]["message"]))
}

async fn api(r: &Rig, path: &str) -> Value {
    let resp = client().get(format!("http://127.0.0.1:{}{path}", r.port)).header("X-Buriti-Token", "t").send().await.unwrap();
    let text = resp.text().await.unwrap();
    serde_json::from_str(&text).unwrap_or_else(|e| panic!("{path}: not JSON ({e}): {text}"))
}

/// What the three routes say about the engine, in the order fit, parallel, lora.
async fn engines_reported(r: &Rig) -> [String; 3] {
    let s = |v: &Value| v.as_str().unwrap_or("?").to_string();
    [s(&api(r, "/api/fit?model=a.gguf").await["engine"]), s(&api(r, "/api/parallel").await["engine"]), s(&api(r, "/api/lora").await["engine"])]
}

fn all(kind: &str) -> [String; 3] {
    [kind.to_string(), kind.to_string(), kind.to_string()]
}

#[tokio::test]
async fn a_swap_to_a_model_the_catalog_says_the_builtin_engine_does_not_run_is_served_by_llama_cpp() {
    let r = rig(true).await;
    assert_eq!(engines_reported(&r).await, all("native"));
    let (st, text, code, _) = chat(&r, Some(&r.catalog_no)).await;
    assert_eq!((st, text.as_str(), code.as_str()), (200, format!("llama:{}", r.catalog_no).as_str(), ""), "served by llama.cpp");
    assert!(!r.native.starts().contains(&r.catalog_no), "the built-in engine is not even tried for it: {:?}", r.native.starts());
    // the saved choice is untouched; the routes describe the engine that serves
    assert_eq!(r.state.settings.read().await.engine_kind, "native");
    assert_eq!(engines_reported(&r).await, all("llama"));
    // back to a model the built-in engine runs: it serves again and the routes follow
    let (st, text, _, _) = chat(&r, Some("a.gguf")).await;
    assert_eq!((st, text.as_str()), (200, "native:a.gguf"));
    assert_eq!(engines_reported(&r).await, all("native"));
    assert!(r.llama.starts().len() == 1, "llama.cpp started once: {:?}", r.llama.starts());
}

#[tokio::test]
async fn a_swap_to_a_model_the_builtin_engine_refuses_at_load_falls_back_instead_of_failing() {
    let r = rig(true).await;
    let (st, text, code, msg) = chat(&r, Some("b.gguf")).await;
    assert_eq!((st, text.as_str(), code.as_str()), (200, "llama:b.gguf", ""), "{msg}");
    assert!(r.native.starts().contains(&"b.gguf".to_string()), "the built-in engine was tried first");
    assert_eq!(r.state.settings.read().await.model, "b.gguf");
    assert_eq!(engines_reported(&r).await, all("llama"));
    // a plain request now goes to llama.cpp too
    let (st, text, _, _) = chat(&r, None).await;
    assert_eq!((st, text.as_str()), (200, "llama:b.gguf"));
}

#[tokio::test]
async fn without_llama_cpp_the_swap_fails_with_the_install_message_and_restores_the_previous_model() {
    let r = rig(false).await;
    let (st, _, code, msg) = chat(&r, Some("b.gguf")).await;
    assert_eq!((st, code.as_str()), (502, "model_load_failed"), "{msg}");
    assert!(msg.contains("llama.cpp is not installed") && msg.contains("previous one was restored"), "{msg}");
    assert!(r.llama.starts().is_empty(), "nothing is started or downloaded for llama.cpp");
    assert_eq!(r.state.settings.read().await.model, "a.gguf");
    let (st, text, _, _) = chat(&r, None).await;
    assert_eq!((st, text.as_str()), (200, "native:a.gguf"), "the previous model serves again");
    assert_eq!(engines_reported(&r).await, all("native"));
}

/// The three routes on their own (no swap involved): they follow the engine in use, whatever started the fall back. Fails if any of
/// them reads the saved engine kind.
#[tokio::test]
async fn fit_parallel_and_lora_describe_the_engine_in_use_not_the_saved_one() {
    let r = rig(true).await;
    let mut s = r.state.settings.read().await.clone();
    s.model = r.catalog_no.clone();
    *r.state.settings.write().await = s.clone();
    crate::fallback::start(&r.state.engines, &r.state.paths, &s).await.unwrap();
    assert_eq!(s.engine_kind, "native");
    tokio::time::sleep(Duration::from_millis(100)).await;
    let [fit, parallel, lora] = engines_reported(&r).await;
    assert_eq!((fit.as_str(), parallel.as_str(), lora.as_str()), ("llama", "llama", "llama"));
    // the own-engine-only parts of the plans are gone: no 8-bit cache and no dedicated autocomplete reserve are promised for llama.cpp
    let f = api(&r, "/api/fit?model=a.gguf").await;
    assert_eq!(f["engine"], "llama");
    // the preview override of the form still wins over the engine in use
    let f = api(&r, "/api/fit?model=a.gguf&engine=native").await;
    assert_eq!(f["engine"], "native");
    // the lora route says the adapters would be checked by llama.cpp's rules, and no CPU fall back note of the own engine
    let l = api(&r, "/api/lora").await;
    assert_eq!((l["engine"].as_str(), l["cpu_fallback"].as_bool()), (Some("llama"), Some(false)));
    crate::fallback::clear(&r.state.engines);
    assert_eq!(engines_reported(&r).await, all("native"));
}

/// n2: a swap is judged on the engine that will serve the NEW model, not on the saved one. Fails when `swap_fit_context` reads the saved
/// kind again (`BURITI_PLANT_N2=1`).
#[tokio::test]
async fn a_swap_is_judged_on_the_engine_that_will_serve_the_new_model() {
    use super::{swap_fit_context, Target};
    use crate::fit::EngineKind;
    let r = rig(true).await;
    let cur = r.state.settings.read().await.clone();
    assert_eq!(cur.engine_kind, "native");
    let target = |m: &str| Target { model: m.to_string(), path: r.state.paths.models.join(m), mlx: false };
    // the catalog says the built-in engine does not run it: llama.cpp will, so llama.cpp's memory rules apply
    let fc = swap_fit_context(&r.state, &cur, &target(&r.catalog_no)).await;
    assert!(matches!(fc.engine, EngineKind::Llama { .. }), "{:?}", fc.engine);
    assert_eq!(fc.settings.engine_kind, "llama");
    // a model the built-in engine runs stays on the built-in engine
    let fc = swap_fit_context(&r.state, &cur, &target("a.gguf")).await;
    assert_eq!(fc.engine, EngineKind::Native);
    // the same without llama.cpp installed: the swap will fail with the install message, and the model is still not a built-in one
    let r2 = rig(false).await;
    let cur2 = r2.state.settings.read().await.clone();
    let fc = swap_fit_context(&r2.state, &cur2, &Target { model: r2.catalog_no.clone(), path: r2.state.paths.models.join(&r2.catalog_no), mlx: false }).await;
    assert!(matches!(fc.engine, EngineKind::Llama { .. }));
    // while a fall back is in force for the model being replaced, a model the built-in engine runs is judged on the built-in engine
    let mut s = cur.clone();
    s.model = r.catalog_no.clone();
    *r.state.settings.write().await = s.clone();
    crate::fallback::start(&r.state.engines, &r.state.paths, &s).await.unwrap();
    tokio::time::sleep(Duration::from_millis(100)).await;
    assert_eq!(crate::fallback::active_kind(&r.state.engines, &s.engine_kind, &s), "llama");
    let fc = swap_fit_context(&r.state, &s, &target("a.gguf")).await;
    assert_eq!(fc.engine, EngineKind::Native, "the old model's fall back says nothing about the new one");
    // a saved llama.cpp choice always means llama.cpp
    let mut l = cur.clone();
    l.engine_kind = "llama".into();
    let fc = swap_fit_context(&r.state, &l, &target("a.gguf")).await;
    assert!(matches!(fc.engine, EngineKind::Llama { .. }));
}
