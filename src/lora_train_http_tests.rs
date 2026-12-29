//! The LoRA trainer routes over real HTTP (A24-LORAP1): the owner-only rules, the data preview, the estimate, a whole training with the
//! FAKE trainer (no model weights are read), pause, resume, stop, the checkpoints after a "restart", the adapters (list, export,
//! use, delete), the side-by-side answer, the shared busy state and the error shape. The real adapter files that `use` checks are tiny
//! synthetic ones written by the helpers of `native/lora_tests.rs`. Planted bugs (`BURITI_PLANT_A24_LORAP1=<n>`) and the test that must fail:
//!   31 the trainer paths are not classified as owner only   -> lan.rs `classify` test (and the network test of lan/http_tests.rs)
//!   32 the other jobs are not looked at before a start      -> a_training_makes_the_server_busy_for_chat_pictures_and_comparisons (the lora side: a comparison of models running)
//!   33 the chat swap is not refused during a training        -> a_training_makes_the_server_busy_for_chat_pictures_and_comparisons
//!   36 the error body has no `error` field                   -> errors_have_the_contract_shape
//!   37 the busy state of the training is never reported       -> a_training_makes_the_server_busy_for_chat_pictures_and_comparisons
//! (21 to 29, 34 and 35 are in `lora_job_tests.rs`, 1 to 9 in `lora_data_tests.rs`.)

use std::{
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    lora_job::{self, tests::Fake},
    native::model::lora_tests::{base_weights, write_base, F32},
    server::{router, AppState, Engines},
};

const TOKEN: &str = "tok-lora-train";
const KEY: &str = "key-lora-train";

/// An engine that is always ready and writes down what it is asked.
struct Rec {
    starts: Mutex<Vec<Vec<String>>>,
    keep: Mutex<Vec<String>>,
}

#[async_trait]
impl Engine for Rec {
    fn name(&self) -> &'static str {
        "rec"
    }
    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.starts.lock().unwrap().push(s.lora.iter().map(|e| e.path.clone()).collect());
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "ready", message: None }
    }
    async fn chat(&self, _r: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _r: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn apply_keep_alive(&self, keep: Option<crate::idle::KeepAlive>) {
        self.keep.lock().unwrap().push(format!("{keep:?}"));
    }
}

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
    state: Arc<AppState>,
    engine: Arc<Rec>,
    fake: Arc<Fake>,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(300)).build().unwrap()
}

async fn rig_with(steps: u64, step_ms: u64, real_adapter: bool) -> Rig {
    let dir = lora_job::tests::temp_home("http");
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    std::fs::create_dir_all(&paths.history).unwrap();
    let base = paths.models.join("base-qwen.gguf");
    write_base(&base_weights("qwen2", 7), F32, "qwen2", &base);
    std::fs::copy(&base, paths.models.join("other-gemma.gguf")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let rec = Arc::new(Rec { starts: Mutex::new(vec![]), keep: Mutex::new(vec![]) });
    let engine: Arc<dyn Engine> = rec.clone();
    let settings = Settings { engine_kind: "native".into(), model_path: base.display().to_string(), processor: "cpu".into(), ..Settings::default() };
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: TOKEN.into(),
        api_key: RwLock::new(KEY.into()),
        port,
    });
    let fake = Fake::with_adapter(steps, step_ms, real_adapter.then_some("qwen2"));
    lora_job::OVERRIDES.lock().unwrap().push((port, fake.clone()));
    let st = state.clone();
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(st)).await;
    });
    Rig { port, dir, state, engine: rec, fake }
}

async fn rig() -> Rig {
    rig_with(30, 4, false).await
}

impl Rig {
    async fn raw(&self, method: &str, path: &str, body: Option<Value>, remote: bool) -> (u16, reqwest::header::HeaderMap, Vec<u8>) {
        let url = format!("http://127.0.0.1:{}{path}", self.port);
        let mut r = if method == "GET" { client().get(url) } else { client().post(url) };
        r = r.header("X-Buriti-Token", TOKEN);
        if remote {
            r = r.header("x-buriti-remote", "1");
        }
        if let Some(b) = body {
            r = r.json(&b);
        }
        let resp = r.send().await.expect("request");
        let (code, headers) = (resp.status().as_u16(), resp.headers().clone());
        (code, headers, resp.bytes().await.unwrap().to_vec())
    }
    async fn call(&self, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
        let (c, _, b) = self.raw(method, &format!("/api{path}"), body, false).await;
        let t = String::from_utf8_lossy(&b).into_owned();
        (c, serde_json::from_str(&t).unwrap_or(Value::String(t)))
    }
    async fn get(&self, path: &str) -> Value {
        let (c, v) = self.call("GET", path, None).await;
        assert_eq!(c, 200, "{path}: {v}");
        v
    }
    async fn post_ok(&self, path: &str, body: Value) -> Value {
        let (c, v) = self.call("POST", path, Some(body)).await;
        assert_eq!(c, 200, "{path}: {v}");
        v
    }
    /// A data set of `n` prompt/answer lines, previewed; returns its id.
    async fn data(&self, n: usize) -> String {
        let text: Vec<String> = (0..n).map(|i| format!(r#"{{"prompt":"question {i}?","completion":"answer number {i}"}}"#)).collect();
        let v = self.post_ok("/lora/data/preview", json!({ "kind": "jsonl", "name": "qa.jsonl", "text": text.join("\n") })).await;
        v["data_id"].as_str().unwrap().to_string()
    }
    fn run_body(&self, data_id: &str) -> Value {
        json!({ "model": "base-qwen.gguf", "data_id": data_id, "mode": "fast", "name": "My adapter" })
    }
    async fn wait(&self, want: &[&str], secs: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.get("/lora/train/status").await;
            if want.contains(&s["state"].as_str().unwrap_or("")) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(secs), "the job did not reach {want:?}: {s}");
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    }
    async fn wait_step(&self, min: u64) {
        let t0 = Instant::now();
        loop {
            let s = self.get("/lora/train/status").await;
            if s["step"].as_u64().unwrap_or(0) >= min {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "step {min} not reached: {s}");
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    }
    async fn wait_picture(&self) {
        let t0 = Instant::now();
        loop {
            let s = self.get("/imagegen/status").await;
            if !matches!(s["state"].as_str(), Some("running") | Some("stopping")) {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(20), "the picture did not end: {s}");
            tokio::time::sleep(Duration::from_millis(15)).await;
        }
    }
}

const ALL_ROUTES: [(&str, &str); 19] = [
    ("POST", "/api/lora/join/plan"),
    ("POST", "/api/lora/join"),
    ("GET", "/api/lora/join/status"),
    ("POST", "/api/lora/join/cancel"),
    ("GET", "/api/lora/models"),
    ("POST", "/api/lora/data/preview"),
    ("POST", "/api/lora/estimate"),
    ("POST", "/api/lora/train/start"),
    ("GET", "/api/lora/train/status"),
    ("POST", "/api/lora/train/pause"),
    ("POST", "/api/lora/train/resume"),
    ("POST", "/api/lora/train/stop"),
    ("GET", "/api/lora/checkpoints"),
    ("POST", "/api/lora/checkpoints/delete"),
    ("GET", "/api/lora/adapters"),
    ("POST", "/api/lora/adapters/delete"),
    ("GET", "/api/lora/adapters/export"),
    ("POST", "/api/lora/adapters/use"),
    ("POST", "/api/lora/compare"),
];

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_trainer_routes_need_the_token_and_are_refused_for_a_device_of_the_network() {
    let r = rig().await;
    for (m, p) in ALL_ROUTES {
        let url = format!("http://127.0.0.1:{}{p}", r.port);
        let no_token = if m == "GET" { client().get(&url) } else { client().post(&url).json(&json!({})) };
        assert_eq!(no_token.send().await.unwrap().status().as_u16(), 401, "{p}: no token");
        // the header the network gate puts on a request from another device: refused with a code, and nothing changes
        let (c, _, b) = r.raw(m, p, if m == "GET" { None } else { Some(json!({ "kind": "jsonl", "text": "x", "id": "x" })) }, true).await;
        let t = String::from_utf8_lossy(&b).into_owned();
        assert_eq!(c, 403, "{m} {p} must be owner only: {t}");
        assert_eq!(crate::errcode::code_of(&t).as_deref(), Some("err_cmp_owner"), "{p}");
    }
    assert!(lora_job::current(r.port).is_none() && r.engine.keep.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_model_list_greys_what_the_trainer_cannot_use() {
    let r = rig().await;
    let v = r.get("/lora/models").await;
    let list = v.as_array().unwrap();
    assert_eq!(list.len(), 2, "{v}");
    let base = list.iter().find(|m| m["id"] == "base-qwen.gguf").unwrap();
    assert_eq!((base["ok"].as_bool(), base["arch"].as_str()), (Some(true), Some("qwen2")));
    assert!(base["size_bytes"].as_u64().unwrap() > 0);
    let other = list.iter().find(|m| m["id"] == "other-gemma.gguf").unwrap();
    assert_eq!((other["ok"].as_bool(), other["why_key"].as_str()), (Some(false), Some("lora_why_arch")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_preview_reads_each_kind_and_reports_the_counts_the_sample_and_the_warnings() {
    let r = rig().await;
    let lines: Vec<String> = (0..60).map(|i| format!(r#"{{"messages":[{{"role":"user","content":"Q{i}"}},{{"role":"assistant","content":"A{i}"}}]}}"#)).collect();
    let text = format!("{}\nnot json\n", lines.join("\n"));
    let v = r.post_ok("/lora/data/preview", json!({ "kind": "jsonl", "name": "chat.jsonl", "text": text })).await;
    assert_eq!((v["examples"].as_u64(), v["train"].as_u64(), v["valid"].as_u64()), (Some(60), Some(54), Some(6)), "{v}");
    assert_eq!(v["sample"].as_array().unwrap().len(), 5);
    assert_eq!(v["sample"][0]["prompt"], "Q0");
    assert!(v["tokens"].as_u64().unwrap() > 60 && v["tokens_estimated"] == true);
    let w = v["warnings"].as_array().unwrap();
    assert!(w.iter().any(|x| x["code"] == "bad_rows" && x["text_key"] == "lora_warn_bad_rows" && x["vars"]["n"] == 1), "{v}");
    assert!(!w.iter().any(|x| x["code"] == "few_examples"), "60 examples are enough");
    assert!(lora_job::find_dataset(r.port, v["data_id"].as_str().unwrap()).is_some());
    // csv
    let csv = "question,answer\n".to_string() + &(0..8).map(|i| format!("\"Q {i}, really?\",A{i}")).collect::<Vec<_>>().join("\n");
    let v = r.post_ok("/lora/data/preview", json!({ "kind": "csv", "name": "x.csv", "text": csv })).await;
    assert_eq!((v["examples"].as_u64(), v["valid"].as_u64()), (Some(8), Some(0)), "under 20 examples nothing is held out");
    assert_eq!(v["sample"][0]["prompt"], "Q 0, really?");
    assert!(v["warnings"].as_array().unwrap().iter().any(|x| x["code"] == "few_examples" && x["vars"]["n"] == 8));
    // text
    let words: String = (0..400).map(|i| format!("word{i}")).collect::<Vec<_>>().join(" ");
    let v = r.post_ok("/lora/data/preview", json!({ "kind": "text", "name": "a.txt", "text": words })).await;
    assert!(v["examples"].as_u64().unwrap() >= 1);
    // a body bigger than the 2 MB default of the server is accepted (the browser sends the whole file)
    let big: String = (0..65_000).map(|i| format!("a line number {i} with some words to make the body big. ")).collect();
    assert!(big.len() > 3_000_000);
    let v = r.post_ok("/lora/data/preview", json!({ "kind": "text", "name": "big.txt", "text": big })).await;
    assert!(v["examples"].as_u64().unwrap() > 100);
    // errors with codes
    let (c, e) = r.call("POST", "/lora/data/preview", Some(json!({ "kind": "tsv", "text": "a" }))).await;
    assert_eq!((c, e["code"].as_str()), (400, Some("err_lora_data_kind")), "{e}");
    let (c, e) = r.call("POST", "/lora/data/preview", Some(json!({ "kind": "jsonl", "text": "   " }))).await;
    assert_eq!((c, e["code"].as_str()), (400, Some("err_lora_data_empty")));
    let (c, e) = r.call("POST", "/lora/data/preview", Some(json!({ "kind": "jsonl", "text": "nothing\nuseful" }))).await;
    assert_eq!((c, e["code"].as_str()), (400, Some("err_lora_data_empty")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_preview_of_the_saved_chats_takes_the_ids_it_is_given() {
    let r = rig().await;
    let mk = |id: &str, q: &str, a: &str| crate::history::Chat {
        id: id.into(),
        custom_title: false,
        adapter: String::new(),
        title: q.into(),
        created: 1,
        updated: 1,
        messages: vec![
            crate::history::Message { role: "user".into(), content: q.into(), attachments: vec![] },
            crate::history::Message { role: "assistant".into(), content: a.into(), attachments: vec![] },
        ],
        model: String::new(),
    };
    let (a, b, c) = (HistoryStore::new_id(), HistoryStore::new_id(), HistoryStore::new_id());
    for (id, q) in [(&a, "first"), (&b, "second"), (&c, "third")] {
        r.state.history.save(&mk(id, q, &format!("answer to {q}"))).unwrap();
    }
    let all = r.post_ok("/lora/data/preview", json!({ "kind": "chats", "name": "chats", "all": true })).await;
    assert_eq!(all["examples"], 3, "{all}");
    // a list under another name (what the page sent until 0.9.6) must never mean "all the chats"
    for body in [json!({ "kind": "chats", "chat_ids": [a] }), json!({ "kind": "chats" }), json!({ "kind": "chats", "ids": [] })] {
        let (code, e) = r.call("POST", "/lora/data/preview", Some(body)).await;
        assert_eq!((code, e["code"].as_str()), (400, Some("err_lora_data_empty")), "{e}");
    }
    let two = r.post_ok("/lora/data/preview", json!({ "kind": "chats", "name": "chats", "ids": [a, c] })).await;
    assert_eq!(two["examples"], 2);
    let prompts: Vec<&str> = two["sample"].as_array().unwrap().iter().map(|s| s["prompt"].as_str().unwrap()).collect();
    assert!(prompts.contains(&"first") && prompts.contains(&"third") && !prompts.contains(&"second"), "{prompts:?}");
    let (code, e) = r.call("POST", "/lora/data/preview", Some(json!({ "kind": "chats", "ids": ["0000000000000000", "../x"] }))).await;
    assert_eq!((code, e["code"].as_str()), (400, Some("err_lora_data_empty")), "ids that do not exist give no examples, never a path");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_estimate_gives_time_memory_a_verdict_and_the_settings() {
    let r = rig().await;
    let d = r.data(80).await;
    let v = r.post_ok("/lora/estimate", json!({ "model": "base-qwen.gguf", "data_id": d, "mode": "balanced" })).await;
    assert!(v["seconds"].as_u64().unwrap() > 0 && v["mem_mb"].as_u64().unwrap() > 0, "{v}");
    assert_eq!(v["estimate"], true, "it says that it is an estimate");
    assert_eq!(v["verdict"]["level"], "ok");
    assert!(v["verdict"]["text_key"].as_str().unwrap().starts_with("lora_verdict_"));
    assert_eq!((v["settings"]["rank"].as_u64(), v["settings"]["epochs"].as_u64(), v["settings"]["ctx"].as_u64()), (Some(8), Some(2), Some(512)));
    assert_eq!(v["examples"], 80);
    // quality takes longer than fast; the advanced box overrides the mode
    let q = r.post_ok("/lora/estimate", json!({ "model": "base-qwen.gguf", "data_id": d, "mode": "quality" })).await;
    let f = r.post_ok("/lora/estimate", json!({ "model": "base-qwen.gguf", "data_id": d, "mode": "fast", "advanced": { "rank": 12, "epochs": 3 } })).await;
    assert!(q["seconds"].as_u64() > v["seconds"].as_u64());
    assert_eq!((f["settings"]["rank"].as_u64(), f["settings"]["epochs"].as_u64(), f["settings"]["alpha"].as_f64()), (Some(12), Some(3), Some(24.0)));
    // refusals with codes
    for (body, status, code) in [
        (json!({ "model": "base-qwen.gguf", "data_id": "0123456789abcdef", "mode": "fast" }), 404, "err_lora_data_gone"),
        (json!({ "model": "missing.gguf", "data_id": d, "mode": "fast" }), 404, "err_lora_model_missing"),
        (json!({ "model": "../base-qwen.gguf", "data_id": d, "mode": "fast" }), 404, "err_lora_model_missing"),
        (json!({ "model": "base-qwen.gguf", "data_id": d, "mode": "turbo" }), 400, "err_lora_mode"),
        (json!({ "model": "base-qwen.gguf", "data_id": d, "mode": "fast", "advanced": { "rank": 500 } }), 400, "err_lora_param"),
    ] {
        let (c, e) = r.call("POST", "/lora/estimate", Some(body.clone())).await;
        assert_eq!((c, e["code"].as_str()), (status, Some(code)), "{body}: {e}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_runs_reports_and_ends_with_an_adapter_that_can_be_exported_used_compared_and_deleted() {
    let r = rig_with(30, 4, true).await;
    let d = r.data(40).await;
    let (c, v) = r.call("POST", "/lora/train/start", Some(r.run_body(&d))).await;
    assert_eq!(c, 200, "{v}");
    assert!(lora_job::valid_id(v["job"].as_str().unwrap()));
    assert!(!r.engine.keep.lock().unwrap().is_empty(), "the chat model is unloaded before the training");
    assert!(r.engine.keep.lock().unwrap()[0].contains("For"), "{:?}", r.engine.keep.lock().unwrap());
    r.wait_step(3).await;
    let s = r.get("/lora/train/status").await;
    assert_eq!(s["state"], "running");
    assert_eq!(s["name"], "My adapter");
    assert!(s["steps"].as_u64().unwrap() > 0 && s["loss_train"].is_f64() && s["tokens_per_s"].as_f64().unwrap() > 0.0 && s["mem_mb"].as_u64().unwrap() > 0, "{s}");
    assert!(s["curve"].as_array().unwrap().len() >= 2, "{s}");
    let done = r.wait(&["done", "failed"], 30).await;
    assert_eq!(done["state"], "done", "{done}");
    let aid = done["adapter_id"].as_str().unwrap().to_string();
    // list
    let list = r.get("/lora/adapters").await;
    assert_eq!(list.as_array().unwrap().len(), 1);
    let a = &list[0];
    assert_eq!((a["id"].as_str(), a["name"].as_str(), a["base_name"].as_str(), a["active"].as_bool(), a["base_installed"].as_bool()), (Some(aid.as_str()), Some("My adapter"), Some("base-qwen.gguf"), Some(false), Some(true)), "{a}");
    assert!(a["size_bytes"].as_u64().unwrap() > 100 && a["base_sha256"].as_str().unwrap().len() == 64 && a["created"].as_u64().unwrap() > 1_700_000_000 && a["settings"]["rank"] == 4, "{a}");
    // the data stays only in the work folder that the end of the job deleted
    assert!(lora_job::list_checkpoints(&r.dir).is_empty());
    // export
    let (c, h, b) = r.raw("GET", &format!("/api/lora/adapters/export?id={aid}&format=gguf"), None, false).await;
    assert_eq!(c, 200);
    assert_eq!(&b[..4], b"GGUF", "a real GGUF file");
    assert!(h["content-disposition"].to_str().unwrap().contains("My-adapter.gguf"), "{h:?}");
    let (c, h, b) = r.raw("GET", &format!("/api/lora/adapters/export?id={aid}&format=peft"), None, false).await;
    assert_eq!((c, h["content-type"].to_str().unwrap(), b.as_slice()), (200, "application/zip", &b"PK-fake-zip"[..]));
    for (q, code) in [(format!("id={aid}&format=onnx"), 400u16), ("id=0123456789abcdef&format=gguf".to_string(), 404), ("id=../x&format=gguf".to_string(), 404)] {
        let (c, _, _) = r.raw("GET", &format!("/api/lora/adapters/export?{q}"), None, false).await;
        assert_eq!(c, code, "{q}");
    }
    // use: the chat uses it (the engine restarts with the file), and none takes it out; the adapters the person added stay
    let own = r.dir.join("own.gguf");
    std::fs::copy(r.dir.join("adapters").join(&aid).join("adapter.gguf"), &own).unwrap();
    r.state.settings.write().await.lora.push(crate::config::LoraEntry { path: own.display().to_string(), scale: 0.5 });
    let used = r.post_ok("/lora/adapters/use", json!({ "id": aid })).await;
    assert_eq!(used["restarted"], true, "{used}");
    let in_use: Vec<String> = r.state.settings.read().await.lora.iter().map(|e| e.path.clone()).collect();
    assert_eq!(in_use.len(), 2);
    assert!(in_use[0] == own.display().to_string() && in_use[1].ends_with("adapter.gguf") && in_use[1].contains(&aid), "{in_use:?}");
    assert_eq!(r.engine.starts.lock().unwrap().last().unwrap().len(), 2, "the engine restarted with both adapters");
    assert_eq!(r.get("/lora/adapters").await[0]["active"], true);
    r.post_ok("/lora/adapters/use", json!({ "id": null })).await;
    let in_use: Vec<String> = r.state.settings.read().await.lora.iter().map(|e| e.path.clone()).collect();
    assert_eq!(in_use, vec![own.display().to_string()], "only the trained adapter goes out");
    let (c, e) = r.call("POST", "/lora/adapters/use", Some(json!({ "id": "0123456789abcdef" }))).await;
    assert_eq!((c, e["code"].as_str()), (404, Some("err_lora_adapter_missing")));
    // with another model selected the refusal says that the adapter belongs to another model
    let another = r.dir.join("another.gguf");
    write_base(&base_weights("llama", 7), F32, "llama", &another);
    let selected = std::mem::replace(&mut r.state.settings.write().await.model_path, another.display().to_string());
    let (c, e) = r.call("POST", "/lora/adapters/use", Some(json!({ "id": aid }))).await;
    assert_eq!((c, e["code"].as_str()), (400, Some("err_teach_adapter_base")), "{e}");
    r.state.settings.write().await.model_path = selected;
    // compare: the same question to both, one after the other
    let v = r.post_ok("/lora/compare", json!({ "id": aid, "prompt": "Hello there" })).await;
    assert_eq!((v["base"].as_str(), v["adapted"].as_str()), (Some("base says: Hello there"), Some("adapted says: Hello there")));
    assert!(!lora_job::is_busy(r.port), "the comparison is over");
    let (c, e) = r.call("POST", "/lora/compare", Some(json!({ "id": aid, "prompt": "" }))).await;
    assert_eq!((c, e["code"].as_str()), (400, Some("err_lora_prompt")));
    let (c, e) = r.call("POST", "/lora/compare", Some(json!({ "id": "0123456789abcdef", "prompt": "x" }))).await;
    assert_eq!((c, e["code"].as_str()), (404, Some("err_lora_adapter_missing")));
    // delete: the file is gone and the adapter is not in the settings any more
    r.post_ok("/lora/adapters/use", json!({ "id": aid })).await;
    r.post_ok("/lora/adapters/delete", json!({ "id": aid })).await;
    assert!(r.get("/lora/adapters").await.as_array().unwrap().is_empty());
    assert!(!r.dir.join("adapters").join(&aid).exists(), "the adapter folder must be gone");
    assert!(r.state.settings.read().await.lora.iter().all(|e| !e.path.contains(&aid)), "a deleted adapter must not stay in the settings");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn pause_resume_stop_and_the_checkpoints_after_a_restart() {
    let r = rig_with(200, 5, false).await;
    let d = r.data(30).await;
    r.post_ok("/lora/train/start", r.run_body(&d)).await;
    r.wait_step(8).await;
    r.post_ok("/lora/train/pause", json!({})).await;
    let s = r.wait(&["paused", "cancelled"], 10).await;
    assert_eq!(s["state"], "paused", "{s}");
    let at = s["step"].as_u64().unwrap();
    let cks = r.get("/lora/checkpoints").await;
    assert_eq!(cks.as_array().unwrap().len(), 1, "{cks}");
    assert_eq!(cks[0]["name"], "My adapter");
    assert!(cks[0]["size_bytes"].as_u64().unwrap() > 0);
    // resume the paused job
    let v = r.post_ok("/lora/train/resume", json!({})).await;
    assert!(lora_job::valid_id(v["job"].as_str().unwrap()));
    r.wait_step(at + 5).await;
    assert_eq!(r.get("/lora/train/status").await["state"], "running");
    assert!(r.fake.starts.lock().unwrap().last().copied().unwrap() >= 8, "{:?}", r.fake.starts.lock().unwrap());
    // stop: a checkpoint is kept
    r.post_ok("/lora/train/stop", json!({})).await;
    let s = r.wait(&["cancelled"], 10).await;
    assert!(s["step"].as_u64().unwrap() < 200);
    assert_eq!(r.get("/lora/checkpoints").await.as_array().unwrap().len(), 1);
    // "close the app": the registry of the job is empty, the checkpoint folder is what is left
    lora_job::forget(r.port);
    let idle = r.get("/lora/train/status").await;
    assert_eq!((idle["state"].as_str(), idle["checkpoints"].as_u64()), (Some("idle"), Some(1)), "{idle}");
    let ck_id = r.get("/lora/checkpoints").await[0]["checkpoint_id"].as_str().unwrap().to_string();
    let (c, e) = r.call("POST", "/lora/train/resume", Some(json!({ "checkpoint_id": "0000000000000000" }))).await;
    assert_eq!((c, e["code"].as_str()), (404, Some("err_lora_checkpoint")));
    let v = r.post_ok("/lora/train/resume", json!({ "checkpoint_id": ck_id })).await;
    assert_eq!(v["job"], ck_id.as_str());
    r.wait(&["running"], 10).await;
    r.post_ok("/lora/train/stop", json!({})).await;
    r.wait(&["cancelled"], 10).await;
    // delete the checkpoint
    let (c, _) = r.call("POST", "/lora/checkpoints/delete", Some(json!({ "checkpoint_id": ck_id }))).await;
    assert_eq!(c, 200);
    assert!(r.get("/lora/checkpoints").await.as_array().unwrap().is_empty());
    let (c, e) = r.call("POST", "/lora/checkpoints/delete", Some(json!({ "checkpoint_id": ck_id }))).await;
    assert_eq!((c, e["code"].as_str()), (404, Some("err_lora_checkpoint")));
    // nothing running: pause says so with a code
    let (c, e) = r.call("POST", "/lora/train/pause", Some(json!({}))).await;
    assert_eq!((c, e["code"].as_str()), (409, Some("err_lora_not_running")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_makes_the_server_busy_for_chat_pictures_and_comparisons() {
    let r = rig_with(400, 5, true).await;
    let d = r.data(30).await;
    // a picture model that is installed, with the fake picture engine, so that the only reason to refuse is the training
    crate::imagegen::tests::OVERRIDES.lock().unwrap().push((r.port, Some(Arc::new(crate::imagegen::FakeBackend { step_ms: 100 }))));
    crate::imagegen::api::RAM_OVERRIDE.lock().unwrap().push((r.port, 64_000, Some(60_000)));
    let e = &crate::imagegen::catalog::TEST_ENTRY;
    let dir = crate::imagegen::catalog::folder_of(&r.state.paths.models, e.id);
    std::fs::create_dir_all(&dir).unwrap();
    for f in e.files {
        std::fs::write(dir.join(f.name), b"x").unwrap();
    }
    let pic = json!({ "model": "test-tiny", "prompt": "a small red house", "steps": 2, "size": "256x256" });
    // no training: a picture is accepted
    let (c, v) = r.call("POST", "/imagegen/generate", Some(pic.clone())).await;
    assert_eq!(c, 200, "{v}");
    r.wait_picture().await;

    r.post_ok("/lora/train/start", r.run_body(&d)).await;
    r.wait_step(2).await;
    // a second training
    let (c, e) = r.call("POST", "/lora/train/start", Some(r.run_body(&d))).await;
    assert_eq!((c, e["code"].as_str()), (409, Some("err_lora_busy")), "{e}");
    // the chat answers busy instead of loading a model on top of the training
    let url = format!("http://127.0.0.1:{}/v1/chat/completions", r.port);
    let resp = client().post(url).header("Authorization", format!("Bearer {KEY}")).json(&json!({ "model": "buriti", "messages": [{ "role": "user", "content": "hi" }] })).send().await.unwrap();
    let (code, body) = (resp.status().as_u16(), resp.text().await.unwrap());
    assert_eq!(code, 409, "the chat must be refused during a training: {body}");
    assert!(body.contains("lora_training"), "{body}");
    // pictures
    let (c, e) = r.call("POST", "/imagegen/generate", Some(pic.clone())).await;
    let text = e.as_str().map(str::to_string).unwrap_or_else(|| e.to_string());
    assert_eq!((c, crate::errcode::code_of(&text)), (409, Some("err_img_busy".to_string())), "a picture must wait for the training: {e}");
    // a comparison of two models
    let (c, e) = r.call("POST", "/compare/run", Some(json!({ "model_a": "base-qwen.gguf", "model_b": "other-gemma.gguf", "prompt": "hi" }))).await;
    assert_eq!(c, 409, "{e}");
    r.post_ok("/lora/train/stop", json!({})).await;
    r.wait(&["cancelled"], 10).await;
    // free again: the picture is accepted
    let (c, v) = r.call("POST", "/imagegen/generate", Some(pic.clone())).await;
    assert_eq!(c, 200, "{v}");
    r.wait_picture().await;
    // the other way round: a training does not start while a picture is being made
    let slow = json!({ "model": "test-tiny", "prompt": "a small red house", "steps": 8, "size": "256x256" });
    let (c, v) = r.call("POST", "/imagegen/generate", Some(slow)).await;
    assert_eq!(c, 200, "{v}");
    let (c, e) = r.call("POST", "/lora/train/start", Some(r.run_body(&d))).await;
    assert_eq!((c, e["code"].as_str()), (409, Some("err_lora_busy_other")), "a training must wait for the picture: {e}");
    assert!(lora_job::current(r.port).is_some_and(|j| !j.is_active()), "nothing new was started");
    r.call("POST", "/imagegen/stop", Some(json!({}))).await;
    r.wait_picture().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_training_that_does_not_fit_is_refused_before_anything_starts() {
    let r = rig().await;
    let d = r.data(40).await;
    r.fake.huge_memory.store(true, std::sync::atomic::Ordering::SeqCst);
    let (c, e) = r.call("POST", "/lora/train/start", Some(r.run_body(&d))).await;
    assert_eq!((c, e["code"].as_str()), (400, Some("err_lora_nofit")), "{e}");
    assert_eq!(e["args"].as_array().unwrap().len(), 2, "the numbers come with the message: {e}");
    assert!(lora_job::current(r.port).is_none() && !lora_job::is_busy(r.port));
    assert!(r.engine.keep.lock().unwrap().is_empty(), "the chat model stays loaded when the training is refused");
    let work = r.dir.join("lora-work");
    assert!(!work.exists() || std::fs::read_dir(&work).map(|d| d.count()).unwrap_or(0) == 0, "nothing was written");
    let v = r.post_ok("/lora/estimate", json!({ "model": "base-qwen.gguf", "data_id": d, "mode": "balanced" })).await;
    assert_eq!(v["verdict"]["level"], "no");
    // a name is needed
    r.fake.huge_memory.store(false, std::sync::atomic::Ordering::SeqCst);
    let (c, e) = r.call("POST", "/lora/train/start", Some(json!({ "model": "base-qwen.gguf", "data_id": d, "mode": "fast", "name": "  " }))).await;
    assert_eq!((c, e["code"].as_str()), (400, Some("err_lora_name")));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn errors_have_the_contract_shape() {
    let r = rig().await;
    let (c, _, b) = r.raw("POST", "/api/lora/train/start", Some(json!({ "model": "nope.gguf", "data_id": "x", "mode": "fast", "name": "n" })), false).await;
    assert_eq!(c, 404);
    let v: Value = serde_json::from_slice(&b).expect("the error body is JSON");
    assert_eq!(v["code"], "err_lora_model_missing");
    assert!(v["error"].as_str().is_some_and(|s| s.contains("nope.gguf")), "the contract's `error` field: {v}");
    assert_eq!(v["error"], v["en"], "`error` is the English text");
    assert!(v["args"].is_array());
    // the page decodes it with the same code as every other error
    assert_eq!(crate::errcode::code_of(&String::from_utf8_lossy(&b)).as_deref(), Some("err_lora_model_missing"));
}
