//! Tests of the "Help us" battery: the golden comparison and the report (pure), and the job through the real routes with a FAKE engine
//! (no model is loaded): the whole run and its report, a stop at each safe point, the restore of the user's settings, the refusals
//! (`err_hm_*`), redaction. `BURITI_PLANT_B1=<n>` plants a defect in the real code (see `helpme::plant`): the tests named in the comments
//! below must fail with it.

use std::{
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::{golden, report::*};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    report::Private,
    server::{router, AppState, Engines, Shared},
};

pub static WAIT_MS: Mutex<Vec<(u16, u64)>> = Mutex::new(Vec::new());

const TOKEN: &str = "tok-secret-1234567890";
const KEY: &str = "testkey-secret-0987654321";

// ------------------------------------------------------------------------------------------------ pure: goldens

#[test]
fn every_golden_file_is_embedded_and_parses() {
    let dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tools/fixtures/models");
    let on_disk = std::fs::read_dir(dir).unwrap().flatten().filter(|e| e.file_name().to_string_lossy().starts_with("golden-")).count();
    assert_eq!(on_disk, super::golden_table::RAW.len(), "a golden file is missing from golden_table.rs (or one was removed)");
    assert_eq!(golden::all().len(), on_disk, "every embedded golden parses");
    assert!(golden::by_sha("74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db").is_some(), "Qwen 2.5 0.5B Q4_K_M");
    assert_eq!(golden::by_size(491_400_032).len(), 1);
}

#[test]
fn the_fixed_prompts_are_the_three_of_the_ci() {
    let f = golden::fixed();
    assert_eq!((f.n_tokens, f.top_logprobs), (24, 5));
    assert_eq!(f.prompts.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(), ["capital", "code", "pt"]);
}

#[test]
fn the_token_identity_is_the_one_of_the_goldens() {
    // first 8 hex characters of the SHA-256 of the bytes ("a" -> ca978112...)
    assert_eq!(golden::key_of(b"a"), "ca978112");
    let choice = json!({ "logprobs": { "content": [{ "token": "a", "logprob": -0.123456, "bytes": [97], "top_logprobs": [{ "token": "a", "logprob": -0.123456, "bytes": [97] }, { "token": "b", "logprob": -2.0, "bytes": [98] }] }] } });
    let t = golden::tokens_of_choice(&choice);
    assert_eq!((t[0].k.as_str(), t[0].lp, t[0].top.len()), ("ca978112", -0.1235, 2));
}

fn runs_of(g: &golden::Golden) -> Vec<(String, Vec<golden::Tok>)> {
    g.prompts.iter().map(|p| (p.id.clone(), p.tokens.clone())).collect()
}

#[test]
fn the_comparison_says_same_late_and_early_like_the_ci_report() {
    let g = golden::by_sha("74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db").unwrap();
    let runs = runs_of(g);
    let (cmps, v) = golden::compare_run(g, &runs, 24);
    assert_eq!((v, cmps.len()), ("same", 3), "a run equal to the golden");
    // a different token late in one prompt
    let mut late = runs.clone();
    let n = late[0].1.len();
    late[0].1[n - 2].k = "deadbeef".into();
    let (c, v) = golden::compare_run(g, &late, 24);
    assert_eq!(v, "diverges late");
    assert_eq!(c[0].first_divergence, Some(n - 2));
    // and early
    let mut early = runs.clone();
    early[1].1[1].k = "deadbeef".into();
    assert_eq!(golden::compare_run(g, &early, 24).1, "diverges early");
    // a run that stopped earlier than the golden is a divergence too (at its length; the CI tool's rule calls it late because the divergence is
    // in the second half of the SHORTER continuation, the same as tools/ci-models.js)
    let mut short = runs.clone();
    short[2].1.truncate(3);
    let (c, v) = golden::compare_run(g, &short, 24);
    assert_eq!((v, c[2].first_divergence), ("diverges late", Some(3)));
}

// ------------------------------------------------------------------------------------------------ pure: the report

// The fake private values are assembled at run time: the public export refuses a source file that contains a literal local path or e-mail.
fn win_home() -> String {
    ["C:", "Users", "someone"].join("\\")
}

fn unix_home() -> String {
    ["", "home", "someone"].join("/")
}

fn mail() -> String {
    ["someone", "example.com"].join("@")
}

fn private() -> Private {
    Private { secrets: vec![TOKEN.into(), KEY.into()], dirs: vec![win_home(), unix_home()], names: vec!["someone".into(), "OFFICEPC".into()] }
}

#[test]
fn the_report_never_carries_paths_names_secrets_addresses_or_mail() {
    let mut r = Report::new();
    r.header.push(format!("Options: {KEY}"));
    r.section("machine").lines.push(format!("Data folder: {}\\AppData\\Roaming\\Buriti\\buriti-data and {}/.config/Buriti", win_home(), unix_home()));
    r.section("models").items.push(Item { status: Status::Fail, name: "load".into(), detail: format!("could not open {}/models/x.gguf for {} from 192.168.1.20 token={TOKEN} on OFFICEPC", unix_home(), mail()), group: Some("m.gguf".into()) });
    r.final_state = "done".into();
    let p = private();
    let txt = render_txt(&r, &p, false);
    let js = render_json(&r, &p, false).to_string();
    let users_dir = ["C:", "Users"].join("\\");
    for bad in ["someone", "OFFICEPC", "192.168.1.20", TOKEN, KEY, "example.com", users_dir.as_str()] {
        assert!(!txt.contains(bad), "the text leaks {bad:?}:\n{txt}");
        assert!(!js.contains(bad), "the JSON leaks {bad:?}");
    }
    assert!(txt.contains("x.gguf") && txt.contains("Not covered:") && txt.starts_with(BEGIN) && txt.trim_end().ends_with(END));
    assert!(txt.contains("PASS 0  FAIL 1  FINDING 0  SKIPPED 0"));
}

#[test]
fn a_section_is_as_bad_as_its_worst_item_and_the_counts_add_up() {
    let mut r = Report::new();
    let item = |status| Item { status, name: "x".into(), detail: String::new(), group: None };
    for s in [Status::Pass, Status::Skipped, Status::Finding] {
        r.section("api").items.push(item(s));
    }
    assert_eq!(r.sections.iter().find(|s| s.id == "api").unwrap().status(), Some(Status::Finding));
    r.section("api").items.push(item(Status::Fail));
    assert_eq!(r.sections.iter().find(|s| s.id == "api").unwrap().status(), Some(Status::Fail));
    assert_eq!(r.counts(), [1, 1, 1, 1]);
    assert!(render_txt(&r, &private(), true).contains("PARTIAL"));
    assert!(render_txt(&r, &private(), false).contains("## 3. Local API  [FAIL]"));
    assert!(render_txt(&r, &private(), false).contains("## 4. GPU  [not run]"));
}

#[test]
fn the_date_is_utc_iso() {
    assert_eq!(utc_iso(0), "1970-01-01T00:00:00Z");
    assert_eq!(utc_iso(1_700_000_000), "2023-11-14T22:13:20Z");
    assert_eq!(utc_iso(951_782_400), "2000-02-29T00:00:00Z");
}

// ------------------------------------------------------------------------------------------------ the job with a fake engine

struct Fake {
    state: Mutex<&'static str>,
    started: Mutex<Vec<Settings>>,
    /// milliseconds a start takes before the engine is ready
    start_ms: AtomicU64,
    /// milliseconds between two generated tokens
    token_ms: AtomicU64,
    chats: AtomicUsize,
}

#[async_trait]
impl Engine for Arc<Fake> {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, s: &Settings) -> Result<(), String> {
        self.started.lock().unwrap().push(s.clone());
        *self.state.lock().unwrap() = "starting";
        let me = self.clone();
        let ms = self.start_ms.load(Ordering::SeqCst);
        tokio::spawn(async move {
            tokio::time::sleep(Duration::from_millis(ms)).await;
            let mut st = me.state.lock().unwrap();
            if *st == "starting" {
                *st = "ready";
            }
        });
        Ok(())
    }
    async fn stop(&self) {
        *self.state.lock().unwrap() = "stopped";
    }
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: *self.state.lock().unwrap(), message: None }
    }
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        self.chats.fetch_add(1, Ordering::SeqCst);
        let n = req.max_tokens.unwrap_or(24).min(30) as usize;
        let seed: usize = req.messages.last().map(|m| m.content.bytes().map(|b| b as usize).sum()).unwrap_or(0) % 5;
        let delay = self.token_ms.load(Ordering::SeqCst);
        let want = req.sampling.logprobs;
        let prompt_tokens = req.messages.iter().map(|m| m.content.len() / 4 + 1).sum::<usize>();
        let items: Vec<usize> = (0..=n).collect();
        let s = stream::unfold(items.into_iter(), move |mut it| async move {
            let i = it.next()?;
            if delay > 0 {
                tokio::time::sleep(Duration::from_millis(delay)).await;
            }
            let chunk = if i < n {
                let tok = format!("t{}", (seed + i) % 5);
                let mut choice = json!({ "index": 0, "delta": { "content": tok }, "finish_reason": null });
                if let Some(top) = want {
                    let alts: Vec<Value> = (0..top.max(1)).map(|k| json!({ "token": format!("a{k}"), "logprob": -1.0 - k as f64, "bytes": format!("a{k}").as_bytes() })).collect();
                    choice["logprobs"] = json!({ "content": [{ "token": tok, "logprob": -0.1 * (i as f64 + 1.0), "bytes": tok.as_bytes(), "top_logprobs": alts }] });
                }
                json!({ "choices": [choice] })
            } else {
                json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "length" }], "usage": { "prompt_tokens": prompt_tokens, "completion_tokens": n, "total_tokens": prompt_tokens + n } })
            };
            let mut text = format!("data: {chunk}\n\n");
            if i == n {
                text.push_str("data: [DONE]\n\n");
            }
            Some((Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(Bytes::from(text)), it))
        });
        Ok(Box::pin(s))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    st: Shared,
    fake: Arc<Fake>,
    dir: std::path::PathBuf,
    http: reqwest::Client,
}

impl Drop for Rig {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn user_settings() -> Settings {
    // what the user had before the battery: a model loaded, other processor, idle unload on, a big context
    Settings { engine_kind: "native".into(), model: "users-own.gguf".into(), processor: "auto".into(), idle_unload: "5".into(), ctx_size: 4096, kv_type: "q8_0".into(), ..Settings::default() }
}

async fn rig() -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-helpme-test-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake { state: Mutex::new("ready"), started: Mutex::new(vec![]), start_ms: AtomicU64::new(20), token_ms: AtomicU64::new(0), chats: AtomicUsize::new(0) });
    let engine: Arc<dyn Engine> = Arc::new(fake.clone());
    let st: Shared = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(user_settings()),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: TOKEN.into(),
        api_key: RwLock::new(KEY.into()),
        port,
    });
    let app = router(st.clone());
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    WAIT_MS.lock().unwrap().push((port, 50));
    Rig { port, st, fake, dir, http: reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(120)).build().unwrap() }
}

impl Rig {
    fn add_model(&self, name: &str) {
        let mut body = b"GGUF".to_vec();
        body.extend_from_slice(&[0u8; 4096]);
        std::fs::write(self.dir.join("models").join(name), body).unwrap();
    }
    async fn get(&self, path: &str) -> (u16, String) {
        let r = self.http.get(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap();
        (r.status().as_u16(), r.text().await.unwrap())
    }
    async fn post(&self, path: &str, body: Value) -> (u16, Value) {
        let r = self.http.post(format!("http://127.0.0.1:{}/api{path}", self.port)).header("X-Buriti-Token", TOKEN).json(&body).send().await.unwrap();
        let status = r.status().as_u16();
        let t = r.text().await.unwrap();
        (status, serde_json::from_str(&t).unwrap_or(Value::String(t)))
    }
    async fn status(&self) -> Value {
        serde_json::from_str(&self.get("/helpme/status").await.1).unwrap()
    }
    async fn wait_state(&self, want: &[&str], secs: u64) -> Value {
        let t0 = Instant::now();
        loop {
            let s = self.status().await;
            if want.contains(&s["state"].as_str().unwrap_or("")) {
                return s;
            }
            assert!(t0.elapsed() < Duration::from_secs(secs), "the job did not reach {want:?} in {secs} s; status: {s}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    async fn wait_log(&self, needle: &str, secs: u64) {
        let t0 = Instant::now();
        loop {
            let s = self.status().await;
            if s["log_tail"].as_array().is_some_and(|a| a.iter().any(|l| l.as_str().is_some_and(|l| l.contains(needle)))) {
                return;
            }
            assert!(t0.elapsed() < Duration::from_secs(secs), "never saw {needle:?} in the log; status: {s}");
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }
    async fn settings_json(&self) -> Value {
        serde_json::to_value(&*self.st.settings.read().await).unwrap()
    }
}

fn code_of(body: &Value) -> String {
    let t = body.as_str().map(str::to_string).unwrap_or_else(|| body.to_string());
    crate::errcode::code_of(&t).unwrap_or_default()
}

// refusals ---------------------------------------------------------------------------------------

/// Fails with `BURITI_PLANT_B1=4` (a start with nothing to test is accepted).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn start_with_no_model_is_refused_and_nothing_changes() {
    let r = rig().await;
    let before = r.settings_json().await;
    let (s, b) = r.post("/helpme/start", json!({})).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_no_model"), "{b}");
    let (s, b) = r.post("/helpme/start", json!({ "models": [], "download": [], "llama": true, "gpu": true })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_no_model"), "the other checkboxes do not make a model: {b}");
    assert_eq!(r.status().await["state"], "idle");
    assert_eq!(r.settings_json().await, before);
    assert_eq!(r.fake.started.lock().unwrap().len(), 0, "no engine was started");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn unknown_models_and_a_full_disk_are_refused_with_codes() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    let (s, b) = r.post("/helpme/start", json!({ "models": ["../../etc/passwd"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    let (s, b) = r.post("/helpme/start", json!({ "download": ["no-such-model"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    // a model that is not small is not offered
    let big = crate::catalog::CATALOG.iter().find(|e| e.size > super::plan::DOWNLOAD_MAX_BYTES && !e.embedding).unwrap();
    let (s, b) = r.post("/helpme/start", json!({ "download": [big.id] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    // 100 MB free is not enough for a 491 MB download
    r.st.downloads.set_free_space_fn(Arc::new(|_| Some(100 * 1024 * 1024)));
    let (s, b) = r.post("/helpme/start", json!({ "download": ["qwen2.5-0.5b"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_disk"), "{b}");
    assert_eq!(r.fake.started.lock().unwrap().len(), 0);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_plan_lists_what_the_modal_needs() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    let (s, t) = r.get("/helpme/plan").await;
    assert_eq!(s, 200);
    let p: Value = serde_json::from_str(&t).unwrap();
    assert!(p["machine"]["os"].is_string() && p["machine"]["cores"].as_u64().unwrap() >= 1 && p["machine"]["ram_mb"].as_u64().unwrap() > 0, "{p}");
    assert!(p["machine"]["gpus"].is_array() && p["gpu_available"].is_boolean() && p["running"] == false);
    let inst = p["models"]["installed"].as_array().unwrap();
    assert_eq!(inst.len(), 1, "{p}");
    assert_eq!((inst[0]["id"].as_str(), inst[0]["file"].as_str()), (Some("tiny.gguf"), Some("tiny.gguf")));
    assert!(["fits", "tight", "nofit", "unknown"].contains(&inst[0]["fits"].as_str().unwrap()));
    assert_eq!(inst[0]["has_golden"], false);
    let dl = p["models"]["downloadable"].as_array().unwrap();
    assert!(!dl.is_empty() && dl.len() <= 16);
    assert!(dl.iter().all(|m| m["size_mb"].as_u64().unwrap() <= 2700 && m["installed"] == false), "only small models");
    let firsts: Vec<bool> = dl.iter().map(|m| m["has_golden"].as_bool().unwrap()).collect();
    assert!(firsts.windows(2).all(|w| w[0] >= w[1]), "models with a golden come first: {firsts:?}");
    assert_eq!(p["llama"]["installed"], false);
    assert!(p["est_minutes"]["base"].is_u64() && p["est_minutes"]["per_model"].is_u64() && p["est_minutes"]["llama"].is_u64() && p["est_minutes"]["gpu"].is_u64());
    assert_eq!(p["current_model"], "users-own.gguf", "the loaded model is named, so the modal can say it will be unloaded");
}

// the whole run ----------------------------------------------------------------------------------

/// Fails with `BURITI_PLANT_B1=2` (the user's settings are not put back) and, for the redaction checks, with `=3`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_whole_battery_runs_restores_the_settings_and_writes_a_clean_report() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    let before = r.settings_json().await;
    let disk_before = std::fs::read(r.dir.join("settings.json")).ok();
    let (s, b) = r.post("/helpme/start", json!({ "models": ["tiny.gguf"], "llama": false, "gpu": false })).await;
    assert_eq!(s, 200, "{b}");
    assert!(b["job_id"].is_string());
    let st = r.wait_state(&["done", "failed", "stopped"], 120).await;
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["models"][0]["name"], "tiny.gguf");
    assert_eq!(st["can_stop"], false);

    // the engine was started for the battery with the battery's settings, in memory only
    let started = r.fake.started.lock().unwrap().clone();
    assert_eq!(started.len(), 1, "one model, one load");
    let s0 = &started[0];
    assert_eq!((s0.engine_kind.as_str(), s0.processor.as_str(), s0.model.as_str(), s0.idle_unload.as_str()), ("native", "cpu", "tiny.gguf", "never"));
    assert_eq!(s0.ctx_size, 4096, "the rest of the user's settings is kept");
    // ... and the user's settings are back, the engine is stopped, nothing was written to the settings file
    assert_eq!(r.settings_json().await, before, "the settings are as the user had them");
    assert_eq!(*r.fake.state.lock().unwrap(), "stopped");
    assert_eq!(std::fs::read(r.dir.join("settings.json")).ok(), disk_before, "the saved settings file was never touched");
    assert!(std::fs::read_dir(std::env::temp_dir()).unwrap().flatten().all(|e| !e.file_name().to_string_lossy().starts_with(&format!("buriti-helpme-{}", st["job_id"].as_str().unwrap()))), "the scratch folder is gone");

    // the report
    let (s, txt) = r.get("/helpme/report?format=txt").await;
    assert_eq!(s, 200);
    for want in [
        "=== BURITI-HELPME-REPORT v1 BEGIN ===",
        "Buriti version:",
        "## 1. Machine",
        "## 2. Models",
        "-- model: tiny.gguf",
        "load: ready in",
        "prompt 'capital'",
        "prompt 'code'",
        "prompt 'pt'",
        "no golden is recorded for this file",
        "repeat run: every prompt gave the identical continuation",
        "speed:",
        "memory after unload",
        "GET /v1/models",
        "POST /v1/chat/completions (streamed)",
        "## 6. Summary",
        "Final state: done",
        "was unloaded for the battery and was NOT loaded again",
        "Not covered:",
        "nothing was sent by the program",
        "=== BURITI-HELPME-REPORT v1 END ===",
    ] {
        assert!(txt.contains(want), "the report lacks {want:?}:\n{txt}");
    }
    // the sections of the steps that were not asked for say so
    assert!(txt.contains("## 4. GPU  [not run]") && txt.contains("## 5. Comparison with llama.cpp  [not run]"), "{txt}");
    // nothing private: not the folder of this test (the models folder, the data folder), not the token, not the key
    let dir = r.dir.display().to_string();
    for bad in [dir.as_str(), TOKEN, KEY] {
        assert!(!txt.contains(bad), "the report leaks {bad:?}:\n{txt}");
    }
    let (_, js) = r.get("/helpme/report?format=json").await;
    let j: Value = serde_json::from_str(&js).unwrap();
    assert_eq!(j["schema"], "buriti-helpme-report/1");
    assert_eq!(j["partial"], false);
    assert!(j["counts"]["pass"].as_u64().unwrap() > 5);
    for bad in [dir.as_str(), TOKEN, KEY] {
        assert!(!js.contains(bad), "the JSON leaks {bad:?}");
    }
    // download=1 gives a file name with the date
    let resp = r.http.get(format!("http://127.0.0.1:{}/api/helpme/report?format=txt&download=1", r.port)).header("X-Buriti-Token", TOKEN).send().await.unwrap();
    let cd = resp.headers().get("content-disposition").unwrap().to_str().unwrap().to_string();
    assert!(cd.starts_with("attachment; filename=buriti-report-20") && cd.ends_with(".txt"), "{cd}");
    // the status log never shows secrets either
    assert!(!st.to_string().contains(KEY) && !st.to_string().contains(TOKEN));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_report_asks_nothing_before_a_job_and_the_status_is_idle() {
    let r = rig().await;
    let (s, b) = r.get("/helpme/report").await;
    assert_eq!(s, 404);
    assert_eq!(crate::errcode::code_of(&b).as_deref(), Some("err_hm_no_job"));
    let st = r.status().await;
    assert_eq!((st["state"].as_str(), st["can_stop"].as_bool()), (Some("idle"), Some(false)));
    let (s, b) = r.post("/helpme/stop", json!({})).await;
    assert_eq!((s, b["state"].as_str()), (200, Some("idle")));
}

// stop at every safe point -----------------------------------------------------------------------

async fn stopped_cleanly(r: &Rig, before: &Value, within: u64) -> Value {
    let (s, b) = r.post("/helpme/stop", json!({})).await;
    assert_eq!((s, b["state"].as_str()), (200, Some("stopping")), "{b}");
    let st = r.wait_state(&["stopped", "done", "failed"], within).await;
    assert_eq!(st["state"], "stopped", "{st}");
    assert_eq!(&r.settings_json().await, before, "the user's settings are back after a stop");
    assert_eq!(*r.fake.state.lock().unwrap(), "stopped", "the engine is unloaded after a stop");
    let (_, txt) = r.get("/helpme/report").await;
    assert!(txt.contains("Final state: stopped by the user"), "{txt}");
    assert!(txt.contains("was unloaded for the battery and was NOT loaded again"), "the report says the model is not reloaded");
    st
}

/// Fails with `BURITI_PLANT_B1=1` (a stop is ignored).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_during_the_load_ends_the_job_and_gives_the_settings_back() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    r.fake.start_ms.store(120_000, Ordering::SeqCst); // the load never ends by itself
    let before = r.settings_json().await;
    let (s, _) = r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await;
    assert_eq!(s, 200);
    r.wait_log("Step: Model tiny.gguf", 30).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let t0 = Instant::now();
    stopped_cleanly(&r, &before, 15).await;
    assert!(t0.elapsed() < Duration::from_secs(10), "a stop is honoured at once, not after the load");
}

/// Fails with `BURITI_PLANT_B1=1`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_during_an_answer_closes_the_request_and_unloads() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    r.fake.token_ms.store(2_000, Ordering::SeqCst); // an answer takes a minute
    let before = r.settings_json().await;
    r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await;
    let t0 = Instant::now();
    while r.fake.chats.load(Ordering::SeqCst) == 0 {
        assert!(t0.elapsed() < Duration::from_secs(60), "the first prompt never reached the engine");
        tokio::time::sleep(Duration::from_millis(50)).await;
    }
    let t1 = Instant::now();
    stopped_cleanly(&r, &before, 15).await;
    assert!(t1.elapsed() < Duration::from_secs(10), "the stop did not wait for the answer");
}

/// Fails with `BURITI_PLANT_B1=1`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_during_the_memory_wait_ends_it_at_once() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    WAIT_MS.lock().unwrap().retain(|(p, _)| *p != r.port);
    WAIT_MS.lock().unwrap().push((r.port, 600_000)); // the pause after unloading would last ten minutes
    let before = r.settings_json().await;
    r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await;
    r.wait_log("Unloading tiny.gguf", 60).await;
    let t = Instant::now();
    let st = stopped_cleanly(&r, &before, 15).await;
    assert!(t.elapsed() < Duration::from_secs(10));
    assert_eq!(st["state"], "stopped");
}

/// A second start while a job runs is refused; after the job ends a new one is accepted.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn only_one_job_at_a_time() {
    let r = rig().await;
    r.add_model("tiny.gguf");
    r.fake.token_ms.store(1_000, Ordering::SeqCst);
    let before = r.settings_json().await;
    assert_eq!(r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await.0, 200);
    let (s, b) = r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (409, "err_hm_busy"), "{b}");
    stopped_cleanly(&r, &before, 20).await;
    r.fake.token_ms.store(0, Ordering::SeqCst);
    let (s, b) = r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await;
    assert_eq!(s, 200, "a new job after the old one ended: {b}");
    r.wait_state(&["done", "failed", "stopped"], 120).await;
}
