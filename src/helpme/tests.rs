//! Tests of the "Help us" battery: the golden comparison and the report (pure), and the job through the real routes with a FAKE engine
//! (no model is loaded): the whole run and its report, a stop at each safe point, the restore of the user's settings, the refusals
//! (`err_hm_*`), redaction. `BURITI_PLANT_B1=<n>` plants a defect in the real code (see `helpme::plant`): the tests named in the comments
//! below must fail with it.

use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::stream;
use serde_json::{json, Value};
use tokio::sync::RwLock;

mod keep_tests;
mod video_tests;

use super::{golden, report::*};
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    report::Private,
    server::{router, AppState, Engines, Shared},
};

pub static WAIT_MS: Mutex<Vec<(u16, u64)>> = Mutex::new(Vec::new());
/// Per server port: does the MLX gate say "supported" (`helpme::mlx_ok`)? A port that is not listed asks the real gate.
pub static MLX_PORTS: Mutex<Vec<(u16, bool)>> = Mutex::new(Vec::new());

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

#[test]
fn a_second_numerical_family_is_accepted_only_when_it_matches_every_prompt() {
    // Qwen3 0.6B Q4_K_M: Linux ARM64, macOS and the generic path flip a near-tie of prompt 'capital' at token 13 (2026-12-25)
    // Round a76: the files are being recorded again with the plain first choice, and a file recorded again carries no alternate until one
    // is derived again from a run (`tools/ci-models.js adopt` moves the old ones to `stale_alternatives`). So this test takes the alternate of
    // the real file only while the file still has one; the same scenarios on a made-up file are in `golden_alt_tests.rs`, always.
    let g = golden::by_sha("ac2d97712095a558e31573f62f466a3f9d93990898b0ec79d7c974c1780d524a").unwrap();
    // the recorded answer is the main golden: same, and no family is named
    let (_, v, fam) = golden::compare_run_family(g, &runs_of(g), 24);
    assert_eq!((v, fam.is_none()), ("same", true));
    let Some(alt) = g.alternatives.first() else { return };
    // the prompts the alternate lists, the main answer for the others
    let alt_runs: Vec<(String, Vec<golden::Tok>)> = g.prompts.iter().map(|m| (m.id.clone(), alt.prompts.iter().find(|p| p.id == m.id).map_or(m.tokens.clone(), |p| p.tokens.clone()))).collect();
    assert_eq!(alt_runs.len(), 3);
    // the main golden alone calls it a divergence (this is what the CI reported as a finding)
    assert!(golden::compare_run(g, &alt_runs, 24).1.starts_with("diverges"));
    let (cmps, v, fam) = golden::compare_run_family(g, &alt_runs, 24);
    assert_eq!((v, cmps.len()), ("same", 3));
    assert_eq!(fam.map(|a| a.family.as_str()), Some(alt.family.as_str()));
    // one changed token in the second family's run: it equals neither, so it stays a finding
    let mut bad = alt_runs.clone();
    bad[1].1[5].k = "deadbeef".into();
    let (_, v, fam) = golden::compare_run_family(g, &bad, 24);
    assert_ne!(v, "same");
    assert!(fam.is_none());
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
    /// every answer differs from the one before (a model that is not deterministic)
    vary: AtomicBool,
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
        let call = self.chats.fetch_add(1, Ordering::SeqCst);
        let n = req.max_tokens.unwrap_or(24).min(30) as usize;
        let seed: usize = (req.messages.last().map(|m| m.content.bytes().map(|b| b as usize).sum::<usize>()).unwrap_or(0) + if self.vary.load(Ordering::SeqCst) { call } else { 0 }) % 5;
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
                    // as a real engine asked for the plain first choice (round a76): the token is the first of its own list of choices
                    let lp = -0.1 * (i as f64 + 1.0);
                    let alts: Vec<Value> = (0..top.max(1))
                        .map(|k| if k == 0 { json!({ "token": tok, "logprob": lp, "bytes": tok.as_bytes() }) } else { json!({ "token": format!("a{k}"), "logprob": lp - 1.0 - k as f64, "bytes": format!("a{k}").as_bytes() }) })
                        .collect();
                    choice["logprobs"] = json!({ "content": [{ "token": tok, "logprob": lp, "bytes": tok.as_bytes(), "top_logprobs": alts }] });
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
    let fake = Arc::new(Fake { state: Mutex::new("ready"), started: Mutex::new(vec![]), start_ms: AtomicU64::new(20), token_ms: AtomicU64::new(0), chats: AtomicUsize::new(0), vary: AtomicBool::new(false) });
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
    // the speed step takes an installed model: without one it does not make a model either, and the plan says so to the page
    let (s, b) = r.post("/helpme/start", json!({ "speed": true })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_no_model"), "{b}");
    let plan: Value = serde_json::from_str(&r.get("/helpme/plan").await.1).unwrap();
    assert_eq!(plan["speed"]["available"], false, "{}", plan["speed"]);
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
    let big = crate::catalog::CATALOG.iter().find(|e| e.size > super::plan::DOWNLOAD_HARD_MAX_BYTES && !e.embedding).unwrap();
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
    assert!(!dl.is_empty() && dl.len() <= super::plan::DOWNLOAD_LIST_MAX);
    assert!(dl.iter().all(|m| m["size_mb"].as_u64().unwrap() <= super::plan::DOWNLOAD_HARD_MAX_BYTES / 1_048_576 && m["installed"] == false), "only small models");
    let firsts: Vec<bool> = dl.iter().map(|m| m["has_golden"].as_bool().unwrap()).collect();
    assert!(firsts.windows(2).all(|w| w[0] >= w[1]), "models with a golden come first: {firsts:?}");
    assert_eq!(p["llama"]["installed"], false);
    assert!(p["est_minutes"]["base"].is_u64() && p["est_minutes"]["per_model"].is_u64() && p["est_minutes"]["llama"].is_u64() && p["est_minutes"]["gpu"].is_u64());
    assert_eq!(p["current_model"], "users-own.gguf", "the loaded model is named, so the modal can say it will be unloaded");
}

/// Since 2026-12-22 the download list of the battery offers the models the own engine only TRIES (experimental) as well as the verified ones,
/// so that someone with another machine can validate them; the plan marks them. Fails with `BURITI_PLANT_B1=9` (experimental models left out).
#[test]
fn experimental_models_are_offered_to_the_battery_and_marked() {
    use crate::catalog;
    // any experimental model that fits the size cut (Nanbeige was the example until it left the experimental list on 2026-12-31)
    let nanbeige = catalog::CATALOG.iter().find(|e| catalog::native_state(e) == "experimental" && super::plan::battery_candidate(e, 16384)).expect("an experimental model that the battery offers");
    assert_eq!(catalog::native_state(nanbeige), "experimental", "the premise of this test");
    assert!(super::plan::battery_candidate(nanbeige, 16384), "an experimental model that fits the size cut is offered");
    assert!(!super::plan::battery_candidate(nanbeige, 1024) || super::plan::is_recent(nanbeige), "the size cut still applies to it");
    // a model of the catalog that the own engine does not try at all is never offered
    let ming = catalog::CATALOG.iter().filter(|e| !catalog::own_engine_tries(e)).count();
    assert!(catalog::CATALOG.iter().filter(|e| !catalog::own_engine_tries(e)).all(|e| !super::plan::battery_candidate(e, 65536)), "{ming} llama.cpp-only entries");
    // verified models are still offered
    let verified = catalog::CATALOG.iter().find(|e| e.native && e.size < 1_500_000_000 && !e.embedding && !e.rerank && catalog::parts_for(e.id).is_none() && catalog::mmproj_for(e.id).is_none()).expect("a small verified model");
    assert!(super::plan::battery_candidate(verified, 16384), "{}", verified.id);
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

// ------------------------------------------------------------------------------------------------ the download list and the MLX step

fn find_item<'a>(js: &'a Value, section: &str, name: &str) -> Option<&'a Value> {
    js["sections"].as_array()?.iter().find(|s| s["id"] == section)?["items"].as_array()?.iter().find(|i| i["name"].as_str().is_some_and(|n| n == name || n.starts_with(name)))
}

impl Rig {
    /// Says what the MLX gate answers for this server (the real gate says "no" off macOS).
    fn mlx_gate(&self, on: bool) {
        MLX_PORTS.lock().unwrap().push((self.port, on));
    }
    /// A tiny 4-bit MLX folder `models/mlx/<folder>` (the synthetic folder of the hfmodel tests, copied), with or without its tokenizer.
    fn add_mlx(&self, folder: &str, with_tokenizer: bool) {
        use crate::hfmodel::{testkit::write_text, testkit_model::*, testkit_tok::toy_tokenizer_json};
        let spec = TinySpec { vocab: 320, ..spec_qwen3() };
        let d = mlx_dir_with(&spec, 3, 32, &Extra { bits: 4, ..Default::default() }, &|_| {}, &|_| {}).expect("fixture");
        write_text(&d.path, "tokenizer.json", &toy_tokenizer_json(44, &[("<|endoftext|>", true), ("<|im_start|>", true), ("<|im_end|>", true)]));
        let dest = self.dir.join("models").join("mlx").join(folder);
        std::fs::create_dir_all(&dest).unwrap();
        for e in std::fs::read_dir(&d.path).unwrap().flatten() {
            if e.path().is_file() && (with_tokenizer || e.file_name() != "tokenizer.json") {
                std::fs::copy(e.path(), dest.join(e.file_name())).unwrap();
            }
        }
    }
    async fn report_json(&self) -> Value {
        serde_json::from_str(&self.get("/helpme/report?format=json").await.1).unwrap()
    }
}

/// Fails with `BURITI_PLANT_B1=8` (the recent models get no special place).
#[test]
fn the_download_cut_grows_with_the_memory_and_the_recent_models_are_always_offered() {
    use super::plan::{is_recent, offerable, size_cap_bytes, DOWNLOAD_HARD_MAX_BYTES, DOWNLOAD_MAX_BYTES, RECENT_IDS};
    assert_eq!(size_cap_bytes(2048), DOWNLOAD_MAX_BYTES, "a small computer keeps the small cut");
    assert!(size_cap_bytes(16 * 1024) > DOWNLOAD_MAX_BYTES && size_cap_bytes(16 * 1024) <= DOWNLOAD_HARD_MAX_BYTES);
    assert_eq!(size_cap_bytes(1_000_000), DOWNLOAD_HARD_MAX_BYTES, "never above the hard cut");
    for id in RECENT_IDS {
        let e = crate::catalog::find(id).unwrap_or_else(|| panic!("RECENT_IDS names {id}, which is not in the catalog"));
        assert!(is_recent(e), "{id} is recent");
        assert!(offerable(e, 4096), "{id} is offered even on a computer with 4 GB");
    }
    // a model above the small cut that is not recent: offered only when the memory is large
    let mid = crate::catalog::CATALOG.iter().find(|e| e.size > DOWNLOAD_MAX_BYTES + 100_000_000 && e.size < 6_000_000_000 && !is_recent(e) && !e.embedding && !e.rerank).expect("a mid-sized catalog model");
    assert!(!offerable(mid, 4096), "{} is too big for 4 GB", mid.id);
    assert!(offerable(mid, 65_536), "{} is offered with 64 GB", mid.id);
    // never an embedding model, a reranker or a huge file
    let huge = crate::catalog::CATALOG.iter().find(|e| e.size > DOWNLOAD_HARD_MAX_BYTES && !e.embedding).unwrap();
    assert!(!offerable(huge, 1_000_000));
    let emb = crate::catalog::CATALOG.iter().find(|e| e.embedding).unwrap();
    assert!(!offerable(emb, 65_536));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_plan_lists_mlx_folders_only_where_the_gate_allows() {
    let r = rig().await;
    r.add_mlx("tiny-mlx", true);
    r.mlx_gate(false);
    let p: Value = serde_json::from_str(&r.get("/helpme/plan").await.1).unwrap();
    assert_eq!((p["mlx"]["supported"].as_bool(), p["mlx"]["reason_code"].as_str()), (Some(false), Some("err_mlx_platform")), "{p}");
    assert_eq!((p["mlx"]["installed"].as_array().unwrap().len(), p["mlx"]["downloadable"].as_array().unwrap().len()), (0, 0), "nothing to offer where MLX cannot run");
    // with the gate open the folder is listed, with its size and the memory verdict, and it can be chosen
    MLX_PORTS.lock().unwrap().retain(|(p, _)| *p != r.port);
    r.mlx_gate(true);
    let p: Value = serde_json::from_str(&r.get("/helpme/plan").await.1).unwrap();
    assert_eq!(p["mlx"]["supported"], true);
    let inst = p["mlx"]["installed"].as_array().unwrap();
    assert_eq!(inst.len(), 1, "{p}");
    assert_eq!(inst[0]["id"], "mlx/tiny-mlx");
    assert!(["fits", "tight", "nofit", "unknown"].contains(&inst[0]["fits"].as_str().unwrap()));
    assert!(inst[0]["size_mb"].is_u64() && inst[0]["has_golden"] == false);
    for d in p["mlx"]["downloadable"].as_array().unwrap() {
        assert!(d["id"].is_string() && d["size_mb"].is_u64() && d["installed"] == false, "{d}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn where_mlx_cannot_run_the_step_says_so_and_nothing_is_loaded() {
    // Fails with BURITI_PLANT_B1=5 (the gate is ignored: no SKIPPED line)
    let r = rig().await;
    r.add_model("tiny.gguf");
    r.mlx_gate(false);
    // an MLX id is refused where MLX cannot run
    let (s, b) = r.post("/helpme/start", json!({ "mlx": ["mlx/tiny-mlx"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    let (s, b) = r.post("/helpme/start", json!({ "mlx_download": ["qwen3-0.6b-4bit"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    assert_eq!(r.status().await["state"], "idle");
    // a battery without MLX still carries the SKIPPED line with the reason
    r.post("/helpme/start", json!({ "models": ["tiny.gguf"] })).await;
    let st = r.wait_state(&["done", "failed", "stopped"], 120).await;
    assert_eq!(st["state"], "done", "{st}");
    let js = r.report_json().await;
    let it = find_item(&js, "mlx", "MLX folders").unwrap_or_else(|| panic!("no MLX line in the report: {js}"));
    assert_eq!(it["status"], "SKIPPED");
    assert!(it["detail"].as_str().unwrap().contains("err_mlx_platform"), "{it}");
    assert_eq!(r.fake.started.lock().unwrap().len(), 1, "only the GGUF model was loaded");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_mlx_folder_goes_through_the_whole_step_and_the_settings_come_back() {
    // Fails with BURITI_PLANT_B1=2 (settings not restored) and =3 (the report is not redacted)
    let r = rig().await;
    r.add_mlx("tiny-mlx", true);
    r.mlx_gate(true);
    let before = r.settings_json().await;
    let (s, b) = r.post("/helpme/start", json!({ "mlx": ["mlx/tiny-mlx"] })).await;
    assert_eq!(s, 200, "{b}");
    let st = r.wait_state(&["done", "failed", "stopped"], 120).await;
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(st["models"][0]["name"], "mlx/tiny-mlx");
    assert_eq!(st["models"][0]["state"], "done");
    let started = r.fake.started.lock().unwrap().clone();
    assert_eq!(started.len(), 1);
    assert_eq!((started[0].engine_kind.as_str(), started[0].processor.as_str(), started[0].model.as_str(), started[0].model_path.as_str(), started[0].idle_unload.as_str()), ("native", "cpu", "mlx/tiny-mlx", "", "never"));
    assert_eq!(r.settings_json().await, before, "the settings are as the user had them");
    assert_eq!(*r.fake.state.lock().unwrap(), "stopped");
    let (_, txt) = r.get("/helpme/report?format=txt").await;
    for want in [
        "## 2b. MLX folders  [",
        "-- model: mlx/tiny-mlx",
        "Gate: MLX models are supported on this system.",
        "inspection: architecture qwen3",
        "config.json declares 4 bits, group size 32",
        "load: ready in",
        "prompt 'capital': ",
        "prompt 'code': ",
        "prompt 'pt': ",
        "no golden is recorded for MLX folders",
        "repeat run: every prompt gave the identical continuation",
        "speed:",
        "memory after unload",
        "Final state: done",
    ] {
        assert!(txt.contains(want), "the report lacks {want:?}:\n{txt}");
    }
    let dir = r.dir.display().to_string();
    for bad in [dir.as_str(), TOKEN, KEY] {
        assert!(!txt.contains(bad), "the report leaks {bad:?}:\n{txt}");
    }
    let js = r.report_json().await;
    assert_eq!(find_item(&js, "mlx", "inspection").unwrap()["status"], "PASS");
    // with no GGUF model, the local API checks run on this MLX folder (ROADMAP 102 b); the rig's fake engine does not honour keep_alive 0, so that
    // one item is the only failure the rig can produce there
    assert_eq!(find_item(&js, "api", "GET /v1/models").expect("the API checks ran on the MLX folder")["status"], "PASS", "{js}");
    // the four doors ran too (without the command line: the executable of a test is not the program)
    assert_eq!(find_item(&js, "api", "the same question gives the same text").expect("the four doors ran")["status"], "PASS", "{js}");
    let failed: Vec<String> = js["sections"].as_array().unwrap().iter().flat_map(|s| s["items"].as_array().cloned().unwrap_or_default()).filter(|i| i["status"] == "FAIL").map(|i| i["name"].as_str().unwrap_or("").to_string()).collect();
    assert!(failed.iter().all(|n| n.starts_with("keep_alive 0")), "unexpected failures: {failed:?}");
}

/// Fails with `BURITI_PLANT_B1=6` (a difference between the two runs is hidden).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_mlx_folder_that_answers_differently_twice_is_a_fail() {
    let r = rig().await;
    r.add_mlx("tiny-mlx", true);
    r.mlx_gate(true);
    r.fake.vary.store(true, Ordering::SeqCst);
    r.post("/helpme/start", json!({ "mlx": ["mlx/tiny-mlx"] })).await;
    let st = r.wait_state(&["done", "failed", "stopped"], 120).await;
    assert_eq!(st["state"], "done", "{st}");
    let js = r.report_json().await;
    let it = find_item(&js, "mlx", "repeat run 'capital'").unwrap_or_else(|| panic!("the failed repeat run is not in the report: {js}"));
    assert_eq!(it["status"], "FAIL", "{it}");
    assert!(js["counts"]["fail"].as_u64().unwrap() >= 1);
    assert!(find_item(&js, "mlx", "repeat run").is_none_or(|i| i["status"] != "PASS" || i["name"] != "repeat run"), "the summary line must not say PASS");
}

/// Fails with `BURITI_PLANT_B1=7` (a refusal is reported as a PASS) and `=3` (the folder path leaks through the refusal message).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_folder_the_inspection_refuses_is_a_fail_for_the_catalog_and_a_finding_for_the_user_and_is_never_loaded() {
    let r = rig().await;
    let catalog_id = crate::catalog_mlx::MLX_CATALOG[0].id;
    r.add_mlx(catalog_id, false); // no tokenizer.json
    r.add_mlx("my-own-folder", false);
    r.mlx_gate(true);
    let (s, b) = r.post("/helpme/start", json!({ "mlx": [format!("mlx/{catalog_id}"), "mlx/my-own-folder"] })).await;
    assert_eq!(s, 200, "{b}");
    let st = r.wait_state(&["done", "failed", "stopped"], 120).await;
    assert_eq!(st["state"], "done", "{st}");
    assert_eq!(r.fake.started.lock().unwrap().len(), 0, "a refused folder is never loaded");
    let js = r.report_json().await;
    let items: Vec<&Value> = js["sections"].as_array().unwrap().iter().find(|s| s["id"] == "mlx").unwrap()["items"].as_array().unwrap().iter().filter(|i| i["name"] == "inspection").collect();
    assert_eq!(items.len(), 2, "{js}");
    let status_of = |m: &str| items.iter().find(|i| i["model"] == m).map(|i| i["status"].as_str().unwrap().to_string());
    assert_eq!(status_of(&format!("mlx/{catalog_id}")).as_deref(), Some("FAIL"));
    assert_eq!(status_of("mlx/my-own-folder").as_deref(), Some("FINDING"));
    assert!(items.iter().all(|i| i["detail"].as_str().unwrap().contains("the folder is refused")), "the reason is given");
    let (_, txt) = r.get("/helpme/report?format=txt").await;
    let dir = r.dir.display().to_string();
    assert!(!txt.contains(&dir), "the folder path leaked through the refusal message:\n{txt}");
}

/// Fails with `BURITI_PLANT_B1=1` (a stop is ignored).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_during_an_mlx_load_ends_the_job_and_gives_the_settings_back() {
    let r = rig().await;
    r.add_mlx("tiny-mlx", true);
    r.mlx_gate(true);
    r.fake.start_ms.store(120_000, Ordering::SeqCst); // the load never ends by itself
    let before = r.settings_json().await;
    let (s, _) = r.post("/helpme/start", json!({ "mlx": ["mlx/tiny-mlx"] })).await;
    assert_eq!(s, 200);
    r.wait_log("Step: MLX folder mlx/tiny-mlx", 30).await;
    tokio::time::sleep(Duration::from_millis(500)).await;
    let t0 = Instant::now();
    stopped_cleanly(&r, &before, 15).await;
    assert!(t0.elapsed() < Duration::from_secs(10), "a stop is honoured at once, not after the load");
    let js = r.report_json().await;
    assert!(find_item(&js, "mlx", "load").is_none_or(|i| i["status"] != "PASS"), "a load that never ended is not a PASS");
}

/// An MLX start with nothing chosen anywhere is still `err_hm_no_model`; an unknown MLX id is `err_hm_bad_model`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn mlx_choices_are_validated_like_the_others() {
    let r = rig().await;
    r.mlx_gate(true);
    let (s, b) = r.post("/helpme/start", json!({ "mlx": [], "mlx_download": [] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_no_model"), "{b}");
    let (s, b) = r.post("/helpme/start", json!({ "mlx": ["mlx/../../etc"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    let (s, b) = r.post("/helpme/start", json!({ "mlx_download": ["no-such-folder"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"), "{b}");
    // 10 MB free is not enough for any catalog folder
    r.st.downloads.set_free_space_fn(Arc::new(|_| Some(10 * 1024 * 1024)));
    let (s, b) = r.post("/helpme/start", json!({ "mlx_download": [crate::catalog_mlx::MLX_CATALOG[0].id] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_disk"), "{b}");
    assert_eq!(r.fake.started.lock().unwrap().len(), 0);
}

/// ROADMAP 10(c): the small code model has no golden, so only `RECENT_IDS` keeps it in a full download list.
/// Caught by the existing plant of `is_recent` (8).
#[test]
fn the_small_coder_model_is_always_offered() {
    let e = crate::catalog::find("qwen2.5-coder-0.5b").expect("in the catalog");
    assert!(e.coding && e.native && super::plan::is_recent(e) && super::plan::offerable(e, 4096));
    assert!(crate::fit_data::row_for("qwen2.5-coder-0.5b").is_some());
}

// ------------------------------------------------------------------------------------------------ photo search and image models (A27)
// Planted bugs `BURITI_PLANT_A27_CLIP=1..7`: 1..3 `the_probe_*`; 4 `a_wrong_rank_is_a_finding`; 5 `a_battery_with_only_the_photo_model_starts`;
// 6 `a_flat_picture_is_blank`; 7 `a_stop_ends_an_image_that_is_being_drawn`.

use crate::photos::probe;

/// One-hot vectors: the picture and the description of the same index match.
fn hot(i: usize) -> Vec<f32> {
    (0..probe::PICTURES.len()).map(|k| if k == i { 1.0 } else { 0.0 }).collect()
}

fn picture_index(png: &[u8]) -> usize {
    (0..probe::PICTURES.len()).find(|&i| probe::png(i).unwrap() == png).expect("one of the drawn pictures")
}

fn text_index(q: &str) -> usize {
    probe::PICTURES.iter().position(|d| d.query == q).unwrap()
}

#[test]
fn the_probe_ranks_by_the_vectors() {
    // the first two descriptions are answered with each other's vector
    let swapped = |q: &str| Ok(hot(match text_index(q) { 0 => 1, 1 => 0, i => i }));
    let out = probe::run(&|b| Ok(hot(picture_index(&b))), &swapped, &|| false).unwrap();
    assert_eq!(out.rows.len(), 6);
    assert!(out.rows[0].rank > 1 && out.rows[1].rank > 1, "{:?}", out.rows);
    assert!(out.rows[2..].iter().all(|r| r.rank == 1), "{:?}", out.rows);
    assert_eq!(out.rows[0].scores[0].0, probe::PICTURES[1].name);
    assert!(out.repeat_identical);
}

#[test]
fn the_probe_sees_a_repeat_that_differs() {
    let n = std::cell::Cell::new(0);
    let picture = |b: Vec<u8>| {
        n.set(n.get() + 1);
        let mut v = hot(picture_index(&b));
        if n.get() > probe::PICTURES.len() {
            v[5] += 0.5;
        }
        Ok(v)
    };
    let out = probe::run(&picture, &|q| Ok(hot(text_index(q))), &|| false).unwrap();
    assert!(!out.repeat_identical);
}

#[test]
fn the_probe_stops_before_the_next_model_call() {
    let n = std::cell::Cell::new(0);
    let picture = |b: Vec<u8>| {
        n.set(n.get() + 1);
        Ok(hot(picture_index(&b)))
    };
    let r = probe::run(&picture, &|q| Ok(hot(text_index(q))), &|| n.get() >= 2);
    assert_eq!(r.unwrap_err(), super::steps::STOPPED);
    assert_eq!(n.get(), 2);
}

#[test]
fn a_wrong_rank_is_a_finding() {
    let row = |rank| probe::Row { query: "q", expected: "a.png", rank, scores: vec![("b.png".into(), 0.3), ("a.png".into(), 0.2)] };
    assert_eq!(super::steps::extra::judge(&row(1)).0, Status::Pass);
    let (s, d) = super::steps::extra::judge(&row(2));
    assert_eq!(s, Status::Finding);
    assert!(d.contains("rank 2 of 2") && d.contains("first: b.png"), "{d}");
}

#[test]
fn a_flat_picture_is_blank() {
    assert!(!super::steps::extra::not_blank(&[]));
    assert!(!super::steps::extra::not_blank(&[128u8; 300]));
    assert!(super::steps::extra::not_blank(&probe::rgb(5)));
}

/// The three files of the photo model with contents that cannot be opened (the step then has nothing to download).
fn broken_clip(r: &Rig) {
    let dir = crate::photos::model_dir(&r.st.paths.models);
    std::fs::create_dir_all(&dir).unwrap();
    for f in crate::photos::FILES {
        std::fs::write(dir.join(f.0), b"not a model").unwrap();
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_battery_with_only_the_photo_model_starts() {
    let r = rig().await;
    let (_, p) = r.get("/helpme/plan").await;
    let p: Value = serde_json::from_str(&p).unwrap();
    assert_eq!(p["clip"]["installed"], false);
    assert_eq!(p["clip"]["size_mb"], 578);
    assert_eq!(p["images"], json!([]));
    broken_clip(&r);
    let (s, b) = r.post("/helpme/start", json!({ "images": ["no-such-image-model"] })).await;
    assert_eq!((s, code_of(&b).as_str()), (400, "err_hm_bad_model"));
    let (s, b) = r.post("/helpme/start", json!({ "clip": true })).await;
    assert_eq!(s, 200, "{b}");
    r.wait_state(&["done"], 60).await;
    let js = r.report_json().await;
    let item = find_item(&js, "clip", "photo search").expect("an item of the photo model");
    assert!(item["status"] == "FAIL" || item["status"] == "SKIPPED", "{item}");
    assert!(find_item(&js, "models", "models").is_none(), "no chat model was asked for, so none is missing");
}

/// An installed embedding model gets its own step (here the file is broken, so the step says so; without the step there is no item).
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn an_installed_embedding_model_is_tried_and_reported() {
    let r = rig().await;
    let e = crate::catalog::find("qwen3-reranker-0.6b").expect("in the catalog");
    let emb = crate::catalog::CATALOG.iter().find(|c| c.embedding && !c.rerank && c.native && c.size <= super::plan::DOWNLOAD_HARD_MAX_BYTES).expect("an embedder");
    for f in [e.file, emb.file] {
        std::fs::write(r.st.paths.models.join(f), b"not a model").unwrap();
    }
    broken_clip(&r);
    let (s, b) = r.post("/helpme/start", json!({ "clip": true })).await;
    assert_eq!(s, 200, "{b}");
    r.wait_state(&["done"], 60).await;
    let js = r.report_json().await;
    let item = find_item(&js, "embed", "load").expect("an item of the embedding model");
    assert!(item["status"] == "FAIL" || item["status"] == "SKIPPED", "{item}");
    assert_eq!(item["model"], emb.name);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a_stop_ends_an_image_that_is_being_drawn() {
    let r = rig().await;
    let dir = crate::imagegen::catalog::folder_of(&r.st.paths.models, "test-tiny");
    std::fs::create_dir_all(&dir).unwrap();
    for f in ["model.safetensors", "vocab.json"] {
        std::fs::write(dir.join(f), b"x").unwrap();
    }
    // 8 s a phase: about half a minute unless the stop reaches the engine
    let slow: Arc<dyn crate::imagegen::ImageBackend> = Arc::new(crate::imagegen::FakeBackend { step_ms: 8000 });
    crate::imagegen::tests::OVERRIDES.lock().unwrap().push((r.port, Some(slow)));
    crate::imagegen::api::RAM_OVERRIDE.lock().unwrap().push((r.port, 64_000, Some(60_000)));
    let (s, b) = r.post("/helpme/start", json!({ "images": ["test-tiny"] })).await;
    assert_eq!(s, 200, "{b}");
    r.wait_log("Test model: 256x256", 30).await;
    r.post("/helpme/stop", json!({})).await;
    r.wait_state(&["stopped"], 15).await;
}

// ------------------------------------------------------------------------------------------------ speed sample (A27 HMSPEED)

/// A fake llama-server: one streamed answer, a chunk every 5 ms, the given deltas, then the usage block (`choices: []`).
async fn fake_llama(delta: Value, tail: Duration) -> super::steps::Target {
    let app = axum::Router::new().route(
        "/v1/chat/completions",
        axum::routing::post(move || {
            let delta = delta.clone();
            async move {
                let mut blocks = vec![json!({ "choices": [{ "index": 0, "delta": { "role": "assistant", "content": null }, "finish_reason": null }] })];
                blocks.extend((0..40).map(|_| json!({ "choices": [{ "index": 0, "delta": delta, "finish_reason": null }] })));
                blocks.push(json!({ "choices": [], "usage": { "prompt_tokens": 229, "completion_tokens": 40, "total_tokens": 269 } }));
                let s = stream::unfold(blocks.into_iter(), |mut it| async move {
                    let b = it.next()?;
                    tokio::time::sleep(Duration::from_millis(5)).await;
                    Some((Ok::<_, std::convert::Infallible>(Bytes::from(format!("data: {b}\n\n"))), it))
                });
                // `tail`: the server holds the stream open after its last block, as if it had work left to do
                let end = stream::once(async move {
                    tokio::time::sleep(tail).await;
                    Ok::<_, std::convert::Infallible>(Bytes::from_static(b"data: [DONE]\n\n"))
                });
                let s = futures_util::StreamExt::chain(s, end);
                axum::body::Body::from_stream(s)
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    super::steps::Target { base: format!("http://127.0.0.1:{port}"), key: None }
}

/// llama-server sends the thinking of Qwen3 as `reasoning_content`: an answer of only thinking must still be timed.
/// Fails with `BURITI_PLANT_A27_HMSPEED=1`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_speed_sample_times_an_answer_that_is_all_thinking() {
    let r = rig().await;
    let job = super::job::Job::new(super::job::Options::default());
    let ctx = super::steps::Ctx { st: r.st.clone(), job, http: r.http.clone(), key: String::new(), private: Private::default(), tmp: r.dir.join("tmp") };
    for delta in [json!({ "reasoning_content": "hm" }), json!({ "content": "hm" })] {
        let t = fake_llama(delta.clone(), Duration::ZERO).await;
        let sp = ctx.speed_round(&t, "p", 48, None).await.unwrap_or_else(|e| panic!("{delta}: {e}"));
        assert_eq!((sp.prompt_tokens, sp.gen_tokens), (229, 40), "{delta}");
        assert!(sp.total_s - sp.ttft_s > 0.1, "the first token is at the start, not at the end: {sp:?}");
        assert!(sp.prefill_tps().is_some() && sp.gen_tps().is_some(), "{delta}: {sp:?}");
    }
    // no text at all: an error, not an invented time to first token
    let t = fake_llama(json!({}), Duration::ZERO).await;
    let e = ctx.speed_round(&t, "p", 48, None).await.unwrap_err();
    assert!(e.contains("no text"), "{e}");
}

/// What a server does after its last piece of text is not generation time: the same rule for both engines.
/// Fails with `BURITI_PLANT_A27_HMSPEED=2`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_speed_sample_does_not_time_what_comes_after_the_last_text() {
    let r = rig().await;
    let job = super::job::Job::new(super::job::Options::default());
    let ctx = super::steps::Ctx { st: r.st.clone(), job, http: r.http.clone(), key: String::new(), private: Private::default(), tmp: r.dir.join("tmp") };
    let t = fake_llama(json!({ "content": "hm" }), Duration::from_secs(4)).await;
    let sp = ctx.speed_round(&t, "p", 48, None).await.unwrap();
    assert!(sp.total_s - sp.last_s > 3.0, "the fake server holds the stream open: {sp:?}");
    let with_tail = 39.0 / (sp.total_s - sp.ttft_s);
    assert!(sp.gen_tps().unwrap() > 1.5 * with_tail, "{sp:?}: {:?} against {with_tail}", sp.gen_tps());
}

/// Both engines get the same thread count and prompts with no shared beginning. Fails with `BURITI_PLANT_A27_HMSPEED=3`.
#[test]
fn the_speed_comparison_is_set_up_alike_for_both_engines() {
    assert_eq!(super::steps::same_threads(0), crate::parallel::cpu_threads() as u32);
    assert_eq!(super::steps::same_threads(3), 3);
    let p: Vec<String> = (0..3).map(super::steps::speed_prompt).collect();
    assert!(p.iter().all(|x| x.ends_with(super::steps::SPEED_TEXT)));
    assert_eq!(p.iter().filter_map(|x| x.chars().next()).collect::<String>(), "123");
}

/// The report line of a speed round says how many pieces of text the stream had, so a server that holds text back or sends it in
/// bursts (tokens far above pieces) is visible instead of silently skewing the speed. Fails with `BURITI_PLANT_A34_MEM=5`.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_speed_round_counts_the_text_pieces_of_the_stream() {
    let r = rig().await;
    let job = super::job::Job::new(super::job::Options::default());
    let ctx = super::steps::Ctx { st: r.st.clone(), job, http: r.http.clone(), key: String::new(), private: Private::default(), tmp: r.dir.join("tmp") };
    let t = fake_llama(json!({ "content": "hm" }), Duration::ZERO).await;
    let sp = ctx.speed_round(&t, "p", 48, None).await.unwrap();
    assert_eq!(sp.pieces, 40, "{sp:?}"); // the fake server sends 40 pieces and says 40 tokens
    assert!(sp.round_line().starts_with("40 tokens generated in ") && sp.round_line().ends_with("(40 text pieces)"), "{}", sp.round_line());
}

/// A53-GOLDEN: the comparison keeps what a report needs to tell a near-tie from an error without a second run: the two tokens, the gap between
/// them as each side saw it and where the drift was largest.
#[test]
fn a53_the_comparison_keeps_the_gap_and_the_tokens_at_the_divergence() {
    use super::golden::{compare_tokens, Tok};
    let t = |k: &str, lp: f64, top: &[(&str, f64)]| Tok { k: k.to_string(), lp, top: top.iter().map(|(a, b)| (a.to_string(), *b)).collect() };
    let g = vec![t("a", -0.1, &[("a", -0.1)]), t("b", -0.9, &[("b", -0.9), ("c", -1.2)]), t("x", -0.5, &[("x", -0.5), ("y", -0.8)])];
    let r = vec![t("a", -0.3, &[("a", -0.3)]), t("b", -0.9, &[("b", -0.9), ("c", -1.2)]), t("y", -0.6, &[("y", -0.6), ("x", -0.63)])];
    let c = compare_tokens("p", &g, &r);
    assert_eq!(c.first_divergence, Some(2));
    assert_eq!(c.diverged_tokens, Some(("x".to_string(), "y".to_string())));
    assert_eq!(c.max_drift_at, Some(0));
    let gap = c.gap.expect("a gap");
    assert!((gap - 0.03).abs() < 1e-3, "the smaller of the two gaps (0.3 and 0.03): {gap}");
    assert!(c.near_tie);
    let same = compare_tokens("p", &g, &g);
    assert!(same.diverged_tokens.is_none() && same.gap.is_none());
}
