//! The stage service through real HTTP (round a23, item 77): a helper is the normal app behind the network gate (`lan::app`), served on
//! 127.0.0.1 with the connection info the program uses; the owner side is `RemoteStage` and `Pipeline`. Everything is in ONE process
//! (the gate and the stage sessions are process-wide state, so the tests that touch them take `lan::TEST_LOCK`), with synthetic dense
//! models (`native/stage_tests.rs`: 5 layers, width 64).
//!
//! `the_service_through_real_http` is ONE test of named checks (as `lan/http_tests.rs`), so a planted bug shows every rule that notices it.
//! Planted bugs (`BURITI_PLANT_A23_STAGESVC=n`; the `STAGECLIENT` one is for the client; the table is in DECISION-DRAFT.md):
//! 1 the SHA-256 the caller sends is not compared; 2 a device may open a second session; 3 the body cap is not enforced; 4 an idle session
//! never expires; 5 a repeated call runs again instead of replaying; 6 a device may use another device's session; 7 no memory refusal;
//! 8 no cap on the sessions of the computer; 9 the file on disk is not hashed; 10 a call may leave a gap in the positions;
//! 11 revoking everybody leaves the stage sessions. Client: STAGECLIENT=1 a repeat of a call gets a new number.

use std::{
    net::{Ipv4Addr, SocketAddr},
    path::PathBuf,
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;
use serde_json::{json, Value};
use tokio::{sync::RwLock, task::JoinHandle};

use super::*;
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    native::model::{
        lora_tests::prompt,
        stage_tests::{fx, CTX},
        Model,
    },
    pipeline_run::{LocalRun, Pipeline, StageRun},
    server::{router, AppState, Engines},
    stage_client::{self, RemoteSpec, RemoteStage},
};

pub(crate) const REAL_TOKEN: &str = "real-session-token-never-from-the-network";
pub(crate) const PIN: &str = "424242";

struct Idle;

#[async_trait]
impl Engine for Idle {
    fn name(&self) -> &'static str {
        "idle"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "stopped", message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

/// One instance of the server router, served on its own port.
pub(crate) struct Node {
    pub port: u16,
    /// when set, the node answers every request after a very long wait (a machine that was switched off or lost its cable)
    pub down: Arc<AtomicBool>,
    task: JoinHandle<()>,
    dir: PathBuf,
}

impl Drop for Node {
    fn drop(&mut self) {
        self.task.abort();
        std::fs::remove_dir_all(&self.dir).ok();
    }
}

async fn kill_switch(axum::extract::State(down): axum::extract::State<Arc<AtomicBool>>, req: axum::extract::Request, next: axum::middleware::Next) -> axum::response::Response {
    if down.load(Ordering::SeqCst) {
        tokio::time::sleep(Duration::from_secs(120)).await;
    }
    next.run(req).await
}

fn app_state(dir: &std::path::Path, port: u16) -> crate::server::Shared {
    let paths = Paths { home: dir.to_path_buf(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    std::fs::create_dir_all(dir.join("history")).unwrap();
    std::fs::create_dir_all(dir.join("models")).unwrap();
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let engine: Arc<dyn Engine> = Arc::new(Idle);
    Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings::default()),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: REAL_TOKEN.into(),
        api_key: RwLock::new("testkey".into()),
        port,
    })
}

/// A computer that the network gate protects (what `lan::enable` serves).
pub(crate) async fn gate_node(tag: &str) -> Node {
    let dir = std::env::temp_dir().join(format!("buriti-stagesvc-{}-{tag}-{}", std::process::id(), HistoryStore::new_id()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let st = app_state(&dir, port);
    let down = Arc::new(AtomicBool::new(false));
    let app = crate::lan::app(st).layer(axum::middleware::from_fn_with_state(down.clone(), kill_switch)).into_make_service_with_connect_info::<SocketAddr>();
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    Node { port, down, task, dir }
}

/// The owner's computer: the normal loopback router (no gate); its session token is `REAL_TOKEN`.
pub(crate) async fn owner_node() -> (Node, crate::server::Shared) {
    let dir = std::env::temp_dir().join(format!("buriti-stagesvc-owner-{}-{}", std::process::id(), HistoryStore::new_id()));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let st = app_state(&dir, port);
    let app = router(st.clone());
    let task = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (Node { port, down: Arc::new(AtomicBool::new(false)), task, dir }, st)
}

/// Primes the process-wide network state the way `enable` leaves it, with the loopback peer counting as private.
pub(crate) fn open_the_network() {
    crate::lan::test_prime(vec![Ipv4Addr::new(127, 0, 0, 1)], PIN);
    crate::lan::TEST_LOOPBACK_PEER.store(true, Ordering::SeqCst);
}

pub(crate) fn sha_of(p: &std::path::Path) -> String {
    file_sha256(p).unwrap()
}

/// What the helper side of a call answers: status, headers and body.
async fn raw(port: u16, method: &str, path: &str, token: Option<&str>, host: Option<&str>, body: Option<Vec<u8>>) -> (u16, reqwest::header::HeaderMap, Vec<u8>) {
    let c = reqwest::Client::builder().no_proxy().timeout(Duration::from_secs(30)).build().unwrap();
    let mut r = c.request(method.parse().unwrap(), format!("http://127.0.0.1:{port}{path}"));
    if let Some(t) = token {
        r = r.header("X-Buriti-Token", t);
    }
    if let Some(h) = host {
        r = r.header("Host", h);
    }
    if let Some(b) = body {
        r = r.header("Content-Type", "application/json").body(b);
    }
    let resp = r.send().await.expect("request");
    let (code, headers) = (resp.status().as_u16(), resp.headers().clone());
    (code, headers, resp.bytes().await.unwrap_or_default().to_vec())
}

async fn json_call(port: u16, path: &str, token: &str, v: Value) -> (u16, String) {
    let (code, _, b) = raw(port, "POST", path, Some(token), None, Some(serde_json::to_vec(&v).unwrap())).await;
    (code, String::from_utf8_lossy(&b).to_string())
}

fn code_of(body: &str) -> String {
    crate::errcode::code_of(body).unwrap_or_default()
}

async fn pair_token(port: u16) -> String {
    stage_client::pair(&format!("127.0.0.1:{port}"), PIN).await.expect("pairing")
}

fn spec(name: &str, port: u16, token: &str) -> RemoteSpec {
    RemoteSpec { name: name.to_string(), base: format!("http://127.0.0.1:{port}"), token: token.to_string() }
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn argmax(l: &[f32]) -> u32 {
    l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap()
}

#[derive(Default)]
struct Checks {
    failed: Vec<String>,
    total: usize,
}

impl Checks {
    fn ok(&mut self, rule: &str, cond: bool, detail: impl std::fmt::Display) {
        self.total += 1;
        if !cond {
            self.failed.push(format!("{rule} ({detail})"));
        }
    }
    fn code(&mut self, rule: &str, got: u16, want: u16) {
        self.ok(rule, got == want, format!("got {got}, wanted {want}"));
    }
    fn err_code(&mut self, rule: &str, got: (u16, String), status: u16, code: &str) {
        self.ok(rule, got.0 == status && code_of(&got.1) == code, format!("got {} {}", got.0, got.1));
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn the_service_through_real_http() {
    let _lock = crate::lan::TEST_LOCK.lock().await;
    tokio::time::timeout(Duration::from_secs(300), body()).await.expect("the stage service test took too long");
}

async fn body() {
    let mut c = Checks::default();
    open_the_network();
    let a = gate_node("a").await;
    let b = gate_node("b").await;
    let (owner, _owner_state) = owner_node().await;
    let f = fx("qwen2", 0xa23_5eed);
    let sha = sha_of(&f.full);
    register_test_model("syn", f.full.clone(), &sha);
    // a catalog entry whose file is not the one the catalog's hash is about (damaged or swapped since the download)
    register_test_model("syn-bad", f.full.clone(), &"ab".repeat(32));
    let m = Model::load_with(&f.full, true).unwrap();

    // ---- the gate in front of the service: no token, a stranger's token, the real token from the network
    let host_a = format!("127.0.0.1:{}", a.port);
    let (code, _, _) = raw(a.port, "GET", "/api/stage/info", None, None, None).await;
    c.code("gate: info without a token is refused", code, 401);
    let (code, _, _) = raw(a.port, "POST", "/api/stage/open", Some("bogus"), None, Some(b"{}".to_vec())).await;
    c.code("gate: open with an unknown token is refused", code, 401);
    let (code, _, _) = raw(a.port, "POST", "/api/stage/forward?session=x&start=0&seq=1&kind=tokens", Some(REAL_TOKEN), None, Some(vec![0; 4])).await;
    c.code("gate: forward with the real session token from the network is refused", code, 401);
    let t1 = pair_token(a.port).await;
    let (code, _, _) = raw(a.port, "GET", "/api/stage/info", Some(&t1), Some("127.0.0.1:1"), None).await;
    c.code("gate: a paired token with a wrong Host is refused", code, 400);
    let (code, _, body_) = raw(a.port, "GET", "/api/stage/info", Some(&t1), Some(&host_a), None).await;
    let info: Value = serde_json::from_slice(&body_).unwrap_or(Value::Null);
    c.ok("info: a paired device sees the numbers", code == 200 && info["stage_api"] == 1 && info["ram_total_mb"].as_u64().unwrap_or(0) > 0 && info["max_sessions"] == MAX_SESSIONS_TOTAL as u64, &info);
    c.ok("info: no token and no path of this computer in it", !String::from_utf8_lossy(&body_).contains(&t1) && !String::from_utf8_lossy(&body_).contains("buriti-stagesvc"), "");
    // the management paths stay closed to a paired device
    let (code, _, _) = raw(a.port, "GET", "/api/machines/devices", Some(&t1), None, None).await;
    c.code("gate: /api/machines is loopback only", code, 403);

    // ---- opening a session: every refusal says why and costs no memory
    let open = |model: &str, sha: &str, lo: usize, hi: usize, ctx: usize| json!({ "model": model, "sha256": sha, "lo": lo, "hi": hi, "ctx": ctx, "q8": false });
    c.err_code("open: another SHA-256 than the file's", json_call(a.port, "/api/stage/open", &t1, open("syn", &"cd".repeat(32), 0, 2, CTX)).await, 409, "err_stage_sha");
    c.err_code("open: a model this computer does not have", json_call(a.port, "/api/stage/open", &t1, open("nothing-like-it", &sha, 0, 2, CTX)).await, 404, "err_stage_model");
    c.err_code("open: the file on disk is not the one the hash is about", json_call(a.port, "/api/stage/open", &t1, open("syn-bad", &"ab".repeat(32), 0, 2, CTX)).await, 409, "err_stage_sha");
    c.err_code("open: a range that is empty", json_call(a.port, "/api/stage/open", &t1, open("syn", &sha, 2, 2, CTX)).await, 400, "err_stage_bad");
    c.err_code("open: a range past the last layer", json_call(a.port, "/api/stage/open", &t1, open("syn", &sha, 0, 9, CTX)).await, 400, "err_stage_bad");
    c.err_code("open: a context that is too small", json_call(a.port, "/api/stage/open", &t1, open("syn", &sha, 0, 2, 8)).await, 400, "err_stage_bad");
    c.err_code("open: a context longer than the model was trained for", json_call(a.port, "/api/stage/open", &t1, open("syn", &sha, 0, 2, 4096)).await, 400, "err_stage_bad");
    let (code, _) = json_call(a.port, "/api/stage/open", &t1, open("syn", "short", 0, 2, CTX)).await;
    c.code("open: a hash of the wrong size", code, 400);
    c.ok("open: none of those left a session", open_count() == 0, open_count());
    RAM_MB.store(700, Ordering::SeqCst);
    let (code, text) = json_call(a.port, "/api/stage/open", &t1, open("syn", &sha, 0, 2, CTX)).await;
    RAM_MB.store(0, Ordering::SeqCst);
    c.ok("open: not enough memory is refused with the numbers", code == 507 && code_of(&text) == "err_stage_memory" && crate::errcode::parse(&text).map(|(_, a, _)| a.len() == 2).unwrap_or(false), &text);
    c.ok("open: the memory refusal left no session", open_count() == 0, "");

    // ---- the chain: this computer holds layers 0..2, helper A 2..4, helper B 4..5; the owner pairs once with each helper
    let t2 = pair_token(b.port).await;
    let ctx = CTX;
    let mut r_a = RemoteStage::open(spec("Laptop A", a.port, &t1), "syn", &sha, 2, 4, ctx, false, Duration::from_secs(60)).await.expect("open on A");
    let mut r_b = RemoteStage::open(spec("Laptop B", b.port, &t2), "syn", &sha, 4, 5, ctx, false, Duration::from_secs(60)).await.expect("open on B");
    r_a.timeout = Duration::from_secs(5);
    r_b.timeout = Duration::from_secs(3);
    r_b.retries = 1;
    c.ok("open: two helpers, one session each", open_count() == 2 && r_a.n_layer == 5 && r_b.last && !r_b.first && !r_a.first, open_count());
    let sid_a = r_a.session_id().to_string();
    c.err_code("open: the same device may not open a second session", json_call(a.port, "/api/stage/open", &t1, open("syn", &sha, 0, 1, CTX)).await, 409, "err_stage_cap");
    let local = Arc::new(Stage::load(&f.full, 0, 2, true).unwrap());
    let mut pipe = Pipeline::new(vec![Box::new(LocalRun::new("this computer", local, ctx, false)), Box::new(r_a), Box::new(r_b)], ctx);
    let toks = prompt();
    let (mut ws, wl) = {
        let mut s = m.new_session_kv(CTX, false);
        m.forward_batch(&mut s, &toks[..32], 0, false);
        m.forward_batch(&mut s, &toks[32..], 32, true);
        let l = s.logits.clone();
        (s, l)
    };
    // the work is blocking (the loop of the chat runs on a blocking thread): the same here
    let (pipe, got) = tokio::task::spawn_blocking(move || {
        let mut pipe = pipe;
        let l = pipe.prefill(&toks).map(|l| bits(&l));
        (pipe, l)
    })
    .await
    .unwrap();
    c.ok("chain: the logits after the prefill are the whole model's, bit for bit", got.as_ref().map(|g| *g == bits(&wl)).unwrap_or(false), format!("{:?}", got.as_ref().err()));
    let mut pipe = pipe;
    let mut wl = wl;
    let mut same_tokens = true;
    let mut same_logits = true;
    for step in 0..8usize {
        let next = argmax(&wl);
        let pos = 37 + step;
        m.forward_batch(&mut ws, &[next], pos, true);
        wl = ws.logits.clone();
        let (p2, r) = tokio::task::spawn_blocking(move || {
            let mut p = pipe;
            let r = p.decode(next);
            (p, r)
        })
        .await
        .unwrap();
        pipe = p2;
        match r {
            Ok(l) => {
                same_tokens &= argmax(&l) == argmax(&wl);
                same_logits &= bits(&l) == bits(&wl);
            }
            Err(e) => {
                same_tokens = false;
                same_logits = false;
                c.ok("chain: decoding failed", false, e);
                break;
            }
        }
    }
    c.ok("chain: eight greedy tokens are the whole model's", same_tokens, "");
    c.ok("chain: the logits of those eight steps are the whole model's, bit for bit", same_logits, "");

    // ---- idempotence: the answer of a call is lost on the way (the work was done), the client repeats it with the SAME number
    let runs_before = runs_of(&sid_a).unwrap_or(0);
    DROP_REPLIES.store(1, Ordering::SeqCst);
    let next = argmax(&wl);
    m.forward_batch(&mut ws, &[next], 45, true);
    let want = ws.logits.clone();
    let (mut pipe, r) = tokio::task::spawn_blocking(move || {
        let mut p = pipe;
        let r = p.decode(next).map(|l| bits(&l));
        (p, r)
    })
    .await
    .unwrap();
    DROP_REPLIES.store(0, Ordering::SeqCst);
    c.ok("replay: the answer after a lost reply is still the whole model's", r.as_ref().map(|x| *x == bits(&want)).unwrap_or(false), format!("{:?}", r.as_ref().err()));
    let runs_after = runs_of(&sid_a).unwrap_or(0);
    c.ok("replay: the layers ran ONCE for the repeated call", runs_after == runs_before + 1, format!("{runs_before} -> {runs_after}"));
    wl = ws.logits.clone();

    // ---- a helper that is switched off in the middle of an answer: the error names it and the work stops
    b.down.store(true, Ordering::SeqCst);
    let next = argmax(&wl);
    let t0 = std::time::Instant::now();
    let (mut pipe, r) = tokio::task::spawn_blocking(move || {
        let r = pipe.decode(next);
        (pipe, r)
    })
    .await
    .unwrap();
    let e = r.err();
    let msg = e.as_ref().map(|e| crate::errcode::english(&e.message())).unwrap_or_default();
    c.ok("killed: the error names the machine that failed", e.as_ref().and_then(|e| e.machine()) == Some("Laptop B") && msg.contains("Laptop B") && msg.contains("stopped answering"), &msg);
    c.ok("killed: it is the 'lost' error the screen translates", e.as_ref().map(|e| crate::errcode::code_of(&e.message()).as_deref() == Some("err_stage_lost")).unwrap_or(false), "");
    c.ok("killed: it came after the timeouts and retries, not at once and not never", t0.elapsed() > Duration::from_secs(2) && t0.elapsed() < Duration::from_secs(40), format!("{:?}", t0.elapsed()));
    b.down.store(false, Ordering::SeqCst);
    // the owner closes what it holds on the helpers (the stop of a split does this)
    tokio::task::spawn_blocking(move || pipe.close()).await.unwrap();
    c.ok("close: both helpers gave their sessions back", open_count() == 0, open_count());

    // ---- raw calls: order, gaps, kinds, sizes, owners
    let t3 = pair_token(a.port).await;
    let (code, text) = json_call(a.port, "/api/stage/open", &t3, open("syn", &sha, 0, 1, CTX)).await;
    c.code("raw: a third device opens the first layer", code, 200);
    let sid3 = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["session"].as_str().map(str::to_string)).unwrap_or_default();
    let toks3: Vec<u8> = [5u32, 6, 7].iter().flat_map(|t| t.to_le_bytes()).collect();
    let fwd = |sid: &str, start: usize, seq: u64, kind: &str| format!("/api/stage/forward?session={sid}&start={start}&seq={seq}&logits=0&kind={kind}");
    let (code, h, _) = raw(a.port, "POST", &fwd(&sid3, 0, 1, "tokens"), Some(&t3), None, Some(toks3.clone())).await;
    c.ok("raw: the first call answers hidden vectors", code == 200 && h.get("x-stage-out").map(|v| v == "hidden").unwrap_or(false), format!("{code}"));
    let (code, h, _) = raw(a.port, "POST", &fwd(&sid3, 0, 1, "tokens"), Some(&t3), None, Some(toks3.clone())).await;
    c.ok("raw: the same number again is a replay", code == 200 && h.get("x-stage-replayed").is_some(), format!("{code}"));
    let (code, text) = { let (c2, _, b2) = raw(a.port, "POST", &fwd(&sid3, 0, 7, "tokens"), Some(&t3), None, Some(toks3.clone())).await; (c2, String::from_utf8_lossy(&b2).to_string()) };
    c.err_code("raw: a number out of order", (code, text), 409, "err_stage_seq");
    let (code, text) = { let (c2, _, b2) = raw(a.port, "POST", &fwd(&sid3, 9, 2, "tokens"), Some(&t3), None, Some(toks3.clone())).await; (c2, String::from_utf8_lossy(&b2).to_string()) };
    c.err_code("raw: a call that leaves a gap in the positions", (code, text), 409, "err_stage_gap");
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid3, 3, 2, "hidden"), Some(&t3), None, Some(encode_hidden(1, 64, &[0.5; 64]).unwrap())).await;
    c.code("raw: hidden vectors to the first stage are refused", code, 400);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid3, 3, 2, "tokens"), Some(&t3), None, Some(vec![1, 2, 3])).await;
    c.code("raw: token ids that are not whole numbers are refused", code, 400);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid3, 3, 2, "weights"), Some(&t3), None, Some(toks3.clone())).await;
    c.code("raw: an unknown kind is refused", code, 400);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid3, 3, 2, "tokens"), Some(&t3), None, Some(vec![0u8; 4 * (MAX_CALL_TOKENS + 1)])).await;
    c.code("raw: more tokens than the cap are refused (413)", code, 413);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid3, 3, 2, "tokens"), Some(&t3), None, Some(vec![255u8; 12])).await;
    c.code("raw: a token outside the vocabulary is refused", code, 400);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid3, 0, 2, "tokens"), Some(&t2), None, Some(toks3.clone())).await;
    c.code("raw: another device cannot use this session (and cannot tell it exists)", code, 410);
    let (code, _, _) = raw(a.port, "POST", &fwd("0000", 0, 1, "tokens"), Some(&t3), None, Some(toks3.clone())).await;
    c.code("raw: an unknown session is gone", code, 410);
    c.ok("raw: the refused calls changed nothing (the session still answers number 2)", {
        let (code, _, _) = raw(a.port, "POST", &fwd(&sid3, 3, 2, "tokens"), Some(&t3), None, Some(toks3.clone())).await;
        code == 200
    }, "");

    // ---- one session per paired device, and at most MAX_SESSIONS_TOTAL on the computer
    let (code, text) = json_call(a.port, "/api/stage/close", &t3, json!({})).await;
    c.ok("close: a device closes its own session", code == 200 && text.contains("\"closed\":1"), &text);
    let mut extra = Vec::new();
    for _ in 0..=MAX_SESSIONS_TOTAL {
        let t = pair_token(a.port).await;
        extra.push(t);
    }
    let mut opened = 0;
    let mut last = (0u16, String::new());
    for t in &extra {
        last = json_call(a.port, "/api/stage/open", t, open("syn", &sha, 0, 1, CTX)).await;
        if last.0 == 200 {
            opened += 1;
        }
    }
    let total_now = open_count();
    c.ok("cap: no more sessions than the computer allows", total_now <= MAX_SESSIONS_TOTAL && opened == MAX_SESSIONS_TOTAL && code_of(&last.1) == "err_stage_total" && last.0 == 409, format!("opened {opened}, total {total_now}, last {} {}", last.0, last.1));
    // ---- revocation: a device disconnected by the owner loses its sessions at once
    let (code, text) = raw_owner(&owner, "GET", "/api/lan").await;
    let devs: Vec<String> = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["devices"].as_array().cloned()).unwrap_or_default().iter().filter_map(|d| d["id"].as_str().map(str::to_string)).collect();
    c.ok("revoke: the owner sees the paired devices", code == 200 && devs.len() >= 4, &text);
    let before = open_count();
    if let Some(id) = devs.len().checked_sub(2).and_then(|i| devs.get(i)) {
        let (code, _) = raw_owner_post(&owner, "/api/lan/revoke", json!({ "id": id })).await;
        c.code("revoke: the owner disconnects the last device", code, 200);
    }
    c.ok("revoke: its stage session went with it", open_count() == before - 1, format!("{before} -> {}", open_count()));
    let (code, _) = raw_owner_post(&owner, "/api/lan/revoke-all", json!({})).await;
    c.code("revoke-all: the owner disconnects everybody", code, 200);
    c.ok("revoke-all: no stage session is left", open_count() == 0, open_count());

    // ---- an idle session expires (the clock moves forward, nobody waits)
    let t4 = {
        // the PIN changed with the revocations: read the new one
        let (_, text) = raw_owner(&owner, "GET", "/api/lan").await;
        let pin = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["pin"].as_str().map(str::to_string)).unwrap_or_default();
        stage_client::pair(&format!("127.0.0.1:{}", a.port), &pin).await.expect("pairing with the new PIN")
    };
    let (code, text) = json_call(a.port, "/api/stage/open", &t4, open("syn", &sha, 0, 1, CTX)).await;
    let sid4 = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["session"].as_str().map(str::to_string)).unwrap_or_default();
    c.code("idle: a fresh session opens", code, 200);
    SKEW_SECS.fetch_add(IDLE_SECS - 10, Ordering::SeqCst);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid4, 0, 1, "tokens"), Some(&t4), None, Some(toks3.clone())).await;
    c.code("idle: just before the limit it still works (and the call renews it)", code, 200);
    SKEW_SECS.fetch_add(IDLE_SECS - 10, Ordering::SeqCst);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid4, 3, 2, "tokens"), Some(&t4), None, Some(toks3.clone())).await;
    c.code("idle: renewed by the call, it is still there a second 'almost' later", code, 200);
    SKEW_SECS.fetch_add(IDLE_SECS + 5, Ordering::SeqCst);
    let (code, _, _) = raw(a.port, "POST", &fwd(&sid4, 6, 3, "tokens"), Some(&t4), None, Some(toks3.clone())).await;
    c.code("idle: after the limit the session is gone (410) and the owner can open it again", code, 410);
    c.ok("idle: its memory was released", open_count() == 0, open_count());

    // ---- the network access switched off ends every stage session
    let (code, text) = json_call(a.port, "/api/stage/open", &t4, open("syn", &sha, 0, 1, CTX)).await;
    let _ = text;
    c.ok("off: a session can be opened again", code == 200 || code == 401, format!("{code}"));
    crate::lan::disable_now();
    c.ok("off: switching the network access off dropped it", open_count() == 0, open_count());
    crate::lan::TEST_LOOPBACK_PEER.store(false, Ordering::SeqCst);
    drop(owner);
    drop(f);

    assert!(c.failed.is_empty(), "{} of {} checks failed:\n{}", c.failed.len(), c.total, c.failed.join("\n"));
}

async fn raw_owner(owner: &Node, method: &str, path: &str) -> (u16, String) {
    let host = format!("127.0.0.1:{}", owner.port);
    let (code, _, b) = raw(owner.port, method, path, Some(REAL_TOKEN), Some(&host), None).await;
    (code, String::from_utf8_lossy(&b).to_string())
}

async fn raw_owner_post(owner: &Node, path: &str, v: Value) -> (u16, String) {
    let host = format!("127.0.0.1:{}", owner.port);
    let (code, _, b) = raw(owner.port, "POST", path, Some(REAL_TOKEN), Some(&host), Some(serde_json::to_vec(&v).unwrap())).await;
    (code, String::from_utf8_lossy(&b).to_string())
}

// ------------------------------------------------------------------------------------------------ pure functions

#[test]
fn the_memory_of_a_stage_is_the_formula_of_the_plan() {
    use crate::pipeplan::{plan, Device, Link, Outcome};
    // a model of 10 layers described by hand, and a plan over two computers that the planner cuts somewhere
    let layer = LayerCost { weight_bytes: 300 << 20, kv_bytes_per_token: 8 << 10, state_bytes: 0 };
    let m = ModelCost { layers: vec![layer; 10], embed_bytes: 150 << 20, head_bytes: 160 << 20, n_embd: 4096 };
    let dev = |name: &str, free: u64, holds: bool, link: bool| Device { name: name.into(), ram_total_mb: Some(free + 4096), ram_free_mb: free, tokens_per_s: 10.0, prefill_tokens_per_s: None, link_to_next: link.then_some(Link { rtt_ms: 2.0, mbit: 900.0 }), holds_chat: holds };
    let Outcome::Plan(p) = plan(&m, 2048, &[dev("a", 3000, true, true), dev("b", 3000, false, false)]) else { panic!("the model must fit on two computers") };
    assert_eq!(p.stages.len(), 2);
    for s in &p.stages {
        let mine = stage_memory_mb(&m, s.layer_start, s.layer_end, 2048);
        assert!((mine - s.memory_mb).abs() < 1e-6, "stage {}..{}: {mine} against the plan's {}", s.layer_start, s.layer_end, s.memory_mb);
    }
    // the parts: weights, the embedding only at the start, the head only at the end, the KV of the layers and the fixed overhead
    let base = stage_memory_mb(&m, 3, 4, 0);
    assert!((base - (300.0 + crate::fit::OWN_BASE_MB + 2.0 * 4096.0 * 4.0 * 512.0 / 1_048_576.0)).abs() < 1e-6);
    assert!((stage_memory_mb(&m, 0, 1, 0) - base - 150.0).abs() < 1e-6, "the embedding");
    assert!((stage_memory_mb(&m, 9, 10, 0) - base - 160.0).abs() < 1e-6, "the head");
    assert!((stage_memory_mb(&m, 3, 5, 1000) - stage_memory_mb(&m, 3, 5, 0) - 2.0 * 8.0 * 1000.0 / 1024.0).abs() < 1e-6, "the KV of 2 layers for 1000 tokens");
}

#[test]
fn the_cost_of_a_model_file_is_read_from_its_header() {
    let f = fx("llama", 0xa23_c057);
    let g = Gguf::open_header(&f.full).unwrap();
    let c = model_cost(&g).unwrap();
    assert_eq!(c.layers.len(), crate::native::model::stage_tests::NL);
    assert_eq!(c.n_embd as usize, crate::native::model::stage_tests::SE);
    // kv per token per layer: 2 (k and v) * n_kv (2) * head_dim (32) * 2 bytes (f16)
    assert!(c.layers.iter().all(|l| l.kv_bytes_per_token == 2 * 2 * 32 * 2 && l.weight_bytes > 0 && l.state_bytes == 0));
    assert!(c.embed_bytes > 0 && c.head_bytes > 0);
    // every byte of the file's layers is counted once
    let total: u64 = c.layers.iter().map(|l| l.weight_bytes).sum::<u64>() + c.embed_bytes + c.head_bytes;
    assert!(total <= std::fs::metadata(&f.full).unwrap().len() && total > std::fs::metadata(&f.full).unwrap().len() / 2, "{total}");
}

#[test]
fn a_device_is_what_the_gate_says_and_nothing_a_client_sends() {
    let mut h = HeaderMap::new();
    assert_eq!(device_of(&h), "local");
    h.insert(DEVICE_HEADER, "abc123".parse().unwrap());
    assert_eq!(device_of(&h), "abc123");
    h.insert(DEVICE_HEADER, "x".repeat(65).parse().unwrap());
    assert_eq!(device_of(&h), "local", "an id of a wrong size is not trusted");
    // the gate: /api/stage is ordinary paired API, /api/machines is the owner's
    assert!(matches!(crate::lan::classify_for_test("/api/stage/open", &axum::http::Method::POST), "api"));
    assert!(matches!(crate::lan::classify_for_test("/api/machines/start", &axum::http::Method::POST), "manage"));
}
