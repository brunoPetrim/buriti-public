//! D126 (Translate helper): the web page sends a translation as an ordinary `/api/chat` request, with temperature 0 and a
//! `max_tokens` of its own, and keeps the result out of the conversation. This is what the SERVER has to guarantee for that:
//! the request is not saved anywhere (the history is written only by `PUT /api/chats/{id}`, never by `/api/chat`), it needs the
//! session token and a loopback `Host`, it reaches the engine exactly as sent (one user message, no system text added), and
//! it neither cancels nor jumps ahead of a chat that is already generating. Real HTTP server (axum), fake engine, no model.
//! Each check also runs with a planted bug and has to fail (`planted_bugs_are_caught`), so the checks have teeth.

use std::{
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc, Mutex,
    },
    time::Duration,
};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::{stream, StreamExt};
use tokio::sync::{mpsc, RwLock};

use super::*;
use crate::engine::{ByteStream, CompletionRequest, EngineStatus};

/// The planted bugs (`None` is the real behaviour).
#[derive(Clone, Copy, PartialEq, Debug)]
enum Bug {
    None,
    /// the engine side writes a conversation into the history folder, as a route that saves the chat would
    SavesToHistory,
    /// a newer request cancels the one that is generating (instead of waiting behind it)
    Preempts,
}

struct Fake {
    bug: Bug,
    history_dir: PathBuf,
    asked: Mutex<Vec<(Vec<(String, String)>, Option<f32>, Option<u32>)>>,
    /// the thinking switch of every request, in the order of `asked` (a74)
    thinking: Mutex<Vec<Option<bool>>>,
    events: Arc<Mutex<Vec<String>>>,
    /// a generation in progress (the "chat" of the user) and the flag a preempting engine raises to stop it
    running: Arc<AtomicBool>,
    stop_running: Arc<AtomicBool>,
    /// one request at a time, like the real engines
    session: Arc<Mutex<()>>,
    /// the loaded model's template takes typed translation content (D129)
    typed: AtomicBool,
    /// every request lasts about 600 ms (the translation route tests)
    all_long: AtomicBool,
}

#[async_trait]
impl Engine for Fake {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> EngineStatus {
        EngineStatus { state: "ready", message: None }
    }
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        let first = req.messages.last().map(|m| m.content.clone()).unwrap_or_default();
        self.thinking.lock().unwrap().push(req.sampling.enable_thinking);
        self.asked.lock().unwrap().push((req.messages.iter().map(|m| (m.role.clone(), m.content.clone())).collect(), req.temperature, req.max_tokens));
        if self.bug == Bug::SavesToHistory {
            std::fs::create_dir_all(&self.history_dir).unwrap();
            std::fs::write(self.history_dir.join("leak.chat"), b"x").unwrap();
        }
        let long = first.starts_with("long") || self.all_long.load(Ordering::SeqCst);
        if self.bug == Bug::Preempts && !long && self.running.load(Ordering::SeqCst) {
            self.stop_running.store(true, Ordering::SeqCst);
        }
        let (tx, mut rx) = mpsc::channel::<Bytes>(64);
        let (session, stop, me, is_running) = (self.session.clone(), self.stop_running.clone(), self.events.clone(), self.running.clone());
        tokio::task::spawn_blocking(move || {
            let _guard = session.lock().unwrap_or_else(|e| e.into_inner());
            me.lock().unwrap().push(format!("started:{first}"));
            let n = if long { 10 } else { 1 };
            if long {
                is_running.store(true, Ordering::SeqCst);
                stop.store(false, Ordering::SeqCst);
            }
            for i in 0..n {
                if long && stop.load(Ordering::SeqCst) {
                    me.lock().unwrap().push(format!("cancelled:{first}"));
                    is_running.store(false, Ordering::SeqCst);
                    return;
                }
                let text = if long { format!("w{i} ") } else { "Ola mundo".to_string() };
                let c = serde_json::json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": null }] });
                let _ = tx.blocking_send(Bytes::from(format!("data: {c}\n\n")));
                std::thread::sleep(Duration::from_millis(60));
            }
            me.lock().unwrap().push(format!("done:{first}"));
            if long {
                is_running.store(false, Ordering::SeqCst);
            }
            let _ = tx.blocking_send(Bytes::from_static(b"data: [DONE]\n\n"));
        });
        Ok(Box::pin(stream::poll_fn(move |cx| rx.poll_recv(cx)).map(|b| Ok::<Bytes, Box<dyn std::error::Error + Send + Sync>>(b))))
    }
    fn typed_translation(&self) -> bool {
        self.typed.load(Ordering::SeqCst)
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

struct Rig {
    port: u16,
    fake: Arc<Fake>,
    dir: PathBuf,
}

async fn rig(bug: Bug) -> Rig {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-translate-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let fake = Arc::new(Fake {
        bug,
        history_dir: dir.join("history"),
        asked: Mutex::new(vec![]),
        thinking: Mutex::new(vec![]),
        events: Arc::new(Mutex::new(vec![])),
        running: Arc::new(AtomicBool::new(false)),
        stop_running: Arc::new(AtomicBool::new(false)),
        session: Arc::new(Mutex::new(())),
        typed: AtomicBool::new(false),
        all_long: AtomicBool::new(false),
    });
    let engine: Arc<dyn Engine> = fake.clone();
    let settings = Settings { engine_kind: "native".into(), ..Settings::default() };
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
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    Rig { port, fake, dir }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(20)).no_proxy().build().unwrap()
}

/// What the web page sends for a translation: the long plain-text instruction as the only message, temperature 0, own limit.
fn ask(content: &str) -> Value {
    json!({ "messages": [{ "role": "user", "content": content }], "temperature": 0, "max_tokens": 300 })
}

async fn chat(port: u16, token: Option<&str>, body: &Value) -> (u16, String) {
    let mut r = client().post(format!("http://127.0.0.1:{port}/api/chat")).json(body);
    if let Some(t) = token {
        r = r.header("X-Buriti-Token", t);
    }
    let r = r.send().await.expect("request");
    (r.status().as_u16(), r.text().await.expect("body"))
}

/// Every file under `dir` with its size, sorted.
fn snapshot(dir: &std::path::Path) -> Vec<(String, u64)> {
    fn walk(d: &std::path::Path, root: &std::path::Path, out: &mut Vec<(String, u64)>) {
        if let Ok(rd) = std::fs::read_dir(d) {
            for e in rd.flatten() {
                let p = e.path();
                if p.is_dir() {
                    walk(&p, root, out);
                } else {
                    out.push((p.strip_prefix(root).unwrap().to_string_lossy().into_owned(), e.metadata().map(|m| m.len()).unwrap_or(0)));
                }
            }
        }
    }
    let mut v = vec![];
    walk(dir, dir, &mut v);
    v.sort();
    v
}

/// The translation is a one-off: answered, token required, reaches the engine as sent, and nothing is written to the history.
async fn check_one_off(bug: Bug) -> Result<(), String> {
    let r = rig(bug).await;
    let before = snapshot(&r.dir.join("history"));
    let prompt = "You are a professional English (en) to Portuguese (pt-BR) translator.\n\n\nHello world";
    // without the token, with a wrong one: refused, and the engine never hears of it
    for tok in [None, Some("wrong")] {
        let (code, _) = chat(r.port, tok, &ask(prompt)).await;
        if code != 401 {
            return Err(format!("token {tok:?}: expected 401, got {code}"));
        }
    }
    if !r.fake.asked.lock().unwrap().is_empty() {
        return Err("a refused request reached the engine".into());
    }
    // a foreign Host (DNS rebinding) is refused even with the token
    let bad = client().post(format!("http://127.0.0.1:{}/api/chat", r.port)).header("X-Buriti-Token", "t").header("Host", "evil.example").json(&ask(prompt)).send().await.map_err(|e| e.to_string())?;
    if bad.status().as_u16() != 401 {
        return Err(format!("foreign Host: expected 401, got {}", bad.status()));
    }
    let (code, body) = chat(r.port, Some("t"), &ask(prompt)).await;
    if code != 200 || !body.contains("Ola mundo") || !body.contains("[DONE]") {
        return Err(format!("bad answer {code}: {body}"));
    }
    let asked = r.fake.asked.lock().unwrap().clone();
    if asked.len() != 1 {
        return Err(format!("the engine got {} requests, expected 1", asked.len()));
    }
    let (msgs, temp, max) = &asked[0];
    if msgs.len() != 1 || msgs[0].0 != "user" || msgs[0].1 != prompt {
        return Err(format!("the engine got something else than the single user message as sent: {msgs:?}"));
    }
    if *temp != Some(0.0) || *max != Some(300) {
        return Err(format!("temperature/max_tokens did not arrive: {temp:?} {max:?}"));
    }
    if !HistoryStore::open(r.dir.join("history"), &r.dir.join("key.bin")).unwrap().list().is_empty() {
        return Err("a conversation appeared in the history".into());
    }
    let after = snapshot(&r.dir.join("history"));
    if before != after {
        return Err(format!("the history folder changed: {before:?} -> {after:?}"));
    }
    Ok(())
}

/// A chat is generating; the translation arrives meanwhile. The chat must finish whole (not cancelled, not cut), and the
/// translation runs right after it.
async fn check_waits_behind_chat(bug: Bug) -> Result<(), String> {
    let r = rig(bug).await;
    let port = r.port;
    let a = tokio::spawn(async move { chat(port, Some("t"), &ask("long chat")).await });
    // wait until the long one is really generating
    let t0 = std::time::Instant::now();
    while !r.fake.running.load(Ordering::SeqCst) {
        if t0.elapsed() > Duration::from_secs(5) {
            return Err("the long chat never started".into());
        }
        tokio::time::sleep(Duration::from_millis(10)).await;
    }
    let (code, body) = chat(port, Some("t"), &ask("translate me")).await;
    let (acode, abody) = a.await.map_err(|e| e.to_string())?;
    if code != 200 || !body.contains("Ola mundo") {
        return Err(format!("translation failed: {code} {body}"));
    }
    if acode != 200 || !abody.contains("w9 ") || !abody.contains("[DONE]") {
        return Err(format!("the chat was cut by the translation: {abody}"));
    }
    let ev = r.fake.events.lock().unwrap().clone();
    let pos = |s: &str| ev.iter().position(|x| x == s);
    match (pos("done:long chat"), pos("started:translate me")) {
        (Some(d), Some(s)) if d < s => Ok(()),
        _ => Err(format!("the translation did not wait for the chat: {ev:?}")),
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn translation_is_a_one_off_request_that_is_not_saved() {
    tokio::time::timeout(Duration::from_secs(30), check_one_off(Bug::None)).await.expect("timed out").unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn translation_waits_behind_a_running_chat_without_disturbing_it() {
    tokio::time::timeout(Duration::from_secs(30), check_waits_behind_chat(Bug::None)).await.expect("timed out").unwrap();
}

/// The checks above fail when the behaviour they guard is broken.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn planted_bugs_are_caught() {
    let e = tokio::time::timeout(Duration::from_secs(30), check_one_off(Bug::SavesToHistory)).await.expect("timed out");
    assert!(e.is_err(), "a save into the history went unnoticed");
    let e = tokio::time::timeout(Duration::from_secs(30), check_waits_behind_chat(Bug::Preempts)).await.expect("timed out");
    assert!(e.is_err(), "a translation that cancels the running chat went unnoticed");
}

/// D129: the catalog JSON the page loads carries `translation`, true for TranslateGemma, MADLAD-400 (a64), Hy-MT3 (a70) and TranslatePsy-AfriSLM (a74) only (the Translate button of the
/// chat is enabled from this flag). `drop_flag` plants the bug "the server forgets to send the field".
async fn check_catalog_flag(drop_flag: bool) -> Result<(), String> {
    let r = rig(Bug::None).await;
    let resp = client().get(format!("http://127.0.0.1:{}/api/catalog", r.port)).header("X-Buriti-Token", "t").send().await.map_err(|e| e.to_string())?;
    let j: Value = resp.json().await.map_err(|e| e.to_string())?;
    let entries = j["entries"].as_array().ok_or("no entries")?;
    if entries.len() != crate::catalog::CATALOG.len() {
        return Err("entries missing".into());
    }
    let mut yes = vec![];
    for e in entries {
        let flag = if drop_flag { Value::Null } else { e["translation"].clone() };
        match flag {
            Value::Bool(true) => yes.push(e["id"].as_str().unwrap_or("?").to_string()),
            Value::Bool(false) => {}
            other => return Err(format!("{}: `translation` is {other}, not a bool", e["id"])),
        }
    }
    if yes != ["translategemma-4b", "madlad400-3b-mt", "hy-mt3-1.8b", "afrislm-2b"] {
        return Err(format!("translation models: {yes:?}"));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn catalog_exposes_the_translation_flag_only_for_the_translation_models() {
    tokio::time::timeout(Duration::from_secs(30), check_catalog_flag(false)).await.expect("timed out").unwrap();
    // with teeth: a missing field, and a second entry flagged, are both caught
    let e = tokio::time::timeout(Duration::from_secs(30), check_catalog_flag(true)).await.expect("timed out");
    assert!(e.is_err(), "a catalog without the flag went unnoticed");
    let n = crate::catalog::CATALOG.iter().filter(|e| e.translation).count();
    assert_eq!(n, 4, "only four entries are translation models");
    assert!(crate::catalog::find("translategemma-4b").unwrap().translation);
}

/// D129: typed content on `/v1/chat/completions`. With a model whose template takes it, the engine receives the instruction of
/// the template (one user message); with any other model the part is flattened to its text exactly as before. `ignore_flag`
/// plants the bug "the instruction is built whatever the model".
async fn check_typed_content(ignore_flag: bool) -> Result<(), String> {
    let typed = json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "source_lang_code": "en", "target_lang_code": "pt-BR", "text": "How are you?" }] }] });
    let post = |port: u16, body: Value| async move {
        let r = client().post(format!("http://127.0.0.1:{port}/v1/chat/completions")).header("Authorization", "Bearer testkey").json(&body).send().await.map_err(|e| e.to_string())?;
        let code = r.status().as_u16();
        Ok::<(u16, String), String>((code, r.text().await.map_err(|e| e.to_string())?))
    };
    // a model that takes it
    let r = rig(Bug::None).await;
    r.fake.typed.store(!ignore_flag, Ordering::SeqCst);
    let (code, body) = post(r.port, typed.clone()).await?;
    if code != 200 {
        return Err(format!("typed, translation model: {code} {body}"));
    }
    let asked = r.fake.asked.lock().unwrap().clone();
    let want = "You are a professional English (en) to Portuguese (pt-BR) translator. Your goal is to accurately convey the meaning and nuances of the original English text while adhering to Portuguese grammar, vocabulary, and cultural sensitivities.\nProduce only the Portuguese translation, without any additional explanations or commentary. Please translate the following English text into Portuguese:\n\n\nHow are you?";
    if asked.len() != 1 || asked[0].0 != vec![("user".to_string(), want.to_string())] {
        return Err(format!("the engine got {:?}", asked.first()));
    }
    // an unknown code and a bad part are refused with the English text of the coded error, and never reach the engine
    let mut bad = typed.clone();
    bad["messages"][0]["content"][0]["target_lang_code"] = json!("klingon");
    let (code, body) = post(r.port, bad).await?;
    if code != 400 || !body.contains("Unknown language code 'klingon'") || r.fake.asked.lock().unwrap().len() != 1 {
        return Err(format!("unknown code: {code} {body}"));
    }
    // any other model: the typed part is just its text, as before
    let r2 = rig(Bug::None).await;
    r2.fake.typed.store(ignore_flag, Ordering::SeqCst);
    let (code, body) = post(r2.port, typed).await?;
    if code != 200 {
        return Err(format!("typed, other model: {code} {body}"));
    }
    let asked = r2.fake.asked.lock().unwrap().clone();
    if asked.len() != 1 || asked[0].0 != vec![("user".to_string(), "How are you?".to_string())] {
        return Err(format!("another model got {:?}", asked.first()));
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn typed_translation_content_only_for_models_whose_template_takes_it() {
    tokio::time::timeout(Duration::from_secs(30), check_typed_content(false)).await.expect("timed out").unwrap();
    let e = tokio::time::timeout(Duration::from_secs(30), check_typed_content(true)).await.expect("timed out");
    assert!(e.is_err(), "ignoring the model's template went unnoticed");
}

// ------------------------------------------------------------------ D129: POST /api/translate (its own model and engine)

const TG_FILE: &str = "translategemma-4b-it-Q4_K_M.gguf";

/// A fake "translation engine", separate from the chat engine of the rig, installed for this server (as the real route builds
/// a second own-engine instance). `slow` makes every answer last about 600 ms.
fn translator_fake(r: &Rig, slow: bool) -> Arc<Fake> {
    let f = Arc::new(Fake {
        bug: Bug::None,
        history_dir: r.dir.join("history"),
        asked: Mutex::new(vec![]),
        thinking: Mutex::new(vec![]),
        events: Arc::new(Mutex::new(vec![])),
        running: Arc::new(AtomicBool::new(false)),
        stop_running: Arc::new(AtomicBool::new(false)),
        session: Arc::new(Mutex::new(())),
        typed: AtomicBool::new(false),
        all_long: AtomicBool::new(false),
    });
    f.all_long.store(slow, Ordering::SeqCst);
    let e: Arc<dyn Engine> = f.clone();
    crate::translate::install_for_test(r.port, e);
    f
}

fn install_model(r: &Rig, file: &str) {
    std::fs::create_dir_all(r.dir.join("models")).unwrap();
    std::fs::write(r.dir.join("models").join(file), b"GGUF\x03\0\0\0 not a real model").unwrap();
}

async fn translate(port: u16, token: Option<&str>, host: Option<&str>, body: &Value) -> Result<(u16, String), String> {
    let mut rq = client().post(format!("http://127.0.0.1:{port}/api/translate")).json(body);
    if let Some(t) = token {
        rq = rq.header("X-Buriti-Token", t);
    }
    if let Some(h) = host {
        rq = rq.header("Host", h);
    }
    match rq.send().await {
        Ok(r) => Ok((r.status().as_u16(), r.text().await.map_err(|e| e.to_string())?)),
        Err(e) if e.is_request() => Ok((0, e.to_string())), // a refusal that closed the connection first
        Err(e) => Err(e.to_string()),
    }
}

fn tbody(model: &str) -> Value {
    json!({ "model": model, "source": "en", "target": "pt-BR", "text": "How are you?", "max_tokens": 64 })
}

/// Sets the fixed test RAM (16 GiB) while the translate route tests run and puts the real measurement back afterwards.
/// Reference-counted: several route tests run in parallel and the last one out restores the real measurement.
static RAM_USERS: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
struct RamGuard;
impl RamGuard {
    fn roomy() -> RamGuard {
        use std::sync::atomic::Ordering::SeqCst;
        RAM_USERS.fetch_add(1, SeqCst);
        crate::embeddings::TEST_RAM_MB.store(16_384, SeqCst);
        RamGuard
    }
}
impl Drop for RamGuard {
    fn drop(&mut self) {
        use std::sync::atomic::Ordering::SeqCst;
        if RAM_USERS.fetch_sub(1, SeqCst) == 1 {
            crate::embeddings::TEST_RAM_MB.store(0, SeqCst);
        }
    }
}

async fn check_translate_route(skip_busy: bool) -> Result<(), String> {
    let _ram = RamGuard::roomy();
    let r = rig(Bug::None).await;
    let tf = translator_fake(&r, false);
    let before = snapshot(&r.dir.join("history"));
    // token and Host
    for (tok, host) in [(None, None), (Some("wrong"), None), (Some("t"), Some("evil.example"))] {
        let (code, _) = translate(r.port, tok, host, &tbody("translategemma-4b")).await?;
        if code == 200 {
            return Err(format!("token {tok:?} host {host:?} was accepted"));
        }
    }
    // a model that is not a translation model, and one that is not installed: coded, and the engine is never asked
    let (code, body) = translate(r.port, Some("t"), None, &tbody("qwen2.5-0.5b-instruct-q4_k_m")).await?;
    if code != 400 || !body.contains("err_tr_model_not_allowed") {
        return Err(format!("not a translation model: {code} {body}"));
    }
    let (code, body) = translate(r.port, Some("t"), None, &tbody("translategemma-4b")).await?;
    if code != 404 || !body.contains("err_tr_not_installed") {
        return Err(format!("not installed: {code} {body}"));
    }
    let mut bad = tbody("translategemma-4b");
    bad["target"] = json!("klingon");
    install_model(&r, TG_FILE);
    let (code, body) = translate(r.port, Some("t"), None, &bad).await?;
    if code != 400 || !body.contains("err_typed_lang") {
        return Err(format!("unknown language: {code} {body}"));
    }
    if !tf.asked.lock().unwrap().is_empty() {
        return Err("a refused request reached the engine".into());
    }
    // installed: it streams the answer of the TRANSLATION engine; the chat engine is never touched; the history is untouched
    let (code, body) = translate(r.port, Some("t"), None, &tbody("translategemma-4b")).await?;
    if code != 200 || !body.contains("Ola mundo") || !body.contains("[DONE]") {
        return Err(format!("translation: {code} {body}"));
    }
    let asked = tf.asked.lock().unwrap().clone();
    let want = "You are a professional English (en) to Portuguese (pt-BR) translator. Your goal is to accurately convey the meaning and nuances of the original English text while adhering to Portuguese grammar, vocabulary, and cultural sensitivities.\nProduce only the Portuguese translation, without any additional explanations or commentary. Please translate the following English text into Portuguese:\n\n\nHow are you?";
    if asked.len() != 1 || asked[0].0 != vec![("user".to_string(), want.to_string())] || asked[0].1 != Some(0.0) || asked[0].2 != Some(64) {
        return Err(format!("the translation engine got {asked:?}"));
    }
    if !r.fake.asked.lock().unwrap().is_empty() {
        return Err("the CHAT engine was used by a translation".into());
    }
    if snapshot(&r.dir.join("history")) != before {
        return Err("the history folder changed".into());
    }
    // the same model chosen by its file name works too, and a local file named translategemma* is accepted
    install_model(&r, "my-translategemma-test.gguf");
    for m in [TG_FILE, "my-translategemma-test.gguf"] {
        let (code, _) = translate(r.port, Some("t"), None, &tbody(m)).await?;
        if code != 200 {
            return Err(format!("by file name {m}: {code}"));
        }
    }
    // one at a time: while one runs, another gets the coded busy error; after it ends (or the page cancels) it works again
    let tf2 = translator_fake(&r, true);
    let port = r.port;
    let first = tokio::spawn(async move { translate(port, Some("t"), None, &tbody("translategemma-4b")).await });
    let t0 = std::time::Instant::now();
    while tf2.events.lock().unwrap().is_empty() {
        if t0.elapsed() > Duration::from_secs(5) {
            return Err("the slow translation never started".into());
        }
        tokio::time::sleep(Duration::from_millis(20)).await;
    }
    if !skip_busy {
        let (code, body) = translate(r.port, Some("t"), None, &tbody("translategemma-4b")).await?;
        if code != 409 || !body.contains("err_tr_busy") {
            return Err(format!("busy: {code} {body}"));
        }
    }
    let (code, _) = first.await.map_err(|e| e.to_string())??;
    if code != 200 {
        return Err(format!("the running translation: {code}"));
    }
    // cancel: the page drops the connection; the engine is free again for the next translation
    let url = format!("http://127.0.0.1:{}/api/translate", r.port);
    let mut resp = client().post(url).header("X-Buriti-Token", "t").json(&tbody("translategemma-4b")).send().await.map_err(|e| e.to_string())?;
    let _ = resp.chunk().await;
    drop(resp);
    let t0 = std::time::Instant::now();
    loop {
        let (code, _) = translate(r.port, Some("t"), None, &tbody("translategemma-4b")).await?;
        if code == 200 {
            break;
        }
        if code != 409 || t0.elapsed() > Duration::from_secs(10) {
            return Err(format!("after a cancel the route stayed busy: {code}"));
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    Ok(())
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn translate_route_uses_its_own_engine_and_model() {
    tokio::time::timeout(Duration::from_secs(60), check_translate_route(false)).await.expect("timed out").unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn translate_models_route_lists_models_with_state_and_tiers() {
    let r = rig(Bug::None).await;
    let get = |p: &'static str| {
        let port = r.port;
        async move { client().get(format!("http://127.0.0.1:{port}{p}")).header("X-Buriti-Token", "t").send().await.unwrap().json::<Value>().await.unwrap() }
    };
    let j = get("/api/translate/models").await;
    let m = &j["models"].as_array().unwrap();
    assert_eq!(m.len(), 4 + crate::translate_opus::MODELS.len(), "{j}");
    // a71: the Opus-MT models come last, each with its own languages on each side
    let o = m.iter().find(|x| x["id"] == "opus-mt-en-pt").unwrap();
    assert!(o["seq2seq"] == true && o["installed"] == false && o["src_langs"] == json!(["en", "en-GB"]) && o["langs"] == json!(["pt-BR", "pt-PT"]) && o["weak_langs"].is_null());
    assert!(o["opus"]["license"].as_str().unwrap().contains("CC-BY 4.0") && o["opus"]["job"] == "translate:opus-mt-en-pt" && m[0]["opus"].is_null() && m[0]["src_langs"].is_null());
    // a64: the encoder-decoder model says which languages it has and has no accuracy table
    assert_eq!((m[1]["id"].as_str(), m[1]["installed"].as_bool(), m[1]["seq2seq"].as_bool()), (Some("madlad400-3b-mt"), Some(false), Some(true)));
    assert!(m[1]["langs"].as_array().unwrap().iter().any(|l| l == "pt-BR") && m[1]["weak_langs"].as_array().unwrap().iter().any(|l| l == "pap") && m[1]["tiers"].is_null());
    assert!(m[0]["seq2seq"] == false && m[0]["langs"].is_null() && m[0]["weak_langs"].is_null() && m[0]["plain"] == false && m[1]["plain"] == false);
    // a70: Hy-MT3 is asked like a chat model and has its own languages
    assert!(m[2]["id"] == "hy-mt3-1.8b" && m[2]["seq2seq"] == false && m[2]["plain"] == true && m[2]["tiers"].is_null() && m[2]["tier_cutoff"].is_null());
    let has = |c: &str| m[2]["langs"].as_array().unwrap().iter().any(|l| l == c);
    assert!(has("pt-BR") && has("ht") && has("nb") && !has("yo") && !has("pap"));
    // a74: TranslatePsy-AfriSLM is a chat model with its own languages and English on one side of every pair
    assert!(m[3]["id"] == "afrislm-2b" && m[3]["seq2seq"] == false && m[3]["plain"] == false && m[3]["tiers"].is_null() && m[3]["opus"].is_null() && m[3]["src_langs"].is_null());
    assert_eq!(m[3]["pivot"], json!(["en", "en-GB"]));
    assert!(m[0]["pivot"].is_null() && m[1]["pivot"].is_null() && m[2]["pivot"].is_null() && o["pivot"].is_null(), "only that model has the rule");
    let afri = |c: &str| m[3]["langs"].as_array().unwrap().iter().any(|l| l == c);
    assert!(m[3]["langs"].as_array().unwrap().len() == 21 && afri("en") && afri("yo") && afri("om") && afri("wo") && afri("st") && !afri("pt-BR") && !afri("pap"));
    assert_eq!((m[0]["id"].as_str(), m[0]["installed"].as_bool()), (Some("translategemma-4b"), Some(false)));
    assert!(m[0]["size"].as_u64().unwrap() > 1_000_000_000);
    assert_eq!(m[0]["tiers"]["pt-BR"]["tier"], "well");
    assert_eq!(m[0]["tiers"]["zu"]["tier"], "less");
    assert_eq!(m[0]["tiers"]["yo"]["tier"], "none");
    assert!(m[0]["tier_cutoff"].as_f64().unwrap() > 5.0);
    install_model(&r, TG_FILE);
    install_model(&r, "other-TranslateGemma-12b.gguf");
    install_model(&r, "llama-3.2-1b.gguf");
    let j = get("/api/translate/models").await;
    let m = j["models"].as_array().unwrap();
    assert_eq!(m.len(), 5 + crate::translate_opus::MODELS.len(), "{j}");
    assert_eq!(m[0]["installed"], true);
    assert_eq!((m[1]["id"].as_str(), m[1]["installed"].as_bool()), (Some("madlad400-3b-mt"), Some(false)));
    assert_eq!(m[4]["id"], "other-TranslateGemma-12b.gguf");
    assert_eq!((m[4]["installed"].as_bool(), m[4]["seq2seq"].as_bool()), (Some(true), Some(false)));
    assert!(m[4]["pivot"].is_null() && m[4]["langs"].is_null(), "a TranslateGemma file is not taken for the other family");
}

/// a64: an encoder-decoder model gets the plain text and the target in the role, never the written instruction of TranslateGemma.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a64_mt_the_route_sends_the_plain_text_to_the_dedicated_model() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let _ram = RamGuard::roomy();
        let r = rig(Bug::None).await;
        let tf = translator_fake(&r, false);
        install_model(&r, crate::catalog::find("madlad400-3b-mt").unwrap().file);
        let ask = |target: &str, beams: Option<u64>| json!({ "model": "madlad400-3b-mt", "source": "auto", "target": target, "text": " How are you? ", "beams": beams });
        let (code, body) = translate(r.port, Some("t"), None, &ask("klingon", None)).await.unwrap();
        assert!(code == 400 && body.contains("err_tr_lang_model"), "{code} {body}");
        assert!(tf.asked.lock().unwrap().is_empty(), "a refused request reached the engine");
        for (beams, role) in [(None, "translate:pap:1"), (Some(3), "translate:pap:3"), (Some(99), "translate:pap:4")] {
            let (code, body) = translate(r.port, Some("t"), None, &ask("pap", beams)).await.unwrap();
            assert_eq!(code, 200, "{body}");
            assert_eq!(tf.asked.lock().unwrap().last().unwrap().0, vec![(role.to_string(), "How are you?".to_string())]);
        }
        assert!(r.fake.asked.lock().unwrap().is_empty(), "the CHAT engine was used by a translation");
    })
    .await
    .expect("timed out");
}

/// a71: an Opus-MT model gets the plain text too, with four beams unless the request says otherwise, and only in its own direction; its download
/// and its removal are the owner's.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a71_opus_the_route_sends_the_text_in_the_direction_of_the_model() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let _ram = RamGuard::roomy();
        let r = rig(Bug::None).await;
        let tf = translator_fake(&r, false);
        let ask = |source: &str, target: &str, beams: Option<u64>| json!({ "model": "opus-mt-en-pt", "source": source, "target": target, "text": " How are you? ", "beams": beams });
        let (code, body) = translate(r.port, Some("t"), None, &ask("en", "pt-BR", None)).await.unwrap();
        assert!(code == 404 && body.contains("err_opus_not_installed"), "{code} {body}");
        let file = crate::translate_opus::find("opus-mt-en-pt").unwrap().file();
        std::fs::create_dir_all(r.dir.join("models/translate/opus-mt-en-pt")).unwrap();
        install_model(&r, &file);
        for (s, t) in [("pt-BR", "en"), ("es", "pt-BR"), ("en", "es")] {
            let (code, body) = translate(r.port, Some("t"), None, &ask(s, t, None)).await.unwrap();
            assert!(code == 400 && body.contains("err_tr_lang_model"), "{s} -> {t}: {code} {body}");
        }
        assert!(tf.asked.lock().unwrap().is_empty(), "a refused request reached the engine");
        for (s, beams, role) in [("en", None, "translate:pt-PT:4"), ("auto", Some(1), "translate:pt-PT:1")] {
            let (code, body) = translate(r.port, Some("t"), None, &ask(s, "pt-PT", beams)).await.unwrap();
            assert_eq!(code, 200, "{body}");
            assert_eq!(tf.asked.lock().unwrap().last().unwrap().0, vec![(role.to_string(), "How are you?".to_string())]);
        }
        let act = |what: &str, id: &str| client().post(format!("http://127.0.0.1:{}/api/translate/opus/{what}", r.port)).header("X-Buriti-Token", "t").json(&json!({ "id": id })).send();
        assert_eq!(act("download", "../x").await.unwrap().status().as_u16(), 404, "only the models of the list");
        // the stream of the last answer may end a moment after the page read it: the translator is free again soon
        let mut code = 409;
        for _ in 0..100 {
            code = act("delete", "opus-mt-en-pt").await.unwrap().status().as_u16();
            if code != 409 {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        assert!(code == 200 && !r.dir.join("models/translate/opus-mt-en-pt").exists(), "{code}");
    })
    .await
    .expect("timed out");
}

/// a70: Hy-MT3 gets the short instruction of its card, never the long one of TranslateGemma nor the role of the encoder-decoder.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a70_hymt_the_route_sends_the_instruction_of_the_card() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let _ram = RamGuard::roomy();
        let r = rig(Bug::None).await;
        let tf = translator_fake(&r, false);
        install_model(&r, crate::catalog::find("hy-mt3-1.8b").unwrap().file);
        let ask = |target: &str| json!({ "model": "hy-mt3-1.8b", "source": "auto", "target": target, "text": " How are you? " });
        let (code, body) = translate(r.port, Some("t"), None, &ask("yo")).await.unwrap();
        assert!(code == 400 && body.contains("err_tr_lang_model"), "{code} {body}");
        assert!(tf.asked.lock().unwrap().is_empty(), "a refused request reached the engine");
        let (code, body) = translate(r.port, Some("t"), None, &ask("zh-Hant")).await.unwrap();
        assert_eq!(code, 200, "{body}");
        let want = "Translate the following text into Traditional Chinese. Note that you should only output the translated result without any additional explanation:\n\nHow are you?";
        assert_eq!(tf.asked.lock().unwrap().last().unwrap().0, vec![("user".to_string(), want.to_string())]);
    })
    .await
    .expect("timed out");
}

/// a74: TranslatePsy-AfriSLM gets the system and the user message of its card with the thinking off; a pair without English, "detect" into English and
/// a language it does not have never reach the engine. Another size of the family, installed by hand, is asked the same way; the other models keep
/// their single message and their thinking switch untouched.
#[tokio::test(flavor = "multi_thread", worker_threads = 4)]
async fn a74_afri_the_route_sends_the_two_messages_of_the_card() {
    tokio::time::timeout(Duration::from_secs(60), async {
        let _ram = RamGuard::roomy();
        let r = rig(Bug::None).await;
        let tf = translator_fake(&r, false);
        install_model(&r, crate::catalog::find("afrislm-2b").unwrap().file);
        let ask = |model: &str, source: &str, target: &str| json!({ "model": model, "source": source, "target": target, "text": " How are you? " });
        for (s, t) in [("sw", "yo"), ("auto", "en"), ("en", "pt-BR"), ("pt-BR", "en"), ("en", "en-GB")] {
            let (code, body) = translate(r.port, Some("t"), None, &ask("afrislm-2b", s, t)).await.unwrap();
            assert!(code == 400 && body.contains(if t == "en-GB" { "err_tr_bad_request" } else { "err_tr_lang_model" }), "{s} to {t}: {code} {body}");
        }
        assert!(tf.asked.lock().unwrap().is_empty(), "a refused request reached the engine");
        let system = |s: &str, t: &str| format!("You are a professional {s} to {t} translator. Your goal is to accurately convey the meaning and nuances of the original {s} text while adhering to {t} grammar, vocabulary, and cultural sensitivities. Produce only the {t} translation, without any additional explanations or commentary. ");
        let user = |s: &str, t: &str| format!("Please translate the following {s} text into {t}: How are you?.\n\nTranslation:");
        for (s, t, sn, tn) in [("auto", "yo", "English", "Yoruba"), ("en", "rw", "English", "Kinyarwanda"), ("om", "en", "Oromo", "English")] {
            let (code, body) = translate(r.port, Some("t"), None, &ask("afrislm-2b", s, t)).await.unwrap();
            assert_eq!(code, 200, "{s} to {t}: {body}");
            let last = tf.asked.lock().unwrap().last().unwrap().clone();
            assert_eq!(last.0, vec![("system".to_string(), system(sn, tn)), ("user".to_string(), user(sn, tn))], "{s} to {t}");
            assert_eq!(last.1, Some(0.0), "temperature 0, as the card asks");
            assert_eq!(tf.thinking.lock().unwrap().last().copied(), Some(Some(false)), "{s} to {t}: the thinking is off");
        }
        // another size of the family, put in the folder by hand
        install_model(&r, "TranslatePsy-AfriSLM-0.8B-Q8_0.gguf");
        let (code, body) = translate(r.port, Some("t"), None, &ask("TranslatePsy-AfriSLM-0.8B-Q8_0.gguf", "en", "zu")).await.unwrap();
        assert_eq!(code, 200, "{body}");
        assert_eq!(tf.asked.lock().unwrap().last().unwrap().0.len(), 2);
        assert_eq!(tf.thinking.lock().unwrap().last().copied(), Some(Some(false)));
        // the other chat models keep one message and the default of the template
        install_model(&r, crate::catalog::find("hy-mt3-1.8b").unwrap().file);
        let (code, body) = translate(r.port, Some("t"), None, &ask("hy-mt3-1.8b", "auto", "sw")).await.unwrap();
        assert_eq!(code, 200, "{body}");
        assert_eq!(tf.asked.lock().unwrap().last().unwrap().0.len(), 1);
        assert_eq!(tf.thinking.lock().unwrap().last().copied(), Some(None));
    })
    .await
    .expect("timed out");
}

/// The route accepts every catalog entry flagged `translation`, whatever its `native` flag says: the check goes through
/// `resolve`, which never reads `native`.
#[test]
fn translation_entries_resolve_whatever_their_native_flag() {
    let dir = std::env::temp_dir().join(format!("buriti-tr-resolve-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let flagged: Vec<_> = crate::catalog::CATALOG.iter().filter(|e| e.translation).collect();
    assert!(!flagged.is_empty());
    for e in flagged {
        std::fs::write(dir.join(e.file), b"GGUF\x03\0\0\0").unwrap();
        let (m, p) = crate::translate::resolve(&dir, e.id).unwrap_or_else(|x| panic!("{}: {x}", e.id));
        assert!(m.installed && p.ends_with(e.file), "{} (native = {})", e.id, e.native);
    }
    // an entry without the flag is refused even when installed
    let other = crate::catalog::CATALOG.iter().find(|e| !e.translation && !e.embedding).unwrap();
    std::fs::write(dir.join(other.file), b"GGUF\x03\0\0\0").unwrap();
    assert!(crate::translate::resolve(&dir, other.id).is_err());
    let _ = std::fs::remove_dir_all(&dir);
}
