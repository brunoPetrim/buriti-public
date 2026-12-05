//! API tests of the presets and folders (D139): a real HTTP server (axum) on a free port with a temporary data folder and an
//! engine that is never used. Token and Host rules, the whole life of a preset and of a folder, the assignment to
//! conversations, the clean-up when a conversation is deleted, and the coded errors.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use tokio::sync::RwLock;

use super::*;
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    server::{router, AppState, Engines},
};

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

struct Rig {
    port: u16,
    dir: std::path::PathBuf,
}

async fn rig() -> Rig {
    let dir = std::env::temp_dir().join(format!("buriti-org-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Idle);
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings::default()),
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
    Rig { port, dir }
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(20)).no_proxy().build().unwrap()
}

async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let url = format!("http://127.0.0.1:{}/api{path}", r.port);
    let mut req = client().request(method.parse().unwrap(), url).header("X-Buriti-Token", "t");
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.expect("request");
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    (code, serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

/// The code of a coded error answer (the body is the JSON text of the error).
fn code_in(v: &Value) -> String {
    // `call` parses the body: the coded error is a JSON object, so `code` is a field (a plain-text body stays a string)
    v.get("code").and_then(Value::as_str).map(str::to_string).or_else(|| v.as_str().and_then(crate::errcode::code_of)).unwrap_or_else(|| format!("not coded: {v}"))
}

async fn new_chat(r: &Rig, text: &str) -> String {
    let (_, c) = call(r, "POST", "/chats", None).await;
    let id = c["id"].as_str().unwrap().to_string();
    let (code, _) = call(r, "PUT", &format!("/chats/{id}"), Some(json!({ "title": text, "messages": [{ "role": "user", "content": text }], "model": "" }))).await;
    assert_eq!(code, 200);
    id
}

#[tokio::test]
async fn token_and_host_are_required() {
    let r = rig().await;
    let url = format!("http://127.0.0.1:{}/api/organize", r.port);
    assert_eq!(client().get(&url).send().await.unwrap().status().as_u16(), 401);
    assert_eq!(client().get(&url).header("X-Buriti-Token", "wrong").send().await.unwrap().status().as_u16(), 401);
    assert_eq!(client().get(&url).header("X-Buriti-Token", "t").header("Host", "evil.example").send().await.unwrap().status().as_u16(), 401);
    // nothing was created by the refused calls
    assert!(!r.dir.join("history").join("organize.bin").exists());
    let (code, v) = call(&r, "GET", "/organize", None).await;
    assert_eq!((code, v["presets"].as_array().map(Vec::len), v["folders"].as_array().map(Vec::len)), (200, Some(0), Some(0)));
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn a_preset_lives_from_creation_to_deletion() {
    let r = rig().await;
    let (code, p) = call(&r, "POST", "/organize/presets", Some(json!({ "name": "Reviewer", "system": "Review the code.", "temperature": 0.2, "ctx": 8192, "language": "Portugues" }))).await;
    assert_eq!(code, 200, "{p}");
    assert_eq!(p["prompt"], "Review the code.\n\nAlways reply in Portugues.");
    let id = p["id"].as_str().unwrap().to_string();
    // it is in the overview with the final prompt
    let (_, o) = call(&r, "GET", "/organize", None).await;
    assert_eq!(o["presets"][0]["id"], id.as_str());
    assert_eq!(o["presets"][0]["prompt"], p["prompt"]);
    assert_eq!(o["presets"][0]["ctx"], 8192);
    // replace
    let (code, p2) = call(&r, "PUT", &format!("/organize/presets/{id}"), Some(json!({ "name": "Reviewer 2", "system": "", "language": "" }))).await;
    assert_eq!(code, 200);
    assert_eq!((p2["id"].as_str(), p2["prompt"].as_str(), p2["temperature"].is_null()), (Some(id.as_str()), Some(""), true));
    // invalid values and unknown ids are coded errors with the right status
    let (code, e) = call(&r, "POST", "/organize/presets", Some(json!({ "name": " " }))).await;
    assert_eq!((code, code_in(&e).as_str()), (400, "err_org_name"));
    let (code, e) = call(&r, "POST", "/organize/presets", Some(json!({ "name": "x", "temperature": 3.5 }))).await;
    assert_eq!((code, code_in(&e).as_str()), (400, "err_org_value"));
    let (code, e) = call(&r, "POST", "/organize/presets", Some(json!({ "name": "x", "system": "y".repeat(9000) }))).await;
    assert_eq!((code, code_in(&e).as_str()), (400, "err_org_system"));
    let (code, e) = call(&r, "PUT", "/organize/presets/0000000000000000", Some(json!({ "name": "x" }))).await;
    assert_eq!((code, code_in(&e).as_str()), (404, "err_org_not_found"));
    let (code, _) = call(&r, "DELETE", &format!("/organize/presets/{id}"), None).await;
    assert_eq!(code, 200);
    let (code, e) = call(&r, "DELETE", &format!("/organize/presets/{id}"), None).await;
    assert_eq!((code, code_in(&e).as_str()), (404, "err_org_not_found"));
    // the file on disk is encrypted
    let raw = String::from_utf8_lossy(&std::fs::read(r.dir.join("history").join("organize.bin")).unwrap()).to_string();
    assert!(!raw.contains("Reviewer") && !raw.contains("Review the code"));
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn folders_and_assignments_follow_the_conversations() {
    let r = rig().await;
    let a = new_chat(&r, "first question").await;
    let b = new_chat(&r, "second question").await;
    let (_, f) = call(&r, "POST", "/organize/folders", Some(json!({ "name": "Work" }))).await;
    let fid = f["id"].as_str().unwrap().to_string();
    let (_, p) = call(&r, "POST", "/organize/presets", Some(json!({ "name": "P" }))).await;
    let pid = p["id"].as_str().unwrap().to_string();
    // assign: the folder to both, the preset to one
    for c in [&a, &b] {
        let (code, _) = call(&r, "PUT", &format!("/organize/chats/{c}"), Some(json!({ "folder": fid }))).await;
        assert_eq!(code, 200);
    }
    let (code, _) = call(&r, "PUT", &format!("/organize/chats/{a}"), Some(json!({ "preset": pid }))).await;
    assert_eq!(code, 200);
    let (_, o) = call(&r, "GET", "/organize", None).await;
    assert_eq!(o["assign"][&a], json!({ "folder": fid, "preset": pid }));
    assert_eq!(o["assign"][&b], json!({ "folder": fid }));
    // refused: a conversation that does not exist, a folder or preset that does not exist
    let (code, e) = call(&r, "PUT", "/organize/chats/ffffffffffffffff", Some(json!({ "folder": fid }))).await;
    assert_eq!((code, code_in(&e).as_str()), (404, "err_org_not_found"));
    let (code, e) = call(&r, "PUT", &format!("/organize/chats/{a}"), Some(json!({ "folder": "0000000000000000" }))).await;
    assert_eq!((code, code_in(&e).as_str()), (404, "err_org_not_found"));
    let (code, _) = call(&r, "PUT", "/organize/chats/..%2f..%2fkey", Some(json!({ "folder": fid }))).await;
    assert!(code == 404 || code == 400, "{code}");
    // the conversations themselves are untouched: same messages, and the list shows them (and no organize file)
    let (_, c) = call(&r, "GET", &format!("/chats/{a}"), None).await;
    assert_eq!(c["messages"][0]["content"], "first question");
    let (_, list) = call(&r, "GET", "/chats", None).await;
    assert_eq!(list.as_array().unwrap().len(), 2);
    // renaming keeps the id; deleting the folder keeps the conversations, drops the folder from them but keeps the preset
    let (code, rn) = call(&r, "PUT", &format!("/organize/folders/{fid}"), Some(json!({ "name": "Work 2" }))).await;
    assert_eq!((code, rn["name"].as_str(), rn["id"].as_str()), (200, Some("Work 2"), Some(fid.as_str())));
    let (code, _) = call(&r, "DELETE", &format!("/organize/folders/{fid}"), None).await;
    assert_eq!(code, 200);
    let (_, o) = call(&r, "GET", "/organize", None).await;
    assert_eq!(o["assign"][&a], json!({ "preset": pid }));
    assert!(o["assign"].get(&b).is_none(), "a conversation with neither is not listed");
    let (_, list) = call(&r, "GET", "/chats", None).await;
    assert_eq!(list.as_array().unwrap().len(), 2, "no conversation was deleted with the folder");
    // deleting a conversation: its assignment goes away at the next read
    let (code, _) = call(&r, "DELETE", &format!("/chats/{a}"), None).await;
    assert_eq!(code, 200);
    let (_, o) = call(&r, "GET", "/organize", None).await;
    assert!(o["assign"].as_object().unwrap().is_empty(), "{o}");
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn a_conversation_saved_again_keeps_its_folder() {
    // the web page saves the conversation (PUT /api/chats/{id}) after every answer: the folder must survive that
    let r = rig().await;
    let a = new_chat(&r, "q").await;
    let (_, f) = call(&r, "POST", "/organize/folders", Some(json!({ "name": "F" }))).await;
    let fid = f["id"].as_str().unwrap().to_string();
    call(&r, "PUT", &format!("/organize/chats/{a}"), Some(json!({ "folder": fid }))).await;
    let (code, _) = call(&r, "PUT", &format!("/chats/{a}"), Some(json!({ "title": "q", "messages": [{ "role": "user", "content": "q" }, { "role": "assistant", "content": "a" }], "model": "m.gguf" }))).await;
    assert_eq!(code, 200);
    let (_, o) = call(&r, "GET", "/organize", None).await;
    assert_eq!(o["assign"][&a]["folder"], fid.as_str());
    let _ = std::fs::remove_dir_all(&r.dir);
}
