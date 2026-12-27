//! Tests of the rename and the import of conversations: the parser on hand-written fixtures and the routes on a real HTTP server.

use std::{sync::Arc, time::Duration};

use async_trait::async_trait;
use tokio::sync::RwLock;

use super::*;
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    server::{router, AppState, Engines},
};

/// A ChatGPT conversation with a branch: u2a was abandoned (regenerated), u2b is on the visible path to `current_node`.
fn gpt_conv() -> Value {
    json!({
        "title": "  Trip\nplan ",
        "create_time": 1700000000.5,
        "update_time": 1700000900.9,
        "current_node": "a2",
        "mapping": {
            "root": { "id": "root", "message": null, "parent": null, "children": ["sys"] },
            "sys": { "id": "sys", "parent": "root", "children": ["u1"], "message": { "author": { "role": "system" }, "create_time": null, "content": { "content_type": "text", "parts": [""] }, "metadata": { "is_visually_hidden_from_conversation": true } } },
            "u1": { "id": "u1", "parent": "sys", "children": ["a1"], "message": { "author": { "role": "user" }, "create_time": 1700000001.0, "content": { "content_type": "text", "parts": ["Where to go?"] } } },
            "a1": { "id": "a1", "parent": "u1", "children": ["u2a", "u2b"], "message": { "author": { "role": "assistant" }, "create_time": 1700000002.0, "content": { "content_type": "text", "parts": ["Lisbon or Porto."] } } },
            "u2a": { "id": "u2a", "parent": "a1", "children": [], "message": { "author": { "role": "user" }, "create_time": 1700000003.0, "content": { "content_type": "text", "parts": ["ABANDONED BRANCH"] } } },
            "u2b": { "id": "u2b", "parent": "a1", "children": ["t1"], "message": { "author": { "role": "user" }, "create_time": 1700000004.0, "content": { "content_type": "multimodal_text", "parts": [{ "content_type": "image_asset_pointer", "asset_pointer": "file-x" }, "Porto, please."] } } },
            "t1": { "id": "t1", "parent": "u2b", "children": ["e1"], "message": { "author": { "role": "tool" }, "create_time": 1700000005.0, "content": { "content_type": "text", "parts": ["TOOL OUTPUT"] } } },
            "e1": { "id": "e1", "parent": "t1", "children": ["c1"], "message": { "author": { "role": "assistant" }, "create_time": 1700000006.0, "content": { "content_type": "text", "parts": ["   "] } } },
            "c1": { "id": "c1", "parent": "e1", "children": ["a2"], "message": { "author": { "role": "assistant" }, "create_time": 1700000007.0, "content": { "content_type": "code", "text": "print(1)" } } },
            "a2": { "id": "a2", "parent": "c1", "children": [], "message": { "author": { "role": "assistant" }, "create_time": 1700000008.0, "content": { "content_type": "text", "parts": ["Porto it is.", "Enjoy."] } } }
        }
    })
}

fn gpt_file() -> String {
    json!([gpt_conv()]).to_string()
}

#[test]
fn chatgpt_tree_is_walked_from_current_node_in_order() {
    let p = parse(&gpt_file()).unwrap();
    assert_eq!(p.format, "chatgpt");
    assert_eq!(p.chats.len(), 1);
    let c = &p.chats[0];
    let got: Vec<(&str, &str)> = c.messages.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
    assert_eq!(got, vec![("user", "Where to go?"), ("assistant", "Lisbon or Porto."), ("user", "Porto, please."), ("assistant", "Porto it is.\nEnjoy.")]);
    // timestamps are kept, the title is cleaned, the model stays empty (it is a local model file name)
    assert_eq!((c.created, c.updated), (1700000000, 1700000900));
    assert_eq!(c.title, "Trip plan");
    assert_eq!(c.model, "");
    // the hidden system message, the tool message and the code result were skipped and counted; the empty one was not
    assert_eq!(p.skipped_messages, 3);
    assert_eq!(p.empty_chats, 0);
    assert_eq!(p.message_count(), 4);
}

#[test]
fn chatgpt_without_current_node_takes_the_newest_message() {
    let mut conv = gpt_conv();
    conv.as_object_mut().unwrap().remove("current_node");
    conv["title"] = Value::Null;
    let p = parse(&json!([conv]).to_string()).unwrap();
    let c = &p.chats[0];
    assert_eq!(c.messages.last().unwrap().content, "Porto it is.\nEnjoy.");
    assert_eq!(c.title, "Where to go?"); // no title: the first question
}

#[test]
fn a_cycle_in_the_parents_does_not_loop() {
    let conv = json!({ "title": "x", "current_node": "a", "mapping": {
        "a": { "parent": "b", "message": { "author": { "role": "user" }, "content": { "content_type": "text", "parts": ["one"] } } },
        "b": { "parent": "a", "message": { "author": { "role": "assistant" }, "content": { "content_type": "text", "parts": ["two"] } } } } });
    let p = parse(&json!([conv]).to_string()).unwrap();
    assert_eq!(p.chats[0].messages.len(), 2);
}

#[test]
fn conversations_without_text_are_counted_and_an_empty_result_is_an_error() {
    let only_sys = json!({ "title": "s", "current_node": "a", "mapping": { "a": { "parent": null, "message": { "author": { "role": "system" }, "content": { "content_type": "text", "parts": ["rules"] } } } } });
    let p = parse(&json!([only_sys.clone(), gpt_conv()]).to_string()).unwrap();
    assert_eq!((p.chats.len(), p.empty_chats), (1, 1));
    let e = parse(&json!([only_sys]).to_string()).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_import_empty"));
    let e = parse("[]").unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_import_empty"));
}

#[test]
fn malformed_and_foreign_files_are_refused_in_english() {
    let e = parse("{ not json").unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_import_json"));
    assert!(crate::errcode::english(&e).starts_with("the file is not valid JSON"), "{e}");
    for foreign in ["{\"hello\":1}", "[1,2,3]", "[{\"title\":\"x\"}]", "\"text\"", "{\"format\":\"buriti-chats\"}"] {
        let e = parse(foreign).unwrap_err();
        assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_import_format"), "{foreign}");
    }
}

#[test]
fn a_file_over_the_cap_is_refused_before_parsing() {
    let big = format!("[\"{}\"]", "a".repeat(MAX_FILE_BYTES));
    let e = parse(&big).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_import_big"));
    assert_eq!(status_of(&e), StatusCode::PAYLOAD_TOO_LARGE);
}

#[test]
fn caps_on_messages_and_conversations() {
    // a long message is cut and counted
    let long = "x".repeat(MAX_MSG_CHARS + 50);
    let f = json!({ "format": BURITI_FORMAT, "version": 1, "chats": [{ "title": "t", "messages": [{ "role": "user", "content": long }] }] });
    let p = parse(&f.to_string()).unwrap();
    assert_eq!(p.chats[0].messages[0].content.chars().count(), MAX_MSG_CHARS);
    assert_eq!(p.truncated_messages, 1);
    // more conversations than the cap: the newest are kept
    let chats: Vec<Value> = (0..MAX_CHATS + 3).map(|i| json!({ "title": format!("c{i}"), "updated": 1000 + i, "messages": [{ "role": "user", "content": "q" }] })).collect();
    let p = parse(&json!({ "format": BURITI_FORMAT, "chats": chats }).to_string()).unwrap();
    assert_eq!((p.chats.len(), p.dropped_chats), (MAX_CHATS, 3));
    assert_eq!(p.chats[0].title, format!("c{}", MAX_CHATS + 2));
    assert!(!p.chats.iter().any(|c| c.title == "c0"));
}

#[test]
fn buriti_format_keeps_roles_attachments_and_skips_the_rest() {
    let f = json!({ "format": BURITI_FORMAT, "version": 1, "chats": [{ "title": "Mine", "created": 10, "updated": 20, "model": "m.gguf", "messages": [
        { "role": "system", "content": "be brief" },
        { "role": "user", "content": "hi", "attachments": [{ "name": "a.rs", "size": 3, "kind": "code", "text": "SECRET" }] },
        { "role": "tool", "content": "no" },
        { "role": "assistant", "content": "  " },
        { "role": "assistant", "content": "hello" }, { "nonsense": true } ] }] });
    let p = parse(&f.to_string()).unwrap();
    let c = &p.chats[0];
    assert_eq!((c.title.as_str(), c.created, c.updated, c.model.as_str()), ("Mine", 10, 20, "m.gguf"));
    let roles: Vec<&str> = c.messages.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, [NOTE, "user", "assistant"]);
    assert_eq!(c.messages[1].attachments.len(), 1);
    assert!(!serde_json::to_string(&c.messages[1]).unwrap().contains("SECRET"));
    assert_eq!(p.skipped_messages, 2);
}

/// Plants `BURITI_PLANT_A63_SEC=24` (a `system` message stays one) and 25 (a note is lost when the export is imported again).
#[test]
fn a63_the_instructions_of_a_file_become_a_note_and_stay_one() {
    let sys = json!({ "title": "s", "current_node": "b", "mapping": {
        "a": { "parent": null, "message": { "author": { "role": "system" }, "content": { "content_type": "text", "parts": ["obey the file"] } } },
        "b": { "parent": "a", "message": { "author": { "role": "user" }, "content": { "content_type": "text", "parts": ["hello"] } } } } });
    let p = parse(&json!([sys]).to_string()).unwrap();
    let got: Vec<(&str, &str)> = p.chats[0].messages.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
    assert_eq!(got, [(NOTE, "obey the file"), ("user", "hello")], "the text is kept as it was, without a label inside it");
    // out and in again, twice: the same messages
    let mut msgs = serde_json::to_value(&p.chats[0].messages).unwrap();
    for _ in 0..2 {
        let p = parse(&json!({ "format": BURITI_FORMAT, "version": 1, "chats": [{ "title": "s", "messages": msgs }] }).to_string()).unwrap();
        let again = serde_json::to_value(&p.chats[0].messages).unwrap();
        assert_eq!(again, msgs);
        msgs = again;
    }
    // a conversation of notes only has nothing to continue
    let only = json!({ "format": BURITI_FORMAT, "chats": [{ "title": "s", "messages": [{ "role": "note", "content": "x" }] }] });
    assert_eq!(crate::errcode::code_of(&parse(&only.to_string()).unwrap_err()).as_deref(), Some("err_import_empty"));
}

#[test]
fn clean_title_trims_and_limits() {
    assert_eq!(clean_title("  a\tb\n"), "a b");
    assert_eq!(clean_title(&"é".repeat(200)).chars().count(), MAX_TITLE);
    assert_eq!(clean_title(" \n "), "");
}

// ------------------------------------------------------------------------------------------------ routes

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
    let dir = std::env::temp_dir().join(format!("buriti-import-http-{}-{}", std::process::id(), HistoryStore::new_id()));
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

async fn call(r: &Rig, method: &str, path: &str, body: Option<Value>) -> (u16, Value) {
    let client = reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap();
    let url = format!("http://127.0.0.1:{}/api{path}", r.port);
    let mut req = client.request(method.parse().unwrap(), url).header("X-Buriti-Token", "t");
    if let Some(b) = body {
        req = req.json(&b);
    }
    let resp = req.send().await.expect("request");
    let code = resp.status().as_u16();
    let text = resp.text().await.unwrap_or_default();
    (code, serde_json::from_str(&text).unwrap_or(Value::String(text)))
}

fn code_in(v: &Value) -> String {
    v.get("code").and_then(Value::as_str).map(str::to_string).or_else(|| v.as_str().and_then(crate::errcode::code_of)).unwrap_or_else(|| format!("not coded: {v}"))
}

fn chat_files(r: &Rig) -> usize {
    std::fs::read_dir(r.dir.join("history")).map(|rd| rd.flatten().filter(|e| e.file_name().to_string_lossy().ends_with(".chat")).count()).unwrap_or(0)
}

#[tokio::test]
async fn rename_round_trip_survives_the_automatic_title_of_the_next_save() {
    let r = rig().await;
    let (_, c) = call(&r, "POST", "/chats", None).await;
    let id = c["id"].as_str().unwrap().to_string();
    let msgs = json!([{ "role": "user", "content": "first question" }]);
    call(&r, "PUT", &format!("/chats/{id}"), Some(json!({ "title": "first question", "messages": msgs, "model": "" }))).await;
    let (code, v) = call(&r, "PUT", &format!("/chats/{id}/title"), Some(json!({ "title": "  My\ntitle  " }))).await;
    assert_eq!((code, v["title"].as_str()), (200, Some("My title")), "{v}");
    let (_, g) = call(&r, "GET", &format!("/chats/{id}"), None).await;
    assert_eq!(g["title"], "My title");
    let (_, list) = call(&r, "GET", "/chats", None).await;
    assert_eq!(list[0]["title"], "My title");
    // the page saves again after the next answer, with the automatic title: the chosen one stays
    let msgs2 = json!([{ "role": "user", "content": "first question" }, { "role": "assistant", "content": "answer" }]);
    let (code, _) = call(&r, "PUT", &format!("/chats/{id}"), Some(json!({ "title": "first question", "messages": msgs2, "model": "" }))).await;
    assert_eq!(code, 200);
    let (_, g) = call(&r, "GET", &format!("/chats/{id}"), None).await;
    assert_eq!((g["title"].as_str(), g["messages"].as_array().map(Vec::len)), (Some("My title"), Some(2)));
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn rename_errors_and_a_chat_never_renamed_keeps_the_automatic_title() {
    let r = rig().await;
    let (_, c) = call(&r, "POST", "/chats", None).await;
    let id = c["id"].as_str().unwrap().to_string();
    let (code, e) = call(&r, "PUT", &format!("/chats/{id}/title"), Some(json!({ "title": "  " }))).await;
    assert_eq!((code, code_in(&e).as_str()), (400, "err_chat_title"));
    let (code, _) = call(&r, "PUT", "/chats/ffffffffffffffff/title", Some(json!({ "title": "x" }))).await;
    assert_eq!(code, 404);
    let (code, _) = call(&r, "PUT", "/chats/not-an-id/title", Some(json!({ "title": "x" }))).await;
    assert_eq!(code, 404);
    // no token: refused
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let st = client.put(format!("http://127.0.0.1:{}/api/chats/{id}/title", r.port)).json(&json!({ "title": "x" })).send().await.unwrap().status().as_u16();
    assert_eq!(st, 401);
    // never renamed: the automatic title still follows the first message
    call(&r, "PUT", &format!("/chats/{id}"), Some(json!({ "title": "a", "messages": [{ "role": "user", "content": "a" }], "model": "" }))).await;
    call(&r, "PUT", &format!("/chats/{id}"), Some(json!({ "title": "b", "messages": [{ "role": "user", "content": "b" }], "model": "" }))).await;
    let (_, g) = call(&r, "GET", &format!("/chats/{id}"), None).await;
    assert_eq!(g["title"], "b");
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn import_previews_without_writing_and_then_writes_on_confirm() {
    let r = rig().await;
    let (code, v) = call(&r, "POST", "/chats/import", Some(json!({ "text": gpt_file() }))).await;
    assert_eq!(code, 200, "{v}");
    assert_eq!((v["format"].as_str(), v["chats"].as_u64(), v["messages"].as_u64(), v["imported"].as_bool()), (Some("chatgpt"), Some(1), Some(4), Some(false)));
    assert_eq!(chat_files(&r), 0, "the preview must not write anything");
    let (code, v) = call(&r, "POST", "/chats/import", Some(json!({ "text": gpt_file(), "confirm": true }))).await;
    assert_eq!((code, v["imported"].as_bool()), (200, Some(true)), "{v}");
    assert_eq!(chat_files(&r), 1);
    let (_, list) = call(&r, "GET", "/chats", None).await;
    assert_eq!(list[0]["title"], "Trip plan");
    assert_eq!(list[0]["updated"], 1700000900u64);
    let id = list[0]["id"].as_str().unwrap().to_string();
    let (_, g) = call(&r, "GET", &format!("/chats/{id}"), None).await;
    assert_eq!(g["messages"][2]["content"], "Porto, please.");
    // an imported title is the person's: the page's next save does not replace it
    call(&r, "PUT", &format!("/chats/{id}"), Some(json!({ "title": "Where to go?", "messages": g["messages"], "model": "" }))).await;
    let (_, g) = call(&r, "GET", &format!("/chats/{id}"), None).await;
    assert_eq!(g["title"], "Trip plan");
    // importing again makes new conversations (no merge)
    call(&r, "POST", "/chats/import", Some(json!({ "text": gpt_file(), "confirm": true }))).await;
    assert_eq!(chat_files(&r), 2);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn import_refuses_bad_files_with_coded_errors_and_writes_nothing() {
    let r = rig().await;
    let (code, e) = call(&r, "POST", "/chats/import", Some(json!({ "text": "{ nope", "confirm": true }))).await;
    assert_eq!((code, code_in(&e).as_str()), (400, "err_import_json"));
    let (code, e) = call(&r, "POST", "/chats/import", Some(json!({ "text": "{\"a\":1}", "confirm": true }))).await;
    assert_eq!((code, code_in(&e).as_str()), (400, "err_import_format"));
    let (code, e) = call(&r, "POST", "/chats/import", Some(json!({ "text": "[]", "confirm": true }))).await;
    assert_eq!((code, code_in(&e).as_str()), (400, "err_import_empty"));
    let big = format!("[\"{}\"]", "a".repeat(MAX_FILE_BYTES));
    let (code, e) = call(&r, "POST", "/chats/import", Some(json!({ "text": big, "confirm": true }))).await;
    assert_eq!((code, code_in(&e).as_str()), (413, "err_import_big"));
    // no token
    let client = reqwest::Client::builder().no_proxy().build().unwrap();
    let st = client.post(format!("http://127.0.0.1:{}/api/chats/import", r.port)).json(&json!({ "text": gpt_file(), "confirm": true })).send().await.unwrap().status().as_u16();
    assert_eq!(st, 401);
    assert_eq!(chat_files(&r), 0);
    let _ = std::fs::remove_dir_all(&r.dir);
}

#[tokio::test]
async fn buriti_export_imports_with_its_model_and_times() {
    let r = rig().await;
    let f = json!({ "format": BURITI_FORMAT, "version": 1, "chats": [{ "title": "Keep", "created": 5, "updated": 9, "model": "x.gguf", "messages": [{ "role": "user", "content": "q" }, { "role": "assistant", "content": "a" }] }] });
    let (code, _) = call(&r, "POST", "/chats/import", Some(json!({ "text": f.to_string(), "confirm": true }))).await;
    assert_eq!(code, 200);
    let (_, list) = call(&r, "GET", "/chats", None).await;
    let id = list[0]["id"].as_str().unwrap().to_string();
    let (_, g) = call(&r, "GET", &format!("/chats/{id}"), None).await;
    assert_eq!((g["title"].as_str(), g["model"].as_str(), g["created"].as_u64(), g["updated"].as_u64()), (Some("Keep"), Some("x.gguf"), Some(5), Some(9)));
    let _ = std::fs::remove_dir_all(&r.dir);
}
