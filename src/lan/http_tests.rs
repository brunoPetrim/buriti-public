//! The network gate through real HTTP (D222 follow-up): the extra app (`lan::app`, the normal router behind `gate`) is served on
//! 127.0.0.1 with the connection info the program uses, `TEST_LOOPBACK_PEER` lets the loopback peer count as "private", and the
//! global state is primed the way `enable` would (without opening real network listeners). The normal loopback router is served
//! on a second port for the management calls (`/api/lan`, revoke), with the `Host` the guard expects.
//!
//! ONE test function on purpose: the gate reads the process-wide `LAN` state, so two tests would race. Every rule is a named check
//! collected in a list, so a planted bug shows exactly which rules notice it (all of them are reported, not only the first).

use std::{net::SocketAddr, sync::atomic::Ordering, sync::Arc, time::Duration};

use async_trait::async_trait;
use serde_json::{json, Value};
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

const REAL_TOKEN: &str = "real-session-token-never-from-the-network";
const PIN: &str = "123456";
const CHROME: &str = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/130.0.0.0 Safari/537.36";

/// Collected checks: name of the rule plus whether it held.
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
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(20)).no_proxy().build().unwrap()
}

/// One request to `port`; `host` overrides the Host header, `token` is the X-Buriti-Token, `ua` the User-Agent.
async fn call(port: u16, method: &str, path: &str, host: Option<&str>, token: Option<&str>, ua: Option<&str>, body: Option<Value>) -> (u16, String) {
    let mut req = client().request(method.parse().unwrap(), format!("http://127.0.0.1:{port}{path}"));
    if let Some(h) = host {
        req = req.header("Host", h);
    }
    if let Some(t) = token {
        req = req.header("X-Buriti-Token", t);
    }
    if let Some(u) = ua {
        req = req.header("User-Agent", u);
    }
    if let Some(b) = body {
        req = req.json(&b);
    }
    let r = req.send().await.expect("request");
    let code = r.status().as_u16();
    (code, r.text().await.unwrap_or_default())
}

/// What `enable` leaves behind, without the real network listeners.
fn prime(ips: Vec<Ipv4Addr>, on_state: bool) {
    let mut l = lan();
    l.on = on_state;
    l.pin = PIN.to_string();
    l.sessions.clear();
    l.ips = ips;
    l.fails = 0;
    l.locks = 0;
    l.locked_until = None;
    l.ip_tries.clear();
}

#[tokio::test]
async fn the_gate_through_real_http() {
    let _lock = crate::lan::TEST_LOCK.lock().await;
    tokio::time::timeout(Duration::from_secs(120), body()).await.expect("the gate test took too long");
}

async fn body() {
    let dir = std::env::temp_dir().join(format!("buriti-lan-http-{}-{}", std::process::id(), HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("history")).unwrap();
    // NET-04: a revoke renews the API key, which is written next to the key file: keep that in the temp folder, never in the user profile
    let prev_key_file = std::env::var_os("BURITI_KEY_FILE");
    std::env::set_var("BURITI_KEY_FILE", dir.join("key.bin"));
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let gate_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gate_port = gate_listener.local_addr().unwrap().port();
    let loop_listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let loop_port = loop_listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Idle);
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings::default()),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: REAL_TOKEN.into(),
        api_key: RwLock::new("testkey".into()),
        port: gate_port,
    });
    let probe = state.clone(); // to read the API key the guards compare against
    // the extra app, as `enable` serves it (with the peer address), and the normal loopback router for the owner's calls
    let gate_app = app(state.clone()).into_make_service_with_connect_info::<SocketAddr>();
    let s1 = tokio::spawn(async move {
        let _ = axum::serve(gate_listener, gate_app).await;
    });
    let s2 = tokio::spawn(async move {
        let _ = axum::serve(loop_listener, router(state)).await;
    });

    let me = Ipv4Addr::new(127, 0, 0, 1);
    let good_host = format!("127.0.0.1:{gate_port}");
    let mut c = Checks::default();

    // ---- the peer rule: the loopback peer is not private, so the gate refuses it unless the test flag says otherwise
    prime(vec![me], true);
    TEST_LOOPBACK_PEER.store(false, Ordering::SeqCst);
    let (code, _) = call(gate_port, "GET", "/", Some(&good_host), None, None, None).await;
    c.code("peer: a non-private peer is refused", code, 403);
    TEST_LOOPBACK_PEER.store(true, Ordering::SeqCst);

    // ---- Host
    let (code, _) = call(gate_port, "GET", "/", Some(&good_host), None, None, None).await;
    c.code("host: the right Host serves the page", code, 200);
    for (name, host) in [("a name", "evil.example:1".to_string()), ("another port", format!("127.0.0.1:{}", gate_port.wrapping_add(1))), ("localhost", format!("localhost:{gate_port}")), ("no port", "127.0.0.1".to_string())] {
        let (code, _) = call(gate_port, "GET", "/", Some(&host), None, None, None).await;
        c.code(&format!("host: {name} is refused (page)"), code, 400);
        let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&host), None, None, Some(json!({ "pin": PIN }))).await;
        c.code(&format!("host: {name} is refused (pairing with the right PIN)"), code, 400);
    }
    c.ok("host: the refused pairings did not create a session", nsess() == 0, nsess());

    // ---- no token / foreign tokens
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), None, None, None).await;
    c.code("token: none is refused", code, 401);
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), Some("bogus"), None, None).await;
    c.code("token: an unknown one is refused", code, 401);
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), Some(REAL_TOKEN), None, None).await;
    c.code("token: the real session token is refused from the network", code, 401);

    // ---- pairing and the swap
    let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": "000000" }))).await;
    c.code("pin: a wrong one is refused", code, 401);
    let (code, text) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, Some(CHROME), Some(json!({ "pin": PIN }))).await;
    c.code("pin: the right one pairs", code, 200);
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let tok_a = v["token"].as_str().unwrap_or("").to_string();
    c.ok("pin: the answer carries a 48-hex token", tok_a.len() == 48, &text);
    c.ok("pin: the answer does NOT carry the /v1 API key (NET-04)", v.get("api_key").is_none() && !text.contains("testkey"), &text);
    c.ok("pin: the real session token is never in the pairing answer", !text.contains(REAL_TOKEN), "");
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), Some(&tok_a), None, None).await;
    c.code("swap: the paired token is accepted", code, 200);
    let (code, _) = call(gate_port, "GET", "/api/settings", Some("127.0.0.1:1"), Some(&tok_a), None, None).await;
    c.code("host: a paired token with a wrong Host is refused", code, 400);

    // ---- /api/lan/* never from the network, even with a paired token
    let n_before = nsess();
    for (m, p) in [("GET", "/api/lan"), ("POST", "/api/lan/enable"), ("POST", "/api/lan/disable"), ("POST", "/api/lan/revoke"), ("POST", "/api/lan/revoke-all"), ("GET", "/api/lan/pair"), ("GET", "/api/named-models"), ("PUT", "/api/named-models/x"), ("DELETE", "/api/named-models/x"), ("GET", "/api/recipes"), ("PUT", "/api/recipes/x"), ("POST", "/api/recipes/run"), ("GET", "/api/recipes/run"), ("POST", "/api/recipes/run/cancel"), ("POST", "/api/recipes/run/reveal"), ("POST", "/api/recipes/run/resume"), ("GET", "/api/compare/models"), ("POST", "/api/compare/run"), ("GET", "/api/compare/run"), ("POST", "/api/compare/run/cancel"), ("GET", "/api/compare/images/models"), ("POST", "/api/compare/images/run"), ("GET", "/api/compare/images/run"), ("POST", "/api/compare/images/run/cancel"), ("GET", "/api/compare/images/picture"), ("GET", "/api/compare/video/models"), ("GET", "/api/compare/video/estimate"), ("POST", "/api/compare/video/run"), ("GET", "/api/compare/video/job"), ("POST", "/api/compare/video/cancel"), ("GET", "/api/compare/video/result"), ("POST", "/api/linktest/run"), ("GET", "/api/lora/models"), ("POST", "/api/lora/data/preview"), ("POST", "/api/lora/estimate"), ("POST", "/api/lora/train/start"), ("GET", "/api/lora/train/status"), ("POST", "/api/lora/train/stop"), ("GET", "/api/lora/checkpoints"), ("GET", "/api/lora/adapters"), ("GET", "/api/lora/adapters/export"), ("POST", "/api/lora/adapters/use"), ("POST", "/api/lora/compare"), ("GET", "/api/machines/devices"), ("POST", "/api/machines/pair"), ("POST", "/api/machines/plan"), ("POST", "/api/machines/start"), ("POST", "/api/machines/stop"), ("GET", "/api/machines/status")] {
        let (code, text) = call(gate_port, m, p, Some(&good_host), Some(&tok_a), None, Some(json!({ "id": "x" }))).await;
        c.ok(&format!("manage: {m} {p} is refused from the network"), code == 403 && !text.contains(&tok_a), format!("got {code}"));
    }
    // the owner-only routes of the spreadsheet questions, the chat import, start with the system, the tray language and the second-start call (A25-LANROUTES)
    for (m, p) in [("POST", "/api/chats/import"), ("GET", "/api/autostart"), ("POST", "/api/autostart"), ("POST", "/api/ui-lang"), ("POST", "/api/instance/open"), ("POST", "/api/instance/enter"), ("POST", "/api/instance/code"), ("POST", "/api/sheets/open"), ("POST", "/api/sheets/ask"), ("POST", "/api/sheets/close"), ("GET", "/api/sheets/table"), ("GET", "/api/fs"), ("POST", "/api/search/read"), ("POST", "/api/search/inspect"), ("PUT", "/api/settings"), ("GET", "/api/apikey"), ("POST", "/api/apikey"), ("POST", "/api/engine/stop"), ("POST", "/api/models/delete"), ("GET", "/api/zzz-new-route")] {
        let (code, text) = call(gate_port, m, p, Some(&good_host), Some(&tok_a), None, Some(json!({ "id": "x" }))).await;
        c.ok(&format!("manage: {m} {p} is refused from the network"), code == 403 && !text.contains(&tok_a), format!("got {code}"));
    }
    c.ok("manage: the refused calls changed nothing", nsess() == n_before && is_on(), "");
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), Some(&tok_a), None, None).await;
    c.code("manage: the paired token still works after them", code, 200);

    // ---- the list (owner, loopback router) and revoke
    let lh = format!("127.0.0.1:{gate_port}"); // the guard checks the port of the state
    let (code, text) = call(loop_port, "GET", "/api/lan", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.code("list: the owner can read it", code, 200);
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let devs = v["devices"].as_array().cloned().unwrap_or_default();
    c.ok("list: one device with a label, the peer IP and a time", devs.len() == 1 && devs[0]["label"] == "Chrome \u{b7} Windows" && devs[0]["ip"] == "127.0.0.1" && devs[0]["at"].as_u64().unwrap_or(0) > 1_700_000_000, &text);
    c.ok("list: no token and no User-Agent in it", !text.contains(&tok_a) && !text.contains("Mozilla"), "");
    let (code, _) = call(loop_port, "GET", "/api/lan", Some(&lh), None, None, None).await;
    c.code("list: the token is needed even on loopback", code, 401);

    let (code, text) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, Some("curl/8.0"), Some(json!({ "pin": PIN }))).await;
    c.code("pair: a second device", code, 200);
    let tok_b = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
    let id_a = devs.first().and_then(|d| d["id"].as_str()).unwrap_or("none").to_string();
    let key0 = probe.api_key.read().await.clone();
    c.ok("key: before any revoke it is the one the state started with", key0 == "testkey", &key0);
    let (code, text) = call(loop_port, "POST", "/api/lan/revoke", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "id": id_a }))).await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    c.ok("revoke: the owner revokes one device", code == 200 && v["removed"] == true && v["devices"].as_array().map(|a| a.len()) == Some(1), &text);
    let pin2 = v["pin"].as_str().unwrap_or("").to_string();
    c.ok("revoke: the answer carries a NEW 6-digit PIN", pin2.len() == 6 && pin2 != PIN, &pin2);
    c.ok("revoke: the new PIN is what the status shows", lan().pin == pin2, "");
    // NET-04: the /v1 and Ollama key a disconnected device may know is dead; the state the guards compare and the file agree on the new one
    let key1 = probe.api_key.read().await.clone();
    let on_disk = std::fs::read_to_string(dir.join("api-key.txt")).unwrap_or_default();
    c.ok("revoke: the API key was renewed (the old one is dead)", key1 != key0 && key1.starts_with("buriti-") && key1.len() >= 32, &key1);
    c.ok("revoke: the new key is what the guards compare and what the file holds", on_disk.trim() == key1, "");
    let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("revoke: the OLD PIN no longer pairs (the disconnected device cannot come back)", code, 401);
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), Some(&tok_a), None, None).await;
    c.code("revoke: the revoked token is refused", code, 401);
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), Some(&tok_b), None, None).await;
    c.code("revoke: the other device keeps working", code, 200);
    let (code, text) = call(loop_port, "POST", "/api/lan/revoke", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "id": "unknown" }))).await;
    c.ok("revoke: an unknown id removes nothing", code == 200 && serde_json::from_str::<Value>(&text).map(|v| v["removed"] == false).unwrap_or(false), &text);
    c.ok("revoke: an unknown id keeps the PIN", lan().pin == pin2, "");
    c.ok("revoke: an unknown id keeps the API key", *probe.api_key.read().await == key1, "");
    let (code, _) = call(loop_port, "POST", "/api/lan/revoke", Some(&lh), None, None, Some(json!({ "id": "x" }))).await;
    c.code("revoke: it needs the session token on loopback", code, 401);
    let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": pin2 }))).await;
    c.code("pair: a third device with the new PIN", code, 200);
    let (code, text) = call(loop_port, "POST", "/api/lan/revoke-all", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.ok("revoke-all: the owner disconnects everybody", code == 200 && nsess() == 0, &text);
    let pin3 = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["pin"].as_str().map(str::to_string)).unwrap_or_default();
    c.ok("revoke-all: a NEW PIN again", pin3.len() == 6 && pin3 != pin2 && pin3 != PIN, &pin3);
    let key2 = probe.api_key.read().await.clone();
    c.ok("revoke-all: the API key is renewed again", key2 != key1 && std::fs::read_to_string(dir.join("api-key.txt")).unwrap_or_default().trim() == key2, &key2);
    let (code, _) = call(gate_port, "GET", "/api/settings", Some(&good_host), Some(&tok_b), None, None).await;
    c.code("revoke-all: the token is refused", code, 401);
    let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": pin2 }))).await;
    c.code("revoke-all: the previous PIN no longer pairs", code, 401);
    let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": pin3 }))).await;
    c.code("revoke-all: the new PIN pairs", code, 200);

    // ---- history: a device of the network does not see the owner's conversations unless the owner shares them
    prime(vec![me], true);
    SHARE_HISTORY.store(false, Ordering::SeqCst);
    let (code, text) = call(loop_port, "POST", "/api/chats", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.code("history: the owner creates a conversation", code, 200);
    let owner_id = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["id"].as_str().map(str::to_string)).unwrap_or_default();
    let (code, _) = call(loop_port, "PUT", &format!("/api/chats/{owner_id}"), Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "title": "owner-secret-title", "messages": [], "model": "" }))).await;
    c.code("history: the owner names it", code, 200);
    let (code, text) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("history: a device pairs", code, 200);
    let tok_h = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
    let (code, text) = call(gate_port, "GET", "/api/chats", Some(&good_host), Some(&tok_h), None, None).await;
    c.ok("history: not shared, the device sees an empty list", code == 200 && text.trim() == "[]", &text);
    let (code, text) = call(gate_port, "GET", &format!("/api/chats/{owner_id}"), Some(&good_host), Some(&tok_h), None, None).await;
    c.ok("history: not shared, the device cannot open the owner's conversation by id", code == 404 && !text.contains("owner-secret"), format!("got {code}"));
    let (code, _) = call(gate_port, "DELETE", &format!("/api/chats/{owner_id}"), Some(&good_host), Some(&tok_h), None, None).await;
    let _ = code;
    let (_, text) = call(loop_port, "GET", "/api/chats", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.ok("history: not shared, the device cannot delete the owner's conversation", text.contains("owner-secret-title"), &text);
    let (code, text) = call(gate_port, "POST", "/api/chats", Some(&good_host), Some(&tok_h), None, None).await;
    c.code("history: the device starts its own conversation", code, 200);
    let remote_id = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["id"].as_str().map(str::to_string)).unwrap_or_default();
    let (code, _) = call(gate_port, "PUT", &format!("/api/chats/{remote_id}"), Some(&good_host), Some(&tok_h), None, Some(json!({ "title": "device-own-title", "messages": [], "model": "" }))).await;
    c.code("history: the device saves it", code, 200);
    let (_, text) = call(gate_port, "GET", "/api/chats", Some(&good_host), Some(&tok_h), None, None).await;
    c.ok("history: the device sees only its own conversation", text.contains("device-own-title") && !text.contains("owner-secret-title"), &text);
    let (_, text) = call(loop_port, "GET", "/api/chats", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.ok("history: the owner does not see the device's conversation", text.contains("owner-secret-title") && !text.contains("device-own-title"), &text);
    let (code, _) = call(gate_port, "POST", "/api/lan/history", Some(&good_host), Some(&tok_h), None, Some(json!({ "share": true }))).await;
    c.code("history: the device cannot switch the sharing on", code, 403);
    c.ok("history: still not shared after that", !share_history(), "");
    let (code, _) = call(loop_port, "POST", "/api/lan/history", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "share": true }))).await;
    c.code("history: the owner switches the sharing on", code, 200);
    let (_, text) = call(gate_port, "GET", "/api/chats", Some(&good_host), Some(&tok_h), None, None).await;
    c.ok("history: shared, the device sees the owner's conversation", text.contains("owner-secret-title"), &text);
    let (_, text) = call(loop_port, "GET", "/api/lan", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.ok("history: the status says shared", serde_json::from_str::<Value>(&text).map(|v| v["share_history"] == true).unwrap_or(false), &text);
    let (code, _) = call(loop_port, "POST", "/api/lan/history", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "share": false }))).await;
    c.code("history: the owner switches the sharing off", code, 200);
    let (_, text) = call(gate_port, "GET", "/api/chats", Some(&good_host), Some(&tok_h), None, None).await;
    c.ok("history: not shared again, the owner's conversation is hidden again", !text.contains("owner-secret-title"), &text);
    SHARE_HISTORY.store(true, Ordering::SeqCst);
    disable_now();
    c.ok("history: switching the access off forgets the sharing", !share_history(), "");
    prime(vec![me], true);

    // ---- developer screen (A18-DEVSCREEN): the server log and the answer speed are for the owner's computer only
    prime(vec![me], true);
    let (code, text) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("dev: a device pairs", code, 200);
    let tok_d = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
    for path in ["/api/dev/state", "/api/devlog", "/api/dev/anything"] {
        let (code, text) = call(gate_port, "GET", path, Some(&good_host), Some(&tok_d), None, None).await;
        c.ok(&format!("dev: a paired device is refused on {path}"), code == 403 && !text.contains("lines"), format!("got {code}"));
    }
    let (code, _) = call(gate_port, "GET", "/api/dev/state", Some(&good_host), None, None, None).await;
    c.ok("dev: an unpaired caller is refused too", code == 401 || code == 403, code);
    let (code, text) = call(loop_port, "GET", "/api/dev/state", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.ok(
        "dev: the owner on the loopback reads the state",
        code == 200 && serde_json::from_str::<Value>(&text).map(|v| v["lines"].is_array() && v["answers"].is_array() && v["models"].is_array()).unwrap_or(false),
        &text,
    );
    let (code, _) = call(loop_port, "GET", "/api/dev/state", Some(&lh), None, None, None).await;
    c.code("dev: the loopback still needs the session token", code, 401);
    // nothing that guards the session may reach the log through a request line
    let (_, text) = call(loop_port, "GET", "/api/dev/state", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.ok("dev: the log holds neither the session token nor the PIN", !text.contains(REAL_TOKEN) && !text.contains(PIN), "secret in the log");

    // ---- link test (A22-LINKTEST): the three small peer routes need a paired token and have hard size caps; the owner's run measures
    // towards the peer (here the gate of this very test) and nothing of it is open to a device of the network
    prime(vec![me], true);
    TEST_LOOPBACK_PEER.store(true, Ordering::SeqCst);
    let (code, text) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("linktest: a device pairs", code, 200);
    let tok_l = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
    for p in ["/api/linktest/ping", "/api/linktest/down"] {
        let (code, _) = bytes_call(gate_port, "GET", p, &good_host, None, None).await;
        c.code(&format!("linktest: {p} without a token is refused"), code, 401);
        let (code, _) = bytes_call(gate_port, "GET", p, &good_host, Some("bogus"), None).await;
        c.code(&format!("linktest: {p} with an unknown token is refused"), code, 401);
        let (code, _) = bytes_call(gate_port, "GET", p, &good_host, Some(REAL_TOKEN), None).await;
        c.code(&format!("linktest: {p} with the real session token is refused from the network"), code, 401);
    }
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/up", &good_host, None, Some(vec![1u8; 100])).await;
    c.code("linktest: up without a token is refused", code, 401);
    let (code, body) = bytes_call(gate_port, "GET", "/api/linktest/ping", &good_host, Some(&tok_l), None).await;
    c.ok("linktest: ping answers a paired device with a few bytes", code == 200 && body.len() < 16, format!("got {code}, {} bytes", body.len()));
    let (code, body) = bytes_call(gate_port, "GET", "/api/linktest/down", &good_host, Some(&tok_l), None).await;
    c.ok("linktest: down gives the default 256 KB", code == 200 && body.len() == 256 * 1024, format!("got {code}, {} bytes", body.len()));
    let (code, body) = bytes_call(gate_port, "GET", "/api/linktest/down?bytes=1048576", &good_host, Some(&tok_l), None).await;
    c.ok("linktest: down gives the cap exactly (1 MiB)", code == 200 && body.len() == 1024 * 1024, format!("got {code}, {} bytes", body.len()));
    for bad in ["1048577", "999999999999", "0", "abc", "-5", "104857600"] {
        let (code, body) = bytes_call(gate_port, "GET", &format!("/api/linktest/down?bytes={bad}"), &good_host, Some(&tok_l), None).await;
        c.ok(&format!("linktest: down refuses bytes={bad}"), code == 400 && body.len() < 500, format!("got {code}, {} bytes", body.len()));
    }
    let (code, body) = bytes_call(gate_port, "POST", "/api/linktest/up", &good_host, Some(&tok_l), Some(vec![7u8; 1000])).await;
    c.ok("linktest: up counts exactly what arrived", code == 200 && String::from_utf8_lossy(&body).contains("\"received\":1000"), String::from_utf8_lossy(&body));
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/up", &good_host, Some(&tok_l), Some(vec![7u8; 1024 * 1024 + 1])).await;
    c.code("linktest: up refuses a body over the cap (413)", code, 413);
    let (code, text) = call(gate_port, "POST", "/api/linktest/run", Some(&good_host), Some(&tok_l), None, Some(json!({ "host": "127.0.0.1", "port": gate_port, "pin": PIN }))).await;
    c.ok("linktest: a paired device cannot start a test (owner only)", code == 403 && !text.contains("rtt_ms"), format!("got {code}"));
    let n_l = nsess();
    // the owner, on loopback
    let run_body = json!({ "host": "127.0.0.1", "port": gate_port, "pin": PIN });
    let (code, text) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), None, None, Some(run_body.clone())).await;
    c.code("linktest: the run needs the session token on loopback", code, 401);
    let (code, text2) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(run_body.clone())).await;
    let _ = text;
    let v: Value = serde_json::from_str(&text2).unwrap_or(Value::Null);
    c.ok(
        "linktest: the owner's run measures the peer",
        code == 200
            && v["ok"] == true
            && v["rtt_ms"].as_f64().map(|x| x >= 0.0).unwrap_or(false)
            && v["down_mbps"].as_f64().map(|x| x > 0.0).unwrap_or(false)
            && v["up_mbps"].as_f64().map(|x| x > 0.0).unwrap_or(false)
            && ["good", "usable", "poor"].contains(&v["level"].as_str().unwrap_or(""))
            && v["probe_kb"] == 256,
        &text2,
    );
    c.ok("linktest: loopback is not a poor link", v["rtt_level"] != "poor" && v["level"] != "", &text2);
    c.ok("linktest: the run paired once and the device is listed as Buriti", nsess() == n_l + 1 && lan().sessions.back().map(|s| s.label == "Buriti").unwrap_or(false), nsess());
    c.ok("linktest: the answer carries neither the PIN nor a token", !text2.contains(PIN) && !text2.contains("token"), &text2);
    let (code, text3) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(run_body.clone())).await;
    c.ok("linktest: a second run works after the first (one at a time, freed at the end)", code == 200, format!("got {code}: {text3}"));
    let (code, text) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "host": "127.0.0.1", "port": gate_port, "pin": "000000" }))).await;
    c.ok("linktest: a wrong PIN is refused with its own message (not a 401, that would end the session)", code == 403 && text.contains("err_linktest_pin"), format!("got {code}: {text}"));
    for (name, host, port) in [("a public address", "8.8.8.8", gate_port), ("a name", "my-pc.local", gate_port), ("host with a port", "127.0.0.1:8421", gate_port), ("an empty host", "", gate_port), ("port 0", "127.0.0.1", 0)] {
        let (code, text) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "host": host, "port": port, "pin": PIN }))).await;
        c.ok(&format!("linktest: {name} is refused before any connection"), code == 400 && text.contains("err_linktest_addr"), format!("got {code}: {text}"));
    }
    TEST_LOOPBACK_PEER.store(false, Ordering::SeqCst);
    let (code, text) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(run_body.clone())).await;
    c.ok("linktest: loopback is not a private network address in the program", code == 400 && text.contains("err_linktest_addr"), format!("got {code}: {text}"));
    TEST_LOOPBACK_PEER.store(true, Ordering::SeqCst);
    let closed = { let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap(); l.local_addr().unwrap().port() };
    let (code, text) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "host": "127.0.0.1", "port": closed, "pin": PIN }))).await;
    c.ok("linktest: a computer that does not answer gives the unreachable message", code == 502 && text.contains("err_linktest_unreachable"), format!("got {code}: {text}"));
    let (code, text) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "host": "127.0.0.1", "port": gate_port, "pin": "x".repeat(40) }))).await;
    c.ok("linktest: an oversized PIN is refused", code == 400 && text.contains("err_linktest_pin"), format!("got {code}: {text}"));

    // ---- link test, measured BY a device (A35-BTN): a paired device sends its numbers, the owner reads them; nobody else can do either
    prime(vec![me], true);
    TEST_LOOPBACK_PEER.store(true, Ordering::SeqCst);
    let (code, text) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("report: device one pairs", code, 200);
    let tok_r1 = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
    let (code, text) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("report: device two pairs", code, 200);
    let tok_r2 = serde_json::from_str::<Value>(&text).ok().and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
    let id_of = |tok: &str| lan().sessions.iter().find(|s| s.token == tok).map(|s| s.id.clone()).unwrap_or_default();
    let (id_r1, id_r2) = (id_of(&tok_r1), id_of(&tok_r2));
    let rep = |rtt: f64, down: f64, up: f64| serde_json::to_vec(&json!({ "rtt_ms": rtt, "down_mbps": down, "up_mbps": up })).unwrap();
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, None, Some(rep(2.0, 300.0, 200.0))).await;
    c.code("report: no token is refused", code, 401);
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some("bogus"), Some(rep(2.0, 300.0, 200.0))).await;
    c.code("report: an unknown token is refused", code, 401);
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some(REAL_TOKEN), Some(rep(2.0, 300.0, 200.0))).await;
    c.code("report: the real session token is refused from the network", code, 401);
    let (code, body) = bytes_call(loop_port, "POST", "/api/linktest/report", &lh, Some(REAL_TOKEN), Some(rep(2.0, 300.0, 200.0))).await;
    c.ok("report: the owner on loopback is not a paired device", code == 403 && String::from_utf8_lossy(&body).contains("err_linktest_report_device"), format!("got {code}"));
    let (code, body) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some(&tok_r1), Some(rep(2.0, 300.0, 200.0))).await;
    let v: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
    c.ok("report: a paired device is accepted and gets the verdict", code == 200 && v["ok"] == true && v["level"] == "good" && v["rtt_ms"] == 2.0 && v["up_mbps"] == 200.0, String::from_utf8_lossy(&body));
    c.ok("report: the answer carries neither a token nor the PIN", !String::from_utf8_lossy(&body).contains(&tok_r1) && !String::from_utf8_lossy(&body).contains(PIN), "");
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some(&tok_r2), Some(rep(40.0, 5.0, 4.0))).await;
    c.code("report: a second device is accepted", code, 200);
    for (name, b) in [
        ("a negative round trip", rep(-1.0, 10.0, 10.0)),
        ("a round trip above the bound", rep(1e9, 10.0, 10.0)),
        ("a speed above the bound", rep(1.0, 1e12, 10.0)),
        ("a negative speed", rep(1.0, 10.0, -3.0)),
        ("a text instead of numbers", br#"{"rtt_ms":"1","down_mbps":1,"up_mbps":1}"#.to_vec()),
        ("a missing field", br#"{"rtt_ms":1,"down_mbps":1}"#.to_vec()),
        ("not JSON", b"hello".to_vec()),
        ("an empty body", Vec::new()),
    ] {
        let (code, body) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some(&tok_r1), Some(b)).await;
        c.ok(&format!("report: {name} is refused"), code == 400 && String::from_utf8_lossy(&body).contains("err_linktest_report_bad"), format!("got {code}"));
    }
    let big = serde_json::to_vec(&json!({ "rtt_ms": 1.0, "down_mbps": 10.0, "up_mbps": 10.0, "pad": "x".repeat(2000) })).unwrap();
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some(&tok_r1), Some(big)).await;
    c.code("report: a body over the size limit is refused (413)", code, 413);
    let (code, text) = call(loop_port, "GET", "/api/linktest/reports", Some(&lh), Some(REAL_TOKEN), None, None).await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let list = v["reports"].as_array().cloned().unwrap_or_default();
    let of = |id: &str| list.iter().find(|r| r["device"] == id).cloned().unwrap_or(Value::Null);
    c.ok("reports: the owner reads one report per device", code == 200 && list.len() == 2, &text);
    c.ok("reports: device one keeps its own numbers (a good link)", of(&id_r1)["rtt_ms"] == 2.0 && of(&id_r1)["level"] == "good", &text);
    c.ok("reports: device two keeps its own numbers (a poor link)", of(&id_r2)["rtt_ms"] == 40.0 && of(&id_r2)["level"] == "poor", &text);
    c.ok("reports: the refused reports changed nothing", of(&id_r1)["down_mbps"] == 300.0, &text);
    c.ok("reports: no token and no PIN in the list", !text.contains(&tok_r1) && !text.contains(&tok_r2) && !text.contains(PIN), "");
    let (code, _) = call(loop_port, "GET", "/api/linktest/reports", Some(&lh), None, None, None).await;
    c.code("reports: the owner needs the session token on loopback", code, 401);
    for tok in [&tok_r1, &tok_r2] {
        let (code, text) = call(gate_port, "GET", "/api/linktest/reports", Some(&good_host), Some(tok.as_str()), None, None).await;
        c.ok("reports: a paired device cannot read the list", code == 403 && !text.contains("rtt_ms"), format!("got {code}"));
    }
    let (code, _) = call(loop_port, "POST", "/api/lan/revoke", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "id": id_r1 }))).await;
    c.code("reports: the owner disconnects device one", code, 200);
    let (_, text) = call(loop_port, "GET", "/api/linktest/reports", Some(&lh), Some(REAL_TOKEN), None, None).await;
    let v: Value = serde_json::from_str(&text).unwrap_or(Value::Null);
    let ids: Vec<String> = v["reports"].as_array().map(|a| a.iter().filter_map(|r| r["device"].as_str().map(str::to_string)).collect()).unwrap_or_default();
    c.ok("reports: a disconnected device is gone from the list, the other stays", ids == vec![id_r2.clone()], &text);
    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some(&tok_r1), Some(rep(1.0, 10.0, 10.0))).await;
    c.code("report: a disconnected device's token is refused", code, 401);

    // ---- PIN lock
    prime(vec![me], true);
    for i in 0..LOCK_AFTER {
        let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": "999999" }))).await;
        c.code(&format!("lock: wrong try {} is a plain 401", i + 1), code, 401);
    }
    let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("lock: after 5 wrong tries even the right PIN waits (429)", code, 429);
    c.ok("lock: no session was created while locked", nsess() == 0, nsess());

    // ---- switched off: nothing passes
    prime(vec![me], false);
    let (code, _) = call(gate_port, "GET", "/", Some(&good_host), None, None, None).await;
    c.code("off: the page is refused", code, 403);
    let (code, _) = call(gate_port, "POST", "/api/lan/pair", Some(&good_host), None, None, Some(json!({ "pin": PIN }))).await;
    c.code("off: pairing is refused", code, 403);
    let (code, text) = call(loop_port, "POST", "/api/linktest/run", Some(&lh), Some(REAL_TOKEN), None, Some(json!({ "host": "127.0.0.1", "port": gate_port, "pin": PIN }))).await;
    c.ok("off: a link test towards a computer with the access off says so", code == 409 && text.contains("err_linktest_off"), format!("got {code}: {text}"));

    let (code, _) = bytes_call(gate_port, "POST", "/api/linktest/report", &good_host, Some(&tok_r2), Some(serde_json::to_vec(&json!({ "rtt_ms": 1.0, "down_mbps": 10.0, "up_mbps": 10.0 })).unwrap())).await;
    c.code("off: a link measurement from a device is refused", code, 403);
    let (code, text) = call(loop_port, "GET", "/api/linktest/reports", Some(&lh), Some(REAL_TOKEN), None, None).await;
    c.ok("off: nothing is left in the list when the access is off", code == 200 && serde_json::from_str::<Value>(&text).map(|v| v["reports"].as_array().map(|a| a.is_empty()).unwrap_or(false)).unwrap_or(false), &text);

    TEST_LOOPBACK_PEER.store(false, Ordering::SeqCst);
    prime(vec![], false);
    s1.abort();
    s2.abort();
    let _ = std::fs::remove_dir_all(&dir);
    match prev_key_file {
        Some(v) => std::env::set_var("BURITI_KEY_FILE", v),
        None => std::env::remove_var("BURITI_KEY_FILE"),
    }
    assert!(c.failed.is_empty(), "{} of {} gate checks failed:\n  {}", c.failed.len(), c.total, c.failed.join("\n  "));
    eprintln!("[lan http] {} gate checks passed", c.total);
}

fn nsess() -> usize {
    lan().sessions.len()
}

fn is_on() -> bool {
    lan().on
}

/// A request with a binary body and the whole answer as bytes (the link test moves bytes, not JSON).
async fn bytes_call(port: u16, method: &str, path: &str, host: &str, token: Option<&str>, body: Option<Vec<u8>>) -> (u16, Vec<u8>) {
    let mut req = client().request(method.parse().unwrap(), format!("http://127.0.0.1:{port}{path}")).header("Host", host);
    if let Some(t) = token {
        req = req.header("X-Buriti-Token", t);
    }
    if let Some(b) = body {
        req = req.body(b);
    }
    let r = req.send().await.expect("request");
    let code = r.status().as_u16();
    (code, r.bytes().await.map(|b| b.to_vec()).unwrap_or_default())
}
