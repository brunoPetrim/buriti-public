//! The one-time code of the browser address. Planted defects (`BURITI_PLANT_A63_SEC=<n>`):
//!   19 a code works more than once            -> a63_a_code_works_once_for_its_port, a63_the_page_enters_with_a_code
//!   20 a code never gets old                  -> a63_a_code_gets_old
//!   21 a device of the network may use a code -> a63_the_page_enters_with_a_code
//!   22 any `Host` is taken                    -> a63_the_page_enters_with_a_code
//!   23 any `Origin` is taken                  -> a63_the_page_enters_with_a_code
//!
//! Not covered: a real browser (the page side is read by `tools/one-time.test.js`).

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

#[test]
fn a63_a_code_works_once_for_its_port() {
    let (mut l, t) = (Vec::new(), Instant::now());
    let a = mint_at(&mut l, 1000, t);
    let b = mint_at(&mut l, 1000, t);
    assert_ne!(a, b);
    assert!(looks_like_a_code(&a), "{a}");
    assert!(!take_at(&mut l, 1001, &a, t), "the code of another port");
    for wrong in [String::new(), a[..31].to_string(), format!("{a}0"), "zz".to_string()] {
        assert!(!take_at(&mut l, 1000, &wrong, t), "{wrong:?}");
    }
    assert!(take_at(&mut l, 1000, &a, t));
    assert!(!take_at(&mut l, 1000, &a, t), "used");
    assert!(take_at(&mut l, 1000, &b, t), "the other one still works");
    assert!(l.is_empty());
}

#[test]
fn a63_a_code_gets_old() {
    let (mut l, t) = (Vec::new(), Instant::now());
    let a = mint_at(&mut l, 1, t);
    let b = mint_at(&mut l, 1, t);
    assert!(take_at(&mut l, 1, &a, t + LIFE - Duration::from_secs(1)));
    assert!(!take_at(&mut l, 1, &b, t + LIFE));
}

#[test]
fn a63_few_codes_wait_and_the_oldest_leaves() {
    let (mut l, t) = (Vec::new(), Instant::now());
    let other = mint_at(&mut l, 2, t);
    let first = mint_at(&mut l, 1, t);
    let rest: Vec<String> = (0..MAX_WAITING).map(|_| mint_at(&mut l, 1, t)).collect();
    assert_eq!(l.len(), MAX_WAITING + 1);
    assert!(!take_at(&mut l, 1, &first, t));
    assert!(rest.iter().all(|c| take_at(&mut l, 1, c, t)));
    assert!(take_at(&mut l, 2, &other, t), "another port has its own places");
}

#[test]
fn a63_only_hex_goes_on_a_command_line() {
    let url = address(8421, &mint(8421));
    let code = url.strip_prefix("http://127.0.0.1:8421/#code=").expect("the address form");
    assert!(looks_like_a_code(code), "{url}");
    for bad in ["", "abc", "0123456789abcdef0123456789abcde&", "0123456789abcdef0123456789abcdef0"] {
        assert!(!looks_like_a_code(bad), "{bad:?}");
    }
}

/// The browser is started in one place, with the address made here: no other file hands it an address of its own.
#[test]
fn a63_the_browser_is_opened_in_one_place() {
    let boot = include_str!("cli/boot.rs");
    assert_eq!(boot.matches("open_browser(").count(), 2, "the function and its one caller, `open_code`");
    assert!(boot.contains("open_browser(&crate::one_time::address(port, code))"));
    for (name, src) in [("tray.rs", include_str!("tray.rs")), ("tray_linux.rs", include_str!("tray_linux.rs")), ("tray_mac.rs", include_str!("tray_mac.rs")), ("instance.rs", include_str!("instance.rs"))] {
        assert!(!src.contains("open_browser("), "{name} must use cli::boot::open_page");
        assert!(src.contains("cli::boot::open_page("), "{name}");
    }
}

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

#[tokio::test]
async fn a63_the_page_enters_with_a_code() {
    let dir = std::env::temp_dir().join(format!("buriti-a63-code-{}", HistoryStore::new_id()));
    std::fs::create_dir_all(dir.join("history")).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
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
        token: "the-session-token".into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    let client = reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap();
    let send = |code: String, extra: Option<(&'static str, String)>| {
        let mut r = client.post(format!("http://127.0.0.1:{port}/api/instance/enter")).json(&json!({ "code": code }));
        if let Some((k, v)) = extra {
            r = r.header(k, v);
        }
        async move {
            let a = r.send().await.expect("request");
            let store = a.headers().get("cache-control").and_then(|v| v.to_str().ok()).unwrap_or("").to_string();
            (a.status().as_u16(), store, a.text().await.unwrap_or_default())
        }
    };

    // refused callers do not get the token and do not use the code up
    let code = mint(port);
    for (k, v) in [
        ("host", "evil.example.com".to_string()),
        ("host", format!("evil.example.com:{port}")),
        ("origin", "http://evil.example.com".to_string()),
        ("origin", format!("http://127.0.0.1:{}", port.wrapping_add(1))),
        ("origin", "null".to_string()),
        ("x-buriti-remote", "192.168.1.20".to_string()),
    ] {
        let (st, _, text) = send(code.clone(), Some((k, v.clone()))).await;
        assert_eq!(st, 403, "{k}: {v}");
        assert!(!text.contains("the-session-token"));
    }
    // a form of another site cannot send it: only JSON is read
    let form = client.post(format!("http://127.0.0.1:{port}/api/instance/enter")).header("content-type", "text/plain").body(format!("{{\"code\":\"{code}\"}}")).send().await.unwrap();
    assert_eq!(form.status().as_u16(), 415);

    // the page of this computer: the token, once
    let (st, store, text) = send(code.clone(), Some(("origin", format!("http://127.0.0.1:{port}")))).await;
    assert_eq!((st, store.as_str()), (200, "no-store"), "{text}");
    assert_eq!(serde_json::from_str::<Value>(&text).unwrap()["token"], "the-session-token");
    let (st, _, text) = send(code, None).await;
    assert_eq!(st, 410, "a used code");
    assert!(!text.contains("the-session-token"));
    assert_eq!(send("0".repeat(32), None).await.0, 410, "a made-up code");

    // a second start asks for a code with the token it holds; without it there is none
    let ask = |tok: &'static str| client.post(format!("http://127.0.0.1:{port}/api/instance/code")).header("X-Buriti-Token", tok).send();
    assert_eq!(ask("wrong").await.unwrap().status().as_u16(), 401);
    let c = crate::instance::ask_for_code(port, "the-session-token").await.expect("a code");
    assert!(looks_like_a_code(&c));
    assert!(crate::instance::ask_for_code(port, "wrong").await.is_none());
    assert_eq!(send(c, None).await.0, 200);
    let _ = std::fs::remove_dir_all(&dir);
}
