//! NET-11 (safety headers and the Content-Security-Policy), NET-13 (the session token compared in full, the owner's paths kept from the
//! network). Planted bugs (`BURITI_PLANT_A40_NET=<n>`, see `a40_plant` in `server.rs`) and the test that must fail:
//!   4 the session token is accepted by its beginning            -> a40_net_the_session_token_must_match_in_full
//!   5 `/api/system` hands the local paths to the network         -> a40_net_the_paths_of_this_computer_stay_with_its_owner
//!   6 the page has no Content-Security-Policy                    -> a40_net_the_page_and_the_api_carry_the_safety_headers
//!   7 `/api/*` has no `Cache-Control: no-store`                  -> a40_net_the_page_and_the_api_carry_the_safety_headers
//!   8 nosniff, referrer and frame headers missing                -> a40_net_the_page_and_the_api_carry_the_safety_headers
//!   9 `no-store` lands outside `/api` and on `/v1`               -> a40_net_the_page_and_the_api_carry_the_safety_headers
//!
//! Not covered: a real browser loading the page under the policy (the policy was written from reading `web/index.html` and `web/*.js`: every `fetch`
//! goes to `/api`, media are `blob:` URLs, pictures are `/images`, `blob:` or `data:`; no worker, frame, font or other site). The `/api/system` route itself
//! (it starts the GPU discovery child) is not called: the rule is the pure function `hide_owner_paths`.

use std::{
    sync::{
        atomic::{AtomicU32, Ordering},
        Arc,
    },
    time::Duration,
};

use async_trait::async_trait;

use super::*;
use crate::engine::{ByteStream, CompletionRequest, EngineStatus};

struct Quiet;

#[async_trait]
impl Engine for Quiet {
    fn name(&self) -> &'static str {
        "fake"
    }
    async fn start(&self, _s: &Settings) -> Result<(), String> {
        Ok(())
    }
    async fn stop(&self) {}
    async fn status(&self) -> crate::engine::EngineStatus {
        EngineStatus { state: "stopped", message: None }
    }
    async fn chat(&self, _req: ChatRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
}

const TOKEN: &str = "0123456789abcdef0123456789abcdef";

async fn serve() -> (u16, std::path::PathBuf) {
    static N: AtomicU32 = AtomicU32::new(0);
    let home = std::env::temp_dir().join(format!("buriti-a40net-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&home);
    std::fs::create_dir_all(&home).unwrap();
    let paths = Paths { home: home.clone(), models: home.join("models"), engine_dir: home.join("engine"), history: home.join("history"), settings_file: home.join("settings.json") };
    std::fs::create_dir_all(&paths.models).unwrap();
    let history = HistoryStore::open(home.join("history"), &home.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let engine: Arc<dyn Engine> = Arc::new(Quiet);
    let st = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(Settings { engine_kind: "native".into(), processor: "cpu".into(), ..Settings::default() }),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: TOKEN.into(),
        api_key: RwLock::new("testkey".into()),
        port,
    });
    let app = router(st);
    tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (port, home)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(Duration::from_secs(30)).no_proxy().build().unwrap()
}

fn hdr(r: &reqwest::Response, name: &str) -> Option<String> {
    r.headers().get(name).and_then(|v| v.to_str().ok()).map(str::to_string)
}

#[tokio::test]
async fn a40_net_the_page_and_the_api_carry_the_safety_headers() {
    let (port, home) = serve().await;
    let url = |p: &str| format!("http://127.0.0.1:{port}{p}");

    // the page: the policy and the three basic headers
    let page = client().get(url("/")).send().await.unwrap();
    assert_eq!(page.status().as_u16(), 200);
    let csp = hdr(&page, "content-security-policy").expect("the page must carry a Content-Security-Policy");
    for part in [
        "default-src 'self'",
        "script-src 'self' 'unsafe-inline'",
        "style-src 'self' 'unsafe-inline'",
        "img-src 'self' blob: data:",
        "media-src 'self' blob:",
        "connect-src 'self'",
        "object-src 'none'",
        "base-uri 'none'",
        "frame-ancestors 'none'",
    ] {
        assert!(csp.contains(part), "the policy lacks `{part}`: {csp}");
    }
    assert_eq!(hdr(&page, "x-content-type-options").as_deref(), Some("nosniff"));
    assert_eq!(hdr(&page, "referrer-policy").as_deref(), Some("no-referrer"));
    assert_eq!(hdr(&page, "x-frame-options").as_deref(), Some("DENY"));
    assert_ne!(hdr(&page, "cache-control").as_deref(), Some("no-store"), "the page itself is not an API answer");

    // an API route: no-store and the three basic headers; no page policy (it is not a page)
    let api = client().get(url("/api/settings")).header("X-Buriti-Token", TOKEN).send().await.unwrap();
    assert_eq!(api.status().as_u16(), 200);
    assert_eq!(hdr(&api, "cache-control").as_deref(), Some("no-store"));
    assert_eq!(hdr(&api, "x-content-type-options").as_deref(), Some("nosniff"));
    assert_eq!(hdr(&api, "referrer-policy").as_deref(), Some("no-referrer"));
    assert_eq!(hdr(&api, "x-frame-options").as_deref(), Some("DENY"));
    assert!(hdr(&api, "content-security-policy").is_none());
    // the refusal of the guard carries them too
    let denied = client().get(url("/api/settings")).send().await.unwrap();
    assert_eq!(denied.status().as_u16(), 401);
    assert_eq!(hdr(&denied, "cache-control").as_deref(), Some("no-store"));

    // where they must NOT apply: the cached logo keeps its own cache rule, a script gets no policy, `/v1` is left alone
    let logo = client().get(url("/images/buriti_icon.png")).send().await.unwrap();
    assert_eq!(logo.status().as_u16(), 200);
    assert_eq!(hdr(&logo, "cache-control").as_deref(), Some("public, max-age=86400"), "a route that sets its own cache rule keeps it");
    assert!(hdr(&logo, "content-security-policy").is_none());
    let script = client().get(url("/lang/en.js")).send().await.unwrap();
    assert!(hdr(&script, "content-security-policy").is_none());
    assert_ne!(hdr(&script, "cache-control").as_deref(), Some("no-store"));
    let v1 = client().get(url("/v1/models")).send().await.unwrap();
    for name in ["cache-control", "x-frame-options", "x-content-type-options", "referrer-policy", "content-security-policy"] {
        assert!(hdr(&v1, name).is_none(), "`/v1` must not get `{name}`: {:?}", hdr(&v1, name));
    }
    let _ = std::fs::remove_dir_all(&home);
}

/// The rule on its own, without a server: an existing header is never overwritten, and a header map of `/v1` stays empty.
#[test]
fn a40_net_an_existing_header_is_kept_and_v1_is_left_alone() {
    let mut h = HeaderMap::new();
    h.insert(header::CACHE_CONTROL, "private, max-age=60".parse().unwrap());
    h.insert(header::X_CONTENT_TYPE_OPTIONS, "nosniff".parse().unwrap());
    apply_security_headers("/api/photos/thumb", &mut h);
    assert_eq!(h.get(header::CACHE_CONTROL).unwrap(), "private, max-age=60");
    assert_eq!(h.get(header::X_CONTENT_TYPE_OPTIONS).unwrap().to_str().unwrap(), "nosniff");
    assert_eq!(h.get_all(header::X_CONTENT_TYPE_OPTIONS).iter().count(), 1);
    let mut v = HeaderMap::new();
    apply_security_headers("/v1/chat/completions", &mut v);
    apply_security_headers("/v1", &mut v);
    assert!(v.is_empty(), "{v:?}");
    let mut other = HeaderMap::new();
    apply_security_headers("/apix/tags", &mut other); // only `/api` and what is under it count as the API
    assert!(other.get(header::CACHE_CONTROL).is_none());
}

#[tokio::test]
async fn a40_net_the_session_token_must_match_in_full() {
    let (port, home) = serve().await;
    let call = |tok: &str| {
        let tok = tok.to_string();
        let url = format!("http://127.0.0.1:{port}/api/settings");
        async move { client().get(url).header("X-Buriti-Token", tok).send().await.unwrap().status().as_u16() }
    };
    assert_eq!(call(TOKEN).await, 200);
    assert_eq!(call(&TOKEN[..TOKEN.len() - 1]).await, 401, "a token missing its last character");
    assert_eq!(call(&TOKEN[..8]).await, 401, "the beginning of the token");
    assert_eq!(call(&format!("{TOKEN}0")).await, 401, "the token with something after it");
    assert_eq!(call("").await, 401);
    assert!(token_matches(TOKEN, TOKEN));
    assert!(!token_matches("0123456789abcdef", TOKEN));
    assert!(!token_matches(&TOKEN.to_ascii_uppercase(), TOKEN));
    let _ = std::fs::remove_dir_all(&home);
}

/// NET-13, the rest: the settings and the list of models are open to a paired device, which needs the names and not the folders.
#[test]
fn a63_net_the_settings_and_the_models_show_no_folder_to_the_network() {
    let s = Settings {
        model_path: "C:\\Team\\models\\a.gguf".into(),
        draft_model: "/srv/people/someone/b.gguf".into(),
        fim_model_path: "c.gguf".into(),
        lora: vec![crate::config::LoraEntry { path: "D:/x/adapters/d.gguf".into(), scale: 1.0 }],
        ..Settings::default()
    };
    let own = settings_view(s.clone(), false);
    assert_eq!((own.model_path.as_str(), own.lora[0].path.as_str()), (s.model_path.as_str(), "D:/x/adapters/d.gguf"), "the owner's own view does not change");
    let net = settings_view(s, true);
    assert_eq!(net.model_path, "a.gguf");
    assert_eq!(net.draft_model, "b.gguf");
    assert_eq!(net.fim_model_path, "c.gguf");
    assert_eq!(net.lora[0].path, "d.gguf");
    let mut m = json!({ "dir": "C:/a/models", "models": [], "free_bytes": 1 });
    hide_owner_paths(&mut m, true);
    assert!(m.get("dir").is_none(), "{m}");
    assert_eq!(m["free_bytes"], 1);
}

#[test]
fn a40_net_the_paths_of_this_computer_stay_with_its_owner() {
    let full = || json!({ "version": "x", "ram_mb": 1, "engine_path": "C:/a/llama-server", "data_dir": "C:/a", "key_file": "C:/a/key.bin", "engine_found": true });
    let mut owner = full();
    hide_owner_paths(&mut owner, false);
    assert_eq!(owner, full(), "the owner's own view does not change");
    let mut net = full();
    hide_owner_paths(&mut net, true);
    for k in ["engine_path", "data_dir", "key_file"] {
        assert!(net.get(k).is_none(), "{k} must not reach the network: {net}");
    }
    assert_eq!(net["version"], "x");
    assert_eq!(net["engine_found"], true);
    assert_eq!(net["ram_mb"], 1);
}
