//! NET-02 / SUP-01: the key and the port of the llama-server children. Plants (`BURITI_PLANT_A39_ENG`): 1 `authed` leaves the header out
//! (`authed_adds_the_bearer_header` and the two client tests), 2 the secret is a constant (`secrets_are_long_hex_and_never_repeat`),
//! 3 the port is the old fixed one (`ports_are_random_and_free`), 5 `--api-key` and its value in the wrong order (`key_args_...`);
//! 4 (the start leaves the key out) is in `llama_server_auth_tests.rs`.

use std::sync::{Arc, Mutex};

use serde_json::{json, Value};
use tokio::{
    io::{AsyncReadExt, AsyncWriteExt},
    net::TcpListener,
};

use super::*;
use crate::search::llama_embed::Server;

pub(crate) const KEY: &str = "test-child-key-0123456789abcdef";

/// A tiny fake llama-server: every request must carry `Authorization: Bearer KEY`, else 401 like the real one with `--api-key`.
/// Answers `/health`, `GET /props` (a media marker), `/v1/embeddings`, `/rerank` and any other POST with one SSE event.
/// Returns the port and what it saw: (request line, was it authorized).
pub(crate) async fn fake_child() -> (u16, Arc<Mutex<Vec<(String, bool)>>>) {
    let l = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
    let port = l.local_addr().unwrap().port();
    let seen: Arc<Mutex<Vec<(String, bool)>>> = Arc::new(Mutex::new(Vec::new()));
    let seen2 = seen.clone();
    tokio::spawn(async move {
        loop {
            let Ok((mut s, _)) = l.accept().await else { return };
            let seen = seen2.clone();
            tokio::spawn(async move {
                let mut buf = Vec::new();
                let mut tmp = [0u8; 8192];
                let (head_end, len) = loop {
                    let n = s.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        return;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                    if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                        let head = String::from_utf8_lossy(&buf[..p]).to_ascii_lowercase();
                        let len = head.lines().find_map(|l| l.strip_prefix("content-length:")).and_then(|v| v.trim().parse::<usize>().ok()).unwrap_or(0);
                        break (p + 4, len);
                    }
                };
                while buf.len() < head_end + len {
                    let n = s.read(&mut tmp).await.unwrap_or(0);
                    if n == 0 {
                        break;
                    }
                    buf.extend_from_slice(&tmp[..n]);
                }
                let head = String::from_utf8_lossy(&buf[..head_end]).to_string();
                let first = head.lines().next().unwrap_or("").to_string();
                let want = format!("authorization: bearer {}", KEY.to_ascii_lowercase());
                let authorized = head.to_ascii_lowercase().lines().any(|l| l.trim() == want);
                seen.lock().unwrap().push((first.clone(), authorized));
                let body_bytes = &buf[head_end..(head_end + len).min(buf.len())];
                let (status, ctype, body) = if !authorized {
                    ("401 Unauthorized", "application/json", json!({ "error": { "message": "Invalid API Key", "code": 401 } }).to_string())
                } else if first.contains("/health") {
                    ("200 OK", "application/json", json!({ "status": "ok" }).to_string())
                } else if first.contains("/props") {
                    ("200 OK", "application/json", json!({ "media_marker": "<__media__>" }).to_string())
                } else if first.contains("/v1/embeddings") {
                    let req: Value = serde_json::from_slice(body_bytes).unwrap_or(Value::Null);
                    let n = req["input"].as_array().map_or(0, Vec::len);
                    let data: Vec<Value> = (0..n).map(|i| json!({ "object": "embedding", "index": i, "embedding": [1.0, 0.0] })).collect();
                    ("200 OK", "application/json", json!({ "object": "list", "data": data }).to_string())
                } else if first.contains("/rerank") {
                    let req: Value = serde_json::from_slice(body_bytes).unwrap_or(Value::Null);
                    let n = req["documents"].as_array().map_or(0, Vec::len);
                    let results: Vec<Value> = (0..n).map(|i| json!({ "index": i, "relevance_score": 0.5 })).collect();
                    ("200 OK", "application/json", json!({ "results": results, "usage": { "total_tokens": 3 } }).to_string())
                } else {
                    ("200 OK", "text/event-stream", "data: {\"ok\":true}\n\ndata: [DONE]\n\n".to_string())
                };
                let _ = s.write_all(format!("HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}", body.len()).as_bytes()).await;
            });
        }
    });
    (port, seen)
}

#[test]
fn secrets_are_long_hex_and_never_repeat() {
    let a = new_secret().unwrap();
    let b = new_secret().unwrap();
    assert_eq!(a.len(), 64, "32 random bytes in hex");
    assert!(a.bytes().all(|c| c.is_ascii_hexdigit()), "{a}");
    assert_ne!(a, b, "a new secret for every start");
}

#[test]
fn ports_are_random_and_free() {
    let mut seen = std::collections::HashSet::new();
    for _ in 0..8 {
        let p = random_port().unwrap();
        assert_ne!(p, OLD_FIXED_PORT, "never the old predictable port");
        assert!(p >= 1024);
        // free: it can be bound now
        let l = std::net::TcpListener::bind(("127.0.0.1", p)).expect("the port was released");
        drop(l);
        seen.insert(p);
    }
    assert!(seen.len() > 1, "not one fixed port: {seen:?}");
}

#[test]
fn key_args_are_the_flag_and_then_the_value() {
    let a: Vec<String> = key_args("abc").iter().map(|s| s.to_string_lossy().into_owned()).collect();
    assert_eq!(a, ["--api-key", "abc"]);
}

#[test]
fn authed_adds_the_bearer_header() {
    let req = authed(reqwest::Client::new().get("http://127.0.0.1:9/x"), "abc").build().unwrap();
    assert_eq!(req.headers().get(reqwest::header::AUTHORIZATION).and_then(|v| v.to_str().ok()), Some("Bearer abc"));
}

#[tokio::test]
async fn the_child_refuses_a_request_without_the_key_and_the_embedding_client_sends_it() {
    let (port, seen) = fake_child().await;
    let http = reqwest::Client::new();
    // anybody who finds the port, without the key
    let r = http.get(format!("http://127.0.0.1:{port}/props")).send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
    let r = http.get(format!("http://127.0.0.1:{port}/props")).header("Authorization", bearer(KEY)).send().await.unwrap();
    assert!(r.status().is_success());
    // Buriti's own client for the embedding and reranking children
    let s = Server::connect_with_key(port, KEY);
    let v = s.embed(&["a".to_string(), "b".to_string()]).await.expect("the embedding client sends the key");
    assert_eq!(v.len(), 2);
    let (scores, _) = s.rerank("q", &["d1".to_string()]).await.expect("the reranking client sends the key");
    assert_eq!(scores.len(), 1);
    // a client that has no key is refused by the child
    let e = Server::connect(port).embed(&["a".to_string()]).await.unwrap_err();
    assert!(e.contains("401"), "{e}");
    let log = seen.lock().unwrap().clone();
    assert_eq!(log.iter().filter(|(_, ok)| !*ok).count(), 2, "only the two requests made without a key were refused: {log:?}");
}
