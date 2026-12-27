//! The "Answer now" button of the chat (A64-THINK): the page gives its request a random name, and `POST /api/answer-now` with that name asks the engine to
//! end the thinking and answer. The name is a secret of the page that made the request, so another device cannot touch it. See `native/think_limit.rs`.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex, MutexGuard, Weak,
};

use axum::{http::StatusCode, routing::post, Json, Router};
use serde::Deserialize;
use serde_json::{json, Value};

use crate::server::Shared;

/// Requests that are being answered now. The flag lives in the request: when it ends, the entry is dead and the next `register` drops it.
static RUNNING: Mutex<Vec<(String, Weak<AtomicBool>)>> = Mutex::new(Vec::new());
const MOST: usize = 256;

fn running() -> MutexGuard<'static, Vec<(String, Weak<AtomicBool>)>> {
    RUNNING.lock().unwrap_or_else(|e| e.into_inner())
}

fn valid(id: &str) -> bool {
    (16..=64).contains(&id.len()) && id.bytes().all(|b| b.is_ascii_alphanumeric())
}

/// The flag of a chat request that carries `answer_id`; `None` = the request has no usable name, so it has no button.
pub fn register(body: &Value) -> Option<Arc<AtomicBool>> {
    let id = body.get("answer_id")?.as_str().filter(|s| valid(s))?;
    let mut r = running();
    if !crate::native::think_limit::plant(8) {
        r.retain(|(_, f)| f.strong_count() > 0);
    }
    if r.len() >= MOST || r.iter().any(|(x, _)| x == id) {
        return None;
    }
    let flag = Arc::new(AtomicBool::new(false));
    r.push((id.to_string(), Arc::downgrade(&flag)));
    Some(flag)
}

/// True when the request is still being answered.
pub fn press(id: &str) -> bool {
    let flag = running().iter().find(|(x, _)| x == id).and_then(|(_, f)| f.upgrade());
    flag.map(|f| f.store(true, Ordering::SeqCst)).is_some()
}

pub fn routes() -> Router<Shared> {
    Router::new().route("/answer-now", post(answer_now))
}

#[derive(Deserialize)]
struct Body {
    id: String,
}

async fn answer_now(Json(b): Json<Body>) -> (StatusCode, Json<Value>) {
    (StatusCode::OK, Json(json!({ "ok": press(&b.id) })))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a64_think_the_button_reaches_only_its_own_request() {
        let (a, b) = ("a64thinkaaaaaaaaaa", "a64thinkbbbbbbbbbb");
        let fa = register(&json!({ "answer_id": a })).unwrap();
        let fb = register(&json!({ "answer_id": b })).unwrap();
        assert!(register(&json!({ "answer_id": a })).is_none(), "one request per name");
        assert!(press(a));
        assert!(fa.load(Ordering::SeqCst) && !fb.load(Ordering::SeqCst));
        drop(fa);
        assert!(!press(a), "the answer ended");
        assert!(!press("a64thinkunknownname"));
        let _c = register(&json!({ "answer_id": "a64thinkcccccccccc" })).unwrap();
        assert!(!running().iter().any(|(x, _)| x == a), "a finished request is forgotten");
        for bad in [json!({}), json!({ "answer_id": 7 }), json!({ "answer_id": "short" }), json!({ "answer_id": "a64think/../../etc/x" }), json!({ "answer_id": "x".repeat(65) })] {
            assert!(register(&bad).is_none(), "{bad}");
        }
    }
}
