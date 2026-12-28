//! Step 3: the local API, against this very program over loopback with the API key: OpenAI `/v1` (stream and not), `/v1/models`, the
//! Anthropic `/v1/messages`, the Ollama `/api/chat`, `/api/tags`, `/api/ps` and `keep_alive` 0. Runs while the first model is loaded.

use std::time::Duration;

use serde_json::{json, Value};

use super::{clip, is_stop, Ctx, Resp, SHORT_TIMEOUT};
use crate::helpme::report::Status;

fn ok_json(r: &Resp) -> Option<&Value> {
    r.json.as_ref().filter(|_| r.status == 200)
}

fn fail_detail(r: &Resp) -> String {
    format!("status {}: {}", r.status, clip(&r.text, 140))
}

pub async fn run(ctx: &Ctx, model: &str) {
    let j = &ctx.job;
    j.step("api", "Local API");
    j.touch("api");
    let me = ctx.me();
    let item = |st: Status, name: &str, d: &str| j.item("api", st, name, d, None);

    // GET /v1/models
    match ctx.get(&me, "/v1/models", SHORT_TIMEOUT).await {
        Ok(r) => match ok_json(&r) {
            Some(v) if v["data"].as_array().is_some_and(|a| !a.is_empty()) => item(Status::Pass, "GET /v1/models", &format!("{} model(s) listed, {:.2} s", v["data"].as_array().map_or(0, |a| a.len()), r.secs)),
            _ => item(Status::Fail, "GET /v1/models", &fail_detail(&r)),
        },
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "GET /v1/models", &clip(&e, 200)),
    }

    // POST /v1/chat/completions, not streamed
    let msg = json!([{ "role": "user", "content": "Say hello in one short sentence." }]);
    match ctx.post(&me, "/v1/chat/completions", json!({ "messages": msg, "max_tokens": 24, "temperature": 0, "stream": false }), SHORT_TIMEOUT.max(Duration::from_secs(300))).await {
        Ok(r) => match ok_json(&r) {
            Some(v) if v["choices"][0]["message"]["content"].as_str().is_some_and(|s| !s.trim().is_empty()) && v["usage"]["completion_tokens"].is_u64() => {
                item(Status::Pass, "POST /v1/chat/completions (not streamed)", &format!("answer and usage present, {:.2} s", r.secs))
            }
            _ => item(Status::Fail, "POST /v1/chat/completions (not streamed)", &fail_detail(&r)),
        },
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "POST /v1/chat/completions (not streamed)", &clip(&e, 200)),
    }

    // streamed: events end with [DONE] and carry at least one text piece
    match ctx.post(&me, "/v1/chat/completions", json!({ "messages": msg, "max_tokens": 24, "temperature": 0, "stream": true }), Duration::from_secs(300)).await {
        Ok(r) if r.status == 200 => {
            let pieces = r.text.lines().filter_map(|l| l.strip_prefix("data:")).filter_map(|d| serde_json::from_str::<Value>(d.trim()).ok()).filter(|v| v["choices"][0]["delta"]["content"].as_str().is_some_and(|s| !s.is_empty())).count();
            let done = r.text.contains("data: [DONE]");
            if pieces > 0 && done {
                item(Status::Pass, "POST /v1/chat/completions (streamed)", &format!("{pieces} text events and [DONE], {:.2} s", r.secs));
            } else {
                item(Status::Fail, "POST /v1/chat/completions (streamed)", &format!("{pieces} text events, [DONE] {}", if done { "present" } else { "missing" }));
            }
        }
        Ok(r) => item(Status::Fail, "POST /v1/chat/completions (streamed)", &fail_detail(&r)),
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "POST /v1/chat/completions (streamed)", &clip(&e, 200)),
    }

    // Anthropic messages
    match ctx.post(&me, "/v1/messages", json!({ "model": model, "max_tokens": 24, "messages": [{ "role": "user", "content": "Say hello in one short sentence." }] }), Duration::from_secs(300)).await {
        Ok(r) => match ok_json(&r) {
            Some(v) if v["content"][0]["text"].as_str().is_some_and(|s| !s.trim().is_empty()) => item(Status::Pass, "POST /v1/messages (Anthropic)", &format!("text block present, {:.2} s", r.secs)),
            _ => item(Status::Fail, "POST /v1/messages (Anthropic)", &fail_detail(&r)),
        },
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "POST /v1/messages (Anthropic)", &clip(&e, 200)),
    }

    // Ollama format
    match ctx.post(&me, "/api/chat", json!({ "model": model, "messages": msg, "stream": false, "options": { "num_predict": 24, "temperature": 0 } }), Duration::from_secs(300)).await {
        Ok(r) => match ok_json(&r) {
            Some(v) if v["message"]["content"].as_str().is_some_and(|s| !s.trim().is_empty()) && v["done"] == true => item(Status::Pass, "POST /api/chat (Ollama)", &format!("message and done present, {:.2} s", r.secs)),
            _ => item(Status::Fail, "POST /api/chat (Ollama)", &fail_detail(&r)),
        },
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "POST /api/chat (Ollama)", &clip(&e, 200)),
    }
    match ctx.get(&me, "/api/tags", SHORT_TIMEOUT).await {
        Ok(r) => match ok_json(&r) {
            Some(v) if v["models"].is_array() => item(Status::Pass, "GET /api/tags (Ollama)", &format!("{} model(s) listed", v["models"].as_array().map_or(0, |a| a.len()))),
            _ => item(Status::Fail, "GET /api/tags (Ollama)", &fail_detail(&r)),
        },
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "GET /api/tags (Ollama)", &clip(&e, 200)),
    }
    match ctx.get(&me, "/api/ps", SHORT_TIMEOUT).await {
        Ok(r) => match ok_json(&r) {
            Some(v) if v["models"].as_array().is_some_and(|a| !a.is_empty()) => item(Status::Pass, "GET /api/ps (Ollama), model loaded", "the loaded model is listed"),
            Some(_) => item(Status::Fail, "GET /api/ps (Ollama), model loaded", "the list is empty while a model is loaded"),
            None => item(Status::Fail, "GET /api/ps (Ollama), model loaded", &fail_detail(&r)),
        },
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "GET /api/ps (Ollama), model loaded", &clip(&e, 200)),
    }

    // the page, the command line and the two APIs: the same text, none slower than the page
    super::doors::run(ctx, model).await;
    if j.stopped() {
        return;
    }
    j.step("api", "Local API");

    // keep_alive 0: the model leaves memory when the answer is over
    match ctx.post(&me, "/api/chat", json!({ "model": model, "messages": msg, "stream": false, "keep_alive": 0, "options": { "num_predict": 8, "temperature": 0 } }), Duration::from_secs(300)).await {
        Ok(r) if r.status == 200 => {
            let mut gone = false;
            for _ in 0..20 {
                if let Ok(p) = ctx.get(&me, "/api/ps", SHORT_TIMEOUT).await {
                    if p.json.as_ref().is_some_and(|v| v["models"].as_array().is_some_and(|a| a.is_empty())) {
                        gone = true;
                        break;
                    }
                }
                if j.sleep(Duration::from_millis(500)).await {
                    return;
                }
            }
            if gone {
                item(Status::Pass, "keep_alive 0 and GET /api/ps", "the model left memory after the answer and /api/ps is empty");
            } else {
                item(Status::Fail, "keep_alive 0 and GET /api/ps", "the model was still listed 10 s after an answer with keep_alive 0");
            }
        }
        Ok(r) => item(Status::Fail, "keep_alive 0 and GET /api/ps", &fail_detail(&r)),
        Err(e) if is_stop(&e) => return,
        Err(e) => item(Status::Fail, "keep_alive 0 and GET /api/ps", &clip(&e, 200)),
    }
}
