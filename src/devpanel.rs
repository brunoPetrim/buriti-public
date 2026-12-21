//! Developer panel data (ROADMAP item 42) and the loaded-models route (item 40, `keep_alive`).
//!
//! * `GET /api/loaded`: each loaded model with its memory and the time left before it unloads (the same values `/api/ps` of the
//!   Ollama format reports in `expires_at`).
//! * `GET /api/devlog`: the last lines of a small in-memory server log (API requests and idle unloads: method, path, status and
//!   time, never a body, a prompt, a key or a query string) and the speed of the last answers (tokens per second, measured on the
//!   chunks the engine produced, the same way the chat screen does it). Nothing is written to disk and nothing leaves the process.

use std::{
    collections::VecDeque,
    sync::{Mutex, OnceLock},
    time::{SystemTime, UNIX_EPOCH},
};

use axum::{extract::State, routing::get, Json, Router};
use serde_json::{json, Value};

use crate::{idle::KeepInfo, server::Shared};

/// Lines and answers kept (the oldest leave first).
pub const LOG_LINES: usize = 500;
pub const LOG_ANSWERS: usize = 50;
/// Ollama reports a model that never unloads about 292 years ahead (`math.MaxInt64` nanoseconds).
const FOREVER_SECS: i64 = 9_223_372_036;

#[derive(Clone, Debug, PartialEq)]
pub struct Line {
    pub ts: i64,
    /// `info`, `warn` or `error` (see `devlog::level_of`)
    pub level: &'static str,
    pub text: String,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub ts: i64,
    pub model: String,
    /// prompt tokens (0 when the engine did not report them), generated tokens and the time of the whole answer; never any text
    pub prompt: u64,
    pub tokens: u64,
    pub ms: u64,
    pub tps: f64,
    /// from the request to the first chunk with words (a model loaded again is part of it); None when there were none
    pub first_ms: Option<u64>,
}

/// A bounded log; the global one below is what the server writes, tests use their own.
#[derive(Default)]
pub struct Ring {
    lines: VecDeque<Line>,
    answers: VecDeque<Answer>,
}

impl Ring {
    pub fn log(&mut self, ts: i64, text: &str) {
        // one line, cleaned of secrets, prompts' paths and queries, bounded: done HERE, where the line is made (devlog.rs)
        let clean = if crate::devlog::plant(5) { text.to_string() } else { crate::devlog::clean(text) };
        if self.lines.len() >= LOG_LINES {
            self.lines.pop_front();
        }
        let level = crate::devlog::level_of(&clean);
        self.lines.push_back(Line { ts, level, text: clean });
    }

    #[allow(clippy::too_many_arguments)]
    pub fn answer(&mut self, ts: i64, model: &str, prompt: u64, tokens: u64, tps: f64, ms: u64, first_ms: Option<u64>) {
        if self.answers.len() >= LOG_ANSWERS {
            self.answers.pop_front();
        }
        self.answers.push_back(Answer { ts, model: crate::devlog::clean(model).chars().take(120).collect(), prompt, tokens, tps, ms, first_ms });
    }

    pub fn to_json(&self) -> Value {
        json!({
            "lines": self.lines.iter().map(|l| json!({ "ts": l.ts, "level": l.level, "text": l.text })).collect::<Vec<_>>(),
            "answers": self.answers.iter().map(|a| json!({ "ts": a.ts, "model": a.model, "prompt_tokens": a.prompt, "tokens": a.tokens, "ms": a.ms, "tps": (a.tps * 10.0).round() / 10.0, "first_ms": a.first_ms })).collect::<Vec<_>>(),
        })
    }
}

fn ring() -> &'static Mutex<Ring> {
    static RING: OnceLock<Mutex<Ring>> = OnceLock::new();
    RING.get_or_init(|| Mutex::new(Ring::default()))
}

pub fn now_secs() -> i64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_secs() as i64).unwrap_or(0)
}

/// Adds a line to the server log of the developer panel.
pub fn log(text: impl AsRef<str>) {
    ring().lock().unwrap_or_else(|e| e.into_inner()).log(now_secs(), text.as_ref());
}

/// Records the speed of one finished answer.
pub fn answer(model: &str, prompt: u64, tokens: u64, tps: f64, ms: u64, first_ms: Option<u64>) {
    ring().lock().unwrap_or_else(|e| e.into_inner()).answer(now_secs(), model, prompt, tokens, tps, ms, first_ms);
}

/// One request line of the access log (`/v1` and the Ollama routes).
pub fn log_request(method: &str, path: &str, status: u16, ms: u128) {
    log(format!("{method} {path} {status} {ms} ms"));
}

/// The `expires_at` of Ollama's `/api/ps`: when the model leaves memory. A model in use or one that never unloads counts as far
/// ahead; with no idle layer to ask the answer is Go's zero time, as before `keep_alive` existed.
pub fn expires_at(info: Option<&KeepInfo>, now: i64) -> String {
    match info {
        None => "0001-01-01T00:00:00Z".to_string(),
        Some(i) => {
            let secs = match (i.forever, i.left.or(i.limit)) {
                (false, Some(d)) => now + (d.as_secs_f64().ceil() as i64).min(FOREVER_SECS),
                _ => now + FOREVER_SECS,
            };
            crate::ollama::rfc3339(secs, 0)
        }
    }
}

/// One loaded model as the screen and `/api/loaded` show it.
pub fn entry(name: &str, engine: &str, state: &str, size_bytes: u64, ram_mb: u64, info: Option<&KeepInfo>, now: i64) -> Value {
    let keep = match info {
        None => json!({ "known": false }),
        Some(i) => json!({
            "known": true,
            "forever": i.forever,
            "in_use": i.busy,
            "limit_seconds": i.limit.map(|d| d.as_secs()),
            "left_seconds": i.left.map(|d| d.as_secs()),
            "from_request": i.from_request,
        }),
    };
    json!({
        "name": name,
        "engine": engine,
        "state": state,
        "loaded": state == "ready",
        "size_bytes": size_bytes,
        "ram_mb": ram_mb,
        "keep_alive": keep,
        "expires_at": if state == "ready" { Value::String(expires_at(info, now)) } else { Value::Null },
    })
}

/// The loaded models now: the model of the settings first, then the extra resident ones (`resident.rs`).
pub async fn snapshot(st: &Shared) -> Value {
    let engine = crate::server::active(st).await;
    let state = engine.status().await.state;
    let s = st.settings.read().await.clone();
    let name = crate::openai::model_id(&s);
    let extras = crate::resident::loaded(st).await;
    let mut models: Vec<Value> = extras
        .iter()
        .map(|x| {
            let size = crate::fit::weights_bytes_of(&st.paths.models.join(&x.model));
            entry(&x.model, x.engine, "ready", size, x.mb, x.info.as_ref(), now_secs())
        })
        .collect();
    if name.is_empty() || !matches!(state, "ready" | "sleeping" | "starting") {
        return json!({ "models": models });
    }
    let size = s.model_file(&st.paths).ok().map(|p| crate::hfmodel::folder::bytes_of(&p)).unwrap_or(0);
    let ram_mb = if state == "ready" {
        let mut pids = vec![sysinfo::Pid::from_u32(std::process::id())];
        pids.extend(engine.child_pid().await.map(sysinfo::Pid::from_u32));
        let mut sys = sysinfo::System::new();
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&pids), true);
        pids.iter().filter_map(|p| sys.process(*p)).map(|p| p.memory()).sum::<u64>() / 1_048_576
    } else {
        0
    };
    let info = engine.keep_info();
    // the extras of the own engine live in this process: take their planned memory out of the figure of the primary (approximate)
    let inside: u64 = extras.iter().filter(|x| !x.engine.starts_with("llama")).map(|x| x.mb).sum();
    models.insert(0, entry(&name, engine.name(), state, size, ram_mb.saturating_sub(inside), info.as_ref(), now_secs()));
    json!({ "models": models })
}

async fn loaded(State(st): State<Shared>) -> Json<Value> {
    Json(snapshot(&st).await)
}

async fn devlog() -> Json<Value> {
    Json(ring().lock().unwrap_or_else(|e| e.into_inner()).to_json())
}

/// `GET /api/dev/state`: the loaded models, the last answers and the log in ONE call (the developer screen). Served to the owner's
/// computer only: `lan::classify` treats `/api/dev/*` and `/api/devlog` as loopback-only.
async fn dev_state(State(st): State<Shared>) -> Json<Value> {
    let mut v = ring().lock().unwrap_or_else(|e| e.into_inner()).to_json();
    v["models"] = snapshot(&st).await["models"].clone();
    v["log_max"] = json!(LOG_LINES);
    v["answers_max"] = json!(LOG_ANSWERS);
    Json(v)
}

pub fn routes() -> Router<Shared> {
    Router::new().route("/loaded", get(loaded)).route("/devlog", get(devlog)).route("/dev/state", get(dev_state))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    fn info(forever: bool, limit: Option<u64>, left: Option<u64>, busy: bool) -> KeepInfo {
        KeepInfo { sleeping: false, busy, forever, limit: limit.map(Duration::from_secs), left: left.map(Duration::from_secs), from_request: false }
    }

    #[test]
    fn ring_is_bounded_and_one_line() {
        let mut r = Ring::default();
        for i in 0..(LOG_LINES + 25) {
            r.log(i as i64, &format!("line {i}"));
        }
        r.log(5, "POST /v1/chat/completions 503 9 ms");
        assert_eq!(r.to_json()["lines"].as_array().unwrap().last().unwrap()["level"], "error");
        r.log(1, "a\nb\r\tc");
        r.log(2, &"x".repeat(1000));
        let j = r.to_json();
        let lines = j["lines"].as_array().unwrap();
        assert_eq!(lines.len(), LOG_LINES);
        assert_eq!(lines[0]["text"], "line 28", "the oldest left first");
        assert_eq!(lines[LOG_LINES - 2]["text"], "a b  c", "control characters become spaces");
        assert_eq!(lines[LOG_LINES - 1]["text"].as_str().unwrap().chars().count(), crate::devlog::LINE_MAX);
        assert_eq!(lines[0]["level"], "info");
        for i in 0..(LOG_ANSWERS + 3) {
            r.answer(i as i64, "m.gguf", 7, 10, 12.345, 900, Some(250));
        }
        let j = r.to_json();
        assert_eq!(j["answers"].as_array().unwrap().len(), LOG_ANSWERS);
        assert_eq!(j["answers"][0]["tps"], 12.3);
        assert_eq!(j["answers"][0]["ts"], 3);
        assert_eq!(j["answers"][0]["prompt_tokens"], 7);
        assert_eq!(j["answers"][0]["ms"], 900);
        assert_eq!(j["answers"][0]["first_ms"], 250);
        assert!(j["answers"][0].get("text").is_none() && j["answers"][0].get("prompt").is_none(), "an answer record holds numbers only");
    }

    #[test]
    fn the_ring_cleans_the_line_where_it_is_made() {
        crate::devlog::add_secret("a18-ring-secret-77");
        let mut r = Ring::default();
        r.log(1, "GET /v1/models/a18-ring-secret-77 200 1 ms");
        r.answer(2, "a18-ring-secret-77.gguf", 3, 4, 5.0, 6, None);
        let all = r.to_json().to_string();
        assert!(!all.contains("a18-ring-secret-77"), "{all}");
        assert!(r.to_json()["lines"][0]["text"].as_str().unwrap().starts_with("GET /v1/models/"));
    }

    #[test]
    fn expires_at_follows_the_time_left() {
        let now = 1_800_000_000;
        // 90 s left: 90 s ahead
        assert_eq!(expires_at(Some(&info(false, Some(300), Some(90), false)), now), crate::ollama::rfc3339(now + 90, 0));
        // in use: the full limit ahead (it restarts when the answer ends)
        assert_eq!(expires_at(Some(&info(false, Some(300), None, true)), now), crate::ollama::rfc3339(now + 300, 0));
        // never unloads: about 292 years ahead, like Ollama's -1
        let far = expires_at(Some(&info(true, None, None, false)), now);
        assert!(far[..4].parse::<u32>().unwrap() > 2300, "{far}");
        // no idle layer: Go's zero time, as before
        assert_eq!(expires_at(None, now), "0001-01-01T00:00:00Z");
    }

    #[test]
    fn entry_shape() {
        let i = info(false, Some(300), Some(120), false);
        let e = entry("m.gguf", "native", "ready", 1000, 5, Some(&i), 100);
        assert_eq!(e["name"], "m.gguf");
        assert_eq!(e["loaded"], true);
        assert_eq!(e["keep_alive"]["left_seconds"], 120);
        assert_eq!(e["keep_alive"]["limit_seconds"], 300);
        assert_eq!(e["keep_alive"]["forever"], false);
        assert_eq!(e["expires_at"], crate::ollama::rfc3339(220, 0));
        let sleeping = entry("m.gguf", "native", "sleeping", 1000, 0, Some(&i), 100);
        assert_eq!(sleeping["loaded"], false);
        assert!(sleeping["expires_at"].is_null());
        assert_eq!(entry("m.gguf", "native", "ready", 1, 1, None, 0)["keep_alive"], json!({ "known": false }));
    }
}
