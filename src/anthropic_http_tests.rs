//! The Anthropic Messages API subset (`anthropic.rs`) through the real HTTP server (axum) with a fake engine: what is refused (and
//! never reaches the engine), what the engine receives, the answers and the streaming events. One test per behaviour; the last one
//! (ignored) runs the smallest own-engine model for real.

use std::sync::{Arc, Mutex};

use async_trait::async_trait;
use axum::body::Bytes;
use futures_util::{stream, StreamExt};
use serde_json::{json, Value};
use tokio::sync::RwLock;

use super::*;
use crate::{
    config::{Paths, Settings},
    engine::{ByteStream, ChatRequest, CompletionRequest, Engine, EngineStatus},
    history::HistoryStore,
    image::VisionCaps,
    server::{router, AppState, Engines},
    v1_images::tests::{data_url, png_bytes},
};

#[derive(Clone)]
struct Setup {
    ready: bool,
    /// the engine can count prompt tokens (the own engine can, llama.cpp cannot)
    counts: bool,
    reply: Vec<Value>,
    /// the engine reads the prompt this long before its first chunk (a long prefill)
    delay_ms: u64,
}

fn chunk(text: &str, finish: Option<&str>) -> Value {
    json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": finish }] })
}

fn thought(text: &str) -> Value {
    json!({ "choices": [{ "index": 0, "delta": { "reasoning_content": text, "content": null }, "finish_reason": null }] })
}

fn with_usage(mut c: Value, p: u64, n: u64) -> Value {
    c["usage"] = json!({ "prompt_tokens": p, "completion_tokens": n, "total_tokens": p + n });
    c
}

impl Default for Setup {
    fn default() -> Self {
        Setup { ready: true, counts: true, delay_ms: 0, reply: vec![chunk(" hello", None), chunk(" world", None), with_usage(chunk("", Some("stop")), 7, 2)] }
    }
}

struct Fake {
    setup: Setup,
    asked: Mutex<Vec<ChatRequest>>,
    counted: Mutex<Vec<(Vec<(String, String)>, bool)>>,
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
        EngineStatus { state: if self.setup.ready { "ready" } else { "stopped" }, message: None }
    }
    async fn chat(&self, req: ChatRequest) -> Result<ByteStream, String> {
        self.asked.lock().unwrap().push(req);
        let mut chunks: Vec<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> = self.setup.reply.iter().map(|c| Ok(Bytes::from(format!("data: {c}\n\n")))).collect();
        chunks.push(Ok(Bytes::from_static(b"data: [DONE]\n\n")));
        if self.setup.delay_ms > 0 {
            let wait = std::time::Duration::from_millis(self.setup.delay_ms);
            let slow = stream::once(async move { tokio::time::sleep(wait).await }).filter_map(|_| async { None::<Result<Bytes, Box<dyn std::error::Error + Send + Sync>>> });
            return Ok(Box::pin(slow.chain(stream::iter(chunks))));
        }
        Ok(Box::pin(stream::iter(chunks)))
    }
    async fn complete(&self, _req: CompletionRequest) -> Result<ByteStream, String> {
        Err("not used".into())
    }
    fn tool_support(&self) -> crate::tools::ToolSupport {
        crate::tools::ToolSupport::Yes(crate::tools::ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None })
    }
    fn supports_constraint(&self) -> bool {
        true
    }
    fn vision(&self) -> Option<VisionCaps> {
        Some(VisionCaps { tile: 8, per_tile: 4, max_grid: 2, longest_edge: 0, fit: None })
    }
    fn count_prompt_tokens(&self, messages: &[crate::engine::ChatMsg], thinking: bool) -> Option<usize> {
        if !self.setup.counts {
            return None;
        }
        self.counted.lock().unwrap().push((messages.iter().map(|m| (m.role.clone(), m.content.clone())).collect(), thinking));
        Some(messages.iter().map(|m| m.content.len()).sum())
    }
}

const KEY: &str = "testkey";

async fn rig_with(engine: Arc<dyn Engine>, settings: Settings) -> u16 {
    let mut id = [0u8; 8];
    let _ = getrandom::fill(&mut id);
    let dir = std::env::temp_dir().join(format!("buriti-anth-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let paths = Paths { home: dir.clone(), models: dir.join("models"), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let history = HistoryStore::open(dir.join("history"), &dir.join("key.bin")).unwrap();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = listener.local_addr().unwrap().port();
    let state = Arc::new(AppState {
        whisper: crate::whisper::Whisper::new(paths.clone()),
        paths,
        settings: RwLock::new(settings),
        engines: Engines { llama: engine.clone(), native: engine },
        history,
        downloads: crate::download::Downloads::new(),
        token: "t".into(),
        api_key: RwLock::new(KEY.into()),
        port,
    });
    tokio::spawn(async move {
        let _ = axum::serve(listener, router(state)).await;
    });
    port
}

async fn rig(setup: Setup) -> (u16, Arc<Fake>) {
    let fake = Arc::new(Fake { setup, asked: Mutex::new(vec![]), counted: Mutex::new(vec![]) });
    let settings = Settings { engine_kind: "native".into(), model: "local-model".into(), ctx_size: 4096, ..Settings::default() };
    (rig_with(fake.clone(), settings).await, fake)
}

fn client() -> reqwest::Client {
    reqwest::Client::builder().timeout(std::time::Duration::from_secs(120)).no_proxy().build().unwrap()
}

/// POST with the key the way the Anthropic SDK sends it (`x-api-key`).
async fn post_json(port: u16, path: &str, body: &Value) -> (u16, String) {
    let r = client()
        .post(format!("http://127.0.0.1:{port}{path}"))
        .header("x-api-key", KEY)
        .header("anthropic-version", "2023-06-01")
        .header("Content-Type", "application/json")
        .body(body.to_string())
        .send()
        .await
        .expect("request");
    (r.status().as_u16(), r.text().await.expect("body"))
}

const MSGS: &str = "/v1/messages";
const COUNT: &str = "/v1/messages/count_tokens";

fn req(extra: Value) -> Value {
    let mut b = json!({ "model": "local-model", "max_tokens": 64, "messages": [{ "role": "user", "content": "hi" }] });
    b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
    b
}

fn parsed(text: &str) -> Value {
    serde_json::from_str(text).unwrap_or_else(|e| panic!("not JSON ({e}): {text}"))
}

/// `(event name, data)` of each event of an SSE body; the name must equal `data.type`.
fn events(sse: &str) -> Vec<(String, Value)> {
    sse.split("\n\n")
        .filter(|b| !b.trim().is_empty())
        .map(|b| {
            let name = b.lines().find_map(|l| l.strip_prefix("event: ")).unwrap_or_else(|| panic!("no event line in {b:?}")).to_string();
            let data: Value = parsed(b.lines().find_map(|l| l.strip_prefix("data: ")).unwrap_or_else(|| panic!("no data line in {b:?}")));
            assert_eq!(data["type"], name.as_str(), "the event name and data.type agree");
            (name, data)
        })
        .collect()
}

fn names(ev: &[(String, Value)]) -> Vec<&str> {
    ev.iter().map(|(n, _)| n.as_str()).collect()
}

/// A compact reading of a stream (A24): one entry per event with the block type and index; consecutive pieces of one block's tool
/// arguments collapse into one `json@<index>` entry (how many pieces there are is the model's business, where they go is not).
fn shape(ev: &[(String, Value)]) -> Vec<String> {
    let mut out: Vec<String> = vec![];
    for (n, d) in ev {
        let s = match n.as_str() {
            "content_block_start" => format!("start:{}@{}", d["content_block"]["type"].as_str().unwrap(), d["index"]),
            "content_block_delta" => match d["delta"]["type"].as_str().unwrap() {
                "input_json_delta" => format!("json@{}", d["index"]),
                t => format!("{t}@{}", d["index"]),
            },
            "content_block_stop" => format!("stop@{}", d["index"]),
            other => other.to_string(),
        };
        if s.starts_with("json@") && out.last() == Some(&s) {
            continue;
        }
        out.push(s);
    }
    out
}

/// The `partial_json` pieces of block `index`, concatenated in order.
fn json_of(ev: &[(String, Value)], index: u64) -> String {
    ev.iter().filter(|e| e.0 == "content_block_delta" && e.1["index"] == index && e.1["delta"]["type"] == "input_json_delta").map(|e| e.1["delta"]["partial_json"].as_str().unwrap().to_string()).collect()
}

fn count_json_pieces(ev: &[(String, Value)]) -> usize {
    ev.iter().filter(|e| e.1["delta"]["type"] == "input_json_delta").count()
}

fn assert_anth_error(status: u16, text: &str, want_status: u16, want_kind: &str) -> String {
    let v = parsed(text);
    assert_eq!((status, v["type"].as_str(), v["error"]["type"].as_str()), (want_status, Some("error"), Some(want_kind)), "{text}");
    v["error"]["message"].as_str().unwrap_or_else(|| panic!("no message in {text}")).to_string()
}

// ------------------------------------------------------------------------------------------ answers

#[tokio::test]
async fn a_text_answer_has_the_message_shape_and_the_engine_gets_the_translated_request() {
    let (port, fake) = rig(Setup::default()).await;
    let body = req(json!({ "system": [{ "type": "text", "text": "Be brief.", "cache_control": { "type": "ephemeral" } }, { "type": "text", "text": "Be kind." }],
        "temperature": 0.5, "top_p": 0.9, "top_k": 40, "max_tokens": 50,
        "messages": [{ "role": "user", "content": [{ "type": "text", "text": "hi", "cache_control": { "type": "ephemeral" } }] }, { "role": "assistant", "content": "Hello." }, { "role": "user", "content": "again" }] }));
    let (status, text) = post_json(port, MSGS, &body).await;
    assert_eq!(status, 200, "{text}");
    let v = parsed(&text);
    assert!(v["id"].as_str().unwrap().starts_with("msg_"), "{text}");
    assert_eq!((v["type"].as_str(), v["role"].as_str(), v["model"].as_str(), v["stop_reason"].as_str()), (Some("message"), Some("assistant"), Some("local-model"), Some("end_turn")), "{text}");
    assert!(v["stop_sequence"].is_null());
    assert_eq!(v["content"], json!([{ "type": "text", "text": " hello world" }]));
    assert_eq!(v["usage"], json!({ "input_tokens": 7, "output_tokens": 2 }));
    let asked = fake.asked.lock().unwrap();
    let r = &asked[0];
    assert_eq!(
        r.messages.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect::<Vec<_>>(),
        [("system", "Be brief.\n\nBe kind."), ("user", "hi"), ("assistant", "Hello."), ("user", "again")]
    );
    assert_eq!((r.max_tokens, r.temperature, r.sampling.top_p, r.sampling.top_k), (Some(50), Some(0.5), Some(0.9), Some(40)));
    assert!(r.stop.is_empty(), "stop sequences are matched here, not in the engine");
}

#[tokio::test]
async fn the_stream_has_the_anthropic_event_order() {
    let (port, _) = rig(Setup::default()).await;
    let (status, sse) = post_json(port, MSGS, &req(json!({ "stream": true }))).await;
    assert_eq!(status, 200, "{sse}");
    let ev = events(&sse);
    assert_eq!(names(&ev), ["message_start", "content_block_start", "ping", "content_block_delta", "content_block_delta", "content_block_stop", "message_delta", "message_stop"], "{sse}");
    let m = &ev[0].1["message"];
    assert_eq!((m["role"].as_str(), m["content"].clone(), m["stop_reason"].clone()), (Some("assistant"), json!([]), Value::Null));
    assert!(m["id"].as_str().unwrap().starts_with("msg_"));
    assert_eq!(ev[1].1["content_block"], json!({ "type": "text", "text": "" }));
    assert_eq!(ev[1].1["index"], 0);
    assert_eq!(ev[3].1["delta"], json!({ "type": "text_delta", "text": " hello" }));
    assert_eq!(ev[4].1["delta"], json!({ "type": "text_delta", "text": " world" }));
    assert!(ev[3..=5].iter().all(|(_, d)| d["index"] == 0));
    assert_eq!(ev[6].1["delta"], json!({ "stop_reason": "end_turn", "stop_sequence": null }));
    assert_eq!(ev[6].1["usage"], json!({ "input_tokens": 7, "output_tokens": 2 }));
}

#[tokio::test]
async fn a_usage_chunk_after_the_finish_still_reaches_message_delta() {
    // llama-server sends the token count in a chunk of its own after the finish
    let reply = vec![chunk("Hi", None), chunk("", Some("stop")), json!({ "choices": [], "usage": { "prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4 } })];
    let (port, _) = rig(Setup { reply, ..Default::default() }).await;
    let ev = events(&post_json(port, MSGS, &req(json!({ "stream": true }))).await.1);
    assert_eq!(ev[ev.len() - 2].1["usage"], json!({ "input_tokens": 3, "output_tokens": 1 }));
}

#[tokio::test]
async fn thinking_becomes_thinking_blocks_only_when_asked() {
    let reply = vec![thought("The user "), thought("wants hi."), chunk("Hi", None), chunk("!", None), with_usage(chunk("", Some("stop")), 5, 4)];
    let (port, _) = rig(Setup { reply, ..Default::default() }).await;
    let thinking = json!({ "type": "enabled", "budget_tokens": 2048 });
    let v = parsed(&post_json(port, MSGS, &req(json!({ "thinking": thinking }))).await.1);
    assert_eq!(v["content"], json!([{ "type": "thinking", "thinking": "The user wants hi.", "signature": "" }, { "type": "text", "text": "Hi!" }]), "{v}");
    let ev = events(&post_json(port, MSGS, &req(json!({ "thinking": thinking, "stream": true }))).await.1);
    assert_eq!(
        names(&ev),
        ["message_start", "content_block_start", "ping", "content_block_delta", "content_block_delta", "content_block_stop", "content_block_start", "content_block_delta", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]
    );
    assert_eq!(ev[1].1["content_block"]["type"], "thinking");
    assert_eq!(ev[3].1["delta"], json!({ "type": "thinking_delta", "thinking": "The user " }));
    assert_eq!((ev[6].1["index"].clone(), ev[6].1["content_block"]["type"].clone()), (json!(1), json!("text")));
    // not asked: the thinking is dropped, the answer is the same
    let v = parsed(&post_json(port, MSGS, &req(json!({}))).await.1);
    assert_eq!(v["content"], json!([{ "type": "text", "text": "Hi!" }]));
}

/// A27-E7. Planted: `BURITI_PLANT_A27_E7=1` (the budget is not mapped).
#[test]
fn the_thinking_budget_becomes_the_reasoning_effort() {
    let level = |thinking: Value| {
        let body = req(json!({ "thinking": thinking }));
        let c = convert(&body, &body.to_string(), false).map(|c| c.chat);
        c.unwrap().get("reasoning_effort").cloned()
    };
    assert_eq!(level(json!({ "type": "enabled", "budget_tokens": 1024 })), Some(json!("low")));
    assert_eq!(level(json!({ "type": "enabled", "budget_tokens": 10000 })), Some(json!("medium")));
    assert_eq!(level(json!({ "type": "adaptive", "budget_tokens": 32000 })), Some(json!("high")));
    assert_eq!(level(json!({ "type": "adaptive" })), None, "no budget: the setting decides");
    assert_eq!(level(json!({ "type": "enabled", "budget_tokens": null })), None);
    assert_eq!(level(json!({ "type": "disabled", "budget_tokens": 32000 })), None);
}

#[tokio::test]
async fn a_think_tag_in_the_text_is_split_into_a_thinking_block() {
    // the way Qwen3 thinks: inside the text, the tag cut in the middle by the chunking
    let reply = vec![chunk("<thi", None), chunk("nk>\nSum.", None), chunk(" Easy.</th", None), chunk("ink>\n\nIt is 4.", None), chunk("", Some("stop"))];
    let (port, _) = rig(Setup { reply: reply.clone(), ..Default::default() }).await;
    let v = parsed(&post_json(port, MSGS, &req(json!({ "thinking": { "type": "enabled", "budget_tokens": 1024 }, "stream": false }))).await.1);
    assert_eq!(v["content"], json!([{ "type": "thinking", "thinking": "\nSum. Easy.", "signature": "" }, { "type": "text", "text": "It is 4." }]), "{v}");
    // without `thinking` the text is left as the model wrote it
    let v = parsed(&post_json(port, MSGS, &req(json!({}))).await.1);
    assert_eq!(v["content"][0]["text"], "<think>\nSum. Easy.</think>\n\nIt is 4.");
}

#[tokio::test]
async fn a_stop_sequence_ends_the_answer_and_is_named() {
    // "STOP" arrives cut in two chunks: nothing of it may leak
    let reply = vec![chunk("Hello ", None), chunk("world ST", None), chunk("OP and more", None), chunk("", Some("stop"))];
    let (port, fake) = rig(Setup { reply, ..Default::default() }).await;
    let v = parsed(&post_json(port, MSGS, &req(json!({ "stop_sequences": ["END", "STOP"] }))).await.1);
    assert_eq!(v["content"], json!([{ "type": "text", "text": "Hello world " }]), "{v}");
    assert_eq!((v["stop_reason"].as_str(), v["stop_sequence"].as_str()), (Some("stop_sequence"), Some("STOP")), "{v}");
    let ev = events(&post_json(port, MSGS, &req(json!({ "stop_sequences": ["STOP"], "stream": true }))).await.1);
    let said: String = ev.iter().filter(|(n, _)| n == "content_block_delta").map(|(_, d)| d["delta"]["text"].as_str().unwrap()).collect();
    assert_eq!(said, "Hello world ");
    let last = &ev[ev.len() - 2].1;
    assert_eq!(last["delta"], json!({ "stop_reason": "stop_sequence", "stop_sequence": "STOP" }));
    assert_eq!(names(&ev).last(), Some(&"message_stop"));
    // a sequence that never comes: the held-back start of it is released at the end
    let reply = vec![chunk("one ST", None), chunk("", Some("stop"))];
    let (port, _) = rig(Setup { reply, ..Default::default() }).await;
    let v = parsed(&post_json(port, MSGS, &req(json!({ "stop_sequences": ["STOP"] }))).await.1);
    assert_eq!((v["content"][0]["text"].as_str(), v["stop_reason"].as_str()), (Some("one ST"), Some("end_turn")), "{v}");
    let _ = fake;
}

#[tokio::test]
async fn the_length_limit_is_max_tokens() {
    let reply = vec![chunk("cut", None), with_usage(chunk("", Some("length")), 4, 1)];
    let (port, _) = rig(Setup { reply, ..Default::default() }).await;
    let v = parsed(&post_json(port, MSGS, &req(json!({ "max_tokens": 1 }))).await.1);
    assert_eq!((v["stop_reason"].as_str(), v["content"][0]["text"].as_str()), (Some("max_tokens"), Some("cut")));
}

#[tokio::test]
async fn an_empty_answer_still_has_a_text_block() {
    let (port, _) = rig(Setup { reply: vec![chunk("", Some("stop"))], ..Default::default() }).await;
    let v = parsed(&post_json(port, MSGS, &req(json!({}))).await.1);
    assert_eq!(v["content"], json!([{ "type": "text", "text": "" }]));
    let ev = events(&post_json(port, MSGS, &req(json!({ "stream": true }))).await.1);
    assert_eq!(names(&ev), ["message_start", "content_block_start", "ping", "content_block_stop", "message_delta", "message_stop"]);
}

#[tokio::test]
async fn claude_names_mean_the_loaded_model_and_other_unknown_names_are_not_found() {
    let (port, fake) = rig(Setup::default()).await;
    let (status, text) = post_json(port, MSGS, &req(json!({ "model": "claude-sonnet-4-5" }))).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(parsed(&text)["model"], "local-model");
    assert_eq!(post_json(port, MSGS, &req(json!({ "model": "buriti" }))).await.0, 200);
    fake.asked.lock().unwrap().pop();
    assert_eq!(fake.asked.lock().unwrap().len(), 1);
    let (status, text) = post_json(port, MSGS, &req(json!({ "model": "no-such-model.gguf" }))).await;
    let m = assert_anth_error(status, &text, 404, "not_found_error");
    assert!(m.contains("no-such-model"), "{m}");
    assert_eq!(fake.asked.lock().unwrap().len(), 1, "the engine never saw it");
}

#[tokio::test]
async fn an_image_block_reaches_the_engine() {
    let (port, fake) = rig(Setup::default()).await;
    let png = png_bytes(4, 4, png::ColorType::Rgb, png::BitDepth::Eight, &[9; 48]);
    let url = data_url("image/png", &png);
    let b64 = url.split("base64,").nth(1).unwrap();
    let body = req(json!({ "messages": [{ "role": "user", "content": [{ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64 } }, { "type": "text", "text": "what is it?" }] }] }));
    let (status, text) = post_json(port, MSGS, &body).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(fake.asked.lock().unwrap().last().unwrap().images.len(), 1);
}

// ------------------------------------------------------------------------------------------ tools

const CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

fn weather_tool() -> Value {
    json!({ "name": "get_weather", "description": "Weather of a city", "input_schema": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] }, "cache_control": { "type": "ephemeral" } })
}

#[tokio::test]
async fn a_tool_call_becomes_a_tool_use_block_and_the_result_is_understood_next_turn() {
    let (port, fake) = rig(Setup { reply: vec![chunk("Checking.\n", None), chunk(CALL, None), with_usage(chunk("", Some("stop")), 30, 20)], ..Default::default() }).await;
    let body = req(json!({ "tools": [weather_tool()], "messages": [{ "role": "user", "content": "weather in Paris?" }] }));
    let (status, text) = post_json(port, MSGS, &body).await;
    assert_eq!(status, 200, "{text}");
    let v = parsed(&text);
    assert_eq!(v["stop_reason"], "tool_use", "{text}");
    assert_eq!(v["content"][0], json!({ "type": "text", "text": "Checking." }));
    let tu = &v["content"][1];
    assert_eq!((tu["type"].as_str(), tu["name"].as_str()), (Some("tool_use"), Some("get_weather")));
    assert!(tu["id"].as_str().unwrap().starts_with("toolu_"), "{tu}");
    assert_eq!(tu["input"], json!({ "city": "Paris" }), "the arguments are parsed JSON, not text");
    // the tool is shown to the model in the template
    let sys = fake.asked.lock().unwrap()[0].messages[0].content.clone();
    assert!(sys.contains("<tools>") && sys.contains("get_weather") && sys.contains("Weather of a city"), "{sys}");

    // streaming: text block, then a tool_use block whose arguments come as input_json_delta
    let (_, sse) = post_json(port, MSGS, &{
        let mut b = body.clone();
        b["stream"] = json!(true);
        b
    })
    .await;
    let ev = events(&sse);
    assert_eq!(
        shape(&ev),
        ["message_start", "start:text@0", "ping", "text_delta@0", "stop@0", "start:tool_use@1", "json@1", "stop@1", "message_delta", "message_stop"],
        "{sse}"
    );
    let start = ev.iter().find(|e| e.1["content_block"]["type"] == "tool_use").unwrap();
    assert_eq!((start.1["index"].clone(), start.1["content_block"]["input"].clone(), start.1["content_block"]["name"].clone()), (json!(1), json!({}), json!("get_weather")));
    assert!(start.1["content_block"]["id"].as_str().unwrap().starts_with("toolu_"));
    assert_eq!(parsed(&json_of(&ev, 1)), json!({ "city": "Paris" }), "the pieces of partial_json concatenate to the arguments");
    assert_eq!(ev[ev.len() - 2].1["delta"]["stop_reason"], "tool_use");
    assert_eq!(ev[ev.len() - 2].1["usage"], json!({ "input_tokens": 30, "output_tokens": 20 }));

    // next turn: the assistant's tool_use and the user's tool_result come back
    let id = tu["id"].clone();
    let next = req(json!({ "tools": [weather_tool()], "messages": [
        { "role": "user", "content": "weather in Paris?" },
        { "role": "assistant", "content": [{ "type": "text", "text": "Checking." }, { "type": "tool_use", "id": id, "name": "get_weather", "input": { "city": "Paris" } }] },
        { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": id, "content": [{ "type": "text", "text": "20 C, sunny" }] }, { "type": "text", "text": "Thanks." }] },
    ] }));
    let (status, text) = post_json(port, MSGS, &next).await;
    assert_eq!(status, 200, "{text}");
    let asked = fake.asked.lock().unwrap();
    let m = &asked.last().unwrap().messages;
    let roles: Vec<&str> = m.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, ["system", "user", "assistant", "user", "user"], "{m:?}");
    assert!(m[2].content.contains("<tool_call>") && m[2].content.contains("get_weather") && m[2].content.contains("Paris") && m[2].content.contains("Checking."), "{}", m[2].content);
    assert!(m[3].content.contains("<tool_response>") && m[3].content.contains("20 C, sunny"), "{}", m[3].content);
    assert_eq!(m[4].content, "Thanks.");
}

#[tokio::test]
async fn tool_choice_any_and_tool_force_a_call_and_errors_are_marked() {
    let (port, fake) = rig(Setup { reply: vec![chunk(CALL, Some("stop"))], ..Default::default() }).await;
    for choice in [json!({ "type": "any" }), json!({ "type": "tool", "name": "get_weather", "disable_parallel_tool_use": true })] {
        let (status, text) = post_json(port, MSGS, &req(json!({ "tools": [weather_tool()], "tool_choice": choice }))).await;
        assert_eq!(status, 200, "{text}");
        assert_eq!(parsed(&text)["content"][0]["type"], "tool_use");
        assert!(fake.asked.lock().unwrap().last().unwrap().constraint.is_some(), "{choice}");
    }
    // none: the model does not even see the tool
    let (_, text) = post_json(port, MSGS, &req(json!({ "tools": [weather_tool()], "tool_choice": { "type": "none" } }))).await;
    assert_eq!(parsed(&text)["content"][0]["type"], "text", "{text}");
    assert!(!fake.asked.lock().unwrap().last().unwrap().messages[0].content.contains("get_weather"));
    // is_error is told to the model
    let body = req(json!({ "tools": [weather_tool()], "messages": [
        { "role": "user", "content": "x" },
        { "role": "assistant", "content": [{ "type": "tool_use", "id": "toolu_1", "name": "get_weather", "input": {} }] },
        { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": "toolu_1", "content": "city unknown", "is_error": true }] },
    ] }));
    assert_eq!(post_json(port, MSGS, &body).await.0, 200);
    assert!(fake.asked.lock().unwrap().last().unwrap().messages.last().unwrap().content.contains("Error: city unknown"));
}

// ------------------------------------------------------------------------------------------ refusals

#[tokio::test]
async fn bad_or_unsupported_requests_are_refused_by_name_before_the_engine() {
    let (port, fake) = rig(Setup::default()).await;
    let doc = json!({ "type": "document", "source": { "type": "base64", "media_type": "application/pdf", "data": "AAAA" } });
    let cases: Vec<(Value, &str)> = vec![
        (json!({ "max_tokens": 0 }), "max_tokens"),
        (json!({ "max_tokens": "10" }), "max_tokens"),
        (json!({ "max_tokens": -5 }), "max_tokens"),
        (json!({ "max_tokens": null }), "max_tokens"), // null counts as absent, and it is required
        (json!({ "model": null }), "model"),
        (json!({ "messages": [] }), "messages"),
        (json!({ "messages": [{ "role": "system", "content": "x" }] }), "system"),
        (json!({ "messages": [{ "role": "user", "content": "x" }, { "role": "assistant", "content": "I will say" }] }), "prefill"),
        (json!({ "messages": [{ "role": "user", "content": [doc.clone()] }] }), "document"),
        (json!({ "messages": [{ "role": "user", "content": [{ "type": "text", "text": "x", "citations": [{ "type": "char_location" }] }] }] }), "citations"),
        (json!({ "messages": [{ "role": "user", "content": [{ "type": "image", "source": { "type": "url", "url": "http://x/y.png" } }] }] }), "never fetches"),
        (json!({ "messages": [{ "role": "user", "content": [{ "type": "server_tool_use" }] }] }), "server_tool_use"),
        (json!({ "tools": [{ "type": "web_search_20250305", "name": "web_search" }] }), "web_search"),
        (json!({ "tools": [{ "name": "f" }] }), "input_schema"),
        (json!({ "tools": [{ "name": "f", "input_schema": { "type": "object" }, "defer_loading": true }] }), "defer_loading"),
        (json!({ "tool_choice": { "type": "any" } }), "no `tools`"),
        (json!({ "tool_choice": { "type": "sometimes" } }), "tool_choice"),
        (json!({ "mcp_servers": [{ "name": "m" }] }), "mcp_servers"),
        (json!({ "container": "c" }), "container"),
        (json!({ "output_config": { "format": { "type": "json_schema" } } }), "output_config"),
        (json!({ "n": 2 }), "`n`"),
        (json!({ "temperature": 1.5 }), "temperature"),
        (json!({ "top_k": -1 }), "top_k"),
        (json!({ "stream": "yes" }), "stream"),
        (json!({ "stop_sequences": [""] }), "stop_sequences"),
        (json!({ "stop_sequences": "x" }), "stop_sequences"),
        (json!({ "thinking": { "type": "sometimes" } }), "thinking"),
    ];
    for (extra, word) in cases {
        let mut b = req(json!({}));
        for (k, v) in extra.as_object().unwrap() {
            if v.is_null() {
                b.as_object_mut().unwrap().remove(k);
                b[k] = Value::Null;
            } else {
                b[k] = v.clone();
            }
        }
        let (status, text) = post_json(port, MSGS, &b).await;
        let m = assert_anth_error(status, &text, 400, "invalid_request_error");
        assert!(m.contains(word), "{extra}: {m}");
    }
    // a missing max_tokens and not-JSON bodies
    let mut b = req(json!({}));
    b.as_object_mut().unwrap().remove("max_tokens");
    let (status, text) = post_json(port, MSGS, &b).await;
    assert!(assert_anth_error(status, &text, 400, "invalid_request_error").contains("max_tokens"));
    let r = client().post(format!("http://127.0.0.1:{port}{MSGS}")).header("x-api-key", KEY).body("{nope").send().await.unwrap();
    let (status, text) = (r.status().as_u16(), r.text().await.unwrap());
    assert_anth_error(status, &text, 400, "invalid_request_error");
    assert!(fake.asked.lock().unwrap().is_empty(), "nothing reached the engine");
    // accepted without effect
    let b = req(json!({ "metadata": { "user_id": "u" }, "service_tier": "auto", "cache_control": { "type": "ephemeral" }, "context_management": { "edits": [] }, "output_config": { "effort": "high" } }));
    assert_eq!(post_json(port, MSGS, &b).await.0, 200);
}

#[tokio::test]
async fn the_key_and_the_host_are_checked_and_errors_have_the_anthropic_shape() {
    let (port, fake) = rig(Setup::default()).await;
    let url = format!("http://127.0.0.1:{port}{MSGS}");
    let body = req(json!({})).to_string();
    let send = |headers: Vec<(&'static str, String)>| {
        let mut r = client().post(&url).header("Content-Type", "application/json").body(body.clone());
        for (k, v) in headers {
            r = r.header(k, v);
        }
        async move {
            let r = r.send().await.unwrap();
            (r.status().as_u16(), r.text().await.unwrap())
        }
    };
    // no key, a wrong key (in both headers), a key of the right length with one wrong character
    for h in [vec![], vec![("x-api-key", "wrong".to_string())], vec![("Authorization", "Bearer wrong".to_string())], vec![("x-api-key", "testkex".to_string())], vec![("Authorization", "Bearer ".to_string())]] {
        let (status, text) = send(h.clone()).await;
        let m = assert_anth_error(status, &text, 401, "authentication_error");
        assert!(!m.contains(KEY) && !text.contains(KEY), "the key is never in a response");
        assert!(m.contains("x-api-key"), "{m}");
    }
    // both ways of sending the right key work, with or without the anthropic headers
    for h in [vec![("x-api-key", KEY.to_string())], vec![("Authorization", format!("Bearer {KEY}"))], vec![("x-api-key", KEY.to_string()), ("anthropic-version", "2099-01-01".to_string()), ("anthropic-beta", "whatever-2025".to_string())]] {
        let (status, text) = send(h).await;
        assert_eq!(status, 200, "{text}");
    }
    // a Host that is not the loopback of this server (DNS rebinding): refused even with the right key
    let (status, text) = send(vec![("x-api-key", KEY.to_string()), ("Host", "evil.example".to_string())]).await;
    assert!(assert_anth_error(status, &text, 401, "authentication_error").contains("Host"));
    let (status, text) = send(vec![("x-api-key", KEY.to_string()), ("Host", format!("evil.example:{port}"))]).await;
    assert_anth_error(status, &text, 401, "authentication_error");
    assert_eq!(fake.asked.lock().unwrap().len(), 3, "only the three good requests ran");
    // no CORS: a browser preflight gets no allowance
    let r = client().request(reqwest::Method::OPTIONS, &url).header("Origin", "http://evil.example").header("Access-Control-Request-Method", "POST").send().await.unwrap();
    assert!(r.headers().get("access-control-allow-origin").is_none());
    // the OpenAI routes keep their own error shape, unless the client says it speaks Anthropic's
    let r = client().post(format!("http://127.0.0.1:{port}/v1/chat/completions")).body("{}").send().await.unwrap();
    let v = parsed(&r.text().await.unwrap());
    assert!(v["error"]["param"].is_null() && v.get("type").is_none(), "{v}");
    let r = client().get(format!("http://127.0.0.1:{port}/v1/models")).header("anthropic-version", "2023-06-01").send().await.unwrap();
    assert_eq!(parsed(&r.text().await.unwrap())["type"], "error");
}

#[tokio::test]
async fn an_engine_failure_is_an_error_event_or_a_status() {
    let mut e = chunk("[x]", Some("stop"));
    e["buriti_error"] = json!({ "code": "err_ctx_short", "en": "The message is too large for the configured context." });
    let (port, _) = rig(Setup { reply: vec![chunk("part", None), e], ..Default::default() }).await;
    let (status, text) = post_json(port, MSGS, &req(json!({}))).await;
    assert!(assert_anth_error(status, &text, 400, "invalid_request_error").contains("context"));
    let (_, sse) = post_json(port, MSGS, &req(json!({ "stream": true }))).await;
    let ev = events(&sse);
    let (name, last) = ev.last().unwrap();
    assert_eq!((name.as_str(), last["error"]["type"].as_str()), ("error", Some("invalid_request_error")), "{sse}");
    assert!(!sse.contains("message_stop"), "{sse}");
    // the stream just stops
    let (port, _) = rig(Setup { reply: vec![chunk("part", None)], ..Default::default() }).await;
    let ev = events(&post_json(port, MSGS, &req(json!({ "stream": true }))).await.1);
    assert_eq!(ev.last().unwrap().0, "error");
    // no model loaded: the engine is not ready
    let (port, _) = rig(Setup { ready: false, ..Default::default() }).await;
    let (status, text) = post_json(port, MSGS, &req(json!({}))).await;
    assert!(assert_anth_error(status, &text, 503, "api_error").contains("No model"));
}

// ------------------------------------------------------------------------------------------ count_tokens and models

#[tokio::test]
async fn count_tokens_uses_the_prompt_the_model_would_get() {
    let (port, fake) = rig(Setup::default()).await;
    let body = req(json!({ "system": "Sys", "messages": [{ "role": "user", "content": "hello" }, { "role": "assistant", "content": "ok" }, { "role": "user", "content": "more" }] }));
    let mut no_max = body.clone();
    no_max.as_object_mut().unwrap().remove("max_tokens");
    let (status, text) = post_json(port, COUNT, &no_max).await;
    assert_eq!(status, 200, "{text}");
    assert_eq!(parsed(&text), json!({ "input_tokens": 3 + 5 + 2 + 4 }));
    assert!(fake.asked.lock().unwrap().is_empty(), "nothing was generated");
    // with tools the count includes the template's tool block
    let (_, text) = post_json(port, COUNT, &req(json!({ "tools": [weather_tool()] }))).await;
    let with_tools = parsed(&text)["input_tokens"].as_u64().unwrap();
    assert!(with_tools > 300, "the tool block of the template counts: {with_tools}");
    let counted = fake.counted.lock().unwrap();
    assert_eq!(counted[0].0[0], ("system".to_string(), "Sys".to_string()));
    assert!(counted[0].1, "thinking defaults to on");
    drop(counted);
    // thinking disabled reaches the tokenizer
    post_json(port, COUNT, &req(json!({ "thinking": { "type": "disabled" } }))).await;
    assert!(!fake.counted.lock().unwrap().last().unwrap().1);
    // refused: images, stream, bad bodies; and an engine that cannot count
    let img = json!({ "messages": [{ "role": "user", "content": [{ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": "AAAA" } }] }] });
    let (status, text) = post_json(port, COUNT, &req(img)).await;
    assert!(assert_anth_error(status, &text, 400, "invalid_request_error").contains("Image"));
    let (status, text) = post_json(port, COUNT, &req(json!({ "stream": true }))).await;
    assert_anth_error(status, &text, 400, "invalid_request_error");
    let (status, text) = post_json(port, COUNT, &req(json!({ "messages": [] }))).await;
    assert_anth_error(status, &text, 400, "invalid_request_error");
    let (port, _) = rig(Setup { counts: false, ..Default::default() }).await;
    let (status, text) = post_json(port, COUNT, &req(json!({}))).await;
    assert!(assert_anth_error(status, &text, 400, "invalid_request_error").contains("own engine"));
    // no model loaded
    let (port, _) = rig(Setup { ready: false, ..Default::default() }).await;
    let (status, text) = post_json(port, COUNT, &req(json!({}))).await;
    assert!(assert_anth_error(status, &text, 503, "api_error").contains("No model"));
    // the key is needed here too
    let r = client().post(format!("http://127.0.0.1:{port}{COUNT}")).body("{}").send().await.unwrap();
    assert_eq!(r.status().as_u16(), 401);
}

/// m25 (ROADMAP item 11): `message_start.usage.input_tokens` was always 0. It is now the count of `count_tokens` for the same request,
/// made before the stream starts; the output count stays 0 there and the final one stays in `message_delta`.
#[tokio::test]
async fn the_stream_announces_the_prompt_tokens_the_count_route_returns() {
    let (port, fake) = rig(Setup::default()).await;
    let bodies = [
        req(json!({ "stream": true })),
        req(json!({ "stream": true, "system": "Sys", "messages": [{ "role": "user", "content": "hello" }, { "role": "assistant", "content": "ok" }, { "role": "user", "content": "more" }] })),
        req(json!({ "stream": true, "tools": [weather_tool()] })),
        req(json!({ "stream": true, "thinking": { "type": "disabled" } })),
    ];
    for body in bodies {
        let mut count_body = body.clone();
        let o = count_body.as_object_mut().unwrap();
        o.remove("max_tokens");
        o.remove("stream");
        let (status, text) = post_json(port, COUNT, &count_body).await;
        assert_eq!(status, 200, "{text}");
        let counted = parsed(&text)["input_tokens"].as_u64().unwrap();
        assert!(counted > 0);
        let (status, sse) = post_json(port, MSGS, &body).await;
        assert_eq!(status, 200, "{sse}");
        let ev = events(&sse);
        let usage = &ev[0].1["message"]["usage"];
        assert_eq!(usage["input_tokens"].as_u64(), Some(counted), "message_start must agree with count_tokens: {sse}");
        assert_eq!(usage["output_tokens"], 0, "the output count is not known at the start");
        // the engine's own final count (the fake reports 7 and 2) stays in message_delta
        assert_eq!(ev[ev.len() - 2].1["usage"], json!({ "input_tokens": 7, "output_tokens": 2 }));
    }
    assert_eq!(fake.asked.lock().unwrap().len(), 4, "counting never generates: one chat per streamed request");
    // a non-streamed answer has no message_start: its usage is the engine's, and nothing is counted for it
    let before = fake.counted.lock().unwrap().len();
    let (_, text) = post_json(port, MSGS, &req(json!({}))).await;
    assert_eq!(parsed(&text)["usage"], json!({ "input_tokens": 7, "output_tokens": 2 }));
    assert_eq!(fake.counted.lock().unwrap().len(), before);
}

#[tokio::test]
async fn the_announced_prompt_count_is_zero_when_the_engine_cannot_count_or_an_image_is_sent() {
    // llama.cpp cannot count: the stream still works and `message_start` keeps 0
    let (port, _) = rig(Setup { counts: false, ..Default::default() }).await;
    let (status, sse) = post_json(port, MSGS, &req(json!({ "stream": true }))).await;
    assert_eq!(status, 200, "{sse}");
    assert_eq!(events(&sse)[0].1["message"]["usage"], json!({ "input_tokens": 0, "output_tokens": 0 }));
    // an image cannot be counted (count_tokens refuses it too)
    let (port, _) = rig(Setup::default()).await;
    let png = png_bytes(4, 4, png::ColorType::Rgb, png::BitDepth::Eight, &[9; 48]);
    let url = data_url("image/png", &png);
    let b64 = url.split("base64,").nth(1).unwrap();
    let body = req(json!({ "stream": true, "messages": [{ "role": "user", "content": [{ "type": "image", "source": { "type": "base64", "media_type": "image/png", "data": b64 } }] }] }));
    let (status, sse) = post_json(port, MSGS, &body).await;
    assert_eq!(status, 200, "{sse}");
    assert_eq!(events(&sse)[0].1["message"]["usage"]["input_tokens"], 0);
}

#[tokio::test]
async fn models_keep_the_openai_shape_and_take_the_anthropic_one_on_request() {
    let (port, _) = rig(Setup::default()).await;
    let get = |anth: bool| {
        let mut r = client().get(format!("http://127.0.0.1:{port}/v1/models")).header("x-api-key", KEY);
        if anth {
            r = r.header("anthropic-version", "2023-06-01");
        }
        async move { parsed(&r.send().await.unwrap().text().await.unwrap()) }
    };
    let v = get(false).await;
    assert_eq!((v["object"].as_str(), v["data"][0]["id"].as_str(), v["data"][0]["object"].as_str()), (Some("list"), Some("local-model"), Some("model")), "{v}");
    let v = get(true).await;
    assert_eq!(v["data"][0], json!({ "type": "model", "id": "local-model", "display_name": "local-model", "created_at": "1970-01-01T00:00:00Z" }), "{v}");
    assert_eq!((v["has_more"].clone(), v["first_id"].as_str(), v["last_id"].as_str()), (json!(false), Some("local-model"), Some("local-model")));
    assert!(v.get("object").is_none());
}

// ------------------------------------------------------------------------------------------ unit tests

#[test]
fn convert_maps_the_request_to_a_chat_body() {
    let raw = r#"{"model":"m","max_tokens":9,"system":"S","top_k":5,"thinking":{"type":"disabled"},"tool_choice":{"type":"tool","name":"w"},
        "tools":[{"name":"w","description":"d","input_schema":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"string"}}}}],
        "messages":[{"role":"user","content":[{"type":"text","text":"a"},{"type":"text","text":"b"}]}]}"#;
    let c = convert(&serde_json::from_str(raw).unwrap(), raw, false).unwrap();
    assert_eq!(c.chat["messages"], json!([{ "role": "system", "content": "S" }, { "role": "user", "content": "a\n\nb" }]));
    assert_eq!((c.chat["max_tokens"].clone(), c.chat["top_k"].clone(), c.chat["enable_thinking"].clone()), (json!(9), json!(5), json!(false)));
    assert_eq!(c.chat["tool_choice"], json!({ "type": "function", "function": { "name": "w" } }));
    assert_eq!(c.chat["tools"][0], json!({ "type": "function", "function": { "name": "w", "description": "d", "parameters": { "type": "object", "properties": { "zeta": { "type": "string" }, "alpha": { "type": "string" } } } } }));
    // the schema keeps the client's key order for the template
    assert!(c.raw.contains(r#""properties":{"zeta":{"type":"string"},"alpha":{"type":"string"}}"#) && c.raw.contains(r#""parameters""#) && !c.raw.contains("input_schema"), "{}", c.raw);
    assert!(!c.thinking && !c.stream);
}

#[test]
fn stop_scan_never_leaks_a_sequence_and_picks_the_earliest() {
    let mut s = StopScan { stops: vec!["</a>".into(), "b".into()], hold: String::new() };
    let mut out = String::new();
    let mut hit = None;
    for t in ["x</", "a>", "y"] {
        let (o, h) = s.feed(t);
        out.push_str(&o);
        hit = hit.or(h);
        if hit.is_some() {
            break;
        }
    }
    assert_eq!((out.as_str(), hit.as_deref()), ("x", Some("</a>")));
    let mut s = StopScan { stops: vec!["abc".into(), "bc".into()], hold: String::new() };
    assert_eq!(s.feed("zabcd"), ("z".to_string(), Some("abc".to_string())), "the earliest start wins, then the longest");
    // multibyte text around a held-back prefix
    let mut s = StopScan { stops: vec!["éé!".into()], hold: String::new() };
    assert_eq!(s.feed("ã é"), ("ã ".to_string(), None));
    assert_eq!(s.flush(), "é");
}

#[test]
fn the_assembler_orders_blocks_and_counts_chunks_when_the_engine_sent_no_usage() {
    let mut a = Assembler::new("m".into(), false, vec!["STOP".into()], None);
    let mut ev = a.start();
    for c in [chunk("a", None), chunk("b ST", None), chunk("OP c", None)] {
        ev.extend(a.feed(&c));
    }
    assert!(a.early, "the stop sequence ends the answer without reading the rest");
    ev.extend(a.end());
    let kinds: Vec<&str> = ev.iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["message_start", "content_block_start", "ping", "content_block_delta", "content_block_delta", "content_block_stop", "message_delta", "message_stop"]);
    assert_eq!(a.message()["usage"], json!({ "input_tokens": 0, "output_tokens": 3 }), "no count from the engine: the chunks seen");
    assert_eq!(a.message()["content"][0]["text"], "ab ");
}

// ------------------------------------------------------------------------------------------ ping while the prompt is read (a21)

/// The timer is an argument: a finished timer over a silent stream is a ping, a ready item beats a finished timer, the end of the
/// stream is passed on. No real time passes.
#[tokio::test]
async fn next_or_ping_answers_ping_only_for_a_silent_stream() {
    let mut silent = stream::pending::<u8>();
    let got = tokio::time::timeout(std::time::Duration::from_secs(5), next_or_ping(&mut silent, std::future::ready(()))).await.expect("a silent stream must not hang the timer");
    assert_eq!(got, Tick::Ping);
    let mut busy = stream::iter([1u8, 2]);
    assert_eq!(next_or_ping(&mut busy, std::future::ready(())).await, Tick::Item(Some(1)), "a ready item wins over a finished timer");
    assert_eq!(next_or_ping(&mut busy, std::future::pending()).await, Tick::Item(Some(2)));
    assert_eq!(next_or_ping(&mut busy, std::future::pending()).await, Tick::Item(None), "the end of the stream is not a ping");
}

/// A prompt that takes long to read: pings keep coming between message_start and the first block; they stop with the message.
#[tokio::test]
async fn pings_come_while_the_prompt_is_still_being_read() {
    let (port, _) = rig(Setup { delay_ms: 600, ..Default::default() }).await;
    let ev = events(&post_json(port, MSGS, &req(json!({ "stream": true }))).await.1);
    let kinds: Vec<&str> = ev.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(kinds[0], "message_start");
    let first_block = kinds.iter().position(|k| *k == "content_block_start").expect("the answer arrives");
    let early = kinds[..first_block].iter().filter(|k| **k == "ping").count();
    assert!(early >= 3, "600 ms of silence at one ping per 40 ms: {kinds:?}");
    assert_eq!(*kinds.last().unwrap(), "message_stop");
    assert_eq!(kinds.iter().filter(|k| **k == "message_stop").count(), 1);
    // a fast engine gets no extra pings: the one at the first block only
    let (port, _) = rig(Setup::default()).await;
    let ev = events(&post_json(port, MSGS, &req(json!({ "stream": true }))).await.1);
    assert_eq!(ev.iter().filter(|e| e.0 == "ping").count(), 1);
}

// ------------------------------------------------------------------------------------------ a real model

/// The smallest own-engine model, for real: BURITI_TEST_MODEL=<gguf> cargo test --bin buriti real_model_messages -- --ignored --nocapture
#[tokio::test]
#[ignore]
async fn real_model_messages() {
    let path = std::env::var("BURITI_TEST_MODEL").unwrap_or_else(|_| "buriti-data/models/qwen2.5-0.5b-instruct-q4_0.gguf".into());
    if !std::path::Path::new(&path).exists() {
        eprintln!("model missing, skipping: {path}");
        return;
    }
    let engine = Arc::new(crate::native::NativeEngine::new(Paths::from_env()));
    let s = Settings { model_path: path.clone(), engine_kind: "native".into(), processor: "cpu".into(), ctx_size: 2048, ..Default::default() };
    engine.start(&s).await.expect("start");
    let t0 = std::time::Instant::now();
    while engine.status().await.state != "ready" {
        assert!(t0.elapsed().as_secs() < 300, "the model did not load");
        tokio::time::sleep(std::time::Duration::from_millis(500)).await;
    }
    let port = rig_with(engine, s).await;
    let name = std::path::Path::new(&path).file_name().unwrap().to_string_lossy().to_string();
    // text, not streamed
    let body = req(json!({ "model": name, "max_tokens": 24, "temperature": 0, "messages": [{ "role": "user", "content": "Say hello in one short sentence." }] }));
    let t = std::time::Instant::now();
    let (status, text) = post_json(port, MSGS, &body).await;
    assert_eq!(status, 200, "{text}");
    let v = parsed(&text);
    println!("text: {} | {:?} | {} ms", v["content"][0]["text"], v["usage"], t.elapsed().as_millis());
    assert!(!v["content"][0]["text"].as_str().unwrap().trim().is_empty());
    assert!(["end_turn", "max_tokens"].contains(&v["stop_reason"].as_str().unwrap()));
    let (pt, ot) = (v["usage"]["input_tokens"].as_u64().unwrap(), v["usage"]["output_tokens"].as_u64().unwrap());
    assert!(pt > 0 && ot > 0);
    // count_tokens agrees with the prompt tokens the engine reported for the same request
    let mut count_body = body.clone();
    count_body.as_object_mut().unwrap().remove("max_tokens");
    let (status, text) = post_json(port, COUNT, &count_body).await;
    assert_eq!(status, 200, "{text}");
    println!("count_tokens: {text} (usage input_tokens {pt})");
    assert_eq!(parsed(&text)["input_tokens"].as_u64().unwrap(), pt);
    // streamed
    let mut sbody = body.clone();
    sbody["stream"] = json!(true);
    let (status, sse) = post_json(port, MSGS, &sbody).await;
    assert_eq!(status, 200, "{sse}");
    let ev = events(&sse);
    assert_eq!(names(&ev).first(), Some(&"message_start"));
    assert_eq!(names(&ev).last(), Some(&"message_stop"));
    assert_eq!(ev[ev.len() - 2].1["usage"]["input_tokens"], pt);
    // a stop sequence on real text
    let (_, text) = post_json(port, MSGS, &req(json!({ "model": name, "max_tokens": 40, "temperature": 0, "stop_sequences": ["\n"], "messages": [{ "role": "user", "content": "Count from 1 to 5, one number per line." }] }))).await;
    let v = parsed(&text);
    println!("stop: {} | {} | {}", v["content"][0]["text"], v["stop_reason"], v["stop_sequence"]);
    assert_eq!((v["stop_reason"].as_str(), v["stop_sequence"].as_str()), (Some("stop_sequence"), Some("\n")), "{v}");
    // a forced tool call, and its result in the next turn
    let tool = json!({ "name": "get_weather", "description": "Get the current weather in a city", "input_schema": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } });
    let (status, text) = post_json(
        port,
        MSGS,
        &req(json!({ "model": name, "max_tokens": 120, "temperature": 0, "tools": [tool], "tool_choice": { "type": "tool", "name": "get_weather" }, "messages": [{ "role": "user", "content": "What is the weather in Paris?" }] })),
    )
    .await;
    assert_eq!(status, 200, "{text}");
    let v = parsed(&text);
    println!("tool: {}", v["content"]);
    let tu = v["content"].as_array().unwrap().iter().find(|b| b["type"] == "tool_use").unwrap_or_else(|| panic!("no tool_use in {v}"));
    assert_eq!(tu["name"], "get_weather");
    assert!(tu["input"]["city"].as_str().is_some(), "{tu}");
    assert_eq!(v["stop_reason"], "tool_use");
    let next = req(json!({ "model": name, "max_tokens": 60, "temperature": 0, "tools": [tool], "messages": [
        { "role": "user", "content": "What is the weather in Paris?" },
        { "role": "assistant", "content": [{ "type": "tool_use", "id": tu["id"], "name": "get_weather", "input": tu["input"] }] },
        { "role": "user", "content": [{ "type": "tool_result", "tool_use_id": tu["id"], "content": "18 C and cloudy" }] },
    ] }));
    let (status, text) = post_json(port, MSGS, &next).await;
    assert_eq!(status, 200, "{text}");
    println!("after the tool result: {}", parsed(&text)["content"]);
}

// ------------------------------------------------------------------------------------------ tool calls in pieces (a24, ROADMAP 15)

const CALL_LIMA: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Lima\"}}\n</tool_call>";

fn tool_offer() -> Option<Tool> {
    Some((tools::ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None }, vec!["get_weather".to_string()], tools::ToolChoice::Auto))
}

/// Feeds the chunks to an assembler (pieces on or off) and returns the events of the whole stream.
fn run_assembler(pieces: bool, chunks: &[Value]) -> (Assembler, Vec<Value>) {
    let mut a = Assembler::new("m".into(), false, vec![], tool_offer());
    if pieces {
        a.stream_tool_fragments();
    }
    let mut ev = a.start();
    for c in chunks {
        ev.extend(a.feed(c));
    }
    ev.extend(a.end());
    (a, ev)
}

fn as_pairs(ev: &[Value]) -> Vec<(String, Value)> {
    ev.iter().map(|e| (e["type"].as_str().unwrap().to_string(), e.clone())).collect()
}

/// A text block, a call, a second call, then text after them: every block has its own index, the blocks close in order, the pieces of
/// each call concatenate to its arguments, and the text after the calls is not lost.
#[tokio::test]
async fn streamed_calls_keep_the_block_indexes_and_the_text_around_them() {
    let reply = vec![chunk("Look.\n", None), chunk(CALL, None), chunk("\n", None), chunk(CALL_LIMA, None), chunk("\nDone.", None), with_usage(chunk("", Some("stop")), 30, 20)];
    let (port, _) = rig(Setup { reply, ..Default::default() }).await;
    let body = req(json!({ "stream": true, "tools": [weather_tool()] }));
    let (status, sse) = post_json(port, MSGS, &body).await;
    assert_eq!(status, 200, "{sse}");
    let ev = events(&sse);
    assert_eq!(
        shape(&ev),
        [
            "message_start", "start:text@0", "ping", "text_delta@0", "stop@0", "start:tool_use@1", "json@1", "stop@1", "start:tool_use@2", "json@2", "stop@2", "start:text@3", "text_delta@3", "stop@3",
            "message_delta", "message_stop"
        ],
        "{sse}"
    );
    assert_eq!(parsed(&json_of(&ev, 1)), json!({ "city": "Paris" }));
    assert_eq!(parsed(&json_of(&ev, 2)), json!({ "city": "Lima" }));
    let ids: Vec<&str> = ev.iter().filter(|e| e.1["content_block"]["type"] == "tool_use").map(|e| e.1["content_block"]["id"].as_str().unwrap()).collect();
    assert_eq!(ids.len(), 2);
    assert_ne!(ids[0], ids[1]);
    let after: String = ev.iter().filter(|e| e.1["delta"]["type"] == "text_delta" && e.1["index"] == 3).map(|e| e.1["delta"]["text"].as_str().unwrap()).collect();
    assert!(after.contains("Done."), "the text after the calls is kept: {after:?}");
    assert_eq!(ev[ev.len() - 2].1["delta"]["stop_reason"], "tool_use");
    // the not streamed answer says the same thing as the pieces
    let mut plain = body.clone();
    plain["stream"] = json!(false);
    let (_, text) = post_json(port, MSGS, &plain).await;
    let v = parsed(&text);
    assert_eq!(v["content"][1]["input"], parsed(&json_of(&ev, 1)));
    assert_eq!(v["content"][2]["input"], parsed(&json_of(&ev, 2)));
    // the answer that is not streamed keeps the text in one block before the calls (the calls are read when the answer is complete), so the
    // text after the calls is in a text block, not at index 3
    let all_text: String = v["content"].as_array().unwrap().iter().filter(|b| b["type"] == "text").map(|b| b["text"].as_str().unwrap_or("")).collect();
    assert!(all_text.contains("Done."), "{v}");
}

/// An answer that is only a call: the first block is the tool_use block, and the ping still goes out once with it.
#[tokio::test]
async fn a_call_without_text_starts_at_index_zero_with_one_ping() {
    let (port, _) = rig(Setup { reply: vec![chunk(CALL, None), with_usage(chunk("", Some("stop")), 5, 9)], ..Default::default() }).await;
    let (_, sse) = post_json(port, MSGS, &req(json!({ "stream": true, "tools": [weather_tool()] }))).await;
    let ev = events(&sse);
    assert_eq!(shape(&ev), ["message_start", "start:tool_use@0", "ping", "json@0", "stop@0", "message_delta", "message_stop"], "{sse}");
    assert_eq!(parsed(&json_of(&ev, 0)), json!({ "city": "Paris" }));
}

/// A call split over many engine chunks (a few characters each) still arrives as pieces that concatenate to the arguments, in more than one piece.
#[test]
fn a_call_written_in_small_chunks_comes_in_several_pieces_that_concatenate() {
    let text = format!("Hi.\n{CALL}");
    let chunks: Vec<Value> = text.chars().collect::<Vec<_>>().chunks(3).map(|c| chunk(&c.iter().collect::<String>(), None)).chain([with_usage(chunk("", Some("stop")), 4, 6)]).collect();
    let (a, ev) = run_assembler(true, &chunks);
    let pairs = as_pairs(&ev);
    assert!(count_json_pieces(&pairs) >= 2, "the call is not in one piece: {}", count_json_pieces(&pairs));
    assert_eq!(shape(&pairs), ["message_start", "start:text@0", "ping", "text_delta@0", "stop@0", "start:tool_use@1", "json@1", "stop@1", "message_delta", "message_stop"]);
    assert_eq!(parsed(&json_of(&pairs, 1)), json!({ "city": "Paris" }));
    assert_eq!(a.message()["content"][1]["input"], json!({ "city": "Paris" }), "the finished message has the parsed arguments");
}

/// The formats that are not streamed (here: the pieces are off, as for the XML family) still send the whole call in ONE delta.
#[test]
fn a_call_that_is_not_streamed_goes_whole_in_one_delta() {
    let chunks = [chunk("Checking.\n", None), chunk(CALL, None), with_usage(chunk("", Some("stop")), 3, 3)];
    let (a, ev) = run_assembler(false, &chunks);
    let pairs = as_pairs(&ev);
    assert_eq!(shape(&pairs), ["message_start", "start:text@0", "ping", "text_delta@0", "stop@0", "start:tool_use@1", "json@1", "stop@1", "message_delta", "message_stop"]);
    assert_eq!(count_json_pieces(&pairs), 1, "one delta with the whole call");
    assert_eq!(parsed(&json_of(&pairs, 1)), json!({ "city": "Paris" }));
    assert_eq!(a.message()["stop_reason"], "tool_use");
    assert_eq!(a.message()["content"][1]["input"], json!({ "city": "Paris" }));
}

/// The stream is cut in the middle of a call (the engine stops, or the client leaves and the engine stream ends): the answer ends with an
/// error event, never with a message_stop that would present the half call as finished; and nothing more is read after an error chunk.
#[test]
fn a_cut_call_ends_with_an_error_event_and_not_with_a_finished_message() {
    let half = format!("Go.\n{}", &CALL[..CALL.len() - 25]);
    let (a, ev) = run_assembler(true, &[chunk(&half, None)]);
    let pairs = as_pairs(&ev);
    let kinds: Vec<&str> = pairs.iter().map(|e| e.0.as_str()).collect();
    assert_eq!(kinds.last(), Some(&"error"), "{kinds:?}");
    assert!(!kinds.contains(&"message_stop") && !kinds.contains(&"message_delta"), "{kinds:?}");
    assert!(kinds.contains(&"content_block_start"), "the call had started");
    assert!(a.error.is_some());
    // an error chunk of the engine in the middle of a call
    let mut a = Assembler::new("m".into(), false, vec![], tool_offer());
    a.stream_tool_fragments();
    let mut ev = a.start();
    ev.extend(a.feed(&chunk(&half, None)));
    ev.extend(a.feed(&json!({ "error": { "message": "engine failed" } })));
    let after = a.feed(&chunk("more", None));
    assert!(after.is_empty(), "nothing is read after an error");
    ev.extend(a.end());
    let last = ev.last().unwrap();
    assert_eq!((last["type"].as_str(), last["error"]["message"].as_str()), (Some("error"), Some("engine failed")));
}

#[tokio::test]
async fn a_cut_call_over_http_ends_with_an_error_event() {
    let half = format!("Go.\n{}", &CALL[..CALL.len() - 25]);
    let (port, _) = rig(Setup { reply: vec![chunk(&half, None)], ..Default::default() }).await;
    let (_, sse) = post_json(port, MSGS, &req(json!({ "stream": true, "tools": [weather_tool()] }))).await;
    let ev = events(&sse);
    assert_eq!(names(&ev).last(), Some(&"error"), "{sse}");
    assert!(!names(&ev).contains(&"message_stop"), "{sse}");
}

// ------------------------------------------------------------------------------------------ progress pings while a call is held (A27, ROADMAP 15)

const XML_PIECES: [&str; 6] = ["Look.\n", "<tool_call>\n<function=get_weather>\n", "<parameter=city>\n", "Par", "is\n</parameter>\n", "</function>\n</tool_call>"];

fn xml_offer() -> Option<Tool> {
    let body = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": [{ "type": "function", "function": { "name": "get_weather",
        "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } } }] });
    let p = tools::plan(&body, body.to_string().as_bytes(), &tools::ToolSupport::Yes(tools::ToolFormat::QwenXml { next: true, schemas: vec![] })).unwrap();
    Some((p.fmt, p.offered, tools::ToolChoice::Auto))
}

/// Planted bugs `BURITI_PLANT_A27_PING=1` and `6`.
#[test]
fn a_held_xml_call_sends_pings_and_no_piece_of_the_call() {
    let run = |every: Option<std::time::Duration>| {
        let mut a = Assembler::new("m".into(), false, vec![], xml_offer());
        a.stream_tool_fragments();
        if let Some(d) = every {
            a.ping_every(d);
        }
        let mut held = Vec::new();
        for p in XML_PIECES {
            held.extend(a.feed(&chunk(p, None)));
        }
        let mut done = a.feed(&chunk("", Some("stop")));
        done.extend(a.end());
        (held, done)
    };
    let (held, done) = run(Some(std::time::Duration::ZERO));
    let after_text = held.iter().rposition(|e| e["type"] == "content_block_delta").unwrap();
    let silent: Vec<&str> = held[after_text + 1..].iter().map(|e| e["type"].as_str().unwrap()).collect();
    assert_eq!(silent, ["ping"; 5], "one ping per silent event and nothing else: {held:?}");
    assert!(!held.iter().any(|e| e["content_block"]["type"] == "tool_use"));
    let args: Vec<&str> = done.iter().filter_map(|e| e["delta"]["partial_json"].as_str()).collect();
    assert_eq!(args, ["{\"city\":\"Paris\"}"]);
    assert!(!done.iter().any(|e| e["type"] == "ping"), "nothing after the finish: {done:?}");
    // the real interval: only the one ping that follows the first block
    let (held, _) = run(None);
    assert_eq!(held.iter().filter(|e| e["type"] == "ping").count(), 1, "{held:?}");
}
