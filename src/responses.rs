//! `POST /v1/responses` (D103): a subset of the OpenAI Responses API on top of `/v1/chat/completions`.
//!
//! The request is turned into an equivalent chat completions body and goes through the same checks and engine call
//! (`openai::start_chat`), so tools, forced `tool_choice`, `text.format` (JSON Schema) and images behave the same. The
//! answer is assembled into a response object or into the streaming events, from one code path.
//!
//! Stateless: nothing is stored, so `store: true`, `previous_response_id` and `conversation` are refused (and the object
//! always says `"store": false`). Anything not listed in `convert` is refused rather than ignored; the few fields accepted
//! without effect are identifiers (`user`, `safety_identifier`, `prompt_cache_key`) and values that ask for what happens
//! anyway.
//!
//! Shapes and event names follow OpenAI's API reference (read on 2026-11-30).

use axum::{
    body::Bytes,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use futures_util::{stream, StreamExt};
use serde_json::{json, Map, Value};

use crate::{
    engine::sse_events,
    openai::{self, oai_err, ChatRun},
    server::Shared,
    tools::{self, incr::plant26, J},
};

/// What the response object repeats from the request.
#[derive(Clone, Debug)]
pub struct Echo {
    pub instructions: Value,
    pub max_output_tokens: Value,
    pub temperature: Value,
    pub top_p: Value,
    pub parallel_tool_calls: bool,
    pub tool_choice: Value,
    pub tools: Value,
    pub text: Value,
    pub metadata: Value,
}

#[derive(Debug)]
pub struct Converted {
    /// the equivalent chat completions body
    pub chat: Value,
    /// the same `tools`, as text with the client's key order (the model template writes them in that order)
    pub raw: String,
    pub stream: bool,
    pub echo: Echo,
}

fn text_of(v: &Value, what: &str) -> Result<String, String> {
    v.as_str().map(str::to_string).ok_or_else(|| format!("`{what}` must be a string."))
}

/// The `content` of a message item, as chat completions content.
fn content(role: &str, c: &Value) -> Result<Value, String> {
    let parts = match c {
        Value::String(s) => return Ok(Value::String(s.clone())),
        Value::Array(p) => p,
        _ => return Err("A message `content` must be a string or a list of parts.".into()),
    };
    let mut out = Vec::new();
    for p in parts {
        match p.get("type").and_then(Value::as_str) {
            Some("input_text" | "output_text") => out.push(json!({ "type": "text", "text": text_of(p.get("text").unwrap_or(&Value::Null), "text")? })),
            Some("input_image") if role == "user" => {
                if p.get("file_id").is_some_and(|v| !v.is_null()) {
                    return Err("`input_image.file_id` could not be read here; send `image_url` with a data URL.".into());
                }
                let url = text_of(p.get("image_url").unwrap_or(&Value::Null), "input_image.image_url")?;
                let mut iu = json!({ "url": url });
                if let Some(d) = p.get("detail").filter(|d| !d.is_null()) {
                    iu["detail"] = d.clone();
                }
                out.push(json!({ "type": "image_url", "image_url": iu }));
            }
            // a sound file cited by its id (`v1_files.rs`) arrives in this shape
            Some("input_audio") if role == "user" => out.push(json!({ "type": "input_audio", "input_audio": p.get("input_audio").cloned().unwrap_or(Value::Null) })),
            other => return Err(format!("Content part `{}` is not supported here (input_text, output_text and, in user messages, input_image, input_audio and input_file).", other.unwrap_or("without a type"))),
        }
    }
    Ok(Value::Array(out))
}

/// `input` as chat messages.
fn messages(input: &Value) -> Result<Vec<Value>, String> {
    let items = match input {
        Value::String(s) => return Ok(vec![json!({ "role": "user", "content": s })]),
        Value::Array(a) if !a.is_empty() => a,
        _ => return Err("`input` must be a string or a non-empty list of items.".into()),
    };
    let mut out: Vec<Value> = Vec::new();
    let mut calls: Vec<String> = Vec::new();
    for it in items {
        let kind = it.get("type").and_then(Value::as_str).unwrap_or(if it.get("role").is_some() { "message" } else { "" });
        match kind {
            "message" => {
                let role = match it.get("role").and_then(Value::as_str) {
                    Some("system" | "developer") => "system",
                    Some("user") => "user",
                    Some("assistant") => "assistant",
                    other => return Err(format!("Message role `{}` is not supported.", other.unwrap_or("(none)"))),
                };
                out.push(json!({ "role": role, "content": content(role, it.get("content").unwrap_or(&Value::Null))? }));
            }
            "function_call" => {
                let get = |k: &str| text_of(it.get(k).unwrap_or(&Value::Null), &format!("function_call.{k}"));
                let (id, name, args) = (get("call_id")?, get("name")?, get("arguments")?);
                calls.push(id.clone());
                let call = json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args } });
                // consecutive calls (and the text before them) are one assistant turn
                match out.last_mut().filter(|m| m["role"] == "assistant") {
                    Some(m) => match m.get_mut("tool_calls").and_then(Value::as_array_mut) {
                        Some(list) => list.push(call),
                        None => m["tool_calls"] = json!([call]),
                    },
                    None => out.push(json!({ "role": "assistant", "content": null, "tool_calls": [call] })),
                }
            }
            "function_call_output" => {
                let id = text_of(it.get("call_id").unwrap_or(&Value::Null), "function_call_output.call_id")?;
                if !calls.contains(&id) {
                    return Err(format!("`function_call_output` refers to `{id}`, but no `function_call` with that call_id comes before it. This server stores nothing: send the call back in `input`."));
                }
                let output = text_of(it.get("output").unwrap_or(&Value::Null), "function_call_output.output")?;
                out.push(json!({ "role": "tool", "tool_call_id": id, "content": output }));
            }
            other => return Err(format!("Input item `{}` is not supported (message, function_call and function_call_output).", if other.is_empty() { "without a type" } else { other })),
        }
    }
    Ok(out)
}

/// Joins `instructions` with a leading system message, so the model gets one system turn.
fn with_instructions(mut msgs: Vec<Value>, instructions: &str) -> Vec<Value> {
    if let Some(m) = msgs.first_mut().filter(|m| m["role"] == "system") {
        let own = openai::content_text(&m["content"]).unwrap_or_default();
        m["content"] = json!(format!("{instructions}\n\n{own}"));
    } else {
        msgs.insert(0, json!({ "role": "system", "content": instructions }));
    }
    msgs
}

fn tools_of(v: &Value, ordered: Option<&J>) -> Result<(Vec<Value>, Vec<J>), String> {
    let list = v.as_array().ok_or("`tools` must be a list.")?;
    let empty = Vec::new();
    let ordered = match ordered {
        Some(J::Arr(a)) => a,
        _ => &empty,
    };
    let (mut chat, mut raw) = (Vec::new(), Vec::new());
    for (i, t) in list.iter().enumerate() {
        let kind = t.get("type").and_then(Value::as_str).unwrap_or("(none)");
        if kind != "function" {
            return Err(format!("tools[{i}]: only `function` tools are supported, not `{kind}` (there are no built-in tools here)."));
        }
        let o = t.as_object().ok_or("`tools` items must be objects.")?;
        if let Some(k) = o.iter().find(|(k, v)| !v.is_null() && !matches!(k.as_str(), "type" | "name" | "description" | "parameters" | "strict")).map(|(k, _)| k) {
            return Err(format!("tools[{i}].{k} is not supported."));
        }
        let mut f = Map::new();
        for k in ["name", "description", "parameters"] {
            if let Some(x) = o.get(k).filter(|x| !x.is_null()) {
                f.insert(k.to_string(), x.clone());
            }
        }
        chat.push(json!({ "type": "function", "function": f }));
        let members = match ordered.get(i) {
            Some(J::Obj(m)) => m.iter().filter(|(k, v)| matches!(k.as_str(), "name" | "description" | "parameters") && *v != J::Null).cloned().collect(),
            _ => Vec::new(),
        };
        raw.push(J::Obj(vec![("type".into(), J::Str("function".into())), ("function".into(), J::Obj(members))]));
    }
    Ok((chat, raw))
}

/// Checks a Responses request and turns it into a chat completions body.
pub fn convert(body: &Value, raw: &str) -> Result<Converted, String> {
    let obj = body.as_object().ok_or("The body must be a JSON object.")?;
    let ordered = J::parse(raw).map_err(|e| format!("Invalid JSON: {e}"))?;
    let get = |k: &str| obj.get(k).filter(|v| !v.is_null());
    for (k, v) in obj.iter().filter(|(_, v)| !v.is_null()) {
        let ok = match k.as_str() {
            "model" | "input" | "instructions" | "max_output_tokens" | "temperature" | "top_p" | "stream" | "tools" | "tool_choice" | "parallel_tool_calls" | "text" | "metadata" => true,
            // Buriti extension (not in the OpenAI API; a client sends it through its `extra_body`): how long the model stays loaded
            "keep_alive" => true,
            // a70: the LoRA adapters of this request (`lora_pick.rs`)
            "lora" | "adapter" => true,
            // A21: `reasoning: {"effort": "low"|"medium"|"high"}` (gpt-oss reads it, the other models ignore it); `summary` and the rest stay refused
            "reasoning" => v.as_object().is_some_and(|o| o.iter().all(|(k, x)| x.is_null() || k == "effort")),
            // identifiers: no effect on the answer
            "user" | "safety_identifier" | "prompt_cache_key" => true,
            // values that ask for what happens anyway
            "store" | "background" => v == &Value::Bool(false),
            "include" => v.as_array().is_some_and(Vec::is_empty),
            "truncation" => v == "disabled",
            "service_tier" => v == "auto" || v == "default",
            "stream_options" => v.as_object().is_some_and(|o| o.iter().all(|(k, v)| k == "include_obfuscation" && v == &Value::Bool(false))),
            _ => false,
        };
        if !ok {
            let name: String = k.chars().take(40).collect();
            return Err(match k.as_str() {
                "store" => "`store: true` is not supported: this server stores no responses (use `store: false` or leave it out).".into(),
                "previous_response_id" | "conversation" => format!("`{name}` is not supported: this server stores nothing, send the whole conversation in `input`."),
                _ => format!("`{name}` (or this value of it) is not supported by this server's /v1/responses."),
            });
        }
    }
    let input = get("input").ok_or("`input` is required.")?;
    let mut msgs = messages(input)?;
    let instructions = get("instructions").map(|v| text_of(v, "instructions")).transpose()?;
    if let Some(i) = instructions.as_deref().filter(|i| !i.is_empty()) {
        msgs = with_instructions(msgs, i);
    }
    let mut chat = json!({ "messages": msgs });
    if let Some(m) = get("model") {
        chat["model"] = m.clone();
    }
    if let Some(n) = get("max_output_tokens") {
        n.as_u64().filter(|n| *n >= 1).ok_or("`max_output_tokens` must be a positive integer.")?;
        chat["max_tokens"] = n.clone();
    }
    for (k, max) in [("temperature", 2.0), ("top_p", 1.0)] {
        if let Some(x) = get(k) {
            x.as_f64().filter(|x| (0.0..=max).contains(x)).ok_or_else(|| format!("`{k}` must be a number from 0 to {max}."))?;
            chat[k] = x.clone();
        }
    }
    let flag = |k: &str, default: bool| match get(k) {
        None => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("`{k}` must be true or false.")),
    };
    let stream = flag("stream", false)?;
    let parallel = flag("parallel_tool_calls", true)?;
    let mut tools_raw = Vec::new();
    let mut names: Vec<String> = Vec::new();
    if let Some(t) = get("tools") {
        let (list, raw) = tools_of(t, ordered.get("tools"))?;
        names = list.iter().filter_map(|t| t["function"]["name"].as_str().map(str::to_string)).collect();
        if !list.is_empty() {
            chat["tools"] = Value::Array(list);
            // only what the client said: a forced choice treats silence as one call (`forced.rs`)
            if get("parallel_tool_calls").is_some() {
                chat["parallel_tool_calls"] = json!(parallel);
            }
        }
        tools_raw = raw;
    }
    if let Some(c) = get("tool_choice") {
        let mapped = match c {
            Value::String(s) if matches!(s.as_str(), "auto" | "none" | "required") => c.clone(),
            Value::Object(o) if o.get("type").and_then(Value::as_str) == Some("function") => {
                let n = text_of(o.get("name").unwrap_or(&Value::Null), "tool_choice.name")?;
                json!({ "type": "function", "function": { "name": n } })
            }
            _ => return Err("`tool_choice` must be \"auto\", \"none\", \"required\" or {\"type\": \"function\", \"name\": ...}.".into()),
        };
        let forced = mapped.is_object() || mapped == "required";
        if forced && names.is_empty() {
            return Err("`tool_choice` forces a function call, but there are no `tools`.".into());
        }
        if !names.is_empty() {
            chat["tool_choice"] = mapped;
        }
    }
    if let Some(e) = get("reasoning").and_then(|r| r.get("effort")).filter(|e| !e.is_null()) {
        if !crate::reasoning_effort::plant(6) {
            chat["reasoning_effort"] = e.clone();
        }
        crate::reasoning_effort::parse_request(&chat)?; // low, medium, high (and none/minimal/xhigh, which change nothing here)
    }
    if get("keep_alive").is_some() {
        crate::idle::parse_keep_alive(body)?;
        chat["keep_alive"] = body["keep_alive"].clone();
    }
    crate::lora_pick::carry(body, &mut chat);
    let mut text_echo = json!({ "format": { "type": "text" } });
    if let Some(t) = get("text") {
        let o = t.as_object().ok_or("`text` must be an object.")?;
        for (k, v) in o.iter().filter(|(_, v)| !v.is_null()) {
            if !(k == "format" || (k == "verbosity" && v == "medium")) {
                return Err(format!("`text.{}` (or this value of it) is not supported.", k.chars().take(40).collect::<String>()));
            }
        }
        if let Some(f) = o.get("format").filter(|f| !f.is_null()) {
            match f.get("type").and_then(Value::as_str) {
                Some("text") => {}
                Some("json_object") => chat["response_format"] = json!({ "type": "json_object" }),
                Some("json_schema") => {
                    let schema = f.get("schema").ok_or("`text.format.schema` is required.")?;
                    chat["response_format"] = json!({ "type": "json_schema", "json_schema": { "schema": schema } });
                }
                _ => return Err("`text.format.type` must be `text`, `json_object` or `json_schema`.".into()),
            }
            text_echo = json!({ "format": f });
        }
    }
    let metadata = match get("metadata") {
        None => json!({}),
        Some(m) if m.is_object() => m.clone(),
        Some(_) => return Err("`metadata` must be an object.".into()),
    };
    let echo = Echo {
        instructions: instructions.map_or(Value::Null, Value::String),
        max_output_tokens: get("max_output_tokens").cloned().unwrap_or(Value::Null),
        // without a value the engine uses its own default, which is not OpenAI's 1.0
        temperature: get("temperature").cloned().unwrap_or(Value::Null),
        top_p: get("top_p").cloned().unwrap_or(Value::Null),
        // a forced call is one call unless the client asked for several
        parallel_tool_calls: parallel && (get("parallel_tool_calls").is_some() || !get("tool_choice").is_some_and(|c| c.is_object() || c == "required")),
        tool_choice: get("tool_choice").cloned().unwrap_or_else(|| json!("auto")),
        tools: get("tools").cloned().unwrap_or_else(|| json!([])),
        text: text_echo,
        metadata,
    };
    let raw = J::Obj(vec![("tools".into(), J::Arr(tools_raw))]).render(tools::Style::Compact);
    Ok(Converted { chat, raw, stream, echo })
}

fn item_id(prefix: &str) -> String {
    openai::rand_id(prefix).replacen('-', "_", 1)
}

type Tool = (tools::ToolFormat, Vec<String>, tools::ToolChoice);

/// Turns the engine's chat chunks into Responses events and, at the end, the response object.
pub struct Assembler {
    id: String,
    created: u64,
    model: String,
    echo: Echo,
    seq: u64,
    tool: Option<(tools::ToolStream, tools::ToolChoice)>,
    /// the function call that is being written in fragments (A26): item id, call id, name, arguments so far
    open_call: Option<(String, String, String, String)>,
    /// finished output items
    output: Vec<Value>,
    /// the message item being written: its id and text
    message: Option<(String, String)>,
    finish: Option<String>,
    usage: Option<Value>,
    tool_error: Option<String>,
    pub error: Option<String>,
    /// A27: time since something went out (`tools/pings.rs`)
    quiet: tools::pings::Quiet,
}

impl Assembler {
    pub fn new(echo: Echo, model: String, tool: Option<Tool>) -> Assembler {
        let tool = tool.map(|(fmt, offered, choice)| (tools::ToolStream::new(&fmt, &offered), choice));
        Assembler { id: item_id("resp"), created: openai::unix_now(), model, echo, seq: 0, tool, open_call: None, output: vec![], message: None, finish: None, usage: None, tool_error: None, error: None, quiet: tools::pings::Quiet::new() }
    }

    #[cfg(test)]
    fn ping_every(&mut self, every: std::time::Duration) {
        self.quiet.set_every(every);
    }

    fn event(&mut self, kind: &str, mut body: Value) -> Value {
        body["type"] = json!(kind);
        body["sequence_number"] = json!(self.seq);
        self.seq += 1;
        body
    }

    pub fn object(&self, status: &str) -> Value {
        let e = &self.echo;
        let mut v = json!({
            "id": self.id, "object": "response", "created_at": self.created, "status": status,
            "completed_at": if status == "completed" { json!(openai::unix_now()) } else { Value::Null },
            "error": self.error.as_ref().filter(|_| status == "failed").map(|m| json!({ "code": "server_error", "message": m })),
            "incomplete_details": (status == "incomplete").then(|| json!({ "reason": "max_output_tokens" })),
            "instructions": e.instructions, "max_output_tokens": e.max_output_tokens, "model": self.model,
            "output": self.output, "parallel_tool_calls": e.parallel_tool_calls, "previous_response_id": null,
            "store": false, "temperature": e.temperature, "text": e.text, "tool_choice": e.tool_choice, "tools": e.tools,
            "top_p": e.top_p, "truncation": "disabled", "metadata": e.metadata,
            "usage": self.usage.as_ref().map(|u| json!({
                "input_tokens": u["prompt_tokens"], "input_tokens_details": { "cached_tokens": (if openai::reuse_plant(5) { 0 } else { u["prompt_tokens_details"]["cached_tokens"].as_u64().unwrap_or(0) }) }, // A44: 0 when the engine did not say
                "output_tokens": u["completion_tokens"], "output_tokens_details": { "reasoning_tokens": 0 },
                "total_tokens": u["total_tokens"],
            })),
        });
        if let Some(t) = &self.tool_error {
            v["buriti_tool_call_error"] = json!(t);
        }
        v
    }

    pub fn start(&mut self) -> Vec<Value> {
        let r = self.object("in_progress");
        vec![self.event("response.created", json!({ "response": r.clone() })), self.event("response.in_progress", json!({ "response": r }))]
    }

    /// A26: the calls of the JSON formats go out as `response.function_call_arguments.delta` pieces while the model writes them (the other formats keep the
    /// whole call at the end). Only the streamed answer turns it on.
    pub fn stream_tool_fragments(&mut self) {
        if plant26(5) {
            return;
        }
        if let Some((ts, _)) = self.tool.as_mut() {
            ts.stream_fragments(openai::call_id);
        }
    }

    /// The `response.output_item.added` of a function call; the item goes to `output` when it is closed.
    fn begin_call(&mut self, call_id: String, name: String, out: &mut Vec<Value>) {
        let (id, index) = (item_id("fc"), self.output.len());
        let item = json!({ "id": id, "type": "function_call", "call_id": call_id, "name": name, "arguments": "", "status": "in_progress" });
        out.push(self.event("response.output_item.added", json!({ "output_index": index, "item": item })));
        self.open_call = Some((id, call_id, name, String::new()));
    }

    fn call_delta(&mut self, text: &str, out: &mut Vec<Value>) {
        let index = self.output.len();
        let Some((id, _, _, args)) = self.open_call.as_mut() else { return };
        let piece = if plant26(8) && !args.is_empty() { text.chars().skip(1).collect::<String>() } else { text.to_string() };
        args.push_str(text);
        let id = id.clone();
        out.push(self.event("response.function_call_arguments.delta", json!({ "item_id": id, "output_index": index, "delta": piece })));
    }

    fn close_call(&mut self, status: &str, out: &mut Vec<Value>) {
        let Some((id, call_id, name, args)) = self.open_call.take() else { return };
        let index = self.output.len();
        out.push(self.event("response.function_call_arguments.done", json!({ "item_id": id, "output_index": index, "name": name, "arguments": args })));
        let item = json!({ "id": id, "type": "function_call", "call_id": call_id, "name": name, "arguments": args, "status": status });
        out.push(self.event("response.output_item.done", json!({ "output_index": index, "item": item.clone() })));
        self.output.push(item);
    }

    /// The fragments of the call reader: a start closes the message and the call before it; the pieces are argument deltas of the open call.
    fn frags(&mut self, frags: Vec<tools::incr::Frag>, out: &mut Vec<Value>) {
        for f in frags {
            match f {
                tools::incr::Frag::Start { id, name, .. } => {
                    if !plant26(10) {
                        self.close_call("completed", out);
                    }
                    if !plant26(7) {
                        self.close_message("completed", out);
                    }
                    self.begin_call(id, name, out);
                }
                tools::incr::Frag::Args { text, .. } => self.call_delta(&text, out),
            }
        }
    }

    fn text(&mut self, delta: &str, out: &mut Vec<Value>) {
        if delta.is_empty() {
            return;
        }
        self.close_call("completed", out);
        let index = self.output.len();
        if self.message.is_none() {
            let id = item_id("msg");
            let item = json!({ "id": id, "type": "message", "status": "in_progress", "role": "assistant", "content": [] });
            out.push(self.event("response.output_item.added", json!({ "output_index": index, "item": item })));
            out.push(self.event("response.content_part.added", json!({ "item_id": id, "output_index": index, "content_index": 0, "part": { "type": "output_text", "text": "", "annotations": [], "logprobs": [] } })));
            self.message = Some((id, String::new()));
        }
        let Some((id, text)) = self.message.as_mut() else { return };
        text.push_str(delta);
        let id = id.clone();
        out.push(self.event("response.output_text.delta", json!({ "item_id": id, "output_index": index, "content_index": 0, "delta": delta, "logprobs": [] })));
    }

    fn close_message(&mut self, status: &str, out: &mut Vec<Value>) {
        let Some((id, text)) = self.message.take() else { return };
        let index = self.output.len();
        let part = json!({ "type": "output_text", "text": text, "annotations": [], "logprobs": [] });
        out.push(self.event("response.output_text.done", json!({ "item_id": id, "output_index": index, "content_index": 0, "text": text, "logprobs": [] })));
        out.push(self.event("response.content_part.done", json!({ "item_id": id, "output_index": index, "content_index": 0, "part": part.clone() })));
        let item = json!({ "id": id, "type": "message", "status": status, "role": "assistant", "content": [part] });
        out.push(self.event("response.output_item.done", json!({ "output_index": index, "item": item.clone() })));
        self.output.push(item);
    }

    fn finished(&mut self, finish: String, out: &mut Vec<Value>) {
        let status = if finish == "length" { "incomplete" } else { "completed" };
        self.finish = Some(finish);
        let mut calls = Vec::new();
        if let Some((mut ts, choice)) = self.tool.take() {
            let done = ts.finish(&mut openai::call_id);
            self.text(&done.tail, out);
            self.tool_error = openai::tool_error(&done.outcome, &choice).or_else(|| openai::fragment_mismatch(ts.fragment_calls(), &done.outcome));
            // the calls already sent in fragments are not sent again
            let started = if plant26(6) { 0 } else { ts.fragment_calls().len() };
            // a call that is still open when the answer turned out invalid (or cut) is incomplete
            let broken = done.outcome.calls.is_empty() && !plant26(9);
            self.close_call(if broken { "incomplete" } else { "completed" }, out);
            calls = done.outcome.calls;
            calls.drain(..started.min(calls.len()));
        }
        if self.message.is_none() && self.output.is_empty() && calls.is_empty() {
            // an empty answer still has its message item
            let id = item_id("msg");
            self.output.push(json!({ "id": id, "type": "message", "status": status, "role": "assistant", "content": [{ "type": "output_text", "text": "", "annotations": [], "logprobs": [] }] }));
        }
        self.close_message(status, out);
        for c in calls {
            let (id, index) = (item_id("fc"), self.output.len());
            let item = |args: &str, status: &str| json!({ "id": id, "type": "function_call", "call_id": c.id, "name": c.name, "arguments": args, "status": status });
            out.push(self.event("response.output_item.added", json!({ "output_index": index, "item": item("", "in_progress") })));
            out.push(self.event("response.function_call_arguments.delta", json!({ "item_id": id, "output_index": index, "delta": c.arguments })));
            out.push(self.event("response.function_call_arguments.done", json!({ "item_id": id, "output_index": index, "name": c.name, "arguments": c.arguments })));
            let done = item(&c.arguments, "completed");
            out.push(self.event("response.output_item.done", json!({ "output_index": index, "item": done.clone() })));
            self.output.push(done);
        }
    }

    /// One chunk of the engine.
    pub fn feed(&mut self, v: &Value) -> Vec<Value> {
        let mut out = Vec::new();
        if self.error.is_some() {
            return out;
        }
        if let Some(e) = crate::transcribe::engine_error(v) {
            self.error = Some(e);
            return out;
        }
        if self.finish.is_none() {
            let delta = v["choices"][0]["delta"]["content"].as_str().unwrap_or("");
            match self.tool.as_mut() {
                Some((ts, _)) => {
                    let live = if delta.is_empty() { String::new() } else { ts.feed(delta) };
                    let frags = ts.take_fragments();
                    self.text(&live, &mut out);
                    self.frags(frags, &mut out);
                }
                None => self.text(delta, &mut out),
            }
            if let Some(f) = v["choices"][0]["finish_reason"].as_str() {
                self.finished(f.to_string(), &mut out);
            }
            // A27: the protocol has no ping event; `response.in_progress` says the same and carries no part of a held call
            if self.finish.is_none() && self.quiet.after(!out.is_empty(), std::time::Instant::now()) && !tools::pings::plant(7) {
                let r = self.object(if tools::pings::plant(9) { "completed" } else { "in_progress" });
                out.push(self.event("response.in_progress", json!({ "response": r })));
            }
        }
        // the token count may come with the last chunk or after it (llama-server)
        if let Some(u) = openai::normalize_usage(v) {
            self.usage = Some(u);
        }
        out
    }

    /// The engine's stream ended: the closing event.
    pub fn end(&mut self) -> Value {
        if self.error.is_none() && self.finish.is_none() {
            self.error = Some("The engine stopped before finishing the answer.".into());
        }
        let (kind, status) = match (&self.error, self.finish.as_deref()) {
            (Some(_), _) => ("response.failed", "failed"),
            (None, Some("length")) => ("response.incomplete", "incomplete"),
            _ => ("response.completed", "completed"),
        };
        let r = self.object(status);
        self.event(kind, json!({ "response": r }))
    }
}

fn sse(v: &Value) -> Bytes {
    Bytes::from(format!("event: {}\ndata: {v}\n\n", v["type"].as_str().unwrap_or("error")))
}

pub async fn handler(State(st): State<Shared>, headers: axum::http::HeaderMap, raw: Bytes) -> Response {
    let bad = |m: String| oai_err(StatusCode::BAD_REQUEST, "invalid_request_error", m);
    let text = match std::str::from_utf8(&raw) {
        Ok(t) => t,
        Err(_) => return bad("The body is not UTF-8.".into()),
    };
    let mut body: Value = match serde_json::from_str(text) {
        Ok(v) => v,
        Err(e) => return bad(format!("Invalid JSON: {e}")),
    };
    if let Err(e) = crate::idle::apply_header_keep_alive(&headers, &mut body) {
        return bad(e);
    }
    if let Err(e) = crate::v1_files::resolve(&st, &headers, &mut body, crate::v1_files::Door::Responses).await {
        return e.answer(false);
    }
    let conv = match convert(&body, text) {
        Ok(c) => c,
        Err(e) => return bad(e),
    };
    let ChatRun { upstream, served, tool, .. } = match openai::start_chat(&st, conv.chat, conv.raw.as_bytes()).await {
        Ok(r) => r,
        Err(r) => return r,
    };
    let model = match served {
        Some(m) => m,
        None => openai::model_id(&*st.settings.read().await),
    };
    let mut a = Assembler::new(conv.echo, model, tool);
    if conv.stream {
        a.stream_tool_fragments();
        let first: Vec<Bytes> = a.start().iter().map(sse).collect();
        // `None` marks the end of the engine's stream, where the closing event is made
        let rest = sse_events(upstream).map(Some).chain(stream::once(async { None })).flat_map(move |v| {
            let events = match v {
                Some(v) => a.feed(&v),
                None => vec![a.end()],
            };
            stream::iter(events.iter().map(sse).collect::<Vec<_>>())
        });
        return openai::sse_response(stream::iter(first).chain(rest));
    }
    let mut events = Box::pin(sse_events(upstream));
    while let Some(v) = events.next().await {
        a.feed(&v);
    }
    let mut last = a.end();
    if let Some(e) = &a.error {
        return oai_err(StatusCode::BAD_GATEWAY, "engine_error", e.clone());
    }
    Json(last["response"].take()).into_response()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn conv(body: Value) -> Result<Converted, String> {
        convert(&body, &body.to_string())
    }

    #[test]
    fn text_input_and_instructions_become_chat_messages() {
        let c = conv(json!({ "model": "m", "input": "Hi", "instructions": "Be brief.", "max_output_tokens": 9, "temperature": 0.5, "top_p": 0.9, "store": false })).unwrap();
        assert_eq!(c.chat, json!({ "model": "m", "messages": [{ "role": "system", "content": "Be brief." }, { "role": "user", "content": "Hi" }], "max_tokens": 9, "temperature": 0.5, "top_p": 0.9 }));
        assert!(!c.stream);
        assert_eq!(c.echo.instructions, "Be brief.");
        // a leading developer message and the instructions are one system turn
        let c = conv(json!({ "input": [{ "role": "developer", "content": [{ "type": "input_text", "text": "D" }] }, { "type": "message", "role": "user", "content": "u" }], "instructions": "I" })).unwrap();
        assert_eq!(c.chat["messages"], json!([{ "role": "system", "content": "I\n\nD" }, { "role": "user", "content": "u" }]));
    }

    #[test]
    fn function_items_become_tool_calls_and_tool_messages() {
        let c = conv(json!({ "input": [
            { "role": "user", "content": "weather?" },
            { "type": "message", "role": "assistant", "id": "msg_1", "status": "completed", "content": [{ "type": "output_text", "text": "Checking.", "annotations": [] }] },
            { "type": "function_call", "id": "fc_1", "call_id": "c1", "name": "w", "arguments": "{}", "status": "completed" },
            { "type": "function_call", "call_id": "c2", "name": "w", "arguments": "{\"a\":1}" },
            { "type": "function_call_output", "call_id": "c1", "output": "sun" },
        ] }))
        .unwrap();
        let m = c.chat["messages"].as_array().unwrap();
        assert_eq!(m.len(), 3, "{m:?}");
        assert_eq!(m[1]["tool_calls"].as_array().unwrap().len(), 2);
        assert_eq!(m[1]["content"][0]["text"], "Checking.");
        assert_eq!(m[2], json!({ "role": "tool", "tool_call_id": "c1", "content": "sun" }));
        let orphan = conv(json!({ "input": [{ "type": "function_call_output", "call_id": "zz", "output": "x" }] })).unwrap_err();
        assert!(orphan.contains("zz") && orphan.contains("stores nothing"), "{orphan}");
    }

    #[test]
    fn tools_keep_the_client_key_order_and_choice_is_mapped() {
        let raw = r#"{"input":"x","tool_choice":{"type":"function","name":"w"},"parallel_tool_calls":false,"tools":[{"type":"function","name":"w","strict":true,"parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"string"}}}}]}"#;
        let c = convert(&serde_json::from_str(raw).unwrap(), raw).unwrap();
        assert_eq!(c.raw, r#"{"tools":[{"type":"function","function":{"name":"w","parameters":{"type":"object","properties":{"zeta":{"type":"string"},"alpha":{"type":"string"}}}}}]}"#);
        assert_eq!(c.chat["tool_choice"], json!({ "type": "function", "function": { "name": "w" } }));
        assert_eq!(c.chat["parallel_tool_calls"], false);
        assert_eq!(c.chat["tools"][0]["function"]["name"], "w");
        assert!(conv(json!({ "input": "x", "tool_choice": "required" })).unwrap_err().contains("no `tools`"));
        assert!(conv(json!({ "input": "x", "tools": [{ "type": "web_search" }] })).unwrap_err().contains("web_search"));
        assert!(conv(json!({ "input": "x", "tools": [{ "type": "function", "name": "f", "defer_loading": true }] })).unwrap_err().contains("defer_loading"));
        assert!(conv(json!({ "input": "x", "tool_choice": { "type": "allowed_tools" } })).is_err());
    }

    #[test]
    fn json_format_and_images_are_mapped() {
        let schema = json!({ "type": "object" });
        let c = conv(json!({ "input": "x", "text": { "format": { "type": "json_schema", "name": "n", "schema": schema, "strict": true } } })).unwrap();
        assert_eq!(c.chat["response_format"], json!({ "type": "json_schema", "json_schema": { "schema": schema } }));
        assert_eq!(c.echo.text["format"]["name"], "n");
        let c = conv(json!({ "input": [{ "role": "user", "content": [{ "type": "input_image", "image_url": "data:x", "detail": "low" }] }] })).unwrap();
        assert_eq!(c.chat["messages"][0]["content"][0], json!({ "type": "image_url", "image_url": { "url": "data:x", "detail": "low" } }));
    }

    #[test]
    fn unsupported_things_are_refused_by_name() {
        for (extra, word) in [
            (json!({ "store": true }), "store"),
            (json!({ "previous_response_id": "resp_1" }), "previous_response_id"),
            (json!({ "conversation": "c" }), "conversation"),
            (json!({ "background": true }), "background"),
            (json!({ "reasoning": { "summary": "auto" } }), "reasoning"),
            (json!({ "reasoning": { "effort": "banana" } }), "reasoning_effort"),
            (json!({ "include": ["reasoning.encrypted_content"] }), "include"),
            (json!({ "truncation": "auto" }), "truncation"),
            (json!({ "top_logprobs": 2 }), "top_logprobs"),
            (json!({ "max_tool_calls": 1 }), "max_tool_calls"),
            (json!({ "prompt": { "id": "p" } }), "prompt"),
            (json!({ "messages": [] }), "messages"),
            (json!({ "stream_options": { "include_obfuscation": true } }), "stream_options"),
            (json!({ "text": { "verbosity": "high" } }), "verbosity"),
            (json!({ "temperature": 3 }), "temperature"),
            (json!({ "max_output_tokens": 0 }), "max_output_tokens"),
            (json!({ "stream": "yes" }), "stream"),
            (json!({ "input": [{ "type": "item_reference", "id": "x" }] }), "item_reference"),
            (json!({ "input": [{ "role": "user", "content": [{ "type": "input_file" }] }] }), "input_file"),
            (json!({ "input": [{ "role": "user", "content": [{ "type": "input_image", "file_id": "f" }] }] }), "file_id"),
            (json!({ "input": [{ "role": "tool", "content": "x" }] }), "tool"),
        ] {
            let mut b = json!({ "input": "x" });
            b.as_object_mut().unwrap().extend(extra.as_object().unwrap().clone());
            let e = conv(b.clone()).unwrap_err();
            assert!(e.contains(word), "{b}: {e}");
        }
        assert!(conv(json!({})).unwrap_err().contains("input"));
        // accepted without effect, and nulls
        assert!(conv(json!({ "input": "x", "user": "u", "prompt_cache_key": "k", "include": [], "reasoning": null, "truncation": "disabled", "service_tier": "auto", "background": false, "text": { "verbosity": "medium" } })).is_ok());
    }

    fn chunk(text: &str, finish: Option<&str>) -> Value {
        json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": finish }] })
    }

    fn assembler(tool: Option<Tool>) -> Assembler {
        Assembler::new(conv(json!({ "input": "x" })).unwrap().echo, "m".into(), tool)
    }

    fn kinds(events: &[Value]) -> Vec<&str> {
        events.iter().map(|e| e["type"].as_str().unwrap().trim_start_matches("response.")).collect()
    }

    fn run(a: &mut Assembler, chunks: &[Value]) -> Vec<Value> {
        let mut out = a.start();
        for c in chunks {
            out.extend(a.feed(c));
        }
        out.push(a.end());
        out
    }

    #[test]
    fn text_events_in_order_with_usage_that_arrives_late() {
        let mut a = assembler(None);
        // llama-server: the token count comes in a chunk of its own after the finish
        let ev = run(&mut a, &[chunk("He", None), chunk("llo", None), chunk("", Some("stop")), json!({ "choices": [], "usage": { "prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5 } })]);
        assert_eq!(kinds(&ev), ["created", "in_progress", "output_item.added", "content_part.added", "output_text.delta", "output_text.delta", "output_text.done", "content_part.done", "output_item.done", "completed"]);
        assert!(ev.iter().enumerate().all(|(i, e)| e["sequence_number"] == json!(i)));
        let r = &ev.last().unwrap()["response"];
        assert_eq!((r["status"].as_str(), r["object"].as_str(), r["store"].as_bool()), (Some("completed"), Some("response"), Some(false)));
        assert_eq!(r["output"][0]["content"][0]["text"], "Hello");
        assert_eq!(r["output"][0]["id"], ev[2]["item"]["id"]);
        assert_eq!((r["usage"]["input_tokens"].clone(), r["usage"]["output_tokens"].clone(), r["usage"]["total_tokens"].clone()), (json!(3), json!(2), json!(5)));
        assert!(r["incomplete_details"].is_null() && r["error"].is_null());
    }

    #[test]
    fn length_is_incomplete_and_errors_fail() {
        let mut a = assembler(None);
        let ev = run(&mut a, &[chunk("a", Some("length"))]);
        let last = ev.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(last["response"]["incomplete_details"]["reason"], "max_output_tokens");
        assert_eq!(last["response"]["output"][0]["status"], "incomplete");
        let mut a = assembler(None);
        let ev = run(&mut a, &[json!({ "choices": [{ "delta": { "content": "[x]" }, "finish_reason": "stop" }], "buriti_error": { "code": "err_ctx_short", "en": "too large" } })]);
        assert_eq!(kinds(&ev), ["created", "in_progress", "failed"]);
        assert_eq!(ev[2]["response"]["error"]["message"], "too large");
        // the stream just stops
        let mut a = assembler(None);
        assert_eq!(run(&mut a, &[chunk("a", None)]).last().unwrap()["type"], "response.failed");
        // an empty answer has an empty message
        let mut a = assembler(None);
        assert_eq!(run(&mut a, &[chunk("", Some("stop"))]).last().unwrap()["response"]["output"][0]["content"][0]["text"], "");
    }

    #[test]
    fn a_function_call_becomes_its_own_item() {
        let fmt = tools::ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None };
        let mut a = assembler(Some((fmt, vec!["w".into()], tools::ToolChoice::Auto)));
        let ev = run(&mut a, &[chunk("Ok.\n<tool_", None), chunk("call>\n{\"name\": \"w\", \"arguments\": {\"c\": 1}}\n</tool_call>", None), chunk("", Some("stop"))]);
        assert_eq!(kinds(&ev), ["created", "in_progress", "output_item.added", "content_part.added", "output_text.delta", "output_text.done", "content_part.done", "output_item.done", "output_item.added", "function_call_arguments.delta", "function_call_arguments.done", "output_item.done", "completed"]);
        let out = ev.last().unwrap()["response"]["output"].as_array().unwrap();
        assert_eq!(out[0]["content"][0]["text"], "Ok.");
        assert_eq!((out[1]["type"].as_str(), out[1]["name"].as_str(), out[1]["arguments"].as_str()), (Some("function_call"), Some("w"), Some("{\"c\":1}")));
        assert!(out[1]["call_id"].as_str().unwrap().starts_with("call_") && out[1]["id"].as_str().unwrap().starts_with("fc_"));
        assert_eq!(ev[8]["output_index"], 1);
    }

    fn hermes_tool() -> Option<Tool> {
        Some((tools::ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None }, vec!["w".into()], tools::ToolChoice::Auto))
    }

    /// Feeds `text` three characters at a time, with the fragments on.
    fn run_pieces(tool: Option<Tool>, text: &str, finish: &str) -> Vec<Value> {
        let mut a = assembler(tool);
        a.stream_tool_fragments();
        let chars: Vec<char> = text.chars().collect();
        let mut chunks: Vec<Value> = chars.chunks(3).map(|c| chunk(&c.iter().collect::<String>(), None)).collect();
        chunks.push(chunk("", Some(finish)));
        let ev = run(&mut a, &chunks);
        assert!(ev.iter().enumerate().all(|(i, e)| e["sequence_number"] == json!(i)));
        ev
    }

    /// The deltas of each call item concatenate to its `arguments`, and every item is added and done once at its own index.
    fn call_items(ev: &[Value]) -> Vec<Value> {
        let output = ev.last().unwrap()["response"]["output"].as_array().unwrap().clone();
        for (i, item) in output.iter().enumerate() {
            let of = |kind: &str| ev.iter().filter(|e| e["type"] == kind && e["output_index"] == json!(i)).collect::<Vec<_>>();
            let (added, done) = (of("response.output_item.added"), of("response.output_item.done"));
            assert_eq!((added.len(), done.len()), (1, 1), "item {i}: {ev:?}");
            assert_eq!((&added[0]["item"]["id"], &done[0]["item"]), (&item["id"], item));
            if item["type"] == "function_call" {
                let joined: String = of("response.function_call_arguments.delta").iter().map(|e| e["delta"].as_str().unwrap()).collect();
                assert_eq!(Some(joined.as_str()), item["arguments"].as_str(), "item {i}");
                assert_eq!(of("response.function_call_arguments.done")[0]["arguments"], item["arguments"]);
            }
        }
        output.into_iter().filter(|i| i["type"] == "function_call").collect()
    }

    const TWO_CALLS: &str = "Ok.\n<tool_call>\n{\"name\": \"w\", \"arguments\": {\"city\": \"S\\u00e3o Paulo\", \"n\": [1, 2]}}\n</tool_call>\n<tool_call>\n{\"name\": \"w\", \"arguments\": {\"city\": \"Lima\"}}\n</tool_call>";

    #[test]
    fn streamed_calls_are_sent_in_argument_deltas_that_concatenate() {
        let ev = run_pieces(hermes_tool(), TWO_CALLS, "stop");
        let calls = call_items(&ev);
        let args: Vec<&str> = calls.iter().map(|c| c["arguments"].as_str().unwrap()).collect();
        assert_eq!(args, ["{\"city\":\"S\u{e3}o Paulo\",\"n\":[1,2]}", "{\"city\":\"Lima\"}"]);
        assert!(calls.iter().all(|c| c["status"] == "completed" && c["call_id"].as_str().unwrap().starts_with("call_")));
        assert_ne!(calls[0]["call_id"], calls[1]["call_id"]);
        assert!(ev.iter().filter(|e| e["type"] == "response.function_call_arguments.delta").count() > 2, "more than one piece per call");
        let out = ev.last().unwrap()["response"]["output"].as_array().unwrap();
        assert_eq!((out.len(), out[0]["content"][0]["text"].as_str()), (3, Some("Ok.")));
        assert!(ev.last().unwrap()["response"].get("buriti_tool_call_error").is_none());
    }

    #[test]
    fn a_cut_streamed_call_is_incomplete_and_is_not_repeated_as_text() {
        let ev = run_pieces(hermes_tool(), "<tool_call>\n{\"name\": \"w\", \"arguments\": {\"city\": \"Par", "length");
        let calls = call_items(&ev);
        assert_eq!((calls.len(), calls[0]["status"].as_str()), (1, Some("incomplete")));
        let last = ev.last().unwrap();
        assert_eq!(last["type"], "response.incomplete");
        assert_eq!(last["response"]["output"].as_array().unwrap().len(), 1);
        assert!(last["response"]["buriti_tool_call_error"].is_string());
    }

    fn xml_tool() -> Option<Tool> {
        let body = json!({ "messages": [{ "role": "user", "content": "x" }], "tools": [{ "type": "function", "function": { "name": "get_weather",
            "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } } }] });
        let p = tools::plan(&body, body.to_string().as_bytes(), &tools::ToolSupport::Yes(tools::ToolFormat::QwenXml { next: true, schemas: vec![] })).unwrap();
        Some((p.fmt, p.offered, tools::ToolChoice::Auto))
    }

    /// A27: `response.in_progress` comes again while a call is held. Planted bugs `BURITI_PLANT_A27_PING=1`, `7` and `9`.
    #[test]
    fn a_held_xml_call_repeats_in_progress_and_sends_no_piece_of_the_call() {
        let pieces = ["Look.\n", "<tool_call>\n<function=get_weather>\n", "<parameter=city>\n", "Par", "is\n</parameter>\n", "</function>\n</tool_call>"];
        let run_it = |every: Option<std::time::Duration>| {
            let mut a = assembler(xml_tool());
            a.stream_tool_fragments();
            if let Some(d) = every {
                a.ping_every(d);
            }
            let mut chunks: Vec<Value> = pieces.iter().map(|p| chunk(p, None)).collect();
            chunks.push(chunk("", Some("stop")));
            run(&mut a, &chunks)
        };
        let ev = run_it(Some(std::time::Duration::ZERO));
        assert!(ev.iter().enumerate().all(|(i, e)| e["sequence_number"] == json!(i)), "{ev:?}");
        let pings: Vec<&Value> = ev.iter().skip(2).filter(|e| e["type"] == "response.in_progress").collect();
        assert_eq!(pings.len(), 5, "{ev:?}");
        assert!(pings.iter().all(|p| p["response"]["status"] == "in_progress"));
        let first_call = ev.iter().position(|e| e["item"]["type"] == "function_call").unwrap();
        let last_ping = ev.iter().rposition(|e| e["type"] == "response.in_progress").unwrap();
        assert!(last_ping < first_call, "nothing of the call while it is held: {ev:?}");
        assert_eq!(call_items(&ev)[0]["arguments"], "{\"city\":\"Paris\"}");
        let ev = run_it(None);
        assert_eq!(ev.iter().filter(|e| e["type"] == "response.in_progress").count(), 1, "only the one of the start");
    }

    /// The two calls of the real DeepSeek-R1-0528 template rendering (`tools/fixtures/tool-prompts`), as Responses items.
    #[test]
    fn recorded_deepseek_calls_become_responses_items() {
        let j: Value = serde_json::from_str(include_str!("../tools/fixtures/tool-prompts/deepseek-r1-0528.json")).unwrap();
        let case = j["cases"].as_array().unwrap().iter().find(|c| c["name"] == "two_calls_no_text").unwrap();
        let prompt = case["prompt"].as_str().unwrap();
        let turn = &prompt[prompt.rfind("Paris and Rome?").unwrap()..];
        let (begin, end) = (tools::deepseek::CALLS_BEGIN, tools::deepseek::CALLS_END);
        let block = &turn[turn.find(begin).unwrap()..turn.find(end).unwrap() + end.len()];
        let tool = Some((tools::ToolFormat::DeepSeek { schemas: vec![] }, vec!["get_weather".to_string()], tools::ToolChoice::Auto));
        let ev = run_pieces(tool, block, "stop");
        let calls = call_items(&ev);
        let args: Vec<&str> = calls.iter().map(|c| c["arguments"].as_str().unwrap()).collect();
        assert_eq!(args, ["{\"city\":\"Paris\"}", "{\"city\":\"Rome\",\"days\":3}"]);
        assert!(ev.iter().filter(|e| e["type"] == "response.function_call_arguments.delta").count() > 2);
        assert!(ev.last().unwrap()["response"].get("buriti_tool_call_error").is_none());
    }

    #[test]
    fn a_call_that_is_not_streamed_still_goes_whole_in_one_delta() {
        let ev = run_pieces(hermes_tool(), "<tool_call>\n{\"arguments\": {\"city\": \"x\"}, \"name\": \"w\"}\n</tool_call>", "stop");
        assert_eq!(call_items(&ev)[0]["arguments"], "{\"city\":\"x\"}");
        assert_eq!(ev.iter().filter(|e| e["type"] == "response.function_call_arguments.delta").count(), 1);
    }
}

#[cfg(test)]
#[path = "responses_a44_tests.rs"]
mod responses_a44_tests;
