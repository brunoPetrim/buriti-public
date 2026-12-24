//! Function-calling data for the LoRA trainer and the measure of whether the tuning worked (a44, "function-calling tuning").
//!
//! TWO jobs, both pure (no model, no network, no file):
//!
//! 1. DATA. A JSONL line may carry `tools`: the OpenAI shape `{"messages": [.., {"role":"assistant","tool_calls":[..]}, {"role":"tool",..}],
//!    "tools": [..]}` or the Hermes / ShareGPT shape `{"conversations": [{"from": "system|human|gpt|tool", "value": ..}], "tools": "<json>"}` whose
//!    `gpt` turn holds `<tool_call>{"name":..,"arguments":{..}}</tool_call>`. The line is checked (tools listed, every called tool is in the list,
//!    arguments are a JSON object, required parameters present) and kept as an [`Example`] in a NEUTRAL form: the first message is a carrier of the
//!    tools (`TOOLS_MARK` + the tools JSON, key order kept), an assistant turn with calls is `CALLS_MARK` + JSON, a result is a `tool` message. The
//!    neutral form does not depend on the model, because the data is read before a model is chosen.
//!    The TEXT the model is trained on is written later, by [`render_example`], which calls `tools::plan`: the very function the chat route calls
//!    to put `tools` into the prompt and the previous calls into the history, for the family of the chosen base model. What the model learns to
//!    write is therefore what the engine reads back (`tools::parse_output`) at inference. The assistant-only mask of the trainer then trains on
//!    the call text.
//! 2. MEASURE. [`score_call`] reads a generated text with the engine's own parser of the family and says whether it is a call, to the right tool,
//!    with arguments that are a JSON object, with the required parameters, and exactly the gold call; [`summarize`] turns many scores into
//!    percentages. `buriti lora toolcheck` runs it on the held-out part of the data, before and after the adapter.

use serde_json::{json, Map, Value};
use std::collections::VecDeque;

use crate::engine::ChatMsg;
use crate::lora_data::{Example, Msg};
use crate::tools::{self, Tool, ToolFormat, ToolSupport, J, Style};

/// Start of the first message of a function-calling example: the tools of the line (a JSON array, key order kept).
pub const TOOLS_MARK: &str = "\u{1}tools:";
/// Start of an assistant message that calls functions: `{"content": <text before the calls>, "calls": [{"id", "name", "arguments": <JSON text>}]}`.
pub const CALLS_MARK: &str = "\u{1}calls:";

/// A planted bug of this module (`BURITI_PLANT_A44_TOOLS=<n>`, read once, only in test builds).
pub fn plant(n: u32) -> bool {
    cfg!(test) && plant_id() == n
}

fn plant_id() -> u32 {
    static P: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A44_TOOLS").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// Why a function-calling line was not used (all of them are counted in one warning, `bad_tool_rows`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Skip {
    /// no `tools` (or an empty list) although the line calls functions or says it does
    NoTools,
    /// a call to a function that is not in `tools`
    UnknownTool,
    /// arguments that are not a JSON object
    BadArgs,
    /// a required parameter of the tool is missing from the arguments
    MissingRequired,
    /// anything else: unreadable tools, an unknown role, no assistant turn, an empty assistant turn
    BadShape,
}

impl Skip {
    pub fn index(self) -> usize {
        match self {
            Skip::NoTools => 0,
            Skip::UnknownTool => 1,
            Skip::BadArgs => 2,
            Skip::MissingRequired => 3,
            Skip::BadShape => 4,
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Reading a line
// ---------------------------------------------------------------------------------------------------------------------

fn nonempty_array(v: Option<&Value>) -> bool {
    v.and_then(Value::as_array).is_some_and(|a| !a.is_empty())
}

/// Is this JSONL object a function-calling line? It has a `tools` member, or an assistant message with `tool_calls`, or a `conversations`
/// list whose text holds `<tool_call>`. (A `tool` message alone, without any of those, stays with the old formats.)
pub fn is_tools_line(o: &Map<String, Value>) -> bool {
    if o.get("tools").is_some_and(|t| !t.is_null()) {
        return true;
    }
    if let Some(ms) = o.get("messages").and_then(Value::as_array) {
        if ms.iter().any(|m| nonempty_array(m.get("tool_calls"))) {
            return true;
        }
    }
    if let Some(cs) = o.get("conversations").and_then(Value::as_array) {
        if cs.iter().any(|c| c.get("value").and_then(Value::as_str).is_some_and(|v| v.contains("<tool_call>"))) {
            return true;
        }
    }
    false
}

/// A call as read from the data: `args` is JSON text (an object), kept in the order of the file.
#[derive(Clone, Debug)]
struct RawCall {
    id: Option<String>,
    name: String,
    args: String,
}

enum Turn {
    Sys(String),
    User(String),
    Asst(String, Vec<RawCall>),
    Tool(String),
}

fn j_text(j: &J) -> Option<String> {
    match j {
        J::Str(s) => Some(s.clone()),
        J::Null => Some(String::new()),
        J::Arr(parts) => {
            let t: Vec<String> = parts.iter().filter_map(|p| p.get("text").and_then(J::as_str).map(str::to_string).or_else(|| p.as_str().map(str::to_string))).collect();
            if t.is_empty() {
                None
            } else {
                Some(t.join("\n"))
            }
        }
        _ => None,
    }
}

/// The tools of the line as `(JSON array text, parsed tools)`. A tool may come wrapped (`{"type":"function","function":{..}}`) or bare
/// (`{"name","description","parameters"}`); `tools` may be a list, one object, or a string that holds either.
fn tools_of(j: Option<&J>) -> Result<(String, Vec<Tool>), Skip> {
    let owned;
    let j = match j {
        None | Some(J::Null) => return Err(Skip::NoTools),
        Some(J::Str(s)) => {
            if s.trim().is_empty() {
                return Err(Skip::NoTools);
            }
            owned = J::parse(s).map_err(|_| Skip::BadShape)?;
            &owned
        }
        Some(other) => other,
    };
    let items: Vec<&J> = match j {
        J::Arr(a) => a.iter().collect(),
        J::Obj(_) => vec![j],
        _ => return Err(Skip::BadShape),
    };
    if items.is_empty() {
        return Err(Skip::NoTools);
    }
    let mut wrapped = Vec::new();
    for t in items {
        match t {
            J::Obj(_) if t.get("type").and_then(J::as_str) == Some("function") && matches!(t.get("function"), Some(J::Obj(_))) => wrapped.push(t.clone()),
            J::Obj(_) if t.get("name").and_then(J::as_str).is_some() => wrapped.push(J::Obj(vec![("type".to_string(), J::Str("function".to_string())), ("function".to_string(), t.clone())])),
            _ => return Err(Skip::BadShape),
        }
    }
    let text = J::Arr(wrapped).render(Style::Compact);
    let parsed = tools::parse_tools(&format!("{{\"tools\":{text}}}")).map_err(|_| Skip::BadShape)?;
    if parsed.is_empty() {
        return Err(Skip::NoTools);
    }
    Ok((text, parsed))
}

fn required_of(t: &Tool) -> Vec<String> {
    match t.json.get("function").and_then(|f| f.get("parameters")).and_then(|p| p.get("required")) {
        Some(J::Arr(a)) => a.iter().filter_map(|x| x.as_str().map(str::to_string)).collect(),
        _ => vec![],
    }
}

/// The arguments of a call as JSON text: an object is written compact in the order of the file (what a client sends as `arguments`);
/// a string is kept as it is; nothing is `{}`.
fn args_text(a: Option<&J>) -> Result<String, Skip> {
    match a {
        None | Some(J::Null) => Ok("{}".to_string()),
        Some(o @ J::Obj(_)) => {
            let t = o.render(Style::Compact);
            if plant(2) {
                // planted: the keys come out sorted (a `serde_json` round trip), not as they are in the file
                return Ok(serde_json::from_str::<Value>(&t).map(|v| v.to_string()).unwrap_or(t));
            }
            Ok(t)
        }
        Some(J::Str(s)) => {
            let t = s.trim();
            Ok(if t.is_empty() { "{}".to_string() } else { t.to_string() })
        }
        Some(_) => Err(Skip::BadArgs),
    }
}

fn raw_call_of(c: &J) -> Result<RawCall, Skip> {
    let f = match c.get("function") {
        Some(f @ J::Obj(_)) => f,
        _ => c,
    };
    let name = f.get("name").and_then(J::as_str).filter(|n| !n.is_empty()).ok_or(Skip::BadShape)?.to_string();
    let args = args_text(f.get("arguments").or_else(|| f.get("parameters")))?;
    Ok(RawCall { id: c.get("id").and_then(J::as_str).map(str::to_string), name, args })
}

fn openai_turns(ms: &[J]) -> Result<Vec<Turn>, Skip> {
    let mut out = Vec::new();
    for m in ms {
        let role = m.get("role").and_then(J::as_str).ok_or(Skip::BadShape)?.trim().to_ascii_lowercase();
        let content = match m.get("content") {
            None => String::new(),
            Some(c) => j_text(c).ok_or(Skip::BadShape)?,
        };
        out.push(match role.as_str() {
            "system" | "developer" => Turn::Sys(content),
            "user" | "human" => Turn::User(content),
            "tool" => Turn::Tool(content),
            "assistant" | "gpt" | "bot" | "model" => {
                let calls = match m.get("tool_calls") {
                    None | Some(J::Null) => vec![],
                    Some(J::Arr(cs)) => cs.iter().map(raw_call_of).collect::<Result<Vec<_>, _>>()?,
                    Some(_) => return Err(Skip::BadShape),
                };
                Turn::Asst(content, calls)
            }
            _ => return Err(Skip::BadShape),
        });
    }
    Ok(out)
}

const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const RESP_OPEN: &str = "<tool_response>";
const RESP_CLOSE: &str = "</tool_response>";

/// The text of a `gpt` turn without its `<tool_call>` blocks, and the calls of the blocks (a block without the closing tag runs to the end).
fn split_tool_calls(text: &str) -> Result<(String, Vec<RawCall>), Skip> {
    let mut plain = String::new();
    let mut calls = Vec::new();
    let mut rest = text;
    while let Some(p) = rest.find(CALL_OPEN) {
        plain.push_str(&rest[..p]);
        let after = &rest[p + CALL_OPEN.len()..];
        let (seg, next) = match after.find(CALL_CLOSE) {
            Some(e) => (&after[..e], &after[e + CALL_CLOSE.len()..]),
            None => (after, ""),
        };
        let j = J::parse(seg.trim()).map_err(|_| Skip::BadArgs)?;
        if !matches!(j, J::Obj(_)) {
            return Err(Skip::BadArgs);
        }
        let name = j.get("name").and_then(J::as_str).filter(|n| !n.is_empty()).ok_or(Skip::BadShape)?.to_string();
        let args = args_text(j.get("arguments").or_else(|| j.get("parameters")))?;
        if !(plant(9) && !calls.is_empty()) {
            calls.push(RawCall { id: None, name, args });
        }
        rest = next;
    }
    plain.push_str(rest);
    Ok((plain.trim().to_string(), calls))
}

/// The results in a `tool` turn: one per `<tool_response>` block (the renderer writes the wrapper itself), or the whole text.
fn split_tool_responses(text: &str) -> Vec<String> {
    if plant(8) || !text.contains(RESP_OPEN) {
        return vec![text.trim().to_string()];
    }
    let mut out = Vec::new();
    let mut rest = text;
    while let Some(p) = rest.find(RESP_OPEN) {
        let after = &rest[p + RESP_OPEN.len()..];
        let (seg, next) = match after.find(RESP_CLOSE) {
            Some(e) => (&after[..e], &after[e + RESP_CLOSE.len()..]),
            None => (after, ""),
        };
        out.push(seg.trim().to_string());
        rest = next;
    }
    out
}

fn sharegpt_turns(cs: &[J]) -> Result<Vec<Turn>, Skip> {
    let mut out = Vec::new();
    for c in cs {
        let from = c.get("from").or_else(|| c.get("role")).and_then(J::as_str).ok_or(Skip::BadShape)?.trim().to_ascii_lowercase();
        let value = match c.get("value").or_else(|| c.get("content")) {
            None => String::new(),
            Some(v) => j_text(v).ok_or(Skip::BadShape)?,
        };
        match from.as_str() {
            "system" => out.push(Turn::Sys(value)),
            "human" | "user" => out.push(Turn::User(value)),
            "gpt" | "assistant" | "model" => {
                let (text, calls) = split_tool_calls(&value)?;
                out.push(Turn::Asst(text, calls));
            }
            "tool" | "observation" => out.extend(split_tool_responses(&value).into_iter().map(Turn::Tool)),
            _ => return Err(Skip::BadShape),
        }
    }
    Ok(out)
}

/// One call against the tools of the line: the tool is listed, the arguments are a JSON object, the required parameters are present.
fn check_call(tools: &[Tool], c: &RawCall) -> Result<(), Skip> {
    let Some(t) = tools.iter().find(|t| t.name == c.name) else {
        if plant(1) {
            return Ok(()); // planted: a call to a tool that is not offered is accepted
        }
        return Err(Skip::UnknownTool);
    };
    let args = match J::parse(&c.args) {
        Ok(a @ J::Obj(_)) => a,
        _ => return Err(Skip::BadArgs),
    };
    if !plant(4) {
        for r in required_of(t) {
            if args.get(&r).is_none() {
                return Err(Skip::MissingRequired);
            }
        }
    }
    Ok(())
}

/// Turns one function-calling JSONL line into an example in the neutral form, or says why not. `cut` shortens a long text (it returns the
/// text and whether it was cut); the second value is how many texts were cut.
pub fn convert(line: &str, cut: &dyn Fn(&str) -> (String, bool)) -> Result<(Example, usize), Skip> {
    let members = J::parse_members(line, &["tools", "messages", "conversations"]).map_err(|_| Skip::BadShape)?;
    let find = |k: &str| members.iter().rev().find(|(n, _)| n == k).map(|(_, v)| v);
    let turns = match (find("messages"), find("conversations")) {
        (Some(J::Arr(ms)), _) => openai_turns(ms)?,
        (_, Some(J::Arr(cs))) => sharegpt_turns(cs)?,
        _ => return Err(Skip::BadShape),
    };
    let (tools_json, tools) = tools_of(find("tools"))?;
    let mut any_answer = false;
    for t in &turns {
        if let Turn::Asst(text, calls) = t {
            if text.trim().is_empty() && calls.is_empty() {
                return Err(Skip::BadShape);
            }
            any_answer = true;
            for c in calls {
                check_call(&tools, c)?;
            }
        }
    }
    if !any_answer {
        return Err(Skip::BadShape);
    }
    let mut cut_n = 0usize;
    let mut text = |s: &str| -> String {
        let (t, c) = cut(s.trim());
        if c {
            cut_n += 1;
        }
        t
    };
    let mut msgs = vec![Msg { role: "system".to_string(), content: format!("{TOOLS_MARK}{tools_json}") }];
    let mut next_id = 0usize;
    for t in turns {
        match t {
            Turn::Sys(s) => {
                let s = text(&s);
                if !s.is_empty() {
                    msgs.push(Msg { role: "system".to_string(), content: s });
                }
            }
            Turn::User(s) => {
                let s = text(&s);
                if !s.is_empty() {
                    msgs.push(Msg { role: "user".to_string(), content: s });
                }
            }
            Turn::Tool(s) => msgs.push(Msg { role: "tool".to_string(), content: text(&s) }),
            Turn::Asst(s, calls) if calls.is_empty() => msgs.push(Msg { role: "assistant".to_string(), content: text(&s) }),
            Turn::Asst(s, calls) => {
                let items: Vec<Value> = calls
                    .into_iter()
                    .map(|c| {
                        next_id += 1;
                        json!({ "id": c.id.unwrap_or_else(|| format!("call_{next_id}")), "name": c.name, "arguments": c.args })
                    })
                    .collect();
                msgs.push(Msg { role: "assistant".to_string(), content: format!("{CALLS_MARK}{}", json!({ "content": text(&s), "calls": items })) });
            }
        }
    }
    Ok((Example { msgs }, cut_n))
}

// ---------------------------------------------------------------------------------------------------------------------
// Writing the training text (the inference renderer)
// ---------------------------------------------------------------------------------------------------------------------

/// Does this example carry tools?
pub fn has_tools(ex: &Example) -> bool {
    ex.msgs.first().is_some_and(|m| m.role == "system" && m.content.starts_with(TOOLS_MARK))
}

/// The calls of an assistant message in the neutral form: `(text before the calls, [(id, name, arguments JSON text)])`.
fn calls_of(content: &str) -> Option<(String, Vec<(String, String, String)>)> {
    let v: Value = serde_json::from_str(content.strip_prefix(CALLS_MARK)?).ok()?;
    let text = v.get("content").and_then(Value::as_str).unwrap_or("").to_string();
    let calls = v
        .get("calls")?
        .as_array()?
        .iter()
        .map(|c| Some((c.get("id")?.as_str()?.to_string(), c.get("name")?.as_str()?.to_string(), c.get("arguments")?.as_str()?.to_string())))
        .collect::<Option<Vec<_>>>()?;
    Some((text, calls))
}

/// The request body (`{"messages": .., "tools": ..}`, as a chat client would send it) of the first `end` messages of an example, and the tools
/// parsed from it. The `arguments` of a call are strings, as OpenAI clients send them, in the order of the data.
fn openai_body(ex: &Example, end: usize) -> Option<(String, Vec<Tool>)> {
    let tools_json = ex.msgs.first()?.content.strip_prefix(TOOLS_MARK)?;
    let mut msgs: Vec<Value> = Vec::new();
    let mut pending: VecDeque<String> = VecDeque::new();
    for m in ex.msgs.get(1..end.min(ex.msgs.len()))? {
        match m.role.as_str() {
            "assistant" if m.content.starts_with(CALLS_MARK) => {
                let (text, calls) = calls_of(&m.content)?;
                let tc: Vec<Value> = calls
                    .iter()
                    .map(|(id, name, args)| {
                        pending.push_back(id.clone());
                        json!({ "id": id, "type": "function", "function": { "name": name, "arguments": args } })
                    })
                    .collect();
                msgs.push(json!({ "role": "assistant", "content": text, "tool_calls": tc }));
            }
            "tool" => {
                let mut o = json!({ "role": "tool", "content": m.content });
                if let Some(id) = pending.pop_front() {
                    o["tool_call_id"] = json!(id);
                }
                msgs.push(o);
            }
            r => msgs.push(json!({ "role": r, "content": m.content })),
        }
    }
    let raw = format!("{{\"messages\":{},\"tools\":{tools_json}}}", Value::Array(msgs));
    let tools = tools::parse_tools(&raw).ok()?;
    Some((raw, tools))
}

/// The chat messages of an example for the model of `support`: the plain messages for an ordinary example; for a function-calling one,
/// what `tools::plan` writes for the same request (the tools in the system block and the history of calls in the format of the family).
/// The tokenizer then wraps them in the turn markers, exactly as it does for a chat.
pub fn render_example(support: &ToolSupport, ex: &Example) -> Result<Vec<ChatMsg>, String> {
    if !has_tools(ex) {
        return Ok(ex.msgs.iter().map(|m| ChatMsg { role: m.role.clone(), content: m.content.clone() }).collect());
    }
    let render_err = |e: &str| crate::errcode::coded("err_lora_tools_render", &[e], format!("A function-calling example cannot be written in the format of this model: {e}"));
    let (raw, _) = openai_body(ex, ex.msgs.len()).ok_or_else(|| render_err("the example is not readable"))?;
    let body: Value = serde_json::from_str(&raw).map_err(|e| render_err(&e.to_string()))?;
    match tools::plan(&body, raw.as_bytes(), support) {
        Ok(p) => Ok(p.messages),
        Err(_) if matches!(support, ToolSupport::No(_)) => Err(crate::errcode::coded(
            "err_lora_tools_family",
            &[],
            "This model's chat format has no function calling in Buriti, so function-calling examples cannot be used with it. Choose a model with function calling (for example a Qwen 2.5 / Qwen 3 or Llama 3.1+ Instruct model) or remove the tools from the data.",
        )),
        Err(e) => Err(render_err(&e)),
    }
}

/// The name of the tool-call family of a model (`hermes`, `llama3`, `mistral`, ...; `none` when it has no function calling).
pub fn family_name(support: &ToolSupport) -> String {
    match support {
        ToolSupport::No(_) => "none".to_string(),
        s => s.describe()["format"].as_str().unwrap_or("unknown").to_string(),
    }
}

/// What the screen and the sample show for a message of the neutral form.
pub fn display_text(content: &str) -> String {
    if let Some(rest) = content.strip_prefix(TOOLS_MARK) {
        let n = serde_json::from_str::<Value>(rest).ok().and_then(|v| v.as_array().map(Vec::len)).unwrap_or(0);
        return format!("[{n} tools]");
    }
    match calls_of(content) {
        Some((text, calls)) => {
            let list: Vec<String> = calls.iter().map(|(_, n, a)| format!("{n}({a})")).collect();
            let head = if text.is_empty() { String::new() } else { format!("{text} ") };
            format!("{head}[call: {}]", list.join("; "))
        }
        None => content.to_string(),
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// The measure
// ---------------------------------------------------------------------------------------------------------------------

/// A call the model should make: the tool and its arguments.
#[derive(Clone, Debug, PartialEq)]
pub struct GoldCall {
    pub name: String,
    pub args: Value,
}

/// One held-out example turned into a question: the request body up to the first assistant turn that calls, the tools, the gold calls.
#[derive(Clone, Debug)]
pub struct Case {
    pub body: Value,
    pub raw: String,
    pub tools: Vec<Tool>,
    pub gold: Vec<GoldCall>,
}

impl Case {
    /// The prompt for the model of `support`, written by the same planner the chat uses (`messages` are what the tokenizer wraps; `fmt` is the
    /// parser of the family, with the schemas it needs).
    pub fn plan(&self, support: &ToolSupport) -> Result<tools::Plan, String> {
        tools::plan(&self.body, self.raw.as_bytes(), support)
    }
}

/// The case of an example: `None` when it has no tools or its first assistant turn does not call a function.
pub fn case_of(ex: &Example) -> Option<Case> {
    if !has_tools(ex) {
        return None;
    }
    let k = ex.msgs.iter().position(|m| m.role == "assistant")?;
    if k < 2 {
        return None;
    }
    let (_, calls) = calls_of(&ex.msgs[k].content)?;
    let gold = calls.into_iter().map(|(_, name, args)| Some(GoldCall { name, args: serde_json::from_str(&args).ok()? })).collect::<Option<Vec<_>>>()?;
    let (raw, tools) = openai_body(ex, k)?;
    let body: Value = serde_json::from_str(&raw).ok()?;
    Some(Case { body, raw, tools, gold })
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct CallScore {
    /// the engine's parser read the text as call(s) of offered tools
    pub parsed: bool,
    /// the called tools are the gold ones, in order
    pub name_ok: bool,
    /// the arguments of every call are a JSON object
    pub args_valid_json: bool,
    /// every call carries the required parameters of its tool
    pub required_ok: bool,
    /// the same tools with the same arguments (compared as JSON values, so the key order does not matter), the same number of calls
    pub exact_match: bool,
}

/// Scores the text a model generated for a case. `parser` is the format of the family AS PLANNED (`Plan::fmt`, with its schemas): the text is
/// read by `tools::parse_output`, the function the chat route uses, so "parsed" means the engine would hand the call to the client. A call to a
/// tool that is not offered, broken JSON, a call cut off by the token limit and plain prose are `parsed = false` (and everything after it false).
/// Extra text around a valid call does not count against it (the engine keeps it as `content`).
pub fn score_call(tools: &[Tool], gold: &[GoldCall], model_output_text: &str, parser: &ToolFormat) -> CallScore {
    let offered: Vec<String> = tools.iter().map(|t| t.name.clone()).collect();
    let mut n = 0usize;
    let mut new_id = || {
        n += 1;
        format!("call_{n}")
    };
    let out = tools::parse_output(parser, model_output_text, &offered, &mut new_id);
    if out.calls.is_empty() || out.error.is_some() {
        return CallScore::default();
    }
    let args: Vec<Option<Value>> = out.calls.iter().map(|c| serde_json::from_str::<Value>(&c.arguments).ok().filter(Value::is_object)).collect();
    let args_valid_json = args.iter().all(Option::is_some);
    let names_equal = out.calls.len() == gold.len() && out.calls.iter().zip(gold).all(|(c, g)| c.name == g.name);
    let required_ok = plant(6)
        || out.calls.iter().zip(&args).all(|(c, a)| {
            let (Some(t), Some(a)) = (tools.iter().find(|t| t.name == c.name), a) else { return false };
            required_of(t).iter().all(|r| a.get(r).is_some())
        });
    let args_equal = out.calls.iter().zip(gold).zip(&args).all(|((_, g), a)| a.as_ref() == Some(&g.args));
    CallScore {
        parsed: true,
        name_ok: plant(7) || names_equal,
        args_valid_json,
        required_ok,
        exact_match: names_equal && (plant(3) || args_equal),
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Summary {
    pub n: usize,
    pub parsed_pct: f64,
    pub name_ok_pct: f64,
    pub required_ok_pct: f64,
    pub exact_pct: f64,
}

fn pct(k: usize, n: usize) -> f64 {
    if n == 0 {
        0.0
    } else {
        (1000.0 * k as f64 / n as f64).round() / 10.0
    }
}

/// Percentages over all the scored examples (one decimal). `required_ok_pct` counts the examples whose call(s) carry the required parameters
/// (an unparsed example is not ok).
pub fn summarize(scores: &[CallScore]) -> Summary {
    let n = scores.len();
    let count = |f: &dyn Fn(&CallScore) -> bool| scores.iter().filter(|s| f(s)).count();
    let exact_den = if plant(10) { count(&|s| s.parsed) } else { n };
    Summary {
        n,
        parsed_pct: pct(count(&|s| s.parsed), n),
        name_ok_pct: pct(count(&|s| s.name_ok), n),
        required_ok_pct: pct(count(&|s| s.parsed && s.required_ok), n),
        exact_pct: pct(count(&|s| s.exact_match), exact_den),
    }
}

impl Summary {
    pub fn to_json(&self) -> Value {
        json!({ "n": self.n, "parsed_pct": self.parsed_pct, "name_ok_pct": self.name_ok_pct, "required_ok_pct": self.required_ok_pct, "exact_pct": self.exact_pct })
    }
    /// A short table for the terminal.
    pub fn table(&self) -> String {
        format!(
            "examples scored      {}\ncall read by engine  {:>5.1}%\ncorrect tool         {:>5.1}%\nrequired arguments   {:>5.1}%\nexact call           {:>5.1}%",
            self.n, self.parsed_pct, self.name_ok_pct, self.required_ok_pct, self.exact_pct
        )
    }
}

/// Cuts a generated text at the first end-of-turn marker the loop of the trainer does not stop at (an `eom` after a Llama 3 call, for example).
pub fn cut_at_stop(text: &str) -> &str {
    let mut end = text.len();
    for m in ["<|eom_id|>", "<|eot_id|>", "<|im_end|>", "<|end|>", "</s>", "<end_of_turn>"] {
        if let Some(p) = text.find(m) {
            end = end.min(p);
        }
    }
    text[..end].trim()
}

#[cfg(test)]
#[path = "lora_tools_tests.rs"]
mod tests;
