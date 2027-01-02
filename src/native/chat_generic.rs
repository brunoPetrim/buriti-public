//! The generic chat path (ROADMAP-PERFORMANCE P9 / item 122): renders the `tokenizer.chat_template` string of a GGUF with the Jinja
//! interpreter of `src/jinja`, so a model whose chat format has NO hand-written builder can chat on the first day.
//!
//! It is a FALLBACK and strictly additive. `Tokenizer::from_gguf` first tries every hand-written family exactly as before; only when it
//! refuses the file for a chat-format reason (`err_chat_template`, `err_sp_arch`, a missing turn token) does it retry in generic mode
//! (`Tokenizer::generic`), and only when the template parses and renders a dry-run conversation. `BURITI_NO_GENERIC_CHAT=1` switches the
//! fallback off. The output of every existing family is untouched.
//!
//! What llama.cpp does that this path copies: `trim_blocks` + `lstrip_blocks`; the template variables `messages`, `tools`,
//! `add_generation_prompt`, `bos_token`, `eos_token` and the extra ones the caller passes (`enable_thinking`, ...); tool-call
//! `arguments` strings parsed into objects (the fixtures of Qwen3.5 and Qwen3-VL show llama.cpp does it); typed content (a list of
//! `{type: text, text: ...}` parts) when a probe shows the template cannot read a plain string; a leading BOS text that is replaced by
//! the real BOS token; the system role folded into the first user message when the template refuses it, and the printing of lists, objects and none
//! (D462). Tool calls (a34): `tools::generic` carries the request's `tools` and every message that has more than role and text to this render
//! (`decode_msgs`); the recordings in `tools/fixtures/tool-prompts` prove that llama.cpp rewrites NOTHING else (a template without tool support ignores
//! `tools`, the `tool` role is written by the template), so nothing else is copied. The parsed template is cached per thread (`parsed`).
//!
//! User text never becomes a special token: the renderer returns the output as `(text, is_data)` pieces; the tokenizer parses special
//! tokens only in the pieces that are NOT data.

use std::cell::RefCell;
use std::rc::Rc;

use crate::engine::ChatMsg;
use crate::jinja::{from_json_str, plant, Civil, Dict, JStr, RenderOptions, Template, Value};
use crate::tools::generic::{plant_j122, MSG_ROLE, TOOLS_ROLE};

/// Output pieces: `(text, is_data)`. Data pieces came from the caller (messages, tool definitions, argument values).
pub(crate) type Segments = Vec<(String, bool)>;

/// True when the generic fallback is allowed (`BURITI_NO_GENERIC_CHAT=1` turns it off, for diagnosis).
pub(crate) fn enabled() -> bool {
    std::env::var_os("BURITI_NO_GENERIC_CHAT").is_none()
}

static FORCED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// A35-DECIDE: the setting `chat_template = "generic"` (set by a named model, `named_models.rs`) makes `Tokenizer::from_gguf` try the generic Jinja path
/// FIRST for a file whose template the interpreter can run; a file it cannot run keeps the hand-written format. Written by the own engine's `start`.
pub(crate) fn set_forced(on: bool) {
    FORCED.store(on, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn forced() -> bool {
    enabled() && FORCED.load(std::sync::atomic::Ordering::SeqCst)
}

/// True when `err` (the error of the hand-written path) is a chat-format refusal that the generic path may rescue.
pub(crate) fn applies(err: &str) -> bool {
    if !enabled() {
        return false;
    }
    match crate::errcode::code_of(err).as_deref() {
        Some("err_chat_template") | Some("err_sp_arch") => true,
        _ => err.contains("the model chat format is not recognised"),
    }
}

/// DeepSeek-style templates (full-width bars in the role tags) keep the refusal of the hand-written path: that path pairs the template with
/// the pre-tokenizer it was trained with and refuses every other pairing ("not guessed"). Every other template without a hand-written
/// format may go generic.
const DEEPSEEK_TAGS: [&str; 2] = ["\u{ff5c}User\u{ff5c}", "\u{ff5c}System\u{ff5c}"];

pub(crate) fn template_is_open_to_generic(tmpl: &str) -> bool {
    !tmpl.trim().is_empty() && !DEEPSEEK_TAGS.iter().any(|t| tmpl.contains(t))
}

fn dict_of(pairs: Vec<(&str, Value)>) -> Value {
    let mut d = Dict::new();
    for (k, v) in pairs {
        d.set_lit(k, v);
    }
    Value::dict(d)
}

/// `[{role, content}]` from the engine's chat messages (both strings are DATA).
pub(crate) fn chat_msgs_value(msgs: &[ChatMsg]) -> Value {
    Value::list(msgs.iter().map(|m| dict_of(vec![("role", Value::data(&m.role)), ("content", Value::data(&m.content))])).collect())
}

/// The messages and the tools of a request that went through `tools::generic::render` (a34): a `ChatMsg` with the internal role `MSG_ROLE` holds one whole OpenAI
/// message as JSON (key order kept, every string DATA), the one with `TOOLS_ROLE` the `tools` array; any other message is `{role, content}` as before. A carrier whose
/// text is not valid JSON (it cannot come from the API; a context policy that cut it) is read as an ordinary text message, never as an error.
pub(crate) fn decode_msgs(msgs: &[ChatMsg]) -> (Value, Option<Value>) {
    let mut list: Vec<Value> = Vec::with_capacity(msgs.len());
    let mut tools: Option<Value> = None;
    for m in msgs {
        if m.role == TOOLS_ROLE {
            if let (Ok(v @ Value::List(_)), false) = (from_json_str(&m.content, true), plant_j122(2)) {
                tools = Some(v);
            }
        } else if m.role == MSG_ROLE {
            match from_json_str(&m.content, true) {
                Ok(v @ Value::Dict(_)) => list.push(v),
                _ => list.push(dict_of(vec![("role", Value::lit("user")), ("content", Value::data(&m.content))])),
            }
        } else {
            list.push(dict_of(vec![("role", Value::data(&m.role)), ("content", Value::data(&m.content))]));
        }
    }
    (Value::list(list), tools)
}

thread_local! {
    /// The parsed templates of this thread, most recent last (a34). `Template` holds `Rc` values, so it is not `Send` and the cache is per thread: another thread parses
    /// once for itself (a parse takes microseconds next to the model; a mutex around a shared cache would buy nothing). The KEY IS THE WHOLE TEMPLATE TEXT: a new model
    /// (or any edit) is a different key, so there is nothing to invalidate; a few slots serve the resident models.
    static PARSED: RefCell<Vec<(String, Rc<Template>)>> = const { RefCell::new(Vec::new()) };
}
const PARSED_SLOTS: usize = 4;

fn parsed(template: &str) -> Result<Rc<Template>, String> {
    PARSED.with(|c| {
        let mut c = c.borrow_mut();
        let hit = if plant_j122(1) { c.iter().position(|(k, _)| k.len() == template.len()) } else { c.iter().position(|(k, _)| k == template) };
        if let Some(pos) = hit {
            let entry = c.remove(pos);
            let t = entry.1.clone();
            c.push(entry);
            return Ok(t);
        }
        let t = Rc::new(Template::parse(template).map_err(|e| e.to_coded())?);
        if c.len() >= PARSED_SLOTS {
            c.remove(0);
        }
        c.push((template.to_string(), t.clone()));
        Ok(t)
    })
}

/// The templates this thread has cached, oldest first (tests).
#[cfg(test)]
pub(crate) fn parsed_cache_keys() -> Vec<String> {
    PARSED.with(|c| c.borrow().iter().map(|(k, _)| k.clone()).collect())
}

fn normalise_content(v: &Value, typed: bool) -> Value {
    match v {
        Value::Str(s) if typed => Value::list(vec![dict_of(vec![("type", Value::lit("text")), ("text", Value::Str(s.clone()))])]),
        Value::List(parts) if !typed => {
            // llama.cpp joins the text parts with a newline when the template does not take typed content
            let parts = parts.borrow();
            let mut out = JStr::default();
            let mut all_text = true;
            for (i, p) in parts.iter().enumerate() {
                let mut ok = false;
                if let Value::Dict(d) = p {
                    let d = d.borrow();
                    if let (Some(Value::Str(t)), Some(Value::Str(x))) = (d.get("type"), d.get("text")) {
                        if t.text == "text" {
                            if i > 0 {
                                out.push_lit("\n");
                            }
                            out.push(x);
                            ok = true;
                        }
                    }
                }
                if !ok {
                    all_text = false;
                    break;
                }
            }
            if all_text && !parts.is_empty() {
                Value::Str(out)
            } else {
                v.clone()
            }
        }
        other => other.clone(),
    }
}

/// `tool_calls[].function.arguments` as a JSON string becomes the object it spells (an invalid string stays a string).
fn normalise_tool_calls(v: &Value) -> Value {
    let calls = match v {
        Value::List(l) => l.borrow().clone(),
        other => return other.clone(),
    };
    let mut out: Vec<Value> = Vec::with_capacity(calls.len());
    for c in calls {
        let dict_opt: Option<Dict> = if let Value::Dict(d) = &c { Some(d.borrow().clone()) } else { None };
        let d = match dict_opt {
            Some(d) => d,
            None => {
                out.push(c);
                continue;
            }
        };
        let mut nd = Dict::new();
        for (k, x) in d.items.iter() {
            if k.text == "function" {
                if let Value::Dict(f) = x {
                    let mut fd = f.borrow().clone();
                    let parsed = match fd.get("arguments") {
                        Some(Value::Str(s)) => match from_json_str(&s.text, true) {
                            Ok(obj @ Value::Dict(_)) => Some(obj),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(obj) = parsed {
                        fd.set_lit("arguments", obj);
                    }
                    nd.set(k.clone(), Value::dict(fd));
                    continue;
                }
            }
            nd.set(k.clone(), x.clone());
        }
        out.push(Value::dict(nd));
    }
    Value::list(out)
}

fn normalise_messages(messages: &Value, typed: bool) -> Value {
    let list = match messages {
        Value::List(l) => l.borrow().clone(),
        other => return other.clone(),
    };
    let mut out: Vec<Value> = Vec::with_capacity(list.len());
    for m in list {
        let dict_opt: Option<Dict> = if let Value::Dict(d) = &m { Some(d.borrow().clone()) } else { None };
        let d = match dict_opt {
            Some(d) => d,
            None => {
                out.push(m);
                continue;
            }
        };
        let mut nd = Dict::new();
        for (k, v) in d.items.iter() {
            let nv = match k.text.as_str() {
                "content" => normalise_content(v, typed),
                "tool_calls" => normalise_tool_calls(v),
                _ => v.clone(),
            };
            nd.set(k.clone(), nv);
        }
        out.push(Value::dict(nd));
    }
    Value::list(out)
}

/// Earlier answers `<think>why</think>answer` (how the program keeps them) become `reasoning_content` = why and `content` = answer.
fn split_thinking(messages: &Value) -> Value {
    let Value::List(l) = messages else { return messages.clone() };
    let split = |m: &Value| -> Value {
        let Value::Dict(d) = m else { return m.clone() };
        let d = d.borrow();
        let text = |k: &str| d.items.iter().find(|(n, _)| n.text == k).and_then(|(_, v)| if let Value::Str(s) = v { Some(s.text.to_string()) } else { None });
        let (Some("assistant"), Some(content), None) = (text("role").as_deref(), text("content"), text("reasoning_content")) else { return m.clone() };
        let Some((why, answer)) = content.trim_start().strip_prefix("<think>").and_then(|r| r.split_once("</think>")) else { return m.clone() };
        let mut nd = Dict::new();
        for (k, v) in d.items.iter().filter(|(k, _)| k.text != "content") {
            nd.set(k.clone(), v.clone());
        }
        if let Value::Dict(extra) = dict_of(vec![("reasoning_content", Value::data(why.trim())), ("content", Value::data(answer.trim_start()))]) {
            for (k, v) in extra.borrow().items.iter() {
                nd.set(k.clone(), v.clone());
            }
        }
        Value::dict(nd)
    };
    Value::list(l.borrow().iter().map(split).collect())
}

/// K2-Horizon (0.9.14): an earlier answer the program keeps as `<think>why</think>answer` (or `why</think>answer`, as it is streamed after a prompt
/// that opened the block) becomes `reasoning_content` = why and `content` = answer, cut by the rule of the template (`model::k2h::split_history`);
/// the template writes the block back with the marks of the model. A message that already carries its reasoning in a field the template reads, or
/// whose text has no closing tag, is left as it is (the template then reads the marks of the model inside the content, as before).
fn k2_history(messages: &Value) -> Value {
    let Value::List(l) = messages else { return messages.clone() };
    let split = |m: &Value| -> Value {
        let Value::Dict(d) = m else { return m.clone() };
        let d = d.borrow();
        let text = |k: &str| d.items.iter().find(|(n, _)| n.text == k).and_then(|(_, v)| if let Value::Str(s) = v { Some(s.text.to_string()) } else { None });
        if text("role").as_deref() != Some("assistant") || d.items.iter().any(|(n, _)| matches!(n.text.as_str(), "think" | "think_fast" | "think_faster" | "reasoning_content" | "reasoning")) {
            return m.clone();
        }
        let Some(content) = text("content") else { return m.clone() };
        let Some((why, answer)) = super::model::k2h::split_history(&content) else { return m.clone() };
        let mut nd = Dict::new();
        for (k, v) in d.items.iter().filter(|(k, _)| k.text != "content") {
            nd.set(k.clone(), v.clone());
        }
        if let Value::Dict(extra) = dict_of(vec![("reasoning_content", Value::data(why)), ("content", Value::data(answer))]) {
            for (k, v) in extra.borrow().items.iter() {
                nd.set(k.clone(), v.clone());
            }
        }
        Value::dict(nd)
    };
    Value::list(l.borrow().iter().map(split).collect())
}

fn render_text(tpl: &Template, vars: &[(String, Value)], opts: &RenderOptions) -> String {
    match tpl.render(vars, opts) {
        Ok(s) => s.text,
        Err(_) => String::new(),
    }
}

/// minja's `requires_typed_content` probe: the template cannot read a plain string but reads a list of text parts.
fn requires_typed_content(tpl: &Template, base: &[(String, Value)], opts: &RenderOptions) -> bool {
    let plain = Value::list(vec![dict_of(vec![("role", Value::lit("user")), ("content", Value::lit("Hey"))])]);
    let typed = Value::list(vec![dict_of(vec![
        ("role", Value::lit("user")),
        ("content", Value::list(vec![dict_of(vec![("type", Value::lit("text")), ("text", Value::lit("Hey"))])])),
    ])]);
    let mut v1 = base.to_vec();
    v1.push(("messages".to_string(), plain));
    let mut v2 = base.to_vec();
    v2.push(("messages".to_string(), typed));
    !render_text(tpl, &v1, opts).contains("Hey") && render_text(tpl, &v2, opts).contains("Hey")
}

/// minja's `supports_system_role` probe: a system message must show in the rendered text (a template that raises, or that drops it, does not support it).
fn supports_system_role(tpl: &Template, base: &[(String, Value)], opts: &RenderOptions, typed: bool) -> bool {
    let text = |t: &str| if typed { Value::list(vec![dict_of(vec![("type", Value::lit("text")), ("text", Value::lit(t))])]) } else { Value::lit(t) };
    let probe = Value::list(vec![dict_of(vec![("role", Value::lit("system")), ("content", text("<System Needle>"))]), dict_of(vec![("role", Value::lit("user")), ("content", text("Hey"))])]);
    let mut v = base.to_vec();
    v.push(("messages".to_string(), probe));
    plant(17) || render_text(tpl, &v, opts).contains("<System Needle>")
}

/// llama.cpp's polyfill for a template without a system role (minja `polyfill_system_role`, recorded with b13526 on Mistral v0.3: `S` and
/// `hi` become `S\nhi`): system messages are joined with a newline and put in front of the next user message; a system message followed by
/// anything else becomes a user message of its own. Only text content is folded.
fn fold_system(messages: &Value) -> Value {
    let list = match messages {
        Value::List(l) => l.borrow().clone(),
        other => return other.clone(),
    };
    let role_of = |m: &Value| -> Option<String> {
        if let Value::Dict(d) = m {
            if let Some(Value::Str(r)) = d.borrow().get("role") {
                return Some(r.text.clone());
            }
        }
        None
    };
    let content_of = |m: &Value| -> Option<JStr> {
        if let Value::Dict(d) = m {
            if let Some(Value::Str(c)) = d.borrow().get("content") {
                return Some(c.clone());
            }
        }
        None
    };
    let with_content = |m: &Value, c: JStr, role: Option<&str>| -> Value {
        let mut nd = Dict::new();
        if let Value::Dict(d) = m {
            for (k, v) in d.borrow().items.iter() {
                let nv = if k.text == "content" {
                    Value::Str(c.clone())
                } else if k.text == "role" && role.is_some() {
                    Value::lit(role.unwrap())
                } else {
                    v.clone()
                };
                nd.set(k.clone(), nv);
            }
        }
        Value::dict(nd)
    };
    let mut out: Vec<Value> = Vec::with_capacity(list.len());
    let mut pending: Option<(Value, JStr)> = None; // the first system message (for its keys) and the joined text
    for m in &list {
        let role = role_of(m);
        match (role.as_deref(), content_of(m)) {
            (Some("system"), Some(c)) => match pending.as_mut() {
                Some((_, acc)) => {
                    acc.push_lit(if plant(16) { "\n\n" } else { "\n" });
                    acc.push(&c);
                }
                None => pending = Some((m.clone(), c)),
            },
            (Some("user"), Some(c)) if pending.is_some() => {
                let (_, mut acc) = pending.take().unwrap();
                acc.push_lit(if plant(16) { "\n\n" } else { "\n" });
                acc.push(&c);
                out.push(with_content(m, acc, None));
            }
            _ => {
                if let Some((sm, acc)) = pending.take() {
                    out.push(with_content(&sm, acc, Some("user")));
                }
                out.push(m.clone());
            }
        }
    }
    if let Some((sm, acc)) = pending.take() {
        out.push(with_content(&sm, acc, Some("user")));
    }
    Value::list(out)
}

/// Renders the chat template of a GGUF. `messages` and `tools` are interpreter values (build them with `chat_msgs_value` or
/// `jinja::from_json_str(.., true)`, which keeps the order of the client's keys); `extra_vars` are more template variables
/// (`enable_thinking`, `reasoning_effort`, ...). Errors are the project's coded strings (`err_chat_jinja`, `err_chat_raised`,
/// `err_chat_limit`).
pub(crate) fn render_chat(template: &str, messages: &Value, tools: Option<&Value>, add_generation_prompt: bool, bos: &str, eos: &str, extra_vars: &[(String, Value)]) -> Result<Segments, String> {
    render_chat_at(template, messages, tools, add_generation_prompt, bos, eos, extra_vars, None)
}

/// `render_chat` with an injected clock for `strftime_now` (`None` = the system clock in UTC).
#[allow(clippy::too_many_arguments)]
pub(crate) fn render_chat_at(template: &str, messages: &Value, tools: Option<&Value>, add_generation_prompt: bool, bos: &str, eos: &str, extra_vars: &[(String, Value)], now: Option<Civil>) -> Result<Segments, String> {
    let tpl = parsed(template)?;
    let opts = RenderOptions { now, llama_print: true, ..RenderOptions::default() };
    let mut vars: Vec<(String, Value)> = vec![
        ("bos_token".to_string(), Value::lit(bos)),
        ("eos_token".to_string(), Value::lit(eos)),
        ("add_generation_prompt".to_string(), Value::Bool(add_generation_prompt)),
        ("tools".to_string(), tools.cloned().unwrap_or(Value::None)),
    ];
    for (k, v) in extra_vars {
        vars.retain(|(n, _)| n != k);
        vars.push((k.clone(), v.clone()));
    }
    let typed = requires_typed_content(&tpl, &vars, &opts);
    let folded = if supports_system_role(&tpl, &vars, &opts, typed) { messages.clone() } else { fold_system(messages) };
    vars.push(("messages".to_string(), normalise_messages(&folded, typed)));
    let out = tpl.render(&vars, &opts).map_err(|e| e.to_coded())?;
    Ok(out.segments())
}

/// What a `Tokenizer` keeps to render the chat in generic mode. Only strings: the parsed template holds `Rc` values (not `Send`), so it lives in the thread-local
/// cache of `parsed` and is parsed again only when a thread meets a template for the first time.
pub(crate) struct GenericChat {
    template: String,
    pub(crate) bos_text: Option<String>,
    pub(crate) bos_id: Option<u32>,
    eos_text: String,
}

impl GenericChat {
    /// Fails (so the caller keeps the original refusal) when the template is empty, does not parse, or cannot render a one-message chat
    /// that contains the message text.
    pub(crate) fn new(template: &str, bos_id: Option<u32>, bos_text: Option<String>, eos_text: String) -> Result<GenericChat, String> {
        if template.trim().is_empty() {
            return Err("the file has no chat template".to_string());
        }
        let gc = GenericChat { template: template.to_string(), bos_text, bos_id, eos_text };
        let probe = [ChatMsg { role: "user".to_string(), content: "Hello".to_string() }];
        let pieces = gc.render(&probe, true, None, None)?;
        let all: String = pieces.iter().map(|(t, _)| t.as_str()).collect();
        if !all.contains("Hello") {
            return Err("the chat template rendered a chat without the message text".to_string());
        }
        eprintln!("[native] chat template: generic (jinja)");
        Ok(gc)
    }

    pub(crate) fn render(&self, msgs: &[ChatMsg], thinking: bool, effort: Option<&str>, now: Option<Civil>) -> Result<Segments, String> {
        self.render_opts(msgs, thinking, false, effort, now)
    }

    /// `truncate` = the template variable `truncate_history_thinking` (Nemotron 3 Nano). Always written when the template reads it: the default
    /// of the file is true, llama.cpp b13683 renders false (compared with `/apply-template` on the real file, 2026-12-29), so false is ours too.
    pub(crate) fn render_opts(&self, msgs: &[ChatMsg], thinking: bool, truncate: bool, effort: Option<&str>, now: Option<Civil>) -> Result<Segments, String> {
        let (messages, tools) = decode_msgs(msgs);
        let mut extra = vec![("enable_thinking".to_string(), Value::Bool(thinking))];
        if self.template.contains("truncate_history_thinking") && !trunc_plant(1) {
            extra.push(("truncate_history_thinking".to_string(), Value::Bool(truncate)));
        }
        // Mistral 5 (a66): thinking is a separate field of the message, and the effort is one of three words (anything else would make the template refuse the chat)
        let messages = if self.template.contains("'[THINK]'") { split_thinking(&messages) } else { messages };
        // Quark (a76): its template builds the turn tags from the role name (`turn(role | upper, ..)` gives `[USER]`, ONE special token in llama.cpp, which
        // tokenizes the whole rendered text). A role that is one of the template's fixed names is template text there; the content stays user text.
        let messages = if super::model::quark::tags_from_roles(&self.template) { super::model::quark::roles_as_template_text(&messages) } else { messages };
        if let (Some(e @ ("low" | "high" | "max")), true) = (effort, self.template.contains("['low', 'high', 'max']")) {
            extra.push(("reasoning_effort".to_string(), Value::lit(e)));
        }
        // K2-Horizon (0.9.14): the thinking of an earlier answer is kept by the program between the plain think tags, and the template reads
        // `reasoning_effort` with three words of its own (high, medium, low) and raises on any other, so no other word is passed
        let k2 = super::model::k2h::is_template(&self.template);
        let messages = if k2 { k2_history(&messages) } else { messages };
        if let (Some(e), true) = (effort.filter(|e| super::model::k2h::EFFORTS.iter().any(|w| w == e)), k2 && super::model::k2h::template_reads_effort(&self.template)) {
            extra.push(("reasoning_effort".to_string(), Value::lit(e)));
        }
        render_chat_at(&self.template, &messages, tools.as_ref(), true, self.bos_text.as_deref().unwrap_or(""), &self.eos_text, &extra, now)
    }

    /// The template text has this word (what the tokenizer asks to know which switches a generic template reads).
    pub(crate) fn reads(&self, word: &str) -> bool {
        self.template.contains(word)
    }

    /// The template takes the reasoning effort of a request (K2-Horizon: high, medium, low).
    pub(crate) fn reads_effort(&self) -> bool {
        super::model::k2h::template_reads_effort(&self.template)
    }
}

/// Planted defect (tests only, `BURITI_PLANT_A72_TRUNC=1`): the variable is left to the default of the file.
#[cfg(test)]
fn trunc_plant(n: u32) -> bool {
    static P: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A72_TRUNC").ok().and_then(|v| v.parse().ok())) == Some(n)
}
#[cfg(not(test))]
fn trunc_plant(_n: u32) -> bool {
    false
}
