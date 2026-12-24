//! A44: the property that coding agents depend on. The rendering of a conversation of n messages must be a PREFIX of the rendering of the
//! same conversation with one more message (append-only), otherwise the KV cache of the earlier request cannot be reused and every turn
//! recomputes the whole history (the vLLM bug of the post that started this, but caused by the template, not by the cache).
//!
//! Every real chat template in `tools/fixtures/templates` is rendered with the interpreter on four conversations (plain, thinking in a
//! `reasoning_content` field, thinking inline in `content`, tool calls with results). Two modes are checked:
//!   A: `render(msgs[..k], no generation prompt)` is a prefix of `render(msgs[..k+1], no generation prompt)` (history is stable);
//!   B: the agent flow: `render(msgs[..=i], generation prompt)` of a request (a user or tool message) is a prefix of the NEXT request
//!      `render(msgs[..=i+2], generation prompt)` (the reply `i+1` in between), which is what the cache of the previous request needs.
//! This is a check on TEXT (the characters the template writes); token boundaries can only make it worse, never better, so a pair that
//! holds here is not a proof of identical ids, and a pair that breaks here breaks for the tokens too.
//!
//! Pairs that do NOT hold are written to the test output (`eprintln`, "PREFIX BREAK ..."), the ones in `KNOWN_BREAKS` are accepted with
//! the reason, every other failure fails the test, so a NEW break shows. The list `KNOWN_BREAKS` was calibrated with the first run
//! (2026-12-23): an entry that no longer breaks is only reported as `STALE`, it does not fail; a new break fails the test.

use super::*;
use crate::native::chat_generic::render_chat_at;
use serde_json::json;

macro_rules! tpl {
    ($n:literal) => {
        include_str!(concat!("../../tools/fixtures/templates/", $n, ".jinja"))
    };
}

const TEMPLATES: &[(&str, &str)] = &[
    ("deepseek-r1-0528", tpl!("deepseek-r1-0528")),
    ("deepseek-r1-llama", tpl!("deepseek-r1-llama")),
    ("deepseek-r1-qwen", tpl!("deepseek-r1-qwen")),
    ("devstral", tpl!("devstral")),
    ("gemma4", tpl!("gemma4")),
    ("gigachat", tpl!("gigachat")),
    ("gptoss", tpl!("gptoss")),
    ("granite3", tpl!("granite-3.1")),
    ("granite4", tpl!("granite-4.2")),
    ("laguna", tpl!("laguna")),
    ("minicpm5", tpl!("minicpm5")),
    ("ministral3", tpl!("ministral3")),
    ("mistral-nemo", tpl!("mistral-nemo")),
    ("mistral-v03", tpl!("mistral-v03")),
    ("phi4mini", tpl!("phi4mini")),
    ("qwen35-official", tpl!("qwen35-official")),
    ("qwen35-ornith", tpl!("qwen35-ornith")),
    ("qwen3vl", tpl!("qwen3vl")),
    ("smollm3", tpl!("smollm3")),
    ("qwen3-coder-30b-a3b", tpl!("qwen3-coder-30b-a3b")),
    ("qwen3-coder-next", tpl!("qwen3-coder-next")),
    ("lfm2-1.2b-hub", tpl!("lfm2-1.2b-hub")),
    ("lfm2.5-1.2b-file", tpl!("lfm2.5-1.2b-file")),
    ("lfm3-1.7b", tpl!("lfm3-1.7b")),
];

/// `(family, case, mode, reason)`; `*` matches any case or mode. CALIBRATED with the first run (2026-12-23, 24 fixture templates): exactly the pairs
/// that broke in that run; every other pair held. A reason that says "cause not analysed" is an observation, not an explanation.
const KNOWN_BREAKS: &[(&str, &str, &str, &str)] = &[
    ("deepseek-r1-llama", "plain", "B", "the generation prompt opens `<think>` and the later request renders that turn with the answer only (the think opening is dropped)"),
    ("deepseek-r1-llama", "think-field", "B", "the generation prompt opens `<think>` and the later request renders that turn with the answer only (the think opening is dropped)"),
    ("deepseek-r1-llama", "think-inline", "B", "the generation prompt opens `<think>` and the later request renders that turn with the answer only (the think opening is dropped)"),
    ("deepseek-r1-llama", "tools", "B", "the generation prompt opens `<think>` and the later request renders that turn with the answer only (the think opening is dropped)"),
    ("gemma4", "think-field", "A", "thinking of earlier turns is stripped, and the tool-call history changes when a turn is added (first run; cause not analysed further)"),
    ("gemma4", "tools", "B", "thinking of earlier turns is stripped, and the tool-call history changes when a turn is added (first run; cause not analysed further)"),
    ("gptoss", "plain", "A", "Harmony: the rendering of the earlier messages changes when a message is appended (first run; analysis channel handling, cause not analysed further)"),
    ("gptoss", "think-field", "A", "Harmony: the rendering of the earlier messages changes when a message is appended (first run; analysis channel handling, cause not analysed further)"),
    ("gptoss", "think-inline", "A", "Harmony: the rendering of the earlier messages changes when a message is appended (first run; analysis channel handling, cause not analysed further)"),
    ("gptoss", "tools", "A", "Harmony: the rendering of the earlier messages changes when a message is appended (first run; analysis channel handling, cause not analysed further)"),
    ("granite4", "plain", "B", "`truncate_history_thinking` rule: thinking of earlier turns is dropped"),
    ("granite4", "think-field", "A", "`truncate_history_thinking` rule: thinking of earlier turns is dropped"),
    ("granite4", "think-field", "B", "`truncate_history_thinking` rule: thinking of earlier turns is dropped"),
    ("granite4", "think-inline", "A", "`truncate_history_thinking` rule: thinking of earlier turns is dropped"),
    ("granite4", "think-inline", "B", "`truncate_history_thinking` rule: thinking of earlier turns is dropped"),
    ("granite4", "tools", "B", "`truncate_history_thinking` rule: thinking of earlier turns is dropped"),
    ("lfm2.5-1.2b-file", "think-inline", "A", "think block stripped from turns before the last user message"),
    ("lfm2.5-1.2b-file", "think-inline", "B", "think block stripped from turns before the last user message"),
    ("lfm3-1.7b", "think-field", "A", "reasoning stripped from turns before the last user message"),
    ("lfm3-1.7b", "think-inline", "A", "reasoning stripped from turns before the last user message"),
    ("mistral-nemo", "plain", "A", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-nemo", "plain", "B", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-nemo", "think-field", "A", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-nemo", "think-field", "B", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-nemo", "think-inline", "A", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-nemo", "think-inline", "B", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-nemo", "tools", "A", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-nemo", "tools", "B", "the system message is written inside the last `[INST]`: a new user turn moves it"),
    ("mistral-v03", "plain", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("mistral-v03", "think-field", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("mistral-v03", "think-inline", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("mistral-v03", "tools", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("phi4mini", "plain", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("phi4mini", "think-field", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("phi4mini", "think-inline", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("phi4mini", "tools", "A", "the rendering of the earlier messages changes when a message is appended (first run; cause not analysed)"),
    ("qwen35-official", "plain", "A", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
    ("qwen35-official", "plain", "B", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
    ("qwen35-official", "think-field", "A", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
    ("qwen35-official", "think-field", "B", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
    ("qwen35-official", "think-inline", "A", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
    ("qwen35-official", "think-inline", "B", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
    ("qwen35-official", "tools", "A", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
    ("qwen35-official", "tools", "B", "think block kept only after the last user query (`loop.index0 > ns.last_query_index`)"),
];

fn broken_is_known(family: &str, case: &str, mode: &str) -> Option<&'static str> {
    KNOWN_BREAKS.iter().find(|(f, c, m, _)| *f == family && (*c == "*" || *c == case) && (*m == "*" || *m == mode)).map(|e| e.3)
}

fn fixed_clock() -> Civil {
    Civil { year: 2026, month: 12, day: 16, hour: 12, minute: 0, second: 0 }
}

/// The conversations: name, messages, tools.
fn conversations() -> Vec<(&'static str, Vec<serde_json::Value>, Option<serde_json::Value>)> {
    let sys = json!({ "role": "system", "content": "You are a careful assistant." });
    let u = |t: &str| json!({ "role": "user", "content": t });
    let a = |t: &str| json!({ "role": "assistant", "content": t });
    let a_field = |t: &str, r: &str| json!({ "role": "assistant", "content": t, "reasoning_content": r });
    let plain = vec![sys.clone(), u("Hello"), a("Hi there!"), u("How are you today?"), a("Fine, thank you."), u("Tell me a short fact."), a("Honey never spoils."), u("Thanks, bye.")];
    let think_field = vec![sys.clone(), u("Hello"), a_field("Hi there!", "The user greets me, I greet back."), u("How are you today?"), a_field("Fine, thank you.", "A polite answer is enough."), u("Tell me a short fact."), a_field("Honey never spoils.", "Pick a well known fact."), u("Thanks, bye.")];
    let inline = |t: &str, r: &str| json!({ "role": "assistant", "content": format!("<think>\n{r}\n</think>\n\n{t}") });
    let think_inline = vec![sys.clone(), u("Hello"), inline("Hi there!", "The user greets me, I greet back."), u("How are you today?"), inline("Fine, thank you.", "A polite answer is enough."), u("Tell me a short fact."), inline("Honey never spoils.", "Pick a well known fact."), u("Thanks, bye.")];
    let call = |id: &str, city: &str| json!({ "role": "assistant", "content": "", "tool_calls": [{ "id": id, "type": "function", "function": { "name": "get_weather", "arguments": format!("{{\"city\":\"{city}\"}}") } }] });
    let tool = |id: &str, t: &str| json!({ "role": "tool", "tool_call_id": id, "name": "get_weather", "content": t });
    let tools_conv = vec![sys, u("What is the weather in Paris?"), call("call_0001", "Paris"), tool("call_0001", "{\"temp_c\": 20}"), a("It is 20 C in Paris."), u("And in London?"), call("call_0002", "London"), tool("call_0002", "{\"temp_c\": 15}"), a("It is 15 C in London."), u("Thanks.")];
    let tools = json!([{ "type": "function", "function": { "name": "get_weather", "description": "Current weather of a city", "parameters": { "type": "object", "properties": { "city": { "type": "string" } }, "required": ["city"] } } }]);
    vec![("plain", plain, None), ("think-field", think_field, None), ("think-inline", think_inline, None), ("tools", tools_conv, Some(tools))]
}

fn render(template: &str, msgs: &[serde_json::Value], tools: Option<&serde_json::Value>, gen: bool) -> Result<String, String> {
    let template = &template.replace("\r\n", "\n");
    let messages = from_json_str(&serde_json::Value::Array(msgs.to_vec()).to_string(), true)?;
    let tools = match tools {
        Some(t) => Some(from_json_str(&t.to_string(), true)?),
        None => None,
    };
    let extra = vec![("enable_thinking".to_string(), Value::Bool(true))];
    let segs = render_chat_at(template, &messages, tools.as_ref(), gen, "<|endoftext|>", "<|im_end|>", &extra, Some(fixed_clock()))?;
    Ok(segs.into_iter().map(|(t, _)| t).collect())
}

/// `None` when `short` is a prefix of `long`, else the description of the first difference.
fn prefix_break(short: &str, long: &str) -> Option<String> {
    if crate::openai::reuse_plant(20) {
        return None; // planted: the checker always says "holds"
    }
    if long.starts_with(short) {
        return None;
    }
    let n = short.chars().zip(long.chars()).take_while(|(x, y)| x == y).count();
    let win = |s: &str| -> String { s.chars().skip(n.saturating_sub(30)).take(70).collect() };
    Some(format!("first difference at char {n} of {}: earlier {:?} / later {:?}", short.chars().count(), win(short), win(long)))
}

struct Outcome {
    family: &'static str,
    case: &'static str,
    mode: &'static str,
    ok: usize,
    errors: usize,
    breaks: Vec<String>,
}

fn check(family: &'static str, template: &str, case: &'static str, msgs: &[serde_json::Value], tools: Option<&serde_json::Value>) -> Vec<Outcome> {
    let mut a = Outcome { family, case, mode: "A", ok: 0, errors: 0, breaks: vec![] };
    let mut b = Outcome { family, case, mode: "B", ok: 0, errors: 0, breaks: vec![] };
    // A: the history is stable when one message is appended
    for k in 1..msgs.len() {
        match (render(template, &msgs[..k], tools, false), render(template, &msgs[..k + 1], tools, false)) {
            (Ok(s), Ok(l)) => match prefix_break(&s, &l) {
                None => a.ok += 1,
                Some(d) => a.breaks.push(format!("{k} -> {} messages: {d}", k + 1)),
            },
            _ => a.errors += 1,
        }
    }
    // B: the next request of an agent keeps the previous request (with its generation prompt) as a prefix
    for i in 0..msgs.len().saturating_sub(2) {
        let role = |j: usize| msgs[j]["role"].as_str().unwrap_or("");
        if !(role(i) == "user" || role(i) == "tool") || role(i + 1) != "assistant" || !(role(i + 2) == "user" || role(i + 2) == "tool") {
            continue;
        }
        match (render(template, &msgs[..=i], tools, true), render(template, &msgs[..=i + 2], tools, true)) {
            (Ok(s), Ok(l)) => match prefix_break(&s, &l) {
                None => b.ok += 1,
                Some(d) => b.breaks.push(format!("request at message {i} -> next request at {}: {d}", i + 2)),
            },
            _ => b.errors += 1,
        }
    }
    vec![a, b]
}

fn run_all() -> Vec<Outcome> {
    let mut all = Vec::new();
    for (family, template) in TEMPLATES {
        for (case, msgs, tools) in conversations() {
            all.extend(check(family, template, case, &msgs, tools.as_ref()));
        }
    }
    all
}

#[test]
fn a44_reuse_chat_prompts_are_append_only_except_the_known_breaks() {
    let all = run_all();
    let mut unexpected = Vec::new();
    let (mut ok, mut errors) = (0usize, 0usize);
    for o in &all {
        ok += o.ok;
        errors += o.errors;
        let known = broken_is_known(o.family, o.case, o.mode);
        for d in &o.breaks {
            eprintln!("PREFIX BREAK {}/{}/{} {}{}", o.family, o.case, o.mode, d, if known.is_some() { " (known)" } else { "" });
        }
        if o.breaks.is_empty() {
            if let Some(why) = known {
                eprintln!("PREFIX STALE {}/{}/{}: listed in KNOWN_BREAKS ({why}) but it held in this run", o.family, o.case, o.mode);
            }
        } else if known.is_none() {
            unexpected.push(format!("{}/{}/{}: {} of {} pairs break; first: {}", o.family, o.case, o.mode, o.breaks.len(), o.breaks.len() + o.ok, o.breaks[0]));
        }
        if o.errors > 0 {
            eprintln!("PREFIX ERRORS {}/{}/{}: {} pair(s) the template refused to render (not counted)", o.family, o.case, o.mode, o.errors);
        }
    }
    assert!(ok >= 200, "the check must actually compare prompts ({ok} pairs held, {errors} could not be rendered)");
    assert!(unexpected.is_empty(), "NEW prefix breaks (the earlier request can no longer be reused):\n{}", unexpected.join("\n"));
}

/// Every entry of the allowlist names a real template and a real case and gives a reason.
#[test]
fn a44_reuse_known_breaks_name_real_families() {
    let cases: Vec<&str> = conversations().iter().map(|c| c.0).collect();
    for (f, c, m, why) in KNOWN_BREAKS {
        assert!(TEMPLATES.iter().any(|(n, _)| n == f), "{f} is not a template of the table");
        assert!(*c == "*" || cases.contains(c), "{f}: unknown case {c}");
        assert!(matches!(*m, "*" | "A" | "B"), "{f}: unknown mode {m}");
        assert!(!why.trim().is_empty(), "{f}/{c}/{m}: a known break needs its reason");
    }
}

/// Teeth: the checker accepts an append-only template and rejects one that rewrites the history (planted id 20 makes it accept both).
#[test]
fn a44_reuse_prefix_checker_has_teeth() {
    let msgs: Vec<serde_json::Value> = vec![json!({ "role": "user", "content": "a" }), json!({ "role": "assistant", "content": "b" }), json!({ "role": "user", "content": "c" })];
    let stable = "{% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";
    let unstable = "{% for m in messages %}<{{ m.role }}:{{ messages | length }}>{{ m.content }}{% endfor %}";
    let held = |t: &str| {
        (1..msgs.len()).all(|k| prefix_break(&render(t, &msgs[..k], None, false).unwrap(), &render(t, &msgs[..k + 1], None, false).unwrap()).is_none())
    };
    assert!(held(stable), "an append-only template must pass");
    assert!(!held(unstable), "a template that writes the message count into every turn must fail");
}
