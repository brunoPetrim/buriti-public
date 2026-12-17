//! Tests of `deepseek.rs`: the parsers (DeepSeek-R1-0528 and GigaChat), the streaming opener, the TypeScript renderer of GigaChat, the wiring. The prompt
//! comparison with llama.cpp (fixtures) needs a tokenizer and lives in `src/native/ds_tools_tests.rs`. Teeth: `BURITI_PLANT_TOOLS=<n>` (70..79) plants one defect
//! in the code; the normal tests then FAIL and `planted_defects_are_caught` states which check must report it. Run one value per process from the compiled test
//! executable (`BURITI_PLANT_TOOLS=71 buriti-xxxx.exe deepseek`).

use super::*;
use crate::tools::{parse_output, plan, ToolChoice, ToolFormat, ToolStream, ToolSupport};
use serde_json::Value;

const BODY: &str = r#"{"messages":[{"role":"user","content":"x"}],"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},{"type":"function","function":{"name":"plan_trip","parameters":{"type":"object","properties":{"stops":{"type":"array","items":{"type":"string"}},"options":{"type":"object"},"budget":{"type":"number"},"note":{"type":["string","null"]}},"required":["stops"]}}},{"type":"function","function":{"name":"now"}}]}"#;

fn ids() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

fn plan_of(f: ToolFormat) -> crate::tools::Plan {
    let body: Value = serde_json::from_str(BODY).unwrap();
    plan(&body, BODY.as_bytes(), &ToolSupport::Yes(f)).unwrap()
}

fn r1() -> (ToolFormat, Vec<String>) {
    let p = plan_of(ToolFormat::DeepSeek { schemas: vec![] });
    (p.fmt, p.offered)
}

fn giga() -> (ToolFormat, Vec<String>) {
    let p = plan_of(ToolFormat::GigaChat { schemas: vec![] });
    (p.fmt, p.offered)
}

fn parse(f: &(ToolFormat, Vec<String>), text: &str) -> Outcome {
    parse_output(&f.0, text, &f.1, &mut ids())
}

fn call_text(name: &str, args: &str) -> String {
    format!("{CALL_BEGIN}function{SEP}{name}\n```json\n{args}\n```{CALL_END}")
}

fn block(calls: &[String]) -> String {
    format!("{CALLS_BEGIN}{}{CALLS_END}", calls.join("\n"))
}

fn giga_text(body: &str) -> String {
    format!("{FUNCTION_CALL}{body}{GIGA_MESSAGE_SEP}\n\n")
}

// ---------------------------------------------------------------- the characters of the special tokens

/// The markers are written with escapes (never typed): every one must be a substring of the template text of the real file, and so must the fixed header pieces.
#[test]
fn the_markers_are_the_characters_of_the_template() {
    let t = include_str!("../../tools/fixtures/templates/deepseek-r1-0528.jinja");
    for m in R1_MARKERS {
        assert!(t.contains(m), "{m:?} is not in the template");
        assert!(m.contains('\u{FF5C}') && m.contains('\u{2581}'), "{m:?}");
    }
    // the fixed header, piece by piece as the Jinja concatenates it (the special tokens inside the pieces are the constants above)
    let header = r1_tools_header();
    for piece in ["You are a helpful assistant with tool calling capabilities. ", "When a tool call is needed, you MUST use the following format to issue the call:\n", "Make sure the JSON is valid.", "## Tools\n\n### Function\n\nYou have the following functions available:\n\n"] {
        assert!(header.contains(piece), "{piece:?}");
    }
    assert!(header.contains(&format!("{CALLS_BEGIN}{CALL_BEGIN}function{SEP}FUNCTION_NAME\n")) && header.ends_with("available:\n\n"));
    let g = include_str!("../../tools/fixtures/templates/gigachat.jinja");
    assert!(g.contains(FUNCTION_CALL) && g.contains(GIGA_MESSAGE_SEP) && g.contains(GIGA_TOOLS_ROLE));
}

/// The bit layout of `XmlParam::kinds` is the one of `xml.rs` (the parser here has its own copy of the constants).
#[test]
fn the_type_bits_are_the_ones_of_the_xml_schema() {
    let tools = crate::tools::parse_tools(BODY).unwrap();
    let get = |n: &str| crate::tools::xml::schema_of(tools.iter().find(|t| t.name == n).unwrap());
    let w = get("get_weather");
    assert_eq!(w.params.iter().find(|p| p.name == "city").unwrap().kinds, STR);
    assert_eq!(w.params.iter().find(|p| p.name == "days").unwrap().kinds, INT);
    let p = get("plan_trip");
    let k = |n: &str| p.params.iter().find(|x| x.name == n).unwrap().kinds;
    assert_eq!((k("stops"), k("options"), k("budget"), k("note")), (ARR, OBJ, NUM, STR | NULL));
    assert_eq!(BOOL, 8);
}

// ---------------------------------------------------------------- DeepSeek-R1-0528 parser

#[test]
fn r1_reads_one_and_several_calls() {
    let f = r1();
    let o = parse(&f, &format!("Let me check.\n{}", block(&[call_text("get_weather", r#"{"city": "Paris", "days": 2}"#)])));
    assert_eq!(o.error, None);
    assert_eq!(o.content.as_deref(), Some("Let me check."));
    assert_eq!(o.calls.len(), 1);
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str()), ("get_weather", r#"{"city":"Paris","days":2}"#));
    // two calls (a newline between them, as the template writes them), no text, nothing else
    let o = parse(&f, &block(&[call_text("get_weather", r#"{"city": "Paris"}"#), call_text("plan_trip", r#"{"stops": ["A", "B"], "options": {"fast": true}, "budget": 12.5, "note": null}"#)]));
    assert_eq!(o.error, None);
    assert_eq!(o.content, None);
    assert_eq!(o.calls.iter().map(|c| c.name.as_str()).collect::<Vec<_>>(), ["get_weather", "plan_trip"]);
    assert_eq!(o.calls[1].arguments, r#"{"stops":["A","B"],"options":{"fast":true},"budget":12.5,"note":null}"#);
    assert_ne!(o.calls[0].id, o.calls[1].id);
    // the reasoning before the call stays content; a call without arguments for a function that takes none
    let o = parse(&f, &format!("<think>I need the time.</think>\n\n{}", block(&[call_text("now", "{}")])));
    assert_eq!(o.error, None);
    assert_eq!(o.content.as_deref(), Some("<think>I need the time.</think>"));
    assert_eq!(o.calls[0].arguments, "{}");
}

#[test]
fn r1_tolerates_a_missing_calls_end_and_a_missing_calls_begin_and_keeps_the_text_after_the_calls() {
    let f = r1();
    let one = call_text("get_weather", r#"{"city": "Paris"}"#);
    // the generation stopped right after the last call
    let o = parse(&f, &format!("{CALLS_BEGIN}{one}"));
    assert!(o.error.is_none() && o.calls.len() == 1 && o.content.is_none(), "{o:?}");
    // the model left out `calls_begin`
    let o = parse(&f, &one);
    assert!(o.error.is_none() && o.calls.len() == 1, "{o:?}");
    // text after the calls
    let o = parse(&f, &format!("{CALLS_BEGIN}{one}{CALLS_END}\nDone."));
    assert_eq!(o.content.as_deref(), Some("Done."));
    assert_eq!(o.calls.len(), 1);
    // an answer without the markers is plain text, untouched
    let o = parse(&f, "It is 12 degrees in Paris.");
    assert_eq!((o.content.as_deref(), o.calls.len(), o.error.as_deref()), (Some("It is 12 degrees in Paris."), 0, None));
}

/// The cases that must be refused (all or nothing: the raw text comes back as content with an error). Returns the names of the cases that were NOT refused.
fn r1_not_refused() -> Vec<String> {
    let f = r1();
    let cut = format!("{CALLS_BEGIN}{CALL_BEGIN}function{SEP}get_weather\n```json\n{{\"city\": \"Paris\"}}\n");
    let cases: Vec<(&str, String)> = vec![
        ("unknown function", block(&[call_text("delete_all", "{}")])),
        ("undeclared parameter", block(&[call_text("get_weather", r#"{"city": "Paris", "zip": 1}"#)])),
        ("missing required parameter", block(&[call_text("get_weather", r#"{"days": 2}"#)])),
        ("string for an integer", block(&[call_text("get_weather", r#"{"city": "Paris", "days": "2"}"#)])),
        ("number for a string", block(&[call_text("get_weather", r#"{"city": 3}"#)])),
        ("float for an integer", block(&[call_text("get_weather", r#"{"city": "Paris", "days": 1.5}"#)])),
        ("invalid JSON", block(&[call_text("get_weather", r#"{"city": "Paris""#)])),
        ("arguments are not an object", block(&[call_text("get_weather", "[1]")])),
        ("empty arguments", block(&[call_text("get_weather", "")])),
        ("repeated parameter", block(&[call_text("get_weather", r#"{"city": "a", "city": "b"}"#)])),
        ("cut off before the closing tag", cut),
        ("empty call block", CALLS_BEGIN.to_string()),
        ("second call invalid", block(&[call_text("get_weather", r#"{"city": "Paris"}"#), call_text("get_weather", r#"{"days": 1}"#)])),
        ("no `function` word", format!("{CALLS_BEGIN}{CALL_BEGIN}get_weather\n```json\n{{\"city\": \"Paris\"}}\n```{CALL_END}{CALLS_END}")),
        ("no tool separator", format!("{CALLS_BEGIN}{CALL_BEGIN}function get_weather\n```json\n{{\"city\": \"Paris\"}}\n```{CALL_END}{CALLS_END}")),
    ];
    let mut bad = Vec::new();
    for (name, text) in cases {
        let o = parse(&f, &text);
        if !(o.error.is_some() && o.calls.is_empty() && o.content.as_deref() == Some(text.as_str())) {
            bad.push(name.to_string());
        }
    }
    bad
}

#[test]
fn r1_refuses_what_does_not_validate_and_returns_the_raw_text() {
    let bad = r1_not_refused();
    assert!(bad.is_empty(), "not refused: {bad:?}");
}

// ---------------------------------------------------------------- GigaChat parser

fn giga_not_refused() -> Vec<String> {
    let f = giga();
    let two = format!("{}{}", giga_text(r#"{"name": "get_weather", "arguments": {"city": "Paris"}}"#), giga_text(r#"{"name": "get_weather", "arguments": {"city": "Rome"}}"#));
    let cases: Vec<(&str, String)> = vec![
        ("unknown function", giga_text(r#"{"name": "delete_all", "arguments": {}}"#)),
        ("undeclared parameter", giga_text(r#"{"name": "get_weather", "arguments": {"city": "Paris", "zip": 1}}"#)),
        ("missing required parameter", giga_text(r#"{"name": "get_weather", "arguments": {"days": 2}}"#)),
        ("wrong type", giga_text(r#"{"name": "get_weather", "arguments": {"city": 3}}"#)),
        ("invalid JSON", giga_text(r#"{"name": "get_weather", "arguments": {"city": "Paris""#)),
        ("arguments are an array", giga_text(r#"{"name": "get_weather", "arguments": [1]}"#)),
        ("no name", giga_text(r#"{"arguments": {"city": "Paris"}}"#)),
        ("not an object", giga_text("[1, 2]")),
        ("two calls in one message", two),
    ];
    let mut bad = Vec::new();
    for (name, text) in cases {
        let o = parse(&f, &text);
        if !(o.error.is_some() && o.calls.is_empty() && o.content.as_deref() == Some(text.as_str())) {
            bad.push(name.to_string());
        }
    }
    bad
}

#[test]
fn gigachat_reads_one_call_and_refuses_what_does_not_validate() {
    let f = giga();
    let o = parse(&f, &format!("Let me check.{}", giga_text(r#"{"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}"#)));
    assert_eq!(o.error, None);
    assert_eq!(o.content.as_deref(), Some("Let me check."));
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str()), ("get_weather", r#"{"city":"Paris","days":2}"#));
    // no text before, the separator token missing (the generation stopped there), arguments as a JSON text, no arguments for a function without parameters
    let o = parse(&f, &format!("{FUNCTION_CALL}{{\"name\": \"get_weather\", \"arguments\": {{\"city\": \"Paris\"}}}}"));
    assert!(o.error.is_none() && o.content.is_none() && o.calls.len() == 1, "{o:?}");
    let o = parse(&f, &giga_text(r#"{"name": "get_weather", "arguments": "{\"city\": \"Rome\"}"}"#));
    assert_eq!(o.calls[0].arguments, r#"{"city":"Rome"}"#);
    let o = parse(&f, &giga_text(r#"{"name": "now"}"#));
    assert_eq!(o.calls[0].arguments, "{}");
    // a plain answer is untouched, with or without the end-of-message token
    for t in ["Hello.", "Hello.<|message_sep|>\n\n"] {
        let o = parse(&f, t);
        assert_eq!((o.content.as_deref(), o.calls.len(), o.error.as_deref()), (Some(t), 0, None));
    }
    let bad = giga_not_refused();
    assert!(bad.is_empty(), "not refused: {bad:?}");
}

// ---------------------------------------------------------------- streaming

#[test]
fn r1_stream_holds_back_a_partial_opener_and_sends_the_call_whole_at_the_end() {
    let f = r1();
    let mut ts = ToolStream::new(&f.0, &f.1);
    // "Sure. " then the first bytes of `<call_begin>` (which starts like `<calls_begin>`: both openers are watched)
    let held = format!("Sure. {}", &CALL_BEGIN[..13]);
    assert_eq!(ts.feed(&held), "Sure.");
    assert_eq!(ts.feed(&format!("{}function{SEP}get_weather\n```json\n{{\"city\": \"Paris\"}}\n```{CALL_END}{CALLS_END}", &CALL_BEGIN[13..])), "");
    let done = ts.finish(&mut ids());
    assert_eq!(done.tail, "");
    assert_eq!(done.outcome.calls.len(), 1);
    assert_eq!(done.outcome.content.as_deref(), Some("Sure."));
    // the same bytes that turn out to be text come out as text, in order
    let mut ts = ToolStream::new(&f.0, &f.1);
    let mut out = ts.feed("a <\u{FF5C}tool\u{2581}ca");
    out.push_str(&ts.feed("t is nice"));
    let done = ts.finish(&mut ids());
    out.push_str(&done.tail);
    assert_eq!(out, "a <\u{FF5C}tool\u{2581}cat is nice");
    assert!(done.outcome.calls.is_empty());
}

#[test]
fn gigachat_stream_holds_back_a_partial_opener() {
    let f = giga();
    let mut ts = ToolStream::new(&f.0, &f.1);
    assert_eq!(ts.feed("Let me check.<|function_"), "Let me check.");
    assert_eq!(ts.feed("call|>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}<|message_sep|>\n\n"), "");
    let done = ts.finish(&mut ids());
    assert_eq!(done.outcome.calls.len(), 1);
    assert_eq!(done.outcome.content.as_deref(), Some("Let me check."));
    assert_eq!(done.tail, "");
}

// ---------------------------------------------------------------- the prompt side that does not need a tokenizer

fn msgs_of(v: Value) -> Vec<M> {
    super::super::normalize(&v).unwrap()
}

#[test]
fn r1_puts_the_tools_after_the_leading_system_messages_and_keeps_the_roles() {
    let tools = crate::tools::parse_tools(BODY).unwrap();
    let m = msgs_of(serde_json::json!([
        {"role": "system", "content": "S1"}, {"role": "system", "content": "S2"}, {"role": "user", "content": "q"},
        {"role": "assistant", "content": "t", "tool_calls": [{"id": "a", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"P\"}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": "ok"}
    ]));
    let out = render_r1(&m, &tools).unwrap();
    let roles: Vec<&str> = out.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, ["system", "system", TOOLS_SYSTEM_ROLE, "user", CALLS_ROLE, "tool"]);
    assert!(out[2].content.starts_with("\n```json\n{\"type\": \"function\", \"function\": {\"name\": \"get_weather\""));
    assert!(out[2].content.ends_with("\n```\n"));
    // the assistant turn with calls round-trips through the internal message, the arguments written as the template's `tojson`
    assert_eq!(read_calls_msg(&out[4].content), Some(("t".to_string(), vec![("get_weather".to_string(), "{\"city\": \"P\"}".to_string())])));
    // without tools there is no tools message and a plain assistant answer stays a plain message
    let out = render_r1(&msgs_of(serde_json::json!([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}])), &[]).unwrap();
    assert_eq!(out.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(), ["user", "assistant"]);
    // only system messages: the tools message goes last
    let out = render_r1(&msgs_of(serde_json::json!([{"role": "system", "content": "S"}])), &tools).unwrap();
    assert_eq!(out.iter().map(|m| m.role.as_str()).collect::<Vec<_>>(), ["system", TOOLS_SYSTEM_ROLE]);
}

/// The TypeScript declarations of shapes that the llama.cpp fixture does NOT cover (enum, date, array, nested object, comments from the schema, defaults, a function
/// without parameters, an index signature), written by hand from the Jinja text of the template. Returns what differs.
fn giga_namespace_differences() -> Vec<String> {
    let raw = r#"{"tools":[{"type":"function","function":{"name":"book","description":"Book a trip\n\nsecond line","parameters":{"type":"object","properties":{"mode":{"type":"string","enum":["air","rail"],"description":"How"},"when":{"type":"string","format":"date"},"stops":{"type":"array","items":{"type":"string"}},"opts":{"type":"object","properties":{"fast":{"type":"boolean"}},"required":["fast"]},"n":{"type":"integer","minimum":1,"default":3},"any":{},"tags":{"type":"array"},"kind":{"type":["string","null"]}},"required":["mode"]}}},{"type":"function","function":{"name":"now","description":"Time"}},{"type":"function","function":{"name":"free","parameters":{"type":"object","properties":{"a":{"type":"string"}},"additionalProperties":true}}}]}"#;
    let tools = crate::tools::parse_tools(raw).unwrap();
    let want = "namespace functions {\n// Book a trip\n// second line\ntype book = (_: {\n  // How\n  mode: \"air\" | \"rail\",\n  // format: \"date\"\n  when?: Date,\n  stops?: string[],\n  opts?: {\n    fast: boolean,\n  },\n  // minimum: 1\n  n?: number, // default: 3\n  any?: any,\n  tags?: Array<any>,\n  kind?: any,\n}) => any;\n\n// Time\ntype now = () => any;\n\ntype free = (_: {\n  a?: string,\n  [key: string]: any\n}) => any;\n\n} // namespace functions\n\n";
    let got = giga_namespace(&tools);
    if got == want {
        vec![]
    } else {
        vec![format!("--- got\n{got}\n--- want\n{want}")]
    }
}

#[test]
fn gigachat_typescript_declarations_follow_the_template_for_shapes_the_fixture_does_not_cover() {
    let d = giga_namespace_differences();
    assert!(d.is_empty(), "{}", d.join("\n"));
}

#[test]
fn gigachat_render_hoists_only_a_leading_system_message_and_puts_the_declarations_after_it() {
    let tools = crate::tools::parse_tools(BODY).unwrap();
    let m = msgs_of(serde_json::json!([{"role": "system", "content": "S"}, {"role": "user", "content": "q"}, {"role": "system", "content": "late"}]));
    let roles = |out: &[ChatMsg]| out.iter().map(|m| m.role.clone()).collect::<Vec<_>>();
    assert_eq!(roles(&render_giga(&m, &tools).unwrap()), ["system", GIGA_TOOLS_ROLE, "user", "system"]);
    let m = msgs_of(serde_json::json!([{"role": "user", "content": "q"}]));
    assert_eq!(roles(&render_giga(&m, &tools).unwrap()), [GIGA_TOOLS_ROLE, "user"]);
    assert_eq!(roles(&render_giga(&m, &[]).unwrap()), ["user"]);
}

// ---------------------------------------------------------------- wiring

#[test]
fn the_new_formats_are_described_and_refuse_a_forced_choice() {
    for f in [ToolFormat::DeepSeek { schemas: vec![] }, ToolFormat::GigaChat { schemas: vec![] }] {
        let d = ToolSupport::Yes(f.clone()).describe();
        assert_eq!(d["supported"], true);
        assert_eq!(d["forced_choice"], false);
        assert!(d["format"] == "deepseek_r1" || d["format"] == "gigachat");
        let body: Value = serde_json::from_str(BODY).unwrap();
        match crate::forced::grammar(&body, &f, &["get_weather".to_string()], &ToolChoice::Required) {
            Err(e) => assert!(e.contains("special tokens"), "{e}"),
            Ok(_) => panic!("a forced choice must be refused"),
        }
        assert!(crate::forced::grammar(&body, &f, &["get_weather".to_string()], &ToolChoice::Auto).unwrap().is_none());
    }
    // the plan fills in the schemas the parser validates against
    let p = plan_of(ToolFormat::DeepSeek { schemas: vec![] });
    assert!(matches!(&p.fmt, ToolFormat::DeepSeek { schemas } if schemas.len() == 3 && schemas[0].name == "get_weather"));
}

#[test]
fn the_older_distills_are_refused_with_a_clear_reason() {
    match r1_without_tools() {
        ToolSupport::No(m) => assert!(m.contains("no tool support") && m.contains("ignores the `tools`") && m.contains("DeepSeek-R1-0528"), "{m}"),
        _ => panic!("must be refused"),
    }
}

// ---------------------------------------------------------------- teeth

/// With `BURITI_PLANT_TOOLS=<n>` set, the check that owns the defect must report it. The prompt-side defects (72, 73, 74, 76, 78 through the fixtures) are checked in
/// `src/native/ds_tools_tests.rs`; here 70, 71, 77 and 79 (the parsers), 75 (streaming) and 78 (the declarations).
#[test]
fn planted_defects_are_caught() {
    let Ok(n) = std::env::var("BURITI_PLANT_TOOLS") else { return };
    match n.as_str() {
        "70" | "71" | "79" => assert!(!r1_not_refused().is_empty(), "plant {n} must let a bad R1 call through"),
        "77" => assert!(!giga_not_refused().is_empty(), "plant {n} must let a bad GigaChat call through"),
        "78" => assert!(!giga_namespace_differences().is_empty(), "plant {n} must change the declarations"),
        "75" => {
            let f = r1();
            let mut ts = ToolStream::new(&f.0, &f.1);
            let held = format!("Sure. {}", &CALL_BEGIN[..13]);
            assert_ne!(ts.feed(&held), "Sure.", "plant 75 must leak a byte of the opener");
        }
        _ => {}
    }
}
