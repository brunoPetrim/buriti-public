//! Tests of the Liquid tool formats (round a24, agent x11, item 28): the Python-list calls of LFM2 / LFM2.5 / LFM2-MoE (`tools/lfm.rs`) and the XML calls of
//! LFM3 (`xml::Kind::Lfm3`). Everything is synthetic text: the expected prompts were written BY HAND from the Jinja of the templates (`chat_template.jinja` of
//! LFM2-1.2B and LFM2.5-1.2B-Instruct, the template embedded in the LFM3-1.7B GGUF), never produced by the code under test, and NOT compared with llama.cpp.
//!
//! Planted defects (`BURITI_PLANT_A24_LFMT=<n>`, read only under `cfg(test)`; run the test executable with the variable set and the named test must fail):
//! 1 a client string keeps a marker character (`client_text_never_carries_a_marker`), 2 a quote is not escaped (`history_calls_are_written_as_python`),
//! 3 booleans written as JSON (same test), 4 the tool list joined without a space (`prompt_lists_the_tools_in_the_system_message`), 5 the stream does not hold back a
//! partial marker (`stream_holds_back_the_marker_and_emits_the_text_before_it`), 6 the declared types are not checked (`calls_are_checked_against_the_schema`),
//! 7 a second call is lost (`several_calls_in_one_block`), 8 the marker characters are written as text (`native::lfm_tools_tests`), 10 the LFM3 tools on one line
//! (`lfm3_system_block_lists_the_tools`), 11 the LFM3 `defer_loading` key is written (`lfm3_tool_json_skips_defer_loading`), 12 one newline between LFM3 calls and
//! 13 LFM3 values written as Python `str` (`lfm3_history_calls`), 14 an LFM3 result in a user turn (`lfm3_history_calls`).

use super::*;
use crate::tools::{parse_output, plan, ToolChoice, ToolFormat, ToolStream, ToolSupport};
use serde_json::{json, Value};

const TOOL: &str = r#"{"type":"function","function":{"name":"get_candidate_status","description":"Retrieves the status of a candidate","parameters":{"type":"object","properties":{"candidate_id":{"type":"string","description":"Unique identifier"},"verbose":{"type":"boolean"},"limit":{"type":"integer"}},"required":["candidate_id"]}}}"#;
/// `TOOL` as `tojson` writes it (the separators `, ` and `: `)
const TOOL_SPACED: &str = r#"{"type": "function", "function": {"name": "get_candidate_status", "description": "Retrieves the status of a candidate", "parameters": {"type": "object", "properties": {"candidate_id": {"type": "string", "description": "Unique identifier"}, "verbose": {"type": "boolean"}, "limit": {"type": "integer"}}, "required": ["candidate_id"]}}}"#;
const NOW: &str = r#"{"type":"function","function":{"name":"now"}}"#;
const NOW_SPACED: &str = r#"{"type": "function", "function": {"name": "now"}}"#;

fn lfm2(kind: Kind) -> ToolSupport {
    ToolSupport::Yes(ToolFormat::LfmPy { kind, schemas: vec![] })
}

fn lfm3() -> ToolSupport {
    ToolSupport::Yes(ToolFormat::XmlChat { kind: xml::Kind::Lfm3, schemas: vec![] })
}

fn request(messages: &str, tools: &[&str]) -> (Value, String) {
    let raw = format!(r#"{{"messages":{messages},"tools":[{}]}}"#, tools.join(","));
    (serde_json::from_str(&raw).unwrap_or_else(|e| panic!("bad test JSON: {e}\n{raw}")), raw)
}

fn messages_of(support: &ToolSupport, messages: &str, tools: &[&str]) -> Vec<(String, String)> {
    let (body, raw) = request(messages, tools);
    plan(&body, raw.as_bytes(), support).unwrap_or_else(|e| panic!("plan: {e}")).messages.into_iter().map(|m| (m.role, m.content)).collect()
}

fn id_gen() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

fn run(support: &ToolSupport, tools: &[&str], text: &str) -> Outcome {
    let (body, raw) = request(r#"[{"role":"user","content":"x"}]"#, tools);
    let p = plan(&body, raw.as_bytes(), support).unwrap();
    parse_output(&p.fmt, text, &p.offered, &mut id_gen())
}

fn wrap(calls: &str) -> String {
    format!("{OPEN}{calls}{CLOSE}")
}

// ------------------------------------------------------------------ the prompt

#[test]
fn prompt_lists_the_tools_in_the_system_message() {
    let user = r#"[{"role":"user","content":"What is the status?"}]"#;
    // no system text: the list alone
    let m = messages_of(&lfm2(Kind::Plain), user, &[TOOL]);
    assert_eq!(m, vec![("system".to_string(), format!("List of tools: [{TOOL_SPACED}]")), ("user".to_string(), "What is the status?".to_string())]);
    // a system text first, a newline, then the list; two tools joined by `, `
    let sys = r#"[{"role":"system","content":"Be brief"},{"role":"user","content":"hi"}]"#;
    let m = messages_of(&lfm2(Kind::Plain), sys, &[TOOL, NOW]);
    assert_eq!(m[0], ("system".to_string(), format!("Be brief\nList of tools: [{TOOL_SPACED}, {NOW_SPACED}]")));
    assert_eq!(m.len(), 2);
    // the wrapped layout (LFM2, LFM2-MoE): the list sits between two token markers, in a message with the internal role
    let m = messages_of(&lfm2(Kind::Wrapped), user, &[TOOL]);
    assert_eq!(m[0], (SYSTEM_ROLE.to_string(), format!("List of tools: {LIST_START}[{TOOL_SPACED}]{LIST_END}")));
    // no tools and no system text: nothing is invented (the template adds no default system message)
    let p = plan(&json!({"messages": [{"role": "user", "content": "hi"}]}), br#"{"messages":[{"role":"user","content":"hi"}]}"#, &lfm2(Kind::Plain)).unwrap();
    assert_eq!(p.messages.len(), 1);
    assert_eq!(p.messages[0].role, "user");
}

#[test]
fn history_calls_are_written_as_python() {
    let args = r#"{\"candidate_id\":\"12345\",\"verbose\":true,\"limit\":5,\"note\":\"it's\\nok\",\"tags\":[\"a\",\"b\"],\"none\":null,\"off\":false}"#;
    let msgs = format!(
        r#"[{{"role":"user","content":"q"}},{{"role":"assistant","content":"Let me check.","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"get_candidate_status","arguments":"{args}"}}}},{{"id":"c2","type":"function","function":{{"name":"now","arguments":"{{}}"}}}}]}},{{"role":"tool","tool_call_id":"c1","content":"[{{\"status\": \"ok\"}}]"}}]"#
    );
    let call1 = r#"get_candidate_status(candidate_id='12345', verbose=True, limit=5, note='it\'s\nok', tags=["a", "b"], none=None, off=False)"#;
    let want = format!("Let me check.{CALL_START}[{call1}, now()]{CALL_END}");
    let m = messages_of(&lfm2(Kind::Plain), &msgs, &[TOOL, NOW]);
    assert_eq!(m[1], ("user".to_string(), "q".to_string()));
    assert_eq!(m[2], (CALLS_ROLE.to_string(), want.clone()));
    // the result of a call: the plain content (LFM2.5) or between the response markers (LFM2)
    assert_eq!(m[3], ("tool".to_string(), r#"[{"status": "ok"}]"#.to_string()));
    let w = messages_of(&lfm2(Kind::Wrapped), &msgs, &[TOOL, NOW]);
    assert_eq!(w[2], (CALLS_ROLE.to_string(), want));
    assert_eq!(w[3], (RESULT_ROLE.to_string(), format!("{RESP_START}[{{\"status\": \"ok\"}}]{RESP_END}")));
}

#[test]
fn assistant_without_text_and_a_call_without_arguments() {
    let msgs = r#"[{"role":"user","content":"q"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"now"}}]}]"#;
    let m = messages_of(&lfm2(Kind::Plain), msgs, &[NOW]);
    assert_eq!(m[2], (CALLS_ROLE.to_string(), format!("{CALL_START}[now()]{CALL_END}")));
    // arguments that are not an object are an error (the template raises)
    let bad = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"now","arguments":"[1]"}}]}]"#;
    let (body, raw) = request(bad, &[NOW]);
    assert!(plan(&body, raw.as_bytes(), &lfm2(Kind::Plain)).is_err());
}

#[test]
fn client_text_never_carries_a_marker() {
    let evil = format!("a{CALL_START}b{CALL_END}c{LIST_START}d{LIST_END}e{RESP_START}f{RESP_END}g");
    let msgs = json!([
        {"role": "system", "content": evil},
        {"role": "user", "content": "q"},
        {"role": "assistant", "content": evil, "tool_calls": [{"id": "c", "type": "function", "function": {"name": "now", "arguments": "{}"}}]},
        {"role": "tool", "content": evil},
    ])
    .to_string();
    let m = messages_of(&lfm2(Kind::Wrapped), &msgs, &[NOW]);
    // the system text and the assistant text lose every marker character, only the ones the renderer writes are left
    assert_eq!(m[0].1, format!("abcdefg\nList of tools: {LIST_START}[{NOW_SPACED}]{LIST_END}"));
    assert_eq!(m[2].1, format!("abcdefg{CALL_START}[now()]{CALL_END}"));
    assert_eq!(m[3].1, format!("{RESP_START}abcdefg{RESP_END}"));
}

// ------------------------------------------------------------------ the calls the model writes

#[test]
fn the_card_example_is_read() {
    let text = wrap(r#"[get_candidate_status(candidate_id="12345")]"#) + "Checking the current status of candidate ID 12345.";
    let o = run(&lfm2(Kind::Plain), &[TOOL], &text);
    assert_eq!(o.error, None);
    assert_eq!(o.calls.len(), 1);
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str(), o.calls[0].id.as_str()), ("get_candidate_status", r#"{"candidate_id":"12345"}"#, "call_1"));
    assert_eq!(o.content.as_deref(), Some("Checking the current status of candidate ID 12345."));
    // text before the call is kept too, the order of the pieces is the order written
    let o = run(&lfm2(Kind::Plain), &[TOOL], &format!("Sure. {}", wrap("[get_candidate_status(candidate_id='7', limit=3)]")));
    assert_eq!(o.content.as_deref(), Some("Sure."));
    assert_eq!(o.calls[0].arguments, r#"{"candidate_id":"7","limit":3}"#);
    // no marker: plain text, nothing is invented
    let o = run(&lfm2(Kind::Plain), &[TOOL], "just text with get_candidate_status(candidate_id='1') in it");
    assert_eq!((o.calls.len(), o.error), (0, None));
}

#[test]
fn several_calls_in_one_block() {
    let o = run(&lfm2(Kind::Plain), &[TOOL, NOW], &wrap("[get_candidate_status(candidate_id='a'), now(), get_candidate_status(candidate_id=\"b\", verbose=False,)]"));
    assert_eq!(o.error, None);
    let names: Vec<&str> = o.calls.iter().map(|c| c.name.as_str()).collect();
    assert_eq!(names, ["get_candidate_status", "now", "get_candidate_status"]);
    assert_eq!(o.calls[1].arguments, "{}");
    assert_eq!(o.calls[2].arguments, r#"{"candidate_id":"b","verbose":false}"#);
    assert_eq!(o.calls.iter().map(|c| c.id.clone()).collect::<Vec<_>>(), ["call_1", "call_2", "call_3"]);
    // two blocks in one answer, with text between and after them
    let two = format!("{}between{} after", wrap("[now()]"), wrap("[now()]"));
    let o = run(&lfm2(Kind::Plain), &[NOW], &two);
    assert_eq!(o.calls.len(), 2);
    assert_eq!(o.content.as_deref(), Some("between\nafter"));
}

#[test]
fn python_values_become_json() {
    let t = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"s":{},"n":{},"x":{},"b":{},"z":{},"l":{},"d":{},"t":{}}}}}"#;
    let call = r#"[f(s='it\'s a "q"\n', n=-12, x=1.5e3, b=True, z=None, l=[1, 'two', [3]], d={'k': {"j": False}}, t=(1, 2))]"#;
    let o = run(&lfm2(Kind::Plain), &[t], &wrap(call));
    assert_eq!(o.error, None);
    assert_eq!(o.calls[0].arguments, r#"{"s":"it's a \"q\"\n","n":-12,"x":1.5e3,"b":true,"z":null,"l":[1,"two",[3]],"d":{"k":{"j":false}},"t":[1,2]}"#);
    // escapes
    let o = run(&lfm2(Kind::Plain), &[t], &wrap(r"[f(s='a\\b\x41é\tq')]"));
    assert_eq!(o.calls[0].arguments, "{\"s\":\"a\\\\bA\u{e9}\\tq\"}");
    // the JSON variant (the system prompt asked for JSON): read too
    let o = run(&lfm2(Kind::Plain), &[NOW], &wrap(r#"[{"name": "now", "arguments": {}}]"#));
    assert_eq!((o.error, o.calls.len(), o.calls[0].name.as_str()), (None, 1, "now"));
    // a bare call without the brackets
    let o = run(&lfm2(Kind::Plain), &[NOW], &wrap("now()"));
    assert_eq!((o.error, o.calls.len()), (None, 1));
}

#[test]
fn calls_are_checked_against_the_schema() {
    let bad = |text: String| -> String {
        let o = run(&lfm2(Kind::Plain), &[TOOL, NOW], &text);
        assert!(o.calls.is_empty(), "a bad call must not become a call: {text}");
        assert_eq!(o.content.as_deref(), Some(text.as_str()), "the raw text comes back");
        o.error.expect("an error")
    };
    assert!(bad(wrap("[other(a=1)]")).contains("not in `tools`"));
    assert!(bad(wrap("[get_candidate_status(candidate_id='1', color='red')]")).contains("no parameter `color`"));
    assert!(bad(wrap("[get_candidate_status(limit=2)]")).contains("required parameter `candidate_id`"));
    // declared `integer`: a text and a float are refused; declared `string`: a number is refused
    assert!(bad(wrap("[get_candidate_status(candidate_id='1', limit='2')]")).contains("declared type"));
    assert!(bad(wrap("[get_candidate_status(candidate_id='1', limit=2.5)]")).contains("declared type"));
    assert!(bad(wrap("[get_candidate_status(candidate_id=12)]")).contains("declared type"));
    assert!(bad(wrap("[get_candidate_status('1')]")).contains("positional"));
    assert!(bad(wrap("[get_candidate_status(candidate_id='1', candidate_id='2')]")).contains("repeated"));
    // syntax
    assert!(bad(wrap("[]")).contains("empty"));
    assert!(bad(wrap("[get_candidate_status(candidate_id='1'")).contains("`,` or `)`"));
    assert!(bad(wrap("[get_candidate_status(candidate_id='1')] trailing")).contains("after the call list"));
    assert!(bad(wrap("[get_candidate_status(candidate_id=name)]")).contains("not a value"));
    assert!(bad(wrap("[get_candidate_status(candidate_id='''x''')]")).contains("triple"));
    assert!(bad(wrap("[get_candidate_status(candidate_id=now())]")).contains("not a value"));
    // cut by the token limit: no end marker
    assert!(bad(format!("{OPEN}[get_candidate_status(candidate_id='1')]")).contains("cut off"));
    // one bad call among good ones spoils the whole answer
    assert!(bad(wrap("[now(), other()]")).contains("not in `tools`"));
}

// ------------------------------------------------------------------ the stream

#[test]
fn stream_holds_back_the_marker_and_emits_the_text_before_it() {
    let f = ToolFormat::LfmPy { kind: Kind::Plain, schemas: vec![] };
    let offered = vec!["get_candidate_status".to_string()];
    let mut s = ToolStream::new(&f, &offered);
    let mut live = String::new();
    for part in ["Sure. <|tool_", "call_start|>[get_candidate_status(candidate_id=", "\"7\")]<|tool_call_end|>", " Done."] {
        live.push_str(&s.feed(part));
    }
    assert_eq!(live, "Sure.", "only the text before the call flows live");
    let done = s.finish(&mut id_gen());
    assert_eq!(done.outcome.calls.len(), 1);
    assert_eq!(done.outcome.calls[0].arguments, r#"{"candidate_id":"7"}"#);
    assert_eq!(done.tail, "\nDone.");
    // plain text keeps flowing
    let mut s = ToolStream::new(&f, &offered);
    assert_eq!(s.feed("hello <|tool"), "hello");
    assert_eq!(s.feed(" and more"), " <|tool and more");
}

// ------------------------------------------------------------------ round trip

#[test]
fn what_the_renderer_writes_the_parser_reads_back() {
    let t = r#"{"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{},"b":{},"c":{},"d":{},"e":{},"g":{}}}}}"#;
    for args in [
        r#"{"a":"it's","b":"back\\slash","c":"line\nbreak\r\n","d":"café \"quoted\"","e":[1,2.5,"x",null,true],"g":{"k":"v","n":{"m":-3}}}"#,
        r#"{"a":"","b":0,"c":-0.5,"d":false,"e":[],"g":{}}"#,
        r#"{}"#,
    ] {
        let text = call_text("f", args).unwrap();
        let o = run(&lfm2(Kind::Plain), &[t], &wrap(&format!("[{text}]")));
        assert_eq!(o.error, None, "{text}");
        let want = J::parse(args).unwrap().render(Style::Compact);
        assert_eq!(o.calls[0].arguments, want, "round trip of {text}");
    }
}

// ------------------------------------------------------------------ what is refused

#[test]
fn a_forced_choice_is_refused_for_the_python_format_and_works_for_lfm3() {
    let (body, _raw) = request(r#"[{"role":"user","content":"x"}]"#, &[TOOL]);
    let f = ToolFormat::LfmPy { kind: Kind::Plain, schemas: vec![] };
    let e = match crate::forced::grammar(&body, &f, &["get_candidate_status".to_string()], &ToolChoice::Required) {
        Err(e) => e,
        Ok(_) => panic!("a forced choice must be refused for the Python call format"),
    };
    assert!(e.contains("cannot be enforced"), "{e}");
    // auto stays unconstrained
    assert!(crate::forced::grammar(&body, &f, &["get_candidate_status".to_string()], &ToolChoice::Auto).unwrap().is_none());
    // LFM3 writes the Qwen3-Coder XML call: the XML grammar enforces it
    let f3 = ToolFormat::XmlChat { kind: xml::Kind::Lfm3, schemas: vec![] };
    let g = crate::forced::grammar(&body, &f3, &["get_candidate_status".to_string()], &ToolChoice::Named("get_candidate_status".into())).unwrap().expect("a grammar");
    assert!(g.matches(b"<tool_call>\n<function=get_candidate_status>\n<parameter=candidate_id>\n42\n</parameter>\n</function>\n</tool_call>"));
    assert!(!g.matches(b"<tool_call>\n<function=other>\n</function>\n</tool_call>"));
}

#[test]
fn describe_names_the_format_and_what_it_cannot_do() {
    let d = lfm2(Kind::Plain).describe();
    assert_eq!(d["format"], "lfm_python");
    assert_eq!(d["forced_choice"], false);
    let d3 = lfm3().describe();
    assert_eq!(d3["format"], "xml_chat");
    assert_eq!(d3["forced_choice"], true);
}

// ------------------------------------------------------------------ LFM3 (XML calls inside its own layout)

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}"#;
const WEATHER_LINE: &str = r#"{"name": "get_weather", "description": "Weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}, "required": ["city"]}}"#;

#[test]
fn lfm3_system_block_lists_the_tools() {
    let user = r#"[{"role":"user","content":"Paris?"}]"#;
    let m = messages_of(&lfm3(), user, &[WEATHER]);
    assert_eq!(m[0], ("system".to_string(), format!("<tools>\n{WEATHER_LINE}\n</tools>")));
    assert_eq!(m[1], ("user".to_string(), "Paris?".to_string()));
    // the system text first, a blank line, then the block; one tool per line
    let sys = r#"[{"role":"system","content":"S"},{"role":"user","content":"Paris?"}]"#;
    let m = messages_of(&lfm3(), sys, &[WEATHER, NOW]);
    assert_eq!(m[0], ("system".to_string(), format!("S\n\n<tools>\n{WEATHER_LINE}\n{{\"name\": \"now\"}}\n</tools>")));
    assert_eq!(m.len(), 2);
    // no tools: the system text alone, and nothing at all when there is none
    let (body, _) = request(sys, &[]);
    let p = plan(&body, br#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"Paris?"}]}"#, &lfm3()).unwrap();
    assert_eq!((p.messages[0].role.as_str(), p.messages[0].content.as_str()), ("system", "S"));
    let p = plan(&json!({"messages": [{"role": "user", "content": "hi"}]}), br#"{"messages":[{"role":"user","content":"hi"}]}"#, &lfm3()).unwrap();
    assert_eq!(p.messages.len(), 1);
}

#[test]
fn lfm3_tool_json_skips_defer_loading() {
    let t = r#"{"type":"function","function":{"name":"a","defer_loading":false,"description":"D"}}"#;
    let deferred = r#"{"type":"function","function":{"name":"b","defer_loading":true}}"#;
    let m = messages_of(&lfm3(), r#"[{"role":"user","content":"x"}]"#, &[t, deferred]);
    // the key is not written; a tool whose function is deferred is not listed at all
    assert_eq!(m[0].1, "<tools>\n{\"name\": \"a\", \"description\": \"D\"}\n</tools>");
    // every tool deferred: no block and no system message
    let m = messages_of(&lfm3(), r#"[{"role":"user","content":"x"}]"#, &[deferred]);
    assert_eq!(m.len(), 1);
}

#[test]
fn lfm3_history_calls() {
    let msgs = r#"[{"role":"user","content":"q"},{"role":"assistant","content":"Checking","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\",\"days\":3,\"flag\":true,\"list\":[1,2],\"none\":null,\"o\":{\"a\":1}}"}},{"id":"c2","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"{\"t\": 3}"},{"role":"tool","tool_call_id":"c2","content":"cold"}]"#;
    let m = messages_of(&lfm3(), msgs, &[WEATHER]);
    let one = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=list>\n[1, 2]\n</parameter>\n<parameter=none>\nnull\n</parameter>\n<parameter=o>\n{\"a\": 1}\n</parameter>\n</function>\n</tool_call>";
    let two = "<tool_call>\n<function=get_weather>\n<parameter=city>\nRome\n</parameter>\n</function>\n</tool_call>";
    // the text, the first call right after it, a blank line between calls
    assert_eq!(m[2], ("assistant".to_string(), format!("Checking{one}\n\n{two}")));
    // results are turns with the role `tool` (the tokenizer writes the response block; consecutive ones stay separate turns)
    assert_eq!(m[3], ("tool".to_string(), "{\"t\": 3}".to_string()));
    assert_eq!(m[4], ("tool".to_string(), "cold".to_string()));
}

#[test]
fn lfm3_calls_are_read_with_the_xml_parser() {
    let text = "<think>\nneeds the tool\n</think>\n<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>";
    let o = run(&lfm3(), &[WEATHER], text);
    assert_eq!(o.error, None);
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str()), ("get_weather", r#"{"city":"Paris","days":3}"#));
    // a value of the wrong type is refused, as for the other XML formats
    let bad = "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\nmany\n</parameter>\n</function>\n</tool_call>";
    let o = run(&lfm3(), &[WEATHER], bad);
    assert!(o.calls.is_empty() && o.error.is_some());
}
