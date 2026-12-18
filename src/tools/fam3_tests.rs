//! Tests of `fam3.rs` (SmolLM3 XML mode, Phi-4-mini, Granite 3.x): the messages the renderer builds, the parser, the stream, the forced grammar.
//! The prompts of the real templates are checked in `src/native/tool_fam3_tests.rs`. Planted bugs (`BURITI_PLANT_TOOLS`, see `plant` in `fam3.rs`) are
//! caught by: 60 and 61 `smollm3_tool_prompts_match_the_template` (61 also `python_style_text_of_a_tool`); 62 `phi4mini_tool_list_is_written_between_the_two_tool_tokens`;
//! 63 and 67 `granite3_tool_prompts_match_llama_cpp`; 64 `invalid_calls_come_back_as_text_with_an_error`; 65 the same test (the unknown function);
//! 66 `streams_hold_back_a_partial_opener_and_never_leak_it`.

use serde_json::{json, Value};

use super::*;
use crate::tools::{parse_output, plan, xml, Outcome, ToolChoice, ToolFormat, ToolStream, ToolSupport, J, TOOLS_SYSTEM_ROLE};

const BODY: &str = r#"{"tools":[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"opts":{"type":"object"},"tag":{"type":["string","null"]}},"required":["city"]}}},{"type":"function","function":{"name":"now"}}],"messages":[{"role":"user","content":"hi"}]}"#;

fn ids() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

fn planned(kind: Kind) -> crate::tools::Plan {
    let body: Value = serde_json::from_str(BODY).unwrap();
    plan(&body, BODY.as_bytes(), &ToolSupport::Yes(ToolFormat::Json3 { kind, schemas: vec![] })).unwrap()
}

fn read(kind: Kind, text: &str) -> Outcome {
    let p = planned(kind);
    parse_output(&p.fmt, text, &p.offered, &mut ids())
}

fn wrap(kind: Kind, obj: &str) -> String {
    match kind {
        Kind::SmolXml => format!("<tool_call>\n{obj}\n</tool_call>"),
        Kind::Phi4Mini => format!("functools[{obj}]"),
        Kind::Granite3 => format!("<|tool_call|>[{obj}]"),
    }
}

const ALL: [Kind; 3] = [Kind::SmolXml, Kind::Phi4Mini, Kind::Granite3];

fn summary(o: &Outcome) -> Vec<(String, String)> {
    o.calls.iter().map(|c| (c.name.clone(), c.arguments.clone())).collect()
}

// ------------------------------------------------------------------ prompt side

#[test]
fn python_style_text_of_a_tool() {
    let j = J::parse(r#"{"a": [1, true, null, "x'y", "q\"r", 2.50], "b": {}, "c": false}"#).unwrap();
    assert_eq!(py_repr(&j), "{'a': [1, True, None, 'x\\'y', \"q\\\"r\", 2.50], 'b': {}, 'c': False}");
}

#[test]
fn the_kind_bits_match_xml_rs() {
    let tools = crate::tools::parse_tools(r#"{"tools":[{"type":"function","function":{"name":"t","parameters":{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"number"},"i":{"type":"integer"},"b":{"type":"boolean"},"z":{"type":"null"},"o":{"type":"object"},"a":{"type":"array"}}}}}]}"#).unwrap();
    let sch = xml::schema_of(&tools[0]);
    let k = |n: &str| sch.params.iter().find(|p| p.name == n).unwrap().kinds;
    assert_eq!([k("s"), k("n"), k("i"), k("b"), k("z"), k("o"), k("a")], [STR, NUM, INT, BOOL, NULL, OBJ, ARR]);
}

fn roles(p: &crate::tools::Plan) -> Vec<&str> {
    p.messages.iter().map(|m| m.role.as_str()).collect()
}

#[test]
fn messages_of_each_family() {
    // SmolLM3: the client system message, then the tools text in the internal role, then the chat
    let raw = r#"{"tools":[{"type":"function","function":{"name":"f"}}],"messages":[{"role":"system","content":"S"},{"role":"user","content":"u"},{"role":"assistant","content":"t","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{}"}},{"id":"c2","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"r1"},{"role":"tool","tool_call_id":"c2","content":"r2"}]}"#;
    let body: Value = serde_json::from_str(raw).unwrap();
    let go = |kind| plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::Json3 { kind, schemas: vec![] })).unwrap();
    let s = go(Kind::SmolXml);
    assert_eq!(roles(&s), ["system", TOOLS_SYSTEM_ROLE, "user", "assistant", "tool", "tool"]);
    assert_eq!(s.messages[3].content, "t", "the calls of the history are not written (the template writes the text only)");
    assert!(s.messages[1].content.starts_with("### Tools\n\n") && s.messages[1].content.ends_with("</tool_call>\n\n"));
    assert!(s.messages[1].content.contains("<tools>\n{'name': 'f'}\n</tools>"), "{}", s.messages[1].content);
    // Phi-4-mini: ONE message with the system text, the separator and the list
    let p = go(Kind::Phi4Mini);
    assert_eq!(roles(&p), [TOOLS_SYSTEM_ROLE, "user", "assistant", "tool", "tool"]);
    assert_eq!(p.messages[0].content, format!("S{PHI_SEP}[{{\"name\": \"f\"}}]"));
    // Granite 3: the client system text is kept as it is, the tools are a turn of their own with the whole OpenAI objects
    let g = go(Kind::Granite3);
    assert_eq!(roles(&g), ["system", "tools", "user", "assistant", "tool", "tool"]);
    assert_eq!(g.messages[0].content, "S");
    assert_eq!(g.messages[1].content, "[\n    {\n        \"type\": \"function\",\n        \"function\": {\n            \"name\": \"f\"\n        }\n    }\n]");
    // no client system message: Phi-4-mini and Granite make one
    let raw2 = r#"{"tools":[{"type":"function","function":{"name":"f"}}],"messages":[{"role":"user","content":"u"}]}"#;
    let body2: Value = serde_json::from_str(raw2).unwrap();
    let go2 = |kind| plan(&body2, raw2.as_bytes(), &ToolSupport::Yes(ToolFormat::Json3 { kind, schemas: vec![] })).unwrap();
    assert!(go2(Kind::Phi4Mini).messages[0].content.starts_with(&format!("{PHI_DEFAULT_SYSTEM}{PHI_SEP}[")));
    let g2 = go2(Kind::Granite3);
    assert!(g2.messages[0].content.starts_with("Knowledge Cutoff Date: April 2024. You are Granite, developed by IBM. You are a helpful AI assistant with access to the following tools.") && g2.messages[0].content.ends_with("do not have the ability to fulfill the request."));
    assert_eq!(roles(&go2(Kind::SmolXml)), [TOOLS_SYSTEM_ROLE, "user"]);
    // without tools nothing is added
    for kind in ALL {
        let body3: Value = serde_json::from_str(r#"{"messages":[{"role":"system","content":"S"},{"role":"user","content":"u"}]}"#).unwrap();
        let p3 = plan(&body3, b"{}", &ToolSupport::Yes(ToolFormat::Json3 { kind, schemas: vec![] })).unwrap();
        assert_eq!(roles(&p3), ["system", "user"], "{kind:?}");
    }
}

// ------------------------------------------------------------------ output side

const CALLS: [(Kind, &str); 3] = [
    (Kind::SmolXml, "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call>\n<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>"),
    (Kind::Phi4Mini, "Let me check. functools[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}, {\"name\": \"now\", \"arguments\": {}}]"),
    (Kind::Granite3, "Let me check.<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}, {\"name\": \"now\"}]"),
];

#[test]
fn reads_the_calls_of_each_family() {
    for (kind, text) in CALLS {
        let o = read(kind, text);
        assert!(o.error.is_none(), "{kind:?}: {:?}", o.error);
        assert_eq!(summary(&o), [("get_weather".to_string(), "{\"city\":\"Paris\",\"days\":2}".to_string()), ("now".to_string(), "{}".to_string())], "{kind:?}");
        assert_eq!(o.content.as_deref(), Some("Let me check."), "{kind:?}");
        assert_eq!(o.calls[0].id, "call_1");
    }
    // text before and after the list, a second list, arguments as a JSON text, spaces around the Granite list, a missing `</tool_call>`
    let o = read(Kind::Phi4Mini, "Sure. functools[{\"name\": \"now\", \"arguments\": \"{}\"}] and then functools[{\"name\": \"now\", \"arguments\": {}}] Done.");
    assert_eq!(o.calls.len(), 2);
    assert_eq!(o.content.as_deref(), Some("Sure.\nand then\nDone."));
    assert_eq!(summary(&read(Kind::Granite3, "<|tool_call|> [ {\"name\": \"get_weather\", \"arguments\": {\"city\": \"x\", \"tag\": null, \"opts\": {\"a\": [1]}}} ]"))[0].1, "{\"city\":\"x\",\"tag\":null,\"opts\":{\"a\":[1]}}");
    let o = read(Kind::SmolXml, "<tool_call>{\"name\": \"now\", \"arguments\": {}}");
    assert_eq!(o.calls.len(), 1);
    assert!(o.error.is_none());
}

#[test]
fn plain_text_is_not_a_call() {
    for kind in ALL {
        for text in ["It is sunny.", "functools are useful", "{\"name\": \"now\", \"arguments\": {}}", ""] {
            let o = read(kind, text);
            assert!(o.calls.is_empty() && o.error.is_none() && o.content.as_deref() == Some(text), "{kind:?} {text:?}");
        }
    }
    // the opener of another family is only text
    let o = read(Kind::Phi4Mini, "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>");
    assert!(o.calls.is_empty() && o.error.is_none());
}

#[test]
fn invalid_calls_come_back_as_text_with_an_error() {
    let bad = [
        ("unknown function", r#"{"name": "delete_all", "arguments": {}}"#),
        ("undeclared parameter", r#"{"name": "get_weather", "arguments": {"city": "x", "zip": 1}}"#),
        ("missing required", r#"{"name": "get_weather", "arguments": {}}"#),
        ("string for an integer", r#"{"name": "get_weather", "arguments": {"city": "x", "days": "2"}}"#),
        ("fraction for an integer", r#"{"name": "get_weather", "arguments": {"city": "x", "days": 2.5}}"#),
        ("number for a string", r#"{"name": "get_weather", "arguments": {"city": 3}}"#),
        ("repeated parameter", r#"{"name": "get_weather", "arguments": {"city": "a", "city": "b"}}"#),
        ("arguments not an object", r#"{"name": "get_weather", "arguments": [1]}"#),
        ("arguments text that is not an object", r#"{"name": "get_weather", "arguments": "[1]"}"#),
        ("no name", r#"{"arguments": {}}"#),
        ("a function without parameters given one", r#"{"name": "now", "arguments": {"a": 1}}"#),
    ];
    for kind in ALL {
        for (why, obj) in bad {
            let text = wrap(kind, obj);
            let o = read(kind, &text);
            assert!(o.calls.is_empty() && o.error.is_some() && o.content.as_deref() == Some(text.as_str()), "{kind:?}: {why}: {o:?}");
        }
        // a good call before a bad one: all or nothing
        let two = match kind {
            Kind::SmolXml => format!("{}\n{}", wrap(kind, r#"{"name": "now", "arguments": {}}"#), wrap(kind, r#"{"name": "zzz", "arguments": {}}"#)),
            _ => wrap(kind, r#"{"name": "now", "arguments": {}}, {"name": "zzz", "arguments": {}}"#),
        };
        let o = read(kind, &two);
        assert!(o.calls.is_empty() && o.error.is_some(), "{kind:?}");
    }
    // cut off, not JSON, not a list, empty list, text glued to the JSON
    for text in [
        "<tool_call>\n{\"name\": \"now\", \"argum",
        "<tool_call>\n[1]\n</tool_call>",
        "<tool_call>\n{\"name\": \"now\", \"arguments\": {}} junk\n</tool_call>",
        "functools[{\"name\": \"now\"",
        "functools[]",
        "functools[1]",
        "<|tool_call|>[{\"name\": \"now\", \"arguments\": {}}",
        "<|tool_call|>{\"name\": \"now\", \"arguments\": {}}",
        "<|tool_call|>[]",
    ] {
        let kind = if text.starts_with("<tool") { Kind::SmolXml } else if text.starts_with("functools") { Kind::Phi4Mini } else { Kind::Granite3 };
        let o = read(kind, text);
        assert!(o.calls.is_empty() && o.error.is_some() && o.content.as_deref() == Some(text), "{text:?}: {o:?}");
    }
}

// ------------------------------------------------------------------ stream

fn run(kind: Kind, pieces: &[&str]) -> (String, Outcome) {
    let p = planned(kind);
    let mut st = ToolStream::new(&p.fmt, &p.offered);
    let mut out = String::new();
    for pc in pieces {
        out.push_str(&st.feed(pc));
    }
    let d = st.finish(&mut ids());
    out.push_str(&d.tail);
    (out, d.outcome)
}

#[test]
fn streams_hold_back_a_partial_opener_and_never_leak_it() {
    let (s, o) = run(Kind::SmolXml, &["Let me ", "check. <tool", "_call>\n{\"name\": \"now\", ", "\"arguments\": {}}\n</tool_", "call>"]);
    assert_eq!(s, "Let me check.");
    assert_eq!((o.calls.len(), o.content.as_deref()), (1, Some("Let me check.")));
    let (s, o) = run(Kind::Phi4Mini, &["Sure. fun", "ctools[{\"name\": \"now\"", ", \"arguments\": {}}]"]);
    assert_eq!(s, "Sure.");
    assert_eq!(o.calls.len(), 1);
    let (s, o) = run(Kind::Granite3, &["<|tool_", "call|>[{\"name\": \"now\", \"arguments\": {}}]"]);
    assert_eq!(s, "");
    assert_eq!(o.calls.len(), 1);
    // text that only starts like the opener comes out in the end
    let (s, o) = run(Kind::Phi4Mini, &["use func", "tools are fine"]);
    assert_eq!(s, "use functools are fine");
    assert!(o.calls.is_empty());
    let (s, _) = run(Kind::SmolXml, &["Hello ", "world"]);
    assert_eq!(s, "Hello world");
}

#[test]
fn an_invalid_streamed_call_comes_back_as_text() {
    let (s, o) = run(Kind::Phi4Mini, &["functools[{\"name\": \"zzz\", ", "\"arguments\": {}}]"]);
    assert!(o.calls.is_empty() && o.error.is_some());
    assert_eq!(s, "functools[{\"name\": \"zzz\", \"arguments\": {}}]");
}

// ------------------------------------------------------------------ forced choice

fn forced(kind: Kind, choice: ToolChoice, offered: &[&str]) -> Result<Option<std::sync::Arc<crate::grammar::Grammar>>, String> {
    let body: Value = serde_json::from_str(BODY).unwrap();
    let offered: Vec<String> = offered.iter().map(|s| s.to_string()).collect();
    crate::forced::grammar(&body, &ToolFormat::Json3 { kind, schemas: vec![] }, &offered, &choice)
}

#[test]
fn forcing_works_for_phi_smollm3_and_granite() {
    let g = forced(Kind::Phi4Mini, ToolChoice::Required, &["get_weather", "now"]).unwrap().unwrap();
    let good = "functools[{\"name\": \"get_weather\", \"arguments\": {\"city\":\"Paris\"}}]";
    assert!(g.matches(good.as_bytes()) && g.matches(b"functools[{\"name\": \"now\", \"arguments\": {}}]"));
    for no in ["hello", "functools[{\"name\": \"get_weather\", \"arguments\": {}}]", "functools[{\"name\": \"zzz\", \"arguments\": {}}]", "functools[{\"name\": \"now\", \"arguments\": {}}, {\"name\": \"now\", \"arguments\": {}}]", "Sure. functools[{\"name\": \"now\", \"arguments\": {}}]"] {
        assert!(!g.matches(no.as_bytes()), "{no}");
    }
    // what the grammar accepts is what the parser reads
    let o = read(Kind::Phi4Mini, good);
    assert_eq!(summary(&o), [("get_weather".to_string(), "{\"city\":\"Paris\"}".to_string())]);
    let s = forced(Kind::SmolXml, ToolChoice::Named("now".into()), &["now"]).unwrap().unwrap();
    assert!(s.matches(b"<tool_call>\n{\"name\": \"now\", \"arguments\": {}}\n</tool_call>") && !s.matches(b"functools[{\"name\": \"now\", \"arguments\": {}}]"));
    // A19: Granite 3 is enforced too (its opener is a special token the trie lets a grammar write; `forced_more_tests.rs`)
    assert!(forced(Kind::Granite3, ToolChoice::Required, &["now"]).unwrap().is_some());
    // auto is never constrained
    assert!(forced(Kind::Granite3, ToolChoice::Auto, &["now"]).unwrap().is_none());
}

#[test]
fn describe_names_the_format() {
    for (kind, name, forced_choice) in [(Kind::SmolXml, "smollm3_xml", true), (Kind::Phi4Mini, "phi4mini_functools", true), (Kind::Granite3, "granite3_json", true)] {
        let d = ToolSupport::Yes(ToolFormat::Json3 { kind, schemas: vec![] }).describe();
        assert_eq!(d["supported"], json!(true));
        assert_eq!(d["format"], json!(name));
        assert_eq!(d["forced_choice"], json!(forced_choice));
    }
}
