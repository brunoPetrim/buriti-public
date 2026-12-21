//! Tests of the generic tool path (round a34, item 122): the call syntax is read from the template text, the request reaches the Jinja render
//! whole and in the client's key order, a forced `tool_choice` is refused. Planted bugs `BURITI_PLANT_A34_J122=<n>` (`plant_j122` in the parent
//! module) are caught by: 3 `a_template_that_never_reads_tools_has_no_function_calling`; 4 `tool_calls_and_tool_results_are_carried_whole_in_the_clients_key_order`;
//! 5 `a_forced_tool_choice_is_refused_in_the_generic_path`; 6 `plain_messages_stay_plain_and_the_tools_come_first`; 7 `bad_requests_are_refused_with_a_reason`;
//! 8 `the_call_syntax_is_detected_from_the_template_text`. (1 and 2 are caught by `native::chat_generic_tools_tests`.)
//!
//! NOT RUN when written (the round forbids compiling).

use serde_json::{json, Value};

use super::*;
use crate::tools::{parse_tools, plan, ToolFormat};

macro_rules! tpl {
    ($n:literal) => {
        include_str!(concat!("../../tools/fixtures/templates/", $n, ".jinja"))
    };
}

/// Templates that write the Qwen3-Coder XML calls (`<function=NAME><parameter=KEY>`) inside `<tool_call>`.
const XML: &[(&str, &str)] = &[
    ("granite-4.2", tpl!("granite-4.2")),
    ("lfm3-1.7b", tpl!("lfm3-1.7b")),
    ("qwen3-coder-30b-a3b", tpl!("qwen3-coder-30b-a3b")),
    ("qwen3-coder-next", tpl!("qwen3-coder-next")),
    ("qwen3-coder-next-gguf", tpl!("qwen3-coder-next-gguf")),
    ("qwen35-official", tpl!("qwen35-official")),
    ("qwen35-ornith", tpl!("qwen35-ornith")),
];

/// Templates that mention `tools` but write calls in a way no parser here reads: refused with the reason, never guessed.
const UNREADABLE: &[(&str, &str)] = &[
    ("deepseek-r1-0528", tpl!("deepseek-r1-0528")),
    ("devstral", tpl!("devstral")),
    ("gemma4", tpl!("gemma4")),
    ("gigachat", tpl!("gigachat")),
    ("gptoss", tpl!("gptoss")),
    ("granite-3.1", tpl!("granite-3.1")),
    ("lfm2-1.2b-hub", tpl!("lfm2-1.2b-hub")),
    ("lfm2.5-1.2b-file", tpl!("lfm2.5-1.2b-file")),
    ("minicpm5", tpl!("minicpm5")),
    ("ministral3", tpl!("ministral3")),
    ("mistral-nemo", tpl!("mistral-nemo")),
    ("phi4mini", tpl!("phi4mini")),
    ("smollm3", tpl!("smollm3")),
];

const WEATHER_TOOLS: &str = r#""tools":[{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}}]"#;

fn hermes() -> ToolFormat {
    ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None }
}

fn body(extra: &str) -> (Value, String) {
    let raw = format!(r#"{{"messages":[{{"role":"user","content":"Weather in Paris?"}}],{WEATHER_TOOLS}{extra}}}"#);
    (serde_json::from_str(&raw).expect("test body"), raw)
}

#[test]
fn the_call_syntax_is_detected_from_the_template_text() {
    for (name, t) in XML {
        assert!(matches!(detect_format(t), Some(ToolFormat::XmlChat { .. })), "{name}: {:?}", detect_format(t));
    }
    assert!(matches!(detect_format(tpl!("laguna")), Some(ToolFormat::GlmXml { .. })));
    assert!(matches!(detect_format(tpl!("qwen3vl")), Some(ToolFormat::Hermes { .. })));
    for (name, t) in UNREADABLE {
        assert!(detect_format(t).is_none(), "{name} must be refused, got {:?}", detect_format(t));
    }
    // no marker at all
    assert!(detect_format("{{ messages }}").is_none());
    assert!(detect_format("").is_none());
}

#[test]
fn support_for_refuses_what_it_cannot_read_back_and_says_why() {
    assert!(matches!(support_for(tpl!("qwen3vl")), ToolSupport::Generic(ToolFormat::Hermes { .. })));
    assert!(matches!(support_for(tpl!("laguna")), ToolSupport::Generic(ToolFormat::GlmXml { .. })));
    assert!(matches!(support_for(tpl!("qwen35-official")), ToolSupport::Generic(ToolFormat::XmlChat { .. })));
    for (name, t) in UNREADABLE {
        match support_for(t) {
            ToolSupport::No(m) => assert!(m.contains("generic chat template"), "{name}: {m}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn a_template_that_never_reads_tools_has_no_function_calling() {
    for (name, t) in [("mistral-v03", tpl!("mistral-v03")), ("deepseek-r1-llama", tpl!("deepseek-r1-llama")), ("deepseek-r1-qwen", tpl!("deepseek-r1-qwen"))] {
        match support_for(t) {
            ToolSupport::No(m) => assert!(m.contains("never reads `tools`"), "{name}: {m}"),
            other => panic!("{name}: {other:?}"),
        }
    }
}

#[test]
fn plain_messages_stay_plain_and_the_tools_come_first() {
    let raw = format!(r#"{{"messages":[{{"role":"system","content":"S"}},{{"role":"user","content":"hi"}},{{"content":"hello","role":"assistant"}}],{WEATHER_TOOLS}}}"#);
    let tools = parse_tools(&raw).unwrap();
    let out = render(&raw, &tools).unwrap();
    assert_eq!(out.len(), 4);
    assert_eq!(out[0].role, TOOLS_ROLE);
    assert!(out[0].content.starts_with(r#"[{"type":"function","function":{"name":"get_weather""#), "{}", out[0].content);
    assert_eq!((out[1].role.as_str(), out[1].content.as_str()), ("system", "S"));
    assert_eq!((out[2].role.as_str(), out[2].content.as_str()), ("user", "hi"));
    // the order of the keys does not matter for a plain message
    assert_eq!((out[3].role.as_str(), out[3].content.as_str()), ("assistant", "hello"));
    // the internal role starts with `system`, so the context policy keeps the tools with the system prefix
    assert!(crate::ctxpolicy::is_prefix_role(TOOLS_ROLE));
    // without tools there is no tools message
    let no_tools = render(r#"{"messages":[{"role":"user","content":"x"}]}"#, &[]).unwrap();
    assert_eq!(no_tools.len(), 1);
    assert_eq!(no_tools[0].role, "user");
}

#[test]
fn tool_calls_and_tool_results_are_carried_whole_in_the_clients_key_order() {
    let raw = r#"{"messages":[
        {"role":"user","content":"Weather in Paris?"},
        {"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"days":2,"city":"Paris"}}}]},
        {"role":"tool","tool_call_id":"c1","content":"{\"temp\": 12}"},
        {"role":"user","content":[{"type":"text","text":"And"},{"type":"text","text":"tomorrow?"}]}
    ]}"#;
    let out = render(raw, &[]).unwrap();
    assert_eq!(out.len(), 4);
    assert_eq!((out[0].role.as_str(), out[0].content.as_str()), ("user", "Weather in Paris?"));
    assert_eq!(out[1].role, MSG_ROLE);
    // the object arguments keep the client's order (`days` before `city`): the template writes them with `tojson`
    assert_eq!(out[1].content, r#"{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"days":2,"city":"Paris"}}}]}"#);
    assert_eq!(out[2].role, MSG_ROLE);
    assert_eq!(out[2].content, r#"{"role":"tool","tool_call_id":"c1","content":"{\"temp\": 12}"}"#);
    // content as a list of text parts is carried as it came (the generic path joins or wraps it like llama.cpp, by probing the template)
    assert_eq!(out[3].role, MSG_ROLE);
    assert_eq!(out[3].content, r#"{"role":"user","content":[{"type":"text","text":"And"},{"type":"text","text":"tomorrow?"}]}"#);
    // arguments as a JSON string stay a string here (the Jinja side parses it, as llama.cpp does)
    let raw2 = r#"{"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1}"}}]}]}"#;
    let out2 = render(raw2, &[]).unwrap();
    assert_eq!(out2[0].role, MSG_ROLE);
    assert!(out2[0].content.contains(r#""arguments":"{\"x\":1}""#), "{}", out2[0].content);
}

#[test]
fn bad_requests_are_refused_with_a_reason() {
    assert!(render(r#"{"tools":[]}"#, &[]).unwrap_err().contains("`messages` is missing"));
    assert!(render(r#"{"messages":[]}"#, &[]).unwrap_err().contains("is empty"));
    assert!(render(r#"{"messages":[{"role":"function","content":"x"}]}"#, &[]).unwrap_err().contains("not supported"));
    assert!(render(r#"{"messages":["x"]}"#, &[]).unwrap_err().contains("must be an object"));
    let img = r#"{"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AA=="}}]}]}"#;
    assert!(render(img, &[]).unwrap_err().contains("text only"));
    assert!(render(r#"{"messages":[{"role":"user","content":5}]}"#, &[]).unwrap_err().contains("Invalid `content`"));
}

#[test]
fn a_forced_tool_choice_is_refused_in_the_generic_path() {
    let sup = ToolSupport::Generic(hermes());
    let (b, raw) = body(r#","tool_choice":"required""#);
    let e = plan(&b, raw.as_bytes(), &sup).unwrap_err();
    assert!(e.contains("generic chat template"), "{e}");
    let (b, raw) = body(r#","tool_choice":{"type":"function","function":{"name":"get_weather"}}"#);
    assert!(plan(&b, raw.as_bytes(), &sup).is_err());
    // auto and none are fine
    let (b, raw) = body(r#","tool_choice":"auto""#);
    assert!(plan(&b, raw.as_bytes(), &sup).is_ok());
    // the same request on a hand-written format is not refused by this rule
    let (b, raw) = body(r#","tool_choice":"required""#);
    assert!(plan(&b, raw.as_bytes(), &ToolSupport::Yes(hermes())).is_ok());
}

#[test]
fn plan_carries_the_request_to_the_template_and_keeps_the_parser_of_the_detected_format() {
    let sup = ToolSupport::Generic(ToolFormat::XmlChat { kind: crate::tools::xml::Kind::Qwen35, schemas: vec![] });
    let (b, raw) = body("");
    let p = plan(&b, raw.as_bytes(), &sup).unwrap();
    assert_eq!(p.messages.len(), 2);
    assert_eq!(p.messages[0].role, TOOLS_ROLE);
    assert_eq!(p.offered, vec!["get_weather".to_string()]);
    match &p.fmt {
        ToolFormat::XmlChat { schemas, .. } => assert_eq!(schemas.len(), 1, "the parser types the values by the offered schemas"),
        other => panic!("{other:?}"),
    }
    // `tool_choice: none`: the model is not told about the tools and nothing is parsed
    let (b, raw) = body(r#","tool_choice":"none""#);
    let p = plan(&b, raw.as_bytes(), &sup).unwrap();
    assert!(p.messages.iter().all(|m| m.role != TOOLS_ROLE));
    assert!(p.offered.is_empty());
}

#[test]
fn the_models_route_describes_the_generic_path_honestly() {
    let d = ToolSupport::Generic(hermes()).describe();
    assert_eq!(d["supported"], json!(true));
    assert_eq!(d["generic"], json!(true));
    assert_eq!(d["forced_choice"], json!(false));
    assert!(d["note"].as_str().unwrap().contains("generic Jinja path"));
    // a hand-written format still says it can force a choice
    assert_eq!(ToolSupport::Yes(hermes()).describe()["forced_choice"], json!(true));
}
