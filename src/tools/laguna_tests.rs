//! Tests of the Laguna (GLM-style key/value XML) tool format. Planted bugs (`BURITI_PLANT_TOOLS=40..43`, see `plant` in `laguna.rs`; run from the
//! compiled test executable, one value per process, and the named tests must FAIL):
//! 40 `values_that_are_not_text_use_tojson` (and the `argument_types` case of `laguna_tool_prompts_match_llama_cpp` in `native/tokenizer.rs`);
//! 41 `closing_tag_text_inside_a_value`; 42 `stream_never_leaks_the_opener`; 43 `typed_values_and_exact_strings`, `roundtrip_through_the_template_text`.
//! The prompt text itself is compared with what llama.cpp b12606 renders in `native/tokenizer.rs` (`tools/fixtures/tool-prompts/laguna.json`).

use serde_json::{json, Value};

use super::*;
use crate::tools::{parse_output, plan, ToolFormat, ToolStream, ToolSupport};

const TEMPLATE: &str = include_str!("../../tools/fixtures/templates/laguna.jinja");

const TOOLS_RAW: &str = r#"[
 {"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
   "s":{"type":"string"},"n":{"type":"integer"},"x":{"type":"number"},"b":{"type":"boolean"},"o":{"type":"object"},"a":{"type":"array"},"m":{"type":["string","null"]},"u":{}},"required":["s"]}}},
 {"type":"function","function":{"name":"g"}}]"#;

const WEATHER_TOOL_JSON: &str = r#"{"type": "function", "function": {"name": "get_weather", "description": "Weather of a city", "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "The city"}, "days": {"type": "integer"}}, "required": ["city"]}}}"#;
const WEATHER_TOOL_RAW: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city"},"days":{"type":"integer"}},"required":["city"]}}}"#;

fn offered() -> Vec<String> {
    vec!["f".to_string(), "g".to_string()]
}

fn schemas() -> Vec<XmlTool> {
    let body = format!(r#"{{"tools":{TOOLS_RAW}}}"#);
    crate::tools::parse_tools(&body).unwrap().iter().map(xml::schema_of).collect()
}

fn fmt() -> ToolFormat {
    ToolFormat::GlmXml { schemas: schemas() }
}

fn ids() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

fn parse_text(text: &str) -> Outcome {
    parse_output(&fmt(), text, &offered(), &mut ids())
}

fn args_value(o: &Outcome, i: usize) -> Value {
    serde_json::from_str(&o.calls[i].arguments).unwrap()
}

/// The messages a request becomes, as (role, content) pairs.
fn rendered(raw: &str) -> Result<Vec<(String, String)>, String> {
    let body: Value = serde_json::from_str(raw).unwrap();
    plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::GlmXml { schemas: vec![] })).map(|p| p.messages.iter().map(|m| (m.role.clone(), m.content.clone())).collect())
}

fn pair(role: &str, content: &str) -> (String, String) {
    (role.to_string(), content.to_string())
}

// ------------------------------------------------------------------ the text literals come from the real template

#[test]
fn literals_match_the_real_template() {
    assert!(TEMPLATE.contains(DEFAULT_SYSTEM), "default system text");
    for line in TOOLS_HEAD.lines().filter(|l| !l.is_empty()) {
        assert!(TEMPLATE.contains(line), "tools head line {line:?}");
    }
    assert!(TEMPLATE.contains(&format!("\"{TOOLS_END}\"")), "tools end");
    for tag in [OPEN, CLOSE, KEY_OPEN, KEY_CLOSE, VAL_OPEN, VAL_CLOSE] {
        assert!(TEMPLATE.contains(tag), "tag {tag}");
    }
    assert!(TEMPLATE.contains("v | tojson(ensure_ascii=False) if v is not string else v"));
}

// ------------------------------------------------------------------ prompt side

#[test]
fn history_is_written_like_the_template() {
    let raw = format!(
        r#"{{"messages":[{{"role":"user","content":"Weather in Paris?"}},{{"role":"assistant","content":"Let me check.","tool_calls":[{{"id":"c1","type":"function","function":{{"name":"get_weather","arguments":"{{\"city\":\"Paris\",\"days\":2}}"}}}}]}},{{"role":"tool","tool_call_id":"c1","content":"{{\"temp\": 12}}"}},{{"role":"assistant","content":"It is 12 degrees."}},{{"role":"user","content":"And tomorrow?"}}],"tools":[{WEATHER_TOOL_RAW}]}}"#
    );
    let body: Value = serde_json::from_str(&raw).unwrap();
    let p = plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::GlmXml { schemas: vec![] })).unwrap();
    assert!(matches!(&p.fmt, ToolFormat::GlmXml { schemas } if schemas.len() == 1 && schemas[0].name == "get_weather"), "plan fills in the schemas");
    assert_eq!(p.offered, vec!["get_weather".to_string()]);
    let got: Vec<(String, String)> = p.messages.iter().map(|m| (m.role.clone(), m.content.clone())).collect();
    let system = format!("{DEFAULT_SYSTEM}\n\n### Tools\n\nYou may call functions to assist with the user query.\nAll available function signatures are listed below:\n<available_tools>\n{WEATHER_TOOL_JSON}\n</available_tools>");
    assert_eq!(
        got,
        vec![
            pair("system", &system),
            pair("user", "Weather in Paris?"),
            pair("assistant", "Let me check.<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value><arg_key>days</arg_key><arg_value>2</arg_value></tool_call>"),
            pair("tool", "{\"temp\": 12}"),
            pair("assistant", "It is 12 degrees."),
            pair("user", "And tomorrow?"),
        ]
    );
}

#[test]
fn values_that_are_not_text_use_tojson() {
    // the `argument_types` case: a string as it is, every other value with the `tojson` separators (`, ` and `: `)
    let got = call_text("plan_trip", r#"{"stops":["A","B"],"options":{"fast":true},"budget":12.5,"note":null,"city":"é \"q\"\nz"}"#).unwrap();
    assert_eq!(
        got,
        "<tool_call>plan_trip<arg_key>stops</arg_key><arg_value>[\"A\", \"B\"]</arg_value><arg_key>options</arg_key><arg_value>{\"fast\": true}</arg_value><arg_key>budget</arg_key><arg_value>12.5</arg_value><arg_key>note</arg_key><arg_value>null</arg_value><arg_key>city</arg_key><arg_value>é \"q\"\nz</arg_value></tool_call>"
    );
    // no arguments: a call with the name only; arguments that are not an object are an error
    assert_eq!(call_text("g", "").unwrap(), "<tool_call>g</tool_call>");
    assert_eq!(call_text("g", "{}").unwrap(), "<tool_call>g</tool_call>");
    assert!(call_text("g", "[1]").is_err());
    assert!(call_text("g", "{oops").is_err());
}

#[test]
fn system_text_rules() {
    let user = r#"{"role":"user","content":"hi"}"#;
    let tools = format!("[{WEATHER_TOOL_RAW}]");
    let head = "### Tools\n\nYou may call functions to assist with the user query.\nAll available function signatures are listed below:\n<available_tools>\n";
    let block = |lead: &str| format!("{lead}{head}{WEATHER_TOOL_JSON}\n</available_tools>");
    // a client system text is `rstrip`ped and followed by a blank line
    let r = rendered(&format!(r#"{{"messages":[{{"role":"system","content":"Be terse  \n"}},{user}],"tools":{tools}}}"#)).unwrap();
    assert_eq!(r[0], pair("system", &block("Be terse\n\n")));
    // a blank system text opts out of the default one: no text and no blank line before the tools
    let r = rendered(&format!(r#"{{"messages":[{{"role":"system","content":"  "}},{user}],"tools":{tools}}}"#)).unwrap();
    assert_eq!(r[0], pair("system", &block("")));
    // no system message: the default text of the template
    let r = rendered(&format!(r#"{{"messages":[{user}],"tools":{tools}}}"#)).unwrap();
    assert_eq!(r[0], pair("system", &block(&format!("{DEFAULT_SYSTEM}\n\n"))));
    // no tools: nothing is added (the tokenizer writes the default system text itself); a client system message goes through untouched
    let r = rendered(&format!(r#"{{"messages":[{user}]}}"#)).unwrap();
    assert_eq!(r, vec![pair("user", "hi")]);
    let r = rendered(&format!(r#"{{"messages":[{{"role":"system","content":"S"}},{user}]}}"#)).unwrap();
    assert_eq!(r, vec![pair("system", "S"), pair("user", "hi")]);
}

#[test]
fn tool_results_stay_separate_turns() {
    let raw = r#"{"messages":[{"role":"user","content":"Paris and Rome?"},{"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Paris\"}"}},{"id":"b","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"Rome\"}"}}]},{"role":"tool","tool_call_id":"a","content":"sunny"},{"role":"tool","tool_call_id":"b","content":"rain\nand wind"},{"role":"system","content":"late"}]}"#;
    let r = rendered(raw).unwrap();
    assert_eq!(
        r,
        vec![
            pair("user", "Paris and Rome?"),
            pair("assistant", "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value></tool_call><tool_call>get_weather<arg_key>city</arg_key><arg_value>Rome</arg_value></tool_call>"),
            pair("tool", "sunny"),
            pair("tool", "rain\nand wind"),
            pair("system", "late"),
        ]
    );
}

// ------------------------------------------------------------------ output side

#[test]
fn typed_values_and_exact_strings() {
    let text = concat!(
        "<tool_call>f",
        "<arg_key>s</arg_key><arg_value>007 </arg_value>",
        "<arg_key>n</arg_key><arg_value>42</arg_value>",
        "<arg_key>x</arg_key><arg_value>1.5</arg_value>",
        "<arg_key>b</arg_key><arg_value>true</arg_value>",
        "<arg_key>o</arg_key><arg_value>{\"k\": [1, 2]}</arg_value>",
        "<arg_key>a</arg_key><arg_value>[\"A\", \"B\"]</arg_value>",
        "<arg_key>m</arg_key><arg_value>null</arg_value>",
        "<arg_key>u</arg_key><arg_value>hello</arg_value>",
        "</tool_call>"
    );
    let o = parse_text(text);
    assert_eq!(o.error, None);
    assert_eq!(o.content, None);
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.calls[0].name, "f");
    assert_eq!(o.calls[0].id, "call_1");
    // the order of the arguments is the order written, and a string-only value keeps its text exactly (trailing space, leading zeros)
    assert_eq!(o.calls[0].arguments, r#"{"s":"007 ","n":42,"x":1.5,"b":true,"o":{"k":[1,2]},"a":["A","B"],"m":null,"u":"hello"}"#);
    assert_eq!(args_value(&o, 0)["n"], json!(42));
    // a mixed type (string or null) tries JSON first, then text
    let o = parse_text("<tool_call>f<arg_key>s</arg_key><arg_value>x</arg_value><arg_key>m</arg_key><arg_value>some text</arg_value></tool_call>");
    assert_eq!(o.error, None);
    assert_eq!(args_value(&o, 0)["m"], json!("some text"));
}

#[test]
fn two_calls_and_the_text_around_them() {
    let o = parse_text("Checking.<tool_call>g</tool_call> then <tool_call>f<arg_key>s</arg_key><arg_value>x</arg_value></tool_call> done");
    assert_eq!(o.error, None);
    assert_eq!(o.calls.len(), 2);
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str()), ("g", "{}"));
    assert_eq!((o.calls[1].name.as_str(), o.calls[1].arguments.as_str()), ("f", r#"{"s":"x"}"#));
    assert_eq!(o.calls[1].id, "call_2");
    assert_eq!(o.content.as_deref(), Some("Checking.\nthen\ndone"));
}

#[test]
fn whitespace_between_the_elements_is_tolerated() {
    let o = parse_text("<tool_call> f \n<arg_key> s </arg_key>\n<arg_value>x y</arg_value>\n</tool_call>");
    assert_eq!(o.error, None);
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.calls[0].arguments, r#"{"s":"x y"}"#);
}

#[test]
fn closing_tag_text_inside_a_value() {
    let o = parse_text("<tool_call>f<arg_key>s</arg_key><arg_value>a</arg_value>b</arg_value></tool_call>");
    assert_eq!(o.error, None, "{o:?}");
    assert_eq!(args_value(&o, 0)["s"], json!("a</arg_value>b"));
}

#[test]
fn plain_text_is_not_a_call() {
    let o = parse_text("hello <think> and a < b");
    assert_eq!(o, Outcome { content: Some("hello <think> and a < b".to_string()), calls: vec![], error: None });
}

#[test]
fn everything_that_does_not_validate_comes_back_as_text() {
    let bad = [
        "<tool_call>h</tool_call>",                                                                                                      // unknown function
        "<tool_call>f<arg_key>zz</arg_key><arg_value>1</arg_value></tool_call>",                                                         // undeclared argument
        "<tool_call>f<arg_key>s</arg_key><arg_value>a</arg_value><arg_key>s</arg_key><arg_value>b</arg_value></tool_call>",             // repeated argument
        "<tool_call>f</tool_call>",                                                                                                      // required argument missing
        "<tool_call>f<arg_key>s</arg_key><arg_value>a</arg_value><arg_key>n</arg_key><arg_value>abc</arg_value></tool_call>",           // wrong type
        "<tool_call>f<arg_key>s</arg_key><arg_value>a</arg_value><arg_key>n</arg_key><arg_value>1.5</arg_value></tool_call>",           // a number for an integer
        "<tool_call>f<arg_key>s</arg_key><arg_value>a</arg_value>",                                                                      // cut off before the closing tag
        "<tool_call>f<arg_key>s</arg_key><arg_value>abc",                                                                                // cut off inside a value
        "<tool_call>f<arg_key>s</arg_key>x</tool_call>",                                                                                 // a key without a value
        "<tool_call>f<arg_key>s</arg_key><arg_value>a</arg_value> junk</tool_call>",                                                     // text inside the call
        "<tool_call>f<arg_key></arg_key><arg_value>a</arg_value></tool_call>",                                                           // empty argument name
        "<tool_call>f",                                                                                                                  // cut off in the name
        "<tool_call>g</tool_call><tool_call>f</tool_call>",                                                                              // a valid call, then an invalid one: all or nothing
    ];
    for text in bad {
        let o = parse_text(text);
        assert!(o.error.is_some(), "no error for {text:?}: {o:?}");
        assert!(o.calls.is_empty(), "calls kept for {text:?}");
        assert_eq!(o.content.as_deref(), Some(text), "the raw text comes back");
    }
}

/// What the renderer writes for the history is what the parser reads back, with the same values (the reference is the template text, `call_text`).
#[test]
fn roundtrip_through_the_template_text() {
    let args = json!({"s": "line1\nline2 <b>é</b> </arg_value> x", "n": 7, "b": false, "a": ["x", 1, null], "o": {"k": null, "z": "q"}, "x": 0.25});
    let text = call_text("f", &args.to_string()).unwrap();
    let o = parse_text(&text);
    assert_eq!(o.error, None, "{o:?}");
    assert_eq!(args_value(&o, 0), args);
}

// ------------------------------------------------------------------ streaming

#[test]
fn stream_never_leaks_the_opener() {
    let mut st = ToolStream::new(&fmt(), &offered());
    let text = "Let me check.<tool_call>g</tool_call>";
    let mut emitted = String::new();
    for ch in text.chars() {
        let out = st.feed(&ch.to_string());
        assert!(!out.contains('<'), "leaked {out:?}");
        emitted.push_str(&out);
    }
    let done = st.finish(&mut ids());
    assert_eq!(emitted, "Let me check.");
    assert_eq!(done.tail, "");
    assert_eq!(done.outcome.calls.len(), 1);
    assert_eq!(done.outcome.calls[0].name, "g");
    // chunks that cut the opener in the middle
    let mut st = ToolStream::new(&fmt(), &offered());
    let mut emitted = st.feed("Hi <tool_");
    emitted.push_str(&st.feed("call>f<arg_key>s</arg_key><arg_value>v</arg_value></tool_call>"));
    let done = st.finish(&mut ids());
    assert_eq!(emitted, "Hi");
    assert_eq!(done.outcome.calls.len(), 1);
    assert_eq!(done.outcome.calls[0].arguments, r#"{"s":"v"}"#);
}

#[test]
fn stream_gives_back_text_that_only_looked_like_an_opener() {
    let mut st = ToolStream::new(&fmt(), &offered());
    let text = "a < b and <tool";
    let mut emitted = String::new();
    for ch in text.chars() {
        emitted.push_str(&st.feed(&ch.to_string()));
    }
    let done = st.finish(&mut ids());
    assert!(done.outcome.calls.is_empty());
    assert_eq!(format!("{emitted}{}", done.tail), text);
}

#[test]
fn describe_and_support() {
    let d = ToolSupport::Yes(fmt()).describe();
    assert_eq!(d["supported"], json!(true));
    assert_eq!(d["format"], json!("glm_xml"));
    assert_eq!(d["forced_choice"], json!(true)); // A24: enforced by `tools/forced_rest.rs`
}
