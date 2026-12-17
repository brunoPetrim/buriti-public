//! Tests of the Qwen3-Coder XML tool format. Planted bugs (`BURITI_PLANT_XML=1..6`, see `plant` in `xml.rs`) are caught by:
//! 1 `typed_values_and_exact_strings`, `roundtrip_against_the_reference_parser`; 2 `two_calls_stay_two_calls`;
//! 3 `closing_tag_text_inside_a_value`, `roundtrip_against_the_reference_parser`; 4 `typed_values_and_exact_strings`;
//! 5 `history_matches_the_template`; 6 `stream_never_leaks_the_opener`.

use serde_json::{json, Value};

use super::*;
use crate::engine::ChatMsg;
use crate::tools::{parse_output, plan, ToolFormat, ToolStream, ToolSupport};

const TEMPLATE_NEXT: &str = include_str!("../../tools/fixtures/templates/qwen3-coder-next.jinja");
const TEMPLATE_NEXT_GGUF: &str = include_str!("../../tools/fixtures/templates/qwen3-coder-next-gguf.jinja");
const TEMPLATE_30B: &str = include_str!("../../tools/fixtures/templates/qwen3-coder-30b-a3b.jinja");

const TOOLS_RAW: &str = r#"[
 {"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
   "s":{"type":"string"},"n":{"type":"integer"},"x":{"type":"number"},"b":{"type":"boolean"},"o":{"type":"object"},"a":{"type":"array"},"m":{"type":["string","null"]},"u":{}},"required":["s"]}}},
 {"type":"function","function":{"name":"g"}}]"#;

fn offered() -> Vec<String> {
    vec!["f".to_string(), "g".to_string()]
}

fn schemas() -> Vec<XmlTool> {
    let body = format!(r#"{{"tools":{TOOLS_RAW}}}"#);
    crate::tools::parse_tools(&body).unwrap().iter().map(schema_of).collect()
}

fn fmt() -> ToolFormat {
    ToolFormat::QwenXml { next: true, schemas: schemas() }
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

/// What the tokenizer does with ChatML messages, as text.
fn chatml(msgs: &[ChatMsg]) -> String {
    let mut s = String::new();
    for m in msgs {
        s.push_str(&format!("<|im_start|>{}\n{}<|im_end|>\n", m.role, m.content));
    }
    s.push_str("<|im_start|>assistant\n");
    s
}

fn rendered(raw: &str, next: bool) -> Result<String, String> {
    let body: Value = serde_json::from_str(raw).unwrap();
    plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::QwenXml { next, schemas: vec![] })).map(|p| chatml(&p.messages))
}

fn args_value(o: &Outcome, i: usize) -> Value {
    serde_json::from_str(&o.calls[i].arguments).unwrap()
}

// ------------------------------------------------------------------ the text literals come from the real templates

/// The literal of a single-quoted Jinja string that contains `marker`, with `\n` unescaped.
fn jinja_literal(template: &str, marker: &str) -> String {
    let line = template.lines().find(|l| l.contains(marker)).expect("line");
    let start = line.find("{{- '").map(|i| i + 5).or_else(|| line.find("{{- \"").map(|i| i + 5)).expect("literal start");
    let end = line.rfind("' }}").or_else(|| line.rfind("\" }}")).expect("literal end");
    line[start..end].replace("\\n", "\n")
}

#[test]
fn literals_match_the_three_real_templates() {
    for (name, t) in [("next", TEMPLATE_NEXT), ("next-gguf", TEMPLATE_NEXT_GGUF), ("30b", TEMPLATE_30B)] {
        assert_eq!(jinja_literal(t, "If you choose to call a function ONLY"), INSTRUCTIONS, "{name}");
        assert!(t.contains(&format!("\"<|im_start|>system\\n{DEFAULT_SYSTEM}\"")), "{name}: default system");
        assert!(t.contains(&format!("\"{}\"", TOOLS_HEAD.trim_end_matches("<tools>").replace('\n', "\\n"))), "{name}: tools head");
        assert!(t.contains("{{- \"<tools>\" }}") && t.contains("{{- \"\\n</tools>\" }}"), "{name}");
    }
    // the GGUF of unsloth/Qwen3-Coder-Next-GGUF embeds the Next template without the `| safe` filters
    let norm = |t: &str| t.replace(" | safe", "").replace("tojson )", "tojson)");
    assert_eq!(norm(TEMPLATE_NEXT_GGUF), norm(TEMPLATE_NEXT));
    // the two variants differ exactly where `next` switches
    assert!(TEMPLATE_NEXT.contains("args_value if args_value is string else args_value | tojson"));
    assert!(TEMPLATE_30B.contains("args_value | tojson | safe if args_value is mapping"));
    assert!(TEMPLATE_NEXT.contains("{{- '\\n<tool_response>\\n' }}") && TEMPLATE_30B.contains("{{- '<tool_response>\\n' }}"));
    assert!(TEMPLATE_30B.contains("{{- '\\n</tool_response>\\n' }}") && TEMPLATE_NEXT.contains("{{- '\\n</tool_response>' }}"));
}

// ------------------------------------------------------------------ prompt side

const T_WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"  Get the weather of a city. ","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City name"},"days":{"type":"integer","default":3,"minimum":1}},"required":["city"]}}}"#;
const B_WEATHER: &str = "\n<function>\n<name>get_weather</name>\n<description>Get the weather of a city.</description>\n<parameters>\n<parameter>\n<name>city</name>\n<type>string</type>\n<description>City name</description>\n</parameter>\n<parameter>\n<name>days</name>\n<type>integer</type>\n<default>3</default>\n<minimum>1</minimum>\n</parameter>\n<required>[\"city\"]</required>\n</parameters>\n</function>";

fn head(system: &str) -> String {
    format!("<|im_start|>system\n{system}\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>")
}

#[test]
fn first_turn_matches_the_template() {
    let raw = format!(r#"{{"tools":[{T_WEATHER}],"messages":[{{"role":"user","content":"Weather in Paris?"}}]}}"#);
    let want = format!("{}{B_WEATHER}\n</tools>{INSTRUCTIONS}<|im_end|>\n<|im_start|>user\nWeather in Paris?<|im_end|>\n<|im_start|>assistant\n", head(DEFAULT_SYSTEM));
    assert_eq!(rendered(&raw, true).unwrap(), want);
    // the 30B template writes this first turn the same way
    assert_eq!(rendered(&raw, false).unwrap(), want);
}

#[test]
fn client_system_two_tools_and_extra_keys() {
    // a tool without parameters or description, with an extra key on the function; a property with an enum and a flag
    let raw = r#"{"tools":[{"type":"function","function":{"name":"ping","strict":true}},{"type":"function","function":{"name":"pick","parameters":{"type":"object","properties":{"unit":{"type":"string","enum":["c","f"],"nullable":true}},"additionalProperties":false}}}],"messages":[{"role":"system","content":"Be brief."},{"role":"user","content":"hi"}]}"#;
    let tools_next = "\n<function>\n<name>ping</name>\n<parameters>\n</parameters>\n<strict>true</strict>\n</function>\n<function>\n<name>pick</name>\n<parameters>\n<parameter>\n<name>unit</name>\n<type>string</type>\n<enum>[\"c\", \"f\"]</enum>\n<nullable>true</nullable>\n</parameter>\n<additionalProperties>false</additionalProperties>\n</parameters>\n</function>";
    let want = |tools: &str| format!("{}{tools}\n</tools>{INSTRUCTIONS}<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n", head("Be brief."));
    assert_eq!(rendered(raw, true).unwrap(), want(tools_next));
    // 30B: booleans go through `| string` (Python's True / False); lists and objects through tojson
    let tools_30b = tools_next.replace("<strict>true", "<strict>True").replace("<nullable>true", "<nullable>True").replace("<additionalProperties>false", "<additionalProperties>False");
    assert_eq!(rendered(raw, false).unwrap(), want(&tools_30b));
}

const HISTORY: &str = r#"{"tools":[{"type":"function","function":{"name":"f"}}],"messages":[
    {"role":"user","content":"u1"},
    {"role":"assistant","content":"  Let me check.  ","tool_calls":[
        {"id":"c1","type":"function","function":{"name":"f","arguments":"{\"city\":\"Paris\",\"days\":2,\"flag\":true,\"o\":{\"a\":[1,2]},\"n\":null,\"t\":\"l1\\nl2\"}"}},
        {"id":"c2","type":"function","function":{"name":"g","arguments":""}}]},
    {"role":"tool","tool_call_id":"c1","content":"r1"},
    {"role":"tool","tool_call_id":"c2","content":"r2"},
    {"role":"assistant","content":"done"},
    {"role":"user","content":"u2"},
    {"role":"assistant","content":null,"tool_calls":[{"id":"c3","type":"function","function":{"name":"f","arguments":"{}"}}]},
    {"role":"tool","tool_call_id":"c3","content":"r3"}]}"#;

#[test]
fn history_matches_the_template() {
    let t = rendered(HISTORY, true).unwrap();
    let from = t.find("<|im_start|>user\nu1").unwrap();
    let want = "<|im_start|>user\nu1<|im_end|>\n\
<|im_start|>assistant\nLet me check.\n\n<tool_call>\n<function=f>\n<parameter=city>\nParis\n</parameter>\n<parameter=days>\n2\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n<parameter=o>\n{\"a\": [1, 2]}\n</parameter>\n<parameter=n>\nnull\n</parameter>\n<parameter=t>\nl1\nl2\n</parameter>\n</function>\n</tool_call>\n<tool_call>\n<function=g>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>user\n<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n</tool_response><|im_end|>\n\
<|im_start|>assistant\ndone<|im_end|>\n\
<|im_start|>user\nu2<|im_end|>\n\
<|im_start|>assistant\n<tool_call>\n<function=f>\n</function>\n</tool_call><|im_end|>\n\
<|im_start|>user\n<tool_response>\nr3\n</tool_response><|im_end|>\n\
<|im_start|>assistant\n";
    assert_eq!(&t[from..], want);
    // 30B: Python's str() for scalars, and every tool turn ends with a newline before <|im_end|>
    let t30 = rendered(HISTORY, false).unwrap();
    let w30 = want.replace("<parameter=flag>\ntrue", "<parameter=flag>\nTrue").replace("<parameter=n>\nnull", "<parameter=n>\nNone").replace("</tool_response><|im_end|>", "</tool_response>\n<|im_end|>");
    assert_eq!(&t30[t30.find("<|im_start|>user\nu1").unwrap()..], w30);
}

#[test]
fn history_without_tools_and_bad_history() {
    // tool_choice none: the model does not see the tools (no default system either), the history is still written
    let raw = r#"{"tool_choice":"none","messages":[{"role":"user","content":"u"},{"role":"assistant","tool_calls":[{"id":"1","type":"function","function":{"name":"f","arguments":"{\"k\":\"v\"}"}}]},{"role":"tool","content":"r"}]}"#;
    let t = rendered(raw, true).unwrap();
    assert_eq!(t, "<|im_start|>user\nu<|im_end|>\n<|im_start|>assistant\n<tool_call>\n<function=f>\n<parameter=k>\nv\n</parameter>\n</function>\n</tool_call><|im_end|>\n<|im_start|>user\n<tool_response>\nr\n</tool_response><|im_end|>\n<|im_start|>assistant\n");
    // a system message without tools stays alone
    let raw = r#"{"tool_choice":"none","messages":[{"role":"system","content":"S"},{"role":"user","content":"u"},{"role":"tool","content":"r"}]}"#;
    assert!(rendered(raw, true).unwrap().starts_with("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nu<|im_end|>\n"));
    // errors, not a torn prompt
    for (bad, word) in [
        (r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"{nope"}}]}]}"#, "valid JSON"),
        (r#"{"messages":[{"role":"assistant","tool_calls":[{"function":{"name":"f","arguments":"[1]"}}]}]}"#, "JSON object"),
        (r#"{"messages":[{"role":"tool","content":"r"}]}"#, "first message"),
        (r#"{"messages":[{"role":"system","content":"s"},{"role":"tool","content":"r"}]}"#, "first message"),
    ] {
        let e = rendered(bad, true).unwrap_err();
        assert!(e.contains(word), "{bad}: {e}");
    }
}

#[test]
fn schemas_are_filled_in_by_plan_and_none_clears_the_offer() {
    let raw = format!(r#"{{"tools":{TOOLS_RAW},"messages":[{{"role":"user","content":"x"}}]}}"#);
    let body: Value = serde_json::from_str(&raw).unwrap();
    let p = plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::QwenXml { next: true, schemas: vec![] })).unwrap();
    assert_eq!(p.offered, offered());
    match &p.fmt {
        ToolFormat::QwenXml { next: true, schemas: s } => {
            assert_eq!(s.len(), 2);
            let f = &s[0];
            let kinds: Vec<(&str, u8, bool)> = f.params.iter().map(|p| (p.name.as_str(), p.kinds, p.required)).collect();
            assert_eq!(kinds, vec![("s", STR, true), ("n", INT, false), ("x", NUM, false), ("b", BOOL, false), ("o", OBJ, false), ("a", ARR, false), ("m", STR | NULL, false), ("u", 0, false)]);
            assert!(s[1].params.is_empty());
        }
        other => panic!("{other:?}"),
    }
    // a named choice keeps only that tool's schema
    let named = format!(r#"{{"tools":{TOOLS_RAW},"tool_choice":{{"type":"function","function":{{"name":"g"}}}},"messages":[{{"role":"user","content":"x"}}]}}"#);
    let b: Value = serde_json::from_str(&named).unwrap();
    let p = plan(&b, named.as_bytes(), &ToolSupport::Yes(ToolFormat::QwenXml { next: true, schemas: vec![] })).unwrap();
    assert!(matches!(&p.fmt, ToolFormat::QwenXml { schemas, .. } if schemas.len() == 1 && schemas[0].name == "g"));
    // forced choices are enforced by the XML grammar (`xml_forced.rs`; the refusal of unsupported schemas is tested there)
    let g = crate::forced::grammar(&b, &p.fmt, &p.offered, &p.choice).unwrap().expect("a grammar");
    assert!(g.matches(b"<tool_call>\n<function=g>\n</function>\n</tool_call>"));
    assert!(!g.matches(b"<tool_call>\n<function=f>\n<parameter=s>\nx\n</parameter>\n</function>\n</tool_call>"));
    assert!(crate::forced::grammar(&body, &p.fmt, &offered(), &crate::tools::ToolChoice::Auto).unwrap().is_none());
    let d = ToolSupport::Yes(fmt()).describe();
    assert_eq!((d["format"].as_str(), d["forced_choice"].as_bool()), (Some("qwen_xml"), Some(true)));
}

// ------------------------------------------------------------------ output side

#[test]
fn typed_values_and_exact_strings() {
    let text = "Checking.\n<tool_call>\n<function=f>\n<parameter=s>\n123\n</parameter>\n<parameter=n>\n5\n</parameter>\n<parameter=x>\n2.5\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n<parameter=o>\n{\"k\": [1, 2]}\n</parameter>\n<parameter=a>\n[1, \"two\"]\n</parameter>\n<parameter=m>\nnull\n</parameter>\n<parameter=u>\n12\n</parameter>\n</function>\n</tool_call>";
    let o = parse_text(text);
    assert_eq!(o.error, None);
    assert_eq!(o.content.as_deref(), Some("Checking."));
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.calls[0].name, "f");
    // model order is kept, the string parameter stays text although it looks like a number
    assert_eq!(o.calls[0].arguments, r#"{"s":"123","n":5,"x":2.5,"b":true,"o":{"k":[1,2]},"a":[1,"two"],"m":null,"u":12}"#);
    // mixed and untyped parameters: JSON when the whole value is JSON of an allowed type, text otherwise
    let o = parse_text("<tool_call>\n<function=f>\n<parameter=s>\ntrue\n</parameter>\n<parameter=m>\nnullx\n</parameter>\n<parameter=u>\n\"quoted\"\n</parameter>\n</function>\n</tool_call>");
    assert_eq!(o.calls[0].arguments, r#"{"s":"true","m":"nullx","u":"\"quoted\""}"#);
    // a function without parameters, and `</tool_call>` missing after a complete `</function>`
    let o = parse_text("<tool_call>\n<function=g>\n</function>");
    assert_eq!((o.error, o.calls.iter().map(|c| (c.name.as_str(), c.arguments.as_str())).collect::<Vec<_>>()), (None, vec![("g", "{}")]));
}

#[test]
fn string_values_are_exact() {
    let call = |v: &str| format!("<tool_call>\n<function=f>\n<parameter=s>\n{v}\n</parameter>\n</function>\n</tool_call>");
    for v in ["plain", "", "\nstarts with a blank line", "ends with a blank line\n", "two\nlines", "  padded  ", "tab\tand \"quotes\" and \\ and é", "<tool_call> in the middle", "</function> and </tool_call> in the middle", "</parameter> on one line", "x\n</parameter>y", "a < b > c"] {
        let o = parse_text(&call(v));
        assert_eq!(o.error, None, "{v:?}");
        assert_eq!(args_value(&o, 0)["s"], json!(v), "{v:?}");
    }
}

#[test]
fn closing_tag_text_inside_a_value() {
    // the value holds a line that is the closing tag, but what follows is not the next parameter or `</function>`: the value goes on
    let text = "<tool_call>\n<function=f>\n<parameter=s>\nfirst\n</parameter>\nstill the value\n</parameter>\n<parameter=n>\n7\n</parameter>\n</function>\n</tool_call>";
    let o = parse_text(text);
    assert_eq!(o.error, None);
    assert_eq!(o.calls[0].arguments, r#"{"s":"first\n</parameter>\nstill the value","n":7}"#);
}

#[test]
fn two_calls_stay_two_calls() {
    let text = "A\n<tool_call>\n<function=f>\n<parameter=s>\none\n</parameter>\n</function>\n</tool_call>\nB\n<tool_call>\n<function=g>\n</function>\n</tool_call>\n<tool_call>\n<function=f>\n<parameter=s>\ntwo\n</parameter>\n</function>\n</tool_call>\nC";
    let o = parse_text(text);
    assert_eq!(o.error, None);
    assert_eq!(o.content.as_deref(), Some("A\nB\nC"));
    assert_eq!(o.calls.iter().map(|c| (c.id.as_str(), c.name.as_str(), c.arguments.as_str())).collect::<Vec<_>>(), vec![("call_1", "f", r#"{"s":"one"}"#), ("call_2", "g", "{}"), ("call_3", "f", r#"{"s":"two"}"#)]);
}

#[test]
fn a_naked_function_opener_is_a_call_only_for_an_offered_function() {
    // Qwen3-Coder sometimes omits <tool_call>
    let o = parse_text("Sure.\n<function=g>\n</function>\n</tool_call>");
    assert_eq!((o.error.clone(), o.content.as_deref(), o.calls.len()), (None, Some("Sure."), 1));
    // not offered: plain text, no error (it is code in the answer)
    let t = "Use `<function=h>` like this.";
    let o = parse_text(t);
    assert_eq!((o.content.as_deref(), o.calls.len(), o.error), (Some(t), 0, None));
    // offered but broken: text with the error, not a call
    let o = parse_text("<function=f>\n<parameter=s>\nx");
    assert!(o.calls.is_empty() && o.error.is_some());
}

#[test]
fn a_call_that_does_not_validate_is_text_and_never_a_wrong_call() {
    let cases: [(&str, &str); 16] = [
        ("<tool_call>\n<function=zzz>\n</function>\n</tool_call>", "is not in `tools`"),
        ("<tool_call>\n<function=f>\n<parameter=nope>\nx\n</parameter>\n</function>\n</tool_call>", "not declared"),
        ("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=s>\nb\n</parameter>\n</function>\n</tool_call>", "repeated"),
        ("<tool_call>\n<function=f>\n</function>\n</tool_call>", "required parameter `s`"),
        ("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=n>\n5.5\n</parameter>\n</function>\n</tool_call>", "integer"),
        ("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=n>\nfive\n</parameter>\n</function>\n</tool_call>", "integer"),
        ("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=b>\nTrue\n</parameter>\n</function>\n</tool_call>", "boolean"),
        ("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=o>\n[1]\n</parameter>\n</function>\n</tool_call>", "object"),
        // cut by the token limit, at several places
        ("<tool_call>\n<function=f>\n<parameter=s>\nhalf of a val", "not closed"),
        ("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>", "not closed"),
        ("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<param", "not closed"),
        ("<tool_call>\n<function=f", "not closed"),
        ("<tool_call>\n", "does not start"),
        ("<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>", "does not start"),
        ("<tool_call>\n<function=g>\n<junk>\n</function>\n</tool_call>", "unexpected text"),
        // one good call and one bad: all or nothing
        ("<tool_call>\n<function=g>\n</function>\n</tool_call>\n<tool_call>\n<function=f>\n</function>\n</tool_call>", "required parameter"),
    ];
    for (text, why) in cases {
        let o = parse_text(text);
        assert!(o.calls.is_empty(), "{text}");
        assert_eq!(o.content.as_deref(), Some(text), "the raw text comes back as content");
        assert!(o.error.as_deref().unwrap_or("").contains(why), "{text}: {:?}", o.error);
    }
}

// ------------------------------------------------------------------ a naive reference parser (from the grammar, independent of the code)

#[derive(Debug, PartialEq)]
struct RefCall {
    name: String,
    args: serde_json::Map<String, Value>,
}

/// `(parameter, raw value)` pairs up to `</function>`; tries every possible end of a value, first that parses to the end wins.
fn ref_params(s: &str) -> Option<(Vec<(String, String)>, &str)> {
    let t = s.trim_start();
    if let Some(r) = t.strip_prefix("</function>") {
        return Some((vec![], r));
    }
    let r = t.strip_prefix("<parameter=")?;
    let (name, r) = r.split_once('>')?;
    let r = r.strip_prefix('\n').unwrap_or(r);
    for (i, _) in r.match_indices("\n</parameter>") {
        let after = &r[i + 13..];
        let after = after.strip_prefix('\n').unwrap_or(after);
        if let Some((mut more, fin)) = ref_params(after) {
            let mut v = vec![(name.to_string(), r[..i].to_string())];
            v.append(&mut more);
            return Some((v, fin));
        }
    }
    None
}

/// The test schema by hand: s string (required), n integer, x number, b boolean, o object, a array, m string or null, u anything.
fn ref_typed(name: &str, raw: &str) -> Option<Value> {
    let t = raw.trim();
    let non_string = || serde_json::from_str::<Value>(t).ok().filter(|v| !v.is_string());
    match name {
        "s" => Some(json!(raw)),
        "n" => serde_json::from_str::<i64>(t).ok().map(|n| json!(n)),
        "x" => serde_json::from_str::<f64>(t).ok().map(|n| json!(n)),
        "b" => serde_json::from_str::<bool>(t).ok().map(|n| json!(n)),
        "o" => non_string().filter(Value::is_object),
        "a" => non_string().filter(Value::is_array),
        "m" => Some(if t == "null" { Value::Null } else { json!(raw) }),
        "u" => Some(non_string().unwrap_or_else(|| json!(raw))),
        _ => None,
    }
}

fn ref_parse(text: &str) -> Vec<RefCall> {
    let mut out = Vec::new();
    // the first call opens with <tool_call> or, when the model forgot it, with a complete <function=NAME> of an offered function
    let Some(mut at) = ["<tool_call>", "<function=f>", "<function=g>"].iter().filter_map(|o| text.find(o)).min() else { return out };
    loop {
        let t = text[at..].strip_prefix("<tool_call>").map(str::trim_start).unwrap_or(&text[at..]);
        let Some(r) = t.strip_prefix("<function=") else { return vec![] };
        let Some((name, r)) = r.split_once('>') else { return vec![] };
        if name != "f" && name != "g" {
            return vec![];
        }
        let r = r.strip_prefix('\n').unwrap_or(r);
        let Some((params, rest)) = ref_params(r) else { return vec![] };
        let mut args = serde_json::Map::new();
        for (k, raw) in &params {
            if name == "g" || args.contains_key(k) {
                return vec![];
            }
            let Some(v) = ref_typed(k, raw) else { return vec![] };
            args.insert(k.clone(), v);
        }
        if name == "f" && !args.contains_key("s") {
            return vec![];
        }
        out.push(RefCall { name: name.to_string(), args });
        match rest.find("<tool_call>") {
            Some(p) => at = text.len() - rest.len() + p,
            None => return out,
        }
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }
}

const PIECES: [&str; 16] = ["a", "b ", "\n", "\n", " ", "<", ">", "</parameter>", "</function>", "</tool_call>", "<tool_call>", "<parameter=x>", "é", "\\", "\"", "{"];

/// A tricky string value that survives a round trip (no `\n</parameter>` followed by the next parameter or `</function>`).
fn tricky(rng: &mut Rng) -> String {
    loop {
        let n = rng.below(10);
        let s: String = (0..n).map(|_| PIECES[rng.below(PIECES.len())]).collect();
        let mut ambiguous = false;
        for (i, _) in s.match_indices("\n</parameter>") {
            let after = &s[i + 13..];
            let t = after.strip_prefix('\n').unwrap_or(after).trim_start();
            if t.starts_with("<parameter=") || t.starts_with("</function>") {
                ambiguous = true;
            }
        }
        // the value must not read as the JSON of a type the parameter `u` would take (never produced for `u`, see below)
        if !ambiguous {
            return s;
        }
    }
}

/// A random valid call to `f` as the template writes it, and the arguments it must give back.
fn gen_call(rng: &mut Rng) -> (String, serde_json::Map<String, Value>) {
    let mut args = serde_json::Map::new();
    let mut text = String::from("<tool_call>\n<function=f>\n");
    let mut put = |text: &mut String, k: &str, raw: String, v: Value| {
        text.push_str(&format!("<parameter={k}>\n{raw}\n</parameter>\n"));
        args.insert(k.to_string(), v);
    };
    let s = tricky(rng);
    put(&mut text, "s", s.clone(), json!(s));
    if rng.below(2) == 0 {
        let n = rng.below(1000) as i64 - 500;
        put(&mut text, "n", n.to_string(), json!(n));
    }
    if rng.below(2) == 0 {
        put(&mut text, "b", "false".into(), json!(false));
    }
    if rng.below(2) == 0 {
        let v = json!({ "k": [rng.below(10), tricky(rng)], "z": null });
        put(&mut text, "o", v.to_string(), v);
    }
    if rng.below(2) == 0 {
        let m = tricky(rng);
        // a string that is exactly `null` would read as null
        if m.trim() != "null" {
            put(&mut text, "m", m.clone(), json!(m));
        }
    }
    if rng.below(3) == 0 {
        put(&mut text, "u", "hello world".into(), json!("hello world"));
    }
    text.push_str("</function>\n</tool_call>");
    (text, args)
}

#[test]
fn roundtrip_against_the_reference_parser() {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let mut total = 0;
    for _ in 0..400 {
        let k = 1 + rng.below(3);
        let calls: Vec<_> = (0..k).map(|_| gen_call(&mut rng)).collect();
        let sep = ["\n", "\n\n", " ", ""][rng.below(4)];
        let prefix = ["", "Sure.\n", "I will look.\n\n"][rng.below(3)];
        let text = format!("{prefix}{}", calls.iter().map(|(t, _)| t.as_str()).collect::<Vec<_>>().join(sep));
        let o = parse_text(&text);
        assert_eq!(o.error, None, "{text:?}");
        assert_eq!(o.calls.len(), calls.len(), "{text:?}");
        for (c, (_, want)) in o.calls.iter().zip(&calls) {
            let got: Value = serde_json::from_str(&c.arguments).unwrap();
            assert_eq!(got, Value::Object(want.clone()), "{text:?}");
        }
        // the reference agrees with the generator and with the code
        let r = ref_parse(&text);
        assert_eq!(r.len(), calls.len(), "reference: {text:?}");
        for (rc, (_, want)) in r.iter().zip(&calls) {
            assert_eq!(&rc.args, want, "reference: {text:?}");
        }
        total += calls.len();
    }
    assert!(total > 400);
}

#[test]
fn mutated_outputs_never_panic_and_agree_with_the_reference() {
    let mut rng = Rng(0xD1B5_4A32_D192_ED03);
    let junk = ["", "<", "</", ">", "\n", "<parameter=", "</parameter>", "</function>", "<function=f>", "<tool_call>", "é", "\u{0}"];
    let (mut valid, mut invalid) = (0, 0);
    for round in 0..300 {
        let (base, _) = gen_call(&mut rng);
        let mut text = base.clone();
        match round % 4 {
            // cut at a random character boundary
            0 => {
                let cuts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
                text.truncate(cuts[rng.below(cuts.len())]);
            }
            // delete one character
            1 => {
                let cuts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
                text.remove(cuts[rng.below(cuts.len())]);
            }
            // insert junk
            2 => {
                let cuts: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
                text.insert_str(cuts[rng.below(cuts.len())], junk[rng.below(junk.len())]);
            }
            _ => {}
        }
        let o = parse_text(&text);
        if o.calls.is_empty() {
            invalid += 1;
            assert_eq!(o.content.as_deref(), Some(text.as_str()), "no call: the raw text comes back");
        } else {
            valid += 1;
            assert_eq!(o.error, None, "{text:?}");
        }
        for c in &o.calls {
            assert!(offered().contains(&c.name), "{text:?}");
            assert!(serde_json::from_str::<Value>(&c.arguments).unwrap().is_object(), "{text:?}");
        }
        // what the code takes as calls, the reference takes too, with the same arguments; what the reference refuses, the code refuses
        let r = ref_parse(&text);
        assert_eq!(o.calls.len(), r.len(), "reference disagrees on {text:?}: {o:?} vs {r:?}");
        for (c, rc) in o.calls.iter().zip(&r) {
            assert_eq!(serde_json::from_str::<Value>(&c.arguments).unwrap(), Value::Object(rc.args.clone()), "{text:?}");
        }
    }
    assert!(valid > 20 && invalid > 20, "the corpus must cover both: {valid} valid, {invalid} invalid");
}

#[test]
fn a_cut_never_produces_a_partial_call() {
    let text = "Go.\n<tool_call>\n<function=f>\n<parameter=s>\nhello\n</parameter>\n<parameter=n>\n42\n</parameter>\n</function>\n</tool_call>";
    let end_of_function = text.find("</function>").unwrap() + "</function>".len();
    for cut in (0..=text.len()).filter(|c| text.is_char_boundary(*c)) {
        let o = parse_text(&text[..cut]);
        if cut < end_of_function {
            assert!(o.calls.is_empty(), "cut {cut}: {o:?}");
        } else {
            assert_eq!(o.calls.len(), 1, "cut {cut}");
            assert_eq!(args_value(&o, 0), json!({"s": "hello", "n": 42}));
        }
    }
}

#[test]
fn hostile_inputs_stay_fast_and_quiet() {
    let t0 = std::time::Instant::now();
    let many_openers = "<tool_call>".repeat(20_000);
    assert!(parse_text(&many_openers).calls.is_empty());
    let many_markers = format!("<tool_call>\n<function=f>\n<parameter=s>\n{}", "\n</parameter>\nx".repeat(20_000));
    assert!(parse_text(&many_markers).calls.is_empty());
    let many_spaces = format!("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>{}", " ".repeat(200_000));
    assert!(parse_text(&many_spaces).calls.is_empty());
    let deep = format!("<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=a>\n{}{}\n</parameter>\n</function>", "[".repeat(5000), "]".repeat(5000));
    assert!(parse_text(&deep).calls.is_empty(), "nesting too deep is an error, not a stack overflow");
    let unicode = "<tool_call>\n<function=f>\n<parameter=s>\n日本語\u{1F600}\n</parameter>\n</function>\n</tool_call>";
    assert_eq!(args_value(&parse_text(unicode), 0), json!({"s": "日本語\u{1F600}"}));
    assert!(t0.elapsed().as_secs() < 20, "took {:?}", t0.elapsed());
}

// ------------------------------------------------------------------ streaming

fn run_stream(pieces: &[&str]) -> (String, Vec<String>, Outcome) {
    let mut s = ToolStream::new(&fmt(), &offered());
    let mut live = Vec::new();
    for p in pieces {
        live.push(s.feed(p));
    }
    let d = s.finish(&mut ids());
    let mut content: String = live.concat();
    content.push_str(&d.tail);
    (content, live, d.outcome)
}

#[test]
fn stream_assembly_is_independent_of_how_the_text_is_cut() {
    let text = "Let me look.\n<tool_call>\n<function=f>\n<parameter=s>\nä < b\n</parameter>\n<parameter=n>\n3\n</parameter>\n</function>\n</tool_call>";
    for cut in (0..=text.len()).filter(|c| text.is_char_boundary(*c)) {
        let (content, live, o) = run_stream(&[&text[..cut], &text[cut..]]);
        assert_eq!(content, "Let me look.", "cut {cut}");
        assert_eq!(o.calls.len(), 1, "cut {cut}");
        assert!(live.iter().all(|e| !e.contains("<tool") && !e.contains("<func")), "the opener never leaks (cut {cut}): {live:?}");
    }
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (content, live, o) = run_stream(&pieces);
    assert_eq!((content.as_str(), o.calls.len()), ("Let me look.", 1));
    assert_eq!(live.concat(), "Let me look.", "the text before the call came out live");
}

#[test]
fn stream_never_leaks_the_opener() {
    // every prefix of both openers at the end of a chunk is held back, then released as text when it was not an opener
    let text = "x <tool_ca and <function=g> is not this one <function= a <function=zz> done";
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (content, _, o) = run_stream(&pieces);
    // `<function=g>` is an offered function: from there it is a (broken) call, so the whole text is returned once, raw
    assert!(o.calls.is_empty());
    assert_eq!(content, text);
    let plain = "x <tool_ca and <function=zz> and <func";
    let chars: Vec<String> = plain.chars().map(String::from).collect();
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (content, live, o) = run_stream(&pieces);
    assert_eq!(content, plain);
    assert!(o.calls.is_empty() && o.error.is_none());
    // an opener split across chunks is never emitted as text
    let (_, live2, o2) = run_stream(&["ok <tool", "_call>\n<function=g>\n</function>\n</tool_call>"]);
    assert_eq!(o2.calls.len(), 1);
    assert!(live2.iter().all(|e| !e.contains("<tool")), "{live2:?}");
    // the held-back tail is delivered at the end at the latest, nothing is lost
    assert!(live.concat().len() <= plain.len());
}

#[test]
fn stream_invalid_call_comes_back_as_raw_content_once() {
    let text = "Fine.\n<tool_call>\n<function=f>\n<parameter=s>\nhalf";
    for cut in (0..=text.len()).filter(|c| text.is_char_boundary(*c)) {
        let (content, _, o) = run_stream(&[&text[..cut], &text[cut..]]);
        assert_eq!(content, text, "cut {cut}");
        assert!(o.calls.is_empty() && o.error.is_some());
    }
}

#[test]
fn stream_plain_text_flows_live_and_keeps_whitespace() {
    let text = "Hello <world>, 1 < 2, <tool> and <function> are not calls.\n\nEnd ";
    let chars: Vec<String> = text.chars().map(String::from).collect();
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (content, live, o) = run_stream(&pieces);
    assert_eq!(content, text);
    assert!(o.calls.is_empty() && o.error.is_none());
    assert!(live.concat().len() > text.len() - 14, "most of it came out before the end");
}

// ------------------------------------------------------------------ the fixture the lead runs against llama.cpp

/// `tools/fixtures/qwen-xml-tool-prompts.json` holds requests for llama-server's /apply-template with the prompt Buriti must
/// write (`tools/compare-xml-tools.js` compares them on the lead's machine). Here the same requests go through `plan`.
#[test]
fn the_llama_cpp_fixture_matches_the_code() {
    let fixture: Value = serde_json::from_str(include_str!("../../tools/fixtures/qwen-xml-tool-prompts.json")).unwrap();
    let cases = fixture["cases"].as_array().unwrap();
    assert!(cases.len() >= 3);
    let mut seen = 0;
    for c in cases {
        for variant in c["variants"].as_array().unwrap() {
            let next = variant == "next";
            let body = c["request"].to_string();
            let got = rendered_raw(&c["request"], &body, next).unwrap();
            assert_eq!(got, c["expected"].as_str().unwrap(), "{} ({variant})", c["name"]);
            seen += 1;
        }
    }
    assert!(seen >= 4);
}

/// Like `rendered`, but the request is the fixture's: `tools` is read from the raw text, so its key order is the file's.
fn rendered_raw(v: &Value, raw: &str, next: bool) -> Result<String, String> {
    plan(v, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::QwenXml { next, schemas: vec![] })).map(|p| chatml(&p.messages))
}

// ------------------------------------------------------------------ Qwen4-35B-A3B tool calls (qx2, 2026-12-13)
// The prompt side is `render_q4` (the layout of the real template `Qwen4-35B-A3B.jinja`: the tools text first, tool results as their own turn, calls
// written with nothing between them); the output side is the Qwen3-Coder-Next parser. Planted: `BURITI_PLANT_XML=7` writes the argument values the
// 30B way (`True`), `8` gives a tool result the role `user`.

const Q4_BODY: &str = r#"{"tools":[{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"s":{"type":"string"},"n":{"type":"integer"},"b":{"type":"boolean"}},"required":["s"]}}},{"type":"function","function":{"name":"g"}}],"messages":[{"role":"system","content":"S"},{"role":"user","content":"u"},{"role":"assistant","content":"Let me check.  ","tool_calls":[{"id":"c1","type":"function","function":{"name":"f","arguments":"{\"s\":\"a\",\"n\":3,\"b\":true}"}},{"id":"c2","type":"function","function":{"name":"g","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c1","content":"res1"},{"role":"tool","tool_call_id":"c2","content":"res2"},{"role":"user","content":"x"}]}"#;

#[test]
fn qwen4_prompt_side_matches_the_template() {
    let body: Value = serde_json::from_str(Q4_BODY).unwrap();
    let p = plan(&body, Q4_BODY.as_bytes(), &ToolSupport::Yes(ToolFormat::Qwen4Xml { schemas: vec![] })).unwrap();
    let got: Vec<(&str, &str)> = p.messages.iter().map(|m| (m.role.as_str(), m.content.as_str())).collect();
    let tools = "# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n{\"type\": \"function\", \"function\": {\"name\": \"f\", \"description\": \"d\", \"parameters\": {\"type\": \"object\", \"properties\": {\"s\": {\"type\": \"string\"}, \"n\": {\"type\": \"integer\"}, \"b\": {\"type\": \"boolean\"}}, \"required\": [\"s\"]}}}\n{\"type\": \"function\", \"function\": {\"name\": \"g\"}}\n</tools>\n\nIf you choose to call a function, use exactly this format:\n<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n</tool_call>";
    let calls = "<tool_call>\n<function=f>\n<parameter=s>\na\n</parameter>\n<parameter=n>\n3\n</parameter>\n<parameter=b>\ntrue\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call>";
    let asst = format!("Let me check.{calls}");
    let want: Vec<(&str, &str)> = vec![(crate::tools::TOOLS_SYSTEM_ROLE, tools), ("system", "S"), ("user", "u"), ("assistant", asst.as_str()), ("tool", "res1"), ("tool", "res2"), ("user", "x")];
    assert_eq!(got, want);
    // no tools: only the history, no tools message
    let raw = r#"{"messages":[{"role":"user","content":"u"}]}"#;
    let body: Value = serde_json::from_str(raw).unwrap();
    let p = plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::Qwen4Xml { schemas: vec![] })).unwrap();
    assert_eq!(p.messages.len(), 1);
    assert_eq!(p.messages[0].role, "user");
}

#[test]
fn qwen4_tool_json_forms() {
    let j = |s: &str| J::parse(s).unwrap();
    // already in the full form: as it came; a bare `function` entry and a bare function schema are wrapped, `type` first
    assert_eq!(q4_tool_json(&j(r#"{"type":"function","function":{"name":"a"},"x":1}"#)), r#"{"type": "function", "function": {"name": "a"}, "x": 1}"#);
    assert_eq!(q4_tool_json(&j(r#"{"function":{"name":"a"}}"#)), r#"{"type": "function", "function": {"name": "a"}}"#);
    assert_eq!(q4_tool_json(&j(r#"{"name":"a","parameters":{}}"#)), r#"{"type": "function", "function": {"name": "a", "parameters": {}}}"#);
}

#[test]
fn qwen4_calls_are_read_back_and_streamed_like_the_other_xml_calls() {
    let f = ToolFormat::Qwen4Xml { schemas: schemas() };
    let text = "some thinking</think>Let me check.<tool_call>\n<function=f>\n<parameter=s>\nx\n</parameter>\n<parameter=n>\n5\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=g>\n</function>\n</tool_call>";
    let o = parse_output(&f, text, &offered(), &mut ids());
    assert_eq!(o.error, None);
    assert_eq!(o.content.as_deref(), Some("some thinking</think>Let me check."));
    assert_eq!(o.calls.iter().map(|c| (c.name.as_str(), c.arguments.as_str())).collect::<Vec<_>>(), vec![("f", r#"{"s":"x","n":5}"#), ("g", "{}")]);
    // streamed one character at a time, the opener never leaks into the content
    let mut st = ToolStream::new(&f, &offered());
    let mut shown = String::new();
    for ch in text.chars() {
        shown.push_str(&st.feed(&ch.to_string()));
    }
    assert_eq!(shown, "some thinking</think>Let me check.");
    // the description says which format it is, and a forced choice is refused as for the other XML calls
    assert_eq!(ToolSupport::Yes(f).describe()["format"], "qwen4_xml");
}
