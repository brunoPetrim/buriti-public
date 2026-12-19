//! Tests of the MiniCPM5 tool format (`minicpm.rs`). The prompt side is also checked byte for byte against llama.cpp b12606 in the tokenizer tests
//! (`minicpm5_tool_prompts_match_llama_cpp`, `src/native/tokenizer.rs`). Planted bugs (`BURITI_PLANT_TOOLS=30..34`, see `plant` in `minicpm.rs`):
//! 30 `tool_def_sep_replaces_the_marker`; 31 `two_calls_are_separated_by_a_newline` and the fixture test in the tokenizer; 32 `cdata_wraps_what_the_template_wraps`;
//! 33 `cdata_values_are_unwrapped`; 34 `stream_never_leaks_the_opener`. The test `planted_defects_are_caught` proves each one changes the result: run it from
//! the compiled test executable with the variable set, one value per process (it passes when the planted defect is detected).

use serde_json::{json, Value};

use super::*;
use crate::tools::{parse_output, plan, ToolFormat, ToolStream, ToolSupport};

const FIXTURE: &str = include_str!("../../tools/fixtures/tool-prompts/minicpm5.json");

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city"},"days":{"type":"integer"}},"required":["city"]}}}"#;

const TOOLS_RAW: &str = r#"[
 {"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{
   "s":{"type":"string"},"n":{"type":"integer"},"x":{"type":"number"},"b":{"type":"boolean"},"o":{"type":"object"},"a":{"type":"array"},"m":{"type":["string","null"]},"z":{"type":["null","integer"]}},"required":["s"]}}},
 {"type":"function","function":{"name":"g"}}]"#;

fn offered() -> Vec<String> {
    vec!["f".to_string(), "g".to_string()]
}

fn schemas() -> Vec<XmlTool> {
    let body = format!(r#"{{"tools":{TOOLS_RAW}}}"#);
    crate::tools::parse_tools(&body).unwrap().iter().map(crate::tools::xml::schema_of).collect()
}

fn fmt() -> ToolFormat {
    ToolFormat::MiniCpm { schemas: schemas() }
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

/// The chat messages `plan` writes for `messages` (a JSON array text) with the get_weather tool offered.
fn rendered(messages: &str) -> Vec<(String, String)> {
    let raw = format!("{{\"messages\":{messages},\"tools\":[{WEATHER}]}}");
    let body: Value = serde_json::from_str(&raw).unwrap();
    let p = plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::MiniCpm { schemas: vec![] })).unwrap();
    p.messages.iter().map(|m| (m.role.clone(), m.content.clone())).collect()
}

/// The tool text of the template, cut out of the llama.cpp rendering of the first fixture case (so it is not produced by the code under test).
fn defs_from_fixture() -> String {
    let j: Value = serde_json::from_str(FIXTURE).unwrap();
    let p = j["cases"][0]["prompt"].as_str().unwrap().to_string();
    let a = p.find("<|im_start|>system\n").unwrap() + "<|im_start|>system\n".len();
    let b = p.find("<|im_end|>").unwrap();
    p[a..b].to_string()
}

// ------------------------------------------------------------------ prompt side (hand-derived from the template text)

fn sep_ok() -> bool {
    let defs = defs_from_fixture();
    let m = rendered(r#"[{"role":"system","content":"pre <tool_def_sep> post"},{"role":"user","content":"hi"}]"#);
    let plain = rendered(r#"[{"role":"system","content":"S"},{"role":"user","content":"hi"}]"#);
    m[0] == ("system".to_string(), format!("pre {defs} post")) && plain[0].1 == format!("S\n\n{defs}") && m.len() == 2
}

#[test]
fn tool_def_sep_replaces_the_marker() {
    assert!(sep_ok());
    // no tools: the marker is NOT replaced (the template writes the system text as it is)
    let raw = r#"{"messages":[{"role":"system","content":"a <tool_def_sep> b"},{"role":"user","content":"hi"}]}"#;
    let body: Value = serde_json::from_str(raw).unwrap();
    let p = plan(&body, raw.as_bytes(), &ToolSupport::Yes(ToolFormat::MiniCpm { schemas: vec![] })).unwrap();
    assert_eq!(p.messages[0].content, "a <tool_def_sep> b");
}

fn cdata_render_ok() -> bool {
    let m = rendered(
        r#"[{"role":"user","content":"go"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"a\":\"x < y\",\"b\":\"AT&T\",\"c\":\"l1\\nl2\",\"d\":\"plain\",\"e\":\"]]>\"}"}}]}]"#,
    );
    m[2].1
        == "<function name=\"get_weather\"><param name=\"a\"><![CDATA[x < y]]></param><param name=\"b\"><![CDATA[AT&T]]></param><param name=\"c\"><![CDATA[l1\nl2]]></param><param name=\"d\">plain</param><param name=\"e\">]]></param></function>"
}

#[test]
fn cdata_wraps_what_the_template_wraps() {
    // `<`, `&` and a newline wrap the string in CDATA; plain text does not. The text `]]>` alone has none of the three characters... but contains `>` only:
    // the template does not escape anything, so it is written as it is.
    assert!(cdata_render_ok());
}

fn two_calls_ok() -> bool {
    let m = rendered(
        r#"[{"role":"user","content":"go"},{"role":"assistant","content":"Hi","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"A\"}"}},{"id":"c2","type":"function","function":{"name":"get_weather","arguments":"{}"}}]}]"#,
    );
    m[2].1 == "Hi\n<function name=\"get_weather\"><param name=\"city\">A</param></function>\n<function name=\"get_weather\"></function>"
}

#[test]
fn two_calls_are_separated_by_a_newline() {
    assert!(two_calls_ok());
}

#[test]
fn non_string_values_print_as_llama_cpp_prints_them() {
    // evidence: the `argument_types` case of the fixture (list -> elements joined, object -> nothing, null -> nothing, number as sent)
    let m = rendered(
        r#"[{"role":"user","content":"go"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"l\":[\"A\",\"B\"],\"o\":{\"k\":true},\"nul\":null,\"i\":2,\"f\":12.5}"}}]}]"#,
    );
    assert_eq!(m[2].1, "<function name=\"get_weather\"><param name=\"l\">AB</param><param name=\"o\"></param><param name=\"nul\"></param><param name=\"i\">2</param><param name=\"f\">12.5</param></function>");
}

#[test]
fn tool_sep_cuts_the_content_and_the_think_block_stays_in_front() {
    // derived from the Jinja scoping (the splice inside the `for` loop does not leak out): the text after the first marker is dropped, the calls follow the content
    let m = rendered(
        r#"[{"role":"user","content":"go"},{"role":"assistant","content":"<think>why</think>\n\nA<tool_sep>B","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"city\":\"P\"}"}}]}]"#,
    );
    assert_eq!(m[2].1, "<think>why</think>A\n<function name=\"get_weather\"><param name=\"city\">P</param></function>");
}

#[test]
fn consecutive_tool_results_are_one_user_turn() {
    let m = rendered(r#"[{"role":"user","content":"go"},{"role":"tool","content":"a"},{"role":"tool","content":"b\nc"},{"role":"user","content":"x"}]"#);
    assert_eq!(m[2], ("user".to_string(), "<tool_response>\na\n</tool_response>\n<tool_response>\nb\nc\n</tool_response>".to_string()));
    assert_eq!(m.len(), 4);
}

// ------------------------------------------------------------------ the schema bits agree with `xml::schema_of`

#[test]
fn schema_bits_agree_with_the_xml_module() {
    let s = schemas();
    let f = &s[0];
    let kinds = |n: &str| f.params.iter().find(|p| p.name == n).unwrap().kinds;
    assert_eq!((kinds("s"), kinds("n"), kinds("x"), kinds("b"), kinds("o"), kinds("a")), (STR, INT, NUM, BOOL, OBJ, ARR));
    assert_eq!((kinds("m"), kinds("z")), (STR | NULL, NULL | INT));
    assert!(f.params.iter().find(|p| p.name == "s").unwrap().required);
}

// ------------------------------------------------------------------ output side

#[test]
fn a_single_call_with_text_before_it() {
    let o = parse_text("Let me check.\n<function name=\"f\"><param name=\"s\">Paris</param><param name=\"n\">3</param></function>");
    assert!(o.error.is_none(), "{:?}", o.error);
    assert_eq!(o.content.as_deref(), Some("Let me check."));
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.calls[0].name, "f");
    assert_eq!(args_value(&o, 0), json!({"s": "Paris", "n": 3}));
}

#[test]
fn two_calls_stay_two_calls_and_the_text_between_them_is_kept() {
    let o = parse_text("<function name=\"f\"><param name=\"s\">A</param></function>\nthen\n<function name=\"g\"></function>");
    assert!(o.error.is_none());
    assert_eq!(o.calls.len(), 2);
    assert_eq!((o.calls[0].name.as_str(), o.calls[1].name.as_str()), ("f", "g"));
    assert_eq!(o.calls[1].arguments, "{}");
    assert_eq!(o.content.as_deref(), Some("then"));
    assert_ne!(o.calls[0].id, o.calls[1].id);
}

fn cdata_parse_ok() -> bool {
    let o = parse_text("<function name=\"f\"><param name=\"s\"><![CDATA[a < b & c\nline2]]></param></function>");
    let o2 = parse_text("<function name=\"f\"><param name=\"s\"><![CDATA[x]]>y]]></param><param name=\"a\"><![CDATA[[\"a\",\n\"b\"]]]></param></function>");
    o.calls.len() == 1
        && args_value(&o, 0) == json!({"s": "a < b & c\nline2"})
        && o2.calls.len() == 1
        && args_value(&o2, 0) == json!({"s": "x]]>y", "a": ["a", "b"]})
}

#[test]
fn cdata_values_are_unwrapped() {
    // `]]>` inside a value is NOT escaped by the template; the parser ends the value at the first `]]>` that is followed by `</param>`
    assert!(cdata_parse_ok());
}

#[test]
fn values_are_typed_by_the_schema() {
    let t = "<function name=\"f\"><param name=\"s\">  12 </param><param name=\"n\">3</param><param name=\"x\">1.5</param><param name=\"b\">True</param><param name=\"o\">{\"k\": [1, 2]}</param><param name=\"a\">[\"x\", \"y\"]</param><param name=\"m\">hello</param><param name=\"z\"></param></function>";
    let o = parse_text(t);
    assert!(o.error.is_none(), "{:?}", o.error);
    assert_eq!(args_value(&o, 0), json!({"s": "  12 ", "n": 3, "x": 1.5, "b": true, "o": {"k": [1, 2]}, "a": ["x", "y"], "m": "hello", "z": null}));
    // Python `None` is null where null is allowed; `false` and `False` are both booleans
    let o = parse_text("<function name=\"f\"><param name=\"s\">x</param><param name=\"m\">None</param><param name=\"b\">false</param></function>");
    assert_eq!(args_value(&o, 0), json!({"s": "x", "m": null, "b": false}));
}

#[test]
fn a_call_that_does_not_validate_is_text_and_never_a_wrong_call() {
    let bad = [
        "<function name=\"nope\"></function>",
        "<function name=\"f\"></function>",                                                                       // required `s` missing
        "<function name=\"f\"><param name=\"s\">x</param><param name=\"n\">abc</param></function>",             // integer expected
        "<function name=\"f\"><param name=\"s\">x</param><param name=\"n\">1.5</param></function>",             // integer expected
        "<function name=\"f\"><param name=\"s\">x</param><param name=\"q\">1</param></function>",               // undeclared
        "<function name=\"f\"><param name=\"s\">x</param><param name=\"s\">y</param></function>",               // repeated
        "<function name=\"f\"><param name=\"s\">x</param><param name=\"a\">['p', 'q']</param></function>",      // Python list: not accepted
        "<function name=\"f\"><param name=\"s\">hal",                                                             // cut
        "<function name=\"f\"><param name=\"s\">x</param>",                                                       // cut before </function>
        "<function name=\"f\"><param name=\"s\"><![CDATA[x</param></function>",                                  // CDATA never closed
        "<function name=\"f\" ><param name=\"s\">x</param></function>",                                          // malformed tag
        "<function name=\"f\">stray<param name=\"s\">x</param></function>",
    ];
    for t in bad {
        let o = parse_text(&format!("before {t}"));
        assert!(o.calls.is_empty(), "{t}");
        assert!(o.error.is_some(), "{t}");
        assert_eq!(o.content.as_deref(), Some(format!("before {t}").as_str()), "{t}");
    }
    // one bad call among good ones: nothing is returned
    let o = parse_text("<function name=\"g\"></function><function name=\"nope\"></function>");
    assert!(o.calls.is_empty() && o.error.is_some());
}

#[test]
fn text_that_only_mentions_the_tag_is_plain_text() {
    let t = "Write <function ... </function> like this, <function name=f> not quoted.";
    let o = parse_text(t);
    assert!(o.calls.is_empty() && o.error.is_none());
    assert_eq!(o.content.as_deref(), Some(t));
}

#[test]
fn hostile_inputs_never_panic() {
    let pieces = ["<function name=\"", "f", "\">", "<param name=\"", "s", "</param>", "</function>", "<![CDATA[", "]]>", "é", "\n", "<", "\""];
    let mut state = 12345u64;
    for _ in 0..2000 {
        let mut t = String::new();
        for _ in 0..12 {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            t.push_str(pieces[((state >> 33) as usize) % pieces.len()]);
        }
        let o = parse_text(&t);
        // the invariant: a call is returned only with no error
        assert!(o.error.is_none() || o.calls.is_empty());
    }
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

fn chars_of(text: &str) -> Vec<String> {
    text.chars().map(String::from).collect()
}

fn stream_ok() -> bool {
    let text = "ok <function name=\"g\"></function>";
    let chars = chars_of(text);
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (content, live, o) = run_stream(&pieces);
    content == "ok" && o.calls.len() == 1 && live.iter().all(|e| !e.contains('<'))
}

#[test]
fn stream_never_leaks_the_opener() {
    assert!(stream_ok());
    // a prefix of the opener that turns out to be text is released at the end
    let plain = "x <fun and <function nam";
    let chars = chars_of(plain);
    let pieces: Vec<&str> = chars.iter().map(String::as_str).collect();
    let (content, _, o) = run_stream(&pieces);
    assert_eq!(content, plain);
    assert!(o.calls.is_empty() && o.error.is_none());
}

#[test]
fn stream_assembly_is_independent_of_how_the_text_is_cut() {
    let text = "Let me look.\n<function name=\"f\"><param name=\"s\"><![CDATA[ä < b]]></param><param name=\"n\">3</param></function>";
    for cut in (0..=text.len()).filter(|c| text.is_char_boundary(*c)) {
        let (content, live, o) = run_stream(&[&text[..cut], &text[cut..]]);
        assert_eq!(content, "Let me look.", "cut {cut}");
        assert_eq!(o.calls.len(), 1, "cut {cut}");
        assert!(live.iter().all(|e| !e.contains("<func")), "the opener never leaks (cut {cut}): {live:?}");
    }
}

#[test]
fn stream_invalid_call_comes_back_as_raw_content_once() {
    let text = "Fine.\n<function name=\"f\"><param name=\"s\">half";
    for cut in (0..=text.len()).filter(|c| text.is_char_boundary(*c)) {
        let (content, _, o) = run_stream(&[&text[..cut], &text[cut..]]);
        assert_eq!(content, text, "cut {cut}");
        assert!(o.calls.is_empty() && o.error.is_some());
    }
}

#[test]
fn forced_choice_is_enforced_for_this_format() {
    let d = ToolSupport::Yes(ToolFormat::MiniCpm { schemas: vec![] }).describe();
    assert_eq!(d["supported"], true);
    assert_eq!(d["forced_choice"], true); // A24: enforced by `tools/forced_rest.rs`
}

// ------------------------------------------------------------------ teeth

/// `BURITI_PLANT_TOOLS=30..34`: passes only when the planted defect makes the matching check fail (31 is also caught by the fixture test of the tokenizer).
#[test]
fn planted_defects_are_caught() {
    let Ok(n) = std::env::var("BURITI_PLANT_TOOLS") else { return };
    match n.parse::<u8>().unwrap_or(0) {
        30 => assert!(!sep_ok(), "plant 30 must change the system text"),
        31 => assert!(!two_calls_ok(), "plant 31 must change the calls"),
        32 => assert!(!cdata_render_ok(), "plant 32 must change the CDATA text"),
        33 => assert!(!cdata_parse_ok(), "plant 33 must change the parsed value"),
        34 => assert!(!stream_ok(), "plant 34 must leak the opener"),
        _ => {}
    }
}
