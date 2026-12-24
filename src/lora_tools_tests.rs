//! Tests of `lora_tools.rs` (a44). Named `a44_tools_*`. Planted bugs: `BURITI_PLANT_A44_TOOLS=1..10` (see the table of `tools/plants.js`):
//! 1 a call to a tool that is not offered is accepted; 2 the arguments of a call lose the order of the data; 3 `exact_match` ignores the arguments;
//! 4 the required parameters are not checked in the data; 5 a skipped line is not counted; 6 `required_ok` is always true; 7 `name_ok` is always
//! true; 8 the `<tool_response>` wrapper stays in the result; 9 only the first `<tool_call>` of a turn is read; 10 `exact_pct` divides by the
//! number of parsed examples instead of all of them.

use super::*;
use crate::errcode;
use crate::lora_data::{parse, Caps, Parsed};

const TOOLS: &str = r#"[{"type":"function","function":{"name":"get_weather","description":"Weather","parameters":{"type":"object","properties":{"city":{"type":"string"},"unit":{"type":"string"}},"required":["city"]}}},{"type":"function","function":{"name":"get_time","description":"Time","parameters":{"type":"object","properties":{"tz":{"type":"string"}},"required":["tz"]}}}]"#;

fn hermes() -> ToolSupport {
    ToolSupport::Yes(ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None })
}

fn llama3() -> ToolSupport {
    ToolSupport::Yes(ToolFormat::Llama3)
}

fn read(lines: &[String]) -> Result<Parsed, crate::lora_data::DataError> {
    parse("jsonl", &lines.join("\n"), &Caps::default())
}

/// The OpenAI shape: one call whose arguments are an object in the order unit, city (not alphabetical), a result, a final answer.
fn line_a() -> String {
    r#"{"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Weather in Paris in celsius?"},{"role":"assistant","content":null,"tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":{"unit":"c","city":"Paris"}}}]},{"role":"tool","tool_call_id":"c1","content":"{\"temp\": 20}"},{"role":"assistant","content":"It is 20 degrees."}],"tools":@T@}"#.replace("@T@", TOOLS)
}

/// The Hermes / ShareGPT shape: `tools` is a JSON string, the `gpt` turn has text and two `<tool_call>` blocks, the `tool` turn two `<tool_response>` blocks.
fn line_b() -> String {
    r#"{"conversations":[{"from":"system","value":"You are helpful."},{"from":"human","value":"Weather in Paris?"},{"from":"gpt","value":"Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"unit\": \"c\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}\n</tool_call>"},{"from":"tool","value":"<tool_response>\n{\"temp\": 20}\n</tool_response>\n<tool_response>\n{\"time\": \"10:00\"}\n</tool_response>"},{"from":"gpt","value":"It is 20 degrees and 10:00."}],"tools":@T@}"#.replace("@T@", &serde_json::to_string(TOOLS).unwrap())
}

fn one(line: String) -> Example {
    let p = read(&[line]).expect("the line is usable");
    assert_eq!(p.examples.len(), 1);
    p.examples[0].clone()
}

fn pairs(ms: &[ChatMsg]) -> Vec<(String, String)> {
    ms.iter().map(|m| (m.role.clone(), m.content.clone())).collect()
}

#[test]
fn a44_tools_openai_shape_keeps_the_neutral_form_and_the_order_of_the_arguments() {
    let ex = one(line_a());
    let roles: Vec<&str> = ex.msgs.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, ["system", "system", "user", "assistant", "tool", "assistant"]);
    assert!(has_tools(&ex));
    assert!(ex.msgs[0].content.starts_with(TOOLS_MARK) && ex.msgs[0].content.contains("\"name\":\"get_weather\"") && ex.msgs[0].content.contains("\"name\":\"get_time\""));
    let (text, calls) = calls_of(&ex.msgs[3].content).expect("the call message is readable");
    assert_eq!(text, "");
    assert_eq!(calls.len(), 1);
    assert_eq!((calls[0].0.as_str(), calls[0].1.as_str()), ("c1", "get_weather"));
    // the arguments are text in the order of the file, as a client sends them (not sorted)
    assert_eq!(calls[0].2, r#"{"unit":"c","city":"Paris"}"#);
    assert_eq!(ex.msgs[4].content, "{\"temp\": 20}");
    // the sample on the screen shows the call, not the marker
    assert_eq!(ex.answer(), "It is 20 degrees.");
    assert_eq!(display_text(&ex.msgs[3].content), r#"[call: get_weather({"unit":"c","city":"Paris"})]"#);
    assert_eq!(display_text(&ex.msgs[0].content), "[2 tools]");
}

#[test]
fn a44_tools_hermes_shape_reads_text_every_call_and_every_response() {
    let ex = one(line_b());
    let roles: Vec<&str> = ex.msgs.iter().map(|m| m.role.as_str()).collect();
    assert_eq!(roles, ["system", "system", "user", "assistant", "tool", "tool", "assistant"]);
    let (text, calls) = calls_of(&ex.msgs[3].content).unwrap();
    assert_eq!(text, "Let me check.");
    assert_eq!(calls.iter().map(|c| c.1.as_str()).collect::<Vec<_>>(), ["get_weather", "get_time"], "both calls of the turn");
    assert_eq!(calls[0].2, r#"{"city":"Paris","unit":"c"}"#);
    assert_eq!(calls[1].2, r#"{"tz":"CET"}"#);
    // the renderer writes the `<tool_response>` wrapper itself: the data keeps only what is inside
    assert_eq!((ex.msgs[4].content.as_str(), ex.msgs[5].content.as_str()), ("{\"temp\": 20}", "{\"time\": \"10:00\"}"));
    // the ids are made, one per call, and the results are matched to them in order when the request is written
    let (raw, _) = openai_body(&ex, ex.msgs.len()).unwrap();
    let v: Value = serde_json::from_str(&raw).unwrap();
    let ms = v["messages"].as_array().unwrap();
    assert_eq!(ms[2]["tool_calls"].as_array().unwrap().len(), 2);
    assert_eq!(ms[3]["tool_call_id"], ms[2]["tool_calls"][0]["id"]);
    assert_eq!(ms[4]["tool_call_id"], ms[2]["tool_calls"][1]["id"]);
}

#[test]
fn a44_tools_the_training_text_is_what_the_chat_route_writes_for_the_same_history() {
    let ex = one(line_a());
    // the request a client would send for the same history (arguments as the text a client sends)
    let client = r#"{"messages":[{"role":"system","content":"You are helpful."},{"role":"user","content":"Weather in Paris in celsius?"},{"role":"assistant","content":"","tool_calls":[{"id":"c1","type":"function","function":{"name":"get_weather","arguments":"{\"unit\":\"c\",\"city\":\"Paris\"}"}}]},{"role":"tool","tool_call_id":"c1","content":"{\"temp\": 20}"},{"role":"assistant","content":"It is 20 degrees."}],"tools":@T@}"#.replace("@T@", TOOLS);
    let body: Value = serde_json::from_str(&client).unwrap();
    for sup in [hermes(), llama3()] {
        let want = tools::plan(&body, client.as_bytes(), &sup).expect("the chat route can write it").messages;
        let got = render_example(&sup, &ex).expect("the trainer can write it");
        assert_eq!(pairs(&got), pairs(&want), "{}", family_name(&sup));
    }
    // and the literal text, so the test does not only compare a function with itself
    let m = render_example(&hermes(), &ex).unwrap();
    let roles: Vec<&str> = m.iter().map(|x| x.role.as_str()).collect();
    assert_eq!(roles, ["system", "user", "assistant", "user", "assistant"]);
    assert!(m[0].content.starts_with("You are helpful.\n\n# Tools") && m[0].content.contains("<tools>") && m[0].content.contains("\"name\": \"get_weather\""));
    assert_eq!(m[2].content, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"unit\": \"c\", \"city\": \"Paris\"}}\n</tool_call>");
    assert_eq!(m[3].content, "<tool_response>\n{\"temp\": 20}\n</tool_response>");
    let l = render_example(&llama3(), &ex).unwrap();
    assert_eq!(l[0].role, tools::TOOLS_SYSTEM_ROLE);
    assert_eq!(l[2].content, "{\"name\": \"get_weather\", \"parameters\": {\"unit\": \"c\", \"city\": \"Paris\"}}");
    assert_eq!(l[3].role, "ipython");
}

#[test]
fn a44_tools_what_is_trained_is_what_the_engine_reads_back() {
    let ex = one(line_a());
    let case = case_of(&ex).expect("the example calls a function first");
    let plan = case.plan(&hermes()).unwrap();
    // the text of the call turn of the training example, read by the parser of inference, is exactly the gold call
    let trained = render_example(&hermes(), &ex).unwrap();
    let s = score_call(&case.tools, &case.gold, &trained[2].content, &plan.fmt);
    assert_eq!(s, CallScore { parsed: true, name_ok: true, args_valid_json: true, required_ok: true, exact_match: true });
    let plan3 = case.plan(&llama3()).unwrap();
    let trained3 = render_example(&llama3(), &ex).unwrap();
    assert!(score_call(&case.tools, &case.gold, &trained3[2].content, &plan3.fmt).exact_match);
}

#[test]
fn a44_tools_every_skip_reason_is_skipped_and_counted() {
    let no_tools = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"city":"Paris"}}}]}]}"#.to_string();
    let empty_tools = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"ok"}],"tools":[]}"#.to_string();
    let unknown = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"fly","arguments":{"city":"Paris"}}}]}],"tools":@T@}"#.replace("@T@", TOOLS);
    let bad_args = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":"{not json"}}]}],"tools":@T@}"#.replace("@T@", TOOLS);
    let missing = r#"{"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":null,"tool_calls":[{"type":"function","function":{"name":"get_weather","arguments":{"unit":"c"}}}]}],"tools":@T@}"#.replace("@T@", TOOLS);
    let shape = r#"{"messages":[{"role":"wizard","content":"hi"},{"role":"assistant","content":"ok"}],"tools":@T@}"#.replace("@T@", TOOLS);
    let p = read(&[line_a(), no_tools, empty_tools, unknown, bad_args, missing, shape]).unwrap();
    assert_eq!(p.examples.len(), 1, "only the good line is kept");
    let w = p.warnings.iter().find(|w| w.code == "bad_tool_rows").expect("the skipped lines are counted in a warning");
    assert_eq!(w.text_key, "lora_warn_toolrows");
    assert_eq!(w.vars, json!({ "n": 6, "first": 2, "no_tools": 2, "unknown_tool": 1, "bad_args": 1, "missing_required": 1, "bad_shape": 1 }));
    // the same warning, as the terminal says it
    let t = crate::cli::lora_cmd::warning_text(&w.to_json());
    assert!(t.starts_with("6 function-calling examples were skipped"), "{t}");
}

#[test]
fn a44_tools_the_old_formats_are_untouched() {
    let lines = vec![
        r#"{"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":"A"}]}"#.to_string(),
        r#"{"prompt":"Two plus two?","completion":"Four."}"#.to_string(),
        // a result message alone is still an unknown role of the old format, not a function-calling line
        r#"{"messages":[{"role":"tool","content":"x"},{"role":"assistant","content":"y"}]}"#.to_string(),
    ];
    let p = read(&lines).unwrap();
    assert_eq!(p.examples.len(), 2);
    assert!(p.warnings.iter().all(|w| w.code != "bad_tool_rows"));
    assert!(p.warnings.iter().any(|w| w.code == "bad_roles"));
    assert!(p.examples.iter().all(|e| !has_tools(e)));
    // an ordinary example is rendered as its own messages, whatever the family (even one without function calling)
    let m = render_example(&ToolSupport::No("none".to_string()), &p.examples[0]).unwrap();
    assert_eq!(pairs(&m), vec![("user".to_string(), "Q".to_string()), ("assistant".to_string(), "A".to_string())]);
}

#[test]
fn a44_tools_a_family_without_function_calling_or_with_one_call_per_message_says_so() {
    let ex = one(line_a());
    let e = render_example(&ToolSupport::No("no tools in the template".to_string()), &ex).unwrap_err();
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_lora_tools_family"), "{e}");
    // two calls in one turn cannot be written in the Llama 3 format: a coded error, not a wrong text
    let e = render_example(&llama3(), &one(line_b())).unwrap_err();
    assert_eq!(errcode::code_of(&e).as_deref(), Some("err_lora_tools_render"), "{e}");
    // the Hermes format can
    assert!(render_example(&hermes(), &one(line_b())).is_ok());
}

#[test]
fn a44_tools_cases_come_from_the_first_calling_turn() {
    let ex = one(line_a());
    let case = case_of(&ex).unwrap();
    assert_eq!(case.gold, vec![GoldCall { name: "get_weather".to_string(), args: json!({ "city": "Paris", "unit": "c" }) }]);
    assert_eq!(case.body["messages"].as_array().unwrap().len(), 2, "the system and the user message, nothing from the answer");
    let plan = case.plan(&hermes()).unwrap();
    assert_eq!(plan.offered, ["get_weather", "get_time"]);
    let last = plan.messages.last().unwrap();
    assert_eq!((last.role.as_str(), last.content.as_str()), ("user", "Weather in Paris in celsius?"));
    // no case without tools, or when the first answer is plain text
    let plain = Example { msgs: vec![Msg { role: "user".into(), content: "Q".into() }, Msg { role: "assistant".into(), content: "A".into() }] };
    assert!(case_of(&plain).is_none());
    let mut no_call = ex.clone();
    no_call.msgs[3] = Msg { role: "assistant".into(), content: "I will not call anything.".into() };
    assert!(case_of(&no_call).is_none());
}

fn tools_and_gold() -> (Vec<Tool>, Vec<GoldCall>, ToolFormat) {
    let tools = tools::parse_tools(&format!("{{\"tools\":{TOOLS}}}")).unwrap();
    let gold = vec![GoldCall { name: "get_weather".to_string(), args: json!({ "city": "Paris", "unit": "c" }) }];
    (tools, gold, ToolFormat::Hermes { qwen3: false, double_braces: false, default_system: None })
}

fn call(body: &str) -> String {
    format!("<tool_call>\n{body}\n</tool_call>")
}

#[test]
fn a44_tools_scoring_valid_wrong_broken_missing_extra_and_empty() {
    let (tools, gold, fmt) = tools_and_gold();
    let sc = |t: &str| score_call(&tools, &gold, t, &fmt);
    let all = CallScore { parsed: true, name_ok: true, args_valid_json: true, required_ok: true, exact_match: true };
    // valid; the order of the keys does not matter
    assert_eq!(sc(&call(r#"{"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}"#)), all);
    assert_eq!(sc(&call(r#"{"name": "get_weather", "arguments": {"unit": "c", "city": "Paris"}}"#)), all);
    // extra text around a valid call does not count against it (the engine keeps it as content)
    assert_eq!(sc(&format!("Sure, one moment.\n{}\nDone.", call(r#"{"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}"#))), all);
    // another offered tool: read as a call, to the wrong tool
    let s = sc(&call(r#"{"name": "get_time", "arguments": {"tz": "UTC"}}"#));
    assert_eq!(s, CallScore { parsed: true, name_ok: false, args_valid_json: true, required_ok: true, exact_match: false });
    // a tool that is not offered: the engine refuses it, so it is not a call
    assert_eq!(sc(&call(r#"{"name": "fly", "arguments": {"city": "Paris"}}"#)), CallScore::default());
    // broken JSON
    assert_eq!(sc(&call(r#"{"name": "get_weather", "arguments": {"city": }}"#)), CallScore::default());
    // a required parameter missing: a call, the right tool, but not valid for the schema
    let s = sc(&call(r#"{"name": "get_weather", "arguments": {"unit": "c"}}"#));
    assert_eq!(s, CallScore { parsed: true, name_ok: true, args_valid_json: true, required_ok: false, exact_match: false });
    // a different value: everything but the exact match
    let s = sc(&call(r#"{"name": "get_weather", "arguments": {"city": "Rome", "unit": "c"}}"#));
    assert_eq!(s, CallScore { parsed: true, name_ok: true, args_valid_json: true, required_ok: true, exact_match: false });
    // a text and an empty output are not calls
    assert_eq!(sc("It is sunny in Paris."), CallScore::default());
    assert_eq!(sc(""), CallScore::default());
    // two calls where one is wanted
    let two = format!("{}\n{}", call(r#"{"name": "get_weather", "arguments": {"city": "Paris", "unit": "c"}}"#), call(r#"{"name": "get_time", "arguments": {"tz": "UTC"}}"#));
    let s = sc(&two);
    assert!(s.parsed && !s.name_ok && !s.exact_match);
    // the Llama 3 format is read by its own parser
    let s = score_call(&tools, &gold, r#"{"name": "get_weather", "parameters": {"city": "Paris", "unit": "c"}}"#, &ToolFormat::Llama3);
    assert_eq!(s, all);
}

#[test]
fn a44_tools_summary_counts_over_every_example() {
    let all = CallScore { parsed: true, name_ok: true, args_valid_json: true, required_ok: true, exact_match: true };
    let close = CallScore { exact_match: false, ..all.clone() };
    let wrong_tool = CallScore { name_ok: false, exact_match: false, ..all.clone() };
    let s = summarize(&[all.clone(), close, CallScore::default(), wrong_tool]);
    assert_eq!(s, Summary { n: 4, parsed_pct: 75.0, name_ok_pct: 50.0, required_ok_pct: 75.0, exact_pct: 25.0 });
    let j = s.to_json();
    assert_eq!((j["n"].as_u64(), j["exact_pct"].as_f64()), (Some(4), Some(25.0)));
    assert!(s.table().contains("exact call") && s.table().contains("25.0%"));
    assert_eq!(summarize(&[]), Summary::default());
    // one third, one decimal
    let t = summarize(&[all, CallScore::default(), CallScore::default()]);
    assert_eq!(t.exact_pct, 33.3);
}

#[test]
fn a44_tools_the_text_is_cut_at_the_end_of_turn_marker() {
    assert_eq!(cut_at_stop("{\"name\": \"a\"}<|eom_id|>garbage"), "{\"name\": \"a\"}");
    assert_eq!(cut_at_stop("  plain  "), "plain");
}

#[test]
fn a44_tools_a_long_text_is_cut_and_counted() {
    let line = line_a();
    let cut = |s: &str| -> (String, bool) {
        if s.chars().count() > 12 {
            (s.chars().take(12).collect(), true)
        } else {
            (s.to_string(), false)
        }
    };
    let (ex, n) = convert(&line, &cut).unwrap();
    // "Weather in Paris in celsius?" and "It is 20 degrees." are longer than 12 characters; "You are helpful." too; "{\"temp\": 20}" is exactly 12
    assert_eq!(n, 3);
    assert_eq!(ex.msgs[2].content, "Weather in P");
}
