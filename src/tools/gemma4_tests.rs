//! Tests of the Gemma 4 tool format that need no tokenizer (`gemma4.rs`; the prompts against llama.cpp are in `src/native/tokenizer_gemma4_tests.rs`).
//! Planted bugs (`BURITI_PLANT_TOOLS=90..95`, see `plant` in `gemma4.rs`) are caught by: 90 `declarations_match_the_recordings`; 91 (the prompts, in the
//! tokenizer tests); 92 `calls_that_do_not_validate_are_refused`; 93 `calls_are_read_exactly`; 94 `the_stream_never_leaks_the_opener`; 95 `history_numbers_and_names_follow_the_template`.
//! Run the test executable once per value, one value per process.

use serde_json::json;

use super::*;
use crate::tools::{parse_output, parse_tools, plan, ToolFormat, ToolStream, ToolSupport};

const WEATHER: &str = r#"{"type":"function","function":{"name":"get_weather","description":"Weather of a city","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city"},"days":{"type":"integer"}},"required":["city"]}}}"#;
const TRIP: &str = r#"{"type":"function","function":{"name":"plan_trip","description":"Planeja uma viagem – température d'une ville ✓\nsecond line","parameters":{"type":"object","properties":{"stops":{"type":"array","items":{"type":"string"},"description":"Paradas"},"options":{"type":"object","properties":{"fast":{"type":"boolean"}}},"budget":{"type":"number"},"note":{"type":["string","null"]}},"required":["stops"]}}}"#;
const MODE: &str = r#"{"type":"function","function":{"name":"set_mode","description":"Mode","parameters":{"type":"object","properties":{"opts":{"type":"object","properties":{"tags":{"type":"array","items":{"type":"string"}},"deep":{"type":"boolean"}},"required":["deep"]},"mode":{"type":"string","enum":["fast","slow"]},"items":{"type":"array","items":{"type":"object","properties":{"id":{"type":"integer"}},"required":["id"]}}},"required":["mode"]}}}"#;

fn ids() -> impl FnMut() -> String {
    let mut n = 0;
    move || {
        n += 1;
        format!("call_{n}")
    }
}

fn tools_from(list: &[&str]) -> Vec<Tool> {
    parse_tools(&format!(r#"{{"tools":[{}]}}"#, list.join(","))).expect("the tools parse")
}

/// The placeholders written back as the marker texts.
fn unmark(s: &str) -> String {
    let mut out = s.to_string();
    for (c, name) in MARKS {
        out = out.replace(c, name);
    }
    out
}

fn fmt_of(list: &[&str]) -> (ToolFormat, Vec<String>) {
    let ts = tools_from(list);
    (ToolFormat::Gemma4 { schemas: schemas_of(&ts).expect("schemas") }, ts.iter().map(|t| t.name.clone()).collect())
}

fn parse_with(text: &str, list: &[&str]) -> Outcome {
    let (fmt, offered) = fmt_of(list);
    parse_output(&fmt, text, &offered, &mut ids())
}

fn decl(tool: &str) -> String {
    unmark(&build(&tools_from(&[tool])[0].json).expect("a covered tool").0)
}

// ---------------------------------------------------------------- the declarations

#[test]
fn declarations_match_the_recordings() {
    // WEATHER and TRIP: the `tools_user` and `tools_system_user` prompts recorded from llama.cpp b12606 (`tools/fixtures/tool-prompts/gemma4.json`)
    assert_eq!(
        decl(WEATHER),
        r#"<|tool>declaration:get_weather{description:<|"|>Weather of a city<|"|>,parameters:{properties:{city:{description:<|"|>The city<|"|>,type:<|"|>STRING<|"|>},days:{type:<|"|>INTEGER<|"|>}},required:[<|"|>city<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>"#
    );
    assert_eq!(
        decl(TRIP),
        r#"<|tool>declaration:plan_trip{description:<|"|>Planeja uma viagem – température d'une ville ✓\nsecond line<|"|>,parameters:{properties:{budget:{type:<|"|>NUMBER<|"|>},note:{type:<|"|>['STRING', 'NULL']<|"|>},options:{properties:{fast:{type:<|"|>BOOLEAN<|"|>}},type:<|"|>OBJECT<|"|>},stops:{description:<|"|>Paradas<|"|>,items:{type:<|"|>STRING<|"|>},type:<|"|>ARRAY<|"|>}},required:[<|"|>stops<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>"#.replace("\\n", "\n")
    );
}

/// Read from the macros of the template (NOT recorded: llama.cpp was not asked about enums, nested items and required lists inside items): the order of the
/// members is the case-insensitive sort of `dictsort`, an enum is a list of quoted strings, the keys of `items` are written one by one.
#[test]
fn declarations_of_enums_nested_objects_and_items_follow_the_macros() {
    assert_eq!(
        decl(MODE),
        r#"<|tool>declaration:set_mode{description:<|"|>Mode<|"|>,parameters:{properties:{items:{items:{properties:{id:{type:<|"|>INTEGER<|"|>}},required:[<|"|>id<|"|>],type:<|"|>OBJECT<|"|>},type:<|"|>ARRAY<|"|>},mode:{enum:[<|"|>fast<|"|>,<|"|>slow<|"|>],type:<|"|>STRING<|"|>},opts:{properties:{deep:{type:<|"|>BOOLEAN<|"|>},tags:{items:{type:<|"|>STRING<|"|>},type:<|"|>ARRAY<|"|>}},required:[<|"|>deep<|"|>],type:<|"|>OBJECT<|"|>}},required:[<|"|>mode<|"|>],type:<|"|>OBJECT<|"|>}}<tool|>"#
    );
    // no parameters: just the description; `parameters` with no properties: only the type; nullable and an empty description
    let bare = r#"{"type":"function","function":{"name":"now","description":"Time"}}"#;
    assert_eq!(decl(bare), r#"<|tool>declaration:now{description:<|"|>Time<|"|>}<tool|>"#);
    let empty_props = r#"{"type":"function","function":{"name":"now","description":"Time","parameters":{"type":"object","properties":{}}}}"#;
    assert_eq!(decl(empty_props), r#"<|tool>declaration:now{description:<|"|>Time<|"|>,parameters:{type:<|"|>OBJECT<|"|>}}<tool|>"#);
    let nullable = r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"a":{"type":"string","description":"","nullable":true}}}}}"#;
    assert_eq!(decl(nullable), r#"<|tool>declaration:f{description:<|"|>d<|"|>,parameters:{properties:{a:{nullable:true,type:<|"|>STRING<|"|>}},type:<|"|>OBJECT<|"|>}}<tool|>"#);
    // upper case in the member names sorts as lower case (the template sorts case-insensitively)
    let cased = r#"{"type":"function","function":{"name":"f","description":"d","parameters":{"type":"object","properties":{"b":{"type":"string"},"A":{"type":"string"},"c":{"type":"string"}}}}}"#;
    assert!(decl(cased).contains("properties:{A:{type:<|\"|>STRING<|\"|>},b:{type:<|\"|>STRING<|\"|>},c:"), "{}", decl(cased));
}

/// A tool the port does not cover is refused: every variant below is a change of ONE thing in a tool that is accepted.
#[test]
fn what_the_port_does_not_cover_is_refused() {
    assert!(build(&tools_from(&[WEATHER])[0].json).is_ok(), "the control tool is accepted");
    let cases: [(&str, &str); 14] = [
        (r#""description":"Weather of a city","#, ""),                                         // no description (the template would print an undefined value)
        (r#""type":"object","properties""#, r#""properties""#),                                // parameters without a type (the template leaves a brace open)
        (r#""days":{"type":"integer"}"#, r#""days":{"anyOf":[{"type":"integer"}]}"#),          // anyOf
        (r#""days":{"type":"integer"}"#, r##""days":{"$ref":"#/x"}"##),                          // $ref
        (r#""days":{"type":"integer"}"#, r#""days":{"description":"no type"}"#),               // a property with no type
        (r#""days":{"type":"integer"}"#, r#""days":{"type":"object"}"#),                       // an object with no properties (the template would read its other keys as properties)
        (r#""days":{"type":"integer"}"#, r#""days":{"type":"integer","enum":["1"]}"#),         // an enum on a non-string
        (r#""days":{"type":"integer"}"#, r#""days":{"type":["object","null"]}"#),              // a list of types with an object
        (r#""days":{"type":"integer"}"#, r#""days":{"type":"integer","const":3}"#),            // const
        (r#""days":{"type":"integer"}"#, r#""é":{"type":"integer"}"#),                          // a member name that is not bare ASCII
        (r#""required":["city"]}}}"#, r#""required":["city"],"additionalProperties":true}}}"#), // undeclared members allowed
        (r#""required":["city"]}}}"#, r#""required":["nope"]}}}"#),                             // a required member that is not declared
        (r#""parameters""#, r#""response":{"type":"object"},"parameters""#),                  // a response declaration (written by another branch of the template)
        (r#""The city""#, r#""The \ue005 city""#),                                             // a placeholder character in a text
    ];
    for (from, to) in cases {
        assert!(WEATHER.contains(from), "the case text must be in the control tool: {from}");
        let bad = WEATHER.replace(from, to);
        let t = parse_tools(&format!(r#"{{"tools":[{bad}]}}"#)).expect("still a tool for the generic reader");
        assert!(build(&t[0].json).is_err(), "must be refused: {to}");
    }
    // ... and `plan` hands the refusal to the client
    let no_desc: serde_json::Value = serde_json::from_str(&WEATHER.replace(r#""description":"Weather of a city","#, "")).unwrap();
    let body = json!({"messages":[{"role":"user","content":"x"}],"tools":[no_desc]});
    let err = plan(&body, body.to_string().as_bytes(), &ToolSupport::Yes(ToolFormat::Gemma4 { schemas: vec![] })).unwrap_err();
    assert!(err.contains("description"), "{err}");
}

// ---------------------------------------------------------------- the calls the model writes

#[test]
fn calls_are_read_exactly() {
    let o = parse_with(r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,days:2}<tool_call|>"#, &[WEATHER]);
    assert_eq!(o.error, None);
    assert_eq!(o.content, None);
    assert_eq!(o.calls.len(), 1);
    assert_eq!((o.calls[0].name.as_str(), o.calls[0].arguments.as_str(), o.calls[0].id.as_str()), ("get_weather", r#"{"city":"Paris","days":2}"#, "call_1"));
    // text before the call is content; two calls stay two calls
    let o = parse_with(r#"Let me check. <|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|><|tool_call>call:get_weather{city:<|"|>Rome<|"|>,days:3}<tool_call|>"#, &[WEATHER]);
    assert_eq!(o.content.as_deref(), Some("Let me check."));
    assert_eq!(o.calls.iter().map(|c| c.arguments.as_str()).collect::<Vec<_>>(), [r#"{"city":"Paris"}"#, r#"{"city":"Rome","days":3}"#]);
    assert_eq!((o.calls[0].id.as_str(), o.calls[1].id.as_str()), ("call_1", "call_2"));
    // a string is exactly what stands between the marks: spaces, newlines, quotes and backslashes stay (and are escaped in the JSON arguments)
    let o = parse_with("<|tool_call>call:get_weather{city:<|\"|> New\nYork \"x\" \\ <|\"|>}<tool_call|>", &[WEATHER]);
    assert_eq!(o.calls[0].arguments, r#"{"city":" New\nYork \"x\" \\ "}"#);
    // nested objects, lists, numbers, booleans and null, in the order the model wrote them
    let o = parse_with(r#"<|tool_call>call:plan_trip{budget:12.5,note:null,options:{fast:true},stops:[<|"|>A<|"|>,<|"|>B<|"|>]}<tool_call|>"#, &[TRIP]);
    assert_eq!(o.error, None);
    assert_eq!(o.calls[0].arguments, r#"{"budget":12.5,"note":null,"options":{"fast":true},"stops":["A","B"]}"#);
    // quoted keys, spaces between the tokens, a closing marker that is missing
    let o = parse_with(r#"<|tool_call>call:get_weather{ <|"|>city<|"|> : <|"|>Paris<|"|> , days : -3 }"#, &[WEATHER]);
    assert_eq!(o.error, None);
    assert_eq!(o.calls[0].arguments, r#"{"city":"Paris","days":-3}"#);
    // no call: plain text, nothing invented
    let o = parse_with("It is sunny.", &[WEATHER]);
    assert_eq!((o.content.as_deref(), o.calls.len(), o.error), (Some("It is sunny."), 0, None));
}

/// A thought channel before the call stays in `content` as text (the thinking behaviour of the engine is not changed); a call inside an unfinished thought
/// counts, as in llama.cpp, where `<|tool_call>` ends the thought.
#[test]
fn a_call_after_a_thought_channel_reaches_the_parser() {
    let o = parse_with(r#"<|channel>thought\nThe user wants the weather.<channel|><|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#.replace("\\n", "\n").as_str(), &[WEATHER]);
    assert_eq!(o.error, None);
    assert_eq!(o.calls.len(), 1);
    assert_eq!(o.content.as_deref(), Some("<|channel>thought\nThe user wants the weather.<channel|>"));
    let o = parse_with(r#"<|channel>thought\nhmm<|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#.replace("\\n", "\n").as_str(), &[WEATHER]);
    assert_eq!((o.calls.len(), o.error), (1, None));
}

#[test]
fn calls_that_do_not_validate_are_refused() {
    let both = [WEATHER, TRIP, MODE];
    let bad = [
        (r#"<|tool_call>call:nope{a:1}<tool_call|>"#, "not in `tools`"),
        (r#"<|tool_call>call:get_weather{city:<|"|>P<|"|>,zip:1}<tool_call|>"#, "not declared"),
        (r#"<|tool_call>call:get_weather{days:2}<tool_call|>"#, "missing"),
        (r#"<|tool_call>call:get_weather{city:<|"|>P<|"|>,days:<|"|>2<|"|>}<tool_call|>"#, "string"),
        (r#"<|tool_call>call:get_weather{city:<|"|>P<|"|>,days:2.5}<tool_call|>"#, "integer"),
        (r#"<|tool_call>call:get_weather{city:5}<tool_call|>"#, "number"),
        (r#"<|tool_call>call:get_weather{city:null}<tool_call|>"#, "null"),
        (r#"<|tool_call>call:get_weather{city:Paris}<tool_call|>"#, "<|\"|>"),
        (r#"<|tool_call>call:get_weather{city:<|"|>Pa"#, "not closed"),
        (r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>"#, "cut off"),
        (r#"<|tool_call>call:get_weather{city:<|"|>Paris<|"|>,}<tool_call|>"#, "unexpected text"),
        (r#"<|tool_call>call:get_weather{city:<|"|>A<|"|>,city:<|"|>B<|"|>}<tool_call|>"#, "repeated"),
        (r#"<|tool_call>get_weather{city:<|"|>A<|"|>}<tool_call|>"#, "call:"),
        (r#"<|tool_call>call:set_mode{mode:<|"|>medium<|"|>}<tool_call|>"#, "one of"),
        (r#"<|tool_call>call:set_mode{mode:<|"|>fast<|"|>,opts:{deep:<|"|>yes<|"|>}}<tool_call|>"#, "string"),
        (r#"<|tool_call>call:set_mode{mode:<|"|>fast<|"|>,opts:{tags:[<|"|>a<|"|>]}}<tool_call|>"#, "missing"),
        (r#"<|tool_call>call:set_mode{mode:<|"|>fast<|"|>,items:[{id:1},{}]}<tool_call|>"#, "missing"),
        (r#"<|tool_call>call:plan_trip{stops:[<|"|>A<|"|>],note:7}<tool_call|>"#, "number"),
        (r#"<|tool_call>call:plan_trip{stops:[<|"|>A<|"|>],options:{fast:true,slow:false}}<tool_call|>"#, "not declared"),
    ];
    for (text, why) in bad {
        let o = parse_with(text, &both);
        assert!(o.calls.is_empty() && o.error.as_deref().is_some_and(|e| e.contains(why)), "{text}\n -> {o:?}");
        assert_eq!(o.content.as_deref(), Some(text), "the raw text comes back");
    }
    // a good call after a bad one does not rescue it: all or nothing
    let o = parse_with(r#"<|tool_call>call:get_weather{days:1}<tool_call|><|tool_call>call:get_weather{city:<|"|>P<|"|>}<tool_call|>"#, &both);
    assert!(o.calls.is_empty() && o.error.is_some());
    // the valid neighbours of the cases above
    for text in [
        r#"<|tool_call>call:plan_trip{stops:[<|"|>A<|"|>],note:<|"|>x<|"|>}<tool_call|>"#,
        r#"<|tool_call>call:plan_trip{stops:[],note:null,budget:3}<tool_call|>"#,
        r#"<|tool_call>call:set_mode{mode:<|"|>fast<|"|>,opts:{deep:true,tags:[]},items:[{id:1},{id:2}]}<tool_call|>"#,
    ] {
        let o = parse_with(text, &both);
        assert!(o.error.is_none() && o.calls.len() == 1, "{text}\n -> {o:?}");
    }
}

// ---------------------------------------------------------------- the stream

#[test]
fn the_stream_never_leaks_the_opener() {
    let (fmt, offered) = fmt_of(&[WEATHER]);
    let text = r#"Hello there <|tool_call>call:get_weather{city:<|"|>Paris<|"|>}<tool_call|>"#;
    // cut at every byte position: the text before the call comes out, nothing of the call does
    for cut in 1..text.len() {
        if !text.is_char_boundary(cut) {
            continue;
        }
        let mut s = ToolStream::new(&fmt, &offered);
        let mut out = s.feed(&text[..cut]);
        out.push_str(&s.feed(&text[cut..]));
        assert!(!out.contains('<') && !out.contains("tool_call"), "cut {cut}: leaked {out:?}");
        let done = s.finish(&mut ids());
        assert_eq!(format!("{out}{}", done.tail), "Hello there", "cut {cut}");
        assert_eq!(done.outcome.calls.len(), 1);
    }
    // an opener that never completes is plain text and comes out in the end
    let mut s = ToolStream::new(&fmt, &offered);
    let mut out = s.feed("a <|tool");
    out.push_str(&s.feed("x done"));
    let done = s.finish(&mut ids());
    assert_eq!(format!("{out}{}", done.tail), "a <|toolx done");
    assert!(done.outcome.calls.is_empty() && done.outcome.error.is_none());
    // the stream and the whole-text parser agree
    let whole = parse_output(&fmt, text, &offered, &mut ids());
    let mut s = ToolStream::new(&fmt, &offered);
    s.feed(text);
    assert_eq!(s.finish(&mut ids()).outcome, whole);
}

// ---------------------------------------------------------------- the history

fn history(messages: serde_json::Value, tools: &[&str]) -> Result<Vec<(String, String)>, String> {
    let ts = tools_from(tools);
    render(&messages, &ts).map(|v| v.into_iter().map(|m| (m.role, unmark(&m.content))).collect())
}

/// a77: an earlier assistant turn that went through this renderer loses its stored reasoning, in the spelling of the program (`<think>`) as in the
/// one of the template (`<|channel>`); a block that never closed drops the rest. `BURITI_PLANT_A77_G4T=6`: the `<think>` block is sent back.
#[test]
fn a77_g4t_tools_history_drops_the_stored_thinking() {
    let turn = |answer: &str| {
        let msgs = json!([{"role":"user","content":"a"}, {"role":"assistant","content":answer}, {"role":"user","content":"b"}]);
        let h = history(msgs, &[WEATHER]).unwrap();
        h.into_iter().find(|(role, _)| role == FRAG_ROLE).expect("the assistant turn is written by the renderer").1
    };
    let want = "<|turn>model\nanswer<turn|>\n";
    assert_eq!(turn("answer"), want);
    assert_eq!(turn("<think>why</think> answer "), want);
    assert_eq!(turn("<think>\nwhy\n</think>\n\nanswer"), want);
    assert_eq!(turn("<|channel>thought\nwhy<channel|>answer"), want, "the spelling of the template, as before");
    assert_eq!(turn("<think>one</think>ans<|channel>thought\ntwo<channel|>wer"), want);
    assert_eq!(turn("answer<think>cut short"), want, "a block that never closed drops the rest");
    // with a call and its result in the same message: the text after the results, without the block
    let msgs = json!([
        {"role":"user","content":"go"},
        {"role":"assistant","content":"<think>why</think>done","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]},
        {"role":"tool","tool_call_id":"a","content":"sun"},
        {"role":"user","content":"b"}
    ]);
    let h = history(msgs, &[]).unwrap();
    let frag = &h.iter().find(|(role, _)| role == FRAG_ROLE).unwrap().1;
    assert!(frag.ends_with("<tool_response|>done<turn|>\n") && !frag.contains("think") && !frag.contains("why"), "{frag}");
}

#[test]
fn history_numbers_and_names_follow_the_template() {
    let msgs = json!([
        {"role":"user","content":"go"},
        {"role":"assistant","content":"","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{\"x\":1.0,\"y\":-0.5,\"z\":3,\"B\":[true,null,\"s\"],\"a\":{\"k\":2}}"}}]},
        {"role":"tool","tool_call_id":"zzz","content":"r1"},
        {"role":"tool","tool_call_id":"a","name":"other","content":null}
    ]);
    let h = history(msgs, &[]).unwrap();
    assert_eq!(h[0], ("user".to_string(), "go".to_string()));
    // sorted case-insensitively (a, B, x, y, z); a result with an unknown id is named `unknown`; a null result prints null; the turn stays open
    assert_eq!(
        (h[1].0.as_str(), h[1].1.as_str()),
        (
            OPEN_ROLE,
            "<|turn>model\n<|tool_call>call:f{a:{k:2},B:[true,null,<|\"|>s<|\"|>],x:1.0,y:-0.5,z:3}<tool_call|><|tool_response>response:unknown{value:<|\"|>r1<|\"|>}<tool_response|><|tool_response>response:f{value:null}<tool_response|>"
        )
    );
    // numbers written in a form the port does not cover are refused
    for bad in ["1e5", "12345678901234567", "0.00001"] {
        let m = json!([{"role":"user","content":"g"},{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":format!("{{\"x\":{bad}}}")}}]}]);
        assert!(history(m, &[]).is_err(), "{bad}");
    }
    // arguments that are not an object, results given as `tool_responses`, a placeholder character in a result: refused
    for m in [
        json!([{"role":"user","content":"g"},{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"[1]"}}]}]),
        json!([{"role":"user","content":"g"},{"role":"assistant","content":"x","tool_responses":[{"name":"f","response":"r"}]}]),
        json!([{"role":"user","content":"g"},{"role":"assistant","tool_calls":[{"id":"a","type":"function","function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"a","content":"\u{E000}"}]),
    ] {
        assert!(history(m, &[]).is_err());
    }
}

#[test]
fn history_with_tools_puts_the_system_text_and_the_declarations_in_one_turn() {
    let msgs = json!([{"role":"system","content":"  Be brief.  "},{"role":"user","content":"hi"},{"role":"assistant","content":"yo"},{"role":"user","content":"again"}]);
    let h = history(msgs, &[WEATHER]).unwrap();
    assert_eq!(h[0].0, TOOLS_SYSTEM_ROLE);
    assert!(h[0].1.starts_with("Be brief.<|tool>declaration:get_weather{"), "{}", h[0].1);
    assert!(h[0].1.ends_with("<tool|>"));
    assert_eq!(h[1], ("user".to_string(), "hi".to_string()));
    assert_eq!(h[2], (FRAG_ROLE.to_string(), "<|turn>model\nyo<turn|>\n".to_string()));
    assert_eq!(h[3].0, "user");
    // no tools: the system message stays an ordinary one (the tokenizer trims it)
    let h = history(json!([{"role":"developer","content":"D"},{"role":"user","content":"hi"}]), &[]).unwrap();
    assert_eq!((h[0].0.as_str(), h[0].1.as_str()), ("developer", "D"));
    // two assistant messages in a row are ONE model turn
    let h = history(json!([{"role":"user","content":"a"},{"role":"assistant","content":"x"},{"role":"assistant","content":"y"}]), &[]).unwrap();
    assert_eq!((h[1].1.as_str(), h[2].1.as_str()), ("<|turn>model\nx", "y<turn|>\n"));
}

#[test]
fn the_marks_split_a_message_into_markers_and_text() {
    let v: Vec<String> = split_marks("\u{E007}model\nhi\u{E000}x\u{E000}\u{E008}\n").iter().map(|p| match p {
        Piece::Text(t) => format!("T:{t}"),
        Piece::Mark(m) => format!("M:{m}"),
    }).collect();
    assert_eq!(v, ["M:<|turn>", "T:model\nhi", "M:<|\"|>", "T:x", "M:<|\"|>", "M:<turn|>", "T:\n"]);
}

// ---------------------------------------------------------------- the wiring

#[test]
fn the_format_is_wired_into_plan_describe_and_the_forced_choice() {
    let support = ToolSupport::Yes(ToolFormat::Gemma4 { schemas: vec![] });
    let weather: serde_json::Value = serde_json::from_str(WEATHER).unwrap();
    let body = json!({"messages":[{"role":"user","content":"hi"}],"tools":[weather]});
    let p = plan(&body, body.to_string().as_bytes(), &support).unwrap();
    assert!(matches!(&p.fmt, ToolFormat::Gemma4 { schemas } if schemas.len() == 1 && schemas[0].name == "get_weather"));
    assert_eq!(p.offered, ["get_weather"]);
    assert_eq!(p.messages[0].role, TOOLS_SYSTEM_ROLE);
    let d = support.describe();
    assert_eq!((d["format"].as_str(), d["forced_choice"].as_bool()), (Some("gemma4"), Some(true)));
    // A24: `tool_choice: required` has a grammar (the round trip with the parser is in `tools/forced_rest_tests.rs`)
    let mut req = body.clone();
    req["tool_choice"] = json!("required");
    let p = plan(&req, req.to_string().as_bytes(), &support).unwrap();
    assert!(crate::forced::grammar(&req, &p.fmt, &p.offered, &p.choice).unwrap().is_some());
}
