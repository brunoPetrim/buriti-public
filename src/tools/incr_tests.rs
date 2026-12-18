//! Tests of `incr.rs` (tool calls in fragments in the stream). Planted bugs (`BURITI_PLANT_A19_STREAM=1..7`, see `plant`; one value per process, run from
//! the compiled test executable) and the tests that must FAIL under each:
//! 1 (white space outside strings copied): `scanner_equals_the_parser_on_generated_texts`, `hard_cases_...`; 2 (`\/` kept): the same; 3 (every index 0):
//! `several_calls_keep_their_index`, `every_fixture_call_...`; 4 (a function that was not offered is streamed): `a_call_that_cannot_be_streamed_comes_whole_or_as_text`;
//! 5 (closing `}` lost): every test that compares the fragments with the parser; 6 (`\uXXXX` kept): `scanner_equals_the_parser_on_generated_texts`,
//! `hard_cases_...`; 7 (only the first call of a list is streamed): `several_calls_keep_their_index`.

use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::{json, Value};

use super::*;
use crate::tools::fam3::Kind as K3;
use crate::tools::mistral::Kind as KM;
use crate::tools::{parse_output, Done, Outcome, Style, ToolChoice, ToolStream, J};

const FIXTURES: &[(&str, &str)] = &[
    ("deepseek-r1-0528", include_str!("../../tools/fixtures/tool-prompts/deepseek-r1-0528.json")),
    ("deepseek-r1-llama", include_str!("../../tools/fixtures/tool-prompts/deepseek-r1-llama.json")),
    ("deepseek-r1-qwen", include_str!("../../tools/fixtures/tool-prompts/deepseek-r1-qwen.json")),
    ("devstral", include_str!("../../tools/fixtures/tool-prompts/devstral.json")),
    ("gemma4", include_str!("../../tools/fixtures/tool-prompts/gemma4.json")),
    ("gigachat", include_str!("../../tools/fixtures/tool-prompts/gigachat.json")),
    ("gptoss", include_str!("../../tools/fixtures/tool-prompts/gptoss.json")),
    ("granite3", include_str!("../../tools/fixtures/tool-prompts/granite3.json")),
    ("granite4", include_str!("../../tools/fixtures/tool-prompts/granite4.json")),
    ("laguna", include_str!("../../tools/fixtures/tool-prompts/laguna.json")),
    ("minicpm5", include_str!("../../tools/fixtures/tool-prompts/minicpm5.json")),
    ("ministral3", include_str!("../../tools/fixtures/tool-prompts/ministral3.json")),
    ("mistral-nemo", include_str!("../../tools/fixtures/tool-prompts/mistral-nemo.json")),
    ("mistral-v03", include_str!("../../tools/fixtures/tool-prompts/mistral-v03.json")),
    ("phi4mini", include_str!("../../tools/fixtures/tool-prompts/phi4mini.json")),
    ("qwen35-official", include_str!("../../tools/fixtures/tool-prompts/qwen35-official.json")),
    ("qwen35", include_str!("../../tools/fixtures/tool-prompts/qwen35.json")),
    ("qwen3vl", include_str!("../../tools/fixtures/tool-prompts/qwen3vl.json")),
    ("smollm3", include_str!("../../tools/fixtures/tool-prompts/smollm3.json")),
];

fn gen_id() -> String {
    static N: AtomicUsize = AtomicUsize::new(0);
    format!("call_{}", N.fetch_add(1, Ordering::SeqCst))
}

fn offered() -> Vec<String> {
    ["get_weather", "now", "plan_trip"].iter().map(|s| s.to_string()).collect()
}

fn hermes() -> ToolFormat {
    ToolFormat::Hermes { qwen3: true, double_braces: false, default_system: None }
}
fn mistral_json() -> ToolFormat {
    ToolFormat::Mistral { kind: KM::Json }
}
fn mistral_args() -> ToolFormat {
    ToolFormat::Mistral { kind: KM::Args }
}
fn json3(kind: K3) -> ToolFormat {
    ToolFormat::Json3 { kind, schemas: vec![] }
}

struct Run {
    frags: Vec<Frag>,
    done: Done,
    content: String,
    sent: Vec<Streamed>,
}

fn run(fmt: &ToolFormat, pieces: &[&str]) -> Run {
    let mut ts = ToolStream::new(fmt, &offered());
    ts.stream_fragments_opt(gen_id, true);
    let (mut frags, mut content) = (Vec::new(), String::new());
    for p in pieces {
        content.push_str(&ts.feed(p));
        frags.extend(ts.take_fragments());
    }
    let done = ts.finish(&mut || "x".to_string());
    content.push_str(&done.tail);
    Run { frags, done, content, sent: ts.fragment_calls().to_vec() }
}

/// (index, name, arguments) of every call in the fragments, checking the order of the events.
fn assemble(frags: &[Frag]) -> Vec<(usize, String, String)> {
    let mut v: Vec<(usize, String, String)> = Vec::new();
    for f in frags {
        match f {
            Frag::Start { index, name, .. } => {
                assert_eq!(*index, v.len(), "a call starts with the next index");
                v.push((*index, name.clone(), String::new()));
            }
            Frag::Args { index, text } => {
                assert!(!text.is_empty(), "no empty pieces");
                let last = v.last_mut().expect("the first chunk of a call comes before its pieces");
                assert_eq!(*index, last.0, "pieces belong to the call that is being written");
                last.2.push_str(text);
            }
        }
    }
    v
}

/// The text cut in pieces in several ways: whole, in two at every position, one character at a time, and some pseudo-random cuts.
fn splits(text: &str) -> Vec<Vec<String>> {
    let cuts: Vec<usize> = text.char_indices().map(|(i, _)| i).chain(std::iter::once(text.len())).collect();
    let mut all = vec![vec![text.to_string()]];
    for &k in &cuts {
        all.push(vec![text[..k].to_string(), text[k..].to_string()]);
    }
    all.push(text.chars().map(String::from).collect());
    let mut rng = 0x2545_F491_4F6C_DD1Du64 ^ text.len() as u64;
    for _ in 0..6 {
        let mut pieces = Vec::new();
        let mut from = 0;
        while from < text.len() {
            rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
            let n = 1 + (rng >> 40) as usize % 9;
            let to = cuts.iter().copied().find(|&c| c >= (from + n).min(text.len())).unwrap_or(text.len());
            pieces.push(text[from..to].to_string());
            from = to;
        }
        all.push(pieces);
    }
    all
}

fn whole(fmt: &ToolFormat, text: &str) -> Outcome {
    let mut n = 0;
    parse_output(fmt, text, &offered(), &mut || {
        n += 1;
        format!("w{n}")
    })
}

/// Every cut of `text`: the fragments must equal the calls of the whole-call parser, and what flows as content must be what the non-streaming answer has.
/// `streamed`: how many of the calls must have gone out in fragments (`None`: all of them).
fn check(fmt: &ToolFormat, text: &str, streamed: Option<usize>) {
    let w = whole(fmt, text);
    for pieces in splits(text) {
        let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
        let r = run(fmt, &refs);
        let got = assemble(&r.frags);
        assert!(w.error.is_none(), "this helper is for valid answers: {:?}", w.error);
        assert_eq!(r.done.outcome.calls.len(), w.calls.len(), "{text:?} cut as {pieces:?}");
        let want = streamed.unwrap_or(w.calls.len());
        assert_eq!(got.len(), want, "{} calls must be streamed ({text:?} cut as {pieces:?}): {:?}", want, r.frags);
        for (i, (index, name, args)) in got.iter().enumerate() {
            assert_eq!((*index, name.as_str(), args.as_str()), (i, w.calls[i].name.as_str(), w.calls[i].arguments.as_str()), "{text:?} cut as {pieces:?}");
            // the id of the first chunk is the one the stream keeps
            assert!(matches!(&r.frags.iter().filter(|f| matches!(f, Frag::Start { .. })).nth(i), Some(Frag::Start { id, .. }) if *id == r.sent[i].id));
            assert_eq!(r.sent[i].args, *args);
        }
        // no duplicate of the call as text, and the text around the call as in the whole-call form
        assert_eq!(r.content, w.content.clone().unwrap_or_default(), "{text:?} cut as {pieces:?}");
    }
}

// ------------------------------------------------------------------ the scanner against the parser

/// What the parser writes for the arguments text.
fn compact(args: &str) -> String {
    J::parse(args).unwrap().render(Style::Compact)
}

/// What the scanner writes.
fn scanned(text: &str) -> Result<String, ()> {
    let mut sc = Scan::new();
    let mut out = String::new();
    for c in text.chars() {
        match sc.feed(c, &mut out) {
            Res::More => {}
            Res::Done => return Ok(out),
            Res::Fail => return Err(()),
        }
    }
    Err(())
}

#[test]
fn scanner_equals_the_parser_on_generated_texts() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut next = move || {
        rng = rng.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
        (rng >> 33) as usize
    };
    let alphabet: Vec<char> = (0u32..0x80).filter_map(char::from_u32).chain("éãçÖ東京😀\u{2028}\u{7f}".chars()).collect();
    for case in 0..400 {
        // a document with strings of random characters in keys and values, written by serde, then disguised: random white space, `\uXXXX` and `\/` escapes
        let mut s = String::new();
        let n = next() % 12;
        for _ in 0..n {
            s.push(alphabet[next() % alphabet.len()]);
        }
        let mut t = String::new();
        for _ in 0..(next() % 6) {
            t.push(alphabet[next() % alphabet.len()]);
        }
        let doc = json!({ s.clone(): [t.clone(), 1, -2.5e3, true, null, { "k": s.clone() }, []], "n": {} , "z": t });
        let text = serde_json::to_string(&doc).unwrap();
        let mut disguised = String::new();
        let mut in_str = false;
        let mut prev_backslash = false;
        let mut hex_left = 0u8; // the four hex digits of a `\uXXXX` that serde wrote are copied as they are
        for ch in text.chars() {
            let r = next() % 5;
            if in_str {
                if hex_left > 0 {
                    disguised.push(ch);
                    hex_left -= 1;
                    continue;
                }
                if prev_backslash {
                    disguised.push(ch);
                    prev_backslash = false;
                    if ch == 'u' {
                        hex_left = 4;
                    }
                    continue;
                }
                if ch == '"' {
                    in_str = false;
                    disguised.push(ch);
                } else if ch == '\\' {
                    prev_backslash = true;
                    disguised.push(ch);
                } else if r == 0 && (ch as u32) < 0x10000 {
                    disguised.push_str(&format!("\\u{:04X}", ch as u32));
                } else if r == 1 && (ch as u32) >= 0x10000 {
                    let c = ch as u32 - 0x10000;
                    disguised.push_str(&format!("\\u{:04x}\\u{:04x}", 0xD800 + (c >> 10), 0xDC00 + (c & 0x3FF)));
                } else if r == 2 && ch == '/' {
                    disguised.push_str("\\/");
                } else {
                    disguised.push(ch);
                }
            } else {
                if ch == '"' {
                    in_str = true;
                }
                disguised.push(ch);
                if matches!(ch, ',' | ':' | '{' | '[' | '}' | ']') && r < 2 {
                    disguised.push_str([" ", "\n\t", "\r\n  "][next() % 3]);
                }
            }
        }
        let want = compact(&disguised);
        // the compact form of the parser is also what serde writes for the same value
        assert_eq!(want, serde_json::to_string(&doc).unwrap(), "case {case}");
        assert_eq!(scanned(&disguised).as_deref(), Ok(want.as_str()), "case {case}: {disguised:?}");
    }
}

#[test]
fn hard_cases_of_the_scanner() {
    for text in [
        "{}",
        "{ }",
        "{\"a\":1}",
        "{ \"a\" : [ 1 , 2 , [ ] , { } ] }",
        "{\"a\":\"x\\/y\\u00e9\\u00E9\\n\\t\\\"\\\\\"}",
        "{\"a\":\"\\ud83d\\ude00\"}",
        "{\"a\":\"\\u0000\\u001f\\u007f\"}",
        "{\"a\":-0.5E+10,\"b\":1e5,\"c\":0}",
        "{\"k\\u00e9y\":{\"n\":{\"m\":[[[]]]}}}",
        "{\"a\":\"}\",\"b\":\"]\",\"c\":\"{\"}",
    ] {
        assert_eq!(scanned(text).as_deref(), Ok(compact(text).as_str()), "{text}");
    }
    // text after the closing brace is not part of the arguments
    assert_eq!(scanned("{\"a\":1} trailing").as_deref(), Ok("{\"a\":1}"));
    // broken documents stop the scan with a failure, never a panic
    for bad in ["{\"a\":\"\\ud800\"}", "{\"a\":\"\\udc00\"}", "{\"a\":\"\\ud83dx\"}", "{\"a\":\"\\ud83d\\u0041\"}", "{\"a\":\"\\x\"}", "{\"a\":\"\\u12G4\"}", "{\"a\":\"line\nbreak\"}", "}"] {
        assert_eq!(scanned(bad), Err(()), "{bad}");
    }
    // nesting limit
    let deep = format!("{}{}", "[".repeat(70), "]".repeat(70));
    assert_eq!(scanned(&format!("{{\"a\":{deep}}}")), Err(()));
}

// ------------------------------------------------------------------ the streams

const H_CALL: &str = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 2}}\n</tool_call>";
const NASTY: &str = "{\n  \"city\" : \"S\\u00e3o Paulo \\/ \\\"BR\\\"\\n\\t\",\n  \"stops\": [ 1, 2.5e3, -0, true, false, null, {\"a\": []} ],\n  \"emoji\": \"\\ud83d\\ude00 \\u2028 x\",\n  \"ctl\": \"\\u0001\\u001f\\b\\f\",\n  \"raw\": \"M\u{fc}nchen \u{6771}\u{4eac}\"\n}";

#[test]
fn hermes_family_streams_fragments() {
    for fmt in [hermes(), json3(K3::SmolXml)] {
        check(&fmt, H_CALL, None);
        check(&fmt, &format!("Let me check.\n{H_CALL}"), None);
        check(&fmt, &format!("<tool_call>\n{{\"name\": \"plan_trip\", \"arguments\": {NASTY}}}\n</tool_call>"), None);
        check(&fmt, "<tool_call>{\"name\":\"now\",\"arguments\":{ }}</tool_call>", None);
        check(&fmt, "<tool_call>\n{\"name\": \"now\", \"arguments\": {}}", None); // the model stopped right after the JSON
    }
    // `parameters` is read by the Hermes parser
    check(&hermes(), "<tool_call>{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}</tool_call>", None);
}

#[test]
fn the_other_json_formats_stream_fragments() {
    check(&ToolFormat::Llama3, "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Paris\"}}", None);
    check(&ToolFormat::Llama3, "  {\"name\": \"plan_trip\", \"parameters\": {\n \"stops\" : [ \"a\" , \"b\" ] }}", None);
    check(&mistral_args(), "On it.[TOOL_CALLS]get_weather[ARGS]{ \"city\": \"Paris\" }", None);
    check(&mistral_args(), "[TOOL_CALLS]now[ARGS]{}", None);
    check(&mistral_json(), "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}, \"id\": \"abc123XYZ\"}]", None);
    check(&json3(K3::Phi4Mini), "functools[{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}]", None);
    check(&json3(K3::Granite3), "<|tool_call|>[{\"name\": \"plan_trip\", \"arguments\": {\"stops\": [\"x\"]}}]", None);
    check(&json3(K3::Granite3), &format!("<|tool_call|> [ {{\"name\": \"plan_trip\", \"arguments\": {NASTY} }} ]"), None);
}

#[test]
fn several_calls_keep_their_index() {
    let a = "{\"name\": \"get_weather\", \"arguments\": {\"city\": \"A\"}";
    let b = "{\"name\": \"now\", \"arguments\": {}";
    check(&hermes(), &format!("<tool_call>\n{a}}}\n</tool_call>\n<tool_call>\n{b}}}\n</tool_call>\n<tool_call>\n{a}}}\n</tool_call>"), None);
    check(&json3(K3::SmolXml), &format!("<tool_call>\n{a}}}\n</tool_call>\n<tool_call>\n{b}}}\n</tool_call>"), None);
    check(&mistral_json(), &format!("[TOOL_CALLS][{a}, \"id\": \"abc123XYZ\"}}, {b}, \"id\": \"def456UVW\"}}, {a}, \"id\": \"ghi789RST\"}}]"), None);
    check(&mistral_json(), &format!("[TOOL_CALLS][{a}}},\n {b}}}]"), None); // no id members: the calls are still read one after the other
    check(&mistral_args(), "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"A\"}[TOOL_CALLS]now[ARGS]{}[TOOL_CALLS]get_weather[ARGS]{\"city\":\"B\"}", None);
    check(&json3(K3::Phi4Mini), &format!("functools[{a}}}, {b}}}]"), None);
    check(&json3(K3::Granite3), &format!("<|tool_call|>[{a}}}, {b}}}, {a}}}]"), None);
    // text between two calls of the Hermes family stays text (as in the whole-call form)
    let r = run(&hermes(), &[&format!("<tool_call>\n{a}}}\n</tool_call> and <tool_call>\n{b}}}\n</tool_call>")]);
    assert_eq!(assemble(&r.frags).len(), 2);
    assert_eq!(r.done.outcome.calls.len(), 2);
}

/// Every call written in the history of the fixtures of `tools/fixtures/tool-prompts/`, turned into what the model of each streaming format writes (with
/// white space and indentation the compact form does not have), is streamed so that the pieces add up to the parser's arguments.
#[test]
fn every_fixture_call_streams_to_the_same_arguments() {
    let mut calls: Vec<(String, String)> = Vec::new();
    for (file, text) in FIXTURES {
        let j: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{file}: {e}"));
        for c in j["cases"].as_array().unwrap_or(&Vec::new()) {
            let Some(raw) = c["request_raw"].as_str() else { continue };
            let Ok(req) = serde_json::from_str::<Value>(raw) else { continue };
            for m in req["messages"].as_array().unwrap_or(&Vec::new()) {
                for tc in m["tool_calls"].as_array().unwrap_or(&Vec::new()) {
                    let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                    let args = match &tc["function"]["arguments"] {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    calls.push((name, args));
                }
            }
        }
    }
    assert!(calls.len() >= 60, "the fixtures carry many history calls ({} found)", calls.len());
    let mut distinct = std::collections::HashSet::new();
    for (name, args) in &calls {
        distinct.insert((name.clone(), args.clone()));
    }
    assert!(distinct.len() >= 3);
    for (name, args) in distinct {
        // the same arguments with the white space of a model that indents: the parser's text is the compact one
        let spaced = J::parse(&args).unwrap().render(Style::Indent(2));
        let spaced2 = J::parse(&args).unwrap().render(Style::Spaced);
        for a in [&args, &spaced, &spaced2] {
            let item = format!("{{\"name\": \"{name}\", \"arguments\": {a}");
            check(&hermes(), &format!("<tool_call>\n{item}}}\n</tool_call>"), None);
            check(&json3(K3::SmolXml), &format!("<tool_call>\n{item}}}\n</tool_call>"), None);
            check(&mistral_json(), &format!("[TOOL_CALLS][{item}, \"id\": \"abc123XYZ\"}}]"), None);
            check(&json3(K3::Phi4Mini), &format!("functools[{item}}}]"), None);
            check(&json3(K3::Granite3), &format!("<|tool_call|>[{item}}}]"), None);
            check(&mistral_args(), &format!("[TOOL_CALLS]{name}[ARGS]{a}"), None);
            check(&ToolFormat::Llama3, &format!("{{\"name\": \"{name}\", \"parameters\": {a}}}"), None);
            assert_eq!(compact(a), compact(&args));
        }
    }
    // the formats that keep the whole-call form never produce a fragment, whatever the text (A21: Harmony and DeepSeek; the others stream, see below)
    for (fmt, text) in [
        (ToolFormat::DeepSeek { schemas: vec![] }, "<\u{FF5C}tool\u{2581}calls\u{2581}begin\u{FF5C}>"),
        (ToolFormat::Harmony { schemas: vec![] }, "\u{E000}functions.now\n{}\u{E001}"),
    ] {
        let r = run(&fmt, &[text]);
        assert!(r.frags.is_empty() && r.sent.is_empty(), "{text}");
    }
}

#[test]
fn a_call_that_cannot_be_streamed_comes_whole_or_as_text() {
    // arguments written before the name: the call is not started, the parser reads it at the end
    let swapped = "<tool_call>\n{\"arguments\": {\"city\": \"x\"}, \"name\": \"get_weather\"}\n</tool_call>";
    check(&hermes(), swapped, Some(0));
    // the arguments as a text (double encoded): not streamed, still a valid call at the end
    check(&hermes(), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"x\\\"}\"}\n</tool_call>", Some(0));
    // a function that was not offered: not started, and the answer is the text with an error (nothing invented)
    for (fmt, text) in [
        (hermes(), "<tool_call>\n{\"name\": \"delete_all\", \"arguments\": {}}\n</tool_call>"),
        (mistral_args(), "[TOOL_CALLS]delete_all[ARGS]{}"),
        (mistral_json(), "[TOOL_CALLS][{\"name\": \"delete_all\", \"arguments\": {}, \"id\": \"abc123XYZ\"}]"),
        (ToolFormat::Llama3, "{\"name\": \"delete_all\", \"parameters\": {}}"),
    ] {
        let r = run(&fmt, &[text]);
        assert!(r.frags.is_empty(), "{text}: {:?}", r.frags);
        assert!(r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some(), "{text}");
        assert_eq!(r.content, text, "the raw text comes back once");
    }
    // plain JSON that is not a call stays text
    let r = run(&ToolFormat::Llama3, &["{\"a\": 1}"]);
    assert!(r.frags.is_empty() && r.content == "{\"a\": 1}" && r.done.outcome.error.is_none());
    // text that only looks like the start of an opener
    let r = run(&hermes(), &["see <tool", "_x> there"]);
    assert!(r.frags.is_empty() && r.content == "see <tool_x> there");
}

#[test]
fn a_call_that_breaks_after_it_started_ends_as_an_error_not_a_crash() {
    for (fmt, head) in [
        (hermes(), "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": "),
        (mistral_args(), "[TOOL_CALLS]get_weather[ARGS]"),
        (mistral_json(), "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": "),
        (ToolFormat::Llama3, "{\"name\": \"get_weather\", \"parameters\": "),
    ] {
        for tail in ["{\"city\": }", "{\"city\": \"x\"", "{\"city\": \"\\ud800\"}", "{\"city\": \"a\u{1}b\"}", "{\"city\" \"x\"}}", "{\"city\": \"x\"]"] {
            let text = format!("{head}{tail}");
            for pieces in splits(&text) {
                let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
                let r = run(&fmt, &refs);
                let got = assemble(&r.frags); // the event order is right whatever happens
                assert!(got.len() <= 1, "{text:?}");
                if r.done.outcome.calls.is_empty() {
                    assert!(r.done.outcome.error.is_some() || r.done.outcome.content.is_some(), "{text:?}: {:?}", r.done.outcome);
                    if !got.is_empty() {
                        assert!(r.done.tail.is_empty(), "the call was sent in fragments: its text is not repeated ({text:?})");
                    }
                }
            }
        }
    }
    // a call cut by max_tokens while its arguments are written
    let r = run(&hermes(), &["<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par"]);
    assert_eq!(assemble(&r.frags), vec![(0, "get_weather".to_string(), "{\"city\":\"Par".to_string())]);
    assert!(r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some());
}

// ------------------------------------------------------------------ the chunks of /v1/chat/completions

fn mk(choices: Vec<Value>, usage: Option<Value>) -> Value {
    let mut c = json!({ "id": "x", "object": "chat.completion.chunk", "choices": choices });
    if let Some(u) = usage {
        c["usage"] = u;
    }
    c
}

fn engine_events(pieces: &[String], finish: &str) -> Vec<Value> {
    let mut v: Vec<Value> = pieces.iter().map(|p| json!({ "choices": [{ "index": 0, "delta": { "content": p }, "finish_reason": null }] })).collect();
    v.push(json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": finish }] }));
    v
}

fn chunks(fmt: &ToolFormat, text: &str, finish: &str, fragments: bool) -> Vec<Value> {
    let mut ts = ToolStream::new(fmt, &offered());
    if fragments {
        ts.stream_fragments_opt(gen_id, true);
    }
    let pieces: Vec<String> = text.chars().map(String::from).collect();
    engine_events(&pieces, finish).iter().flat_map(|e| crate::openai::tool_stream_chunks(e, &mut ts, &ToolChoice::Auto, false, &mk)).collect()
}

/// The calls a client that accumulates `delta.tool_calls` by `index` ends up with: (index, id, type, name, arguments).
fn accumulate(chunks: &[Value]) -> Vec<(u64, String, String, String, String)> {
    let mut v: Vec<(u64, String, String, String, String)> = Vec::new();
    for c in chunks {
        for t in c["choices"][0]["delta"]["tool_calls"].as_array().unwrap_or(&Vec::new()) {
            let i = t["index"].as_u64().unwrap();
            if let Some(id) = t["id"].as_str() {
                assert_eq!(i as usize, v.len(), "a new call comes with the next index");
                v.push((i, id.to_string(), t["type"].as_str().unwrap().to_string(), t["function"]["name"].as_str().unwrap().to_string(), String::new()));
            } else {
                assert!(t.get("type").is_none() && t["function"].get("name").is_none(), "only the first chunk of a call has the name");
            }
            let last = v.last_mut().unwrap();
            assert_eq!(last.0, i);
            last.4.push_str(t["function"]["arguments"].as_str().unwrap());
        }
    }
    v
}

#[test]
fn the_chat_stream_sends_the_call_in_pieces_and_the_client_ends_with_the_same_call() {
    let text = format!("Let me look.\n<tool_call>\n{{\"name\": \"plan_trip\", \"arguments\": {NASTY}}}\n</tool_call>\n<tool_call>\n{{\"name\": \"now\", \"arguments\": {{}}}}\n</tool_call>");
    let frag = chunks(&hermes(), &text, "stop", true);
    let plain = chunks(&hermes(), &text, "stop", false);
    let (a, b) = (accumulate(&frag), accumulate(&plain));
    assert_eq!(a.len(), 2);
    assert_eq!(b.len(), 2);
    for i in 0..2 {
        assert_eq!((a[i].0, &a[i].2, &a[i].3, &a[i].4), (b[i].0, &b[i].2, &b[i].3, &b[i].4), "the pieces add up to the whole-call arguments");
    }
    assert!(a[0].4.starts_with("{\"city\":\"S\u{e3}o Paulo /"), "{}", a[0].4);
    // the arguments really came in several chunks, the call is not sent twice, and the end is a normal one
    let with_args = frag.iter().filter(|c| c["choices"][0]["delta"]["tool_calls"].is_array()).count();
    assert!(with_args > 4, "{with_args} chunks with tool_calls");
    assert_eq!(frag.iter().filter(|c| c["choices"][0]["delta"]["tool_calls"].as_array().is_some_and(|a| a.iter().any(|t| t["id"].is_string()))).count(), 2);
    let last = frag.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "tool_calls");
    assert!(last.get("buriti_tool_call_error").is_none());
    let content: String = frag.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(content, "Let me look.");
    // GigaChat streams too since A21 (the client still ends with the same call)
    let giga = ToolFormat::GigaChat { schemas: vec![] };
    let whole = chunks(&giga, "<|function_call|>{\"name\": \"now\", \"arguments\": {}}", "stop", true);
    let acc = accumulate(&whole);
    assert_eq!((acc.len(), acc[0].3.as_str(), acc[0].4.as_str()), (1, "now", "{}"));
}

#[test]
fn the_chat_stream_of_a_broken_call_ends_with_the_error_and_no_repeated_text() {
    let text = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Par";
    let c = chunks(&hermes(), text, "length", true);
    let acc = accumulate(&c);
    assert_eq!((acc.len(), acc[0].3.as_str(), acc[0].4.as_str()), (1, "get_weather", "{\"city\":\"Par"));
    let last = c.last().unwrap();
    assert_eq!(last["choices"][0]["finish_reason"], "length", "the engine's reason, not tool_calls");
    assert!(last["buriti_tool_call_error"].is_string());
    let content: String = c.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(content, "", "the raw call text is not sent again as content");
    // the call that was not started because it is not in the layout: the old behaviour (raw text and the error)
    let c = chunks(&hermes(), "<tool_call>\n{\"arguments\": {\"a\": ", "length", true);
    assert!(accumulate(&c).is_empty() && c.last().unwrap()["buriti_tool_call_error"].is_string());
    let content: String = c.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(content, "<tool_call>\n{\"arguments\": {\"a\": ");
}

// ------------------------------------------------------------------ A21: the XML formats, Gemma 4 and GigaChat
//
// Planted bugs (`BURITI_PLANT_A21_FRAG=<n>`, see `plant21`) and the tests that must FAIL under each:
// 1 (an XML value ends at the first closing tag): `values_that_look_like_their_end_do_not_end_early`, `every_fixture_call_streams_in_the_new_formats`;
// 2 (no comma between arguments): `the_new_formats_send_one_argument_at_a_time`; 3 (closing `}` lost): the same, and every `check`;
// 4 (every XML value stays text): `a_wrong_argument_or_an_unknown_function_is_never_sent`, `every_fixture_call_streams_in_the_new_formats`;
// 5 (only the first call): `several_calls_of_the_new_formats_keep_their_index`; 6 (Gemma bare token at the end of the text taken as finished):
// `gemma4_numbers_wait_for_their_delimiter`; 7 (required check skipped): `a_missing_required_argument_never_completes_the_call`;
// 8 (GigaChat looks for a second call): `gigachat_streams_its_single_call`; 9 (unknown function streamed): `a_wrong_argument_or_an_unknown_function_is_never_sent`;
// 10 (repeated Gemma key accepted): `a_wrong_argument_or_an_unknown_function_is_never_sent`.

use crate::tools::{gemma4, parse_tools, xml, Tool};

const HAND_TOOLS: &str = r#"{"tools":[
{"type":"function","function":{"name":"get_weather","description":"w","parameters":{"type":"object","properties":{"city":{"type":"string"}},"required":["city"]}}},
{"type":"function","function":{"name":"now","description":"n"}},
{"type":"function","function":{"name":"plan_trip","description":"p","parameters":{"type":"object","properties":{"stops":{"type":"array"},"days":{"type":"integer"},"note":{"type":"string"},"flag":{"type":"boolean"}},"required":["stops"]}}},
{"type":"function","function":{"name":"delete_all","description":"d","parameters":{"type":"object","properties":{}}}}
]}"#;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum D {
    Q,
    M,
    L,
    G,
}

fn new_fmts(tools: &[Tool], with_gemma: bool) -> Vec<(&'static str, ToolFormat, D)> {
    let xs: Vec<xml::XmlTool> = tools.iter().map(xml::schema_of).collect();
    let mut v = vec![
        ("qwen", ToolFormat::QwenXml { next: false, schemas: xs.clone() }, D::Q),
        ("qwen4", ToolFormat::Qwen4Xml { schemas: xs.clone() }, D::Q),
        ("qwen35", ToolFormat::XmlChat { kind: xml::Kind::Qwen35, schemas: xs.clone() }, D::Q),
        ("granite4", ToolFormat::XmlChat { kind: xml::Kind::Granite4, schemas: xs.clone() }, D::Q),
        ("minicpm", ToolFormat::MiniCpm { schemas: xs.clone() }, D::M),
        ("laguna", ToolFormat::GlmXml { schemas: xs.clone() }, D::L),
    ];
    if with_gemma {
        v.push(("gemma4", ToolFormat::Gemma4 { schemas: gemma4::schemas_of(tools).expect("the Gemma 4 schemas of the test tools") }, D::G));
    }
    v
}

fn val_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

fn g4_key(k: &str) -> String {
    if !k.is_empty() && k.bytes().all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.')) {
        k.to_string()
    } else {
        format!("<|\"|>{k}<|\"|>")
    }
}

fn g4_val(v: &Value) -> String {
    match v {
        Value::String(s) => format!("<|\"|>{s}<|\"|>"),
        Value::Array(a) => format!("[{}]", a.iter().map(g4_val).collect::<Vec<_>>().join(",")),
        Value::Object(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}:{}", g4_key(k), g4_val(v))).collect::<Vec<_>>().join(",")),
        other => other.to_string(),
    }
}

/// One call as the model of the dialect writes it. `spaced`: more white space between the parts.
fn call_text(d: D, name: &str, args: &[(&str, Value)], spaced: bool) -> String {
    let sep = if spaced { "\n  " } else { "" };
    match d {
        D::Q => {
            let mut s = format!("<tool_call>\n<function={name}>\n");
            for (k, v) in args {
                s.push_str(&format!("<parameter={k}>\n{}\n</parameter>\n", val_text(v)));
            }
            s.push_str("</function>\n</tool_call>");
            s
        }
        D::M => {
            let mut s = format!("<function name=\"{name}\">");
            for (k, v) in args {
                let t = val_text(v);
                let t = if v.is_string() && !t.contains("]]></param>") { format!("<![CDATA[{t}]]>") } else { t };
                s.push_str(&format!("{sep}<param name=\"{k}\">{t}</param>"));
            }
            s.push_str(&format!("{sep}</function>"));
            s
        }
        D::L => {
            let mut s = format!("<tool_call>{name}");
            for (k, v) in args {
                s.push_str(&format!("{sep}<arg_key>{k}</arg_key>{sep}<arg_value>{}</arg_value>", val_text(v)));
            }
            s.push_str(&format!("{sep}</tool_call>"));
            s
        }
        D::G => {
            let join = if spaced { ", " } else { "," };
            let body: Vec<String> = args.iter().map(|(k, v)| format!("{}:{}{}", g4_key(k), if spaced { " " } else { "" }, g4_val(v))).collect();
            format!("<|tool_call>call:{name}{{{}}}<tool_call|>", body.join(join))
        }
    }
}

fn arg_texts(r: &Run) -> Vec<String> {
    r.frags.iter().filter_map(|f| if let Frag::Args { text, .. } = f { Some(text.clone()) } else { None }).collect()
}

#[test]
fn the_new_formats_send_one_argument_at_a_time() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    for (label, fmt, d) in new_fmts(&tools, true) {
        let text = format!("Looking.\n{}", call_text(d, "get_weather", &[("city", json!("Paris"))], false));
        let r = run(&fmt, &[&text]);
        assert_eq!(arg_texts(&r), vec!["{\"city\":\"Paris\"".to_string(), "}".to_string()], "{label}");
        let trip = call_text(d, "plan_trip", &[("stops", json!(["a", "b"])), ("days", json!(3)), ("note", json!("hi there")), ("flag", json!(true))], false);
        let r = run(&fmt, &[&trip]);
        assert_eq!(
            arg_texts(&r),
            vec!["{\"stops\":[\"a\",\"b\"]".to_string(), ",\"days\":3".to_string(), ",\"note\":\"hi there\"".to_string(), ",\"flag\":true".to_string(), "}".to_string()],
            "{label}"
        );
        for spaced in [false, true] {
            check(&fmt, &format!("Looking.\n{}", call_text(d, "get_weather", &[("city", json!("Paris"))], spaced)), None);
            check(&fmt, &call_text(d, "plan_trip", &[("stops", json!(["a", "b"])), ("days", json!(3)), ("note", json!("two\nlines")), ("flag", json!(false))], spaced), None);
            // no argument at all: `{}` in one piece
            let r = run(&fmt, &[&call_text(d, "now", &[], spaced)]);
            assert_eq!(arg_texts(&r), vec!["{}".to_string()], "{label}");
            check(&fmt, &call_text(d, "now", &[], spaced), None);
        }
        // the text that follows the call stays text, as in the whole-call form
        check(&fmt, &format!("{} And that is all.", call_text(d, "get_weather", &[("city", json!("Rio"))], false)), None);
    }
}

#[test]
fn several_calls_of_the_new_formats_keep_their_index() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    for (label, fmt, d) in new_fmts(&tools, true) {
        let a = call_text(d, "get_weather", &[("city", json!("A"))], false);
        let b = call_text(d, "now", &[], false);
        let c = call_text(d, "plan_trip", &[("stops", json!([])), ("days", json!(2))], true);
        let text = format!("{a}\n{b}\n{c}");
        check(&fmt, &text, None);
        let r = run(&fmt, &[&text]);
        let got = assemble(&r.frags);
        assert_eq!(got.iter().map(|g| g.1.as_str()).collect::<Vec<_>>(), vec!["get_weather", "now", "plan_trip"], "{label}");
    }
    // a Qwen call without `<tool_call>` around it (the model sometimes omits it) is streamed too
    let tools = parse_tools(HAND_TOOLS).unwrap();
    let (_, fmt, _) = new_fmts(&tools, false).remove(0);
    check(&fmt, "<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n</function>", None);
}

#[test]
fn values_that_look_like_their_end_do_not_end_early() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    let nasty: [(D, &str); 4] = [
        (D::Q, "a\n</parameter>\nnot a parameter\n</param"),
        (D::Q, "x\n</parameter>\n<param is text\n</parameter> y"),
        (D::M, "a]]>b"),
        (D::L, "x</arg_value> y </arg_value>z"),
    ];
    for (label, fmt, d) in new_fmts(&tools, false) {
        for (nd, v) in nasty {
            if nd != d {
                continue;
            }
            let args = [("stops", json!([])), ("note", json!(v)), ("days", json!(4))];
            for spaced in [false, true] {
                check(&fmt, &call_text(d, "plan_trip", &args, spaced), None);
            }
            let r = run(&fmt, &[&call_text(d, "plan_trip", &args, false)]);
            let a: String = arg_texts(&r).concat();
            assert!(a.contains(&serde_json::to_string(v).unwrap()), "{label}: {a}");
        }
    }
}

#[test]
fn gemma4_numbers_wait_for_their_delimiter() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    let (_, fmt, _) = new_fmts(&tools, true).pop().unwrap();
    for text in [
        "<|tool_call>call:plan_trip{stops:[<|\"|>a<|\"|>],days:123}<tool_call|>",
        "<|tool_call>call:plan_trip{days:1,stops:[1.5,2e3,-4],note:<|\"|>x<|\"|>}<tool_call|>",
        "<|tool_call>call:plan_trip{stops:[],flag:true,days:100}",
    ] {
        check(&fmt, text, None);
    }
    let r = run(&fmt, &["<|tool_call>call:plan_trip{stops:[],days:12"]);
    assert_eq!(arg_texts(&r), vec!["{\"stops\":[]".to_string()], "a number that may still grow is not sent");
}

#[test]
fn a_wrong_argument_or_an_unknown_function_is_never_sent() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    for (label, fmt, d) in new_fmts(&tools, true) {
        // a function that was not offered: the call is not started
        let r = run(&fmt, &[&call_text(d, "delete_all", &[], false)]);
        assert!(r.frags.is_empty() && r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some(), "{label}: {:?}", r.frags);
        // a value of the wrong type (an integer parameter that gets a word): only what came before it is sent, the call never closes
        let bad = call_text(d, "plan_trip", &[("stops", json!([])), ("days", json!("abc"))], false);
        let r = run(&fmt, &[&bad]);
        assert_eq!(r.sent.len(), 1, "{label}");
        assert_eq!(r.sent[0].args, "{\"stops\":[]", "{label}");
        assert!(r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some(), "{label}");
        // an argument the function does not declare
        let r = run(&fmt, &[&call_text(d, "get_weather", &[("city", json!("x")), ("zzz", json!(1))], false)]);
        assert_eq!(r.sent[0].args, "{\"city\":\"x\"", "{label}");
        assert!(r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some(), "{label}");
        // the same argument twice
        let r = run(&fmt, &[&call_text(d, "get_weather", &[("city", json!("a")), ("city", json!("b"))], false)]);
        assert_eq!(r.sent[0].args, "{\"city\":\"a\"", "{label}");
        assert!(r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some(), "{label}");
    }
}

#[test]
fn a_missing_required_argument_never_completes_the_call() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    for (label, fmt, d) in new_fmts(&tools, true) {
        let text = call_text(d, "plan_trip", &[("days", json!(3))], false);
        for pieces in splits(&text) {
            let refs: Vec<&str> = pieces.iter().map(String::as_str).collect();
            let r = run(&fmt, &refs);
            assert!(r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some(), "{label}");
            let args: String = arg_texts(&r).concat();
            assert_eq!(args, "{\"days\":3", "{label}: the arguments of an incomplete call are never closed");
            assert!(J::parse(&args).is_err(), "{label}");
            assert!(r.done.tail.is_empty(), "{label}: the call was sent in fragments, its text is not repeated");
        }
    }
}

#[test]
fn gigachat_streams_its_single_call() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    let xs: Vec<xml::XmlTool> = tools.iter().map(xml::schema_of).collect();
    let giga = ToolFormat::GigaChat { schemas: xs };
    let call = "<|function_call|>{\"name\": \"plan_trip\", \"arguments\": {\"stops\": [\"a\", \"b\"], \"days\": 3, \"note\": \"S\\u00e3o \\/ \\\"x\\\"\"}}";
    check(&giga, call, None);
    check(&giga, &format!("Ok, I will plan it.{call}"), None);
    check(&giga, &format!("{call}<|message_sep|>\n"), None);
    check(&giga, "<|function_call|>{\n \"name\" : \"now\" ,\n \"arguments\" : { } }", None);
    // the arguments as null or as a text are not streamed (the parser reads them at the end)
    check(&giga, "<|function_call|>{\"name\": \"now\", \"arguments\": null}", Some(0));
    check(&giga, "<|function_call|>{\"name\": \"get_weather\", \"arguments\": \"{\\\"city\\\": \\\"x\\\"}\"}", Some(0));
    // a second call in one message is an error of the whole answer: only the first is ever started
    let two = format!("{call}{call}");
    let r = run(&giga, &[&two]);
    assert_eq!(assemble(&r.frags).len(), 1);
    assert!(r.done.outcome.calls.is_empty() && r.done.outcome.error.is_some());
    // a function that was not offered is not started
    let r = run(&giga, &["<|function_call|>{\"name\": \"delete_all\", \"arguments\": {}}"]);
    assert!(r.frags.is_empty() && r.done.outcome.error.is_some());
    // the text before the call flows as content
    let r = run(&giga, &["Hello <|func", "tion_call|>{\"name\": \"now\", \"arguments\": {}}"]);
    assert_eq!(r.content, "Hello");
}

fn fixture_calls() -> Vec<(String, String)> {
    let mut calls: Vec<(String, String)> = Vec::new();
    for (file, text) in FIXTURES {
        let j: Value = serde_json::from_str(text).unwrap_or_else(|e| panic!("{file}: {e}"));
        for c in j["cases"].as_array().unwrap_or(&Vec::new()) {
            let Some(raw) = c["request_raw"].as_str() else { continue };
            let Ok(req) = serde_json::from_str::<Value>(raw) else { continue };
            for m in req["messages"].as_array().unwrap_or(&Vec::new()) {
                for tc in m["tool_calls"].as_array().unwrap_or(&Vec::new()) {
                    let name = tc["function"]["name"].as_str().unwrap_or("").to_string();
                    let args = match &tc["function"]["arguments"] {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    calls.push((name, args));
                }
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    calls.retain(|c| seen.insert(c.clone()));
    calls
}

fn schema_json(v: &Value) -> Value {
    match v {
        Value::String(_) => json!({ "type": "string" }),
        Value::Number(n) if n.is_i64() || n.is_u64() => json!({ "type": "integer" }),
        Value::Number(_) => json!({ "type": "number" }),
        Value::Bool(_) => json!({ "type": "boolean" }),
        Value::Null => json!({ "type": "null" }),
        Value::Array(_) => json!({ "type": "array" }),
        Value::Object(m) => json!({ "type": "object", "properties": m.iter().map(|(k, v)| (k.clone(), schema_json(v))).collect::<serde_json::Map<String, Value>>() }),
    }
}

/// Every call written in the history of the fixtures, written in each of the new formats with the schema its own arguments imply: the pieces must add up to the
/// whole-call arguments, cut at every position.
#[test]
fn every_fixture_call_streams_in_the_new_formats() {
    let calls = fixture_calls();
    assert!(calls.len() >= 3, "{} distinct calls", calls.len());
    let (mut tried, mut skipped) = (0usize, 0usize);
    for (name, args) in &calls {
        let Ok(Value::Object(m)) = serde_json::from_str::<Value>(args) else { continue };
        let props: serde_json::Map<String, Value> = m.iter().map(|(k, v)| (k.clone(), schema_json(v))).collect();
        let req: Vec<Value> = m.keys().map(|k| json!(k)).collect();
        let body = json!({ "tools": [{ "type": "function", "function": { "name": name, "description": "d", "parameters": { "type": "object", "properties": props, "required": req } } }] });
        let tools = parse_tools(&body.to_string()).unwrap();
        let pairs: Vec<(String, Value)> = m.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
        let args_ref: Vec<(&str, Value)> = pairs.iter().map(|(k, v)| (k.as_str(), v.clone())).collect();
        let with_gemma = gemma4::schemas_of(&tools).is_ok();
        for (label, fmt, d) in new_fmts(&tools, with_gemma) {
            for spaced in [false, true] {
                let text = call_text(d, name, &args_ref, spaced);
                if whole(&fmt, &text).error.is_some() {
                    skipped += 1; // a value the format cannot carry (for instance text that looks like its own closing tag)
                    continue;
                }
                tried += 1;
                let w = whole(&fmt, &text);
                let r = run(&fmt, &[&text]);
                let got = assemble(&r.frags);
                assert_eq!(got.len(), 1, "{label} {text:?}");
                assert_eq!((got[0].1.as_str(), got[0].2.as_str()), (w.calls[0].name.as_str(), w.calls[0].arguments.as_str()), "{label} {text:?}");
                // and cut in a few places (the exhaustive cut is in `check`; here the calls are many, so only a sample of the cuts)
                let chars: Vec<String> = text.chars().map(String::from).collect();
                let refs: Vec<&str> = chars.iter().map(String::as_str).collect();
                let r = run(&fmt, &refs);
                assert_eq!(assemble(&r.frags), got, "{label} one character at a time {text:?}");
            }
        }
    }
    assert!(tried >= 30, "{tried} written calls ({skipped} skipped)");
    assert!(skipped * 2 < tried, "too many skipped: {skipped} of {tried}");
}

#[test]
fn the_chat_stream_of_the_new_formats_sends_pieces_and_the_client_ends_with_the_same_call() {
    let tools = parse_tools(HAND_TOOLS).unwrap();
    for (label, fmt, d) in new_fmts(&tools, true) {
        let text = format!(
            "Let me look.\n{}\n{}",
            call_text(d, "plan_trip", &[("stops", json!(["x", "y"])), ("days", json!(2)), ("note", json!("n"))], false),
            call_text(d, "now", &[], false)
        );
        let frag = chunks(&fmt, &text, "stop", true);
        let plain = chunks(&fmt, &text, "stop", false);
        let (a, b) = (accumulate(&frag), accumulate(&plain));
        assert_eq!((a.len(), b.len()), (2, 2), "{label}");
        for i in 0..2 {
            assert_eq!((a[i].0, &a[i].2, &a[i].3, &a[i].4), (b[i].0, &b[i].2, &b[i].3, &b[i].4), "{label}: the pieces add up to the whole-call arguments");
        }
        let with_args = frag.iter().filter(|c| c["choices"][0]["delta"]["tool_calls"].is_array()).count();
        assert!(with_args >= 5, "{label}: {with_args} chunks with tool_calls");
        assert_eq!(frag.last().unwrap()["choices"][0]["finish_reason"], "tool_calls", "{label}");
        assert!(frag.last().unwrap().get("buriti_tool_call_error").is_none(), "{label}");
        let content: String = frag.iter().filter_map(|c| c["choices"][0]["delta"]["content"].as_str()).collect();
        assert_eq!(content, "Let me look.", "{label}");
        // a call cut by max_tokens in the middle of an argument: what was complete went out, the end says why
        let full = call_text(d, "plan_trip", &[("stops", json!(["x"])), ("note", json!("a long text that never ends"))], false);
        let cut = chunks(&fmt, &full[..full.find("a long").unwrap() + 8], "length", true);
        let last = cut.last().unwrap();
        assert!(last["buriti_tool_call_error"].is_string(), "{label}");
        assert_eq!(last["choices"][0]["finish_reason"], "length", "{label}");
    }
}
