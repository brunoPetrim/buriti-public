//! A26: DeepSeek-R1-0528 calls in fragments. Planted bugs `BURITI_PLANT_A26_FRAG=1..4` (see `plant26`): 1 and 4: `every_cut_of_a_deepseek_answer...`;
//! 2: `several_deepseek_calls...`; 3: `a_call_after_text_is_not_streamed`. 5..10 are the Responses route (`responses.rs`).

use std::sync::atomic::{AtomicUsize, Ordering};

use super::*;
use crate::tools::deepseek::{CALLS_BEGIN, CALLS_END, CALL_BEGIN, CALL_END, SEP};
use crate::tools::{parse_output, ToolStream};

fn gen_id() -> String {
    static N: AtomicUsize = AtomicUsize::new(0);
    format!("call_{}", N.fetch_add(1, Ordering::SeqCst))
}

fn offered() -> Vec<String> {
    vec!["get_weather".to_string(), "now".to_string()]
}

fn fmt() -> ToolFormat {
    ToolFormat::DeepSeek { schemas: vec![] }
}

fn call(name: &str, args: &str) -> String {
    format!("{CALL_BEGIN}function{SEP}{name}\n```json\n{args}\n```{CALL_END}")
}

/// Streams `pieces`; returns the (name, concatenated arguments) sent in fragments and the finished content.
fn run(pieces: &[String]) -> (Vec<(String, String)>, String, crate::tools::Outcome) {
    let mut ts = ToolStream::new(&fmt(), &offered());
    ts.stream_fragments(gen_id);
    let (mut sent, mut content): (Vec<(String, String)>, String) = (Vec::new(), String::new());
    let mut frags = Vec::new();
    for p in pieces {
        content.push_str(&ts.feed(p));
        frags.extend(ts.take_fragments());
    }
    for f in frags {
        match f {
            Frag::Start { index, name, .. } => {
                assert_eq!(index, sent.len());
                sent.push((name, String::new()));
            }
            Frag::Args { index, text } => {
                assert_eq!(index + 1, sent.len());
                sent[index].1.push_str(&text);
            }
        }
    }
    let done = ts.finish(&mut || "x".to_string());
    content.push_str(&done.tail);
    (sent, content, done.outcome)
}

/// Every cut in two, one character at a time, and whole: the fragments are exactly the first `streamed` calls of the parser.
fn check(text: &str, streamed: usize) {
    let w = parse_output(&fmt(), text, &offered(), &mut || "w".to_string());
    assert!(w.error.is_none(), "{:?}", w.error);
    let mut cuts = vec![vec![text.to_string()], text.chars().map(String::from).collect()];
    cuts.extend(text.char_indices().map(|(k, _)| vec![text[..k].to_string(), text[k..].to_string()]));
    for pieces in cuts {
        let (sent, content, o) = run(&pieces);
        let want: Vec<(String, String)> = w.calls.iter().take(streamed).map(|c| (c.name.clone(), c.arguments.clone())).collect();
        assert_eq!(sent, want, "{pieces:?}");
        assert_eq!(o.calls.len(), w.calls.len());
        assert_eq!(content, w.content.clone().unwrap_or_default(), "{pieces:?}");
    }
}

const ARGS: &str = "{\n  \"city\": \"S\\u00e3o Paulo \\/ \\\"BR\\\"\\n\",\n  \"stops\": [1, 2.5e3, true, null, {\"a\": \"```\"}]\n}";

#[test]
fn every_cut_of_a_deepseek_answer_streams_the_same_arguments() {
    check(&format!("{CALLS_BEGIN}{}{CALLS_END}", call("get_weather", ARGS)), 1);
    check(&format!("Let me check.{CALLS_BEGIN}{}{CALLS_END}", call("get_weather", "{\"city\": \"Paris\"}")), 1);
    // without <calls_begin> and <calls_end>
    check(&call("now", "{}"), 1);
}

#[test]
fn several_deepseek_calls_keep_their_index() {
    let text = format!("{CALLS_BEGIN}{}\n{}\n{}{CALLS_END}", call("get_weather", "{\"city\": \"A\"}"), call("now", "{}"), call("get_weather", "{\"city\": \"B\"}"));
    check(&text, 3);
}

#[test]
fn a_call_after_text_is_not_streamed() {
    // the parser stops at the first thing that is not a call: the block after the text stays content
    let text = format!("{CALLS_BEGIN}{}{CALLS_END} and then {CALLS_BEGIN}{}{CALLS_END}", call("now", "{}"), call("now", "{}"));
    check(&text, 1);
}

#[test]
fn a_deepseek_call_that_breaks_after_it_started_is_not_repeated_as_text() {
    let text = format!("Go.{CALLS_BEGIN}{CALL_BEGIN}function{SEP}get_weather\n```json\n{{\"city\": \"Par");
    let (sent, content, o) = run(&[text]);
    assert_eq!(sent, vec![("get_weather".to_string(), "{\"city\":\"Par".to_string())]);
    assert_eq!(content, "Go.");
    assert!(o.calls.is_empty() && o.error.is_some());
    // a function that was not offered never starts and comes back as text with the error
    let text = format!("{CALLS_BEGIN}{}{CALLS_END}", call("rm", "{}"));
    let (sent, content, o) = run(&[text.clone()]);
    assert!(sent.is_empty() && o.error.is_some());
    assert_eq!(content, text);
}

/// The two calls as llama.cpp (b12606) renders them with the real DeepSeek-R1-0528 template: the layout of the file, not one typed here. It is the
/// rendering of a history turn; no recording of a real model's answer exists in the repository.
#[test]
fn the_recorded_template_rendering_of_two_calls_streams() {
    let j: serde_json::Value = serde_json::from_str(include_str!("../../tools/fixtures/tool-prompts/deepseek-r1-0528.json")).unwrap();
    let case = j["cases"].as_array().unwrap().iter().find(|c| c["name"] == "two_calls_no_text").unwrap();
    let prompt = case["prompt"].as_str().unwrap();
    let turn = &prompt[prompt.rfind("Paris and Rome?").unwrap()..];
    let block = &turn[turn.find(CALLS_BEGIN).unwrap()..turn.find(CALLS_END).unwrap() + CALLS_END.len()];
    check(block, 2);
    let (sent, _, _) = run(&[block.to_string()]);
    assert_eq!(sent[1], ("get_weather".to_string(), "{\"city\":\"Rome\",\"days\":3}".to_string()));
}
