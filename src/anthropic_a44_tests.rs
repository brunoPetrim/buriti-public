//! A44: `usage.cache_read_input_tokens` on the Anthropic route is what the engine reused from its cache; it is left out when the engine
//! did not say (llama-server without `timings.cache_n`), `input_tokens` stays the whole prompt, and `cache_creation_input_tokens` is
//! never invented. Plants: `BURITI_PLANT_A44_REUSE` 1 (count always 0), 2 (count = prompt), 4 (wrong field name).

use super::*;

fn chunk(text: &str, finish: Option<&str>) -> Value {
    json!({ "choices": [{ "index": 0, "delta": { "content": text }, "finish_reason": finish }] })
}

fn finished(usage: Value) -> (Vec<Value>, Value) {
    let mut a = Assembler::new("m".into(), false, vec![], None);
    let mut ev = a.start();
    for c in [chunk("hi", None), chunk("", Some("stop")), json!({ "choices": [], "usage": usage })] {
        ev.extend(a.feed(&c));
    }
    ev.extend(a.end());
    let m = a.message();
    (ev, m)
}

#[test]
fn a44_reuse_anthropic_reports_cache_read_tokens() {
    let (ev, msg) = finished(json!({ "prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103, "prompt_tokens_details": { "cached_tokens": 64 } }));
    let want = json!({ "input_tokens": 100, "output_tokens": 3, "cache_read_input_tokens": 64 });
    assert_eq!(msg["usage"], want, "the whole answer");
    let delta = ev.iter().find(|e| e["type"] == "message_delta").expect("message_delta");
    assert_eq!(delta["usage"], want, "the stream");
    assert!(msg["usage"].get("cache_creation_input_tokens").is_none());
}

#[test]
fn a44_reuse_anthropic_zero_and_clamp() {
    let (_, msg) = finished(json!({ "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": { "cached_tokens": 0 } }));
    assert_eq!(msg["usage"], json!({ "input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 0 }));
    let (_, msg) = finished(json!({ "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13, "prompt_tokens_details": { "cached_tokens": 999 } }));
    assert_eq!(msg["usage"]["cache_read_input_tokens"], 10, "never above the prompt");
}

#[test]
fn a44_reuse_anthropic_leaves_the_field_out_when_unknown() {
    let (_, msg) = finished(json!({ "prompt_tokens": 10, "completion_tokens": 3, "total_tokens": 13 }));
    assert_eq!(msg["usage"], json!({ "input_tokens": 10, "output_tokens": 3 }));
}
