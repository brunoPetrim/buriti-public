//! A44: `usage.prompt_tokens_details.cached_tokens` of `/v1/chat/completions` (and `/v1/completions`): the prompt tokens the engine
//! reused instead of computing. Present in the single answer and in the final usage chunk of a stream (`include_usage`), 0 when
//! nothing was reused, never above `prompt_tokens`, and left out (not invented) when the engine does not say. Plants:
//! `BURITI_PLANT_A44_REUSE` 1 (count always 0), 2 (count = prompt), 3 (the stream's final chunk loses the field).

use super::*;

fn engine_chunk(usage: Value) -> Value {
    json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }], "usage": usage })
}

fn mk(choices: Vec<Value>, usage: Option<Value>) -> Value {
    let mut c = json!({ "choices": choices });
    if let Some(u) = usage {
        c["usage"] = u;
    }
    c
}

#[test]
fn a44_reuse_normalize_usage_carries_the_count() {
    let u = normalize_usage(&engine_chunk(json!({ "prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103, "prompt_tokens_details": { "cached_tokens": 64 } }))).unwrap();
    assert_eq!(u, json!({ "prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103, "prompt_tokens_details": { "cached_tokens": 64 } }));
    // nothing reused: an explicit 0
    let u = normalize_usage(&engine_chunk(json!({ "prompt_tokens": 100, "completion_tokens": 3, "prompt_tokens_details": { "cached_tokens": 0 } }))).unwrap();
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 0);
    // never above the prompt
    let u = normalize_usage(&engine_chunk(json!({ "prompt_tokens": 100, "completion_tokens": 3, "prompt_tokens_details": { "cached_tokens": 5000 } }))).unwrap();
    assert_eq!(u["prompt_tokens_details"]["cached_tokens"], 100);
}

#[test]
fn a44_reuse_normalize_usage_does_not_invent_the_count() {
    let u = normalize_usage(&engine_chunk(json!({ "prompt_tokens": 9, "completion_tokens": 2 }))).unwrap();
    assert_eq!(u, json!({ "prompt_tokens": 9, "completion_tokens": 2, "total_tokens": 11 }), "an engine that does not say leaves the field out");
    // llama-server: `timings.cache_n` next to the usage
    let mut v = engine_chunk(json!({ "prompt_tokens": 50, "completion_tokens": 2 }));
    v["timings"] = json!({ "cache_n": 32, "predicted_n": 2 });
    assert_eq!(normalize_usage(&v).unwrap()["prompt_tokens_details"]["cached_tokens"], 32);
}

#[test]
fn a44_reuse_the_final_chunk_of_a_stream_carries_the_count() {
    let v = engine_chunk(json!({ "prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103, "prompt_tokens_details": { "cached_tokens": 64 } }));
    let out = stream_chunks(&v, true, true, &mk);
    let last = out.last().expect("a usage chunk");
    assert_eq!(last["usage"]["prompt_tokens_details"]["cached_tokens"], 64, "the final usage chunk of the stream");
    assert_eq!(last["usage"]["total_tokens"], 103);
    // without include_usage the usage never goes out
    assert!(stream_chunks(&v, true, false, &mk).iter().all(|c| c.get("usage").is_none()));
    // /v1/completions shares the path
    assert_eq!(stream_chunks(&v, false, true, &mk).last().unwrap()["usage"]["prompt_tokens_details"]["cached_tokens"], 64);
}
