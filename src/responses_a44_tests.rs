//! A44: `usage.input_tokens_details.cached_tokens` of `/v1/responses` is what the engine reused (it was hard-coded 0). Plants:
//! `BURITI_PLANT_A44_REUSE` 1 (count lost in `normalize_usage`), 2 (count = prompt), 5 (this route ignores the count).

use super::*;

#[test]
fn a44_reuse_responses_reports_cached_tokens() {
    let echo = convert(&json!({ "input": "x" }), "{}").unwrap().echo;
    for (cached, want) in [(64u64, 64u64), (0, 0), (999, 100)] {
        let mut a = Assembler::new(echo.clone(), "m".into(), None);
        let mut ev = a.start();
        for c in [
            json!({ "choices": [{ "index": 0, "delta": { "content": "hi" }, "finish_reason": null }] }),
            json!({ "choices": [{ "index": 0, "delta": {}, "finish_reason": "stop" }] }),
            json!({ "choices": [], "usage": { "prompt_tokens": 100, "completion_tokens": 3, "total_tokens": 103, "prompt_tokens_details": { "cached_tokens": cached } } }),
        ] {
            ev.extend(a.feed(&c));
        }
        let r = a.end();
        let u = &r["response"]["usage"];
        assert_eq!(u["input_tokens"], 100);
        assert_eq!(u["input_tokens_details"]["cached_tokens"], want, "cached {cached} of 100");
    }
}

#[test]
fn a44_reuse_responses_is_zero_when_the_engine_does_not_say() {
    let echo = convert(&json!({ "input": "x" }), "{}").unwrap().echo;
    let mut a = Assembler::new(echo, "m".into(), None);
    a.start();
    a.feed(&json!({ "choices": [{ "index": 0, "delta": { "content": "hi" }, "finish_reason": "stop" }], "usage": { "prompt_tokens": 7, "completion_tokens": 1, "total_tokens": 8 } }));
    let r = a.end();
    assert_eq!(r["response"]["usage"]["input_tokens_details"]["cached_tokens"], 0);
}
