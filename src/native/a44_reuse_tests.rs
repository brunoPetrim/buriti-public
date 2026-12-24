//! A44: the scenario of an agent that sends a long prompt again with only its last tokens changed. The engine must recompute
//! only the changed tail (all the positions before the first different token are reused), report the reuse truthfully in the
//! final chunk (`usage.prompt_tokens_details.cached_tokens`), and give the SAME logits as a fresh session that computed the
//! whole prompt. A prompt that differs at token 0 reuses nothing. Synthetic models, no files needed (the hybrid Qwen3.5 case with
//! the checkpoint ring is in `qwen35_a44_reuse_tests.rs`). Plants (`BURITI_PLANT_A44_REUSE`, ids 10 to 12, see `reusable_prefix`):
//! 10 = the reuse stops 40 tokens early, 11 = the cache survives a different first token, 12 = the old prompt's whole cache or
//! checkpoint is used past the first difference.

use super::model::lora_tests::*;
use super::*;

fn greedy() -> Sampling {
    Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
}

/// Runs a raw-text request and returns everything sent to the client.
pub(crate) fn go_text(model: &Model, sess: &mut Session, prompt: &[u32], max_new: usize) -> String {
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    run(model, sess, prompt.to_vec(), max_new, greedy(), &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    out
}

/// `(prompt_tokens, cached_tokens)` of the final usage chunk of a stream the engine produced.
pub(crate) fn usage_of(out: &str) -> (u64, u64) {
    for line in out.lines() {
        let Some(json) = line.strip_prefix("data: ") else { continue };
        let Ok(v) = serde_json::from_str::<serde_json::Value>(json) else { continue };
        if v["usage"].is_object() {
            let cached = v["usage"]["prompt_tokens_details"]["cached_tokens"].as_u64().expect("the final chunk must carry usage.prompt_tokens_details.cached_tokens");
            return (v["usage"]["prompt_tokens"].as_u64().unwrap(), cached);
        }
    }
    panic!("no usage chunk in the engine output: {out}");
}

/// A prompt of `n` tokens and a copy whose tokens from `d` on are all different.
pub(crate) fn changed_tail(a: &[u32], d: usize) -> Vec<u32> {
    let mut b = a[..d].to_vec();
    b.extend(a[d..].iter().map(|&t| 4 + (t - 4 + 1) % 250));
    assert!(b.iter().zip(a).position(|(x, y)| x != y) == Some(d) || d >= a.len());
    b
}

#[test]
fn a44_reuse_dense_only_the_changed_tail_is_recomputed() {
    for arch in ["qwen2", "llama"] {
        let f = Files::new("a44-reuse");
        let p = f.path("m.gguf");
        write_base(&base_weights(arch, 201), Q8_0, arch, &p);
        let model = Model::load_with(&p, false).unwrap();
        let ctx = 512;
        let a: Vec<u32> = (0..300u32).map(|i| 4 + (i * 7 + 3) % 250).collect();
        // (name, first different position): the last 4 tokens, the last one only, half way
        for (name, d) in [("tail-4", 296usize), ("tail-1", 299), ("half", 150)] {
            let b = changed_tail(&a, d);
            assert_eq!(b.len(), a.len());
            let mut fresh = model.new_session(ctx);
            let fresh_out = go_text(&model, &mut fresh, &b, 4);
            assert_eq!(usage_of(&fresh_out), (300, 0), "{arch} {name}: a fresh session reuses nothing");

            let mut s = model.new_session(ctx);
            go_text(&model, &mut s, &a, 4);
            let out = go_text(&model, &mut s, &b, 4);
            let (prompt_tokens, cached) = usage_of(&out);
            assert_eq!(prompt_tokens, 300, "{arch} {name}");
            // every position before the first different token is reused (the last prompt token is always recomputed)
            assert_eq!(cached, d.min(299) as u64, "{arch} {name}: reused {cached} of {prompt_tokens}, the first different token is at {d}");
            assert!(cached <= prompt_tokens);
            assert_eq!(s.tokens, fresh.tokens, "{arch} {name}: tokens differ");
            assert_eq!(s.logits, fresh.logits, "{arch} {name}: logits differ from a fresh session (strict equality)");
        }
        // the same prompt again: everything but the last token
        let mut s = model.new_session(ctx);
        go_text(&model, &mut s, &a, 4);
        let (_, cached) = usage_of(&go_text(&model, &mut s, &a, 4));
        assert_eq!(cached, 299, "{arch}: identical prompt");
        // a different first token: nothing may be reused, and the answer is the one of a fresh session
        let mut c0 = a.clone();
        c0[0] = 4 + (a[0] - 4 + 1) % 250;
        let mut fresh = model.new_session(ctx);
        go_text(&model, &mut fresh, &c0, 4);
        let mut s = model.new_session(ctx);
        go_text(&model, &mut s, &a, 4);
        let (_, cached) = usage_of(&go_text(&model, &mut s, &c0, 4));
        assert_eq!(cached, 0, "{arch}: a prompt that differs at token 0 reuses nothing");
        assert_eq!(s.tokens, fresh.tokens, "{arch}: token 0 differs: tokens");
        assert_eq!(s.logits, fresh.logits, "{arch}: token 0 differs: logits");
    }
}

/// The count never exceeds the prompt, also for a prompt shorter than the cache and for a one-token prompt.
#[test]
fn a44_reuse_count_never_exceeds_the_prompt() {
    let f = Files::new("a44-reuse-short");
    let p = f.path("m.gguf");
    write_base(&base_weights("qwen2", 202), Q8_0, "qwen2", &p);
    let model = Model::load_with(&p, false).unwrap();
    let a: Vec<u32> = (0..120u32).map(|i| 4 + (i * 5 + 1) % 250).collect();
    let mut s = model.new_session(256);
    go_text(&model, &mut s, &a, 4);
    for n in [1usize, 2, 60, 119, 120] {
        let mut s2 = model.new_session(256);
        go_text(&model, &mut s2, &a, 4);
        let (prompt_tokens, cached) = usage_of(&go_text(&model, &mut s2, &a[..n], 2));
        assert_eq!(prompt_tokens, n as u64);
        assert!(cached < prompt_tokens, "prefix of {n}: cached {cached} of {prompt_tokens} (the last token is recomputed)");
        assert_eq!(cached, (n - 1) as u64);
    }
}

/// The wire form of the final chunk (what the routes read): the field is there, 0 without reuse, clamped to the prompt.
#[test]
fn a44_reuse_final_chunk_carries_the_count() {
    let parse = |b: Bytes| -> serde_json::Value { serde_json::from_str(String::from_utf8_lossy(&b).trim().strip_prefix("data: ").unwrap()).unwrap() };
    let v = parse(sse_final(Kind::Chat, "stop", 12, 5, 7, None));
    assert_eq!(v["usage"], serde_json::json!({ "prompt_tokens": 12, "completion_tokens": 5, "total_tokens": 17, "prompt_tokens_details": { "cached_tokens": 7 } }));
    assert_eq!(parse(sse_final(Kind::Chat, "stop", 12, 5, 0, None))["usage"]["prompt_tokens_details"]["cached_tokens"], 0);
    assert_eq!(parse(sse_final(Kind::Text, "length", 12, 5, 99, None))["usage"]["prompt_tokens_details"]["cached_tokens"], 12);
}

/// The hand-written chat formats of the own engine (ChatML and Llama 3, on the synthetic models): the ids of a request are a prefix of
/// the ids of the next request of the same conversation (history, tool calls and results included), token by token.
#[test]
fn a44_reuse_dense_chat_formats_are_append_only() {
    use crate::engine::ChatMsg;
    let m = |r: &str, c: &str| ChatMsg { role: r.to_string(), content: c.to_string() };
    for arch in ["qwen2", "llama"] {
        let f = Files::new("a44-prefix");
        let p = f.path("m.gguf");
        write_base(&base_weights(arch, 203), Q8_0, arch, &p);
        let model = Model::load_with(&p, false).unwrap();
        let convs: Vec<(&str, Vec<ChatMsg>)> = vec![
            ("plain", vec![m("system", "Be brief."), m("user", "Hello"), m("assistant", "Hi there!"), m("user", "How are you?"), m("assistant", "Fine."), m("user", "Bye.")]),
            (
                "tool-calls",
                vec![
                    m("system", "Use tools."),
                    m("user", "Weather in Paris?"),
                    m("assistant", "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>"),
                    m("user", "<tool_response>\n{\"temp_c\": 20}\n</tool_response>"),
                    m("assistant", "It is 20 C."),
                    m("user", "And London?"),
                    m("assistant", "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"London\"}}\n</tool_call>"),
                    m("user", "<tool_response>\n{\"temp_c\": 15}\n</tool_response>"),
                ],
            ),
        ];
        let mut compared = 0;
        for (name, msgs) in convs {
            for i in 0..msgs.len() - 2 {
                if msgs[i].role == "assistant" || msgs[i + 1].role != "assistant" {
                    continue;
                }
                let first = model.tok.chat_prompt(&msgs[..=i]);
                let next = model.tok.chat_prompt(&msgs[..=i + 2]);
                let n = first.iter().zip(&next).take_while(|(a, b)| a == b).count();
                assert_eq!(n, first.len(), "{arch}/{name}: the prompt of the request at message {i} is not a prefix of the next request (first difference at id {n} of {})", first.len());
                compared += 1;
            }
        }
        assert!(compared >= 4, "{arch}: the test compared {compared} pairs");
    }
}
