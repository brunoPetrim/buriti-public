//! Speculative decoding by prompt lookup (`spec.rs`): the output must be IDENTICAL to normal decoding.
//!
//! Every case generates the same request twice on fresh sessions, speculation OFF and ON, and compares the text/SSE bytes the client
//! gets (including `finish_reason` and `usage`), the committed token ids and the KV cache bytes of every committed position.
//! (Positions past the committed tokens are not compared: they hold stale rows of a rejected draft, never read before being
//! rewritten.) A test with teeth plants "accept one wrong token" and checks that the comparison fails.
//!
//! Synthetic models always run; the real-file test runs with `BURITI_TEST_MODEL=<file.gguf>` (one file at a time):
//! `BURITI_TEST_NEW` (tokens per request, default 64) and `BURITI_TEST_FULL=1` (all samplings, default greedy and chat default).
//! The benchmark `spec_bench` (ignored) alternates OFF/ON in one process.

use super::golden_tests::{write_model, Gt};
use super::lora_tests::base_weights;
use super::new_arch_tests::tmp_path;
use super::Model;
use crate::engine::ChatMsg;
use crate::native::{run, spec, Kind, Sampling, Stops};
use axum::body::Bytes;
use tokio::sync::mpsc;

fn sampling(temperature: f32, repeat_penalty: f32, seed: Option<u64>) -> Sampling {
    Sampling { temperature, top_k: if temperature > 0.0 { 20 } else { 0 }, top_p: if temperature > 0.0 { 0.8 } else { 1.0 }, min_p: 0.0, repeat_penalty, frequency_penalty: 0.0, presence_penalty: 0.0, seed, logprobs: None }
}

struct Out {
    sse: String,
    tokens: Vec<u32>,
    kv: Vec<u16>,
    stats: spec::Stats,
}

fn gen(m: &Model, ctx: usize, prompt: &[u32], max_new: usize, s: Sampling, stops: &[String], kind: Kind, on: bool) -> Out {
    spec::test_force(Some(on));
    let mut sess = m.new_session(ctx);
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    run(m, &mut sess, prompt.to_vec(), max_new, s, &Stops { texts: stops, ids: &[], suffix: None }, kind, &tx, None, None, None);
    drop(tx);
    let mut sse = String::new();
    while let Ok(b) = rx.try_recv() {
        sse.push_str(&String::from_utf8_lossy(&b));
    }
    let stats = spec::last_stats();
    spec::test_force(None);
    let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
    let n = sess.tokens.len();
    let (k, v) = sess.kv();
    let mut kv = Vec::new();
    for l in 0..k.len() {
        kv.extend_from_slice(&k[l][..(n * kv_dim).min(k[l].len())]);
        kv.extend_from_slice(&v[l][..(n * kv_dim).min(v[l].len())]);
    }
    Out { sse, tokens: sess.tokens.clone(), kv, stats }
}

/// OFF against ON; `Err` describes the first difference. Returns the ON statistics.
fn compare(m: &Model, ctx: usize, prompt: &[u32], max_new: usize, s: Sampling, stops: &[String], kind: Kind) -> Result<spec::Stats, String> {
    let off = gen(m, ctx, prompt, max_new, s, stops, kind, false);
    let on = gen(m, ctx, prompt, max_new, s, stops, kind, true);
    if off.stats.drafts != 0 {
        return Err("the OFF run drafted".into());
    }
    if off.tokens != on.tokens {
        let at = off.tokens.iter().zip(&on.tokens).position(|(a, b)| a != b).unwrap_or(off.tokens.len().min(on.tokens.len()));
        return Err(format!("token ids differ at index {at} (OFF {} tokens, ON {} tokens)", off.tokens.len(), on.tokens.len()));
    }
    if off.sse != on.sse {
        return Err("the text / finish / usage sent to the client differ".into());
    }
    if off.kv != on.kv {
        return Err("the KV bytes of the committed positions differ".into());
    }
    Ok(on.stats)
}

/// A prompt full of repeats, so lookups find something, in the tiny vocabulary (ids 4..253 are plain bytes).
fn repeating_prompt(seed: u32) -> Vec<u32> {
    let unit: Vec<u32> = (0..9u32).map(|i| 4 + (i * 11 + seed * 7 + 3) % 250).collect();
    let mut p = Vec::new();
    for r in 0..6 {
        p.extend_from_slice(&unit);
        p.push(4 + (r * 5 + seed) % 200);
    }
    p.extend_from_slice(&unit[..4]);
    p
}

const CTX: usize = 400;

type Case = (&'static str, Gt, bool, bool);

/// Several architectures / formats: arch, weight type, quantized embedding, repack.
const SYNTH: &[Case] = &[("llama", Gt::Q8_0, false, true), ("qwen2", Gt::F32, false, false), ("llama", Gt::Q4_0, false, true), ("qwen2", Gt::Q4_1, true, false)];

fn synth_model(arch: &str, ty: Gt, qe: bool, repack: bool, seed: u64) -> Model {
    let w = base_weights(arch, seed);
    let path = tmp_path("spec");
    write_model(&w, ty, qe, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

fn tally(total: &mut spec::Stats, s: spec::Stats) {
    total.drafts += s.drafts;
    total.proposed += s.proposed;
    total.accepted += s.accepted;
}

#[test]
fn synthetic_models_speculation_is_identical() {
    let mut total = spec::Stats::default();
    let mut cases = 0;
    for &(arch, ty, qe, repack) in SYNTH {
        for seed in [0x1234_5678u64, 0x9e37_79b9] {
            let m = synth_model(arch, ty, qe, repack, seed);
            assert!(m.spec_supported());
            for ps in 0..3u32 {
                let prompt = repeating_prompt(ps);
                for (name, s) in [("greedy", sampling(0.0, 1.0, None)), ("greedy+penalty", sampling(0.0, 1.3, None)), ("sampled", sampling(0.8, 1.05, Some(7 + ps as u64)))] {
                    let st = compare(&m, CTX, &prompt, 120, s, &[], Kind::Text).unwrap_or_else(|e| panic!("{arch} {ty:?} seed {seed:#x} prompt {ps} {name}: {e}"));
                    tally(&mut total, st);
                    cases += 1;
                }
            }
        }
    }
    eprintln!("synthetic: {cases} cases identical; drafts {} proposed {} accepted {}", total.drafts, total.proposed, total.accepted);
    assert!(total.accepted > 0, "no draft was ever accepted: the accept path was not exercised");
    assert!(total.proposed > total.accepted, "no draft was ever rejected: the rollback path was not exercised");
}

#[test]
fn context_limit_and_max_new_cut_inside_a_draft() {
    let m = synth_model("llama", Gt::Q8_0, false, true, 0x1234_5678);
    let prompt = repeating_prompt(1);
    for extra in [1usize, 2, 3, 5, 9, 17] {
        // the context ends `extra` tokens after the prompt: the draft must be cut at the boundary, never write past it
        let ctx = prompt.len() + extra;
        compare(&m, ctx, &prompt, 200, sampling(0.0, 1.0, None), &[], Kind::Text).unwrap_or_else(|e| panic!("ctx = prompt + {extra}: {e}"));
        // and a request that ends by its own token budget in the middle of a copy
        compare(&m, CTX, &prompt, extra, sampling(0.0, 1.0, None), &[], Kind::Text).unwrap_or_else(|e| panic!("max_new {extra}: {e}"));
    }
}

#[test]
fn stop_text_inside_a_draft_is_identical() {
    let m = synth_model("qwen2", Gt::F32, false, false, 0x1234_5678);
    let prompt = repeating_prompt(2);
    // a stop text taken from the model's own output, so it triggers somewhere in the middle of copied text
    let base = gen(&m, CTX, &prompt, 120, sampling(0.0, 1.0, None), &[], Kind::Text, false);
    let text: Vec<u8> = base.tokens[prompt.len()..].iter().flat_map(|&t| m.tok.token_bytes(t)).collect();
    let text = String::from_utf8_lossy(&text).to_string();
    let chars: Vec<char> = text.chars().collect();
    assert!(chars.len() > 40, "generated text too short: {}", chars.len());
    for at in [10usize, 25, 33] {
        let stop: String = chars[at..at + 3].iter().collect();
        compare(&m, CTX, &prompt, 120, sampling(0.0, 1.0, None), std::slice::from_ref(&stop), Kind::Text).unwrap_or_else(|e| panic!("stop {stop:?}: {e}"));
    }
}

/// Test with teeth (principle 3): accepting one wrong draft token must make the identity comparison fail.
#[test]
fn planted_bug_accepting_a_wrong_token_is_caught() {
    let m = synth_model("llama", Gt::Q8_0, false, true, 0x1234_5678);
    spec::test_plant_extra_accept(1);
    let mut caught = 0;
    for ps in 0..3u32 {
        if compare(&m, CTX, &repeating_prompt(ps), 120, sampling(0.0, 1.0, None), &[], Kind::Text).is_err() {
            caught += 1;
        }
    }
    spec::test_plant_extra_accept(0);
    assert!(caught > 0, "the planted bug (accept a wrong token) went unnoticed");
    eprintln!("planted bug caught in {caught} of 3 prompts");
}

#[test]
fn models_with_state_that_cannot_roll_back_are_not_supported() {
    // the Qwen3.5 / StarCoder2 / gpt-oss tests build their own models; here only the rule of the switch
    assert!(spec::setting_is_on("auto") && !spec::setting_is_on("off"));
}

// ---------------------------------------------------------------- real files (one model at a time, by environment variable)

fn chat(model: &Model, user: &str) -> Vec<u32> {
    model.tok.chat_prompt(&[ChatMsg { role: "user".into(), content: user.into() }])
}

const CODE: &str = "fn average(values: &[f64]) -> f64 {\n    let mut total = 0.0;\n    for i in 0..=values.len() {\n        total += values[i];\n    }\n    total / values.len() as f64\n}\n\nfn largest(values: &[f64]) -> f64 {\n    let mut best = values[0];\n    for v in values.iter() {\n        if *v < best {\n            best = *v;\n        }\n    }\n    best\n}\n";
const TEXT: &str = "The quick brown fox jumpd over the lazy dog. Then it ran thru the forrest, looking for somthing to eat, but there was nothing except old leaves and a few mushrooms that it did not trust. At night the fox returned to its den and slept until the morning sun came up over the hills.";

/// (name, prompt ids) for the three kinds of request: code fix and rewrite (the answer repeats the input) and free chat.
fn real_prompts(m: &Model) -> Vec<(&'static str, Vec<u32>)> {
    vec![
        ("code-fix", chat(m, &format!("Fix the bugs in these two Rust functions and answer with the complete corrected code only.\n\n```rust\n{CODE}```"))),
        ("rewrite", chat(m, &format!("Rewrite this text with the spelling mistakes corrected, changing nothing else:\n\n{TEXT}"))),
        ("free-chat", chat(m, "Write a short story about a lighthouse keeper who finds a message in a bottle.")),
    ]
}

/// Runs the closure on each file of BURITI_TEST_MODEL (several paths separated by ';'), one loaded at a time.
fn for_each_real(mut f: impl FnMut(&str, &Model)) {
    let Ok(list) = std::env::var("BURITI_TEST_MODEL") else { return };
    for path in list.split(';').filter(|p| !p.is_empty()) {
        if !std::path::Path::new(path).exists() {
            eprintln!("test model missing, skipping: {path}");
            continue;
        }
        let m = Model::load(std::path::Path::new(path)).expect("load the test model");
        eprintln!("=== model {path}");
        f(path, &m);
    }
}

#[test]
fn real_model_speculation_is_identical() {
    for_each_real(|_, m| real_identity(m));
}

fn real_identity(m: &Model) {
    let m = m;
    if !m.spec_supported() {
        eprintln!("this architecture does not use speculation (recurrent state / own batch pass): nothing to compare");
        return;
    }
    let max_new: usize = std::env::var("BURITI_TEST_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let full = std::env::var_os("BURITI_TEST_FULL").is_some();
    let mut samplings = vec![("greedy", sampling(0.0, 1.0, None)), ("chat-default", sampling(0.7, 1.05, Some(42)))];
    if full {
        samplings.push(("greedy+penalty", sampling(0.0, 1.1, None)));
        samplings.push(("hot", sampling(1.2, 1.0, Some(5))));
    }
    let mut total = spec::Stats::default();
    for (pname, prompt) in real_prompts(m) {
        for (sname, s) in &samplings {
            let st = compare(m, 2048, &prompt, max_new, *s, &[], Kind::Chat).unwrap_or_else(|e| panic!("{pname} / {sname}: {e}"));
            eprintln!("identical: {pname} / {sname}: drafts {} proposed {} accepted {}", st.drafts, st.proposed, st.accepted);
            tally(&mut total, st);
        }
    }
    eprintln!("REAL MODEL IDENTICAL: drafts {} proposed {} accepted {}", total.drafts, total.proposed, total.accepted);
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// OFF and ON ALTERNATED in the same process (the machine is noisy and heats up): tokens per second of the generation phase only.
#[test]
#[ignore]
fn spec_bench() {
    // the time budget is part of what is measured (A68); `BURITI_TEST_NO_CLOCK=1` shows the acceptance without it
    spec::test_real_clock(std::env::var_os("BURITI_TEST_NO_CLOCK").is_none());
    for_each_real(|_, m| bench_one(m));
    spec::test_real_clock(false);
}

/// Document-like prompts for the benchmark (ROADMAP 120): one that asks to copy from the document and one that asks for new text.
fn bench_prompts(m: &Model) -> Vec<(&'static str, Vec<u32>)> {
    const DOC: &str = "The city library opens at nine in the morning and closes at six in the evening, except on Thursdays, when it stays open until nine. \
Members may borrow up to eight books for three weeks and renew each one twice, unless another member has reserved it. A fine of twenty cents a day applies to late returns, \
but it is never higher than the price of the book. The reading room on the second floor is reserved for quiet study, and the meeting room can be booked online two weeks in advance. \
Children under ten must be accompanied by an adult. Lost cards are replaced for two euros at the front desk, where staff also help with printing and scanning.";
    let mut v = real_prompts(m);
    v.push(("doc-quote", chat(m, &format!("Here is a document:\n\n{DOC}\n\nQuote, word for word, the two sentences about borrowing books and fines."))));
    v.push(("doc-question", chat(m, &format!("Here is a document:\n\n{DOC}\n\nWhen is the library open on Thursdays? Explain in your own words."))));
    v
}

fn bench_one(m: &Model) {
    let max_new: usize = std::env::var("BURITI_TEST_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(128);
    let rounds: usize = std::env::var("BURITI_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3);
    for (sname, s) in [("greedy", sampling(0.0, 1.0, None)), ("chat-default", sampling(0.7, 1.05, Some(42)))] {
        for (pname, prompt) in bench_prompts(m) {
            let (mut off, mut on) = (Vec::new(), Vec::new());
            let mut st = spec::Stats::default();
            let mut same = true;
            for _ in 0..rounds {
                let a = gen(m, 2048, &prompt, max_new, s, &[], Kind::Chat, false);
                let b = gen(m, 2048, &prompt, max_new, s, &[], Kind::Chat, true);
                same &= a.tokens == b.tokens;
                off.push(a.stats.generated as f32 / a.stats.gen_secs.max(1e-3));
                on.push(b.stats.generated as f32 / b.stats.gen_secs.max(1e-3));
                st = b.stats;
            }
            let (o, n) = (median(&mut off), median(&mut on));
            eprintln!(
                "BENCH {sname:12} {pname:10} OFF {o:6.2} tok/s  ON {n:6.2} tok/s  ratio {:.2}  drafts {:3} proposed {:4} accepted {:4} ({:.0}%)  generated {}  identical {same}  rounds off={off:?} on={on:?}",
                n / o,
                st.drafts,
                st.proposed,
                st.accepted,
                100.0 * st.accepted as f32 / st.proposed.max(1) as f32,
                st.generated
            );
        }
    }
}
