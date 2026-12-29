//! The text a grammar forces as a draft (A70, ROADMAP 133): the answer must be IDENTICAL with and without it. The rules of the text itself are tested in
//! `grammar_forced.rs` and the cut into tokens in `forced_draft.rs`; here whole requests run on synthetic models with random weights, which break
//! every guess that can be broken. The ignored test counts and times it on a real file.

use super::golden_tests::{write_model, Gt};
use super::lora_tests::base_weights;
use super::new_arch_tests::tmp_path;
use super::{Model, Session};
use crate::engine::ChatMsg;
use crate::grammar::{Constraint, Grammar, TokenTrie};
use crate::native::forced_draft::{self, Mode};
use crate::native::{norm_cached, run, spec, Kind, Sampling, Stops};
use axum::body::Bytes;
use serde_json::{json, Value};
use std::sync::Arc;
use tokio::sync::mpsc;

fn sampling(temperature: f32, repeat_penalty: f32, seed: Option<u64>) -> Sampling {
    Sampling { temperature, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty, frequency_penalty: 0.0, presence_penalty: 0.0, seed, logprobs: None }
}

/// The trie the engine builds (`Loaded::trie`): the text tokens and the marks of the tool calls.
fn trie_of(m: &Model) -> Arc<TokenTrie> {
    let tag = |id: u32| Some(m.tok.token_bytes(id)).filter(|b| b == b"<tool_call>" || b == b"</tool_call>" || crate::tools::forced_more::is_marker(b));
    Arc::new(TokenTrie::build(m.tok.vocab_size(), |id| m.tok.text_token_bytes(id).or_else(|| tag(id))))
}

struct Asked<'a> {
    prompt: &'a [u32],
    max_new: usize,
    s: Sampling,
    kind: Kind,
}

/// One request; `lookup` = the setting `speculative`. Returns what the client got.
fn ask(m: &Model, sess: &mut Session, a: &Asked<'_>, grammar: Option<(&Arc<Grammar>, &Arc<TokenTrie>)>, lookup: bool, mode: Mode) -> String {
    let constraint = grammar.map(|(g, t)| Constraint::new(g.clone(), t.clone(), m.tok.eos.clone()).expect("constraint"));
    spec::test_force(Some(lookup));
    forced_draft::test_mode(Some(mode));
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    run(m, sess, a.prompt.to_vec(), a.max_new, a.s, &Stops { texts: &[], ids: &[], suffix: None }, a.kind, &tx, None, None, constraint);
    forced_draft::test_mode(None);
    spec::test_force(None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    norm_cached(out)
}

/// The session `on` holds the tokens of `off`, less the last one when the finished grammar ended the answer early; its KV rows are the same.
/// Returns whether it ended early.
fn same_state(off: &Session, on: &Session) -> Result<bool, String> {
    let n = on.tokens.len();
    let short = off.tokens.len().wrapping_sub(n);
    if short > 1 || off.tokens[..n] != on.tokens[..] {
        return Err(format!("the tokens differ ({} without, {n} with)", off.tokens.len()));
    }
    let ((ka, va), (kb, vb)) = (off.kv(), on.kv());
    let full = ka.iter().map(Vec::len).max().unwrap_or(0);
    for l in 0..ka.len() {
        if full == 0 || ka[l].len() < full {
            continue;
        }
        let rows = full / off.ctx() * n;
        if ka[l][..rows] != kb[l][..rows] || va[l][..rows] != vb[l][..rows] {
            return Err(format!("the KV of layer {l} differs"));
        }
    }
    Ok(short == 1)
}

/// `the_theme` and `other` can be cut in several ways when the vocabulary has "th" and "the"; the white space is free everywhere.
fn grammars() -> Vec<(&'static str, Arc<Grammar>)> {
    let args = json!({"type": "object", "properties": {"the_theme": {"enum": ["the red", "the blue"]}, "other": {"type": "boolean"}}, "required": ["the_theme", "other"]});
    let list = json!({"type": "object", "properties": {"first_name": {"enum": ["red", "green"]}, "items": {"type": "array", "items": {"type": "boolean"}, "minItems": 1, "maxItems": 3}, "last": {"const": "done"}}, "required": ["first_name", "items", "last"]});
    let free = json!({"type": "object", "properties": {"text": {"type": "string"}, "number": {"type": "integer"}}, "required": ["text", "number"]});
    let shape = crate::jsonschema::CallShape { before: "CALL\n{\"name\": ", middle: ", \"arguments\": ", after: "}\nEND", separator: "\n", max_calls: 1 };
    let calls: [(&str, &Value); 2] = [("set_the_theme", &args), ("set_other", &args)];
    let of = |v: &Value| Arc::new(crate::jsonschema::grammar_for_schema(v).unwrap());
    vec![("call", Arc::new(crate::jsonschema::grammar_for_calls(&calls, &shape).unwrap())), ("list", of(&list)), ("free text", of(&free))]
}

#[derive(Default, Debug)]
pub(crate) struct Seen {
    proposed: usize,
    accepted: usize,
    ended_early: usize,
}

fn prompts() -> [Vec<u32>; 2] {
    [12u32, 25].map(|n| (0..n).map(|i| (i * 37 + n * 53 + 5) % 250 + 1).collect())
}

/// Every grammar, sampling and mode against the answer without it, then a second request in both sessions. Returns the counts of (Strict, On).
pub(crate) fn identical(m: &Model, name: &str, ctx: usize, max_new: usize) -> Result<[Seen; 2], String> {
    assert!(m.spec_supported(), "{name}");
    let trie = trie_of(m);
    let mut seen = [Seen::default(), Seen::default()];
    for (gname, g) in grammars() {
        for (pi, prompt) in prompts().iter().enumerate() {
            for s in [sampling(0.0, 1.0, None), sampling(0.9, 1.1, Some(5 + pi as u64))] {
                let a = Asked { prompt, max_new, s, kind: Kind::Text };
                let mut off = m.new_session(ctx);
                let want = ask(m, &mut off, &a, Some((&g, &trie)), false, Mode::Off);
                let mut next = off.tokens.clone();
                next.extend_from_slice(&prompt[..5]);
                let b = Asked { prompt: &next, max_new: 4, s: sampling(0.0, 1.0, None), kind: Kind::Text };
                let mut after = None;
                for (i, mode) in [Mode::Strict, Mode::On].into_iter().enumerate() {
                    let what = format!("{name}, {gname}, prompt {pi}, temperature {}, {mode:?}", s.temperature);
                    let mut on = m.new_session(ctx);
                    let got = ask(m, &mut on, &a, Some((&g, &trie)), true, mode);
                    let st = forced_draft::last_stats();
                    seen[i].proposed += st.proposed;
                    seen[i].accepted += st.accepted;
                    if got != want {
                        return Err(format!("{what}: the text sent differs\nwithout {want}\nwith    {got}"));
                    }
                    let early = same_state(&off, &on).map_err(|e| format!("{what}: {e}"))?;
                    seen[i].ended_early += usize::from(early);
                    if next.len() + 6 < ctx {
                        let want = after.get_or_insert_with(|| ask(m, &mut off, &b, None, false, Mode::Off)).clone();
                        if ask(m, &mut on, &b, None, false, Mode::Off) != want {
                            return Err(format!("{what}: the next request differs"));
                        }
                        // the comparison of the second mode needs the state after the first request
                        off = m.new_session(ctx);
                        let _ = ask(m, &mut off, &a, Some((&g, &trie)), false, Mode::Off);
                    }
                }
            }
        }
    }
    eprintln!("{name}: strict {:?}, with guesses {:?}", seen[0], seen[1]);
    Ok(seen)
}

const SYNTH: &[(&str, Gt, bool)] = &[("llama", Gt::Q8_0, true), ("qwen2", Gt::F32, false), ("llama", Gt::Q4_0, true)];

fn synth(arch: &str, ty: Gt, repack: bool, seed: u64) -> Model {
    let path = tmp_path("a70-forced");
    write_model(&base_weights(arch, seed), ty, false, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

#[test]
fn a70_forced_text_keeps_the_answer_identical() {
    let mut sum = [Seen::default(), Seen::default()];
    for (i, &(arch, ty, repack)) in SYNTH.iter().enumerate() {
        let m = synth(arch, ty, repack, 0x1234_5678 + i as u64);
        let seen = identical(&m, arch, 480, 300).unwrap_or_else(|e| panic!("{e}"));
        for (a, b) in sum.iter_mut().zip(seen) {
            a.proposed += b.proposed;
            a.accepted += b.accepted;
            a.ended_early += b.ended_early;
        }
    }
    let [strict, on] = sum;
    // this vocabulary has one token per byte: what is really forced can be written in one way only
    assert!(strict.accepted > 100 && strict.accepted == strict.proposed, "{strict:?}");
    assert!(on.accepted > 100 && on.accepted < on.proposed, "random weights must break some guess and follow others: {on:?}");
    assert!(on.ended_early > 0, "a finished call ends without one more pass: {on:?}");
}

/// The limit of tokens or of the context may fall anywhere: inside a draft, or right at the token that completes the grammar.
#[test]
fn a70_forced_limits_cut_at_the_same_place() {
    let m = synth("llama", Gt::Q8_0, true, 0x1234_5678);
    let trie = trie_of(&m);
    let (_, g) = grammars().remove(0);
    let [prompt, _] = prompts();
    let one = |max_new: usize, ctx: usize, on: bool| {
        let a = Asked { prompt: &prompt, max_new, s: sampling(0.0, 1.0, None), kind: Kind::Text };
        let mut sess = m.new_session(ctx);
        let text = ask(&m, &mut sess, &a, Some((&g, &trie)), on, if on { Mode::On } else { Mode::Off });
        (text, sess)
    };
    let (whole, sess) = one(450, 480, false);
    let n = sess.tokens.len() - prompt.len();
    assert!(whole.contains("\"stop\"") && n < 450, "the call must end by itself: {n} tokens");
    for max_new in (1..n).step_by(5).chain([n - 1, n, n + 1]) {
        let ((want, off), (got, on)) = (one(max_new, 480, false), one(max_new, 480, true));
        assert_eq!(got, want, "max_new {max_new} of {n}");
        same_state(&off, &on).unwrap_or_else(|e| panic!("max_new {max_new}: {e}"));
        let ctx = prompt.len() + max_new;
        let ((want, off), (got, on)) = (one(450, ctx, false), one(450, ctx, true));
        assert_eq!(got, want, "a context of {ctx}, the call has {n} tokens");
        same_state(&off, &on).unwrap_or_else(|e| panic!("context {ctx}: {e}"));
    }
}

/// Test with teeth: a wrong guess taken as right must be noticed by `identical`.
#[test]
fn a70_forced_accepting_a_wrong_guess_is_caught() {
    let m = synth("llama", Gt::Q8_0, true, 0x1234_5678);
    spec::test_plant_extra_accept(1);
    let r = identical(&m, "planted", 480, 300);
    spec::test_plant_extra_accept(0);
    assert!(r.is_err(), "the planted bug went unnoticed");
}

#[test]
fn a70_forced_governor_and_report() {
    let mut g = spec::Governor::for_forced();
    assert!(g.want_draft() && g.max_draft() == spec::FORCED_DRAFT, "long from the start");
    g.outcome(12, 0);
    assert_eq!(g.max_draft(), spec::MAX_DRAFT, "short after a miss");
    assert!(!g.want_draft() && g.want_draft());
    g.outcome(8, 5);
    assert_eq!(g.max_draft(), spec::FORCED_DRAFT);
    let mut l = spec::Governor::default();
    let base = |l: &spec::Governor| spec::report(l, &spec::Governor::for_head(), &spec::Governor::for_draft_model(), false, true, 1.0, 9);
    let r = spec::with_forced(base(&l), &g);
    assert_eq!((r.source, r.drafts, r.proposed, r.accepted), ("grammar", 2, 20, 5));
    l.outcome(4, 2);
    let r = spec::with_forced(base(&l), &g);
    assert_eq!((r.source, r.drafts, r.proposed, r.accepted), ("mixed", 3, 24, 7));
    assert_eq!(spec::with_forced(base(&l), &spec::Governor::for_forced()).source, "lookup");
}

// ---------------------------------------------------------------- a real file

const TOOLS: &str = r#"{"messages":[{"role":"user","content":"What will the weather be in Paris for the next 3 days, in celsius?"}],"tools":[{"type":"function","function":{"name":"get_weather_forecast","description":"Weather forecast of a city","parameters":{"type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"},"unit":{"enum":["celsius","fahrenheit"]}},"required":["city","days","unit"]}}}],"tool_choice":"required"}"#;

/// (name, prompt, grammar): three schemas of growing structure and, when the format of the model has one, a forced tool call.
fn real_cases(m: &Model) -> Vec<(&'static str, Vec<u32>, Arc<Grammar>)> {
    let chat = |text: &str| m.tok.chat_prompt_think(&[ChatMsg { role: "user".into(), content: text.into() }], None, false);
    let of = |v: Value| Arc::new(crate::jsonschema::grammar_for_schema(&v).unwrap());
    let mut out = vec![
        (
            "person",
            chat("Describe a person called Ana who is 31 years old, lives in Recife and works as a nurse, as JSON."),
            of(json!({"type": "object", "properties": {"full_name": {"type": "string"}, "age": {"type": "integer"}, "city": {"type": "string"}, "occupation": {"type": "string"}}, "required": ["full_name", "age", "city", "occupation"]})),
        ),
        (
            "order",
            chat("Order 1532: Pedro Lima bought 2 notebooks at 4.50 and 1 blue pen at 1.20, to be delivered to Porto. Write the order as JSON."),
            of(json!({"type": "object", "properties": {
                "order_number": {"type": "integer"},
                "customer": {"type": "object", "properties": {"name": {"type": "string"}, "delivery_city": {"type": "string"}}, "required": ["name", "delivery_city"]},
                "items": {"type": "array", "items": {"type": "object", "properties": {"description": {"type": "string"}, "quantity": {"type": "integer"}, "unit_price": {"type": "number"}}, "required": ["description", "quantity", "unit_price"]}, "minItems": 2, "maxItems": 2}
            }, "required": ["order_number", "customer", "items"]})),
        ),
        (
            "classify",
            chat("Classify this message as JSON: 'The delivery was two weeks late and nobody answered my e-mails.'"),
            of(json!({"type": "object", "properties": {"sentiment": {"enum": ["positive", "neutral", "negative"]}, "needs_an_answer": {"type": "boolean"}, "department": {"enum": ["sales", "support", "delivery"]}, "urgency_from_1_to_5": {"type": "integer"}}, "required": ["sentiment", "needs_an_answer", "department", "urgency_from_1_to_5"]})),
        ),
    ];
    let body: Value = serde_json::from_str(TOOLS).unwrap();
    let call = crate::tools::plan(&body, TOOLS.as_bytes(), &m.tok.tool_support()).and_then(|p| {
        let g = crate::forced::grammar(&body, &p.fmt, &p.offered, &crate::tools::ToolChoice::Required)?;
        Ok((m.tok.chat_prompt_think(&p.messages, None, false), g))
    });
    match call {
        Ok((prompt, Some(g))) => out.push(("tool call", prompt, g)),
        Ok(_) => eprintln!("tool call: no grammar"),
        Err(e) => eprintln!("tool call skipped: {e}"),
    }
    out
}

fn median(v: &mut [f32]) -> f32 {
    v.sort_by(|a, b| a.total_cmp(b));
    v[v.len() / 2]
}

/// How much of real answers is forced, and the time with and without it. `off` is the engine as it was: the prompt lookup alone.
/// `BURITI_TEST_MODEL=<file.gguf> <testexe> a70_forced_real --ignored --nocapture --test-threads=1`; `BURITI_TEST_ROUNDS` (default 3).
#[test]
#[ignore = "needs a real model (BURITI_TEST_MODEL)"]
fn a70_forced_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let rounds: usize = std::env::var("BURITI_TEST_ROUNDS").ok().and_then(|v| v.parse().ok()).unwrap_or(3).max(1);
    let m = Model::load(std::path::Path::new(&path)).expect("load the test model");
    assert!(m.spec_supported(), "this architecture verifies no drafts");
    let trie = trie_of(&m);
    spec::test_real_clock(true);
    let mut total = [0.0f32; 3];
    let mut tokens = 0usize;
    let mut row_ms = 0.0f32;
    for (name, prompt, g) in real_cases(&m) {
        let a = Asked { prompt: &prompt, max_new: 160, s: sampling(0.0, 1.0, None), kind: Kind::Chat };
        // one session for everything: only the first request reads the prompt, and the masks of this grammar are already kept when the clock counts
        let mut sess = m.new_session(prompt.len() + 200);
        let want = ask(&m, &mut sess, &a, Some((&g, &trie)), false, Mode::Off);
        let answer = m.tok.render_all(&sess.tokens[prompt.len()..]);
        let mut secs: [Vec<f32>; 3] = Default::default();
        let mut line = String::new();
        let mut n = 0;
        for round in 0..rounds {
            for (i, mode) in [Mode::Off, Mode::Strict, Mode::On].into_iter().enumerate() {
                let got = ask(&m, &mut sess, &a, Some((&g, &trie)), true, mode);
                assert_eq!(got, want, "{name}, {mode:?}: the answer differs");
                let (st, look) = (forced_draft::last_stats(), spec::last_stats());
                secs[i].push(st.gen_secs);
                n = st.generated;
                if round == 0 {
                    line.push_str(&format!(" | {mode:?}: forced {}/{} in {} drafts, lookup {}/{}", st.accepted, st.proposed, st.drafts, look.accepted, look.proposed));
                }
            }
        }
        // what taking the forced tokens blindly would save on top: the output matrix of each accepted row
        let row = vec![0.1f32; m.cfg.n_embd];
        let t = std::time::Instant::now();
        (0..8).for_each(|_| m.logits_from_hidden(&mut sess, &row));
        row_ms = t.elapsed().as_secs_f32() * 1000.0 / 8.0;
        let med = [median(&mut secs[0]), median(&mut secs[1]), median(&mut secs[2])];
        println!("FORCED {name:9} {n:3} tokens{line}");
        println!("FORCED {name:9} seconds off {:.2} strict {:.2} on {:.2}; on/off {:.2}; rounds {secs:?}; identical", med[0], med[1], med[2], med[2] / med[0]);
        println!("FORCED {name:9} answer {answer:?}");
        for (t, m) in total.iter_mut().zip(med) {
            *t += m;
        }
        tokens += n;
    }
    spec::test_real_clock(false);
    println!("FORCED TOTAL {tokens} tokens, seconds off {:.2} strict {:.2} on {:.2} (on/off {:.2}); one row of the output matrix {row_ms:.2} ms", total[0], total[1], total[2], total[2] / total[0]);
}
