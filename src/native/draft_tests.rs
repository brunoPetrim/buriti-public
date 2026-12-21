//! Speculative decoding with a draft MODEL (`draft.rs`): the output must be IDENTICAL to normal decoding, whatever the draft says.
//!
//! Synthetic models always run (no files): the target and a draft of the same architecture and vocabulary, once with the SAME
//! weights (a perfect draft: almost every proposal is accepted) and once with other weights (a bad draft: almost every proposal is
//! rejected). Both must give the same bytes, token ids and KV rows of the committed positions as plain decoding; the planted
//! bugs (accept a wrong token; a stale KV row; a shifted proposal) must be caught.
//!
//! The real-file test is `#[ignore]`: `draft_identity_real` (see its doc comment).

use super::model::golden_tests::{write_model, Gt};
use super::model::lora_tests::base_weights;
use super::model::gpu_moe_kit::tmp_path;
use super::{draft, spec};
use super::{Kind, Model, Sampling, Stops};
use crate::engine::ChatMsg;
use axum::body::Bytes;
use std::sync::Arc;
use tokio::sync::mpsc;

const CTX: usize = 400;

fn sampling(temperature: f32, repeat_penalty: f32, seed: Option<u64>) -> Sampling {
    Sampling { temperature, top_k: if temperature > 0.0 { 20 } else { 0 }, top_p: if temperature > 0.0 { 0.8 } else { 1.0 }, min_p: 0.0, repeat_penalty, frequency_penalty: 0.0, presence_penalty: 0.0, seed, logprobs: None }
}

fn synth(arch: &str, ty: Gt, repack: bool, seed: u64) -> Model {
    let w = base_weights(arch, seed);
    let path = tmp_path("draft");
    write_model(&w, ty, false, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

/// A prompt in the tiny vocabulary (ids 4..253 are plain bytes).
fn prompt_of(seed: u32, n: u32) -> Vec<u32> {
    (0..n).map(|i| 4 + (i * 7 + seed * 13 + (i * i) % 11) % 250).collect()
}

/// The draft model of `target_arch` with its own weights `seed`.
fn draft_of(target: &Model, arch: &str, ty: Gt, repack: bool, seed: u64) -> Arc<draft::DraftModel> {
    Arc::new(draft::DraftModel::new(synth(arch, ty, repack, seed), target, CTX).expect("a synthetic draft of the same vocabulary"))
}

struct Out {
    sse: String,
    tokens: Vec<u32>,
    kv: Vec<u16>,
    lookup: spec::Stats,
    model: spec::Stats,
}

/// One request on a fresh session. `d = Some(..)` with `spec_on` = the draft model is offered to `run`.
#[allow(clippy::too_many_arguments)]
fn gen(m: &Model, d: Option<&Arc<draft::DraftModel>>, spec_on: bool, ctx: usize, prompt: &[u32], max_new: usize, s: Sampling, kind: Kind) -> Out {
    spec::test_force(Some(spec_on));
    let scope = draft::enter(d.cloned());
    let mut sess = m.new_session(ctx);
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    super::run(m, &mut sess, prompt.to_vec(), max_new, s, &Stops { texts: &[], ids: &[], suffix: None }, kind, &tx, None, None, None);
    drop(tx);
    drop(scope);
    let mut sse = String::new();
    while let Ok(b) = rx.try_recv() {
        sse.push_str(&String::from_utf8_lossy(&b));
    }
    let (lookup, model) = (spec::last_stats(), spec::last_draft_stats());
    spec::test_force(None);
    let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
    let n = sess.tokens.len();
    let (k, v) = sess.kv();
    let mut kv = Vec::new();
    for l in 0..k.len() {
        kv.extend_from_slice(&k[l][..(n * kv_dim).min(k[l].len())]);
        kv.extend_from_slice(&v[l][..(n * kv_dim).min(v[l].len())]);
    }
    Out { sse, tokens: sess.tokens.clone(), kv, lookup, model }
}

/// Plain decoding (no speculation, no draft model) against speculation WITH the draft model; `Err` names the first difference.
fn compare(m: &Model, d: &Arc<draft::DraftModel>, ctx: usize, prompt: &[u32], max_new: usize, s: Sampling, kind: Kind) -> Result<Out, String> {
    let plain = gen(m, None, false, ctx, prompt, max_new, s, kind);
    let with = gen(m, Some(d), true, ctx, prompt, max_new, s, kind);
    if plain.model.drafts != 0 || plain.lookup.drafts != 0 {
        return Err("the plain run drafted".into());
    }
    if plain.tokens != with.tokens {
        let at = plain.tokens.iter().zip(&with.tokens).position(|(a, b)| a != b).unwrap_or(plain.tokens.len().min(with.tokens.len()));
        return Err(format!("token ids differ at index {at} (plain {} tokens, with draft model {} tokens)", plain.tokens.len(), with.tokens.len()));
    }
    if plain.sse != with.sse {
        return Err("the text / finish / usage sent to the client differ".into());
    }
    if plain.kv != with.kv {
        return Err("the KV bytes of the committed positions differ".into());
    }
    Ok(with)
}

fn totals(outs: &[Out]) -> (usize, usize, usize) {
    (outs.iter().map(|o| o.model.drafts).sum(), outs.iter().map(|o| o.model.proposed).sum(), outs.iter().map(|o| o.model.accepted).sum())
}

const SEED: u64 = 0x1234_5678;
const OTHER: u64 = 0x9e37_79b9;

/// (arch, weight type, repack) of the synthetic targets.
const SYNTH: &[(&str, Gt, bool)] = &[("llama", Gt::Q8_0, true), ("qwen2", Gt::F32, false), ("llama", Gt::Q4_0, true)];

#[test]
fn draft_model_output_is_identical_synthetic() {
    let (mut perfect, mut bad) = (Vec::new(), Vec::new());
    let mut cases = 0;
    for &(arch, ty, repack) in SYNTH {
        let target = synth(arch, ty, repack, SEED);
        let twin = draft_of(&target, arch, ty, repack, SEED);
        let stranger = draft_of(&target, arch, ty, repack, OTHER);
        for ps in 0..3u32 {
            let prompt = prompt_of(ps, 30 + ps * 9);
            for (name, s) in [("greedy", sampling(0.0, 1.0, None)), ("greedy+penalty", sampling(0.0, 1.3, None)), ("sampled", sampling(0.8, 1.05, Some(7 + ps as u64)))] {
                let a = compare(&target, &twin, CTX, &prompt, 100, s, Kind::Text).unwrap_or_else(|e| panic!("{arch} {ty:?} twin prompt {ps} {name}: {e}"));
                let b = compare(&target, &stranger, CTX, &prompt, 100, s, Kind::Text).unwrap_or_else(|e| panic!("{arch} {ty:?} stranger prompt {ps} {name}: {e}"));
                if name == "greedy" {
                    perfect.push(a);
                }
                bad.push(b);
                cases += 2;
            }
        }
    }
    let (pd, pp, pa) = totals(&perfect);
    let (bd, bp, ba) = totals(&bad);
    eprintln!("draft model, synthetic: {cases} cases identical; same weights: drafts {pd} proposed {pp} accepted {pa}; other weights: drafts {bd} proposed {bp} accepted {ba}");
    assert!(pp > 0 && pa * 5 >= pp * 4, "a draft with the target's own weights must be accepted almost always in greedy decoding ({pa} of {pp})");
    assert!(bp > 0 && bp > ba, "a draft with other weights must be rejected sometimes: the rollback path was not exercised ({ba} of {bp})");
}

#[test]
fn draft_model_is_preferred_and_the_lookup_is_the_fallback() {
    let target = synth("llama", Gt::Q8_0, true, SEED);
    let twin = draft_of(&target, "llama", Gt::Q8_0, true, SEED);
    // a prompt full of repeats: the lookup would find drafts too, but with a draft model they come from the model
    let unit: Vec<u32> = (0..9u32).map(|i| 4 + (i * 11 + 3) % 250).collect();
    let mut prompt = Vec::new();
    for r in 0..6 {
        prompt.extend_from_slice(&unit);
        prompt.push(4 + (r * 5) % 200);
    }
    prompt.extend_from_slice(&unit[..4]);
    let with = compare(&target, &twin, CTX, &prompt, 200, sampling(0.0, 1.0, None), Kind::Text).unwrap();
    assert!(with.model.drafts > 0, "the draft model was never asked");
    // a busy draft model (its session is in use by another request) is never waited for: the lookup takes over
    let guard = twin.session_for_test().lock().unwrap();
    let busy = compare(&target, &twin, CTX, &prompt, 200, sampling(0.0, 1.0, None), Kind::Text);
    drop(guard);
    let busy = busy.unwrap();
    assert_eq!(busy.model.drafts, 0, "a busy draft model must propose nothing");
    assert!(busy.lookup.drafts > 0, "the prompt lookup must take over when the draft model has nothing");
}

#[test]
fn context_limit_and_max_new_cut_inside_a_draft_model_proposal() {
    let target = synth("llama", Gt::Q8_0, true, SEED);
    let twin = draft_of(&target, "llama", Gt::Q8_0, true, SEED);
    let prompt = prompt_of(1, 40);
    for extra in [1usize, 2, 3, 5, 9, 17] {
        // the context ends `extra` tokens after the prompt: neither the proposal nor the verification may write past it
        compare(&target, &twin, prompt.len() + extra, &prompt, 200, sampling(0.0, 1.0, None), Kind::Text).unwrap_or_else(|e| panic!("ctx = prompt + {extra}: {e}"));
        compare(&target, &twin, CTX, &prompt, extra, sampling(0.0, 1.0, None), Kind::Text).unwrap_or_else(|e| panic!("max_new {extra}: {e}"));
    }
}

/// The clock (P25): a draft model that costs more than it saves stops after a few judged passes, one that pays goes on, and the
/// output is the plain one in both cases. The times are given by the test, not measured.
#[test]
fn a_slow_draft_model_stops_and_the_output_stays_identical() {
    let target = synth("llama", Gt::Q8_0, true, SEED);
    let twin = draft_of(&target, "llama", Gt::Q8_0, true, SEED);
    let run = |draft_secs: f64| {
        spec::test_clock(Some((1.0, draft_secs)));
        let outs: Vec<Out> = (0..3u32).map(|ps| compare(&target, &twin, CTX, &prompt_of(ps, 30), 100, sampling(0.0, 1.0, None), Kind::Text).unwrap()).collect();
        spec::test_clock(None);
        totals(&outs).0
    };
    let (slow, fast) = (run(100.0), run(0.01));
    // per request: the uncounted first pass and the judged ones
    assert!(slow <= 3 * (spec::TIMED_PASSES as usize + 1), "a slow draft model must stop ({slow} drafts)");
    assert!(fast > slow, "a fast draft model must go on ({fast} against {slow})");
}

/// Test with teeth (principle 3): accepting one wrong draft token must make the identity comparison fail (the existing plant of
/// `spec.rs`, here with a draft model that is wrong most of the time).
#[test]
fn planted_bug_accepting_a_wrong_token_is_caught() {
    let target = synth("llama", Gt::Q8_0, true, SEED);
    let stranger = draft_of(&target, "llama", Gt::Q8_0, true, OTHER);
    spec::test_plant_extra_accept(1);
    let mut caught = 0;
    for ps in 0..3u32 {
        if compare(&target, &stranger, CTX, &prompt_of(ps, 36), 100, sampling(0.0, 1.0, None), Kind::Text).is_err() {
            caught += 1;
        }
    }
    spec::test_plant_extra_accept(0);
    assert!(caught > 0, "the planted bug (accept a wrong token) went unnoticed with a draft model");
}

/// The bugs of the draft source itself cannot change the OUTPUT (they only make it worse at guessing): the identity holds and the
/// acceptance drops. A stale KV row in the draft session and a proposal shifted by one token must both cost acceptance.
#[test]
fn planted_draft_bugs_cost_acceptance_but_never_change_the_output() {
    let target = synth("llama", Gt::Q8_0, true, SEED);
    let run = |plant: u32| {
        draft::test_plant(plant);
        // a fresh draft session every time: a stale row planted in the previous run must not survive
        let d = draft_of(&target, "llama", Gt::Q8_0, true, SEED);
        let mut outs = Vec::new();
        for ps in 0..3u32 {
            outs.push(compare(&target, &d, CTX, &prompt_of(ps, 36), 100, sampling(0.0, 1.0, None), Kind::Text));
        }
        draft::test_plant(0);
        outs
    };
    let clean: Vec<Out> = run(0).into_iter().map(|r| r.expect("clean run is identical")).collect();
    let (_, cp, ca) = totals(&clean);
    assert!(cp > 0 && ca * 5 >= cp * 4, "clean twin acceptance {ca} of {cp}");
    for plant in [1u32, 2] {
        let outs: Vec<Out> = run(plant).into_iter().map(|r| r.unwrap_or_else(|e| panic!("plant {plant} changed the OUTPUT: {e}"))).collect();
        let (_, pp, pa) = totals(&outs);
        eprintln!("plant {plant}: accepted {pa} of {pp} (clean {ca} of {cp})");
        assert!(pp > 0 && pa < ca, "plant {plant}: the bug in the draft source must cost acceptance ({pa} against {ca})");
    }
}

// ---------------------------------------------------------------- the proposal itself

fn greedy_reference(m: &Model, committed: &[u32], n: usize) -> Vec<u32> {
    let mut s = m.new_session(CTX);
    m.forward_batch_embd(&mut s, committed, &[], 0, true);
    s.tokens.extend_from_slice(committed);
    let mut out = Vec::new();
    for _ in 0..n {
        let mut best = 0usize;
        for (i, &x) in s.logits.iter().enumerate() {
            if x >= s.logits[best] {
                best = i;
            }
        }
        let t = best as u32;
        if m.tok.eos.contains(&t) {
            break;
        }
        out.push(t);
        let pos = s.tokens.len();
        m.forward(&mut s, t, pos, true);
        s.tokens.push(t);
    }
    out
}

#[test]
fn proposal_is_the_greedy_continuation_and_respects_its_limits() {
    let target = synth("qwen2", Gt::F32, false, SEED);
    let d = draft_of(&target, "qwen2", Gt::F32, false, SEED);
    let a = prompt_of(2, 45);
    let p = d.propose(&a, 6);
    assert!(!p.is_empty() && p.len() <= 6);
    assert_eq!(p, greedy_reference(&target, &a, p.len()), "the proposal must be the model's own greedy continuation");
    // limits: max 0, a token outside the vocabulary, empty text, a text that fills the context
    assert!(d.propose(&a, 0).is_empty());
    assert!(d.propose(&[], 4).is_empty());
    let mut bad = a.clone();
    bad.push(target.cfg.n_vocab as u32);
    assert!(d.propose(&bad, 4).is_empty(), "an id outside the vocabulary must never reach the model");
    assert!(d.propose(&vec![5u32; CTX], 4).is_empty());
    assert!(d.propose(&vec![5u32; CTX - 1], 4).is_empty(), "one position left: no room to forward a proposed token");
    assert!(d.propose(&vec![5u32; CTX - 2], 4).len() <= 1, "two positions left: at most one proposed token");
}

/// The second call reuses the KV rows of the first (same text up to a point): the answer must equal a fresh session's. Teeth: one
/// reused row too many (the plant of `run()`'s prefix rule, here around the second call only) must change it.
#[test]
fn reusing_the_draft_session_equals_a_fresh_one() {
    let target = synth("llama", Gt::Q8_0, true, SEED);
    let reused = draft_of(&target, "llama", Gt::Q8_0, true, SEED);
    let fresh = draft_of(&target, "llama", Gt::Q8_0, true, SEED);
    let a = prompt_of(0, 50);
    let p1 = reused.propose(&a, 6);
    assert!(p1.len() >= 4, "the test needs a proposal of at least 4 tokens, got {p1:?}");
    // the second text follows the first proposal for two tokens and then goes another way (two tokens after the cut, so that
    // the planted extra row below is not hidden by the "last token is always recomputed" rule)
    let mut b = a.clone();
    b.extend_from_slice(&p1[..2]);
    b.push((p1[2] + 1) % target.cfg.n_vocab as u32);
    b.push(9);
    let want = fresh.propose(&b, 6);
    let got = reused.propose(&b, 6);
    assert_eq!(got, want, "reusing the session changed the proposal");
    // the same text again is also answered the same (everything but the last token is reused)
    assert_eq!(reused.propose(&b, 6), want);
    // with teeth: a row too many reused makes the proposal come from a stale KV row
    let reused2 = draft_of(&target, "llama", Gt::Q8_0, true, SEED);
    let _ = reused2.propose(&a, 6);
    super::PLANT_EXTRA_REUSE.with(|c| c.set(1));
    let planted = reused2.propose(&b, 6);
    super::PLANT_EXTRA_REUSE.with(|c| c.set(0));
    assert_ne!(planted, want, "the planted extra reused row went unnoticed");
}

#[test]
fn a_draft_of_another_architecture_family_is_refused() {
    // llama and qwen2 synthetic models have different vocabulary sizes
    let target = synth("llama", Gt::F32, false, SEED);
    let other = synth("qwen2", Gt::F32, false, SEED);
    let why = draft::compatible(&target, &other).err().unwrap_or_default();
    assert!(why.contains("vocabulary"), "{why:?}");
    assert!(draft::DraftModel::new(other, &target, CTX).is_err());
    assert!(draft::compatible(&target, &synth("llama", Gt::F32, false, OTHER)).is_ok(), "same family, other weights: compatible");
}

// ---------------------------------------------------------------- real files

fn chat(model: &Model, user: &str) -> Vec<u32> {
    model.tok.chat_prompt(&[ChatMsg { role: "user".into(), content: user.into() }])
}

/// REAL pair, one run (ignored: needs two model files of the same vocabulary):
/// `BURITI_TEST_MODEL=buriti-data/models/qwen2.5-1.5b-instruct-q4_k_m.gguf BURITI_TEST_DRAFT=<folder of the test models>/qwen2.5-0.5b-instruct-q4_0.gguf cargo test draft_identity_real -- --ignored --nocapture`
///
/// Generates 64 tokens (`BURITI_TEST_NEW`) greedily AND with a fixed sampling seed, without and with the draft model, through
/// `run()` as `reuse_tests.rs` does, and asserts the bytes sent to the client (and the token ids and KV rows) are IDENTICAL. Prints
/// the acceptance and the speed of both ("one run, noisy machine": nothing here is a benchmark). Planted bug: `spec::test_plant_extra_accept`
/// must make the comparison fail, or the test says it proves nothing.
#[test]
#[ignore = "needs BURITI_TEST_MODEL and BURITI_TEST_DRAFT (two GGUF files of the same vocabulary)"]
fn draft_identity_real() {
    let (Ok(tp), Ok(dp)) = (std::env::var("BURITI_TEST_MODEL"), std::env::var("BURITI_TEST_DRAFT")) else {
        eprintln!("BURITI_TEST_MODEL and BURITI_TEST_DRAFT are not both set: skipping");
        return;
    };
    let max_new: usize = std::env::var("BURITI_TEST_NEW").ok().and_then(|v| v.parse().ok()).unwrap_or(64);
    let ctx = 2048;
    let target = Model::load(std::path::Path::new(&tp)).expect("load the target");
    let d = Arc::new(draft::DraftModel::load(std::path::Path::new(&dp), std::path::Path::new(&tp), &target, ctx).expect("load the draft model"));
    let prompts = [
        ("free-chat", chat(&target, "Write a short story about a lighthouse keeper who finds a message in a bottle.")),
        ("explain", chat(&target, "Explain in four sentences how a bicycle stays upright while it moves.")),
    ];
    let mut caught_when_planted = 0;
    for (pname, prompt) in &prompts {
        for (sname, s) in [("greedy", sampling(0.0, 1.0, None)), ("seeded", sampling(0.7, 1.05, Some(42)))] {
            let with = compare(&target, &d, ctx, prompt, max_new, s, Kind::Chat).unwrap_or_else(|e| panic!("{pname} / {sname}: {e}"));
            let plain = gen(&target, None, false, ctx, prompt, max_new, s, Kind::Chat);
            let tps = |o: &Out| o.lookup.generated as f32 / o.lookup.gen_secs.max(1e-3);
            eprintln!(
                "REAL {pname} / {sname}: IDENTICAL. draft model: drafts {} proposed {} accepted {} ({:.0}%); speed (one run, noisy machine) plain {:.2} tok/s, with draft model {:.2} tok/s",
                with.model.drafts,
                with.model.proposed,
                with.model.accepted,
                100.0 * with.model.accepted as f32 / with.model.proposed.max(1) as f32,
                tps(&plain),
                tps(&with)
            );
            // the planted bug must break the identity (only where something was proposed and rejected for it to matter)
            spec::test_plant_extra_accept(1);
            if compare(&target, &d, ctx, prompt, max_new, s, Kind::Chat).is_err() {
                caught_when_planted += 1;
            }
            spec::test_plant_extra_accept(0);
        }
    }
    assert!(caught_when_planted > 0, "the planted bug (accept a wrong token) was never caught: this run proves nothing about the identity");
    eprintln!("planted bug caught in {caught_when_planted} of {} runs", prompts.len() * 2);
}
