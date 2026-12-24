//! Prefix warm-up (D269): a session warmed with the fixed prefix must answer a later request EXACTLY like a cold session (same bytes),
//! and the warm-up must stop when a request or a cancel comes first.

use super::*;
use warm::{fixed_chat_prefix, warm_prefix, Warm, MIN_WARM_TOKENS};

fn model_path() -> Option<String> {
    let path = std::env::var("BURITI_TEST_MODEL").unwrap_or_else(|_| format!("{}/buriti-data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf", env!("CARGO_MANIFEST_DIR")));
    if !std::path::Path::new(&path).exists() {
        eprintln!("test model missing, skipping: {path}");
        return None;
    }
    Some(path)
}

fn greedy() -> Sampling {
    Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None }
}

fn go(model: &Model, sess: &mut Session, prompt: &[u32], max_new: usize) -> String {
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    run(model, sess, prompt.to_vec(), max_new, greedy(), &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    crate::native::norm_cached(out)
}

fn long_prefix(model: &Model) -> Vec<u32> {
    let text: String = (0..30).map(|i| format!("fn item_{i}(x: u32) -> u32 {{ x * {} + {} }}\n", i % 7 + 2, i * 13 % 101)).collect();
    let p = model.tok.encode_plain(&text);
    assert!(p.len() >= MIN_WARM_TOKENS + 40, "prefix too short for the test: {}", p.len());
    p
}

/// Warms `prefix` in `sess` with a plain lock-free step runner.
fn warm(model: &Model, sess: &mut Session, prefix: &[u32], cancel: &dyn Fn() -> bool) -> Warm {
    warm_prefix(model, None, prefix, |f| f(sess), cancel)
}

#[test]
fn warmed_session_answers_like_a_cold_one() {
    let Some(path) = model_path() else { return };
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let prefix = long_prefix(&model);
    let mut prompt = prefix.clone();
    prompt.extend(model.tok.encode_plain("fn tail() -> u32 { 7 }\nfn next"));
    let mut cold = model.new_session(2048);
    let want = go(&model, &mut cold, &prompt, 12);
    let mut warmed = model.new_session(2048);
    let r = warm(&model, &mut warmed, &prefix, &|| false);
    assert_eq!(r, Warm::Done(prefix.len()));
    assert_eq!(warmed.tokens, prefix, "the cache holds exactly the prefix");
    let got = go(&model, &mut warmed, &prompt, 12);
    assert_eq!(got, want, "a warmed session must answer the same bytes as a cold one");
}

#[test]
fn warm_up_stops_for_a_cancel_a_request_and_a_short_prefix() {
    let Some(path) = model_path() else { return };
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let prefix = long_prefix(&model);
    let mut s = model.new_session(2048);
    assert_eq!(warm(&model, &mut s, &prefix, &|| true), Warm::Interrupted(0));
    assert!(s.tokens.is_empty());
    // a request moves the session away after two steps
    let mut steps = 0;
    let mut s = model.new_session(2048);
    let r = warm_prefix(&model, None, &prefix, |f| {
        steps += 1;
        if steps == 3 {
            s.tokens.truncate(10); // what a request that diverged at token 10 leaves
        }
        f(&mut s)
    }, &|| false);
    assert_eq!(r, Warm::Interrupted(2 * 64));
    assert_eq!(s.tokens.len(), 10, "the warm-up must not write over a session a request has moved");
    let mut s = model.new_session(2048);
    assert_eq!(warm(&model, &mut s, &prefix[..MIN_WARM_TOKENS - 1], &|| false), Warm::Skipped("prefix too short"));
}

/// Teeth (principle 3): a warm-up that writes its steps one position late must make the warmed answer differ from the cold one.
#[test]
fn planted_shifted_warm_up_is_caught() {
    let Some(path) = model_path() else { return };
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let prefix = long_prefix(&model);
    let mut prompt = prefix.clone();
    prompt.extend(model.tok.encode_plain("fn tail() -> u32 { 7 }\nfn next"));
    let mut cold = model.new_session(2048);
    let want = go(&model, &mut cold, &prompt, 12);
    warm::PLANT_WARM_SHIFT.with(|c| c.set(true));
    let mut bad = model.new_session(2048);
    let _ = warm(&model, &mut bad, &prefix, &|| false);
    warm::PLANT_WARM_SHIFT.with(|c| c.set(false));
    let got = go(&model, &mut bad, &prompt, 12);
    assert_ne!(got, want, "the planted shift must change the answer, or the equality test above has no teeth");
}

/// The real file of GigaChat 3.1 (a 6 GB download of the night files): the fixed prefix must be the long developer text, and a short
/// chat template must give a short one. `BURITI_TEST_MODEL=<gigachat.gguf> cargo test fixed_prefix_real -- --ignored --nocapture`.
#[test]
#[ignore]
fn fixed_prefix_real_file() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let p = fixed_chat_prefix(&model, true);
    println!("fixed chat prefix: {} tokens", p.len());
}

/// MEASUREMENT on the real GigaChat file (minutes on a 2-core machine; run alone, machine idle): the time of the first answer (one new token) of a
/// cold session against a warmed one, and the time the warm-up itself takes. `BURITI_TEST_MODEL=<GigaChat3.1-10B-A1.8B-q4_K_M.gguf>
/// cargo test --bin buriti warm_real_timing -- --ignored --nocapture`
#[test]
#[ignore]
fn warm_real_timing() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let prefix = fixed_chat_prefix(&model, true);
    println!("FIXED_PREFIX {} tokens", prefix.len());
    let prompt = model.tok.chat_prompt_think(&[ChatMsg { role: "user".into(), content: "Hello, who are you?".into() }], None, true);
    println!("PROMPT {} tokens", prompt.len());
    let mut cold = model.new_session(prompt.len() + 64);
    let t = std::time::Instant::now();
    let out_cold = go(&model, &mut cold, &prompt, 1);
    let cold_s = t.elapsed().as_secs_f32();
    drop(cold);
    let mut warmed = model.new_session(prompt.len() + 64);
    let t = std::time::Instant::now();
    let r = warm(&model, &mut warmed, &prefix, &|| false);
    let warm_s = t.elapsed().as_secs_f32();
    let t = std::time::Instant::now();
    let out_warm = go(&model, &mut warmed, &prompt, 1);
    let after_s = t.elapsed().as_secs_f32();
    println!("WARM_UP {r:?} in {warm_s:.1}s; first answer: cold {cold_s:.1}s, after the warm-up {after_s:.1}s");
    assert_eq!(out_cold, out_warm, "the warmed session must answer the same bytes");
}
