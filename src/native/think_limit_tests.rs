//! Tests of the limit of the thinking (`think_limit.rs`): the state machine alone, then the real generation loop on synthetic models.

use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc,
};

use super::golden_tests::{write_model, Gt};
use super::lora_tests::base_weights;
use super::new_arch_tests::tmp_path;
use super::Model;
use crate::native::{
    gptoss::harmony::HarmonyIds,
    run, spec,
    think_limit::{enter, Ask, Limiter, Marks},
    Kind, Sampling, Stops,
};
use axum::body::Bytes;
use tokio::sync::mpsc;

const ENDING: [u32; 3] = [900, 901, 902];

fn marks() -> Marks {
    Marks { open: Some(1), close: Some(2), harmony: None, ending: ENDING.to_vec() }
}

fn ask(limit: usize) -> Ask {
    Ask { limit: Some(limit), now: None }
}

/// Feeds `model` (id, text) as the choices of a model and returns the ids of the answer.
fn play(l: &mut Limiter, model: &[(u32, &str)], total: usize) -> Vec<u32> {
    let mut out = Vec::new();
    let mut it = model.iter();
    while out.len() < total {
        let (id, text) = match l.forced(false) {
            Some(t) => (t, ""),
            None => match it.next() {
                Some(&(t, s)) => (t, s),
                None => break,
            },
        };
        l.saw(id, text.as_bytes());
        out.push(id);
    }
    out
}

#[test]
fn a64_think_the_thinking_ends_at_the_limit() {
    let words: Vec<(u32, &str)> = std::iter::once((1, "<think>")).chain((0..20).map(|_| (50, "word "))).collect();
    let mut l = Limiter::new(ask(4), marks(), "assistant\n", false, 100);
    assert_eq!(play(&mut l, &words, 10), [1, 50, 50, 50, 50, 900, 901, 902, 50, 50], "four tokens of thinking, the ending once, then the model again");
    // the prompt opened the thinking already
    let mut l = Limiter::new(ask(2), marks(), "assistant\n<think>\n", false, 100);
    assert_eq!(play(&mut l, &words[1..], 7), [50, 50, 900, 901, 902, 50, 50]);
    let mut l = Limiter::new(ask(2), marks(), "assistant\n", true, 100);
    assert_eq!(play(&mut l, &words[1..], 4), [50, 50, 900, 901]);
}

#[test]
fn a64_think_a_mark_written_with_several_tokens_is_seen() {
    let m = Marks { open: None, close: None, ..marks() };
    let open = [(10, "\n"), (11, "<th"), (12, "ink>"), (50, "a"), (51, "b"), (52, "c"), (53, "d")];
    let mut l = Limiter::new(ask(2), m.clone(), "", false, 100);
    assert_eq!(play(&mut l, &open, 6), [10, 11, 12, 50, 51, 900], "what comes before the thinking is not counted");
    // the model ends the thinking by itself: nothing is written for it, however long the answer is
    let closed = [(1, "<think>"), (50, "a"), (51, "</"), (52, "think"), (53, ">"), (60, "x"), (61, "x"), (62, "x"), (63, "x"), (64, "x"), (65, "x")];
    let mut l = Limiter::new(ask(5), m, "", false, 100);
    assert_eq!(play(&mut l, &closed, 11), [1, 50, 51, 52, 53, 60, 61, 62, 63, 64, 65]);
}

#[test]
fn a64_think_an_answer_without_thinking_is_never_touched() {
    let words: Vec<(u32, &str)> = (0..12).map(|_| (50, "word ")).collect();
    let now = Arc::new(AtomicBool::new(true));
    let mut l = Limiter::new(Ask { limit: Some(1), now: Some(now) }, marks(), "assistant\n", false, 100);
    assert_eq!(play(&mut l, &words, 12), vec![50; 12]);
    // the word appears later in the answer: it is text, not the start of a thinking
    let mut l = Limiter::new(ask(1), marks(), "", false, 100);
    let quoted = [(50, "The tag "), (51, "<think>"), (52, "a"), (53, "b"), (54, "c")];
    assert_eq!(play(&mut l, &quoted, 5), [50, 51, 52, 53, 54]);
}

#[test]
fn a64_think_the_button_ends_the_thinking_once() {
    let now = Arc::new(AtomicBool::new(false));
    let mut l = Limiter::new(Ask { limit: None, now: Some(now.clone()) }, marks(), "<think>", false, 100);
    for _ in 0..30 {
        assert_eq!(l.forced(false), None, "no limit: the model thinks as long as it wants");
        l.saw(50, b"word ");
    }
    now.store(true, Ordering::SeqCst);
    let words: Vec<(u32, &str)> = (0..5).map(|_| (50, "word ")).collect();
    assert_eq!(play(&mut l, &words, 6), [900, 901, 902, 50, 50, 50]);
    // pressed after the model had ended the thinking by itself: nothing happens
    let now = Arc::new(AtomicBool::new(false));
    let mut l = Limiter::new(Ask { limit: None, now: Some(now.clone()) }, marks(), "<think>", false, 100);
    l.saw(50, b"a");
    l.saw(2, b"</think>");
    now.store(true, Ordering::SeqCst);
    assert_eq!(l.forced(false), None);
}

#[test]
fn a64_think_there_is_room_for_the_answer_and_no_character_is_split() {
    let words: Vec<(u32, &str)> = (0..12).map(|_| (50, "word ")).collect();
    let mut l = Limiter::new(ask(5000), marks(), "<think>", false, 8);
    assert_eq!(play(&mut l, &words, 8), [50, 50, 50, 50, 50, 50, 900, 901], "three quarters of the answer at most");
    let mut l = Limiter::new(ask(1), marks(), "<think>", false, 100);
    l.saw(50, &[0xE2]);
    assert_eq!(l.forced(true), None, "the character is not complete");
    l.saw(51, &[0x82]);
    assert_eq!(l.forced(true), None);
    l.saw(52, &[0xAC]);
    assert_eq!(l.forced(false), Some(900));
    // bytes that never become a character do not hold it for ever
    let mut l = Limiter::new(ask(1), marks(), "<think>", false, 100);
    let n = (0..50).take_while(|_| {
        let wait = l.forced(true).is_none();
        l.saw(50, &[0xFF]);
        wait
    });
    assert_eq!(n.count(), 9);
}

#[test]
fn a64_think_the_analysis_of_gpt_oss_ends_in_the_final_channel() {
    let h = HarmonyIds { start: 1, end: 2, message: 3, channel: 4, ret: 5, call: 6, constrain: 7 };
    let m = || Marks { open: None, close: None, harmony: Some(h), ending: ENDING.to_vec() };
    let long = [(4, ""), (30, "analysis"), (3, ""), (50, "a"), (51, "b"), (52, "c"), (53, "d")];
    let mut l = Limiter::new(ask(2), m(), "", false, 100);
    assert_eq!(play(&mut l, &long, 9), [4, 30, 3, 50, 51, 900, 901, 902, 52]);
    // a short analysis, a comment and the final message: only the analysis counts
    let short = [(4, ""), (30, "analysis"), (3, ""), (50, "a"), (2, ""), (1, ""), (31, "assistant"), (4, ""), (32, "commentary"), (3, ""), (50, "b"), (50, "b"), (50, "b"), (2, ""), (1, ""), (4, ""), (33, "final"), (3, ""), (50, "c"), (50, "c"), (50, "c")];
    let mut l = Limiter::new(ask(3), m(), "", false, 100);
    assert_eq!(play(&mut l, &short, 21), short.map(|x| x.0));
}

// ------------------------------------------------------------------------------------------------ the real loop

fn tiny(arch: &str, ty: Gt, repack: bool) -> Model {
    let path = tmp_path("think");
    write_model(&base_weights(arch, 0x1234_5678), ty, false, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

/// The ids after the prompt, and the text the client got.
fn answer(m: &Model, prompt: &[u32], max_new: usize, ask: Option<Ask>, temperature: f32, spec_on: bool) -> (Vec<u32>, String) {
    let s = Sampling { temperature, top_k: if temperature > 0.0 { 20 } else { 0 }, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: Some(5), logprobs: None };
    let _asked = enter(ask);
    spec::test_force(Some(spec_on));
    let mut sess = m.new_session(400);
    let (tx, mut rx) = mpsc::channel::<Bytes>(16384);
    run(m, &mut sess, prompt.to_vec(), max_new, s, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Chat, &tx, None, None, None);
    drop(tx);
    spec::test_force(None);
    let mut text = String::new();
    while let Ok(b) = rx.try_recv() {
        for line in String::from_utf8_lossy(&b).lines().filter_map(|l| l.strip_prefix("data: ")) {
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(line) {
                text.push_str(v["choices"][0]["delta"]["content"].as_str().unwrap_or(""));
            }
        }
    }
    (sess.tokens[prompt.len()..].to_vec(), text)
}

#[test]
fn a64_think_the_engine_writes_the_end_and_goes_on() {
    let mut cuts = 0;
    for (arch, ty, repack) in [("llama", Gt::Q8_0, true), ("qwen2", Gt::F32, false)] {
        let m = tiny(arch, ty, repack);
        let mut prompt = m.tok.encode_plain("one two one two one two one two assistant\n");
        prompt.extend(m.tok.encode_plain("<think>\n"));
        let mut ending = m.tok.encode_plain("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n");
        match m.tok.token_named("</think>") {
            Some(id) => ending.push(id),
            None => ending.extend(m.tok.encode_plain("</think>")),
        }
        ending.extend(m.tok.encode_plain("\n\n"));
        for temperature in [0.0, 0.8] {
            let (free, _) = answer(&m, &prompt, 200, None, temperature, false);
            assert_eq!(answer(&m, &prompt, 200, Some(Ask::default()), temperature, false).0, free, "{arch}: a request that asks for nothing is the same");
            let k = 6;
            if free.len() < k + 1 {
                continue; // this synthetic model stopped by itself before the limit
            }
            cuts += 1;
            let (cut, text) = answer(&m, &prompt, 200, Some(Ask { limit: Some(k), now: None }), temperature, false);
            assert_eq!(cut[..k], free[..k], "{arch}: the thinking is the same up to the limit");
            let to = (k + ending.len()).min(cut.len());
            assert_eq!(cut[k..to], ending[..to - k], "{arch}: then comes the ending");
            assert!(to == k + ending.len(), "{arch}: the whole ending was written");
            assert!(text.contains("</think>"), "{arch}: the page sees where the thinking ends: {text:?}");
            // drafts change the speed only
            assert_eq!(answer(&m, &prompt, 200, Some(Ask { limit: Some(k), now: None }), temperature, true), (cut, text), "{arch}: with drafts");
            // the button, pressed before the first token
            let now = Arc::new(AtomicBool::new(true));
            let (now_ids, _) = answer(&m, &prompt, 200, Some(Ask { limit: None, now: Some(now) }), temperature, false);
            assert_eq!(now_ids[..ending.len()], ending[..], "{arch}");
        }
        assert!(answer(&m, &prompt, 40, Some(Ask { limit: Some(6), now: None }), 0.0, false).0.len() <= 40);
        // the option leaves the thread with the request
        assert_eq!(answer(&m, &prompt, 30, None, 0.0, false).0, answer(&m, &prompt, 30, Some(Ask::default()), 0.0, true).0);
    }
    assert!(cuts > 0, "no synthetic model wrote enough tokens to be cut");
}

#[test]
fn a64_think_the_ending_of_the_gpt_oss_vocabulary() {
    // written by hand from the Harmony format: <|end|><|start|>assistant<|channel|>final<|message|>
    let tok = crate::native::tokenizer::harmony_for_tests();
    let h = tok.harmony_ids().unwrap();
    let e = Marks::of(&tok).ending;
    assert_eq!((e[0], e[1]), (h.end, h.start));
    assert_eq!(tok.render_all(&e).replace(' ', ""), "<|end|><|start|>assistant<|channel|>final<|message|>");
    assert_eq!(e.last(), Some(&h.message));
}
