//! One Gemma 4 prompt with a picture AND a sound clip (a69, ROADMAP 62): the order of the blocks, the vectors of each block, and the KV cache between
//! requests. A child module of `gemma4_vision_tests.rs` (its vocabulary has the image and the audio tokens). The towers are stand-ins whose
//! vectors depend on the content, so nothing here says anything about the real towers. Planted defects `BURITI_PLANT_A69_G4MIX=1..3` make a test
//! here fail; 4 to 6 belong to `media_order::tests`.

use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};

use axum::body::Bytes;
use tokio::sync::mpsc;

use super::*;
use crate::{
    media_order::{AUDIO, IMAGE},
    native::{
        audio::{g4, AudioClip},
        gemma4_mix::{blame, build_prompt, MixEncoders, MixPrompt},
        run, Kind, Media, Sampling, Stops,
    },
};

const FACTOR: usize = 6;

/// 3200 samples: 5 audio tokens.
fn clip(msg: usize, v: f32) -> AudioClip {
    AudioClip { msg, samples: vec![v; 3200].into() }
}

/// A 12 x 18 picture (6 image tokens) of one grey level.
fn grey(msg: usize, v: u8) -> ChatImage {
    ChatImage { msg, grid: (0, 0), tiles: vec![vec![v; 12 * 18 * 3]], size: Some((12, 18)) }
}

/// The shape of a prompt: `(iii)` a picture, `[aaa]` a clip, `|` the end of a turn, one `.` for any run of other tokens.
fn shape(ids: &[u32]) -> String {
    let marks: Vec<(u32, char)> = [("<|image>", '('), ("<|image|>", 'i'), ("<image|>", ')'), ("<|audio>", '['), ("<|audio|>", 'a'), ("<audio|>", ']')].iter().map(|&(n, c)| (id_of(n), c)).collect();
    let mut out = String::new();
    for &t in ids {
        let c = if t == T_TURN_END { '|' } else { marks.iter().find(|m| m.0 == t).map_or('.', |m| m.1) };
        if c != '.' || !out.ends_with('.') {
            out.push(c);
        }
    }
    out
}

#[test]
fn g4mix_the_blocks_follow_the_order_of_the_request() {
    let tok = vis_tok();
    let one = |text: String| build_prompt(&tok, FACTOR, &[msg("user", &text)], &[grey(0, 1)], &[clip(0, 0.5)]).unwrap();
    let plain = tok.chat_prompt(&[msg("user", "ca")]);
    for (text, want) in [
        ("ca".to_string(), ".(iiiiii).[aaaaa]|."), // no marks: the usual place of each kind
        (format!("{IMAGE}ca{AUDIO}"), ".(iiiiii).[aaaaa]|."),
        (format!("ca{AUDIO}{IMAGE}"), ".[aaaaa](iiiiii)|."),
        (format!("{AUDIO}ca{IMAGE}"), ".[aaaaa].(iiiiii)|."),
        (format!("{AUDIO}{IMAGE}ca"), ".[aaaaa](iiiiii).|."),
    ] {
        let (ids, mp) = one(text.clone());
        assert_eq!(shape(&ids), want, "{text}");
        let media: Vec<usize> = ids.iter().enumerate().filter(|(_, &t)| t == id_of("<|image|>") || t == id_of("<|audio|>")).map(|(i, _)| i).collect();
        assert_eq!(mp.slots, media);
        // nothing is added between a block and the text: without the 15 ids of the two blocks this is the text-only prompt
        let blocks: Vec<u32> = ["<|image>", "<|image|>", "<image|>", "<|audio>", "<|audio|>", "<audio|>"].iter().map(|n| id_of(n)).collect();
        assert_eq!(ids.iter().copied().filter(|t| !blocks.contains(t)).collect::<Vec<_>>(), plain, "{text}");
    }
    // one kind in each message, an answer between them
    let msgs = [msg("user", "ca"), msg("assistant", "ab"), msg("user", "ca")];
    let (ids, _) = build_prompt(&tok, FACTOR, &msgs, &[grey(0, 1)], &[clip(2, 0.5)]).unwrap();
    assert_eq!(shape(&ids), ".(iiiiii).|.|.[aaaaa]|.");
    let (ids, _) = build_prompt(&tok, FACTOR, &msgs, &[grey(2, 1)], &[clip(0, 0.5)]).unwrap();
    assert_eq!(shape(&ids), ".[aaaaa]|.|.(iiiiii).|.");
    // a typed marker makes no block, not even one put together by removing another
    let (ids, _) = one("<__me<__media__>dia__>ca <|audio|>".into());
    assert_eq!(shape(&ids), ".(iiiiii).[aaaaa]|.");
}

#[test]
fn g4mix_bad_requests_are_errors_that_name_the_right_kind() {
    let tok = vis_tok();
    let msgs = [msg("user", "ca"), msg("assistant", "ab")];
    let err = |m: &[ChatMsg], im: ChatImage, c: AudioClip| {
        let e = build_prompt(&tok, FACTOR, m, &[im], &[c]).err().expect("must be refused");
        blame(&e).1
    };
    assert_eq!(err(&msgs, grey(0, 1), clip(1, 0.5)), "audio", "the clip points to the assistant");
    assert_eq!(err(&msgs, grey(1, 1), clip(0, 0.5)), "image", "the picture points to the assistant");
    assert_eq!(err(&msgs, grey(0, 1), AudioClip { msg: 0, samples: vec![0.1; 10].into() }), "audio", "too short");
    assert_eq!(err(&msgs, image(0, 7, 6), clip(0, 0.5)), "image", "a size the tower does not take");
    // marks that do not match the attachments are an error, never a guess
    err(&[msg("user", &format!("{IMAGE}{IMAGE}{AUDIO}"))], grey(0, 1), clip(0, 0.5));
    err(&[msg("user", &format!("{IMAGE}ca"))], grey(0, 1), clip(0, 0.5));
}

/// Stand-ins for the two towers: vectors made from the content, and a count of the calls.
struct Fake {
    d: usize,
    images: AtomicUsize,
    audios: AtomicUsize,
}

impl Fake {
    fn new(d: usize) -> Fake {
        Fake { d, images: AtomicUsize::new(0), audios: AtomicUsize::new(0) }
    }
    fn calls(&self) -> (usize, usize) {
        (self.images.load(Relaxed), self.audios.load(Relaxed))
    }
    fn vectors(&self, seed: f32, n: usize) -> Vec<f32> {
        (0..n * self.d).map(|i| (seed + i as f32 * 3.0) % 23.0 / 10.0 - 1.1).collect()
    }
}

impl MixEncoders for Fake {
    fn dim(&self) -> usize {
        self.d
    }
    fn image(&self, im: &ChatImage, _: &(dyn Fn() -> bool + Sync)) -> Result<Vec<f32>, String> {
        self.images.fetch_add(1, Relaxed);
        let (w, h) = im.size.unwrap();
        Ok(self.vectors(im.tiles[0][0] as f32, w / FACTOR * (h / FACTOR)))
    }
    fn audio(&self, c: &AudioClip, _: &(dyn Fn() -> bool + Sync)) -> Result<Vec<f32>, String> {
        self.audios.fetch_add(1, Relaxed);
        Ok(self.vectors(c.samples[0] * 10.0 + 0.5, g4::n_tokens(c.samples.len())))
    }
}

#[test]
fn g4mix_each_vector_goes_to_the_block_of_its_own_piece() {
    let tok = vis_tok();
    let enc = Fake::new(4);
    let (im, au) = (enc.vectors(7.0, 6), enc.vectors(0.5 * 10.0 + 0.5, 5));
    for (text, want) in [(format!("{IMAGE}ca{AUDIO}"), [im.clone(), au.clone()].concat()), (format!("{AUDIO}ca{IMAGE}"), [au, im].concat())] {
        let (_, mp) = build_prompt(&tok, FACTOR, &[msg("user", &text)], &[grey(0, 7)], &[clip(0, 0.5)]).unwrap();
        assert_eq!(mp.embeddings(&enc, &|| false).unwrap(), want, "{text}");
    }
}

fn answer(m: &Model, sess: &mut Session, enc: &Fake, prompt: &(Vec<u32>, MixPrompt)) -> String {
    let greedy = Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None };
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    run(m, sess, prompt.0.clone(), 3, greedy, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, Some(Media::G4Mix(&prompt.1, enc)), None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    crate::native::norm_cached(out)
}

/// Request after request in ONE session gives what a fresh session gives, and the towers run only when a piece changed.
#[test]
fn g4mix_the_cache_is_reused_only_for_the_same_pictures_and_sound() {
    let sp = e_like();
    let m = load_vis(&sp, &weights(&sp, 101), Some(256));
    let first = format!("{IMAGE}ca{AUDIO}");
    let ask = |text: &str, more: bool, grey_level: u8, sound: f32| {
        let mut msgs = vec![msg("user", text)];
        if more {
            msgs.extend([msg("assistant", "ab"), msg("user", "ca")]);
        }
        build_prompt(&m.tok, FACTOR, &msgs, &[grey(0, grey_level)], &[clip(0, sound)]).unwrap()
    };
    let enc = Fake::new(m.cfg.n_embd);
    let mut sess = m.new_session(160);
    let mut step = |name: &str, p: (Vec<u32>, MixPrompt), calls: (usize, usize)| {
        let got = answer(&m, &mut sess, &enc, &p);
        let mut clean = m.new_session(160);
        let want = answer(&m, &mut clean, &Fake::new(m.cfg.n_embd), &p);
        assert_eq!(got, want, "{name}: another answer than a fresh session");
        assert_eq!(sess.tokens, clean.tokens, "{name}: tokens");
        assert!(bits_equal(&sess.logits, &clean.logits), "{name}: logits differ from a fresh session");
        assert_eq!(enc.calls(), calls, "{name}: runs of the two towers");
    };
    step("first request", ask(&first, false, 7, 0.5), (1, 1));
    step("next turn, the same pieces", ask(&first, true, 7, 0.5), (1, 1));
    step("another sound of the same length", ask(&first, true, 7, 0.9), (2, 2));
    step("another picture of the same size", ask(&first, true, 9, 0.9), (3, 3));
    step("the pieces in the other order", ask(&format!("ca{AUDIO}{IMAGE}"), true, 9, 0.9), (4, 4));
}
