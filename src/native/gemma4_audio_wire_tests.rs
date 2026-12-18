//! Gemma 4 audio wiring (A20-G4AUD): the chat prompt with the audio block, and ready embeddings entering the text model. A child module of
//! `gemma4_tests` (it needs its synthetic models and vocabulary). Planted defects (`BURITI_PLANT_A20_G4AUD=n`): 23 audio before the text
//! (the prompt test), 24 embeddings scaled like a token and 25 the per-layer row of the placeholder token (the embedding tests).

use super::*;
use crate::native::audio::g4;

/// The synthetic vocabulary plus the three audio marks (control tokens, as in the real file).
fn tok_with_audio() -> (Tokenizer, [u32; 3]) {
    let (mut tokens, mut types, merges) = g4_vocab_parts();
    let base = tokens.len() as u32;
    for s in ["<|audio>", "<|audio|>", "<audio|>"] {
        tokens.push(s.into());
        types.push(3);
    }
    let mut h = W::default();
    h.str("general.architecture", "gemma4");
    h.str("tokenizer.ggml.model", "gemma4");
    h.strs("tokenizer.ggml.tokens", &tokens);
    h.f32s("tokenizer.ggml.scores", &vec![0.0; tokens.len()]);
    h.i32s("tokenizer.ggml.token_type", &types);
    h.strs("tokenizer.ggml.merges", &merges);
    h.u32("tokenizer.ggml.bos_token_id", 2);
    h.u32("tokenizer.ggml.eos_token_id", 1);
    h.u32("tokenizer.ggml.unknown_token_id", 3);
    h.u32("tokenizer.ggml.padding_token_id", 0);
    h.bool("tokenizer.ggml.add_bos_token", true);
    h.bool("tokenizer.ggml.add_space_prefix", false);
    h.str("tokenizer.chat_template", TMPL_SMALL);
    let path = tmp_path("g4-aud-tok");
    h.write(&[], &path);
    let t = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    (t, [base, base + 1, base + 2])
}

fn clip(msg: usize, n: usize) -> crate::native::audio::AudioClip {
    crate::native::audio::AudioClip { msg, samples: vec![0.01f32; n].into() }
}

#[test]
fn the_audio_marks_exist_only_in_a_gemma4_vocabulary_that_has_them() {
    let (t, marks) = tok_with_audio();
    assert_eq!(t.gemma4_audio_marks(), Some(marks));
    assert!(g4_tok(TMPL_SMALL).gemma4_audio_marks().is_none(), "the plain vocabulary has no audio marks");
}

#[test]
fn the_chat_prompt_puts_the_audio_block_after_the_text_of_its_message() {
    let (t, [begin, audio, end]) = tok_with_audio();
    let plain = t.chat_prompt(&[msg("user", "ab")]);
    // 3200 samples: 19 frames, 5 audio tokens
    assert_eq!(g4::n_tokens(3200), 5);
    let (ids, ap) = g4::build_chat_prompt(&t, &[msg("user", "ab")], &[clip(0, 3200)]).unwrap();
    // the block goes right before `<turn|>` of the user turn
    let at = plain.iter().position(|&x| x == T_TURN_END).unwrap();
    let mut want = plain.clone();
    want.splice(at..at, std::iter::once(begin).chain(std::iter::repeat_n(audio, 5)).chain(std::iter::once(end)));
    assert_eq!(ids, want);
    assert_eq!(ap.slots, (at + 1..at + 6).collect::<Vec<_>>());
    assert!(ap.key != 0);
    // audio only (no text): the turn holds just the block
    let (only, ap2) = g4::build_chat_prompt(&t, &[msg("user", "")], &[clip(0, 3200)]).unwrap();
    let at2 = only.iter().position(|&x| x == begin).unwrap();
    assert_eq!((only[at2 - 1] != T_TURN_END, only[at2 + 6], ap2.slots.len()), (true, end, 5));
    // a typed `<__media__>` is dropped and a typed `<|audio|>` stays plain text: neither makes a slot
    let (typed, ap3) = g4::build_chat_prompt(&t, &[msg("user", "x<__media__>y <|audio|> z")], &[clip(0, 3200)]).unwrap();
    assert_eq!(ap3.slots.len(), 5);
    assert_eq!(typed.iter().filter(|&&x| x == audio).count(), 5);
    assert!(!t.render_all(&typed).contains("__media__"));
}

#[test]
fn two_clips_follow_the_order_of_their_messages_and_bad_requests_are_refused() {
    let (t, [begin, audio, _]) = tok_with_audio();
    let msgs = [msg("user", "a"), msg("assistant", "b"), msg("user", "c")];
    // given in the wrong order: the first marker of the prompt is the clip of the first message
    let (ids, ap) = g4::build_chat_prompt(&t, &msgs, &[clip(2, 16_000), clip(0, 3200)]).unwrap();
    let blocks: Vec<usize> = ids.iter().enumerate().filter(|(_, &x)| x == begin).map(|(i, _)| i).collect();
    assert_eq!(blocks.len(), 2);
    assert_eq!(ids[blocks[0] + 1..].iter().take_while(|&&x| x == audio).count(), 5, "3200 samples: 5 tokens first");
    assert_eq!(ids[blocks[1] + 1..].iter().take_while(|&&x| x == audio).count(), 25, "16000 samples: 25 tokens second");
    assert_eq!(ap.slots.len(), 30);
    // errors, not panics
    assert!(g4::build_chat_prompt(&t, &msgs, &[]).is_err(), "no clip");
    assert!(g4::build_chat_prompt(&t, &msgs, &[clip(1, 3200)]).is_err(), "points to the assistant");
    assert!(g4::build_chat_prompt(&t, &msgs, &[clip(9, 3200)]).is_err(), "points to nothing");
    assert!(g4::build_chat_prompt(&t, &msgs, &[clip(0, 100)]).is_err(), "less than one frame");
    assert!(g4::build_chat_prompt(&g4_tok(TMPL_SMALL), &msgs, &[clip(0, 3200)]).is_err(), "a vocabulary without audio marks");
    // the same audio gives the same key, other audio another one
    let k = |n: usize| g4::build_chat_prompt(&t, &msgs, &[clip(0, n)]).unwrap().1.key;
    assert_eq!(k(3200), k(3200));
    assert_ne!(k(3200), k(3201));
}

/// Ready embeddings replace the token at their positions: tokens `[.., X, X, X, ..]` with the (scaled) embedding row of token 0 at the X
/// positions must give the very bits of the run with token 0 itself, logits and KV, because the per-layer input of an embedding is the row of
/// token 0 plus the projection of the vector. This pins the scale (none) and the padding row, whatever the batch and piece sizes.
#[test]
fn embeddings_equal_the_token_zero_run_bit_for_bit() {
    let sp = e_like();
    assert!(sp.n_ple > 0, "the per-layer row of the placeholder must matter in this model");
    let w = weights(&sp, 71);
    for chunk in [256usize, 3] {
        let m = load_with_chunk(&sp, &w, chunk);
        let n_embd = m.cfg.n_embd;
        let mm = &m.gguf.mmap[..];
        let mut row0 = vec![0f32; n_embd];
        dequant_row(m.embd.dtype, m.embd.row(mm, 0), &mut row0);
        row0.iter_mut().for_each(|v| *v *= m.cfg.embed_scale);
        let mut tk = toks(10);
        let x = BYTE0 + 9; // the placeholder (any id that is not 0)
        let with_zero = {
            let mut v = tk.clone();
            v[3..7].fill(0);
            v
        };
        tk[3..7].fill(x);
        // A: the token 0 at 3..7
        let mut a = m.new_session(64);
        m.forward_batch(&mut a, &with_zero, 0, true);
        // B: the placeholder with the embedding, in one batch
        let mut b = m.new_session(64);
        let ev: Vec<(usize, &[f32])> = (3..7).map(|i| (i, &row0[..])).collect();
        m.forward_batch_embd(&mut b, &tk, &ev, 0, true);
        let la = a.logits.clone();
        assert!(bits_eq(&la, &b.logits), "chunk {chunk}: logits differ");
        {
            let ((ka, va), (kb, vb)) = (a.kv(), b.kv());
            assert!(ka == kb && va == vb, "chunk {chunk}: KV differs");
        }
        // C: the same in two batches that cut the embedded span in the middle (relative indexes)
        let mut c = m.new_session(64);
        let ev1: Vec<(usize, &[f32])> = (3..5).map(|i| (i, &row0[..])).collect();
        let ev2: Vec<(usize, &[f32])> = (0..2).map(|i| (i, &row0[..])).collect();
        m.forward_batch_embd(&mut c, &tk[..5], &ev1, 0, false);
        m.forward_batch_embd(&mut c, &tk[5..], &ev2, 5, true);
        assert!(bits_eq(&la, &c.logits), "chunk {chunk}: two batches differ (logits)");
        if chunk >= 256 {
            // (with the sliding buffer on, the batch cut moves the moment of the compaction, so the raw bytes differ while the logits are equal)
            let ((ka, va), (kc, vc)) = (a.kv(), c.kv());
            assert!(ka == kc && va == vc, "chunk {chunk}: two batches differ (KV)");
        }
        // D: the embedding is used: the same tokens without it give other logits
        let mut dd = m.new_session(64);
        m.forward_batch(&mut dd, &tk, 0, true);
        assert!(!bits_eq(&la, &dd.logits), "chunk {chunk}: the embeddings were ignored");
    }
}

#[test]
fn an_embedding_of_the_wrong_size_or_place_is_refused() {
    let sp = e_like();
    let w = weights(&sp, 72);
    let m = load_with_chunk(&sp, &w, 256);
    let tk = toks(6);
    let short = vec![0f32; m.cfg.n_embd - 1];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut s = m.new_session(32);
        m.forward_batch_embd(&mut s, &tk, &[(2usize, &short[..])], 0, true);
    }));
    assert!(r.is_err(), "a vector of the wrong size must not be copied");
    let ok = vec![0f32; m.cfg.n_embd];
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut s = m.new_session(32);
        m.forward_batch_embd(&mut s, &tk, &[(6usize, &ok[..])], 0, true);
    }));
    assert!(r.is_err(), "an index outside the batch must not be copied");
}
