//! Gemma 4 images (a20 G4VIS), the language-model side: the placeholders `<|image>` + N x `<|image|>` + `<image|>` in the chat prompt, and the engine taking
//! image vectors in place of token embeddings (not scaled, the per-layer-embedding row of token 0, the per-layer projection reading the vector, pieces of
//! the batch). A child module of `gemma4_tests.rs` (it reuses the synthetic models there). The planted bugs `BURITI_PLANT_A20_G4VIS=1..4` (from the built
//! test executable) each make `gemma4_image_vector_equals_the_token_it_stands_for` or `gemma4_image_vectors_are_the_same_in_any_pieces` fail.

use super::*;
use crate::{
    image::ChatImage,
    native::vision::qwen3vl,
};

// a69: pictures and sound in one prompt (reuses the vocabulary and the synthetic model of this file)
#[path = "gemma4_mix_tests.rs"]
mod mix_tests;

const IMG_VOCAB: [(&str, &str); 6] = [("x", "<|image>"), ("y", "<|image|>"), ("z", "<image|>"), ("u", "<|audio>"), ("v", "<|audio|>"), ("w", "<audio|>")];

/// The synthetic vocabulary of `gemma4_tests` with six letters turned into the image and audio tokens (the length does not change, so the weights fit).
fn vis_parts() -> (Vec<String>, Vec<i32>, Vec<String>) {
    let (mut tokens, mut types, merges) = g4_vocab_parts();
    for (from, to) in IMG_VOCAB {
        let i = tokens.iter().position(|t| t == from).expect("letter");
        tokens[i] = to.to_string();
        types[i] = 3; // control, like `<bos>`: user text is never matched against it
    }
    (tokens, types, merges)
}

fn id_of(name: &str) -> u32 {
    vis_parts().0.iter().position(|t| t == name).unwrap() as u32
}

fn vis_vocab(w: &mut W) {
    let (tokens, types, merges) = vis_parts();
    w.str("tokenizer.ggml.model", "gemma4");
    w.strs("tokenizer.ggml.tokens", &tokens);
    w.f32s("tokenizer.ggml.scores", &vec![0.0; tokens.len()]);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.strs("tokenizer.ggml.merges", &merges);
    w.u32("tokenizer.ggml.bos_token_id", 2);
    w.u32("tokenizer.ggml.eos_token_id", 1);
    w.u32("tokenizer.ggml.unknown_token_id", 3);
    w.u32("tokenizer.ggml.padding_token_id", 0);
    w.bool("tokenizer.ggml.add_bos_token", true);
    w.bool("tokenizer.ggml.add_space_prefix", false);
}

fn vis_tok() -> Tokenizer {
    let mut h = W::default();
    h.str("general.architecture", "gemma4");
    vis_vocab(&mut h);
    h.str("tokenizer.chat_template", TMPL_SMALL);
    let path = tmp_path("g4-vis-tok");
    h.write(&[], &path);
    let t = Tokenizer::from_gguf(&Gguf::open(&path).unwrap()).unwrap();
    let _ = std::fs::remove_file(&path);
    t
}

fn write_vis_model(sp: &Spec, w: &[T], path: &std::path::Path) {
    let mut h = W::default();
    h.str("general.architecture", "gemma4");
    h.u32("gemma4.block_count", sp.n_layer() as u32);
    h.u32("gemma4.context_length", 8192);
    h.u32("gemma4.embedding_length", sp.n_embd as u32);
    h.i32s("gemma4.feed_forward_length", &sp.n_ff.iter().map(|&x| x as i32).collect::<Vec<_>>());
    h.u32("gemma4.attention.head_count", sp.n_head as u32);
    h.i32s("gemma4.attention.head_count_kv", &(0..sp.n_layer()).map(|l| sp.kv(l) as i32).collect::<Vec<_>>());
    h.u32("gemma4.attention.key_length", sp.hd_full as u32);
    h.u32("gemma4.attention.value_length", sp.hd_full as u32);
    h.u32("gemma4.attention.key_length_swa", sp.hd_swa as u32);
    h.u32("gemma4.attention.value_length_swa", sp.hd_swa as u32);
    h.f32("gemma4.attention.layer_norm_rms_epsilon", EPS);
    h.u32("gemma4.attention.sliding_window", sp.window as u32);
    h.u32("gemma4.attention.shared_kv_layers", sp.shared as u32);
    h.u32("gemma4.embedding_length_per_layer_input", sp.n_ple as u32);
    h.f32("gemma4.rope.freq_base", THETA_FULL as f32);
    h.f32("gemma4.rope.freq_base_swa", THETA_SWA as f32);
    h.u32("gemma4.rope.dimension_count", sp.hd_full as u32);
    h.u32("gemma4.rope.dimension_count_swa", sp.hd_swa as u32);
    h.f32("gemma4.final_logit_softcapping", CAP);
    bools(&mut h, "gemma4.attention.sliding_window_pattern", &sp.swa);
    vis_vocab(&mut h);
    h.str("tokenizer.chat_template", TMPL_LARGE);
    h.write(w, path);
}

fn load_vis(sp: &Spec, w: &[T], chunk: Option<usize>) -> Model {
    let path = tmp_path("g4-vis-model");
    write_vis_model(sp, w, &path);
    let mut m = Model::load_with(&path, false).expect("load the synthetic Gemma 4 with image tokens");
    let _ = std::fs::remove_file(&path);
    assert!(m.is_gemma4());
    if let Some(c) = chunk {
        m.g4.as_mut().unwrap().chunk = c;
    }
    m
}

fn rgb(w: usize, h: usize) -> Vec<u8> {
    (0..w * h * 3).map(|i| (i % 251) as u8).collect()
}

fn image(msg: usize, w: usize, h: usize) -> ChatImage {
    ChatImage { msg, grid: (0, 0), tiles: vec![rgb(w, h)], size: Some((w, h)) }
}

// ------------------------------------------------------------------ the prompt

#[test]
fn gemma4_vision_prompt_has_the_image_block_where_the_marker_was() {
    let tok = vis_tok();
    let (boi, pad, eoi) = (id_of("<|image>"), id_of("<|image|>"), id_of("<image|>"));
    assert_eq!(tok.image_slot_id(), Some(pad));
    // a 12 x 18 image with the factor 6 is 2 x 3 tokens
    let msgs = [msg("user", "ca")];
    let (ids, qp) = qwen3vl::build_prompt(&tok, 6, &msgs, &[image(0, 12, 18)]).unwrap();
    let at = ids.iter().position(|&t| t == boi).expect("the begin-of-image token");
    assert_eq!(&ids[at + 1..at + 7], &[pad; 6], "six placeholders");
    assert_eq!(ids[at + 7], eoi);
    assert_eq!(qp.slots, (at + 1..at + 7).collect::<Vec<_>>());
    assert_eq!((qp.spans[0].nx, qp.spans[0].ny, qp.spans[0].start), (2, 3, at + 1));
    // the image comes BEFORE the text of the message, inside the user turn: taking its 8 ids out leaves the text-only prompt
    let plain = tok.chat_prompt_images(&[msg("user", "ca")], None);
    let mut without = ids.clone();
    without.drain(at..at + 8);
    assert_eq!(without, plain, "removing the 8 image ids gives the text-only prompt");
    // two images in two user messages, an answer between them
    let msgs = [msg("user", "ca"), msg("assistant", "ab"), msg("user", "ca")];
    let (ids2, qp2) = qwen3vl::build_prompt(&tok, 6, &msgs, &[image(0, 12, 18), image(2, 6, 6)]).unwrap();
    assert_eq!(qp2.slots.len(), 6 + 1);
    assert_eq!(ids2.iter().filter(|&&t| t == boi).count(), 2);
    assert_eq!(ids2.iter().filter(|&&t| t == eoi).count(), 2);
    assert_eq!(qp2.spans.len(), 2);
    assert!(qp2.spans[0].start < qp2.spans[1].start);
}

#[test]
fn gemma4_vision_typed_markers_never_become_image_tokens() {
    let tok = vis_tok();
    let pad = id_of("<|image|>");
    // no image: the typed text stays text, whatever it looks like
    let ids = tok.chat_prompt_images(&[msg("user", "<|image|> <|image> <image|> <__media__>")], None);
    assert!(!ids.iter().any(|&t| t == pad || t == id_of("<|image>") || t == id_of("<image|>")), "a typed marker became a token");
    // with an image: a typed `<__media__>` is removed (it cannot create a position without a vector) and typed `<|image|>` stays text
    let (ids, qp) = qwen3vl::build_prompt(&tok, 6, &[msg("user", "<__media__> <|image|> ca")], &[image(0, 6, 6)]).unwrap();
    assert_eq!(qp.slots.len(), 1);
    assert_eq!(ids.iter().filter(|&&t| t == pad).count(), 1, "only the placeholder of the image is the token");
}

#[test]
fn gemma4_vision_prompt_refusals() {
    let tok = vis_tok();
    // the image must belong to a user message, its size must fit the factor, one tile
    assert!(qwen3vl::build_prompt(&tok, 6, &[msg("assistant", "ca")], &[image(0, 6, 6)]).is_err());
    assert!(qwen3vl::build_prompt(&tok, 6, &[msg("user", "ca")], &[image(0, 7, 6)]).is_err());
    assert!(qwen3vl::build_prompt(&tok, 6, &[msg("user", "ca")], &[image(3, 6, 6)]).is_err());
    // a vocabulary without the three image tokens has no image format
    let plain = g4_tok(TMPL_SMALL);
    assert_eq!(plain.image_slot_id(), None);
    assert!(qwen3vl::build_prompt(&plain, 6, &[msg("user", "ca")], &[image(0, 6, 6)]).is_err());
}

// ------------------------------------------------------------------ the engine

const N: usize = 12;
/// the positions of the image vectors: inside a piece of 4, across a boundary, and the last of the batch
const AT: [usize; 4] = [3, 4, 5, 11];

/// Weights in which the rows of the tokens `used` of the per-layer table equal the row of token 0 (so that "the placeholder's row is token 0's" and
/// "the row of the token the vector stands for" are the same thing and the two runs can be compared bit for bit).
fn with_equal_ple_rows(sp: &Spec, mut w: Vec<T>, used: &[u32]) -> Vec<T> {
    if sp.n_ple == 0 {
        return w;
    }
    let t = w.iter_mut().find(|t| t.name == "per_layer_token_embd.weight").unwrap();
    let cols = sp.n_layer() * sp.n_ple;
    let row0: Vec<f32> = t.data[..cols].to_vec();
    for &u in used {
        t.data[u as usize * cols..(u as usize + 1) * cols].copy_from_slice(&row0);
    }
    w
}

/// The token ids standing in for the image vectors in run B.
fn stand_in_ids() -> Vec<u32> {
    (0..AT.len() as u32).map(|k| BYTE0 + 40 + k * 7).collect()
}

/// The token ids standing in for the image vectors in run B, and the vectors (`embed_scale` x the row of that token).
fn stand_ins(m: &Model, w: &[T]) -> (Vec<u32>, Vec<Vec<f32>>) {
    let n_embd = m.cfg.n_embd;
    let table = w.iter().find(|t| t.name == "token_embd.weight").unwrap();
    let ids = stand_in_ids();
    let vecs = ids.iter().map(|&u| table.data[u as usize * n_embd..(u as usize + 1) * n_embd].iter().map(|v| v * m.cfg.embed_scale).collect()).collect();
    (ids, vecs)
}

fn bits_equal(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// An image vector that equals `embed_scale x` the embedding of a token gives, bit for bit, what that token gives (when the per-layer table row of that
/// token is the padding row): no scale on the vector, the padding row of the per-layer table, the per-layer projection of the vector itself.
#[test]
fn gemma4_image_vector_equals_the_token_it_stands_for() {
    for (sp, seed) in [(e_like(), 71u64), (b_like(), 72)] {
        let pad = id_of("<|image|>");
        let w = with_equal_ple_rows(&sp, weights(&sp, seed), &stand_in_ids());
        let m = load_vis(&sp, &w, None);
        let (ids, vecs) = stand_ins(&m, &w);
        let base = toks(N);
        // A: the placeholder at the image positions, the vectors given; B: the stand-in tokens, no vectors
        let (mut ta, mut tb) = (base.clone(), base.clone());
        for (k, &p) in AT.iter().enumerate() {
            ta[p] = pad;
            tb[p] = ids[k];
        }
        let ev: Vec<(usize, &[f32])> = AT.iter().zip(&vecs).map(|(&p, v)| (p, v.as_slice())).collect();
        let mut a = m.new_session(64);
        m.forward_batch_embd(&mut a, &ta, &ev, 0, true);
        let mut b = m.new_session(64);
        m.forward_batch(&mut b, &tb, 0, true);
        assert!(bits_equal(&a.logits, &b.logits), "{}: the logits differ from the stand-in tokens", if sp.n_ple > 0 { "E-like" } else { "12B-like" });
        let (ka, va) = a.kv();
        let (kb, vb) = b.kv();
        for l in 0..sp.n_own() {
            assert!(ka[l] == kb[l] && va[l] == vb[l], "layer {l}: the KV rows differ from the stand-in tokens");
        }
        // sanity: the vectors do change the answer compared with the plain placeholder
        let mut c = m.new_session(64);
        m.forward_batch(&mut c, &ta, 0, true);
        assert!(!bits_equal(&a.logits, &c.logits), "the image vectors had no effect");
    }
}

/// The same vectors give the same bits in any cut of the batch: one call, two calls cut inside a run of image vectors, and a model whose pieces are 4
/// tokens long (the vector indexes are rebased in every piece).
#[test]
fn gemma4_image_vectors_are_the_same_in_any_pieces() {
    for (sp, seed) in [(e_like(), 81u64), (b_like(), 82)] {
        let w = weights(&sp, seed);
        let whole = load_vis(&sp, &w, Some(64));
        let pieces = load_vis(&sp, &w, Some(4));
        let (_, vecs) = stand_ins(&whole, &w);
        let pad = id_of("<|image|>");
        let mut tk = toks(N);
        for &p in &AT {
            tk[p] = pad;
        }
        let ev: Vec<(usize, &[f32])> = AT.iter().zip(&vecs).map(|(&p, v)| (p, v.as_slice())).collect();
        let mut a = whole.new_session(64);
        whole.forward_batch_embd(&mut a, &tk, &ev, 0, true);
        // 1. pieces of 4 inside one call
        let mut b = pieces.new_session(64);
        pieces.forward_batch_embd(&mut b, &tk, &ev, 0, true);
        assert!(bits_equal(&a.logits, &b.logits), "pieces of 4 tokens give other bits");
        // 2. two calls, the cut between the second and the third vector
        let mut c = whole.new_session(64);
        let cut = 5;
        let first: Vec<(usize, &[f32])> = ev.iter().filter(|(i, _)| *i < cut).cloned().collect();
        let second: Vec<(usize, &[f32])> = ev.iter().filter(|(i, _)| *i >= cut).map(|&(i, v)| (i - cut, v)).collect();
        whole.forward_batch_embd(&mut c, &tk[..cut], &first, 0, false);
        whole.forward_batch_embd(&mut c, &tk[cut..], &second, cut, true);
        assert!(bits_equal(&a.logits, &c.logits), "two calls give other bits");
        let (ka, va) = a.kv();
        let (kc, vc) = c.kv();
        for l in 0..sp.n_own() {
            assert!(ka[l] == kc[l] && va[l] == vc[l], "layer {l}: KV differs between one call and two");
        }
    }
}

/// A call without image vectors is the old call, bit for bit.
#[test]
fn gemma4_without_image_vectors_nothing_changes() {
    let sp = e_like();
    let w = weights(&sp, 91);
    let m = load_vis(&sp, &w, None);
    let tk = toks(N);
    let mut a = m.new_session(64);
    m.forward_batch(&mut a, &tk, 0, true);
    let mut b = m.new_session(64);
    m.forward_batch_embd(&mut b, &tk, &[], 0, true);
    assert!(bits_equal(&a.logits, &b.logits));
}
