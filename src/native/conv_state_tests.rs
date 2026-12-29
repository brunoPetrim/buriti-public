//! Saved state of a conversation (`crate::convstate`) through `run`: a request that continues from the file gives the same bytes,
//! tokens, logits and KV cache as one computed from nothing. Synthetic models, no files needed.

use std::path::{Path, PathBuf};

use chacha20poly1305::{aead::KeyInit, ChaCha20Poly1305};

use super::model::lora_tests::*;
use super::*;
use crate::convstate::{self as cs, Active, Ticket};

const ID: &str = "00112233445566ff";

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

struct Fix {
    files: Files,
    model: Model,
}

fn fix(arch: &str) -> Fix {
    let files = Files::new("convstate");
    let p = files.path("m.gguf");
    write_base(&base_weights(arch, 7), Q8_0, arch, &p);
    let model = Model::load_with(&p, false).unwrap();
    Fix { files, model }
}

fn dirs(f: &Fix) -> [PathBuf; 2] {
    [f.files.path("own"), f.files.path("remote")]
}

fn active(f: &Fix, id: &str, identity: &str, key: u8, max: u64) -> Arc<Active> {
    let cipher = ChaCha20Poly1305::new_from_slice(&[key; 32]).unwrap();
    let t = Ticket::new(dirs(f), false, id, cipher, max).unwrap().thresholds(8, 4);
    Arc::new(Active::new(Arc::new(t), identity.to_string()))
}

/// A first answer of a conversation with the state being kept; returns the session as it ended.
fn first_turn(f: &Fix, a: &Arc<Active>) -> Session {
    let mut s = f.model.new_session(128);
    let guard = cs::enter(Some(a.clone()));
    go(&f.model, &mut s, &prompt(), 6);
    drop(guard);
    cs::flush(&dirs(f)[0]);
    s
}

fn file(f: &Fix) -> PathBuf {
    dirs(f)[0].join(format!("{ID}.kvs"))
}

/// The next turn: everything the first one computed, plus a new message.
fn next_prompt(first: &Session) -> Vec<u32> {
    let mut p = first.tokens.clone();
    p.extend([9, 17, 33, 65, 129, 201, 5, 6]);
    p
}

fn same(a: &Session, b: &Session) -> bool {
    let rows = a.prefix_kv_rows().unwrap();
    a.tokens == b.tokens && bits(&a.logits).eq(bits(&b.logits)) && a.prefix_kv_export(&rows, a.tokens.len()) == b.prefix_kv_export(&rows, b.tokens.len())
}

/// Answers `p` from nothing and from the saved file, returning (identical, tokens restored).
fn resumed_equals_scratch(f: &Fix, a: &Arc<Active>, p: &[u32]) -> (bool, usize) {
    let mut cold = f.model.new_session(128);
    let want = go(&f.model, &mut cold, p, 6);
    let mut probe = f.model.new_session(128);
    let restored = cs::restore(a, &mut probe, p, f.model.lora_key(), &f.model.prefix_arch());
    let mut warm = f.model.new_session(128);
    let guard = cs::enter(Some(a.clone()));
    let got = go(&f.model, &mut warm, p, 6);
    drop(guard);
    cs::flush(&dirs(f)[0]);
    (got == want && same(&warm, &cold), restored)
}

#[test]
fn a_reopened_conversation_equals_one_computed_from_scratch() {
    for arch in ["qwen2", "llama"] {
        let f = fix(arch);
        let a = active(&f, ID, "m|1", 1, 1 << 30);
        let first = first_turn(&f, &a);
        assert!(file(&f).is_file(), "{arch}: nothing was saved");
        let p = next_prompt(&first);
        let (ok, restored) = resumed_equals_scratch(&f, &a, &p);
        assert_eq!(restored, first.tokens.len(), "{arch}: the whole saved conversation is reused");
        assert!(ok, "{arch}: resumed differs from scratch");
    }
}

/// A64: the state waits some seconds before it is written; a conversation that is read back before that finds it all the same.
#[test]
fn a_state_that_is_still_waiting_is_written_before_it_is_read() {
    let f = fix("qwen2");
    let cipher = ChaCha20Poly1305::new_from_slice(&[1; 32]).unwrap();
    let t = Ticket::new(dirs(&f), false, ID, cipher, 1 << 30).unwrap().thresholds(8, 4).waiting(std::time::Duration::from_secs(600));
    let a = Arc::new(Active::new(Arc::new(t), "m|1".to_string()));
    let mut first = f.model.new_session(128);
    let guard = cs::enter(Some(a.clone()));
    go(&f.model, &mut first, &prompt(), 6);
    drop(guard);
    let p = next_prompt(&first);
    let mut probe = f.model.new_session(128);
    assert_eq!(cs::restore(&a, &mut probe, &p, f.model.lora_key(), &f.model.prefix_arch()), first.tokens.len());
}

/// An edited message: only the part before it is reused, and the answer is still the one computed from nothing.
#[test]
fn an_edited_history_reuses_only_the_shared_start() {
    let f = fix("qwen2");
    let a = active(&f, ID, "m|1", 1, 1 << 30);
    let first = first_turn(&f, &a);
    let cut = 21;
    let mut p = first.tokens[..cut].to_vec();
    p.extend([250, 249, 248, 247, 246, 245, 244, 243, 242, 241, 240, 239, 238, 237, 236, 235, 234, 233, 232, 231]);
    let (ok, restored) = resumed_equals_scratch(&f, &a, &p);
    assert_eq!(restored, cut);
    assert!(ok, "resumed differs from scratch after an edit");
}

#[test]
fn nothing_readable_reaches_the_disk() {
    let f = fix("qwen2");
    let a = active(&f, ID, "m|1", 1, 1 << 30);
    let first = first_turn(&f, &a);
    let bytes = std::fs::read(file(&f)).unwrap();
    let has = |needle: &[u8]| bytes.windows(needle.len()).any(|w| w == needle);
    let ids: Vec<u8> = first.tokens[..6].iter().flat_map(|t| t.to_le_bytes()).collect();
    assert!(!has(&ids), "token ids in plain form");
    let rows = first.prefix_kv_rows().unwrap();
    let kv = first.prefix_kv_export(&rows, first.tokens.len());
    assert!(!has(&kv[..32]), "KV cache in plain form");
}

#[test]
fn another_model_key_or_a_damaged_file_is_not_used() {
    let f = fix("qwen2");
    let a = active(&f, ID, "m|1", 1, 1 << 30);
    let first = first_turn(&f, &a);
    let p = next_prompt(&first);
    let good = std::fs::read(file(&f)).unwrap();
    let load = |a: &Active, ctx: usize, p: &[u32]| {
        let mut s = f.model.new_session(ctx);
        let n = cs::restore(a, &mut s, p, f.model.lora_key(), &f.model.prefix_arch());
        assert!(n > 0 || (s.tokens.is_empty() && s.kv().0.iter().all(|l| l.iter().all(|&x| x == 0))), "a refused file must leave the session untouched");
        n
    };
    assert_eq!(load(&a, 128, &p), first.tokens.len());
    assert_eq!(load(&active(&f, ID, "m|2", 1, 1 << 30), 128, &p), 0, "another model file");
    assert_eq!(load(&active(&f, ID, "m|1", 2, 1 << 30), 128, &p), 0, "another history key");
    assert_eq!(load(&a, 64, &p), 0, "another context size");
    // the file of another conversation put under this id
    let other = "aaaaaaaaaaaaaaaa";
    std::fs::write(dirs(&f)[0].join(format!("{other}.kvs")), &good).unwrap();
    assert_eq!(load(&active(&f, other, "m|1", 1, 1 << 30), 128, &p), 0, "a renamed file");
    for at in [0, 9, 14, 40, good.len() / 2, good.len() - 1] {
        let mut bad = good.clone();
        bad[at] ^= 1;
        std::fs::write(file(&f), &bad).unwrap();
        assert_eq!(load(&a, 128, &p), 0, "flipped byte {at}");
    }
    std::fs::write(file(&f), &good[..good.len() - 7]).unwrap();
    assert_eq!(load(&a, 128, &p), 0, "truncated");
}

#[test]
fn delete_clear_and_the_size_limit_hold_for_saves() {
    let f = fix("qwen2");
    let a = active(&f, ID, "m|1", 1, 64);
    first_turn(&f, &a);
    assert!(!file(&f).exists(), "a state over the limit is not written");
    // a request that started before "clear all" does not write its state afterwards
    let late = active(&f, ID, "m|1", 1, 1 << 30);
    cs::clear(&dirs(&f)[0]);
    first_turn(&f, &late);
    assert!(!file(&f).exists(), "written after the clear");
    let a = active(&f, ID, "m|1", 1, 1 << 30);
    first_turn(&f, &a);
    assert!(file(&f).exists());
    // the limit counts every state: saving a second conversation removes the first
    let one = std::fs::metadata(file(&f)).unwrap().len();
    let second = active(&f, "bbbbbbbbbbbbbbbb", "m|1", 1, one + one / 2);
    first_turn(&f, &second);
    assert!(!file(&f).exists() && dirs(&f)[0].join("bbbbbbbbbbbbbbbb.kvs").exists());
}

#[test]
fn without_a_ticket_nothing_is_written() {
    let f = fix("qwen2");
    let mut s = f.model.new_session(128);
    go(&f.model, &mut s, &prompt(), 6);
    assert!(!Path::new(&dirs(&f)[0]).exists() && !Path::new(&dirs(&f)[1]).exists());
}

fn fix_q8(arch: &str) -> Fix {
    let model = model_hd32(arch);
    assert!(model.set_kv_type("q8_0"), "{arch}: the 8-bit cache must be in effect");
    Fix { files: Files::new("convstate-q8"), model }
}

/// The 8-bit cache: the file holds the blocks themselves, so a resumed conversation has the same bits as one computed from nothing with
/// the same setting (the approximation is that of the setting, nothing is added by the disk).
#[test]
fn a_conversation_with_the_8_bit_cache_is_saved_and_resumed_exactly() {
    for arch in ["qwen2", "llama"] {
        let f = fix_q8(arch);
        let a = active(&f, ID, "m|1", 1, 1 << 30);
        let first = first_turn(&f, &a);
        assert!(first.kv_is_q8() && file(&f).is_file(), "{arch}: nothing was saved");
        let (ok, restored) = resumed_equals_scratch(&f, &a, &next_prompt(&first));
        assert_eq!(restored, first.tokens.len(), "{arch}: the whole saved conversation is reused");
        assert!(ok, "{arch}: resumed differs from scratch");
        // an edited message: only the part before it comes back
        let mut p = first.tokens[..21].to_vec();
        p.extend([250, 249, 248, 247, 246, 245, 244, 243, 242, 241]);
        first_turn(&f, &a);
        let (ok, restored) = resumed_equals_scratch(&f, &a, &p);
        assert!(ok && restored == 21, "{arch}: edited history, {restored} restored");
    }
}

/// The 4-bit cache: the same, and a file of one type is never used by a session of another one, in any direction.
#[test]
fn a70_kvq4_a_conversation_with_the_4_bit_cache_is_saved_and_resumed_exactly() {
    for arch in ["qwen2", "llama"] {
        let f = Fix { files: Files::new("convstate-q4"), model: model_hd32(arch) };
        assert!(f.model.set_kv_type("q4_0"), "{arch}: the 4-bit cache must be in effect");
        let a = active(&f, ID, "m|1", 1, 1 << 30);
        let first = first_turn(&f, &a);
        assert!(first.kv_kind().name() == "q4_0" && file(&f).is_file(), "{arch}: nothing was saved");
        let (ok, restored) = resumed_equals_scratch(&f, &a, &next_prompt(&first));
        assert!(ok && restored == first.tokens.len(), "{arch}: {restored} restored");
    }
    let f = Fix { files: Files::new("convstate-q4-mix"), model: model_hd32("llama") };
    let a = active(&f, ID, "m|1", 1, 1 << 30);
    for (write, read) in [("q4_0", "f16"), ("f16", "q4_0"), ("q4_0", "q8_0"), ("q8_0", "q4_0")] {
        f.model.set_kv_type(write);
        let first = first_turn(&f, &a);
        f.model.set_kv_type(read);
        let mut s = f.model.new_session(128);
        let n = cs::restore(&a, &mut s, &next_prompt(&first), f.model.lora_key(), &f.model.prefix_arch());
        assert!(n == 0 && s.tokens.is_empty(), "{write} file used by a {read} session");
    }
}

/// Every restored block equals the block that was saved, scale included, and the positions after them stay empty.
#[test]
fn the_restored_8_bit_blocks_equal_the_saved_ones() {
    let f = fix_q8("llama");
    let a = active(&f, ID, "m|1", 1, 1 << 30);
    let first = first_turn(&f, &a);
    let mut s = f.model.new_session(128);
    let n = cs::restore(&a, &mut s, &next_prompt(&first), f.model.lora_key(), &f.model.prefix_arch());
    assert_eq!(n, first.tokens.len());
    let per_pos = f.model.cfg.n_kv * f.model.cfg.head_dim / kvq8::QB;
    let zero = kvq8::Q8Blk::ZERO;
    for (got, want) in [(s.kv_q8().0, first.kv_q8().0), (s.kv_q8().1, first.kv_q8().1)] {
        for (g, w) in got.iter().zip(want) {
            assert_eq!(g[..n * per_pos], w[..n * per_pos]);
            assert!(w[..n * per_pos].iter().any(|b| b.d != 0), "an empty cache proves nothing");
            assert!(g[n * per_pos..].iter().all(|b| *b == zero));
        }
    }
    // a file of 8-bit blocks takes 34 bytes where f16 takes 64
    let rows = first.prefix_kv_rows().unwrap();
    let c = &f.model.cfg;
    assert_eq!(rows.iter().sum::<usize>() * 2, c.n_layer * 2 * c.n_kv * c.head_dim * 34 / 32);
}

/// The type is part of the identity: a file written with one type is not used after the setting changed, in either direction.
#[test]
fn a_file_of_the_other_cache_type_is_not_used() {
    let f = fix_q8("llama");
    let a = active(&f, ID, "m|1", 1, 1 << 30);
    for (write, read) in [("q8_0", "f16"), ("f16", "q8_0")] {
        f.model.set_kv_type(write);
        let named = f.model.prefix_arch();
        let first = first_turn(&f, &a);
        f.model.set_kv_type(read);
        assert_ne!(named, f.model.prefix_arch());
        let mut s = f.model.new_session(128);
        let n = cs::restore(&a, &mut s, &next_prompt(&first), f.model.lora_key(), &f.model.prefix_arch());
        assert!(n == 0 && s.tokens.is_empty(), "{write} file used by a {read} session");
        assert!(s.kv().0.iter().flatten().all(|x| *x == 0) && s.kv_q8().0.iter().flatten().all(|b| *b == kvq8::Q8Blk::ZERO), "a refused file must leave the session untouched");
    }
}
