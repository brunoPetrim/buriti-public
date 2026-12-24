//! On-disk prefix cache (D272). The pure tests (file format, key, pruning) need no model. The tests on a session need a small model
//! (`BURITI_TEST_MODEL=<folder of the test models>/qwen2.5-0.5b-instruct-q4_0.gguf`) and skip themselves when the file is missing.

use super::prefix_cache::{self as pc, Restore, Save};
use super::warm::{warm_prefix, Warm, MIN_WARM_TOKENS};
use super::*;

fn tmp(tag: &str) -> std::path::PathBuf {
    let d = std::env::temp_dir().join(format!("buriti-kvp-{}-{tag}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn key(tag: &str) -> String {
    pc::make_key("model.gguf|123|456", 2048, 0, tag, &[1, 2, 3])
}

fn sample() -> (Vec<u32>, Vec<u64>, Vec<u8>) {
    let tokens: Vec<u32> = (10..40).collect();
    let lens = vec![8u64, 0, 12];
    let data: Vec<u8> = (0..20u8).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();
    (tokens, lens, data)
}

// ---------------------------------------------------------------- pure tests (run everywhere)

#[test]
fn file_round_trip_and_key_rules() {
    let k = key("a");
    assert_eq!(k.len(), 64);
    assert_ne!(k, key("b"), "the architecture is part of the key");
    assert_ne!(k, pc::make_key("model.gguf|123|457", 2048, 0, "a", &[1, 2, 3]), "the model file identity is part of the key");
    assert_ne!(k, pc::make_key("model.gguf|123|456", 4096, 0, "a", &[1, 2, 3]), "the context is part of the key");
    assert_ne!(k, pc::make_key("model.gguf|123|456", 2048, 9, "a", &[1, 2, 3]), "the adapter set is part of the key");
    assert_ne!(k, pc::make_key("model.gguf|123|456", 2048, 0, "a", &[1, 2, 4]), "the token ids are part of the key");
    let (tokens, lens, data) = sample();
    let file = pc::encode(&k, &tokens, &lens, &data);
    assert_eq!(pc::decode(&file, &k, &tokens, &lens), Ok(&data[..]));
}

#[test]
fn damaged_foreign_and_truncated_files_are_refused() {
    let k = key("a");
    let (tokens, lens, data) = sample();
    let file = pc::encode(&k, &tokens, &lens, &data);
    // one flipped byte anywhere (header, tokens, data, checksum)
    for at in [0usize, 9, 20, 80, 100, 130, file.len() - 40, file.len() - 1] {
        let mut bad = file.clone();
        bad[at] ^= 1;
        assert!(pc::decode(&bad, &k, &tokens, &lens).is_err(), "flip at {at}");
    }
    // truncated at every length
    for n in 0..file.len() {
        assert!(pc::decode(&file[..n], &k, &tokens, &lens).is_err(), "truncated to {n}");
    }
    // another key, other tokens, other layout
    assert!(pc::decode(&file, &key("b"), &tokens, &lens).is_err());
    let mut t2 = tokens.clone();
    t2[5] += 1;
    assert!(pc::decode(&file, &k, &t2, &lens).is_err());
    assert!(pc::decode(&file, &k, &tokens[..29], &lens).is_err());
    assert!(pc::decode(&file, &k, &tokens, &[8, 0, 14]).is_err());
    assert!(pc::decode(&file, &k, &tokens, &[8, 0]).is_err());
}

/// Teeth: each planted defect lets a bad file through, so the checks above are the ones that stop it.
#[test]
fn planted_checksum_and_token_checks_are_caught() {
    let k = key("a");
    let (tokens, lens, data) = sample();
    let file = pc::encode(&k, &tokens, &lens, &data);
    let mut flipped = file.clone();
    let at = file.len() - 40; // inside the data
    flipped[at] ^= 1;
    assert!(pc::decode(&flipped, &k, &tokens, &lens).is_err());
    pc::PLANT.with(|c| c.set(1));
    let sloppy = pc::decode(&flipped, &k, &tokens, &lens).is_ok();
    pc::PLANT.with(|c| c.set(0));
    assert!(sloppy, "with the checksum check skipped the flipped file is accepted (so the real check has teeth)");
    // other token ids: the file is re-encoded with the other ids and a fresh checksum, so only the id comparison can stop it
    let mut t2 = tokens.clone();
    t2[0] += 1;
    let other = pc::encode(&k, &t2, &lens, &data);
    assert!(pc::decode(&other, &k, &tokens, &lens).is_err());
    pc::PLANT.with(|c| c.set(3));
    let sloppy = pc::decode(&other, &k, &tokens, &lens).is_ok();
    pc::PLANT.with(|c| c.set(0));
    assert!(sloppy, "with the id comparison skipped a file of other tokens is accepted");
}

#[test]
fn prune_deletes_oldest_kvp_only_and_keeps_the_new_one() {
    let d = tmp("prune");
    let names = ["a.kvp", "b.kvp", "c.kvp"];
    for (i, n) in names.iter().enumerate() {
        std::fs::write(d.join(n), vec![0u8; 100]).unwrap();
        let t = std::time::SystemTime::now() - std::time::Duration::from_secs(1000 - i as u64 * 100);
        let f = std::fs::OpenOptions::new().write(true).open(d.join(n)).unwrap();
        f.set_modified(t).unwrap();
    }
    std::fs::write(d.join("notes.txt"), vec![0u8; 5000]).unwrap();
    std::fs::write(d.join("a.kvp.tmp1"), vec![0u8; 5000]).unwrap();
    pc::prune(&d, &d.join("c.kvp"), 150);
    assert!(!d.join("a.kvp").exists() && !d.join("b.kvp").exists(), "the oldest are deleted first");
    assert!(d.join("c.kvp").exists(), "the file just written stays");
    assert!(d.join("notes.txt").exists() && d.join("a.kvp.tmp1").exists(), "files of other kinds are never touched");
    // `keep` survives even when it alone is over the limit
    pc::prune(&d, &d.join("c.kvp"), 10);
    assert!(d.join("c.kvp").exists());
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn bad_keys_never_become_paths() {
    let d = tmp("keys");
    assert!(pc::read_verified(&d, "../../etc/passwd", &[1], &[1]).is_err());
    assert!(pc::read_verified(&d, &key("a"), &[1], &[1]).unwrap().is_none(), "no file is not an error");
    let _ = std::fs::remove_dir_all(&d);
}

// ---------------------------------------------------------------- tests on a real (small) model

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

fn warmed(model: &Model, prefix: &[u32]) -> Session {
    let mut s = model.new_session(2048);
    assert_eq!(warm_prefix(model, None, prefix, |f| f(&mut s), &|| false), Warm::Done(prefix.len()));
    s
}

fn untouched(s: &Session) -> bool {
    s.tokens.is_empty() && s.kv().0.iter().chain(s.kv().1.iter()).all(|l| l.iter().all(|&x| x == 0))
}

#[test]
fn restored_prefix_is_identical_and_answers_like_a_cold_session() {
    let Some(path) = model_path() else { return };
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let prefix = long_prefix(&model);
    let mut prompt = prefix.clone();
    prompt.extend(model.tok.encode_plain("fn tail() -> u32 { 7 }\nfn next"));
    let d = tmp("model-rt");
    let k = key("rt");
    let a = warmed(&model, &prefix);
    assert!(matches!(pc::save(&a, prefix.len(), &k, &d), Ok(Save::Written(_))));
    let mut b = model.new_session(2048);
    assert_eq!(pc::load(&mut b, &k, &prefix, &d, model.lora_key()), Restore::Restored(prefix.len()));
    assert_eq!(b.tokens, prefix);
    let rows = a.prefix_kv_rows().unwrap();
    assert_eq!(a.prefix_kv_export(&rows, prefix.len()), b.prefix_kv_export(&rows, prefix.len()), "the KV bytes of the restored prefix must equal the computed ones");
    let mut cold = model.new_session(2048);
    let want = go(&model, &mut cold, &prompt, 12);
    assert_eq!(go(&model, &mut b, &prompt, 12), want, "a restored session must answer the same bytes as a cold one");
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn bad_files_leave_the_session_untouched() {
    let Some(path) = model_path() else { return };
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let prefix = long_prefix(&model);
    let d = tmp("model-bad");
    let k = key("bad");
    let a = warmed(&model, &prefix);
    pc::save(&a, prefix.len(), &k, &d).unwrap();
    let file = d.join(format!("{k}.kvp"));
    let good = std::fs::read(&file).unwrap();
    let try_load = |bytes: &[u8], k2: &str, p2: &[u32]| {
        std::fs::write(&file, bytes).unwrap();
        let mut s = model.new_session(2048);
        let r = pc::load(&mut s, k2, p2, &d, model.lora_key());
        (r, untouched(&s))
    };
    let mut flipped = good.clone();
    let mid = flipped.len() / 2;
    flipped[mid] ^= 1;
    let (r, clean) = try_load(&flipped, &k, &prefix);
    assert!(matches!(r, Restore::Skipped(_)) && clean, "flipped byte: {r:?}");
    let (r, clean) = try_load(&good[..good.len() - 10], &k, &prefix);
    assert!(matches!(r, Restore::Skipped(_)) && clean, "truncated: {r:?}");
    let mut other = prefix.clone();
    other[3] += 1;
    let (r, clean) = try_load(&good, &k, &other);
    assert!(matches!(r, Restore::Skipped(_)) && clean, "wrong token ids: {r:?}");
    // a file stored under another key: copy it to the name of that key
    let k2 = key("other");
    std::fs::write(d.join(format!("{k2}.kvp")), &good).unwrap();
    let mut s = model.new_session(2048);
    let r = pc::load(&mut s, &k2, &prefix, &d, model.lora_key());
    assert!(matches!(r, Restore::Skipped(_)) && untouched(&s), "wrong key: {r:?}");
    // a session that already holds tokens is never overwritten
    std::fs::write(&file, &good).unwrap();
    let mut busy = model.new_session(2048);
    busy.tokens = vec![1, 2, 3];
    assert!(matches!(pc::load(&mut busy, &k, &prefix, &d, model.lora_key()), Restore::Skipped(_)));
    assert_eq!(busy.tokens, vec![1, 2, 3]);
    let _ = std::fs::remove_dir_all(&d);
}

/// Teeth: a snapshot that corrupts its last value (but is checksummed) must make the round-trip comparison fail.
#[test]
fn planted_corrupt_snapshot_is_caught() {
    let Some(path) = model_path() else { return };
    let model = Model::load(std::path::Path::new(&path)).expect("load");
    let prefix = long_prefix(&model);
    let d = tmp("model-plant");
    let k = key("plant");
    let a = warmed(&model, &prefix);
    pc::PLANT.with(|c| c.set(2));
    let saved = pc::save(&a, prefix.len(), &k, &d);
    pc::PLANT.with(|c| c.set(0));
    assert!(matches!(saved, Ok(Save::Written(_))));
    let mut b = model.new_session(2048);
    assert_eq!(pc::load(&mut b, &k, &prefix, &d, model.lora_key()), Restore::Restored(prefix.len()), "the planted file is valid, only its content is wrong");
    let rows = a.prefix_kv_rows().unwrap();
    assert_ne!(a.prefix_kv_export(&rows, prefix.len()), b.prefix_kv_export(&rows, prefix.len()), "the planted corruption must show in the comparison");
    let _ = std::fs::remove_dir_all(&d);
}
