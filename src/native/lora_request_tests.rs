//! a70 (ROADMAP 138): the adapters that a request chooses for itself. A choice gives exactly what the same adapters give as the setting of a
//! model that was loaded with them, and no cache crosses from one set to another: live KV, the copy of the other conversation, the start
//! shared between slots, the saved conversation, the warm-up, the slot, the shared decode pass. Small synthetic models and adapters.
//! Every planted bug of `lora::plant70` (`BURITI_PLANT_A70_ADAPTERS`) must make a test fail; 9 and 10 are caught in `lora_pick_tests.rs` and 12
//! in `engine/llama_server.rs`.

use std::path::{Path, PathBuf};

use futures_util::StreamExt;

use super::lora::{self, LoraSet};
use super::lora_pool::{slot_set, Choice};
use super::model::lora_tests::*;
use super::warm::{warm_prefix, Warm};
use super::*;
use crate::engine::AdapterPick;

const CTX: usize = 128;

struct Fix {
    files: Files,
    base: PathBuf,
    x: PathBuf,
    y: PathBuf,
    /// no adapter in the settings
    m: Model,
}

fn adapter(arch: &str, seed: u64, path: &Path) {
    write_adapter(&make_adapter(4, 8.0, seed, 0.5, &[F32], false), arch, path);
}

fn fix(arch: &str) -> Fix {
    let files = Files::new("lora-request");
    let (base, x, y) = (files.path("base.gguf"), files.path("x.gguf"), files.path("y.gguf"));
    write_base(&base_weights(arch, 101), Q8_0, arch, &base);
    adapter(arch, 102, &x);
    adapter(arch, 103, &y);
    let m = Model::load_with(&base, false).unwrap();
    Fix { files, base, x, y, m }
}

/// A model that was loaded with these adapters as its settings.
fn with_settings(f: &Fix, ads: &[(PathBuf, f32)]) -> Model {
    let mut m = Model::load_with(&f.base, false).unwrap();
    assert!(m.attach_lora(ads).is_empty());
    m
}

fn choice(m: &Model, ads: &[(&Path, f32)]) -> Choice {
    if ads.is_empty() {
        return Some(None);
    }
    Some(Some(Arc::new(LoraSet::new(ads.iter().map(|(p, s)| (m.read_adapter(p).unwrap(), *s)).collect()))))
}

/// One request on `sess` with its own choice of adapters.
fn ask(m: &Model, sess: &mut Session, c: &Choice, prompt: &[u32]) -> String {
    let greedy = Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None };
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    sess.set_adapters(c.clone());
    run(m, sess, prompt.to_vec(), 4, greedy, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    sess.set_adapters(None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    crate::native::norm_cached(out)
}

/// Tokens, logits and KV bytes.
fn same(a: &Session, b: &Session) -> bool {
    let rows = a.prefix_kv_rows().unwrap();
    a.tokens == b.tokens && bits(&a.logits).eq(bits(&b.logits)) && a.prefix_kv_export(&rows, a.tokens.len()) == b.prefix_kv_export(&rows, b.tokens.len())
}

/// `got` and `s` are what the same request gives on a session that never served another one.
fn as_fresh(m: &Model, c: &Choice, prompt: &[u32], got: &str, s: &Session, what: &str) {
    let mut fresh = m.new_session(CTX);
    let want = ask(m, &mut fresh, c, prompt);
    assert!(got == want && same(s, &fresh), "{what}: the answer is not the one of a fresh session");
}

/// The first 30 tokens of `prompt()` and another end.
fn second() -> Vec<u32> {
    let mut p = prompt()[..30].to_vec();
    p.extend([7, 8, 9, 10, 11, 12, 13, 14]);
    p
}

#[test]
fn a70_a_choice_gives_what_the_same_setting_gives() {
    for arch in ["qwen2", "llama"] {
        let f = fix(arch);
        let p = prompt();
        let sets: [&[(&Path, f32)]; 5] = [&[(&f.x, 1.0)], &[(&f.y, 1.0)], &[(&f.x, 0.5)], &[(&f.x, 1.0), (&f.y, 0.7)], &[]];
        let mut seen: Vec<Vec<u32>> = Vec::new();
        for set in sets {
            let ads: Vec<(PathBuf, f32)> = set.iter().map(|(p, s)| (p.to_path_buf(), *s)).collect();
            let loaded = with_settings(&f, &ads);
            let (mut a, mut b) = (loaded.new_session(CTX), f.m.new_session(CTX));
            let want = ask(&loaded, &mut a, &None, &p);
            let got = ask(&f.m, &mut b, &choice(&f.m, set), &p);
            assert!(got == want && same(&a, &b), "{arch} {set:?}: the choice differs from the setting");
            assert_eq!((a.lora_key, b.lora_key), (loaded.lora_key(), loaded.lora_key()), "{arch}: one key for one set");
            let l: Vec<u32> = bits(&b.logits).collect();
            assert!(!seen.contains(&l), "{arch} {set:?}: the adapters change nothing, the test proves nothing");
            seen.push(l);
        }
        // and the other way round: "none" on a model whose settings have one
        let loaded = with_settings(&f, &[(f.x.clone(), 1.0)]);
        let (mut a, mut b) = (f.m.new_session(CTX), loaded.new_session(CTX));
        assert!(ask(&f.m, &mut a, &None, &p) == ask(&loaded, &mut b, &Some(None), &p) && same(&a, &b), "{arch}: no adapter");
    }
}

/// The key goes into files that outlive the program: it must come from what the adapters are, not from the order they were loaded in.
#[test]
fn a70_the_key_comes_from_the_content_and_the_scale() {
    let f = fix("llama");
    let key = |ads: &[(&Path, f32)]| slot_set(&choice(&f.m, ads)).unwrap();
    let copy = f.files.path("copy.gguf");
    std::fs::copy(&f.x, &copy).unwrap();
    let x = key(&[(&f.x, 1.0)]);
    assert_ne!(x, 0);
    assert_eq!((key(&[(&f.x, 1.0)]), key(&[(&copy, 1.0)])), (x, x), "the same content is the same set, loaded again or from another place");
    assert_eq!(with_settings(&f, &[(f.x.clone(), 1.0)]).lora_key(), x);
    let all = [x, key(&[(&f.y, 1.0)]), key(&[(&f.x, 0.5)]), key(&[(&f.x, 1.0), (&f.y, 1.0)]), key(&[(&f.y, 1.0), (&f.x, 1.0)]), key(&[])];
    for (i, a) in all.iter().enumerate() {
        assert!(!all[..i].contains(a), "sets {i} and an earlier one have the same key: {all:?}");
    }
}

#[test]
fn a70_the_live_cache_never_crosses_sets() {
    let f = fix("qwen2");
    let (none, x, y, half) = (choice(&f.m, &[]), choice(&f.m, &[(&f.x, 1.0)]), choice(&f.m, &[(&f.y, 1.0)]), choice(&f.m, &[(&f.x, 0.5)]));
    for (name, a, b) in [("x, y", &x, &y), ("x, none", &x, &none), ("none, x", &none, &x), ("x, half of x", &x, &half), ("settings, x", &None, &x), ("x, x", &x, &x)] {
        let mut s = f.m.new_session(CTX);
        ask(&f.m, &mut s, a, &prompt());
        let got = ask(&f.m, &mut s, b, &second());
        as_fresh(&f.m, b, &second(), &got, &s, name);
    }
}

fn engine(f: &Fix, slots: usize) -> (NativeEngine, Arc<Loaded>) {
    let model = Model::load_with(&f.base, false).unwrap();
    let ctx = 400; // a chat template is long when every letter is a token
    let session = Arc::new(Mutex::new(model.new_session(ctx)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let slots = slots::Slots::new(&model, &session, ctx, 1, slots).unwrap();
    let l = Arc::new(Loaded { model, vision: None, audio: None, g4audio: None, session, pool, slots, gpu: None, note: String::new(), trie: Default::default(), draft: None, identity: None, adapters: Default::default(), expert_split: None, _trim: Default::default() });
    let e = NativeEngine::new(Paths::from_env());
    *e.state.lock().unwrap() = State::Ready(l.clone());
    (e, l)
}

fn pick(p: &Path, scale: f32) -> AdapterPick {
    AdapterPick { path: p.to_path_buf(), name: "n".into(), scale }
}

fn text(adapters: Option<Vec<AdapterPick>>) -> CompletionRequest {
    let sampling = SamplingOpts { adapters, ..Default::default() };
    CompletionRequest { prompt: "one two three four five six seven".into(), suffix: None, temperature: Some(0.0), max_tokens: Some(4), stop: vec![], sampling, max_prompt_tokens: None }
}

async fn done(mut s: ByteStream) {
    while let Some(Ok(_)) = s.next().await {}
}

fn logits(l: &Loaded) -> Vec<u32> {
    let s = l.session.lock().unwrap();
    bits(&s.logits).collect()
}

/// Through the engine: the choice of a request ends with it.
#[tokio::test]
async fn a70_the_next_request_is_back_to_the_settings() {
    let f = fix("llama");
    let (e, l) = engine(&f, 1);
    done(e.complete(text(None)).await.unwrap()).await;
    let plain = logits(&l);
    done(e.complete(text(Some(vec![pick(&f.x, 1.0)]))).await.unwrap()).await;
    let with_x = logits(&l);
    assert_ne!(plain, with_x, "the adapter was not applied");
    done(e.complete(text(None)).await.unwrap()).await;
    assert_eq!(logits(&l), plain, "a request without a word got the adapters of the one before");
    // a chat takes the same road
    let chat = |adapters| ChatRequest { messages: vec![ChatMsg { role: "user".into(), content: "hello".into() }], temperature: Some(0.0), max_tokens: Some(4), stop: vec![], sampling: SamplingOpts { adapters, ..Default::default() }, images: vec![], audios: vec![], constraint: None };
    done(e.chat(chat(None)).await.unwrap()).await;
    let plain = logits(&l);
    done(e.chat(chat(Some(vec![pick(&f.x, 1.0)]))).await.unwrap()).await;
    assert_ne!(logits(&l), plain);
    done(e.chat(chat(Some(vec![pick(&f.x, 0.0)]))).await.unwrap()).await;
    assert_eq!(logits(&l), plain, "scale 0 is no adapter");
    // one that cannot be used: an error of the request, never an answer without it
    let junk = f.files.path("junk.gguf");
    std::fs::write(&junk, b"nope").unwrap();
    let err = e.complete(text(Some(vec![pick(&junk, 1.0)]))).await.err().expect("refused");
    assert!(err.starts_with(engine::BAD_REQUEST), "{err}");
}

/// Both roads of the engine say the adapters of every request, so the cleaning of `with_slot` is a second lock: this test looks at it alone.
#[test]
fn a70_a_slot_starts_and_ends_without_the_choice_of_a_request() {
    let f = fix("llama");
    for slots in [1, 2] {
        let (_e, l) = engine(&f, slots);
        let x = choice(&l.model, &[(&f.x, 1.0)]);
        let (tx, _rx) = mpsc::channel::<Bytes>(1);
        let plain = l.model.lora_key_of(&l.session.lock().unwrap());
        l.with_slot(b"a", &tx, |s, _| {
            s.set_adapters(x.clone());
            assert_ne!(l.model.lora_key_of(s), plain, "the choice was not applied");
        })
        .unwrap();
        assert_eq!(l.model.lora_key_of(&l.session.lock().unwrap()), plain, "{slots} slots: the choice stayed after its request");
        // what a request that ended in a panic would leave behind
        l.session.lock().unwrap().set_adapters(x.clone());
        l.with_slot(b"a", &tx, |s, _| assert_eq!(l.model.lora_key_of(s), plain, "{slots} slots: a request started with the choice of another")).unwrap();
    }
}

#[test]
fn a70_the_slot_of_another_set_is_not_a_continuation() {
    let f = fix("llama");
    let key = slots::text_key("the same text", false);
    let of = |c: &Choice| slots::with_set(key.clone(), slot_set(c));
    let (none, x, y) = (of(&choice(&f.m, &[])), of(&choice(&f.m, &[(&f.x, 1.0)])), of(&choice(&f.m, &[(&f.y, 1.0)])));
    assert_eq!(of(&None), key, "without a choice the key is what it always was");
    assert!(none != key && x != key && x != y && x != none, "a slot key that does not say the adapters");
    assert_eq!(x, of(&choice(&f.m, &[(&f.x, 1.0)])), "the same set continues in its slot");
}

/// Two slots, the same start of the prompt: rows are shared only inside one set.
#[test]
fn a70_the_shared_start_stays_inside_its_set() {
    let f = fix("llama");
    let (none, x) = (choice(&f.m, &[]), choice(&f.m, &[(&f.x, 1.0)]));
    for (name, a, b, taken) in [("settings then x", &None, &x, 0), ("x then none", &x, &none, 0), ("x then x", &x, &x, 30)] {
        let all: Vec<_> = (0..2).map(|_| Arc::new(Mutex::new(f.m.new_session(CTX)))).collect();
        let board = prefix_share::Board::seat_all(&all);
        board.set_min_gain(4);
        ask(&f.m, &mut all[0].lock().unwrap(), a, &prompt());
        let mut s = all[1].lock().unwrap();
        let got = ask(&f.m, &mut s, b, &second());
        assert_eq!(board.taken.load(Ordering::Relaxed), taken, "{name}: rows taken from the other slot");
        as_fresh(&f.m, b, &second(), &got, &s, name);
    }
}

/// The state of a conversation on disk belongs to the set that computed it.
#[test]
fn a70_the_saved_conversation_stays_inside_its_set() {
    use crate::convstate as cs;
    use chacha20poly1305::{aead::KeyInit, ChaCha20Poly1305};
    let f = fix("qwen2");
    let (none, x) = (choice(&f.m, &[]), choice(&f.m, &[(&f.x, 1.0)]));
    for (i, (name, a, b)) in [("none then x", &none, &x), ("x then none", &x, &none), ("x then x", &x, &x)].into_iter().enumerate() {
        let dirs = [f.files.path(&format!("own{i}")), f.files.path(&format!("remote{i}"))];
        let active = || {
            let cipher = ChaCha20Poly1305::new_from_slice(&[1; 32]).unwrap();
            let t = cs::Ticket::new(dirs.clone(), false, "00112233445566ff", cipher, 1 << 30).unwrap().thresholds(8, 4);
            Arc::new(cs::Active::new(Arc::new(t), "m|1".to_string()))
        };
        let mut first = f.m.new_session(CTX);
        let guard = cs::enter(Some(active()));
        ask(&f.m, &mut first, a, &prompt());
        drop(guard);
        cs::flush(&dirs[0]);
        let mut p = first.tokens.clone();
        p.extend([9, 17, 33, 65, 129]);
        // what is on disk serves the set that wrote it and nobody else
        let key = |c: &Choice| slot_set(c).unwrap();
        let restored = cs::restore(&active(), &mut f.m.new_session(CTX), &p, key(b), &f.m.prefix_arch());
        assert_eq!(restored, if key(a) == key(b) { first.tokens.len() } else { 0 }, "{name}: tokens restored");
        let mut s = f.m.new_session(CTX);
        let guard = cs::enter(Some(active()));
        let got = ask(&f.m, &mut s, b, &p);
        drop(guard);
        cs::flush(&dirs[0]);
        as_fresh(&f.m, b, &p, &got, &s, name);
    }
}

/// The copy in memory of the conversation left behind.
#[test]
fn a70_the_copy_of_the_other_conversation_stays_inside_its_set() {
    let f = fix("llama");
    let (none, x) = (choice(&f.m, &[]), choice(&f.m, &[(&f.x, 1.0)]));
    let other: Vec<u32> = prompt().iter().rev().copied().collect();
    chat_stash::test_limits(Some(chat_stash::Limits { min_lost: 8, min_gain: 4, max_bytes: 1 << 20 }));
    for (name, third, back) in [("back under x", &x, false), ("back under none", &none, true)] {
        let mut s = f.m.new_session(CTX);
        ask(&f.m, &mut s, &none, &prompt());
        let got = ask(&f.m, &mut s, &x, &other); // the first conversation goes aside, with the key of its own set
        as_fresh(&f.m, &x, &other, &got, &s, "the second conversation");
        let got = ask(&f.m, &mut s, third, &second());
        assert_eq!(chat_stash::last_restored() > 0, back, "{name}: rows taken back");
        as_fresh(&f.m, third, &second(), &got, &s, name);
    }
    chat_stash::test_limits(None);
}

/// A request with adapters comes between two steps of the warm-up and leaves the same tokens, computed with its own set.
#[test]
fn a70_the_warm_up_stops_when_the_rows_are_of_another_set() {
    let f = fix("llama");
    let prefix: Vec<u32> = (0..300u32).map(|i| 4 + (i * 7 + i * i % 13) % 250).collect();
    let x = choice(&f.m, &[(&f.x, 1.0)]);
    let mut s = f.m.new_session(400);
    let mut steps = 0;
    let r = warm_prefix(
        &f.m,
        None,
        &prefix,
        |step| {
            steps += 1;
            if steps == 2 {
                let done = s.tokens.len();
                assert!(done > 0 && done < prefix.len());
                s.set_adapters(x.clone());
                f.m.forward_batch(&mut s, &prefix[..done], 0, false);
                s.lora_key = f.m.lora_key_of(&s);
                s.set_adapters(None);
            }
            step(&mut s)
        },
        &|| false,
    );
    assert!(matches!(r, Warm::Interrupted(n) if n > 0), "the warm-up went on over rows of another set: {r:?}");
}

/// Requests with different adapters in one decode pass: bit for bit what each one gets alone.
#[test]
fn a70_a_shared_pass_gives_each_row_its_own_adapters() {
    for arch in ["qwen2", "llama"] {
        let f = fix(arch);
        assert!(f.m.multi_supported());
        let sets = [choice(&f.m, &[(&f.x, 1.0)]), None, choice(&f.m, &[(&f.y, 1.0)]), choice(&f.m, &[(&f.x, 0.5)]), choice(&f.m, &[(&f.x, 1.0)])];
        let start = |i: usize| -> Vec<u32> { prompt()[..10 + i].to_vec() };
        let mk = |i: usize| {
            let mut s = f.m.new_session(CTX);
            s.set_adapters(sets[i].clone());
            f.m.forward_batch(&mut s, &start(i), 0, true);
            s
        };
        let mut shared: Vec<Session> = (0..sets.len()).map(mk).collect();
        let mut alone: Vec<Session> = (0..sets.len()).map(mk).collect();
        for step in 0..4usize {
            let tokens: Vec<u32> = (0..sets.len()).map(|i| (20 + 31 * i + 7 * step) as u32).collect();
            let pos: Vec<usize> = (0..sets.len()).map(|i| 10 + i + step).collect();
            let mut refs: Vec<&mut Session> = shared.iter_mut().collect();
            f.m.forward_multi(&mut refs, &tokens, &pos);
            for (i, a) in alone.iter_mut().enumerate() {
                f.m.forward(a, tokens[i], pos[i], true);
                assert!(bits(&a.logits).eq(bits(&shared[i].logits)), "{arch}: step {step}, row {i} differs from the request alone");
            }
        }
        for (i, (a, b)) in alone.iter().zip(&shared).enumerate() {
            let rows = a.prefix_kv_rows().unwrap();
            assert!(a.prefix_kv_export(&rows, 14 + i) == b.prefix_kv_export(&rows, 14 + i), "{arch}: KV cache of row {i}");
        }
    }
}

/// An adapter trained again under the same name is read again, and the kept ones have a limit.
#[test]
fn a70_a_changed_file_is_read_again_and_the_kept_ones_are_limited() {
    let f = fix("llama");
    let (_e, l) = engine(&f, 1);
    let key = |p: &Path| slot_set(&l.choose_adapters(Some(&[pick(p, 1.0)])).unwrap()).unwrap();
    let before = key(&f.x);
    assert_eq!((key(&f.x), l.adapters.len()), (before, 1), "kept in memory");
    adapter("llama", 999, &f.x);
    let later = std::time::SystemTime::now() + std::time::Duration::from_secs(5); // the clock of some file systems is coarse
    std::fs::OpenOptions::new().write(true).open(&f.x).unwrap().set_modified(later).unwrap();
    assert_ne!(key(&f.x), before, "the old content is still in use");
    assert_eq!(l.adapters.len(), 1, "the old one was let go");
    for i in 0..lora::MAX_ADAPTERS as u64 + 2 {
        let p = f.files.path(&format!("n{i}.gguf"));
        adapter("llama", 200 + i, &p);
        key(&p);
        assert!(l.adapters.len() <= lora::MAX_ADAPTERS);
    }
    // nothing chosen, or no adapter where there is none: the settings
    assert!(l.choose_adapters(None).unwrap().is_none() && l.choose_adapters(Some(&[])).unwrap().is_none());
    assert_eq!(l.choose_adapters(Some(&[pick(&f.files.path("gone.gguf"), 1.0)])).err().and_then(|e| crate::errcode::code_of(&e)).as_deref(), Some("err_lora_unreadable"));
}

/// Real files. `BURITI_TEST_MODEL` = a GGUF, `BURITI_TEST_LORA` = an adapter made for it. The choice gives the text of the setting, and the time to
/// change from one to the other without loading the model again.
#[test]
#[ignore]
fn a70_real_adapter_chosen_by_the_request() {
    let (base, ad) = (PathBuf::from(std::env::var("BURITI_TEST_MODEL").unwrap()), PathBuf::from(std::env::var("BURITI_TEST_LORA").unwrap()));
    let t0 = Instant::now();
    let mut m = Model::load(&base).unwrap();
    let plain_load = t0.elapsed();
    let q = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "What is the capital of Brazil?".into());
    let p = m.tok.chat_prompt_think(&[ChatMsg { role: "user".into(), content: q }], None, false);
    let ctx = p.len() + 64;
    let t0 = Instant::now();
    let c: Choice = Some(Some(Arc::new(LoraSet::new(vec![(m.read_adapter(&ad).unwrap(), 1.0)]))));
    let read = t0.elapsed();
    let mut s = m.new_session(ctx);
    let none = ask(&m, &mut s, &None, &p);
    let chosen = ask(&m, &mut s, &c, &p);
    let back = ask(&m, &mut s, &None, &p);
    assert_eq!(none, back, "the choice stayed");
    assert!(m.attach_lora(&[(ad, 1.0)]).is_empty());
    let mut fresh = m.new_session(ctx);
    let set = ask(&m, &mut fresh, &None, &p);
    let mut again = m.new_session(ctx);
    ask(&m, &mut again, &c, &p);
    assert!(chosen == set && same(&fresh, &again), "the choice differs from the setting");
    println!("model loaded in {plain_load:.2?}; adapter read in {read:.2?}, once; the answer changes: {}", chosen != none);
}
