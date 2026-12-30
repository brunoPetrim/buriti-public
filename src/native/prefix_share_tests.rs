//! Shared start of the prompt between slots, and the memory of slots at rest (ROADMAP 115). Small synthetic models.
use std::{sync::mpsc as std_mpsc, time::Duration};

use super::super::model::lora_tests::*;
use super::super::*;
use super::{common, Board, Turn};

const CTX: usize = 128;
const SAME: usize = 60;

fn model(arch: &str) -> Model {
    let files = Files::new("share");
    let p = files.path("m.gguf");
    write_base(&base_weights(arch, 7), Q8_0, arch, &p);
    Model::load_with(&p, false).unwrap()
}

fn go(model: &Model, sess: &mut Session, prompt: &[u32]) -> String {
    let greedy = Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None };
    let (tx, mut rx) = mpsc::channel::<Bytes>(256);
    run(model, sess, prompt.to_vec(), 6, greedy, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    crate::native::norm_cached(out)
}

/// `SAME` common tokens, then a tail that differs from its first token on.
fn ask(i: u32) -> Vec<u32> {
    let mut p: Vec<u32> = (0..SAME as u32).map(|k| 4 + (k * 7 + (k * k) % 11) % 250).collect();
    p.extend((0..5).map(|k| 20 + i * 17 + k * 3));
    p
}

fn sessions(m: &Model, n: usize) -> (Vec<Arc<Mutex<Session>>>, Arc<Board>) {
    let all: Vec<_> = (0..n).map(|_| Arc::new(Mutex::new(m.new_session(CTX)))).collect();
    let board = Board::seat_all(&all);
    board.set_min_gain(4);
    (all, board)
}

/// Text, tokens, logits and KV bytes of the session equal those of a session that nobody shares with.
fn same_as_alone(m: &Model, got: &str, s: &Session, prompt: &[u32]) {
    let mut alone = m.new_session(CTX);
    assert_eq!(got, go(m, &mut alone, prompt), "the text changed");
    let rows = alone.prefix_kv_rows().unwrap();
    assert!(s.tokens == alone.tokens && bits(&s.logits).eq(bits(&alone.logits)), "tokens or logits changed");
    assert!(s.prefix_kv_export(&rows, s.tokens.len()) == alone.prefix_kv_export(&rows, alone.tokens.len()), "the KV cache changed");
}

fn within<T: Send + 'static>(what: &str, f: impl FnOnce() -> T + Send + 'static) -> T {
    let (tx, rx) = std_mpsc::channel();
    std::thread::spawn(move || tx.send(f()));
    rx.recv_timeout(Duration::from_secs(20)).unwrap_or_else(|_| panic!("{what}: failed or never ended"))
}

fn together(m: Model, n: usize) {
    let m = Arc::new(m);
    let (all, board) = sessions(&m, n);
    let threads: Vec<_> = (0..n)
        .map(|i| {
            let (m, s) = (m.clone(), all[i].clone());
            std::thread::spawn(move || go(&m, &mut s.lock().unwrap(), &ask(i as u32)))
        })
        .collect();
    let texts: Vec<String> = within("the requests", move || threads.into_iter().map(|t| t.join().unwrap()).collect());
    for (i, t) in texts.iter().enumerate() {
        same_as_alone(&m, t, &all[i].lock().unwrap(), &ask(i as u32));
    }
    assert_eq!(board.taken.load(Ordering::Relaxed), (n - 1) * SAME, "the common start should be computed once");
}

#[test]
fn a69_requests_together_compute_the_common_start_once_and_nothing_changes() {
    for arch in ["qwen2", "llama"] {
        together(model(arch), 4);
    }
}

#[test]
fn a69_the_same_with_the_8_bit_cache() {
    let m = model_hd32("llama");
    assert!(m.set_kv_type("q8_0"));
    together(m, 4);
}

#[test]
fn a70_kvq4_the_same_with_the_4_bit_cache() {
    let m = model_hd32("llama");
    assert!(m.set_kv_type("q4_0"));
    together(m, 4);
}

#[test]
fn a69_a_session_at_rest_gives_its_rows() {
    let m = model("llama");
    let (all, board) = sessions(&m, 2);
    go(&m, &mut all[0].lock().unwrap(), &ask(0));
    let t = go(&m, &mut all[1].lock().unwrap(), &ask(1));
    same_as_alone(&m, &t, &all[1].lock().unwrap(), &ask(1));
    assert_eq!(board.taken.load(Ordering::Relaxed), SAME);
    // what the session already has is not taken again, and a different text takes nothing
    go(&m, &mut all[1].lock().unwrap(), &ask(1));
    let other: Vec<u32> = ask(1).iter().rev().copied().collect();
    let t = go(&m, &mut all[1].lock().unwrap(), &other);
    same_as_alone(&m, &t, &all[1].lock().unwrap(), &other);
    assert_eq!(board.taken.load(Ordering::Relaxed), SAME);
}

/// Requests that share less than the longest copy get the right part of it.
#[test]
fn a69_one_copy_serves_requests_that_share_different_lengths() {
    let m = Arc::new(model("qwen2"));
    let (all, board) = sessions(&m, 3);
    let short = |i: u32| -> Vec<u32> { ask(0)[..40].iter().copied().chain((0..6).map(|k| 200 + i + k)).collect() };
    let mut first = all[0].lock().unwrap();
    let turn = Turn::begin(&mut first, &ask(0), 0, &|| false).unwrap();
    let threads: Vec<_> = [ask(1), short(1)]
        .into_iter()
        .enumerate()
        .map(|(i, p)| {
            let (m, s) = (m.clone(), all[i + 1].clone());
            std::thread::spawn(move || go(&m, &mut s.lock().unwrap(), &p))
        })
        .collect();
    let t0 = Instant::now();
    while board.state().running[0].as_ref().unwrap().wants.len() < 2 {
        assert!(t0.elapsed() < Duration::from_secs(20), "nobody waits for the first request");
        std::thread::sleep(Duration::from_millis(2));
    }
    turn.progress(&first); // nothing computed yet: nothing may be given
    m.forward_batch(&mut first, &ask(0)[..64], 0, true);
    first.tokens = ask(0)[..64].to_vec();
    turn.progress(&first);
    let texts: Vec<String> = within("the two that wait", move || threads.into_iter().map(|t| t.join().unwrap()).collect());
    same_as_alone(&m, &texts[0], &all[1].lock().unwrap(), &ask(1));
    same_as_alone(&m, &texts[1], &all[2].lock().unwrap(), &short(1));
    assert_eq!(board.taken.load(Ordering::Relaxed), 60 + 40);
    assert!(board.state().running[0].as_ref().unwrap().copy.is_none(), "the copy must go with the last one that waited");
}

/// The other request ends without having computed enough (its client left): the one that waits goes on by itself.
#[test]
fn a69_a_request_that_ends_early_does_not_hold_the_one_that_waits() {
    let m = Arc::new(model("llama"));
    let (all, board) = sessions(&m, 2);
    let mut first = all[0].lock().unwrap();
    let turn = Turn::begin(&mut first, &ask(0), 0, &|| false).unwrap();
    let (m2, s) = (m.clone(), all[1].clone());
    let waiting = std::thread::spawn(move || go(&m2, &mut s.lock().unwrap(), &ask(1)));
    let t0 = Instant::now();
    while board.state().running[0].as_ref().unwrap().wants.is_empty() {
        assert!(t0.elapsed() < Duration::from_secs(20), "nobody waits for the first request");
        std::thread::sleep(Duration::from_millis(2));
    }
    drop(turn);
    drop(first);
    let t = within("the request that waited", move || waiting.join().unwrap());
    same_as_alone(&m, &t, &all[1].lock().unwrap(), &ask(1));
    assert_eq!(board.taken.load(Ordering::Relaxed), 0);
}

#[test]
fn a69_another_adapter_set_is_never_waited_for_and_a_client_that_left_stops_the_wait() {
    let m = model("llama");
    let (all, board) = sessions(&m, 2);
    let (mut a, mut b) = (all[0].lock().unwrap(), all[1].lock().unwrap());
    let _first = Turn::begin(&mut a, &ask(0), 7, &|| false).unwrap();
    let asked = std::cell::Cell::new(0);
    let left = || {
        asked.set(asked.get() + 1);
        true
    };
    drop(Turn::begin(&mut b, &ask(1), 0, &left));
    assert_eq!(asked.get(), 0, "it waited for a request with another adapter set");
    drop(Turn::begin(&mut b, &ask(1), 7, &left));
    assert_eq!(asked.get(), 1, "the wait must end when the client leaves");
    assert!(board.state().running[0].as_ref().unwrap().wants.is_empty());
    assert_eq!(common(&ask(0), &ask(1)), SAME);
}

/// ROADMAP 115: an extra slot takes memory at its first request and gives it back after a while; the answers do not change.
#[test]
fn a69_an_extra_slot_has_memory_only_while_it_is_used() {
    let model = model("llama");
    let session = Arc::new(Mutex::new(model.new_session(CTX)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let slots = slots::Slots::new(&model, &session, CTX, 1, 2).unwrap();
    let l = Loaded { model, vision: None, audio: None, g4audio: None, session, pool, slots, gpu: None, note: String::new(), trie: Default::default(), draft: None, identity: None, adapters: Default::default(), expert_split: None, _trim: Default::default() };
    let held = || l.slots.extra_session(1).lock().unwrap().kv_bytes();
    assert_eq!(held(), 0, "no request yet, no memory");
    let (tx, _rx) = mpsc::channel::<Bytes>(1);
    let second = |p: &[u32]| {
        // the first slot is busy, so this one takes the extra slot
        l.with_slot(b"a", &tx, |_, _| {
            let busy_kept = l.slots.release_idle(Duration::ZERO) == 0 && l.slots.busy_count() == 1;
            assert!(busy_kept, "nothing to give back yet");
            l.with_slot(b"b", &tx, |s, _| {
                assert_eq!(l.slots.release_idle(Duration::ZERO), 0, "a busy slot was emptied");
                assert_eq!(l.slots.busy_count(), 2);
                assert!(!s.hollow, "a request got a session without memory");
                go(&l.model, s, p)
            })
        })
        .flatten()
        .unwrap()
    };
    let t = second(&ask(1));
    let full = held();
    assert!(full > 0);
    same_as_alone(&l.model, &t, &l.slots.extra_session(1).lock().unwrap(), &ask(1));
    // taken and not locked yet: the lock does not protect the session at this moment, only the mark does
    let emptied = l.with_slot(b"a", &tx, |_, _| l.slots.reserved(&tx, || l.slots.release_idle(Duration::ZERO)).unwrap()).unwrap();
    assert_eq!((emptied, held()), (0, full), "a slot that was just taken was emptied");
    assert_eq!(l.slots.release_idle(Duration::from_secs(3600)), 0, "too soon");
    assert_eq!(l.slots.release_idle(Duration::ZERO), 1);
    assert_eq!(held(), 0, "the memory was not given back");
    assert_eq!(l.slots.release_idle(Duration::ZERO), 0, "once is enough");
    let t = second(&ask(2));
    assert_eq!(held(), full);
    same_as_alone(&l.model, &t, &l.slots.extra_session(1).lock().unwrap(), &ask(2));
}
