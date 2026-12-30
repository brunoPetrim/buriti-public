//! Several requests at once (D92): what comes out must be IDENTICAL to the same requests run one at a time, prefix reuse must
//! still find its slot, and cancel and stop must never hang. Every wait has a deadline.
//!
//! A request is held in its slot on purpose by not reading its stream: the engine stops at the full channel (64 chunks).

use std::{
    future::Future,
    time::{Duration, Instant},
};

use futures_util::StreamExt;

use super::*;

const CTX: usize = 512;
/// Long enough to fill the channel and stay blocked.
const LONG: u32 = 150;

fn model_path() -> Option<std::path::PathBuf> {
    let path = std::env::var("BURITI_TEST_MODEL").unwrap_or_else(|_| format!("{}/buriti-data/models/qwen2.5-0.5b-instruct-q4_k_m.gguf", env!("CARGO_MANIFEST_DIR")));
    let p = std::path::PathBuf::from(path);
    if !p.exists() {
        eprintln!("modelo de teste ausente, pulando: {}", p.display());
        return None;
    }
    Some(p)
}

fn engine_with_slots(path: &std::path::Path, n: usize) -> (NativeEngine, Arc<Loaded>) {
    let model = Model::load(path).expect("carregar modelo");
    let session = Arc::new(Mutex::new(model.new_session(CTX)));
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    let slots = slots::Slots::new(&model, &session, CTX, 2, n).unwrap();
    assert_eq!(slots.count(), n);
    let main = Arc::new(Loaded { model, vision: None, audio: None, g4audio: None, session, pool, slots, gpu: None, note: String::new(), trie: Default::default(), draft: None, identity: None, adapters: Default::default(), expert_split: None, _trim: Default::default() });
    let e = NativeEngine::new(Paths::from_env());
    *e.state.lock().unwrap() = State::Ready(main.clone());
    (e, main)
}

#[derive(Clone)]
enum Req {
    Chat(&'static str, f32, u32),
    Text(String, u32),
    Fim(&'static str, &'static str, u32),
}

async fn send(e: &NativeEngine, r: &Req) -> ByteStream {
    match r.clone() {
        Req::Chat(q, temperature, max) => {
            let sampling = SamplingOpts { seed: Some(1234), ..Default::default() };
            e.chat(ChatRequest { messages: vec![ChatMsg { role: "user".into(), content: q.into() }], temperature: Some(temperature), max_tokens: Some(max), stop: vec![], sampling, images: vec![], audios: vec![], constraint: None }).await.unwrap()
        }
        Req::Text(p, max) => e.complete(CompletionRequest { prompt: p, suffix: None, temperature: Some(0.0), max_tokens: Some(max), stop: vec![], sampling: Default::default(), max_prompt_tokens: None }).await.unwrap(),
        Req::Fim(p, s, max) => e.complete(CompletionRequest { prompt: p.into(), suffix: Some(s.into()), temperature: Some(0.0), max_tokens: Some(max), stop: vec![], sampling: Default::default(), max_prompt_tokens: None }).await.unwrap(),
    }
}

async fn drain(mut s: ByteStream) -> String {
    let mut out = String::new();
    while let Some(Ok(b)) = s.next().await {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    out
}

async fn within<T>(secs: u64, what: &str, f: impl Future<Output = T>) -> T {
    tokio::time::timeout(Duration::from_secs(secs), f).await.unwrap_or_else(|_| panic!("passou do prazo: {what}"))
}

async fn until(what: &str, mut f: impl FnMut() -> bool) {
    within(60, what, async {
        while !f() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
}

fn counting() -> Req {
    Req::Text("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,".into(), LONG)
}

fn requests() -> Vec<Req> {
    let code: String = (0..8).map(|i| format!("fn item_{i}(x: u32) -> u32 {{ x * {} }}\n", i + 2)).collect();
    vec![
        Req::Chat("Name three colors.", 0.0, 12),
        Req::Text(code, 12),
        Req::Chat("Tell me a short story about a river.", 0.9, 16), // sampling with a fixed seed
        Req::Fim("fn add(a: u32, b: u32) -> u32 {\n    ", "\n}\n", 10),
        Req::Text("The capital of France is".into(), 8),
        Req::Chat("Name three colors.", 0.0, 12), // the same as the first one
    ]
}

/// The baseline: one slot, one request after the other.
async fn one_at_a_time(path: &std::path::Path, reqs: &[Req]) -> Vec<String> {
    let (e, _) = engine_with_slots(path, 1);
    let mut out = Vec::new();
    for r in reqs {
        out.push(within(180, "baseline", drain(send(&e, r).await)).await);
    }
    out
}

#[tokio::test]
async fn concurrent_outputs_are_identical_to_one_at_a_time() {
    let Some(p) = model_path() else { return };
    let reqs = requests();
    let want = one_at_a_time(&p, &reqs).await;
    assert!(want.iter().all(|o| o.contains("[DONE]") && o.contains("\"usage\"")), "{want:?}");
    for n in [2, 3] {
        let (e, main) = engine_with_slots(&p, n);
        // watch how many slots were busy at the same time: without overlap the test would prove nothing
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let watcher = {
            let (main, stop) = (main.clone(), stop.clone());
            std::thread::spawn(move || {
                let mut max = 0;
                while !stop.load(Ordering::SeqCst) {
                    max = max.max(main.slots.busy_count());
                    std::thread::sleep(Duration::from_millis(1));
                }
                max
            })
        };
        // two rounds, so that the second one reuses (or evicts) caches left by the first
        for round in 0..2 {
            let mut streams = Vec::new();
            for r in &reqs {
                streams.push(drain(send(&e, r).await));
            }
            let got = within(300, "concurrent round", futures_util::future::join_all(streams)).await;
            for (i, (g, w)) in got.iter().zip(&want).enumerate() {
                assert_eq!(g, w, "{n} slots, round {round}, request {i}: differs from the same request run alone");
            }
        }
        stop.store(true, Ordering::SeqCst);
        assert_eq!(watcher.join().unwrap(), n, "the requests did not really run together");
        assert_eq!((main.slots.busy_count(), main.slots.waiting()), (0, 0));
    }
}

#[tokio::test]
async fn a_short_request_does_not_wait_for_a_long_one() {
    let Some(p) = model_path() else { return };
    let short = Req::Chat("Say hello.", 0.0, 6);
    let want = one_at_a_time(&p, &[counting(), short.clone()]).await;

    // control, one slot: while the long request holds it, the short one cannot even start
    let (e, _) = engine_with_slots(&p, 1);
    let long = send(&e, &counting()).await;
    tokio::time::sleep(Duration::from_secs(1)).await;
    let mut queued = send(&e, &short).await;
    assert!(tokio::time::timeout(Duration::from_secs(3), queued.next()).await.is_err(), "with one slot the second request must wait");
    drop(long);
    within(120, "short after long", drain(queued)).await;

    let (e, main) = engine_with_slots(&p, 2);
    let long = send(&e, &counting()).await;
    until("the long request to take a slot", || main.slots.busy_count() == 1).await;
    let got = within(120, "short request behind a held slot", drain(send(&e, &short).await)).await;
    assert_eq!(main.slots.busy_count(), 1, "the long request should still be running");
    assert_eq!(got, want[1]);
    assert_eq!(within(180, "long request", drain(long)).await, want[0]);
}

/// Tokens of a slot's cache and the bytes of its KV.
fn snap(s: &Mutex<Session>) -> (Vec<u32>, Vec<Vec<u16>>, Vec<Vec<u16>>) {
    let s = s.lock().unwrap();
    let (k, v) = s.kv();
    let n = s.tokens.len() * (k[0].len() / s.ctx());
    (s.tokens.clone(), k.iter().map(|x| x[..n].to_vec()).collect(), v.iter().map(|x| x[..n].to_vec()).collect())
}

fn turn(messages: &[(&str, &str)]) -> ChatRequest {
    let messages = messages.iter().map(|(r, c)| ChatMsg { role: (*r).into(), content: (*c).into() }).collect();
    ChatRequest { messages, temperature: Some(0.0), max_tokens: Some(8), stop: vec![], sampling: Default::default(), images: vec![], audios: vec![], constraint: None }
}

#[tokio::test]
async fn each_conversation_keeps_its_own_slot_and_reuses_its_prefix() {
    let Some(p) = model_path() else { return };
    let (e, main) = engine_with_slots(&p, 2);
    let a1 = [("user", "My favorite fruit is the buriti. Remember it.")];
    let b1 = [("user", "Write one line of Rust code.")];
    let a2 = [a1[0], ("assistant", "Noted."), ("user", "What is my favorite fruit?")];
    within(120, "a1", drain(e.chat(turn(&a1)).await.unwrap())).await;
    within(120, "b1", drain(e.chat(turn(&b1)).await.unwrap())).await;
    let second = main.slots.extra_session(1);
    let (slot_a, slot_b) = (snap(&main.session), snap(second));
    assert!(!slot_a.0.is_empty() && !slot_b.0.is_empty(), "the unrelated conversation should have taken the unused slot");

    let a2_out = within(120, "a2", drain(e.chat(turn(&a2)).await.unwrap())).await;
    assert_eq!(snap(second), slot_b, "the next turn of A went to B's slot and threw its cache away");
    let after = snap(&main.session);
    let prompt = main.model.tok.chat_prompt(&turn(&a2).messages);
    assert_eq!(&after.0[..prompt.len()], &prompt[..], "A's slot should now hold the whole second turn");
    // and reuse changes nothing: the same turn on a fresh engine gives the same bytes
    let (fresh, _) = engine_with_slots(&p, 1);
    assert_eq!(a2_out, within(120, "a2 alone", drain(fresh.chat(turn(&a2)).await.unwrap())).await);
}

#[tokio::test]
async fn a_cancelled_request_frees_its_slot_and_the_newer_one_reuses_it() {
    let Some(p) = model_path() else { return };
    let (e, main) = engine_with_slots(&p, 2);
    within(120, "chat", drain(e.chat(turn(&[("user", "Hello there.")])).await.unwrap())).await;
    let chat_cache = snap(&main.session);
    // "autocomplete": the editor drops the old request and sends the text with one more keystroke
    let old = send(&e, &counting()).await;
    until("the completion to take the other slot", || main.slots.busy_count() == 1).await;
    drop(old);
    let newer = Req::Text("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13,".into(), 6);
    within(120, "newer completion", drain(send(&e, &newer).await)).await;
    assert_eq!(snap(&main.session), chat_cache, "the newer completion should wait for the cancelled one, not evict the chat");
    assert_eq!(main.slots.busy_count(), 0);
}

#[tokio::test]
async fn a_waiting_request_whose_client_leaves_never_runs() {
    let Some(p) = model_path() else { return };
    let (e, main) = engine_with_slots(&p, 2);
    let a = send(&e, &counting()).await;
    let b = send(&e, &Req::Text("A, B, C, D, E, F, G, H,".into(), LONG)).await;
    until("both slots busy", || main.slots.busy_count() == 2).await;
    let third = send(&e, &Req::Chat("Never computed.", 0.0, 4)).await;
    until("the third to queue", || main.slots.waiting() == 1).await;
    drop(third);
    until("the dead request to leave the queue", || main.slots.waiting() == 0).await;
    assert_eq!(main.slots.busy_count(), 2, "it must not have taken a slot");
    drop((a, b));
    until("the slots to be freed", || main.slots.busy_count() == 0).await;
    let after = within(120, "next request", drain(send(&e, &Req::Chat("Still alive?", 0.0, 4)).await)).await;
    assert!(after.contains("[DONE]"));
}

#[tokio::test]
async fn stopping_while_requests_run_and_wait_ends_all_of_them() {
    let Some(p) = model_path() else { return };
    let (e, main) = engine_with_slots(&p, 2);
    let mut open = vec![send(&e, &counting()).await, send(&e, &counting()).await];
    until("both slots busy", || main.slots.busy_count() == 2).await;
    open.push(send(&e, &Req::Chat("Waiting in line.", 0.0, 4)).await);
    until("the third to queue", || main.slots.waiting() == 1).await;
    within(10, "stop", e.stop()).await;
    assert!(e.chat(turn(&[("user", "x")])).await.is_err(), "a stopped engine takes no new request");
    let outs = within(300, "requests in flight after stop", futures_util::future::join_all(open.into_iter().map(drain))).await;
    assert!(outs.iter().all(|o| o.contains("[DONE]")));
    assert_eq!((main.slots.busy_count(), main.slots.waiting()), (0, 0));
}

/// Measurement (ignored): what several slots give and cost, interleaving 1 and 2 slots in the same process.
/// `BURITI_TEST_MODEL=... cargo test bench_parallel_slots -- --ignored --nocapture`
#[tokio::test]
#[ignore = "measurement: needs a model and a rested machine"]
async fn bench_parallel_slots() {
    let Some(p) = model_path() else { return };
    let threads = crate::parallel::cpu_threads();
    let engines: Vec<(NativeEngine, Arc<Loaded>)> = [1usize, 2]
        .iter()
        .map(|&n| {
            let model = Model::load(&p).expect("carregar modelo");
            let session = Arc::new(Mutex::new(model.new_session(CTX)));
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
            let slots = slots::Slots::new(&model, &session, CTX, threads, n).unwrap();
            let main = Arc::new(Loaded { model, vision: None, audio: None, g4audio: None, session, pool, slots, gpu: None, note: String::new(), trie: Default::default(), draft: None, identity: None, adapters: Default::default(), expert_split: None, _trim: Default::default() });
            let e = NativeEngine::new(Paths::from_env());
            *e.state.lock().unwrap() = State::Ready(main.clone());
            (e, main)
        })
        .collect();
    let forget = |main: &Loaded| {
        main.session.lock().unwrap().tokens.clear();
        if main.slots.count() > 1 {
            main.slots.extra_session(1).lock().unwrap().tokens.clear();
        }
    };
    let long = Req::Text("1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12,".into(), 120);
    let short = Req::Chat("Say hello.", 0.0, 8);
    let secs = |t: Instant| t.elapsed().as_secs_f64();
    eprintln!("{threads} threads per slot pool, model {}", p.display());
    for round in 0..4 {
        for (e, main) in &engines {
            let n = main.slots.count();
            forget(main);
            let t = Instant::now();
            within(300, "short alone", drain(send(e, &short).await)).await;
            let alone = secs(t);
            forget(main);
            let t = Instant::now();
            within(300, "long alone", drain(send(e, &long).await)).await;
            let long_alone = secs(t);

            forget(main);
            let t0 = Instant::now();
            let a = drain(send(e, &long).await);
            let b = async {
                tokio::time::sleep(Duration::from_millis(500)).await;
                let t = Instant::now();
                drain(send(e, &short).await).await;
                secs(t)
            };
            let (long_done, behind) = within(600, "long + short", async {
                tokio::join!(
                    async {
                        a.await;
                        secs(t0)
                    },
                    b
                )
            })
            .await;

            forget(main);
            let t = Instant::now();
            let (x, y) = (send(e, &long).await, send(e, &long).await);
            within(600, "two long", async { tokio::join!(drain(x), drain(y)) }).await;
            let two = secs(t);
            eprintln!("round {round}, {n} slot(s): short alone {alone:.2}s, long alone {long_alone:.2}s | short sent behind a long one {behind:.2}s (that long one took {long_done:.2}s) | two long ones together {two:.2}s");
        }
    }
}
