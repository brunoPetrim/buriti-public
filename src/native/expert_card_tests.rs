//! The experts on the card inside the engine (`expert_card.rs`, a72). A stand-in for the card does the arithmetic of the processor, so that everything around it can be
//! compared bit for bit; the shaders are checked on the software adapter against the float product of the same bytes. The run on the real OLMoE file is in
//! `expert_start_tests.rs`. Every planted bug `BURITI_PLANT_A72_EXPERT=<n>` must fail in one of the `a72_expert_*` tests.

use std::sync::atomic::{AtomicUsize, Ordering::SeqCst};
use std::sync::Arc;

use super::super::gpu_moe_kit::{tmp_path, write_moe, Gt, MoeSpec, QkNorm};
use super::super::super::{run, spec, Kind, Sampling, Stops};
use super::*;

std::thread_local! {
    /// How often `experts_here` ran on this thread.
    pub(super) static HERE: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

fn model_of(sp: &MoeSpec) -> Model {
    let path = tmp_path("a72-expert");
    write_moe(sp, &path);
    let m = Model::load_with(&path, true).unwrap();
    std::fs::remove_file(&path).ok(); // Windows keeps a mapped file; the folder is the temporary one
    m
}

fn spec_of(ty: Gt) -> MoeSpec {
    MoeSpec { nu: 5, ..MoeSpec::small(Gt::Q8_0, ty, ty, QkNorm::Off) }
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Does {
    Good,
    Error,
    NotFinite,
    Short,
}

#[derive(Default)]
struct Seen2 {
    calls: AtomicUsize,
    /// calls in which the processor did its share inside `meanwhile`
    beside: AtomicUsize,
}

/// A card that computes with the code of the processor and does `then` from call number `from` on.
struct Fake {
    m: Arc<Model>,
    from: usize,
    then: Does,
    seen: Arc<Seen2>,
}

impl Side for Fake {
    fn run(&self, layer: usize, ids: &[usize], h: &[f32], meanwhile: &mut dyn FnMut()) -> Result<Vec<f32>, String> {
        let n = self.seen.calls.fetch_add(1, SeqCst);
        let before = HERE.with(|c| c.get());
        meanwhile();
        if HERE.with(|c| c.get()) > before {
            self.seen.beside.fetch_add(1, SeqCst);
        }
        let does = if n >= self.from { self.then } else { Does::Good };
        if does == Does::Error {
            return Err("the device was lost".into());
        }
        let picks: Vec<(usize, f32)> = ids.iter().map(|&e| (e, 1.0)).collect();
        let mut v: Vec<f32> = self.m.experts_here(self.m.layers[layer].moe.as_ref().unwrap(), &picks, h).into_iter().flat_map(|p| p.1).collect();
        match does {
            Does::NotFinite => v[3] = f32::NAN,
            Does::Short => {
                v.pop();
            }
            _ => {}
        }
        Ok(v)
    }
}

/// Half of the experts of every layer on the card (the even ones), at most `most` picks.
fn fake_card(m: &Arc<Model>, most: usize, from: usize, then: Does) -> (Arc<Card>, Arc<Seen2>) {
    let place = Placement { layers: vec![(0..m.cfg.n_expert).step_by(2).collect(); m.cfg.n_layer], bytes: 1 };
    let seen = Arc::new(Seen2::default());
    let side = Fake { m: m.clone(), from, then, seen: seen.clone() };
    (Arc::new(Card::new(place, most, m.cfg.n_layer, m.cfg.n_expert, Box::new(side))), seen)
}

const TOKENS: [u32; 10] = [5, 90, 17, 200, 44, 45, 131, 9, 77, 240];

/// The bits of the logits after every token, and the cache.
fn feed(m: &Model, card: Option<Arc<Card>>) -> (Vec<Vec<u32>>, Vec<Vec<u16>>) {
    let mut s = m.new_session(64);
    s.expert_card = card;
    let mut out = Vec::new();
    for (i, &t) in TOKENS.iter().enumerate() {
        m.forward(&mut s, t, i, true);
        out.push(s.logits.iter().map(|x| x.to_bits()).collect());
    }
    let (k, v) = s.kv();
    (out, k.iter().chain(v).cloned().collect())
}

/// Plants 4 (the processor waits for the card) and 12 (a token counted for the wrong layer).
#[test]
fn a72_expert_card_with_the_same_arithmetic_changes_no_bit() {
    for norm in [true, false] {
        let mut m = model_of(&spec_of(Gt::Q8_0));
        m.cfg.moe_norm = norm;
        let m = Arc::new(m);
        m.expert_split_support().expect("the shared path");
        let plain = feed(&m, None);
        for most in [1, 2, 5] {
            let (card, seen) = fake_card(&m, most, usize::MAX, Does::Good);
            let count = {
                let _g = expert_load::test_guard();
                expert_load::set_enabled(true);
                assert_eq!(feed(&m, Some(card.clone())), plain, "renormalised {norm}, at most {most} on the card");
                expert_load::snapshot()
            };
            let (n, e) = (m.cfg.n_layer, m.cfg.n_expert);
            assert_eq!(expert_load::matrix(&card.load(), n, e), expert_load::matrix(&count, n, e), "what the card counted is what the router chose");
            let calls = seen.calls.load(SeqCst);
            assert!(calls > 0 && card.on(), "no pick was on the card");
            // five picks of eight experts and four of them on the card: the processor always has one of its own
            assert_eq!(seen.beside.load(SeqCst), calls, "the processor works while the card does");
            for (hits, all) in card.served() {
                assert_eq!(all, (TOKENS.len() * 5) as u64);
                assert!(hits > 0 && hits <= (TOKENS.len() * most) as u64, "{hits} of {all}");
            }
        }
    }
}

/// Plants 1 (it stays in use), 2 (zeros instead of the missing experts) and 3 (a NaN is taken).
#[test]
fn a72_expert_card_that_fails_leaves_the_answer_of_the_processor() {
    let m = Arc::new(model_of(&spec_of(Gt::Q4_0)));
    let plain = feed(&m, None);
    for does in [Does::Error, Does::NotFinite, Does::Short] {
        for from in [0, 7] {
            let (card, seen) = fake_card(&m, 5, from, does);
            assert_eq!(feed(&m, Some(card.clone())), plain, "{does:?} at call {from}");
            assert!(!card.on(), "{does:?}: a card that failed is not used again");
            assert_eq!(seen.calls.load(SeqCst), from + 1, "{does:?}: it was asked again");
            assert!(card.why_off().is_some_and(|w| w.starts_with("layer ")));
            assert!(!card.fail("another request"), "only the first failure is written to the log");
        }
    }
}

#[test]
fn a72_expert_card_without_a_hit_is_not_asked() {
    let m = Arc::new(model_of(&spec_of(Gt::Q8_0)));
    let seen = Arc::new(Seen2::default());
    let side = Fake { m: m.clone(), from: 0, then: Does::Error, seen: seen.clone() };
    let card = Arc::new(Card::new(Placement::default(), 5, m.cfg.n_layer, m.cfg.n_expert, Box::new(side)));
    assert_eq!(feed(&m, Some(card.clone())), feed(&m, None));
    assert!(card.on() && seen.calls.load(SeqCst) == 0);
}

/// Plants 5 (layer after layer) and 6 (no limit).
#[test]
fn a72_expert_fixed_order_gives_every_layer_its_share() {
    let p = fill(Placement::default(), 4, &[10, 10, 10], 70);
    assert_eq!(p, Placement { layers: vec![vec![0, 1, 2], vec![0, 1], vec![0, 1]], bytes: 70 });
    assert_eq!(fill(Placement::default(), 4, &[10, 0, 10], 25).layers, vec![vec![0], vec![], vec![0]], "a layer without a size gets nothing");
    // what is there stays, and the list stays sorted
    let have = Placement { layers: vec![vec![3], vec![1]], bytes: 20 };
    assert_eq!(fill(have, 4, &[10, 10], 45), Placement { layers: vec![vec![0, 3], vec![0, 1]], bytes: 40 });
    assert_eq!(fill(Placement::default(), 2, &[10], 9).bytes, 0);
}

/// Plant 11: the saved states must tell the arithmetic apart.
#[test]
fn a72_expert_saved_states_know_the_places() {
    let m = Arc::new(model_of(&spec_of(Gt::Q8_0)));
    let mut s = m.new_session(32);
    assert_eq!(state_arch("a/1".into(), &s), "a/1", "without a card the name is the old one");
    let mut names = std::collections::HashSet::new();
    for most in [1, 2] {
        s.expert_card = Some(fake_card(&m, most, 0, Does::Good).0);
        names.insert(state_arch("a/1".into(), &s));
    }
    let seen = Arc::new(Seen2::default());
    let side = Fake { m: m.clone(), from: 0, then: Does::Good, seen };
    s.expert_card = Some(Arc::new(Card::new(Placement { layers: vec![vec![1], vec![]], bytes: 1 }, 1, 2, 8, Box::new(side))));
    names.insert(state_arch("a/1".into(), &s));
    names.insert("a/1".into());
    assert_eq!(names.len(), 4, "{names:?}");
}

fn answer(m: &Model, s: &mut Session, prompt: &[u32], n: usize) -> String {
    let (tx, mut rx) = tokio::sync::mpsc::channel::<axum::body::Bytes>(4096);
    let greedy = Sampling { temperature: 0.0, top_k: 0, top_p: 1.0, min_p: 0.0, repeat_penalty: 1.0, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None };
    run(m, s, prompt.to_vec(), n, greedy, &Stops { texts: &[], ids: &[], suffix: None }, Kind::Text, &tx, None, None, None);
    drop(tx);
    let mut out = String::new();
    while let Ok(b) = rx.try_recv() {
        out.push_str(&String::from_utf8_lossy(&b));
    }
    out
}

/// Plant 7: drafts are off with the card and on without it, and the answer of a whole request is the same either way when the arithmetic is the same.
#[test]
fn a72_expert_card_and_drafts_do_not_mix() {
    let m = Arc::new(model_of(&spec_of(Gt::Q8_0)));
    let prompt: Vec<u32> = TOKENS.to_vec();
    spec::test_force(Some(false));
    let mut s = m.new_session(128);
    answer(&m, &mut s, &prompt, 24);
    let truth = s.tokens.clone();
    assert!(truth.len() > prompt.len() + 4, "the synthetic model stopped too early for this test");
    spec::test_force(Some(true));
    spec::test_script(Some((truth.clone(), 0)));
    let mut s = m.new_session(128);
    answer(&m, &mut s, &prompt, 24);
    let without = spec::last_stats().drafts;
    let mut s = m.new_session(128);
    let (card, seen) = fake_card(&m, 2, usize::MAX, Does::Good);
    s.expert_card = Some(card);
    answer(&m, &mut s, &prompt, 24);
    let with = spec::last_stats().drafts;
    spec::test_script(None);
    spec::test_force(None);
    assert!(without > 0, "the script did not draft: the test shows nothing");
    assert_eq!(with, 0, "a draft was verified although the card is in use");
    assert!(seen.calls.load(SeqCst) > 0);
    assert_eq!(s.tokens, truth);
}

/// One load, one text: the same question on a new session and on the session that still holds the answer, and the strict end of an answer.
#[test]
fn a72_expert_same_question_same_text_within_a_load() {
    let m = Arc::new(model_of(&spec_of(Gt::Q8_0)));
    let (card, _) = fake_card(&m, 3, usize::MAX, Does::Good);
    let mut s = m.new_session(128);
    s.expert_card = Some(card.clone());
    let first = answer(&m, &mut s, &TOKENS, 20);
    let kept = s.tokens.clone();
    let _again = answer(&m, &mut s, &TOKENS, 20);
    assert_eq!(s.tokens, kept, "asked again on the same session");
    let mut t = m.new_session(128);
    t.expert_card = Some(card);
    answer(&m, &mut t, &TOKENS, 20);
    assert_eq!(t.tokens, kept, "asked in a new conversation");
    assert!(!first.is_empty());
    keep_only_the_prompt(&mut s, TOKENS.len());
    assert_eq!(s.tokens, TOKENS);
}

#[test]
fn a72_expert_share_by_hand() {
    // 8 used: 5 on the card take max(1.0, 0.9) = 1.0 ms, the processor alone 2.4 ms
    let one = ExpertMs { cpu: 0.3, card: 0.2 };
    assert_eq!(share(one, 0.3, 8), 5);
    assert_eq!(share(one, 1.27, 8), 5, "2.27 is under 95% of 2.4");
    assert_eq!(share(one, 1.29, 8), 0, "2.29 is not");
    assert_eq!(share(ExpertMs { cpu: 0.3, card: 5.0 }, 0.0, 8), 0, "a slow card");
}

#[test]
fn a72_expert_only_the_shared_path_is_accepted() {
    let mut m = model_of(&spec_of(Gt::Q8_0));
    assert!(m.expert_split_support().is_ok());
    let per = m.expert_bytes();
    assert!(per.len() == 2 && per[0] == per[1] && per[0] > (3 * 96 * 64) as u64, "{per:?}");
    m.gguf.meta.insert("general.architecture".into(), Value::S("mellum".into()));
    assert!(m.expert_split_support().is_err());
    m.cfg.n_expert = 0;
    assert!(m.expert_split_support().is_err());
}

/// The shaders on the software adapter (WARP or lavapipe). Plant 9 (the outputs in the opposite order).
///
/// The bounds. One expert against the float product of the same bytes: `CARD_TOL`, both are float. A whole layer against the processor: in F16 both are float
/// again, so `CARD_TOL`; in Q8_0 and Q4_0 the processor rounds the activations to int8 (a step of 1/127 of the largest value of a block, so an error of at most
/// 0.4% of it per value, three products in a row), and 5% of the largest output is several times what that can
/// give. A swapped or missing expert is caught by the first bound, which looks at every expert alone.
#[cfg(feature = "gpu")]
#[test]
fn a72_expert_software_card_agrees_with_the_processor() {
    use crate::gpu::device::{test_gpu_lock, GpuDevice};
    use crate::gpu::expert::CardExperts;
    let _one = test_gpu_lock();
    let dev = match GpuDevice::open(&crate::gpu::select::AdapterSelector::Software) {
        Ok(d) => Arc::new(d),
        Err(e) => return println!("SKIP: no software adapter: {e}"),
    };
    for (ty, tol) in [(Gt::F16, CARD_TOL), (Gt::Q8_0, 0.05), (Gt::Q4_0, 0.05)] {
        let m = model_of(&spec_of(ty));
        let place = Placement { layers: vec![vec![0, 1, 3, 4, 6], vec![1, 2, 5, 7]], bytes: 0 };
        let side = CardExperts::new(dev.clone(), &m.expert_sources(&place), m.cfg.n_expert_used).unwrap_or_else(|e| panic!("{ty:?}: {e}"));
        assert!(side.bytes >= m.expert_bytes()[0] * 9, "{ty:?}: the plan of the memory must not be above what is taken: {}", side.bytes);
        m.expert_check(&side, &place).unwrap_or_else(|e| panic!("{ty:?}: {e}"));
        let h = sample_input(m.cfg.n_embd);
        let mm = &m.gguf.mmap[..];
        let mut inside = 0;
        for ids in [vec![6, 0, 3], vec![4], vec![0, 1, 3, 4, 6]] {
            let got = side.run(0, &ids, &h, &mut || inside += 1).unwrap();
            for (&e, g) in ids.iter().zip(got.chunks_exact(h.len())) {
                let want = m.expert_float(mm, &m.layers[0].moe.as_ref().unwrap().experts[e], &h);
                assert!(far_from(g, &want).unwrap() <= CARD_TOL, "{ty:?}: expert {e} of {ids:?}");
            }
        }
        assert_eq!(inside, 3);
        assert!(side.run(1, &[0], &h, &mut || {}).is_err(), "an expert that is not there");
        assert!(side.run(0, &[], &h, &mut || {}).is_err());
        assert!(side.run(1, &[1], &h, &mut || {}).is_ok(), "a wrong question does not break the card");

        let card = Card::new(place, 3, m.cfg.n_layer, m.cfg.n_expert, Box::new(side));
        for (li, l) in m.layers.iter().enumerate() {
            let moe = l.moe.as_ref().unwrap();
            for seed in 0..8 {
                let h = crate::gpu::pack::gen_x(m.cfg.n_embd, 720 + seed);
                let (mut want, mut got) = (vec![0.0f32; h.len()], vec![0.0f32; h.len()]);
                m.moe_token(moe, &h, &mut want);
                m.moe_token_card(&card, li, moe, &h, &mut got);
                let off = far_from(&got, &want).unwrap();
                assert!(off <= tol, "{ty:?}: layer {li}, input {seed}: off by {off}");
            }
        }
        assert!(card.on() && card.served().iter().all(|s| s.0 > 0), "{ty:?}: {:?}", card.why_off());
        let (ns, n) = card.spent();
        assert!(ns > 0 && n > 0, "{ty:?}: the time of the layers that ask the card is added for the judge ({ns} ns, {n} picks)");
    }
}
