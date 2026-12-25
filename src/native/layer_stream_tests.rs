//! Tests of `layer_stream.rs` (ROADMAP-PERFORMANCE P12, a56). Synthetic models and a FAKE operating system only: nothing here says anything about
//! speed, about the disk, or about a model larger than the RAM.
//!
//! Planted bugs (`BURITI_PLANT_A56_STREAM=n`, the lead runs them from the compiled test executable; ids 5 to 14 belong to `batchjob`, 15 to `lan`):
//!   1 a pinned layer is released            -> scheduler_prefetches_ahead_and_releases_behind (and the audit of every scheduler test)
//!   2 the window starts one streamed layer late -> scheduler_prefetches_ahead_and_releases_behind
//!   3 the layer about to run is released    -> scheduler_prefetches_ahead_and_releases_behind
//!   4 the planner forgets the window        -> the_plan_keeps_the_budget_and_is_the_longest_prefix
//!  20 nothing is ever released              -> scheduler_prefetches_ahead_and_releases_behind, scheduler_reads_each_streamed_layer_once_per_pass
//!  21 `auto_budget` keeps no reserve        -> auto_budget_keeps_a_reserve
//!  22 the loader repacks the streamed layers -> streaming_does_not_change_a_bit

use std::collections::BTreeSet;
use std::sync::{Arc, Mutex};

use super::super::golden_tests::{write_model, Gt};
use super::super::gpu_moe_kit::tmp_path;
use super::super::lora_tests::base_weights;
use super::super::Session;
use super::*;

const GIB: u64 = 1 << 30;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Ev {
    Pre(usize),
    Rel(usize),
    Compute(usize),
}

/// A fake OS: records every call, refuses nothing.
#[derive(Default)]
struct Fake {
    ev: Mutex<Vec<Ev>>,
}

impl Fake {
    fn events(&self) -> Vec<Ev> {
        self.ev.lock().unwrap().clone()
    }
    fn push(&self, e: Ev) {
        self.ev.lock().unwrap().push(e);
    }
}

impl Os for Fake {
    fn prefetch(&self, layer: usize, _ranges: &[(usize, usize)]) -> bool {
        self.push(Ev::Pre(layer));
        true
    }
    fn release(&self, layer: usize, _ranges: &[(usize, usize)]) {
        self.push(Ev::Rel(layer));
    }
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

// ------------------------------------------------------------------------------------------------ the switch

#[test]
fn the_setting_is_parsed_and_cleaned() {
    assert_eq!(parse_setting(""), Some(Mode::Off));
    assert_eq!(parse_setting("0"), Some(Mode::Off));
    assert_eq!(parse_setting(" Off "), Some(Mode::Off));
    assert_eq!(parse_setting("auto"), Some(Mode::Auto));
    assert_eq!(parse_setting(" AUTO"), Some(Mode::Auto));
    assert_eq!(parse_setting("12"), Some(Mode::Pinned(12)));
    assert_eq!(parse_setting("00"), Some(Mode::Off));
    assert_eq!(parse_setting("-3"), None);
    assert_eq!(parse_setting("many"), None);
    assert_eq!(parse_setting("123456"), None, "more than four digits is not a layer count");
    for (s, want) in [("auto", "auto"), ("7", "7"), ("0", "0"), ("", "0"), ("junk", "0"), ("AUTO ", "auto"), ("-1", "0")] {
        assert_eq!(clean_setting(s), want, "{s:?}");
        assert_eq!(clean_setting(want), want, "cleaning twice changes nothing");
    }
}

#[test]
fn auto_budget_keeps_a_reserve() {
    assert_eq!(auto_budget(0), 0);
    assert_eq!(auto_budget(GIB), 0, "below the reserve nothing is left");
    for free in [2 * GIB, 8 * GIB, 16 * GIB, 64 * GIB] {
        let b = auto_budget(free);
        assert!(b + 1536 * MB <= free, "free {free}: budget {b} leaves less than 1.5 GiB");
        assert!(b + free / 5 <= free, "free {free}: budget {b} leaves less than a fifth");
    }
    assert!(auto_budget(16 * GIB) > auto_budget(8 * GIB), "more free memory, more budget");
}

// ------------------------------------------------------------------------------------------------ the planner

fn sizes(seed: u64, n: usize) -> Vec<u64> {
    let mut s = seed;
    (0..n).map(|_| 1 + lcg(&mut s) % 1000).collect()
}

#[test]
fn the_plan_keeps_the_budget_and_is_the_longest_prefix() {
    let mut s = 12345u64;
    let mut fitting = 0;
    let mut not_fitting = 0;
    for case in 0..400u64 {
        let n = 1 + (lcg(&mut s) % 24) as usize;
        let lb = sizes(case + 1, n);
        let total: u64 = lb.iter().sum();
        let budget = lcg(&mut s) % (total + total / 5 + 1);
        let look = (lcg(&mut s) % 4) as usize;
        let p = plan_with(&lb, budget, look);
        let k = p.pinned.len();
        // a partition: a pinned prefix and the streamed rest
        assert_eq!(p.pinned, (0..k).collect::<Vec<_>>());
        assert_eq!(p.streamed, (k..n).collect::<Vec<_>>());
        assert_eq!(p.pinned_bytes + p.streamed_bytes, total);
        assert_eq!(p.pinned_bytes, lb[..k].iter().sum::<u64>());
        if total <= budget {
            assert!(p.streamed.is_empty() && p.fits && p.window_bytes == 0, "everything fits: nothing is streamed");
            continue;
        }
        assert_eq!(p.window_bytes, window_of(&lb, k, p.lookahead));
        if p.fits {
            fitting += 1;
            assert!(p.pinned_bytes + p.window_bytes <= budget, "case {case}: {} pinned + {} window exceed the budget {budget}", p.pinned_bytes, p.window_bytes);
            // the longest prefix: one more pinned layer would not fit
            if k + 1 < n {
                let more: u64 = lb[..k + 1].iter().sum();
                assert!(more + window_of(&lb, k + 1, look) > budget, "case {case}: a longer prefix fits");
            }
        } else {
            not_fitting += 1;
            assert!(p.pinned.is_empty(), "no layer is pinned when even the window does not fit");
            assert!(p.window_bytes > budget, "case {case}: it says it does not fit but it does");
        }
    }
    assert!(fitting > 20 && not_fitting > 5, "the cases cover both outcomes ({fitting}, {not_fitting})");
}

#[test]
fn the_plan_edges() {
    // nothing to do
    let p = plan_with(&[], 100, 1);
    assert!(p.pinned.is_empty() && p.streamed.is_empty() && p.fits);
    // the window is (lookahead + 1) times the largest streamed layer (never more layers than there are)
    let lb = [100u64, 100, 100, 400, 100];
    assert_eq!(window_of(&lb, 3, 1), 800, "two layers left: twice the largest");
    assert_eq!(window_of(&lb, 0, 1), 800);
    assert_eq!(window_of(&lb, 0, 0), 400);
    assert_eq!(window_of(&lb, 4, 3), 100, "one layer left: one layer");
    // the fixed plan
    let f = plan_fixed(&lb, 2, 1);
    assert_eq!((f.pinned.clone(), f.streamed.clone(), f.lookahead, f.pinned_bytes), (vec![0, 1], vec![2, 3, 4], 1, 200));
    let all = plan_fixed(&lb, 9, 1);
    assert!(all.streamed.is_empty() && all.lookahead == 0, "more than the layers there are: all pinned, no read-ahead");
    assert_eq!(plan_with(&lb, 0, 9).lookahead, MAX_LOOKAHEAD, "the read-ahead is bounded");
}

#[test]
fn the_decision_says_why_it_is_off() {
    let lb = [100u64; 8];
    let off = |m, free, mapped, moe| match decide(m, &lb, free, mapped, moe, 1) {
        Decision::Off(w) => w,
        Decision::On { .. } => "on",
    };
    assert!(off(Mode::Off, 0, true, false).contains("setting"));
    assert!(off(Mode::Pinned(2), 0, false, false).contains("held in memory"));
    assert!(off(Mode::Pinned(2), 0, true, true).contains("BURITI_MOE"));
    assert!(off(Mode::Pinned(8), 0, true, false).contains("every layer"));
    assert!(off(Mode::Pinned(9), 0, true, false).contains("every layer"));
    assert!(off(Mode::Auto, 64 * GIB, true, false).contains("fit"), "plenty of memory: nothing to stream");
    assert_eq!(decide(Mode::Pinned(2), &[], 0, true, false, 1), Decision::Off("there are no layer weights to stream"));
    assert_eq!(decide(Mode::Pinned(2), &[0, 0], 0, true, false, 1), Decision::Off("there are no layer weights to stream"));
    match decide(Mode::Pinned(3), &lb, 0, true, false, 1) {
        Decision::On { plan, budget } => assert_eq!((plan.pinned.len(), plan.streamed.len(), budget), (3, 5, None)),
        d => panic!("{d:?}"),
    }
    // auto: the free memory decides; layers of 2 GiB each, 6 GiB free -> budget 6 - 1.5 = 4.5 GiB
    let big = [2 * GIB; 8];
    match decide(Mode::Auto, &big, 6 * GIB, true, false, 1) {
        Decision::On { plan, budget } => {
            assert_eq!(budget, Some(auto_budget(6 * GIB)));
            assert!(plan.pinned_bytes + plan.window_bytes <= budget.unwrap());
            assert!(!plan.streamed.is_empty());
        }
        d => panic!("{d:?}"),
    }
}

#[test]
fn the_estimate_is_the_larger_of_compute_and_disk() {
    let near = |a: Option<f64>, b: f64| assert!((a.unwrap() - b).abs() < 1e-6, "{a:?} vs {b}");
    // 8 GB at 3000 MB/s: 2.67 s, the NVMe example of the roadmap, computed
    near(pass_seconds(8_000_000_000, 3000.0, 0.5), 8.0e9 / 3.0e9);
    near(pass_seconds(1_000_000, 1000.0, 2.0), 2.0); // compute bound
    near(pass_seconds(0, 100.0, 0.0), 0.0);
    assert_eq!(pass_seconds(1, 0.0, 1.0), None);
    assert_eq!(pass_seconds(1, f64::NAN, 1.0), None);
    assert_eq!(pass_seconds(1, 100.0, -1.0), None);
    // one pass for a hundred tokens: the disk is divided by the batch
    near(seconds_per_token(8_000_000_000, 3000.0, 0.01, 1), 8.0e9 / 3.0e9);
    near(seconds_per_token(8_000_000_000, 3000.0, 0.001, 100), 8.0e9 / 3.0e9 / 100.0); // disk bound: the read is shared by 100 tokens
    near(seconds_per_token(8_000_000_000, 3000.0, 0.05, 100), 0.05); // compute bound: batching cannot beat the processor
    near(seconds_per_token(8_000_000_000, 3000.0, 0.0, 400), 8.0e9 / 3.0e9 / 400.0);
    near(seconds_per_token(8_000_000_000, 3000.0, 0.01, 0), 8.0e9 / 3.0e9); // zero rows count as one
}

#[test]
fn the_log_line_and_the_route_say_what_runs_and_what_does_not() {
    let lb = [10_000_000u64; 10];
    let plan = plan_fixed(&lb, 4, 1);
    let line = describe(&plan, None, "setting stream_layers", 10);
    assert!(line.starts_with("[native] layer streaming: ON"), "{line}");
    assert!(line.contains("4 of 10 layers pinned") && line.contains("6 streamed"), "{line}");
    assert!(line.contains("NOT repacked") && line.contains("does not lock memory") && line.contains("has not been measured"), "{line}");
    let j = live_on(&plan, Some(123 * MB), "setting stream_layers", Mode::Auto, 10);
    assert_eq!((j["active"].as_bool(), j["pinned"].as_u64(), j["streamed"].as_u64(), j["layers"].as_u64()), (Some(true), Some(4), Some(6), Some(10)));
    assert_eq!(j["streamed_bytes"].as_u64(), Some(60_000_000));
    assert_eq!(j["repack_streamed"].as_bool(), Some(false));
    assert!(j["not"].as_str().unwrap().contains("does not lock memory"));
    assert_eq!(j["floor_seconds_per_pass"]["hdd_100_mb_s"].as_f64(), Some(0.6));
    let off = live_off(Mode::Pinned(3), "test", "the model is held in memory");
    assert_eq!((off["active"].as_bool(), off["mode"].as_str()), (Some(false), Some("pinned")));
    let unbudgeted = describe(&plan_with(&[1_000_000_000; 4], 0, 1), Some(0), "test", 4);
    assert!(unbudgeted.contains("least memory possible"), "{unbudgeted}");
}

// ------------------------------------------------------------------------------------------------ the scheduler

/// Runs `passes` passes of the layers through the scheduler with a fake OS: every layer begins, then "computes" (an event).
fn drive(lb: &[u64], budget: u64, look: usize, passes: usize) -> (Plan, Vec<Ev>, Counters) {
    let plan = plan_with(lb, budget, look);
    let ranges: Vec<Vec<(usize, usize)>> = (0..lb.len()).map(|i| vec![(i * 1000, lb[i] as usize)]).collect();
    let mut s = Sched::new(&plan, ranges);
    let os = Fake::default();
    for _ in 0..passes {
        for li in 0..lb.len() {
            s.begin_layer(li, &os);
            os.push(Ev::Compute(li));
        }
    }
    (plan, os.events(), s.counters)
}

/// The rules of the scheduler, checked over the recorded events.
fn audit(plan: &Plan, lb: &[u64], evs: &[Ev]) {
    let streamed: BTreeSet<usize> = plan.streamed.iter().copied().collect();
    let mut res: BTreeSet<usize> = BTreeSet::new();
    let mut used: BTreeSet<usize> = BTreeSet::new();
    let (mut peak, mut peak_bytes) = (0usize, 0u64);
    for (t, e) in evs.iter().enumerate() {
        match e {
            Ev::Pre(l) => {
                assert!(streamed.contains(l), "event {t}: the pinned layer {l} was prefetched");
                assert!(res.insert(*l), "event {t}: layer {l} prefetched twice without a release");
                used.remove(l);
            }
            Ev::Rel(l) => {
                assert!(streamed.contains(l), "event {t}: the pinned layer {l} was released");
                assert!(res.remove(l), "event {t}: layer {l} released but not resident");
                assert!(used.contains(l), "event {t}: layer {l} released before it was computed");
            }
            Ev::Compute(l) => {
                if streamed.contains(l) {
                    assert!(res.contains(l), "event {t}: layer {l} computed while not resident");
                    used.insert(*l);
                    // the NEXT streamed layer (cyclic) is already being read while this one is computed
                    if plan.lookahead >= 1 && plan.streamed.len() > 1 {
                        let at = plan.streamed.iter().position(|x| x == l).unwrap();
                        let next = plan.streamed[(at + 1) % plan.streamed.len()];
                        assert!(res.contains(&next), "event {t}: layer {next} was not prefetched while layer {l} is computed");
                    }
                }
            }
        }
        peak = peak.max(res.len());
        peak_bytes = peak_bytes.max(res.iter().map(|&i| lb[i]).sum());
    }
    assert!(peak <= plan.lookahead + 1, "{peak} streamed layers resident at once, the window is {}", plan.lookahead + 1);
    assert!(peak_bytes <= plan.window_bytes, "{peak_bytes} bytes resident, the window is {}", plan.window_bytes);
}

#[test]
fn scheduler_prefetches_ahead_and_releases_behind() {
    // 12 layers of 100 bytes, budget for 3 pinned plus a window of 2 (lookahead 1), and the same with lookahead 2
    for (look, pinned) in [(1usize, 3usize), (2, 2), (0, 3)] {
        let lb = vec![100u64; 12];
        let budget = (pinned as u64 + look as u64 + 1) * 100;
        let (plan, evs, c) = drive(&lb, budget, look, 3);
        assert_eq!((plan.pinned.len(), plan.lookahead), (pinned, look), "look {look}");
        audit(&plan, &lb, &evs);
        assert!(c.prefetch_calls > 0 && c.release_calls > 0, "look {look}: something was read and something given back");
        assert_eq!(c.failed, 0);
        assert!(c.peak_resident <= look + 1);
        // the pinned layers are never touched, after the first pass either
        assert!(!evs.iter().any(|e| matches!(e, Ev::Pre(l) | Ev::Rel(l) if *l < pinned)));
    }
    // layers of different sizes
    let lb = sizes(7, 14);
    let (plan, evs, _) = drive(&lb, lb.iter().sum::<u64>() / 2, 1, 4);
    assert!(!plan.streamed.is_empty());
    audit(&plan, &lb, &evs);
    // the layer is read before it is needed: layer k of the first pass is prefetched by the begin of the layer before it (or the first begin)
    let lb = vec![100u64; 8];
    let (plan, evs, _) = drive(&lb, 400, 1, 1);
    let first_stream = plan.streamed[0];
    let at_pre = evs.iter().position(|e| *e == Ev::Pre(first_stream)).unwrap();
    let at_compute = evs.iter().position(|e| *e == Ev::Compute(first_stream)).unwrap();
    assert!(at_pre < at_compute);
    let second = plan.streamed[1];
    assert!(evs.iter().position(|e| *e == Ev::Pre(second)).unwrap() < at_compute, "the second streamed layer is requested before the first one is computed");
}

#[test]
fn scheduler_reads_each_streamed_layer_once_per_pass() {
    for look in 0..=2usize {
        let lb = vec![100u64; 10];
        let budget = (2 + look as u64 + 1) * 100;
        let (plan, _, c2) = drive(&lb, budget, look, 2);
        let (_, _, c3) = drive(&lb, budget, look, 3);
        let s = plan.streamed.len() as u64;
        assert!(s as usize >= look + 2);
        assert_eq!(c3.prefetch_calls - c2.prefetch_calls, s, "look {look}: a steady pass reads every streamed layer once");
        assert_eq!(c3.release_calls - c2.release_calls, s, "look {look}: and gives every one back once");
        assert_eq!(c3.prefetch_bytes - c2.prefetch_bytes, s * 100);
        assert_eq!(c3.begins - c2.begins, 10);
    }
}

#[test]
fn scheduler_small_windows_and_stage_placeholders() {
    // every streamed layer fits in the window: read once, never given back
    let lb = vec![100u64; 4];
    let (plan, evs, c) = drive(&lb, 0, 3, 5);
    assert_eq!(plan.streamed.len(), 4);
    audit(&plan, &lb, &evs);
    assert_eq!((c.prefetch_calls, c.release_calls), (4, 0));
    // nothing streamed: the scheduler does nothing at all
    let (plan, evs, c) = drive(&lb, 1000, 1, 3);
    assert!(plan.streamed.is_empty() && evs.iter().all(|e| matches!(e, Ev::Compute(_))));
    assert_eq!((c.prefetch_calls, c.release_calls), (0, 0));
    // a layer number past the end (a loop model index) is ignored
    let mut s = Sched::new(&plan_with(&lb, 0, 1), vec![vec![(0, 10)]; 4]);
    let os = Fake::default();
    s.begin_layer(99, &os);
    assert!(os.events().is_empty());
    // layers without weights (pipeline stage placeholders) are scheduled like any other and cost nothing
    let lb = [0u64, 0, 100, 100, 100, 100, 0];
    let (plan, evs, _) = drive(&lb, 150, 1, 3);
    audit(&plan, &lb, &evs);
}

// ------------------------------------------------------------------------------------------------ with a model

const PROMPT: [u32; 12] = [72, 101, 108, 108, 111, 32, 119, 111, 114, 108, 100, 33];

fn argmax(l: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &v) in l.iter().enumerate() {
        if v > l[best] {
            best = i;
        }
    }
    best as u32
}

fn push(out: &mut Vec<u32>, s: &Session) {
    out.extend(s.logits.iter().map(|x| x.to_bits()));
}

/// Token by token prefill, batched prefill (two pieces), six greedy steps and three `forward_multi` steps of two sessions: the bits of every
/// logits vector. (The three layer loops that call the hook.)
fn run(m: &Model) -> Vec<u32> {
    let mut out = Vec::new();
    let mut s = m.new_session(64);
    for (i, &t) in PROMPT.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == PROMPT.len());
    }
    push(&mut out, &s);
    let mut b = m.new_session(64);
    m.forward_batch(&mut b, &PROMPT[..7], 0, false);
    m.forward_batch(&mut b, &PROMPT[7..], 7, true);
    push(&mut out, &b);
    for pos in PROMPT.len()..PROMPT.len() + 6 {
        let t = argmax(&s.logits);
        m.forward(&mut s, t, pos, true);
        push(&mut out, &s);
    }
    if m.multi_supported() {
        let mut a = m.new_session(64);
        let mut c = m.new_session(64);
        m.forward_batch(&mut a, &PROMPT[..5], 0, true);
        m.forward_batch(&mut c, &PROMPT[3..9], 0, true);
        push(&mut out, &a);
        push(&mut out, &c);
        let (mut pa, mut pc) = (5usize, 6usize);
        for _ in 0..3 {
            let (ta, tc) = (argmax(&a.logits), argmax(&c.logits));
            {
                let mut ss = [&mut a, &mut c];
                m.forward_multi(&mut ss, &[ta, tc], &[pa, pc]);
            }
            pa += 1;
            pc += 1;
            push(&mut out, &a);
            push(&mut out, &c);
        }
    }
    out
}

fn load(path: &std::path::Path, repack: bool, cfg: Option<TestCfg>) -> Model {
    TEST_CFG.with(|t| *t.borrow_mut() = cfg);
    let m = Model::load_with(path, repack);
    TEST_CFG.with(|t| *t.borrow_mut() = None);
    m.unwrap()
}

fn cfg(mode: Mode, free: u64, lookahead: usize, os: Option<Arc<Fake>>) -> Option<TestCfg> {
    Some(TestCfg { mode, free, lookahead, os: os.map(|f| f as Arc<dyn Os>) })
}

fn repacked(m: &Model, layer: usize) -> usize {
    let l = &m.layers[layer];
    [&l.wq, &l.wk, &l.wv, &l.wo, &l.w_gate, &l.w_up, &l.w_down].iter().filter(|t| t.rep.is_some()).count()
}

/// The hints and the plain kernels change no bit: the same weights are multiplied by the same kernels.
///  * hints only (nothing repacked): identical to the run without streaming;
///  * everything streamed with repack ON: nothing is repacked, so identical to the run with the repack off;
///  * pinned layers repacked and streamed ones plain: identical to the same load with a fake OS that does nothing (the hints change no bit).
#[test]
fn streaming_does_not_change_a_bit() {
    let path = tmp_path("layerstream");
    write_model(&base_weights("llama", 7), Gt::Q8_0, false, "llama", &path);
    let plain = run(&load(&path, false, None));

    // 1. one pinned layer, one streamed, a fake OS, no repack: what was hinted is what the plan says
    let fake = Arc::new(Fake::default());
    let m = load(&path, false, cfg(Mode::Pinned(1), 0, 0, Some(fake.clone())));
    let st = m.stream_state().expect("streaming is on");
    assert_eq!((st.plan.pinned.clone(), st.plan.streamed.clone()), (vec![0], vec![1]));
    assert_eq!(run(&m), plain, "pinned 1, fake OS");
    assert_eq!(fake.events(), vec![Ev::Pre(0), Ev::Pre(1)], "the pinned layer is hinted once at load, the streamed one at its first use, nothing is ever released");

    // 2. everything streamed, a window of one layer, the REAL operating system: a prefetch and a release at every layer of every pass
    let m = load(&path, false, cfg(Mode::Auto, 0, 0, None));
    let st = m.stream_state().expect("streaming is on");
    assert!(!st.plan.fits && st.plan.pinned.is_empty() && st.plan.streamed == vec![0, 1]);
    assert_eq!(run(&m), plain, "all streamed, real OS");
    let c = m.stream_state().unwrap().counters();
    assert!(c.begins > 20 && c.begins % 2 == 0, "{c:?}");
    assert_eq!(c.prefetch_calls, c.begins, "a window of one layer: every layer is read when it starts");
    assert_eq!(c.release_calls, c.begins - 1, "and the one before it is given back");
    #[cfg(any(windows, target_os = "linux", target_os = "macos"))]
    assert_eq!(c.failed, 0, "the OS refused a hint");

    // 3. repack on, everything streamed: nothing is repacked, the output is that of the run without repack
    let m = load(&path, true, cfg(Mode::Auto, 0, 1, None));
    assert_eq!((repacked(&m, 0), repacked(&m, 1)), (0, 0), "streamed layers are read straight from the file");
    assert_eq!(run(&m), plain, "repack on, all streamed");

    // 4. repack on, layer 0 pinned (repacked as usual), layer 1 streamed (plain): the real OS and the fake one give the same bits
    let reference = load(&path, true, None);
    let was = repacked(&reference, 0) + repacked(&reference, 1);
    let m_real = load(&path, true, cfg(Mode::Pinned(1), 0, 0, None));
    let m_fake = load(&path, true, cfg(Mode::Pinned(1), 0, 0, Some(Arc::new(Fake::default()))));
    assert_eq!(repacked(&m_real, 1), 0, "the streamed layer is not repacked");
    assert_eq!(repacked(&m_real, 0), repacked(&reference, 0), "the pinned layer is repacked exactly as without streaming");
    if was == 0 {
        eprintln!("note: this machine repacks nothing in the synthetic model, so the repack part of this test proves nothing here");
    }
    assert_eq!(run(&m_real), run(&m_fake), "repack on, pinned 1: real OS against fake OS");
    std::fs::remove_file(&path).ok();
}

#[test]
fn streaming_is_off_without_a_configuration_and_for_models_in_memory() {
    let path = tmp_path("layerstream-off");
    write_model(&base_weights("llama", 3), Gt::Q8_0, false, "llama", &path);
    let m = load(&path, false, None);
    assert!(m.stream_state().is_none(), "off by default: no state, no hook cost");
    // Mode::Off in a test configuration is off too, and a count of layers that covers the model leaves nothing to stream
    assert!(load(&path, false, cfg(Mode::Off, 0, 1, None)).stream_state().is_none());
    assert!(load(&path, false, cfg(Mode::Pinned(2), 0, 1, None)).stream_state().is_none());
    assert!(load(&path, false, cfg(Mode::Auto, 1 << 40, 1, None)).stream_state().is_none(), "plenty of memory");
    std::fs::remove_file(&path).ok();
}
