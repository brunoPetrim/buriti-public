//! Tests of the step "speed" (A68-MEASURE) with a fake runner: no process, no model, no GPU. Each planted bug of `plant` (1 to 10) is caught here.

use super::*;
use std::collections::HashMap;

fn tok(k: &str, lp: f64, other: &str, other_lp: f64) -> Tok {
    Tok { k: k.into(), lp, top: vec![(k.into(), lp), (other.into(), other_lp)] }
}

/// Three tokens; `last` is the third one ("c" is the answer of the plain configuration).
fn text(last: &str, gap: f64) -> Vec<Tok> {
    let other = if last == "c" { "d" } else { "c" };
    vec![tok("a", -0.1, "x", -3.0), tok("b", -0.2, "x", -3.0), tok(last, -0.5, other, -0.5 - gap)]
}

fn sample(prefill: f64, gen: f64) -> Sample {
    Sample { load_s: 1.0, prompt_tokens: 500, prefill: Some(prefill), gen: Some(gen), tokens: text("c", 1.0), on_gpu: hooks::OnGpu::No, notes: vec![] }
}

fn facts_all() -> Facts {
    Facts { macos: true, logical: 8, physical: Some(6), perf: Some(4), default_threads: 8, vnni: true, avx512: true, gpu: true, layers: Some(24), llama: true, draft: true }
}

fn plain_facts() -> Facts {
    Facts { macos: false, logical: 4, physical: Some(2), perf: None, default_threads: 4, vnni: false, avx512: false, gpu: false, layers: None, llama: false, draft: false }
}

/// A drive with these runs: (configuration, sample), in this order.
fn driven(runs: Vec<(usize, Sample)>, kept: usize) -> Drive {
    Drive { runs: runs.into_iter().map(|(cfg, sample)| Run { cfg, sample }).collect(), kept, rounds: 2, ..Default::default() }
}

/// Two rounds of the plain configuration (at `p` tokens a second) around one other configuration.
fn against(p: [f64; 4], other: Sample) -> Drive {
    driven(vec![(0, sample(p[0], p[0])), (1, other.clone()), (0, sample(p[1], p[1])), (0, sample(p[2], p[2])), (1, other), (0, sample(p[3], p[3]))], 2)
}

fn two(c: Config) -> Vec<Config> {
    vec![Config::new("default"), c]
}

// ------------------------------------------------------------------------------------------------ the configurations

/// Fails with `BURITI_PLANT_A68_MEASURE=8`.
#[test]
fn a68_the_same_number_of_threads_is_measured_once() {
    let (v, skipped) = configs(&plain_facts());
    let threads: Vec<u32> = v.iter().map(|c| c.threads).filter(|&n| n > 0).collect();
    assert_eq!(threads, [2], "4 is the default already");
    assert!(skipped.iter().any(|s| s.contains("= 4: already measured")), "{skipped:?}");
    let (v, _) = configs(&facts_all());
    assert_eq!(v.iter().map(|c| c.threads).filter(|&n| n > 0).collect::<Vec<_>>(), [8, 4, 6], "two kinds of cores: the engine chooses by itself, so every number is measured");
    let mut f = facts_all();
    f.physical = Some(8); // an Apple processor: as many physical cores as logical ones
    assert_eq!(configs(&f).0.iter().map(|c| c.threads).filter(|&n| n > 0).collect::<Vec<_>>(), [8, 4]);
}

#[test]
fn a68_each_computer_gets_its_own_configurations() {
    let (v, _) = configs(&plain_facts());
    assert!(v[0].env.is_empty() && v[0].threads == 0 && v[0].place == Place::Cpu && v[0].speculative == "auto", "the first one changes nothing");
    assert!(!v.iter().any(|c| c.on_gpu() || c.is_llama() || c.draft));
    assert!(!v.iter().any(|c| c.env.iter().any(|(k, _)| [hooks::ACCELERATE, hooks::NO_NEON_ATTN, hooks::NEON_ATTN, hooks::NO_VNNI, hooks::NO_AVX512].contains(k))));
    assert!(v.iter().any(|c| c.speculative == "off"));
    let batches = |v: &[Config], accelerate: bool| -> Vec<String> {
        let mut b: Vec<String> = v.iter().filter(|c| c.env.iter().any(|(k, _)| *k == hooks::ACCELERATE) == accelerate).filter_map(|c| c.env.iter().find(|(k, _)| *k == hooks::PREFILL_BATCH).map(|(_, v)| v.clone())).collect();
        b.sort();
        b
    };
    assert_eq!(batches(&v, false), ["128", "64"]);

    let (v, _) = configs(&facts_all());
    assert_eq!(batches(&v, true), ["128", "512"], "256 is what Accelerate uses by itself");
    assert_eq!(v.iter().filter(|c| c.env.iter().any(|(k, _)| *k == hooks::ACCELERATE)).count(), 3);
    for var in [hooks::NO_NEON_ATTN, hooks::NEON_ATTN, hooks::NO_VNNI, hooks::NO_AVX512] {
        assert_eq!(v.iter().filter(|c| c.env.iter().any(|(k, _)| *k == var)).count(), 1, "{var}");
    }
    for p in [Place::Gpu, Place::Split(12), Place::Llama(0), Place::Llama(99)] {
        assert_eq!(v.iter().filter(|c| c.place == p).count(), 1, "{p:?}");
    }
    assert!(v.iter().any(|c| c.draft));
    let mut labels: Vec<&str> = v.iter().map(|c| c.label.as_str()).collect();
    labels.sort();
    labels.dedup();
    assert_eq!(labels.len(), v.len(), "labels are unique");
    // sums in another order or another engine: rounding is allowed there, and only there
    assert!(v.iter().all(|c| c.same_bits != (c.on_gpu() || c.is_llama() || c.env.iter().any(|(k, _)| [hooks::ACCELERATE, hooks::NO_MAC_TRIAL, hooks::NO_NEON_ATTN, hooks::NEON_ATTN, hooks::NO_REPACK, hooks::ARM_REPACK_ALL].contains(k)))));

    let mut f = facts_all();
    f.layers = None;
    let (v, skipped) = configs(&f);
    assert!(!v.iter().any(|c| matches!(c.place, Place::Split(_))) && skipped.iter().any(|s| s.contains("number of layers")));
}

#[test]
fn a68_the_prompt_is_long_and_never_starts_the_same_way() {
    let (a, b) = (long_prompt(0), long_prompt(1));
    assert!(a.split_whitespace().count() > 330, "{} words", a.split_whitespace().count());
    assert_eq!(a.len(), b.len());
    assert_ne!(a[..1], b[..1]);
}

// ------------------------------------------------------------------------------------------------ the order and the limits

/// Fails with `BURITI_PLANT_A68_MEASURE=1`.
#[test]
fn a68_the_default_opens_and_closes_each_round_and_the_order_turns() {
    assert_eq!(round_order(4, 0), [0, 1, 2, 3, 0]);
    assert_eq!(round_order(4, 1), [0, 3, 2, 1, 0]);
    assert_eq!(round_order(4, 2), [0, 1, 2, 3, 0]);
}

#[test]
fn a68_a_slow_computer_measures_fewer_configurations() {
    assert_eq!(keep(12, 10.0, 1500.0, 2), 12);
    assert_eq!(keep(12, 100.0, 1500.0, 2), 6); // 7 children per round, one of them the second plain run
    assert_eq!(keep(12, 700.0, 1500.0, 2), 2);
    assert_eq!(keep(1, 1.0, 1500.0, 2), 1);
}

#[derive(Clone)]
enum Act {
    Good(f64, u64),
    Fail(&'static str),
    Hang,
}

/// What each configuration does; the calls and the ends are counted.
struct Fake {
    acts: HashMap<String, Act>,
    /// the first (warm-up) run of all takes this long instead
    first_ms: u64,
    calls: Vec<String>,
    ends: usize,
    refuse: Option<(&'static str, &'static str)>,
}

impl Fake {
    fn new(acts: Vec<(&str, Act)>) -> Fake {
        Fake { acts: acts.into_iter().map(|(k, a)| (k.to_string(), a)).collect(), first_ms: 1, calls: vec![], ends: 0, refuse: None }
    }
    fn count(&self, label: &str) -> usize {
        self.calls.iter().filter(|c| *c == label).count()
    }
}

#[async_trait]
impl Runner for Fake {
    async fn ready(&mut self, c: &Config) -> Result<(), String> {
        match self.refuse {
            Some((l, e)) if l == c.label => Err(e.to_string()),
            _ => Ok(()),
        }
    }
    async fn run(&mut self, c: &Config) -> Result<Sample, String> {
        self.calls.push(c.label.clone());
        let first = self.calls.len() == 1;
        match self.acts.get(&c.label).cloned().unwrap_or(Act::Good(10.0, 1)) {
            Act::Good(x, ms) => {
                tokio::time::sleep(Duration::from_millis(if first { self.first_ms } else { ms })).await;
                Ok(sample(x, x))
            }
            Act::Fail(e) => Err(e.to_string()),
            Act::Hang => std::future::pending().await,
        }
    }
    async fn end(&mut self) {
        self.ends += 1;
    }
}

fn quick() -> Limits {
    Limits { first: Duration::from_secs(5), child_min: Duration::from_millis(300), child_max: Duration::from_millis(300), step: Duration::from_secs(60), rounds_min: 2, rounds_max: 2, pause: Duration::ZERO }
}

fn abc() -> Vec<Config> {
    ["default", "b", "c"].iter().map(|l| Config::new(l)).collect()
}

/// The whole drive under an outer limit: a test never waits for ever.
async fn go(f: &mut Fake, cfgs: &[Config], lim: Limits) -> Result<Drive, String> {
    let mut said = vec![];
    let r = tokio::time::timeout(Duration::from_secs(20), drive(f, cfgs, &lim, &mut |s: &str| said.push(s.to_string()))).await.expect("the drive did not end: a child that hangs was not stopped");
    assert!(!said.is_empty() || f.refuse.is_some());
    r
}

/// Fails with `BURITI_PLANT_A68_MEASURE=1` (the order) and `=10` (a child is left alive after its run).
#[tokio::test]
async fn a68_the_drive_interleaves_and_ends_every_child() {
    let mut f = Fake::new(vec![]);
    let d = go(&mut f, &abc(), quick()).await.unwrap();
    assert_eq!(f.calls, ["default", "default", "b", "c", "default", "default", "c", "b", "default"], "the first one is the warm-up");
    assert_eq!(d.runs.iter().map(|r| r.cfg).collect::<Vec<_>>(), [0, 1, 2, 0, 0, 2, 1, 0], "and it is not counted");
    assert_eq!((d.kept, d.rounds, d.cut, d.stopped), (3, 2, false, false));
    assert_eq!(f.ends, f.calls.len(), "every child was ended");
}

/// Fails with `BURITI_PLANT_A68_MEASURE=4`.
#[tokio::test]
async fn a68_a_child_that_hangs_is_stopped_and_the_others_go_on() {
    let mut f = Fake::new(vec![("b", Act::Hang)]);
    let d = go(&mut f, &abc(), quick()).await.unwrap();
    assert_eq!(d.failed.len(), 1);
    assert!(d.failed[0].0 == 1 && d.failed[0].1.contains("did not end within"), "{:?}", d.failed);
    assert_eq!(f.count("b"), 1, "it is not tried again");
    assert_eq!(d.runs.iter().filter(|r| r.cfg == 2).count(), 2, "the next configuration was measured");
    assert_eq!(f.ends, f.calls.len());
}

/// Fails with `BURITI_PLANT_A68_MEASURE=5`.
#[tokio::test]
async fn a68_a_configuration_that_failed_is_not_tried_again() {
    let mut f = Fake::new(vec![("b", Act::Fail("the model did not load"))]);
    let d = go(&mut f, &abc(), quick()).await.unwrap();
    assert_eq!(f.count("b"), 1);
    assert_eq!(d.failed, [(1, "the model did not load".to_string())]);
}

/// Fails with `BURITI_PLANT_A68_MEASURE=6`.
#[tokio::test]
async fn a68_the_time_limit_of_the_step_ends_it() {
    // the first run is quick and the others are not: the estimate was wrong, only the clock can end the step
    let slow = || Act::Good(10.0, 200);
    let mut f = Fake::new(vec![("default", slow()), ("b", slow()), ("c", slow())]);
    let lim = Limits { step: Duration::from_millis(500), child_min: Duration::from_secs(5), child_max: Duration::from_secs(5), ..quick() };
    let d = go(&mut f, &abc(), lim).await.unwrap();
    assert!(d.cut, "{} runs", d.runs.len());
    assert!(d.runs.len() <= 4, "{} runs of 200 ms in 500 ms", d.runs.len());
}

#[tokio::test]
async fn a68_a_stop_keeps_what_was_measured_and_a_broken_default_ends_the_step() {
    let mut f = Fake::new(vec![("c", Act::Fail(crate::helpme::steps::STOPPED))]);
    let d = go(&mut f, &abc(), quick()).await.unwrap();
    assert!(d.stopped && d.failed.is_empty());
    assert_eq!(d.runs.len(), 2);
    let mut f = Fake::new(vec![("default", Act::Fail("no memory"))]);
    assert_eq!(go(&mut f, &abc(), quick()).await.unwrap_err(), "no memory");
    // the memory rule refuses a run before it starts
    let mut f = Fake::new(vec![]);
    f.refuse = Some(("default", "only 100 MB of memory are free"));
    assert!(go(&mut f, &abc(), quick()).await.unwrap_err().contains("only 100 MB"));
    assert!(f.calls.is_empty(), "nothing was started");
}

#[test]
fn a68_the_memory_rule_counts_the_file_and_its_copies() {
    assert_eq!(ram_needed_mb(400 * 1_048_576), 1268);
    assert_eq!(ram_needed_mb(3072 * 1_048_576), 4608);
}

// ------------------------------------------------------------------------------------------------ the reading

#[test]
fn a68_a_gain_above_the_noise_with_the_same_answer_is_named() {
    let c = two(Config::new("b").how("Settings, Threads: 2"));
    let t = analyze(&c, &against([10.0, 10.1, 10.0, 9.9], sample(14.0, 10.0))).unwrap();
    assert!(t.rows[1].gain_prefill && !t.rows[1].gain_gen);
    assert_eq!(t.rows[1].status, Status::Pass);
    assert!(t.hot.is_none() && !t.unstable);
    let best = best_lines(&c, &t);
    assert!(best[0].contains("reading the prompt: b, 1.40 times the default") && best[0].contains("Settings, Threads: 2"), "{best:?}");
    assert!(best[1].contains("writing the answer: the default"), "{best:?}");
    let table = table_lines(&c, &t);
    assert_eq!(table.len(), 3);
    assert!(table[2].contains("14.0") && table[2].contains("1.40x") && table[2].ends_with("same"), "{table:?}");
}

/// Fails with `BURITI_PLANT_A68_MEASURE=3`.
#[test]
fn a68_a_difference_inside_the_noise_is_not_a_gain() {
    // the default moves by 20% against itself: 15% more is nothing
    let c = two(Config::new("b"));
    let t = analyze(&c, &against([10.0, 11.0, 9.0, 10.0], sample(11.5, 11.5))).unwrap();
    assert!((t.noise_prefill - 0.2).abs() < 1e-9);
    assert!(!t.rows[1].gain_prefill && !t.rows[1].gain_gen, "{}", t.rows[1].verdict);
    assert!(t.rows[1].verdict.contains("no difference above the noise"));
    // a quiet computer: 2% is still nothing
    let t = analyze(&c, &against([10.0; 4], sample(10.2, 10.2))).unwrap();
    assert!(!t.rows[1].gain_prefill && best_lines(&c, &t)[0].contains("the default"));
}

/// Fails with `BURITI_PLANT_A68_MEASURE=2`.
#[test]
fn a68_a_different_answer_is_never_a_gain() {
    let mut s = sample(20.0, 20.0);
    s.tokens = text("z", 2.0);
    let c = two(Config::new("b"));
    let t = analyze(&c, &against([10.0; 4], s.clone())).unwrap();
    assert!(!t.rows[1].gain_prefill && !t.rows[1].gain_gen);
    assert_eq!(t.rows[1].status, Status::Fail, "the engine promises the same bits here");
    assert!(t.rows[1].verdict.contains("ANSWER IS DIFFERENT"));
    assert!(best_lines(&c, &t)[0].contains("the default"));
    // where rounding is allowed it is a finding, and still not a gain
    let c = two(Config::new("b").floats());
    let t = analyze(&c, &against([10.0; 4], s)).unwrap();
    assert!(t.rows[1].status == Status::Finding && !t.rows[1].gain_prefill);
    // no answer at all
    let mut s = sample(20.0, 20.0);
    s.tokens.clear();
    let t = analyze(&c, &against([10.0; 4], s)).unwrap();
    assert!(t.rows[1].status == Status::Finding && !t.rows[1].gain_prefill && t.rows[1].answer.is_none());
}

/// The same tokens with other numbers: allowed with Accelerate, a defect where the engine promises the same bits. Fails with `=2`.
#[test]
fn a68_the_promise_of_the_same_bits_is_checked() {
    let mut s = sample(20.0, 20.0);
    s.tokens[0].lp -= 0.01;
    let t = analyze(&two(Config::new("b")), &against([10.0; 4], s.clone())).unwrap();
    assert!(t.rows[1].status == Status::Fail && !t.rows[1].gain_prefill, "{}", t.rows[1].verdict);
    let t = analyze(&two(Config::new("b").floats()), &against([10.0; 4], s)).unwrap();
    assert!(t.rows[1].status == Status::Pass && t.rows[1].gain_prefill, "{}", t.rows[1].verdict);
}

/// a72 (macOS): when the load of one of the two runs chose Apple's library for the prompt, the same tokens with other numbers are no defect;
/// a trial that kept the engine's own kernels leaves the promise as it was.
#[test]
fn a72_macauto_a_load_that_chose_the_library_is_not_held_to_the_same_bits() {
    let mut s = sample(20.0, 20.0);
    s.tokens[0].lp -= 0.01;
    let mut lib = s.clone();
    lib.notes = vec![format!("{}, 512 tokens per pass from 96 (trial: own kernels 32 tokens in 96 ms)", hooks::MAC_LIBRARY_MARK)];
    let t = analyze(&two(Config::new("b")), &against([10.0; 4], lib)).unwrap();
    assert!(t.rows[1].status == Status::Pass, "{}", t.rows[1].verdict);
    let mut own = s.clone();
    own.notes = vec!["prompt on this Mac: the engine's own kernels (trial: own kernels 32 tokens in 96 ms; Accelerate 32 in 178, 128 in 280 ms)".to_string()];
    let t = analyze(&two(Config::new("b")), &against([10.0; 4], own)).unwrap();
    assert!(t.rows[1].status == Status::Fail, "{}", t.rows[1].verdict);
}

#[test]
fn a68_a_near_tie_counts_with_a_warning() {
    let mut s = sample(20.0, 20.0);
    s.tokens = text("d", 0.01);
    let c = two(Config::new("b").floats());
    // the plain run also sees "d" 1.0 below its own token: the smaller gap decides
    let t = analyze(&c, &against([10.0; 4], s)).unwrap();
    assert!(matches!(t.rows[1].answer, Some(Answer::NearTie { at: 2, .. })), "{:?}", t.rows[1].answer);
    assert!(t.rows[1].gain_prefill && t.rows[1].status == Status::Finding);
    assert!(best_lines(&c, &t)[0].contains("near-tie"));
}

/// The worst run of a configuration decides, not the last one.
#[test]
fn a68_one_wrong_run_of_two_is_enough() {
    let mut bad = sample(20.0, 20.0);
    bad.tokens = text("z", 2.0);
    let d = driven(vec![(0, sample(10.0, 10.0)), (1, bad), (0, sample(10.0, 10.0)), (1, sample(20.0, 20.0))], 2);
    let t = analyze(&two(Config::new("b")), &d).unwrap();
    assert!(matches!(t.rows[1].answer, Some(Answer::Differs { .. })) && !t.rows[1].gain_prefill);
}

/// Fails with `BURITI_PLANT_A68_MEASURE=7`.
#[test]
fn a68_a_computer_that_slows_down_is_reported() {
    let c = two(Config::new("b"));
    let t = analyze(&c, &against([10.0, 9.5, 9.0, 8.0], sample(9.0, 9.0))).unwrap();
    assert!(t.hot.as_deref().is_some_and(|h| h.contains("reading the prompt 20% slower")), "{:?}", t.hot);
}

/// Fails with `BURITI_PLANT_A68_MEASURE=9`.
#[test]
fn a68_numbers_of_the_processor_are_not_the_gpus() {
    let c = two(Config::new("gpu").at(Place::Gpu));
    let t = analyze(&c, &against([10.0; 4], sample(20.0, 20.0))).unwrap();
    assert!(!t.rows[1].gain_prefill && t.rows[1].status == Status::Finding && t.rows[1].verdict.contains("not numbers of the GPU"), "{}", t.rows[1].verdict);
    let mut s = sample(20.0, 20.0);
    s.on_gpu = hooks::OnGpu::Whole;
    assert!(analyze(&c, &against([10.0; 4], s.clone())).unwrap().rows[1].gain_prefill);
    // asked for a division and got the whole model, or the other way round: not what the row says
    let split = two(Config::new("half").at(Place::Split(12)));
    assert!(!analyze(&split, &against([10.0; 4], s.clone())).unwrap().rows[1].gain_prefill);
    s.on_gpu = hooks::OnGpu::Part(12, 24);
    assert!(analyze(&split, &against([10.0; 4], s.clone())).unwrap().rows[1].gain_prefill);
    assert!(!analyze(&c, &against([10.0; 4], s)).unwrap().rows[1].gain_prefill);
}

#[test]
fn a68_llama_cpp_is_shown_and_never_named_as_a_setting() {
    let c = two(Config::new("llama.cpp").at(Place::Llama(0)));
    let t = analyze(&c, &against([10.0; 4], sample(20.0, 20.0))).unwrap();
    assert!(!t.rows[1].gain_prefill && t.rows[1].verdict.contains("reads at 50%"), "{}", t.rows[1].verdict);
    assert!(best_lines(&c, &t)[0].contains("the default"));
}

#[test]
fn a68_a_default_that_changes_its_answer_is_noticed_and_one_run_is_no_verdict() {
    let mut other = sample(10.0, 10.0);
    other.tokens = text("d", 0.01);
    let d = driven(vec![(0, sample(10.0, 10.0)), (1, sample(20.0, 20.0)), (0, other)], 2);
    let t = analyze(&two(Config::new("b")), &d).unwrap();
    assert!(t.unstable);
    assert!(!t.rows[1].gain_prefill && t.rows[1].verdict.contains("only one run"));
    assert!(analyze(&two(Config::new("b")), &Drive::default()).is_none());
}

// ------------------------------------------------------------------------------------------------ the log, the machine, the page

#[test]
fn a68_the_last_counters_of_speculative_decoding_are_kept() {
    let log = "[native] NEON kernels: dotprod\nsomething with GPU but not ours\n[native] speculative: 2 drafts, 8 tokens proposed, 1 accepted (12%)\n\
[native] NEON kernels: dotprod\n[native] speculative: 5 drafts, 30 tokens proposed, 21 accepted (70%)\n[native] GPU kernels: subgroups\n[native] loading tensors\n";
    assert_eq!(pick_notes(log), ["NEON kernels: dotprod", "GPU kernels: subgroups", "speculative: 5 drafts, 30 tokens proposed, 21 accepted (70%)"]);
}

#[test]
fn a68_the_log_says_where_the_model_computes() {
    assert_eq!(hooks::on_gpu("[native] layers on the GPU: 12 asked for, but this model cannot be divided: x\n"), hooks::OnGpu::No);
    assert_eq!(hooks::on_gpu("[native] computing on the GPU: GeForce 940MX (380 MiB of weights)\n"), hooks::OnGpu::Whole);
    assert_eq!(hooks::on_gpu("[native] computing on the GPU: Apple M1, 12 of 24 layers (190 MiB of weights, 20 MiB of KV cache); the other layers on the CPU\n"), hooks::OnGpu::Part(12, 24));
}

#[test]
fn a68_the_machine_block_keeps_no_identity() {
    use crate::helpme::steps::speed_machine::{linux_features, pmset_lines};
    let batt = "Now drawing from 'Battery Power'\n -InternalBattery-0 (id=12345678)\t80%; discharging\n";
    let v = pmset_lines(batt, "Note: No thermal warning level has been recorded\nCPU_Speed_Limit \t= 70\n");
    assert_eq!(v.len(), 3, "{v:?}");
    assert!(v[0].contains("battery") && v[2].contains("70"));
    assert!(!v.join(" ").contains("12345678"), "the id of the battery is not reported");
    assert!(pmset_lines("", "").is_empty());
    let info = "processor\t: 0\nserial\t\t: 00000000abcdef\nflags\t\t: fpu avx2 fma avx512f avx512_vnni\n";
    assert_eq!(linux_features(info), "avx2 fma avx512f avx512_vnni");
    assert_eq!(linux_features("Features\t: fp asimd asimddp i8mm\n"), "asimddp i8mm");
    assert_eq!(linux_features(""), "none of the ones looked for");
}

#[test]
fn a68_the_page_gets_the_numbers_for_its_estimate() {
    let v = plan_json(false, true);
    assert_eq!(v["available"], true);
    assert!(v["configs"].as_u64().unwrap() >= 4, "{v}");
    assert_eq!(v["gpu_configs"], 0);
    assert_eq!(plan_json(true, false)["gpu_configs"], 2);
    assert_eq!(plan_json(true, false)["available"], false);
    assert!(v["llama_configs"].as_u64().unwrap() >= 1 && v["seconds_per_run"].as_u64().unwrap() > 0);
    assert_eq!((v["rounds"].as_u64(), v["max_minutes"].as_u64()), (Some(2), Some(25)));
}

// ------------------------------------------------------------------------------------------------ a75: what the report of a real Apple M5 changed

/// The engine lines of that report (version 0.9.11, the plain configuration of "Fastest settings").
const M5_FOUR: &str = "two kinds of cores: 10 threads decode in 5.8 ms and read 32 tokens in 17 ms, 4 threads in 5.3 ms and 20 ms; using 4";
const M5_TEN: &str = "two kinds of cores: 10 threads decode in 4.9 ms and read 32 tokens in 44 ms, 4 threads in 4.9 ms and 35 ms; using 10";
const M5_OFF: &str = "NEON attention switched off for this process: the runtime check found a difference from the scalar code (head size 256, group 4, positions 5, kv_dim 256, cap 0): relative difference 0.00002111969 is above 0.00002";
const M5_ON: &str = "NEON attention (f16 KV cache): on (self-test passed; runtime check against the scalar code on the first calls of every shape)";
const M5_OWN: &str = "prompt on this Mac: the engine's own kernels (trial, medians of 3: own kernels 32 tokens in 20 ms; Accelerate 32 in 38, 128 in 98 ms; answer 5.4 and 5.4 ms a token; Accelerate 0.9x, 1.3x needed)";

fn noted(notes: &[&str]) -> Sample {
    let mut s = sample(10.0, 10.0);
    s.notes = notes.iter().map(|n| n.to_string()).collect();
    s
}

/// Fails with `BURITI_PLANT_A75_HM=3`.
#[test]
fn a75_hm_the_attention_without_its_check_is_a_row_of_macos_only() {
    let (v, _) = configs(&facts_all());
    let rows: Vec<&Config> = v.iter().filter(|c| c.env.iter().any(|(k, _)| *k == hooks::NEON_ATTN)).collect();
    assert_eq!(rows.len(), 1, "one row keeps the NEON attention without its check");
    assert_eq!(rows[0].env, [(hooks::NEON_ATTN, "1".to_string())], "that variable alone");
    assert!(!rows[0].same_bits && rows[0].how.contains("BURITI_NEON_ATTN=1"), "the order of the sums changes with it: rounding is allowed");
    let at = |var: &str| v.iter().position(|c| c.env.iter().any(|(k, _)| *k == var));
    assert_eq!(at(hooks::NEON_ATTN), at(hooks::NO_NEON_ATTN).map(|i| i + 1), "next to the row that switches the attention off");
    assert!(!configs(&plain_facts()).0.iter().any(|c| c.env.iter().any(|(k, _)| *k == hooks::NEON_ATTN)), "macOS only");
    // the variable is one the engine really reads, with the value this row sets (the file is the engine's, not this step's)
    assert_eq!(hooks::NEON_ATTN, "BURITI_NEON_ATTN");
    let engine = include_str!("../../native/neon_attn.rs");
    assert!(engine.contains("var(\"BURITI_NEON_ATTN\")"), "neon_attn.rs no longer reads the variable BURITI_NEON_ATTN: adjust the hook and this row");
    assert!(engine.contains("BURITI_NO_NEON_ATTN"));
}

/// Three rows of that report printed ONE digest (the one of their first run) next to "differs at token 13", "18" and "1" (their worst run).
/// Fails with `BURITI_PLANT_A75_HM=1`.
#[test]
fn a75_hm_the_digest_and_the_comparison_come_from_the_same_run() {
    let mut odd = sample(20.0, 20.0);
    odd.tokens = text("z", 2.0);
    let d = driven(vec![(0, sample(10.0, 10.0)), (1, sample(20.0, 20.0)), (0, sample(10.0, 10.0)), (1, odd.clone()), (0, sample(10.0, 10.0))], 2);
    let t = analyze(&two(Config::new("b").floats()), &d).unwrap();
    let r = &t.rows[1];
    assert_eq!(r.from_run, 1, "the second run is the one that differs");
    assert!(matches!(r.answer, Some(Answer::Differs { at: 2, .. })), "{:?}", r.answer);
    assert_eq!(r.digest, golden::digest_of(&odd.tokens), "the digest of the run the comparison describes");
    assert_ne!(r.digest, t.rows[0].digest, "the digest of the default next to 'differs at token' is the contradiction of that report");
    assert_eq!(r.seen.len(), 2);
    assert!(matches!(r.seen[0].1, Some(Answer::Same(_))) && r.seen[0].0 == t.rows[0].digest);
    let w = answer_words(r);
    assert!(w.contains(&format!("answer digest {}", r.digest)) && w.contains("differs at token 2") && w.contains("run 2 of 2"), "{w}");
}

/// Fails with `BURITI_PLANT_A75_HM=2`.
#[test]
fn a75_hm_runs_that_do_not_agree_are_a_finding_of_their_own() {
    let c = two(Config::new("b").floats());
    let plain = || sample(10.0, 10.0);
    // one run answers like the default, the other one at a near-tie
    let mut tie = sample(20.0, 20.0);
    tie.tokens = text("d", 0.01);
    let t = analyze(&c, &driven(vec![(0, plain()), (1, sample(20.0, 20.0)), (0, plain()), (1, tie), (0, plain())], 2)).unwrap();
    let r = &t.rows[1];
    assert!(!r.agree);
    assert!(answer_words(r).starts_with("the runs of this setting did not agree with each other"), "{}", answer_words(r));
    let dis = disagreement(r).expect("an item of its own");
    assert!(dis.contains(&format!("run 1: digest {}, same", r.seen[0].0)) && dis.contains(&format!("run 2: digest {}, near-tie at token 2", r.seen[1].0)), "{dis}");
    assert_ne!(r.seen[0].0, r.seen[1].0);
    // one run gave no answer at all: the other one alone would be a clean PASS
    let mut none = sample(20.0, 20.0);
    none.tokens.clear();
    let t = analyze(&c, &driven(vec![(0, plain()), (1, sample(20.0, 20.0)), (0, plain()), (1, none), (0, plain())], 2)).unwrap();
    let r = &t.rows[1];
    assert!(matches!(r.answer, Some(Answer::Same(_))) && !r.agree);
    assert_eq!(r.status, Status::Finding, "{}", r.verdict);
    assert!(disagreement(r).is_some_and(|d| d.contains("run 2: digest") && d.contains("no answer")));
    // runs that agree: one digest, nothing else
    let t = analyze(&c, &against([10.0; 4], sample(20.0, 20.0))).unwrap();
    assert!(t.rows[1].agree && t.rows[1].status == Status::Pass && disagreement(&t.rows[1]).is_none());
    assert!(answer_words(&t.rows[1]).starts_with("answer digest ") && answer_words(&t.rows[0]) == format!("answer digest {}", t.rows[0].digest));
    // llama.cpp is another program: its runs are shown and not judged
    let mut other = sample(20.0, 20.0);
    other.tokens = text("d", 0.01);
    let t = analyze(&two(Config::new("llama.cpp").at(Place::Llama(0))), &driven(vec![(0, plain()), (1, sample(20.0, 20.0)), (0, plain()), (1, other), (0, plain())], 2)).unwrap();
    assert_eq!(t.rows[1].status, Status::Pass);
}

/// "without a setting: 10" stood in that report while the engine of the same run wrote "using 4". Fails with `BURITI_PLANT_A75_HM=7`.
#[test]
fn a75_hm_the_threads_without_a_setting_are_the_ones_the_engine_says_it_used() {
    let (four, ten) = (noted(&[M5_FOUR, "model loaded in 1.0s (10 threads)"]), noted(&[M5_TEN]));
    assert_eq!(hooks::threads_chosen(M5_FOUR), Some(4));
    assert_eq!(hooks::threads_chosen(M5_TEN), Some(10));
    assert_eq!(hooks::threads_chosen("model loaded in 1.0s (10 threads)"), None, "the load line is not the choice");
    assert_eq!(hooks::threads_chosen("two kinds of cores: nothing after it"), None);
    let l = threads_line(10, &[&four, &four]);
    assert!(l.starts_with("Threads without a setting: 4 in every run of the default that said so (2 of 2)"), "{l}");
    let l = threads_line(10, &[&four, &ten, &four]);
    assert!(l.contains("NOT the same in every run of the default (4, 10, 4"), "{l}");
    assert!(threads_line(4, &[&sample(1.0, 1.0)]).starts_with("Threads without a setting: 4 ("), "no line of the engine: the number the program computes");
    // the line of the plan that was wrong: with two kinds of cores there is no single number to print
    let mut f = facts_all();
    f.physical = Some(8);
    let (_, skipped) = configs(&f);
    let s = skipped.iter().find(|s| s.contains("one per physical core")).expect("8 was measured already");
    assert!(!s.contains("without a setting: 8") && s.contains("times 8 and 4 threads"), "{s}");
}

#[test]
fn a75_hm_the_engine_lines_are_those_of_the_run_of_the_comparison_and_choices_that_differ_are_named() {
    let a = noted(&[M5_ON, M5_OFF, M5_FOUR, M5_OWN]);
    let lib = format!("{}, 512 tokens per pass from 160 (trial, medians of 3: own kernels 32 tokens in 17 ms)", hooks::MAC_LIBRARY_MARK);
    let b = noted(&[M5_ON, M5_TEN, lib.as_str()]);
    assert_eq!(choices(&a).as_deref(), Some("4 threads chosen, own kernels for the prompt, a kernel switched off by its runtime check"));
    assert_eq!(choices(&b).as_deref(), Some("10 threads chosen, Apple's library for the prompt"));
    assert_eq!(choices(&sample(1.0, 1.0)), None);
    // the lines of run 2, the one the digest and the comparison come from, and one line that names what differed
    let v = engine_lines("x", &[&a, &b], 1);
    assert_eq!(v.iter().filter(|l| l.starts_with("engine, x (run 2 of 2): ")).count(), 3, "{v:?}");
    assert!(!v.iter().any(|l| l.contains("(run 1 of 2)")), "{v:?}");
    let last = v.last().unwrap();
    assert!(last.contains("did NOT make the same choices") && last.contains("run 1: 4 threads chosen") && last.contains("run 2: 10 threads chosen"), "{last}");
    // the same choices: nothing to add
    assert_eq!(engine_lines("x", &[&a, &a], 0).len(), 4);
    // the run of the comparison left no line: the last run that has some, named
    let v = engine_lines("x", &[&a, &sample(1.0, 1.0)], 1);
    assert!(v[0].starts_with("engine, x (run 1 of 2): ") && v.last().unwrap().contains("run 2: nothing named"), "{v:?}");
    assert_eq!(engine_lines("x", &[&a], 0)[0], format!("engine, x: {M5_ON}"));
    assert!(engine_lines("x", &[], 0).is_empty());
}

#[test]
fn a75_hm_a_switch_off_is_among_the_lines_kept_of_a_child_and_is_known_as_the_slower_path() {
    let log = format!("[native] NEON kernels: dotprod (sdot) (dotprod detected, self-test passed)\n[native] ARM64 repacked Q4_K/Q6_K kernels: smmla (i8mm detected, self-tests passed: smmla for 2 or more activations, sdot for one)\n[native] {M5_ON}\n[native] {M5_OFF}\n[native] {M5_FOUR}\n[native] {M5_OWN}\n[native] model loaded in 1.0s (10 threads)\n[native] speculative: 7 drafts, 34 tokens proposed, 10 accepted (29%)\n");
    let n = pick_notes(&log);
    assert_eq!(n.len(), 8, "{n:?}");
    assert_eq!(n.iter().filter(|l| hooks::slow_path(l)).count(), 1, "{n:?}");
    assert!(n.iter().any(|l| hooks::threads_chosen(l) == Some(4)) && n.iter().any(|l| l.starts_with("model loaded in")));
    for slow in ["NEON attention (f16 KV cache): off (BURITI_NO_NEON_ATTN=1, the scalar attention runs)", "warning: the NEON attention failed the self-test; using the scalar attention (slower)", "NEON attention (f16 KV cache) in use: no (the scalar attention runs)", "the kernel Fell Back to the generic code"] {
        assert!(hooks::slow_path(slow), "{slow}");
    }
    for fast in [M5_ON, "NEON kernels: dotprod (sdot) (dotprod detected, self-test passed)", "NEON attention (f16 KV cache) in use: yes", "NEON attention: not applicable (this is not an ARM64 CPU)", M5_OWN] {
        assert!(!hooks::slow_path(fast), "{fast}");
    }
}
