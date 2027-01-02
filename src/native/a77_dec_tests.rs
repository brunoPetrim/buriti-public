//! Round a77 (`a77_dec.rs`): the switches, the sampler (greedy choice and candidate list against the old code, for every kind of
//! input) and the guard of the awake workers. The parts that live in `Model::forward` are tested in `a77_dec_model_tests.rs`.
//! Planted bugs (`BURITI_PLANT_A77_DEC`): 4 the candidate selection drops the last candidate of a tie
//! (`a77_dec_top_k_equals_the_old_selection`), 5 the flag of the awake workers is not cleared
//! (`a77_dec_awake_flag_is_cleared_on_drop_and_on_panic`).

use super::a77_dec::*;
use super::{sample, Rng, Sampling};
use std::time::{Duration, Instant};

#[test]
fn a77_dec_every_switch_defaults_to_the_new_route_and_awake_is_off() {
    let d = from_values(None, None, None, None, None, None);
    assert_eq!(d, Switches::DEFAULT);
    assert!(!d.rope_per_head && !d.awake && !d.attn_tiled && !d.attn_serial && !d.sample_old);
    assert_eq!(d.attn_par_min, DECODE_PAR_MIN_WORK);
    // accepted values
    let s = from_values(Some("1"), Some("true"), Some("on"), Some(" yes "), Some("4096"), Some("1"));
    assert_eq!(s, Switches { rope_per_head: true, awake: true, attn_tiled: true, attn_serial: true, attn_par_min: 4096, sample_old: true });
    assert_eq!(from_values(None, None, None, None, Some("0"), None).attn_par_min, 0);
    // refused values mean the default
    assert_eq!(from_values(Some("0"), Some("off"), Some(""), Some("2"), Some("x"), Some("no")), Switches::DEFAULT);
    assert_eq!(from_values(None, None, None, None, Some("-1"), None), Switches::DEFAULT);
    // the override of the tests is per thread and is undone
    assert_eq!(with_switches(s, switches), s);
    assert_eq!(with_switches(s, || with_switches(Switches::DEFAULT, switches)), Switches::DEFAULT);
    assert_eq!(with_switches(s, || {
        with_switches(Switches::DEFAULT, || ());
        switches()
    }), s);
}

fn lcg(s: &mut u64) -> u64 {
    *s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    *s >> 33
}

/// Values where the order of `total_cmp` is not the order of `<`.
fn specials() -> Vec<f32> {
    vec![
        0.0,
        -0.0,
        1.0,
        -1.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        -f32::NAN,
        f32::from_bits(0x7fc0_0001),
        f32::from_bits(0xffc0_0001),
        f32::from_bits(0x7f80_0001),
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        f32::from_bits(1),
        f32::from_bits(0x8000_0001),
        f32::MAX,
        f32::MIN,
        1.5,
        1.500_000_1,
    ]
}

#[test]
fn a77_dec_key_has_the_order_of_total_cmp() {
    let mut v = specials();
    let mut s = 9u64;
    for _ in 0..2000 {
        v.push(f32::from_bits(lcg(&mut s) as u32 ^ ((lcg(&mut s) as u32) << 16)));
    }
    let sp = specials();
    for &a in &v {
        for &b in v.iter().step_by(7).chain(sp.iter()) {
            assert_eq!(key(a).cmp(&key(b)), a.total_cmp(&b), "{:#x} {:#x}", a.to_bits(), b.to_bits());
        }
    }
}

/// Logits of one of several kinds: all different, a few levels (many exact ties), a flat run, with NaN and infinities, masked by a
/// grammar (most of them minus infinity).
fn logits_of(kind: usize, n: usize, s: &mut u64) -> Vec<f32> {
    let unit = |s: &mut u64| (lcg(s) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
    let sp = specials();
    (0..n)
        .map(|i| match kind {
            0 => unit(s) * 12.0,
            1 => (lcg(s) % 7) as f32 * 0.5 - 1.0,
            2 => 0.25,
            3 => {
                if lcg(s) % 5 == 0 {
                    sp[(lcg(s) % sp.len() as u64) as usize]
                } else {
                    unit(s) * 3.0
                }
            }
            4 => {
                if lcg(s) % 40 == 0 {
                    unit(s) * 5.0
                } else {
                    f32::NEG_INFINITY
                }
            }
            // ascending, descending: the worst and the best case of the one-pass selection
            5 => i as f32 * 0.01,
            6 => -(i as f32) * 0.01,
            // distinct values with exactly one tied pair somewhere
            _ => {
                if i == n / 2 || i == n / 3 {
                    100.0 - (n / 3) as f32
                } else {
                    100.0 - i as f32
                }
            }
        })
        .collect()
}

/// The greedy choice: the LAST of several equal maxima, NaN as `total_cmp` orders it, 0 for nothing.
#[test]
fn a77_dec_argmax_equals_the_old_greedy_choice() {
    assert_eq!((argmax(&[]), argmax_old(&[])), (0, 0));
    assert_eq!(argmax(&[1.0, 3.0, 3.0, 2.0]), 2, "the last of two equal maxima, as max_by");
    assert_eq!(argmax(&[0.0, -0.0]), 0, "total_cmp: -0 is below +0");
    assert_eq!(argmax(&[5.0, f32::NAN, f32::INFINITY]), 1, "total_cmp: a positive NaN is above infinity");
    assert_eq!(argmax(&[5.0, -f32::NAN, f32::NEG_INFINITY]), 0);
    let mut s = 41u64;
    let mut checked = 0;
    for kind in 0..8 {
        for n in [1usize, 2, 3, 7, 8, 9, 31, 64, 257, 1000, 5003] {
            for _ in 0..6 {
                let l = logits_of(kind, n, &mut s);
                assert_eq!(argmax(&l), argmax_old(&l), "kind {kind} n {n}");
                checked += 1;
            }
        }
    }
    assert!(checked >= 500);
}

/// The candidate list (which tokens and in which order) is the one of the old code for every input: exact ties (inside the list, at
/// the cut, everywhere), k = 1, k near and above the vocabulary, no top-k at all, NaN and infinities.
#[test]
fn a77_dec_top_k_equals_the_old_selection() {
    let mut s = 1234u64;
    let mut checked = 0;
    let mut fast = 0;
    for kind in 0..8 {
        for n in [1usize, 2, 3, 5, 40, 41, 42, 129, 130, 300, 2000] {
            for param in [0usize, 1, 2, 3, 5, 39, 40, 41, 64, 128, 129, 200, n - 1, n, n + 1, 10 * n] {
                for _ in 0..3 {
                    let l = logits_of(kind, n, &mut s);
                    let k = k_of(param, n);
                    assert!(k >= 1 && k <= n, "k_of({param}, {n}) = {k}");
                    let (new, old) = (top_k(&l, k), top_k_old(&l, k));
                    assert_eq!(new, old, "kind {kind} n {n} top_k {param}");
                    assert_eq!(new.len(), k);
                    // a list of distinct logits is the unique one: strictly descending
                    if kind == 0 || kind == 5 || kind == 6 {
                        assert!(new.windows(2).all(|w| l[w[0] as usize].total_cmp(&l[w[1] as usize]) == std::cmp::Ordering::Greater) || kind == 0);
                        fast += usize::from(k < n && k <= TOPK_FAST_MAX);
                    }
                    checked += 1;
                }
            }
        }
    }
    assert!(checked > 4000 && fast > 300, "{checked} {fast}");
    // ties that decide the list, by hand: two equal maxima are both candidates; a tie across the cut keeps k candidates
    let l = [1.0f32, 9.0, 2.0, 9.0, 3.0, 0.5];
    let (new, old) = (top_k(&l, 2), top_k_old(&l, 2));
    assert_eq!(new, old);
    let mut both = new.clone();
    both.sort_unstable();
    assert_eq!(both, vec![1, 3], "the two equal maxima");
    let l = [4.0f32, 7.0, 4.0, 4.0, 1.0];
    assert_eq!(top_k(&l, 2), top_k_old(&l, 2));
    assert_eq!(top_k(&l, 3), top_k_old(&l, 3));
    assert_eq!(top_k(&l, 2)[0], 1);
    // no tie in the first k + 1: the one-pass list, checked against a stable sort of everything
    let l = [0.5f32, -1.0, 8.0, 3.0, 3.5, 7.0, -2.0, 6.0];
    let mut all: Vec<u32> = (0..l.len() as u32).collect();
    all.sort_by(|a, b| l[*b as usize].total_cmp(&l[*a as usize]));
    for k in 1..l.len() {
        assert_eq!(top_k(&l, k), all[..k].to_vec(), "k {k}");
    }
}

/// The whole sampler draws the same tokens with the new and the old selection: same seed, same parameters, every kind of logits.
#[test]
fn a77_dec_sampler_draws_the_same_tokens_as_the_old_code() {
    let base = Sampling { temperature: 0.8, top_k: 40, top_p: 0.95, min_p: 0.05, repeat_penalty: 1.1, frequency_penalty: 0.0, presence_penalty: 0.0, seed: None, logprobs: None };
    let old_sw = Switches { sample_old: true, ..Switches::DEFAULT };
    let mut s = 555u64;
    let mut checked = 0;
    // kinds without NaN: a NaN candidate makes the probabilities NaN in both codes, which says nothing about the selection
    for kind in [0usize, 1, 2, 4, 5, 6, 7] {
        for n in [1usize, 2, 50, 300, 3000] {
            for p in [
                base,
                Sampling { temperature: 0.0, ..base },
                Sampling { top_k: 1, ..base },
                Sampling { top_k: 0, top_p: 1.0, min_p: 0.0, ..base },
                Sampling { top_k: 5, top_p: 1.0, min_p: 0.0, temperature: 1.3, repeat_penalty: 1.0, ..base },
                Sampling { top_k: 100_000, ..base },
            ] {
                let l = logits_of(kind, n, &mut s);
                let recent: Vec<u32> = (0..5).map(|_| (lcg(&mut s) % n as u64) as u32).collect();
                let draw = |sw: Switches| {
                    with_switches(sw, || {
                        let mut rng = Rng::from_seed(77 + n as u64);
                        (0..12).map(|_| sample(&mut l.clone(), &recent, p, &mut rng)).collect::<Vec<u32>>()
                    })
                };
                assert_eq!(draw(Switches::DEFAULT), draw(old_sw), "kind {kind} n {n} top_k {} temperature {}", p.top_k, p.temperature);
                checked += 1;
            }
        }
    }
    assert!(checked >= 200);
}

fn wait_for(what: &str, secs: u64, ok: impl Fn() -> bool) {
    let t = Instant::now();
    while !ok() {
        assert!(t.elapsed() < Duration::from_secs(secs), "timed out waiting for: {what}");
        std::thread::sleep(Duration::from_millis(2));
    }
}

fn pool(threads: usize) -> rayon::ThreadPool {
    rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap()
}

/// Off (the default), or a pool of one thread: nothing is started.
#[test]
fn a77_dec_awake_is_off_by_default_and_on_one_thread() {
    assert!(!Switches::DEFAULT.awake);
    pool(3).install(|| {
        let g = Awake::begin(false);
        assert!(g.shared().is_none());
        g.beat();
    });
    pool(1).install(|| assert!(Awake::begin(true).shared().is_none(), "one thread: no worker to keep awake"));
}

/// While the guard lives the other workers run keepers and still take the jobs of the pool; the flag is cleared and the keepers leave
/// when the guard is dropped, also when the generation panics.
#[test]
fn a77_dec_awake_flag_is_cleared_on_drop_and_on_panic() {
    use rayon::prelude::*;
    let p = pool(3);
    // the normal end
    let sh = p.install(|| {
        let g = Awake::begin_with(true, 60_000);
        let sh = g.shared().expect("started");
        assert!(sh.is_on());
        g.beat();
        wait_for("a keeper on another worker", 20, || sh.alive() >= 1);
        // the pool still computes: a parallel loop on the generation thread, many times (the keepers steal its pieces)
        for round in 0..200u64 {
            let mut v = vec![0u64; 4096];
            v.par_chunks_mut(16).enumerate().for_each(|(ci, c)| c.iter_mut().enumerate().for_each(|(j, x)| *x = round + (ci * 16 + j) as u64));
            assert!(v.iter().enumerate().all(|(i, x)| *x == round + i as u64), "round {round}");
            g.beat();
        }
        assert!(sh.is_on() && sh.alive() >= 1, "still awake after the work");
        drop(g);
        assert!(!sh.is_on(), "the flag must be cleared when the guard is dropped");
        sh
    });
    wait_for("the keepers to leave after the drop", 20, || sh.alive() == 0);
    // a panic inside the generation
    let sh = p.install(|| {
        let mut kept = None;
        let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let g = Awake::begin_with(true, 60_000);
            kept = g.shared();
            g.beat();
            panic!("planned panic of the test");
        }));
        assert!(r.is_err());
        let sh = kept.expect("started");
        assert!(!sh.is_on(), "the flag must be cleared when the generation panics");
        sh
    });
    wait_for("the keepers to leave after the panic", 20, || sh.alive() == 0);
    // the thread of the generation can start another one afterwards (its mark was put back)
    p.install(|| {
        let g = Awake::begin_with(true, 60_000);
        let sh = g.shared().expect("started");
        g.beat();
        wait_for("a keeper of the second generation", 20, || sh.alive() >= 1);
    });
}

/// A generation that stalls (no heartbeat) does not keep the cores spinning: the keepers leave by themselves, and the next heartbeat
/// sends them again.
#[test]
fn a77_dec_awake_keepers_leave_when_the_heartbeat_stops() {
    let p = pool(3);
    p.install(|| {
        let g = Awake::begin_with(true, 40);
        let sh = g.shared().expect("started");
        // with a heartbeat the keepers stay (and are sent again if the first ones started too late for so short a stale time)
        wait_for("a keeper", 20, || {
            g.beat();
            sh.alive() >= 1
        });
        // no heartbeat from here on
        wait_for("the keepers to leave a stalled generation", 20, || sh.alive() == 0);
        assert!(sh.is_on(), "the generation itself is still on");
        std::thread::sleep(Duration::from_millis(80)); // past the shortest time between two broadcasts
        g.beat();
        wait_for("the keepers to come back with the heartbeat", 20, || {
            g.beat();
            sh.alive() >= 1
        });
        drop(g);
        wait_for("the keepers to leave", 20, || sh.alive() == 0);
    });
}
