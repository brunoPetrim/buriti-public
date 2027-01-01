//! Tests of `macauto.rs` (rounds a72 and a75). Everything here runs on every system: the rule, the switches, the kept choice and the way a
//! model carries its choice are portable; only the times of a real trial are a Mac's. Plants: `BURITI_PLANT_A72_MACAUTO=1..19` (filters
//! `a72_macauto_` and `a75_macauto_`).
//!
//! WHAT IS REAL HERE AND WHAT IS NOT. Real: the lines of two reports, of an Apple M1 Pro (0.9.8) and of an Apple M5 (0.9.11), both taken with
//! the trial BEFORE a75 (32 tokens of the own kernels, 32 and 128 of the library). No Mac has run the trial of a75, so every late pass of
//! the own kernels (`own_late`) and every library pass of 256 tokens in this file is either arithmetic from those lines or made up, and each
//! place says which.

use super::super::lora_tests::{model_hd32, Files};
use super::*;

/// The times of the report of the real Apple M1 Pro (Qwen3 0.6B Q4_K_M), in seconds: the own kernels read 32 tokens in 96 ms; one library
/// pass costs 0.144 s plus 1.0625 ms per token (32 tokens 178 ms, 128 tokens 280 ms); a token of the answer 9.4 ms. NOT measured: the pass
/// of 256 tokens (0.416 s by that same fixed part and part per token) and the late pass of the own kernels (taken as no slower than the
/// first one, which is what the trial before a75 assumed).
fn real_mac() -> Times {
    Times { own: 0.096, own_late: 0.096, lib_small: 0.178, lib_large: 0.416, decode_own: 0.0094, decode_lib: 0.0096, long: 256, rounds: 3 }
}

/// A library with no fixed part that reads a token in 1 ms, against own kernels `x` times slower at every position. Synthetic.
fn flat(x: f64) -> Times {
    Times { own: 0.032 * x, own_late: 0.032 * x, lib_small: 0.032, lib_large: 0.256, decode_own: 0.010, decode_lib: 0.010, long: 256, rounds: 3 }
}

/// The line of the real Apple M5 (0.9.11, Gemma 3 270M Q8_0): "own kernels 32 tokens in 20 ms; Accelerate 32 in 38, 128 in 98 ms; answer
/// 5.4 and 5.4 ms a token". The late pass of the own kernels and the long library pass are the caller's (that trial had no late pass).
fn m5(own_late: f64, lib_large: f64) -> Times {
    Times { own: 0.020, own_late, lib_small: 0.038, lib_large, decode_own: 0.0054, decode_lib: 0.0054, long: 128, rounds: 3 }
}

/// SYNTHETIC times of the trial of a75 in the size of that M5 and model: the first three numbers are of its line, the late pass (24 ms: the
/// attention adds a fifth after 256 positions) and the pass of 256 tokens (131 ms, the speed of the row with the library forced, 1953 tokens
/// a second, taken for one pass) are made up.
fn made_up() -> Times {
    Times { own: 0.020, own_late: 0.024, lib_small: 0.038, lib_large: 0.131, decode_own: 0.0054, decode_lib: 0.0054, long: 256, rounds: 3 }
}

const ALL: [usize; 3] = [128, 256, 512];

/// Fails with `=12` (the fixed part left out: every size looks the same and the smallest is taken).
#[test]
fn a72_macauto_the_numbers_of_the_real_mac_choose_the_largest_pass() {
    let v = decide(&real_mac(), &ALL);
    assert_eq!(v.way, Way::Library { pass: 512, from: 96 }, "{v:?}");
    assert_eq!(v.why, None);
    assert!(v.gain > 2.2 && v.gain < 2.3, "0.688 s against 1.536 s: {}", v.gain);
    // with a short context only the small pass is left; it still wins there (1.37 times), by less
    let v = decide(&real_mac(), &[128]);
    assert_eq!(v.way, Way::Library { pass: 128, from: 96 }, "{v:?}");
    assert!(v.gain > 1.35 && v.gain < 1.40, "{}", v.gain);
    let v = decide(&real_mac(), &[128, 256]);
    assert_eq!(v.way, Way::Library { pass: 256, from: 96 }, "{v:?}");
}

/// Fails with `=1` (no margin) and with `=4` (a tie takes the larger pass).
#[test]
fn a72_macauto_the_library_must_win_by_the_margin_and_a_tie_keeps_the_smaller_pass() {
    // the virtual M1 of the CI (the trial before a75, a long pass of 128 tokens): no gain worth the name
    let ci = Times { own: 0.096, own_late: 0.096, lib_small: 0.100, lib_large: 0.380, decode_own: 0.010, decode_lib: 0.010, long: 128, rounds: 3 };
    let v = decide(&ci, &ALL);
    assert_eq!((v.way, v.why), (Way::Own, Some(Why::Margin)), "{v:?}");
    assert!(v.gain > 0.9 && v.gain < 1.1, "{}", v.gain);
    // 19% faster is not enough; 21% is
    let v = decide(&flat(1.19), &ALL);
    assert_eq!((v.way, v.why), (Way::Own, Some(Why::Margin)), "{v:?}");
    let v = decide(&flat(1.21), &ALL);
    assert_eq!(v.way, Way::Library { pass: 128, from: 64 }, "no fixed part: every size reads alike, the smallest stays, from the least allowed: {v:?}");
    // a library that is slower never wins
    assert_eq!(decide(&flat(0.5), &ALL).why, Some(Why::Margin));
    // the long pass was not slower than the short one: no fixed part can be read from that, the library is taken as all per token
    let odd = Times { lib_small: 0.200, lib_large: 0.150, ..real_mac() };
    let v = decide(&odd, &ALL);
    assert_eq!(v.way, Way::Library { pass: 128, from: 64 }, "{v:?}");
}

/// Fails with `=3`.
#[test]
fn a72_macauto_a_time_that_is_not_a_positive_number_keeps_the_own_kernels() {
    let ok = real_mac();
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY, 0.0, -0.01] {
        for t in [Times { own: bad, ..ok }, Times { own_late: bad, ..ok }, Times { lib_small: bad, ..ok }, Times { lib_large: bad, ..ok }, Times { decode_own: bad, ..ok }, Times { decode_lib: bad, ..ok }] {
            let v = decide(&t, &ALL);
            assert_eq!((v.way, v.why, v.gain), (Way::Own, Some(Why::Failed), 0.0), "{t:?}");
        }
    }
    // a trial that gave up after its first pass leaves the other times unset
    assert_eq!(decide(&gave_up(), &ALL).why, Some(Why::Failed));
    // a long pass that is no longer than the short one says nothing
    for long in [0, 1, 32] {
        assert_eq!(decide(&Times { long, ..ok }, &ALL).why, Some(Why::Failed), "{long}");
    }
    // no size fits
    let v = decide(&ok, &[]);
    assert_eq!((v.way, v.why), (Way::Own, Some(Why::NoSize)));
}

/// What a trial that gave up after its first library pass returns.
fn gave_up() -> Times {
    let inf = f64::INFINITY;
    Times { own: inf, own_late: inf, lib_small: 3.5, lib_large: inf, decode_own: inf, decode_lib: 0.4, long: 256, rounds: 0 }
}

// ------------------------------------------------------------------------------------------------ round a75: the report of the real M5

/// The line of the real M5 as it was, with nothing added (the late pass taken as no slower than the first, which is what that trial
/// assumed): the rule gives the 0.9x of that line and keeps the own kernels. RIGHT, as far as these numbers go: they say that the library
/// reads 512 tokens in 338 ms and the own kernels in 320. That the real prompt then ran far slower is not in them; see the next two tests.
#[test]
fn a75_macauto_the_line_of_the_real_m5_alone_keeps_the_own_kernels() {
    let v = decide(&m5(0.020, 0.098), &ALL);
    assert_eq!((v.way, v.why), (Way::Own, Some(Why::Margin)), "{v:?}");
    assert!(v.gain > 0.93 && v.gain < 0.96, "320 ms against 338 ms: {}", v.gain);
}

/// The unsteadiness the M5 showed, in two real numbers: the library's pass of 128 tokens took 98 ms in one process and 67 ms in another.
/// (The other numbers of the second process are not known: this set is the first line with that one number changed.) With a long pass of
/// 128 tokens, 32% less in that one pass is 85% more in the verdict and another choice: it is why the long pass has 256 tokens now wherever
/// the context has room. Fails with `=12` (no fixed part is read from the two passes: 1.19x with the 67 ms, and the own kernels).
#[test]
fn a75_macauto_one_pass_of_128_tokens_carried_the_whole_verdict() {
    let (slow, fast) = (decide(&m5(0.020, 0.098), &ALL), decide(&m5(0.020, 0.067), &ALL));
    assert_eq!(slow.way, Way::Own);
    assert_eq!(fast.way, Way::Library { pass: 512, from: 128 }, "{fast:?}");
    assert!(fast.gain > 1.70 && fast.gain < 1.80, "320 ms against 183 ms: {}", fast.gain);
    assert!(fast.gain / slow.gain > 1.8, "the lever of the old long pass: {} and {}", slow.gain, fast.gain);
    // the same change of one pass in the trial of a75 (made-up times, a long pass of 256 tokens): 10% more or less in the long pass is
    // about 10% in the verdict, and the choice stays
    let base = decide(&made_up(), &ALL);
    for (factor, limit) in [(1.10, 1.12), (0.90, 1.14)] {
        let v = decide(&Times { lib_large: 0.131 * factor, ..made_up() }, &ALL);
        let moved = if v.gain > base.gain { v.gain / base.gain } else { base.gain / v.gain };
        assert!(moved > 1.05 && moved < limit, "x{factor}: {} against {}", v.gain, base.gain);
        assert!(matches!(v.way, Way::Library { pass: 512, .. }), "x{factor}: {v:?}");
    }
    // and with passes of 256 tokens only (a context of 512 to 1023) the long pass is the prediction itself
    let (a, b) = (decide(&made_up(), &[128, 256]), decide(&Times { lib_large: 0.131 * 1.10, ..made_up() }, &[128, 256]));
    assert!(a.gain / b.gain > 1.05 && a.gain / b.gain < 1.10, "{} against {}", a.gain, b.gain);
}

/// The position. The real M5 read its real prompt of 464 tokens at 673 tokens a second with the own kernels, 2.4 times slower than the 32
/// tokens in 20 ms of its trial. If that slowdown is all growth with the position (in that process the attention was the scalar one, switched
/// to by a false alarm), a late pass of 32 tokens after 128 positions would have taken about 36 ms: ARITHMETIC from those two real numbers,
/// never measured. With it the rule sees the own kernels at 0.81 s for 512 tokens (as the real prompt says) and ALSO sees that the library
/// carries the same attention: 1.15x, the own kernels stay. RIGHT for that process: the 2.90x of the forced row was a row whose attention
/// had not been switched off, which no choice between the library and the own kernels gives. What the rule decides once the attention is
/// fixed is not known before a Mac runs it. Fails with `=16` (the late pass is not looked at: 0.9x) and with `=17` (the growth is charged
/// to the own kernels only: 2.4x and the library).
#[test]
fn a75_macauto_the_slow_real_prompt_of_the_m5_was_the_attention_not_the_library() {
    let v = decide(&m5(0.0363, 0.098), &ALL);
    assert_eq!((v.way, v.why), (Way::Own, Some(Why::Margin)), "{v:?}");
    assert!(v.gain > 1.10 && v.gain < 1.19, "0.809 s against 0.705 s: {}", v.gain);
    // the growth is never negative: a late pass that was faster than the first one changes nothing
    assert_eq!(decide(&m5(0.012, 0.098), &ALL), decide(&m5(0.020, 0.098), &ALL));
    // a late pass slower than a whole library pass can explain is the own kernels' own trouble: the library is charged nine tenths of its
    // pass at most, and wins (made up)
    let v = decide(&m5(0.200, 0.098), &ALL);
    assert!(matches!(v.way, Way::Library { .. }) && v.gain > 3.0, "{v:?}");
}

/// Made-up times of the trial of a75 (see `made_up`): a late pass a fifth slower, a library pass of 256 tokens at the speed of the forced
/// row. The own kernels come out as `own + 15 x late` = 0.380 s for 512 tokens, the library as 0.267 s in one pass: 1.42x, chosen.
/// Fails with `=16` (without the late pass: 1.35x).
#[test]
fn a75_macauto_the_prediction_is_made_where_a_long_prompt_is_read() {
    let v = decide(&made_up(), &ALL);
    assert_eq!(v.way, Way::Library { pass: 512, from: 128 }, "{v:?}");
    assert!(v.gain > 1.38 && v.gain < 1.46, "{}", v.gain);
    let v = decide(&made_up(), &[128, 256]);
    assert_eq!(v.way, Way::Library { pass: 256, from: 128 }, "{v:?}");
    assert!(v.gain > 1.26 && v.gain < 1.32, "{}", v.gain);
}

/// Fails with `=18` (the first measurement of a pass is taken in place of the best).
#[test]
fn a75_macauto_the_time_of_a_pass_is_its_best_measurement() {
    assert_eq!(best(&[5.0]), 5.0);
    assert_eq!(best(&[3.0, 1.0, 2.0]), 1.0);
    assert_eq!(best(&[2.0, 9.0]), 2.0);
    assert_eq!(best(&[9.0, 2.0]), 2.0);
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let bad: [&[f64]; 5] = [&[], &[nan], &[1.0, nan], &[inf, 1.0], &[f64::NEG_INFINITY, 1.0]];
    for xs in bad {
        assert_eq!(best(xs), inf, "{xs:?}");
    }
}

/// Two noisy measurements must not change the choice: every pass has one clean measurement and one or two disturbed ones (pages that
/// were not in memory, another program), in either order. Made-up times. Fails with `=18`.
#[test]
fn a75_macauto_disturbed_measurements_in_any_place_do_not_change_the_choice() {
    let steady = Samples { own: vec![0.020; 3], own_late: vec![0.024; 2], lib_small: vec![0.038; 3], lib_large: vec![0.131; 2], decode_own: vec![0.0054; 3], decode_lib: vec![0.0054; 3] };
    assert_eq!(steady.times(3, 256), made_up());
    let chosen = decide(&made_up(), &ALL).way;
    assert_eq!(chosen, Way::Library { pass: 512, from: 128 });
    let first = Samples { own: vec![0.045, 0.020, 0.243], own_late: vec![0.060, 0.024], lib_small: vec![0.080, 0.038, 0.038], lib_large: vec![0.131 * 1.5, 0.131], ..steady.clone() };
    let last = Samples { own: vec![0.020, 0.243, 0.045], own_late: vec![0.024, 0.060], lib_small: vec![0.038, 0.038, 0.080], lib_large: vec![0.131, 0.131 * 1.5], ..steady.clone() };
    for (name, s) in [("first", first), ("last", last)] {
        assert_eq!(s.times(3, 256), made_up(), "{name}");
        assert_eq!(decide(&s.times(3, 256), &ALL).way, chosen, "{name}");
    }
    // the disturbed long pass alone would have chosen otherwise
    assert_eq!(decide(&Times { lib_large: 0.131 * 1.5, ..made_up() }, &ALL).why, Some(Why::Margin));
}

/// Fails with `=19`.
#[test]
fn a75_macauto_the_long_pass_has_256_tokens_only_where_such_a_pass_fits() {
    assert_eq!(long_of(&ALL), 256);
    assert_eq!(long_of(&sizes_for(512)), 256);
    assert_eq!(long_of(&sizes_for(511)), 128, "a context under 512 tokens has no pass of 256");
    assert_eq!(long_of(&[128]), 128);
    assert_eq!(long_of(&[]), 128);
}

/// Fails with `=2`.
#[test]
fn a72_macauto_a_slower_answer_after_the_library_keeps_the_own_kernels() {
    // 10.8 against 9.4 ms: what the load lines of the report of the real Mac show after a library pass
    let slow = Times { decode_lib: 0.0108, ..real_mac() };
    let v = decide(&slow, &ALL);
    assert_eq!((v.way, v.why), (Way::Own, Some(Why::Decode)), "{v:?}");
    assert!(v.gain > 2.2, "the prompt would have gained: {}", v.gain);
    // 8% is inside the slack
    let near = Times { decode_lib: 0.0094 * 1.08, ..real_mac() };
    assert_eq!(decide(&near, &ALL).way, Way::Library { pass: 512, from: 96 });
    // a faster answer is no reason against it
    assert_eq!(decide(&Times { decode_lib: 0.005, ..real_mac() }, &ALL).why, None);
}

/// Fails with `=5`.
#[test]
fn a72_macauto_only_the_pass_sizes_that_fit_the_context() {
    assert_eq!(sizes_for(2048), [128, 256, 512]);
    assert_eq!(sizes_for(1024), [128, 256, 512]);
    assert_eq!(sizes_for(1023), [128, 256]);
    assert_eq!(sizes_for(512), [128, 256]);
    assert_eq!(sizes_for(256), [128]);
    assert!(sizes_for(255).is_empty());
}

/// Fails with `=13` (the first measurement is taken) and with `=14` (the largest is taken).
#[test]
fn a72_macauto_the_median_is_the_middle_measurement_and_never_nan() {
    assert_eq!(median(&[5.0]), 5.0, "one value is its own median");
    assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
    assert_eq!(median(&[1.0, 3.0, 2.0]), 2.0);
    assert_eq!(median(&[2.0, 2.0, 9.0]), 2.0);
    assert_eq!(median(&[9.0, 2.0, 2.0]), 2.0);
    assert_eq!(median(&[4.0, 1.0, 3.0, 2.0, 5.0]), 3.0);
    assert_eq!(median(&[0.5, 0.25, 4.0, 0.125, 1.0, 2.0, 8.0]), 1.0);
    assert_eq!(median(&[1.0, 2.0]), 1.5, "an even count: the mean of the two in the middle");
    // the measurements are not changed and not expected in order
    let xs = [0.243, 0.035, 0.096];
    assert_eq!(median(&xs), 0.096);
    assert_eq!(xs, [0.243, 0.035, 0.096]);
    // nothing measured, or a measurement that is not a number: a failed time (infinity), never NaN
    let (inf, nan) = (f64::INFINITY, f64::NAN);
    let bad: [&[f64]; 8] = [&[], &[nan], &[1.0, nan, 2.0], &[nan, nan, nan], &[inf], &[1.0, 2.0, inf], &[f64::NEG_INFINITY, inf], &[f64::NEG_INFINITY, 1.0, 2.0]];
    for xs in bad {
        assert_eq!(median(xs), inf, "{xs:?}");
    }
    let fine: [&[f64]; 4] = [&[0.0], &[-1.0, 1.0], &[f64::MAX, f64::MAX], &[f64::MIN_POSITIVE, 0.0, -0.0]];
    for xs in fine {
        assert!(median(xs).is_finite(), "{xs:?}");
    }
}

/// What the CI and the real M5 showed: the own kernels read the same 32 tokens in 35 to 243 ms from one load to the next, and the choice went
/// with them. One odd measurement, in any place, changes nothing: a pass takes the best of its measurements (a disturbance only adds time),
/// a token of the answer the median of three. Fails with `=13` and with `=14` (the tokens) and with `=18` (the passes).
#[test]
fn a72_macauto_one_odd_measurement_does_not_change_the_choice() {
    let steady = Samples { own: vec![0.096; 3], own_late: vec![0.096; 2], lib_small: vec![0.178; 3], lib_large: vec![0.416; 2], decode_own: vec![0.0094; 3], decode_lib: vec![0.0096; 3] };
    assert_eq!(steady.times(3, 256), real_mac());
    assert_eq!(decide(&steady.times(3, 256), &ALL).way, CHOSEN);
    // each list in turn gets one odd measurement, first, in the middle or last: a pass a slow one, a token a slow or a fast one
    for which in 0..6 {
        let odds: &[f64] = if which < 4 { &[1.5, 2.5, 9.0] } else { &[0.2, 0.36, 2.5, 9.0] };
        for &odd in odds {
            for at in 0..3 {
                let mut s = steady.clone();
                let list = match which {
                    0 => &mut s.own,
                    1 => &mut s.own_late,
                    2 => &mut s.lib_small,
                    3 => &mut s.lib_large,
                    4 => &mut s.decode_own,
                    _ => &mut s.decode_lib,
                };
                if at >= list.len() {
                    continue;
                }
                list[at] *= odd;
                let t = s.times(3, 256);
                assert_eq!(t, real_mac(), "list {which}, x{odd} at {at}");
                assert_eq!(decide(&t, &ALL).way, CHOSEN, "list {which}, x{odd} at {at}");
            }
        }
    }
    // one of those measurements alone would have chosen otherwise: the long library pass disturbed, a slow token
    assert_eq!(decide(&Times { lib_large: 0.416 * 2.5, ..real_mac() }, &ALL).why, Some(Why::Margin));
    assert_eq!(decide(&Times { decode_lib: 0.0096 * 2.5, ..real_mac() }, &ALL).why, Some(Why::Decode));
    // a slow model is measured once: the one measurement is the time
    let once = Samples { own: vec![2.4], own_late: vec![2.9], lib_small: vec![3.1], lib_large: vec![9.0], decode_own: vec![0.12], decode_lib: vec![0.13] };
    assert_eq!(once.times(1, 256), Times { own: 2.4, own_late: 2.9, lib_small: 3.1, lib_large: 9.0, decode_own: 0.12, decode_lib: 0.13, long: 256, rounds: 1 });
    // a trial that gave up after its first library pass: the other times stay unset and the own kernels stay
    let stopped = Samples { lib_small: vec![3.5], decode_lib: vec![0.4], ..Default::default() }.times(0, 256);
    assert_eq!(stopped, gave_up());
    assert!(stopped.own.is_infinite() && stopped.own_late.is_infinite() && stopped.lib_large.is_infinite() && stopped.decode_own.is_infinite());
    assert_eq!(decide(&stopped, &ALL).why, Some(Why::Failed));
}

/// Fails with `=15`.
#[test]
fn a72_macauto_a_slow_model_is_not_measured_three_times() {
    assert!(repeats_after(0.035) && repeats_after(0.243) && repeats_after(0.5));
    assert!(!repeats_after(0.501), "32 tokens in more than half a second: one measurement of each, as before");
    assert!(!repeats_after(30.0));
    assert!(!repeats_after(f64::INFINITY) && !repeats_after(f64::NAN), "no first measurement: nothing to repeat");
}

#[test]
fn a72_macauto_the_threshold_follows_the_fixed_part() {
    assert_eq!(from_tokens(74.3, 512), 96);
    assert_eq!(from_tokens(0.0, 512), 64, "never under the least");
    assert_eq!(from_tokens(51.0, 512), 64);
    assert_eq!(from_tokens(52.0, 512), 96);
    assert_eq!(from_tokens(300.0, 512), 384);
    assert_eq!(from_tokens(1000.0, 256), 256, "never above the pass");
    assert_eq!(from_tokens(f64::INFINITY, 128), 128);
    assert_eq!(from_tokens(f64::NAN, 128), 128);
}

/// Fails with `=7` and with `=10`.
#[test]
fn a72_macauto_the_switches_win_in_their_order() {
    assert_eq!(skip_of(None, None, None, false), None);
    assert_eq!(skip_of(Some(""), Some(" "), Some(""), false), None, "empty is not set");
    // BURITI_ACCELERATE decides when it is set, on or off, and nothing is tried
    for v in ["1", "0", "on", " no "] {
        assert_eq!(skip_of(Some(v), None, None, false), Some(Skip::Accelerate), "{v}");
        assert_eq!(skip_of(Some(v), Some("1"), Some("64"), true), Some(Skip::Accelerate), "{v}: it wins over the others");
    }
    assert_eq!(skip_of(None, Some("1"), None, false), Some(Skip::NoTrial));
    assert_eq!(skip_of(None, Some("yes"), Some("64"), true), Some(Skip::NoTrial));
    assert_eq!(skip_of(None, Some("0"), None, false), None, "0 does not ask for it");
    assert_eq!(skip_of(None, None, Some("64"), false), Some(Skip::PassFixed));
    assert_eq!(skip_of(None, Some("0"), Some("64"), true), Some(Skip::PassFixed));
    assert_eq!(skip_of(None, None, None, true), Some(Skip::Generic));
}

#[test]
fn a72_macauto_the_memory_rule_counts_what_comes_back_from_the_file() {
    assert!(memory_allows(0, 16 * GIB, 0), "nothing rearranged: nothing comes back");
    // 16 GiB: a margin of 2 GiB
    assert!(!memory_allows(3 * GIB - 1, 16 * GIB, GIB));
    assert!(memory_allows(3 * GIB, 16 * GIB, GIB));
    // 4 GiB: the margin is never under 1 GiB
    assert!(!memory_allows(GIB + GIB / 2, 4 * GIB, GIB));
    assert!(memory_allows(2 * GIB, 4 * GIB, GIB));
    assert!(!memory_allows(u64::MAX - 1, 16 * GIB, u64::MAX), "no overflow");
}

/// Fails with `=8`.
#[test]
fn a72_macauto_a_model_carries_its_choice_in_one_number() {
    let s = Slot::default();
    assert_eq!(s.get(), Way::Process, "a model nobody chose for follows the process, as before");
    assert_eq!((s.library_for(1), s.library_for(4096)), (None, None));
    assert_eq!(s.tag(), "");
    s.set(Way::Own);
    assert_eq!(s.get(), Way::Own);
    assert_eq!((s.library_for(1), s.library_for(4096)), (Some(false), Some(false)));
    assert_eq!(s.tag(), "");
    for (pass, from) in [(512, 96), (128, 64), (256, 256), (1024, 1)] {
        let w = Way::Library { pass, from };
        s.set(w);
        assert_eq!(s.get(), w);
        assert_eq!(s.library_for(from), Some(true));
        assert_eq!(s.library_for(4096), Some(true));
        if from > 1 {
            assert_eq!(s.library_for(from - 1), Some(false), "{pass} {from}");
        }
        assert_eq!(s.tag(), format!("/lib={pass}.{from}"));
    }
    s.set(Way::Process);
    assert_eq!(s.get(), Way::Process);
}

fn tokens(n: usize, vocab: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % vocab as u32).collect()
}

/// The logits after a pass of `n` tokens with the way `w`.
fn logits(m: &Model, w: Way, n: usize) -> Vec<f32> {
    m.mac_read().set(w);
    let mut s = m.new_session(n + 8);
    m.forward_batch(&mut s, &tokens(n, m.cfg.n_vocab), 0, true);
    m.mac_read().set(Way::Process);
    s.logits.clone()
}

/// The engine path: the choice of the model decides which products go through the library, pass by pass. On a system without Accelerate the
/// library is the plain float product of `blas.rs`, which is enough to tell the two paths apart (the int8 kernels round the activations).
/// Fails with `=8`.
#[test]
fn a72_macauto_the_choice_of_the_model_reaches_the_products() {
    let m = model_hd32("llama");
    let n = 128;
    let own = logits(&m, Way::Own, n);
    assert!(own.iter().all(|v| v.is_finite()));
    assert_eq!(logits(&m, Way::Own, n), own, "the own kernels repeat themselves");
    let lib = logits(&m, Way::Library { pass: 128, from: 64 }, n);
    assert!(lib.iter().all(|v| v.is_finite()));
    assert_ne!(lib, own, "the library path did not run");
    let top = own.iter().fold(1e-9f32, |a, v| a.max(v.abs()));
    let worst = own.iter().zip(&lib).fold(0f32, |a, (p, q)| a.max((p - q).abs()));
    assert!(worst <= top, "the two ways are the same model: {worst} away of {top}");
    // a pass of fewer tokens than `from` stays on the own kernels, bit for bit
    assert_eq!(logits(&m, Way::Library { pass: 512, from: 200 }, n), own);
    // and one of exactly `from` tokens does not
    assert_ne!(logits(&m, Way::Library { pass: 512, from: 128 }, n), own);
    // a model nobody chose for: the process decides, and without the switch that is the own kernels
    if std::env::var_os("BURITI_ACCELERATE").is_none() && std::env::var_os("BURITI_PLANT_A65_BLAS").is_none() {
        assert_eq!(logits(&m, Way::Process, n), own);
    }
    // the keys of the caches on disk tell the two apart
    let plain = m.prefix_arch();
    m.mac_read().set(Way::Own);
    assert_eq!(m.prefix_arch(), plain);
    m.mac_read().set(Way::Library { pass: 512, from: 96 });
    assert_eq!(m.prefix_arch(), format!("{plain}/lib=512.96"));
    assert_eq!(pass_of(&m), Some(512));
    m.mac_read().set(Way::Process);
    assert_eq!(pass_of(&m), None);
}

/// The real trial on a tiny model: it runs, gives times and leaves the model as it found it. Fails with `=9`.
#[test]
fn a72_macauto_the_trial_runs_and_puts_the_way_of_the_model_back() {
    let m = model_hd32("llama");
    let pool = rayon::ThreadPoolBuilder::new().num_threads(2).build().unwrap();
    // the long library pass of 256 and of 128 tokens, each followed by the late pass of the own kernels in the same session; a length
    // that is no length (0) is read as 128
    for (before, long, used) in [(Way::Process, 256, 256), (Way::Own, 128, 128), (Way::Library { pass: 256, from: 96 }, 0, 128)] {
        m.mac_read().set(before);
        let t = measure(&m, &pool, long);
        assert_eq!(m.mac_read().get(), before, "the trial changed the model");
        assert_eq!(t.long, used);
        // three rounds; one only if this computer took more than half a second for 32 tokens of a tiny model
        assert!(t.rounds == REPEATS as u32 || t.rounds == 1, "{t:?}");
        assert!(t.list().iter().all(|x| x.is_finite() && *x >= 0.0), "{t:?}");
    }
    m.mac_read().set(Way::Process);
}

struct Fix {
    files: Files,
    model: Model,
    pool: rayon::ThreadPool,
    calls: std::cell::Cell<u32>,
}

impl Fix {
    fn new(tag: &str) -> Fix {
        Fix { files: Files::new(tag), model: model_hd32("llama"), pool: rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap(), calls: Default::default() }
    }
    fn ask<'a>(&'a self, identity: Option<&'a str>, threads: usize, ctx: usize, on_cpu: bool) -> Ask<'a> {
        Ask { model: &self.model, pool: &self.pool, threads, ctx, on_cpu, identity, dir: self.files.path("mac-read") }
    }
    /// One load with the times of the real Mac.
    fn load(&self, a: &Ask, env: &Env) -> (Source, Way) {
        let (source, way, line) = settle_with(a, env, &|| {
            self.calls.set(self.calls.get() + 1);
            real_mac()
        });
        assert_eq!(self.model.mac_read().get(), way, "what is returned is what the model carries");
        assert!(line.starts_with("prompt on this Mac: ") && line.contains("kernels") && line.contains("Accelerate"), "{line}");
        assert_eq!(line.starts_with(LIBRARY_MARK), matches!(way, Way::Library { .. }), "{line}");
        assert!(line.len() <= 200, "{} characters: {line}", line.len());
        (source, way)
    }
}

const GIB: u64 = 1 << 30;

fn env(machine: &str) -> Env<'_> {
    Env { skip: None, again: false, machine, ram: (8 * GIB, 16 * GIB) }
}

const CHOSEN: Way = Way::Library { pass: 512, from: 96 };

/// The files of kept choices in a folder.
fn kept(dir: &std::path::Path) -> Vec<std::path::PathBuf> {
    let mut v: Vec<std::path::PathBuf> = std::fs::read_dir(dir).unwrap().flatten().map(|e| e.path()).filter(|p| p.extension().is_some_and(|x| x == "json")).collect();
    v.sort();
    v
}

/// Fails with `=11` (a kept result is never read) and with `=6` (the result of another machine is used).
#[test]
fn a72_macauto_the_choice_is_kept_and_a_change_of_machine_or_model_asks_again() {
    let f = Fix::new("a72-macauto-kept");
    let a = f.ask(Some("m.gguf|1000|5;"), 8, 2048, true);
    let m1 = env("Apple M1 Pro|macOS 27.0.1");
    assert_eq!(f.load(&a, &m1), (Source::Measured, CHOSEN));
    assert_eq!(f.calls.get(), 1);
    // the next load of the same file on the same machine: no trial
    assert_eq!(f.load(&a, &m1), (Source::Saved, CHOSEN));
    assert_eq!(f.calls.get(), 1);
    // another version of macOS, another chip
    assert_eq!(f.load(&a, &env("Apple M1 Pro|macOS 27.1")).0, Source::Measured);
    assert_eq!(f.load(&a, &env("Apple M4|macOS 27.0.1")).0, Source::Measured);
    assert_eq!(f.calls.get(), 3);
    // another file (its size changed), another number of threads, a context with other pass sizes
    assert_eq!(f.load(&f.ask(Some("m.gguf|1001|5;"), 8, 2048, true), &m1).0, Source::Measured);
    assert_eq!(f.load(&f.ask(Some("m.gguf|1000|5;"), 10, 2048, true), &m1).0, Source::Measured);
    assert_eq!(f.load(&f.ask(Some("m.gguf|1000|5;"), 8, 512, true), &m1), (Source::Measured, Way::Library { pass: 256, from: 96 }));
    assert_eq!(f.calls.get(), 6);
    // each of them is kept on its own
    assert_eq!(f.load(&f.ask(Some("m.gguf|1000|5;"), 8, 512, true), &m1), (Source::Saved, Way::Library { pass: 256, from: 96 }));
    assert_eq!(f.load(&a, &m1), (Source::Saved, CHOSEN));
    assert_eq!(f.calls.get(), 6);
    // BURITI_MAC_TRIAL=1 measures again
    assert_eq!(f.load(&a, &Env { again: true, ..env("Apple M1 Pro|macOS 27.0.1") }), (Source::Measured, CHOSEN));
    assert_eq!(f.calls.get(), 7);
    // the files hold numbers only
    let mut n = 0;
    for file in kept(&f.files.path("mac-read")) {
        let text = std::fs::read_to_string(&file).unwrap();
        assert!(!text.contains("Apple") && !text.contains("gguf") && !text.contains("macOS"), "{text}");
        let v: serde_json::Value = serde_json::from_str(&text).unwrap();
        assert!(v["ms"].as_array().is_some_and(|a| a.len() == 6) && v["way"].as_u64() == Some(1) && v["long"].as_u64() == Some(256), "{text}");
        n += 1;
    }
    assert_eq!(n, 6, "one file per machine, model file, threads and sizes");
}

#[test]
fn a72_macauto_a_verdict_for_the_own_kernels_is_kept_too_and_a_damaged_file_is_not_believed() {
    let f = Fix::new("a72-macauto-own");
    let a = f.ask(Some("m.gguf|1000|5;"), 8, 2048, true);
    let e = env("Apple M1 (Virtual)|macOS 26.2");
    let slow = Times { own: 0.096, own_late: 0.096, lib_small: 0.100, lib_large: 0.380, decode_own: 0.010, decode_lib: 0.010, long: 128, rounds: 3 };
    let calls = std::cell::Cell::new(0);
    let run = |a: &Ask| {
        settle_with(a, &e, &|| {
            calls.set(calls.get() + 1);
            slow
        })
    };
    let (source, way, line) = run(&a);
    assert_eq!((source, way), (Source::Measured, Way::Own));
    assert!(line.contains("; 1.0x, 1.2x needed)") && line.contains("own kernels 32 tokens in 96 ms, 96 after 128;") && line.contains("128 in 380 ms"), "{line}");
    assert_eq!(f.model.mac_read().get(), Way::Own);
    let (source, way, line) = run(&a);
    assert_eq!((source, way, calls.get()), (Source::Saved, Way::Own, 1));
    assert!(line.contains("earlier trial") && line.contains("128 in 380 ms"), "{line}");
    // the one file there is, damaged in several ways: each time the trial runs again and writes a good one
    let file = kept(&f.files.path("mac-read")).remove(0);
    let damaged = [
        "",
        "not json",
        "{\"way\":7,\"long\":256,\"ms\":[1,2,3,4,5,6]}",
        "{\"way\":1,\"pass\":300,\"from\":96,\"long\":256,\"ms\":[1,2,3,4,5,6]}",
        "{\"way\":1,\"pass\":512,\"from\":8,\"long\":256,\"ms\":[1,2,3,4,5,6]}",
        "{\"way\":1,\"pass\":128,\"from\":512,\"long\":256,\"ms\":[1,2,3,4,5,6]}",
        "{\"way\":0,\"long\":256,\"ms\":[1,2,3]}",
        "{\"way\":0,\"long\":256,\"ms\":[1,2,3,4,5,-6]}",
        // the file of the trial before a75 (five times, no long pass), a file without the long pass, a long pass that does not exist
        "{\"way\":0,\"ms\":[1,2,3,4,5]}",
        "{\"way\":0,\"ms\":[1,2,3,4,5,6]}",
        "{\"way\":0,\"long\":64,\"ms\":[1,2,3,4,5,6]}",
    ];
    for bad in damaged {
        std::fs::write(&file, bad).unwrap();
        let before = calls.get();
        assert_eq!(run(&a).0, Source::Measured, "{bad}");
        assert_eq!(calls.get(), before + 1, "{bad}");
        assert_eq!(run(&a).0, Source::Saved, "{bad}");
    }
    // a trial that failed is kept as the own kernels, with no times
    let g = Fix::new("a72-macauto-failed");
    let (source, way, line) = settle_with(&g.ask(Some("x"), 8, 2048, true), &e, &gave_up);
    assert_eq!((source, way), (Source::Measured, Way::Own));
    assert!(line.contains("failed or took too long"), "{line}");
    assert_eq!(settle_with(&g.ask(Some("x"), 8, 2048, true), &e, &|| -> Times { panic!("no second trial") }).0, Source::Saved);
}

#[test]
fn a72_macauto_no_trial_where_it_is_switched_off_or_does_not_apply() {
    let f = Fix::new("a72-macauto-skip");
    let m1 = "Apple M1 Pro|macOS 27.0.1";
    // every switch: nothing measured, nothing written, the model follows the process
    for s in [Skip::Accelerate, Skip::NoTrial, Skip::PassFixed, Skip::Generic, Skip::Unavailable, Skip::Small] {
        f.model.mac_read().set(CHOSEN); // what an earlier state would have left
        let (source, way, line) = settle_with(&f.ask(Some("id"), 8, 2048, true), &Env { skip: Some(s), ..env(m1) }, &|| -> Times { panic!("a trial ran with {s:?}") });
        assert_eq!((source, way), (Source::Skipped(s), Way::Process));
        assert_eq!(f.model.mac_read().get(), Way::Process);
        assert!(line.contains("no trial") && line.contains("kernels") && line.contains("Accelerate") && !line.starts_with(LIBRARY_MARK), "{line}");
    }
    // a model on the GPU
    let (source, way, _) = settle_with(&f.ask(Some("id"), 8, 2048, false), &env(m1), &|| -> Times { panic!("a trial ran for the GPU") });
    assert_eq!((source, way, f.model.mac_read().get()), (Source::NotTried, Way::Process, Way::Process));
    assert!(!f.files.path("mac-read").exists(), "nothing is kept when nothing was measured");
    // without the identity of the file the trial runs at every load and nothing is written
    assert_eq!(f.load(&f.ask(None, 8, 2048, true), &env(m1)), (Source::Measured, CHOSEN));
    assert_eq!(f.load(&f.ask(None, 8, 2048, true), &env(m1)), (Source::Measured, CHOSEN));
    assert_eq!(f.calls.get(), 2);
    assert!(!f.files.path("mac-read").exists());
    // a context too short for any pass: the own kernels, said so
    let (source, way, line) = settle_with(&f.ask(None, 8, 200, true), &env(m1), &real_mac);
    assert_eq!((source, way), (Source::Measured, Way::Own));
    assert!(line.contains("context is too short"), "{line}");
    f.model.mac_read().set(Way::Process);
}

/// The lines of the log, as the "Help us" report will show them.
#[test]
fn a72_macauto_the_log_line_says_the_way_and_the_times() {
    let f = Fix::new("a72-macauto-line");
    let (_, _, line) = settle_with(&f.ask(None, 8, 2048, true), &env("x"), &real_mac);
    assert_eq!(line, "prompt on this Mac: Accelerate, 512 tokens per pass from 96 (trial x3: own kernels 32 tokens in 96 ms, 96 after 256; Accelerate 32 in 178, 256 in 416 ms; answer 9.4 and 9.6 ms; 2.2x expected)");
    let (_, _, line) = settle_with(&f.ask(None, 8, 2048, true), &env("x"), &|| Times { decode_lib: 0.0108, ..real_mac() });
    assert_eq!(line, "prompt on this Mac: the engine's own kernels (trial x3: own kernels 32 tokens in 96 ms, 96 after 256; Accelerate 32 in 178, 256 in 416 ms; answer 9.4 and 11 ms; slower answer after it)");
    // the line of the real M5 as the rule of a75 writes it (its late pass was never measured: taken as the first one), and the same with
    // the late pass that its real prompt speed implies
    let (_, _, line) = settle_with(&f.ask(None, 8, 2048, true), &env("x"), &|| m5(0.020, 0.098));
    assert_eq!(line, "prompt on this Mac: the engine's own kernels (trial x3: own kernels 32 tokens in 20 ms, 20 after 128; Accelerate 32 in 38, 128 in 98 ms; answer 5.4 and 5.4 ms; 0.9x, 1.2x needed)");
    let (_, _, line) = settle_with(&f.ask(None, 8, 2048, true), &env("x"), &|| m5(0.0363, 0.098));
    assert!(line.contains("in 20 ms, 36 after 128;") && line.ends_with("; 1.1x, 1.2x needed)"), "{line}");
    // long times: the report cuts a line at 200 characters
    let (_, _, line) = settle_with(&f.ask(None, 8, 2048, true), &env("x"), &|| Times { own: 0.4801, own_late: 1.2504, lib_small: 2.9001, lib_large: 9.1203, decode_own: 0.1201, decode_lib: 0.1402, long: 256, rounds: 1 });
    assert!(line.len() <= 200 && line.ends_with(')'), "{} characters: {line}", line.len());
    // a slow model was measured once, and the line says so; a trial that gave up says no count
    let (_, _, line) = settle_with(&f.ask(None, 8, 2048, true), &env("x"), &|| Times { rounds: 1, ..real_mac() });
    assert!(line.contains("(trial x1: own kernels 32 tokens in 96 ms,") && !line.contains("x3"), "{line}");
    let (_, _, line) = settle_with(&f.ask(None, 8, 2048, true), &env("x"), &gave_up);
    assert!(line.contains("(trial: own kernels 32 tokens in ? ms, ? after 256; Accelerate 32 in 3500, 256 in ? ms; answer ? and 400 ms;") && !line.contains("trial x"), "{line}");
    // the kept choice remembers how many rounds stand behind its times, and the length of its long pass
    let (_, _, line) = settle_with(&f.ask(Some("kept"), 8, 2048, true), &env("x"), &real_mac);
    assert!(line.contains("(trial x3: "), "{line}");
    let (source, _, line) = settle_with(&f.ask(Some("kept"), 8, 2048, true), &env("x"), &|| -> Times { panic!("no second trial") });
    assert_eq!(source, Source::Saved);
    assert!(line.contains("(earlier trial x3: own kernels 32 tokens in 96 ms, 96 after 256; Accelerate 32 in 178, 256 in 416 ms;") && line.len() <= 200, "{line}");
    f.model.mac_read().set(Way::Process);
    if !cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        assert!(report_line().is_none(), "only a load on a Mac leaves a line");
    }
}
