//! Tests of the activation side of the low-precision panel (round a74, `act.rs`). A child of `tests.rs`, so that the reference of
//! the rounding is the SAME table search that checks the conversion itself (`table`, `nearest`: the ONNX formulas evaluated bit by
//! bit in f64, and the nearest value found by looking at every code), not the code under test.
//!
//! Planted bugs (`BURITI_PLANT_A74_FP8ACT=n`, see `act.rs`) and the test that catches each:
//!   1, 2, 3  a74_fp8act_rounding_equals_the_table_search
//!   4        a74_fp8act_zeros_signs_and_values_that_are_not_finite
//!   5, 6     a74_fp8act_the_comparison_has_a_known_answer
//!   7, 8, 9  a74_fp8act_a_small_model_changes_and_the_plain_run_does_not
//! The tests that install the hook hold `imatrix::serial()`: the hook is one per process, shared with the importance matrix.
//!
//! Not covered here: the child process (only its lines, and a child that cannot be started), the route over HTTP, a real model
//! file (the ignored test at the end), the page.

use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};

use super::super::act::{self, argmax, compare, last_logits, measure, measure_bound, round_vector, to_json, well_formed, ChildCmd, GROUP};
use super::{nearest, table, Ref};
use super::{Layout, LAYOUTS};
use crate::imatrix::collect;
use crate::native::model::Model;

fn fixture(arch: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join(format!("{arch}.gguf"))
}

/// Ids below 256 exist in every vocabulary of the fixtures (bytes).
fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| 65 + ((i * 7 + 3) % 40) as u32).collect()
}

fn bits(l: &[f32]) -> Vec<u32> {
    l.iter().map(|x| x.to_bits()).collect()
}

/// A small generator with a fixed sequence (no crate): values in (-1, 1).
struct Lcg(u64);

impl Lcg {
    fn unit(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

/// The largest finite value of each layout, as the paper's table prints it (not read from `fp8.rs`).
fn top_of(l: Layout) -> f64 {
    if l == Layout::E4M3 {
        448.0
    } else {
        57344.0
    }
}

/// What `round_vector` must give, by another route: the scale of each group from the paper's largest value, the nearest code by
/// the search over the table of the ONNX formulas, the value of that code from the same table.
fn by_table(l: Layout, x: &[f32], group: usize) -> Vec<f32> {
    let t = table(l);
    let mut out = Vec::with_capacity(x.len());
    for g in x.chunks(group) {
        let amax = g.iter().fold(0f32, |m, v| m.max(v.abs()));
        if amax == 0.0 {
            out.extend_from_slice(g);
            continue;
        }
        let s = top_of(l) / amax as f64;
        for &v in g {
            let scaled = v as f64 * s;
            let Ref::Num(val) = t[nearest(l, scaled.abs()) as usize] else { panic!("the search gave a code that is not a number") };
            let signed = if v.is_sign_negative() { -val } else { val };
            out.push((signed / s) as f32);
        }
    }
    out
}

/// The rounding of a vector against the table search, bit for bit: three groups of very different sizes of numbers (so one scale
/// for the whole vector gives another answer), a last group that is not full, zeros of both signs inside a group, values far under
/// the largest one (the subnormal codes), and a dense sweep of one group. Catches plants 1, 2 and 3.
#[test]
fn a74_fp8act_rounding_equals_the_table_search() {
    let mut rng = Lcg(0x00A7_4F98);
    let mut x: Vec<f32> = Vec::new();
    for (count, size) in [(GROUP, 1.0f32), (GROUP, 3000.0), (GROUP, 0.002), (44, 17.0)] {
        for i in 0..count {
            let u = rng.unit();
            // a third of the values are far smaller than the largest of their group
            x.push(match i % 3 {
                0 => u * size,
                1 => u * size * 0.01,
                _ => u * size * 0.0001,
            });
        }
    }
    x[5] = 0.0;
    x[6] = -0.0;
    x[GROUP + 1] = 3000.0; // the largest value of its group, exactly
    for l in LAYOUTS {
        let want = by_table(l, &x, GROUP);
        let mut got = x.clone();
        assert_eq!(round_vector(l, &mut got, GROUP), 0, "{}: no group was left out", l.name());
        for (i, (g, w)) in got.iter().zip(&want).enumerate() {
            assert_eq!(g.to_bits(), w.to_bits(), "{} value {i}: {} was rounded to {g}, the table search gives {w}", l.name(), x[i]);
        }
        assert_ne!(bits(&got), bits(&x), "{}: the rounding changed nothing", l.name());
        // the largest value of a group lands on the largest number of the layout and comes back as itself
        assert!((got[GROUP + 1] - 3000.0).abs() <= 3000.0 * 1e-6, "{}: the largest value became {}", l.name(), got[GROUP + 1]);
        // a rounded value is never farther than half a step of its binade: 1/16 of the value for 3 fraction bits, 1/8 for 2, or the
        // smallest step of the layout for the tiny ones (scaled back)
        let frac = if l == Layout::E4M3 { 16.0 } else { 8.0 };
        for (gi, g) in x.chunks(GROUP).enumerate() {
            let amax = g.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
            let tiny = amax / top_of(l) * if l == Layout::E4M3 { 2f64.powi(-9) } else { 2f64.powi(-16) };
            for (k, v) in g.iter().enumerate() {
                let r = got[gi * GROUP + k] as f64;
                let lim = (v.abs() as f64 / frac).max(tiny) * 1.0001;
                assert!((r - *v as f64).abs() <= lim, "{}: {v} became {r}, farther than half a step", l.name());
            }
        }
    }
    // the two layouts do not give the same vector
    let (mut a, mut b) = (x.clone(), x.clone());
    round_vector(Layout::E4M3, &mut a, GROUP);
    round_vector(Layout::E5M2, &mut b, GROUP);
    assert_ne!(bits(&a), bits(&b), "E5M2 gave the vector of E4M3");
    // a dense sweep of one group whose largest value is 1: 4000 values from 0 to 1 and their negatives, in groups of 128
    let sweep: Vec<f32> = (0..=4000).flat_map(|k| [k as f32 / 4000.0, -(k as f32) / 4000.0]).collect();
    for l in LAYOUTS {
        for chunk in sweep.chunks(GROUP - 1) {
            let mut v = chunk.to_vec();
            v.push(1.0); // every group of the sweep has the same scale
            let want = by_table(l, &v, GROUP);
            let mut got = v.clone();
            round_vector(l, &mut got, GROUP);
            assert_eq!(bits(&got), bits(&want), "{}: the sweep around {}", l.name(), chunk[0]);
        }
    }
    // another group size: the scale follows the groups that were asked for
    for l in LAYOUTS {
        let mut got = x.clone();
        round_vector(l, &mut got, 32);
        assert_eq!(bits(&got), bits(&by_table(l, &x, 32)), "{}: groups of 32", l.name());
    }
}

/// Zeros stay zeros with their sign, a group with a value that is not finite is left as it is and counted, and the odd shapes (an
/// empty vector, one value, a group size of zero) do not panic. Catches plant 4.
#[test]
fn a74_fp8act_zeros_signs_and_values_that_are_not_finite() {
    for l in LAYOUTS {
        let mut z = vec![0.0f32; GROUP + 10];
        z[3] = -0.0;
        let before = bits(&z);
        assert_eq!(round_vector(l, &mut z, GROUP), 0);
        assert_eq!(bits(&z), before, "{}: a group of zeros changed (a division by zero gives NaN)", l.name());
        // zeros inside a group that has other values keep their sign too
        let mut v = vec![0.0f32, -0.0, 1.0, -1.0, 0.5];
        round_vector(l, &mut v, GROUP);
        assert_eq!(bits(&v), bits(&[0.0f32, -0.0, 1.0, -1.0, 0.5]), "{}: exact values and the signs of zero", l.name());
        // the first group holds an infinity, the third a NaN: both untouched and counted, the second is rounded
        let mut x: Vec<f32> = (0..3 * GROUP).map(|i| (i as f32 * 0.37).sin()).collect();
        x[7] = f32::INFINITY;
        x[2 * GROUP + 9] = f32::NAN;
        let before = x.clone();
        assert_eq!(round_vector(l, &mut x, GROUP), 2, "{}: two groups hold a value that is not finite", l.name());
        assert_eq!(bits(&x[..GROUP]), bits(&before[..GROUP]));
        assert_eq!(bits(&x[2 * GROUP..]), bits(&before[2 * GROUP..]));
        assert_ne!(bits(&x[GROUP..2 * GROUP]), bits(&before[GROUP..2 * GROUP]), "{}: the clean group was not rounded", l.name());
        assert!(x[GROUP..2 * GROUP].iter().all(|v| v.is_finite()));
        // odd shapes
        assert_eq!(round_vector(l, &mut [], GROUP), 0);
        let mut one = [0.3f32];
        round_vector(l, &mut one, 0);
        assert!((one[0] - 0.3).abs() < 1e-6, "{}: one value alone is the largest of its group and comes back as itself, it became {}", l.name(), one[0]);
    }
}

/// The comparison of two runs on numbers worked out by hand. Catches plants 5 and 6.
#[test]
fn a74_fp8act_the_comparison_has_a_known_answer() {
    let plain = [0.0f32, 1.0, 2.0, 3.0];
    let other = [0.0f32, 1.0, 2.5, 5.0];
    let d = compare(&plain, &other).expect("two runs of the same length");
    assert_eq!(d.max_abs, 2.0);
    assert_eq!(d.mean_abs, 0.625, "(0 + 0 + 0.5 + 2) / 4");
    assert_eq!((d.top1_plain, d.top1), (3, 3));
    // the log-probabilities by the long road: exp, sum, divide, ln
    let lp = |l: &[f32]| -> Vec<f64> {
        let e: Vec<f64> = l.iter().map(|v| (*v as f64).exp()).collect();
        let s: f64 = e.iter().sum();
        e.iter().map(|x| (x / s).ln()).collect()
    };
    let (a, b) = (lp(&plain), lp(&other));
    let want: f64 = (0..4).map(|i| (a[i] - b[i]).abs()).sum::<f64>() / 4.0;
    assert!((d.top10 - want).abs() < 1e-12, "the mean change of the log-probabilities is {}, by hand {want}", d.top10);
    // the same run twice: nothing
    let same = compare(&plain, &plain).unwrap();
    assert_eq!((same.max_abs, same.mean_abs, same.top10, same.top1), (0.0, 0.0, 0.0, 3));
    // the first choice moves
    let moved = compare(&plain, &[0.0, 4.0, 2.0, 3.0]).unwrap();
    assert_eq!((moved.top1_plain, moved.top1), (3, 1), "a changed first choice must be seen");
    assert_eq!((moved.max_abs, moved.mean_abs), (3.0, 0.75));
    // only the ten most likely tokens of the plain run count for the log-probabilities
    let mut big = vec![0.0f32; 50];
    for (i, v) in big.iter_mut().enumerate().take(10) {
        *v = 20.0 + i as f32;
    }
    let mut big2 = big.clone();
    big2[40] = 1.0; // a token far from the top: it moves the sum of the probabilities by almost nothing
    let d = compare(&big, &big2).unwrap();
    assert!(d.max_abs == 1.0 && d.top10 < 1e-6 && d.top1 == 9, "{d:?}");
    // a tie: the first of the largest
    assert_eq!(argmax(&[1.0, 5.0, 5.0, 2.0]), 1);
    // what cannot be compared
    assert!(compare(&[], &[]).is_none() && compare(&plain, &plain[..3]).is_none());
    assert!(compare(&plain, &[0.0, f32::NAN, 2.0, 3.0]).is_none() && compare(&[f32::INFINITY, 0.0], &[0.0, 0.0]).is_none());
}

/// A whole measurement on a synthetic model of the fixtures, with the real loader and kernels: the plain run repeats itself bit
/// for bit, the rounded runs change the logits, every number of the report is the one a second computation in this test gives,
/// a run in which nothing was rounded is refused, and the hook is left free. Catches plants 7, 8 and 9.
#[test]
fn a74_fp8act_a_small_model_changes_and_the_plain_run_does_not() {
    let _g = crate::imatrix::serial();
    let m = Model::load(&fixture("llama")).expect("the llama fixture");
    let other_model = Model::load(&fixture("qwen2")).expect("the qwen2 fixture");
    let ids = tokens(12);
    let cancel = AtomicBool::new(false);
    assert!(!collect::active(), "no hook installed before the measurement");
    let (mm, tensors) = m.imatrix_source();

    // the hook itself: a rounder that changes nothing gives the same bits (and was called), one that changes the input changes the answer
    let plain = last_logits(&m, &ids);
    assert_eq!(bits(&plain), bits(&last_logits(&m, &ids)), "the same run twice must give the same bits");
    {
        let g = collect::install_rounder(mm, Box::new(|_x: &mut [f32]| {})).expect("the hook is free");
        assert_eq!(bits(&last_logits(&m, &ids)), bits(&plain), "a rounder that changes nothing changed the logits");
        let (products, vectors) = g.counts();
        assert!(products > 0 && vectors >= products, "the hook was not called: {products} products, {vectors} vectors");
        assert!(collect::install_rounder(mm, Box::new(|_x: &mut [f32]| {})).is_err(), "one rounder at a time");
        assert!(collect::install(collect::Collector::for_model(mm, tensors)).is_err(), "no collector while a rounder is installed");
    }
    assert!(!collect::active(), "dropping the guard frees the hook");
    {
        let _g = collect::install_rounder(mm, Box::new(|x: &mut [f32]| x.iter_mut().for_each(|v| *v *= 0.5))).expect("the hook is free");
        assert_ne!(bits(&last_logits(&m, &ids)), bits(&plain), "the engine did not multiply the vector the rounder gave back");
    }
    {
        // a rounder bound to another model never touches this one
        let g = collect::install_rounder(other_model.imatrix_source().0, Box::new(|x: &mut [f32]| x.iter_mut().for_each(|v| *v = 0.0))).expect("the hook is free");
        assert_eq!(bits(&last_logits(&m, &ids)), bits(&plain), "a rounder of another model changed this one");
        assert_eq!(g.counts(), (0, 0));
    }

    // the measurement
    let r = measure(&m, &ids, &cancel).expect("the llama fixture can be measured");
    assert!(!collect::active(), "the rounder was left installed after the measurement");
    assert_eq!((r.tokens, r.vocab, r.group), (12, plain.len(), GROUP));
    assert_eq!(r.repeat_max, 0.0, "two plain runs differ");
    assert_eq!(r.rows.iter().map(|w| w.layout).collect::<Vec<_>>(), LAYOUTS.to_vec());
    assert_eq!(r.int8, std::env::var_os("BURITI_FLOAT_ACT").is_none());
    for w in &r.rows {
        // the same numbers by a second computation: the rounder installed here, the comparison called here
        let l = w.layout;
        let g = collect::install_rounder(mm, Box::new(move |x: &mut [f32]| {
            round_vector(l, x, GROUP);
        }))
        .expect("the hook is free");
        let got = last_logits(&m, &ids);
        let counts = g.counts();
        drop(g);
        let want = compare(&plain, &got).expect("finite logits");
        assert_eq!(w.diff, want, "{}: the report is not the comparison of the plain run with the rounded run", l.name());
        assert_eq!((w.products, w.vectors), counts, "{}", l.name());
        assert!(w.products > 0 && w.skipped_groups == 0);
        assert!(w.diff.max_abs > 0.0 && w.diff.mean_abs > 0.0 && w.diff.mean_abs <= w.diff.max_abs, "{}: rounding the activations changed nothing: {:?}", l.name(), w.diff);
        assert!(w.diff.top10.is_finite() && w.diff.top1_plain == argmax(&plain) && w.diff.top1 == argmax(&got));
    }
    assert_ne!(r.rows[0].diff, r.rows[1].diff, "E4M3 and E5M2 gave the same numbers");
    // the JSON of the route
    let j = to_json("llama.gguf", &r);
    assert!(well_formed(&j), "{j}");
    assert_eq!((j["model"].as_str(), j["prompt"].as_str(), j["tokens"].as_u64(), j["group"].as_u64()), (Some("llama.gguf"), Some(act::PROMPT), Some(12), Some(GROUP as u64)));
    assert_eq!((j["rows"][0]["layout"].as_str(), j["rows"][1]["layout"].as_str()), (Some("E4M3"), Some("E5M2")));
    assert_eq!(j["rows"][0]["max_abs"].as_f64(), Some(r.rows[0].diff.max_abs));
    assert_eq!(j["rows"][1]["top1_same"].as_bool(), Some(r.rows[1].diff.top1 == r.rows[1].diff.top1_plain));
    let mut broken = j.clone();
    broken["rows"][1]["products"] = serde_json::json!(0);
    assert!(!well_formed(&broken), "a report in which nothing was rounded is not a report");
    let mut broken = j.clone();
    broken["rows"].as_array_mut().unwrap().pop();
    assert!(!well_formed(&broken) && !well_formed(&super::measure::unavailable("failed")) && !well_formed(&serde_json::json!({})));

    // nothing was rounded (the rounder listens to another file): refused, never "no change"
    assert_eq!(measure_bound(&m, other_model.imatrix_source().0, &ids, &cancel), Err("nothing"));
    assert!(!collect::active());
    // refusals with their reasons
    assert_eq!(measure(&m, &[], &cancel), Err("failed"));
    cancel.store(true, Ordering::SeqCst);
    assert_eq!(measure(&m, &ids, &cancel), Err("cancelled"));
    cancel.store(false, Ordering::SeqCst);
    {
        let _c = collect::install(collect::Collector::for_model(mm, tensors)).ok().expect("the hook is free");
        assert_eq!(measure(&m, &ids, &cancel), Err("busy"), "the hook is in use by the importance matrix");
    }
    assert!(!collect::active());
    // a model with its own forward code is refused, not measured in part
    let q35 = Model::load(&fixture("qwen35")).expect("the qwen35 fixture");
    assert_eq!(measure(&q35, &ids, &cancel), Err("arch"));
    // and the first model still gives the logits it gave at the start
    assert_eq!(bits(&last_logits(&m, &ids)), bits(&plain));
}

/// The lines of the child, how it is started, and a child that cannot be started.
#[test]
fn a74_fp8act_the_child_lines_and_the_route() {
    let rep = serde_json::json!({ "available": false, "reason": "arch" });
    let line = act::encode_end(&rep);
    assert!(!line.contains('\n') && line.len() < crate::lora_child::MAX_LINE);
    assert_eq!(act::decode_end(&line), Some(rep.clone()));
    assert_eq!(act::decode_end(&format!("  {line}\r\n")), Some(rep));
    for bad in ["", "hello", "{}", "[1]", r#"{"v":2,"t":"end","report":{}}"#, r#"{"v":1,"t":"update","report":{}}"#, r#"{"v":1,"t":"end"}"#, r#"{"v":1,"t":"end","report":"x"}"#] {
        assert_eq!(act::decode_end(bad), None, "{bad:?}");
    }
    let c = ChildCmd::production();
    assert_eq!(c.args, vec![act::CHILD_ARG.to_string()]);
    assert!(c.env.iter().any(|(k, v)| k == "BURITI_NO_REPACK" && v == "1") && c.limit == act::LIMIT);
    assert_eq!(c.env.iter().any(|(k, _)| k == "BURITI_FLOAT_ACT"), std::env::var_os("BURITI_LOWPREC_FLOAT").is_some_and(|v| v == "1"));
    // a program that is not there: a clean "failed", at once
    let missing = ChildCmd { exe: PathBuf::from("a74-no-such-program-anywhere"), args: Vec::new(), env: Vec::new(), limit: std::time::Duration::from_secs(5) };
    let t0 = std::time::Instant::now();
    assert_eq!(act::run_in_child(&missing, Path::new("x.gguf"), 2, &AtomicBool::new(false)), super::measure::unavailable("failed"));
    assert!(t0.elapsed() < std::time::Duration::from_secs(5));
    // the route is behind the same row of the network gate as the weights panel, and the memory rule is the file plus 1.5 GB
    assert_eq!(crate::lan::route_row("/api/lowprec/activations"), Some(crate::lan::RouteClass::Manage));
    assert_eq!(super::super::api::act_memory_need(1 << 30), (1 << 30) + (1536 << 20));
    assert_eq!(super::super::api::act_memory_need(u64::MAX), u64::MAX);
}

/// A real file: `BURITI_TEST_MODEL=<file.gguf>` and run this test alone with `--ignored --nocapture` (through the guard script of
/// the machine: it RUNS the model, four times, on a sentence of a few tokens, in this process). It prints the JSON of the route and
/// the time. `BURITI_FLOAT_ACT=1` takes the engine's 8-bit integer step away (float kernels: read the machine rules first).
#[test]
#[ignore]
fn a74_fp8act_real_file() {
    let Ok(path) = std::env::var("BURITI_TEST_MODEL") else {
        eprintln!("BURITI_TEST_MODEL is not set: nothing measured");
        return;
    };
    let _g = crate::imatrix::serial();
    let t0 = std::time::Instant::now();
    let v = act::run_file(Path::new(&path), &AtomicBool::new(false));
    println!("{}", serde_json::to_string_pretty(&v).unwrap());
    println!("wall time: {} ms (the load of the file included)", t0.elapsed().as_millis());
    assert!(well_formed(&v), "{v}");
    assert_eq!(v["repeat_max"].as_f64(), Some(0.0), "two plain runs differ");
    for r in v["rows"].as_array().unwrap() {
        assert!(r["max_abs"].as_f64().unwrap() > 0.0, "{r}");
    }
}
