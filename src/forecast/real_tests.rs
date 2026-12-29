//! The real file. Ignored: it needs `model.safetensors` of `amazon/chronos-3-mini` (or `-tiny`). Without the variable it only says what is missing.
//!
//! `BURITI_FORECAST_DIR`  the folder with `model.safetensors` (`models/forecast/chronos-3-mini` of the app)
//! `BURITI_FORECAST_CSV`  one number per line, oldest first (optional): forecast too, and printed with the comparison
//! `BURITI_FORECAST_REF`  a JSON file written by `tools/ci-forecast-reference.py` with the makers' own program (optional): compared step by step

use std::{path::Path, sync::atomic::AtomicBool, time::Instant};

use super::{
    chronos3::{Chronos3, HIGH, LEVELS, LOW, MEDIAN},
    predict::{predict, Forecaster},
    simple::{compare, find_season, Verdict},
};

fn env(k: &str) -> Option<String> {
    std::env::var(k).ok().filter(|v| !v.trim().is_empty())
}

#[test]
#[ignore = "needs the real forecast model: see the top of the file"]
fn a71_fore_real_file() {
    let Some(dir) = env("BURITI_FORECAST_DIR") else {
        eprintln!("NOT RUN: set BURITI_FORECAST_DIR");
        return;
    };
    let go = AtomicBool::new(false);
    let t = Instant::now();
    let net = Chronos3::load(Path::new(&dir)).expect("the model loads");
    println!("loaded in {:.2} s", t.elapsed().as_secs_f64());

    // ten years of months with a trend and a season, and a little noise that is always the same
    let truth: Vec<f64> = (0..132).map(|i| 200.0 + 1.5 * i as f64 + 40.0 * (i as f64 * std::f64::consts::TAU / 12.0).sin() + ((i * 7919) % 13) as f64 * 0.5).collect();
    let (past, future) = truth.split_at(120);
    let t = Instant::now();
    let f = predict(&net, past, 12, true, &go).expect("a forecast");
    println!("12 steps from 120: {:.2} s", t.elapsed().as_secs_f64());
    let mut error = 0.0;
    for i in 0..12 {
        println!("  {:>2}: true {:7.1}  low {:7.1}  middle {:7.1}  high {:7.1}", i + 1, future[i], f.low[i], f.mid[i], f.high[i]);
        assert!(f.low[i] <= f.mid[i] && f.mid[i] <= f.high[i]);
        error += (f.mid[i] - future[i]).abs() / 12.0;
    }
    println!("  mean error {error:.2} (the season moves 80 up and down)");
    let t = Instant::now();
    let c = compare(&net, past, 12, Some(12), true, &go).unwrap().unwrap();
    println!("comparison: {c:?} in {:.2} s", t.elapsed().as_secs_f64());
    // a weak limit on purpose: a network with one wrong piece draws a flat line here, which misses by about 25
    assert!(error < 12.0, "the season was not followed");
    assert!(c.model < c.last, "worse than repeating the last value");

    if let Some(csv) = env("BURITI_FORECAST_CSV") {
        let v: Vec<f64> = std::fs::read_to_string(csv).expect("the CSV").lines().filter_map(|l| l.trim().parse().ok()).collect();
        let season = find_season(&v);
        let c = compare(&net, &v, 12, season, true, &go).unwrap().expect("a comparison");
        println!("own data: {} values, season {season:?}, {c:?}{}", v.len(), if c.verdict == Verdict::Simple { " (the simple rule wins)" } else { "" });
        println!("  middle {:?}", predict(&net, &v, 12, true, &go).unwrap().mid);
    }

    if let Some(file) = env("BURITI_FORECAST_REF") {
        let v: serde_json::Value = serde_json::from_slice(&std::fs::read(file).expect("the reference")).expect("JSON");
        let list = |v: &serde_json::Value| -> Vec<f64> { v.as_array().expect("a list").iter().map(|x| x.as_f64().unwrap_or(f64::NAN)).collect() };
        for case in v["cases"].as_array().expect("cases") {
            let (name, ctx, steps) = (case["name"].as_str().unwrap(), list(&case["context"]), case["steps"].as_u64().unwrap() as usize);
            let scale = super::chronos3::loc_scale(&ctx).1;
            let worst = |got: &[f64], want: &[f64]| got.iter().zip(want).map(|(a, b)| (a - b).abs() / scale).fold(0f64, f64::max);
            // the network alone, then with everything around it
            let raw = net.quantiles(&ctx, steps, &go).unwrap();
            assert_eq!(raw.len(), LEVELS * steps);
            let row = |q: usize| &raw[q * steps..(q + 1) * steps];
            let alone = [("raw_low", LOW), ("raw_mid", MEDIAN), ("raw_high", HIGH)].iter().map(|(k, q)| worst(row(*q), &list(&case[*k]))).fold(0f64, f64::max);
            let f = predict(&net, &ctx, steps, true, &go).unwrap();
            let whole = worst(&f.low, &list(&case["low"])).max(worst(&f.mid, &list(&case["mid"]))).max(worst(&f.high, &list(&case["high"])));
            println!("against the makers' program, {name}: network {alone:.5}, whole {whole:.5} (in standard deviations of the series)");
            assert!(alone < 0.02 && whole < 0.02, "{name}");
        }
    }
}
