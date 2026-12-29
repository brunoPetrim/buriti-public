//! The steps around the network, the simple rules, the comparison and the series of a table, with networks that are one line long.

use std::sync::atomic::AtomicBool;

use super::{
    chronos3::{LEVELS, MEDIAN},
    predict::{is_trending, predict, Forecaster},
    series::{build, Repeat, Step},
    simple::{compare, find_season, last_season, last_value, windows, Rule, Verdict},
};
use crate::sheets::{
    dec::{days_from_civil, Dec},
    table::{ColType, Column, Table, Value},
};

/// Fills every level: the middle value plus 0.1 for each level above it.
fn levels_of(mid: Vec<f64>) -> Vec<f64> {
    (0..LEVELS).flat_map(|q| mid.iter().map(move |m| m + (q as f64 - MEDIAN as f64) * 0.1).collect::<Vec<_>>()).collect()
}

/// Says the last value (plus something) again.
pub(super) struct Naive(pub f64);

impl Forecaster for Naive {
    fn quantiles(&self, ctx: &[f64], steps: usize, _: &AtomicBool) -> Result<Vec<f64>, String> {
        // the same answer upside down for the series upside down
        let last = last_value(ctx, 1)[0];
        Ok(levels_of(vec![last + self.0 * last.signum(); steps]))
    }
}

/// The last value times 1, 2, 3...
struct Ramp;

impl Forecaster for Ramp {
    fn quantiles(&self, ctx: &[f64], steps: usize, _: &AtomicBool) -> Result<Vec<f64>, String> {
        let last = last_value(ctx, 1)[0];
        Ok(levels_of((1..=steps).map(|s| last * s as f64).collect()))
    }
}

/// Knows the season (every step arrives four times).
struct Seasonal(usize);

impl Forecaster for Seasonal {
    fn quantiles(&self, ctx: &[f64], steps: usize, _: &AtomicBool) -> Result<Vec<f64>, String> {
        Ok(levels_of((0..steps).map(|i| ctx[ctx.len() - 4 * self.0 + i % (4 * self.0)]).collect()))
    }
}

static GO: AtomicBool = AtomicBool::new(false);

fn close(a: &[f64], b: &[f64]) {
    assert!(a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() < 1e-9), "{a:?} is not {b:?}");
}

/// Values that go up and down around 20.5 and end at `end`.
fn restless(n: usize, end: f64) -> Vec<f64> {
    let mut v: Vec<f64> = (0..n).map(|i| 20.5 + ((i * 7) % 5) as f64).collect();
    v[n - 1] = end;
    v
}

// ------------------------------------------------------------------------------------------------ around the network

#[test]
fn a71_fore_the_mirrored_forecast_is_turned_back() {
    let f = predict(&Naive(0.0), &restless(30, 20.5), 3, false, &GO).unwrap();
    close(&f.mid, &[20.5; 3]);
    close(&f.low, &[16.5; 3]);
    close(&f.high, &[24.5; 3]);
}

#[test]
fn a71_fore_a_short_history_is_repeated_and_averaged_back() {
    let f = predict(&Ramp, &restless(30, 20.5), 3, false, &GO).unwrap();
    close(&f.mid, &[20.5 * 2.5, 20.5 * 6.5, 20.5 * 10.5]);
    // four times 300 steps do not fit in one pass, and 1025 past steps are too many: then every step counts once
    let f = predict(&Ramp, &restless(30, 20.5), 300, false, &GO).unwrap();
    close(&f.mid[..2], &[20.5, 41.0]);
    let f = predict(&Ramp, &restless(1025, 20.5), 2, false, &GO).unwrap();
    close(&f.mid, &[20.5, 41.0]);
}

#[test]
fn a71_fore_a_trend_is_also_forecast_from_its_differences() {
    let line: Vec<f64> = (0..30).map(|i| 100.5 + 2.0 * i as f64).collect();
    let last = 158.5;
    // half says "the same again", half adds 2 at every step; the distance to the low line grows with the root of the steps
    let f = predict(&Naive(0.0), &line, 4, true, &GO).unwrap();
    close(&f.mid, &[last + 1.0, last + 2.0, last + 3.0, last + 4.0]);
    let low: Vec<f64> = (1..=4).map(|k| last + k as f64 - 4.0 * (1.0 + (k as f64).sqrt()) / 2.0).collect();
    close(&f.low, &low);
    // rows without dates, or steps shorter than a day, are left alone
    close(&predict(&Naive(0.0), &line, 4, false, &GO).unwrap().mid, &[last; 4]);
    assert!(is_trending(&line) && !is_trending(&line[..8]), "eight differences are needed");
    assert!(!is_trending(&restless(40, 20.5)));
    let total: Vec<f64> = (0..40).map(|i| if i < 30 { (i / 2) as f64 } else { 500.0 * i as f64 }).collect();
    assert!(is_trending(&total), "a running total that is no line");
}

#[test]
fn a71_fore_no_negative_and_no_broken_numbers_where_there_were_none() {
    let f = predict(&Naive(0.0), &restless(30, 1.5), 1, false, &GO).unwrap();
    assert_eq!((f.low[0], f.mid[0], f.high[0]), (0.0, 1.5, 5.5));
    let whole: Vec<f64> = restless(30, 20.5).iter().map(|v| v + 0.5).collect();
    let f = predict(&Naive(0.26), &whole, 1, false, &GO).unwrap();
    assert_eq!((f.low[0], f.mid[0], f.high[0]), (17.0, 21.0, 25.0));
    let below: Vec<f64> = restless(30, 20.5).iter().map(|v| v - 40.0).collect();
    assert!(predict(&Naive(0.0), &below, 1, false, &GO).unwrap().low[0] < -20.0);
    assert!(predict(&Naive(0.0), &[f64::NAN; 20], 1, false, &GO).is_err());
}

// ------------------------------------------------------------------------------------------------ the simple rules

#[test]
fn a71_fore_the_simple_rules() {
    let week: Vec<f64> = (0..21).map(|i| (i % 7) as f64).collect();
    close(&last_season(&week, 7, 9), &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 0.0, 1.0]);
    let mut gap = week.clone();
    gap[14] = f64::NAN; // a gap in the last season is read from the one before
    close(&last_season(&gap, 7, 2), &[0.0, 1.0]);
    close(&last_value(&[1.0, 2.0, f64::NAN], 2), &[2.0, 2.0]);
}

#[test]
fn a71_fore_a_season_is_found_only_when_there_is_one() {
    let year: Vec<f64> = (0..60).map(|i| 50.0 + 0.8 * i as f64 + 10.0 * (i as f64 * std::f64::consts::TAU / 12.0).sin()).collect();
    assert_eq!(find_season(&year), Some(12));
    let mut gaps = year.clone();
    gaps[20] = f64::NAN;
    gaps[33] = f64::NAN;
    assert_eq!(find_season(&gaps), Some(12));
    let mut state = 88172645463325252u64;
    let noise: Vec<f64> = (0..80)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            (state >> 44) as f64
        })
        .collect();
    assert_eq!(find_season(&noise), None);
    assert_eq!(find_season(&(0..40).map(f64::from).collect::<Vec<_>>()), None, "a line has no season");
    assert_eq!(find_season(&[5.0; 40]), None);
}

#[test]
fn a71_fore_at_least_half_of_the_column_is_left_to_learn_from() {
    assert_eq!(windows(12, 12), (2, 3));
    assert_eq!(windows(100, 12), (3, 12));
    assert_eq!(windows(100, 1), (6, 1));
    assert_eq!(windows(48, 30), (2, 12));
    for n in 12..200 {
        for steps in [1, 2, 5, 12, 365] {
            let (count, each) = windows(n, steps);
            assert!(count >= 1 && count * each * 2 <= n && each <= steps, "{n} {steps}");
        }
    }
}

#[test]
fn a71_fore_the_comparison_never_shows_the_hidden_part() {
    // a network that repeats the last value has exactly the error of the rule that does the same
    let v: Vec<f64> = (0..40).map(|i| 3.5 + i as f64).collect();
    let c = compare(&Naive(0.0), &v, 4, None, false, &GO).unwrap().unwrap();
    assert_eq!((c.windows, c.each, c.hidden), (3, 4, 12));
    assert!((c.model - 2.5).abs() < 1e-9 && (c.last - 2.5).abs() < 1e-9, "{c:?}");
    assert_eq!((c.verdict, c.best, c.season), (Verdict::Same, Rule::Last, None));
    assert_eq!(c.inside, 1.0);
}

#[test]
fn a71_fore_the_verdict_says_when_the_simple_rule_wins() {
    let week: Vec<f64> = (0..56).map(|i| 10.5 + ((i % 7) * (i % 7)) as f64).collect();
    // the season rule is perfect here
    let c = compare(&Naive(3.0), &week, 7, Some(7), false, &GO).unwrap().unwrap();
    assert_eq!((c.verdict, c.best, c.season), (Verdict::Simple, Rule::Season, Some(0.0)), "{c:?}");
    // the network that knows the season beats the only rule there is
    let c = compare(&Seasonal(7), &week, 7, None, false, &GO).unwrap().unwrap();
    assert!(c.verdict == Verdict::Model && c.model < 1e-9 && c.last > 1.0, "{c:?}");
    // both perfect: no winner
    let c = compare(&Seasonal(7), &week, 7, Some(7), false, &GO).unwrap().unwrap();
    assert_eq!(c.verdict, Verdict::Same, "{c:?}");
    // a season that does not fit before the first hidden part is not used
    assert_eq!(compare(&Naive(0.0), &week, 7, Some(36), false, &GO).unwrap().unwrap().season, None);
    // hidden gaps are not counted, and nothing but gaps is no comparison
    let mut gaps = week.clone();
    gaps[50] = f64::NAN;
    assert_eq!(compare(&Naive(0.0), &gaps, 7, None, false, &GO).unwrap().unwrap().hidden, 20);
}

// ------------------------------------------------------------------------------------------------ the series of a table

pub(super) fn day(y: i32, m: u32, d: u32) -> i32 {
    days_from_civil(y, m, d).unwrap()
}

pub(super) fn table(rows: &[(Option<i32>, Option<&str>)]) -> Table {
    Table {
        label: "sales.csv".into(),
        sheet: String::new(),
        sheets: vec![],
        header: true,
        cols: vec![Column { name: "When".into(), ty: ColType::Date }, Column { name: "Sold".into(), ty: ColType::Dec }, Column { name: "Note".into(), ty: ColType::Text }],
        data: vec![
            rows.iter().map(|r| r.0.map_or(Value::Null, Value::Date)).collect(),
            rows.iter().map(|r| r.1.map_or(Value::Null, |v| Value::Num(Dec::parse(v).unwrap()))).collect(),
            rows.iter().map(|_| Value::Text("x".into())).collect(),
        ],
        rows: rows.len(),
        first_row: 1,
    }
}

fn on(days: &[i32]) -> Table {
    table(&days.iter().map(|d| (Some(*d), Some("1.50"))).collect::<Vec<_>>())
}

fn code(e: Result<super::series::Series, String>) -> String {
    crate::errcode::code_of(&e.expect_err("refused")).expect("a coded error")
}

#[test]
fn a71_fore_months_keep_their_day() {
    let ends: Vec<i32> = (1..=12).map(|m| day(2024, m, crate::sheets::dec::days_in_month(2024, m))).collect();
    let s = build(&on(&ends), Some(0), 1, None).unwrap();
    assert_eq!((s.step, s.values.len(), s.gaps(), s.decimals), (Step::Months(1, 31), 12, 0, 1));
    assert_eq!((s.label(1), s.label(11), s.label(12), s.label(13)), ("2024-02-29".into(), "2024-12-31".into(), "2025-01-31".into(), "2025-02-28".into()));
    // quarters, with one missing
    let quarters: Vec<i32> = (0..14).filter(|q| *q != 5).map(|q| day(2020 + q / 4, (q % 4) as u32 * 3 + 1, 1)).collect();
    let s = build(&on(&quarters), Some(0), 1, None).unwrap();
    assert_eq!((s.step, s.step.usual_season(), s.values.len(), s.gaps()), (Step::Months(3, 1), Some(4), 14, 1));
    assert!(s.values[5].is_nan());
    assert_eq!(s.label(14), "2023-07-01");
}

#[test]
fn a71_fore_days_weeks_and_working_days() {
    // Monday 2024-01-01; three weeks without the weekends
    let work: Vec<i32> = (0..19).filter(|i| i % 7 < 5).map(|i| day(2024, 1, 1) + i).collect();
    let s = build(&on(&work), Some(0), 1, None).unwrap();
    assert_eq!((s.step, s.values.len(), s.gaps()), (Step::Business, 15, 0));
    assert_eq!((s.label(5), s.label(14), s.label(15)), ("2024-01-08".into(), "2024-01-19".into(), "2024-01-22".into()));
    // a missing day is a gap; the rows may come in any order
    let mut days: Vec<i32> = (0..20).filter(|i| *i != 6).map(|i| day(2024, 2, 20) + i).collect();
    days.reverse();
    let s = build(&on(&days), Some(0), 1, None).unwrap();
    assert_eq!((s.step, s.values.len(), s.gaps()), (Step::Days(1), 20, 1));
    assert!(s.values[6].is_nan() && s.label(10) == "2024-03-01" && s.label(20) == "2024-03-11");
    // twelve dates four weeks apart fall in twelve different months and are still weeks
    let weeks: Vec<i32> = (0..12).map(|i| day(2024, 1, 3) + 28 * i).collect();
    let s = build(&on(&weeks), Some(0), 1, None).unwrap();
    assert_eq!((s.step, s.step.name(), s.gaps()), (Step::Days(28), ("week", 4), 0));
    let far: Vec<i32> = (0..12).map(|i| day(2024, 1, 1) + i * i * 9 + i).collect();
    assert_eq!(code(build(&on(&far), Some(0), 1, None)), "err_fc_irregular");
}

#[test]
fn a71_fore_repeated_dates_ask_what_to_do() {
    let mut rows: Vec<(Option<i32>, Option<&str>)> = (0..14).map(|i| (Some(day(2024, 5, 1) + i), Some("2"))).collect();
    rows.push((Some(day(2024, 5, 3)), Some("5")));
    rows.push((None, Some("9")));
    let t = table(&rows);
    assert_eq!(code(build(&t, Some(0), 1, None)), "err_fc_repeated");
    let s = build(&t, Some(0), 1, Some(Repeat::Sum)).unwrap();
    assert_eq!((s.values[2], s.values[3], s.values.len(), s.skipped, s.decimals), (7.0, 2.0, 14, 1, 0));
    let s = build(&t, Some(0), 1, Some(Repeat::Mean)).unwrap();
    assert_eq!((s.values[2], s.decimals), (3.5, 2));
}

#[test]
fn a71_fore_empty_cells_at_the_ends_are_not_steps() {
    let mut rows: Vec<(Option<i32>, Option<&str>)> = vec![(None, None), (None, None)];
    rows.extend((0..13).map(|i| (None, if i == 4 { None } else { Some("1.25") })));
    rows.push((None, None));
    let s = build(&table(&rows), None, 1, None).unwrap();
    assert_eq!((s.step, s.values.len(), s.gaps(), s.decimals), (Step::Row, 13, 1, 2));
    assert_eq!((s.label(0), s.label(13)), ("3".into(), "16".into()));
    // with dates: the days that were already written down for the future are the first ones that are forecast
    let mut rows: Vec<(Option<i32>, Option<&str>)> = (0..14).map(|i| (Some(day(2024, 5, 1) + i), Some("2"))).collect();
    rows.push((Some(day(2024, 5, 15)), None));
    assert_eq!(build(&table(&rows), Some(0), 1, None).unwrap().label(14), "2024-05-15");
}

#[test]
fn a71_fore_a_column_that_cannot_be_used_is_refused() {
    let t = on(&(0..11).map(|i| day(2024, 5, 1) + i).collect::<Vec<_>>());
    assert_eq!(code(build(&t, Some(0), 1, None)), "err_fc_short");
    assert_eq!(code(build(&t, None, 1, None)), "err_fc_short");
    assert_eq!(code(build(&t, None, 2, None)), "err_fc_not_number");
    assert_eq!(code(build(&t, Some(2), 1, None)), "err_fc_not_date");
    assert_eq!(code(build(&t, Some(9), 1, None)), "err_sheet_unknown");
}
