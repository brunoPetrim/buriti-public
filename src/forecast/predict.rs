//! What `Chronos3Pipeline.predict_df` does around the network, for one series (`src/chronos/chronos3/pipeline.py` `_forecast`, `_upsampled_rows`,
//! `_predict_upsampled`, and `trend.py`, commit 4d9f563e of `amazon-science/chronos-forecasting`; Apache License 2.0, Copyright Amazon.com, Inc. or its
//! affiliates; rewritten in Rust):
//!
//! * the forecast of the series turned upside down is turned back and averaged with the straight one, unless the smallest value is exactly 0;
//! * a short history (up to 1024 steps) is given with every step repeated 4 times, and every 4 steps of the answer are averaged;
//! * a daily or slower series that follows a line or only grows is also forecast from its differences, and the two forecasts are averaged;
//! * a series that was never negative gets no negative forecast, and a series of whole numbers gets whole numbers.

use std::sync::atomic::AtomicBool;

use super::{
    chronos3::{HIGH, LEVELS, LOW, MAX_PATCHES, MEDIAN, PATCH},
    plant,
};

/// `upsampling_factor`, `upsampling_max_history`
const FACTOR: usize = 4;
const MAX_HISTORY: usize = 1024;
/// `trend_min_r2`, `trend_min_observations`
const MIN_R2: f64 = 0.7;
const MIN_DIFFS: usize = 8;

/// A network that answers with the levels of `chronos3::levels()` for the next steps, as `LEVELS x steps` numbers. A missing value of the past is NaN.
pub(crate) trait Forecaster {
    fn quantiles(&self, ctx: &[f64], steps: usize, cancel: &AtomicBool) -> Result<Vec<f64>, String>;
}

/// Eight of ten values are expected between `low` and `high`.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Forecast {
    pub low: Vec<f64>,
    pub mid: Vec<f64>,
    pub high: Vec<f64>,
}

/// The next `steps` values. `daily`: a step is a day or longer (the trend is looked at only then, as in the makers' `predict_df`).
pub(crate) fn predict(net: &dyn Forecaster, ctx: &[f64], steps: usize, daily: bool, cancel: &AtomicBool) -> Result<Forecast, String> {
    if steps == 0 || steps > MAX_PATCHES * PATCH {
        return Err(format!("a forecast of {steps} steps"));
    }
    let first = ctx.iter().position(|v| v.is_finite()).ok_or("the series has no value")?;
    let repeat = FACTOR * steps <= MAX_PATCHES * PATCH && ctx.len() - first <= MAX_HISTORY;
    let mut out = both_ways(net, ctx, steps, repeat, cancel)?;
    if daily && ctx[ctx.len() - 1].is_finite() && is_trending(ctx) {
        let diffs: Vec<f64> = std::iter::once(f64::NAN).chain(ctx.windows(2).map(|w| w[1] - w[0])).collect();
        let summed = cumulate(&both_ways(net, &diffs, steps, repeat, cancel)?, steps, ctx[ctx.len() - 1]);
        out.iter_mut().zip(summed).for_each(|(a, b)| *a = (*a + b) / 2.0);
    }
    let mut known = ctx.iter().filter(|v| v.is_finite());
    if known.clone().all(|v| *v >= 0.0) {
        out.iter_mut().for_each(|v| *v = v.max(0.0));
    }
    if known.all(|v| *v == v.round()) {
        out.iter_mut().for_each(|v| *v = v.round_ties_even());
    }
    let row = |q: usize| out[q * steps..(q + 1) * steps].to_vec();
    Ok(Forecast { low: row(LOW), mid: row(MEDIAN), high: row(HIGH) })
}

/// The straight forecast averaged with the one of the series turned upside down (there the level q is the level 1 - q).
fn both_ways(net: &dyn Forecaster, ctx: &[f64], steps: usize, repeat: bool, cancel: &AtomicBool) -> Result<Vec<f64>, String> {
    let mut out = repeated(net, ctx, steps, repeat, cancel)?;
    if ctx.iter().copied().filter(|v| v.is_finite()).fold(f64::INFINITY, f64::min) == 0.0 {
        return Ok(out);
    }
    let down: Vec<f64> = ctx.iter().map(|v| -v).collect();
    let back = repeated(net, &down, steps, repeat, cancel)?;
    for q in 0..LEVELS {
        let mirror = if plant(5) { q } else { LEVELS - 1 - q };
        for s in 0..steps {
            out[q * steps + s] = (out[q * steps + s] - back[mirror * steps + s]) / 2.0;
        }
    }
    Ok(out)
}

fn repeated(net: &dyn Forecaster, ctx: &[f64], steps: usize, repeat: bool, cancel: &AtomicBool) -> Result<Vec<f64>, String> {
    if !repeat {
        return net.quantiles(ctx, steps, cancel);
    }
    let long: Vec<f64> = ctx[ctx.len().saturating_sub(MAX_HISTORY)..].iter().flat_map(|v| [*v; FACTOR]).collect();
    let v = net.quantiles(&long, FACTOR * steps, cancel)?;
    if plant(6) {
        return Ok(v.chunks_exact(FACTOR * steps).flat_map(|row| &row[..steps]).copied().collect());
    }
    Ok(v.chunks_exact(FACTOR).map(|c| c.iter().sum::<f64>() / FACTOR as f64).collect())
}

/// `trend.is_trending`: close to a line, or a running total, with enough pairs of neighbours.
pub(crate) fn is_trending(ctx: &[f64]) -> bool {
    ctx.windows(2).filter(|w| (w[1] - w[0]).is_finite()).count() >= MIN_DIFFS && (linear(ctx) || running_total(ctx))
}

fn linear(ctx: &[f64]) -> bool {
    let known: Vec<(f64, f64)> = ctx.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(t, v)| (t as f64, *v)).collect();
    let n = known.len().max(1) as f64;
    let (mt, my) = (known.iter().map(|k| k.0).sum::<f64>() / n, known.iter().map(|k| k.1).sum::<f64>() / n);
    let (mut tt, mut ty, mut yy) = (0.0, 0.0, 0.0);
    for (t, y) in known {
        tt += (t - mt) * (t - mt);
        ty += (t - mt) * (y - my);
        yy += (y - my) * (y - my);
    }
    yy > 0.0 && ty * ty / tt.max(1e-12) >= MIN_R2 * yy
}

/// Every known step goes one way and at least half of them move.
fn running_total(ctx: &[f64]) -> bool {
    let known: Vec<f64> = ctx.iter().copied().filter(|v| v.is_finite()).collect();
    let steps: Vec<f64> = known.windows(2).map(|w| w[1] - w[0]).collect();
    (steps.iter().all(|s| *s >= 0.0) || steps.iter().all(|s| *s <= 0.0)) && steps.iter().filter(|s| **s != 0.0).count() * 2 >= steps.len()
}

/// `trend.cumulate`: the median path adds the median differences to the last value; the distance of another level grows with the root of the sum of squares.
fn cumulate(diffs: &[f64], steps: usize, last: f64) -> Vec<f64> {
    let median = &diffs[MEDIAN * steps..(MEDIAN + 1) * steps];
    let start = if plant(14) { 0.0 } else { last };
    let mut out = Vec::with_capacity(diffs.len());
    for row in diffs.chunks_exact(steps) {
        let total: f64 = row.iter().zip(median).map(|(a, m)| a - m).sum();
        let sign = if total == 0.0 { 0.0 } else { total.signum() };
        let (mut level, mut squares) = (start, 0.0);
        for (a, m) in row.iter().zip(median) {
            level += m;
            squares += (a - m) * (a - m);
            out.push(level + sign * squares.sqrt());
        }
    }
    out
}
