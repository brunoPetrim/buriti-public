//! The two simple rules every forecast has to beat, and the comparison on the person's own data.
//!
//! The last part of the column is hidden, up to `MAX_WINDOWS` times (each time one part further back), the model and the rules forecast it from what
//! comes before, and the mean distance to the hidden values is compared. It is a small test: with few hidden values the winner can be luck, so the number
//! of hidden values always goes to the screen and a difference below 5% is called a tie.

use std::sync::atomic::AtomicBool;

use super::{
    plant,
    predict::{predict, Forecaster},
};

const MAX_WINDOWS: usize = 6;
/// Hidden values we try to reach with more windows when a window is short.
const WANTED: usize = 12;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Rule {
    Last,
    Season,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Verdict {
    Model,
    Same,
    Simple,
}

#[derive(Clone, Debug)]
pub(crate) struct Comparison {
    pub windows: usize,
    /// steps in one window
    pub each: usize,
    /// known values that were hidden
    pub hidden: usize,
    /// mean distance to the hidden values
    pub model: f64,
    pub last: f64,
    pub season: Option<f64>,
    /// share of the hidden values between the low and the high line
    pub inside: f64,
    pub best: Rule,
    pub verdict: Verdict,
}

/// Repeats the last known value.
pub(crate) fn last_value(ctx: &[f64], steps: usize) -> Vec<f64> {
    vec![ctx.iter().rev().copied().find(|v| v.is_finite()).unwrap_or(0.0); steps]
}

/// Repeats the last season; a gap in it is taken from the season before, and so on.
pub(crate) fn last_season(ctx: &[f64], season: usize, steps: usize) -> Vec<f64> {
    let late = usize::from(plant(8));
    (0..steps)
        .map(|i| {
            let mut at = (ctx.len() + (i + late) % season).checked_sub(season);
            while let Some(p) = at {
                if ctx[p].is_finite() {
                    return ctx[p];
                }
                at = p.checked_sub(season);
            }
            last_value(ctx, 1)[0]
        })
        .collect()
}

/// The lag at which the values, without their straight line, look most like themselves; `None` when nothing stands out.
pub(crate) fn find_season(values: &[f64]) -> Option<usize> {
    let known: Vec<(f64, f64)> = values.iter().enumerate().filter(|(_, v)| v.is_finite()).map(|(t, v)| (t as f64, *v)).collect();
    if known.len() < 2 {
        return None;
    }
    let n = known.len() as f64;
    let (mt, my) = (known.iter().map(|k| k.0).sum::<f64>() / n, known.iter().map(|k| k.1).sum::<f64>() / n);
    let tt: f64 = known.iter().map(|k| (k.0 - mt).powi(2)).sum();
    let slope = known.iter().map(|k| (k.0 - mt) * (k.1 - my)).sum::<f64>() / tt.max(1e-12);
    let rest: Vec<f64> = values.iter().enumerate().map(|(t, v)| v - my - slope * (t as f64 - mt)).collect();
    let power = rest.iter().filter(|v| v.is_finite()).map(|v| v * v).sum::<f64>() / n;
    if power <= 1e-18 * (1.0 + my * my) {
        return None;
    }
    let top = (values.len() / 3).min(400);
    // likeness[k] is the one of lag k + 1
    let likeness: Vec<(f64, usize)> = (1..=top + 1)
        .map(|lag| {
            let (mut sum, mut pairs) = (0.0, 0usize);
            for (a, b) in rest.iter().zip(&rest[lag.min(rest.len())..]) {
                if (a * b).is_finite() {
                    sum += a * b;
                    pairs += 1;
                }
            }
            (sum / pairs.max(1) as f64 / power, pairs)
        })
        .collect();
    let peaks: Vec<(usize, f64)> = (1..top)
        .filter(|&k| {
            let (v, pairs) = likeness[k];
            v >= likeness[k - 1].0 && v >= likeness[k + 1].0 && v >= 0.3f64.max(2.0 / (pairs.max(1) as f64).sqrt())
        })
        .map(|k| (k + 1, likeness[k].0))
        .collect();
    let best = peaks.iter().map(|p| p.1).fold(0.0, f64::max);
    // two seasons look like one: the shortest of the good ones
    peaks.iter().find(|p| p.1 >= 0.9 * best).map(|p| p.0)
}

/// How many windows are hidden, and how long each one is, for a series of `n` steps.
pub(crate) fn windows(n: usize, steps: usize) -> (usize, usize) {
    let each = steps.min(n / 4).max(1);
    // at least half of the series is always left to learn from
    let most = (n / 2 / each).max(1);
    (WANTED.div_ceil(each).clamp(3, MAX_WINDOWS).min(most), each)
}

/// The comparison, or `None` when every hidden step is a gap.
pub(crate) fn compare(net: &dyn Forecaster, values: &[f64], steps: usize, season: Option<usize>, daily: bool, cancel: &AtomicBool) -> Result<Option<Comparison>, String> {
    let (count, each) = windows(values.len(), steps);
    // the season rule needs one whole season before the earliest window
    let season = season.filter(|s| *s <= values.len() - count * each);
    let (mut hidden, mut inside, mut model, mut last, mut seasonal) = (0usize, 0usize, 0.0, 0.0, 0.0);
    for w in 1..=count {
        let cut = values.len() - w * each;
        let (past, truth) = (&values[..cut], &values[cut..cut + each]);
        if truth.iter().all(|v| v.is_nan()) {
            continue;
        }
        let f = predict(net, if plant(9) { &values[..cut + each] } else { past }, each, daily, cancel)?;
        let (l, s) = (last_value(past, each), season.map(|s| last_season(past, s, each)));
        for (i, t) in truth.iter().enumerate().filter(|(_, t)| t.is_finite()) {
            hidden += 1;
            model += (f.mid[i] - t).abs();
            last += (l[i] - t).abs();
            seasonal += s.as_ref().map_or(0.0, |s| (s[i] - t).abs());
            inside += usize::from(f.low[i] <= *t && *t <= f.high[i]);
        }
    }
    if hidden == 0 {
        return Ok(None);
    }
    let n = hidden as f64;
    let (model, last, season) = (model / n, last / n, season.map(|_| seasonal / n));
    let (best, error) = match season {
        Some(s) if s < last => (Rule::Season, s),
        _ => (Rule::Last, last),
    };
    // a difference that is only rounding is no difference
    let dust = 1e-9 * values.iter().filter(|v| v.is_finite()).fold(0.0f64, |m, v| m.max(v.abs()));
    let verdict = if model < 0.95 * error - dust {
        Verdict::Model
    } else if 0.95 * model > error + dust && !plant(10) {
        Verdict::Simple
    } else {
        Verdict::Same
    };
    Ok(Some(Comparison { windows: count, each, hidden, model, last, season, inside: inside as f64 / n, best, verdict }))
}
