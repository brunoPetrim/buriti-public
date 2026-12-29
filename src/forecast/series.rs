//! The number column of a table as a regular series: the order comes from the date column (or from the rows), the step is found from the dates, and a date
//! that is missing is a gap (NaN), never a zero.

use super::{plant, MIN_POINTS};
use crate::{
    errcode::coded,
    sheets::{
        dec::{civil_from_days, days_from_civil, days_in_month, iso},
        table::{ColType, Table, Value},
        err_unknown_table,
    },
};

/// What to do with the rows of one date.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Repeat {
    Sum,
    Mean,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Step {
    /// no date column: one row after the other
    Row,
    Days(i32),
    /// Monday to Friday
    Business,
    /// every n months, on this day (or the last day of a shorter month)
    Months(i32, u32),
}

impl Step {
    pub(crate) fn name(self) -> (&'static str, i32) {
        match self {
            Step::Row => ("row", 1),
            Step::Business => ("business", 1),
            Step::Months(n, _) if n % 12 == 0 => ("year", n / 12),
            Step::Months(n, _) => ("month", n),
            Step::Days(n) if n % 7 == 0 => ("week", n / 7),
            Step::Days(n) => ("day", n),
        }
    }

    /// The season people expect at this step: a week of days, a year of weeks, months or quarters.
    pub(crate) fn usual_season(self) -> Option<usize> {
        match self {
            Step::Days(1) => Some(7),
            Step::Business => Some(5),
            Step::Days(7) => Some(52),
            Step::Days(14) => Some(26),
            Step::Months(n, _) if n < 12 && 12 % n == 0 => Some((12 / n) as usize),
            _ => None,
        }
    }

    /// The number of the step a date is in, counted from an arbitrary start.
    fn index(self, day: i32) -> i64 {
        match self {
            Step::Row => i64::from(day),
            Step::Days(n) => i64::from(day.div_euclid(n)),
            // 1970-01-01 was a Thursday
            Step::Business => i64::from((day + 3).div_euclid(7)) * 5 + i64::from((day + 3).rem_euclid(7)),
            Step::Months(n, _) => {
                let (y, m, _) = civil_from_days(day);
                i64::from((y * 12 + m as i32 - 1).div_euclid(n))
            }
        }
    }

    /// The date `k` steps after `day`.
    fn after(self, day: i32, k: i32) -> i32 {
        match self {
            Step::Row => day + k,
            Step::Days(n) => day + n * k,
            Step::Business => {
                let i = (day + 3).div_euclid(7) * 5 + (day + 3).rem_euclid(7) + k;
                i.div_euclid(5) * 7 + i.rem_euclid(5) - 3
            }
            Step::Months(n, _) if plant(11) => day + 30 * n * k,
            Step::Months(n, dom) => {
                let (y, m, _) = civil_from_days(day);
                let at = y * 12 + m as i32 - 1 + n * k;
                let (y, m) = (at.div_euclid(12), at.rem_euclid(12) as u32 + 1);
                days_from_civil(y, m, dom.min(days_in_month(y, m))).unwrap_or(day)
            }
        }
    }
}

#[derive(Clone, Debug)]
pub(crate) struct Series {
    /// the first and the last value are known; NaN is a gap
    pub values: Vec<f64>,
    pub step: Step,
    /// the date of `values[0]` (or the number of its row, from 1, without a date column)
    first: i32,
    last: i32,
    pub decimals: u8,
    /// rows without a date or without a value inside the used part
    pub skipped: usize,
}

impl Series {
    /// The name of step `i`; steps from `values.len()` on are in the future.
    pub(crate) fn label(&self, i: usize) -> String {
        let n = self.values.len();
        if self.step == Step::Row {
            return (self.first as i64 + i as i64).to_string();
        }
        // counted from the nearest known end, which is an exact date
        iso(if i + 1 >= n { self.step.after(self.last, (i + 1 - n) as i32) } else { self.step.after(self.first, i as i32) })
    }

    pub(crate) fn gaps(&self) -> usize {
        self.values.iter().filter(|v| v.is_nan()).count()
    }
}

fn err_short(n: usize) -> String {
    let (n, min) = (n.to_string(), MIN_POINTS.to_string());
    coded("err_fc_short", &[&n, &min], format!("The column has {n} values. A forecast needs at least {min}."))
}

pub(crate) fn build(t: &Table, date: Option<usize>, value: usize, repeat: Option<Repeat>) -> Result<Series, String> {
    let numbers = t.cols.get(value).ok_or_else(err_unknown_table)?;
    if !numbers.ty.is_num() {
        return Err(coded("err_fc_not_number", &[&numbers.name], format!("The column \"{}\" does not hold numbers.", numbers.name)));
    }
    let mut decimals = 0u8;
    let mut number = |r: usize| match t.cell(value, r) {
        Value::Num(d) => {
            decimals = d.trim_to(0).s.max(decimals);
            d.to_f64()
        }
        _ => f64::NAN,
    };
    let Some(date) = date else {
        let all: Vec<f64> = (0..t.rows).map(&mut number).collect();
        let known = all.iter().filter(|v| v.is_finite()).count();
        if known < MIN_POINTS {
            return Err(err_short(known));
        }
        let a = all.iter().position(|v| v.is_finite()).unwrap_or(0);
        let b = if plant(16) { all.len() - 1 } else { all.iter().rposition(|v| v.is_finite()).unwrap_or(0) };
        return Ok(Series { values: all[a..=b].to_vec(), step: Step::Row, first: a as i32 + 1, last: b as i32 + 1, decimals: decimals.min(6), skipped: 0 });
    };
    let dates = t.cols.get(date).ok_or_else(err_unknown_table)?;
    if dates.ty != ColType::Date {
        return Err(coded("err_fc_not_date", &[&dates.name], format!("The column \"{}\" does not hold dates.", dates.name)));
    }
    let mut rows: Vec<(i32, f64)> = Vec::with_capacity(t.rows);
    let mut skipped = 0;
    for r in 0..t.rows {
        match (t.cell(date, r), number(r)) {
            (Value::Date(d), v) if v.is_finite() => rows.push((*d, v)),
            (Value::Date(_), _) => {}
            (_, v) if v.is_finite() => skipped += 1,
            _ => {}
        }
    }
    rows.sort_by_key(|r| r.0); // stable: the rows of one date keep their order
    let mut points: Vec<(i32, f64, usize)> = Vec::with_capacity(rows.len());
    for (d, v) in rows {
        match points.last_mut() {
            Some(p) if p.0 == d => match repeat {
                _ if plant(13) => p.1 = v,
                None => {
                    let day = iso(d);
                    return Err(coded("err_fc_repeated", &[&day], format!("The date {day} is in more than one row. Say if these rows are added up or averaged.")));
                }
                Some(_) => {
                    p.1 += v;
                    p.2 += 1;
                }
            },
            _ => points.push((d, v, 1)),
        }
    }
    if points.len() < MIN_POINTS {
        return Err(err_short(points.len()));
    }
    if repeat == Some(Repeat::Mean) && points.iter().any(|p| p.2 > 1) {
        points.iter_mut().for_each(|p| p.1 /= p.2 as f64);
        decimals += 2;
    }
    let days: Vec<i32> = points.iter().map(|p| p.0).collect();
    let step = find_step(&days);
    // the steps are counted from the first date, so a series of every n days (or months) needs no lucky start
    let origin = match step {
        Step::Days(n) => days[0].rem_euclid(n),
        _ => 0,
    };
    let month0 = |d: i32| Step::Months(1, 1).index(d);
    let at = |d: i32| match step {
        Step::Months(n, _) => (month0(d) - month0(days[0])) / i64::from(n),
        s => s.index(d - origin) - s.index(days[0] - origin),
    };
    let len = at(days[days.len() - 1]) + 1;
    if len > 2 * points.len() as i64 {
        return Err(coded(
            "err_fc_irregular",
            &[],
            "The dates do not follow a regular step (day, week, month): more than half of the steps have no value. Choose no date column to use the rows in their order.",
        ));
    }
    let mut values = vec![f64::NAN; len as usize];
    for p in &points {
        values[at(p.0) as usize] = p.1;
    }
    Ok(Series { values, step, first: days[0], last: days[days.len() - 1], decimals: decimals.min(6), skipped })
}

fn gcd(a: i32, b: i32) -> i32 {
    if b == 0 {
        a
    } else {
        gcd(b, a % b)
    }
}

/// The step of sorted, different dates.
fn find_step(days: &[i32]) -> Step {
    let every = days.windows(2).fold(0, |g, w| gcd(g, w[1] - w[0]));
    if every % 7 == 0 {
        return Step::Days(every); // before the months: twelve dates four weeks apart can fall in twelve different months
    }
    // one date a month: the same day (or the end) of every month, or at least never two close together
    let civil: Vec<(i32, u32, u32)> = days.iter().map(|d| civil_from_days(*d)).collect();
    let month = |c: &(i32, u32, u32)| c.0 * 12 + c.1 as i32 - 1;
    if days.windows(2).all(|w| w[1] - w[0] >= 20) && civil.windows(2).all(|w| month(&w[0]) != month(&w[1])) {
        let top = civil.iter().map(|c| c.2).max().unwrap_or(1);
        let steady = civil.iter().all(|c| c.2 == top.min(days_in_month(c.0, c.1)));
        let n = civil.windows(2).fold(0, |g, w| gcd(g, month(&w[1]) - month(&w[0])));
        return Step::Months(n, if steady { top } else { civil[civil.len() - 1].2 });
    }
    let weekend = days.iter().any(|d| (d + 3).rem_euclid(7) > 4);
    if every == 1 && !weekend && !plant(12) {
        return Step::Business;
    }
    Step::Days(every)
}
