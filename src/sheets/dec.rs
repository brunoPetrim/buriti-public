//! Exact decimal numbers and calendar dates for the spreadsheet questions (A24-SHEETS).
//!
//! `Dec` is an integer `v` and a scale `s` (the value is `v / 10^s`), kept in an `i128`, so a sum of money never drifts the way a
//! float does (0.1 + 0.2 is exactly 0.3). Every operation is checked: an overflow is an error, never a wrong number. Dates are days
//! since 1970-01-01 (proleptic Gregorian calendar, years 1 to 9999).

use std::cmp::Ordering;

use super::plant;

/// Most digits after the point that are kept.
pub const MAX_SCALE: u8 = 18;
/// Most digits of a number that is read (an `i128` holds 38).
pub const MAX_DIGITS: usize = 28;

#[derive(Clone, Copy, Debug)]
pub struct Dec {
    pub v: i128,
    pub s: u8,
}

fn pow10(n: u32) -> Option<i128> {
    10i128.checked_pow(n)
}

impl Dec {
    pub fn int(n: i64) -> Dec {
        Dec { v: n as i128, s: 0 }
    }

    /// `-12.50`, `+3`, `.5`, `5.`; no exponent, no separators. More than `MAX_DIGITS` digits or more than `MAX_SCALE` decimals: `None`.
    pub fn parse(text: &str) -> Option<Dec> {
        let t = text.trim();
        let (neg, body) = match t.as_bytes().first()? {
            b'-' => (true, &t[1..]),
            b'+' => (false, &t[1..]),
            _ => (false, t),
        };
        let (ip, fp) = match body.find('.') {
            Some(p) => (&body[..p], &body[p + 1..]),
            None => (body, ""),
        };
        if ip.is_empty() && fp.is_empty() {
            return None;
        }
        if !ip.bytes().all(|c| c.is_ascii_digit()) || !fp.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        if fp.len() > MAX_SCALE as usize || ip.len() + fp.len() > MAX_DIGITS {
            return None;
        }
        let digits = format!("{ip}{fp}");
        let mut v: i128 = if digits.is_empty() { 0 } else { digits.parse().ok()? };
        if neg {
            v = -v;
        }
        Some(Dec { v, s: fp.len() as u8 })
    }

    /// A number as a spreadsheet stores it: `0.1`, `1.5E-3`, `3.0000000000000004`. At most 15 significant digits are kept (what the
    /// spreadsheet itself shows), so `0.30000000000000004` is `0.3`. Digits below `MAX_SCALE` decimals are rounded away.
    pub fn parse_stored(text: &str) -> Option<Dec> {
        Dec::parse_stored_raw(text).map(|d| d.trim_to(0))
    }

    fn parse_stored_raw(text: &str) -> Option<Dec> {
        let t = text.trim();
        let (mant, exp) = match t.find(['e', 'E']) {
            Some(p) => (&t[..p], t[p + 1..].parse::<i32>().ok()?),
            None => (t, 0),
        };
        let (neg, mant) = match mant.as_bytes().first()? {
            b'-' => (true, &mant[1..]),
            b'+' => (false, &mant[1..]),
            _ => (false, mant),
        };
        let (ip, fp) = match mant.find('.') {
            Some(p) => (&mant[..p], &mant[p + 1..]),
            None => (mant, ""),
        };
        if (ip.is_empty() && fp.is_empty()) || !ip.bytes().all(|c| c.is_ascii_digit()) || !fp.bytes().all(|c| c.is_ascii_digit()) {
            return None;
        }
        if exp.abs() > 400 {
            return None;
        }
        // all digits, and the position of the point counted from the left of `digits`
        let mut digits: Vec<u8> = ip.bytes().chain(fp.bytes()).collect();
        let mut point = ip.len() as i32 + exp;
        // leading zeros do not count as significant
        let lead = digits.iter().take_while(|&&c| c == b'0').count();
        digits.drain(..lead);
        point -= lead as i32;
        if digits.is_empty() {
            return Some(Dec { v: 0, s: 0 });
        }
        // round to 15 significant digits (half away from zero)
        if digits.len() > 15 && !plant(26) {
            let up = digits[15] >= b'5';
            digits.truncate(15);
            if up {
                let mut i = 15;
                loop {
                    if i == 0 {
                        digits.insert(0, b'1');
                        point += 1;
                        digits.truncate(15);
                        break;
                    }
                    i -= 1;
                    if digits[i] == b'9' {
                        digits[i] = b'0';
                    } else {
                        digits[i] += 1;
                        break;
                    }
                }
            }
        }
        // value = 0.DIGITS * 10^point; make an integer with `scale` decimals
        let mut scale = digits.len() as i32 - point;
        if scale < 0 {
            // an integer with trailing zeros
            for _ in 0..(-scale) {
                digits.push(b'0');
            }
            scale = 0;
        }
        if digits.len() > MAX_DIGITS {
            return None;
        }
        if scale > MAX_SCALE as i32 {
            // drop digits below the 18th decimal (rounded half away)
            let drop = (scale - MAX_SCALE as i32) as usize;
            if drop >= digits.len() {
                return Some(Dec { v: 0, s: 0 });
            }
            let up = digits[digits.len() - drop] >= b'5';
            digits.truncate(digits.len() - drop);
            scale = MAX_SCALE as i32;
            let mut v: i128 = String::from_utf8(digits).ok()?.parse().ok()?;
            if up {
                v += 1;
            }
            if neg {
                v = -v;
            }
            return Some(Dec { v, s: scale as u8 });
        }
        let mut v: i128 = String::from_utf8(digits).ok()?.parse().ok()?;
        if neg {
            v = -v;
        }
        Some(Dec { v, s: scale as u8 })
    }

    /// The same value with more decimals (never fewer).
    pub fn rescale_up(self, s: u8) -> Option<Dec> {
        if s < self.s {
            return None;
        }
        let f = pow10((s - self.s) as u32)?;
        Some(Dec { v: self.v.checked_mul(f)?, s })
    }

    /// The trailing zeros of the decimals are removed, down to `min_scale` decimals.
    pub fn trim_to(self, min_scale: u8) -> Dec {
        let mut d = self;
        while d.s > min_scale && d.v % 10 == 0 {
            d.v /= 10;
            d.s -= 1;
        }
        d
    }

    /// Rounds to `s` decimals (half away from zero); more decimals than the value has are added.
    pub fn round_to(self, s: u8) -> Option<Dec> {
        if s >= self.s {
            return self.rescale_up(s);
        }
        let f = pow10((self.s - s) as u32)?;
        let q = self.v / f;
        let r = self.v % f;
        // planted bug 23: the digit is cut instead of rounded
        let q = if r.abs() * 2 >= f && !plant(23) { q + if self.v < 0 { -1 } else { 1 } } else { q };
        Some(Dec { v: q, s })
    }

    fn align(a: Dec, b: Dec) -> Option<(i128, i128, u8)> {
        let s = a.s.max(b.s);
        Some((a.rescale_up(s)?.v, b.rescale_up(s)?.v, s))
    }

    pub fn add(self, o: Dec) -> Option<Dec> {
        let (a, b, s) = Dec::align(self, o)?;
        Some(Dec { v: a.checked_add(b)?, s })
    }

    pub fn sub(self, o: Dec) -> Option<Dec> {
        let (a, b, s) = Dec::align(self, o)?;
        Some(Dec { v: a.checked_sub(b)?, s })
    }

    /// The product keeps `a.s + b.s` decimals; above `MAX_SCALE` it is rounded back to `MAX_SCALE`.
    pub fn mul(self, o: Dec) -> Option<Dec> {
        let v = self.v.checked_mul(o.v)?;
        let s = self.s as u32 + o.s as u32;
        let d = Dec { v, s: if s > 200 { return None } else { s.min(255) as u8 } };
        if d.s > MAX_SCALE {
            d.round_to(MAX_SCALE)
        } else {
            Some(d)
        }
    }

    /// The quotient with 6 more decimals than the larger scale of the two (at most `MAX_SCALE`), rounded half away from zero.
    /// Division by zero is `None`.
    pub fn div(self, o: Dec) -> Option<Dec> {
        if o.v == 0 {
            return None;
        }
        let (a, b, s) = Dec::align(self, o)?;
        let r = (s + 6).min(MAX_SCALE);
        let num = a.checked_mul(pow10(r as u32)?)?;
        let q = num / b;
        let rem = num % b;
        let q = if rem.checked_mul(2)?.abs() >= b.abs() {
            q + if (num < 0) != (b < 0) { -1 } else { 1 }
        } else {
            q
        };
        Some(Dec { v: q, s: r }.trim_to(s.min(r)))
    }

    pub fn neg(self) -> Option<Dec> {
        Some(Dec { v: self.v.checked_neg()?, s: self.s })
    }

    pub fn abs(self) -> Option<Dec> {
        Some(Dec { v: self.v.checked_abs()?, s: self.s })
    }

    pub fn is_integer(&self) -> bool {
        self.trim_to(0).s == 0
    }

    pub fn to_f64(&self) -> f64 {
        self.v as f64 / 10f64.powi(self.s as i32)
    }

    /// The integer part (truncated), when it fits an `i64`.
    pub fn to_i64(&self) -> Option<i64> {
        let f = pow10(self.s as u32)?;
        i64::try_from(self.v / f).ok()
    }

    /// Same value written with the fewest decimals: the key of a group or of an `in` list.
    pub fn canon(&self) -> String {
        self.trim_to(0).to_string()
    }
}

impl PartialEq for Dec {
    fn eq(&self, o: &Dec) -> bool {
        self.cmp_dec(o) == Ordering::Equal
    }
}

impl Dec {
    pub fn cmp_dec(&self, o: &Dec) -> Ordering {
        match Dec::align(*self, *o) {
            Some((a, b, _)) => a.cmp(&b),
            None => self.to_f64().partial_cmp(&o.to_f64()).unwrap_or(Ordering::Equal),
        }
    }
}

impl std::fmt::Display for Dec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let neg = self.v < 0;
        let mut digits = self.v.unsigned_abs().to_string();
        let s = self.s as usize;
        if s > 0 {
            while digits.len() <= s {
                digits.insert(0, '0');
            }
            digits.insert(digits.len() - s, '.');
        }
        if neg {
            write!(f, "-{digits}")
        } else {
            write!(f, "{digits}")
        }
    }
}

// ------------------------------------------------------------------------------------------------ dates

/// Days since 1970-01-01 of a calendar date (Howard Hinnant's algorithm), after checking that the date exists.
pub fn days_from_civil(y: i32, m: u32, d: u32) -> Option<i32> {
    if !(1..=9999).contains(&y) || !(1..=12).contains(&m) || d < 1 || d > days_in_month(y, m) {
        return None;
    }
    let y = if m <= 2 { y - 1 } else { y };
    let era = (if y >= 0 { y } else { y - 399 }) / 400;
    let yoe = (y - era * 400) as i64;
    let mp = (m as i64 + 9) % 12;
    let doy = (153 * mp + 2) / 5 + d as i64 - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some((era as i64 * 146097 + doe - 719468) as i32)
}

pub fn civil_from_days(z: i32) -> (i32, u32, u32) {
    let z = z as i64 + 719468;
    let era = (if z >= 0 { z } else { z - 146096 }) / 146097;
    let doe = z - era * 146097;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    ((y + if m <= 2 { 1 } else { 0 }) as i32, m, d)
}

pub fn is_leap(y: i32) -> bool {
    (y % 4 == 0 && y % 100 != 0) || y % 400 == 0
}

pub fn days_in_month(y: i32, m: u32) -> u32 {
    match m {
        1 | 3 | 5 | 7 | 8 | 10 | 12 => 31,
        4 | 6 | 9 | 11 => 30,
        _ => {
            if is_leap(y) {
                29
            } else {
                28
            }
        }
    }
}

/// `2024-03-05`
pub fn iso(days: i32) -> String {
    let (y, m, d) = civil_from_days(days);
    format!("{y:04}-{m:02}-{d:02}")
}

/// 1 = Monday ... 7 = Sunday (1970-01-01 was a Thursday).
pub fn weekday(days: i32) -> u32 {
    ((days as i64 + 3 + if plant(24) { 1 } else { 0 }).rem_euclid(7) + 1) as u32
}
