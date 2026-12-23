//! Text normalisation for Korean: width folding, lowercase Latin, conjoining jamo composed into
//! syllables, and numbers, dates, times, money, percentages, units, abbreviations, symbols, Latin
//! letters and lone jamo written out as Hangul words.
//!
//! The output uses only: precomposed Hangul syllables, single spaces, the pause marks `, . ? !`, the
//! dash `\u{2014}` (written ` \u{2014}`) and the paragraph break `\n\n`. Everything else is dropped
//! (documented: Chinese characters, kana, emoji and other scripts are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - the numeral system follows the counter written right after the number (also after one space):
//!   native Korean before 개 명 마리 살 시 시간 권 장 대 병 잔 번 번째 ... (from 1 to 99; above that
//!   Sino-Korean), Sino-Korean for everything else (년 월 일 분 초 원 퍼센트 ...);
//! - 6월 and 10월 are 유월 and 시월; clock hours are native (열 시), minutes and seconds Sino-Korean;
//! - a date is read year, month, day; `d/m/yyyy` is accepted when the last group has four digits;
//! - a digit string that starts with 0 or has more than 15 digits is read digit by digit (0 is 공 for
//!   phone-like strings), a phone-like `010-1234-5678` is read digit by digit with a comma between
//!   the groups;
//! - a URL becomes the word "링크" and an e-mail address "이메일 주소";
//! - Latin letters are spelled with the Korean letter names (에이 비 씨 ...), also whole words;
//! - the period after an abbreviation is a sentence end like any other (not special-cased).

use super::ko_numbers as num;
use super::ko_rules::letter_name;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// A precomposed Hangul syllable.
pub(crate) fn is_letter(c: char) -> bool {
    ('\u{AC00}'..='\u{D7A3}').contains(&c)
}

const JAMO_NAMES: [&str; 51] = [
    "기역", "쌍기역", "기역시옷", "니은", "니은지읒", "니은히읗", "디귿", "쌍디귿", "리을", "리을기역", "리을미음", "리을비읍", "리을시옷", "리을티읕", "리을피읖", "리을히읗",
    "미음", "비읍", "쌍비읍", "비읍시옷", "시옷", "쌍시옷", "이응", "지읒", "쌍지읒", "치읓", "키읔", "티읕", "피읖", "히읗", "아", "애", "야", "얘", "어", "에", "여", "예", "오",
    "와", "왜", "외", "요", "우", "워", "웨", "위", "유", "으", "의", "이",
];

/// The name of a compatibility jamo (U+3131..U+3163): ㄱ is 기역, ㅏ is 아.
pub(crate) fn jamo_name(c: char) -> Option<&'static str> {
    let u = c as u32;
    if (0x3131..=0x3163).contains(&u) {
        Some(JAMO_NAMES[(u - 0x3131) as usize])
    } else {
        None
    }
}

/// (abbreviation without dots, reading), a whole Latin word.
const ABBR: &[(&str, &str)] = &[
    ("etc", "기타"),
    ("vs", "대"),
    ("dr", "닥터"),
    ("mr", "미스터"),
    ("mrs", "미세스"),
    ("ms", "미즈"),
    ("jr", "주니어"),
    ("inc", "인코퍼레이티드"),
    ("ltd", "리미티드"),
];

/// (abbreviation, reading) after a number.
const UNITS: &[(&str, &str)] = &[
    ("kg", "킬로그램"),
    ("mg", "밀리그램"),
    ("g", "그램"),
    ("km", "킬로미터"),
    ("cm", "센티미터"),
    ("mm", "밀리미터"),
    ("m", "미터"),
    ("ml", "밀리리터"),
    ("l", "리터"),
    ("kb", "킬로바이트"),
    ("mb", "메가바이트"),
    ("gb", "기가바이트"),
    ("tb", "테라바이트"),
    ("khz", "킬로헤르츠"),
    ("mhz", "메가헤르츠"),
    ("ghz", "기가헤르츠"),
    ("hz", "헤르츠"),
    ("kw", "킬로와트"),
    ("w", "와트"),
    ("v", "볼트"),
    ("h", "시간"),
    ("min", "분"),
    ("ms", "밀리초"),
    ("s", "초"),
    ("t", "톤"),
];

/// Characters that stand for a unit right after a number.
const UNIT_CHARS: &[(char, &str)] = &[
    ('\u{338E}', "밀리그램"),
    ('\u{338F}', "킬로그램"),
    ('\u{339E}', "킬로미터"),
    ('\u{339D}', "밀리미터"),
    ('\u{339C}', "센티미터"),
    ('\u{33A1}', "제곱미터"),
    ('\u{3396}', "밀리리터"),
];

/// Counters that take the native numerals (the longest match wins).
const NATIVE_COUNTERS: &[&str] = &[
    "개", "명", "마리", "살", "시", "시간", "권", "장", "대", "병", "잔", "번", "번째", "곳", "가지", "그루", "송이", "켤레", "벌", "채", "군데", "사람", "달", "해", "통", "포기", "알", "방울",
    "접시", "그릇", "봉지", "상자", "척", "줄",
];

/// Words that start with a native counter but take Sino-Korean numerals.
const SINO_COUNTERS: &[&str] = &["개월", "번지", "번호", "번대", "시대", "시기", "시험", "시청"];

/// What may follow a native counter (a particle or the end); anything else is a longer word (달러).
const PARTICLES: &[char] = &['은', '는', '이', '가', '을', '를', '에', '의', '도', '만', '로', '과', '와', '씩', '쯤', '간', '나', '야', '요', '라', '면', '까', '부', '들', '째', '만'];

fn fold_width(c: char) -> char {
    let u = c as u32;
    let r = match u {
        0x3000 => Some(' '),
        0xFF01..=0xFF5E => char::from_u32(u - 0xFEE0),
        0xFFE6 => Some('\u{20A9}'),
        0x3002 | 0x2026 => Some('.'),
        0x3001 => Some(','),
        0x00B7 | 0x30FB | 0x318D => Some(' '),
        0xFFA1..=0xFFBE => char::from_u32(u - 0xCE70),
        0xFFC2..=0xFFC7 => char::from_u32(u - 0xCE73),
        0xFFCA..=0xFFCF => char::from_u32(u - 0xCE75),
        0xFFD2..=0xFFD7 => char::from_u32(u - 0xCE77),
        0xFFDA..=0xFFDC => char::from_u32(u - 0xCE79),
        _ => None,
    };
    r.unwrap_or(c)
}

fn fold_latin(c: char) -> char {
    match c {
        '\u{e0}' | '\u{e1}' | '\u{e2}' | '\u{e3}' | '\u{e4}' | '\u{e5}' | '\u{101}' => 'a',
        '\u{e7}' | '\u{107}' | '\u{10d}' => 'c',
        '\u{e8}' | '\u{e9}' | '\u{ea}' | '\u{eb}' | '\u{113}' => 'e',
        '\u{ec}' | '\u{ed}' | '\u{ee}' | '\u{ef}' => 'i',
        '\u{f1}' => 'n',
        '\u{f2}' | '\u{f3}' | '\u{f4}' | '\u{f5}' | '\u{f6}' | '\u{f8}' => 'o',
        '\u{f9}' | '\u{fa}' | '\u{fb}' | '\u{fc}' => 'u',
        '\u{fd}' | '\u{ff}' => 'y',
        '\u{161}' | '\u{15b}' => 's',
        '\u{17e}' => 'z',
        other => other,
    }
}

/// Conjoining jamo (U+1100 block) L + V (+ T) become a precomposed syllable.
fn compose_conjoining(v: Vec<char>) -> Vec<char> {
    let mut out: Vec<char> = Vec::with_capacity(v.len());
    let n = v.len();
    let mut i = 0;
    while i < n {
        let c = v[i] as u32;
        if (0x1100..=0x1112).contains(&c) && i + 1 < n && (0x1161..=0x1175).contains(&(v[i + 1] as u32)) {
            let l = c - 0x1100;
            let m = v[i + 1] as u32 - 0x1161;
            let mut t = 0u32;
            let mut used = 2;
            if i + 2 < n && (0x11A8..=0x11C2).contains(&(v[i + 2] as u32)) {
                t = v[i + 2] as u32 - 0x11A7;
                used = 3;
            }
            if let Some(ch) = char::from_u32(0xAC00 + (l * 21 + m) * 28 + t) {
                out.push(ch);
                i += used;
                continue;
            }
        }
        out.push(v[i]);
        i += 1;
    }
    out
}

/// Fold widths, lowercase, strip the accents of Latin letters, compose conjoining jamo; refuses a text
/// above `MAX_TEXT_CHARS` characters.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        let c = fold_width(c);
        for lc in c.to_lowercase() {
            if lc == '\u{df}' {
                out.push('s');
                out.push('s');
            } else {
                out.push(fold_latin(lc));
            }
        }
    }
    Ok(compose_conjoining(out))
}

// --------------------------------------------------------------------------------------------- output

struct Out {
    s: String,
}

impl Out {
    fn new() -> Out {
        Out { s: String::new() }
    }

    fn word(&mut self, w: &str) {
        if w.is_empty() {
            return;
        }
        if !self.s.is_empty() && !self.s.ends_with('\n') {
            self.s.push(' ');
        }
        self.s.push_str(w);
    }

    fn pause(&mut self, k: char) {
        if self.s.is_empty() {
            return;
        }
        if k == '\n' {
            if !self.s.ends_with('\n') {
                self.s.push_str("\n\n");
            }
            return;
        }
        if self.s.ends_with('\n') {
            return;
        }
        if k == '\u{2014}' {
            if !self.s.ends_with('\u{2014}') {
                self.s.push_str(" \u{2014}");
            }
            return;
        }
        if !self.s.ends_with(k) {
            self.s.push(k);
        }
    }

    fn finish(self) -> String {
        self.s.trim_end().to_string()
    }
}

// ------------------------------------------------------------------------------------------ scanning

fn dig(ch: &[char], k: usize) -> bool {
    k < ch.len() && ch[k].is_ascii_digit()
}

/// The digits at `k` (no thousands commas) and the index after them.
fn run(ch: &[char], k: usize) -> (String, usize) {
    let mut j = k;
    let mut s = String::new();
    while dig(ch, j) {
        s.push(ch[j]);
        j += 1;
    }
    (s, j)
}

/// An integer with optional thousands commas (`1,234,567`) and the index after it.
fn read_int(ch: &[char], start: usize) -> (String, usize) {
    let (mut s, mut j) = run(ch, start);
    if !s.is_empty() && s.len() <= 3 && !s.starts_with('0') {
        while j < ch.len() && ch[j] == ',' && dig(ch, j + 1) && dig(ch, j + 2) && dig(ch, j + 3) && !dig(ch, j + 4) {
            s.push(ch[j + 1]);
            s.push(ch[j + 2]);
            s.push(ch[j + 3]);
            j += 4;
        }
    }
    (s, j)
}

fn small(s: &str) -> u32 {
    s.chars().fold(0u32, |a, c| a.saturating_mul(10).saturating_add(c.to_digit(10).unwrap_or(0)))
}

/// `H:MM` or `H:MM:SS` (H up to 24); (hour, minute, second, index after).
fn try_time(ch: &[char], i: usize) -> Option<(u32, u32, Option<u32>, usize)> {
    let (h, e) = run(ch, i);
    if h.is_empty() || h.len() > 2 || e >= ch.len() || ch[e] != ':' || !dig(ch, e + 1) {
        return None;
    }
    let (m, e2) = run(ch, e + 1);
    if m.len() != 2 || small(&m) > 59 || small(&h) > 24 {
        return None;
    }
    if e2 < ch.len() && ch[e2] == ':' && dig(ch, e2 + 1) {
        let (s, e3) = run(ch, e2 + 1);
        if s.len() == 2 && small(&s) <= 59 {
            return Some((small(&h), small(&m), Some(small(&s)), e3));
        }
        return None;
    }
    Some((small(&h), small(&m), None, e2))
}

/// A date `yyyy-mm-dd` (also `/` and `.`) or `dd/mm/yyyy`; (year digits, month, day, index after).
fn try_date(ch: &[char], i: usize) -> Option<(String, u32, u32, usize)> {
    let (a, ea) = run(ch, i);
    if ea >= ch.len() {
        return None;
    }
    let sep = ch[ea];
    if sep != '-' && sep != '/' && sep != '.' {
        return None;
    }
    if !dig(ch, ea + 1) {
        return None;
    }
    let (b, eb) = run(ch, ea + 1);
    if eb >= ch.len() || ch[eb] != sep || !dig(ch, eb + 1) {
        return None;
    }
    let (c, ec) = run(ch, eb + 1);
    let (y, m, d) = if a.len() == 4 && b.len() <= 2 && c.len() <= 2 {
        (a, b, c)
    } else if c.len() == 4 && a.len() <= 2 && b.len() <= 2 {
        (c, b, a)
    } else {
        return None;
    };
    let mv = small(&m);
    let dv = small(&d);
    if !(1..=12).contains(&mv) || !(1..=31).contains(&dv) {
        return None;
    }
    if ec < ch.len() && ch[ec] == sep && dig(ch, ec + 1) {
        return None;
    }
    Some((y, mv, dv, ec))
}

/// `010-1234-5678`: three or more groups of 2 to 4 digits joined by hyphens, 8 to 12 digits in all.
fn try_phone(ch: &[char], i: usize) -> Option<(Vec<String>, usize)> {
    let mut groups: Vec<String> = Vec::new();
    let mut j = i;
    loop {
        let (g, e) = run(ch, j);
        if g.len() < 2 || g.len() > 4 {
            return None;
        }
        groups.push(g);
        if groups.len() > 4 {
            return None;
        }
        j = e;
        if j < ch.len() && ch[j] == '-' && dig(ch, j + 1) {
            j += 1;
            continue;
        }
        break;
    }
    let total: usize = groups.iter().map(|g| g.len()).sum();
    if groups.len() < 3 || !(8..=12).contains(&total) {
        return None;
    }
    Some((groups, j))
}

fn hangul_run(ch: &[char], k: usize, max: usize) -> String {
    let mut s = String::new();
    let mut j = k;
    while j < ch.len() && is_letter(ch[j]) && s.chars().count() < max {
        s.push(ch[j]);
        j += 1;
    }
    s
}

/// What the counter right after a number says: Some(true) native, Some(false) Sino-Korean forced,
/// None no counter. The second is `ordinal` (번째).
fn counter_at(ch: &[char], k: usize) -> Option<(bool, bool)> {
    let run = hangul_run(ch, k, 6);
    if run.is_empty() {
        return None;
    }
    for s in SINO_COUNTERS {
        if run.starts_with(s) {
            return Some((false, false));
        }
    }
    let mut best: Option<&str> = None;
    for s in NATIVE_COUNTERS {
        if run.starts_with(s) && best.map_or(true, |b| s.chars().count() > b.chars().count()) {
            let after = run.chars().nth(s.chars().count());
            let ok = match after {
                None => true,
                Some(a) => PARTICLES.contains(&a),
            };
            if ok {
                best = Some(s);
            }
        }
    }
    best.map(|b| (true, b == "번째"))
}

fn letters_at(ch: &[char], k: usize) -> String {
    let mut s = String::new();
    let mut j = k;
    while j < ch.len() && ch[j].is_ascii_lowercase() {
        s.push(ch[j]);
        j += 1;
    }
    s
}

/// Reads the number that starts at `i` (and what belongs to it) into `out`; returns the index after.
fn number_at(ch: &[char], i: usize, out: &mut Out, cur: Option<&str>) -> usize {
    let n = ch.len();
    if cur.is_none() {
        if let Some((h, m, s, e)) = try_time(ch, i) {
            // am / pm after the time (a.m., p.m.)
            let mut k = e;
            while k < n && ch[k] == ' ' {
                k += 1;
            }
            let mut end = e;
            let mut mark: Option<&str> = None;
            let l = letters_at(ch, k);
            if (l == "am" || l == "pm") && !dig(ch, k + 2) {
                mark = Some(if l == "am" { "오전" } else { "오후" });
                end = k + 2;
            } else if k + 2 < n && (ch[k] == 'a' || ch[k] == 'p') && ch[k + 1] == '.' && ch[k + 2] == 'm' && !ch.get(k + 3).map_or(false, |x| x.is_ascii_lowercase()) {
                mark = Some(if ch[k] == 'a' { "오전" } else { "오후" });
                end = k + 3;
                if end < n && ch[end] == '.' {
                    end += 1;
                }
            }
            if let Some(w) = mark {
                out.word(w);
            }
            out.word(&num::hour_word(h));
            out.word("시");
            if m != 0 {
                out.word(&num::sino(&m.to_string()));
                out.word("분");
            }
            if let Some(sec) = s {
                if sec != 0 {
                    out.word(&num::sino(&sec.to_string()));
                    out.word("초");
                }
            }
            return end;
        }
        if let Some((y, m, d, e)) = try_date(ch, i) {
            out.word(&num::sino(&y));
            out.word("년");
            let (mw, has_wol) = num::month_words(m);
            out.word(&mw);
            if !has_wol {
                out.word("월");
            }
            out.word(&num::sino(&d.to_string()));
            out.word("일");
            return e;
        }
        if let Some((groups, e)) = try_phone(ch, i) {
            for (gi, g) in groups.iter().enumerate() {
                if gi > 0 {
                    out.pause(',');
                }
                out.word(&num::digit_words(g, "공"));
            }
            return e;
        }
    }
    let (int, mut j) = read_int(ch, i);
    let mut frac: Option<String> = None;
    if j < n && ch[j] == '.' && dig(ch, j + 1) {
        let (f, e) = run(ch, j + 1);
        frac = Some(f);
        j = e;
    }
    // digit by digit: a leading zero (phone-like), or more than 15 digits
    if frac.is_none() && ((int.len() >= 2 && int.starts_with('0')) || int.len() > 15) {
        out.word(&num::digit_words(&int, "공"));
        return j;
    }
    // what comes after the number
    let mut k = j;
    let spaced = k + 1 < n && ch[k] == ' ';
    if spaced {
        k += 1;
    }
    let mut prefix: Option<&str> = None;
    let mut word: Option<&str> = None;
    let mut native = false;
    let mut ordinal = false;
    let mut end = j;
    if k < n {
        let c = ch[k];
        if c == '%' {
            word = Some("퍼센트");
            end = k + 1;
        } else if c == '\u{2030}' {
            word = Some("퍼밀");
            end = k + 1;
        } else if c == '\u{2103}' {
            prefix = Some("섭씨");
            word = Some("도");
            end = k + 1;
        } else if c == '\u{2109}' {
            prefix = Some("화씨");
            word = Some("도");
            end = k + 1;
        } else if c == '\u{b0}' {
            let nx = ch.get(k + 1).copied().unwrap_or(' ');
            if nx == 'c' {
                prefix = Some("섭씨");
                end = k + 2;
            } else if nx == 'f' {
                prefix = Some("화씨");
                end = k + 2;
            } else {
                end = k + 1;
            }
            word = Some("도");
        } else if let Some((_, w)) = UNIT_CHARS.iter().find(|(u, _)| *u == c) {
            word = Some(*w);
            end = k + 1;
        } else if c.is_ascii_lowercase() {
            let l = letters_at(ch, k);
            let after = k + l.chars().count();
            let ord = matches!(l.as_str(), "st" | "nd" | "rd" | "th");
            if ord && !spaced && frac.is_none() {
                ordinal = true;
                word = Some("번째");
                end = after;
            } else if l == "km" && ch.get(after) == Some(&'/') && ch.get(after + 1) == Some(&'h') && !ch.get(after + 2).map_or(false, |x| x.is_ascii_lowercase()) {
                word = Some("킬로미터 퍼 아워");
                end = after + 2;
            } else if let Some((_, w)) = UNITS.iter().find(|(a, _)| *a == l) {
                word = Some(*w);
                end = after;
                if *w == "시간" {
                    native = true;
                }
            }
        } else if is_letter(c) && frac.is_none() {
            if let Some((nat, ord)) = counter_at(ch, k) {
                native = nat;
                ordinal = ord;
            }
            // 6월 and 10월
            if ch[k] == '\u{c6d4}' {
                let t = int.trim_start_matches('0');
                if t == "6" || t == "10" {
                    out.word(if t == "6" { "유월" } else { "시월" });
                    return k + 1;
                }
            }
        } else if (c == '~' || c == '-' || c == '\u{2013}') && !spaced && dig(ch, k + 1) && frac.is_none() {
            // a range: the counter after the second number decides
            let (_, e2) = read_int(ch, k + 1);
            let mut k2 = e2;
            if k2 + 1 < n && ch[k2] == ' ' {
                k2 += 1;
            }
            if k2 < n && is_letter(ch[k2]) {
                if let Some((nat, _)) = counter_at(ch, k2) {
                    native = nat;
                }
            }
        }
    } else {
        // nothing follows
    }
    if let Some(p) = prefix {
        out.word(p);
    }
    if let Some(f) = &frac {
        out.word(&num::sino(&int));
        out.word("점");
        out.word(&num::digit_words(f, "영"));
    } else if ordinal {
        out.word(&num::ordinal(&int));
    } else if native {
        out.word(&num::counted(&int, true));
    } else {
        out.word(&num::sino(&int));
    }
    if let Some(w) = cur {
        out.word(w);
    }
    if let Some(w) = word {
        out.word(w);
    }
    end
}

fn currency(c: char) -> Option<&'static str> {
    match c {
        '\u{20A9}' => Some("원"),
        '$' => Some("달러"),
        '\u{20AC}' => Some("유로"),
        '\u{A3}' => Some("파운드"),
        '\u{A5}' => Some("엔"),
        _ => None,
    }
}

fn is_urlchar(c: char) -> bool {
    c.is_ascii_alphanumeric() || "-._~:/?#@!$&'()*+,;=%[]".contains(c)
}

fn url_end(ch: &[char], i: usize) -> usize {
    let mut j = i;
    while j < ch.len() && is_urlchar(ch[j]) {
        j += 1;
    }
    while j > i && matches!(ch[j - 1], '.' | ',' | ';' | ':' | '!' | '?' | ')' | '\'') {
        j -= 1;
    }
    j
}

fn is_url(s: &str) -> bool {
    s.contains("://") || s.starts_with("www.")
}

fn is_email(s: &str) -> bool {
    match s.find('@') {
        Some(p) => p > 0 && s[p + 1..].contains('.') && s[p + 1..].len() >= 3,
        None => false,
    }
}

fn symbol_word(c: char) -> Option<&'static str> {
    match c {
        '&' => Some("앤"),
        '@' => Some("골뱅이"),
        '#' => Some("샵"),
        '+' => Some("플러스"),
        '=' => Some("이퀄"),
        '/' => Some("슬래시"),
        '%' => Some("퍼센트"),
        '\u{b0}' => Some("도"),
        '\u{d7}' => Some("곱하기"),
        '\u{f7}' => Some("나누기"),
        '\u{b1}' => Some("플러스 마이너스"),
        '\u{2103}' => Some("섭씨 도"),
        '\u{321C}' => Some("주식회사"),
        _ => None,
    }
}

/// The normalised text of cleaned characters.
pub(crate) fn normalize_chars(ch: &[char]) -> String {
    let n = ch.len();
    let mut out = Out::new();
    let mut i = 0usize;
    while i < n {
        let c = ch[i];
        if c.is_whitespace() {
            let mut j = i;
            let mut nl = 0;
            while j < n && ch[j].is_whitespace() {
                if ch[j] == '\n' {
                    nl += 1;
                }
                j += 1;
            }
            if nl >= 2 {
                out.pause('\n');
            }
            i = j;
            continue;
        }
        if is_letter(c) {
            let mut j = i;
            let mut w = String::new();
            while j < n && is_letter(ch[j]) {
                w.push(ch[j]);
                j += 1;
            }
            out.word(&w);
            i = j;
            continue;
        }
        if let Some(name) = jamo_name(c) {
            out.word(name);
            i += 1;
            continue;
        }
        if c.is_ascii_digit() {
            i = number_at(ch, i, &mut out, None);
            continue;
        }
        if let Some(w) = currency(c) {
            if dig(ch, i + 1) {
                i = number_at(ch, i + 1, &mut out, Some(w));
            } else {
                out.word(w);
                i += 1;
            }
            continue;
        }
        if c.is_ascii_lowercase() {
            if i == 0 || !is_urlchar(ch[i - 1]) {
                let e = url_end(ch, i);
                if e > i + 3 {
                    let s: String = ch[i..e].iter().collect();
                    if is_url(&s) {
                        out.word("링크");
                        i = e;
                        continue;
                    }
                    if is_email(&s) {
                        out.word("이메일 주소");
                        i = e;
                        continue;
                    }
                }
            }
            if (c == 'a' || c == 'p') && ch.get(i + 1) == Some(&'.') && ch.get(i + 2) == Some(&'m') && !ch.get(i + 3).map_or(false, |x| x.is_ascii_lowercase()) {
                out.word(if c == 'a' { "오전" } else { "오후" });
                i += 3;
                if i < n && ch[i] == '.' {
                    i += 1;
                }
                continue;
            }
            let l = letters_at(ch, i);
            let len = l.chars().count();
            if let Some((_, r)) = ABBR.iter().find(|(a, _)| *a == l) {
                out.word(r);
            } else {
                for lc in l.chars() {
                    if let Some(name) = letter_name(lc) {
                        out.word(name);
                    }
                }
            }
            i += len;
            continue;
        }
        match c {
            '.' | '?' | '!' => {
                out.pause(c);
            }
            ',' | ';' | ':' => {
                out.pause(',');
            }
            '(' | ')' | '[' | ']' | '{' | '}' => {
                out.pause(',');
            }
            '\u{2014}' => {
                out.pause('\u{2014}');
            }
            '-' | '~' | '\u{2013}' => {
                let prev_num = i > 0 && (ch[i - 1].is_ascii_digit() || ch[i - 1] == '%');
                let prev_space = i == 0 || ch[i - 1].is_whitespace();
                let next_space = i + 1 >= n || ch[i + 1].is_whitespace();
                if prev_num && dig(ch, i + 1) {
                    out.word("에서");
                } else if c == '-' && dig(ch, i + 1) && prev_space {
                    out.word("마이너스");
                } else if c != '~' && prev_space && next_space {
                    out.pause('\u{2014}');
                } else if c == '\u{2013}' && !prev_space {
                    out.pause('\u{2014}');
                }
            }
            '+' => {
                out.word("플러스");
            }
            _ => {
                if let Some(w) = symbol_word(c) {
                    out.word(w);
                }
            }
        }
        i += 1;
    }
    out.finish()
}
