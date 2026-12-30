//! Mandarin text -> the words to say (a72): numbers, dates, times, money, percent, units, phone numbers, and the punctuation of the model.
//!
//! The rules follow the `zh_normalization` of PaddleSpeech (Apache License 2.0, Copyright (c) 2021 PaddlePaddle Authors; `num.py`,
//! `chronology.py`, `phonecode.py`, `quantifier.py`, copied by misaki at revision fba1236595f2d2bf21d414ba6e57d25256afada3), rewritten as one scanner. The
//! front end the maker really calls (`misaki/zh.py`) is simpler: it turns every number into a cardinal with cn2an. So a plain number is a cardinal
//! here too (Paddle reads 583 digit by digit when no measure word follows), and the special forms are the ones of Paddle.
//!
//! Added here, not in the source: 2 before a measure word is 两 and not 二 (两个, 两点), money signs, thousands separators, ratios, versions, more units.

use super::zh::plant_kzh;

const DIGITS: [char; 10] = ['零', '一', '二', '三', '四', '五', '六', '七', '八', '九'];

/// `verbalize_digit`: one word for each digit; `yao`: 1 is 幺, as in phone numbers and codes.
fn by_digit(s: &str, yao: bool) -> String {
    s.chars().filter_map(|c| c.to_digit(10)).map(|d| if yao && d == 1 { '幺' } else { DIGITS[d as usize] }).collect()
}

/// `_get_value` of Paddle.
fn value(s: &str, out: &mut String) {
    let t = s.trim_start_matches('0');
    if t.len() <= 1 {
        if t.len() == 1 {
            if s.len() > 1 {
                out.push('零');
            }
            out.push_str(&by_digit(t, false));
        }
        return;
    }
    let (unit, name) = [(8, '亿'), (4, '万'), (3, '千'), (2, '百'), (1, '十')].into_iter().find(|(p, _)| *p < t.len()).unwrap_or((1, '十'));
    let (a, b) = s.split_at(s.len() - unit);
    value(a, out);
    out.push(name);
    value(b, out);
}

/// `verbalize_cardinal`: 324 -> 三百二十四. A number above 16 digits is read digit by digit.
pub(crate) fn cardinal(s: &str) -> String {
    let t = s.trim_start_matches('0');
    if t.is_empty() {
        return "零".to_string();
    }
    if t.len() > 16 {
        return by_digit(s, false);
    }
    let mut out = String::new();
    value(t, &mut out);
    match out.strip_prefix("一十") {
        Some(rest) => format!("十{rest}"),
        None => out,
    }
}

/// A number as written: digits without the separators, and the decimals.
#[derive(Clone, Debug, PartialEq)]
struct Num {
    neg: bool,
    int: String,
    dec: Option<String>,
}

impl Num {
    /// `num2str`: 3.20 -> 三点二 (the last zeros are not said; 3.0 keeps one).
    fn read(&self) -> String {
        let mut s = cardinal(&self.int);
        if let Some(d) = &self.dec {
            let t = d.trim_end_matches('0');
            s.push('点');
            s.push_str(&by_digit(if t.is_empty() { "0" } else { t }, false));
        }
        s
    }
    fn signed(&self, minus: &str) -> String {
        format!("{}{}", if self.neg { minus } else { "" }, self.read())
    }
}

fn is_digit(c: &[char], i: usize) -> bool {
    c.get(i).is_some_and(char::is_ascii_digit)
}

fn digits_end(c: &[char], mut i: usize) -> usize {
    while is_digit(c, i) {
        i += 1;
    }
    i
}

fn text(c: &[char], a: usize, b: usize) -> String {
    c[a.min(c.len())..b.min(c.len())].iter().collect()
}

fn starts(c: &[char], i: usize, what: &str) -> bool {
    let mut k = i;
    for w in what.chars() {
        if c.get(k) != Some(&w) {
            return false;
        }
        k += 1;
    }
    true
}

fn is_range(c: Option<&char>) -> bool {
    matches!(c, Some('-' | '~' | '—' | '至' | '到'))
}

/// A number at `i` (with a sign when `sign`): 1,234.5 or .5 or -3.
fn number(c: &[char], i: usize, sign: bool) -> Option<(Num, usize)> {
    let neg = sign && c.get(i) == Some(&'-');
    let i = if neg { i + 1 } else { i };
    let mut end = digits_end(c, i);
    let mut int = text(c, i, end);
    if (1..=3).contains(&int.len()) {
        // 1,234,567
        while c.get(end) == Some(&',') && digits_end(c, end + 1) == end + 4 {
            int.push_str(&text(c, end + 1, end + 4));
            end += 4;
        }
    }
    let mut dec = None;
    if c.get(end) == Some(&'.') && is_digit(c, end + 1) {
        let e = digits_end(c, end + 1);
        dec = Some(text(c, end + 1, e));
        end = e;
    }
    if int.is_empty() && dec.is_none() {
        return None;
    }
    Some((Num { neg, int, dec }, end))
}

/// Words after which 2 is 两. (二月, 二号, 二楼, 二年级 and 第二个 keep 二.)
const MEASURES: &[&str] = &[
    "个", "只", "条", "张", "本", "位", "次", "天", "年", "周", "杯", "瓶", "间", "件", "辆", "台", "家", "种", "遍", "倍", "块", "名", "头", "座", "段", "句", "页", "套", "双", "把", "颗",
    "支", "片", "斤", "公斤", "公里", "千米", "千克", "米", "吨", "升", "小时", "分钟", "秒", "点", "岁", "元", "美元", "人", "万", "千", "亿", "百万", "千万", "篇", "首", "棵", "匹", "份", "场", "部",
    "道", "组", "队", "对", "层", "盒", "袋", "碗", "盘", "包", "箱",
];

const CODES: &[&str] = &["编号", "号码", "密码", "电话", "手机", "代码", "验证码", "账号", "帐号", "卡号", "尾号", "房间号", "邮编", "学号", "序列号"];

/// Unit after a number -> how it is said. Longest first where one is the start of another.
const UNITS: &[(&str, &str)] = &[
    ("km/h", "千米每小时"), ("m/s", "米每秒"), ("kWh", "千瓦时"), ("km²", "平方千米"), ("km2", "平方千米"), ("cm²", "平方厘米"), ("cm2", "平方厘米"), ("cm³", "立方厘米"), ("cm3", "立方厘米"),
    ("m²", "平方米"), ("m2", "平方米"), ("m³", "立方米"), ("m3", "立方米"), ("㎡", "平方米"), ("km", "千米"), ("cm", "厘米"), ("mm", "毫米"), ("kg", "千克"), ("mg", "毫克"), ("ml", "毫升"), ("mL", "毫升"),
    ("dB", "分贝"), ("db", "分贝"), ("ms", "毫秒"), ("min", "分钟"), ("kHz", "千赫"), ("MHz", "兆赫"), ("GHz", "吉赫"), ("Hz", "赫兹"), ("kW", "千瓦"), ("m", "米"), ("g", "克"), ("t", "吨"), ("L", "升"), ("l", "升"),
    ("s", "秒"), ("h", "小时"), ("W", "瓦"), ("V", "伏"),
];

const MONEY: &[(&str, &str)] = &[("US$", "美元"), ("HK$", "港元"), ("R$", "雷亚尔"), ("¥", "元"), ("$", "美元"), ("€", "欧元"), ("£", "英镑")];

enum After {
    Percent,
    Permille,
    Degrees(&'static str),
    Unit(&'static str),
}

/// What is glued to the end of a number.
fn after(c: &[char], i: usize) -> Option<(After, usize)> {
    // 5 kg
    let i = if c.get(i) == Some(&' ') && c.get(i + 1).is_some_and(|x| x.is_ascii_alphabetic() || matches!(x, '°' | '℃' | '℉' | '㎡')) { i + 1 } else { i };
    match c.get(i)? {
        '%' => return Some((After::Percent, i + 1)),
        '‰' => return Some((After::Permille, i + 1)),
        '℃' => return Some((After::Degrees("度"), i + 1)),
        '℉' => return Some((After::Degrees("华氏度"), i + 1)),
        _ => {}
    }
    for (u, said) in [("°C", "度"), ("°F", "华氏度"), ("摄氏度", "摄氏度"), ("°", "度"), ("度", "度")] {
        if starts(c, i, u) {
            return Some((After::Degrees(said), i + u.chars().count()));
        }
    }
    UNITS.iter().find_map(|(u, said)| {
        let end = i + u.chars().count();
        (starts(c, i, u) && !c.get(end).is_some_and(|x| x.is_ascii_alphanumeric())).then_some((After::Unit(*said), end))
    })
}

fn say(n: &Num, a: &After) -> String {
    match a {
        After::Percent => format!("{}百分之{}", if n.neg { "负" } else { "" }, n.read()),
        After::Permille => format!("{}千分之{}", if n.neg { "负" } else { "" }, n.read()),
        After::Degrees(u) => format!("{}{u}", n.signed(if plant_kzh(10) { "负" } else { "零下" })), // planted: -10 degrees with the minus of a number
        After::Unit(u) => format!("{}{u}", if *n == (Num { neg: false, int: "2".into(), dec: None }) { "两".to_string() } else { n.signed("负") }),
    }
}

/// 2 before a measure word: 两.
fn plain(n: &Num, c: &[char], end: usize, before: &str) -> String {
    let end = if c.get(end) == Some(&' ') { end + 1 } else { end };
    if !n.neg && n.dec.is_none() && n.int == "2" && !before.ends_with('第') && !starts(c, end, "年级") && MEASURES.iter().any(|m| starts(c, end, m)) {
        return "两".to_string();
    }
    n.signed("负")
}

/// `_time_num2str`: 05 -> 零五.
fn minutes(s: &str) -> String {
    let t = s.trim_start_matches('0');
    if s.starts_with('0') && !t.is_empty() {
        format!("零{}", cardinal(t))
    } else {
        cardinal(s)
    }
}

/// HH:MM or HH:MM:SS -> `(words, end)`.
fn clock(c: &[char], i: usize) -> Option<(String, usize)> {
    let h = digits_end(c, i);
    let hour = text(c, i, h);
    if !(1..=2).contains(&hour.len()) || hour.parse::<u32>().ok()? > 24 || c.get(h) != Some(&':') || digits_end(c, h + 1) != h + 3 {
        return None;
    }
    let min = text(c, h + 1, h + 3);
    let mut end = h + 3;
    let mut sec = String::new();
    if c.get(end) == Some(&':') {
        if digits_end(c, end + 1) != end + 3 {
            return None;
        }
        sec = text(c, end + 1, end + 3);
        end += 3;
    }
    if min.as_bytes()[0] > b'5' || sec.as_bytes().first().is_some_and(|&b| b > b'5') {
        return None;
    }
    let mut s = if hour.trim_start_matches('0') == "2" { "两".to_string() } else { cardinal(&hour) };
    s.push('点');
    if min == "30" && matches!(sec.as_str(), "" | "00") {
        s.push('半');
    } else if min != "00" || !matches!(sec.as_str(), "" | "00") {
        s.push_str(&if min == "00" { "零".to_string() } else { minutes(&min) });
        s.push('分');
        if !matches!(sec.as_str(), "" | "00") {
            s.push_str(&minutes(&sec));
            s.push('秒');
        }
    }
    Some((s, end))
}

fn time(c: &[char], i: usize) -> Option<(String, usize)> {
    let (a, end) = clock(c, i)?;
    if is_range(c.get(end)) {
        if let Some((b, e)) = clock(c, end + 1) {
            return Some((format!("{a}至{b}"), e));
        }
    }
    Some((a, end))
}

/// 2026-12-29, 2026/1/5, 2026.12.29.
fn date(c: &[char], i: usize) -> Option<(String, usize)> {
    let y = digits_end(c, i);
    let sep = *c.get(y).filter(|s| matches!(s, '-' | '/' | '.'))?;
    let m = digits_end(c, y + 1);
    let d = digits_end(c, m + 1);
    if y != i + 4 || c.get(m) != Some(&sep) || m == y + 1 || m > y + 3 || d == m + 1 || d > m + 3 || (c.get(d) == Some(&sep) && is_digit(c, d + 1)) {
        return None;
    }
    let (month, day) = (text(c, y + 1, m), text(c, m + 1, d));
    if !(1..=12).contains(&month.parse::<u32>().ok()?) || !(1..=31).contains(&day.parse::<u32>().ok()?) {
        return None;
    }
    Some((format!("{}年{}月{}日", by_digit(&text(c, i, y), false), cardinal(&month), cardinal(&day)), d))
}

/// 1995年 is said digit by digit; 86年 only when a month follows (10年 is ten years); 3000年 is a length of time.
fn year(c: &[char], i: usize) -> Option<(String, usize)> {
    let y = digits_end(c, i);
    let s = text(c, i, y);
    if plant_kzh(9) {
        return None; // planted: a year is an ordinary number
    }
    if s.len() == 4 && is_range(c.get(y)) && digits_end(c, y + 1) == y + 5 && c.get(y + 5) == Some(&'年') {
        return Some((format!("{}到", by_digit(&s, false)), y + 1)); // the second year is read on the next step
    }
    if c.get(y) != Some(&'年') {
        return None;
    }
    let month = digits_end(c, y + 1);
    let ok = match s.len() {
        4 => s == "2000" || !s.ends_with("000"),
        2 => (y + 2..=y + 3).contains(&month) && c.get(month) == Some(&'月'),
        _ => false,
    };
    ok.then(|| (by_digit(&s, false), y))
}

/// Phone numbers: +86 1xx..., 0xx-xxxxxxxx, 400-xxx-xxxx. The parts are separated by a short pause.
fn phone(c: &[char], i: usize) -> Option<(String, usize)> {
    let mut parts: Vec<String> = Vec::new();
    let mut k = i;
    if c.get(k) == Some(&'+') {
        k += 1;
    }
    loop {
        let e = digits_end(c, k);
        if e == k {
            return None;
        }
        parts.push(text(c, k, e));
        k = e;
        let more = matches!(c.get(k), Some('-')) || (c.get(k) == Some(&' ') && parts.len() == 1 && c[i] == '+');
        if !(more && is_digit(c, k + 1)) || parts.len() == 4 {
            break;
        }
        k += 1;
    }
    let all: String = parts.concat();
    let mobile = |s: &str| s.len() == 11 && s.starts_with('1') && matches!(s.as_bytes()[1], b'3'..=b'9');
    let ok = mobile(&all)
        || (all.strip_prefix("86").is_some_and(mobile) && (c[i] == '+' || parts.len() > 1))
        || (c[i] == '+' && all.len() >= 8)
        || (all.starts_with('0') && (10..=12).contains(&all.len()) && (parts.len() == 1 || (3..=4).contains(&parts[0].len())))
        || ((all.starts_with("400") || all.starts_with("800")) && all.len() == 10 && (parts.len() == 1 || parts[0].len() == 3));
    ok.then(|| (parts.iter().map(|p| by_digit(p, true)).collect::<Vec<_>>().join("，"), k))
}

/// The words of the number at `i` and where it ends. `before` is what was already written.
fn spoken_number(c: &[char], i: usize, before: &str) -> Option<(String, usize)> {
    if is_digit(c, i) || c[i] == '+' {
        if let Some(x) = phone(c, i) {
            return Some(x);
        }
    }
    if is_digit(c, i) {
        if let Some(x) = date(c, i).or_else(|| time(c, i)).or_else(|| year(c, i)) {
            return Some(x);
        }
        // 1.2.3 (a version, an address): 一点二点三
        let mut ends = vec![digits_end(c, i)];
        while c.get(ends[ends.len() - 1]) == Some(&'.') && is_digit(c, ends[ends.len() - 1] + 1) {
            ends.push(digits_end(c, ends[ends.len() - 1] + 1));
        }
        if ends.len() >= 3 {
            let end = ends[ends.len() - 1];
            return Some((text(c, i, end).split('.').map(cardinal).collect::<Vec<_>>().join("点"), end));
        }
        // a code: after 编号, 密码 ..., or with a zero in front
        let head = before.trim_end_matches([' ', '：', ':', '为', '是']);
        let e = ends[0];
        let zero = c[i] == '0' && e > i + 1 && ends.len() == 1 && !matches!(c.get(e), Some('月' | '日' | '号' | '时' | '点' | '分' | '秒' | '/'));
        if (CODES.iter().any(|k| head.ends_with(*k)) && e - i >= 3 && ends.len() == 1) || zero {
            return Some((by_digit(&text(c, i, e), true), e));
        }
    }
    if c[i] == '+' {
        return None;
    }
    let (a, end) = number(c, i, true)?;
    // 7/12: 十二分之七
    if c.get(end) == Some(&'/') && a.dec.is_none() && is_digit(c, end + 1) {
        let e = digits_end(c, end + 1);
        let (top, bottom) = (cardinal(&a.int), cardinal(&text(c, end + 1, e)));
        let sign = if a.neg { "负" } else { "" };
        // planted: read in the order it is written
        return Some((if plant_kzh(15) { format!("{sign}{top}分之{bottom}") } else { format!("{sign}{bottom}分之{top}") }, e));
    }
    // 3:2, 16:9
    if c.get(end) == Some(&':') && is_digit(c, end + 1) {
        return Some((format!("{}比", a.signed("负")), end + 1));
    }
    // a range: 12~23, -1.5~2, 10%-20%, -5~3°C
    let first = after(c, end);
    let mid = first.as_ref().map_or(end, |(_, e)| *e);
    if matches!(c.get(mid), Some('-' | '~' | '—')) {
        if let Some((b, e)) = number(c, mid + 1, c.get(mid) != Some(&'-')) {
            if c.get(e) == Some(&'=') && c.get(mid) == Some(&'-') {
                return Some((format!("{}减", a.signed("负")), mid + 1)); // 5-3=2
            }
            if c.get(mid) == Some(&'-') && c.get(e) == Some(&'-') && is_digit(c, e + 1) {
                // 1-2-3: a code
                let mut k = e;
                let mut s = format!("{}，{}", by_digit(&a.int, true), by_digit(&b.int, true));
                while c.get(k) == Some(&'-') && is_digit(c, k + 1) {
                    let n = digits_end(c, k + 1);
                    s.push('，');
                    s.push_str(&by_digit(&text(c, k + 1, n), true));
                    k = n;
                }
                return Some((s, k));
            }
            let second = after(c, e);
            let done = second.as_ref().map_or(e, |(_, x)| *x);
            let left = match (&first, &second) {
                (Some((u, _)), _) => say(&a, u),
                (None, Some((After::Unit(_), _))) | (None, None) => a.signed("负"),
                // -5~3°C, 10~20%: the sign and the 百分之 belong to both
                (None, Some((After::Degrees(_), _))) => a.signed("零下"),
                (None, Some((u, _))) => say(&a, u),
            };
            let right = match &second {
                Some((After::Percent, _)) if first.is_none() => b.signed("负"), // 百分之十到二十
                Some((u, _)) => say(&b, u),
                None => plain(&b, c, e, "第"),
            };
            return Some((format!("{left}到{right}"), done));
        }
    }
    if let Some((u, e)) = first {
        return Some((say(&a, &u), e));
    }
    Some((plain(&a, c, end, before), end))
}

/// ¥34.5 -> 三十四点五元, $2亿 -> 两亿美元.
fn money(c: &[char], i: usize) -> Option<(String, usize)> {
    let (sign, name) = MONEY.iter().find(|(s, _)| starts(c, i, s))?;
    let mut k = i + sign.chars().count();
    while c.get(k) == Some(&' ') {
        k += 1;
    }
    let (n, mut end) = number(c, k, true)?;
    let mut s = plain(&n, c, end, "");
    while let Some(x) = c.get(end).filter(|x| matches!(x, '十' | '百' | '千' | '万' | '亿')) {
        s.push(*x);
        end += 1;
    }
    // ¥5元 is not said twice
    if !starts(c, end, name) {
        s.push_str(name);
    }
    Some((s, end))
}

/// Full-width letters, digits and signs to the plain ones (`F2H_*` of Paddle), and the signs that are read as something else.
fn fold(t: &str) -> Vec<char> {
    let c: Vec<char> = t.chars().collect();
    let half = |x: char| match x {
        '０'..='９' | 'Ａ'..='Ｚ' | 'ａ'..='ｚ' => char::from_u32(x as u32 - 0xFEE0).unwrap_or(x),
        '％' => '%',
        '／' => '/',
        '－' | '−' | '–' => '-',
        '＋' => '+',
        '＝' => '=',
        '～' | '〜' => '~',
        '＄' => '$',
        '￥' => '¥',
        '￡' => '£',
        '\u{3000}' | '\u{a0}' => ' ',
        '〇' => '零',
        x => x,
    };
    let v: Vec<char> = c.iter().map(|&x| half(x)).collect();
    // between two digits the wide colon, point and comma are the ones of a time or a number
    (0..v.len())
        .map(|i| {
            let inside = i > 0 && v[i - 1].is_ascii_digit() && is_digit(&v, i + 1);
            match v[i] {
                '：' if inside => ':',
                '．' if inside => '.',
                x => x,
            }
        })
        .collect()
}

/// `_post_replace` of Paddle: circled numbers and Greek letters.
fn letter_name(c: char) -> Option<&'static str> {
    Some(match c {
        '①' => "一",
        '②' => "二",
        '③' => "三",
        '④' => "四",
        '⑤' => "五",
        '⑥' => "六",
        '⑦' => "七",
        '⑧' => "八",
        '⑨' => "九",
        '⑩' => "十",
        'α' => "阿尔法",
        'β' => "贝塔",
        'γ' | 'Γ' => "伽玛",
        'δ' | 'Δ' => "德尔塔",
        'ε' => "艾普西龙",
        'ζ' => "捷塔",
        'η' => "依塔",
        'θ' | 'Θ' => "西塔",
        'ι' => "艾欧塔",
        'κ' => "喀帕",
        'λ' | 'Λ' => "拉姆达",
        'μ' => "缪",
        'ν' => "拗",
        'ξ' | 'Ξ' => "克西",
        'ο' => "欧米克伦",
        'π' | 'Π' => "派",
        'ρ' => "肉",
        'ς' | 'σ' | 'Σ' => "西格玛",
        'τ' => "套",
        'υ' => "宇普西龙",
        'φ' | 'Φ' => "服艾",
        'χ' => "器",
        'ψ' | 'Ψ' => "普赛",
        'ω' | 'Ω' => "欧米伽",
        _ => return None,
    })
}

fn is_han(c: char) -> bool {
    ('\u{3400}'..='\u{9fff}').contains(&c)
}

/// Numbers, signs and symbols as words. The punctuation is still the one of the text.
pub(crate) fn normalize(t: &str) -> String {
    let c = fold(t);
    let mut out = String::with_capacity(t.len() * 2);
    let mut i = 0;
    while i < c.len() {
        let x = c[i];
        let prev = i.checked_sub(1).map(|p| c[p]);
        if let Some((s, e)) = money(&c, i) {
            out.push_str(&s);
            i = e;
            continue;
        }
        // what is left of a range: 3月-5月, ¥100-200
        let joins = prev.is_some_and(|p| p.is_ascii_digit() || p == '%' || "年月日号点时分岁级楼周元℃度".contains(p));
        if matches!(x, '-' | '~' | '—') && joins && (is_digit(&c, i + 1) || money(&c, i + 1).is_some()) {
            out.push('到');
            i += 1;
            continue;
        }
        // a minus, a plus or a point starts a number only when nothing is glued to its left
        let free = !prev.is_some_and(|p| p.is_ascii_alphanumeric() || p == '-' || p == '.');
        let sign = matches!(x, '-' | '+' | '.') && free && (is_digit(&c, i + 1) || (x == '-' && c.get(i + 1) == Some(&'.') && is_digit(&c, i + 2)));
        if x.is_ascii_digit() || sign {
            if let Some((s, e)) = spoken_number(&c, i, &out) {
                out.push_str(&s);
                i = e.max(i + 1);
                continue;
            }
        }
        let near = |p: Option<char>| p.is_some_and(|p| p.is_ascii_digit() || p == ' ' || p == ')' || p == '(' || is_han(p));
        let math = near(prev) && near(c.get(i + 1).copied()) && c[..i].iter().rev().find(|p| **p != ' ').is_some_and(|p| p.is_ascii_digit() || *p == ')' || is_han(*p));
        match x {
            '×' => out.push('乘'),
            '÷' => out.push_str("除以"),
            '+' if math => out.push('加'),
            '=' if math => out.push_str("等于"),
            '*' if is_digit(&c, i + 1) && prev.is_some_and(|p| p.is_ascii_digit()) => out.push('乘'),
            '-' if prev.is_some_and(|p| p.is_ascii_alphabetic()) && c.get(i + 1).is_some_and(char::is_ascii_alphabetic) => out.push('-'),
            // 元/月: 每; 和/或: nothing
            '/' if prev.is_some_and(|p| "元块次米克吨斤升人度".contains(p)) && c.get(i + 1).is_some_and(|n| "年月日天周时小分秒个人次平斤吨米升".contains(*n)) => out.push('每'),
            '-' | '/' | '*' | '#' | '_' | '`' | '|' | '<' | '>' | '=' | '+' | '~' | '^' | '\\' | '{' | '}' | '@' | '&' | '•' | '·' | '・' | '‧' => out.push(' '),
            x => match letter_name(x) {
                Some(n) => out.push_str(n),
                None => out.push(x),
            },
        }
        i += 1;
    }
    out
}

/// `ZHG2P.map_punctuation` of misaki (every mark becomes the plain one and a space), with a few more marks; runs of spaces become one,
/// and a space between two Chinese characters is dropped (Paddle: `text.replace(" ", "")`).
pub(crate) fn punctuation(t: &str) -> String {
    let mut s = String::with_capacity(t.len());
    let mut chars = t.chars().peekable();
    while let Some(c) = chars.next() {
        let next = chars.peek().copied();
        match c {
            '、' | '，' => s.push_str(", "),
            '。' | '．' | '｡' => s.push_str(". "),
            '！' => s.push_str("! "),
            '：' => s.push_str(": "),
            '；' => s.push_str("; "),
            '？' => s.push_str("? "),
            '«' | '《' | '「' | '【' | '『' | '〈' | '〖' => s.push_str(" “"),
            '»' | '》' | '」' | '】' | '』' | '〉' | '〗' => s.push_str("” "),
            '（' | '［' | '〔' | '[' => s.push_str(" ("),
            '）' | '］' | '〕' | ']' => s.push_str(") "),
            '—' | '…' => {
                // —— and …… are one mark
                while chars.peek() == Some(&c) {
                    chars.next();
                }
                s.push(c);
            }
            '‘' => {}
            // an apostrophe only inside an English word
            '’' | '\'' => {
                if s.ends_with(|p: char| p.is_ascii_alphabetic()) && next.is_some_and(|n| n.is_ascii_alphabetic()) {
                    s.push('\'');
                }
            }
            c if c.is_whitespace() => s.push(' '),
            c => s.push(c),
        }
    }
    let mut out = String::with_capacity(s.len());
    let mut chars = s.trim().chars().peekable();
    while let Some(c) = chars.next() {
        if c == ' ' && (chars.peek() == Some(&' ') || (out.ends_with(is_han) && chars.peek().is_some_and(|&n| is_han(n)))) {
            continue;
        }
        out.push(c);
    }
    out
}
