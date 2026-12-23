//! Japanese numbers written out in hiragana: cardinals, digit-by-digit readings, and the numbers
//! with a counter (the irregular readings of days, months, people, minutes, long and short
//! pronunciations of the counters). Everything here returns hiragana text (with the prolonged
//! sound mark for the loanword units); `ja_rules::kana_phones` turns it into phones.
//!
//! The kanji numerals ("two thousand twenty-six") are parsed by `parse_kanji_number`.

const DIGIT: [&str; 10] = ["ぜろ", "いち", "に", "さん", "よん", "ご", "ろく", "なな", "はち", "きゅう"];

/// How the digits 4, 7 and 9 are read when they are the LAST digit of the number (it depends on
/// the counter: 4 people = yo-nin, 4 o'clock = yo-ji, 7 o'clock = shichi-ji, 9 o'clock = ku-ji).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Flavor {
    pub four: &'static str,
    pub seven: &'static str,
    pub nine: &'static str,
}

pub(crate) const PLAIN: Flavor = Flavor { four: "よん", seven: "なな", nine: "きゅう" };
pub(crate) const YO: Flavor = Flavor { four: "よ", seven: "なな", nine: "きゅう" };
pub(crate) const JI: Flavor = Flavor { four: "よ", seven: "しち", nine: "く" };
pub(crate) const JIKAN: Flavor = Flavor { four: "よ", seven: "なな", nine: "く" };

fn ones_word(o: usize, fl: &Flavor, flavored: bool) -> &'static str {
    if flavored {
        if o == 4 {
            return fl.four;
        }
        if o == 7 {
            return fl.seven;
        }
        if o == 9 {
            return fl.nine;
        }
    }
    DIGIT[o.min(9)]
}

/// 1..=9999 in hiragana. `flavored`: the ones digit takes the flavor (the last group of a number).
fn below_10000(g: u32, fl: &Flavor, flavored: bool) -> String {
    let th = (g / 1000) as usize;
    let h = ((g / 100) % 10) as usize;
    let t = ((g / 10) % 10) as usize;
    let o = (g % 10) as usize;
    let mut s = String::new();
    match th {
        0 => {}
        1 => s.push_str("せん"),
        3 => s.push_str("さんぜん"),
        8 => s.push_str("はっせん"),
        d => {
            s.push_str(DIGIT[d.min(9)]);
            s.push_str("せん");
        }
    }
    match h {
        0 => {}
        1 => s.push_str("ひゃく"),
        3 => s.push_str("さんびゃく"),
        6 => s.push_str("ろっぴゃく"),
        8 => s.push_str("はっぴゃく"),
        d => {
            s.push_str(DIGIT[d.min(9)]);
            s.push_str("ひゃく");
        }
    }
    match t {
        0 => {}
        1 => s.push_str("じゅう"),
        d => {
            s.push_str(DIGIT[d.min(9)]);
            s.push_str("じゅう");
        }
    }
    if o > 0 {
        s.push_str(ones_word(o, fl, flavored));
    }
    s
}

/// The digits of a string read one by one (non-digits are ignored).
pub(crate) fn digits_reading(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if let Some(d) = c.to_digit(10) {
            out.push_str(DIGIT[d as usize]);
        }
    }
    out
}

const TEN_POW_16: u128 = 10_000_000_000_000_000;

/// The cardinal number in hiragana. Zero is "ぜろ". From 10^16 up the digits are read one by one.
pub(crate) fn cardinal(n: u128, fl: &Flavor) -> String {
    if n == 0 {
        return DIGIT[0].to_string();
    }
    if n >= TEN_POW_16 {
        return digits_reading(&n.to_string());
    }
    let groups: [(u32, &str); 4] = [
        ((n / 1_000_000_000_000 % 10_000) as u32, "ちょう"),
        ((n / 100_000_000 % 10_000) as u32, "おく"),
        ((n / 10_000 % 10_000) as u32, "まん"),
        ((n % 10_000) as u32, ""),
    ];
    let mut s = String::new();
    for (g, unit) in groups.iter() {
        if *g == 0 {
            continue;
        }
        if !unit.is_empty() && *g == 1 {
            s.push_str("いち");
        } else {
            s.push_str(&below_10000(*g, fl, unit.is_empty()));
        }
        s.push_str(unit);
    }
    s
}

/// The counters. `K`: sound change of the k/s counters (1, 6, 8, 10 take the small tsu);
/// `H(h, p, b)`: the counter that starts with h (p after 1 6 8 10, b after 3).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Counter {
    Nen,
    Gatsu,
    Nichi,
    Ji,
    Fun,
    Nin,
    Tsu,
    Sai,
    En,
    Jikan,
    Percent,
    Plain(&'static str),
    PlainYo(&'static str),
    K(&'static str, &'static str),
    H(&'static str, &'static str, &'static str),
}

/// (surface, counter). The longest surface that matches wins. Latin surfaces are lowercase and
/// match any case; they must not be followed by another letter.
const COUNTERS: &[(&str, Counter)] = &[
    ("年生", Counter::PlainYo("ねんせい")),
    ("年間", Counter::PlainYo("ねんかん")),
    ("年", Counter::Nen),
    ("月", Counter::Gatsu),
    ("日間", Counter::Plain("にちかん")),
    ("日", Counter::Nichi),
    ("時間", Counter::Jikan),
    ("時", Counter::Ji),
    ("分", Counter::Fun),
    ("秒", Counter::Plain("びょう")),
    ("人", Counter::Nin),
    ("本", Counter::H("ほん", "ぽん", "ぼん")),
    ("杯", Counter::H("はい", "ぱい", "ばい")),
    ("匹", Counter::H("ひき", "ぴき", "びき")),
    ("個", Counter::K("こ", "こ")),
    ("枚", Counter::Plain("まい")),
    ("台", Counter::Plain("だい")),
    ("回", Counter::K("かい", "かい")),
    ("階", Counter::K("かい", "がい")),
    ("歳", Counter::Sai),
    ("才", Counter::Sai),
    ("円", Counter::En),
    ("冊", Counter::K("さつ", "さつ")),
    ("つ", Counter::Tsu),
    ("週間", Counter::K("しゅうかん", "しゅうかん")),
    ("週", Counter::K("しゅう", "しゅう")),
    ("ヶ月", Counter::K("かげつ", "かげつ")),
    ("ヵ月", Counter::K("かげつ", "かげつ")),
    ("ケ月", Counter::K("かげつ", "かげつ")),
    ("か月", Counter::K("かげつ", "かげつ")),
    ("カ月", Counter::K("かげつ", "かげつ")),
    ("倍", Counter::Plain("ばい")),
    ("番", Counter::Plain("ばん")),
    ("号", Counter::Plain("ごう")),
    ("度", Counter::Plain("ど")),
    ("位", Counter::Plain("い")),
    ("点", Counter::Plain("てん")),
    ("割", Counter::Plain("わり")),
    ("件", Counter::K("けん", "けん")),
    ("軒", Counter::K("けん", "けん")),
    ("校", Counter::K("こう", "こう")),
    ("社", Counter::Plain("しゃ")),
    ("部", Counter::Plain("ぶ")),
    ("組", Counter::Plain("くみ")),
    ("名", Counter::Plain("めい")),
    ("頭", Counter::Plain("とう")),
    ("世紀", Counter::Plain("せいき")),
    ("ドル", Counter::Plain("どる")),
    ("ユーロ", Counter::Plain("ゆーろ")),
    ("ポンド", Counter::Plain("ぽんど")),
    ("キロメートル", Counter::Plain("きろめーとる")),
    ("メートル", Counter::Plain("めーとる")),
    ("センチ", Counter::Plain("せんち")),
    ("ミリ", Counter::Plain("みり")),
    ("キロ", Counter::Plain("きろ")),
    ("グラム", Counter::Plain("ぐらむ")),
    ("リットル", Counter::Plain("りっとる")),
    ("パーセント", Counter::Percent),
    ("%", Counter::Percent),
    ("℃", Counter::Plain("ど")),
    ("°c", Counter::Plain("ど")),
    ("km", Counter::Plain("きろめーとる")),
    ("kg", Counter::Plain("きろぐらむ")),
    ("cm", Counter::Plain("せんち")),
    ("mm", Counter::Plain("みり")),
    ("mg", Counter::Plain("みりぐらむ")),
    ("ml", Counter::Plain("みりりっとる")),
    ("kb", Counter::Plain("きろばいと")),
    ("mb", Counter::Plain("めがばいと")),
    ("gb", Counter::Plain("ぎがばいと")),
    ("tb", Counter::Plain("てらばいと")),
    ("khz", Counter::Plain("きろへるつ")),
    ("mhz", Counter::Plain("めがへるつ")),
    ("ghz", Counter::Plain("ぎがへるつ")),
    ("hz", Counter::Plain("へるつ")),
    ("kw", Counter::Plain("きろわっと")),
    ("kcal", Counter::Plain("きろかろりー")),
    ("ms", Counter::Plain("みりびょう")),
    ("px", Counter::Plain("ぴくせる")),
    ("m", Counter::Plain("めーとる")),
    ("g", Counter::Plain("ぐらむ")),
    ("l", Counter::Plain("りっとる")),
    ("w", Counter::Plain("わっと")),
    ("v", Counter::Plain("ぼると")),
];

/// The counter that starts at `at` and how many characters it takes.
pub(crate) fn match_counter(chars: &[char], at: usize) -> Option<(Counter, usize)> {
    let mut best: Option<(Counter, usize)> = None;
    for (surf, ctr) in COUNTERS {
        let m = surf.chars().count();
        if at + m > chars.len() {
            continue;
        }
        if let Some((_, bl)) = best {
            if bl >= m {
                continue;
            }
        }
        let mut ok = true;
        for (k, sc) in surf.chars().enumerate() {
            let c = chars[at + k];
            if c != sc && c.to_ascii_lowercase() != sc {
                ok = false;
                break;
            }
        }
        if !ok {
            continue;
        }
        let last = surf.chars().last().unwrap_or(' ');
        if last.is_ascii_alphabetic() && at + m < chars.len() && chars[at + m].is_ascii_alphabetic() {
            continue;
        }
        best = Some((*ctr, m));
    }
    best
}

/// The reading of a counter without a number (for a decimal or a huge number before it).
pub(crate) fn unit_base(c: Counter) -> &'static str {
    match c {
        Counter::Nen => "ねん",
        Counter::Gatsu => "がつ",
        Counter::Nichi => "にち",
        Counter::Ji => "じ",
        Counter::Fun => "ふん",
        Counter::Nin => "にん",
        Counter::Tsu => "つ",
        Counter::Sai => "さい",
        Counter::En => "えん",
        Counter::Jikan => "じかん",
        Counter::Percent => "ぱーせんと",
        Counter::Plain(r) => r,
        Counter::PlainYo(r) => r,
        Counter::K(h, _) => h,
        Counter::H(h, _, _) => h,
    }
}

/// The sound-change counters: the number with the small tsu before 1, 6, 8, 10 (and the round
/// tens and hundreds), b after 3 and p after 1, 6, 8 for the h-counters.
fn hk(n: u128, h: &str, p: &str, b: &str, p4: bool) -> String {
    if n == 0 {
        return format!("ぜろ{}", h);
    }
    let d = (n % 10) as usize;
    if d == 0 {
        let base = cardinal(n, &PLAIN);
        let pairs: [(&str, &str); 4] = [("じゅう", "じゅっ"), ("ひゃく", "ひゃっ"), ("びゃく", "びゃっ"), ("ぴゃく", "ぴゃっ")];
        for (suf, rep) in pairs.iter() {
            if let Some(stem) = base.strip_suffix(*suf) {
                return format!("{}{}{}", stem, rep, p);
            }
        }
        return format!("{}{}", base, h);
    }
    let tens = n - d as u128;
    let pre = if tens > 0 { cardinal(tens, &PLAIN) } else { String::new() };
    let (mid, unit): (&str, &str) = match d {
        1 => ("いっ", p),
        6 => ("ろっ", p),
        8 => ("はっ", p),
        3 => ("さん", b),
        4 => ("よん", if p4 { p } else { h }),
        _ => (DIGIT[d], h),
    };
    format!("{}{}{}", pre, mid, unit)
}

const DAYS: [&str; 10] = ["ついたち", "ふつか", "みっか", "よっか", "いつか", "むいか", "なのか", "ようか", "ここのか", "とおか"];
const MONTHS: [&str; 12] = [
    "いちがつ",
    "にがつ",
    "さんがつ",
    "しがつ",
    "ごがつ",
    "ろくがつ",
    "しちがつ",
    "はちがつ",
    "くがつ",
    "じゅうがつ",
    "じゅういちがつ",
    "じゅうにがつ",
];
const TSU: [&str; 10] = ["ひとつ", "ふたつ", "みっつ", "よっつ", "いつつ", "むっつ", "ななつ", "やっつ", "ここのつ", "とお"];

/// The number with its counter, in hiragana.
pub(crate) fn read_with_counter(n: u128, c: Counter) -> String {
    match c {
        Counter::Nichi => {
            if (1..=10).contains(&n) {
                return DAYS[(n - 1) as usize].to_string();
            }
            match n {
                14 => "じゅうよっか".to_string(),
                20 => "はつか".to_string(),
                24 => "にじゅうよっか".to_string(),
                _ => format!("{}にち", cardinal(n, &PLAIN)),
            }
        }
        Counter::Gatsu => {
            if (1..=12).contains(&n) {
                MONTHS[(n - 1) as usize].to_string()
            } else {
                format!("{}がつ", cardinal(n, &PLAIN))
            }
        }
        Counter::Nen => format!("{}ねん", cardinal(n, &YO)),
        Counter::Ji => {
            if n == 0 {
                "れいじ".to_string()
            } else {
                format!("{}じ", cardinal(n, &JI))
            }
        }
        Counter::Jikan => format!("{}じかん", cardinal(n, &JIKAN)),
        Counter::Fun => hk(n, "ふん", "ぷん", "ぷん", true),
        Counter::Nin => match n {
            1 => "ひとり".to_string(),
            2 => "ふたり".to_string(),
            _ => format!("{}にん", cardinal(n, &YO)),
        },
        Counter::Tsu => {
            if (1..=10).contains(&n) {
                TSU[(n - 1) as usize].to_string()
            } else {
                format!("{}こ", cardinal(n, &PLAIN))
            }
        }
        Counter::Sai => {
            if n == 20 {
                "はたち".to_string()
            } else {
                hk(n, "さい", "さい", "さい", false)
            }
        }
        Counter::En => format!("{}えん", cardinal(n, &YO)),
        Counter::Percent => hk(n, "ぱーせんと", "ぱーせんと", "ぱーせんと", false),
        Counter::Plain(r) => format!("{}{}", cardinal(n, &PLAIN), r),
        Counter::PlainYo(r) => format!("{}{}", cardinal(n, &YO), r),
        Counter::K(h, b) => hk(n, h, h, b, false),
        Counter::H(h, p, b) => hk(n, h, p, b, false),
    }
}

/// The value of a kanji numeral run, or the digits when the run is positional (二〇二六).
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum KNum {
    Value(u128),
    Digits(String),
}

/// The digit value of a kanji digit character.
pub(crate) fn kanji_digit(c: char) -> Option<u32> {
    match c {
        '〇' | '零' => Some(0),
        '一' => Some(1),
        '二' => Some(2),
        '三' => Some(3),
        '四' => Some(4),
        '五' => Some(5),
        '六' => Some(6),
        '七' => Some(7),
        '八' => Some(8),
        '九' => Some(9),
        _ => None,
    }
}

pub(crate) fn is_kanji_numeral(c: char) -> bool {
    kanji_digit(c).is_some() || matches!(c, '十' | '百' | '千' | '万' | '億' | '兆')
}

fn digits_of(run: &[char]) -> String {
    let mut s = String::new();
    for &c in run {
        if let Some(d) = kanji_digit(c) {
            s.push(char::from_digit(d, 10).unwrap_or('0'));
        }
    }
    s
}

/// Parses a run of kanji numerals (at most 40 characters are looked at).
pub(crate) fn parse_kanji_number(run: &[char]) -> KNum {
    let run = if run.len() > 40 { &run[..40] } else { run };
    let structural = run.iter().any(|&c| matches!(c, '十' | '百' | '千' | '万' | '億' | '兆'));
    if !structural {
        if run.len() == 1 {
            return KNum::Value(run.first().and_then(|&c| kanji_digit(c)).unwrap_or(0) as u128);
        }
        return KNum::Digits(digits_of(run));
    }
    let mut total: u128 = 0;
    let mut section: u128 = 0;
    let mut cur: Option<u128> = None;
    for &c in run {
        if let Some(d) = kanji_digit(c) {
            if cur.is_some() {
                return KNum::Digits(digits_of(run));
            }
            cur = Some(d as u128);
            continue;
        }
        let small: u128 = match c {
            '十' => 10,
            '百' => 100,
            '千' => 1000,
            _ => 0,
        };
        if small > 0 {
            section += cur.unwrap_or(1) * small;
            cur = None;
            continue;
        }
        let big: u128 = match c {
            '万' => 10_000,
            '億' => 100_000_000,
            _ => 1_000_000_000_000,
        };
        let part = section + cur.unwrap_or(0);
        let part = if part == 0 { 1 } else { part };
        total += part * big;
        section = 0;
        cur = None;
    }
    total += section + cur.unwrap_or(0);
    KNum::Value(total)
}
