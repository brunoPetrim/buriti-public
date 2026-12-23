//! Text normalisation for Hindi: Devanagari and Arabic digits to ASCII digits, nukta letters composed into the
//! one canonical form, quotes and brackets, the danda, numbers (Indian grouping), ordinals, percentages,
//! money (₹ $ € £), times, dates, units, abbreviations, acronyms (spelled with the Devanagari letter names),
//! URLs and e-mail addresses, all written as words.
//!
//! The output uses only: Devanagari letters, lowercase Latin letters (a-z; the g2p step reads them),
//! spaces, the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and `\n` for a paragraph
//! break. Everything else is dropped (documented: letters of other scripts and emoji are not read).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - the decimal sign is the point, the comma only groups digits (1,00,000 and 1,234,567 are both read);
//! - a 10-digit string, a string with a leading zero and a `+` number are read digit by digit (phone numbers);
//! - 24-hour times are read as written (`18:45` = अठारह बजकर पैंतालीस मिनट), with a.m./p.m. the part of the day is said;
//! - dates are day, month name, year (`31/12/2026`); two-digit years: up to 50 is 20yy, above 50 is 19yy;
//! - an all-capital Latin word of up to three letters, or without a vowel, is spelled with the Hindi letter names;
//! - the period after an abbreviation is not a sentence end, except for etc.

use super::hi_numbers as num;
use super::hi_numbers::Cur;
use super::hi_rules::{letter_name, plant_hi};
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, words) read after a number (`5 km`, `5km`).
const UNITS: &[(&str, &str)] = &[
    ("km", "किलोमीटर"),
    ("kg", "किलोग्राम"),
    ("cm", "सेंटीमीटर"),
    ("mm", "मिलीमीटर"),
    ("m", "मीटर"),
    ("g", "ग्राम"),
    ("mg", "मिलीग्राम"),
    ("ml", "मिलीलीटर"),
    ("l", "लीटर"),
    ("h", "घंटे"),
    ("hr", "घंटे"),
    ("min", "मिनट"),
    ("s", "सेकंड"),
    ("sec", "सेकंड"),
    ("ms", "मिलीसेकंड"),
    ("kb", "किलोबाइट"),
    ("mb", "मेगाबाइट"),
    ("gb", "गीगाबाइट"),
    ("tb", "टेराबाइट"),
    ("hz", "हर्ट्ज़"),
    ("khz", "किलोहर्ट्ज़"),
    ("mhz", "मेगाहर्ट्ज़"),
    ("ghz", "गीगाहर्ट्ज़"),
    ("kw", "किलोवाट"),
    ("w", "वाट"),
    ("km/h", "किलोमीटर प्रति घंटा"),
    ("kmph", "किलोमीटर प्रति घंटा"),
    ("m/s", "मीटर प्रति सेकंड"),
];

/// Abbreviations read without a number (the dots inside are kept in the key, the final dot is not).
const ABBR: &[(&str, &str)] = &[
    ("dr", "डॉक्टर"),
    ("mr", "मिस्टर"),
    ("mrs", "मिसेज़"),
    ("ms", "मिस"),
    ("prof", "प्रोफ़ेसर"),
    ("jr", "जूनियर"),
    ("vs", "बनाम"),
    ("etc", "इत्यादि"),
    ("e.g", "उदाहरण के लिए"),
    ("i.e", "यानी"),
    ("approx", "लगभग"),
    ("ltd", "लिमिटेड"),
    ("pvt", "प्राइवेट"),
    ("a.m", "सुबह"),
    ("p.m", "शाम"),
    ("डॉ", "डॉक्टर"),
    ("प्रो", "प्रोफ़ेसर"),
    ("पृ", "पृष्ठ"),
    ("क्र", "क्रमांक"),
    ("पं", "पंडित"),
    ("रु", "रुपये"),
    ("वि.वि", "विश्वविद्यालय"),
];

fn unit_of(s: &str) -> Option<&'static str> {
    UNITS.iter().find(|(a, _)| *a == s).map(|(_, w)| *w)
}

fn abbr_of(core: &str) -> Option<&'static str> {
    let k = core.to_lowercase();
    ABBR.iter().find(|(a, _)| canon(a) == k).map(|(_, w)| *w)
}

// ---------------------------------------------------------------------------------------------
// characters

/// Put a character after the ones already in `out`, composing the nukta into the precomposed letters
/// (U+0958 to U+095F, U+0929, U+0931, U+0934); a nukta that composes with nothing is dropped.
fn push_composed(out: &mut Vec<char>, c: char) {
    if c == '\u{093C}' {
        if let Some(&b) = out.last() {
            let m = match b {
                '\u{0915}' => Some('\u{0958}'),
                '\u{0916}' => Some('\u{0959}'),
                '\u{0917}' => Some('\u{095A}'),
                '\u{091C}' => Some('\u{095B}'),
                '\u{0921}' => Some('\u{095C}'),
                '\u{0922}' => Some('\u{095D}'),
                '\u{092B}' => Some('\u{095E}'),
                '\u{092F}' => Some('\u{095F}'),
                '\u{0928}' => Some('\u{0929}'),
                '\u{0930}' => Some('\u{0931}'),
                '\u{0933}' => Some('\u{0934}'),
                _ => None,
            };
            if let Some(x) = m {
                let l = out.len();
                out[l - 1] = x;
            }
        }
        return;
    }
    out.push(c);
}

/// The characters of a text in the canonical form (nukta composed).
pub(crate) fn compose_chars(s: &str) -> Vec<char> {
    let mut out: Vec<char> = Vec::with_capacity(s.len() / 2);
    for c in s.chars() {
        push_composed(&mut out, c);
    }
    out
}

/// The text in the canonical form (nukta composed): the form every table and the lexicon are put into.
pub(crate) fn canon(s: &str) -> String {
    compose_chars(s).into_iter().collect()
}

fn fold_latin(c: char) -> char {
    match c {
        'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' => 'a',
        'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => 'A',
        'è' | 'é' | 'ê' | 'ë' => 'e',
        'È' | 'É' | 'Ê' | 'Ë' => 'E',
        'ì' | 'í' | 'î' | 'ï' => 'i',
        'Ì' | 'Í' | 'Î' | 'Ï' => 'I',
        'ò' | 'ó' | 'ô' | 'õ' | 'ö' => 'o',
        'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' => 'O',
        'ù' | 'ú' | 'û' | 'ü' => 'u',
        'Ù' | 'Ú' | 'Û' | 'Ü' => 'U',
        'ñ' => 'n',
        'Ñ' => 'N',
        'ç' => 'c',
        'Ç' => 'C',
        _ => c,
    }
}

/// Clean the text: digits of other scripts to ASCII, zero-width characters dropped, the danda is a full stop,
/// nukta composed. The case is kept (acronyms need it). Refuses a text above `MAX_TEXT_CHARS` characters.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        let m = match c {
            '\u{0966}'..='\u{096F}' => char::from(b'0' + (c as u32 - 0x0966) as u8),
            '\u{0660}'..='\u{0669}' => char::from(b'0' + (c as u32 - 0x0660) as u8),
            '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}' | '\u{00AD}' => continue,
            '\u{0964}' | '\u{0965}' => '.',
            other => fold_latin(other),
        };
        push_composed(&mut out, m);
    }
    Ok(out)
}

/// A Devanagari letter or sign that is read (the danda, the digits and the abbreviation sign are not).
pub(crate) fn is_dev_letter(c: char) -> bool {
    ('\u{0900}'..='\u{0963}').contains(&c) || ('\u{0971}'..='\u{097F}').contains(&c)
}

/// The letters of the normalised text.
pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || is_dev_letter(c)
}

// ---------------------------------------------------------------------------------------------
// tokens

fn finish_token(toks: &mut Vec<String>, cur: &mut String) {
    if cur.is_empty() {
        return;
    }
    if cur.chars().all(|c| c == '-') {
        toks.push("\u{2014}".to_string());
        cur.clear();
    } else {
        toks.push(std::mem::take(cur));
    }
}

/// Whitespace-separated chunks; quotes vanish, brackets and dashes become tokens of their own, two or
/// more line breaks become the paragraph token "\n".
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    for &c in chars {
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201c}' | '\u{201d}' | '"' | '\'' | '`' | '\u{ab}' | '\u{bb}' => continue,
            '(' | ')' | '[' | ']' | '{' | '}' => {
                if in_ws && nl >= 2 {
                    toks.push("\n".to_string());
                }
                finish_token(&mut toks, &mut cur);
                toks.push(",".to_string());
                in_ws = false;
                continue;
            }
            '\u{2013}' | '\u{2014}' => {
                if in_ws && nl >= 2 {
                    toks.push("\n".to_string());
                }
                finish_token(&mut toks, &mut cur);
                toks.push("\u{2014}".to_string());
                in_ws = false;
                continue;
            }
            '\u{2026}' => {
                cur.push('.');
                continue;
            }
            _ => {}
        }
        if c.is_whitespace() {
            if !in_ws {
                finish_token(&mut toks, &mut cur);
                in_ws = true;
                nl = 0;
            }
            if c == '\n' {
                nl += 1;
            }
        } else {
            if in_ws {
                if nl >= 2 {
                    toks.push("\n".to_string());
                }
                in_ws = false;
            }
            if c.is_control() {
                finish_token(&mut toks, &mut cur);
                continue;
            }
            cur.push(c);
        }
    }
    finish_token(&mut toks, &mut cur);
    toks
}

fn is_pause_char(c: char) -> bool {
    matches!(c, '.' | ',' | ';' | ':' | '?' | '!' | '\u{2014}')
}

/// (core, trailing pause marks without repeats)
fn split_token(t: &str) -> (String, String) {
    let ch: Vec<char> = t.chars().collect();
    let mut a = 0;
    while a < ch.len() && matches!(ch[a], '-' | '*' | '#' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\' | '<' | '>') {
        // a minus sign right before a digit belongs to the number
        if ch[a] == '-' && a + 1 < ch.len() && ch[a + 1].is_ascii_digit() {
            break;
        }
        a += 1;
    }
    let mut b = ch.len();
    while b > a && (is_pause_char(ch[b - 1]) || matches!(ch[b - 1], '-' | '*' | '#' | '_' | '~' | '^' | '|' | '\\')) {
        b -= 1;
    }
    let core: String = ch[a..b].iter().collect();
    let mut trail = String::new();
    let marks: Vec<char> = if a >= b { ch.iter().copied().filter(|c| is_pause_char(*c)).collect() } else { ch[b..].iter().copied().filter(|c| is_pause_char(*c)).collect() };
    for c in marks {
        if !trail.ends_with(c) {
            trail.push(c);
        }
    }
    (core, trail)
}

fn add(res: &mut String, w: &str) {
    if w.is_empty() {
        return;
    }
    if !res.is_empty() && !res.ends_with(' ') {
        res.push(' ');
    }
    res.push_str(w);
}

fn punct(res: &mut String, c: char) {
    if res.is_empty() || res.ends_with(c) {
        return;
    }
    res.push(c);
}

// ---------------------------------------------------------------------------------------------
// words

/// The Devanagari letter names of a run of Latin letters, separated by spaces.
fn spell(run: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    for c in run.chars() {
        if let Some(n) = letter_name(c) {
            parts.push(n);
        }
    }
    parts.join(" ")
}

/// A run of letters of one script as words: a Latin run in capitals of up to three letters (or without a
/// vowel) is spelled, any other Latin run is lowercased; abbreviations are written out.
fn read_run(run: &str, dev: bool) -> String {
    if dev {
        let c = canon(run);
        return match abbr_of(&c) {
            Some(w) => w.to_string(),
            None => c,
        };
    }
    let all_caps = run.chars().all(|c| c.is_ascii_uppercase());
    let has_vowel = run.chars().any(|c| matches!(c.to_ascii_lowercase(), 'a' | 'e' | 'i' | 'o' | 'u'));
    if all_caps && (run.chars().count() <= 3 || !has_vowel) {
        return spell(run);
    }
    let low = run.to_lowercase();
    match abbr_of(&low) {
        Some(w) => w.to_string(),
        None => low,
    }
}

fn cur_of(c: char) -> Option<Cur> {
    match c {
        '\u{20B9}' => Some(Cur::Rupee),
        '$' => Some(Cur::Dollar),
        '\u{20AC}' => Some(Cur::Euro),
        '\u{00A3}' => Some(Cur::Pound),
        _ => None,
    }
}

/// A number that starts at `ch[i]` (digits with the commas and the point that belong to it), written out
/// in `res` with what follows it (%, degrees, a unit, an ordinal suffix); returns the next index.
fn number_at(ch: &[char], i: usize, cur: Option<Cur>, res: &mut String) -> usize {
    let n = ch.len();
    let mut s = String::new();
    let mut j = i;
    // at most 64 characters at a time, so that a long run of "1,1,1,..." is read in linear time
    while j < n && s.len() < 64 {
        let c = ch[j];
        if c.is_ascii_digit() {
            s.push(c);
            j += 1;
        } else if (c == ',' || c == '.') && j + 1 < n && ch[j + 1].is_ascii_digit() && !s.is_empty() {
            s.push(c);
            j += 1;
        } else {
            break;
        }
    }
    // the longest prefix that is a well formed number
    let mut cut = s.len();
    let mut words;
    let mut money = false;
    loop {
        let cand = &s[..cut];
        let w = match cur {
            Some(c) => num::money_words(c, cand),
            None => num::number_words(cand),
        };
        if let Some(w) = w {
            words = w;
            money = cur.is_some();
            break;
        }
        match cand.rfind(|c: char| c == ',' || c == '.') {
            Some(p) if p > 0 => cut = p,
            _ => {
                words = num::digits_words(cand);
                break;
            }
        }
    }
    if let (Some(c), false) = (cur, money) {
        words.push(' ');
        words.push_str(num::cur_name(c));
    }
    let numeric: String = s[..cut].to_string();
    let mut end = i + cut;
    if cur.is_none() {
        if end < n && ch[end] == '%' {
            if !plant_hi(13) {
                words.push_str(" प्रतिशत");
            }
            end += 1;
        } else if end < n && ch[end] == '\u{00B0}' {
            end += 1;
            let nx = if end < n { ch[end] } else { ' ' };
            let after = if end + 1 < n { ch[end + 1] } else { ' ' };
            if matches!(nx, 'c' | 'C') && !after.is_ascii_alphabetic() {
                words.push_str(" डिग्री सेल्सियस");
                end += 1;
            } else if matches!(nx, 'f' | 'F') && !after.is_ascii_alphabetic() {
                words.push_str(" डिग्री फ़ारेनहाइट");
                end += 1;
            } else {
                words.push_str(" डिग्री");
            }
        } else if end < n && cur_of(ch[end]).is_some() {
            if let Some(c) = cur_of(ch[end]) {
                if let Some(w) = num::money_words(c, &numeric) {
                    words = w;
                    end += 1;
                }
            }
        } else if end < n && (is_dev_letter(ch[end]) || ch[end].is_ascii_alphabetic()) {
            let dev = is_dev_letter(ch[end]);
            let mut k = end;
            while k < n && ((dev && is_dev_letter(ch[k])) || (!dev && ch[k].is_ascii_alphabetic())) {
                k += 1;
            }
            let suf: String = ch[end..k].iter().collect();
            let suf_c = if dev { canon(&suf) } else { suf.to_lowercase() };
            let mut handled = false;
            if num::is_digit_str(&numeric) {
                if let Ok(v) = numeric.parse::<u64>() {
                    if let Some(w) = num::ordinal_suffix(v, &suf_c) {
                        words = w;
                        end = k;
                        handled = true;
                    }
                }
            }
            if !handled {
                if let Some(u) = unit_of(&suf_c) {
                    words.push(' ');
                    words.push_str(u);
                    end = k;
                }
            }
        }
    }
    add(res, &words);
    end
}

/// Anything else: letters stay (spelled or lowercased), digit runs become words, a few symbols are read,
/// the rest is dropped.
fn general(ch: &[char]) -> String {
    let mut res = String::new();
    let n = ch.len();
    let mut i = 0;
    while i < n {
        let c = ch[i];
        if c.is_ascii_digit() {
            i = number_at(ch, i, None, &mut res);
        } else if is_dev_letter(c) || c.is_ascii_alphabetic() {
            let dev = is_dev_letter(c);
            let mut j = i;
            while j < n && ((dev && is_dev_letter(ch[j])) || (!dev && ch[j].is_ascii_alphabetic())) {
                j += 1;
            }
            let run: String = ch[i..j].iter().collect();
            add(&mut res, &read_run(&run, dev));
            i = j;
        } else {
            if let Some(cur) = cur_of(c) {
                if i + 1 < n && ch[i + 1].is_ascii_digit() {
                    i = number_at(ch, i + 1, Some(cur), &mut res);
                    continue;
                }
                add(&mut res, num::cur_name(cur));
                i += 1;
                continue;
            }
            match c {
                '-' | '\u{2212}' => {
                    if i + 1 < n && ch[i + 1].is_ascii_digit() && (i == 0 || !ch[i - 1].is_alphanumeric()) {
                        add(&mut res, "माइनस");
                    }
                }
                '&' => add(&mut res, "और"),
                '+' => add(&mut res, "प्लस"),
                '=' => add(&mut res, "बराबर"),
                '%' => add(&mut res, "प्रतिशत"),
                '@' => add(&mut res, "ऐट"),
                '#' => add(&mut res, "हैश"),
                '/' => {
                    if i > 0 && ch[i - 1].is_ascii_digit() && i + 1 < n && ch[i + 1].is_ascii_digit() {
                        add(&mut res, "बटा");
                    } else {
                        add(&mut res, "स्लैश");
                    }
                }
                '*' => add(&mut res, "स्टार"),
                '\u{00B0}' => add(&mut res, "डिग्री"),
                '<' => add(&mut res, "से कम"),
                '>' => add(&mut res, "से ज़्यादा"),
                '\u{00D7}' => add(&mut res, "गुणा"),
                '\u{00F7}' => add(&mut res, "भाग"),
                '\u{00B1}' => add(&mut res, "प्लस माइनस"),
                c if is_pause_char(c) && c != '\u{2014}' => punct(&mut res, c),
                _ => {}
            }
            i += 1;
        }
    }
    canon(&res)
}

/// A URL or an e-mail address read character by character (words stay words, `www` is spelled).
fn read_url(s: &str) -> String {
    let mut t = s;
    for p in ["https://", "http://", "ftp://"] {
        if let Some(r) = t.strip_prefix(p) {
            t = r;
            break;
        }
    }
    let ch: Vec<char> = t.chars().collect();
    let n = ch.len();
    let mut res = String::new();
    let mut i = 0;
    while i < n {
        let c = ch[i];
        if c.is_ascii_alphabetic() {
            let mut j = i;
            while j < n && ch[j].is_ascii_alphabetic() {
                j += 1;
            }
            let w: String = ch[i..j].iter().collect::<String>().to_lowercase();
            if w == "www" {
                add(&mut res, &spell(&w));
            } else {
                add(&mut res, &w);
            }
            i = j;
            continue;
        }
        if c.is_ascii_digit() {
            let mut j = i;
            while j < n && ch[j].is_ascii_digit() {
                j += 1;
            }
            let w: String = ch[i..j].iter().collect();
            add(&mut res, &num::digits_words(&w));
            i = j;
            continue;
        }
        match c {
            '.' => add(&mut res, "डॉट"),
            '/' => add(&mut res, "स्लैश"),
            '@' => add(&mut res, "ऐट"),
            '-' => add(&mut res, "डैश"),
            '_' => add(&mut res, "अंडरस्कोर"),
            ':' => add(&mut res, "कोलन"),
            '?' => add(&mut res, "क्वेश्चन मार्क"),
            '=' => add(&mut res, "बराबर"),
            '&' => add(&mut res, "एंपरसैंड"),
            '#' => add(&mut res, "हैश"),
            '%' => add(&mut res, "प्रतिशत"),
            _ => {}
        }
        i += 1;
    }
    canon(&res)
}

/// `31/12/2026`, `31-12-26`, `31.12.2026`.
fn date_of(core: &str) -> Option<String> {
    for sep in ['/', '-', '.'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() == 3 && parts.iter().all(|p| num::is_digit_str(p) && p.len() <= 4) && parts[0].len() <= 2 && parts[1].len() <= 2 && parts[2].len() != 3 && parts[2].len() >= 2 {
            let d: u64 = parts[0].parse().ok()?;
            let m: u64 = parts[1].parse().ok()?;
            let y: u64 = parts[2].parse().ok()?;
            return num::date_words(d, m, y, parts[2].len());
        }
    }
    None
}

/// `10:30`, `10:30:15`, `10:30pm`: (hour, minute, second, Some(true) for pm, Some(false) for am).
fn parse_time(lower: &str) -> Option<(u64, u64, Option<u64>, Option<bool>)> {
    let mut body = lower;
    let mut mark: Option<bool> = None;
    if let Some(r) = body.strip_suffix("pm") {
        body = r;
        mark = Some(true);
    } else if let Some(r) = body.strip_suffix("am") {
        body = r;
        mark = Some(false);
    }
    let parts: Vec<&str> = body.split(':').collect();
    if parts.len() == 1 && mark.is_some() && num::is_digit_str(parts[0]) && parts[0].len() <= 2 {
        // 10pm, 7am
        let h: u64 = parts[0].parse().ok()?;
        return Some((h, 0, None, mark));
    }
    if parts.len() < 2 || parts.len() > 3 {
        return None;
    }
    if !(num::is_digit_str(parts[0]) && parts[0].len() <= 2 && num::is_digit_str(parts[1]) && parts[1].len() == 2) {
        return None;
    }
    let h: u64 = parts[0].parse().ok()?;
    let m: u64 = parts[1].parse().ok()?;
    let s = if parts.len() == 3 {
        if !(num::is_digit_str(parts[2]) && parts[2].len() == 2) {
            return None;
        }
        Some(parts[2].parse().ok()?)
    } else {
        None
    };
    Some((h, m, s, mark))
}

/// A phone number or a long digit string: read digit by digit.
fn phone_of(core: &str) -> Option<String> {
    let (plus, rest) = match core.strip_prefix('+') {
        Some(r) => (true, r),
        None => (false, core),
    };
    if rest.is_empty() || !rest.chars().all(|c| c.is_ascii_digit() || c == '-') {
        return None;
    }
    let groups: Vec<&str> = rest.split('-').collect();
    if !groups.iter().all(|g| num::is_digit_str(g)) {
        return None;
    }
    let digits: String = rest.chars().filter(|c| c.is_ascii_digit()).collect();
    if plus && digits.len() >= 2 {
        return Some(format!("प्लस {}", num::digits_words(&digits)));
    }
    if !plus && groups.len() == 1 && (digits.len() >= 10 || (digits.len() >= 2 && digits.starts_with('0'))) {
        return Some(num::digits_words(&digits));
    }
    if !plus && groups.len() >= 2 && digits.len() >= 7 && groups.iter().all(|g| g.len() >= 2) {
        return Some(num::digits_words(&digits));
    }
    None
}

/// `10-20`, `1.5-2.5`: a range of two numbers.
fn range_of(core: &str) -> Option<String> {
    let (a, b) = core.split_once('-')?;
    if a.is_empty() || b.is_empty() || !a.starts_with(|c: char| c.is_ascii_digit()) || !b.starts_with(|c: char| c.is_ascii_digit()) {
        return None;
    }
    let wa = num::number_words(a)?;
    let wb = num::number_words(b)?;
    Some(format!("{} से {}", wa, wb))
}

/// One token (its core, without the marks around it) as words. `next` is the core of the next token; the
/// second value is how many following tokens were used (0 or 1).
fn handle(core: &str, next: Option<&str>) -> (String, usize) {
    if core.is_empty() {
        return (String::new(), 0);
    }
    let lower = core.to_lowercase();
    let ch: Vec<char> = core.chars().collect();
    if lower.contains("://") || lower.starts_with("www.") {
        return (read_url(&lower), 0);
    }
    if let Some(at) = ch.iter().position(|&c| c == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            return (read_url(&lower), 0);
        }
    }
    if let Some(w) = date_of(core) {
        return (w, 0);
    }
    if let Some((h, m, s, mark)) = parse_time(&lower) {
        let mut pm = mark;
        let mut used = 0;
        if pm.is_none() {
            if let Some(nx) = next {
                let k: String = nx.to_lowercase().chars().filter(|c| *c != '.').collect();
                if k == "am" {
                    pm = Some(false);
                    used = 1;
                } else if k == "pm" {
                    pm = Some(true);
                    used = 1;
                }
            }
        }
        if let Some(tw) = num::time_words(h, m, s) {
            let w = match pm {
                Some(p) if (1..=12).contains(&h) => format!("{} {}", num::daypart(h, p), tw),
                _ => tw,
            };
            return (w, used);
        }
    }
    if let Some(w) = phone_of(core) {
        return (w, 0);
    }
    if let Some(w) = range_of(core) {
        return (w, 0);
    }
    // money written with a word before the amount: Rs 500, रु 500
    let cur_word = match lower.as_str() {
        "rs" | "inr" => Some(Cur::Rupee),
        "usd" => Some(Cur::Dollar),
        "eur" => Some(Cur::Euro),
        "gbp" => Some(Cur::Pound),
        _ => {
            if canon(core) == canon("रु") || canon(core) == canon("रू") {
                Some(Cur::Rupee)
            } else {
                None
            }
        }
    };
    if let (Some(c), Some(nx)) = (cur_word, next) {
        if nx.starts_with(|x: char| x.is_ascii_digit()) {
            if let Some(w) = num::money_words(c, nx) {
                return (w, 1);
            }
        }
    }
    if lower == "no" {
        if let Some(nx) = next {
            if nx.starts_with(|x: char| x.is_ascii_digit()) {
                return ("नंबर".to_string(), 0);
            }
        }
    }
    // a number and the unit in the next token
    if ch[0].is_ascii_digit() && core.chars().all(|c| c.is_ascii_digit() || c == ',' || c == '.') {
        if let (Some(nx), Some(w)) = (next, num::number_words(core)) {
            if let Some(u) = unit_of(&nx.to_lowercase()) {
                return (format!("{} {}", w, u), 1);
            }
        }
    }
    if let Some(full) = abbr_of(core) {
        return (full.to_string(), 0);
    }
    (general(&ch), 0)
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = tokens(chars);
    let mut out = String::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == "\n" {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            i += 1;
            continue;
        }
        let (core, _) = split_token(&toks[i]);
        let next_core = toks.get(i + 1).filter(|t| t.as_str() != "\n").map(|t| split_token(t).0);
        let (words, used) = handle(&core, next_core.as_deref());
        let (_, mut trail) = split_token(&toks[i + used]);
        // the dot of an abbreviation is not a sentence end ("etc." keeps it)
        let lc = core.to_lowercase();
        if used == 0 && (abbr_of(&core).is_some() || (lc == "no" && words == "नंबर")) && lc != "etc" && trail.starts_with('.') {
            trail.remove(0);
        }
        if toks[i + used] == "\u{2014}" || (words.is_empty() && trail.contains('\u{2014}')) {
            if !out.is_empty() && !out.ends_with('\n') {
                out.push(' ');
            }
            if !out.is_empty() {
                out.push('\u{2014}');
            }
            i += 1 + used;
            continue;
        }
        add_piece(&mut out, &words);
        for c in trail.chars() {
            if !words.is_empty() || !out.is_empty() {
                punct(&mut out, c);
            }
        }
        i += 1 + used;
    }
    canon(out.trim())
}

fn add_piece(out: &mut String, words: &str) {
    if words.is_empty() {
        return;
    }
    if !out.is_empty() && !out.ends_with(' ') && !out.ends_with('\n') {
        out.push(' ');
    }
    out.push_str(words);
}
