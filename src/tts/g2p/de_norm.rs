//! Text normalisation for German: NFC composition of the umlauts (no crate), folding of foreign accents,
//! quotes and brackets, dashes, numbers, ordinals, years, percentages, money, times, dates, phone numbers,
//! units, abbreviations, acronyms, URLs and e-mail addresses written as words.
//!
//! The output uses only: lowercase letters (a-z and ä ö ü ß), spaces, the pause marks `, ; : . ? !`, the
//! dash `\u{2014}` and `\n` for a paragraph break. Everything else is dropped (documented: letters of
//! other scripts and emoji are not read). Hyphens inside a word split it into words.
//!
//! Decisions (hand-written, need a native speaker's read):
//! - the comma is the decimal mark and the point the thousands mark (`1.234,5`); a number with a point
//!   and no comma is read as thousands when the groups have three digits, else as a decimal (`3.5`);
//! - a number followed by a point is an ordinal only when a month or a word of a short list follows
//!   (`3. Mai`, `3. Platz`) or when a preposition/article before it asks for one (`am 3. Mai`, `der 3. Platz`);
//!   the ending is `-en` after a preposition of the dative and `-e` otherwise (`am dritten`, `der dritte`);
//! - years 1100-1999 after a month, `Jahr`, `im`, `seit`, `bis` ... are read in hundreds
//!   (`neunzehnhundertneunundneunzig`); other numbers are cardinals;
//! - `1` is `eins` alone, `ein` before a masculine or neuter word and `eine` before a word that looks
//!   feminine (ends in -e, -ung, -heit, -keit, -schaft, -tät, -ion, -ei, -ik, -ur);
//! - a unit is read only right after a number (`5 m` is `fünf meter`, a lone `m` stays `m`);
//! - a post code is read as a cardinal (not digit by digit);
//! - words written in capitals (2 letters or more) are spelled by the letter names when they have no
//!   vowel or are in a short list (USA, EU, ADAC), else read as words (NATO, NEIN).

use super::de_numbers as num;
use super::de_rules::letter_word;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Word(String),
    Acr(String),
    Num(String),
    Phone(String),
    Url(String),
    Sym(char),
    Punct(char),
    Newline,
    Space,
}

#[derive(Clone, Debug, PartialEq)]
enum Out {
    W(String),
    P(char),
}

const MONTHS: [&str; 12] = ["januar", "februar", "märz", "april", "mai", "juni", "juli", "august", "september", "oktober", "november", "dezember"];

/// (abbreviation, singular, plural, gender) read right after a number.
const UNITS: &[(&str, &str, &str, char)] = &[
    ("km", "kilometer", "kilometer", 'm'),
    ("m", "meter", "meter", 'm'),
    ("dm", "dezimeter", "dezimeter", 'm'),
    ("cm", "zentimeter", "zentimeter", 'm'),
    ("mm", "millimeter", "millimeter", 'm'),
    ("kg", "kilogramm", "kilogramm", 'n'),
    ("g", "gramm", "gramm", 'n'),
    ("mg", "milligramm", "milligramm", 'n'),
    ("t", "tonne", "tonnen", 'f'),
    ("l", "liter", "liter", 'm'),
    ("ml", "milliliter", "milliliter", 'm'),
    ("cl", "zentiliter", "zentiliter", 'm'),
    ("h", "stunde", "stunden", 'f'),
    ("std", "stunde", "stunden", 'f'),
    ("min", "minute", "minuten", 'f'),
    ("s", "sekunde", "sekunden", 'f'),
    ("sek", "sekunde", "sekunden", 'f'),
    ("gb", "gigabyte", "gigabyte", 'n'),
    ("mb", "megabyte", "megabyte", 'n'),
    ("kb", "kilobyte", "kilobyte", 'n'),
    ("tb", "terabyte", "terabyte", 'n'),
    ("hz", "hertz", "hertz", 'n'),
    ("khz", "kilohertz", "kilohertz", 'n'),
    ("mhz", "megahertz", "megahertz", 'n'),
    ("ghz", "gigahertz", "gigahertz", 'n'),
    ("w", "watt", "watt", 'n'),
    ("kw", "kilowatt", "kilowatt", 'n'),
    ("v", "volt", "volt", 'n'),
    ("ha", "hektar", "hektar", 'n'),
    ("cent", "cent", "cent", 'm'),
    ("eur", "euro", "euro", 'm'),
    ("euro", "euro", "euro", 'm'),
    ("usd", "dollar", "dollar", 'm'),
    ("dollar", "dollar", "dollar", 'm'),
    ("gbp", "pfund", "pfund", 'n'),
    ("chf", "franken", "franken", 'm'),
];

/// Abbreviations (lowercase, with their points, no spaces) and what they are read as.
const ABBR: &[(&str, &str)] = &[
    ("hr.", "herr"),
    ("fr.", "frau"),
    ("dr.", "doktor"),
    ("prof.", "professor"),
    ("str.", "straße"),
    ("nr.", "nummer"),
    ("tel.", "telefon"),
    ("ca.", "zirka"),
    ("max.", "maximal"),
    ("bzw.", "beziehungsweise"),
    ("usw.", "und so weiter"),
    ("etc.", "et cetera"),
    ("ggf.", "gegebenenfalls"),
    ("evtl.", "eventuell"),
    ("inkl.", "inklusive"),
    ("vgl.", "vergleiche"),
    ("sog.", "sogenannte"),
    ("mio.", "millionen"),
    ("mrd.", "milliarden"),
    ("jh.", "jahrhundert"),
    ("st.", "sankt"),
    ("bspw.", "beispielsweise"),
    ("bzgl.", "bezüglich"),
    ("abb.", "abbildung"),
    ("kap.", "kapitel"),
    ("abs.", "absatz"),
    ("bd.", "band"),
    ("ggü.", "gegenüber"),
    ("zzgl.", "zuzüglich"),
    ("einschl.", "einschließlich"),
    ("geb.", "geboren"),
    ("verh.", "verheiratet"),
    ("mwst.", "mehrwertsteuer"),
    ("ust.", "umsatzsteuer"),
    ("tsd.", "tausend"),
    ("pkt.", "punkt"),
    ("ges.", "gesamt"),
    ("lfd.", "laufende"),
    ("dipl.", "diplom"),
    ("ing.", "ingenieur"),
    ("z.b.", "zum beispiel"),
    ("d.h.", "das heißt"),
    ("u.a.", "unter anderem"),
    ("u.s.w.", "und so weiter"),
    ("i.d.r.", "in der regel"),
    ("z.t.", "zum teil"),
    ("z.zt.", "zur zeit"),
    ("v.chr.", "vor christus"),
    ("n.chr.", "nach christus"),
    ("i.a.", "im auftrag"),
    ("u.u.", "unter umständen"),
    ("o.ä.", "oder ähnliches"),
    ("s.o.", "siehe oben"),
    ("s.u.", "siehe unten"),
    ("e.v.", "eingetragener verein"),
    ("m.e.", "meines erachtens"),
    ("u.v.m.", "und vieles mehr"),
    ("z.hd.", "zu händen"),
    ("u.ä.", "und ähnliches"),
    ("o.g.", "oben genannte"),
    ("i.v.", "in vertretung"),
    ("p.a.", "pro jahr"),
    ("i.h.v.", "in höhe von"),
];

/// Abbreviations that usually end a sentence: the point is kept when the text ends after them.
const KEEP_DOT: &[&str] = &["usw.", "etc.", "u.s.w.", "u.v.m.", "u.a.", "z.b."];

/// Capital words read as words, not spelled.
const ACR_WORD: &[&str] = &["nato", "uno", "aids", "ufo", "fifa", "unesco", "opec", "laser", "radar", "sars", "covid", "ikea", "audi", "lego", "nasa", "wlan", "dax", "tüv", "asta", "pin", "ok", "ski", "oma", "opa"];

/// Capital words spelled although they have a vowel.
const ACR_SPELL: &[&str] = &[
    "usa", "eu", "tv", "dvd", "cd", "pc", "adac", "ard", "zdf", "bmw", "vw", "pkw", "lkw", "gps", "sms", "pdf", "usb", "hiv", "ceo", "fbi", "cia", "bbc", "cdu",
    "spd", "fdp", "afd", "csu", "dfb", "dhl", "ibm", "sap", "abc", "dna", "dns", "sos", "rtl", "ndr", "wdr", "mdr", "orf", "svp", "nsa", "ddr", "brd", "ag", "kg",
    "ev", "gbr", "id", "ui", "ko", "ps", "ec", "uv", "ph", "it", "ki", "ar", "vr",
];

const TLDS: &[&str] = &["de", "com", "org", "net", "eu", "at", "ch", "info", "io", "invalid", "test", "edu", "gov", "co", "uk", "fr", "it", "es", "nl", "ru", "us", "app", "dev"];

/// Words after which a `1` is read `eins` (a function word, not a noun).
const FUNC: &[&str] = &[
    "und", "oder", "bis", "zu", "von", "mit", "als", "aber", "sowie", "mal", "plus", "minus", "gleich", "durch", "geteilt", "komma", "ist", "sind", "war", "waren", "wird", "hat",
    "haben", "kann", "soll", "will", "dann", "wie", "dass", "ob", "wenn", "auch", "noch", "nur", "schon", "so", "ja", "nein", "da", "hier", "dort", "bei", "nach", "vor", "für",
    "in", "im", "am", "um", "an", "auf", "aus", "den", "dem", "der", "die", "das", "des", "zum", "zur", "vom", "beim", "ins",
];

/// Masculine and neuter words that end in -e (so `1` before them is `ein`).
const MASC_E: &[&str] = &["name", "käse", "junge", "kollege", "friede", "glaube", "buchstabe", "gedanke", "wille", "hase", "bote", "affe", "löwe", "neffe", "rabe", "riese", "knabe", "erbe", "kunde", "experte", "ende", "auge", "ohr", "ei", "herze", "haare"];

/// Prepositions and articles after which an ordinal has the ending `-en` (dative, accusative masculine).
const EN_PREPS: &[&str] = &[
    "am", "im", "vom", "zum", "zur", "beim", "dem", "den", "des", "einem", "einen", "mit", "nach", "bei", "von", "zu", "auf", "in", "an", "um", "bis", "seit", "ab", "vor", "für",
    "gegen", "durch", "über", "unter", "zwischen", "ins", "ans", "aufs", "jeden", "jedem", "diesem", "diesen", "seinem", "ihrem", "unserem", "bereits", "erst",
];

/// Articles after which an ordinal has the ending `-e` (nominative).
const E_PREPS: &[&str] = &["der", "die", "das", "ein", "eine", "jede", "diese", "dieser", "unsere", "ist", "war", "wird"];

/// Words after `3.` that make it an ordinal.
const ORD_NOUNS: &[&str] = &[
    "platz", "mal", "stock", "stockwerk", "klasse", "jahrhundert", "jahrtausend", "geburtstag", "auflage", "kapitel", "semester", "liga", "weltkrieg", "advent", "etage", "rang",
    "wahl", "versuch", "runde", "tag", "woche", "quartal", "gang", "satz", "spieltag", "lauf", "staffel", "folge",
];

/// Words before a four-digit number that make it a year.
const YEAR_PREV: &[&str] = &["jahr", "jahre", "jahres", "im", "seit", "bis", "ab", "anno", "ende", "anfang", "mitte", "vor", "nach", "zwischen", "von", "um", "in", "des", "dem"];

/// Prepositions before a date.
const DATE_PREPS: &[&str] = &["am", "vom", "bis", "ab", "seit", "zum", "dem", "den", "der", "des", "von", "zwischen", "für", "nach", "vor"];

// ---------------------------------------------------------------------------------------------
// characters
// ---------------------------------------------------------------------------------------------

/// The lowercase German letter of a letter (foreign accents folded to the base letter), or `None`.
pub(crate) fn fold(c: char) -> Option<char> {
    Some(match c {
        'a'..='z' => c,
        'A'..='Z' => c.to_ascii_lowercase(),
        'ä' | 'Ä' | 'æ' | 'Æ' => 'ä',
        'ö' | 'Ö' | 'ø' | 'Ø' | 'œ' | 'Œ' => 'ö',
        'ü' | 'Ü' => 'ü',
        'ß' | '\u{1E9E}' => 'ß',
        'é' | 'è' | 'ê' | 'ë' | 'É' | 'È' | 'Ê' | 'Ë' => 'e',
        'á' | 'à' | 'â' | 'å' | 'ã' | 'Á' | 'À' | 'Â' | 'Å' | 'Ã' => 'a',
        'í' | 'ì' | 'î' | 'ï' | 'Í' | 'Ì' | 'Î' | 'Ï' => 'i',
        'ó' | 'ò' | 'ô' | 'õ' | 'Ó' | 'Ò' | 'Ô' | 'Õ' => 'o',
        'ú' | 'ù' | 'û' | 'Ú' | 'Ù' | 'Û' => 'u',
        'ç' | 'Ç' => 's',
        'ñ' | 'Ñ' => 'n',
        'ý' | 'ÿ' | 'Ý' => 'y',
        _ => return None,
    })
}

/// The letters the output of `normalize` is made of.
pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, 'ä' | 'ö' | 'ü' | 'ß')
}

fn is_space(c: char) -> bool {
    matches!(c, ' ' | '\t' | '\r' | '\u{a0}' | '\u{200b}' | '\u{202f}' | '\u{2009}' | '\u{feff}')
}

fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('a', '\u{308}') => 'ä',
        ('o', '\u{308}') => 'ö',
        ('u', '\u{308}') => 'ü',
        ('A', '\u{308}') => 'Ä',
        ('O', '\u{308}') => 'Ö',
        ('U', '\u{308}') => 'Ü',
        _ => return None,
    })
}

fn push_composed(out: &mut Vec<char>, c: char) {
    if ('\u{300}'..='\u{36f}').contains(&c) {
        if let Some(&b) = out.last() {
            if let Some(x) = compose(b, c) {
                let l = out.len();
                out[l - 1] = x;
            }
        }
        return;
    }
    out.push(c);
}

/// Compose the umlauts; refuses a text above `MAX_TEXT_CHARS` characters. The case is kept (the
/// tokenizer needs it to find the acronyms).
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        push_composed(&mut out, c);
    }
    Ok(out)
}

// ---------------------------------------------------------------------------------------------
// tokenizer
// ---------------------------------------------------------------------------------------------

/// The length of the URL or e-mail address at the start of `chunk` (a run without spaces), if it is one.
fn url_core_len(chunk: &[char]) -> Option<usize> {
    let mut end = chunk.len();
    while end > 0 && matches!(chunk[end - 1], '.' | ',' | ';' | ':' | '!' | '?' | ')' | '"' | '\'' | '\u{201c}' | '\u{201d}' | '»' | '«') {
        end -= 1;
    }
    if end < 4 {
        return None;
    }
    let raw: String = chunk[..end].iter().collect();
    if !raw.is_ascii() {
        return None;
    }
    if !raw.chars().next().map_or(false, |c| c.is_ascii_alphanumeric()) {
        return None;
    }
    if !raw.chars().all(|c| c.is_ascii_alphanumeric() || ".-_/:?=&#%@+~".contains(c)) {
        return None;
    }
    let s = raw.to_ascii_lowercase();
    if s.contains("://") {
        return Some(end);
    }
    if s.starts_with("www.") && s.len() > 6 {
        return Some(end);
    }
    if let Some(at) = s.find('@') {
        let domain = &s[at + 1..];
        if at > 0 && domain.contains('.') && !domain.starts_with('.') && !domain.ends_with('.') {
            return Some(end);
        }
        return None;
    }
    if let Some(dot) = s.rfind('.') {
        let last = &s[dot + 1..];
        let first_label_ok = s.find('.').map_or(false, |d| d > 0) && s.chars().next().map_or(false, |c| c.is_ascii_alphabetic());
        if first_label_ok && TLDS.contains(&last) {
            return Some(end);
        }
    }
    None
}

/// A phone number: starts with `+` or `0`, digits with single separators (space, hyphen, slash), at least
/// seven digits. Returns the token and the index after it.
fn try_phone(t: &[char], i: usize) -> Option<(Tok, usize)> {
    let n = t.len();
    let mut j = i;
    if j < n && t[j] == '+' {
        j += 1;
    }
    if j >= n || !t[j].is_ascii_digit() {
        return None;
    }
    if t[i] != '+' && t[i] != '0' {
        return None;
    }
    let mut digits = 0usize;
    while j < n {
        let c = t[j];
        if c.is_ascii_digit() {
            digits += 1;
            j += 1;
        } else if matches!(c, ' ' | '-' | '/') && j + 1 < n && t[j + 1].is_ascii_digit() && digits > 0 {
            j += 1;
        } else {
            break;
        }
        if j - i > 40 {
            break;
        }
    }
    if digits >= 7 {
        Some((Tok::Phone(t[i..j].iter().collect()), j))
    } else {
        None
    }
}

fn is_num_sep(c: char) -> bool {
    matches!(c, '.' | ',' | ':' | '/' | '-' | '\u{2013}')
}

fn push_punct(toks: &mut Vec<Tok>, c: char) {
    let mut k = toks.len();
    while k > 0 && toks[k - 1] == Tok::Space {
        k -= 1;
    }
    if k > 0 && toks[k - 1] == Tok::Punct(c) {
        return;
    }
    toks.push(Tok::Punct(c));
}

fn tokenize(t: &[char]) -> Vec<Tok> {
    let n = t.len();
    let mut toks: Vec<Tok> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = t[i];
        if c == '\n' {
            if !matches!(toks.last(), Some(Tok::Newline)) {
                toks.push(Tok::Newline);
            }
            i += 1;
            continue;
        }
        if is_space(c) {
            if !matches!(toks.last(), Some(Tok::Space)) {
                toks.push(Tok::Space);
            }
            i += 1;
            continue;
        }
        if c.is_ascii_alphanumeric() {
            let mut e = i;
            while e < n && e < i + 300 && !is_space(t[e]) && t[e] != '\n' {
                e += 1;
            }
            if let Some(len) = url_core_len(&t[i..e]) {
                toks.push(Tok::Url(t[i..i + len].iter().collect()));
                i += len;
                continue;
            }
        }
        if c.is_ascii_digit() {
            if let Some((tok, e)) = try_phone(t, i) {
                toks.push(tok);
                i = e;
                continue;
            }
            let mut j = i;
            while j < n && t[j].is_ascii_digit() {
                j += 1;
            }
            while j + 1 < n && is_num_sep(t[j]) && t[j + 1].is_ascii_digit() {
                j += 1;
                while j < n && t[j].is_ascii_digit() {
                    j += 1;
                }
            }
            toks.push(Tok::Num(t[i..j].iter().collect()));
            i = j;
            continue;
        }
        if fold(c).is_some() {
            // a word: letters, hyphens between letters become word breaks, 's at the end is `es`
            let mut parts: Vec<(String, bool)> = Vec::new();
            let mut cur = String::new();
            let mut cur_upper = true;
            let mut j = i;
            while j < n {
                let ch = t[j];
                if let Some(f) = fold(ch) {
                    cur.push(f);
                    if !ch.is_uppercase() {
                        cur_upper = false;
                    }
                    j += 1;
                    continue;
                }
                if matches!(ch, '-' | '\u{2010}' | '\u{2011}') && j > i && j + 1 < n && fold(t[j + 1]).is_some() && !cur.is_empty() {
                    parts.push((std::mem::take(&mut cur), cur_upper));
                    cur_upper = true;
                    j += 1;
                    continue;
                }
                if matches!(ch, '\'' | '\u{2019}') && j > i && j + 1 < n && fold(t[j + 1]).is_some() && !cur.is_empty() {
                    let nx = t[j + 1];
                    if (nx == 's' || nx == 'S') && (j + 2 >= n || fold(t[j + 2]).is_none()) {
                        parts.push((std::mem::take(&mut cur), cur_upper));
                        parts.push(("es".to_string(), false));
                        j += 2;
                        break;
                    }
                    j += 1;
                    continue;
                }
                break;
            }
            if !cur.is_empty() {
                parts.push((cur, cur_upper));
            }
            if parts.len() == 2 && parts[0].0 == "e" && parts[1].0 == "mail" {
                toks.push(Tok::Word("email".to_string()));
            } else {
                for (k, (w, up)) in parts.into_iter().enumerate() {
                    if k > 0 {
                        toks.push(Tok::Space);
                    }
                    if up && w.chars().count() >= 2 {
                        toks.push(Tok::Acr(w));
                    } else {
                        toks.push(Tok::Word(w));
                    }
                }
            }
            i = j.max(i + 1);
            continue;
        }
        match c {
            ',' | ';' | ':' | '?' | '!' => {
                push_punct(&mut toks, c);
                i += 1;
            }
            '.' => {
                let mut j = i;
                while j < n && t[j] == '.' {
                    j += 1;
                }
                toks.push(Tok::Punct('.'));
                i = j;
            }
            '\u{2026}' => {
                toks.push(Tok::Punct('.'));
                i += 1;
            }
            '(' | ')' | '[' | ']' | '{' | '}' => {
                push_punct(&mut toks, ',');
                i += 1;
            }
            '\u{2013}' | '\u{2014}' => {
                toks.push(Tok::Punct('\u{2014}'));
                i += 1;
            }
            '-' | '\u{2212}' => {
                let prev = if i > 0 { t[i - 1] } else { ' ' };
                let next = if i + 1 < n { t[i + 1] } else { ' ' };
                if next.is_ascii_digit() && (i == 0 || is_space(prev) || matches!(prev, '(' | '=' | ':' | '[')) {
                    toks.push(Tok::Sym('-'));
                } else if (i == 0 || is_space(prev)) && (i + 1 >= n || is_space(next)) {
                    toks.push(Tok::Punct('\u{2014}'));
                } else {
                    toks.push(Tok::Space);
                }
                i += 1;
            }
            '+' => {
                let prev = if i > 0 { t[i - 1] } else { ' ' };
                if i + 1 < n && t[i + 1].is_ascii_digit() && (i == 0 || is_space(prev) || prev == '(') {
                    if let Some((tok, e)) = try_phone(t, i) {
                        toks.push(tok);
                        i = e;
                        continue;
                    }
                }
                toks.push(Tok::Sym('+'));
                i += 1;
            }
            '%' | '&' | '@' | '#' | '=' | '*' | '/' | '\\' | '_' | '\u{b0}' | '\u{a7}' | '\u{b1}' | '<' | '>' | '\u{d7}' | '\u{f7}' | '~' | '$' | '\u{20ac}' | '\u{a3}' | '\u{b2}' | '\u{b3}' => {
                toks.push(Tok::Sym(c));
                i += 1;
            }
            _ => {
                if !matches!(toks.last(), Some(Tok::Space)) {
                    toks.push(Tok::Space);
                }
                i += 1;
            }
        }
    }
    toks
}

// ---------------------------------------------------------------------------------------------
// renderer
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum Cur {
    Euro,
    Dollar,
    Pound,
    Franc,
}

fn unit_info(w: &str) -> Option<&'static (&'static str, &'static str, &'static str, char)> {
    UNITS.iter().find(|u| u.0 == w)
}

fn is_fem(w: &str) -> bool {
    if MASC_E.contains(&w) {
        return false;
    }
    w.ends_with('e') || w.ends_with("ung") || w.ends_with("heit") || w.ends_with("keit") || w.ends_with("schaft") || w.ends_with("tät") || w.ends_with("ion") || w.ends_with("ik") || w.ends_with("ur")
}

fn all_digits(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

fn is_thousands(raw: &str) -> bool {
    let parts: Vec<&str> = raw.split('.').collect();
    if parts.len() < 2 {
        return false;
    }
    if !all_digits(parts[0]) || parts[0].len() > 3 || (parts[0].len() > 1 && parts[0].starts_with('0')) || parts[0] == "0" {
        return false;
    }
    parts[1..].iter().all(|p| p.len() == 3 && all_digits(p))
}

fn int_words(d: &str, one: &str) -> String {
    if d.is_empty() {
        return String::new();
    }
    if (d.len() > 1 && d.starts_with('0')) || d.len() > 17 {
        return num::digit_words(d);
    }
    match d.parse::<u128>() {
        Ok(v) => {
            let s = num::cardinal(v, one);
            if s.is_empty() {
                num::digit_words(d)
            } else {
                s
            }
        }
        Err(_) => num::digit_words(d),
    }
}

/// (integer digits, fraction digits) of an amount written `1.234,56`, `5,50`, `5.50`, `1.234`, `5`.
fn split_amount(raw: &str) -> Option<(String, Option<String>)> {
    if !raw.chars().all(|c| c.is_ascii_digit() || c == '.' || c == ',') || !raw.chars().next().map_or(false, |c| c.is_ascii_digit()) {
        return None;
    }
    let commas = raw.matches(',').count();
    let dots = raw.matches('.').count();
    if commas == 1 {
        let (l, r) = raw.split_once(',')?;
        if !all_digits(r) {
            return None;
        }
        if dots > 0 && !is_thousands(l) {
            return None;
        }
        if dots == 0 && !all_digits(l) {
            return None;
        }
        return Some((l.replace('.', ""), Some(r.to_string())));
    }
    if commas > 1 {
        return None;
    }
    if dots == 0 {
        return Some((raw.to_string(), None));
    }
    if is_thousands(raw) {
        return Some((raw.replace('.', ""), None));
    }
    if dots == 1 {
        let (l, r) = raw.split_once('.')?;
        if all_digits(l) && all_digits(r) {
            return Some((l.to_string(), Some(r.to_string())));
        }
    }
    None
}

fn parse_u32(s: &str) -> Option<u32> {
    if s.len() > 9 || !all_digits(s) {
        return None;
    }
    s.parse::<u32>().ok()
}

fn valid_date(d: u32, m: u32) -> bool {
    (1..=31).contains(&d) && (1..=12).contains(&m)
}

fn year_from(y: &str) -> Option<u32> {
    let v = parse_u32(y)?;
    if y.len() == 4 {
        Some(v)
    } else if y.len() == 2 {
        Some(if v <= 50 { 2000 + v } else { 1900 + v })
    } else {
        None
    }
}

struct R {
    toks: Vec<Tok>,
    i: usize,
    out: Vec<Out>,
    after_num: Option<bool>,
}

impl R {
    fn w(&mut self, s: &str) {
        if !s.is_empty() {
            self.out.push(Out::W(s.to_lowercase()));
        }
    }

    fn pause(&mut self, c: char) {
        if c == '\n' && matches!(self.out.last(), Some(Out::P('\n'))) {
            return;
        }
        self.out.push(Out::P(c));
    }

    fn prev_word(&self) -> String {
        match self.out.last() {
            Some(Out::W(w)) => w.rsplit(' ').next().unwrap_or("").to_string(),
            _ => String::new(),
        }
    }

    fn next_tok(&self, mut k: usize) -> Option<(usize, &Tok)> {
        while k < self.toks.len() {
            if self.toks[k] != Tok::Space {
                return Some((k, &self.toks[k]));
            }
            k += 1;
        }
        None
    }

    fn word_after(&self, k: usize) -> Option<String> {
        match self.next_tok(k) {
            Some((_, Tok::Word(w))) => Some(w.clone()),
            _ => None,
        }
    }

    /// `eins`, `ein` or `eine` for a 1 that stands before the token at `from`.
    fn one_form(&self, from: usize) -> &'static str {
        match self.next_tok(from) {
            Some((_, Tok::Word(w))) => {
                if let Some(u) = unit_info(w) {
                    return if u.3 == 'f' { "eine" } else { "ein" };
                }
                if FUNC.contains(&w.as_str()) {
                    "eins"
                } else if is_fem(w) {
                    "eine"
                } else {
                    "ein"
                }
            }
            Some((_, Tok::Sym(c))) => {
                if matches!(*c, '%' | '\u{20ac}' | '$' | '\u{a3}' | '\u{b0}') {
                    "ein"
                } else {
                    "eins"
                }
            }
            _ => "eins",
        }
    }

    fn currency_after(&self, from: usize) -> Option<(usize, Cur)> {
        match self.next_tok(from) {
            Some((k, Tok::Sym('\u{20ac}'))) => Some((k + 1, Cur::Euro)),
            Some((k, Tok::Sym('$'))) => Some((k + 1, Cur::Dollar)),
            Some((k, Tok::Sym('\u{a3}'))) => Some((k + 1, Cur::Pound)),
            Some((k, Tok::Word(w))) => match w.as_str() {
                "eur" | "euro" | "euros" => Some((k + 1, Cur::Euro)),
                "usd" | "dollar" | "dollars" => Some((k + 1, Cur::Dollar)),
                "gbp" => Some((k + 1, Cur::Pound)),
                "chf" => Some((k + 1, Cur::Franc)),
                _ => None,
            },
            _ => None,
        }
    }

    fn money(&mut self, int_d: &str, frac: Option<&str>, cur: Cur) {
        let (major, minor) = match cur {
            Cur::Euro => ("euro", "cent"),
            Cur::Dollar => ("dollar", "cent"),
            Cur::Pound => ("pfund", "pence"),
            Cur::Franc => ("franken", "rappen"),
        };
        let cents: u32 = match frac {
            Some(f) if !f.is_empty() => {
                let mut s: String = f.chars().take(2).collect();
                while s.len() < 2 {
                    s.push('0');
                }
                s.parse::<u32>().unwrap_or(0)
            }
            _ => 0,
        };
        let int_is_zero = int_d.chars().all(|c| c == '0');
        if int_is_zero && cents > 0 {
            let words = format!("{} {}", num::cardinal(cents as u128, "ein"), if cur == Cur::Pound && cents == 1 { "penny" } else { minor });
            self.w(&words);
            return;
        }
        let words = format!("{} {}", int_words(int_d, "ein"), major);
        self.w(&words);
        if cents > 0 {
            let c = num::cardinal(cents as u128, "ein");
            self.w(&c);
        }
    }

    fn date(&mut self, d: u32, m: u32, year: Option<u32>) {
        let prev = self.prev_word();
        let ending = if EN_PREPS.contains(&prev.as_str()) && !super::de_rules::plant_de(7) { "en" } else { "e" };
        let mut words = format!("{} {}", num::ordinal_word(d as u64, ending), MONTHS[(m - 1) as usize]);
        if let Some(y) = year {
            words.push(' ');
            words.push_str(&num::year_words(y));
        }
        self.w(&words);
    }

    fn year_context(&self, from: usize) -> bool {
        let prev = self.prev_word();
        let ok_prev = MONTHS.contains(&prev.as_str()) || YEAR_PREV.contains(&prev.as_str());
        if !ok_prev {
            return false;
        }
        match self.next_tok(from) {
            Some((_, Tok::Word(w))) => unit_info(w).is_none() && w != "prozent",
            Some((_, Tok::Sym(c))) => !matches!(*c, '%' | '\u{20ac}' | '$' | '\u{a3}' | '\u{b0}'),
            _ => true,
        }
    }

    fn num(&mut self, raw: &str) {
        self.after_num = None;
        if raw.contains(':') {
            self.num_colon(raw);
        } else if raw.contains('/') {
            self.num_slash(raw);
        } else if raw.contains('-') || raw.contains('\u{2013}') {
            self.num_dash(raw);
        } else if raw.contains('.') || raw.contains(',') {
            self.num_sep(raw);
        } else {
            self.num_int(raw);
        }
    }

    fn num_int(&mut self, d: &str) {
        let from = self.i;
        // 1990er, 20er
        if let Some(Tok::Word(w)) = self.toks.get(from) {
            if w == "er" && d.len() <= 4 && !d.starts_with('0') {
                if let Some(v) = parse_u32(d) {
                    let base = if (1100..=1999).contains(&v) { num::year_words(v) } else { num::cardinal(v as u128, "eins") };
                    self.w(&format!("{}er", base));
                    self.i = from + 1;
                    return;
                }
            }
        }
        // ordinal: 3. Mai, der 3. Platz
        if matches!(self.toks.get(from), Some(Tok::Punct('.'))) && d.len() <= 6 && !(d.len() > 1 && d.starts_with('0')) {
            if let Some(v) = parse_u32(d) {
                if v >= 1 {
                    let prev = self.prev_word();
                    let nxt = self.word_after(from + 1);
                    let ord_next = nxt.as_ref().map_or(false, |w| MONTHS.contains(&w.as_str()) || ORD_NOUNS.contains(&w.as_str()));
                    let en = EN_PREPS.contains(&prev.as_str());
                    let e = E_PREPS.contains(&prev.as_str());
                    if ord_next || ((en || e) && nxt.is_some()) {
                        let ending = if en { "en" } else { "e" };
                        self.w(&num::ordinal_word(v as u64, ending));
                        self.i = from + 1;
                        return;
                    }
                }
            }
        }
        // money
        if let Some((after, cur)) = self.currency_after(from) {
            if d.len() <= 17 {
                self.money(d, None, cur);
                self.i = after;
                return;
            }
        }
        // a year
        if d.len() == 4 {
            if let Some(v) = parse_u32(d) {
                if (1100..=1999).contains(&v) && self.year_context(from) {
                    self.w(&num::year_words(v));
                    return;
                }
            }
        }
        let one = self.one_form(from);
        let words = int_words(d, one);
        self.w(&words);
        let is_one = d.parse::<u128>().map_or(false, |v| v == 1);
        self.after_num = Some(is_one);
    }

    /// Words of an amount that is not money: `3,5` is `drei Komma fünf`.
    fn amount_words(&self, int_d: &str, frac: Option<&str>, one: &str) -> String {
        let mut s = int_words(int_d, one);
        if let Some(f) = frac {
            s.push_str(" komma ");
            s.push_str(&num::digit_words(f));
        }
        s
    }

    fn num_sep(&mut self, raw: &str) {
        let from = self.i;
        let commas = raw.matches(',').count();
        let dots = raw.matches('.').count();
        let dparts: Vec<&str> = raw.split('.').collect();
        if commas == 0 && dots == 2 && dparts.iter().all(|p| all_digits(p)) {
            if let (Some(d), Some(m), Some(y)) = (parse_u32(dparts[0]), parse_u32(dparts[1]), year_from(dparts[2])) {
                if dparts[0].len() <= 2 && dparts[1].len() <= 2 && valid_date(d, m) {
                    self.date(d, m, Some(y));
                    return;
                }
            }
        }
        if commas == 0 && dots == 1 && dparts.iter().all(|p| all_digits(p)) {
            let (a, b) = (dparts[0], dparts[1]);
            // 10.30 Uhr
            if a.len() <= 2 && b.len() == 2 {
                if let (Some(h), Some(mi)) = (parse_u32(a), parse_u32(b)) {
                    if h <= 24 && mi < 60 && matches!(self.next_tok(from), Some((_, Tok::Word(w))) if w == "uhr") {
                        self.time(h, mi, None);
                        return;
                    }
                }
            }
            // 24.12. : a date without a year
            if matches!(self.toks.get(from), Some(Tok::Punct('.'))) && a.len() <= 2 && b.len() <= 2 {
                if let (Some(d), Some(m)) = (parse_u32(a), parse_u32(b)) {
                    let prev = self.prev_word();
                    if valid_date(d, m) && (a.len() == 2 || b.len() == 2 || DATE_PREPS.contains(&prev.as_str())) {
                        self.date(d, m, None);
                        self.i = from + 1;
                        return;
                    }
                }
            }
        }
        if commas >= 2 && dots == 0 {
            let mut first = true;
            for p in raw.split(',') {
                if !first {
                    self.pause(',');
                }
                first = false;
                let w = int_words(p, "eins");
                self.w(&w);
            }
            self.after_num = Some(false);
            return;
        }
        match split_amount(raw) {
            Some((int_d, frac)) => {
                if let Some((after, cur)) = self.currency_after(from) {
                    if int_d.len() <= 17 {
                        self.money(&int_d, frac.as_deref(), cur);
                        self.i = after;
                        return;
                    }
                }
                let one = self.one_form(from);
                let words = self.amount_words(&int_d, frac.as_deref(), if frac.is_some() { "eins" } else { one });
                self.w(&words);
                let is_one = frac.is_none() && int_d.parse::<u128>().map_or(false, |v| v == 1);
                self.after_num = Some(is_one);
            }
            None => {
                // digit by digit, the separators are pauses of nothing
                let words = num::digit_words(raw);
                self.w(&words);
                self.after_num = Some(false);
            }
        }
    }

    fn time(&mut self, h: u32, m: u32, s: Option<u32>) {
        let mut words = format!("{} uhr", num::cardinal(h as u128, "ein"));
        if m > 0 {
            words.push(' ');
            words.push_str(&num::cardinal(m as u128, "eins"));
        }
        if let Some(sec) = s {
            if sec > 0 {
                words.push_str(" und ");
                words.push_str(&num::cardinal(sec as u128, "eine"));
                words.push_str(if sec == 1 { " sekunde" } else { " sekunden" });
            }
        }
        self.w(&words);
        // the word `Uhr` after the time is already read
        if let Some((k, Tok::Word(w))) = self.next_tok(self.i) {
            if w == "uhr" {
                self.i = k + 1;
            }
        }
    }

    fn num_colon(&mut self, raw: &str) {
        let parts: Vec<&str> = raw.split(':').collect();
        if !parts.iter().all(|p| all_digits(p)) {
            let words = num::digit_words(raw);
            self.w(&words);
            return;
        }
        if (parts.len() == 2 || parts.len() == 3) && parts[0].len() <= 2 && parts[1].len() == 2 {
            if let (Some(h), Some(m)) = (parse_u32(parts[0]), parse_u32(parts[1])) {
                let sec = if parts.len() == 3 && parts[2].len() == 2 { parse_u32(parts[2]) } else { None };
                if h <= 24 && m < 60 && (parts.len() == 2 || sec.map_or(false, |x| x < 60)) {
                    self.time(h, m, sec);
                    return;
                }
            }
        }
        // a score or a ratio: 3:2 is `drei zu zwei`
        let words: Vec<String> = parts.iter().map(|p| int_words(p, "eins")).collect();
        self.w(&words.join(" zu "));
        self.after_num = Some(false);
    }

    fn num_slash(&mut self, raw: &str) {
        let parts: Vec<&str> = raw.split('/').collect();
        if parts.len() == 3 && parts.iter().all(|p| all_digits(p)) {
            if let (Some(d), Some(m), Some(y)) = (parse_u32(parts[0]), parse_u32(parts[1]), year_from(parts[2])) {
                if parts[0].len() <= 2 && parts[1].len() <= 2 && valid_date(d, m) {
                    self.date(d, m, Some(y));
                    return;
                }
            }
        }
        if parts.len() == 2 && parts.iter().all(|p| all_digits(p) && p.len() <= 4) {
            if let (Some(a), Some(b)) = (parse_u32(parts[0]), parse_u32(parts[1])) {
                if a >= 1 && a < b && matches!(b, 2 | 3 | 4 | 5 | 6 | 8 | 10) {
                    if let Some(dw) = num::denominator_word(b as u64, false) {
                        let words = format!("{} {}", num::cardinal(a as u128, "ein"), dw);
                        self.w(&words);
                        self.after_num = Some(false);
                        return;
                    }
                }
            }
            let words = format!("{} durch {}", int_words(parts[0], "eins"), int_words(parts[1], "eins"));
            self.w(&words);
            self.after_num = Some(false);
            return;
        }
        let words: Vec<String> = parts.iter().map(|p| if all_digits(p) { int_words(p, "eins") } else { num::digit_words(p) }).collect();
        self.w(&words.join(" schrägstrich "));
        self.after_num = Some(false);
    }

    fn num_dash(&mut self, raw: &str) {
        let norm = raw.replace('\u{2013}', "-");
        let parts: Vec<&str> = norm.split('-').collect();
        if parts.len() == 3 && parts[0].len() == 4 && parts[1].len() == 2 && parts[2].len() == 2 && parts.iter().all(|p| all_digits(p)) {
            if let (Some(y), Some(m), Some(d)) = (parse_u32(parts[0]), parse_u32(parts[1]), parse_u32(parts[2])) {
                if valid_date(d, m) {
                    self.date(d, m, Some(y));
                    return;
                }
            }
        }
        let words: Vec<String> = parts
            .iter()
            .map(|p| match split_amount(p) {
                Some((i, f)) => self.amount_words(&i, f.as_deref(), "eins"),
                None => num::digit_words(p),
            })
            .collect();
        self.w(&words.join(" bis "));
        self.after_num = Some(false);
    }

    fn phone(&mut self, raw: &str) {
        let mut words: Vec<&str> = Vec::new();
        for c in raw.chars() {
            if c == '+' {
                words.push("plus");
            } else {
                let w = num::digit_word(c);
                if !w.is_empty() {
                    words.push(w);
                }
            }
        }
        self.w(&words.join(" "));
    }

    fn sym(&mut self, c: char) {
        let an = self.after_num.take();
        let _ = an;
        match c {
            '\u{20ac}' | '$' | '\u{a3}' => {
                let cur = if c == '$' { Cur::Dollar } else if c == '\u{a3}' { Cur::Pound } else { Cur::Euro };
                if let Some(Tok::Num(raw)) = self.toks.get(self.i).cloned() {
                    if let Some((int_d, frac)) = split_amount(&raw) {
                        if int_d.len() <= 17 {
                            self.i += 1;
                            self.money(&int_d, frac.as_deref(), cur);
                            return;
                        }
                    }
                }
                self.w(match cur {
                    Cur::Euro => "euro",
                    Cur::Dollar => "dollar",
                    _ => "pfund",
                });
            }
            '\u{b0}' => {
                if let Some(Tok::Word(w)) = self.toks.get(self.i).cloned() {
                    if w == "c" {
                        self.i += 1;
                        self.w("grad celsius");
                        return;
                    }
                    if w == "f" {
                        self.i += 1;
                        self.w("grad fahrenheit");
                        return;
                    }
                }
                self.w("grad");
            }
            '%' => self.w("prozent"),
            '&' => self.w("und"),
            '@' => self.w("ät"),
            '#' => self.w("raute"),
            '+' => self.w("plus"),
            '-' => self.w("minus"),
            '=' => self.w("gleich"),
            '*' => self.w("stern"),
            '/' => self.w("schrägstrich"),
            '\\' => self.w("umgekehrter schrägstrich"),
            '_' => self.w("unterstrich"),
            '\u{a7}' => self.w("paragraf"),
            '\u{b1}' => self.w("plus minus"),
            '<' => self.w("kleiner als"),
            '>' => self.w("größer als"),
            '\u{d7}' => self.w("mal"),
            '\u{f7}' => self.w("geteilt durch"),
            '~' => self.w("tilde"),
            '\u{b2}' => self.w("hoch zwei"),
            '\u{b3}' => self.w("hoch drei"),
            _ => {}
        }
    }

    /// The abbreviation that starts at the current word: (expansion, tokens consumed after the word, keep the point).
    fn match_abbr(&self, w: &str) -> Option<(&'static str, usize, bool)> {
        let mut key = w.to_string();
        let mut k = self.i;
        let mut best: Option<(&'static str, usize, bool)> = None;
        for _ in 0..5 {
            if !matches!(self.toks.get(k), Some(Tok::Punct('.'))) {
                break;
            }
            key.push('.');
            k += 1;
            if let Some(e) = ABBR.iter().find(|e| e.0 == key) {
                best = Some((e.1, k - self.i, KEEP_DOT.contains(&e.0)));
            }
            let mut k2 = k;
            while matches!(self.toks.get(k2), Some(Tok::Space)) {
                k2 += 1;
            }
            match self.toks.get(k2) {
                Some(Tok::Word(x)) if x.chars().count() <= 3 => {
                    key.push_str(x);
                    k = k2 + 1;
                }
                _ => break,
            }
        }
        best
    }

    fn word(&mut self, w: &str) {
        let an = self.after_num.take();
        if let Some(is_one) = an {
            if let Some(u) = unit_info(w) {
                // m2, m3, km/h, m/s
                let sing = u.1;
                if matches!(w, "km" | "m" | "cm" | "mm" | "dm") {
                    match self.toks.get(self.i) {
                        Some(Tok::Sym('\u{b2}')) => {
                            self.i += 1;
                            self.w(&format!("quadrat{}", sing));
                            return;
                        }
                        Some(Tok::Sym('\u{b3}')) => {
                            self.i += 1;
                            self.w(&format!("kubik{}", sing));
                            return;
                        }
                        Some(Tok::Num(n)) if (n == "2" || n == "3") => {
                            let pre = if n == "2" { "quadrat" } else { "kubik" };
                            self.i += 1;
                            self.w(&format!("{}{}", pre, sing));
                            return;
                        }
                        _ => {}
                    }
                    if matches!(self.toks.get(self.i), Some(Tok::Sym('/'))) {
                        if let Some(Tok::Word(x)) = self.toks.get(self.i + 1) {
                            if (w == "km" && x == "h") || (w == "m" && x == "s") {
                                let s = format!("{} pro {}", u.1, if x == "h" { "stunde" } else { "sekunde" });
                                self.i += 2;
                                self.w(&s);
                                return;
                            }
                        }
                    }
                }
                self.w(if is_one { u.1 } else { u.2 });
                return;
            }
        }
        if let Some((exp, consumed, keep)) = self.match_abbr(w) {
            self.i += consumed;
            self.w(exp);
            let at_end = match self.next_tok(self.i) {
                None => true,
                Some((_, Tok::Newline)) => true,
                _ => false,
            };
            if keep && at_end {
                self.pause('.');
            }
            return;
        }
        self.w(w);
    }

    fn acr(&mut self, s: &str) {
        self.after_num = None;
        if ACR_WORD.contains(&s) {
            self.w(s);
            return;
        }
        let vowels = s.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'ä' | 'ö' | 'ü'));
        if ACR_SPELL.contains(&s) || !vowels {
            for c in s.chars() {
                if let Some(lw) = letter_word(c) {
                    self.w(lw);
                }
            }
        } else {
            self.w(s);
        }
    }

    fn url(&mut self, u: &str) {
        self.after_num = None;
        let s = u.to_ascii_lowercase();
        let rest = match s.find("://") {
            Some(p) => &s[p + 3..],
            None => &s[..],
        };
        let chars: Vec<char> = rest.chars().collect();
        let mut i = 0usize;
        while i < chars.len() {
            let c = chars[i];
            if c.is_ascii_lowercase() {
                let mut j = i;
                while j < chars.len() && chars[j].is_ascii_lowercase() {
                    j += 1;
                }
                let run: String = chars[i..j].iter().collect();
                let vowel = run.chars().any(|x| matches!(x, 'a' | 'e' | 'i' | 'o' | 'u'));
                if run == "www" {
                    self.w("we we we");
                } else if !vowel {
                    for x in run.chars() {
                        if let Some(lw) = letter_word(x) {
                            self.w(lw);
                        }
                    }
                } else {
                    self.w(&run);
                }
                i = j;
                continue;
            }
            if c.is_ascii_digit() {
                let mut j = i;
                while j < chars.len() && chars[j].is_ascii_digit() {
                    j += 1;
                }
                let run: String = chars[i..j].iter().collect();
                self.w(&num::digit_words(&run));
                i = j;
                continue;
            }
            match c {
                '.' => self.w("punkt"),
                '@' => self.w("ät"),
                '/' => self.w("schrägstrich"),
                '-' => self.w("bindestrich"),
                '_' => self.w("unterstrich"),
                ':' => self.w("doppelpunkt"),
                '?' => self.w("fragezeichen"),
                '=' => self.w("gleich"),
                '&' => self.w("und"),
                '#' => self.w("raute"),
                _ => {}
            }
            i += 1;
        }
    }

    fn run(&mut self) {
        while self.i < self.toks.len() {
            let t = self.toks[self.i].clone();
            self.i += 1;
            match t {
                Tok::Space => {}
                Tok::Newline => {
                    self.after_num = None;
                    self.pause('\n');
                }
                Tok::Punct(c) => {
                    self.after_num = None;
                    self.pause(c);
                }
                Tok::Sym(c) => self.sym(c),
                Tok::Num(raw) => self.num(&raw),
                Tok::Phone(raw) => {
                    self.after_num = None;
                    self.phone(&raw);
                }
                Tok::Word(w) => self.word(&w),
                Tok::Acr(s) => self.acr(&s),
                Tok::Url(u) => self.url(&u),
            }
        }
    }
}

fn finish(out: Vec<Out>) -> String {
    let mut s = String::new();
    let mut need_space = false;
    for o in out {
        match o {
            Out::W(w) => {
                if w.is_empty() {
                    continue;
                }
                if need_space {
                    s.push(' ');
                }
                s.push_str(&w);
                need_space = true;
            }
            Out::P('\n') => {
                s.push('\n');
                need_space = false;
            }
            Out::P('\u{2014}') => {
                s.push(' ');
                s.push('\u{2014}');
                need_space = true;
            }
            Out::P(c) => {
                s.push(c);
                need_space = true;
            }
        }
    }
    s
}

/// The characters as words and pause marks.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = tokenize(chars);
    let mut r = R { toks, i: 0, out: Vec::new(), after_num: None };
    r.run();
    finish(r.out)
}
