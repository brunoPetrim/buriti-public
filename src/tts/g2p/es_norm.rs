//! Text normalisation for Spanish (Spain): lowercase, NFC composition of the letters of the language
//! (no crate), quotes and brackets, dashes, numbers, ordinals, percentages, money, times, dates, units
//! and abbreviations written as words.
//!
//! The output uses only: lowercase Latin letters (a-z and á é í ó ú ü ñ), spaces, hyphens inside words,
//! the pause marks `, ; : . ? !`, the dash `\u{2014}` as a token of its own and `\n` for a paragraph
//! break. Everything else is dropped (documented: letters of other scripts and emoji are not read).
//! Other Latin letters are folded to the nearest Spanish ones (à to a, ç to s, ß to ss).
//!
//! Decisions (hand-written, need a native speaker's read):
//! - a URL is read piece by piece (`uve doble uve doble uve doble punto exemplo punto invalid`), an
//!   e-mail address as `usuario arroba dominio punto ...`; the scheme (`https://`) is not read;
//! - two-digit years: up to 50 is 20yy, above 50 is 19yy;
//! - `uno` is apocopated (`un`, `veintiún`) and feminine (`una`, `doscientas`) before a word that looks
//!   like a noun (a heuristic: the ending of the word); before `de`, `y`, a verb or a number it stays `uno`;
//! - a bare digit string of 9 digits (a Spanish telephone number), a number that starts with `0` and has
//!   4 or more digits, a `+` prefix with 4 or more digits and groups such as `600 123 456` are read digit by
//!   digit; any other run of digits is a number;
//! - the period after an abbreviation is not a sentence end, except for `etc.`;
//! - a unit is read only right after a number (`5 m` is `cinco metros`, a lone `m` stays `m`);
//! - `º` and `ª` after a number are ordinals (`1.º` is `primero`), `°` is degrees.

use super::es_numbers as num;
use super::{ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// (abbreviation, singular, plural, feminine) read after a number.
const UNITS: &[(&str, &str, &str, bool)] = &[
    ("km/h", "kilómetro por hora", "kilómetros por hora", false),
    ("m/s", "metro por segundo", "metros por segundo", false),
    ("km2", "kilómetro cuadrado", "kilómetros cuadrados", false),
    ("km\u{b2}", "kilómetro cuadrado", "kilómetros cuadrados", false),
    ("m2", "metro cuadrado", "metros cuadrados", false),
    ("m\u{b2}", "metro cuadrado", "metros cuadrados", false),
    ("m3", "metro cúbico", "metros cúbicos", false),
    ("m\u{b3}", "metro cúbico", "metros cúbicos", false),
    ("kg", "kilogramo", "kilogramos", false),
    ("km", "kilómetro", "kilómetros", false),
    ("cm", "centímetro", "centímetros", false),
    ("mm", "milímetro", "milímetros", false),
    ("m", "metro", "metros", false),
    ("g", "gramo", "gramos", false),
    ("mg", "miligramo", "miligramos", false),
    ("ml", "mililitro", "mililitros", false),
    ("cl", "centilitro", "centilitros", false),
    ("l", "litro", "litros", false),
    ("h", "hora", "horas", true),
    ("min", "minuto", "minutos", false),
    ("s", "segundo", "segundos", false),
    ("ms", "milisegundo", "milisegundos", false),
    ("kb", "kilobyte", "kilobytes", false),
    ("mb", "megabyte", "megabytes", false),
    ("gb", "gigabyte", "gigabytes", false),
    ("tb", "terabyte", "terabytes", false),
    ("hz", "hercio", "hercios", false),
    ("khz", "kilohercio", "kilohercios", false),
    ("mhz", "megahercio", "megahercios", false),
    ("ghz", "gigahercio", "gigahercios", false),
    ("kw", "kilovatio", "kilovatios", false),
    ("\u{b0}c", "grado celsius", "grados celsius", false),
    ("\u{ba}c", "grado celsius", "grados celsius", false),
    ("\u{b0}f", "grado fahrenheit", "grados fahrenheit", false),
    ("\u{ba}f", "grado fahrenheit", "grados fahrenheit", false),
    ("\u{b0}", "grado", "grados", false),
];

/// (abbreviation, full form, needs a dot after it). The ones that need a dot are read only when the
/// dot is there (`d.` is `don`, a lone `d` stays a letter).
const ABBR: &[(&str, &str, bool)] = &[
    ("sr", "señor", false),
    ("sra", "señora", false),
    ("srta", "señorita", false),
    ("sres", "señores", false),
    ("dr", "doctor", false),
    ("dra", "doctora", false),
    ("d", "don", true),
    ("dña", "doña", false),
    ("ud", "usted", false),
    ("uds", "ustedes", false),
    ("vd", "usted", true),
    ("vds", "ustedes", true),
    ("etc", "etcétera", false),
    ("pág", "página", false),
    ("págs", "páginas", false),
    ("pag", "página", true),
    ("pp", "páginas", true),
    ("p", "página", true),
    ("av", "avenida", false),
    ("avda", "avenida", false),
    ("cía", "compañía", false),
    ("cia", "compañía", true),
    ("núm", "número", false),
    ("num", "número", true),
    ("tel", "teléfono", false),
    ("tfno", "teléfono", false),
    ("prof", "profesor", false),
    ("profa", "profesora", false),
    ("lic", "licenciado", false),
    ("ing", "ingeniero", false),
    ("arq", "arquitecto", false),
    ("gral", "general", false),
    ("cap", "capítulo", true),
    ("ej", "ejemplo", true),
    ("aprox", "aproximadamente", false),
    ("máx", "máximo", false),
    ("mín", "mínimo", false),
    ("vs", "versus", false),
    ("fig", "figura", true),
    ("art", "artículo", true),
    ("dpto", "departamento", false),
    ("ltda", "limitada", false),
];

/// Tokens (without the marks around them) with dots or slashes inside that are read as fixed phrases.
const FIXED: &[(&str, &str)] = &[
    ("a.m", "de la mañana"),
    ("p.m", "de la tarde"),
    ("p.ej", "por ejemplo"),
    ("ee.uu", "estados unidos"),
    ("s.a", "sociedad anónima"),
    ("s.l", "sociedad limitada"),
    ("i.e", "es decir"),
    ("e.g", "por ejemplo"),
    ("a.c", "antes de cristo"),
    ("d.c", "después de cristo"),
    ("q.e.p.d", "que en paz descanse"),
    ("c/", "calle"),
    ("n.\u{ba}", "número"),
    ("n\u{ba}", "número"),
    ("n.\u{b0}", "número"),
    ("n\u{b0}", "número"),
];

/// Two tokens that are one abbreviation (`a. m.`): each one has its dot.
const PAIRS: &[(&str, &str, &str)] = &[
    ("a", "m", "de la mañana"),
    ("p", "m", "de la tarde"),
    ("p", "ej", "por ejemplo"),
    ("ee", "uu", "estados unidos"),
    ("s", "a", "sociedad anónima"),
    ("s", "l", "sociedad limitada"),
];

/// Acronyms with a vowel that are spelled (the ones without a vowel are spelled by the g2p anyway).
const ACRONYMS: &[(&str, &str)] = &[
    ("dni", "de ene i"),
    ("adn", "a de ene"),
    ("arn", "a erre ene"),
    ("ue", "u e"),
    ("pdf", "pe de efe"),
    ("usb", "u ese be"),
    ("ong", "o ene ge"),
    ("fbi", "efe be i"),
    ("ia", "i a"),
];

/// Words that are not nouns: a number before them keeps `uno` (`veintiuno de mayo`).
const NON_NOUN: &[&str] = &[
    "de", "del", "al", "a", "y", "e", "o", "u", "en", "con", "por", "para", "sin", "sobre", "entre", "hasta", "desde", "según", "tras", "ante", "bajo", "contra", "hacia", "durante",
    "mediante", "pero", "sino", "que", "se", "es", "son", "fue", "era", "ha", "han", "hay", "no", "sí", "si", "ni", "ya", "más", "menos", "mil", "millón", "millones", "el", "la", "los",
    "las", "lo", "le", "les", "su", "sus", "mi", "mis", "tu", "tus", "nos", "me", "te", "como", "cuando", "donde", "pero", "también", "tan", "muy", "está", "están", "estaba", "tiene",
    "tienen", "son", "soy", "eres", "somos", "pues", "porque", "aunque", "mientras", "entonces", "luego", "después", "antes", "aquí", "allí", "ahí", "así", "solo", "sólo", "cada",
];

/// Nouns that end in -a and are masculine (`veintiún días`).
const MASC_A: &[&str] = &[
    "día", "días", "mapa", "mapas", "planeta", "planetas", "problema", "problemas", "tema", "temas", "sistema", "sistemas", "programa", "programas", "idioma", "idiomas", "clima", "climas",
    "poeta", "poetas", "cometa", "cometas", "drama", "dramas", "esquema", "esquemas", "diploma", "diplomas", "síntoma", "síntomas", "fantasma", "fantasmas", "pijama", "pijamas", "lema",
    "lemas", "telegrama", "telegramas", "diagrama", "diagramas", "gramas", "panorama", "panoramas", "esquí", "aroma", "aromas", "dilema", "dilemas", "teorema", "teoremas", "tranvía",
];

/// Nouns that end in -o and are feminine.
const FEM_O: &[&str] = &["mano", "manos", "foto", "fotos", "moto", "motos", "radio", "radios"];

fn compose(base: char, mark: char) -> Option<char> {
    Some(match (base, mark) {
        ('a', '\u{301}') => 'á',
        ('e', '\u{301}') => 'é',
        ('i', '\u{301}') => 'í',
        ('o', '\u{301}') => 'ó',
        ('u', '\u{301}') => 'ú',
        ('n', '\u{303}') => 'ñ',
        ('u', '\u{308}') => 'ü',
        _ => return None,
    })
}

/// A letter that is not Spanish, folded to the nearest letters of the language.
fn fold_char(c: char) -> Option<&'static str> {
    Some(match c {
        'à' | 'â' | 'ä' | 'ã' | 'å' => "a",
        'è' | 'ê' | 'ë' => "e",
        'ì' | 'î' | 'ï' => "i",
        'ò' | 'ô' | 'ö' | 'õ' | 'ø' => "o",
        'ù' | 'û' => "u",
        'ç' => "s",
        'ÿ' => "y",
        'ß' => "ss",
        'æ' => "ae",
        'œ' => "oe",
        _ => return None,
    })
}

fn push_composed(out: &mut Vec<char>, c: char) {
    if ('\u{300}'..='\u{36f}').contains(&c) {
        // a combining mark: merge it into the previous letter when the pair exists, else drop it
        if let Some(&b) = out.last() {
            if let Some(x) = compose(b, c) {
                let l = out.len();
                out[l - 1] = x;
            }
        }
        return;
    }
    if let Some(f) = fold_char(c) {
        for x in f.chars() {
            out.push(x);
        }
        return;
    }
    out.push(c);
}

/// Lowercase and compose; refuses a text above `MAX_TEXT_CHARS` characters.
pub(crate) fn clean(text: &str) -> Result<Vec<char>, String> {
    let mut count = 0usize;
    let mut out: Vec<char> = Vec::new();
    for c in text.chars() {
        count += 1;
        if count > MAX_TEXT_CHARS {
            return Err(ERR_TEXT_TOO_LONG.to_string());
        }
        for lc in c.to_lowercase() {
            push_composed(&mut out, lc);
        }
    }
    Ok(out)
}

pub(crate) fn is_letter(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, 'á' | 'é' | 'í' | 'ó' | 'ú' | 'ü' | 'ñ')
}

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

/// Whitespace-separated chunks; quotes vanish, brackets and dashes become tokens of their own,
/// two or more line breaks become the paragraph token "\n".
fn tokens(chars: &[char]) -> Vec<String> {
    let mut toks: Vec<String> = Vec::new();
    let mut cur = String::new();
    let mut nl = 0usize;
    let mut in_ws = false;
    for &c in chars {
        match c {
            '\u{2018}' | '\u{2019}' | '\u{201c}' | '\u{201d}' | '"' | '\'' | '`' | '\u{ab}' | '\u{bb}' | '\u{bf}' | '\u{a1}' => continue,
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

/// (core, trailing pause marks without repeats). A `-` right before a digit is a sign and stays.
fn split_token(t: &str) -> (String, String) {
    let ch: Vec<char> = t.chars().collect();
    let mut a = 0;
    while a < ch.len() {
        let c = ch[a];
        let skip = matches!(c, '*' | '#' | '_' | '.' | ',' | ';' | ':' | '?' | '!' | '~' | '^' | '|' | '\\') || (c == '-' && !(a + 1 < ch.len() && ch[a + 1].is_ascii_digit()));
        if !skip {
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
    // the leading marks of a token that is only marks count as its pauses
    let marks: Vec<char> = if a >= b { ch.iter().copied().filter(|c| is_pause_char(*c)).collect() } else { ch[b..].iter().copied().filter(|c| is_pause_char(*c)).collect() };
    for c in marks {
        if !trail.ends_with(c) {
            trail.push(c);
        }
    }
    (core, trail)
}

fn is_digit_str(s: &str) -> bool {
    !s.is_empty() && s.chars().all(|c| c.is_ascii_digit())
}

/// The length of the numeric prefix (digits, dots, commas) that ends in a digit.
fn num_prefix(ch: &[char]) -> usize {
    let mut end = 0;
    let mut i = 0;
    while i < ch.len() && (ch[i].is_ascii_digit() || ch[i] == '.' || ch[i] == ',') {
        if ch[i].is_ascii_digit() {
            end = i + 1;
        }
        i += 1;
    }
    end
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

fn expand_word(w: &str) -> Option<&'static str> {
    if let Some((_, full)) = ACRONYMS.iter().find(|(a, _)| *a == w) {
        return Some(*full);
    }
    ABBR.iter().find(|(a, _, nd)| *a == w && !*nd).map(|(_, full, _)| *full)
}

fn flush_word(res: &mut String, word: &mut String) {
    if !word.is_empty() {
        let w = word.trim_end_matches('-').to_string();
        match expand_word(&w) {
            Some(full) => add(res, full),
            None => add(res, &w),
        }
        word.clear();
    }
}

fn flush_digits(res: &mut String, d: &mut String) {
    if !d.is_empty() {
        let w = num::number_words(d, false, false).unwrap_or_else(|| num::digits_words(d));
        add(res, &w);
        d.clear();
    }
}

/// Anything else: letters stay, digit runs become words, a few symbols are read, the rest is dropped.
fn general(ch: &[char]) -> String {
    let mut res = String::new();
    let mut word = String::new();
    let mut digits = String::new();
    let n = ch.len();
    let mut i = 0;
    while i < n {
        let c = ch[i];
        if is_letter(c) {
            flush_digits(&mut res, &mut digits);
            word.push(c);
        } else if c.is_ascii_digit() {
            flush_word(&mut res, &mut word);
            digits.push(c);
        } else if (c == '.' || c == ',') && !digits.is_empty() && i + 1 < n && ch[i + 1].is_ascii_digit() {
            digits.push(c);
        } else if c == '-' && !word.is_empty() && i + 1 < n && is_letter(ch[i + 1]) {
            if !word.ends_with('-') {
                word.push('-');
            }
        } else {
            flush_word(&mut res, &mut word);
            flush_digits(&mut res, &mut digits);
            match c {
                '&' => add(&mut res, "y"),
                '+' => add(&mut res, "más"),
                '=' => add(&mut res, "igual a"),
                '%' => add(&mut res, "por ciento"),
                '@' => add(&mut res, "arroba"),
                '/' => add(&mut res, "barra"),
                '\\' => add(&mut res, "barra invertida"),
                '$' => add(&mut res, "dólar"),
                '\u{20ac}' => add(&mut res, "euro"),
                '\u{a3}' => add(&mut res, "libra"),
                '\u{b0}' => add(&mut res, "grados"),
                '<' => add(&mut res, "menor que"),
                '>' => add(&mut res, "mayor que"),
                '*' => add(&mut res, "asterisco"),
                '#' => add(&mut res, "almohadilla"),
                '_' => add(&mut res, "guion bajo"),
                '\u{d7}' => add(&mut res, "por"),
                '\u{f7}' => add(&mut res, "entre"),
                '\u{b1}' => add(&mut res, "más menos"),
                c if is_pause_char(c) && c != '\u{2014}' => punct(&mut res, c),
                _ => {}
            }
        }
        i += 1;
    }
    flush_word(&mut res, &mut word);
    flush_digits(&mut res, &mut digits);
    res
}

fn link_word(res: &mut String, word: &mut String) {
    if word.is_empty() {
        return;
    }
    if word.as_str() == "www" {
        add(res, "uve doble uve doble uve doble");
    } else {
        add(res, word);
    }
    word.clear();
}

/// A URL or an e-mail address read piece by piece (the scheme is not read).
fn read_link(ch: &[char]) -> String {
    let s: String = ch.iter().collect();
    let rest: &str = match s.find("://") {
        Some(p) => &s[p + 3..],
        None => s.as_str(),
    };
    let mut res = String::new();
    let mut word = String::new();
    for c in rest.chars() {
        if is_letter(c) {
            word.push(c);
            continue;
        }
        link_word(&mut res, &mut word);
        if c.is_ascii_digit() {
            add(&mut res, num::digits_words(&c.to_string()).as_str());
            continue;
        }
        let w = match c {
            '.' => "punto",
            '/' => "barra",
            ':' => "dos puntos",
            '-' => "guion",
            '_' => "guion bajo",
            '@' => "arroba",
            '?' => "interrogación",
            '=' => "igual",
            '&' => "y",
            '#' => "almohadilla",
            '%' => "por ciento",
            '+' => "más",
            _ => "",
        };
        add(&mut res, w);
    }
    link_word(&mut res, &mut word);
    res
}

fn unit_of(abbr: &str) -> Option<&'static (&'static str, &'static str, &'static str, bool)> {
    UNITS.iter().find(|u| u.0 == abbr)
}

fn cur_of_word(w: &str) -> Option<num::Cur> {
    match w {
        "\u{20ac}" | "eur" => Some(num::Cur::Euro),
        "$" | "usd" => Some(num::Cur::Dollar),
        "\u{a3}" | "gbp" => Some(num::Cur::Pound),
        _ => None,
    }
}

fn noun_like(w: &str) -> bool {
    w.chars().count() >= 2 && w.chars().all(is_letter) && !NON_NOUN.contains(&w)
}

fn is_feminine(w: &str) -> bool {
    if FEM_O.contains(&w) {
        return true;
    }
    if MASC_A.contains(&w) {
        return false;
    }
    const ENDINGS: [&str; 14] = ["ción", "ciones", "sión", "siones", "dad", "dades", "tad", "tades", "tud", "tudes", "umbre", "umbres", "vez", "veces"];
    if ENDINGS.iter().any(|e| w.ends_with(e)) {
        return true;
    }
    w.ends_with('a') || w.ends_with("as")
}

fn unit_phrase(numeric: &str, u: &(&str, &str, &str, bool), one: bool) -> Option<String> {
    let w = num::number_words(numeric, u.3, true)?;
    Some(format!("{} {}", w, if one { u.1 } else { u.2 }))
}

/// One number (no range) with what follows it: a unit, a currency, a percent sign or a noun.
/// The second value is how many following tokens were used (0 or 1).
fn numeric_single(body: &[char], next: Option<&str>) -> Option<(String, usize)> {
    if body.is_empty() || !body[0].is_ascii_digit() {
        return None;
    }
    let k = num_prefix(body);
    let numeric: String = body[..k].iter().collect();
    let suffix: String = body[k..].iter().collect();
    let (_, frac) = num::parse_amount(&numeric)?;
    let one = frac.is_none() && num::whole_value(&numeric) == Some(1);
    if suffix.is_empty() {
        if let Some(nx) = next {
            if let Some(cur) = cur_of_word(nx) {
                if let Some(w) = num::currency_words(&numeric, cur) {
                    return Some((w, 1));
                }
            }
            if nx == "%" {
                let w = num::number_words(&numeric, false, false)?;
                return Some((format!("{} por ciento", w), 1));
            }
            if let Some(u) = unit_of(nx) {
                return Some((unit_phrase(&numeric, u, one)?, 1));
            }
            if noun_like(nx) {
                let w = num::number_words(&numeric, is_feminine(nx), true)?;
                return Some((w, 0));
            }
        }
        return Some((num::number_words(&numeric, false, false)?, 0));
    }
    if let Some(cur) = cur_of_word(&suffix) {
        return Some((num::currency_words(&numeric, cur)?, 0));
    }
    if suffix == "%" {
        let w = num::number_words(&numeric, false, false)?;
        return Some((format!("{} por ciento", w), 0));
    }
    if let Some(u) = unit_of(&suffix) {
        return Some((unit_phrase(&numeric, u, one)?, 0));
    }
    None
}

/// A number, or a range `10-20` (`diez a veinte`).
fn numeric_core(body: &[char], next: Option<&str>) -> Option<(String, usize)> {
    if let Some(j) = body.iter().position(|&c| c == '-') {
        if j > 0 && j + 1 < body.len() && body[j + 1].is_ascii_digit() {
            let left: String = body[..j].iter().collect();
            let lw = num::number_words(&left, false, false)?;
            let (rw, used) = numeric_single(&body[j + 1..], next)?;
            return Some((format!("{} a {}", lw, rw), used));
        }
    }
    numeric_single(body, next)
}

fn date_of(core: &str) -> Option<String> {
    for sep in ['/', '-', '.'] {
        let parts: Vec<&str> = core.split(sep).collect();
        if parts.len() == 3 && parts.iter().all(|s| is_digit_str(s)) && parts[0].len() <= 2 && parts[1].len() <= 2 && (parts[2].len() == 2 || parts[2].len() == 4) {
            let d = parts[0].parse::<u64>().ok()?;
            let m = parts[1].parse::<u64>().ok()?;
            let y = parts[2].parse::<u64>().ok()?;
            return num::date_words(d, m, y);
        }
    }
    None
}

fn time_of(core: &str) -> Option<String> {
    let parts: Vec<&str> = core.split(':').collect();
    if (parts.len() == 2 || parts.len() == 3) && parts.iter().all(|s| is_digit_str(s)) && parts[0].len() <= 2 && parts[1].len() == 2 && (parts.len() == 2 || parts[2].len() == 2) {
        let h = parts[0].parse::<u64>().ok()?;
        let m = parts[1].parse::<u64>().ok()?;
        let s = if parts.len() == 3 { Some(parts[2].parse::<u64>().ok()?) } else { None };
        return num::time_words(h, m, s);
    }
    if let Some(pos) = core.find('h') {
        let a = &core[..pos];
        let b = &core[pos + 1..];
        if is_digit_str(a) && a.len() <= 2 && b.len() == 2 && is_digit_str(b) {
            let h = a.parse::<u64>().ok()?;
            let m = b.parse::<u64>().ok()?;
            return num::time_words(h, m, None);
        }
    }
    None
}

/// `1.º`, `2ª`, `3.er`, `21.o` as ordinal words.
fn ordinal_of(ch: &[char]) -> Option<String> {
    let mut k = 0;
    while k < ch.len() && ch[k].is_ascii_digit() {
        k += 1;
    }
    if k == 0 || k > 3 || k >= ch.len() {
        return None;
    }
    let digits: String = ch[..k].iter().collect();
    let mut rest: String = ch[k..].iter().collect();
    let dotted = rest.starts_with('.');
    if dotted {
        rest.remove(0);
    }
    let (fem, apoc) = match rest.as_str() {
        "\u{ba}" => (false, false),
        "\u{aa}" => (true, false),
        "\u{b0}" if dotted => (false, false),
        "er" => (false, true),
        "o" if dotted => (false, false),
        "a" if dotted => (true, false),
        _ => return None,
    };
    let n: u64 = digits.parse().ok()?;
    num::ordinal(n, fem, apoc).or_else(|| num::cardinal(n, fem, false))
}

/// Telephone-like digit strings, read digit by digit. The second value is how many following tokens were used.
fn phone_of(p: &[(String, String)], i: usize) -> Option<(String, usize)> {
    let core = p[i].0.as_str();
    if let Some(rest) = core.strip_prefix('+') {
        if !is_digit_str(rest) {
            return None;
        }
        if rest.len() > 3 {
            return Some((format!("más {}", num::digits_words(rest)), 0));
        }
        let mut words = format!("más {}", num::digits_words(rest));
        let mut j = i;
        while p[j].1.is_empty() && j + 1 < p.len() && is_digit_str(&p[j + 1].0) && (2..=4).contains(&p[j + 1].0.len()) {
            words.push(' ');
            words.push_str(&num::digits_words(&p[j + 1].0));
            j += 1;
        }
        return Some((words, j - i));
    }
    if is_digit_str(core) {
        let len = core.len();
        if len == 9 || (core.starts_with('0') && len >= 4) {
            return Some((num::digits_words(core), 0));
        }
        if (2..=3).contains(&len) && matches!(core.chars().next(), Some('6'..='9')) {
            let mut total = len;
            let mut j = i;
            while total < 9 && p[j].1.is_empty() && j + 1 < p.len() && is_digit_str(&p[j + 1].0) && (2..=3).contains(&p[j + 1].0.len()) {
                total += p[j + 1].0.len();
                j += 1;
            }
            if total == 9 && j > i {
                let mut words = String::new();
                for t in &p[i..=j] {
                    add(&mut words, &num::digits_words(&t.0));
                }
                return Some((words, j - i));
            }
        }
        return None;
    }
    let groups: Vec<&str> = core.split('-').collect();
    if groups.len() >= 3 && groups.iter().all(|g| is_digit_str(g) && (2..=4).contains(&g.len())) && groups.iter().map(|g| g.len()).sum::<usize>() >= 7 {
        return Some((num::digits_words(core), 0));
    }
    None
}

/// One token (its core, without the marks around it) as words. Returns the words, how many following
/// tokens were used (0 or more) and whether the token was an abbreviation (its dot is dropped).
fn handle(p: &[(String, String)], i: usize) -> (String, usize, bool) {
    let core = p[i].0.as_str();
    if core.is_empty() {
        return (String::new(), 0, false);
    }
    let ch: Vec<char> = core.chars().collect();
    let dot = p[i].1.starts_with('.');
    // the next token can be used only when no pause mark stands between the two
    let next: Option<&str> = if p[i].1.is_empty() { p.get(i + 1).map(|t| t.0.as_str()).filter(|s| !s.is_empty() && *s != "\n") } else { None };
    if core.contains("://") || core.starts_with("www.") {
        return (read_link(&ch), 0, false);
    }
    if let Some(at) = ch.iter().position(|&c| c == '@') {
        if at > 0 && at + 1 < ch.len() && ch[at + 1..].contains(&'.') {
            return (read_link(&ch), 0, false);
        }
    }
    if let Some((_, full)) = FIXED.iter().find(|(a, _)| *a == core) {
        return (full.to_string(), 0, true);
    }
    if dot {
        if let Some(nt) = p.get(i + 1) {
            if nt.1.starts_with('.') {
                if let Some((_, _, full)) = PAIRS.iter().find(|(a, b, _)| *a == core && *b == nt.0) {
                    return (full.to_string(), 1, true);
                }
            }
        }
    }
    // money with the symbol first: $10, 5,50 euros are handled below
    if matches!(ch[0], '\u{20ac}' | '$' | '\u{a3}') {
        if let Some(cur) = cur_of_word(&ch[0].to_string()) {
            let rest: String = ch[1..].iter().collect();
            if !rest.is_empty() {
                if let Some(w) = num::currency_words(&rest, cur) {
                    return (w, 0, false);
                }
            } else if let Some(nx) = next {
                if let Some(w) = num::currency_words(nx, cur) {
                    return (w, 1, false);
                }
            }
        }
    }
    if ch[0].is_ascii_digit() {
        if let Some(w) = date_of(core) {
            return (w, 0, false);
        }
        if let Some(w) = time_of(core) {
            return (w, 0, false);
        }
    }
    if ch[0].is_ascii_digit() || ch[0] == '+' {
        if let Some((w, used)) = phone_of(p, i) {
            return (w, used, false);
        }
    }
    if ch[0].is_ascii_digit() {
        if let Some(w) = ordinal_of(&ch) {
            return (w, 0, false);
        }
    }
    let neg = ch.len() > 1 && ch[0] == '-' && ch[1].is_ascii_digit();
    let body: &[char] = if neg { &ch[1..] } else { &ch[..] };
    if body[0].is_ascii_digit() {
        if let Some((w, used)) = numeric_core(body, next) {
            return (if neg { format!("menos {}", w) } else { w }, used, false);
        }
    }
    if let Some((_, full, _)) = ABBR.iter().find(|(a, _, nd)| *a == core && (!*nd || dot)) {
        return (full.to_string(), 0, true);
    }
    (general(&ch), 0, false)
}

/// The text as words and pause marks (see the module comment). Idempotent.
pub(crate) fn normalize_chars(chars: &[char]) -> String {
    let toks = tokens(chars);
    let parts: Vec<(String, String)> = toks.iter().map(|t| if t == "\n" { ("\n".to_string(), String::new()) } else { split_token(t) }).collect();
    let mut out = String::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i] == "\n" {
            // two line breaks, so that a second pass sees a paragraph again (idempotence)
            if !out.is_empty() && !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            i += 1;
            continue;
        }
        let (words, used, abbr) = handle(&parts, i);
        let last = i + used;
        let mut trail = parts[last].1.clone();
        // the dot of an abbreviation is not a sentence end ("etc." keeps it)
        if abbr && parts[i].0 != "etc" && trail.starts_with('.') {
            trail.remove(0);
        }
        if toks[last] == "\u{2014}" || (words.is_empty() && trail.contains('\u{2014}')) {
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
    out.trim().to_string()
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
