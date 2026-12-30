//! Splitting a text into sentences before it is phonemized.
//!
//! Why here and not after the phonemes: the Portuguese front end normalizes numbers, dates and abbreviations, and it is
//! easier to be right about "Sr. Silva", "3,5", "www.exemplo.com.br" and "..." in the written text than in the phonemes.
//! Each sentence is then phonemized on its own and the engine packs the sentences into chunks of at most 350 phonemes (the
//! vendor's own limit).
//!
//! Rules (all of them are tests):
//! - a paragraph break (a blank line) always ends a sentence; a single line break is a space;
//! - `。！？` end a sentence even with no space after them (Chinese and Japanese write none), except before a closing quote or bracket;
//! - `. ! ? …` (and the CJK and Devanagari full stops) end a sentence when what follows is the end of the text or a space;
//!   a dot with no space after it (`3.5`, `exemplo.com`, `a.b`) never ends one, which keeps decimals and URLs whole;
//! - `!` and `?` always end a sentence (in any run such as `?!`); closing quotes and brackets stay with the sentence;
//! - a dot after an abbreviation ("Sr.", "Dra.", "pág.", a single capital letter such as "J. Silva", "S.A.") does not end
//!   one; "etc.", "ex.", "min." end one only when the next sentence starts with a capital letter, a digit or a quote;
//!   "..." and "…" end one only in that situation too;
//! - a number at the start of a sentence followed by a dot ("1. Introdução") is a list marker, not a sentence;
//! - a sentence longer than 500 characters is cut at its last `, ; :` (or `，、；：`) before the limit, else at its last space, else at the limit;
//! - a piece with no letter and no digit (only punctuation, an emoji) is dropped.
//!
//! Known limits: the abbreviation list is Portuguese-centred and short; a sentence that really ends with a single capital
//! letter ("vitamina C.") is not split there; an abbreviation written without the dot is read as a word.

/// A sentence of the input.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Sentence {
    pub text: String,
    /// True for the last sentence of a paragraph that is not the last one of the text.
    pub paragraph_after: bool,
}

/// Longest sentence handed to the front end, in characters.
pub(crate) const MAX_SENTENCE_CHARS: usize = 500;

/// Abbreviations after which a dot never ends a sentence (lower case, without the dot).
const STRONG_ABBR: &[&str] = &[
    "sr", "sra", "srs", "sras", "srta", "dr", "dra", "drs", "dras", "prof", "profa", "profs", "eng", "arq", "adv", "exmo", "exma", "ilmo", "ilma", "gen", "cel",
    "cap", "ten", "sgt", "cmte", "av", "tel", "apt", "ap", "ltda", "cia", "fig", "pág", "págs", "pag", "pags", "vol", "obs", "ref", "p", "pp", "vs", "col", "pe", "mons",
];

/// Abbreviations that may also end a sentence: the dot ends one only when the next sentence starts like one.
const WEAK_ABBR: &[&str] = &["etc", "ex", "min", "seg"];

fn is_end(c: char) -> bool {
    matches!(c, '.' | '!' | '?' | '…' | '。' | '！' | '？' | '।')
}

fn is_closer(c: char) -> bool {
    matches!(c, '"' | '\'' | '”' | '’' | ')' | ']' | '}' | '»' | '›')
}

/// The full stops of a script that is written without spaces.
fn is_wide_stop(c: char) -> bool {
    matches!(c, '。' | '！' | '？') && !crate::tts::g2p::plant_kzh(13) // planted: a Chinese text is one sentence
}

/// Text of a paragraph: the lines of one paragraph joined with a space, runs of spaces collapsed.
fn paragraphs(text: &str) -> Vec<String> {
    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = Vec::new();
    let mut cur = String::new();
    for line in norm.split('\n') {
        let t = line.split_whitespace().collect::<Vec<_>>().join(" ");
        if t.is_empty() {
            if !cur.is_empty() {
                out.push(std::mem::take(&mut cur));
            }
        } else {
            if !cur.is_empty() {
                cur.push(' ');
            }
            cur.push_str(&t);
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

/// The first character after the whitespace that starts at `k`, or `None` at the end.
fn next_char(ch: &[char], k: usize) -> Option<char> {
    ch[k.min(ch.len())..].iter().copied().find(|c| !c.is_whitespace())
}

/// True when what follows `k` looks like the start of a new sentence.
fn starts_new(ch: &[char], k: usize) -> bool {
    match next_char(ch, k) {
        None => true,
        Some(c) => c.is_uppercase() || c.is_ascii_digit() || matches!(c, '"' | '“' | '¿' | '¡' | '(' | '—' | '-' | '«'),
    }
}

/// The word before the dot at `i` (original case), without opening quotes or brackets.
fn token_before(ch: &[char], start: usize, i: usize) -> String {
    let mut b = i;
    while b > start && !ch[b - 1].is_whitespace() {
        b -= 1;
    }
    let tok: String = ch[b..i].iter().collect();
    tok.trim_start_matches(|c: char| !c.is_alphanumeric()).to_string()
}

/// Does the run `ch[i..j]` (followed by closers up to `k`, then a space or the end) end a sentence?
fn boundary(ch: &[char], start: usize, i: usize, j: usize, k: usize) -> bool {
    let run = &ch[i..j];
    // `!`, `?` and the CJK stops always end a sentence
    if run.iter().any(|c| *c != '.' && *c != '…') {
        return true;
    }
    // only dots and ellipsis characters from here
    if run.len() >= 2 || run.contains(&'…') {
        return starts_new(ch, k);
    }
    let orig = token_before(ch, start, i);
    if orig.is_empty() {
        return true;
    }
    let low = orig.to_lowercase();
    if STRONG_ABBR.contains(&low.as_str()) {
        // planted defect: "Sr." ends a sentence
        return super::plant(13);
    }
    let mut it = orig.chars();
    let first = it.next().unwrap_or(' ');
    let single = it.next().is_none();
    if single && first.is_alphabetic() && first.is_uppercase() {
        return false; // an initial: "J. Silva"
    }
    if low.contains('.') && low.split('.').all(|s| s.chars().count() <= 2) {
        return starts_new(ch, k); // "S.A.", "p.ex."
    }
    if WEAK_ABBR.contains(&low.as_str()) {
        return starts_new(ch, k);
    }
    // a list marker: "1. Introdução" at the start of a sentence
    if low.chars().all(|c| c.is_ascii_digit()) && low.chars().count() <= 3 {
        let tok_len = orig.chars().count();
        // the token begins the sentence when only opening punctuation precedes it
        let before: String = ch[start..i.saturating_sub(tok_len)].iter().collect();
        if before.chars().all(|c| !c.is_alphanumeric()) && starts_new(ch, k) {
            return false;
        }
    }
    true
}

fn push_clean(out: &mut Vec<String>, s: String) {
    let t = s.trim();
    if !t.is_empty() {
        out.push(t.to_string());
    }
}

/// The sentences of one paragraph.
fn split_paragraph(p: &str) -> Vec<String> {
    let ch: Vec<char> = p.chars().collect();
    let n = ch.len();
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut i = 0usize;
    while i < n {
        if !is_end(ch[i]) {
            i += 1;
            continue;
        }
        let mut j = i;
        while j < n && is_end(ch[j]) {
            j += 1;
        }
        let mut k = j;
        while k < n && is_closer(ch[k]) {
            k += 1;
        }
        let at_end = k >= n;
        // planted defect: a dot ends a sentence even inside a number or an address
        let spaced = at_end || ch[k].is_whitespace() || super::plant(14) || (k == j && is_wide_stop(ch[j - 1]) && !matches!(ch[k], '」' | '』' | '）' | '】' | '》'));
        if spaced && boundary(&ch, start, i, j, k) {
            push_clean(&mut out, ch[start..k].iter().collect());
            let mut m = k;
            while m < n && ch[m].is_whitespace() {
                m += 1;
            }
            start = m;
            i = m;
            continue;
        }
        i = j;
    }
    if start < n {
        push_clean(&mut out, ch[start..].iter().collect());
    }
    out
}

/// Cuts a sentence longer than `MAX_SENTENCE_CHARS` into pieces: at the last `, ; :` followed by a space inside the window,
/// else at the last space, else hard at the limit.
fn soft_split(s: &str) -> Vec<String> {
    let mut chars: Vec<char> = s.chars().collect();
    let mut out = Vec::new();
    while chars.len() > MAX_SENTENCE_CHARS {
        let window = &chars[..MAX_SENTENCE_CHARS];
        let mut cut = None;
        for p in (1..window.len()).rev() {
            if (matches!(window[p - 1], ',' | ';' | ':') && window[p].is_whitespace()) || matches!(window[p - 1], '，' | '、' | '；' | '：') {
                cut = Some(p);
                break;
            }
        }
        if cut.is_none() {
            cut = window.iter().rposition(|c| c.is_whitespace()).filter(|&p| p > 0);
        }
        let cut = cut.unwrap_or(MAX_SENTENCE_CHARS);
        let piece: String = chars[..cut].iter().collect();
        push_clean(&mut out, piece);
        let rest: String = chars[cut..].iter().collect();
        chars = rest.trim_start().chars().collect();
    }
    let rest: String = chars.iter().collect();
    push_clean(&mut out, rest);
    out
}

/// A piece is worth speaking only when it has a letter or a digit.
fn speakable(s: &str) -> bool {
    s.chars().any(|c| c.is_alphanumeric())
}

/// Splits a text into the sentences to speak. Empty text, text with only punctuation and text with only emoji give an empty list.
pub(crate) fn split_sentences(text: &str) -> Vec<Sentence> {
    let mut out: Vec<Sentence> = Vec::new();
    for para in paragraphs(text) {
        let mut pieces: Vec<String> = Vec::new();
        for s in split_paragraph(&para) {
            if s.chars().count() > MAX_SENTENCE_CHARS {
                pieces.extend(soft_split(&s));
            } else {
                pieces.push(s);
            }
        }
        pieces.retain(|s| speakable(s));
        let n = pieces.len();
        for (i, text) in pieces.into_iter().enumerate() {
            out.push(Sentence { text, paragraph_after: i + 1 == n });
        }
    }
    if let Some(last) = out.last_mut() {
        last.paragraph_after = false; // nothing follows the last one
    }
    out
}
