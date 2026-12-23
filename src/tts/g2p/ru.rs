//! The public functions of the Russian front end: `normalize_ru`, `g2p_ru` and the `Result` forms
//! `try_normalize_ru` and `g2p_text_ru` (they report a text that is too long).
//!
//! A text becomes words and pauses. The unstressed prepositions, conjunctions and negations (в, на, с, и, не ...)
//! are read together with the word that follows them as ONE phonetic word, the particles бы, же, ли and the
//! hyphenated -то, -либо, -нибудь together with the word that precedes them (so the vowel reduction, the
//! voicing assimilation and the stress count over the whole group, as in speech).

use super::ru_norm;
use super::ru_rules::{cyr_letter_name, group_phones, has_vowel, is_ru_letter};
use super::{PauseKind, Seg};

/// The text as words and pause marks, with numbers, dates, money and abbreviations written out
/// (lowercase Cyrillic; the stress mark is the combining acute accent U+0301 after the vowel).
pub fn try_normalize_ru(text: &str) -> Result<String, String> {
    let chars = ru_norm::clean(text)?;
    Ok(ru_norm::normalize_chars(&chars))
}

/// Like `try_normalize_ru`; an empty string when the text is refused (too long).
pub fn normalize_ru(text: &str) -> String {
    try_normalize_ru(text).unwrap_or_default()
}

fn pause_of(c: char) -> Option<PauseKind> {
    match c {
        ',' | ';' | ':' => Some(PauseKind::Comma),
        '.' => Some(PauseKind::Period),
        '?' => Some(PauseKind::Question),
        '!' => Some(PauseKind::Exclamation),
        '\u{2014}' => Some(PauseKind::Dash),
        '\n' => Some(PauseKind::Paragraph),
        _ => None,
    }
}

fn push_pause(segs: &mut Vec<Seg>, k: PauseKind) {
    if segs.is_empty() {
        return;
    }
    if let Some(Seg::Pause(last)) = segs.last() {
        if *last == k {
            return;
        }
    }
    segs.push(Seg::Pause(k));
}

/// Words that lean on the word that follows them.
const PROCLITICS: &[&str] = &[
    "в", "во", "к", "ко", "с", "со", "у", "о", "об", "обо", "от", "ото", "из", "изо", "на", "над", "надо", "под", "подо", "про", "при", "за", "без", "безо", "до", "для", "по", "не", "ни", "и", "а", "но", "да",
];

/// Words that lean on the word that precedes them.
const ENCLITICS: &[&str] = &["бы", "б", "же", "ж", "ли", "ль"];

/// Hyphenated particles that lean on the word before the hyphen.
const HYPHEN_PARTS: &[&str] = &["то", "либо", "нибудь", "таки", "ка", "де", "с", "тка"];

fn is_proclitic(w: &str) -> bool {
    PROCLITICS.contains(&w)
}

fn is_enclitic(w: &str) -> bool {
    ENCLITICS.contains(&w)
}

enum Unit {
    W(String),
    Enc(String),
    Pause(PauseKind),
}

fn flush_word(units: &mut Vec<Unit>, word: &mut String) {
    if word.is_empty() {
        return;
    }
    let mut first = true;
    for piece in word.split('-') {
        if piece.is_empty() {
            continue;
        }
        if !first && HYPHEN_PARTS.contains(&piece) {
            units.push(Unit::Enc(piece.to_string()));
        } else {
            units.push(Unit::W(piece.to_string()));
        }
        first = false;
    }
    word.clear();
}

fn push_group(segs: &mut Vec<Seg>, group: &[String], main: usize) {
    if group.is_empty() {
        return;
    }
    let any_vowel = group.iter().any(|w| has_vowel(w));
    let letters: usize = group.iter().map(|w| w.chars().filter(|c| is_ru_letter(*c)).count()).sum();
    if !any_vowel && letters >= 2 {
        // a word without a vowel (ммм, ст): spelled by the names of its letters
        for w in group {
            for c in w.chars() {
                if let Some(name) = cyr_letter_name(c) {
                    for part in name.split(' ') {
                        let ph = group_phones(&[part.to_string()], 0);
                        if !ph.is_empty() {
                            segs.push(Seg::Word { text: part.to_string(), phones: ph });
                        }
                    }
                }
            }
        }
        return;
    }
    let phones = group_phones(group, main.min(group.len() - 1));
    if phones.is_empty() {
        return;
    }
    segs.push(Seg::Word { text: group.join(" "), phones });
}

/// The whole text: normalise, then phonetic words and pauses.
pub fn g2p_text_ru(text: &str) -> Result<Vec<Seg>, String> {
    let norm = try_normalize_ru(text)?;
    let mut units: Vec<Unit> = Vec::new();
    let mut word = String::new();
    for c in norm.chars() {
        if is_ru_letter(c) || c == '\u{301}' || c == 'ь' || c == 'ъ' || c == '-' {
            word.push(c);
        } else if let Some(k) = pause_of(c) {
            flush_word(&mut units, &mut word);
            units.push(Unit::Pause(k));
        } else {
            flush_word(&mut units, &mut word);
        }
    }
    flush_word(&mut units, &mut word);

    let mut segs: Vec<Seg> = Vec::new();
    let mut i = 0;
    while i < units.len() {
        match &units[i] {
            Unit::Pause(k) => {
                push_pause(&mut segs, *k);
                i += 1;
            }
            _ => {
                let mut group: Vec<String> = Vec::new();
                let mut main = 0usize;
                let mut j = i;
                loop {
                    match units.get(j) {
                        Some(Unit::W(w)) | Some(Unit::Enc(w)) => {
                            group.push(w.clone());
                            let next_is_word = matches!(units.get(j + 1), Some(Unit::W(_)));
                            j += 1;
                            if is_proclitic(w) && next_is_word {
                                continue;
                            }
                            main = group.len() - 1;
                            break;
                        }
                        _ => break,
                    }
                }
                loop {
                    match units.get(j) {
                        Some(Unit::Enc(w)) => {
                            group.push(w.clone());
                            j += 1;
                        }
                        Some(Unit::W(w)) if is_enclitic(w) => {
                            group.push(w.clone());
                            j += 1;
                        }
                        _ => break,
                    }
                }
                push_group(&mut segs, &group, main);
                i = j.max(i + 1);
            }
        }
    }
    Ok(segs)
}

/// Like `g2p_text_ru`; no segments when the text is refused.
pub fn g2p_ru(text: &str) -> Vec<Seg> {
    g2p_text_ru(text).unwrap_or_default()
}
