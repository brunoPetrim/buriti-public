//! The public functions of the Japanese front end: `normalize`, `g2p` and the `Result` forms
//! `try_normalize` and `g2p_text` (they report a text that is too long).
//!
//! A text becomes words (a run of kanji and kana up to a particle or a space: one `Seg::Word` with the
//! phones of its reading) and pauses (the punctuation `。、！？` and the quotes and brackets).
//! No pitch accent is written.

use super::ja_norm;
use super::ja_rules::{self, Tok};
use super::{PauseKind, Seg};

/// The text with numbers, dates, money, symbols, Latin words and URLs written out as kana.
pub fn try_normalize(text: &str) -> Result<String, String> {
    let chars = ja_norm::clean(text)?;
    Ok(ja_norm::normalize_chars(&chars))
}

/// Like `try_normalize`; an empty string when the text is refused (too long).
pub fn normalize(text: &str) -> String {
    try_normalize(text).unwrap_or_default()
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

fn flush_word(segs: &mut Vec<Seg>, cur: &mut String) {
    if cur.is_empty() {
        return;
    }
    let phones = ja_rules::kana_phones(cur);
    if !phones.is_empty() {
        segs.push(Seg::Word { text: cur.clone(), phones });
    }
    cur.clear();
}

/// A run of kanji and kana: cut with the dictionary, read, split at the word breaks. A kanji the
/// dictionary does not know is skipped with a short pause.
fn flush_run(segs: &mut Vec<Seg>, run: &mut Vec<char>) {
    if run.is_empty() {
        return;
    }
    let toks = ja_rules::segment_run(run);
    run.clear();
    let mut cur = String::new();
    for t in toks {
        match t {
            Tok::Kana(s) => cur.push_str(&s),
            Tok::Break => flush_word(segs, &mut cur),
            Tok::Unknown => {
                flush_word(segs, &mut cur);
                push_pause(segs, PauseKind::Comma);
            }
        }
    }
    flush_word(segs, &mut cur);
}

/// The whole text: normalise, then words with phones and pauses.
pub fn g2p_text(text: &str) -> Result<Vec<Seg>, String> {
    let norm = try_normalize(text)?;
    let mut segs: Vec<Seg> = Vec::new();
    let mut run: Vec<char> = Vec::new();
    for c in norm.chars() {
        if ja_rules::is_kana_like(c) || ja_rules::is_kanji(c) {
            run.push(c);
        } else {
            flush_run(&mut segs, &mut run);
            if let Some(k) = pause_of(c) {
                push_pause(&mut segs, k);
            }
        }
    }
    flush_run(&mut segs, &mut run);
    Ok(segs)
}

/// Like `g2p_text`; no segments when the text is refused.
pub fn g2p(text: &str) -> Vec<Seg> {
    g2p_text(text).unwrap_or_default()
}
