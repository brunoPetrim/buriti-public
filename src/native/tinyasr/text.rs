//! From tokens to text: pieces into words, the full stop of a finished sentence, the capital that starts one, quote marks.
//!
//! Written from the library's `src/text.rs` and the end of `src/file.rs` (dkaraush/tinyasr, Apache 2.0, commit
//! c2e03f26442ab2e4b9e14c3919a85eede2f86d84). Only the rules of languages written in words with spaces between them: a pack whose
//! file asks for units inside words (Chinese characters, Khmer syllables) is refused when it is loaded.

use super::{plant, search::Token, tzf::Tzf};

/// Token 12 is never text in the library (`EOU_TOKEN`: the end-of-utterance token of its later packs). The same is done here so
/// that the same tokens give the same text, also for a pack whose piece 12 is a character.
const NOT_TEXT: u32 = 12;
/// Seconds of one frame of the encoder.
pub(super) const FRAME_S: f64 = 0.04;

/// A language of the pack and how it is written, from the text settings of the file (`lang.K`, `lang.K.full_stop`,
/// `lang.K.quotes`, `lang.K.own`).
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Lang {
    pub code: String,
    /// what ends a sentence that the model left open
    pub full_stop: char,
    /// what the « » of the model are shown as (`None`: as they are)
    pub quotes: Option<(char, char)>,
    /// letters of the shared block that only this language may write
    pub own: String,
}

pub(super) fn langs(f: &Tzf, n: usize) -> Result<Vec<Lang>, String> {
    (0..n)
        .map(|k| {
            let get = |key: &str| f.text.get(&format!("lang.{k}{key}"));
            let code = get("").filter(|c| !c.is_empty()).ok_or_else(|| format!("the model file does not name its language {k}"))?;
            if f.cfg.get(&format!("lang.{k}.syllables")).is_some_and(|&v| v != 0) || [".units", ".ends", ".trim"].iter().any(|key| get(*key).is_some()) {
                return Err(format!("the language {code} of this pack is not written in words with spaces, which this version does not do"));
            }
            let quotes = get(".quotes").and_then(|q| {
                let mut c = q.chars();
                Some((c.next()?, c.next()?))
            });
            Ok(Lang { code: code.clone(), full_stop: get(".full_stop").and_then(|s| s.chars().next()).unwrap_or('.'), quotes, own: get(".own").cloned().unwrap_or_default() })
        })
        .collect()
}

/// A word with the time (seconds from the start of the piece) of its first and of its last token.
#[derive(Debug, Clone, PartialEq)]
pub(super) struct Word {
    pub w: String,
    pub start: f64,
    pub end: f64,
}

/// Pieces into words: a piece that starts with "▁" starts a word, anything else (also punctuation) continues the word before.
pub(super) fn words(pieces: &[String], toks: &[Token]) -> Vec<Word> {
    let mut out: Vec<Word> = Vec::new();
    for k in toks.iter().filter(|k| k.id != NOT_TEXT) {
        let p = pieces.get(k.id as usize).map_or("", |s| s.as_str());
        let t = f64::from(k.frame) * FRAME_S;
        match out.last_mut() {
            Some(last) if !p.starts_with('▁') || plant(25) => {
                last.w.push_str(p);
                last.end = t;
            }
            _ => out.push(Word { w: p.replace('▁', ""), start: t, end: t }),
        }
    }
    out.retain(|w| !w.w.is_empty());
    out
}

/// Does the word end a sentence? (. ? ! … and the marks of other scripts the library knows, with a closing quote after them or not)
pub(super) fn is_end(w: &str) -> bool {
    let w = w.strip_suffix(['"', '»']).unwrap_or(w);
    w.ends_with(['.', '?', '!', '…', '។', '؟'])
}

/// The word without a comma, colon, semicolon or dash at its end.
pub(super) fn trim_trail(w: &str) -> &str {
    w.trim_end_matches(|c: char| matches!(c, ',' | ';' | ':' | '—' | '–' | '-' | '،' | '؛'))
}

/// The first letter in upper case; a word that starts with a digit stays ("20th").
pub(super) fn cap(w: &str) -> String {
    match w.char_indices().find(|(_, c)| c.is_alphanumeric()) {
        Some((i, c)) if c.is_alphabetic() => {
            let mut s = String::from(&w[..i]);
            s.extend(c.to_uppercase());
            s.push_str(&w[i + c.len_utf8()..]);
            s
        }
        _ => w.to_string(),
    }
}

/// Only quotes that pair up stay. The direction comes from the place first (a mark in front of a word opens, one after it
/// closes: the model often picks the wrong one), then a mark without its pair is dropped.
pub(super) fn balance_quotes(ws: Vec<Word>) -> Vec<Word> {
    // bytes of the run of non-letters in front of the word, or after it
    let front = |s: &str| s.char_indices().find(|(_, c)| c.is_alphanumeric()).map_or(s.len(), |(i, _)| i);
    let back = |s: &str| s.len() - s.char_indices().rev().find(|(_, c)| c.is_alphanumeric()).map_or(0, |(i, c)| i + c.len_utf8());
    let mut out: Vec<Word> = ws
        .into_iter()
        .map(|mut w| {
            let n = front(&w.w);
            w.w = format!("{}{}", w.w[..n].replace('»', "«"), &w.w[n..]);
            let n = w.w.len() - back(&w.w);
            w.w = format!("{}{}", &w.w[..n], w.w[n..].replace('«', "»"));
            w
        })
        .collect();
    let mut open = Vec::new();
    for (i, w) in out.iter_mut().enumerate() {
        let mut t = String::new();
        for c in w.w.chars() {
            match c {
                '«' => {
                    open.push(i);
                    t.push(c);
                }
                '»' => {
                    if open.pop().is_some() {
                        t.push(c);
                    }
                }
                c => t.push(c),
            }
        }
        w.w = t;
    }
    for i in open {
        if let Some(k) = out[i].w.rfind('«') {
            out[i].w.replace_range(k..k + '«'.len_utf8(), "");
        }
    }
    out.retain(|w| !w.w.is_empty());
    out
}

/// The « » of the model as the language shows them.
pub(super) fn show_quotes(w: &str, lang: &Lang) -> String {
    match lang.quotes {
        Some((a, b)) if w.contains(['«', '»']) => w.replace('«', a.encode_utf8(&mut [0; 4])).replace('»', b.encode_utf8(&mut [0; 4])),
        _ => w.to_string(),
    }
}

/// The text of one piece of audio. `sentence_start`: the text before it ended a sentence (or there is none), so this one starts
/// with a capital. `closed`: a long silence follows the piece, so its last sentence gets the full stop of the language when the
/// model wrote no end. Returns the text and whether it ends a sentence (for the piece after it).
pub(super) fn piece_text(pieces: &[String], toks: &[Token], lang: &Lang, sentence_start: bool, closed: bool) -> (String, bool) {
    let mut ws = words(pieces, toks);
    if ws.is_empty() {
        return (String::new(), sentence_start);
    }
    if closed && !plant(26) {
        if let Some(last) = ws.last_mut() {
            if !is_end(&last.w) {
                last.w = format!("{}{}", trim_trail(&last.w), lang.full_stop);
            }
        }
    }
    let ended = is_end(&ws[ws.len() - 1].w);
    if sentence_start && !plant(26) {
        ws[0].w = cap(&ws[0].w);
    }
    let text = balance_quotes(ws).iter().map(|w| show_quotes(&w.w, lang)).collect::<Vec<_>>().join(" ");
    (text, ended)
}
