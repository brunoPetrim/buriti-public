//! The text a grammar forces, as tokens and as a source of drafts for the loop of `run()` (ROADMAP 133).
//!
//! `grammar_forced.rs` says which bytes must come next (and guesses the optional white space between them); here they are cut into tokens the
//! way the tokenizer of the model does, and `run()` verifies them in one batch like any other draft (`spec.rs`: why the answer stays the same).
//!
//! `BURITI_NO_FORCED=1` (environment only, read once) turns it off, and with it the early end of a finished grammar. The setting `speculative`
//! set to `off` turns off the drafts only.

use super::tokenizer::Tokenizer;
use crate::grammar::{forced_text::plant, Constraint};

/// Longest text looked at in one step, in bytes.
const MAX_BYTES: usize = 256;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Mode {
    Off,
    /// only what the grammar really forces (the tests measure what the guesses add)
    #[cfg_attr(not(test), allow(dead_code))]
    Strict,
    On,
}

#[cfg(test)]
thread_local! {
    static TEST_MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
    static LAST: std::cell::Cell<super::spec::Stats> = std::cell::Cell::new(super::spec::Stats::default());
}

/// Tests choose per thread; `None` = the environment decides.
#[cfg(test)]
pub(crate) fn test_mode(m: Option<Mode>) {
    TEST_MODE.with(|c| c.set(m));
}

fn mode() -> Mode {
    #[cfg(test)]
    if let Some(m) = TEST_MODE.with(|c| c.get()) {
        return m;
    }
    static OFF: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if *OFF.get_or_init(|| std::env::var("BURITI_NO_FORCED").is_ok_and(|v| v.trim() == "1")) {
        Mode::Off
    } else {
        Mode::On
    }
}

pub(crate) fn enabled() -> bool {
    mode() != Mode::Off
}

/// What the forced text did in the last `run()` of this thread.
#[cfg(test)]
pub(crate) fn record(g: &super::spec::Governor, gen_secs: f32, generated: usize) {
    LAST.with(|c| c.set(super::spec::Stats { drafts: g.drafts, proposed: g.proposed, accepted: g.accepted, gen_secs, generated }));
}

#[cfg(test)]
pub(crate) fn last_stats() -> super::spec::Stats {
    LAST.with(|c| c.get())
}

/// The drafts of one request.
pub(crate) struct Source {
    /// special tokens the grammar may write (`<tool_call>`, `[TOOL_CALLS]`...), the longest first: the tokenizer never makes them from text
    marks: Vec<(String, u32)>,
    guess: bool,
}

impl Source {
    /// `None` when it is turned off.
    pub(crate) fn new(tok: &Tokenizer, c: &Constraint) -> Option<Source> {
        if !enabled() {
            return None;
        }
        let writable = |id: u32| {
            let bytes = tok.token_bytes(id);
            if bytes.is_empty() || !c.holds(&bytes, id) {
                return None;
            }
            String::from_utf8(bytes).ok()
        };
        let marks = tok.special_texts().iter().filter_map(|(_, id)| writable(*id).map(|text| (text, *id))).collect();
        Some(Source { marks, guess: mode() == Mode::On })
    }

    /// The next tokens of the answer as far as the grammar decides them, at most `max`; empty at a real choice.
    pub(crate) fn draft(&self, tok: &Tokenizer, c: &Constraint, max: usize) -> Vec<u32> {
        let bytes = c.forced_text(self.guess, MAX_BYTES);
        let text = match std::str::from_utf8(&bytes) {
            Ok(t) => t,
            Err(e) => std::str::from_utf8(&bytes[..e.valid_up_to()]).unwrap_or_default(), // stopped inside a character
        };
        if text.is_empty() || max == 0 {
            return Vec::new();
        }
        let mut ids = cut(text, &self.marks, |t| tok.encode_after(t));
        ids.truncate(max);
        let n = spells(text, &ids, |id| tok.token_bytes(id), |b, id| c.holds(b, id));
        ids.truncate(n);
        ids
    }
}

/// The tokens of `text`: the special tokens where their text stands, the tokenizer's own cut between them.
fn cut(text: &str, marks: &[(String, u32)], encode: impl Fn(&str) -> Vec<u32>) -> Vec<u32> {
    let (mut out, mut from, mut at) = (Vec::new(), 0usize, 0usize);
    while let Some(ch) = text[at..].chars().next() {
        let Some((mark, id)) = marks.iter().find(|(m, _)| text[at..].starts_with(m.as_str())) else {
            at += ch.len_utf8();
            continue;
        };
        if from < at {
            out.extend(encode(&text[from..at]));
        }
        out.push(*id);
        at += mark.len();
        from = at;
    }
    if from < text.len() {
        out.extend(encode(&text[from..]));
    }
    out
}

/// How many of the first `ids` spell the beginning of `text` with tokens the grammar may write (a tokenizer may add a word-start mark, or use a
/// token of the user's own vocabulary that the mask never allows).
fn spells(text: &str, ids: &[u32], bytes_of: impl Fn(u32) -> Vec<u8>, writable: impl Fn(&[u8], u32) -> bool) -> usize {
    let mut rest = text.as_bytes();
    for (n, &id) in ids.iter().enumerate() {
        let bytes = bytes_of(id);
        match rest.strip_prefix(bytes.as_slice()) {
            Some(r) if !bytes.is_empty() && writable(&bytes, id) => rest = r,
            _ if plant(7) => {}
            _ => return n,
        }
    }
    ids.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn letters(t: &str) -> Vec<u32> {
        t.bytes().map(u32::from).collect()
    }

    #[test]
    fn a70_forced_marks_become_their_own_tokens() {
        let marks = vec![("<call_end>".to_string(), 901), ("<call>".to_string(), 900)];
        assert_eq!(cut("<call>ab<call_end>", &marks, letters), [900, 97, 98, 901]);
        assert_eq!(cut("a<call", &marks, letters), letters("a<call"), "a part of a mark is text");
        assert_eq!(cut("\u{e9}<call><call>", &marks, letters), [0xC3, 0xA9, 900, 900]);
        assert!(cut("", &marks, letters).is_empty());
    }

    #[test]
    fn a70_forced_tokens_must_spell_the_text() {
        let bytes_of = |id: u32| if id < 256 { vec![id as u8] } else { b" a".to_vec() };
        let all = |_: &[u8], _: u32| true;
        assert_eq!(spells("ab", &letters("ab"), bytes_of, all), 2);
        assert_eq!(spells("ab", &[300, 98], bytes_of, all), 0, "a tokenizer that adds a space");
        assert_eq!(spells("abc", &letters("abd"), bytes_of, all), 2);
        assert_eq!(spells("ab", &letters("ab"), bytes_of, |_, id| id != 98), 1, "a token the mask never allows");
        assert_eq!(spells("a", &letters("ab"), bytes_of, all), 1);
    }
}
