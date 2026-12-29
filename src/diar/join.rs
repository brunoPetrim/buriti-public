//! The transcript and the turns together: every piece of text gets the speaker who talks most during it. When the transcription gives word times, a
//! piece in which the speaker changes is cut between two words.

use super::{plant, turns::Turn};

/// (start, end, text) in seconds, as the transcription gives them.
pub(crate) type Piece = (f64, f64, String);

#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Line {
    pub start: f64,
    pub end: f64,
    pub text: String,
    /// `None`: no voice was found at all
    pub speaker: Option<usize>,
}

/// A piece that one speaker fills to this part is not cut: the times of words are only good to a few tenths of a second.
const WHOLE: f64 = 0.8;

/// `A`, `B`, ... `Z`, `AA`, ...
pub(crate) fn label(speaker: usize) -> String {
    let mut n = speaker + 1;
    let mut out = Vec::new();
    while n > 0 {
        n -= 1;
        out.push(b'A' + (n % 26) as u8);
        n /= 26;
    }
    out.iter().rev().map(|&c| c as char).collect()
}

/// Who talks most in the interval and for how long; with nobody inside it, the nearest turn (0 seconds).
fn speaker_of(turns: &[Turn], start: f64, end: f64) -> Option<(usize, f64)> {
    let people = turns.iter().map(|t| t.speaker + 1).max()?;
    let mut time = vec![0f64; people];
    for t in turns {
        time[t.speaker] += (t.end.min(end) - t.start.max(start)).max(0.0);
    }
    let mut best = 0;
    for (p, &v) in time.iter().enumerate() {
        if v > time[best] {
            best = p;
        }
    }
    if time[best] > 0.0 {
        return Some((best, time[best]));
    }
    let far = |t: &Turn| (t.start - end).max(start - t.end).max(0.0);
    turns.iter().min_by(|a, b| far(a).total_cmp(&far(b))).map(|t| (t.speaker, 0.0))
}

fn squeeze(s: &str) -> impl Iterator<Item = char> + '_ {
    s.chars().filter(|c| !c.is_whitespace())
}

/// The words of a piece: as many of `words` as spell its text exactly (spaces aside), and none when they do not.
fn take_words(text: &str, words: &[Piece]) -> Option<usize> {
    let mut left = squeeze(text).peekable();
    let mut n = 0;
    while left.peek().is_some() {
        let w = words.get(n)?;
        for c in squeeze(&w.2) {
            if left.next() != Some(c) {
                return None;
            }
        }
        n += 1;
    }
    (n > 0).then_some(n)
}

/// Cuts `text` after the letters of each group of words, keeping its own spaces.
fn cut(text: &str, letters: &[usize]) -> Vec<String> {
    let mut out = Vec::new();
    let mut rest = text;
    for (i, &n) in letters.iter().enumerate() {
        if i + 1 == letters.len() {
            out.push(rest.trim().to_string());
            break;
        }
        let mut seen = 0;
        let mut at = rest.len();
        for (p, c) in rest.char_indices() {
            if !c.is_whitespace() {
                if seen == n {
                    at = p;
                    break;
                }
                seen += 1;
            }
        }
        out.push(rest[..at].trim().to_string());
        rest = &rest[at..];
    }
    out
}

pub(crate) fn join(segments: &[Piece], words: &[Piece], turns: &[Turn]) -> Vec<Line> {
    let mut out = Vec::new();
    let mut words = words;
    for (start, end, text) in segments {
        let mine: &[Piece] = match take_words(text, words) {
            Some(n) => {
                let (a, b) = words.split_at(n);
                words = b;
                a
            }
            None => {
                // the two lists went apart: guessing which word belongs where would be worse than no words
                words = &[];
                &[]
            }
        };
        let whole = speaker_of(turns, *start, *end);
        let one = Line { start: *start, end: *end, text: text.trim().to_string(), speaker: whole.map(|s| s.0) };
        let talk: f64 = match whole {
            Some((_, t)) if t > 0.0 => t / turns_time(turns, *start, *end).max(1e-9),
            _ => 1.0,
        };
        if mine.len() < 2 || talk >= WHOLE || plant(12) {
            out.push(one);
            continue;
        }
        let mut who: Vec<Option<usize>> = mine.iter().map(|w| speaker_of(turns, w.0, w.1).map(|s| s.0)).collect();
        // one lone word between two words of the same person is a wrong time, not a turn
        for i in 1..who.len().saturating_sub(1) {
            if who[i - 1] == who[i + 1] {
                who[i] = who[i - 1];
            }
        }
        // (first word, one past the last)
        let mut runs: Vec<(usize, usize)> = Vec::new();
        for i in 0..who.len() {
            match runs.last_mut() {
                Some(r) if who[r.0] == who[i] => r.1 = i + 1,
                _ => runs.push((i, i + 1)),
            }
        }
        let letters: Vec<usize> = runs.iter().map(|r| mine[r.0..r.1].iter().map(|w| squeeze(&w.2).count()).sum()).collect();
        let last = runs.len() - 1;
        for (i, (r, t)) in runs.iter().zip(cut(text, &letters)).enumerate() {
            let a = if i == 0 { *start } else { mine[r.0].0 };
            let z = if i == last { *end } else { mine[r.1 - 1].1 };
            out.push(Line { start: a, end: z.max(a), text: t, speaker: who[r.0] });
        }
    }
    out
}

/// Seconds of talk of everybody inside the interval (two people at once count twice).
fn turns_time(turns: &[Turn], start: f64, end: f64) -> f64 {
    turns.iter().map(|t| (t.end.min(end) - t.start.max(start)).max(0.0)).sum()
}
