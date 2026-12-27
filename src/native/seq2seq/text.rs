//! The text side of a sentence-level translation model: lines are kept, the marks of lists and headings are copied, a line is cut into
//! sentences and a sentence longer than the model likes is cut at punctuation, then at spaces, then anywhere.

use super::plant;

#[derive(Clone, Debug, PartialEq)]
pub enum Part {
    /// goes to the result as it is
    Copy(String),
    /// one sentence (or piece of one) for the model
    Translate(String),
}

/// The plan of a whole text. `count` = tokens of a piece, `max` = the largest piece the model gets, `sep` = what stands between two
/// sentences of the result.
pub fn plan(text: &str, count: &dyn Fn(&str) -> usize, max: usize, sep: &str) -> Vec<Part> {
    let mut out: Vec<Part> = Vec::new();
    let copy = |out: &mut Vec<Part>, s: &str| {
        if s.is_empty() {
            return;
        }
        match out.last_mut() {
            Some(Part::Copy(c)) => c.push_str(s),
            _ => out.push(Part::Copy(s.to_string())),
        }
    };
    for (i, line) in text.trim_end().lines().enumerate() {
        if i > 0 {
            copy(&mut out, if plant(10) { " " } else { "\n" }); // planted 10: the lines are joined
        }
        let (mark, body) = split_mark(line);
        copy(&mut out, mark);
        let mut first = true;
        for s in sentences(body) {
            for piece in split_long(s, count, max) {
                if !first {
                    copy(&mut out, sep);
                }
                first = false;
                // numbers, rules and symbols have nothing to translate, and the model tends to invent text for them
                if piece.chars().any(char::is_alphabetic) {
                    out.push(Part::Translate(piece));
                } else {
                    copy(&mut out, &piece);
                }
            }
        }
    }
    out
}

/// The indentation and the mark of a list item, heading or quotation: (`"  - "`, rest).
pub fn split_mark(line: &str) -> (&str, &str) {
    let mut at = line.len() - line.trim_start().len();
    loop {
        let rest = &line[at..];
        let word = rest.split(char::is_whitespace).next().unwrap_or("");
        let digits = word.trim_end_matches(['.', ')']);
        let numbered = word.len() == digits.len() + 1 && !digits.is_empty() && digits.len() <= 3 && digits.bytes().all(|b| b.is_ascii_digit());
        let mark = numbered || matches!(word, "-" | "*" | "+" | "\u{2022}" | "\u{2013}" | "\u{2014}" | ">") || (!word.is_empty() && word.len() <= 6 && word.bytes().all(|b| b == b'#'));
        let after = &rest[word.len()..];
        let gap = after.len() - after.trim_start().len();
        if !mark || gap == 0 || after.trim_start().is_empty() {
            return line.split_at(at);
        }
        at += word.len() + gap;
        if numbered {
            return line.split_at(at); // "1. 2 eggs": the second number is text
        }
    }
}

/// Abbreviations that end in a period without ending the sentence (lower case, without the period).
const ABBREVIATIONS: &[&str] = &[
    "mr", "mrs", "ms", "dr", "dra", "prof", "sr", "sra", "srta", "st", "jr", "vs", "etc", "e.g", "i.e", "p.ex", "ex", "no", "nr", "núm", "núms", "art", "arts", "fig", "figs", "vol", "cap", "pág",
    "págs", "pp", "inc", "ltd", "ltda", "co", "corp", "av", "approx", "aprox", "dept", "gen", "col", "z.b", "bzw", "ca", "usw", "d.h", "mme", "mlle", "sig", "ing", "eng",
];

/// The sentences of one line, trimmed, never empty.
pub fn sentences(line: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    let end_of = |i: usize| chars.get(i).map_or(line.len(), |c| c.0);
    let (mut start, mut i) = (0, 0);
    while i < chars.len() {
        let c = chars[i].1;
        // these end a sentence by themselves; the others need a space (or the end) after them
        let strong = matches!(c, '\u{3002}' | '\u{ff01}' | '\u{ff1f}' | '\u{964}' | '\u{965}' | '\u{17d4}' | '\u{17d5}' | '\u{1362}');
        if !strong && !matches!(c, '.' | '!' | '?' | '\u{2026}' | '\u{61f}' | '\u{6d4}') {
            i += 1;
            continue;
        }
        let mut j = i + 1;
        while j < chars.len() && matches!(chars[j].1, '.' | '!' | '?' | '\u{2026}' | '\u{61f}' | '\u{3002}' | '\u{ff01}' | '\u{ff1f}' | '"' | '\'' | ')' | ']' | '\u{201d}' | '\u{2019}' | '\u{bb}' | '\u{300d}' | '\u{300f}' | '\u{ff09}') {
            j += 1;
        }
        let space = j >= chars.len() || chars[j].1.is_whitespace();
        let mut cut = strong || space;
        if cut && !strong && j < chars.len() {
            let next = chars[j..].iter().map(|c| c.1).find(|c| !c.is_whitespace());
            if next.is_some_and(char::is_lowercase) {
                cut = false;
            } else if c == '.' && j == i + 1 {
                let word = line[start..chars[i].0].rsplit(|c: char| c.is_whitespace() || matches!(c, '(' | '"' | '\u{201c}' | '\u{ab}')).next().unwrap_or("").to_lowercase();
                // "Dr. Silva", "J. Silva"
                if ABBREVIATIONS.contains(&word.as_str()) || (word.chars().count() == 1 && word.chars().all(char::is_alphabetic)) {
                    cut = false;
                }
            }
        }
        if cut {
            out.push(line[start..end_of(j)].trim());
            start = end_of(j);
        }
        i = j;
    }
    out.push(line[start..].trim());
    out.retain(|s| !s.is_empty());
    out
}

/// Pieces of at most `max` tokens. The cut nearest to the middle wins: after a comma, semicolon or colon, else at a space, else anywhere.
pub fn split_long(s: &str, count: &dyn Fn(&str) -> usize, max: usize) -> Vec<String> {
    let mut out = Vec::new();
    // the pieces still to look at, the next one on top; every cut leaves two shorter ones, so this ends
    let mut todo = vec![s.trim()];
    while let Some(p) = todo.pop() {
        if p.is_empty() {
            continue;
        }
        let cut = if count(p) <= max { None } else { cut_point(p) };
        match cut {
            None => out.push(p.to_string()),
            Some(at) => {
                todo.push(p[at..].trim());
                todo.push(p[..at].trim());
            }
        }
    }
    out
}

/// Byte position of the best cut, strictly inside the text; `None` when there is only one character.
fn cut_point(s: &str) -> Option<usize> {
    let off = |at: usize| (2 * at).abs_diff(s.len() + 1); // distance to the middle, of the character before the cut
    let near = |range: std::ops::Range<usize>, ok: &dyn Fn(char, Option<char>) -> bool| {
        let mut best: Option<usize> = None;
        let mut it = s.char_indices().peekable();
        while let Some((i, c)) = it.next() {
            let next = it.peek().copied();
            let at = i + c.len_utf8();
            if range.contains(&at) && at < s.len() && ok(c, next.map(|n| n.1)) && best.is_none_or(|b| off(at) < off(b)) {
                best = Some(at);
            }
        }
        best
    };
    let inner = s.len() / 5..s.len() - s.len() / 5;
    near(inner.clone(), &|c, n| matches!(c, '\u{3001}' | '\u{ff0c}' | '\u{ff1b}' | '\u{ff1a}' | '\u{60c}' | '\u{61b}') || (matches!(c, ',' | ';' | ':') && n.is_some_and(char::is_whitespace)))
        .or_else(|| near(inner, &|c, _| c.is_whitespace()))
        .or_else(|| near(1..s.len(), &|c, _| c.is_whitespace()))
        .or_else(|| near(1..s.len(), &|_, _| true))
}
