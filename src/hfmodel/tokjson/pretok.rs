//! The `pre_tokenizer` of a `tokenizer.json`: `Sequence`, `ByteLevel`, `Whitespace`, `WhitespaceSplit`, `Punctuation`, `Digits`,
//! `Metaspace`, `CharDelimiterSplit`, `Split` (all five behaviors, `invert`) and `BertPreTokenizer`. Not supported:
//! `UnicodeScripts` (needs a script table) and `FixedLength`.
//!
//! The data flows as a list of `Split`s (a piece of text, or an added token that is already an id), exactly as in the
//! `tokenizers` crate: every pre-tokenizer rewrites the text pieces and leaves the token pieces alone, and `Metaspace`'s
//! `first` scheme looks at the position of the piece in the whole list.

use std::collections::HashMap;
use std::sync::OnceLock;

use serde_json::Value as Json;

use super::normalizer::Pat;
use super::regex::Regex;
use super::uni;
use super::{plant, unsupported, TjResult};

/// A piece of the text being tokenized: ordinary text, or an added token matched earlier (`token` is its id).
#[derive(Debug, Clone, PartialEq)]
pub struct Split {
    pub text: String,
    pub token: Option<u32>,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Behavior {
    Removed,
    Isolated,
    MergedWithPrevious,
    MergedWithNext,
    Contiguous,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Scheme {
    First,
    Never,
    Always,
}

#[derive(Debug, Clone)]
pub enum PreTok {
    Sequence(Vec<PreTok>),
    ByteLevel { add_prefix_space: bool, use_regex: bool },
    Whitespace,
    WhitespaceSplit,
    Punctuation(Behavior),
    Digits { individual: bool },
    Metaspace { rep: char, scheme: Scheme, split: bool },
    CharDelimiter(char),
    Split { pat: Pat, behavior: Behavior, invert: bool },
    Bert,
}

/// The GPT-2 pre-tokenizer regex (`ByteLevel` with `use_regex`).
pub const GPT2_REGEX: &str = r"'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+";
const WHITESPACE_REGEX: &str = r"\w+|[^\w\s]+";

// ---- the GPT-2 byte <-> visible character table ----

struct ByteTables {
    to_char: [char; 256],
    to_byte: HashMap<char, u8>,
}

fn tables() -> &'static ByteTables {
    static T: OnceLock<ByteTables> = OnceLock::new();
    T.get_or_init(|| {
        let keep = |x: u32| (33..=126).contains(&x) || (161..=172).contains(&x) || (174..=255).contains(&x);
        let mut to_char = ['\0'; 256];
        let mut to_byte = HashMap::with_capacity(256);
        let mut n = 0u32;
        for b in 0..256u32 {
            let cp = if keep(b) {
                b
            } else {
                n += 1;
                255 + n
            };
            let c = char::from_u32(cp).unwrap_or('?');
            to_char[b as usize] = c;
            to_byte.insert(c, b as u8);
        }
        ByteTables { to_char, to_byte }
    })
}

/// The visible character that stands for byte `b` in a byte-level vocabulary.
pub fn byte_char(b: u8) -> char {
    tables().to_char[b as usize]
}

/// The byte a visible character stands for.
pub fn char_byte(c: char) -> Option<u8> {
    tables().to_byte.get(&c).copied()
}

/// `(replacement, prepend scheme)` of a `Metaspace` pre-tokenizer or decoder.
pub(super) fn metaspace_params(v: &Json) -> TjResult<(char, Scheme)> {
    let rep = single_char(v, "replacement", '\u{2581}')?;
    let scheme = match (v.get("prepend_scheme").and_then(|s| s.as_str()), v.get("add_prefix_space").and_then(|s| s.as_bool())) {
        (Some("first"), _) => Scheme::First,
        (Some("never"), _) => Scheme::Never,
        (Some("always"), _) => Scheme::Always,
        (Some(o), _) => return Err(unsupported(&format!("Metaspace prepend_scheme {o}"))),
        (None, Some(false)) => Scheme::Never,
        (None, _) => Scheme::Always,
    };
    Ok((rep, scheme))
}

fn behavior_of(s: &str) -> TjResult<Behavior> {
    Ok(match s {
        "Removed" => Behavior::Removed,
        "Isolated" => Behavior::Isolated,
        "MergedWithPrevious" => Behavior::MergedWithPrevious,
        "MergedWithNext" => Behavior::MergedWithNext,
        "Contiguous" => Behavior::Contiguous,
        other => return Err(unsupported(&format!("split behavior {other}"))),
    })
}

fn single_char(v: &Json, key: &str, default: char) -> TjResult<char> {
    match v.get(key).and_then(|s| s.as_str()) {
        None => Ok(default),
        Some(s) => {
            let mut it = s.chars();
            match (it.next(), it.next()) {
                (Some(c), None) => Ok(c),
                _ => Err(unsupported(&format!("{key} must be a single character"))),
            }
        }
    }
}

impl PreTok {
    pub fn from_json(v: &Json) -> TjResult<PreTok> {
        Self::from_json_depth(v, 0)
    }

    fn from_json_depth(v: &Json, depth: usize) -> TjResult<PreTok> {
        if depth > 16 {
            return Err(unsupported("pre-tokenizers nested too deeply"));
        }
        let ty = v.get("type").and_then(|t| t.as_str()).ok_or_else(|| unsupported("a pre-tokenizer without a type"))?;
        let b = |k: &str, d: bool| v.get(k).and_then(|x| x.as_bool()).unwrap_or(d);
        Ok(match ty {
            "Sequence" => {
                let list = v.get("pretokenizers").and_then(|a| a.as_array()).ok_or_else(|| unsupported("Sequence pre-tokenizer without a list"))?;
                let mut out = Vec::with_capacity(list.len());
                for p in list {
                    out.push(Self::from_json_depth(p, depth + 1)?);
                }
                PreTok::Sequence(out)
            }
            "ByteLevel" => PreTok::ByteLevel { add_prefix_space: b("add_prefix_space", true), use_regex: b("use_regex", true) },
            "Whitespace" => PreTok::Whitespace,
            "WhitespaceSplit" => PreTok::WhitespaceSplit,
            "Punctuation" => PreTok::Punctuation(behavior_of(v.get("behavior").and_then(|s| s.as_str()).unwrap_or("Isolated"))?),
            "Digits" => PreTok::Digits { individual: b("individual_digits", false) },
            "Metaspace" => {
                let (rep, scheme) = metaspace_params(v)?;
                PreTok::Metaspace { rep, scheme, split: b("split", true) }
            }
            "CharDelimiterSplit" => PreTok::CharDelimiter(single_char(v, "delimiter", ' ')?),
            "Split" => {
                let pat = Pat::from_json(v.get("pattern").ok_or_else(|| unsupported("Split without a pattern"))?)?;
                let behavior = behavior_of(v.get("behavior").and_then(|s| s.as_str()).ok_or_else(|| unsupported("Split without a behavior"))?)?;
                PreTok::Split { pat, behavior, invert: b("invert", false) }
            }
            "BertPreTokenizer" => PreTok::Bert,
            "UnicodeScripts" => return Err(unsupported("pre-tokenizer UnicodeScripts (needs a Unicode script table)")),
            other => return Err(unsupported(&format!("pre-tokenizer {other}"))),
        })
    }

    /// Applies the pre-tokenizer to a list of splits.
    pub fn apply(&self, splits: Vec<Split>) -> TjResult<Vec<Split>> {
        match self {
            PreTok::Sequence(v) => {
                let mut cur = splits;
                for p in v {
                    cur = p.apply(cur)?;
                }
                Ok(cur)
            }
            _ => {
                let mut out = Vec::with_capacity(splits.len() + 4);
                for (i, sp) in splits.into_iter().enumerate() {
                    if sp.token.is_some() {
                        out.push(sp);
                        continue;
                    }
                    for piece in self.one(i, &sp.text)? {
                        if !piece.is_empty() {
                            out.push(Split { text: piece, token: None });
                        }
                    }
                }
                Ok(out)
            }
        }
    }

    /// One text piece (the `i`-th of the list) into its pieces.
    fn one(&self, i: usize, text: &str) -> TjResult<Vec<String>> {
        match self {
            PreTok::Sequence(_) => Ok(vec![text.to_string()]), // handled by `apply`
            PreTok::ByteLevel { add_prefix_space, use_regex } => {
                let mut t = text.to_string();
                if *add_prefix_space && !t.starts_with(' ') {
                    t.insert(0, ' ');
                }
                let pieces = if *use_regex {
                    let re = gpt2_regex()?;
                    split_with(&t, &Matcher::Re(re), false, Behavior::Isolated)?
                } else {
                    vec![t]
                };
                Ok(pieces.into_iter().map(|p| p.bytes().map(byte_char).collect::<String>()).collect())
            }
            PreTok::Whitespace => {
                let re = whitespace_regex()?;
                split_with(text, &Matcher::Re(re), true, Behavior::Removed)
            }
            PreTok::WhitespaceSplit => split_with(text, &Matcher::Pred(char::is_whitespace), false, Behavior::Removed),
            PreTok::Punctuation(b) => split_with(text, &Matcher::Pred(uni::is_punct_hf), false, *b),
            PreTok::Digits { individual } => {
                let b = if *individual { Behavior::Isolated } else { Behavior::Contiguous };
                split_with(text, &Matcher::Pred(char::is_numeric), false, b)
            }
            PreTok::Metaspace { rep, scheme, split } => {
                let mut t: String = text.chars().map(|c| if c == ' ' { *rep } else { c }).collect();
                if *scheme != Scheme::Never && !t.starts_with(*rep) {
                    let first_piece = if plant(8) { i <= 1 } else { i == 0 };
                    if *scheme == Scheme::Always || first_piece {
                        t.insert(0, *rep);
                    }
                }
                if *split {
                    split_with(&t, &Matcher::Pred2(*rep), false, Behavior::MergedWithNext)
                } else {
                    Ok(vec![t])
                }
            }
            PreTok::CharDelimiter(d) => split_with(text, &Matcher::Pred2(*d), false, Behavior::Removed),
            PreTok::Split { pat, behavior, invert } => split_with(text, &Matcher::Pat(pat), *invert, *behavior),
            PreTok::Bert => {
                let first = split_with(text, &Matcher::Pred(char::is_whitespace), false, Behavior::Removed)?;
                let mut out = Vec::new();
                for piece in first {
                    out.extend(split_with(&piece, &Matcher::Pred(uni::is_punct_hf), false, Behavior::Isolated)?);
                }
                Ok(out)
            }
        }
    }
}

fn gpt2_regex() -> TjResult<&'static Regex> {
    static R: OnceLock<Result<Regex, String>> = OnceLock::new();
    R.get_or_init(|| Regex::new(GPT2_REGEX)).as_ref().map_err(|e| unsupported(e))
}

fn whitespace_regex() -> TjResult<&'static Regex> {
    static R: OnceLock<Result<Regex, String>> = OnceLock::new();
    R.get_or_init(|| Regex::new(WHITESPACE_REGEX)).as_ref().map_err(|e| unsupported(e))
}

/// What a `Split` looks for.
enum Matcher<'a> {
    Re(&'a Regex),
    Pat(&'a Pat),
    /// each character for which the function is true is its own match
    Pred(fn(char) -> bool),
    /// each occurrence of this character is its own match
    Pred2(char),
}

impl Matcher<'_> {
    fn find_all(&self, chars: &[char]) -> TjResult<Vec<(usize, usize)>> {
        match self {
            Matcher::Re(r) => r.find_all(chars).map_err(|e| unsupported(&e)),
            Matcher::Pat(p) => p.find_all(chars),
            Matcher::Pred(f) => Ok(chars.iter().enumerate().filter(|(_, c)| f(**c)).map(|(i, _)| (i, i + 1)).collect()),
            Matcher::Pred2(d) => Ok(chars.iter().enumerate().filter(|(_, c)| *c == d).map(|(i, _)| (i, i + 1)).collect()),
        }
    }
}

/// Cuts `text` into alternating match / gap segments (`invert` flips which is which) and keeps what `behavior` keeps.
fn split_with(text: &str, m: &Matcher, invert: bool, behavior: Behavior) -> TjResult<Vec<String>> {
    let chars: Vec<char> = text.chars().collect();
    let matches = m.find_all(&chars)?;
    let mut segs: Vec<(usize, usize, bool)> = Vec::with_capacity(matches.len() * 2 + 1);
    let mut prev = 0;
    for (a, b) in matches {
        if prev != a {
            segs.push((prev, a, invert));
        }
        segs.push((a, b, !invert));
        prev = b;
    }
    if prev != chars.len() {
        segs.push((prev, chars.len(), invert));
    }
    if chars.is_empty() {
        segs.push((0, 0, false));
    }
    let kept = apply_behavior(&segs, behavior);
    Ok(kept.into_iter().map(|(a, b)| chars[a..b].iter().collect::<String>()).collect())
}

/// The behaviors of `tokenizers::SplitDelimiterBehavior`, step for step (the "merged" ones keep the library's handling of a match
/// at the very start of the text).
fn apply_behavior(segs: &[(usize, usize, bool)], behavior: Behavior) -> Vec<(usize, usize)> {
    match behavior {
        Behavior::Isolated => segs.iter().map(|&(a, b, _)| (a, b)).collect(),
        Behavior::Removed => segs.iter().filter(|s| !s.2).map(|&(a, b, _)| (a, b)).collect(),
        Behavior::MergedWithPrevious => {
            let mut acc: Vec<(usize, usize)> = Vec::new();
            let mut prev = false;
            for &(a, b, m) in segs {
                if m && !prev {
                    match acc.last_mut() {
                        Some(last) => last.1 = b,
                        None => acc.push((a, b)),
                    }
                } else {
                    acc.push((a, b));
                }
                prev = m;
            }
            acc
        }
        Behavior::MergedWithNext => {
            let mut acc: Vec<(usize, usize)> = Vec::new();
            let mut prev = false;
            for &(a, b, m) in segs.iter().rev() {
                if m && !prev {
                    match acc.last_mut() {
                        Some(last) => last.0 = a,
                        None => acc.push((a, b)),
                    }
                } else {
                    acc.push((a, b));
                }
                prev = m;
            }
            acc.reverse();
            acc
        }
        Behavior::Contiguous => {
            let mut acc: Vec<(usize, usize)> = Vec::new();
            let mut prev = false;
            for &(a, b, m) in segs {
                match acc.last_mut() {
                    Some(last) if m == prev => last.1 = b,
                    _ => acc.push((a, b)),
                }
                prev = m;
            }
            acc
        }
    }
}
