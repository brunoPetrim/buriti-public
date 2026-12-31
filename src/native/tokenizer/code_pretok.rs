//! Two pre-tokenizers of older code models (round a74, ROADMAP item 166), read in llama.cpp b13683 (`src/llama-vocab.cpp`,
//! `llama_vocab_get_bpe_pre`, and the cascade of `llama_vocab_regex_split` in `src/llama-vocab-regex.cpp`). No regex engine: each
//! expression is a hand-written matcher, and the cascade is the one of llama.cpp: every expression cuts EVERY piece the previous ones
//! left into its matches and the text between them, and a piece never sees past its own end.
//!
//! `DEFAULT` (`LLAMA_VOCAB_PRE_TYPE_DEFAULT`): what llama.cpp uses for a BPE file that names NO pre-tokenizer (it warns "GENERATION
//! QUALITY WILL BE DEGRADED") or names `default`. DeepSeek-Coder 1.3B base in its 2023 conversions is such a file. Four expressions:
//!   1. `[\p{P}\$\+<=>\^~\|]+`
//!   2. the GPT-2 expression `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)` (`next_pretoken_starcoder`)
//!   3. `\p{N}+`
//!   4. `[0-9][0-9][0-9]`
//! This is NOT the split the model was trained with (that one is `deepseek-coder` below): it is what the reference engine does with the
//! file, so the token ids can be compared with `/tokenize` of llama-server.
//!
//! `DS_CODER` (`LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_CODER`, files that name `deepseek-coder`): five expressions:
//!   1. `[\r\n]`   2. `\s?\p{L}+`   3. `\s?\p{P}+`   4. `[一-龥ࠀ-一가-퟿]+`   5. `\p{N}`
//!
//! Character classes: `\p{L}` and `\p{N}` are the ones the other pre-tokenizers of this file use (`char::is_alphabetic`,
//! `char::is_numeric`: letter numbers such as U+2167 count as letters here and as numbers in llama.cpp), `\s` is `char::is_whitespace`
//! (llama.cpp also counts U+001C..U+001F), `\p{P}` is the generated table of the encoder (`unicode_tables::PUNCT`, Unicode 17).
//!
//! Planted bugs (`BURITI_PLANT_A74_CODE3=<n>`, read once per process, tests only): 1 the first expression of `DEFAULT` is skipped,
//! 2 its `\p{N}+` is skipped, 3 its `[0-9]{3}` is skipped, 4 the extra symbols `$ + < = > ^ ~ |` are not in its first class,
//! 5 `DS_CODER` does not cut at newlines, 6 `DS_CODER` keeps digit runs together. Ids 7 and up are in `tokenizer.rs` and `model.rs`.

use super::{is_letter, is_number, next_pretoken_starcoder};

/// `Tokenizer::code_pre`: 0 = none of the two.
pub(super) const DEFAULT: u8 = 1;
pub(super) const DS_CODER: u8 = 2;

/// Test plants of round a74 (this file, `tokenizer.rs`, `model.rs`): always false outside tests.
#[allow(unused_variables)]
pub(crate) fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        return *P.get_or_init(|| std::env::var("BURITI_PLANT_A74_CODE3").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n;
    }
    #[cfg(not(test))]
    false
}

/// `\p{P}`.
fn is_punct(c: char) -> bool {
    let u = c as u32;
    crate::native::model::encoder::unicode_tables::PUNCT
        .binary_search_by(|&(lo, hi)| {
            if u < lo {
                std::cmp::Ordering::Greater
            } else if u > hi {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `[\p{P}\$\+<=>\^~\|]`.
fn is_default_punct(c: char) -> bool {
    is_punct(c) || (matches!(c, '$' | '+' | '<' | '=' | '>' | '^' | '~' | '|') && !plant(4))
}

/// `[一-龥ࠀ-一가-퟿]`.
fn is_ds_cjk(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x0800..=0x4E00 | 0xAC00..=0xD7FF)
}

/// Cuts every piece with `matcher` (the next match `(from, to)` at or after `i` inside the piece, or `None`): the matches and the text
/// between them all become pieces, in order.
fn cut(pieces: Vec<(usize, usize)>, chars: &[char], matcher: &dyn Fn(&[char], usize) -> Option<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(pieces.len() + 4);
    for (a, b) in pieces {
        let seg = &chars[a..b];
        let mut i = 0;
        while i < seg.len() {
            match matcher(seg, i) {
                Some((from, to)) if to > from => {
                    if from > i {
                        out.push((a + i, a + from));
                    }
                    out.push((a + from, a + to));
                    i = to;
                }
                _ => {
                    out.push((a + i, b));
                    break;
                }
            }
        }
    }
    out
}

/// `[class]+`: the leftmost run at or after `i`.
fn run_of(seg: &[char], i: usize, class: fn(char) -> bool) -> Option<(usize, usize)> {
    let p = i + seg[i..].iter().position(|&c| class(c))?;
    let mut e = p;
    while e < seg.len() && class(seg[e]) {
        e += 1;
    }
    Some((p, e))
}

/// `[class]`: the leftmost single character at or after `i`.
fn one_of(seg: &[char], i: usize, class: fn(char) -> bool) -> Option<(usize, usize)> {
    seg[i..].iter().position(|&c| class(c)).map(|p| (i + p, i + p + 1))
}

/// `\s?[class]+`: the leftmost match at or after `i` (the optional white space is taken when the class follows it).
fn optional_space_then(seg: &[char], i: usize, class: fn(char) -> bool) -> Option<(usize, usize)> {
    let mut p = i;
    while p < seg.len() {
        let k = if seg[p].is_whitespace() { p + 1 } else { p };
        // with the white space taken (k == p + 1) or with none to take (k == p)
        let from = if k < seg.len() && class(seg[k]) {
            Some(k)
        } else if class(seg[p]) {
            Some(p) // a white space character that is itself in the class (none of the classes used here has one)
        } else {
            None
        };
        if let Some(f) = from {
            let mut e = f;
            while e < seg.len() && class(seg[e]) {
                e += 1;
            }
            return Some((p, e));
        }
        p += 1;
    }
    None
}

/// `[0-9][0-9][0-9]`: the leftmost three ASCII digits at or after `i`.
fn three_ascii_digits(seg: &[char], i: usize) -> Option<(usize, usize)> {
    (i..seg.len().saturating_sub(2)).find(|&p| seg[p..p + 3].iter().all(|c| c.is_ascii_digit())).map(|p| (p, p + 3))
}

/// The GPT-2 expression on every piece, each one on its own (the end of a piece is the end of the text for `(?!\S)`).
fn gpt2(pieces: Vec<(usize, usize)>, chars: &[char]) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(pieces.len() + 4);
    for (a, b) in pieces {
        let seg = &chars[a..b];
        let mut j = 0;
        while j < seg.len() {
            let k = next_pretoken_starcoder(seg, j).clamp(j + 1, seg.len());
            out.push((a + j, a + k));
            j = k;
        }
    }
    out
}

/// The pre-tokens of `chars` with the `default` pre-tokenizer of llama.cpp, as `(from, to)` ranges that cover the text exactly.
pub(super) fn default_pieces(chars: &[char]) -> Vec<(usize, usize)> {
    if chars.is_empty() {
        return Vec::new();
    }
    let mut p = vec![(0usize, chars.len())];
    if !plant(1) {
        p = cut(p, chars, &|s, i| run_of(s, i, is_default_punct));
    }
    p = gpt2(p, chars);
    if !plant(2) {
        p = cut(p, chars, &|s, i| run_of(s, i, is_number));
    }
    if !plant(3) {
        p = cut(p, chars, &three_ascii_digits);
    }
    p
}

/// The pre-tokens of `chars` with the `deepseek-coder` pre-tokenizer of llama.cpp.
pub(super) fn ds_coder_pieces(chars: &[char]) -> Vec<(usize, usize)> {
    if chars.is_empty() {
        return Vec::new();
    }
    let mut p = vec![(0usize, chars.len())];
    if !plant(5) {
        p = cut(p, chars, &|s, i| one_of(s, i, |c| c == '\r' || c == '\n'));
    }
    p = cut(p, chars, &|s, i| optional_space_then(s, i, is_letter));
    p = cut(p, chars, &|s, i| optional_space_then(s, i, is_punct));
    p = cut(p, chars, &|s, i| run_of(s, i, is_ds_cjk));
    if plant(6) {
        p = cut(p, chars, &|s, i| run_of(s, i, is_number));
    } else {
        p = cut(p, chars, &|s, i| one_of(s, i, is_number));
    }
    p
}

/// The pieces of one of the two pre-tokenizers (`kind` is `DEFAULT` or `DS_CODER`).
pub(super) fn pieces(kind: u8, chars: &[char]) -> Vec<(usize, usize)> {
    if kind == DS_CODER {
        ds_coder_pieces(chars)
    } else {
        default_pieces(chars)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(f: fn(&[char]) -> Vec<(usize, usize)>, text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        let p = f(&chars);
        // the pieces cover the text exactly, in order, and none is empty
        let mut at = 0;
        for &(a, b) in &p {
            assert_eq!(a, at, "{text:?}: a gap or an overlap at {a}");
            assert!(b > a, "{text:?}: an empty piece at {a}");
            at = b;
        }
        assert_eq!(at, chars.len(), "{text:?}: the pieces do not reach the end");
        p.iter().map(|&(a, b)| chars[a..b].iter().collect()).collect()
    }

    /// The expected pieces were derived by hand from the four expressions (see the header), not from this code.
    #[test]
    fn a74_code3_default_pretokenizer_is_the_four_expression_cascade() {
        let d = |t: &str| split(default_pieces, t);
        // punctuation is cut out first, so a space never joins the bracket that follows it
        assert_eq!(d("foo(bar)"), ["foo", "(", "bar", ")"]);
        assert_eq!(d("a  (b"), ["a", "  ", "(", "b"]);
        // the apostrophe is punctuation: no contraction survives the first expression
        assert_eq!(d("don't"), ["don", "'", "t"]);
        assert_eq!(d("a_b"), ["a", "_", "b"]);
        // numbers: the space is cut from the run, then the run goes in groups of three ASCII digits from the left
        assert_eq!(d("x = 12345;"), ["x", " ", "=", " ", "123", "45", ";"]);
        assert_eq!(d("x 12"), ["x", " ", "12"]);
        assert_eq!(d("1234567"), ["123", "456", "7"]);
        assert_eq!(d("v1.2.3"), ["v", "1", ".", "2", ".", "3"]);
        // white space: the last space of a run stays with the word, a newline before a word is alone, a tab too
        assert_eq!(d(" hello  world\n"), [" hello", " ", " world", "\n"]);
        assert_eq!(d("\tif x<=1:"), ["\t", "if", " x", "<=", "1", ":"]);
        // the extra symbols of the first class; the backtick is not one of them
        assert_eq!(d("$x+=`y`"), ["$", "x", "+=", "`", "y", "`"]);
        // CJK letters are letters, the ideographic full stop is punctuation
        assert_eq!(d("\u{4F60}\u{597D}\u{3002}x"), ["\u{4F60}\u{597D}", "\u{3002}", "x"]);
        // digits that are not ASCII stay one run (the last expression is ASCII only)
        assert_eq!(d("\u{0661}\u{0662}\u{0663}\u{0664}"), ["\u{0661}\u{0662}\u{0663}\u{0664}"]);
        assert!(d("").is_empty());
    }

    #[test]
    fn a74_code3_default_differs_from_the_plain_gpt2_split_where_it_should() {
        // the same texts through the GPT-2 expression alone: the cascade is not a no-op
        fn whole(c: &[char]) -> Vec<(usize, usize)> {
            gpt2(vec![(0, c.len())], c)
        }
        let plain = |t: &str| split(whole, t);
        assert_eq!(plain("a  (b"), ["a", " ", " (", "b"]);
        assert_eq!(plain("don't"), ["don", "'t"]);
        assert_eq!(plain("x 12"), ["x", " 12"]);
        assert_eq!(plain("1234567"), ["1234567"]);
        assert_eq!(plain("x<=1"), ["x", "<=", "1"]);
    }

    #[test]
    fn a74_code3_deepseek_coder_pretokenizer_is_the_five_expression_cascade() {
        let d = |t: &str| split(ds_coder_pieces, t);
        assert_eq!(d("def f(x):\n  return x1"), ["def", " f", "(", "x", "):", "\n", " ", " return", " x", "1"]);
        // `=` is a symbol, not punctuation: it stays with its spaces; every digit is alone
        assert_eq!(d("a = 10"), ["a", " = ", "1", "0"]);
        // without the first expression `\s?\p{L}+` would take the newline with the word
        assert_eq!(d("x\ny"), ["x", "\n", "y"]);
        assert_eq!(d("x\r\ny"), ["x", "\r", "\n", "y"]);
        // a space joins the punctuation run that follows it
        assert_eq!(d("f (x)"), ["f", " (", "x", ")"]);
        // the fourth expression: a run of its range inside a piece no other expression cut (U+2600 is a symbol)
        assert_eq!(d("=\u{2600}\u{2600}="), ["=", "\u{2600}\u{2600}", "="]);
        assert!(d("").is_empty());
    }

    #[test]
    fn a74_code3_matchers_at_the_edges() {
        let c = |t: &str| t.chars().collect::<Vec<char>>();
        assert_eq!(three_ascii_digits(&c("12"), 0), None);
        assert_eq!(three_ascii_digits(&c("a123"), 0), Some((1, 4)));
        assert_eq!(three_ascii_digits(&c("123456"), 3), Some((3, 6)));
        assert_eq!(three_ascii_digits(&c("123456"), 4), None);
        assert_eq!(optional_space_then(&c("  ab"), 0, is_letter), Some((1, 4)));
        assert_eq!(optional_space_then(&c("ab "), 0, is_letter), Some((0, 2)));
        assert_eq!(optional_space_then(&c("  "), 0, is_letter), None);
        assert_eq!(run_of(&c("ab"), 0, is_number), None);
        assert!(is_punct('_') && is_punct('\'') && is_punct('\u{3002}') && !is_punct('=') && !is_punct('`') && !is_punct('a') && !is_punct(' '));
        assert!(is_default_punct('|') && is_default_punct('~') && is_default_punct('&') && !is_default_punct('`'));
    }
}
