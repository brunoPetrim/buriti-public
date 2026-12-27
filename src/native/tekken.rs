//! Mistral's "tekken" pre-tokenizer (Mistral Nemo, Mistral Small 24B), as llama.cpp b12606 applies it
//! (`LLAMA_VOCAB_PRE_TYPE_TEKKEN` in `src/llama-vocab.cpp`), without a regex engine. The pattern is
//!
//!   [^\r\n\p{L}\p{N}]?U*L+ | [^\r\n\p{L}\p{N}]?U+L* | \p{N} | ?[^\s\p{L}\p{N}]+[\r\n/]* | \s*[\r\n]+ | \s+(?!\S) | \s+
//!
//! where U is "a letter or mark that is not a-z" and L is "a letter or mark that is not A-Z" (so every non-ASCII letter
//! or mark is both). Marks count as part of a word, so the Unicode category table in `ucat.rs` is needed. (D94)

use super::ucat::{category, LETTER, MARK, NUMBER};

fn is_word(c: char) -> bool {
    matches!(category(c), LETTER | MARK)
}
fn upper_like(c: char) -> bool {
    is_word(c) && !c.is_ascii_lowercase()
}
fn lower_like(c: char) -> bool {
    is_word(c) && !c.is_ascii_uppercase()
}
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}

/// The same for the `tekken-num3` pattern (Mistral 5): a run of digits is cut in groups of three counted from the RIGHT (`1234567` = `1`, `234`, `567`).
pub(crate) fn next_pretoken_num3(c: &[char], i: usize) -> usize {
    if category(c[i]) != NUMBER {
        return next_pretoken(c, i);
    }
    let run = c[i..].iter().take_while(|&&x| category(x) == NUMBER).count();
    i + if run % 3 == 0 { 3 } else { run % 3 }
}

/// End (exclusive) of the pre-token that starts at `i`.
pub(crate) fn next_pretoken(c: &[char], i: usize) -> usize {
    let n = c.len();
    let ch = c[i];
    let run = |from: usize, pred: &dyn Fn(char) -> bool| c[from..].iter().take_while(|&&x| pred(x)).count();

    // the optional prefix of the two word alternatives: with it first (greedy `?`), then without
    let prefix_ok = !is_nl(ch) && !matches!(category(ch), LETTER | NUMBER);
    let starts = if prefix_ok { [Some(i + 1), Some(i)] } else { [Some(i), None] };

    // U*L+ : U* is greedy but gives characters back until L+ can match
    for s in starts.into_iter().flatten() {
        let u = run(s, &upper_like);
        for k in (0..=u).rev() {
            let l = run(s + k, &lower_like);
            if l >= 1 {
                return s + k + l;
            }
        }
    }
    // U+L*
    for s in starts.into_iter().flatten() {
        let u = run(s, &upper_like);
        if u >= 1 {
            return s + u + run(s + u, &lower_like);
        }
    }

    // \p{N}
    if category(ch) == NUMBER {
        return i + 1;
    }

    //  ?[^\s\p{L}\p{N}]+[\r\n/]*
    let j = if ch == ' ' { i + 1 } else { i };
    let punct = run(j, &|x| !x.is_whitespace() && !matches!(category(x), LETTER | NUMBER));
    if punct >= 1 {
        let k = j + punct;
        return k + run(k, &|x| is_nl(x) || x == '/');
    }

    // \s*[\r\n]+ | \s+(?!\S) | \s+
    let ws = i + run(i, &|x: char| x.is_whitespace());
    if ws > i {
        if let Some(m) = (i..ws).rev().find(|&m| is_nl(c[m])) {
            return m + 1;
        }
        return if ws < n && ws - i > 1 { ws - 1 } else { ws };
    }
    i + 1
}

#[cfg(test)]
mod tests {
    use super::*;

    fn split(s: &str) -> Vec<String> {
        let c: Vec<char> = s.chars().collect();
        let mut i = 0;
        let mut out = Vec::new();
        while i < c.len() {
            let k = next_pretoken(&c, i);
            assert!(k > i && k <= c.len(), "pre-tokenizer did not advance at {i} in {s:?}");
            out.push(c[i..k].iter().collect());
            i = k;
        }
        out
    }

    #[test]
    fn a66_num3_groups_digits_from_the_right() {
        let cut = |s: &str| {
            let c: Vec<char> = s.chars().collect();
            let (mut i, mut out) = (0, Vec::new());
            while i < c.len() {
                let k = next_pretoken_num3(&c, i);
                out.push(c[i..k].iter().collect::<String>());
                i = k;
            }
            out
        };
        assert_eq!(cut("1"), ["1"]);
        assert_eq!(cut("123"), ["123"]);
        assert_eq!(cut("1234567"), ["1", "234", "567"]);
        assert_eq!(cut("in 12345, x"), ["in", " ", "12", "345", ",", " x"]);
        assert_eq!(cut("3.1415"), ["3", ".", "1", "415"]);
    }

    #[test]
    fn tekken_rules() {
        // single digits, words with their leading space, no contraction rule (the apostrophe is the word's prefix)
        assert_eq!(split("Hello, world 123!"), ["Hello", ",", " world", " ", "1", "2", "3", "!"]);
        assert_eq!(split("don't we'll"), ["don", "'t", " we", "'ll"]);
        // camelCase and upper-case runs
        assert_eq!(split("camelCase HTTPServer ABC DEFg"), ["camel", "Case", " HTTPServer", " ABC", " DEFg"]);
        assert_eq!(split("HTTP2"), ["HTTP", "2"]);
        // punctuation keeps trailing line breaks and slashes; spaces before a word stay except the last one
        assert_eq!(split("a = b;\n    return"), ["a", " =", " b", ";\n", "   ", " return"]);
        assert_eq!(split("// x://y"), ["//", " x", "://", "y"]);
        assert_eq!(split("line1\r\n\r\nline2  "), ["line", "1", "\r\n\r\n", "line", "2", "  "]);
        assert_eq!(split("a  \n  b"), ["a", "  \n", " ", " b"]);
        // non-ASCII letters are both U and L; combining marks stay inside the word (Hindi vowel signs and virama,
        // a decomposed accent), which Rust's `is_alphabetic` alone would get wrong
        assert_eq!(split("Ação École"), ["Ação", " École"]);
        // the regex really does this: U*L+ backtracks until the non-ASCII capital serves as L+, and the ASCII ones start over
        assert_eq!(split("ÉCOLE"), ["É", "COLE"]);
        assert_eq!(split("हिन्दी भाषा"), ["हिन्दी", " भाषा"]);
        assert_eq!(split("cafe\u{301}!"), ["cafe\u{301}", "!"]);
        assert_eq!(split("中文 😀"), ["中文", " 😀"]);
    }

    /// Every character is consumed exactly once, whatever the mix.
    #[test]
    fn tekken_covers_every_input() {
        let alphabet = ['a', 'B', ' ', '\n', '\r', '\t', '1', '.', '/', '\'', 'é', '\u{301}', '中', '😀', '\u{a0}', '_'];
        let mut x = 7u64;
        for len in 1..200 {
            let s: String = (0..len % 23 + 1)
                .map(|_| {
                    x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                    alphabet[(x >> 40) as usize % alphabet.len()]
                })
                .collect();
            assert_eq!(split(&s).concat(), s);
        }
    }
}
