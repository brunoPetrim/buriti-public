//! The "deepseek-llm" pre-tokenizer (llama.cpp `LLAMA_VOCAB_PRE_TYPE_DEEPSEEK_LLM`, the `pre_tokenizer` Sequence of the DeepSeek-V2
//! `tokenizer.json`): six regular expressions applied one after the other; each one cuts EVERY piece the previous ones left into
//! its matches and the text between them. In order:
//!   1. `[\r\n]`
//!   2. `\s?[A-Za-z...]+` (the Latin, Greek, Cyrillic... letters of the list below, copied from the `tokenizer.json`)
//!   3. `\s?[!-/:-~！-／：-～‘-‟　-。]+`
//!   4. `\s+$` (trailing white space of a piece)
//!   5. `[一-龥ࠀ-一가-퟿]+`
//!   6. `\p{N}+`
//! (the Hugging Face file splits digits one by one instead of in runs; the vocabulary has no merge between two digits, so the ids are the
//! same). Hand-written matchers (no regex engine): the tests compare them with `tools/ds2-tokref.js`, which applies the real
//! expressions with the JavaScript engine. `\s` is Unicode White_Space.

/// Ranges of the letter class of expression 2 (code points, inclusive), generated from the class string of the DeepSeek `tokenizer.json`.
pub(crate) const LETTERS: [(u32, u32); 87] = [
    (0x41, 0x5A), (0x61, 0x7A), (0xB5, 0xB5), (0xC0, 0xD6), (0xD8, 0xF6), (0xF8, 0x1BA),
    (0x1BC, 0x1BF), (0x1C4, 0x293), (0x295, 0x2AF), (0x370, 0x373), (0x376, 0x376), (0x377, 0x377),
    (0x37B, 0x37D), (0x37F, 0x37F), (0x386, 0x386), (0x388, 0x38A), (0x38C, 0x38C), (0x38E, 0x3A1),
    (0x3A3, 0x3F5), (0x3F7, 0x481), (0x48A, 0x52F), (0x531, 0x556), (0x10A0, 0x10C5), (0x13A0, 0x13F5),
    (0x13F8, 0x13FD), (0x1C90, 0x1CBA), (0x1CBD, 0x1CBF), (0x1D00, 0x1D2B), (0x1D6B, 0x1D77), (0x1D79, 0x1D9A),
    (0x1E00, 0x1F15), (0x1F18, 0x1F1D), (0x1F20, 0x1F45), (0x1F48, 0x1F4D), (0x1F50, 0x1F57), (0x1F59, 0x1F59),
    (0x1F5B, 0x1F5B), (0x1F5D, 0x1F5D), (0x1F5F, 0x1F7D), (0x1F80, 0x1FB4), (0x1FB6, 0x1FBC), (0x1FBE, 0x1FBE),
    (0x1FC2, 0x1FC4), (0x1FC6, 0x1FCC), (0x1FD0, 0x1FD3), (0x1FD6, 0x1FDB), (0x1FE0, 0x1FEC), (0x1FF2, 0x1FF4),
    (0x1FF6, 0x1FFC), (0x2102, 0x2102), (0x2107, 0x2107), (0x210A, 0x2113), (0x2115, 0x2115), (0x2119, 0x211D),
    (0x2124, 0x2124), (0x2126, 0x2126), (0x2128, 0x2128), (0x212A, 0x212D), (0x212F, 0x2134), (0x2139, 0x2139),
    (0x213C, 0x213F), (0x2145, 0x2149), (0x214E, 0x214E), (0x2183, 0x2183), (0x2184, 0x2184), (0x2C00, 0x2C7B),
    (0x2C7E, 0x2CE4), (0x2CEB, 0x2CEE), (0x2CF2, 0x2CF2), (0x2CF3, 0x2CF3), (0xA640, 0xA66D), (0xA680, 0xA69B),
    (0xA722, 0xA76F), (0xA771, 0xA787), (0xA78B, 0xA78E), (0xAB70, 0xABBF), (0xFB00, 0xFB06), (0xFB13, 0xFB17),
    (0xFF21, 0xFF3A), (0xFF41, 0xFF5A), (0x10400, 0x1044F), (0x104B0, 0x104D3), (0x104D8, 0x104FB), (0x10C80, 0x10CB2),
    (0x10CC0, 0x10CF2), (0x118A0, 0x118DF), (0x1E900, 0x1E943),
];

fn in_ranges(c: char, r: &[(u32, u32)]) -> bool {
    let c = c as u32;
    r.iter().any(|&(lo, hi)| c >= lo && c <= hi)
}

fn is_letter(c: char) -> bool {
    // the ASCII fast path first; the table is sorted by code point
    let u = c as u32;
    if u < 0x80 {
        return c.is_ascii_alphabetic();
    }
    in_ranges(c, &LETTERS)
}

fn is_punct(c: char) -> bool {
    in_ranges(c, &[(0x21, 0x2F), (0x3A, 0x7E), (0xFF01, 0xFF0F), (0xFF1A, 0xFF5E), (0x2018, 0x201F), (0x3000, 0x3002)])
}

fn is_cjk(c: char) -> bool {
    in_ranges(c, &[(0x4E00, 0x9FA5), (0x0800, 0x4E00), (0xAC00, 0xD7FF)])
}

fn is_number(c: char) -> bool {
    // Unicode category N (Nd, Nl, No): the std library has `is_numeric`, which is exactly these three
    c.is_numeric()
}

/// Cuts every piece of `pieces` with `matcher` (which returns the next match `(from, to)` at or after `i` inside the piece, or None).
fn cut(pieces: Vec<(usize, usize)>, chars: &[char], matcher: &dyn Fn(&[char], usize) -> Option<(usize, usize)>) -> Vec<(usize, usize)> {
    let mut out = Vec::with_capacity(pieces.len() + 4);
    for (a, b) in pieces {
        let seg = &chars[a..b];
        let mut i = 0;
        while i < seg.len() {
            match matcher(seg, i) {
                Some((from, to)) => {
                    if from > i {
                        out.push((a + i, a + from));
                    }
                    out.push((a + from, a + to));
                    i = to;
                }
                None => {
                    out.push((a + i, b));
                    break;
                }
            }
        }
    }
    out
}

/// `\s?[class]+`: the leftmost match at or after `i`.
fn optional_space_then(seg: &[char], i: usize, class: fn(char) -> bool) -> Option<(usize, usize)> {
    let mut p = i;
    while p < seg.len() {
        // greedy `\s?` first
        let (start, k) = if seg[p].is_whitespace() { (p, p + 1) } else { (p, p) };
        if k < seg.len() && class(seg[k]) {
            let mut e = k;
            while e < seg.len() && class(seg[e]) {
                e += 1;
            }
            return Some((start, e));
        }
        // `\s?` taking nothing (only when the first character is itself in the class: covered above with k == p)
        if start != k && class(seg[p]) {
            let mut e = p;
            while e < seg.len() && class(seg[e]) {
                e += 1;
            }
            return Some((p, e));
        }
        p += 1;
    }
    None
}

fn run_of(seg: &[char], i: usize, class: fn(char) -> bool) -> Option<(usize, usize)> {
    let mut p = i;
    while p < seg.len() && !class(seg[p]) {
        p += 1;
    }
    if p == seg.len() {
        return None;
    }
    let mut e = p;
    while e < seg.len() && class(seg[e]) {
        e += 1;
    }
    Some((p, e))
}

/// The pre-tokens of `chars` as `(from, to)` ranges, in order, covering the text exactly.
pub(crate) fn split(chars: &[char]) -> Vec<(usize, usize)> {
    if chars.is_empty() {
        return Vec::new();
    }
    let mut pieces = vec![(0usize, chars.len())];
    // test-only: SKIP names one expression (1..=6) to leave out, so a test can show the fixture notices each of them
    if !skipped(1) {
        pieces = cut(pieces, chars, &|s, i| s[i..].iter().position(|&c| c == '\r' || c == '\n').map(|p| (i + p, i + p + 1)));
    }
    if !skipped(2) {
        pieces = cut(pieces, chars, &|s, i| optional_space_then(s, i, is_letter));
    }
    if !skipped(3) {
        pieces = cut(pieces, chars, &|s, i| optional_space_then(s, i, is_punct));
    }
    // `\s+$`: the trailing white-space run of the piece, if the piece ends with white space
    if !skipped(4) {
        pieces = cut(pieces, chars, &|s, i| {
            let mut p = s.len();
            while p > i && s[p - 1].is_whitespace() {
                p -= 1;
            }
            (p < s.len()).then_some((p, s.len()))
        });
    }
    if !skipped(5) {
        pieces = cut(pieces, chars, &|s, i| run_of(s, i, is_cjk));
    }
    if !skipped(6) {
        pieces = cut(pieces, chars, &|s, i| run_of(s, i, is_number));
    }
    pieces
}

#[cfg(test)]
thread_local! {
    pub(crate) static SKIP: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}
#[cfg(test)]
fn skipped(n: u32) -> bool {
    SKIP.with(|c| c.get()) == n
}
#[cfg(not(test))]
#[inline(always)]
fn skipped(_n: u32) -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pieces(text: &str) -> Vec<String> {
        let chars: Vec<char> = text.chars().collect();
        split(&chars).into_iter().map(|(a, b)| chars[a..b].iter().collect()).collect()
    }

    fn fixture() -> Vec<(String, Vec<String>)> {
        let j: serde_json::Value = serde_json::from_str(include_str!("../../../tools/fixtures/ds2-pretok.json")).unwrap();
        j.as_array()
            .unwrap()
            .iter()
            .map(|c| (c["text"].as_str().unwrap().to_string(), c["pieces"].as_array().unwrap().iter().map(|p| p.as_str().unwrap().to_string()).collect()))
            .collect()
    }

    /// The pieces equal those of the JavaScript regex engine on the real expressions (`tools/ds2-tokref.js`), for 35 texts.
    /// The skip loop is the planted-bug check: leaving out any one of the six expressions must change at least one case.
    #[test]
    fn matches_the_javascript_reference_and_every_expression_matters() {
        let cases = fixture();
        assert!(cases.len() >= 30);
        SKIP.with(|c| c.set(0));
        for (text, want) in &cases {
            assert_eq!(&pieces(text), want, "text {text:?}");
        }
        for k in 1..=6u32 {
            SKIP.with(|c| c.set(k));
            let changed = cases.iter().any(|(text, want)| &pieces(text) != want);
            SKIP.with(|c| c.set(0));
            assert!(changed, "leaving out expression {k} changed nothing: the fixture does not cover it");
        }
    }

    #[test]
    fn splits_like_the_deepseek_expressions() {
        SKIP.with(|c| c.set(0));
        assert_eq!(pieces("Hello world"), ["Hello", " world"]);
        assert_eq!(pieces("a\nb"), ["a", "\n", "b"]);
        assert_eq!(pieces("x = 12;"), ["x", " =", " ", "12", ";"]);
        assert_eq!(pieces("trailing   "), ["trailing", "   "]);
        assert_eq!(pieces("你好 world"), ["你好", " world"]);
        assert_eq!(pieces("1234 5"), ["1234", " ", "5"]);
        assert_eq!(pieces(""), Vec::<String>::new());
        // the pieces always cover the text exactly
        for t in ["  leading", "a  b", "end \n next", "日本語のテキスト!", "tab\tsep", "ñandú, 3.14"] {
            assert_eq!(pieces(t).concat(), t);
        }
    }
}
