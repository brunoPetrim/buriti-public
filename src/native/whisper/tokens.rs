//! Whisper tokens (A25-WHISPER, wh2): the special-token ids, the language table, id to text (byte-level pieces with
//! partial UTF-8 sequences kept for the next token) and the optional initial-prompt tokeniser.
//!
//! Everything here is a pure function of the vocabulary table (`Vec<Vec<u8>>`, id -> raw bytes, as stored in the
//! whisper.cpp `.bin`) and of `n_vocab`, so the unit tests need no model file.
//!
//! Source of the rules: docs/specs/Whisper-in-Rust.md sections 3.4, 4.5 and 4.6 (read from whisper.cpp, not copied).

use std::collections::HashMap;

/// Test-only planted defects of round a25 (`BURITI_PLANT_A25_WHISPER=<n>`; wh2 uses 10 to 19 and 90 to 99).
/// Never true outside the tests.
#[inline]
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A25_WHISPER").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Planted defects of the ROADMAP item 106 work (`BURITI_PLANT_A26_WHISPER=<n>`, 1 to 19). Never true outside the tests.
#[inline]
pub(crate) fn plant26(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A26_WHISPER").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Planted defects of the rolling history and window rules of round a27 (`BURITI_PLANT_A27_WHHIST=<n>`, 1 to 13). Never true outside
/// the tests.
#[inline]
pub(crate) fn plant27(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_WHHIST").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Planted defects of the sampling and segment-time work of round a27 (`BURITI_PLANT_A27_WH2=<n>`, 1 to 8). Never true outside the
/// tests.
#[inline]
pub(crate) fn plant28(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_WH2").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Planted defects of the timestamp diagnostics of round a27 (`BURITI_PLANT_A27_WH3=<n>`, 1 to 4). Never true outside the tests.
#[inline]
pub(crate) fn plant29(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_WH3").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// The language codes in the order of the language tokens (`g_lang` of whisper.cpp, same as OpenAI `LANGUAGES`);
/// the 100th (`yue`) exists only in the 51866-token vocabularies (large-v3 and turbo).
/// Order checked against `g_lang` of whisper.cpp at commit 5eaee0cc (release b5907) by reading its source: 100 codes, no difference.
pub const LANG_CODES: [&str; 100] = [
    "en", "zh", "de", "es", "ru", "ko", "fr", "ja", "pt", "tr", "pl", "ca", "nl", "ar", "sv", "it", "id", "hi", "fi",
    "vi", "he", "uk", "el", "ms", "cs", "ro", "da", "hu", "ta", "no", "th", "ur", "hr", "bg", "lt", "la", "mi", "ml",
    "cy", "sk", "te", "fa", "lv", "bn", "sr", "az", "sl", "kn", "et", "mk", "br", "eu", "is", "hy", "ne", "mn", "bs",
    "kk", "sq", "sw", "gl", "mr", "pa", "si", "km", "sn", "yo", "so", "af", "oc", "ka", "be", "tg", "sd", "gu", "am",
    "yi", "lo", "uz", "fo", "ht", "ps", "tk", "nn", "mt", "sa", "lb", "my", "bo", "tl", "mg", "as", "tt", "haw", "ln",
    "ha", "ba", "jw", "su", "yue",
];

/// The special-token ids of a multilingual vocabulary (spec 3.4). All derived from `n_vocab` alone.
#[derive(Debug, Clone, PartialEq)]
pub struct Specials {
    pub n_vocab: usize,
    pub eot: u32,
    pub sot: u32,
    /// Number of language tokens (99 for n_vocab 51865, 100 for 51866).
    pub n_lang: usize,
    pub translate: u32,
    pub transcribe: u32,
    /// tinydiarize speaker turn (never produced; suppressed)
    pub solm: u32,
    /// `<|startofprev|>`
    pub prev: u32,
    /// `<|nospeech|>`
    pub nosp: u32,
    /// `<|notimestamps|>`
    pub not: u32,
    /// `<|0.00|>`, the first timestamp
    pub beg: u32,
}

impl Specials {
    pub fn new(n_vocab: usize) -> Result<Specials, String> {
        // multilingual models only: 51865 (99 languages) or more (51866 = 100 languages)
        if n_vocab < 51865 || n_vocab > 51865 + 64 {
            return Err(format!("unsupported Whisper vocabulary size {n_vocab} (multilingual models only)"));
        }
        let n_lang = n_vocab - 51765 - 1;
        let dt = (n_lang - 98) as u32; // 1 for 99 languages, 2 for 100
        Ok(Specials {
            n_vocab,
            eot: 50257,
            sot: 50258,
            n_lang,
            translate: 50357 + dt,
            transcribe: 50358 + dt,
            solm: 50359 + dt,
            prev: 50360 + dt,
            nosp: 50361 + dt,
            not: 50362 + dt,
            beg: 50363 + dt,
        })
    }

    /// Id of the language token for language index `i` (`sot + 1 + i`).
    pub fn lang_token(&self, i: usize) -> u32 {
        self.sot + 1 + i as u32
    }

    /// Language index of a code, only among the languages of this vocabulary.
    pub fn lang_id(&self, code: &str) -> Option<usize> {
        let c = code.trim().to_ascii_lowercase();
        LANG_CODES.iter().take(self.n_lang).position(|&l| l == c)
    }

    /// Number of timestamp tokens (`<|0.00|>` to `<|30.00|>` = 1501).
    pub fn n_timestamps(&self) -> usize {
        self.n_vocab - self.beg as usize
    }
}

/// Seconds of one timestamp unit.
pub const TS_STEP_S: f32 = 0.02;

/// Raw bytes of a text token; empty for the special ids (>= eot), the timestamps and ids missing from the table.
pub fn token_bytes<'a>(vocab: &'a [Vec<u8>], sp: &Specials, id: u32) -> &'a [u8] {
    if id >= sp.eot {
        return &[];
    }
    vocab.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
}

/// Accumulates token bytes and hands out only complete UTF-8 text; an unfinished character waits for the next token.
#[derive(Default)]
pub struct TextStream {
    buf: Vec<u8>,
}

impl TextStream {
    pub fn new() -> TextStream {
        TextStream { buf: Vec::new() }
    }

    /// Bytes of an unfinished character being held.
    pub fn pending(&self) -> usize {
        self.buf.len()
    }

    pub fn push(&mut self, bytes: &[u8]) -> String {
        if plant(92) {
            // planted: every token decoded on its own (a split character becomes U+FFFD)
            return String::from_utf8_lossy(bytes).into_owned();
        }
        self.buf.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.buf) {
                Ok(s) => {
                    out.push_str(s);
                    self.buf.clear();
                    break;
                }
                Err(e) => {
                    let v = e.valid_up_to();
                    out.push_str(std::str::from_utf8(&self.buf[..v]).unwrap_or(""));
                    match e.error_len() {
                        Some(n) => {
                            out.push('\u{FFFD}');
                            self.buf.drain(..v + n);
                        }
                        None => {
                            self.buf.drain(..v); // incomplete sequence: wait for more bytes
                            break;
                        }
                    }
                }
            }
        }
        out
    }

    /// End of a segment: whatever is still held is flushed lossily.
    pub fn finish(&mut self) -> String {
        if self.buf.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.buf).into_owned();
        self.buf.clear();
        s
    }
}

/// Text of a run of token ids (specials and timestamps contribute nothing).
pub fn tokens_to_text(vocab: &[Vec<u8>], sp: &Specials, ids: &[u32]) -> String {
    let mut st = TextStream::new();
    let mut out = String::new();
    for &id in ids {
        out.push_str(&st.push(token_bytes(vocab, sp, id)));
    }
    out.push_str(&st.finish());
    out
}

/// Id of the single-space token (suppressed at the first generated token together with `eot`).
pub fn space_token(vocab: &[Vec<u8>], sp: &Specials) -> Option<u32> {
    vocab.iter().take(sp.eot as usize).position(|b| b.as_slice() == b" ").map(|i| i as u32)
}

// ---------------------------------------------------------------- initial prompt tokeniser

#[inline]
fn is_space(b: u8) -> bool {
    matches!(b, b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c)
}
#[inline]
fn is_alpha(b: u8) -> bool {
    b.is_ascii_alphabetic()
}
#[inline]
fn is_digit(b: u8) -> bool {
    b.is_ascii_digit()
}

/// Splits like whisper.cpp's regex
/// `'s|'t|'re|'ve|'m|'ll|'d| ?[[:alpha:]]+| ?[[:digit:]]+| ?[^\s[:alpha:][:digit:]]+|\s+(?!\S)|\s+`
/// with ASCII classes over BYTES (a byte >= 0x80 is "other", as in `std::regex` on `std::string`; not "improved" on
/// purpose, parity with the reference matters more).
pub fn split_words(text: &[u8]) -> Vec<&[u8]> {
    let n = text.len();
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        // 1. contractions
        let rest = &text[i..];
        let mut took = 0;
        if rest[0] == b'\'' {
            for pat in [&b"'s"[..], b"'t", b"'re", b"'ve", b"'m", b"'ll", b"'d"] {
                if rest.starts_with(pat) {
                    took = pat.len();
                    break;
                }
            }
        }
        if took == 0 {
            let lead = usize::from(rest[0] == b' ');
            let body = &rest[lead..];
            let run = |f: fn(u8) -> bool| body.iter().take_while(|&&b| f(b)).count();
            let a = run(is_alpha);
            let d = run(is_digit);
            let o = run(|b| !is_space(b) && !is_alpha(b) && !is_digit(b));
            if a > 0 {
                took = lead + a;
            } else if d > 0 {
                took = lead + d;
            } else if o > 0 {
                took = lead + o;
            }
        }
        if took == 0 {
            // whitespace run: `\s+(?!\S)` takes all of it unless a non-space follows, then all but the last one;
            // a lone whitespace before a non-space falls to `\s+` (one character).
            let ws = rest.iter().take_while(|&&b| is_space(b)).count();
            took = if i + ws >= n {
                ws
            } else if ws > 1 {
                ws - 1
            } else {
                1
            };
        }
        out.push(&text[i..i + took]);
        i += took;
    }
    out
}

/// Greedy longest-match tokenisation of the optional initial prompt, as whisper.cpp does (no merges exist in the
/// `.bin`): per word, at each position the longest table entry that fits; a byte that matches nothing is skipped.
/// Special ids (>= eot) are never produced from text.
pub fn encode_prompt(vocab: &[Vec<u8>], sp: &Specials, text: &str) -> Vec<u32> {
    let mut map: HashMap<&[u8], u32> = HashMap::new();
    for (id, b) in vocab.iter().enumerate().take(sp.eot as usize) {
        if !b.is_empty() {
            map.insert(b.as_slice(), id as u32); // a later id overwrites an earlier one, as the std::map does
        }
    }
    let mut ids = Vec::new();
    for w in split_words(text.as_bytes()) {
        let mut i = 0;
        while i < w.len() {
            let mut j = w.len();
            let mut found = false;
            if plant(95) {
                // planted: shortest match instead of the longest
                for k in (i + 1)..=w.len() {
                    if let Some(&id) = map.get(&w[i..k]) {
                        ids.push(id);
                        i = k;
                        found = true;
                        break;
                    }
                }
                if !found {
                    i += 1;
                }
                continue;
            }
            while j > i {
                if let Some(&id) = map.get(&w[i..j]) {
                    ids.push(id);
                    i = j;
                    found = true;
                    break;
                }
                j -= 1;
            }
            if !found {
                i += 1;
            }
        }
    }
    ids
}

#[cfg(test)]
mod tests {
    use super::*;

    fn toy_vocab() -> Vec<Vec<u8>> {
        // ids 0..: single bytes for a small alphabet, then multi-byte pieces
        let mut v: Vec<Vec<u8>> = Vec::new();
        for b in b" abcdehilnorstuw,.!'" {
            v.push(vec![*b]);
        }
        let n = v.len();
        v.push(b" he".to_vec()); // n
        v.push(b" hello".to_vec()); // n+1
        v.push(b"llo".to_vec()); // n+2
        v.push("\u{e9}".as_bytes()[..1].to_vec()); // first byte of e-acute
        v.push("\u{e9}".as_bytes()[1..].to_vec()); // second byte
        v
    }

    #[test]
    fn specials_for_both_vocabularies() {
        let a = Specials::new(51865).unwrap();
        assert_eq!((a.eot, a.sot, a.n_lang), (50257, 50258, 99));
        assert_eq!((a.translate, a.transcribe, a.solm, a.prev, a.nosp, a.not, a.beg), (50358, 50359, 50360, 50361, 50362, 50363, 50364));
        assert_eq!(a.n_timestamps(), 1501);
        assert_eq!(a.lang_token(0), 50259);
        assert_eq!(a.lang_token(98), 50357);
        let b = Specials::new(51866).unwrap();
        assert_eq!(b.n_lang, 100);
        assert_eq!((b.translate, b.transcribe, b.prev, b.nosp, b.not, b.beg), (50359, 50360, 50362, 50363, 50364, 50365));
        assert_eq!(b.n_timestamps(), 1501);
        assert_eq!(b.lang_token(99), 50358);
        assert!(Specials::new(51864).is_err(), "English-only vocabularies are refused");
        assert!(Specials::new(100).is_err());
    }

    #[test]
    fn language_table() {
        assert_eq!(LANG_CODES.len(), 100);
        let a = Specials::new(51865).unwrap();
        assert_eq!(a.lang_id("pt"), Some(8));
        assert_eq!(a.lang_id("EN"), Some(0));
        assert_eq!(a.lang_id("zh"), Some(1));
        assert_eq!(a.lang_id("su"), Some(98));
        assert_eq!(a.lang_id("yue"), None, "yue exists only with 100 languages");
        assert_eq!(a.lang_id("xx"), None);
        let b = Specials::new(51866).unwrap();
        assert_eq!(b.lang_id("yue"), Some(99));
        // no duplicates
        let mut s: Vec<&str> = LANG_CODES.to_vec();
        s.sort();
        s.dedup();
        assert_eq!(s.len(), 100);
    }

    #[test]
    fn utf8_split_across_tokens() {
        let v = toy_vocab();
        let sp = Specials::new(51865).unwrap();
        let n = v.len() as u32;
        let (b1, b2) = (n - 2, n - 1);
        let mut st = TextStream::new();
        assert_eq!(st.push(token_bytes(&v, &sp, b1)), "", "half a character is held");
        assert_eq!(st.pending(), 1);
        assert_eq!(st.push(token_bytes(&v, &sp, b2)), "\u{e9}");
        assert_eq!(st.pending(), 0);
        assert_eq!(tokens_to_text(&v, &sp, &[1, b1, b2, 2]), "a\u{e9}b");
        // an unfinished character at the end of a segment is flushed lossily, not lost
        assert_eq!(tokens_to_text(&v, &sp, &[1, b1]), "a\u{fffd}");
    }

    #[test]
    fn specials_and_timestamps_give_no_text() {
        let v = toy_vocab();
        let sp = Specials::new(51865).unwrap();
        assert_eq!(tokens_to_text(&v, &sp, &[sp.sot, sp.beg, 1, sp.beg + 5, sp.eot, sp.not]), "a");
        assert!(token_bytes(&v, &sp, 9999).is_empty(), "an id missing from the table is empty, not a panic");
    }

    #[test]
    fn space_token_lookup() {
        let v = toy_vocab();
        let sp = Specials::new(51865).unwrap();
        assert_eq!(space_token(&v, &sp), Some(0));
    }

    #[test]
    fn split_words_follows_the_regex() {
        let s = |t: &str| split_words(t.as_bytes()).iter().map(|w| String::from_utf8_lossy(w).into_owned()).collect::<Vec<_>>();
        assert_eq!(s("Hello world"), vec!["Hello", " world"]);
        assert_eq!(s("don't stop"), vec!["don", "'t", " stop"]);
        assert_eq!(s("a1b2"), vec!["a", "1", "b", "2"]);
        assert_eq!(s("hi, you!"), vec!["hi", ",", " you", "!"]);
        assert_eq!(s("a  b"), vec!["a", " ", " b"], "two spaces: all but the last, then the last with the word");
        assert_eq!(s("a   "), vec!["a", "   "], "trailing whitespace is one piece");
        assert_eq!(s("a\nb"), vec!["a", "\n", "b"]);
        // bytes >= 0x80 are "other" (std::regex on a std::string), a run of them stays together
        assert_eq!(s("ol\u{e1}"), vec!["ol", "\u{e1}"]);
        assert!(split_words(b"").is_empty());
        // the pieces always rebuild the text
        let t = "It's 3 o'clock,  we'll go -- ok?\n\nYes.";
        assert_eq!(s(t).concat(), t);
    }

    #[test]
    fn encode_prompt_is_greedy_longest_match() {
        let v = toy_vocab();
        let sp = Specials::new(51865).unwrap();
        let n = v.len() as u32 - 5; // id of " he"
        // " hello" is in the table as one piece
        assert_eq!(encode_prompt(&v, &sp, "hello"), vec![v.iter().position(|b| b == b"h").unwrap() as u32,
            v.iter().position(|b| b == b"e").unwrap() as u32, n + 2]);
        assert_eq!(encode_prompt(&v, &sp, " hello"), vec![n + 1], "longest match wins over ' he'");
        // an unknown byte is skipped, the rest is kept
        let x = encode_prompt(&v, &sp, "a#b");
        assert_eq!(x, vec![1, 2]);
        // special ids are never produced from text
        let mut v2 = toy_vocab();
        while v2.len() <= 50258 {
            v2.push(Vec::new());
        }
        v2[50258] = b"<|startoftranscript|>".to_vec();
        assert!(encode_prompt(&v2, &sp, "<|startoftranscript|>").iter().all(|&i| i < sp.eot));
        assert!(encode_prompt(&v, &sp, "").is_empty());
    }
}
