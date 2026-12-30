//! Mandarin Chinese for Kokoro-82M v1.1-zh (a72): text -> words -> pinyin with tones -> the symbols the model was trained on.
//!
//! The front end of the maker is misaki (`ZHG2P(version='1.1')`, Apache 2.0, revision fba1236595f2d2bf21d414ba6e57d25256afada3): cn2an for the numbers, jieba
//! for the words, pypinyin for the readings, then the tone changes and the symbols of `zh_frontend.py`, which come from PaddleSpeech. This is a rewrite
//! of that chain in Rust, read from the sources (nothing of it was run). The parts: `zh_norm` (numbers and punctuation), `zh_dict` (words and
//! readings, from files downloaded with the voice), `zh_sandhi` (tone changes, erhua), `zh_symbols` (the table).
//!
//! Where it differs from the maker's:
//! - the phrase readings are `pinyin.txt` of phrase-pinyin-data (47 thousand phrases, MIT). misaki loads `large_pinyin.txt` of the same project, which
//!   contains CC-CEDICT (CC BY-SA): not used, so a rare phrase with an unusual reading can come out different;
//! - words that are not in the dictionary (names) are said character by character: jieba guesses them with a hidden Markov model;
//! - numbers follow Paddle's rules for dates, times, phones, units and percent; misaki reads each number as a cardinal;
//! - English words use Buriti's own English front end with the dictionary of the American voices.
//!
//! NOT COVERED: traditional characters are read one by one from the character table (most words of the dictionary are simplified); Cantonese; a
//! number of a chapter or a line in classical text. No native speaker has judged the result.
//!
//! Planted defects (tests only, `BURITI_PLANT_A72_KZH=<n>`): 1 to 4 and 12 in `zh_sandhi`, 5, 11 and 18 in `zh_dict`, 6 and 7 in `zh_symbols`, 9, 10 and 15 in
//! `zh_norm`, 8 and 16 here, 13 and 17 in `audiogen/split.rs` and `audiogen/engine.rs`, 14 in `audiogen/kokoro.rs`.

use std::path::Path;

use super::zh_dict::ZhDict;
use super::zh_norm;
use super::zh_sandhi::{self, is_x, Tok};
use super::zh_symbols::{symbols, UNKNOWN};
use super::{g2p_text_en, to_model_symbols_en, EnDict, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// True when the planted defect `n` is on (read once per process). Outside the tests it is always false and disappears.
#[cfg(test)]
#[inline]
pub(crate) fn plant_kzh(n: u32) -> bool {
    static V: std::sync::OnceLock<u32> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A72_KZH").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n
}
#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant_kzh(_n: u32) -> bool {
    false
}

/// `ZHFrontend.punc`.
const PUNCTUATION: &str = ";:,.!?—…\"()“”";

/// The dictionaries of the voice folder.
pub struct ZhFront {
    zh: ZhDict,
    en: EnDict,
}

impl ZhFront {
    /// Reads the three Chinese files (`zh_dict`) and the English dictionary `cmu_misaki_us.json` of the folder.
    pub fn load(dir: &Path) -> Result<ZhFront, String> {
        Ok(ZhFront { zh: ZhDict::load(dir)?, en: EnDict::load(&dir.join("cmu_misaki_us.json"))? })
    }

    #[cfg(test)]
    pub(crate) fn from_parts(zh: ZhDict, en: EnDict) -> ZhFront {
        ZhFront { zh, en }
    }

    /// The symbols of a text: `ㄋㄧ2ㄏㄠ3, ㄕ十4ㄐㄝ4.` (words are separated by `/`, a space follows a punctuation mark).
    pub fn phonemes(&self, text: &str) -> Result<String, String> {
        if text.chars().count() > MAX_TEXT_CHARS {
            return Err(crate::errcode::coded(ERR_TEXT_TOO_LONG, &[], format!("the text has more than {MAX_TEXT_CHARS} characters")));
        }
        let t = zh_norm::punctuation(&zh_norm::normalize(text));
        let mut parts: Vec<String> = Vec::new();
        for (english, piece) in pieces(&t) {
            let p = piece.trim();
            if p.is_empty() {
                continue;
            }
            let s = if !english {
                self.chinese(p)
            } else if plant_kzh(16) {
                UNKNOWN.to_string() // planted: English words are left out, as the maker's code does without its English part
            } else {
                to_model_symbols_en(&g2p_text_en(&self.en, p)?)
            };
            if !s.is_empty() {
                parts.push(s);
            }
        }
        Ok(parts.join(" "))
    }

    /// `ZHFrontend.__call__`.
    fn chinese(&self, text: &str) -> String {
        let seg = zh_sandhi::merge(&self.zh, self.tokens(text));
        let mut out = String::new();
        let mut word_before = false; // the last thing written is a word, with nothing after it
        for t in &seg {
            if t.word.chars().all(char::is_whitespace) {
                if !out.is_empty() {
                    out.push(' ');
                }
                word_before = false;
                continue;
            }
            // a character the dictionary does not know is still a word (`X`)
            let han = t.word.chars().all(is_word_char);
            if is_x(&t.pos) && !han {
                let mark = t.word.chars().next().filter(|c| PUNCTUATION.contains(*c));
                out.push(mark.unwrap_or(UNKNOWN));
                word_before = false;
                continue;
            }
            if word_before && !plant_kzh(8) {
                out.push('/'); // planted: the words are not separated
            }
            let pos = if is_x(&t.pos) { "X" } else { t.pos.as_str() };
            let mut syl = self.zh.pinyin(&t.word);
            zh_sandhi::tones(&self.zh, &t.word, pos, &mut syl);
            zh_sandhi::erhua(&t.word, pos, &mut syl);
            out.push_str(&symbols(&syl));
            word_before = true;
        }
        out
    }

    /// `jieba.posseg.lcut`: runs of Chinese characters as words, everything else one character at a time.
    fn tokens(&self, text: &str) -> Vec<Tok> {
        let mut out = Vec::new();
        let mut rest = text;
        while let Some(c) = rest.chars().next() {
            let end = rest.find(|x: char| !is_word_char(x)).unwrap_or(rest.len());
            if end > 0 {
                out.extend(self.zh.cut(&rest[..end]).into_iter().map(|(w, p)| Tok::new(w, p)));
                rest = &rest[end..];
            } else {
                out.push(Tok::new(c, "x"));
                rest = &rest[c.len_utf8()..];
            }
        }
        out
    }
}

fn is_word_char(c: char) -> bool {
    ('\u{3400}'..='\u{4dbf}').contains(&c) || ('\u{4e00}'..='\u{9fff}').contains(&c)
}

/// `re.findall("([A-Za-z '-]*[A-Za-z][A-Za-z '-]*)|([^A-Za-z]+)")`: `(is English, piece)`.
fn pieces(t: &str) -> Vec<(bool, &str)> {
    let mut out = Vec::new();
    let mut rest = t;
    while !rest.is_empty() {
        let end = rest.find(|c: char| !(c.is_ascii_alphabetic() || matches!(c, ' ' | '\'' | '-'))).unwrap_or(rest.len());
        let english = rest[..end].contains(|c: char| c.is_ascii_alphabetic());
        let end = if english { end } else { rest.find(|c: char| c.is_ascii_alphabetic()).unwrap_or(rest.len()) };
        out.push((english, &rest[..end]));
        rest = &rest[end..];
    }
    out
}
