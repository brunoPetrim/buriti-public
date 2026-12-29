//! Japanese for Kokoro (a71): the same words and readings as the other voices (`ja.rs`), written with the symbols Kokoro was trained on.
//!
//! Kokoro learned its Japanese from the phonemes of misaki (Apache 2.0), whose table and rules come from cutlet (MIT, Paul O'Leary McCann; the
//! notice is in `THIRD-PARTY-NOTICES.txt`). They are not the ones of the Kitten voices: す is `sɨ`, わ is `βa`, っ is a glottal stop, a final ん is
//! `ɴ`, no vowel is dropped, and `ʑ` does not exist in the vocabulary. The table and the rules below are rewritten in Rust from
//! `misaki/cutlet.py` (revision fba1236595f2d2bf21d414ba6e57d25256afada3: `HEPBURN`, `_get_single_mapping`, the last two lines of `__call__`).
//!
//! One thing misaki gets from its dictionary and this port works out: it reads the PRONUNCIATION of a word, where a long vowel is written ー (とう is
//! トー). Here a vowel that lengthens the one before it (おう, えい, ああ) becomes `ː` by the same rule `ja_rules` uses. Words the rule reads wrong
//! (思う) are read wrong here too. No pitch accent is written, as in misaki.

use super::ja_rules::{continues_long, to_hira};
use super::{PauseKind, Seg};

#[cfg(test)]
use crate::audiogen::kokoro::plant;
#[cfg(not(test))]
#[inline(always)]
fn plant(_n: u32) -> bool {
    false
}

/// One kana. っ, ん and ー depend on their neighbours and are not here.
fn single(c: char) -> Option<&'static str> {
    Some(match c {
        'ぁ' | 'あ' => "a",
        'ぃ' | 'い' | 'ゐ' => "i",
        'ぅ' | 'う' => "ɯ",
        'ぇ' | 'え' | 'ゑ' => "e",
        'ぉ' | 'お' | 'を' => "o",
        'か' | 'ゕ' => "ka",
        'が' => "ɡa",
        'き' => "kʲi",
        'ぎ' => "ɡʲi",
        'く' => "kɯ",
        'ぐ' => "ɡɯ",
        'け' | 'ゖ' => "ke",
        'げ' => "ɡe",
        'こ' => "ko",
        'ご' => "ɡo",
        'さ' => "sa",
        'ざ' => "ʣa",
        'し' => "ɕi",
        'じ' | 'ぢ' => "ʥi",
        'す' => "sɨ",
        'ず' | 'づ' => "zɨ",
        'せ' => "se",
        'ぜ' => "ʣe",
        'そ' => "so",
        'ぞ' => "ʣo",
        'た' => "ta",
        'だ' => "da",
        'ち' => "ʨi",
        'つ' => "ʦɨ",
        'て' => "te",
        'で' => "de",
        'と' => "to",
        'ど' => "do",
        'な' => "na",
        'に' => "ɲi",
        'ぬ' => "nɯ",
        'ね' => "ne",
        'の' => "no",
        'は' => "ha",
        'ば' => "ba",
        'ぱ' => "pa",
        'ひ' => "çi",
        'び' => "bʲi",
        'ぴ' => "pʲi",
        'ふ' => "ɸɯ",
        'ぶ' => "bɯ",
        'ぷ' => "pɯ",
        'へ' => "he",
        'べ' => "be",
        'ぺ' => "pe",
        'ほ' => "ho",
        'ぼ' => "bo",
        'ぽ' => "po",
        'ま' => "ma",
        'み' => "mʲi",
        'む' => "mɯ",
        'め' => "me",
        'も' => "mo",
        'ゃ' | 'や' => "ja",
        'ゅ' | 'ゆ' => "jɯ",
        'ょ' | 'よ' => "jo",
        'ら' => "ɾa",
        'り' => "ɾʲi",
        'る' => "ɾɯ",
        'れ' => "ɾe",
        'ろ' => "ɾo",
        'ゎ' | 'わ' => "βa",
        'ゔ' => "vɯ",
        'ヷ' => "va",
        'ヸ' => "vʲi",
        'ヹ' => "ve",
        'ヺ' => "vo",
        _ => return None,
    })
}

/// A kana and the small kana after it.
fn pair(a: char, b: char) -> Option<&'static str> {
    Some(match (a, b) {
        ('い', 'ぇ') => "je",
        ('う', 'ぃ') => "βi",
        ('う', 'ぇ') => "βe",
        ('う', 'ぉ') => "βo",
        ('き', 'ぇ') => "kʲe",
        ('き', 'ゃ') => "kʲa",
        ('き', 'ゅ') => "kʲɨ",
        ('き', 'ょ') => "kʲo",
        ('ぎ', 'ゃ') => "ɡʲa",
        ('ぎ', 'ゅ') => "ɡʲɨ",
        ('ぎ', 'ょ') => "ɡʲo",
        ('く', 'ぁ') => "kᵝa",
        ('く', 'ぃ') => "kᵝi",
        ('く', 'ぇ') => "kᵝe",
        ('く', 'ぉ') => "kᵝo",
        ('ぐ', 'ぁ') => "ɡᵝa",
        ('ぐ', 'ぃ') => "ɡᵝi",
        ('ぐ', 'ぇ') => "ɡᵝe",
        ('ぐ', 'ぉ') => "ɡᵝo",
        ('し', 'ぇ') => "ɕe",
        ('し', 'ゃ') => "ɕa",
        ('し', 'ゅ') => "ɕɨ",
        ('し', 'ょ') => "ɕo",
        ('じ', 'ぇ') => "ʥe",
        ('じ', 'ゃ') | ('ぢ', 'ゃ') => "ʥa",
        ('じ', 'ゅ') | ('ぢ', 'ゅ') => "ʥɨ",
        ('じ', 'ょ') | ('ぢ', 'ょ') => "ʥo",
        ('ち', 'ぇ') => "ʨe",
        ('ち', 'ゃ') => "ʨa",
        ('ち', 'ゅ') => "ʨɨ",
        ('ち', 'ょ') => "ʨo",
        ('つ', 'ぁ') => "ʦa",
        ('つ', 'ぃ') => "ʦʲi",
        ('つ', 'ぇ') => "ʦe",
        ('つ', 'ぉ') => "ʦo",
        ('て', 'ぃ') => "tʲi",
        ('て', 'ゅ') => "tʲɨ",
        ('で', 'ぃ') => "dʲi",
        ('で', 'ゅ') => "dʲɨ",
        ('と', 'ぅ') => "tɯ",
        ('ど', 'ぅ') => "dɯ",
        ('に', 'ぇ') => "ɲe",
        ('に', 'ゃ') => "ɲa",
        ('に', 'ゅ') => "ɲɨ",
        ('に', 'ょ') => "ɲo",
        ('ひ', 'ぇ') => "çe",
        ('ひ', 'ゃ') => "ça",
        ('ひ', 'ゅ') => "çɨ",
        ('ひ', 'ょ') => "ço",
        ('び', 'ゃ') => "bʲa",
        ('び', 'ゅ') | ('ゔ', 'ゅ') => "bʲɨ",
        ('び', 'ょ') | ('ゔ', 'ょ') => "bʲo",
        ('ぴ', 'ゃ') => "pʲa",
        ('ぴ', 'ゅ') => "pʲɨ",
        ('ぴ', 'ょ') => "pʲo",
        ('ふ', 'ぁ') => "ɸa",
        ('ふ', 'ぃ') => "ɸʲi",
        ('ふ', 'ぇ') => "ɸe",
        ('ふ', 'ぉ') => "ɸo",
        ('ふ', 'ゅ') => "ɸʲɨ",
        ('ふ', 'ょ') => "ɸʲo",
        ('み', 'ゃ') => "mʲa",
        ('み', 'ゅ') => "mʲɨ",
        ('み', 'ょ') => "mʲo",
        ('り', 'ゃ') => "ɾʲa",
        ('り', 'ゅ') => "ɾʲɨ",
        ('り', 'ょ') => "ɾʲo",
        ('ゔ', 'ぁ') => "va",
        ('ゔ', 'ぃ') => "vʲi",
        ('ゔ', 'ぇ') => "ve",
        ('ゔ', 'ぉ') => "vo",
        _ => return None,
    })
}

fn is_small(c: char) -> bool {
    matches!(c, 'ゃ' | 'ゅ' | 'ょ' | 'ぁ' | 'ぃ' | 'ぅ' | 'ぇ' | 'ぉ')
}

/// The vowel a written mora ends with, in the letters of `continues_long`.
fn vowel_of(s: &str) -> Option<u8> {
    match s.chars().last() {
        Some('a') => Some(b'a'),
        Some('i') => Some(b'i'),
        Some('ɯ') | Some('ɨ') => Some(b'u'),
        Some('e') => Some(b'e'),
        Some('o') => Some(b'o'),
        _ => None,
    }
}

/// ん before the kana `next`: the place of the consonant that follows, `ɴ` before a vowel, a glide, s, h or the end.
fn moraic(next: Option<char>) -> &'static str {
    let Some(n) = next.and_then(single) else {
        return "ɴ";
    };
    match n.chars().next() {
        Some('m') | Some('p') | Some('b') if !plant(1) => "m", // planted: ん is not joined to the lips
        Some('k') | Some('ɡ') => "ŋ",
        Some('ɲ') | Some('ʨ') | Some('ʥ') => "ɲ",
        Some('n') | Some('t') | Some('d') | Some('ɾ') | Some('z') => "n",
        _ => "ɴ",
    }
}

/// A reading in kana with Kokoro's symbols.
pub(crate) fn kana_to_kokoro(reading: &str) -> String {
    let cs: Vec<char> = reading.chars().map(to_hira).collect();
    let mut out = String::new();
    let mut i = 0;
    while i < cs.len() {
        let c = cs[i];
        let next = cs.get(i + 1).copied();
        i += 1;
        match c {
            'ー' => {
                if !out.is_empty() && !out.ends_with('ː') {
                    out.push('ː');
                }
                continue;
            }
            'っ' => {
                if !next.is_some_and(is_small) {
                    out.push('ʔ');
                }
                continue;
            }
            'ん' => {
                out.push_str(moraic(next));
                continue;
            }
            _ => {}
        }
        if let Some(n) = next {
            if let Some(p) = pair(c, n).filter(|_| !plant(2)) {
                // planted: しゃ is read as two kana
                out.push_str(p);
                i += 1;
                continue;
            }
            // a small kana after a kana it makes no pair with: the consonant of the first and the small kana whole
            if is_small(n) {
                if let (Some(a), Some(b)) = (single(c), single(n)) {
                    let keep = a.chars().count() - 1;
                    out.extend(a.chars().take(keep));
                    out.push_str(b);
                    i += 1;
                    continue;
                }
            }
        }
        if is_small(c) {
            continue;
        }
        let Some(s) = single(c) else {
            continue;
        };
        // a bare vowel after a vowel it lengthens
        if s.chars().count() == 1 && !plant(3) {
            if let (Some(prev), Some(cur)) = (vowel_of(&out), vowel_of(s)) {
                if continues_long(prev, cur) {
                    out.push('ː');
                    continue;
                }
            }
        }
        out.push_str(s);
    }
    out
}

/// The segments of `g2p_text_ja` as one string of Kokoro's symbols: words separated by a space, a pause right after its word, no space around a
/// glottal stop (except after a punctuation mark).
pub fn to_model_symbols_ja_kokoro(segs: &[Seg]) -> String {
    let mut out = String::new();
    for s in segs {
        match s {
            Seg::Word { text, .. } => {
                let w = kana_to_kokoro(text);
                if w.is_empty() {
                    continue;
                }
                let last = out.chars().last();
                let mark = last.is_some_and(|c| matches!(c, ',' | '.' | '?' | '!' | '\u{2014}'));
                let glued = last == Some('ʔ') || (w.starts_with('ʔ') && !mark);
                if last.is_some() && !glued {
                    out.push(' ');
                }
                out.push_str(&w);
            }
            Seg::Pause(k) => out.push_str(match k {
                PauseKind::Comma => ",",
                PauseKind::Period | PauseKind::Paragraph => ".",
                PauseKind::Question => "?",
                PauseKind::Exclamation => "!",
                PauseKind::Dash => "\u{2014}",
            }),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::g2p_text_ja;
    use super::*;

    /// Values worked out by hand from the rules of `misaki/cutlet.py` (the program itself was never run).
    #[test]
    fn a71_kokoro_ja_kana_follow_the_table_of_misaki() {
        for (kana, want) in [
            ("すし", "sɨɕi"),
            ("わたし", "βataɕi"),
            ("トウキョウ", "toːkʲoː"),
            ("せんせい", "seɴseː"),
            ("さんぽ", "sampo"),
            ("りんご", "ɾʲiŋɡo"),
            ("こんにちは", "koɲɲiʨiha"),
            ("ほんだ", "honda"),
            ("ほん", "hoɴ"),
            ("きって", "kʲiʔte"),
            ("しゃしん", "ɕaɕiɴ"),
            ("ファイル", "ɸaiɾɯ"),
            ("ヴァイオリン", "vaioɾʲiɴ"),
            ("コーヒー", "koːçiː"),
            ("ふじ", "ɸɯʥi"),
            ("ずつ", "zɨʦɨ"),
            ("おおきい", "oːkʲiː"),
            ("くうき", "kɯːkʲi"),
            ("あお", "ao"),
        ] {
            assert_eq!(kana_to_kokoro(kana), want, "{kana}");
        }
        // a prolonged mark with nothing before it, a lone small kana and an empty reading make no sound
        for silent in ["ー", "ゃ", ""] {
            assert_eq!(kana_to_kokoro(silent), "", "{silent:?}");
        }
    }

    #[test]
    fn a71_kokoro_ja_words_and_pauses_are_joined_like_misaki() {
        let w = |t: &str| Seg::Word { text: t.to_string(), phones: Vec::new() };
        let segs = [w("すし"), w("って"), Seg::Pause(PauseKind::Comma), w("って"), w("あっ"), w("ほん"), Seg::Pause(PauseKind::Period)];
        // no space before the glottal stop unless a mark is before it, none after it
        assert_eq!(to_model_symbols_ja_kokoro(&segs), "sɨɕiʔte, ʔte aʔhoɴ.");
        // the whole front end: kanji, the particle は read wa, no symbol the vocabulary does not know
        let s = to_model_symbols_ja_kokoro(&g2p_text_ja("これは本です。").unwrap());
        assert!(s.contains("koɾeβa") && s.ends_with("hondesɨ."), "{s}");
    }
}
