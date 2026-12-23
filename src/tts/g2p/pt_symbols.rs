//! The phones of the Portuguese front end written in the symbols of the target models.
//!
//! Kitten TTS 2, Kokoro and Canora were trained on the output of espeak-ng (`pt-br`, with ties)
//! folded by misaki's tie table, with one shared phoneme vocabulary (see
//! `docs/studies-2026-12-22/tts-models.md`, section 4). The front end keeps its own inventory
//! (`ph`) and this file is the only place that knows the models' conventions. Nothing here reads
//! espeak-ng: the table is written from the gold pairs in the Canora docstring (Apache 2.0) and
//! from the conventions the study lists. Every row marked UNSURE below is a guess to be checked
//! when a real model can be listened to.
//!
//! | internal phone(s)                  | model symbol(s)                  | status |
//! |------------------------------------|----------------------------------|--------|
//! | a e i o u, ɛ ɔ                     | a e i o u, ɛ ɔ                   | gold (nove, carro, herói) |
//! | ɐ (unstressed a after the stress)  | æ                                | gold (casa) |
//! | ɪ (unstressed e after the stress)  | y                                | gold (nove) |
//! | ʊ (unstressed o after the stress)  | ʊ                                | gold (carro) |
//! | a + j, a + w                       | I, W                             | gold (pai, mal) |
//! | e + j, o + w, ɔ + j                | A, O, Y                          | gold (sei, herói); o + w UNSURE |
//! | ɐ̃ ẽ ĩ õ ũ at the end of the word   | base vowel + ŋ                   | gold (sim); the others UNSURE |
//! | ẽ + j at the end (em, ens)         | A + ŋ                            | gold (ENEM) |
//! | ɐ̃ + w at the end (ão, am)          | ɐ̃ + W                           | UNSURE |
//! | nasal vowel inside the word        | base vowel + U+0303 (one symbol) | UNSURE |
//! | nasal vowel before an onset m n ɲ  | the ORAL base vowel              | gold (Fátima); the rule is the espeak habit, UNSURE for e o |
//! | ʁ                                  | x                                | gold (carro) |
//! | ɾ before a consonant               | ɾ + ə                            | gold (porta) |
//! | tʃ dʒ                              | ʧ ʤ                              | gold (tia, Fátima); ʤ UNSURE |
//! | g                                  | ɡ (U+0261)                       | from the misaki fold |
//! | ʃ ʒ ɲ ʎ ɾ and the plain consonants | themselves                       | gold or identity |
//! | stress mark                        | ˈ moved to just before the vowel | gold (casa kˈazæ) |
//! | pauses                             | , . ? ! and the dash             | UNSURE: paragraph is written as "." |
//!
//! Not covered: secondary stress (ˌ) and spelled acronyms (CPF), which the gold set has.

use super::{ph, Phone, PauseKind, Seg};

const STRESS_SYM: &str = "\u{02C8}";

fn is_vowel_phone(p: Phone) -> bool {
    p == ph::A
        || p == ph::E_OPEN
        || p == ph::E
        || p == ph::I
        || p == ph::O_OPEN
        || p == ph::O
        || p == ph::U
        || p == ph::A_REDUCED
        || p == ph::I_REDUCED
        || p == ph::U_REDUCED
        || is_nasal(p)
}

fn is_nasal(p: Phone) -> bool {
    p == ph::A_NASAL || p == ph::E_NASAL || p == ph::I_NASAL || p == ph::O_NASAL || p == ph::U_NASAL
}

fn is_glide(p: Phone) -> bool {
    p == ph::J || p == ph::W
}

/// The oral vowel symbol of a nasal vowel.
fn oral_of(p: Phone) -> &'static str {
    if p == ph::A_NASAL {
        "a"
    } else if p == ph::E_NASAL {
        "e"
    } else if p == ph::I_NASAL {
        "i"
    } else if p == ph::O_NASAL {
        "o"
    } else {
        "u"
    }
}

/// The nasal vowel written as base vowel + combining tilde (one symbol).
fn nasal_symbol(p: Phone) -> &'static str {
    if p == ph::A_NASAL {
        "\u{0250}\u{0303}"
    } else if p == ph::E_NASAL {
        "e\u{0303}"
    } else if p == ph::I_NASAL {
        "i\u{0303}"
    } else if p == ph::O_NASAL {
        "o\u{0303}"
    } else {
        "u\u{0303}"
    }
}

/// The symbol of a phone that has no context rule.
fn plain(p: Phone) -> &'static str {
    if p == ph::A {
        "a"
    } else if p == ph::E_OPEN {
        "\u{025B}"
    } else if p == ph::E {
        "e"
    } else if p == ph::I {
        "i"
    } else if p == ph::O_OPEN {
        "\u{0254}"
    } else if p == ph::O {
        "o"
    } else if p == ph::U {
        "u"
    } else if p == ph::A_REDUCED {
        "\u{00E6}" // æ
    } else if p == ph::I_REDUCED {
        "y"
    } else if p == ph::U_REDUCED {
        "\u{028A}" // ʊ
    } else if p == ph::G {
        "\u{0261}" // ɡ
    } else if p == ph::TCH {
        "\u{02A7}" // ʧ
    } else if p == ph::DJ {
        "\u{02A4}" // ʤ
    } else if p == ph::RHO {
        "x"
    } else if p == ph::J {
        "j"
    } else if p == ph::W {
        "w"
    } else {
        // the consonants that keep their IPA symbol: p b t d k f v s z ʃ ʒ m n ɲ l ʎ ɾ
        p
    }
}

/// The index of the next phone after `i` that is not a stress mark.
fn next_phone(p: &[Phone], from: usize) -> Option<usize> {
    (from..p.len()).find(|&k| p[k] != ph::STRESS)
}

/// Is everything after `from` a glide or an s (so a nasal vowel at `from - 1` ends the word)?
fn only_tail(p: &[Phone], from: usize) -> bool {
    p[from.min(p.len())..].iter().all(|&q| q == ph::STRESS || q == ph::S)
}

fn word_symbols(p: &[Phone], out: &mut Vec<String>) {
    let mut items: Vec<(String, bool)> = Vec::new(); // (symbol, is a vowel symbol)
    let n = p.len();
    let mut i = 0;
    while i < n {
        let cur = p[i];
        if cur == ph::STRESS {
            items.push((STRESS_SYM.to_string(), false));
            i += 1;
            continue;
        }
        let glide_next = if i + 1 < n { Some(p[i + 1]) } else { None };
        // vowel + glide pairs that the models write as one symbol
        if let Some(g) = glide_next {
            let pair = if cur == ph::A && g == ph::J {
                Some("I")
            } else if cur == ph::A && g == ph::W {
                Some("W")
            } else if cur == ph::E && g == ph::J {
                Some("A")
            } else if cur == ph::O && g == ph::W {
                Some("O")
            } else if cur == ph::O_OPEN && g == ph::J {
                Some("Y")
            } else {
                None
            };
            if let Some(sym) = pair {
                items.push((sym.to_string(), true));
                i += 2;
                continue;
            }
            // final nasal e + j (em, ens): A + ŋ
            if cur == ph::E_NASAL && g == ph::J && only_tail(p, i + 2) {
                items.push(("A".to_string(), true));
                items.push(("\u{014B}".to_string(), false));
                i += 2;
                continue;
            }
            // final nasal a + w (ão, am)
            if cur == ph::A_NASAL && g == ph::W {
                items.push((nasal_symbol(cur).to_string(), true));
                items.push(("W".to_string(), true));
                i += 2;
                continue;
            }
        }
        if is_nasal(cur) {
            let nx = next_phone(p, i + 1);
            let before_nasal_onset = nx.map_or(false, |k| p[k] == ph::M || p[k] == ph::N || p[k] == ph::NH);
            if before_nasal_onset {
                items.push((oral_of(cur).to_string(), true));
            } else if only_tail(p, i + 1) {
                items.push((oral_of(cur).to_string(), true));
                items.push(("\u{014B}".to_string(), false));
            } else {
                items.push((nasal_symbol(cur).to_string(), true));
            }
            i += 1;
            continue;
        }
        items.push((plain(cur).to_string(), is_vowel_phone(cur)));
        // the espeak habit: a vowel after a tap before a consonant
        if cur == ph::TAP {
            if let Some(k) = next_phone(p, i + 1) {
                if !is_vowel_phone(p[k]) && !is_glide(p[k]) {
                    items.push(("\u{0259}".to_string(), true)); // ə
                }
            }
        }
        i += 1;
    }
    // the stress mark stands right before the vowel, not before the onset
    let mut k = 0;
    while k < items.len() {
        if items[k].0 == STRESS_SYM {
            let mut v = k + 1;
            while v < items.len() && !items[v].1 {
                v += 1;
            }
            if v < items.len() {
                let m = items.remove(k);
                items.insert(v - 1, m);
            }
        }
        k += 1;
    }
    for (s, _) in items {
        out.push(s);
    }
}

/// The segments as the symbols of the models: one string per symbol, " " between words, the
/// punctuation mark of each pause. See the table at the top of this file.
pub fn to_model_symbols(segs: &[Seg]) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for s in segs {
        match s {
            Seg::Word { phones, .. } => {
                if !out.is_empty() {
                    out.push(" ".to_string());
                }
                word_symbols(phones, &mut out);
            }
            Seg::Pause(k) => out.push(
                match k {
                    PauseKind::Comma => ",",
                    PauseKind::Period => ".",
                    PauseKind::Question => "?",
                    PauseKind::Exclamation => "!",
                    PauseKind::Dash => "\u{2014}",
                    PauseKind::Paragraph => ".",
                }
                .to_string(),
            ),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tts::g2p::{from_ascii, g2p, PtVariant};

    /// The symbols of a list of phones given by ASCII names, joined into one string.
    fn syms(names: &str) -> String {
        let phones: Vec<Phone> = names.split_whitespace().map(|n| from_ascii(n).expect("known phone")).collect();
        let seg = Seg::Word { text: "x".to_string(), phones };
        to_model_symbols(&[seg]).concat()
    }

    fn word(w: &str) -> String {
        to_model_symbols(&g2p(w, PtVariant::Br)).concat()
    }

    // one test per row of the table at the top of the file

    #[test]
    fn a40_g2p_pt_symbols_plain_vowels() {
        assert_eq!(syms("a"), "a");
        assert_eq!(syms("e"), "e");
        assert_eq!(syms("i"), "i");
        assert_eq!(syms("o"), "o");
        assert_eq!(syms("u"), "u");
        assert_eq!(syms("E"), "\u{025B}");
        assert_eq!(syms("O"), "\u{0254}");
    }

    #[test]
    fn a40_g2p_pt_symbols_reduced_vowels() {
        assert_eq!(syms("6"), "\u{00E6}");
        assert_eq!(syms("I"), "y");
        assert_eq!(syms("U"), "\u{028A}");
    }

    #[test]
    fn a40_g2p_pt_symbols_diphthongs() {
        assert_eq!(syms("a j"), "I");
        assert_eq!(syms("a w"), "W");
        assert_eq!(syms("e j"), "A");
        assert_eq!(syms("o w"), "O");
        assert_eq!(syms("O j"), "Y");
        // a glide that is not after one of those vowels stays a glide
        assert_eq!(syms("E w"), "\u{025B}w");
        assert_eq!(syms("k w a"), "kwa");
    }

    #[test]
    fn a40_g2p_pt_symbols_final_nasals() {
        assert_eq!(syms("s i~"), "si\u{014B}");
        assert_eq!(syms("b e~ j"), "bA\u{014B}");
        assert_eq!(syms("b e~ j s"), "bA\u{014B}s");
        assert_eq!(syms("s 6~ w"), "s\u{0250}\u{0303}W");
    }

    #[test]
    fn a40_g2p_pt_symbols_inner_nasals() {
        assert_eq!(syms("k 6~ t U"), "k\u{0250}\u{0303}t\u{028A}");
        // before an onset nasal the vowel is oral again (the espeak habit)
        assert_eq!(syms("tS i~ m 6"), "\u{02A7}im\u{00E6}");
        assert_eq!(syms("o~ n u"), "onu");
    }

    #[test]
    fn a40_g2p_pt_symbols_consonants() {
        assert_eq!(syms("R"), "x");
        assert_eq!(syms("g"), "\u{0261}");
        assert_eq!(syms("tS dZ"), "\u{02A7}\u{02A4}");
        assert_eq!(syms("S Z J L"), "\u{0283}\u{0292}\u{0272}\u{028E}");
        assert_eq!(syms("p b t d k f v s z m n l"), "pbtdkfvszmnl");
    }

    #[test]
    fn a40_g2p_pt_symbols_tap_before_a_consonant_adds_schwa() {
        assert_eq!(syms("p O r t 6"), "p\u{0254}\u{027E}\u{0259}t\u{00E6}");
        // before a vowel and at the end of the word it does not
        assert_eq!(syms("a r a"), "a\u{027E}a");
        assert_eq!(syms("f a l a r"), "fala\u{027E}");
    }

    #[test]
    fn a40_g2p_pt_symbols_stress_moves_before_the_vowel() {
        assert_eq!(syms("' k a z 6"), "k\u{02C8}az\u{00E6}");
        assert_eq!(syms("' u s p i"), "\u{02C8}uspi");
        assert_eq!(syms("e ' r O j"), "e\u{027E}\u{02C8}Y");
    }

    #[test]
    fn a40_g2p_pt_symbols_pauses_and_words() {
        let segs = g2p("casa, mesa.", PtVariant::Br);
        let v = to_model_symbols(&segs);
        assert!(v.contains(&",".to_string()));
        assert!(v.contains(&" ".to_string()));
        assert_eq!(v.last().map(|s| s.as_str()), Some("."));
    }

    // the gold pairs of the Canora docstring (the stress mark is a symbol of its own)
    #[test]
    fn a40_g2p_pt_symbols_gold_pairs() {
        let gold: &[(&str, &str)] = &[
            ("casa", "k\u{02C8}az\u{00E6}"),
            ("nove", "n\u{02C8}\u{0254}vy"),
            ("carro", "k\u{02C8}ax\u{028A}"),
            ("porta", "p\u{02C8}\u{0254}\u{027E}\u{0259}t\u{00E6}"),
            ("sim", "s\u{02C8}i\u{014B}"),
            ("tia", "\u{02A7}\u{02C8}i\u{00E6}"),
            ("sei", "s\u{02C8}A"),
            ("pai", "p\u{02C8}I"),
            ("mal", "m\u{02C8}W"),
            ("herói", "e\u{027E}\u{02C8}Y"),
            ("onu", "on\u{02C8}u"),
            ("usp", "\u{02C8}uspi"),
            ("fátima", "f\u{02C8}a\u{02A7}im\u{00E6}"),
        ];
        for (w, want) in gold {
            assert_eq!(word(w), *want, "{}", w);
        }
    }
}
