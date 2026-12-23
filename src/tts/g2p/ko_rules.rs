//! Word to phones for Korean (standard Seoul pronunciation, as written in the symbols of the models
//! in `ko_symbols.rs`).
//!
//! A Hangul syllable block is decomposed by Unicode arithmetic (initial, medial, final jamo; a double
//! final is two consonants), then the pronunciation rules run on the list of syllables, each one a small
//! function with its own tests, in this order:
//!  0. `n_insertion`     a vowel-initial ㅠ syllable after a closed syllable gets an ㄴ (십육 -> 심뉵)
//!  1. `neutralise`      a final consonant that is not followed by a vowel becomes one of the 7 sounds
//!  2. `liaison`         a final consonant moves onto a following vowel-initial syllable (연음, 구개음화)
//!  3. `simplify`        a double final loses one consonant (닭 -> 닥, 읽고 -> 일꼬)
//!  4. `nasalise`        ㄱ ㄷ ㅂ before ㄴ ㅁ become ㅇ ㄴ ㅁ; ㄹ after anything but ㄴ ㄹ becomes ㄴ
//!  5. `lateralise`      ㄴ+ㄹ and ㄹ+ㄴ become ㄹㄹ
//!  6. `tensify`         ㄱ ㄷ ㅂ ㅅ ㅈ after ㄱ ㄷ ㅂ become tense (경음화)
//!  7. `aspirate`        ㅎ next to ㄱ ㄷ ㅈ ㅂ gives ㅋ ㅌ ㅊ ㅍ (격음화); ㅎ before a vowel is silent
//!  8. `finish`          what is still a final consonant becomes one of the 7 sounds
//! then `to_phones` writes the sounds: the lax stops ㄱ ㄷ ㅂ ㅈ are voiced between voiced sounds and
//! voiceless otherwise, tense ones are written with the length mark, the vowels and glides.
//!
//! Not covered (documented, native review needed): the tensification of a verb stem ending in ㄴ ㅁ
//! (신고 -> 신꼬) and of Sino-Korean words with ㄹ + ㄷ ㅅ ㅈ (발달, in the lexicon only for a few words),
//! sai-siot, other n-insertions than ㅠ (한여름), the ㄹ exceptions (의견란), long vowels, and the
//! pronunciation of Chinese characters. The decisions marked GUESS below (stress on the first
//! syllable of a word of two or more syllables, ː for the tense stops, ɕ for ㅅ before i) are what
//! the lead should compare with the reference first.

use super::Phone;

/// The closed phone inventory of the Korean front end (IPA symbols that exist in the vocabulary).
pub mod ph_ko {
    use super::Phone;
    // vowels
    pub const A: Phone = "a";
    pub const E: Phone = "e"; // ㅐ and ㅔ are merged
    pub const EO: Phone = "\u{028C}"; // ʌ  ㅓ
    pub const O: Phone = "o";
    pub const U: Phone = "u";
    pub const EU: Phone = "\u{026F}"; // ɯ  ㅡ
    pub const I: Phone = "i";
    // glides
    pub const J: Phone = "j";
    pub const W: Phone = "w";
    // velar
    pub const K: Phone = "k";
    pub const KG: Phone = "\u{0261}"; // ɡ  (lax, voiced between voiced sounds)
    pub const KH: Phone = "k\u{02B0}"; // kʰ
    pub const KK: Phone = "k\u{02D0}"; // kː tense (GUESS)
    // dental
    pub const T: Phone = "t";
    pub const TD: Phone = "d";
    pub const TH: Phone = "t\u{02B0}";
    pub const TT: Phone = "t\u{02D0}";
    // labial
    pub const P: Phone = "p";
    pub const PB: Phone = "b";
    pub const PH: Phone = "p\u{02B0}";
    pub const PP: Phone = "p\u{02D0}";
    // affricates (alveolo-palatal)
    pub const C: Phone = "\u{02A8}"; // ʨ
    pub const CZ: Phone = "\u{02A5}"; // ʥ
    pub const CH: Phone = "\u{02A8}\u{02B0}"; // ʨʰ
    pub const CC: Phone = "\u{02A8}\u{02D0}"; // ʨː
    // sibilants
    pub const S: Phone = "s";
    pub const SS: Phone = "s\u{02D0}";
    pub const SH: Phone = "\u{0255}"; // ɕ before i and the y-glides
    pub const SSH: Phone = "\u{0255}\u{02D0}";
    pub const H: Phone = "h";
    // sonorants
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const R: Phone = "\u{027E}"; // ɾ (ㄹ as an onset)
    pub const L: Phone = "l"; // ㄹ as a final and in ㄹㄹ
    // prosody
    pub const STRESS: Phone = "\u{02C8}";
}

use ph_ko as pk;

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
pub(crate) const KO_ASCII: &[(&str, Phone)] = &[
    ("a", pk::A),
    ("e", pk::E),
    ("V", pk::EO),
    ("o", pk::O),
    ("u", pk::U),
    ("M", pk::EU),
    ("i", pk::I),
    ("j", pk::J),
    ("w", pk::W),
    ("k", pk::K),
    ("g", pk::KG),
    ("kh", pk::KH),
    ("k:", pk::KK),
    ("t", pk::T),
    ("d", pk::TD),
    ("th", pk::TH),
    ("t:", pk::TT),
    ("p", pk::P),
    ("b", pk::PB),
    ("ph", pk::PH),
    ("p:", pk::PP),
    ("c", pk::C),
    ("dz", pk::CZ),
    ("ch", pk::CH),
    ("c:", pk::CC),
    ("s", pk::S),
    ("s:", pk::SS),
    ("S", pk::SH),
    ("S:", pk::SSH),
    ("h", pk::H),
    ("m", pk::M),
    ("n", pk::N),
    ("N", pk::NG),
    ("r", pk::R),
    ("l", pk::L),
    ("'", pk::STRESS),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub(crate) fn from_ascii_ko(name: &str) -> Option<Phone> {
    KO_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
pub(crate) fn ascii_name_ko(p: Phone) -> &'static str {
    KO_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
pub(crate) fn ascii_string_ko(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_ko(p)).collect::<Vec<_>>().join(" ")
}

/// A plant of the tests (`BURITI_PLANT_A41_KO=<n>`): a rule is broken on purpose and at least one test
/// must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_ko(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_KO").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_ko(_n: u32) -> bool {
    false
}

/// GUESS: espeak-ng writes no stress for Korean as far as the author knows; the models were trained
/// with some mark, and the first syllable of a word of two or more syllables is the safest place.
pub(crate) const FIRST_SYLLABLE_STRESS: bool = true;

/// "No consonant here".
pub(crate) const NONE: u8 = 255;

/// The consonant codes: the index of the standard list of initial consonants.
pub(crate) mod cn {
    pub const G: u8 = 0; // ㄱ
    pub const GG: u8 = 1; // ㄲ
    pub const N: u8 = 2; // ㄴ
    pub const D: u8 = 3; // ㄷ
    pub const DD: u8 = 4; // ㄸ
    pub const R: u8 = 5; // ㄹ
    pub const M: u8 = 6; // ㅁ
    pub const B: u8 = 7; // ㅂ
    pub const BB: u8 = 8; // ㅃ
    pub const S: u8 = 9; // ㅅ
    pub const SS: u8 = 10; // ㅆ
    pub const NG: u8 = 11; // ㅇ (silent as an onset, ŋ as a final)
    pub const J: u8 = 12; // ㅈ
    pub const JJ: u8 = 13; // ㅉ
    pub const CH: u8 = 14; // ㅊ
    pub const K: u8 = 15; // ㅋ
    pub const T: u8 = 16; // ㅌ
    pub const P: u8 = 17; // ㅍ
    pub const H: u8 = 18; // ㅎ
}

/// The vowel codes: the index of the standard list of medial vowels.
pub(crate) mod vw {
    pub const A: u8 = 0; // ㅏ
    pub const AE: u8 = 1; // ㅐ
    pub const YA: u8 = 2; // ㅑ
    pub const YAE: u8 = 3; // ㅒ
    pub const EO: u8 = 4; // ㅓ
    pub const E: u8 = 5; // ㅔ
    pub const YEO: u8 = 6; // ㅕ
    pub const YE: u8 = 7; // ㅖ
    pub const O: u8 = 8; // ㅗ
    pub const WA: u8 = 9; // ㅘ
    pub const WAE: u8 = 10; // ㅙ
    pub const OE: u8 = 11; // ㅚ
    pub const YO: u8 = 12; // ㅛ
    pub const U: u8 = 13; // ㅜ
    pub const WO: u8 = 14; // ㅝ
    pub const WE: u8 = 15; // ㅞ
    pub const WI: u8 = 16; // ㅟ
    pub const YU: u8 = 17; // ㅠ
    pub const EU: u8 = 18; // ㅡ
    pub const YI: u8 = 19; // ㅢ
    pub const I: u8 = 20; // ㅣ
}

/// One syllable: initial consonant (ㅇ = silent), vowel, and up to two final consonants.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Syl {
    pub on: u8,
    pub nu: u8,
    pub co: [u8; 2],
}

const X: u8 = NONE;
/// The 28 finals of the Unicode block (index 0 is "no final") as one or two consonant codes.
const FIN: [[u8; 2]; 28] = [
    [X, X],
    [cn::G, X],
    [cn::GG, X],
    [cn::G, cn::S],
    [cn::N, X],
    [cn::N, cn::J],
    [cn::N, cn::H],
    [cn::D, X],
    [cn::R, X],
    [cn::R, cn::G],
    [cn::R, cn::M],
    [cn::R, cn::B],
    [cn::R, cn::S],
    [cn::R, cn::T],
    [cn::R, cn::P],
    [cn::R, cn::H],
    [cn::M, X],
    [cn::B, X],
    [cn::B, cn::S],
    [cn::S, X],
    [cn::SS, X],
    [cn::NG, X],
    [cn::J, X],
    [cn::CH, X],
    [cn::K, X],
    [cn::T, X],
    [cn::P, X],
    [cn::H, X],
];

/// Initial, medial and final of a precomposed Hangul syllable (U+AC00..U+D7A3) by arithmetic.
pub(crate) fn decompose(c: char) -> Option<Syl> {
    let u = c as u32;
    if !(0xAC00..=0xD7A3).contains(&u) {
        return None;
    }
    let s = u - 0xAC00;
    let ini = (s / 588) as u8;
    let med = ((s % 588) / 28) as u8;
    let fin = (s % 28) as usize;
    Some(Syl { on: ini, nu: med, co: FIN[fin] })
}

/// The syllables of a word; characters that are not precomposed Hangul syllables are skipped.
pub(crate) fn parse_syllables(word: &str) -> Vec<Syl> {
    word.chars().filter_map(decompose).collect()
}

fn is_lax(c: u8) -> bool {
    c == cn::G || c == cn::D || c == cn::B || c == cn::S || c == cn::J
}

fn tense_of(c: u8) -> u8 {
    match c {
        cn::G => cn::GG,
        cn::D => cn::DD,
        cn::B => cn::BB,
        cn::S => cn::SS,
        cn::J => cn::JJ,
        other => other,
    }
}

/// The seven sounds a final consonant can have: ㄱ ㄴ ㄷ ㄹ ㅁ ㅂ ㅇ.
pub(crate) fn neutral_of(c: u8) -> u8 {
    if plant_ko(1) && c == cn::S {
        return cn::G;
    }
    match c {
        cn::G | cn::GG | cn::K => cn::G,
        cn::D | cn::S | cn::SS | cn::J | cn::CH | cn::T | cn::H => cn::D,
        cn::B | cn::P | cn::BB => cn::B,
        other => other,
    }
}

/// ㄷ and ㅌ before the vowel 이 become ㅈ and ㅊ (구개음화): 같이 -> 가치, 굳이 -> 구지.
pub(crate) fn palatalise_pair(coda: u8, nucleus: u8) -> u8 {
    if plant_ko(9) || nucleus != vw::I {
        return coda;
    }
    match coda {
        cn::D => cn::J,
        cn::T => cn::CH,
        other => other,
    }
}

/// The aspirated consonant that a final ㄱ ㄷ ㅂ ㅈ (or ㅎ) and a ㅎ onset make, with the palatalisation of 티 -> 치.
fn aspirated_of(c: u8, nucleus: u8) -> u8 {
    let a = match c {
        cn::G | cn::GG | cn::K => cn::K,
        cn::D | cn::T | cn::S | cn::SS => cn::T,
        cn::B | cn::P => cn::P,
        cn::J | cn::CH => cn::CH,
        _ => NONE,
    };
    if a == cn::T && nucleus == vw::I && !plant_ko(9) {
        cn::CH
    } else {
        a
    }
}

// ----------------------------------------------------------------------------------------- the rules

/// 0. A syllable that starts with ㅠ after a closed syllable gets an ㄴ: 십육 -> 십뉵 (then 심뉵).
pub(crate) fn n_insertion(sy: &mut [Syl]) {
    if plant_ko(14) {
        return;
    }
    for i in 1..sy.len() {
        if sy[i].on == cn::NG && sy[i].nu == vw::YU && sy[i - 1].co[0] != NONE {
            sy[i].on = cn::N;
        }
    }
}

/// 1. A single final consonant that is not followed by a vowel-initial syllable becomes one of the 7
/// sounds. ㅎ (aspiration, silence) and doubles (simplified later) are left alone.
pub(crate) fn neutralise(sy: &mut [Syl]) {
    let n = sy.len();
    for i in 0..n {
        if sy[i].co[1] != NONE {
            continue;
        }
        let c = sy[i].co[0];
        if c == NONE || c == cn::H || c == cn::NG {
            continue;
        }
        let vowel_follows = i + 1 < n && sy[i + 1].on == cn::NG;
        if vowel_follows {
            continue;
        }
        sy[i].co[0] = neutral_of(c);
    }
}

/// 2. A final consonant moves onto a following vowel-initial syllable (연음): 한국어 -> 한구거. Of a double
/// final only the second consonant moves (닭이 -> 달기); a moved ㅅ of a double is tense (값이 -> 갑씨);
/// ㅎ is silent (좋아 -> 조아, 많아 -> 마나); ㅇ never moves.
pub(crate) fn liaison(sy: &mut [Syl]) {
    let n = sy.len();
    for i in 0..n.saturating_sub(1) {
        if sy[i + 1].on != cn::NG || sy[i].co[0] == NONE {
            continue;
        }
        let nu = sy[i + 1].nu;
        if sy[i].co[1] != NONE {
            let mut moved = sy[i].co[1];
            sy[i].co[1] = NONE;
            if plant_ko(3) {
                sy[i].co[0] = NONE;
            }
            if moved == cn::S {
                moved = cn::SS;
            }
            if moved != cn::H {
                sy[i + 1].on = palatalise_pair(moved, nu);
            } else {
                // ㅎ is silent and the consonant before it moves instead (많아 -> 마나, 싫어 -> 시러)
                let first = sy[i].co[0];
                sy[i].co[0] = NONE;
                if first != cn::NG && first != NONE {
                    sy[i + 1].on = palatalise_pair(first, nu);
                }
            }
        } else {
            let c = sy[i].co[0];
            if c == cn::NG || plant_ko(2) {
                continue;
            }
            sy[i].co[0] = NONE;
            if c != cn::H {
                sy[i + 1].on = palatalise_pair(c, nu);
            }
        }
    }
}

/// 3. A double final before a consonant or at the end keeps one consonant (ㄳ ㄱ, ㄵ ㄴ, ㄺ ㄱ (ㄹ before
/// ㄱ), ㄻ ㅁ, ㄼ ㄹ, ㄽ ㄹ, ㄾ ㄹ, ㄿ ㅂ, ㅄ ㅂ) and a lax onset after it is tense (앉다 -> 안따). ㄶ and ㅀ are
/// kept for `aspirate`. Before a ㅎ onset the dropped consonant aspirates it (읽히다 -> 일키다).
pub(crate) fn simplify(sy: &mut [Syl]) {
    let n = sy.len();
    for i in 0..n {
        let c0 = sy[i].co[0];
        let c1 = sy[i].co[1];
        if c1 == NONE || c0 == NONE {
            continue;
        }
        if c1 == cn::H {
            continue;
        }
        let next_on = if i + 1 < n { sy[i + 1].on } else { NONE };
        if next_on == cn::H {
            let a = match c1 {
                cn::G => cn::K,
                cn::J => cn::CH,
                cn::B => cn::P,
                cn::T => cn::T,
                _ => NONE,
            };
            if a != NONE {
                sy[i + 1].on = a;
                sy[i].co = [c0, NONE];
                continue;
            }
        }
        let keep = match (c0, c1) {
            (cn::G, cn::S) => cn::G,
            (cn::N, cn::J) => cn::N,
            (cn::R, cn::G) => {
                if next_on == cn::G {
                    cn::R
                } else {
                    cn::G
                }
            }
            (cn::R, cn::M) => cn::M,
            (cn::R, cn::B) => {
                if plant_ko(4) {
                    cn::B
                } else {
                    cn::R
                }
            }
            (cn::R, cn::S) | (cn::R, cn::T) => cn::R,
            (cn::R, cn::P) => cn::B,
            (cn::B, cn::S) => cn::B,
            _ => c0,
        };
        sy[i].co = [keep, NONE];
        if i + 1 < n && is_lax(next_on) {
            sy[i + 1].on = tense_of(next_on);
        }
    }
}

/// 4. Nasalisation: ㄱ ㄷ ㅂ before ㄴ ㅁ become ㅇ ㄴ ㅁ (국물 -> 궁물); an onset ㄹ after any final but ㄴ
/// and ㄹ becomes ㄴ first (독립 -> 독닙 -> 동닙); a final ㅎ before ㄴ ㅁ is ㄴ (놓는 -> 논는).
pub(crate) fn nasalise(sy: &mut [Syl]) {
    let n = sy.len();
    for i in 0..n.saturating_sub(1) {
        let c = sy[i].co[0];
        if c == NONE || sy[i].co[1] != NONE {
            continue;
        }
        let mut on = sy[i + 1].on;
        if on == cn::R && c != cn::N && c != cn::R && c != cn::H {
            sy[i + 1].on = cn::N;
            on = cn::N;
        }
        if on == cn::N || on == cn::M {
            if plant_ko(5) && c == cn::G {
                continue;
            }
            sy[i].co[0] = match c {
                cn::G => cn::NG,
                cn::D => cn::N,
                cn::B => cn::M,
                cn::H => cn::N,
                other => other,
            };
        }
    }
}

/// 5. Lateralisation: ㄴ + ㄹ and ㄹ + ㄴ are both ㄹㄹ (신라 -> 실라, 칼날 -> 칼랄).
pub(crate) fn lateralise(sy: &mut [Syl]) {
    let n = sy.len();
    for i in 0..n.saturating_sub(1) {
        let c = sy[i].co[0];
        if c == NONE || sy[i].co[1] != NONE {
            continue;
        }
        let on = sy[i + 1].on;
        if c == cn::N && on == cn::R && !plant_ko(6) {
            sy[i].co[0] = cn::R;
        } else if c == cn::R && on == cn::N {
            sy[i + 1].on = cn::R;
        }
    }
}

/// 6. Tensification (경음화): ㄱ ㄷ ㅂ ㅅ ㅈ after a final ㄱ ㄷ ㅂ (학교 -> 학꾜, 옷도 -> 옫또).
pub(crate) fn tensify(sy: &mut [Syl]) {
    if plant_ko(7) {
        return;
    }
    let n = sy.len();
    for i in 0..n.saturating_sub(1) {
        let c = sy[i].co[0];
        if sy[i].co[1] != NONE {
            continue;
        }
        if (c == cn::G || c == cn::D || c == cn::B) && is_lax(sy[i + 1].on) {
            sy[i + 1].on = tense_of(sy[i + 1].on);
        }
    }
}

/// 7. ㅎ: a final ㅎ (alone or after ㄴ ㄹ) aspirates a following ㄱ ㄷ ㅈ ㅂ and tenses a following ㅅ
/// (좋다 -> 조타, 닿소 -> 다쏘); a final ㄱ ㄷ ㅂ before an onset ㅎ aspirates it (먹히다 -> 머키다, 닫히다 ->
/// 다치다). A final ㅎ that does not meet any of these is ㄷ (or the consonant before it).
pub(crate) fn aspirate(sy: &mut [Syl]) {
    let n = sy.len();
    for i in 0..n {
        let c0 = sy[i].co[0];
        let c1 = sy[i].co[1];
        let has_h2 = c1 == cn::H;
        let has_h1 = c0 == cn::H && c1 == NONE;
        if has_h1 || has_h2 {
            let first = if has_h2 { c0 } else { NONE };
            let next_on = if i + 1 < n { sy[i + 1].on } else { NONE };
            let a = match next_on {
                cn::G => cn::K,
                cn::D => cn::T,
                cn::J => cn::CH,
                cn::B => cn::P,
                cn::S => cn::SS,
                _ => NONE,
            };
            if a != NONE {
                if !plant_ko(8) {
                    sy[i + 1].on = a;
                }
                sy[i].co = [first, NONE];
            } else {
                sy[i].co = [if first != NONE { first } else { cn::D }, NONE];
            }
            continue;
        }
        if c0 != NONE && c1 == NONE && i + 1 < n && sy[i + 1].on == cn::H {
            let c = neutral_of(c0);
            if c == cn::G || c == cn::D || c == cn::B {
                let a = aspirated_of(c, sy[i + 1].nu);
                if a != NONE {
                    sy[i + 1].on = a;
                    sy[i].co[0] = NONE;
                }
            }
        }
    }
}

/// 8. Whatever final consonant is left becomes one of the 7 sounds (a stray double keeps its first).
pub(crate) fn finish(sy: &mut [Syl]) {
    for s in sy.iter_mut() {
        if s.co[1] != NONE {
            s.co[1] = NONE;
        }
        if s.co[0] != NONE {
            s.co[0] = neutral_of(s.co[0]);
        }
    }
}

/// All the rules, in order.
pub(crate) fn apply_rules(sy: &mut Vec<Syl>) {
    n_insertion(sy);
    neutralise(sy);
    liaison(sy);
    simplify(sy);
    nasalise(sy);
    lateralise(sy);
    tensify(sy);
    aspirate(sy);
    finish(sy);
}

// ------------------------------------------------------------------------------------------ phones

fn palatal_follow(nu: u8) -> bool {
    matches!(nu, vw::I | vw::YA | vw::YAE | vw::YEO | vw::YE | vw::YO | vw::YU | vw::WI)
}

/// The phone of an onset (`None` for the silent ㅇ).
pub(crate) fn onset_phone(on: u8, nu: u8, voiced: bool, prev_r: bool) -> Option<Phone> {
    let voiced = voiced && !plant_ko(10);
    Some(match on {
        cn::G => {
            if voiced {
                pk::KG
            } else {
                pk::K
            }
        }
        cn::GG => pk::KK,
        cn::K => pk::KH,
        cn::D => {
            if voiced {
                pk::TD
            } else {
                pk::T
            }
        }
        cn::DD => pk::TT,
        cn::T => pk::TH,
        cn::B => {
            if voiced {
                pk::PB
            } else {
                pk::P
            }
        }
        cn::BB => pk::PP,
        cn::P => pk::PH,
        cn::J => {
            if voiced {
                pk::CZ
            } else {
                pk::C
            }
        }
        cn::JJ => pk::CC,
        cn::CH => pk::CH,
        cn::S => {
            if palatal_follow(nu) {
                pk::SH
            } else {
                pk::S
            }
        }
        cn::SS => {
            if palatal_follow(nu) {
                pk::SSH
            } else {
                pk::SS
            }
        }
        cn::H => pk::H,
        cn::N => pk::N,
        cn::M => pk::M,
        cn::R => {
            if prev_r {
                pk::L
            } else {
                pk::R
            }
        }
        _ => return None,
    })
}

/// The phones of a vowel (a glide and a vowel, or one vowel) after this onset.
pub(crate) fn nucleus_phones(on: u8, nu: u8, out: &mut Vec<Phone>) {
    let mut v: Vec<Phone> = match nu {
        vw::A => vec![pk::A],
        vw::AE | vw::E => vec![pk::E],
        vw::YA => vec![pk::J, pk::A],
        vw::YAE | vw::YE => vec![pk::J, pk::E],
        vw::EO => vec![if plant_ko(11) { pk::O } else { pk::EO }],
        vw::YEO => vec![pk::J, pk::EO],
        vw::O => vec![pk::O],
        vw::WA => vec![pk::W, pk::A],
        vw::WAE | vw::OE | vw::WE => vec![pk::W, pk::E],
        vw::YO => vec![pk::J, pk::O],
        vw::U => vec![pk::U],
        vw::WO => vec![pk::W, pk::EO],
        vw::WI => vec![pk::W, pk::I],
        vw::YU => vec![pk::J, pk::U],
        vw::EU => vec![pk::EU],
        vw::YI => vec![pk::EU, pk::I],
        _ => vec![pk::I],
    };
    // ㅈ ㅉ ㅊ + a y-vowel is the plain vowel (져 = 저)
    if (on == cn::J || on == cn::JJ || on == cn::CH) && v.len() == 2 && v[0] == pk::J && !plant_ko(13) {
        v.remove(0);
    }
    // ㅖ after a consonant other than ㅇ ㄹ is ㅔ (시계 = 시게)
    if nu == vw::YE && on != cn::NG && on != cn::R && v.len() == 2 {
        v.remove(0);
    }
    // ㅢ after a consonant is ㅣ (희 = 히)
    if nu == vw::YI && on != cn::NG && !plant_ko(12) {
        v = vec![pk::I];
    }
    out.extend(v);
}

fn coda_phone(c: u8) -> Option<Phone> {
    match c {
        cn::G => Some(pk::K),
        cn::D => Some(pk::T),
        cn::B => Some(pk::P),
        cn::N => Some(pk::N),
        cn::M => Some(pk::M),
        cn::NG => Some(pk::NG),
        cn::R => Some(pk::L),
        _ => None,
    }
}

/// The phones of the syllables after the rules. The lax stops are voiced after a vowel or a sonorant
/// final (not at the start of the word); a stress mark comes first when the word has two syllables or more.
pub(crate) fn to_phones(sy: &[Syl]) -> Vec<Phone> {
    let mut out: Vec<Phone> = Vec::new();
    if FIRST_SYLLABLE_STRESS && sy.len() >= 2 && !plant_ko(15) {
        out.push(pk::STRESS);
    }
    for i in 0..sy.len() {
        let prev = if i > 0 { sy[i - 1].co[0] } else { NONE };
        let voiced = i > 0 && (prev == NONE || prev == cn::N || prev == cn::M || prev == cn::NG || prev == cn::R);
        let prev_r = i > 0 && prev == cn::R;
        if let Some(p) = onset_phone(sy[i].on, sy[i].nu, voiced, prev_r) {
            out.push(p);
        }
        nucleus_phones(sy[i].on, sy[i].nu, &mut out);
        if let Some(p) = coda_phone(sy[i].co[0]) {
            out.push(p);
        }
    }
    out
}

/// The phones of a word by the rules only (no lexicon).
pub(crate) fn rule_phones(word: &str) -> Vec<Phone> {
    let mut sy = parse_syllables(word);
    if sy.is_empty() {
        return Vec::new();
    }
    apply_rules(&mut sy);
    to_phones(&sy)
}

/// The phones of a word: the lexicon first, then the rules. Empty when the word has no Hangul syllable.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    if let Some(p) = super::ko_lex::lookup(word) {
        return p.to_vec();
    }
    rule_phones(word)
}

/// The name of a Latin letter in Korean (에이 비 씨 ...), `None` for any other character.
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    Some(match c.to_ascii_lowercase() {
        'a' => "에이",
        'b' => "비",
        'c' => "씨",
        'd' => "디",
        'e' => "이",
        'f' => "에프",
        'g' => "지",
        'h' => "에이치",
        'i' => "아이",
        'j' => "제이",
        'k' => "케이",
        'l' => "엘",
        'm' => "엠",
        'n' => "엔",
        'o' => "오",
        'p' => "피",
        'q' => "큐",
        'r' => "알",
        's' => "에스",
        't' => "티",
        'u' => "유",
        'v' => "브이",
        'w' => "더블유",
        'x' => "엑스",
        'y' => "와이",
        'z' => "제트",
        _ => return None,
    })
}
