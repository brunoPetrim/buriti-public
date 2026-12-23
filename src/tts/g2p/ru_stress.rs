//! Word stress of Russian, which the spelling does not write.
//!
//! Order: a single vowel; the letter ё (always stressed); the stress lexicon (`ru_stress.txt`, exact
//! forms, fixed-stem and ending-stress stems); then the RULES below for the words the lexicon does not
//! know. The rules are the predictable patterns of the language (suffix families and the most frequent
//! default); they are right for most regular derived words and wrong for many native roots, which the
//! lexicon has to cover. WRITTEN FROM THE AUTHOR'S KNOWLEDGE, needs a native read.

use super::ru_lex;

pub(crate) fn is_vowel(c: char) -> bool {
    matches!(c, 'а' | 'е' | 'ё' | 'и' | 'о' | 'у' | 'ы' | 'э' | 'ю' | 'я')
}

fn vowel_positions(w: &[char]) -> Vec<usize> {
    (0..w.len()).filter(|&i| is_vowel(w[i])).collect()
}

fn ends(w: &[char], suf: &str) -> bool {
    let s: Vec<char> = suf.chars().collect();
    w.len() >= s.len() && w[w.len() - s.len()..] == s[..]
}

fn count(suf: &str) -> usize {
    suf.chars().count()
}

/// The last vowel of `vp` strictly before position `before`.
fn vowel_before(vp: &[usize], before: usize) -> Option<usize> {
    vp.iter().rev().copied().find(|&p| p < before)
}

// suffixes whose first letter is the stressed "и" (-ировать family)
const IR: &[&str] = &[
    "ировать", "ироваться", "ировал", "ировала", "ировали", "ировало", "ировался", "ировалась", "ировались", "ирую", "ируешь", "ирует", "ируем", "ируете", "ируют", "ируя", "ируй", "ируйте", "ированный", "ированная", "ированное", "ированные", "ирование", "ирования", "ированию", "ированием", "ировании", "ировка", "ировки", "ировке", "ировку", "ировкой",
];

// suffixes where the stress is on the "а" (third letter) of -овать / -евать
const OVA: &[&str] = &[
    "овать", "евать", "оваться", "еваться", "овал", "овала", "овали", "овало", "евал", "евала", "евали", "евало", "овался", "овалась", "овались", "евался", "евалась", "евались",
];

// the stress is on the vowel BEFORE the suffix
const BEFORE: &[&str] = &[
    // -ция
    "ция", "ции", "цию", "цией", "циях", "циям", "циями",
    // -ость
    "ость", "ости", "остью", "остей", "остям", "остях", "остями",
    // -ние, -тие
    "ние", "ния", "нию", "нием", "нии", "ний", "ниям", "ниями", "ниях", "тие", "тия", "тии", "тию", "тием", "тий",
    // -тельство, -тель
    "тельство", "тельства", "тельству", "тельством", "тельстве", "тель", "теля", "телю", "телем", "теле", "тели", "телей", "телям", "телями", "телях",
    // -ывать / -ивать
    "ывать", "ивать", "ываться", "иваться", "ывал", "ивал", "ывала", "ивала", "ывали", "ивали", "ывало", "ивало", "ываю", "иваю", "ываешь", "иваешь", "ывает", "ивает", "ываем", "иваем", "ываете", "иваете", "ывают", "ивают", "ывался", "ивался", "ывалась", "ивалась", "ывались", "ивались", "ывание", "ивание", "ывания", "ивания",
];

// the stress is on the first letter of the suffix (-изм, -ист)
const ON_SUFFIX: &[&str] = &[
    "изм", "изма", "изму", "измом", "изме", "измы", "измов", "ист", "иста", "исту", "истом", "исте", "исты", "истов", "истам", "истами", "истах", "истка", "истки", "истке", "истку", "истки", "истический", "истическая", "истическое", "истические",
];

const ADJ: &[&str] = &[
    "ыми", "ими", "ого", "его", "ому", "ему", "ый", "ий", "ая", "яя", "ое", "ее", "ые", "ие", "ым", "им", "ом", "ем", "ых", "их", "ую", "юю", "ой", "ей",
];

/// The char index of the stressed vowel of a lowercase word (no marks); `None` for a word without a vowel.
pub(crate) fn stress_index(w: &[char]) -> Option<usize> {
    let vp = vowel_positions(w);
    if vp.is_empty() {
        return None;
    }
    if vp.len() == 1 {
        return Some(vp[0]);
    }
    if let Some(&p) = vp.iter().find(|&&p| w[p] == 'ё') {
        return Some(p);
    }
    let s: String = w.iter().collect();
    if let Some(i) = ru_lex::lookup_stress(&s) {
        if i < w.len() && is_vowel(w[i]) {
            return Some(i);
        }
    }
    Some(rule_stress(w, &vp))
}

/// The stress of an unknown word by the suffix families and the defaults (at least two vowels).
pub(crate) fn rule_stress(w: &[char], vp: &[usize]) -> usize {
    let n = vp.len();
    let len = w.len();
    if n == 1 {
        return vp[0];
    }
    for suf in IR {
        if ends(w, suf) {
            return len - count(suf);
        }
    }
    for suf in OVA {
        if ends(w, suf) {
            return len - count(suf) + 2;
        }
    }
    for suf in BEFORE {
        if ends(w, suf) {
            if let Some(p) = vowel_before(vp, len - count(suf)) {
                return p;
            }
        }
    }
    for suf in ON_SUFFIX {
        if ends(w, suf) && len > count(suf) {
            return len - count(suf);
        }
    }
    // -ический, -ичный: the stress is on the "и"
    for pat in ["ическ", "ичн"] {
        let p: Vec<char> = pat.chars().collect();
        if len > p.len() {
            let mut k = len - p.len();
            loop {
                if w[k..k + p.len()] == p[..] {
                    return k;
                }
                if k == 0 {
                    break;
                }
                k -= 1;
            }
        }
    }
    // -ский, -ская ...: the vowel before "ск"
    for suf in ["ский", "ская", "ское", "ские", "ского", "скому", "ским", "ском", "ской", "скую", "ских", "скими"] {
        if ends(w, suf) {
            if let Some(p) = vowel_before(vp, len - count(suf)) {
                return p;
            }
        }
    }
    // -ство and similar: the syllable before the last
    for suf in ["ство", "ства", "ству", "ством", "стве"] {
        if ends(w, suf) && n >= 2 {
            return vp[n - 2];
        }
    }
    // -ться, -ть (infinitives): the vowel before -ть
    if ends(w, "ться") {
        if let Some(p) = vowel_before(vp, len - 4) {
            return p;
        }
    }
    if ends(w, "ть") {
        if let Some(p) = vowel_before(vp, len - 2) {
            return p;
        }
    }
    // past tense -л, -ла, -ло, -ли after a vowel
    if len >= 3 && w[len - 1] == 'л' && is_vowel(w[len - 2]) {
        return len - 2;
    }
    if len >= 4 && w[len - 2] == 'л' && matches!(w[len - 1], 'а' | 'о' | 'и') && is_vowel(w[len - 3]) {
        return len - 3;
    }
    // adjectives: the last vowel of the stem; -ой is stressed on the ending
    for suf in ADJ {
        if ends(w, suf) && len >= count(suf) + 3 {
            let stem_len = len - count(suf);
            if *suf == "ой" {
                return stem_len;
            }
            if let Some(p) = vowel_before(vp, stem_len) {
                return p;
            }
        }
    }
    // default: a word that ends in a vowel is stressed on the syllable before the last;
    // a word that ends in a consonant or a soft sign on the last, except the suffixes -ник -чик -щик
    let lastc = w[len - 1];
    if is_vowel(lastc) {
        return vp[n - 2];
    }
    if ends(w, "ник") || ends(w, "чик") || ends(w, "щик") || ends(w, "ница") {
        return vp[n - 2];
    }
    vp[n - 1]
}
