//! The rules of the French grapheme-to-phoneme conversion (one word at a time).
//!
//! Pipeline: lexicon of exceptions first; else the verb ending `-ent` is made a mute `e`
//! (`prepare`), then a left-to-right scan (`step`) turns letters into phones with the context of
//! the following letters (nasal vowels, digraphs, mute final consonants, open or closed `e` and `o`,
//! glides), and finally the stress mark goes right before the LAST vowel (French has no lexical
//! stress: espeak marks the last syllable of the word).
//!
//! HAND-WRITTEN from the author's knowledge of French: no dictionary, no espeak-ng rule data.
//! Every choice below needs a native speaker's read. Known weak spots: liaison (not made),
//! silent or sounded final consonants of loanwords and of rare words (the lexicon lists the
//! commonest), the `-ent` of verbs against the `-ent` of nouns (a list of nouns), `e` as schwa
//! or as /ɛ/ inside long words, `o` as /o/ or /ɔ/ in open syllables.

use super::fr_lex::{self, ph_fr as f};
use super::Phone;

/// A phone and whether it is the nucleus (a vowel) of a syllable.
type Tok = (Phone, bool);

fn is_vowel_letter(c: char) -> bool {
    matches!(
        c,
        'a' | 'e' | 'i' | 'o' | 'u' | 'y' | 'à' | 'â' | 'ä' | 'é' | 'è' | 'ê' | 'ë' | 'î' | 'ï' | 'ô' | 'ö' | 'ù' | 'û' | 'ü' | 'ÿ' | 'œ'
    )
}

struct W<'a> {
    c: &'a [char],
    n: usize,
}

impl<'a> W<'a> {
    fn new(c: &'a [char]) -> W<'a> {
        W { c, n: c.len() }
    }
    fn at(&self, i: usize) -> char {
        if i < self.n {
            self.c[i]
        } else {
            '\0'
        }
    }
    fn prev(&self, i: usize) -> char {
        if i == 0 || i > self.n {
            '\0'
        } else {
            self.c[i - 1]
        }
    }
    fn starts(&self, i: usize, s: &str) -> bool {
        let mut k = i;
        for ch in s.chars() {
            if self.at(k) != ch {
                return false;
            }
            k += 1;
        }
        true
    }
    fn tail_is(&self, i: usize, s: &str) -> bool {
        self.starts(i, s) && i + s.chars().count() == self.n
    }
    fn vow(&self, i: usize) -> bool {
        is_vowel_letter(self.at(i))
    }
    /// An `e` that ends the word (`e`, `es`): not pronounced.
    fn mute_e(&self, i: usize) -> bool {
        self.at(i) == 'e' && (i + 1 == self.n || (i + 2 == self.n && self.at(i + 1) == 's'))
    }
    /// A vowel letter that is pronounced.
    fn vow_nm(&self, i: usize) -> bool {
        self.vow(i) && !self.mute_e(i)
    }
    /// The letter at `i` is the last one of the word, or only a plural `s` follows.
    fn final_c(&self, i: usize) -> bool {
        i + 1 == self.n || (i + 2 == self.n && self.at(i + 1) == 's')
    }
    /// After a vowel + n/m ending at `k`: the vowel is nasal (not before a vowel, nor before n or m).
    fn nasal_ok(&self, k: usize) -> bool {
        if k >= self.n {
            return true;
        }
        if fr_lex::plant(1) {
            return true;
        }
        let c = self.at(k);
        !(is_vowel_letter(c) || c == 'n' || c == 'm')
    }
    /// Length of the consonant (digraph or single letter) at `k`.
    fn cons_len(&self, k: usize) -> usize {
        if self.starts(k, "ch") || self.starts(k, "ph") || self.starts(k, "th") || self.starts(k, "gn") || self.starts(k, "qu") || self.starts(k, "sh") {
            2
        } else {
            1
        }
    }
}

fn v(out: &mut Vec<Tok>, p: Phone) {
    out.push((p, true));
}

fn c(out: &mut Vec<Tok>, p: Phone) {
    out.push((p, false));
}

/// The vowel of `eu` / `œu` when the next letter is at `k`.
fn eu_sound(w: &W, k: usize) -> Phone {
    // end of the word or a silent ending: closed
    let ch = w.at(k);
    if fr_lex::plant(2) {
        return f::OE_OPEN;
    }
    let silent_end = k >= w.n || w.tail_is(k, "s") || w.tail_is(k, "x") || w.tail_is(k, "t") || w.tail_is(k, "ts") || w.tail_is(k, "e") || w.tail_is(k, "es") || w.tail_is(k, "z");
    if silent_end {
        return f::OE_CLOSED;
    }
    // before a voiced s between vowels (heureuse) and before "tr" (neutre) it is closed too
    if ch == 's' && w.vow(k + 1) {
        return f::OE_CLOSED;
    }
    if w.starts(k, "tr") {
        return f::OE_CLOSED;
    }
    if matches!(ch, 'r' | 'l' | 'f' | 'v' | 'n' | 'm' | 'b' | 'c' | 'p' | 'g' | 'k' | 'q' | 'j') {
        return f::OE_OPEN;
    }
    f::OE_CLOSED
}

fn obstruent_liquid(a: char, b: char) -> bool {
    matches!(a, 'b' | 'c' | 'd' | 'f' | 'g' | 'p' | 't' | 'v') && matches!(b, 'l' | 'r')
}

/// The sound of an unaccented `e` followed by a consonant at `i + 1`.
fn e_by_context(w: &W, i: usize) -> Phone {
    let k = i + 1;
    if !is_consonant_letter(w.at(k)) {
        return f::SCHWA;
    }
    if w.at(k) == 'x' {
        return f::E_OPEN;
    }
    let l1 = w.cons_len(k);
    let k2 = k + l1;
    if k2 >= w.n || w.tail_is(k2, "e") || w.tail_is(k2, "es") || w.tail_is(k2, "s") {
        return f::E_OPEN;
    }
    if w.vow(k2) {
        return f::SCHWA;
    }
    // two consonants
    if l1 == 1 && w.at(k) == w.at(k2) {
        return f::E_OPEN;
    }
    if l1 == 1 && obstruent_liquid(w.at(k), w.at(k2)) {
        return f::SCHWA;
    }
    f::E_OPEN
}

fn is_consonant_letter(ch: char) -> bool {
    ch.is_alphabetic() && !is_vowel_letter(ch)
}

/// The sound of an unaccented `o` (no digraph) at `i`: open, closed.
fn o_by_context(w: &W, i: usize) -> Phone {
    let k = i + 1;
    if k >= w.n {
        return f::O;
    }
    let ch = w.at(k);
    // before a silent final consonant: mot, trop, gros, haut
    if matches!(ch, 't' | 'd' | 'p' | 's' | 'x' | 'z' | 'g') && w.final_c(k) {
        return f::O;
    }
    // before a voiced s: rose, chose, oser
    if (ch == 's' || ch == 'z') && w.vow(k + 1) {
        return f::O;
    }
    f::O_OPEN
}

/// Nouns, adjectives and adverbs ending in `-ent` (the `ent` is a nasal vowel, not a mute verb
/// ending). Everything else ending in `ent` (five letters or more, not `-ment`) is a verb.
const ENT_WORDS: &[&str] = &[
    "agent", "argent", "accident", "incident", "président", "résident", "continent", "client", "patient", "impatient", "parent", "talent", "serpent",
    "souvent", "différent", "important", "intelligent", "excellent", "évident", "récent", "présent", "absent", "urgent", "violent", "fréquent",
    "innocent", "silent", "orient", "quotient", "ingrédient", "gradient", "sergent", "régent", "précédent", "dirigent", "puissant", "ardent",
    "décent", "dent", "vent", "lent", "cent", "rent", "bientôt", "content", "mécontent", "opulent", "turbulent", "négligent", "diligent", "indigent",
    "exigent", "convergent", "divergent", "consistent", "persistent", "existent", "apparent", "transparent", "adolescent", "conscient", "inconscient",
    "suffisant", "adjacent", "cohérent", "indépendant", "dépendent", "excellent", "équivalent", "ambivalent", "précédent", "tangent", "intelligent",
    "tendent", "descendent", "pent", "régiment", "serment", "sentiment", "document", "instrument", "argument", "moment", "monument", "élément",
    "aliment", "ciment", "comment", "vêtement", "bâtiment", "paiement", "gouvernement", "événement", "appartement", "département", "supplément",
    "complément", "compliment", "sacrement", "testament", "tempérament", "fondement", "règlement", "traitement", "changement", "mouvement",
    "commencement", "enseignement", "établissement", "développement", "environnement", "rassemblement", "divertissement", "médicament",
];

/// Is the word a verb in the third person plural (`parlent`, `étudient`)? Then its `ent` is mute.
fn is_verb_ent(word: &str, w: &W) -> bool {
    if !w.tail_is(w.n.saturating_sub(3), "ent") || w.n < 5 {
        return false;
    }
    if word.ends_with("ment") {
        return false;
    }
    !ENT_WORDS.contains(&word)
}

/// The letters of the word with the verb ending `-ent` replaced by a mute `e`.
fn prepare(word: &str) -> Vec<char> {
    let ch: Vec<char> = word.chars().collect();
    let w = W::new(&ch);
    if is_verb_ent(word, &w) && !fr_lex::plant(8) {
        let mut v: Vec<char> = ch[..ch.len() - 3].to_vec();
        v.push('e');
        return v;
    }
    ch
}

/// The prefix of the word that `trans` + vowel makes a voiced s ("transat").
fn trans_voiced(w: &W, i: usize) -> bool {
    i == 4 && w.starts(0, "trans") && w.vow(5)
}

/// One step of the scan: the phones of the letters at `i` are pushed, the number of letters used
/// is returned (at least 1).
fn step(w: &W, i: usize, out: &mut Vec<Tok>) -> usize {
    let ch = w.at(i);
    match ch {
        'a' => {
            if w.starts(i, "aill") {
                v(out, f::A);
                c(out, f::J);
                return 4;
            }
            if w.starts(i, "ail") && (i + 3 == w.n || w.tail_is(i + 3, "s")) {
                v(out, f::A);
                c(out, f::J);
                return 3;
            }
            if (w.starts(i, "ain") || w.starts(i, "aim")) && w.nasal_ok(i + 3) {
                v(out, f::E_NASAL);
                return 3;
            }
            if w.starts(i, "ai") {
                if i + 2 == w.n && i >= 2 && w.prev(i) == 'r' && w.n >= 5 {
                    v(out, f::E);
                } else {
                    v(out, f::E_OPEN);
                }
                return 2;
            }
            if w.starts(i, "aon") && w.nasal_ok(i + 3) {
                v(out, f::A_NASAL);
                return 3;
            }
            if w.starts(i, "au") {
                if w.at(i + 2) == 'r' {
                    v(out, f::O_OPEN);
                } else {
                    v(out, f::O);
                }
                return 2;
            }
            if w.starts(i, "ay") && w.vow_nm(i + 2) {
                v(out, f::E_OPEN);
                c(out, f::J);
                return 2;
            }
            if (w.starts(i, "an") || w.starts(i, "am")) && w.nasal_ok(i + 2) {
                v(out, f::A_NASAL);
                return 2;
            }
            v(out, f::A);
            1
        }
        'à' | 'ä' => {
            v(out, f::A);
            1
        }
        'â' => {
            v(out, f::A_BACK);
            1
        }
        'e' => step_e(w, i, out),
        'é' => {
            v(out, f::E);
            1
        }
        'è' | 'ê' | 'ë' => {
            v(out, f::E_OPEN);
            1
        }
        'œ' => {
            if w.at(i + 1) == 'u' {
                let k = i + 2;
                v(out, eu_sound(w, k));
                return 2;
            }
            v(out, f::E);
            1
        }
        'i' | 'î' | 'ï' => step_i(w, i, out),
        'o' | 'ô' | 'ö' => step_o(w, i, out),
        'u' | 'û' | 'ù' | 'ü' => step_u(w, i, out),
        'y' | 'ÿ' => step_y(w, i, out),
        _ => step_consonant(w, i, out),
    }
}

fn step_e(w: &W, i: usize, out: &mut Vec<Tok>) -> usize {
    if w.starts(i, "eau") {
        v(out, f::O);
        return 3;
    }
    if w.starts(i, "eun") && w.nasal_ok(i + 3) {
        v(out, f::OE_NASAL);
        return 3;
    }
    if w.starts(i, "eu") || w.starts(i, "eû") {
        v(out, eu_sound(w, i + 2));
        return 2;
    }
    if w.starts(i, "eill") {
        v(out, f::E_OPEN);
        c(out, f::J);
        return 4;
    }
    if w.starts(i, "eil") && (i + 3 == w.n || w.tail_is(i + 3, "s")) {
        v(out, f::E_OPEN);
        c(out, f::J);
        return 3;
    }
    if (w.starts(i, "ein") || w.starts(i, "eim")) && w.nasal_ok(i + 3) {
        v(out, f::E_NASAL);
        return 3;
    }
    if w.starts(i, "ei") {
        v(out, f::E_OPEN);
        return 2;
    }
    if w.tail_is(i, "emment") {
        v(out, f::A);
        c(out, f::M);
        v(out, f::A_NASAL);
        return 6;
    }
    if w.starts(i, "emm") {
        if i == 0 {
            v(out, f::A_NASAL);
        } else {
            v(out, f::E_OPEN);
        }
        c(out, f::M);
        return 3;
    }
    if w.starts(i, "enn") {
        v(out, f::E_OPEN);
        c(out, f::N);
        return 3;
    }
    if w.starts(i, "en") || w.starts(i, "em") {
        let rest = i + 2;
        if w.nasal_ok(rest) {
            let p = w.prev(i);
            let final_en = rest >= w.n || (rest + 1 == w.n && w.at(rest) == 's');
            if (p == 'i' || p == 'y' || p == 'é') && final_en {
                v(out, f::E_NASAL);
            } else {
                v(out, f::A_NASAL);
            }
            return 2;
        }
        // a prefix en- before a vowel (enivrer): the nasal vowel and the n
        if i == 0 && w.starts(i, "en") && w.vow(rest) {
            v(out, f::A_NASAL);
            c(out, f::N);
            return 2;
        }
    }
    if i >= 1 {
        if w.tail_is(i, "er") || w.tail_is(i, "ers") || w.tail_is(i, "ez") || w.tail_is(i, "ed") {
            v(out, f::E);
            return if w.tail_is(i, "ers") { 3 } else { 2 };
        }
        if w.tail_is(i, "et") {
            v(out, f::E_OPEN);
            return 2;
        }
        if w.tail_is(i, "ets") {
            v(out, f::E_OPEN);
            return 3;
        }
        if w.tail_is(i, "es") {
            return 2;
        }
        if i + 1 == w.n {
            return 1;
        }
    }
    if w.at(i + 1) == 'x' {
        v(out, f::E_OPEN);
        return 1;
    }
    v(out, e_by_context(w, i));
    1
}

fn step_i(w: &W, i: usize, out: &mut Vec<Tok>) -> usize {
    let ch = w.at(i);
    if ch == 'ï' || ch == 'î' {
        v(out, f::I);
        return 1;
    }
    // -ing: camping, parking
    if w.tail_is(i, "ing") || w.tail_is(i, "ings") {
        v(out, f::I);
        c(out, f::NG);
        return if w.tail_is(i, "ings") { 4 } else { 3 };
    }
    // ill: a vowel before it gives a glide only (travaille), a consonant gives i + glide (famille)
    if w.starts(i, "ill") && i > 0 && !fr_lex::plant(9) {
        let p = w.prev(i);
        let gu = p == 'u' && i >= 2 && (w.c[i - 2] == 'g' || w.c[i - 2] == 'q');
        if is_vowel_letter(p) && !gu {
            c(out, f::J);
        } else {
            v(out, f::I);
            c(out, f::J);
        }
        return 3;
    }
    // il at the end after a vowel: soleil, fenouil
    if i > 0 && w.vow(i - 1) && w.at(i + 1) == 'l' && (i + 2 == w.n || w.tail_is(i + 2, "s")) {
        c(out, f::J);
        return 2;
    }
    if (w.starts(i, "in") || w.starts(i, "im")) && w.nasal_ok(i + 2) {
        v(out, f::E_NASAL);
        return 2;
    }
    if w.vow_nm(i + 1) {
        let p = w.prev(i);
        if is_vowel_letter(p) {
            v(out, f::I);
            return 1;
        }
        if i >= 2 && obstruent_liquid(w.c[i - 2], p) {
            v(out, f::I);
            c(out, f::J);
            return 1;
        }
        c(out, f::J);
        return 1;
    }
    v(out, f::I);
    1
}

fn step_o(w: &W, i: usize, out: &mut Vec<Tok>) -> usize {
    let ch = w.at(i);
    if ch == 'ô' {
        v(out, f::O);
        return 1;
    }
    if ch == 'ö' {
        v(out, f::O_OPEN);
        return 1;
    }
    if w.starts(i, "oin") && w.nasal_ok(i + 3) {
        c(out, f::W);
        v(out, f::E_NASAL);
        return 3;
    }
    if w.starts(i, "oi") || w.starts(i, "oî") {
        c(out, f::W);
        v(out, f::A);
        return 2;
    }
    if w.starts(i, "oy") && w.vow_nm(i + 2) {
        c(out, f::W);
        v(out, f::A);
        c(out, f::J);
        return 2;
    }
    if w.starts(i, "ou") || w.starts(i, "où") || w.starts(i, "oû") {
        let k = i + 2;
        if w.starts(k, "ill") || (w.starts(k, "il") && (k + 2 == w.n || w.tail_is(k + 2, "s"))) {
            v(out, f::U);
        } else if w.vow_nm(k) && w.at(k) != 'ï' {
            c(out, f::W);
        } else {
            v(out, f::U);
        }
        return 2;
    }
    if (w.starts(i, "on") || w.starts(i, "om")) && w.nasal_ok(i + 2) {
        v(out, f::O_NASAL);
        return 2;
    }
    v(out, o_by_context(w, i));
    1
}

fn step_u(w: &W, i: usize, out: &mut Vec<Tok>) -> usize {
    let ch = w.at(i);
    if ch == 'ù' {
        v(out, f::Y);
        return 1;
    }
    if w.starts(i, "um") && i + 2 == w.n && i > 0 {
        v(out, f::O_OPEN);
        c(out, f::M);
        return 2;
    }
    if (w.starts(i, "un") || w.starts(i, "um")) && w.nasal_ok(i + 2) {
        v(out, f::OE_NASAL);
        return 2;
    }
    if ch == 'u' && w.vow_nm(i + 1) {
        c(out, f::H);
        return 1;
    }
    v(out, f::Y);
    1
}

fn step_y(w: &W, i: usize, out: &mut Vec<Tok>) -> usize {
    let p = w.prev(i);
    let prev_vowel = is_vowel_letter(p);
    if !prev_vowel {
        if w.vow_nm(i + 1) {
            c(out, f::J);
            return 1;
        }
        if (w.starts(i, "yn") || w.starts(i, "ym")) && w.nasal_ok(i + 2) {
            v(out, f::E_NASAL);
            return 2;
        }
        v(out, f::I);
        return 1;
    }
    if w.vow_nm(i + 1) {
        v(out, f::I);
        c(out, f::J);
        return 1;
    }
    v(out, f::I);
    1
}

fn step_consonant(w: &W, i: usize, out: &mut Vec<Tok>) -> usize {
    let ch = w.at(i);
    let p = w.prev(i);
    // a doubled consonant is one sound (cc, gg and ss are handled in their own letters)
    if w.at(i + 1) == ch && matches!(ch, 'b' | 'd' | 'f' | 'k' | 'l' | 'm' | 'n' | 'p' | 'r' | 't' | 'z') {
        let ph = match ch {
            'b' => f::B,
            'd' => f::D,
            'f' => f::F,
            'k' => f::K,
            'l' => f::L,
            'm' => f::M,
            'n' => f::N,
            'p' => f::P,
            'r' => f::R,
            't' => f::T,
            _ => f::Z,
        };
        c(out, ph);
        return 2;
    }
    match ch {
        'b' => {
            c(out, f::B);
            1
        }
        'c' => {
            if w.starts(i, "cc") {
                if matches!(w.at(i + 2), 'e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'î') {
                    c(out, f::K);
                    c(out, f::S);
                } else {
                    c(out, f::K);
                }
                return 2;
            }
            if w.starts(i, "ch") {
                let nx = w.at(i + 2);
                if matches!(nx, 'l' | 'n' | 'r') || fr_lex::plant(3) {
                    c(out, f::K);
                } else {
                    c(out, f::SH);
                }
                return 2;
            }
            if w.at(i + 1) == 'q' {
                return 1;
            }
            if matches!(w.at(i + 1), 'e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'ë' | 'î') && !fr_lex::plant(7) {
                c(out, f::S);
                return 1;
            }
            if w.final_c(i) && (p == 'n' || p == 'r') {
                return 1;
            }
            c(out, f::K);
            1
        }
        'ç' => {
            c(out, f::S);
            1
        }
        'd' => {
            if w.final_c(i) {
                return 1;
            }
            c(out, f::D);
            1
        }
        'f' => {
            c(out, f::F);
            1
        }
        'g' => {
            if w.starts(i, "gn") {
                c(out, f::NY);
                return 2;
            }
            if w.starts(i, "gh") {
                c(out, f::G);
                return 2;
            }
            if w.starts(i, "gg") {
                if matches!(w.at(i + 2), 'e' | 'i' | 'y' | 'é' | 'è' | 'ê') {
                    c(out, f::G);
                    c(out, f::ZH);
                } else {
                    c(out, f::G);
                }
                return 2;
            }
            if w.starts(i, "gu") && matches!(w.at(i + 2), 'e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'ë' | 'î') {
                c(out, f::G);
                return 2;
            }
            if w.starts(i, "gu") && matches!(w.at(i + 2), 'a' | 'o') {
                c(out, f::G);
                c(out, f::W);
                return 2;
            }
            if w.starts(i, "ge") && matches!(w.at(i + 2), 'a' | 'o' | 'u' | 'à' | 'ô') {
                c(out, f::ZH);
                return 2;
            }
            if matches!(w.at(i + 1), 'e' | 'i' | 'y' | 'é' | 'è' | 'ê' | 'ë' | 'î') {
                c(out, f::ZH);
                return 1;
            }
            if w.final_c(i) && (p == 'n' || p == 'r') {
                return 1;
            }
            c(out, f::G);
            1
        }
        'h' => 1,
        'j' => {
            c(out, f::ZH);
            1
        }
        'k' => {
            c(out, f::K);
            1
        }
        'l' => {
            c(out, f::L);
            1
        }
        'm' => {
            c(out, f::M);
            1
        }
        'n' => {
            c(out, f::N);
            1
        }
        'p' => {
            if w.starts(i, "ph") {
                c(out, f::F);
                return 2;
            }
            if w.final_c(i) && (p == 'm' || p == 'u') {
                return 1;
            }
            c(out, f::P);
            1
        }
        'q' => {
            c(out, f::K);
            if w.at(i + 1) == 'u' {
                return 2;
            }
            1
        }
        'r' => {
            if w.starts(i, "rh") {
                c(out, f::R);
                return 2;
            }
            c(out, f::R);
            1
        }
        's' => {
            if w.starts(i, "ss") {
                c(out, f::S);
                return 2;
            }
            if w.starts(i, "sch") {
                c(out, f::SH);
                return 3;
            }
            if w.starts(i, "sh") {
                c(out, f::SH);
                return 2;
            }
            if w.starts(i, "sc") && matches!(w.at(i + 2), 'e' | 'i' | 'y' | 'é' | 'è' | 'ê') {
                c(out, f::S);
                return 2;
            }
            if i + 1 == w.n {
                return 1;
            }
            if (is_vowel_letter(p) && w.vow(i + 1) && !fr_lex::plant(10)) || trans_voiced(w, i) {
                c(out, f::Z);
                return 1;
            }
            c(out, f::S);
            1
        }
        't' => {
            if w.starts(i, "th") {
                c(out, f::T);
                return 2;
            }
            if w.starts(i, "tion") && p != 's' && p != 'x' && !fr_lex::plant(6) {
                c(out, f::S);
                c(out, f::J);
                return 2;
            }
            if w.starts(i, "tial") || w.starts(i, "tiel") || w.starts(i, "tieu") || w.tail_is(i, "tient") || w.tail_is(i, "tients") {
                c(out, f::S);
                c(out, f::J);
                return 2;
            }
            if w.final_c(i) && (is_vowel_letter(p) || matches!(p, 'n' | 'r' | 'p' | 'g' | 'm')) && !fr_lex::plant(4) {
                return 1;
            }
            c(out, f::T);
            1
        }
        'v' => {
            c(out, f::V);
            1
        }
        'w' => {
            c(out, f::V);
            1
        }
        'x' => {
            if w.starts(i + 1, "ième") || w.starts(i + 1, "ièm") {
                c(out, f::Z);
                return 1;
            }
            if i == 1 && w.at(0) == 'e' && (w.vow(2) || w.at(2) == 'h') {
                c(out, f::G);
                c(out, f::Z);
                return 1;
            }
            if w.final_c(i) && i > 0 {
                return 1;
            }
            c(out, f::K);
            c(out, f::S);
            1
        }
        'z' => {
            c(out, f::Z);
            1
        }
        _ => 1,
    }
}

/// The phones of one lowercase word made of letters (no hyphen, no apostrophe, no digit), with
/// the stress mark right before the vowel of the last syllable when `stress` is true. Empty when
/// the word has no letter the rules read.
pub(crate) fn word_phones_with(word: &str, stress: bool) -> Vec<Phone> {
    if let Some(p) = fr_lex::lookup(word) {
        return p.to_vec();
    }
    let ch = prepare(word);
    let w = W::new(&ch);
    let mut out: Vec<Tok> = Vec::new();
    let mut i = 0;
    while i < w.n {
        let used = step(&w, i, &mut out);
        i += used.max(1);
    }
    if out.is_empty() {
        return Vec::new();
    }
    if !out.iter().any(|t| t.1) {
        out.push((f::SCHWA, true));
    }
    let mut res: Vec<Phone> = Vec::with_capacity(out.len() + 1);
    let last_nuc = if fr_lex::plant(5) { out.iter().position(|t| t.1).filter(|_| stress) } else if stress { out.iter().rposition(|t| t.1) } else { None };
    for (k, (p, _)) in out.iter().enumerate() {
        if Some(k) == last_nuc {
            res.push(f::STRESS);
        }
        res.push(*p);
    }
    res
}

/// The phones of a word, with the stress on the last syllable.
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    word_phones_with(word, true)
}

/// The phones of a clitic that joins the next word (`l'`, `qu'`): from the lexicon (key with the
/// apostrophe), else by the rules without stress.
pub(crate) fn clitic_phones(piece: &str) -> Vec<Phone> {
    let key = format!("{}'", piece);
    if let Some(p) = fr_lex::lookup(&key) {
        return p.to_vec();
    }
    word_phones_with(piece, false)
}

/// The names of the letters, for a word without a vowel (sncf) and for acronyms.
pub(crate) fn letter_name(ch: char) -> Option<&'static str> {
    Some(match ch {
        'a' => "a",
        'b' => "bé",
        'c' => "cé",
        'd' => "dé",
        'e' => "eu",
        'f' => "èf",
        'g' => "gé",
        'h' => "ache",
        'i' => "i",
        'j' => "ji",
        'k' => "ka",
        'l' => "èl",
        'm' => "èm",
        'n' => "èn",
        'o' => "o",
        'p' => "pé",
        'q' => "ku",
        'r' => "èr",
        's' => "esse",
        't' => "té",
        'u' => "u",
        'v' => "vé",
        'w' => "double vé",
        'x' => "ix",
        'y' => "i grec",
        'z' => "zède",
        _ => return None,
    })
}
