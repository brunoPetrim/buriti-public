//! Word to phones for Danish: the lexicon first, then the inflection of a lexicon word, then a
//! compound of two lexicon words, then the orthography rules.
//!
//! Everything inside works with the one-character CODES of `da.rs` (the lexicon notation); the last
//! step turns the codes into phones. Hand-written from the author's knowledge of the language
//! (no dictionary, no data of any other program); a native speaker must read the rules.
//!
//! The rules, in short (the Danish spelling is far from the sound):
//! - the first syllable is stressed, except after the unstressed prefixes be-, for-, ge- and in the
//!   endings -tion, -sion (stress on the ending), -ere (verbs), -or (-\u{f8}r) and -eri;
//! - a stressed vowel is LONG (length mark) when one consonant letter, or an r plus a consonant,
//!   follows it (or none); before a doubled letter or a cluster it is short. Long a is the front
//!   open vowel, short a is `a`, a before r is the back `\u{251}`; short u is `\u{254}`, short \u{f8} is `\u{153}`;
//! - the soft d: `\u{f0}` between vowels and after a vowel at the end; silent after n and l, and after r
//!   at the end; hard `d` at the start and after other consonants;
//! - the vowel r: `\u{250}` after a vowel before a consonant, at the end and before a final e (the e is
//!   lost: "bare"), also for the unstressed -er; `\u{281}` before a vowel and after a consonant;
//! - g after a vowel: with e a diphthong (`aI`), with o, u, \u{e5} a `\u{28a}` (or `w` before a vowel), with
//!   a before a vowel `j`, silent after i; v after a vowel before a consonant or at the end is
//!   `\u{28a}`; j after a vowel is `\u{26a}` (ej, \u{f8}j); hj, hv lose the h; sj, skj, ch are `\u{255}`, tj is `\u{2a8}`;
//! - an unstressed e is the schwa; the stod is NOT written by the rules (only the lexicon has it).

use super::da::phones_from_codes;
use super::da::plant;
use super::da_lex;
use super::Phone;

const AE: char = '\u{e6}';
const OE: char = '\u{f8}';
const AA: char = '\u{e5}';

/// The longest word the rules read (a longer one gives no phones and is spelled by the caller).
const MAX_WORD_LETTERS: usize = 200;

fn is_vowel(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y' | AE | OE | AA)
}

fn at(w: &[char], i: usize) -> char {
    if i < w.len() {
        w[i]
    } else {
        '\0'
    }
}

/// The way a letter is spelled out in Danish: (the written name, its codes); "w" is two words.
/// An empty list for a character that is not a letter of the language.
pub(crate) fn letter_pieces(c: char) -> Vec<(&'static str, &'static str)> {
    match c {
        'a' => vec![("a", "'E:")],
        'b' => vec![("be", "b'e:")],
        'c' => vec![("se", "s'e:")],
        'd' => vec![("de", "d'e:")],
        'e' => vec![("e", "'e:")],
        'f' => vec![("eff", "'Ef")],
        'g' => vec![("ge", "g'e:")],
        'h' => vec![("h\u{e5}", "h'O:")],
        'i' => vec![("i", "'i:")],
        'j' => vec![("j\u{e5}d", "j'O:D")],
        'k' => vec![("k\u{e5}", "k'O:")],
        'l' => vec![("ell", "'El")],
        'm' => vec![("emm", "'Em")],
        'n' => vec![("enn", "'En")],
        'o' => vec![("o", "'o:")],
        'p' => vec![("pe", "p'e:")],
        'q' => vec![("ku", "k'u:")],
        'r' => vec![("\u{e6}r", "'E6")],
        's' => vec![("ess", "'Es")],
        't' => vec![("te", "t'e:")],
        'u' => vec![("u", "'u:")],
        'v' => vec![("ve", "v'e:")],
        'w' => vec![("dobbelt", "d'Ob@lt"), ("ve", "v'e:")],
        'x' => vec![("eks", "'Egs")],
        'y' => vec![("y", "'y:")],
        'z' => vec![("s\u{e6}t", "s'Ed")],
        AE => vec![("\u{e6}", "'E:")],
        OE => vec![("\u{f8}", "'2:")],
        AA => vec![("\u{e5}", "'O:")],
        _ => Vec::new(),
    }
}

/// The phones of a lowercase word (empty for a word that is too long or has no letter).
pub(crate) fn word_phones(word: &str) -> Vec<Phone> {
    phones_from_codes(&word_codes(word))
}

/// The codes of a lowercase word: lexicon, inflection, compound, rules (in this order).
pub(crate) fn word_codes(word: &str) -> String {
    let w: String = word.chars().filter(|c| *c != '\'').collect();
    if w.is_empty() || w.chars().count() > MAX_WORD_LETTERS {
        return String::new();
    }
    if let Some(spec) = da_lex::lookup(&w) {
        return spec.to_string();
    }
    if let Some(c) = try_inflect(&w) {
        return c;
    }
    if let Some(c) = try_compound(&w) {
        return c;
    }
    rule_codes(&w)
}

/// (written ending, codes, the base must end in a schwa, the final schwa of the base is replaced).
const SUFFIXES: &[(&str, &str, bool, bool)] = &[
    ("erne", "6n@", false, false),
    ("rne", "6n@", true, true),
    ("ene", "@n@", false, false),
    ("ens", "@ns", false, false),
    ("ets", "@Ds", false, false),
    ("ede", "@D@", false, false),
    ("en", "@n", false, false),
    ("et", "@D", false, false),
    ("er", "6", false, false),
    ("es", "@s", false, false),
    ("ne", "n@", true, false),
    ("n", "n", true, false),
    ("r", "6", true, true),
    ("e", "@", false, false),
    ("s", "s", false, false),
];

/// A lexicon word plus a regular ending ("bilen", "pigerne", "bils").
fn try_inflect(w: &str) -> Option<String> {
    for (suf, codes, need_schwa, replace) in SUFFIXES.iter() {
        if !w.ends_with(suf) || w.len() < suf.len() + 2 {
            continue;
        }
        let base = &w[..w.len() - suf.len()];
        // a base of a single letter is never an inflection stem
        if base.chars().count() < 2 {
            continue;
        }
        let spec = match da_lex::lookup(base) {
            Some(s) => s,
            None => continue,
        };
        if !spec.contains('\'') {
            continue;
        }
        let ends_schwa = spec.ends_with('@');
        if *need_schwa && !ends_schwa {
            continue;
        }
        if !*need_schwa && ends_schwa && (*suf == "e") {
            continue;
        }
        let mut out = spec.to_string();
        if *replace {
            out.pop();
        }
        if !*need_schwa && ends_schwa && codes.starts_with('@') {
            // a base that already ends in a schwa takes no second one
            out.pop();
        }
        out.push_str(codes);
        return Some(out);
    }
    None
}

/// Two lexicon words written together ("solnedgang"), with a linking s or e. The first part keeps its
/// stress, the stress of the second part becomes secondary.
fn try_compound(w: &str) -> Option<String> {
    let chars: Vec<char> = w.chars().collect();
    let n = chars.len();
    if n < 6 {
        return None;
    }
    for cut in 3..=(n - 3) {
        let head: String = chars[..cut].iter().collect();
        let tail: String = chars[cut..].iter().collect();
        let tail_spec = match da_lex::lookup(&tail) {
            Some(s) => s,
            None => continue,
        };
        if !tail_spec.contains('\'') {
            continue;
        }
        // the head as it is, or without a linking s or e
        let mut heads: Vec<String> = Vec::new();
        if let Some(spec) = da_lex::lookup(&head) {
            heads.push(spec.to_string());
        }
        if head.ends_with('s') && cut >= 4 {
            let h2: String = chars[..cut - 1].iter().collect();
            if let Some(spec) = da_lex::lookup(&h2) {
                heads.push(format!("{}s", spec));
            }
        }
        if head.ends_with('e') && cut >= 4 {
            let h2: String = chars[..cut - 1].iter().collect();
            if let Some(spec) = da_lex::lookup(&h2) {
                heads.push(format!("{}@", spec));
            }
        }
        for h in heads {
            if !h.contains('\'') {
                continue;
            }
            let t: String = tail_spec.chars().filter(|c| *c != '?').map(|c| if c == '\'' { ',' } else { c }).collect();
            return Some(format!("{}{}", h, t));
        }
    }
    None
}

/// The unstressed prefixes: (written, codes).
const PREFIXES: &[(&str, &str)] = &[("be", "b@"), ("for", "fO"), ("ge", "g@")];

fn starts(chars: &[char], p: &str) -> bool {
    let pc: Vec<char> = p.chars().collect();
    chars.len() >= pc.len() && chars[..pc.len()] == pc[..]
}

fn ends(chars: &[char], p: &str) -> bool {
    let pc: Vec<char> = p.chars().collect();
    chars.len() >= pc.len() && chars[chars.len() - pc.len()..] == pc[..]
}

/// The codes by the orthography rules only (no lexicon): the entry of the tests of the rules.
pub(crate) fn rule_codes(w: &str) -> String {
    let mut chars: Vec<char> = Vec::new();
    let src: Vec<char> = w.chars().collect();
    let mut i = 0;
    while i < src.len() {
        // the old spelling aa is \u{e5}
        if src[i] == 'a' && i + 1 < src.len() && src[i + 1] == 'a' {
            chars.push(AA);
            i += 2;
        } else {
            chars.push(src[i]);
            i += 1;
        }
    }
    let n = chars.len();
    // the endings with the stress on them
    if n >= 6 && !plant(11) && (ends(&chars, "tion") || ends(&chars, "sion")) {
        let mut out = rules_core(&chars[..n - 4], false);
        out.push_str("S'o:n");
        return out;
    }
    if n >= 6 && ends(&chars, "ere") {
        return stem_plus(&chars[..n - 3], "'e:6");
    }
    if n >= 6 && ends(&chars, "\u{f8}r") {
        return stem_plus(&chars[..n - 2], "'2:6");
    }
    if n >= 6 && ends(&chars, "eri") {
        return stem_plus(&chars[..n - 3], "@R'i:");
    }
    // the unstressed prefixes
    for (p, codes) in PREFIXES {
        if starts(&chars, p) {
            let k = p.chars().count();
            let rest = &chars[k..];
            if !plant(10) && rest.len() >= 3 && !is_vowel(rest[0]) && rest[..rest.len() - 1].iter().any(|c| is_vowel(*c)) {
                let mut out = (*codes).to_string();
                out.push_str(&rules_core(rest, true));
                return out;
            }
        }
    }
    rules_core(&chars, true)
}

/// The unstressed stem followed by an ending with the stress (a final d of the stem is kept hard).
fn stem_plus(stem: &[char], ending: &str) -> String {
    let mut out;
    if stem.last() == Some(&'d') {
        out = rules_core(&stem[..stem.len() - 1], false);
        out.push('d');
    } else {
        out = rules_core(stem, false);
    }
    out.push_str(ending);
    out
}

enum Item {
    /// A plain vowel letter: (letter, long, a consonant r follows).
    V(char, bool, bool),
    /// A fixed nucleus (a diphthong).
    D(&'static str),
    /// Consonant codes (may be empty text never; silent letters push nothing).
    C(&'static str),
}

fn last_is_nucleus(items: &[Item]) -> bool {
    matches!(items.last(), Some(Item::V(..)) | Some(Item::D(_)))
}

/// Is the vowel at `i` long? One consonant letter (or none) after it, or an r and another consonant.
fn is_long(w: &[char], i: usize) -> bool {
    let mut j = i + 1;
    let mut cons: Vec<char> = Vec::new();
    while j < w.len() && !is_vowel(w[j]) {
        cons.push(w[j]);
        j += 1;
    }
    if plant(4) {
        // planted: every vowel before a single consonant is short
        return cons.is_empty();
    }
    if cons.len() <= 1 {
        return true;
    }
    if cons[0] == 'r' {
        return true;
    }
    false
}

/// The nucleus of a vowel letter followed by j: ej, aj, \u{f8}j, oj ...
fn diph_j(c: char) -> Option<&'static str> {
    match c {
        'a' | 'e' | AE => Some("aI"),
        'o' | OE | 'u' | AA => Some("OI"),
        _ => None,
    }
}

/// The nucleus of a vowel letter followed by a v that is not before a vowel: av, ev, iv, ov ...
fn diph_v(c: char) -> Option<&'static str> {
    match c {
        'a' => Some("aU"),
        'e' => Some("eU"),
        'i' => Some("iU"),
        'o' | AA => Some("OU"),
        'u' => Some("uU"),
        'y' => Some("yU"),
        AE => Some("EU"),
        OE => Some("2U"),
        _ => None,
    }
}

/// The vowel letter + g: (a fixed nucleus that eats the g, or the glide that follows the vowel).
fn g_rule(c: char, vowel_after: bool) -> (Option<&'static str>, &'static str) {
    if vowel_after {
        return match c {
            'e' => (Some("aI"), ""),
            'a' | AE | OE => (None, "j"),
            'o' | AA => (None, "w"),
            _ => (None, ""),
        };
    }
    match c {
        'e' => (Some("aI"), ""),
        'o' | AA => (Some("OU"), ""),
        'u' => (Some("uU"), ""),
        'y' => (Some("2I"), ""),
        OE => (Some("OI"), ""),
        AE => (Some("EI"), ""),
        _ => (None, ""),
    }
}

fn stressed_codes(c: char, long: bool, before_r: bool) -> &'static str {
    match c {
        'a' => {
            if before_r {
                "A:"
            } else if long {
                "E:"
            } else {
                "a"
            }
        }
        'e' => {
            if long {
                "e:"
            } else {
                "E"
            }
        }
        'i' => {
            if long {
                "i:"
            } else {
                "i"
            }
        }
        'o' => {
            if long {
                "o:"
            } else {
                "O"
            }
        }
        'u' => {
            if long {
                "u:"
            } else {
                "O"
            }
        }
        'y' => {
            if long {
                "y:"
            } else {
                "y"
            }
        }
        AE => {
            if long {
                "E:"
            } else {
                "E"
            }
        }
        OE => {
            if long {
                "2:"
            } else {
                "9"
            }
        }
        AA => {
            if long {
                "O:"
            } else {
                "O"
            }
        }
        _ => "",
    }
}

fn unstressed_codes(c: char) -> &'static str {
    match c {
        'e' => "@",
        'a' => "a",
        'i' => "i",
        'o' => "o",
        'u' => "u",
        'y' => "y",
        AE => "E",
        OE => "2",
        AA => "O",
        _ => "",
    }
}

/// The codes of a stem of letters; `stress` puts the stress on the first nucleus.
fn rules_core(w: &[char], stress: bool) -> String {
    let n = w.len();
    let mut items: Vec<Item> = Vec::new();
    let mut nuclei = 0usize;
    let mut i = 0usize;
    while i < n {
        let c = w[i];
        let nx = at(w, i + 1);
        let nx2 = at(w, i + 2);
        let pv = if i > 0 { w[i - 1] } else { '\0' };
        if is_vowel(c) {
            if nx == 'j' {
                if let Some(d) = diph_j(c) {
                    items.push(Item::D(d));
                    nuclei += 1;
                    i += 2;
                    continue;
                }
            }
            if nx == 'v' && !is_vowel(nx2) {
                if let Some(d) = diph_v(c) {
                    if !plant(5) {
                        items.push(Item::D(d));
                        nuclei += 1;
                        i += 2;
                        continue;
                    }
                }
            }
            if nx == 'g' && nx2 != 'g' {
                let (diph, glide) = g_rule(c, is_vowel(nx2));
                if let Some(d) = diph {
                    if !plant(6) {
                        items.push(Item::D(d));
                        nuclei += 1;
                        i += 2;
                        continue;
                    }
                }
                items.push(Item::V(c, is_long(w, i), false));
                nuclei += 1;
                if !glide.is_empty() {
                    items.push(Item::C(glide));
                }
                i += 2;
                continue;
            }
            // a final unstressed e after r is the vowel r ("bedre")
            if c == 'e' && i + 1 == n && nuclei >= 1 && matches!(items.last(), Some(Item::C("R"))) {
                items.push(Item::C("6"));
                i += 1;
                continue;
            }
            items.push(Item::V(c, is_long(w, i), nx == 'r'));
            nuclei += 1;
            i += 1;
            continue;
        }
        // a doubled consonant is one sound
        if nx == c {
            i += 1;
            continue;
        }
        match c {
            'h' => {
                if nx != 'j' && nx != 'v' {
                    items.push(Item::C("h"));
                }
            }
            'b' => items.push(Item::C("b")),
            'f' => items.push(Item::C("f")),
            'm' => items.push(Item::C("m")),
            'l' => items.push(Item::C("l")),
            'p' => {
                if nx == 'h' {
                    items.push(Item::C("f"));
                    i += 1;
                } else {
                    items.push(Item::C("p"));
                }
            }
            'k' => items.push(Item::C("k")),
            'q' => {
                if nx == 'u' {
                    items.push(Item::C("kv"));
                    i += 1;
                } else {
                    items.push(Item::C("k"));
                }
            }
            'c' => {
                if nx == 'k' {
                    items.push(Item::C("k"));
                    i += 1;
                } else if nx == 'h' {
                    items.push(Item::C(if nx2 == 'r' { "k" } else { "S" }));
                    i += 1;
                } else if matches!(nx, 'e' | 'i' | 'y' | AE | OE) {
                    items.push(Item::C("s"));
                } else {
                    items.push(Item::C("k"));
                }
            }
            'x' => items.push(Item::C("ks")),
            'z' => items.push(Item::C("s")),
            'w' => items.push(Item::C("v")),
            's' => {
                if nx == 'j' {
                    items.push(Item::C("S"));
                    i += 1;
                } else if nx == 'k' && nx2 == 'j' {
                    items.push(Item::C("S"));
                    i += 2;
                } else if nx == 'c' && nx2 == 'h' {
                    items.push(Item::C("S"));
                    i += 2;
                } else if nx == 'c' && matches!(nx2, 'e' | 'i' | 'y') {
                    items.push(Item::C("s"));
                    i += 1;
                } else {
                    items.push(Item::C("s"));
                }
            }
            't' => {
                if nx == 'j' {
                    items.push(Item::C("C"));
                    i += 1;
                } else if nx == 'h' {
                    items.push(Item::C("t"));
                    i += 1;
                } else if nx == '\0' && nuclei >= 2 && matches!(items.last(), Some(Item::V('e', _, _))) {
                    // the ending -et: a soft d
                    items.push(Item::C("D"));
                } else {
                    items.push(Item::C("t"));
                }
            }
            'v' => {
                if pv == 'l' && nx == '\0' {
                    // halv, tolv, selv: silent
                } else {
                    items.push(Item::C("v"));
                }
            }
            'j' => items.push(Item::C("j")),
            'n' => {
                if nx == 'g' {
                    items.push(Item::C("N"));
                    i += 1;
                } else if nx == 'k' {
                    items.push(Item::C("N"));
                } else {
                    items.push(Item::C("n"));
                }
            }
            'g' => {
                if pv == 'l' && nx == '\0' {
                    // valg: silent
                } else {
                    items.push(Item::C("g"));
                }
            }
            'd' => {
                let after_v = last_is_nucleus(&items);
                if i == 0 {
                    items.push(Item::C("d"));
                } else if after_v {
                    if nx == 't' {
                        // hedt: silent
                    } else if plant(1) {
                        items.push(Item::C("d"));
                    } else {
                        items.push(Item::C("D"));
                    }
                } else if pv == 'n' || pv == 'l' {
                    if plant(2) {
                        items.push(Item::C("d"));
                    }
                } else if pv == 'r' {
                    if nx != '\0' && nx != 's' {
                        items.push(Item::C("d"));
                    }
                } else {
                    items.push(Item::C("d"));
                }
            }
            'r' => {
                if last_is_nucleus(&items) {
                    if is_vowel(nx) {
                        if nx == 'e' && nx2 == '\0' {
                            // bare, mere: the final e and the r are one vowel r
                            items.push(Item::C("6"));
                            i += 1;
                        } else if nx == 'e' && nx2 == 'r' && at(w, i + 3) == '\0' {
                            // lærer, bærer
                            items.push(Item::C("6"));
                            i += 2;
                        } else if nx == 'e' {
                            items.push(Item::C("6"));
                        } else {
                            items.push(Item::C("R"));
                        }
                    } else {
                        let prev_a = matches!(items.last(), Some(Item::V('a', _, _)));
                        let prev_e = matches!(items.last(), Some(Item::V('e', _, _)));
                        if prev_a {
                            // a + r is the back vowel: no second vowel
                        } else if prev_e && nuclei >= 2 && !plant(3) {
                            items.pop();
                            nuclei -= 1;
                            items.push(Item::C("6"));
                        } else if plant(3) {
                            items.push(Item::C("R"));
                        } else {
                            items.push(Item::C("6"));
                        }
                    }
                } else {
                    items.push(Item::C("R"));
                }
            }
            _ => {}
        }
        i += 1;
    }
    let mut out = String::new();
    let mut first = true;
    for it in &items {
        match it {
            Item::C(s) => out.push_str(s),
            Item::D(s) => {
                if first && stress {
                    out.push('\'');
                }
                first = false;
                out.push_str(s);
            }
            Item::V(c, long, before_r) => {
                if first && stress {
                    out.push('\'');
                    out.push_str(stressed_codes(*c, *long, *before_r));
                } else {
                    out.push_str(unstressed_codes(*c));
                }
                first = false;
            }
        }
    }
    out
}
