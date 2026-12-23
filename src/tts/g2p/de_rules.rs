//! The rules of the German (Standard German, Hochdeutsch) grapheme-to-phoneme conversion, one word at a time.
//!
//! Pipeline: lexicon of exceptions first (`de_lex`); else the word is split into pieces (`analyze`): a
//! compound is cut by a small dynamic program over a list of common stems (`STEMS`), then an unstressed
//! prefix (be-, ge-, er-, ver-, zer-, ent-, emp-) is peeled off the first piece and up to three
//! derivational suffixes (-ung, -lich, -keit, -ig, -tion, -ieren, ...) off the last one; every other piece
//! is converted by the letter rules (`convert` + `resolve`): digraphs and trigraphs (sch, tsch, ch, ck, ng,
//! qu, pf, ph, th, tz, chs), the two sounds of ch, final devoicing (Auslautverhärtung), `s` before a vowel,
//! sp/st at the start of a piece as ʃp/ʃt, `ig` at the end as ɪç, the vocalised r (ɐ), long and short
//! vowels from the consonants that follow, reduced e (ə) and `-er` (ɐ). `assemble` puts the stress:
//! the first piece carries the primary stress (ˈ), the later pieces of a compound a secondary one (ˌ), the
//! suffixes of foreign origin (-tion, -ität, -ieren, -ur, -ei, -ist, -ent, ...) carry the primary stress
//! themselves.
//!
//! HAND-WRITTEN from the author's knowledge of German: no dictionary and no espeak-ng data or rules. The
//! target is what espeak-ng writes for `de` as far as the author remembers it, so a few choices are guesses
//! (marked UNSURE in the comments and listed in NOTES.md): the glottal stop is not written, the vocalised r
//! after short vowels, the symbol of the diphthong of `eu`, the affricate ʦ, secondary stress of compounds.
//!
//! The stress mark is written right before the VOWEL of the stressed syllable (the symbol step also moves
//! a mark that stands before an onset). The lexicon has the same convention.

#![allow(dead_code)]

use super::de_lex;
use super::Phone;
use std::collections::HashSet;
use std::sync::OnceLock;

/// A plant of the tests (`BURITI_PLANT_A41_DE=<n>`): a rule is broken on purpose and at least one
/// test must fail. Read once per process; costs nothing outside the tests.
#[cfg(test)]
pub(crate) fn plant_de(n: u32) -> bool {
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_DE").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
pub(crate) fn plant_de(_n: u32) -> bool {
    false
}

/// The closed phone inventory of the German front end (IPA).
pub mod ph_de {
    use super::Phone;
    pub const A: Phone = "a";
    pub const AA: Phone = "a\u{02D0}";
    pub const E_OPEN: Phone = "\u{025B}"; // ɛ
    pub const E_OPEN_LONG: Phone = "\u{025B}\u{02D0}"; // ɛː
    pub const E: Phone = "e";
    pub const EE: Phone = "e\u{02D0}";
    pub const SCHWA: Phone = "\u{0259}"; // ə
    pub const VOC: Phone = "\u{0250}"; // ɐ (vocalised r, -er)
    pub const I_SHORT: Phone = "\u{026A}"; // ɪ
    pub const I: Phone = "i";
    pub const II: Phone = "i\u{02D0}";
    pub const O_OPEN: Phone = "\u{0254}"; // ɔ
    pub const O: Phone = "o";
    pub const OO: Phone = "o\u{02D0}";
    pub const U_SHORT: Phone = "\u{028A}"; // ʊ
    pub const U: Phone = "u";
    pub const UU: Phone = "u\u{02D0}";
    pub const OE_SHORT: Phone = "\u{0153}"; // œ
    pub const OE: Phone = "\u{00F8}"; // ø
    pub const OE_LONG: Phone = "\u{00F8}\u{02D0}"; // øː
    pub const Y_SHORT: Phone = "\u{028F}"; // ʏ
    pub const Y: Phone = "y";
    pub const YY: Phone = "y\u{02D0}";
    pub const AI: Phone = "a\u{026A}"; // aɪ
    pub const AU: Phone = "a\u{028A}"; // aʊ
    pub const OI: Phone = "\u{0254}\u{026A}"; // ɔɪ (eu, äu)
    pub const P: Phone = "p";
    pub const B: Phone = "b";
    pub const T: Phone = "t";
    pub const D: Phone = "d";
    pub const K: Phone = "k";
    pub const G: Phone = "\u{0261}"; // ɡ
    pub const F: Phone = "f";
    pub const V: Phone = "v";
    pub const S: Phone = "s";
    pub const Z: Phone = "z";
    pub const SH: Phone = "\u{0283}"; // ʃ
    pub const ZH: Phone = "\u{0292}"; // ʒ
    pub const C_PAL: Phone = "\u{00E7}"; // ç (ich-Laut)
    pub const X: Phone = "x"; // ach-Laut
    pub const H: Phone = "h";
    pub const M: Phone = "m";
    pub const N: Phone = "n";
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const L: Phone = "l";
    pub const R: Phone = "\u{0281}"; // ʁ
    pub const J: Phone = "j";
    pub const TS: Phone = "\u{02A6}"; // ʦ (z, tz)
    pub const TSH: Phone = "\u{02A7}"; // ʧ (tsch)
    pub const DZH: Phone = "\u{02A4}"; // ʤ (loanwords)
    pub const STRESS: Phone = "\u{02C8}"; // ˈ
    pub const STRESS2: Phone = "\u{02CC}"; // ˌ
}

/// (ASCII name, phone): the notation of the lexicon file and of the tests.
pub(crate) const DE_ASCII: &[(&str, Phone)] = &[
    ("a", ph_de::A),
    ("a:", ph_de::AA),
    ("E", ph_de::E_OPEN),
    ("E:", ph_de::E_OPEN_LONG),
    ("e", ph_de::E),
    ("e:", ph_de::EE),
    ("@", ph_de::SCHWA),
    ("6", ph_de::VOC),
    ("I", ph_de::I_SHORT),
    ("i", ph_de::I),
    ("i:", ph_de::II),
    ("O", ph_de::O_OPEN),
    ("o", ph_de::O),
    ("o:", ph_de::OO),
    ("U", ph_de::U_SHORT),
    ("u", ph_de::U),
    ("u:", ph_de::UU),
    ("9", ph_de::OE_SHORT),
    ("2", ph_de::OE),
    ("2:", ph_de::OE_LONG),
    ("Y", ph_de::Y_SHORT),
    ("y", ph_de::Y),
    ("y:", ph_de::YY),
    ("aI", ph_de::AI),
    ("aU", ph_de::AU),
    ("OI", ph_de::OI),
    ("p", ph_de::P),
    ("b", ph_de::B),
    ("t", ph_de::T),
    ("d", ph_de::D),
    ("k", ph_de::K),
    ("g", ph_de::G),
    ("f", ph_de::F),
    ("v", ph_de::V),
    ("s", ph_de::S),
    ("z", ph_de::Z),
    ("S", ph_de::SH),
    ("Z", ph_de::ZH),
    ("C", ph_de::C_PAL),
    ("x", ph_de::X),
    ("h", ph_de::H),
    ("m", ph_de::M),
    ("n", ph_de::N),
    ("N", ph_de::NG),
    ("l", ph_de::L),
    ("R", ph_de::R),
    ("j", ph_de::J),
    ("ts", ph_de::TS),
    ("tS", ph_de::TSH),
    ("dZ", ph_de::DZH),
    ("'", ph_de::STRESS),
    (",", ph_de::STRESS2),
];

/// The phone with this ASCII name (`None` for an unknown name).
pub(crate) fn from_ascii_de(name: &str) -> Option<Phone> {
    DE_ASCII.iter().find(|(n, _)| *n == name).map(|(_, p)| *p)
}

/// The ASCII name of a phone (`"?"` for a symbol outside the inventory).
#[cfg(test)]
pub(crate) fn ascii_name_de(p: Phone) -> &'static str {
    DE_ASCII.iter().find(|(_, q)| *q == p).map(|(n, _)| *n).unwrap_or("?")
}

/// The phones as space-separated ASCII names (the notation of the tests).
#[cfg(test)]
pub(crate) fn ascii_string_de(phones: &[Phone]) -> String {
    phones.iter().map(|p| ascii_name_de(p)).collect::<Vec<_>>().join(" ")
}

/// The phones of a string of ASCII names separated by spaces (an unknown name is skipped).
pub(crate) fn ascii_phones(s: &str) -> Vec<Phone> {
    s.split_whitespace().filter_map(from_ascii_de).collect()
}

/// Is this phone a vowel (a syllable nucleus), a diphthong or the vocalised r?
pub(crate) fn is_vowel_phone(p: Phone) -> bool {
    const V: [Phone; 26] = [
        ph_de::A,
        ph_de::AA,
        ph_de::E_OPEN,
        ph_de::E_OPEN_LONG,
        ph_de::E,
        ph_de::EE,
        ph_de::SCHWA,
        ph_de::VOC,
        ph_de::I_SHORT,
        ph_de::I,
        ph_de::II,
        ph_de::O_OPEN,
        ph_de::O,
        ph_de::OO,
        ph_de::U_SHORT,
        ph_de::U,
        ph_de::UU,
        ph_de::OE_SHORT,
        ph_de::OE,
        ph_de::OE_LONG,
        ph_de::Y_SHORT,
        ph_de::Y,
        ph_de::YY,
        ph_de::AI,
        ph_de::AU,
        ph_de::OI,
    ];
    V.contains(&p)
}

/// The short vowel that goes with a long one (a pretonic syllable has no length mark).
fn shorten(p: Phone) -> Phone {
    if p == ph_de::AA {
        ph_de::A
    } else if p == ph_de::EE {
        ph_de::E
    } else if p == ph_de::II {
        ph_de::I
    } else if p == ph_de::OO {
        ph_de::O
    } else if p == ph_de::UU {
        ph_de::U
    } else if p == ph_de::OE_LONG {
        ph_de::OE
    } else if p == ph_de::YY {
        ph_de::Y
    } else if p == ph_de::E_OPEN_LONG {
        ph_de::E_OPEN
    } else {
        p
    }
}

pub(crate) fn is_vowel_letter(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'ä' | 'ö' | 'ü' | 'y')
}

fn is_word_letter(c: char) -> bool {
    c.is_ascii_lowercase() || matches!(c, 'ä' | 'ö' | 'ü' | 'ß')
}

/// The phones of the name of a letter, with the primary stress mark in `'` form (ASCII names).
fn letter_ascii(c: char) -> Option<&'static str> {
    Some(match c {
        'a' => "' a:",
        'b' => "b ' e:",
        'c' => "ts ' e:",
        'd' => "d ' e:",
        'e' => "' e:",
        'f' => "' E f",
        'g' => "g ' e:",
        'h' => "h ' a:",
        'i' => "' i:",
        'j' => "j ' O t",
        'k' => "k ' a:",
        'l' => "' E l",
        'm' => "' E m",
        'n' => "' E n",
        'o' => "' o:",
        'p' => "p ' e:",
        'q' => "k ' u:",
        'r' => "' E R",
        's' => "' E s",
        't' => "t ' e:",
        'u' => "' u:",
        'v' => "f ' aU",
        'w' => "v ' e:",
        'x' => "' I k s",
        'y' => "' Y p s i l O n",
        'z' => "ts ' E t",
        'ä' => "' E:",
        'ö' => "' 2:",
        'ü' => "' y:",
        'ß' => "' E s ts ' E t",
        _ => return None,
    })
}

/// The name of a letter in German as a word written in letters (for the normaliser: `be`, `ze`, `jot`).
pub(crate) fn letter_word(c: char) -> Option<&'static str> {
    Some(match c {
        'a' => "a",
        'b' => "be",
        'c' => "ze",
        'd' => "de",
        'e' => "e",
        'f' => "eff",
        'g' => "ge",
        'h' => "ha",
        'i' => "i",
        'j' => "jott",
        'k' => "ka",
        'l' => "ell",
        'm' => "emm",
        'n' => "enn",
        'o' => "o",
        'p' => "pe",
        'q' => "ku",
        'r' => "err",
        's' => "ess",
        't' => "te",
        'u' => "u",
        'v' => "fau",
        'w' => "we",
        'x' => "iks",
        'y' => "üpsilon",
        'z' => "zett",
        'ä' => "ä",
        'ö' => "ö",
        'ü' => "ü",
        _ => return None,
    })
}

/// The phones of a word spelled by the names of its letters (one word: every letter but the last gets a
/// secondary stress, the last the primary one). A character that is not a letter is skipped.
pub(crate) fn spell(word: &str) -> Vec<Phone> {
    let names: Vec<&'static str> = word.chars().filter_map(letter_ascii).collect();
    let mut out: Vec<Phone> = Vec::new();
    let n = names.len();
    for (k, nm) in names.iter().enumerate() {
        let s = if k + 1 < n { nm.replace('\'', ",") } else { (*nm).to_string() };
        out.extend(ascii_phones(&s));
    }
    out
}

/// The word spelled by letters for a piece without a vowel; kept for the entry point (`de.rs`).
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    letter_ascii(c)
}

// ---------------------------------------------------------------------------------------------
// data: stems of the compound splitter, prefixes, suffixes
// ---------------------------------------------------------------------------------------------

/// Common stems (nouns, verb stems, adjectives, number words) the compound splitter knows. Lowercase.
/// A word that is made ONLY of these (with an optional linking element) is cut into pieces; the rest is
/// read as one piece. Written by the author; the list is short on purpose.
const STEMS_RAW: &str = "haus häuser tür fenster zimmer küche keller dach wand boden stein holz glas \
    wasser feuer luft erde land städte stadt dorf straße weg platz markt bahn hof zug bus auto wagen schiff flug hafen \
    berg tal see meer fluss wald baum blume garten feld wiese tier hund katze pferd vogel fisch \
    brot butter milch käse fleisch wurst obst gemüse apfel kartoffel salz zucker kaffee tee bier wein saft suppe \
    zeit tag woche monat jahr stunde minute sekunde nacht morgen abend mittag mittwoch montag dienstag freitag samstag sonntag \
    name wort satz buch zeitung brief karte bild film musik lied spiel sport schule klasse lehrer student arzt \
    kranken freund freundin mann frau kind mädchen junge mutter vater bruder schwester eltern familie \
    geld arbeit firma amt recht staat volk welt leben kraft licht farbe nummer telefon handy computer \
    haupt bund gemeinde kreis stern sonne mond himmel regen schnee wind sturm eis \
    hand fuß kopf auge ohr nase mund zahn herz blut haut haar arm bein \
    schlüssel tisch stuhl bett schrank lampe tasche uhr ring kleid hose schuh jacke mantel \
    kauf verkauf preis lohn steuer bank konto karte schein stück teil kopie \
    geburt geburts urlaub reise fahrt ausflug besuch treffen gespräch \
    nahrung wohn schlaf bade spiel lese schreib ess trink koch back wasch \
    steh geh komm mach geb nehm seh les sag fahr spiel lern lehr frag bring halt find such ruf \
    gabe nahme sicht stand gang lauf fall zug schlag stoß wurf druck schnitt \
    deutsch deutschland england frankreich spanien italien europa amerika \
    schräg strich punkt kreuz linie ecke seite mitte ende anfang \
    null eins zwei drei vier fünf sechs sieben acht neun zehn elf zwölf zwanzig dreißig vierzig fünfzig sechzig siebzig achtzig neunzig \
    hundert tausend und \
    gut schlecht groß klein alt neu jung lang kurz hoch tief breit schnell langsam \
    rot blau grün gelb schwarz weiß grau braun \
    oft viel wenig mehr \
    ball spieler mannschaft verein trainer liga \
    tank stelle station zentrum institut universität \
    abfall müll sack eimer flasche dose \
    lohn gehalt miete kosten ausgabe einnahme \
    regel gesetz vertrag antrag plan programm projekt system \
    kranken pflege schutz hilfe dienst service \
    nacht traum wunder märchen geschichte \
    öl gas strom kabel draht \
    papier stift schere \
    mittel durch schnitt \
    auf aus ein mit nach vor bei";

fn stems() -> &'static HashSet<&'static str> {
    static S: OnceLock<HashSet<&'static str>> = OnceLock::new();
    S.get_or_init(|| STEMS_RAW.split_whitespace().collect())
}

/// Separable prefixes and short words that may start a compound (they carry the stress themselves).
const SEP: &[&str] = &[
    "ab", "an", "auf", "aus", "bei", "ein", "mit", "nach", "vor", "zu", "um", "weg", "hin", "her", "über", "unter", "durch", "zurück", "fest", "frei",
    "los", "dar", "heim", "hoch", "nieder", "vorbei", "zusammen", "wieder", "gegen", "mehr", "neben", "hinter", "voran", "zwischen",
];

/// Short lexicon words (below four letters) that the splitter may use as a piece.
const SHORT_LEX: &[&str] = &["ein", "und", "elf"];

/// Endings the LAST piece of a compound may have (plural, declension, verb endings).
const END_LAST: &[&str] = &["e", "en", "er", "es", "em", "n", "s", "t", "te", "ten", "et", "st", "nen"];

/// Linking elements between two pieces of a compound.
const LINKS: &[&str] = &["s", "n", "en", "e", "es", "er", "ns"];

fn direct_known(p: &str) -> bool {
    if stems().contains(p) {
        return true;
    }
    if (p.chars().count() >= 4 || SHORT_LEX.contains(&p)) && de_lex::lookup(p).is_some() {
        return true;
    }
    false
}

/// Is this string a stem the splitter knows (with an ending when it is the last piece, with a linking
/// element when it is not)?
fn known_piece(p: &str, last: bool) -> bool {
    if p.chars().count() < 3 {
        return false;
    }
    if direct_known(p) {
        return true;
    }
    let ends: &[&str] = if last { END_LAST } else { LINKS };
    for e in ends {
        if let Some(rest) = p.strip_suffix(e) {
            if rest.chars().count() >= 3 && direct_known(rest) {
                return true;
            }
        }
    }
    false
}

/// Cut a word into the pieces of a compound (`None` when it is one piece, is too long or too short).
fn dp_split(w: &[char]) -> Option<Vec<String>> {
    let n = w.len();
    if !(6..=48).contains(&n) {
        return None;
    }
    let whole: String = w.iter().collect();
    if known_piece(&whole, true) {
        return None;
    }
    // best[i] = (number of pieces, start of the last piece) of the best cut of w[..i]
    let mut best: Vec<Option<(usize, usize)>> = vec![None; n + 1];
    best[0] = Some((0, 0));
    for i in 1..=n {
        for j in 0..i {
            let cj = match best[j] {
                Some((c, _)) => c,
                None => continue,
            };
            let piece: String = w[j..i].iter().collect();
            let ok = if j == 0 && i < n && SEP.contains(&piece.as_str()) { true } else { known_piece(&piece, i == n) };
            if !ok {
                continue;
            }
            let cand = cj + 1;
            let better = match best[i] {
                None => true,
                Some((c, _)) => cand < c,
            };
            if better {
                best[i] = Some((cand, j));
            }
        }
    }
    let (cnt, _) = best[n]?;
    if cnt < 2 {
        return None;
    }
    let mut cuts: Vec<(usize, usize)> = Vec::new();
    let mut i = n;
    while i > 0 {
        let (_, j) = best[i]?;
        cuts.push((j, i));
        i = j;
    }
    cuts.reverse();
    Some(cuts.iter().map(|&(a, b)| w[a..b].iter().collect::<String>()).collect())
}

/// Unstressed prefixes: (letters, ASCII phones).
const WEAK_PREFIXES: &[(&str, &str)] = &[("ver", "f E 6"), ("zer", "ts E 6"), ("ent", "E n t"), ("emp", "E m p"), ("be", "b @"), ("ge", "g @"), ("er", "E 6")];

/// The unstressed prefix of the word, if it has one: (length in letters, ASCII phones).
fn weak_prefix(c: &[char]) -> Option<(usize, &'static str)> {
    for (pre, ph) in WEAK_PREFIXES {
        let pc: Vec<char> = pre.chars().collect();
        let pl = pc.len();
        if c.len() < pl + 3 || c[..pl] != pc[..] {
            continue;
        }
        let rest = &c[pl..];
        if !rest.iter().any(|&x| is_vowel_letter(x)) {
            continue;
        }
        // the prefix must not merge with the next letter into a digraph (ge+ist = Geist, be+ut = Beute)
        if pc[pl - 1] == 'e' && matches!(rest[0], 'i' | 'u' | 'y') {
            continue;
        }
        return Some((pl, *ph));
    }
    None
}

/// (letters, ASCII phones, strong = carries the stress, minimal length of the stem in letters, condition)
/// condition 1: the stem must end in a consonant or in au/eu/äu (the diminutive -chen, -lein).
type Suffix = (&'static str, &'static str, bool, usize, u8);

const SUFFIXES: &[Suffix] = &[
    ("keit", "k aI t", false, 2, 0),
    ("keiten", "k aI t @ n", false, 2, 0),
    ("heit", "h aI t", false, 2, 0),
    ("heiten", "h aI t @ n", false, 2, 0),
    ("igkeit", "I C k aI t", false, 2, 0),
    ("igkeiten", "I C k aI t @ n", false, 2, 0),
    ("lich", "l I C", false, 3, 0),
    ("liche", "l I C @", false, 3, 0),
    ("lichen", "l I C @ n", false, 3, 0),
    ("licher", "l I C 6", false, 3, 0),
    ("liches", "l I C @ s", false, 3, 0),
    ("lichem", "l I C @ m", false, 3, 0),
    ("ung", "U N", false, 2, 0),
    ("ungen", "U N @ n", false, 2, 0),
    ("isch", "I S", false, 3, 0),
    ("ische", "I S @", false, 3, 0),
    ("ischen", "I S @ n", false, 3, 0),
    ("ischer", "I S 6", false, 3, 0),
    ("isches", "I S @ s", false, 3, 0),
    ("schaft", "S a f t", false, 3, 0),
    ("schaften", "S a f t @ n", false, 3, 0),
    ("haft", "h a f t", false, 3, 0),
    ("hafte", "h a f t @", false, 3, 0),
    ("haften", "h a f t @ n", false, 3, 0),
    ("nis", "n I s", false, 4, 0),
    ("nisse", "n I s @", false, 4, 0),
    ("nissen", "n I s @ n", false, 4, 0),
    ("chen", "C @ n", false, 2, 1),
    ("lein", "l aI n", false, 2, 1),
    ("bar", "b a: 6", false, 4, 0),
    ("sam", "z a: m", false, 4, 0),
    ("los", "l o: s", false, 4, 0),
    ("tum", "t u: m", false, 3, 0),
    ("ig", "I C", false, 3, 0),
    ("ige", "I g @", false, 3, 0),
    ("igen", "I g @ n", false, 3, 0),
    ("iger", "I g 6", false, 3, 0),
    ("iges", "I g @ s", false, 3, 0),
    ("igem", "I g @ m", false, 3, 0),
    ("igst", "I C s t", false, 3, 0),
    ("igste", "I C s t @", false, 3, 0),
    ("igsten", "I C s t @ n", false, 3, 0),
    // suffixes of foreign origin that carry the stress
    ("tion", "ts j ' o: n", true, 2, 0),
    ("tionen", "ts j ' o: n @ n", true, 2, 0),
    ("sion", "z j ' o: n", true, 2, 0),
    ("ssion", "s j ' o: n", true, 2, 0),
    ("ion", "j ' o: n", true, 2, 0),
    ("ionen", "j ' o: n @ n", true, 2, 0),
    ("ität", "i t ' E: t", true, 2, 0),
    ("itäten", "i t ' E: t @ n", true, 2, 0),
    ("ieren", "' i: R @ n", true, 2, 0),
    ("iere", "' i: R @", true, 2, 0),
    ("iert", "' i: 6 t", true, 2, 0),
    ("ierte", "' i: 6 t @", true, 2, 0),
    ("ierten", "' i: 6 t @ n", true, 2, 0),
    ("ismus", "' I s m U s", true, 2, 0),
    ("ist", "' I s t", true, 3, 0),
    ("isten", "' I s t @ n", true, 3, 0),
    ("ell", "' E l", true, 3, 0),
    ("ur", "' u: 6", true, 3, 0),
    ("ei", "' aI", true, 3, 0),
    ("eien", "' aI @ n", true, 3, 0),
    ("iv", "' i: f", true, 3, 0),
    ("ive", "' i: v @", true, 3, 0),
    ("iven", "' i: v @ n", true, 3, 0),
    ("ös", "' 2: s", true, 3, 0),
    ("ant", "' a n t", true, 3, 0),
    ("anten", "' a n t @ n", true, 3, 0),
    ("ent", "' E n t", true, 3, 0),
    ("enten", "' E n t @ n", true, 3, 0),
];

/// Two letters that make one sound together (a morph boundary must not cut them).
fn digraph_pair(a: char, b: char) -> bool {
    matches!((a, b), ('e', 'i') | ('a', 'i') | ('a', 'u') | ('e', 'u') | ('ä', 'u') | ('i', 'e') | ('e', 'y') | ('a', 'y') | ('a', 'a') | ('e', 'e') | ('o', 'o'))
}

/// The longest suffix of `c` that can be peeled: (length in letters, kind).
fn peel_suffix(c: &[char]) -> Option<(usize, Kind)> {
    let mut best: Option<(usize, Kind)> = None;
    for &(letters, ph, strong, min_stem, cond) in SUFFIXES {
        let sc: Vec<char> = letters.chars().collect();
        let sl = sc.len();
        if c.len() < sl + min_stem || c[c.len() - sl..] != sc[..] {
            continue;
        }
        if let Some((bl, _)) = &best {
            if *bl >= sl {
                continue;
            }
        }
        let stem = &c[..c.len() - sl];
        if !stem.iter().any(|&x| is_vowel_letter(x)) {
            continue;
        }
        if is_vowel_letter(sc[0]) && digraph_pair(stem[stem.len() - 1], sc[0]) {
            continue;
        }
        if cond == 1 {
            let last = stem[stem.len() - 1];
            let ends_diph = stem.len() >= 2 && matches!((stem[stem.len() - 2], last), ('ä', 'u'));
            if is_vowel_letter(last) && !ends_diph {
                continue;
            }
        }
        best = Some((sl, if strong { Kind::Strong(ph) } else { Kind::Suf(ph) }));
    }
    best
}

#[derive(Clone, Debug, PartialEq)]
enum Kind {
    Stem,
    Weak(&'static str),
    Suf(&'static str),
    Strong(&'static str),
}

struct Piece {
    text: String,
    kind: Kind,
}

/// The pieces of a word: compound parts, unstressed prefix and suffixes.
fn analyze(w: &[char]) -> Vec<Piece> {
    let comps: Vec<String> = match dp_split(w) {
        Some(v) => v,
        None => vec![w.iter().collect()],
    };
    let last = comps.len() - 1;
    let mut pieces: Vec<Piece> = Vec::new();
    for (idx, comp) in comps.iter().enumerate() {
        let mut chars: Vec<char> = comp.chars().collect();
        let mut pre: Option<Piece> = None;
        if idx == 0 {
            if let Some((pl, ph)) = weak_prefix(&chars) {
                pre = Some(Piece { text: chars[..pl].iter().collect(), kind: Kind::Weak(ph) });
                chars = chars[pl..].to_vec();
            }
        }
        let mut sufs: Vec<Piece> = Vec::new();
        if idx == last {
            for _ in 0..3 {
                match peel_suffix(&chars) {
                    Some((sl, kind)) => {
                        let at = chars.len() - sl;
                        sufs.push(Piece { text: chars[at..].iter().collect(), kind });
                        chars.truncate(at);
                    }
                    None => break,
                }
            }
        }
        if let Some(p) = pre {
            pieces.push(p);
        }
        pieces.push(Piece { text: chars.iter().collect(), kind: Kind::Stem });
        sufs.reverse();
        pieces.extend(sufs);
    }
    pieces
}

// ---------------------------------------------------------------------------------------------
// the letter rules of one piece
// ---------------------------------------------------------------------------------------------

#[derive(Clone, Debug)]
struct Vow {
    kind: char, // a e i o u ä ö ü (y counts as ü); 'd' for a fixed phone (diphthongs)
    long: bool,
    closed: bool,
    fixed: Option<Phone>,
}

#[derive(Clone, Debug)]
enum It {
    C(Vec<Phone>),
    V(Vow),
}

/// (consonant letters before the next vowel letter or the end, whether the end was reached).
/// `ch` and `sch` count their `h`, `th`, `ph` and `rh` do not; `q` and `x` count twice.
fn count_after(s: &[char], mut k: usize) -> (usize, bool) {
    // a verb ending -bt, -dt, -gt, -bst, -gst after a vowel counts as ONE consonant (sagt, lebt, legst)
    if k + 1 < s.len() && matches!(s[k], 'b' | 'g') {
        let rest = &s[k + 1..];
        if (rest.len() == 1 && rest[0] == 't') || (rest.len() == 2 && rest[0] == 's' && rest[1] == 't') {
            return (1, true);
        }
    }
    let mut cnt = 0usize;
    let mut prev = '\0';
    while k < s.len() {
        let c = s[k];
        if is_vowel_letter(c) {
            return (cnt, false);
        }
        match c {
            'h' => {
                if prev == 'c' || prev == 's' {
                    cnt += 1;
                }
            }
            'q' | 'x' => cnt += 2,
            _ => cnt += 1,
        }
        prev = c;
        k += 1;
    }
    (cnt, true)
}

fn push_c(out: &mut Vec<It>, p: Phone) {
    out.push(It::C(vec![p]));
}

/// The letters of one piece as consonant phones and vowel records (the vowel quality is chosen later,
/// when the stressed syllable is known).
fn convert(s: &[char], tail_vowel: bool) -> Vec<It> {
    let n = s.len();
    let mut out: Vec<It> = Vec::new();
    let mut i = 0usize;
    while i < n {
        let c = s[i];
        let p1 = if i > 0 { s[i - 1] } else { '\0' };
        let p2 = if i > 1 { s[i - 2] } else { '\0' };
        let n1 = if i + 1 < n { s[i + 1] } else { '\0' };
        let n2 = if i + 2 < n { s[i + 2] } else { '\0' };
        let n3 = if i + 3 < n { s[i + 3] } else { '\0' };
        // ---- vowels
        if is_vowel_letter(c) {
            if c == 'y' && i == 0 && is_vowel_letter(n1) {
                push_c(&mut out, ph_de::J);
                i += 1;
                continue;
            }
            let diph = match (c, n1) {
                ('e', 'i') | ('a', 'i') | ('e', 'y') | ('a', 'y') => Some(ph_de::AI),
                ('a', 'u') => Some(ph_de::AU),
                ('e', 'u') | ('ä', 'u') => Some(ph_de::OI),
                _ => None,
            };
            if let Some(p) = diph {
                out.push(It::V(Vow { kind: 'd', long: true, closed: false, fixed: Some(p) }));
                i += 2;
                continue;
            }
            if c == 'i' && n1 == 'e' {
                out.push(It::V(Vow { kind: 'i', long: true, closed: false, fixed: None }));
                i += 2;
                continue;
            }
            if c == n1 && matches!(c, 'a' | 'e' | 'o') {
                out.push(It::V(Vow { kind: c, long: true, closed: false, fixed: None }));
                i += 2;
                continue;
            }
            let kind = if c == 'y' { 'ü' } else { c };
            let (cnt, at_end) = count_after(s, i + 1);
            let mut long = n1 == 'h' || cnt <= 1;
            if c == 'u' && n1 == 'c' && n2 == 'h' && cnt == 2 {
                long = true;
            }
            if plant_de(2) {
                // PLANT 2: a single consonant does not lengthen the vowel
                long = n1 == 'h';
            }
            let closed = cnt >= 2 || (cnt == 1 && at_end);
            out.push(It::V(Vow { kind, long, closed, fixed: None }));
            i += 1;
            continue;
        }
        // ---- consonants
        match c {
            'b' | 'd' | 'g' => {
                if c == 'd' && n1 == 't' {
                    push_c(&mut out, ph_de::T);
                    i += 2;
                    continue;
                }
                if n1 == c {
                    push_c(&mut out, if c == 'b' { ph_de::B } else if c == 'd' { ph_de::D } else { ph_de::G });
                    i += 2;
                    continue;
                }
                let coda = (n1 == '\0' && !tail_vowel) || (i > 0 && n1 != '\0' && !is_vowel_letter(n1) && n1 != 'l' && n1 != 'r');
                let coda = if plant_de(1) { false } else { coda };
                if !coda {
                    push_c(&mut out, if c == 'b' { ph_de::B } else if c == 'd' { ph_de::D } else { ph_de::G });
                } else if c == 'b' {
                    push_c(&mut out, ph_de::P);
                } else if c == 'd' {
                    push_c(&mut out, ph_de::T);
                } else if p1 == 'i' && !matches!(p2, 'e' | 'a' | 'ä' | 'i') {
                    // -ig at the end of a piece or before a consonant: ɪç (König, wenig, wichtigste)
                    push_c(&mut out, ph_de::C_PAL);
                } else {
                    push_c(&mut out, ph_de::K);
                }
                i += 1;
            }
            'c' => {
                if n1 == 'h' {
                    if n2 == 's' && i > 0 {
                        out.push(It::C(vec![ph_de::K, ph_de::S]));
                        i += 3;
                        continue;
                    }
                    let back = matches!(p1, 'a' | 'o' | 'u') && !(p1 == 'u' && matches!(p2, 'e' | 'ä'));
                    let pal = i == 0 || !back;
                    let pal = if plant_de(3) { true } else { pal };
                    push_c(&mut out, if pal { ph_de::C_PAL } else { ph_de::X });
                    i += 2;
                } else if n1 == 'k' {
                    push_c(&mut out, ph_de::K);
                    i += 2;
                } else if matches!(n1, 'e' | 'i' | 'ä' | 'ö' | 'y') {
                    push_c(&mut out, ph_de::TS);
                    i += 1;
                } else {
                    push_c(&mut out, ph_de::K);
                    i += 1;
                }
            }
            'f' => {
                push_c(&mut out, ph_de::F);
                i += if n1 == 'f' { 2 } else { 1 };
            }
            'h' => {
                if i == 0 {
                    push_c(&mut out, ph_de::H);
                }
                i += 1;
            }
            'j' => {
                push_c(&mut out, ph_de::J);
                i += 1;
            }
            'k' => {
                push_c(&mut out, ph_de::K);
                i += if n1 == 'k' { 2 } else { 1 };
            }
            'l' => {
                push_c(&mut out, ph_de::L);
                i += if n1 == 'l' { 2 } else { 1 };
            }
            'm' => {
                push_c(&mut out, ph_de::M);
                i += if n1 == 'm' { 2 } else { 1 };
            }
            'n' => {
                if n1 == 'g' {
                    push_c(&mut out, ph_de::NG);
                    i += 2;
                } else if n1 == 'k' {
                    push_c(&mut out, ph_de::NG);
                    i += 1;
                } else {
                    push_c(&mut out, ph_de::N);
                    i += if n1 == 'n' { 2 } else { 1 };
                }
            }
            'p' => {
                if n1 == 'f' {
                    out.push(It::C(vec![ph_de::P, ph_de::F]));
                    i += 2;
                } else if n1 == 'h' {
                    push_c(&mut out, ph_de::F);
                    i += 2;
                } else {
                    push_c(&mut out, ph_de::P);
                    i += if n1 == 'p' { 2 } else { 1 };
                }
            }
            'q' => {
                if n1 == 'u' {
                    out.push(It::C(vec![ph_de::K, ph_de::V]));
                    i += 2;
                } else {
                    push_c(&mut out, ph_de::K);
                    i += 1;
                }
            }
            'r' => {
                // a double r before a vowel is one ʁ; r before a vowel is ʁ; r after a vowel and before a
                // consonant or at the end is vocalised (ɐ)
                let (nx, step) = if n1 == 'r' { (n2, 2) } else { (n1, 1) };
                let after_vowel = is_vowel_letter(p1) || (p1 == 'h' && is_vowel_letter(p2));
                if is_vowel_letter(nx) || (nx == '\0' && tail_vowel) {
                    push_c(&mut out, ph_de::R);
                } else if after_vowel {
                    push_c(&mut out, ph_de::VOC);
                } else {
                    push_c(&mut out, ph_de::R);
                }
                i += step;
            }
            's' => {
                if n1 == 'c' && n2 == 'h' {
                    push_c(&mut out, ph_de::SH);
                    i += 3;
                } else if i == 0 && (n1 == 'p' || n1 == 't') {
                    push_c(&mut out, if plant_de(4) { ph_de::S } else { ph_de::SH });
                    i += 1;
                } else if n1 == 's' {
                    push_c(&mut out, ph_de::S);
                    i += 2;
                } else if is_vowel_letter(n1) || (n1 == '\0' && tail_vowel) {
                    push_c(&mut out, ph_de::Z);
                    i += 1;
                } else {
                    push_c(&mut out, ph_de::S);
                    i += 1;
                }
            }
            'ß' => {
                push_c(&mut out, ph_de::S);
                i += 1;
            }
            't' => {
                if n1 == 's' && n2 == 'c' && n3 == 'h' {
                    push_c(&mut out, ph_de::TSH);
                    i += 4;
                } else if n1 == 'z' {
                    push_c(&mut out, ph_de::TS);
                    i += 2;
                } else if n1 == 'h' || n1 == 't' {
                    push_c(&mut out, ph_de::T);
                    i += 2;
                } else {
                    push_c(&mut out, ph_de::T);
                    i += 1;
                }
            }
            'v' => {
                push_c(&mut out, if i == 0 || (n1 == '\0' && !tail_vowel) { ph_de::F } else { ph_de::V });
                i += 1;
            }
            'w' => {
                push_c(&mut out, ph_de::V);
                i += 1;
            }
            'x' => {
                out.push(It::C(vec![ph_de::K, ph_de::S]));
                i += 1;
            }
            'z' => {
                push_c(&mut out, ph_de::TS);
                i += if n1 == 'z' { 2 } else { 1 };
            }
            _ => {
                i += 1;
            }
        }
    }
    out
}

/// The vowel phone of a vowel record; `stressed` is true for the first nucleus of a piece.
fn vowel_phone(v: &Vow, stressed: bool) -> Phone {
    if stressed {
        match (v.kind, v.long) {
            ('a', true) => ph_de::AA,
            ('a', false) => ph_de::A,
            ('e', true) => ph_de::EE,
            ('e', false) => ph_de::E_OPEN,
            ('i', true) => ph_de::II,
            ('i', false) => ph_de::I_SHORT,
            ('o', true) => ph_de::OO,
            ('o', false) => ph_de::O_OPEN,
            ('u', true) => ph_de::UU,
            ('u', false) => ph_de::U_SHORT,
            ('ä', true) => ph_de::E_OPEN_LONG,
            ('ä', false) => ph_de::E_OPEN,
            ('ö', true) => ph_de::OE_LONG,
            ('ö', false) => ph_de::OE_SHORT,
            (_, true) => ph_de::YY,
            (_, false) => ph_de::Y_SHORT,
        }
    } else {
        match v.kind {
            'a' => ph_de::A,
            'e' => ph_de::SCHWA,
            'i' => {
                if v.closed {
                    ph_de::I_SHORT
                } else {
                    ph_de::I
                }
            }
            'o' => {
                if v.closed {
                    ph_de::O_OPEN
                } else {
                    ph_de::O
                }
            }
            'u' => {
                if v.closed {
                    ph_de::U_SHORT
                } else {
                    ph_de::U
                }
            }
            'ä' => ph_de::E_OPEN,
            'ö' => {
                if v.closed {
                    ph_de::OE_SHORT
                } else {
                    ph_de::OE
                }
            }
            _ => {
                if v.closed {
                    ph_de::Y_SHORT
                } else {
                    ph_de::Y
                }
            }
        }
    }
}

struct Conv {
    phones: Vec<Phone>,
    nuclei: Vec<usize>,
}

/// The phones of a piece: the first nucleus has the quality of a stressed vowel, the others are reduced.
fn resolve(items: &[It]) -> Conv {
    let mut phones: Vec<Phone> = Vec::new();
    let mut nuclei: Vec<usize> = Vec::new();
    let mut m = 0usize;
    let mut k = 0usize;
    while k < items.len() {
        match &items[k] {
            It::C(ps) => {
                for p in ps {
                    phones.push(*p);
                }
                k += 1;
            }
            It::V(v) => {
                if let Some(f) = v.fixed {
                    nuclei.push(phones.len());
                    phones.push(f);
                    m += 1;
                    k += 1;
                    continue;
                }
                let stressed = m == 0;
                let ph = vowel_phone(v, stressed);
                // an unstressed e before a vocalised r is one ɐ (Wasser, Vater)
                if !stressed && v.kind == 'e' {
                    if let Some(It::C(next)) = items.get(k + 1) {
                        if next.len() == 1 && next[0] == ph_de::VOC && !plant_de(5) {
                            nuclei.push(phones.len());
                            phones.push(ph_de::VOC);
                            m += 1;
                            k += 2;
                            continue;
                        }
                    }
                }
                nuclei.push(phones.len());
                phones.push(ph);
                m += 1;
                k += 1;
            }
        }
    }
    Conv { phones, nuclei }
}

// ---------------------------------------------------------------------------------------------
// pieces to a word: stress
// ---------------------------------------------------------------------------------------------

struct Out {
    phones: Vec<Phone>,
    stress: Option<usize>,
    nuclei: Vec<usize>,
    strong: bool,
    stem: bool,
}

fn nuclei_of(phones: &[Phone]) -> Vec<usize> {
    let mut v = Vec::new();
    for (k, &p) in phones.iter().enumerate() {
        if !is_vowel_phone(p) {
            continue;
        }
        // a vocalised r after another vowel is part of that syllable
        if p == ph_de::VOC && k > 0 && is_vowel_phone(phones[k - 1]) {
            continue;
        }
        v.push(k);
    }
    v
}

/// An explicit ASCII-written piece (suffix or prefix): the mark `'` is removed and recorded.
fn explicit_out(asc: &str, strong: bool) -> Out {
    let mut phones: Vec<Phone> = Vec::new();
    let mut stress: Option<usize> = None;
    let mut pending = false;
    for p in ascii_phones(asc) {
        if p == ph_de::STRESS {
            pending = true;
            continue;
        }
        if p == ph_de::STRESS2 {
            continue;
        }
        if pending && stress.is_none() {
            stress = Some(phones.len());
        }
        pending = false;
        phones.push(p);
    }
    let nuclei = nuclei_of(&phones);
    Out { phones, stress, nuclei, strong, stem: false }
}

/// A lexicon entry used as a piece of a compound: marks are removed, the primary one is recorded.
fn lex_out(entry: &[Phone]) -> Out {
    let mut phones: Vec<Phone> = Vec::new();
    let mut stress: Option<usize> = None;
    let mut pending = false;
    for &p in entry {
        if p == ph_de::STRESS {
            pending = true;
            continue;
        }
        if p == ph_de::STRESS2 {
            continue;
        }
        if pending && stress.is_none() {
            stress = Some(phones.len());
        }
        pending = false;
        phones.push(p);
    }
    let nuclei = nuclei_of(&phones);
    Out { phones, stress, nuclei, strong: false, stem: true }
}

fn rule_out(text: &str, tail_vowel: bool) -> Out {
    let chars: Vec<char> = text.chars().collect();
    let items = convert(&chars, tail_vowel);
    let conv = resolve(&items);
    let stress = conv.nuclei.first().copied();
    Out { phones: conv.phones, stress, nuclei: conv.nuclei, strong: false, stem: true }
}

fn piece_out(p: &Piece, tail_vowel: bool) -> Out {
    match &p.kind {
        Kind::Weak(a) | Kind::Suf(a) => explicit_out(a, false),
        Kind::Strong(a) => explicit_out(a, true),
        Kind::Stem => {
            if p.text == "und" {
                let mut o = rule_out("und", false);
                o.stress = None;
                return o;
            }
            if let Some(e) = de_lex::lookup(&p.text) {
                let o = lex_out(e);
                // an unmarked function word that starts a compound (ein-, mit-, nach-) bears the stress there
                if o.stress.is_none() && SEP.contains(&p.text.as_str()) {
                    return rule_out(&p.text, tail_vowel);
                }
                return o;
            }
            rule_out(&p.text, tail_vowel)
        }
    }
}

fn assemble(mut outs: Vec<Out>) -> Vec<Phone> {
    let mut primary: Option<usize> = None;
    for (k, o) in outs.iter().enumerate() {
        if o.strong && o.stress.is_some() {
            primary = Some(k);
            break;
        }
    }
    if primary.is_none() {
        for (k, o) in outs.iter().enumerate() {
            if o.stem && o.stress.is_some() {
                primary = Some(k);
                break;
            }
        }
    }
    if primary.is_none() {
        // a compound of function words: the first piece with a vowel
        for (k, o) in outs.iter_mut().enumerate() {
            if let Some(&n0) = o.nuclei.first() {
                o.stress = Some(n0);
                primary = Some(k);
                break;
            }
        }
    }
    let mut mark_at: Vec<Option<(usize, Phone)>> = vec![None; outs.len()];
    if let Some(pk) = primary {
        if let Some(s) = outs[pk].stress {
            mark_at[pk] = Some((s, ph_de::STRESS));
        }
        if outs[pk].strong {
            let before: usize = outs[..pk].iter().map(|o| o.nuclei.len()).sum();
            let mut first = true;
            for k in 0..pk {
                if !outs[k].stem {
                    continue;
                }
                if let Some(s) = outs[k].stress {
                    if first && before >= 2 {
                        mark_at[k] = Some((s, ph_de::STRESS2));
                    } else if s < outs[k].phones.len() {
                        let sh = shorten(outs[k].phones[s]);
                        outs[k].phones[s] = sh;
                    }
                    first = false;
                }
            }
        } else {
            for k in (pk + 1)..outs.len() {
                if outs[k].stem {
                    if let Some(s) = outs[k].stress {
                        mark_at[k] = Some((s, ph_de::STRESS2));
                    }
                }
            }
        }
    }
    let mut res: Vec<Phone> = Vec::new();
    for (k, o) in outs.iter().enumerate() {
        for (idx, &p) in o.phones.iter().enumerate() {
            if let Some((at, m)) = mark_at[k] {
                if at == idx {
                    res.push(m);
                }
            }
            res.push(p);
        }
    }
    res
}

/// The phones of ONE word (lowercase letters, no hyphen), with the stress marks. Empty when the word has
/// no letter the rules know.
pub(crate) fn word_phones(w: &str) -> Vec<Phone> {
    if let Some(p) = de_lex::lookup(w) {
        return p.to_vec();
    }
    let chars: Vec<char> = w.chars().filter(|&c| is_word_letter(c)).collect();
    if chars.is_empty() {
        return Vec::new();
    }
    if chars.len() > 80 {
        // a pathological word: one piece, no analysis
        let o = rule_out(&chars.iter().collect::<String>(), false);
        return assemble(vec![o]);
    }
    let pieces = analyze(&chars);
    let outs: Vec<Out> = pieces
        .iter()
        .enumerate()
        .map(|(k, p)| {
            // a stem before a suffix that starts with a vowel keeps its last consonant voiced (stud-ieren)
            let tail_vowel = pieces.get(k + 1).map_or(false, |q| match &q.kind {
                Kind::Suf(a) | Kind::Strong(a) => ascii_phones(a).iter().find(|&&x| x != ph_de::STRESS && x != ph_de::STRESS2).map_or(false, |&x| is_vowel_phone(x)),
                _ => false,
            });
            piece_out(p, tail_vowel)
        })
        .collect();
    assemble(outs)
}
