//! Japanese word to phones.
//!
//! Three layers live here:
//! 1. `kana_phones`: a reading in kana (hiragana, katakana, the prolonged sound mark) to phones:
//!    morae, long vowels (the prolonged mark, a repeated vowel, o+u, e+i), the small kana
//!    (ゃゅょ and ぁぃぅぇぉ), the small っ as a long consonant, the moraic ん (m, n, ɲ, ŋ, a
//!    nasal vowel, or ɴ at the end), the voiced sibilants (affricates after a pause, ん or っ),
//!    and the devoicing of i and u between voiceless consonants (written as a dropped vowel).
//! 2. `segment_run`: a run of kanji and kana is cut with the dictionary (maximum munch over
//!    `ja_lex`), the particles は へ を are read wa e o, and the word breaks are marked.
//! 3. Latin words in the English-katakana way (`latin_word_to_kana`, `spell_letters`).
//!
//! The phones ARE the symbols of the model (the table is in `ja_symbols`): the Japanese front end
//! has no separate internal inventory. No pitch accent is written (the model gets no stress mark).

use super::ja_lex;
use super::Phone;

/// The symbols the front end can write (all of them are in the vocabulary of the model).
pub mod ph_ja {
    use super::Phone;
    pub const A: Phone = "a";
    pub const I: Phone = "i";
    pub const U: Phone = "\u{026F}"; // ɯ
    pub const E: Phone = "e";
    pub const O: Phone = "o";
    pub const LONG: Phone = "\u{02D0}"; // ː
    pub const NASAL: Phone = "\u{0303}"; // the combining tilde
    pub const N_FINAL: Phone = "\u{0274}"; // ɴ
    pub const NG: Phone = "\u{014B}"; // ŋ
    pub const NY: Phone = "\u{0272}"; // ɲ
    pub const TS: Phone = "\u{02A6}"; // ʦ
    pub const DZ: Phone = "\u{02A3}"; // ʣ
    pub const TC: Phone = "\u{02A8}"; // ʨ
    pub const DZH: Phone = "\u{02A5}"; // ʥ
    pub const SH: Phone = "\u{0255}"; // ɕ
    pub const ZH: Phone = "\u{0291}"; // ʑ
    pub const FU: Phone = "\u{0278}"; // ɸ
    pub const HI: Phone = "\u{00E7}"; // ç
    pub const TAP: Phone = "\u{027E}"; // ɾ
    pub const G: Phone = "\u{0261}"; // ɡ
    pub const PAL: &str = "\u{02B2}"; // ʲ
}

/// Whether a devoiced vowel (i, u between voiceless consonants) is dropped from the output. The
/// models have no symbol for a voiceless vowel; dropping it is the nearest thing to what a
/// phonemizer without the diacritic writes. `false` writes every vowel.
pub const DEVOICE_DROP: bool = true;

#[cfg(test)]
fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static V: OnceLock<Option<u32>> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A41_JA").ok().and_then(|v| v.trim().parse::<u32>().ok())) == Some(n)
}
#[cfg(not(test))]
#[inline]
fn plant(_n: u32) -> bool {
    false
}

// ------------------------------------------------------------------------------ kana tables

/// Katakana to hiragana; everything else unchanged.
pub(super) fn to_hira(c: char) -> char {
    let u = c as u32;
    if (0x30A1..=0x30F6).contains(&u) {
        return char::from_u32(u - 0x60).unwrap_or(c);
    }
    c
}

pub(crate) fn is_hiragana(c: char) -> bool {
    ('\u{3041}'..='\u{309F}').contains(&c)
}

pub(crate) fn is_katakana(c: char) -> bool {
    ('\u{30A1}'..='\u{30FA}').contains(&c)
}

/// A kana or the prolonged sound mark.
pub(crate) fn is_kana_like(c: char) -> bool {
    is_hiragana(c) || is_katakana(c) || c == '\u{30FC}'
}

pub(crate) fn is_kanji(c: char) -> bool {
    matches!(c, '\u{4E00}'..='\u{9FFF}' | '\u{3400}'..='\u{4DBF}' | '\u{F900}'..='\u{FAFF}' | '\u{3005}' | '\u{3006}' | '\u{3007}')
}

/// The consonant ("" for none) and the vowel (a i u e o as an ASCII byte) of a hiragana.
/// "Z!" and "J!" are the voiced sibilants: affricates after a pause, ん or っ, fricatives elsewhere.
fn base(c: char) -> Option<(&'static str, u8)> {
    let r = match c {
        'あ' | 'ぁ' => ("", b'a'),
        'い' | 'ぃ' | 'ゐ' => ("", b'i'),
        'う' | 'ぅ' => ("", b'u'),
        'え' | 'ぇ' | 'ゑ' => ("", b'e'),
        'お' | 'ぉ' | 'を' => ("", b'o'),
        'か' | 'ゕ' => ("k", b'a'),
        'き' => ("k", b'i'),
        'く' => ("k", b'u'),
        'け' | 'ゖ' => ("k", b'e'),
        'こ' => ("k", b'o'),
        'が' => ("\u{0261}", b'a'),
        'ぎ' => ("\u{0261}", b'i'),
        'ぐ' => ("\u{0261}", b'u'),
        'げ' => ("\u{0261}", b'e'),
        'ご' => ("\u{0261}", b'o'),
        'さ' => ("s", b'a'),
        'し' => ("\u{0255}", b'i'),
        'す' => ("s", b'u'),
        'せ' => ("s", b'e'),
        'そ' => ("s", b'o'),
        'ざ' => ("Z!", b'a'),
        'じ' | 'ぢ' => ("J!", b'i'),
        'ず' | 'づ' => ("Z!", b'u'),
        'ぜ' => ("Z!", b'e'),
        'ぞ' => ("Z!", b'o'),
        'た' => ("t", b'a'),
        'ち' => ("\u{02A8}", b'i'),
        'つ' => ("\u{02A6}", b'u'),
        'て' => ("t", b'e'),
        'と' => ("t", b'o'),
        'だ' => ("d", b'a'),
        'で' => ("d", b'e'),
        'ど' => ("d", b'o'),
        'な' => ("n", b'a'),
        'に' => ("\u{0272}", b'i'),
        'ぬ' => ("n", b'u'),
        'ね' => ("n", b'e'),
        'の' => ("n", b'o'),
        'は' => ("h", b'a'),
        'ひ' => ("\u{00E7}", b'i'),
        'ふ' => ("\u{0278}", b'u'),
        'へ' => ("h", b'e'),
        'ほ' => ("h", b'o'),
        'ば' => ("b", b'a'),
        'び' => ("b", b'i'),
        'ぶ' => ("b", b'u'),
        'べ' => ("b", b'e'),
        'ぼ' => ("b", b'o'),
        'ぱ' => ("p", b'a'),
        'ぴ' => ("p", b'i'),
        'ぷ' => ("p", b'u'),
        'ぺ' => ("p", b'e'),
        'ぽ' => ("p", b'o'),
        'ま' => ("m", b'a'),
        'み' => ("m", b'i'),
        'む' => ("m", b'u'),
        'め' => ("m", b'e'),
        'も' => ("m", b'o'),
        'や' | 'ゃ' => ("j", b'a'),
        'ゆ' | 'ゅ' => ("j", b'u'),
        'よ' | 'ょ' => ("j", b'o'),
        'ら' => ("\u{027E}", b'a'),
        'り' => ("\u{027E}", b'i'),
        'る' => ("\u{027E}", b'u'),
        'れ' => ("\u{027E}", b'e'),
        'ろ' => ("\u{027E}", b'o'),
        'わ' | 'ゎ' => ("w", b'a'),
        'ゔ' => ("v", b'u'),
        _ => return None,
    };
    Some(r)
}

fn small_y(c: char) -> Option<u8> {
    match c {
        'ゃ' => Some(b'a'),
        'ゅ' => Some(b'u'),
        'ょ' => Some(b'o'),
        _ => None,
    }
}

fn small_v(c: char) -> Option<u8> {
    match c {
        'ぁ' => Some(b'a'),
        'ぃ' => Some(b'i'),
        'ぅ' => Some(b'u'),
        'ぇ' => Some(b'e'),
        'ぉ' => Some(b'o'),
        _ => None,
    }
}

/// The consonant with the palatal glide (きゃ: kʲ, しゃ: ɕ, ちゃ: ʨ, にゃ: ɲ, ひゃ: ç, いゃ: j).
fn palatal(cons: &'static str) -> &'static str {
    match cons {
        "k" => "k\u{02B2}",
        "\u{0261}" => "\u{0261}\u{02B2}",
        "b" => "b\u{02B2}",
        "p" => "p\u{02B2}",
        "m" => "m\u{02B2}",
        "\u{027E}" => "\u{027E}\u{02B2}",
        "\u{0278}" => "\u{0278}\u{02B2}",
        "t" => "t\u{02B2}",
        "d" => "d\u{02B2}",
        "v" => "v\u{02B2}",
        "" => "j",
        other => other,
    }
}

/// The consonant of a base kana + small ゃゅょ, or `None` when the pair is not a combination.
fn combine_y(c: char, cons: &'static str, vowel: u8) -> Option<&'static str> {
    match c {
        'て' | 'で' | 'ふ' | 'ゔ' => Some(palatal(cons)),
        _ => {
            if vowel == b'i' {
                Some(palatal(cons))
            } else {
                None
            }
        }
    }
}

/// The consonant of a base kana + small ぁぃぅぇぉ (ファ ウィ ティ トゥ シェ クァ ...).
fn combine_v(c: char, cons: &'static str, vowel: u8, v: u8) -> Option<&'static str> {
    if v == vowel {
        return None; // the same vowel: a long vowel, not a combination
    }
    match c {
        'う' => Some("w"),
        'い' => {
            if v == b'e' {
                Some("j")
            } else {
                None
            }
        }
        'ふ' | 'ゔ' | 'つ' => Some(cons),
        'く' => Some("kw"),
        'ぐ' => Some("\u{0261}w"),
        'て' | 'で' => {
            if v == b'i' {
                Some(cons)
            } else {
                None
            }
        }
        'と' | 'ど' => {
            if v == b'u' {
                Some(cons)
            } else {
                None
            }
        }
        'し' | 'じ' | 'ち' | 'ぢ' | 'に' | 'ひ' | 'き' | 'ぎ' | 'み' | 'り' | 'び' | 'ぴ' => {
            if v == b'e' {
                Some(palatal(cons))
            } else {
                None
            }
        }
        _ => None,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Unit {
    Mora { cons: &'static str, vowel: u8 },
    Moraic,
    Geminate,
    Prolong,
}

fn parse_units(reading: &str) -> Vec<Unit> {
    let cs: Vec<char> = reading.chars().map(to_hira).collect();
    let n = cs.len();
    let mut out: Vec<Unit> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i];
        if c == 'っ' {
            out.push(Unit::Geminate);
            i += 1;
            continue;
        }
        if c == 'ん' {
            out.push(Unit::Moraic);
            i += 1;
            continue;
        }
        if c == '\u{30FC}' {
            out.push(Unit::Prolong);
            i += 1;
            continue;
        }
        let (cons, vowel) = match base(c) {
            Some(x) => x,
            None => {
                i += 1;
                continue;
            }
        };
        if i + 1 < n {
            let nx = cs[i + 1];
            if let Some(v) = small_y(nx) {
                if let Some(c2) = combine_y(c, cons, vowel) {
                    out.push(Unit::Mora { cons: c2, vowel: v });
                    i += 2;
                    continue;
                }
            }
            if let Some(v) = small_v(nx) {
                if let Some(c2) = combine_v(c, cons, vowel, v) {
                    out.push(Unit::Mora { cons: c2, vowel: v });
                    i += 2;
                    continue;
                }
            }
        }
        out.push(Unit::Mora { cons, vowel });
        i += 1;
    }
    out
}

#[derive(Clone, Copy, Debug)]
struct M {
    cons: &'static str,
    vowel: u8,
    long: bool,
    gem: bool,
    dev: bool,
}

#[derive(Clone, Copy, Debug)]
enum It {
    M(M),
    N,
}

/// Does the vowel `cur` (with no consonant) lengthen the previous vowel `prev`?
pub(super) fn continues_long(prev: u8, cur: u8) -> bool {
    cur == prev || (prev == b'o' && cur == b'u') || (prev == b'e' && cur == b'i')
}

fn build_items(units: &[Unit]) -> Vec<It> {
    let mut items: Vec<It> = Vec::new();
    let mut pending_gem = false;
    for u in units {
        match *u {
            Unit::Geminate => {
                pending_gem = true;
            }
            Unit::Moraic => {
                items.push(It::N);
                pending_gem = false;
            }
            Unit::Prolong => {
                if !plant(1) {
                    if let Some(It::M(m)) = items.last_mut() {
                        m.long = true;
                    }
                }
            }
            Unit::Mora { cons, vowel } => {
                if cons.is_empty() && !pending_gem && !plant(5) {
                    if let Some(It::M(m)) = items.last_mut() {
                        if !m.long && continues_long(m.vowel, vowel) {
                            m.long = true;
                            continue;
                        }
                    }
                }
                items.push(It::M(M { cons, vowel, long: false, gem: pending_gem && !cons.is_empty() && !plant(6), dev: false }));
                pending_gem = false;
            }
        }
    }
    items
}

/// The sibilant consonants after resolution: affricate after a pause, ん or っ.
fn resolve(cons: &'static str, affricate: bool) -> &'static str {
    match cons {
        "Z!" => {
            if affricate {
                ph_ja::DZ
            } else {
                "z"
            }
        }
        "J!" => {
            if affricate {
                ph_ja::DZH
            } else {
                ph_ja::ZH
            }
        }
        other => other,
    }
}

fn voiceless(cons: &str) -> bool {
    matches!(
        cons,
        "k" | "s" | "t" | "h" | "p" | "\u{0255}" | "\u{02A8}" | "\u{02A6}" | "\u{00E7}" | "\u{0278}" | "k\u{02B2}" | "p\u{02B2}" | "t\u{02B2}" | "kw" | "\u{0278}\u{02B2}"
    )
}

fn mark_devoicing(items: &mut [It]) {
    let n = items.len();
    let mut prev_dev = false;
    for idx in 0..n {
        let cur = match items[idx] {
            It::M(m) => m,
            It::N => {
                prev_dev = false;
                continue;
            }
        };
        let mut dev = false;
        if (cur.vowel == b'i' || cur.vowel == b'u') && !cur.long && voiceless(cur.cons) && !prev_dev && idx + 1 < n {
            if let It::M(nx) = items[idx + 1] {
                if voiceless(nx.cons) || plant(3) {
                    dev = true;
                }
            }
        }
        // the final su of desu and masu
        if !dev && idx + 1 == n && idx >= 1 && cur.vowel == b'u' && cur.cons == "s" && !cur.long {
            if let It::M(pv) = items[idx - 1] {
                if (pv.cons == "m" && pv.vowel == b'a') || (pv.cons == "d" && pv.vowel == b'e') {
                    dev = true;
                }
            }
        }
        if dev {
            if let It::M(m) = &mut items[idx] {
                m.dev = true;
            }
        }
        prev_dev = dev;
    }
}

fn vowel_phone(b: u8) -> Phone {
    match b {
        b'a' => ph_ja::A,
        b'i' => ph_ja::I,
        b'u' => ph_ja::U,
        b'e' => ph_ja::E,
        _ => ph_ja::O,
    }
}

fn is_vowel_phone(p: Phone) -> bool {
    p == ph_ja::A || p == ph_ja::I || p == ph_ja::U || p == ph_ja::E || p == ph_ja::O
}

/// 1 = bilabial (m), 2 = n, 3 = velar (ŋ), 4 = ɲ, 0 = nasalise the vowel before it.
fn nasal_class(cons: &str) -> u8 {
    match cons.chars().next() {
        Some('p') | Some('b') | Some('m') => 1,
        Some('t') | Some('d') | Some('n') | Some('\u{02A6}') | Some('\u{02A8}') | Some('\u{02A3}') | Some('\u{02A5}') | Some('\u{027E}') => 2,
        Some('\u{0272}') => 4,
        Some('k') | Some('\u{0261}') => 3,
        _ => 0,
    }
}

fn nasalize(out: &mut Vec<Phone>) {
    let mut k = out.len();
    if k > 0 && out[k - 1] == ph_ja::LONG {
        k -= 1;
    }
    if k > 0 && is_vowel_phone(out[k - 1]) {
        out.insert(k, ph_ja::NASAL);
    } else {
        out.push(ph_ja::N_FINAL);
    }
}

/// A reading in kana to phones (model symbols). `drop_devoiced`: see `DEVOICE_DROP`.
pub(crate) fn kana_phones_with(reading: &str, drop_devoiced: bool) -> Vec<Phone> {
    let units = parse_units(reading);
    let mut items = build_items(&units);
    mark_devoicing(&mut items);
    let n = items.len();
    let mut out: Vec<Phone> = Vec::new();
    for idx in 0..n {
        match items[idx] {
            It::M(m) => {
                let prev_n = idx > 0 && matches!(items[idx - 1], It::N);
                let cons = resolve(m.cons, idx == 0 || prev_n || m.gem);
                if !cons.is_empty() {
                    out.push(cons);
                    if m.gem {
                        out.push(ph_ja::LONG);
                    }
                }
                if m.dev && drop_devoiced {
                    continue;
                }
                out.push(vowel_phone(m.vowel));
                if m.long {
                    out.push(ph_ja::LONG);
                }
            }
            It::N => {
                let next = if idx + 1 < n { Some(items[idx + 1]) } else { None };
                match next {
                    Some(It::M(nm)) => {
                        let nc = resolve(nm.cons, true);
                        let class = if plant(2) { 2 } else { nasal_class(nc) };
                        match class {
                            1 => out.push("m"),
                            2 => out.push("n"),
                            3 => out.push(ph_ja::NG),
                            4 => out.push(ph_ja::NY),
                            _ => nasalize(&mut out),
                        }
                    }
                    _ => out.push(ph_ja::N_FINAL),
                }
            }
        }
    }
    out
}

/// A reading in kana to phones with the default devoicing (`DEVOICE_DROP`).
pub(crate) fn kana_phones(reading: &str) -> Vec<Phone> {
    kana_phones_with(reading, DEVOICE_DROP)
}

// ------------------------------------------------------------------------------ segmentation

/// The pieces of a run: kana text to read, a word break, or a kanji the dictionary does not know.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum Tok {
    Kana(String),
    Break,
    Unknown,
}

fn push_kana(toks: &mut Vec<Tok>, s: &str) {
    if let Some(Tok::Kana(last)) = toks.last_mut() {
        last.push_str(s);
        return;
    }
    toks.push(Tok::Kana(s.to_string()));
}

const PARTICLE_PREV_ENDS: &[&str] = &[
    "これ", "それ", "あれ", "どれ", "ここ", "そこ", "あそこ", "どこ", "わたし", "あたし", "ぼく", "おれ", "きみ", "あなた", "だれ", "なに", "これら", "それら", "で", "に", "と", "の", "から", "まで",
];

/// Is the は or へ at `i` a particle (read wa or e)?
fn particle_ctx(run: &[char], i: usize) -> bool {
    if plant(4) {
        return false;
    }
    if i == 0 {
        return false;
    }
    let prev = run[i - 1];
    // after a kanji, a katakana or the prolonged mark: a particle
    if is_kanji(prev) || is_katakana(prev) || prev == '\u{30FC}' {
        return true;
    }
    let next = run.get(i + 1).copied();
    match next {
        None => true,
        Some(nc) => {
            if !is_hiragana(nc) {
                return true;
            }
            if matches!(nc, 'も' | 'と' | 'の' | 'で' | 'に' | 'ね') {
                return true;
            }
            // the hiragana before it ends with a demonstrative or a pronoun
            for w in PARTICLE_PREV_ENDS {
                let wc: Vec<char> = w.chars().collect();
                if i >= wc.len() && run[i - wc.len()..i] == wc[..] {
                    return true;
                }
            }
            false
        }
    }
}

/// Cuts a run of kanji and kana into readings with the dictionary (maximum munch).
pub(crate) fn segment_run(run: &[char]) -> Vec<Tok> {
    let n = run.len();
    let mut toks: Vec<Tok> = Vec::new();
    let mut last_word: Option<&'static str> = None;
    let mut i = 0;
    while i < n {
        let c = run[i];
        if is_kana_like(c) {
            if let Some((len, rd)) = ja_lex::longest(run, i) {
                if len >= 2 {
                    push_kana(&mut toks, rd);
                    last_word = Some(rd);
                    i += len;
                    continue;
                }
            }
            let part = c == 'は' || c == 'へ';
            let is_particle = c == 'を' || (part && particle_ctx(run, i));
            let reading: String = if c == 'を' {
                "お".to_string()
            } else if part && is_particle {
                if c == 'は' { "わ".to_string() } else { "え".to_string() }
            } else {
                c.to_string()
            };
            push_kana(&mut toks, &reading);
            last_word = None;
            if matches!(c, 'は' | 'へ' | 'を' | 'が' | 'に' | 'で' | 'と' | 'も' | 'の') {
                let prev_content = i > 0 && (is_kanji(run[i - 1]) || is_katakana(run[i - 1]));
                // で that begins the copula (です, でした, である) is not cut: it is one word with what follows
                let copula = c == 'で' && matches!(run.get(i + 1).copied(), Some('す' | 'し' | 'あ'));
                if !copula && (is_particle || (c != 'は' && c != 'へ' && c != 'を' && prev_content)) {
                    toks.push(Tok::Break);
                }
            }
            i += 1;
            continue;
        }
        if is_kanji(c) {
            if let Some((len, rd)) = ja_lex::longest(run, i) {
                push_kana(&mut toks, rd);
                last_word = Some(rd);
                i += len;
                continue;
            }
            if c == '\u{3005}' {
                if let Some(rd) = last_word {
                    push_kana(&mut toks, rd);
                    i += 1;
                    continue;
                }
            }
            toks.push(Tok::Unknown);
            last_word = None;
            i += 1;
            continue;
        }
        i += 1;
    }
    toks
}

// ------------------------------------------------------------------------------ Latin words

/// The name of a letter in Japanese (the English letter names in kana).
pub(crate) fn letter_name(c: char) -> Option<&'static str> {
    let r = match c.to_ascii_lowercase() {
        'a' => "えー",
        'b' => "びー",
        'c' => "しー",
        'd' => "でぃー",
        'e' => "いー",
        'f' => "えふ",
        'g' => "じー",
        'h' => "えいち",
        'i' => "あい",
        'j' => "じぇー",
        'k' => "けー",
        'l' => "える",
        'm' => "えむ",
        'n' => "えぬ",
        'o' => "おー",
        'p' => "ぴー",
        'q' => "きゅー",
        'r' => "あーる",
        's' => "えす",
        't' => "てぃー",
        'u' => "ゆー",
        'v' => "ぶい",
        'w' => "だぶりゅー",
        'x' => "えっくす",
        'y' => "わい",
        'z' => "ぜっと",
        _ => return None,
    };
    Some(r)
}

/// The letters of `s` spelled by their names.
pub(crate) fn spell_letters(s: &str) -> String {
    let mut out = String::new();
    for c in s.chars() {
        if let Some(n) = letter_name(c) {
            out.push_str(n);
        }
    }
    out
}

/// Whole words with a fixed reading (lowercase ASCII).
const LATIN_WORDS: &[(&str, &str)] = &[
    ("the", "ざ"),
    ("of", "おぶ"),
    ("and", "あんど"),
    ("to", "とぅ"),
    ("is", "いず"),
    ("in", "いん"),
    ("it", "いっと"),
    ("you", "ゆー"),
    ("me", "みー"),
    ("we", "うぃー"),
    ("hello", "はろー"),
    ("world", "わーるど"),
    ("windows", "うぃんどうず"),
    ("linux", "りなっくす"),
    ("google", "ぐーぐる"),
    ("youtube", "ゆーちゅーぶ"),
    ("iphone", "あいふぉん"),
    ("android", "あんどろいど"),
    ("internet", "いんたーねっと"),
    ("computer", "こんぴゅーたー"),
    ("email", "いーめーる"),
    ("mail", "めーる"),
    ("web", "うぇぶ"),
    ("site", "さいと"),
    ("page", "ぺーじ"),
    ("home", "ほーむ"),
    ("click", "くりっく"),
    ("app", "あっぷ"),
    ("buriti", "ぶりてぃ"),
    ("ok", "おーけー"),
    ("yes", "いえす"),
    ("no", "のー"),
    ("thanks", "さんくす"),
    ("please", "ぷりーず"),
    ("sorry", "そーりー"),
    ("hi", "はい"),
    ("bye", "ばいばい"),
    ("good", "ぐっど"),
    ("morning", "もーにんぐ"),
    ("night", "ないと"),
    ("love", "らぶ"),
    ("coffee", "こーひー"),
    ("tv", "てれび"),
    ("pc", "ぴーしー"),
    ("ai", "えーあい"),
    ("japan", "じゃぱん"),
    ("english", "いんぐりっしゅ"),
    ("model", "もでる"),
    ("text", "てきすと"),
    ("audio", "おーでぃお"),
    ("video", "びでお"),
    ("file", "ふぁいる"),
    ("data", "でーた"),
    ("server", "さーばー"),
    ("local", "ろーかる"),
    ("test", "てすと"),
    ("one", "わん"),
    ("two", "つー"),
    ("three", "すりー"),
    ("com", "こむ"),
    ("net", "ねっと"),
    ("org", "おーぐ"),
];

fn is_v(c: char) -> bool {
    matches!(c, 'a' | 'e' | 'i' | 'o' | 'u')
}

fn vidx(c: char) -> usize {
    match c {
        'a' => 0,
        'i' => 1,
        'u' => 2,
        'e' => 3,
        _ => 4,
    }
}

/// The English spelling rewritten as romaji letters (a few rules: ph th ck c qu x l v, the
/// long vowels ee ea oo ai ay, the silent final e, the final -er).
fn rewrite_latin(s: &str) -> Vec<char> {
    let cs: Vec<char> = s.chars().collect();
    let n = cs.len();
    let mut r: Vec<char> = Vec::new();
    let mut i = 0;
    while i < n {
        let c = cs[i];
        let nx = cs.get(i + 1).copied().unwrap_or(' ');
        // the final -er -ir -ur -ar -or
        if is_v(c) && nx == 'r' && i + 2 == n && i > 0 {
            r.push('a');
            r.push('a');
            i += 2;
            continue;
        }
        match c {
            'c' => {
                if nx == 'h' {
                    r.push('c');
                    r.push('h');
                    i += 2;
                } else if nx == 'k' {
                    r.push('k');
                    r.push('k');
                    i += 2;
                } else if nx == 'e' || nx == 'i' || nx == 'y' {
                    r.push('s');
                    i += 1;
                } else {
                    r.push('k');
                    i += 1;
                }
            }
            'p' => {
                if nx == 'h' {
                    r.push('f');
                    i += 2;
                } else {
                    r.push('p');
                    i += 1;
                }
            }
            't' => {
                if nx == 'h' {
                    r.push('s');
                    i += 2;
                } else {
                    r.push('t');
                    i += 1;
                }
            }
            'w' => {
                r.push('w');
                i += if nx == 'h' { 2 } else { 1 };
            }
            'g' => {
                if nx == 'h' {
                    if i == 0 {
                        r.push('g');
                    }
                    i += 2;
                } else {
                    r.push('g');
                    i += 1;
                }
            }
            'q' => {
                r.push('k');
                if nx == 'u' {
                    r.push('w');
                    i += 2;
                } else {
                    i += 1;
                }
            }
            'x' => {
                r.push('k');
                r.push('s');
                i += 1;
            }
            'l' => {
                r.push('r');
                i += 1;
            }
            'v' => {
                r.push('b');
                i += 1;
            }
            'y' => {
                let prev = r.last().copied();
                let after_vowel_or_start = prev.map_or(true, is_v);
                let palatal_ok = prev.map_or(false, |p| matches!(p, 'k' | 'g' | 'n' | 'h' | 'b' | 'p' | 'm' | 'r')) && is_v(nx);
                if after_vowel_or_start || palatal_ok {
                    r.push('y');
                } else {
                    r.push('i');
                    if i + 1 == n {
                        r.push('i');
                    }
                }
                i += 1;
            }
            'e' => {
                if nx == 'e' || nx == 'a' {
                    r.push('i');
                    r.push('i');
                    i += 2;
                } else {
                    r.push('e');
                    i += 1;
                }
            }
            'o' => {
                if nx == 'o' {
                    r.push('u');
                    r.push('u');
                    i += 2;
                } else if nx == 'w' && i + 2 == n {
                    r.push('a');
                    r.push('u');
                    i += 2;
                } else {
                    r.push('o');
                    i += 1;
                }
            }
            'a' => {
                if nx == 'i' || nx == 'y' {
                    r.push('e');
                    r.push('i');
                    i += 2;
                } else {
                    r.push('a');
                    i += 1;
                }
            }
            _ => {
                if c.is_ascii_lowercase() {
                    r.push(c);
                }
                i += 1;
            }
        }
    }
    // the silent final e lengthens the vowel before the consonant (name -> neimu)
    let m = r.len();
    if m >= 3 && r[m - 1] == 'e' && !is_v(r[m - 2]) && r[m - 2] != 'y' && is_v(r[m - 3]) {
        r.pop();
        let v = r[m - 3];
        let rep: [char; 2] = match v {
            'a' => ['e', 'i'],
            'i' => ['a', 'i'],
            'o' => ['o', 'o'],
            'u' => ['u', 'u'],
            _ => ['i', 'i'],
        };
        r.remove(m - 3);
        r.insert(m - 3, rep[1]);
        r.insert(m - 3, rep[0]);
    }
    r
}

const ROW_VOWELS: [&str; 5] = ["あ", "い", "う", "え", "お"];

fn row(key: &str) -> Option<[&'static str; 5]> {
    Some(match key {
        "k" => ["か", "き", "く", "け", "こ"],
        "g" => ["が", "ぎ", "ぐ", "げ", "ご"],
        "s" => ["さ", "し", "す", "せ", "そ"],
        "z" => ["ざ", "じ", "ず", "ぜ", "ぞ"],
        "t" => ["た", "てぃ", "とぅ", "て", "と"],
        "d" => ["だ", "でぃ", "どぅ", "で", "ど"],
        "n" => ["な", "に", "ぬ", "ね", "の"],
        "h" => ["は", "ひ", "ふ", "へ", "ほ"],
        "b" => ["ば", "び", "ぶ", "べ", "ぼ"],
        "p" => ["ぱ", "ぴ", "ぷ", "ぺ", "ぽ"],
        "m" => ["ま", "み", "む", "め", "も"],
        "r" => ["ら", "り", "る", "れ", "ろ"],
        "y" => ["や", "い", "ゆ", "いぇ", "よ"],
        "w" => ["わ", "うぃ", "う", "うぇ", "うぉ"],
        "f" => ["ふぁ", "ふぃ", "ふ", "ふぇ", "ふぉ"],
        "j" => ["じゃ", "じ", "じゅ", "じぇ", "じょ"],
        "sh" => ["しゃ", "し", "しゅ", "しぇ", "しょ"],
        "ch" => ["ちゃ", "ち", "ちゅ", "ちぇ", "ちょ"],
        "ts" => ["つぁ", "つぃ", "つ", "つぇ", "つぉ"],
        "ky" => ["きゃ", "き", "きゅ", "きぇ", "きょ"],
        "gy" => ["ぎゃ", "ぎ", "ぎゅ", "ぎぇ", "ぎょ"],
        "ny" => ["にゃ", "に", "にゅ", "にぇ", "にょ"],
        "hy" => ["ひゃ", "ひ", "ひゅ", "ひぇ", "ひょ"],
        "by" => ["びゃ", "び", "びゅ", "びぇ", "びょ"],
        "py" => ["ぴゃ", "ぴ", "ぴゅ", "ぴぇ", "ぴょ"],
        "my" => ["みゃ", "み", "みゅ", "みぇ", "みょ"],
        "ry" => ["りゃ", "り", "りゅ", "りぇ", "りょ"],
        _ => return None,
    })
}

fn romaji_to_kana(r: &[char]) -> String {
    let n = r.len();
    let mut out = String::new();
    let mut prev_vowel: Option<usize> = None;
    let mut i = 0;
    while i < n {
        let c = r[i];
        let nx = r.get(i + 1).copied();
        if is_v(c) {
            let vi = vidx(c);
            if prev_vowel == Some(vi) {
                out.push('\u{30FC}');
            } else {
                out.push_str(ROW_VOWELS[vi]);
            }
            prev_vowel = Some(vi);
            i += 1;
            continue;
        }
        prev_vowel = None;
        if c == 'n' {
            let to_vowel = nx.map_or(false, |x| is_v(x) || x == 'y');
            if !to_vowel {
                out.push('ん');
                i += 1;
                continue;
            }
        }
        if c == 'm' && matches!(nx, Some('b') | Some('p') | Some('m')) {
            out.push('ん');
            i += 1;
            continue;
        }
        if let Some(x) = nx {
            if x == c && !matches!(c, 'n' | 'm' | 'y' | 'w' | 'h') {
                out.push('っ');
                i += 1;
                continue;
            }
            if c == 't' && x == 'c' && r.get(i + 2) == Some(&'h') {
                out.push('っ');
                i += 1;
                continue;
            }
        }
        let mut key = String::new();
        key.push(c);
        let mut used = 1usize;
        if let Some(x) = nx {
            let mut two = String::new();
            two.push(c);
            two.push(x);
            if matches!(two.as_str(), "sh" | "ch" | "ts" | "ky" | "gy" | "ny" | "hy" | "by" | "py" | "my" | "ry") {
                key = two;
                used = 2;
            }
        }
        let rw = match row(&key) {
            Some(x) => x,
            None => {
                i += 1;
                continue;
            }
        };
        let vpos = i + used;
        if vpos < n && is_v(r[vpos]) {
            let vi = vidx(r[vpos]);
            out.push_str(rw[vi]);
            prev_vowel = Some(vi);
            i = vpos + 1;
        } else if key == "y" || key == "w" {
            i += used;
        } else {
            let dv = match key.as_str() {
                "t" | "d" => 4,
                "j" | "sh" | "ch" => 1,
                _ => 2,
            };
            out.push_str(rw[dv]);
            i += used;
        }
    }
    out
}

/// A lowercase Latin word in the English-katakana way, as hiragana text.
pub(crate) fn latin_word_to_kana(s: &str) -> String {
    if let Some((_, r)) = LATIN_WORDS.iter().find(|(w, _)| *w == s) {
        return r.to_string();
    }
    romaji_to_kana(&rewrite_latin(s))
}

/// Does the word have a vowel letter (a e i o u y)?
pub(crate) fn has_vowel_letter(s: &str) -> bool {
    s.chars().any(|c| matches!(c, 'a' | 'e' | 'i' | 'o' | 'u' | 'y'))
}

/// Latin word reading: the table, then the names of the letters for acronyms and words without a
/// vowel, then the katakana-style rules.
pub(crate) fn latin_reading(lower: &str, all_upper: bool) -> String {
    if lower.is_empty() {
        return String::new();
    }
    if let Some((_, r)) = LATIN_WORDS.iter().find(|(w, _)| *w == lower) {
        return r.to_string();
    }
    let len = lower.chars().count();
    if len == 1 || !has_vowel_letter(lower) || (all_upper && len <= 3) {
        return spell_letters(lower);
    }
    latin_word_to_kana(lower)
}
