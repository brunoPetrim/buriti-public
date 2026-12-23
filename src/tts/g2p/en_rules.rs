//! Letter-to-sound rules of the English front end, written from the author's own knowledge of
//! English spelling (no copy of any pronunciation data). They are the fallback for the words the
//! dictionary does not have (names, brands, new words): they must never panic and must give
//! something speakable, not something perfect. They write the same symbol style as the
//! dictionary (Misaki US): A I O W Y diphthongs, ʤ ʧ affricates, ɹ, T flap, ᵊ syllabic l and n,
//! ᵻ reduced vowel, the stress mark right before the vowel.
//!
//! Method: the word is cut into PIECES (consonants, vowels with a stressed and an unstressed
//! form, fixed unstressable syllables of suffixes), then the stress is placed by simple English
//! habits, the unstressed vowels are reduced and a t between a stressed and an unstressed vowel
//! becomes the flap T.

use super::en_symbols::ph_en;

#[derive(Clone, Copy, Debug)]
enum P {
    /// A consonant (or a fixed sound that never changes).
    C(&'static str),
    /// A vowel: (stressed form, unstressed form).
    V(&'static str, &'static str),
    /// A fixed syllable that never takes the stress (suffix syllables, syllabic l and n).
    N(&'static str),
}

/// What the body of a word looks like at its end.
#[derive(Clone, Copy, Default)]
struct Flags {
    /// A silent final e was removed (soft c, g, s; "are" words).
    silent_e: bool,
    /// The vowel before one final consonant is long (silent e, or a final -le after one consonant).
    long: bool,
    /// The body ends in a vowel that is followed by a stress-attracting suffix (nation).
    long_end: bool,
}

fn isv(b: u8) -> bool {
    matches!(b, b'a' | b'e' | b'i' | b'o' | b'u')
}
fn isc(b: u8) -> bool {
    b.is_ascii_lowercase() && !isv(b) && b != b'y'
}
fn at(w: &[u8], i: usize) -> u8 {
    if i < w.len() {
        w[i]
    } else {
        0
    }
}
fn starts(w: &[u8], i: usize, pat: &str) -> bool {
    let p = pat.as_bytes();
    i + p.len() <= w.len() && &w[i..i + p.len()] == p
}
fn ends(w: &[u8], pat: &str) -> bool {
    let p = pat.as_bytes();
    w.len() >= p.len() && &w[w.len() - p.len()..] == p
}
fn soft(b: u8) -> bool {
    b == b'e' || b == b'i' || b == b'y'
}
fn has_vowel_letter(w: &[u8]) -> bool {
    w.iter().any(|&b| isv(b) || b == b'y')
}

/// The word reduced to lowercase ASCII letters, apostrophes and hyphens (accented Latin letters
/// lose their accent, ß becomes ss, every other character is dropped).
pub fn fold(word: &str) -> String {
    let mut s = String::new();
    for c in word.chars() {
        match c {
            'a'..='z' | '\'' | '-' => s.push(c),
            'A'..='Z' => s.push(c.to_ascii_lowercase()),
            '\u{2019}' => s.push('\''),
            'à' | 'á' | 'â' | 'ã' | 'ä' | 'å' | 'À' | 'Á' | 'Â' | 'Ã' | 'Ä' | 'Å' => s.push('a'),
            'ç' | 'Ç' => s.push('c'),
            'è' | 'é' | 'ê' | 'ë' | 'È' | 'É' | 'Ê' | 'Ë' => s.push('e'),
            'ì' | 'í' | 'î' | 'ï' | 'Ì' | 'Í' | 'Î' | 'Ï' => s.push('i'),
            'ñ' | 'Ñ' => s.push('n'),
            'ò' | 'ó' | 'ô' | 'õ' | 'ö' | 'ø' | 'Ò' | 'Ó' | 'Ô' | 'Õ' | 'Ö' | 'Ø' => s.push('o'),
            'ù' | 'ú' | 'û' | 'ü' | 'Ù' | 'Ú' | 'Û' | 'Ü' => s.push('u'),
            'ý' | 'ÿ' | 'Ý' => s.push('y'),
            'ß' => s.push_str("ss"),
            _ => {}
        }
    }
    s
}

/// The model symbols of the name of a letter ("a" -> "ˈA").
pub fn letter_name(c: char) -> Option<&'static str> {
    let l = c.to_ascii_lowercase();
    Some(match l {
        'a' => "\u{02C8}A",
        'b' => "b\u{02C8}i",
        'c' => "s\u{02C8}i",
        'd' => "d\u{02C8}i",
        'e' => "\u{02C8}i",
        'f' => "\u{02C8}\u{025B}f",
        'g' => "\u{02A4}\u{02C8}i",
        'h' => "\u{02C8}A\u{02A7}",
        'i' => "\u{02C8}I",
        'j' => "\u{02A4}\u{02C8}A",
        'k' => "k\u{02C8}A",
        'l' => "\u{02C8}\u{025B}l",
        'm' => "\u{02C8}\u{025B}m",
        'n' => "\u{02C8}\u{025B}n",
        'o' => "\u{02C8}O",
        'p' => "p\u{02C8}i",
        'q' => "kj\u{02C8}u",
        'r' => "\u{02C8}\u{0251}\u{0279}",
        's' => "\u{02C8}\u{025B}s",
        't' => "t\u{02C8}i",
        'u' => "j\u{02C8}u",
        'v' => "v\u{02C8}i",
        'w' => "d\u{02C8}\u{028C}b\u{1D4A}lju",
        'x' => "\u{02C8}\u{025B}ks",
        'y' => "w\u{02C8}I",
        'z' => "z\u{02C8}i",
        _ => return None,
    })
}

/// A word read letter by letter (an acronym): every letter but the last gets the secondary stress.
pub fn spell(word: &str) -> String {
    let letters: Vec<&'static str> = fold(word).chars().filter_map(letter_name).collect();
    let mut out = String::new();
    let n = letters.len();
    for (k, name) in letters.iter().enumerate() {
        if k + 1 < n {
            out.push_str(&name.replace(ph_en::STRESS, ph_en::SECONDARY));
        } else {
            out.push_str(name);
        }
    }
    out
}

// ---------------------------------------------------------------------------------------------
// vowels

fn vowel(w: &[u8], i: usize, f: Flags, only_vowel: bool) -> (P, usize) {
    let n = w.len();
    let c = w[i];
    let nx = at(w, i + 1);
    let nx2 = at(w, i + 2);
    let prev = if i > 0 { w[i - 1] } else { 0 };
    let j = i + 1;
    let long = (f.long && ((j + 1 == n && isc(at(w, j))) || (j + 2 == n && (starts(w, j, "th") || starts(w, j, "ch") || starts(w, j, "sh") || starts(w, j, "st"))))) || (f.long_end && j == n);
    match c {
        b'a' => {
            if nx == b'u' || nx == b'w' {
                return (P::V("\u{0254}", "\u{0259}"), 2);
            }
            if nx == b'i' || nx == b'y' {
                return (P::V("A", "A"), 2);
            }
            if nx == b'r' {
                if nx2 == b'r' {
                    return (P::V("\u{025B}\u{0279}", "\u{0259}\u{0279}"), 3);
                }
                if prev == b'w' {
                    return (P::V("\u{0254}\u{0279}", "\u{0259}\u{0279}"), 2);
                }
                if (f.silent_e && j + 1 == n) || isv(nx2) || nx2 == b'y' {
                    return (P::V("\u{025B}\u{0279}", "\u{0259}\u{0279}"), 2);
                }
                return (P::V("\u{0251}\u{0279}", "\u{0259}\u{0279}"), 2);
            }
            if nx == b'l' {
                if nx2 == b'l' || nx2 == b't' || nx2 == b's' {
                    return (P::V("\u{0254}", "\u{0259}"), 1);
                }
                if nx2 == b'k' {
                    return (P::V("\u{0254}", "\u{0259}"), 2);
                }
                if nx2 == b'm' {
                    return (P::V("\u{0251}", "\u{0259}"), 2);
                }
            }
            if long {
                return (P::V("A", "A"), 1);
            }
            if j == n {
                return (P::V("\u{0251}", "\u{0259}"), 1);
            }
            (P::V("\u{00E6}", "\u{0259}"), 1)
        }
        b'e' => {
            if nx == b'e' {
                return (P::V("i", "i"), 2);
            }
            if nx == b'a' {
                if nx2 == b'r' {
                    let nx3 = at(w, i + 3);
                    if nx3 == 0 || isv(nx3) || nx3 == b's' {
                        return (P::V("\u{026A}\u{0279}", "\u{026A}\u{0279}"), 3);
                    }
                    return (P::V("\u{025C}\u{0279}", "\u{0259}\u{0279}"), 3);
                }
                if starts(w, i, "ead") || starts(w, i, "eath") || starts(w, i, "ealth") || starts(w, i, "eather") || starts(w, i, "easure") || starts(w, i, "eavy") || starts(w, i, "eaven") {
                    return (P::V("\u{025B}", "\u{0259}"), 2);
                }
                return (P::V("i", "i"), 2);
            }
            if nx == b'i' {
                if prev == b'c' {
                    return (P::V("i", "i"), 2);
                }
                return (P::V("A", "A"), 2);
            }
            if nx == b'u' {
                return (P::V("ju", "ju"), 2);
            }
            if nx == b'w' {
                if matches!(prev, b'n' | b'd' | b't' | b's' | b'l' | b'r' | b'j') {
                    return (P::V("u", "u"), 2);
                }
                return (P::V("ju", "ju"), 2);
            }
            if nx == b'y' {
                if j + 1 == n {
                    return (P::V("i", "i"), 2);
                }
                return (P::V("A", "A"), 2);
            }
            if nx == b'r' {
                if nx2 == b'r' {
                    return (P::V("\u{025B}\u{0279}", "\u{0259}\u{0279}"), 3);
                }
                if isv(nx2) || nx2 == b'y' {
                    return (P::V("\u{025B}\u{0279}", "\u{0259}\u{0279}"), 2);
                }
                if f.silent_e && j + 1 == n {
                    return (P::V("\u{026A}\u{0279}", "\u{026A}\u{0279}"), 2);
                }
                return (P::V("\u{025C}\u{0279}", "\u{0259}\u{0279}"), 2);
            }
            if long || j == n {
                return (P::V("i", "i"), 1);
            }
            (P::V("\u{025B}", "\u{0259}"), 1)
        }
        b'i' => {
            if nx == b'e' {
                if j + 1 == n {
                    return (P::V("I", "I"), 2);
                }
                return (P::V("i", "i"), 2);
            }
            if nx == b'g' && nx2 == b'h' {
                return (P::V("I", "I"), 3);
            }
            if nx == b'r' {
                if f.silent_e && j + 1 == n {
                    return (P::V("I\u{0259}\u{0279}", "I\u{0259}\u{0279}"), 2);
                }
                if nx2 == b'r' {
                    return (P::V("\u{026A}\u{0279}", "\u{026A}\u{0279}"), 3);
                }
                return (P::V("\u{025C}\u{0279}", "\u{0259}\u{0279}"), 2);
            }
            if (nx == b'n' && nx2 == b'd' && j + 2 == n) || (nx == b'l' && nx2 == b'd' && j + 2 == n) || (nx == b'g' && nx2 == b'n' && j + 2 == n) {
                return (P::V("I", "I"), 1);
            }
            if long {
                return (P::V("I", "I"), 1);
            }
            if nx == b'a' || j == n {
                return (P::V("i", "i"), 1);
            }
            (P::V("\u{026A}", "\u{026A}"), 1)
        }
        b'o' => {
            if nx == b'o' {
                if nx2 == b'k' {
                    return (P::V("\u{028A}", "\u{028A}"), 2);
                }
                if nx2 == b'r' {
                    return (P::V("\u{0254}\u{0279}", "\u{0254}\u{0279}"), 3);
                }
                return (P::V("u", "u"), 2);
            }
            if nx == b'a' {
                if nx2 == b'r' {
                    return (P::V("\u{0254}\u{0279}", "\u{0254}\u{0279}"), 3);
                }
                return (P::V("O", "O"), 2);
            }
            if nx == b'i' || nx == b'y' {
                return (P::V("Y", "Y"), 2);
            }
            if nx == b'u' {
                if starts(w, i, "ough") {
                    return (P::V("\u{0254}", "\u{0254}"), 4);
                }
                if nx2 == b'r' {
                    return (P::V("\u{0254}\u{0279}", "\u{0259}\u{0279}"), 3);
                }
                return (P::V("W", "W"), 2);
            }
            if nx == b'w' {
                if i + 2 == n {
                    if matches!(prev, b'h' | b'n' | b'c' | b'v' | b'w') {
                        return (P::V("W", "W"), 2);
                    }
                    return (P::V("O", "O"), 2);
                }
                if nx2 == b'n' {
                    let old = i == 0 || matches!(prev, b'k' | b'h' | b'l') || (prev == b'r' && i >= 2 && w[i - 2] == b'g');
                    if old {
                        return (P::V("O", "O"), 2);
                    }
                    return (P::V("W", "W"), 2);
                }
                if matches!(nx2, b'l' | b'e' | b'd') {
                    return (P::V("W", "W"), 2);
                }
                return (P::V("O", "O"), 2);
            }
            if nx == b'r' {
                if prev == b'w' {
                    return (P::V("\u{025C}\u{0279}", "\u{0259}\u{0279}"), 2);
                }
                if nx2 == b'r' {
                    return (P::V("\u{0254}\u{0279}", "\u{0259}\u{0279}"), 3);
                }
                return (P::V("\u{0254}\u{0279}", "\u{0259}\u{0279}"), 2);
            }
            if nx == b'l' && (nx2 == b'd' || nx2 == b't') {
                return (P::V("O", "O"), 1);
            }
            if nx == b'l' && nx2 == b'l' && j + 2 == n && matches!(prev, b'r' | b'p' | b't') {
                return (P::V("O", "O"), 1);
            }
            if nx == b's' && nx2 == b't' && j + 2 == n {
                return (P::V("O", "O"), 1);
            }
            if long || j == n {
                return (P::V("O", "O"), 1);
            }
            (P::V("\u{0251}", "\u{0259}"), 1)
        }
        b'u' => {
            if nx == b'i' {
                return (P::V("u", "u"), 2);
            }
            if nx == b'e' && j + 1 == n {
                return (P::V("u", "u"), 2);
            }
            if nx == b'r' {
                if f.silent_e && j + 1 == n {
                    if matches!(prev, b'k' | b'p' | b'm' | b'f' | b'h' | b'v' | b'b' | b'c') {
                        return (P::V("j\u{028A}\u{0279}", "j\u{028A}\u{0279}"), 2);
                    }
                    return (P::V("\u{028A}\u{0279}", "\u{028A}\u{0279}"), 2);
                }
                if nx2 == b'r' {
                    return (P::V("\u{025C}\u{0279}", "\u{0259}\u{0279}"), 3);
                }
                return (P::V("\u{025C}\u{0279}", "\u{0259}\u{0279}"), 2);
            }
            if long {
                if matches!(prev, b'k' | b'm' | b'h' | b'f' | b'v' | b'p' | b'b' | b'c') {
                    return (P::V("ju", "ju"), 1);
                }
                return (P::V("u", "u"), 1);
            }
            if ((nx == b'l' && nx2 == b'l') || (nx == b's' && nx2 == b'h')) && matches!(prev, b'p' | b'b' | b'f') {
                return (P::V("\u{028A}", "\u{028A}"), 1);
            }
            if j == n {
                return (P::V("u", "u"), 1);
            }
            (P::V("\u{028C}", "\u{0259}"), 1)
        }
        _ => {
            // y as a vowel
            if j == n {
                if only_vowel {
                    return (P::V("I", "I"), 1);
                }
                return (P::V("i", "i"), 1);
            }
            (P::V("\u{026A}", "\u{026A}"), 1)
        }
    }
}

// ---------------------------------------------------------------------------------------------
// consonants

fn cons(w: &[u8], i: usize, f: Flags, out: &mut Vec<P>) -> usize {
    let n = w.len();
    let c = w[i];
    let nx = at(w, i + 1);
    let nx2 = at(w, i + 2);
    let prev = if i > 0 { w[i - 1] } else { 0 };
    let dbl = |out: &mut Vec<P>, s: &'static str| -> usize {
        out.push(P::C(s));
        if nx == c {
            2
        } else {
            1
        }
    };
    match c {
        b'b' => {
            if i + 1 == n && prev == b'm' {
                return 1;
            }
            dbl(out, "b")
        }
        b'c' => {
            if nx == b'h' {
                if nx2 == b'r' {
                    out.push(P::C("k"));
                } else {
                    out.push(P::C("\u{02A7}"));
                }
                return 2;
            }
            if nx == b'k' {
                out.push(P::C("k"));
                return 2;
            }
            if nx == b'c' {
                if soft(nx2) {
                    out.push(P::C("k"));
                    out.push(P::C("s"));
                } else {
                    out.push(P::C("k"));
                }
                return 2;
            }
            if soft(nx) || (i + 1 == n && f.silent_e) {
                out.push(P::C("s"));
                return 1;
            }
            out.push(P::C("k"));
            1
        }
        b'd' => {
            if nx == b'g' && (soft(nx2) || (i + 2 == n && f.silent_e)) {
                return 1;
            }
            dbl(out, "d")
        }
        b'f' => dbl(out, "f"),
        b'g' => {
            if nx == b'h' {
                if i == 0 {
                    out.push(P::C("\u{0261}"));
                } else if i + 2 == n && prev == b'u' {
                    out.push(P::C("f"));
                }
                return 2;
            }
            if nx == b'n' {
                if i == 0 || i + 2 == n {
                    return 1;
                }
                out.push(P::C("\u{0261}"));
                return 1;
            }
            if nx == b'u' && nx2 == b'e' && i + 3 == n {
                out.push(P::C("\u{0261}"));
                return 3;
            }
            if nx == b'u' && soft(nx2) {
                out.push(P::C("\u{0261}"));
                return 2;
            }
            if soft(nx) || (i + 1 == n && f.silent_e && prev != b'u') {
                out.push(P::C("\u{02A4}"));
                return 1;
            }
            if nx == b'g' {
                out.push(P::C("\u{0261}"));
                return 2;
            }
            out.push(P::C("\u{0261}"));
            1
        }
        b'h' => {
            if prev == b'r' && i == 1 {
                return 1;
            }
            if isv(nx) {
                out.push(P::C("h"));
            }
            1
        }
        b'j' => {
            out.push(P::C("\u{02A4}"));
            1
        }
        b'k' => {
            if nx == b'n' && i == 0 {
                return 1;
            }
            dbl(out, "k")
        }
        b'l' => dbl(out, "l"),
        b'm' => dbl(out, "m"),
        b'n' => {
            if nx == b'g' {
                if soft(nx2) || (i + 2 == n && f.silent_e) {
                    out.push(P::C("n"));
                    return 1;
                }
                if isv(nx2) || nx2 == b'l' || nx2 == b'r' {
                    out.push(P::C("\u{014B}"));
                    out.push(P::C("\u{0261}"));
                    return 2;
                }
                out.push(P::C("\u{014B}"));
                return 2;
            }
            if nx == b'k' {
                out.push(P::C("\u{014B}"));
                return 1;
            }
            dbl(out, "n")
        }
        b'p' => {
            if nx == b'h' {
                out.push(P::C("f"));
                return 2;
            }
            if i == 0 && (nx == b's' || nx == b'n') {
                return 1;
            }
            dbl(out, "p")
        }
        b'q' => {
            if nx == b'u' {
                out.push(P::C("k"));
                out.push(P::C("w"));
                return 2;
            }
            out.push(P::C("k"));
            1
        }
        b'r' => dbl(out, "\u{0279}"),
        b's' => {
            if nx == b'h' {
                out.push(P::C("\u{0283}"));
                return 2;
            }
            if nx == b'c' {
                if soft(nx2) {
                    out.push(P::C("s"));
                    return 2;
                }
                if nx2 == b'h' {
                    out.push(P::C("s"));
                    out.push(P::C("k"));
                    return 3;
                }
            }
            if nx == b's' {
                out.push(P::C("s"));
                return 2;
            }
            if isv(prev) && isv(nx) {
                out.push(P::C("z"));
                return 1;
            }
            if i + 1 == n && f.silent_e {
                let voiced = matches!(prev, b'i' | b'o') || (prev == b'u' && !(i >= 2 && w[i - 2] == b'o'));
                out.push(P::C(if voiced { "z" } else { "s" }));
                return 1;
            }
            out.push(P::C("s"));
            1
        }
        b't' => {
            if nx == b'h' {
                out.push(P::C("\u{03B8}"));
                return 2;
            }
            if nx == b'c' && nx2 == b'h' {
                out.push(P::C("\u{02A7}"));
                return 3;
            }
            if nx == b'i' && isv(nx2) && nx2 != b'e' {
                out.push(P::C("\u{0283}"));
                return 2;
            }
            dbl(out, "t")
        }
        b'v' => dbl(out, "v"),
        b'w' => {
            if nx == b'r' && i == 0 {
                return 1;
            }
            if nx == b'h' {
                out.push(P::C("w"));
                return 2;
            }
            out.push(P::C("w"));
            1
        }
        b'x' => {
            if i == 0 {
                out.push(P::C("z"));
            } else if prev == b'e' && i == 1 && isv(nx) {
                out.push(P::C("\u{0261}"));
                out.push(P::C("z"));
            } else {
                out.push(P::C("k"));
                out.push(P::C("s"));
            }
            1
        }
        b'y' => {
            out.push(P::C("j"));
            1
        }
        b'z' => dbl(out, "z"),
        _ => 1,
    }
}

/// The pieces of a body (the word without its silent e or its suffix).
fn build(w: &[u8], f: Flags) -> Vec<P> {
    let n = w.len();
    let mut out: Vec<P> = Vec::new();
    let vowels = w.iter().filter(|&&b| isv(b) || b == b'y').count();
    let only_vowel = vowels <= 1;
    let mut i = 0;
    while i < n {
        let c = w[i];
        let nx = at(w, i + 1);
        let is_vowel = isv(c) || (c == b'y' && !(i == 0 && isv(nx)));
        let adv = if is_vowel {
            let (p, k) = vowel(w, i, f, only_vowel);
            out.push(p);
            k
        } else {
            cons(w, i, f, &mut out)
        };
        i += if adv == 0 { 1 } else { adv };
    }
    out
}

// ---------------------------------------------------------------------------------------------
// suffixes, stress, flap

const SUFFIXES: [&str; 18] = ["cious", "tious", "tion", "sion", "cian", "tian", "cial", "tial", "ture", "ical", "ness", "ment", "less", "ful", "ous", "ity", "ic", "ly"];

fn suffix_pieces(name: &str, body_ends_vowel: bool) -> (Vec<P>, bool) {
    match name {
        "cious" | "tious" => (vec![P::C("\u{0283}"), P::N("\u{0259}s")], true),
        "tion" | "cian" | "tian" => (vec![P::C("\u{0283}"), P::N("\u{1D4A}n")], true),
        "sion" => (vec![P::C(if body_ends_vowel { "\u{0292}" } else { "\u{0283}" }), P::N("\u{1D4A}n")], true),
        "cial" | "tial" => (vec![P::C("\u{0283}"), P::N("\u{1D4A}l")], true),
        "ture" => (vec![P::C("\u{02A7}"), P::N("\u{0259}\u{0279}")], true),
        "ical" => (vec![P::N("\u{026A}"), P::C("k"), P::N("\u{1D4A}l")], true),
        "ness" => (vec![P::C("n"), P::N("\u{0259}s")], false),
        "ment" => (vec![P::C("m"), P::N("\u{0259}nt")], false),
        "less" => (vec![P::C("l"), P::N("\u{0259}s")], false),
        "ful" => (vec![P::C("f"), P::N("\u{1D4A}l")], false),
        "ous" => (vec![P::N("\u{0259}s")], false),
        "ity" => (vec![P::N("\u{026A}"), P::C("T"), P::N("i")], true),
        "ic" => (vec![P::N("\u{026A}"), P::C("k")], true),
        "ly" => (vec![P::C("l"), P::N("i")], false),
        _ => (Vec::new(), false),
    }
}

/// The pieces of one word (no inflection) and whether a suffix attracts the stress.
fn word_pieces(w: &[u8]) -> (Vec<P>, bool, bool) {
    let n = w.len();
    // 1. a suffix with a sound of its own
    for s in SUFFIXES.iter() {
        if n > s.len() + 1 && ends(w, s) {
            let mut body: Vec<u8> = w[..n - s.len()].to_vec();
            if !has_vowel_letter(&body) {
                continue;
            }
            let ends_vowel = isv(*body.last().unwrap_or(&0));
            if *s == "sion" && body.last() == Some(&b's') {
                body.pop();
                if !has_vowel_letter(&body) {
                    continue;
                }
            }
            let (suf, attract) = suffix_pieces(s, ends_vowel);
            let f = Flags { silent_e: false, long: false, long_end: attract && ends_vowel };
            let mut pieces = build(&body, f);
            pieces.extend(suf);
            return (pieces, attract, false);
        }
    }
    // 2. syllabic -le after a consonant
    if n >= 4 && ends(w, "le") && isc(w[n - 3]) && has_vowel_letter(&w[..n - 2]) {
        let mut body: Vec<u8> = w[..n - 2].to_vec();
        let bl = body.len();
        let open = bl >= 2 && isc(body[bl - 1]) && isv(body[bl - 2]) && !(bl >= 3 && body[bl - 1] == body[bl - 2]);
        if bl >= 3 && body[bl - 1] == b't' && body[bl - 2] == b's' {
            body.pop();
        }
        let f = Flags { silent_e: false, long: open, long_end: false };
        let mut pieces = build(&body, f);
        pieces.push(P::N("\u{1D4A}l"));
        return (pieces, false, false);
    }
    // 3. silent final e
    if n >= 3 && w[n - 1] == b'e' && isc(w[n - 2]) && has_vowel_letter(&w[..n - 1]) {
        let f = Flags { silent_e: true, long: true, long_end: false };
        return (build(&w[..n - 1], f), false, true);
    }
    (build(w, Flags::default()), false, false)
}

fn prefix_rule(w: &[u8]) -> bool {
    (starts(w, 0, "be") || starts(w, 0, "de") || starts(w, 0, "re")) && isc(at(w, 2))
}

fn prefix_like(w: &[u8]) -> bool {
    ["con", "com", "de", "re", "be", "in", "ex", "pro", "pre"].iter().any(|p| starts(w, 0, p))
}

/// The index (among the pieces) of the stressed vowel and of the secondary one.
fn place_stress(pieces: &[P], attract: bool, silent_e: bool, w: &[u8]) -> (Option<usize>, Option<usize>) {
    let vs: Vec<usize> = pieces.iter().enumerate().filter(|(_, p)| matches!(p, P::V(_, _))).map(|(k, _)| k).collect();
    let nv = vs.len();
    if nv == 0 {
        return (None, None);
    }
    if attract {
        let sec = if nv >= 3 && vs[0] != vs[nv - 1] { Some(vs[0]) } else { None };
        return (Some(vs[nv - 1]), sec);
    }
    if nv == 1 {
        return (Some(vs[0]), None);
    }
    if nv == 2 {
        if prefix_rule(w) || (silent_e && prefix_like(w)) {
            return (Some(vs[1]), None);
        }
        return (Some(vs[0]), None);
    }
    if nv == 3 {
        if prefix_rule(w) {
            return (Some(vs[1]), None);
        }
        return (Some(vs[0]), None);
    }
    let p = vs[nv - 3];
    let sec = if p != vs[0] { Some(vs[0]) } else { None };
    (Some(p), sec)
}

fn last_char(p: &P) -> Option<char> {
    match p {
        P::C(s) | P::N(s) => s.chars().last(),
        P::V(_, _) => None,
    }
}

fn flap(pieces: &mut [P], primary: Option<usize>, secondary: Option<usize>) {
    if super::plant(4102) {
        return;
    }
    let n = pieces.len();
    for k in 1..n.saturating_sub(1) {
        let is_t = matches!(pieces[k], P::C("t"));
        if !is_t {
            continue;
        }
        let prev_stressed = matches!(pieces[k - 1], P::V(_, _)) && (Some(k - 1) == primary || Some(k - 1) == secondary);
        let next_unstressed = match pieces[k + 1] {
            P::V(_, _) => Some(k + 1) != primary && Some(k + 1) != secondary,
            P::N(s) => s == "\u{1D4A}l" || s == "i",
            _ => false,
        };
        let before_n = k + 2 < n && matches!(pieces[k + 2], P::C("n"));
        if prev_stressed && next_unstressed && !before_n {
            pieces[k] = P::C("T");
        }
    }
}

fn render(pieces: &[P], primary: Option<usize>, secondary: Option<usize>) -> String {
    let mut s = String::new();
    for (k, p) in pieces.iter().enumerate() {
        match p {
            P::C(x) | P::N(x) => s.push_str(x),
            P::V(f, u) => {
                let mark = if Some(k) == primary {
                    Some(ph_en::STRESS)
                } else if Some(k) == secondary {
                    Some(ph_en::SECONDARY)
                } else {
                    None
                };
                match mark {
                    // the yod stays before the mark, as in the dictionary ("pjˈʊɹ")
                    Some(m) if f.starts_with('j') && f.chars().count() > 1 => {
                        s.push('j');
                        s.push_str(m);
                        s.push_str(&f[1..]);
                    }
                    Some(m) => {
                        s.push_str(m);
                        s.push_str(f);
                    }
                    None => s.push_str(u),
                }
            }
        }
    }
    s
}

// ---------------------------------------------------------------------------------------------
// inflections of the unknown word

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Infl {
    None,
    Plural,
    Past,
    Ing,
}

/// Restores the silent e of a one-syllable consonant-vowel-consonant base ("bak" -> "bake") or
/// removes a doubled final consonant ("stopp" -> "stop").
fn fix_base(base: &[u8]) -> Vec<u8> {
    let mut b = base.to_vec();
    let n = b.len();
    if n >= 3 && b[n - 1] == b[n - 2] && matches!(b[n - 1], b'b' | b'd' | b'g' | b'm' | b'n' | b'p' | b'r' | b't') {
        b.pop();
        return b;
    }
    let groups = {
        let mut g = 0;
        let mut inside = false;
        for &x in b.iter() {
            let v = isv(x) || x == b'y';
            if v && !inside {
                g += 1;
            }
            inside = v;
        }
        g
    };
    if groups == 1 && n >= 3 && isc(b[n - 1]) && !matches!(b[n - 1], b'w' | b'x') && isv(b[n - 2]) && isc(b[n - 3]) {
        b.push(b'e');
    }
    b
}

fn strip_inflection(w: &[u8]) -> (Vec<u8>, Infl) {
    let n = w.len();
    if n >= 5 && ends(w, "ing") && has_vowel_letter(&w[..n - 3]) {
        return (fix_base(&w[..n - 3]), Infl::Ing);
    }
    if n >= 4 && ends(w, "ed") && !ends(w, "eed") && has_vowel_letter(&w[..n - 2]) {
        if ends(w, "ied") && n >= 5 {
            let mut b = w[..n - 3].to_vec();
            b.push(b'y');
            return (b, Infl::Past);
        }
        return (fix_base(&w[..n - 2]), Infl::Past);
    }
    if n >= 4 && w[n - 1] == b's' && !ends(w, "ss") && !ends(w, "us") && !ends(w, "is") && !ends(w, "ous") {
        if ends(w, "ies") && n >= 5 {
            let mut b = w[..n - 3].to_vec();
            b.push(b'y');
            return (b, Infl::Plural);
        }
        if ends(w, "es") && n >= 5 && (matches!(w[n - 3], b's' | b'x' | b'z') || ends(w, "ches") || ends(w, "shes")) {
            return (w[..n - 2].to_vec(), Infl::Plural);
        }
        return (w[..n - 1].to_vec(), Infl::Plural);
    }
    (w.to_vec(), Infl::None)
}

/// The model symbols the rules give for a word (never empty for a word with a letter).
pub fn letter_to_sound(word: &str) -> String {
    let mut w: Vec<u8> = fold(word).bytes().filter(|b| b.is_ascii_lowercase()).collect();
    if w.len() > 64 {
        w.truncate(64);
    }
    if w.is_empty() {
        return String::new();
    }
    if w.len() == 1 || !has_vowel_letter(&w) || (w.len() >= 3 && !w.iter().any(|&b| isv(b))) {
        return spell(&String::from_utf8_lossy(&w));
    }
    let (base, infl) = strip_inflection(&w);
    let base = if base.is_empty() || !has_vowel_letter(&base) { w.clone() } else { base };
    let infl = if base == w { Infl::None } else { infl };
    let (mut pieces, attract, silent_e) = word_pieces(&base);
    let (primary, secondary) = place_stress(&pieces, attract, silent_e, &base);
    flap(&mut pieces, primary, secondary);
    match infl {
        Infl::None => {}
        Infl::Ing => pieces.push(P::N("\u{026A}\u{014B}")),
        Infl::Plural => {
            let last = pieces.last().and_then(last_char);
            let sib = matches!(last, Some('s') | Some('z') | Some('\u{0283}') | Some('\u{0292}') | Some('\u{02A7}') | Some('\u{02A4}'));
            let vless = matches!(last, Some('p') | Some('t') | Some('k') | Some('f') | Some('\u{03B8}'));
            if sib && !super::plant(4101) {
                pieces.push(P::N("\u{1D7B}"));
                pieces.push(P::C("z"));
            } else if vless && !super::plant(4101) {
                pieces.push(P::C("s"));
            } else {
                pieces.push(P::C("z"));
            }
        }
        Infl::Past => {
            let last = pieces.last().and_then(last_char);
            if matches!(last, Some('t') | Some('d')) {
                pieces.push(P::N("\u{1D7B}"));
                pieces.push(P::C("d"));
            } else if matches!(last, Some('p') | Some('k') | Some('f') | Some('s') | Some('\u{0283}') | Some('\u{02A7}') | Some('\u{03B8}')) {
                pieces.push(P::C("t"));
            } else {
                pieces.push(P::C("d"));
            }
        }
    }
    let s = render(&pieces, primary, secondary);
    if s.is_empty() {
        return spell(&String::from_utf8_lossy(&w));
    }
    s
}
