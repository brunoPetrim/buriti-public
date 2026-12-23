//! Tests of the Korean front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of standard Korean pronunciation
//! and of the rules documented in `ko_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model)
//! was used or run, and these tests were written WITHOUT being run (the project compiles once per
//! round). A native speaker must read the tables in `ko_cases.rs` and the sentences below; a failure may
//! be a wrong expectation as well as a wrong rule, so read the word before fixing the code.
//!
//! PLANTS (`BURITI_PLANT_A41_KO=<n>`, read once per process): a rule is broken on purpose and at least one
//! test below must fail.
//!   1 final ㅅ is not neutralised (옷)         -> group codas              2 no liaison of single finals   -> liaison
//!   3 a double final moves wrongly (닭이)      -> liaison                  4 ㄼ -> ㅂ (넓다)               -> double_finals
//!   5 no nasalisation of ㄱ (국물)             -> nasalisation             6 no ㄴㄹ -> ㄹㄹ (신라)        -> lateralisation
//!   7 no tensification (학교)                  -> tensification            8 ㅎ does not aspirate (좋고)   -> aspiration
//!   9 no palatalisation (같이)                 -> palatalisation           10 no voicing (아기)            -> voicing
//!  11 ㅓ is o                                  -> vowels                   12 ㅢ after a consonant stays   -> vowels_in_words
//!  13 ㅈ + y-vowel keeps the glide (가져)      -> vowels_in_words          14 no n-insertion (십육)        -> n_insertion
//!  15 no stress mark                           -> every table with a stress mark

use super::ko::{g2p, g2p_text, normalize, try_normalize};
use super::ko_cases::GROUPS;
use super::ko_lex::{lex_entries, lex_errors, lex_len};
use super::ko_norm;
use super::ko_numbers as num;
use super::ko_rules::{
    apply_rules, ascii_name_ko, ascii_string_ko, aspirate, cn, decompose, from_ascii_ko, lateralise, letter_name, liaison, n_insertion, nasalise, neutral_of, neutralise, palatalise_pair,
    parse_syllables, rule_phones, simplify, tensify, vw, word_phones, Syl, KO_ASCII, NONE,
};
use super::ko_symbols::{to_model_symbols_ko, word_symbols_ko};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

/// The symbols of the vocabulary of the models (vocab-symbols.txt of the task), embedded.
const VOCAB: &str = concat!(
    ";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{0303}\u{02a3}\u{02a5}\u{02a6}\u{02a8}\u{1d5d}\u{ab67}",
    "AIOQSTWY\u{1d4a}abcdefhijklmnopqrstuvwxyz",
    "\u{0251}\u{0250}\u{0252}\u{00e6}\u{03b2}\u{0254}\u{0255}\u{00e7}\u{0256}\u{00f0}\u{02a4}\u{0259}\u{025a}\u{025b}\u{025c}\u{025f}\u{0261}\u{0265}\u{0268}\u{026a}\u{029d}\u{026f}\u{0270}",
    "\u{014b}\u{0273}\u{0272}\u{0274}\u{00f8}\u{0278}\u{03b8}\u{0153}\u{0279}\u{027e}\u{027b}\u{0281}\u{027d}\u{0282}\u{0283}\u{0288}\u{02a7}\u{028a}\u{028b}\u{028c}\u{0263}\u{0264}\u{03c7}",
    "\u{028e}\u{0292}\u{0294}\u{02c8}\u{02cc}\u{02d0}\u{02b0}\u{02b2}\u{2193}\u{2192}\u{2197}\u{2198}\u{1d7b}\u{0295}\u{0127}\u{02e4}\u{0291}\u{028f}\u{0289}"
);

/// Decode the notation of the expected symbols into the symbols of the models.
fn d(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '\'' => '\u{02C8}',
            'g' => '\u{0261}',
            'V' => '\u{028C}',
            'M' => '\u{026F}',
            'N' => '\u{014B}',
            'S' => '\u{0255}',
            'r' => '\u{027E}',
            'c' => '\u{02A8}',
            'z' => '\u{02A5}',
            ':' => '\u{02D0}',
            'H' => '\u{02B0}',
            other => other,
        })
        .collect()
}

fn phones_of(word: &str) -> String {
    ascii_string_ko(&rule_phones(word))
}

fn sym(word: &str) -> String {
    word_symbols_ko(&word_phones(word))
}

fn norm(s: &str) -> String {
    normalize(s)
}

fn run_cases(name: &str, cases: &[(&str, &str)]) {
    let mut fails: Vec<String> = Vec::new();
    for (w, want) in cases {
        let got = phones_of(w);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", w, got, want));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), cases.len(), fails.join("\n"));
}

fn check_group(name: &str) {
    let g = GROUPS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name));
    run_cases(name, g.1);
}

fn all_in_vocab(s: &str) -> bool {
    s.chars().all(|c| VOCAB.contains(c))
}

fn syl(c: char) -> Syl {
    decompose(c).expect("a Hangul syllable")
}

/// The syllables of a word after the first `k` rule steps (0 = just parsed).
fn after(word: &str, k: usize) -> Vec<Syl> {
    let mut sy = parse_syllables(word);
    let steps: [fn(&mut [Syl]); 8] = [n_insertion, neutralise, liaison, simplify, nasalise, lateralise, tensify, aspirate];
    for st in steps.iter().take(k) {
        st(&mut sy);
    }
    sy
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_ko_there_are_at_least_150_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn a41_ko_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 35, "{} entries", lex_len());
    for (w, ph) in lex_entries() {
        let stresses = ph.iter().filter(|p| **p == super::ko_rules::ph_ko::STRESS).count();
        assert!(stresses <= 1, "{} has {} stress marks", w, stresses);
        assert!(ph.len() <= 20, "{} is suspiciously long", w);
        assert!(all_in_vocab(&ph.concat()), "{} has a symbol outside the vocabulary", w);
    }
}

macro_rules! group_test {
    ($name:ident, $g:expr) => {
        #[test]
        fn $name() {
            check_group($g);
        }
    };
}

group_test!(a41_ko_group_initials, "initials");
group_test!(a41_ko_group_vowels, "vowels");
group_test!(a41_ko_group_codas, "codas");
group_test!(a41_ko_group_liaison, "liaison");
group_test!(a41_ko_group_neutralisation, "neutralisation_before_consonants");
group_test!(a41_ko_group_double_finals, "double_finals");
group_test!(a41_ko_group_nasalisation, "nasalisation");
group_test!(a41_ko_group_lateralisation, "lateralisation");
group_test!(a41_ko_group_tensification, "tensification");
group_test!(a41_ko_group_aspiration, "aspiration");
group_test!(a41_ko_group_palatalisation, "palatalisation");
group_test!(a41_ko_group_voicing, "voicing");
group_test!(a41_ko_group_vowels_in_words, "vowels_in_words");
group_test!(a41_ko_group_n_insertion, "n_insertion");

#[test]
fn a41_ko_every_group_is_tested() {
    // a new group in the table without a test above would never run
    assert_eq!(GROUPS.len(), 14);
}

#[test]
fn a41_ko_lexicon_words() {
    let p = |w: &str| ascii_string_ko(&word_phones(w));
    assert_eq!(p("의"), "e");
    assert_eq!(p("발달"), "' p a l t: a l");
    assert_eq!(p("닭고기"), "' t a k k: o g i");
    assert_eq!(p("맛있다"), "' m a S i t t: a");
    // the lexicon wins over the rules (the rules read 닭고기 as 달꼬기)
    assert_ne!(phones_of("닭고기"), p("닭고기"));
    // a word that is not in the lexicon goes to the rules
    assert_eq!(p("가"), "k a");
}

// ------------------------------------------------------------------------------------ decomposition

#[test]
fn a41_ko_decompose_known_syllables() {
    assert_eq!(syl('가'), Syl { on: cn::G, nu: vw::A, co: [NONE, NONE] });
    assert_eq!(syl('한'), Syl { on: cn::H, nu: vw::A, co: [cn::N, NONE] });
    assert_eq!(syl('힣'), Syl { on: cn::H, nu: vw::I, co: [cn::H, NONE] });
    assert_eq!(syl('닭'), Syl { on: cn::D, nu: vw::A, co: [cn::R, cn::G] });
    assert_eq!(syl('값'), Syl { on: cn::G, nu: vw::A, co: [cn::B, cn::S] });
    assert_eq!(syl('많'), Syl { on: cn::M, nu: vw::A, co: [cn::N, cn::H] });
    assert_eq!(syl('읊'), Syl { on: cn::NG, nu: vw::EU, co: [cn::R, cn::P] });
    assert_eq!(syl('뷁'), Syl { on: cn::B, nu: vw::WE, co: [cn::R, cn::G] });
}

#[test]
fn a41_ko_decompose_rejects_what_is_not_a_syllable() {
    for c in ['a', '1', 'ㄱ', 'ㅏ', '\u{1100}', '\u{ABFF}', '\u{D7A4}', '\u{FFA1}', '漢', '😀', '\0'] {
        assert!(decompose(c).is_none(), "{:?}", c);
    }
}

#[test]
fn a41_ko_decompose_every_syllable_is_in_range_and_distinct() {
    let mut seen = std::collections::HashSet::new();
    for u in 0xAC00u32..=0xD7A3 {
        let c = char::from_u32(u).unwrap();
        let s = decompose(c).unwrap();
        assert!(s.on <= cn::H && s.nu <= vw::I, "{:?}", c);
        for &x in &s.co {
            assert!(x == NONE || x <= cn::H, "{:?}", c);
        }
        assert!(seen.insert((s.on, s.nu, s.co[0], s.co[1])), "{:?} decomposes like another syllable", c);
    }
    assert_eq!(seen.len(), 11172);
}

#[test]
fn a41_ko_parse_skips_everything_but_syllables() {
    assert_eq!(parse_syllables("a한b국1").len(), 2);
    assert!(parse_syllables("").is_empty());
    assert!(parse_syllables("ㅋㅋ😀").is_empty());
}

// ------------------------------------------------------------------------------------------ rule steps

#[test]
fn a41_ko_neutral_of_the_seven_sounds() {
    assert_eq!(neutral_of(cn::G), cn::G);
    assert_eq!(neutral_of(cn::GG), cn::G);
    assert_eq!(neutral_of(cn::K), cn::G);
    assert_eq!(neutral_of(cn::N), cn::N);
    for c in [cn::D, cn::S, cn::SS, cn::J, cn::CH, cn::T, cn::H] {
        assert_eq!(neutral_of(c), cn::D, "{}", c);
    }
    assert_eq!(neutral_of(cn::R), cn::R);
    assert_eq!(neutral_of(cn::M), cn::M);
    assert_eq!(neutral_of(cn::B), cn::B);
    assert_eq!(neutral_of(cn::P), cn::B);
    assert_eq!(neutral_of(cn::NG), cn::NG);
}

#[test]
fn a41_ko_palatalise_pair() {
    assert_eq!(palatalise_pair(cn::D, vw::I), cn::J);
    assert_eq!(palatalise_pair(cn::T, vw::I), cn::CH);
    assert_eq!(palatalise_pair(cn::D, vw::A), cn::D);
    assert_eq!(palatalise_pair(cn::T, vw::YA), cn::T);
    assert_eq!(palatalise_pair(cn::G, vw::I), cn::G);
    assert_eq!(palatalise_pair(cn::S, vw::I), cn::S);
}

#[test]
fn a41_ko_n_insertion_only_for_yu_after_a_closed_syllable() {
    let sy = after("십육", 1);
    assert_eq!(sy[1].on, cn::N);
    let sy = after("가육", 1);
    assert_eq!(sy[1].on, cn::NG);
    let sy = after("육", 1);
    assert_eq!(sy[0].on, cn::NG);
    let sy = after("십이", 1);
    assert_eq!(sy[1].on, cn::NG);
}

#[test]
fn a41_ko_neutralise_leaves_a_final_before_a_vowel() {
    let sy = after("옷도", 2);
    assert_eq!(sy[0].co[0], cn::D);
    let sy = after("옷이", 2);
    assert_eq!(sy[0].co[0], cn::S);
    let sy = after("꽃", 2);
    assert_eq!(sy[0].co[0], cn::D);
    let sy = after("강", 2);
    assert_eq!(sy[0].co[0], cn::NG);
    // ㅎ and the doubles are left for later
    let sy = after("좋다", 2);
    assert_eq!(sy[0].co[0], cn::H);
    let sy = after("닭", 2);
    assert_eq!(sy[0].co, [cn::R, cn::G]);
}

#[test]
fn a41_ko_liaison_moves_the_final_consonant() {
    let sy = after("한국어", 3);
    assert_eq!(sy[1].co[0], NONE);
    assert_eq!(sy[2].on, cn::G);
    let sy = after("닭이", 3);
    assert_eq!(sy[0].co, [cn::R, NONE]);
    assert_eq!(sy[1].on, cn::G);
    let sy = after("값이", 3);
    assert_eq!(sy[0].co, [cn::B, NONE]);
    assert_eq!(sy[1].on, cn::SS);
    let sy = after("좋아", 3);
    assert_eq!(sy[0].co, [NONE, NONE]);
    assert_eq!(sy[1].on, cn::NG);
    let sy = after("많아", 3);
    assert_eq!(sy[0].co, [NONE, NONE]);
    assert_eq!(sy[1].on, cn::N);
    // ㅇ never moves
    let sy = after("강아지", 3);
    assert_eq!(sy[0].co[0], cn::NG);
    assert_eq!(sy[1].on, cn::NG);
}

#[test]
fn a41_ko_simplify_double_finals() {
    assert_eq!(after("닭", 4)[0].co, [cn::G, NONE]);
    assert_eq!(after("삶", 4)[0].co, [cn::M, NONE]);
    assert_eq!(after("넓", 4)[0].co, [cn::R, NONE]);
    assert_eq!(after("읊", 4)[0].co, [cn::B, NONE]);
    assert_eq!(after("없", 4)[0].co, [cn::B, NONE]);
    assert_eq!(after("앉", 4)[0].co, [cn::N, NONE]);
    assert_eq!(after("넋", 4)[0].co, [cn::G, NONE]);
    // ㄺ before ㄱ is ㄹ and the ㄱ is tense; ㄶ is kept for the aspiration step
    let sy = after("읽고", 4);
    assert_eq!(sy[0].co, [cn::R, NONE]);
    assert_eq!(sy[1].on, cn::GG);
    assert_eq!(after("많", 4)[0].co, [cn::N, cn::H]);
    // the onset after a simplified double is tense
    assert_eq!(after("앉다", 4)[1].on, cn::DD);
    // before ㅎ the dropped consonant aspirates it
    let sy = after("앉히다", 4);
    assert_eq!(sy[0].co, [cn::N, NONE]);
    assert_eq!(sy[1].on, cn::CH);
}

#[test]
fn a41_ko_nasalise() {
    assert_eq!(after("국물", 5)[0].co[0], cn::NG);
    assert_eq!(after("받는", 5)[0].co[0], cn::N);
    assert_eq!(after("밥물", 5)[0].co[0], cn::M);
    // an onset ㄹ after ㄱ becomes ㄴ, and then the ㄱ is ㅇ
    let sy = after("독립", 5);
    assert_eq!(sy[1].on, cn::N);
    assert_eq!(sy[0].co[0], cn::NG);
    // ... but not after ㄴ and ㄹ
    assert_eq!(after("신라", 5)[1].on, cn::R);
    assert_eq!(after("설라", 5)[1].on, cn::R);
    // a stop that is not before a nasal stays
    assert_eq!(after("국수", 5)[0].co[0], cn::G);
}

#[test]
fn a41_ko_lateralise() {
    let sy = after("신라", 6);
    assert_eq!(sy[0].co[0], cn::R);
    let sy = after("칼날", 6);
    assert_eq!(sy[1].on, cn::R);
    let sy = after("안녕", 6);
    assert_eq!(sy[0].co[0], cn::N);
    assert_eq!(sy[1].on, cn::N);
}

#[test]
fn a41_ko_tensify() {
    assert_eq!(after("학교", 7)[1].on, cn::GG);
    assert_eq!(after("옷도", 7)[1].on, cn::DD);
    assert_eq!(after("입사", 7)[1].on, cn::SS);
    assert_eq!(after("잡지", 7)[1].on, cn::JJ);
    assert_eq!(after("입밥", 7)[1].on, cn::BB);
    // not after a nasal, a lateral or a vowel
    assert_eq!(after("안다", 7)[1].on, cn::D);
    assert_eq!(after("알다", 7)[1].on, cn::D);
    assert_eq!(after("가다", 7)[1].on, cn::D);
    // not for an onset that is not a lax stop
    assert_eq!(after("학타", 7)[1].on, cn::T);
}

#[test]
fn a41_ko_aspirate() {
    let sy = after("좋다", 8);
    assert_eq!(sy[0].co, [NONE, NONE]);
    assert_eq!(sy[1].on, cn::T);
    let sy = after("먹히다", 8);
    assert_eq!(sy[0].co[0], NONE);
    assert_eq!(sy[1].on, cn::K);
    // the palatalisation of 티 is 치
    let sy = after("닫히다", 8);
    assert_eq!(sy[1].on, cn::CH);
    // a final ㅎ with nothing to aspirate is ㄷ
    let sy = after("낳", 8);
    assert_eq!(sy[0].co[0], cn::D);
    // ㅎ + ㅅ is tense ㅆ
    let sy = after("닿소", 8);
    assert_eq!(sy[1].on, cn::SS);
}

#[test]
fn a41_ko_apply_rules_finishes_every_final() {
    for w in ["닭", "많", "앓", "좋", "읽", "값", "꽃", "밖", "앞", "있"] {
        let mut sy = parse_syllables(w);
        apply_rules(&mut sy);
        for s in &sy {
            assert_eq!(s.co[1], NONE, "{}", w);
            assert!(s.co[0] == NONE || matches!(s.co[0], cn::G | cn::N | cn::D | cn::R | cn::M | cn::B | cn::NG), "{}", w);
        }
    }
}

// ------------------------------------------------------------------------------------- the ASCII table

#[test]
fn a41_ko_ascii_table_is_consistent() {
    for (n, p) in KO_ASCII {
        assert_eq!(from_ascii_ko(n), Some(*p), "{}", n);
        assert_eq!(ascii_name_ko(*p), *n);
        assert!(all_in_vocab(p), "{} is outside the vocabulary", n);
    }
    // names are unique and so are the phones
    for (i, a) in KO_ASCII.iter().enumerate() {
        for b in &KO_ASCII[i + 1..] {
            assert_ne!(a.0, b.0);
            assert_ne!(a.1, b.1);
        }
    }
    assert_eq!(from_ascii_ko("zz"), None);
    assert_eq!(ascii_name_ko("x"), "?");
}

// ------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_ko_sino_numbers() {
    let cases = [
        ("0", "영"),
        ("1", "일"),
        ("10", "십"),
        ("11", "십일"),
        ("20", "이십"),
        ("100", "백"),
        ("101", "백일"),
        ("1000", "천"),
        ("1234", "천이백삼십사"),
        ("2026", "이천이십육"),
        ("10000", "만"),
        ("10001", "만 일"),
        ("11000", "만 천"),
        ("100000", "십만"),
        ("123456", "십이만 삼천사백오십육"),
        ("100000000", "일억"),
        ("123456789", "일억 이천삼백사십오만 육천칠백팔십구"),
        ("1000000000000", "일조"),
        ("1000000000000000", "천조"),
        ("10000000000000000", "일경"),
        ("0007", "칠"),
    ];
    for (i, w) in cases {
        assert_eq!(num::sino(i), w, "{}", i);
    }
    assert_eq!(num::sino_u64(42), "사십이");
}

#[test]
fn a41_ko_sino_above_24_digits_is_digit_by_digit() {
    let s = num::sino(&"1".repeat(25));
    assert_eq!(s.split(' ').count(), 25);
    assert!(s.split(' ').all(|w| w == "일"));
    let z = num::sino(&format!("1{}", "0".repeat(24)));
    assert!(z.contains("영"));
}

#[test]
fn a41_ko_native_numbers() {
    assert_eq!(num::native(1, false).as_deref(), Some("하나"));
    assert_eq!(num::native(2, false).as_deref(), Some("둘"));
    assert_eq!(num::native(10, false).as_deref(), Some("열"));
    assert_eq!(num::native(11, false).as_deref(), Some("열하나"));
    assert_eq!(num::native(20, false).as_deref(), Some("스물"));
    assert_eq!(num::native(1, true).as_deref(), Some("한"));
    assert_eq!(num::native(2, true).as_deref(), Some("두"));
    assert_eq!(num::native(3, true).as_deref(), Some("세"));
    assert_eq!(num::native(4, true).as_deref(), Some("네"));
    assert_eq!(num::native(20, true).as_deref(), Some("스무"));
    assert_eq!(num::native(21, true).as_deref(), Some("스물한"));
    assert_eq!(num::native(32, true).as_deref(), Some("서른두"));
    assert_eq!(num::native(99, true).as_deref(), Some("아흔아홉"));
    assert_eq!(num::native(0, true), None);
    assert_eq!(num::native(100, true), None);
}

#[test]
fn a41_ko_counted_ordinal_hour_month() {
    assert_eq!(num::counted("3", true), "세");
    assert_eq!(num::counted("100", true), "백");
    assert_eq!(num::counted("0", true), "영");
    assert_eq!(num::counted("007", true), "일곱");
    assert_eq!(num::ordinal("1"), "첫");
    assert_eq!(num::ordinal("2"), "두");
    assert_eq!(num::ordinal("100"), "백");
    assert_eq!(num::hour_word(0), "영");
    assert_eq!(num::hour_word(12), "열두");
    assert_eq!(num::hour_word(24), "스물네");
    assert_eq!(num::month_words(6), ("유월".to_string(), true));
    assert_eq!(num::month_words(10), ("시월".to_string(), true));
    assert_eq!(num::month_words(12), ("십이".to_string(), false));
    assert_eq!(num::digit_words("0123", "공"), "공 일 이 삼");
}

// ---------------------------------------------------------------------------------------- normaliser

#[test]
fn a41_ko_normalise_numbers_by_counter() {
    let cases = [
        ("2026년", "이천이십육 년"),
        ("3개", "세 개"),
        ("1개", "한 개"),
        ("2명", "두 명"),
        ("4명", "네 명"),
        ("20살", "스무 살"),
        ("21살", "스물한 살"),
        ("5마리", "다섯 마리"),
        ("100개", "백 개"),
        ("3개월", "삼 개월"),
        ("5달러", "오 달러"),
        ("3시간", "세 시간"),
        ("12시", "열두 시"),
        ("3시 30분", "세 시 삼십 분"),
        ("3 개", "세 개"),
        ("3번째", "세 번째"),
        ("1번째", "첫 번째"),
        ("1st", "첫 번째"),
        ("0", "영"),
        ("10000", "만"),
        ("123456789", "일억 이천삼백사십오만 육천칠백팔십구"),
        ("1000000000000", "일조"),
        ("1,234", "천이백삼십사"),
        ("1,234,567", "백이십삼만 사천오백육십칠"),
    ];
    for (i, w) in cases {
        assert_eq!(norm(i), w, "{}", i);
    }
}

#[test]
fn a41_ko_normalise_dates_and_times() {
    let cases = [
        ("12월 23일", "십이 월 이십삼 일"),
        ("6월", "유월"),
        ("10월 1일", "시월 일 일"),
        ("2026-12-23", "이천이십육 년 십이 월 이십삼 일"),
        ("2026.06.10", "이천이십육 년 유월 십 일"),
        ("23/12/2026", "이천이십육 년 십이 월 이십삼 일"),
        ("10:30", "열 시 삼십 분"),
        ("10:00", "열 시"),
        ("00:05", "영 시 오 분"),
        ("18:45:10", "열여덟 시 사십오 분 십 초"),
        ("10:30 pm", "오후 열 시 삼십 분"),
        ("10:30am", "오전 열 시 삼십 분"),
        ("9:05 p.m.", "오후 아홉 시 오 분"),
    ];
    for (i, w) in cases {
        assert_eq!(norm(i), w, "{}", i);
    }
}

#[test]
fn a41_ko_normalise_money_percent_decimals_signs() {
    let cases = [
        ("\u{20a9}1,000", "천 원"),
        ("1,000원", "천 원"),
        ("$5", "오 달러"),
        ("\u{20ac}10", "십 유로"),
        ("\u{a3}3", "삼 파운드"),
        ("\u{a5}100", "백 엔"),
        ("50%", "오십 퍼센트"),
        ("50 %", "오십 퍼센트"),
        ("3.14", "삼 점 일 사"),
        ("0.5", "영 점 오"),
        ("-5", "마이너스 오"),
        ("+5", "플러스 오"),
        ("10~20", "십 에서 이십"),
        ("10-20", "십 에서 이십"),
        ("10~20개", "열 에서 스무 개"),
    ];
    for (i, w) in cases {
        assert_eq!(norm(i), w, "{}", i);
    }
}

#[test]
fn a41_ko_normalise_digit_strings_by_digit() {
    assert_eq!(norm("010-1234-5678"), "공 일 공, 일 이 삼 사, 오 육 칠 팔");
    assert_eq!(norm("007"), "공 공 칠");
    let long = norm("1234567890123456");
    assert_eq!(long.split(' ').count(), 16);
    assert!(long.starts_with("일 이 삼"));
}

#[test]
fn a41_ko_normalise_units() {
    let cases = [
        ("3 kg", "삼 킬로그램"),
        ("5km", "오 킬로미터"),
        ("30°C", "섭씨 삼십 도"),
        ("100 cm", "백 센티미터"),
        ("2h", "두 시간"),
        ("3km/h", "삼 킬로미터 퍼 아워"),
        ("16 GB", "십육 기가바이트"),
    ];
    for (i, w) in cases {
        assert_eq!(norm(i), w, "{}", i);
    }
}

#[test]
fn a41_ko_normalise_latin_letters_and_symbols() {
    let cases = [
        ("ABC", "에이 비 씨"),
        ("AI", "에이 아이"),
        ("etc", "기타"),
        ("A&B", "에이 앤 비"),
        ("Dr", "닥터"),
        ("Z", "제트"),
        ("W", "더블유"),
        ("a#b", "에이 샵 비"),
        ("1+1=2", "일 플러스 일 이퀄 이"),
        ("a\u{40}b", "에이 골뱅이 비"),
    ];
    for (i, w) in cases {
        assert_eq!(norm(i), w, "{}", i);
    }
}

#[test]
fn a41_ko_normalise_urls_and_emails() {
    assert_eq!(norm("https://exemplo.invalid/a"), "링크");
    assert_eq!(norm("www.exemplo.invalid"), "링크");
    assert_eq!(norm("user\u{40}exemplo.invalid"), "이메일 주소");
    assert_eq!(norm("주소는 https://exemplo.invalid/a?b=1 입니다."), "주소는 링크 입니다.");
}

#[test]
fn a41_ko_normalise_jamo_and_widths() {
    assert_eq!(norm("ㄱ"), "기역");
    assert_eq!(norm("ㅋㅋ"), "키읔 키읔");
    assert_eq!(norm("ㅏ"), "아");
    assert_eq!(norm("\u{FFA1}"), "기역");
    assert_eq!(norm("\u{FFC2}"), "아");
    assert_eq!(norm("\u{1112}\u{1161}\u{11AB}"), "한");
    assert_eq!(norm("\u{1112}\u{1161}"), "하");
    assert_eq!(norm("\u{FF11}\u{FF12}"), "십이");
    assert_eq!(norm("\u{FF21}\u{FF22}"), "에이 비");
    assert_eq!(norm("\u{FFE6}\u{FF11}\u{FF10}\u{FF10}"), "백 원");
    assert_eq!(norm("caf\u{e9}"), "씨 에이 에프 이");
}

#[test]
fn a41_ko_normalise_punctuation() {
    assert_eq!(norm("안녕, 세계!"), "안녕, 세계!");
    assert_eq!(norm("뭐?"), "뭐?");
    assert_eq!(norm("안녕..."), "안녕.");
    assert_eq!(norm("안녕\n\n세계"), "안녕\n\n세계");
    assert_eq!(norm("안녕\n세계"), "안녕 세계");
    assert_eq!(norm("안녕 \u{2014} 세계"), "안녕 \u{2014} 세계");
    assert_eq!(norm("(안녕)"), "안녕,");
    assert_eq!(norm("\"안녕\" 이라고 했다"), "안녕 이라고 했다");
    assert_eq!(norm("안녕;세계"), "안녕, 세계");
    assert_eq!(norm("안녕。세계"), "안녕. 세계");
    // nothing readable
    assert_eq!(norm(""), "");
    assert_eq!(norm("   "), "");
    assert_eq!(norm("..."), "");
    assert_eq!(norm("😀"), "");
}

#[test]
fn a41_ko_normalise_is_idempotent() {
    let samples = [
        "2026년 12월 23일 10:30",
        "안녕, 세계! 3개 5명 20살",
        "010-1234-5678",
        "AI와 ABC",
        "₩1,000 $5 50% 3.14 -5",
        "https://exemplo.invalid/a user\u{40}exemplo.invalid",
        "10~20개",
        "ㅋㅋㅋ ㄱㄴㄷ",
        "첫째\n\n둘째 — 셋째",
        "(괄호) \"따옴표\"",
        "1st 2nd 3rd 4th",
        "3km/h 30°C 16GB",
        "\u{1112}\u{1161}\u{11AB}",
        "10:30 pm",
        "1000000000000000000000000000",
    ];
    for s in samples {
        let once = norm(s);
        let twice = norm(&once);
        assert_eq!(once, twice, "{}", s);
    }
}

#[test]
fn a41_ko_normalised_text_has_only_hangul_spaces_and_marks() {
    let samples = ["2026년 12월 23일 AI & ABC 3.5% ₩1,000 user\u{40}exemplo.invalid", "ㅋㅋ 😀 漢字 かな Привет"];
    for s in samples {
        for c in norm(s).chars() {
            assert!(ko_norm::is_letter(c) || c == ' ' || c == '\n' || ",.?!\u{2014}".contains(c), "{:?} in the output for {:?}", c, s);
        }
    }
}

#[test]
fn a41_ko_letter_names() {
    assert_eq!(letter_name('a'), Some("에이"));
    assert_eq!(letter_name('Z'), Some("제트"));
    assert_eq!(letter_name('w'), Some("더블유"));
    assert_eq!(letter_name('가'), None);
    assert_eq!(letter_name('1'), None);
    let mut n = 0;
    for c in 'a'..='z' {
        assert!(letter_name(c).is_some(), "{}", c);
        n += 1;
    }
    assert_eq!(n, 26);
}

// -------------------------------------------------------------------------------------------- symbols

#[test]
fn a41_ko_symbols_of_words() {
    assert_eq!(sym("한국어"), d("h'angugV"));
    assert_eq!(sym("안녕"), d("'annjVN"));
    assert_eq!(sym("학교"), d("h'akk:jo"));
    assert_eq!(sym("뭐"), d("mwV"));
    assert_eq!(sym("가져"), d("k'azV"));
    assert_eq!(sym("신라"), d("S'illa"));
    assert_eq!(sym("좋다"), d("c'otHa"));
    assert_eq!(sym("의사"), d("'Misa"));
    assert_eq!(sym("쉬워요"), d("Sw'iwVjo"));
    assert_eq!(sym("사랑"), d("s'araN"));
}

#[test]
fn a41_ko_symbols_stress_mark_stands_before_the_vowel() {
    for w in ["한국어", "안녕", "학교", "가져", "신라", "의사", "예쁘다", "회사", "쉬워요"] {
        let s = sym(w);
        let marks = s.chars().filter(|c| *c == '\u{02C8}').count();
        assert_eq!(marks, 1, "{} -> {}", w, s);
        // the mark is followed by a vowel symbol, never by a consonant or a glide
        let next = s.chars().skip_while(|c| *c != '\u{02C8}').nth(1).unwrap();
        assert!("aeiou\u{026F}\u{028C}".contains(next), "{} -> {}", w, s);
    }
    // a one-syllable word has no mark
    for w in ["뭐", "밖", "좋", "의", "닭"] {
        assert!(!sym(w).contains('\u{02C8}'), "{}", w);
    }
}

#[test]
fn a41_ko_symbols_of_sentences() {
    let segs = g2p("안녕, 세계!");
    assert_eq!(to_model_symbols_ko(&segs), d("'annjVN, s'ege!"));
    let segs = g2p("뭐? 가!");
    assert_eq!(to_model_symbols_ko(&segs), d("mwV? ka!"));
}

#[test]
fn a41_ko_every_symbol_is_in_the_vocabulary() {
    let sentences = [
        "안녕하세요, 만나서 반갑습니다.",
        "2026년 12월 23일 오후 10:30에 3명이 모입니다.",
        "한국어는 아름다운 언어입니다!",
        "ABC AI & CPU 100% ₩5,000 $3.50",
        "닭이 울고 있어요? 값이 많아요. 읽히다 닫히다 놓지 않다",
        "https://exemplo.invalid/a user\u{40}exemplo.invalid",
        "ㅋㅋㅋ 😀 漢字 ㅏ",
    ];
    for s in sentences {
        let out = to_model_symbols_ko(&g2p(s));
        assert!(!out.is_empty(), "{}", s);
        assert!(all_in_vocab(&out), "{} -> {}", s, out);
    }
}

#[test]
fn a41_ko_every_syllable_alone_and_in_pairs_stays_in_the_vocabulary() {
    for u in (0xAC00u32..=0xD7A3).step_by(7) {
        let c = char::from_u32(u).unwrap().to_string();
        let ph = word_phones(&c);
        assert!(!ph.is_empty(), "{}", c);
        assert!(all_in_vocab(&word_symbols_ko(&ph)), "{}", c);
    }
    let sample: Vec<char> = "가나다라마바사아자차카타파하까떠뽀쏘쩌강낚닭값읽앉많앓없옷꽃밭뷁의위예와웨워".chars().collect();
    for a in &sample {
        for b in &sample {
            let w: String = [*a, *b].iter().collect();
            let ph = word_phones(&w);
            assert!(!ph.is_empty(), "{}", w);
            assert!(all_in_vocab(&word_symbols_ko(&ph)), "{}", w);
        }
    }
}

// ----------------------------------------------------------------------------------------- pauses

#[test]
fn a41_ko_pauses_from_punctuation() {
    let segs = g2p("안녕, 세계!");
    assert_eq!(segs.len(), 4);
    assert!(matches!(segs[0], Seg::Word { .. }));
    assert_eq!(segs[1], Seg::Pause(PauseKind::Comma));
    assert!(matches!(segs[2], Seg::Word { .. }));
    assert_eq!(segs[3], Seg::Pause(PauseKind::Exclamation));
    assert_eq!(g2p("뭐?").last(), Some(&Seg::Pause(PauseKind::Question)));
    assert_eq!(g2p("가나.").last(), Some(&Seg::Pause(PauseKind::Period)));
    assert!(g2p("가나\n\n다라").contains(&Seg::Pause(PauseKind::Paragraph)));
    assert!(g2p("가나 \u{2014} 다라").contains(&Seg::Pause(PauseKind::Dash)));
    // no pause before the first word, no repeated pause
    assert!(g2p("...가나").iter().all(|s| matches!(s, Seg::Word { .. })));
    assert_eq!(g2p("가나!!!").iter().filter(|s| matches!(s, Seg::Pause(_))).count(), 1);
    assert!(g2p("?!,.").is_empty());
}

#[test]
fn a41_ko_words_keep_their_text() {
    let segs = g2p("안녕 세계");
    match &segs[0] {
        Seg::Word { text, phones } => {
            assert_eq!(text, "안녕");
            assert_eq!(phones.first().copied(), Some(super::ko_rules::ph_ko::STRESS));
        }
        _ => panic!("a word was expected"),
    }
}

// --------------------------------------------------------------------------------------------- limits

#[test]
fn a41_ko_text_too_long_is_refused() {
    let big = "가".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&big), "");
    assert!(g2p(&big).is_empty());
    let ok = "가".repeat(MAX_TEXT_CHARS);
    assert!(try_normalize(&ok).is_ok());
}

#[test]
fn a41_ko_nasty_inputs_never_panic() {
    let long_digits = "9".repeat(5000);
    let nasty: Vec<String> = vec![
        String::new(),
        " ".to_string(),
        "\0\0\0".to_string(),
        "\n\n\n\n".to_string(),
        "ㄱ".to_string(),
        "ㅏㅏㅏㅏ".to_string(),
        "\u{1100}".to_string(),
        "\u{1100}\u{1161}\u{11C3}".to_string(),
        "\u{11A8}".to_string(),
        "\u{FFA0}\u{FFA1}\u{FFDC}\u{FFDD}".to_string(),
        "😀😀😀".to_string(),
        "👨\u{200d}👩\u{200d}👧".to_string(),
        "\u{0301}\u{0301}".to_string(),
        "...".to_string(),
        "?!?!".to_string(),
        "-".to_string(),
        "--".to_string(),
        "~".to_string(),
        "-5-".to_string(),
        "5-".to_string(),
        "1,".to_string(),
        "1,2".to_string(),
        "1,23".to_string(),
        "1,234,".to_string(),
        "1.".to_string(),
        "1.2.3.4.5".to_string(),
        "::::".to_string(),
        "10:".to_string(),
        "10:3".to_string(),
        "99:99".to_string(),
        "10:30:".to_string(),
        "10:30 a".to_string(),
        "10:30 a.m".to_string(),
        "2026-13-45".to_string(),
        "0000-00-00".to_string(),
        "1/1/1".to_string(),
        "-1-1-1-1-1".to_string(),
        "$".to_string(),
        "$$$5".to_string(),
        "%".to_string(),
        "°".to_string(),
        "5°".to_string(),
        "5°x".to_string(),
        "5 ".to_string(),
        "5 개".to_string(),
        "5개개개개개개".to_string(),
        "http://".to_string(),
        "\u{40}\u{40}\u{40}".to_string(),
        "a\u{40}".to_string(),
        "\u{40}a.b".to_string(),
        "a.m".to_string(),
        "p.m.".to_string(),
        "뷁뷁뷁".to_string(),
        "힣힣".to_string(),
        "漢字かなカナ".to_string(),
        "Привет мир".to_string(),
        "مرحبا".to_string(),
        long_digits.clone(),
        format!("{},{}", long_digits, long_digits),
        format!("{}-{}-{}", "1".repeat(3000), "2".repeat(3000), "3".repeat(3000)),
        "가".repeat(100_000),
        "a".repeat(100_000),
        "a.".repeat(50_000),
        "1-".repeat(50_000),
        "(".repeat(50_000),
        "\u{1100}\u{1161}".repeat(10_000),
    ];
    for s in &nasty {
        let n = normalize(s);
        let segs = g2p(s);
        let out = to_model_symbols_ko(&segs);
        assert!(all_in_vocab(&out), "symbols outside the vocabulary for an input of {} chars", s.chars().count());
        let _ = n;
    }
}

#[test]
fn a41_ko_huge_number_is_read_digit_by_digit() {
    let n = norm(&"7".repeat(5000));
    assert_eq!(n.split(' ').count(), 5000);
    assert!(n.starts_with("칠 칠 칠"));
}

#[test]
fn a41_ko_output_is_deterministic() {
    let s = "2026년 12월 23일 ABC 안녕, 세계! 10:30 3명";
    assert_eq!(to_model_symbols_ko(&g2p(s)), to_model_symbols_ko(&g2p(s)));
    assert_eq!(norm(s), norm(s));
}

// ------------------------------------------------------------------------------------- whole sentences

#[test]
fn a41_ko_whole_sentences() {
    // 안녕하세요, 감사합니다.
    assert_eq!(to_model_symbols_ko(&g2p("안녕하세요, 감사합니다.")), d("'annjVNhasejo, k'amsahamnida."));
    // numbers are read before the rules run: 이천이십육 년
    let ph = to_model_symbols_ko(&g2p("2026년"));
    assert!(ph.contains(' '));
    assert!(all_in_vocab(&ph));
    // 3개 -> 세 개: two words
    assert_eq!(to_model_symbols_ko(&g2p("3개")).split(' ').count(), 2);
}
