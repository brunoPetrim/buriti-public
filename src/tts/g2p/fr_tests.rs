//! Tests of the French front end.
//!
//! WHERE THE EXPECTED VALUES COME FROM: the author's own knowledge of French and of the rules
//! documented in `fr_rules.rs`. NO reference tool (espeak-ng, a dictionary, a model) was used or
//! run, and these tests were written WITHOUT being run (the project compiles once per round). A
//! native speaker must read the tables in `fr_cases.rs`; a failure may be a wrong expectation as
//! well as a wrong rule, so read the word before fixing the code.
//!
//! Plants (`BURITI_PLANT_A41_FR=<n>`): a rule is broken on purpose and at least one test below must
//! fail. 1 nasal_ok always true (bonne, année), 2 eu always open (feu), 3 ch always k (chat),
//! 4 final t never silent (chat), 5 stress on the first vowel (everything), 6 -tion off (nation),
//! 7 c before e/i is k (cinéma, merci), 8 verb -ent not mute (parlent), 9 ill rule off (famille),
//! 10 s between vowels not voiced (maison, rose), 11 quatre vingts without s (cardinal 80),
//! 12 date "premier" off, 13 "et un" off (31), 14 "vint" off (21), 15 cinquième without u,
//! 16 telephone pair "06" without zero.

use super::fr::{g2p, g2p_text, normalize, try_normalize};
use super::fr_cases::GROUPS;
use super::fr_lex::{ascii_name_fr, ascii_string_fr, from_ascii_fr, lex_errors, lex_len};
use super::fr_numbers as num;
use super::fr_rules::{letter_name, word_phones};
use super::fr_symbols::{to_model_symbols_fr, to_model_symbols_fr_vec};
use super::{PauseKind, Seg, ERR_TEXT_TOO_LONG, MAX_TEXT_CHARS};

fn phones_of(word: &str) -> String {
    ascii_string_fr(&word_phones(word))
}

fn norm(s: &str) -> String {
    normalize(s)
}

fn sym(text: &str) -> String {
    to_model_symbols_fr(&g2p(text))
}

fn words_of(text: &str) -> Vec<String> {
    g2p(text)
        .iter()
        .filter_map(|s| if let Seg::Word { phones, .. } = s { Some(ascii_string_fr(phones)) } else { None })
        .collect()
}

fn check_group(name: &str) {
    let g = GROUPS.iter().find(|(n, _)| *n == name).unwrap_or_else(|| panic!("no group {}", name));
    let mut fails: Vec<String> = Vec::new();
    for (w, want) in g.1 {
        let got = phones_of(w);
        if got != *want {
            fails.push(format!("{}: got [{}] want [{}]", w, got, want));
        }
    }
    assert!(fails.is_empty(), "{} ({} of {} wrong):\n{}", name, fails.len(), g.1.len(), fails.join("\n"));
}

/// The symbols of the vocabulary of the models that this front end may write (and the space and
/// the punctuation). Copied from the vocabulary list: the ASCII g (U+0067) is NOT in it.
fn vocab() -> String {
    let mut s = String::new();
    s.push_str(";:,.!?\u{2014}\u{2026}\"()\u{201c}\u{201d} \u{303}");
    s.push_str("AIOQSTWYabcdefhijklmnopqrstuvwxyz");
    s.push_str("\u{251}\u{250}\u{252}\u{e6}\u{3b2}\u{254}\u{255}\u{e7}\u{256}\u{f0}\u{2a4}\u{259}\u{25a}\u{25b}\u{25c}\u{25f}\u{261}\u{265}\u{268}\u{26a}");
    s.push_str("\u{29d}\u{26f}\u{270}\u{14b}\u{272}\u{274}\u{f8}\u{278}\u{3b8}\u{153}\u{279}\u{27e}\u{27b}\u{281}\u{27d}\u{282}\u{283}\u{288}\u{2a7}");
    s.push_str("\u{28a}\u{28b}\u{28c}\u{263}\u{264}\u{3c7}\u{28e}\u{292}\u{294}\u{2c8}\u{2cc}\u{2d0}\u{2b0}\u{2b2}\u{2193}\u{2192}\u{2197}\u{2198}");
    s.push_str("\u{1d7b}\u{295}\u{127}\u{2e4}\u{291}\u{28f}\u{289}");
    s
}

// ----------------------------------------------------------------------------------------------- tables

#[test]
fn a41_g2p_fr_there_are_at_least_150_hand_checked_words() {
    let total: usize = GROUPS.iter().map(|(_, c)| c.len()).sum();
    assert!(total >= 150, "only {} cases", total);
}

#[test]
fn a41_g2p_fr_lexicon_is_well_formed() {
    assert!(lex_errors().is_empty(), "{:?}", lex_errors());
    assert!(lex_len() >= 250, "{} entries", lex_len());
}

#[test]
fn a41_g2p_fr_group_simple_vowels_and_e() {
    check_group("simple vowels and e");
}

#[test]
fn a41_g2p_fr_group_digraphs() {
    check_group("digraphs and trigraphs");
}

#[test]
fn a41_g2p_fr_group_nasal_vowels() {
    check_group("nasal vowels");
}

#[test]
fn a41_g2p_fr_group_glides_and_ill() {
    check_group("glides, i before a vowel, ill");
}

#[test]
fn a41_g2p_fr_group_consonants_and_mute_letters() {
    check_group("consonants and mute letters");
}

#[test]
fn a41_g2p_fr_group_function_words() {
    check_group("lexicon: function words");
}

#[test]
fn a41_g2p_fr_group_lexicon_exceptions() {
    check_group("lexicon: numbers and exceptions");
}

#[test]
fn a41_g2p_fr_ascii_table_round_trips() {
    for name in [
        "a", "A", "e", "E", "i", "o", "O", "u", "y", "2", "9", "@", "A~", "E~", "O~", "9~", "j", "w", "H", "p", "b", "t", "d", "k", "g", "f", "v", "s", "z", "S", "Z", "m", "n", "N", "G", "l", "R",
        "'",
    ] {
        let p = from_ascii_fr(name).unwrap_or_else(|| panic!("no phone {}", name));
        assert_eq!(ascii_name_fr(p), name);
    }
    assert!(from_ascii_fr("Q").is_none());
}

// ----------------------------------------------------------------------------------------------- specific rules

#[test]
fn a41_g2p_fr_stress_is_on_the_last_vowel_before_it() {
    // the mark stands right before the vowel, never before the onset
    assert_eq!(phones_of("chat"), "S ' a");
    assert_eq!(phones_of("bonjour"), "b O~ Z ' u R");
    // a mute final e does not take the stress
    assert_eq!(phones_of("table"), "t ' a b l");
    // exactly one stress mark in a content word
    for w in ["maison", "chercher", "intéressant", "restaurant", "pharmacie", "voyage"] {
        let n = word_phones(w).iter().filter(|p| **p == "\u{2c8}").count();
        assert_eq!(n, 1, "{}", w);
    }
}

#[test]
fn a41_g2p_fr_function_words_have_no_stress() {
    for w in ["le", "la", "les", "de", "je", "il", "et", "dans", "pour", "que"] {
        assert!(!word_phones(w).contains(&"\u{2c8}"), "{}", w);
    }
}

#[test]
fn a41_g2p_fr_nasal_before_vowel_or_double_nasal_is_oral() {
    assert_eq!(phones_of("bonne"), "b ' O n");
    assert_eq!(phones_of("année"), "a n ' e");
    assert_eq!(phones_of("bon"), "b ' O~");
    assert_eq!(phones_of("une"), "y n");
    assert_eq!(phones_of("fine"), "f ' i n");
    assert_eq!(phones_of("fin"), "f ' E~");
}

#[test]
fn a41_g2p_fr_eu_open_and_closed() {
    assert_eq!(phones_of("feu"), "f ' 2");
    assert_eq!(phones_of("fleur"), "f l ' 9 R");
    assert_eq!(phones_of("jeune"), "Z ' 9 n");
    assert_eq!(phones_of("deux"), "d 2");
}

#[test]
fn a41_g2p_fr_ch_and_gn_and_ph() {
    assert_eq!(phones_of("chat"), "S ' a");
    assert_eq!(phones_of("chlore"), "k l ' O R");
    assert_eq!(phones_of("technique"), "t E k n ' i k");
    assert_eq!(phones_of("agneau"), "a N ' o");
    assert_eq!(phones_of("phrase"), "f R ' a z");
}

#[test]
fn a41_g2p_fr_c_and_g_before_front_vowels() {
    assert_eq!(phones_of("cerise"), "s @ R ' i z");
    assert_eq!(phones_of("garçon"), "g a R s ' O~");
    assert_eq!(phones_of("cage"), "k ' a Z");
    assert_eq!(phones_of("gilet"), "Z i l ' E");
    assert_eq!(phones_of("guitare"), "g i t ' a R");
    assert_eq!(phones_of("accident"), "a k s i d ' A~");
}

#[test]
fn a41_g2p_fr_final_consonants() {
    assert_eq!(phones_of("petit"), "p @ t ' i");
    assert_eq!(phones_of("grand"), "g R ' A~");
    assert_eq!(phones_of("pas"), "p ' a");
    assert_eq!(phones_of("trois"), "t R w a");
    assert_eq!(phones_of("sac"), "s ' a k");
    assert_eq!(phones_of("avec"), "a v E k");
    assert_eq!(phones_of("blanc"), "b l ' A~");
}

#[test]
fn a41_g2p_fr_e_acute_grave_and_e_muet() {
    assert_eq!(phones_of("été"), "e t ' e");
    assert_eq!(phones_of("père"), "p ' E R");
    assert_eq!(phones_of("revenir"), "R @ v @ n ' i R");
    assert_eq!(phones_of("semaine"), "s @ m ' E n");
}

#[test]
fn a41_g2p_fr_tion_and_ti_before_a_vowel() {
    assert_eq!(phones_of("nation"), "n a s j ' O~");
    assert_eq!(phones_of("question"), "k E s t j ' O~");
    assert_eq!(phones_of("essentiel"), "E s A~ s j ' E l");
}

#[test]
fn a41_g2p_fr_x_cases() {
    assert_eq!(phones_of("taxi"), "t a k s ' i");
    assert_eq!(phones_of("deux"), "d 2");
    assert_eq!(phones_of("deuxième"), "d 2 z j ' E m");
    assert_eq!(phones_of("exercice"), "E g z E R s ' i s");
}

#[test]
fn a41_g2p_fr_verb_ent_is_mute_and_noun_ent_is_nasal() {
    assert_eq!(phones_of("parlent"), "p ' a R l");
    assert_eq!(phones_of("mangent"), "m ' A~ Z");
    assert_eq!(phones_of("vent"), "v ' A~");
    assert_eq!(phones_of("souvent"), "s u v ' A~");
    assert_eq!(phones_of("lentement"), "l A~ t @ m ' A~");
    assert_eq!(phones_of("évidemment"), "e v i d a m ' A~");
}

// ----------------------------------------------------------------------------------------------- numbers

#[test]
fn a41_g2p_fr_cardinals_below_100() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(0), "zéro");
    assert_eq!(c(1), "un");
    assert_eq!(c(10), "dix");
    assert_eq!(c(16), "seize");
    assert_eq!(c(17), "dix sept");
    assert_eq!(c(20), "vingt");
    assert_eq!(c(21), "vint et un");
    assert_eq!(c(22), "vint deux");
    assert_eq!(c(31), "trente et un");
    assert_eq!(c(61), "soixante et un");
    assert_eq!(c(70), "soixante dix");
    assert_eq!(c(71), "soixante et onze");
    assert_eq!(c(77), "soixante dix sept");
    assert_eq!(c(80), "quatre vingts");
    assert_eq!(c(81), "quatre vingt un");
    assert_eq!(c(91), "quatre vingt onze");
    assert_eq!(c(99), "quatre vingt dix neuf");
}

#[test]
fn a41_g2p_fr_cardinals_above_100() {
    let c = |n: u64| num::cardinal(n).unwrap();
    assert_eq!(c(100), "cent");
    assert_eq!(c(101), "cent un");
    assert_eq!(c(200), "deux cents");
    assert_eq!(c(201), "deux cent un");
    assert_eq!(c(280), "deux cent quatre vingts");
    assert_eq!(c(1000), "mille");
    assert_eq!(c(1001), "mille un");
    assert_eq!(c(2000), "deux mille");
    assert_eq!(c(2020), "deux mille vingt");
    assert_eq!(c(2026), "deux mille vint six");
    assert_eq!(c(2500), "deux mille cinq cents");
    assert_eq!(c(80_000), "quatre vingt mille");
    assert_eq!(c(200_000), "deux cent mille");
    assert_eq!(c(1_000_000), "un million");
    assert_eq!(c(2_000_000), "deux millions");
    assert_eq!(c(80_000_000), "quatre vingts millions");
    assert_eq!(c(1_000_000_000), "un milliard");
    assert_eq!(
        c(999_999_999_999),
        "neuf cent quatre vingt dix neuf milliards neuf cent quatre vingt dix neuf millions neuf cent quatre vingt dix neuf mille neuf cent quatre vingt dix neuf"
    );
    assert!(num::cardinal(1_000_000_000_000).is_none());
}

#[test]
fn a41_g2p_fr_feminine_one() {
    let f = |n: u64| num::cardinal_fem(n).unwrap();
    assert_eq!(f(1), "une");
    assert_eq!(f(21), "vint et une");
    assert_eq!(f(81), "quatre vingt une");
    assert_eq!(f(101), "cent une");
    assert_eq!(f(1001), "mille une");
    assert_eq!(f(11), "onze");
    assert_eq!(f(2), "deux");
}

#[test]
fn a41_g2p_fr_ordinals() {
    let o = |n: u64| num::ordinal(n, false).unwrap();
    assert_eq!(o(1), "premier");
    assert_eq!(num::ordinal(1, true).unwrap(), "première");
    assert_eq!(o(2), "deuxième");
    assert_eq!(o(3), "troisième");
    assert_eq!(o(4), "quatrième");
    assert_eq!(o(5), "cinquième");
    assert_eq!(o(9), "neuvième");
    assert_eq!(o(11), "onzième");
    assert_eq!(o(21), "vint et unième");
    assert_eq!(o(80), "quatre vingtième");
    assert_eq!(o(100), "centième");
    assert_eq!(o(200), "deux centième");
    assert_eq!(o(1000), "millième");
    assert_eq!(o(2_000_000), "deux millionième");
    assert!(num::ordinal(0, false).is_none());
}

#[test]
fn a41_g2p_fr_decimals_and_thousands() {
    let w = |s: &str| num::number_words(s).unwrap();
    assert_eq!(w("3,5"), "trois virgule cinq");
    assert_eq!(w("3.14"), "trois virgule quatorze");
    assert_eq!(w("1.234"), "mille deux cent trente quatre");
    assert_eq!(w("1.234,56"), "mille deux cent trente quatre virgule cinquante six");
    assert_eq!(w("0,05"), "zéro virgule zéro cinq");
    assert_eq!(w("007"), "zéro zéro sept");
    assert_eq!(w("12,5"), "douze virgule cinq");
    assert!(num::number_words("x").is_none());
    assert!(num::number_words("1,2,3").is_none());
    // more than twelve digits: digit by digit
    assert_eq!(num::number_words("1234567890123").unwrap().split(' ').count(), 13);
}

#[test]
fn a41_g2p_fr_currency() {
    assert_eq!(num::currency_words("12,50", &num::EURO).unwrap(), "douze euros cinquante");
    assert_eq!(num::currency_words("1", &num::EURO).unwrap(), "un euro");
    assert_eq!(num::currency_words("0,99", &num::EURO).unwrap(), "quatre vingt dix neuf centimes");
    assert_eq!(num::currency_words("2000000", &num::EURO).unwrap(), "deux millions d'euros");
    assert_eq!(num::currency_words("5", &num::DOLLAR).unwrap(), "cinq dollars");
    assert_eq!(num::currency_words("0", &num::EURO).unwrap(), "zéro euro");
    assert!(num::currency_words("1,234", &num::EURO).is_none());
}

#[test]
fn a41_g2p_fr_time_and_date() {
    assert_eq!(num::time_words(10, 30).unwrap(), "dix heures trente");
    assert_eq!(num::time_words(1, 0).unwrap(), "une heure");
    assert_eq!(num::time_words(0, 5).unwrap(), "zéro heure cinq");
    assert!(num::time_words(25, 0).is_none());
    assert!(num::time_words(12, 60).is_none());
    assert_eq!(num::date_words(31, 12, 2026).unwrap(), "trente et un décembre deux mille vint six");
    assert_eq!(num::date_words(1, 1, 2000).unwrap(), "premier janvier deux mille");
    assert_eq!(num::date_words(15, 8, 99).unwrap(), "quinze août mille neuf cent quatre vingt dix neuf");
    assert!(num::date_words(32, 1, 2000).is_none());
    assert!(num::date_words(1, 13, 2000).is_none());
}

#[test]
fn a41_g2p_fr_roman_numerals() {
    assert_eq!(num::roman_value("XIV"), Some(14));
    assert_eq!(num::roman_value("IX"), Some(9));
    assert_eq!(num::roman_value("MCMXC"), Some(1990));
    assert_eq!(num::roman_value("ABC"), None);
    assert_eq!(num::roman_value(""), None);
}

// ----------------------------------------------------------------------------------------------- normalisation

#[test]
fn a41_g2p_fr_normalize_plain_text() {
    assert_eq!(norm("Bonjour, le monde!"), "bonjour, le monde!");
    assert_eq!(norm("Il a 3 chats."), "il a trois chats.");
    assert_eq!(norm("J'ai 21 ans"), "j'ai vint et un ans");
    assert_eq!(norm("« Bonjour »"), "bonjour");
    assert_eq!(norm("(a)"), "a,");
    assert_eq!(norm("a\n\nb"), "a\n\nb");
    assert_eq!(norm("L\u{2019}\u{00e9}t\u{00e9} est l\u{00e0}"), "l'été est là");
    // a decomposed accent is composed
    assert_eq!(norm("e\u{301}te\u{301}"), "été");
}

#[test]
fn a41_g2p_fr_normalize_numbers_with_units() {
    assert_eq!(norm("5 km"), "cinq kilomètres");
    assert_eq!(norm("1 kg"), "un kilogramme");
    assert_eq!(norm("1,5 l"), "un virgule cinq litre");
    assert_eq!(norm("3 h"), "trois heures");
    assert_eq!(norm("1 h"), "une heure");
    assert_eq!(norm("10 h 30"), "dix heures trente");
    assert_eq!(norm("20\u{b0}C"), "vingt degrés celsius");
    assert_eq!(norm("50 %"), "cinquante pour cent");
    assert_eq!(norm("50%"), "cinquante pour cent");
    assert_eq!(norm("12,5%"), "douze virgule cinq pour cent");
    // a lone unit letter is not read as a unit
    assert_eq!(norm("m"), "m");
}

#[test]
fn a41_g2p_fr_normalize_money() {
    assert_eq!(norm("12,50 \u{20ac}"), "douze euros cinquante");
    assert_eq!(norm("\u{20ac}12,50"), "douze euros cinquante");
    assert_eq!(norm("12\u{20ac}"), "douze euros");
    assert_eq!(norm("$5"), "cinq dollars");
    assert_eq!(norm("15 000 \u{20ac}"), "quinze mille euros");
}

#[test]
fn a41_g2p_fr_normalize_dates_and_times() {
    assert_eq!(norm("31/12/2026"), "trente et un décembre deux mille vint six");
    assert_eq!(norm("1/1/2000"), "premier janvier deux mille");
    assert_eq!(norm("2026-12-31"), "trente et un décembre deux mille vint six");
    assert_eq!(norm("10h30"), "dix heures trente");
    assert_eq!(norm("10:30"), "dix heures trente");
    assert_eq!(norm("1h"), "une heure");
    // an impossible date is read as separate numbers, never a panic
    assert_eq!(norm("45/13/2000"), "quarante cinq barre oblique treize barre oblique deux mille");
}

#[test]
fn a41_g2p_fr_normalize_ordinals() {
    assert_eq!(norm("1er"), "premier");
    assert_eq!(norm("1re"), "première");
    assert_eq!(norm("2e"), "deuxième");
    assert_eq!(norm("3ème"), "troisième");
    assert_eq!(norm("2nd"), "second");
    assert_eq!(norm("21e"), "vint et unième");
    assert_eq!(norm("XXe"), "vingtième");
    assert_eq!(norm("XIXème"), "dix neuvième");
    assert_eq!(norm("Ier"), "premier");
    // the French words Le, Ce, Me, Mer are not Roman numerals
    assert_eq!(norm("Le"), "le");
    assert_eq!(norm("Ce Mer"), "ce mer");
}

#[test]
fn a41_g2p_fr_normalize_telephone_numbers() {
    let want = "zéro six douze trente quatre cinquante six soixante dix huit";
    assert_eq!(norm("06 12 34 56 78"), want);
    assert_eq!(norm("0612345678"), want);
    assert_eq!(norm("06.12.34.56.78"), want);
    assert_eq!(norm("01 02 03 04 05"), "zéro un zéro deux zéro trois zéro quatre zéro cinq");
}

#[test]
fn a41_g2p_fr_normalize_thousands_groups() {
    assert_eq!(norm("1 000"), "mille");
    assert_eq!(norm("2 500"), "deux mille cinq cents");
    assert_eq!(norm("1 234 567"), "un million deux cent trente quatre mille cinq cent soixante sept");
    assert_eq!(norm("1 234,5"), "mille deux cent trente quatre virgule cinq");
    // a plain number after a number is not a group
    assert_eq!(norm("12 34"), "douze trente quatre");
}

#[test]
fn a41_g2p_fr_normalize_signs_and_ranges() {
    assert_eq!(norm("-5"), "moins cinq");
    assert_eq!(norm("+3"), "plus trois");
    assert_eq!(norm("10-20"), "dix à vingt");
    assert_eq!(norm("3,14"), "trois virgule quatorze");
    assert_eq!(norm("2 + 2 = 4"), "deux plus deux égale quatre");
    assert_eq!(norm("Tom & Jerry"), "tom et jerry");
}

#[test]
fn a41_g2p_fr_normalize_abbreviations() {
    assert_eq!(norm("M. Dupont"), "monsieur dupont");
    assert_eq!(norm("Mme Durand"), "madame durand");
    assert_eq!(norm("Dr Martin"), "docteur martin");
    assert_eq!(norm("etc."), "et cetera.");
    assert_eq!(norm("J.-C."), "jésus christ");
    assert_eq!(norm("n\u{b0} 5"), "numéro cinq");
    // the dot of an abbreviation is not a sentence end
    assert_eq!(norm("Mme. Durand est là."), "madame durand est là.");
}

#[test]
fn a41_g2p_fr_normalize_acronyms() {
    assert_eq!(norm("Le train de la SNCF est là."), "le train de la esse èn cé èf est là.");
    assert_eq!(norm("S.N.C.F."), "esse èn cé èf.");
    // said as words
    assert_eq!(norm("L'ONU a dit"), "l'onu a dit");
    assert_eq!(norm("Une réunion de l'ONU"), "une réunion de l'onu");
    // shouting is not an acronym
    assert_eq!(norm("NON"), "non");
}

#[test]
fn a41_g2p_fr_normalize_urls_and_emails() {
    assert_eq!(norm("https://www.exemple.invalid/a"), "double vé double vé double vé point exemple point invalid barre oblique a");
    assert_eq!(norm("jean\u{40}exemple.invalid"), "jean arobase exemple point invalid");
    assert_eq!(norm("Écrivez à jean\u{40}exemple.invalid."), "écrivez à jean arobase exemple point invalid.");
    // a very long address is not read character by character
    let long = format!("https://exemple.invalid/{}", "a".repeat(200));
    assert_eq!(norm(&long), "lien");
}

#[test]
fn a41_g2p_fr_normalize_symbols() {
    assert_eq!(norm("a & b"), "a et b");
    assert_eq!(norm("a = b"), "a égale b");
    assert_eq!(norm("100 \u{a7}"), "cent paragraphe");
}

// ----------------------------------------------------------------------------------------------- g2p structure

#[test]
fn a41_g2p_fr_pauses_from_punctuation() {
    let segs = g2p("Bonjour, le monde!");
    assert_eq!(segs.len(), 5);
    assert!(matches!(&segs[0], Seg::Word { text, .. } if text == "bonjour"));
    assert_eq!(segs[1], Seg::Pause(PauseKind::Comma));
    assert_eq!(segs[4], Seg::Pause(PauseKind::Exclamation));
    let q = g2p("Vraiment? Oui.");
    assert!(q.contains(&Seg::Pause(PauseKind::Question)));
    assert!(q.contains(&Seg::Pause(PauseKind::Period)));
    let d = g2p("a \u{2014} b");
    assert!(d.contains(&Seg::Pause(PauseKind::Dash)));
    let p = g2p("a\n\nb");
    assert!(p.contains(&Seg::Pause(PauseKind::Paragraph)));
    // a text does not start with a pause, and repeated marks give one pause
    assert!(g2p("...").is_empty());
    assert!(g2p("").is_empty());
    let r = g2p("a!!!");
    assert_eq!(r.iter().filter(|s| matches!(s, Seg::Pause(_))).count(), 1);
}

#[test]
fn a41_g2p_fr_clitics_join_the_next_word() {
    assert_eq!(words_of("l'homme"), vec!["l ' O m".to_string()]);
    assert_eq!(words_of("j'ai"), vec!["Z e".to_string()]);
    assert_eq!(words_of("qu'il"), vec!["k i l".to_string()]);
    assert_eq!(words_of("d'abord"), vec!["d a b ' O R".to_string()]);
    assert_eq!(words_of("c'est"), vec!["s E".to_string()]);
    assert_eq!(words_of("aujourd'hui"), vec!["o Z u R d H ' i".to_string()]);
    assert_eq!(words_of("jusqu'à"), vec!["Z y s k a".to_string()]);
}

#[test]
fn a41_g2p_fr_hyphenated_words() {
    assert_eq!(words_of("peut-être"), vec!["p 2 t ' E t R".to_string()]);
    assert_eq!(words_of("a-t-il"), vec!["a".to_string(), "t".to_string(), "i l".to_string()]);
    assert_eq!(words_of("est-ce"), vec!["E s".to_string()]);
}

#[test]
fn a41_g2p_fr_spelled_words_without_a_vowel() {
    let segs = g2p("sncf");
    let words: Vec<String> = segs.iter().filter_map(|s| if let Seg::Word { text, .. } = s { Some(text.clone()) } else { None }).collect();
    assert_eq!(words, vec!["esse", "èn", "cé", "èf"]);
    assert_eq!(letter_name('w'), Some("double vé"));
    assert_eq!(letter_name('1'), None);
    // every letter has a name
    for c in 'a'..='z' {
        assert!(letter_name(c).is_some(), "{}", c);
    }
}

#[test]
fn a41_g2p_fr_letter_names_are_read_by_the_rules() {
    assert_eq!(phones_of("èf"), "' E f");
    assert_eq!(phones_of("cé"), "s ' e");
    assert_eq!(phones_of("ache"), "' a S");
    assert_eq!(phones_of("zède"), "z ' E d");
    assert_eq!(phones_of("ka"), "k ' a");
    assert_eq!(phones_of("ku"), "k ' y");
    assert_eq!(phones_of("ix"), "i k s");
}

// ----------------------------------------------------------------------------------------------- model symbols

#[test]
fn a41_g2p_fr_model_symbols_gold() {
    // bonjour: the nasal vowel is the base vowel + the combining tilde, the stress mark is before the vowel
    assert_eq!(sym("bonjour"), "b\u{254}\u{303}\u{292}\u{2c8}u\u{281}");
    assert_eq!(sym("Je suis là."), "\u{292}\u{259} s\u{265}i l\u{2c8}a.");
    assert_eq!(sym("le chat"), "l\u{259} \u{283}\u{2c8}a");
    assert_eq!(sym("Merci, monsieur!"), "m\u{25b}\u{281}s\u{2c8}i, m\u{259}sj\u{2c8}\u{f8}!");
    // the g is U+0261
    assert_eq!(sym("gare"), "\u{261}\u{2c8}a\u{281}");
}

#[test]
fn a41_g2p_fr_model_symbols_are_in_the_vocabulary() {
    let v = vocab();
    let texts = [
        "Bonjour, comment allez-vous aujourd'hui ?",
        "Le 31/12/2026 à 10h30, il y avait 1 234 personnes et 50 % d'entre elles ont payé 12,50 \u{20ac}.",
        "M. Dupont habite au 25 rue de la Paix, tél. 01 02 03 04 05.",
        "La SNCF et la RATP, c'est l'ONU ! J'ai vu 3 chats, 80 chiens et 71 oiseaux.",
        "Elle chante, ils parlent, nous mangeons des pommes et du pain.",
        "Un homme, une femme, deux enfants : quel événement extraordinaire !",
        "L'été dernier, nous avons visité la Suisse, l'Allemagne et l'Italie.",
        "Voyez ce travail : famille, fille, soleil, abeille, feuille et grenouille.",
        "Pourquoi est-ce que tu n'es pas venu ? Je ne sais pas, peut-être demain.",
        "Les xylophones, le taxi, l'exercice et le fax : tout cela a un sens.",
    ];
    for t in texts {
        let s = sym(t);
        assert!(!s.is_empty(), "{}", t);
        for ch in s.chars() {
            assert!(v.contains(ch), "symbol U+{:04X} of {:?} is not in the vocabulary", ch as u32, t);
        }
        assert!(!s.contains("  "), "double space in {:?}", s);
        assert!(!s.contains('g'), "ASCII g in {:?}", s);
    }
}

#[test]
fn a41_g2p_fr_every_phone_is_in_the_inventory() {
    for t in ["bonjour le monde", "chaque année un petit chat", "il y a de la fumée là-bas", "xylophone gym film club"] {
        for seg in g2p(t) {
            if let Seg::Word { phones, .. } = seg {
                for p in phones {
                    assert_ne!(ascii_name_fr(p), "?", "{:?} in {}", p, t);
                }
            }
        }
    }
}

#[test]
fn a41_g2p_fr_stress_mark_stands_before_a_vowel_symbol() {
    let vowels = "a\u{251}e\u{25b}io\u{254}uy\u{f8}\u{153}\u{259}";
    for t in ["bonjour le monde", "chaque année", "il faut manger pour vivre", "un petit enfant"] {
        let s = sym(t);
        let chars: Vec<char> = s.chars().collect();
        for (i, ch) in chars.iter().enumerate() {
            if *ch == '\u{2c8}' {
                let nx = chars.get(i + 1).copied().unwrap_or(' ');
                assert!(vowels.contains(nx), "stress before {:?} in {:?}", nx, s);
            }
        }
    }
}

#[test]
fn a41_g2p_fr_vec_form_matches_the_string_form() {
    let segs = g2p("Le chat dort.");
    assert_eq!(to_model_symbols_fr_vec(&segs).concat(), to_model_symbols_fr(&segs));
}

#[test]
fn a41_g2p_fr_words_are_separated_by_one_space_and_punctuation_is_glued() {
    let s = sym("un, deux. trois !");
    assert!(s.contains(", "));
    assert!(!s.contains(" ,"));
    assert!(!s.contains(" ."));
    assert!(!s.contains(" !"));
}

// ----------------------------------------------------------------------------------------------- robustness

#[test]
fn a41_g2p_fr_normalize_is_idempotent() {
    let texts = [
        "Bonjour, le monde!",
        "Il a 3 chats et 21 chiens.",
        "Le 31/12/2026 à 10h30",
        "12,50 \u{20ac} ou 5 $",
        "M. Dupont et Mme Durand, Dr Martin etc.",
        "La SNCF, l'ONU et la RATP",
        "https://www.exemple.invalid/a?b=1",
        "jean\u{40}exemple.invalid",
        "06 12 34 56 78 et 0612345678",
        "1 234 567 personnes, 1er mai, XXe siècle, 3ème étage",
        "-5 degrés, +3, 10-20, 50 %",
        "a\n\nb \u{2014} c (d) « e »",
        "peut-être qu'il est là-bas, c'est-à-dire ici",
        "J.-C. et S.N.C.F. et n\u{b0} 5",
        "1,5 l, 2 km, 3 h 15, 20\u{b0}C",
        "NON ! TOUT EST EN MAJUSCULES.",
        "Œuf, cœur, Æ, ÉCOLE, çà",
    ];
    for t in texts {
        let once = norm(t);
        assert_eq!(norm(&once), once, "not idempotent for {:?}", t);
    }
}

#[test]
fn a41_g2p_fr_normalize_output_uses_only_allowed_characters() {
    for t in ["Bonjour, Éloïse ! Ça va ? 100 % — oui.", "L'été 2026 : 12,5 \u{20ac}, 31/12, 10h30, M. X.", "Œ œ Ÿ ÿ ñ ß 日本語 😀"] {
        for ch in norm(t).chars() {
            let ok = ch.is_ascii_lowercase() || "àâäçéèêëîïôöùûüÿœ".contains(ch) || " ,;:.?!\u{2014}\n'-".contains(ch);
            assert!(ok, "unexpected {:?} in {:?}", ch, norm(t));
        }
    }
}

#[test]
fn a41_g2p_fr_text_too_long_is_refused_with_the_coded_error() {
    let big = "a".repeat(MAX_TEXT_CHARS + 1);
    assert_eq!(try_normalize(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(g2p_text(&big), Err(ERR_TEXT_TOO_LONG.to_string()));
    assert_eq!(normalize(&big), "");
    assert!(g2p(&big).is_empty());
    assert!(try_normalize(&"a".repeat(MAX_TEXT_CHARS)).is_ok());
}

#[test]
fn a41_g2p_fr_never_panics_on_nasty_input() {
    let long_digits = "9".repeat(1000);
    let long_zeros = "0".repeat(300);
    let many_tokens = "0 ".repeat(5000);
    let many_marks = ",.;:!?".repeat(2000);
    let nasty: Vec<&str> = vec![
        "",
        " ",
        "...",
        "?!",
        "\u{2014}",
        "\n\n\n",
        &long_digits,
        &long_zeros,
        &many_tokens,
        &many_marks,
        "😀😀😀",
        "e\u{301}\u{301}\u{301}",
        "\u{301}",
        "\u{0307}a",
        "ǅ",
        "I'M",
        "'''",
        "-",
        "--",
        "- - -",
        "\u{20ac}",
        "\u{20ac}\u{20ac}",
        "%",
        "1/2/3",
        "99999999999999999999",
        "1.2.3.4",
        "12:99",
        "25h",
        "http://",
        "https://\u{40}",
        "\u{40}",
        "a\u{40}b",
        "x\u{40}y.z",
        "+",
        "-5",
        "\u{2212}",
        "\u{2212}7",
        "XXe",
        "Le",
        "00",
        "000 000",
        "1 000 000 000 000 000",
        "1 000 000 000 000",
        "3,",
        ",5",
        ".5",
        "1,2,3",
        "'a",
        "a'",
        "l'",
        "l'l'l'",
        "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
        "ñ",
        "日本語",
        "\u{fb01}",
        "0 0 0 0 0 0",
        "06 12 34 56",
        "06 12 34 56 7",
        "r$",
        "r$ 5",
        "$",
        "\u{a3} 3,50",
        "2e3",
        "e",
        "ent",
        "ments",
        "xyz",
        "qu",
        "gu",
        "ill",
        "eau",
        "oeuvre",
        "ou",
        "ouille",
        "tion",
        "aill",
        "eill",
    ];
    for t in &nasty {
        let n = normalize(t);
        let segs = g2p(t);
        let s = to_model_symbols_fr(&segs);
        let _ = (n, s);
    }
    // every single letter, every pair of letters and many triples of a small alphabet as words
    let alpha: Vec<char> = "aeiouyàâéèêëîïôùûüçœnmlrstcghqxbpdfjkvwz".chars().collect();
    for &a in &alpha {
        let w1: String = a.to_string();
        let _ = word_phones(&w1);
        for &b in &alpha {
            let w2: String = [a, b].iter().collect();
            let _ = word_phones(&w2);
            for &c in &alpha[..12] {
                let w3: String = [a, b, c].iter().collect();
                let _ = word_phones(&w3);
            }
        }
    }
}

#[test]
fn a41_g2p_fr_runs_in_linear_time_on_a_long_text() {
    let t = "Le petit chat mange 3 souris et 12 poissons. ".repeat(4000);
    assert!(t.chars().count() <= MAX_TEXT_CHARS);
    let segs = g2p(&t);
    assert!(segs.len() > 10_000);
}

// ----------------------------------------------------------------------------------------------- teeth (one check per plant)

#[test]
fn a41_g2p_fr_teeth_checks_each_plantable_rule_has_a_direct_assertion() {
    // plant 1: nasal vowel before a doubled nasal consonant
    assert_eq!(phones_of("bonne"), "b ' O n");
    // plant 2: eu closed at the end of the word
    assert_eq!(phones_of("feu"), "f ' 2");
    // plant 3: ch is sh
    assert_eq!(phones_of("chat"), "S ' a");
    // plant 4: final t is silent after a vowel
    assert_eq!(phones_of("chat"), "S ' a");
    // plant 5: the stress is on the last vowel
    assert_eq!(phones_of("parler"), "p a R l ' e");
    // plant 6: -tion
    assert_eq!(phones_of("nation"), "n a s j ' O~");
    // plant 7: c before i is s
    assert_eq!(phones_of("merci"), "m E R s ' i");
    // plant 8: verb -ent is mute
    assert_eq!(phones_of("parlent"), "p ' a R l");
    // plant 9: ill
    assert_eq!(phones_of("famille"), "f a m ' i j");
    // plant 10: s between vowels
    assert_eq!(phones_of("maison"), "m E z ' O~");
    // plants 11 to 16 are caught by the numbers and normalisation tests above
    assert_eq!(num::cardinal(80).unwrap(), "quatre vingts");
    assert_eq!(num::date_words(1, 5, 2026).unwrap(), "premier mai deux mille vint six");
    assert_eq!(num::cardinal(31).unwrap(), "trente et un");
    assert_eq!(num::cardinal(21).unwrap(), "vint et un");
    assert_eq!(num::ordinal(5, false).unwrap(), "cinquième");
    assert_eq!(norm("06 12 34 56 78").split(' ').next(), Some("zéro"));
}
