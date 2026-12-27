//! Tests of the text side: lines, marks, sentences, long sentences.

use super::{
    t5_tests::assert_caught,
    text::{plan, sentences, split_long, split_mark, Part},
};

/// One token per word (and per character for a word longer than 12): enough to steer the cuts.
fn words(s: &str) -> usize {
    s.split_whitespace().map(|w| if w.chars().count() > 12 { w.chars().count() } else { 1 }).sum()
}

fn show(text: &str, max: usize, sep: &str) -> String {
    plan(text, &words, max, sep)
        .iter()
        .map(|p| match p {
            Part::Copy(c) => c.clone(),
            Part::Translate(t) => format!("[{t}]"),
        })
        .collect()
}

fn check_lines() {
    assert_eq!(show("Title\n\n- one. Two!\n  2) three\n\nEnd.", 50, " "), "[Title]\n\n- [one.] [Two!]\n  2) [three]\n\n[End.]");
}

#[test]
fn a64_mt_lines_and_marks_are_kept() {
    check_lines();
    assert_caught(10, check_lines);
    assert_eq!(show("a\r\nb\r\n", 50, " "), "[a]\n[b]");
    assert_eq!(show("## Heading\n> quote\n---\n12:30\n100 %", 50, " "), "## [Heading]\n> [quote]\n---\n12:30\n100 %", "nothing to translate: copied");
    assert_eq!(show("", 50, " "), "");
    assert_eq!(show("One. Two.", 50, ""), "[One.][Two.]", "no space between sentences in Chinese and Japanese");
}

#[test]
fn a64_mt_marks_of_lists_and_headings() {
    for (line, mark) in [
        ("- item", "- "), ("  * item", "  * "), ("\u{2022} item", "\u{2022} "), ("1. item", "1. "), ("12) item", "12) "), ("> - item", "> - "), ("### item", "### "), ("1. 2. x", "1. "),
        ("item", ""), ("-item", ""), ("2024. was good", ""), ("- ", ""), ("#tag here", ""), ("   ", "   "), ("**bold** x", ""), ("A. item", ""),
    ] {
        let (m, rest) = split_mark(line);
        assert_eq!(m, mark, "{line:?}");
        assert_eq!(format!("{m}{rest}"), line);
    }
}

#[test]
fn a64_mt_sentences_end_where_they_should() {
    for (line, want) in [
        ("Hello. How are you? Fine!", vec!["Hello.", "How are you?", "Fine!"]),
        ("Dr. Silva met Mr. J. Smith at 3.5 km. Then he left.", vec!["Dr. Silva met Mr. J. Smith at 3.5 km.", "Then he left."]),
        ("He said \"Stop!\" Then he ran.", vec!["He said \"Stop!\"", "Then he ran."]),
        ("Wait... what? Really?!", vec!["Wait... what?", "Really?!"]),
        ("See https://example.com/a.b?c=d now", vec!["See https://example.com/a.b?c=d now"]),
        ("\u{4f60}\u{597d}\u{3002}\u{4f60}\u{597d}\u{5417}\u{ff1f}\u{597d}", vec!["\u{4f60}\u{597d}\u{3002}", "\u{4f60}\u{597d}\u{5417}\u{ff1f}", "\u{597d}"]),
        ("\u{915}\u{964} \u{916}\u{964}", vec!["\u{915}\u{964}", "\u{916}\u{964}"]),
        ("\u{643}\u{61f} \u{646}\u{639}\u{645}.", vec!["\u{643}\u{61f}", "\u{646}\u{639}\u{645}."]),
        ("  ", vec![]),
        ("...", vec!["..."]),
    ] {
        assert_eq!(sentences(line), want, "{line:?}");
    }
}

#[test]
fn a64_mt_long_sentences_are_cut_at_the_best_place() {
    assert_eq!(split_long("a b c, d e f", &words, 3), ["a b c,", "d e f"], "after the comma");
    assert_eq!(split_long("a b c d", &words, 2), ["a b", "c d"], "at a space");
    assert_eq!(split_long("short one", &words, 5), ["short one"]);
    // nothing to cut at: in characters, and every piece fits
    let long: String = "\u{3042}".repeat(50);
    let parts = split_long(&long, &words, 12);
    assert!(parts.iter().all(|p| words(p) <= 12) && parts.concat() == long, "{parts:?}");
    // a counter that is never satisfied still ends, with single characters
    assert_eq!(split_long("abc", &|_| 1000, 1).concat(), "abc");
    // no word is lost in a long text
    let text = (0..500).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
    let parts = split_long(&text, &words, 40);
    assert_eq!(parts.join(" "), text);
    assert!(parts.iter().all(|p| words(p) <= 40) && parts.len() < 30, "{}", parts.len());
}
