//! Tests of the other accepted answers of a golden (round a74): a run equal to the main answer, equal to an alternate, equal to neither;
//! an alternate without its note or its facts is refused; an alternate is exact tokens and must leave the main answer at a near-tie.
//! `BURITI_PLANT_A74_ALTGOLD=<n>` plants a defect in `golden.rs` (see `plant_alt`); each one makes a test here fail.
use super::*;
use serde_json::json;

/// 8 tokens `<p>0`..`<p>7`; each lists a second choice `<p>x<i>` far below it, except at token 6, where the gap is 0.03.
fn main_prompt(id: &str, p: &str) -> Value {
    let toks: Vec<Value> = (0..8)
        .map(|i| {
            let second = if i == 6 { -0.04 } else { -5.0 };
            json!([format!("{p}{i}"), -0.01, [[format!("{p}{i}"), -0.01], [format!("{p}x{i}"), second]]])
        })
        .collect();
    json!({ "id": id, "prompt_tokens": 20, "tokens": toks })
}
fn golden_with(alts: Value) -> Golden {
    parse(&json!({
        "model": { "label": "t", "file": "t.gguf", "size": 1, "sha256": "00" },
        "recorded": { "platform": "win32/x64", "date": "2026-12-30" },
        "prompts": [main_prompt("capital", "c"), main_prompt("code", "d")],
        "alternatives": alts,
    }))
    .expect("a golden")
}
/// 'capital' takes the second choice at token 6 and goes on differently; 'code' is not listed, so it must equal the main answer.
const ALT_KEYS: [&str; 8] = ["c0", "c1", "c2", "c3", "c4", "c5", "cx6", "z7"];
fn good_alt() -> Value {
    json!({
        "family": "ARM64",
        "machines": "Linux ARM64 and macOS Apple Silicon",
        "source": "validate-models run 34, 2026-12-30",
        "note": "token 6 of 'capital' flips between two close choices with the NEON sum order",
        "threshold": 0.05,
        "prompts": [{ "id": "capital", "tokens": ALT_KEYS }],
    })
}
fn run(keys: &[&str]) -> Vec<Tok> {
    keys.iter().map(|k| Tok { k: k.to_string(), lp: -0.02, top: vec![] }).collect()
}
fn main_runs(g: &Golden) -> Vec<(String, Vec<Tok>)> {
    g.prompts.iter().map(|p| (p.id.clone(), p.tokens.clone())).collect()
}
fn alt_runs(g: &Golden) -> Vec<(String, Vec<Tok>)> {
    let mut r = main_runs(g);
    r[0].1 = run(&ALT_KEYS);
    r
}
/// The alternate with one field changed (`Value::Null` removes it).
fn alt_with(key: &str, v: Value) -> Value {
    let mut a = good_alt();
    if v.is_null() {
        a.as_object_mut().unwrap().remove(key);
    } else {
        a[key] = v;
    }
    a
}
fn refused_for(alt: Value, words: &str) {
    let g = golden_with(json!([alt]));
    assert!(g.alternatives.is_empty(), "this alternate must be refused ({words}): {:?}", g.alternatives);
    assert_eq!(g.refused.len(), 1);
    assert!(g.refused[0].contains(words), "expected '{words}', got: {}", g.refused[0]);
    // and a run equal to it is a finding, as if the alternate were not there
    let (_, v, fam) = compare_run_family(&g, &alt_runs(&g), 8);
    assert!(v != "same" && fam.is_none(), "{words}");
}

#[test]
fn a74_altgold_a_run_equal_to_the_main_answer_names_no_class() {
    let g = golden_with(json!([good_alt()]));
    assert_eq!((g.alternatives.len(), g.refused.len()), (1, 0), "{:?}", g.refused);
    let (cmps, v, fam) = compare_run_family(&g, &main_runs(&g), 8);
    assert_eq!((v, cmps.len(), fam.is_none()), ("same", 2, true));
}

#[test]
fn a74_altgold_a_run_equal_to_the_alternate_is_the_accepted_answer_for_its_class() {
    let g = golden_with(json!([good_alt()]));
    let runs = alt_runs(&g);
    // the main answer alone calls it a difference
    let (c, v) = compare_run(&g, &runs, 8);
    assert_eq!((v, c[0].first_divergence, c[0].gap), ("diverges late", Some(6), Some(0.03)));
    let (cmps, v, fam) = compare_run_family(&g, &runs, 8);
    assert_eq!((v, cmps.len()), ("same", 2), "both prompts are compared: the listed one with the alternate, the other with the main answer");
    assert!(cmps.iter().all(|c| c.same && c.run_tokens == 8));
    let a = fam.expect("the alternate is named");
    assert_eq!((a.family.as_str(), a.threshold), ("ARM64", 0.05));
    let words = family_words(a);
    assert!(words.starts_with("same as the accepted answer for ARM64 ("), "{words}");
    for part in ["Linux ARM64 and macOS Apple Silicon", "validate-models run 34, 2026-12-30", "below 0.05", "flips between two close choices"] {
        assert!(words.contains(part), "the report must say '{part}': {words}");
    }
}

#[test]
fn a74_altgold_a_run_that_matches_neither_stays_a_finding() {
    let g = golden_with(json!([good_alt()]));
    let finding = |runs: &[(String, Vec<Tok>)], what: &str| {
        let (_, v, fam) = compare_run_family(&g, runs, 8);
        assert!(v != "same" && fam.is_none(), "{what}: {v}");
    };
    // a third token at the same place
    let mut r = alt_runs(&g);
    r[0].1[6].k = "q6".into();
    finding(&r, "another token at 6");
    // the alternate on 'capital', but 'code' (which the alternate does not list) is not the main answer
    let mut r = alt_runs(&g);
    r[1].1[2].k = "deadbeef".into();
    finding(&r, "a prompt the alternate does not list must equal the main answer");
    // the alternate up to its last token: exact tokens, not a prefix
    let mut r = alt_runs(&g);
    r[0].1[7].k = "w7".into();
    finding(&r, "the last token differs from the alternate");
    let mut r = alt_runs(&g);
    r[0].1.truncate(7);
    finding(&r, "a shorter run");
    // only one of the two prompts was run: a missing prompt is not a match
    let (c, v) = compare_run(&g, &alt_runs(&g)[..1], 8);
    assert_eq!((c.len(), v), (1, "diverges late"));
    let (c, v, fam) = compare_run_family(&g, &alt_runs(&g)[..1], 8);
    assert_eq!((c.len(), v, fam.map(|a| a.family.as_str())), (1, "same", Some("ARM64")), "one prompt run, and it is the alternate's");
}

#[test]
fn a74_altgold_an_alternate_without_its_note_is_refused() {
    refused_for(alt_with("note", Value::Null), "no note");
    refused_for(alt_with("note", json!("   ")), "no note");
    refused_for(alt_with("note", json!(7)), "no note");
}

#[test]
fn a74_altgold_an_alternate_without_machines_or_source_or_class_is_refused() {
    refused_for(alt_with("machines", Value::Null), "which machines");
    refused_for(alt_with("source", Value::Null), "which machines");
    refused_for(alt_with("source", json!("")), "which machines");
    refused_for(alt_with("family", Value::Null), "class of machines");
    let g = golden_with(json!([alt_with("family", Value::Null)]));
    assert!(g.refused[0].starts_with("(no family): "), "{}", g.refused[0]);
}

#[test]
fn a74_altgold_the_threshold_is_stated_and_cannot_be_large() {
    assert_eq!(ALT_THRESHOLD_MAX, 0.5);
    refused_for(alt_with("threshold", json!(0.6)), "threshold");
    for bad in [Value::Null, json!(0), json!(-0.05), json!("0.05"), json!(50)] {
        refused_for(alt_with("threshold", bad), "threshold");
    }
    // at the limit it is taken; a threshold below the real gap (0.03) refuses the alternate
    assert_eq!(golden_with(json!([alt_with("threshold", json!(0.5))])).alternatives.len(), 1);
    refused_for(alt_with("threshold", json!(0.03)), "gap of 0.0300");
    assert_eq!(golden_with(json!([alt_with("threshold", json!(0.0301))])).alternatives.len(), 1);
}

#[test]
fn a74_altgold_an_alternate_must_leave_the_main_answer_at_a_near_tie() {
    let with = |tokens: Value| alt_with("prompts", json!([{ "id": "capital", "tokens": tokens }]));
    // the second choice of token 3 is 4.99 below the first: not a tie of any kind
    refused_for(with(json!(["c0", "c1", "c2", "cx3", "z4"])), "gap of 4.9900");
    // a token the main answer does not list among its choices: the gap cannot be read
    refused_for(with(json!(["c0", "c1", "c2", "c3", "c4", "c5", "nowhere", "z7"])), "cannot be read");
    // the answer only ends earlier
    refused_for(with(json!(["c0", "c1", "c2", "c3", "c4"])), "cannot be read");
    // its own numbers say the main token was far ABOVE the one it emitted: a sampler decision, not a tie
    let own = json!(["c0", "c1", "c2", "c3", "c4", "c5", ["cx6", -3.0, [["c6", -0.5], ["cx6", -3.0]]], "z7"]);
    refused_for(with(own), "gap of -2.5000");
    // not an alternate at all
    refused_for(with(json!(["c0", "c1", "c2", "c3", "c4", "c5", "c6", "c7"])), "equals the main answer");
    refused_for(alt_with("prompts", json!([])), "lists no prompt");
    refused_for(alt_with("prompts", Value::Null), "lists no prompt");
    refused_for(alt_with("prompts", json!([{ "id": "poem", "tokens": ALT_KEYS }])), "not a prompt of this file");
    refused_for(alt_with("prompts", json!([{ "id": "capital", "tokens": ALT_KEYS }, { "id": "capital", "tokens": ALT_KEYS }])), "listed twice");
    refused_for(with(json!([])), "no tokens");
}

#[test]
fn a74_altgold_whole_entries_and_a_second_alternate() {
    // the entries of the golden files instead of keys: the gap is the smaller of the two sides (0.02 here, 0.03 in the main answer)
    let own = json!(["c0", "c1", "c2", "c3", "c4", "c5", ["cx6", -0.01, [["cx6", -0.01], ["c6", -0.03]]], "z7"]);
    let whole = alt_with("prompts", json!([{ "id": "capital", "tokens": own }]));
    assert_eq!(golden_with(json!([alt_with("threshold", json!(0.025))])).alternatives.len(), 0, "keys only: the gap is the main answer's 0.03");
    let mut tight = whole.clone();
    tight["threshold"] = json!(0.025);
    assert_eq!(golden_with(json!([tight])).alternatives.len(), 1, "its own numbers give 0.02");
    // two classes: the run is matched with the one it equals, and a refused one beside them changes nothing
    let mut other = good_alt();
    other["family"] = json!("x86 without AVX2");
    other["prompts"] = json!([{ "id": "code", "tokens": ["d0", "d1", "d2", "d3", "d4", "d5", "dx6", "y7"] }]);
    let g = golden_with(json!([whole, alt_with("note", Value::Null), other]));
    assert_eq!((g.alternatives.len(), g.refused.len()), (2, 1));
    let (_, v, fam) = compare_run_family(&g, &alt_runs(&g), 8);
    assert_eq!((v, fam.map(|a| a.family.as_str())), ("same", Some("ARM64")));
    let mut r = main_runs(&g);
    r[1].1 = run(&["d0", "d1", "d2", "d3", "d4", "d5", "dx6", "y7"]);
    let (_, v, fam) = compare_run_family(&g, &r, 8);
    assert_eq!((v, fam.map(|a| a.family.as_str())), ("same", Some("x86 without AVX2")));
    // both prompts flipped at once is neither class
    r[0].1 = run(&ALT_KEYS);
    let (_, v, fam) = compare_run_family(&g, &r, 8);
    assert!(v != "same" && fam.is_none());
}

#[test]
fn a74_altgold_every_recorded_golden_has_only_valid_alternates() {
    assert_eq!(all().len(), RAW.len(), "every embedded golden parses");
    // (no count is asked: a file recorded again with the plain first choice, round a76, has no alternate until one is derived again)
    for g in all() {
        assert!(g.refused.is_empty(), "{}: {:?}", g.label, g.refused);
        for a in &g.alternatives {
            assert!(alt_problems(&g.prompts, a).is_empty());
            assert!(!a.note.is_empty() && !a.machines.is_empty() && !a.source.is_empty() && a.threshold <= ALT_THRESHOLD_MAX, "{} / {}", g.label, a.family);
        }
    }
}
