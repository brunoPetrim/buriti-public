//! Tests of the sampler setting of the recorded answers (round a76): the goldens are recorded, and asked for again, with the PLAIN FIRST
//! CHOICE at every token (no repeat, frequency or presence penalty), so two machines can only part where the raw gap is small.
//! `BURITI_PLANT_A76_GOLD=<n>` plants a defect in `golden.rs` (see `a76_gold_plant`); each one makes a test here fail.
use super::*;
use serde_json::json;

/// 8 tokens `<p>0`..`<p>7`, each its own first choice; the second choice is far below, except at token 6 (0.03 below).
fn prompt(id: &str, p: &str) -> Value {
    let toks: Vec<Value> = (0..8)
        .map(|i| {
            let second = if i == 6 { -0.04 } else { -5.0 };
            json!([format!("{p}{i}"), -0.01, [[format!("{p}{i}"), -0.01], [format!("{p}x{i}"), second]]])
        })
        .collect();
    json!({ "id": id, "prompt_tokens": 20, "tokens": toks })
}
/// A golden file; `sampler` = `None` leaves `settings.sampler` out, as every file recorded before round a76.
fn file(sampler: Option<&str>, alts: Value) -> Golden {
    let mut v = json!({
        "model": { "label": "t", "file": "t.gguf", "size": 1, "sha256": "00" },
        "recorded": { "platform": "win32/x64", "date": "2026-12-30" },
        "settings": { "n_tokens": 8, "temperature": 0 },
        "prompts": [prompt("capital", "c"), prompt("code", "d")],
        "alternatives": alts,
    });
    if let Some(s) = sampler {
        v["settings"]["sampler"] = json!(s);
    }
    parse(&v).expect("a golden")
}
fn alt(sampler: Option<&str>) -> Value {
    let mut a = json!({
        "family": "ARM64",
        "machines": "Linux ARM64 and macOS Apple Silicon",
        "source": "validate-models run 40, 2027-01-02",
        "note": "token 6 of 'capital' flips between two close choices with the NEON sum order",
        "threshold": 0.05,
        "prompts": [{ "id": "capital", "tokens": ["c0", "c1", "c2", "c3", "c4", "c5", "cx6", "z7"] }],
    });
    if let Some(s) = sampler {
        a["sampler"] = json!(s);
    }
    a
}

/// Fails with `BURITI_PLANT_A76_GOLD=2`. The fields come from `prompts.json` and are read by the REAL parser of the `/v1` route: the repeat
/// penalty is 1.0 (the only adjustment the chat path applies before the pick at temperature 0) and the other two penalties are 0.
#[test]
fn a76_gold_the_request_switches_every_penalty_off() {
    let f = fixed();
    assert_eq!(f.sampler, SAMPLER_PLAIN, "prompts.json names the setting");
    let o = crate::openai::parse_sampling(&plain_request());
    assert_eq!(o.repeat_penalty, Some(1.0), "without it the chat default of 1.05 stays");
    assert_eq!((o.frequency_penalty, o.presence_penalty), (Some(0.0), Some(0.0)));
    // nothing else rides along: the request is the three penalties
    let keys: Vec<String> = plain_request().as_object().map(|m| m.keys().cloned().collect()).unwrap_or_default();
    assert!(keys.len() <= 3 && keys.iter().all(|k| k.ends_with("_penalty")), "{keys:?}");
}

/// Fails with `BURITI_PLANT_A76_GOLD=1`.
#[test]
fn a76_gold_a_file_recorded_with_the_old_setting_is_a_named_state_and_is_not_compared() {
    let old = file(None, json!([]));
    assert_eq!(old.sampler, SAMPLER_OLD);
    let words = old_recording(&old).expect("an old recording is not compared");
    assert!(words.starts_with(OLD_RECORDING) && words.contains("2026-12-30") && words.contains("'default'") && words.contains("'plain'"), "{words}");
    assert!(!words.contains("differs") || words.contains("can differ without any defect"), "never worded as a difference: {words}");
    let also_old = file(Some("something else"), json!([]));
    assert!(old_recording(&also_old).is_some(), "only the exact word 'plain' is the plain setting");
    let new = file(Some(SAMPLER_PLAIN), json!([]));
    assert_eq!(new.sampler, SAMPLER_PLAIN);
    assert!(old_recording(&new).is_none());
    // the pure comparison is untouched: the state is decided before it
    let runs: Vec<(String, Vec<Tok>)> = new.prompts.iter().map(|p| (p.id.clone(), p.tokens.clone())).collect();
    assert_eq!(compare_run(&new, &runs, 8).1, "same");
}

/// Fails with `BURITI_PLANT_A76_GOLD=3`.
#[test]
fn a76_gold_the_keys_of_a_run_are_short_lines_that_no_notice_cuts() {
    let toks: Vec<Tok> = (0..24).map(|i| Tok { k: format!("{:08x}", 0x1000_0000u32 + i), lp: -0.1, top: vec![] }).collect();
    let sha = "74a4da8c9fdbcd15bd1f6d01d621410d31c6fc00986f5eb687824e7b93d7a9db";
    let lines = keys_lines(sha, "capital", &toks);
    assert_eq!(lines.len(), 2, "{lines:?}");
    for l in &lines {
        assert!(l.chars().count() <= KEYS_LINE_MAX, "{} characters: {l}", l.chars().count());
        assert!(l.starts_with("keys 74a4da8c9fdb capital "), "{l}");
    }
    assert!(lines[0].contains(" 1/2: ") && lines[1].contains(" 2/2: "), "{lines:?}");
    // put together again they are the 24 keys, in order
    let back: Vec<String> = lines.iter().flat_map(|l| l.split(": ").nth(1).unwrap_or("").split(',').map(str::to_string).collect::<Vec<_>>()).collect();
    assert_eq!(back, toks.iter().map(|t| t.k.clone()).collect::<Vec<_>>());
    // a short answer is one line, an empty one is none
    assert_eq!(keys_lines(sha, "pt", &toks[..5]).len(), 1);
    assert!(keys_lines(sha, "pt", &toks[..5])[0].contains(" 1/1: "));
    assert!(keys_lines(sha, "pt", &[]).is_empty());
}

/// Fails with `BURITI_PLANT_A76_GOLD=4`.
#[test]
fn a76_gold_an_alternate_of_the_old_setting_is_refused_in_a_file_recorded_again() {
    // an old file keeps its alternates as they were (the file itself is not compared)
    assert_eq!(file(None, json!([alt(None)])).alternatives.len(), 1);
    // a file recorded with the plain first choice: the leftover is refused with its reason, the one taken the same way is used
    let g = file(Some(SAMPLER_PLAIN), json!([alt(None)]));
    assert!(g.alternatives.is_empty(), "never compared with a run");
    assert_eq!(g.refused.len(), 1);
    assert!(g.refused[0].starts_with("ARM64: ") && g.refused[0].contains("old sampler setting"), "{:?}", g.refused);
    let g = file(Some(SAMPLER_PLAIN), json!([alt(Some(SAMPLER_PLAIN))]));
    assert_eq!((g.alternatives.len(), g.refused.len()), (1, 0));
    // and the rules of round a74 still apply to it
    let mut bad = alt(Some(SAMPLER_PLAIN));
    bad["threshold"] = json!(0.02);
    let g = file(Some(SAMPLER_PLAIN), json!([bad]));
    assert!(g.alternatives.is_empty() && g.refused[0].contains("gap"), "{:?}", g.refused);
}

/// Fails with `BURITI_PLANT_A76_GOLD=5`.
#[test]
fn a76_gold_a_token_below_its_own_first_choice_is_seen() {
    let t = |k: &str, lp: f64, top: &[(&str, f64)]| Tok { k: k.to_string(), lp, top: top.iter().map(|(a, b)| (a.to_string(), *b)).collect() };
    let fine = vec![t("a", -0.1, &[("a", -0.1), ("b", -2.5)]), t("c", -0.2, &[("c", -0.2), ("d", -1.9)])];
    assert_eq!(not_first_choice(&fine), None);
    // what a repeat penalty does: the emitted token is the SECOND of its own raw list
    let mut pen = fine.clone();
    pen.push(t("e", -1.4, &[("f", -0.3), ("e", -1.4)]));
    assert_eq!(not_first_choice(&pen), Some(2));
    // a tie of the rounded numbers is not a sampler decision, and a key-only token (an alternate) has nothing to check
    let tie = vec![t("e", -0.6931, &[("f", -0.6931), ("e", -0.6931)]), Tok { k: "x".into(), lp: f64::NAN, top: vec![] }];
    assert_eq!(not_first_choice(&tie), None);
}

/// Every embedded file that SAYS it was recorded with the plain first choice must show it: each token is the top of its own raw list.
/// (A file of the old setting is not checked; the list of such files is printed by `node tools/ci-models.js sampler`.)
#[test]
fn a76_gold_every_file_marked_plain_holds_only_first_choices() {
    for g in all() {
        if g.sampler != SAMPLER_PLAIN {
            continue;
        }
        for p in &g.prompts {
            assert_eq!(not_first_choice(&p.tokens), None, "{} prompt '{}': marked plain, but a token is not its own first choice", g.label, p.id);
        }
    }
}
