//! The goldens of `tools/fixtures/models/` and the comparison of a battery run with them: a Rust port of `compareTokens` / `compareRun` of
//! `tools/ci-models.js` (D161), so the installed program gives the same verdict words as the CI report: same / diverges late / diverges early.
//!
//! A golden is the greedy continuation (24 tokens, the 3 prompts of `prompts.json`) of one model FILE (identified by its SHA-256) recorded
//! on the owner's Windows x86-64 machine. A token is identified by the first 8 hex characters of the SHA-256 of its BYTES. A mismatch is a
//! FINDING, never a failure: float summation order can differ between CPUs.

use std::sync::OnceLock;

use serde_json::Value;
use sha2::{Digest, Sha256};

use super::golden_table::RAW;

pub const PROMPTS_JSON: &str = include_str!("../../tools/fixtures/models/prompts.json");
/// Log-probability gap below which two candidates are a near-tie (float summation order can flip them).
const NEAR_TIE: f64 = 0.05;
const TOP: usize = 5;

/// The sampler setting of a recording (round a76). `plain`: the plain first choice at every token, asked with the request fields of
/// `prompts.json` (`sampler_request`: no repeat, frequency or presence penalty). The chat default of the own engine applies a repeat penalty
/// of 1.05 over the last 64 tokens (prompt included) BEFORE the pick even at temperature 0, so an answer recorded with it can emit a token
/// that is not the raw first choice; the log-probabilities of the files are always the raw ones. A file that does not name its setting is
/// an old recording (`default`).
pub const SAMPLER_PLAIN: &str = "plain";
pub const SAMPLER_OLD: &str = "default";
/// The verdict of a file that was recorded with the other setting: a named state, never a difference.
pub const OLD_RECORDING: &str = "recorded with the old setting, not compared";
/// No line of keys of the report is longer than this (the short report of a CI job keeps 160 characters of a line of the model sections).
pub const KEYS_LINE_MAX: usize = 150;
const KEYS_PER_LINE: usize = 12;

#[derive(Clone, Debug)]
pub struct Tok {
    pub k: String,
    pub lp: f64,
    pub top: Vec<(String, f64)>,
}

#[derive(Clone, Debug)]
pub struct GPrompt {
    pub id: String,
    pub prompt_tokens: Option<u64>,
    pub tokens: Vec<Tok>,
}

#[derive(Clone, Debug)]
pub struct Golden {
    pub label: String,
    pub file: String,
    pub size: u64,
    pub sha256: String,
    pub platform: String,
    pub date: String,
    /// `SAMPLER_PLAIN` or `SAMPLER_OLD`: the sampler setting the answer was recorded with (`settings.sampler` of the file)
    pub sampler: String,
    pub prompts: Vec<GPrompt>,
    /// Other accepted answers of the same file, one per class of machines (the float summation order of the non-AVX2 paths, ARM64...); see
    /// `compare_run_family`. Only the ones that passed `alt_problems` are here.
    pub alternatives: Vec<Alt>,
    /// The alternates of the file that were REFUSED (no note, no machines, no source, a gap that is not below the stated threshold...):
    /// "<family>: <why>". They are never compared with a run.
    pub refused: Vec<String>,
}

/// Another accepted answer of the same file, for one class of machines (round a74 made the note and its facts mandatory).
/// It is EXACT tokens, never a tolerance. `prompts` holds the prompts that differ from the main answer; a prompt it does not list must
/// equal the main answer. A token is its key alone or the whole entry of the golden files.
#[derive(Clone, Debug)]
pub struct Alt {
    /// the class of machines, as the report prints it: "same as the accepted answer for ARM64"
    pub family: String,
    /// why it is accepted, in words
    pub note: String,
    /// which machines gave it
    pub machines: String,
    /// the run id or the date of the report it was taken from
    pub source: String,
    /// at the first token where it leaves the main answer, the log-probability gap between the two choices must be below this
    pub threshold: f64,
    pub prompts: Vec<GPrompt>,
}

/// No alternate may state a threshold above this: beyond it the two choices are not close in any sense.
pub const ALT_THRESHOLD_MAX: f64 = 0.5;

#[derive(Clone, Debug)]
pub struct FixedPrompt {
    pub id: String,
    pub text: String,
}

pub struct Fixed {
    pub n_tokens: u32,
    pub top_logprobs: u32,
    /// the sampler setting every golden request of this program asks for (`sampler` of `prompts.json`)
    pub sampler: String,
    /// the request fields of that setting (`sampler_request` of `prompts.json`), merged into the body of the chat request
    pub request: Value,
    pub prompts: Vec<FixedPrompt>,
}

/// The 3 fixed prompts (`prompts.json`).
pub fn fixed() -> &'static Fixed {
    static F: OnceLock<Fixed> = OnceLock::new();
    F.get_or_init(|| {
        let v: Value = serde_json::from_str(PROMPTS_JSON).expect("prompts.json is valid");
        Fixed {
            n_tokens: v["n_tokens"].as_u64().unwrap_or(24) as u32,
            top_logprobs: v["top_logprobs"].as_u64().unwrap_or(5) as u32,
            sampler: v["sampler"].as_str().unwrap_or(SAMPLER_OLD).to_string(),
            request: if v["sampler_request"].is_object() { v["sampler_request"].clone() } else { Value::Object(Default::default()) },
            prompts: v["prompts"].as_array().map(|a| a.iter().map(|p| FixedPrompt { id: p["id"].as_str().unwrap_or("").to_string(), text: p["text"].as_str().unwrap_or("").to_string() }).collect()).unwrap_or_default(),
        }
    })
}

/// The request fields that ask for the plain first choice: what the recorder (`tools/models-run.js`), `validate-models` and this battery all
/// send with the 3 fixed prompts, read from the one `prompts.json`. Merge it into the chat body (`Ctx::chat`, the `extra` argument).
pub fn plain_request() -> Value {
    let mut v = fixed().request.clone();
    if a76_gold_plant(2) {
        if let Some(o) = v.as_object_mut() {
            o.remove("repeat_penalty");
        }
    }
    v
}

/// `Some(words)` when the file was recorded with another sampler setting than the one this program asks for: it is NOT compared (the two
/// answers can differ without any defect), and the words say so. `None` = compare.
pub fn old_recording(g: &Golden) -> Option<String> {
    if g.sampler == fixed().sampler || a76_gold_plant(1) {
        return None;
    }
    Some(format!(
        "{OLD_RECORDING}: the answer of this file was recorded on {} with the sampler setting '{}' (the chat default, a repeat penalty of 1.05 before the pick) and this program asks for '{}' (the plain first choice at every token); the two can differ without any defect, so nothing is compared until the file is recorded again",
        g.date,
        g.sampler,
        fixed().sampler
    ))
}

/// The first token of an answer that is NOT its own first choice (the emitted token is below the top of its own list of raw choices), if
/// any. With the plain setting there is none; two choices with the same rounded number are a tie and pass. A token without a list passes.
pub fn not_first_choice(toks: &[Tok]) -> Option<usize> {
    if a76_gold_plant(5) {
        return None;
    }
    toks.iter().position(|t| t.top.first().is_some_and(|top| top.0 != t.k && top.1 > t.lp))
}

/// The keys of a run as SHORT lines, `keys <first 12 of the file's SHA-256> <prompt> <part>/<parts>: k,k,...`: no line is longer than
/// `KEYS_LINE_MAX`, so the cut of a CI notice never takes a key away. `node tools/ci-models.js alt` takes the parts in order (one `--keys` each).
pub fn keys_lines(sha: &str, prompt_id: &str, toks: &[Tok]) -> Vec<String> {
    let keys: Vec<&str> = toks.iter().map(|t| t.k.as_str()).collect();
    let per = if a76_gold_plant(3) { keys.len().max(1) } else { KEYS_PER_LINE };
    let parts = keys.len().div_ceil(per).max(1);
    let tag: String = sha.chars().take(12).collect();
    keys.chunks(per).enumerate().map(|(i, c)| format!("keys {tag} {prompt_id} {}/{parts}: {}", i + 1, c.join(","))).collect()
}

fn parse_prompts(list: &Value) -> Option<Vec<GPrompt>> {
    Some(list
        .as_array()?
        .iter()
        .map(|p| GPrompt {
            id: p["id"].as_str().unwrap_or("").to_string(),
            prompt_tokens: p["prompt_tokens"].as_u64(),
            tokens: p["tokens"]
                .as_array()
                .map(|a| {
                    a.iter()
                        .map(|t| match t.as_str() {
                            // the key alone (an alternate taken from a report that only lists the keys): no number to compare
                            Some(k) => Tok { k: k.to_string(), lp: f64::NAN, top: vec![] },
                            None => Tok {
                                k: t[0].as_str().unwrap_or("").to_string(),
                                lp: t[1].as_f64().unwrap_or(0.0),
                                top: t[2].as_array().map(|x| x.iter().map(|e| (e[0].as_str().unwrap_or("").to_string(), e[1].as_f64().unwrap_or(0.0))).collect()).unwrap_or_default(),
                            },
                        })
                        .collect()
                })
                .unwrap_or_default(),
        })
        .collect())
}

fn parse(v: &Value) -> Option<Golden> {
    let m = &v["model"];
    let prompts = parse_prompts(&v["prompts"])?;
    let sampler = if v["settings"]["sampler"].as_str() == Some(SAMPLER_PLAIN) { SAMPLER_PLAIN } else { SAMPLER_OLD };
    let (mut alternatives, mut refused) = (vec![], vec![]);
    for x in v["alternatives"].as_array().map(|a| a.as_slice()).unwrap_or(&[]) {
        let s = |k: &str| x[k].as_str().unwrap_or("").trim().to_string();
        let alt = Alt { family: s("family"), note: s("note"), machines: s("machines"), source: s("source"), threshold: x["threshold"].as_f64().unwrap_or(f64::NAN), prompts: parse_prompts(&x["prompts"]).unwrap_or_default() };
        // an alternate is exact tokens of ONE sampler setting: in a file recorded with the plain first choice, one that does not say it was
        // taken the same way is a leftover of the old recording (`tools/ci-models.js adopt` moves those to `stale_alternatives`)
        let stale = sampler == SAMPLER_PLAIN && x["sampler"].as_str() != Some(SAMPLER_PLAIN) && !a76_gold_plant(4);
        let first = if stale { Some("it was taken with the old sampler setting and the main answer was recorded again with the plain first choice".to_string()) } else { alt_problems(&prompts, &alt).into_iter().next() };
        match first {
            None => alternatives.push(alt),
            Some(why) => refused.push(format!("{}: {why}", if alt.family.is_empty() { "(no family)" } else { alt.family.as_str() })),
        }
    }
    Some(Golden {
        label: m["label"].as_str()?.to_string(),
        file: m["file"].as_str().unwrap_or("").to_string(),
        size: m["size"].as_u64()?,
        sha256: m["sha256"].as_str()?.to_string(),
        platform: v["recorded"]["platform"].as_str().unwrap_or("").to_string(),
        date: v["recorded"]["date"].as_str().unwrap_or("").to_string(),
        sampler: sampler.to_string(),
        prompts,
        alternatives,
        refused,
    })
}

/// Every embedded golden.
pub fn all() -> &'static [Golden] {
    static G: OnceLock<Vec<Golden>> = OnceLock::new();
    G.get_or_init(|| RAW.iter().filter_map(|(_, body)| serde_json::from_str::<Value>(body).ok().and_then(|v| parse(&v))).collect())
}

pub fn by_sha(sha: &str) -> Option<&'static Golden> {
    let s = sha.to_ascii_lowercase();
    all().iter().find(|g| g.sha256 == s)
}

/// The goldens a file of this size could be (a cheap pre-check: the SHA-256 of a multi-GB file is computed only when the size matches).
pub fn by_size(size: u64) -> Vec<&'static Golden> {
    all().iter().filter(|g| g.size == size).collect()
}

// ------------------------------------------------------------------------------------------------ tokens of a run

fn r4(x: f64) -> f64 {
    (x * 10000.0).round() / 10000.0
}

/// First 8 hex characters of the SHA-256 of the token bytes (the identity used by the goldens).
pub fn key_of(bytes: &[u8]) -> String {
    let h = Sha256::digest(bytes);
    h.iter().take(4).map(|b| format!("{b:02x}")).collect()
}

fn bytes_of(e: &Value) -> Vec<u8> {
    match e["bytes"].as_array() {
        Some(a) => a.iter().filter_map(|b| b.as_u64().map(|x| x as u8)).collect(),
        None => e["token"].as_str().unwrap_or("").as_bytes().to_vec(),
    }
}

/// One `choices[0]` of a `/v1/chat/completions` answer with `logprobs` -> compact tokens. Empty when the answer has none.
pub fn tokens_of_choice(choice: &Value) -> Vec<Tok> {
    let Some(content) = choice["logprobs"]["content"].as_array() else { return vec![] };
    content
        .iter()
        .map(|e| Tok {
            k: key_of(&bytes_of(e)),
            lp: r4(e["logprob"].as_f64().unwrap_or(0.0)),
            top: e["top_logprobs"].as_array().map(|a| a.iter().take(TOP).map(|t| (key_of(&bytes_of(t)), r4(t["logprob"].as_f64().unwrap_or(0.0)))).collect()).unwrap_or_default(),
        })
        .collect()
}

/// A short identity of the whole continuation.
pub fn digest_of(tokens: &[Tok]) -> String {
    let joined = tokens.iter().map(|t| t.k.as_str()).collect::<Vec<_>>().join(",");
    Sha256::digest(joined.as_bytes()).iter().take(8).map(|b| format!("{b:02x}")).collect()
}

// ------------------------------------------------------------------------------------------------ comparison

#[derive(Clone, Debug, PartialEq)]
pub struct PromptCmp {
    pub prompt_id: String,
    pub same: bool,
    pub golden_tokens: usize,
    pub run_tokens: usize,
    pub first_divergence: Option<usize>,
    pub max_abs_dlogprob_before: f64,
    pub near_tie: bool,
    pub sampler_adjusted: bool,
    /// At the first different token: the two tokens (golden, run) and the smallest log-probability gap between them as each side saw it
    /// (`None` when neither side lists the other in its top). Lets a report tell a near-tie from a real error without a second run.
    pub diverged_tokens: Option<(String, String)>,
    pub gap: Option<f64>,
    /// Where the log-probability drift before the divergence was largest (token index), so a drift that grows can be told from noise.
    pub max_drift_at: Option<usize>,
}

/// The tokens of a run in the layout of the golden files: `[[key, logprob, [[key, logprob], ...]], ...]`, numbers to 4 places.
pub fn run_json(toks: &[Tok]) -> String {
    let r = |x: f64| (x * 1e4).round() / 1e4;
    let v: Vec<serde_json::Value> = toks.iter().map(|t| serde_json::json!([t.k, r(t.lp), t.top.iter().map(|(k, lp)| serde_json::json!([k, r(*lp)])).collect::<Vec<_>>()])).collect();
    serde_json::Value::Array(v).to_string()
}

/// One golden prompt against the run of the same prompt (the first different token, the drift of the log-probabilities before it).
pub fn compare_tokens(id: &str, g: &[Tok], r: &[Tok]) -> PromptCmp {
    let n = g.len().min(r.len());
    let mut div = None;
    let mut maxd = 0.0f64;
    let mut max_at = None;
    for i in 0..n {
        if g[i].k != r[i].k {
            div = Some(i);
            break;
        }
        let d = (g[i].lp - r[i].lp).abs();
        if d > maxd {
            maxd = d;
            max_at = Some(i);
        }
    }
    if div.is_none() && g.len() != r.len() {
        div = Some(n);
    }
    let (mut near_tie, mut sampler_adjusted) = (false, false);
    let (mut diverged_tokens, mut gap_out) = (None, None);
    if let Some(d) = div {
        if let (Some(ge), Some(re)) = (g.get(d), r.get(d)) {
            let gap = |a: &Tok, other: &Tok| a.top.iter().position(|t| t.0 == other.k).map(|rank| a.lp - a.top[rank].1);
            let gaps: Vec<f64> = [gap(ge, re), gap(re, ge)].into_iter().flatten().collect();
            diverged_tokens = Some((ge.k.clone(), re.k.clone()));
            if let Some(g) = gaps.into_iter().reduce(f64::min) {
                gap_out = Some(r4(g));
                // negative: one side emitted a token that is not the top of its own raw distribution (a sampler decision, not a near-tie)
                sampler_adjusted = g < 0.0;
                near_tie = g >= 0.0 && g < NEAR_TIE;
            }
        }
    }
    PromptCmp { prompt_id: id.to_string(), same: div.is_none(), golden_tokens: g.len(), run_tokens: r.len(), first_divergence: div, max_abs_dlogprob_before: r4(maxd), near_tie, sampler_adjusted, diverged_tokens, gap: gap_out, max_drift_at: max_at }
}

/// The words of the CI report: `same`, `diverges late` (the first divergence is in the second half of the continuation), `diverges early`.
pub fn verdict(cmps: &[PromptCmp], n_tokens: usize) -> &'static str {
    let diverged: Vec<&PromptCmp> = cmps.iter().filter(|p| p.first_divergence.is_some()).collect();
    if diverged.is_empty() {
        return "same";
    }
    let first = diverged.iter().filter_map(|p| p.first_divergence).min().unwrap_or(0);
    let len = diverged.iter().map(|p| p.golden_tokens.min(p.run_tokens)).filter(|l| *l > 0).min().unwrap_or(n_tokens).min(n_tokens);
    if first >= len.div_ceil(2) {
        "diverges late"
    } else {
        "diverges early"
    }
}

/// A run (prompt id -> tokens) against a golden: the per-prompt comparisons and the verdict. Prompts the golden lacks are left out.
pub fn compare_run(golden: &Golden, runs: &[(String, Vec<Tok>)], n_tokens: usize) -> (Vec<PromptCmp>, &'static str) {
    let cmps: Vec<PromptCmp> = runs.iter().filter_map(|(id, toks)| golden.prompts.iter().find(|p| &p.id == id).map(|gp| compare_tokens(id, &gp.tokens, toks))).collect();
    let v = verdict(&cmps, n_tokens);
    (cmps, v)
}

/// What is wrong with an alternate of a golden whose main answer is `main` (empty = it may be used). The rules (round a74):
/// a family, a note, the machines and the source are all there; the threshold is a number above 0 and not above `ALT_THRESHOLD_MAX`;
/// every prompt it lists is a prompt of the file, once, with tokens; at least one differs from the main answer; and where one differs,
/// both answers have a token at that place and the log-probability gap between the two choices (the smaller of what each side recorded,
/// as in `compare_tokens`) is known, not negative (a negative gap is a sampler decision, not a tie) and below the threshold.
pub fn alt_problems(main: &[GPrompt], alt: &Alt) -> Vec<String> {
    let mut bad = vec![];
    if alt.family.is_empty() {
        bad.push("it does not name its class of machines (family)".to_string());
    }
    if alt.note.is_empty() && !plant_alt(1) {
        bad.push("it has no note that says why it is accepted".to_string());
    }
    if (alt.machines.is_empty() || alt.source.is_empty()) && !plant_alt(2) {
        bad.push("it does not say which machines gave it (machines) and in which run or on which day (source)".to_string());
    }
    if !(alt.threshold > 0.0 && alt.threshold <= ALT_THRESHOLD_MAX) && !plant_alt(7) {
        bad.push(format!("its threshold must be a number above 0 and at most {ALT_THRESHOLD_MAX}"));
    }
    if alt.prompts.is_empty() {
        bad.push("it lists no prompt".to_string());
    }
    let mut differs = 0;
    for (i, p) in alt.prompts.iter().enumerate() {
        let Some(m) = main.iter().find(|m| m.id == p.id) else {
            bad.push(format!("prompt '{}' is not a prompt of this file", p.id));
            continue;
        };
        if alt.prompts[..i].iter().any(|q| q.id == p.id) {
            bad.push(format!("prompt '{}' is listed twice", p.id));
        }
        if p.tokens.is_empty() || p.tokens.iter().any(|t| t.k.is_empty()) {
            bad.push(format!("prompt '{}' has no tokens or an empty token", p.id));
            continue;
        }
        let c = compare_tokens(&p.id, &m.tokens, &p.tokens);
        if c.first_divergence.is_none() {
            continue;
        }
        differs += 1;
        if plant_alt(3) {
            continue;
        }
        match c.gap {
            Some(g) if g >= 0.0 && g < alt.threshold => {}
            Some(g) => bad.push(format!("prompt '{}' leaves the main answer at token {} with a gap of {g:.4}, which is not between 0 and its threshold {}", p.id, c.first_divergence.unwrap_or(0), alt.threshold)),
            None => bad.push(format!("prompt '{}' leaves the main answer at token {} and the gap between the two choices cannot be read (one answer ended there, or neither lists the other's token)", p.id, c.first_divergence.unwrap_or(0))),
        }
    }
    if differs == 0 && !alt.prompts.is_empty() && bad.is_empty() {
        bad.push("it equals the main answer on every prompt it lists".to_string());
    }
    bad
}

/// The prompts an alternate stands for: its own where it lists one, the main answer everywhere else.
fn alt_prompts(golden: &Golden, alt: &Alt) -> Vec<GPrompt> {
    golden.prompts.iter().filter_map(|m| alt.prompts.iter().find(|p| p.id == m.id).or(if plant_alt(4) { None } else { Some(m) }).cloned()).collect()
}

/// Like `compare_run`, and when the main golden does not match it tries the other accepted answers of the file: a run that equals one of
/// them token for token on EVERY prompt is `same` and the alternate is returned (2026-12-25: Linux ARM64 and macOS flip a near-tie of
/// Qwen3 0.6B that x86 AVX2 does not). A run that equals none of them keeps the verdict of the main golden, so a real regression is still a
/// finding. Never a tolerance: the gap rule of `alt_problems` decides which alternates exist, not which runs match them.
pub fn compare_run_family<'a>(golden: &'a Golden, runs: &[(String, Vec<Tok>)], n_tokens: usize) -> (Vec<PromptCmp>, &'static str, Option<&'a Alt>) {
    let (cmps, v) = compare_run(golden, runs, n_tokens);
    if v == "same" || cmps.is_empty() || plant_family(1) {
        return (cmps, v, None);
    }
    for alt in &golden.alternatives {
        let (c2, v2) = compare_prompts(&alt_prompts(golden, alt), runs, n_tokens);
        // every prompt of the run must be covered, or a missing prompt would count as a match
        if (v2 == "same" || (plant_alt(5) && v2 == "diverges late")) && !c2.is_empty() && (c2.len() == cmps.len() || plant_alt(4)) {
            return (c2, "same", Some(alt));
        }
    }
    (cmps, v, None)
}

/// The words of the report for a run that equals an alternate: which class of machines, where it came from and why it is accepted.
pub fn family_words(alt: &Alt) -> String {
    if plant_alt(6) {
        return "same as the golden".to_string();
    }
    format!("same as the accepted answer for {} (machines: {}; from: {}; where it leaves the main answer the gap between the two choices is below {}; {})", alt.family, alt.machines, alt.source, alt.threshold, alt.note)
}

fn compare_prompts(prompts: &[GPrompt], runs: &[(String, Vec<Tok>)], n_tokens: usize) -> (Vec<PromptCmp>, &'static str) {
    let cmps: Vec<PromptCmp> = runs.iter().filter_map(|(id, toks)| prompts.iter().find(|p| &p.id == id).map(|gp| compare_tokens(id, &gp.tokens, toks))).collect();
    let v = verdict(&cmps, n_tokens);
    (cmps, v)
}

/// Test-only, `BURITI_PLANT_A56_FAMILY=1`: ignore the alternatives (the behaviour before the second family existed). Never true outside tests.
fn plant_family(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A56_FAMILY").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Test-only, `BURITI_PLANT_A74_ALTGOLD=<n>`: 1 an alternate without a note is used, 2 one without machines or source is used, 3 the gap
/// where it leaves the main answer is not checked, 4 a prompt the alternate does not list counts as matching, 5 a run that leaves the
/// alternate in its second half still matches it, 6 the report does not name the class of machines, 7 any threshold is taken.
fn plant_alt(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A74_ALTGOLD").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Test-only, `BURITI_PLANT_A76_GOLD=<n>` (read once per process): 1 a file recorded with the old sampler setting is compared anyway, 2 the
/// request does not switch the repeat penalty off, 3 the keys of a run go on one long line, 4 an alternate taken with the old setting is used
/// in a file recorded with the plain first choice, 5 a token that is not its own first choice is not seen.
fn a76_gold_plant(n: u32) -> bool {
    #[cfg(test)]
    {
        static P: OnceLock<Option<u32>> = OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A76_GOLD").ok().and_then(|v| v.parse::<u32>().ok())) == Some(n)
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

#[cfg(test)]
#[path = "golden_alt_tests.rs"]
mod alt_tests;

#[cfg(test)]
#[path = "golden_plain_tests.rs"]
mod plain_tests;
