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
    pub prompts: Vec<GPrompt>,
    /// Complete runs of the same file on another numerical family (the float summation order of the non-AVX2 paths); see `compare_run_family`.
    pub alternatives: Vec<Alt>,
}

/// A second accepted result of the same file: every prompt, as recorded on another numerical family.
#[derive(Clone, Debug)]
pub struct Alt {
    pub family: String,
    pub note: String,
    pub prompts: Vec<GPrompt>,
}

#[derive(Clone, Debug)]
pub struct FixedPrompt {
    pub id: String,
    pub text: String,
}

pub struct Fixed {
    pub n_tokens: u32,
    pub top_logprobs: u32,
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
            prompts: v["prompts"].as_array().map(|a| a.iter().map(|p| FixedPrompt { id: p["id"].as_str().unwrap_or("").to_string(), text: p["text"].as_str().unwrap_or("").to_string() }).collect()).unwrap_or_default(),
        }
    })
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
                        .map(|t| Tok {
                            k: t[0].as_str().unwrap_or("").to_string(),
                            lp: t[1].as_f64().unwrap_or(0.0),
                            top: t[2].as_array().map(|x| x.iter().map(|e| (e[0].as_str().unwrap_or("").to_string(), e[1].as_f64().unwrap_or(0.0))).collect()).unwrap_or_default(),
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
    let alternatives = v["alternatives"]
        .as_array()
        .map(|a| a.iter().filter_map(|x| Some(Alt { family: x["family"].as_str()?.to_string(), note: x["note"].as_str().unwrap_or("").to_string(), prompts: parse_prompts(&x["prompts"])? })).collect())
        .unwrap_or_default();
    Some(Golden {
        label: m["label"].as_str()?.to_string(),
        file: m["file"].as_str().unwrap_or("").to_string(),
        size: m["size"].as_u64()?,
        sha256: m["sha256"].as_str()?.to_string(),
        platform: v["recorded"]["platform"].as_str().unwrap_or("").to_string(),
        date: v["recorded"]["date"].as_str().unwrap_or("").to_string(),
        prompts,
        alternatives,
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

/// Like `compare_run`, and when the main golden does not match it tries the alternatives of the file: a run that equals one of them on EVERY
/// prompt is `same` and the alternative is returned (2026-12-25: Linux ARM64 and macOS flip a near-tie of Qwen3 0.6B that x86 AVX2 does not).
/// A run that equals none of them keeps the verdict of the main golden, so a real regression is still a finding.
pub fn compare_run_family<'a>(golden: &'a Golden, runs: &[(String, Vec<Tok>)], n_tokens: usize) -> (Vec<PromptCmp>, &'static str, Option<&'a Alt>) {
    let (cmps, v) = compare_run(golden, runs, n_tokens);
    if v == "same" || cmps.is_empty() || plant_family(1) {
        return (cmps, v, None);
    }
    for alt in &golden.alternatives {
        let (c2, v2) = compare_prompts(&alt.prompts, runs, n_tokens);
        // every prompt of the run must be covered by the alternative, or a missing prompt would count as a match
        if v2 == "same" && !c2.is_empty() && c2.len() == cmps.len() {
            return (c2, v2, Some(alt));
        }
    }
    (cmps, v, None)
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
