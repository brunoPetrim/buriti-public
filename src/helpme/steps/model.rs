//! Step 2: one model, on the own engine, CPU only: load, the 3 fixed prompts against the golden, a repeat run, speed, the memory
//! check around unloading. Everything is asked through the program's own `/v1` over loopback, as an editor would.

use std::path::PathBuf;

use sha2::{Digest, Sha256};

use super::{clip, is_stop, median, run_settings, speed_prompt, Ctx, ENGINE_TIMEOUT};
use crate::{
    config::Settings,
    helpme::{
        golden::{self, Golden, Tok},
        report::Status,
    },
};

/// A model the battery tests: where it is and how the settings name it.
#[derive(Clone, Debug)]
pub struct ModelRef {
    pub id: String,
    /// file name (what the report shows)
    pub name: String,
    pub path: PathBuf,
    pub size: u64,
    /// the `model` / `model_path` settings that select it
    pub setting_model: String,
    pub setting_path: String,
    /// the SHA-256 when the catalog gave one (a download): no need to hash the file
    pub sha: Option<String>,
}

/// What the later steps (GPU, llama.cpp) need from a model's run.
#[derive(Clone, Debug, Default)]
pub struct Outcome {
    pub loaded: bool,
    pub stopped: bool,
    /// the 3 fixed prompts, as the goldens ask them
    pub runs: Vec<(String, Vec<Tok>)>,
    /// the same prompts with neutral greedy settings (only when the llama.cpp comparison is on): id, tokens, prompt tokens
    pub neutral: Vec<(String, Vec<Tok>, Option<u64>)>,
    pub prefill_tps: Option<f64>,
    pub gen_tps: Option<f64>,
    pub verdict: String,
    /// the own engine said this model has no tool calling (what the "tool round trip" shows as "not applicable"): a completion model, or a chat
    /// template without tools. The agent step never takes such a model.
    pub no_tools: bool,
}

/// Sampler settings that make both engines plain greedy (the own engine's chat path adds a repeat penalty by default).
pub fn neutral_sampler() -> serde_json::Value {
    serde_json::json!({ "repeat_penalty": 1.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0 })
}

/// SHA-256 of a file, in a blocking thread, checking the stop flag between chunks. `None` = stopped or unreadable.
pub async fn sha256_of(ctx: &Ctx, path: PathBuf) -> Option<String> {
    let job = ctx.job.clone();
    tokio::task::spawn_blocking(move || {
        use std::io::Read;
        let mut f = std::fs::File::open(path).ok()?;
        let mut h = Sha256::new();
        let mut buf = vec![0u8; 4 << 20];
        loop {
            if job.stopped() {
                return None;
            }
            let n = f.read(&mut buf).ok()?;
            if n == 0 {
                break;
            }
            h.update(&buf[..n]);
        }
        Some(h.finalize().iter().map(|b| format!("{b:02x}")).collect::<String>())
    })
    .await
    .ok()
    .flatten()
}

/// The golden of this file, if there is one: by the catalog's hash, or by hashing the file when its size matches a golden's.
pub async fn find_golden(ctx: &Ctx, m: &ModelRef) -> Option<&'static Golden> {
    if let Some(s) = &m.sha {
        return golden::by_sha(s);
    }
    if golden::by_size(m.size).is_empty() {
        return None;
    }
    ctx.job.log(&format!("Checking {} against the recorded goldens (hashing the file)", m.name));
    let sha = sha256_of(ctx, m.path.clone()).await?;
    golden::by_sha(&sha)
}

pub async fn run_model(ctx: &Ctx, m: &ModelRef, first: bool, saved: &Settings) -> Outcome {
    let j = &ctx.job;
    let g = Some(m.name.as_str());
    let mut out = Outcome::default();
    j.step("models", &format!("Model {}", m.name));
    j.model_state(&m.name, "loading", "");
    let size_mb = m.size / 1_048_576;

    // never load what the memory verdict says does not fit
    let fc = crate::fit_api::context(&ctx.st, &crate::fit_api::Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let fit = fc.file_json(&m.path, &ctx.st.paths);
    let verdict = fit["verdict"].as_str().unwrap_or("unknown").to_string();
    if verdict == "no_fit" {
        j.item("models", Status::Skipped, "load", &format!("the memory check says this model does not fit this computer ({} MB needed, {} MB available): not loaded", fit["needed_mb"], fit["available_mb"]), g);
        j.model_state(&m.name, "skipped", "does not fit");
        out.verdict = "does not fit".into();
        return out;
    }
    j.line("models", &format!("{}: file {} MB, memory check: {}", m.name, size_mb, verdict));

    let golden = find_golden(ctx, m).await;
    if j.stopped() {
        out.stopped = true;
        return out;
    }

    // ---- load
    let s = run_settings(saved, "native", "cpu", &m.setting_model, &m.setting_path);
    let rss_before = ctx.rss_mb().await;
    let fp_before = super::memory::footprint_now_mb();
    let load_s = match ctx.start_model(s.clone(), ENGINE_TIMEOUT).await {
        Ok(x) => x,
        Err(e) if is_stop(&e) => {
            out.stopped = true;
            return out;
        }
        Err(e) => {
            j.item("models", Status::Fail, "load", &clip(&e, 300), g);
            j.model_state(&m.name, "failed", "load failed");
            out.verdict = "load failed".into();
            return out;
        }
    };
    if crate::fallback::active_kind(&ctx.st.engines, "native", &s) != "native" {
        j.item("models", Status::Finding, "load", "the own engine could not run this model and the program fell back to llama.cpp; the own-engine checks were skipped", g);
        ctx.stop_engine().await;
        j.model_state(&m.name, "skipped", "fell back to llama.cpp");
        out.verdict = "fell back to llama.cpp".into();
        return out;
    }
    out.loaded = true;
    let rss_load = ctx.rss_mb().await;
    j.item("models", Status::Pass, "load", &format!("ready in {load_s:.1} s (measured now, disk speed and cache included)"), g);
    // a72 (macOS on Apple Silicon): how this load reads its prompts, so that a golden finding below is read with the way in sight
    let mac_way = crate::native::model::macauto::report_line();
    if let Some(l) = &mac_way {
        j.line("models", &format!("{}: {l}", m.name));
    }
    j.model_state(&m.name, "testing", "");

    let me = ctx.me();
    let fixed = golden::fixed();
    let api_name = crate::openai::model_id(&s);

    // ---- the 3 fixed prompts
    let mut runs: Vec<(String, Vec<Tok>)> = vec![];
    let mut prompt_tokens: Vec<(String, Option<u64>)> = vec![];
    for p in &fixed.prompts {
        match ctx.chat(&me, &p.text, fixed.n_tokens, fixed.top_logprobs, None).await {
            Ok(c) => {
                j.item("models", Status::Pass, &format!("prompt '{}'", p.id), &format!("{} tokens, {} prompt tokens, digest {}, starts: \"{}\"", c.tokens.len(), c.prompt_tokens.map_or("?".to_string(), |x| x.to_string()), golden::digest_of(&c.tokens), clip(&c.content, 40)), g);
                prompt_tokens.push((p.id.clone(), c.prompt_tokens));
                runs.push((p.id.clone(), c.tokens));
            }
            Err(e) if is_stop(&e) => {
                out.stopped = true;
                ctx.stop_engine().await;
                return out;
            }
            Err(e) => j.item("models", Status::Fail, &format!("prompt '{}'", p.id), &clip(&e, 240), g),
        }
    }
    out.runs = runs.clone();

    // ---- against the golden
    match golden {
        Some(gd) if !runs.is_empty() => {
            let (cmps, verdict, family) = golden::compare_run_family(gd, &runs, fixed.n_tokens as usize);
            for c in &cmps {
                let (st, d) = match c.first_divergence {
                    None => (Status::Pass, format!("same {} tokens as the golden (largest log-probability drift before the end: {:.4})", c.run_tokens, c.max_abs_dlogprob_before)),
                    Some(n) => (
                        Status::Finding,
                        format!(
                            "differs from the golden at token {n} of {}{}{}",
                            c.golden_tokens.min(c.run_tokens),
                            c.gap.map_or(String::new(), |g| format!(" [log-probability gap between the two choices {g:.4}; largest drift before it {:.4}{}; golden token {:?}, run token {:?}]", c.max_abs_dlogprob_before, c.max_drift_at.map_or(String::new(), |p| format!(" at token {p}")), c.diverged_tokens.as_ref().map_or("", |t| t.0.as_str()), c.diverged_tokens.as_ref().map_or("", |t| t.1.as_str()))),
                            if c.sampler_adjusted { " (a sampler decision, not a near-tie)" } else if c.near_tie { " (a near-tie: float summation order can flip it)" } else { "" }
                        ),
                    ),
                };
                j.item("models", st, &format!("golden, prompt '{}'", c.prompt_id), &d, g);
                if c.first_divergence.is_some() {
                    if let Some((_, toks)) = runs.iter().find(|(id, _)| id == &c.prompt_id) {
                        // hashes and numbers only (no text of the answer): what `tools/fixtures/models/*.json` keeps for an accepted result
                        j.line("models", &format!("{}: run of prompt '{}', to record it as an accepted result: {}", m.name, c.prompt_id, golden::run_json(toks)));
                        // the same run as keys only: short enough to survive the cut of a CI notice (`node tools/ci-models.js alt` takes it)
                        j.line("models", &format!("{}: keys of prompt '{}' in this run: {}", m.name, c.prompt_id, toks.iter().map(|t| t.k.as_str()).collect::<Vec<_>>().join(",")));
                    }
                }
            }
            let st = if verdict == "same" { Status::Pass } else { Status::Finding };
            let detail = match family {
                Some(a) => format!("{}; the main golden was recorded on {} on {}", golden::family_words(a), gd.platform, gd.date),
                None => format!("{verdict} (golden recorded on {} on {} with the same file)", gd.platform, gd.date),
            };
            j.item("models", st, "golden comparison", &detail, g);
            if verdict != "same" && mac_way.as_deref().is_some_and(|l| l.starts_with(crate::native::model::macauto::LIBRARY_MARK)) {
                j.line("models", &format!("{}: for the finding above: this load sends a pass of the prompt to Apple's Accelerate library only from the number of tokens its line 'prompt on this Mac' gives (64 at the least); a prompt with fewer tokens (see the counts below) was read by the engine's own kernels, as when the golden was recorded, so the library is not the cause", m.name));
            }
            out.verdict = verdict.to_string();
            // the prompt token counts (tokenizer and chat template)
            let bad: Vec<String> = prompt_tokens
                .iter()
                .filter_map(|(id, n)| {
                    let want = gd.prompts.iter().find(|p| &p.id == id)?.prompt_tokens?;
                    (n.is_some() && *n != Some(want)).then(|| format!("'{id}': {} instead of {want}", n.unwrap_or(0)))
                })
                .collect();
            if bad.is_empty() {
                j.item("models", Status::Pass, "prompt token counts", "the chat prompt has the number of tokens the golden recorded", g);
            } else {
                j.item("models", Status::Finding, "prompt token counts", &format!("differ from the golden: {}", bad.join(", ")), g);
            }
        }
        Some(_) => j.item("models", Status::Skipped, "golden comparison", "no prompt produced tokens", g),
        None => {
            j.item("models", Status::Skipped, "golden comparison", "no golden is recorded for this file (not a failure; the repeat run below still checks determinism)", g);
            out.verdict = "no golden".into();
        }
    }

    // ---- a repeat run must be identical
    let mut same = 0;
    for (id, first_run) in &runs {
        let text = fixed.prompts.iter().find(|p| &p.id == id).map(|p| p.text.as_str()).unwrap_or("");
        match ctx.chat(&me, text, fixed.n_tokens, fixed.top_logprobs, None).await {
            Ok(c) if golden::digest_of(&c.tokens) == golden::digest_of(first_run) => same += 1,
            Ok(c) => {
                let cmp = golden::compare_tokens(id, first_run, &c.tokens);
                j.item("models", Status::Fail, &format!("repeat run '{id}'"), &format!("greedy answers differ between two identical requests (first difference at token {})", cmp.first_divergence.map_or(0, |x| x)), g);
            }
            Err(e) if is_stop(&e) => {
                out.stopped = true;
                ctx.stop_engine().await;
                return out;
            }
            Err(e) => j.item("models", Status::Fail, &format!("repeat run '{id}'"), &clip(&e, 200), g),
        }
    }
    if same == runs.len() && !runs.is_empty() {
        j.item("models", Status::Pass, "repeat run", "every prompt gave the identical continuation the second time", g);
    }

    // ---- one tool round trip (only for a model whose own engine reports tool support; the others show "not applicable")
    out.no_tools = !matches!(crate::server::active(&ctx.st).await.tool_support(), crate::tools::ToolSupport::Yes(_) | crate::tools::ToolSupport::Generic(_));
    if crate::helpme::tool_step::run(ctx, &me, g).await {
        out.stopped = true;
        ctx.stop_engine().await;
        return out;
    }

    // ---- neutral greedy answers for the comparison with llama.cpp
    if j.opts.llama {
        for p in &fixed.prompts {
            match ctx.chat(&me, &p.text, fixed.n_tokens, fixed.top_logprobs, Some(neutral_sampler())).await {
                Ok(c) => out.neutral.push((p.id.clone(), c.tokens, c.prompt_tokens)),
                Err(e) if is_stop(&e) => {
                    out.stopped = true;
                    ctx.stop_engine().await;
                    return out;
                }
                Err(e) => j.line("models", &format!("{}: the neutral greedy run of '{}' failed ({}); the llama.cpp comparison of this prompt is skipped", m.name, p.id, clip(&e, 120))),
            }
        }
    }

    // ---- speed: 3 rounds, median
    let (mut pre, mut gen) = (vec![], vec![]);
    for round in 0..3 {
        let prompt = speed_prompt(round);
        match ctx.speed_round(&me, &prompt, 48, None).await {
            Ok(sp) => {
                if let Some(x) = sp.prefill_tps() {
                    pre.push(x);
                }
                if let Some(x) = sp.gen_tps() {
                    gen.push(x);
                }
                j.line("models", &format!("{}: speed round {}: {} prompt tokens in {:.2} s to the first token, {}", m.name, round + 1, sp.prompt_tokens, sp.ttft_s, sp.round_line()));
            }
            Err(e) if is_stop(&e) => {
                out.stopped = true;
                ctx.stop_engine().await;
                return out;
            }
            Err(e) => j.line("models", &format!("{}: speed round {} failed: {}", m.name, round + 1, clip(&e, 160))),
        }
    }
    out.prefill_tps = median(pre.clone());
    out.gen_tps = median(gen.clone());
    match (out.prefill_tps, out.gen_tps) {
        (Some(p), Some(q)) => j.item("models", Status::Pass, "speed", &format!("prefill {p:.1} tok/s, generation {q:.1} tok/s (median of {} rounds; measured on this computer just now while it may be doing other things: NOT comparable with other machines)", gen.len().min(pre.len())), g),
        _ => j.item("models", Status::Finding, "speed", "could not measure (the answers were too short or the rounds failed)", g),
    }

    if first {
        j.item("models", Status::Skipped, "batch versus token-by-token identity", "not reachable through the program's API (it is a test of the source tree: `batch_equals_sequential`)", g);
        super::api::run(ctx, &api_name).await;
        if j.stopped() {
            out.stopped = true;
            ctx.stop_engine().await;
            return out;
        }
    }

    // ---- unload and the memory check
    j.step("models", &format!("Unloading {} and checking memory", m.name));
    ctx.stop_engine().await;
    let rss_unload = ctx.rss_mb().await;
    let waited_stop = j.sleep(crate::helpme::unload_wait(ctx.st.port)).await;
    let rss_30 = ctx.rss_mb().await;
    let fp_30 = super::memory::footprint_now_mb();
    j.line("models", &format!("{}: resident memory of the program: {rss_before} MB before load, {rss_load} MB after load, {rss_unload} MB right after unload, {rss_30} MB 30 s later", m.name));
    if let (Some(a), Some(b)) = (fp_before, fp_30) {
        j.line("models", &format!("{}: footprint of the program (phys_footprint): {a} MB before load, {b} MB 30 s after the unload", m.name));
    }
    if waited_stop {
        out.stopped = true;
        return out;
    }
    let allowed = (size_mb / 10).max(200);
    let left = rss_30.saturating_sub(rss_before);
    let (st, d) = super::memory::after_unload(left, allowed, fp_30.zip(fp_before).map(|(now, start)| now.saturating_sub(start)), cfg!(target_os = "macos"));
    j.item("models", st, "memory after unload", &d, g);
    out
}

