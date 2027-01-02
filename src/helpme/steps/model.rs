//! Step 2: one model, on the own engine, CPU only: load, the 3 fixed prompts against the golden, a repeat run, speed, the memory
//! check around unloading. Everything is asked through the program's own `/v1` over loopback, as an editor would.

use std::path::PathBuf;

use sha2::{Digest, Sha256};

use super::{a75_plant, clip, is_stop, median, run_settings, speed_hooks as hooks, speed_prompt, Ctx, ENGINE_TIMEOUT};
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
    /// the 3 fixed prompts, as the goldens ask them: the plain first choice at every token (`golden::plain_request`, round a76)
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

/// What the engine's kernels really use in THIS process, as the engine itself says it (`crate::native::kernel_state_lines`: fixed words about
/// the NEON mode, the rearranged kernels, the NEON attention and Apple's library; never a path, a key or a name). The lines that say nothing
/// on this computer ("not applicable") and the two the machine block already has (the switches of the environment) are left out.
///
/// Why this and not the engine's start lines, as the step "Fastest settings" prints them: there every measurement is a child process whose
/// log is a file, here the model is loaded in the program itself and its lines go to the program's own error stream, which the battery cannot
/// read. And a child started only to read its lines would not explain the numbers of this step: what the engine chooses by the clock (the
/// number of threads on two kinds of cores, Apple's library or its own kernels) differed from one process to the next in the report of a
/// real Apple M5, and a kernel switched off by an EARLIER model stays off in this process only.
pub fn engine_state() -> Vec<String> {
    kept_state(crate::native::kernel_state_lines())
}

/// At most this many lines of the engine after each model.
const STATE_MAX: usize = 8;

pub fn kept_state(lines: Vec<String>) -> Vec<String> {
    const DROP: [&str; 4] = ["not applicable", "not on this system", "Diagnostic switches", "Experimental ARM switches"];
    lines.into_iter().filter(|l| !DROP.iter().any(|d| l.contains(d))).map(|l| clip(&l, 240)).take(STATE_MAX).collect()
}

/// Reads the engine's lines after a model ran against the ones before it was loaded: the lines for the report and, when one of them says
/// that a kernel is switched off, fell back or runs the scalar code (`hooks::slow_path`), the words of the finding. A line is known again by
/// its words before the first colon.
pub fn engine_verdict(before: &[String], after: &[String]) -> (Vec<String>, Option<String>) {
    fn key(l: &str) -> &str {
        l.split(':').next().unwrap_or("")
    }
    let mut lines = vec![];
    let mut slow: Vec<String> = vec![];
    for l in after {
        let was = before.iter().find(|b| key(b.as_str()) == key(l.as_str()));
        lines.push(match was {
            // only a kernel that went from the fast code to the slow one (or back) is shown with its line of before: a line that holds
            // times or a choice of this load differs from model to model by itself
            Some(b) if hooks::slow_path(b) != hooks::slow_path(l) => format!("engine after this model ran: {l} [before it was loaded: {b}]"),
            _ => format!("engine after this model ran: {l}"),
        });
        if hooks::slow_path(l) && !a75_plant(6) {
            // off now and on before: it happened while this very model ran
            let during = was.is_some_and(|b| !hooks::slow_path(b)) && !a75_plant(8);
            slow.push(if during {
                format!("{l} (it happened while THIS model ran: its first answers came from the fast code and the later ones from the slower one)")
            } else {
                format!("{l} (it was so before this model was loaded: an earlier model of this battery, or a switch of the environment)")
            });
        }
    }
    let finding = (!slow.is_empty()).then(|| format!("a kernel of the engine is on its slower path in this process: {}. The speed numbers of this model are those of the slower path", slow.join("; ")));
    (lines, finding)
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
    let engine_before = engine_state();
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

    // ---- the 3 fixed prompts, asked the way the goldens are recorded: the plain first choice at every token (no penalty before the pick)
    let mut runs: Vec<(String, Vec<Tok>)> = vec![];
    let mut prompt_tokens: Vec<(String, Option<u64>)> = vec![];
    for p in &fixed.prompts {
        match ctx.chat(&me, &p.text, fixed.n_tokens, fixed.top_logprobs, Some(golden::plain_request())).await {
            Ok(c) => {
                j.item("models", Status::Pass, &format!("prompt '{}'", p.id), &format!("{} tokens, {} prompt tokens, digest {}, starts: \"{}\"", c.tokens.len(), c.prompt_tokens.map_or("?".to_string(), |x| x.to_string()), golden::digest_of(&c.tokens), clip(&c.content, 40)), g);
                // asked for the plain first choice, every token must be the top of its own list: one that is not means the setting did not
                // reach the sampler, and nothing below could be compared with a recording
                if let Some(n) = golden::not_first_choice(&c.tokens) {
                    j.item("models", Status::Finding, &format!("plain first choice, prompt '{}'", p.id), &format!("token {n} of the answer is not the first of its own list of choices although the request switched every penalty off: the comparison with the golden below is not the one the recording was made for"), g);
                }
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
        // a file recorded with the other sampler setting is a state of its own: never a difference, never compared
        Some(gd) if golden::old_recording(gd).is_some() => {
            j.item("models", Status::Skipped, "golden comparison", &golden::old_recording(gd).unwrap_or_default(), g);
            out.verdict = golden::OLD_RECORDING.into();
        }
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
                        // the same run as keys only, on lines short enough to survive the cut of a CI notice (`node tools/ci-models.js alt`
                        // takes them, one `--keys` per line); the 12 characters after `keys` name the golden file
                        for l in golden::keys_lines(&gd.sha256, &c.prompt_id, toks) {
                            j.line("models", &l);
                        }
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
        match ctx.chat(&me, text, fixed.n_tokens, fixed.top_logprobs, Some(golden::plain_request())).await {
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

    // ---- what the engine's kernels really use now (a75): a kernel that a runtime check switched off, or that fell back, explains a speed
    // that nothing else in this block explains, and stays so for every model after this one
    let (engine_lines, slow) = engine_verdict(&engine_before, &engine_state());
    for l in &engine_lines {
        j.line("models", &format!("{}: {l}", m.name));
    }
    match slow {
        Some(d) => j.item("models", Status::Finding, "engine kernels", &d, g),
        None if !engine_lines.is_empty() => j.item("models", Status::Pass, "engine kernels", "after this model ran the engine names no kernel that is switched off or on a slower path in this process (its lines are among the lines of this model above)", g),
        None => {}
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
    // a finding needs growth across the unloads of this battery, not a level above what the model before this one left (a75)
    let (st, d) = {
        let mut lv = j.mem.lock().unwrap_or_else(|e| e.into_inner());
        super::memory::after_unload(&mut lv, allowed, (rss_before, rss_30), fp_before.zip(fp_30), cfg!(target_os = "macos"))
    };
    j.item("models", st, "memory after unload", &d, g);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn lines(v: &[&str]) -> Vec<String> {
        v.iter().map(|s| s.to_string()).collect()
    }

    const MODE: &str = "NEON kernel mode in use: dotprod (sdot)";
    const ON: &str = "NEON attention (f16 KV cache) in use: yes";
    const OFF: &str = "NEON attention (f16 KV cache) in use: no: switched off for this process by the runtime check (the scalar attention runs)";

    /// Fails with `BURITI_PLANT_A75_HM=6`.
    #[test]
    fn a75_hm_a_kernel_switched_off_makes_the_block_of_the_model_a_finding() {
        let (out, finding) = engine_verdict(&lines(&[MODE, ON]), &lines(&[MODE, OFF]));
        assert_eq!(out.len(), 2);
        assert_eq!(out[0], format!("engine after this model ran: {MODE}"));
        assert!(out[1].contains(OFF) && out[1].contains(&format!("[before it was loaded: {ON}]")), "{out:?}");
        let f = finding.expect("a switch-off is a finding");
        assert!(f.contains("switched off") && f.contains("The speed numbers of this model are those of the slower path"), "{f}");
        // the words of the other ways a kernel can be the slow one
        for l in ["NEON attention (f16 KV cache) in use: no (the scalar attention runs)", "Some kernel: fell back to the generic code"] {
            assert!(engine_verdict(&[], &lines(&[l])).1.is_some(), "{l}");
        }
        // nothing switched off: the lines and no finding
        let (out, finding) = engine_verdict(&lines(&[MODE, ON]), &lines(&[MODE, ON]));
        assert!(finding.is_none() && out.len() == 2 && !out.iter().any(|l| l.contains("before it was loaded")), "{out:?}");
        assert_eq!(engine_verdict(&[], &[]), (vec![], None));
    }

    /// Fails with `BURITI_PLANT_A75_HM=8`.
    #[test]
    fn a75_hm_the_model_during_which_a_kernel_went_off_is_told_from_the_ones_after_it() {
        let f = engine_verdict(&lines(&[ON]), &lines(&[OFF])).1.unwrap();
        assert!(f.contains("it happened while THIS model ran") && !f.contains("it was so before"), "{f}");
        let f = engine_verdict(&lines(&[OFF]), &lines(&[OFF])).1.unwrap();
        assert!(f.contains("it was so before this model was loaded") && !f.contains("while THIS model ran"), "{f}");
    }

    /// The report holds the engine's fixed words only: the lines that say nothing here and the switches of the environment are not repeated.
    #[test]
    fn a75_hm_only_the_lines_that_say_something_are_kept() {
        let all = lines(&[
            MODE,
            "Repacked Q4_K/Q6_K kernels in use: sdot",
            "Experimental ARM switches: prefetch 0 blocks",
            ON,
            "Prompt reading through Accelerate: chosen for each model when it loads",
            "Diagnostic switches set in the environment: BURITI_SOMETHING=1",
        ]);
        assert_eq!(kept_state(all), lines(&[MODE, "Repacked Q4_K/Q6_K kernels in use: sdot", ON, "Prompt reading through Accelerate: chosen for each model when it loads"]));
        let x86 = lines(&["NEON kernels: not applicable (this is not an ARM64 CPU)", "NEON attention: not applicable (this is not an ARM64 CPU)", "Prompt reading through Accelerate: not on this system", "Diagnostic switches set in the environment: none"]);
        assert!(kept_state(x86).is_empty());
        assert!(kept_state((0..20).map(|i| format!("line {i}: x")).collect()).len() <= STATE_MAX);
        // what the engine of this very process says is short and names no switch of the environment
        for l in engine_state() {
            assert!(l.chars().count() <= 240 && !l.contains("BURITI_HOME") && !l.contains("Diagnostic switches"), "{l}");
        }
    }
}

