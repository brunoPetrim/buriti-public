//! Step 5: the comparison with llama.cpp, only when the user ticked it.
//!
//! The package is the one the program's own engine manager downloads (digest-checked, only now that the user agreed); it is started by
//! the same manager, on loopback, one model at a time. Per model with an own-engine answer: the number of tokens of the chat prompt (the
//! template through `/apply-template`, then `/tokenize`), the three greedy continuations against the own engine's, and the speed.
//! Both engines run plain greedy here (`repeat_penalty` 1, `top_k` 1) because the own engine's chat path adds a repeat penalty by default.
//! The speed is measured one engine after the other (one model resident at a time), not interleaved: the report says so.

use std::time::Duration;

use serde_json::json;

use super::{clip, is_stop, median, model::ModelRef, model::Outcome, run_settings, same_threads, speed_prompt, Ctx, Target, ENGINE_TIMEOUT, SHORT_TIMEOUT};
use crate::{
    config::Settings,
    helpme::{golden, report::Status},
};

const NO_CACHE: &str = "cache_prompt";

/// Downloads the llama.cpp package when it is missing (only called when the user ticked the comparison). `Ok(false)` = stopped.
pub(super) async fn ensure_package(ctx: &Ctx) -> Result<bool, String> {
    let j = &ctx.job;
    if ctx.st.paths.engine_binary().is_file() {
        return Ok(true);
    }
    j.set_state("downloading");
    j.log("The llama.cpp package is not installed: downloading it (SHA-256 checked by the program's own download code)");
    ctx.st.downloads.start_engine(ctx.st.paths.clone(), "cpu".to_string())?;
    let mut last_log = std::time::Instant::now();
    loop {
        if let Some(p) = ctx.st.downloads.list().into_iter().find(|p| p.id == "engine") {
            match p.state {
                "done" => break,
                "error" => return Err(p.message.map(|m| crate::errcode::english(&m)).unwrap_or_else(|| "the download failed".into())),
                _ => {
                    if last_log.elapsed() > Duration::from_secs(10) {
                        j.log(&format!("llama.cpp package: {} of {} MB", p.done / 1_048_576, p.total / 1_048_576));
                        last_log = std::time::Instant::now();
                    }
                }
            }
        }
        if j.sleep(Duration::from_secs(1)).await {
            ctx.st.downloads.cancel("engine");
            return Ok(false);
        }
    }
    j.set_state("running");
    if !ctx.st.paths.engine_binary().is_file() {
        return Err("the package was downloaded but llama-server was not found in it".to_string());
    }
    Ok(true)
}

/// Files whose chat prompt differs from llama.cpp's ON PURPOSE, by the start of the file name: why the chat comparison says nothing about them.
/// MobileLLaMA has no chat template in the file: llama.cpp falls back to ChatML and the own engine writes the Vicuna format of the model card (the
/// plain-text tokens and the logits were compared apart). A real Mac reported 12 more prompt tokens and three different answers for it.
fn other_chat_format(file: &str) -> Option<&'static str> {
    let f = file.to_ascii_lowercase();
    (f.starts_with("mobilellama") && !super::memory::plant(12)).then_some("the file has no chat template: llama.cpp falls back to ChatML and the own engine writes the Vicuna format of the model card, on purpose, so the two chat prompts are different texts")
}

pub async fn run(ctx: &Ctx, done: &[(ModelRef, Outcome)], saved: &Settings) {
    let j = &ctx.job;
    j.step("llama", "Comparison with llama.cpp");
    // it runs again for each of the bigger models: the method is said once
    let again = !j.is_empty("llama");
    j.touch("llama");
    ctx.stop_engine().await;
    match ensure_package(ctx).await {
        Ok(true) => {}
        Ok(false) => return,
        Err(e) => {
            j.item("llama", Status::Fail, "llama.cpp package", &clip(&e, 300), None);
            return;
        }
    }
    if !again {
        j.line("llama", "Method: both engines run plain greedy (repeat penalty 1, top_k 1) with the same prompts; the speed is measured one engine after the other (one model in memory at a time), NOT interleaved: the computer may have warmed up in between.");
    }
    let threads = same_threads(saved.threads);
    if !again {
        j.line("llama", &format!("Speed, both engines: {threads} threads; 3 prompts of the same text, each starting with its own number, so that only the first tokens of the chat template can come from a cache (llama.cpp is also asked for none); prefill = prompt tokens / time to the first piece of text (template and tokenizing included); generation = from the first to the last piece of text. The own engine keeps its default speculative decoding (prompt lookup), which can change its generation speed."));
    }
    if !done.iter().any(|(_, o)| o.loaded && !o.neutral.is_empty()) {
        // found in the first report of a Mac with only an MLX folder: the section showed the method and nothing else
        j.item("llama", Status::Skipped, "comparison with llama.cpp", "no GGUF model was tested in this battery, and the comparison runs only on GGUF models (an MLX folder is not compared with llama.cpp): tick a GGUF model as well", None);
        return;
    }
    let fixed = golden::fixed();
    let mut first = !again;
    for (m, own) in done.iter().filter(|(_, o)| o.loaded && !o.neutral.is_empty()) {
        if j.stopped() {
            return;
        }
        let g = Some(m.name.as_str());
        j.step("llama", &format!("llama.cpp with {}", m.name));
        let mut s = run_settings(saved, "llama", "cpu", &m.setting_model, &m.setting_path);
        s.engine_port = crate::config::free_local_port(18090);
        s.ctx_size = 2048;
        s.threads = threads;
        match ctx.start_model(s, ENGINE_TIMEOUT).await {
            Ok(secs) => j.item("llama", Status::Pass, "llama.cpp loads the model", &format!("ready in {secs:.1} s"), g),
            Err(e) if is_stop(&e) => return,
            Err(e) => {
                j.item("llama", Status::Finding, "llama.cpp loads the model", &format!("llama.cpp could not run this model: {}", clip(&e, 240)), g);
                ctx.stop_engine().await;
                continue;
            }
        }
        // NET-02: llama-server runs on a random port with its own `--api-key`: both come from the engine object, not from the settings
        let Some((port, secret)) = crate::server::active(&ctx.st).await.child_endpoint() else {
            j.item("llama", Status::Skipped, "llama.cpp answers its own routes", "the engine did not say where llama-server listens", g);
            ctx.stop_engine().await;
            continue;
        };
        let t = Target { base: format!("http://127.0.0.1:{port}"), key: Some(secret) };
        if first {
            first = false;
            if let Ok(r) = ctx.get(&t, "/props", SHORT_TIMEOUT).await {
                if let Some(b) = r.json.as_ref().and_then(|v| v["build_info"].as_str()) {
                    j.line("llama", &format!("llama.cpp build: {}", clip(b, 80)));
                }
            }
        }
        let neutral = super::model::neutral_sampler();
        let mut extra = neutral.clone();
        extra[NO_CACHE] = json!(false);
        let known = other_chat_format(&m.name);
        if let Some(why) = known {
            j.item("llama", Status::Skipped, "chat prompt and greedy continuation", &format!("not comparable: {why}"), g);
        }
        for p in fixed.prompts.iter().filter(|_| known.is_none()) {
            let Some((_, own_toks, own_prompt)) = own.neutral.iter().find(|(id, _, _)| id == &p.id) else { continue };
            let mut same_prompt = true;
            // the chat prompt: template, then token count
            let tpl = ctx.post(&t, "/apply-template", json!({ "messages": [{ "role": "user", "content": p.text }] }), SHORT_TIMEOUT).await;
            match tpl {
                Ok(r) if r.status == 200 => {
                    let prompt = r.json.as_ref().and_then(|v| v["prompt"].as_str()).unwrap_or("").to_string();
                    match ctx.post(&t, "/tokenize", json!({ "content": prompt, "add_special": true, "parse_special": true }), SHORT_TIMEOUT).await {
                        Ok(tk) if tk.status == 200 => {
                            let n = tk.json.as_ref().and_then(|v| v["tokens"].as_array()).map(|a| a.len() as u64);
                            match (n, own_prompt) {
                                (Some(a), Some(b)) if a == *b => j.item("llama", Status::Pass, &format!("chat prompt tokens, '{}'", p.id), &format!("{a} tokens in both engines (a count; the ids themselves are compared by the CI tool, not here)"), g),
                                (Some(a), Some(b)) => {
                                    same_prompt = false;
                                    j.item("llama", Status::Finding, &format!("chat prompt tokens, '{}'", p.id), &format!("llama.cpp counts {a} tokens, the own engine {b}: the two engines write the chat prompt of this model in different ways"), g)
                                }
                                _ => j.item("llama", Status::Skipped, &format!("chat prompt tokens, '{}'", p.id), "a count was not available", g),
                            }
                        }
                        Ok(tk) => j.item("llama", Status::Skipped, &format!("chat prompt tokens, '{}'", p.id), &format!("/tokenize answered {}", tk.status), g),
                        Err(e) if is_stop(&e) => return,
                        Err(e) => j.item("llama", Status::Skipped, &format!("chat prompt tokens, '{}'", p.id), &clip(&e, 160), g),
                    }
                }
                Ok(r) => j.item("llama", Status::Skipped, &format!("chat prompt tokens, '{}'", p.id), &format!("/apply-template answered {}", r.status), g),
                Err(e) if is_stop(&e) => return,
                Err(e) => j.item("llama", Status::Skipped, &format!("chat prompt tokens, '{}'", p.id), &clip(&e, 160), g),
            }
            // the continuation
            if !same_prompt {
                j.item("llama", Status::Skipped, &format!("greedy continuation, '{}'", p.id), "not compared: the two prompts are different, so the answers say nothing", g);
                continue;
            }
            match ctx.chat(&t, &p.text, fixed.n_tokens, fixed.top_logprobs, Some(extra.clone())).await {
                Ok(c) => {
                    let cmp = golden::compare_tokens(&p.id, own_toks, &c.tokens);
                    match cmp.first_divergence {
                        None => j.item("llama", Status::Pass, &format!("greedy continuation, '{}'", p.id), &format!("the same {} tokens (largest log-probability difference before the end {:.4})", cmp.run_tokens, cmp.max_abs_dlogprob_before), g),
                        // the common part is identical and only the length differs: say so, with both lengths, instead of "differs at token N of N"
                        // llama.cpp also reports the end-of-turn token as one more token (seen on 2026-12-23: 7 against 8 on answers that end by themselves, the
                        // first 7 identical): one extra token at the end of an otherwise identical answer is the same answer
                        Some(n) if n == cmp.golden_tokens && cmp.run_tokens == cmp.golden_tokens + 1 => j.item(
                            "llama",
                            Status::Pass,
                            &format!("greedy continuation, '{}'", p.id),
                            &format!("the same {n} tokens (llama.cpp also counts the end-of-turn token, one more; largest log-probability difference before the end {:.4})", cmp.max_abs_dlogprob_before),
                            g,
                        ),
                        Some(n) if n == cmp.golden_tokens.min(cmp.run_tokens) && cmp.golden_tokens != cmp.run_tokens => j.item(
                            "llama",
                            Status::Finding,
                            &format!("greedy continuation, '{}'", p.id),
                            &format!("the first {n} tokens are the same, then one engine stops: the own engine gave {} tokens, llama.cpp {} (the end-of-turn token may be counted by one of them)", cmp.golden_tokens, cmp.run_tokens),
                            g,
                        ),
                        Some(n) => j.item(
                            "llama",
                            Status::Finding,
                            &format!("greedy continuation, '{}'", p.id),
                            &format!("differs at token {n} of {}{}; first token {}; log-probability gap between the two choices {}, largest difference before it {:.4}", cmp.golden_tokens.min(cmp.run_tokens), if cmp.near_tie { " (a near-tie: float summation order can flip it)" } else { "" }, if n == 0 { "DIFFERENT" } else { "the same" }, cmp.gap.map_or("unknown (not among the first choices)".to_string(), |g| format!("{g:.4}")), cmp.max_abs_dlogprob_before),
                            g,
                        ),
                    }
                }
                Err(e) if is_stop(&e) => return,
                Err(e) => j.item("llama", Status::Skipped, &format!("greedy continuation, '{}'", p.id), &clip(&e, 200), g),
            }
        }
        // speed, 3 rounds
        let (mut pre, mut gen) = (vec![], vec![]);
        for round in 0..3 {
            let prompt = speed_prompt(round);
            match ctx.speed_round(&t, &prompt, 48, Some(json!({ NO_CACHE: false }))).await {
                Ok(sp) => {
                    pre.extend(sp.prefill_tps());
                    gen.extend(sp.gen_tps());
                }
                Err(e) if is_stop(&e) => return,
                Err(e) => j.line("llama", &format!("{}: llama.cpp speed round {} failed: {}", m.name, round + 1, clip(&e, 160))),
            }
        }
        let ratio = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(x), Some(y)) if y > 0.0 => format!("{:.0}%", x / y * 100.0),
            _ => "?".to_string(),
        };
        let (lp, lg) = (median(pre), median(gen));
        match (lp, lg) {
            (Some(p), Some(q)) => j.item(
                "llama",
                Status::Pass,
                "speed (noisy)",
                &format!(
                    "llama.cpp prefill {p:.1} tok/s, generation {q:.1} tok/s; own engine earlier: prefill {}, generation {}; own as a share of llama.cpp: prefill {}, generation {} (medians of 3 rounds, {threads} threads each, one engine after the other: NOT a benchmark)",
                    own.prefill_tps.map_or("?".to_string(), |x| format!("{x:.1}")),
                    own.gen_tps.map_or("?".to_string(), |x| format!("{x:.1}")),
                    ratio(own.prefill_tps, Some(p)),
                    ratio(own.gen_tps, Some(q))
                ),
                g,
            ),
            _ => j.item("llama", Status::Finding, "speed (noisy)", "could not measure the llama.cpp speed", g),
        }
        ctx.stop_engine().await;
    }
}

#[cfg(test)]
mod a72_tests {
    use super::*;

    /// Fails with `BURITI_PLANT_A68_CHECKS=12`.
    #[test]
    fn a_file_without_a_chat_template_is_not_compared_in_chat() {
        assert!(other_chat_format("MobileLLaMA-1.4B-Chat.Q4_K_M.gguf").is_some());
        assert!(other_chat_format("mobilellama-2.7b-chat.Q4_K_M.gguf").is_some());
        assert!(other_chat_format("Llama-3.2-1B-Instruct-Q4_K_M.gguf").is_none());
        assert!(other_chat_format("tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf").is_none());
        // the two catalog files of that family are the ones named
        let n = crate::catalog::CATALOG.iter().filter(|c| other_chat_format(c.file).is_some()).count();
        assert_eq!(n, 2, "MobileLLaMA 1.4B and 2.7B");
    }
}
