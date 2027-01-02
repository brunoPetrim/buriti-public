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

/// Files of the catalog that are base (completion) models without a chat template, by the start of the file name: only for when the header of the
/// file cannot be read. The 15B instruct file has a template and is compared. Since round a76 also the three base code models of D558 (DeepSeek Coder
/// 1.3B base, Granite 3B Code Base, CodeGemma 2B); the name `deepseek-coder-1.3b-base` does not match the DeepSeek-Coder-V2-Lite instruct file.
const BASE_FILES: [&str; 5] = ["starcoder2-3b", "starcoder2-7b", "deepseek-coder-1.3b-base", "granite-3b-code-base", "codegemma-2b"];
const NO_TEMPLATE: &str = "the file has no chat template: llama.cpp falls back to ChatML and the own engine writes the format it knows for this model, or the plain text, so the two chat prompts are different texts";

/// Does the file carry a chat template (`tokenizer.chat_template`, not empty)? `None` = the header could not be read.
fn has_chat_template(path: &std::path::Path) -> Option<bool> {
    let g = crate::native::gguf::Gguf::open_header(path).ok()?;
    Some(g.meta.get("tokenizer.chat_template").and_then(|v| v.as_str()).is_some_and(|t| !t.trim().is_empty()))
}

/// Why the chat comparison of a file says nothing, if so. The rule is the FACT, not the name: a file without a chat template is not compared in
/// chat (a real Apple M5 compared StarCoder2 3B, 35 prompt tokens in llama.cpp against 13, report of 2026-12-30). `template` is what the header of
/// the file says; without it the short list of names answers.
fn chat_skip(file: &str, template: Option<bool>) -> Option<&'static str> {
    if let Some(why) = other_chat_format(file) {
        return Some(why);
    }
    if super::memory::plant(14) {
        return None;
    }
    let f = file.to_ascii_lowercase();
    match template {
        Some(has) => (!has).then_some(NO_TEMPLATE),
        None => BASE_FILES.iter().any(|b| f.starts_with(b)).then_some(NO_TEMPLATE),
    }
}

/// Which processor BOTH engines use in one comparison.
#[derive(Clone, Copy, Debug, PartialEq)]
enum Side {
    Cpu,
    Gpu,
}

/// `-ngl` of llama-server for "every layer".
const ALL_LAYERS: u32 = 99;
/// GPU against GPU: at most this many models (the GPU step tests at most three families).
const GPU_MODELS: usize = 3;

impl Side {
    /// Put before the name of every row of the GPU side, so that no row can be read as the processor's.
    fn tag(self) -> &'static str {
        match self {
            Side::Cpu => "",
            Side::Gpu => "GPU against GPU: ",
        }
    }
}

/// The settings llama-server starts with: on the processor, or (GPU against GPU) with every layer on the GPU. That is the program's own
/// `gpu_layers` setting (`-ngl`), the one the settings page has: nothing new in the engine.
fn side_settings(saved: &Settings, m: &ModelRef, threads: u32, side: Side) -> Settings {
    let mut s = run_settings(saved, "llama", "cpu", &m.setting_model, &m.setting_path);
    s.ctx_size = 2048;
    s.threads = threads;
    s.gpu_layers = if side == Side::Gpu { ALL_LAYERS } else { 0 };
    s
}

/// Where the GPU against GPU rows run in this version: macOS only (its llama.cpp package has Metal). `Err` = the reason of the SKIPPED line.
fn gpu_side_allowed(macos: bool) -> Result<(), &'static str> {
    if macos || super::memory::plant(17) {
        Ok(())
    } else {
        Err("only on macOS in this version: the llama.cpp package installed on this system may have no GPU back end, and llama.cpp on the processor against the own engine on the GPU would say nothing")
    }
}

/// The speed row of one model. `own` = the own engine's medians (prefill, generation), measured earlier on the same side.
fn speed_text(side: Side, llama: (f64, f64), own: (Option<f64>, Option<f64>), threads: u32) -> String {
    let ratio = |a: Option<f64>, b: f64| match a {
        Some(x) if b > 0.0 => format!("{:.0}%", x / b * 100.0),
        _ => "?".to_string(),
    };
    let num = |x: Option<f64>| x.map_or("?".to_string(), |x| format!("{x:.1}"));
    let (p, q) = llama;
    match side {
        Side::Cpu => format!(
            "llama.cpp prefill {p:.1} tok/s, generation {q:.1} tok/s; own engine earlier: prefill {}, generation {}; own as a share of llama.cpp: prefill {}, generation {} (medians of 3 rounds, {threads} threads each, one engine after the other: NOT a benchmark)",
            num(own.0),
            num(own.1),
            ratio(own.0, p),
            ratio(own.1, q)
        ),
        Side::Gpu => format!(
            "GPU against GPU: llama.cpp with every layer on the GPU (-ngl {ALL_LAYERS}) prefill {p:.1} tok/s, generation {q:.1} tok/s; own engine with the whole model on the GPU, earlier (GPU step): prefill {}, generation {}; own as a share of llama.cpp: prefill {}, generation {} (medians of 3 rounds, noisy, one engine after the other: NOT a benchmark)",
            num(own.0),
            num(own.1),
            ratio(own.0, p),
            ratio(own.1, q)
        ),
    }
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
    let mut first = !again;
    for (m, own) in done.iter().filter(|(_, o)| o.loaded && !o.neutral.is_empty()) {
        if j.stopped() || one(ctx, m, own, saved, threads, Side::Cpu, &mut first).await {
            return;
        }
    }
    // once in a battery, after the models of the first call (the later calls are the bigger models, which the GPU step did not test)
    if !again {
        gpu_rows(ctx, done, saved, threads).await;
    }
}

/// GPU against GPU (a73, ROADMAP 170 h): for the models the GPU step ran WHOLE on the GPU, llama-server again with every layer on the GPU against
/// the answers and the speed the GPU step took from the own engine. Only with "GPU tests" ticked, and only on macOS in this version.
async fn gpu_rows(ctx: &Ctx, done: &[(ModelRef, Outcome)], saved: &Settings, threads: u32) {
    let j = &ctx.job;
    const NAME: &str = "GPU against GPU";
    if !j.opts.gpu || j.stopped() {
        return; // not asked for: nothing is said
    }
    if let Err(why) = gpu_side_allowed(cfg!(target_os = "macos")) {
        j.item("llama", Status::Skipped, NAME, why, None);
        return;
    }
    let runs = super::gpu::whole_runs();
    let pairs: Vec<(&ModelRef, &Outcome)> = runs.iter().filter(|(_, o)| !o.neutral.is_empty()).filter_map(|(name, o)| done.iter().find(|(m, _)| &m.name == name).map(|(m, _)| (m, o))).take(GPU_MODELS).collect();
    if pairs.is_empty() {
        j.item("llama", Status::Skipped, NAME, "the GPU step ran no model whole on the GPU in this battery (or its plain greedy answers are missing), so there is nothing of the own engine to compare", None);
        return;
    }
    j.line("llama", &format!("GPU against GPU: for {} llama-server is started once more, now with every layer on the GPU (-ngl {ALL_LAYERS}), and compared with the answers and the speed the GPU step took from the own engine with the whole model on the GPU: same prompts, same plain greedy settings, one engine in memory at a time, one after the other: noisy, NOT a benchmark. The battery does not check where llama.cpp really put the layers.", pairs.iter().map(|(m, _)| m.name.as_str()).collect::<Vec<_>>().join(", ")));
    let mut first = false;
    for (m, own) in pairs {
        if j.stopped() || one(ctx, m, own, saved, threads, Side::Gpu, &mut first).await {
            return;
        }
    }
}

/// One model in llama-server against the answers the own engine gave on the same side. `true` = the job was stopped.
async fn one(ctx: &Ctx, m: &ModelRef, own: &Outcome, saved: &Settings, threads: u32, side: Side, first: &mut bool) -> bool {
    let j = &ctx.job;
    let fixed = golden::fixed();
    let tag = side.tag();
    {
        let g = Some(m.name.as_str());
        j.step("llama", &format!("llama.cpp with {}{}", m.name, if side == Side::Gpu { " on the GPU" } else { "" }));
        let mut s = side_settings(saved, m, threads, side);
        s.engine_port = crate::config::free_local_port(18090);
        match ctx.start_model(s, ENGINE_TIMEOUT).await {
            Ok(secs) => j.item("llama", Status::Pass, &format!("{tag}llama.cpp loads the model"), &format!("ready in {secs:.1} s"), g),
            Err(e) if is_stop(&e) => return true,
            Err(e) => {
                j.item("llama", Status::Finding, &format!("{tag}llama.cpp loads the model"), &format!("llama.cpp could not run this model: {}", clip(&e, 240)), g);
                ctx.stop_engine().await;
                return false;
            }
        }
        // NET-02: llama-server runs on a random port with its own `--api-key`: both come from the engine object, not from the settings
        let Some((port, secret)) = crate::server::active(&ctx.st).await.child_endpoint() else {
            j.item("llama", Status::Skipped, &format!("{tag}llama.cpp answers its own routes"), "the engine did not say where llama-server listens", g);
            ctx.stop_engine().await;
            return false;
        };
        let t = Target { base: format!("http://127.0.0.1:{port}"), key: Some(secret) };
        if *first {
            *first = false;
            if let Ok(r) = ctx.get(&t, "/props", SHORT_TIMEOUT).await {
                if let Some(b) = r.json.as_ref().and_then(|v| v["build_info"].as_str()) {
                    j.line("llama", &format!("llama.cpp build: {}", clip(b, 80)));
                }
            }
        }
        let neutral = super::model::neutral_sampler();
        let mut extra = neutral.clone();
        extra[NO_CACHE] = json!(false);
        let known = chat_skip(&m.name, has_chat_template(&m.path));
        if let Some(why) = known {
            j.item("llama", Status::Skipped, &format!("{tag}chat prompt and greedy continuation"), &format!("not comparable: {why}"), g);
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
                                (Some(a), Some(b)) if a == *b => j.item("llama", Status::Pass, &format!("{tag}chat prompt tokens, '{}'", p.id), &format!("{a} tokens in both engines (a count; the ids themselves are compared by the CI tool, not here)"), g),
                                (Some(a), Some(b)) => {
                                    same_prompt = false;
                                    j.item("llama", Status::Finding, &format!("{tag}chat prompt tokens, '{}'", p.id), &format!("llama.cpp counts {a} tokens, the own engine {b}: the two engines write the chat prompt of this model in different ways"), g)
                                }
                                _ => j.item("llama", Status::Skipped, &format!("{tag}chat prompt tokens, '{}'", p.id), "a count was not available", g),
                            }
                        }
                        Ok(tk) => j.item("llama", Status::Skipped, &format!("{tag}chat prompt tokens, '{}'", p.id), &format!("/tokenize answered {}", tk.status), g),
                        Err(e) if is_stop(&e) => return true,
                        Err(e) => j.item("llama", Status::Skipped, &format!("{tag}chat prompt tokens, '{}'", p.id), &clip(&e, 160), g),
                    }
                }
                Ok(r) => j.item("llama", Status::Skipped, &format!("{tag}chat prompt tokens, '{}'", p.id), &format!("/apply-template answered {}", r.status), g),
                Err(e) if is_stop(&e) => return true,
                Err(e) => j.item("llama", Status::Skipped, &format!("{tag}chat prompt tokens, '{}'", p.id), &clip(&e, 160), g),
            }
            // the continuation
            if !same_prompt {
                j.item("llama", Status::Skipped, &format!("{tag}greedy continuation, '{}'", p.id), "not compared: the two prompts are different, so the answers say nothing", g);
                continue;
            }
            match ctx.chat(&t, &p.text, fixed.n_tokens, fixed.top_logprobs, Some(extra.clone())).await {
                Ok(c) => {
                    let cmp = golden::compare_tokens(&p.id, own_toks, &c.tokens);
                    match cmp.first_divergence {
                        None => j.item("llama", Status::Pass, &format!("{tag}greedy continuation, '{}'", p.id), &format!("the same {} tokens (largest log-probability difference before the end {:.4})", cmp.run_tokens, cmp.max_abs_dlogprob_before), g),
                        // the common part is identical and only the length differs: say so, with both lengths, instead of "differs at token N of N"
                        // llama.cpp also reports the end-of-turn token as one more token (seen on 2026-12-23: 7 against 8 on answers that end by themselves, the
                        // first 7 identical): one extra token at the end of an otherwise identical answer is the same answer
                        Some(n) if n == cmp.golden_tokens && cmp.run_tokens == cmp.golden_tokens + 1 => j.item(
                            "llama",
                            Status::Pass,
                            &format!("{tag}greedy continuation, '{}'", p.id),
                            &format!("the same {n} tokens (llama.cpp also counts the end-of-turn token, one more; largest log-probability difference before the end {:.4})", cmp.max_abs_dlogprob_before),
                            g,
                        ),
                        Some(n) if n == cmp.golden_tokens.min(cmp.run_tokens) && cmp.golden_tokens != cmp.run_tokens => j.item(
                            "llama",
                            Status::Finding,
                            &format!("{tag}greedy continuation, '{}'", p.id),
                            &format!("the first {n} tokens are the same, then one engine stops: the own engine gave {} tokens, llama.cpp {} (the end-of-turn token may be counted by one of them)", cmp.golden_tokens, cmp.run_tokens),
                            g,
                        ),
                        Some(n) => j.item(
                            "llama",
                            Status::Finding,
                            &format!("{tag}greedy continuation, '{}'", p.id),
                            &format!("differs at token {n} of {}{}; first token {}; log-probability gap between the two choices {}, largest difference before it {:.4}", cmp.golden_tokens.min(cmp.run_tokens), if cmp.near_tie { " (a near-tie: float summation order can flip it)" } else { "" }, if n == 0 { "DIFFERENT" } else { "the same" }, cmp.gap.map_or("unknown (not among the first choices)".to_string(), |g| format!("{g:.4}")), cmp.max_abs_dlogprob_before),
                            g,
                        ),
                    }
                }
                Err(e) if is_stop(&e) => return true,
                Err(e) => j.item("llama", Status::Skipped, &format!("{tag}greedy continuation, '{}'", p.id), &clip(&e, 200), g),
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
                Err(e) if is_stop(&e) => return true,
                Err(e) => j.line("llama", &format!("{}: {tag}llama.cpp speed round {} failed: {}", m.name, round + 1, clip(&e, 160))),
            }
        }
        let (lp, lg) = (median(pre), median(gen));
        match (lp, lg) {
            (Some(p), Some(q)) => j.item("llama", Status::Pass, &format!("{tag}speed (noisy)"), &speed_text(side, (p, q), (own.prefill_tps, own.gen_tps), threads), g),
            _ => j.item("llama", Status::Finding, &format!("{tag}speed (noisy)"), "could not measure the llama.cpp speed", g),
        }
        ctx.stop_engine().await;
    }
    false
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

    /// Fails with `BURITI_PLANT_A68_CHECKS=14`. StarCoder2 3B was compared in chat on a real Apple M5 (35 prompt tokens against 13, report of 2026-12-30).
    #[test]
    fn a73_the_header_of_the_file_decides_whether_chat_is_compared() {
        assert_eq!(chat_skip("starcoder2-3b-Q4_K_M.gguf", Some(false)), Some(NO_TEMPLATE));
        assert_eq!(chat_skip("any-other-base-model.gguf", Some(false)), Some(NO_TEMPLATE), "the fact, not the name");
        assert_eq!(chat_skip("Llama-3.2-1B-Instruct-Q4_K_M.gguf", Some(true)), None);
        // a header that says there is a template wins over the list of names
        assert_eq!(chat_skip("starcoder2-3b-Q4_K_M.gguf", Some(true)), None);
        // header not readable: the two base files of the catalog by name, and not the 15B instruct
        assert_eq!(chat_skip("starcoder2-7b-Q4_K_M.gguf", None), Some(NO_TEMPLATE));
        assert_eq!(chat_skip("starcoder2-15b-instruct-v0.1-Q4_K_M.gguf", None), None);
        assert_eq!(chat_skip("qwen2.5-0.5b-instruct-q4_k_m.gguf", None), None);
        let named: Vec<&str> = crate::catalog::CATALOG.iter().map(|c| c.file).filter(|f| chat_skip(f, None) == Some(NO_TEMPLATE)).collect();
        assert_eq!(named, ["starcoder2-3b-Q4_K_M.gguf", "deepseek-coder-1.3b-base.Q4_K_M.gguf", "granite-3b-code-base.Q4_K_M.gguf", "codegemma-2b-Q4_K_M.gguf", "starcoder2-7b-Q4_K_M.gguf"], "in the order of the catalog");
        // a76: the instruct files of the same makers have a template and are compared
        assert_eq!(chat_skip("DeepSeek-Coder-V2-Lite-Instruct-Q2_K.gguf", None), None);
        assert_eq!(chat_skip("codegemma-2b-Q4_K_M.gguf", Some(false)), Some(NO_TEMPLATE));
        // MobileLLaMA keeps its own reason
        assert!(chat_skip("MobileLLaMA-1.4B-Chat.Q4_K_M.gguf", Some(false)).is_some_and(|w| w.contains("Vicuna")));
        // a file that is not there has no header to read
        assert_eq!(has_chat_template(std::path::Path::new("no-such-file-a73.gguf")), None);
    }

    /// Fails with `BURITI_PLANT_A68_CHECKS=17`.
    #[test]
    fn a73_gpu_against_gpu_is_macos_only_and_asks_llama_cpp_for_every_layer() {
        assert!(gpu_side_allowed(true).is_ok());
        assert!(gpu_side_allowed(false).is_err_and(|w| w.contains("only on macOS")));
        let m = ModelRef { id: "m".into(), name: "m.gguf".into(), path: Default::default(), size: 1, setting_model: "m.gguf".into(), setting_path: String::new(), sha: None };
        let saved = Settings { gpu_layers: 7, threads: 0, ..Settings::default() };
        let cpu = side_settings(&saved, &m, 4, Side::Cpu);
        assert_eq!((cpu.engine_kind.as_str(), cpu.gpu_layers, cpu.threads, cpu.ctx_size), ("llama", 0, 4, 2048), "the comparison on the processor is unchanged");
        let gpu = side_settings(&saved, &m, 4, Side::Gpu);
        assert_eq!((gpu.engine_kind.as_str(), gpu.gpu_layers, gpu.threads, gpu.ctx_size), ("llama", ALL_LAYERS, 4, 2048));
        assert_eq!(ALL_LAYERS, 99);
        // every row of the GPU side says so, and the speed row keeps the warning
        assert_eq!(Side::Cpu.tag(), "");
        assert!(Side::Gpu.tag().starts_with("GPU against GPU"));
        let s = speed_text(Side::Gpu, (100.0, 50.0), (Some(150.0), Some(25.0)), 4);
        assert!(s.contains("GPU against GPU") && s.contains("-ngl 99") && s.contains("prefill 150%, generation 50%") && s.contains("noisy") && s.contains("NOT a benchmark"), "{s}");
        let s = speed_text(Side::Cpu, (100.0, 50.0), (Some(50.0), None), 4);
        assert!(!s.contains("GPU") && s.contains("prefill 50%, generation ?") && s.contains("4 threads each") && s.contains("NOT a benchmark"), "{s}");
    }
}
