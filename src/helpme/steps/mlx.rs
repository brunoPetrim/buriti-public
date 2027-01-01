//! Step 2b: MLX model folders (Hugging Face folders with MLX affine quantization), only where the product's gate lets them run (macOS).
//!
//! Elsewhere the step says so (one SKIPPED line with the reason code) and loads nothing. On macOS, for each chosen folder: the folder
//! inspection (the same `hfmodel::arch::inspect` the Models tab uses: architecture, bits, group size, what is refused and why), the memory
//! verdict, the load on the own engine (CPU), the 3 fixed prompts (prompt token counts and digests of 24 greedy tokens), a repeat run
//! that must be identical, speed (3 rounds, median) and the memory check around unloading. Every outcome is a PASS, FAIL, FINDING or
//! SKIPPED line with the reason; nothing is hidden. There is no golden for MLX folders (the recorded ones are GGUF files), which is
//! said, not a failure. One folder in memory at a time; a stop is honoured at every safe point like in the model step.

use std::path::{Path, PathBuf};

use serde_json::Value;

use super::{clip, is_stop, median, run_settings, speed_prompt, Ctx, ENGINE_TIMEOUT};
use crate::{
    config::Settings,
    helpme::{golden, report::Status},
};

/// A folder the step tests.
#[derive(Clone, Debug)]
pub struct MlxRef {
    /// `mlx/<folder>`: the model name of the settings, and what the report calls it
    pub id: String,
    pub dir: PathBuf,
    /// bytes of the weights
    pub size: u64,
    /// a catalog entry (the program claims it works: a refusal is a FAIL) or a folder the user added (a refusal is a FINDING)
    pub catalog: bool,
}

/// "message [code]" of a coded error, English only.
fn why(e: &str) -> String {
    match crate::errcode::code_of(e) {
        Some(c) => format!("{} [{c}]", clip(&crate::errcode::english(e), 260)),
        None => clip(e, 300),
    }
}

/// What `config.json` declares about the quantization: bits and group size (the inspection itself also reads the tensors).
pub fn quant_line(dir: &Path) -> String {
    let cfg = std::fs::read(dir.join("config.json")).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok());
    let q = cfg.as_ref().and_then(|c| c.get("quantization").or_else(|| c.get("quantization_config"))).filter(|q| q.is_object());
    match q {
        Some(q) => format!("config.json declares {} bits, group size {}", q.get("bits").map_or("?".to_string(), |v| v.to_string()), q.get("group_size").map_or("?".to_string(), |v| v.to_string())),
        None => "config.json has no quantization section".to_string(),
    }
}

/// `api_wanted`: true when no GGUF model ran the local API checks; the first MLX folder that loads then runs them (and sets it to false).
pub async fn run(ctx: &Ctx, folders: &[MlxRef], saved: &Settings, api_wanted: &mut bool) {
    let j = &ctx.job;
    // the gate: MLX folders run only where the product says so
    if !crate::helpme::mlx_ok(ctx.st.port) && !crate::helpme::plant(5) {
        j.step("mlx", "MLX folders");
        j.item("mlx", Status::Skipped, "MLX folders", "this system cannot run MLX models (gate refusal err_mlx_platform: MLX models run only on macOS); nothing was loaded", None);
        return;
    }
    if folders.is_empty() {
        return;
    }
    j.step("mlx", "MLX folders");
    j.line("mlx", "Gate: MLX models are supported on this system.");
    for f in folders {
        if j.stopped() {
            return;
        }
        if run_folder(ctx, f, saved, api_wanted).await {
            return;
        }
        j.tick();
    }
}

/// One folder. `true` = the job was stopped (the engine is unloaded).
async fn run_folder(ctx: &Ctx, f: &MlxRef, saved: &Settings, api_wanted: &mut bool) -> bool {
    let j = &ctx.job;
    let g = Some(f.id.as_str());
    j.step("mlx", &format!("MLX folder {}", f.id));
    j.model_state(&f.id, "loading", "");
    let size_mb = f.size / 1_048_576;

    // ---- inspection (config, tokenizer, tensor names, shapes and data types; no weight is read)
    let d2 = f.dir.clone();
    let insp = async move { tokio::task::spawn_blocking(move || crate::hfmodel::arch::inspect(&d2)).await.map_err(|e| e.to_string()).and_then(|r| r) };
    let Some(res) = j.or_stop(insp).await else {
        return true;
    };
    match res {
        Ok(facts) => {
            j.item(
                "mlx",
                Status::Pass,
                "inspection",
                &format!(
                    "architecture {}, {} layers, context {}, {} ({}); matrices: {} 4-bit, {} 8-bit, {} float; weights {} MB, about {} MB in memory",
                    facts.arch,
                    facts.layers,
                    facts.ctx,
                    facts.quant(),
                    quant_line(&f.dir),
                    facts.q4,
                    facts.q8,
                    facts.float,
                    facts.shard_bytes / 1_048_576,
                    facts.engine_bytes / 1_048_576
                ),
                g,
            );
        }
        Err(e) => {
            // a catalog folder is one the program claims to run; a folder the user added may simply be one it does not support
            // (planted bug 7: the refusal is reported as a PASS)
            let st = if crate::helpme::plant(7) { Status::Pass } else if f.catalog { Status::Fail } else { Status::Finding };
            j.item("mlx", st, "inspection", &format!("the folder is refused: {}", why(&e)), g);
            j.model_state(&f.id, if f.catalog { "failed" } else { "skipped" }, "refused by the inspection");
            return false;
        }
    }

    // ---- never load what the memory verdict says does not fit
    let fc = crate::fit_api::context(&ctx.st, &crate::fit_api::Overrides { engine: Some("native".into()), processor: Some("cpu".into()), ..Default::default() }).await;
    let fit = fc.file_json(&f.dir, &ctx.st.paths);
    let verdict = fit["verdict"].as_str().unwrap_or("unknown").to_string();
    if verdict == "no_fit" {
        j.item("mlx", Status::Skipped, "load", &format!("the memory check says this folder does not fit this computer ({} MB needed, {} MB available): not loaded", fit["needed_mb"], fit["available_mb"]), g);
        j.model_state(&f.id, "skipped", "does not fit");
        return false;
    }
    j.line("mlx", &format!("{}: weights {} MB, memory check: {}", f.id, size_mb, verdict));
    if j.stopped() {
        return true;
    }

    // ---- load
    let s = run_settings(saved, "native", "cpu", &f.id, "");
    let rss_before = ctx.rss_mb().await;
    let fp_before = super::memory::footprint_now_mb();
    let load_s = match ctx.start_model(s.clone(), ENGINE_TIMEOUT).await {
        Ok(x) => x,
        Err(e) if is_stop(&e) => return true,
        Err(e) => {
            j.item("mlx", Status::Fail, "load", &why(&e), g);
            j.model_state(&f.id, "failed", "load failed");
            return false;
        }
    };
    if crate::fallback::active_kind(&ctx.st.engines, "native", &s) != "native" {
        j.item("mlx", Status::Finding, "load", "the own engine did not run this folder and the program fell back to another engine; the MLX checks were skipped", g);
        ctx.stop_engine().await;
        j.model_state(&f.id, "skipped", "fell back");
        return false;
    }
    let rss_load = ctx.rss_mb().await;
    j.item("mlx", Status::Pass, "load", &format!("ready in {load_s:.1} s (measured now, disk speed and cache included)"), g);
    j.model_state(&f.id, "testing", "");

    let me = ctx.me();
    let fixed = golden::fixed();

    // ---- the 3 fixed prompts: prompt ids (token counts) and 24 greedy tokens
    let mut runs: Vec<(String, Vec<golden::Tok>)> = vec![];
    for p in &fixed.prompts {
        match ctx.chat(&me, &p.text, fixed.n_tokens, fixed.top_logprobs, None).await {
            Ok(c) => {
                j.item(
                    "mlx",
                    Status::Pass,
                    &format!("prompt '{}'", p.id),
                    &format!("{} prompt tokens, {} tokens generated, digest {}, starts: \"{}\"", c.prompt_tokens.map_or("?".to_string(), |x| x.to_string()), c.tokens.len(), golden::digest_of(&c.tokens), clip(&c.content, 40)),
                    g,
                );
                runs.push((p.id.clone(), c.tokens));
            }
            Err(e) if is_stop(&e) => {
                ctx.stop_engine().await;
                return true;
            }
            Err(e) => j.item("mlx", Status::Fail, &format!("prompt '{}'", p.id), &clip(&e, 240), g),
        }
    }
    j.item("mlx", Status::Skipped, "golden comparison", "no golden is recorded for MLX folders (the recorded ones are GGUF files); not a failure, the repeat run below still checks determinism", g);

    // ---- a repeat run must be identical
    let mut same = 0;
    for (id, first_run) in &runs {
        let text = fixed.prompts.iter().find(|p| &p.id == id).map(|p| p.text.as_str()).unwrap_or("");
        match ctx.chat(&me, text, fixed.n_tokens, fixed.top_logprobs, None).await {
            // planted bug 6: a difference between the two runs is counted as the same
            Ok(c) if golden::digest_of(&c.tokens) == golden::digest_of(first_run) || crate::helpme::plant(6) => same += 1,
            Ok(c) => {
                let cmp = golden::compare_tokens(id, first_run, &c.tokens);
                j.item("mlx", Status::Fail, &format!("repeat run '{id}'"), &format!("greedy answers differ between two identical requests (first difference at token {})", cmp.first_divergence.map_or(0, |x| x)), g);
            }
            Err(e) if is_stop(&e) => {
                ctx.stop_engine().await;
                return true;
            }
            Err(e) => j.item("mlx", Status::Fail, &format!("repeat run '{id}'"), &clip(&e, 200), g),
        }
    }
    if same == runs.len() && !runs.is_empty() {
        j.item("mlx", Status::Pass, "repeat run", "every prompt gave the identical continuation the second time", g);
    }

    // ---- speed: 3 rounds, median
    let (mut pre, mut gen) = (vec![], vec![]);
    for round in 0..3 {
        let prompt = speed_prompt(round);
        match ctx.speed_round(&me, &prompt, 48, None).await {
            Ok(sp) => {
                pre.extend(sp.prefill_tps());
                gen.extend(sp.gen_tps());
                j.line("mlx", &format!("{}: speed round {}: {} prompt tokens in {:.2} s to the first token, {}", f.id, round + 1, sp.prompt_tokens, sp.ttft_s, sp.round_line()));
            }
            Err(e) if is_stop(&e) => {
                ctx.stop_engine().await;
                return true;
            }
            Err(e) => j.line("mlx", &format!("{}: speed round {} failed: {}", f.id, round + 1, clip(&e, 160))),
        }
    }
    let rounds = gen.len().min(pre.len());
    match (median(pre), median(gen)) {
        (Some(p), Some(q)) => j.item("mlx", Status::Pass, "speed", &format!("prefill {p:.1} tok/s, generation {q:.1} tok/s (median of {rounds} rounds; measured on this computer just now while it may be doing other things: NOT comparable with other machines)"), g),
        _ => j.item("mlx", Status::Finding, "speed", "could not measure (the answers were too short or the rounds failed)", g),
    }

    // ---- the local API checks, once per battery, on the first model that loaded (here an MLX folder when no GGUF model ran them)
    if *api_wanted {
        *api_wanted = false;
        super::api::run(ctx, &crate::openai::model_id(&s)).await;
        if j.stopped() {
            ctx.stop_engine().await;
            return true;
        }
    }

    // ---- unload and the memory check
    j.step("mlx", &format!("Unloading {} and checking memory", f.id));
    ctx.stop_engine().await;
    let rss_unload = ctx.rss_mb().await;
    let stopped = j.sleep(crate::helpme::unload_wait(ctx.st.port)).await;
    let rss_30 = ctx.rss_mb().await;
    let fp_30 = super::memory::footprint_now_mb();
    j.line("mlx", &format!("{}: resident memory of the program: {rss_before} MB before load, {rss_load} MB after load, {rss_unload} MB right after unload, {rss_30} MB 30 s later", f.id));
    if let (Some(a), Some(b)) = (fp_before, fp_30) {
        j.line("mlx", &format!("{}: footprint of the program (phys_footprint): {a} MB before load, {b} MB 30 s after the unload", f.id));
    }
    if stopped {
        return true;
    }
    let allowed = (size_mb / 10).max(200);
    // the same rule and the same list of levels as the GGUF step (one process): on macOS the footprint judges, and a finding needs growth
    let (st, d) = {
        let mut lv = j.mem.lock().unwrap_or_else(|e| e.into_inner());
        super::memory::after_unload(&mut lv, allowed, (rss_before, rss_30), fp_before.zip(fp_30), cfg!(target_os = "macos"))
    };
    j.item("mlx", st, "memory after unload", &d, g);
    j.model_state(&f.id, "done", "");
    false
}
