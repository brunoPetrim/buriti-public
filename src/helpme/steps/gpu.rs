//! Step 4: the GPU, only when the user ticked it and a real adapter exists.
//!
//! Nothing here touches a GPU in the server process: the adapter test is `gpu::probe_isolated` (a child process, 30 s limit), and the
//! model on the GPU runs in a CHILD INSTANCE of this program (`buriti serve --no-web`) with its own temporary data folder, so a driver
//! that hangs or crashes can only take that child down. The child is killed with its own handle on a stop and when the step ends.

use std::time::Duration;

use super::{child, clip, is_stop, median, model::ModelRef, model::Outcome, speed_hooks as hooks, speed_prompt, Ctx};
use crate::{
    config::Settings,
    gpu::select::{select_adapter, AdapterSelector},
    helpme::{
        golden::{self},
        report::Status,
    },
};

/// One child: load, three answers, three timed rounds.
const CHILD_LIMIT: Duration = Duration::from_secs(15 * 60);
/// The number of the next scratch folder.
static FOLDER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// What the comparison with llama.cpp takes from this step for its "GPU against GPU" rows (a73): for each model that ran WHOLE on the GPU in the
/// plain way, its plain greedy answers and its speed, kept as an `Outcome` so that the comparison reads them like the processor's. Emptied when the
/// step starts; filled only when the comparison with llama.cpp is ticked as well.
static WHOLE: std::sync::Mutex<Vec<(String, Outcome)>> = std::sync::Mutex::new(Vec::new());

/// File name and GPU run of each model of the last GPU step, in the order they ran.
pub fn whole_runs() -> Vec<(String, Outcome)> {
    WHOLE.lock().map(|g| g.clone()).unwrap_or_default()
}

pub async fn kill(child: &mut tokio::process::Child) {
    let _ = child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
}

pub async fn run(ctx: &Ctx, done: &[(ModelRef, Outcome)]) {
    let j = &ctx.job;
    j.step("gpu", "GPU");
    j.touch("gpu");
    if let Ok(mut g) = WHOLE.lock() {
        g.clear();
    }
    let d = crate::gpu::discover_isolated().await;
    let Ok(index) = select_adapter(&d.adapters, &AdapterSelector::parse("best")) else {
        j.item("gpu", Status::Skipped, "GPU tests", "no GPU adapter was found on this computer", None);
        return;
    };
    let a = &d.adapters[index];
    if a.software {
        j.item("gpu", Status::Skipped, "GPU tests", &format!("the only adapter is a software renderer ({}); it is never used as the GPU", a.name), None);
        return;
    }
    j.line("gpu", &format!("Adapter tested: {} ({}, driver {})", a.name, a.backend, clip(&a.driver, 60)));
    ctx.stop_engine().await;

    // the adapter opens in an isolated child process
    match j.or_stop(crate::gpu::probe_isolated(&index.to_string(), Duration::from_secs(30))).await {
        None => return,
        Some(Ok(p)) => j.item("gpu", Status::Pass, "adapter test (isolated child process)", &format!("{} opened through {}", p.adapter, p.backend), None),
        Some(Err(e)) => {
            j.item("gpu", Status::Fail, "adapter test (isolated child process)", &clip(&e, 300), None);
            return;
        }
    }

    // models of different families that have a CPU answer and fit the video memory, the smallest of each: a defect of one shape or one
    // operation of the driver shows in one family and not in another
    let mut cand: Vec<&(ModelRef, Outcome)> = done.iter().filter(|(_, o)| o.loaded && !o.runs.is_empty()).collect();
    cand.sort_by_key(|(m, _)| m.size);
    let fc = crate::fit_api::context(&ctx.st, &crate::fit_api::Overrides { engine: Some("native".into()), processor: Some("gpu".into()), ..Default::default() }).await;
    cand.retain(|(m, _)| fc.file_json(&m.path, &ctx.st.paths)["verdict"].as_str() != Some("no_fit"));
    if cand.is_empty() {
        j.item("gpu", Status::Skipped, "model on the GPU", "no tested model has a CPU answer and fits the video memory", None);
        return;
    }
    let shapes: Vec<Option<(String, u32)>> = cand.iter().map(|(m, _)| hooks::shape_of(&m.path)).collect();
    let archs: Vec<Option<&str>> = shapes.iter().map(|s| s.as_ref().map(|x| x.0.as_str())).collect();
    let chosen = families(&archs);
    // the ones after the first MAX_FAMILIES wait in line: a family that has no GPU path in the own engine gives its place to the next
    let in_line = families_n(&archs, usize::MAX);
    let mut ran = 0;
    j.line("gpu", &format!("Models tested on the GPU: {} (one of each family, at most {MAX_FAMILIES}); each one whole with the fast kernels, whole without them, and divided with the processor", chosen.iter().map(|&i| format!("{} ({})", cand[i].0.name, shapes[i].as_ref().map_or("family unknown", |s| s.0.as_str()))).collect::<Vec<_>>().join(", ")));
    for &i in &in_line {
        if ran >= MAX_FAMILIES {
            break;
        }
        let n = ran;
        ran += 1;
        let (m, cpu) = cand[i];
        for v in ways(shapes[i].as_ref().map(|s| s.1)) {
            if j.stopped() {
                return;
            }
            j.step("gpu", &format!("GPU: {}{}", m.name, v.label));
            let g = Some(m.name.as_str());
            let mut slot = None;
            let res = tokio::time::timeout(CHILD_LIMIT, run_child(ctx, m, cpu, g, &v, n == 0, &mut slot)).await.unwrap_or_else(|_| Err(format!("it did not end within {} minutes and was stopped", CHILD_LIMIT.as_secs() / 60)));
            if let Some(mut c) = slot {
                kill(&mut c).await;
            }
            match res {
                Ok(true) => {}
                Ok(false) => {
                    // not a model for the GPU: it does not count, and its other ways would say the same
                    ran -= 1;
                    break;
                }
                Err(e) if is_stop(&e) => return,
                Err(e) => j.item("gpu", Status::Fail, &format!("model on the GPU{}", v.label), &clip(&e, 300), g),
            }
        }
    }
}

/// One way of using the GPU, each in a fresh process.
struct Way {
    /// added to the names of the report (the plain way adds nothing)
    label: String,
    env: Vec<(&'static str, String)>,
    /// layers on the GPU (0 = the engine decides: all of them when they fit)
    layers: u32,
}

fn ways(layers: Option<u32>) -> Vec<Way> {
    let mut v = vec![
        Way { label: String::new(), env: vec![], layers: 0 },
        Way { label: ", fast kernels off".into(), env: vec![(hooks::NO_GPU_FAST, "1".to_string())], layers: 0 },
    ];
    if let Some(n) = layers.filter(|&n| n >= 2) {
        v.push(Way { label: format!(", {} of {n} layers", n / 2), env: vec![], layers: n / 2 });
    }
    v
}

const MAX_FAMILIES: usize = 3;

/// The first (smallest) of each family, in order; a file whose family is not known counts as one of its own.
fn families(archs: &[Option<&str>]) -> Vec<usize> {
    families_n(archs, if super::memory::plant(7) { 1 } else { MAX_FAMILIES })
}

fn families_n(archs: &[Option<&str>], most: usize) -> Vec<usize> {
    let mut out: Vec<usize> = vec![];
    for (i, a) in archs.iter().enumerate() {
        let known = a.is_some() && out.iter().any(|&k| archs[k] == *a);
        if !known && out.len() < most {
            out.push(i);
        }
    }
    out
}

/// The reason the engine gave for keeping a model on the processor (`Model::gpu_view`: "... runs on the CPU only"), from the log of the child.
/// Such a model is not a finding about the card.
fn cpu_only(log: &str) -> Option<String> {
    if super::memory::plant(10) {
        return None;
    }
    let l = log.lines().find(|l| l.contains("runs on the CPU only"))?;
    Some(l.rsplit(": ").next().unwrap_or(l).trim().to_string())
}

/// `Ok(false)` = the own engine has no GPU path for this model (said in the report as skipped).
async fn run_child(ctx: &Ctx, m: &ModelRef, cpu: &Outcome, g: Option<&str>, way: &Way, first: bool, slot: &mut Option<tokio::process::Child>) -> Result<bool, String> {
    let j = &ctx.job;
    let v = &way.label;
    let mut s = Settings {
        engine_kind: "native".into(),
        processor: "gpu".into(),
        gpu_device: "best".into(),
        model_path: m.path.to_string_lossy().into_owned(),
        ctx_size: 2048,
        idle_unload: "never".into(),
        ..Settings::default()
    };
    hooks::set_gpu_layers(&mut s, way.layers);
    j.log("GPU: starting a child instance and waiting for the model to load on the GPU");
    let t0 = std::time::Instant::now();
    let name = format!("gpu-{}", FOLDER.fetch_add(1, std::sync::atomic::Ordering::Relaxed));
    let up = match child::start(ctx, &name, Some(&s), &way.env, slot).await {
        Ok(up) => up,
        Err(e) => {
            // what the driver said is the only trace of a crash: the last lines of the child's log go into the report
            if !is_stop(&e) {
                let text = std::fs::read_to_string(ctx.tmp.join(format!("{name}.log"))).unwrap_or_default();
                let tail: Vec<&str> = text.lines().rev().take(8).collect();
                for l in tail.into_iter().rev() {
                    j.line("gpu", &format!("child log{v}: {}", clip(l, 200)));
                }
            }
            return Err(e);
        }
    };
    let load_s = t0.elapsed().as_secs_f64();
    let log_text = std::fs::read_to_string(&up.log).unwrap_or_default();
    let place = hooks::on_gpu(&log_text);
    let on_gpu = if way.layers == 0 { place == hooks::OnGpu::Whole } else { matches!(place, hooks::OnGpu::Part(..)) };
    for l in log_text.lines().filter(|l| l.contains("[native]") && (l.contains("GPU") || l.contains("gpu"))).take(6) {
        j.line("gpu", &format!("child log{v}: {}", clip(l, 200)));
    }
    if let Some(why) = cpu_only(&log_text).filter(|_| !on_gpu) {
        j.item("gpu", Status::Skipped, "model on the GPU", &format!("the own engine has no GPU path for this model ({}); another family is tried in its place", clip(&why, 160)), g);
        return Ok(false);
    }
    if on_gpu {
        j.item("gpu", Status::Pass, &format!("model on the GPU{v}"), &format!("loaded and computing on the GPU in {load_s:.1} s"), g);
    } else {
        j.item("gpu", Status::Finding, &format!("model on the GPU{v}"), &format!("the child loaded the model in {load_s:.1} s but did not report computing on the GPU in this way: the numbers below may be the CPU's"), g);
    }

    let t = &up.target;
    let fixed = golden::fixed();
    let mut ok_runs = 0;
    for p in &fixed.prompts {
        let Some((_, cpu_toks)) = cpu.runs.iter().find(|(id, _)| id == &p.id) else { continue };
        // the CPU answers it is compared with were asked with the plain first choice (the model step): the GPU is asked the same way
        match ctx.chat(t, &p.text, fixed.n_tokens, fixed.top_logprobs, Some(golden::plain_request())).await {
            Ok(c) => {
                let cmp = golden::compare_tokens(&p.id, cpu_toks, &c.tokens);
                match cmp.first_divergence {
                    None => {
                        ok_runs += 1;
                        j.item("gpu", Status::Pass, &format!("GPU against CPU, prompt '{}'", p.id), &format!("the same {} tokens (largest top-1 log-probability difference {:.4}; only the top 5 are compared)", cmp.run_tokens, cmp.max_abs_dlogprob_before), g);
                    }
                    Some(n) => {
                        // what each side said around the first difference and how sure it was, so that a report tells a rounding flip from broken output
                        let at = |v: &[golden::Tok]| -> String {
                            v.iter().skip(n.saturating_sub(1)).take(4).map(|t| format!("{:?} ({:.2})", clip(&t.k, 24), t.lp)).collect::<Vec<_>>().join(", ")
                        };
                        let detail = format!("; log-probability gap between the two choices {}, largest difference before it {:.4}; CPU from token {}: {}; GPU: {}", cmp.gap.map_or("unknown (not among the first choices)".to_string(), |g| format!("{g:.4}")), cmp.max_abs_dlogprob_before, n.saturating_sub(1), at(cpu_toks), at(&c.tokens));
                        j.item("gpu", Status::Finding, &format!("GPU against CPU, prompt '{}'", p.id), &format!("the GPU answer differs from the CPU answer at token {n} of {}{}{}", cmp.golden_tokens.min(cmp.run_tokens), if cmp.near_tie { " (a near-tie)" } else { "" }, detail), g)
                    }
                }
            }
            Err(e) if is_stop(&e) => return Err(e),
            Err(e) => j.item("gpu", Status::Fail, &format!("GPU answer, prompt '{}'", p.id), &clip(&e, 200), g),
        }
    }
    j.line("gpu", &format!("{}{v}: {} of {} prompts gave the identical tokens on the GPU and on the CPU", m.name, ok_runs, fixed.prompts.len()));

    // the plain greedy answers of the whole model on the GPU, for the "GPU against GPU" rows of the comparison with llama.cpp
    let mut whole = (v.is_empty() && way.layers == 0 && on_gpu && j.opts.llama).then(|| Outcome { loaded: true, ..Default::default() });
    if let Some(w) = whole.as_mut() {
        for p in &fixed.prompts {
            match ctx.chat(t, &p.text, fixed.n_tokens, fixed.top_logprobs, Some(super::model::neutral_sampler())).await {
                Ok(c) => w.neutral.push((p.id.clone(), c.tokens, c.prompt_tokens)),
                Err(e) if is_stop(&e) => return Err(e),
                Err(e) => j.line("gpu", &format!("{}: the plain greedy run of '{}' on the GPU failed ({}); its GPU against GPU comparison with llama.cpp is skipped", m.name, p.id, clip(&e, 120))),
            }
        }
    }

    // an answer that must follow a JSON schema (the mask is applied to what comes back from the GPU)
    if first && v.is_empty() {
        let body = serde_json::json!({ "messages": [{ "role": "user", "content": "Give me the name and the number of legs of a dog." }], "max_tokens": 60, "temperature": 0, "stream": false,
            "response_format": { "type": "json_schema", "json_schema": { "name": "animal", "schema": { "type": "object", "properties": { "name": { "type": "string" }, "legs": { "type": "integer" } }, "required": ["name", "legs"], "additionalProperties": false } } } });
        match ctx.post(t, "/v1/chat/completions", body, super::CHAT_TIMEOUT).await {
            Err(e) if is_stop(&e) => return Err(e),
            Err(e) => j.item("gpu", Status::Fail, "answer in JSON on the GPU", &clip(&e, 200), g),
            Ok(r) => {
                let text = r.json.as_ref().and_then(|x| x["choices"][0]["message"]["content"].as_str()).unwrap_or("").to_string();
                let ok = serde_json::from_str::<serde_json::Value>(&text).is_ok_and(|o| o["name"].is_string() && o["legs"].is_i64());
                j.item("gpu", if ok { Status::Pass } else { Status::Finding }, "answer in JSON on the GPU", &format!("status {}, {}: {}", r.status, if ok { "follows the schema" } else { "does NOT follow the schema" }, clip(&text, 120)), g);
            }
        }
    }

    let mut gen = vec![];
    let mut pre = vec![];
    for round in 0..3 {
        let prompt = speed_prompt(round);
        match ctx.speed_round(t, &prompt, 48, None).await {
            Ok(sp) => {
                gen.extend(sp.gen_tps());
                pre.extend(sp.prefill_tps());
            }
            Err(e) if is_stop(&e) => return Err(e),
            Err(e) => j.line("gpu", &format!("speed round {} failed: {}", round + 1, clip(&e, 160))),
        }
    }
    let (pre, gen) = (median(pre), median(gen));
    if let Some(mut w) = whole {
        (w.prefill_tps, w.gen_tps) = (pre, gen);
        if let Ok(mut g) = WHOLE.lock() {
            g.push((m.name.clone(), w));
        }
    }
    match (pre, gen) {
        (Some(p), Some(q)) => j.item(
            "gpu",
            Status::Pass,
            &format!("speed on the GPU{v}"),
            &format!("prefill {p:.1} tok/s, generation {q:.1} tok/s; CPU of the same model: prefill {}, generation {} (medians of 3 rounds, measured one after the other on this computer: noisy, not a benchmark)", cpu.prefill_tps.map_or("?".to_string(), |x| format!("{x:.1}")), cpu.gen_tps.map_or("?".to_string(), |x| format!("{x:.1}"))),
            g,
        ),
        _ => j.item("gpu", Status::Finding, &format!("speed on the GPU{v}"), "could not measure", g),
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fails with `BURITI_PLANT_A68_CHECKS=7`.
    #[test]
    fn one_model_of_each_family_is_taken_smallest_first() {
        assert_eq!(families(&[Some("qwen2"), Some("qwen2"), Some("llama"), None, Some("gemma3")]), [0, 2, 3]);
        assert_eq!(families(&[Some("qwen2")]), [0]);
        assert!(families(&[]).is_empty());
    }

    /// Fails with `BURITI_PLANT_A68_CHECKS=10`. The lines are the ones a real Mac wrote for Ternary Bonsai 2 (report of 2026-12-29).
    #[test]
    fn a_model_without_a_gpu_path_is_known_from_the_log_of_the_child() {
        let log = "[native] layers on the GPU: 12 asked for, but this model cannot be divided: Qwen3.5 (recurrent state) runs on the CPU only\n[native] GPU Apple M1 Pro: failed to load the model: Qwen3.5 (recurrent state) runs on the CPU only\n";
        assert_eq!(cpu_only(log).as_deref(), Some("Qwen3.5 (recurrent state) runs on the CPU only"));
        assert_eq!(cpu_only("[native] computing on the GPU: Apple M1 Pro (374 MiB of weights)\n"), None);
        assert_eq!(cpu_only(""), None);
        // the line of families that wait: every family once, without the limit of three
        assert_eq!(families_n(&[Some("qwen3"), Some("qwen35"), Some("llama"), Some("lfm2"), Some("llama")], usize::MAX), [0, 1, 2, 3]);
    }

    #[test]
    fn the_divided_way_needs_two_layers() {
        assert_eq!(ways(Some(24)).iter().map(|w| w.layers).collect::<Vec<_>>(), [0, 0, 12]);
        assert_eq!(ways(Some(1)).len(), 2);
        assert_eq!(ways(None).len(), 2);
        assert!(ways(None)[1].env.iter().any(|e| e.0 == hooks::NO_GPU_FAST));
    }
}
