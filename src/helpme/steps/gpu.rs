//! Step 4: the GPU, only when the user ticked it and a real adapter exists.
//!
//! Nothing here touches a GPU in the server process: the adapter test is `gpu::probe_isolated` (a child process, 30 s limit), and the
//! model on the GPU runs in a CHILD INSTANCE of this program (`buriti serve --no-web`) with its own temporary data folder, so a driver
//! that hangs or crashes can only take that child down. The child is killed with its own handle on a stop and when the step ends.

use std::time::Duration;

use super::{clip, is_stop, median, model::ModelRef, model::Outcome, speed_prompt, Ctx, Target};
use crate::{
    config::Settings,
    gpu::select::{select_adapter, AdapterSelector},
    helpme::{
        golden::{self},
        report::Status,
    },
};

const CHILD_READY: Duration = Duration::from_secs(600);

fn free_port() -> u16 {
    std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(0)
}

pub async fn kill(child: &mut tokio::process::Child) {
    let _ = child.start_kill();
    let _ = tokio::time::timeout(Duration::from_secs(10), child.wait()).await;
}

pub async fn run(ctx: &Ctx, done: &[(ModelRef, Outcome)]) {
    let j = &ctx.job;
    j.step("gpu", "GPU");
    j.touch("gpu");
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

    // the smallest model that has a CPU answer and fits the video memory
    let mut cand: Vec<&(ModelRef, Outcome)> = done.iter().filter(|(_, o)| o.loaded && !o.runs.is_empty()).collect();
    cand.sort_by_key(|(m, _)| m.size);
    let fc = crate::fit_api::context(&ctx.st, &crate::fit_api::Overrides { engine: Some("native".into()), processor: Some("gpu".into()), ..Default::default() }).await;
    let Some((m, cpu)) = cand.into_iter().find(|(m, _)| fc.file_json(&m.path, &ctx.st.paths)["verdict"].as_str() != Some("no_fit")).map(|(m, o)| (m, o)) else {
        j.item("gpu", Status::Skipped, "model on the GPU", "no tested model has a CPU answer and fits the video memory", None);
        return;
    };
    let g = Some(m.name.as_str());

    let mut child_slot: Option<tokio::process::Child> = None;
    let res = run_child(ctx, m, cpu, g, &mut child_slot).await;
    if let Some(mut c) = child_slot {
        kill(&mut c).await;
    }
    if let Err(e) = res {
        if !is_stop(&e) {
            j.item("gpu", Status::Fail, "model on the GPU", &clip(&e, 300), g);
        }
    }
}

async fn run_child(ctx: &Ctx, m: &ModelRef, cpu: &Outcome, g: Option<&str>, slot: &mut Option<tokio::process::Child>) -> Result<(), String> {
    let j = &ctx.job;
    let home = ctx.tmp.join("gpu-child");
    let keys = home.join("keys");
    std::fs::create_dir_all(&keys).map_err(|e| format!("could not create the scratch folder: {e}"))?;
    let port = free_port();
    if port == 0 {
        return Err("no free local port".to_string());
    }
    let s = Settings {
        engine_kind: "native".into(),
        processor: "gpu".into(),
        gpu_device: "best".into(),
        model_path: m.path.to_string_lossy().into_owned(),
        ctx_size: 2048,
        idle_unload: "never".into(),
        ..Settings::default()
    };
    std::fs::write(home.join("settings.json"), serde_json::to_vec(&s).map_err(|e| e.to_string())?).map_err(|e| format!("could not write the child's settings: {e}"))?;
    let log_path = home.join("child.log");
    let log = std::fs::File::create(&log_path).map_err(|e| e.to_string())?;
    let exe = std::env::current_exe().map_err(|e| format!("cannot locate the executable: {e}"))?;
    let mut cmd = tokio::process::Command::new(exe);
    cmd.args(["serve", "--no-web", "--no-cli", "--no-browser"])
        .env("BURITI_HOME", &home)
        .env("BURITI_PORT", port.to_string())
        .env("BURITI_KEY_FILE", keys.join("key.bin"))
        .env("BURITI_NO_BROWSER", "1")
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::from(log))
        .kill_on_drop(true);
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    let child = cmd.spawn().map_err(|e| format!("could not start the child instance: {e}"))?;
    *slot = Some(child);
    j.log("GPU: child instance started, waiting for the model to load on the GPU");

    // wait for the model: the child writes its session file (the token) and the engine status says ready
    let t0 = std::time::Instant::now();
    let session = keys.join(format!("cli-session-{port}.json"));
    let mut token = String::new();
    loop {
        if let Some(c) = slot.as_mut() {
            if let Ok(Some(st)) = c.try_wait() {
                return Err(format!("the child instance ended early (exit code {:?}); see the lines below", st.code()));
            }
        }
        if token.is_empty() {
            token = std::fs::read_to_string(&session).ok().and_then(|t| serde_json::from_str::<serde_json::Value>(&t).ok()).and_then(|v| v["token"].as_str().map(str::to_string)).unwrap_or_default();
        }
        if !token.is_empty() {
            let url = format!("http://127.0.0.1:{port}/api/engine/status");
            let req = ctx.http.get(url).header("X-Buriti-Token", &token).timeout(Duration::from_secs(10)).send();
            match j.or_stop(req).await {
                None => return Err(super::STOPPED.to_string()),
                Some(Ok(r)) => {
                    let v: serde_json::Value = r.json().await.unwrap_or_default();
                    match v["state"].as_str() {
                        Some("ready") => break,
                        Some("error") => return Err(format!("the model did not load on the GPU: {}", clip(&crate::errcode::english(v["message"].as_str().unwrap_or("")), 240))),
                        _ => {}
                    }
                }
                Some(Err(_)) => {}
            }
        }
        if t0.elapsed() > CHILD_READY {
            return Err("the model did not load on the GPU in time".to_string());
        }
        if j.sleep(Duration::from_secs(1)).await {
            return Err(super::STOPPED.to_string());
        }
    }
    let load_s = t0.elapsed().as_secs_f64();
    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    let on_gpu = log_text.contains("computing on the GPU");
    for l in log_text.lines().filter(|l| l.contains("[native]") && (l.contains("GPU") || l.contains("gpu"))).take(6) {
        j.line("gpu", &format!("child log: {}", clip(l, 200)));
    }
    if on_gpu {
        j.item("gpu", Status::Pass, "model on the GPU", &format!("loaded and computing on the GPU in {load_s:.1} s"), g);
    } else {
        j.item("gpu", Status::Finding, "model on the GPU", &format!("the child loaded the model in {load_s:.1} s but did not report computing on the GPU: the numbers below may be the CPU's"), g);
    }

    let key = std::fs::read_to_string(keys.join("api-key.txt")).map(|s| s.trim().to_string()).map_err(|_| "the child instance has no API key file".to_string())?;
    let t = Target { base: format!("http://127.0.0.1:{port}"), key: Some(key) };
    let fixed = golden::fixed();
    let mut ok_runs = 0;
    for p in &fixed.prompts {
        let Some((_, cpu_toks)) = cpu.runs.iter().find(|(id, _)| id == &p.id) else { continue };
        match ctx.chat(&t, &p.text, fixed.n_tokens, fixed.top_logprobs, None).await {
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
                        let detail = format!("; CPU from token {}: {}; GPU: {}", n.saturating_sub(1), at(cpu_toks), at(&c.tokens));
                        j.item("gpu", Status::Finding, &format!("GPU against CPU, prompt '{}'", p.id), &format!("the GPU answer differs from the CPU answer at token {n} of {}{}{}", cmp.golden_tokens.min(cmp.run_tokens), if cmp.near_tie { " (a near-tie)" } else { "" }, detail), g)
                    }
                }
            }
            Err(e) if is_stop(&e) => return Err(e),
            Err(e) => j.item("gpu", Status::Fail, &format!("GPU answer, prompt '{}'", p.id), &clip(&e, 200), g),
        }
    }
    j.line("gpu", &format!("{} of {} prompts gave the identical tokens on the GPU and on the CPU", ok_runs, fixed.prompts.len()));

    let mut gen = vec![];
    let mut pre = vec![];
    for round in 0..3 {
        let prompt = speed_prompt(round);
        match ctx.speed_round(&t, &prompt, 48, None).await {
            Ok(sp) => {
                gen.extend(sp.gen_tps());
                pre.extend(sp.prefill_tps());
            }
            Err(e) if is_stop(&e) => return Err(e),
            Err(e) => j.line("gpu", &format!("speed round {} failed: {}", round + 1, clip(&e, 160))),
        }
    }
    match (median(pre), median(gen)) {
        (Some(p), Some(q)) => j.item(
            "gpu",
            Status::Pass,
            "speed on the GPU",
            &format!("prefill {p:.1} tok/s, generation {q:.1} tok/s; CPU of the same model: prefill {}, generation {} (medians of 3 rounds, measured one after the other on this computer: noisy, not a benchmark)", cpu.prefill_tps.map_or("?".to_string(), |x| format!("{x:.1}")), cpu.gen_tps.map_or("?".to_string(), |x| format!("{x:.1}"))),
            g,
        ),
        _ => j.item("gpu", Status::Finding, "speed on the GPU", "could not measure", g),
    }
    Ok(())
}

