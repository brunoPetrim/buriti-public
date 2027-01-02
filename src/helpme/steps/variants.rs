//! Step "variants": when a model's answers differ from the golden, the same prompts run again in CHILD INSTANCES of this program, each with
//! ONE kernel switch changed, so that one report says which switch (the NEON attention, the repacked kernels, the NEON mode, the scalar path)
//! makes the difference go away. Without this a person with a computer nobody else has (a Mac, an ARM server) would be asked to run the
//! battery again with an environment variable, and the answer would arrive days later.
//!
//! Safe by construction: the child has its own temporary data folder and key, listens on a free loopback port, runs ONE model at a time
//! (the parent's engine is stopped) and is killed with its own handle. The switches are the diagnostic variables of the project; they
//! change speed or the order of float sums, never what the program is allowed to do.

use std::time::Duration;

use super::{clip, gpu, is_stop, model::ModelRef, model::Outcome, Ctx, Target};
use crate::{
    config::Settings,
    helpme::{golden, report::Status},
};

const CHILD_READY: Duration = Duration::from_secs(420);
/// Models above this size are not rerun in variants (the machine limit: one extra load per variant).
const MAX_MB: u64 = 3072;

/// The variants worth trying on this CPU: (label, the environment variables set for it).
pub type Variant = (&'static str, Vec<(&'static str, &'static str)>);
pub fn variants(small: bool) -> Vec<Variant> {
    // the prefill token by token: the batched kernels never run, so a difference that goes away with it is in the batched prefill (any CPU)
    let mut v: Vec<Variant> = vec![("prefill token by token (BURITI_PREFILL_BATCH=1)", vec![("BURITI_PREFILL_BATCH", "1")])];
    #[cfg(target_arch = "aarch64")]
    {
        // cores without i8mm (the Apple M1): Q4_K/Q6_K/Q5_0/Q8_0 are repacked by default again since 0.9.10; this row is the plain kernels
        v.push(("the plain kernels on cores without i8mm (BURITI_ARM_REPACK_ALL=0)", vec![("BURITI_ARM_REPACK_ALL", "0")]));
        v.push(("NEON attention off", vec![("BURITI_NO_NEON_ATTN", "1")]));
        v.push(("NEON attention without the runtime check of macOS (BURITI_NEON_ATTN=1)", vec![("BURITI_NEON_ATTN", "1")]));
        v.push(("NEON attention on, scores by the scalar code", vec![("BURITI_NEON_ATTN", "1"), ("BURITI_NEON_ATTN_SCALAR_STAGE", "scores")]));
        v.push(("NEON attention on, weighted sum of V by the scalar code", vec![("BURITI_NEON_ATTN", "1"), ("BURITI_NEON_ATTN_SCALAR_STAGE", "pv")]));
        v.push(("NEON attention on, f16 conversion of K by the scalar code", vec![("BURITI_NEON_ATTN", "1"), ("BURITI_NEON_ATTN_SCALAR_STAGE", "cvt")]));
        v.push(("repacked kernels off", vec![("BURITI_NO_REPACK", "1")]));
        v.push(("legacy NEON kernels (BURITI_NEON_MODE=legacy)", vec![("BURITI_NEON_MODE", "legacy")]));
    }
    // a72: the load of a chat model on a Mac may choose Apple's library for long prompts; this one keeps the engine's own kernels
    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    v.push(("own kernels for the prompt, no trial at the load (BURITI_NO_MAC_TRIAL=1)", vec![("BURITI_NO_MAC_TRIAL", "1")]));
    #[cfg(not(target_arch = "aarch64"))]
    {
        v.push(("repacked kernels off", vec![("BURITI_NO_REPACK", "1")]));
    }
    if small {
        v.push(("scalar kernels only (BURITI_FORCE_GENERIC=1)", vec![("BURITI_FORCE_GENERIC", "1")]));
    }
    v
}

/// Does this verdict of the golden comparison call for the variants? Only a real difference from the golden does.
pub fn wanted(verdict: &str) -> bool {
    verdict.starts_with("diverges")
}

pub async fn run(ctx: &Ctx, done: &[(ModelRef, Outcome)]) {
    let j = &ctx.job;
    // the smallest model that differs from its golden (the list is sorted by size)
    let Some((m, base)) = done.iter().find(|(m, o)| o.loaded && wanted(&o.verdict) && m.size / 1_048_576 <= MAX_MB) else {
        return;
    };
    let Some(gd) = super::model::find_golden(ctx, m).await else { return };
    let g = Some(m.name.as_str());
    j.step("models", &format!("Variants for {}", m.name));
    j.line("models", &format!("{}: the answers differ from the golden ({}); the same prompts now run with one kernel switch changed at a time, to show which one matters", m.name, base.verdict));
    ctx.stop_engine().await;
    let small = m.size / 1_048_576 <= 1100;
    let mut fixed_by: Vec<&str> = vec![];
    for (label, envs) in variants(small) {
        if j.stopped() {
            return;
        }
        let mut slot: Option<tokio::process::Child> = None;
        let res = one(ctx, m, gd, label, &envs, g, &mut slot).await;
        if let Some(mut c) = slot {
            gpu::kill(&mut c).await;
        }
        match res {
            Ok(true) => fixed_by.push(label),
            Ok(false) => {}
            Err(e) if is_stop(&e) => return,
            Err(e) => j.item("models", Status::Finding, &format!("variant: {label}"), &clip(&e, 240), g),
        }
    }
    if fixed_by.is_empty() {
        j.item("models", Status::Finding, "variants summary", "no single switch made the answers equal to the golden: the difference is not in one of the switches tried (or it is a float-order difference of this CPU family)", g);
    } else {
        j.item("models", Status::Finding, "variants summary", &format!("the answers equal the golden when: {}. That switch is the place to look.", fixed_by.join("; ")), g);
    }
}

/// One variant. `Ok(true)` when every prompt equals the golden with it.
async fn one(ctx: &Ctx, m: &ModelRef, gd: &golden::Golden, label: &str, envs: &[(&str, &str)], g: Option<&str>, slot: &mut Option<tokio::process::Child>) -> Result<bool, String> {
    let j = &ctx.job;
    let home = ctx.tmp.join(format!("variant-{}", envs.iter().map(|(k, v)| format!("{k}-{v}")).collect::<Vec<_>>().join("_")));
    let keys = home.join("keys");
    std::fs::create_dir_all(&keys).map_err(|e| format!("could not create the scratch folder: {e}"))?;
    let port = std::net::TcpListener::bind(("127.0.0.1", 0)).and_then(|l| l.local_addr()).map(|a| a.port()).unwrap_or(0);
    if port == 0 {
        return Err("no free local port".to_string());
    }
    let s = Settings { engine_kind: "native".into(), processor: "cpu".into(), model_path: m.path.to_string_lossy().into_owned(), ctx_size: 2048, idle_unload: "never".into(), ..Settings::default() };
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
    crate::hardening::scrub_secrets_tokio(&mut cmd);
    for (k, v) in envs {
        cmd.env(k, v);
    }
    #[cfg(windows)]
    cmd.creation_flags(0x0800_0000);
    // the battery can be killed in the middle: its child must not stay behind with a model in memory
    cmd.env(crate::child_guard::PARENT_ENV, "1");
    crate::child_guard::before_spawn(&mut cmd);
    let child = cmd.spawn().map_err(|e| format!("could not start the child instance: {e}"))?;
    crate::child_guard::after_spawn(&child);
    *slot = Some(child);
    j.log(&format!("Variant '{label}': child instance started"));

    let t0 = std::time::Instant::now();
    let session = keys.join(format!("cli-session-{port}.json"));
    let mut token = String::new();
    loop {
        if let Some(c) = slot.as_mut() {
            if let Ok(Some(st)) = c.try_wait() {
                return Err(format!("the child instance ended early (exit code {:?})", st.code()));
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
                        Some("error") => return Err(format!("the model did not load: {}", clip(&crate::errcode::english(v["message"].as_str().unwrap_or("")), 200))),
                        _ => {}
                    }
                }
                Some(Err(_)) => {}
            }
        }
        if t0.elapsed() > CHILD_READY {
            return Err("the model did not load in time".to_string());
        }
        if j.sleep(Duration::from_secs(1)).await {
            return Err(super::STOPPED.to_string());
        }
    }
    // what the child's engine really chose with this switch
    let log_text = std::fs::read_to_string(&log_path).unwrap_or_default();
    for l in log_text.lines().filter(|l| l.contains("[native]") && (l.contains("NEON") || l.contains("repacked") || l.contains("kernels") || l.contains("experimental"))).take(6) {
        j.line("models", &format!("{} [{label}]: {}", m.name, clip(l, 200)));
    }
    let key = std::fs::read_to_string(keys.join("api-key.txt")).map(|s| s.trim().to_string()).map_err(|_| "the child instance has no API key file".to_string())?;
    let t = Target { base: format!("http://127.0.0.1:{port}"), key: Some(key) };
    let fixed = golden::fixed();
    let mut runs: Vec<(String, Vec<golden::Tok>)> = vec![];
    for p in &fixed.prompts {
        // asked as the golden was recorded and as the run of the model step was (the plain first choice)
        match ctx.chat(&t, &p.text, fixed.n_tokens, fixed.top_logprobs, Some(golden::plain_request())).await {
            Ok(c) => runs.push((p.id.clone(), c.tokens)),
            Err(e) if is_stop(&e) => return Err(e),
            Err(e) => j.item("models", Status::Fail, &format!("variant '{label}', prompt '{}'", p.id), &clip(&e, 200), g),
        }
    }
    let (cmps, verdict) = golden::compare_run(gd, &runs, fixed.n_tokens as usize);
    let mut all_same = !cmps.is_empty();
    for c in &cmps {
        match c.first_divergence {
            None => j.item("models", Status::Pass, &format!("variant '{label}', prompt '{}'", c.prompt_id), "the same tokens as the golden", g),
            Some(n) => {
                all_same = false;
                j.item(
                    "models",
                    Status::Finding,
                    &format!("variant '{label}', prompt '{}'", c.prompt_id),
                    &format!("still differs from the golden at token {n}{}", c.gap.map_or(String::new(), |x| format!(" (gap {x:.4}, largest drift before it {:.4})", c.max_abs_dlogprob_before))),
                    g,
                );
            }
        }
    }
    j.line("models", &format!("{}: variant '{label}': verdict {verdict}", m.name));
    Ok(all_same)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A53-VARIANTS: only a real difference from the golden calls for the variants, and every variant changes at least one switch of the project's own
    /// diagnostic variables (a variant with no variable would rerun the same thing and prove nothing).
    #[test]
    fn a53_variants_run_only_for_a_real_difference_and_each_changes_a_switch() {
        assert!(wanted("diverges late") && wanted("diverges early"));
        for v in ["same", "no golden", "does not fit", "load failed", "fell back to llama.cpp", ""] {
            assert!(!wanted(v), "{v}");
        }
        for small in [true, false] {
            let list = variants(small);
            assert!(!list.is_empty());
            for (label, envs) in &list {
                assert!(!label.is_empty() && !envs.is_empty());
                assert!(envs.iter().all(|(k, v)| k.starts_with("BURITI_") && !v.is_empty()), "{label}");
            }
            let mut labels: Vec<&str> = list.iter().map(|(l, _)| *l).collect();
            labels.sort();
            labels.dedup();
            assert_eq!(labels.len(), list.len(), "labels are unique");
        }
        assert!(variants(true).iter().any(|(_, e)| e.iter().any(|(k, _)| *k == "BURITI_FORCE_GENERIC")));
        assert!(!variants(false).iter().any(|(_, e)| e.iter().any(|(k, _)| *k == "BURITI_FORCE_GENERIC")), "the scalar path is only tried for small models");
    }
}
