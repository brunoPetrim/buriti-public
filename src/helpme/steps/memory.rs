//! Step "memory": does the memory of a model come back when it is unloaded, and does it stay back after several times? And: how long does a load
//! take the first time and when the file is already in the system's cache?
//!
//! One small model in a fresh child process: load, one answer, unload, wait, three times. The figures are the ones the system gives: on macOS
//! the child writes them itself (`BURITI_DIAG=1`: footprint, resident, malloc in use; `memory_line` in `src/native/mod.rs`), elsewhere the resident
//! memory of the process. On macOS a second child does the same with Apple Accelerate, which keeps buffers of its own.

use std::time::{Duration, Instant};

use serde_json::json;

use super::{child, gpu, is_stop, model::ModelRef, speed, speed_hooks as hooks, speed_prompt, Ctx};
use crate::{config::Settings, helpme::report::Status};

pub const CYCLES: usize = 3;
/// One child, all its cycles.
const LIMIT: Duration = Duration::from_secs(15 * 60);
/// Growth from the first cycle to the last below this is not called one.
const SLACK_MB: u64 = 60;

/// `footprint` or, off macOS, the resident memory, in MB, out of the last memory line of the child's log.
pub fn footprint_of(line: &str) -> Option<u64> {
    let rest = &line[line.find("phys_footprint ")? + "phys_footprint ".len()..];
    rest.split_whitespace().next()?.parse().ok()
}

/// Reads the memory held after each unload. Growing every time is a leak; a level that stays is what the program keeps once.
pub fn judge(held: &[u64], file_mb: u64) -> (Status, String) {
    let list = held.iter().map(|h| format!("{h} MB")).collect::<Vec<_>>().join(", ");
    if held.len() < 2 {
        return (Status::Skipped, format!("not enough cycles to compare ({list})"));
    }
    let (first, last) = (held[0], held[held.len() - 1]);
    let grows = last.saturating_sub(first) > SLACK_MB.max(file_mb / 10) && !plant(1);
    if grows {
        (Status::Finding, format!("the memory held after an unload GROWS: {list}"))
    } else {
        (Status::Pass, format!("the memory held after an unload does not grow: {list}"))
    }
}

/// `phys_footprint` of THIS process in MB (the Activity Monitor number), macOS only. The model and MLX steps load the model in this very process,
/// so there is no log of a child to read the engine's memory line from: this is the call behind that line (`vm_info_now` in `src/native/mod.rs`:
/// `task_info`, flavor 22, phys_footprint at byte 144, 8-byte words).
#[cfg(target_os = "macos")]
pub fn footprint_now_mb() -> Option<u64> {
    extern "C" {
        static mach_task_self_: u32;
        fn task_info(task: u32, flavor: i32, info: *mut i32, count: *mut u32) -> i32;
    }
    const TASK_VM_INFO: i32 = 22;
    let mut buf = [0u64; 64];
    let mut count: u32 = (buf.len() * 2) as u32; // in 4-byte words (natural_t)
    // SAFETY: the buffer holds `count` 4-byte words; task_info writes at most that many and sets `count` to what it wrote.
    let kr = unsafe { task_info(mach_task_self_, TASK_VM_INFO, buf.as_mut_ptr() as *mut i32, &mut count) };
    (kr == 0 && count as usize / 2 >= 19).then(|| buf[18] >> 20)
}
#[cfg(not(target_os = "macos"))]
pub fn footprint_now_mb() -> Option<u64> {
    None
}

/// The verdict of "memory after unload" of the model and MLX steps. `left` = resident MB above the level before the load, 30 s after the unload;
/// `footprint_left` = the same for `phys_footprint`, when the system gives it. On macOS the resident size still counts pages the program gave back
/// and the system has not taken yet (reusable): a real Apple M5 reported 206 to 450 MB "above the start" from it while the footprint was 12 to 54 MB
/// (report of 2026-12-30). So on macOS the footprint is the judge when it is known; everywhere else, and without it, the resident size is.
pub fn after_unload(left: u64, allowed: u64, footprint_left: Option<u64>, macos: bool) -> (Status, String) {
    if let Some(fp) = footprint_left.filter(|_| macos && !plant(15)) {
        return if fp <= allowed {
            (Status::Pass, format!("footprint (phys_footprint, what the program really holds) {fp} MB above the starting level (allowed: {allowed} MB); the resident size is {left} MB above it, but on macOS that still counts pages the system can take back (reusable)"))
        } else {
            (Status::Finding, format!("footprint (phys_footprint) {fp} MB above the starting level 30 s after unloading (allowed: {allowed} MB; resident size {left} MB above it): memory may not be returned to the system"))
        };
    }
    if left <= allowed {
        (Status::Pass, format!("{left} MB above the starting level (allowed: {allowed} MB)"))
    } else {
        (Status::Finding, format!("{left} MB above the starting level 30 s after unloading (allowed: {allowed} MB): memory may not be returned to the system"))
    }
}

async fn rss_of(pid: Option<u32>) -> u64 {
    let Some(pid) = pid.map(sysinfo::Pid::from_u32) else { return 0 };
    let mut sys = sysinfo::System::new();
    sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
    sys.process(pid).map_or(0, |p| p.memory() / 1_048_576)
}

pub async fn run(ctx: &Ctx, m: Option<&ModelRef>) {
    let j = &ctx.job;
    j.step("memory", "Memory after unloading, and load time");
    j.touch("memory");
    let Some(m) = m else {
        j.item("memory", Status::Skipped, "memory after unloading", "no small GGUF model was tested", None);
        return;
    };
    ctx.stop_engine().await;
    let mut kinds: Vec<(&str, Vec<(&'static str, String)>)> = vec![("default", vec![])];
    if cfg!(target_os = "macos") {
        kinds.push(("with Apple Accelerate", vec![(hooks::ACCELERATE, "1".to_string())]));
    }
    for (what, mut env) in kinds {
        if j.stopped() {
            return;
        }
        let need = speed::ram_needed_mb(m.size);
        let free = super::machine::basic(&ctx.st).ram_free_mb;
        if free < need {
            j.item("memory", Status::Skipped, what, &format!("only {free} MB of memory are free and {need} MB are needed"), Some(&m.name));
            continue;
        }
        env.push(("BURITI_DIAG", "1".to_string()));
        let mut slot = None;
        let res = tokio::time::timeout(LIMIT, cycles(ctx, m, what, &env, &mut slot)).await.unwrap_or_else(|_| Err(format!("it did not end within {} minutes and was stopped", LIMIT.as_secs() / 60)));
        if let Some(mut c) = slot {
            gpu::kill(&mut c).await;
        }
        match res {
            Ok(held) => {
                let (st, d) = judge(&held, m.size / 1_048_576);
                j.item("memory", st, &format!("{what}: {CYCLES} times load, answer, unload"), &d, Some(&m.name));
            }
            Err(e) if is_stop(&e) => return,
            Err(e) => j.item("memory", Status::Fail, what, &super::clip(&e, 240), Some(&m.name)),
        }
    }
}

async fn cycles(ctx: &Ctx, m: &ModelRef, what: &str, env: &[(&'static str, String)], slot: &mut Option<tokio::process::Child>) -> Result<Vec<u64>, String> {
    let j = &ctx.job;
    let s = Settings { engine_kind: "native".into(), processor: "cpu".into(), model_path: m.path.to_string_lossy().into_owned(), ctx_size: 2048, idle_unload: "never".into(), ..Settings::default() };
    let t0 = Instant::now();
    let up = child::start(ctx, &format!("memory-{}", what.replace(' ', "-")), Some(&s), env, slot).await?;
    let mut loads = vec![t0.elapsed().as_secs_f64()];
    let pid = slot.as_ref().and_then(|c| c.id());
    let mut held = vec![];
    for cycle in 0..CYCLES {
        j.step("memory", &format!("Memory after unloading, {what}: {} of {CYCLES}", cycle + 1));
        if cycle > 0 {
            let t = Instant::now();
            up.page(ctx, reqwest::Method::POST, "/api/engine/start", Some(json!({}))).await?;
            up.ready(ctx).await?;
            loads.push(t.elapsed().as_secs_f64());
        }
        ctx.speed_round(&up.target, &speed_prompt(cycle), 24, None).await?;
        let loaded = rss_of(pid).await;
        let seen = std::fs::read_to_string(&up.log).unwrap_or_default().len();
        up.page(ctx, reqwest::Method::POST, "/api/engine/stop", Some(json!({}))).await?;
        if j.sleep(crate::helpme::unload_wait(ctx.st.port)).await {
            return Err(super::STOPPED.to_string());
        }
        let rss = rss_of(pid).await;
        let log = std::fs::read_to_string(&up.log).unwrap_or_default();
        let lines: Vec<&str> = log.get(seen..).unwrap_or("").lines().filter(|l| l.contains("[native] memory ")).collect();
        for l in &lines {
            j.line("memory", &format!("{what}, cycle {}: {}", cycle + 1, super::clip(l.trim_start_matches("[native] "), 200)));
        }
        j.line("memory", &format!("{what}, cycle {}: resident memory of the process {loaded} MB with the model, {rss} MB after the unload", cycle + 1));
        held.push(lines.last().and_then(|l| footprint_of(l)).unwrap_or(rss));
    }
    j.line("memory", &format!("{what}, load time: {} (the first one includes the start of the program; the file may already have been in the system's cache, because the battery read it before: the first load right after a restart of the computer is slower)", loads.iter().map(|s| format!("{s:.1} s")).collect::<Vec<_>>().join(", ")));
    Ok(held)
}

/// Test-only, `BURITI_PLANT_A68_CHECKS=<n>`: 1 a growing memory is not reported, 2 a file others can read is not reported, 3 words that are wrong count
/// as right, 4 silence counts as speech, 5 a limited licence is not marked, 6 the disk rule ignores the biggest file, 7 a second family is not taken
/// for the GPU, 8 an error that does not go down counts as training, 9 the largest Whisper hears only one voice, 10 a model without a GPU path is not
/// known from the log, 11 a translation model does the file tasks, 12 a file without a chat template is compared in chat, 13 a model without tool
/// calling does the file tasks, 14 a file whose header has no chat template is compared in chat, 15 macOS judges the memory after an unload by the
/// resident size again, 16 a training step as fast as the processor's is not said to be the processor's, 17 the GPU against GPU rows run off macOS.
/// Never true outside tests.
pub fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A68_CHECKS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Fails with plant 1.
    #[test]
    fn memory_that_grows_each_time_is_a_finding_and_a_level_that_stays_is_not() {
        assert_eq!(judge(&[250, 262, 255], 400).0, Status::Pass);
        assert_eq!(judge(&[700, 260, 250], 400).0, Status::Pass);
        assert_eq!(judge(&[250, 650, 1050], 400).0, Status::Finding);
        assert_eq!(judge(&[250], 400).0, Status::Skipped);
    }

    #[test]
    fn the_footprint_is_read_from_the_line_of_the_engine() {
        let l = "[native] memory 25 s after unload: macOS vm: resident 712 MiB, reusable 460 MiB, phys_footprint 246 MiB, malloc in use 31 MiB of 400 MiB held";
        assert_eq!(footprint_of(l), Some(246));
        assert_eq!(footprint_of("something else"), None);
    }

    /// Fails with plant 15. The line is the one a real Apple M5 wrote (report of 2026-12-30): the old rule called its 228 MB a finding.
    #[test]
    fn a73_on_macos_the_footprint_judges_the_memory_after_an_unload() {
        let l = "[native] memory 25 s after unload: macOS vm: resident 228 MiB, reusable 163 MiB, phys_footprint 49 MiB, malloc in use 9 MiB of 120 MiB held";
        let (resident, allowed) = (228, 200);
        let (st, d) = after_unload(resident, allowed, footprint_of(l), true);
        assert_eq!(st, Status::Pass, "{d}");
        assert!(d.contains("49 MB") && d.contains("228 MB") && d.contains("allowed: 200 MB"), "both numbers are said: {d}");
        // a footprint that stays is still a finding, with both numbers
        let (st, d) = after_unload(resident, allowed, Some(450), true);
        assert_eq!(st, Status::Finding, "{d}");
        assert!(d.contains("450 MB") && d.contains("228 MB"), "{d}");
        // the old rule: other systems, and macOS when the footprint is not known
        assert_eq!(after_unload(resident, allowed, footprint_of(l), false).0, Status::Finding);
        assert_eq!(after_unload(resident, allowed, None, true).0, Status::Finding);
        assert_eq!(after_unload(150, allowed, None, false), (Status::Pass, "150 MB above the starting level (allowed: 200 MB)".to_string()));
        assert!(after_unload(resident, allowed, None, false).1.starts_with("228 MB above the starting level 30 s after unloading (allowed: 200 MB)"));
    }
}
