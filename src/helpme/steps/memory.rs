//! Step "memory": does the memory of a model come back when it is unloaded, and does it stay back after several times? And: how long does a load
//! take the first time and when the file is already in the system's cache?
//!
//! One small model in a fresh child process: load, one answer, unload, wait, three times. The figures are the ones the system gives: on macOS
//! the child writes them itself (`BURITI_DIAG=1`: footprint, resident, malloc in use; `memory_line` in `src/native/mod.rs`), elsewhere the resident
//! memory of the process. On macOS a second child does the same with Apple Accelerate, which keeps buffers of its own.

use std::time::{Duration, Instant};

use serde_json::json;

use super::{a75_plant, child, gpu, is_stop, model::ModelRef, speed, speed_hooks as hooks, speed_prompt, Ctx};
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

/// The levels of the program's memory in one battery, in MB: before the first model of a series and 30 s after each unload. The model step and
/// the MLX step load their models in this very process, one after the other, so they share one list (`Job::mem`).
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Levels {
    /// what the levels are: `phys_footprint` (macOS) or the resident size; another kind starts a new series
    footprint: bool,
    /// before the first load of the series
    pub start: Option<u64>,
    /// 30 s after each unload, in the order of the models
    pub after: Vec<u64>,
}

/// When the level before a load is this far from the level after the last unload, something else worked in the program between the two models
/// (pictures, speech, another step): the earlier levels say nothing about this model, and a new series begins.
const SERIES_GAP_MB: u64 = 50;

/// Is the level after this unload evidence that memory GROWS? `before` and `now` are the levels before the load and 30 s after the unload;
/// `lv` holds the earlier ones of the series. The rule (a75):
///   * the first unload of a series is never a finding. One level cannot show growth: a program that has never loaded a model has no allocator
///     arenas and no thread pools yet, and what it keeps once is not a leak (the same reading as `judge` above);
///   * a level within `allowed` of the LOWEST level after an earlier unload is a PASS;
///   * a level further above it, but not above a level the program already had after an earlier unload, is a PASS: held by the allocator;
///   * a level further above it AND higher than after every earlier unload is a FINDING: the level grows.
/// Why: a real Apple M5 (0.9.11, report of 2026-12-31) got six findings from the old rule (`now - before > allowed`) while its footprint after
/// the unloads went 619, 276, 247, 235, 193, 210, 454, 374, 385, 458, 223, 604, 55, 286, 463, 564 MB, up and down, and the three cycles of the
/// step "memory" showed no growth: that rule compared every model with whatever the model before it had left. Not seen by this rule: growth
/// that stays under a high level an earlier unload left.
pub fn growth(lv: &Levels, what: &str, before: u64, now: u64, allowed: u64) -> (Status, String) {
    let start = lv.start.unwrap_or(before);
    let above_start = now.saturating_sub(start);
    if a75_plant(4) {
        // planted: the old rule
        let left = now.saturating_sub(before);
        return if left <= allowed { (Status::Pass, format!("{left} MB above the level before the load")) } else { (Status::Finding, format!("{left} MB above the level before the load")) };
    }
    let (Some(&low), Some(&high)) = (lv.after.iter().min(), lv.after.iter().max()) else {
        let first = "the first unload of a series of models, so there is no earlier one to compare with";
        return if above_start <= allowed {
            (Status::Pass, format!("{what} {now} MB 30 s after the unload, {above_start} MB above the starting level of {start} MB (allowed: {allowed} MB); {first}"))
        } else {
            (Status::Pass, format!("{what} {now} MB 30 s after the unload, {above_start} MB above the starting level of {start} MB (more than the {allowed} MB allowed for growth); {first}: one level cannot show growth, and a program that has loaded its first model keeps memory it did not have before (allocator, thread pools). The next unloads are compared with this level; a leak shows as a level that keeps rising"))
        };
    };
    let above_low = now.saturating_sub(low);
    let both = format!("{what} {now} MB 30 s after the unload: {above_low} MB above the lowest level after an earlier unload of this battery ({low} MB) and {above_start} MB above the starting level ({start} MB)");
    if above_low <= allowed {
        (Status::Pass, format!("{both}; allowed: {allowed} MB"))
    } else if now <= high {
        (Status::Pass, format!("{both}; that is more than the {allowed} MB allowed, but not above the {high} MB the program already had after an earlier unload: held by the allocator, no growth"))
    } else if a75_plant(5) {
        (Status::Pass, format!("{both}; allowed: {allowed} MB"))
    } else {
        (Status::Finding, format!("{both}; that is more than the {allowed} MB allowed AND higher than after every earlier unload (the highest was {high} MB): the level GROWS, memory may not be returned to the system"))
    }
}

/// The verdict of "memory after unload" of the model and MLX steps, and the new level put in `lv`. `rss` = the resident size before the load
/// and 30 s after the unload, `fp` = the same for `phys_footprint`, when the system gives it. On macOS the resident size still counts pages the
/// program gave back and the system has not taken yet (reusable): a real Apple M5 reported 206 to 450 MB "above the start" from it while the
/// footprint was 12 to 54 MB (report of 2026-12-30). So on macOS the footprint is the judge when it is known; everywhere else, and without it,
/// the resident size is. Whether a level is a finding: `growth`.
pub fn after_unload(lv: &mut Levels, allowed: u64, rss: (u64, u64), fp: Option<(u64, u64)>, macos: bool) -> (Status, String) {
    let fp = fp.filter(|_| macos && !plant(15));
    let (what, before, now) = match fp {
        Some((b, n)) => ("footprint (phys_footprint, what the program really holds)", b, n),
        None => ("resident size", rss.0, rss.1),
    };
    // another kind of number, or other work in the program since the last unload: a new series
    if lv.footprint != fp.is_some() || lv.after.last().is_some_and(|&last| before.abs_diff(last) > SERIES_GAP_MB) {
        *lv = Levels::default();
    }
    lv.footprint = fp.is_some();
    let (st, mut d) = growth(lv, what, before, now, allowed);
    if fp.is_some() {
        d.push_str(&format!(". The resident size is {} MB above its level before the load, but on macOS that still counts pages the system can take back (reusable)", rss.1.saturating_sub(rss.0)));
    }
    lv.start.get_or_insert(before);
    lv.after.push(now);
    (st, d)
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

    /// Fails with plant 15. The second line is the one a real Apple M5 wrote (report of 2026-12-30): the resident size called its 228 MB a finding
    /// while the footprint was 49 MB.
    #[test]
    fn a73_on_macos_the_footprint_judges_the_memory_after_an_unload() {
        let l = "[native] memory 25 s after unload: macOS vm: resident 228 MiB, reusable 163 MiB, phys_footprint 49 MiB, malloc in use 9 MiB of 120 MiB held";
        let allowed = 200;
        // two models: the first unload of a series is never a finding, so the second one is the one that tells the two numbers apart
        let two = |macos: bool, fp: bool| {
            let mut lv = Levels::default();
            after_unload(&mut lv, allowed, (500, 510), fp.then_some((100, 105)), macos);
            let r = after_unload(&mut lv, allowed, (510, 510 + 228), fp.then(|| (105, 105 + footprint_of(l).unwrap())), macos);
            assert_eq!(lv.after.len(), 2, "one series");
            r
        };
        let (st, d) = two(true, true);
        assert_eq!(st, Status::Pass, "{d}");
        assert!(d.contains("footprint (phys_footprint") && d.contains("49 MB above the lowest level") && d.contains("resident size is 228 MB above") && d.contains("allowed: 200 MB"), "both numbers are said: {d}");
        // the resident size judges on the other systems, and on macOS when the footprint is not known
        let (st, d) = two(false, true);
        assert_eq!(st, Status::Finding, "{d}");
        assert!(d.starts_with("resident size 738 MB") && d.contains("228 MB above the lowest level"), "{d}");
        assert_eq!(two(true, false).0, Status::Finding);
        assert_eq!(two(false, false).0, Status::Finding);
    }

    /// The footprints of a real Apple M5 30 s after each unload (0.9.11, report of 2026-12-31): the old rule made findings of the levels that
    /// were more than 200 MB above what the model BEFORE had left. Fails with `BURITI_PLANT_A75_HM=4`.
    #[test]
    fn a75_hm_levels_that_go_up_and_down_are_held_by_the_allocator_not_a_leak() {
        let seen = [619u64, 276, 247, 235, 193, 210, 454, 374, 385, 458, 223, 604, 55, 286, 463, 564];
        let (mut lv, mut before, mut held) = (Levels::default(), 164u64, vec![]);
        for (k, now) in seen.into_iter().enumerate() {
            let (st, d) = after_unload(&mut lv, 200, (before + 10, now + 10), Some((before, now)), true);
            assert_eq!(st, Status::Pass, "unload {} ({now} MB): {d}", k + 1);
            if d.contains("held by the allocator, no growth") {
                held.push(now);
            }
            if k == 0 {
                assert!(d.contains("455 MB above the starting level of 164 MB") && d.contains("the first unload of a series"), "{d}");
            }
            before = now;
        }
        assert_eq!(held, [454, 458, 604, 286, 463, 564], "the levels the old rule would have reported or that are far above the lowest one");
        assert_eq!((lv.start, lv.after.len()), (Some(164), 16));
        // both numbers are in the line: against the lowest earlier unload and against the start
        let (st, d) = growth(&lv, "footprint", 564, 600, 200);
        assert_eq!(st, Status::Pass);
        assert!(d.contains("545 MB above the lowest level after an earlier unload of this battery (55 MB)") && d.contains("436 MB above the starting level (164 MB)") && d.contains("not above the 619 MB"), "{d}");
        // a level within the margin of the lowest one needs no explanation
        let (st, d) = growth(&lv, "footprint", 564, 120, 200);
        assert!(st == Status::Pass && d.ends_with("allowed: 200 MB") && !d.contains("allocator"), "{d}");
    }

    /// Fails with `BURITI_PLANT_A75_HM=5`.
    #[test]
    fn a75_hm_a_level_that_keeps_rising_is_still_a_finding() {
        let mut lv = Levels::default();
        let mut got = vec![];
        let mut before = 150u64;
        for now in [300u64, 700, 1100, 1500] {
            let (st, d) = after_unload(&mut lv, 200, (before, now), None, false);
            got.push(st);
            if st == Status::Finding {
                assert!(d.contains("the level GROWS") && d.contains("higher than after every earlier unload"), "{d}");
            }
            before = now;
        }
        assert_eq!(got, [Status::Pass, Status::Finding, Status::Finding, Status::Finding], "the first unload sets the level, every rise after it is growth");
        // a slow leak: 60 MB more after every model passes the margin at the fifth unload
        let (mut lv, mut before, mut got) = (Levels::default(), 200u64, vec![]);
        for now in [250u64, 310, 370, 430, 490, 550] {
            got.push(after_unload(&mut lv, 200, (before, now), None, false).0);
            before = now;
        }
        assert_eq!(got, [Status::Pass, Status::Pass, Status::Pass, Status::Pass, Status::Finding, Status::Finding]);
        // a new highest level after levels that went up and down is growth too, with both numbers
        let lv = Levels { footprint: false, start: Some(164), after: vec![619, 276, 193] };
        let (st, d) = growth(&lv, "resident size", 193, 900, 200);
        assert_eq!(st, Status::Finding, "{d}");
        assert!(d.contains("707 MB above the lowest level") && d.contains("(193 MB)") && d.contains("736 MB above the starting level (164 MB)") && d.contains("the highest was 619 MB"), "{d}");
    }

    /// Other work in the program between two models (pictures, speech) starts a new series: its first unload is compared with nothing.
    #[test]
    fn a75_hm_a_level_moved_by_other_work_starts_a_new_series() {
        let mut lv = Levels::default();
        after_unload(&mut lv, 200, (200, 300), None, false);
        after_unload(&mut lv, 200, (300, 320), None, false);
        assert_eq!(lv.after, [300, 320]);
        // the level before this load is 580 MB above the last unload: not this model's doing
        let (st, d) = after_unload(&mut lv, 200, (900, 1150), None, false);
        assert_eq!(st, Status::Pass, "{d}");
        assert!(d.contains("the first unload of a series") && d.contains("250 MB above the starting level of 900 MB"), "{d}");
        assert_eq!((lv.start, lv.after.clone()), (Some(900), vec![1150]));
        // the same model again right after it: now there is a level to compare with
        assert_eq!(after_unload(&mut lv, 200, (1150, 1500), None, false).0, Status::Finding);
        // another kind of number is a new series as well
        assert_eq!(after_unload(&mut lv, 200, (1500, 1900), Some((700, 1100)), true).0, Status::Pass);
        assert_eq!((lv.start, lv.after.clone()), (Some(700), vec![1100]));
    }
}
