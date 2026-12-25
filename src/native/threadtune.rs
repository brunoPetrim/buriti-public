//! Autotuned thread count of the own engine (roadmap P22, round a55). WRITTEN, NOT MEASURED, OFF BY DEFAULT.
//!
//! Today `threads = 0` ("auto" in the settings) means one thread per logical processor (`available_parallelism`): 4 threads on the 2 core,
//! 4 thread development laptop, and every core of a hybrid processor (efficiency cores included; the rayon splits are equal, so the slowest
//! core of a barrier sets the pace). With `BURITI_AUTOTUNE_THREADS=1` (environment only) "auto" instead means:
//!   * one thread per PHYSICAL core (the two hardware threads of a core share its vector units and its L1/L2, the kernels are bound by both);
//!   * on a hybrid processor, only the performance cores, when the operating system tells how many there are (Linux: the capacity or the maximum
//!     frequency of each cpu in sysfs; macOS: `hw.perflevel0.logicalcpu` through the `sysctl` tool of the system; Windows: not exposed to std, so
//!     no hybrid awareness there, the count stays "one per physical core");
//!   * never above the logical processors, never below 1.
//! A number set by the user in the settings (`threads > 0`) always wins; the choice is logged once. No crate beyond `sysinfo` (already a
//! dependency, for the physical core count). The evidence is only the old llama.cpp comparison on the development laptop (DECISIONS D-lines
//! with "CPU 2 threads" 15.2 against "CPU 4 threads" 15.8 tok/s for llama.cpp, i.e. no gain from the second hardware thread of each core
//! there); nothing was measured for Buriti, so the switch stays off until the lead runs it paired.

use std::sync::OnceLock;

/// What the machine looks like.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Topology {
    pub logical: usize,
    /// physical cores (`None` = unknown)
    pub physical: Option<usize>,
    /// logical processors that belong to the performance class, only when the cores are not all alike (`None` = unknown or all alike)
    pub perf_logical: Option<usize>,
}

/// The thread count for a topology (pure).
pub(crate) fn choose(t: &Topology) -> usize {
    let logical = t.logical.max(1);
    let physical = t.physical.filter(|&p| p >= 1).map_or(logical, |p| p.min(logical));
    let mut n = physical;
    if plant() != 2 {
        if let Some(p) = t.perf_logical.filter(|&p| p >= 1 && p < logical) {
            // the efficiency cores have one hardware thread each: the performance cores are the physical cores minus those
            let e = logical - p;
            n = physical.saturating_sub(e).max(1);
        }
    }
    if plant() == 1 {
        n = logical; // planted: the topology is ignored
    }
    if plant() == 3 {
        return n + logical; // planted: no clamp to the logical processors
    }
    n.clamp(1, logical)
}

/// How many of the cpus belong to the top class, given one number per cpu (capacity or maximum frequency); `None` when they are all alike.
/// A cpu is of the top class when it reaches 90% of the best (the favoured cores of one class differ by a few percent).
pub(crate) fn perf_count(values: &[u64]) -> Option<usize> {
    let max = *values.iter().max()?;
    if max == 0 {
        return None;
    }
    let top = values.iter().filter(|&&v| v * 10 >= max * 9).count();
    if top == values.len() {
        None
    } else {
        Some(top)
    }
}

#[cfg(target_os = "linux")]
fn detect_perf_logical() -> Option<usize> {
    let mut cap = Vec::new();
    let mut freq = Vec::new();
    for e in std::fs::read_dir("/sys/devices/system/cpu").ok()?.flatten() {
        let name = e.file_name().to_string_lossy().to_string();
        let is_cpu = name.len() > 3 && name.starts_with("cpu") && name[3..].chars().all(|c| c.is_ascii_digit());
        if !is_cpu {
            continue;
        }
        let read = |rel: &str| std::fs::read_to_string(e.path().join(rel)).ok().and_then(|s| s.trim().parse::<u64>().ok());
        if let Some(c) = read("cpu_capacity") {
            cap.push(c);
        }
        if let Some(f) = read("cpufreq/cpuinfo_max_freq") {
            freq.push(f);
        }
    }
    perf_count(&cap).or_else(|| perf_count(&freq))
}

#[cfg(target_os = "macos")]
fn detect_perf_logical() -> Option<usize> {
    // Apple Silicon: perflevel0 is the performance cluster; an Intel Mac has no such key (the command fails: None)
    let out = std::process::Command::new("/usr/sbin/sysctl").args(["-n", "hw.perflevel0.logicalcpu"]).output().ok()?;
    if !out.status.success() {
        return None;
    }
    String::from_utf8_lossy(&out.stdout).trim().parse::<usize>().ok().filter(|&n| n >= 1)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn detect_perf_logical() -> Option<usize> {
    None
}

/// The topology of this machine (read once).
pub(crate) fn topology() -> Topology {
    static V: OnceLock<Topology> = OnceLock::new();
    *V.get_or_init(|| {
        let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
        let physical = sysinfo::System::new().physical_core_count();
        Topology { logical, physical, perf_logical: detect_perf_logical().filter(|&p| p < logical) }
    })
}

/// `BURITI_AUTOTUNE_THREADS=1` (environment only; "0" and empty mean off).
pub(crate) fn enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_AUTOTUNE_THREADS").map_or(false, |v| !v.is_empty() && v != "0"))
}

/// The thread count when the setting is "auto" (0): one per logical processor, or the autotuned count when the switch is on.
pub(crate) fn auto_threads() -> usize {
    let logical = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    if !enabled() {
        return logical;
    }
    let topo = topology();
    let n = choose(&topo);
    static LOGGED: OnceLock<()> = OnceLock::new();
    LOGGED.get_or_init(|| {
        eprintln!("[native] thread autotune: {n} threads (logical {}, physical {:?}, performance-class logical {:?})", topo.logical, topo.physical, topo.perf_logical);
    });
    n
}

/// Planted bugs of round a55 (`BURITI_PLANT_A55_THR=<n>`, test builds only): 1 the topology is ignored (one per logical processor), 2 a
/// hybrid processor is treated like a plain one, 3 the count is not clamped to the logical processors.
#[cfg(test)]
fn plant() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A55_THR").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

#[cfg(not(test))]
#[inline(always)]
fn plant() -> u32 {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn topo(logical: usize, physical: Option<usize>, perf_logical: Option<usize>) -> Topology {
        Topology { logical, physical, perf_logical }
    }

    #[test]
    fn threadtune_two_cores_four_threads_picks_two() {
        assert_eq!(choose(&topo(4, Some(2), None)), 2);
    }

    #[test]
    fn threadtune_without_topology_it_is_one_per_logical_processor() {
        assert_eq!(choose(&topo(4, None, None)), 4);
        assert_eq!(choose(&topo(8, Some(0), None)), 8, "a zero physical count is no information");
    }

    #[test]
    fn threadtune_never_exceeds_the_logical_processors_nor_drops_below_one() {
        assert_eq!(choose(&topo(2, Some(16), None)), 2, "a physical count above the logical one is wrong data");
        assert_eq!(choose(&topo(1, Some(1), None)), 1);
        assert_eq!(choose(&topo(0, None, None)), 1);
        assert_eq!(choose(&topo(8, Some(8), Some(3))), 3);
    }

    #[test]
    fn threadtune_hybrid_uses_only_the_performance_cores() {
        // 8 performance cores with two threads each plus 8 efficiency cores: 24 logical, 16 physical, 16 logical of the top class
        assert_eq!(choose(&topo(24, Some(16), Some(16))), 8);
        // 4 + 4 without hardware threads
        assert_eq!(choose(&topo(8, Some(8), Some(4))), 4);
        // Apple Silicon 4 + 4: sysctl says 4 performance logical
        assert_eq!(choose(&topo(8, Some(8), Some(4))), 4);
        // every core of the same class: the plain rule
        assert_eq!(choose(&topo(8, Some(4), Some(8))), 4);
    }

    #[test]
    fn threadtune_perf_count_finds_the_top_class() {
        assert_eq!(perf_count(&[]), None);
        assert_eq!(perf_count(&[0, 0]), None);
        assert_eq!(perf_count(&[5000, 4900, 5000, 4800]), None, "the favoured cores of one class are not a second class");
        assert_eq!(perf_count(&[5000, 5000, 3800, 3800, 3800, 3800]), Some(2));
        assert_eq!(perf_count(&[1024, 1024, 512, 512, 1024, 512]), Some(3));
        assert_eq!(perf_count(&[4900, 4900, 4000, 4000]), Some(2), "an efficiency class at 82% of the best is still a class");
    }

    #[test]
    fn threadtune_the_live_topology_is_sane_and_the_switch_is_off_by_default() {
        let t = topology();
        assert!(t.logical >= 1);
        if let Some(p) = t.physical {
            assert!(p >= 1);
        }
        let n = choose(&t);
        assert!(n >= 1 && n <= t.logical);
        if std::env::var_os("BURITI_AUTOTUNE_THREADS").is_none() {
            assert!(!enabled());
            assert_eq!(auto_threads(), std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2));
        }
    }
}
