//! Thread count of the own engine when the setting is "auto".
//!
//! 1. Cores all alike: one thread per logical processor (measured: one per physical core is 13 to 15% slower on the development laptop).
//! 2. Two kinds of cores (`settle`, A68): the work is split in equal parts, so the slow cores can hold the fast ones back, or help; it depends on
//!    the processor. Nothing is guessed: right after the load the model computes a few tokens with every logical processor and with the
//!    performance cores only, and the faster way stays. Only on such processors (well under a second for a small model); the result is kept for
//!    the next load of the same model size. `BURITI_AUTOTUNE_THREADS=0` turns this off.
//!    The rule (`perf_only_wins`, a75). The first real processor of this kind that reported (an Apple M5, 4 + 6 cores, version 0.9.11, Gemma 3
//!    270M Q8_0, on battery) showed the older rule wrong: its line was "10 threads decode in 5.8 ms and read 32 tokens in 17 ms, 4 threads in
//!    5.3 ms and 20 ms; using 4", and then the real prompt of 464 tokens was read 1.48 times faster with 10 threads (998.6 against 673.4
//!    tokens a second) while the answer was the same (67.8 against 66.7, inside the 3% noise of that report). So the 9% of the decode was
//!    not there, and a third of the prompt speed was given away for it. (In that process the NEON attention had been switched off by a false
//!    alarm of its check, so both rows ran the scalar attention: how much of the 1.48 stays after that fix is NOT known.) Now:
//!      * the decode time is the MEDIAN of 8 single tokens after 4 that are not counted (it was the fastest of 4: one lucky token decided);
//!      * the fast cores alone must write the answer at least 10% faster (it was 5%);
//!      * that gain, in percent, must be at least twice what the prompt loses, and the prompt may never lose 25% or more.
//!    With the numbers of that M5 line the rule keeps the 10 threads. Cost: 12 single tokens instead of 4, for each of the two pools,
//!    twice: 32 more tokens of an answer per load (about 0.18 s on that Mac and model, by arithmetic, not measured).
//!    NOT DONE: one number of threads for the prompt and another for the answer (the engine has one pool for both).
//! 3. `BURITI_AUTOTUNE_THREADS=1`: the older experiment below.
//!
//! The experiment (roadmap P22, round a55), OFF BY DEFAULT:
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

/// Windows: every core has an efficiency class; a higher one is a faster core (`GetLogicalProcessorInformationEx`, cores only).
#[cfg(windows)]
fn detect_perf_logical() -> Option<usize> {
    extern "system" {
        fn GetLogicalProcessorInformationEx(relation: i32, buffer: *mut u8, length: *mut u32) -> i32;
    }
    let mut len = 0u32;
    // SAFETY: with no buffer the call only writes the size it needs.
    unsafe { GetLogicalProcessorInformationEx(0, std::ptr::null_mut(), &mut len) };
    if len == 0 || len > 1 << 20 {
        return None;
    }
    let mut buf = vec![0u8; len as usize];
    // SAFETY: `buf` has the `len` bytes the call may write.
    if unsafe { GetLogicalProcessorInformationEx(0, buf.as_mut_ptr(), &mut len) } == 0 {
        return None;
    }
    perf_of_classes(&core_classes(&buf[..(len as usize).min(buf.len())], std::mem::size_of::<usize>()))
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
fn detect_perf_logical() -> Option<usize> {
    None
}

/// `(efficiency class, logical processors)` of each core in the records Windows returns: relationship u32, size u32, flags u8, class u8, 20
/// reserved bytes, group count u16, then one mask of `word` bytes (and 8 more bytes) per group.
#[cfg_attr(not(windows), allow(dead_code))]
fn core_classes(buf: &[u8], word: usize) -> Vec<(u8, usize)> {
    let mut out = Vec::new();
    let mut p = 0;
    while let Some(h) = buf.get(p..p + 32) {
        let size = u32::from_le_bytes([h[4], h[5], h[6], h[7]]) as usize;
        let groups = u16::from_le_bytes([h[30], h[31]]) as usize;
        let Some(rec) = buf.get(p..p + size).filter(|_| size >= 32) else { break };
        let bits = (0..groups).filter_map(|g| rec.get(32 + g * (word + 8)..32 + g * (word + 8) + word)).flatten().map(|b| b.count_ones() as usize).sum();
        if h[..4] == [0; 4] {
            out.push((h[9], bits));
        }
        p += size;
    }
    out
}

/// The logical processors of the top class; `None` when all the cores are alike.
#[cfg_attr(not(windows), allow(dead_code))]
fn perf_of_classes(cores: &[(u8, usize)]) -> Option<usize> {
    let top = cores.iter().map(|c| c.0).max()?;
    if cores.iter().all(|c| c.0 == top) {
        return None;
    }
    let n = cores.iter().filter(|c| c.0 == top || plant68(1)).map(|c| c.1).sum();
    (n > 0).then_some(n)
}

/// Seconds of a few decoded tokens and of one batch of a prompt.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Times {
    pub decode: f64,
    pub prefill: f64,
}

/// The fast cores alone must write a token of the answer this many times faster. On the one real processor seen (see the head of the file) a
/// measured 9% was nothing in the real answer, whose noise was 3%.
const DECODE_GAIN: f64 = 1.10;
/// The gain of the answer, in percent, must be this many times what the prompt loses: on that processor the short measurement showed the
/// answer better than it was and the prompt better than it was (a loss of 1.18 times here, 1.48 times with the real prompt).
const WEIGH: f64 = 2.0;
/// The prompt never loses this much, whatever the answer gains.
const PREFILL_CAP: f64 = 1.25;
/// Single tokens timed after a batch, and how many of the first ones are not counted.
const DECODES: usize = 12;
const DECODES_SKIPPED: usize = 4;

/// The time of one token of an answer from the times of several: their median (the mean of the two middle ones of an even count). The
/// fastest one says what a token CAN take, the answer is written at what a token usually takes. Nothing measured: `f64::MAX`.
pub(crate) fn typical(xs: &[f64]) -> f64 {
    if xs.is_empty() || xs.iter().any(|x| !x.is_finite()) {
        return f64::MAX;
    }
    let mut v = xs.to_vec();
    v.sort_by(|a, b| a.total_cmp(b));
    if plant75() == 3 {
        return v[0]; // planted: the fastest token, as before a75
    }
    let m = v.len() / 2;
    if v.len() % 2 == 1 {
        v[m]
    } else {
        v[m - 1] / 2.0 + v[m] / 2.0
    }
}

/// Are the performance cores alone the better choice? They must win where the person waits the longest, the writing of the answer, clearly
/// (`DECODE_GAIN`), and by at least `WEIGH` times what the reading of the prompt loses, which is never `PREFILL_CAP` or more. A time that
/// is not a positive finite number keeps every thread.
pub(crate) fn perf_only_wins(all: Times, perf: Times) -> bool {
    if ![all.decode, all.prefill, perf.decode, perf.prefill].iter().all(|x| x.is_finite() && *x > 0.0) {
        return false;
    }
    let gain = all.decode / perf.decode;
    let loss = perf.prefill / all.prefill;
    let need = if plant75() == 1 { 1.05 } else { DECODE_GAIN };
    let faster = gain >= need || plant68(2);
    let worth = plant75() == 2 || gain - 1.0 >= WEIGH * (loss - 1.0);
    faster && worth && loss < PREFILL_CAP
}

/// On a processor with two kinds of cores: the pool and the number of threads to use, measured with the loaded model. Else what came in.
pub(crate) fn settle(model: &super::model::Model, pool: rayon::ThreadPool, threads: usize) -> (rayon::ThreadPool, usize) {
    if std::env::var_os("BURITI_AUTOTUNE_THREADS").is_some_and(|v| !v.is_empty()) {
        return (pool, threads); // turned off, or the older experiment chose already
    }
    let Some(perf) = topology().perf_logical.filter(|&p| p >= 1 && p < threads) else { return (pool, threads) };
    static KNOWN: std::sync::Mutex<Vec<((usize, usize, usize), usize)>> = std::sync::Mutex::new(Vec::new());
    let key = (model.cfg.n_layer, model.cfg.n_embd, model.cfg.n_ff);
    let known = KNOWN.lock().unwrap_or_else(|e| e.into_inner()).iter().find(|(k, _)| *k == key).map(|(_, n)| *n);
    let Ok(small) = rayon::ThreadPoolBuilder::new().num_threads(perf).build() else { return (pool, threads) };
    let n = known.unwrap_or_else(|| {
        let mut all = measure(model, &pool);
        let mut few = measure(model, &small);
        // the first run also paid for pages that were not in memory: once more, the best of two
        let again = (measure(model, &pool), measure(model, &small));
        all = Times { decode: all.decode.min(again.0.decode), prefill: all.prefill.min(again.0.prefill) };
        few = Times { decode: few.decode.min(again.1.decode), prefill: few.prefill.min(again.1.prefill) };
        let n = if perf_only_wins(all, few) { perf } else { threads };
        let line = format!("two kinds of cores: {threads} threads decode in {:.1} ms and read 32 tokens in {:.0} ms, {perf} threads in {:.1} ms and {:.0} ms; using {n}", all.decode * 1e3, all.prefill * 1e3, few.decode * 1e3, few.prefill * 1e3);
        eprintln!("[native] {line}");
        // a75: kept for the "Help us" battery, which prints it after each model (`report_line`)
        *LAST.lock().unwrap_or_else(|p| p.into_inner()) = Some(line);
        KNOWN.lock().unwrap_or_else(|e| e.into_inner()).push((key, n));
        n
    });
    if n == perf { (small, perf) } else { (pool, threads) }
}

/// One batch of 32 tokens and `DECODES` single ones in a cache of their own (nothing of a conversation is touched): the seconds of the batch
/// and of a typical single token (`typical` of the ones that count).
fn measure(model: &super::model::Model, pool: &rayon::ThreadPool) -> Times {
    let mut s = model.new_session(64); // 32 + DECODES positions are used
    let toks: Vec<u32> = (0..32u32).map(|i| (i * 37 + 11) % model.cfg.n_vocab.max(1) as u32).collect();
    pool.install(|| {
        let t = std::time::Instant::now();
        model.forward_batch(&mut s, &toks, 0, true);
        let prefill = t.elapsed().as_secs_f64();
        let mut each = [0f64; DECODES];
        for (i, e) in each.iter_mut().enumerate() {
            let t = std::time::Instant::now();
            model.forward(&mut s, toks[i % toks.len()], 32 + i, true);
            *e = t.elapsed().as_secs_f64();
        }
        Times { decode: typical(&each[DECODES_SKIPPED..]), prefill }
    })
}

/// Test hook `BURITI_PLANT_A68_THREADS`: 1 = every class counts as the top one, 2 = the time of the decode is not looked at.
#[cfg(test)]
fn plant68(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A68_THREADS").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
fn plant68(_n: u32) -> bool {
    false
}

/// Planted bugs of round a75 (`BURITI_PLANT_A75_THREADS=<n>`, test builds only, read once per process): 1 = the fast cores win with a
/// decode 5% faster (the rule before a75), 2 = the loss of the prompt is not weighed against the gain of the answer, 3 = the time of a
/// token is the fastest one, not the median.
#[cfg(test)]
fn plant75() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A75_THREADS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0))
}

#[cfg(not(test))]
#[inline(always)]
fn plant75() -> u32 {
    0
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

    /// One core as Windows describes it.
    fn core(class: u8, masks: &[u64]) -> Vec<u8> {
        let mut r = vec![0u8; 32];
        r[4..8].copy_from_slice(&((32 + 16 * masks.len()) as u32).to_le_bytes());
        r[9] = class;
        r[30..32].copy_from_slice(&(masks.len() as u16).to_le_bytes());
        for m in masks {
            r.extend_from_slice(&m.to_le_bytes());
            r.extend_from_slice(&[0; 8]);
        }
        r
    }

    #[test]
    fn threadtune_the_records_of_windows_give_the_threads_of_the_fast_cores() {
        // 2 fast cores of two threads, 4 slow ones of one
        let mut b = Vec::new();
        for m in [0b11u64, 0b1100] {
            b.extend(core(1, &[m]));
        }
        for i in 4..8 {
            b.extend(core(0, &[1 << i]));
        }
        assert_eq!(core_classes(&b, 8), vec![(1, 2), (1, 2), (0, 1), (0, 1), (0, 1), (0, 1)]);
        assert_eq!(perf_of_classes(&core_classes(&b, 8)), Some(4));
        assert_eq!(perf_of_classes(&core_classes(&[core(0, &[3]), core(0, &[12])].concat(), 8)), None, "all alike");
        assert_eq!(core_classes(&core(1, &[1, 3]), 8), vec![(1, 3)], "a core of two groups");
        // cut or wrong records end the reading, without a crash
        assert_eq!(core_classes(&b[..b.len() - 1], 8).len(), 5);
        let mut zero = core(1, &[1]);
        zero[4..8].fill(0);
        assert!(core_classes(&zero, 8).is_empty() && core_classes(&[], 8).is_empty());
        assert_eq!(perf_of_classes(&[]), None);
    }

    #[test]
    fn threadtune_the_fast_cores_alone_must_really_win() {
        let t = |decode, prefill| Times { decode, prefill };
        assert!(perf_only_wins(t(0.10, 0.5), t(0.08, 0.55)));
        assert!(!perf_only_wins(t(0.10, 0.5), t(0.098, 0.5)), "within the noise");
        assert!(!perf_only_wins(t(0.10, 0.5), t(0.12, 0.4)), "slower writing");
        assert!(!perf_only_wins(t(0.10, 0.5), t(0.08, 0.7)), "the prompt would take much longer");
    }

    /// The line of the real Apple M5 (0.9.11, Gemma 3 270M Q8_0): "10 threads decode in 5.8 ms and read 32 tokens in 17 ms, 4 threads in
    /// 5.3 ms and 20 ms; using 4". With the real prompt the 10 threads read 1.48 times faster and the answer was the same: the rule must keep
    /// them. The other cases are SYNTHETIC. Fails with `BURITI_PLANT_A75_THREADS=1` (5% is enough) and with `=2` (the prompt is not weighed).
    #[test]
    fn a75_threads_the_numbers_of_the_real_m5_keep_every_thread() {
        let t = |decode, prefill| Times { decode, prefill };
        let (all, few) = (t(0.0058, 0.017), t(0.0053, 0.020));
        assert!(!perf_only_wins(all, few), "9% of a short decode measurement is not a clear gain, and the prompt loses 18%");
        // even with a prompt that loses nothing, 9% is not enough (synthetic)
        assert!(!perf_only_wins(all, t(0.0053, 0.017)));
        // 7% faster, the prompt the same: the rule before a75 took the fast cores (synthetic)
        assert!(!perf_only_wins(t(0.107, 0.5), t(0.100, 0.5)));
        // a clear gain of the answer whose prompt loses more than half of it in percent: 17.6% against 20% (synthetic)
        assert!(!perf_only_wins(t(0.100, 0.5), t(0.085, 0.6)));
        // a clear gain that costs the prompt little, or nothing, or that helps it too (synthetic)
        assert!(perf_only_wins(t(0.100, 0.5), t(0.085, 0.53)));
        assert!(perf_only_wins(t(0.100, 0.5), t(0.090, 0.5)));
        assert!(perf_only_wins(t(0.100, 0.5), t(0.080, 0.4)));
        // a large gain does not buy a prompt 25% slower (synthetic)
        assert!(!perf_only_wins(t(0.100, 0.5), t(0.050, 0.63)));
        assert!(perf_only_wins(t(0.100, 0.5), t(0.050, 0.62)));
        // a time that is not a positive number keeps every thread
        for bad in [0.0, -1.0, f64::NAN, f64::INFINITY, f64::MAX * 2.0] {
            assert!(!perf_only_wins(t(bad, 0.5), t(0.05, 0.5)) && !perf_only_wins(t(0.1, bad), t(0.05, 0.5)), "{bad}");
            assert!(!perf_only_wins(t(0.1, 0.5), t(bad, 0.5)) && !perf_only_wins(t(0.1, 0.5), t(0.05, bad)), "{bad}");
        }
    }

    /// The time of a token is what a token usually takes. SYNTHETIC times in the shape of the M5 finding: with every thread one token of
    /// eight is fast (5.3 ms) and the others take 5.8; the fast cores alone take 5.7 every time. By the fastest token the fast cores look 7%
    /// SLOWER and by the usual one they are 2% faster; neither is a reason to change. Fails with `BURITI_PLANT_A75_THREADS=3`.
    #[test]
    fn a75_threads_the_time_of_a_token_is_the_median_not_the_fastest() {
        assert_eq!(typical(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(typical(&[4.0, 1.0, 3.0, 2.0]), 2.5);
        assert_eq!(typical(&[7.0]), 7.0);
        assert_eq!(typical(&[]), f64::MAX);
        assert_eq!(typical(&[1.0, f64::NAN, 2.0]), f64::MAX);
        let all = [0.0058, 0.0058, 0.0053, 0.0058, 0.0058, 0.0058, 0.0058, 0.0058];
        let few = [0.0057; 8];
        assert_eq!(typical(&all), 0.0058);
        assert_eq!(typical(&few), 0.0057);
        // one slow token (something else ran) changes nothing
        let mut odd = all;
        odd[6] = 0.050;
        assert_eq!(typical(&odd), 0.0058);
        // the other way round: the fast cores alone have one lucky token in eight, which by the fastest token would have been a gain of 16%
        let lucky = [0.0058, 0.0050, 0.0058, 0.0058, 0.0058, 0.0058, 0.0058, 0.0058];
        let t = |decode: f64| Times { decode, prefill: 0.017 };
        assert!(!perf_only_wins(t(typical(&all)), t(typical(&lucky))), "one lucky token is not a faster answer");
        assert!(DECODES - DECODES_SKIPPED >= 8 && 32 + DECODES <= 64, "the trial times at least 8 tokens and stays inside its cache");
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

/// a75: the last choice made on a processor with two kinds of cores, in the words of the log (`None`: no such choice was made in this process).
static LAST: std::sync::Mutex<Option<String>> = std::sync::Mutex::new(None);

/// The line of the last thread choice, for the report of the "Help us" battery.
pub(crate) fn report_line() -> Option<String> {
    LAST.lock().unwrap_or_else(|p| p.into_inner()).clone()
}
