//! Available memory, with a fallback for macOS.
//!
//! Found on 2026-12-22 in the first "Help us" report from a real Mac (Apple M1 Pro, 16 GB): `sysinfo::System::available_memory()`
//! answered 0, so the report printed "0 MB available now" and every place that computes "used = total - available" (the RAM gauge of
//! the page, the free-RAM rule of the IQ repacking, the load-memory guard) saw a computer with no free memory. The cause of the 0 is NOT
//! established (the sysinfo version, the macOS version or the call being refused). This module keeps the sysinfo value when it is
//! positive and otherwise, on macOS only, reads `/usr/bin/vm_stat` (a system tool, no argument, no network) at most once every two
//! seconds: available = (free + inactive + speculative) pages x the page size printed on its first line. Purgeable pages are left out on
//! purpose (they are mostly counted inside inactive: counting them twice would promise memory the system may not give).
//!
//! Found on 2026-12-30 in the report of a second real Mac (Apple M5, 16 GB, 88 days without a restart, 4.2 GB of swap in use, memory
//! pressure "normal"): the crate answered 638 MB, the memory check said "0 MB available" for a 278 MB file and the whole battery was
//! skipped. On macOS the crate computes free + inactive + purgeable MINUS the pages held by the compressor, so a Mac that has compressed
//! a lot reads as full while the system itself reports no pressure. Since then, on macOS:
//! - the READING (`reading_bytes`, for the gauges and the reports) is the larger of the crate's value and our own `vm_stat` sum;
//! - what a new load may COUNT on (`available_bytes`, for every decision) is that reading, and never under a quarter of the total
//!   memory while `kern.memorystatus_vm_pressure_level` says 1 (normal): macOS compresses and pages out the idle memory of other
//!   programs for a new one, which a count of free pages cannot show. With a warning or critical level, or a level that cannot be read,
//!   only the reading counts. The quarter is a choice, not a measurement: one report of one Mac.

/// Bytes of memory a new load may count on now, 0 = unknown. On macOS this is `mac_rule`; elsewhere the reading.
pub fn available_bytes(sys: &sysinfo::System) -> u64 {
    #[cfg(target_os = "macos")]
    {
        mac_rule(sys.available_memory(), fallback(), pressure_level(), sys.total_memory())
    }
    #[cfg(not(target_os = "macos"))]
    {
        reading_bytes(sys)
    }
}

/// Bytes of memory the system says are available now, 0 = unknown: for the gauges and the reports, never for a decision.
pub fn reading_bytes(sys: &sysinfo::System) -> u64 {
    let a = sys.available_memory();
    #[cfg(test)]
    if plant(3) {
        return fallback();
    }
    #[cfg(target_os = "macos")]
    {
        a.max(fallback())
    }
    #[cfg(not(target_os = "macos"))]
    {
        if a > 0 {
            return a;
        }
        fallback()
    }
}

/// The macOS rule, as a pure function. `lib` = the crate's value, `own` = our `vm_stat` sum (0 = unknown), `pressure` = the level of
/// the system (1 normal, 2 warning, 4 critical), `total` = the memory of the computer (0 = unknown).
#[cfg_attr(not(target_os = "macos"), allow(dead_code))]
pub(crate) fn mac_rule(lib: u64, own: u64, pressure: Option<i32>, total: u64) -> u64 {
    let read = if plant73(3) { lib } else { lib.max(own) };
    let normal = if plant73(1) { pressure.is_some() } else { pressure == Some(1) };
    let floor = if normal && !plant73(2) { total / if plant73(4) { 1 } else { 4 } } else { 0 };
    let v = read.max(floor);
    if total > 0 {
        v.min(total)
    } else {
        v
    }
}

/// The memory pressure level of macOS (1 normal, 2 warning, 4 critical); `None` when the system does not say.
#[cfg(target_os = "macos")]
pub fn pressure_level() -> Option<i32> {
    use std::ffi::{c_char, c_int, c_void};
    extern "C" {
        fn sysctlbyname(name: *const c_char, old: *mut c_void, old_len: *mut usize, new: *mut c_void, new_len: usize) -> c_int;
    }
    let name = b"kern.memorystatus_vm_pressure_level\0";
    let (mut v, mut len) = (0i32, std::mem::size_of::<i32>());
    // SAFETY: the name ends with NUL, the buffer is one i32 and its size is given; nothing is written to the system.
    let r = unsafe { sysctlbyname(name.as_ptr().cast(), (&mut v as *mut i32).cast(), &mut len, std::ptr::null_mut(), 0) };
    (r == 0 && len == std::mem::size_of::<i32>()).then_some(v)
}

/// Other systems have no such level: the reading is what counts there.
#[cfg(not(target_os = "macos"))]
pub fn pressure_level() -> Option<i32> {
    None
}

#[cfg(target_os = "macos")]
fn fallback() -> u64 {
    use std::{
        sync::Mutex,
        time::{Duration, Instant},
    };
    static CACHE: Mutex<Option<(Instant, u64)>> = Mutex::new(None);
    if let Ok(g) = CACHE.lock() {
        if let Some((t, v)) = *g {
            if t.elapsed() < Duration::from_secs(2) {
                return v;
            }
        }
    }
    let v = std::process::Command::new("/usr/bin/vm_stat")
        .output()
        .ok()
        .filter(|o| o.status.success())
        .and_then(|o| parse_vm_stat(&String::from_utf8_lossy(&o.stdout)))
        .unwrap_or(0);
    if let Ok(mut g) = CACHE.lock() {
        *g = Some((Instant::now(), v));
    }
    v
}

#[cfg(not(target_os = "macos"))]
fn fallback() -> u64 {
    #[cfg(test)]
    {
        // the only way a test can see the fallback on another system: a fixed text through the same parser
        if plant(3) {
            return 0;
        }
    }
    0
}

/// Parse the text of `vm_stat`. `None` when the page size or one of the three counters is missing or not a number.
pub(crate) fn parse_vm_stat(text: &str) -> Option<u64> {
    let first = text.lines().next()?;
    let page: u64 = first.split("page size of").nth(1)?.trim().split_whitespace().next()?.parse().ok()?;
    if page == 0 || page > 1 << 20 {
        return None;
    }
    let page = if cfg!(test) && plant(2) { 4096 } else { page };
    let count = |label: &str| -> Option<u64> {
        let line = text.lines().find(|l| l.starts_with(label))?;
        line.split(':').nth(1)?.trim().trim_end_matches('.').parse().ok()
    };
    let free = count("Pages free")?;
    let inactive = count("Pages inactive")?;
    let spec = if cfg!(test) && plant(1) { 0 } else { count("Pages speculative")? };
    free.checked_add(inactive)?.checked_add(spec)?.checked_mul(page)
}

#[cfg(not(test))]
fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
fn plant(n: u32) -> bool {
    use std::sync::OnceLock;
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A40_MEM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

/// Planted bugs of round a73 (tests only): 1 the floor at any pressure level, 2 no floor, 3 our own sum ignored, 4 the floor is the
/// whole memory, 5 the report hides the reading, 6 the report does not warn that no model was loaded.
#[cfg(not(test))]
pub(crate) fn plant73(_n: u32) -> bool {
    false
}

#[cfg(test)]
pub(crate) fn plant73(n: u32) -> bool {
    use std::sync::OnceLock;
    static P: OnceLock<u32> = OnceLock::new();
    *P.get_or_init(|| std::env::var("BURITI_PLANT_A73_MEM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
}

#[cfg(test)]
mod tests {
    use super::*;

    const MB: u64 = 1 << 20;

    #[test]
    fn a73_mem_the_mac_of_the_report_counts_a_quarter_of_its_memory() {
        // Apple M5, 16 GB, the crate said 638 MB, pressure normal: a 278 MB file must not be refused
        let v = mac_rule(638 * MB, 0, Some(1), 16384 * MB);
        assert_eq!(v, 4096 * MB);
        assert!(v > 425 * MB);
    }

    #[test]
    fn a73_mem_with_a_warning_or_no_level_only_the_reading_counts() {
        for p in [Some(2), Some(4), Some(0), Some(7), None] {
            assert_eq!(mac_rule(638 * MB, 0, p, 16384 * MB), 638 * MB, "{p:?}");
            assert_eq!(mac_rule(0, 0, p, 16384 * MB), 0, "{p:?}: unknown stays unknown");
        }
    }

    #[test]
    fn a73_mem_the_larger_reading_wins_and_a_big_reading_is_kept() {
        assert_eq!(mac_rule(638 * MB, 3000 * MB, Some(2), 16384 * MB), 3000 * MB);
        assert_eq!(mac_rule(3000 * MB, 638 * MB, Some(2), 16384 * MB), 3000 * MB);
        // more than the quarter was read: the reading is not lowered to the floor
        assert_eq!(mac_rule(9000 * MB, 100 * MB, Some(1), 16384 * MB), 9000 * MB);
        assert_eq!(mac_rule(100 * MB, 9000 * MB, Some(1), 16384 * MB), 9000 * MB);
    }

    #[test]
    fn a73_mem_never_more_than_the_computer_has_and_an_unknown_total_gives_no_floor() {
        assert_eq!(mac_rule(20000 * MB, 0, Some(1), 16384 * MB), 16384 * MB);
        assert_eq!(mac_rule(638 * MB, 0, Some(1), 0), 638 * MB);
        assert_eq!(mac_rule(0, 0, Some(1), 8192 * MB), 2048 * MB);
    }

    #[test]
    fn a73_mem_outside_macos_the_number_for_a_decision_is_the_reading() {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        if cfg!(not(target_os = "macos")) {
            assert_eq!(available_bytes(&sys), reading_bytes(&sys));
            assert_eq!(pressure_level(), None);
        } else {
            assert!(available_bytes(&sys) >= reading_bytes(&sys).min(sys.total_memory()));
        }
    }

    const SAMPLE: &str = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
Pages free:                               11120.\n\
Pages active:                            250000.\n\
Pages inactive:                          200000.\n\
Pages speculative:                         3000.\n\
Pages throttled:                              0.\n\
Pages wired down:                         90000.\n\
Pages purgeable:                           5000.\n";

    #[test]
    fn a40_mem_vm_stat_gives_free_inactive_and_speculative_times_the_page_size() {
        assert_eq!(parse_vm_stat(SAMPLE), Some((11120 + 200000 + 3000) * 16384));
    }

    #[test]
    fn a40_mem_the_page_size_comes_from_the_first_line() {
        let s = SAMPLE.replace("16384", "4096");
        assert_eq!(parse_vm_stat(&s), Some((11120 + 200000 + 3000) * 4096));
    }

    #[test]
    fn a40_mem_a_text_that_is_not_vm_stat_gives_none_and_never_panics() {
        for t in ["", "garbage", "Mach Virtual Memory Statistics: (page size of x bytes)\nPages free: 1.\n", "(page size of 0 bytes)\nPages free: 1.\nPages inactive: 1.\nPages speculative: 1.\n"] {
            assert_eq!(parse_vm_stat(t), None, "{t:?}");
        }
        let no_spec = SAMPLE.replace("Pages speculative", "Pages other");
        assert_eq!(parse_vm_stat(&no_spec), None);
        let huge = "(page size of 16384 bytes)\nPages free: 18446744073709551615.\nPages inactive: 1.\nPages speculative: 1.\n";
        assert_eq!(parse_vm_stat(huge), None);
    }

    #[test]
    fn a40_mem_a_positive_sysinfo_value_is_kept() {
        let mut sys = sysinfo::System::new();
        sys.refresh_memory();
        // on the machines where sysinfo knows the value, the reading is exactly that value (on macOS it may be our larger sum)
        if sys.available_memory() > 0 {
            if cfg!(target_os = "macos") {
                assert!(reading_bytes(&sys) >= sys.available_memory());
            } else {
                assert_eq!(reading_bytes(&sys), sys.available_memory());
            }
        }
    }
}
