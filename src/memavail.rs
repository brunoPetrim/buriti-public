//! Available memory, with a fallback for macOS.
//!
//! Found on 2026-12-22 in the first "Help us" report from a real Mac (Apple M1 Pro, 16 GB): `sysinfo::System::available_memory()`
//! answered 0, so the report printed "0 MB available now" and every place that computes "used = total - available" (the RAM gauge of
//! the page, the free-RAM rule of the IQ repacking, the load-memory guard) saw a computer with no free memory. The cause of the 0 is NOT
//! established (the sysinfo version, the macOS version or the call being refused). This module keeps the sysinfo value when it is
//! positive and otherwise, on macOS only, reads `/usr/bin/vm_stat` (a system tool, no argument, no network) at most once every two
//! seconds: available = (free + inactive + speculative) pages x the page size printed on its first line. Purgeable pages are left out on
//! purpose (they are mostly counted inside inactive: counting them twice would promise memory the system may not give).

/// Bytes of memory the system could give a new allocation now, 0 = unknown.
pub fn available_bytes(sys: &sysinfo::System) -> u64 {
    let a = sys.available_memory();
    #[cfg(test)]
    if plant(3) {
        return fallback();
    }
    if a > 0 {
        return a;
    }
    fallback()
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

#[cfg(test)]
mod tests {
    use super::*;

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
        // on the machines where sysinfo knows the value, the helper returns exactly that value
        if sys.available_memory() > 0 {
            assert_eq!(available_bytes(&sys), sys.available_memory());
        }
    }
}
