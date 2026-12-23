//! Peak memory while a model loads (ROADMAP P26).
//!
//! Repacking copies the layer weights into the process's own memory. To keep the peak low, the original pages of a mapped file are
//! released right after EACH tensor is repacked (`Tensor::repack_release` in `model.rs`). `LoadMeter` measures the peak
//! (`BURITI_DIAG=1`).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

/// Planted bugs of the P26 tests: `BURITI_PLANT_A30_LOADMEM=<n>`. Test builds only.
#[cfg(test)]
pub(crate) fn plant(n: u32) -> bool {
    std::env::var("BURITI_PLANT_A30_LOADMEM").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}
#[cfg(not(test))]
pub(crate) fn plant(_n: u32) -> bool {
    false
}

#[cfg(test)]
thread_local! {
    /// Test-only: `('R', offset)` for each repacked tensor, `('F', offset)` when its original pages are released.
    pub(crate) static TEST_EVENTS: std::cell::RefCell<Vec<(char, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

pub(crate) fn event(_kind: char, _off: usize) {
    #[cfg(test)]
    TEST_EVENTS.with(|e| e.borrow_mut().push((_kind, _off)));
}

fn free_ram() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    crate::memavail::available_bytes(&sys)
}

/// What a load cost, in bytes.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Peak {
    pub free_before: u64,
    pub free_lowest: u64,
    /// highest resident size of this process (on Windows the working set, mapped pages included)
    pub rss_highest: u64,
}

impl Peak {
    pub fn line(&self) -> String {
        let mb = |b: u64| b / 1_048_576;
        format!("load memory: free {} MB before, {} MB at the lowest; process peak {} MB", mb(self.free_before), mb(self.free_lowest), mb(self.rss_highest))
    }
}

/// Samples the free RAM and the resident size of the process every 50 ms on its own thread, until `finish`.
pub(crate) struct LoadMeter {
    stop: Arc<AtomicBool>,
    thread: std::thread::JoinHandle<Peak>,
}

impl LoadMeter {
    pub fn start() -> LoadMeter {
        let stop = Arc::new(AtomicBool::new(false));
        let seen = stop.clone();
        let pid = sysinfo::Pid::from_u32(std::process::id());
        let free_before = free_ram();
        let thread = std::thread::spawn(move || {
            let mut sys = sysinfo::System::new();
            let mut peak = Peak { free_before, free_lowest: free_before, rss_highest: 0 };
            loop {
                // read the flag first, so that one sample is taken after `finish` was called
                let last = seen.load(Ordering::Acquire);
                sys.refresh_memory();
                sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
                peak.free_lowest = peak.free_lowest.min(crate::memavail::available_bytes(&sys));
                peak.rss_highest = peak.rss_highest.max(sys.process(pid).map_or(0, |p| p.memory()));
                if last {
                    return peak;
                }
                std::thread::sleep(std::time::Duration::from_millis(50));
            }
        });
        LoadMeter { stop, thread }
    }

    pub fn finish(self) -> Option<Peak> {
        self.stop.store(true, Ordering::Release);
        self.thread.join().ok()
    }
}
