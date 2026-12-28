//! Keeps the card at its working clock while the CPU half of a divided model computes (round a69).
//!
//! A card that waits lowers its clock within milliseconds and takes long to raise it again. Measured on a GeForce 940MX (Vulkan, 2026-12-27): after
//! 180 ms without work the same shader took 486 ms instead of 253, and `nvidia-smi` showed 135 MHz instead of 1084 at every turn of the CPU. In a divided
//! model that happens at every token of the answer. A copy of 4 KB every 5 ms in between kept the 253 ms.
//!
//! Only for discrete cards: on a chip that shares its power and memory with the CPU the copies would take from the half that is working. Switch, by
//! environment only: `BURITI_NO_GPU_AWAKE=1`.

use super::device::{GpuBuffer, GpuDevice};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::OnceLock;
use std::time::Duration;

const PERIOD: Duration = Duration::from_millis(5);
const BYTES: u64 = 4096;

/// Planted bugs of the a69 tests (`BURITI_PLANT_A69_AWAKE=n`, test builds only): 1 no nudge at all; 2 the nudges go on after the work; 3 a panic of
/// the work leaves the helper thread running.
fn plant(_n: u32) -> bool {
    #[cfg(test)]
    let on = std::env::var("BURITI_PLANT_A69_AWAKE").ok().and_then(|v| v.parse::<u32>().ok()) == Some(_n);
    #[cfg(not(test))]
    let on = false;
    on
}

fn enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| !std::env::var_os("BURITI_NO_GPU_AWAKE").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// Runs `work` on this thread and `nudge` every `period` on another one until `work` ends. The first nudge comes one `period` after the start, so short
/// work costs only the thread. The helper is stopped also when `work` panics.
fn nudge_while<R>(period: Duration, nudge: &(dyn Fn() + Sync), work: impl FnOnce() -> R) -> R {
    struct Stop<'a>(&'a AtomicBool, std::thread::Thread);
    impl Drop for Stop<'_> {
        fn drop(&mut self) {
            if plant(3) && std::thread::panicking() {
                return;
            }
            self.0.store(true, Ordering::Release);
            self.1.unpark();
        }
    }
    let done = AtomicBool::new(false);
    std::thread::scope(|s| {
        let helper = std::thread::Builder::new().name("gpu-awake".into()).spawn_scoped(s, || {
            let extra = if plant(2) { 40 } else { 0 };
            let mut after = 0;
            loop {
                std::thread::park_timeout(period);
                if done.load(Ordering::Acquire) {
                    if after >= extra {
                        return;
                    }
                    after += 1;
                }
                if !plant(1) {
                    nudge();
                }
            }
        });
        // Without the helper (no thread to be had) the work is only slower.
        let _stop = helper.ok().map(|h| Stop(&done, h.thread().clone()));
        work()
    })
}

/// The two small buffers of the copies, made at the first use.
#[derive(Default)]
pub struct Awake(OnceLock<Option<(GpuBuffer, GpuBuffer)>>);

impl Awake {
    /// Runs `work` (the CPU half) while the card `dev` is kept awake.
    pub fn run<R>(&self, dev: &GpuDevice, work: impl FnOnce() -> R) -> R {
        if !enabled() || dev.report.device_type != "discrete" {
            return work();
        }
        let bufs = self.0.get_or_init(|| Some((dev.create_storage(BYTES, "awake-a").ok()?, dev.create_storage(BYTES, "awake-b").ok()?)));
        match bufs {
            Some((a, b)) => nudge_while(PERIOD, &|| if !dev.is_lost() { dev.submit_copy(a, b, BYTES) }, work),
            None => work(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicUsize;

    #[test]
    fn a69_awake_nudges_only_while_the_work_runs() {
        let n = AtomicUsize::new(0);
        let count = || {
            n.fetch_add(1, Ordering::SeqCst);
        };
        let r = nudge_while(Duration::from_millis(1), &count, || {
            let t = std::time::Instant::now();
            while n.load(Ordering::SeqCst) < 3 && t.elapsed() < Duration::from_secs(20) {
                std::thread::sleep(Duration::from_millis(1));
            }
            // The count is taken where the work ends: at most one nudge can already be on its way.
            (7, n.load(Ordering::SeqCst))
        });
        let end = n.load(Ordering::SeqCst);
        assert_eq!(r.0, 7, "the result of the work comes back");
        assert!(r.1 >= 3, "the card was never nudged");
        assert!(end <= r.1 + 2, "{} nudges after the work", end - r.1);
    }

    #[test]
    fn a69_awake_stops_when_the_work_panics() {
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r = std::panic::catch_unwind(|| nudge_while(Duration::from_millis(1), &|| {}, || panic!("the work broke")));
            let _ = tx.send(r.is_err());
        });
        assert_eq!(rx.recv_timeout(Duration::from_secs(20)), Ok(true), "the panic must come through and the helper must end");
    }
}
