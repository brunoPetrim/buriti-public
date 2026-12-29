//! A70-GPUTRAIN: where the time of a training batch goes, and the switch between the old and the new path. Both are for measuring; nothing here is
//! reachable from the web page.
//!
//! `BURITI_LORA_GPU_PLAIN=1` runs the trainer exactly as it was before (plain kernels, one waited submission per layer and direction); `kernels` keeps only the
//! plain kernels, `steps` keeps only the waited submissions. `BURITI_LORA_GPU_TIME=1` prints the breakdown of every batch on stderr, `=2` also gives
//! each step its own timer (the shares per kernel; the batch itself gets a little slower).

#![allow(dead_code)]

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, Ordering};
use std::sync::Mutex;
use std::time::Instant;

/// Which halves of the new path are on.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Mode {
    /// the program of `fused.rs` (when its kernels are proved and faster on this card)
    pub fused: bool,
    /// submissions that are not waited for one by one, kept bind groups, one readback for all gradients, the card kept awake during the CPU head
    pub queued: bool,
}

pub const NEW: Mode = Mode { fused: true, queued: true };
pub const OLD: Mode = Mode { fused: false, queued: false };

pub fn parse_mode(v: Option<&str>) -> Mode {
    match v.map(str::trim) {
        Some("1") => OLD,
        Some("kernels") => Mode { fused: false, queued: true },
        Some("steps") => Mode { fused: true, queued: false },
        _ => NEW,
    }
}

/// Set by the measuring test, over the environment.
static FORCED: Mutex<Option<Mode>> = Mutex::new(None);

pub fn force_mode(m: Option<Mode>) {
    *FORCED.lock().unwrap_or_else(|e| e.into_inner()) = m;
}

pub fn mode() -> Mode {
    let forced = *FORCED.lock().unwrap_or_else(|e| e.into_inner());
    forced.unwrap_or_else(|| parse_mode(std::env::var("BURITI_LORA_GPU_PLAIN").ok().as_deref()))
}

/// 255: not set, the environment decides.
static LEVEL: AtomicU8 = AtomicU8::new(255);

pub fn set_level(n: u8) {
    LEVEL.store(n, Ordering::Relaxed);
}

/// 0 no timers on the card, 1 one per submission, 2 one per step.
pub fn level() -> u8 {
    match LEVEL.load(Ordering::Relaxed) {
        255 => std::env::var("BURITI_LORA_GPU_TIME").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0),
        n => n,
    }
}

/// Seconds and counts of one batch.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Times {
    pub total: f64,
    /// handing data to the card: the adapter, the token vectors and the gradient of the last layer
    pub upload: f64,
    /// building and submitting the steps
    pub encode: f64,
    /// the CPU stands still until the card is done (readbacks included)
    pub wait: f64,
    /// the output norm, the output head with the loss, and back, on the CPU
    pub head: f64,
    /// the card's own clock around the steps; 0 when it has no timers or nobody asked
    pub gpu: f64,
    pub dispatches: u64,
    pub submits: u64,
    pub waits: u64,
    /// seconds and steps of each kernel (level 2)
    pub kernels: BTreeMap<&'static str, (f64, u64)>,
}

impl Times {
    pub fn lines(&self) -> Vec<String> {
        let rest = (self.total - self.upload - self.encode - self.wait - self.head).max(0.0);
        let mut out = vec![
            format!("batch {:.2} s: upload {:.2}, encode {:.2}, wait for the card {:.2}, head on the CPU {:.2}, other {rest:.2}", self.total, self.upload, self.encode, self.wait, self.head),
            format!("card at work {}; {} dispatches, {} submissions, {} waits", if self.gpu > 0.0 { format!("{:.2} s", self.gpu) } else { "not timed".into() }, self.dispatches, self.submits, self.waits),
        ];
        let mut k: Vec<_> = self.kernels.iter().collect();
        k.sort_by(|a, b| b.1 .0.total_cmp(&a.1 .0));
        let sum: f64 = k.iter().map(|(_, v)| v.0).sum();
        for (name, (s, n)) in k {
            out.push(format!("  {name:<12} {s:>7.3} s  {:>5.1}%  {n} steps", if sum > 0.0 { s / sum * 100.0 } else { 0.0 }));
        }
        out
    }
}

static TIMES: Mutex<Option<Times>> = Mutex::new(None);

/// Starts a new record.
pub fn reset() {
    *TIMES.lock().unwrap_or_else(|e| e.into_inner()) = Some(Times::default());
}

/// Changes the running record (nothing happens when none was started).
pub fn note(f: impl FnOnce(&mut Times)) {
    if let Some(t) = TIMES.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        f(t);
    }
}

/// The record so far.
pub fn last() -> Times {
    TIMES.lock().unwrap_or_else(|e| e.into_inner()).clone().unwrap_or_default()
}

/// Runs `work` and adds its seconds to the field that `field` names.
pub fn span<R>(field: fn(&mut Times) -> &mut f64, work: impl FnOnce() -> R) -> R {
    let t0 = Instant::now();
    let r = work();
    let s = t0.elapsed().as_secs_f64();
    note(|t| *field(t) += s);
    r
}
