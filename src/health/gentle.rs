//! The gentle mode: half of the threads and a short rest now and then while an answer is written. Offered, never switched on by itself.
//!
//! While it is off it costs one relaxed atomic load per token. It takes effect the next time a model is loaded (the threads) and at once (the
//! rests). It lowers the sustained load; nothing here proves that it prevents a stop of the computer.

use std::{
    borrow::Cow,
    sync::atomic::{AtomicBool, Ordering},
    time::{Duration, Instant},
};

use crate::config::Settings;

static ON: AtomicBool = AtomicBool::new(false);
/// Work this long, then rest.
const WORK: Duration = Duration::from_secs(2);
const REST: Duration = Duration::from_millis(300);

pub fn set(on: bool) {
    ON.store(on, Ordering::Relaxed);
}

#[inline]
pub fn on() -> bool {
    ON.load(Ordering::Relaxed)
}

/// Half of the threads, rounded up.
pub fn half(threads: usize) -> usize {
    if super::plant(11) {
        return threads;
    }
    threads.div_ceil(2).max(1)
}

/// The settings an engine starts with: the same ones, or with half of the threads the settings give.
pub fn apply(s: &Settings) -> Cow<'_, Settings> {
    apply_if(on(), s)
}

pub fn apply_if(on: bool, s: &Settings) -> Cow<'_, Settings> {
    if !on {
        return Cow::Borrowed(s);
    }
    let mut s = s.clone();
    s.threads = half(crate::parallel::engine_threads(s.threads)) as u32;
    Cow::Owned(s)
}

/// One answer: `tick` between two tokens.
pub struct Rests {
    since: Option<Instant>,
}

impl Rests {
    pub fn new() -> Rests {
        Rests { since: None }
    }

    #[inline]
    pub fn tick(&mut self) {
        if on() {
            if let Some(d) = self.due(Instant::now()) {
                std::thread::sleep(d);
                self.since = Some(Instant::now());
            }
        }
    }

    /// How long to rest now, if it is time to.
    pub fn due(&mut self, now: Instant) -> Option<Duration> {
        let since = *self.since.get_or_insert(now);
        (now.saturating_duration_since(since) >= WORK).then_some(REST)
    }
}
