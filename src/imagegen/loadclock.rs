//! How long the model of one picture took to be opened and prepared (A27-E7): the Compare Images tab shows it apart from the draw
//! time. The engines wrap every place that opens weights and builds a network in a [`span`]; the runner calls [`reset`] before the
//! call of the engine and [`take_ms`] after it, on the SAME thread (the engines load on the calling thread). What the operating
//! system reads lazily from the memory-mapped files while the network computes counts as drawing, not as loading.

use std::{
    cell::Cell,
    time::{Duration, Instant},
};

thread_local! {
    static TOTAL: Cell<Option<Duration>> = const { Cell::new(None) };
}

/// Planted bugs of A27-E7 (`BURITI_PLANT_A27_E7=<n>`, test builds only).
pub(crate) fn plant(n: u32) -> bool {
    cfg!(test) && std::env::var("BURITI_PLANT_A27_E7").ok().and_then(|v| v.parse::<u32>().ok()) == Some(n)
}

/// Forgets what an earlier picture on this thread loaded (the blocking threads are reused).
pub fn reset() {
    if !plant(9) {
        TOTAL.with(|t| t.set(None));
    }
}

pub fn add(d: Duration) {
    TOTAL.with(|t| t.set(Some(t.get().unwrap_or_default() + d)));
}

/// The sum since [`reset`] in milliseconds; `None` when nothing was measured (an engine without spans).
pub fn take_ms() -> Option<u64> {
    TOTAL.with(|t| t.take()).map(|d| d.as_millis() as u64)
}

/// Adds the time from now until it is dropped.
pub struct Span(Instant);

pub fn span() -> Span {
    Span(Instant::now())
}

impl Drop for Span {
    fn drop(&mut self) {
        add(self.0.elapsed());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spans_add_up_and_reset_forgets_the_last_picture() {
        reset();
        assert_eq!(take_ms(), None, "nothing measured");
        add(Duration::from_millis(30));
        {
            let _s = span();
            std::thread::sleep(Duration::from_millis(20));
        }
        assert!(take_ms().unwrap() >= 50);
        add(Duration::from_millis(30));
        reset();
        add(Duration::from_millis(5));
        assert_eq!(take_ms(), Some(5), "a reused thread starts from zero");
    }
}
