//! A27 (ROADMAP item 15): progress pings while an answer is being generated but nothing can be sent.
//!
//! A call of the XML family is held until it is complete and checked (`incr::STREAM_XML_ARGS` stays false: an argument already sent cannot be taken
//! back), so on a slow machine the stream of a long call (a whole file) says nothing for minutes. The same happens to any other held call and to
//! reasoning that a route does not forward. The engine still sends one event per piece of text, so this is checked after each engine event: when
//! nothing went out for `PING_EVERY`, the route sends a ping of its own protocol. A ping never carries any part of the unfinished call:
//! - `/v1/chat/completions`: a chunk with an empty `delta` (besides the comment line that already answers every silent event);
//! - `/v1/messages`: the protocol's `ping` event;
//! - `/v1/responses`: `response.in_progress` again (the protocol has no ping event).
//!
//! Silence while the engine itself sends nothing (reading the prompt) is not covered here (the Anthropic route has its own timer for that).

use std::time::{Duration, Instant};

pub(crate) const PING_EVERY: Duration = Duration::from_secs(10);

/// Planted bugs for the tests: `BURITI_PLANT_A27_PING=<n>`. Compiled to `false` outside tests.
/// 1: never a ping; 2: the interval is ignored; 3: what was written does not restart the clock; 4: a ping does not restart the clock; 5: `close` is ignored;
/// 6: the Anthropic route does not ping; 7: the Responses route does not ping; 8: the chat route does not ping; 9: the Responses ping says `completed`.
#[cfg(test)]
pub(crate) fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A27_PING").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
pub(crate) fn plant(_: u8) -> bool {
    false
}

/// How long a stream has been quiet.
pub(crate) struct Quiet {
    every: Duration,
    last: Instant,
    closed: bool,
}

impl Quiet {
    pub(crate) fn new() -> Quiet {
        Quiet { every: PING_EVERY, last: Instant::now(), closed: false }
    }

    /// Tests only: another interval (zero: every silent event pings).
    #[cfg(test)]
    pub(crate) fn set_every(&mut self, every: Duration) {
        self.every = every;
    }

    /// The answer is finished: no ping after this.
    pub(crate) fn close(&mut self) {
        self.closed = true;
    }

    /// Call after each engine event. `wrote`: something went out for it. `true`: send a ping now.
    pub(crate) fn after(&mut self, wrote: bool, now: Instant) -> bool {
        if self.closed && !plant(5) {
            return false;
        }
        if wrote {
            if !plant(3) {
                self.last = now;
            }
            return false;
        }
        let due = plant(2) || now.saturating_duration_since(self.last) >= self.every;
        if !due || plant(1) {
            return false;
        }
        if !plant(4) {
            self.last = now;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_ping_only_after_the_interval_of_silence() {
        let mut q = Quiet::new();
        let t = q.last;
        let at = |s: u64| t + Duration::from_secs(s);
        assert!(!q.after(false, at(1)) && !q.after(false, at(9)), "too early");
        assert!(q.after(false, at(10)));
        assert!(!q.after(false, at(11)), "the ping restarted the clock");
        assert!(q.after(false, at(20)));
        // something real went out: the clock starts again from there
        assert!(!q.after(true, at(29)));
        assert!(!q.after(false, at(31)));
        assert!(q.after(false, at(39)));
        q.close();
        assert!(!q.after(false, at(100)), "nothing after the end");
    }
}
