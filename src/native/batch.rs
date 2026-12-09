//! Continuous batching of the decode step (D200+ draft): the requests that generate at the same time on ONE loaded model
//! share one forward pass per token instead of reading the weights once each.
//!
//! How it fits the slots (D92): nothing about slots, queues or pools changes. Every request still runs its own `run` loop on
//! its own thread (prefill, sampling, grammar, stop rules, speculation, streaming: all per request, as before). Only the
//! line "one token forward" of the decode loop asks this module (`Member::decode`). The requests that arrive at that line
//! within a short window are put together: the first one becomes the leader, waits until every other ACTIVE member has
//! arrived (or `WAIT` has passed), runs `Model::forward_multi` over all of them inside its own rayon pool, and wakes the
//! others, whose logits are then in their own sessions. Each request goes on exactly as if its forward had run alone (the
//! bits are identical, see `multi.rs`).
//!
//! Members and states: a request is a member while its decode loop runs. `Active` = it will reach the forward line soon
//! (the leader waits for it); `Solo` = it is running a forward of its own (a speculative draft pass): not waited for;
//! `Late` = it did not arrive within the window of a round (slow client, sampling): not waited for until it arrives again.
//! A member alone (nobody else active) takes the plain `Model::forward` path with no waiting at all.
//!
//! Prefill is not batched: a request in its prefill is not a member, it runs in its own pool while the others decode,
//! exactly as today (chunks of `prefill_batch()` tokens), so a new request does not stall the batch beyond the CPU it takes.
//! Off switch: `BURITI_NO_BATCHING=1` (read once per process). Requests of different models never meet: one `Batcher` per
//! loaded model (keyed by the address of the `Model`).

use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicU64, Ordering},
        Arc, Condvar, Mutex, MutexGuard,
    },
    time::{Duration, Instant},
};

use super::model::{Model, Session};

/// How long a leader waits for the other active members (microseconds; `BURITI_BATCH_WAIT_US`, diagnostic).
const WAIT_US: u64 = 3000;

#[cfg(test)]
pub(crate) static TEST_FORCE: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);
#[cfg(test)]
pub(crate) static TEST_WAIT_US: AtomicU64 = AtomicU64::new(0);
#[cfg(test)]
pub(crate) static TEST_HOLD: AtomicU64 = AtomicU64::new(0);

/// Counters (tests and diagnostics): rounds that ran with more than one session, rows in them, widest round.
pub(crate) static MULTI_ROUNDS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MULTI_ROWS: AtomicU64 = AtomicU64::new(0);
pub(crate) static MULTI_MAX: AtomicU64 = AtomicU64::new(0);

pub(crate) fn enabled() -> bool {
    #[cfg(test)]
    match TEST_FORCE.load(Ordering::Relaxed) {
        1 => return false,
        2 => return true,
        _ => {}
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| !std::env::var("BURITI_NO_BATCHING").is_ok_and(|v| !v.is_empty() && v != "0"))
}

fn wait() -> Duration {
    #[cfg(test)]
    {
        let t = TEST_WAIT_US.load(Ordering::Relaxed);
        if t > 0 {
            return Duration::from_micros(t);
        }
    }
    static W: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    Duration::from_micros(*W.get_or_init(|| std::env::var("BURITI_BATCH_WAIT_US").ok().and_then(|v| v.parse().ok()).unwrap_or(WAIT_US)))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mem {
    Active,
    Solo,
    Late,
}

struct Entry {
    id: u64,
    sess: *mut Session,
    token: u32,
    pos: usize,
}
// SAFETY: the owner of `sess` is blocked inside `Member::decode` until the leader marks its entry done, and the leader is the
// only one that touches the session in the meantime.
unsafe impl Send for Entry {}

#[derive(Default)]
struct St {
    members: HashMap<u64, Mem>,
    entries: Vec<Entry>,
    running: bool,
    /// finished entries: `true` = the logits are in the session, `false` = the round failed, redo the forward alone
    done: HashMap<u64, bool>,
    next_id: u64,
    /// moving average of the time of one forward (ns): a peer that is in the middle of its own forward arrives within about this long
    step_ns: u64,
}

impl St {
    fn note_step(&mut self, ns: u64) {
        self.step_ns = if self.step_ns == 0 { ns } else { (self.step_ns * 3 + ns) / 4 };
    }
    fn active(&self) -> usize {
        self.members.values().filter(|m| **m == Mem::Active).count()
    }
}

#[derive(Default)]
pub(crate) struct Batcher {
    st: Mutex<St>,
    cv: Condvar,
}

impl Batcher {
    fn lock(&self) -> MutexGuard<'_, St> {
        self.st.lock().unwrap_or_else(|e| e.into_inner())
    }
}

fn registry() -> &'static Mutex<HashMap<usize, Arc<Batcher>>> {
    static R: std::sync::OnceLock<Mutex<HashMap<usize, Arc<Batcher>>>> = std::sync::OnceLock::new();
    R.get_or_init(Default::default)
}

/// One request in its decode loop. Dropping it leaves the batcher.
pub(crate) struct Member {
    b: Option<Arc<Batcher>>,
    id: u64,
    first: bool,
}

impl Member {
    /// `allowed`: the request is plain text on the CPU (no media, no GPU). Joins only if batching is on and the model supports it.
    pub(crate) fn join(model: &Model, allowed: bool) -> Member {
        if !allowed || !enabled() || !model.multi_supported() {
            return Member { b: None, id: 0, first: false };
        }
        let key = model as *const Model as usize;
        let b = {
            let mut r = registry().lock().unwrap_or_else(|e| e.into_inner());
            r.retain(|k, b| *k == key || Arc::strong_count(b) > 1); // forget the batchers of models that are gone
            r.entry(key).or_default().clone()
        };
        let id = {
            let mut st = b.lock();
            st.next_id += 1;
            let id = st.next_id;
            st.members.insert(id, Mem::Active);
            b.cv.notify_all();
            id
        };
        Member { b: Some(b), id, first: true }
    }

    /// The next forwards of this request are its own (a speculative draft pass): the others do not wait for it.
    pub(crate) fn solo(&mut self) {
        if let Some(b) = &self.b {
            b.lock().members.insert(self.id, Mem::Solo);
        }
    }

    /// `model.forward(sess, token, pos, true)`: same effect, same bits, possibly computed together with other requests.
    pub(crate) fn decode(&mut self, model: &Model, sess: &mut Session, token: u32, pos: usize) {
        let Some(b) = self.b.clone() else { return model.forward(sess, token, pos, true) };
        let id = self.id;
        // tests: wait (once, at the first decode) until the expected number of requests of this model have joined, so that short
        // synthetic requests overlap for sure instead of by luck
        #[cfg(test)]
        if self.first {
            let hold = TEST_HOLD.load(Ordering::Relaxed) as usize;
            let t = Instant::now();
            let mut st = b.lock();
            while hold > 0 && (st.next_id as usize) < hold && t.elapsed() < Duration::from_secs(5) {
                st = b.cv.wait_timeout(st, Duration::from_millis(5)).unwrap_or_else(|e| e.into_inner()).0;
            }
        }
        self.first = false;
        let mut st = b.lock();
        st.members.insert(id, Mem::Active);
        if st.active() <= 1 && st.entries.is_empty() && !st.running {
            drop(st);
            let t = Instant::now();
            model.forward(sess, token, pos, true); // nobody to share with: the plain path, no waiting
            b.lock().note_step(t.elapsed().as_nanos() as u64);
            return;
        }
        st.entries.push(Entry { id, sess: sess as *mut Session, token, pos });
        b.cv.notify_all(); // a leader may be waiting for exactly this arrival
        loop {
            if let Some(ok) = st.done.remove(&id) {
                drop(st);
                if !ok {
                    model.forward(sess, token, pos, true);
                }
                return;
            }
            if !st.running && st.entries.first().is_some_and(|e| e.id == id) {
                // leader: let the other active members arrive, but not for long
                let t0 = Instant::now();
                loop {
                    if st.entries.len() >= st.active() {
                        break;
                    }
                    // a peer in the middle of its own forward arrives within about one step: wait that long (at least `wait()`)
                    let w = wait().max(Duration::from_nanos(st.step_ns.saturating_mul(3) / 2).min(Duration::from_secs(2)));
                    let el = t0.elapsed();
                    if el >= w {
                        break;
                    }
                    st = b.cv.wait_timeout(st, w - el).unwrap_or_else(|e| e.into_inner()).0;
                }
                let batch = std::mem::take(&mut st.entries);
                for (mid, state) in st.members.iter_mut() {
                    if *state == Mem::Active && !batch.iter().any(|e| e.id == *mid) {
                        *state = Mem::Late;
                    }
                }
                st.running = true;
                drop(st);
                let t_round = Instant::now();
                let r = run_round(model, &batch);
                let ns = t_round.elapsed().as_nanos() as u64;
                let mut st2 = b.lock();
                if r.is_ok() {
                    st2.note_step(ns / batch.len().max(1) as u64 + ns / 8); // a round of w tokens costs less than w single steps
                }
                for e in batch.iter().filter(|e| e.id != id) {
                    st2.done.insert(e.id, r.is_ok());
                }
                st2.running = false;
                b.cv.notify_all();
                drop(st2);
                match r {
                    Ok(()) => {}
                    // the leader alone: its own forward panicked, there is nothing to redo
                    Err(p) if batch.len() == 1 => std::panic::resume_unwind(p),
                    // a shared pass failed: redo this forward alone (the others do the same)
                    Err(_) => model.forward(sess, token, pos, true),
                }
                return;
            }
            st = b.cv.wait_timeout(st, Duration::from_millis(50)).unwrap_or_else(|e| e.into_inner()).0;
        }
    }
}

/// Runs the batch in the calling thread's pool. `Err` = it panicked (the sessions may hold half a step: every request redoes
/// its forward alone, which rewrites the same positions).
fn run_round(model: &Model, batch: &[Entry]) -> std::thread::Result<()> {
    if batch.len() == 1 {
        let e = &batch[0];
        // SAFETY: see `Entry`; the only entry of the round is the leader's own.
        let s = unsafe { &mut *e.sess };
        return std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| model.forward(s, e.token, e.pos, true)));
    }
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        // SAFETY: see `Entry`; the sessions are distinct (one per request) and their owners are blocked.
        let mut ss: Vec<&mut Session> = batch.iter().map(|e| unsafe { &mut *e.sess }).collect();
        let tokens: Vec<u32> = batch.iter().map(|e| e.token).collect();
        let pos: Vec<usize> = batch.iter().map(|e| e.pos).collect();
        model.forward_multi(&mut ss, &tokens, &pos);
    }));
    if r.is_ok() {
        MULTI_ROUNDS.fetch_add(1, Ordering::Relaxed);
        MULTI_ROWS.fetch_add(batch.len() as u64, Ordering::Relaxed);
        MULTI_MAX.fetch_max(batch.len() as u64, Ordering::Relaxed);
    }
    r
}

impl Drop for Member {
    fn drop(&mut self) {
        if let Some(b) = &self.b {
            let mut st = b.lock();
            st.members.remove(&self.id);
            if st.members.is_empty() {
                st.next_id = 0; // nobody left: ids start over (the test hold counts joins)
            }
            b.cv.notify_all();
        }
    }
}
