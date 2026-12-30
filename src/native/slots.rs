//! Several requests at once on one loaded model (D92): N slots, each with its own session (KV cache) and its own thread pool;
//! the weights are shared and only read.
//!
//! With one slot (`Slots` empty) nothing here runs: the request takes `with_session`, exactly as before.
//!
//! Which slot a request takes (so that prefix reuse, D76, keeps working):
//! 1. the slot whose previous text this request mostly continues (a next chat turn, one more keystroke);
//! 2. if that slot is busy with a request whose client has already left (autocomplete cancels at every keystroke), wait for
//!    it: it ends at its next check and its cache is the one worth reusing; if the client is still there, wait only
//!    `AFFINITY_GRACE` and then take another slot;
//! 3. otherwise a slot never used, otherwise the least recently used one.
//!
//! Waiting requests are served in arrival order. A request whose client leaves while it waits gives up its place.
//!
//! Each slot has its own rayon pool on purpose: in a shared pool, a worker waiting for its own sub-jobs may pick up another
//! request's whole generation and run it nested, holding the first request until the second one ends.
//!
//! Requests that start with the same text compute it once: `prefix_share.rs`. The KV cache of an extra slot exists only while it is
//! useful (ROADMAP 115): it is made at the first request of the slot and given back to the system after a while without one
//! (`idle_limit`), so requests at once that nobody uses cost no memory.

use std::{
    collections::VecDeque,
    sync::{Arc, Condvar, Mutex},
    time::{Duration, Instant},
};

use axum::body::Bytes;
use tokio::sync::mpsc;

use super::{model::Session, with_session, Loaded};
use crate::engine::ChatMsg;

/// How long a request waits for the busy slot that holds its prefix before settling for another one.
const AFFINITY_GRACE: Duration = Duration::from_millis(50);
/// How often a waiting request checks that its client is still there.
const POLL: Duration = Duration::from_millis(10);

struct ExtraSlot {
    session: Arc<Mutex<Session>>,
    pool: rayon::ThreadPool,
}

#[derive(Default)]
struct Meta {
    busy: bool,
    /// text of the last request served here
    key: Vec<u8>,
    /// order of use; 0 = never used
    used: u64,
    /// when its last request ended
    ended: Option<Instant>,
    /// the request occupying the slot, held weakly so it does not keep the response stream open
    client: Option<mpsc::WeakSender<Bytes>>,
}

#[derive(Default)]
struct Gate {
    /// index 0 is `Loaded::session`; the others are `Slots::extra[i - 1]`
    slots: Vec<Meta>,
    queue: VecDeque<u64>,
    next_ticket: u64,
    clock: u64,
}

/// The slots beyond the first. Empty (the default) = one request at a time.
#[derive(Default)]
pub(super) struct Slots {
    extra: Vec<ExtraSlot>,
    gate: Mutex<Gate>,
    cv: Condvar,
}

/// What the head of the queue should do now.
#[derive(Debug, PartialEq, Eq)]
enum Choice {
    Take(usize),
    Wait,
}

fn common_len(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Pure choice rule (see the module comment). `waited` is how long this request has been the head of the queue;
/// `gone(i)` tells whether the client of busy slot `i` has left.
fn choose(slots: &[Meta], key: &[u8], waited: Duration, gone: impl Fn(usize) -> bool) -> Choice {
    // a slot "holds this request's prefix" if the request continues at least half of what that slot last saw
    let common = |m: &Meta| {
        let c = common_len(&m.key, key);
        if c > 0 && c * 2 >= m.key.len() {
            c
        } else {
            0
        }
    };
    let best = (0..slots.len()).filter(|&i| common(&slots[i]) > 0).max_by_key(|&i| (common(&slots[i]), !slots[i].busy, slots[i].used));
    if let Some(i) = best {
        if !slots[i].busy {
            return Choice::Take(i);
        }
        if gone(i) || waited < AFFINITY_GRACE {
            return Choice::Wait;
        }
    }
    let free = (0..slots.len()).filter(|&i| !slots[i].busy);
    match free.min_by_key(|&i| (common(&slots[i]) == 0, slots[i].used, i)) {
        Some(i) => Choice::Take(i),
        None => Choice::Wait,
    }
}

impl Slots {
    /// `n` slots in total: `n - 1` extra sessions of `ctx` tokens, each with a pool of `threads` threads.
    pub(super) fn new(model: &super::Model, main: &Arc<Mutex<Session>>, ctx: usize, threads: usize, n: usize) -> Result<Slots, String> {
        let mut extra = Vec::new();
        for _ in 1..n {
            let pool = rayon::ThreadPoolBuilder::new().num_threads(threads.max(1)).build().map_err(|e| format!("pool de threads: {e}"))?;
            let mut session = model.new_session(ctx);
            session.drop_kv(); // made again by the first request (`with_slot`)
            extra.push(ExtraSlot { session: Arc::new(Mutex::new(session)), pool });
        }
        if !extra.is_empty() {
            let all: Vec<_> = std::iter::once(main.clone()).chain(extra.iter().map(|e: &ExtraSlot| e.session.clone())).collect();
            super::prefix_share::Board::seat_all(&all); // kept alive by the seats of the sessions
        }
        let slots = if extra.is_empty() { Vec::new() } else { (0..n).map(|_| Meta::default()).collect() };
        Ok(Slots { extra, gate: Mutex::new(Gate { slots, ..Default::default() }), cv: Condvar::new() })
    }

    /// Number of requests that can run at once.
    pub(super) fn count(&self) -> usize {
        self.extra.len() + 1
    }

    fn gate(&self) -> std::sync::MutexGuard<'_, Gate> {
        self.gate.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Waits for a slot. `None` if the client left while waiting.
    fn acquire(&self, key: &[u8], tx: &mpsc::Sender<Bytes>) -> Option<Taken<'_>> {
        let mut g = self.gate();
        g.next_ticket += 1;
        let ticket = g.next_ticket;
        g.queue.push_back(ticket);
        let mut head_since: Option<Instant> = None;
        loop {
            if tx.is_closed() {
                g.queue.retain(|&t| t != ticket);
                self.cv.notify_all();
                return None;
            }
            if g.queue.front() == Some(&ticket) {
                let waited = head_since.get_or_insert_with(Instant::now).elapsed();
                let gone = |i: usize| g.slots[i].client.as_ref().is_some_and(|w| w.upgrade().is_none_or(|s| s.is_closed()));
                if let Choice::Take(i) = choose(&g.slots, key, waited, gone) {
                    g.queue.pop_front();
                    g.clock += 1;
                    let used = g.clock;
                    g.slots[i] = Meta { busy: true, key: key.to_vec(), used, client: Some(tx.downgrade()), ended: None };
                    self.cv.notify_all();
                    return Some(Taken { slots: self, index: i });
                }
            }
            g = self.cv.wait_timeout(g, POLL).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Gives back the memory of the extra slots without a request for `limit`. Returns how many. A busy slot is never touched.
    pub(super) fn release_idle(&self, limit: Duration) -> usize {
        let mut g = self.gate();
        let mut n = 0;
        for (i, e) in self.extra.iter().enumerate() {
            let m = &mut g.slots[i + 1];
            let keep = if m.busy { !plant(1) } else { m.ended.is_none_or(|t| t.elapsed() < limit) };
            if keep || plant(3) {
                continue;
            }
            // held while another request copies its rows (`prefix_share.rs`): the next look will do
            let Ok(mut s) = e.session.try_lock() else { continue };
            s.drop_kv();
            *m = Meta::default();
            n += 1;
        }
        n
    }

    /// Slots occupied right now (tests).
    #[cfg(test)]
    pub(super) fn busy_count(&self) -> usize {
        self.gate().slots.iter().filter(|m| m.busy).count()
    }

    /// Requests waiting for a slot right now (tests).
    #[cfg(test)]
    pub(super) fn waiting(&self) -> usize {
        self.gate().queue.len()
    }

    /// Runs `f` while a slot is taken but its session is not locked yet, the moment between the two in `with_slot` (tests).
    #[cfg(test)]
    pub(super) fn reserved<R>(&self, tx: &mpsc::Sender<Bytes>, f: impl FnOnce() -> R) -> Option<R> {
        let _taken = self.acquire(b"", tx)?;
        Some(f())
    }

    /// The session of slot `i >= 1` (tests).
    #[cfg(test)]
    pub(super) fn extra_session(&self, i: usize) -> &Mutex<Session> {
        &self.extra[i - 1].session
    }
}

/// A slot in use; frees it on drop (also if the request panics).
struct Taken<'a> {
    slots: &'a Slots,
    index: usize,
}

impl Drop for Taken<'_> {
    fn drop(&mut self) {
        let mut g = self.slots.gate();
        g.slots[self.index].busy = false;
        g.slots[self.index].ended = Some(Instant::now());
        g.slots[self.index].client = None;
        self.slots.cv.notify_all();
    }
}

impl Loaded {
    /// Runs `f` with a session and the thread pool that goes with it, as soon as a slot is free (blocking: call from a
    /// blocking thread). A request whose client has left by then is discarded: `None`, and `f` never runs.
    pub(super) fn with_slot<R>(&self, key: &[u8], tx: &mpsc::Sender<Bytes>, f: impl FnOnce(&mut Session, &rayon::ThreadPool) -> R) -> Option<R> {
        // the adapters that a request chose (a70) end with it
        let f = |s: &mut Session, pool: &rayon::ThreadPool| {
            let keep = super::lora::plant70(3);
            if !keep {
                s.set_adapters(None); // also when the request before ended in a panic
            }
            s.expert_card = None; // a72: the same for the experts on the card
            let r = f(s, pool);
            if !super::model::expert_card::plant(8) {
                s.expert_card = None;
            }
            if !keep {
                s.set_adapters(None);
            }
            r
        };
        if self.slots.extra.is_empty() {
            return with_session(&self.session, tx, |s| f(s, &self.pool));
        }
        let taken = self.slots.acquire(key, tx)?;
        let (session, pool) = match taken.index {
            0 => (&self.session, &self.pool),
            i => (&self.slots.extra[i - 1].session, &self.slots.extra[i - 1].pool),
        };
        with_session(session, tx, |s| {
            if s.hollow && !plant(2) {
                let (seat, ctx) = (s.seat.take(), s.ctx());
                *s = self.model.new_session(ctx);
                s.seat = seat;
            }
            f(s, pool)
        })
    }
}

/// Planted bugs for the tests with teeth: `BURITI_PLANT_A69_IDLE=<n>`. 1 a busy slot is emptied and offered too; 2 an emptied slot is not filled again; 3 nothing is ever released.
fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A69_IDLE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

/// How long an extra slot keeps its cache without a request: 30 minutes on a machine with memory to spare, 5 when less than a quarter
/// of it is free.
fn idle_limit() -> Duration {
    let (total, free) = crate::embeddings::measure_ram();
    let short = free.is_some_and(|f| f * 4 < total);
    Duration::from_secs(if short { 5 } else { 30 } * 60)
}

/// Looks at the extra slots once a minute while the model is loaded. No thread with one slot.
pub(super) fn watch_idle(l: &Arc<Loaded>) {
    if l.slots.extra.is_empty() {
        return;
    }
    let weak = Arc::downgrade(l);
    let _ = std::thread::Builder::new().name("slots-idle".into()).spawn(move || loop {
        for _ in 0..30 {
            std::thread::sleep(Duration::from_secs(2));
            if weak.strong_count() == 0 {
                return;
            }
        }
        let Some(l) = weak.upgrade() else { return };
        let n = l.slots.release_idle(idle_limit());
        if n > 0 {
            eprintln!("[native] requests at once: the memory of {n} unused slot(s) was given back");
        }
    });
}

/// The text that identifies a chat request for slot choice: a next turn starts with the whole previous one.
pub(super) fn chat_key(messages: &[ChatMsg]) -> Vec<u8> {
    let mut k = vec![b'C'];
    for m in messages {
        for part in [&m.role, &m.content] {
            k.extend_from_slice(part.as_bytes());
            k.push(0);
        }
    }
    k
}

/// The key of a request that chose its adapters (a70): a slot whose cache belongs to another set is not a continuation of it.
/// `set` = `None` for the adapters of the settings.
pub(super) fn with_set(key: Vec<u8>, set: Option<u64>) -> Vec<u8> {
    match set {
        Some(s) if !super::lora::plant70(4) => [&b"A"[..], &s.to_le_bytes(), &key].concat(),
        _ => key,
    }
}

/// Same for raw text completion and fill-in-the-middle (the text before the cursor).
pub(super) fn text_key(prompt: &str, fim: bool) -> Vec<u8> {
    let mut k = vec![if fim { b'F' } else { b'T' }];
    k.extend_from_slice(prompt.as_bytes());
    k
}

#[cfg(test)]
mod tests {
    use super::*;

    fn meta(busy: bool, key: &str, used: u64) -> Meta {
        Meta { busy, key: key.as_bytes().to_vec(), used, client: None, ended: None }
    }

    fn pick(slots: &[Meta], key: &str) -> Choice {
        choose(slots, key.as_bytes(), Duration::ZERO, |_| false)
    }

    #[test]
    fn a_continuation_goes_back_to_its_slot() {
        let s = [meta(false, "Cchat one: hello", 2), meta(false, "Ffn add(a, b) {", 1)];
        assert_eq!(pick(&s, "Cchat one: hello, and more"), Choice::Take(0), "even though slot 1 is older");
        assert_eq!(pick(&s, "Ffn add(a, b) { a"), Choice::Take(1));
        // typing in the middle of the text kept most of it
        assert_eq!(pick(&s, "Ffn add(a, x"), Choice::Take(1));
    }

    #[test]
    fn something_new_takes_an_unused_slot_then_the_least_recently_used() {
        let s = [meta(false, "Cconversation A", 1), meta(false, "", 0)];
        assert_eq!(pick(&s, "Fsomething else entirely"), Choice::Take(1), "keep A's cache");
        let s = [meta(false, "Cconversation A", 7), meta(false, "Cconversation B", 3)];
        assert_eq!(pick(&s, "Fsomething else entirely"), Choice::Take(1), "least recently used");
        // a short common start (the chat marker) is not a continuation
        assert_eq!(pick(&s, "Czzz, another subject, long enough to differ"), Choice::Take(1));
        assert_eq!(pick(&[meta(true, "a", 1), meta(true, "b", 2)], "c"), Choice::Wait);
    }

    #[test]
    fn a_busy_slot_with_the_prefix_is_worth_a_short_wait_or_a_departed_client() {
        let s = [meta(true, "Ffn main() {", 2), meta(false, "Cchat", 1)];
        let key = b"Ffn main() { x";
        assert_eq!(choose(&s, key, Duration::ZERO, |_| false), Choice::Wait);
        assert_eq!(choose(&s, key, AFFINITY_GRACE, |_| false), Choice::Take(1), "the client is still there: use another");
        // the editor dropped the old autocomplete: wait for its slot however long it takes, the chat cache is left alone
        assert_eq!(choose(&s, key, Duration::from_secs(60), |_| true), Choice::Wait);
    }

    #[test]
    fn keys_make_a_next_turn_a_continuation() {
        let m = |r: &str, c: &str| ChatMsg { role: r.into(), content: c.into() };
        let first = chat_key(&[m("user", "hi")]);
        let next = chat_key(&[m("user", "hi"), m("assistant", "hello"), m("user", "more")]);
        assert!(next.starts_with(&first));
        assert_ne!(text_key("x", true), text_key("x", false));
    }

    /// The queue itself: arrival order, a departed waiter gives up its place, and a freed slot is reused.
    #[test]
    fn waiting_requests_are_served_in_order_and_dead_ones_leave() {
        let gate = Gate { slots: vec![Meta::default(), Meta::default()], ..Default::default() };
        let slots = std::sync::Arc::new(Slots { extra: Vec::new(), gate: Mutex::new(gate), cv: Condvar::new() });
        let wait_for = |n: usize| {
            let t0 = Instant::now();
            while slots.waiting() != n {
                assert!(t0.elapsed() < Duration::from_secs(10), "queue never reached {n}");
                std::thread::sleep(Duration::from_millis(2));
            }
        };
        let (tx_a, _ra) = mpsc::channel(1);
        let (tx_b, _rb) = mpsc::channel(1);
        let a = slots.acquire(b"a", &tx_a).unwrap();
        let _b = slots.acquire(b"b", &tx_b).unwrap();
        assert_eq!(slots.busy_count(), 2);

        let order = std::sync::Arc::new(Mutex::new(Vec::new()));
        let mut threads = Vec::new();
        let mut receivers = Vec::new();
        for (n, name) in ["first", "gives-up", "second"].into_iter().enumerate() {
            let (tx, rx) = mpsc::channel::<Bytes>(1);
            receivers.push(Some(rx));
            let (s, o) = (slots.clone(), order.clone());
            threads.push(std::thread::spawn(move || {
                let got = s.acquire(name.as_bytes(), &tx);
                if got.is_some() {
                    o.lock().unwrap().push(name);
                    std::thread::sleep(Duration::from_millis(30));
                }
                got.is_some()
            }));
            wait_for(n + 1);
        }
        receivers[1] = None; // its client left
        wait_for(2);
        drop(a);
        let (tx, rx) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let r: Vec<bool> = threads.into_iter().map(|t| t.join().unwrap()).collect();
            let _ = tx.send(r);
        });
        let got = rx.recv_timeout(Duration::from_secs(10)).expect("a waiting request hung");
        assert_eq!(got, vec![true, false, true]);
        assert_eq!(*order.lock().unwrap(), vec!["first", "second"]);
    }
}
