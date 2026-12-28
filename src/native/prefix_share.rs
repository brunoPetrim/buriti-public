//! Requests that run at the same time and start with the same text compute that text ONCE (ROADMAP 115).
//!
//! Before: N requests on the same long document computed it N times (Qwen3 0.6B, 700 words, i7-7500U: first word after 13 s for one
//! request, 44 s for each of four). Now the first one to arrive computes it and the others wait for the common part, receive its KV
//! rows and compute only what differs. A slot that is not working any more (its request ended) also gives its rows.
//!
//! * The output cannot change: only the leading TOKEN IDS that are equal, under the same adapter set, are taken; at least the last
//!   token is always computed; the rows are copied bit for bit, and batch == token by token, so a copied row equals a computed one.
//! * Every session keeps its own copy of the rows (the attention reads one contiguous block): this saves time, not memory.
//! * Only what `prefix_kv_rows` supports: plain KV cache (f16 or 8-bit), text, CPU. Everything else runs as before.
//! * A request waits only for one that started before it (`ticket`), so two can never wait for each other. The wait ends when the rows
//!   are there, when the other request ends for any reason, or when the client leaves.
//! * With one slot there is no board and nothing here runs. `BURITI_NO_PREFIX_SHARE=1` turns it off (read once per process).

use std::{
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Condvar, Mutex, MutexGuard, Weak,
    },
    time::Duration,
};

use super::model::Session;

/// A shorter gain than this is simply computed.
const MIN_GAIN: usize = 64;
/// How often a waiting request checks that its client is still there.
const POLL: Duration = Duration::from_millis(10);

/// Planted bugs for the tests with teeth: `BURITI_PLANT_A69_SHARE=<n>`. 1 the tokens are not compared; 2 the adapter set is not
/// compared; 3 the rows are given before they are computed; 4 a request that ended stays on the board; 5 nothing is
/// shared; 6 a shorter part is cut out of a longer copy at the wrong place.
fn plant(n: u8) -> bool {
    #[cfg(test)]
    {
        static P: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        *P.get_or_init(|| std::env::var("BURITI_PLANT_A69_SHARE").ok().and_then(|v| v.parse().ok()).unwrap_or(0)) == n
    }
    #[cfg(not(test))]
    {
        let _ = n;
        false
    }
}

fn off() -> bool {
    static V: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *V.get_or_init(|| std::env::var_os("BURITI_NO_PREFIX_SHARE").is_some_and(|v| !v.is_empty() && v != "0"))
}

/// Rows `0..n` of a session, set aside for the ones that wait.
struct Copy {
    n: usize,
    data: Vec<u8>,
}

/// A request being computed.
struct Running {
    ticket: u64,
    prompt: Arc<[u32]>,
    lora_key: u64,
    rows: Vec<usize>,
    /// (ticket, tokens) of every request that waits for rows of this one
    wants: Vec<(u64, usize)>,
    /// lives while somebody waits
    copy: Option<Arc<Copy>>,
    /// no memory for a copy: nobody should wait for it
    refused: bool,
}

#[derive(Default)]
struct State {
    next: u64,
    running: Vec<Option<Running>>,
}

/// One per loaded model with more than one slot.
pub(super) struct Board {
    state: Mutex<State>,
    cv: Condvar,
    sessions: Vec<Weak<Mutex<Session>>>,
    /// somebody waits for session `i` (spares the lock of `state` at every token)
    asked: Vec<AtomicBool>,
    /// held while a session at rest is looked at and copied, so that two requests never miss it because of each other
    resting: Mutex<()>,
    min_gain: AtomicUsize,
    /// tokens received instead of computed (tests)
    pub(super) taken: AtomicUsize,
}

/// The place of one session on the board.
#[derive(Clone)]
pub(crate) struct Seat {
    board: Arc<Board>,
    index: usize,
}

fn common(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b).take_while(|(x, y)| x == y).count()
}

/// Is there memory for a copy of `n` rows? A small one is always made.
fn room(rows: &[usize], n: usize) -> bool {
    let mb = (rows.iter().sum::<usize>() * n * 2) >> 20;
    mb < 32 || crate::embeddings::measure_ram().1.is_none_or(|free_mb| free_mb >= mb as u64 * 2 + 512)
}

/// Positions `0..n` out of a copy that holds more.
fn cut(c: &Copy, rows: &[usize], n: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(rows.iter().map(|r| r * n * 2).sum());
    let mut from = 0;
    for &r in rows {
        out.extend_from_slice(&c.data[from..from + r * n * 2]);
        from += r * if plant(6) { n } else { c.n } * 2;
    }
    out
}

impl Board {
    /// Gives a seat to every session.
    pub(super) fn seat_all(sessions: &[Arc<Mutex<Session>>]) -> Arc<Board> {
        let board = Arc::new(Board {
            state: Mutex::new(State { next: 0, running: sessions.iter().map(|_| None).collect() }),
            cv: Condvar::new(),
            sessions: sessions.iter().map(Arc::downgrade).collect(),
            asked: sessions.iter().map(|_| AtomicBool::new(false)).collect(),
            resting: Mutex::new(()),
            min_gain: AtomicUsize::new(MIN_GAIN),
            taken: AtomicUsize::new(0),
        });
        for (index, s) in sessions.iter().enumerate() {
            s.lock().unwrap_or_else(|e| e.into_inner()).seat = Some(Seat { board: board.clone(), index });
        }
        board
    }

    #[cfg(test)]
    pub(super) fn set_min_gain(&self, n: usize) {
        self.min_gain.store(n, Ordering::Relaxed);
    }

    fn state(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The session at rest that holds the most of `prompt`: (tokens, index). It never blocks: a session in use is skipped.
    fn idle_best(&self, me: usize, prompt: &[u32], lora_key: u64, rows: &[usize], usable: usize) -> Option<(usize, usize)> {
        let held = |w: &Weak<Mutex<Session>>| w.upgrade()?.try_lock().ok().map(|s| s.shareable(prompt, lora_key, rows).min(usable));
        self.sessions.iter().enumerate().filter(|(i, _)| *i != me).filter_map(|(i, w)| held(w).map(|n| (n, i))).max_by_key(|&(n, i)| (n, std::cmp::Reverse(i)))
    }
}

impl Board {
    /// Is there a session in use whose request is not on the board?
    fn unlisted(&self, me: usize) -> bool {
        let st = self.state();
        (0..self.sessions.len()).any(|i| i != me && st.running[i].is_none() && self.sessions[i].upgrade().is_some_and(|s| s.try_lock().is_err()))
    }
}

/// The request of a session is on the board while this lives.
pub(super) struct Turn {
    seat: Seat,
}

enum Waited {
    Rows(Vec<u8>),
    /// the other request ended, or has no memory for a copy
    Lost,
    ClientLeft,
}

impl Turn {
    /// Puts the request on the board and takes what another session already has, or is computing right now. Call it when the session is
    /// ready to be reused (after the copies in memory and on disk were looked at) and before `reusable_prefix`. `None` = this request
    /// shares nothing.
    pub(super) fn begin(sess: &mut Session, prompt: &[u32], lora_key: u64, gone: &dyn Fn() -> bool) -> Option<Turn> {
        let seat = sess.seat.clone()?;
        if off() || plant(5) || prompt.len() > sess.ctx() {
            return None;
        }
        let rows = sess.prefix_kv_rows()?;
        let (board, me) = (seat.board.clone(), seat.index);
        let ticket = {
            let mut st = board.state();
            st.next += 1;
            let ticket = st.next;
            board.asked[me].store(false, Ordering::Release);
            st.running[me] = Some(Running { ticket, prompt: prompt.into(), lora_key, rows: rows.clone(), wants: Vec::new(), copy: None, refused: false });
            ticket
        };
        let turn = Turn { seat };
        let usable = prompt.len().saturating_sub(1);
        let least = sess.shareable(prompt, lora_key, &rows).min(usable) + board.min_gain.load(Ordering::Relaxed);
        // looks left after a request this one waited for ended: its session is given back a moment later
        let mut looks = 0;
        let mut patient = true;
        while usable >= least {
            let resting = board.resting.lock().unwrap_or_else(|e| e.into_inner());
            let idle = board.idle_best(me, prompt, lora_key, &rows, usable).filter(|b| b.0 >= least);
            // the request that shares the most among the ones that started before; the earliest of equals is the furthest along
            let busy = board
                .state()
                .running
                .iter()
                .enumerate()
                .filter_map(|(i, r)| r.as_ref().map(|r| (i, r)))
                .filter(|(_, r)| r.ticket < ticket && !r.refused && r.rows == rows && (r.lora_key == lora_key || plant(2)))
                .map(|(i, r)| (if plant(1) { r.prompt.len().min(usable) } else { common(&r.prompt, prompt).min(usable) }, i, r.ticket))
                .filter(|b| b.0 >= least)
                .max_by_key(|&(n, _, t)| (n, std::cmp::Reverse(t)));
            match (idle, busy) {
                (Some((n, i)), b) if b.is_none_or(|b| n >= b.0) => {
                    let data = board.sessions[i].upgrade().and_then(|s| {
                        let s = s.try_lock().ok()?;
                        (s.shareable(prompt, lora_key, &rows) >= n && room(&rows, n)).then(|| s.prefix_kv_export(&rows, n))
                    });
                    drop(resting);
                    if let Some(d) = data {
                        turn.fill(sess, prompt, lora_key, &rows, n, &d);
                    }
                    break;
                }
                (_, Some((n, i, t))) => {
                    drop(resting);
                    match board.wait_for(i, t, ticket, &rows, n, gone) {
                        Waited::Rows(d) => {
                            turn.fill(sess, prompt, lora_key, &rows, n, &d);
                            break;
                        }
                        Waited::Lost => looks = 20,
                        Waited::ClientLeft => break,
                    }
                }
                _ => {
                    drop(resting);
                    // a request that just ended still holds its session for an instant
                    if looks == 0 && patient && board.unlisted(me) {
                        looks = 2;
                    }
                    patient = false;
                    if looks == 0 || gone() {
                        break;
                    }
                    looks -= 1;
                    std::thread::sleep(POLL);
                }
            }
        }
        Some(turn)
    }

    fn fill(&self, sess: &mut Session, prompt: &[u32], lora_key: u64, rows: &[usize], n: usize, data: &[u8]) {
        if sess.prefix_kv_import(rows, n, data) {
            sess.tokens = prompt[..n].to_vec();
            sess.cache_owner = 1;
            sess.lora_key = lora_key;
            sess.img_key = 0;
            sess.spans.clear();
            self.seat.board.taken.fetch_add(n, Ordering::Relaxed);
            eprintln!("[native] shared start of the prompt: {n} tokens taken from another request");
        }
    }

    /// Call it after every step of the request: sets aside the rows that somebody waits for, as soon as they are computed.
    pub(super) fn progress(&self, sess: &Session) {
        let (board, me) = (&self.seat.board, self.seat.index);
        if !board.asked[me].load(Ordering::Acquire) {
            return;
        }
        let mut st = board.state();
        let Some(r) = st.running[me].as_mut() else { return };
        let done = common(&sess.tokens, &r.prompt);
        let Some(n) = r.wants.iter().map(|w| w.1).filter(|&n| n <= done || plant(3)).max() else { return };
        if r.copy.as_ref().is_some_and(|c| c.n >= n) {
            return;
        }
        if room(&r.rows, n) {
            r.copy = Some(Arc::new(Copy { n, data: sess.prefix_kv_export(&r.rows, n) }));
        } else {
            r.refused = true;
            r.wants.clear();
            board.asked[me].store(false, Ordering::Release);
        }
        drop(st);
        board.cv.notify_all();
    }
}

impl Board {
    /// Waits until request `t` of session `i` has the first `n` rows.
    fn wait_for(&self, i: usize, t: u64, me: u64, rows: &[usize], n: usize, gone: &dyn Fn() -> bool) -> Waited {
        let mut st = self.state();
        let mut asked = false;
        loop {
            let Some(r) = st.running[i].as_mut().filter(|r| r.ticket == t && !r.refused) else { return Waited::Lost };
            if let Some(c) = r.copy.clone().filter(|c| c.n >= n) {
                self.leave(&mut st, i, me);
                drop(st);
                return Waited::Rows(cut(&c, rows, n));
            }
            if !asked {
                asked = true;
                r.wants.push((me, n));
                self.asked[i].store(true, Ordering::Release);
            }
            if gone() {
                self.leave(&mut st, i, me);
                return Waited::ClientLeft;
            }
            st = self.cv.wait_timeout(st, POLL).unwrap_or_else(|e| e.into_inner()).0;
        }
    }

    /// Request `me` does not wait for session `i` any more; the copy goes with the last one.
    fn leave(&self, st: &mut State, i: usize, me: u64) {
        if let Some(r) = st.running[i].as_mut() {
            r.wants.retain(|w| w.0 != me);
            if r.wants.is_empty() {
                r.copy = None;
                self.asked[i].store(false, Ordering::Release);
            }
        }
    }
}

impl Drop for Turn {
    fn drop(&mut self) {
        if plant(4) {
            return;
        }
        let (board, me) = (&self.seat.board, self.seat.index);
        board.state().running[me] = None;
        board.asked[me].store(false, Ordering::Release);
        board.cv.notify_all();
    }
}

#[cfg(test)]
#[path = "prefix_share_tests.rs"]
mod tests;
