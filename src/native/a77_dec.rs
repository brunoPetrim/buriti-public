//! Round a77: candidates for the speed of the ANSWER (one token at a time) on the CPU. Every one of them keeps the bits of the output
//! (logits and KV cache) and has its own environment switch, read once per process (diagnosis only, never the web interface), so that
//! each can be measured alone with paired runs of the same executable:
//!
//! * `BURITI_ROPE_PER_HEAD=1`: back to the old rotary route of `Model::forward`, which computed the sine and cosine of every pair again
//!   for every head of every layer. Default: the pairs of the position are computed once per rotary plan of the token (`RopeOnce`).
//! * `BURITI_DECODE_AWAKE=1`: while an answer is generated the workers of the engine's pool do not park between the many small jobs of
//!   one token (`Awake`). OFF by default: it burns every core of the pool for as long as the answer lasts.
//! * `BURITI_ATTN_DECODE_TILED=1`: x86-64 AVX2, f16 cache: the one-token attention goes through the tiled kernel of the prefill
//!   (`vmath::attend_block_avx2`, the route a processor with AVX-512 already takes), which converts every V row once instead of once
//!   per pass. OFF by default until measured.
//! * `BURITI_ATTN_DECODE_SERIAL=1`: back to the serial loop over the KV heads in `Model::forward`. Default: above
//!   `DECODE_PAR_MIN_WORK` the KV heads of a layer run as parallel tasks (each head keeps its own arithmetic and its own output slice).
//!   `BURITI_ATTN_DECODE_PAR_MIN=<n>` changes that threshold (positions times query values; 0 = always).
//! * `BURITI_SAMPLE_OLD=1`: back to the old candidate selection of the sampler (a vector of the whole vocabulary per token).
//!
//! What was and was not shown: nothing here was measured when it was written (the round that wrote it did not compile). The tests
//! (`a77_dec_tests.rs` here and in `model`) compare each new route with the old one bit for bit; the speed is for the paired runs.
//! Planted bugs: `BURITI_PLANT_A77_DEC=<n>`: 1 the rotary table uses the position of the previous token, 2 the local plan uses the
//! global frequencies, 3 the parallel attention writes KV head g into the slice of head g + 1, 4 the candidate selection drops the
//! last candidate of a tie, 5 the flag of the awake workers is not cleared.

use std::cell::{Cell, RefCell};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::Instant;

/// Planted bugs of this round (test builds only, read once per process). `false` and free outside tests.
#[cfg(test)]
pub(crate) fn a77_plant(n: u32) -> bool {
    static ENV: OnceLock<u32> = OnceLock::new();
    *ENV.get_or_init(|| std::env::var("BURITI_PLANT_A77_DEC").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0)) == n
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn a77_plant(_: u32) -> bool {
    false
}

/// `BURITI_DIAG` is set (read once): the extra phase clocks of this round only run with it.
pub(crate) fn diag_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("BURITI_DIAG").is_some())
}

// =====================================================================================================================
// The switches
// =====================================================================================================================

/// Work of one layer's decode attention (cache positions seen times query values, `n_head * head_dim`) from which the KV heads run as
/// parallel tasks. Below it the serial loop wins: a task costs a few microseconds and a worker that went to sleep tens of them, while
/// the whole attention of a layer is about two fused multiply-adds per unit of this product. 2^19 = 256 positions for Qwen3 0.6B and
/// Llama 3.2 1B (2048 query values), 586 for Qwen2.5 0.5B (896). A guess on the safe side, NOT measured: `BURITI_ATTN_DECODE_PAR_MIN`.
pub(crate) const DECODE_PAR_MIN_WORK: usize = 1 << 19;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Switches {
    /// `BURITI_ROPE_PER_HEAD=1`: the old rotary route of the one-token pass.
    pub rope_per_head: bool,
    /// `BURITI_DECODE_AWAKE=1`: the workers do not park while an answer is generated.
    pub awake: bool,
    /// `BURITI_ATTN_DECODE_TILED=1`: AVX2 one-token attention through the tiled kernel.
    pub attn_tiled: bool,
    /// `BURITI_ATTN_DECODE_SERIAL=1`: the serial loop over the KV heads.
    pub attn_serial: bool,
    /// `BURITI_ATTN_DECODE_PAR_MIN=<n>`: the threshold of the parallel KV heads; 0 = always (even on a pool of one thread: the tests).
    pub attn_par_min: usize,
    /// `BURITI_SAMPLE_OLD=1`: the old candidate selection and the old greedy choice.
    pub sample_old: bool,
}

impl Switches {
    pub(crate) const DEFAULT: Switches = Switches { rope_per_head: false, awake: false, attn_tiled: false, attn_serial: false, attn_par_min: DECODE_PAR_MIN_WORK, sample_old: false };
}

fn flag(v: Option<&str>) -> bool {
    matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("true") | Some("on") | Some("yes"))
}

/// The switches from the six raw values (`None` = not set). Pure: what the tests exercise. An unreadable value means the default.
pub(crate) fn from_values(rope_per_head: Option<&str>, awake: Option<&str>, tiled: Option<&str>, serial: Option<&str>, par_min: Option<&str>, sample_old: Option<&str>) -> Switches {
    Switches {
        rope_per_head: flag(rope_per_head),
        awake: flag(awake),
        attn_tiled: flag(tiled),
        attn_serial: flag(serial),
        attn_par_min: par_min.and_then(|s| s.trim().parse::<usize>().ok()).unwrap_or(DECODE_PAR_MIN_WORK),
        sample_old: flag(sample_old),
    }
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: Cell<Option<Switches>> = const { Cell::new(None) };
    /// Tests: layers of this thread's `forward` calls whose KV heads ran as parallel tasks.
    pub(crate) static PAR_LAYERS: Cell<usize> = const { Cell::new(0) };
    /// Tests: rotary tables that `RopeOnce` built on this thread.
    pub(crate) static ROPE_TABLES: Cell<usize> = const { Cell::new(0) };
    /// Tests: one-token attention calls of this thread that took the tiled kernel because of the switch.
    pub(crate) static TILED_CALLS: Cell<usize> = const { Cell::new(0) };
}

/// TESTS ONLY: run `f` with these switches on THIS thread (a switch read on a worker thread of rayon still sees the process value).
#[cfg(test)]
pub(crate) fn with_switches<R>(s: Switches, f: impl FnOnce() -> R) -> R {
    struct Reset(Option<Switches>);
    impl Drop for Reset {
        fn drop(&mut self) {
            OVERRIDE.with(|c| c.set(self.0));
        }
    }
    let _reset = Reset(OVERRIDE.with(|c| c.replace(Some(s))));
    f()
}

/// The switches of this process (read once from the environment; one line in the log names them when any is not the default).
pub(crate) fn switches() -> Switches {
    #[cfg(test)]
    if let Some(s) = OVERRIDE.with(|c| c.get()) {
        return s;
    }
    static S: OnceLock<Switches> = OnceLock::new();
    *S.get_or_init(|| {
        let g = |k: &str| std::env::var(k).ok();
        let s = from_values(
            g("BURITI_ROPE_PER_HEAD").as_deref(),
            g("BURITI_DECODE_AWAKE").as_deref(),
            g("BURITI_ATTN_DECODE_TILED").as_deref(),
            g("BURITI_ATTN_DECODE_SERIAL").as_deref(),
            g("BURITI_ATTN_DECODE_PAR_MIN").as_deref(),
            g("BURITI_SAMPLE_OLD").as_deref(),
        );
        if s != Switches::DEFAULT {
            eprintln!(
                "[native] decode switches (diagnosis): RoPE per head {}, awake workers {}, tiled one-token attention {}, serial KV heads {}, parallel KV heads from {} (positions x query values), old sampler {}",
                s.rope_per_head, s.awake, s.attn_tiled, s.attn_serial, s.attn_par_min, s.sample_old
            );
        }
        s
    })
}

/// Do the KV heads of a layer run as parallel tasks? `np` = cache positions the token sees in this layer, `q_dim` = `n_head * head_dim`,
/// `threads` = threads of the pool this pass runs on. The answer never changes a bit of the output, only who computes each head.
pub(crate) fn decode_heads_parallel(np: usize, q_dim: usize, threads: usize) -> bool {
    let s = switches();
    !s.attn_serial && (threads > 1 || s.attn_par_min == 0) && np.saturating_mul(q_dim) >= s.attn_par_min
}

thread_local! {
    static SCORES: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// The attention scratch of this thread with at least `n` values (its content is whatever the last call left: the kernels write every
/// score before they read it). One buffer per thread, grown as needed, so a parallel task of `forward` allocates nothing per token.
/// `f` must not call back into this function (the attention kernels do not).
pub(crate) fn with_scores<R>(n: usize, f: impl FnOnce(&mut [f32]) -> R) -> R {
    SCORES.with(|c| {
        let mut v = c.borrow_mut();
        if v.len() < n {
            v.resize(n, 0.0);
        }
        f(&mut v[..n])
    })
}

// =====================================================================================================================
// RoPE once per token
// =====================================================================================================================

struct RopePlan {
    inv: Vec<f32>,
    ms: u32,
    cs: Vec<(f32, f32)>,
}

/// The `(sin * mscale, cos * mscale)` pairs of ONE position for every rotary plan the layers of a token ask for (the global one, the
/// local one of the sliding layers, the two of Spark-X2.5...). A plan is its pair frequencies and its magnitude, compared bit by bit,
/// so two layers that carry equal copies of the frequencies share a table. Each pair is computed exactly as `model::rope` computes it
/// for one head (`rope_sin_cos(pos as f32 * inv[i])`, then each of the two times `mscale`), and a head is then rotated by `rope_cs`
/// with the same `rot_pair`: the bits of Q and K are those of the per-head route. The values do not depend on the head or the layer,
/// which is why once is enough.
pub(crate) struct RopeOnce {
    plans: Vec<RopePlan>,
}

impl RopeOnce {
    pub(crate) fn new() -> RopeOnce {
        RopeOnce { plans: Vec::new() }
    }

    /// The pairs of position `pos` for the frequencies `inv` and the magnitude `mscale` (`inv.len()` pairs, as `model::rope` rotates).
    pub(crate) fn get(&mut self, pos: usize, inv: &[f32], mscale: f32) -> &[(f32, f32)] {
        let ms = mscale.to_bits();
        let same = |p: &RopePlan| p.ms == ms && p.inv.len() == inv.len() && p.inv.iter().zip(inv).all(|(a, b)| a.to_bits() == b.to_bits());
        let found = self.plans.iter().position(same);
        let at = match found {
            Some(i) => i,
            None => {
                // planted 1: the table of the previous position
                let p = if a77_plant(1) { pos.saturating_sub(1) } else { pos };
                let cs = inv
                    .iter()
                    .map(|&f| {
                        let (sin, cos) = super::model::rope_sin_cos(p as f32 * f);
                        (sin * mscale, cos * mscale)
                    })
                    .collect();
                #[cfg(test)]
                ROPE_TABLES.with(|c| c.set(c.get() + 1));
                self.plans.push(RopePlan { inv: inv.to_vec(), ms, cs });
                self.plans.len() - 1
            }
        };
        &self.plans[at].cs
    }
}

// =====================================================================================================================
// Workers kept awake while an answer is generated
// =====================================================================================================================

/// Without a heartbeat for this long a keeper gives its thread back to rayon (which parks it): a generation that stalls (a client that
/// does not read, a very slow token) must not burn the cores for ever. The next heartbeat sends the keepers again.
pub(crate) const AWAKE_STALE_MS: u64 = 2000;
/// Shortest time between two broadcasts of the keepers of one generation.
const AWAKE_RECAST_MS: u64 = 50;

thread_local! {
    /// This thread is running the generation loop of a request: a keeper must never spin on it (it would wait for a flag that only
    /// this thread clears).
    static GENERATING: Cell<bool> = const { Cell::new(false) };
    /// This thread is inside the loop of a keeper job.
    static IN_KEEPER: Cell<bool> = const { Cell::new(false) };
}

/// The state one generation shares with its keepers.
pub(crate) struct AwakeShared {
    on: AtomicBool,
    beat_ms: AtomicU64,
    cast_ms: AtomicU64,
    alive: AtomicUsize,
    stale_ms: u64,
    t0: Instant,
}

impl AwakeShared {
    fn now_ms(&self) -> u64 {
        self.t0.elapsed().as_millis() as u64
    }
    /// The flag the keepers loop on.
    #[allow(dead_code)] // the tests
    pub(crate) fn is_on(&self) -> bool {
        self.on.load(Ordering::SeqCst)
    }
    /// Keeper jobs in circulation right now.
    #[allow(dead_code)] // the tests
    pub(crate) fn alive(&self) -> usize {
        self.alive.load(Ordering::SeqCst)
    }
}

/// While this value lives (and the switch is on) the OTHER workers of the current rayon pool do not park: each of them keeps running
/// a short "keeper" job that looks for work of the pool (`rayon::yield_now`) a few hundred times and then queues itself again, so the
/// next matrix product of the token finds them awake; they still take every job the generation thread offers. The flag is cleared by
/// `Drop`, so every way out of the generation (the end, an error, a cancelled request, a panic) stops the keepers. Nothing is
/// computed differently: only which thread is awake.
///
/// Why short jobs that queue themselves, and not one job that loops until the flag is cleared: rayon hands a queued job to a worker
/// that is WAITING for a nested parallel loop too. A job that loops for the whole answer would then sit on top of that wait, and the
/// loop below it (possibly a piece of this very token, or of another request of the same pool) could not return. A keeper job
/// returns after `KEEPER_SPINS` looks, so a wait below it sees its latch a few microseconds late at worst.
pub(crate) struct Awake {
    sh: Option<Arc<AwakeShared>>,
    prev: bool,
}

/// Looks for work per keeper job before it queues itself again.
const KEEPER_SPINS: u32 = 256;

impl Awake {
    /// `enabled == false` (the default of the switch), or a pool of one thread: nothing is started and every method is a no-op.
    pub(crate) fn begin(enabled: bool) -> Awake {
        Awake::begin_with(enabled, AWAKE_STALE_MS)
    }

    /// `begin` with another stale time (the tests).
    pub(crate) fn begin_with(enabled: bool, stale_ms: u64) -> Awake {
        if !enabled || rayon::current_num_threads() < 2 {
            return Awake { sh: None, prev: false };
        }
        let sh = Arc::new(AwakeShared { on: AtomicBool::new(true), beat_ms: AtomicU64::new(0), cast_ms: AtomicU64::new(0), alive: AtomicUsize::new(0), stale_ms, t0: Instant::now() });
        let prev = GENERATING.with(|c| c.replace(true));
        cast(&sh);
        Awake { sh: Some(sh), prev }
    }

    /// The heartbeat, once per generated token: the keepers that gave up during a stall are sent again.
    pub(crate) fn beat(&self) {
        if let Some(sh) = &self.sh {
            let now = sh.now_ms();
            sh.beat_ms.store(now, Ordering::Relaxed);
            if sh.alive.load(Ordering::Relaxed) == 0 && now.saturating_sub(sh.cast_ms.load(Ordering::Relaxed)) >= AWAKE_RECAST_MS {
                cast(sh);
            }
        }
    }

    /// The shared state (`None` when nothing was started).
    #[allow(dead_code)] // the tests
    pub(crate) fn shared(&self) -> Option<Arc<AwakeShared>> {
        self.sh.clone()
    }
}

impl Drop for Awake {
    fn drop(&mut self) {
        if let Some(sh) = &self.sh {
            // planted 5: the flag stays set (the keepers then only leave when the heartbeat goes stale)
            if !a77_plant(5) {
                sh.on.store(false, Ordering::SeqCst);
            }
            GENERATING.with(|c| c.set(self.prev));
        }
    }
}

/// One keeper for every thread of the current pool but the ones that run a generation loop.
fn cast(sh: &Arc<AwakeShared>) {
    sh.cast_ms.store(sh.now_ms(), Ordering::Relaxed);
    let sh = sh.clone();
    rayon::spawn_broadcast(move |_| {
        // The thread of a generation (this one's or another request's) gets no keeper: it reaches this job while it waits for a
        // parallel loop of its own token.
        if GENERATING.with(|c| c.get()) {
            return;
        }
        sh.alive.fetch_add(1, Ordering::SeqCst);
        keeper(sh.clone());
    });
}

/// One keeper job (see `Awake`). It ends for good when the flag is cleared or the heartbeat is stale (the thread then goes back to
/// rayon, which parks it); otherwise it queues itself again on the worker that ran it.
fn keeper(sh: Arc<AwakeShared>) {
    if !sh.on.load(Ordering::Relaxed) || sh.now_ms().saturating_sub(sh.beat_ms.load(Ordering::Relaxed)) > sh.stale_ms {
        sh.alive.fetch_sub(1, Ordering::SeqCst);
        return;
    }
    // A generation thread that took this job from another worker's queue only passes it on, and so does a thread that is already
    // inside a keeper (it took a second one while it looked for work): nested keepers would multiply the time a job takes to return.
    if !GENERATING.with(|c| c.get()) && !IN_KEEPER.with(|c| c.replace(true)) {
        for _ in 0..KEEPER_SPINS {
            if rayon::yield_now().is_none() {
                break; // not a thread of a pool (cannot happen for a job of the pool)
            }
            std::hint::spin_loop();
        }
        IN_KEEPER.with(|c| c.set(false));
    }
    rayon::spawn(move || keeper(sh));
}

// =====================================================================================================================
// The sampler: greedy choice and candidate selection
// =====================================================================================================================

/// An integer with the order of `f32::total_cmp` (the transform `total_cmp` itself applies to the bits): `key(a).cmp(&key(b))` equals
/// `a.total_cmp(&b)` for every pair, NaN and the two zeros included (test `a77_dec_key_has_the_order_of_total_cmp`).
#[inline(always)]
pub(crate) fn key(x: f32) -> i32 {
    let b = x.to_bits() as i32;
    b ^ ((((b >> 31) as u32) >> 1) as i32)
}

/// The old greedy choice: `max_by(total_cmp)`, which gives the LAST of several equal maxima; 0 for no logits.
pub(crate) fn argmax_old(logits: &[f32]) -> u32 {
    logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap_or(0)
}

/// The same answer as `argmax_old` for every input: the largest key in one pass without a branch on the index (the compiler can use
/// vector instructions for it), then the LAST position that holds it.
pub(crate) fn argmax(logits: &[f32]) -> u32 {
    let Some(best) = logits.iter().map(|&x| key(x)).max() else { return 0 };
    logits.iter().rposition(|&x| key(x) == best).unwrap_or(0) as u32
}

/// Candidates the sampler keeps for a `top_k` parameter and a vocabulary of `n` logits (0 = all of them).
pub(crate) fn k_of(top_k: usize, n: usize) -> usize {
    if top_k == 0 {
        n
    } else {
        top_k.clamp(1, n)
    }
}

/// The old candidate selection: the indices of the `k` largest logits, largest first (`k >= n`: all of them). Among exactly equal
/// logits both WHICH ones make the cut and their order are whatever the unstable selection and sort of the standard library leave.
pub(crate) fn top_k_old(logits: &[f32], k: usize) -> Vec<u32> {
    let n = logits.len();
    let mut idx: Vec<u32> = (0..n as u32).collect();
    if k < n {
        idx.select_nth_unstable_by(k - 1, |a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
        idx.truncate(k);
    }
    idx.sort_unstable_by(|a, b| logits[*b as usize].total_cmp(&logits[*a as usize]));
    idx
}

/// Largest `k` the one-pass selection serves (an insertion moves up to `k` entries).
pub(crate) const TOPK_FAST_MAX: usize = 128;

/// The same list as `top_k_old` for every input, without the vector of the whole vocabulary when that can be guaranteed: one pass
/// keeps the `k + 1` largest logits in a small sorted buffer. When those `k + 1` are all different (in the order of `total_cmp`) the
/// `k` largest and their order are unique, so the old code can only give the same list. With ANY tie among them (inside the list or
/// at the cut) the answer of the old code depends on the internals of the unstable sort, which cannot be copied: the old code runs.
/// Also the old code for `k >= n` (no top-k) and for a large `k`.
pub(crate) fn top_k(logits: &[f32], k: usize) -> Vec<u32> {
    if k == 0 || k >= logits.len() || k > TOPK_FAST_MAX {
        return top_k_old(logits, k);
    }
    match top_k_distinct(logits, k) {
        Some(v) => v,
        None => top_k_old(logits, k),
    }
}

/// The `k` largest, largest first, or `None` when two of the `k + 1` largest are equal. Needs `1 <= k < logits.len()`.
fn top_k_distinct(logits: &[f32], k: usize) -> Option<Vec<u32>> {
    let m = k + 1;
    // sorted by key, largest first; an equal key goes AFTER the ones already kept, so equal entries sit side by side
    let mut best: Vec<(i32, u32)> = Vec::with_capacity(m);
    for (i, &x) in logits.iter().enumerate() {
        let kx = key(x);
        // Not larger than the smallest kept: it cannot be among the k largest unless it ties with the entry at the cut, and that tie
        // is already in the buffer (the check below sees it).
        if best.len() == m && kx <= best[m - 1].0 {
            continue;
        }
        let at = best.partition_point(|e| e.0 >= kx);
        // planted 4: the last candidate of a tie is dropped (and the tie is never seen)
        if a77_plant(4) && at > 0 && best[at - 1].0 == kx {
            continue;
        }
        if best.len() == m {
            best.pop();
        }
        best.insert(at, (kx, i as u32));
    }
    if best.windows(2).any(|w| w[0].0 == w[1].0) {
        return None;
    }
    Some(best[..k].iter().map(|e| e.1).collect())
}
