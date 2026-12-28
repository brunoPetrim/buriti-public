//! ARM64 performance candidates (round a37, part A): every one is behind its OWN environment switch, read once per process, and every
//! default is "off" (the code that runs without a switch is the code that ran before). A candidate becomes the default only after the
//! manual `perf-arm` workflow has shown a gain in two runs (docs/CI.md, "perf-arm").
//!
//! The switches (environment only, never the web interface; an unreadable or out-of-range value means "off"):
//!
//! * `BURITI_ARM_PREFETCH=1..4`: the repacked ARM64 kernels issue `prfm` for the blocks `n` positions ahead of the one they work on
//!   (a prefetch changes no value; it is a hint to the cache).
//! * `BURITI_ARM_DECODE_ILP=1`: the `sdot` kernels of the repacked Q4_K, Q5_K, Q8_0, Q4_0 and Q5_0 split the chain of dependent `sdot`
//!   of ONE activation over two accumulators (even and odd chunks) and add them at the end. Integer sums: the same bits.
//! * `BURITI_M1_TILE=1`: the same kernels work on TWO activations at once over the weights they decoded (a 4-row or 8-row by 2-activation
//!   tile: eight independent accumulator chains instead of four). Integer sums: the same bits. Only the `sdot` path (no `i8mm`).
//! * `BURITI_SPIN_POOL_US=n` (1..=2000): the decode matrix-vector product of a repacked tensor runs on a small pool of threads that
//!   SPIN for `n` microseconds after a job before they park, instead of the rayon pool whose workers sleep between the many small jobs
//!   of one token. Every 8-row group is computed by the same code, so the bytes cannot change; busy pool = rayon path.
//! * `BURITI_ARM_PLAIN_DECODE=1` (a69): with one activation the repacked Q8_0 and Q6_K tensors are read from the FILE with the plain `sdot`
//!   kernel, which is faster there on a Neoverse; the prompt keeps the repacked copy. Same bits. It costs memory: both copies are in use.
//! * `BURITI_DECODE_ROWS=n` (a multiple of 8, 8..=256, default 16): rows per task of that product.
//!
//! **What was and was not shown (read this first).** Nothing here ran on ARM hardware and no speed was measured. Shown on the
//! development machine: the parsing of the switches (default off), the spin pool against a sequential run (many jobs, parking,
//! panics, a busy pool), and, through the emulator, that the kernel variants give the same bits as the plain kernels. Whether any
//! candidate is FASTER is exactly what the `perf-arm` workflow decides.

#![allow(dead_code)]

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::{Duration, Instant};

pub(crate) const DEFAULT_DECODE_ROWS: usize = 16;

/// The switches of this module as one value (copied by the kernels once per call).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Switches {
    /// Blocks of look-ahead of the `prfm` hints; 0 = off.
    pub prefetch: usize,
    /// Microseconds the spin pool threads spin before parking; 0 = off (the rayon path).
    pub spin_us: u32,
    /// Rows per task of the decode product (a multiple of 8).
    pub decode_rows: usize,
    /// Two accumulators for the chain of one activation.
    pub decode_ilp: bool,
    /// Two activations per pass over the decoded weights.
    pub m1_tile: bool,
    /// One token at a time, the repacked Q8_0 and Q6_K tensors are read from the file with the plain `sdot` kernel (`BURITI_ARM_PLAIN_DECODE=1`).
    pub plain_decode: bool,
}

impl Switches {
    pub(crate) const OFF: Switches = Switches { prefetch: 0, spin_us: 0, decode_rows: DEFAULT_DECODE_ROWS, decode_ilp: false, m1_tile: false, plain_decode: false };
}

fn parse_prefetch(v: Option<&str>) -> usize {
    let max = if plant(6) { 99 } else { 4 };
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(n) if (1..=max).contains(&n) => n,
        _ => 0,
    }
}

fn parse_spin_us(v: Option<&str>) -> u32 {
    match v.and_then(|s| s.trim().parse::<u32>().ok()) {
        Some(n) if (1..=2000).contains(&n) => n,
        _ => 0,
    }
}

fn parse_rows(v: Option<&str>) -> usize {
    match v.and_then(|s| s.trim().parse::<usize>().ok()) {
        Some(n) if (8..=256).contains(&n) && (n % 8 == 0 || plant(5)) => n,
        _ => DEFAULT_DECODE_ROWS,
    }
}

fn parse_flag(v: Option<&str>) -> bool {
    matches!(v.map(|s| s.trim().to_ascii_lowercase()).as_deref(), Some("1") | Some("true") | Some("on") | Some("yes"))
}

/// The switches from the five raw values (a pure function: what the tests exercise).
pub(crate) fn from_values(prefetch: Option<&str>, spin: Option<&str>, rows: Option<&str>, ilp: Option<&str>, tile: Option<&str>) -> Switches {
    let mut s = Switches { prefetch: parse_prefetch(prefetch), spin_us: parse_spin_us(spin), decode_rows: parse_rows(rows), decode_ilp: parse_flag(ilp), m1_tile: parse_flag(tile), plain_decode: false };
    if plant(1) {
        // planted: the candidates are ON without any switch
        s = Switches { prefetch: 2, spin_us: 50, decode_rows: 64, decode_ilp: true, m1_tile: true, plain_decode: true };
    }
    s
}

#[cfg(test)]
thread_local! {
    static OVERRIDE: std::cell::Cell<Option<Switches>> = const { std::cell::Cell::new(None) };
}

/// TESTS ONLY: run `f` with these switches on THIS thread (the kernels of the tests run on the calling thread).
#[cfg(test)]
pub(crate) fn with_switches<R>(s: Switches, f: impl FnOnce() -> R) -> R {
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            OVERRIDE.with(|c| c.set(None));
        }
    }
    OVERRIDE.with(|c| c.set(Some(s)));
    let _reset = Reset;
    f()
}

/// The switches of this process (read once from the environment; a line in the log names the ones that are on).
pub(crate) fn switches() -> Switches {
    #[cfg(test)]
    if let Some(s) = OVERRIDE.with(|c| c.get()) {
        return s;
    }
    static S: OnceLock<Switches> = OnceLock::new();
    *S.get_or_init(|| {
        let g = |k: &str| std::env::var(k).ok();
        let mut s = from_values(g("BURITI_ARM_PREFETCH").as_deref(), g("BURITI_SPIN_POOL_US").as_deref(), g("BURITI_DECODE_ROWS").as_deref(), g("BURITI_ARM_DECODE_ILP").as_deref(), g("BURITI_M1_TILE").as_deref());
        s.plain_decode |= parse_flag(g("BURITI_ARM_PLAIN_DECODE").as_deref());
        if s != Switches::OFF {
            eprintln!("[native] experimental switches ON: prefetch {} blocks, spin pool {} us, decode rows per task {}, decode ILP {}, M1 tile {}, plain decode {}", s.prefetch, s.spin_us, s.decode_rows, s.decode_ilp, s.m1_tile, s.plain_decode);
        }
        s
    })
}

pub(crate) fn prefetch_blocks() -> usize {
    switches().prefetch
}
pub(crate) fn decode_rows() -> usize {
    switches().decode_rows
}

/// A cache hint (`prfm pldl1keep`) for the line at `p`. Never faults, even for an address outside the allocation; a no-op off ARM64.
#[inline(always)]
pub(crate) fn prefetch_read(p: *const u8) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: `prfm` is a hint: it cannot fault and reads or writes no register but the address.
    unsafe {
        std::arch::asm!("prfm pldl1keep, [{p}]", p = in(reg) p, options(nostack, preserves_flags));
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        let _ = p;
    }
}

/// Hints for the `bytes` bytes from `p` (one hint per 64 bytes).
#[inline(always)]
pub(crate) fn prefetch_block(p: *const u8, bytes: usize) {
    let mut off = 0;
    while off < bytes {
        prefetch_read(p.wrapping_add(off));
        off += 64;
    }
}

// =====================================================================================================================
// The spin pool
// =====================================================================================================================

/// One parallel job: `total` chunks, claimed one at a time by whoever is awake (the caller included).
struct Job {
    total: usize,
    next: AtomicUsize,
    done: AtomicUsize,
    panicked: AtomicBool,
    ctx: *const (),
    call: unsafe fn(*const (), usize),
}
// SAFETY: `ctx` is only dereferenced inside `call`, and only for an index below `total`, which can be claimed only until the caller has
// seen `done == total` (the caller does not return before): the borrowed data outlives every call. Later wake-ups claim nothing.
unsafe impl Send for Job {}
unsafe impl Sync for Job {}

impl Job {
    fn run(&self) {
        loop {
            let i = self.next.fetch_add(1, Ordering::Relaxed);
            if i >= self.total {
                return;
            }
            // SAFETY: see the impl of Send above.
            let r = catch_unwind(AssertUnwindSafe(|| unsafe { (self.call)(self.ctx, i) }));
            if r.is_err() {
                self.panicked.store(true, Ordering::Relaxed);
            }
            self.done.fetch_add(1, Ordering::Release);
        }
    }
}

struct Shared {
    epoch: AtomicU64,
    job: Mutex<Option<Arc<Job>>>,
    parked: AtomicUsize,
    gate: Mutex<()>,
    cv: Condvar,
    shutdown: AtomicBool,
}

/// Threads that spin for a while after each job and then park. `run` is for ONE caller at a time: a second caller gets `false` at
/// once and must use another way (the rayon path).
pub(crate) struct SpinPool {
    sh: Arc<Shared>,
    busy: Mutex<()>,
    workers: usize,
}

fn worker(sh: Arc<Shared>, spin: Duration) {
    let mut seen = sh.epoch.load(Ordering::SeqCst);
    loop {
        let t0 = Instant::now();
        let mut n = 0u32;
        let e = loop {
            let e = sh.epoch.load(Ordering::SeqCst);
            if e != seen {
                break e;
            }
            n = n.wrapping_add(1);
            if n % 64 == 0 && t0.elapsed() >= spin {
                let g = sh.gate.lock().unwrap_or_else(|p| p.into_inner());
                sh.parked.fetch_add(1, Ordering::SeqCst);
                let g = sh.cv.wait_while(g, |_| sh.epoch.load(Ordering::SeqCst) == seen).unwrap_or_else(|p| p.into_inner());
                sh.parked.fetch_sub(1, Ordering::SeqCst);
                drop(g);
                break sh.epoch.load(Ordering::SeqCst);
            }
            std::hint::spin_loop();
        };
        seen = e;
        if sh.shutdown.load(Ordering::SeqCst) {
            return;
        }
        let job = sh.job.lock().unwrap_or_else(|p| p.into_inner()).clone();
        if let Some(j) = job {
            j.run();
        }
    }
}

impl SpinPool {
    /// `workers` threads besides the caller. `None` when no thread can be started.
    pub(crate) fn new(workers: usize, spin: Duration) -> Option<SpinPool> {
        if workers == 0 {
            return None;
        }
        let sh = Arc::new(Shared { epoch: AtomicU64::new(0), job: Mutex::new(None), parked: AtomicUsize::new(0), gate: Mutex::new(()), cv: Condvar::new(), shutdown: AtomicBool::new(false) });
        let pool = SpinPool { sh: sh.clone(), busy: Mutex::new(()), workers };
        for k in 0..workers {
            let s2 = sh.clone();
            if std::thread::Builder::new().name(format!("buriti-spin-{k}")).spawn(move || worker(s2, spin)).is_err() {
                return None; // `pool` is dropped here: the threads already started are told to stop
            }
        }
        Some(pool)
    }

    /// Runs `total` chunks: `call(ctx, i)` for every `i < total`, on the caller and the workers. `false` = the pool was busy and NOTHING ran.
    pub(crate) fn run(&self, total: usize, call: unsafe fn(*const (), usize), ctx: *const ()) -> bool {
        // planted (3): the busy guard is ignored (a second caller would replace the job of the first)
        let _busy = if plant(3) {
            None
        } else {
            match self.busy.try_lock() {
                Ok(g) => Some(g),
                // a chunk that panicked re-raises on the caller while it holds this guard, which poisons the mutex: the pool itself is fine
                Err(std::sync::TryLockError::Poisoned(p)) => Some(p.into_inner()),
                Err(std::sync::TryLockError::WouldBlock) => return false,
            }
        };
        let job = Arc::new(Job { total, next: AtomicUsize::new(0), done: AtomicUsize::new(0), panicked: AtomicBool::new(false), ctx, call });
        *self.sh.job.lock().unwrap_or_else(|p| p.into_inner()) = Some(job.clone());
        self.sh.epoch.fetch_add(1, Ordering::SeqCst);
        if self.sh.parked.load(Ordering::SeqCst) > 0 {
            let _g = self.sh.gate.lock().unwrap_or_else(|p| p.into_inner());
            self.sh.cv.notify_all();
        }
        job.run();
        let mut n = 0u32;
        while job.done.load(Ordering::Acquire) < total {
            n = n.wrapping_add(1);
            if n % 1024 == 0 {
                std::thread::yield_now();
            }
            std::hint::spin_loop();
        }
        *self.sh.job.lock().unwrap_or_else(|p| p.into_inner()) = None;
        if job.panicked.load(Ordering::Relaxed) {
            drop(_busy); // release the pool before re-raising, so the unwind does not poison it
            panic!("a chunk of the spin pool panicked");
        }
        true
    }
}

impl Drop for SpinPool {
    fn drop(&mut self) {
        self.sh.shutdown.store(true, Ordering::SeqCst);
        self.sh.epoch.fetch_add(1, Ordering::SeqCst);
        let _g = self.sh.gate.lock().unwrap_or_else(|p| p.into_inner());
        self.sh.cv.notify_all();
    }
}

struct ChunkCtx<'a> {
    base: *mut f32,
    len: usize,
    chunk: usize,
    f: &'a (dyn Fn(usize, &mut [f32]) + Sync),
}

/// SAFETY: `p` is a `ChunkCtx` that outlives the call, `i * chunk < len`, and every `i` is claimed once, so the slices are disjoint.
unsafe fn call_chunk(p: *const (), i: usize) {
    let c = &*(p as *const ChunkCtx<'_>);
    let start = i * c.chunk;
    let end = (start + c.chunk).min(c.len);
    let s = std::slice::from_raw_parts_mut(c.base.add(start), end - start);
    (c.f)(if plant(2) { i.saturating_sub(1) } else { i }, s);
}

/// `f(ci, chunk)` for every chunk of `chunk` elements of `out` (the last one may be shorter), on `pool`. `false` = nothing ran (busy).
pub(crate) fn run_chunks(pool: &SpinPool, out: &mut [f32], chunk: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) -> bool {
    if chunk == 0 || out.is_empty() {
        return true;
    }
    let ctx = ChunkCtx { base: out.as_mut_ptr(), len: out.len(), chunk, f };
    pool.run(out.len().div_ceil(chunk), call_chunk, &ctx as *const ChunkCtx<'_> as *const ())
}

fn global_pool(us: u32) -> Option<&'static SpinPool> {
    static POOL: OnceLock<Option<SpinPool>> = OnceLock::new();
    POOL.get_or_init(|| SpinPool::new(rayon::current_num_threads().saturating_sub(1).min(63), Duration::from_micros(us as u64))).as_ref()
}

/// The decode product helper: with `BURITI_SPIN_POOL_US` set, runs `f(ci, chunk)` over the chunks of `out` on the spin pool and returns
/// `true`; otherwise (off, one thread, pool busy) returns `false` and the caller uses its rayon loop. The chunks are the same either way.
pub(crate) fn spin_chunks_mut(out: &mut [f32], chunk: usize, f: &(dyn Fn(usize, &mut [f32]) + Sync)) -> bool {
    let us = switches().spin_us;
    if us == 0 || chunk == 0 || out.is_empty() {
        return false;
    }
    match global_pool(us) {
        Some(p) => run_chunks(p, out, chunk, f),
        None => false,
    }
}

// =====================================================================================================================
// Test hooks and tests
// =====================================================================================================================

#[cfg(test)]
static PLANT_GLOBAL: std::sync::atomic::AtomicU8 = std::sync::atomic::AtomicU8::new(0);

#[cfg(test)]
fn env_plant() -> u8 {
    static V: OnceLock<u8> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A37_ARM").ok().and_then(|s| s.trim().parse().ok()).unwrap_or(0))
}

/// Planted defects (tests only): 1 = the candidates are on by default; 2 = chunk index off by one; 3 = the busy guard is ignored; 5 = a row count
/// that is not a multiple of 8 is accepted; 6 = a prefetch distance of up to 99. Compiles to `false` outside tests.
#[inline(always)]
fn plant(_n: u8) -> bool {
    #[cfg(test)]
    {
        PLANT_GLOBAL.load(Ordering::Relaxed) == _n || env_plant() == _n
    }
    #[cfg(not(test))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    static SERIAL: Mutex<()> = Mutex::new(());
    fn serial() -> std::sync::MutexGuard<'static, ()> {
        SERIAL.lock().unwrap_or_else(|p| p.into_inner())
    }
    struct Planted;
    impl Planted {
        fn new(n: u8) -> Planted {
            PLANT_GLOBAL.store(n, Ordering::Relaxed);
            Planted
        }
    }
    impl Drop for Planted {
        fn drop(&mut self) {
            PLANT_GLOBAL.store(0, Ordering::Relaxed);
        }
    }

    fn fill(ci: usize, s: &mut [f32]) {
        for (j, v) in s.iter_mut().enumerate() {
            *v = (ci * 1000 + j) as f32 * 0.5 + 1.0;
        }
    }
    fn sequential(len: usize, chunk: usize) -> Vec<f32> {
        let mut o = vec![0f32; len];
        o.chunks_mut(chunk).enumerate().for_each(|(ci, s)| fill(ci, s));
        o
    }
    fn same(a: &[f32], b: &[f32]) -> bool {
        a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
    }

    #[test]
    fn every_switch_defaults_to_off_and_bad_values_mean_off() {
        let _g = serial();
        assert_eq!(from_values(None, None, None, None, None), Switches::OFF);
        assert_eq!(Switches::OFF.decode_rows, 16);
        // accepted values
        let s = from_values(Some("2"), Some("50"), Some("64"), Some("1"), Some("true"));
        assert_eq!(s, Switches { prefetch: 2, spin_us: 50, decode_rows: 64, decode_ilp: true, m1_tile: true, plain_decode: false });
        // refused values fall back to off / the default
        assert_eq!(from_values(Some("0"), Some("0"), Some("0"), Some("0"), Some("off")), Switches::OFF);
        assert_eq!(from_values(Some("9"), Some("99999"), Some("12"), Some("2"), Some("")), Switches::OFF);
        assert_eq!(from_values(Some("-1"), Some("x"), Some("1000"), Some("no"), Some(" ")), Switches::OFF);
        assert_eq!(from_values(Some("4"), Some("2000"), Some("8"), None, None), Switches { prefetch: 4, spin_us: 2000, decode_rows: 8, ..Switches::OFF });
        assert_eq!(parse_rows(Some("256")), 256);
        assert_eq!(parse_rows(Some("257")), 16);
        assert_eq!(parse_rows(Some("4")), 16);
    }

    #[test]
    fn spin_pool_gives_the_sequential_result_for_every_chunk_size() {
        let _g = serial();
        let pool = SpinPool::new(3, Duration::from_micros(200)).expect("threads");
        for len in [1usize, 7, 8, 16, 100, 1000, 4096, 4099] {
            for chunk in [8usize, 16, 24, 64, 4096, 10_000] {
                let mut got = vec![0f32; len];
                assert!(run_chunks(&pool, &mut got, chunk, &fill));
                assert!(same(&got, &sequential(len, chunk)), "len {len} chunk {chunk}");
            }
        }
        let mut empty: Vec<f32> = Vec::new();
        assert!(run_chunks(&pool, &mut empty, 16, &fill));
    }

    #[test]
    fn many_jobs_in_a_row_and_after_the_threads_parked() {
        let _g = serial();
        let pool = SpinPool::new(3, Duration::from_micros(30)).expect("threads");
        for round in 0..3000usize {
            let (len, chunk) = (64 + round % 200, 8 * (1 + round % 5));
            let mut got = vec![0f32; len];
            assert!(run_chunks(&pool, &mut got, chunk, &fill));
            assert!(same(&got, &sequential(len, chunk)), "round {round}");
            if round % 700 == 699 {
                std::thread::sleep(Duration::from_millis(15)); // long enough for every worker to park
            }
        }
    }

    #[test]
    fn a_busy_pool_declines_and_runs_nothing() {
        let _g = serial();
        let pool = SpinPool::new(2, Duration::from_micros(50)).expect("threads");
        let held = pool.busy.lock().unwrap();
        let mut out = vec![-1f32; 64];
        assert!(!run_chunks(&pool, &mut out, 8, &fill));
        assert!(out.iter().all(|v| *v == -1.0), "nothing may have run");
        drop(held);
        assert!(run_chunks(&pool, &mut out, 8, &fill));
        assert!(same(&out, &sequential(64, 8)));
    }

    #[test]
    fn a_panic_in_a_chunk_is_reported_and_the_pool_survives() {
        let _g = serial();
        let pool = SpinPool::new(2, Duration::from_micros(50)).expect("threads");
        let mut out = vec![0f32; 64];
        let boom = |ci: usize, s: &mut [f32]| {
            if ci == 3 {
                panic!("planned panic of the test");
            }
            fill(ci, s);
        };
        let r = catch_unwind(AssertUnwindSafe(|| run_chunks(&pool, &mut out, 8, &boom)));
        assert!(r.is_err(), "the panic must reach the caller");
        let mut ok = vec![0f32; 64];
        assert!(run_chunks(&pool, &mut ok, 8, &fill), "the pool still works");
        assert!(same(&ok, &sequential(64, 8)));
    }

    #[test]
    fn the_global_helper_is_off_without_the_switch() {
        let _g = serial();
        let mut out = vec![0f32; 64];
        assert!(!spin_chunks_mut(&mut out, 16, &fill), "switch off: the caller uses its own loop");
        assert!(out.iter().all(|v| *v == 0.0));
        assert!(!with_switches(Switches::OFF, || spin_chunks_mut(&mut out, 0, &fill)));
    }

    #[test]
    fn prefetch_is_harmless_anywhere() {
        let v = vec![1u8; 4096];
        prefetch_block(v.as_ptr(), v.len());
        prefetch_block(v.as_ptr().wrapping_add(v.len()), 1216); // past the end: a hint never faults
        prefetch_read(std::ptr::null());
        assert_eq!(v[0], 1);
    }

    /// Teeth: each planted defect makes the matching check fail.
    #[test]
    fn a37_arm_plants_are_caught() {
        let _g = serial();
        // 1: the candidates on by default
        {
            let _p = Planted::new(1);
            assert_ne!(from_values(None, None, None, None, None), Switches::OFF, "plant 1 was not caught");
        }
        // 5: a row count that is not a multiple of 8 is accepted; 6: a prefetch distance of 99
        {
            let _p = Planted::new(5);
            assert_eq!(parse_rows(Some("12")), 12, "plant 5 is live");
        }
        assert_eq!(parse_rows(Some("12")), 16);
        {
            let _p = Planted::new(6);
            assert_eq!(parse_prefetch(Some("99")), 99, "plant 6 is live");
        }
        assert_eq!(parse_prefetch(Some("99")), 0);
        // 2: the chunk index is off by one
        {
            let pool = SpinPool::new(3, Duration::from_micros(100)).unwrap();
            let _p = Planted::new(2);
            let mut got = vec![0f32; 256];
            assert!(run_chunks(&pool, &mut got, 8, &fill));
            assert!(!same(&got, &sequential(256, 8)), "plant 2 was not caught");
        }
        // 3: the busy guard is ignored: a held pool no longer declines
        {
            let pool = SpinPool::new(2, Duration::from_micros(50)).unwrap();
            let held = pool.busy.lock().unwrap();
            let mut out = vec![-1f32; 64];
            assert!(!run_chunks(&pool, &mut out, 8, &fill), "unplanted: declines");
            let _p = Planted::new(3);
            assert!(run_chunks(&pool, &mut out, 8, &fill), "plant 3 is live: the held pool ran");
            drop(held);
        }
    }
}
