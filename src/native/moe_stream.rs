//! Streaming helpers for the routed experts of a MoE (ROADMAP item 49, `docs/studies-2026-12-17/MOE-STREAMING.md`). Three parts, each OFF by
//! default and switched only by an environment variable (diagnostic, never from the web), read once per loaded model:
//!  * `BURITI_MOE_PREFETCH=1`: before the chosen experts of a layer are multiplied, tell the OS to read their pages
//!    (`PrefetchVirtualMemory` on Windows, `madvise(MADV_WILLNEED)` on Linux, Android and macOS, nothing elsewhere). A hint only.
//!  * `BURITI_MOE_CACHE_MB=<n>`: a bounded LRU of the experts in use. An expert that leaves it has its pages removed from the
//!    working set of the process (the OS page cache may keep them). The budget can be exceeded by one expert.
//!  * `BURITI_MOE_LAZY_REPACK=1`: experts that were not repacked at load (file bigger than half the RAM, D90) are repacked on first
//!    use and kept in that LRU (1024 MB when `BURITI_MOE_CACHE_MB` is not set). Whether an expert is repacked depends only on its
//!    format and shape, never on the state of the cache, so the numbers are those of the eagerly repacked experts.
//!
//! Prefetch and cache never change a bit of the output. Lazy repack changes which kernel runs (as eager repack does): on x86 the
//! float summation order differs from the file layout, so compare it with a repacked run, not with a mapped one.
//! Nothing here has been measured on a model larger than RAM; no speed claim. CPU path only (the GPU uploads the whole stack).

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::Mutex;

use super::{Expert, Model};

const MB: u64 = 1 << 20;
const DEFAULT_LAZY_MB: u64 = 1024;

#[cfg(test)]
fn plant() -> u32 {
    std::env::var("BURITI_PLANT_A27_MOESTREAM").ok().and_then(|v| v.parse().ok()).unwrap_or(0)
}
#[cfg(not(test))]
fn plant() -> u32 {
    0
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Cfg {
    pub prefetch: bool,
    /// byte budget of the expert cache; `None` = no cache
    pub cache_bytes: Option<u64>,
    pub lazy: bool,
}

impl Cfg {
    /// `get` = the environment lookup; `repack_allowed` = `repack::enabled()` (false with `BURITI_NO_REPACK` or `BURITI_FLOAT_ACT`).
    fn parse(get: impl Fn(&str) -> Option<String>, repack_allowed: bool) -> Cfg {
        let on = |n: &str| get(n).is_some_and(|v| v != "0" && !v.is_empty());
        let lazy = on("BURITI_MOE_LAZY_REPACK") && repack_allowed;
        let mb = get("BURITI_MOE_CACHE_MB").and_then(|v| v.trim().parse::<u64>().ok()).filter(|&n| n > 0);
        let mb = mb.or(if lazy { Some(DEFAULT_LAZY_MB) } else { None });
        Cfg { prefetch: on("BURITI_MOE_PREFETCH"), cache_bytes: mb.map(|n| n.saturating_mul(MB)), lazy }
    }

    fn from_env() -> Cfg {
        Cfg::parse(|n| std::env::var(n).ok(), crate::native::repack::enabled())
    }
}

/// Least-recently-used map with a byte budget. The entry just inserted is never evicted, so the budget can be exceeded by it alone.
pub(crate) struct Lru<V> {
    map: HashMap<usize, (u64, u64, V)>, // key -> (tick of last use, bytes, value)
    order: BTreeMap<u64, usize>,        // tick -> key
    used: u64,
    tick: u64,
}

impl<V> Default for Lru<V> {
    fn default() -> Self {
        Lru { map: HashMap::new(), order: BTreeMap::new(), used: 0, tick: 0 }
    }
}

impl<V> Lru<V> {
    fn contains(&self, key: usize) -> bool {
        self.map.contains_key(&key)
    }

    fn get(&mut self, key: usize) -> Option<&V> {
        let e = self.map.get_mut(&key)?;
        self.tick += 1;
        self.order.remove(&e.0);
        e.0 = self.tick;
        self.order.insert(self.tick, key);
        Some(&e.2)
    }

    /// Inserts `value` and returns what had to leave.
    fn insert(&mut self, key: usize, bytes: u64, value: V, budget: u64) -> Vec<V> {
        if let Some((t, b, _)) = self.map.remove(&key) {
            self.order.remove(&t);
            self.used -= b;
        }
        let mut out = Vec::new();
        // planted 3: the budget is ignored
        while plant() != 3 && self.used + bytes > budget {
            // planted 2: the most recently used leaves instead of the least
            let next = if plant() == 2 { self.order.iter().next_back() } else { self.order.iter().next() };
            let Some((&t, &k)) = next else { break };
            self.order.remove(&t);
            if let Some((_, b, v)) = self.map.remove(&k) {
                self.used -= b;
                out.push(v);
            }
        }
        self.tick += 1;
        self.order.insert(self.tick, key);
        self.map.insert(key, (self.tick, bytes, value));
        self.used += bytes;
        out
    }
}

struct Entry {
    /// the repacked copy (lazy repack); `None` = the expert is used from the file
    copy: Option<Expert>,
    /// `(offset, length)` of the tensors used from the file: their pages leave the working set on eviction
    pages: Vec<(usize, usize)>,
}

#[derive(Default)]
pub(crate) struct Stats {
    pub lookups: AtomicU64,
    pub hits: AtomicU64,
    pub misses: AtomicU64,
    pub evictions: AtomicU64,
    pub repacked: AtomicU64,
    /// lookups of experts already repacked at load (the knobs do nothing for them)
    pub eager: AtomicU64,
    pub hint_calls: AtomicU64,
    pub hint_bytes: AtomicU64,
    pub hint_failed: AtomicU64,
}

/// Per loaded model (it lives in the `Gguf`, so it is dropped with the file it describes).
pub(crate) struct Stream {
    pub cfg: Cfg,
    lru: Mutex<Lru<Entry>>,
    pub stats: Stats,
}

impl Stream {
    pub(crate) fn new(cfg: Cfg) -> Stream {
        Stream { cfg, lru: Mutex::new(Lru::default()), stats: Stats::default() }
    }

    fn lru(&self) -> std::sync::MutexGuard<'_, Lru<Entry>> {
        self.lru.lock().unwrap_or_else(|e| e.into_inner())
    }

    #[cfg(test)]
    pub(crate) fn report(&self) -> String {
        let s = &self.stats;
        let g = |a: &AtomicU64| a.load(Relaxed);
        let used = self.lru().used;
        format!(
            "lookups={} hits={} misses={} evictions={} repacked={} eager={} hint_calls={} hint_mb={:.1} hint_failed={} cache_mb={:.1}",
            g(&s.lookups), g(&s.hits), g(&s.misses), g(&s.evictions), g(&s.repacked), g(&s.eager), g(&s.hint_calls),
            g(&s.hint_bytes) as f64 / 1e6, g(&s.hint_failed), used as f64 / 1e6
        )
    }
}

impl Model {
    fn moe_stream(&self) -> &Stream {
        self.gguf.moe_stream.get_or_init(|| Stream::new(Cfg::from_env()))
    }

    /// The hint for the experts `ids` of one layer, in one request.
    pub(super) fn moe_hint(&self, experts: &[Expert], ids: impl IntoIterator<Item = usize>) {
        let s = self.moe_stream();
        if !s.cfg.prefetch || !self.gguf.mmap.is_map() {
            return;
        }
        let mut ranges = Vec::new();
        {
            let lru = s.lru();
            for e in ids {
                let x = &experts[e];
                if s.cfg.lazy && lru.contains(x.gate.off) {
                    continue; // the repacked copy is in memory: the file is not read
                }
                for t in [&x.gate, &x.up, &x.down] {
                    if t.rep.is_none() {
                        ranges.push((t.off, t.rows * t.row_bytes));
                    }
                }
            }
        }
        if ranges.is_empty() {
            return;
        }
        s.stats.hint_calls.fetch_add(1, Relaxed);
        s.stats.hint_bytes.fetch_add(ranges.iter().map(|r| r.1 as u64).sum(), Relaxed);
        if !os_prefetch(&self.gguf.mmap, &ranges) {
            s.stats.hint_failed.fetch_add(1, Relaxed);
        }
    }

    /// `moe_hint` for a batch: every expert that some token uses.
    pub(super) fn moe_hint_users(&self, experts: &[Expert], users: &[Vec<(usize, f32)>]) {
        self.moe_hint(experts, users.iter().enumerate().filter(|(_, u)| !u.is_empty()).map(|(e, _)| e));
    }

    /// The expert as it must be multiplied now: the loaded one, or its lazily repacked copy.
    pub(super) fn moe_expert<'a>(&self, x: &'a Expert) -> Cow<'a, Expert> {
        let s = self.moe_stream();
        let Some(budget) = s.cfg.cache_bytes else { return Cow::Borrowed(x) };
        s.stats.lookups.fetch_add(1, Relaxed);
        if x.gate.rep.is_some() {
            s.stats.eager.fetch_add(1, Relaxed);
            return Cow::Borrowed(x);
        }
        // planted 4: every expert of one shape shares a cache slot
        let key = if plant() == 4 { x.gate.rows } else { x.gate.off };
        if let Some(e) = s.lru().get(key) {
            s.stats.hits.fetch_add(1, Relaxed);
            return match &e.copy {
                Some(c) => Cow::Owned(c.clone()),
                None => Cow::Borrowed(x),
            };
        }
        s.stats.misses.fetch_add(1, Relaxed);
        let mm = &self.gguf.mmap[..];
        // the repack runs without the lock (it uses the rayon pool); two threads missing together both repack and the second wins
        let (mut bytes, mut pages, mut any) = (0u64, Vec::new(), false);
        let mut copy = x.clone();
        for t in [&mut copy.gate, &mut copy.up, &mut copy.down] {
            let file = t.rows * t.row_bytes;
            // planted 5: lazy repack does nothing
            let freed = if s.cfg.lazy && plant() != 5 { t.try_repack(mm) } else { 0 };
            match &t.rep {
                Some(r) if freed > 0 => {
                    any = true;
                    bytes += r.size_bytes() as u64;
                    s.stats.repacked.fetch_add(1, Relaxed);
                    self.moe_release(t.off, file); // the file bytes are not read while the copy is cached
                }
                _ => {
                    bytes += file as u64;
                    pages.push((t.off, file));
                }
            }
        }
        let entry = Entry { copy: any.then(|| copy.clone()), pages };
        let gone = s.lru().insert(key, bytes, entry, budget);
        for g in gone {
            s.stats.evictions.fetch_add(1, Relaxed);
            for (off, n) in g.pages {
                self.moe_release(off, n);
            }
        }
        if any { Cow::Owned(copy) } else { Cow::Borrowed(x) }
    }

    /// Only for mapped files: in an in-memory GGUF the call would zero the weights on Linux.
    fn moe_release(&self, off: usize, n: usize) {
        if self.gguf.mmap.is_map() {
            crate::native::repack::release_pages_os(&self.gguf.mmap, off, n, false);
        }
    }
}

/// `(address, length)` of the pages that cover `mm[off..off + n]`, for a mapping that starts at `base`. `None` when the range is
/// empty or outside the `len` bytes of the mapping.
pub(crate) fn page_span(base: usize, len: usize, off: usize, n: usize, page: usize) -> Option<(usize, usize)> {
    if n == 0 || page == 0 || off.checked_add(n).is_none_or(|e| e > len) {
        return None;
    }
    let start = ((base + off) / page * page).max(base);
    // planted 1: the start is rounded UP, so the first page of the tensor is missed
    let start = if plant() == 1 { (base + off).div_ceil(page) * page } else { start };
    Some((start, (base + off + n).saturating_sub(start)))
}

#[cfg(windows)]
fn os_prefetch(mm: &[u8], ranges: &[(usize, usize)]) -> bool {
    #[repr(C)]
    #[allow(dead_code)]
    struct Range {
        address: usize,
        bytes: usize,
    }
    extern "system" {
        fn GetCurrentProcess() -> isize;
        fn PrefetchVirtualMemory(process: isize, count: usize, entries: *const Range, flags: u32) -> i32;
    }
    let base = mm.as_ptr() as usize;
    let v: Vec<Range> = ranges.iter().filter_map(|&(o, n)| page_span(base, mm.len(), o, n, 4096)).map(|(address, bytes)| Range { address, bytes }).collect();
    if v.is_empty() {
        return false;
    }
    // SAFETY: every entry lies inside the live mapping `mm`; the call only starts reads and changes no content.
    unsafe { PrefetchVirtualMemory(GetCurrentProcess(), v.len(), v.as_ptr(), 0) != 0 }
}

#[cfg(any(target_os = "linux", target_os = "android", target_os = "macos"))]
fn os_prefetch(mm: &[u8], ranges: &[(usize, usize)]) -> bool {
    extern "C" {
        fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: core::ffi::c_int) -> core::ffi::c_int;
        fn getpagesize() -> core::ffi::c_int;
    }
    const MADV_WILLNEED: core::ffi::c_int = 3; // the same value on Linux, Android and macOS
    // SAFETY: getpagesize has no preconditions.
    let page = (unsafe { getpagesize() }).max(4096) as usize;
    let base = mm.as_ptr() as usize;
    let mut ok = true;
    for (a, n) in ranges.iter().filter_map(|&(o, n)| page_span(base, mm.len(), o, n, page)) {
        // SAFETY: the span starts on a page inside the live mapping and ends inside it; the advice changes no content.
        ok &= unsafe { madvise(a as *mut core::ffi::c_void, n, MADV_WILLNEED) } == 0;
    }
    ok
}

#[cfg(not(any(windows, target_os = "linux", target_os = "android", target_os = "macos")))]
fn os_prefetch(_mm: &[u8], _ranges: &[(usize, usize)]) -> bool {
    false
}

#[cfg(test)]
#[path = "moe_stream_tests.rs"]
mod tests;
