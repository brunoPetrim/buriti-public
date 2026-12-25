//! Cache blocking of the batched matrix multiplication (`matmat_mm`, roadmap P23, round a55). WRITTEN, NOT MEASURED.
//!
//! The old path gives every task about 8 KB of weights (`BURITI_MM_BYTES`, D45) and lets the task walk ALL the activations of the call.
//! For a big layer (a row of 4608 bytes is a single row per task, and the activation block of a token is about 10 KB for 8192 columns)
//! the activations are re-read from the L2 or L3 cache once per tiny task, and for a block of tokens that does not fit the L2 they come from
//! the L3 each time. This module only decides the SHAPE of the tiles; the order of the sums of every single output is NOT touched (each
//! output is one `dot` of one weight row with one activation, computed by the same kernel), so the result is bit for bit the old one:
//!   * `rows_per_task` / `groups_per_task`: the weights of a task grow to a fraction of the L2 (about a quarter), so one pass over the
//!     activations of a token group serves more rows;
//!   * `tok_block`: the tokens are walked in blocks whose activations fit half of the L2, with the weight tile of the task read once per
//!     block (the tile stays in the L2 between blocks).
//! It is used only for big weights (>= 2 MiB), 8 or more tokens, x86-64, and `BURITI_NO_MM_BLOCK=1` (environment only) restores the old
//! shapes. A tile is never smaller than the old one and a layer keeps at least 4 tasks per thread.
//! What this does NOT do: it does not split the columns (K) of a row, which would be the real L1 blocking for 8192 columns; that needs
//! kernels that carry the accumulators across the pieces (the same order of sums is possible but it is a new kernel family).

use std::sync::OnceLock;

/// The shape of the tiles of one `matmat_mm` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Tiling {
    /// rows of weights per task (plain layout)
    pub rows_per_task: usize,
    /// groups of 8 rows per task (repacked layout)
    pub groups_per_task: usize,
    /// tokens per block, 0 = all the tokens in one block
    pub tok_block: usize,
}

/// What the planner needs to know about one call.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Params {
    pub rows_out: usize,
    pub row_bytes: usize,
    /// bytes of one quantized activation (the int8 values and the scales and sums next to them)
    pub act_bytes: usize,
    pub n: usize,
    pub threads: usize,
    /// the tokens of a block are a multiple of this (8, or the width of the wide IQ pass)
    pub tok_unit: usize,
}

/// Weights below this size are not worth another shape (they sit in the cache already).
pub(crate) const MIN_WEIGHT_BYTES: usize = 2 << 20;
const DEFAULT_L2: usize = 256 << 10;

/// The shapes of the old path (D45): about `mm_bytes` of weights per task, `mm_rows` rows at most, all the tokens at once.
pub(crate) fn old_tiling(mm_bytes: usize, mm_rows: usize, row_bytes: usize) -> Tiling {
    let rb = row_bytes.max(1);
    Tiling { rows_per_task: (mm_bytes / rb).clamp(1, mm_rows.max(1)), groups_per_task: (mm_bytes / (8 * rb)).max(1), tok_block: 0 }
}

/// The new shapes for a given L2 size (pure: tested without a processor). Returns `old` for small weights or few tokens.
pub(crate) fn plan(old: Tiling, p: &Params, l2: usize) -> Tiling {
    if p.rows_out * p.row_bytes < MIN_WEIGHT_BYTES || p.n < 8 {
        return old;
    }
    let l2 = l2.clamp(64 << 10, 8 << 20);
    let w_budget = (l2 / 4).clamp(32 << 10, 512 << 10);
    let rb = p.row_bytes.max(1);
    let mut rows = (w_budget / rb).clamp(1, 64).max(old.rows_per_task);
    let mut gpt = (w_budget / (8 * rb)).max(1).max(old.groups_per_task);
    if plant() == 4 {
        rows = 1; // planted: a tile smaller than the old one
    }
    // keep the threads busy: at least 4 tasks per thread, but never below the old tile
    let min_tasks = 4 * p.threads.max(1);
    while rows > old.rows_per_task && p.rows_out.div_ceil(rows) < min_tasks {
        rows = (rows / 2).max(old.rows_per_task);
    }
    let ngroups = p.rows_out / 8;
    while gpt > old.groups_per_task && ngroups.div_ceil(gpt) < min_tasks {
        gpt = (gpt / 2).max(old.groups_per_task);
    }
    // tokens: the activations of a block fit half of the L2; a multiple of the unit (so the wide and 8-token passes keep their size)
    let unit = p.tok_unit.max(1);
    let mut per_block = (l2 / 2) / p.act_bytes.max(1);
    if plant() == 5 {
        per_block *= 4; // planted: a block that does not fit the budget
    }
    let tb = (per_block / unit * unit).max(unit);
    let tok_block = if tb >= p.n { 0 } else { tb };
    Tiling { rows_per_task: rows, groups_per_task: gpt, tok_block }
}

/// `BURITI_NO_MM_BLOCK=1` (environment only) restores the old shapes; the new ones exist on x86-64 only (the NEON kernels are not covered).
pub(crate) fn enabled() -> bool {
    static V: OnceLock<bool> = OnceLock::new();
    *V.get_or_init(|| cfg!(target_arch = "x86_64") && !std::env::var("BURITI_NO_MM_BLOCK").map_or(false, |v| !v.is_empty() && v != "0"))
}

/// The tiles of a call: the old ones when the blocking is off or does not apply.
pub(crate) fn choose(old: Tiling, p: &Params) -> Tiling {
    if !enabled() {
        return old;
    }
    plan(old, p, l2_bytes())
}

/// Size of the L2 cache of the core that asks (bytes). `BURITI_MM_L2_KB` (environment only) overrides it; unknown = 256 KB.
pub(crate) fn l2_bytes() -> usize {
    static V: OnceLock<usize> = OnceLock::new();
    *V.get_or_init(|| {
        if let Some(kb) = std::env::var("BURITI_MM_L2_KB").ok().and_then(|s| s.parse::<usize>().ok()).filter(|&k| k >= 64) {
            return kb << 10;
        }
        detect_l2().filter(|&b| b >= 64 << 10).unwrap_or(DEFAULT_L2)
    })
}

/// The L2 size from CPUID (the deterministic cache parameters: leaf 4 on Intel, 0x8000001D on AMD). std only, no crate.
#[cfg(target_arch = "x86_64")]
#[allow(unused_unsafe)] // the CPUID intrinsics are safe functions in the newest compilers
fn detect_l2() -> Option<usize> {
    use std::arch::x86_64::{__cpuid, __cpuid_count};
    // SAFETY: CPUID exists on every x86-64 processor; the leaves asked for are checked against the maximum the processor reports.
    unsafe {
        let max_basic = __cpuid(0).eax;
        let max_ext = __cpuid(0x8000_0000).eax;
        let leaves: [(u32, bool); 2] = [(4, max_basic >= 4), (0x8000_001D, max_ext >= 0x8000_001D)];
        for (leaf, ok) in leaves {
            if !ok {
                continue;
            }
            for sub in 0..16u32 {
                let r = __cpuid_count(leaf, sub);
                let (kind, level) = (r.eax & 0x1F, (r.eax >> 5) & 0x7);
                if kind == 0 {
                    break;
                }
                // data (1) or unified (3) cache of level 2
                if level == 2 && (kind == 1 || kind == 3) {
                    let ways = ((r.ebx >> 22) & 0x3FF) as usize + 1;
                    let parts = ((r.ebx >> 12) & 0x3FF) as usize + 1;
                    let line = (r.ebx & 0xFFF) as usize + 1;
                    let sets = r.ecx as usize + 1;
                    return Some(ways * parts * line * sets);
                }
            }
        }
        None
    }
}

#[cfg(not(target_arch = "x86_64"))]
fn detect_l2() -> Option<usize> {
    None
}

/// Planted bugs of round a55 (`BURITI_PLANT_A55_MMB=<n>`, read once per process, test builds only). Ids: 1 the last tile of rows loses a
/// row; 2 the last token block loses a token; 3 the last task of groups loses a group; 4 a tile smaller than the old one; 5 a token block
/// above the cache budget; 6 two tokens of a block swapped (repacked path).
#[cfg(test)]
pub(crate) fn plant() -> u32 {
    static V: OnceLock<u32> = OnceLock::new();
    *V.get_or_init(|| std::env::var("BURITI_PLANT_A55_MMB").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

#[cfg(not(test))]
#[inline(always)]
pub(crate) fn plant() -> u32 {
    0
}
