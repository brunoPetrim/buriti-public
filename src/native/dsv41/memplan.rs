//! Memory plan of a DeepSeek-V4.1 file (A34, ROADMAP item 51): refuse BEFORE touching the weights when the free memory cannot hold them.
//!
//! Why: the loader maps the file and does not repack it (`wire.rs`), so it never fails on size; a 233 GB file on a 16 GB computer would start,
//! read pages from the disk for every token and freeze the machine (the development laptop froze with a 7.5 GB mapped file, D274).
//!
//! What is counted:
//! - `hot` = file size minus the Engram lookup table (`per_layer_token_embd.weight`). The table is read at a handful of rows per token and per
//!   Engram layer, so it may stay on the disk; everything else (attention, shared expert, routed experts) is walked by every token and has to be
//!   resident.
//! - the margin is 5 GiB (the project rule "free RAM >= file + 5 GB"), but never more than a quarter of `hot`, so that the small synthetic files of
//!   the tests do not depend on how much memory the test machine has free.
//! - the memory that counts is `available_memory` (free plus reclaimable cache). Swap is NOT counted: the mapped pages of the weights are backed by
//!   the file itself, so the system never writes them to swap; they are dropped and read again from the disk, which is the thrashing this check
//!   prevents.
//!
//! The refusal is a coded error (`err_ds41_memory`, arguments: needed GB, free GB, file GB) and is NOT in `fallback::UNSUPPORTED_CODES`: llama.cpp
//! would not help (it needs the same memory), so the engine must not fall back silently. `BURITI_ALLOW_BIG_MODEL=1` (environment only, never the
//! web; diagnostics, or a machine whose memory cannot be read correctly) skips the check. When the free memory cannot be read (0) nothing is refused.
//!
//! NOT covered: a real file; the Engram table is assumed to be touched sparsely (by reading `engram.rs` of the official code, not measured); the
//! margin is a rule of the project, not a measurement for this model.

use crate::native::gguf::Gguf;

const GIB: u64 = 1 << 30;

/// Planted bugs for the tests (`BURITI_PLANT_A34_DS41MEM=<n>`). Compiled to `false` outside tests.
/// 1: the Engram table is counted as needed; 2: no margin; 3: the Engram table is subtracted twice.
#[cfg(test)]
fn plant(n: u8) -> bool {
    std::env::var("BURITI_PLANT_A34_DS41MEM").map(|v| v == n.to_string()).unwrap_or(false)
}
#[cfg(not(test))]
fn plant(_: u8) -> bool {
    false
}

/// Bytes of the Engram table in the file (0 when there is none).
pub(crate) fn table_bytes(g: &Gguf) -> u64 {
    let Some(info) = g.tensors.get("per_layer_token_embd.weight") else { return 0 };
    let Some(dtype) = Gguf::dtype_of(info) else { return 0 };
    let (be, bb) = dtype.block();
    let cols = info.dims.first().copied().unwrap_or(0);
    let rows: usize = info.dims.iter().skip(1).fold(1usize, |n, &d| n.saturating_mul(d));
    ((cols / be.max(1)) as u64).saturating_mul(bb as u64).saturating_mul(rows as u64)
}

/// The numbers behind a verdict (bytes).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Need {
    pub hot: u64,
    pub margin: u64,
}

impl Need {
    pub fn total(&self) -> u64 {
        self.hot.saturating_add(self.margin)
    }
}

/// What has to be resident for a file of `file` bytes whose Engram table has `table` bytes.
pub(crate) fn need(file: u64, table: u64) -> Need {
    let table = if plant(1) { 0 } else if plant(3) { table.saturating_mul(2) } else { table };
    let hot = file.saturating_sub(table);
    let margin = if plant(2) { 0 } else { (5 * GIB).min(hot / 4) };
    Need { hot, margin }
}

fn gb(b: u64) -> String {
    format!("{:.1}", b as f64 / 1e9)
}

/// `Ok` when `available` bytes of free memory can hold the plan; `available == 0` means "could not be read" and is never refused.
pub(crate) fn check(file: u64, table: u64, available: u64) -> Result<(), String> {
    if available == 0 {
        return Ok(());
    }
    let n = need(file, table);
    if n.total() <= available {
        return Ok(());
    }
    let (need_s, have_s, file_s) = (gb(n.total()), gb(available), gb(file));
    let en = format!(
        "DeepSeek V4.1 needs about {need_s} GB of free memory for the weights that every token reads (the file is {file_s} GB; the lookup table stays on the disk) and this computer has {have_s} GB free. Running it anyway would read the disk for every token and can freeze the computer. Use a computer with more memory."
    );
    Err(crate::errcode::coded("err_ds41_memory", &[&need_s, &have_s, &file_s], en))
}

fn available_ram() -> u64 {
    let mut sys = sysinfo::System::new();
    sys.refresh_memory();
    crate::memavail::available_bytes(&sys)
}

/// The check of a file about to be bound: the real free memory, unless `BURITI_ALLOW_BIG_MODEL=1`.
pub(crate) fn check_file(g: &Gguf) -> Result<(), String> {
    if std::env::var_os("BURITI_ALLOW_BIG_MODEL").is_some_and(|v| v == "1") {
        return Ok(());
    }
    check(g.mmap.len() as u64, table_bytes(g), available_ram())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::native::gguf::{Dtype, GgufBuilder};

    const GB: u64 = 1_000_000_000;

    #[test]
    fn the_numbers_of_the_real_file() {
        // 233 GB with a 110.6 GB table: 122.4 GB hot, a 5 GiB margin
        let n = need(232_979_612_925, 110_595_290_592);
        assert_eq!(n.hot, 122_384_322_333);
        assert_eq!(n.margin, 5 * GIB);
        // a small file: the margin is a quarter of it
        let s = need(4000, 0);
        assert_eq!((s.hot, s.margin), (4000, 1000));
    }

    #[test]
    fn refuses_what_cannot_be_held_and_says_what_is_needed() {
        let (file, table) = (232_979_612_925u64, 110_595_290_592u64);
        // a 16 GB laptop
        let e = check(file, table, 12 * GB).unwrap_err();
        let (code, args, en) = crate::errcode::parse(&e).expect("a coded error");
        assert_eq!(code, "err_ds41_memory");
        assert_eq!(args, vec!["127.8".to_string(), "12.0".to_string(), "233.0".to_string()]);
        assert!(en.contains("127.8 GB") && en.contains("12.0 GB free") && en.contains("freeze"), "{en}");
        assert!(!crate::fallback::UNSUPPORTED_CODES.contains(&"err_ds41_memory"), "it must not fall back to llama.cpp silently");
        // a 128 GB machine with 100 GB free: refused; with 140 GB free: accepted; exactly the need: accepted, one byte less: refused
        assert!(check(file, table, 100 * GB).is_err());
        assert!(check(file, table, 140 * GB).is_ok());
        let total = need(file, table).total();
        assert!(check(file, table, total).is_ok());
        assert!(check(file, table, total - 1).is_err());
        // the table is not counted: the same file without a table would need all 233 GB
        assert!(check(file, 0, 140 * GB).is_err());
        // unknown free memory is never a refusal
        assert!(check(file, table, 0).is_ok());
    }

    #[test]
    fn the_table_size_comes_from_the_tensor() {
        let mut b = GgufBuilder::with_capacity(0);
        b.add_tensor("per_layer_token_embd.weight", &[4, 10], Dtype::F32, &vec![0u8; 4 * 10 * 4]).unwrap();
        b.add_tensor("token_embd.weight", &[4, 3], Dtype::F32, &vec![0u8; 4 * 3 * 4]).unwrap();
        let g = b.finish();
        assert_eq!(table_bytes(&g), 160);
        // no table: 0
        let mut b = GgufBuilder::with_capacity(0);
        b.add_tensor("token_embd.weight", &[4, 3], Dtype::F32, &vec![0u8; 48]).unwrap();
        assert_eq!(table_bytes(&b.finish()), 0);
    }

    #[test]
    fn a_small_file_loads_whatever_the_machine_has_free() {
        // the margin follows the size, so a synthetic file only needs about 1.25 times its own size
        let mut b = GgufBuilder::with_capacity(0);
        b.add_tensor("token_embd.weight", &[4, 3], Dtype::F32, &vec![0u8; 48]).unwrap();
        let g = b.finish();
        assert!(check(g.mmap.len() as u64, 0, g.mmap.len() as u64 * 2).is_ok());
        assert!(check_file(&g).is_ok());
    }
}
