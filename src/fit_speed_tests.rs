//! Tests of `fit_speed.rs` (A44): the disk-bound speed estimate of a model that does not fit in memory and the short disk measurement.
//! `BURITI_PLANT_A44_SPEED=<n>` plants a defect in the real code (see `fit_speed::plant`); the tests that must fail with each are named here:
//! 1 dense counted as MoE: `a44_speed_dense_reads_everything`; 2 offsets repeat: `a44_speed_offsets_are_spread_and_aligned`, `a44_speed_measure_big_file`;
//! 3 result in MB: `a44_speed_measure_big_file`; 4 time bound ignored: `a44_speed_budget_is_honoured`; 5 `maybe_cached` never set: `a44_speed_cached_threshold`;
//! 6 resident bytes not subtracted: `a44_speed_moe_reads_the_active_share`; 7 a block past the end: `a44_speed_offsets_are_spread_and_aligned`;
//! 8 NaN accepted: `a44_speed_no_usable_disk_speed_gives_none`. Every test name starts with `a44_speed_`.

use std::path::PathBuf;
use std::time::{Duration, Instant};

use crate::fit_speed::*;

const MIB: u64 = 1 << 20;

fn close(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-9 * b.abs().max(1.0)
}

/// A file of `len` bytes in the temp folder, removed by `Drop`.
struct Tmp(PathBuf);
impl Tmp {
    fn new(tag: &str, len: u64) -> Tmp {
        static N: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
        let p = std::env::temp_dir().join(format!("buriti-a44-speed-{}-{}-{tag}.bin", std::process::id(), N.fetch_add(1, std::sync::atomic::Ordering::SeqCst)));
        let chunk: Vec<u8> = (0..65536u32).map(|i| (i % 251) as u8).collect();
        let mut data = Vec::with_capacity(len as usize);
        while (data.len() as u64) < len {
            let take = (len as usize - data.len()).min(chunk.len());
            data.extend_from_slice(&chunk[..take]);
        }
        std::fs::write(&p, &data).unwrap();
        Tmp(p)
    }
}
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

#[test]
fn a44_speed_dense_reads_everything() {
    // a dense model: every byte is read for every token; 10 GB at 1 GB/s is 0.1 token per second
    let e = estimate(10_000_000_000, 1.0, 0, 1.0e9).unwrap();
    assert!(close(e.bytes_per_token, 1.0e10), "bytes per token {}", e.bytes_per_token);
    assert!(close(e.tps_upper, 0.1), "tps {}", e.tps_upper);
    assert!(!e.maybe_cached);
    // a faster disk gives proportionally more
    assert!(close(estimate(10_000_000_000, 1.0, 0, 2.0e9).unwrap().tps_upper, 0.2));
}

#[test]
fn a44_speed_moe_reads_the_active_share() {
    // 10 GB file of which 2 GB (attention, embeddings) stay resident; a quarter of the 8 GB of experts is read: 2 GB per token
    let e = estimate(10_000_000_000, 0.25, 2_000_000_000, 1.0e9).unwrap();
    assert!(close(e.bytes_per_token, 2.0e9), "bytes per token {}", e.bytes_per_token);
    assert!(close(e.tps_upper, 0.5), "tps {}", e.tps_upper);
    // resident larger than the file cannot make the model free to read: nothing to read per token = no estimate
    assert!(estimate(1000, 0.25, 5000, 1.0e9).is_none());
    // a share above one counts as one
    assert!(close(estimate(1000, 3.0, 0, 1000.0).unwrap().tps_upper, 1.0));
}

#[test]
fn a44_speed_no_usable_disk_speed_gives_none() {
    for bad in [0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        assert!(estimate(10_000_000_000, 1.0, 0, bad).is_none(), "disk speed {bad} must give None");
    }
    assert!(estimate(10_000_000_000, 0.0, 0, 1.0e9).is_none(), "no active share");
    assert!(estimate(10_000_000_000, f64::NAN, 0, 1.0e9).is_none());
    assert!(estimate(0, 1.0, 0, 1.0e9).is_none(), "an empty file reads nothing");
}

#[test]
fn a44_speed_cached_threshold() {
    assert!(!estimate(1_000_000_000, 1.0, 0, 3.0e9).unwrap().maybe_cached, "exactly 3 GB/s is not above the threshold");
    assert!(estimate(1_000_000_000, 1.0, 0, 3.0e9 + 1e6).unwrap().maybe_cached);
    assert!(!estimate(1_000_000_000, 1.0, 0, 5.0e8).unwrap().maybe_cached);
    assert!(estimate(1_000_000_000, 1.0, 0, 2.0e10).unwrap().maybe_cached);
}

#[test]
fn a44_speed_offsets_are_spread_and_aligned() {
    for len in [40 * MIB, 16 * MIB, 16 * MIB + 12345, 5 * MIB + MIB / 2, 2 * MIB, 1000 * MIB] {
        let offs = block_offsets(len);
        let want = (len / MIB).clamp(1, 16) as usize;
        assert_eq!(offs.len(), want, "len {len}");
        let mut sorted = offs.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), offs.len(), "an offset repeats for len {len}: {offs:?}");
        for &o in &offs {
            assert_eq!(o % ALIGN, 0, "offset {o} is not aligned (len {len})");
            assert!(o + BLOCK <= len, "the block at {o} runs past the end of a file of {len} bytes");
        }
        // spread: the blocks do not overlap
        for w in sorted.windows(2) {
            assert!(w[1] - w[0] >= BLOCK, "blocks overlap: {w:?}");
        }
    }
    // smaller than one block: one read from 0
    assert_eq!(block_offsets(100), vec![0]);
    assert_eq!(block_offsets(MIB - 1), vec![0]);
}

#[test]
fn a44_speed_measure_big_file() {
    let f = Tmp::new("big", 40 * MIB);
    let t0 = Instant::now();
    let m = measure_with(&f.0, BUDGET).expect("a 40 MiB file can be measured");
    let wall = t0.elapsed();
    assert!(wall < Duration::from_secs(3), "the measurement took {wall:?}");
    assert!(m.bytes_per_s > 0.0 && m.bytes_per_s.is_finite());
    assert_eq!(m.blocks, 16);
    assert_eq!(m.bytes_read, 16 * MIB, "16 blocks of 1 MiB");
    assert!(m.bytes_read <= 40 * MIB, "never more than the file");
    let mut offs = m.offsets.clone();
    offs.sort_unstable();
    offs.dedup();
    assert_eq!(offs.len(), 16, "never the same offset twice: {:?}", m.offsets);
    assert!(m.offsets.iter().all(|&o| o % ALIGN == 0 && o + BLOCK <= 40 * MIB));
    // the figure is bytes per second: the bytes read over a time that cannot be longer than the wall time of the call
    let floor = m.bytes_read as f64 / wall.as_secs_f64().max(1e-6);
    assert!(m.bytes_per_s >= floor * 0.99, "{} bytes/s is below what the wall time proves ({floor})", m.bytes_per_s);
}

#[test]
fn a44_speed_budget_is_honoured() {
    let f = Tmp::new("budget", 40 * MIB);
    // no time at all: the first block is read (a figure needs one) and the loop stops
    let m = measure_with(&f.0, Duration::ZERO).unwrap();
    assert_eq!(m.blocks, 1, "a spent budget stops the measurement after one block");
    assert_eq!(m.bytes_read, MIB);
}

#[test]
fn a44_speed_small_and_missing_files() {
    let small = Tmp::new("small", 100 * 1024);
    let m = measure_with(&small.0, BUDGET).unwrap();
    assert_eq!((m.blocks, m.bytes_read, m.offsets.clone()), (1, 100 * 1024, vec![0]), "a file smaller than a block: what exists is read");
    let mid = Tmp::new("mid", 5 * MIB + MIB / 2);
    let m = measure_with(&mid.0, BUDGET).unwrap();
    assert_eq!(m.blocks, 5);
    assert_eq!(m.bytes_read, 5 * MIB);
    let empty = Tmp::new("empty", 0);
    assert!(measure_with(&empty.0, BUDGET).is_none(), "an empty file has nothing to read");
    let gone = std::env::temp_dir().join("buriti-a44-speed-does-not-exist.bin");
    assert!(measure_with(&gone, BUDGET).is_none());
    assert!(measure_disk_bytes_per_s(&gone).is_none());
}

#[test]
fn a44_speed_measurement_is_cached_per_path() {
    let a = Tmp::new("cache-a", 20 * MIB);
    let b = Tmp::new("cache-b", 3 * MIB);
    let first = measure_disk_bytes_per_s(&a.0).unwrap();
    let other = measure(&b.0).unwrap();
    assert_eq!(other.blocks, 3, "another path has its own measurement");
    // the second call answers from the map: the very same number, even when the file is gone
    std::fs::remove_file(&a.0).unwrap();
    assert_eq!(measure_disk_bytes_per_s(&a.0), Some(first));
    assert_eq!(measure(&b.0).unwrap(), other);
}
