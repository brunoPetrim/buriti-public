//! Tests of `blas.rs`. They run on every system: where there is no Accelerate the product is the plain Rust one, so the blocks, the offsets, the
//! thresholds and the engine path are covered here, and the library call itself by the same tests on a Mac.
//! Plants: `BURITI_PLANT_A65_BLAS=1..6` (filter `a65_blas`).

use super::*;
use crate::native::gguf::GgufBuilder;
use crate::native::model::{load_tensor, matmat_mm};
use crate::native::quant::dot_row;

fn values(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|i| (((i + seed) * 7919 + 13) % 2003) as f32 / 1001.5 - 1.0).collect()
}

/// Weight bytes below 0x40, so every scale made of them is finite and small.
fn weight_bytes(n: usize) -> Vec<u8> {
    let mut x = 0xA65_1234_5678_9ABCu64;
    (0..n)
        .map(|_| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x & 0x3F) as u8
        })
        .collect()
}

fn close(a: &[f32], b: &[f32], what: &str) {
    assert_eq!(a.len(), b.len());
    let top = b.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
    for (i, (p, q)) in a.iter().zip(b).enumerate() {
        assert!((p - q).abs() <= 2e-5 * top, "{what}: value {i} is {p}, expected {q} (largest {top})");
    }
}

#[test]
fn a65_blas_library_equals_the_plain_product() {
    let e = self_test_error();
    assert!(e < 1e-4, "relative error {e}");
}

#[test]
fn a65_blas_every_block_size_gives_the_float_product() {
    let (rows, cols, n) = (70usize, 256usize, 33usize);
    for dt in [Dtype::F32, Dtype::F16, Dtype::Q4K, Dtype::Q8_0, Dtype::Q5_0, Dtype::IQ4NL] {
        let (be, bb) = dt.block();
        let rb = cols / be * bb;
        let data: Vec<u8> = if dt == Dtype::F32 { values(rows * cols, 5).iter().flat_map(|v| v.to_le_bytes()).collect() } else { weight_bytes(rows * rb) };
        let row = |r: usize| &data[r * rb..(r + 1) * rb];
        let xs = values(n * cols, 77);
        let want: Vec<f32> = (0..n * rows).map(|k| dot_row(dt, row(k % rows), &xs[k / rows * cols..][..cols])).collect();
        for block in [1usize, 7, 32, 69, 70, 200] {
            let mut out = vec![f32::NAN; n * rows];
            matmat_blocks(dt, &row, rows, cols, &xs, &mut out, block);
            assert!(out.iter().all(|v| v.is_finite()), "{dt:?} block {block}: an output was left unwritten");
            close(&out, &want, &format!("{dt:?} block {block}"));
        }
    }
}

/// The path the engine takes: near the int8 result (the activations are not rounded here, so never equal), and the stored rows are read also when the
/// tensor was repacked.
#[test]
fn a65_blas_through_the_engine_is_near_the_int8_kernels() {
    let (rows, cols, n) = (64usize, 512usize, 40usize);
    for dt in [Dtype::Q4K, Dtype::Q8_0] {
        let (be, bb) = dt.block();
        let mut b = GgufBuilder::with_capacity(0);
        b.add_tensor("w", &[cols, rows], dt, &weight_bytes(rows * cols / be * bb)).unwrap();
        let g = b.finish();
        let mm = &g.mmap[..];
        let xs = values(n * cols, 3);
        for repack in [false, true] {
            let mut t = load_tensor(&g, "w").unwrap();
            if repack {
                t.try_repack(mm);
            }
            let (mut int8, mut lib) = (vec![0f32; n * rows], vec![0f32; n * rows]);
            matmat_mm(mm, &t, &xs, n, rows, &mut int8);
            with_on(|| matmat_mm(mm, &t, &xs, n, rows, &mut lib));
            let top = int8.iter().fold(1e-9f32, |m, v| m.max(v.abs()));
            let worst = int8.iter().zip(&lib).fold(0f32, |m, (a, b)| m.max((a - b).abs()));
            assert!(worst > 0.0, "{dt:?}: the library path did not run");
            assert!(worst < 0.03 * top, "{dt:?} repack {repack}: {worst} away of {top}");
        }
    }
}

#[test]
fn a65_blas_small_batches_and_the_default_stay_on_the_engine() {
    assert!(!asked(None) && !asked(Some("")) && !asked(Some("0")) && !asked(Some("no")));
    assert!(asked(Some("1")) && asked(Some(" On ")));
    with_on(|| {
        assert!(use_for(64, 512, MIN_TOKENS));
        for (r, c, n) in [(64, 512, 1), (64, 512, MIN_TOKENS - 1), (31, 512, 64), (64, 31, 64)] {
            assert!(!use_for(r, c, n), "{r} x {c}, {n} tokens");
        }
        assert_eq!(default_batch(), BATCH);
    });
    if !on() {
        assert!(!use_for(64, 512, 256));
        assert_eq!(default_batch(), BATCH_INT8);
    }
}

/// Several products at once from the same pool: the scratch buffer of a thread is never shared by two of them.
#[test]
fn a65_blas_products_inside_the_pool_do_not_mix() {
    let (rows, cols, n) = (96usize, 256usize, 32usize);
    (0..24usize).into_par_iter().for_each(|k| {
        let data: Vec<u8> = values(rows * cols, k * 1000).iter().flat_map(|v| v.to_le_bytes()).collect();
        let row = |r: usize| &data[r * cols * 4..(r + 1) * cols * 4];
        let xs = values(n * cols, k);
        let want: Vec<f32> = (0..n * rows).map(|i| dot_row(Dtype::F32, row(i % rows), &xs[i / rows * cols..][..cols])).collect();
        let mut out = vec![0f32; n * rows];
        matmat_blocks(Dtype::F32, &row, rows, cols, &xs, &mut out, 40);
        close(&out, &want, &format!("product {k}"));
    });
}
