//! Tests of the cache blocking of `matmat_mm` (`mmblock.rs`, roadmap P23, round a55): the planner (pure), and the strict equality of the
//! result for every tile shape (rows per task, groups per task, token blocks) against the old shapes and against the one-activation kernel,
//! for 1, 4 and 8 activations and the remainders, in the plain layout and in the repacked layout (when the processor has AVX2: the repack
//! returns `None` elsewhere and that half is skipped). Synthetic weights only, no model file.
//! Plants (`BURITI_PLANT_A55_MMB=<1..6>`, filter `mmblock`): 1 the last tile of rows loses a row, 2 the last token block loses a token,
//! 3 the last task of groups loses a group (repacked), 4 a tile smaller than the old one, 5 a token block above the cache budget, 6 two
//! tokens of a block swapped (repacked). Every one must make a test of this file fail.

use super::mmblock::{old_tiling, plan, Params, Tiling};
use super::{load_tensor, matmat_mm, matmat_mm_tiled};
use crate::native::gguf::{self, Dtype};
use crate::native::kernels::{dot_row_q, Act};

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn f(&mut self) -> f32 {
        (self.next() % 20001) as f32 / 10000.0 - 1.0
    }
}

/// Random weight bytes below 0x40: every f16 or f32 scale made of such bytes is finite and small, every quant value is in range.
fn weights(rng: &mut Rng, rows: usize, row_bytes: usize) -> Vec<u8> {
    (0..rows * row_bytes).map(|_| (rng.next() & 0x3F) as u8).collect()
}

fn tensor_of(dt: Dtype, rows: usize, cols: usize, rng: &mut Rng) -> (gguf::Gguf, Vec<u8>, usize) {
    let (be, bb) = dt.block();
    assert_eq!(cols % be, 0);
    let rb = cols / be * bb;
    let data = weights(rng, rows, rb);
    let mut b = gguf::GgufBuilder::with_capacity(0);
    b.add_tensor("w", &[cols, rows], dt, &data).unwrap();
    (b.finish(), data, rb)
}

const DTYPES: [Dtype; 5] = [Dtype::Q4K, Dtype::Q4_0, Dtype::Q8_0, Dtype::Q6K, Dtype::IQ4NL];
const TOKS: [usize; 7] = [1, 4, 8, 9, 17, 33, 40];
const BLOCKS: [usize; 7] = [0, 5, 8, 13, 16, 32, 40];

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

// ---- the planner ----

#[test]
fn mmblock_old_tiling_is_the_formula_of_d45() {
    assert_eq!(old_tiling(8192, 16, 4608), Tiling { rows_per_task: 1, groups_per_task: 1, tok_block: 0 });
    assert_eq!(old_tiling(8192, 16, 144), Tiling { rows_per_task: 16, groups_per_task: 7, tok_block: 0 });
    assert_eq!(old_tiling(8192, 16, 1024), Tiling { rows_per_task: 8, groups_per_task: 1, tok_block: 0 });
    assert_eq!(old_tiling(8192, 16, 0).rows_per_task, 16, "a zero row size must not divide by zero");
}

#[test]
fn mmblock_small_weights_or_few_tokens_keep_the_old_tiles() {
    let old = old_tiling(8192, 16, 1024);
    let small = Params { rows_out: 512, row_bytes: 1024, act_bytes: 2000, n: 64, threads: 2, tok_unit: 8 }; // 512 KB of weights
    assert_eq!(plan(old, &small, 256 << 10), old);
    let few = Params { rows_out: 8192, row_bytes: 1024, act_bytes: 2000, n: 4, threads: 2, tok_unit: 8 };
    assert_eq!(plan(old, &few, 256 << 10), old, "decode (1 to 7 tokens) is not blocked");
}

#[test]
fn mmblock_a_big_layer_gets_cache_sized_tiles_never_smaller_than_the_old_ones() {
    for rb in [576usize, 1024, 2304, 4608, 8192] {
        let old = old_tiling(8192, 16, rb);
        let p = Params { rows_out: 8192, row_bytes: rb, act_bytes: 2000, n: 1024, threads: 2, tok_unit: 8 };
        let l2 = 256usize << 10;
        let t = plan(old, &p, l2);
        assert!(t.rows_per_task >= old.rows_per_task, "rb {rb}: rows {} below the old {}", t.rows_per_task, old.rows_per_task);
        assert!(t.groups_per_task >= old.groups_per_task, "rb {rb}: groups below the old ones");
        // the weights of a tile are at most a quarter of the L2 (or the old tile when a single row is already bigger)
        assert!(t.rows_per_task * rb <= (l2 / 4).max(old.rows_per_task * rb), "rb {rb}: a tile of {} rows", t.rows_per_task);
        // the activations of a token block fit half of the L2, and the block is a multiple of 8
        assert!(t.tok_block > 0 && t.tok_block % 8 == 0, "rb {rb}: token block {}", t.tok_block);
        assert!(t.tok_block * p.act_bytes <= l2 / 2, "rb {rb}: the activations of a block ({} tokens) exceed half of the L2", t.tok_block);
        assert!(t.rows_per_task > old.rows_per_task || old.rows_per_task >= 16 || rb >= 4608, "rb {rb}: nothing was tiled");
    }
}

#[test]
fn mmblock_the_token_block_is_a_multiple_of_the_wide_unit_and_whole_when_it_fits() {
    let old = old_tiling(8192, 16, 1024);
    let p = Params { rows_out: 8192, row_bytes: 1024, act_bytes: 1000, n: 2048, threads: 2, tok_unit: 32 };
    let t = plan(old, &p, 1 << 20);
    assert!(t.tok_block >= 32 && t.tok_block % 32 == 0, "block {}", t.tok_block);
    let fits = Params { n: 16, ..p };
    assert_eq!(plan(old, &fits, 1 << 20).tok_block, 0, "all the tokens fit one block: no blocking");
}

#[test]
fn mmblock_many_threads_keep_at_least_four_tasks_each() {
    let old = old_tiling(8192, 16, 8192);
    let p = Params { rows_out: 512, row_bytes: 8192, act_bytes: 9000, n: 32, threads: 32, tok_unit: 8 };
    let t = plan(old, &p, 256 << 10);
    let tasks = p.rows_out.div_ceil(t.rows_per_task);
    assert!(tasks >= 128 || t.rows_per_task == old.rows_per_task, "{tasks} tasks of {} rows for 32 threads", t.rows_per_task);
    let g = (p.rows_out / 8).div_ceil(t.groups_per_task);
    assert!(g >= 128 || t.groups_per_task == old.groups_per_task, "{g} tasks of {} groups", t.groups_per_task);
}

#[cfg(target_arch = "x86_64")]
#[test]
fn mmblock_the_l2_size_is_read_from_the_processor_or_defaults_to_a_sane_value() {
    let l2 = super::mmblock::l2_bytes();
    assert!((64 << 10..=64 << 20).contains(&l2), "l2 {l2}");
}

// ---- strict equality of the result for every tile shape ----

#[test]
fn mmblock_plain_layout_every_tile_shape_gives_the_same_bits() {
    let mut rng = Rng(0xA55_0001_F00D_BEEF);
    for dt in DTYPES {
        let (be, _) = dt.block();
        let cols = 512usize.max(be * 2).next_multiple_of(be.max(256));
        let rows = 29usize; // not a multiple of 8 or of any tile
        let (g, data, rb) = tensor_of(dt, rows, cols, &mut rng);
        let t = load_tensor(&g, "w").unwrap();
        assert!(t.rep.is_none());
        let mm = &g.mmap[..];
        for &n in &TOKS {
            let xs: Vec<f32> = (0..n * cols).map(|_| rng.f() * 2.0).collect();
            let old = old_tiling(8192, 16, rb);
            let mut reference = vec![7.0f32; n * rows];
            matmat_mm_tiled(mm, &t, &xs, n, rows, &mut reference, Some(old));
            // the default entry point (small weights: the old shapes) gives the same bits
            let mut dflt = vec![7.0f32; n * rows];
            matmat_mm(mm, &t, &xs, n, rows, &mut dflt);
            assert_eq!(bits(&dflt), bits(&reference), "{dt:?} n {n}: the default path");
            // and the one-activation kernel, row by row
            for i in 0..n {
                let act = Act::new(dt, &xs[i * cols..(i + 1) * cols]).unwrap();
                for r in 0..rows {
                    let single = dot_row_q(dt, &data[r * rb..(r + 1) * rb], &act);
                    assert_eq!(reference[i * rows + r].to_bits(), single.to_bits(), "{dt:?} n {n} token {i} row {r}: old shapes vs one activation");
                }
            }
            for rpt in [1usize, 2, 3, 5, 16, 29, 64] {
                for tb in BLOCKS {
                    let mut out = vec![7.0f32; n * rows];
                    matmat_mm_tiled(mm, &t, &xs, n, rows, &mut out, Some(Tiling { rows_per_task: rpt, groups_per_task: 1, tok_block: tb }));
                    assert_eq!(bits(&out), bits(&reference), "{dt:?} n {n} rows per task {rpt} token block {tb}");
                }
            }
        }
    }
}

#[test]
fn mmblock_repacked_layout_every_tile_shape_gives_the_same_bits() {
    let mut rng = Rng(0xA55_0002_CAFE_F00D);
    let mut ran = 0;
    for dt in DTYPES {
        let (be, _) = dt.block();
        let cols = 512usize.max(be * 2).next_multiple_of(be.max(256));
        let rows = 64usize; // 8 groups of 8 rows
        let (g, _data, rb) = tensor_of(dt, rows, cols, &mut rng);
        let mut t = load_tensor(&g, "w").unwrap();
        let mm = &g.mmap[..];
        t.try_repack(mm);
        if t.rep.is_none() {
            continue; // no AVX2 here, or the layout is switched off for this type: nothing to compare
        }
        ran += 1;
        for &n in &TOKS {
            let xs: Vec<f32> = (0..n * cols).map(|_| rng.f() * 2.0).collect();
            let old = old_tiling(8192, 16, rb);
            let mut reference = vec![7.0f32; n * rows];
            matmat_mm_tiled(mm, &t, &xs, n, rows, &mut reference, Some(old));
            assert!(reference.iter().all(|v| *v != 7.0 || n == 0), "{dt:?} n {n}: the reference left an output unwritten");
            for gpt in [1usize, 2, 3, 5, 8, 16] {
                for tb in BLOCKS {
                    let mut out = vec![7.0f32; n * rows];
                    matmat_mm_tiled(mm, &t, &xs, n, rows, &mut out, Some(Tiling { rows_per_task: 1, groups_per_task: gpt, tok_block: tb }));
                    assert_eq!(bits(&out), bits(&reference), "{dt:?} n {n} groups per task {gpt} token block {tb} (repacked)");
                }
            }
        }
    }
    eprintln!("mmblock: the repacked layout was compared for {ran} of {} types", DTYPES.len());
}

#[test]
fn mmblock_a_big_plain_tensor_through_the_planner_matches_the_old_shapes() {
    // above the 2 MiB threshold the default path really uses the new tiles (on x86-64 unless BURITI_NO_MM_BLOCK is set)
    let mut rng = Rng(0xA55_0003_1234_5678);
    let (g, _data, rb) = tensor_of(Dtype::Q8_0, 2304, 1024, &mut rng);
    let t = load_tensor(&g, "w").unwrap();
    assert!(2304 * rb >= super::mmblock::MIN_WEIGHT_BYTES, "the test tensor must be big enough to be tiled");
    let mm = &g.mmap[..];
    for n in [9usize, 33] {
        let xs: Vec<f32> = (0..n * 1024).map(|_| rng.f()).collect();
        let mut reference = vec![7.0f32; n * 2304];
        matmat_mm_tiled(mm, &t, &xs, n, 2304, &mut reference, Some(old_tiling(8192, 16, rb)));
        let mut dflt = vec![7.0f32; n * 2304];
        matmat_mm(mm, &t, &xs, n, 2304, &mut dflt);
        assert_eq!(bits(&dflt), bits(&reference), "n {n}: the planned tiles");
    }
}
