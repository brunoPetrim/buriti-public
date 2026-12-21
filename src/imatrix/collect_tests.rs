//! Tests of the collection hook (A33-IMATRIX) on the synthetic mini models of `tools/fixtures/synth/` (real loader, real matrix kernels).
//! Every test that installs the global collector, or needs none installed, holds `serial()`.
//! Planted bugs (`BURITI_PLANT_A33_IMATRIX=<n>`) and the test that must fail:
//!    1 the plain value is summed instead of its square   -> offsets_map_to_the_tensor_and_the_expert, the_sums_of_the_first_layer_equal_a_hand_computation
//!    2 the expert index is off by one                    -> offsets_map_to_the_tensor_and_the_expert, moe_counts_and_sums_are_per_expert
//!    3 the count is never incremented                    -> offsets_map_to_the_tensor_and_the_expert, the_sums_of_the_first_layer_equal_a_hand_computation
//!    4 the hook changes what the engine multiplies       -> the_hook_changes_no_result
//!    5 one count per call instead of one per row         -> offsets_map_to_the_tensor_and_the_expert, the_sums_of_the_first_layer_equal_a_hand_computation
//!    6 every slice of a fused tensor is counted          -> a_fused_tensor_is_counted_once
//!    9 the output matrix is never recorded (run.rs)      -> a_batch_and_token_by_token_record_the_same
//!
//! Not covered: a real model (the fixtures have 2 layers and a width of 32), the GPU, the speed cost of the hook (expected to be below
//! 1% of a matrix product; not measured).

use std::{
    path::{Path, PathBuf},
    sync::atomic::AtomicBool,
};

use super::*;
use crate::{
    native::{gguf::Gguf, model::Model, quant::dequant_row},
    quantize::imatrix::Imatrix,
};
use collect::Collector;

fn fixture(arch: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join(format!("{arch}.gguf"))
}

/// Ids below 256 exist in every vocabulary of the fixtures (bytes).
fn tokens(n: usize) -> Vec<u32> {
    (0..n).map(|i| 65 + ((i * 7 + 3) % 40) as u32).collect()
}

fn bits(l: &[f32]) -> Vec<u32> {
    l.iter().map(|x| x.to_bits()).collect()
}

fn sequential_logits(m: &Model, toks: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(64);
    for (i, &t) in toks.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == toks.len());
    }
    s.logits.clone()
}

fn batched_logits(m: &Model, toks: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(64);
    m.forward_batch(&mut s, toks, 0, true);
    s.logits.clone()
}

fn install_for(m: &Model) -> collect::Installed {
    let (mm, t) = m.imatrix_source();
    collect::install(Collector::for_model(mm, t)).ok().expect("another collector is installed")
}

/// The production path: the blocks of `run_blocks` (every layer for every row, the output matrix recorded from the final states).
fn record_batch(m: &Model, toks: &[u32]) -> Imatrix {
    let guard = install_for(m);
    let finished = run::run_blocks(m, &[toks.to_vec()], &AtomicBool::new(false), &mut |_u: &run::Update| {}).unwrap();
    assert!(finished);
    guard.snapshot(1, "t")
}

/// The decode path: one token at a time, with the logits (so the output matrix runs for every token).
fn record_sequential(m: &Model, toks: &[u32]) -> Imatrix {
    let guard = install_for(m);
    let mut s = m.new_session(toks.len());
    for (i, &t) in toks.iter().enumerate() {
        m.forward(&mut s, t, i, true);
    }
    guard.snapshot(1, "t")
}

fn same(a: &Imatrix, b: &Imatrix, what: &str) {
    let (mut ka, mut kb): (Vec<&String>, Vec<&String>) = (a.entries.keys().collect(), b.entries.keys().collect());
    ka.sort();
    kb.sort();
    assert_eq!(ka, kb, "{what}: the same tensors");
    for (k, ea) in &a.entries {
        let eb = &b.entries[k];
        assert_eq!(ea.counts, eb.counts, "{what}: counts of {k}");
        assert_eq!(ea.sums.len(), eb.sums.len(), "{what}: width of {k}");
        for (i, (x, y)) in ea.sums.iter().zip(&eb.sums).enumerate() {
            assert!((x - y).abs() <= 1e-5 * x.abs().max(y.abs()) + 1e-9, "{what}: {k}[{i}]: {x} vs {y}");
        }
    }
}

#[test]
fn the_hook_changes_no_result() {
    let _g = serial();
    for arch in ["llama", "qwen3moe", "phi3", "olmoe"] {
        let m = Model::load(&fixture(arch)).unwrap_or_else(|e| panic!("{arch}: {e}"));
        let toks = tokens(20);
        assert!(!collect::active(), "no collector installed");
        let (b_off, s_off) = (batched_logits(&m, &toks), sequential_logits(&m, &toks));
        let guard = install_for(&m);
        assert!(collect::active());
        let (b_on, s_on) = (batched_logits(&m, &toks), sequential_logits(&m, &toks));
        drop(guard);
        assert!(!collect::active(), "dropping the guard uninstalls the hook");
        assert!(b_off.iter().all(|x| x.is_finite()));
        assert_eq!(bits(&b_off), bits(&b_on), "{arch}: the prefill batch with the hook on");
        assert_eq!(bits(&s_off), bits(&s_on), "{arch}: token by token with the hook on");
    }
}

#[test]
fn a_batch_and_token_by_token_record_the_same() {
    let _g = serial();
    // (architecture, number of tensors recorded): per layer 7 dense or 4 fused or 4 + 3 expert tensors, and the output matrix
    for (arch, n_tensors) in [("llama", 15), ("qwen3moe", 15), ("phi3", 9), ("olmoe", 15)] {
        let m = Model::load(&fixture(arch)).unwrap_or_else(|e| panic!("{arch}: {e}"));
        let toks = tokens(24);
        let b = record_batch(&m, &toks);
        let s = record_sequential(&m, &toks);
        assert_eq!(b.entries.len(), n_tensors, "{arch}: {:?}", b.entries.keys().collect::<Vec<_>>());
        same(&b, &s, arch);
        let out = b.entries.get("output.weight").or_else(|| b.entries.get("token_embd.weight")).unwrap_or_else(|| panic!("{arch}: the output matrix was not recorded"));
        assert_eq!(out.counts, vec![24], "{arch}: the output matrix sees every position");
        assert!(!b.entries.keys().any(|k| k.contains("gate_inp")), "{arch}: the router is not recorded");
    }
}

#[test]
fn the_sums_of_the_first_layer_equal_a_hand_computation() {
    let _g = serial();
    let path = fixture("llama");
    let m = Model::load(&path).unwrap();
    let toks = tokens(12);
    let im = record_batch(&m, &toks);

    // by hand: the embedding of each token, the RMS norm with the weights of layer 0, the squares added per column
    let g = Gguf::open(&path).unwrap();
    let info = &g.tensors["token_embd.weight"];
    let dt = Gguf::dtype_of(info).unwrap();
    let (be, bb) = dt.block();
    let e = info.dims[0];
    let row_bytes = e / be * bb;
    let ninfo = &g.tensors["blk.0.attn_norm.weight"];
    let norm: Vec<f64> = (0..e).map(|i| f32::from_le_bytes(g.mmap[ninfo.offset + 4 * i..ninfo.offset + 4 * i + 4].try_into().unwrap()) as f64).collect();
    let (eps, scale) = (m.cfg.eps as f64, m.cfg.embed_scale as f64);
    let mut want = vec![0f64; e];
    for &t in &toks {
        let off = info.offset + t as usize * row_bytes;
        let mut x = vec![0f32; e];
        dequant_row(dt, &g.mmap[off..off + row_bytes], &mut x);
        let x: Vec<f64> = x.iter().map(|v| *v as f64 * scale).collect();
        let inv = 1.0 / (x.iter().map(|v| v * v).sum::<f64>() / e as f64 + eps).sqrt();
        for c in 0..e {
            let y = x[c] * inv * norm[c];
            want[c] += y * y;
        }
    }
    let got = &im.entries["blk.0.attn_q.weight"];
    assert_eq!(got.counts, vec![12], "one count per row");
    assert_eq!(got.sums.len(), e);
    assert!(want.iter().all(|v| *v > 0.0));
    for c in 0..e {
        assert!((got.sums[c] as f64 - want[c]).abs() <= 2e-3 * want[c] + 1e-6, "column {c}: {} against {}", got.sums[c], want[c]);
    }
    // q, k and v read the same normed input, so do gate and up
    assert_eq!(im.entries["blk.0.attn_k.weight"].sums, got.sums);
    assert_eq!(im.entries["blk.0.attn_v.weight"].sums, got.sums);
    assert_eq!(im.entries["blk.0.ffn_gate.weight"].sums, im.entries["blk.0.ffn_up.weight"].sums);
    assert_eq!(im.entries["blk.0.attn_k.weight"].counts, vec![12]);
}

#[test]
fn moe_counts_and_sums_are_per_expert() {
    let _g = serial();
    let m = Model::load(&fixture("qwen3moe")).unwrap();
    let toks = tokens(24);
    let im = record_batch(&m, &toks);
    let (n_expert, used) = (m.cfg.n_expert, m.cfg.n_expert_used);
    assert_eq!((n_expert, used), (4, 2), "the fixture");
    for layer in 0..2 {
        let gate = &im.entries[&format!("blk.{layer}.ffn_gate_exps.weight")];
        let up = &im.entries[&format!("blk.{layer}.ffn_up_exps.weight")];
        let down = &im.entries[&format!("blk.{layer}.ffn_down_exps.weight")];
        assert_eq!(gate.counts.len(), n_expert, "one count per expert");
        assert_eq!(gate.counts.iter().map(|&c| c as usize).sum::<usize>(), 24 * used, "every token goes to {used} experts");
        assert_eq!(gate.counts, up.counts);
        assert_eq!(gate.counts, down.counts);
        assert_eq!(gate.sums.len() % n_expert, 0);
        let cols = gate.sums.len() / n_expert;
        assert_eq!(gate.sums, up.sums, "gate and up multiply the same input");
        for e in 0..n_expert {
            let slice = &gate.sums[e * cols..(e + 1) * cols];
            if gate.counts[e] == 0 {
                assert!(slice.iter().all(|v| *v == 0.0), "an expert nobody used has no sums");
            } else {
                assert!(slice.iter().any(|v| *v > 0.0), "expert {e} was used {} times", gate.counts[e]);
            }
        }
        // the down matrix multiplies the output of the activation, not the same vector
        assert_ne!(down.sums, gate.sums);
        // the attention of the same layer is dense: one count
        assert_eq!(im.entries[&format!("blk.{layer}.attn_q.weight")].counts, vec![24]);
    }
    // the experts that were never chosen in a layer stay zero but the entry exists (llama.cpp writes it with a warning): the matrix has them
    assert!(im.entries.contains_key("blk.1.ffn_down_exps.weight"));
}

#[test]
fn offsets_map_to_the_tensor_and_the_expert() {
    let _g = serial();
    let g = Gguf::open(&fixture("qwen3moe")).unwrap();
    let base = g.mmap.as_ptr() as usize;
    let mut c = Collector::for_model(&g.mmap[..], &g.tensors);
    let name = "blk.0.ffn_gate_exps.weight";
    let info = &g.tensors[name];
    let (be, bb) = Gguf::dtype_of(info).unwrap().block();
    let cols = info.dims[0];
    let per = info.dims[1] * (cols / be * bb);
    let n_exp = info.dims[2];
    assert_eq!(n_exp, 4);
    assert_eq!(c.ne0_of(name), Some((cols, 4)));
    for e in 0..n_exp {
        let x = vec![(e + 1) as f32; cols];
        assert!(c.record(base, info.offset + e * per, cols, &x, 1), "expert {e}");
    }
    // expert 2 gets three more rows in one call
    assert!(c.record(base, info.offset + 2 * per, cols, &vec![0.5f32; 3 * cols], 3));
    let im = c.finish(1, "t");
    let en = &im.entries[name];
    assert_eq!(en.counts, vec![1, 1, 4, 1], "one count per row, per expert");
    for e in 0..n_exp {
        let want = ((e + 1) * (e + 1)) as f32 + if e == 2 { 0.75 } else { 0.0 };
        assert!(en.sums[e * cols..(e + 1) * cols].iter().all(|v| *v == want), "expert {e}: {:?}", &en.sums[e * cols..e * cols + 3]);
    }
    assert_eq!(im.entries.len(), 1, "nothing else was touched");

    // what is not a multiplication of a tensor of this model is ignored
    let mut c = Collector::for_model(&g.mmap[..], &g.tensors);
    let x = vec![1.0f32; cols];
    assert!(!c.record(base + 1, info.offset, cols, &x, 1), "another mapped file");
    assert!(!c.record(base, info.offset + 1, cols, &x, 1), "the middle of an expert");
    assert!(!c.record(base, info.offset, cols + 32, &vec![1.0f32; cols + 32], 1), "another width");
    assert!(!c.record(base, 0, cols, &x, 1), "the header of the file");
    assert!(!c.record(base, usize::MAX, cols, &x, 1));
    assert!(!c.record(base, info.offset, cols, &x[..cols - 1], 1), "too few floats");
    assert!(!c.record(base, info.offset, cols, &x, 0), "no rows");
    assert!(c.finish(1, "t").entries.is_empty(), "nothing was recorded");
    // a row with a NaN or an infinity is left out and not counted
    let mut bad = vec![1.0f32; 2 * cols];
    bad[cols + 3] = f32::NAN;
    assert!(c.record(base, info.offset, cols, &bad, 2));
    assert_eq!(c.skipped_rows(), 1);
    let im = c.finish(1, "t");
    assert_eq!(im.entries[name].counts[0], 1);
    assert!(im.entries[name].sums[..cols].iter().all(|v| *v == 1.0));
    // a dense tensor of the same model
    let attn = "blk.1.attn_q.weight";
    let ai = &g.tensors[attn];
    let mut c = Collector::for_model(&g.mmap[..], &g.tensors);
    assert!(c.record(base, ai.offset, ai.dims[0], &vec![2.0f32; 5 * ai.dims[0]], 5));
    assert_eq!(c.finish(1, "t").entries[attn].counts, vec![5]);
}

#[test]
fn a_fused_tensor_is_counted_once() {
    let _g = serial();
    let g = Gguf::open(&fixture("phi3")).unwrap();
    let base = g.mmap.as_ptr() as usize;
    let mut c = Collector::for_model(&g.mmap[..], &g.tensors);
    let name = "blk.0.attn_qkv.weight";
    let info = &g.tensors[name];
    let (be, bb) = Gguf::dtype_of(info).unwrap().block();
    let cols = info.dims[0];
    let row_bytes = cols / be * bb;
    let x = vec![1.0f32; 4 * cols];
    // Q, K and V are three slices of this tensor that read the same input: the first one counts, the others do not
    assert!(c.record(base, info.offset, cols, &x, 4));
    assert!(!c.record(base, info.offset + 32 * row_bytes, cols, &x, 4), "the K slice");
    assert!(!c.record(base, info.offset + 48 * row_bytes, cols, &x, 4), "the V slice");
    let en = &c.finish(1, "t").entries[name];
    assert_eq!(en.counts, vec![4]);
    assert!(en.sums.iter().all(|v| *v == 4.0));
}

#[test]
fn install_is_exclusive_and_dropping_uninstalls() {
    let _g = serial();
    let m = Model::load(&fixture("llama")).unwrap();
    let a = install_for(&m);
    let (mm, t) = m.imatrix_source();
    assert!(collect::install(Collector::for_model(mm, t)).is_err(), "one collector at a time");
    assert!(collect::active());
    drop(a);
    assert!(!collect::active());
    assert!(collect::install(Collector::for_model(mm, t)).is_ok());
    assert!(!collect::active(), "the temporary guard was dropped at once");
    assert!(collect::hook(mm, 0, 32, &[0.0; 32], 1).is_none());
}

#[test]
fn the_matrix_products_of_another_model_are_ignored() {
    let _g = serial();
    let m1 = Model::load(&fixture("llama")).unwrap();
    let m2 = Model::load(&fixture("llama")).unwrap();
    let guard = install_for(&m1);
    let _ = batched_logits(&m2, &tokens(10));
    let _ = sequential_logits(&m2, &tokens(10));
    assert!(guard.snapshot(1, "t").entries.is_empty(), "the collector listens to the mapping of one model");
    let _ = batched_logits(&m1, &tokens(10));
    assert!(!guard.snapshot(1, "t").entries.is_empty());
}

#[test]
fn only_models_with_the_plain_layer_loop_are_supported() {
    let _g = serial();
    for arch in ["llama", "qwen2", "qwen3", "qwen3moe", "gemma3", "phi3", "olmoe", "granite", "mistral3"] {
        let m = Model::load(&fixture(arch)).unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert_eq!(m.imatrix_support(), Ok(()), "{arch}");
    }
    for arch in ["gemma4", "qwen35", "lfm2", "deepseek2", "gpt-oss"] {
        let m = Model::load(&fixture(arch)).unwrap_or_else(|e| panic!("{arch}: {e}"));
        assert!(m.imatrix_support().is_err(), "{arch}: its own forward pass is not hooked");
    }
}
