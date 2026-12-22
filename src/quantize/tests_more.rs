//! Tests of round a33: the new formats (Q2_K, Q3_K, Q4_1, IQ4_NL, and the weighted variants of every kernel), the mix rules of
//! the new file types, per-tensor overrides, importance matrices and provenance. Everything here uses synthetic models; none of
//! it can say that the bytes equal `llama-quantize`'s (that comparison needs the reviewed package: see REPORT.md of the round).
//! Planted defects (`BURITI_PLANT_A33_QUANT=<n>`) are listed in tools/plants.js; each is caught by a test of this file.

use std::{
    collections::HashSet,
    path::Path,
    sync::{atomic::AtomicBool, Arc},
};

use super::{
    imatrix::{self, Entry, Imatrix},
    tests::{data, dequant_all, f32_tensor, kv_arr_str, kv_raw, kv_str, quant, rms, rmse, synthetic, tensor_floats, tmp, write_gguf, Rng, T},
    *,
};
use crate::{errcode::code_of, native::gguf::Gguf};

fn code(e: String) -> String {
    code_of(&e).unwrap_or(e)
}

fn rm(paths: &[&Path]) {
    for p in paths {
        let _ = std::fs::remove_file(p);
    }
}

fn bytes_of(g: &Gguf, name: &str) -> Vec<u8> {
    let info = &g.tensors[name];
    let dt = Gguf::dtype_of(info).unwrap();
    let n: usize = info.dims.iter().product();
    let len = kernels::row_size(dt, info.dims[0]) * (n / info.dims[0]);
    g.mmap[info.offset..info.offset + len].to_vec()
}

fn type_of(g: &Gguf, name: &str) -> Dtype {
    Gguf::dtype_of(&g.tensors[name]).unwrap()
}

/// weights that differ a lot from column to column and inside every group of 16 and 32 (even columns 100x the odd ones)
fn uneven_weights(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|i| (if i % 2 == 0 { 100.0 } else { 1.0 }) * (1.0 + (r.next() % 100) as f32 / 100.0)).collect()
}

const ALL_WEIGHTED: [Dtype; 10] = [Dtype::Q4_0, Dtype::Q5_0, Dtype::Q4_1, Dtype::Q5_1, Dtype::Q2K, Dtype::Q3K, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K, Dtype::IQ4NL];

// ------------------------------------------------------------------------------------------------ QType

#[test]
fn file_types_names_ftypes_and_order() {
    assert_eq!(QType::ALL.len(), 25);
    let mut names = HashSet::new();
    let mut ftypes = HashSet::new();
    for q in QType::ALL {
        assert!(names.insert(q.name()), "duplicate name {}", q.name());
        assert!(ftypes.insert(q.ftype()), "duplicate ftype of {}", q.name());
        assert_eq!(QType::parse(q.name()).unwrap(), q);
        assert_eq!(QType::parse(&q.name().to_lowercase().replace('_', "")).unwrap(), q);
        assert_eq!(serde_json::to_string(&q).unwrap(), format!("\"{}\"", q.name()), "the serde name is the file-type name");
        let (bits, hint) = q.describe();
        assert!(bits.starts_with("about ") && bits.ends_with(" bits") && !hint.is_empty());
        assert!(q.approx_bpw() > 1.5 && q.approx_bpw() < 9.0);
    }
    // llama.cpp's llama_ftype numbers
    for (q, n) in [
        (QType::Q4_0, 2),
        (QType::Q4_1, 3),
        (QType::Q8_0, 7),
        (QType::Q5_0, 8),
        (QType::Q5_1, 9),
        (QType::Q2K, 10),
        (QType::Q3KS, 11),
        (QType::Q3KM, 12),
        (QType::Q3KL, 13),
        (QType::Q4KS, 14),
        (QType::Q4KM, 15),
        (QType::Q5KS, 16),
        (QType::Q5KM, 17),
        (QType::Q6K, 18),
        (QType::IQ4NL, 25),
    ] {
        assert_eq!(q.ftype(), n, "{}", q.name());
    }
    assert_eq!(QType::ALL[0], QType::Q4KM, "the usual choice comes first");
    assert_eq!(QType::parse("IQ4-NL").unwrap(), QType::IQ4NL);
    assert_eq!(code(QType::parse("Q4_K").unwrap_err()), "err_quant_unknown_type");
    assert!(QType::Q2K.imatrix_recommended() && QType::IQ4NL.imatrix_recommended() && !QType::Q8_0.imatrix_recommended() && !QType::Q4KM.imatrix_recommended());
}

// ------------------------------------------------------------------------------------------------ kernels

#[test]
fn new_formats_round_trip_error_bounds() {
    let x = data(256 * 64, 21);
    let r = rms(&x);
    let err = |dt: Dtype| rmse(&x, &dequant_all(dt, &quant(dt, &x))) / r;
    let (e2, e3, e4) = (err(Dtype::Q2K), err(Dtype::Q3K), err(Dtype::Q4K));
    let (enl, e41) = (err(Dtype::IQ4NL), err(Dtype::Q4_1));
    eprintln!("relative RMS error: Q2_K {e2:.4} Q3_K {e3:.4} Q4_K {e4:.4} IQ4_NL {enl:.4} Q4_1 {e41:.4}");
    assert!(e2 < 0.6, "Q2_K {e2}");
    assert!(e3 < 0.30, "Q3_K {e3}");
    assert!(enl < 0.20, "IQ4_NL {enl}");
    assert!(e41 < 0.15, "Q4_1 {e41}");
    assert!(e2 > e3 && e3 > e4, "fewer bits must mean more error: {e2} {e3} {e4}");
}

/// Data that is exactly on the grid of the format must come back (almost) exactly: this pins the byte layout of the scales,
/// the minima, the high bits and the nibbles of the new formats against the independent decoders of the engine.
#[test]
fn new_formats_recover_grid_data() {
    let mut rng = Rng(31);
    // Q2_K: x = dd * sc_j * q - dm * m_j, q in 0..=3, sc_j and m_j integers in 1..=15 (group 0 has sc 15, group 1 has m 15)
    let (dd, dm) = (0.01f32, 0.007f32);
    let mut x = Vec::new();
    for _ in 0..4 {
        for j in 0..16 {
            let sc = if j == 0 { 15 } else { rng.next() % 15 + 1 } as f32;
            let m = if j == 1 { 15 } else { rng.next() % 15 + 1 } as f32;
            for i in 0..16 {
                let q = if i == 0 { 3 } else if i == 1 { 0 } else { rng.next() % 4 } as f32;
                x.push(dd * sc * q - dm * m);
            }
        }
    }
    let y = dequant_all(Dtype::Q2K, &quant(Dtype::Q2K, &x));
    let (lo, hi) = x.iter().fold((f32::MAX, f32::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
    let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("Q2_K grid data: worst error {worst:e} (range {})", hi - lo);
    assert!(worst <= (hi - lo) * 0.01, "Q2_K layout or scales wrong: {worst} vs {}", hi - lo);

    // Q3_K: x = dd * sc_j * q, q in -4..=3 (element 0 of each group is -4), sc_j integer in 1..=32 (group 0 has 32)
    let mut x = Vec::new();
    for _ in 0..4 {
        for j in 0..16 {
            let sc = if j == 0 { 32 } else { rng.next() % 32 + 1 } as f32;
            for i in 0..16 {
                let q = if i == 0 { -4i32 } else { (rng.next() % 8) as i32 - 4 } as f32;
                x.push(0.005 * sc * q);
            }
        }
    }
    let y = dequant_all(Dtype::Q3K, &quant(Dtype::Q3K, &x));
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("Q3_K grid data: worst error {worst:e} (amax {amax})");
    assert!(worst <= amax * 0.01, "Q3_K layout or scales wrong: {worst} vs {amax}");

    // IQ4_NL: x = d * kvalues[idx], idx in 0..16 (element 0 is the extreme entry -127)
    const KV: [i32; 16] = [-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113];
    let mut x = Vec::new();
    for _ in 0..40 {
        for i in 0..32 {
            let idx = if i == 0 { 0 } else { (rng.next() % 16) as usize };
            x.push(0.01 * KV[idx] as f32);
        }
    }
    let y = dequant_all(Dtype::IQ4NL, &quant(Dtype::IQ4NL, &x));
    let amax = x.iter().fold(0f32, |a, v| a.max(v.abs()));
    let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("IQ4_NL grid data: worst error {worst:e} (amax {amax})");
    assert!(worst <= amax * 0.01, "IQ4_NL layout or scale search wrong: {worst} vs {amax}");

    // Q4_1: x = m + d * q, q in 0..=15 (elements 0 and 1 are the extremes)
    let mut x = Vec::new();
    for _ in 0..40 {
        for i in 0..32 {
            let q = if i == 0 { 15 } else if i == 1 { 0 } else { rng.next() % 16 } as f32;
            x.push(-0.1 + 0.02 * q);
        }
    }
    let y = dequant_all(Dtype::Q4_1, &quant(Dtype::Q4_1, &x));
    let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    assert!(worst <= 0.3 * 0.01, "Q4_1 layout wrong: {worst}");
}

/// The search of IQ4_NL must find (nearly) the best scale: its weighted error is compared with a brute-force scan of the
/// scale (nearest codebook entry for every candidate scale, same x*x weights).
#[test]
fn iq4_nl_scale_search_is_close_to_brute_force() {
    const KV: [f32; 16] = [-127.0, -104.0, -83.0, -65.0, -49.0, -35.0, -22.0, -10.0, 1.0, 13.0, 25.0, 38.0, 53.0, 69.0, 89.0, 113.0];
    let x = data(32 * 100, 41);
    let y = dequant_all(Dtype::IQ4NL, &quant(Dtype::IQ4NL, &x));
    let (mut ours, mut brute) = (0f64, 0f64);
    for (xb, yb) in x.chunks(32).zip(y.chunks(32)) {
        ours += xb.iter().zip(yb).map(|(a, b)| (*a as f64).powi(2) * ((a - b) as f64).powi(2)).sum::<f64>();
        let amax = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
        let mut best = f64::MAX;
        for k in 0..800 {
            let d = amax / 127.0 * (0.6 + 0.0013 * k as f32);
            for sign in [1.0f32, -1.0] {
                let d = d * sign;
                let e: f64 = xb
                    .iter()
                    .map(|v| {
                        let q = KV.iter().map(|c| c * d).min_by(|a, b| (a - v).abs().total_cmp(&(b - v).abs())).unwrap();
                        (*v as f64).powi(2) * ((v - q) as f64).powi(2)
                    })
                    .sum();
                best = best.min(e);
            }
        }
        brute += best;
    }
    eprintln!("IQ4_NL weighted error: ours {ours:e} brute force {brute:e} (ratio {:.3})", ours / brute);
    assert!(ours <= brute * 1.12, "the scale search is {:.3} times the brute-force optimum", ours / brute);
}

#[test]
fn quantizing_is_deterministic_and_blocks_are_independent() {
    let x = data(256 * 8, 51);
    for dt in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q5_1, Dtype::Q4_1, Dtype::Q2K, Dtype::Q3K, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K, Dtype::IQ4NL] {
        let a = quant(dt, &x);
        assert_eq!(a, quant(dt, &x), "{dt:?}: same input, different bytes");
        // without weights a block depends on nothing but its own 32 or 256 values
        let be = dt.block().0;
        let mut joined = Vec::new();
        for xb in x.chunks(be) {
            joined.extend_from_slice(&quant(dt, xb));
        }
        assert_eq!(a, joined, "{dt:?}: quantizing block by block gives other bytes");
    }
    // the same with weights (a whole row at a time)
    let w = uneven_weights(x.len(), 52);
    for dt in ALL_WEIGHTED {
        let mut a = vec![0u8; kernels::row_size(dt, x.len())];
        let mut b = a.clone();
        kernels::quantize_row_w(dt, &x, Some(&w), &mut a);
        kernels::quantize_row_w(dt, &x, Some(&w), &mut b);
        assert_eq!(a, b, "{dt:?} weighted");
    }
}

#[test]
fn weights_change_the_result_but_a_power_of_two_scale_of_them_does_not() {
    let x = data(256 * 8, 61);
    let w = uneven_weights(x.len(), 62);
    let w4: Vec<f32> = w.iter().map(|v| v * 4.0).collect();
    let w_quarter: Vec<f32> = w.iter().map(|v| v * 0.25).collect();
    let run = |dt: Dtype, w: Option<&[f32]>| {
        let mut out = vec![0u8; kernels::row_size(dt, x.len())];
        kernels::quantize_row_w(dt, &x, w, &mut out);
        out
    };
    for dt in ALL_WEIGHTED {
        let plain = run(dt, None);
        let weighted = run(dt, Some(&w));
        assert_ne!(plain, weighted, "{dt:?}: the importance weights had no effect");
        assert_eq!(weighted, run(dt, Some(&w4)), "{dt:?}: scaling the weights by 4 changed the bytes");
        assert_eq!(weighted, run(dt, Some(&w_quarter)), "{dt:?}: scaling the weights by 1/4 changed the bytes");
        // still a sensible quantization
        let y = dequant_all(dt, &weighted);
        let e = rmse(&x, &y) / rms(&x);
        assert!(e < 0.8, "{dt:?} weighted error {e}");
    }
    // Q8_0 ignores the weights, as in ggml
    assert_eq!(run(Dtype::Q8_0, None), run(Dtype::Q8_0, Some(&w)));
}

#[test]
fn weights_are_used_per_expert_slice_and_per_block() {
    // the weights of block k must be the slice [32k, 32k+32) (legacy formats) or [256k, 256k+256) (K formats): weights that
    // are huge on one block only change that block's neighbours' bytes not at all
    let x = data(256 * 4, 71);
    let mut w = vec![1.0f32; x.len()];
    let base = {
        let mut o = vec![0u8; kernels::row_size(Dtype::Q4K, x.len())];
        kernels::quantize_row_w(Dtype::Q4K, &x, Some(&w), &mut o);
        o
    };
    for v in w[256..512].iter_mut().step_by(2) {
        *v = 500.0;
    }
    let mut o = vec![0u8; base.len()];
    kernels::quantize_row_w(Dtype::Q4K, &x, Some(&w), &mut o);
    assert_eq!(&base[..144], &o[..144], "block 0 changed");
    assert_ne!(&base[144..288], &o[144..288], "block 1 did not change");
    assert_eq!(&base[288..], &o[288..], "blocks 2 and 3 changed");
}

// ------------------------------------------------------------------------------------------------ mix rules of the new file types

struct Walk {
    v: Vec<Dtype>,
    down: Vec<Dtype>,
    q: Dtype,
    k: Dtype,
    out_: Dtype,
    output: Dtype,
}

fn hp(n_layer: usize, n_expert: u32, n_gqa: u32, arch: &str, is_70b: bool) -> rules::Hparams {
    rules::Hparams { arch: arch.into(), n_layer, n_expert, is_70b, n_gqa }
}

fn walk(q: QType, hp: &rules::Hparams, imatrix: bool) -> Walk {
    let mut st = rules::State { n_attention_wv: hp.n_layer, i_attention_wv: 0, i_ffn_down: 0, has_tied_embeddings: false, has_imatrix: imatrix, i_ffn_gate: 0, i_ffn_up: 0 };
    let (mut v, mut down) = (Vec::new(), Vec::new());
    for l in 0..hp.n_layer {
        v.push(rules::select(q, &format!("blk.{l}.attn_v.weight"), 256, rules::Cat::AttnV, hp, &mut st).unwrap());
        down.push(rules::select(q, &format!("blk.{l}.ffn_down.weight"), 256, rules::Cat::FfnDown, hp, &mut st).unwrap());
    }
    let mut one = |name: &str, cat| rules::select(q, name, 256, cat, hp, &mut st).unwrap();
    Walk {
        v,
        down,
        q: one("blk.0.attn_q.weight", rules::Cat::AttnQ),
        k: one("blk.0.attn_k.weight", rules::Cat::AttnK),
        out_: one("blk.0.attn_output.weight", rules::Cat::AttnOutput),
        output: one("output.weight", rules::Cat::Output),
    }
}

#[test]
fn mix_rules_of_the_new_file_types() {
    use Dtype::*;
    let h12 = hp(12, 0, 1, "llama", false);
    // Q2_K: attn_v Q3_K (Q4_K with grouped-query attention), ffn_down and attn_output Q3_K, the rest Q2_K
    let w = walk(QType::Q2K, &h12, false);
    assert!(w.v.iter().all(|d| *d == Q3K) && w.down.iter().all(|d| *d == Q3K));
    assert_eq!((w.q, w.k, w.out_, w.output), (Q2K, Q2K, Q3K, Q6K));
    assert!(walk(QType::Q2K, &hp(12, 0, 8, "llama", false), false).v.iter().all(|d| *d == Q4K));
    // Q3_K_S: nothing but the output changes; the 70B rule still lifts attn_v
    let w = walk(QType::Q3KS, &h12, false);
    assert!(w.v.iter().chain(&w.down).all(|d| *d == Q3K));
    assert_eq!((w.q, w.k, w.out_, w.output), (Q3K, Q3K, Q3K, Q6K));
    assert!(walk(QType::Q3KS, &hp(12, 0, 8, "llama", true), false).v.iter().all(|d| *d == Q5K));
    // Q3_K_M: the first two attn_v get Q5_K; ffn_down Q5_K only in the first n/16 layers (none of 12, two of 32)
    let w = walk(QType::Q3KM, &h12, false);
    assert_eq!(&w.v[..4], &[Q5K, Q5K, Q4K, Q4K]);
    assert!(w.down.iter().all(|d| *d == Q4K));
    assert_eq!((w.q, w.out_), (Q3K, Q4K));
    let w = walk(QType::Q3KM, &hp(32, 0, 1, "llama", false), false);
    assert_eq!(&w.down[..4], &[Q5K, Q5K, Q4K, Q4K]);
    // Q3_K_L
    let w = walk(QType::Q3KL, &h12, false);
    assert!(w.v.iter().chain(&w.down).all(|d| *d == Q5K));
    assert_eq!((w.q, w.out_), (Q3K, Q5K));
    let w = walk(QType::Q3KL, &hp(12, 0, 1, "falcon", false), false);
    assert!(w.down.iter().all(|d| *d == Q4K) && w.out_ == Q4K);
    // Q4_K_S: attn_v Q5_K for the first four, ffn_down Q5_K for the first n/8 layers
    let w = walk(QType::Q4KS, &h12, false);
    assert_eq!(&w.v[..6], &[Q5K, Q5K, Q5K, Q5K, Q4K, Q4K]);
    assert_eq!(&w.down[..3], &[Q5K, Q4K, Q4K]);
    assert_eq!((w.q, w.out_, w.output), (Q4K, Q4K, Q6K));
    assert!(walk(QType::Q4KS, &hp(12, 0, 1, "falcon", false), false).down.iter().all(|d| *d == Q4K));
    // Q5_K_S and Q6_K
    let w = walk(QType::Q5KS, &h12, false);
    assert!(w.v.iter().chain(&w.down).all(|d| *d == Q5K) && w.output == Q6K);
    let w = walk(QType::Q6K, &h12, false);
    assert!(w.v.iter().chain(&w.down).all(|d| *d == Q6K) && w.q == Q6K && w.output == Q6K);
    // IQ4_NL: attn_v Q5_K with grouped-query attention; early ffn_down layers Q5_K unless an importance matrix is used
    let w = walk(QType::IQ4NL, &h12, false);
    assert!(w.v.iter().all(|d| *d == IQ4NL));
    assert_eq!(&w.down[..3], &[Q5K, IQ4NL, IQ4NL]);
    assert_eq!(w.output, Q6K);
    assert!(walk(QType::IQ4NL, &h12, true).down.iter().all(|d| *d == IQ4NL), "with an importance matrix ffn_down stays IQ4_NL");
    assert!(walk(QType::IQ4NL, &hp(12, 0, 8, "llama", false), true).v.iter().all(|d| *d == Q5K));
    // Q4_0 and Q5_0 with an importance matrix: the first ffn_down layers use the formats with an offset
    for (q, base, safe) in [(QType::Q4_0, Q4_0, Q4_1), (QType::Q5_0, Q5_0, Q5_1)] {
        let w = walk(q, &h12, true);
        assert_eq!(&w.down[..3], &[safe, base, base], "{q:?}");
        assert!(walk(q, &h12, false).down.iter().all(|d| *d == base), "{q:?} without a matrix");
    }
    assert!(walk(QType::Q4_1, &h12, true).down.iter().all(|d| *d == Q4_1));
    // the models with eight experts (Mixtral): attn_v and attn_k go to Q8_0, attn_output to Q5_K for most types
    let h8 = hp(12, 8, 1, "llama", false);
    let w = walk(QType::Q4KM, &h8, false);
    assert!(w.v.iter().all(|d| *d == Q8_0) && w.k == Q8_0 && w.out_ == Q5K);
    assert_eq!(walk(QType::Q2K, &h8, false).out_, Q5K);
    assert_eq!(walk(QType::Q3KL, &h8, false).out_, Q3K, "Q3_K_L is not in the list of llama.cpp");
}

#[test]
fn fallbacks_of_the_new_formats() {
    assert_eq!(rules::fallback(Dtype::Q2K, 96), (Dtype::Q4_0, true));
    assert_eq!(rules::fallback(Dtype::Q3K, 96), (Dtype::Q4_0, true));
    assert_eq!(rules::fallback(Dtype::Q2K, 512), (Dtype::Q2K, false));
    assert_eq!(rules::fallback(Dtype::IQ4NL, 96), (Dtype::IQ4NL, false));
    assert_eq!(rules::fallback(Dtype::IQ4NL, 40), (Dtype::F16, true));
    assert_eq!(rules::fallback(Dtype::Q2K, 40), (Dtype::F16, true));
}

// ------------------------------------------------------------------------------------------------ whole files

struct Spec {
    layers: usize,
    h: u64,
    f: u64,
    with_output: bool,
    experts: u64,
    tokens: usize,
}

/// A small llama-like model; `experts > 0` adds one 3-D expert tensor `ffn_up_exps` per layer ([h, 8, experts]);
/// `tokens` makes a tokenizer array of that many strings (a header of megabytes).
fn model(path: &Path, s: &Spec) {
    let mut rng = Rng(7);
    let mut kvs = vec![
        kv_str("general.architecture", "llama"),
        kv_raw("llama.block_count", 4, &(s.layers as u32).to_le_bytes()),
        kv_raw("llama.attention.head_count", 4, &4u32.to_le_bytes()),
        kv_raw("llama.attention.head_count_kv", 4, &4u32.to_le_bytes()),
        kv_raw("general.file_type", 4, &1u32.to_le_bytes()),
    ];
    if s.experts > 0 {
        kvs.push(kv_raw("llama.expert_count", 4, &(s.experts as u32).to_le_bytes()));
    }
    if s.tokens > 0 {
        let toks: Vec<String> = (0..s.tokens).map(|i| format!("tok{i:07}")).collect();
        let refs: Vec<&str> = toks.iter().map(|t| t.as_str()).collect();
        kvs.push(kv_arr_str("tokenizer.ggml.tokens", &refs));
    }
    let f32t = |rng: &mut Rng, name: &str, dims: &[u64], scale: f32| f32_tensor(rng, name, dims, scale);
    let ones = |name: String, n: u64| T { name, dims: vec![n], ty: 0, data: (0..n).flat_map(|_| 1.0f32.to_le_bytes()).collect() };
    let mut ts = vec![f32t(&mut rng, "token_embd.weight", &[s.h, 32], 0.5), ones("output_norm.weight".into(), s.h)];
    if s.with_output {
        ts.push(f32t(&mut rng, "output.weight", &[s.h, 32], 0.5));
    }
    for l in 0..s.layers {
        for (n, d) in [("attn_q", [s.h, s.h]), ("attn_k", [s.h, s.h / 2]), ("attn_v", [s.h, s.h / 2]), ("attn_output", [s.h, s.h]), ("ffn_gate", [s.h, s.f]), ("ffn_up", [s.h, s.f]), ("ffn_down", [s.f, s.h])] {
            ts.push(f32t(&mut rng, &format!("blk.{l}.{n}.weight"), &d, 0.3));
        }
        if s.experts > 0 {
            ts.push(f32t(&mut rng, &format!("blk.{l}.ffn_up_exps.weight"), &[s.h, 8, s.experts], 0.3));
        }
        ts.push(ones(format!("blk.{l}.attn_norm.weight"), s.h));
    }
    write_gguf(path, &kvs, &ts, 32);
}

fn small() -> Spec {
    Spec { layers: 4, h: 256, f: 512, with_output: true, experts: 0, tokens: 0 }
}

#[test]
fn every_file_type_makes_a_file_of_the_planned_size_that_reloads() {
    let src = tmp("a33-all-src.gguf");
    model(&src, &small());
    let gs = Gguf::open(&src).unwrap();
    // the very low-bit formats (IQ1, IQ2, IQ3_XXS, IQ3_XS) are refused without an importance matrix: they get one here
    let im = Arc::new(full_imatrix(&src));
    for q in QType::ALL {
        let out = tmp(&format!("a33-all-{}.gguf", q.name()));
        rm(&[&out]);
        let with_im = q.needs_imatrix();
        let pl = plan_full(&src, q, &[], with_im.then_some("m.imatrix")).unwrap();
        let o = Options { threads: 2, imatrix: with_im.then(|| im.clone()), imatrix_name: "m.imatrix".into(), ..Default::default() };
        let rep = run(&src, &out, q, &o).unwrap();
        assert_eq!(rep.output_bytes, std::fs::metadata(&out).unwrap().len(), "{}", q.name());
        assert_eq!(rep.output_bytes, pl.output_bytes, "{}: planned size is not the real size", q.name());
        assert!(!part_path(&out).exists());
        let g = Gguf::open(&out).unwrap();
        assert_eq!(g.meta.get("general.file_type").unwrap().as_u64(), Some(q.ftype() as u64), "{}", q.name());
        for t in &pl.tensors {
            let dt = type_of(&g, &t.name);
            assert_eq!(Dtype::NAMES[dt as usize], t.to, "{} {}", q.name(), t.name);
            if dt == Dtype::F32 {
                continue;
            }
            let (a, b) = (tensor_floats(&gs, &t.name), tensor_floats(&g, &t.name));
            let e = rmse(&a, &b) / rms(&a);
            let bound = match dt {
                Dtype::Q2K => 0.6,
                Dtype::Q3K => 0.3,
                Dtype::IQ4NL | Dtype::Q4_0 => 0.2,
                Dtype::Q4_1 | Dtype::Q4K => 0.15,
                Dtype::Q5_0 | Dtype::Q5_1 => 0.1,
                Dtype::Q5K => 0.07,
                Dtype::Q6K => 0.02,
                Dtype::Q8_0 => 0.01,
                Dtype::IQ3S | Dtype::IQ3XXS => 0.6,
                // measured without weights, on data that an uneven importance matrix lets the quantizer trade away: only a sanity bound
                Dtype::IQ2S | Dtype::IQ2XS | Dtype::IQ2XXS | Dtype::IQ1S | Dtype::IQ1M => 1.2,
                _ => 1.0,
            };
            assert!(e < bound, "{} {} ({dt:?}): error {e}", q.name(), t.name);
        }
        drop(g);
        rm(&[&out]);
    }
    drop(gs);
    rm(&[&src]);
}

#[test]
fn threads_and_slabs_do_not_change_the_bytes_of_the_new_formats() {
    let src = tmp("a33-thr-src.gguf");
    model(&src, &Spec { layers: 3, ..small() });
    let im = Arc::new(full_imatrix(&src));
    for q in [QType::Q2K, QType::Q3KM, QType::IQ4NL, QType::Q4_1] {
        for with_im in [false, true] {
            let mut files = Vec::new();
            for (i, (threads, slab)) in [(1usize, 0usize), (3, 1000), (7, 300)].into_iter().enumerate() {
                let out = tmp(&format!("a33-thr-out{i}.gguf"));
                rm(&[&out]);
                let o = Options { threads, slab_elems: slab, imatrix: with_im.then(|| im.clone()), imatrix_name: "m.imatrix".into(), ..Default::default() };
                run(&src, &out, q, &o).unwrap();
                files.push(std::fs::read(&out).unwrap());
                rm(&[&out]);
            }
            assert!(files[0] == files[1] && files[0] == files[2], "{} (imatrix {with_im}): the bytes depend on the thread count or the slab size", q.name());
        }
    }
    rm(&[&src]);
}

/// An importance matrix with an entry for every quantizable tensor of `src` (uneven weights, one expert per 3rd dimension).
fn full_imatrix(src: &Path) -> Imatrix {
    let g = Gguf::open(src).unwrap();
    let mut im = Imatrix { chunks: 3, dataset: "calib.txt".into(), ..Default::default() };
    let mut r = Rng(99);
    for (name, info) in &g.tensors {
        if info.dims.len() < 2 || !name.ends_with(".weight") || name.contains("norm") || name == "token_embd.weight" {
            continue;
        }
        let n_exp: usize = info.dims[2..].iter().product();
        let ne0 = info.dims[0];
        let sums: Vec<f32> = (0..ne0 * n_exp).map(|i| (1.0 + (r.next() % 1000) as f32 / 100.0) * if i % 2 == 0 { 50.0 } else { 1.0 }).collect();
        im.entries.insert(name.clone(), Entry { sums, counts: vec![8; n_exp] });
    }
    im
}

#[test]
fn an_importance_matrix_changes_the_file_and_is_used_per_expert() {
    let src = tmp("a33-moe-src.gguf");
    model(&src, &Spec { layers: 2, experts: 2, ..small() });
    let gs = Gguf::open(&src).unwrap();
    let mut im = full_imatrix(&src);
    // the expert tensors of layer 0 get one weight vector per expert, very different from each other
    let name = "blk.0.ffn_up_exps.weight";
    let mut r = Rng(5);
    let mut sums = Vec::new();
    for e in 0..2 {
        for i in 0..256 {
            sums.push(if (i / 16) % 2 == e { 400.0 } else { 1.0 } * (1.0 + (r.next() % 10) as f32 / 10.0));
        }
    }
    im.entries.insert(name.into(), Entry { sums, counts: vec![4, 6] });
    let weights = im.values_of(name).unwrap();
    assert_eq!(weights.len(), 512);
    let im = Arc::new(im);

    let (plain, with) = (tmp("a33-moe-plain.gguf"), tmp("a33-moe-im.gguf"));
    rm(&[&plain, &with]);
    run(&src, &plain, QType::Q4KM, &Options { threads: 2, ..Default::default() }).unwrap();
    // 2 rows per slab and 2 threads: slabs and threads start in the middle of an expert matrix
    let rep = run(&src, &with, QType::Q4KM, &Options { threads: 2, slab_elems: 512, imatrix: Some(im.clone()), imatrix_name: "moe.imatrix.gguf".into(), ..Default::default() }).unwrap();
    let (gp, gw) = (Gguf::open(&plain).unwrap(), Gguf::open(&with).unwrap());
    assert_ne!(bytes_of(&gp, "blk.0.attn_q.weight"), bytes_of(&gw, "blk.0.attn_q.weight"), "a dense tensor ignored its entry");
    assert_eq!(rep.output_bytes, std::fs::metadata(&with).unwrap().len());
    // the expert tensor: row r of the 16 rows uses the weights of expert r / 8, computed here one row at a time
    let floats = tensor_floats(&gs, name);
    let dt = type_of(&gw, name);
    assert_eq!(dt, Dtype::Q4K);
    let rs = kernels::row_size(dt, 256);
    let got = bytes_of(&gw, name);
    for row in 0..16 {
        let e = row / 8;
        let mut want = vec![0u8; rs];
        kernels::quantize_row_w(dt, &floats[row * 256..(row + 1) * 256], Some(&weights[e * 256..(e + 1) * 256]), &mut want);
        assert_eq!(&got[row * rs..(row + 1) * rs], &want[..], "row {row} (expert {e}) was not quantized with its own weights");
        let mut wrong = vec![0u8; rs];
        kernels::quantize_row_w(dt, &floats[row * 256..(row + 1) * 256], Some(&weights[(1 - e) * 256..(2 - e) * 256]), &mut wrong);
        assert_ne!(want, wrong, "the two experts' weights should give different bytes for row {row}");
    }
    // the entries that are missing: the warning counts them
    let mut few = Imatrix::default();
    few.entries.insert("blk.0.attn_q.weight".into(), im.entries["blk.0.attn_q.weight"].clone());
    let out2 = tmp("a33-moe-few.gguf");
    rm(&[&out2]);
    let rep = run(&src, &out2, QType::Q4KM, &Options { imatrix: Some(Arc::new(few)), ..Default::default() }).unwrap();
    let w: Vec<String> = rep.warnings.iter().filter_map(|w| code_of(w)).collect();
    assert!(w.contains(&"warn_quant_imatrix_missing".to_string()), "{w:?}");
    rm(&[&src, &plain, &with, &out2]);
}

#[test]
fn imatrix_errors_follow_llama_quantize() {
    let src = tmp("a33-imerr-src.gguf");
    let out = tmp("a33-imerr-out.gguf");
    rm(&[&out]);
    model(&src, &small());
    let mk = |name: &str, entry: Entry| {
        let mut im = Imatrix::default();
        im.entries.insert(name.into(), entry);
        Options { imatrix: Some(Arc::new(im)), ..Default::default() }
    };
    // a size that does not match the tensor
    let e = run(&src, &out, QType::Q4KM, &mk("blk.0.attn_q.weight", Entry { sums: vec![1.0; 100], counts: vec![1] })).unwrap_err();
    assert_eq!(code(e), "err_imatrix_size");
    assert!(!out.exists() && !part_path(&out).exists(), "nothing is written before the matrix is checked");
    // the embedding table is no exception since 2026-12-22 (byte comparison with b13526: a tied model's entry for it is used)
    let e = run(&src, &out, QType::Q4KM, &mk("token_embd.weight", Entry { sums: vec![1.0; 100], counts: vec![1] })).unwrap_err();
    assert_eq!(code(e), "err_imatrix_size");
    rm(&[&out]);
    // a value that is not finite
    let e = run(&src, &out, QType::Q4KM, &mk("blk.0.attn_q.weight", Entry { sums: vec![f32::NAN; 256 * 256], counts: vec![1] })).unwrap_err();
    assert_eq!(code(e), "err_imatrix_nonfinite");
    // Q8_0 does not use a matrix: say so
    let o = mk("blk.0.attn_q.weight", Entry { sums: vec![1.0; 256], counts: vec![1] });
    let rep = run(&src, &out, QType::Q8_0, &o).unwrap();
    assert!(rep.warnings.iter().any(|w| code_of(w).as_deref() == Some("warn_quant_imatrix_ignored")), "{:?}", rep.warnings);
    // cancel still works with a matrix
    rm(&[&out]);
    let mut o = mk("blk.0.attn_q.weight", Entry { sums: vec![1.0; 256], counts: vec![1] });
    o.cancel = Arc::new(AtomicBool::new(true));
    assert_eq!(code(run(&src, &out, QType::Q2K, &o).unwrap_err()), "err_quant_cancelled");
    assert!(!out.exists() && !part_path(&out).exists());
    rm(&[&src, &out]);
}

// ------------------------------------------------------------------------------------------------ overrides

#[test]
fn parse_override_and_presets() {
    assert_eq!(parse_override("output=Q8_0").unwrap(), Override { target: "output".into(), to: "Q8_0".into() });
    assert_eq!(parse_override(" Attn_V = q6-k ").unwrap(), Override { target: "attn_v".into(), to: "Q6_K".into() });
    assert_eq!(parse_override("ffn_down=Q4_K_M").unwrap().to, "Q4_K", "a file-type spelling names the tensor format");
    assert_eq!(parse_override("token_embd=f16").unwrap().to, "F16");
    assert_eq!(parse_override("name:blk.0.ffn_down=Q6_K").unwrap(), Override { target: "name:blk.0.ffn_down".into(), to: "Q6_K".into() });
    assert_eq!(parse_override("ffn_up=IQ4_NL").unwrap().to, "IQ4_NL");
    assert_eq!(code(parse_override("output").unwrap_err()), "err_quant_override_format");
    assert_eq!(code(parse_override("nothing=Q8_0").unwrap_err()), "err_quant_override_target");
    assert_eq!(code(parse_override("name:=Q8_0").unwrap_err()), "err_quant_override_target");
    assert_eq!(code(parse_override("output=Q9_9").unwrap_err()), "err_quant_override_type");
    assert_eq!(code(parse_override("output=IQ4_XS").unwrap_err()), "err_quant_override_type", "a format this quantizer cannot make");
    assert_eq!(code(parse_override("output=BF16").unwrap_err()), "err_quant_override_type");
    for t in OVERRIDE_TARGETS {
        parse_override(&format!("{t}=Q8_0")).unwrap();
    }
    let ps = presets();
    let ids: Vec<&str> = ps.iter().map(|p| p.0).collect();
    assert!(ids.contains(&"keep_output_embd_q8") && ids.contains(&"more_bits_sensitive"));
    for (_, label, list) in &ps {
        assert!(!label.is_empty() && !list.is_empty());
        for o in list {
            assert_eq!(&parse_override(&format!("{}={}", o.target, o.to)).unwrap(), o, "a preset must be what parse_override gives");
        }
    }
    assert_eq!(render_overrides(&ps[0].2), "output=Q8_0,token_embd=Q8_0");
    assert_eq!(render_overrides(&[]), "");
}

fn ovr(list: &[&str]) -> Vec<Override> {
    list.iter().map(|s| parse_override(s).unwrap()).collect()
}

#[test]
fn overrides_show_in_the_plan_and_in_the_file() {
    let src = tmp("a33-ovr-src.gguf");
    let out = tmp("a33-ovr-out.gguf");
    rm(&[&out]);
    model(&src, &small());
    let ty = |p: &Plan, n: &str| p.tensors.iter().find(|t| t.name == n).unwrap().clone();
    let base = plan(&src, QType::Q4KM).unwrap();
    assert_eq!(ty(&base, "output.weight").to, "Q6_K");
    let list = ovr(&["output=Q8_0", "token_embd=Q8_0", "ffn_gate=Q6_K", "name:blk.1.attn_q=Q5_K", "attn_q=Q3_K"]);
    let p = plan_with(&src, QType::Q4KM, &list).unwrap();
    assert_eq!(ty(&p, "output.weight").to, "Q8_0");
    assert!(ty(&p, "output.weight").overridden);
    assert_eq!(ty(&p, "token_embd.weight").to, "Q8_0");
    assert_eq!(ty(&p, "blk.2.ffn_gate.weight").to, "Q6_K");
    assert_eq!(ty(&p, "blk.0.attn_q.weight").to, "Q3_K", "a category override");
    assert_eq!(ty(&p, "blk.1.attn_q.weight").to, "Q5_K", "a name override beats a category override");
    assert!(!ty(&p, "blk.0.ffn_up.weight").overridden && ty(&p, "blk.0.ffn_up.weight").to == "Q4_K");
    assert!(p.output_bytes != base.output_bytes);
    assert_eq!(p.provenance.overrides, "output=Q8_0,token_embd=Q8_0,ffn_gate=Q6_K,name:blk.1.attn_q=Q5_K,attn_q=Q3_K");
    // the last override of a kind wins
    let p2 = plan_with(&src, QType::Q4KM, &ovr(&["attn_k=Q8_0", "attn_k=Q5_0"])).unwrap();
    assert_eq!(ty(&p2, "blk.0.attn_k.weight").to, "Q5_0");
    // and the file says the same as the plan, with the exact planned size
    let rep = run(&src, &out, QType::Q4KM, &Options { threads: 2, overrides: list.clone(), ..Default::default() }).unwrap();
    assert_eq!(rep.output_bytes, p.output_bytes);
    let g = Gguf::open(&out).unwrap();
    for t in &p.tensors {
        assert_eq!(Dtype::NAMES[type_of(&g, &t.name) as usize], t.to, "{}", t.name);
    }
    rm(&[&out]);
    // an override to F16 keeps the values of the f16 rounding
    let p3 = plan_with(&src, QType::Q4KM, &ovr(&["output=F16"])).unwrap();
    assert_eq!(ty(&p3, "output.weight").to, "F16");
    run(&src, &out, QType::Q4KM, &Options { overrides: ovr(&["output=F16"]), ..Default::default() }).unwrap();
    let g = Gguf::open(&out).unwrap();
    assert_eq!(type_of(&g, "output.weight"), Dtype::F16);
    let (a, b) = (tensor_floats(&Gguf::open(&src).unwrap(), "output.weight"), tensor_floats(&g, "output.weight"));
    assert!(a.iter().zip(&b).all(|(x, y)| (x - y).abs() <= x.abs() * 1e-3 + 1e-6));
    // a target that matches nothing is a warning, not an error
    let p4 = plan_with(&src, QType::Q4KM, &ovr(&["name:no_such_tensor=Q8_0"])).unwrap();
    assert!(p4.warnings.iter().any(|w| code_of(w).as_deref() == Some("warn_quant_override_unused")), "{:?}", p4.warnings);
    // an override the quantizer cannot make, built by hand, is a coded error
    let bad = vec![Override { target: "output".into(), to: "IQ4_XS".into() }];
    assert_eq!(code(plan_with(&src, QType::Q4KM, &bad).unwrap_err()), "err_quant_override_type");
    // a wrong row length falls back like the rules do: Q6_K on rows of 96 becomes Q8_0
    rm(&[&out, &src]);
    model(&src, &Spec { h: 96, ..small() });
    let p5 = plan_with(&src, QType::Q4KM, &ovr(&["attn_q=Q6_K"])).unwrap();
    let t = ty(&p5, "blk.0.attn_q.weight");
    assert_eq!((t.to.as_str(), t.fallback), ("Q8_0", true));
    rm(&[&src]);
}

#[test]
fn an_overridden_tensor_does_not_advance_the_counters_and_tied_embeddings_follow_the_output_override() {
    let src = tmp("a33-cnt-src.gguf");
    model(&src, &small());
    let ty = |p: &Plan, n: &str| p.tensors.iter().find(|t| t.name == n).unwrap().to.clone();
    // 4 layers, Q4_K_M: attn_v more-bits layers are {2, 3} when counted from 0
    let base = plan(&src, QType::Q4KM).unwrap();
    assert_eq!((ty(&base, "blk.1.attn_v.weight"), ty(&base, "blk.2.attn_v.weight"), ty(&base, "blk.3.attn_v.weight")), ("Q4_K".into(), "Q6_K".into(), "Q6_K".into()));
    // llama-quantize skips the mix rules for a tensor named by --tensor-type, so layer 1 is the FIRST counted: 2 -> Q4_K, 3 -> Q6_K
    let p = plan_with(&src, QType::Q4KM, &ovr(&["name:blk.0.attn_v=Q8_0"])).unwrap();
    assert_eq!(ty(&p, "blk.0.attn_v.weight"), "Q8_0");
    assert_eq!((ty(&p, "blk.1.attn_v.weight"), ty(&p, "blk.2.attn_v.weight"), ty(&p, "blk.3.attn_v.weight")), ("Q4_K".into(), "Q4_K".into(), "Q6_K".into()));
    rm(&[&src]);
    // tied embeddings (no output.weight): token_embd takes the output override unless it has its own
    model(&src, &Spec { with_output: false, ..small() });
    assert_eq!(ty(&plan(&src, QType::Q4KM).unwrap(), "token_embd.weight"), "Q6_K");
    assert_eq!(ty(&plan_with(&src, QType::Q4KM, &ovr(&["output=Q8_0"])).unwrap(), "token_embd.weight"), "Q8_0");
    assert_eq!(ty(&plan_with(&src, QType::Q4KM, &ovr(&["output=Q8_0", "token_embd=Q5_K"])).unwrap(), "token_embd.weight"), "Q5_K");
    rm(&[&src]);
    // with an output matrix the two are independent
    model(&src, &small());
    let p = plan_with(&src, QType::Q4KM, &ovr(&["output=Q8_0"])).unwrap();
    assert_eq!((ty(&p, "output.weight"), ty(&p, "token_embd.weight")), ("Q8_0".into(), "Q4_K".into()));
    rm(&[&src]);
}

#[test]
fn an_importance_matrix_changes_the_plan_for_q4_0() {
    let src = tmp("a33-imrule-src.gguf");
    model(&src, &Spec { layers: 8, ..small() });
    let ty = |p: &Plan, n: &str| p.tensors.iter().find(|t| t.name == n).unwrap().to.clone();
    let plain = plan_full(&src, QType::Q4_0, &[], None).unwrap();
    let with = plan_full(&src, QType::Q4_0, &[], Some("m.imatrix.gguf")).unwrap();
    assert_eq!(ty(&plain, "blk.0.ffn_down.weight"), "Q4_0");
    assert_eq!(ty(&with, "blk.0.ffn_down.weight"), "Q4_1", "8 layers: the first n/8 = 1 layer");
    assert_eq!(ty(&with, "blk.1.ffn_down.weight"), "Q4_0");
    assert_ne!(plain.output_bytes, with.output_bytes);
    rm(&[&src]);
}

// ------------------------------------------------------------------------------------------------ imatrix files

fn sample_imatrix() -> Imatrix {
    let mut im = Imatrix { chunks: 40, dataset: "calibration.txt".into(), ..Default::default() };
    im.entries.insert("blk.0.attn_q.weight".into(), Entry { sums: (0..8).map(|i| i as f32 + 0.5).collect(), counts: vec![16] });
    im.entries.insert("blk.0.ffn_up_exps.weight".into(), Entry { sums: (0..12).map(|i| 100.0 + i as f32).collect(), counts: vec![4, 0, 8] });
    im.entries.insert("output.weight".into(), Entry { sums: vec![2.0; 4], counts: vec![2] });
    im
}

#[test]
fn imatrix_gguf_round_trip_and_layout() {
    fn raw_imatrix(kvs: &[Vec<u8>]) -> Vec<u8> {
        let sums: Vec<u8> = [1.0f32, 2.0].iter().flat_map(|f| f.to_le_bytes()).collect();
        let (d1, d2) = (vec![2u64, 1], vec![1u64, 1]);
        let ts = [header::OutTensor { name: "x.in_sum2", dims: &d1, ty: 0, offset: 0 }, header::OutTensor { name: "x.counts", dims: &d2, ty: 0, offset: 32 }];
        let mut b = header::build(3, kvs, &ts, 32);
        b.extend_from_slice(&sums);
        b.resize(b.len() + 24, 0);
        b.extend_from_slice(&3.0f32.to_le_bytes());
        b.resize(b.len() + 28, 0);
        b
    }
    let p = tmp("a33-im.imatrix.gguf");
    rm(&[&p]);
    let im = sample_imatrix();
    imatrix::write_gguf(&p, &im).unwrap();
    assert!(!part_path(&p).exists());
    assert_eq!(imatrix::read(&p).unwrap(), im);
    // the layout llama.cpp reads: the metadata and, per entry, `<name>.in_sum2` [ne0, nexperts] and `<name>.counts` [1, nexperts]
    let bytes = std::fs::read(&p).unwrap();
    let h = header::scan(&bytes, 32).unwrap();
    let keys: Vec<&str> = h.kvs.iter().map(|k| k.key.as_str()).collect();
    for k in ["general.type", "imatrix.datasets", "imatrix.chunk_count", "imatrix.chunk_size", "imatrix.stats_schema"] {
        assert!(keys.contains(&k), "missing {k}");
    }
    let kv = |k: &str| h.kvs.iter().find(|x| x.key == k).unwrap();
    assert_eq!(header::string_value(&bytes, kv("general.type")).as_deref(), Some("imatrix"));
    assert_eq!(header::u32_value(&bytes, kv("imatrix.chunk_count")), Some(40));
    assert_eq!(header::u32_value(&bytes, kv("imatrix.chunk_size")), Some(imatrix::DEFAULT_CHUNK_SIZE));
    assert_eq!(header::string_array(&bytes, kv("imatrix.datasets")), Some(vec!["calibration.txt".to_string()]));
    assert_eq!(header::string_array(&bytes, kv("imatrix.stats_schema")).unwrap().len(), 12);
    let names: Vec<&str> = h.tensors.iter().map(|t| t.name.as_str()).collect();
    assert_eq!(
        names,
        ["blk.0.attn_q.weight.in_sum2", "blk.0.attn_q.weight.counts", "blk.0.ffn_up_exps.weight.in_sum2", "blk.0.ffn_up_exps.weight.counts", "output.weight.in_sum2", "output.weight.counts"],
        "sorted by name, sums before counts"
    );
    let t = |n: &str| h.tensors.iter().find(|t| t.name == n).unwrap();
    assert_eq!(t("blk.0.ffn_up_exps.weight.in_sum2").dims, vec![4, 3]);
    assert_eq!(t("blk.0.ffn_up_exps.weight.counts").dims, vec![1, 3]);
    assert_eq!(t("blk.0.attn_q.weight.in_sum2").dims, vec![8, 1]);
    assert!(h.tensors.iter().all(|t| t.ty == 0 && t.offset % 32 == 0));
    rm(&[&p]);
    // a GGUF matrix without the three metadata entries is refused like llama-quantize does; with them it is read
    let no_meta = raw_imatrix(&[]);
    assert_eq!(code(imatrix::parse_bytes(&no_meta).unwrap_err()), "err_imatrix_invalid");
    let meta = [header::kv_arr_str(imatrix::KEY_DATASETS, &[]), header::kv_u32(imatrix::KEY_CHUNK_COUNT, 5), header::kv_u32(imatrix::KEY_CHUNK_SIZE, 512)];
    let ok = imatrix::parse_bytes(&raw_imatrix(&meta)).unwrap();
    assert_eq!(ok.chunks, 5);
    assert_eq!(ok.entries["x"], Entry { sums: vec![1.0, 2.0], counts: vec![3] });
    // the entries without data are skipped, an empty matrix is an error
    let mut empty = Imatrix::default();
    empty.entries.insert("x".into(), Entry::default());
    assert_eq!(code(imatrix::write_gguf(&p, &empty).unwrap_err()), "err_imatrix_invalid");
    let mut odd = Imatrix::default();
    odd.entries.insert("x".into(), Entry { sums: vec![1.0; 5], counts: vec![1, 1] });
    assert_eq!(code(imatrix::write_gguf(&p, &odd).unwrap_err()), "err_imatrix_invalid");
    assert!(!p.exists());
}

#[test]
fn imatrix_values_divide_by_the_counts() {
    let im = sample_imatrix();
    assert_eq!(im.values_of("blk.0.attn_q.weight").unwrap(), (0..8).map(|i| (i as f32 + 0.5) / 16.0).collect::<Vec<f32>>());
    // an expert that saw nothing gets weights of 1 (llama-quantize)
    let v = im.values_of("blk.0.ffn_up_exps.weight").unwrap();
    assert_eq!(&v[..4], &[25.0, 25.25, 25.5, 25.75]);
    assert_eq!(&v[4..8], &[1.0; 4]);
    assert_eq!(&v[8..], &[108.0 / 8.0, 109.0 / 8.0, 110.0 / 8.0, 111.0 / 8.0]);
    assert!(im.values_of("missing").is_none());
    assert!(Entry::default() == Entry { sums: vec![], counts: vec![] });
    assert!(im.check_finite().is_ok());
    let mut bad = sample_imatrix();
    bad.entries.get_mut("output.weight").unwrap().sums[1] = f32::INFINITY;
    assert_eq!(code(bad.check_finite().unwrap_err()), "err_imatrix_nonfinite");
}

/// The legacy `.dat` of llama-imatrix, written byte by byte here (not through `write_gguf`).
fn legacy_bytes(entries: &[(&str, i32, Vec<f32>)], tail: Option<(i32, &str)>) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend_from_slice(&(entries.len() as i32).to_le_bytes());
    for (name, ncall, vals) in entries {
        b.extend_from_slice(&(name.len() as i32).to_le_bytes());
        b.extend_from_slice(name.as_bytes());
        b.extend_from_slice(&ncall.to_le_bytes());
        b.extend_from_slice(&(vals.len() as i32).to_le_bytes());
        for v in vals {
            b.extend_from_slice(&v.to_le_bytes());
        }
    }
    if let Some((chunks, ds)) = tail {
        b.extend_from_slice(&chunks.to_le_bytes());
        b.extend_from_slice(&(ds.len() as i32).to_le_bytes());
        b.extend_from_slice(ds.as_bytes());
    }
    b
}

#[test]
fn imatrix_legacy_dat_is_read() {
    let p = tmp("a33-legacy.dat");
    std::fs::write(&p, legacy_bytes(&[("blk.1.ffn_down.weight", 4, vec![8.0, 4.0, 2.0, 1.0]), ("output.weight", 0, vec![3.0, 6.0])], Some((12, "wiki.txt")))).unwrap();
    let im = imatrix::read(&p).unwrap();
    assert_eq!((im.chunks, im.dataset.as_str()), (12, "wiki.txt"));
    assert_eq!(im.entries.len(), 2);
    // ncall = 4: the values are the stored numbers divided by 4; ncall = 0: the numbers as they are (llama-quantize)
    assert_eq!(im.values_of("blk.1.ffn_down.weight").unwrap(), vec![2.0, 1.0, 0.5, 0.25]);
    assert_eq!(im.values_of("output.weight").unwrap(), vec![3.0, 6.0]);
    // the trailing part is optional
    std::fs::write(&p, legacy_bytes(&[("a.weight", 2, vec![1.0, 2.0])], None)).unwrap();
    let im = imatrix::read(&p).unwrap();
    assert_eq!((im.chunks, im.dataset.as_str()), (0, ""));
    assert_eq!(im.values_of("a.weight").unwrap(), vec![0.5, 1.0]);
    // damaged files are errors, never panics
    let good = legacy_bytes(&[("a.weight", 2, vec![1.0, 2.0])], Some((1, "x")));
    for cut in [0usize, 3, 4, 9, 20, 27] {
        let e = imatrix::parse_bytes(&good[..cut]);
        assert!(e.is_err(), "cut at {cut}");
    }
    std::fs::write(&p, 0i32.to_le_bytes()).unwrap();
    assert_eq!(code(imatrix::read(&p).unwrap_err()), "err_imatrix_invalid", "no entries");
    std::fs::write(&p, b"this is not an importance matrix at all").unwrap();
    assert!(imatrix::read(&p).is_err());
    assert_eq!(code(imatrix::read(&tmp("a33-no-such-file.dat")).unwrap_err()), "err_imatrix_read");
    // a GGUF file that is not an importance matrix (no imatrix metadata) is refused
    let q = tmp("a33-notim.gguf");
    synthetic(&q, 1, 256, 512, true);
    assert_eq!(code(imatrix::read(&q).unwrap_err()), "err_imatrix_invalid");
    rm(&[&p, &q]);
}

// ------------------------------------------------------------------------------------------------ provenance

#[test]
fn provenance_round_trip_and_chain() {
    let src = tmp("a33-prov-src.gguf");
    let a = tmp("a33-prov-a.gguf");
    let b = tmp("a33-prov-b.gguf");
    rm(&[&a, &b]);
    model(&src, &small());
    assert_eq!(provenance(&src), None, "a float model made elsewhere has none");
    let list = ovr(&["output=Q8_0", "token_embd=Q8_0"]);
    let im = Arc::new(full_imatrix(&src));
    let pl = plan_full(&src, QType::Q4KM, &list, Some("wiki.imatrix.gguf")).unwrap();
    run(&src, &a, QType::Q4KM, &Options { overrides: list, imatrix: Some(im), imatrix_name: "wiki.imatrix.gguf".into(), source_name: "My-Model-F16.gguf".into(), ..Default::default() }).unwrap();
    let p = provenance(&a).expect("the file says where it came from");
    assert_eq!(p.by, format!("Buriti {}", env!("CARGO_PKG_VERSION")));
    assert_eq!((p.from.as_str(), p.qtype.as_str(), p.imatrix.as_str()), ("My-Model-F16.gguf", "Q4_K_M", "wiki.imatrix.gguf"));
    assert_eq!(p.overrides, "output=Q8_0,token_embd=Q8_0");
    assert!(!p.requantized);
    assert_eq!(pl.provenance.qtype, "Q4_K_M");
    // the plan's size is exact when the run is told the same names
    rm(&[&a]);
    let exact = plan_full(&src, QType::Q4KM, &[], None).unwrap();
    let rep = run(&src, &a, QType::Q4KM, &Options::default()).unwrap();
    assert_eq!(rep.output_bytes, exact.output_bytes);
    let p = provenance(&a).unwrap();
    let src_name = src.file_name().unwrap().to_string_lossy().into_owned();
    assert_eq!((p.from.as_str(), p.imatrix.as_str(), p.overrides.as_str()), (src_name.as_str(), "", ""), "the default source name is the file name");
    // converting a Buriti-made file again: the flag, the new source, and the six keys exactly once
    let rep2 = run(&a, &b, QType::Q8_0, &Options { allow_requantize: true, ..Default::default() }).unwrap();
    assert_eq!(rep2.output_bytes, std::fs::metadata(&b).unwrap().len());
    let pb = provenance(&b).unwrap();
    assert!(pb.requantized, "the source was already quantized");
    assert_eq!(pb.qtype, "Q8_0");
    assert!(pb.from.ends_with("a33-prov-a.gguf"), "{}", pb.from);
    let bytes = std::fs::read(&b).unwrap();
    let h = header::scan(&bytes, 32).unwrap();
    assert_eq!(h.kvs.iter().filter(|k| k.key.starts_with("buriti.quantized_")).count(), 6);
    // a file that is not a GGUF, or does not exist
    let junk = tmp("a33-prov-junk.bin");
    std::fs::write(&junk, vec![7u8; 5000]).unwrap();
    assert_eq!(provenance(&junk), None);
    assert_eq!(provenance(&tmp("a33-prov-missing.gguf")), None);
    rm(&[&src, &a, &b, &junk]);
}

#[test]
fn provenance_is_found_behind_a_large_header() {
    // a tokenizer array of ~2 MB puts the keys of this module far beyond the first megabyte of the file
    let src = tmp("a33-prov-big-src.gguf");
    let out = tmp("a33-prov-big-out.gguf");
    rm(&[&out]);
    model(&src, &Spec { layers: 1, tokens: 200_000, ..small() });
    assert!(std::fs::metadata(&src).unwrap().len() > 2_000_000);
    run(&src, &out, QType::Q4_0, &Options::default()).unwrap();
    let p = provenance(&out).expect("the keys after a header of megabytes");
    assert_eq!(p.qtype, "Q4_0");
    rm(&[&src, &out]);
}

#[test]
fn convert_job_size_estimate_uses_the_bits_of_every_type() {
    // the estimate of the conversion dialog must know every type (a match without a branch would not compile; this checks values)
    for q in QType::ALL {
        let b = q.approx_bpw();
        assert!((1.5..=8.6).contains(&b), "{}", q.name());
    }
    assert!(QType::Q2K.approx_bpw() < QType::Q3KM.approx_bpw() && QType::Q3KM.approx_bpw() < QType::Q4KM.approx_bpw() && QType::Q4KM.approx_bpw() < QType::Q8_0.approx_bpw());
}
