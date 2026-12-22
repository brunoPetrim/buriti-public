//! Tests of the quantizer (D123). The fast ones need no model; the `#[ignore]`d ones read real files named by
//! environment variables (see each test).

use std::{
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc,
    },
};

use super::*;
use crate::native::{gguf::Gguf, quant::dequant_block};

// ------------------------------------------------------------------------------------------------ helpers

pub(super) struct Rng(pub(super) u64);
impl Rng {
    pub(super) fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        self.0 >> 33
    }
    /// roughly Gaussian (sum of 4 uniforms), sd about 0.58 * scale
    pub(super) fn gauss(&mut self, scale: f32) -> f32 {
        let mut s = 0.0;
        for _ in 0..4 {
            s += (self.next() % 20001) as f32 / 10000.0 - 1.0;
        }
        s * scale
    }
}

pub(super) fn tmp(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join("buriti-quant-tests");
    std::fs::create_dir_all(&d).unwrap();
    d.join(format!("{}-{}", std::process::id(), name))
}

pub(super) fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}
pub(super) fn kv_str(k: &str, v: &str) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, k);
    e.extend_from_slice(&8u32.to_le_bytes());
    put_str(&mut e, v);
    e
}
pub(super) fn kv_raw(k: &str, ty: u32, v: &[u8]) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, k);
    e.extend_from_slice(&ty.to_le_bytes());
    e.extend_from_slice(v);
    e
}
pub(super) fn kv_arr_str(k: &str, items: &[&str]) -> Vec<u8> {
    let mut e = Vec::new();
    put_str(&mut e, k);
    e.extend_from_slice(&9u32.to_le_bytes());
    e.extend_from_slice(&8u32.to_le_bytes());
    e.extend_from_slice(&(items.len() as u64).to_le_bytes());
    for s in items {
        put_str(&mut e, s);
    }
    e
}

pub(super) struct T {
    pub(super) name: String,
    pub(super) dims: Vec<u64>,
    pub(super) ty: u32,
    pub(super) data: Vec<u8>,
}

pub(super) fn f32_tensor(rng: &mut Rng, name: &str, dims: &[u64], scale: f32) -> T {
    let n: u64 = dims.iter().product();
    let mut data = Vec::new();
    for _ in 0..n {
        data.extend_from_slice(&rng.gauss(scale).to_le_bytes());
    }
    T { name: name.into(), dims: dims.to_vec(), ty: 0, data }
}

pub(super) fn write_gguf(path: &Path, kvs: &[Vec<u8>], tensors: &[T], align: usize) {
    let mut offs = Vec::new();
    let mut o = 0u64;
    for t in tensors {
        offs.push(o);
        o += pad_to(t.data.len() as u64, align);
    }
    let out: Vec<header::OutTensor> = tensors.iter().zip(&offs).map(|(t, o)| header::OutTensor { name: &t.name, dims: &t.dims, ty: t.ty, offset: *o }).collect();
    let mut bytes = header::build(3, kvs, &out, align);
    for t in tensors {
        bytes.extend_from_slice(&t.data);
        bytes.resize(bytes.len() + (pad_to(t.data.len() as u64, align) as usize - t.data.len()), 0);
    }
    std::fs::write(path, bytes).unwrap();
}

/// A small llama-like model: `layers` blocks, hidden `h`, ffn `f`.
pub(super) fn synthetic(path: &Path, layers: usize, h: u64, f: u64, with_output: bool) {
    let mut rng = Rng(7);
    let mut kvs = vec![
        kv_str("general.architecture", "llama"),
        kv_raw("llama.block_count", 4, &(layers as u32).to_le_bytes()),
        kv_raw("llama.attention.head_count", 4, &4u32.to_le_bytes()),
        kv_raw("llama.attention.head_count_kv", 4, &4u32.to_le_bytes()),
        kv_raw("general.file_type", 4, &1u32.to_le_bytes()),
        kv_raw("some.u8", 0, &[200]),
        kv_raw("some.i16", 3, &(-5i16).to_le_bytes()),
        kv_raw("some.f32", 6, &1.5f32.to_le_bytes()),
        kv_raw("some.bool", 7, &[1]),
        kv_raw("some.u64", 10, &u64::MAX.to_le_bytes()),
        kv_arr_str("tokenizer.ggml.tokens", &["a", "bb", "ccc"]),
    ];
    kvs.push(kv_raw("some.f64", 12, &2.25f64.to_le_bytes()));
    let mut ts = vec![f32_tensor(&mut rng, "token_embd.weight", &[h, 32], 0.5)];
    ts.push(T { name: "output_norm.weight".into(), dims: vec![h], ty: 0, data: (0..h).flat_map(|_| 1.0f32.to_le_bytes()).collect() });
    if with_output {
        ts.push(f32_tensor(&mut rng, "output.weight", &[h, 32], 0.5));
    }
    for l in 0..layers {
        for (n, d) in [("attn_q", [h, h]), ("attn_k", [h, h / 2]), ("attn_v", [h, h / 2]), ("attn_output", [h, h]), ("ffn_gate", [h, f]), ("ffn_up", [h, f]), ("ffn_down", [f, h])] {
            ts.push(f32_tensor(&mut rng, &format!("blk.{l}.{n}.weight"), &d, 0.3));
        }
        ts.push(T { name: format!("blk.{l}.attn_norm.weight"), dims: vec![h], ty: 0, data: (0..h).flat_map(|_| 1.0f32.to_le_bytes()).collect() });
    }
    write_gguf(path, &kvs, &ts, 32);
}

pub(super) fn tensor_floats(g: &Gguf, name: &str) -> Vec<f32> {
    let info = &g.tensors[name];
    let dt = Gguf::dtype_of(info).unwrap();
    let ne0 = info.dims[0];
    let n: usize = info.dims.iter().product();
    let rs = kernels::row_size(dt, ne0);
    let mut out = vec![0f32; n];
    for r in 0..n / ne0 {
        let off = info.offset + r * rs;
        dequant_row(dt, &g.mmap[off..off + rs], &mut out[r * ne0..(r + 1) * ne0]);
    }
    out
}

pub(super) fn rms(a: &[f32]) -> f64 {
    (a.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}
pub(super) fn rmse(a: &[f32], b: &[f32]) -> f64 {
    (a.iter().zip(b).map(|(x, y)| ((*x - *y) as f64).powi(2)).sum::<f64>() / a.len() as f64).sqrt()
}

pub(super) fn dequant_all(d: Dtype, bytes: &[u8]) -> Vec<f32> {
    let (be, bb) = d.block();
    let mut out = vec![0f32; bytes.len() / bb * be];
    for (b, o) in bytes.chunks_exact(bb).zip(out.chunks_exact_mut(be)) {
        dequant_block(d, b, o);
    }
    out
}

pub(super) fn quant(d: Dtype, x: &[f32]) -> Vec<u8> {
    let mut out = vec![0u8; kernels::row_size(d, x.len())];
    kernels::quantize_row(d, x, &mut out);
    out
}

pub(super) fn data(n: usize, seed: u64) -> Vec<f32> {
    let mut r = Rng(seed);
    (0..n).map(|_| r.gauss(1.0)).collect()
}

// ------------------------------------------------------------------------------------------------ (a) kernels

pub(super) fn h16(v: f32) -> [u8; 2] {
    crate::native::f16::f32_to_f16(v).to_le_bytes()
}

/// Q8_0 written the plain way (index arithmetic, independent of the optimised loop in kernels.rs).
#[test]
fn q8_0_matches_plain_reference_byte_by_byte() {
    let x = data(32 * 40, 1);
    let got = quant(Dtype::Q8_0, &x);
    for (b, xb) in x.chunks(32).enumerate() {
        let amax = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
        let d = amax / 127.0;
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let blk = &got[b * 34..b * 34 + 34];
        assert_eq!(&blk[..2], &h16(d));
        for j in 0..32 {
            assert_eq!(blk[2 + j] as i8, (xb[j] * id).round() as i8, "block {b} item {j}");
        }
    }
    // round trip: error at most half a step (plus the f16 rounding of the step)
    let y = dequant_all(Dtype::Q8_0, &got);
    for (b, (xb, yb)) in x.chunks(32).zip(y.chunks(32)).enumerate() {
        let amax = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
        for j in 0..32 {
            assert!((xb[j] - yb[j]).abs() <= amax / 127.0 * 0.51 + amax * 1e-3, "block {b}");
        }
    }
}

#[test]
fn q4_0_and_q5_0_match_plain_reference_byte_by_byte() {
    let x = data(32 * 40, 2);
    for (dt, nlev, off) in [(Dtype::Q4_0, 8.0f32, 8.5f32), (Dtype::Q5_0, 16.0, 16.5)] {
        let got = quant(dt, &x);
        let bb = dt.block().1;
        for (b, xb) in x.chunks(32).enumerate() {
            let mut max = 0f32;
            for &v in xb {
                if v.abs() > max.abs() {
                    max = v;
                }
            }
            let d = max / -nlev;
            let id = if d != 0.0 { 1.0 / d } else { 0.0 };
            let blk = &got[b * bb..(b + 1) * bb];
            assert_eq!(&blk[..2], &h16(d));
            // level of element i, then place it by the layout rules
            let lev: Vec<u32> = xb.iter().map(|v| ((((v * id) + off) as i8) as u32).min(2 * nlev as u32 - 1)).collect();
            if dt == Dtype::Q4_0 {
                for j in 0..16 {
                    assert_eq!(blk[2 + j], (lev[j] | (lev[j + 16] << 4)) as u8, "q4_0 block {b} byte {j}");
                }
            } else {
                let qh = u32::from_le_bytes(blk[2..6].try_into().unwrap());
                for i in 0..32 {
                    let low = if i < 16 { blk[6 + i] & 15 } else { blk[6 + i - 16] >> 4 } as u32;
                    let hi = (qh >> i) & 1;
                    assert_eq!(low | (hi << 4), lev[i], "q5_0 block {b} item {i}");
                }
            }
        }
        // round trip: the clamped top level costs at most one step
        let y = dequant_all(dt, &got);
        for (b, (xb, yb)) in x.chunks(32).zip(y.chunks(32)).enumerate() {
            let amax = xb.iter().fold(0f32, |a, v| a.max(v.abs()));
            let step = amax / nlev;
            for j in 0..32 {
                assert!((xb[j] - yb[j]).abs() <= step * 1.02 + amax * 2e-3, "{dt:?} block {b} item {j}: {} vs {}", xb[j], yb[j]);
            }
        }
    }
}

#[test]
fn q5_1_round_trip_and_layout() {
    let x = data(32 * 40, 3);
    let got = quant(Dtype::Q5_1, &x);
    let y = dequant_all(Dtype::Q5_1, &got);
    for (b, (xb, yb)) in x.chunks(32).zip(y.chunks(32)).enumerate() {
        let (mn, mx) = xb.iter().fold((f32::MAX, f32::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        let step = (mx - mn) / 31.0;
        for j in 0..32 {
            assert!((xb[j] - yb[j]).abs() <= step * 0.52 + (mx - mn) * 2e-3, "block {b} item {j}");
        }
    }
}

/// Relative RMS error of each K format on Gaussian data, with the layout checked by the independent decoder in
/// `native::quant` (a bug in the packing gives an error of the order of the signal itself).
#[test]
fn k_quants_error_bounds_on_gaussian_data() {
    let x = data(256 * 64, 4);
    let r = rms(&x);
    let mut prev = f64::MAX;
    for (dt, bound) in [(Dtype::Q4K, 0.14), (Dtype::Q5K, 0.07), (Dtype::Q6K, 0.02)] {
        let y = dequant_all(dt, &quant(dt, &x));
        let e = rmse(&x, &y) / r;
        eprintln!("{dt:?}: relative RMS error {e:.5}");
        assert!(e < bound, "{dt:?} error {e} over {bound}");
        assert!(e < prev, "more bits must mean less error");
        prev = e;
    }
}

/// Data that is exactly on the grid of the format must come back (almost) exactly: this pins the byte layout of
/// scales, minima and the high bits.
#[test]
fn k_quants_recover_grid_data() {
    let mut rng = Rng(9);
    // Q6_K: x = D * sc_j * q, q in [-32, 31], integer sc_j in [1, 128]; element 0 of each group is -32 (the group's
    // extreme, which fixes its scale) and group 0 has sc = 128 (which fixes the super-scale), so the data is exactly on the grid
    let d = 0.004f32;
    let mut x6 = Vec::new();
    for _blk in 0..4 {
        for j in 0..16 {
            let sc: i32 = if j == 0 { 128 } else { (rng.next() % 128) as i32 + 1 };
            for i in 0..16 {
                let q: i32 = if i == 0 { -32 } else { (rng.next() % 64) as i32 - 32 };
                x6.push(d * sc as f32 * q as f32);
            }
        }
    }
    let y = dequant_all(Dtype::Q6K, &quant(Dtype::Q6K, &x6));
    let amax = x6.iter().fold(0f32, |a, v| a.max(v.abs()));
    let worst = x6.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
    eprintln!("Q6_K grid data: worst error {worst:e} (amax {amax})");
    assert!(worst <= amax * 0.01, "Q6_K layout or scales wrong: {worst} vs {amax}");

    // Q4_K / Q5_K: x = dd * sc_j * q - dm * m_j with integer sc_j, m_j in [0, 63]
    for (dt, qmax) in [(Dtype::Q4K, 15u64), (Dtype::Q5K, 31)] {
        let (dd, dm) = (0.002f32, 0.003f32);
        let mut x = Vec::new();
        for _blk in 0..4 {
            for j in 0..8 {
                let sc = if j == 0 { 63 } else { rng.next() % 64 } as f32;
                let mn = if j == 1 { 63 } else { rng.next() % 64 } as f32;
                for i in 0..32 {
                    // elements 0 and 1 are the group's maximum and minimum level, which fix its scale and minimum
                    let q = if i == 0 { qmax } else if i == 1 { 0 } else { rng.next() % (qmax + 1) } as f32;
                    x.push(dd * sc * q - dm * mn);
                }
            }
        }
        let y = dequant_all(dt, &quant(dt, &x));
        let (lo, hi) = x.iter().fold((f32::MAX, f32::MIN), |a, v| (a.0.min(*v), a.1.max(*v)));
        let worst = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        eprintln!("{dt:?} grid data: worst error {worst:e} (range {})", hi - lo);
        assert!(worst <= (hi - lo) * 0.01,"{dt:?} layout or scales wrong: {worst} vs {}", hi - lo);
    }
}

#[test]
fn all_zero_and_constant_blocks_do_not_break() {
    for dt in [Dtype::Q8_0, Dtype::Q4_0, Dtype::Q5_0, Dtype::Q5_1, Dtype::Q4K, Dtype::Q5K, Dtype::Q6K, Dtype::Q4_1, Dtype::Q2K, Dtype::Q3K, Dtype::IQ4NL] {
        let be = dt.block().0;
        let z = vec![0f32; be * 2];
        assert!(dequant_all(dt, &quant(dt, &z)).iter().all(|v| *v == 0.0), "{dt:?} zeros");
        let c = vec![0.75f32; be * 2];
        let y = dequant_all(dt, &quant(dt, &c));
        assert!(y.iter().all(|v| (v - 0.75).abs() < 0.06), "{dt:?} constant: {:?}", &y[..4]);
    }
}

// ------------------------------------------------------------------------------------------------ rules

#[test]
fn mix_rules_follow_llama_cpp() {
    // 12 layers: use_more_bits = i < 1 || i >= 10 || (i - 1) % 3 == 2  ->  {0, 3, 6, 9, 10, 11}
    let more: Vec<usize> = (0..12).filter(|&i| i < 12 / 8 || i >= 7 * 12 / 8 || (i - 12 / 8) % 3 == 2).collect();
    assert_eq!(more, vec![0, 3, 6, 9, 10, 11]);
    let hp = rules::Hparams { arch: "llama".into(), n_layer: 12, n_expert: 0, is_70b: false, n_gqa: 1 };
    for (q, base) in [(QType::Q4KM, Dtype::Q4K), (QType::Q5KM, Dtype::Q5K)] {
        let mut st = rules::State { n_attention_wv: 12, i_attention_wv: 0, i_ffn_down: 0, has_tied_embeddings: false, has_imatrix: false, i_ffn_gate: 0, i_ffn_up: 0 };
        for l in 0..12usize {
            let want = if more.contains(&l) { Dtype::Q6K } else { base };
            let v = rules::select(q, &format!("blk.{l}.attn_v.weight"), 256, rules::Cat::AttnV, &hp, &mut st).unwrap();
            assert_eq!(v, want, "{q:?} attn_v layer {l}");
        }
        for l in 0..12usize {
            let want = if more.contains(&l) { Dtype::Q6K } else { base };
            let v = rules::select(q, &format!("blk.{l}.ffn_down.weight"), 256, rules::Cat::FfnDown, &hp, &mut st).unwrap();
            assert_eq!(v, want, "{q:?} ffn_down layer {l}");
        }
        let mut st = rules::State { n_attention_wv: 12, i_attention_wv: 0, i_ffn_down: 0, has_tied_embeddings: false, has_imatrix: false, i_ffn_gate: 0, i_ffn_up: 0 };
        assert_eq!(rules::select(q, "blk.0.attn_q.weight", 256, rules::Cat::AttnQ, &hp, &mut st).unwrap(), base);
        assert_eq!(rules::select(q, "output.weight", 256, rules::Cat::Output, &hp, &mut st).unwrap(), Dtype::Q6K);
        assert_eq!(rules::select(q, "output.weight", 100 * 32, rules::Cat::Output, &hp, &mut st).unwrap(), Dtype::Q8_0, "row not a multiple of 256");
        let mut tied = rules::State { n_attention_wv: 12, i_attention_wv: 0, i_ffn_down: 0, has_tied_embeddings: true, has_imatrix: false, i_ffn_gate: 0, i_ffn_up: 0 };
        assert_eq!(rules::select(q, "token_embd.weight", 256, rules::Cat::TokenEmbd, &hp, &mut tied).unwrap(), Dtype::Q6K);
        assert_eq!(rules::select(q, "token_embd.weight", 256, rules::Cat::TokenEmbd, &hp, &mut st).unwrap(), base);
    }
    // plain types: only the output goes to Q6_K
    let mut st = rules::State { n_attention_wv: 12, i_attention_wv: 0, i_ffn_down: 0, has_tied_embeddings: false, has_imatrix: false, i_ffn_gate: 0, i_ffn_up: 0 };
    assert_eq!(rules::select(QType::Q4_0, "blk.0.attn_v.weight", 256, rules::Cat::AttnV, &hp, &mut st).unwrap(), Dtype::Q4_0);
    assert_eq!(rules::select(QType::Q4_0, "output.weight", 256, rules::Cat::Output, &hp, &mut st).unwrap(), Dtype::Q6K);
    assert_eq!(rules::select(QType::Q8_0, "output.weight", 256, rules::Cat::Output, &hp, &mut st).unwrap(), Dtype::Q8_0);
    // fallbacks
    assert_eq!(rules::fallback(Dtype::Q4K, 960), (Dtype::Q5_0, true));
    assert_eq!(rules::fallback(Dtype::Q5K, 960), (Dtype::Q5_1, true));
    assert_eq!(rules::fallback(Dtype::Q6K, 960), (Dtype::Q8_0, true));
    assert_eq!(rules::fallback(Dtype::Q4K, 512), (Dtype::Q4K, false));
    assert_eq!(rules::fallback(Dtype::Q4_0, 40), (Dtype::F16, true));
    assert_eq!(rules::fallback(Dtype::Q4K, 40), (Dtype::F16, true));
}

#[test]
fn which_tensors_are_quantized() {
    assert!(rules::allows_quantization("blk.0.attn_q.weight", 2));
    assert!(rules::allows_quantization("token_embd.weight", 2));
    assert!(!rules::allows_quantization("blk.0.attn_norm.weight", 1), "1-D");
    assert!(!rules::allows_quantization("blk.0.attn_norm.weight", 2), "norm");
    assert!(!rules::allows_quantization("blk.0.attn_q.bias", 2), "bias");
    assert!(!rules::allows_quantization("blk.0.ffn_gate_inp.weight", 2), "router");
    assert!(!rules::allows_quantization("position_embd.weight", 2));
    assert!(!rules::allows_quantization("v.patch_embd.weight", 4));
    assert_eq!(rules::layer_of("blk.12.attn_q.weight"), 12);
    assert_eq!(rules::layer_of("output.weight"), -1);
}

// ------------------------------------------------------------------------------------------------ (b) rewriter

#[test]
fn rewrites_a_gguf_and_it_reloads() {
    let src = tmp("syn-src.gguf");
    let out = tmp("syn-out.gguf");
    let _ = std::fs::remove_file(&out);
    synthetic(&src, 4, 256, 512, true);
    let pl = plan(&src, QType::Q4KM).unwrap();
    assert_eq!(pl.fallbacks, 0);
    let rep = run(&src, &out, QType::Q4KM, &Options { threads: 2, ..Default::default() }).unwrap();
    assert!(!part_path(&out).exists(), "the .part file must be gone");
    assert_eq!(rep.output_bytes, std::fs::metadata(&out).unwrap().len());
    assert_eq!(rep.output_bytes, pl.output_bytes, "plan size is exact");
    assert!(rep.output_bytes < std::fs::metadata(&src).unwrap().len() / 3);

    let g = Gguf::open(&out).unwrap();
    let gs = Gguf::open(&src).unwrap();
    assert_eq!(g.meta.get("general.file_type").unwrap().as_u64(), Some(15));
    assert_eq!(g.meta.get("general.quantization_version").unwrap().as_u64(), Some(2));
    // metadata that must not change, byte for byte (types and widths included)
    let (ha, hb) = (header::scan(&gs.mmap, 32).unwrap(), header::scan(&g.mmap, 32).unwrap());
    for kv in &ha.kvs {
        if kv.key == "general.file_type" {
            continue;
        }
        let other = hb.kvs.iter().find(|k| k.key == kv.key).unwrap_or_else(|| panic!("missing {}", kv.key));
        assert_eq!(gs.mmap[kv.start..kv.end], g.mmap[other.start..other.end], "{}", kv.key);
    }
    assert_eq!(hb.tensors.len(), ha.tensors.len());
    // types, shapes, offsets
    let want = |name: &str| -> Dtype {
        if name.contains("norm") {
            Dtype::F32
        } else if name == "output.weight" {
            Dtype::Q6K
        } else if name == "token_embd.weight" {
            Dtype::Q4K // not tied: the output tensor exists
        } else if name.contains("attn_v") {
            // layers 0 and 3 of 4 (n/8 = 0; (i-0)%3==2 -> 2; i >= 3 -> 3): more bits for 2 and 3
            if name.contains("blk.2.") || name.contains("blk.3.") {
                Dtype::Q6K
            } else {
                Dtype::Q4K
            }
        } else if name.contains("ffn_down") {
            if name.contains("blk.2.") || name.contains("blk.3.") {
                Dtype::Q6K
            } else {
                Dtype::Q4K
            }
        } else {
            Dtype::Q4K
        }
    };
    let mut prev_end = 0usize;
    for t in &hb.tensors {
        let info = &g.tensors[&t.name];
        let dt = Gguf::dtype_of(info).unwrap();
        assert_eq!(dt, want(&t.name), "{}", t.name);
        let so = &gs.tensors[&t.name];
        assert_eq!(info.dims, so.dims, "{}", t.name);
        assert_eq!(info.offset % 32, 0);
        assert!(info.offset >= prev_end);
        let n: usize = info.dims.iter().product();
        prev_end = info.offset + kernels::row_size(dt, info.dims[0]) * (n / info.dims[0]);
        assert!(prev_end <= g.mmap.len());
        // content: the dequantized tensor is close to the source; untouched tensors are identical
        let a = tensor_floats(&gs, &t.name);
        let b = tensor_floats(&g, &t.name);
        if dt == Dtype::F32 {
            assert_eq!(a, b, "{}", t.name);
        } else {
            let e = rmse(&a, &b) / rms(&a);
            assert!(e < if dt == Dtype::Q6K { 0.02 } else { 0.14 }, "{}: {e}", t.name);
        }
    }
    let _ = (std::fs::remove_file(&src), std::fs::remove_file(&out));
}

#[test]
fn threads_and_slabs_do_not_change_the_bytes() {
    let src = tmp("thr-src.gguf");
    synthetic(&src, 3, 256, 512, false);
    let mut files = Vec::new();
    for (i, (threads, slab)) in [(1usize, 0usize), (3, 1000), (7, 300)].into_iter().enumerate() {
        let out = tmp(&format!("thr-out{i}.gguf"));
        let _ = std::fs::remove_file(&out);
        run(&src, &out, QType::Q5KM, &Options { threads, slab_elems: slab, ..Default::default() }).unwrap();
        files.push(std::fs::read(&out).unwrap());
        let _ = std::fs::remove_file(&out);
    }
    assert!(files[0] == files[1] && files[0] == files[2]);
    let _ = std::fs::remove_file(&src);
}

#[test]
fn refusals_cancel_and_cleanup() {
    let src = tmp("ref-src.gguf");
    let out = tmp("ref-out.gguf");
    let _ = std::fs::remove_file(&out);
    synthetic(&src, 2, 256, 512, true);
    let code = |e: String| crate::errcode::code_of(&e).unwrap_or(e);
    // input == output (also through a different spelling of the path)
    let alias = src.parent().unwrap().join(".").join(src.file_name().unwrap());
    assert_eq!(code(run(&src, &src, QType::Q8_0, &Options::default()).unwrap_err()), "err_quant_same_file");
    assert_eq!(code(run(&src, &alias, QType::Q8_0, &Options::default()).unwrap_err()), "err_quant_same_file");
    assert!(src.exists());
    // the output exists
    std::fs::write(&out, b"x").unwrap();
    assert_eq!(code(run(&src, &out, QType::Q8_0, &Options::default()).unwrap_err()), "err_quant_output_exists");
    assert_eq!(std::fs::read(&out).unwrap(), b"x", "an existing file is left alone");
    std::fs::remove_file(&out).unwrap();
    // cancel from the progress callback, after the first tensor: no .part and no output
    let cancel = Arc::new(AtomicBool::new(false));
    let calls = Arc::new(AtomicUsize::new(0));
    let (c2, n2) = (cancel.clone(), calls.clone());
    let (part2, saw_part2) = (part_path(&out), Arc::new(AtomicBool::new(false)));
    let saw3 = saw_part2.clone();
    let o = Options {
        threads: 2,
        cancel: cancel.clone(),
        slab_elems: 2048,
        progress: Some(Arc::new(move |p: Progress| {
            n2.fetch_add(1, Ordering::Relaxed);
            if p.tensor == 2 && part2.exists() {
                saw3.store(true, Ordering::Relaxed);
            }
            if p.tensor >= 3 {
                c2.store(true, Ordering::Relaxed);
            }
        })),
        ..Default::default()
    };
    // the .part must exist while running: check from inside the callback of tensor 2
    assert_eq!(code(run(&src, &out, QType::Q8_0, &o).unwrap_err()), "err_quant_cancelled");
    assert!(calls.load(Ordering::Relaxed) >= 3);
    assert!(saw_part2.load(Ordering::Relaxed), "the .part file exists while the run is in progress");
    assert!(!out.exists() && !part_path(&out).exists());
    // pre-cancelled
    let o = Options { cancel: Arc::new(AtomicBool::new(true)), ..Default::default() };
    assert_eq!(code(run(&src, &out, QType::Q8_0, &o).unwrap_err()), "err_quant_cancelled");
    assert!(!out.exists() && !part_path(&out).exists());
    // requantize: refused unless allowed; same type is "nothing to do"
    run(&src, &out, QType::Q8_0, &Options::default()).unwrap();
    let out2 = tmp("ref-out2.gguf");
    let _ = std::fs::remove_file(&out2);
    assert_eq!(code(run(&out, &out2, QType::Q4_0, &Options::default()).unwrap_err()), "err_quant_already_quantized");
    assert!(!out2.exists());
    assert_eq!(code(run(&out, &out2, QType::Q8_0, &Options { allow_requantize: true, ..Default::default() }).unwrap_err()), "err_quant_nothing_to_do");
    run(&out, &out2, QType::Q4_0, &Options { allow_requantize: true, ..Default::default() }).unwrap();
    assert!(plan(&out, QType::Q4_0).unwrap().needs_requantize);
    // a truncated source is an error, not a panic, and leaves nothing behind
    let cut = tmp("ref-cut.gguf");
    let bytes = std::fs::read(&src).unwrap();
    std::fs::write(&cut, &bytes[..bytes.len() - 100]).unwrap();
    let out3 = tmp("ref-out3.gguf");
    assert_eq!(code(run(&cut, &out3, QType::Q8_0, &Options::default()).unwrap_err()), "err_quant_bad_input");
    assert!(!out3.exists() && !part_path(&out3).exists());
    for p in [&src, &out, &out2, &cut] {
        let _ = std::fs::remove_file(p);
    }
}

#[test]
fn fallback_when_rows_do_not_fit() {
    // hidden 96 = 3 blocks of 32 but not a multiple of 256: Q4_K -> Q5_0, Q6_K -> Q8_0, like llama-quantize
    let src = tmp("fb-src.gguf");
    let out = tmp("fb-out.gguf");
    let _ = std::fs::remove_file(&out);
    synthetic(&src, 2, 96, 512, true);
    let pl = plan(&src, QType::Q4KM).unwrap();
    assert!(pl.fallbacks > 0 && !pl.warnings.is_empty());
    let ty = |n: &str| pl.tensors.iter().find(|t| t.name == n).unwrap().to.clone();
    assert_eq!(ty("blk.0.attn_q.weight"), "Q5_0");
    assert_eq!(ty("output.weight"), "Q8_0");
    assert_eq!(ty("blk.0.ffn_down.weight"), "Q4_K", "ffn_down rows (512) fit; layer 0 of 2 is not a more-bits layer");
    assert_eq!(ty("blk.1.ffn_down.weight"), "Q6_K", "layer 1 of 2: i >= 7*n/8");
    run(&src, &out, QType::Q4KM, &Options::default()).unwrap();
    let g = Gguf::open(&out).unwrap();
    assert_eq!(Gguf::dtype_of(&g.tensors["blk.0.attn_q.weight"]).unwrap(), Dtype::Q5_0);
    let _ = (std::fs::remove_file(&src), std::fs::remove_file(&out));
}

// ------------------------------------------------------------------------------------------------ (d) against llama-quantize

/// Compares the output of this module with a file made by `llama-quantize` (tag b12606, no importance matrix).
/// `BURITI_QUANT_SRC` = the float source, `BURITI_QUANT_REF` = the reference (its `general.file_type` says which format
/// to make; or set `BURITI_QUANT_TYPE`). Prints, per tensor, whether the bytes are identical and, if not, how large the
/// difference is; fails listing the first differing tensor.
/// `cargo test quant_matches_reference -- --ignored --nocapture`
#[test]
#[ignore]
fn quant_matches_reference() {
    let srcp = PathBuf::from(std::env::var("BURITI_QUANT_SRC").expect("set BURITI_QUANT_SRC"));
    let refp = PathBuf::from(std::env::var("BURITI_QUANT_REF").expect("set BURITI_QUANT_REF"));
    let r = Gguf::open(&refp).unwrap();
    let q = match std::env::var("BURITI_QUANT_TYPE") {
        Ok(s) => QType::parse(&s).unwrap(),
        Err(_) => {
            let ft = r.meta.get("general.file_type").and_then(Value::as_u64).expect("reference without general.file_type") as u32;
            QType::ALL.into_iter().find(|q| q.ftype() == ft).unwrap_or_else(|| panic!("file type {ft} not offered"))
        }
    };
    let out = tmp("ref-compare.gguf");
    let _ = std::fs::remove_file(&out);
    let t0 = std::time::Instant::now();
    // BURITI_QUANT_IMATRIX = an importance matrix (GGUF or .dat) given to llama-quantize with --imatrix;
    // BURITI_QUANT_OVERRIDES = the same overrides as "output=Q8_0,token_embd=Q8_0" (llama-quantize --tensor-type)
    let imatrix = std::env::var("BURITI_QUANT_IMATRIX").ok().map(|p| Arc::new(super::imatrix::read(Path::new(&p)).expect("read the importance matrix")));
    let overrides: Vec<Override> = std::env::var("BURITI_QUANT_OVERRIDES").map(|v| v.split(',').filter(|x| !x.trim().is_empty()).map(|x| parse_override(x).unwrap()).collect()).unwrap_or_default();
    let rep = run(&srcp, &out, q, &Options { threads: 2, imatrix, imatrix_name: "reference.imatrix".into(), overrides, ..Default::default() }).unwrap();
    eprintln!("{}: made in {:.1}s, {} bytes (reference file {} bytes)", q.name(), t0.elapsed().as_secs_f64(), rep.output_bytes, std::fs::metadata(&refp).unwrap().len());
    let g = Gguf::open(&out).unwrap();
    let (hr, ho) = (header::scan(&r.mmap, 32).unwrap(), header::scan(&g.mmap, 32).unwrap());
    let mut names: Vec<&String> = hr.tensors.iter().map(|t| &t.name).collect();
    names.sort();
    assert_eq!(hr.tensors.len(), ho.tensors.len(), "tensor count");
    let (mut same, mut first_diff) = (0, None);
    for name in names {
        let (ti, to) = (&r.tensors[name], &g.tensors[name]);
        // llama.cpp writes four dimensions for every tensor, this module writes the real ones: trailing 1s do not count
        let trim = |d: &[usize]| -> Vec<usize> {
            let mut v = d.to_vec();
            while v.len() > 1 && *v.last().unwrap() == 1 {
                v.pop();
            }
            v
        };
        assert_eq!(trim(&ti.dims), trim(&to.dims), "{name} dims");
        if ti.ggml_type != to.ggml_type {
            eprintln!("DIFFERENT TYPE {name}: reference {} ours {}", ti.ggml_type, to.ggml_type);
            first_diff.get_or_insert(name.clone());
            continue;
        }
        let dt = Gguf::dtype_of(ti).unwrap();
        let n: usize = ti.dims.iter().product();
        let len = kernels::row_size(dt, ti.dims[0]) * (n / ti.dims[0]);
        let (a, b) = (&r.mmap[ti.offset..ti.offset + len], &g.mmap[to.offset..to.offset + len]);
        if a == b {
            same += 1;
            continue;
        }
        let bb = dt.block().1;
        let blocks = a.len() / bb;
        let bad = a.chunks(bb).zip(b.chunks(bb)).filter(|(x, y)| x != y).count();
        let (fa, fb) = (dequant_all(dt, a), dequant_all(dt, b));
        let maxd = fa.iter().zip(&fb).map(|(x, y)| (x - y).abs()).fold(0f32, f32::max);
        let maxv = fa.iter().fold(0f32, |m, x| m.max(x.abs()));
        eprintln!("DIFFERENT {name} ({}): {bad} of {blocks} blocks differ; max |dequantized difference| {maxd:e} (max value {maxv:e}); rmse {:e}", Dtype::NAMES[dt as usize], rmse(&fa, &fb));
        first_diff.get_or_insert(name.clone());
    }
    eprintln!("{same} tensors byte-identical");
    // the metadata: everything but the file type must be the same bytes
    for kv in &hr.kvs {
        if let Some(k2) = ho.kvs.iter().find(|k| k.key == kv.key) {
            if kv.key != "general.file_type" && r.mmap[kv.start..kv.end] != g.mmap[k2.start..k2.end] {
                eprintln!("metadata differs: {}", kv.key);
            }
        } else {
            eprintln!("metadata only in the reference: {}", kv.key);
        }
    }
    let _ = std::fs::remove_file(&out);
    assert!(first_diff.is_none(), "first differing tensor: {}", first_diff.unwrap());
}

// ------------------------------------------------------------------------------------------------ (c) logits

/// Quantizes a float model with this module and compares the next-token logits of the result, in the own engine,
/// with the source's (and with `BURITI_QUANT_COMPARE`, an existing quantized file of the same model, as yardstick).
/// `BURITI_QUANT_SRC=<f16.gguf> [BURITI_QUANT_COMPARE=<q.gguf>] [BURITI_QUANT_TYPE=Q4_K_M] cargo test quant_logits -- --ignored --nocapture`
#[test]
#[ignore]
fn quant_logits() {
    use crate::native::model::Model;
    fn logits(path: &Path, text: &str) -> (Vec<f32>, Vec<f32>) {
        let m = Model::load(path).expect("load");
        let mut ids = m.tok.encode_plain(text);
        if let Some(b) = m.tok.bos() {
            ids.insert(0, b);
        }
        let mut s = m.new_session((ids.len() + 16).max(512));
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
            i = end;
        }
        let max = s.logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let lse = max + s.logits.iter().map(|&l| (l - max).exp()).sum::<f32>().ln();
        let lp: Vec<f32> = s.logits.iter().map(|l| l - lse).collect();
        (s.logits.clone(), lp)
    }
    let srcp = PathBuf::from(std::env::var("BURITI_QUANT_SRC").expect("set BURITI_QUANT_SRC"));
    let q = QType::parse(&std::env::var("BURITI_QUANT_TYPE").unwrap_or_else(|_| "Q4_K_M".into())).unwrap();
    let out = tmp("logits-out.gguf");
    let _ = std::fs::remove_file(&out);
    let rep = run(&srcp, &out, q, &Options::default()).unwrap();
    eprintln!("{} made: {} -> {} bytes in {} ms", q.name(), rep.input_bytes, rep.output_bytes, rep.elapsed_ms);
    let texts = ["The capital of France is", "def fibonacci(n):\n    if n < 2:\n        return n", "Water boils at a temperature of"];
    for text in texts {
        let (_, reference) = logits(&srcp, text);
        let top = |lp: &[f32]| {
            let mut idx: Vec<usize> = (0..lp.len()).collect();
            idx.sort_by(|&a, &b| lp[b].total_cmp(&lp[a]));
            idx
        };
        let ref_top = top(&reference);
        let report = |label: &str, path: &Path| -> f64 {
            let (_, lp) = logits(path, text);
            let t = top(&lp);
            // mean absolute logprob difference over the reference's top-10, and a KL(ref || other) over the vocabulary
            let d10: f64 = ref_top[..10].iter().map(|&i| (reference[i] - lp[i]).abs() as f64).sum::<f64>() / 10.0;
            let kl: f64 = reference.iter().zip(&lp).map(|(r, o)| (r.exp() as f64) * ((*r - *o) as f64)).sum();
            eprintln!("  {label}: top-1 {} (ref {}), top-5 same set: {}, mean |dlogprob| top-10 {d10:.4}, KL {kl:.5}", t[0], ref_top[0], {
                let mut a = t[..5].to_vec();
                let mut b = ref_top[..5].to_vec();
                a.sort();
                b.sort();
                a == b
            });
            kl
        };
        eprintln!("prompt {:?}", &text[..text.len().min(30)]);
        let kl_ours = report(&format!("ours {}", q.name()), &out);
        if let Ok(c) = std::env::var("BURITI_QUANT_COMPARE") {
            let kl_ref = report("existing quantized file", Path::new(&c));
            eprintln!("  KL ratio ours/existing: {:.2}", kl_ours / kl_ref.max(1e-12));
        }
    }
    let _ = std::fs::remove_file(&out);
}

// ------------------------------------------------------------------------------------------------ speed and memory

/// Time and memory of one conversion: `BURITI_QUANT_SRC=<float.gguf> [BURITI_QUANT_TYPE=Q4_K_M] [BURITI_QUANT_THREADS=n]
/// cargo test quant_measure -- --ignored --nocapture`. The memory is the peak working set of this process (polled every
/// 50 ms), which on Windows includes the pages of the memory-mapped header; tensor data is read with plain reads.
#[test]
#[ignore]
fn quant_measure() {
    let srcp = PathBuf::from(std::env::var("BURITI_QUANT_SRC").expect("set BURITI_QUANT_SRC"));
    let q = QType::parse(&std::env::var("BURITI_QUANT_TYPE").unwrap_or_else(|_| "Q4_K_M".into())).unwrap();
    let threads = std::env::var("BURITI_QUANT_THREADS").ok().and_then(|s| s.parse().ok()).unwrap_or(0);
    let out = tmp("measure-out.gguf");
    let _ = std::fs::remove_file(&out);
    let stop = Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();
    let poll = std::thread::spawn(move || {
        let mut sys = sysinfo::System::new();
        let pid = sysinfo::get_current_pid().unwrap();
        let mut peak = 0u64;
        while !s2.load(Ordering::Relaxed) {
            sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
            if let Some(p) = sys.process(pid) {
                peak = peak.max(p.memory());
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        peak
    });
    let rep = run(&srcp, &out, q, &Options { threads, ..Default::default() }).unwrap();
    stop.store(true, Ordering::Relaxed);
    let peak = poll.join().unwrap();
    eprintln!(
        "MEASURE {} threads={} : {:.1} MiB -> {:.1} MiB in {:.1} s ({:.1} MiB/s of input); peak working set {} MiB",
        q.name(),
        if threads == 0 { "all".to_string() } else { threads.to_string() },
        rep.input_bytes as f64 / 1048576.0,
        rep.output_bytes as f64 / 1048576.0,
        rep.elapsed_ms as f64 / 1000.0,
        rep.input_bytes as f64 / 1048576.0 / (rep.elapsed_ms as f64 / 1000.0),
        peak / 1048576
    );
    let _ = std::fs::remove_file(&out);
}
