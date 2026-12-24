//! Qwen3-VL (D105): the vision tower and the language model on synthetic weights against naive f64 references,
//! strict "batch == token by token" with images, the KV cache with images, malformed projectors, and the ignored tool
//! for the comparison with llama.cpp (`dump_qwenvl_logits`).
//!
//! The references follow llama.cpp b12606 (`tools/mtmd/models/qwen3vl.cpp`, `src/models/qwen3vl.cpp`, ggml's
//! interpolation and M-RoPE) written independently of the engine code. Each has switches that make it wrong on purpose:
//! the engine must be FAR from every wrong variant, which shows the comparison can see that feature.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
};

use super::{
    qwen3vl::{self, QwenMmproj},
    Tower,
};
use crate::{
    engine::{ChatMsg, ChatRequest},
    image::ChatImage,
    native::{
        f16::f32_to_f16,
        gguf::{Dtype, Gguf},
        model::{mrope_position, ImageSpan, Model},
        quant::dequant_row,
    },
};

// ------------------------------------------------------------------ a tiny GGUF writer

#[derive(Clone)]
enum Kv {
    U32(u32),
    F32(f32),
    B(bool),
    S(String),
    Strs(Vec<String>),
    I32s(Vec<i32>),
    F32s(Vec<f32>),
    Bools(Vec<bool>),
}

#[derive(Clone)]
struct T {
    name: String,
    dims: Vec<usize>,
    ty: u32,
    data: Vec<u8>,
}

#[derive(Clone, Default)]
struct File {
    kv: Vec<(String, Kv)>,
    tensors: Vec<T>,
}

impl File {
    fn kv(&mut self, k: &str, v: Kv) {
        self.kv.push((k.to_string(), v));
    }
    fn set(&mut self, k: &str, v: Kv) {
        self.kv.iter_mut().find(|(n, _)| n == k).expect(k).1 = v;
    }
    fn remove_kv(&mut self, k: &str) {
        self.kv.retain(|(n, _)| n != k);
    }
    fn tensor(&mut self, name: &str, dims: &[usize], ty: u32, data: Vec<u8>) {
        self.tensors.push(T { name: name.to_string(), dims: dims.to_vec(), ty, data });
    }
    fn f32t(&mut self, name: &str, dims: &[usize], v: &[f32]) {
        assert_eq!(v.len(), dims.iter().product::<usize>(), "{name}");
        self.tensor(name, dims, 0, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }

    fn bytes(&self) -> Vec<u8> {
        fn put(o: &mut Vec<u8>, s: &str) {
            o.extend((s.len() as u64).to_le_bytes());
            o.extend(s.as_bytes());
        }
        let mut o = b"GGUF".to_vec();
        o.extend(3u32.to_le_bytes());
        o.extend((self.tensors.len() as u64).to_le_bytes());
        o.extend((self.kv.len() as u64).to_le_bytes());
        for (k, v) in &self.kv {
            put(&mut o, k);
            let arr = |o: &mut Vec<u8>, ty: u32, n: usize| {
                o.extend(9u32.to_le_bytes());
                o.extend(ty.to_le_bytes());
                o.extend((n as u64).to_le_bytes());
            };
            match v {
                Kv::U32(x) => {
                    o.extend(4u32.to_le_bytes());
                    o.extend(x.to_le_bytes());
                }
                Kv::F32(x) => {
                    o.extend(6u32.to_le_bytes());
                    o.extend(x.to_le_bytes());
                }
                Kv::B(x) => {
                    o.extend(7u32.to_le_bytes());
                    o.push(*x as u8);
                }
                Kv::S(x) => {
                    o.extend(8u32.to_le_bytes());
                    put(&mut o, x);
                }
                Kv::Strs(x) => {
                    arr(&mut o, 8, x.len());
                    x.iter().for_each(|s| put(&mut o, s));
                }
                Kv::I32s(x) => {
                    arr(&mut o, 5, x.len());
                    x.iter().for_each(|v| o.extend(v.to_le_bytes()));
                }
                Kv::F32s(x) => {
                    arr(&mut o, 6, x.len());
                    x.iter().for_each(|v| o.extend(v.to_le_bytes()));
                }
                Kv::Bools(x) => {
                    arr(&mut o, 7, x.len());
                    x.iter().for_each(|v| o.push(*v as u8));
                }
            }
        }
        let mut off = 0u64;
        for t in &self.tensors {
            put(&mut o, &t.name);
            o.extend((t.dims.len() as u32).to_le_bytes());
            t.dims.iter().for_each(|d| o.extend((*d as u64).to_le_bytes()));
            o.extend(t.ty.to_le_bytes());
            o.extend(off.to_le_bytes());
            off += (t.data.len() as u64).div_ceil(32) * 32;
        }
        o.resize(o.len().div_ceil(32) * 32, 0);
        for t in &self.tensors {
            o.extend(&t.data);
            o.resize(o.len().div_ceil(32) * 32, 0);
        }
        o
    }

    fn save(&self, tag: &str) -> Tmp {
        static N: AtomicU32 = AtomicU32::new(0);
        let n = N.fetch_add(1, Ordering::Relaxed);
        let p = std::env::temp_dir().join(format!("buriti-qwenvl-{}-{n}-{tag}.gguf", std::process::id()));
        std::fs::write(&p, self.bytes()).unwrap();
        Tmp(p)
    }
}

/// A temporary file, removed when dropped (after the mmap is gone, when the owner is declared first).
struct Tmp(PathBuf);
impl Drop for Tmp {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * scale).collect()
    }
}

// ------------------------------------------------------------------ synthetic projector

const P: usize = 2;
const VN: usize = 32;
const VFF: usize = 64;
const VL: usize = 3;
const VHEADS: usize = 4;
const SIDE: usize = 4; // stored position table: 4 x 4 patches
const PROJ: usize = 32; // = n_embd of the synthetic language model
const DS_FLAGS: [bool; VL] = [true, false, true];

#[derive(Clone, Copy, PartialEq)]
enum Wt {
    F32,
    F16,
    Q8,
}

fn encode_weights(v: &[f32], w: Wt) -> (u32, Vec<u8>) {
    match w {
        Wt::F32 => (0, v.iter().flat_map(|x| x.to_le_bytes()).collect()),
        Wt::F16 => (1, v.iter().flat_map(|x| f32_to_f16(*x).to_le_bytes()).collect()),
        Wt::Q8 => {
            let mut out = Vec::new();
            for blk in v.chunks(32) {
                let amax = blk.iter().fold(0f32, |a, x| a.max(x.abs()));
                let d = amax / 127.0;
                let id = if d == 0.0 { 0.0 } else { 1.0 / d };
                out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
                out.extend(blk.iter().map(|x| (x * id).round() as i8 as u8));
            }
            (8, out)
        }
    }
}

/// `weights` = type of the matrices; the patch convolutions are F16 unless the matrices are F32.
fn tiny_mmproj(weights: Wt, seed: u64) -> File {
    let mut r = Rng(seed);
    let mut f = File::default();
    for (k, v) in [
        ("general.architecture", Kv::S("clip".into())),
        ("clip.has_vision_encoder", Kv::B(true)),
        ("clip.projector_type", Kv::S("qwen3vl_merger".into())),
        ("clip.use_gelu", Kv::B(true)),
        ("clip.vision.image_size", Kv::U32((SIDE * P) as u32)),
        ("clip.vision.patch_size", Kv::U32(P as u32)),
        ("clip.vision.embedding_length", Kv::U32(VN as u32)),
        ("clip.vision.feed_forward_length", Kv::U32(VFF as u32)),
        ("clip.vision.block_count", Kv::U32(VL as u32)),
        ("clip.vision.attention.head_count", Kv::U32(VHEADS as u32)),
        ("clip.vision.projection_dim", Kv::U32(PROJ as u32)),
        ("clip.vision.spatial_merge_size", Kv::U32(2)),
        ("clip.vision.attention.layer_norm_epsilon", Kv::F32(1e-6)),
        ("clip.vision.image_mean", Kv::F32s(vec![0.5, 0.4, 0.6])),
        ("clip.vision.image_std", Kv::F32s(vec![0.5, 0.3, 0.7])),
        ("clip.vision.is_deepstack_layers", Kv::Bools(DS_FLAGS.to_vec())),
    ] {
        f.kv(k, v);
    }
    let conv = if weights == Wt::F32 { Wt::F32 } else { Wt::F16 };
    for name in ["v.patch_embd.weight", "v.patch_embd.weight.1"] {
        let (ty, data) = encode_weights(&r.vec(VN * 3 * P * P, 0.3), conv);
        f.tensor(name, &[P, P, 3, VN], ty, data);
    }
    let vecf = |f: &mut File, name: String, n: usize, base: f32, scale: f32, r: &mut Rng| {
        let v: Vec<f32> = r.vec(n, scale).iter().map(|x| base + x).collect();
        f.f32t(&name, &[n], &v);
    };
    vecf(&mut f, "v.patch_embd.bias".into(), VN, 0.0, 0.1, &mut r);
    f.f32t("v.position_embd.weight", &[VN, SIDE * SIDE], &r.vec(VN * SIDE * SIDE, 0.5));
    let lin = |f: &mut File, prefix: String, rows: usize, cols: usize, r: &mut Rng| {
        let (ty, data) = encode_weights(&r.vec(rows * cols, 1.5 / (cols as f32).sqrt()), weights);
        f.tensor(&format!("{prefix}.weight"), &[cols, rows], ty, data);
        let b = r.vec(rows, 0.1);
        f.f32t(&format!("{prefix}.bias"), &[rows], &b);
    };
    let norm = |f: &mut File, prefix: String, n: usize, r: &mut Rng| {
        let w: Vec<f32> = r.vec(n, 0.2).iter().map(|x| 1.0 + x).collect();
        f.f32t(&format!("{prefix}.weight"), &[n], &w);
        let b = r.vec(n, 0.1);
        f.f32t(&format!("{prefix}.bias"), &[n], &b);
    };
    for il in 0..VL {
        let nm = |s: &str| format!("v.blk.{il}.{s}");
        norm(&mut f, nm("ln1"), VN, &mut r);
        lin(&mut f, nm("attn_qkv"), 3 * VN, VN, &mut r);
        lin(&mut f, nm("attn_out"), VN, VN, &mut r);
        norm(&mut f, nm("ln2"), VN, &mut r);
        lin(&mut f, nm("ffn_up"), VFF, VN, &mut r);
        lin(&mut f, nm("ffn_down"), VN, VFF, &mut r);
        if DS_FLAGS[il] {
            let nm = |s: &str| format!("v.deepstack.{il}.{s}");
            norm(&mut f, nm("norm"), 4 * VN, &mut r);
            lin(&mut f, nm("fc1"), VFF, 4 * VN, &mut r);
            lin(&mut f, nm("fc2"), PROJ, VFF, &mut r);
        }
    }
    norm(&mut f, "v.post_ln".into(), VN, &mut r);
    lin(&mut f, "mm.0".into(), VFF, 4 * VN, &mut r);
    lin(&mut f, "mm.2".into(), PROJ, VFF, &mut r);
    f
}

// ------------------------------------------------------------------ f64 reference of the tower

#[derive(Clone, Copy, PartialEq, Debug)]
enum Wrong {
    Nothing,
    OneConvolution,
    HalfPixelPositions,
    RowAndColumnSwapped,
    PlainPatchOrder,
    NoDeepStack,
    AttentionScale,
}

fn dense(g: &Gguf, name: &str) -> (Vec<f64>, usize, usize) {
    let info = &g.tensors[name];
    let dtype = Gguf::dtype_of(info).unwrap();
    let cols = info.dims[0];
    let rows: usize = info.dims[1..].iter().product();
    let (be, bb) = dtype.block();
    let rb = cols / be * bb;
    let mut row = vec![0f32; cols];
    let mut out = Vec::new();
    for r in 0..rows {
        dequant_row(dtype, &g.mmap[info.offset + r * rb..info.offset + (r + 1) * rb], &mut row);
        out.extend(row.iter().map(|&v| v as f64));
    }
    (out, rows, cols)
}

fn vector(g: &Gguf, name: &str) -> Vec<f64> {
    let info = &g.tensors[name];
    let mut v = vec![0f32; info.dims.iter().product()];
    assert_eq!(Gguf::dtype_of(info).unwrap(), Dtype::F32);
    dequant_row(Dtype::F32, &g.mmap[info.offset..info.offset + 4 * v.len()], &mut v);
    v.iter().map(|&x| x as f64).collect()
}

fn lin64(g: &Gguf, prefix: &str, x: &[f64]) -> Vec<f64> {
    let (w, rows, cols) = dense(g, &format!("{prefix}.weight"));
    let b = vector(g, &format!("{prefix}.bias"));
    x.chunks(cols).flat_map(|v| (0..rows).map(|r| b[r] + (0..cols).map(|c| w[r * cols + c] * v[c]).sum::<f64>()).collect::<Vec<_>>()).collect()
}

fn ln64(g: &Gguf, prefix: &str, x: &[f64]) -> Vec<f64> {
    let w = vector(g, &format!("{prefix}.weight"));
    let b = vector(g, &format!("{prefix}.bias"));
    let n = w.len();
    x.chunks(n)
        .flat_map(|v| {
            let mean = v.iter().sum::<f64>() / n as f64;
            let var = v.iter().map(|a| (a - mean).powi(2)).sum::<f64>() / n as f64;
            (0..n).map(|i| (v[i] - mean) / (var + 1e-6f32 as f64).sqrt() * w[i] + b[i]).collect::<Vec<_>>()
        })
        .collect()
}

fn gelu64(x: &mut [f64]) {
    x.iter_mut().for_each(|v| *v = super::reference::gelu64(*v));
}

/// The whole tower on `w` x `h` RGB bytes: `tokens x PROJ * (1 + deepstack)` values.
fn reference(g: &Gguf, rgb: &[u8], w: usize, h: usize, wrong: Wrong) -> Vec<f64> {
    let (gw, gh) = (w / P, h / P);
    let np = gw * gh;
    let mean = [0.5f32, 0.4, 0.6];
    let std = [0.5f32, 0.3, 0.7];
    let pix = |c: usize, y: usize, x: usize| ((rgb[(y * w + x) * 3 + c] as f32 / 255.0 - mean[c]) / std[c]) as f64;

    // the two convolutions, applied one by one and added (the temporal pair of a still image)
    let bias = vector(g, "v.patch_embd.bias");
    let mut grid = vec![0f64; np * VN]; // row-major (y, x)
    let convs: &[&str] = if wrong == Wrong::OneConvolution { &["v.patch_embd.weight"] } else { &["v.patch_embd.weight", "v.patch_embd.weight.1"] };
    for name in convs {
        let (k, _, _) = dense_conv(g, name);
        for py in 0..gh {
            for px in 0..gw {
                for co in 0..VN {
                    let mut s = 0.0;
                    for ci in 0..3 {
                        for ky in 0..P {
                            for kx in 0..P {
                                s += k[((co * 3 + ci) * P + ky) * P + kx] * pix(ci, py * P + ky, px * P + kx);
                            }
                        }
                    }
                    grid[(py * gw + px) * VN + co] += s;
                }
            }
        }
    }
    // bias, then the position table resized with aligned corners
    let table = vector(g, "v.position_embd.weight");
    for py in 0..gh {
        for px in 0..gw {
            let src = |i: usize, out: usize| {
                if wrong == Wrong::HalfPixelPositions {
                    ((i as f64 + 0.5) * SIDE as f64 / out as f64 - 0.5).clamp(0.0, (SIDE - 1) as f64)
                } else {
                    i as f64 * (SIDE - 1) as f64 / (out - 1) as f64
                }
            };
            let (sy, sx) = (src(py, gh), src(px, gw));
            for c in 0..VN {
                let mut s = 0.0;
                for ty in 0..SIDE {
                    for tx in 0..SIDE {
                        // tent weights: only the neighbours of (sy, sx) are non-zero
                        let wy = (1.0 - (sy - ty as f64).abs()).max(0.0);
                        let wx = (1.0 - (sx - tx as f64).abs()).max(0.0);
                        s += wy * wx * table[(ty * SIDE + tx) * VN + c];
                    }
                }
                grid[(py * gw + px) * VN + c] += bias[c] + s;
            }
        }
    }
    // tower order: token (ty, tx) holds the patches (2ty+dy, 2tx+dx)
    let place: Vec<(usize, usize)> = (0..np)
        .map(|i| {
            if wrong == Wrong::PlainPatchOrder {
                return (i / gw, i % gw);
            }
            let (token, inner) = (i / 4, i % 4);
            (token / (gw / 2) * 2 + inner / 2, token % (gw / 2) * 2 + inner % 2)
        })
        .collect();
    let mut x: Vec<f64> = place.iter().flat_map(|&(py, px)| grid[(py * gw + px) * VN..(py * gw + px + 1) * VN].to_vec()).collect();

    let d = VN / VHEADS;
    let rotate = |v: &mut [f64]| {
        for (t, &(py, px)) in place.iter().enumerate() {
            let (py, px) = if wrong == Wrong::RowAndColumnSwapped { (px, py) } else { (py, px) };
            for hd in 0..VHEADS {
                let head = &mut v[t * VN + hd * d..t * VN + (hd + 1) * d];
                for i in 0..d / 2 {
                    let quarter = d / 4;
                    let (p, m) = if i < quarter { (py, i) } else { (px, i - quarter) };
                    let angle = p as f64 * 10000f64.powf(-(m as f64) / quarter as f64);
                    let (a, b) = (head[i], head[i + d / 2]);
                    head[i] = a * angle.cos() - b * angle.sin();
                    head[i + d / 2] = a * angle.sin() + b * angle.cos();
                }
            }
        }
    };
    let scale = if wrong == Wrong::AttentionScale { 1.0 / d as f64 } else { 1.0 / (d as f64).sqrt() };
    let mut deep: Vec<Vec<f64>> = Vec::new();
    for il in 0..VL {
        let nm = |s: &str| format!("v.blk.{il}.{s}");
        let qkv = lin64(g, &nm("attn_qkv"), &ln64(g, &nm("ln1"), &x));
        let part = |o: usize| -> Vec<f64> { qkv.chunks(3 * VN).flat_map(|r| r[o * VN..(o + 1) * VN].to_vec()).collect() };
        let (mut q, mut k, v) = (part(0), part(1), part(2));
        rotate(&mut q);
        rotate(&mut k);
        let mut att = vec![0f64; np * VN];
        for t in 0..np {
            for hd in 0..VHEADS {
                let at = |m: &[f64], s: usize, i: usize| m[s * VN + hd * d + i];
                let sc: Vec<f64> = (0..np).map(|s| (0..d).map(|i| at(&q, t, i) * at(&k, s, i)).sum::<f64>() * scale).collect();
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = sc.iter().map(|v| (v - mx).exp()).sum();
                for i in 0..d {
                    att[t * VN + hd * d + i] = (0..np).map(|s| (sc[s] - mx).exp() / z * at(&v, s, i)).sum();
                }
            }
        }
        for (a, b) in x.iter_mut().zip(lin64(g, &nm("attn_out"), &att)) {
            *a += b;
        }
        let mut up = lin64(g, &nm("ffn_up"), &ln64(g, &nm("ln2"), &x));
        gelu64(&mut up);
        for (a, b) in x.iter_mut().zip(lin64(g, &nm("ffn_down"), &up)) {
            *a += b;
        }
        if DS_FLAGS[il] {
            let nm = |s: &str| format!("v.deepstack.{il}.{s}");
            let mut h1 = lin64(g, &nm("fc1"), &ln64(g, &nm("norm"), &x));
            gelu64(&mut h1);
            let mut feat = lin64(g, &nm("fc2"), &h1);
            if wrong == Wrong::NoDeepStack {
                feat.iter_mut().for_each(|v| *v = 0.0);
            }
            deep.push(feat);
        }
    }
    let mut m0 = lin64(g, "mm.0", &ln64(g, "v.post_ln", &x));
    gelu64(&mut m0);
    let main = lin64(g, "mm.2", &m0);
    let mut out = Vec::new();
    for t in 0..np / 4 {
        out.extend_from_slice(&main[t * PROJ..(t + 1) * PROJ]);
        for p in &deep {
            out.extend_from_slice(&p[t * PROJ..(t + 1) * PROJ]);
        }
    }
    out
}

fn dense_conv(g: &Gguf, name: &str) -> (Vec<f64>, usize, usize) {
    let info = &g.tensors[name];
    let dtype = Gguf::dtype_of(info).unwrap();
    let n: usize = info.dims.iter().product();
    let mut v = vec![0f32; n];
    dequant_row(dtype, &g.mmap[info.offset..info.offset + n * dtype.block().1], &mut v);
    (v.iter().map(|&x| x as f64).collect(), VN, 3 * P * P)
}

/// Largest difference relative to the largest reference value.
fn rel_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let max = b.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-9);
    a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((*x as f64 - y).abs())) / max
}

fn noise(w: usize, h: usize, seed: u64) -> Vec<u8> {
    let mut r = Rng(seed);
    (0..w * h * 3).map(|_| ((r.next() + 1.0) * 127.5) as u8).collect()
}

#[test]
fn tower_matches_reference_all_dtypes_and_sizes() {
    for (name, wt) in [("f32", Wt::F32), ("f16", Wt::F16), ("q8", Wt::Q8)] {
        let tmp = tiny_mmproj(wt, 7).save(name);
        let m = QwenMmproj::open(&tmp.0).unwrap();
        assert_eq!((m.factor(), m.out_dim(), m.deepstack.len()), (4, PROJ * 3, 2));
        // the stored grid (no resize), wider than tall, and taller than wide (both resized)
        for (w, h) in [(8, 8), (12, 8), (4, 20)] {
            let rgb = noise(w, h, 3 + w as u64);
            let got = qwen3vl::encode(&m, &rgb, w, h, None).unwrap();
            assert_eq!(got.len(), (w / 4) * (h / 4) * PROJ * 3);
            let d = rel_diff(&got, &reference(&m.gguf, &rgb, w, h, Wrong::Nothing));
            println!("{name} {w}x{h}: relative difference {d:.2e}");
            assert!(d < 1e-4, "{name} {w}x{h}: {d}");
        }
    }
}

#[test]
fn tower_reference_sees_each_feature() {
    let tmp = tiny_mmproj(Wt::F32, 7).save("teeth");
    let m = QwenMmproj::open(&tmp.0).unwrap();
    let (w, h) = (12, 8);
    let rgb = noise(w, h, 5);
    let got = qwen3vl::encode(&m, &rgb, w, h, None).unwrap();
    for wrong in [Wrong::OneConvolution, Wrong::HalfPixelPositions, Wrong::RowAndColumnSwapped, Wrong::PlainPatchOrder, Wrong::NoDeepStack, Wrong::AttentionScale] {
        let d = rel_diff(&got, &reference(&m.gguf, &rgb, w, h, wrong));
        println!("{wrong:?}: relative difference {d:.3}");
        assert!(d > 1e-2, "{wrong:?} is invisible to the comparison: {d}");
    }
}

#[test]
fn tower_is_deterministic_cancellable_and_checks_sizes() {
    let tmp = tiny_mmproj(Wt::F16, 9).save("det");
    let m = QwenMmproj::open(&tmp.0).unwrap();
    let rgb = noise(40, 32, 1);
    let on = |t: usize| rayon::ThreadPoolBuilder::new().num_threads(t).build().unwrap().install(|| qwen3vl::encode(&m, &rgb, 40, 32, None).unwrap());
    assert_eq!(on(1), on(3), "the result must not depend on the number of threads");
    assert!(qwen3vl::encode(&m, &rgb, 40, 32, Some(&|| true)).unwrap_err().contains("cancelled"));
    for (w, h, n) in [(10, 8, 240), (8, 0, 0), (0, 0, 0), (8, 8, 191), (4 * 200, 4 * 200, 0), (usize::MAX - 3, 4, 0)] {
        assert!(qwen3vl::encode(&m, &vec![0u8; n], w, h, None).is_err(), "{w}x{h}");
    }
}

#[test]
fn size_rule_follows_context_and_threads() {
    let tmp = tiny_mmproj(Wt::F16, 1).save("rule");
    let m = QwenMmproj::open(&tmp.0).unwrap();
    let area = 16;
    let tokens = |ctx, threads, max| m.fit_rule(ctx, threads, max).max_pixels / area;
    assert_eq!(tokens(2048, 4, None), 1024);
    assert_eq!(tokens(8192, 4, None), 1024);
    assert_eq!(tokens(8192, 8, None), 2048);
    assert_eq!(tokens(1024, 8, None), 512);
    assert_eq!(tokens(8192, 4, Some(3000)), 3000);
    assert_eq!(tokens(65536, 4, Some(100_000)), 4096);
    assert_eq!(tokens(8, 4, None), 8);
    let r = m.fit_rule(2048, 4, None);
    assert_eq!((r.factor, r.min_pixels), (4, 8 * area));
}

#[test]
fn malformed_mmproj_gives_errors_not_panics() {
    let base = tiny_mmproj(Wt::F16, 11);
    let open = |f: &File, tag: &str| {
        let tmp = f.save(tag);
        let r = QwenMmproj::open(&tmp.0).map(|_| ());
        r
    };
    open(&base, "ok").unwrap();
    for i in 0..base.tensors.len() {
        let name = base.tensors[i].name.clone();
        let mut f = base.clone();
        f.tensors.remove(i);
        assert!(open(&f, "rm").is_err(), "without {name}");
        let mut f = base.clone();
        let n: usize = f.tensors[i].dims.iter().product();
        f.tensors[i].dims = vec![n + 1];
        assert!(open(&f, "dims").is_err(), "{name} with another shape");
        let mut f = base.clone();
        f.tensors[i].ty = 99;
        assert!(open(&f, "type").is_err(), "{name} with an unknown type");
    }
    for (k, v) in &base.kv {
        let optional = k == "clip.vision.spatial_merge_size";
        let mut f = base.clone();
        f.remove_kv(k);
        assert_eq!(open(&f, "nokv").is_err(), !optional, "without {k}");
        let mut f = base.clone();
        f.set(k, if matches!(v, Kv::S(_)) { Kv::U32(3) } else { Kv::S("x".into()) });
        assert_eq!(open(&f, "badkv").is_err(), !optional, "{k} with another type");
    }
    for (k, v) in [
        ("clip.vision.patch_size", Kv::U32(0)),
        ("clip.vision.image_size", Kv::U32(7)),
        ("clip.vision.embedding_length", Kv::U32(0)),
        ("clip.vision.attention.head_count", Kv::U32(0)),
        ("clip.vision.attention.head_count", Kv::U32(16)),
        ("clip.vision.block_count", Kv::U32(1000)),
        ("clip.vision.spatial_merge_size", Kv::U32(3)),
        ("clip.vision.is_deepstack_layers", Kv::Bools(vec![true])),
        ("clip.vision.is_deepstack_layers", Kv::Bools(vec![true, false, false])),
        ("clip.vision.is_deepstack_layers", Kv::Bools(vec![true, true, true])),
        ("clip.vision.image_std", Kv::F32s(vec![0.0, 0.5, 0.5])),
        ("clip.vision.image_mean", Kv::F32s(vec![0.5])),
        ("clip.projector_type", Kv::S("idefics3".into())),
    ] {
        let mut f = base.clone();
        f.set(k, v);
        assert!(open(&f, "val").is_err(), "{k}");
    }
    let bytes = base.bytes();
    for cut in [0, 4, 40, bytes.len() / 4, bytes.len() / 2, bytes.len() - 40] {
        let tmp = Tmp(std::env::temp_dir().join(format!("buriti-qwenvl-cut-{}-{cut}.gguf", std::process::id())));
        std::fs::write(&tmp.0, &bytes[..cut]).unwrap();
        assert!(QwenMmproj::open(&tmp.0).is_err(), "cut at {cut}");
    }
}

// ------------------------------------------------------------------ synthetic qwen3vl language model

const LN: usize = 32;
const LFF: usize = 64;
const LL: usize = 4;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 8;
const SECTIONS: [u32; 4] = [2, 1, 1, 0];
const NDS: usize = 2;
const THETA: f32 = 100.0;
/// 256 byte tokens followed by the special ones
const IM_START: u32 = 256;
const IM_END: u32 = 257;
const VISION_START: u32 = 258;
const VISION_END: u32 = 259;
const IMAGE_PAD: u32 = 260;
const VOCAB: usize = 261;

fn tiny_lm(seed: u64) -> File {
    let mut r = Rng(seed);
    let mut f = File::default();
    // the GPT-2 byte -> unicode table
    let mut next = 0u32;
    let mut tokens: Vec<String> = (0..256u32)
        .map(|b| {
            if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                char::from_u32(b).unwrap().to_string()
            } else {
                next += 1;
                char::from_u32(255 + next).unwrap().to_string()
            }
        })
        .collect();
    tokens.extend(["<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>"].map(String::from));
    assert_eq!(tokens.len(), VOCAB);
    let mut types = vec![1i32; 256];
    // as in the real file: the vision markers are "user defined" (4), which is what typed text could match
    types.extend([3, 3, 4, 4, 4]);
    for (k, v) in [
        ("general.architecture", Kv::S("qwen3vl".into())),
        ("qwen3vl.block_count", Kv::U32(LL as u32)),
        ("qwen3vl.context_length", Kv::U32(4096)),
        ("qwen3vl.embedding_length", Kv::U32(LN as u32)),
        ("qwen3vl.feed_forward_length", Kv::U32(LFF as u32)),
        ("qwen3vl.attention.head_count", Kv::U32(HEADS as u32)),
        ("qwen3vl.attention.head_count_kv", Kv::U32(KV_HEADS as u32)),
        ("qwen3vl.attention.key_length", Kv::U32(HD as u32)),
        ("qwen3vl.attention.value_length", Kv::U32(HD as u32)),
        ("qwen3vl.attention.layer_norm_rms_epsilon", Kv::F32(1e-6)),
        ("qwen3vl.rope.freq_base", Kv::F32(THETA)),
        ("qwen3vl.rope.dimension_sections", Kv::I32s(SECTIONS.iter().map(|&x| x as i32).collect())),
        ("qwen3vl.n_deepstack_layers", Kv::U32(NDS as u32)),
        ("tokenizer.ggml.model", Kv::S("gpt2".into())),
        ("tokenizer.ggml.pre", Kv::S("qwen2".into())),
        ("tokenizer.ggml.tokens", Kv::Strs(tokens)),
        ("tokenizer.ggml.token_type", Kv::I32s(types)),
        ("tokenizer.ggml.merges", Kv::Strs(vec![])),
        ("tokenizer.ggml.eos_token_id", Kv::U32(IM_END)),
    ] {
        f.kv(k, v);
    }
    let mat = |f: &mut File, name: String, rows: usize, cols: usize, scale: f32, r: &mut Rng| {
        let v = r.vec(rows * cols, scale / (cols as f32).sqrt());
        f.f32t(&name, &[cols, rows], &v);
    };
    let norm = |f: &mut File, name: String, n: usize, r: &mut Rng| {
        let v: Vec<f32> = r.vec(n, 0.2).iter().map(|x| 1.0 + x).collect();
        f.f32t(&name, &[n], &v);
    };
    mat(&mut f, "token_embd.weight".into(), VOCAB, LN, 3.0, &mut r);
    norm(&mut f, "output_norm.weight".into(), LN, &mut r);
    for i in 0..LL {
        let p = |s: &str| format!("blk.{i}.{s}");
        norm(&mut f, p("attn_norm.weight"), LN, &mut r);
        mat(&mut f, p("attn_q.weight"), HEADS * HD, LN, 2.0, &mut r);
        mat(&mut f, p("attn_k.weight"), KV_HEADS * HD, LN, 2.0, &mut r);
        mat(&mut f, p("attn_v.weight"), KV_HEADS * HD, LN, 2.0, &mut r);
        mat(&mut f, p("attn_output.weight"), LN, HEADS * HD, 1.5, &mut r);
        norm(&mut f, p("attn_q_norm.weight"), HD, &mut r);
        norm(&mut f, p("attn_k_norm.weight"), HD, &mut r);
        norm(&mut f, p("ffn_norm.weight"), LN, &mut r);
        mat(&mut f, p("ffn_gate.weight"), LFF, LN, 1.5, &mut r);
        mat(&mut f, p("ffn_up.weight"), LFF, LN, 1.5, &mut r);
        mat(&mut f, p("ffn_down.weight"), LN, LFF, 1.5, &mut r);
    }
    f
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum LmWrong {
    Nothing,
    NoDeepStack,
    DeepStackOneLayerLate,
    IndexPositions,
    RowAndColumnSwapped,
    SectionsNotInterleaved,
}

/// Logits after the last token. `embds` = (index, image vector with its DeepStack parts).
fn lm_reference(g: &Gguf, tokens: &[u32], embds: &[(usize, Vec<f32>)], spans: &[ImageSpan], wrong: LmWrong) -> Vec<f64> {
    let n = tokens.len();
    let (embd, _, _) = dense(g, "token_embd.weight");
    let image: HashMap<usize, &Vec<f32>> = embds.iter().map(|(i, v)| (*i, v)).collect();
    let mut x: Vec<Vec<f64>> = (0..n)
        .map(|i| match image.get(&i) {
            Some(v) => v[..LN].iter().map(|&a| a as f64).collect(),
            None => embd[tokens[i] as usize * LN..(tokens[i] as usize + 1) * LN].to_vec(),
        })
        .collect();
    let weight = |name: &str| dense(g, name);
    let mul = |m: &(Vec<f64>, usize, usize), v: &[f64]| -> Vec<f64> { (0..m.1).map(|r| (0..m.2).map(|c| m.0[r * m.2 + c] * v[c]).sum()).collect() };
    let rms = |v: &[f64], w: &[f64]| -> Vec<f64> {
        let ss = v.iter().map(|a| a * a).sum::<f64>() / v.len() as f64;
        v.iter().zip(w).map(|(a, w)| a / (ss + 1e-6f32 as f64).sqrt() * w).collect()
    };
    // positions: written out again, as llama.cpp assigns them
    let positions: Vec<[usize; 3]> = {
        let mut out = Vec::new();
        let mut next = 0;
        let mut i = 0;
        while i < n {
            match spans.iter().find(|s| s.start == i) {
                Some(s) if wrong != LmWrong::IndexPositions => {
                    for k in 0..s.nx * s.ny {
                        if i + k < n {
                            out.push([next, next + k / s.nx, next + k % s.nx]);
                        }
                    }
                    i += s.nx * s.ny;
                    next += s.nx.max(s.ny);
                }
                _ => {
                    let p = if wrong == LmWrong::IndexPositions { i } else { next };
                    out.push([p; 3]);
                    next += 1;
                    i += 1;
                }
            }
        }
        out
    };
    let half = HD / 2;
    // sections [2, 1, 1]: pairs 0..4 follow t, h, w, t when interleaved; t, t, h, w when not
    let axis = |j: usize| -> usize {
        if wrong == LmWrong::SectionsNotInterleaved {
            return [0, 0, 1, 2][j];
        }
        [0, 1, 2, 0][j]
    };
    let rotate = |v: &mut [f64], p: [usize; 3]| {
        for head in v.chunks_mut(HD) {
            for j in 0..half {
                let mut a = axis(j);
                if wrong == LmWrong::RowAndColumnSwapped && a > 0 {
                    a = 3 - a;
                }
                let angle = p[a] as f64 * (THETA as f64).powf(-2.0 * j as f64 / HD as f64);
                let (x0, x1) = (head[j], head[j + half]);
                head[j] = x0 * angle.cos() - x1 * angle.sin();
                head[j + half] = x0 * angle.sin() + x1 * angle.cos();
            }
        }
    };
    for il in 0..LL {
        let p = |s: &str| format!("blk.{il}.{s}");
        let (an, qn, kn, fn_) = (vector(g, &p("attn_norm.weight")), vector(g, &p("attn_q_norm.weight")), vector(g, &p("attn_k_norm.weight")), vector(g, &p("ffn_norm.weight")));
        let (wq, wk, wv, wo) = (weight(&p("attn_q.weight")), weight(&p("attn_k.weight")), weight(&p("attn_v.weight")), weight(&p("attn_output.weight")));
        let (wg, wu, wd) = (weight(&p("ffn_gate.weight")), weight(&p("ffn_up.weight")), weight(&p("ffn_down.weight")));
        let mut qs = Vec::new();
        let mut ks = Vec::new();
        let mut vs = Vec::new();
        for i in 0..n {
            let h = rms(&x[i], &an);
            let norm_heads = |v: Vec<f64>, w: &[f64]| -> Vec<f64> { v.chunks(HD).flat_map(|c| rms(c, w)).collect() };
            let mut q = norm_heads(mul(&wq, &h), &qn);
            let mut k = norm_heads(mul(&wk, &h), &kn);
            rotate(&mut q, positions[i]);
            rotate(&mut k, positions[i]);
            qs.push(q);
            ks.push(k);
            vs.push(mul(&wv, &h));
        }
        for i in 0..n {
            let mut att = vec![0f64; HEADS * HD];
            for h in 0..HEADS {
                let kh = h / (HEADS / KV_HEADS);
                let sc: Vec<f64> = (0..=i).map(|s| (0..HD).map(|d| qs[i][h * HD + d] * ks[s][kh * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let z: f64 = sc.iter().map(|v| (v - mx).exp()).sum();
                for d in 0..HD {
                    att[h * HD + d] = (0..=i).map(|s| (sc[s] - mx).exp() / z * vs[s][kh * HD + d]).sum();
                }
            }
            for (a, b) in x[i].iter_mut().zip(mul(&wo, &att)) {
                *a += b;
            }
            let h = rms(&x[i], &fn_);
            let ff: Vec<f64> = mul(&wg, &h).iter().zip(mul(&wu, &h)).map(|(g, u)| g / (1.0 + (-g).exp()) * u).collect();
            for (a, b) in x[i].iter_mut().zip(mul(&wd, &ff)) {
                *a += b;
            }
            let part = match wrong {
                LmWrong::NoDeepStack => None,
                LmWrong::DeepStackOneLayerLate => il.checked_sub(1).filter(|&l| l < NDS),
                _ => (il < NDS).then_some(il),
            };
            if let (Some(part), Some(v)) = (part, image.get(&i)) {
                for (a, b) in x[i].iter_mut().zip(&v[(part + 1) * LN..(part + 2) * LN]) {
                    *a += *b as f64;
                }
            }
        }
    }
    let out_norm = vector(g, "output_norm.weight");
    let last = rms(&x[n - 1], &out_norm);
    (0..VOCAB).map(|v| (0..LN).map(|c| embd[v * LN + c] * last[c]).sum()).collect()
}

/// A prompt with a 3 x 2 image and a 1 x 4 image between text tokens, and made-up image vectors.
fn mixed_prompt() -> (Vec<u32>, Vec<(usize, Vec<f32>)>, Vec<ImageSpan>) {
    let mut r = Rng(77);
    let mut tokens: Vec<u32> = vec![IM_START, 10, 11, 12, VISION_START];
    let mut spans = Vec::new();
    for (nx, ny) in [(3, 2), (1, 4)] {
        spans.push(ImageSpan { start: tokens.len(), nx, ny });
        tokens.extend(std::iter::repeat_n(IMAGE_PAD, nx * ny));
        tokens.extend([VISION_END, 13, VISION_START]);
    }
    tokens.pop();
    tokens.extend([20, 21, IM_END, 22, 23]);
    let embds = spans.iter().flat_map(|s| s.start..s.start + s.nx * s.ny).map(|i| (i, r.vec(LN * (1 + NDS), 0.6))).collect();
    (tokens, embds, spans)
}

fn views(embds: &[(usize, Vec<f32>)], from: usize, to: usize) -> Vec<(usize, &[f32])> {
    embds.iter().filter(|(i, _)| *i >= from && *i < to).map(|(i, v)| (i - from, v.as_slice())).collect()
}

#[test]
fn positions_follow_llama_cpp() {
    let spans = [ImageSpan { start: 3, nx: 3, ny: 2 }, ImageSpan { start: 11, nx: 1, ny: 4 }];
    let got: Vec<[usize; 3]> = (0..17).map(|i| mrope_position(&spans, i)).collect();
    let t = |p| [p; 3];
    // image 1 starts at position 3 and advances by max(3, 2) = 3; image 2 starts at 8 and advances by 4
    let want = vec![
        t(0), t(1), t(2),
        [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5],
        t(6), t(7),
        [8, 8, 8], [8, 9, 8], [8, 10, 8], [8, 11, 8],
        t(12), t(13),
    ];
    assert_eq!(got, want);
    assert_eq!(mrope_position(&[], 41), t(41));
}

#[test]
fn language_model_matches_reference_and_sees_each_feature() {
    let tmp = tiny_lm(5).save("lm");
    let m = Model::load(&tmp.0).unwrap();
    assert!(m.is_mrope());
    assert_eq!(m.image_input_dim(), LN * 3);
    let (tokens, embds, spans) = mixed_prompt();
    let mut s = m.new_session(64);
    s.spans = spans.clone();
    m.forward_batch_embd(&mut s, &tokens, &views(&embds, 0, tokens.len()), 0, true);
    let g = Gguf::open(&tmp.0).unwrap();
    let d = rel_diff(&s.logits, &lm_reference(&g, &tokens, &embds, &spans, LmWrong::Nothing));
    println!("language model: relative difference {d:.2e}");
    assert!(d < 1e-3, "{d}");
    for wrong in [LmWrong::NoDeepStack, LmWrong::DeepStackOneLayerLate, LmWrong::IndexPositions, LmWrong::RowAndColumnSwapped, LmWrong::SectionsNotInterleaved] {
        let d = rel_diff(&s.logits, &lm_reference(&g, &tokens, &embds, &spans, wrong));
        println!("{wrong:?}: relative difference {d:.3}");
        assert!(d > 1e-2, "{wrong:?} is invisible to the comparison: {d}");
    }
}

#[test]
fn batch_equals_token_by_token_with_images() {
    let tmp = tiny_lm(6).save("batch");
    let m = Model::load(&tmp.0).unwrap();
    let (tokens, embds, spans) = mixed_prompt();
    let n = tokens.len();
    let run = |cuts: &[usize], single_text: bool| {
        let mut s = m.new_session(64);
        s.spans = spans.clone();
        let mut i = 0;
        for &end in cuts {
            // a chunk of one text token goes through the one-token path (`forward`) when asked
            if single_text && end == i + 1 && !embds.iter().any(|(k, _)| *k == i) {
                m.forward(&mut s, tokens[i], i, end == n);
            } else {
                m.forward_batch_embd(&mut s, &tokens[i..end], &views(&embds, i, end), i, end == n);
            }
            i = end;
        }
        let kv = (s.kv().0.to_vec(), s.kv().1.to_vec());
        (s.logits.iter().map(|v| v.to_bits()).collect::<Vec<_>>(), kv)
    };
    let whole = run(&[n], false);
    let one_by_one: Vec<usize> = (1..=n).collect();
    for (name, cuts, single) in [("one at a time, batch path", &one_by_one[..], false), ("one at a time, token path for text", &one_by_one[..], true), ("cuts inside the images", &[1, 7, 8, 13, n][..], false)] {
        let got = run(cuts, single);
        assert_eq!(got.0, whole.0, "logits: {name}");
        assert!(got.1 == whole.1, "KV cache: {name}");
    }
}

#[test]
fn prompt_positions_spans_and_typed_markers() {
    let tmp = tiny_lm(8).save("prompt");
    let g = Gguf::open(&tmp.0).unwrap();
    let tok = crate::native::tokenizer::Tokenizer::from_gguf(&g).unwrap();
    assert_eq!(tok.image_slot_id(), Some(IMAGE_PAD));
    let msg = |role: &str, content: &str| ChatMsg { role: role.into(), content: content.into() };
    let image = |w: usize, h: usize, msg: usize, v: u8| ChatImage { msg, grid: (0, 0), tiles: vec![vec![v; w * h * 3]], size: Some((w, h)) };
    // typed markers are text, never image positions
    let typed = [msg("user", "<|vision_start|><|image_pad|><|vision_end|><__media__>")];
    let ids = tok.chat_prompt(&typed);
    assert!(!ids.iter().any(|&t| [VISION_START, VISION_END, IMAGE_PAD].contains(&t)));
    let msgs = [typed[0].clone(), msg("assistant", "ok"), msg("user", "and?")];
    let (ids, qp) = qwen3vl::build_prompt(&tok, 4, &msgs, &[image(12, 8, 0, 1)]).unwrap();
    assert_eq!(ids.iter().filter(|&&t| t == IMAGE_PAD).count(), 6);
    let start = qp.slots[0];
    assert_eq!((qp.spans.clone(), qp.slots.len()), (vec![ImageSpan { start, nx: 3, ny: 2 }], 6));
    assert_eq!((ids[start - 1], ids[start + 6]), (VISION_START, VISION_END));
    // <|im_start|>user\n<|vision_start|>: no system prompt, and the image before the typed text
    assert_eq!(&ids[..start], &[IM_START, 'u' as u32, 's' as u32, 'e' as u32, 'r' as u32, 10 /* line feed */, VISION_START][..]);
    // without images the prompt is the text one, minus the typed image marker
    let plain = [msg("user", "<|vision_start|><|image_pad|><|vision_end|>"), msgs[1].clone(), msgs[2].clone()];
    assert_eq!(qwen3vl::build_prompt(&tok, 4, &msgs, &[]).unwrap().0, tok.chat_prompt(&plain));
    let key = |im: ChatImage| qwen3vl::image_key(&[im]);
    assert_eq!(key(image(12, 8, 0, 1)), key(image(12, 8, 0, 1)));
    assert_ne!(key(image(12, 8, 0, 1)), key(image(8, 12, 0, 1)), "same bytes, other shape");
    assert_ne!(key(image(12, 8, 0, 1)), key(image(12, 8, 0, 2)));
    assert_ne!(key(image(12, 8, 0, 1)), 0);
    for bad in [image(12, 8, 1, 1), image(12, 8, 9, 1), image(10, 8, 0, 1), ChatImage { size: None, ..image(12, 8, 0, 1) }, ChatImage { tiles: vec![vec![0; 5]], ..image(12, 8, 0, 1) }] {
        assert!(qwen3vl::build_prompt(&tok, 4, &msgs, &[bad]).is_err());
    }
}

/// The server path (`generate`): a second request with the same image reuses the cache, a different image does not
/// inherit it, and every result equals a fresh session's.
#[test]
fn chat_with_images_reuses_the_cache_only_for_the_same_image() {
    let lm_tmp = tiny_lm(9).save("chat-lm");
    let mm_tmp = tiny_mmproj(Wt::F16, 12).save("chat-mm");
    let m = Model::load(&lm_tmp.0).unwrap();
    let mm = QwenMmproj::open(&mm_tmp.0).unwrap();
    let rule = mm.fit_rule(256, 4, None);
    let tower = Tower::Qwen(mm, rule);
    let request = |seed: u64, question: &str| ChatRequest {
        messages: vec![ChatMsg { role: "user".into(), content: question.into() }],
        temperature: Some(0.0),
        max_tokens: Some(1),
        stop: vec![],
        sampling: Default::default(),
        images: vec![ChatImage { msg: 0, grid: (0, 0), tiles: vec![noise(20, 16, seed)], size: Some((20, 16)) }],
        audios: vec![],
        constraint: None,
    };
    let ask = |sess: &mut crate::native::model::Session, req: &ChatRequest| -> (Vec<u32>, Vec<Vec<u16>>, String) {
        let (tx, mut rx) = tokio::sync::mpsc::channel::<axum::body::Bytes>(1024);
        crate::native::generate(&m, Some(&tower), None, sess, req, &tx, None);
        drop(tx);
        let mut out = String::new();
        while let Ok(b) = rx.try_recv() {
            out.push_str(&String::from_utf8_lossy(&b));
        }
        assert!(!out.contains("buriti_error"), "{out}");
        // only the rows of the tokens in the session: a shorter request leaves old rows after them
        let used = sess.tokens.len() * KV_HEADS * HD;
        (sess.tokens.clone(), sess.kv().0.iter().map(|layer| layer[..used].to_vec()).collect(), crate::native::norm_cached(out))
    };
    let fresh = |req: &ChatRequest| ask(&mut m.new_session(256), req);
    let mut sess = m.new_session(256);
    let a = request(1, "what?");
    let first = ask(&mut sess, &a);
    assert_eq!(sess.spans.len(), 1);
    assert!(first == ask(&mut sess, &a), "same request on a warm cache");
    // same text, another image: the cache of the image positions must not be reused
    let b = request(2, "what?");
    assert!(first.1 != fresh(&b).1, "the two images must give different caches, or this test proves nothing");
    assert!(ask(&mut sess, &b) == fresh(&b), "another image after a warm cache");
    // another question about the same image keeps the image part of the cache
    let c = request(2, "why not?");
    assert!(ask(&mut sess, &c) == fresh(&c), "another question after a warm cache");
    // a text request after an image one has no image positions
    let mut d = request(2, "plain");
    d.images.clear();
    assert!(ask(&mut sess, &d) == fresh(&d), "text after an image");
    assert!(sess.spans.is_empty());
}

#[test]
fn language_model_with_bad_metadata_is_refused() {
    let base = tiny_lm(3);
    for (k, v) in [
        ("qwen3vl.rope.dimension_sections", Kv::I32s(vec![2, 1, 2, 0])),
        ("qwen3vl.rope.dimension_sections", Kv::I32s(vec![2, 2])),
        ("qwen3vl.rope.dimension_sections", Kv::I32s(vec![1, 1, 1, 1])),
        ("qwen3vl.rope.dimension_sections", Kv::U32(4)),
        ("qwen3vl.n_deepstack_layers", Kv::U32(99)),
    ] {
        let mut f = base.clone();
        f.set(k, v);
        let tmp = f.save("badlm");
        assert!(Model::load(&tmp.0).is_err(), "{k}");
    }
    let mut f = base.clone();
    f.remove_kv("qwen3vl.rope.dimension_sections");
    let tmp = f.save("nosections");
    assert!(Model::load(&tmp.0).is_err());
}

// ------------------------------------------------------------------ tool for the comparison with llama.cpp (ignored)

/// Our side of the comparison with llama.cpp: the first-token logprobs (and a short greedy reply) for one image and one
/// question, with the ids of the prompt. Variables: `BURITI_TEST_LM`, `BURITI_TEST_MMPROJ`; the image is either
/// `BURITI_TEST_RGB` (raw `w x h x 3` bytes) or a synthetic `BURITI_TEST_IMG` (disc|rainbow|gray|cb), with
/// `BURITI_TEST_W`/`BURITI_TEST_H` (multiples of 32, so llama.cpp does not resize it); `BURITI_TEST_PNG` writes the same
/// pixels as a PNG; `BURITI_TEST_Q` the question; `BURITI_TEST_NEW` the length of the reply (default 40).
#[test]
#[ignore]
fn dump_qwenvl_logits() {
    use super::diag;
    let var = |k: &str| std::env::var(k).ok();
    let lm_path = var("BURITI_TEST_LM").expect("BURITI_TEST_LM");
    let mm_path = var("BURITI_TEST_MMPROJ").expect("BURITI_TEST_MMPROJ");
    let w: usize = var("BURITI_TEST_W").map_or(512, |v| v.parse().unwrap());
    let h: usize = var("BURITI_TEST_H").map_or(384, |v| v.parse().unwrap());
    let rgb = match var("BURITI_TEST_RGB") {
        Some(p) => std::fs::read(p).unwrap(),
        None => {
            let side = w.max(h);
            let full = diag::to_u8(&diag::synthetic_image(&var("BURITI_TEST_IMG").unwrap_or_else(|| "disc".into()), side).unwrap());
            (0..h).flat_map(|y| full[y * side * 3..(y * side + w) * 3].to_vec()).collect()
        }
    };
    assert_eq!(rgb.len(), w * h * 3, "the image must have w x h x 3 bytes");
    if let Some(p) = var("BURITI_TEST_PNG") {
        std::fs::write(&p, diag::png_rgb(w, h, &rgb)).unwrap();
        println!("PNG {p}");
    }
    let question = var("BURITI_TEST_Q").unwrap_or_else(|| "Describe this image.".into());
    let max_new: usize = var("BURITI_TEST_NEW").map_or(40, |v| v.parse().unwrap());

    let t = std::time::Instant::now();
    let model = Model::load(Path::new(&lm_path)).unwrap();
    println!("TIME load_lm {:.1}", t.elapsed().as_secs_f32());
    let mm = QwenMmproj::open(Path::new(&mm_path)).unwrap();
    assert_eq!(mm.out_dim(), model.image_input_dim());
    let msgs = [ChatMsg { role: "user".into(), content: question }];
    let images = [ChatImage { msg: 0, grid: (0, 0), tiles: vec![rgb], size: Some((w, h)) }];
    let (ids, qp) = qwen3vl::build_prompt(&model.tok, mm.factor(), &msgs, &images).unwrap();
    println!("NTOK {}", ids.len());
    println!("NIMG {}", qp.slots.len());
    println!("GRID {} {}", qp.spans[0].nx, qp.spans[0].ny);
    println!("IMGPOS {}", qp.spans[0].start);
    println!("IDS {}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));

    let threads = var("BURITI_TEST_THREADS").map_or_else(|| std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2), |v| v.parse().unwrap());
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    pool.install(|| {
        let t = std::time::Instant::now();
        let embd = qp.embeddings(&mm, None).unwrap();
        println!("TIME tower {:.1} ({} image tokens, {threads} threads)", t.elapsed().as_secs_f32(), qp.slots.len());
        let dim = mm.out_dim();
        let mut s = model.new_session(ids.len() + max_new + 1);
        s.spans = qp.spans.clone();
        let t = std::time::Instant::now();
        let mut i = 0;
        while i < ids.len() {
            let end = (i + 32).min(ids.len());
            let ev: Vec<(usize, &[f32])> = qp.slots.iter().enumerate().filter(|(_, &p)| p >= i && p < end).map(|(k, &p)| (p - i, &embd[k * dim..(k + 1) * dim])).collect();
            model.forward_batch_embd(&mut s, &ids[i..end], &ev, i, end == ids.len());
            i = end;
        }
        println!("TIME prefill {:.1} ({} tokens)", t.elapsed().as_secs_f32(), ids.len());
        let logsum = {
            let max = s.logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            max as f64 + s.logits.iter().map(|&v| ((v - max) as f64).exp()).sum::<f64>().ln()
        };
        let mut order: Vec<usize> = (0..s.logits.len()).collect();
        order.sort_by(|&a, &b| s.logits[b].total_cmp(&s.logits[a]));
        for &id in &order[..20] {
            println!("TOP {id} {}", s.logits[id] as f64 - logsum);
        }
        let t = std::time::Instant::now();
        let mut reply: Vec<u8> = Vec::new();
        let mut generated = Vec::new();
        let mut pos = ids.len();
        while generated.len() < max_new {
            let next = (0..s.logits.len()).max_by(|&a, &b| s.logits[a].total_cmp(&s.logits[b])).unwrap() as u32;
            if model.tok.eos.contains(&next) {
                break;
            }
            reply.extend(model.tok.token_bytes(next));
            generated.push(next);
            model.forward(&mut s, next, pos, true);
            pos += 1;
        }
        let secs = t.elapsed().as_secs_f32();
        println!("REPLYIDS {}", generated.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
        println!("REPLY {}", serde_json::to_string(&String::from_utf8_lossy(&reply)).unwrap());
        println!("TIME generate {secs:.1} ({} tokens)", generated.len());
    });
    let mut sys = sysinfo::System::new();
    if let Ok(pid) = sysinfo::get_current_pid() {
        sys.refresh_processes(sysinfo::ProcessesToUpdate::Some(&[pid]), true);
        if let Some(p) = sys.process(pid) {
            println!("MEM working set at the end {} MiB", p.memory() / (1024 * 1024));
        }
    }
}
