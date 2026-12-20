//! Gemma 4 vision (a20 G4VIS): the tower on synthetic weights against a naive f64 reference written from the llama.cpp graph (`gemma4v.cpp`,
//! `build_vit`), the reference made wrong on purpose in every feature (the engine must be FAR from each variant: this is also what proves the
//! planted bugs of `gemma4v.rs`, `BURITI_PLANT_A20_G4VIS=6..19`, are seen), the size rule against hand-computed cases, the determinism over the
//! number of threads, the refusals of a malformed projector, and the `#[ignore]` tools for the real files (see the end of the file).
//! The language-model side (image vectors in place of token embeddings, planted 1 to 4) is in `native/gemma4_vision_tests.rs`.

use std::{
    path::{Path, PathBuf},
    sync::atomic::{AtomicU32, Ordering},
};

use super::{
    gemma4v::{self, EncodeOpts, G4Mmproj},
    ops::GeluMode,
};
use crate::{
    image::FitRule,
    native::{f16::f32_to_f16, gguf::Gguf, quant::dequant_row},
};

// ------------------------------------------------------------------ a tiny GGUF writer

#[derive(Clone)]
enum Kv {
    U32(u32),
    F32(f32),
    B(bool),
    S(String),
    F32s(Vec<f32>),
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
    fn tensor(&mut self, name: &str, dims: &[usize], ty: u32, data: Vec<u8>) {
        self.tensors.push(T { name: name.to_string(), dims: dims.to_vec(), ty, data });
    }
    fn f32t(&mut self, name: &str, dims: &[usize], v: &[f32]) {
        assert_eq!(v.len(), dims.iter().product::<usize>(), "{name}");
        self.tensor(name, dims, 0, v.iter().flat_map(|x| x.to_le_bytes()).collect());
    }
    fn remove(&mut self, name: &str) {
        self.tensors.retain(|t| t.name != name);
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
                Kv::F32s(x) => {
                    o.extend(9u32.to_le_bytes());
                    o.extend(6u32.to_le_bytes());
                    o.extend((x.len() as u64).to_le_bytes());
                    x.iter().for_each(|v| o.extend(v.to_le_bytes()));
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
        let p = std::env::temp_dir().join(format!("buriti-g4vis-{}-{n}-{tag}.gguf", std::process::id()));
        std::fs::write(&p, self.bytes()).unwrap();
        Tmp(p)
    }
}

/// A temporary file, removed when dropped (declare the owner of the mmap AFTER it).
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

const P: usize = 2; // patch
const POOL: usize = 3;
const FACTOR: usize = P * POOL; // 6
const VN: usize = 32; // tower width (a multiple of 32 so the Q8_0 matrices work)
const VFF: usize = 64;
const VL: usize = 2;
const VHEADS: usize = 4; // head size 8: two halves of 4, two pairs each
const ROWS: usize = 16; // rows of each position table
const PROJ: usize = 32; // width of the synthetic text model of `gemma4_tests` (e_like, b_like)

#[derive(Clone, Copy, PartialEq, Debug)]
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

/// What a matrix holds after the round trip through its storage type (the reference reads these values).
fn roundtrip(v: &[f32], w: Wt) -> Vec<f32> {
    let (ty, bytes) = encode_weights(v, w);
    let dtype = match ty {
        0 => crate::native::gguf::Dtype::F32,
        1 => crate::native::gguf::Dtype::F16,
        _ => crate::native::gguf::Dtype::Q8_0,
    };
    let mut out = vec![0f32; v.len()];
    dequant_row(dtype, &bytes, &mut out);
    out
}

/// The clamp scalars of one weight.
#[derive(Clone, Copy)]
struct Cl {
    in_min: f32,
    in_max: f32,
    out_min: f32,
    out_max: f32,
}

#[derive(Clone)]
struct Lin {
    w: Vec<f32>, // rows x cols, as the engine reads it (after the round trip)
    rows: usize,
    cols: usize,
    cl: Cl,
}

#[derive(Clone)]
struct Lay {
    ln1: Vec<f32>,
    q: Lin,
    k: Lin,
    v: Lin,
    o: Lin,
    qn: Vec<f32>,
    kn: Vec<f32>,
    apn: Vec<f32>,
    ln2: Vec<f32>,
    gate: Lin,
    up: Lin,
    down: Lin,
    fpn: Vec<f32>,
}

/// The weights of the synthetic projector as the reference reads them.
#[derive(Clone)]
struct Syn {
    wt: Wt,
    mean: [f32; 3],
    std: [f32; 3],
    patch: Vec<f32>, // VN x (3 P P)
    pos: Vec<f32>,   // 2 x ROWS x VN
    lays: Vec<Lay>,
    std_bias: Option<Vec<f32>>,
    std_scale: Option<Vec<f32>>,
    proj: Lin,
}

/// Builds the file and the reference weights together. `std` adds `v.std_bias` / `v.std_scale` (the 26B and 31B files have them).
fn tiny(wt: Wt, seed: u64, with_std: bool) -> (File, Syn) {
    let mut r = Rng(seed);
    let mut f = File::default();
    let (mean, stdv) = ([0.1f32, 0.0, 0.05], [1.0f32, 1.0, 1.0]);
    for (k, v) in [
        ("general.architecture", Kv::S("clip".into())),
        ("clip.has_vision_encoder", Kv::B(true)),
        ("clip.vision.projector_type", Kv::S("gemma4v".into())),
        ("clip.use_gelu", Kv::B(true)),
        ("clip.vision.image_size", Kv::U32((ROWS * P) as u32)),
        ("clip.vision.patch_size", Kv::U32(P as u32)),
        ("clip.vision.embedding_length", Kv::U32(VN as u32)),
        ("clip.vision.feed_forward_length", Kv::U32(VFF as u32)),
        ("clip.vision.block_count", Kv::U32(VL as u32)),
        ("clip.vision.attention.head_count", Kv::U32(VHEADS as u32)),
        ("clip.vision.projection_dim", Kv::U32(PROJ as u32)),
        ("clip.vision.attention.layer_norm_epsilon", Kv::F32(1e-6)),
        ("clip.vision.image_mean", Kv::F32s(mean.to_vec())),
        ("clip.vision.image_std", Kv::F32s(stdv.to_vec())),
    ] {
        f.kv(k, v);
    }
    let conv = if wt == Wt::F32 { Wt::F32 } else { Wt::F16 };
    let patch_raw = r.vec(VN * 3 * P * P, 0.4);
    let (ty, data) = encode_weights(&patch_raw, conv);
    f.tensor("v.patch_embd.weight", &[P, P, 3, VN], ty, data);
    let patch = roundtrip(&patch_raw, conv);
    let pos = r.vec(2 * ROWS * VN, 0.5);
    f.f32t("v.position_embd.weight", &[VN, ROWS, 2], &pos);

    // a clamp that bites: the bounds sit inside the range the values reach
    let clamp = |f: &mut File, prefix: &str, r: &mut Rng, in_hi: f32, out_hi: f32| -> Cl {
        let cl = Cl { in_min: -in_hi * (0.8 + 0.2 * r.next().abs()), in_max: in_hi * (0.8 + 0.2 * r.next().abs()), out_min: -out_hi * (0.8 + 0.2 * r.next().abs()), out_max: out_hi * (0.8 + 0.2 * r.next().abs()) };
        for (suffix, v) in [("input_min", cl.in_min), ("input_max", cl.in_max), ("output_min", cl.out_min), ("output_max", cl.out_max)] {
            f.f32t(&format!("{prefix}.{suffix}"), &[1], &[v]);
        }
        cl
    };
    let lin = |f: &mut File, prefix: String, rows: usize, cols: usize, r: &mut Rng, in_hi: f32, out_hi: f32| -> Lin {
        let raw = r.vec(rows * cols, 2.0 / (cols as f32).sqrt());
        let (ty, data) = encode_weights(&raw, wt);
        f.tensor(&format!("{prefix}.weight"), &[cols, rows], ty, data);
        let cl = clamp(f, &prefix, r, in_hi, out_hi);
        Lin { w: roundtrip(&raw, wt), rows, cols, cl }
    };
    let norm = |f: &mut File, name: String, n: usize, r: &mut Rng| -> Vec<f32> {
        let w: Vec<f32> = r.vec(n, 0.3).iter().map(|x| 1.0 + x).collect();
        f.f32t(&name, &[n], &w);
        w
    };
    let d = VN / VHEADS;
    let mut lays = Vec::new();
    for il in 0..VL {
        let nm = |s: &str| format!("v.blk.{il}.{s}");
        let ln1 = norm(&mut f, nm("ln1.weight"), VN, &mut r);
        let q = lin(&mut f, nm("attn_q"), VN, VN, &mut r, 1.0, 1.2);
        let k = lin(&mut f, nm("attn_k"), VN, VN, &mut r, 1.0, 1.2);
        let v = lin(&mut f, nm("attn_v"), VN, VN, &mut r, 1.0, 1.0);
        let o = lin(&mut f, nm("attn_out"), VN, VN, &mut r, 1.0, 0.8);
        let qn = norm(&mut f, nm("attn_q_norm.weight"), d, &mut r);
        let kn = norm(&mut f, nm("attn_k_norm.weight"), d, &mut r);
        let apn = norm(&mut f, nm("attn_post_norm.weight"), VN, &mut r);
        let ln2 = norm(&mut f, nm("ln2.weight"), VN, &mut r);
        let gate = lin(&mut f, nm("ffn_gate"), VFF, VN, &mut r, 1.0, 1.5);
        let up = lin(&mut f, nm("ffn_up"), VFF, VN, &mut r, 1.0, 1.5);
        let down = lin(&mut f, nm("ffn_down"), VN, VFF, &mut r, 0.3, 0.6);
        let fpn = norm(&mut f, nm("ffn_post_norm.weight"), VN, &mut r);
        lays.push(Lay { ln1, q, k, v, o, qn, kn, apn, ln2, gate, up, down, fpn });
    }
    let (mut std_bias, mut std_scale) = (None, None);
    if with_std {
        let b = r.vec(VN, 0.5);
        let s: Vec<f32> = r.vec(VN, 0.4).iter().map(|x| 1.0 + x).collect();
        f.f32t("v.std_bias", &[VN], &b);
        f.f32t("v.std_scale", &[VN], &s);
        std_bias = Some(b);
        std_scale = Some(s);
    }
    let proj = lin(&mut f, "mm.input_projection".into(), PROJ, VN, &mut r, 2.0, 3.0);
    (f, Syn { wt, mean, std: stdv, patch, pos, lays, std_bias, std_scale, proj })
}

// ------------------------------------------------------------------ the naive f64 reference

/// Switches that make the reference wrong in one feature.
#[derive(Clone, Copy, Default)]
struct Wrong {
    no_clip_in: bool,
    no_clip_out: bool,
    no_scale_2x1: bool,
    rope_swapped: bool,
    rope_whole_head: bool,
    pos_swapped: bool,
    scale_inv_sqrt: bool,
    no_qk_norm: bool,
    no_v_norm: bool,
    no_attn_post: bool,
    no_ffn_post: bool,
    pool_col_major: bool,
    no_sqrt_scale: bool,
}

fn rms(x: &[f64], w: Option<&[f32]>, eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let s = 1.0 / (ms + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * s * w.map_or(1.0, |w| w[i] as f64)).collect()
}

fn clin(l: &Lin, x: &[f64], wr: &Wrong) -> Vec<f64> {
    let xi: Vec<f64> = x.iter().map(|&v| if wr.no_clip_in { v } else { v.clamp(l.cl.in_min as f64, l.cl.in_max as f64) }).collect();
    (0..l.rows)
        .map(|o| {
            let y: f64 = (0..l.cols).map(|c| l.w[o * l.cols + c] as f64 * xi[c]).sum();
            if wr.no_clip_out {
                y
            } else {
                y.clamp(l.cl.out_min as f64, l.cl.out_max as f64)
            }
        })
        .collect()
}

fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// The tower on a `w` x `h` image, in f64, from the weights and the rules of `gemma4v.cpp`; `rgb` as 8-bit interleaved.
fn reference(s: &Syn, rgb: &[u8], w: usize, h: usize, wr: Wrong) -> Vec<f64> {
    let (gw, gh) = (w / P, h / P);
    let np = gw * gh;
    let d = VN / VHEADS;
    let eps = 1e-6f64;
    // patches and the position tables
    let mut x: Vec<Vec<f64>> = Vec::new();
    for i in 0..np {
        let (py, px) = (i / gw, i % gw);
        let mut col = vec![0f64; 3 * P * P];
        for c in 0..3 {
            for ky in 0..P {
                for kx in 0..P {
                    let v = rgb[((py * P + ky) * w + px * P + kx) * 3 + c] as f64 / 255.0;
                    let u = (v - s.mean[c] as f64) / s.std[c] as f64;
                    col[(c * P + ky) * P + kx] = if wr.no_scale_2x1 { u } else { 2.0 * u - 1.0 };
                }
            }
        }
        let mut e: Vec<f64> = (0..VN).map(|o| (0..3 * P * P).map(|c| s.patch[o * 3 * P * P + c] as f64 * col[c]).sum()).collect();
        let (tx, ty) = if wr.pos_swapped { (1, 0) } else { (0, 1) };
        for o in 0..VN {
            e[o] += s.pos[(tx * ROWS + px) * VN + o] as f64;
        }
        for o in 0..VN {
            e[o] += s.pos[(ty * ROWS + py) * VN + o] as f64;
        }
        x.push(e);
    }
    let rope = |v: &mut Vec<f64>, px: usize, py: usize| {
        for head in 0..VHEADS {
            let hd = &mut v[head * d..(head + 1) * d];
            if wr.rope_whole_head {
                // wrong: one rotation of the whole head with the pairs (i, i + d/2) and the column only
                for i in 0..d / 2 {
                    let ang = px as f64 * 100f64.powf(-(i as f64) / (d as f64 / 2.0));
                    let (sn, cs) = ang.sin_cos();
                    let (a, b) = (hd[i], hd[i + d / 2]);
                    hd[i] = a * cs - b * sn;
                    hd[i + d / 2] = a * sn + b * cs;
                }
                continue;
            }
            for half in 0..2 {
                let pos = if (half == 0) != wr.rope_swapped { px } else { py };
                for i in 0..d / 4 {
                    let ang = pos as f64 * 100f64.powf(-2.0 * i as f64 / (d as f64 / 2.0));
                    let (sn, cs) = ang.sin_cos();
                    let (a, b) = (hd[half * d / 2 + i], hd[half * d / 2 + i + d / 4]);
                    hd[half * d / 2 + i] = a * cs - b * sn;
                    hd[half * d / 2 + i + d / 4] = a * sn + b * cs;
                }
            }
        }
    };
    for l in &s.lays {
        let (mut qs, mut ks, mut vs) = (Vec::new(), Vec::new(), Vec::new());
        for (i, xr) in x.iter().enumerate() {
            let xn = rms(xr, Some(&l.ln1), eps);
            let (mut q, mut k, mut v) = (clin(&l.q, &xn, &wr), clin(&l.k, &xn, &wr), clin(&l.v, &xn, &wr));
            for head in 0..VHEADS {
                if !wr.no_qk_norm {
                    let qn = rms(&q[head * d..(head + 1) * d], Some(&l.qn), eps);
                    q[head * d..(head + 1) * d].copy_from_slice(&qn);
                    let kn = rms(&k[head * d..(head + 1) * d], Some(&l.kn), eps);
                    k[head * d..(head + 1) * d].copy_from_slice(&kn);
                }
                if !wr.no_v_norm {
                    let vn = rms(&v[head * d..(head + 1) * d], None, eps);
                    v[head * d..(head + 1) * d].copy_from_slice(&vn);
                }
            }
            rope(&mut q, i % gw, i / gw);
            rope(&mut k, i % gw, i / gw);
            qs.push(q);
            ks.push(k);
            vs.push(v);
        }
        let scale = if wr.scale_inv_sqrt { 1.0 / (d as f64).sqrt() } else { 1.0 };
        for i in 0..np {
            let mut att = vec![0f64; VN];
            for head in 0..VHEADS {
                let sc: Vec<f64> = (0..np).map(|j| scale * (0..d).map(|c| qs[i][head * d + c] * ks[j][head * d + c]).sum::<f64>()).collect();
                let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for c in 0..d {
                    att[head * d + c] = (0..np).map(|j| e[j] / z * vs[j][head * d + c]).sum();
                }
            }
            let mut o = clin(&l.o, &att, &wr);
            if !wr.no_attn_post {
                o = rms(&o, Some(&l.apn), eps);
            }
            x[i].iter_mut().zip(&o).for_each(|(a, b)| *a += b);
        }
        for xr in x.iter_mut() {
            let xn = rms(xr, Some(&l.ln2), eps);
            let g = clin(&l.gate, &xn, &wr);
            let u = clin(&l.up, &xn, &wr);
            let hid: Vec<f64> = g.iter().zip(&u).map(|(a, b)| gelu(*a) * b).collect();
            let mut f = clin(&l.down, &hid, &wr);
            if !wr.no_ffn_post {
                f = rms(&f, Some(&l.fpn), eps);
            }
            xr.iter_mut().zip(&f).for_each(|(a, b)| *a += b);
        }
    }
    // pooling, scale, standardisation, norm, projection
    let (ow, oh) = (gw / POOL, gh / POOL);
    let mut out = vec![Vec::new(); ow * oh];
    for oy in 0..oh {
        for ox in 0..ow {
            let mut acc = vec![0f64; VN];
            for ky in 0..POOL {
                for kx in 0..POOL {
                    acc.iter_mut().zip(&x[(oy * POOL + ky) * gw + ox * POOL + kx]).for_each(|(a, b)| *a += b);
                }
            }
            let mut v: Vec<f64> = acc.iter().map(|a| a / (POOL * POOL) as f64 * if wr.no_sqrt_scale { 1.0 } else { (VN as f64).sqrt() }).collect();
            if let (Some(b), Some(sc)) = (&s.std_bias, &s.std_scale) {
                v.iter_mut().enumerate().for_each(|(i, a)| *a = (*a - b[i] as f64) * sc[i] as f64);
            }
            let y = clin(&s.proj, &rms(&v, None, eps), &wr);
            let t = if wr.pool_col_major { ox * oh + oy } else { oy * ow + ox };
            out[t] = y;
        }
    }
    out.concat()
}

fn rel_diff(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let scale = b.iter().fold(0f64, |m, v| m.max(v.abs())).max(1e-9);
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0f64, f64::max) / scale
}

/// A deterministic 8-bit test image (not periodic, so patches differ).
fn image(w: usize, h: usize) -> Vec<u8> {
    (0..w * h * 3).map(|i| ((i * 37 + (i / 7) * 11 + (i / 91) * 5) % 251) as u8).collect()
}

const W: usize = 12; // 6 x 9 patches -> 2 x 3 tokens (not square: row and column differ)
const H: usize = 18;

fn all_wrongs() -> Vec<(&'static str, Wrong, bool)> {
    // (what, the variant, only meaningful with the standardisation)
    vec![
        ("input clamp", Wrong { no_clip_in: true, ..Default::default() }, false),
        ("output clamp", Wrong { no_clip_out: true, ..Default::default() }, false),
        ("pixels 2x - 1", Wrong { no_scale_2x1: true, ..Default::default() }, false),
        ("rope column/row swapped", Wrong { rope_swapped: true, ..Default::default() }, false),
        ("rope pairs of the whole head", Wrong { rope_whole_head: true, ..Default::default() }, false),
        ("position tables swapped", Wrong { pos_swapped: true, ..Default::default() }, false),
        ("attention scale 1/sqrt(d)", Wrong { scale_inv_sqrt: true, ..Default::default() }, false),
        ("Q and K norms", Wrong { no_qk_norm: true, ..Default::default() }, false),
        ("V norm", Wrong { no_v_norm: true, ..Default::default() }, false),
        ("post attention norm", Wrong { no_attn_post: true, ..Default::default() }, false),
        ("post FFN norm", Wrong { no_ffn_post: true, ..Default::default() }, false),
        ("pooled grid order", Wrong { pool_col_major: true, ..Default::default() }, false),
        ("sqrt(n_embd) after pooling", Wrong { no_sqrt_scale: true, ..Default::default() }, true),
    ]
}

fn run_case(wt: Wt, seed: u64, with_std: bool) {
    let (f, syn) = tiny(wt, seed, with_std);
    let tmp = f.save("tower");
    let m = G4Mmproj::open(&tmp.0).unwrap();
    assert_eq!((m.factor(), m.out_dim()), (FACTOR, PROJ));
    let rgb = image(W, H);
    let got = gemma4v::encode(&m, &rgb, W, H, None).unwrap();
    assert_eq!(got.len(), 6 * PROJ, "2 x 3 pooled tokens");
    let want = reference(&syn, &rgb, W, H, Wrong::default());
    let d = rel_diff(&got, &want);
    eprintln!("{wt:?} std={with_std}: engine vs f64 reference {d:.2e}");
    assert!(d < 2e-4, "{wt:?}: the tower is far from the reference: {d}");
    for (what, wr, needs_std) in all_wrongs() {
        if needs_std && !with_std {
            continue;
        }
        let dw = rel_diff(&got, &reference(&syn, &rgb, W, H, wr));
        eprintln!("  {what}: {dw:.3e}");
        assert!(dw > 2e-3, "'{what}' is not seen by the comparison (difference {dw}); the planted bug of the same feature would not be caught");
    }
}

#[test]
fn gemma4v_tower_matches_the_f64_reference_f32() {
    run_case(Wt::F32, 11, false);
}

#[test]
fn gemma4v_tower_matches_the_f64_reference_f16_and_q8() {
    run_case(Wt::F16, 12, false);
    run_case(Wt::Q8, 13, false);
}

#[test]
fn gemma4v_tower_with_the_standardisation_of_the_larger_files() {
    run_case(Wt::F32, 14, true);
}

/// The tower reads other image sizes the same way: a square one, a wide one, a single token (the smallest).
#[test]
fn gemma4v_tower_other_grids() {
    let (f, syn) = tiny(Wt::F32, 21, false);
    let tmp = f.save("grids");
    let m = G4Mmproj::open(&tmp.0).unwrap();
    for (w, h) in [(18, 18), (30, 6), (6, 6), (6, 24)] {
        let rgb = image(w, h);
        let got = gemma4v::encode(&m, &rgb, w, h, None).unwrap();
        let want = reference(&syn, &rgb, w, h, Wrong::default());
        assert_eq!(got.len(), (w / FACTOR) * (h / FACTOR) * PROJ);
        let d = rel_diff(&got, &want);
        assert!(d < 2e-4, "{w}x{h}: {d}");
    }
}

/// The exact tanh GELU and the f16 table of ggml give nearby, not equal, results (llama.cpp's own noise); both stay close to the reference.
#[test]
fn gemma4v_gelu_modes_stay_close() {
    let (f, syn) = tiny(Wt::F32, 22, false);
    let tmp = f.save("gelu");
    let m = G4Mmproj::open(&tmp.0).unwrap();
    let rgb = image(W, H);
    let a = gemma4v::encode_with(&m, &rgb, W, H, None, EncodeOpts { gelu: GeluMode::Exact }).unwrap();
    let b = gemma4v::encode_with(&m, &rgb, W, H, None, EncodeOpts { gelu: GeluMode::GgmlF16Table }).unwrap();
    let want = reference(&syn, &rgb, W, H, Wrong::default());
    assert!(rel_diff(&a, &want) < 2e-4);
    let d = rel_diff(&b, &want);
    assert!(d > 1e-7 && d < 5e-2, "f16-table GELU: {d}");
}

/// Floats in [0, 1] taken as they are (the `llama-mtmd-debug` input) equal the 8-bit path on pixels that are exact 8-bit values (mean 0.1/0.0/0.05 of
/// the synthetic file would change them, so this test uses a file with mean 0 and std 1).
#[test]
fn gemma4v_unit_float_input_equals_the_byte_input() {
    let (mut f, _syn) = tiny(Wt::F32, 23, false);
    for (k, v) in f.kv.iter_mut() {
        if k == "clip.vision.image_mean" {
            *v = Kv::F32s(vec![0.0; 3]);
        }
    }
    let tmp = f.save("unit");
    let m = G4Mmproj::open(&tmp.0).unwrap();
    let rgb = image(W, H);
    let pix: Vec<f32> = rgb.iter().map(|&v| v as f32 / 255.0).collect();
    let a = gemma4v::encode(&m, &rgb, W, H, None).unwrap();
    let b = gemma4v::encode_unit(&m, &pix, W, H, None, EncodeOpts::default()).unwrap();
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()));
}

/// The result does not depend on the number of threads (every value is computed by one thread in a fixed order).
#[test]
fn gemma4v_tower_is_the_same_on_one_and_three_threads() {
    let (f, _syn) = tiny(Wt::Q8, 24, true);
    let tmp = f.save("threads");
    let m = G4Mmproj::open(&tmp.0).unwrap();
    let rgb = image(W, H);
    let run = |n: usize| rayon::ThreadPoolBuilder::new().num_threads(n).build().unwrap().install(|| gemma4v::encode(&m, &rgb, W, H, None).unwrap());
    let (a, b) = (run(1), run(3));
    assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "the result depends on the thread count");
}

#[test]
fn gemma4v_cancel_and_bad_sizes_are_errors() {
    let (f, _syn) = tiny(Wt::F32, 25, false);
    let tmp = f.save("errors");
    let m = G4Mmproj::open(&tmp.0).unwrap();
    let rgb = image(W, H);
    assert!(gemma4v::encode(&m, &rgb, W, H, Some(&|| true)).unwrap_err().contains("cancelled"));
    assert!(gemma4v::encode(&m, &rgb, 13, 18, None).is_err()); // not a multiple of the factor
    assert!(gemma4v::encode(&m, &rgb[..rgb.len() - 3], W, H, None).is_err()); // wrong byte count
    assert!(gemma4v::encode(&m, &[], 0, 0, None).is_err());
    // more columns than the position table has rows
    let wide = (ROWS + 1) * P * POOL;
    assert!(gemma4v::encode(&m, &vec![0u8; wide * FACTOR * 3], wide, FACTOR, None).is_err());
}

#[test]
fn gemma4v_malformed_projectors_are_refused() {
    let (base, _syn) = tiny(Wt::F32, 26, false);
    assert!(G4Mmproj::open(&base.save("ok").0).is_ok());
    let try_file = |tag: &str, f: &File| G4Mmproj::open(&f.save(tag).0).map(|_| ()).unwrap_err();
    // a missing tensor
    for name in ["v.blk.1.attn_q_norm.weight", "mm.input_projection.weight", "v.patch_embd.weight", "v.position_embd.weight", "v.blk.0.ln2.weight", "v.blk.1.ffn_down.weight"] {
        let mut f = base.clone();
        f.remove(name);
        let e = try_file("missing", &f);
        assert!(e.contains("missing") || e.contains("tensor"), "{name}: {e}");
    }
    // a layer scale is refused (llama.cpp would apply it; this tower does not)
    let mut f = base.clone();
    f.f32t("v.blk.0.out_scale.weight", &[1], &[0.5]);
    assert!(try_file("scale", &f).contains("layer scale"));
    // a half standardisation
    let mut f = base.clone();
    f.f32t("v.std_bias", &[VN], &vec![0.0; VN]);
    assert!(try_file("halfstd", &f).contains("together"));
    // a head size that is not a multiple of 4 (32 / 16 = 2)
    let mut f = base.clone();
    for (k, v) in f.kv.iter_mut() {
        if k == "clip.vision.attention.head_count" {
            *v = Kv::U32(16);
        }
    }
    assert!(try_file("heads16", &f).contains("hyperparameters"));
    // a zero std, a missing key, a wrong projector, a truncated tensor
    let mut f = base.clone();
    for (k, v) in f.kv.iter_mut() {
        if k == "clip.vision.image_std" {
            *v = Kv::F32s(vec![1.0, 0.0, 1.0]);
        }
    }
    assert!(try_file("std0", &f).contains("hyperparameters"));
    let mut f = base.clone();
    f.kv.retain(|(k, _)| k != "clip.vision.block_count");
    try_file("nokey", &f);
    let mut f = base.clone();
    for (k, v) in f.kv.iter_mut() {
        if k == "clip.vision.projector_type" {
            *v = Kv::S("qwen3vl_merger".into());
        }
    }
    let tmp = f.save("proj");
    let g = Gguf::open(&tmp.0).unwrap();
    assert!(!gemma4v::is_gemma4v(&g));
    assert!(G4Mmproj::from_gguf(g).is_err());
    let tmp = base.save("trunc");
    let bytes = std::fs::read(&tmp.0).unwrap();
    std::fs::write(&tmp.0, &bytes[..bytes.len() - 64]).unwrap();
    assert!(G4Mmproj::open(&tmp.0).is_err());
    // a table whose slices are not two
    let mut f = base.clone();
    f.remove("v.position_embd.weight");
    f.f32t("v.position_embd.weight", &[VN, ROWS, 1], &vec![0.0; VN * ROWS]);
    assert!(try_file("pos1", &f).contains("position_embd"));
}

// ------------------------------------------------------------------ the size rule

fn rule() -> FitRule {
    // 70 to 280 tokens of 48 x 48 pixels, as `fit_rule` builds it for a large context
    FitRule { factor: 48, min_pixels: 70 * 2304, max_pixels: 280 * 2304 }
}

/// Hand-computed cases of llama.cpp's `calc_size_preserved_ratio` with `image_round_half_even = false` (align 48, 70 to 280 tokens).
#[test]
fn gemma4v_size_rule_hand_computed() {
    let r = rule();
    // 640 x 480: 13.33 -> 13 (624) and 10 (480); the area 299 520 is inside the limits
    assert_eq!(r.fit(640, 480), (624, 480));
    // 1080 x 240: 22.5 rounds AWAY from zero to 23 (1104), not to the even 22 (1056); 5 -> 240; the area 264 960 is inside
    assert_eq!(r.fit(1080, 240), (1104, 240));
    // 1080 x 1920 is too large: beta = sqrt(1080 * 1920 / 645 120) = 1.79285; 1920 / beta = 1070.9 -> 22 x 48 = 1056; 1080 / beta = 602.4 -> 12 x 48 = 576
    assert_eq!(r.fit(1080, 1920), (576, 1056));
    // 48 x 48 is too small: beta = sqrt(161 280 / 2304) = 8.3666; 48 * beta = 401.6 -> ceil to 9 x 48 = 432 on both sides
    assert_eq!(r.fit(48, 48), (432, 432));
    // 20000 x 48: beta = 1.2198; the width becomes 341 x 48 = 16368, the height stays 48; the area 785 664 still exceeds the limit, so the long side is
    // cut to max_pixels / 48 / 48 * 48 = 13 440
    assert_eq!(r.fit(20000, 48), (13440, 48));
    assert_eq!(r.fit(0, 10), (0, 0));
    // every result is accepted by the rule's own check
    for (w, h) in [(640, 480), (1080, 240), (1080, 1920), (48, 48), (333, 777), (4000, 3000), (100, 100)] {
        let (a, b) = r.fit(w, h);
        assert!(r.accepts(a, b), "{w}x{h} -> {a}x{b}");
    }
}

/// Only the Gemma 4 step (48) rounds a tie away from zero; the other towers keep half to even (`BURITI_PLANT_A27_G4VIS=1` makes 48 even too).
#[test]
fn gemma4v_ties_round_away_and_other_steps_stay_even() {
    // 1080 / 48 = 22.5 -> 23 (the even rule would give 22)
    assert_eq!(rule().fit(1080, 240), (1104, 240));
    // 1008 / 32 = 31.5 -> 32 (even) and 272 / 32 = 8.5 -> 8 (even; away from zero would give 9)
    let other = FitRule { factor: 32, min_pixels: 32 * 32, max_pixels: 1024 * 1024 };
    assert_eq!(other.fit(1008, 272), (1024, 256));
}

#[test]
fn gemma4v_fit_rule_follows_the_context_and_the_override() {
    let (f, _syn) = tiny(Wt::F32, 27, false);
    let tmp = f.save("fit");
    // the synthetic factor is 6 (patch 2, pool 3): token counts are in units of factor^2
    let m = G4Mmproj::open(&tmp.0).unwrap();
    let a = 36;
    let big = m.fit_rule(32768, 2, None);
    assert_eq!((big.factor, big.min_pixels, big.max_pixels), (6, 70 * a, 280 * a));
    assert_eq!(m.fit_rule(32768, 16, Some(1120)).max_pixels, 1120 * a); // override, up to llama.cpp's maximum
    assert_eq!(m.fit_rule(32768, 2, Some(5000)).max_pixels, 1120 * a); // never above 1120
    assert_eq!(m.fit_rule(400, 2, None).max_pixels, 200usize.clamp(70, 1120) * a); // half of a small context
    let tiny_ctx = m.fit_rule(64, 2, None);
    assert_eq!(tiny_ctx.max_pixels, 70 * a); // never below llama.cpp's smallest
    assert!(tiny_ctx.min_pixels <= tiny_ctx.max_pixels);
}

// ------------------------------------------------------------------ tools for the real files (ignored)

/// The tower on the real E2B/E4B mmproj with a synthetic image, printing the numbers to compare with `llama-mtmd-debug`:
/// `BURITI_TEST_MMPROJ=<file> [BURITI_TEST_IMG=rainbow] [BURITI_TEST_N=480] [BURITI_TEST_GELU=f16] cargo test real_g4v_tower -- --ignored --nocapture`
/// (the image is a square of `N` pixels, a multiple of 48, floats in [0, 1] fed as they are, like `mtmd_debug_encode_image`). It prints the shape,
/// the sum, the mean of the absolute values and the first and last values of the pooled output (`mm_out`), and the time.
#[test]
#[ignore]
fn real_g4v_tower() {
    let path = std::env::var("BURITI_TEST_MMPROJ").expect("BURITI_TEST_MMPROJ");
    let kind = std::env::var("BURITI_TEST_IMG").unwrap_or_else(|_| "rainbow".into());
    let n: usize = std::env::var("BURITI_TEST_N").map_or(480, |v| v.parse().unwrap());
    let opts = EncodeOpts { gelu: if std::env::var("BURITI_TEST_GELU").is_ok_and(|v| v == "f16") { GeluMode::GgmlF16Table } else { GeluMode::Exact } };
    let t = std::time::Instant::now();
    let m = G4Mmproj::open(Path::new(&path)).expect("open the mmproj");
    println!("LOAD {:.1}s {:?}", t.elapsed().as_secs_f32(), m);
    let pix = super::diag::synthetic_image(&kind, n).unwrap();
    let t = std::time::Instant::now();
    let out = gemma4v::encode_unit(&m, &pix, n, n, None, opts).unwrap();
    let toks = out.len() / m.out_dim();
    println!("TOWER {:.1}s {} tokens x {}", t.elapsed().as_secs_f32(), toks, m.out_dim());
    let sum: f64 = out.iter().map(|&v| v as f64).sum();
    let mean_abs: f64 = out.iter().map(|&v| (v as f64).abs()).sum::<f64>() / out.len() as f64;
    println!("SUM {sum:.4}");
    println!("MEANABS {mean_abs:.6}");
    println!("FIRST {:?}", &out[..4]);
    println!("LAST {:?}", &out[out.len() - 4..]);
    assert!(out.iter().all(|v| v.is_finite()));
}

/// The whole path on the real files: the text model and its mmproj, one image, one question; prints the ids of the prompt, the top log
/// probabilities of the first token and a short greedy reply, for the comparison with llama.cpp (`llama-server --mmproj`, same RGB bytes).
/// Variables: `BURITI_TEST_LM`, `BURITI_TEST_MMPROJ`; the image is `BURITI_TEST_RGB` (raw `w x h x 3` bytes, sizes `BURITI_TEST_W`/`_H`, multiples
/// of 48) or a synthetic `BURITI_TEST_IMG` (disc|rainbow|gray|cb); `BURITI_TEST_PNG` writes the same pixels as a PNG for llama-server; `BURITI_TEST_Q`;
/// `BURITI_TEST_NEW` (default 40). Run with `--ignored --nocapture`; one real model at a time, below 5 GB, through `night/safe-run.ps1`.
#[test]
#[ignore]
fn dump_g4vis_logits() {
    use super::{diag, qwen3vl};
    use crate::{
        engine::ChatMsg,
        image::ChatImage,
        native::model::Model,
    };
    let var = |k: &str| std::env::var(k).ok();
    let lm_path = var("BURITI_TEST_LM").expect("BURITI_TEST_LM");
    let mm_path = var("BURITI_TEST_MMPROJ").expect("BURITI_TEST_MMPROJ");
    let w: usize = var("BURITI_TEST_W").map_or(672, |v| v.parse().unwrap());
    let h: usize = var("BURITI_TEST_H").map_or(480, |v| v.parse().unwrap());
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
    assert!(model.is_gemma4());
    let mm = G4Mmproj::open(Path::new(&mm_path)).unwrap();
    assert_eq!(mm.out_dim(), model.image_input_dim());
    let msgs = [ChatMsg { role: "user".into(), content: question }];
    let images = [ChatImage { msg: 0, grid: (0, 0), tiles: vec![rgb], size: Some((w, h)) }];
    let (ids, qp) = qwen3vl::build_prompt(&model.tok, mm.factor(), &msgs, &images).unwrap();
    println!("NTOK {}", ids.len());
    println!("NIMG {}", qp.slots.len());
    println!("GRID {} {}", qp.spans[0].nx, qp.spans[0].ny);
    println!("IMGPOS {}", qp.spans[0].start);
    println!("IDS {}", ids.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    let t = std::time::Instant::now();
    let dim = mm.out_dim();
    let mut embd = Vec::new();
    for im in &qp.images {
        let (iw, ih) = im.size.unwrap();
        embd.extend(gemma4v::encode(&mm, &im.tiles[0], iw, ih, None).unwrap());
    }
    println!("TIME tower {:.1} ({} image tokens)", t.elapsed().as_secs_f32(), qp.slots.len());
    let mut s = model.new_session(ids.len() + max_new + 1);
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
    println!("REPLYIDS {}", generated.iter().map(u32::to_string).collect::<Vec<_>>().join(","));
    println!("REPLY {}", serde_json::to_string(&String::from_utf8_lossy(&reply)).unwrap());
}
