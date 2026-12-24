//! Tests of the Wan DiT: a naive f64 implementation of the same graph (own loops, own RoPE by exp/ln, full softmax matrices,
//! per-token time embeddings with no grouping) is run on a synthetic tiny model with the same structure as the 5B (2 blocks,
//! dim 32, 2 heads of 16, text 8 rows, 3 latent channels) and the f32 engine must agree, with the matrices stored as F32
//! and as Q8_0 inside a real GGUF byte stream. Planted bugs: `BURITI_PLANT_A23_WANDIT=1..16` (list in the decision draft);
//! each must fail at least one test below.

use super::super::wan_attn;
use super::super::wan_rope::{axis_dims, Rope};
use super::super::wan_weights::{dtype_from_ggml, WanGguf};
use super::*;
use crate::imagegen::weights::f32_to_f16_bits;
use crate::native::gguf::Dtype;
use crate::native::quant::{dequant_row, f16_to_f32};
use std::collections::BTreeMap;
use std::sync::atomic::AtomicBool;

// ---------------------------------------------------------------------------------------------------------------------
// random numbers and helpers

fn fnv(s: &str) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for b in s.bytes() {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// uniform in [-1, 1)
fn lcg(state: &mut u64) -> f32 {
    *state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
    (((*state >> 40) as u32) as f32 / (1u32 << 24) as f32) * 2.0 - 1.0
}

fn rand_vec(seed: u64, n: usize, amp: f32) -> Vec<f32> {
    let mut s = seed ^ 0x9e3779b97f4a7c15;
    (0..n).map(|_| lcg(&mut s) * amp).collect()
}

fn close(a: &[f32], b: &[f64], tol: f64, what: &str) {
    assert_eq!(a.len(), b.len(), "{what}: length");
    let scale = b.iter().fold(1.0f64, |m, v| m.max(v.abs()));
    let mut worst = 0f64;
    for (x, y) in a.iter().zip(b) {
        assert!(x.is_finite(), "{what}: non-finite output");
        worst = worst.max((*x as f64 - y).abs());
    }
    assert!(worst / scale < tol, "{what}: max abs difference {worst:.3e} (scale {scale:.3}) exceeds {tol:.1e}");
}

// ---------------------------------------------------------------------------------------------------------------------
// a synthetic model as a real GGUF byte stream

#[derive(Clone, Copy, PartialEq)]
enum Mode {
    Plain,
    Mixed,
}

#[derive(Clone, Copy, PartialEq)]
enum Kind {
    Mat,
    Bias,
    NormW,
    Mod,
    Patch,
}

struct Tn {
    shape: Vec<usize>,
    eff: Vec<f32>,
    dtype: Dtype,
    bytes: Vec<u8>,
}

struct Syn {
    cfg: WanConfig,
    t: BTreeMap<String, Tn>,
}

fn tiny_cfg() -> WanConfig {
    WanConfig { dim: 32, ffn_dim: 64, heads: 2, layers: 2, in_dim: 3, out_dim: 3, freq_dim: 16, text_dim: 32, text_len: 8, patch: [1, 2, 2], eps: 1e-6 }
}

fn tensor_list(c: &WanConfig) -> Vec<(String, Vec<usize>, Kind)> {
    let d = c.dim;
    let mut v: Vec<(String, Vec<usize>, Kind)> = Vec::new();
    let lin = |v: &mut Vec<(String, Vec<usize>, Kind)>, name: String, o: usize, i: usize| {
        v.push((format!("{name}.weight"), vec![o, i], Kind::Mat));
        v.push((format!("{name}.bias"), vec![o], Kind::Bias));
    };
    v.push(("patch_embedding.weight".into(), vec![d, c.in_dim, 1, 2, 2], Kind::Patch));
    v.push(("patch_embedding.bias".into(), vec![d], Kind::Bias));
    lin(&mut v, "text_embedding.0".into(), d, c.text_dim);
    lin(&mut v, "text_embedding.2".into(), d, d);
    lin(&mut v, "time_embedding.0".into(), d, c.freq_dim);
    lin(&mut v, "time_embedding.2".into(), d, d);
    lin(&mut v, "time_projection.1".into(), 6 * d, d);
    for i in 0..c.layers {
        let p = format!("blocks.{i}");
        v.push((format!("{p}.modulation"), vec![1, 6, d], Kind::Mod));
        for a in ["self_attn", "cross_attn"] {
            for m in ["q", "k", "v", "o"] {
                lin(&mut v, format!("{p}.{a}.{m}"), d, d);
            }
            v.push((format!("{p}.{a}.norm_q.weight"), vec![d], Kind::NormW));
            v.push((format!("{p}.{a}.norm_k.weight"), vec![d], Kind::NormW));
        }
        v.push((format!("{p}.norm3.weight"), vec![d], Kind::NormW));
        v.push((format!("{p}.norm3.bias"), vec![d], Kind::Bias));
        lin(&mut v, format!("{p}.ffn.0"), c.ffn_dim, d);
        lin(&mut v, format!("{p}.ffn.2"), d, c.ffn_dim);
    }
    lin(&mut v, "head.head".into(), 4 * c.out_dim, d);
    v.push(("head.modulation".into(), vec![1, 2, d], Kind::Mod));
    v
}

fn encode(vals: &[f32], dtype: Dtype) -> (Vec<u8>, Vec<f32>) {
    match dtype {
        Dtype::F32 => (vals.iter().flat_map(|v| v.to_le_bytes()).collect(), vals.to_vec()),
        Dtype::F16 => (vals.iter().flat_map(|v| f32_to_f16_bits(*v).to_le_bytes()).collect(), vals.iter().map(|v| f16_to_f32(f32_to_f16_bits(*v))).collect()),
        Dtype::Q8_0 => {
            let mut bytes = Vec::new();
            let mut eff = Vec::new();
            for blk in vals.chunks(32) {
                let amax = blk.iter().fold(0f32, |m, v| m.max(v.abs()));
                let df = f16_to_f32(f32_to_f16_bits(amax / 127.0));
                bytes.extend(f32_to_f16_bits(amax / 127.0).to_le_bytes());
                for v in blk {
                    let q = if df == 0.0 { 0 } else { (v / df).round().clamp(-127.0, 127.0) as i32 };
                    bytes.push(q as i8 as u8);
                    eff.push(q as f32 * df);
                }
            }
            (bytes, eff)
        }
        _ => unreachable!(),
    }
}

fn make_syn(cfg: WanConfig, mode: Mode, seed: u64) -> Syn {
    let mut t = BTreeMap::new();
    for (name, shape, kind) in tensor_list(&cfg) {
        let n: usize = shape.iter().product();
        let mut vals = rand_vec(fnv(&name) ^ seed, n, 1.0);
        match kind {
            Kind::Mat => vals.iter_mut().for_each(|v| *v *= 0.35),
            Kind::Bias => vals.iter_mut().for_each(|v| *v *= 0.15),
            Kind::NormW => vals.iter_mut().for_each(|v| *v = 1.0 + 0.3 * *v),
            Kind::Mod => vals.iter_mut().for_each(|v| *v *= 0.6),
            Kind::Patch => vals.iter_mut().for_each(|v| *v *= 0.4),
        }
        let cols = *shape.last().unwrap();
        let dtype = match (mode, kind) {
            (Mode::Plain, _) | (_, Kind::Patch) => Dtype::F32,
            (Mode::Mixed, Kind::Mat) => {
                if cols % 32 == 0 {
                    Dtype::Q8_0
                } else {
                    Dtype::F16
                }
            }
            (Mode::Mixed, _) => Dtype::F16,
        };
        let (bytes, eff) = encode(&vals, dtype);
        t.insert(name, Tn { shape, eff, dtype, bytes });
    }
    Syn { cfg, t }
}

fn put_str(v: &mut Vec<u8>, s: &str) {
    v.extend((s.len() as u64).to_le_bytes());
    v.extend(s.as_bytes());
}

/// A GGUF v3 byte stream: one metadata key, the given tensor infos (`dims` in GGUF order), then the data.
fn raw_gguf(infos: &[(String, Vec<u64>, u32, u64)], data: &[u8]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend(b"GGUF");
    v.extend(3u32.to_le_bytes());
    v.extend((infos.len() as u64).to_le_bytes());
    v.extend(1u64.to_le_bytes());
    put_str(&mut v, "general.architecture");
    v.extend(8u32.to_le_bytes());
    put_str(&mut v, "wan");
    for (n, dims, ty, off) in infos {
        put_str(&mut v, n);
        v.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            v.extend(d.to_le_bytes());
        }
        v.extend(ty.to_le_bytes());
        v.extend(off.to_le_bytes());
    }
    while v.len() % 32 != 0 {
        v.push(0);
    }
    v.extend(data);
    v
}

fn gguf_of(syn: &Syn, skip: Option<&str>) -> Vec<u8> {
    let mut infos = Vec::new();
    let mut data: Vec<u8> = Vec::new();
    for (name, t) in &syn.t {
        if Some(name.as_str()) == skip {
            continue;
        }
        while data.len() % 32 != 0 {
            data.push(0);
        }
        let dims: Vec<u64> = t.shape.iter().rev().map(|d| *d as u64).collect();
        infos.push((name.clone(), dims, t.dtype.ggml_id(), data.len() as u64));
        data.extend(&t.bytes);
    }
    raw_gguf(&infos, &data)
}

// ---------------------------------------------------------------------------------------------------------------------
// the f64 reference

struct Rf<'a> {
    s: &'a Syn,
}

impl<'a> Rf<'a> {
    fn w(&self, name: &str) -> &Vec<f32> {
        &self.s.t[name].eff
    }
    fn lin(&self, name: &str, x: &[f64], t: usize, outn: usize, inn: usize) -> Vec<f64> {
        let w = self.w(&format!("{name}.weight"));
        let b = self.w(&format!("{name}.bias"));
        let mut y = vec![0f64; t * outn];
        for r in 0..t {
            for o in 0..outn {
                let mut s = b[o] as f64;
                for i in 0..inn {
                    s += x[r * inn + i] * w[o * inn + i] as f64;
                }
                y[r * outn + o] = s;
            }
        }
        y
    }
}

fn r_ln(row: &[f64]) -> Vec<f64> {
    let n = row.len() as f64;
    let m = row.iter().sum::<f64>() / n;
    let var = row.iter().map(|v| (v - m) * (v - m)).sum::<f64>() / n;
    row.iter().map(|v| (v - m) / (var + 1e-6).sqrt()).collect()
}

fn r_rms(row: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = row.iter().map(|v| v * v).sum::<f64>() / row.len() as f64;
    row.iter().zip(w).map(|(v, w)| v / (ms + 1e-6).sqrt() * *w as f64).collect()
}

fn r_gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

fn r_silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}

/// rotates the head vector `hv` for the grid position (f, h, w) with complex arithmetic, frequencies by exp/ln
fn r_rope(hv: &[f64], f: usize, h: usize, w: usize) -> Vec<f64> {
    let dh = hv.len();
    let d6 = dh / 6;
    let dims = [dh - 4 * d6, 2 * d6, 2 * d6];
    let pos = [f, h, w];
    let mut out = hv.to_vec();
    let mut p = 0;
    for a in 0..3 {
        for j in 0..dims[a] / 2 {
            let freq = (-(10000f64).ln() * (2 * j) as f64 / dims[a] as f64).exp();
            let ang = pos[a] as f64 * freq;
            let (re, im) = (hv[2 * p], hv[2 * p + 1]);
            out[2 * p] = re * ang.cos() - im * ang.sin();
            out[2 * p + 1] = re * ang.sin() + im * ang.cos();
            p += 1;
        }
    }
    out
}

fn r_attn(q: &[f64], k: &[f64], v: &[f64], nq: usize, nk: usize, heads: usize, dh: usize) -> Vec<f64> {
    let dim = heads * dh;
    let mut out = vec![0f64; nq * dim];
    for hd in 0..heads {
        for i in 0..nq {
            let mut sc: Vec<f64> = (0..nk).map(|j| (0..dh).map(|d| q[i * dim + hd * dh + d] * k[j * dim + hd * dh + d]).sum::<f64>() / (dh as f64).sqrt()).collect();
            let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
            sc.iter_mut().for_each(|s| *s = (*s - mx).exp());
            let z: f64 = sc.iter().sum();
            for d in 0..dh {
                out[i * dim + hd * dh + d] = (0..nk).map(|j| sc[j] / z * v[j * dim + hd * dh + d]).sum();
            }
        }
    }
    out
}

/// `tper` = the timestep of every token (token order f, h, w); `ctx [len, text_dim]`
fn ref_forward(s: &Syn, x: &[f32], dims: [usize; 4], tper: &[f32], ctx: &[f32], len: usize) -> Vec<f64> {
    let rf = Rf { s };
    let c = &s.cfg;
    let (d, heads) = (c.dim, c.heads);
    let dh = d / heads;
    let [ch, f, h, w] = dims;
    let (hp, wp) = (h / 2, w / 2);
    let n = f * hp * wp;
    // patch embedding: Conv3d weight [dim, in, 1, 2, 2]
    let pw = rf.w("patch_embedding.weight");
    let pb = rf.w("patch_embedding.bias");
    let mut tok = vec![0f64; n * d];
    for ff in 0..f {
        for hh in 0..hp {
            for ww in 0..wp {
                let ti = (ff * hp + hh) * wp + ww;
                for o in 0..d {
                    let mut sum = pb[o] as f64;
                    for cc in 0..ch {
                        for q in 0..2 {
                            for r in 0..2 {
                                sum += x[((cc * f + ff) * h + hh * 2 + q) * w + ww * 2 + r] as f64 * pw[((o * ch + cc) * 2 + q) * 2 + r] as f64;
                            }
                        }
                    }
                    tok[ti * d + o] = sum;
                }
            }
        }
    }
    // time embedding per token
    let half = c.freq_dim / 2;
    let mut e_all = vec![0f64; n * d];
    let mut e0_all = vec![0f64; n * 6 * d];
    for ti in 0..n {
        let t = tper[ti] as f64;
        let mut sv = vec![0f64; c.freq_dim];
        for i in 0..half {
            let ang = t * (-(10000f64).ln() * i as f64 / half as f64).exp();
            sv[i] = ang.cos();
            sv[half + i] = ang.sin();
        }
        let e1: Vec<f64> = rf.lin("time_embedding.0", &sv, 1, d, c.freq_dim).iter().map(|v| r_silu(*v)).collect();
        let e = rf.lin("time_embedding.2", &e1, 1, d, d);
        let se: Vec<f64> = e.iter().map(|v| r_silu(*v)).collect();
        let e0 = rf.lin("time_projection.1", &se, 1, 6 * d, d);
        e_all[ti * d..(ti + 1) * d].copy_from_slice(&e);
        e0_all[ti * 6 * d..(ti + 1) * 6 * d].copy_from_slice(&e0);
    }
    // text: zero-padded to text_len before the embedding
    let mut padded = vec![0f64; c.text_len * c.text_dim];
    for i in 0..len * c.text_dim {
        padded[i] = ctx[i] as f64;
    }
    let t1: Vec<f64> = rf.lin("text_embedding.0", &padded, c.text_len, d, c.text_dim).iter().map(|v| r_gelu(*v)).collect();
    let text = rf.lin("text_embedding.2", &t1, c.text_len, d, d);
    for li in 0..c.layers {
        let p = format!("blocks.{li}");
        let md = rf.w(&format!("{p}.modulation"));
        // per token modulation chunks
        let chunk = |ti: usize, j: usize, i: usize| md[j * d + i] as f64 + e0_all[ti * 6 * d + j * d + i];
        // self-attention
        let mut xm = vec![0f64; n * d];
        for ti in 0..n {
            let nrm = r_ln(&tok[ti * d..(ti + 1) * d]);
            for i in 0..d {
                xm[ti * d + i] = nrm[i] * (1.0 + chunk(ti, 1, i)) + chunk(ti, 0, i);
            }
        }
        let mut q = rf.lin(&format!("{p}.self_attn.q"), &xm, n, d, d);
        let mut k = rf.lin(&format!("{p}.self_attn.k"), &xm, n, d, d);
        let v = rf.lin(&format!("{p}.self_attn.v"), &xm, n, d, d);
        for ti in 0..n {
            let nq = r_rms(&q[ti * d..(ti + 1) * d], rf.w(&format!("{p}.self_attn.norm_q.weight")));
            let nk = r_rms(&k[ti * d..(ti + 1) * d], rf.w(&format!("{p}.self_attn.norm_k.weight")));
            let (ff, hh, ww) = (ti / (hp * wp), (ti / wp) % hp, ti % wp);
            for hd in 0..heads {
                let rq = r_rope(&nq[hd * dh..(hd + 1) * dh], ff, hh, ww);
                let rk = r_rope(&nk[hd * dh..(hd + 1) * dh], ff, hh, ww);
                q[ti * d + hd * dh..ti * d + (hd + 1) * dh].copy_from_slice(&rq);
                k[ti * d + hd * dh..ti * d + (hd + 1) * dh].copy_from_slice(&rk);
            }
        }
        let att = r_attn(&q, &k, &v, n, n, heads, dh);
        let y = rf.lin(&format!("{p}.self_attn.o"), &att, n, d, d);
        for ti in 0..n {
            for i in 0..d {
                tok[ti * d + i] += y[ti * d + i] * chunk(ti, 2, i);
            }
        }
        // cross-attention: norm3 (affine), no gate, keys over ALL padded rows
        let n3w = rf.w(&format!("{p}.norm3.weight"));
        let n3b = rf.w(&format!("{p}.norm3.bias"));
        let mut xc = vec![0f64; n * d];
        for ti in 0..n {
            let nrm = r_ln(&tok[ti * d..(ti + 1) * d]);
            for i in 0..d {
                xc[ti * d + i] = nrm[i] * n3w[i] as f64 + n3b[i] as f64;
            }
        }
        let mut qc = rf.lin(&format!("{p}.cross_attn.q"), &xc, n, d, d);
        for ti in 0..n {
            let r = r_rms(&qc[ti * d..(ti + 1) * d], rf.w(&format!("{p}.cross_attn.norm_q.weight")));
            qc[ti * d..(ti + 1) * d].copy_from_slice(&r);
        }
        let mut kc = rf.lin(&format!("{p}.cross_attn.k"), &text, c.text_len, d, d);
        for ti in 0..c.text_len {
            let r = r_rms(&kc[ti * d..(ti + 1) * d], rf.w(&format!("{p}.cross_attn.norm_k.weight")));
            kc[ti * d..(ti + 1) * d].copy_from_slice(&r);
        }
        let vc = rf.lin(&format!("{p}.cross_attn.v"), &text, c.text_len, d, d);
        let attc = r_attn(&qc, &kc, &vc, n, c.text_len, heads, dh);
        let yc = rf.lin(&format!("{p}.cross_attn.o"), &attc, n, d, d);
        for i in 0..n * d {
            tok[i] += yc[i];
        }
        // ffn
        let mut xf = vec![0f64; n * d];
        for ti in 0..n {
            let nrm = r_ln(&tok[ti * d..(ti + 1) * d]);
            for i in 0..d {
                xf[ti * d + i] = nrm[i] * (1.0 + chunk(ti, 4, i)) + chunk(ti, 3, i);
            }
        }
        let h1: Vec<f64> = rf.lin(&format!("{p}.ffn.0"), &xf, n, c.ffn_dim, d).iter().map(|v| r_gelu(*v)).collect();
        let y2 = rf.lin(&format!("{p}.ffn.2"), &h1, n, d, c.ffn_dim);
        for ti in 0..n {
            for i in 0..d {
                tok[ti * d + i] += y2[ti * d + i] * chunk(ti, 5, i);
            }
        }
    }
    // head
    let hm = rf.w("head.modulation");
    let mut xh = vec![0f64; n * d];
    for ti in 0..n {
        let nrm = r_ln(&tok[ti * d..(ti + 1) * d]);
        for i in 0..d {
            let shift = hm[i] as f64 + e_all[ti * d + i];
            let scale = hm[d + i] as f64 + e_all[ti * d + i];
            xh[ti * d + i] = nrm[i] * (1.0 + scale) + shift;
        }
    }
    let ho = rf.lin("head.head", &xh, n, 4 * c.out_dim, d);
    // unpatchify: u[f][h][w][p=1][q][r][c] -> out[c][f][h*2+q][w*2+r]
    let mut out = vec![0f64; c.out_dim * f * h * w];
    for ff in 0..f {
        for hh in 0..hp {
            for ww in 0..wp {
                let ti = (ff * hp + hh) * wp + ww;
                for q in 0..2 {
                    for r in 0..2 {
                        for cc in 0..c.out_dim {
                            out[((cc * f + ff) * h + hh * 2 + q) * w + ww * 2 + r] = ho[ti * 4 * c.out_dim + ((q * 2 + r) * c.out_dim + cc)];
                        }
                    }
                }
            }
        }
    }
    out
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

const DIMS: [usize; 4] = [3, 2, 4, 6];

fn setup(mode: Mode) -> (Syn, Vec<f32>, Vec<f32>, usize) {
    let syn = make_syn(tiny_cfg(), mode, 7);
    let x = rand_vec(11, DIMS.iter().product(), 1.0);
    let len = 5;
    let ctx = rand_vec(13, len * 32, 1.0);
    (syn, x, ctx, len)
}

fn run_engine(syn: &Syn, x: &[f32], t: &[f32], ctx: &[f32], len: usize) -> Vec<f32> {
    let bytes = gguf_of(syn, None);
    let g = WanGguf::from_bytes(bytes).expect("parse");
    let st = g.store();
    let m = WanDit::load(&st, syn.cfg.clone()).expect("load");
    let cx = m.prepare_context(ctx, len).expect("context");
    m.forward(x, DIMS, t, &cx, &no_cancel(), &|_, _| {}).expect("forward")
}

fn two_value_t() -> Vec<f32> {
    // 12 tokens: the first latent frame (6 tokens) is clean (t = 0), the second is noisy
    token_timesteps(700.0, 2, 4, 6, 1)
}

// ---------------------------------------------------------------------------------------------------------------------
// the whole forward against the reference

#[test]
fn forward_matches_f64_reference_plain_per_token_timestep() {
    let (syn, x, ctx, len) = setup(Mode::Plain);
    let t = two_value_t();
    let got = run_engine(&syn, &x, &t, &ctx, len);
    let want = ref_forward(&syn, &x, DIMS, &t, &ctx, len);
    close(&got, &want, 2e-4, "plain");
    // the output must carry information: not constant, not tiny
    let var = want.iter().map(|v| v * v).sum::<f64>() / want.len() as f64;
    assert!(var > 1e-4, "the reference output is degenerate (variance {var})");
}

#[test]
fn forward_matches_f64_reference_with_quantised_weights() {
    let (syn, x, ctx, len) = setup(Mode::Mixed);
    assert!(syn.t.values().any(|t| t.dtype == Dtype::Q8_0), "the mixed model must hold Q8_0 matrices");
    assert!(syn.t.values().any(|t| t.dtype == Dtype::F16), "the mixed model must hold F16 tensors");
    let t = vec![431.0f32; 12];
    let got = run_engine(&syn, &x, &t, &ctx, len);
    let want = ref_forward(&syn, &x, DIMS, &t, &ctx, len);
    close(&got, &want, 2e-4, "mixed");
}

#[test]
fn scalar_timestep_equals_the_constant_vector_and_groups_are_counted() {
    let (syn, x, ctx, len) = setup(Mode::Plain);
    let a = run_engine(&syn, &x, &[300.0], &ctx, len);
    let b = run_engine(&syn, &x, &vec![300.0f32; 12], &ctx, len);
    assert_eq!(a, b, "one timestep and a vector of it must give identical bits");
    let bytes = gguf_of(&syn, None);
    let g = WanGguf::from_bytes(bytes).unwrap();
    let st = g.store();
    let m = WanDit::load(&st, syn.cfg.clone()).unwrap();
    assert_eq!(m.begin(&x, DIMS, &two_value_t()).unwrap().groups(), 2);
    assert_eq!(m.begin(&x, DIMS, &[5.0]).unwrap().groups(), 1);
    // the clean frame must really see another time embedding: t = 0 on frame 0 differs from t = 700 everywhere
    let c = run_engine(&syn, &x, &two_value_t(), &ctx, len);
    let d = run_engine(&syn, &x, &vec![700.0f32; 12], &ctx, len);
    assert_ne!(c, d);
}

#[test]
fn layer_by_layer_equals_forward_with_progress_and_cancel() {
    let (syn, x, ctx, len) = setup(Mode::Mixed);
    let bytes = gguf_of(&syn, None);
    let g = WanGguf::from_bytes(bytes).unwrap();
    let st = g.store();
    let m = WanDit::load(&st, syn.cfg.clone()).unwrap();
    let cx = m.prepare_context(&ctx, len).unwrap();
    let t = two_value_t();
    let seen = std::sync::Mutex::new(Vec::new());
    let full = m.forward(&x, DIMS, &t, &cx, &no_cancel(), &|d, n| seen.lock().unwrap().push((d, n))).unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![(0, 2), (1, 2), (2, 2)]);
    let mut s = m.begin(&x, DIMS, &t).unwrap();
    assert!(m.finish(m.begin(&x, DIMS, &t).unwrap()).is_err(), "finish before the layers ran");
    let nc = no_cancel();
    for i in 0..2 {
        assert_eq!(s.layers_done(), i);
        m.run_layer(&mut s, &cx, &nc).unwrap();
    }
    assert!(m.run_layer(&mut s, &cx, &nc).is_err(), "a third layer does not exist");
    assert_eq!(s.tokens(), 12);
    assert_eq!(m.finish(s).unwrap(), full);
    let flag = AtomicBool::new(true);
    assert_eq!(m.forward(&x, DIMS, &t, &cx, &flag, &|_, _| {}).unwrap_err(), "cancelled");
}

#[test]
fn forward_refuses_bad_inputs() {
    let (syn, x, ctx, len) = setup(Mode::Plain);
    let bytes = gguf_of(&syn, None);
    let g = WanGguf::from_bytes(bytes).unwrap();
    let st = g.store();
    let m = WanDit::load(&st, syn.cfg.clone()).unwrap();
    assert!(m.begin(&x, [4, 2, 4, 6], &[1.0]).is_err(), "wrong channel count");
    assert!(m.begin(&x[..10], DIMS, &[1.0]).is_err(), "wrong length");
    assert!(m.begin(&x, [3, 2, 5, 6], &[1.0]).is_err(), "odd height");
    assert!(m.begin(&x, DIMS, &[1.0, 2.0]).is_err(), "timestep count");
    assert!(m.begin(&x, DIMS, &[f32::NAN]).is_err(), "NaN timestep");
    let mut bad = x.clone();
    bad[3] = f32::INFINITY;
    assert!(m.begin(&bad, DIMS, &[1.0]).is_err(), "infinite latent");
    assert!(m.prepare_context(&ctx, 0).is_err());
    assert!(m.prepare_context(&ctx, 9).is_err(), "more rows than text_len");
    assert!(m.prepare_context(&ctx[..10], len).is_err());
    let mut badc = ctx.clone();
    badc[0] = f32::NAN;
    assert!(m.prepare_context(&badc, len).is_err());
}

// ---------------------------------------------------------------------------------------------------------------------
// rope, attention, time embedding, small functions

#[test]
fn rope_split_of_the_5b_head_is_44_42_42() {
    assert_eq!(axis_dims(128), [44, 42, 42]);
    let r = Rope::new(128, [2, 2, 2]).unwrap();
    assert_eq!(r.pairs(), [22, 21, 21]);
    assert!(Rope::new(5, [1, 1, 1]).is_err());
    assert!(Rope::new(4, [1, 1, 1]).is_err());
}

#[test]
fn rope_hand_cases() {
    // head 16: axes 8, 4, 4 real dims = 4, 2, 2 pairs; grid 3 x 4 x 5
    let r = Rope::new(16, [3, 4, 5]).unwrap();
    assert_eq!(r.pairs(), [4, 2, 2]);
    let (c, s) = r.angle(0, 2, 1); // frame axis, dim 8: frequency 10000^(-2/8) = 0.1, position 2
    assert!((c - 0.2f64.cos()).abs() < 1e-12 && (s - 0.2f64.sin()).abs() < 1e-12);
    let (c, s) = r.angle(1, 3, 1); // height axis, dim 4: frequency 10000^(-2/4) = 0.01, position 3
    assert!((c - 0.03f64.cos()).abs() < 1e-12 && (s - 0.03f64.sin()).abs() < 1e-12);
    let rot = |x: &mut Vec<f32>| r.apply(x, 1).unwrap();
    let ones = || {
        let mut v = vec![0f32; 60 * 16];
        for t in 0..60 {
            for p in 0..8 {
                v[t * 16 + 2 * p] = 1.0;
            }
        }
        v
    };
    // token (f=1, h=0, w=0) is token 20: only the first four pairs (frame axis) rotate, by 1 * frequency
    let mut x = ones();
    rot(&mut x);
    let row = &x[20 * 16..21 * 16];
    for j in 0..4 {
        let ang = 10000f64.powf(-((2 * j) as f64) / 8.0);
        assert!((row[2 * j] as f64 - ang.cos()).abs() < 1e-6, "frame pair {j} real");
        assert!((row[2 * j + 1] as f64 - ang.sin()).abs() < 1e-6, "frame pair {j} imaginary");
    }
    for p in 4..8 {
        assert_eq!((row[2 * p], row[2 * p + 1]), (1.0, 0.0), "pair {p} must not move at h = w = 0");
    }
    // token (f=0, h=2, w=0) is token 10: pairs 4 and 5 (height axis, dim 4: frequencies 1 and 0.01) rotate by 2 * frequency
    let row = &x[10 * 16..11 * 16];
    for (k, freq) in [1.0f64, 0.01].iter().enumerate() {
        let p = 4 + k;
        assert!((row[2 * p] as f64 - (2.0 * freq).cos()).abs() < 1e-6, "height pair {k}");
        assert!((row[2 * p + 1] as f64 - (2.0 * freq).sin()).abs() < 1e-6);
    }
    for p in [0usize, 1, 2, 3, 6, 7] {
        assert_eq!((row[2 * p], row[2 * p + 1]), (1.0, 0.0), "pair {p} must not move at f = w = 0");
    }
    // token (f=0, h=0, w=3) is token 3: pairs 6 and 7 rotate by 3 * frequency
    let row = &x[3 * 16..4 * 16];
    for (k, freq) in [1.0f64, 0.01].iter().enumerate() {
        let p = 6 + k;
        assert!((row[2 * p] as f64 - (3.0 * freq).cos()).abs() < 1e-6, "width pair {k}");
        assert!((row[2 * p + 1] as f64 - (3.0 * freq).sin()).abs() < 1e-6);
    }
    // a rotation keeps the norm of every pair
    let mut y = rand_vec(5, 60 * 16 * 2, 1.0);
    let before: Vec<f64> = y.chunks(2).map(|p| (p[0] as f64).hypot(p[1] as f64)).collect();
    Rope::new(16, [3, 4, 5]).unwrap().apply(&mut y, 2).unwrap();
    for (p, b) in y.chunks(2).zip(before) {
        assert!(((p[0] as f64).hypot(p[1] as f64) - b).abs() < 1e-5);
    }
    assert!(Rope::new(16, [3, 4, 5]).unwrap().apply(&mut vec![0f32; 7], 1).is_err());
}

fn plain_attention(q: &[f32], k: &[f32], v: &[f32], nq: usize, nk: usize, heads: usize, dh: usize) -> Vec<f64> {
    let f = |x: &[f32]| x.iter().map(|v| *v as f64).collect::<Vec<f64>>();
    r_attn(&f(q), &f(k), &f(v), nq, nk, heads, dh)
}

#[test]
fn tiled_attention_equals_plain_attention() {
    let (heads, dh) = (3, 8);
    for (nq, nk, qb, kb) in [(37usize, 300usize, 16usize, 64usize), (1, 1, 64, 256), (70, 8, 64, 256), (5, 513, 3, 100), (64, 256, 64, 256)] {
        let dim = heads * dh;
        let q = rand_vec(1, nq * dim, 2.0);
        let k = rand_vec(2, nk * dim, 2.0);
        let v = rand_vec(3, nk * dim, 1.0);
        let mut out = vec![0f32; nq * dim];
        wan_attn::attention_tiled(&q, &k, &v, nq, nk, heads, dh, &mut out, qb, kb, &no_cancel()).unwrap();
        close(&out, &plain_attention(&q, &k, &v, nq, nk, heads, dh), 1e-5, &format!("tiles {qb}x{kb} on {nq}x{nk}"));
    }
    // the default tiles on a size that spans several key blocks
    let (nq, nk) = (90, 700);
    let dim = heads * dh;
    let (q, k, v) = (rand_vec(4, nq * dim, 1.5), rand_vec(5, nk * dim, 1.5), rand_vec(6, nk * dim, 1.0));
    let mut out = vec![0f32; nq * dim];
    wan_attn::attention(&q, &k, &v, nq, nk, heads, dh, &mut out, &no_cancel()).unwrap();
    close(&out, &plain_attention(&q, &k, &v, nq, nk, heads, dh), 1e-5, "default tiles");
}

#[test]
fn tiled_attention_refuses_bad_shapes_and_honours_cancel() {
    let mut out = vec![0f32; 8];
    assert!(wan_attn::attention(&[0.0; 8], &[0.0; 8], &[0.0; 8], 1, 1, 2, 4, &mut out, &no_cancel()).is_ok());
    assert!(wan_attn::attention(&[0.0; 7], &[0.0; 8], &[0.0; 8], 1, 1, 2, 4, &mut out, &no_cancel()).is_err());
    assert!(wan_attn::attention(&[0.0; 8], &[], &[], 1, 0, 2, 4, &mut out, &no_cancel()).is_err(), "no keys");
    assert!(wan_attn::attention(&[0.0; 8], &[0.0; 8], &[0.0; 8], 1, 1, 0, 4, &mut out, &no_cancel()).is_err());
    let flag = AtomicBool::new(true);
    assert_eq!(wan_attn::attention(&[0.0; 8], &[0.0; 8], &[0.0; 8], 1, 1, 2, 4, &mut out, &flag).unwrap_err(), "cancelled");
}

#[test]
fn sinusoid_hand_values() {
    let v = sinusoid(0.0, 8);
    assert_eq!(&v[..4], &[1.0, 1.0, 1.0, 1.0]);
    assert_eq!(&v[4..], &[0.0, 0.0, 0.0, 0.0]);
    let v = sinusoid(1.0, 256);
    assert!((v[0] as f64 - 1f64.cos()).abs() < 1e-7, "cos first");
    assert!((v[128] as f64 - 1f64.sin()).abs() < 1e-7, "sin second");
    let f = 10000f64.powf(-127.0 / 128.0);
    assert!((v[127] as f64 - (1.0 * f).cos()).abs() < 1e-7);
    let v = sinusoid(1000.0, 256);
    assert!((v[1] as f64 - (1000.0 * 10000f64.powf(-1.0 / 128.0)).cos()).abs() < 1e-6);
}

#[test]
fn ti2v_token_timesteps_zero_the_conditioned_frame() {
    // latent 2 frames of 4 x 6 -> 3 x 2... tokens per frame = (4/2) * (6/2) = 6
    let t = token_timesteps(900.0, 3, 4, 6, 1);
    assert_eq!(t.len(), 18);
    assert!(t[..6].iter().all(|v| *v == 0.0));
    assert!(t[6..].iter().all(|v| *v == 900.0));
    assert!(token_timesteps(5.0, 2, 4, 4, 0).iter().all(|v| *v == 5.0));
    assert!(token_timesteps(5.0, 2, 4, 4, 9).iter().all(|v| *v == 0.0), "more conditioned frames than frames");
}

#[test]
fn memory_arithmetic_of_the_5b() {
    let cfg = WanConfig::ti2v_5b();
    let tokens = 31 * 40 * 22; // 1280x704, 121 frames
    assert_eq!(tokens, 27280);
    let m = memory_estimate(&cfg, tokens, 3_433_116_000, 4);
    assert_eq!(m.context_per_prompt, 30 * 2 * 512 * 3072 * 4);
    let five = 5u64 * 27280 * 3072 * 4;
    assert!(m.activations >= five && m.activations < five + 400_000_000, "activations {} vs five token buffers {five}", m.activations);
    assert!(m.total_cfg_two_prompts < 7_000_000_000, "total {}", m.total_cfg_two_prompts);
    assert!(m.total_cfg_two_prompts > m.total_one_prompt);
    // the matrix of scores the tiles avoid
    let full = 27280u64 * 27280 * 24 * 4;
    assert!(full > 70_000_000_000);
    assert_eq!(wan_attn::scratch_bytes_per_thread(128), (64 * 256 + 128 * 256 + 2 * 64 * 128 + 3 * 64) * 4);
}

// ---------------------------------------------------------------------------------------------------------------------
// the quantised product

#[test]
fn linear_matches_the_dequantised_reference_for_every_stored_type() {
    let (t, outn, inn) = (70usize, 70usize, 256usize);
    let x = rand_vec(21, t * inn, 1.0);
    let bias = rand_vec(22, outn, 1.0);
    let mut cases: Vec<(Dtype, Vec<u8>)> = Vec::new();
    let vals = rand_vec(23, outn * inn, 1.0);
    cases.push((Dtype::F32, encode(&vals, Dtype::F32).0));
    cases.push((Dtype::F16, encode(&vals, Dtype::F16).0));
    cases.push((Dtype::Q8_0, encode(&vals, Dtype::Q8_0).0));
    let mut q4 = rand_bytes(24, outn * (inn / 256) * 144);
    for blk in q4.chunks_mut(144) {
        blk[..2].copy_from_slice(&f32_to_f16_bits(0.01).to_le_bytes());
        blk[2..4].copy_from_slice(&f32_to_f16_bits(0.02).to_le_bytes());
    }
    cases.push((Dtype::Q4K, q4));
    let mut q6 = rand_bytes(25, outn * (inn / 256) * 210);
    for blk in q6.chunks_mut(210) {
        blk[208..210].copy_from_slice(&f32_to_f16_bits(0.01).to_le_bytes());
    }
    cases.push((Dtype::Q6K, q6));
    for (dtype, bytes) in cases {
        let w = TView { dtype, shape: vec![outn, inn], bytes: &bytes };
        let mut y = vec![0f32; t * outn];
        linear(&x, t, &w, Some(&bias), &mut y).unwrap();
        // reference: dequantise row by row with the project's own function, accumulate in f64
        let rb = w.row_bytes().unwrap();
        let mut want = vec![0f64; t * outn];
        let mut row = vec![0f32; inn];
        for o in 0..outn {
            dequant_row(dtype, &bytes[o * rb..(o + 1) * rb], &mut row);
            for r in 0..t {
                want[r * outn + o] = bias[o] as f64 + (0..inn).map(|i| x[r * inn + i] as f64 * row[i] as f64).sum::<f64>();
            }
        }
        close(&y, &want, 1e-4, &format!("linear {dtype:?}"));
    }
    // refusals
    let bytes = vec![0u8; outn * inn * 4];
    let w = TView { dtype: Dtype::F32, shape: vec![outn, inn], bytes: &bytes };
    let mut y = vec![0f32; t * outn];
    assert!(linear(&x[..5], t, &w, None, &mut y).is_err());
    assert!(linear(&x, t, &w, Some(&bias[..3]), &mut y).is_err());
    assert!(linear(&x, t, &w, None, &mut y[..5]).is_err());
    let w1 = TView { dtype: Dtype::F32, shape: vec![outn * inn], bytes: &bytes };
    assert!(linear(&x, t, &w1, None, &mut y).is_err());
    let short = TView { dtype: Dtype::F32, shape: vec![outn, inn], bytes: &bytes[..100] };
    assert!(linear(&x, t, &short, None, &mut y).is_err());
}

fn rand_bytes(seed: u64, n: usize) -> Vec<u8> {
    let mut s = seed ^ 0x1234_5678_9abc_def0;
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            (s >> 56) as u8
        })
        .collect()
}

// ---------------------------------------------------------------------------------------------------------------------
// the loader and the GGUF reader

#[test]
fn loader_infers_the_config_and_refuses_what_does_not_fit() {
    let syn = make_syn(tiny_cfg(), Mode::Mixed, 3);
    let bytes = gguf_of(&syn, None);
    let g = WanGguf::from_bytes(bytes).unwrap();
    assert_eq!(g.architecture.as_deref(), Some("wan"));
    let st = g.store();
    // the five-dimensional patch weight arrives in PyTorch order
    assert_eq!(st.get("patch_embedding.weight").unwrap().shape, vec![32, 3, 1, 2, 2]);
    assert_eq!(st.get("blocks.0.modulation").unwrap().shape, vec![1, 6, 32]);
    let mut inferred = WanConfig::infer(&st, 16).unwrap();
    assert_eq!(inferred.text_len, 512, "the real model pads the text to 512 rows");
    inferred.text_len = 8;
    assert_eq!(inferred, syn.cfg);
    assert!(WanConfig::infer(&st, 5).is_err(), "head dimension that does not divide dim");
    WanDit::load(&st, syn.cfg.clone()).unwrap();
    // wrong sizes in the config
    let mut c = syn.cfg.clone();
    c.ffn_dim = 96;
    let e = WanDit::load(&st, c).err().expect("wrong ffn size must be refused");
    assert!(e.contains("ffn") && e.contains("shape"), "{e}");
    let mut c = syn.cfg.clone();
    c.layers = 3;
    assert!(WanDit::load(&st, c).err().unwrap().contains("blocks.2"));
    let mut c = syn.cfg.clone();
    c.heads = 5;
    assert!(WanDit::load(&st, c).is_err());
    let mut c = syn.cfg.clone();
    c.patch = [2, 2, 2];
    assert!(WanDit::load(&st, c).is_err());
    // a missing tensor is named
    let g2 = WanGguf::from_bytes(gguf_of(&syn, Some("blocks.1.cross_attn.v.weight"))).unwrap();
    let st2 = g2.store();
    let e = WanDit::load(&st2, syn.cfg.clone()).err().unwrap();
    assert!(e.contains("blocks.1.cross_attn.v.weight"), "{e}");
}

#[test]
fn gguf_reader_refuses_malformed_files_without_panicking() {
    let syn = make_syn(tiny_cfg(), Mode::Plain, 3);
    let good = gguf_of(&syn, None);
    assert!(WanGguf::from_bytes(good.clone()).is_ok());
    assert!(WanGguf::from_bytes(Vec::new()).is_err());
    assert!(WanGguf::from_bytes(b"GGML\0\0\0\0".to_vec()).is_err(), "magic");
    let mut v = good.clone();
    v[4] = 9;
    assert!(WanGguf::from_bytes(v).is_err(), "version");
    for cut in [3usize, 11, 30, 100, 300] {
        assert!(WanGguf::from_bytes(good[..cut].to_vec()).is_err(), "cut at {cut}");
    }
    assert!(WanGguf::from_bytes(good[..good.len() - 50].to_vec()).is_err(), "data cut: the last tensor lies beyond the end");
    // an implausible tensor count
    let mut v = good.clone();
    v[8..16].copy_from_slice(&(u64::MAX).to_le_bytes());
    assert!(WanGguf::from_bytes(v).is_err());
    // single-tensor files with bad infos
    let one = |dims: Vec<u64>, ty: u32, off: u64, data: usize| raw_gguf(&[("w".to_string(), dims, ty, off)], &vec![0u8; data]);
    assert!(WanGguf::from_bytes(one(vec![4], 0, 0, 16)).is_ok());
    assert!(WanGguf::from_bytes(one(vec![4], 0, 4, 16)).is_err(), "offset past the data");
    assert!(WanGguf::from_bytes(one(vec![4], 0, u64::MAX, 16)).is_err(), "offset overflow");
    assert!(WanGguf::from_bytes(one(vec![1; 9], 0, 0, 16)).is_err(), "nine dimensions");
    assert!(WanGguf::from_bytes(one(vec![], 0, 0, 16)).is_err(), "no dimensions");
    assert!(WanGguf::from_bytes(one(vec![0], 0, 0, 16)).is_err(), "zero dimension");
    assert!(WanGguf::from_bytes(one(vec![33, 2], 8, 0, 4096)).is_err(), "Q8_0 row that does not tile");
    assert!(WanGguf::from_bytes(one(vec![u64::MAX / 2, 4], 0, 0, 16)).is_err(), "size overflow");
    // an unknown ggml type is not an error until the tensor is asked for
    let g = WanGguf::from_bytes(one(vec![4], 15, 0, 16)).unwrap();
    assert!(g.store().get("w").err().unwrap().contains("cannot read"));
    assert!(g.store().get("nope").err().unwrap().contains("missing tensor nope"));
    // five dimensions are fine
    let g = WanGguf::from_bytes(one(vec![2, 2, 1, 3, 4], 0, 0, 2 * 2 * 3 * 4 * 4)).unwrap();
    assert_eq!(g.store().get("w").unwrap().shape, vec![4, 3, 1, 2, 2]);
    assert_eq!(g.weight_bytes(), 192);
    assert!(g.store().expect("w", &[4, 3, 1, 2, 2]).is_ok());
    assert!(g.store().expect("w", &[3, 4, 1, 2, 2]).is_err());
}

#[test]
fn dtype_table_covers_every_engine_type_once() {
    let mut seen = std::collections::HashSet::new();
    for id in 0..256u32 {
        if let Some(d) = dtype_from_ggml(id) {
            assert_eq!(d.ggml_id(), id);
            assert!(seen.insert(d as usize));
        }
    }
    assert_eq!(seen.len(), Dtype::COUNT);
    assert!(dtype_from_ggml(15).is_none(), "Q8_K is an activation format, never a weight");
}
