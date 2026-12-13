//! UNet tests: a naive f64 implementation of the same graph (written from SPEC C.4, with its own loops and no use of the plan)
//! creates the random weights on demand by tensor name and shape; the f32 `UNet` then loads the same weights and must agree.
//! Planted defects: `BURITI_PLANT_IG3=30..37` (see `unet.rs`), each must fail the comparison tests.

use super::*;
use std::cell::RefCell;
use std::collections::BTreeMap;

// ---------------------------------------------------------------------------------------------------------------------
// weights made on demand

struct Store {
    map: RefCell<BTreeMap<String, (Vec<usize>, Vec<f32>)>>,
}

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

#[derive(Clone, Copy)]
enum Kind {
    Weight,
    Gamma,
    Small,
}

impl Store {
    fn new() -> Store {
        Store { map: RefCell::new(BTreeMap::new()) }
    }
    fn param(&self, name: &str, shape: &[usize], kind: Kind) -> Vec<f64> {
        let mut m = self.map.borrow_mut();
        if let Some((s, d)) = m.get(name) {
            assert_eq!(s, shape, "tensor {name} requested with two shapes");
            return d.iter().map(|v| *v as f64).collect();
        }
        let n: usize = shape.iter().product();
        let fan_in: usize = if shape.len() > 1 { shape[1..].iter().product() } else { 1 };
        let mut st = fnv(name) ^ 0x9E37_79B9_7F4A_7C15;
        let d: Vec<f32> = (0..n)
            .map(|_| {
                let u = lcg(&mut st);
                match kind {
                    Kind::Weight => u * 3f32.sqrt() / (fan_in as f32).sqrt(),
                    Kind::Gamma => 1.0 + 0.2 * u,
                    Kind::Small => 0.2 * u,
                }
            })
            .collect();
        m.insert(name.to_string(), (shape.to_vec(), d.clone()));
        d.iter().map(|v| *v as f64).collect()
    }
    fn weights(&self) -> Weights {
        let list = self.map.borrow().iter().map(|(k, (s, d))| (k.clone(), WTensor::from_f32(s, d))).collect();
        Weights::from_tensors(list)
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// the naive f64 reference

#[derive(Clone)]
struct T {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f64>,
}

struct Reference<'a> {
    cfg: &'a UNetConfig,
    st: &'a Store,
    conv_proj: bool,
    /// the LCM guidance condition (`time_cond_proj_dim` values), added to the sinusoidal embedding before `linear_1`
    cond: Option<Vec<f64>>,
}

fn silu(x: f64) -> f64 {
    x / (1.0 + (-x).exp())
}
fn erf(x: f64) -> f64 {
    // series / continued fraction good to ~1e-15 for |x| < 6 (Abramowitz-Stegun 7.1.5 for small, complement for large)
    if x.abs() > 4.5 {
        return x.signum();
    }
    let mut sum = x;
    let mut term = x;
    let mut n = 0.0;
    loop {
        n += 1.0;
        term *= -x * x / n;
        let add = term / (2.0 * n + 1.0);
        sum += add;
        if add.abs() < 1e-17 * sum.abs().max(1e-300) || n > 300.0 {
            break;
        }
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}
fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / std::f64::consts::SQRT_2))
}

impl<'a> Reference<'a> {
    fn conv(&self, x: &T, name: &str, cout: usize, k: usize, stride: usize, pad: usize) -> T {
        let wt = self.st.param(&format!("{name}.weight"), &[cout, x.c, k, k], Kind::Weight);
        let b = self.st.param(&format!("{name}.bias"), &[cout], Kind::Small);
        let ho = (x.h + 2 * pad - k) / stride + 1;
        let wo = (x.w + 2 * pad - k) / stride + 1;
        let mut d = vec![0.0; cout * ho * wo];
        for co in 0..cout {
            for y in 0..ho {
                for xx in 0..wo {
                    let mut s = b[co];
                    for ci in 0..x.c {
                        for ky in 0..k {
                            for kx in 0..k {
                                let iy = (y * stride + ky) as isize - pad as isize;
                                let ix = (xx * stride + kx) as isize - pad as isize;
                                if iy < 0 || ix < 0 || iy >= x.h as isize || ix >= x.w as isize {
                                    continue;
                                }
                                s += wt[((co * x.c + ci) * k + ky) * k + kx] * x.d[(ci * x.h + iy as usize) * x.w + ix as usize];
                            }
                        }
                    }
                    d[(co * ho + y) * wo + xx] = s;
                }
            }
        }
        T { c: cout, h: ho, w: wo, d }
    }

    fn gn(&self, x: &T, name: &str, eps: f64, act: bool) -> T {
        let g = self.st.param(&format!("{name}.weight"), &[x.c], Kind::Gamma);
        let b = self.st.param(&format!("{name}.bias"), &[x.c], Kind::Small);
        let groups = self.cfg.groups;
        let cpg = x.c / groups;
        let mut o = x.clone();
        for gi in 0..groups {
            let lo = gi * cpg * x.h * x.w;
            let hi = (gi + 1) * cpg * x.h * x.w;
            let n = (hi - lo) as f64;
            let mean = x.d[lo..hi].iter().sum::<f64>() / n;
            let var = x.d[lo..hi].iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
            let inv = 1.0 / (var + eps).sqrt();
            for i in lo..hi {
                let ch = i / (x.h * x.w);
                let mut v = (x.d[i] - mean) * inv * g[ch] + b[ch];
                if act {
                    v = silu(v);
                }
                o.d[i] = v;
            }
        }
        o
    }

    /// x: [t, inn] -> [t, out]
    fn lin(&self, x: &[f64], t: usize, inn: usize, name: &str, out: usize, bias: bool) -> Vec<f64> {
        let w = self.st.param(&format!("{name}.weight"), &[out, inn], Kind::Weight);
        let b = if bias { self.st.param(&format!("{name}.bias"), &[out], Kind::Small) } else { vec![0.0; out] };
        let mut y = vec![0.0; t * out];
        for r in 0..t {
            for o in 0..out {
                let mut s = b[o];
                for i in 0..inn {
                    s += x[r * inn + i] * w[o * inn + i];
                }
                y[r * out + o] = s;
            }
        }
        y
    }

    fn layer_norm(&self, x: &[f64], t: usize, c: usize, name: &str) -> Vec<f64> {
        let g = self.st.param(&format!("{name}.weight"), &[c], Kind::Gamma);
        let b = self.st.param(&format!("{name}.bias"), &[c], Kind::Small);
        let mut y = vec![0.0; t * c];
        for r in 0..t {
            let row = &x[r * c..(r + 1) * c];
            let mean = row.iter().sum::<f64>() / c as f64;
            let var = row.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / c as f64;
            for i in 0..c {
                y[r * c + i] = (row[i] - mean) / (var + 1e-5).sqrt() * g[i] + b[i];
            }
        }
        y
    }

    fn attention(&self, q: &[f64], tq: usize, k: &[f64], v: &[f64], tk: usize, c: usize, heads: usize) -> Vec<f64> {
        let dh = c / heads;
        let mut o = vec![0.0; tq * c];
        for h in 0..heads {
            for i in 0..tq {
                let mut sc: Vec<f64> = (0..tk).map(|j| (0..dh).map(|d| q[i * c + h * dh + d] * k[j * c + h * dh + d]).sum::<f64>() / (dh as f64).sqrt()).collect();
                let m = sc.iter().cloned().fold(f64::MIN, f64::max);
                let z: f64 = sc.iter().map(|s| (s - m).exp()).sum();
                sc.iter_mut().for_each(|s| *s = (*s - m).exp() / z);
                for d in 0..dh {
                    o[i * c + h * dh + d] = (0..tk).map(|j| sc[j] * v[j * c + h * dh + d]).sum();
                }
            }
        }
        o
    }

    fn resnet(&self, x: &T, name: &str, cout: usize, temb: &[f64]) -> T {
        let eps = self.cfg.eps as f64;
        let a = self.gn(x, &format!("{name}.norm1"), eps, true);
        let mut a = self.conv(&a, &format!("{name}.conv1"), cout, 3, 1, 1);
        let tp = self.lin(&temb.iter().map(|v| silu(*v)).collect::<Vec<_>>(), 1, temb.len(), &format!("{name}.time_emb_proj"), cout, true);
        for ch in 0..cout {
            for i in 0..a.h * a.w {
                a.d[ch * a.h * a.w + i] += tp[ch];
            }
        }
        let a = self.gn(&a, &format!("{name}.norm2"), eps, true);
        let mut a = self.conv(&a, &format!("{name}.conv2"), cout, 3, 1, 1);
        let sc = if x.c != cout { self.conv(x, &format!("{name}.conv_shortcut"), cout, 1, 1, 0) } else { x.clone() };
        for (p, q) in a.d.iter_mut().zip(&sc.d) {
            *p += q;
        }
        a
    }

    fn transformer(&self, x: &T, name: &str, heads: usize, depth: usize, ctx: &[f64], tc: usize) -> T {
        let c = x.c;
        let n = self.gn(x, &format!("{name}.norm"), 1e-6, false);
        let t = x.h * x.w;
        let mut tok = vec![0.0; t * c];
        for ch in 0..c {
            for p in 0..t {
                tok[p * c + ch] = n.d[ch * t + p];
            }
        }
        let proj = |s: &Self, v: &[f64], nm: &str| -> Vec<f64> {
            if s.conv_proj {
                // a 1x1 convolution stored [c,c,1,1]; the same numbers as a linear
                let w = s.st.param(&format!("{nm}.weight"), &[c, c, 1, 1], Kind::Weight);
                let b = s.st.param(&format!("{nm}.bias"), &[c], Kind::Small);
                let mut y = vec![0.0; t * c];
                for r in 0..t {
                    for o in 0..c {
                        y[r * c + o] = b[o] + (0..c).map(|i| v[r * c + i] * w[o * c + i]).sum::<f64>();
                    }
                }
                y
            } else {
                s.lin(v, t, c, nm, c, true)
            }
        };
        let mut h = proj(self, &tok, &format!("{name}.proj_in"));
        for d in 0..depth {
            let b = format!("{name}.transformer_blocks.{d}");
            let add = |h: &mut Vec<f64>, o: Vec<f64>| h.iter_mut().zip(o).for_each(|(p, q)| *p += q);
            let n1 = self.layer_norm(&h, t, c, &format!("{b}.norm1"));
            let q = self.lin(&n1, t, c, &format!("{b}.attn1.to_q"), c, false);
            let k = self.lin(&n1, t, c, &format!("{b}.attn1.to_k"), c, false);
            let v = self.lin(&n1, t, c, &format!("{b}.attn1.to_v"), c, false);
            let a = self.attention(&q, t, &k, &v, t, c, heads);
            add(&mut h, self.lin(&a, t, c, &format!("{b}.attn1.to_out.0"), c, true));
            let n2 = self.layer_norm(&h, t, c, &format!("{b}.norm2"));
            let q = self.lin(&n2, t, c, &format!("{b}.attn2.to_q"), c, false);
            let k = self.lin(ctx, tc, self.cfg.cross_dim, &format!("{b}.attn2.to_k"), c, false);
            let v = self.lin(ctx, tc, self.cfg.cross_dim, &format!("{b}.attn2.to_v"), c, false);
            let a = self.attention(&q, t, &k, &v, tc, c, heads);
            add(&mut h, self.lin(&a, t, c, &format!("{b}.attn2.to_out.0"), c, true));
            let n3 = self.layer_norm(&h, t, c, &format!("{b}.norm3"));
            let p = self.lin(&n3, t, c, &format!("{b}.ff.net.0.proj"), 8 * c, true);
            let mut y = vec![0.0; t * 4 * c];
            for r in 0..t {
                for i in 0..4 * c {
                    y[r * 4 * c + i] = p[r * 8 * c + i] * gelu(p[r * 8 * c + 4 * c + i]);
                }
            }
            add(&mut h, self.lin(&y, t, 4 * c, &format!("{b}.ff.net.2"), c, true));
        }
        let o = proj(self, &h, &format!("{name}.proj_out"));
        let mut out = x.clone();
        for ch in 0..c {
            for p in 0..t {
                out.d[ch * t + p] += o[p * c + ch];
            }
        }
        out
    }

    fn down(&self, x: &T, name: &str) -> T {
        self.conv(x, name, x.c, 3, 2, 1)
    }

    fn up(&self, x: &T, name: &str) -> T {
        let mut u = T { c: x.c, h: 2 * x.h, w: 2 * x.w, d: vec![0.0; x.c * 4 * x.h * x.w] };
        for c in 0..x.c {
            for y in 0..u.h {
                for xx in 0..u.w {
                    u.d[(c * u.h + y) * u.w + xx] = x.d[(c * x.h + y / 2) * x.w + xx / 2];
                }
            }
        }
        self.conv(&u, name, x.c, 3, 1, 1)
    }

    fn forward(&self, x: &T, t: f64, ctx: &[f64], tc: usize) -> T {
        let cfg = self.cfg;
        let levels = cfg.block_out.len();
        let c0 = cfg.block_out[0];
        let half = c0 / 2;
        let mut e = vec![0.0; c0];
        for j in 0..half {
            let f = (-(10000f64).ln() * j as f64 / half as f64).exp();
            e[j] = (t * f).cos();
            e[half + j] = (t * f).sin();
        }
        if let Some(cd) = &self.cond {
            let p = self.lin(cd, 1, cd.len(), "time_embedding.cond_proj", c0, false);
            for i in 0..c0 {
                e[i] += p[i];
            }
        }
        let mut te = self.lin(&e, 1, c0, "time_embedding.linear_1", 4 * c0, true);
        te.iter_mut().for_each(|v| *v = silu(*v));
        let temb = self.lin(&te, 1, 4 * c0, "time_embedding.linear_2", 4 * c0, true);

        let mut h = self.conv(x, "conv_in", c0, 3, 1, 1);
        let mut skips = vec![h.clone()];
        for l in 0..levels {
            for r in 0..cfg.layers_per_block {
                h = self.resnet(&h, &format!("down_blocks.{l}.resnets.{r}"), cfg.block_out[l], &temb);
                if cfg.down_attn[l] {
                    h = self.transformer(&h, &format!("down_blocks.{l}.attentions.{r}"), cfg.heads[l], cfg.depth[l], ctx, tc);
                }
                skips.push(h.clone());
            }
            if l + 1 < levels {
                h = self.down(&h, &format!("down_blocks.{l}.downsamplers.0.conv"));
                skips.push(h.clone());
            }
        }
        if cfg.mid_block {
            let c = cfg.block_out[levels - 1];
            h = self.resnet(&h, "mid_block.resnets.0", c, &temb);
            h = self.transformer(&h, "mid_block.attentions.0", cfg.heads[levels - 1], cfg.depth[levels - 1], ctx, tc);
            h = self.resnet(&h, "mid_block.resnets.1", c, &temb);
        }
        for i in 0..levels {
            let l = levels - 1 - i;
            for r in 0..cfg.layers_per_block + 1 {
                let s = skips.pop().unwrap();
                let mut cat = h.clone();
                cat.c += s.c;
                cat.d.extend_from_slice(&s.d);
                h = self.resnet(&cat, &format!("up_blocks.{i}.resnets.{r}"), cfg.block_out[l], &temb);
                if cfg.up_attn[i] {
                    h = self.transformer(&h, &format!("up_blocks.{i}.attentions.{r}"), cfg.heads[l], cfg.depth[l], ctx, tc);
                }
            }
            if i + 1 < levels {
                h = self.up(&h, &format!("up_blocks.{i}.upsamplers.0.conv"));
            }
        }
        let h = self.gn(&h, "conv_norm_out", cfg.eps as f64, true);
        self.conv(&h, "conv_out", cfg.out_channels, 3, 1, 1)
    }
}

// ---------------------------------------------------------------------------------------------------------------------

fn cfg_sd_like() -> UNetConfig {
    UNetConfig {
        in_channels: 4,
        out_channels: 4,
        block_out: vec![8, 16, 16],
        layers_per_block: 2,
        down_attn: vec![true, true, false],
        up_attn: vec![false, true, true],
        heads: vec![1, 2, 2],
        depth: vec![1, 1, 1],
        mid_block: true,
        cross_dim: 12,
        groups: 4,
        eps: 1e-5,
        tf_eps: 1e-6,
        time_cond_dim: None,
    }
}

fn cfg_sdxs_like() -> UNetConfig {
    UNetConfig {
        in_channels: 4,
        out_channels: 4,
        block_out: vec![8, 16, 16],
        layers_per_block: 1,
        down_attn: vec![false, true, true],
        up_attn: vec![true, true, false],
        heads: vec![2, 2, 4],
        depth: vec![1, 1, 2],
        mid_block: false,
        cross_dim: 10,
        groups: 4,
        eps: 1e-5,
        tf_eps: 1e-6,
        time_cond_dim: None,
    }
}

fn inputs(cfg: &UNetConfig, hw: usize, tc: usize) -> (T, Vec<f64>) {
    let mut s = 12345u64;
    let x = T { c: cfg.in_channels, h: hw, w: hw, d: (0..cfg.in_channels * hw * hw).map(|_| lcg(&mut s) as f64 * 1.5).collect() };
    let ctx: Vec<f64> = (0..tc * cfg.cross_dim).map(|_| lcg(&mut s) as f64).collect();
    (x, ctx)
}

fn compare(cfg: UNetConfig, conv_proj: bool, hw: usize, timestep: f32) {
    let st = Store::new();
    let tc = 5;
    let (x, ctx) = inputs(&cfg, hw, tc);
    let reference = Reference { cfg: &cfg, st: &st, conv_proj, cond: None };
    let want = reference.forward(&x, timestep as f64, &ctx, tc);
    let w = st.weights();
    let unet = UNet::load(&w, cfg.clone()).expect("the f64 reference and the plan disagree on the tensors");
    let xt = Tensor::new(vec![1, cfg.in_channels, hw, hw], x.d.iter().map(|v| *v as f32).collect()).unwrap();
    let ct = Tensor::new(vec![1, tc, cfg.cross_dim], ctx.iter().map(|v| *v as f32).collect()).unwrap();
    let got = unet.forward(&xt, timestep, &ct, &AtomicBool::new(false), &|_| {}).unwrap();
    assert_eq!(got.shape, vec![1, cfg.out_channels, hw, hw]);
    let scale = want.d.iter().fold(0f64, |a, v| a.max(v.abs()));
    let err = got.data.iter().zip(&want.d).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
    assert!(scale > 0.05, "the reference output is degenerate ({scale})");
    assert!(err < 2e-3 * scale.max(1.0), "max abs error {err} against a reference scale of {scale}");
}

#[test]
fn unet_matches_the_f64_reference_sd_like() {
    compare(cfg_sd_like(), false, 8, 777.0);
}

#[test]
fn unet_matches_the_f64_reference_sdxs_like_conv_projection_no_mid() {
    compare(cfg_sdxs_like(), true, 8, 321.0);
}

#[test]
fn unet_matches_with_two_levels() {
    let mut c = cfg_sd_like();
    c.block_out = vec![8, 16];
    c.down_attn = vec![true, false];
    c.up_attn = vec![false, true];
    c.heads = vec![1, 2];
    c.depth = vec![1, 1];
    compare(c, false, 8, 5.0);
}

#[test]
fn timestep_embedding_is_cos_then_sin() {
    let e = UNet::timestep_embedding(999.0, 320);
    assert_eq!(e.len(), 320);
    for j in 0..160 {
        let f = (-(10000f64).ln() * j as f64 / 160.0).exp();
        assert!((e[j] as f64 - (999.0 * f).cos()).abs() < 1e-6, "cos j={j}");
        assert!((e[160 + j] as f64 - (999.0 * f).sin()).abs() < 1e-6, "sin j={j}");
    }
    assert!((e[0] as f64 - 999f64.cos()).abs() < 1e-6);
}

#[test]
fn load_names_the_missing_or_misshapen_tensor() {
    let cfg = cfg_sd_like();
    let st = Store::new();
    let (x, ctx) = inputs(&cfg, 8, 3);
    Reference { cfg: &cfg, st: &st, conv_proj: false, cond: None }.forward(&x, 1.0, &ctx, 3);
    let all: Vec<(String, (Vec<usize>, Vec<f32>))> = st.map.borrow().iter().map(|(k, v)| (k.clone(), v.clone())).collect();
    let build = |skip: Option<&str>, reshape: Option<&str>| {
        let list = all
            .iter()
            .filter(|(k, _)| Some(k.as_str()) != skip)
            .map(|(k, (s, d))| {
                if Some(k.as_str()) == reshape {
                    let mut s2 = s.clone();
                    s2[0] += 1;
                    let mut d2 = d.clone();
                    d2.extend(vec![0.0; s.iter().skip(1).product::<usize>().max(1)]);
                    (k.clone(), WTensor::from_f32(&s2, &d2))
                } else {
                    (k.clone(), WTensor::from_f32(s, d))
                }
            })
            .collect();
        Weights::from_tensors(list)
    };
    assert!(UNet::load(&build(None, None), cfg.clone()).is_ok());
    for name in ["up_blocks.2.attentions.1.transformer_blocks.0.attn2.to_k.weight", "mid_block.resnets.1.conv2.bias", "conv_out.weight", "time_embedding.linear_2.bias"] {
        let e = UNet::load(&build(Some(name), None), cfg.clone()).err().expect("must fail");
        assert!(e.contains(name), "{e}");
    }
    let name = "down_blocks.1.resnets.0.conv_shortcut.weight";
    let e = UNet::load(&build(None, Some(name)), cfg.clone()).err().expect("must fail");
    assert!(e.contains(name) && e.contains("shape"), "{e}");
    // a config that does not match the file
    let mut other = cfg.clone();
    other.cross_dim = 13;
    let e = UNet::load(&build(None, None), other).err().unwrap();
    assert!(e.contains("attn2.to_k"), "{e}");
}

#[test]
fn forward_checks_shapes_and_cancels_and_reports_progress() {
    let cfg = cfg_sd_like();
    let st = Store::new();
    let (x, ctx) = inputs(&cfg, 8, 3);
    Reference { cfg: &cfg, st: &st, conv_proj: false, cond: None }.forward(&x, 1.0, &ctx, 3);
    let w = st.weights();
    let u = UNet::load(&w, cfg.clone()).unwrap();
    let xt = Tensor::new(vec![1, 4, 8, 8], x.d.iter().map(|v| *v as f32).collect()).unwrap();
    let ct = Tensor::new(vec![1, 3, 12], ctx.iter().map(|v| *v as f32).collect()).unwrap();
    // progress is monotonic and ends at 1
    let seen = RefCell::new(Vec::new());
    u.forward(&xt, 3.0, &ct, &AtomicBool::new(false), &|p| seen.borrow_mut().push(p)).unwrap();
    let seen = seen.into_inner();
    assert!(seen.windows(2).all(|a| a[1] >= a[0]) && (seen.last().unwrap() - 1.0).abs() < 1e-6, "{seen:?}");
    // cancel before and in the middle
    assert_eq!(u.forward(&xt, 3.0, &ct, &AtomicBool::new(true), &|_| {}).err().as_deref(), Some("cancelled"));
    let flag = AtomicBool::new(false);
    let n = std::cell::Cell::new(0);
    let r = u.forward(&xt, 3.0, &ct, &flag, &|_| {
        n.set(n.get() + 1);
        if n.get() == 5 {
            flag.store(true, Ordering::SeqCst);
        }
    });
    assert_eq!(r.err().as_deref(), Some("cancelled"));
    assert_eq!(n.get(), 5);
    // shape errors, never a panic
    let bad = Tensor::zeros(&[1, 4, 6, 6]); // 6 is not a multiple of 4
    assert!(u.forward(&bad, 3.0, &ct, &AtomicBool::new(false), &|_| {}).unwrap_err().contains("multiple"));
    assert!(u.forward(&Tensor::zeros(&[1, 3, 8, 8]), 3.0, &ct, &AtomicBool::new(false), &|_| {}).is_err());
    assert!(u.forward(&xt, 3.0, &Tensor::zeros(&[1, 3, 11]), &AtomicBool::new(false), &|_| {}).is_err());
}

#[test]
fn configs_from_the_real_diffusers_json() {
    let sd = r#"{"act_fn":"silu","addition_embed_type":null,"attention_head_dim":[5,10,20,20],"block_out_channels":[320,640,1280,1280],
      "class_embed_type":null,"cross_attention_dim":1024,"down_block_types":["CrossAttnDownBlock2D","CrossAttnDownBlock2D","CrossAttnDownBlock2D","DownBlock2D"],
      "in_channels":4,"layers_per_block":2,"mid_block_type":"UNetMidBlock2DCrossAttn","norm_eps":1e-05,"norm_num_groups":32,"out_channels":4,
      "time_cond_proj_dim":null,"transformer_layers_per_block":1,
      "up_block_types":["UpBlock2D","CrossAttnUpBlock2D","CrossAttnUpBlock2D","CrossAttnUpBlock2D"],"use_linear_projection":true}"#;
    assert_eq!(UNetConfig::from_json(sd).unwrap(), UNetConfig::sd_turbo());
    let sdxs = r#"{"act_fn":"silu","attention_head_dim":8,"block_out_channels":[320,640,1280],"cross_attention_dim":768,
      "down_block_types":["DownBlock2D","CrossAttnDownBlock2D","CrossAttnDownBlock2D"],"in_channels":4,"layers_per_block":1,"mid_block_type":null,
      "norm_eps":1e-05,"norm_num_groups":32,"out_channels":4,"transformer_layers_per_block":1,
      "up_block_types":["CrossAttnUpBlock2D","CrossAttnUpBlock2D","UpBlock2D"],"use_linear_projection":false}"#;
    assert_eq!(UNetConfig::from_json(sdxs).unwrap(), UNetConfig::sdxs_512());
    // LCM-Dreamshaper-v7 (SD 1.5 with the guidance input): the real unet/config.json fields
    let lcm = r#"{"act_fn":"silu","addition_embed_type":null,"attention_head_dim":8,"block_out_channels":[320,640,1280,1280],"class_embed_type":null,
      "cross_attention_dim":768,"down_block_types":["CrossAttnDownBlock2D","CrossAttnDownBlock2D","CrossAttnDownBlock2D","DownBlock2D"],
      "encoder_hid_dim_type":null,"in_channels":4,"layers_per_block":2,"mid_block_type":"UNetMidBlock2DCrossAttn","norm_eps":1e-05,"norm_num_groups":32,
      "out_channels":4,"time_cond_proj_dim":256,"time_embedding_type":"positional","transformer_layers_per_block":1,
      "up_block_types":["UpBlock2D","CrossAttnUpBlock2D","CrossAttnUpBlock2D","CrossAttnUpBlock2D"],"use_linear_projection":false}"#;
    assert_eq!(UNetConfig::from_json(lcm).unwrap(), UNetConfig::lcm_sd15());
    assert!(UNetConfig::from_json(r#"{"time_cond_proj_dim":0,"block_out_channels":[32],"down_block_types":["DownBlock2D"],"up_block_types":["UpBlock2D"]}"#).is_err());
    assert!(UNetConfig::from_json(r#"{"time_cond_proj_dim":"x","block_out_channels":[32],"down_block_types":["DownBlock2D"],"up_block_types":["UpBlock2D"]}"#).is_err());
    assert!(UNetConfig::from_json(r#"{"act_fn":"gelu"}"#).is_err());
    assert!(UNetConfig::from_json("{").is_err());
}

#[test]
fn the_plans_of_the_real_models_have_the_spec_channel_tables() {
    let p = make_plan(&UNetConfig::sd_turbo()).unwrap();
    let ups: Vec<Vec<usize>> = p.up.iter().map(|l| l.res.iter().map(|r| r.cin).collect()).collect();
    assert_eq!(ups, vec![vec![2560, 2560, 2560], vec![2560, 2560, 1920], vec![1920, 1280, 960], vec![960, 640, 640]]);
    let downs: Vec<Vec<(usize, usize)>> = p.down.iter().map(|l| l.res.iter().map(|r| (r.cin, r.cout)).collect()).collect();
    assert_eq!(downs[1], vec![(320, 640), (640, 640)]);
    assert_eq!(downs[2], vec![(640, 1280), (1280, 1280)]);
    let q = make_plan(&UNetConfig::sdxs_512()).unwrap();
    assert!(q.mid.is_none());
    assert_eq!(q.up.iter().map(|l| l.res.len()).collect::<Vec<_>>(), vec![2, 2, 2]);
    assert_eq!(q.up[0].res[0].cin, 2560);
}

// ---------------------------------------------------------------------------------------------------------------------
// the LCM guidance input (time_cond_proj): an f64 graph with the condition against the f32 UNet

fn cfg_lcm_like() -> UNetConfig {
    let mut c = cfg_sd_like();
    c.time_cond_dim = Some(6);
    c
}

fn cond_values(n: usize) -> Vec<f64> {
    (0..n).map(|i| ((i as f64 + 1.0) * 0.9).sin() * 1.3).collect()
}

fn compare_cond(cfg: UNetConfig, cond: &[f64], timestep: f32) -> (f64, f64) {
    let st = Store::new();
    let tc = 5;
    let hw = 8;
    let (x, ctx) = inputs(&cfg, hw, tc);
    let reference = Reference { cfg: &cfg, st: &st, conv_proj: false, cond: Some(cond.to_vec()) };
    let want = reference.forward(&x, timestep as f64, &ctx, tc);
    let w = st.weights();
    let unet = UNet::load(&w, cfg.clone()).expect("the f64 reference and the plan disagree on the tensors");
    let xt = Tensor::new(vec![1, cfg.in_channels, hw, hw], x.d.iter().map(|v| *v as f32).collect()).unwrap();
    let ct = Tensor::new(vec![1, tc, cfg.cross_dim], ctx.iter().map(|v| *v as f32).collect()).unwrap();
    let cf: Vec<f32> = cond.iter().map(|v| *v as f32).collect();
    let got = unet.forward_cond(&xt, timestep, &ct, Some(&cf), &AtomicBool::new(false), &|_| {}).unwrap();
    let scale = want.d.iter().fold(0f64, |a, v| a.max(v.abs()));
    let err = got.data.iter().zip(&want.d).fold(0f64, |a, (g, w)| a.max((*g as f64 - w).abs()));
    assert!(scale > 0.05, "the reference output is degenerate ({scale})");
    (err, scale)
}

#[test]
fn unet_with_the_guidance_input_matches_the_f64_reference() {
    let cond = cond_values(6);
    let (err, scale) = compare_cond(cfg_lcm_like(), &cond, 759.0);
    assert!(err < 2e-3 * scale.max(1.0), "max abs error {err} against a reference scale of {scale}");
}

/// The condition must change the answer (otherwise the test above could pass with the input ignored), and a model with a condition
/// refuses a call without it or with the wrong width, a model without one refuses a condition.
#[test]
fn the_guidance_input_changes_the_output_and_is_validated() {
    let cfg = cfg_lcm_like();
    let st = Store::new();
    let (x, ctx) = inputs(&cfg, 8, 5);
    Reference { cfg: &cfg, st: &st, conv_proj: false, cond: Some(cond_values(6)) }.forward(&x, 100.0, &ctx, 5);
    let w = st.weights();
    let unet = UNet::load(&w, cfg.clone()).unwrap();
    let xt = Tensor::new(vec![1, 4, 8, 8], x.d.iter().map(|v| *v as f32).collect()).unwrap();
    let ct = Tensor::new(vec![1, 5, cfg.cross_dim], ctx.iter().map(|v| *v as f32).collect()).unwrap();
    let c1: Vec<f32> = cond_values(6).iter().map(|v| *v as f32).collect();
    let c2: Vec<f32> = c1.iter().map(|v| v * -1.0 + 0.3).collect();
    let no = AtomicBool::new(false);
    let a = unet.forward_cond(&xt, 100.0, &ct, Some(&c1), &no, &|_| {}).unwrap();
    let b = unet.forward_cond(&xt, 100.0, &ct, Some(&c2), &no, &|_| {}).unwrap();
    let d = a.data.iter().zip(&b.data).fold(0f32, |m, (p, q)| m.max((p - q).abs()));
    assert!(d > 1e-3, "the condition has no effect ({d})");
    assert!(unet.forward(&xt, 100.0, &ct, &no, &|_| {}).unwrap_err().contains("needs the guidance"));
    assert!(unet.forward_cond(&xt, 100.0, &ct, Some(&c1[..5]), &no, &|_| {}).unwrap_err().contains("5 values"));
    let st2 = Store::new();
    let plain = cfg_sd_like();
    let (_, ctx2) = inputs(&plain, 8, 5);
    Reference { cfg: &plain, st: &st2, conv_proj: false, cond: None }.forward(&inputs(&plain, 8, 5).0, 1.0, &ctx2, 5);
    let w2 = st2.weights();
    let u2 = UNet::load(&w2, plain.clone()).unwrap();
    let ct2 = Tensor::new(vec![1, 5, plain.cross_dim], ctx2.iter().map(|v| *v as f32).collect()).unwrap();
    assert!(u2.forward_cond(&xt, 1.0, &ct2, Some(&c1), &no, &|_| {}).unwrap_err().contains("no time condition"));
}

/// A guided model whose file has no `time_embedding.cond_proj` names the tensor.
#[test]
fn loading_a_guided_model_names_a_missing_cond_proj() {
    let cfg = cfg_sd_like(); // the weights of a model without the input
    let st = Store::new();
    let (x, ctx) = inputs(&cfg, 8, 5);
    Reference { cfg: &cfg, st: &st, conv_proj: false, cond: None }.forward(&x, 1.0, &ctx, 5);
    let w = st.weights();
    let mut guided = cfg.clone();
    guided.time_cond_dim = Some(6);
    let e = UNet::load(&w, guided).err().expect("must fail");
    assert!(e.contains("time_embedding.cond_proj"), "{e}");
}
