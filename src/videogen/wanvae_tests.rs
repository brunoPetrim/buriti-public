//! Tests of the Wan 2.2 video VAE. Everything runs on a tiny synthetic VAE with the SAME block structure as the real one
//! (4 stages, [false, true, true] temporal flags, patch 2, 3 res blocks per decoder stage, attention in the middle), with random
//! weights, against an independent f64 reference written below from the upstream source (whole stream, no chunking, no cache:
//! temporal "causal" = zero frames in front, the first latent frame skips the time convolution, the shortcut drops its first
//! frame). Planted bugs: `BURITI_PLANT_A23_VAE=<n>` (see the table in the decision draft).

use super::*;
use crate::imagegen::weights::{WTensor, Weights};
use std::sync::atomic::AtomicBool;

// ---------------------------------------------------------------------------------------------------------------------
// helpers

struct Rng(u64);
impl Rng {
    fn unif(&mut self) -> f64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as f64 / (1u64 << 53) as f64
    }
    fn norm(&mut self) -> f32 {
        ((self.unif() + self.unif() + self.unif() + self.unif() - 2.0) * 3f64.sqrt()) as f32
    }
}

fn tiny_cfg() -> WanVaeCfg {
    WanVaeCfg {
        z: 6,
        enc_dim: 4,
        dec_dim: 4,
        mult: vec![1, 2, 4, 4],
        num_res: 2,
        tdown: vec![false, true, true],
        patch: 2,
        mean: vec![0.1, -0.2, 0.3, -0.1, 0.2, 0.05],
        std: vec![0.5, 1.0, 0.8, 1.2, 0.6, 0.9],
    }
}

fn synth(cfg: &WanVaeCfg, seed: u64) -> Weights {
    let mut rng = Rng(seed | 1);
    let mut v = Vec::new();
    for (name, shape) in tensor_manifest(cfg) {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = if name.ends_with(".gamma") {
            (0..n).map(|_| 1.0 + 0.2 * rng.norm()).collect()
        } else if name.ends_with(".bias") {
            (0..n).map(|_| 0.1 * rng.norm()).collect()
        } else {
            let fan: usize = shape[1..].iter().product();
            let s = 1.0 / (fan as f32).sqrt();
            (0..n).map(|_| s * rng.norm()).collect()
        };
        v.push((name, WTensor::from_f32(&shape, &data)));
    }
    Weights::from_tensors(v)
}

fn rand_latents(cfg: &WanVaeCfg, t: usize, h: usize, w: usize, seed: u64) -> Latents {
    let mut rng = Rng(seed | 1);
    Latents { z: cfg.z, t, h, w, data: (0..cfg.z * t * h * w).map(|_| rng.norm()).collect() }
}

fn no_progress() -> impl FnMut(usize, usize) {
    |_, _| {}
}

/// Decode to unclamped f32 `[F][3][H][W]`.
fn decode_f32(vae: &WanVae, lat: &Latents, tiling: Tiling) -> Vec<f32> {
    let nf = vae.cfg.t_factor() * (lat.t - 1) + 1;
    let (hh, ww) = (lat.h * vae.cfg.s_factor(), lat.w * vae.cfg.s_factor());
    let mut out = vec![f32::NAN; nf * 3 * hh * ww];
    let cancel = AtomicBool::new(false);
    let mut sink = |f: usize, py: usize, px: usize, ph: usize, pw: usize, data: &[f32]| {
        for c in 0..3 {
            for y in 0..ph {
                for x in 0..pw {
                    out[((f * 3 + c) * hh + py + y) * ww + px + x] = data[(c * ph + y) * pw + x];
                }
            }
        }
    };
    vae.decode_with(lat, tiling, &mut no_progress(), &cancel, &mut sink).unwrap();
    out
}

// ---------------------------------------------------------------------------------------------------------------------
// the f64 reference (naive, whole stream)

#[derive(Clone)]
struct R {
    t: usize,
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f64>,
}
impl R {
    fn zeros(t: usize, c: usize, h: usize, w: usize) -> R {
        R { t, c, h, w, d: vec![0.0; t * c * h * w] }
    }
    fn i(&self, t: usize, c: usize, y: usize, x: usize) -> usize {
        ((t * self.c + c) * self.h + y) * self.w + x
    }
    fn frames(&self, a: usize, b: usize) -> R {
        let n = self.c * self.h * self.w;
        R { t: b - a, c: self.c, h: self.h, w: self.w, d: self.d[a * n..b * n].to_vec() }
    }
    fn cat(&self, o: &R) -> R {
        let mut d = self.d.clone();
        d.extend_from_slice(&o.d);
        R { t: self.t + o.t, c: self.c, h: self.h, w: self.w, d }
    }
}

fn gwt(w: &Weights, n: &str) -> Vec<f64> {
    w.get(n).unwrap().to_f32().iter().map(|v| *v as f64).collect()
}

#[allow(clippy::too_many_arguments)]
fn rconv(x: &R, w: &[f64], b: &[f64], cout: usize, kt: usize, kh: usize, st: usize, ss: usize, pad: usize, pt: usize) -> R {
    let cin = x.c;
    let tt = x.t + pt;
    assert!(tt >= kt);
    let to = (tt - kt) / st + 1;
    let ho = (x.h + 2 * pad - kh) / ss + 1;
    let wo = (x.w + 2 * pad - kh) / ss + 1;
    let mut o = R::zeros(to, cout, ho, wo);
    for ot in 0..to {
        for co in 0..cout {
            for oy in 0..ho {
                for ox in 0..wo {
                    let mut s = b[co];
                    for ci in 0..cin {
                        for a in 0..kt {
                            let tf = (ot * st + a) as isize - pt as isize;
                            if tf < 0 || tf as usize >= x.t {
                                continue;
                            }
                            for ky in 0..kh {
                                let iy = (oy * ss + ky) as isize - pad as isize;
                                if iy < 0 || iy >= x.h as isize {
                                    continue;
                                }
                                for kx in 0..kh {
                                    let ix = (ox * ss + kx) as isize - pad as isize;
                                    if ix < 0 || ix >= x.w as isize {
                                        continue;
                                    }
                                    s += w[(((co * cin + ci) * kt + a) * kh + ky) * kh + kx] * x.d[x.i(tf as usize, ci, iy as usize, ix as usize)];
                                }
                            }
                        }
                    }
                    let k = o.i(ot, co, oy, ox);
                    o.d[k] = s;
                }
            }
        }
    }
    o
}

#[allow(clippy::too_many_arguments)]
fn rcn(x: &R, w: &Weights, name: &str, kt: usize, kh: usize, st: usize, ss: usize, pad: usize, pt: usize) -> R {
    let wn = format!("{name}.weight");
    let cout = w.shape(&wn).unwrap()[0];
    rconv(x, &gwt(w, &wn), &gwt(w, &format!("{name}.bias")), cout, kt, kh, st, ss, pad, pt)
}

fn rrms(x: &R, gamma: &[f64], silu: bool) -> R {
    let mut o = x.clone();
    for t in 0..x.t {
        for y in 0..x.h {
            for xx in 0..x.w {
                let mut s = 0.0;
                for c in 0..x.c {
                    let v = x.d[x.i(t, c, y, xx)];
                    s += v * v;
                }
                let n = s.sqrt().max(1e-12);
                for c in 0..x.c {
                    let k = x.i(t, c, y, xx);
                    let mut v = x.d[k] / n * (x.c as f64).sqrt() * gamma[c];
                    if silu {
                        v = v / (1.0 + (-v).exp());
                    }
                    o.d[k] = v;
                }
            }
        }
    }
    o
}

fn radd(a: &R, b: &R) -> R {
    assert_eq!((a.t, a.c, a.h, a.w), (b.t, b.c, b.h, b.w));
    R { t: a.t, c: a.c, h: a.h, w: a.w, d: a.d.iter().zip(&b.d).map(|(x, y)| x + y).collect() }
}

fn rres(x: &R, w: &Weights, p: &str, cin: usize, cout: usize) -> R {
    let h = if cin != cout { rcn(x, w, &format!("{p}.shortcut"), 1, 1, 1, 1, 0, 0) } else { x.clone() };
    let y = rrms(x, &gwt(w, &format!("{p}.residual.0.gamma")), true);
    let y = rcn(&y, w, &format!("{p}.residual.2"), 3, 3, 1, 1, 1, 2);
    let y = rrms(&y, &gwt(w, &format!("{p}.residual.3.gamma")), true);
    let y = rcn(&y, w, &format!("{p}.residual.6"), 3, 3, 1, 1, 1, 2);
    radd(&y, &h)
}

fn ratt(x: &R, w: &Weights, p: &str) -> R {
    let c = x.c;
    let hw = x.h * x.w;
    let mut out = x.clone();
    for t in 0..x.t {
        let f = x.frames(t, t + 1);
        let n = rrms(&f, &gwt(w, &format!("{p}.norm.gamma")), false);
        let qkv = rcn(&n, w, &format!("{p}.to_qkv"), 1, 1, 1, 1, 0, 0); // [1, 3c, h, w]
        let at = |part: usize, ch: usize, j: usize| qkv.d[(part * c + ch) * hw + j];
        let mut att = R::zeros(1, c, x.h, x.w);
        for i in 0..hw {
            let mut sc = vec![0.0; hw];
            for j in 0..hw {
                let mut s = 0.0;
                for ch in 0..c {
                    s += at(0, ch, i) * at(1, ch, j);
                }
                sc[j] = s / (c as f64).sqrt();
            }
            let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
            let ex: Vec<f64> = sc.iter().map(|v| (v - mx).exp()).collect();
            let sum: f64 = ex.iter().sum();
            for ch in 0..c {
                let mut s = 0.0;
                for j in 0..hw {
                    s += ex[j] / sum * at(2, ch, j);
                }
                att.d[ch * hw + i] = s;
            }
        }
        let pr = rcn(&att, w, &format!("{p}.proj"), 1, 1, 1, 1, 0, 0);
        for k in 0..pr.d.len() {
            let idx = t * c * hw + k;
            out.d[idx] += pr.d[k];
        }
    }
    out
}

fn rnearest(x: &R) -> R {
    let mut o = R::zeros(x.t, x.c, x.h * 2, x.w * 2);
    for t in 0..x.t {
        for c in 0..x.c {
            for y in 0..o.h {
                for xx in 0..o.w {
                    let k = o.i(t, c, y, xx);
                    o.d[k] = x.d[x.i(t, c, y / 2, xx / 2)];
                }
            }
        }
    }
    o
}

/// Literal version of `DupUp3D` (repeat_interleave, view, permute), with the drop of the first frames.
fn rdup(x: &R, cin: usize, cout: usize, ft: usize, fs: usize, first: bool) -> R {
    let factor = ft * fs * fs;
    let repeats = cout * factor / cin;
    let mut o = R::zeros(x.t * ft, cout, x.h * fs, x.w * fs);
    for co in 0..cout {
        for ti in 0..ft {
            for si in 0..fs {
                for sj in 0..fs {
                    let j = ((co * ft + ti) * fs + si) * fs + sj;
                    let src_c = j / repeats;
                    for t in 0..x.t {
                        for y in 0..x.h {
                            for xx in 0..x.w {
                                let k = o.i(t * ft + ti, co, y * fs + si, xx * fs + sj);
                                o.d[k] = x.d[x.i(t, src_c, y, xx)];
                            }
                        }
                    }
                }
            }
        }
    }
    if first {
        o.frames(ft - 1, o.t)
    } else {
        o
    }
}

/// Whole-stream version of `upsample3d`'s time part: frame 0 passes, the others go through the (3,1,1) conv with 2 zero frames
/// of history, and output channel `k*c + ch` becomes frame `2t + k`.
fn rtimeup(x: &R, w: &Weights, p: &str) -> R {
    if x.t == 1 {
        return x.clone();
    }
    let rest = x.frames(1, x.t);
    let y = rcn(&rest, w, &format!("{p}.time_conv"), 3, 1, 1, 1, 0, 2);
    let c = y.c / 2;
    let mut o = R::zeros(y.t * 2, c, y.h, y.w);
    for t in 0..y.t {
        for k in 0..2 {
            for ch in 0..c {
                for yy in 0..y.h {
                    for xx in 0..y.w {
                        let dst = o.i(2 * t + k, ch, yy, xx);
                        o.d[dst] = y.d[y.i(t, k * c + ch, yy, xx)];
                    }
                }
            }
        }
    }
    x.frames(0, 1).cat(&o)
}

fn ref_decode(cfg: &WanVaeCfg, w: &Weights, lat: &Latents) -> R {
    let n = cfg.stages();
    let dims = cfg.dec_dims();
    let mut z = R::zeros(lat.t, lat.z, lat.h, lat.w);
    for ch in 0..lat.z {
        for t in 0..lat.t {
            for y in 0..lat.h {
                for x in 0..lat.w {
                    let k = z.i(t, ch, y, x);
                    z.d[k] = lat.data[((ch * lat.t + t) * lat.h + y) * lat.w + x] as f64 * cfg.std[ch] as f64 + cfg.mean[ch] as f64;
                }
            }
        }
    }
    let x = rcn(&z, w, "conv2", 1, 1, 1, 1, 0, 0);
    let x = rcn(&x, w, "decoder.conv1", 3, 3, 1, 1, 1, 2);
    let d0 = dims[0];
    let x = rres(&x, w, "decoder.middle.0", d0, d0);
    let x = ratt(&x, w, "decoder.middle.1");
    let mut x = rres(&x, w, "decoder.middle.2", d0, d0);
    for s in 0..n {
        let up = s != n - 1;
        let tflag = cfg.tup_at(s);
        let (cin, cout) = (dims[s], dims[s + 1]);
        let pre = format!("decoder.upsamples.{s}.upsamples");
        let sc = if up { Some(rdup(&x, cin, cout, if tflag { 2 } else { 1 }, 2, true)) } else { None };
        let mut m = x.clone();
        let mut ic = cin;
        for b in 0..cfg.num_res + 1 {
            m = rres(&m, w, &format!("{pre}.{b}"), ic, cout);
            ic = cout;
        }
        if up {
            let p = format!("{pre}.{}", cfg.num_res + 1);
            if tflag {
                m = rtimeup(&m, w, &p);
            }
            m = rnearest(&m);
            m = rcn(&m, w, &format!("{p}.resample.1"), 1, 3, 1, 1, 1, 0);
        }
        x = if let Some(sc) = sc { radd(&m, &sc) } else { m };
    }
    let y = rrms(&x, &gwt(w, "decoder.head.0.gamma"), true);
    let y = rcn(&y, w, "decoder.head.2", 3, 3, 1, 1, 1, 2);
    // unpatchify: b (c r q) f h w -> b c f (h q) (w r)
    let p = cfg.patch;
    let mut o = R::zeros(y.t, 3, y.h * p, y.w * p);
    for t in 0..y.t {
        for c in 0..3 {
            for r in 0..p {
                for q in 0..p {
                    for hh in 0..y.h {
                        for ww in 0..y.w {
                            let dst = o.i(t, c, hh * p + q, ww * p + r);
                            o.d[dst] = y.d[y.i(t, (c * p + r) * p + q, hh, ww)];
                        }
                    }
                }
            }
        }
    }
    o
}

/// Literal AvgDown3D on one chunk (pad the front of time, view, permute, mean over groups).
fn ravg(x: &R, cin: usize, cout: usize, ft: usize, fs: usize) -> R {
    let factor = ft * fs * fs;
    let group = cin * factor / cout;
    let pad = (ft - x.t % ft) % ft;
    let t2 = (x.t + pad) / ft;
    let (ho, wo) = (x.h / fs, x.w / fs);
    let mut o = R::zeros(t2, cout, ho, wo);
    for tp in 0..t2 {
        for co in 0..cout {
            for y in 0..ho {
                for xx in 0..wo {
                    let mut s = 0.0;
                    for g in 0..group {
                        let j = co * group + g;
                        let c = j / factor;
                        let r = j % factor;
                        let (ti, si, sj) = (r / (fs * fs), (r / fs) % fs, r % fs);
                        let tin = (tp * ft + ti) as isize - pad as isize;
                        if tin >= 0 {
                            s += x.d[x.i(tin as usize, c, y * fs + si, xx * fs + sj)];
                        }
                    }
                    let k = o.i(tp, co, y, xx);
                    o.d[k] = s / group as f64;
                }
            }
        }
    }
    o
}

/// Whole-stream encoder: returns the normalised `mu` as `[T][z][h][w]`.
fn ref_encode(cfg: &WanVaeCfg, w: &Weights, fr: &Frames) -> R {
    let n = cfg.stages();
    let dims = cfg.enc_dims();
    let p = cfg.patch;
    let (ph, pw) = (fr.h / p, fr.w / p);
    let mut x = R::zeros(fr.n, cfg.pix_ch(), ph, pw);
    for f in 0..fr.n {
        for c in 0..3 {
            for r in 0..p {
                for q in 0..p {
                    for hh in 0..ph {
                        for ww in 0..pw {
                            let k = x.i(f, (c * p + r) * p + q, hh, ww);
                            x.d[k] = fr.rgb[((f * fr.h + hh * p + q) * fr.w + ww * p + r) * 3 + c] as f64 / 127.5 - 1.0;
                        }
                    }
                }
            }
        }
    }
    let mut x = rcn(&x, w, "encoder.conv1", 3, 3, 1, 1, 1, 2);
    for s in 0..n {
        let down = s != n - 1;
        let tflag = cfg.tdown_at(s);
        let (cin, cout) = (dims[s], dims[s + 1]);
        let pre = format!("encoder.downsamples.{s}.downsamples");
        let fs = if down { 2 } else { 1 };
        let ft = if tflag { 2 } else { 1 };
        // shortcut: the first frame is its own chunk (padded in front), the rest are chunks of `ft` frames
        let sc = if ft == 2 {
            let a = ravg(&x.frames(0, 1), cin, cout, ft, fs);
            if x.t > 1 {
                a.cat(&ravg(&x.frames(1, x.t), cin, cout, ft, fs))
            } else {
                a
            }
        } else {
            ravg(&x, cin, cout, ft, fs)
        };
        let mut m = x.clone();
        let mut ic = cin;
        for b in 0..cfg.num_res {
            m = rres(&m, w, &format!("{pre}.{b}"), ic, cout);
            ic = cout;
        }
        if down {
            let pr = format!("{pre}.{}", cfg.num_res);
            // zero pad right and bottom, then stride 2 without padding, per frame
            let mut pd = R::zeros(m.t, m.c, m.h + 1, m.w + 1);
            for t in 0..m.t {
                for c in 0..m.c {
                    for y in 0..m.h {
                        for xx in 0..m.w {
                            let k = pd.i(t, c, y, xx);
                            pd.d[k] = m.d[m.i(t, c, y, xx)];
                        }
                    }
                }
            }
            m = rcn(&pd, w, &format!("{pr}.resample.1"), 1, 3, 1, 2, 0, 0);
            // upstream skips the time convolution while only the first frame exists (a single picture)
            if tflag && m.t >= 3 {
                let y = rcn(&m, w, &format!("{pr}.time_conv"), 3, 1, 2, 1, 0, 0);
                m = m.frames(0, 1).cat(&y);
            }
        }
        x = radd(&m, &sc);
    }
    let e = dims[n];
    let x = rres(&x, w, "encoder.middle.0", e, e);
    let x = ratt(&x, w, "encoder.middle.1");
    let x = rres(&x, w, "encoder.middle.2", e, e);
    let x = rrms(&x, &gwt(w, "encoder.head.0.gamma"), true);
    let x = rcn(&x, w, "encoder.head.2", 3, 3, 1, 1, 1, 2);
    let mu = rcn(&x, w, "conv1", 1, 1, 1, 1, 0, 0);
    let mut o = R::zeros(mu.t, cfg.z, mu.h, mu.w);
    for t in 0..mu.t {
        for ch in 0..cfg.z {
            for y in 0..mu.h {
                for xx in 0..mu.w {
                    let k = o.i(t, ch, y, xx);
                    o.d[k] = (mu.d[mu.i(t, ch, y, xx)] - cfg.mean[ch] as f64) * (1.0 / cfg.std[ch] as f64);
                }
            }
        }
    }
    o
}

fn max_err(a: &[f32], b: &[f64]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut m = 0f64;
    for (x, y) in a.iter().zip(b) {
        let e = ((*x as f64) - y).abs() / (1.0 + y.abs());
        if e.is_nan() {
            return f64::INFINITY;
        }
        m = m.max(e);
    }
    m
}

// ---------------------------------------------------------------------------------------------------------------------
// tests

#[test]
fn manifest_matches_the_real_header() {
    // Read from the header of Wan2.2_VAE.safetensors (HTTP range request, 2026-12-18): 196 tensors, all F16, 704,688,668 values.
    let cfg = WanVaeCfg::wan22();
    let m = tensor_manifest(&cfg);
    assert_eq!(m.len(), 196);
    let total: usize = m.iter().map(|(_, s)| s.iter().product::<usize>()).sum();
    assert_eq!(total, 704_688_668);
    let find = |n: &str| m.iter().find(|(k, _)| k == n).map(|(_, s)| s.clone());
    assert_eq!(find("decoder.upsamples.0.upsamples.3.time_conv.weight"), Some(vec![2048, 1024, 3, 1, 1]));
    assert_eq!(find("decoder.upsamples.1.upsamples.3.time_conv.bias"), Some(vec![2048]));
    assert_eq!(find("decoder.upsamples.2.upsamples.3.resample.1.weight"), Some(vec![512, 512, 3, 3]));
    assert_eq!(find("decoder.upsamples.2.upsamples.3.time_conv.weight"), None);
    assert_eq!(find("decoder.upsamples.3.upsamples.3.resample.1.weight"), None);
    assert_eq!(find("decoder.upsamples.2.upsamples.0.shortcut.weight"), Some(vec![512, 1024, 1, 1, 1]));
    assert_eq!(find("decoder.upsamples.3.upsamples.0.residual.2.weight"), Some(vec![256, 512, 3, 3, 3]));
    assert_eq!(find("decoder.middle.1.norm.gamma"), Some(vec![1024, 1, 1]));
    assert_eq!(find("decoder.middle.1.to_qkv.weight"), Some(vec![3072, 1024, 1, 1]));
    assert_eq!(find("decoder.head.2.weight"), Some(vec![12, 256, 3, 3, 3]));
    assert_eq!(find("encoder.conv1.weight"), Some(vec![160, 12, 3, 3, 3]));
    assert_eq!(find("encoder.downsamples.0.downsamples.2.time_conv.weight"), None);
    assert_eq!(find("encoder.downsamples.1.downsamples.2.time_conv.weight"), Some(vec![320, 320, 3, 1, 1]));
    assert_eq!(find("encoder.downsamples.2.downsamples.2.time_conv.weight"), Some(vec![640, 640, 3, 1, 1]));
    assert_eq!(find("encoder.downsamples.3.downsamples.1.residual.6.weight"), Some(vec![640, 640, 3, 3, 3]));
    assert_eq!(find("encoder.head.2.weight"), Some(vec![96, 640, 3, 3, 3]));
    assert_eq!(find("encoder.middle.1.to_qkv.weight"), Some(vec![1920, 640, 1, 1]));
    assert_eq!(find("conv1.weight"), Some(vec![96, 96, 1, 1, 1]));
    assert_eq!(find("conv2.weight"), Some(vec![48, 48, 1, 1, 1]));
    // no duplicates
    let mut names: Vec<&String> = m.iter().map(|(k, _)| k).collect();
    names.sort();
    names.dedup();
    assert_eq!(names.len(), 196);
}

#[test]
fn wan22_constants() {
    let c = WanVaeCfg::wan22();
    assert_eq!(c.mean.len(), 48);
    assert_eq!(c.std.len(), 48);
    assert!(c.std.iter().all(|s| *s > 0.0));
    assert_eq!((c.mean[0], c.mean[19], c.mean[47]), (-0.2289, 0.5109, -0.0667));
    assert_eq!((c.std[0], c.std[39], c.std[47]), (0.4765, 1.6887, 0.7744));
    assert_eq!(c.t_factor(), 4);
    assert_eq!(c.s_factor(), 16);
    assert_eq!(c.enc_dims(), vec![160, 160, 320, 640, 640]);
    assert_eq!(c.dec_dims(), vec![1024, 1024, 1024, 512, 256]);
    assert_eq!(c.tup(), vec![true, true, false]);
    assert_eq!(c.tail_split(), 2);
    assert_eq!(c.receptive_halo(), 13);
    assert_eq!(c.pix_ch(), 12);
    // the tiny configuration has the same structure, hence the same field
    assert_eq!(tiny_cfg().receptive_halo(), 13);
    assert_eq!(tiny_cfg().t_factor(), 4);
}

#[test]
fn new_checks_the_tensors() {
    let cfg = tiny_cfg();
    let w = synth(&cfg, 7);
    assert!(WanVae::new(&w, cfg.clone()).is_ok());
    // a missing tensor and a wrong shape are errors that name the tensor
    let mut list = Vec::new();
    for (n, s) in tensor_manifest(&cfg) {
        if n == "decoder.head.2.bias" {
            continue;
        }
        let mut s2 = s.clone();
        if n == "conv2.weight" {
            s2[0] += 1;
        }
        let k: usize = s2.iter().product();
        list.push((n, WTensor::from_f32(&s2, &vec![0.0f32; k])));
    }
    let bad = Weights::from_tensors(list);
    let e = WanVae::new(&bad, cfg).err().unwrap();
    assert!(e.contains("conv2.weight") || e.contains("decoder.head.2.bias"), "{e}");
}

#[test]
fn conv_matches_f64_reference() {
    let mut rng = Rng(99);
    // (cin, cout, kt, kh, st, ss, pad, t, h, w)
    let cases = [
        (3usize, 4usize, 3usize, 3usize, 1usize, 1usize, 1usize, 5usize, 6usize, 7usize),
        (5, 3, 3, 1, 2, 1, 0, 7, 3, 4),
        (4, 6, 1, 3, 1, 2, 0, 2, 9, 8),
        (6, 2, 1, 1, 1, 1, 0, 3, 4, 5),
        (2, 3, 3, 3, 1, 1, 1, 3, 1, 1),
    ];
    for (cin, cout, kt, kh, st, ss, pad, t, h, w) in cases {
        let nw = cout * cin * kt * kh * kh;
        let wd: Vec<f32> = (0..nw).map(|_| rng.norm()).collect();
        let bd: Vec<f32> = (0..cout).map(|_| rng.norm()).collect();
        let xd: Vec<f32> = (0..t * cin * h * w).map(|_| rng.norm()).collect();
        let wt = WTensor::from_f32(&[cout, cin, kt, kh, kh], &wd);
        let bt = WTensor::from_f32(&[cout], &bd);
        let x = Vol { t, c: cin, h, w, d: xd.clone() };
        let y = conv_valid(&x, &wt, Some(&bt), ConvP { kt, kh, st, ss, pad }).unwrap();
        let xr = R { t, c: cin, h, w, d: xd.iter().map(|v| *v as f64).collect() };
        let r = rconv(&xr, &wd.iter().map(|v| *v as f64).collect::<Vec<_>>(), &bd.iter().map(|v| *v as f64).collect::<Vec<_>>(), cout, kt, kh, st, ss, pad, 0);
        assert_eq!((y.t, y.c, y.h, y.w), (r.t, r.c, r.h, r.w));
        assert!(max_err(&y.d, &r.d) < 1e-4, "case {cin} {cout} {kt} {kh} {st} {ss} {pad}: {}", max_err(&y.d, &r.d));
    }
    // errors, not panics
    let wt = WTensor::from_f32(&[2, 3, 3, 3, 3], &vec![0.0f32; 2 * 3 * 27]);
    let x = Vol::zeros(2, 3, 4, 4);
    assert!(conv_valid(&x, &wt, None, ConvP { kt: 3, kh: 3, st: 1, ss: 1, pad: 1 }).is_err()); // 2 frames < kt 3
    assert!(conv_valid(&Vol::zeros(3, 4, 4, 4), &wt, None, ConvP { kt: 3, kh: 3, st: 1, ss: 1, pad: 1 }).is_err()); // channels
}

#[test]
fn causal_cache_is_chunk_independent() {
    // one 4-frame chunk == frames 1, 2, 1 through the same cache, for a kernel-3 causal convolution
    let cfg = tiny_cfg();
    let w = synth(&cfg, 11);
    let vae = WanVae::new(&w, cfg.clone()).unwrap();
    let mut rng = Rng(5);
    let x = Vol { t: 4, c: cfg.z, h: 5, w: 4, d: (0..4 * cfg.z * 20).map(|_| rng.norm()).collect() };
    let mut f1 = Feat::new();
    let a = vae.cconv(&mut f1, &x, "decoder.conv1", 3, 3).unwrap();
    let mut f2 = Feat::new();
    let mut parts: Vec<Vol> = Vec::new();
    for (lo, hi) in [(0usize, 1usize), (1, 3), (3, 4)] {
        f2.idx = 0;
        parts.push(vae.cconv(&mut f2, &x.take_frames(lo, hi), "decoder.conv1", 3, 3).unwrap());
    }
    let mut b = parts[0].clone();
    for p in &parts[1..] {
        b = Vol::cat_t(&b, p).unwrap();
    }
    assert_eq!((a.t, a.c, a.h, a.w), (b.t, b.c, b.h, b.w));
    let md = a.d.iter().zip(&b.d).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
    assert!(md < 1e-5, "chunked vs whole: {md}");
    // and the first output frame sees ZERO history (causal), not the later frames
    let mut f3 = Feat::new();
    let one = vae.cconv(&mut f3, &x.take_frames(0, 1), "decoder.conv1", 3, 3).unwrap();
    let md0 = a.d[..one.d.len()].iter().zip(&one.d).map(|(p, q)| (p - q).abs()).fold(0f32, f32::max);
    assert!(md0 < 1e-5, "frame 0 must not depend on later frames: {md0}");
}

#[test]
fn dup_up_layout_and_first_drop() {
    // ft 2, fs 1: cin 4 -> cout 2 (repeats 2): output frame ti of channel co comes from input channel 2*co + ti
    let mut x = Vol::zeros(1, 4, 1, 1);
    x.d = vec![10.0, 11.0, 12.0, 13.0];
    let o = dup_up(&x, 4, 2, 2, 1, false).unwrap();
    assert_eq!((o.t, o.c), (2, 2));
    assert_eq!(o.d, vec![10.0, 12.0, 11.0, 13.0]); // frame 0: [ch0 <- 10, ch1 <- 12]; frame 1: [11, 13]
    // first chunk: the first frame is dropped
    let f = dup_up(&x, 4, 2, 2, 1, true).unwrap();
    assert_eq!(f.t, 1);
    assert_eq!(f.d, vec![11.0, 13.0]);
    // spatial: ft 1, fs 2, cin 2 -> cout 1: row parity picks the channel, column parity does not
    let mut y = Vol::zeros(1, 2, 1, 1);
    y.d = vec![5.0, 6.0];
    let s = dup_up(&y, 2, 1, 1, 2, false).unwrap();
    assert_eq!((s.h, s.w), (2, 2));
    assert_eq!(s.d, vec![5.0, 5.0, 6.0, 6.0]);
}

#[test]
fn unpatchify_channel_order() {
    // 12 channels of a 1x1 map: channel (c*2 + r)*2 + q is pixel (row q, col r) of colour c
    let mut v = Vol::zeros(1, 12, 1, 1);
    for ch in 0..12 {
        v.d[ch] = ch as f32;
    }
    let o = unpatchify_region(&v, 0, 0, 1, 0, 1, 2);
    // o is [3, 2, 2]: colour 1, row 1 (q=1), col 0 (r=0) -> channel (1*2+0)*2+1 = 5
    assert_eq!(o[(1 * 2 + 1) * 2 + 0], 5.0);
    // colour 2, row 0, col 1 -> channel (2*2+1)*2+0 = 10
    assert_eq!(o[(2 * 2 + 0) * 2 + 1], 10.0);
    assert_eq!(o[(0 * 2 + 1) * 2 + 1], 3.0);
}

#[test]
fn normalisation_direction() {
    // z = 0 decodes to the mean; encode is the inverse
    let cfg = tiny_cfg();
    let w = synth(&cfg, 3);
    let vae = WanVae::new(&w, cfg.clone()).unwrap();
    let lat = Latents { z: cfg.z, t: 1, h: 1, w: 1, data: vec![0.0; cfg.z] };
    let f = vae.latent_frame(&lat, 0);
    for ch in 0..cfg.z {
        assert!((f.d[ch] - cfg.mean[ch]).abs() < 1e-6);
    }
    let lat1 = Latents { z: cfg.z, t: 1, h: 1, w: 1, data: vec![1.0; cfg.z] };
    let f1 = vae.latent_frame(&lat1, 0);
    for ch in 0..cfg.z {
        assert!((f1.d[ch] - (cfg.mean[ch] + cfg.std[ch])).abs() < 1e-5);
    }
}

#[test]
fn decode_equals_f64_reference_and_frame_count() {
    let cfg = tiny_cfg();
    let w = synth(&cfg, 21);
    let vae = WanVae::new(&w, cfg.clone()).unwrap();
    for (t, h, wd, seed) in [(1usize, 3usize, 4usize, 1u64), (3, 4, 5, 2)] {
        let lat = rand_latents(&cfg, t, h, wd, seed);
        let got = decode_f32(&vae, &lat, Tiling::whole());
        let r = ref_decode(&cfg, &w, &lat);
        assert_eq!(r.t, 4 * (t - 1) + 1, "reference frame count");
        assert_eq!((r.h, r.w), (h * 16, wd * 16));
        // our buffer is [F][3][H][W], the reference [F][3][H][W] too
        assert_eq!(got.len(), r.d.len());
        let e = max_err(&got, &r.d);
        assert!(e < 2e-3, "t={t}: decode differs from the f64 reference by {e}");
    }
    // the public call: shapes, clamp and 8 bit
    let lat = rand_latents(&cfg, 2, 3, 3, 9);
    let fr = vae.decode(&lat, Tiling::whole(), &mut no_progress(), &AtomicBool::new(false)).unwrap();
    assert_eq!((fr.n, fr.h, fr.w), (5, 48, 48));
    assert_eq!(fr.rgb.len(), 5 * 48 * 48 * 3);
}

#[test]
fn tiling_is_exact_with_the_receptive_halo() {
    let cfg = tiny_cfg();
    let w = synth(&cfg, 33);
    let vae = WanVae::new(&w, cfg.clone()).unwrap();
    let halo = cfg.receptive_halo();
    // columns only (h = 4 keeps the cost low; the halo is clipped at the top and bottom), then rows only
    for (h, wd) in [(4usize, 40usize), (40, 4)] {
        let lat = rand_latents(&cfg, 2, h, wd, 77);
        let whole = decode_f32(&vae, &lat, Tiling::whole());
        let tiled = decode_f32(&vae, &lat, Tiling { core_h: 8, core_w: 8, halo });
        assert!(tiled.iter().all(|v| !v.is_nan()), "every pixel must be written");
        let md = whole.iter().zip(&tiled).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(md < 1e-4, "{h}x{wd}: tiled differs from untiled by {md}");
        // sanity of the test itself: without a halo the seams are visible
        let bad = decode_f32(&vae, &lat, Tiling { core_h: 8, core_w: 8, halo: 0 });
        let mb = whole.iter().zip(&bad).map(|(a, b)| (a - b).abs()).fold(0f32, f32::max);
        assert!(mb > 1e-2, "{h}x{wd}: a tile without halo should differ clearly, got {mb}");
    }
}

#[test]
fn encode_equals_f64_reference() {
    let cfg = tiny_cfg();
    let w = synth(&cfg, 55);
    let vae = WanVae::new(&w, cfg.clone()).unwrap();
    let mut rng = Rng(8);
    for n in [1usize, 5, 9] {
        let (h, wd) = (32usize, 48usize);
        let rgb: Vec<u8> = (0..n * h * wd * 3).map(|_| (rng.unif() * 255.0) as u8).collect();
        let fr = Frames { n, h, w: wd, rgb };
        let lat = vae.encode(&fr, &mut no_progress(), &AtomicBool::new(false)).unwrap();
        let t = 1 + (n - 1) / 4;
        assert_eq!((lat.z, lat.t, lat.h, lat.w), (cfg.z, t, 2, 3));
        let r = ref_encode(&cfg, &w, &fr);
        assert_eq!((r.t, r.c, r.h, r.w), (t, cfg.z, 2, 3));
        // ours is [z][t][h][w], the reference [t][z][h][w]
        let mut mine = vec![0f64; r.d.len()];
        for ch in 0..cfg.z {
            for ti in 0..t {
                for k in 0..6 {
                    mine[r.i(ti, ch, k / 3, k % 3)] = lat.data[(ch * t + ti) * 6 + k] as f64;
                }
            }
        }
        let e = r.d.iter().zip(&mine).map(|(a, b)| (a - b).abs() / (1.0 + a.abs())).fold(0f64, f64::max);
        assert!(e < 2e-3, "n={n}: encode differs from the f64 reference by {e}");
    }
}

#[test]
fn encode_decode_shapes_and_errors() {
    let cfg = tiny_cfg();
    let w = synth(&cfg, 5);
    let vae = WanVae::new(&w, cfg.clone()).unwrap();
    let ok = AtomicBool::new(false);
    let mk = |n: usize, h: usize, wd: usize| Frames { n, h, w: wd, rgb: vec![128; n * h * wd * 3] };
    assert!(vae.encode(&mk(4, 32, 32), &mut no_progress(), &ok).is_err(), "4 frames is not 1 + 4k");
    assert!(vae.encode(&mk(5, 30, 32), &mut no_progress(), &ok).is_err(), "height not a multiple of 16");
    assert!(vae.encode(&mk(0, 32, 32), &mut no_progress(), &ok).is_err());
    let bad = Frames { n: 1, h: 32, w: 32, rgb: vec![0; 5] };
    assert!(vae.encode(&bad, &mut no_progress(), &ok).is_err());
    let l = vae.encode(&mk(9, 32, 32), &mut no_progress(), &ok).unwrap();
    assert_eq!((l.z, l.t, l.h, l.w), (6, 3, 2, 2));
    let wrong = Latents { z: 5, t: 1, h: 1, w: 1, data: vec![0.0; 5] };
    assert!(vae.decode(&wrong, Tiling::whole(), &mut no_progress(), &ok).is_err());
}

#[test]
fn cancel_and_progress() {
    let cfg = tiny_cfg();
    let w = synth(&cfg, 6);
    let vae = WanVae::new(&w, cfg.clone()).unwrap();
    let lat = rand_latents(&cfg, 2, 3, 3, 1);
    let mut seen: Vec<(usize, usize)> = Vec::new();
    {
        let mut cb = |d: usize, t: usize| seen.push((d, t));
        vae.decode(&lat, Tiling { core_h: 2, core_w: 2, halo: cfg.receptive_halo() }, &mut cb, &AtomicBool::new(false)).unwrap();
    }
    let total = seen[0].1;
    assert_eq!(total, 2 + 4 * 2, "2 mid frames + 4 tiles x 2 latent frames");
    assert!(seen.windows(2).all(|p| p[1].0 == p[0].0 + 1 && p[1].1 == total));
    assert_eq!(seen.last().unwrap().0, total);
    let e = vae.decode(&lat, Tiling::whole(), &mut no_progress(), &AtomicBool::new(true)).err().unwrap();
    assert_eq!(e, CANCELLED);
    let e2 = vae.encode(&Frames { n: 1, h: 32, w: 32, rgb: vec![0; 32 * 32 * 3] }, &mut no_progress(), &AtomicBool::new(true)).err().unwrap();
    assert_eq!(e2, CANCELLED);
}

#[test]
fn tile_planning() {
    let cfg = WanVaeCfg::wan22();
    let per = cfg.peak_bytes_per_latent_px();
    // arithmetic estimate: between 0.3 and 3 MB per latent pixel (stage 1: 4 frames x 1024 ch x 16 px x 4 B x 4 tensors = 1 MB)
    assert!(per > 300_000 && per < 3_000_000, "{per}");
    // 1280x704 -> 80 x 44 latent pixels
    let big = plan_tiling(&cfg, 44, 80, usize::MAX / 2);
    assert!(big.core_h > 1_000_000, "a huge budget means one tile");
    let t = plan_tiling(&cfg, 44, 80, 2 << 30);
    assert_eq!(t.halo, 13);
    assert!(t.core_h >= 8 && t.core_h < 44, "{:?}", t);
    let padded = (t.core_h + 26).min(44) * (t.core_w + 26).min(80);
    assert!(padded * per <= 2 << 30);
    let tiny = plan_tiling(&cfg, 44, 80, 1);
    assert_eq!(tiny.core_h, 1);
    // the grid covers every pixel exactly once
    let g = tile_grid(44, 80, 18, 18);
    let mut seen = vec![0u8; 44 * 80];
    for (y0, y1, x0, x1) in g {
        for y in y0..y1 {
            for x in x0..x1 {
                seen[y * 80 + x] += 1;
            }
        }
    }
    assert!(seen.iter().all(|v| *v == 1));
}
