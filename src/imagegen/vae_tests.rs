//! VAE decoder tests: a small synthetic configuration against a naive f64 implementation of the same graph.
//! Planted bugs (`BURITI_PLANT_IG1`): 7 resnet skip missing, 8 scaling factor missing, 9 GroupNorm with one group.

use super::*;
use crate::imagegen::ops::tests::rnd;

const GROUPS: usize = 4;

struct Syn {
    names: Vec<(String, Vec<usize>, Vec<f32>)>,
}

impl Syn {
    fn add(&mut self, name: &str, shape: &[usize], scale: f32, off: f32, seed: &mut u64) {
        *seed += 1;
        let d: Vec<f32> = rnd(*seed, shape.iter().product()).iter().map(|v| off + v * scale).collect();
        self.names.push((name.to_string(), shape.to_vec(), d));
    }
    fn conv(&mut self, base: &str, cin: usize, cout: usize, k: usize, seed: &mut u64) {
        let s = 1.7 / ((cin * k * k) as f32).sqrt();
        self.add(&format!("{base}.weight"), &[cout, cin, k, k], s, 0.0, seed);
        self.add(&format!("{base}.bias"), &[cout], 0.1, 0.0, seed);
    }
    fn norm(&mut self, base: &str, c: usize, seed: &mut u64) {
        self.add(&format!("{base}.weight"), &[c], 0.2, 1.0, seed);
        self.add(&format!("{base}.bias"), &[c], 0.2, 0.0, seed);
    }
    fn resnet(&mut self, base: &str, cin: usize, cout: usize, seed: &mut u64) {
        self.norm(&format!("{base}.norm1"), cin, seed);
        self.conv(&format!("{base}.conv1"), cin, cout, 3, seed);
        self.norm(&format!("{base}.norm2"), cout, seed);
        self.conv(&format!("{base}.conv2"), cout, cout, 3, seed);
        if cin != cout {
            self.conv(&format!("{base}.conv_shortcut"), cin, cout, 1, seed);
        }
    }
    fn weights(&self, kind: u8) -> Weights {
        Weights::from_tensors(
            self.names
                .iter()
                .map(|(n, s, d)| {
                    let w = match kind {
                        0 => WTensor::from_f32(s, d),
                        1 => WTensor::from_f16(s, d),
                        _ => WTensor::from_bf16(s, d),
                    };
                    (n.clone(), w)
                })
                .collect(),
        )
    }
}

/// Diffusers-named synthetic decoder: latent 4 -> 16 channels, 3 up blocks [16,16,8], 2 resnets each, two upsamples.
fn synthetic() -> Syn {
    let mut s = Syn { names: vec![] };
    let mut seed = 100u64;
    s.conv("post_quant_conv", 4, 4, 1, &mut seed);
    s.conv("decoder.conv_in", 4, 16, 3, &mut seed);
    s.resnet("decoder.mid_block.resnets.0", 16, 16, &mut seed);
    s.norm("decoder.mid_block.attentions.0.group_norm", 16, &mut seed);
    for n in ["to_q", "to_k", "to_v", "to_out.0"] {
        s.add(&format!("decoder.mid_block.attentions.0.{n}.weight"), &[16, 16], 0.5, 0.0, &mut seed);
        s.add(&format!("decoder.mid_block.attentions.0.{n}.bias"), &[16], 0.1, 0.0, &mut seed);
    }
    s.resnet("decoder.mid_block.resnets.1", 16, 16, &mut seed);
    let chans = [(16, 16), (16, 16), (16, 8)];
    for (i, (cin, cout)) in chans.iter().enumerate() {
        s.resnet(&format!("decoder.up_blocks.{i}.resnets.0"), *cin, *cout, &mut seed);
        s.resnet(&format!("decoder.up_blocks.{i}.resnets.1"), *cout, *cout, &mut seed);
        if i < 2 {
            s.conv(&format!("decoder.up_blocks.{i}.upsamplers.0.conv"), *cout, *cout, 3, &mut seed);
        }
    }
    s.norm("decoder.conv_norm_out", 8, &mut seed);
    s.conv("decoder.conv_out", 8, 3, 3, &mut seed);
    s
}

/// The same tensors under the original CompVis names (and a `first_stage_model.` prefix).
fn compvis(s: &Syn) -> Syn {
    let map = |n: &str| -> String {
        let mut n = n.to_string();
        for (a, b) in [
            ("decoder.mid_block.resnets.0", "decoder.mid.block_1"),
            ("decoder.mid_block.resnets.1", "decoder.mid.block_2"),
            ("decoder.mid_block.attentions.0.group_norm", "decoder.mid.attn_1.norm"),
            ("decoder.mid_block.attentions.0.to_q", "decoder.mid.attn_1.q"),
            ("decoder.mid_block.attentions.0.to_k", "decoder.mid.attn_1.k"),
            ("decoder.mid_block.attentions.0.to_v", "decoder.mid.attn_1.v"),
            ("decoder.mid_block.attentions.0.to_out.0", "decoder.mid.attn_1.proj_out"),
            ("decoder.conv_norm_out", "decoder.norm_out"),
            ("conv_shortcut", "nin_shortcut"),
        ] {
            n = n.replace(a, b);
        }
        for i in 0..3 {
            n = n.replace(&format!("decoder.up_blocks.{i}.resnets."), &format!("decoder.up.{}.block.", 2 - i));
            n = n.replace(&format!("decoder.up_blocks.{i}.upsamplers.0.conv"), &format!("decoder.up.{}.upsample.conv", 2 - i));
        }
        format!("first_stage_model.{n}")
    };
    Syn {
        names: s
            .names
            .iter()
            .map(|(n, sh, d)| {
                let mut sh = sh.clone();
                if n.contains("attentions.0.to_") && n.ends_with(".weight") {
                    sh = vec![sh[0], sh[1], 1, 1]; // CompVis stores the attention projections as 1x1 convolutions
                }
                (map(n), sh, d.clone())
            })
            .collect(),
    }
}

// ---- f64 reference ---------------------------------------------------------------------------------------------

#[derive(Clone)]
struct F {
    c: usize,
    h: usize,
    w: usize,
    d: Vec<f64>,
}

fn get(s: &Syn, n: &str) -> Vec<f64> {
    // the reference sees the weights exactly as stored (f32 here; for f16/bf16 the caller rounds the Syn first)
    s.names.iter().find(|x| x.0 == n).unwrap_or_else(|| panic!("no {n}")).2.iter().map(|v| *v as f64).collect()
}

fn r_conv(x: &F, s: &Syn, base: &str, cout: usize, k: usize, pad: usize) -> F {
    let w = get(s, &format!("{base}.weight"));
    let b = get(s, &format!("{base}.bias"));
    let mut o = F { c: cout, h: x.h + 2 * pad + 1 - k, w: x.w + 2 * pad + 1 - k, d: vec![0.0; 0] };
    o.d = vec![0.0; cout * o.h * o.w];
    for co in 0..cout {
        for oy in 0..o.h {
            for ox in 0..o.w {
                let mut a = b[co];
                for ci in 0..x.c {
                    for ky in 0..k {
                        for kx in 0..k {
                            let (iy, ix) = (oy as isize + ky as isize - pad as isize, ox as isize + kx as isize - pad as isize);
                            if iy < 0 || ix < 0 || iy >= x.h as isize || ix >= x.w as isize {
                                continue;
                            }
                            a += x.d[(ci * x.h + iy as usize) * x.w + ix as usize] * w[((co * x.c + ci) * k + ky) * k + kx];
                        }
                    }
                }
                o.d[(co * o.h + oy) * o.w + ox] = a;
            }
        }
    }
    o
}

fn r_gn(x: &F, s: &Syn, base: &str, silu: bool) -> F {
    let g = get(s, &format!("{base}.weight"));
    let b = get(s, &format!("{base}.bias"));
    let cg = x.c / GROUPS;
    let mut o = x.clone();
    for gi in 0..GROUPS {
        let sl = &x.d[gi * cg * x.h * x.w..(gi + 1) * cg * x.h * x.w];
        let mean = sl.iter().sum::<f64>() / sl.len() as f64;
        let var = sl.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / sl.len() as f64;
        for cc in 0..cg {
            let ch = gi * cg + cc;
            for p in 0..x.h * x.w {
                let i = ch * x.h * x.w + p;
                let y = (x.d[i] - mean) / (var + 1e-6).sqrt() * g[ch] + b[ch];
                o.d[i] = if silu { y / (1.0 + (-y).exp()) } else { y };
            }
        }
    }
    o
}

fn r_resnet(x: &F, s: &Syn, base: &str, cout: usize) -> F {
    let h = r_conv(&r_gn(x, s, &format!("{base}.norm1"), true), s, &format!("{base}.conv1"), cout, 3, 1);
    let mut h = r_conv(&r_gn(&h, s, &format!("{base}.norm2"), true), s, &format!("{base}.conv2"), cout, 3, 1);
    let sk = if x.c != cout { r_conv(x, s, &format!("{base}.conv_shortcut"), cout, 1, 0) } else { x.clone() };
    h.d.iter_mut().zip(&sk.d).for_each(|(a, b)| *a += b);
    h
}

fn r_attn(x: &F, s: &Syn) -> F {
    let base = "decoder.mid_block.attentions.0";
    let n = r_gn(x, s, &format!("{base}.group_norm"), false);
    let t = x.h * x.w;
    let c = x.c;
    let proj = |name: &str, src: &dyn Fn(usize, usize) -> f64| -> Vec<f64> {
        let w = get(s, &format!("{base}.{name}.weight"));
        let b = get(s, &format!("{base}.{name}.bias"));
        let mut o = vec![0.0; t * c];
        for p in 0..t {
            for co in 0..c {
                o[p * c + co] = b[co] + (0..c).map(|ci| src(p, ci) * w[co * c + ci]).sum::<f64>();
            }
        }
        o
    };
    let tok = |p: usize, ci: usize| n.d[ci * t + p];
    let (q, k, v) = (proj("to_q", &tok), proj("to_k", &tok), proj("to_v", &tok));
    let mut att = vec![0.0; t * c];
    for i in 0..t {
        let sc: Vec<f64> = (0..t).map(|j| (0..c).map(|d| q[i * c + d] * k[j * c + d]).sum::<f64>() / (c as f64).sqrt()).collect();
        let m = sc.iter().cloned().fold(f64::MIN, f64::max);
        let e: Vec<f64> = sc.iter().map(|v| (v - m).exp()).collect();
        let z: f64 = e.iter().sum();
        for d in 0..c {
            att[i * c + d] = (0..t).map(|j| e[j] / z * v[j * c + d]).sum();
        }
    }
    let o = proj("to_out.0", &|p, ci| att[p * c + ci]);
    let mut y = x.clone();
    for p in 0..t {
        for ci in 0..c {
            y.d[ci * t + p] += o[p * c + ci];
        }
    }
    y
}

fn r_up(x: &F) -> F {
    let mut o = F { c: x.c, h: 2 * x.h, w: 2 * x.w, d: vec![0.0; x.c * 4 * x.h * x.w] };
    for c in 0..x.c {
        for y in 0..o.h {
            for xx in 0..o.w {
                o.d[(c * o.h + y) * o.w + xx] = x.d[(c * x.h + y / 2) * x.w + xx / 2];
            }
        }
    }
    o
}

fn r_decode(s: &Syn, lat: &Tensor) -> Vec<f64> {
    let mut x = F { c: 4, h: lat.shape[2], w: lat.shape[3], d: lat.data.iter().map(|v| *v as f64 / SCALING_FACTOR as f64).collect() };
    x = r_conv(&x, s, "post_quant_conv", 4, 1, 0);
    x = r_conv(&x, s, "decoder.conv_in", 16, 3, 1);
    x = r_resnet(&x, s, "decoder.mid_block.resnets.0", 16);
    x = r_attn(&x, s);
    x = r_resnet(&x, s, "decoder.mid_block.resnets.1", 16);
    let chans = [(16, 16), (16, 16), (16, 8)];
    for (i, (_, cout)) in chans.iter().enumerate() {
        x = r_resnet(&x, s, &format!("decoder.up_blocks.{i}.resnets.0"), *cout);
        x = r_resnet(&x, s, &format!("decoder.up_blocks.{i}.resnets.1"), *cout);
        if i < 2 {
            x = r_conv(&r_up(&x), s, &format!("decoder.up_blocks.{i}.upsamplers.0.conv"), *cout, 3, 1);
        }
    }
    x = r_gn(&x, s, "decoder.conv_norm_out", true);
    x = r_conv(&x, s, "decoder.conv_out", 3, 3, 1);
    x.d
}

fn latent(h: usize, w: usize, seed: u64) -> Tensor {
    Tensor::new(vec![1, 4, h, w], rnd(seed, 4 * h * w).iter().map(|v| v * 0.18215 * 2.0).collect()).unwrap()
}

fn cfg() -> VaeConfig {
    VaeConfig { groups: GROUPS, ..Default::default() }
}

fn no_cancel() -> AtomicBool {
    AtomicBool::new(false)
}

fn max_err(got: &[f32], want: &[f64]) -> f64 {
    got.iter().zip(want).map(|(g, w)| (*g as f64 - w).abs() / (1.0 + w.abs())).fold(0.0, f64::max)
}

#[test]
fn synthetic_decoder_matches_f64_reference() {
    let s = synthetic();
    let w = s.weights(0);
    let vae = Vae::load_config(&w, cfg()).unwrap();
    for (h, wd) in [(4, 5), (3, 3), (6, 2)] {
        let lat = latent(h, wd, 5 + h as u64);
        let want = r_decode(&s, &lat);
        let got = vae.decode_tensor(&lat, &|_| {}, &no_cancel()).unwrap();
        assert_eq!(got.shape, vec![1, 3, h * 4, wd * 4]);
        let e = max_err(&got.data, &want);
        assert!(e < 2e-4, "latent {h}x{wd}: relative error {e:.3e}");
        // the 8-bit image follows from the same values
        let img = vae.decode(&lat, &|_| {}, &no_cancel()).unwrap();
        assert_eq!((img.width, img.height, img.rgb.len()), (wd * 4, h * 4, wd * 4 * h * 4 * 3));
        for p in [0, img.width * img.height / 2, img.width * img.height - 1] {
            for ch in 0..3 {
                let v = (want[ch * img.width * img.height + p] * 0.5 + 0.5).clamp(0.0, 1.0) * 255.0;
                assert!((img.rgb[p * 3 + ch] as f64 - v).abs() <= 1.01, "pixel {p} channel {ch}");
            }
        }
    }
}

/// Same weights stored as f16 and bf16: the f64 reference runs on the rounded weights.
#[test]
fn synthetic_decoder_half_precision_weights() {
    let s = synthetic();
    for kind in [1u8, 2] {
        let w = s.weights(kind);
        let rounded = Syn { names: s.names.iter().map(|(n, sh, _)| (n.clone(), sh.clone(), w.get(n).unwrap().to_f32())).collect() };
        let vae = Vae::load_config(&w, cfg()).unwrap();
        let lat = latent(4, 4, 9);
        let want = r_decode(&rounded, &lat);
        let got = vae.decode_tensor(&lat, &|_| {}, &no_cancel()).unwrap();
        let e = max_err(&got.data, &want);
        assert!(e < 3e-4, "kind {kind}: relative error {e:.3e}");
    }
}

#[test]
fn compvis_names_give_the_same_image() {
    let s = synthetic();
    let c = compvis(&s);
    let (w1, w2) = (s.weights(0), c.weights(0));
    let (v1, v2) = (Vae::load_config(&w1, cfg()).unwrap(), Vae::load_config(&w2, cfg()).unwrap());
    let lat = latent(4, 4, 3);
    let a = v1.decode_tensor(&lat, &|_| {}, &no_cancel()).unwrap();
    let b = v2.decode_tensor(&lat, &|_| {}, &no_cancel()).unwrap();
    assert_eq!(a.data, b.data);
}

#[test]
fn cancel_progress_and_errors() {
    let s = synthetic();
    let w = s.weights(0);
    let vae = Vae::load_config(&w, cfg()).unwrap();
    let lat = latent(4, 4, 1);
    let seen = std::cell::RefCell::new(Vec::new());
    vae.decode(&lat, &|p| seen.borrow_mut().push(p), &no_cancel()).unwrap();
    let seen = seen.into_inner();
    assert!(seen.windows(2).all(|w| w[0] <= w[1]) && (seen.last().copied().unwrap() - 1.0).abs() < 1e-6, "progress {seen:?}");
    let c = AtomicBool::new(true);
    assert!(vae.decode(&lat, &|_| {}, &c).err().unwrap().contains("cancelled"));
    assert!(vae.decode(&Tensor::zeros(&[2, 4, 4, 4]), &|_| {}, &no_cancel()).is_err());
    assert!(vae.decode(&Tensor::zeros(&[1, 5, 4, 4]), &|_| {}, &no_cancel()).is_err(), "wrong channel count");
    // a file without the decoder, and a file missing one tensor
    let empty = Weights::from_tensors(vec![]);
    assert!(Vae::load(&empty).err().unwrap().contains("decoder"));
    let mut short = synthetic();
    short.names.retain(|n| n.0 != "decoder.conv_out.weight");
    let w = short.weights(0);
    assert!(Vae::load_config(&w, cfg()).err().unwrap().contains("conv_out"));
}

#[test]
fn tiled_decode_is_close_to_the_full_decode() {
    let s = synthetic();
    let w = s.weights(0);
    let vae = Vae::load_config(&w, cfg()).unwrap();
    let lat = latent(12, 14, 4);
    let full = vae.decode(&lat, &|_| {}, &no_cancel()).unwrap();
    let tiled = vae.decode_tiled(&lat, 8, 4, &|_| {}, &no_cancel()).unwrap();
    assert_eq!((tiled.width, tiled.height), (full.width, full.height));
    // the tiles see less context (GroupNorm statistics, attention), so they differ; the difference must be clearly smaller
    // than the difference between two unrelated images decoded by the same network
    let other = vae.decode(&latent(12, 14, 77), &|_| {}, &no_cancel()).unwrap();
    let mad = |a: &RgbImage, b: &RgbImage| a.rgb.iter().zip(&b.rgb).map(|(x, y)| (*x as f64 - *y as f64).abs()).sum::<f64>() / a.rgb.len() as f64;
    let (d_tiled, d_other) = (mad(&full, &tiled), mad(&full, &other));
    assert!(d_tiled < 0.6 * d_other, "tiled differs by {d_tiled:.2}, an unrelated image by {d_other:.2}");
    let same = vae.decode_tiled(&lat, 32, 4, &|_| {}, &no_cancel()).unwrap();
    assert_eq!(same.rgb, full.rgb);
    assert!(vae.decode_tiled(&lat, 4, 4, &|_| {}, &no_cancel()).is_err());
}

// ---- real weights (ignored: needs the model file; run from the built executable) -------------------------------------

/// Peak resident memory of this process, sampled every 20 ms while `f` runs (bytes).
fn with_peak<T>(f: impl FnOnce() -> T) -> (T, u64) {
    use std::sync::Arc;
    use sysinfo::{Pid, ProcessesToUpdate, System};
    let stop = Arc::new(AtomicBool::new(false));
    let s2 = stop.clone();
    let h = std::thread::spawn(move || {
        let pid = Pid::from_u32(std::process::id());
        let mut sys = System::new();
        let mut peak = 0u64;
        while !s2.load(Ordering::Relaxed) {
            sys.refresh_processes(ProcessesToUpdate::Some(&[pid]), true);
            if let Some(p) = sys.process(pid) {
                peak = peak.max(p.memory());
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        peak
    });
    let r = f();
    stop.store(true, Ordering::Relaxed);
    (r, h.join().unwrap_or(0))
}

/// `BURITI_TEST_VAE=<vae .safetensors> [BURITI_TEST_OUT=<dir>] cargo test real_vae_decode -- --ignored --nocapture`
/// (or the same variables on the built test executable). Decodes a fixed pseudo-random latent at 256 and 512 pixels.
#[test]
#[ignore]
fn real_vae_decode() {
    let Ok(path) = std::env::var("BURITI_TEST_VAE") else {
        println!("BURITI_TEST_VAE not set; nothing to do");
        return;
    };
    let out = std::path::PathBuf::from(std::env::var("BURITI_TEST_OUT").unwrap_or_else(|_| ".".into()));
    let w = Weights::open(std::path::Path::new(&path)).unwrap();
    let vae = Vae::load(&w).unwrap();
    for lat_px in [32usize, 64] {
        let lat = Tensor::new(vec![1, 4, lat_px, lat_px], rnd(1234, 4 * lat_px * lat_px).iter().map(|v| v * 1.7).collect()).unwrap();
        crate::imagegen::ops::diag_reset();
        let t0 = std::time::Instant::now();
        let (img, peak) = with_peak(|| vae.decode(&lat, &|_| {}, &no_cancel()).unwrap());
        let secs = t0.elapsed().as_secs_f64();
        println!("VAE decode {}x{}: {:.1} s, peak resident {:.0} MB (process, includes the {:.0} MB mapped weights)", img.width, img.height, secs, peak as f64 / 1048576.0, std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0) as f64 / 1048576.0);
        println!("{}", crate::imagegen::ops::diag_report());
        let mean = img.rgb.iter().map(|v| *v as f64).sum::<f64>() / img.rgb.len() as f64;
        println!("mean pixel value {mean:.1} (0..255)");
        let p = out.join(format!("vae_{}.png", img.width));
        img.write_png(&p).unwrap();
        println!("wrote {}", p.display());
    }
}

/// `BURITI_TEST_VAE=... cargo test real_vae_decode_tiled -- --ignored --nocapture`: 512 px in latent tiles of 32 (overlap 8).
#[test]
#[ignore]
fn real_vae_decode_tiled() {
    let Ok(path) = std::env::var("BURITI_TEST_VAE") else { return };
    let out = std::path::PathBuf::from(std::env::var("BURITI_TEST_OUT").unwrap_or_else(|_| ".".into()));
    let w = Weights::open(std::path::Path::new(&path)).unwrap();
    let vae = Vae::load(&w).unwrap();
    let lat = Tensor::new(vec![1, 4, 64, 64], rnd(1234, 4 * 64 * 64).iter().map(|v| v * 1.7).collect()).unwrap();
    let t0 = std::time::Instant::now();
    let (img, peak) = with_peak(|| vae.decode_tiled(&lat, 32, 8, &|_| {}, &no_cancel()).unwrap());
    println!("tiled VAE decode {}x{}: {:.1} s, peak resident {:.0} MB", img.width, img.height, t0.elapsed().as_secs_f64(), peak as f64 / 1048576.0);
    img.write_png(&out.join("vae_512_tiled.png")).unwrap();
}

/// Throughput of the convolution and the matrix product (one conv of the VAE at 128 channels, 256 x 256).
#[test]
#[ignore]
fn bench_ops() {
    let x = Tensor::new(vec![1, 128, 256, 256], rnd(1, 128 * 256 * 256)).unwrap();
    let w = WTensor::from_f16(&[128, 128, 3, 3], &rnd(2, 128 * 128 * 9));
    for _ in 0..3 {
        let t0 = std::time::Instant::now();
        let y = ops::conv2d(&x, &w, None, 1, 1).unwrap();
        let s = t0.elapsed().as_secs_f64();
        let macs = 128.0 * 128.0 * 9.0 * 256.0 * 256.0;
        println!("conv 128->128 3x3 at 256x256: {:.2} s, {:.1} GMAC/s (sum {})", s, macs / s / 1e9, y.data[1000]);
    }
    let q = Tensor::new(vec![1, 4096, 512], rnd(3, 4096 * 512)).unwrap();
    let t0 = std::time::Instant::now();
    let _ = ops::attention(&q, &q, &q, 1, false).unwrap();
    let s = t0.elapsed().as_secs_f64();
    println!("attention 4096 tokens, 1 head of 512: {:.2} s, {:.1} GMAC/s", s, 2.0 * 4096.0 * 4096.0 * 512.0 / s / 1e9);
}
