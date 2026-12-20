//! Synthetic tests: a tiny DiT in an in-memory GGUF against a plain f64 implementation written from the reference code
//! (`diffusers/models/transformers/transformer_z_image.py`), plus the pipeline arithmetic.

use std::collections::HashMap;
use std::sync::atomic::AtomicBool;

use crate::native::gguf::{Dtype, Gguf, GgufBuilder};

use super::dit::{self, Dit, DitConfig};
use super::*;

const AXES: [usize; 3] = [4, 6, 6];
const HEAD: usize = 16;
const DIM: usize = 32;
const HID: usize = 20;
const COND: usize = 8;
const FREQ: usize = 8;
const MID: usize = 12;
const CAP: usize = 10;
const CH: usize = 4;
const PATCH: usize = 16;

type Values = HashMap<String, (usize, Vec<f64>)>;

/// Deterministic small values, and the f64 copy the reference reads.
struct Store {
    b: GgufBuilder,
    v: Values,
    state: u64,
}

impl Store {
    fn add(&mut self, name: &str, rows: usize, cols: usize, base: f32, spread: f32) {
        let mut data = Vec::with_capacity(rows * cols);
        for _ in 0..rows * cols {
            self.state = self.state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            data.push(base + spread * (((self.state >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0));
        }
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        let dims: Vec<usize> = if rows == 1 { vec![cols] } else { vec![cols, rows] };
        self.b.add_tensor(name, &dims, Dtype::F32, &bytes).unwrap();
        self.v.insert(name.to_string(), (cols, data.iter().map(|&x| x as f64).collect()));
    }

    fn lin(&mut self, base: &str, rows: usize, cols: usize, bias: bool) {
        self.add(&format!("{base}.weight"), rows, cols, 0.0, 0.3);
        if bias {
            self.add(&format!("{base}.bias"), 1, rows, 0.0, 0.3);
        }
    }

    fn block(&mut self, p: &str, modulated: bool) {
        for n in ["attention_norm1", "attention_norm2", "ffn_norm1", "ffn_norm2"] {
            self.add(&format!("{p}.{n}.weight"), 1, DIM, 1.0, 0.4);
        }
        self.add(&format!("{p}.attention.q_norm.weight"), 1, HEAD, 1.0, 0.4);
        self.add(&format!("{p}.attention.k_norm.weight"), 1, HEAD, 1.0, 0.4);
        self.lin(&format!("{p}.attention.qkv"), 3 * DIM, DIM, false);
        self.lin(&format!("{p}.attention.out"), DIM, DIM, false);
        self.lin(&format!("{p}.feed_forward.w1"), HID, DIM, false);
        self.lin(&format!("{p}.feed_forward.w2"), DIM, HID, false);
        self.lin(&format!("{p}.feed_forward.w3"), HID, DIM, false);
        if modulated {
            self.lin(&format!("{p}.adaLN_modulation.0"), 4 * DIM, COND, true);
        }
    }
}

fn model() -> (Gguf, Values) {
    let mut s = Store { b: GgufBuilder::with_capacity(0), v: HashMap::new(), state: 7 };
    s.lin("x_embedder", DIM, PATCH, true);
    s.add("cap_embedder.0.weight", 1, CAP, 1.0, 0.4);
    s.lin("cap_embedder.1", DIM, CAP, true);
    s.lin("t_embedder.mlp.0", MID, FREQ, true);
    s.lin("t_embedder.mlp.2", COND, MID, true);
    s.add("x_pad_token", 1, DIM, 0.0, 1.0);
    s.add("cap_pad_token", 1, DIM, 0.0, 1.0);
    s.block("noise_refiner.0", true);
    s.block("context_refiner.0", false);
    s.block("layers.0", true);
    s.block("layers.1", true);
    s.lin("final_layer.adaLN_modulation.1", DIM, COND, true);
    s.lin("final_layer.linear", PATCH, DIM, true);
    (s.b.finish(), s.v)
}

// ------------------------------------------------------------------------------------------------ f64 reference

struct Ref {
    v: Values,
}

type Rows = Vec<Vec<f64>>;

impl Ref {
    fn vec(&self, n: &str) -> &[f64] {
        &self.v[n].1
    }
    fn lin(&self, base: &str, x: &[f64]) -> Vec<f64> {
        let (cols, w) = &self.v[&format!("{base}.weight")];
        let b = self.v.get(&format!("{base}.bias"));
        w.chunks(*cols).enumerate().map(|(r, row)| row.iter().zip(x).map(|(a, b)| a * b).sum::<f64>() + b.map_or(0.0, |b| b.1[r])).collect()
    }
    fn rms(x: &[f64], w: &[f64]) -> Vec<f64> {
        let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
        x.iter().zip(w).map(|(v, w)| v / (ms + 1e-5).sqrt() * w).collect()
    }
    fn silu(v: f64) -> f64 {
        v / (1.0 + (-v).exp())
    }
    fn rot(v: &mut [f64], p: [usize; 3]) {
        let mut j = 0;
        for (a, d) in AXES.iter().enumerate() {
            for k in 0..d / 2 {
                let angle = p[a] as f64 / 256f64.powf(2.0 * k as f64 / *d as f64);
                let (x, y) = (v[2 * j], v[2 * j + 1]);
                v[2 * j] = x * angle.cos() - y * angle.sin();
                v[2 * j + 1] = x * angle.sin() + y * angle.cos();
                j += 1;
            }
        }
    }
    fn block(&self, p: &str, x: &mut Rows, pos: &[[usize; 3]], cond: Option<&[f64]>) {
        let n = x.len();
        let m = cond.map(|c| self.lin(&format!("{p}.adaLN_modulation.0"), c));
        let scale = |i: usize, j: usize| m.as_ref().map_or(1.0, |m| 1.0 + m[i * DIM + j]);
        let gate = |i: usize, j: usize| m.as_ref().map_or(1.0, |m| m[i * DIM + j].tanh());
        let heads = DIM / HEAD;
        let (mut q, mut k, mut v): (Rows, Rows, Rows) = (Vec::new(), Vec::new(), Vec::new());
        for t in 0..n {
            let h: Vec<f64> = Ref::rms(&x[t], self.vec(&format!("{p}.attention_norm1.weight"))).iter().enumerate().map(|(j, a)| a * scale(0, j)).collect();
            let all = self.lin(&format!("{p}.attention.qkv"), &h);
            let head = |part: &[f64], norm: &str| -> Vec<f64> {
                let mut out = Vec::new();
                for c in part.chunks(HEAD) {
                    let mut c = Ref::rms(c, self.vec(&format!("{p}.attention.{norm}.weight")));
                    Ref::rot(&mut c, pos[t]);
                    out.extend(c);
                }
                out
            };
            q.push(head(&all[..DIM], "q_norm"));
            k.push(head(&all[DIM..2 * DIM], "k_norm"));
            v.push(all[2 * DIM..].to_vec());
        }
        for t in 0..n {
            let mut o = vec![0.0; DIM];
            for h in 0..heads {
                let r = h * HEAD..(h + 1) * HEAD;
                let score: Vec<f64> = (0..n).map(|u| q[t][r.clone()].iter().zip(&k[u][r.clone()]).map(|(a, b)| a * b).sum::<f64>() / (HEAD as f64).sqrt()).collect();
                let top = score.iter().copied().fold(f64::MIN, f64::max);
                let e: Vec<f64> = score.iter().map(|s| (s - top).exp()).collect();
                let z: f64 = e.iter().sum();
                for u in 0..n {
                    for j in r.clone() {
                        o[j] += e[u] / z * v[u][j];
                    }
                }
            }
            let o = Ref::rms(&self.lin(&format!("{p}.attention.out"), &o), self.vec(&format!("{p}.attention_norm2.weight")));
            for j in 0..DIM {
                x[t][j] += gate(1, j) * o[j];
            }
            let h: Vec<f64> = Ref::rms(&x[t], self.vec(&format!("{p}.ffn_norm1.weight"))).iter().enumerate().map(|(j, a)| a * scale(2, j)).collect();
            let a = self.lin(&format!("{p}.feed_forward.w1"), &h);
            let c = self.lin(&format!("{p}.feed_forward.w3"), &h);
            let g: Vec<f64> = a.iter().zip(&c).map(|(a, c)| Ref::silu(*a) * c).collect();
            let f = Ref::rms(&self.lin(&format!("{p}.feed_forward.w2"), &g), self.vec(&format!("{p}.ffn_norm2.weight")));
            for j in 0..DIM {
                x[t][j] += gate(3, j) * f[j];
            }
        }
    }

    fn forward(&self, latent: &[f32], h: usize, w: usize, cap: &[f32], t: f64) -> Vec<f64> {
        let (th, tw) = (h / 2, w / 2);
        let n_cap = cap.len() / CAP;
        let cap_total = (n_cap + 31) / 32 * 32;
        let mut c: Rows = (0..n_cap)
            .map(|i| {
                let row: Vec<f64> = cap[i * CAP..(i + 1) * CAP].iter().map(|&v| v as f64).collect();
                self.lin("cap_embedder.1", &Ref::rms(&row, self.vec("cap_embedder.0.weight")))
            })
            .collect();
        c.resize(cap_total, self.vec("cap_pad_token").to_vec());
        let cpos: Vec<[usize; 3]> = (0..cap_total).map(|i| [i + 1, 0, 0]).collect();
        let mut x: Rows = Vec::new();
        let mut xpos: Vec<[usize; 3]> = Vec::new();
        for ty in 0..th {
            for tx in 0..tw {
                let mut patch = Vec::new();
                for ph in 0..2 {
                    for pw in 0..2 {
                        for ci in 0..CH {
                            patch.push(latent[(ci * h + ty * 2 + ph) * w + tx * 2 + pw] as f64);
                        }
                    }
                }
                x.push(self.lin("x_embedder", &patch));
                xpos.push([cap_total + 1, ty, tx]);
            }
        }
        let img_total = (x.len() + 31) / 32 * 32;
        x.resize(img_total, self.vec("x_pad_token").to_vec());
        xpos.resize(img_total, [0, 0, 0]);
        let mut emb = vec![0.0; FREQ];
        for i in 0..FREQ / 2 {
            let f = 10000f64.powf(-(i as f64) / (FREQ / 2) as f64);
            emb[i] = (t * 1000.0 * f).cos();
            emb[FREQ / 2 + i] = (t * 1000.0 * f).sin();
        }
        let e: Vec<f64> = self.lin("t_embedder.mlp.0", &emb).iter().map(|&v| Ref::silu(v)).collect();
        let cond = self.lin("t_embedder.mlp.2", &e);
        self.block("noise_refiner.0", &mut x, &xpos, Some(&cond));
        self.block("context_refiner.0", &mut c, &cpos, None);
        x.extend(c);
        xpos.extend(cpos);
        self.block("layers.0", &mut x, &xpos, Some(&cond));
        self.block("layers.1", &mut x, &xpos, Some(&cond));
        let sc: Vec<f64> = cond.iter().map(|&v| Ref::silu(v)).collect();
        let sc = self.lin("final_layer.adaLN_modulation.1", &sc);
        let mut out = vec![0.0; CH * h * w];
        for i in 0..th * tw {
            let mean = x[i].iter().sum::<f64>() / DIM as f64;
            let var = x[i].iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / DIM as f64;
            let y: Vec<f64> = x[i].iter().zip(&sc).map(|(v, s)| (v - mean) / (var + 1e-6).sqrt() * (1.0 + s)).collect();
            let p = self.lin("final_layer.linear", &y);
            for ph in 0..2 {
                for pw in 0..2 {
                    for ci in 0..CH {
                        out[(ci * h + (i / tw) * 2 + ph) * w + (i % tw) * 2 + pw] = p[(ph * 2 + pw) * CH + ci];
                    }
                }
            }
        }
        out
    }
}

#[test]
fn the_dit_matches_the_f64_reference() {
    let (g, v) = model();
    let m = Dit::load(&g, DitConfig { axes: AXES, theta: 256.0 }).unwrap();
    assert_eq!((m.channels(), m.cap_dim()), (CH, CAP));
    let r = Ref { v };
    let (h, w) = (4usize, 6usize);
    let latent: Vec<f32> = (0..CH * h * w).map(|i| ((i * 37 % 19) as f32 - 9.0) / 7.0).collect();
    let cap: Vec<f32> = (0..3 * CAP).map(|i| ((i * 13 % 11) as f32 - 5.0) / 4.0).collect();
    let none = AtomicBool::new(false);
    for t in [0.0f32, 0.3] {
        let got = m.forward(&latent, h, w, &cap, t, &none).unwrap();
        let want = r.forward(&latent, h, w, &cap, t as f64);
        let scale = want.iter().fold(0.0f64, |a, v| a.max(v.abs()));
        assert!(scale > 1e-2, "the reference output is trivial: {scale}");
        assert_eq!(got.len(), want.len());
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((*a as f64 - b).abs() < 2e-3 * scale, "t={t} value {i}: {a} against {b} (scale {scale})");
        }
    }
    assert_eq!(m.forward(&latent, h, w, &cap, 0.5, &AtomicBool::new(true)).err().unwrap(), "cancelled");
    assert!(m.forward(&latent, h, w, &cap[..CAP - 1], 0.5, &none).is_err());
    assert!(m.forward(&latent[..8], h, w, &cap, 0.5, &none).is_err());
}

#[test]
fn a_file_that_is_not_a_z_image_dit_is_an_error() {
    let mut b = GgufBuilder::with_capacity(0);
    b.add_tensor("x", &[4], Dtype::F32, &[0u8; 16]).unwrap();
    assert!(Dit::load(&b.finish(), DitConfig::z_image()).is_err());
    // the right names, but the real position axes do not divide the tiny width
    let (g, _) = model();
    assert!(Dit::load(&g, DitConfig::z_image()).is_err());
}

#[test]
fn the_schedule_is_the_shifted_one_of_the_reference() {
    let s = sigmas(8);
    assert_eq!(s.len(), 9);
    for (i, got) in s.iter().take(8).enumerate() {
        let lin = 1.0 - i as f64 * (1.0 - 0.125) / 7.0;
        assert!((got - 3.0 * lin / (1.0 + 2.0 * lin)).abs() < 1e-12, "step {i}: {got}");
    }
    assert!((s[0] - 1.0).abs() < 1e-12 && s[8] == 0.0 && (s[7] - 0.3).abs() < 1e-12);
    assert_eq!(sigmas(1), vec![1.0, 0.0]);
    assert!((model_time(0.75) - 0.25).abs() < 1e-6);
    let mut x = vec![1.0f32, 2.0];
    euler_step(&mut x, &[10.0, -10.0], 1.0, 0.5);
    assert_eq!(x, vec![6.0, -3.0]);
    let mut z = vec![0.3611f32, 0.0];
    unscale(&mut z, VAE_SCALING, VAE_SHIFT);
    assert!((z[0] - 1.1159).abs() < 1e-6 && (z[1] - 0.1159).abs() < 1e-6, "{z:?}");
}

#[test]
fn patchify_and_unpatchify_are_inverse() {
    let (c, h, w) = (3usize, 4usize, 6usize);
    let x: Vec<f32> = (0..c * h * w).map(|i| i as f32).collect();
    let p = dit::patchify(&x, c, h, w);
    // token 0, second column of the patch: channel 0 of pixel (0, 1)
    assert_eq!(p[c], 1.0);
    assert_eq!(dit::unpatchify(&p, c, h, w), x);
}

#[test]
fn the_text_encoder_prompt_and_layer_count() {
    assert_eq!(te::layers_used(36), 35);
    let enc = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    let ids = te::prompt_ids(&enc, 1000, 1001, "cat");
    let mut want = vec![1000];
    want.extend(enc("user\ncat"));
    want.push(1001);
    want.extend(enc("\n"));
    want.push(1000);
    want.extend(enc("assistant\n"));
    assert_eq!(ids, want);
    assert_eq!(te::prompt_ids(&enc, 1000, 1001, &"a".repeat(2000)).len(), te::MAX_TOKENS);
}

#[test]
fn the_folder_is_checked_before_any_work() {
    let d = std::env::temp_dir().join(format!("buriti-zimage-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    std::fs::write(d.join(DIT_FILE), b"x").unwrap();
    let req = |w| GenRequest { prompt: "x".into(), negative_prompt: None, width: w, height: 64, steps: 1, seed: 1, guidance: 0.0, fast_decode: true };
    let none = AtomicBool::new(false);
    assert!(run(&d, &req(72), &none, &|_| {}).err().unwrap().contains("multiples of 16"));
    assert!(run(&d, &req(64), &none, &|_| {}).err().unwrap().contains(TE_FILE));
    // the shared pipeline hands a folder with the DiT file to this module
    let e = crate::imagegen::pipeline::run(&d, &req(64), &none, &|_| {}, None).err().unwrap();
    assert!(e.contains(TE_FILE), "{e}");
    assert_eq!(vae_factors(&d).unwrap(), (VAE_SCALING, VAE_SHIFT));
    std::fs::write(d.join("vae_config.json"), r#"{"scaling_factor":0.5,"shift_factor":0.25}"#).unwrap();
    assert_eq!(vae_factors(&d).unwrap(), (0.5, 0.25));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_catalog_entry_is_experimental_and_every_file_is_under_5_gb() {
    let e = crate::imagegen::catalog::find("z-image-turbo").expect("catalog entry");
    assert!(e.experimental && e.license == "Apache-2.0");
    for need in [DIT_FILE, TE_FILE, "vae.safetensors", "vae_config.json", "LICENSE.md"] {
        assert!(e.files.iter().any(|f| f.name == need), "{need}");
    }
    assert!(e.files.iter().all(|f| f.size < 5_000_000_000));
    assert!(e.sizes.iter().all(|s| s % 64 == 0), "the shared request check wants multiples of 64");
}
