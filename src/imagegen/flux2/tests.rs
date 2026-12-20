//! FLUX.2 klein on small synthetic models: the transformer against an independent f64 reference over the same weights, the
//! schedule, the rotary table and the latent layout against hand-computed values, and the whole pipeline over a synthetic folder
//! (the committed synthetic Qwen3, a tiny transformer GGUF and a tiny picture decoder).
//!
//! Every planted bug 1 to 9, 13 and 14 of `BURITI_PLANT_A26_FLUX` fails a test here; 10, 11, 12 and 15 in `hidden_tap_tests.rs`.
//! Not covered: the real weights, the real Qwen3 vocabulary, a reference picture, speed, memory.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use super::dit::{Dit, DitConfig};
use super::sampler::{self, Rope};
use super::*;
use crate::hfmodel::safetensors::{write_safetensors, StDtype};
use crate::videogen::wan_weights::WanGguf;

type Weightset = HashMap<String, (Vec<usize>, Vec<f32>)>;

const CFG: DitConfig = DitConfig { dim: 32, head_dim: 16, heads: 2, mlp: 24, in_channels: 8, text_dim: 64, time_channels: 16, double_blocks: 2, single_blocks: 2 };

struct Rnd(u64);
impl Rnd {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f64 / (1u64 << 31) as f64 * 2.0 - 1.0) as f32
    }
    fn vec(&mut self, n: usize, k: f32) -> Vec<f32> {
        (0..n).map(|_| self.next() * k).collect()
    }
}

fn weights() -> Weightset {
    let c = CFG;
    let (d, m) = (c.dim, c.mlp);
    let mut r = Rnd(0x5eed_2635);
    let mut w = Weightset::new();
    let mut mat = |name: String, rows: usize, cols: usize| {
        let v = r.vec(rows * cols, 2.0 / (cols as f32).sqrt());
        w.insert(name, (vec![rows, cols], v));
    };
    mat("img_in.weight".into(), d, c.in_channels);
    mat("txt_in.weight".into(), d, c.text_dim);
    mat("time_in.in_layer.weight".into(), d, c.time_channels);
    mat("time_in.out_layer.weight".into(), d, d);
    mat("double_stream_modulation_img.lin.weight".into(), 6 * d, d);
    mat("double_stream_modulation_txt.lin.weight".into(), 6 * d, d);
    mat("single_stream_modulation.lin.weight".into(), 3 * d, d);
    mat("final_layer.adaLN_modulation.1.weight".into(), 2 * d, d);
    mat("final_layer.linear.weight".into(), c.in_channels, d);
    for i in 0..c.double_blocks {
        for side in ["img", "txt"] {
            mat(format!("double_blocks.{i}.{side}_attn.qkv.weight"), 3 * d, d);
            mat(format!("double_blocks.{i}.{side}_attn.proj.weight"), d, d);
            mat(format!("double_blocks.{i}.{side}_mlp.0.weight"), 2 * m, d);
            mat(format!("double_blocks.{i}.{side}_mlp.2.weight"), d, m);
        }
    }
    for i in 0..c.single_blocks {
        mat(format!("single_blocks.{i}.linear1.weight"), 3 * d + 2 * m, d);
        mat(format!("single_blocks.{i}.linear2.weight"), d, d + m);
    }
    let mut norms: Vec<String> = Vec::new();
    for i in 0..c.double_blocks {
        for side in ["img", "txt"] {
            for which in ["query_norm", "key_norm"] {
                norms.push(format!("double_blocks.{i}.{side}_attn.norm.{which}.scale"));
            }
        }
    }
    for i in 0..c.single_blocks {
        for which in ["query_norm", "key_norm"] {
            norms.push(format!("single_blocks.{i}.norm.{which}.scale"));
        }
    }
    for n in norms {
        let v: Vec<f32> = r.vec(c.head_dim, 0.4).iter().map(|x| 1.5 + x).collect();
        w.insert(n, (vec![c.head_dim], v));
    }
    w
}

/// An F32 GGUF of the weights (dimensions written fastest first, as the format does).
fn gguf_bytes(w: &Weightset) -> Vec<u8> {
    fn text(b: &mut Vec<u8>, s: &str) {
        b.extend((s.len() as u64).to_le_bytes());
        b.extend(s.as_bytes());
    }
    let mut names: Vec<&String> = w.keys().collect();
    names.sort();
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((names.len() as u64).to_le_bytes());
    b.extend(1u64.to_le_bytes());
    text(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    text(&mut b, "flux");
    let mut data = Vec::new();
    for n in names {
        let (shape, v) = &w[n];
        text(&mut b, n);
        b.extend((shape.len() as u32).to_le_bytes());
        for d in shape.iter().rev() {
            b.extend((*d as u64).to_le_bytes());
        }
        b.extend(0u32.to_le_bytes());
        data.resize(data.len().div_ceil(32) * 32, 0);
        b.extend((data.len() as u64).to_le_bytes());
        for x in v {
            data.extend(x.to_le_bytes());
        }
    }
    b.resize(b.len().div_ceil(32) * 32, 0);
    b.extend(data);
    b
}

// ------------------------------------------------------------------------------------------------ the f64 reference

fn silu(v: f64) -> f64 {
    v / (1.0 + (-v).exp())
}

fn lin(w: &Weightset, name: &str, x: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (shape, v) = &w[name];
    x.iter().map(|r| (0..shape[0]).map(|o| (0..shape[1]).map(|i| v[o * shape[1] + i] as f64 * r[i]).sum()).collect()).collect()
}

fn norm(x: &[Vec<f64>], shift: &[f64], scale: &[f64]) -> Vec<Vec<f64>> {
    x.iter()
        .map(|r| {
            let n = r.len() as f64;
            let mean = r.iter().sum::<f64>() / n;
            let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
            (0..r.len()).map(|i| (r[i] - mean) / (var + 1e-6).sqrt() * (1.0 + scale[i]) + shift[i]).collect()
        })
        .collect()
}

/// Q, K, V of one token from a row of `3 d`: per head, RMS norm then the rotation of the token's position.
fn heads(w: &Weightset, row: &[f64], which: &str, scale_name: &str, pos: [usize; 4]) -> Vec<f64> {
    let (d, hd) = (CFG.dim, CFG.head_dim);
    let from = match which {
        "q" => 0,
        "k" => d,
        _ => 2 * d,
    };
    let mut out = row[from..from + d].to_vec();
    if which == "v" {
        return out;
    }
    let s = &w[scale_name].1;
    let a = hd / 4;
    for head in out.chunks_mut(hd) {
        let ms = head.iter().map(|v| v * v).sum::<f64>() / hd as f64;
        for i in 0..hd {
            head[i] = head[i] / (ms + 1e-6).sqrt() * s[i] as f64;
        }
        for axis in 0..4 {
            for j in 0..a / 2 {
                let angle = pos[axis] as f64 / 2000f64.powf(2.0 * j as f64 / a as f64);
                let p = axis * a + 2 * j;
                let (x, y) = (head[p], head[p + 1]);
                head[p] = x * angle.cos() - y * angle.sin();
                head[p + 1] = x * angle.sin() + y * angle.cos();
            }
        }
    }
    out
}

fn softmax_attention(q: &[Vec<f64>], k: &[Vec<f64>], v: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let hd = CFG.head_dim;
    let n = q.len();
    let mut out = vec![vec![0.0; CFG.dim]; n];
    for h in 0..CFG.heads {
        let r = h * hd..(h + 1) * hd;
        for i in 0..n {
            let s: Vec<f64> = (0..n).map(|j| q[i][r.clone()].iter().zip(&k[j][r.clone()]).map(|(a, b)| a * b).sum::<f64>() / (hd as f64).sqrt()).collect();
            let max = s.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = s.iter().map(|x| (x - max).exp()).collect();
            let sum: f64 = e.iter().sum();
            for j in 0..n {
                for c in r.clone() {
                    out[i][c] += e[j] / sum * v[j][c];
                }
            }
        }
    }
    out
}

fn reference(w: &Weightset, img: &[f32], txt: &[f32], rows: usize, cols: usize, t: f64) -> Vec<f64> {
    let c = CFG;
    let d = c.dim;
    let table = |x: &[f32], width: usize| -> Vec<Vec<f64>> { x.chunks(width).map(|r| r.iter().map(|v| *v as f64).collect()).collect() };
    let half = c.time_channels / 2;
    let mut emb = vec![0.0; c.time_channels];
    for i in 0..half {
        let f = 10000f64.powf(-(i as f64) / half as f64);
        emb[i] = (t * f).cos();
        emb[half + i] = (t * f).sin();
    }
    let mut h = lin(w, "time_in.in_layer.weight", &[emb]);
    h[0].iter_mut().for_each(|v| *v = silu(*v));
    let temb = lin(w, "time_in.out_layer.weight", &h);
    let act = vec![temb[0].iter().map(|v| silu(*v)).collect::<Vec<_>>()];
    let part = |m: &[f64], i: usize| m[i * d..(i + 1) * d].to_vec();
    let mi = lin(w, "double_stream_modulation_img.lin.weight", &act).remove(0);
    let mt = lin(w, "double_stream_modulation_txt.lin.weight", &act).remove(0);
    let ms = lin(w, "single_stream_modulation.lin.weight", &act).remove(0);

    let mut xi = lin(w, "img_in.weight", &table(img, c.in_channels));
    let mut xt = lin(w, "txt_in.weight", &table(txt, c.text_dim));
    let n_txt = xt.len();
    let pos: Vec<[usize; 4]> = (0..n_txt).map(|i| [0, 0, 0, i]).chain((0..rows * cols).map(|p| [0, p / cols, p % cols, 0])).collect();
    let gated = |x: &mut [Vec<f64>], y: &[Vec<f64>], g: &[f64]| {
        for (a, b) in x.iter_mut().zip(y) {
            for i in 0..d {
                a[i] += g[i] * b[i];
            }
        }
    };
    let swiglu = |x: &[Vec<f64>]| -> Vec<Vec<f64>> { x.iter().map(|r| (0..c.mlp).map(|i| silu(r[i]) * r[c.mlp + i]).collect()).collect() };

    for b in 0..c.double_blocks {
        let (mut q, mut k, mut v) = (Vec::new(), Vec::new(), Vec::new());
        for (x, m, side, first) in [(&xt, &mt, "txt", 0), (&xi, &mi, "img", n_txt)] {
            let y = lin(w, &format!("double_blocks.{b}.{side}_attn.qkv.weight"), &norm(x, &part(m, 0), &part(m, 1)));
            for (i, row) in y.iter().enumerate() {
                let p = pos[first + i];
                q.push(heads(w, row, "q", &format!("double_blocks.{b}.{side}_attn.norm.query_norm.scale"), p));
                k.push(heads(w, row, "k", &format!("double_blocks.{b}.{side}_attn.norm.key_norm.scale"), p));
                v.push(heads(w, row, "v", "", p));
            }
        }
        let out = softmax_attention(&q, &k, &v);
        for (x, m, side, part_out) in [(&mut xt, &mt, "txt", &out[..n_txt]), (&mut xi, &mi, "img", &out[n_txt..])] {
            let y = lin(w, &format!("double_blocks.{b}.{side}_attn.proj.weight"), part_out);
            gated(x, &y, &part(m, 2));
            let up = lin(w, &format!("double_blocks.{b}.{side}_mlp.0.weight"), &norm(x, &part(m, 3), &part(m, 4)));
            let y = lin(w, &format!("double_blocks.{b}.{side}_mlp.2.weight"), &swiglu(&up));
            gated(x, &y, &part(m, 5));
        }
    }
    let mut x = xt;
    x.extend(xi);
    for b in 0..c.single_blocks {
        let y = lin(w, &format!("single_blocks.{b}.linear1.weight"), &norm(&x, &part(&ms, 0), &part(&ms, 1)));
        let (mut q, mut k, mut v, mut up) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
        for (i, row) in y.iter().enumerate() {
            q.push(heads(w, row, "q", &format!("single_blocks.{b}.norm.query_norm.scale"), pos[i]));
            k.push(heads(w, row, "k", &format!("single_blocks.{b}.norm.key_norm.scale"), pos[i]));
            v.push(heads(w, row, "v", "", pos[i]));
            up.push(row[3 * d..].to_vec());
        }
        let mut both = softmax_attention(&q, &k, &v);
        for (a, m) in both.iter_mut().zip(swiglu(&up)) {
            a.extend(m);
        }
        let y = lin(w, &format!("single_blocks.{b}.linear2.weight"), &both);
        gated(&mut x, &y, &part(&ms, 2));
    }
    let last = lin(w, "final_layer.adaLN_modulation.1.weight", &act).remove(0);
    // the original order of the last modulation is (shift, scale)
    let normed = norm(&x[n_txt..], &last[..d], &last[d..]);
    lin(w, "final_layer.linear.weight", &normed).concat()
}

#[test]
fn the_transformer_matches_the_f64_reference() {
    let w = weights();
    let gguf = WanGguf::from_bytes(gguf_bytes(&w)).unwrap();
    let model = Dit::new(gguf.store()).unwrap();
    assert_eq!(model.cfg, CFG);
    let mut r = Rnd(7);
    let (rows, cols, n_txt) = (2, 3, 4);
    let img = r.vec(rows * cols * CFG.in_channels, 1.0);
    let txt = r.vec(n_txt * CFG.text_dim, 1.0);
    for t in [1000.0, 250.0] {
        let got = model.forward(&img, &txt, rows, cols, t, &AtomicBool::new(false), &|_| {}).unwrap();
        let want = reference(&w, &img, &txt, rows, cols, t);
        assert_eq!(got.len(), want.len());
        assert!(want.iter().any(|v| v.abs() > 0.05), "the reference is trivially small");
        for (i, (a, b)) in got.iter().zip(&want).enumerate() {
            assert!((*a as f64 - b).abs() <= 2e-3 * (1.0 + b.abs()), "value {i} at t = {t}: {a} against {b}");
        }
    }
    assert_eq!(model.forward(&img, &txt, rows, cols, 1.0, &AtomicBool::new(true), &|_| {}).unwrap_err(), "cancelled");
    assert!(model.forward(&img[1..], &txt, rows, cols, 1.0, &AtomicBool::new(false), &|_| {}).is_err());
}

#[test]
fn a_file_with_a_wrong_or_missing_tensor_is_refused() {
    let mut w = weights();
    w.remove("single_blocks.1.linear2.weight");
    let g = WanGguf::from_bytes(gguf_bytes(&w)).unwrap();
    assert!(Dit::new(g.store()).err().unwrap().contains("single_blocks.1.linear2.weight"));
    let mut w = weights();
    w.insert("final_layer.linear.weight".into(), (vec![4, CFG.dim], vec![0.0; 4 * CFG.dim]));
    let g = WanGguf::from_bytes(gguf_bytes(&w)).unwrap();
    assert!(Dit::new(g.store()).is_err());
}

// ------------------------------------------------------------------------------------------------ the sampler

#[test]
fn the_schedule_is_the_shifted_linear_one() {
    let mu = sampler::empirical_mu(1024, 4);
    assert!((mu - 2.030689706).abs() < 1e-6, "{mu}");
    // above 4300 tokens the shift no longer depends on the step count
    assert!((sampler::empirical_mu(5000, 4) - (0.00016927 * 5000.0 + 0.45666666)).abs() < 1e-12);
    let s = sampler::sigmas(4, 1024);
    assert_eq!(s.len(), 5);
    assert!((s[0] - 1.0).abs() < 1e-12 && s[4] == 0.0);
    let e = 2.030689706f64.exp();
    for (i, base) in [(1usize, 0.75f64), (2, 0.5), (3, 0.25)] {
        let want = e / (e + 1.0 / base - 1.0);
        assert!((s[i] - want).abs() < 1e-6, "sigma {i}: {} against {want}", s[i]);
    }
    assert_eq!(sampler::sigmas(1, 1024), vec![1.0, 0.0]);
}

#[test]
fn the_timestep_embedding_starts_with_the_cosines() {
    assert_eq!(sampler::timestep_embedding(0.0, 6), vec![1.0, 1.0, 1.0, 0.0, 0.0, 0.0]);
    let e = sampler::timestep_embedding(1.0, 4);
    assert!((e[0] - 1f32.cos()).abs() < 1e-6 && (e[2] - 1f32.sin()).abs() < 1e-6 && (e[3] - 0.01f32.sin()).abs() < 1e-6);
}

#[test]
fn the_rotary_table_turns_the_axis_of_each_position() {
    // head of 8: four axes of one pair each, frequency 1. Tokens: one text token, then image columns 0 and 1.
    let r = Rope::new(8, 1, 1, 2).unwrap();
    let mut x = vec![1.0f32; 3 * 8];
    r.apply(&mut x).unwrap();
    // text index 0 and image (0, 0) are at position zero on every axis
    assert!(x[..16].iter().all(|v| (*v - 1.0).abs() < 1e-6));
    let (s, c) = 1f32.sin_cos();
    let want = [1.0, 1.0, 1.0, 1.0, c - s, c + s, 1.0, 1.0];
    for (a, b) in x[16..].iter().zip(want) {
        assert!((a - b).abs() < 1e-6, "{:?}", &x[16..]);
    }
    assert!(Rope::new(12, 1, 1, 1).is_err());
}

#[test]
fn the_latent_is_packed_and_unfolded_in_the_reference_order() {
    // 2 channels, 1 x 3: tokens are the columns
    assert_eq!(sampler::pack(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], 2, 1, 3), vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let tokens: Vec<f32> = (0..16).map(|v| v as f32).collect(); // 1 x 2 tokens of 8 channels
    let out = sampler::unpack(&tokens, &[10.0; 8], &[3.0; 8], 1.0, 1, 2).unwrap();
    // [2 channels, 2 rows, 4 columns], value = 2 * token + 10
    let at = |k: usize, y: usize, x: usize| (out[k * 8 + y * 4 + x] - 10.0) / 2.0;
    assert_eq!([at(0, 0, 0), at(0, 0, 1), at(0, 1, 0), at(0, 1, 1)], [0.0, 1.0, 2.0, 3.0]);
    assert_eq!([at(0, 0, 2), at(0, 0, 3), at(0, 1, 2), at(0, 1, 3)], [8.0, 9.0, 10.0, 11.0]);
    assert_eq!([at(1, 0, 0), at(1, 1, 1)], [4.0, 7.0]);
    assert!(sampler::unpack(&tokens, &[0.0; 6], &[1.0; 6], 0.0, 1, 2).is_err());
}

// ------------------------------------------------------------------------------------------------ the whole pipeline

fn folder() -> PathBuf {
    static N: AtomicUsize = AtomicUsize::new(0);
    let d = std::env::temp_dir().join(format!("buriti-flux2-{}-{}", std::process::id(), N.fetch_add(1, Ordering::SeqCst)));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    let qwen = Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join("qwen3.gguf");
    std::fs::copy(qwen, d.join(TEXT_FILE)).unwrap();
    std::fs::write(d.join(DIT_FILE), gguf_bytes(&weights())).unwrap();
    write_vae(&d.join("vae.safetensors"));
    d
}

/// A picture decoder of 32 channels with four levels (three upsamplings: 8 times), 2 latent channels.
fn write_vae(path: &Path) {
    let mut r = Rnd(99);
    let mut list: Vec<(String, Vec<usize>, Vec<f32>)> = Vec::new();
    let mut put = |name: String, shape: Vec<usize>| {
        let n: usize = shape.iter().product();
        let v = if name.contains("norm") && name.ends_with(".weight") { vec![1.0; n] } else { r.vec(n, 0.05) };
        list.push((name, shape, v));
    };
    let conv = |put: &mut dyn FnMut(String, Vec<usize>), base: &str, o: usize, i: usize, k: usize| {
        put(format!("{base}.weight"), vec![o, i, k, k]);
        put(format!("{base}.bias"), vec![o]);
    };
    let norm = |put: &mut dyn FnMut(String, Vec<usize>), base: &str| {
        put(format!("{base}.weight"), vec![32]);
        put(format!("{base}.bias"), vec![32]);
    };
    let resnet = |put: &mut dyn FnMut(String, Vec<usize>), base: &str| {
        norm(put, &format!("{base}.norm1"));
        conv(put, &format!("{base}.conv1"), 32, 32, 3);
        norm(put, &format!("{base}.norm2"));
        conv(put, &format!("{base}.conv2"), 32, 32, 3);
    };
    conv(&mut put, "post_quant_conv", 2, 2, 1);
    conv(&mut put, "decoder.conv_in", 32, 2, 3);
    resnet(&mut put, "decoder.mid_block.resnets.0");
    resnet(&mut put, "decoder.mid_block.resnets.1");
    norm(&mut put, "decoder.mid_block.attentions.0.group_norm");
    for n in ["to_q", "to_k", "to_v", "to_out.0"] {
        put(format!("decoder.mid_block.attentions.0.{n}.weight"), vec![32, 32]);
        put(format!("decoder.mid_block.attentions.0.{n}.bias"), vec![32]);
    }
    for i in 0..4 {
        resnet(&mut put, &format!("decoder.up_blocks.{i}.resnets.0"));
        if i < 3 {
            conv(&mut put, &format!("decoder.up_blocks.{i}.upsamplers.0.conv"), 32, 32, 3);
        }
    }
    norm(&mut put, "decoder.conv_norm_out");
    conv(&mut put, "decoder.conv_out", 3, 32, 3);
    put("bn.running_mean".into(), vec![8]);
    list.push(("bn.running_var".into(), vec![8], vec![1.0; 8]));
    let bytes: Vec<Vec<u8>> = list.iter().map(|(_, _, v)| v.iter().flat_map(|x| x.to_le_bytes()).collect()).collect();
    let refs: Vec<(&str, StDtype, &[usize], &[u8])> = list.iter().zip(&bytes).map(|((n, s, _), b)| (n.as_str(), StDtype::F32, s.as_slice(), b.as_slice())).collect();
    write_safetensors(path, &refs, None);
}

const TINY: TextSpec = TextSpec { positions: 16, after: &[1, 2] };

fn req(seed: u64) -> GenRequest {
    GenRequest { prompt: "a red apple".into(), negative_prompt: None, width: 64, height: 64, steps: 2, seed, guidance: 0.0, fast_decode: true }
}

#[test]
fn a_synthetic_folder_draws_the_same_picture_for_the_same_seed() {
    let d = folder();
    assert!(is_flux2(&d));
    let seen = std::sync::Mutex::new(Vec::new());
    let no = AtomicBool::new(false);
    let (a, rep) = run_with(&d, &req(3), &no, &|p| seen.lock().unwrap().push((p.stage, p.step)), &TINY).unwrap();
    assert_eq!((a.width, a.height, a.rgb.len()), (64, 64, 64 * 64 * 3));
    assert_eq!(rep.unet_step_s.len(), 2);
    assert_eq!(*seen.lock().unwrap(), vec![("text", 0), ("text", 1), ("unet", 0), ("unet", 1), ("unet", 2), ("vae", 0), ("vae", 1)]);
    let (b, _) = run_with(&d, &req(3), &no, &|_| {}, &TINY).unwrap();
    assert_eq!(a.rgb, b.rgb);
    let (c, _) = run_with(&d, &req(4), &no, &|_| {}, &TINY).unwrap();
    assert_ne!(a.rgb, c.rgb);
    assert_eq!(run_with(&d, &req(3), &AtomicBool::new(true), &|_| {}, &TINY).unwrap_err(), "cancelled");
    // the ordinary pipeline sends this folder here: the real layer numbers do not exist in the two-layer text encoder
    let e = crate::imagegen::pipeline::run(&d, &req(3), &no, &|_| {}, None).err().unwrap();
    assert!(e.contains("fewer than this image model reads"), "{e}");
    std::fs::remove_file(d.join("vae.safetensors")).unwrap();
    assert!(run_with(&d, &req(3), &no, &|_| {}, &TINY).unwrap_err().contains("vae.safetensors"));
    let _ = std::fs::remove_dir_all(&d);
}

#[test]
fn the_catalog_entry_has_the_files_the_engine_reads() {
    let e = crate::imagegen::catalog::find("flux2-klein-4b").unwrap();
    for f in [DIT_FILE, TEXT_FILE, "vae.safetensors", "vae_config.json", "LICENSE.md"] {
        assert!(e.files.iter().any(|x| x.name == f), "{f}");
    }
    assert!(e.experimental && e.guidance == 0.0 && e.default_steps == 4 && e.license == "Apache 2.0");
    assert!(e.files.iter().all(|f| f.size < 5_000_000_000), "every file is below the limit of the development machine");
    assert_eq!(KLEIN_TEXT.after, [9, 18, 27]);
    assert_eq!(KLEIN_TEXT.positions, 512);
}
