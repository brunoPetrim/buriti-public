//! Round a71: the Qwen3.5 folder against a plain f64 forward pass of the ORIGINAL code, written from Hugging Face transformers (`main`, read on 2026-12-29)
//! `src/transformers/models/qwen3_5/modeling_qwen3_5.py`: `Qwen3_5RMSNormGated` (lines 194 to 210), `causal_conv1d_forward` (271 to 323), `l2norm`
//! (326 to 329), `torch_recurrent_gated_delta_rule` (475 to 533), `Qwen3_5GatedDeltaNet.forward` (599 to 724), `apply_rotary_pos_emb` (745 to 780),
//! `eager_attention_forward` (793 to 815), `Qwen3_5Attention.forward` (846 to 891), `Qwen3_5RMSNorm` (911 to 926), `Qwen3_5DecoderLayer.forward` (945 on).
//! Neither llama.cpp's converter nor `qwen35_dir.rs` was used to write it: the value heads are paired with the key heads the way the original
//! does (`repeat_interleave`), from the tensors in the order of the folder. A wrong head order, a missing one in a norm, a wrong convolution
//! axis or a wrong sign of `A_log` therefore shows here even if the twin of `a71_dir_tests.rs` had the same mistake.

use super::a71_dir_tests::{engine_lock, fx, q35_opts, tensors, write_folder, Fx, Layout, Ten, CONV_K, E, FF, HD, NH, NKV, S, THETA, V};
use super::build_virtual_gguf;
use crate::hfmodel::safetensors::StDtype;
use crate::native::model::Model;

const EPS: f64 = 1e-6;

struct Weights<'a>(&'a [Ten]);

impl Weights<'_> {
    fn get(&self, name: &str) -> &Ten {
        self.0.iter().find(|t| t.hf == name).unwrap_or_else(|| panic!("no {name}"))
    }
    fn vec(&self, name: &str) -> Vec<f64> {
        self.get(name).vals.iter().map(|x| *x as f64).collect()
    }
    /// `nn.Linear` without bias
    fn linear(&self, name: &str, x: &[f64]) -> Vec<f64> {
        let t = self.get(name);
        assert_eq!(t.cols, x.len(), "{name}");
        t.vals.chunks_exact(t.cols).map(|r| r.iter().zip(x).map(|(w, x)| *w as f64 * x).sum()).collect()
    }
}

/// `weight` is the effective factor (`1 + w` for `Qwen3_5RMSNorm`, `w` for the gated one).
fn rms_norm(x: &[f64], weight: &[f64]) -> Vec<f64> {
    let var = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    x.iter().zip(weight).map(|(v, w)| v / (var + EPS).sqrt() * w).collect()
}

fn silu(x: f64) -> f64 {
    x * sigmoid(x)
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn softplus(x: f64) -> f64 {
    (1.0 + x.exp()).ln()
}

fn l2norm(x: &[f64]) -> Vec<f64> {
    let n = (x.iter().map(|v| v * v).sum::<f64>() + 1e-6).sqrt();
    x.iter().map(|v| v / n).collect()
}

fn delta_net(w: &Weights, p: &str, fx: &Fx, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let (key_dim, value_dim, r) = (S * fx.h_k, S * fx.h_v, fx.h_v / fx.h_k);
    let conv_dim = 2 * key_dim + value_dim;
    let n = |s: &str| format!("{p}.linear_attn.{s}");
    let mixed: Vec<Vec<f64>> = xs.iter().map(|x| w.linear(&n("in_proj_qkv.weight"), x)).collect();
    let conv = w.vec(&n("conv1d.weight"));
    let (a_log, dt_bias, norm) = (w.vec(&n("A_log")), w.vec(&n("dt_bias")), w.vec(&n("norm.weight")));
    // one state per value head: key rows, value columns
    let mut state = vec![vec![0f64; S * S]; fx.h_v];
    let mut out = Vec::new();
    for (t, x) in xs.iter().enumerate() {
        // causal: the last tap meets the current token
        let y: Vec<f64> = (0..conv_dim)
            .map(|c| {
                let sum: f64 = (0..CONV_K).filter(|k| t + k + 1 >= CONV_K).map(|k| conv[c * CONV_K + k] * mixed[t + k + 1 - CONV_K][c]).sum();
                silu(sum)
            })
            .collect();
        let (query, key, value) = (&y[..key_dim], &y[key_dim..2 * key_dim], &y[2 * key_dim..]);
        let z = w.linear(&n("in_proj_z.weight"), x);
        let (b, a) = (w.linear(&n("in_proj_b.weight"), x), w.linear(&n("in_proj_a.weight"), x));
        let mut core = Vec::with_capacity(value_dim);
        for h in 0..fx.h_v {
            // repeat_interleave: `r` consecutive value heads share one key head
            let k = h / r;
            let q: Vec<f64> = l2norm(&query[k * S..(k + 1) * S]).into_iter().map(|v| v / (S as f64).sqrt()).collect();
            let key = l2norm(&key[k * S..(k + 1) * S]);
            let v = &value[h * S..(h + 1) * S];
            let decay = (-a_log[h].exp() * softplus(a[h] + dt_bias[h])).exp();
            let beta = sigmoid(b[h]);
            let st = &mut state[h];
            st.iter_mut().for_each(|s| *s *= decay);
            let mem: Vec<f64> = (0..S).map(|j| (0..S).map(|i| st[i * S + j] * key[i]).sum()).collect();
            for i in 0..S {
                for j in 0..S {
                    st[i * S + j] += key[i] * (v[j] - mem[j]) * beta;
                }
            }
            let o: Vec<f64> = (0..S).map(|j| (0..S).map(|i| st[i * S + j] * q[i]).sum()).collect();
            core.extend(rms_norm(&o, &norm).iter().zip(&z[h * S..(h + 1) * S]).map(|(o, z)| o * silu(*z)));
        }
        out.push(w.linear(&n("out_proj.weight"), &core));
    }
    out
}

fn rotate(x: &mut [f64], pos: usize) {
    // partial_rotary_factor 0.25 of the head: the first `d` values, paired across the two halves
    let d = HD / 4;
    let old = x[..d].to_vec();
    for i in 0..d / 2 {
        let ang = pos as f64 / THETA.powf(2.0 * i as f64 / d as f64);
        x[i] = old[i] * ang.cos() - old[i + d / 2] * ang.sin();
        x[i + d / 2] = old[i + d / 2] * ang.cos() + old[i] * ang.sin();
    }
}

fn attention(w: &Weights, p: &str, xs: &[Vec<f64>]) -> Vec<Vec<f64>> {
    let n = |s: &str| format!("{p}.self_attn.{s}");
    let (qn, kn) = (w.vec(&n("q_norm.weight")), w.vec(&n("k_norm.weight")));
    let (mut keys, mut values): (Vec<Vec<Vec<f64>>>, Vec<Vec<f64>>) = (Vec::new(), Vec::new());
    let mut out = Vec::new();
    for (t, x) in xs.iter().enumerate() {
        let qg = w.linear(&n("q_proj.weight"), x);
        let k = w.linear(&n("k_proj.weight"), x);
        keys.push(k.chunks_exact(HD).map(|h| { let mut h = rms_norm(h, &kn); rotate(&mut h, t); h }).collect());
        values.push(w.linear(&n("v_proj.weight"), x));
        let mut joined = Vec::new();
        for h in 0..NH {
            // each head: [query | gate]
            let head = &qg[2 * h * HD..2 * (h + 1) * HD];
            let mut q = rms_norm(&head[..HD], &qn);
            rotate(&mut q, t);
            let kv = h / (NH / NKV);
            let score: Vec<f64> = keys.iter().map(|k| q.iter().zip(&k[kv]).map(|(a, b)| a * b).sum::<f64>() / (HD as f64).sqrt()).collect();
            let top = score.iter().cloned().fold(f64::MIN, f64::max);
            let e: Vec<f64> = score.iter().map(|s| (s - top).exp()).collect();
            let sum: f64 = e.iter().sum();
            for i in 0..HD {
                let o: f64 = e.iter().zip(&values).map(|(e, v)| e / sum * v[kv * HD + i]).sum();
                joined.push(o * sigmoid(head[HD + i]));
            }
        }
        out.push(w.linear(&n("o_proj.weight"), &joined));
    }
    out
}

fn add(a: &mut [Vec<f64>], b: &[Vec<f64>]) {
    for (a, b) in a.iter_mut().zip(b) {
        a.iter_mut().zip(b).for_each(|(a, b)| *a += b);
    }
}

/// The logits after the last token.
fn reference(fx: &Fx, ts: &[Ten], toks: &[u32]) -> Vec<f64> {
    let w = Weights(ts);
    let embed = w.get("embed_tokens.weight");
    let mut xs: Vec<Vec<f64>> = toks.iter().map(|t| embed.vals[*t as usize * E..(*t as usize + 1) * E].iter().map(|x| *x as f64).collect()).collect();
    for i in 0..fx.layers {
        let p = format!("layers.{i}");
        let n1 = w.vec(&format!("{p}.input_layernorm.weight"));
        let h: Vec<Vec<f64>> = xs.iter().map(|x| rms_norm(x, &n1)).collect();
        let mixed = if i % 4 == 3 { attention(&w, &p, &h) } else { delta_net(&w, &p, fx, &h) };
        add(&mut xs, &mixed);
        let n2 = w.vec(&format!("{p}.post_attention_layernorm.weight"));
        let ff: Vec<Vec<f64>> = xs
            .iter()
            .map(|x| {
                let h = rms_norm(x, &n2);
                let (g, u) = (w.linear(&format!("{p}.mlp.gate_proj.weight"), &h), w.linear(&format!("{p}.mlp.up_proj.weight"), &h));
                assert_eq!(g.len(), FF);
                w.linear(&format!("{p}.mlp.down_proj.weight"), &g.iter().zip(&u).map(|(g, u)| silu(*g) * u).collect::<Vec<f64>>())
            })
            .collect();
        add(&mut xs, &ff);
    }
    let last = rms_norm(xs.last().unwrap(), &w.vec("norm.weight"));
    w.linear(if fx.tied { "embed_tokens.weight" } else { "lm_head.weight" }, &last)
}

fn toks(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % 250 + 1).collect()
}

/// Largest difference between the engine (token by token, and in one batch) and the reference, and the largest logit.
fn distance(x: &Fx, layout: Layout, ts: &[Ten]) -> (f64, f64) {
    let _g = engine_lock();
    let dir = write_folder(x, layout, ts);
    let m = Model::from_gguf(build_virtual_gguf(&dir.path, &q35_opts()).unwrap(), false).unwrap();
    let tk = toks(14);
    let want = reference(x, ts, &tk);
    let (mut a, mut b) = (m.new_session(64), m.new_session(64));
    for (i, t) in tk.iter().enumerate() {
        m.forward(&mut a, *t, i, i + 1 == tk.len());
    }
    m.forward_batch(&mut b, &tk, 0, true);
    assert_eq!((a.logits.len(), want.len()), (V, V));
    let far = |l: &[f32]| l.iter().zip(&want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max);
    (far(&a.logits).max(far(&b.logits)), want.iter().fold(0f64, |m, v| m.max(v.abs())))
}

/// The tolerance of the engine's own reference test (`qwen35_tests.rs`): the KV cache is f16, everything else f32.
fn tol(scale: f64) -> f64 {
    3e-3 * scale.max(1.0)
}

#[test]
fn a_float_folder_matches_the_original_code_in_f64() {
    for (h_k, h_v, layout) in [(2, 2, Layout::Mlx), (2, 6, Layout::Mlx), (4, 8, Layout::Original), (2, 6, Layout::OriginalText)] {
        let x = Fx { bits: 0, dt: StDtype::F32, tied: h_v == 2, ..fx(h_k, h_v) };
        let ts = tensors(&x);
        let (d, scale) = distance(&x, layout, &ts);
        eprintln!("{h_k}/{h_v} {layout:?}: {d:.2e} (largest logit {scale:.2})");
        assert!(d < tol(scale), "{h_k}/{h_v} {layout:?}: {d} (tolerance {})", tol(scale));
    }
}

/// The comparison above must be able to fail: the reference of a model whose value heads are paired the other way is far away.
#[test]
fn the_reference_sees_the_head_order() {
    let x = Fx { bits: 0, dt: StDtype::F32, ..fx(2, 6) };
    let ts = tensors(&x);
    let mut other = ts.clone();
    for t in other.iter_mut().filter(|t| t.hf.ends_with("dt_bias") || t.hf.ends_with("A_log")) {
        t.vals.reverse();
    }
    let tk = toks(14);
    let (a, b) = (reference(&x, &ts, &tk), reference(&x, &other, &tk));
    let scale = a.iter().fold(0f64, |m, v| m.max(v.abs()));
    let d = a.iter().zip(&b).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
    assert!(d > 3.0 * tol(scale), "{d} against {scale}");
}
