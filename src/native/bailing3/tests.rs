//! Ling-3.0-tiny (`bailingmoe3`) in the own engine against a naive f64 reference on a synthetic model (no model file needed).
//! The reference is written again here from llama.cpp's graph (`bailingmoe3.cpp`, `build_moe_ffn`), one token at a time, with the
//! MLA attention expanded (per-head `k` and `v` rebuilt from the latent). All tensors are F32, so the engine is exact up to the
//! f16 MLA cache. A synthetic model proves the arithmetic as read, NOT the reading of the sources: no real file was ever run.

use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;
use std::sync::Mutex;

use super::*;
use crate::native::gguf::{GgufBuilder, Value};

/// Planted defects are global: the tests that run the engine take turns.
static LOCK: Mutex<()> = Mutex::new(());

const N_LAYER: usize = 4;
const KV_HEADS: [usize; N_LAYER] = [0, 1, 0, 1];
const N_DENSE: usize = 1;
const E: usize = 32;
const H: usize = 2;
const S: usize = 16;
const HS: usize = H * S;
const D_CONV: usize = 4;
const Q_LORA: usize = 16;
const NOPE: usize = 16;
const ROPE: usize = 8;
const QH: usize = NOPE + ROPE;
const VH: usize = 16;
const RANK: usize = 24;
const N_FF: usize = 48;
const NE: usize = 16;
const GROUPS: usize = 4;
const G_USED: usize = 2;
const USED: usize = 3;
const NF: usize = 16;
const NSH: usize = 16;
const WSCALE: f64 = 2.5;
const LB: f64 = -5.0;
const THETA: f64 = 10000.0;
const EPS: f64 = 1e-6;
const N_VOCAB: usize = 259;
const TEMPLATE: &str = "{{- '<role>SYSTEM</role>' }}{{- 'detailed thinking ' + thinking_option + '<|role_end|>' }}";

struct Rng(u64);
impl Rng {
    fn f(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
    }
    fn vec(&mut self, n: usize, scale: f32, offset: f32) -> Vec<f32> {
        (0..n).map(|_| offset + scale * self.f()).collect()
    }
}

type Tn = (String, Vec<usize>, Vec<f32>);

fn make_weights(seed: u64) -> Vec<Tn> {
    let mut r = Rng(seed);
    let g = |fan_in: usize, gain: f32| gain / (fan_in as f32).sqrt();
    let mut t: Vec<Tn> = Vec::new();
    let mut add = |name: &str, dims: &[usize], v: Vec<f32>| {
        assert_eq!(dims.iter().product::<usize>(), v.len(), "{name}");
        t.push((name.to_string(), dims.to_vec(), v));
    };
    add("token_embd.weight", &[E, N_VOCAB], r.vec(E * N_VOCAB, 1.0, 0.0));
    add("output.weight", &[E, N_VOCAB], r.vec(E * N_VOCAB, g(E, 3.0), 0.0));
    add("output_norm.weight", &[E], r.vec(E, 0.2, 1.0));
    for l in 0..N_LAYER {
        let p = |s: &str| format!("blk.{l}.{s}");
        add(&p("attn_norm.weight"), &[E], r.vec(E, 0.2, 1.0));
        if KV_HEADS[l] == 0 {
            for w in ["attn_q.weight", "attn_k.weight", "attn_v.weight"] {
                add(&p(w), &[E, HS], r.vec(E * HS, g(E, 3.0), 0.0));
            }
            for w in ["ssm_conv1d_q.weight", "ssm_conv1d_k.weight", "ssm_conv1d_v.weight"] {
                add(&p(w), &[D_CONV, 1, HS], r.vec(D_CONV * HS, 1.0, 0.1));
            }
            add(&p("ssm_f_a.weight"), &[E, HS], r.vec(E * HS, g(E, 1.5), 0.0));
            add(&p("ssm_beta.weight"), &[E, H], r.vec(E * H, g(E, 4.0), 0.0));
            add(&p("ssm_a"), &[1, H], r.vec(H, 0.3, 1.0));
            add(&p("ssm_dt.bias"), &[HS], r.vec(HS, 1.0, -1.5));
            add(&p("ssm_g_a.weight"), &[E, HS], r.vec(E * HS, g(E, 4.0), 0.0));
            add(&p("ssm_norm.weight"), &[S], r.vec(S, 0.8, 1.0));
            add(&p("attn_output.weight"), &[HS, E], r.vec(HS * E, g(HS, 3.0), 0.0));
        } else {
            add(&p("attn_q_a.weight"), &[E, Q_LORA], r.vec(E * Q_LORA, g(E, 3.0), 0.0));
            add(&p("attn_q_a_norm.weight"), &[Q_LORA], r.vec(Q_LORA, 0.5, 1.5));
            add(&p("attn_q_b.weight"), &[Q_LORA, H * QH], r.vec(Q_LORA * H * QH, g(Q_LORA, 5.0), 0.0));
            add(&p("attn_kv_a_mqa.weight"), &[E, RANK + ROPE], r.vec(E * (RANK + ROPE), g(E, 3.0), 0.0));
            add(&p("attn_kv_a_norm.weight"), &[RANK], r.vec(RANK, 0.2, 1.0));
            add(&p("attn_k_b.weight"), &[NOPE, RANK, H], r.vec(NOPE * RANK * H, g(RANK, 3.0), 0.0));
            add(&p("attn_v_b.weight"), &[RANK, VH, H], r.vec(RANK * VH * H, g(RANK, 3.0), 0.0));
            add(&p("attn_gate.weight"), &[E, H], r.vec(E * H, g(E, 6.0), 0.0));
            add(&p("attn_output.weight"), &[H * VH, E], r.vec(H * VH * E, g(H * VH, 4.0), 0.0));
        }
        add(&p("ffn_norm.weight"), &[E], r.vec(E, 0.2, 1.0));
        if l < N_DENSE {
            add(&p("ffn_gate.weight"), &[E, N_FF], r.vec(E * N_FF, g(E, 2.0), 0.0));
            add(&p("ffn_up.weight"), &[E, N_FF], r.vec(E * N_FF, g(E, 2.0), 0.0));
            add(&p("ffn_down.weight"), &[N_FF, E], r.vec(N_FF * E, g(N_FF, 2.0), 0.0));
        } else {
            add(&p("ffn_gate_inp.weight"), &[E, NE], r.vec(E * NE, g(E, 4.0), 0.0));
            add(&p("exp_probs_b.bias"), &[NE], r.vec(NE, 0.15, 0.0));
            add(&p("ffn_gate_exps.weight"), &[E, NF, NE], r.vec(E * NF * NE, g(E, 2.5), 0.0));
            add(&p("ffn_up_exps.weight"), &[E, NF, NE], r.vec(E * NF * NE, g(E, 2.0), 0.0));
            add(&p("ffn_down_exps.weight"), &[NF, E, NE], r.vec(NF * E * NE, g(NF, 2.0), 0.0));
            add(&p("ffn_gate_shexp.weight"), &[E, NSH], r.vec(E * NSH, g(E, 2.5), 0.0));
            add(&p("ffn_up_shexp.weight"), &[E, NSH], r.vec(E * NSH, g(E, 2.0), 0.0));
            add(&p("ffn_down_shexp.weight"), &[NSH, E], r.vec(NSH * E, g(NSH, 2.0), 0.0));
        }
    }
    t
}

/// GPT-2 byte table (token id = byte value) + `<role>` (256), `</role>` (257), `<|role_end|>` (258).
fn vocab() -> (Vec<String>, Vec<i64>) {
    let mut tokens: Vec<String> = Vec::new();
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable { char::from_u32(b).unwrap().to_string() } else { String::new() });
    }
    let mut n = 0u32;
    for slot in tokens.iter_mut() {
        if slot.is_empty() {
            *slot = char::from_u32(256 + n).unwrap().to_string();
            n += 1;
        }
    }
    let mut types = vec![1i64; 256];
    for t in ["<role>", "</role>", "<|role_end|>"] {
        tokens.push(t.to_string());
        types.push(3);
    }
    (tokens, types)
}

fn mini_gguf(w: &[Tn]) -> crate::native::gguf::Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let (tokens, types) = vocab();
    let u = |b: &mut GgufBuilder, k: &str, v: usize| b.set(&format!("bailingmoe3.{k}"), Value::U(v as u64));
    b.set("general.architecture", Value::S("bailingmoe3".into()));
    u(&mut b, "block_count", N_LAYER);
    u(&mut b, "context_length", 4096);
    u(&mut b, "embedding_length", E);
    u(&mut b, "feed_forward_length", N_FF);
    u(&mut b, "attention.head_count", H);
    b.set("bailingmoe3.attention.head_count_kv", Value::A(KV_HEADS.iter().map(|&x| Value::U(x as u64)).collect()));
    u(&mut b, "attention.q_lora_rank", Q_LORA);
    u(&mut b, "attention.kv_lora_rank", RANK);
    u(&mut b, "attention.key_length_mla", QH);
    u(&mut b, "attention.value_length_mla", VH);
    u(&mut b, "rope.dimension_count", ROPE);
    u(&mut b, "kda.head_dim", S);
    u(&mut b, "ssm.conv_kernel", D_CONV);
    u(&mut b, "leading_dense_block_count", N_DENSE);
    u(&mut b, "expert_count", NE);
    u(&mut b, "expert_used_count", USED);
    u(&mut b, "expert_group_count", GROUPS);
    u(&mut b, "expert_group_used_count", G_USED);
    u(&mut b, "expert_gating_func", 2);
    u(&mut b, "expert_feed_forward_length", NF);
    u(&mut b, "expert_shared_feed_forward_length", NSH);
    u(&mut b, "expert_shared_count", 1);
    b.set("bailingmoe3.expert_weights_scale", Value::F(WSCALE));
    b.set("bailingmoe3.expert_weights_norm", Value::B(true));
    b.set("bailingmoe3.kda.gate_lower_bound", Value::F(LB));
    b.set("bailingmoe3.rope.freq_base", Value::F(THETA));
    b.set("bailingmoe3.attention.layer_norm_rms_epsilon", Value::F(EPS));
    b.set("tokenizer.ggml.model", Value::S("gpt2".into()));
    b.set("tokenizer.ggml.pre", Value::S("bailingmoe2".into()));
    b.set("tokenizer.ggml.tokens", Value::A(tokens.into_iter().map(Value::S).collect()));
    b.set("tokenizer.ggml.token_type", Value::A(types.into_iter().map(Value::I).collect()));
    b.set("tokenizer.ggml.merges", Value::A(Vec::new()));
    b.set("tokenizer.ggml.eos_token_id", Value::U(258));
    b.set("tokenizer.ggml.add_bos_token", Value::B(false));
    b.set("tokenizer.chat_template", Value::S(TEMPLATE.into()));
    for (name, dims, v) in w {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.add_tensor(name, dims, Dtype::F32, &bytes).unwrap();
    }
    b.finish()
}

fn mini_model(seed: u64) -> (Model, Vec<Tn>) {
    let w = make_weights(seed);
    let m = Model::from_gguf(mini_gguf(&w), false).expect("load the synthetic bailingmoe3");
    (m, w)
}

// ---------------------------------------------------------------------------------------------- the f64 reference

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ss = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ss + EPS).sqrt();
    x.iter().zip(w).map(|(a, b)| a * inv * *b as f64).collect()
}

/// `w` is `rows x x.len()` row-major.
fn mv(w: &[f32], x: &[f64]) -> Vec<f64> {
    w.chunks_exact(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

fn swiglu(wg: &[f32], wu: &[f32], wd: &[f32], x: &[f64]) -> Vec<f64> {
    let (g, u) = (mv(wg, x), mv(wu, x));
    let a: Vec<f64> = g.iter().zip(&u).map(|(g, u)| g * sig(*g) * u).collect();
    mv(wd, &a)
}

fn rot(v: &mut [f64], pos: usize) {
    for k in 0..v.len() / 2 {
        let ang = pos as f64 * THETA.powf(-(2.0 * k as f64) / v.len() as f64);
        let (a, b) = (v[2 * k], v[2 * k + 1]);
        v[2 * k] = a * ang.cos() - b * ang.sin();
        v[2 * k + 1] = a * ang.sin() + b * ang.cos();
    }
}

fn ref_route(logits: &[f64], bias: &[f32]) -> Vec<(usize, f64)> {
    let probs: Vec<f64> = logits.iter().map(|&x| sig(x)).collect();
    let sel: Vec<f64> = probs.iter().zip(bias).map(|(p, b)| p + *b as f64).collect();
    let per = NE / GROUPS;
    let mut gs: Vec<(usize, f64)> = (0..GROUPS)
        .map(|g| {
            let mut v = sel[g * per..(g + 1) * per].to_vec();
            v.sort_by(|a, b| b.partial_cmp(a).unwrap());
            (g, v[0] + v[1])
        })
        .collect();
    gs.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
    let keep: Vec<usize> = gs[..G_USED].iter().map(|x| x.0).collect();
    let mut order: Vec<usize> = (0..NE).filter(|e| keep.contains(&(e / per))).collect();
    order.sort_by(|&a, &b| sel[b].partial_cmp(&sel[a]).unwrap());
    order.truncate(USED);
    let z: f64 = order.iter().map(|&e| probs[e]).sum();
    order.into_iter().map(|e| (e, probs[e] / z * WSCALE)).collect()
}

struct KdaRef {
    /// the projected q, k, v of the last three positions (zeros before the start)
    hist: [Vec<Vec<f64>>; 3],
    m: Vec<f64>,
}

/// Logits after the last token.
fn ref_logits(w: &[Tn], toks: &[u32]) -> Vec<f64> {
    let get: HashMap<&str, &Vec<f32>> = w.iter().map(|(n, _, v)| (n.as_str(), v)).collect();
    let g = |n: String| -> &Vec<f32> { get[n.as_str()] };
    let zero3 = || vec![vec![0f64; HS]; D_CONV - 1];
    let mut kda: Vec<KdaRef> = (0..N_LAYER).map(|_| KdaRef { hist: [zero3(), zero3(), zero3()], m: vec![0f64; H * S * S] }).collect();
    // per MLA layer and position: (latent, rotated key)
    let mut cache: Vec<Vec<(Vec<f64>, Vec<f64>)>> = vec![Vec::new(); N_LAYER];
    let mut last = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let mut x: Vec<f64> = get["token_embd.weight"][tok as usize * E..(tok as usize + 1) * E].iter().map(|v| *v as f64).collect();
        for l in 0..N_LAYER {
            let p = |s: &str| format!("blk.{l}.{s}");
            let a = rms(&x, g(p("attn_norm.weight")));
            let y = if KV_HEADS[l] == 0 {
                let st = &mut kda[l];
                let mut qkv: Vec<Vec<f64>> = Vec::new();
                for (i, n) in ["q", "k", "v"].iter().enumerate() {
                    let proj = mv(g(p(&format!("attn_{n}.weight"))), &a);
                    let taps = g(p(&format!("ssm_conv1d_{n}.weight")));
                    let mut o = vec![0f64; HS];
                    for c in 0..HS {
                        let mut acc = 0.0;
                        for j in 0..D_CONV {
                            let inp = if j + 1 == D_CONV { proj[c] } else { st.hist[i][j][c] };
                            acc += taps[c * D_CONV + j] as f64 * inp;
                        }
                        o[c] = acc * sig(acc);
                    }
                    st.hist[i].remove(0);
                    st.hist[i].push(proj);
                    qkv.push(o);
                }
                let fa = mv(g(p("ssm_f_a.weight")), &a);
                let beta: Vec<f64> = mv(g(p("ssm_beta.weight")), &a).into_iter().map(sig).collect();
                let gate_out: Vec<f64> = mv(g(p("ssm_g_a.weight")), &a).into_iter().map(sig).collect();
                let mut o = vec![0f64; HS];
                for h in 0..H {
                    let norm = |v: &[f64]| {
                        let ss: f64 = v.iter().map(|x| x * x).sum();
                        v.iter().map(|x| x / (ss + EPS).sqrt()).collect::<Vec<f64>>()
                    };
                    let q = norm(&qkv[0][h * S..(h + 1) * S]);
                    let k = norm(&qkv[1][h * S..(h + 1) * S]);
                    let v = &qkv[2][h * S..(h + 1) * S];
                    let decay: Vec<f64> = (0..S)
                        .map(|i| {
                            let z = fa[h * S + i] + g(p("ssm_dt.bias"))[h * S + i] as f64;
                            (LB * sig(z * g(p("ssm_a"))[h] as f64)).exp()
                        })
                        .collect();
                    let m = &mut st.m[h * S * S..(h + 1) * S * S];
                    let mut out = vec![0f64; S];
                    for j in 0..S {
                        let row = &mut m[j * S..(j + 1) * S];
                        row.iter_mut().zip(&decay).for_each(|(x, d)| *x *= d);
                        let d = (v[j] - row.iter().zip(&k).map(|(a, b)| a * b).sum::<f64>()) * beta[h];
                        row.iter_mut().zip(&k).for_each(|(x, kk)| *x += d * kk);
                        out[j] = row.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / (S as f64).sqrt();
                    }
                    let n = rms(&out, g(p("ssm_norm.weight")));
                    for i in 0..S {
                        o[h * S + i] = n[i] * gate_out[h * S + i];
                    }
                }
                mv(g(p("attn_output.weight")), &o)
            } else {
                let qa = rms(&mv(g(p("attn_q_a.weight")), &a), g(p("attn_q_a_norm.weight")));
                let q = mv(g(p("attn_q_b.weight")), &qa);
                let kv = mv(g(p("attn_kv_a_mqa.weight")), &a);
                let c = rms(&kv[..RANK], g(p("attn_kv_a_norm.weight")));
                let mut kpe = kv[RANK..].to_vec();
                rot(&mut kpe, pos);
                cache[l].push((c, kpe));
                let gate = mv(g(p("attn_gate.weight")), &a);
                let kb = g(p("attn_k_b.weight"));
                let vb = g(p("attn_v_b.weight"));
                let mut att = vec![0f64; H * VH];
                for h in 0..H {
                    let q_nope = &q[h * QH..h * QH + NOPE];
                    let mut q_pe = q[h * QH + NOPE..(h + 1) * QH].to_vec();
                    rot(&mut q_pe, pos);
                    let sc: Vec<f64> = cache[l]
                        .iter()
                        .map(|(lat, kp)| {
                            let mut s = 0.0;
                            for j in 0..NOPE {
                                let kj: f64 = (0..RANK).map(|c2| kb[(h * RANK + c2) * NOPE + j] as f64 * lat[c2]).sum();
                                s += q_nope[j] * kj;
                            }
                            s += q_pe.iter().zip(kp).map(|(a, b)| a * b).sum::<f64>();
                            s / (QH as f64).sqrt()
                        })
                        .collect();
                    let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                    let z: f64 = ex.iter().sum();
                    for r in 0..VH {
                        let mut o = 0.0;
                        for (t, (lat, _)) in cache[l].iter().enumerate() {
                            let v: f64 = (0..RANK).map(|c2| vb[(h * VH + r) * RANK + c2] as f64 * lat[c2]).sum();
                            o += ex[t] / z * v;
                        }
                        att[h * VH + r] = o * sig(gate[h]);
                    }
                }
                mv(g(p("attn_output.weight")), &att)
            };
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
            let m = rms(&x, g(p("ffn_norm.weight")));
            let ffn = if l < N_DENSE {
                swiglu(g(p("ffn_gate.weight")), g(p("ffn_up.weight")), g(p("ffn_down.weight")), &m)
            } else {
                let logits = mv(g(p("ffn_gate_inp.weight")), &m);
                let mut out = swiglu(g(p("ffn_gate_shexp.weight")), g(p("ffn_up_shexp.weight")), g(p("ffn_down_shexp.weight")), &m);
                for (i, wgt) in ref_route(&logits, g(p("exp_probs_b.bias"))) {
                    let (gw, uw, dw) = (g(p("ffn_gate_exps.weight")), g(p("ffn_up_exps.weight")), g(p("ffn_down_exps.weight")));
                    let o = swiglu(&gw[i * NF * E..(i + 1) * NF * E], &uw[i * NF * E..(i + 1) * NF * E], &dw[i * E * NF..(i + 1) * E * NF], &m);
                    out.iter_mut().zip(&o).for_each(|(a, b)| *a += wgt * b);
                }
                out
            };
            x.iter_mut().zip(&ffn).for_each(|(a, b)| *a += b);
        }
        if pos + 1 == toks.len() {
            last = mv(&get["output.weight"][..], &rms(&x, &get["output_norm.weight"][..]));
        }
    }
    last
}

// ---------------------------------------------------------------------------------------------- helpers

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
}

fn run_seq(m: &Model, t: &[u32]) -> Session {
    let mut s = m.new_session(64);
    for (i, &x) in t.iter().enumerate() {
        m.forward(&mut s, x, i, i + 1 == t.len());
    }
    s
}

fn run_chunks(m: &Model, t: &[u32], chunks: &[usize]) -> Session {
    let mut s = m.new_session(64);
    let mut i = 0;
    for &c in chunks {
        let end = (i + c).min(t.len());
        m.forward_batch(&mut s, &t[i..end], i, end == t.len());
        i = end;
    }
    assert_eq!(i, t.len());
    s
}

fn diff(a: &[f32], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max)
}

fn max_abs(v: &[f64]) -> f64 {
    v.iter().fold(0.0f64, |a, x| a.max(x.abs()))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

/// Largest error of the clean engine, as a share of the largest logit (only the f16 MLA cache separates it from f64).
const TOL: f64 = 0.02;

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn the_loader_reads_the_layer_mix() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, w) = mini_model(3);
    let b = m.bl3.as_ref().expect("the bailingmoe3 arm");
    let kinds: Vec<bool> = b.layers.iter().map(|l| matches!(l.mixer, Mixer::Kda(_))).collect();
    assert_eq!(kinds, [true, false, true, false]);
    assert!(matches!(b.layers[0].ffn, Ffn::Dense { .. }) && matches!(b.layers[1].ffn, Ffn::Moe { .. }));
    assert_eq!(b.groups, Groups { count: GROUPS, used: G_USED });
    assert!(!m.supports_kv_q8() && !m.spec_supported());
    // only the two MLA layers keep a cache, latent + rope key; the two KDA layers a recurrent state
    let s = m.new_session(64);
    assert_eq!(s.kv_bytes(), 2 * 64 * (RANK + ROPE) * 2);
    let state = 2 * (H * S * S + 3 * HS * (D_CONV - 1)) * 4;
    assert_eq!(b.state_bytes(), state);
    assert_eq!(s.rec.as_ref().unwrap().bytes().len(), state);
    // the memory plan reads the same figures from the header
    let a = crate::fit::arch_from_gguf(&mini_gguf(&w)).expect("the fit plan knows bailingmoe3");
    assert_eq!((a.mla_latent, a.kv_full, a.state_bytes), (2 * (RANK + ROPE) as u64, 2 * (RANK + ROPE) as u64, state as u64));
    assert!(a.unsupported.is_none());
}

#[test]
fn engine_matches_the_f64_reference_and_batch_equals_sequential() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for (seed, n) in [(7u64, 14usize), (11, 9), (23, 12)] {
        let (m, w) = mini_model(seed);
        let t = toks(n, seed as u32);
        let want = ref_logits(&w, &t);
        let mx = max_abs(&want);
        let one = run_seq(&m, &t);
        let d = diff(&one.logits, &want);
        eprintln!("seed {seed}: max |logit| {mx:.3}, error {d:.5}");
        assert!(d < TOL * mx, "far from the reference: {d} (max logit {mx})");
        for chunks in [vec![n], vec![5, n - 5], vec![1, 3, n - 4]] {
            let batch = run_chunks(&m, &t, &chunks);
            assert!(bits(&batch.logits) == bits(&one.logits), "batch {chunks:?} differs from token by token");
            assert!(batch.kv().0 == one.kv().0, "MLA cache bytes differ for {chunks:?}");
            assert!(batch.rec.as_ref().unwrap().bytes() == one.rec.as_ref().unwrap().bytes(), "recurrent state differs for {chunks:?}");
        }
    }
}

/// A rewind goes to a snapshot of the checkpoint ring and gives what a fresh session gives.
#[test]
fn a_cut_session_continues_like_a_fresh_one() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(31);
    let first = toks(18, 2);
    let mut s = m.new_session(64);
    s.rec.as_mut().unwrap().set_ring(4, 8);
    let mut i = 0;
    while i < first.len() {
        let end = s.rec.as_ref().unwrap().cap_batch(i, (i + 7).min(first.len()));
        m.forward_batch(&mut s, &first[i..end], i, end == first.len());
        s.tokens.extend_from_slice(&first[i..end]);
        i = end;
        s.rec.as_mut().unwrap().mark(first.len() - 1);
    }
    let mut prompt = first[..10].to_vec();
    prompt.extend([(first[10] + 1) % 256, 17, 70, 123]);
    let kept = s.rec.as_mut().unwrap().resume(10);
    assert_eq!(kept, 8);
    s.tokens.truncate(kept);
    m.forward_batch(&mut s, &prompt[kept..], kept, true);
    let fresh = run_seq(&m, &prompt);
    assert!(bits(&s.logits) == bits(&fresh.logits), "logits after a cut differ from a fresh session");
    assert!(s.rec.as_ref().unwrap().bytes() == fresh.rec.as_ref().unwrap().bytes());
}

/// Selection with expert groups, by hand: 8 experts in 4 groups, 2 groups and 2 experts used.
#[test]
fn the_group_router_by_hand() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let logits = [2.0f32, -9.0, 1.5, 1.4, 1.45, 1.45, -9.0, -9.0];
    let p = |x: f32| 1.0f32 / (1.0 + (-x).exp());
    let groups = Groups { count: 4, used: 2 };
    // sums of the two best per group: 0.881, 1.61976, 1.62000, 0: groups 1 and 2, so the single best expert (0) is NOT used
    let r = group_route(&logits, &[0.0; 8], groups, 2, true, 2.5);
    assert_eq!(r.iter().map(|x| x.0).collect::<Vec<_>>(), [2, 4]);
    let (a, b) = (p(1.5), p(1.45));
    assert!((r[0].1 - 2.5 * a / (a + b)).abs() < 1e-5 && (r[1].1 - 2.5 * b / (a + b)).abs() < 1e-5, "{r:?}");
    // the bias decides who is picked, not the weight
    let mut bias = [0.0f32; 8];
    bias[3] = 0.1;
    let r = group_route(&logits, &bias, groups, 1, false, 1.0);
    assert_eq!(r.len(), 1);
    assert_eq!(r[0].0, 3);
    assert!((r[0].1 - p(1.4)).abs() < 1e-6);
}

/// Principle 3: every planted defect must push the engine away from the reference (11, 12, 13, 18 are router defects: the hand test
/// above must see them too).
#[test]
fn planted_bugs_are_caught_by_the_reference() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let names = [
        (1, "sign of the gate factor ssm_a flipped"),
        (2, "gate lower bound ignored"),
        (3, "convolution history not carried"),
        (4, "recurrent state reset at every call"),
        (5, "output gate missing"),
        (6, "ssm_norm weight ignored"),
        (7, "beta ignored"),
        (8, "MLA head gate skipped"),
        (9, "MLA head gate reads a wrong input"),
        (10, "query low-rank norm skipped"),
        (12, "expert weight scale ignored"),
        (13, "expert weights not normalised"),
        (14, "shared expert dropped"),
        (15, "no rope on the query"),
        (16, "convolution taps reversed"),
        (17, "keys not L2-normalised"),
    ];
    let cases: Vec<(Model, Vec<f64>, Vec<u32>)> = [(7u64, 14usize), (23, 12)]
        .iter()
        .map(|&(seed, n)| {
            let (m, w) = mini_model(seed);
            let t = toks(n, seed as u32);
            let want = ref_logits(&w, &t);
            (m, want, t)
        })
        .collect();
    let mut missed = Vec::new();
    for (id, what) in names {
        let seen = cases.iter().any(|(m, want, t)| {
            let clean = diff(&run_seq(m, t).logits, want);
            PLANT.store(id, Relaxed);
            let bad = diff(&run_seq(m, t).logits, want);
            PLANT.store(0, Relaxed);
            eprintln!("defect {id} ({what}): {bad:.4} vs clean {clean:.5} (max logit {:.3})", max_abs(want));
            bad > (4.0 * clean).max(0.005 * max_abs(want))
        });
        if !seen {
            missed.push(what);
        }
    }
    assert!(missed.is_empty(), "defects NOT detected: {missed:?}");
    // the router defects, on the hand case
    let logits = [2.0f32, -9.0, 1.5, 1.4, 1.45, 1.45, -9.0, -9.0];
    let route = || group_route(&logits, &[0.0; 8], Groups { count: 4, used: 2 }, 2, true, 2.5);
    let clean = route();
    for id in [11, 12, 13, 18] {
        PLANT.store(id, Relaxed);
        let got = route();
        PLANT.store(0, Relaxed);
        assert!(got != clean, "router defect {id} was not caught");
    }
}

/// The chat format of the file's template, byte vocabulary (token id = byte): no BOS, thinking on and off, history, tool results.
#[test]
fn the_chat_prompt_follows_the_template() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(3);
    let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
    // R = <role>, C = </role>, X = <|role_end|>, written here as control characters that no message contains
    let ids = |text: &str| -> Vec<u32> {
        text.bytes()
            .map(|b| match b {
                1 => 256,
                2 => 257,
                3 => 258,
                b => b as u32,
            })
            .collect()
    };
    let msgs = [msg("system", "S"), msg("user", "<role>q"), msg("assistant", "<think>\nr\n</think>\n\na"), msg("user", "u2")];
    let want = "\u{1}SYSTEM\u{2}S\ndetailed thinking on\u{3}\u{1}HUMAN\u{2}<role>q\u{3}\u{1}ASSISTANT\u{2}\n<think>r</think>a\u{3}\u{1}HUMAN\u{2}u2\u{3}\u{1}ASSISTANT\u{2}\n<think>";
    assert_eq!(m.tok.chat_prompt_think(&msgs, None, true), ids(want));
    let want_off = "\u{1}SYSTEM\u{2}detailed thinking off\u{3}\u{1}HUMAN\u{2}q\u{3}\u{1}ASSISTANT\u{2}\n<think></think>";
    assert_eq!(m.tok.chat_prompt_think(&[msg("user", "q")], None, false), ids(want_off));
    let own = [msg("system", "detailed thinking off"), msg("user", "q"), msg("assistant", "a"), msg("tool", "t1"), msg("tool", "t2")];
    let want_tool = "\u{1}SYSTEM\u{2}detailed thinking off\u{3}\u{1}HUMAN\u{2}q\u{3}\u{1}ASSISTANT\u{2}\n<think></think>a\u{3}\u{1}OBSERVATION\u{2}\n<tool_response>\nt1\n</tool_response>\n<tool_response>\nt2\n</tool_response>\u{3}\u{1}ASSISTANT\u{2}\n<think>";
    assert_eq!(m.tok.chat_prompt_think(&own, None, true), ids(want_tool));
}
