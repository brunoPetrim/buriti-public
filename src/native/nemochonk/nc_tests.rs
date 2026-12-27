//! Mistral 5 Nano (`nemochonk`) in the own engine against an independent f64 reference on a synthetic model (no model file needed). The reference is written
//! again here, one token at a time, from the formulas: the convolution looks back at the list of every earlier input, the state is a plain matrix, the router
//! and the choice of positions are written again. All tensors are F32, so the engine is exact up to the f16 KV cache. A synthetic model proves the arithmetic
//! as read, NOT the reading of the sources.
//!
//! Five layers, one of each shape: delta product + dense block, delta product alone, attention + MoE, delta product + MoE, attention alone.

use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::native::gguf::{GgufBuilder, Value};
use crate::native::nemochonk::{LOCK, PLANT};

const NL: usize = 5;
/// (attention?, dense width, expert width)
const LAYERS: [(bool, usize, usize); NL] = [(false, 40, 0), (false, 0, 0), (true, 0, 24), (false, 0, 24), (true, 0, 0)];
const E: usize = 32;
const H: usize = 3;
const DK: usize = 16;
const DV: usize = 8;
const KC: usize = 4;
const CH: usize = H * (DK + 3 * (DK + DV));
const NH: usize = 4;
const HD: usize = 8;
const IH: usize = 2;
const ID: usize = 8;
const TOPK: usize = 6;
const NE: usize = 7;
const USED: usize = 3;
const LAT: usize = 12;
const WSCALE: f64 = 3.16;
const EPS: f64 = 1e-5;
const LN_EPS: f64 = 1e-6;
/// The template of the published files (llama.cpp `models/templates`, MIT; see NOTICE).
const TEMPLATE: &str = include_str!("template.jinja");
const CONTROL: [&str; 11] = ["<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", "[/MODEL_SETTINGS]", "[THINK]", "[/THINK]"];
const N_VOCAB: usize = 256 + CONTROL.len();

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
    let mut add = |name: String, dims: &[usize], scale: f32, offset: f32| {
        let v = r.vec(dims.iter().product(), scale, offset);
        t.push((name, dims.to_vec(), v));
    };
    add("token_embd.weight".into(), &[E, N_VOCAB], 1.0, 0.0);
    add("output.weight".into(), &[E, N_VOCAB], g(E, 3.0), 0.0);
    add("output_norm.weight".into(), &[E], 0.2, 1.0);
    add("hc_head_read.weight".into(), &[3], 0.4, 0.6);
    for (l, &(att, ff, fe)) in LAYERS.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        let mut parts = vec!["attn"];
        if ff + fe > 0 {
            parts.push("ffn");
        }
        for part in parts {
            add(p(&format!("{part}_norm.weight")), &[E], 0.2, 1.0);
            add(p(&format!("hc_{part}_read.weight")), &[3], 0.4, 0.6);
            add(p(&format!("hc_{part}_write.weight")), &[3], 0.7, 1.0);
            // the published files only have a diagonal; the graph of llama.cpp allows a full matrix, so the test uses one
            add(p(&format!("hc_{part}_mix.weight")), &[3, 3], 0.4, 0.3);
        }
        if att {
            add(p("attn_q.weight"), &[E, NH * HD], g(E, 6.0), 0.0);
            add(p("attn_k.weight"), &[E, HD], g(E, 6.0), 0.0);
            add(p("attn_v.weight"), &[E, HD], g(E, 3.0), 0.0);
            add(p("attn_output.weight"), &[NH * HD, E], g(NH * HD, 4.0), 0.0);
            add(p("indexer.attn_q_b.weight"), &[E, IH * ID], g(E, 3.0), 0.0);
            add(p("indexer.attn_k.weight"), &[E, ID], g(E, 3.0), 0.0);
            add(p("indexer.proj.weight"), &[E, IH], g(E, 3.0), 0.0);
            add(p("indexer.q_norm.weight"), &[E], 0.3, 1.0);
            add(p("indexer.q_norm.bias"), &[E], 0.5, 0.0);
            add(p("indexer.k_norm.weight"), &[ID], 0.3, 1.0);
            add(p("indexer.k_norm.bias"), &[ID], 0.5, 0.0);
        } else {
            add(p("attn_q.weight"), &[E, H * DK], g(E, 2.5), 0.0);
            add(p("attn_k.weight"), &[E, H * DK * 3], g(E, 2.5), 0.0);
            add(p("attn_v.weight"), &[E, H * DV * 3], g(E, 2.5), 0.0);
            add(p("attn_output.weight"), &[H * DV, E], g(H * DV, 3.0), 0.0);
            add(p("attn_gate.weight"), &[E, H * DV], g(E, 2.5), 0.0);
            add(p("ssm_conv1d.weight"), &[KC, CH], 0.8, 0.0);
            add(p("ssm_alpha.weight"), &[E, H], g(E, 2.0), 0.0);
            add(p("ssm_beta.weight"), &[E, H * 3], g(E, 3.0), 0.0);
            add(p("ssm_a.weight"), &[H], 0.4, -0.8);
            add(p("ssm_dt.bias"), &[H], 0.8, -1.5);
            add(p("ssm_norm.weight"), &[H * DV], 0.2, 1.0);
        }
        if ff > 0 {
            add(p("ffn_up.weight"), &[E, ff], g(E, 2.5), 0.0);
            add(p("ffn_down.weight"), &[ff, E], g(ff, 2.5), 0.0);
        }
        if fe > 0 {
            add(p("hc_moe_read.weight"), &[3], 0.4, 0.6);
            add(p("ffn_pre_exp_norm.weight"), &[E], 0.2, 1.0);
            add(p("ffn_routed_norm.weight"), &[LAT], 0.2, 1.0);
            add(p("ffn_gate_inp.weight"), &[E, NE], g(E, 4.0), 0.0);
            add(p("exp_probs_b.bias"), &[NE], 0.3, 0.0);
            add(p("ffn_latent_down.weight"), &[E, LAT], g(E, 3.0), 0.0);
            add(p("ffn_latent_up.weight"), &[LAT, E], g(LAT, 3.0), 0.0);
            add(p("ffn_up_exps.weight"), &[LAT, fe, NE], g(LAT, 2.5), 0.0);
            add(p("ffn_down_exps.weight"), &[fe, LAT, NE], g(fe, 2.5), 0.0);
            add(p("ffn_up_shexp.weight"), &[E, fe], g(E, 2.5), 0.0);
            add(p("ffn_down_shexp.weight"), &[fe, E], g(fe, 2.5), 0.0);
        }
    }
    t
}

/// GPT-2 byte table (token id = byte value), then the control tokens.
fn vocab() -> (Vec<String>, Vec<i64>) {
    let mut n = 0u32;
    let mut tokens: Vec<String> = (0..=255u32)
        .map(|b| {
            let c = if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                b
            } else {
                n += 1;
                255 + n
            };
            char::from_u32(c).unwrap().to_string()
        })
        .collect();
    tokens.extend(CONTROL.iter().map(|s| s.to_string()));
    let types = (0..N_VOCAB).map(|i| if i < 256 { 1 } else { 3 }).collect();
    (tokens, types)
}

fn id_of(s: &str) -> u32 {
    256 + CONTROL.iter().position(|c| *c == s).unwrap() as u32
}

/// `space`: where the correction bias of the router goes; `decay_min`: lower limit of the decay exponent (0 = the key is absent).
fn gguf_with(w: &[Tn], space: &str, decay_min: f64, over: &[(&str, Value)], drop: &[&str]) -> crate::native::gguf::Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let (tokens, types) = vocab();
    let k = |s: &str| format!("nemochonk.{s}");
    let arr = |f: &dyn Fn(&(bool, usize, usize)) -> usize| Value::A(LAYERS.iter().map(|l| Value::U(f(l) as u64)).collect());
    b.set("general.architecture", Value::S("nemochonk".into()));
    for (key, v) in [
        ("block_count", NL),
        ("context_length", 4096),
        ("embedding_length", E),
        ("attention.head_count", NH),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
        ("expert_count", NE),
        ("expert_used_count", USED),
        ("expert_shared_count", 1),
        ("expert_gating_func", 2),
        ("moe_latent_size", LAT),
        ("attention.indexer.head_count", IH),
        ("attention.indexer.key_length", ID),
        ("attention.indexer.top_k", TOPK),
        ("ssm.conv_kernel", KC),
        ("ssm.group_count", H),
        ("ssm.state_size", DK),
        ("ssm.time_step_rank", H),
        ("ssm.inner_size", H * DV),
        ("hyper_connection.count", 3),
    ] {
        b.set(&k(key), Value::U(v as u64));
    }
    b.set(&k("attention.head_count_kv"), arr(&|l| l.0 as usize));
    b.set(&k("feed_forward_length"), arr(&|l| l.1));
    b.set(&k("expert_feed_forward_length"), arr(&|l| l.2));
    b.set(&k("attention.layer_norm_rms_epsilon"), Value::F(EPS));
    b.set(&k("attention.layer_norm_epsilon"), Value::F(LN_EPS));
    b.set(&k("expert_weights_scale"), Value::F(WSCALE));
    b.set(&k("expert_weights_norm"), Value::B(true));
    b.set(&k("router_bias_space"), Value::S(space.into()));
    if decay_min != 0.0 {
        b.set(&k("ssm.decay_min"), Value::F(decay_min));
    }
    b.set("tokenizer.ggml.model", Value::S("gpt2".into()));
    b.set("tokenizer.ggml.pre", Value::S("tekken-num3".into()));
    b.set("tokenizer.ggml.tokens", Value::A(tokens.into_iter().map(Value::S).collect()));
    b.set("tokenizer.ggml.token_type", Value::A(types.into_iter().map(Value::I).collect()));
    b.set("tokenizer.ggml.merges", Value::A(Vec::new()));
    b.set("tokenizer.ggml.bos_token_id", Value::U(id_of("<s>") as u64));
    b.set("tokenizer.ggml.eos_token_id", Value::U(id_of("</s>") as u64));
    b.set("tokenizer.ggml.add_bos_token", Value::B(true));
    b.set("tokenizer.chat_template", Value::S(TEMPLATE.replace('\r', "")));
    for (key, v) in over {
        b.set(&k(key), v.clone());
    }
    for (name, dims, v) in w.iter().filter(|t| !drop.contains(&t.0.as_str())) {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.add_tensor(name, dims, Dtype::F32, &bytes).unwrap();
    }
    b.finish()
}

fn mini(seed: u64, space: &str, decay_min: f64) -> (Model, Vec<Tn>) {
    let w = make_weights(seed);
    let m = Model::from_gguf(gguf_with(&w, space, decay_min, &[], &[]), false).expect("load the synthetic nemochonk");
    (m, w)
}

// ---------------------------------------------------------------------------------------------- the f64 reference

fn mv(w: &[f32], x: &[f64]) -> Vec<f64> {
    w.chunks(x.len()).map(|r| r.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}
fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    x.iter().zip(w).map(|(v, w)| v / (ms + EPS).sqrt() * *w as f64).collect()
}
fn lnorm(x: &[f64], w: &[f32], b: &[f32]) -> Vec<f64> {
    let m = x.iter().sum::<f64>() / x.len() as f64;
    let var = x.iter().map(|v| (v - m).powi(2)).sum::<f64>() / x.len() as f64;
    (0..x.len()).map(|i| (x[i] - m) / (var + LN_EPS).sqrt() * w[i] as f64 + b[i] as f64).collect()
}
fn sig(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}
fn unit(v: &[f64]) -> Vec<f64> {
    let n = (v.iter().map(|x| x * x).sum::<f64>() + 1e-6).sqrt();
    v.iter().map(|x| x / n).collect()
}
fn act64(v: Vec<f64>) -> Vec<f64> {
    v.into_iter().map(|x| (16.0 * (x / 16.0).tanh()).max(0.0).powi(2)).collect()
}

/// The logits after the last of `toks`, everything recomputed from the lists of the past.
fn ref_logits(w: &[Tn], toks: &[u32], logit_space: bool, decay_min: f64) -> Vec<f64> {
    let map: HashMap<&str, &[f32]> = w.iter().map(|(n, _, v)| (n.as_str(), v.as_slice())).collect();
    let get = |n: &str| map[n];
    // per layer: raw q|k|v rows of the past, the state, the K/V rows, the indexer keys
    let mut raw: Vec<Vec<Vec<f64>>> = vec![Vec::new(); NL];
    let mut st = vec![vec![vec![vec![0f64; DK]; DV]; H]; NL];
    let mut kv: Vec<Vec<(Vec<f64>, Vec<f64>, Vec<f64>)>> = vec![Vec::new(); NL];
    let mut last = Vec::new();
    for &tok in toks {
        let e: Vec<f64> = get("token_embd.weight")[tok as usize * E..(tok as usize + 1) * E].iter().map(|&x| x as f64).collect();
        let mut s = [e.clone(), e.clone(), e];
        let read = |s: &[Vec<f64>; 3], r: &[f32], norm: &[f32]| -> Vec<f64> { rms(&(0..E).map(|i| (0..3).map(|j| r[j] as f64 * s[j][i]).sum()).collect::<Vec<f64>>(), norm) };
        let write = |s: &mut [Vec<f64>; 3], l: usize, part: &str, u: &[f64]| {
            let (m, wr) = (get(&format!("blk.{l}.hc_{part}_mix.weight")), get(&format!("blk.{l}.hc_{part}_write.weight")));
            let old = s.clone();
            for a in 0..3 {
                for i in 0..E {
                    s[a][i] = (0..3).map(|j| m[a * 3 + j] as f64 * old[j][i]).sum::<f64>() + wr[a] as f64 * u[i];
                }
            }
        };
        for (l, &(att, ff, fe)) in LAYERS.iter().enumerate() {
            let g = |n: &str| get(&format!("blk.{l}.{n}"));
            let x = read(&s, g("hc_attn_read.weight"), g("attn_norm.weight"));
            let early = (fe > 0).then(|| read(&s, g("hc_moe_read.weight"), g("ffn_pre_exp_norm.weight")));
            let y = if att {
                let (q, k, v) = (mv(g("attn_q.weight"), &x), mv(g("attn_k.weight"), &x), mv(g("attn_v.weight"), &x));
                kv[l].push((k, v, lnorm(&mv(g("indexer.attn_k.weight"), &x), g("indexer.k_norm.weight"), g("indexer.k_norm.bias"))));
                let iq = mv(g("indexer.attn_q_b.weight"), &lnorm(&x, g("indexer.q_norm.weight"), g("indexer.q_norm.bias")));
                let iw = mv(g("indexer.proj.weight"), &x);
                let mut order: Vec<(f64, usize)> = kv[l]
                    .iter()
                    .enumerate()
                    .map(|(p, (_, _, ik))| ((0..IH).map(|h| (0..ID).map(|i| iq[h * ID + i] * ik[i]).sum::<f64>().max(0.0) * iw[h] / ((IH * ID) as f64).sqrt()).sum(), p))
                    .collect();
                order.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap().then(a.1.cmp(&b.1)));
                order.truncate(TOPK);
                let mut o = Vec::new();
                for h in 0..NH {
                    let sc: Vec<f64> = order.iter().map(|&(_, p)| (0..HD).map(|i| q[h * HD + i] * kv[l][p].0[i]).sum::<f64>() / (HD as f64).sqrt()).collect();
                    let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                    let z: f64 = sc.iter().map(|x| (x - mx).exp()).sum();
                    o.extend((0..HD).map(|i| order.iter().zip(&sc).map(|(&(_, p), x)| (x - mx).exp() / z * kv[l][p].1[i]).sum::<f64>()));
                }
                mv(g("attn_output.weight"), &o)
            } else {
                let mut row = mv(g("attn_q.weight"), &x);
                row.extend(mv(g("attn_k.weight"), &x));
                row.extend(mv(g("attn_v.weight"), &x));
                raw[l].push(row);
                let taps = g("ssm_conv1d.weight");
                let mixed: Vec<f64> = (0..CH)
                    .map(|c| {
                        let a: f64 = (0..KC).filter(|b| *b < raw[l].len()).map(|b| taps[c * KC + KC - 1 - b] as f64 * raw[l][raw[l].len() - 1 - b][c]).sum();
                        a * sig(a)
                    })
                    .collect();
                let (al, be) = (mv(g("ssm_alpha.weight"), &x), mv(g("ssm_beta.weight"), &x));
                let gate = mv(g("attn_gate.weight"), &x);
                let mut o = Vec::new();
                for h in 0..H {
                    let mut dec = (1.0 + (al[h] + g("ssm_dt.bias")[h] as f64).exp()).ln() * g("ssm_a.weight")[h] as f64;
                    if decay_min < 0.0 {
                        dec = dec.max(decay_min);
                    }
                    let m = &mut st[l][h];
                    m.iter_mut().flatten().for_each(|x| *x *= dec.exp());
                    for r in 0..3 {
                        let k = unit(&mixed[(H + r * H + h) * DK..(H + r * H + h + 1) * DK]);
                        let v = &mixed[4 * H * DK + (r * H + h) * DV..][..DV];
                        for (a, row) in m.iter_mut().enumerate() {
                            let d = sig(be[r * H + h]) * (v[a] - row.iter().zip(&k).map(|(x, y)| x * y).sum::<f64>());
                            row.iter_mut().zip(&k).for_each(|(x, y)| *x += d * y);
                        }
                    }
                    let q = unit(&mixed[h * DK..(h + 1) * DK]);
                    let y: Vec<f64> = (0..DV)
                        .map(|a| m[a].iter().zip(&q).map(|(x, y)| x * y).sum::<f64>() / (DK as f64).sqrt() * gate[h * DV + a] * sig(gate[h * DV + a]))
                        .collect();
                    o.extend(rms(&y, &g("ssm_norm.weight")[h * DV..(h + 1) * DV]));
                }
                mv(g("attn_output.weight"), &o)
            };
            write(&mut s, l, "attn", &y);
            if ff + fe == 0 {
                continue;
            }
            let x = read(&s, g("hc_ffn_read.weight"), g("ffn_norm.weight"));
            let y = match early {
                None => mv(g("ffn_down.weight"), &act64(mv(g("ffn_up.weight"), &x))),
                Some(z) => {
                    let lg = mv(g("ffn_gate_inp.weight"), &z);
                    let b = g("exp_probs_b.bias");
                    let key = |i: usize| if logit_space { lg[i] } else { sig(lg[i]) } + b[i] as f64;
                    let mut ids: Vec<usize> = (0..NE).collect();
                    ids.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap());
                    ids.truncate(USED);
                    let tot: f64 = ids.iter().map(|&i| sig(lg[i])).sum();
                    let lat = mv(g("ffn_latent_down.weight"), &z);
                    let mut sum = vec![0f64; LAT];
                    for i in ids {
                        let h = act64(mv(&g("ffn_up_exps.weight")[i * fe * LAT..(i + 1) * fe * LAT], &lat));
                        for (a, v) in sum.iter_mut().zip(mv(&g("ffn_down_exps.weight")[i * fe * LAT..(i + 1) * fe * LAT], &h)) {
                            *a += v * sig(lg[i]) / tot * WSCALE;
                        }
                    }
                    let mut y = mv(g("ffn_latent_up.weight"), &rms(&sum, g("ffn_routed_norm.weight")));
                    y.iter_mut().zip(mv(g("ffn_down_shexp.weight"), &act64(mv(g("ffn_up_shexp.weight"), &x)))).for_each(|(a, b)| *a += b);
                    y
                }
            };
            write(&mut s, l, "ffn", &y);
        }
        last = mv(get("output.weight"), &read(&s, get("hc_head_read.weight"), get("output_norm.weight")));
    }
    last
}

// ---------------------------------------------------------------------------------------------- helpers

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
}

fn run(m: &Model, t: &[u32], chunks: &[usize]) -> Session {
    let mut s = m.new_session(64);
    let mut i = 0;
    for &c in chunks {
        let end = (i + c).min(t.len());
        if c == 1 {
            m.forward(&mut s, t[i], i, end == t.len());
        } else {
            m.forward_batch(&mut s, &t[i..end], i, end == t.len());
        }
        i = end;
    }
    assert_eq!(i, t.len());
    s
}

fn seq(m: &Model, t: &[u32]) -> Session {
    run(m, t, &vec![1; t.len()])
}

/// Largest error, as a share of the largest logit.
fn err(a: &[f32], b: &[f64]) -> f64 {
    let mx = b.iter().fold(0f64, |a, x| a.max(x.abs()));
    a.iter().zip(b).map(|(x, y)| (*x as f64 - y).abs()).fold(0.0, f64::max) / mx
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

const TOL: f64 = 0.02;

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn a66_the_loader_and_the_memory_plan_agree() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = make_weights(3);
    let m = Model::from_gguf(gguf_with(&w, "score", 0.0, &[], &[]), false).unwrap();
    let n = m.nc.as_ref().expect("the nemochonk arm");
    assert_eq!((0..NL).map(|i| n.has_kv(i)).collect::<Vec<_>>(), [false, false, true, false, true]);
    assert!(!m.supports_kv_q8() && !m.spec_supported() && !m.multi_supported());
    let (mut hs, mut hv) = (m.new_session(8), Vec::new());
    assert!(m.forward_hidden(&mut hs, &[1], 0, &mut hv).is_err(), "no embeddings from this architecture");
    let s = m.new_session(64);
    let state = 3 * (H * DK * DV + CH * (KC - 1)) * 4;
    assert_eq!((n.state_bytes(), s.rec.as_ref().unwrap().bytes().len()), (state, state));
    assert_eq!(s.gidx.iter().map(|g| g.len()).collect::<Vec<_>>(), [0, 0, 64 * ID, 0, 64 * ID]);
    let a = crate::fit::arch_from_gguf(&gguf_with(&w, "score", 0.0, &[], &[])).expect("the memory plan knows nemochonk");
    // per position: K and V as f16 plus the f32 key of the indexer, in the two attention layers
    assert_eq!((a.kv_full, a.state_bytes), ((2 * (2 * HD + 2 * ID)) as u64, state as u64));
    assert!(a.moe && a.unsupported.is_none());
}

#[test]
fn a66_matches_the_f64_reference_and_batch_equals_sequential() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    // 15 tokens: more than twice the 6 positions the indexer keeps
    for (seed, n, space, dmin) in [(7u64, 15usize, "score", 0.0), (11, 5, "score", 0.0), (23, 12, "logit", -0.15)] {
        let (m, w) = mini(seed, space, dmin);
        let t = toks(n, seed as u32);
        let want = ref_logits(&w, &t, space == "logit", dmin);
        let one = seq(&m, &t);
        let d = err(&one.logits, &want);
        eprintln!("seed {seed}: error {d:.6} of the largest logit");
        assert!(d < TOL, "far from the reference: {d}");
        for chunks in [vec![n], vec![4, n - 4], vec![1, 3, n - 4]] {
            let b = run(&m, &t, &chunks);
            assert!(bits(&b.logits) == bits(&one.logits), "batch {chunks:?} differs from token by token");
            assert!(b.kv().0 == one.kv().0 && b.kv().1 == one.kv().1, "KV cache bytes differ for {chunks:?}");
            assert!(b.gidx.iter().zip(&one.gidx).all(|(x, y)| bits(x) == bits(y)), "indexer keys differ for {chunks:?}");
            assert!(b.rec.as_ref().unwrap().bytes() == one.rec.as_ref().unwrap().bytes(), "recurrent state differs for {chunks:?}");
        }
    }
}

/// A rewind goes to a snapshot of the checkpoint ring and gives what a fresh session gives.
#[test]
fn a66_a_cut_session_continues_like_a_fresh_one() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini(31, "score", 0.0);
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
    let fresh = seq(&m, &prompt);
    assert!(bits(&s.logits) == bits(&fresh.logits), "logits after a cut differ from a fresh session");
    assert!(s.rec.as_ref().unwrap().bytes() == fresh.rec.as_ref().unwrap().bytes());
}

/// Principle 3: every planted defect must push the engine away from the reference (17 only shows in a batch).
#[test]
fn a66_planted_defects_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let cases: Vec<_> = [(7u64, 15usize, "score", 0.0), (23, 12, "logit", -0.15)]
        .iter()
        .map(|&(seed, n, space, dmin)| {
            let (m, w) = mini(seed, space, dmin);
            let t = toks(n, seed as u32);
            let want = ref_logits(&w, &t, space == "logit", dmin);
            (m, want, t)
        })
        .collect();
    let mut missed = Vec::new();
    for id in (1..=22u32).filter(|&i| i != 17) {
        let seen = cases.iter().any(|(m, want, t)| {
            let clean = err(&seq(m, t).logits, want);
            PLANT.store(id, Relaxed);
            let bad = err(&seq(m, t).logits, want);
            PLANT.store(0, Relaxed);
            eprintln!("defect {id}: {bad:.5} (clean {clean:.6})");
            bad > (5.0 * clean).max(0.001)
        });
        if !seen {
            missed.push(id);
        }
    }
    assert!(missed.is_empty(), "defects NOT detected: {missed:?}");
    let (m, _, t) = &cases[0];
    let one = seq(m, t);
    PLANT.store(17, Relaxed);
    let batch = run(m, t, &[t.len()]);
    PLANT.store(0, Relaxed);
    assert!(bits(&batch.logits) != bits(&one.logits), "defect 17 was not caught by the batch equality");
}

/// The AVX2 build of the recurrence gives the bytes of the plain one.
#[test]
fn a66_the_two_builds_of_the_recurrence_are_identical() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (dk, dv, n) = (128usize, 64usize, 5usize);
    let mut r = Rng(99);
    let (q, k, v) = (r.vec(n * dk, 0.1, 0.0), r.vec(n * dk * 3, 0.1, 0.0), r.vec(n * dv * 3, 1.0, 0.0));
    let (b, d) = (r.vec(n * 3, 0.4, 0.5), r.vec(n, 0.1, 0.9));
    let s0 = r.vec(dk * dv, 1.0, 0.0);
    let h = HeadIn { q: &q, k: &k, v: &v, beta: &b, decay: &d };
    let (mut s1, mut o1) = (s0.clone(), vec![0f32; n * dv]);
    gdp_rows(dk, dv, n, &mut s1, &h, &mut o1);
    let (mut s2, mut o2) = (s0, vec![0f32; n * dv]);
    gdp_head(dk, dv, n, &mut s2, &h, &mut o2);
    assert!(bits(&s1) == bits(&s2) && bits(&o1) == bits(&o2));
}

/// The published template through the generic path, the `[THINK]` tokens as the think tags of the app, digits in groups of three from the right.
#[test]
fn a66_the_chat_prompt_follows_the_published_template() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini(3, "score", 0.0);
    assert!(m.tok.is_generic_chat());
    let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
    let ids = |parts: &[&str]| -> Vec<u32> { parts.iter().flat_map(|p| if CONTROL.contains(p) { vec![id_of(p)] } else { p.bytes().map(|b| b as u32).collect() }).collect() };
    let set = "{\"reasoning_effort\": \"high\"}";
    let got = m.tok.chat_prompt_think(&[msg("system", "S"), msg("user", "hi")], None, true);
    assert_eq!(got, ids(&["<s>", "[SYSTEM_PROMPT]", "S", "[/SYSTEM_PROMPT]", "[MODEL_SETTINGS]", set, "[/MODEL_SETTINGS]", "[INST]", "hi", "[/INST]"]));
    // an earlier answer with its thinking goes back as the thinking of the template
    let got = m.tok.chat_prompt_think(&[msg("user", "hi"), msg("assistant", "<think>why</think>yes"), msg("user", "ok")], None, true);
    assert_eq!(got, ids(&["<s>", "[MODEL_SETTINGS]", set, "[/MODEL_SETTINGS]", "[INST]", "hi", "[/INST]", "[THINK]", "why", "[/THINK]", "yes", "</s>", "[INST]", "ok", "[/INST]"]));
    assert_eq!(m.tok.token_bytes(id_of("[THINK]")), b"<think>");
    assert_eq!(m.tok.token_bytes(id_of("[/THINK]")), b"</think>");
}

#[test]
fn a66_the_loader_refuses_what_it_does_not_apply() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = make_weights(3);
    let e = |over: &[(&str, Value)], drop: &[&str]| Model::from_gguf(gguf_with(&w, "score", 0.0, over, drop), false).err().expect("the load must be refused");
    assert!(e(&[("hyper_connection.count", Value::U(4))], &[]).contains("hyper_connection.count"));
    assert!(e(&[("expert_gating_func", Value::U(1))], &[]).contains("expert_gating_func"));
    assert!(e(&[("router_bias_space", Value::S("odd".into()))], &[]).contains("router_bias_space"));
    assert!(e(&[("ssm.inner_size", Value::U(25))], &[]).contains("ssm"));
    assert!(e(&[("expert_used_count", Value::U(99))], &[]).contains("experts"));
    assert!(e(&[], &["blk.2.hc_moe_read.weight"]).contains("hc_moe_read"));
    assert!(e(&[], &["blk.1.ssm_beta.weight"]).contains("ssm_beta"));
    let src = include_str!("nc.rs");
    assert!(src.contains(".repack_release(") && !src.contains(".try_repack("), "the loader must release the pages it repacks");
}

/// The cut of a real file (`BURITI_TEST_MODEL`): loads, batch equals token by token, finite logits, and how sparse the experts are.
#[test]
#[ignore]
fn a66_real_cut() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let path = std::env::var("BURITI_TEST_MODEL").expect("BURITI_TEST_MODEL");
    let m = Model::load(std::path::Path::new(&path)).expect("load");
    let text = "The capital of Brazil is a planned city built in 1960, and in 2025 it had 2817381 inhabitants. fn main() { println!(\"hi\"); }";
    let t = m.tok.encode_plain(text);
    eprintln!("RESULT tokens {} {:?}", t.len(), &t[..t.len().min(40)]);
    let t0 = std::time::Instant::now();
    let one = seq_ctx(&m, &t);
    let t1 = std::time::Instant::now();
    let mut b = m.new_session(256);
    m.forward_batch(&mut b, &t, 0, true);
    eprintln!("RESULT token by token {:?}, batch {:?}", t1 - t0, t1.elapsed());
    assert!(one.logits.iter().all(|x| x.is_finite()), "the logits are not finite");
    let mut top: Vec<usize> = (0..one.logits.len()).collect();
    top.sort_by(|&a, &b| one.logits[b].total_cmp(&one.logits[a]));
    eprintln!("RESULT top {:?}", top[..5].iter().map(|&i| (i, one.logits[i])).collect::<Vec<_>>());
    let z = zero_counts();
    eprintln!("RESULT expert activations {}: zero {:.4}, in zero groups of 8 {:.4}, of 32 {:.4}", z[0], z[1] as f64 / z[0] as f64, z[2] as f64 / z[0] as f64, z[3] as f64 / z[0] as f64);
    assert!(bits(&one.logits) == bits(&b.logits), "batch differs from token by token on the real weights");
}

fn seq_ctx(m: &Model, t: &[u32]) -> Session {
    let mut s = m.new_session(256);
    for (i, &x) in t.iter().enumerate() {
        m.forward(&mut s, x, i, i + 1 == t.len());
    }
    s
}
