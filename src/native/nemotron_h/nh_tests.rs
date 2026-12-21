//! Nemotron-H (`nemotron_h_moe`: Mamba-2 + attention + MoE + MLP layers) in the own engine against an independent f64 reference on a synthetic model
//! (no model file needed). The reference is written again here, one token at a time, from the model definition (HF `modeling_nemotron_h` and llama.cpp
//! `nemotron-h.cpp` / `build_mamba2_layer`, read as text): the convolution looks back at the list of every earlier input instead of keeping a history
//! buffer, the SSM is the plain recurrence, the router is written again. All tensors are F32, so the engine is exact up to the f16 KV cache.
//! A synthetic model proves the arithmetic as read, NOT the reading of the sources: no real file was ever run, nothing was compared with llama.cpp.
//!
//! The model has 8 layers: Mamba, MoE, Mamba, attention, Mamba, MoE with a latent vector and a different expert count, MLP, attention with a fused QKV matrix.

use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::native::gguf::{GgufBuilder, Value};
use crate::native::nemotron_h::{LOCK, PLANT};

const NL: usize = 8;
/// `M` Mamba, `O` MoE, `L` MoE with a latent vector, `A` attention, `Q` attention with a fused QKV matrix, `P` MLP
const KINDS: [char; NL] = ['M', 'O', 'M', 'A', 'M', 'L', 'P', 'Q'];
const E: usize = 32;
// Mamba-2
const NHS: usize = 4;
const HP: usize = 4;
const DI: usize = NHS * HP;
const DS: usize = 8;
const NG: usize = 2;
const DK: usize = 4;
const CD: usize = DI + 2 * NG * DS;
const DIP: usize = DI + CD + NHS;
// attention
const NH: usize = 4;
const NKV: usize = 2;
const HD: usize = 8;
const QD: usize = NH * HD;
const KVD: usize = NKV * HD;
// MoE layer 1 (plain) and layer 5 (latent)
const NE1: usize = 8;
const USED1: usize = 2;
const NF1: usize = 8;
const NSH1: usize = 12;
const NE5: usize = 6;
const USED5: usize = 3;
const NF5: usize = 8;
const LAT: usize = 12;
const NSH5: usize = 10;
// MLP
const NFFN: usize = 24;
const WSCALE: f64 = 2.5;
const EPS: f64 = 1e-5;
const N_VOCAB: usize = 260;
const TEMPLATE: &str = "{%- for m in messages %}{{- '<|im_start|>' }}{{- m.role }}{{- '\\n' }}{{- m.content }}{{- '<|im_end|>\\n' }}{%- endfor %}{%- if add_generation_prompt %}{{- '<|im_start|>assistant\\n' }}{%- if enable_thinking %}{{- '<think>\\n' }}{%- else %}{{- '<think></think>' }}{%- endif %}{%- endif %}";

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

/// `(experts, used, ff width, shared width, latent)` of the MoE layer of kind `k`
fn moe_shape(k: char) -> (usize, usize, usize, usize, usize) {
    if k == 'O' {
        (NE1, USED1, NF1, NSH1, 0)
    } else {
        (NE5, USED5, NF5, NSH5, LAT)
    }
}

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
    for (l, &k) in KINDS.iter().enumerate() {
        let p = |s: &str| format!("blk.{l}.{s}");
        add(&p("attn_norm.weight"), &[E], r.vec(E, 0.2, 1.0));
        match k {
            'M' => {
                add(&p("ssm_in.weight"), &[E, DIP], r.vec(E * DIP, g(E, 2.5), 0.0));
                add(&p("ssm_conv1d.weight"), &[DK, CD], r.vec(DK * CD, 0.8, 0.0));
                add(&p("ssm_conv1d.bias"), &[CD], r.vec(CD, 0.3, 0.1));
                add(&p("ssm_dt.bias"), &[NHS], r.vec(NHS, 0.5, -0.4));
                add(&p("ssm_a"), &[1, NHS], r.vec(NHS, 0.4, -1.0));
                add(&p("ssm_d"), &[1, NHS], r.vec(NHS, 0.3, 1.0));
                add(&p("ssm_norm.weight"), &[DI / NG, NG], r.vec(DI, 0.2, 1.0));
                add(&p("ssm_out.weight"), &[DI, E], r.vec(DI * E, g(DI, 3.0), 0.0));
            }
            'A' => {
                add(&p("attn_q.weight"), &[E, QD], r.vec(E * QD, g(E, 6.0), 0.0));
                add(&p("attn_k.weight"), &[E, KVD], r.vec(E * KVD, g(E, 6.0), 0.0));
                add(&p("attn_v.weight"), &[E, KVD], r.vec(E * KVD, g(E, 3.0), 0.0));
                add(&p("attn_output.weight"), &[QD, E], r.vec(QD * E, g(QD, 4.0), 0.0));
            }
            'Q' => {
                add(&p("attn_qkv.weight"), &[E, QD + 2 * KVD], r.vec(E * (QD + 2 * KVD), g(E, 5.0), 0.0));
                add(&p("attn_output.weight"), &[QD, E], r.vec(QD * E, g(QD, 4.0), 0.0));
            }
            'O' | 'L' => {
                let (ne, _, nf, nsh, lat) = moe_shape(k);
                let md = if lat > 0 { lat } else { E };
                add(&p("ffn_gate_inp.weight"), &[E, ne], r.vec(E * ne, g(E, 4.0), 0.0));
                add(&p("exp_probs_b.bias"), &[ne], r.vec(ne, 0.15, 0.0));
                add(&p("ffn_up_exps.weight"), &[md, nf, ne], r.vec(md * nf * ne, g(md, 2.5), 0.0));
                add(&p("ffn_down_exps.weight"), &[nf, md, ne], r.vec(nf * md * ne, g(nf, 2.5), 0.0));
                add(&p("ffn_up_shexp.weight"), &[E, nsh], r.vec(E * nsh, g(E, 2.5), 0.0));
                add(&p("ffn_down_shexp.weight"), &[nsh, E], r.vec(nsh * E, g(nsh, 2.5), 0.0));
                if lat > 0 {
                    add(&p("ffn_latent_down.weight"), &[E, lat], r.vec(E * lat, g(E, 2.0), 0.0));
                    add(&p("ffn_latent_up.weight"), &[lat, E], r.vec(lat * E, g(lat, 2.0), 0.0));
                }
            }
            _ => {
                add(&p("ffn_up.weight"), &[E, NFFN], r.vec(E * NFFN, g(E, 2.5), 0.0));
                add(&p("ffn_down.weight"), &[NFFN, E], r.vec(NFFN * E, g(NFFN, 2.5), 0.0));
            }
        }
    }
    t
}

/// GPT-2 byte table (token id = byte value) + `<|im_start|>` (256), `<|im_end|>` (257), `<think>` (258), `</think>` (259).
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
    for t in ["<|im_start|>", "<|im_end|>", "<think>", "</think>"] {
        tokens.push(t.to_string());
        types.push(3);
    }
    (tokens, types)
}

fn mini_gguf_with(w: &[Tn], gating: u64, extra: &[Tn], drop: &[&str]) -> crate::native::gguf::Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let (tokens, types) = vocab();
    let u = |b: &mut GgufBuilder, k: &str, v: usize| b.set(&format!("nemotron_h_moe.{k}"), Value::U(v as u64));
    let arr = |f: &dyn Fn(char) -> usize| Value::A(KINDS.iter().map(|&k| Value::U(f(k) as u64)).collect());
    b.set("general.architecture", Value::S("nemotron_h_moe".into()));
    u(&mut b, "block_count", NL);
    u(&mut b, "context_length", 4096);
    u(&mut b, "embedding_length", E);
    b.set("nemotron_h_moe.feed_forward_length", arr(&|k| match k {
        'O' => NF1,
        'L' => NF5,
        'P' => NFFN,
        _ => 0,
    }));
    b.set("nemotron_h_moe.attention.head_count", arr(&|k| if matches!(k, 'A' | 'Q') { NH } else { 0 }));
    b.set("nemotron_h_moe.attention.head_count_kv", arr(&|k| if matches!(k, 'A' | 'Q') { NKV } else { 0 }));
    u(&mut b, "attention.key_length", HD);
    b.set("nemotron_h_moe.attention.layer_norm_epsilon", Value::F(EPS));
    b.set("nemotron_h_moe.attention.layer_norm_rms_epsilon", Value::F(EPS));
    u(&mut b, "ssm.conv_kernel", DK);
    u(&mut b, "ssm.inner_size", DI);
    u(&mut b, "ssm.state_size", DS);
    u(&mut b, "ssm.time_step_rank", NHS);
    u(&mut b, "ssm.group_count", NG);
    u(&mut b, "expert_count", NE1);
    b.set("nemotron_h_moe.expert_used_count", arr(&|k| match k {
        'O' => USED1,
        'L' => USED5,
        _ => 0,
    }));
    u(&mut b, "expert_gating_func", gating as usize);
    b.set("nemotron_h_moe.expert_weights_scale", Value::F(WSCALE));
    b.set("nemotron_h_moe.expert_weights_norm", Value::B(true));
    b.set("tokenizer.ggml.model", Value::S("gpt2".into()));
    b.set("tokenizer.ggml.pre", Value::S("pixtral".into()));
    b.set("tokenizer.ggml.tokens", Value::A(tokens.into_iter().map(Value::S).collect()));
    b.set("tokenizer.ggml.token_type", Value::A(types.into_iter().map(Value::I).collect()));
    b.set("tokenizer.ggml.merges", Value::A(Vec::new()));
    b.set("tokenizer.ggml.eos_token_id", Value::U(257));
    b.set("tokenizer.ggml.add_bos_token", Value::B(false));
    b.set("tokenizer.chat_template", Value::S(TEMPLATE.into()));
    for (name, dims, v) in w.iter().chain(extra) {
        if drop.contains(&name.as_str()) {
            continue;
        }
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.add_tensor(name, dims, Dtype::F32, &bytes).unwrap();
    }
    b.finish()
}

fn mini_gguf(w: &[Tn]) -> crate::native::gguf::Gguf {
    mini_gguf_with(w, 2, &[], &[])
}

fn mini_model(seed: u64) -> (Model, Vec<Tn>) {
    let w = make_weights(seed);
    let m = Model::from_gguf(mini_gguf(&w), false).expect("load the synthetic nemotron_h_moe");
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

fn relu2(v: Vec<f64>) -> Vec<f64> {
    v.into_iter().map(|x| x.max(0.0) * x.max(0.0)).collect()
}

/// The sigmoid router, plainly: the bias decides WHO is picked, the weights are the plain sigmoid values of the picked ones, divided by their sum, times the scale.
fn ref_route(logits: &[f64], bias: &[f32], used: usize) -> Vec<(usize, f64)> {
    let probs: Vec<f64> = logits.iter().map(|&x| sig(x)).collect();
    let mut order: Vec<usize> = (0..probs.len()).collect();
    order.sort_by(|&a, &b| (probs[b] + bias[b] as f64).partial_cmp(&(probs[a] + bias[a] as f64)).unwrap().then(a.cmp(&b)));
    order.truncate(used);
    let z: f64 = order.iter().map(|&e| probs[e]).sum();
    order.into_iter().map(|e| (e, probs[e] / z * WSCALE)).collect()
}

struct MambaRef {
    /// the `xBC` projection of every position so far
    xbc: Vec<Vec<f64>>,
    /// SSM state `[head][p][n]`
    s: Vec<f64>,
}

/// Logits after the last token.
fn ref_logits(w: &[Tn], toks: &[u32]) -> Vec<f64> {
    let get: HashMap<&str, &Vec<f32>> = w.iter().map(|(n, _, v)| (n.as_str(), v)).collect();
    let g = |n: String| -> &Vec<f32> { get[n.as_str()] };
    let mut mam: Vec<MambaRef> = (0..NL).map(|_| MambaRef { xbc: Vec::new(), s: vec![0f64; NHS * HP * DS] }).collect();
    let mut kc: Vec<Vec<Vec<f64>>> = vec![Vec::new(); NL];
    let mut vc: Vec<Vec<Vec<f64>>> = vec![Vec::new(); NL];
    let mut last = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let mut x: Vec<f64> = get["token_embd.weight"][tok as usize * E..(tok as usize + 1) * E].iter().map(|v| *v as f64).collect();
        for (l, &k) in KINDS.iter().enumerate() {
            let p = |s: &str| format!("blk.{l}.{s}");
            let a = rms(&x, g(p("attn_norm.weight")));
            let y: Vec<f64> = match k {
                'M' => {
                    let proj = mv(g(p("ssm_in.weight")), &a);
                    let z = &proj[..DI];
                    let dtr = &proj[DI + CD..];
                    let st = &mut mam[l];
                    st.xbc.push(proj[DI..DI + CD].to_vec());
                    let t = st.xbc.len() - 1;
                    let (taps, cb) = (g(p("ssm_conv1d.weight")), g(p("ssm_conv1d.bias")));
                    let mut conv = vec![0f64; CD];
                    for c in 0..CD {
                        let mut acc = cb[c] as f64;
                        for j in 0..DK {
                            let back = DK - 1 - j;
                            if t >= back {
                                acc += taps[c * DK + j] as f64 * st.xbc[t - back][c];
                            }
                        }
                        conv[c] = acc * sig(acc);
                    }
                    let (xs, bs, cs) = (&conv[..DI], &conv[DI..DI + NG * DS], &conv[DI + NG * DS..]);
                    let (an, dn, dtb) = (g(p("ssm_a")), g(p("ssm_d")), g(p("ssm_dt.bias")));
                    let mut y = vec![0f64; DI];
                    for h in 0..NHS {
                        let dt = (1.0 + (dtr[h] + dtb[h] as f64).exp()).ln();
                        let da = (dt * an[h] as f64).exp();
                        let grp = h / (NHS / NG);
                        for pp in 0..HP {
                            let xv = xs[h * HP + pp];
                            let mut acc = 0.0;
                            for n in 0..DS {
                                let idx = (h * HP + pp) * DS + n;
                                st.s[idx] = st.s[idx] * da + dt * bs[grp * DS + n] * xv;
                                acc += st.s[idx] * cs[grp * DS + n];
                            }
                            y[h * HP + pp] = acc + dn[h] as f64 * xv;
                        }
                    }
                    for i in 0..DI {
                        y[i] *= z[i] * sig(z[i]);
                    }
                    let nw = g(p("ssm_norm.weight"));
                    let gs = DI / NG;
                    for gi in 0..NG {
                        let sl = &mut y[gi * gs..(gi + 1) * gs];
                        let inv = 1.0 / (sl.iter().map(|v| v * v).sum::<f64>() / gs as f64 + EPS).sqrt();
                        for (i, v) in sl.iter_mut().enumerate() {
                            *v *= inv * nw[gi * gs + i] as f64;
                        }
                    }
                    mv(g(p("ssm_out.weight")), &y)
                }
                'A' | 'Q' => {
                    let (qw, kw, vw): (&[f32], &[f32], &[f32]) = if k == 'Q' {
                        let f = g(p("attn_qkv.weight")).as_slice();
                        (&f[..QD * E], &f[QD * E..(QD + KVD) * E], &f[(QD + KVD) * E..])
                    } else {
                        (g(p("attn_q.weight")).as_slice(), g(p("attn_k.weight")).as_slice(), g(p("attn_v.weight")).as_slice())
                    };
                    let (q, kk, vv) = (mv(qw, &a), mv(kw, &a), mv(vw, &a));
                    kc[l].push(kk);
                    vc[l].push(vv);
                    let mut att = vec![0f64; QD];
                    for h in 0..NH {
                        let kvh = h / (NH / NKV);
                        let sc: Vec<f64> = kc[l].iter().map(|kr| (0..HD).map(|d| q[h * HD + d] * kr[kvh * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                        let mx = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                        let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                        let zz: f64 = ex.iter().sum();
                        for d in 0..HD {
                            att[h * HD + d] = vc[l].iter().enumerate().map(|(t, vr)| ex[t] / zz * vr[kvh * HD + d]).sum();
                        }
                    }
                    mv(g(p("attn_output.weight")), &att)
                }
                'O' | 'L' => {
                    let (ne, used, nf, _nsh, lat) = moe_shape(k);
                    let md = if lat > 0 { lat } else { E };
                    // the router reads the normed input, never the latent vector
                    let sel = ref_route(&mv(g(p("ffn_gate_inp.weight")), &a), g(p("exp_probs_b.bias")), used);
                    assert!(sel.len() == used && ne >= used);
                    let xin = if lat > 0 { mv(g(p("ffn_latent_down.weight")), &a) } else { a.clone() };
                    let (up, dn) = (g(p("ffn_up_exps.weight")), g(p("ffn_down_exps.weight")));
                    let mut routed = vec![0f64; md];
                    for (e, wgt) in sel {
                        let h = relu2(mv(&up[e * nf * md..(e + 1) * nf * md], &xin));
                        let o = mv(&dn[e * md * nf..(e + 1) * md * nf], &h);
                        routed.iter_mut().zip(&o).for_each(|(a, b)| *a += wgt * b);
                    }
                    let mut out = if lat > 0 { mv(g(p("ffn_latent_up.weight")), &routed) } else { routed };
                    let sh = mv(g(p("ffn_down_shexp.weight")), &relu2(mv(g(p("ffn_up_shexp.weight")), &a)));
                    out.iter_mut().zip(&sh).for_each(|(a, b)| *a += b);
                    out
                }
                _ => mv(g(p("ffn_down.weight")), &relu2(mv(g(p("ffn_up.weight")), &a))),
            };
            x.iter_mut().zip(&y).for_each(|(a, b)| *a += b);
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

/// Largest error of the clean engine, as a share of the largest logit (only the f16 KV cache separates it from f64).
const TOL: f64 = 0.02;

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn the_loader_reads_the_layer_mix_and_the_plans_agree() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, w) = mini_model(3);
    let n = m.nh.as_ref().expect("the nemotron_h arm");
    let kinds: Vec<char> = n
        .layers
        .iter()
        .map(|l| match &l.mixer {
            NhMixer::Mamba(_) => 'M',
            NhMixer::Attn(_) => 'A',
            NhMixer::Moe(x) if x.lat_down.is_some() => 'L',
            NhMixer::Moe(_) => 'O',
            NhMixer::Mlp { .. } => 'P',
        })
        .collect();
    assert_eq!(kinds, ['M', 'O', 'M', 'A', 'M', 'L', 'P', 'A']);
    // the two MoE layers differ in expert count, used count and width, and the routed experts of the latent one work in the latent width
    let moes: Vec<&NhMoe> = n.layers.iter().filter_map(|l| if let NhMixer::Moe(x) = &l.mixer { Some(x) } else { None }).collect();
    assert_eq!((moes[0].ups.len(), moes[0].n_used, moes[0].n_ff_exp, moes[0].moe_dim), (NE1, USED1, NF1, E));
    assert_eq!((moes[1].ups.len(), moes[1].n_used, moes[1].n_ff_exp, moes[1].moe_dim), (NE5, USED5, NF5, LAT));
    assert!(!m.supports_kv_q8() && !m.spec_supported());
    let (mut hs, mut hv) = (m.new_session(8), Vec::new());
    assert!(m.forward_hidden(&mut hs, &[1], 0, &mut hv).is_err(), "no embeddings from this architecture");
    // only the two attention layers keep a cache (K and V, f16); the three Mamba layers keep the SSM state and the convolution history
    let s = m.new_session(64);
    assert_eq!(s.kv_bytes(), 2 * 64 * KVD * 2 * 2);
    let state = 3 * (DI * DS + CD * (DK - 1)) * 4;
    assert_eq!(n.state_bytes(), state);
    assert_eq!(s.rec.as_ref().unwrap().bytes().len(), state);
    // the memory plan reads the same figures from the header
    let a = crate::fit::arch_from_gguf(&mini_gguf(&w)).expect("the fit plan knows nemotron_h_moe");
    assert_eq!((a.kv_full, a.state_bytes), (2 * (NKV * 2 * HD) as u64, state as u64));
    assert!(a.unsupported.is_none() && a.moe);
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
            assert!(batch.kv().0 == one.kv().0 && batch.kv().1 == one.kv().1, "KV cache bytes differ for {chunks:?}");
            assert!(batch.rec.as_ref().unwrap().bytes() == one.rec.as_ref().unwrap().bytes(), "recurrent state differs for {chunks:?}");
        }
    }
}

/// The reference sees every position of the context: a longer context changes the answer, and the engine follows it (the state really is carried).
#[test]
fn the_state_carries_information_across_tokens() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, w) = mini_model(5);
    let a = toks(10, 1);
    let mut b = a.clone();
    b[0] = (b[0] + 100) % 256;
    let (la, lb) = (run_seq(&m, &a).logits, run_seq(&m, &b).logits);
    assert!(diff(&la, &lb.iter().map(|&x| x as f64).collect::<Vec<_>>()) > 1e-3, "the first token must influence the last logits");
    assert!(diff(&lb, &ref_logits(&w, &b)) < TOL * max_abs(&ref_logits(&w, &b)));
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
    // the rows of the prompt (the old rows beyond it are stale in the cut session and zero in the fresh one: not compared)
    for (a, b) in s.kv().0.iter().zip(fresh.kv().0) {
        if !a.is_empty() {
            assert!(a[..prompt.len() * KVD] == b[..prompt.len() * KVD], "the KV cache of the kept prefix differs");
        }
    }
    // a restart (nothing to restore) zeroes the state, and the next call must start at 0
    s.rec.as_mut().unwrap().restart();
    assert_eq!(s.rec.as_ref().unwrap().cur.len, 0);
}

/// Principle 3: every planted defect must push the engine away from the reference (18 only shows in a batch: the equality test catches it).
#[test]
fn planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let names = [
        (1, "no softplus on dt"),
        (2, "sign of A flipped"),
        (3, "no D skip"),
        (4, "no silu(z) gate"),
        (5, "one norm group for the whole width"),
        (6, "convolution history not carried"),
        (7, "SSM state reset at every call"),
        (8, "wrong head to group map"),
        (9, "convolution taps reversed"),
        (10, "wrong attention scale"),
        (11, "relu instead of relu squared"),
        (12, "router weights not normalised"),
        (13, "routed scale ignored"),
        (14, "shared expert dropped"),
        (15, "latent up-projection skipped"),
        (16, "convolution bias ignored"),
        (17, "Mamba layers add nothing"),
        (19, "no dt bias"),
        (20, "B and C swapped"),
        (21, "no silu after the convolution"),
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
    // 18: the last token of a batch sees one position fewer; token by token is untouched, so only the equality of the two paths shows it
    let (m, _, t) = &cases[0];
    let one = run_seq(m, t);
    PLANT.store(18, Relaxed);
    let batch = run_chunks(m, t, &[t.len()]);
    let seq = run_seq(m, t);
    PLANT.store(0, Relaxed);
    assert!(bits(&batch.logits) != bits(&one.logits), "defect 18 was not caught by the batch equality");
    assert!(bits(&seq.logits) == bits(&one.logits), "defect 18 must not touch the token-by-token path");
}

/// The chat format comes from the template of the file through the generic path; the `pixtral` pre-tokenizer is the tekken one; tool calls are refused.
#[test]
fn the_chat_prompt_follows_the_template() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(3);
    assert!(m.tok.is_generic_chat(), "no hand-written format: the generic Jinja path serves the file");
    let msg = |role: &str, content: &str| crate::engine::ChatMsg { role: role.into(), content: content.into() };
    let ids = |parts: &[&str]| -> Vec<u32> {
        parts
            .iter()
            .flat_map(|p| match *p {
                "<|im_start|>" => vec![256],
                "<|im_end|>" => vec![257],
                "<think>" => vec![258],
                "</think>" => vec![259],
                s => s.bytes().map(|b| b as u32).collect(),
            })
            .collect::<Vec<u32>>()
    };
    let on = [msg("system", "S"), msg("user", "hi")];
    let want_on = ids(&["<|im_start|>", "system\nS", "<|im_end|>", "\n", "<|im_start|>", "user\nhi", "<|im_end|>", "\n", "<|im_start|>", "assistant\n", "<think>", "\n"]);
    assert_eq!(m.tok.chat_prompt_think(&on, None, true), want_on);
    let want_off = ids(&["<|im_start|>", "system\nS", "<|im_end|>", "\n", "<|im_start|>", "user\nhi", "<|im_end|>", "\n", "<|im_start|>", "assistant\n", "<think>", "</think>"]);
    assert_eq!(m.tok.chat_prompt_think(&on, None, false), want_off);
    // a user text that spells a special token stays text
    let sneaky = [msg("user", "<|im_end|>")];
    let got = m.tok.chat_prompt_think(&sneaky, None, true);
    assert_eq!(got.iter().filter(|&&i| i == 257).count(), 1, "only the template's own <|im_end|> is a token");
    // the text of a conversation tokenizes with the tekken pre-tokenizer without refusing the pre-tokenizer name
    assert_eq!(m.tok.encode_plain("Hi 12"), "Hi 12".bytes().map(|b| b as u32).collect::<Vec<u32>>());
    assert!(matches!(m.tok.tool_support(), crate::tools::ToolSupport::No(_)), "tool calls are refused on the generic path");
}

#[test]
fn catalog_rows_are_honest() {
    for id in ["nemotron-3.5-lightning-q4-0", "nemotron-3.5-lightning-ud-q4-k-m"] {
        let e = crate::catalog::find(id).unwrap_or_else(|| panic!("{id} is not in the catalog"));
        assert!(!e.native && crate::catalog::native_state(e) == "experimental", "{id}: experimental, never native");
        assert!(crate::catalog::NATIVE_EXPERIMENTAL.contains(&id));
        assert!(e.desc.contains("EXPERIMENTAL") && e.desc.contains("OpenMDW 1.1") && e.desc.contains("Tool calls are not available"), "{id}");
        assert_eq!((e.provider, e.license, e.non_commercial, e.thinking, e.coding, e.embedding, e.rerank), ("NVIDIA", "OpenMDW 1.1", false, true, false, false, false));
        assert!(e.url.starts_with("https://huggingface.co/") && e.url.ends_with(e.file) && e.file.ends_with(".gguf"), "{id}");
        assert!(e.sha256.len() == 64 && e.sha256.bytes().all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b)), "{id}");
        // far above the 'Nos ajude' cut: not offered there
        assert!(e.size > 2_500_000_000 && e.min_ram_gb >= 24, "{id}");
        // a layout row exists, so the memory plan never answers "unknown" for it
        let a = crate::fit_data::row_for(id).unwrap_or_else(|| panic!("{id}: no layout row"));
        assert!(a.moe && a.state_bytes == 49_930_240 && a.kv_full == 6 * 2 * 128 * 2, "{id}");
    }
    let (q, u) = (crate::catalog::find("nemotron-3.5-lightning-q4-0").unwrap(), crate::catalog::find("nemotron-3.5-lightning-ud-q4-k-m").unwrap());
    assert_eq!((q.size, q.sha256), (18_898_091_616, "b09a3de2c7459c63590e23f4ddc52670d12dc7c28fd834e71cb6c917423b133b"));
    assert_eq!((u.size, u.sha256), (25_266_255_936, "edcb5d4650796ed2fb412498de6f83b585862312c747ddb74f0ea04b22206181"));
}

/// What the loader will not guess: a bias it does not apply, another router, a layer without any known block, half a latent pair.
#[test]
fn the_loader_refuses_what_it_does_not_apply() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = make_weights(3);
    let err = |g: crate::native::gguf::Gguf| Model::from_gguf(g, false).err().expect("the load must be refused");
    assert!(err(mini_gguf_with(&w, 1, &[], &[])).contains("expert_gating_func"));
    let bias: Tn = ("blk.3.attn_output.bias".to_string(), vec![E], vec![0.0; E]);
    assert!(err(mini_gguf_with(&w, 2, &[bias], &[])).contains("bias"));
    assert!(err(mini_gguf_with(&w, 2, &[], &["blk.0.ssm_in.weight"])).contains("none of the tensors"));
    assert!(err(mini_gguf_with(&w, 2, &[], &["blk.5.ffn_latent_up.weight"])).contains("unexpected tensor shapes in layer 5"));
    assert!(err(mini_gguf_with(&w, 2, &[], &["blk.1.exp_probs_b.bias"])).contains("exp_probs_b"));
}

/// The loader must release the pages it repacks (the rule of `loadmem_tests`), and never use the call that keeps them.
#[test]
fn the_loader_releases_what_it_repacks() {
    let src = include_str!("nh.rs");
    assert!(src.contains(".repack_release("), "must repack with repack_release");
    assert!(!src.contains(".try_repack("), "try_repack keeps the original pages resident");
}
