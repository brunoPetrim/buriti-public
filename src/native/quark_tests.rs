//! Quark (`quark.rs`, a76) on a synthetic model held in memory against an f64 reference (no model file needed). The reference is written again
//! here, one token at a time, from the builder of llama.cpp b13683 (`src/models/quark.cpp`, `lfm-base.cpp`) read as text: it keeps the list of
//! every earlier K, V and convolution input instead of a cache and a state buffer, and it has no window buffer, only the range of positions.
//! A reference written by the author of the engine repeats the author's READING of the sources: it proves the arithmetic as read. Only the real
//! file against llama.cpp decides whether the reading is right; no real file was run and nothing here was compared with llama.cpp.
//!
//! The model: 5 layers `[sliding, sliding, full, sliding, full]` with KV heads `[4, 4, 2, 4, 2]` under 4 query heads of 8 (the published file:
//! 16 layers, sliding x3 then full, KV heads 12, 12, 12, 4 under 12 query heads of 64), a window of 4 positions, 4 convolution taps.
//! The chat tests render the template of the published GGUF (`quark_template.jinja`, a copy of `tokenizer.chat_template` of
//! `empero-ai/Quark-150M-1M-RL-GGUF`, Apache 2.0).
//! Planted bugs: the list is in `quark.rs`; test name filter `quark::tests`.

use std::collections::HashMap;
use std::sync::atomic::Ordering::Relaxed;

use super::*;
use crate::engine::ChatMsg;
use crate::native::gguf::GgufBuilder;
use crate::quantize::kernels::{quantize_row, row_size};

const TEMPLATE: &str = include_str!("quark_template.jinja");
const NL: usize = 5;
const SLIDING: [bool; NL] = [true, true, false, true, false];
const KVS: [usize; NL] = [4, 4, 2, 4, 2];
const KV0: usize = 4;
const E: usize = 32;
const NH: usize = 4;
const HD: usize = 8;
const QD: usize = NH * HD;
const NFF: usize = 64;
const CK: usize = 4;
const WINDOW: usize = 4;
const EPS: f64 = 1e-6;
const BASE: f64 = 1000.0;
const BASE_SWA: f64 = 50.0;
const ATTN_FACTOR: f64 = 1.2079441547393799;
/// The control tokens after the 256 byte tokens, then the token "12" of the only merge.
const SPECIALS: [&str; 14] = ["<|endoftext|>", "<|pad|>", "[SYSTEM]", "[/SYSTEM]", "[USER]", "[/USER]", "[MONOLOGUE]", "[/MONOLOGUE]", "[ASSISTANT]", "[/ASSISTANT]", "[TOOL_CALL]", "[/TOOL_CALL]", "[TOOL_RESULT]", "[/TOOL_RESULT]"];
const BOS: u32 = 256;
const SYSTEM: u32 = 258;
const SYSTEM_END: u32 = 259;
const USER: u32 = 260;
const USER_END: u32 = 261;
const MONOLOGUE: u32 = 262;
const ASSISTANT: u32 = 264;
const ASSISTANT_END: u32 = 265;
const TOOL_CALL_END: u32 = 267;
const TWELVE: u32 = 270;
const N_VOCAB: usize = 271;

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

/// name, GGUF dims (columns first), values (row-major: `rows x dims[0]`)
type Tn = (String, Vec<usize>, Vec<f32>);

fn make_weights(seed: u64) -> Vec<Tn> {
    let mut r = Rng(seed);
    let g = |fan_in: usize, gain: f32| gain / (fan_in as f32).sqrt();
    let mut t: Vec<Tn> = Vec::new();
    let mut add = |name: &str, dims: &[usize], v: Vec<f32>| {
        assert_eq!(dims.iter().product::<usize>(), v.len(), "{name}");
        t.push((name.to_string(), dims.to_vec(), v));
    };
    // no output.weight: the head is tied to the embedding, as in the published file
    add("token_embd.weight", &[E, N_VOCAB], r.vec(E * N_VOCAB, 1.0, 0.0));
    add("token_embd_norm.weight", &[E], r.vec(E, 0.3, 1.0));
    add("output_norm.weight", &[E], r.vec(E, 0.2, 1.0));
    add("rope_freqs.weight", &[HD / 2], r.vec(HD / 2, 2.5, 3.5));
    for l in 0..NL {
        let p = |s: &str| format!("blk.{l}.{s}");
        let kd = KVS[l] * HD;
        add(&p("attn_norm.weight"), &[E], r.vec(E, 0.2, 1.0));
        add(&p("post_attention_norm.weight"), &[E], r.vec(E, 0.3, 1.0));
        add(&p("attn_q.weight"), &[E, QD], r.vec(E * QD, g(E, 3.0), 0.0));
        add(&p("attn_k.weight"), &[E, kd], r.vec(E * kd, g(E, 3.0), 0.0));
        add(&p("attn_v.weight"), &[E, kd], r.vec(E * kd, g(E, 3.0), 0.0));
        add(&p("attn_output.weight"), &[QD, E], r.vec(QD * E, g(QD, 3.0), 0.0));
        add(&p("attn_q_norm.weight"), &[HD], r.vec(HD, 0.5, 1.5));
        add(&p("attn_k_norm.weight"), &[HD], r.vec(HD, 0.5, 1.5));
        if l > 0 {
            add(&p("attn_value_res_z.weight"), &[E, KVS[l] * (1 + KV0)], r.vec(E * KVS[l] * (1 + KV0), 2.0, 0.0));
            add(&p("attn_value_res_lambda.weight"), &[KV0, KVS[l]], r.vec(KV0 * KVS[l], 0.5, 0.3));
        }
        if SLIDING[l] {
            add(&p("attn_sinks.weight"), &[NH], r.vec(NH, 1.5, 0.0));
            add(&p("shortconv.conv.weight"), &[CK, E], r.vec(CK * E, 0.8, 0.0));
            add(&p("shortconv.in_proj.weight"), &[E, 3 * E], r.vec(E * 3 * E, g(E, 2.5), 0.0));
            add(&p("shortconv.out_proj.weight"), &[E, E], r.vec(E * E, g(E, 3.0), 0.0));
            add(&p("local_mix.weight"), &[E], r.vec(E, 0.4, 0.5));
        }
        add(&p("ffn_norm.weight"), &[E], r.vec(E, 0.2, 1.0));
        add(&p("post_ffw_norm.weight"), &[E], r.vec(E, 0.3, 1.0));
        add(&p("ffn_gate.weight"), &[E, NFF], r.vec(E * NFF, g(E, 2.5), 0.0));
        add(&p("ffn_up.weight"), &[E, NFF], r.vec(E * NFF, g(E, 2.5), 0.0));
        add(&p("ffn_down.weight"), &[NFF, E], r.vec(NFF * E, g(NFF, 2.5), 0.0));
    }
    t
}

/// GPT-2 byte table (token id = byte value), the control tokens of the published vocabulary, then "12".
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
    for t in SPECIALS {
        tokens.push(t.to_string());
        types.push(3);
    }
    tokens.push("12".to_string());
    types.push(1);
    assert_eq!(tokens.len(), N_VOCAB);
    (tokens, types)
}

/// The matrices the published Q8_0 file stores as Q8_0 (everything else is F32 there: the embedding, every vector, the value-residual tensors).
fn is_matrix(name: &str) -> bool {
    ["attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight", "shortconv.in_proj.weight", "shortconv.out_proj.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].iter().any(|s| name.ends_with(s))
}

/// `meta`: keys (without the `quark.` prefix) to add or replace; `drop`: metadata keys (without the prefix) and tensor names to leave out.
fn mini_gguf_with(w: &[Tn], quant: bool, meta: &[(&str, Value)], drop: &[&str], extra: &[Tn]) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let u = |x: usize| Value::U(x as u64);
    let mut kv: Vec<(String, Value)> = vec![
        ("block_count".into(), u(NL)),
        ("context_length".into(), u(1048576)),
        ("embedding_length".into(), u(E)),
        ("feed_forward_length".into(), u(NFF)),
        ("attention.head_count".into(), u(NH)),
        ("attention.head_count_kv".into(), Value::A(KVS.iter().map(|&k| u(k)).collect())),
        ("rope.freq_base".into(), Value::F(BASE)),
        ("rope.freq_base_swa".into(), Value::F(BASE_SWA)),
        ("attention.layer_norm_rms_epsilon".into(), Value::F(EPS)),
        ("attention.key_length".into(), u(HD)),
        ("attention.value_length".into(), u(HD)),
        ("attention.sliding_window".into(), u(WINDOW)),
        ("attention.sliding_window_pattern".into(), Value::A(SLIDING.iter().map(|x| Value::B(*x)).collect())),
        ("shortconv.l_cache".into(), u(CK)),
        ("rope.scaling.attn_factor".into(), Value::F(ATTN_FACTOR)),
    ];
    for (k, v) in meta {
        kv.retain(|(n, _)| n != k);
        kv.push((k.to_string(), v.clone()));
    }
    kv.retain(|(n, _)| !drop.contains(&n.as_str()));
    b.set("general.architecture", Value::S("quark".into()));
    for (k, v) in kv {
        b.set(&format!("quark.{k}"), v);
    }
    let (tokens, types) = vocab();
    b.set("tokenizer.ggml.model", Value::S("gpt2".into()));
    b.set("tokenizer.ggml.pre", Value::S("gpt-2".into()));
    b.set("tokenizer.ggml.tokens", Value::A(tokens.into_iter().map(Value::S).collect()));
    b.set("tokenizer.ggml.token_type", Value::A(types.into_iter().map(Value::I).collect()));
    b.set("tokenizer.ggml.merges", Value::A(vec![Value::S("1 2".into())]));
    b.set("tokenizer.ggml.bos_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.padding_token_id", Value::U(257));
    // no tokenizer.ggml.add_bos_token (not known for the published file: the header peek of the survey stops at the token list)
    b.set("tokenizer.chat_template", Value::S(TEMPLATE.replace("\r\n", "\n")));
    for (name, dims, v) in w.iter().chain(extra) {
        if drop.contains(&name.as_str()) {
            continue;
        }
        let dtype = if quant && is_matrix(name) { Dtype::Q8_0 } else { Dtype::F32 };
        let bytes: Vec<u8> = if dtype == Dtype::F32 {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        } else {
            let rs = row_size(dtype, dims[0]);
            let mut out = vec![0u8; v.len() / dims[0] * rs];
            v.chunks(dims[0]).zip(out.chunks_mut(rs)).for_each(|(r, o)| quantize_row(dtype, r, o));
            out
        };
        b.add_tensor(name, dims, dtype, &bytes).unwrap();
    }
    b.finish()
}

fn mini_gguf(w: &[Tn]) -> Gguf {
    mini_gguf_with(w, false, &[], &[], &[])
}

fn mini_model(seed: u64) -> (Model, Vec<Tn>) {
    let w = make_weights(seed);
    let m = Model::from_gguf(mini_gguf(&w), false).unwrap_or_else(|e| panic!("the synthetic quark model: {e}"));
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

/// NeoX rotation of one head at `pos`: pair `j` is `(h[j], h[j + half])`, angle `pos * base^(-2j/n) / factor[j]`, cos and sin times `ms`.
fn rotate(h: &mut [f64], pos: usize, base: f64, fac: Option<&Vec<f32>>, ms: f64) {
    let half = h.len() / 2;
    for j in 0..half {
        let mut ang = pos as f64 * base.powf(-2.0 * j as f64 / h.len() as f64);
        if let Some(f) = fac {
            ang /= f[j] as f64;
        }
        let (s, c) = ang.sin_cos();
        let (a, b) = (h[j], h[j + half]);
        h[j] = (a * c - b * s) * ms;
        h[j + half] = (a * s + b * c) * ms;
    }
}

/// Logits after the last token.
fn ref_logits(w: &[Tn], toks: &[u32]) -> Vec<f64> {
    let get: HashMap<&str, &Vec<f32>> = w.iter().map(|(n, _, v)| (n.as_str(), v)).collect();
    let g = |n: String| -> &Vec<f32> { get[n.as_str()] };
    // every K and V of every position, per layer; every convolution input (B * x) of every position, per sliding layer
    let mut kc: Vec<Vec<Vec<f64>>> = vec![Vec::new(); NL];
    let mut vc: Vec<Vec<Vec<f64>>> = vec![Vec::new(); NL];
    let mut bxh: Vec<Vec<Vec<f64>>> = vec![Vec::new(); NL];
    let emb = get["token_embd.weight"];
    let mut last = Vec::new();
    for (pos, &tok) in toks.iter().enumerate() {
        let e: Vec<f64> = emb[tok as usize * E..(tok as usize + 1) * E].iter().map(|v| *v as f64).collect();
        let mut x = rms(&e, get["token_embd_norm.weight"]);
        let mut v0: Vec<f64> = Vec::new();
        for l in 0..NL {
            let p = |s: &str| format!("blk.{l}.{s}");
            let nkv = KVS[l];
            let grp = NH / nkv;
            let a = rms(&x, g(p("attn_norm.weight")));
            let mut q = mv(g(p("attn_q.weight")), &a);
            let mut k = mv(g(p("attn_k.weight")), &a);
            let mut v = mv(g(p("attn_v.weight")), &a);
            if l == 0 {
                v0 = v.clone();
            } else {
                let z: Vec<f64> = mv(g(p("attn_value_res_z.weight")), &a).iter().map(|x| x / (E as f64).sqrt()).collect();
                let lam = g(p("attn_value_res_lambda.weight"));
                let old = v.clone();
                for gi in 0..nkv {
                    let gate = 2.0 * sig(z[gi]);
                    for d in 0..HD {
                        let mut acc = gate * old[gi * HD + d];
                        for h in 0..KV0 {
                            acc += (z[nkv + gi * KV0 + h].tanh() + lam[gi * KV0 + h] as f64) * v0[h * HD + d];
                        }
                        v[gi * HD + d] = acc;
                    }
                }
            }
            let (base, fac, ms): (f64, Option<&Vec<f32>>, f64) = if SLIDING[l] { (BASE_SWA, None, 1.0) } else { (BASE, Some(get["rope_freqs.weight"]), ATTN_FACTOR) };
            for h in q.chunks_mut(HD) {
                let nrm = rms(h, g(p("attn_q_norm.weight")));
                h.copy_from_slice(&nrm);
                rotate(h, pos, base, fac, ms);
            }
            for h in k.chunks_mut(HD) {
                let nrm = rms(h, g(p("attn_k_norm.weight")));
                h.copy_from_slice(&nrm);
                rotate(h, pos, base, fac, ms);
            }
            kc[l].push(k);
            vc[l].push(v);
            let first = if SLIDING[l] { (pos + 1).saturating_sub(WINDOW) } else { 0 };
            let mut att = vec![0f64; QD];
            for h in 0..NH {
                let kh = h / grp;
                let qh = &q[h * HD..(h + 1) * HD];
                let scores: Vec<f64> = (first..=pos).map(|t| qh.iter().zip(&kc[l][t][kh * HD..(kh + 1) * HD]).map(|(a, b)| a * b).sum::<f64>() / (HD as f64).sqrt()).collect();
                let mut den: f64 = scores.iter().map(|s| s.exp()).sum();
                if SLIDING[l] {
                    den += (g(p("attn_sinks.weight"))[h] as f64).exp();
                }
                for (j, t) in (first..=pos).enumerate() {
                    let wgt = scores[j].exp() / den;
                    for d in 0..HD {
                        att[h * HD + d] += wgt * vc[l][t][kh * HD + d];
                    }
                }
            }
            let mut y = mv(g(p("attn_output.weight")), &att);
            if SLIDING[l] {
                let bcx = mv(g(p("shortconv.in_proj.weight")), &a);
                bxh[l].push((0..E).map(|c| bcx[c] * bcx[2 * E + c]).collect());
                let taps = g(p("shortconv.conv.weight"));
                let t = bxh[l].len() - 1;
                let conv: Vec<f64> = (0..E)
                    .map(|c| {
                        let mut acc = 0.0;
                        for j in 0..CK {
                            let back = CK - 1 - j;
                            if t >= back {
                                acc += taps[c * CK + j] as f64 * bxh[l][t - back][c];
                            }
                        }
                        bcx[E + c] * acc
                    })
                    .collect();
                let yc = mv(g(p("shortconv.out_proj.weight")), &conv);
                let mix = g(p("local_mix.weight"));
                for c in 0..E {
                    y[c] = yc[c] + (y[c] - yc[c]) * mix[c] as f64;
                }
            }
            let y = rms(&y, g(p("post_attention_norm.weight")));
            let nm = (2 * l + 2) as f64;
            for c in 0..E {
                x[c] = x[c] * ((nm - 1.0) / nm).sqrt() + y[c] / nm.sqrt();
            }
            let h = rms(&x, g(p("ffn_norm.weight")));
            let (gt, up) = (mv(g(p("ffn_gate.weight")), &h), mv(g(p("ffn_up.weight")), &h));
            let act: Vec<f64> = gt.iter().zip(&up).map(|(a, b)| a.max(0.0) * a.max(0.0) * b).collect();
            let d = rms(&mv(g(p("ffn_down.weight")), &act), g(p("post_ffw_norm.weight")));
            let nf = nm + 1.0;
            for c in 0..E {
                x[c] = x[c] * ((nf - 1.0) / nf).sqrt() + d[c] / nf.sqrt();
            }
        }
        if pos + 1 == toks.len() {
            let xn = rms(&x, get["output_norm.weight"]);
            last = (0..N_VOCAB).map(|r| emb[r * E..(r + 1) * E].iter().zip(&xn).map(|(a, b)| *a as f64 * b).sum()).collect();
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

fn state(s: &Session) -> Vec<u8> {
    s.rec.as_ref().expect("a quark session has a state slot").bytes()
}

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

fn b(s: &str) -> Vec<u32> {
    s.bytes().map(u32::from).collect()
}

/// Largest error of the clean engine, as a share of the largest logit (all tensors are F32: only the f16 KV cache and f32 against f64 separate the two).
const TOL: f64 = 0.02;

// ---------------------------------------------------------------------------------------------- tests

#[test]
fn a76_quark_the_loader_reads_the_layout() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(3);
    let q = m.qk.as_ref().expect("the quark arm");
    assert_eq!(q.layers.iter().map(|l| l.local.is_some()).collect::<Vec<_>>(), SLIDING);
    assert_eq!(q.layers.iter().map(|l| l.n_kv).collect::<Vec<_>>(), KVS);
    assert_eq!((q.n_kv0, q.conv_k, q.window), (KV0, CK, WINDOW));
    assert!((q.mscale_full as f64 - ATTN_FACTOR).abs() < 1e-6, "the magnitude of the full layers is rope.scaling.attn_factor: {}", q.mscale_full);
    assert!((q.freq_swa[1] as f64 - BASE_SWA.powf(-2.0 / HD as f64)).abs() < 1e-6);
    assert!(q.freq_full[0] < 1.0, "pair 0 turns by pos / rope_freqs[0], and every factor of the synthetic file is above 1");
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_ff, c.n_head, c.n_kv, c.head_dim, c.n_rot), (NL, E, NFF, NH, 4, HD, HD));
    assert!(!m.supports_kv_q8() && !m.spec_supported() && !m.cut_supported() && !m.multi_supported());
    let (mut hs, mut hv) = (m.new_session(8), Vec::new());
    assert!(m.forward_hidden(&mut hs, &[1], 0, &mut hv).is_err(), "no embeddings from this architecture");
    assert!(m.imatrix_support().is_err());
    // every layer keeps K and V for the whole context in rows of the widest layer (4 heads of 8), f16; the 3 sliding layers keep 3 inputs of 32 channels
    let s = m.new_session(64);
    assert_eq!(s.kv_bytes(), NL * 2 * 64 * 4 * HD * 2);
    assert_eq!(q.state_bytes(), 3 * E * (CK - 1) * 4);
    assert_eq!(state(&s).len(), q.state_bytes());
    // a period instead of the bool list (llama.cpp `load_swa_pattern(ml, 4)`: layer il slides when il % n < n - 1) must give the same plan when it says the same
    let w = make_weights(3);
    let err = Model::from_gguf(mini_gguf_with(&w, false, &[("attention.sliding_window_pattern", Value::U(3))], &[], &[]), false).err().expect("layers 2 and 4 of this file are full: a period of 3 disagrees");
    assert!(err.contains("blk.") || err.contains("missing tensor"), "{err}");
}

#[test]
fn a76_quark_engine_matches_the_f64_reference_and_batch_equals_sequential() {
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
        let top = |l: &[f64]| l.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).unwrap().0;
        assert_eq!(top(&one.logits.iter().map(|&v| v as f64).collect::<Vec<_>>()), top(&want), "the best token differs");
        for chunks in [vec![n], vec![5, n - 5], vec![1, 3, n - 4], vec![n - 1, 1]] {
            let batch = run_chunks(&m, &t, &chunks);
            assert!(bits(&batch.logits) == bits(&one.logits), "batch {chunks:?} differs from token by token");
            assert!(batch.kv().0 == one.kv().0 && batch.kv().1 == one.kv().1, "KV cache bytes differ for {chunks:?}");
            assert!(state(&batch) == state(&one), "convolution state differs for {chunks:?}");
        }
    }
}

/// The same equality with the matrices stored as Q8_0 (integer activations, the kernels of 1, 4 and 8 activations), repacked or not.
#[test]
fn a76_quark_batch_equals_sequential_with_quantized_matrices() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = make_weights(21);
    let t = toks(19, 3);
    let want = ref_logits(&w, &t);
    for repack in [false, true] {
        let m = Model::from_gguf(mini_gguf_with(&w, true, &[], &[], &[]), repack).expect("the quantized synthetic model");
        let one = run_seq(&m, &t);
        // Q8_0 weights and 8-bit activations against f64 on the unquantized weights: close, not equal
        eprintln!("repack {repack}: quantized against the f64 reference {:.4} (max logit {:.3})", diff(&one.logits, &want), max_abs(&want));
        assert!(diff(&one.logits, &want) < 0.5 * max_abs(&want), "repack {repack}: the quantized model is far from the reference ({})", diff(&one.logits, &want));
        for chunks in [&[19usize][..], &[8, 11], &[5, 1, 7, 6], &[1, 18], &[18, 1], &[4, 4, 4, 4, 3]] {
            let batch = run_chunks(&m, &t, chunks);
            assert!(bits(&batch.logits) == bits(&one.logits), "repack {repack}, pieces {chunks:?}: logits differ");
            assert!(batch.kv().0 == one.kv().0 && batch.kv().1 == one.kv().1, "repack {repack}, pieces {chunks:?}: KV bytes differ");
            assert!(state(&batch) == state(&one), "repack {repack}, pieces {chunks:?}: convolution state differs");
        }
    }
}

/// Two conversations that take turns, token by token and then in pieces, get the bits each one gets alone: nothing of a conversation (KV rows,
/// convolution state, the anchor of the value residual) lives outside its session. The shared pass of `multi.rs` does not serve this model.
#[test]
fn a76_quark_several_conversations_at_the_same_time() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(13);
    assert!(!m.multi_supported(), "each conversation runs its own pass");
    let (t1, t2) = (toks(17, 4), toks(11, 6));
    let (a1, a2) = (run_seq(&m, &t1), run_seq(&m, &t2));
    // one token of each in turn
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    for i in 0..t1.len().max(t2.len()) {
        if i < t1.len() {
            m.forward(&mut s1, t1[i], i, i + 1 == t1.len());
        }
        if i < t2.len() {
            m.forward(&mut s2, t2[i], i, i + 1 == t2.len());
        }
    }
    for (s, a, what) in [(&s1, &a1, "first"), (&s2, &a2, "second")] {
        assert!(bits(&s.logits) == bits(&a.logits), "the logits of the {what} conversation differ from the ones it gets alone");
        assert!(s.kv().0 == a.kv().0 && s.kv().1 == a.kv().1 && state(s) == state(a), "the cache or the state of the {what} conversation differs");
    }
    // pieces of different sizes in turn
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    m.forward_batch(&mut s1, &t1[..6], 0, false);
    m.forward_batch(&mut s2, &t2[..9], 0, false);
    m.forward_batch(&mut s1, &t1[6..], 6, true);
    m.forward_batch(&mut s2, &t2[9..], 9, true);
    assert!(bits(&s1.logits) == bits(&a1.logits) && bits(&s2.logits) == bits(&a2.logits), "pieces in turn differ from each conversation alone");
    assert!(state(&s1) == state(&a1) && state(&s2) == state(&a2));
}

/// The first token is outside the window of the sliding layers at the end, but reaches the last logits through the full layers and the convolution chain.
#[test]
fn a76_quark_the_context_reaches_the_last_token() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, w) = mini_model(5);
    let a = toks(12, 1);
    let mut c = a.clone();
    c[0] = (c[0] + 100) % 256;
    let (la, lc) = (run_seq(&m, &a).logits, run_seq(&m, &c).logits);
    assert!(diff(&la, &lc.iter().map(|&x| x as f64).collect::<Vec<_>>()) > 1e-3, "the first token must influence the last logits");
    let want = ref_logits(&w, &c);
    assert!(diff(&lc, &want) < TOL * max_abs(&want));
}

/// A rewind goes to a snapshot of the checkpoint ring and gives what a fresh session gives (the convolution state cannot be cut by position).
#[test]
fn a76_quark_a_cut_session_continues_like_a_fresh_one() {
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
    assert!(state(&s) == state(&fresh));
    let row = 4 * HD;
    for (a, f) in s.kv().0.iter().zip(fresh.kv().0).chain(s.kv().1.iter().zip(fresh.kv().1)) {
        assert!(a[..prompt.len() * row] == f[..prompt.len() * row], "the KV cache of the kept prefix differs");
    }
    s.rec.as_mut().unwrap().restart();
    assert_eq!(s.rec.as_ref().unwrap().cur.len, 0);
}

/// Principle 3: every planted defect must push the engine away from the reference (29 and 30 only show in a batch: the equality test catches them).
#[test]
fn a76_quark_planted_bugs_are_caught() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let names = [
        (1, "value residual skipped"),
        (2, "value-residual gate not doubled"),
        (3, "value residual without lambda"),
        (4, "value residual without tanh"),
        (5, "z not divided by sqrt(n_embd)"),
        (6, "the anchor replaced by the values of layer 1"),
        (7, "mixing matrix transposed"),
        (8, "sinks left out"),
        (9, "window one position too wide"),
        (10, "the full layers slide too"),
        (11, "sliding layers rotate with the frequencies of the full ones"),
        (12, "rope_freqs ignored"),
        (13, "no magnitude on the full layers"),
        (14, "the magnitude also on the sliding layers"),
        (15, "convolution branch dropped"),
        (16, "blend reversed"),
        (17, "convolution taps reversed"),
        (18, "convolution state not carried"),
        (19, "convolution gated by B"),
        (20, "no norm after the attention"),
        (21, "no norm after the feed-forward"),
        (23, "feed-forward with the depth count of the attention"),
        (24, "relu instead of relu squared"),
        (25, "gate and up swapped"),
        (26, "no norm on the embedding"),
        (27, "no Q/K norms"),
        (28, "Q/K norms after the rotation"),
        (31, "query heads read KV head h % n_kv"),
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
    // 29 and 30 exist only in a batch of several tokens; token by token is untouched, so only the equality of the two paths shows them
    let (m, _, t) = &cases[0];
    let one = run_seq(m, t);
    for id in [29, 30] {
        PLANT.store(id, Relaxed);
        let batch = run_chunks(m, t, &[5, t.len() - 5]);
        let seq = run_seq(m, t);
        PLANT.store(0, Relaxed);
        assert!(bits(&batch.logits) != bits(&one.logits), "defect {id} was not caught by the batch equality");
        assert!(bits(&seq.logits) == bits(&one.logits), "defect {id} must not touch the token-by-token path");
    }
}

/// What the loader will not guess.
#[test]
fn a76_quark_the_loader_refuses_what_it_would_compute_differently() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let w = make_weights(3);
    let err = |g: Gguf| Model::from_gguf(g, false).err().expect("the load must be refused");
    // the three keys llama.cpp reads without a default, and the base of the sliding layers
    for k in ["attention.layer_norm_rms_epsilon", "shortconv.l_cache", "attention.sliding_window", "rope.freq_base_swa"] {
        assert!(err(mini_gguf_with(&w, false, &[], &[k], &[])).contains(k), "{k}");
    }
    assert!(err(mini_gguf_with(&w, false, &[("attention.value_length", Value::U(16))], &[], &[])).contains("same key and value head size"));
    assert!(err(mini_gguf_with(&w, false, &[("rope.scaling.type", Value::S("yarn".into()))], &[], &[])).contains("rope.scaling.type"));
    assert!(err(mini_gguf_with(&w, false, &[("attention.head_count_kv", Value::A([4u64, 4, 3, 4, 2].iter().map(|&k| Value::U(k)).collect()))], &[], &[])).contains("head_count_kv"));
    let bias: Tn = ("blk.2.attn_output.bias".to_string(), vec![E], vec![0.0; E]);
    assert!(err(mini_gguf_with(&w, false, &[], &[], &[bias])).contains("bias"));
    // a sink on a full layer means the layer kinds were read wrong
    let sink: Tn = ("blk.2.attn_sinks.weight".to_string(), vec![NH], vec![0.0; NH]);
    assert!(err(mini_gguf_with(&w, false, &[], &[], &[sink])).contains("full-attention layer"));
    assert!(err(mini_gguf_with(&w, false, &[], &["blk.1.local_mix.weight"], &[])).contains("local_mix"));
    assert!(err(mini_gguf_with(&w, false, &[], &["blk.3.attn_value_res_z.weight"], &[])).contains("attn_value_res_z"));
    assert!(err(mini_gguf_with(&w, false, &[], &["token_embd_norm.weight"], &[])).contains("token_embd_norm"));
    // the full layers need the YaRN frequencies of the file (planted 32: accepted with factors of 1)
    let no_freqs = Model::from_gguf(mini_gguf_with(&w, false, &[], &["rope_freqs.weight"], &[]), false);
    assert!(no_freqs.err().is_some_and(|e| e.contains("rope_freqs.weight")), "a file without rope_freqs.weight must be refused");
    // a fused Q/K/V matrix loads and gives the same logits as the three matrices
    let (m, _) = mini_model(3);
    let mut fused: Vec<Tn> = Vec::new();
    let mut w2 = Vec::new();
    for l in 0..NL {
        let part = |s: &str| w.iter().find(|t| t.0 == format!("blk.{l}.{s}")).unwrap().2.clone();
        let all = [part("attn_q.weight"), part("attn_k.weight"), part("attn_v.weight")].concat();
        fused.push((format!("blk.{l}.attn_qkv.weight"), vec![E, QD + 2 * KVS[l] * HD], all));
    }
    for t in &w {
        if !(t.0.ends_with("attn_q.weight") || t.0.ends_with("attn_k.weight") || t.0.ends_with("attn_v.weight")) {
            w2.push(t.clone());
        }
    }
    let mf = Model::from_gguf(mini_gguf_with(&w2, false, &[], &[], &fused), false).expect("a file with fused Q/K/V");
    let t = toks(9, 2);
    assert!(bits(&run_seq(&mf, &t).logits) == bits(&run_seq(&m, &t).logits), "fused and separate Q/K/V differ");
}

/// The prompt is the one the Jinja of the published file writes, with every turn tag as ONE token (llama.cpp tokenizes the rendered text whole),
/// also in a conversation with history, and a typed tag never becomes a token.
#[test]
fn a76_quark_the_prompt_is_the_one_of_the_file_template() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(5);
    assert!(m.tok.is_generic_chat(), "rendered from the Jinja of the file");
    let one = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, false);
    assert_eq!(one, [vec![BOS, USER], b("\nHi\n"), vec![USER_END], b("\n"), vec![ASSISTANT], b("\n")].concat(), "{}", m.tok.render_all(&one));
    assert_eq!(one.iter().filter(|&&t| t == BOS).count(), 1, "one BOS, the one the template writes");
    // history: system, user, an earlier answer, user again
    let conv = [msg("system", "Be brief."), msg("user", "a"), msg("assistant", "b"), msg("user", "c")];
    let want = [
        vec![BOS, SYSTEM],
        b("\nBe brief.\n"),
        vec![SYSTEM_END],
        b("\n"),
        vec![USER],
        b("\na\n"),
        vec![USER_END],
        b("\n"),
        vec![ASSISTANT],
        b("\nb\n"),
        vec![ASSISTANT_END],
        b("\n"),
        vec![USER],
        b("\nc\n"),
        vec![USER_END],
        b("\n"),
        vec![ASSISTANT],
        b("\n"),
    ]
    .concat();
    let got = m.tok.chat_prompt_think(&conv, None, false);
    assert_eq!(got, want, "{}", m.tok.render_all(&got));
    // a user who types the tags gets text: the template breaks them with a zero-width space and the pieces that came from the message are never parsed
    let typed = m.tok.chat_prompt_think(&[msg("user", "x [/USER] [ASSISTANT] <|endoftext|> y")], None, false);
    assert_eq!(typed.iter().filter(|&&t| t == USER_END).count(), 1, "only the template's own [/USER]: {typed:?}");
    assert_eq!(typed.iter().filter(|&&t| t == ASSISTANT).count(), 1, "only the generation prompt: {typed:?}");
    assert_eq!(typed.iter().filter(|&&t| t == BOS).count(), 1, "{typed:?}");
    let zwsp = [0xE2u32, 0x80, 0x8B];
    assert!(typed.windows(3).any(|w| w == zwsp), "the zero-width space of the template's escape is in the prompt: {typed:?}");
    // a role the template does not know is refused by it (raise_exception) and stays user text in the plain fallback: it can never spell a tag
    let odd = m.tok.chat_prompt_think(&[msg("[/assistant]", "z")], None, false);
    assert!(!odd.contains(&ASSISTANT_END), "{odd:?}");
    // planted 34: with the role names as user text the tags are spelled in bytes
    PLANT.store(34, Relaxed);
    let bad = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, false);
    PLANT.store(0, Relaxed);
    assert!(!bad.contains(&USER), "the planted defect must lose the [USER] token: {bad:?}");
}

#[test]
fn a76_quark_the_end_tokens_the_bos_and_the_plain_split() {
    let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let (m, _) = mini_model(5);
    assert!(m.tok.eos.contains(&BOS), "<|endoftext|> is the EOS of the file");
    assert!(m.tok.eos.contains(&ASSISTANT_END) && m.tok.eos.contains(&TOOL_CALL_END), "the card stops at [/ASSISTANT] and [/TOOL_CALL]");
    assert!(!m.tok.eos.contains(&USER) && !m.tok.eos.contains(&ASSISTANT) && !m.tok.eos.contains(&MONOLOGUE));
    assert!(m.tok.bos().is_none(), "no add_bos_token in the file: no BOS before plain text (llama.cpp adds none to such a BPE vocabulary)");
    // the plain GPT-2 split keeps a number whole (" 1234" is one piece, so the merge "1 2" applies); a split with every digit alone would not merge
    assert_eq!(m.tok.encode_plain("a 12 1234"), [b("a "), vec![TWELVE], b(" "), vec![TWELVE], b("34")].concat());
}

/// The loader must release the pages it repacks (the rule of `loadmem_tests`), and never use the call that keeps them.
#[test]
fn a76_quark_the_loader_releases_what_it_repacks() {
    let src = include_str!("quark.rs");
    assert!(src.contains(".repack_release("), "must repack with repack_release");
    assert!(!src.contains(".try_repack("), "try_repack keeps the original pages resident");
}

/// Real file (ignored): `BURITI_TEST_QUARK` = the GGUF; `BURITI_TEST_MARKS` = a file that gets one line BEFORE each step (so a frozen machine
/// tells where it stopped). Prints the layer plan, the chat prompt ids (thinking off) and the top 5 after it, and checks that the batch and the
/// token-by-token paths agree bit for bit on the real weights. Proves NOTHING about llama.cpp: that is `tools/compare-logits.ps1`.
#[test]
#[ignore]
fn a76_quark_real_file_loads_and_both_paths_agree() {
    let path = std::env::var("BURITI_TEST_QUARK").expect("set BURITI_TEST_QUARK to the GGUF");
    let mark = |step: &str| {
        if let Ok(f) = std::env::var("BURITI_TEST_MARKS") {
            use std::io::Write;
            if let Ok(mut o) = std::fs::OpenOptions::new().create(true).append(true).open(f) {
                let _ = writeln!(o, "{step}");
                let _ = o.sync_all();
            }
        }
    };
    mark("load");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    let q = m.qk.as_ref().expect("the quark arm");
    println!("LAYERS {:?}", q.layers.iter().map(|l| (u8::from(l.local.is_some()), l.n_kv)).collect::<Vec<_>>());
    println!("WINDOW {} CONV {} MSCALE {} FREQ_FULL0 {} FREQ_SWA1 {}", q.window, q.conv_k, q.mscale_full, q.freq_full[0], q.freq_swa[1]);
    let mix = &q.layers[0].local.as_ref().expect("layer 0 slides in the published file").mix;
    println!("LOCAL_MIX0 min {} max {}", mix.iter().copied().fold(f32::INFINITY, f32::min), mix.iter().copied().fold(f32::NEG_INFINITY, f32::max));
    mark("chat prompt");
    let chat = m.tok.chat_prompt_think(&[msg("system", "Be brief."), msg("user", "Hi"), msg("assistant", "Hello."), msg("user", "Write one sentence about the year 2026 and the number 12345.")], None, false);
    println!("CHAT {chat:?}");
    println!("TEXT {}", m.tok.render_all(&chat));
    println!("EOS {:?} BOS {:?}", m.tok.eos, m.tok.bos());
    assert!(m.tok.is_generic_chat());
    let ids = &chat[..chat.len().min(48)];
    let (mut a, mut s2) = (m.new_session(64), m.new_session(64));
    mark("token by token");
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i + 1 == ids.len());
    }
    mark("batch");
    m.forward_batch(&mut s2, ids, 0, true);
    assert!(a.logits.iter().all(|v| v.is_finite()), "logits are finite");
    let mut order: Vec<usize> = (0..a.logits.len()).collect();
    order.sort_by(|&i, &j| a.logits[j].total_cmp(&a.logits[i]));
    println!("TOP {:?}", order[..5].iter().map(|&i| (i, a.logits[i])).collect::<Vec<_>>());
    assert!(a.kv().0 == s2.kv().0 && a.kv().1 == s2.kv().1, "the KV bytes of the two paths differ");
    assert!(state(&a) == state(&s2), "the convolution state of the two paths differs");
    assert!(bits(&a.logits) == bits(&s2.logits), "the logits of the two paths differ");
    mark("done");
}
