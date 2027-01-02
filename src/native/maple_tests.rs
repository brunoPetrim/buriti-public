//! Maple preview (`maple.rs`, a76): synthetic mini-models held in memory against a naive f64 reference written from the llama.cpp sources at
//! b13683 (MIT) and not from the engine (`src/models/maple.cpp`: the order of the operations, the Q/K norm before the rotation, which layers
//! slide and which rotate; `build_moe_ffn`: softmax over all experts, the best k, weights divided by their sum; `ggml_swiglu_clamp`; the NeoX
//! rotation of the first `n_rot` dimensions of a head; `is_masked_swa`), the ternary formats inside 3-D expert tensors, the loader's refusals,
//! the prompt of the Jinja of the published GGUF, and one ignored test for a real file or a cut of it.
//!
//! READ THIS BEFORE TRUSTING A GREEN RUN: the reference was written by the author of the engine code, from the same reading of the same
//! sources. It repeats that reading. Only the real file (or a cut of it) against llama.cpp decides whether the reading is right.
//! NOT covered here: any number of llama.cpp, the real vocabulary, the real tensor types (the header of the published file was read only up to
//! the token list: that the embedding is F16 and the router F32 is arithmetic on the file size, not a reading), the Q4_K head.
//! Planted bugs: see `maple.rs` (`BURITI_PLANT_A76_MAPLE` 1..16).

use std::collections::HashMap;

use super::{maple, Model, Session};
use crate::engine::ChatMsg;
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::{dequant_row, f16_to_f32};
use crate::quantize::kernels::{quantize_row, row_size};

const TEMPLATE: &str = include_str!("../../tools/fixtures/templates/maple.jinja");
const EPS: f64 = 1e-6;
const BASE: f64 = 10_000.0;

/// The tokens after the 256 byte tokens (names and kinds of a Qwen vocabulary: 3 = control, 4 = user defined), then the token "12" of the only merge.
const SPECIALS: [(&str, u64); 9] =
    [("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<think>", 4), ("</think>", 4), ("<tool_call>", 4), ("</tool_call>", 4), ("<tool_response>", 4), ("</tool_response>", 4)];
const ENDOFTEXT: u32 = 256;
const IM_START: u32 = 257;
const IM_END: u32 = 258;
const THINK: u32 = 259;
const TWELVE: u32 = 265;
const VOCAB: usize = 266;

/// The shape of a synthetic model.
#[derive(Clone, Copy)]
struct Dims {
    embd: usize,
    heads: usize,
    kv: usize,
    hd: usize,
    /// dimensions of a head that rotate (`rope.dimension_count`)
    rot: usize,
    /// width of one expert
    ff: usize,
    n_expert: usize,
    used: usize,
    sliding: &'static [bool],
    window: usize,
    /// the limit of the clamped SwiGLU, one per layer
    clamps: &'static [f32],
}

/// Five layers in the period of the published file (three sliding, one full), a head that rotates half of its dimensions (64 of 128 there), a
/// Q wider than the residual stream, a different limit in every layer so that a limit read from the wrong layer shows.
const MINI: Dims = Dims { embd: 64, heads: 4, kv: 2, hd: 32, rot: 16, ff: 32, n_expert: 8, used: 3, sliding: &[true, true, true, false, true], window: 4, clamps: &[0.7, 0.5, 0.9, 0.6, 0.8] };

/// Two layers (sliding, full) whose matrices are whole TQ blocks: rows of 256 weights, the head of the published file (128 wide, 64 rotated).
const TERN: Dims = Dims { embd: 256, heads: 2, kv: 1, hd: 128, rot: 64, ff: 256, n_expert: 4, used: 2, sliding: &[true, false], window: 3, clamps: &[0.7, 0.6] };

/// Which clamp the reference applies.
#[derive(Clone, Copy, PartialEq)]
enum Clamp {
    /// `ggml_swiglu_clamp`: gate from above before the SiLU, up on both sides
    Right,
    Off,
    /// the older two-step form of llama.cpp (other architectures): up clamped, the SiLU of the gate clamped from above AFTER the SiLU
    AfterSilu,
    UpFree,
    GateBothSides,
    /// the limit of layer 0 in every layer
    First,
}

/// What changes between the right model and the wrong ones of the sensitivity tests.
#[derive(Clone, Copy)]
struct Rules {
    d: Dims,
    full_rotates: bool,
    no_window: bool,
    clamp: Clamp,
    renorm: bool,
    /// expert `e` computes with the weights of expert `e + shift`
    shift: usize,
    base: f64,
}

fn right(d: Dims) -> Rules {
    Rules { d, full_rotates: false, no_window: false, clamp: Clamp::Right, renorm: true, shift: 0, base: BASE }
}

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) * 2.0 - 1.0
    }
}

fn vocab() -> (Vec<String>, Vec<Value>) {
    let mut n = 0u32;
    let mut tokens: Vec<String> = (0..=255u32)
        .map(|b| {
            if (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b) {
                char::from_u32(b).unwrap().to_string()
            } else {
                n += 1;
                char::from_u32(255 + n).unwrap().to_string()
            }
        })
        .collect();
    let mut types: Vec<Value> = (0..256).map(|_| Value::U(1)).collect();
    for (t, ty) in SPECIALS {
        tokens.push(t.into());
        types.push(Value::U(ty));
    }
    tokens.push("12".into());
    types.push(Value::U(1));
    assert_eq!(tokens.len(), VOCAB);
    (tokens, types)
}

/// Name -> values and GGUF dims (columns first; an expert tensor is `[cols, rows, n_expert]`).
type Weights = HashMap<String, (Vec<f32>, Vec<usize>)>;

fn weights(d: &Dims, seed: u64) -> Weights {
    let mut rng = Rng(seed);
    let mut w: Weights = HashMap::new();
    let (e, qd, kd) = (d.embd, d.heads * d.hd, d.kv * d.hd);
    let mut put = |name: String, dims: Vec<usize>, scale: f32, offset: f32| {
        let n = dims.iter().product::<usize>();
        w.insert(name, ((0..n).map(|_| offset + scale * rng.next()).collect(), dims));
    };
    // rows of random values with a spread that keeps every product near 1: about half of the gate and up products pass the limits above
    let s = |cols: usize| 1.7 / (cols as f32).sqrt();
    put("token_embd.weight".into(), vec![e, VOCAB], 1.0, 0.0);
    // untied: the architecture requires output.weight
    put("output.weight".into(), vec![e, VOCAB], 3.0 * s(e), 0.0);
    put("output_norm.weight".into(), vec![e], 0.2, 1.0);
    for i in 0..d.sliding.len() {
        let p = |t: &str| format!("blk.{i}.{t}.weight");
        put(p("attn_norm"), vec![e], 0.2, 1.0);
        put(p("ffn_norm"), vec![e], 0.2, 1.0);
        put(p("attn_q"), vec![e, qd], s(e), 0.0);
        put(p("attn_k"), vec![e, kd], s(e), 0.0);
        put(p("attn_v"), vec![e, kd], s(e), 0.0);
        put(p("attn_output"), vec![qd, e], s(qd), 0.0);
        put(p("attn_q_norm"), vec![d.hd], 0.4, 1.0);
        put(p("attn_k_norm"), vec![d.hd], 0.4, 1.0);
        put(p("ffn_gate_inp"), vec![e, d.n_expert], 2.0 * s(e), 0.0);
        put(p("ffn_gate_exps"), vec![e, d.ff, d.n_expert], s(e), 0.0);
        put(p("ffn_up_exps"), vec![e, d.ff, d.n_expert], s(e), 0.0);
        put(p("ffn_down_exps"), vec![d.ff, e, d.n_expert], s(d.ff), 0.0);
    }
    w
}

// ---------------------------------------------------------------------------------------------------------------- ternary blocks
// The two encoders follow the quantizers of ggml (`quantize_row_tq1_0_ref`, `quantize_row_tq2_0_ref`) and are the ones of
// `lowbit_tq_tests.rs`; `tq_values` reads a block back element by element in another way than the engine's decoder (the base-3 digits of
// `floor(byte * 243 / 256)` for TQ1_0, a division by a power of four for TQ2_0).

fn f16le(v: f32) -> [u8; 2] {
    f32_to_f16(v).to_le_bytes()
}

fn amax(v: &[f32]) -> f32 {
    v.iter().fold(0f32, |m, x| m.max(x.abs()))
}

/// A group of trits (first one most significant) as the byte ggml stores: the ceiling of `q * 256 / 243`.
fn trit_byte(q: u32) -> u8 {
    ((q * 256 + 242) / 243) as u8
}

/// TQ1_0: per block of 256, `d` = largest magnitude; 32 bytes of five trits, 16 bytes of five trits, 4 bytes of four trits, then `d`.
fn enc_tq1(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in vals.chunks_exact(256) {
        let d = amax(x);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let xi = |e: usize| ((x[e] * id).round() as i32 + 1) as u32;
        let mut blk = vec![0u8; 54];
        for m in 0..32 {
            blk[m] = trit_byte((0..5).fold(0, |q, n| q * 3 + xi(m + n * 32)));
        }
        for m in 0..16 {
            blk[32 + m] = trit_byte((0..5).fold(0, |q, n| q * 3 + xi(160 + m + n * 16)));
        }
        for j in 0..4 {
            blk[48 + j] = trit_byte((0..4).fold(0, |q, m| q * 3 + xi(240 + j + m * 4)) * 3);
        }
        blk[52..54].copy_from_slice(&f16le(d));
        out.extend(blk);
    }
    out
}

/// TQ2_0: per block of 256, codes `round(x / d) + 1`, element `m + n * 32` of a half in bits `2 * n` of byte `m`, then `d`.
fn enc_tq2(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for x in vals.chunks_exact(256) {
        let d = amax(x);
        let id = if d != 0.0 { 1.0 / d } else { 0.0 };
        let mut blk = vec![0u8; 66];
        for h in 0..2 {
            for m in 0..32 {
                let mut q = 0u8;
                for n in 0..4 {
                    let xi = (x[h * 128 + m + n * 32] * id).round() as i32 + 1;
                    q += ((xi & 3) as u8) << (2 * n);
                }
                blk[h * 32 + m] = q;
            }
        }
        blk[64..66].copy_from_slice(&f16le(d));
        out.extend(blk);
    }
    out
}

fn enc_tq(dt: Dtype, vals: &[f32]) -> Vec<u8> {
    assert_eq!(vals.len() % 256, 0, "a ternary tensor is whole blocks of 256");
    if dt == Dtype::TQ1_0 {
        enc_tq1(vals)
    } else {
        enc_tq2(vals)
    }
}

/// The 256 values of every TQ1_0 block, read element by element: element `e` is digit `home.1` of byte `home.0`.
fn tq1_values(bytes: &[u8]) -> Vec<f32> {
    let mut out = Vec::new();
    for blk in bytes.chunks_exact(54) {
        let d = f16_to_f32(u16::from_le_bytes([blk[52], blk[53]]));
        for e in 0..256usize {
            let (byte, digit) = if e < 160 {
                (e % 32, e / 32)
            } else if e < 240 {
                (32 + (e - 160) % 16, (e - 160) / 16)
            } else {
                (48 + (e - 240) % 4, (e - 240) / 4)
            };
            let mut q = (blk[byte] as u32 * 243) / 256;
            let mut digits = [0i32; 5];
            for n in (0..5).rev() {
                digits[n] = (q % 3) as i32 - 1;
                q /= 3;
            }
            out.push(digits[digit] as f32 * d);
        }
    }
    out
}

/// Is this one of the matrices the published files keep in a ternary format (the attention and the experts; not the router, not the head)?
fn is_ternary(name: &str, dims: &[usize]) -> bool {
    name.starts_with("blk.") && dims.len() >= 2 && !name.contains("ffn_gate_inp")
}

/// The same weights with every ternary matrix replaced by what its TQ1_0 bytes hold (so the reference and the file compute with the same
/// numbers: what is left between them is the arithmetic, not the quantization of the weights).
fn ternarized(w: &Weights) -> Weights {
    w.iter().map(|(name, (v, dims))| (name.clone(), (if is_ternary(name, dims) { tq1_values(&enc_tq1(v)) } else { v.clone() }, dims.clone()))).collect()
}

// ---------------------------------------------------------------------------------------------------------------- the file

/// How the matrices are stored.
#[derive(Clone, Copy, PartialEq)]
enum Enc {
    F32,
    /// Q4_0 and Q8_0 (for the bit equality of the paths, repacked or not)
    Quant,
    /// the layout of the published files: attention and experts in a ternary format, the head quantized, the rest F32
    Tern(Dtype),
}

/// The file. `extra` replaces or adds `maple.` keys, `drop` removes them.
fn gguf(d: &Dims, w: &Weights, enc: Enc, extra: &[(&str, Value)], drop: &[&str]) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let s = |x: &str| Value::S(x.into());
    let u = |x: usize| Value::U(x as u64);
    // the keys of the published header, in its order
    let mut kv: Vec<(String, Value)> = vec![
        ("block_count".into(), u(d.sliding.len())),
        ("context_length".into(), u(4096)),
        ("embedding_length".into(), u(d.embd)),
        ("feed_forward_length".into(), u(d.ff * d.used)),
        ("attention.head_count".into(), u(d.heads)),
        ("attention.head_count_kv".into(), u(d.kv)),
        ("rope.freq_base".into(), Value::F(BASE)),
        ("attention.layer_norm_rms_epsilon".into(), Value::F(EPS)),
        ("expert_count".into(), u(d.n_expert)),
        ("expert_used_count".into(), u(d.used)),
        ("attention.key_length".into(), u(d.hd)),
        ("attention.value_length".into(), u(d.hd)),
        ("vocab_size".into(), u(VOCAB)),
        ("rope.dimension_count".into(), u(d.rot)),
        ("attention.sliding_window".into(), u(d.window)),
        ("attention.sliding_window_pattern".into(), Value::A(d.sliding.iter().map(|x| Value::B(*x)).collect())),
        ("expert_feed_forward_length".into(), u(d.ff)),
        ("expert_weights_scale".into(), Value::F(1.0)),
        ("expert_weights_norm".into(), Value::B(true)),
        ("expert_gating_func".into(), u(1)),
        ("swiglu_clamp_exp".into(), Value::A(d.clamps.iter().map(|x| Value::F(*x as f64)).collect())),
    ];
    for (k, v) in extra {
        kv.retain(|(n, _)| n != k);
        kv.push((k.to_string(), v.clone()));
    }
    kv.retain(|(n, _)| !drop.contains(&n.as_str()));
    b.set("general.architecture", s("maple"));
    for (k, v) in kv {
        b.set(&format!("maple.{k}"), v);
    }
    let (tokens, types) = vocab();
    b.set("tokenizer.ggml.model", s("gpt2"));
    b.set("tokenizer.ggml.pre", s("qwen2"));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(vec![s("1 2")]));
    b.set("tokenizer.ggml.bos_token_id", Value::U(u64::from(ENDOFTEXT)));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(IM_END)));
    // no tokenizer.ggml.add_bos_token: whether the published file has the key was not read (the header was read up to the token list)
    b.set("tokenizer.chat_template", s(TEMPLATE));
    let mut names: Vec<&String> = w.keys().collect();
    names.sort();
    for name in names {
        let (v, dims) = &w[name];
        let matrix = dims.len() >= 2 && !name.contains("ffn_gate_inp");
        let dtype = match enc {
            Enc::Tern(dt) if is_ternary(name, dims) => dt,
            Enc::Tern(_) if name == "output.weight" => Dtype::Q8_0,
            Enc::Quant if matrix && name.contains("_exps") && !name.contains("down") => Dtype::Q4_0,
            Enc::Quant if matrix => Dtype::Q8_0,
            _ => Dtype::F32,
        };
        let bytes: Vec<u8> = if dtype == Dtype::F32 {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
        } else if dtype == Dtype::TQ1_0 || dtype == Dtype::TQ2_0 {
            enc_tq(dtype, v)
        } else {
            let rs = row_size(dtype, dims[0]);
            let mut out = vec![0u8; v.len() / dims[0] * rs];
            v.chunks(dims[0]).zip(out.chunks_mut(rs)).for_each(|(r, o)| quantize_row(dtype, r, o));
            out
        };
        b.add_tensor(name, dims, dtype, &bytes).expect("tensor");
    }
    b.finish()
}

fn load(d: &Dims, w: &Weights) -> Model {
    Model::from_gguf(gguf(d, w, Enc::F32, &[], &[]), false).unwrap_or_else(|e| panic!("the synthetic maple model: {e}"))
}

// ---------------------------------------------------------------------------------------------------------------- f64 reference

fn mul(m: &[f32], x: &[f64]) -> Vec<f64> {
    m.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn rms(g: &[f32], x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(g).map(|(a, g)| a / (ms + EPS).sqrt() * *g as f64).collect()
}

/// NeoX pairs over the `h.len()` rotated dimensions: component i turns with component i + n / 2, frequency `base^(-2i / n)`.
fn rotate(h: &mut [f64], pos: usize, base: f64) {
    let n = h.len();
    for i in 0..n / 2 {
        let (sn, cs) = (pos as f64 * base.powf(-(2.0 * i as f64) / n as f64)).sin_cos();
        let (a, b) = (h[i], h[i + n / 2]);
        h[i] = a * cs - b * sn;
        h[i + n / 2] = a * sn + b * cs;
    }
}

/// The experts of layer `li` for one token: `build_moe_ffn(..., LLM_FFN_SILU, true, 1.0, SOFTMAX)` with `ggml_swiglu_clamp`.
fn moe(r: &Rules, w: &Weights, li: usize, x: &[f64]) -> Vec<f64> {
    let d = &r.d;
    let get = |t: &str| &w[&format!("blk.{li}.{t}.weight")].0[..];
    let scores = mul(get("ffn_gate_inp"), x);
    let mx = scores.iter().cloned().fold(f64::MIN, f64::max);
    let ex: Vec<f64> = scores.iter().map(|s| (s - mx).exp()).collect();
    let z: f64 = ex.iter().sum();
    let probs: Vec<f64> = ex.iter().map(|v| v / z).collect();
    let mut order: Vec<usize> = (0..d.n_expert).collect();
    order.sort_by(|&a, &b| probs[b].total_cmp(&probs[a]));
    order.truncate(d.used);
    let sum: f64 = if r.renorm { order.iter().map(|&e| probs[e]).sum() } else { 1.0 };
    let limit = f64::from(if r.clamp == Clamp::First { d.clamps[0] } else { d.clamps[li] });
    let silu = |g: f64| g / (1.0 + (-g).exp());
    let act = |g: f64, u: f64| -> f64 {
        if r.clamp == Clamp::Off || limit <= 1e-6 {
            return silu(g) * u;
        }
        match r.clamp {
            Clamp::AfterSilu => silu(g).min(limit) * u.clamp(-limit, limit),
            Clamp::UpFree => silu(g.min(limit)) * u,
            Clamp::GateBothSides => silu(g.clamp(-limit, limit)) * u.clamp(-limit, limit),
            _ => silu(g.min(limit)) * u.clamp(-limit, limit),
        }
    };
    let mut out = vec![0f64; d.embd];
    let n = d.embd * d.ff;
    for &e in &order {
        // expert `e` of a tensor [cols, rows, n_expert]: the values e * rows * cols .. (e + 1) * rows * cols
        let src = (e + r.shift) % d.n_expert;
        let part = |t: &str| &get(t)[src * n..(src + 1) * n];
        let a: Vec<f64> = mul(part("ffn_gate_exps"), x).iter().zip(mul(part("ffn_up_exps"), x)).map(|(&g, u)| act(g, u)).collect();
        let y = mul(part("ffn_down_exps"), &a);
        out.iter_mut().zip(y).for_each(|(o, v)| *o += probs[e] / sum * v);
    }
    out
}

/// Logits after the last token.
fn reference(r: &Rules, w: &Weights, tokens: &[u32]) -> Vec<f64> {
    let d = &r.d;
    let f16r = |v: &f64| f16_to_f32(f32_to_f16(*v as f32)) as f64;
    let group = d.heads / d.kv;
    let (e, hd) = (d.embd, d.hd);
    let n_layer = d.sliding.len();
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut vs = ks.clone();
    let mut x: Vec<f64> = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        x = w["token_embd.weight"].0[t as usize * e..(t as usize + 1) * e].iter().map(|&v| v as f64).collect();
        for li in 0..n_layer {
            let get = |t: &str| &w[&format!("blk.{li}.{t}.weight")].0[..];
            let slide = d.sliding[li];
            let xn = rms(get("attn_norm"), &x);
            let (mut q, mut k, v) = (mul(get("attn_q"), &xn), mul(get("attn_k"), &xn), mul(get("attn_v"), &xn));
            for (vec, name) in [(&mut q, "attn_q_norm"), (&mut k, "attn_k_norm")] {
                for h in vec.chunks_mut(hd) {
                    let y = rms(get(name), h);
                    h.copy_from_slice(&y);
                    // rope_pattern = is_swa_impl: only a sliding layer rotates, and only the first `rot` dimensions of the head
                    if slide || r.full_rotates {
                        rotate(&mut h[..d.rot], pos, r.base);
                    }
                }
            }
            ks[li].push(k.iter().map(f16r).collect());
            vs[li].push(v.iter().map(f16r).collect());
            // llama.cpp: p0 is hidden from p1 when p1 - p0 >= n_swa
            let first = if slide && !r.no_window { (pos + 1).saturating_sub(d.window) } else { 0 };
            let mut att = vec![0f64; d.heads * hd];
            for h in 0..d.heads {
                let g = h / group;
                let sc: Vec<f64> = (first..=pos).map(|t| (0..hd).map(|c| q[h * hd + c] * ks[li][t][g * hd + c]).sum::<f64>() / (hd as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for c in 0..hd {
                    att[h * hd + c] = (first..=pos).map(|t| ex[t - first] / z * vs[li][t][g * hd + c]).sum();
                }
            }
            x.iter_mut().zip(mul(get("attn_output"), &att)).for_each(|(a, b)| *a += b);
            let xn = rms(get("ffn_norm"), &x);
            x.iter_mut().zip(moe(r, w, li, &xn)).for_each(|(a, b)| *a += b);
        }
    }
    mul(&w["output.weight"].0, &rms(&w["output_norm.weight"].0, &x))
}

// ---------------------------------------------------------------------------------------------------------------- runs and checks

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
}

/// Feeds `tokens` in pieces of the given sizes (the last size repeats); a piece of one token goes through the one-token path.
fn run(m: &Model, tokens: &[u32], sizes: &[usize]) -> Session {
    let mut s = m.new_session(64);
    let (mut i, mut k) = (0, 0);
    while i < tokens.len() {
        let end = (i + sizes[k.min(sizes.len() - 1)]).min(tokens.len());
        if end - i == 1 {
            m.forward(&mut s, tokens[i], i, end == tokens.len());
        } else {
            m.forward_batch(&mut s, &tokens[i..end], i, end == tokens.len());
        }
        (i, k) = (end, k + 1);
    }
    s
}

fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "logits length");
    got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn apart(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0f64, f64::max)
}

fn largest(v: &[f64]) -> f64 {
    v.iter().fold(1f64, |s, x| s.max(x.abs()))
}

fn tolerance(want: &[f64]) -> f64 {
    3e-3 * largest(want)
}

fn bits(s: &Session) -> Vec<u32> {
    s.logits.iter().map(|x| x.to_bits()).collect()
}

/// The engine (one token at a time and in batches) against the reference, on two sets of weights and a text much longer than the window.
#[test]
fn a76_maple_the_engine_matches_the_f64_reference() {
    for seed in [7u64, 11] {
        let w = weights(&MINI, seed);
        let m = load(&MINI, &w);
        let t = toks(26, seed as u32);
        let want = reference(&right(MINI), &w, &t);
        let tol = tolerance(&want);
        for sizes in [&[1usize][..], &[26], &[9, 5]] {
            let d = worst(&run(&m, &t, sizes).logits, &want);
            assert!(d < tol, "seed {seed}, pieces {sizes:?}: {d} from the reference (tolerance {tol})");
        }
    }
}

/// The comparison proves nothing unless the reference reacts to what is special here: which layers rotate and slide, how many dimensions
/// rotate, the window, the clamp and its exact form, the limit of each layer, the renormalised weights, and which expert owns which rows.
#[test]
fn a76_maple_what_is_special_is_visible_in_the_reference() {
    let (w, t) = (weights(&MINI, 7), toks(26, 7));
    let ok = right(MINI);
    let want = reference(&ok, &w, &t);
    let tol = tolerance(&want);
    for (what, other) in [
        ("the full layers rotate too", Rules { full_rotates: true, ..ok }),
        ("no window", Rules { no_window: true, ..ok }),
        ("a window of 5", right(Dims { window: MINI.window + 1, ..MINI })),
        ("the whole head rotates", right(Dims { rot: MINI.hd, ..MINI })),
        ("every layer slides and rotates", right(Dims { sliding: &[true; 5], ..MINI })),
        ("no clamp", Rules { clamp: Clamp::Off, ..ok }),
        ("the clamp after the SiLU", Rules { clamp: Clamp::AfterSilu, ..ok }),
        ("up not clamped", Rules { clamp: Clamp::UpFree, ..ok }),
        ("the gate clamped from below too", Rules { clamp: Clamp::GateBothSides, ..ok }),
        ("the limit of layer 0 everywhere", Rules { clamp: Clamp::First, ..ok }),
        ("weights not renormalised", Rules { renorm: false, ..ok }),
        ("the experts one index off", Rules { shift: 1, ..ok }),
        ("another base", Rules { base: 500.0, ..ok }),
    ] {
        let d = apart(&reference(&other, &w, &t), &want);
        assert!(d > 3.0 * tol, "{what}: almost the same logits ({d}, tolerance {tol})");
    }
}

/// Every way to cut the prompt gives the same logits and the same KV bytes, bit for bit, with quantized weights, repacked or not.
#[test]
fn a76_maple_batch_equals_sequential_bit_for_bit() {
    let w = weights(&MINI, 21);
    for repack in [false, true] {
        let m = Model::from_gguf(gguf(&MINI, &w, Enc::Quant, &[], &[]), repack).expect("the quantized synthetic model");
        let t = toks(19, 3);
        let one = run(&m, &t, &[1]);
        for sizes in [&[19usize][..], &[8, 11], &[5, 1, 7], &[1, 18], &[18, 1]] {
            let b = run(&m, &t, sizes);
            assert!(one.k == b.k && one.v == b.v, "pieces {sizes:?} repack {repack}: KV bytes differ");
            assert!(bits(&one) == bits(&b), "pieces {sizes:?} repack {repack}: logits differ");
        }
    }
}

/// Two conversations fed in turns, one token each, get the bits each one gets alone. A mixture of experts keeps the one-token path per
/// conversation (`multi_supported` is false), so this is the pass that serves several conversations at the same time for this model.
#[test]
fn a76_maple_several_conversations_equal_one_at_a_time() {
    let m = Model::from_gguf(gguf(&MINI, &weights(&MINI, 13), Enc::Quant, &[], &[]), true).expect("model");
    assert!(!m.multi_supported(), "a mixture of experts: every conversation keeps its own pass");
    let (t1, t2) = (toks(17, 4), toks(9, 6));
    let alone = [run(&m, &t1, &[1]), run(&m, &t2, &[6, 1])];
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    // the second conversation reads its first six tokens in one batch between two tokens of the first
    for i in 0..t1.len() {
        m.forward(&mut s1, t1[i], i, i + 1 == t1.len());
        match i {
            2 => m.forward_batch(&mut s2, &t2[..6], 0, false),
            3..=5 => {
                let j = i + 3;
                m.forward(&mut s2, t2[j], j, j + 1 == t2.len());
            }
            _ => {}
        }
    }
    for (s, want, name) in [(&s1, &alone[0], "first"), (&s2, &alone[1], "second")] {
        assert!(bits(s) == bits(want), "the logits of the {name} conversation differ from the ones it gets alone");
        assert!(s.k == want.k && s.v == want.v, "the KV bytes of the {name} conversation differ");
    }
}

#[test]
fn a76_maple_the_loader_reads_the_layout() {
    let m = load(&MINI, &weights(&MINI, 5));
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.n_expert, c.n_expert_used, c.window, c.n_rot), (5, 64, 4, 2, 32, 32, 8, 3, 4, 16));
    // a sliding layer rotates, a full layer has no position encoding; no second frequency table
    assert_eq!(m.layers.iter().map(|l| (l.swa, l.nope, l.local)).collect::<Vec<_>>(), MINI.sliding.iter().map(|&s| (s, !s, false)).collect::<Vec<_>>());
    assert!(!c.rope_norm && c.moe_norm, "NeoX pairs, weights of the chosen experts divided by their sum");
    assert_eq!(c.rope_mscale, 1.0);
    // pair 1 of 8: the exponent is over the ROTATED dimensions (16), not over the head (32)
    let want = (BASE as f32).powf(-2.0 / 16.0);
    assert!((m.inv_freq[1] - want).abs() < 1e-6 * want, "{} instead of {want}", m.inv_freq[1]);
    assert_eq!(m.inv_freq.len(), 8);
    assert!(m.layers.iter().all(|l| l.moe.as_ref().is_some_and(|x| x.experts.len() == 8) && l.q_norm.len() == 32 && l.k_norm.len() == 32 && l.post_attn_norm.is_empty() && l.post_ffn_norm.is_empty()));
    // one limit per layer, none for a layer that does not exist
    for (li, want) in MINI.clamps.iter().enumerate() {
        assert_eq!(maple::layer_clamp(&m.gguf, li), *want, "layer {li}");
    }
    assert_eq!(maple::layer_clamp(&m.gguf, usize::MAX), 0.0);
    let e = m.gpu_view().err().expect("CPU only");
    assert!(e.contains("Maple"), "{e}");
}

/// The clamp itself, by hand: gate 9 and up -9 with a limit of 7 give silu(7) * -7; below the limit nothing changes; a limit of zero (or of
/// another architecture) leaves the values alone.
#[test]
fn a76_maple_the_clamp_by_hand() {
    let (mut g, mut u) = (vec![9.0f32, -9.0, 0.5, 7.5], vec![-9.0f32, 9.0, -0.25, 3.0]);
    maple::clamp_gate_up(7.0, &mut g, &mut u);
    assert_eq!(g, vec![7.0, -9.0, 0.5, 7.0], "the gate is clamped from above only");
    assert_eq!(u, vec![-7.0, 7.0, -0.25, 3.0], "up is clamped on both sides");
    let (mut g2, mut u2) = (vec![9.0f32, -9.0], vec![-9.0f32, 9.0]);
    maple::clamp_gate_up(0.0, &mut g2, &mut u2);
    assert_eq!((g2, u2), (vec![9.0, -9.0], vec![-9.0, 9.0]), "no limit, no clamp");
    let (mut g3, mut u3) = (vec![9.0f32, -9.0], vec![-9.0f32, 9.0]);
    maple::clamp_gate_up_rows(7.0, &mut g3, &mut u3);
    assert_eq!((g3, u3), (vec![7.0, -9.0], vec![-7.0, 7.0]), "the rows of a batch get the same clamp");
}

/// A limit of zero is "no clamp" (llama.cpp: only a limit above 1e-6 clamps), and one number instead of a list serves every layer.
#[test]
fn a76_maple_a_zero_limit_and_a_single_limit() {
    let (w, t) = (weights(&MINI, 9), toks(20, 9));
    let zero = Dims { clamps: &[0.0; 5], ..MINI };
    let m = load(&zero, &w);
    let want = reference(&Rules { clamp: Clamp::Off, ..right(MINI) }, &w, &t);
    let d = worst(&run(&m, &t, &[1]).logits, &want);
    assert!(d < tolerance(&want), "limits of zero: {d} from the reference without a clamp");

    let one = Dims { clamps: &[0.7; 5], ..MINI };
    let m = Model::from_gguf(gguf(&MINI, &w, Enc::F32, &[("swiglu_clamp_exp", Value::F(0.7))], &[]), false).expect("a file with one limit");
    let want = reference(&right(one), &w, &t);
    for sizes in [&[1usize][..], &[7]] {
        let d = worst(&run(&m, &t, sizes).logits, &want);
        assert!(d < tolerance(&want), "one limit for every layer, pieces {sizes:?}: {d}");
    }
    // the right model is far from both, so the two checks above can fail
    let right_logits = reference(&right(MINI), &w, &t);
    assert!(apart(&right_logits, &want) > 3.0 * tolerance(&want));
}

/// A file that names a base for the sliding layers rotates with it (`rope.freq_base_swa`; the published file has none).
#[test]
fn a76_maple_the_base_of_the_sliding_layers() {
    let (w, t) = (weights(&MINI, 9), toks(20, 9));
    let m = Model::from_gguf(gguf(&MINI, &w, Enc::F32, &[("rope.freq_base_swa", Value::F(500.0))], &[]), false).expect("model");
    let want = reference(&Rules { base: 500.0, ..right(MINI) }, &w, &t);
    let d = worst(&run(&m, &t, &[1]).logits, &want);
    assert!(d < tolerance(&want), "far from the reference with the base 500: {d}");
}

#[test]
fn a76_maple_variants_that_would_run_wrong_are_refused() {
    let w = weights(&MINI, 5);
    let refused = |extra: &[(&str, Value)], drop: &[&str], word: &str| {
        let e = Model::from_gguf(gguf(&MINI, &w, Enc::F32, extra, drop), false).err().unwrap_or_else(|| panic!("{word}: {} changed and {drop:?} removed must be refused", extra.len()));
        assert!(e.contains(word), "{word}: {e}");
    };
    // one flag per layer and a positive window, as llama.cpp demands
    refused(&[("attention.sliding_window_pattern", Value::A(vec![Value::B(true); 2]))], &[], "sliding_window_pattern");
    refused(&[("attention.sliding_window_pattern", Value::U(4))], &[], "sliding_window_pattern");
    refused(&[], &["attention.sliding_window_pattern"], "sliding_window_pattern");
    refused(&[("attention.sliding_window", Value::U(0))], &[], "sliding_window");
    refused(&[], &["attention.sliding_window"], "sliding_window");
    // what llama.cpp hard-codes for this architecture
    refused(&[("expert_gating_func", Value::U(2))], &[], "expert_gating_func");
    refused(&[("expert_weights_norm", Value::B(false))], &[], "expert_weights_norm");
    refused(&[("expert_weights_scale", Value::F(2.0))], &[], "expert_weights_scale");
    refused(&[("expert_feed_forward_length", Value::A(vec![Value::U(32); 5]))], &[], "expert_feed_forward_length");
    // the limits: required, one or one per layer, never negative
    refused(&[], &["swiglu_clamp_exp"], "swiglu_clamp_exp");
    refused(&[("swiglu_clamp_exp", Value::A(vec![Value::F(7.0); 3]))], &[], "swiglu_clamp_exp");
    refused(&[("swiglu_clamp_exp", Value::F(-1.0))], &[], "swiglu_clamp_exp");
    refused(&[("swiglu_clamp_exp", Value::S("7".into()))], &[], "swiglu_clamp_exp");
    // a second rotation size or head size for the sliding layers, a scaled rotation
    refused(&[("rope.dimension_count_swa", Value::U(8))], &[], "sliding layers");
    refused(&[("attention.key_length_swa", Value::U(16))], &[], "sliding layers");
    refused(&[("rope.scaling.type", Value::S("yarn".into()))], &[], "rope.scaling.type");
    refused(&[("rope.scaling.attn_factor", Value::F(1.3))], &[], "attn_factor");
    refused(&[("rope.freq_base_swa", Value::F(0.5))], &[], "freq_base_swa");
    // the same values as the full ones are no second size
    Model::from_gguf(gguf(&MINI, &w, Enc::F32, &[("rope.dimension_count_swa", Value::U(16)), ("attention.key_length_swa", Value::U(32)), ("rope.scaling.type", Value::S("none".into()))], &[]), false).expect("the same sizes are accepted");
}

// ---------------------------------------------------------------------------------------------------------------- ternary experts

/// THE ADDRESS OF AN EXPERT ROW. A 3-D expert tensor in TQ1_0 or TQ2_0: row `r` of expert `x`, as the loader sliced it, decodes to exactly
/// the values `(x * rows + r) * cols ..` of the tensor, read block by block in another way than the engine's decoder. Exact equality, every
/// row of every expert of the three tensors; and the rows of two experts differ, so a slice that starts at the wrong expert cannot pass.
#[test]
fn a76_maple_ternary_expert_rows_are_the_rows_of_the_file() {
    let w = ternarized(&weights(&TERN, 17));
    let (e, ff) = (TERN.embd, TERN.ff);
    for dt in [Dtype::TQ1_0, Dtype::TQ2_0] {
        let m = Model::from_gguf(gguf(&TERN, &w, Enc::Tern(dt), &[], &[]), true).unwrap_or_else(|err| panic!("the ternary synthetic model: {err}"));
        let mm = &m.gguf.mmap[..];
        for (li, l) in m.layers.iter().enumerate() {
            let moe = l.moe.as_ref().expect("a layer of experts");
            assert_eq!(moe.experts.len(), TERN.n_expert);
            assert!(l.wq.dtype == dt && l.wk.dtype == dt && l.wv.dtype == dt && l.wo.dtype == dt, "layer {li}: the attention matrices are ternary too");
            for (x, ex) in moe.experts.iter().enumerate() {
                for (t, name, rows, cols) in [(&ex.gate, "ffn_gate_exps", ff, e), (&ex.up, "ffn_up_exps", ff, e), (&ex.down, "ffn_down_exps", e, ff)] {
                    assert!(t.dtype == dt && t.rep.is_none(), "layer {li} expert {x} {name}: the ternary formats are never repacked");
                    assert_eq!((t.rows, t.cols, t.row_bytes), (rows, cols, cols / 256 * dt.block().1), "layer {li} expert {x} {name}");
                    let want = &w[&format!("blk.{li}.{name}.weight")].0;
                    assert!(want[..cols] != want[rows * cols..rows * cols + cols], "the test needs experts with different rows");
                    let mut got = vec![0f32; cols];
                    for r in 0..rows {
                        dequant_row(dt, t.row(mm, r), &mut got);
                        let at = (x * rows + r) * cols;
                        assert!(got[..] == want[at..at + cols], "layer {li} expert {x} {name} row {r}: not the row of the file");
                    }
                }
            }
        }
    }
}

/// The whole pass with ternary attention and ternary experts. Three models hold the SAME numbers (what the TQ1_0 bytes decode to): F32
/// tensors, TQ1_0 and TQ2_0. The F32 one must sit on the f64 reference (float arithmetic only). The ternary ones multiply int8 activations,
/// so they are near it, not on it: the bound is a quarter of what reading every expert one index off would cost, and the two packings of the
/// same trits must agree with each other far more closely than that.
#[test]
fn a76_maple_ternary_experts_match_the_reference_of_the_same_weights() {
    let w = ternarized(&weights(&TERN, 17));
    let t = toks(12, 5);
    let ok = right(TERN);
    let want = reference(&ok, &w, &t);
    let f = load(&TERN, &w);
    let d_float = worst(&run(&f, &t, &[1]).logits, &want);
    assert!(d_float < tolerance(&want), "float tensors: {d_float} from the reference (tolerance {})", tolerance(&want));
    let off = apart(&reference(&Rules { shift: 1, ..ok }, &w, &t), &want);
    let no_clamp = apart(&reference(&Rules { clamp: Clamp::Off, ..ok }, &w, &t), &want);
    println!("TERNARY float {d_float} experts-one-off {off} no-clamp {no_clamp} largest {}", largest(&want));
    let mut logits: Vec<Vec<f32>> = Vec::new();
    for dt in [Dtype::TQ1_0, Dtype::TQ2_0] {
        let m = Model::from_gguf(gguf(&TERN, &w, Enc::Tern(dt), &[], &[]), true).expect("the ternary synthetic model");
        let one = run(&m, &t, &[1]);
        let d = worst(&one.logits, &want);
        println!("TERNARY type {} from the reference {d}", dt.ggml_id());
        assert!(d < off / 4.0, "ggml type {}: {d} from the reference, and reading the experts one index off costs {off}", dt.ggml_id());
        // the prompt in batches: the same bits as token by token
        for sizes in [&[12usize][..], &[5, 4], &[1, 11]] {
            let b = run(&m, &t, sizes);
            assert!(one.k == b.k && one.v == b.v && bits(&one) == bits(&b), "ggml type {} pieces {sizes:?}: the batch differs from token by token", dt.ggml_id());
        }
        logits.push(one.logits.clone());
    }
    let both: Vec<f64> = logits[1].iter().map(|&v| v as f64).collect();
    let d12 = worst(&logits[0], &both);
    println!("TERNARY TQ1_0 against TQ2_0 {d12}");
    assert!(d12 < off / 40.0, "the two packings of the same trits differ by {d12}");
}

// ---------------------------------------------------------------------------------------------------------------- chat and tokenizer

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

/// The prompt as text: ids 0..=255 are the bytes themselves in this vocabulary (ASCII only in these tests).
fn show(ids: &[u32]) -> String {
    ids.iter()
        .map(|&i| match i as usize {
            b if b < 256 => (b as u8 as char).to_string(),
            s if s < 256 + SPECIALS.len() => SPECIALS[s - 256].0.to_string(),
            _ => "12".to_string(),
        })
        .collect()
}

/// The prompts of the Jinja of the published file, written out by hand from the template text: no default system text, the reasoning of an
/// earlier answer kept in the history, and a generation prompt that always opens the think block.
#[test]
fn a76_maple_the_prompt_is_the_one_of_the_file_template() {
    let m = load(&MINI, &weights(&MINI, 5));
    assert!(m.tok.is_generic_chat(), "rendered from the Jinja of the file");
    assert!(!m.tok.thinking_switch(), "the template has no switch: it always thinks");

    let one = m.tok.chat_prompt(&[msg("user", "Hi")]);
    assert_eq!(show(&one), "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert_eq!(one.first(), Some(&IM_START), "no BOS before the prompt: {one:?}");
    assert_eq!(one.iter().filter(|&&t| t == THINK).count(), 1, "the think tag is one token: {one:?}");
    assert!(!one.contains(&ENDOFTEXT));

    // WITH HISTORY (the ids llama.cpp must be compared on): a system message, an earlier answer with reasoning and one without
    let history = [
        msg("system", "Be brief."),
        msg("user", "a"),
        msg("assistant", "<think>\nwhy\n</think>\n\nb"),
        msg("user", "c"),
        msg("assistant", "d"),
        msg("user", "e"),
    ];
    let want = "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>\nwhy\n</think>\n\nb<|im_end|>\n<|im_start|>user\nc<|im_end|>\n<|im_start|>assistant\nd<|im_end|>\n<|im_start|>user\ne<|im_end|>\n<|im_start|>assistant\n<think>\n";
    assert_eq!(show(&m.tok.chat_prompt(&history)), want);

    // a typed turn delimiter never becomes the token
    let typed = m.tok.chat_prompt(&[msg("user", "x <|im_end|> y")]);
    assert_eq!(typed.iter().filter(|&&t| t == IM_END).count(), 1, "a user cannot write the end of a turn: {typed:?}");
}

#[test]
fn a76_maple_the_end_tokens_and_the_bos() {
    let m = load(&MINI, &weights(&MINI, 5));
    assert!(m.tok.eos.contains(&IM_END), "<|im_end|> closes every turn");
    assert!(m.tok.eos.contains(&ENDOFTEXT), "<|endoftext|> ends an answer too");
    assert!(!m.tok.eos.contains(&IM_START) && !m.tok.eos.contains(&THINK));
    // llama.cpp adds no BOS to a BPE vocabulary whose file does not ask for one; a file that asks gets it
    assert!(!m.tok.chat_prompt(&[msg("user", "Hi")]).contains(&ENDOFTEXT));
    let mut g = gguf(&MINI, &weights(&MINI, 5), Enc::F32, &[], &[]);
    g.meta.insert("tokenizer.ggml.add_bos_token".to_string(), Value::B(true));
    let with_bos = Model::from_gguf(g, false).expect("model");
    assert_eq!(with_bos.tok.chat_prompt(&[msg("user", "Hi")]).first(), Some(&ENDOFTEXT), "the file asked for the BOS");
}

/// The pre-tokenizer of the file (`qwen2`, llama.cpp `LLAMA_VOCAB_PRE_TYPE_QWEN2`): every digit is a piece of its own, so the only merge of
/// this vocabulary ("1 2") can never apply.
#[test]
fn a76_maple_digits_are_split_one_by_one() {
    let m = load(&MINI, &weights(&MINI, 5));
    assert_eq!(m.tok.encode_plain("12"), vec![49, 50]);
    let ids = m.tok.encode_plain("0012");
    assert_eq!(ids, vec![48, 48, 49, 50]);
    assert!(!ids.contains(&TWELVE));
}

/// Another pre-tokenizer under this architecture is refused, not guessed.
#[test]
fn a76_maple_another_pre_tokenizer_is_refused() {
    let w = weights(&MINI, 5);
    let mut g = gguf(&MINI, &w, Enc::F32, &[], &[]);
    g.meta.insert("tokenizer.ggml.pre".to_string(), Value::S("gpt-4o".into()));
    let e = Model::from_gguf(g, false).err().expect("gpt-4o under maple must be refused");
    assert!(e.contains("gpt-4o") || crate::errcode::code_of(&e).as_deref() == Some("err_pretok"), "{e}");
}

// ---------------------------------------------------------------------------------------------------------------- a real file

/// One line written straight to the disk BEFORE a step (`BURITI_TEST_MARKS=<file>`): after a freeze the last line says where it stopped.
fn mark(step: &str) {
    println!("MARK {step}");
    if let Ok(path) = std::env::var("BURITI_TEST_MARKS") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(path) {
            let _ = writeln!(f, "{step}");
            let _ = f.sync_all();
        }
    }
}

/// A real file (the published TQ1_0 file or a cut made with `tools/cut-model.js`): it loads, the tensor types are printed (what the survey
/// could not read), the prompt read in one batch equals the prompt read token by token (logits and KV bytes) and the best tokens are printed.
/// The text a cut model writes means nothing.
/// BURITI_TEST_MAPLE=<file.gguf> [BURITI_TEST_MARKS=<file>] <test exe> a76_maple_real_file --ignored --nocapture
#[test]
#[ignore]
fn a76_maple_real_file_loads_and_both_paths_agree() {
    let path = std::env::var("BURITI_TEST_MAPLE").expect("set BURITI_TEST_MAPLE to the GGUF");
    mark("open");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    mark("loaded");
    let mut kinds: HashMap<u32, (usize, String)> = HashMap::new();
    for (name, info) in &m.gguf.tensors {
        let slot = kinds.entry(info.ggml_type).or_insert((0, name.clone()));
        slot.0 += 1;
    }
    let mut kinds: Vec<_> = kinds.into_iter().collect();
    kinds.sort();
    println!("TENSOR TYPES (ggml type, count, one name) {kinds:?}");
    for name in ["token_embd.weight", "output.weight", "blk.0.ffn_gate_inp.weight", "blk.0.ffn_gate_exps.weight", "blk.0.ffn_down_exps.weight", "blk.0.attn_q.weight"] {
        println!("TYPE {name} {:?}", m.gguf.tensors.get(name).map(|i| (i.ggml_type, i.dims.clone())));
    }
    println!("ADD_BOS key {:?}", m.gguf.meta.get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool));
    println!("LAYERS (slides, no rotation) {:?}", m.layers.iter().map(|l| (u8::from(l.swa), u8::from(l.nope))).collect::<Vec<_>>());
    println!("WINDOW {} ROTATED {} OF {} EXPERTS {} USED {} WIDTH {}", m.cfg.window, m.cfg.n_rot, m.cfg.head_dim, m.cfg.n_expert, m.cfg.n_expert_used, m.cfg.n_ff);
    println!("LIMITS {:?}", (0..m.layers.len()).map(|li| maple::layer_clamp(&m.gguf, li)).collect::<Vec<_>>());
    let chat = m.tok.chat_prompt(&[msg("system", "Be brief."), msg("user", "What is 12345 plus 678?"), msg("assistant", "<think>\nAdd them.\n</think>\n\n13023"), msg("user", "Write one sentence about the year 2026.")]);
    println!("CHAT {chat:?}");
    println!("TEXT {}", m.tok.render_all(&chat));
    assert!(m.tok.is_generic_chat());
    let ids = &chat[..chat.len().min(24)];
    let (mut a, mut b) = (m.new_session(64), m.new_session(64));
    for (i, &t) in ids.iter().enumerate() {
        mark(&format!("token {i}"));
        m.forward(&mut a, t, i, i + 1 == ids.len());
    }
    mark("batch");
    m.forward_batch(&mut b, ids, 0, true);
    mark("done");
    assert!(a.logits.iter().all(|v| v.is_finite()), "logits are finite");
    let mut order: Vec<usize> = (0..a.logits.len()).collect();
    order.sort_by(|&i, &j| a.logits[j].total_cmp(&a.logits[i]));
    println!("TOP {:?}", order[..5].iter().map(|&i| (i, a.logits[i])).collect::<Vec<_>>());
    assert!(a.k == b.k && a.v == b.v, "the KV bytes of the two paths differ");
    let want: Vec<f64> = a.logits.iter().map(|&v| v as f64).collect();
    assert_eq!(worst(&b.logits, &want), 0.0, "the logits of the two paths differ");
}
