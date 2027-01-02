//! Spark-X2.5 (`spark25.rs`, a76): a synthetic mini-model held in memory against a naive f64 reference written from the llama.cpp sources at
//! b13683 (MIT) and not from the engine (`src/models/spark2-5.cpp`: the order of the operations, no norm on Q and K, the gate of the heads read
//! from the normed attention input and applied before `attn_output`, the exact GELU on the gate branch; `llama-model.cpp` `get_rope_params` and
//! ggml `ggml_compute_forward_rope_flt` for the rotated part of a head and its base per kind of layer; `llama-hparams.h` `is_masked_swa`), the
//! error function against a series, the loader's refusals, the pre-tokenizer on hand-worked texts, the prompt of the Jinja of the published
//! GGUF, and one ignored test for a real file or a cut of it.
//! THE REFERENCE WAS WRITTEN BY THE AUTHOR OF THE ENGINE CODE: it repeats the author's reading of llama.cpp. Only the real file against
//! llama-server decides. NOT covered here: any number of llama.cpp, the real vocabulary and the types of its tokens.
//! Planted bugs: see `spark25.rs` (`BURITI_PLANT_A76_SPARK`).

use std::collections::HashMap;

use super::spark25;
use super::Model;
use crate::engine::ChatMsg;
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::f16_to_f32;
use crate::quantize::kernels::{quantize_row, row_size};

const TEMPLATE_17: &str = include_str!("../../tools/fixtures/templates/spark-x2.5-1.7b.jinja");
const TEMPLATE_4B: &str = include_str!("../../tools/fixtures/templates/spark-x2.5-4b.jinja");
/// Five layers with an irregular list of kinds (the published files: three sliding, one full, repeated).
const SLIDING: [bool; 5] = [true, true, false, true, false];
const WINDOW: usize = 4;
const EMBD: usize = 64;
const FF: usize = 96;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 16;
const EPS: f64 = 1e-6;
/// The full layers rotate half of a head, the sliding ones all of it (the published files: 64 and 256 of 256).
const ROT_FULL: usize = 8;
const ROT_SWA: usize = 16;
const BASE: f64 = 5_000.0;
const BASE_SWA: f64 = 100.0;

/// The control tokens after the 256 byte tokens (the names the template of the published files writes), then the token "12" of the only merge.
const SPECIALS: [&str; 8] = ["<\u{ff5c}start\u{2581}of\u{2581}sentence\u{ff5c}>", "<\u{ff5c}end\u{2581}of\u{2581}sentence\u{ff5c}>", "<|System|>", "<|User|>", "<|Bot|>", "<|Tool|>", "<think>", "</think>"];
const BOS: u32 = 256;
const EOS: u32 = 257;
const SYSTEM: u32 = 258;
const USER: u32 = 259;
const BOT: u32 = 260;
const THINK: u32 = 262;
const THINK_END: u32 = 263;
const TWELVE: u32 = 264;
const VOCAB: usize = 265;

#[derive(Clone, Copy, PartialEq)]
enum Gate {
    PerHead,
    None,
    Reversed,
    PerElement,
}

#[derive(Clone, Copy, PartialEq)]
enum Act {
    GeluErf,
    Silu,
}

/// What changes between the right model and the wrong ones of the sensitivity test.
#[derive(Clone, Copy)]
struct Rules {
    sliding: [bool; 5],
    window: usize,
    base: f64,
    base_swa: f64,
    rot_full: usize,
    rot_swa: usize,
    gate: Gate,
    act: Act,
}

const RIGHT: Rules = Rules { sliding: SLIDING, window: WINDOW, base: BASE, base_swa: BASE_SWA, rot_full: ROT_FULL, rot_swa: ROT_SWA, gate: Gate::PerHead, act: Act::GeluErf };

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
    for t in SPECIALS {
        tokens.push(t.into());
        types.push(Value::U(3));
    }
    tokens.push("12".into());
    types.push(Value::U(1));
    assert_eq!(tokens.len(), VOCAB);
    (tokens, types)
}

/// Name -> values and GGUF dims (columns first).
type Weights = HashMap<String, (Vec<f32>, Vec<usize>)>;

fn weights(seed: u64) -> Weights {
    let mut rng = Rng(seed);
    let mut w: Weights = HashMap::new();
    let (qd, kd) = (HEADS * HD, KV_HEADS * HD);
    let mut put = |name: String, dims: Vec<usize>, scale: f32, offset: f32| {
        let n = dims.iter().product::<usize>();
        w.insert(name, ((0..n).map(|_| offset + scale * rng.next()).collect(), dims));
    };
    // rows of random values with a spread that keeps every product near 1
    let s = |cols: usize| 1.7 / (cols as f32).sqrt();
    // tied: the file has no output.weight, the head reads this tensor
    put("token_embd.weight".into(), vec![EMBD, VOCAB], 0.6, 0.0);
    put("output_norm.weight".into(), vec![EMBD], 0.2, 1.0);
    for i in 0..SLIDING.len() {
        let p = |t: &str| format!("blk.{i}.{t}.weight");
        put(p("attn_norm"), vec![EMBD], 0.2, 1.0);
        put(p("ffn_norm"), vec![EMBD], 0.2, 1.0);
        put(p("attn_q"), vec![EMBD, qd], s(EMBD), 0.0);
        put(p("attn_k"), vec![EMBD, kd], s(EMBD), 0.0);
        put(p("attn_v"), vec![EMBD, kd], s(EMBD), 0.0);
        // one row per head; a wider spread, so that the gates of the heads of one token are far apart (about 0.1 to 0.9)
        put(p("attn_gate"), vec![EMBD, HEADS], 2.0 * s(EMBD), 0.0);
        put(p("attn_output"), vec![qd, EMBD], s(qd), 0.0);
        put(p("ffn_gate"), vec![EMBD, FF], s(EMBD), 0.0);
        put(p("ffn_up"), vec![EMBD, FF], s(EMBD), 0.0);
        put(p("ffn_down"), vec![FF, EMBD], s(FF), 0.0);
    }
    w
}

/// The file. `quant`: Q4_0 and Q8_0 matrices instead of F32 (for the bit equality of the paths). `extra` replaces or adds `spark2_5.` keys, `drop`
/// removes them.
fn gguf_with(w: &Weights, quant: bool, extra: &[(&str, Value)], drop: &[&str], template: &str) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let s = |x: &str| Value::S(x.into());
    let u = |x: usize| Value::U(x as u64);
    let mut kv: Vec<(String, Value)> = vec![
        ("block_count".into(), u(SLIDING.len())),
        ("context_length".into(), u(4096)),
        ("embedding_length".into(), u(EMBD)),
        ("feed_forward_length".into(), u(FF)),
        ("attention.head_count".into(), u(HEADS)),
        ("attention.head_count_kv".into(), u(KV_HEADS)),
        ("attention.key_length".into(), u(HD)),
        ("attention.value_length".into(), u(HD)),
        ("attention.layer_norm_rms_epsilon".into(), Value::F(EPS)),
        ("attention.sliding_window".into(), u(WINDOW)),
        ("attention.sliding_window_pattern".into(), Value::A(SLIDING.iter().map(|x| Value::B(*x)).collect())),
        ("rope.freq_base".into(), Value::F(BASE)),
        ("rope.freq_base_swa".into(), Value::F(BASE_SWA)),
        ("rope.dimension_count".into(), u(ROT_FULL)),
        ("rope.dimension_count_swa".into(), u(ROT_SWA)),
    ];
    for (k, v) in extra {
        kv.retain(|(n, _)| n != k);
        kv.push((k.to_string(), v.clone()));
    }
    kv.retain(|(n, _)| !drop.contains(&n.as_str()));
    b.set("general.architecture", s("spark2_5"));
    for (k, v) in kv {
        b.set(&format!("spark2_5.{k}"), v);
    }
    let (tokens, types) = vocab();
    b.set("tokenizer.ggml.model", s("gpt2"));
    b.set("tokenizer.ggml.pre", s("spark2_5"));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(vec![s("1 2")]));
    b.set("tokenizer.ggml.bos_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(EOS)));
    // no tokenizer.ggml.add_bos_token (whether the published files carry one was not read: the key sits after the token list)
    b.set("tokenizer.chat_template", s(template));
    let mut names: Vec<&String> = w.keys().collect();
    names.sort();
    for name in names {
        let (v, dims) = &w[name];
        let dtype = if !quant || dims.len() == 1 {
            Dtype::F32
        } else if name.contains("ffn_gate") || name.contains("ffn_up") {
            Dtype::Q4_0
        } else {
            Dtype::Q8_0
        };
        let bytes: Vec<u8> = if dtype == Dtype::F32 {
            v.iter().flat_map(|x| x.to_le_bytes()).collect()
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

fn gguf(w: &Weights, quant: bool, extra: &[(&str, Value)], drop: &[&str]) -> Gguf {
    gguf_with(w, quant, extra, drop, TEMPLATE_17)
}

fn load(w: &Weights) -> Model {
    Model::from_gguf(gguf(w, false, &[], &[]), false).unwrap_or_else(|e| panic!("the synthetic spark2_5 model: {e}"))
}

// ---------------------------------------------------------------------------------------------------------------- f64 reference

fn mul(m: &[f32], x: &[f64]) -> Vec<f64> {
    m.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn rms(g: &[f32], x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(g).map(|(a, g)| a / (ms + EPS).sqrt() * *g as f64).collect()
}

/// The error function by its series with positive terms, `2/sqrt(pi) e^(-x^2) sum 2^n x^(2n+1) / (1 3 5 .. (2n+1))`: nothing in common with the
/// rational approximations of the engine.
fn erf_series(x: f64) -> f64 {
    let a = x.abs();
    if a == 0.0 {
        return 0.0;
    }
    if a > 6.5 {
        return x.signum();
    }
    let (mut term, mut sum) = (a, a);
    for n in 1..500 {
        term *= 2.0 * a * a / (2 * n + 1) as f64;
        sum += term;
        if term < sum * 1e-18 {
            break;
        }
    }
    (2.0 / std::f64::consts::PI.sqrt() * (-a * a).exp() * sum).copysign(x)
}

fn gelu_exact(x: f64) -> f64 {
    0.5 * x * (1.0 + erf_series(x / std::f64::consts::SQRT_2))
}

/// NeoX pairs inside the first `n_rot` values of one head: component i turns with component i + n_rot / 2; the rest of the head is left.
fn rotate(h: &mut [f64], pos: usize, base: f64, n_rot: usize) {
    for i in 0..n_rot / 2 {
        let theta = pos as f64 * base.powf(-(2.0 * i as f64) / n_rot as f64);
        let (sn, cs) = theta.sin_cos();
        let (a, b) = (h[i], h[i + n_rot / 2]);
        h[i] = a * cs - b * sn;
        h[i + n_rot / 2] = a * sn + b * cs;
    }
}

/// Logits after the last token.
fn reference(r: &Rules, w: &Weights, tokens: &[u32]) -> Vec<f64> {
    let f16r = |v: &f64| f16_to_f32(f32_to_f16(*v as f32)) as f64;
    let group = HEADS / KV_HEADS;
    let n_layer = r.sliding.len();
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut vs = ks.clone();
    let mut x: Vec<f64> = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        x = w["token_embd.weight"].0[t as usize * EMBD..(t as usize + 1) * EMBD].iter().map(|&v| v as f64).collect();
        for li in 0..n_layer {
            let get = |t: &str| &w[&format!("blk.{li}.{t}.weight")].0[..];
            let slide = r.sliding[li];
            let xn = rms(get("attn_norm"), &x);
            let (mut q, mut k, v) = (mul(get("attn_q"), &xn), mul(get("attn_k"), &xn), mul(get("attn_v"), &xn));
            let (base, n_rot) = if slide { (r.base_swa, r.rot_swa) } else { (r.base, r.rot_full) };
            for vec in [&mut q, &mut k] {
                for h in vec.chunks_mut(HD) {
                    rotate(h, pos, base, n_rot);
                }
            }
            ks[li].push(k.iter().map(f16r).collect());
            vs[li].push(v.iter().map(f16r).collect());
            // llama.cpp: p0 is hidden from p1 when p1 - p0 >= n_swa
            let first = if slide { (pos + 1).saturating_sub(r.window) } else { 0 };
            let mut att = vec![0f64; HEADS * HD];
            for h in 0..HEADS {
                let g = h / group;
                let sc: Vec<f64> = (first..=pos).map(|t| (0..HD).map(|d| q[h * HD + d] * ks[li][t][g * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for d in 0..HD {
                    att[h * HD + d] = (first..=pos).map(|t| ex[t - first] / z * vs[li][t][g * HD + d]).sum();
                }
            }
            // one sigmoid per head, from the normed input of the attention, on that head's output
            let gate: Vec<f64> = mul(get("attn_gate"), &xn).iter().map(|g| 1.0 / (1.0 + (-g).exp())).collect();
            for (d, a) in att.iter_mut().enumerate() {
                *a *= match r.gate {
                    Gate::PerHead => gate[d / HD],
                    Gate::None => 1.0,
                    Gate::Reversed => gate[HEADS - 1 - d / HD],
                    Gate::PerElement => gate[d % HEADS],
                };
            }
            x.iter_mut().zip(mul(get("attn_output"), &att)).for_each(|(a, b)| *a += b);
            let xn = rms(get("ffn_norm"), &x);
            let act: Vec<f64> = mul(get("ffn_gate"), &xn)
                .iter()
                .zip(mul(get("ffn_up"), &xn))
                .map(|(&g, u)| match r.act {
                    Act::GeluErf => gelu_exact(g) * u,
                    Act::Silu => g / (1.0 + (-g).exp()) * u,
                })
                .collect();
            x.iter_mut().zip(mul(get("ffn_down"), &act)).for_each(|(a, b)| *a += b);
        }
    }
    mul(&w["token_embd.weight"].0, &rms(&w["output_norm.weight"].0, &x))
}

// ---------------------------------------------------------------------------------------------------------------- runs and checks

fn toks(n: usize, seed: u32) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + seed * 11) % 256).collect()
}

/// Feeds `tokens` in pieces of the given sizes (the last size repeats); a piece of one token goes through the one-token path.
fn run(m: &Model, tokens: &[u32], sizes: &[usize]) -> super::Session {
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

fn tolerance(want: &[f64]) -> f64 {
    3e-3 * want.iter().fold(1f64, |s, v| s.max(v.abs()))
}

/// The engine (one token at a time and in batches) against the reference, on two sets of weights and a text much longer than the window.
#[test]
fn a76_spark_the_engine_matches_the_f64_reference() {
    for seed in [7u64, 11] {
        let w = weights(seed);
        let m = load(&w);
        let t = toks(26, seed as u32);
        let want = reference(&RIGHT, &w, &t);
        let tol = tolerance(&want);
        for sizes in [&[1usize][..], &[26], &[9, 5]] {
            let d = worst(&run(&m, &t, sizes).logits, &want);
            assert!(d < tol, "seed {seed}, pieces {sizes:?}: {d} from the reference (tolerance {tol})");
        }
    }
}

/// The comparison proves nothing unless the reference reacts to what is special here. (A port of this reference to another language, run while the
/// test was written, put every variant below between 24 and 450 tolerances away; the tanh GELU is only 0.1 to 0.2 tolerances away, so it is
/// judged by `a76_spark_the_gelu_is_the_exact_one`, not here.)
#[test]
fn a76_spark_the_new_pieces_are_visible_in_the_reference() {
    let (w, t) = (weights(7), toks(26, 7));
    let right = reference(&RIGHT, &w, &t);
    let tol = tolerance(&right);
    for (what, other) in [
        ("all layers full", Rules { sliding: [false; 5], ..RIGHT }),
        ("the kinds swapped", Rules { sliding: [false, false, true, false, true], ..RIGHT }),
        ("no gate", Rules { gate: Gate::None, ..RIGHT }),
        ("the gates of the heads reversed", Rules { gate: Gate::Reversed, ..RIGHT }),
        ("one gate per element", Rules { gate: Gate::PerElement, ..RIGHT }),
        ("a window of 5", Rules { window: WINDOW + 1, ..RIGHT }),
        ("the sliding layers rotate half a head", Rules { rot_swa: ROT_FULL, ..RIGHT }),
        ("the full layers rotate the whole head", Rules { rot_full: HD, ..RIGHT }),
        ("the full layers with the other base", Rules { base: BASE_SWA, ..RIGHT }),
        ("the sliding layers with the other base", Rules { base_swa: BASE, ..RIGHT }),
        ("SiLU", Rules { act: Act::Silu, ..RIGHT }),
    ] {
        let d = reference(&other, &w, &t).iter().zip(&right).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        assert!(d > 3.0 * tol, "{what}: almost the same logits ({d}, tolerance {tol})");
    }
}

/// Every way to cut the prompt gives the same logits and the same KV bytes, bit for bit, with quantized weights (the gate too), repacked or not.
#[test]
fn a76_spark_batch_equals_sequential_bit_for_bit() {
    let w = weights(21);
    for repack in [false, true] {
        let m = Model::from_gguf(gguf(&w, true, &[], &[]), repack).expect("the quantized synthetic model");
        let t = toks(19, 3);
        let one = run(&m, &t, &[1]);
        for sizes in [&[19usize][..], &[8, 11], &[5, 1, 7], &[1, 18], &[18, 1]] {
            let b = run(&m, &t, sizes);
            assert!(one.k == b.k && one.v == b.v, "pieces {sizes:?} repack {repack}: KV bytes differ");
            assert!(one.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "pieces {sizes:?} repack {repack}: logits differ");
        }
    }
}

/// The pass that serves several conversations at once gives every one of them the bits it gets alone: prompts longer than the window and of
/// different lengths, so both kinds of layer, both rotary tables and the gate of every row take part (rule 11 of 31/12/2026: this pass is where
/// the hidden defect of Aion was). Float weights and quantized ones.
#[test]
fn a76_spark_several_conversations_equal_one_at_a_time() {
    let w = weights(13);
    for quant in [false, true] {
        let m = Model::from_gguf(gguf(&w, quant, &[], &[]), false).expect("model");
        let (t1, t2, t3) = (toks(17, 4), toks(9, 6), toks(3, 8));
        let next = [73u32, 105, 200];
        let mut alone = Vec::new();
        for (p, t) in [(&t1, next[0]), (&t2, next[1]), (&t3, next[2])] {
            let mut s = m.new_session(64);
            m.forward_batch(&mut s, p, 0, true);
            m.forward(&mut s, t, p.len(), true);
            alone.push((s.logits.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(), s.k.clone(), s.v.clone()));
        }
        assert!(m.multi_supported(), "a dense model: the shared pass serves it");
        let (mut s1, mut s2, mut s3) = (m.new_session(64), m.new_session(64), m.new_session(64));
        m.forward_batch(&mut s1, &t1, 0, true);
        m.forward_batch(&mut s2, &t2, 0, true);
        m.forward_batch(&mut s3, &t3, 0, true);
        m.forward_multi(&mut [&mut s1, &mut s2, &mut s3], &next, &[t1.len(), t2.len(), t3.len()]);
        for (i, (s, want)) in [(&s1, &alone[0]), (&s2, &alone[1]), (&s3, &alone[2])].into_iter().enumerate() {
            assert!(s.logits.iter().map(|x| x.to_bits()).eq(want.0.iter().copied()), "conversation {i}, quantized {quant}: the logits of a shared pass differ from the ones of the conversation alone");
            assert!(s.k == want.1 && s.v == want.2, "conversation {i}, quantized {quant}: the KV bytes of a shared pass differ");
        }
    }
}

/// The shared pass against the f64 reference too, not only against the other passes of the engine.
#[test]
fn a76_spark_the_shared_pass_matches_the_f64_reference() {
    let w = weights(7);
    let m = load(&w);
    let (t1, t2) = (toks(20, 7), toks(11, 2));
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    m.forward_batch(&mut s1, &t1[..19], 0, false);
    m.forward_batch(&mut s2, &t2[..10], 0, false);
    m.forward_multi(&mut [&mut s1, &mut s2], &[t1[19], t2[10]], &[19, 10]);
    for (s, t) in [(&s1, &t1), (&s2, &t2)] {
        let want = reference(&RIGHT, &w, t);
        let d = worst(&s.logits, &want);
        assert!(d < tolerance(&want), "{} tokens: {d} from the reference", t.len());
    }
}

#[test]
fn a76_spark_the_loader_reads_the_layout() {
    let m = load(&weights(5));
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.n_expert, c.window), (5, EMBD, HEADS, KV_HEADS, HD, FF, 0, WINDOW));
    assert_eq!(m.layers.iter().map(|l| l.swa).collect::<Vec<_>>(), SLIDING.to_vec(), "the layers that slide");
    assert!(!c.rope_norm, "llama.cpp: LLAMA_ROPE_TYPE_NEOX for spark2_5");
    assert!(!c.gelu, "the tanh GELU of Gemma is not the one of this model");
    assert_eq!(c.rope_mscale, 1.0);
    for (i, l) in m.layers.iter().enumerate() {
        let sp = l.spark.as_ref().expect("every layer carries the gate");
        assert_eq!(sp.is_sliding(), SLIDING[i], "layer {i}");
        assert_eq!(sp.gate_shape(), (HEADS, EMBD), "one row per head");
        // one rotary plan per kind: the number of pairs and the base
        let (n_rot, base) = if SLIDING[i] { (ROT_SWA, BASE_SWA) } else { (ROT_FULL, BASE) };
        assert_eq!(sp.inv().len(), n_rot / 2, "layer {i}: the pairs that turn");
        let want = (base as f32).powf(-2.0 / n_rot as f32);
        assert!((sp.inv()[1] - want).abs() < 1e-6 * want, "layer {i}: pair 1 is {} instead of {want}", sp.inv()[1]);
        assert!(!l.local && !l.nope && l.q_norm.is_empty() && l.k_norm.is_empty() && l.muse.is_none());
    }
    assert!(m.gpu_view().is_err(), "CPU only: the shaders have neither the gate nor the exact GELU nor two rotary plans");
}

#[test]
fn a76_spark_variants_that_would_run_wrong_are_refused() {
    let w = weights(5);
    let refused_file = |g: Gguf, word: &str| {
        let e = Model::from_gguf(g, false).err().unwrap_or_else(|| panic!("{word}: the file must be refused"));
        assert!(e.contains(word), "{word}: {e}");
    };
    let refused = |extra: &[(&str, Value)], drop: &[&str], word: &str| refused_file(gguf(&w, false, extra, drop), word);
    // one flag per layer and a positive window, as llama.cpp demands
    refused(&[("attention.sliding_window_pattern", Value::A(vec![Value::B(true); 2]))], &[], "sliding_window_pattern");
    refused(&[("attention.sliding_window_pattern", Value::U(4))], &[], "sliding_window_pattern");
    refused(&[], &["attention.sliding_window_pattern"], "sliding_window_pattern");
    refused(&[("attention.sliding_window", Value::U(0))], &[], "sliding_window");
    refused(&[], &["attention.sliding_window"], "sliding_window");
    // a scaling of the rotation would apply to the full layers only in llama.cpp: not written here, so refused (the factor 1 keeps the common loader quiet)
    refused(&[("rope.scaling.type", Value::S("yarn".into())), ("rope.scaling.factor", Value::F(1.0))], &[], "rope.scaling.type");
    refused(&[("rope.scaling.factor", Value::F(4.0))], &[], "scaling factor");
    // the rotated part must be even and fit the head
    refused(&[("rope.dimension_count_swa", Value::U(18))], &[], "dimension_count_swa");
    refused(&[("rope.dimension_count_swa", Value::U(7))], &[], "dimension_count_swa");
    refused(&[("rope.dimension_count", Value::U(18))], &[], "dimension_count");
    refused(&[("rope.freq_base_swa", Value::F(0.5))], &[], "freq_base_swa");
    // the gate: one row per head, and present
    let mut bad = w.clone();
    bad.insert("blk.1.attn_gate.weight".into(), (vec![0.1; EMBD * 2], vec![EMBD, 2]));
    refused_file(gguf(&bad, false, &[], &[]), "attn_gate");
    let mut bad = w.clone();
    bad.remove("blk.2.attn_gate.weight");
    refused_file(gguf(&bad, false, &[], &[]), "attn_gate");
    // a tensor the graph of llama.cpp does not have would be applied by the common loader
    let mut bad = w.clone();
    bad.insert("blk.3.attn_q_norm.weight".into(), (vec![1.0; HD], vec![HD]));
    refused_file(gguf(&bad, false, &[], &[]), "does not use");
}

/// llama.cpp's defaults: without `rope.freq_base_swa` the sliding layers take the base of the full ones, without `rope.dimension_count_swa` the
/// rotated part of the full ones.
#[test]
fn a76_spark_a_file_without_the_swa_keys_uses_the_plan_of_the_full_layers() {
    let (w, t) = (weights(9), toks(20, 9));
    let m = Model::from_gguf(gguf(&w, false, &[], &["rope.freq_base_swa", "rope.dimension_count_swa"]), false).expect("model");
    let want = reference(&Rules { base_swa: BASE, rot_swa: ROT_FULL, ..RIGHT }, &w, &t);
    for sizes in [&[1usize][..], &[20]] {
        let d = worst(&run(&m, &t, sizes).logits, &want);
        assert!(d < tolerance(&want), "pieces {sizes:?}: far from the reference: {d}");
    }
}

// ---------------------------------------------------------------------------------------------------------------- erf and the GELU

/// `erff` against printed values of the error function (15 digits) and, on a grid, against the series: never more than the rounding to f32 away
/// (the formula of Abramowitz and Stegun, planted as 16, is up to 1.7e-7 away on this grid).
#[test]
fn a76_spark_erf_is_exact_to_the_rounding_of_f32() {
    const TABLE: [(f32, f64); 12] = [
        (0.1, 0.112_462_916_018_285),
        (0.25, 0.276_326_390_168_237),
        (0.5, 0.520_499_877_813_047),
        (0.75, 0.711_155_633_653_515),
        (1.0, 0.842_700_792_949_715),
        (1.25, 0.922_900_128_256_458),
        (1.5, 0.966_105_146_475_311),
        (2.0, 0.995_322_265_018_953),
        (2.5, 0.999_593_047_982_555),
        (3.0, 0.999_977_909_503_001),
        (3.5, 0.999_999_256_901_628),
        (4.0, 0.999_999_984_582_742),
    ];
    for (x, want) in TABLE {
        // 0.1 as f32 is not 0.1: compare at the f32 argument through the derivative 2/sqrt(pi) e^(-x^2)
        let at = want + (x as f64 - (x as f64 * 1e6).round() / 1e6) * 2.0 / std::f64::consts::PI.sqrt() * (-(x as f64) * x as f64).exp();
        for (arg, val) in [(x, at), (-x, -at)] {
            let got = spark25::erff(arg) as f64;
            assert!((got - val).abs() < 4e-8, "erf({arg}) = {got}, the table says {val}");
        }
        assert!((erf_series(x as f64) - at).abs() < 1e-13, "the series of the tests at {x}");
    }
    let mut worst = 0f64;
    for i in -448..=448 {
        let x = i as f32 / 64.0;
        worst = worst.max((spark25::erff(x) as f64 - erf_series(x as f64)).abs());
    }
    assert!(worst < 4e-8, "erff is {worst} away from the series somewhere in [-7, 7]");
    assert_eq!(spark25::erff(0.0), 0.0);
    assert_eq!((spark25::erff(9.0), spark25::erff(-9.0), spark25::erff(f32::INFINITY), spark25::erff(f32::NEG_INFINITY)), (1.0, -1.0, 1.0, -1.0));
    assert!(spark25::erff(f32::NAN).is_nan());
}

/// The activation of the feed-forward: `gelu(gate) * up` with the exact GELU. The tanh form of Gemma (planted as 4) is up to 4.7e-4 away.
#[test]
fn a76_spark_the_gelu_is_the_exact_one() {
    let xs: Vec<f32> = (-512..=512).map(|i| i as f32 / 64.0).collect();
    let up: Vec<f32> = xs.iter().enumerate().map(|(i, _)| if i % 2 == 0 { 1.0 } else { -2.5 }).collect();
    let mut got = xs.clone();
    spark25::gelu_erf_mul(&mut got, &up);
    for ((x, u), g) in xs.iter().zip(&up).zip(&got) {
        let want = gelu_exact(*x as f64) * *u as f64;
        // the f32 steps of ggml: `1.0f + erff(..)` loses bits where the sum is near zero (large negative x), so the allowance grows with |x|
        assert!((*g as f64 - want).abs() < 1e-6 * (1.0 + x.abs() as f64) * u.abs() as f64, "gelu({x}) * {u} = {g}, exact {want}");
    }
    // the two forms are really apart on this grid: a test that could not tell them would prove nothing
    let tanh_form = |x: f64| 0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh());
    let apart = xs.iter().map(|&x| (tanh_form(x as f64) - gelu_exact(x as f64)).abs()).fold(0f64, f64::max);
    assert!(apart > 3e-4, "{apart}");
    // one value at a time or in a slice: the same bits (the three passes call it with slices of different lengths)
    let mut one = [xs[300]];
    spark25::gelu_erf_mul(&mut one, &[up[300]]);
    assert_eq!(one[0].to_bits(), got[300].to_bits());
}

/// Below -5.5 ggml takes `0.5 x erfc(-x / sqrt 2)` (`ggml_gelu_erf_f32`, vec.h of b13683): `1 + erff` is exactly 0 there in f32, the true value is
/// small but not 0. Judged against the asymptotic series of erfc (good to 3e-5 from 4 on).
#[test]
fn a76_spark_the_gelu_far_below_zero_is_not_flat() {
    let erfc_asym = |a: f64| {
        let t = 1.0 / (2.0 * a * a);
        (-a * a).exp() / (a * std::f64::consts::PI.sqrt()) * (1.0 - t + 3.0 * t * t - 15.0 * t.powi(3) + 105.0 * t.powi(4) - 945.0 * t.powi(5))
    };
    for x in [-5.75f32, -6.0, -7.0, -8.5, -10.0, -12.0] {
        let mut g = [x];
        spark25::gelu_erf_mul(&mut g, &[1.0]);
        let want = 0.5 * x as f64 * erfc_asym(-(x as f64) / std::f64::consts::SQRT_2);
        assert!(g[0] < 0.0 && ((g[0] as f64 - want) / want).abs() < 1e-3, "gelu({x}) = {}, exact about {want}", g[0]);
    }
    let mut g = [-40.0f32];
    spark25::gelu_erf_mul(&mut g, &[1.0]);
    assert!(g[0] == 0.0, "far beyond the floats: {}", g[0]);
}

/// The diagnosis switches (`BURITI_SPARK_GELU`, `_GATE`, `_ROPE`): off unless the environment names a known word. Every other test of this file
/// assumes they are off (run with one of them set, the reference tests fail, as they should).
#[test]
fn a76_spark_the_diagnosis_switches_are_off_by_default() {
    use spark25::{Diag, DiagGate, DiagGelu, DiagRope};
    let off = Diag::parse(None, None, None);
    assert_eq!((off.gelu, off.gate, off.rope), (DiagGelu::Erf, DiagGate::Head, DiagRope::File));
    assert_eq!(Diag::parse(Some("erf"), Some("head"), Some("file")), off);
    assert_eq!(Diag::parse(Some("nonsense"), Some(""), Some("TANH")), off, "an unknown word changes nothing");
    let on = Diag::parse(Some("tanh"), Some("float"), Some("swap"));
    assert_eq!((on.gelu, on.gate, on.rope), (DiagGelu::Tanh, DiagGate::Float, DiagRope::Swap));
    assert_eq!(Diag::parse(Some("quick"), Some("off"), Some("whole")).gelu, DiagGelu::Quick);
    assert_eq!(Diag::parse(Some("silu"), Some("reversed"), Some("onebase")).rope, DiagRope::OneBase);
    assert_eq!(Diag::parse(None, Some("element"), Some("iter")).gate, DiagGate::Element);
    assert_eq!(spark25::diag(), off, "this test process must run without the BURITI_SPARK_* variables");
}

// ---------------------------------------------------------------------------------------------------------------- the pre-tokenizer

fn cut(text: &str) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let p = spark25::pieces(&c);
    // the pieces cover the text in order, with no hole and no overlap
    let mut at = 0;
    for &(a, b) in &p {
        assert!(a == at && b > a, "{text:?}: piece ({a}, {b}) after {at}");
        at = b;
    }
    assert_eq!(at, c.len(), "{text:?}: the pieces end before the text");
    p.iter().map(|&(a, b)| c[a..b].iter().collect()).collect()
}

/// The `spark2_5` cascade of llama.cpp b13683 on texts worked by hand from the four expressions (`llama-vocab.cpp`): digits, CJK runs, the third
/// expression and every digit alone. NOT compared with llama-server here: `tools/compare-tokens.ps1` on the real file does that.
#[test]
fn a76_spark_pre_tokenizer_pieces() {
    // letters take one character before them that is no letter, punctuation, symbol or line break (a space here)
    assert_eq!(cut("Hello world"), ["Hello", " world"]);
    // every digit alone (the last pass), also inside a word; the space before a digit is a piece of its own
    assert_eq!(cut("abc 12345 d"), ["abc", " ", "1", "2", "3", "4", "5", " d"]);
    assert_eq!(cut("x1y"), ["x", "1", "y"]);
    // ONE ASCII punctuation character glued to the ASCII letters after it (first alternative); two of them are a punctuation run (third)
    assert_eq!(cut("a.b"), ["a", ".b"]);
    assert_eq!(cut("f(x)"), ["f", "(x", ")"]);
    assert_eq!(cut("::std"), ["::", "std"]);
    // a space goes with the punctuation after it; the punctuation run does not take the letters
    assert_eq!(cut("Hi, you!"), ["Hi", ",", " you", "!"]);
    assert_eq!(cut("a -- b"), ["a", " --", " b"]);
    // non-ASCII letters after punctuation are not taken by the first alternative
    assert_eq!(cut("(\u{e9}t\u{e9})"), ["(", "\u{e9}t\u{e9}", ")"]);
    // a line break after punctuation is NOT glued to it (DeepSeek-V3 glues it), and every line break is one piece (DeepSeek-V3: the run)
    assert_eq!(cut("end.\nNext"), ["end", ".", "\n", "Next"]);
    assert_eq!(cut("a\n\nb"), ["a", "\n", "\n", "b"]);
    assert_eq!(cut("a\r\nb"), ["a", "\r", "\n", "b"]);
    // white space: all but the last character before a word, which takes that one; the whole run at the end of the text
    assert_eq!(cut("a   b"), ["a", "  ", " b"]);
    assert_eq!(cut("a  "), ["a", "  "]);
    // a run of white space that starts with a space swallows the line breaks inside it (\s+), all but its last character
    assert_eq!(cut("a \n\nb"), ["a", " \n", "\n", "b"]);
    // CJK runs are pieces of their own, cut from the Latin letters around them
    assert_eq!(cut("abc\u{4f60}\u{597d}def"), ["abc", "\u{4f60}\u{597d}", "def"]);
    // inside a CJK run the third expression still cuts: the katakana middle dot is punctuation
    assert_eq!(cut("\u{30ab}\u{30fb}\u{30ab}"), ["\u{30ab}", "\u{30fb}", "\u{30ab}"]);
    // CJK and digits
    assert_eq!(cut("\u{4f60}12\u{597d}"), ["\u{4f60}", "1", "2", "\u{597d}"]);
    // a symbol run (emoji) is one piece; the zero width joiner between two emoji is neither punctuation nor symbol, so it is left alone
    assert_eq!(cut("ok \u{1f600}\u{1f600}"), ["ok", " \u{1f600}\u{1f600}"]);
    assert_eq!(cut("\u{1f468}\u{200d}\u{1f469}"), ["\u{1f468}", "\u{200d}", "\u{1f469}"]);
    // a combining mark belongs to the letters
    assert_eq!(cut("e\u{301}x"), ["e\u{301}x"]);
    // more than three digits
    assert_eq!(cut("1234567"), ["1", "2", "3", "4", "5", "6", "7"]);
    assert_eq!(cut(""), Vec::<String>::new());
}

/// The model file routes its text through that cascade: "12" is a token of the vocabulary (one merge), but the two digits are two pieces, so the
/// merge can never apply. (With the o200k or Llama 3 cut, digits in threes, the answer would be the one token.)
#[test]
fn a76_spark_the_file_uses_its_pre_tokenizer() {
    let m = load(&weights(5));
    assert_eq!(m.tok.encode_plain("12"), vec![49, 50], "every digit alone: no BOS, no merge");
    assert_ne!(m.tok.encode_plain("12"), vec![TWELVE]);
    assert_eq!(m.tok.encode_plain("a.b"), vec![97, 46, 98]);
}

/// Another pre-tokenizer under this architecture is refused, not guessed.
#[test]
fn a76_spark_another_pre_tokenizer_is_refused() {
    let w = weights(5);
    for pre in ["qwen2", "deepseek-v3", "gpt-4o"] {
        let mut g = gguf(&w, false, &[], &[]);
        g.meta.insert("tokenizer.ggml.pre".to_string(), Value::S(pre.into()));
        let e = Model::from_gguf(g, false).err().unwrap_or_else(|| panic!("{pre} under spark2_5 must be refused"));
        assert!(e.contains(pre) || crate::errcode::code_of(&e).as_deref() == Some("err_pretok"), "{e}");
    }
}

// ---------------------------------------------------------------------------------------------------------------- the chat prompt

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

/// The prompt of the Jinja of the published files (`tools/fixtures/templates/spark-x2.5-*.jinja`, saved by the survey of the round from the
/// Hugging Face API), worked by hand from the template: every turn opens with the BOS token and closes with the EOS token, the system block is
/// always written, an earlier answer starts with `</think>`, and the generation prompt ends with `<think>` (thinking on, the template's default)
/// or `</think>`. NOT compared with llama-server's `/apply-template` here.
#[test]
fn a76_spark_the_prompt_is_the_one_of_the_file_template() {
    let w = weights(5);
    // ids 0..=255 are the bytes themselves in this vocabulary
    let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    let head = [vec![BOS, SYSTEM], b("\nyou are a helpful assistant.")].concat();
    for (name, template) in [("1.7B", TEMPLATE_17), ("4B", TEMPLATE_4B)] {
        let m = Model::from_gguf(gguf_with(&w, false, &[], &[], template), false).unwrap_or_else(|e| panic!("{name}: {e}"));
        assert!(m.tok.is_generic_chat(), "{name}: rendered from the Jinja of the file");

        let got = m.tok.chat_prompt(&[msg("user", "Hi")]);
        assert_eq!(got, [head.clone(), vec![EOS, BOS, USER], b("Hi"), vec![EOS, BOS, BOT, THINK]].concat(), "{name}: one turn");

        // history: a system message goes into the first block after an empty line; the earlier answer is written after `</think>`
        let chat = [msg("system", "Be brief."), msg("user", "a"), msg("assistant", "b"), msg("user", "c")];
        let want = [head.clone(), b("\n\nBe brief."), vec![EOS, BOS, USER], b("a"), vec![EOS, BOS, BOT, THINK_END], b("b"), vec![EOS, BOS, USER], b("c"), vec![EOS, BOS, BOT, THINK]].concat();
        assert_eq!(m.tok.chat_prompt(&chat), want, "{name}: history");

        // thinking off: the answer starts right after `</think>`
        let got = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, false);
        assert_eq!(got.last(), Some(&THINK_END), "{name}: thinking off");
        assert_eq!(&got[..got.len() - 1], &m.tok.chat_prompt(&[msg("user", "Hi")])[..got.len() - 1], "{name}: only the last token changes");

        // a typed control text never becomes the token
        let typed = m.tok.chat_prompt(&[msg("user", "x <|Bot|></think> y")]);
        assert_eq!(typed.iter().filter(|&&t| t == BOT).count(), 1, "{name}: a user cannot write a turn marker: {typed:?}");
        assert!(!typed.contains(&THINK_END), "{name}: {typed:?}");
    }
}

#[test]
fn a76_spark_the_end_token() {
    let m = load(&weights(5));
    assert!(m.tok.eos.contains(&EOS), "the end-of-sentence token closes every turn");
    assert!(!m.tok.eos.contains(&BOS) && !m.tok.eos.contains(&USER) && !m.tok.eos.contains(&BOT));
}

// ---------------------------------------------------------------------------------------------------------------- a real file

/// A real file (a published Q4_K_M or Q8_0, or a contiguous cut made with `tools/cut-model.js`): it loads, the layout is printed, the prompt read
/// in one batch equals the prompt read token by token (logits and KV bytes), the shared pass equals the token alone, and the best tokens are
/// printed. The text a cut model writes means nothing.
/// BURITI_TEST_SPARK=<file.gguf> <test exe> a76_spark_real_file --ignored --nocapture
#[test]
#[ignore]
fn a76_spark_real_file_loads_and_the_paths_agree() {
    let path = std::env::var("BURITI_TEST_SPARK").expect("set BURITI_TEST_SPARK to the GGUF");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    println!("LAYERS {:?}", m.layers.iter().map(|l| u8::from(l.swa)).collect::<Vec<_>>());
    println!("ROT PAIRS {:?}", m.layers.iter().map(|l| l.spark.as_ref().map_or(0, |s| s.inv().len())).collect::<Vec<_>>());
    println!("WINDOW {} HEADS {} KV {} HEAD {} FF {}", m.cfg.window, m.cfg.n_head, m.cfg.n_kv, m.cfg.head_dim, m.cfg.n_ff);
    println!("ADD_BOS_KEY {:?}", m.gguf_meta().get("tokenizer.ggml.add_bos_token").and_then(Value::as_bool));
    let chat = m.tok.chat_prompt(&[msg("user", "Write one sentence about the year 2026 and the number 12345.")]);
    println!("CHAT {chat:?}");
    println!("TEXT {}", m.tok.render_all(&chat));
    assert!(m.tok.is_generic_chat());
    let ids = &chat[..chat.len().min(40)];
    let (mut a, mut b) = (m.new_session(64), m.new_session(64));
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i + 1 == ids.len());
    }
    m.forward_batch(&mut b, ids, 0, true);
    assert!(a.logits.iter().all(|v| v.is_finite()), "logits are finite");
    let mut order: Vec<usize> = (0..a.logits.len()).collect();
    order.sort_by(|&i, &j| a.logits[j].total_cmp(&a.logits[i]));
    println!("TOP {:?}", order[..5].iter().map(|&i| (i, a.logits[i])).collect::<Vec<_>>());
    assert!(a.k == b.k && a.v == b.v, "the KV bytes of the two paths differ");
    let want: Vec<f64> = a.logits.iter().map(|&v| v as f64).collect();
    assert_eq!(worst(&b.logits, &want), 0.0, "the logits of the two paths differ");
    // the shared pass: the best token, fed alone and fed next to another conversation
    let next = order[0] as u32;
    let mut c = m.new_session(64);
    m.forward_batch(&mut c, &ids[..ids.len() / 2], 0, true);
    m.forward(&mut a, next, ids.len(), true);
    m.forward_multi(&mut [&mut b, &mut c], &[next, ids[ids.len() / 2]], &[ids.len(), ids.len() / 2]);
    assert!(a.k == b.k && a.v == b.v && a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "the shared pass differs from the token alone");
}
