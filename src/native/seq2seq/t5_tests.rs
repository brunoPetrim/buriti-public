//! Tests of the T5 encoder-decoder, its tokenizer, the decoding loops and the engine, on a tiny synthetic model.
//!
//! The reference (`mod reference`) is an independent f64 implementation written from transformers v4.57.1 `modeling_t5.py`, not from
//! `t5.rs`: every function names the one it follows. It works on nested vectors, always over the whole sequence, without cache.
//!
//! Planted defects: `BURITI_PLANT_A64_MT=<n>` (or the test-side cell); every number is caught here or in `text_tests.rs`.

use super::{
    engine::{answer, is_seq2seq_file, role, TranslationEngine},
    langs, plant,
    run::{self, Seq2Seq},
    t5::{bucket, T5},
    tok::MtTok,
    PLANT,
};
use crate::{
    config::{Paths, Settings},
    engine::{ChatMsg, ChatRequest, Engine},
    native::gguf::{Dtype, Gguf, GgufBuilder, Value},
};
use std::collections::HashMap;

struct Plant;
impl Plant {
    fn set(n: u32) -> Plant {
        PLANT.with(|p| p.set(n));
        Plant
    }
}
impl Drop for Plant {
    fn drop(&mut self) {
        PLANT.with(|p| p.set(0));
    }
}

/// `check` must PANIC when defect `n` is planted.
pub(super) fn assert_caught(n: u32, check: impl Fn()) {
    let _p = Plant::set(n);
    assert!(plant(n));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&check));
    assert!(r.is_err(), "planted defect {n} was NOT caught");
}

// ------------------------------------------------------------------ the tiny model

// `heads * head_dim` differs from `d_model`, and the decoder has one layer more than the encoder: a mix-up of either breaks the shapes
const D: usize = 32;
const NH: usize = 4;
const HD: usize = 16;
const INNER: usize = NH * HD;
const FF: usize = 96;
const ENC: usize = 2;
const DEC: usize = 3;
const NB: usize = 32;
const EOS: u32 = 2;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }
}

type Weights = HashMap<String, Vec<f32>>;
type Tensors = Vec<(String, Vec<usize>, u32, Vec<u8>)>;

/// (text, score, type). The tags are typed NORMAL with score 0, as in the converted MADLAD files.
fn vocab(with_bytes: bool) -> Vec<(String, f32, u8)> {
    let mut v: Vec<(String, f32, u8)> = [
        ("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3), ("\u{2581}", -5.0, 1), ("<2pt>", 0.0, 1), ("<2zh>", 0.0, 1), ("<2zh_Hant>", 0.0, 1), ("a", -6.0, 1), ("b", -6.0, 1),
        ("\u{2581}a", -3.0, 1), ("\u{2581}b", -3.0, 1), ("ab", -4.0, 1),
    ]
    .iter()
    .map(|t| (t.0.to_string(), t.1, t.2))
    .collect();
    if with_bytes {
        v.extend((0..256).map(|b| (format!("<0x{b:02X}>"), 0.0, 6)));
    }
    v
}

fn meta(voc: &[(String, f32, u8)]) -> Vec<(String, Value)> {
    let mut m: Vec<(String, Value)> = vec![("general.architecture".into(), Value::S("t5".into())), ("tokenizer.ggml.model".into(), Value::S("t5".into()))];
    let sizes = [("block_count", ENC), ("decoder_block_count", DEC), ("embedding_length", D), ("feed_forward_length", FF), ("attention.head_count", NH), ("attention.key_length", HD), ("attention.relative_buckets_count", NB), ("context_length", 512), ("decoder_start_token_id", 0)];
    m.extend(sizes.iter().map(|(k, v)| (format!("t5.{k}"), Value::U(*v as u64))));
    m.push(("t5.attention.layer_norm_rms_epsilon".into(), Value::F(1e-6)));
    m.push(("tokenizer.ggml.tokens".into(), Value::A(voc.iter().map(|v| Value::S(v.0.clone())).collect())));
    m.push(("tokenizer.ggml.scores".into(), Value::A(voc.iter().map(|v| Value::F(f64::from(v.1))).collect())));
    m.push(("tokenizer.ggml.token_type".into(), Value::A(voc.iter().map(|v| Value::U(u64::from(v.2))).collect())));
    m.push(("tokenizer.ggml.eos_token_id".into(), Value::U(u64::from(EOS))));
    // no unknown_token_id, as in the real file
    for (k, v) in [("add_bos_token", false), ("add_eos_token", true), ("add_space_prefix", true), ("remove_extra_whitespaces", false)] {
        m.push((format!("tokenizer.ggml.{k}"), Value::B(v)));
    }
    m
}

/// Q8_0 with the scale 1/128 in every block (f16 0x2000): enough for a test, the values stay below 1.
fn q8(data: &[f32]) -> Vec<u8> {
    let mut out = Vec::new();
    for b in data.chunks_exact(32) {
        out.extend(0x2000u16.to_le_bytes());
        out.extend(b.iter().map(|x| (x * 128.0).round().clamp(-127.0, 127.0) as i8 as u8));
    }
    out
}

fn tensors(seed: u64, vocab: usize, quantized: bool) -> (Tensors, Weights) {
    let mut rng = Rng(seed | 1);
    let (mut ts, mut w): (Tensors, Weights) = (Vec::new(), HashMap::new());
    // dims as GGUF writes them: [columns, rows]
    let mut add = |name: String, dims: &[usize], base: f32, amp: f32| {
        let data: Vec<f32> = (0..dims.iter().product::<usize>()).map(|_| base + rng.next() * amp).collect();
        let layer_matrix = dims.len() == 2 && name.contains(".blk.") && !name.contains("rel_b");
        let (ty, bytes) = if quantized && layer_matrix { (Dtype::Q8_0.ggml_id(), q8(&data)) } else { (Dtype::F32.ggml_id(), data.iter().flat_map(|x| x.to_le_bytes()).collect()) };
        ts.push((name.clone(), dims.to_vec(), ty, bytes));
        w.insert(name, data);
    };
    add("token_embd.weight".into(), &[D, vocab], 0.0, 1.0);
    add("output.weight".into(), &[D, vocab], 0.0, 0.6);
    for (stack, layers) in [("enc", ENC), ("dec", DEC)] {
        add(format!("{stack}.output_norm.weight"), &[D], 1.0, 0.3);
        add(format!("{stack}.blk.0.attn_rel_b.weight"), &[NH, NB], 0.0, 2.0);
        for i in 0..layers {
            let kinds: &[&str] = if stack == "enc" { &["attn"] } else { &["attn", "cross_attn"] };
            for k in kinds {
                add(format!("{stack}.blk.{i}.{k}_norm.weight"), &[D], 1.0, 0.5);
                for m in ["q", "k", "v"] {
                    add(format!("{stack}.blk.{i}.{k}_{m}.weight"), &[D, INNER], 0.0, 0.3);
                }
                add(format!("{stack}.blk.{i}.{k}_o.weight"), &[INNER, D], 0.0, 0.3);
            }
            add(format!("{stack}.blk.{i}.ffn_norm.weight"), &[D], 1.0, 0.5);
            add(format!("{stack}.blk.{i}.ffn_gate.weight"), &[D, FF], 0.0, 0.3);
            add(format!("{stack}.blk.{i}.ffn_up.weight"), &[D, FF], 0.0, 0.3);
            add(format!("{stack}.blk.{i}.ffn_down.weight"), &[FF, D], 0.0, 0.3);
        }
    }
    (ts, w)
}

fn gguf(meta: Vec<(String, Value)>, ts: &Tensors) -> Gguf {
    let mut b = GgufBuilder::with_capacity(1 << 20);
    for (k, v) in meta {
        b.set(&k, v);
    }
    for (name, dims, ty, bytes) in ts {
        b.add_tensor(name, dims, Dtype::from_ggml(*ty).unwrap(), bytes).unwrap();
    }
    b.finish()
}

fn model_with(seed: u64, with_bytes: bool, quantized: bool) -> (T5, Weights) {
    let voc = vocab(with_bytes);
    let (ts, w) = tensors(seed, voc.len(), quantized);
    (T5::from_gguf(gguf(meta(&voc), &ts), quantized).expect("the tiny T5 loads"), w)
}

fn model(seed: u64) -> (T5, Weights) {
    model_with(seed, false, false)
}

fn ids(n: usize, seed: u64) -> Vec<u32> {
    let mut r = Rng(seed | 1);
    (0..n).map(|_| ((f64::from(r.next()) * 0.5 + 0.5) * 11.99) as u32).collect()
}

// ------------------------------------------------------------------ the f64 reference

mod reference {
    use super::*;

    type M = Vec<Vec<f64>>;

    fn lin(w: &[f32], x: &M) -> M {
        let cols = x[0].len();
        x.iter().map(|r| w.chunks_exact(cols).map(|c| c.iter().zip(r).map(|(a, b)| f64::from(*a) * b).sum()).collect()).collect()
    }

    /// `T5LayerNorm.forward`: `x * rsqrt(mean(x^2) + eps) * weight`.
    fn layer_norm(x: &M, w: &[f32]) -> M {
        x.iter()
            .map(|r| {
                let variance = r.iter().map(|v| v * v).sum::<f64>() / r.len() as f64;
                r.iter().zip(w).map(|(v, g)| v / (variance + 1e-6).sqrt() * f64::from(*g)).collect()
            })
            .collect()
    }

    /// `T5Attention._relative_position_bucket` with `num_buckets = 32`, `max_distance = 128`.
    pub fn relative_position_bucket(relative_position: i64, bidirectional: bool) -> usize {
        let mut num_buckets = 32i64;
        let mut relative_buckets = 0;
        let position = if bidirectional {
            num_buckets /= 2;
            if relative_position > 0 {
                relative_buckets += num_buckets;
            }
            relative_position.abs()
        } else {
            -relative_position.min(0)
        };
        let max_exact = num_buckets / 2;
        relative_buckets += if position < max_exact {
            position
        } else {
            let large = max_exact as f64 + (position as f64 / max_exact as f64).ln() / (128.0 / max_exact as f64).ln() * (num_buckets - max_exact) as f64;
            // the exact boundaries (the powers of the ratio) must not fall one below because of the rounding of ln
            ((large + 1e-9).floor() as i64).min(num_buckets - 1)
        };
        relative_buckets as usize
    }

    /// `T5Attention.forward`: scores = q k^T (no scaling) + `compute_bias` + mask, softmax, times v, `o`.
    fn attention(w: &Weights, p: &str, x: &M, memory: &M, bias: Option<&dyn Fn(usize, usize, usize) -> f64>, causal: bool) -> M {
        let get = |m: &str| &w[&format!("{p}_{m}.weight")][..];
        let (q, k, v) = (lin(get("q"), x), lin(get("k"), memory), lin(get("v"), memory));
        let mut out = vec![vec![0f64; INNER]; x.len()];
        for i in 0..x.len() {
            for h in 0..NH {
                let part = |r: &Vec<f64>| r[h * HD..(h + 1) * HD].to_vec();
                let scores: Vec<f64> = (0..memory.len())
                    .map(|j| {
                        if causal && j > i {
                            return f64::NEG_INFINITY;
                        }
                        part(&q[i]).iter().zip(part(&k[j])).map(|(a, b)| a * b).sum::<f64>() + bias.map_or(0.0, |b| b(i, j, h))
                    })
                    .collect();
                let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                let e: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
                let sum: f64 = e.iter().sum();
                for (j, weight) in e.iter().enumerate() {
                    for (c, val) in part(&v[j]).iter().enumerate() {
                        out[i][h * HD + c] += weight / sum * val;
                    }
                }
            }
        }
        lin(get("o"), &out)
    }

    fn plus(a: &M, b: &M) -> M {
        a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect()).collect()
    }

    /// `T5DenseGatedActDense.forward` with `NewGELUActivation`: `wo(gelu(wi_0 x) * wi_1 x)`.
    fn dense(w: &Weights, p: &str, x: &M) -> M {
        let g = lin(&w[&format!("{p}.ffn_gate.weight")], x);
        let u = lin(&w[&format!("{p}.ffn_up.weight")], x);
        let gelu = |x: f64| 0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x.powi(3))).tanh());
        let h: M = g.iter().zip(&u).map(|(a, b)| a.iter().zip(b).map(|(x, y)| gelu(*x) * y).collect()).collect();
        lin(&w[&format!("{p}.ffn_down.weight")], &h)
    }

    /// `T5Stack.forward` over `T5Block.forward`: self attention, cross attention (decoder), feed forward, each `x + f(norm(x))`; the bias
    /// comes from the first block; the final layer norm closes the stack.
    fn stack(w: &Weights, name: &str, layers: usize, ids: &[u32], memory: Option<&M>) -> M {
        let decoder = memory.is_some();
        let mut x: M = ids.iter().map(|&i| w["token_embd.weight"][i as usize * D..(i as usize + 1) * D].iter().map(|v| f64::from(*v)).collect()).collect();
        let rel = &w[&format!("{name}.blk.0.attn_rel_b.weight")];
        let bias = |i: usize, j: usize, h: usize| f64::from(rel[relative_position_bucket(j as i64 - i as i64, !decoder) * NH + h]);
        for l in 0..layers {
            let p = format!("{name}.blk.{l}");
            let n = layer_norm(&x, &w[&format!("{p}.attn_norm.weight")]);
            x = plus(&x, &attention(w, &format!("{p}.attn"), &n, &n, Some(&bias), decoder));
            if let Some(m) = memory {
                let n = layer_norm(&x, &w[&format!("{p}.cross_attn_norm.weight")]);
                x = plus(&x, &attention(w, &format!("{p}.cross_attn"), &n, m, None, false));
            }
            x = plus(&x, &dense(w, &p, &layer_norm(&x, &w[&format!("{p}.ffn_norm.weight")])));
        }
        layer_norm(&x, &w[&format!("{name}.output_norm.weight")])
    }

    pub fn encoder(w: &Weights, ids: &[u32]) -> M {
        stack(w, "enc", ENC, ids, None)
    }

    /// `T5ForConditionalGeneration.forward`: `lm_head(decoder(...))`, not scaled because the embeddings are not tied. Logits of every position.
    pub fn logits(w: &Weights, memory: &M, dec: &[u32]) -> M {
        lin(&w["output.weight"], &stack(w, "dec", DEC, dec, Some(memory)))
    }
}

fn close(got: &[f32], want: &[f64], tol: f64, what: &str) {
    assert_eq!(got.len(), want.len(), "{what}");
    for (i, (g, r)) in got.iter().zip(want).enumerate() {
        assert!((f64::from(*g) - r).abs() < tol, "{what}[{i}]: {g} against {r}");
    }
}

// ------------------------------------------------------------------ the forward pass

#[test]
fn a64_mt_buckets_equal_the_reference() {
    for d in -600..=600 {
        for bi in [true, false] {
            assert_eq!(bucket(d, 32, bi), reference::relative_position_bucket(d, bi), "distance {d}, bidirectional {bi}");
        }
    }
    // by hand: the past of the decoder has 32 buckets, the future none
    assert_eq!([bucket(-1, 32, false), bucket(-15, 32, false), bucket(-16, 32, false), bucket(-32, 32, false), bucket(-128, 32, false), bucket(5, 32, false)], [1, 15, 16, 21, 31, 0]);
    assert_eq!([bucket(-1, 32, true), bucket(1, 32, true), bucket(-8, 32, true), bucket(200, 32, true)], [1, 17, 8, 31]);
}

fn check_encoder() {
    let (m, w) = model(11);
    // 40 tokens: past the exact buckets of the encoder (8) and in two chunks of the multiplication (32)
    let src = ids(40, 5);
    let want: Vec<f64> = reference::encoder(&w, &src).concat();
    close(&m.encode(&src).unwrap(), &want, 2e-3, "encoder");
}

fn check_decoder() {
    let (m, w) = model(12);
    let (src, dec) = (ids(13, 6), ids(36, 7));
    let want = reference::logits(&w, &reference::encoder(&w, &src), &dec);
    let cross = m.cross(&m.encode(&src).unwrap());
    // the whole prefix at once, without cache
    for n in [1, 2, 17, 36] {
        close(&m.decode(&cross, &mut m.new_cache(), &dec[..n]).unwrap(), &want[n - 1], 2e-3, &format!("decoder after {n} tokens"));
    }
    // token by token
    let mut c = m.new_cache();
    for (i, t) in dec.iter().enumerate() {
        close(&m.decode(&cross, &mut c, &[*t]).unwrap(), &want[i], 2e-3, &format!("cached decoder, token {i}"));
    }
}

#[test]
fn a64_mt_encoder_equals_the_f64_reference() {
    check_encoder();
    for n in [4, 6] {
        assert_caught(n, check_encoder);
    }
}

#[test]
fn a64_mt_decoder_equals_the_f64_reference() {
    check_decoder();
    for n in [1, 2, 3, 4, 5, 6, 14] {
        assert_caught(n, check_decoder);
    }
}

/// Cached decoding equals uncached decoding bit for bit, in float and with quantized (and repacked, where the shape allows it) weights.
fn check_cache() {
    for quantized in [false, true] {
        let (m, _) = model_with(21, true, quantized);
        let dec = ids(70, 9);
        let cross = m.cross(&m.encode(&ids(9, 8)).unwrap());
        let whole: Vec<Vec<u32>> = (1..=dec.len()).map(|n| m.decode(&cross, &mut m.new_cache(), &dec[..n]).unwrap().iter().map(|x| x.to_bits()).collect()).collect();
        for step in [1usize, 7, 33] {
            let mut c = m.new_cache();
            let mut at = 0;
            while at < dec.len() {
                let end = (at + step).min(dec.len());
                let got: Vec<u32> = m.decode(&cross, &mut c, &dec[at..end]).unwrap().iter().map(|x| x.to_bits()).collect();
                assert_eq!(c.len(), end);
                assert!(got == whole[end - 1], "steps of {step}, after {end} tokens (quantized: {quantized}): the bits differ");
                at = end;
            }
        }
    }
}

#[test]
fn a64_mt_cached_decoding_is_identical_to_uncached() {
    check_cache();
    for n in [1, 3] {
        assert_caught(n, check_cache);
    }
}

// ------------------------------------------------------------------ the decoding loops

/// Greedy tokens of the reference, without end token.
fn reference_greedy(w: &Weights, src: &[u32], limit: usize) -> (Vec<u32>, bool) {
    let mem = reference::encoder(w, src);
    let mut dec = vec![0u32];
    while dec.len() <= limit {
        let l = reference::logits(w, &mem, &dec);
        let last = l.last().unwrap();
        let best = (0..last.len()).fold(0, |b, i| if last[i] > last[b] { i } else { b }) as u32;
        if best == EOS {
            return (dec[1..].to_vec(), false);
        }
        dec.push(best);
    }
    (dec[1..].to_vec(), true)
}

fn check_greedy() {
    for seed in [33, 39, 41, 43, 45, 49] {
        let (m, w) = model(seed);
        let src = ids(7, seed);
        let cross = m.cross(&m.encode(&src).unwrap());
        let got = m.greedy(&cross, 10, &mut |_| true).unwrap();
        assert_eq!((got.ids, got.cut), reference_greedy(&w, &src, 10), "seed {seed}");
        assert!(!got.stopped);
    }
}

#[test]
fn a64_mt_greedy_equals_the_reference() {
    check_greedy();
    assert_caught(7, check_greedy);
}

fn check_stop() {
    // a model that never ends within the limit
    let (m, seed) = (30..60).map(|s| (model(s).0, s)).find(|(m, s)| m.greedy(&m.cross(&m.encode(&ids(7, *s)).unwrap()), 10, &mut |_| true).unwrap().ids.len() == 10).expect("a seed with a long answer");
    let cross = m.cross(&m.encode(&ids(7, seed)).unwrap());
    let mut seen = 0;
    let s = m.greedy(&cross, 10, &mut |_| {
        seen += 1;
        seen < 3
    });
    let s = s.unwrap();
    assert_eq!((s.ids.len(), s.stopped, seen), (3, true, 3));
}

#[test]
fn a64_mt_stop_ends_the_decoding_at_once() {
    check_stop();
    assert_caught(13, check_stop);
}

/// With a beam as wide as every possible sequence the search is exhaustive: the winner must be the best of ALL sequences of up to 2
/// tokens (plus the end token), scored by the reference with the division by the length.
fn check_beam() {
    const LIMIT: usize = 3;
    for seed in [43, 45, 49, 53, 59, 73, 79] {
        let (m, w) = model(seed);
        let src = ids(6, seed);
        let mem = reference::encoder(&w, &src);
        let v = m.tok.vocab_size() as u32;
        let logp = |dec: &[u32]| -> Vec<f64> {
            let l = reference::logits(&w, &mem, dec).pop().unwrap();
            let top = l.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let z: f64 = l.iter().map(|x| (x - top).exp()).sum();
            l.iter().map(|x| x - top - z.ln()).collect()
        };
        let first = logp(&[0]);
        let mut best = (first[EOS as usize], vec![]);
        let mut offer = |score: f64, ids: Vec<u32>| {
            if score > best.0 {
                best = (score, ids);
            }
        };
        for a in (0..v).filter(|a| *a != EOS) {
            let second = logp(&[0, a]);
            offer((first[a as usize] + second[EOS as usize]) / 2.0, vec![a]);
            for b in (0..v).filter(|b| *b != EOS) {
                let third = logp(&[0, a, b]);
                offer((first[a as usize] + second[b as usize] + third[EOS as usize]) / 3.0, vec![a, b]);
            }
        }
        let cross = m.cross(&m.encode(&src).unwrap());
        let got = m.beam(&cross, LIMIT, (v * v * v) as usize, &mut || true).unwrap();
        assert_eq!((got.ids, got.cut), (best.1, false), "seed {seed}");
    }
}

#[test]
fn a64_mt_beam_search_finds_the_best_sequence() {
    check_beam();
    assert_caught(11, check_beam);
}

#[test]
fn a64_mt_beam_stops_when_asked() {
    let (m, _) = model(41);
    let cross = m.cross(&m.encode(&ids(6, 1)).unwrap());
    let mut left = 2;
    let s = m.beam(&cross, 20, 2, &mut || {
        left -= 1;
        left > 0
    });
    let s = s.unwrap();
    assert!(s.stopped && s.ids.len() == 1, "{s:?}");
}

#[test]
fn a64_mt_loops_are_seen_and_repeated_words_are_not() {
    assert!(run::is_loop(&[7; 24]) && !run::is_loop(&[7; 23]));
    let four: Vec<u32> = (0..32).map(|i| i % 8).collect();
    assert!(run::is_loop(&four) && !run::is_loop(&four[1..]));
    let mut broken = four.clone();
    broken[20] = 99;
    assert!(!run::is_loop(&broken));
    assert_eq!((run::out_limit(10), run::out_limit(10_000)), (62, 480));
}

// ------------------------------------------------------------------ the tokenizer

fn tok() -> MtTok {
    MtTok::from_gguf(&gguf(meta(&vocab(true)), &vec![])).unwrap()
}

const BYTES: u32 = 12;

fn check_source_ids() {
    let t = tok();
    let pt = t.tag("pt").unwrap();
    assert_eq!(t.source_ids(pt, "a b"), vec![3, 4, 9, 10, EOS]);
    assert_eq!(t.source_ids(pt, "  a \u{a0} b "), vec![3, 4, 9, 10, EOS], "runs of spaces count as one");
    // a tag, a control token or a byte token written by the user is plain text
    for text in ["<2zh>", "a<2zh>b", "</s>", "<0x41>", "<unk>"] {
        let ids = t.encode(text);
        assert!(!ids.contains(&5) && !ids.contains(&EOS) && !ids.contains(&0), "{text}: {ids:?}");
        assert_eq!(t.decode(&ids), text, "the text itself survives");
    }
}

fn check_bytes() {
    let t = tok();
    let snow = "\u{2603}"; // e2 98 83
    assert_eq!(t.encode(&format!("a{snow}")), vec![9, BYTES + 0xe2, BYTES + 0x98, BYTES + 0x83]);
    assert_eq!(t.decode(&t.encode("a \u{2603}\u{1f600}b")), "a \u{2603}\u{1f600}b");
}

#[test]
fn a64_mt_tags_come_from_the_program_never_from_the_text() {
    check_source_ids();
    assert_caught(9, check_source_ids);
}

#[test]
fn a64_mt_unknown_characters_become_bytes() {
    check_bytes();
    assert_caught(8, check_bytes);
    // a file without the 256 byte tokens keeps the unknown token, which is the one TYPED unknown (0), not the default 2 = </s>
    let plain = MtTok::from_gguf(&gguf(meta(&vocab(false)), &vec![])).unwrap();
    assert_eq!(plain.encode("a\u{2603}"), vec![9, 0]);
}

#[test]
fn a64_mt_text_comes_out_in_whole_characters() {
    let t = tok();
    let mut d = t.detok();
    let steps: Vec<String> = [3, 10, BYTES + 0xe2, BYTES + 0x98, BYTES + 0x83, 4, 9].iter().map(|i| d.push(*i)).collect();
    assert_eq!(steps, ["", "b", "", "", "\u{2603}", "", " a"], "the first space is dropped, a tag gives nothing");
    // an unfinished character and an impossible byte become U+FFFD
    assert_eq!(t.decode(&[9, BYTES + 0xe2, BYTES + 0x98]), "a\u{fffd}");
    assert_eq!(t.decode(&[BYTES + 0xff, 7]), "\u{fffd}a");
}

fn check_langs() {
    assert_eq!((langs::tag_of("pt-BR"), langs::tag_of("zh-Hans"), langs::tag_of("zh-Hant"), langs::tag_of("fil-PH"), langs::tag_of("xx")), (Some("pt"), Some("zh"), Some("zh_Hant"), Some("fil"), None));
    assert!(langs::same("pt-BR", "pt-PT") && langs::same("en", "en-GB") && !langs::same("zh-Hans", "zh-Hant") && !langs::same("xx", "xx"));
}

#[test]
fn a64_mt_language_codes_map_to_the_tags_of_the_model() {
    check_langs();
    assert_caught(12, check_langs);
    let mut codes: Vec<&str> = langs::LANGS.iter().map(|l| l.0).collect();
    codes.sort_unstable();
    codes.dedup();
    assert_eq!(codes.len(), langs::LANGS.len(), "one row per code");
    assert!(langs::NO_PARALLEL.iter().all(|c| langs::tag_of(c).is_some()));
}

// ------------------------------------------------------------------ whole texts and the engine

#[test]
fn a64_mt_translate_keeps_the_lines_and_reports_progress() {
    let (m, _) = model_with(50, true, false);
    let mut out = String::new();
    let mut progress = vec![];
    let r = m
        .translate("pt-BR", "a b.\n\n- ab\n123", 1, &mut |e| {
            match e {
                run::Ev::Text(t) => out.push_str(t),
                run::Ev::Progress(d, t) => progress.push((d, t)),
            }
            true
        })
        .unwrap();
    assert_eq!(progress, [(0, 2), (1, 2), (2, 2)]);
    assert!(out.contains("\n\n- ") && out.ends_with("\n123"), "{out:?}");
    // the same sentences one by one give the same words
    let one = |text: &str| {
        let ids = m.tok.source_ids(m.tok.tag("pt").unwrap(), text);
        let s = m.greedy(&m.cross(&m.encode(&ids).unwrap()), run::out_limit(ids.len()), &mut |_| true).unwrap();
        (m.tok.decode(&s.ids), s.ids.len(), ids.len())
    };
    let (a, b) = (one("a b."), one("ab"));
    assert_eq!(out, format!("{}\n\n- {}\n123", a.0, b.0));
    assert_eq!((r.out_tokens, r.source_tokens, r.stopped), (a.1 + b.1, a.2 + b.2, false));
    // a language the file has no tag for
    let e = m.translate("ja", "a", 1, &mut |_| true).unwrap_err();
    assert_eq!(crate::errcode::parse(&e).unwrap().0, "err_tr_lang_model");
    // nobody listens: it ends at the first event
    let mut calls = 0;
    let r = m.translate("pt-BR", "a. B.", 1, &mut |_| {
        calls += 1;
        false
    });
    assert!(r.unwrap().stopped && calls == 1);
}

fn sse(raw: &str) -> Vec<serde_json::Value> {
    raw.split("\n\n").filter_map(|b| b.strip_prefix("data: ")).map(|d| serde_json::from_str(d).unwrap_or(serde_json::Value::Null)).collect()
}

#[test]
fn a64_mt_events_have_the_shape_the_page_reads() {
    let (m, _) = model_with(50, true, false);
    let collect = |code: &str| {
        let mut raw = String::new();
        answer(&m, code, 1, "a b", &mut |b| {
            raw.push_str(std::str::from_utf8(&b).unwrap());
            true
        }, &|| false);
        raw
    };
    let raw = collect("pt-BR");
    assert!(raw.ends_with("data: [DONE]\n\n"));
    let ev = sse(&raw);
    assert_eq!(ev[0]["buriti_progress"], serde_json::json!({ "done": 0, "total": 1 }));
    let last = &ev[ev.len() - 2];
    assert!(matches!(last["choices"][0]["finish_reason"].as_str(), Some("stop" | "length")), "{last}");
    assert!(last["usage"]["completion_tokens"].is_u64());
    let ev = sse(&collect("ja"));
    assert_eq!((ev.len(), ev[0]["buriti_error"]["code"].as_str()), (1, Some("err_tr_lang_model")));
}

fn write_model(path: &std::path::Path, drop: Option<&str>) {
    let voc = vocab(true);
    let (mut ts, _) = tensors(50, voc.len(), true);
    ts.retain(|t| Some(t.0.as_str()) != drop);
    crate::hfmodel::testkit_model::write_gguf_file(path, &meta(&voc), &ts);
}

fn request(text: &str) -> ChatRequest {
    ChatRequest { messages: vec![ChatMsg { role: role("pt-BR", 1), content: text.into() }], temperature: Some(0.0), max_tokens: None, stop: vec![], sampling: Default::default(), images: vec![], audios: vec![], constraint: None }
}

/// The state after the load, with a time limit.
async fn settled(e: &TranslationEngine) -> crate::engine::EngineStatus {
    for _ in 0..600 {
        let s = e.status().await;
        if s.state != "starting" {
            return s;
        }
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
    }
    panic!("the model did not load in 30 s");
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn a64_mt_engine_loads_a_file_translates_and_stops() {
    use futures_util::StreamExt;
    let mut id = [0u8; 8];
    getrandom::fill(&mut id).unwrap();
    let dir = std::env::temp_dir().join(format!("buriti-mt-test-{}-{}", std::process::id(), u64::from_le_bytes(id)));
    std::fs::create_dir_all(&dir).unwrap();
    let (good, broken) = (dir.join("mt.gguf"), dir.join("broken.gguf"));
    write_model(&good, None);
    write_model(&broken, Some("dec.blk.1.cross_attn_k.weight"));
    assert!(is_seq2seq_file(&good) && !is_seq2seq_file(&dir.join("absent.gguf")));
    let paths = Paths { home: dir.clone(), models: dir.clone(), engine_dir: dir.join("engine"), history: dir.join("history"), settings_file: dir.join("settings.json") };
    let e = TranslationEngine::new(paths);
    let with = |p: &std::path::Path| Settings { model: String::new(), model_path: p.to_string_lossy().to_string(), threads: 2, ..Settings::default() };

    e.start(&with(&broken)).await.unwrap();
    let s = settled(&e).await;
    assert_eq!(s.state, "error");
    assert!(s.message.unwrap().contains("missing tensor: dec.blk.1.cross_attn_k.weight"));

    e.start(&with(&good)).await.unwrap();
    assert_eq!(settled(&e).await.state, "ready");
    let mut raw = String::new();
    let mut st = e.chat(request("a b. Ab ab.")).await.unwrap();
    while let Some(b) = st.next().await {
        raw.push_str(std::str::from_utf8(&b.unwrap()).unwrap());
    }
    // the same file read by the library gives the same text
    let direct = {
        let m = T5::load(&good).unwrap();
        let mut out = String::new();
        m.translate("pt-BR", "a b. Ab ab.", 1, &mut |e| {
            if let run::Ev::Text(t) = e {
                out.push_str(t);
            }
            true
        })
        .unwrap();
        out
    };
    let text: String = sse(&raw).iter().filter_map(|v| v["choices"][0]["delta"]["content"].as_str()).collect();
    assert_eq!(text, direct);
    // a chat request is refused
    let mut chat = request("hello");
    chat.messages[0].role = "user".into();
    assert!(e.chat(chat).await.is_err());
    e.stop().await;
    assert_eq!(e.status().await.state, "stopped");
    assert!(e.chat(request("a")).await.is_err());
    let _ = std::fs::remove_dir_all(&dir);
}

// ------------------------------------------------------------------ malformed files

#[test]
fn a64_mt_malformed_files_are_errors_not_panics() {
    let voc = vocab(false);
    let load = |edit: &dyn Fn(&mut Vec<(String, Value)>, &mut Tensors)| {
        let (mut m, (mut t, _)) = (meta(&voc), tensors(1, voc.len(), false));
        edit(&mut m, &mut t);
        T5::from_gguf(gguf(m, &t), false).map(|_| ()).unwrap_err()
    };
    let put = |m: &mut Vec<(String, Value)>, k: &str, v: Value| {
        m.retain(|x| x.0 != k);
        m.push((k.to_string(), v));
    };
    // every tensor is needed
    for (name, ..) in tensors(1, voc.len(), false).0 {
        let e = load(&|_, t| t.retain(|x| x.0 != name));
        assert!(e.contains(&name) || name == "output.weight" || name.contains("ffn_gate"), "{name}: {e}");
    }
    // a wrong shape (one row less) of every matrix and vector
    for (i, (name, dims, ..)) in tensors(1, voc.len(), false).0.iter().enumerate() {
        let e = load(&|_, t| {
            let last = dims.len() - 1;
            t[i].1[last] -= 1;
            let n: usize = t[i].1.iter().product();
            t[i].3.truncate(n * 4);
        });
        assert!(e.contains(name.as_str()), "{name}: the error does not name the tensor: {e}");
    }
    for (k, v) in [
        ("t5.block_count", 0), ("t5.block_count", u64::MAX), ("t5.block_count", 3), ("t5.decoder_block_count", 0), ("t5.decoder_block_count", 100_000), ("t5.embedding_length", 0), ("t5.embedding_length", 64),
        ("t5.feed_forward_length", 0), ("t5.attention.head_count", 0), ("t5.attention.head_count", u64::MAX), ("t5.attention.key_length", 0), ("t5.attention.key_length", 1 << 40),
        ("t5.attention.relative_buckets_count", 0), ("t5.attention.relative_buckets_count", 30), ("t5.attention.relative_buckets_count", 256), ("t5.decoder_start_token_id", 999), ("t5.decoder_start_token_id", u64::MAX),
        ("tokenizer.ggml.eos_token_id", 999), ("tokenizer.ggml.unknown_token_id", 999),
    ] {
        assert!(!load(&|m, _| put(m, k, Value::U(v))).is_empty(), "{k} = {v}");
    }
    load(&|m, _| put(m, "t5.attention.layer_norm_rms_epsilon", Value::F(f64::NAN)));
    load(&|m, _| put(m, "general.architecture", Value::S("t5encoder".into())));
    load(&|m, _| put(m, "tokenizer.ggml.scores", Value::A(vec![Value::F(0.0)])));
    load(&|m, _| put(m, "tokenizer.ggml.token_type", Value::A(vec![Value::U(1)])));
    load(&|m, _| m.retain(|x| x.0 != "tokenizer.ggml.tokens"));
    // one bias table per layer is umT5, another model
    load(&|_, t| {
        let mut x = t.iter().find(|x| x.0 == "enc.blk.0.attn_rel_b.weight").unwrap().clone();
        x.0 = "enc.blk.1.attn_rel_b.weight".into();
        t.push(x);
    });
    // ids outside the vocabulary
    let (m, _) = model(1);
    assert!(m.encode(&[999]).is_err() && m.encode(&[]).is_err());
    let cross = m.cross(&m.encode(&[7]).unwrap());
    assert!(m.decode(&cross, &mut m.new_cache(), &[999]).is_err() && m.decode(&cross, &mut m.new_cache(), &[]).is_err());
}

// ------------------------------------------------------------------ the real file (only by hand)

/// `BURITI_MT_FILE=<madlad .gguf>`: prints the ids of the sources and the translations. `BURITI_MT_TEXTS` = a JSON list of
/// `[code, text]`; without it, the two examples of the model card. `BURITI_MT_BEAMS` = 1 to 4.
#[test]
#[ignore = "needs a real MADLAD-400 GGUF"]
fn a64_mt_real_file() {
    let Ok(file) = std::env::var("BURITI_MT_FILE") else { return };
    let beams = std::env::var("BURITI_MT_BEAMS").ok().and_then(|v| v.parse().ok()).unwrap_or(1);
    let t0 = std::time::Instant::now();
    let m = T5::load(std::path::Path::new(&file)).unwrap();
    println!("loaded in {:.1} s: {:?}", t0.elapsed().as_secs_f32(), m.cfg);
    // every language the window offers has its tag in the real file
    for (code, tag) in langs::LANGS {
        assert!(m.tok.tag(tag).is_some(), "{code}: no tag <2{tag}>");
    }
    let card = std::env::var("BURITI_MT_TEXTS").is_err();
    let texts: Vec<(String, String)> = match std::env::var("BURITI_MT_TEXTS") {
        Ok(p) => serde_json::from_str(&std::fs::read_to_string(p).unwrap()).unwrap(),
        Err(_) => vec![("pt-BR".into(), "I love pizza!".into()), ("de".into(), "How are you, my friend?".into())],
    };
    let mut got = vec![];
    for (code, text) in &texts {
        let t = std::time::Instant::now();
        println!("[{code}] {text}\n  ids {:?}", m.tok.source_ids(m.tok.tag(langs::tag_of(code).unwrap()).unwrap(), text));
        let mut out = String::new();
        let r = m
            .translate(code, text, beams, &mut |e| {
                if let run::Ev::Text(t) = e {
                    out.push_str(t);
                }
                true
            })
            .unwrap();
        println!("  -> {out}\n  {} tokens in {:.1} s, cut: {}", r.out_tokens, t.elapsed().as_secs_f32(), r.cut);
        got.push(out);
    }
    if card {
        // the card used the float model; the Q4_K_M file says "amo" (run of 2026-12-27)
        assert!(["Eu adoro pizza!", "Eu amo pizza!"].contains(&got[0].as_str()) && got[1] == "Wie geht es dir, mein Freund?", "the examples of the model card: {got:?}");
    }
}
