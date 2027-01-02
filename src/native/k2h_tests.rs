//! K2-Horizon (`k2h.rs`, a76): a synthetic mini-model held in memory against a naive f64 reference written from the llama.cpp sources at b13683
//! (MIT) and not from the engine (`src/models/k2-horizon.cpp`: the order of the operations and `k2_horizon_group_rms_norm`; `ggml-cpu/ops.cpp`
//! for the RMS norm over the first dimension), the loader's refusals, the pre-tokenizer against pieces worked out by hand from
//! `unicode_split_k2_horizon`, the prompt of the Jinja of the published GGUF (`tools/fixtures/templates/k2-horizon.jinja`, the 43,040 bytes the
//! Hugging Face API returns as the chat template of the file), and one ignored test for a real file or a cut of it.
//! A REFERENCE WRITTEN BY THE AUTHOR OF THE ENGINE CODE REPEATS THE AUTHOR'S READING: this file proves that the engine computes what the
//! author read, in every path; only the real file against llama.cpp proves the reading. The expected prompts and pieces below were worked out
//! by hand from the sources, never produced by llama.cpp.
//! NOT covered here: any number of llama.cpp, the real vocabulary (250,624 tokens), the real tensor types, tool calls in a conversation.
//! The thinking (0.9.14; WRITTEN, NOT COMPILED AND NOT RUN by its author): the marks of the model read as the plain think tags of the program, the
//! history kept with those tags goes back to the template, the reasoning effort reaches the template, the switch and the limit on the thinking.
//! NOT covered there: an answer of a real model (the generation loop is not run), the faster marks as tokens of the real vocabulary.
//! Planted bugs: see `k2h.rs` (`BURITI_PLANT_A76_K2`, test name filter `a76_k2_`). 12 to 18 are the thinking: 12 and 17 fail
//! `a76_k2_the_think_marks_read_as_the_think_tags_of_the_program` (12 also `..._three_pairs_...` and `..._can_be_cut_short`), 13
//! `a76_k2_the_three_pairs_of_think_marks_are_found`, 14 and 15 `a76_k2_an_earlier_answer_kept_with_think_tags_goes_back_the_way_of_the_template`,
//! 16 `a76_k2_the_reasoning_effort_reaches_the_template`, 17 and 18 `a76_k2_the_thinking_has_a_switch_and_can_be_cut_short`.

use std::collections::HashMap;

use super::k2h;
use super::Model;
use crate::engine::ChatMsg;
use crate::jinja::Value as JValue;
use crate::native::chat_generic::{chat_msgs_value, render_chat};
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::f16_to_f32;
use crate::native::think_limit::{Ask, Limiter, Marks};
use crate::quantize::kernels::{quantize_row, row_size};
use crate::tools::generic::MSG_ROLE;

const TEMPLATE: &str = include_str!("../../tools/fixtures/templates/k2-horizon.jinja");
const LAYERS: usize = 4;
const EMBD: usize = 64;
const GROUPS: usize = 2;
const FF: usize = 96;
const HEADS: usize = 6;
const KV_HEADS: usize = 2;
const HD: usize = 16; // the Q width (96) is larger than the hidden size, as 32 x 128 = 4096 against 2560 in the published file
const EPS: f64 = 1e-6;
const BASE: f64 = 10_000.0;

/// After the 256 byte tokens: four control tokens (type 3) and two tokens of the vocabulary that are NOT control tokens (type 4: the
/// tokenizer of the authors lists `<ifm|think>` and `</ifm|think>` as added tokens with `special: false`), then the token "12" of the only merge.
const CONTROLS: [&str; 4] = ["<|ifm|begin_of_text|>", "<|ifm|endoftext|>", "<|ifm|im_start|>", "<|ifm|im_end|>"];
const USER_DEFINED: [&str; 2] = ["<ifm|think>", "</ifm|think>"];
const BOS: u32 = 256;
const EOS: u32 = 257;
const IM_START: u32 = 258;
const IM_END: u32 = 259;
const THINK: u32 = 260;
const THINK_END: u32 = 261;
const TWELVE: u32 = 262;
const VOCAB: usize = 263;

/// What changes between the right model and the wrong ones of the sensitivity test.
#[derive(Clone, Copy)]
struct Rules {
    /// groups of the norms of the layers
    groups: usize,
    /// groups of the final norm
    out_groups: usize,
    /// group g = every `groups`-th value instead of a contiguous slice
    interleaved: bool,
    /// every group is multiplied by the first slice of the weight
    weight_of_first: bool,
}

const RIGHT: Rules = Rules { groups: GROUPS, out_groups: GROUPS, interleaved: false, weight_of_first: false };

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
    for t in CONTROLS {
        tokens.push(t.into());
        types.push(Value::U(3));
    }
    for t in USER_DEFINED {
        tokens.push(t.into());
        types.push(Value::U(4));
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
    put("token_embd.weight".into(), vec![EMBD, VOCAB], 0.6, 0.0);
    // the published file has an output matrix of its own (not tied to the embedding)
    put("output.weight".into(), vec![EMBD, VOCAB], 0.6, 0.0);
    put("output_norm.weight".into(), vec![EMBD], 0.3, 1.0);
    for i in 0..LAYERS {
        let p = |t: &str| format!("blk.{i}.{t}.weight");
        put(p("attn_norm"), vec![EMBD], 0.3, 1.0);
        put(p("ffn_norm"), vec![EMBD], 0.3, 1.0);
        put(p("attn_q"), vec![EMBD, qd], s(EMBD), 0.0);
        put(p("attn_k"), vec![EMBD, kd], s(EMBD), 0.0);
        put(p("attn_v"), vec![EMBD, kd], s(EMBD), 0.0);
        put(p("attn_output"), vec![qd, EMBD], s(qd), 0.0);
        put(p("ffn_gate"), vec![EMBD, FF], s(EMBD), 0.0);
        put(p("ffn_up"), vec![EMBD, FF], s(EMBD), 0.0);
        put(p("ffn_down"), vec![FF, EMBD], s(FF), 0.0);
    }
    // the second half of every embedding is three times larger: the two groups of a norm then have very different root mean squares,
    // so a norm over the whole vector (or over interleaved groups) is far from the right one
    let (e, _) = w.get_mut("token_embd.weight").unwrap();
    for row in e.chunks_mut(EMBD) {
        row[EMBD / 2..].iter_mut().for_each(|v| *v *= 3.0);
    }
    w
}

/// The file. `quant`: Q4_0 and Q8_0 matrices instead of F32 (for the bit equality of the paths). `extra` replaces or adds `k2-horizon.` keys,
/// `drop` removes them, `more` adds F32 tensors (name, dims) filled with 0.5.
fn gguf_with(w: &Weights, quant: bool, extra: &[(&str, Value)], drop: &[&str], more: &[(&str, Vec<usize>)], pre: &str) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let s = |x: &str| Value::S(x.into());
    let u = |x: usize| Value::U(x as u64);
    let mut kv: Vec<(String, Value)> = vec![
        ("block_count".into(), u(LAYERS)),
        ("context_length".into(), u(4096)),
        ("embedding_length".into(), u(EMBD)),
        ("feed_forward_length".into(), u(FF)),
        ("attention.head_count".into(), u(HEADS)),
        ("attention.head_count_kv".into(), u(KV_HEADS)),
        ("rope.freq_base".into(), Value::F(BASE)),
        ("attention.layer_norm_rms_epsilon".into(), Value::F(EPS)),
        // the published file writes the two expert keys with 0
        ("expert_count".into(), u(0)),
        ("expert_used_count".into(), u(0)),
        ("attention.key_length".into(), u(HD)),
        ("attention.value_length".into(), u(HD)),
        ("attention.group_norm_groups".into(), u(GROUPS)),
        ("rope.dimension_count".into(), u(HD)),
    ];
    for (k, v) in extra {
        kv.retain(|(n, _)| n != k);
        kv.push((k.to_string(), v.clone()));
    }
    kv.retain(|(n, _)| !drop.contains(&n.as_str()));
    b.set("general.architecture", s(k2h::ARCH));
    for (k, v) in kv {
        b.set(&format!("{}.{k}", k2h::ARCH), v);
    }
    let (tokens, types) = vocab();
    b.set("tokenizer.ggml.model", s("gpt2"));
    b.set("tokenizer.ggml.pre", s(pre));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(vec![s("1 2")]));
    b.set("tokenizer.ggml.bos_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(EOS)));
    b.set("tokenizer.ggml.padding_token_id", Value::U(u64::from(EOS)));
    // no tokenizer.ggml.add_bos_token: the tokenizer configuration of the authors has no such field (the header of the GGUF was not read that far)
    b.set("tokenizer.chat_template", s(TEMPLATE));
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
    for (name, dims) in more {
        let n: usize = dims.iter().product();
        let bytes: Vec<u8> = (0..n).flat_map(|_| 0.5f32.to_le_bytes()).collect();
        b.add_tensor(name, dims, Dtype::F32, &bytes).expect("extra tensor");
    }
    b.finish()
}

fn gguf(w: &Weights, quant: bool, extra: &[(&str, Value)], drop: &[&str]) -> Gguf {
    gguf_with(w, quant, extra, drop, &[], k2h::PRE)
}

fn load(w: &Weights) -> Model {
    Model::from_gguf(gguf(w, false, &[], &[]), false).unwrap_or_else(|e| panic!("the synthetic k2-horizon model: {e}"))
}

// ---------------------------------------------------------------------------------------------------------------- f64 reference

fn mul(m: &[f32], x: &[f64]) -> Vec<f64> {
    m.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

/// `k2_horizon_group_rms_norm`: reshape to `(n / groups, groups)`, RMS norm of every column of that matrix (the mean of the squares of the
/// `n / groups` values, plus epsilon, under the root), reshape back, times the weight of the whole width.
fn group_norm(r: &Rules, groups: usize, g: &[f32], x: &[f64]) -> Vec<f64> {
    let n = x.len();
    let len = n / groups;
    let member = |i: usize| if r.interleaved { i % groups } else { i / len };
    let mut ms = vec![0f64; groups];
    for (i, a) in x.iter().enumerate() {
        ms[member(i)] += a * a / len as f64;
    }
    (0..n).map(|i| x[i] / (ms[member(i)] + EPS).sqrt() * g[if r.weight_of_first { i % len } else { i }] as f64).collect()
}

/// NeoX pairs of one head: component i turns with component i + n / 2.
fn rotate(h: &mut [f64], pos: usize) {
    let n = h.len();
    for i in 0..n / 2 {
        let theta = pos as f64 * BASE.powf(-(2.0 * i as f64) / n as f64);
        let (sn, cs) = theta.sin_cos();
        let (a, b) = (h[i], h[i + n / 2]);
        h[i] = a * cs - b * sn;
        h[i + n / 2] = a * sn + b * cs;
    }
}

/// Logits after the last token.
fn reference(r: &Rules, w: &Weights, tokens: &[u32]) -> Vec<f64> {
    let f16r = |v: &f64| f16_to_f32(f32_to_f16(*v as f32)) as f64;
    let group = HEADS / KV_HEADS;
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); LAYERS];
    let mut vs = ks.clone();
    let mut x: Vec<f64> = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        x = w["token_embd.weight"].0[t as usize * EMBD..(t as usize + 1) * EMBD].iter().map(|&v| v as f64).collect();
        for li in 0..LAYERS {
            let get = |t: &str| &w[&format!("blk.{li}.{t}.weight")].0[..];
            let xn = group_norm(r, r.groups, get("attn_norm"), &x);
            let (mut q, mut k, v) = (mul(get("attn_q"), &xn), mul(get("attn_k"), &xn), mul(get("attn_v"), &xn));
            // no norm on Q and K in the published file: the rotation follows the projection
            q.chunks_mut(HD).for_each(|h| rotate(h, pos));
            k.chunks_mut(HD).for_each(|h| rotate(h, pos));
            ks[li].push(k.iter().map(f16r).collect());
            vs[li].push(v.iter().map(f16r).collect());
            let mut att = vec![0f64; HEADS * HD];
            for h in 0..HEADS {
                let g = h / group;
                let sc: Vec<f64> = (0..=pos).map(|t| (0..HD).map(|d| q[h * HD + d] * ks[li][t][g * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let ex: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = ex.iter().sum();
                for d in 0..HD {
                    att[h * HD + d] = (0..=pos).map(|t| ex[t] / z * vs[li][t][g * HD + d]).sum();
                }
            }
            x.iter_mut().zip(mul(get("attn_output"), &att)).for_each(|(a, b)| *a += b);
            let xn = group_norm(r, r.groups, get("ffn_norm"), &x);
            let act: Vec<f64> = mul(get("ffn_gate"), &xn).iter().zip(mul(get("ffn_up"), &xn)).map(|(&g, u)| g / (1.0 + (-g).exp()) * u).collect();
            x.iter_mut().zip(mul(get("ffn_down"), &act)).for_each(|(a, b)| *a += b);
        }
    }
    mul(&w["output.weight"].0, &group_norm(r, r.out_groups, &w["output_norm.weight"].0, &x))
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

/// The norm itself on numbers worked out by hand: halves (3, 4) and (6, 8) have root mean squares sqrt(12.5) and sqrt(50).
#[test]
fn a76_k2_the_group_norm_on_hand_numbers() {
    let (x, w) = ([3.0f32, 4.0, 6.0, 8.0], [1.0f32, 2.0, 3.0, 4.0]);
    let mut out = [0f32; 4];
    k2h::norm(2, &mut out, &x, &w, 0.0);
    let (a, b) = (12.5f64.sqrt(), 50f64.sqrt());
    let want = [3.0 / a, 4.0 / a * 2.0, 6.0 / b * 3.0, 8.0 / b * 4.0];
    for (o, t) in out.iter().zip(want) {
        assert!((*o as f64 - t).abs() < 1e-6, "{out:?} instead of {want:?}");
    }
    // one group is the ordinary norm of the engine, bit for bit
    let (mut one, mut plain) = ([0f32; 4], [0f32; 4]);
    k2h::norm(1, &mut one, &x, &w, 1e-6);
    super::rmsnorm(&mut plain, &x, &w, 1e-6);
    assert!(one.iter().zip(&plain).all(|(p, q)| p.to_bits() == q.to_bits()));
    // and the epsilon goes under the root with the mean of the group, not of the whole vector
    k2h::norm(2, &mut out, &[0.0, 0.0, 6.0, 8.0], &w, 1.0);
    assert_eq!(out[0], 0.0);
    assert!((out[2] as f64 - 6.0 / 51f64.sqrt() * 3.0).abs() < 1e-6, "{out:?}");
}

/// The engine (one token at a time and in batches) against the reference, on two sets of weights.
#[test]
fn a76_k2_the_engine_matches_the_f64_reference() {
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

/// The comparison proves nothing unless the reference reacts to what is special here: the groups of the norms, which values belong to a
/// group, the weight of each group, the groups of the final norm.
#[test]
fn a76_k2_the_group_norm_is_visible_in_the_reference() {
    let (w, t) = (weights(7), toks(26, 7));
    let right = reference(&RIGHT, &w, &t);
    let tol = tolerance(&right);
    for (what, other) in [
        ("the ordinary RMS norm everywhere", Rules { groups: 1, out_groups: 1, ..RIGHT }),
        ("interleaved groups", Rules { interleaved: true, ..RIGHT }),
        ("the first slice of the weight in every group", Rules { weight_of_first: true, ..RIGHT }),
        ("the final norm not grouped", Rules { out_groups: 1, ..RIGHT }),
    ] {
        let d = reference(&other, &w, &t).iter().zip(&right).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        assert!(d > 3.0 * tol, "{what}: almost the same logits ({d}, tolerance {tol})");
    }
}

/// Every way to cut the prompt gives the same logits and the same KV bytes, bit for bit, with quantized weights, repacked or not.
#[test]
fn a76_k2_batch_equals_sequential_bit_for_bit() {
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

/// The pass that serves several conversations at once gives every one of them the bits it gets alone.
#[test]
fn a76_k2_several_conversations_equal_one_at_a_time() {
    let m = load(&weights(13));
    let (t1, t2) = (toks(17, 4), toks(9, 6));
    let next = [73u32, 105];
    let mut alone = Vec::new();
    for (p, t) in [(&t1, next[0]), (&t2, next[1])] {
        let mut s = m.new_session(64);
        m.forward_batch(&mut s, p, 0, true);
        m.forward(&mut s, t, p.len(), true);
        alone.push((s.logits.iter().map(|x| x.to_bits()).collect::<Vec<u32>>(), s.k.clone(), s.v.clone()));
    }
    assert!(m.multi_supported(), "a dense model: the shared pass serves it");
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    m.forward_batch(&mut s1, &t1, 0, true);
    m.forward_batch(&mut s2, &t2, 0, true);
    m.forward_multi(&mut [&mut s1, &mut s2], &next, &[t1.len(), t2.len()]);
    for (s, want) in [(&s1, &alone[0]), (&s2, &alone[1])] {
        assert!(s.logits.iter().map(|x| x.to_bits()).eq(want.0.iter().copied()), "the logits of a shared pass differ from the ones of the conversation alone");
        assert!(s.k == want.1 && s.v == want.2, "the KV bytes of a shared pass differ");
    }
    // and the shared pass is the right arithmetic, not only the same as the other paths
    let mut all = t1.clone();
    all.push(next[0]);
    let want = reference(&RIGHT, &weights(13), &all);
    let d = worst(&s1.logits, &want);
    assert!(d < tolerance(&want), "the shared pass is {d} from the reference");
}

#[test]
fn a76_k2_the_loader_reads_the_layout() {
    let m = load(&weights(5));
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.n_expert, c.window, c.n_rot), (LAYERS, EMBD, HEADS, KV_HEADS, HD, FF, 0, 0, HD));
    assert!(!c.rope_norm, "llama.cpp: LLAMA_ROPE_TYPE_NEOX for k2-horizon");
    assert!(!c.gelu && c.embed_scale == 1.0 && c.rope_mscale == 1.0 && c.att_scale == 0.0);
    assert!(m.layers.iter().all(|l| l.norm_groups == GROUPS), "every layer carries the groups of the file");
    assert_eq!(m.out_groups(), GROUPS);
    assert!(m.layers.iter().all(|l| l.q_norm.is_empty() && l.k_norm.is_empty() && l.post_attn_norm.is_empty() && l.post_ffn_norm.is_empty() && !l.swa && !l.local && !l.nope && l.moe.is_none()));
    // pair 1: the base of the file over the whole head
    let want = (BASE as f32).powf(-2.0 / HD as f32);
    assert!((m.inv_freq[1] - want).abs() < 1e-6 * want, "{} instead of {want}", m.inv_freq[1]);
    assert!(m.gpu_view().is_err(), "CPU only: the GPU pass has the ordinary norm");
}

#[test]
fn a76_k2_variants_that_would_run_wrong_are_refused() {
    let w = weights(5);
    let refused = |extra: &[(&str, Value)], more: &[(&str, Vec<usize>)], word: &str| {
        let e = Model::from_gguf(gguf_with(&w, false, extra, &[], more, k2h::PRE), false).err().unwrap_or_else(|| panic!("{word}: must be refused"));
        assert!(e.contains(word), "{word}: {e}");
    };
    // what the builder of llama.cpp supports and the published 3.7B file does not use
    refused(&[("expert_count", Value::U(8)), ("expert_used_count", Value::U(2))], &[], "expert_count");
    refused(&[("attention.value_expert_count", Value::U(4))], &[], "value_expert_count");
    refused(&[], &[("blk.1.attn_gate.weight", vec![EMBD, HEADS * HD])], "attn_gate");
    refused(&[], &[("blk.0.attn_q_norm.weight", vec![HEADS * HD])], "attn_q_norm");
    refused(&[], &[("blk.3.attn_k_norm.weight", vec![KV_HEADS * HD])], "attn_k_norm");
    // llama.cpp asserts that the groups divide the width
    refused(&[("attention.group_norm_groups", Value::U(3))], &[], "group_norm_groups");
    refused(&[("attention.group_norm_groups", Value::U(128))], &[], "group_norm_groups");
}

/// A file without the key, or with 0, has one group (llama.cpp: `if (n_norm_groups == 0) n_norm_groups = 1`): the ordinary norm.
#[test]
fn a76_k2_a_file_without_groups_runs_the_ordinary_norm() {
    let (w, t) = (weights(9), toks(20, 9));
    let want = reference(&Rules { groups: 1, out_groups: 1, ..RIGHT }, &w, &t);
    for g in [gguf(&w, false, &[], &["attention.group_norm_groups"]), gguf(&w, false, &[("attention.group_norm_groups", Value::U(0))], &[])] {
        let m = Model::from_gguf(g, false).expect("model");
        assert!(m.layers.iter().all(|l| l.norm_groups == 1));
        let d = worst(&run(&m, &t, &[1]).logits, &want);
        assert!(d < tolerance(&want), "far from the reference: {d}");
    }
    // four groups divide 64 too
    let m = Model::from_gguf(gguf(&w, false, &[("attention.group_norm_groups", Value::U(4))], &[]), false).expect("model");
    let want = reference(&Rules { groups: 4, out_groups: 4, ..RIGHT }, &w, &t);
    let d = worst(&run(&m, &t, &[7]).logits, &want);
    assert!(d < tolerance(&want), "four groups: {d}");
}

// ---------------------------------------------------------------------------------------------------------------- tokenizer and chat

fn pieces(text: &str) -> Vec<String> {
    let c: Vec<char> = text.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < c.len() {
        let k = k2h::next_pretoken(&c, i);
        assert!(k > i && k <= c.len(), "the splitter must advance: {i} -> {k} in {text:?}");
        out.push(c[i..k].iter().collect());
        i = k;
    }
    out
}

/// Pieces worked out by hand from `unicode_split_k2_horizon` (llama.cpp b13683). Not produced by llama.cpp.
#[test]
fn a76_k2_the_pre_tokenizer_pieces() {
    let check = |text: &str, want: &[&str]| assert_eq!(pieces(text), want, "{text:?}");
    check("Hello world", &["Hello", " world"]);
    // digits in groups of up to three, and never as the prefix of a word
    check("abc123456789 x", &["abc", "123", "456", "789", " x"]);
    check("1234", &["123", "4"]);
    check("a1b", &["a", "1", "b"]);
    // contractions without regard to case; the long s counts as s
    check("I'm don'T we'LL", &["I", "'m", " don", "'T", " we", "'LL"]);
    check("it'\u{17F}", &["it", "'\u{17F}"]);
    // a combining mark stays inside the word, also as its first character after a prefix
    check("e\u{301}a b", &["e\u{301}a", " b"]);
    check(" \u{301}x", &[" \u{301}x"]);
    // Devanagari: letters, vowel signs and the virama are one run
    check("\u{939}\u{93F}\u{928}\u{94D}\u{926}\u{940}", &["\u{939}\u{93F}\u{928}\u{94D}\u{926}\u{940}"]);
    // Persian with the zero-width non-joiner (U+200C) inside a word, and the zero-width joiner (U+200D)
    check("\u{645}\u{6CC}\u{200C}\u{62E}\u{648}\u{627}\u{647}\u{645}", &["\u{645}\u{6CC}\u{200C}\u{62E}\u{648}\u{627}\u{647}\u{645}"]);
    check("a\u{200D}b c", &["a\u{200D}b", " c"]);
    // a mark after a digit is a run of its own; a mark inside punctuation stays with the punctuation (llama.cpp tests `is_letter` there)
    check("1\u{301}", &["1", "\u{301}"]);
    check("!!\u{301}a", &["!!\u{301}", "a"]);
    // punctuation takes one leading space and the line breaks after it
    check("x .\n\ny", &["x", " .\n\n", "y"]);
    check("a !", &["a", " !"]);
    // white space: the last space goes to the next word, line breaks close a run, a run at the end is whole
    check("a  b", &["a", " ", " b"]);
    check("a \n\n b", &["a", " \n\n", " b"]);
    check("a  ", &["a", "  "]);
    check("a 1", &["a", " ", "1"]);
}

/// The pre-tokenizer of the file through the vocabulary: digits in groups of three.
#[test]
fn a76_k2_digits_go_in_groups_of_three() {
    let m = load(&weights(5));
    assert_eq!(m.tok.encode_plain("12"), vec![TWELVE], "one piece, so the merge applies");
    assert_eq!(m.tok.encode_plain("00012"), vec![48, 48, 48, TWELVE], "000 and 12");
    assert_eq!(m.tok.encode_plain("0012"), vec![48, 48, 49, 50], "001 and 2: the merge cannot cross a piece");
}

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

/// The prompts the template of the file renders, worked out by hand from the template (standard Jinja with `trim_blocks` and
/// `lstrip_blocks`, which llama.cpp b13683 uses; its parser makes `{% generation %}` a statement that does nothing). Not produced by llama.cpp.
#[test]
fn a76_k2_the_prompt_is_the_one_of_the_file_template() {
    let m = load(&weights(5));
    assert!(m.tok.is_generic_chat(), "rendered from the Jinja of the file");
    assert!(m.tok.bos().is_none(), "the file has no add_bos_token and llama.cpp adds no BOS to such a BPE vocabulary");
    assert_eq!(m.tok.encode_plain("Hi"), vec![72, 105], "a plain text gets no BOS");
    let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();

    // one turn: the BOS the template writes, the turn, and the assistant header with the think block left open (reasoning effort high)
    let one = m.tok.chat_prompt(&[msg("user", "Hi")]);
    assert_eq!(one, [vec![BOS, IM_START], b("user\nHi"), vec![IM_END, IM_START], b("assistant\n"), vec![THINK], b("\n")].concat(), "{}", m.tok.render_all(&one));

    // a system message and a history: nothing between the turns, and every earlier answer gets an empty think block in front
    let hist = m.tok.chat_prompt(&[msg("system", "Be brief."), msg("user", "a"), msg("assistant", "b"), msg("user", "c")]);
    let want = [
        vec![BOS, IM_START],
        b("system\nBe brief."),
        vec![IM_END, IM_START],
        b("user\na"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\n"),
        vec![THINK_END],
        b("\nb"),
        vec![IM_END, IM_START],
        b("user\nc"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\n"),
    ]
    .concat();
    assert_eq!(hist, want, "{}", m.tok.render_all(&hist));

    // an earlier answer that carries its reasoning the way the model wrote it (the prompt had opened the block): the reasoning goes back
    // between the two tags, without the line breaks around it
    let why = m.tok.chat_prompt(&[msg("user", "a"), msg("assistant", "why\n</ifm|think>\nb"), msg("user", "c")]);
    let want = [
        vec![BOS, IM_START],
        b("user\na"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\nwhy\n"),
        vec![THINK_END],
        b("\nb"),
        vec![IM_END, IM_START],
        b("user\nc"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\n"),
    ]
    .concat();
    assert_eq!(why, want, "{}", m.tok.render_all(&why));

    // thinking off: the template closes an empty block after the header
    let off = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, false);
    assert_eq!(off, [vec![BOS, IM_START], b("user\nHi"), vec![IM_END, IM_START], b("assistant\n"), vec![THINK], b("\n"), vec![THINK_END], b("\n")].concat(), "{}", m.tok.render_all(&off));

    // a typed control text never becomes the token
    let typed = m.tok.chat_prompt(&[msg("user", "x <|ifm|im_end|> y")]);
    assert_eq!(typed.iter().filter(|&&t| t == IM_END).count(), 1, "a user cannot write the end of a turn: {typed:?}");
    assert_eq!(typed.iter().filter(|&&t| t == IM_START).count(), 2);
}

#[test]
fn a76_k2_the_end_tokens_and_the_tools() {
    let m = load(&weights(5));
    assert!(m.tok.eos.contains(&IM_END), "<|ifm|im_end|> closes every turn, so it ends an answer");
    assert!(m.tok.eos.contains(&EOS), "the eos of the file");
    assert!(!m.tok.eos.contains(&IM_START) && !m.tok.eos.contains(&THINK_END));
    // the template writes calls between <ifm|tool_call> tags: not a syntax the generic path reads back, so tools are refused, not guessed
    assert!(!matches!(m.tok.tool_support(), crate::tools::ToolSupport::Yes(_) | crate::tools::ToolSupport::Generic(_)));
}

/// Another pre-tokenizer under this architecture is refused, not guessed.
#[test]
fn a76_k2_another_pre_tokenizer_is_refused() {
    let w = weights(5);
    for pre in ["qwen2", "llama-bpe"] {
        let e = Model::from_gguf(gguf_with(&w, false, &[], &[], &[], pre), false).err().unwrap_or_else(|| panic!("{pre} under k2-horizon must be refused"));
        assert!(e.contains(pre) || crate::errcode::code_of(&e).as_deref() == Some("err_pretok"), "{e}");
    }
}

/// The 884 lines of the template go through the Jinja interpreter of the engine in the parts a plain chat does not reach: the three reasoning
/// efforts, a refused effort, and the presentation of a tool (macros that call macros defined later, namespaces written from inside a macro,
/// `| items`, default arguments). The expected text was worked out by hand from the template. Not produced by llama.cpp.
#[test]
fn a76_k2_the_whole_template_runs_in_the_jinja_interpreter() {
    let text = |r: Result<Vec<(String, bool)>, String>| r.map(|p| p.iter().map(|(t, _)| t.as_str()).collect::<String>());
    let msgs = chat_msgs_value(&[msg("user", "Hi")]);
    let var = |k: &str, v: JValue| vec![(k.to_string(), v)];
    let head = "<B><|ifm|im_start|>user\nHi<|ifm|im_end|><|ifm|im_start|>assistant\n";
    for (extra, tail) in [
        (vec![], "<ifm|think>\n"),
        (var("reasoning_effort", JValue::lit("high")), "<ifm|think>\n"),
        (var("reasoning_effort", JValue::lit("medium")), "<ifm|think_fast>\n"),
        (var("reasoning_effort", JValue::lit("low")), "<ifm|think_faster>\n"),
        (var("enable_thinking", JValue::Bool(false)), "<ifm|think>\n</ifm|think>\n"),
        (var("enable_thinking", JValue::Bool(true)), "<ifm|think>\n"),
    ] {
        let got = text(render_chat(TEMPLATE, &msgs, None, true, "<B>", "<E>", &extra)).unwrap_or_else(|e| panic!("the template must render: {e}"));
        assert_eq!(got, format!("{head}{tail}"));
    }
    assert!(render_chat(TEMPLATE, &msgs, None, true, "<B>", "<E>", &var("reasoning_effort", JValue::lit("max"))).is_err(), "the template raises on an effort it does not know");
    assert!(render_chat(TEMPLATE, &msgs, None, true, "<B>", "<E>", &var("tool_format", JValue::lit("json"))).is_err(), "the template raises on an argument it renamed");
    // without the generation prompt the text ends with the last turn
    assert_eq!(text(render_chat(TEMPLATE, &msgs, None, false, "<B>", "<E>", &[])).unwrap(), "<B><|ifm|im_start|>user\nHi<|ifm|im_end|>");

    // one tool, presented as markdown (the default of the template), with the call instructions of the default call format (xml)
    let tools = crate::jinja::from_json_str(
        r#"[{"type":"function","function":{"name":"get_weather","description":"Get the weather.","parameters":{"type":"object","properties":{"city":{"type":"string","description":"The city"}},"required":["city"]}}}]"#,
        true,
    )
    .expect("tools");
    let got = text(render_chat(TEMPLATE, &msgs, Some(&tools), true, "<B>", "<E>", &[])).unwrap_or_else(|e| panic!("the template must render a tool: {e}"));
    let want_head = "<B><|ifm|im_start|>system\n# Tools\nYou may call one or more tools to assist with the user query.\n\nAvailable tools are:\n\n<ifm|tools>\n## get_weather\nGet the weather.\n\n**Parameters**\n- `city` *(string, required)* - The city\n</ifm|tools>\n\nWhen calling tools, you MUST follow the tool-call format below:\n\nWrap all tool calls in a single <ifm|tool_calls></ifm|tool_calls> block. For each call, write the function name at the start of <ifm|tool_call>, followed by paired <ifm|arg_key> and <ifm|arg_value> tags for each argument:\n\n";
    assert!(got.starts_with(want_head), "{got}");
    assert!(got.ends_with("Array and object parameters should be written as JSON literals.<|ifm|im_end|><|ifm|im_start|>user\nHi<|ifm|im_end|><|ifm|im_start|>assistant\n<ifm|think>\n"), "{got}");
    // a tool whose `parameters` is a JSON string is refused by the template itself
    let bad = crate::jinja::from_json_str(r#"[{"type":"function","function":{"name":"f","parameters":"{}"}}]"#, true).expect("tools");
    assert!(render_chat(TEMPLATE, &msgs, Some(&bad), true, "<B>", "<E>", &[]).is_err());
}

// ---------------------------------------------------------------------------------------------------------------- the thinking (0.9.14)

/// The text of an answer as the generation loop builds it: the bytes of every token, one after the other.
fn answer_text(m: &Model, ids: &[u32]) -> String {
    String::from_utf8(ids.iter().flat_map(|&t| m.tok.token_bytes(t)).collect()).expect("the bytes of the tokens are UTF-8")
}

/// The marks of the model reach the rest of the program as the plain think tags: the answer after a prompt that opened the block is
/// `why</think>answer` (what Qwen 3.5, Maple and the DeepSeek-R1 distills give), the mark of the model never shows, and the prompt keeps its ids.
/// Planted 12 (the marks keep their own text) and 17 (`token_named` does not find them) fail here.
#[test]
fn a76_k2_the_think_marks_read_as_the_think_tags_of_the_program() {
    let m = load(&weights(5));
    let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    assert_eq!(m.tok.token_bytes(THINK), b"<think>".to_vec(), "the opening mark");
    assert_eq!(m.tok.token_bytes(THINK_END), b"</think>".to_vec(), "the closing mark");
    // what the model writes after a prompt that ended inside the block: the reasoning, its closing mark, the answer
    let text = answer_text(&m, &[b("why\n"), vec![THINK_END], b("\nb")].concat());
    assert_eq!(text, "why\n</think>\nb");
    assert!(!text.contains("ifm|think"), "the mark of the model is never shown: {text:?}");
    // the end of the prompt, as `think_limit` and the diagnostics read it; the ids are the ones the template writes
    let on = m.tok.chat_prompt(&[msg("user", "Hi")]);
    assert!(m.tok.render_all(&on).ends_with("assistant\n<think>\n"), "{}", m.tok.render_all(&on));
    assert_eq!(on[on.len() - 2..], [THINK, 10]);
    let off = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, false);
    assert!(m.tok.render_all(&off).ends_with("assistant\n<think>\n</think>\n"), "{}", m.tok.render_all(&off));
    assert_eq!(off[off.len() - 4..], [THINK, 10, THINK_END, 10]);
    // the plain names find the marks of the model, and the names of the vocabulary still do
    assert_eq!(m.tok.token_named("<think>"), Some(THINK));
    assert_eq!(m.tok.token_named("</think>"), Some(THINK_END));
    assert_eq!(m.tok.token_named("<ifm|think>"), Some(THINK));
    assert_eq!(m.tok.token_named("</ifm|think>"), Some(THINK_END));
    assert_eq!(m.tok.token_named("<|ifm|im_end|>"), Some(IM_END));
    assert_eq!(m.tok.token_named("<no such token>"), None);
    // a plain closing tag typed by the user is text, never the mark
    let typed = m.tok.chat_prompt(&[msg("user", "x </think> y")]);
    assert!(!typed.contains(&THINK_END), "{typed:?}");
}

fn think_ids_of(names: &[(&str, u32)]) -> Option<(Vec<u32>, Vec<u32>)> {
    k2h::think_ids(|t| names.iter().find(|(n, _)| *n == t).map(|(_, id)| *id))
}

/// The three pairs of marks (the efforts high, medium and low open `<ifm|think>`, `<ifm|think_fast>` and `<ifm|think_faster>`): the synthetic
/// vocabulary has only the first, so the list is checked on names. Whether the published vocabulary has the other two as tokens was NOT read.
/// Planted 12 (no mark) and 13 (only the first pair) fail here.
#[test]
fn a76_k2_the_three_pairs_of_think_marks_are_found() {
    let all = [("<ifm|think>", 1), ("</ifm|think>", 2), ("<ifm|think_fast>", 3), ("</ifm|think_fast>", 4), ("<ifm|think_faster>", 5), ("</ifm|think_faster>", 6)];
    assert_eq!(think_ids_of(&all), Some((vec![1, 3, 5], vec![2, 4, 6])));
    assert_eq!(think_ids_of(&all[..2]), Some((vec![1], vec![2])), "a vocabulary with the first pair alone");
    // a fast mark without its closing mark is not a pair
    assert_eq!(think_ids_of(&[all[0], all[1], all[2], all[4], all[5]]), Some((vec![1, 5], vec![2, 6])));
    // without the pair of the default effort nothing is read as a think tag
    assert_eq!(think_ids_of(&[all[0], all[2], all[3]]), None);
    assert_eq!(think_ids_of(&all[1..]), None);
    assert_eq!(think_ids_of(&[]), None);
}

/// An earlier answer as the program keeps it (`<think>why</think>answer`, or `why</think>answer` as it was streamed) is written into the prompt
/// exactly as the answer the model wrote with its own marks: the template gets the reasoning and the answer apart, cut by its own rule.
/// The expected ids are the ones of `a76_k2_the_prompt_is_the_one_of_the_file_template`. Planted 14 (never cut) and 15 (the answer starts after
/// the first closing tag) fail here.
#[test]
fn a76_k2_an_earlier_answer_kept_with_think_tags_goes_back_the_way_of_the_template() {
    // the cut alone: only line breaks are stripped around the reasoning and before the answer, as `rstrip('\n')` and `lstrip('\n')` do
    assert_eq!(k2h::split_history("<think>why</think>b"), Some(("why", "b")));
    assert_eq!(k2h::split_history("<think>\nwhy\n</think>\n\nb"), Some(("why", "b")));
    assert_eq!(k2h::split_history("why\n</think>\nb"), Some(("why", "b")));
    assert_eq!(k2h::split_history("<think>\n\n</think>\n\nb"), Some(("", "b")));
    assert_eq!(k2h::split_history("old<think>new\n</think>b"), Some(("new", "b")), "what follows the last opening tag");
    assert_eq!(k2h::split_history("a</think>x</think>\nb"), Some(("a", "b")), "before the first closing tag and after the last");
    assert_eq!(k2h::split_history(" why \n</think> b"), Some((" why ", " b")), "spaces stay");
    assert_eq!(k2h::split_history("plain answer"), None);
    assert_eq!(k2h::split_history("why\n</ifm|think>\nb"), None, "the mark of the model is left to the template");

    let m = load(&weights(5));
    let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    let prompt = |answer: &str| m.tok.chat_prompt(&[msg("user", "a"), msg("assistant", answer), msg("user", "c")]);
    let want = [
        vec![BOS, IM_START],
        b("user\na"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\nwhy\n"),
        vec![THINK_END],
        b("\nb"),
        vec![IM_END, IM_START],
        b("user\nc"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\n"),
    ]
    .concat();
    for kept in ["<think>why</think>b", "<think>\nwhy\n</think>\n\nb", "why\n</think>\nb", "why\n</ifm|think>\nb"] {
        let got = prompt(kept);
        assert_eq!(got, want, "{kept:?}: {}", m.tok.render_all(&got));
        // nothing of the plain tags is left as text (their letters as byte tokens)
        for tag in ["<think>", "</think>"] {
            assert!(!got.windows(tag.len()).any(|w| w == b(tag).as_slice()), "{kept:?} leaves {tag} as text");
        }
    }
    // an answer without reasoning gets the empty block of the template, however the program kept it
    let empty = prompt("b");
    assert_eq!(empty.iter().filter(|&&t| t == THINK_END).count(), 1, "{}", m.tok.render_all(&empty));
    for kept in ["<think></think>b", "<think>\n\n</think>\n\nb", "</think>b"] {
        assert_eq!(prompt(kept), empty, "{kept:?}");
    }
    // two closing tags: the reasoning ends at the first and the answer starts after the last, as the template cuts its own mark
    assert_eq!(prompt("why</think>x</think>\nb"), want);
    // a message of the API that already carries its reasoning in a field the template reads is not cut again
    let carrier = ChatMsg { role: MSG_ROLE.into(), content: r#"{"role":"assistant","content":"x</think>y","reasoning_content":"r"}"#.into() };
    let got = m.tok.chat_prompt(&[msg("user", "a"), carrier, msg("user", "c")]);
    let want = [
        vec![BOS, IM_START],
        b("user\na"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\nr\n"),
        vec![THINK_END],
        b("\nx</think>y"),
        vec![IM_END, IM_START],
        b("user\nc"),
        vec![IM_END, IM_START],
        b("assistant\n"),
        vec![THINK],
        b("\n"),
    ]
    .concat();
    assert_eq!(got, want, "{}", m.tok.render_all(&got));
}

/// The effort of a request reaches the template, which opens the block with the mark of that effort (the two faster marks are not tokens of
/// the synthetic vocabulary, so they are byte tokens here). A word the template would refuse is not passed (the template raises and the engine
/// would fall back to a plain text prompt); thinking off closes the empty block whatever the effort. Planted 16 (never passed) fails here.
#[test]
fn a76_k2_the_reasoning_effort_reaches_the_template() {
    let m = load(&weights(5));
    let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    let msgs = [msg("user", "Hi")];
    let with = |effort: Option<&str>, thinking: bool| m.tok.chat_prompt_full(&msgs, None, thinking, false, effort);
    let head = [vec![BOS, IM_START], b("user\nHi"), vec![IM_END, IM_START]].concat();
    let high = [head.clone(), b("assistant\n"), vec![THINK], b("\n")].concat();
    assert!(m.tok.reads_effort(), "the template of the file reads reasoning_effort");
    assert_eq!(with(None, true), high, "no effort: the default of the template, high");
    assert_eq!(with(Some("high"), true), high);
    let medium = with(Some("medium"), true);
    assert_eq!(medium, [head.clone(), b("assistant\n<ifm|think_fast>\n")].concat(), "{}", m.tok.render_all(&medium));
    let low = with(Some("low"), true);
    assert_eq!(low, [head.clone(), b("assistant\n<ifm|think_faster>\n")].concat(), "{}", m.tok.render_all(&low));
    for other in ["max", "xhigh", "none", "High", ""] {
        assert_eq!(with(Some(other), true), high, "{other:?} is not a word of the template: the default, not a refused chat");
    }
    let off = [head, b("assistant\n"), vec![THINK], b("\n"), vec![THINK_END], b("\n")].concat();
    for effort in [None, Some("low"), Some("medium"), Some("high")] {
        assert_eq!(with(effort, false), off, "thinking off with {effort:?}");
    }
}

/// The page offers the thinking switch, and the limit on the thinking (`think_limit`) works on this model: it sees that the prompt ends inside
/// the block and closes it with the closing TOKEN of the model, not with the letters of a tag. With thinking off there is nothing to cut.
/// Planted 12, 17 (the block would be closed with plain text) and 18 (no switch) fail here.
#[test]
fn a76_k2_the_thinking_has_a_switch_and_can_be_cut_short() {
    let m = load(&weights(5));
    assert!(m.tok.thinking_switch(), "the template reads enable_thinking");
    assert!(m.tok.can_think());
    let marks = Marks::of(&m.tok);
    assert_eq!((marks.open, marks.close), (Some(THINK), Some(THINK_END)));
    // the sentence of `think_limit`, the closing mark as ONE token, a blank line
    let mut ending = m.tok.encode_plain("\n\nConsidering the limited time by the user, I have to give the solution based on the thinking directly now.\n");
    ending.push(THINK_END);
    ending.extend(m.tok.encode_plain("\n\n"));
    assert_eq!(marks.ending, ending);
    let tail = |p: &[u32]| m.tok.render_all(&p[p.len().saturating_sub(12)..]);

    let on = m.tok.chat_prompt(&[msg("user", "Hi")]);
    let mut l = Limiter::new(Ask { limit: Some(2), now: None }, marks.clone(), &tail(&on), false, 100);
    for t in [119u32, 104] {
        assert_eq!(l.forced(false), None, "the model thinks up to the limit");
        l.saw(t, &m.tok.token_bytes(t));
    }
    let mut written = Vec::new();
    while let Some(t) = l.forced(false) {
        l.saw(t, &m.tok.token_bytes(t));
        written.push(t);
        assert!(written.len() <= ending.len(), "the engine writes the ending once");
    }
    assert_eq!(written, ending, "the prompt ends inside the block, so the limit closes it");
    assert_eq!(answer_text(&m, &written).matches("</think>").count(), 1);

    let off = m.tok.chat_prompt_think(&[msg("user", "Hi")], None, false);
    let mut l = Limiter::new(Ask { limit: Some(1), now: None }, marks, &tail(&off), false, 100);
    for t in [72u32, 105, 33] {
        assert_eq!(l.forced(false), None, "thinking off: the block is closed in the prompt, nothing to cut");
        l.saw(t, &m.tok.token_bytes(t));
    }
    assert_eq!(l.forced(false), None);
}

/// A real file (the published Q4_K_M or Q6_K, or a cut made with `tools/cut-model.js`): it loads, the prompt read in one batch equals the
/// prompt read token by token (logits and KV bytes) and the best tokens are printed. The text a cut model writes means nothing.
/// BURITI_TEST_K2=<file.gguf> <test exe> a76_k2_real_file --ignored --nocapture
#[test]
#[ignore]
fn a76_k2_real_file_loads_and_both_paths_agree() {
    let path = std::env::var("BURITI_TEST_K2").expect("set BURITI_TEST_K2 to the GGUF");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    println!("GROUPS {:?} OUT {}", m.layers.iter().map(|l| l.norm_groups).collect::<Vec<_>>(), m.out_groups());
    println!("LAYERS {} EMBD {} HEADS {}/{} HD {} ROT {} VOCAB {}", m.cfg.n_layer, m.cfg.n_embd, m.cfg.n_head, m.cfg.n_kv, m.cfg.head_dim, m.cfg.n_rot, m.cfg.n_vocab);
    println!("GENERIC {} BOS {:?} EOS {:?}", m.tok.is_generic_chat(), m.tok.bos(), m.tok.eos);
    let chat = m.tok.chat_prompt(&[msg("user", "Write one sentence about the year 2026 and the number 12345.")]);
    println!("CHAT {chat:?}");
    println!("TEXT {}", m.tok.render_all(&chat));
    // an earlier answer as the program keeps it since 0.9.14 (the plain think tags); the prompt must show it between the marks of the model
    let hist = m.tok.chat_prompt(&[msg("system", "Be brief."), msg("user", "a"), msg("assistant", "<think>\nwhy\n</think>\n\nb"), msg("user", "c")]);
    println!("HIST {hist:?}");
    println!("HIST TEXT {}", m.tok.render_all(&hist));
    println!("THINK MARKS open {:?} close {:?} switch {} effort {}", m.tok.token_named("<think>"), m.tok.token_named("</think>"), m.tok.thinking_switch(), m.tok.reads_effort());
    for effort in ["medium", "low"] {
        let p = m.tok.chat_prompt_full(&[msg("user", "Hi")], None, true, false, Some(effort));
        println!("EFFORT {effort} {:?} {:?}", &p[p.len().saturating_sub(6)..], m.tok.render_all(&p[p.len().saturating_sub(6)..]));
    }
    println!("PLAIN {:?}", m.tok.encode_plain("Hello 12345 \u{645}\u{6CC}\u{200C}\u{62E}\u{648}\u{627}\u{647}\u{645} e\u{301}a"));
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
}
