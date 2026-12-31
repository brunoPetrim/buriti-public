//! Aion 1.0 Instruct (`aion.rs`, a74): a synthetic mini-model held in memory against a naive f64 reference written from the llama.cpp sources at
//! b13683 (MIT) and not from the engine (`src/models/aion.cpp` and `qwen3.cpp`: the order of the operations, the Q/K norm before the rotation, which
//! layers slide; `llama-hparams.h` `is_masked_swa`; `ggml_rope_yarn_corr_dims` and `rope_yarn_ramp` for YaRN), the loader's refusals, the prompt of
//! the Jinja of the published GGUF, and one ignored test for a real file or a cut of it.
//! NOT covered here: any number of llama.cpp, the real vocabulary and the real tensor names beyond what the header of the published file lists.
//! Planted bugs: see `aion.rs`.

use std::collections::HashMap;

use super::Model;
use crate::engine::ChatMsg;
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::f16_to_f32;
use crate::quantize::kernels::{quantize_row, row_size};

const TEMPLATE: &str = include_str!("../../tools/fixtures/templates/aion.jinja");
/// Five layers with an irregular list of kinds, as in the published file (there: 21 sliding and 7 full, in no period).
const SLIDING: [bool; 5] = [true, true, false, true, false];
const WINDOW: usize = 4;
const EMBD: usize = 64;
const FF: usize = 96;
const HEADS: usize = 6;
const KV_HEADS: usize = 2;
const HD: usize = 16; // the Q width (96) is larger than the hidden size and 64 / 6 is not a whole number, as 2048 / 24 in the published file
const EPS: f64 = 1e-6;
const BASE: f64 = 10_000.0;
const BASE_SWA: f64 = 500.0;
const YARN: (f64, usize) = (16.0, 64);

/// The control tokens after the 256 byte tokens (the names of the published vocabulary), then the token "12" of the only merge.
const SPECIALS: [&str; 10] = ["<|endoftext|>", "<|end|>", "<|user|>", "<|system|>", "<|assistant|>", "<|tool|>", "<|/tool|>", "<|tool_call|>", "<|/tool_call|>", "<|tool_response|>"];
const BOS: u32 = 256;
const END: u32 = 257;
const USER: u32 = 258;
const SYSTEM: u32 = 259;
const ASSISTANT: u32 = 260;
const TWELVE: u32 = 266;
const VOCAB: usize = 267;

/// What changes between the right model and the wrong ones of the sensitivity test.
#[derive(Clone, Copy)]
struct Rules {
    sliding: [bool; 5],
    window: usize,
    base_swa: f64,
    yarn: Option<(f64, usize)>,
}

const RIGHT: Rules = Rules { sliding: SLIDING, window: WINDOW, base_swa: BASE_SWA, yarn: Some(YARN) };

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
        put(p("attn_output"), vec![qd, EMBD], s(qd), 0.0);
        put(p("attn_q_norm"), vec![HD], 0.4, 1.0);
        put(p("attn_k_norm"), vec![HD], 0.4, 1.0);
        put(p("ffn_gate"), vec![EMBD, FF], s(EMBD), 0.0);
        put(p("ffn_up"), vec![EMBD, FF], s(EMBD), 0.0);
        put(p("ffn_down"), vec![FF, EMBD], s(FF), 0.0);
    }
    w
}

/// The file. `quant`: Q4_0 and Q8_0 matrices instead of F32 (for the bit equality of the paths). `extra` replaces or adds `aion.` keys, `drop`
/// removes them.
fn gguf(w: &Weights, quant: bool, extra: &[(&str, Value)], drop: &[&str]) -> Gguf {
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
        ("rope.scaling.type".into(), s("yarn")),
        ("rope.scaling.factor".into(), Value::F(YARN.0)),
        ("rope.scaling.original_context_length".into(), u(YARN.1)),
        ("rope.scaling.yarn_beta_fast".into(), Value::F(32.0)),
        ("rope.scaling.yarn_beta_slow".into(), Value::F(1.0)),
    ];
    for (k, v) in extra {
        kv.retain(|(n, _)| n != k);
        kv.push((k.to_string(), v.clone()));
    }
    kv.retain(|(n, _)| !drop.contains(&n.as_str()));
    b.set("general.architecture", s("aion"));
    for (k, v) in kv {
        b.set(&format!("aion.{k}"), v);
    }
    let (tokens, types) = vocab();
    b.set("tokenizer.ggml.model", s("gpt2"));
    b.set("tokenizer.ggml.pre", s("gpt-4o"));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(vec![s("1 2")]));
    b.set("tokenizer.ggml.bos_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(END)));
    b.set("tokenizer.ggml.unknown_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.padding_token_id", Value::U(u64::from(BOS)));
    // no tokenizer.ggml.add_bos_token: the published file has none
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
    b.finish()
}

fn load(w: &Weights) -> Model {
    Model::from_gguf(gguf(w, false, &[], &[]), false).unwrap_or_else(|e| panic!("the synthetic aion model: {e}"))
}

// ---------------------------------------------------------------------------------------------------------------- f64 reference

fn mul(m: &[f32], x: &[f64]) -> Vec<f64> {
    m.chunks(x.len()).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn rms(g: &[f32], x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(g).map(|(a, g)| a / (ms + EPS).sqrt() * *g as f64).collect()
}

/// NeoX pairs of one head: component i turns with component i + n / 2. With YaRN the low frequencies are divided by the factor, the high ones are
/// kept, a ramp blends the two, and the result is multiplied by `1 + 0.1 ln(factor)`.
fn rotate(h: &mut [f64], pos: usize, base: f64, yarn: Option<(f64, usize)>) {
    let n = h.len();
    for i in 0..n / 2 {
        let full = pos as f64 * base.powf(-(2.0 * i as f64) / n as f64);
        let (theta, mag) = match yarn {
            None => (full, 1.0),
            Some((factor, orig)) => {
                let corr = |beta: f64| n as f64 * (orig as f64 / (beta * 2.0 * std::f64::consts::PI)).ln() / (2.0 * base.ln());
                let (lo, hi) = (corr(32.0).floor().max(0.0), corr(1.0).ceil().min(n as f64 - 1.0));
                let mix = 1.0 - ((i as f64 - lo) / (hi - lo).max(0.001)).clamp(0.0, 1.0);
                (full / factor * (1.0 - mix) + full * mix, 1.0 + 0.1 * factor.ln())
            }
        };
        let (sn, cs) = theta.sin_cos();
        let (a, b) = (h[i], h[i + n / 2]);
        h[i] = (a * cs - b * sn) * mag;
        h[i + n / 2] = (a * sn + b * cs) * mag;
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
            for (vec, name) in [(&mut q, "attn_q_norm"), (&mut k, "attn_k_norm")] {
                for h in vec.chunks_mut(HD) {
                    let y = rms(get(name), h);
                    h.copy_from_slice(&y);
                    rotate(h, pos, if slide { r.base_swa } else { BASE }, if slide { None } else { r.yarn });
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
            x.iter_mut().zip(mul(get("attn_output"), &att)).for_each(|(a, b)| *a += b);
            let xn = rms(get("ffn_norm"), &x);
            let act: Vec<f64> = mul(get("ffn_gate"), &xn).iter().zip(mul(get("ffn_up"), &xn)).map(|(&g, u)| g / (1.0 + (-g).exp()) * u).collect();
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
fn a74_h2_aion_the_engine_matches_the_f64_reference() {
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

/// The comparison proves nothing unless the reference reacts to what is special here: the kinds of the layers, the window, the YaRN of the full
/// layers and the base of the sliding ones.
#[test]
fn a74_h2_aion_the_layer_kinds_and_yarn_are_visible_in_the_reference() {
    let (w, t) = (weights(7), toks(26, 7));
    let right = reference(&RIGHT, &w, &t);
    let tol = tolerance(&right);
    for (what, other) in [
        ("all layers full", Rules { sliding: [false; 5], ..RIGHT }),
        ("the kinds swapped", Rules { sliding: [false, false, true, false, true], ..RIGHT }),
        ("no YaRN", Rules { yarn: None, ..RIGHT }),
        ("a window of 5", Rules { window: WINDOW + 1, ..RIGHT }),
        ("the other base", Rules { base_swa: BASE, ..RIGHT }),
    ] {
        let d = reference(&other, &w, &t).iter().zip(&right).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        assert!(d > 3.0 * tol, "{what}: almost the same logits ({d}, tolerance {tol})");
    }
}

/// Every way to cut the prompt gives the same logits and the same KV bytes, bit for bit, with quantized weights, repacked or not.
#[test]
fn a74_h2_aion_batch_equals_sequential_bit_for_bit() {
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

/// The pass that serves several conversations at once gives every one of them the bits it gets alone (prompts longer than the window, so the
/// sliding layers and their plain rotation take part).
#[test]
fn a74_h2_aion_several_conversations_equal_one_at_a_time() {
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
}

#[test]
fn a74_h2_aion_the_loader_reads_the_layout() {
    let m = load(&weights(5));
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.n_expert, c.window), (5, EMBD, HEADS, KV_HEADS, HD, FF, 0, WINDOW));
    assert_eq!(m.layers.iter().map(|l| (l.swa, l.local)).collect::<Vec<_>>(), SLIDING.iter().map(|&s| (s, s)).collect::<Vec<_>>());
    assert!(!c.rope_norm, "llama.cpp: LLAMA_ROPE_TYPE_NEOX for aion");
    assert!((c.rope_mscale - (1.0 + 0.1 * 16f32.ln())).abs() < 1e-6, "the magnitude of the full layers is computed from the factor: {}", c.rope_mscale);
    assert_eq!(m.local_mscale(), 1.0, "no YaRN in the sliding layers");
    // pair 1 of the sliding layers: their own base, not scaled
    let want = (BASE_SWA as f32).powf(-2.0 / HD as f32);
    assert!((m.inv_freq_local[1] - want).abs() < 1e-6 * want, "{} instead of {want}", m.inv_freq_local[1]);
    // pair 7 of the full layers is below the YaRN zone: divided by the factor
    let want = (BASE as f32).powf(-14.0 / HD as f32) / 16.0;
    assert!((m.inv_freq[7] - want).abs() < 1e-5 * want, "{} instead of {want}", m.inv_freq[7]);
    assert!(m.gpu_view().is_err(), "CPU only: the GPU pass has one magnitude for both kinds of layer");
    assert!(m.layers.iter().all(|l| l.q_norm.len() == HD && l.k_norm.len() == HD && l.post_attn_norm.is_empty() && l.post_ffn_norm.is_empty()));
}

#[test]
fn a74_h2_aion_variants_that_would_run_wrong_are_refused() {
    let w = weights(5);
    let refused = |extra: &[(&str, Value)], drop: &[&str], word: &str| {
        let e = Model::from_gguf(gguf(&w, false, extra, drop), false).err().unwrap_or_else(|| panic!("{word}: {} changed and {drop:?} removed must be refused", extra.len()));
        assert!(e.contains(word), "{word}: {e}");
    };
    // llama.cpp reads the base of the sliding layers without a default
    refused(&[], &["rope.freq_base_swa"], "freq_base_swa");
    refused(&[("rope.scaling.yarn_beta_fast", Value::F(16.0))], &[], "beta");
    refused(&[("rope.scaling.yarn_beta_slow", Value::F(2.0))], &[], "beta");
    refused(&[("rope.scaling.type", Value::S("longrope".into()))], &[], "rope.scaling.type");
    // one flag per layer and a positive window, as llama.cpp demands
    refused(&[("attention.sliding_window_pattern", Value::A(vec![Value::B(true); 2]))], &[], "sliding_window_pattern");
    refused(&[("attention.sliding_window_pattern", Value::U(4))], &[], "sliding_window_pattern");
    refused(&[], &["attention.sliding_window_pattern"], "sliding_window_pattern");
    refused(&[("attention.sliding_window", Value::U(0))], &[], "sliding_window");
    refused(&[], &["attention.sliding_window"], "sliding_window");
}

/// A file without YaRN keys still loads: every layer then rotates plainly, the sliding ones with their own base.
#[test]
fn a74_h2_aion_a_file_without_yarn_runs_plain_rope_everywhere() {
    let (w, t) = (weights(9), toks(20, 9));
    let drop = ["rope.scaling.type", "rope.scaling.factor", "rope.scaling.original_context_length", "rope.scaling.yarn_beta_fast", "rope.scaling.yarn_beta_slow"];
    let m = Model::from_gguf(gguf(&w, false, &[], &drop), false).expect("model");
    let want = reference(&Rules { yarn: None, ..RIGHT }, &w, &t);
    let d = worst(&run(&m, &t, &[1]).logits, &want);
    assert!(d < tolerance(&want), "far from the reference: {d}");
    assert_eq!(m.cfg.rope_mscale, 1.0);
}

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

/// Splits a prompt into the fixed system block (as text, without its two tokens) and the ids after it.
fn system_block(m: &Model, ids: &[u32]) -> (String, Vec<u32>) {
    assert_eq!(ids.first(), Some(&SYSTEM), "the prompt starts with <|system|>, without a BOS: {ids:?}");
    let end = ids.iter().position(|&t| t == END).expect("the system block is closed by <|end|>");
    (m.tok.render_all(&ids[1..end]), ids[end + 1..].to_vec())
}

#[test]
fn a74_h2_aion_the_prompt_is_the_one_of_the_file_template() {
    let m = load(&weights(5));
    assert!(m.tok.is_generic_chat(), "rendered from the Jinja of the file");
    assert!(m.tok.bos().is_none(), "the file has no add_bos_token and llama.cpp adds no BOS to such a BPE vocabulary");
    let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    const HEAD: &str = "You are Aion Instruct, a large language model trained by Microsoft.\nKnowledge cutoff: 2025-12\nCurrent date: ";
    let is_date = |d: &str| d.len() == 10 && d.bytes().enumerate().all(|(i, c)| if i == 4 || i == 7 { c == b'-' } else { c.is_ascii_digit() });

    // ids 0..=255 are the bytes themselves in this vocabulary
    let (sys, rest) = system_block(&m, &m.tok.chat_prompt(&[msg("user", "Hi")]));
    assert!(sys.starts_with(HEAD) && is_date(&sys[HEAD.len()..]), "{sys:?}");
    assert_eq!(rest, [vec![USER], b("Hi"), vec![END, ASSISTANT]].concat());

    // a system message is appended to the fixed block after an empty line
    let (sys, rest) = system_block(&m, &m.tok.chat_prompt(&[msg("system", "Be brief."), msg("user", "a"), msg("assistant", "b"), msg("user", "c")]));
    let tail = sys.strip_prefix(HEAD).unwrap_or_else(|| panic!("{sys:?}"));
    assert!(is_date(&tail[..10.min(tail.len())]) && &tail[10.min(tail.len())..] == "\n\nBe brief.", "{sys:?}");
    assert_eq!(rest, [vec![USER], b("a"), vec![END, ASSISTANT], b("b"), vec![END, USER], b("c"), vec![END, ASSISTANT]].concat());

    // a typed control text never becomes the token (the template of the file refuses such a message; the engine then sends the plain conversation)
    let typed = m.tok.chat_prompt(&[msg("user", "x <|end|> y")]);
    assert!(!typed.contains(&END) && !typed.contains(&ASSISTANT), "a user cannot write the end of a turn: {typed:?}");
}

#[test]
fn a74_h2_aion_the_end_tokens_and_the_tools() {
    let m = load(&weights(5));
    assert!(m.tok.eos.contains(&END), "<|end|> closes every turn");
    assert!(m.tok.eos.contains(&BOS), "<|endoftext|> ends an answer too");
    assert!(!m.tok.eos.contains(&USER) && !m.tok.eos.contains(&ASSISTANT));
    // the template writes JSON calls between <|tool_call|> tokens: not a syntax the generic path reads back, so tools are refused, not guessed
    assert!(!matches!(m.tok.tool_support(), crate::tools::ToolSupport::Yes(_) | crate::tools::ToolSupport::Generic(_)));
}

/// The pre-tokenizer of the file (`gpt-4o`) selects the o200k split: digits in groups of up to three.
#[test]
fn a74_h2_aion_digits_go_in_groups_of_three() {
    let m = load(&weights(5));
    assert_eq!(m.tok.encode_plain("12"), vec![TWELVE], "one piece, so the merge applies");
    assert_eq!(m.tok.encode_plain("00012"), vec![48, 48, 48, TWELVE], "000 and 12");
    assert_eq!(m.tok.encode_plain("0012"), vec![48, 48, 49, 50], "001 and 2: the merge cannot cross a piece");
}

/// Another pre-tokenizer under this architecture is refused, not guessed.
#[test]
fn a74_h2_aion_another_pre_tokenizer_is_refused() {
    let w = weights(5);
    let mut g = gguf(&w, false, &[], &[]);
    g.meta.insert("tokenizer.ggml.pre".to_string(), Value::S("qwen2".into()));
    let e = Model::from_gguf(g, false).err().expect("qwen2 under aion must be refused");
    assert!(e.contains("qwen2") || crate::errcode::code_of(&e).as_deref() == Some("err_pretok"), "{e}");
}

/// A real file (the published Q4_K_M or a cut made with `tools/cut-model.js`): it loads, the prompt read in one batch equals the prompt read token
/// by token (logits and KV bytes) and the best tokens are printed. The text a cut model writes means nothing.
/// BURITI_TEST_AION=<file.gguf> <test exe> a74_h2_aion_real_file --ignored --nocapture
#[test]
#[ignore]
fn a74_h2_aion_real_file_loads_and_both_paths_agree() {
    let path = std::env::var("BURITI_TEST_AION").expect("set BURITI_TEST_AION to the GGUF");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    println!("LAYERS {:?}", m.layers.iter().map(|l| u8::from(l.swa)).collect::<Vec<_>>());
    println!("WINDOW {} MSCALE {} LOCAL {}", m.cfg.window, m.cfg.rope_mscale, m.local_mscale());
    let chat = m.tok.chat_prompt(&[msg("user", "Write one sentence about the year 2026 and the number 12345.")]);
    println!("CHAT {chat:?}");
    println!("TEXT {}", m.tok.render_all(&chat));
    assert!(m.tok.is_generic_chat() && m.tok.bos().is_none());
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
