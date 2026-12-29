//! Hunyuan dense (Hy-MT3 1.8B, a70): a synthetic mini-model held in memory (F32 weights) against an f64 reference written from the rules of llama.cpp
//! b13683 (src/models/hunyuan-dense.cpp and hunyuan-vl.cpp), the prompt of the Jinja of the published GGUF, and the pre-tokenizer.
//! NOT covered here: a real file, the real vocabulary and any number of llama.cpp (the ignored test at the end runs the real file).
//! Planted bugs: see hunyuan.rs.

use std::collections::HashMap;

use super::Model;
use crate::engine::ChatMsg;
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::f16_to_f32;

const TEMPLATE: &str = include_str!("../../tools/fixtures/templates/hy-mt3.jinja");
const LAYERS: usize = 2;
const EMBD: usize = 32;
const FF: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 16; // the Q width (64) is twice the hidden size here, so a wrong head_dim cannot hide
const EPS: f64 = 1e-5;
const THETA: f64 = 11_158_840.0;

/// The control tokens of the template, after the 256 byte tokens; then the token "12" of the only merge, then a user-defined mark.
const SPECIALS: [&str; 6] = ["<\u{ff5c}hy_begin\u{2581}of\u{2581}sentence\u{ff5c}>", "<\u{ff5c}hy_User\u{ff5c}>", "<\u{ff5c}hy_Assistant\u{ff5c}>", "<\u{ff5c}hy_place\u{2581}holder\u{2581}no\u{2581}2\u{ff5c}>", "<\u{ff5c}hy_place\u{2581}holder\u{2581}no\u{2581}3\u{ff5c}>", "<\u{ff5c}hy_place\u{2581}holder\u{2581}no\u{2581}8\u{ff5c}>"];
const BOS: u32 = 256;
const USER: u32 = 257;
const ASSISTANT: u32 = 258;
const EOS: u32 = 259;
const SYS_END: u32 = 260;
const TWELVE: u32 = 262;
const VOCAB: usize = 264;
const PROMPT: [u32; 8] = [BOS, USER, 72, 101, 108, 108, 111, ASSISTANT];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}

fn vocab() -> (Vec<String>, Vec<Value>) {
    let mut tokens: Vec<String> = Vec::new();
    let mut n = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable {
            char::from_u32(b).unwrap().to_string()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap().to_string()
        });
    }
    let mut types: Vec<Value> = (0..256).map(|_| Value::U(1)).collect();
    for t in SPECIALS {
        tokens.push(t.into());
        types.push(Value::U(3));
    }
    tokens.push("12".into());
    types.push(Value::U(1));
    tokens.push("<think>".into());
    types.push(Value::U(4));
    assert_eq!(tokens.len(), VOCAB);
    (tokens, types)
}

/// The weights by tensor name: (values, columns).
type Weights = HashMap<String, (Vec<f32>, usize)>;

fn weights() -> Weights {
    let mut rng = Rng(0x4879);
    let mut w: Weights = HashMap::new();
    let mut mat = |name: String, cols: usize, rows: usize, scale: f32| {
        w.insert(name, ((0..cols * rows).map(|_| rng.next() * scale).collect(), cols));
    };
    mat("token_embd.weight".into(), EMBD, VOCAB, 1.0);
    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}.weight");
        mat(p("attn_q"), EMBD, HEADS * HD, 0.6);
        mat(p("attn_k"), EMBD, KV_HEADS * HD, 0.6);
        mat(p("attn_v"), EMBD, KV_HEADS * HD, 0.6);
        mat(p("attn_output"), HEADS * HD, EMBD, 0.4);
        mat(p("ffn_gate"), EMBD, FF, 0.6);
        mat(p("ffn_up"), EMBD, FF, 0.6);
        mat(p("ffn_down"), FF, EMBD, 0.3);
    }
    let norms = (0..LAYERS).flat_map(|i| ["attn_norm", "ffn_norm"].map(|s| format!("blk.{i}.{s}.weight"))).chain(["output_norm.weight".to_string()]);
    for name in norms {
        w.insert(name, ((0..EMBD).map(|c| 0.4 + (c % 5) as f32 * 0.3).collect(), EMBD));
    }
    // very different on the two sides of a rotated pair (c and c + HD / 2), so that the order of norm and rotation is visible
    for name in (0..LAYERS).flat_map(|i| ["attn_q_norm", "attn_k_norm"].map(|s| format!("blk.{i}.{s}.weight"))) {
        w.insert(name, ((0..HD).map(|c| if c < HD / 2 { 0.3 + c as f32 * 0.05 } else { 2.0 - c as f32 * 0.04 }).collect(), HD));
    }
    w
}

fn gguf(w: &Weights, theta: f64, alpha: Option<f64>) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let s = |x: &str| Value::S(x.into());
    b.set("general.architecture", s("hunyuan-dense"));
    for (k, v) in [
        ("block_count", LAYERS),
        ("context_length", 4096),
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
    ] {
        b.set(&format!("hunyuan-dense.{k}"), Value::U(v as u64));
    }
    b.set("hunyuan-dense.rope.freq_base", Value::F(theta));
    b.set("hunyuan-dense.rope.scaling.type", s("none"));
    b.set("hunyuan-dense.rope.scaling.factor", Value::F(1.0));
    if let Some(a) = alpha {
        b.set("hunyuan-dense.rope.scaling.alpha", Value::F(a));
    }
    b.set("hunyuan-dense.attention.layer_norm_rms_epsilon", Value::F(EPS));
    let (tokens, types) = vocab();
    b.set("tokenizer.ggml.model", s("gpt2"));
    b.set("tokenizer.ggml.pre", s("hunyuan-dense"));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(vec![s("1 2")]));
    b.set("tokenizer.ggml.bos_token_id", Value::U(u64::from(BOS)));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(EOS)));
    b.set("tokenizer.ggml.add_bos_token", Value::B(false));
    b.set("tokenizer.chat_template", s(TEMPLATE));
    let mut names: Vec<&String> = w.keys().collect();
    names.sort();
    for name in names {
        let (v, cols) = &w[name];
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let rows = v.len() / cols;
        let dims: Vec<usize> = if rows == 1 { vec![*cols] } else { vec![*cols, rows] };
        b.add_tensor(name, &dims, Dtype::F32, &bytes).expect("tensor");
    }
    b.finish()
}

fn model() -> Model {
    Model::from_gguf(gguf(&weights(), THETA, None), false).expect("synthetic hunyuan-dense model")
}

// ---------------------------------------------------------------- f64 reference

fn mul(w: &Weights, name: &str, x: &[f64]) -> Vec<f64> {
    let (m, cols) = &w[name];
    assert_eq!(*cols, x.len(), "{name}");
    m.chunks(*cols).map(|row| row.iter().zip(x).map(|(a, b)| *a as f64 * b).sum()).collect()
}

fn rms(w: &Weights, name: &str, x: &[f64]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(&w[name].0).map(|(a, g)| a / (ms + EPS).sqrt() * *g as f64).collect()
}

fn f16_round(v: f64) -> f64 {
    f16_to_f32(f32_to_f16(v as f32)) as f64
}

/// NeoX pairs: component i turns with component i + HD / 2.
fn rotate(v: &mut [f64], pos: usize, theta: f64) {
    for h in v.chunks_mut(HD) {
        for i in 0..HD / 2 {
            let (sn, cs) = (pos as f64 * theta.powf(-(2.0 * i as f64) / HD as f64)).sin_cos();
            let (a, b) = (h[i], h[i + HD / 2]);
            h[i] = a * cs - b * sn;
            h[i + HD / 2] = a * sn + b * cs;
        }
    }
}

fn norm_heads(w: &Weights, name: &str, v: &[f64]) -> Vec<f64> {
    v.chunks(HD).flat_map(|h| rms(w, name, h)).collect()
}

/// Logits of the last token. norm_last: the order of llama.cpp (rotation, then norm); false = the Qwen3 order.
fn reference(w: &Weights, tokens: &[u32], theta: f64, norm_last: bool) -> Vec<f64> {
    let group = HEADS / KV_HEADS;
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); LAYERS];
    let mut vs = ks.clone();
    let mut x = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        x = w["token_embd.weight"].0[t as usize * EMBD..(t as usize + 1) * EMBD].iter().map(|&v| v as f64).collect::<Vec<f64>>();
        for li in 0..LAYERS {
            let p = |s: &str| format!("blk.{li}.{s}.weight");
            let xn = rms(w, &p("attn_norm"), &x);
            let (mut q, mut k, v) = (mul(w, &p("attn_q"), &xn), mul(w, &p("attn_k"), &xn), mul(w, &p("attn_v"), &xn));
            for (vec, name) in [(&mut q, p("attn_q_norm")), (&mut k, p("attn_k_norm"))] {
                if !norm_last {
                    *vec = norm_heads(w, &name, vec);
                }
                rotate(vec, pos, theta);
                if norm_last {
                    *vec = norm_heads(w, &name, vec);
                }
            }
            ks[li].push(k.iter().map(|&a| f16_round(a)).collect());
            vs[li].push(v.iter().map(|&a| f16_round(a)).collect());
            let mut att = vec![0f64; HEADS * HD];
            for h in 0..HEADS {
                let g = h / group;
                let sc: Vec<f64> = (0..=pos).map(|t| (0..HD).map(|d| q[h * HD + d] * ks[li][t][g * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..HD {
                    att[h * HD + d] = (0..=pos).map(|t| e[t] / z * vs[li][t][g * HD + d]).sum();
                }
            }
            x.iter_mut().zip(mul(w, &p("attn_output"), &att)).for_each(|(a, b)| *a += b);
            let xn = rms(w, &p("ffn_norm"), &x);
            let act: Vec<f64> = mul(w, &p("ffn_gate"), &xn).iter().zip(mul(w, &p("ffn_up"), &xn)).map(|(&g, u)| g / (1.0 + (-g).exp()) * u).collect();
            x.iter_mut().zip(mul(w, &p("ffn_down"), &act)).for_each(|(a, b)| *a += b);
        }
    }
    let xn = rms(w, "output_norm.weight", &x);
    mul(w, "token_embd.weight", &xn) // tied: the file has no output.weight
}

fn sequential(m: &Model, tokens: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(64);
    for (i, &t) in tokens.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == tokens.len());
    }
    s.logits.clone()
}

fn batched(m: &Model, tokens: &[u32]) -> Vec<f32> {
    let mut s = m.new_session(64);
    m.forward_batch(&mut s, tokens, 0, true);
    s.logits.clone()
}

fn worst(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len(), "logits length");
    got.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn tolerance(want: &[f64]) -> f64 {
    3e-3 * want.iter().fold(1f64, |s, v| s.max(v.abs()))
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

#[test]
fn a70_hy_the_engine_matches_the_f64_reference() {
    let (w, m) = (weights(), model());
    let want = reference(&w, &PROMPT, THETA, true);
    let tol = tolerance(&want);
    let (a, b) = (worst(&sequential(&m, &PROMPT), &want), worst(&batched(&m, &PROMPT), &want));
    assert!(a < tol, "token by token is far from the reference: {a} (tolerance {tol})");
    assert!(b < tol, "the batch path is far from the reference: {b} (tolerance {tol})");
    assert!(!m.cfg.rope_norm, "llama.cpp: LLAMA_ROPE_TYPE_NEOX for hunyuan-dense");
    assert!(m.gpu_view().is_err(), "the GPU path norms before the rotation: CPU only");
}

/// The comparison above proves nothing unless the reference reacts to the order.
#[test]
fn a70_hy_the_order_of_norm_and_rotation_is_visible_in_the_reference() {
    let w = weights();
    let right = reference(&w, &PROMPT, THETA, true);
    let other = reference(&w, &PROMPT, THETA, false);
    let d = right.iter().zip(&other).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
    assert!(d > 3.0 * tolerance(&right), "the two orders give almost the same logits ({d})");
}

#[test]
fn a70_hy_batch_equals_sequential_bit_for_bit() {
    let m = model();
    let (mut a, mut b) = (m.new_session(64), m.new_session(64));
    for (i, &t) in PROMPT.iter().enumerate() {
        m.forward(&mut a, t, i, i + 1 == PROMPT.len());
    }
    m.forward_batch(&mut b, &PROMPT, 0, true);
    assert_eq!(a.k, b.k);
    assert_eq!(a.v, b.v);
    assert_eq!(bits(&a.logits), bits(&b.logits));
}

#[test]
fn a70_hy_several_conversations_equal_one_at_a_time() {
    let m = model();
    let (p1, p2) = (&PROMPT[..], &PROMPT[..5]);
    let next = [73u32, 105];
    let mut alone = Vec::new();
    for (p, t) in [(p1, next[0]), (p2, next[1])] {
        let mut s = m.new_session(64);
        m.forward_batch(&mut s, p, 0, true);
        m.forward(&mut s, t, p.len(), true);
        alone.push((bits(&s.logits), s.k.clone()));
    }
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    m.forward_batch(&mut s1, p1, 0, true);
    m.forward_batch(&mut s2, p2, 0, true);
    m.forward_multi(&mut [&mut s1, &mut s2], &next, &[p1.len(), p2.len()]);
    assert_eq!((bits(&s1.logits), s1.k.clone()), alone[0]);
    assert_eq!((bits(&s2.logits), s2.k.clone()), alone[1]);
}

/// A file that keeps the alpha beside the plain base gives the model of a file whose base already holds it.
#[test]
fn a70_hy_the_alpha_of_the_file_scales_the_base() {
    let w = weights();
    let m = Model::from_gguf(gguf(&w, 10_000.0, Some(50.0)), false).expect("model");
    let want = reference(&w, &PROMPT, 10_000.0 * 50f64.powf(HD as f64 / (HD as f64 - 2.0)), true);
    let d = worst(&sequential(&m, &PROMPT), &want);
    assert!(d < tolerance(&want), "far from the reference: {d}");
    // the published file: base 11158840 = 10000 * 1000^(128 / 126), the numbers of its config.json
    let base = super::hunyuan::theta(10_000.0, Some(1000.0), 128);
    assert!((base - 11_158_840.0).abs() < 20.0, "{base}");
}

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

#[test]
fn a70_hy_the_prompt_is_the_one_of_the_file_template() {
    let m = model();
    assert!(m.tok.is_generic_chat(), "rendered from the Jinja of the file");
    let b = |s: &str| s.bytes().map(u32::from).collect::<Vec<u32>>();
    // ids 0..=255 are the bytes themselves in this vocabulary
    let want: Vec<u32> = [vec![BOS, USER], b("Hi"), vec![ASSISTANT]].concat();
    assert_eq!(m.tok.chat_prompt(&[msg("user", "Hi")]), want, "one BOS, written by the template");
    let want: Vec<u32> = [vec![BOS], b("S"), vec![SYS_END, USER], b("a"), vec![ASSISTANT], b("b"), vec![EOS, USER], b("c"), vec![ASSISTANT]].concat();
    assert_eq!(m.tok.chat_prompt(&[msg("system", "S"), msg("user", "a"), msg("assistant", "b"), msg("user", "c")]), want);
    // a typed control text stays text
    let typed = m.tok.chat_prompt(&[msg("user", SPECIALS[3])]);
    assert!(!typed.contains(&EOS), "a user cannot write the end of an answer");
    assert!(m.tok.bos().is_none(), "add_bos_token is false in the file");
    assert!(!matches!(m.tok.tool_support(), crate::tools::ToolSupport::Yes(_)), "the template has no tools");
}

/// llama.cpp's three expressions: groups of up to three digits first, then runs of Chinese, then the words. The splitter itself is tested in
/// dsv41/prompt_tests.rs; this proves that the pre-tokenizer of the file selects it.
#[test]
fn a70_hy_digits_go_in_groups_of_three() {
    let m = model();
    assert_eq!(m.tok.encode_plain("12"), vec![TWELVE], "one piece, so the merge applies");
    assert_eq!(m.tok.encode_plain("012"), vec![48, TWELVE]);
    assert_eq!(m.tok.encode_plain("00012"), vec![48, 48, 48, TWELVE], "000 and 12");
    assert_eq!(m.tok.encode_plain("0012"), vec![48, 48, 49, 50], "001 and 2: the merge cannot cross a piece");
}

/// The real file: loads, translates three sentences greedily and must answer with a translation, not with an echo.
/// BURITI_TEST_HYMT=<Hy-MT3-1.8B-Q4_K_M.gguf> <test exe> a70_hy_real_file --ignored --nocapture
#[test]
#[ignore]
fn a70_hy_real_file_translates() {
    let path = std::env::var("BURITI_TEST_HYMT").expect("set BURITI_TEST_HYMT to the GGUF of Hy-MT3 1.8B");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    for (target, text, needles) in [
        ("pt-BR", "The library is closed on Sundays.", &["biblioteca", "domingo"][..]),
        ("es", "The train leaves at 12:45 from platform 3.", &["tren", "12:45"][..]),
        ("en", "O gato dorme em cima da mesa.", &["cat", "table"][..]),
    ] {
        let prompt = crate::translate_hymt::prompt("auto", target, text).expect("prompt");
        let ids = m.tok.chat_prompt(&[msg("user", &prompt)]);
        let mut s = m.new_session(512);
        m.forward_batch(&mut s, &ids, 0, true);
        let (mut out, mut ended) = (Vec::new(), false);
        for i in 0..80 {
            let best = s.logits.iter().enumerate().max_by(|a, b| a.1.total_cmp(b.1)).map(|(i, _)| i as u32).unwrap();
            if m.tok.eos.contains(&best) {
                ended = true;
                break;
            }
            out.push(best);
            m.forward(&mut s, best, ids.len() + i, true);
        }
        let answer = m.tok.render_all(&out);
        println!("HYMT {target}: {text} -> {answer}");
        assert!(ended, "the answer did not end: {answer}");
        let low = answer.to_lowercase();
        assert!(needles.iter().all(|n| low.contains(n)), "{target}: {answer}");
    }
}
