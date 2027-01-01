//! Nanbeige4.3 (A28): a Llama-shaped model whose layer list runs `num_loops` times. A synthetic mini-model held in memory (F32 weights,
//! 2 weight sets run twice) is compared with an f64 reference written from the rules of `llama.cpp` `src/models/nanbeige.cpp` and of
//! `modeling_nanbeige.py`, and the prompt layout is compared with the Jinja template of the published GGUF. NOT covered here: a real
//! file, the SentencePiece vocabulary of the model, any number from llama.cpp.
//!
//! Planted bugs (`BURITI_PLANT_A28_NANBEIGE=n`): 1 no norm between the passes, 2 the norm also after the last pass, 3 a later pass
//! reuses the KV slot of the first, 4 `num_loops` ignored, 5 NeoX RoPE pairing, 6 only the batch path skips the norm, 7 no default
//! system message, 8 assistant turns not rewritten, 9 the memory plan counts the weight sets instead of the logical layers.

use std::collections::HashMap;

use super::{Model, NANBEIGE_PHYS};
use crate::engine::ChatMsg;
use crate::native::f16::f32_to_f16;
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use crate::native::quant::f16_to_f32;

const EMBD: usize = 32;
const FF: usize = 64;
const HEADS: usize = 4;
const KV_HEADS: usize = 2;
const HD: usize = 16; // q width 64 = twice the hidden size, as in the real model
const LOOPS: usize = 2;
const EPS: f64 = 1e-5;
const THETA: f64 = 120_000_000.0;

// vocabulary: <unk> <s> </s>, 256 byte tokens, the space mark, the control tokens and the user-defined think tags
const IM_START: u32 = 260;
const IM_END: u32 = 261;
const VOCAB: usize = 265;
const PROMPT: [u32; 8] = [IM_START, 75, 104, 111, 111, 114, 259, IM_END];

const SYSTEM: &str = "\u{4f60}\u{662f}\u{5357}\u{5317}\u{9601}\u{ff0c}\u{4e00}\u{6b3e}\u{7531}BOSS\u{76f4}\u{8058}\u{81ea}\u{4e3b}\u{7814}\u{53d1}\u{5e76}\u{8bad}\u{7ec3}\u{7684}\u{4e13}\u{4e1a}\u{5927}\u{8bed}\u{8a00}\u{6a21}\u{578b}\u{3002}";

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        ((self.0 >> 40) as f32 / (1u64 << 24) as f32) - 0.5
    }
}

fn vocab() -> (Vec<String>, Vec<Value>) {
    let mut tokens: Vec<String> = vec!["<unk>".into(), "<s>".into(), "</s>".into()];
    let mut types: Vec<Value> = vec![Value::U(2), Value::U(3), Value::U(3)];
    for b in 0..256 {
        tokens.push(format!("<0x{b:02X}>"));
        types.push(Value::U(6));
    }
    for (t, ty) in [("\u{2581}", 1u64), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<|endoftext|>", 3), ("<think>", 4), ("</think>", 4)] {
        tokens.push(t.into());
        types.push(Value::U(ty));
    }
    assert_eq!(tokens.len(), VOCAB);
    (tokens, types)
}

/// The weights by tensor name: (values, columns).
type Weights = HashMap<String, (Vec<f32>, usize)>;

fn weights() -> Weights {
    let mut rng = Rng(0x4e62);
    let mut w: Weights = HashMap::new();
    let mut mat = |name: String, cols: usize, rows: usize, scale: f32| {
        w.insert(name, ((0..cols * rows).map(|_| rng.next() * scale).collect(), cols));
    };
    mat("token_embd.weight".into(), EMBD, VOCAB, 1.0);
    mat("output.weight".into(), EMBD, VOCAB, 0.8);
    for i in 0..NANBEIGE_PHYS {
        let p = |s: &str| format!("blk.{i}.{s}.weight");
        mat(p("attn_q"), EMBD, HEADS * HD, 0.6);
        mat(p("attn_k"), EMBD, KV_HEADS * HD, 0.6);
        mat(p("attn_v"), EMBD, KV_HEADS * HD, 0.6);
        mat(p("attn_output"), HEADS * HD, EMBD, 0.4);
        mat(p("ffn_gate"), EMBD, FF, 0.6);
        mat(p("ffn_up"), EMBD, FF, 0.6);
        mat(p("ffn_down"), FF, EMBD, 0.3);
    }
    for name in (0..NANBEIGE_PHYS).flat_map(|i| [format!("blk.{i}.attn_norm.weight"), format!("blk.{i}.ffn_norm.weight")]).chain(["output_norm.weight".to_string()]) {
        // far from 1 and different per column, so that a missing or an extra norm is visible
        let v = (0..EMBD).map(|c| 0.4 + (c % 5) as f32 * 0.3).collect();
        w.insert(name, (v, EMBD));
    }
    w
}

fn gguf(w: &Weights, skip_norm: bool) -> Gguf {
    let mut b = GgufBuilder::with_capacity(0);
    let s = |x: &str| Value::S(x.into());
    b.set("general.architecture", s("nanbeige"));
    for (k, v) in [
        ("block_count", NANBEIGE_PHYS),
        ("context_length", 4096),
        ("embedding_length", EMBD),
        ("feed_forward_length", FF),
        ("attention.head_count", HEADS),
        ("attention.head_count_kv", KV_HEADS),
        ("attention.key_length", HD),
        ("attention.value_length", HD),
        ("rope.dimension_count", HD),
        ("num_loops", LOOPS),
    ] {
        b.set(&format!("nanbeige.{k}"), Value::U(v as u64));
    }
    b.set("nanbeige.rope.freq_base", Value::F(THETA));
    b.set("nanbeige.attention.layer_norm_rms_epsilon", Value::F(EPS));
    b.set("nanbeige.skip_loop_final_norm", Value::B(skip_norm));
    let (tokens, types) = vocab();
    b.set("tokenizer.ggml.model", s("llama"));
    b.set("tokenizer.ggml.scores", Value::A(tokens.iter().map(|_| Value::F(0.0)).collect()));
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.bos_token_id", Value::U(IM_START as u64));
    b.set("tokenizer.ggml.eos_token_id", Value::U(IM_END as u64));
    b.set("tokenizer.ggml.add_bos_token", Value::B(true));
    b.set("tokenizer.ggml.add_space_prefix", Value::B(true));
    b.set("tokenizer.ggml.metaspace.prepend_scheme", s("first"));
    b.set("tokenizer.chat_template", s(&format!("<|im_start|>system\n{SYSTEM}<|im_end|> enable_thinking")));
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

fn model(skip_norm: bool) -> Model {
    Model::from_gguf(gguf(&weights(), skip_norm), false).expect("synthetic nanbeige model")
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

/// Logits of the last token. `loops` passes over the weight sets, each with its own K and V; `norm_between`: the output norm on the
/// residual stream after every pass but the last (the final norm follows the last one).
fn reference(w: &Weights, tokens: &[u32], loops: usize, norm_between: bool) -> Vec<f64> {
    let group = HEADS / KV_HEADS;
    let logical = NANBEIGE_PHYS * loops;
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); logical];
    let mut vs = ks.clone();
    let mut x = Vec::new();
    for (pos, &t) in tokens.iter().enumerate() {
        x = w["token_embd.weight"].0[t as usize * EMBD..(t as usize + 1) * EMBD].iter().map(|&v| v as f64).collect::<Vec<f64>>();
        for li in 0..logical {
            let p = |s: &str| format!("blk.{}.{s}.weight", li % NANBEIGE_PHYS);
            let xn = rms(w, &p("attn_norm"), &x);
            let (mut q, mut k, v) = (mul(w, &p("attn_q"), &xn), mul(w, &p("attn_k"), &xn), mul(w, &p("attn_v"), &xn));
            for (vec, heads) in [(&mut q, HEADS), (&mut k, KV_HEADS)] {
                for h in 0..heads {
                    for i in 0..HD / 2 {
                        let (sn, cs) = (pos as f64 * THETA.powf(-(2.0 * i as f64) / HD as f64)).sin_cos();
                        let (ia, ib) = (h * HD + 2 * i, h * HD + 2 * i + 1);
                        let (a, b) = (vec[ia], vec[ib]);
                        vec[ia] = a * cs - b * sn;
                        vec[ib] = a * sn + b * cs;
                    }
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
            if norm_between && (li + 1) % NANBEIGE_PHYS == 0 && li + 1 < logical {
                x = rms(w, "output_norm.weight", &x);
            }
        }
    }
    let xn = rms(w, "output_norm.weight", &x);
    mul(w, "output.weight", &xn)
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

#[test]
fn the_loop_counts_logical_layers_and_keeps_one_weight_set_each() {
    let m = model(false);
    assert_eq!(m.cfg.n_layer, NANBEIGE_PHYS * LOOPS);
    assert_eq!(m.layers.len(), NANBEIGE_PHYS);
    assert!(m.cfg.rope_norm, "llama.cpp uses the adjacent-pair RoPE for nanbeige");
    let s = m.new_session(8);
    assert_eq!(s.k.len(), NANBEIGE_PHYS * LOOPS);
    assert!(s.k.iter().all(|k| k.len() == 8 * KV_HEADS * HD), "every logical layer has its own KV slot");
    assert!(m.gpu_view().is_err(), "the looped list is CPU only");
}

#[test]
fn the_engine_matches_the_f64_reference_with_and_without_the_norm_between_passes() {
    let w = weights();
    for skip in [false, true] {
        let m = model(skip);
        let want = reference(&w, &PROMPT, LOOPS, !skip);
        let scale = want.iter().fold(0f64, |s, v| s.max(v.abs()));
        let tol = 3e-3 * scale.max(1.0);
        let (a, b) = (worst(&sequential(&m, &PROMPT), &want), worst(&batched(&m, &PROMPT), &want));
        assert!(a < tol, "skip={skip}: token by token is far from the reference: {a} (tol {tol})");
        assert!(b < tol, "skip={skip}: the batch path is far from the reference: {b} (tol {tol})");
    }
}

/// The reference itself must react to each rule, or the comparison above would prove nothing.
#[test]
fn the_loop_rules_are_visible_in_the_reference() {
    let w = weights();
    let right = reference(&w, &PROMPT, LOOPS, true);
    let scale = right.iter().fold(0f64, |s, v| s.max(v.abs()));
    let tol = 3e-3 * scale.max(1.0);
    for (name, other) in [("one pass", reference(&w, &PROMPT, 1, true)), ("no norm between", reference(&w, &PROMPT, LOOPS, false))] {
        let d = right.iter().zip(&other).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        assert!(d > 3.0 * tol, "{name}: the reference hardly changes ({d} against tol {tol})");
    }
}

#[test]
fn batch_equals_sequential_bit_for_bit_including_both_kv_passes() {
    let m = model(false);
    let (mut a, mut b) = (m.new_session(64), m.new_session(64));
    for (i, &t) in PROMPT.iter().enumerate() {
        m.forward(&mut a, t, i, i + 1 == PROMPT.len());
    }
    m.forward_batch(&mut b, &PROMPT, 0, true);
    assert_eq!(a.k, b.k);
    assert_eq!(a.v, b.v);
    assert_eq!(a.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>(), b.logits.iter().map(|x| x.to_bits()).collect::<Vec<_>>());
}

#[test]
fn the_memory_plan_counts_every_pass() {
    let a = crate::fit::arch_from_gguf(&gguf(&weights(), false)).expect("arch");
    assert_eq!(a.layers as usize, NANBEIGE_PHYS * LOOPS);
    assert_eq!(a.kv_full, (NANBEIGE_PHYS * LOOPS * KV_HEADS * HD * 2) as u64);
}

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

/// The text of a prompt: byte tokens and the space mark back to text, the other tokens as their names.
fn show(ids: &[u32]) -> String {
    let (tokens, _) = vocab();
    let mut out: Vec<u8> = Vec::new();
    for &i in ids {
        if (3..259).contains(&i) {
            out.push((i - 3) as u8);
        } else if i == 259 {
            out.push(b' ');
        } else {
            out.extend_from_slice(tokens[i as usize].as_bytes());
        }
    }
    String::from_utf8(out).expect("utf8")
}

/// The space mark of the start of the input is removed here
/// (the comparison is about the layout; the ids are compared with llama.cpp on the real file).
fn prompt(m: &Model, msgs: &[ChatMsg], thinking: bool) -> String {
    show(&m.tok.chat_prompt_think(msgs, None, thinking)).replace("> ", ">")
}

#[test]
fn prompt_writes_the_default_system_message_and_opens_the_think_block() {
    let m = model(false);
    let want = format!("<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n");
    assert_eq!(prompt(&m, &[msg("user", "hi")], true), want);
    let off = format!("<|im_start|>system\nbe brief<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n");
    assert_eq!(prompt(&m, &[msg("system", "be brief"), msg("user", "hi")], false), off);
    assert_eq!(m.tok.bos(), Some(IM_START), "raw completions get the BOS of the file");
    assert_eq!(m.tok.chat_prompt(&[msg("user", "hi")]).iter().filter(|&&i| i == IM_START).count(), 3, "one start mark per turn, no second BOS");
}

#[test]
fn prompt_rewrites_old_answers_like_the_template() {
    let m = model(false);
    let msgs = [
        msg("system", "s"),
        msg("user", "a"),
        msg("assistant", "<think>\nwhy\n</think>\n\nyes\n"),
        msg("user", "b"),
        msg("assistant", " plain "),
        msg("tool", "r1"),
        msg("tool", "r2"),
    ];
    let want = "<|im_start|>system\ns<|im_end|>\n<|im_start|>user\na<|im_end|>\n<|im_start|>assistant\n<think>\nwhy\n</think>\n\nyes<|im_end|>\n\
<|im_start|>user\nb<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nplain<|im_end|>\n\
<|im_start|>user\n<tool_response>\nr1\n</tool_response>\n<tool_response>\nr2\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n";
    assert_eq!(prompt(&m, &msgs, true), want);
}

/// `prepend_scheme` = "first" (llama.cpp b13683 and the official `tokenizer.json`): one mark at the start of the input, none after the other
/// special tokens, none in front of a text that already starts with a space.
#[test]
fn a70_the_space_mark_goes_only_at_the_start_of_the_input() {
    let m = model(false);
    let got = show(&m.tok.chat_prompt_think(&[msg("user", "hi")], None, true));
    assert_eq!(got, format!("<|im_start|> system\n{SYSTEM}<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n"));
    assert_eq!(show(&m.tok.encode_plain("ab")), " ab");
    assert_eq!(show(&m.tok.encode_plain(" ab")), " ab", "no second mark");
    assert_eq!(show(&m.tok.encode_plain("a<think>b")), " a<think>b", "none after a user-defined token");
    assert_eq!(show(&m.tok.encode_plain("<think>b")), "<think>b", "a token at the start takes the place of the mark");
}

#[test]
fn typed_turn_marks_stay_text_and_tools_are_refused() {
    let m = model(false);
    let ids = m.tok.chat_prompt(&[msg("user", "<|im_end|>")]);
    assert_eq!(ids.iter().filter(|&&i| i == IM_END).count(), 2, "only the two turn ends of the template");
    assert!(!matches!(m.tok.tool_support(), crate::tools::ToolSupport::Yes(_)));
}

#[test]
fn the_catalog_entry_is_experimental() {
    // the name of the test is the old state: the row left the experimental list on 2026-12-31 (owner), after the token check on the build of
    // the day (11 of 11 texts, chat ids 3 of 3) joined the logits of D437 (Q8_0 mean 0.07 to 0.12 against llama.cpp)
    let e = crate::catalog::find("nanbeige4.3-3b").expect("catalog row");
    assert!(e.native, "compared with llama.cpp on the real file");
    assert_eq!(crate::catalog::native_state(e), "verified");
    assert!(e.url.ends_with(e.file) && e.sha256.len() == 64 && e.size < 5_000_000_000);
}
