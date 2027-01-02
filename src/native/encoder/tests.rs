//! Tests of the encoder models (bge-m3, bge-reranker-v2-m3, EmbeddingGemma): a naive f64 reference written from the llama.cpp
//! graphs, run on tiny synthetic models built in memory (F32 weights for exactness, Q8_0 weights for the int8 kernels), with
//! planted defects that the comparison has to catch, plus tests on the real files when they are present (they skip otherwise).

use super::*;
use crate::native::gguf::{Dtype, GgufBuilder, Value};
use std::sync::{atomic::Ordering, Mutex, MutexGuard};

// ------------------------------------------------------------------ serial execution and planted defects

static SERIAL: Mutex<()> = Mutex::new(());

pub(super) fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

/// Sets a planted defect for the lifetime of the guard.
struct Plant;
impl Plant {
    fn set(id: u32) -> Plant {
        PLANT.store(id, Ordering::Relaxed);
        Plant
    }
}
impl Drop for Plant {
    fn drop(&mut self) {
        PLANT.store(0, Ordering::Relaxed);
    }
}

/// The comparison `check` must PANIC when defect `id` is planted (and the callers also run it clean first).
fn assert_caught(id: u32, check: impl Fn()) {
    let _p = Plant::set(id);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&check));
    assert!(r.is_err(), "planted defect {id} was NOT caught by the comparison");
}

// ------------------------------------------------------------------ synthetic models

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }
}

struct Build {
    b: GgufBuilder,
    rng: Rng,
    q8: bool,
}

impl Build {
    fn new(seed: u64, q8: bool) -> Build {
        Build { b: GgufBuilder::with_capacity(1 << 20), rng: Rng(seed | 1), q8 }
    }
    fn s(&mut self, k: &str, v: &str) {
        self.b.set(k, Value::S(v.to_string()));
    }
    fn u(&mut self, k: &str, v: u64) {
        self.b.set(k, Value::U(v));
    }
    fn f(&mut self, k: &str, v: f64) {
        self.b.set(k, Value::F(v));
    }
    fn bo(&mut self, k: &str, v: bool) {
        self.b.set(k, Value::B(v));
    }
    /// A matrix of `rows` x `cols` (Q8_0 when `q8` and the width allows it, else F32).
    fn mat(&mut self, name: &str, rows: usize, cols: usize, amp: f32) {
        let data: Vec<f32> = (0..rows * cols).map(|_| self.rng.next() * amp).collect();
        if self.q8 && cols % 32 == 0 {
            let rb = cols / 32 * 34;
            let mut bytes = vec![0u8; rows * rb];
            for r in 0..rows {
                crate::quantize::kernels::quantize_row(Dtype::Q8_0, &data[r * cols..(r + 1) * cols], &mut bytes[r * rb..(r + 1) * rb]);
            }
            self.b.add_tensor(name, &[cols, rows], Dtype::Q8_0, &bytes).unwrap();
        } else {
            let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
            self.b.add_tensor(name, &[cols, rows], Dtype::F32, &bytes).unwrap();
        }
    }
    /// A vector around `base` (norm weights near 1, biases near 0).
    fn vecf(&mut self, name: &str, n: usize, base: f32, amp: f32) {
        let bytes: Vec<u8> = (0..n).flat_map(|_| (base + self.rng.next() * amp).to_le_bytes()).collect();
        self.b.add_tensor(name, &[n], Dtype::F32, &bytes).unwrap();
    }
}

const D: usize = 32;
const FF: usize = 64;
const VOCAB: usize = 24;

fn ugm_vocab() -> Vec<(String, f32, u8)> {
    let names = ["<s>", "<pad>", "</s>", "<unk>", "\u{2581}", "a", "b", "c", "d", "\u{2581}a", "\u{2581}b", "\u{2581}c", "\u{2581}d", "ab", "bc", "cd", "\u{2581}ab", "\u{2581}bc", "\u{2581}cd", "abc", "bcd", "\u{2581}abc", "\u{2581}bcd", "\u{2581}abcd"];
    names.iter().enumerate().map(|(i, n)| (n.to_string(), if i < 4 { 0.0 } else { -1.0 - i as f32 * 0.1 }, if i < 3 { 3 } else if i == 3 { 2 } else { 1 })).collect()
}

fn set_vocab(b: &mut Build, model: &str, vocab: &[(String, f32, u8)]) {
    b.s("tokenizer.ggml.model", model);
    b.b.set("tokenizer.ggml.tokens", Value::A(vocab.iter().map(|v| Value::S(v.0.clone())).collect()));
    b.b.set("tokenizer.ggml.scores", Value::A(vocab.iter().map(|v| Value::F(f64::from(v.1))).collect()));
    b.b.set("tokenizer.ggml.token_type", Value::A(vocab.iter().map(|v| Value::U(u64::from(v.2))).collect()));
}

/// A tiny `bert` model of the bge-m3 kind (2 layers, 32 wide, 2 heads), optionally with the cross-encoder head.
fn build_bert(seed: u64, q8: bool, rank: bool) -> Gguf {
    build_bert_tok(seed, q8, rank, false)
}

/// The same tiny `bert` model; `wpm` swaps the SentencePiece vocabulary for a WordPiece one (`tokenizer.ggml.model = bert`).
fn build_bert_tok(seed: u64, q8: bool, rank: bool, wpm: bool) -> Gguf {
    build_bert_full(seed, q8, rank, wpm, 1)
}

/// `type_rows` = rows of `token_types.weight` (1 as the bge-m3 file; 2 as a BERT cross-encoder).
fn build_bert_full(seed: u64, q8: bool, rank: bool, wpm: bool, type_rows: usize) -> Gguf {
    let mut b = Build::new(seed, q8);
    b.s("general.architecture", "bert");
    b.u("bert.block_count", 2);
    b.u("bert.embedding_length", D as u64);
    b.u("bert.feed_forward_length", FF as u64);
    b.u("bert.attention.head_count", 2);
    b.u("bert.context_length", 16);
    b.f("bert.attention.layer_norm_epsilon", 1e-5);
    b.bo("bert.attention.causal", false);
    if !rank {
        b.u("bert.pooling_type", 2);
    }
    if wpm {
        // as the llama.cpp converter writes a BERT vocabulary; no eos, CLS is the BOS
        let vocab: Vec<(String, f32, u8)> = super::wordpiece::tests::vocab().iter().map(|t| (t.to_string(), 0.0, 1)).collect();
        set_vocab(&mut b, "bert", &vocab);
        b.u("tokenizer.ggml.bos_token_id", 2);
        b.u("tokenizer.ggml.unknown_token_id", 1);
        b.u("tokenizer.ggml.seperator_token_id", 3);
        b.bo("tokenizer.ggml.add_bos_token", true);
        b.bo("tokenizer.ggml.add_sep_token", true);
    } else {
    set_vocab(&mut b, "t5", &ugm_vocab());
    b.u("tokenizer.ggml.bos_token_id", 0);
    b.u("tokenizer.ggml.eos_token_id", 2);
    b.u("tokenizer.ggml.unknown_token_id", 3);
    b.u("tokenizer.ggml.seperator_token_id", 2);
    b.bo("tokenizer.ggml.add_bos_token", true);
    b.bo("tokenizer.ggml.add_eos_token", true);
    b.bo("tokenizer.ggml.add_sep_token", rank);
    b.bo("tokenizer.ggml.add_space_prefix", true);
    b.bo("tokenizer.ggml.remove_extra_whitespaces", true);
    }
    b.mat("token_embd.weight", VOCAB, D, 0.8);
    b.mat("position_embd.weight", 16, D, 0.3);
    if type_rows == 1 {
        b.vecf("token_types.weight", D, 0.0, 0.2);
    } else {
        b.mat("token_types.weight", type_rows, D, 0.5);
    }
    b.vecf("token_embd_norm.weight", D, 1.0, 0.2);
    b.vecf("token_embd_norm.bias", D, 0.0, 0.1);
    for i in 0..2 {
        let p = |s: &str| format!("blk.{i}.{s}");
        for n in ["attn_q", "attn_k", "attn_v", "attn_output"] {
            b.mat(&p(&format!("{n}.weight")), D, D, 0.25);
            b.vecf(&p(&format!("{n}.bias")), D, 0.0, 0.1);
        }
        b.vecf(&p("attn_output_norm.weight"), D, 1.0, 0.2);
        b.vecf(&p("attn_output_norm.bias"), D, 0.0, 0.1);
        b.mat(&p("ffn_up.weight"), FF, D, 0.25);
        b.vecf(&p("ffn_up.bias"), FF, 0.0, 0.1);
        b.mat(&p("ffn_down.weight"), D, FF, 0.2);
        b.vecf(&p("ffn_down.bias"), D, 0.0, 0.1);
        b.vecf(&p("layer_output_norm.weight"), D, 1.0, 0.2);
        b.vecf(&p("layer_output_norm.bias"), D, 0.0, 0.1);
    }
    if rank {
        b.mat("cls.weight", D, D, 0.3);
        b.vecf("cls.bias", D, 0.0, 0.2);
        b.vecf("cls.output.weight", D, 0.0, 0.8);
        b.vecf("cls.output.bias", 1, 0.3, 0.0);
    }
    b.b.finish()
}

/// A tiny `gemma-embedding` model: 6 layers (5 local with a window of 4 and one global), 2 heads, 1 KV head of 16, dense layers.
fn build_gemma(seed: u64, q8: bool) -> Gguf {
    let mut b = Build::new(seed, q8);
    let a = "gemma-embedding";
    b.s("general.architecture", a);
    b.u(&format!("{a}.block_count"), 6);
    b.u(&format!("{a}.embedding_length"), D as u64);
    b.u(&format!("{a}.feed_forward_length"), FF as u64);
    b.u(&format!("{a}.attention.head_count"), 2);
    b.u(&format!("{a}.attention.head_count_kv"), 1);
    b.u(&format!("{a}.attention.key_length"), 16);
    b.u(&format!("{a}.attention.value_length"), 16);
    b.u(&format!("{a}.attention.sliding_window"), 4);
    b.f(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    b.u(&format!("{a}.context_length"), 16);
    b.u(&format!("{a}.pooling_type"), 1);
    b.f(&format!("{a}.rope.freq_base"), 1_000_000.0);
    b.f(&format!("{a}.rope.freq_base_swa"), 10_000.0);
    // a SentencePiece vocabulary with the Gemma control tokens
    let mut vocab: Vec<(String, f32, u8)> = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>", "<start_of_turn>", "<end_of_turn>"].iter().map(|s| (s.to_string(), -1000.0, 3)).collect();
    for (i, p) in ["\u{2581}", "a", "b", "c", "d", "e", "\u{2581}a", "\u{2581}b", "ab", "bc", "\u{2581}ab", "abc", "\u{2581}abc", "cd", "de", "\u{2581}cd", "cde"].iter().enumerate() {
        vocab.push((p.to_string(), -1.0 - i as f32 * 0.2, 1));
    }
    // `<s>` and `</s>` are user-defined (4) in the real file, plus the pieces that spell them
    for (p, ty) in [("<s>", 4u8), ("</s>", 4), ("<", 1), ("/", 1), (">", 1), ("s", 1)] {
        vocab.push((p.to_string(), -9.0, ty));
    }
    let n_vocab = vocab.len();
    set_vocab(&mut b, "llama", &vocab);
    b.u("tokenizer.ggml.bos_token_id", 2);
    b.u("tokenizer.ggml.eos_token_id", 1);
    b.u("tokenizer.ggml.unknown_token_id", 3);
    b.bo("tokenizer.ggml.add_bos_token", true);
    b.bo("tokenizer.ggml.add_eos_token", true);
    b.bo("tokenizer.ggml.add_space_prefix", false);
    b.s("tokenizer.ggml.pre", "default");
    b.mat("token_embd.weight", n_vocab, D, 0.6);
    b.vecf("output_norm.weight", D, 1.0, 0.3);
    b.mat("dense_2.weight", 64, D, 0.2);
    b.mat("dense_3.weight", D, 64, 0.2);
    for i in 0..6 {
        let p = |s: &str| format!("blk.{i}.{s}");
        b.vecf(&p("attn_norm.weight"), D, 1.0, 0.3);
        b.mat(&p("attn_q.weight"), 32, D, 0.3);
        b.mat(&p("attn_k.weight"), 16, D, 0.3);
        b.mat(&p("attn_v.weight"), 16, D, 0.3);
        b.vecf(&p("attn_q_norm.weight"), 16, 1.0, 0.3);
        b.vecf(&p("attn_k_norm.weight"), 16, 1.0, 0.3);
        b.mat(&p("attn_output.weight"), D, 32, 0.25);
        b.vecf(&p("post_attention_norm.weight"), D, 1.0, 0.3);
        b.vecf(&p("ffn_norm.weight"), D, 1.0, 0.3);
        b.mat(&p("ffn_gate.weight"), FF, D, 0.3);
        b.mat(&p("ffn_up.weight"), FF, D, 0.3);
        b.mat(&p("ffn_down.weight"), D, FF, 0.25);
        b.vecf(&p("post_ffw_norm.weight"), D, 1.0, 0.3);
    }
    b.b.finish()
}

// ------------------------------------------------------------------ the f64 reference (written from the llama.cpp graphs)

struct W64 {
    d: Vec<f64>,
    rows: usize,
    cols: usize,
}

fn w64(g: &Gguf, name: &str) -> W64 {
    let info = &g.tensors[name];
    let dtype = Gguf::dtype_of(info).unwrap();
    let cols = info.dims[0];
    let rows: usize = info.dims[1..].iter().product();
    let (be, bb) = dtype.block();
    let rb = cols / be * bb;
    let mut d = Vec::with_capacity(rows * cols);
    let mut row = vec![0f32; cols];
    for r in 0..rows {
        dequant_row(dtype, &g.mmap[info.offset + r * rb..info.offset + (r + 1) * rb], &mut row);
        d.extend(row.iter().map(|&x| f64::from(x)));
    }
    W64 { d, rows, cols }
}

impl W64 {
    fn mul(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols);
        (0..self.rows).map(|r| self.d[r * self.cols..(r + 1) * self.cols].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    }
}

fn ln64(x: &[f64], w: &[f64], b: &[f64], eps: f64) -> Vec<f64> {
    let n = x.len() as f64;
    let mean = x.iter().sum::<f64>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| (v - mean) * inv * w[i] + b[i]).collect()
}

fn rms64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * inv * w[i]).collect()
}

fn gelu64(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

fn vec64(g: &Gguf, name: &str) -> Vec<f64> {
    w64(g, name).d
}

fn softmax64(s: &mut [f64]) {
    let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let mut sum = 0.0;
    for v in s.iter_mut() {
        *v = (*v - m).exp();
        sum += *v;
    }
    s.iter_mut().for_each(|v| *v /= sum);
}

/// Bidirectional attention, naive: `allowed(i, j)` says which keys a query sees.
fn attn64(q: &[Vec<f64>], k: &[Vec<f64>], v: &[Vec<f64>], n_head: usize, n_kv: usize, hd: usize, allowed: &dyn Fn(usize, usize) -> bool) -> Vec<Vec<f64>> {
    let n = q.len();
    let group = n_head / n_kv;
    (0..n)
        .map(|i| {
            let mut out = vec![0.0; n_head * hd];
            for h in 0..n_head {
                let kvh = h / group;
                let js: Vec<usize> = (0..n).filter(|&j| allowed(i, j)).collect();
                let mut s: Vec<f64> = js.iter().map(|&j| (0..hd).map(|c| q[i][h * hd + c] * k[j][kvh * hd + c]).sum::<f64>() / (hd as f64).sqrt()).collect();
                softmax64(&mut s);
                for (idx, &j) in js.iter().enumerate() {
                    for c in 0..hd {
                        out[h * hd + c] += s[idx] * v[j][kvh * hd + c];
                    }
                }
            }
            out
        })
        .collect()
}

fn ref_bert(g: &Gguf, ids: &[u32]) -> Vec<Vec<f64>> {
    ref_bert_typed(g, ids, &vec![0; ids.len()])
}

/// The reference with a token-type id per token (row `types[i]` of `token_types.weight` is added to token i).
fn ref_bert_typed(g: &Gguf, ids: &[u32], types: &[usize]) -> Vec<Vec<f64>> {
    let m = |k: &str| g.meta[&format!("bert.{k}")].as_u64().unwrap() as usize;
    let (n_layer, d, nh) = (m("block_count"), m("embedding_length"), m("attention.head_count"));
    let eps = g.meta["bert.attention.layer_norm_epsilon"].as_f64().unwrap();
    let hd = d / nh;
    let (emb, pos) = (w64(g, "token_embd.weight"), w64(g, "position_embd.weight"));
    let ty = if g.tensors.contains_key("token_types.weight") { vec64(g, "token_types.weight") } else { vec![0.0; d] };
    let (nw, nb) = (vec64(g, "token_embd_norm.weight"), vec64(g, "token_embd_norm.bias"));
    let mut x: Vec<Vec<f64>> = ids
        .iter()
        .enumerate()
        .map(|(i, &id)| {
            let e: Vec<f64> = (0..d).map(|j| emb.d[id as usize * d + j] + pos.d[i * d + j] + ty[types[i] * d + j]).collect();
            ln64(&e, &nw, &nb, eps)
        })
        .collect();
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        let proj = |x: &[Vec<f64>], n: &str| -> Vec<Vec<f64>> {
            let (w, b) = (w64(g, &p(&format!("{n}.weight"))), vec64(g, &p(&format!("{n}.bias"))));
            x.iter().map(|r| w.mul(r).iter().zip(&b).map(|(a, c)| a + c).collect()).collect()
        };
        let (q, k, v) = (proj(&x, "attn_q"), proj(&x, "attn_k"), proj(&x, "attn_v"));
        let ctx = attn64(&q, &k, &v, nh, nh, hd, &|_, _| true);
        let o = proj(&ctx, "attn_output");
        let (aw, ab) = (vec64(g, &p("attn_output_norm.weight")), vec64(g, &p("attn_output_norm.bias")));
        let x2: Vec<Vec<f64>> = o.iter().zip(&x).map(|(o, x)| ln64(&o.iter().zip(x).map(|(a, b)| a + b).collect::<Vec<_>>(), &aw, &ab, eps)).collect();
        let h: Vec<Vec<f64>> = proj(&x2, "ffn_up").into_iter().map(|r| r.into_iter().map(gelu64).collect()).collect();
        let dn = proj(&h, "ffn_down");
        let (ow, ob) = (vec64(g, &p("layer_output_norm.weight")), vec64(g, &p("layer_output_norm.bias")));
        x = dn.iter().zip(&x2).map(|(o, x)| ln64(&o.iter().zip(x).map(|(a, b)| a + b).collect::<Vec<_>>(), &ow, &ob, eps)).collect();
    }
    x
}

fn ref_rank(g: &Gguf, ids: &[u32]) -> f64 {
    ref_rank_typed(g, ids, &vec![0; ids.len()])
}

fn ref_rank_typed(g: &Gguf, ids: &[u32], types: &[usize]) -> f64 {
    let h = ref_bert_typed(g, ids, types);
    let a: Vec<f64> = w64(g, "cls.weight").mul(&h[0]).iter().zip(vec64(g, "cls.bias")).map(|(x, b)| (x + b).tanh()).collect();
    let ow = vec64(g, "cls.output.weight");
    ow.iter().zip(&a).map(|(w, x)| w * x).sum::<f64>() + vec64(g, "cls.output.bias")[0]
}

fn rope64(v: &mut [f64], pos: usize, theta: f64) {
    let hd = v.len();
    let half = hd / 2;
    for j in 0..half {
        let ang = pos as f64 * theta.powf(-(2.0 * j as f64) / hd as f64);
        let (s, c) = ang.sin_cos();
        let (a, b) = (v[j], v[j + half]);
        v[j] = a * c - b * s;
        v[j + half] = a * s + b * c;
    }
}

/// `window_half`: the half width of the symmetric window of the local layers, `None` = no window anywhere.
fn ref_gemma(g: &Gguf, ids: &[u32], window_half: Option<usize>, pattern: usize) -> Vec<Vec<f64>> {
    let a = "gemma-embedding";
    let m = |k: &str| g.meta[&format!("{a}.{k}")].as_u64().unwrap() as usize;
    let (n_layer, d, nh, nkv, hd) = (m("block_count"), m("embedding_length"), m("attention.head_count"), m("attention.head_count_kv"), m("attention.key_length"));
    let eps = g.meta[&format!("{a}.attention.layer_norm_rms_epsilon")].as_f64().unwrap();
    let (th, th_swa) = (g.meta[&format!("{a}.rope.freq_base")].as_f64().unwrap(), g.meta[&format!("{a}.rope.freq_base_swa")].as_f64().unwrap());
    let emb = w64(g, "token_embd.weight");
    let mut x: Vec<Vec<f64>> = ids.iter().map(|&id| (0..d).map(|j| emb.d[id as usize * d + j] * (d as f64).sqrt()).collect()).collect();
    let n = ids.len();
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        let local = window_half.is_some() && l % pattern < pattern - 1;
        let theta = if local { th_swa } else { th };
        let an = vec64(g, &p("attn_norm.weight"));
        let xn: Vec<Vec<f64>> = x.iter().map(|r| rms64(r, &an, eps)).collect();
        let proj = |x: &[Vec<f64>], n: &str| -> Vec<Vec<f64>> {
            let w = w64(g, &p(&format!("{n}.weight")));
            x.iter().map(|r| w.mul(r)).collect()
        };
        let (mut q, mut k, v) = (proj(&xn, "attn_q"), proj(&xn, "attn_k"), proj(&xn, "attn_v"));
        let (qn, kn) = (vec64(g, &p("attn_q_norm.weight")), vec64(g, &p("attn_k_norm.weight")));
        for (i, r) in q.iter_mut().enumerate() {
            for h in r.chunks_mut(hd) {
                let mut t = rms64(h, &qn, eps);
                rope64(&mut t, i, theta);
                h.copy_from_slice(&t);
            }
        }
        for (i, r) in k.iter_mut().enumerate() {
            for h in r.chunks_mut(hd) {
                let mut t = rms64(h, &kn, eps);
                rope64(&mut t, i, theta);
                h.copy_from_slice(&t);
            }
        }
        let allowed = |i: usize, j: usize| !local || (i as i64 - j as i64).unsigned_abs() as usize <= window_half.unwrap();
        let ctx = attn64(&q, &k, &v, nh, nkv, hd, &allowed);
        let o = proj(&ctx, "attn_output");
        let pn = vec64(g, &p("post_attention_norm.weight"));
        let sa: Vec<Vec<f64>> = o.iter().zip(&x).map(|(o, x)| rms64(o, &pn, eps).iter().zip(x).map(|(a, b)| a + b).collect()).collect();
        let fnw = vec64(g, &p("ffn_norm.weight"));
        let xn2: Vec<Vec<f64>> = sa.iter().map(|r| rms64(r, &fnw, eps)).collect();
        let (gt, up) = (proj(&xn2, "ffn_gate"), proj(&xn2, "ffn_up"));
        let h: Vec<Vec<f64>> = gt.iter().zip(&up).map(|(a, b)| a.iter().zip(b).map(|(x, y)| gelu64(*x) * y).collect()).collect();
        let dn = proj(&h, "ffn_down");
        let pf = vec64(g, &p("post_ffw_norm.weight"));
        x = dn.iter().zip(&sa).map(|(o, s)| rms64(o, &pf, eps).iter().zip(s).map(|(a, b)| a + b).collect()).collect();
    }
    assert_eq!(x.len(), n);
    let on = vec64(g, "output_norm.weight");
    x.iter().map(|r| rms64(r, &on, eps)).collect()
}

fn ref_gemma_embedding(g: &Gguf, ids: &[u32], window_half: Option<usize>) -> Vec<f64> {
    let h = ref_gemma(g, ids, window_half, 6);
    let d = h[0].len();
    let mean: Vec<f64> = (0..d).map(|j| h.iter().map(|r| r[j]).sum::<f64>() / h.len() as f64).collect();
    w64(g, "dense_3.weight").mul(&w64(g, "dense_2.weight").mul(&mean))
}

// ------------------------------------------------------------------ comparison helpers

/// Largest difference relative to the largest reference value.
fn rel_err(got: &[f32], want: &[f64]) -> f64 {
    assert_eq!(got.len(), want.len());
    let scale = want.iter().fold(0f64, |m, x| m.max(x.abs())).max(1e-9);
    got.iter().zip(want).fold(0f64, |m, (g, w)| m.max((f64::from(*g) - w).abs())) / scale
}

fn cosine(a: &[f32], b: &[f64]) -> f64 {
    let dot: f64 = a.iter().zip(b).map(|(x, y)| f64::from(*x) * y).sum();
    let na = a.iter().map(|x| f64::from(*x).powi(2)).sum::<f64>().sqrt();
    let nb = b.iter().map(|x| x * x).sum::<f64>().sqrt();
    dot / (na * nb)
}

fn flat(v: &[Vec<f64>]) -> Vec<f64> {
    v.iter().flatten().copied().collect()
}

const IDS_BERT: [u32; 9] = [0, 9, 13, 5, 20, 11, 7, 22, 2];

/// The check that planted defects have to break: engine hidden states against the f64 reference.
fn check_bert(g: &Gguf, e: &Encoder, tol: f64) {
    let got = e.forward(&IDS_BERT, DEFAULT_CHUNK).unwrap();
    let want = flat(&ref_bert(g, &IDS_BERT));
    let err = rel_err(&got, &want);
    assert!(err < tol, "bert hidden states: relative error {err} (limit {tol})");
}

fn check_gemma(g: &Gguf, e: &Encoder, tol: f64) {
    let ids: Vec<u32> = vec![2, 12, 7, 15, 9, 13, 5, 17, 20, 6, 11, 1];
    let got = e.forward(&ids, DEFAULT_CHUNK).unwrap();
    let want = flat(&ref_gemma(g, &ids, Some(2), 6));
    let err = rel_err(&got, &want);
    assert!(err < tol, "gemma hidden states: relative error {err} (limit {tol})");
    let emb = e.embed_ids(&ids, DEFAULT_CHUNK).unwrap();
    let want = ref_gemma_embedding(g, &ids, Some(2));
    let err = rel_err(&emb, &want);
    assert!(err < tol * 2.0, "gemma pooled vector with the dense layers: relative error {err} (limit {})", tol * 2.0);
}

fn check_rank(g: &Gguf, e: &Encoder, tol: f64) {
    let ids = [0u32, 9, 13, 2, 2, 11, 7, 22, 2];
    let got = f64::from(e.rank_ids(&ids, DEFAULT_CHUNK).unwrap());
    let want = ref_rank(g, &ids);
    assert!((got - want).abs() < tol * want.abs().max(1.0), "rank score {got} vs {want}");
}

/// A comparison of two runs of the same model that must be bit for bit equal.
fn check_chunks(e: &Encoder, ids: &[u32]) {
    let a = e.forward(ids, ids.len()).unwrap();
    for c in [1usize, 2, 3, 5, 64] {
        let b = e.forward(ids, c).unwrap();
        assert!(a.iter().zip(&b).all(|(x, y)| x.to_bits() == y.to_bits()), "chunk {c} changed the bits of the result");
    }
}

// ------------------------------------------------------------------ tests: BERT (bge-m3)

#[test]
fn bert_f32_matches_the_f64_reference() {
    let _s = serial();
    let g = build_bert(1, false, false);
    let e = Encoder::from_gguf(build_bert(1, false, false), false).unwrap();
    assert_eq!((e.kind, e.output), (Kind::Bert, Output::Pooled(Pooling::Cls)));
    check_bert(&g, &e, 3e-4);
    // the pooled vector is the first state (CLS)
    let h = e.forward(&IDS_BERT, 4).unwrap();
    assert_eq!(e.embed_ids(&IDS_BERT, 4).unwrap(), h[..D].to_vec());
}

#[test]
fn bert_q8_is_close_to_the_f64_reference() {
    let _s = serial();
    let g = build_bert(2, true, false);
    let e = Encoder::from_gguf(build_bert(2, true, false), false).unwrap();
    let got = e.forward(&IDS_BERT, DEFAULT_CHUNK).unwrap();
    let c = cosine(&got, &flat(&ref_bert(&g, &IDS_BERT)));
    // the int8 activations of the Q8_0 kernels move every product by about half a percent
    assert!(c > 0.995, "cosine {c}");
}

#[test]
fn rank_head_matches_the_reference_f32_and_q8() {
    let _s = serial();
    for q8 in [false, true] {
        let g = build_bert(3, q8, true);
        let e = Encoder::from_gguf(build_bert(3, q8, true), false).unwrap();
        assert_eq!(e.output, Output::Rank);
        check_rank(&g, &e, if q8 { 0.05 } else { 3e-4 });
    }
    // an embeddings model has no head and a reranker is not an embedder
    let e = Encoder::from_gguf(build_bert(3, false, true), false).unwrap();
    assert!(e.embed_ids(&IDS_BERT, 4).is_err());
    let e = Encoder::from_gguf(build_bert(3, false, false), false).unwrap();
    assert!(e.rank_ids(&IDS_BERT, 4).is_err());
}

#[test]
fn the_number_of_tokens_per_call_never_changes_a_bit() {
    let _s = serial();
    for (q8, repack) in [(false, false), (true, false), (true, true)] {
        let e = Encoder::from_gguf(build_bert(4, q8, false), repack).unwrap();
        check_chunks(&e, &IDS_BERT);
        let e = Encoder::from_gguf(build_gemma(4, q8), repack).unwrap();
        check_chunks(&e, &[2, 12, 7, 15, 9, 13, 5, 17, 20, 6, 11, 1]);
    }
}

#[test]
fn texts_do_not_depend_on_each_other() {
    let _s = serial();
    let e = Encoder::from_gguf(build_bert(5, true, false), false).unwrap();
    let a = e.embed_ids(&[0, 9, 13, 2], 8).unwrap();
    let _other = e.embed_ids(&[0, 22, 2], 8).unwrap();
    assert_eq!(a, e.embed_ids(&[0, 9, 13, 2], 8).unwrap());
}

#[test]
fn bert_inputs_are_checked() {
    let _s = serial();
    let e = Encoder::from_gguf(build_bert(6, false, false), false).unwrap();
    assert!(e.forward(&[], 4).is_err());
    assert!(e.forward(&[0; 17], 4).is_err(), "more tokens than the position table");
    assert!(e.forward(&[0, 999, 2], 4).is_err(), "id outside the vocabulary");
}

#[test]
fn encode_adds_the_specials_like_the_file_says() {
    let _s = serial();
    let e = Encoder::from_gguf(build_bert(7, false, false), false).unwrap();
    // "ab" -> the piece "▁ab" (id 16), then BOS and EOS
    assert_eq!(e.encode("ab"), vec![0, 16, 2]);
    assert_eq!(e.encode("<s>")[0], 0, "text is never parsed for specials: only the real BOS is first");
    assert_eq!(e.encode("<s>").iter().filter(|&&i| i == 0).count(), 1);
    let r = Encoder::from_gguf(build_bert(7, false, true), false).unwrap();
    // reranker file: add_sep is true here, the pair is `<s> q </s> </s> d </s>`
    assert_eq!(r.encode_pair("ab", "cd").unwrap(), vec![0, 16, 2, 2, 18, 2]);
    assert!(Encoder::from_gguf(build_gemma(7, false), false).unwrap().encode_pair("a", "b").is_err());
}

// ------------------------------------------------------------------ tests: EmbeddingGemma

#[test]
fn gemma_f32_matches_the_f64_reference_with_the_symmetric_window() {
    let _s = serial();
    let g = build_gemma(11, false);
    let e = Encoder::from_gguf(build_gemma(11, false), false).unwrap();
    assert_eq!((e.kind, e.output), (Kind::Gemma, Output::Pooled(Pooling::Mean)));
    check_gemma(&g, &e, 5e-4);
}

#[test]
fn gemma_q8_is_close_to_the_f64_reference() {
    let _s = serial();
    let g = build_gemma(12, true);
    let e = Encoder::from_gguf(build_gemma(12, true), false).unwrap();
    let ids: Vec<u32> = vec![2, 12, 7, 15, 9, 13, 5, 17, 20, 6, 11, 1];
    let got = e.embed_ids(&ids, DEFAULT_CHUNK).unwrap();
    let c = cosine(&got, &ref_gemma_embedding(&g, &ids, Some(2)));
    assert!(c > 0.99, "cosine {c}");
}

#[test]
fn the_window_and_the_layer_pattern_change_the_result() {
    // not a test of the engine: it shows that the reference (and so the comparison) can tell the window features apart
    let _s = serial();
    let g = build_gemma(13, false);
    let ids: Vec<u32> = vec![2, 12, 7, 15, 9, 13, 5, 17, 20, 6, 11, 1];
    let base = flat(&ref_gemma(&g, &ids, Some(2), 6));
    let no_window = flat(&ref_gemma(&g, &ids, None, 6));
    let other_pattern = flat(&ref_gemma(&g, &ids, Some(2), 3));
    let wider = flat(&ref_gemma(&g, &ids, Some(3), 6));
    let dist = |a: &[f64], b: &[f64]| a.iter().zip(b).fold(0f64, |m, (x, y)| m.max((x - y).abs()));
    for (name, other) in [("no window", &no_window), ("pattern 3", &other_pattern), ("window 3", &wider)] {
        assert!(dist(&base, other) > 1e-3, "{name} gives the same result as the real one: the test would not see the feature");
    }
}

/// EmbeddingGemma (found by the llama.cpp comparison): `</s>` typed in a text is ordinary text for llama.cpp, `<s>` is one token.
#[test]
fn gemma_typed_end_marker_is_text_but_typed_start_marker_is_a_token() {
    let _s = serial();
    let e = Encoder::from_gguf(build_gemma(14, false), false).unwrap();
    let (s_id, end_id) = (24u32, 25u32);
    let a = e.encode("a <s> b");
    assert!(a.contains(&s_id), "{a:?}");
    let b = e.encode("a </s> b");
    assert!(!b.contains(&end_id), "the typed </s> became the token: {b:?}");
    assert!(b.contains(&26) && b.contains(&27) && b.contains(&28) && b.contains(&29), "it should be spelled with pieces: {b:?}");
}

/// The exact ids that llama.cpp b12606 gave (the comparison done by the lead) for a text with special-looking markers, on the real file.
#[test]
fn real_embeddinggemma_markers_as_text_match_llama_cpp() {
    let Some(p) = real("embeddinggemma-300M-Q8_0.gguf") else { return };
    let _s = serial();
    let e = Encoder::load(&p, false).unwrap();
    let want: Vec<u32> = vec![2, 203, 1454, 236751, 236813, 655, 13039, 236813, 655, 4984, 236813, 655, 1080, 236813, 14529, 1816, 607, 26401, 1];
    assert_eq!(e.encode("<s> </s> <pad> <unk> <mask> plain text with markers"), want);
}

#[test]
fn gemma_tokens_get_bos_and_eos_and_no_space_prefix() {
    let _s = serial();
    let e = Encoder::from_gguf(build_gemma(14, false), false).unwrap();
    let ids = e.encode("ab");
    assert_eq!((ids[0], *ids.last().unwrap()), (2, 1), "BOS first, EOS last: {ids:?}");
    assert!(ids.len() >= 3);
}

// ------------------------------------------------------------------ tests with teeth (planted defects must be caught)

#[test]
fn planted_defects_are_caught_in_bert() {
    let _s = serial();
    let g = build_bert(21, false, false);
    let e = Encoder::from_gguf(build_bert(21, false, false), false).unwrap();
    check_bert(&g, &e, 3e-4); // clean first
    for id in [1, 3, 4] {
        assert_caught(id, || check_bert(&g, &e, 3e-4));
    }
}

#[test]
fn planted_defects_are_caught_in_the_rank_head() {
    let _s = serial();
    let g = build_bert(22, false, true);
    let e = Encoder::from_gguf(build_bert(22, false, true), false).unwrap();
    check_rank(&g, &e, 3e-4);
    assert_caught(8, || check_rank(&g, &e, 3e-4));
}

#[test]
fn planted_defects_are_caught_in_gemma() {
    let _s = serial();
    let g = build_gemma(23, false);
    let e = Encoder::from_gguf(build_gemma(23, false), false).unwrap();
    check_gemma(&g, &e, 5e-4);
    for id in [1, 5, 6, 9] {
        assert_caught(id, || check_gemma(&g, &e, 5e-4));
    }
}

#[test]
fn planted_defect_in_the_chunking_is_caught() {
    let _s = serial();
    let e = Encoder::from_gguf(build_bert(24, true, false), false).unwrap();
    check_chunks(&e, &IDS_BERT);
    assert_caught(10, || check_chunks(&e, &IDS_BERT));
}

// ------------------------------------------------------------------ real files (skipped when they are not on this machine)

fn real(name: &str) -> Option<std::path::PathBuf> {
    let dir = std::env::var("BURITI_ENC_MODELS").unwrap_or_else(|_| "models".to_string());
    let p = std::path::Path::new(&dir).join(name);
    p.is_file().then_some(p)
}

#[test]
fn real_bge_m3_tokens_and_vector() {
    let Some(p) = real("bge-m3-q8_0.gguf") else { return };
    let _s = serial();
    let e = Encoder::load(&p, false).unwrap();
    assert_eq!((e.kind, e.output, e.cfg.n_layer, e.cfg.n_embd), (Kind::Bert, Output::Pooled(Pooling::Cls), 24, 1024));
    let ids = e.encode("Hello world!");
    eprintln!("bge-m3 ids of 'Hello world!': {ids:?}");
    assert_eq!((ids[0], *ids.last().unwrap()), (0, 2));
    let Tok::Ugm(u) = &e.tok else { panic!("unigram expected") };
    let pieces: Vec<&str> = ids.iter().map(|&i| u.token_text(i).unwrap()).collect();
    assert_eq!(pieces.concat(), "<s>\u{2581}Hello\u{2581}world!</s>", "{pieces:?}");
    // the vector against the f64 reference (24 layers, one tensor at a time: slow, a few seconds)
    let g = Gguf::open(&p).unwrap();
    let want = ref_bert(&g, &ids);
    let got = e.forward(&ids, DEFAULT_CHUNK).unwrap();
    let c = cosine(&got[..1024], &want[0]);
    eprintln!("bge-m3 CLS cosine against the f64 reference: {c}");
    assert!(c > 0.999, "cosine {c}");
    let v = e.embed_ids(&ids, 8).unwrap();
    assert!(v.iter().all(|x| x.is_finite()) && v.len() == 1024);
}

#[test]
fn real_bge_m3_ranks_similar_texts_above_unrelated_ones() {
    let Some(p) = real("bge-m3-q8_0.gguf") else { return };
    let _s = serial();
    let e = Encoder::load(&p, false).unwrap();
    let emb = |t: &str| {
        let mut v = e.embed_ids(&e.encode(t), 32).unwrap();
        crate::embeddings::l2_normalize(&mut v).unwrap();
        v
    };
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let (q, near, far) = (emb("Qual e a capital do Brasil?"), emb("Brasilia e a capital federal do Brasil."), emb("A mitocondria produz energia para a celula."));
    eprintln!("bge-m3 similarity near {} far {}", dot(&q, &near), dot(&q, &far));
    assert!(dot(&q, &near) > dot(&q, &far) + 0.05);
}

#[test]
fn real_reranker_scores_the_relevant_passage_higher() {
    let Some(p) = real("bge-reranker-v2-m3-Q8_0.gguf") else { return };
    let _s = serial();
    let e = Encoder::load(&p, false).unwrap();
    assert_eq!(e.output, Output::Rank);
    let score = |q: &str, d: &str| e.rank_ids(&e.encode_pair(q, d).unwrap(), 32).unwrap();
    let q = "What is the capital of France?";
    let (rel, irr) = (score(q, "Paris is the capital and largest city of France."), score(q, "The mitochondria is the powerhouse of the cell."));
    eprintln!("reranker relevant {rel} irrelevant {irr}");
    assert!(rel > irr + 1.0);
    // against the f64 reference on the same ids
    let g = Gguf::open(&p).unwrap();
    let ids = e.encode_pair(q, "Paris is the capital and largest city of France.").unwrap();
    let want = ref_rank(&g, &ids);
    eprintln!("reranker logit {rel} reference {want}");
    assert!((f64::from(rel) - want).abs() < 0.05 * want.abs().max(1.0));
}

#[test]
fn real_embeddinggemma_vector_and_similarity() {
    let Some(p) = real("embeddinggemma-300M-Q8_0.gguf") else { return };
    let _s = serial();
    let e = Encoder::load(&p, false).unwrap();
    assert_eq!((e.kind, e.output, e.cfg.n_layer, e.cfg.n_swa), (Kind::Gemma, Output::Pooled(Pooling::Mean), 24, 512));
    let ids = e.encode("task: search result | query: capital of Brazil");
    eprintln!("embeddinggemma ids: {ids:?}");
    assert_eq!((ids[0], *ids.last().unwrap()), (2, 1));
    let g = Gguf::open(&p).unwrap();
    let want = ref_gemma_embedding(&g, &ids, Some(256));
    let got = e.embed_ids(&ids, DEFAULT_CHUNK).unwrap();
    let c = cosine(&got, &want);
    eprintln!("embeddinggemma cosine against the f64 reference: {c}");
    assert!(c > 0.999, "cosine {c}");
    let emb = |t: &str| {
        let mut v = e.embed_ids(&e.encode(t), 32).unwrap();
        crate::embeddings::l2_normalize(&mut v).unwrap();
        v
    };
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let q = emb("task: search result | query: capital of Brazil");
    let (near, far) = (emb("title: none | text: Brasilia is the capital of Brazil."), emb("title: none | text: Mitochondria produce energy in the cell."));
    assert!(dot(&q, &near) > dot(&q, &far) + 0.05, "{} vs {}", dot(&q, &near), dot(&q, &far));
}

// ------------------------------------------------------------------ dump tool for the comparison with llama.cpp (ignored)

/// `BURITI_TEST_MODEL=<gguf> BURITI_TEST_MODE=tokens|embed|rank BURITI_TEST_FILE=<json> BURITI_TEST_OUT=<json> \
///  cargo test --bin buriti dump_encoder -- --ignored --nocapture`
/// - `tokens`: FILE is a list of texts; OUT gets `[{text, ids}]` (BOS/EOS as the file asks, no special-token parsing).
/// - `embed`: the same input; OUT gets `[{text, n_tokens, vector}]` (L2-normalised, like the llama.cpp server).
/// - `rank`: FILE is a list of `{q, d}`; OUT gets `[{q, d, n_tokens, ids, logit, score}]`.
#[test]
#[ignore]
fn dump_encoder() {
    let model = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let mode = std::env::var("BURITI_TEST_MODE").expect("set BURITI_TEST_MODE");
    let file = std::env::var("BURITI_TEST_FILE").expect("set BURITI_TEST_FILE");
    let out = std::env::var("BURITI_TEST_OUT").expect("set BURITI_TEST_OUT");
    let e = Encoder::load(std::path::Path::new(&model), std::env::var("BURITI_TEST_REPACK").is_ok_and(|v| v == "1")).expect("load the model");
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(2);
    let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build().unwrap();
    let raw = std::fs::read_to_string(&file).unwrap();
    let rows: Vec<serde_json::Value> = serde_json::from_str(&raw).unwrap();
    let mut res = Vec::new();
    for r in &rows {
        match mode.as_str() {
            "tokens" | "embed" => {
                let t = r.as_str().expect("a list of strings");
                let ids = e.encode(t);
                if mode == "tokens" {
                    res.push(serde_json::json!({ "text": t, "ids": ids }));
                } else {
                    let t0 = std::time::Instant::now();
                    let mut v = pool.install(|| e.embed_ids(&ids, DEFAULT_CHUNK)).unwrap();
                    crate::embeddings::l2_normalize(&mut v).unwrap();
                    eprintln!("[dump_encoder] {} tokens in {:.2}s", ids.len(), t0.elapsed().as_secs_f32());
                    res.push(serde_json::json!({ "text": t, "n_tokens": ids.len(), "vector": v }));
                }
            }
            "rank" => {
                let (q, d) = (r["q"].as_str().unwrap(), r["d"].as_str().unwrap());
                let ids = e.encode_pair(q, d).unwrap();
                let logit = pool.install(|| e.rank_ids(&ids, DEFAULT_CHUNK)).unwrap();
                let score = 1.0 / (1.0 + (-f64::from(logit)).exp());
                res.push(serde_json::json!({ "q": q, "d": d, "n_tokens": ids.len(), "ids": ids, "logit": logit, "score": score }));
            }
            m => panic!("unknown mode {m}"),
        }
    }
    std::fs::write(&out, serde_json::to_string(&res).unwrap()).unwrap();
    eprintln!("[dump_encoder] wrote {} rows to {out}", res.len());
}

// ------------------------------------------------------------------ WordPiece (BERT) models

#[test]
fn a_wordpiece_bert_loads_and_embeds() {
    let _s = serial();
    let g = build_bert_tok(31, false, false, true);
    assert_eq!(supports(&g), Ok("bert"));
    let e = Encoder::from_gguf(g, false).unwrap();
    assert!(matches!(e.tok, Tok::Wpm(_)));
    assert_eq!((e.kind, e.output, e.cfg.n_vocab), (Kind::Bert, Output::Pooled(Pooling::Cls), super::wordpiece::tests::vocab().len()));
    // [CLS] hello , world ! [SEP]
    let ids = e.encode("Hello, world!");
    assert_eq!(ids, vec![2, 5, 11, 6, 10, 3]);
    let v = e.forward(&ids, DEFAULT_CHUNK).unwrap();
    assert!(v.len() >= D && v.iter().all(|x| x.is_finite()), "the vector is not finite");
    // a pair is laid out [CLS] A [SEP] B [SEP] (round a24)
    assert_eq!(e.encode_pair("Hello,", "world!").unwrap(), vec![2, 5, 11, 3, 6, 10, 3]);
}

#[test]
fn a_bert_with_another_tokenizer_is_still_refused() {
    let mut b = Build::new(5, false);
    b.s("general.architecture", "bert");
    set_vocab(&mut b, "gpt2", &ugm_vocab());
    let g = b.b.finish();
    let err = supports(&g).unwrap_err();
    assert!(err.contains("gpt2") && err.contains("WordPiece"), "{err}");
}

// ------------------------------------------------------------------ round a24: pairs of a WordPiece cross-encoder

#[test]
fn a_wordpiece_pair_gets_token_type_one_after_the_first_sep() {
    let _s = serial();
    let g = build_bert_full(41, false, true, true, 2);
    let e = Encoder::from_gguf(build_bert_full(41, false, true, true, 2), false).unwrap();
    assert!(e.is_reranker() && e.pair_types);
    // [CLS] hello , [SEP] world ! [SEP]: types 0 0 0 0 1 1 1
    let ids = e.encode_pair("hello,", "world!").unwrap();
    assert_eq!(ids, vec![2, 5, 11, 3, 6, 10, 3]);
    let types = [0usize, 0, 0, 0, 1, 1, 1];
    let got = f64::from(e.rank_ids(&ids, DEFAULT_CHUNK).unwrap());
    let want = ref_rank_typed(&g, &ids, &types);
    assert!((got - want).abs() < 3e-4 * want.abs().max(1.0), "pair score {got} vs {want}");
    // the model can tell the two layouts apart (otherwise this test proves nothing)
    let flat_score = ref_rank_typed(&g, &ids, &[0; 7]);
    assert!((want - flat_score).abs() > 1e-3, "type row 1 changed nothing: {want} vs {flat_score}");
    // the switch of the comparison with llama.cpp (every token is row 0)
    let mut e0 = Encoder::from_gguf(build_bert_full(41, false, true, true, 2), false).unwrap();
    e0.pair_types = false;
    let off = f64::from(e0.rank_ids(&ids, DEFAULT_CHUNK).unwrap());
    assert!((off - flat_score).abs() < 3e-4 * flat_score.abs().max(1.0), "pair_types off: {off} vs {flat_score}");
    // a single text is all row 0, with the [SEP] at its end
    let one = e.encode("hello, world!");
    let h = e.forward(&one, DEFAULT_CHUNK).unwrap();
    let want = flat(&ref_bert_typed(&g, &one, &vec![0; one.len()]));
    assert!(cosine(&h, &want) > 0.99999, "single text");
}

#[test]
fn a_wordpiece_pair_is_cut_to_the_training_length() {
    let _s = serial();
    let e = Encoder::from_gguf(build_bert_full(42, false, true, true, 2), false).unwrap();
    // the tiny model was trained for 16 tokens: 3 specials, so 13 of text, taken from the longer segment
    let ids = e.encode_pair("hello,", &"hello ".repeat(30)).unwrap();
    assert_eq!(ids.len(), 16);
    assert_eq!((ids[0], ids[15]), (2, 3));
    assert_eq!(ids.iter().filter(|&&i| i == 3).count(), 2);
    assert_eq!(&ids[..4], &[2, 5, 11, 3], "the short first text is whole");
    assert!(e.rank_ids(&ids, DEFAULT_CHUNK).unwrap().is_finite());
}

/// `BURITI_PLANT_A24_PAIR=1` (the second segment gets type row 0) must fail the pair test; it runs only when asked (it sets the
/// environment of the process).
#[test]
fn planted_a24_pair_type_defect_is_caught() {
    if std::env::var("BURITI_RUN_A24_PAIR_PLANT").is_err() {
        return;
    }
    std::env::set_var("BURITI_PLANT_A24_PAIR", "1");
    let r = std::panic::catch_unwind(a_wordpiece_pair_gets_token_type_one_after_the_first_sep);
    std::env::remove_var("BURITI_PLANT_A24_PAIR");
    assert!(r.is_err(), "planted defect was NOT caught");
}
