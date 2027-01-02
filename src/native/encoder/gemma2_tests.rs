//! Tests of EmbeddingGemma 2 (`gemma2.rs`, round a76): a naive f64 reference written from the llama.cpp b13683 graph
//! (`src/models/gemma-embedding2.cpp`), run on a tiny synthetic model built in memory (F32 weights for exactness, Q8_0 weights for the
//! int8 kernels).
//!
//! WHAT THIS DOES NOT PROVE: the reference was written by the author of the engine code, from the same reading of the same file, so a
//! misreading is repeated on both sides and passes. Only the real file against `llama-server --embedding` decides (see the report of
//! agent embg2 of round a76 for the commands).
//!
//! Planted defects: `BURITI_PLANT_A76_EMBG2=<1..12>` (read once per process), run from the built test executable with the filter
//! `encoder::gemma2::tests::a76_embg2_`; every id must make at least one of these tests fail. The list is in `gemma2.rs` (`g2_plant`).
//! Every test here needs the two shared changes of the round to be applied (the `gemma2` module lines of `encoder/mod.rs` and the
//! `gemma-embedding2` branch of `tokenizer.rs`).

use super::super::{supports, DEFAULT_CHUNK};
use super::*;
use crate::native::gguf::{Dtype, GgufBuilder};

// ------------------------------------------------------------------ the synthetic model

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
    /// A vector around `base` (norm weights near 1).
    fn vecf(&mut self, name: &str, n: usize, base: f32, amp: f32) {
        let bytes: Vec<u8> = (0..n).flat_map(|_| (base + self.rng.next() * amp).to_le_bytes()).collect();
        self.b.add_tensor(name, &[n], Dtype::F32, &bytes).unwrap();
    }
}

const D: usize = 32;
const FF: usize = 64;
/// width of the per-layer input (not the model width, so that a swapped shape cannot pass)
const NP: usize = 64;
/// width of the vector (the real file: 512 -> 768)
const NOUT: usize = 48;
const LAYERS: usize = 6;
const HEADS: usize = 4;
/// sliding layers: 2 KV heads of 8; the full layer: 1 KV head of 16 (the real file: 2 x 256 and 1 x 512)
const HD_SWA: usize = 8;
const HD_FULL: usize = 16;
const KV: [u64; LAYERS] = [2, 2, 2, 2, 2, 1];
const SLIDES: [bool; LAYERS] = [true, true, true, true, true, false];
/// window 4: a token sees two neighbours on each side in the sliding layers
const WINDOW: u64 = 4;

const BOS: u32 = 2;
const EOS: u32 = 1;
/// ids of the vocabulary below: 9 control tokens, 256 byte tokens, then the pieces
const T_SPACE: u32 = 265;
const T_A: u32 = 267;
const T_AB: u32 = 275;
const T_SP_A: u32 = 276;
const T_CD: u32 = 277;
const VOCAB: usize = 278;

/// A small Gemma 4 vocabulary (BPE with merges over UTF-8, `▁` for the space). `chat_tokens = false` renames the four turn and channel
/// tokens: an embedding file does not need them.
fn set_vocab(b: &mut Build, chat_tokens: bool, add_eos: bool) {
    let mut tokens: Vec<(String, u64)> = ["<pad>", "<eos>", "<bos>", "<unk>", "<mask>"].iter().map(|s| (s.to_string(), 3)).collect();
    let chat = if chat_tokens { ["<|turn>", "<turn|>", "<|channel>", "<channel|>"] } else { ["<unused0>", "<unused1>", "<unused2>", "<unused3>"] };
    tokens.extend(chat.iter().map(|s| (s.to_string(), 3)));
    for byte in 0..256 {
        tokens.push((format!("<0x{byte:02X}>"), 6));
    }
    for s in ["\u{2581}", "\n"] {
        tokens.push((s.to_string(), 1));
    }
    for c in 'a'..='h' {
        tokens.push((c.to_string(), 1));
    }
    for s in ["ab", "\u{2581}a", "cd"] {
        tokens.push((s.to_string(), 1));
    }
    assert_eq!(tokens.len(), VOCAB);
    b.s("tokenizer.ggml.model", "gemma4");
    b.b.set("tokenizer.ggml.tokens", Value::A(tokens.iter().map(|t| Value::S(t.0.clone())).collect()));
    b.b.set("tokenizer.ggml.scores", Value::A(tokens.iter().map(|_| Value::F(0.0)).collect()));
    b.b.set("tokenizer.ggml.token_type", Value::A(tokens.iter().map(|t| Value::U(t.1)).collect()));
    b.b.set("tokenizer.ggml.merges", Value::A(["a b", "\u{2581} a", "c d"].iter().map(|s| Value::S(s.to_string())).collect()));
    b.u("tokenizer.ggml.bos_token_id", u64::from(BOS));
    b.u("tokenizer.ggml.eos_token_id", u64::from(EOS));
    b.u("tokenizer.ggml.unknown_token_id", 3);
    b.u("tokenizer.ggml.padding_token_id", 0);
    // the real Gemma 4 files say false here and llama.cpp overrides it: the BOS must come anyway
    b.bo("tokenizer.ggml.add_bos_token", false);
    b.bo("tokenizer.ggml.add_eos_token", add_eos);
    b.bo("tokenizer.ggml.add_space_prefix", false);
}

/// A tiny `gemma-embedding2` file: 6 layers (5 sliding with a window of 4, the 6th full), the keys and tensor names of the real header.
/// `tweak` runs after the metadata is written and before the tensors: a test changes a key (or adds a tensor) there.
fn build_opts(seed: u64, q8: bool, chat_tokens: bool, add_eos: bool, tweak: impl FnOnce(&mut Build)) -> Gguf {
    let mut b = Build { b: GgufBuilder::with_capacity(1 << 20), rng: Rng(seed | 1), q8 };
    let a = ARCH;
    b.s("general.architecture", a);
    b.u(&format!("{a}.block_count"), LAYERS as u64);
    b.u(&format!("{a}.context_length"), 262144);
    b.u(&format!("{a}.embedding_length"), D as u64);
    b.u(&format!("{a}.feed_forward_length"), FF as u64);
    b.u(&format!("{a}.attention.head_count"), HEADS as u64);
    b.b.set(&format!("{a}.attention.head_count_kv"), Value::A(KV.iter().map(|&k| Value::U(k)).collect()));
    b.f(&format!("{a}.rope.freq_base"), 1_000_000.0);
    b.f(&format!("{a}.rope.freq_base_swa"), 10_000.0);
    b.f(&format!("{a}.attention.layer_norm_rms_epsilon"), 1e-6);
    b.u(&format!("{a}.attention.key_length"), HD_FULL as u64);
    b.u(&format!("{a}.attention.value_length"), HD_FULL as u64);
    b.u(&format!("{a}.attention.sliding_window"), WINDOW);
    b.u(&format!("{a}.attention.shared_kv_layers"), 0);
    b.u(&format!("{a}.embedding_length_per_layer_input"), NP as u64);
    b.b.set(&format!("{a}.attention.sliding_window_pattern"), Value::A(SLIDES.iter().map(|&s| Value::B(s)).collect()));
    b.u(&format!("{a}.attention.key_length_swa"), HD_SWA as u64);
    b.u(&format!("{a}.attention.value_length_swa"), HD_SWA as u64);
    b.u(&format!("{a}.rope.dimension_count"), HD_FULL as u64);
    b.u(&format!("{a}.rope.dimension_count_swa"), HD_SWA as u64);
    b.u(&format!("{a}.embedding_length_out"), NOUT as u64);
    b.bo(&format!("{a}.attention.causal"), false);
    b.u(&format!("{a}.pooling_type"), 1);
    set_vocab(&mut b, chat_tokens, add_eos);
    tweak(&mut b);
    b.mat("token_embd.weight", VOCAB, D, 0.6);
    b.mat("per_layer_model_proj.weight", NP * LAYERS, D, 0.3);
    b.vecf("per_layer_proj_norm.weight", NP, 1.0, 0.3);
    b.vecf("output_norm.weight", D, 1.0, 0.3);
    b.mat("output.weight", NOUT, D, 0.3);
    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}");
        let hd = if SLIDES[i] { HD_SWA } else { HD_FULL };
        let (qd, kd) = (HEADS * hd, KV[i] as usize * hd);
        b.vecf(&p("attn_norm.weight"), D, 1.0, 0.3);
        b.mat(&p("attn_q.weight"), qd, D, 0.3);
        b.mat(&p("attn_k.weight"), kd, D, 0.3);
        b.mat(&p("attn_v.weight"), kd, D, 0.3);
        b.vecf(&p("attn_q_norm.weight"), hd, 1.0, 0.3);
        b.vecf(&p("attn_k_norm.weight"), hd, 1.0, 0.3);
        b.mat(&p("attn_output.weight"), D, qd, 0.25);
        b.vecf(&p("post_attention_norm.weight"), D, 1.0, 0.3);
        b.vecf(&p("ffn_norm.weight"), D, 1.0, 0.3);
        b.mat(&p("ffn_gate.weight"), FF, D, 0.3);
        b.mat(&p("ffn_up.weight"), FF, D, 0.3);
        b.mat(&p("ffn_down.weight"), D, FF, 0.25);
        b.vecf(&p("post_ffw_norm.weight"), D, 1.0, 0.3);
        b.mat(&p("inp_gate.weight"), NP, D, 0.3);
        b.mat(&p("proj.weight"), D, NP, 0.25);
        b.vecf(&p("post_norm.weight"), D, 1.0, 0.3);
        b.vecf(&p("layer_output_scale.weight"), 1, 1.0, 0.3);
    }
    b.b.finish()
}

fn build(seed: u64, q8: bool) -> Gguf {
    build_opts(seed, q8, true, true, |_| {})
}

/// BOS, ten pieces, EOS: long enough for the window of 4 to cut something.
fn sample_ids() -> Vec<u32> {
    vec![BOS, T_A, T_AB, T_A + 3, T_SP_A, T_CD, T_A + 1, T_SPACE, T_A + 4, T_A + 2, T_A + 7, EOS]
}

// ------------------------------------------------------------------ the f64 reference (written from gemma-embedding2.cpp)

struct W64 {
    d: Vec<f64>,
    rows: usize,
    cols: usize,
}

/// Rows `[r0, r0 + n)` of a tensor as f64 (the weights dequantised, so the reference uses the same numbers as the engine).
fn rows64(g: &Gguf, name: &str, r0: usize, n: usize) -> W64 {
    let info = &g.tensors[name];
    let dtype = Gguf::dtype_of(info).unwrap();
    let cols = info.dims[0];
    let (be, bb) = dtype.block();
    let rb = cols / be * bb;
    let mut d = Vec::with_capacity(n * cols);
    let mut row = vec![0f32; cols];
    for r in r0..r0 + n {
        dequant_row(dtype, &g.mmap[info.offset + r * rb..info.offset + (r + 1) * rb], &mut row);
        d.extend(row.iter().map(|&x| f64::from(x)));
    }
    W64 { d, rows: n, cols }
}

fn w64(g: &Gguf, name: &str) -> W64 {
    let info = &g.tensors[name];
    rows64(g, name, 0, info.dims[1..].iter().product())
}

fn vec64(g: &Gguf, name: &str) -> Vec<f64> {
    w64(g, name).d
}

impl W64 {
    fn mul(&self, x: &[f64]) -> Vec<f64> {
        assert_eq!(x.len(), self.cols);
        (0..self.rows).map(|r| self.d[r * self.cols..(r + 1) * self.cols].iter().zip(x).map(|(a, b)| a * b).sum()).collect()
    }
}

/// `ggml_rms_norm` then the weight: `x / sqrt(mean(x^2) + eps) * w`.
fn rms64(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + eps).sqrt();
    x.iter().enumerate().map(|(i, v)| v * inv * w[i]).collect()
}

/// The tanh form of ggml's GELU.
fn gelu64(x: f64) -> f64 {
    0.5 * x * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (x + 0.044715 * x * x * x)).tanh())
}

/// RoPE, NeoX pairs `(j, j + half)` over the whole head, `theta^(-2j / head)`.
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

/// Attention with no scale on the scores; `allowed(i, j)` says which keys query `i` sees.
fn attn64(q: &[Vec<f64>], k: &[Vec<f64>], v: &[Vec<f64>], n_head: usize, n_kv: usize, hd: usize, allowed: &dyn Fn(usize, usize) -> bool) -> Vec<Vec<f64>> {
    let n = q.len();
    let group = n_head / n_kv;
    (0..n)
        .map(|i| {
            let mut out = vec![0.0; n_head * hd];
            for h in 0..n_head {
                let kvh = h / group;
                let js: Vec<usize> = (0..n).filter(|&j| allowed(i, j)).collect();
                let mut s: Vec<f64> = js.iter().map(|&j| (0..hd).map(|c| q[i][h * hd + c] * k[j][kvh * hd + c]).sum::<f64>()).collect();
                let m = s.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                let mut sum = 0.0;
                for x in s.iter_mut() {
                    *x = (*x - m).exp();
                    sum += *x;
                }
                for (idx, &j) in js.iter().enumerate() {
                    for c in 0..hd {
                        out[h * hd + c] += s[idx] / sum * v[j][kvh * hd + c];
                    }
                }
            }
            out
        })
        .collect()
}

/// Which features the reference applies: `REAL` is the model; the others exist to show that the comparison can tell each feature apart.
#[derive(Clone, Copy)]
struct Ref {
    window: bool,
    causal: bool,
    v_norm: bool,
    per_layer: bool,
    per_layer_from_input: bool,
    out_scale: bool,
}
const REAL: Ref = Ref { window: true, causal: false, v_norm: true, per_layer: true, per_layer_from_input: true, out_scale: true };

/// The projected final state of every token (n x n_out).
fn ref_states(g: &Gguf, ids: &[u32], o: Ref) -> Vec<Vec<f64>> {
    let u = |k: &str| g.meta[&format!("{ARCH}.{k}")].as_u64().unwrap() as usize;
    let f = |k: &str| g.meta[&format!("{ARCH}.{k}")].as_f64().unwrap();
    let (n_layer, d, nh, np) = (u("block_count"), u("embedding_length"), u("attention.head_count"), u("embedding_length_per_layer_input"));
    let (hd_full, hd_swa, n_swa) = (u("attention.key_length"), u("attention.key_length_swa"), u("attention.sliding_window"));
    let kvs: Vec<usize> = g.meta[&format!("{ARCH}.attention.head_count_kv")].map_arr(|v| v.as_u64().unwrap() as usize).unwrap();
    let local: Vec<bool> = g.meta[&format!("{ARCH}.attention.sliding_window_pattern")].map_arr(|v| v.as_bool().unwrap()).unwrap();
    let eps = f("attention.layer_norm_rms_epsilon");
    let (th_full, th_swa) = (f("rope.freq_base"), f("rope.freq_base_swa"));
    let sqrt_d = (d as f64).sqrt();
    // inpL = tok_embd * sqrt(n_embd); one row at a time (the real table has 262144 rows)
    let x0: Vec<Vec<f64>> = ids.iter().map(|&id| rows64(g, "token_embd.weight", id as usize, 1).d.iter().map(|v| v * sqrt_d).collect()).collect();
    let pl_norm = vec64(g, "per_layer_proj_norm.weight");
    let ones_full = vec![1.0; hd_full.max(hd_swa)];
    let half = (n_swa / 2) as i64;
    let mut x = x0.clone();
    for l in 0..n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        let (hd, theta) = if local[l] { (hd_swa, th_swa) } else { (hd_full, th_full) };
        let nkv = kvs[l];
        let proj = |x: &[Vec<f64>], name: &str| -> Vec<Vec<f64>> {
            let w = w64(g, &p(&format!("{name}.weight")));
            x.iter().map(|r| w.mul(r)).collect()
        };
        // attention
        let an = vec64(g, &p("attn_norm.weight"));
        let xn: Vec<Vec<f64>> = x.iter().map(|r| rms64(r, &an, eps)).collect();
        let (mut q, mut k, mut v) = (proj(&xn, "attn_q"), proj(&xn, "attn_k"), proj(&xn, "attn_v"));
        let (qn, kn) = (vec64(g, &p("attn_q_norm.weight")), vec64(g, &p("attn_k_norm.weight")));
        for (rows, w) in [(&mut q, &qn), (&mut k, &kn)] {
            for (i, r) in rows.iter_mut().enumerate() {
                for h in r.chunks_mut(hd) {
                    let mut t = rms64(h, w, eps);
                    rope64(&mut t, i, theta);
                    h.copy_from_slice(&t);
                }
            }
        }
        if o.v_norm {
            for r in v.iter_mut() {
                for h in r.chunks_mut(hd) {
                    let t = rms64(h, &ones_full[..hd], eps);
                    h.copy_from_slice(&t);
                }
            }
        }
        let slides = local[l] && o.window;
        let allowed = |i: usize, j: usize| (!slides || (i as i64 - j as i64).abs() <= half) && (!o.causal || j <= i);
        let ctx = attn64(&q, &k, &v, nh, nkv, hd, &allowed);
        let ao = proj(&ctx, "attn_output");
        let pan = vec64(g, &p("post_attention_norm.weight"));
        let attn_out: Vec<Vec<f64>> = ao.iter().zip(&x).map(|(a, x)| rms64(a, &pan, eps).iter().zip(x).map(|(a, b)| a + b).collect()).collect();
        // feed-forward: gelu(gate) * up, down, post norm, residual
        let fnw = vec64(g, &p("ffn_norm.weight"));
        let xn2: Vec<Vec<f64>> = attn_out.iter().map(|r| rms64(r, &fnw, eps)).collect();
        let (gt, up) = (proj(&xn2, "ffn_gate"), proj(&xn2, "ffn_up"));
        let hid: Vec<Vec<f64>> = gt.iter().zip(&up).map(|(a, b)| a.iter().zip(b).map(|(x, y)| gelu64(*x) * y).collect()).collect();
        let dn = proj(&hid, "ffn_down");
        let pfn = vec64(g, &p("post_ffw_norm.weight"));
        let mut y: Vec<Vec<f64>> = dn.iter().zip(&attn_out).map(|(o, s)| rms64(o, &pfn, eps).iter().zip(s).map(|(a, b)| a + b).collect()).collect();
        // per-layer branch
        if o.per_layer {
            let slice = rows64(g, "per_layer_model_proj.weight", l * np, np);
            let (ig, pj, pno) = (w64(g, &p("inp_gate.weight")), w64(g, &p("proj.weight")), vec64(g, &p("post_norm.weight")));
            let src: Vec<Vec<f64>> = if o.per_layer_from_input { x0.clone() } else { y.clone() };
            y = y
                .iter()
                .zip(&src)
                .map(|(yr, s)| {
                    let scaled: Vec<f64> = slice.mul(s).iter().map(|t| t / sqrt_d).collect();
                    let ple = rms64(&scaled, &pl_norm, eps);
                    let t: Vec<f64> = ig.mul(yr).iter().zip(&ple).map(|(a, b)| gelu64(*a) * b).collect();
                    rms64(&pj.mul(&t), &pno, eps).iter().zip(yr).map(|(a, b)| a + b).collect()
                })
                .collect();
        }
        let s = if o.out_scale { vec64(g, &p("layer_output_scale.weight"))[0] } else { 1.0 };
        x = y.into_iter().map(|r| r.into_iter().map(|t| t * s).collect()).collect();
    }
    let on = vec64(g, "output_norm.weight");
    let op = w64(g, "output.weight");
    x.iter().map(|r| op.mul(&rms64(r, &on, eps))).collect()
}

/// The vector: the mean of the projected rows (not normalised).
fn ref_vector(g: &Gguf, ids: &[u32], o: Ref) -> Vec<f64> {
    let h = ref_states(g, ids, o);
    let d = h[0].len();
    (0..d).map(|j| h.iter().map(|r| r[j]).sum::<f64>() / h.len() as f64).collect()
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

fn same_bits(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

// ------------------------------------------------------------------ the tests

#[test]
fn a76_embg2_f32_matches_the_f64_reference() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let g = build(1, false);
    assert_eq!(supports(&g), Ok(ARCH));
    let e = Encoder::from_gguf(build(1, false), false).unwrap();
    assert!(matches!(e.output, Output::Pooled(Pooling::Mean)));
    assert_eq!((e.cfg.n_layer, e.cfg.n_embd, e.cfg.n_swa), (LAYERS, D, WINDOW as usize));
    let ids = sample_ids();
    let got = e.forward(&ids, DEFAULT_CHUNK).unwrap();
    assert_eq!(got.len(), ids.len() * NOUT, "one projected row of {NOUT} per token");
    let err = rel_err(&got, &flat(&ref_states(&g, &ids, REAL)));
    assert!(err < 1e-3, "projected states: relative error {err} (limit 1e-3)");
    let v = e.embed_ids(&ids, DEFAULT_CHUNK).unwrap();
    assert_eq!(v.len(), NOUT);
    let err = rel_err(&v, &ref_vector(&g, &ids, REAL));
    assert!(err < 2e-3, "pooled vector: relative error {err} (limit 2e-3)");
    // a short text too: three tokens, every one inside every window
    let short = [BOS, T_AB, EOS];
    let err = rel_err(&e.forward(&short, DEFAULT_CHUNK).unwrap(), &flat(&ref_states(&g, &short, REAL)));
    assert!(err < 1e-3, "three tokens: relative error {err}");
}

#[test]
fn a76_embg2_q8_is_close_to_the_f64_reference() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let g = build(2, true);
    let e = Encoder::from_gguf(build(2, true), false).unwrap();
    let ids = sample_ids();
    let c = cosine(&e.embed_ids(&ids, DEFAULT_CHUNK).unwrap(), &ref_vector(&g, &ids, REAL));
    assert!(c > 0.99, "cosine {c}");
}

/// Not a test of the engine: it shows that the reference (and so the comparison above) can tell each feature apart.
#[test]
fn a76_embg2_the_reference_sees_every_feature() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let g = build(3, false);
    let ids = sample_ids();
    let base = flat(&ref_states(&g, &ids, REAL));
    let dist = |o: Ref| {
        let other = flat(&ref_states(&g, &ids, o));
        let scale = base.iter().fold(0f64, |m, x| m.max(x.abs()));
        base.iter().zip(&other).fold(0f64, |m, (x, y)| m.max((x - y).abs())) / scale
    };
    for (name, o) in [
        ("no window", Ref { window: false, ..REAL }),
        ("causal", Ref { causal: true, ..REAL }),
        ("no V norm", Ref { v_norm: false, ..REAL }),
        ("no per-layer branch", Ref { per_layer: false, ..REAL }),
        ("per-layer input from the current state", Ref { per_layer_from_input: false, ..REAL }),
        ("no output scale", Ref { out_scale: false, ..REAL }),
    ] {
        let d = dist(o);
        assert!(d > 1e-2, "{name} gives the same result as the real model ({d}): the comparison would not see the feature");
    }
}

#[test]
fn a76_embg2_the_number_of_tokens_per_call_never_changes_a_bit() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    for (q8, repack) in [(false, false), (true, false), (true, true)] {
        let e = Encoder::from_gguf(build(4, q8), repack).unwrap();
        let ids = sample_ids();
        let a = e.forward(&ids, ids.len()).unwrap();
        for c in [1usize, 2, 3, 5, 64] {
            assert!(same_bits(&a, &e.forward(&ids, c).unwrap()), "chunk {c} changed the bits of the result (q8 {q8}, repack {repack})");
        }
    }
}

/// An encoder keeps nothing between texts: the same text gives the same bits whatever ran before, and four texts embedded at the same
/// time in four threads (each with its own number of tokens per call) give the bits of the texts embedded one after the other.
#[test]
fn a76_embg2_texts_do_not_depend_on_each_other_and_threads_agree() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let e = std::sync::Arc::new(Encoder::from_gguf(build(5, true), false).unwrap());
    let sets: Vec<Vec<u32>> = vec![vec![BOS, T_AB, EOS], sample_ids(), vec![BOS, T_CD, T_SP_A, T_A + 5, T_SPACE, T_AB, EOS], vec![BOS, T_A, T_A, T_A, T_A, T_A, T_A, T_A, T_A + 1, EOS]];
    let want: Vec<Vec<f32>> = sets.iter().map(|s| e.embed_ids(s, DEFAULT_CHUNK).unwrap()).collect();
    for (s, w) in sets.iter().zip(&want).rev() {
        assert!(same_bits(&e.embed_ids(s, DEFAULT_CHUNK).unwrap(), w), "a text changed after other texts ran");
    }
    let handles: Vec<_> = (0..sets.len())
        .map(|t| {
            let (e, s) = (e.clone(), sets[t].clone());
            std::thread::spawn(move || (0..3).map(|_| e.embed_ids(&s, 1 + t).unwrap()).collect::<Vec<_>>())
        })
        .collect();
    for (t, h) in handles.into_iter().enumerate() {
        for (round, got) in h.join().unwrap().iter().enumerate() {
            assert!(same_bits(got, &want[t]), "text {t}, round {round}: the vector differs when four texts run at the same time");
        }
    }
    // different texts do give different vectors (the comparison above is not comparing constants)
    assert!(!same_bits(&want[0], &want[1]));
}

#[test]
fn a76_embg2_repacked_weights_stay_close() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let plain = Encoder::from_gguf(build(6, true), false).unwrap();
    let packed = Encoder::from_gguf(build(6, true), true).unwrap();
    let ids = sample_ids();
    let (a, b) = (plain.embed_ids(&ids, DEFAULT_CHUNK).unwrap(), packed.embed_ids(&ids, DEFAULT_CHUNK).unwrap());
    let c = cosine(&a, &b.iter().map(|&x| f64::from(x)).collect::<Vec<_>>());
    assert!(c > 0.9999, "cosine between the plain and the repacked layout: {c}");
}

#[test]
fn a76_embg2_tokens_get_the_bos_always_and_the_eos_when_the_file_asks() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    // the file says add_bos_token = false: llama.cpp b13683 adds the BOS for the Gemma 4 tokenizer anyway
    let e = Encoder::from_gguf(build(7, false), false).unwrap();
    assert_eq!(e.encode("ab a"), vec![BOS, T_AB, T_SP_A, EOS]);
    assert_eq!(e.encode("cd"), vec![BOS, T_CD, EOS]);
    let no_eos = Encoder::from_gguf(build_opts(7, false, true, false, |_| {}), false).unwrap();
    assert_eq!(no_eos.encode("ab a"), vec![BOS, T_AB, T_SP_A]);
    // a control token typed in a text stays text: it is never the token
    let typed = e.encode("<eos>");
    assert_eq!((typed[0], *typed.last().unwrap()), (BOS, EOS));
    assert!(!typed[1..typed.len() - 1].contains(&EOS), "the typed <eos> became the token: {typed:?}");
}

#[test]
fn a76_embg2_a_vocabulary_without_chat_tokens_still_loads() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let e = Encoder::from_gguf(build_opts(8, false, false, true, |_| {}), false).unwrap();
    assert_eq!(e.encode("ab"), vec![BOS, T_AB, EOS]);
    let g = build_opts(8, false, false, true, |_| {});
    let ids = sample_ids();
    let err = rel_err(&e.forward(&ids, DEFAULT_CHUNK).unwrap(), &flat(&ref_states(&g, &ids, REAL)));
    assert!(err < 1e-3, "relative error {err}");
}

#[test]
fn a76_embg2_the_vector_has_the_output_width_and_long_inputs_are_refused() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let e = Encoder::from_gguf(build(9, false), false).unwrap();
    assert_eq!(e.out_dim(), NOUT);
    // x, xn, o, the kept input (4 x 32), q and ctx (2 x 4 x 16), k and v (2 x 16), gate and up (2 x 64), the per-layer pair (2 x 64), the output row (48)
    assert_eq!(e.act_f32_per_token(), 4 * D + 2 * HEADS * HD_FULL + 2 * 16 + 2 * FF + 2 * NP + NOUT);
    assert_eq!(e.act_f32_per_token(), 592);
    // the header says 262144; the card says 8192 tokens
    assert_eq!(e.cfg.n_ctx_train, CARD_CONTEXT);
    assert!(e.forward(&vec![T_A; CARD_CONTEXT + 1], DEFAULT_CHUNK).is_err());
    assert!(e.forward(&[], DEFAULT_CHUNK).is_err());
    assert!(e.forward(&[VOCAB as u32], DEFAULT_CHUNK).is_err());
    assert!(e.encode_pair("a", "b").is_err(), "not a cross-encoder");
    assert!(e.rank_ids(&sample_ids(), DEFAULT_CHUNK).is_err());
}

#[test]
fn a76_embg2_files_of_another_shape_are_refused_with_the_reason() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let a = ARCH;
    let load = |tweak: &dyn Fn(&mut Build)| Encoder::from_gguf(build_opts(10, false, true, true, |b| tweak(b)), false).err().unwrap_or_else(|| "LOADED".to_string());
    let cases: Vec<(&str, Box<dyn Fn(&mut Build)>, &str)> = vec![
        ("value length", Box::new(move |b: &mut Build| b.u(&format!("{a}.attention.value_length"), 8)), "differs from the key length"),
        ("sliding value length", Box::new(move |b: &mut Build| b.u(&format!("{a}.attention.value_length_swa"), 16)), "differs from the key length"),
        ("partial rotation", Box::new(move |b: &mut Build| b.u(&format!("{a}.rope.dimension_count"), 8)), "differs from the head dimension"),
        ("CLS pooling", Box::new(move |b: &mut Build| b.u(&format!("{a}.pooling_type"), 2)), "pooling type 2"),
        ("causal", Box::new(move |b: &mut Build| b.bo(&format!("{a}.attention.causal"), true)), "causal"),
        ("output width", Box::new(move |b: &mut Build| b.u(&format!("{a}.embedding_length_out"), 40)), "output.weight"),
        ("KV heads that do not divide the heads", Box::new(move |b: &mut Build| b.b.set(&format!("{a}.attention.head_count_kv"), Value::A([2u64, 2, 2, 2, 2, 3].iter().map(|&k| Value::U(k)).collect()))), "head_count"),
        ("too few KV head counts", Box::new(move |b: &mut Build| b.b.set(&format!("{a}.attention.head_count_kv"), Value::A([2u64, 2, 2].iter().map(|&k| Value::U(k)).collect()))), "head_count_kv"),
        ("too few layer kinds", Box::new(move |b: &mut Build| b.b.set(&format!("{a}.attention.sliding_window_pattern"), Value::A(vec![Value::B(true); 3]))), "sliding_window_pattern"),
        ("no per-layer width", Box::new(move |b: &mut Build| b.u(&format!("{a}.embedding_length_per_layer_input"), 0)), "inconsistent hyperparameters"),
        ("a layer kind of the other shape", Box::new(move |b: &mut Build| b.b.set(&format!("{a}.attention.sliding_window_pattern"), Value::A(vec![Value::B(false); LAYERS]))), "attn_q.weight"),
        ("RoPE factors", Box::new(|b: &mut Build| b.vecf("rope_freqs.weight", 8, 1.0, 0.1)), "rope_freqs"),
    ];
    for (name, tweak, want) in &cases {
        let msg = load(&**tweak);
        assert!(msg.contains(*want), "{name}: expected a refusal with `{want}`, got `{msg}`");
    }
    // the untouched file does load
    assert_eq!(load(&|_: &mut Build| {}), "LOADED");
}

/// The layer kinds may come as a number (`il % p < p - 1`) or be absent (6, as llama.cpp `load_swa_pattern(ml, 6)`): same model.
#[test]
fn a76_embg2_the_layer_kinds_follow_a_pattern_number_too() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let a = ARCH;
    let ids = sample_ids();
    let want = Encoder::from_gguf(build(11, false), false).unwrap().forward(&ids, DEFAULT_CHUNK).unwrap();
    let by_number = Encoder::from_gguf(build_opts(11, false, true, true, |b| b.u(&format!("{a}.attention.sliding_window_pattern"), 6)), false).unwrap();
    assert!(same_bits(&want, &by_number.forward(&ids, DEFAULT_CHUNK).unwrap()));
    let by_words = Encoder::from_gguf(build_opts(11, false, true, true, |b| b.b.set(&format!("{a}.attention.sliding_window_pattern"), Value::A(SLIDES.iter().map(|&s| Value::S(s.to_string())).collect()))), false).unwrap();
    assert!(same_bits(&want, &by_words.forward(&ids, DEFAULT_CHUNK).unwrap()));
}

// ------------------------------------------------------------------ the real file (ignored: the lead runs it, one job at a time)

/// One line per stage, written to the disk BEFORE the stage (`BURITI_TEST_MARKS=<file>`), so that a frozen machine says where it stopped.
fn mark(step: &str) {
    if let Ok(p) = std::env::var("BURITI_TEST_MARKS") {
        use std::io::Write;
        if let Ok(mut f) = std::fs::OpenOptions::new().create(true).append(true).open(&p) {
            let _ = writeln!(f, "{step}");
            let _ = f.sync_all();
        }
    }
    eprintln!("[embg2] {step}");
}

/// `BURITI_TEST_EMBG2=<embeddinggemma-2-Q8_0.gguf> [BURITI_TEST_MARKS=<file>] <test exe> a76_embg2_real_file --ignored --nocapture`.
/// The header the survey read, the token framing, three vectors (a question, a passage that answers it and one that does not) and the
/// engine against the f64 reference of this file on the question. It does NOT compare with llama.cpp: `dump_encoder` and
/// `tools/encoder-compare.js` do that.
#[test]
#[ignore]
fn a76_embg2_real_file() {
    let _serial = super::super::tests::serial(); // `Encoder::mm` honours the process-wide planted defects of `encoder/tests.rs`
    let path = std::env::var("BURITI_TEST_EMBG2").expect("set BURITI_TEST_EMBG2 to the GGUF file");
    mark("open");
    let e = Encoder::load(std::path::Path::new(&path), false).expect("load the model");
    assert_eq!((e.cfg.n_layer, e.cfg.n_embd, e.cfg.n_ff, e.cfg.n_swa, e.out_dim(), e.cfg.n_ctx_train), (24, 512, 2048, 1024, 768, CARD_CONTEXT));
    let Layers::Gemma2(m) = &e.layers else { panic!("not the EmbeddingGemma 2 layer list") };
    let kinds: Vec<(bool, usize, usize, usize)> = m.layers.iter().map(|l| (l.local, l.n_head, l.n_kv, l.hd)).collect();
    for (il, k) in kinds.iter().enumerate() {
        assert_eq!(*k, if il % 6 < 5 { (true, 4, 2, 256) } else { (false, 4, 1, 512) }, "layer {il}");
    }
    eprintln!("[embg2] working memory per token: {} f32", e.act_f32_per_token());
    let texts = ["task: search result | query: capital of Brazil", "title: none | text: Brasilia is the capital of Brazil.", "title: none | text: Mitochondria produce energy in the cell."];
    let mut vecs = Vec::new();
    for t in texts {
        mark(&format!("encode: {t}"));
        let ids = e.encode(t);
        eprintln!("[embg2] ids: {ids:?}");
        mark(&format!("embed: {} tokens", ids.len()));
        let t0 = std::time::Instant::now();
        let mut v = e.embed_ids(&ids, DEFAULT_CHUNK).unwrap();
        eprintln!("[embg2] {} tokens in {:.2} s", ids.len(), t0.elapsed().as_secs_f32());
        assert!(v.len() == 768 && v.iter().all(|x| x.is_finite()));
        crate::embeddings::l2_normalize(&mut v).unwrap();
        vecs.push(v);
    }
    let dot = |a: &[f32], b: &[f32]| a.iter().zip(b).map(|(x, y)| x * y).sum::<f32>();
    let (near, far) = (dot(&vecs[0], &vecs[1]), dot(&vecs[0], &vecs[2]));
    eprintln!("[embg2] similarity: the passage that answers {near}, the other {far}");
    mark("f64 reference of the question (24 layers, one tensor at a time: slow)");
    let g = Gguf::open(std::path::Path::new(&path)).unwrap();
    let ids = e.encode(texts[0]);
    let want = ref_vector(&g, &ids, REAL);
    let got = e.embed_ids(&ids, DEFAULT_CHUNK).unwrap();
    let c = cosine(&got, &want);
    eprintln!("[embg2] cosine of the engine against the f64 reference of the same reading: {c}");
    mark("done");
    assert!(c > 0.999, "cosine {c}");
    assert!(near > far + 0.02, "the passage that answers the question is not closer: {near} against {far}");
}
