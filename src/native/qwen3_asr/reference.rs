//! The same calculation written a second time in f64, plainly, from the upstream sources and not from `mel.rs` or `encoder.rs`:
//! - the sound: `fill_mel_filterbank_matrix` (lines 58 to 140) and `mtmd_audio_preprocessor_qwen3a::process` (lines 605 to 705) of
//!   `tools/mtmd/mtmd-audio.cpp`, llama.cpp b13683;
//! - the encoder: `Qwen3ASRAudioEncoder.forward` (lines 673 to 748) and `_get_feat_extract_output_lengths` (lines 309 to 318) of
//!   `modeling_qwen3_asr.py`, QwenLM/Qwen3-ASR commit 7c6daf77a2421100f5fb066495372c00129d39ff, with the completion of the last
//!   chunk to 100 frames always done, as llama.cpp does (the Python code completes only to the longest chunk of the clip).
//!
//! And the synthetic files the tests run on.

use std::{collections::BTreeMap, f64::consts::PI};

use crate::{
    hfmodel::testkit::{f32_bytes, rand_f32},
    native::gguf::{Dtype, Gguf, GgufBuilder, Value},
};

pub type M = Vec<Vec<f64>>;

pub const N_MEL: usize = 16;
pub const CH: usize = 4;
pub const D: usize = 8;
pub const HEADS: usize = 2;
pub const FF: usize = 16;
pub const LAYERS: usize = 2;
/// Width of the synthetic text model.
pub const LN: usize = 32;
const POSITIONS: usize = 15;

fn erf(x: f64) -> f64 {
    if x.abs() > 6.0 {
        return x.signum();
    }
    // 2/sqrt(pi) e^(-x^2) sum 2^n x^(2n+1) / (2n+1)!!: all terms of one sign
    let mut term = x;
    let mut sum = x;
    for n in 1..200 {
        term *= 2.0 * x * x / (2 * n + 1) as f64;
        sum += term;
    }
    2.0 / PI.sqrt() * (-x * x).exp() * sum
}

pub fn gelu(x: f64) -> f64 {
    0.5 * x * (1.0 + erf(x / 2f64.sqrt()))
}

pub fn log_mel(x: &[f32], n_mel: usize) -> M {
    let n = x.len();
    let mut padded: Vec<f64> = (1..=200).rev().map(|i| f64::from(x[i])).collect();
    padded.extend(x.iter().map(|v| f64::from(*v)));
    padded.extend((0..200).map(|i| f64::from(x[n - 2 - i])));
    let to_mel = |f: f64| if f < 1000.0 { f * 0.015 } else { 15.0 + (f / 1000.0).ln() / (6.4f64.ln() / 27.0) };
    let to_hz = |m: f64| if m < 15.0 { m / 0.015 } else { 1000.0 * ((m - 15.0) * (6.4f64.ln() / 27.0)).exp() };
    let edges: Vec<f64> = (0..n_mel + 2).map(|i| to_hz(to_mel(8000.0) * i as f64 / (n_mel + 1) as f64)).collect();
    let frames = n / 160;
    let mut out = vec![vec![0f64; frames]; n_mel];
    for t in 0..frames {
        let y: Vec<f64> = (0..400).map(|j| padded[t * 160 + j] * 0.5 * (1.0 - (2.0 * PI * j as f64 / 400.0).cos())).collect();
        let power: Vec<f64> = (0..201)
            .map(|k| {
                let a = |j: usize| 2.0 * PI * (k * j % 400) as f64 / 400.0;
                let re: f64 = y.iter().enumerate().map(|(j, v)| v * a(j).cos()).sum();
                let im: f64 = y.iter().enumerate().map(|(j, v)| v * a(j).sin()).sum();
                re * re + im * im
            })
            .collect();
        for (m, row) in out.iter_mut().enumerate() {
            let (l, c, r) = (edges[m], edges[m + 1], edges[m + 2]);
            let e: f64 = (0..201).map(|k| (((k as f64 * 40.0 - l) / (c - l)).min((r - k as f64 * 40.0) / (r - c))).max(0.0) * 2.0 / (r - l) * power[k]).sum();
            row[t] = e.max(1e-10).log10();
        }
    }
    let top = out.iter().flatten().copied().fold(f64::NEG_INFINITY, f64::max);
    out.iter_mut().flatten().for_each(|v| *v = (v.max(top - 8.0) + 4.0) / 4.0);
    out
}

/// The tensors of a small projector: name, shape in the order of GGUF, values.
pub struct Kit(pub BTreeMap<String, (Vec<usize>, Vec<f32>)>);

impl Kit {
    pub fn new(seed: u64) -> Kit {
        let mut k = Kit(BTreeMap::new());
        let mut n = seed * 1000;
        let mut put = |name: String, dims: &[usize], base: f32, amp: f32| {
            n += 1;
            let v = rand_f32(n, dims.iter().product(), amp).iter().map(|x| base + x).collect();
            k.0.insert(name, (dims.to_vec(), v));
        };
        let lin = |put: &mut dyn FnMut(String, &[usize], f32, f32), name: &str, rows: usize, cols: usize| {
            put(format!("{name}.weight"), &[cols, rows], 0.0, 1.5 / (cols as f32).sqrt());
            put(format!("{name}.bias"), &[rows], 0.0, 0.2);
        };
        for (i, inputs) in [(1, 1), (2, CH), (3, CH)] {
            put(format!("a.conv2d.{i}.weight"), &[3, 3, inputs, CH], 0.0, 1.5 / (9.0 * inputs as f32).sqrt());
            put(format!("a.conv2d.{i}.bias"), &[1, 1, CH], 0.0, 0.2);
        }
        put("a.conv_out.weight".into(), &[CH * N_MEL / 8, D], 0.0, 1.0);
        put("a.position_embd.weight".into(), &[D, POSITIONS], 0.0, 1.0);
        for i in 0..LAYERS {
            for l in ["ln1", "ln2"] {
                put(format!("a.blk.{i}.{l}.weight"), &[D], 1.0, 0.2);
                put(format!("a.blk.{i}.{l}.bias"), &[D], 0.0, 0.2);
            }
            for l in ["attn_q", "attn_k", "attn_v", "attn_out"] {
                lin(&mut put, &format!("a.blk.{i}.{l}"), D, D);
            }
            lin(&mut put, &format!("a.blk.{i}.ffn_up"), FF, D);
            lin(&mut put, &format!("a.blk.{i}.ffn_down"), D, FF);
        }
        put("a.post_ln.weight".into(), &[D], 1.0, 0.2);
        put("a.post_ln.bias".into(), &[D], 0.0, 0.2);
        lin(&mut put, "mm.a.mlp.1", D, D);
        lin(&mut put, "mm.a.mlp.2", LN, D);
        k
    }

    pub fn gguf(&self) -> Gguf {
        let mut b = GgufBuilder::with_capacity(0);
        for (k, v) in [
            ("general.architecture", Value::S("clip".into())),
            ("clip.has_audio_encoder", Value::B(true)),
            ("clip.audio.projector_type", Value::S("qwen3a".into())),
            ("clip.audio.projection_dim", Value::U(LN as u64)),
            ("clip.audio.embedding_length", Value::U(D as u64)),
            ("clip.audio.feed_forward_length", Value::U(FF as u64)),
            ("clip.audio.block_count", Value::U(LAYERS as u64)),
            ("clip.audio.attention.head_count", Value::U(HEADS as u64)),
            ("clip.audio.num_mel_bins", Value::U(N_MEL as u64)),
            ("clip.audio.attention.layer_norm_epsilon", Value::F(1e-5)),
        ] {
            b.set(k, v);
        }
        for (name, (dims, v)) in &self.0 {
            b.add_tensor(name, dims, Dtype::F32, &f32_bytes(v)).unwrap();
        }
        b.finish()
    }

    fn lin(&self, name: &str, x: &M) -> M {
        let w = &self.0[&format!("{name}.weight")];
        let b = self.0.get(&format!("{name}.bias"));
        let (cols, rows) = (w.0[0], w.0[1]);
        x.iter().map(|r| (0..rows).map(|o| (0..cols).map(|i| f64::from(w.1[o * cols + i]) * r[i]).sum::<f64>() + b.map_or(0.0, |b| f64::from(b.1[o]))).collect()).collect()
    }

    fn norm(&self, name: &str, x: &M) -> M {
        let (w, b) = (&self.0[&format!("{name}.weight")].1, &self.0[&format!("{name}.bias")].1);
        x.iter()
            .map(|r| {
                let mean = r.iter().sum::<f64>() / r.len() as f64;
                let var = r.iter().map(|v| (v - mean) * (v - mean)).sum::<f64>() / r.len() as f64;
                r.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * f64::from(w[i]) + f64::from(b[i])).collect()
            })
            .collect()
    }

    /// `F.gelu(nn.Conv2d(.., 3, 2, padding=1)(x))`, `x[channel][band][time]`.
    fn conv(&self, i: usize, x: &[M]) -> Vec<M> {
        let (dims, w) = &self.0[&format!("a.conv2d.{i}.weight")];
        let b = &self.0[&format!("a.conv2d.{i}.bias")].1;
        let (h, t) = (x[0].len() as isize, x[0][0].len() as isize);
        let at = |c: usize, y: isize, z: isize| if y < 0 || z < 0 || y >= h || z >= t { 0.0 } else { x[c][y as usize][z as usize] };
        (0..dims[3])
            .map(|o| {
                (0..(h + 1) / 2)
                    .map(|y| {
                        (0..(t + 1) / 2)
                            .map(|z| {
                                let mut s = f64::from(b[o]);
                                for c in 0..dims[2] {
                                    for ky in 0..3 {
                                        for kz in 0..3 {
                                            s += f64::from(w[((o * dims[2] + c) * 3 + ky) * 3 + kz]) * at(c, 2 * y + ky as isize - 1, 2 * z + kz as isize - 1);
                                        }
                                    }
                                }
                                gelu(s)
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect()
    }

    /// `mel[band][time]` to the vectors of the text model.
    pub fn encode(&self, mel: &M) -> M {
        let frames = mel[0].len();
        let pos = &self.0["a.position_embd.weight"].1;
        let mut hidden: M = Vec::new();
        for from in (0..frames).step_by(100) {
            let len = (frames - from).min(100);
            let chunk: M = mel.iter().map(|r| (0..100).map(|t| if t < len { r[from + t] } else { 0.0 }).collect()).collect();
            let y = self.conv(3, &self.conv(2, &self.conv(1, &[chunk])));
            let (f, t) = (y[0].len(), y[0][0].len());
            let flat: M = (0..t).map(|z| (0..CH * f).map(|i| y[i / f][i % f][z]).collect()).collect();
            let lengths = |n: usize| ((n as isize - 1).div_euclid(2) + 1) as usize;
            let kept = lengths(lengths(lengths(len)));
            for (z, row) in self.lin("a.conv_out", &flat).into_iter().enumerate().take(kept) {
                hidden.push(row.iter().enumerate().map(|(i, v)| v + f64::from(pos[z * D + i])).collect());
            }
        }
        // `window_aftercnn` = 13 * (800 / 100)
        let mut out = Vec::new();
        for window in hidden.chunks(104) {
            let mut x: M = window.to_vec();
            for i in 0..LAYERS {
                let y = self.norm(&format!("a.blk.{i}.ln1"), &x);
                let part = |p: &str| self.lin(&format!("a.blk.{i}.attn_{p}"), &y);
                let (q, k, v) = (part("q"), part("k"), part("v"));
                let hd = D / HEADS;
                let att: M = (0..y.len())
                    .map(|a| {
                        (0..HEADS)
                            .flat_map(|h| {
                                let r = h * hd..(h + 1) * hd;
                                let s: Vec<f64> = k.iter().map(|kr| (r.clone().map(|j| q[a][j] * kr[j]).sum::<f64>() / (hd as f64).sqrt()).exp()).collect();
                                let z: f64 = s.iter().sum();
                                let v = &v;
                                r.map(move |j| s.iter().zip(v).map(|(s, vr)| s * vr[j]).sum::<f64>() / z).collect::<Vec<f64>>()
                            })
                            .collect()
                    })
                    .collect();
                add(&mut x, &self.lin(&format!("a.blk.{i}.attn_out"), &att));
                let mut y = self.lin(&format!("a.blk.{i}.ffn_up"), &self.norm(&format!("a.blk.{i}.ln2"), &x));
                y.iter_mut().flatten().for_each(|v| *v = gelu(*v));
                add(&mut x, &self.lin(&format!("a.blk.{i}.ffn_down"), &y));
            }
            let mut y = self.lin("mm.a.mlp.1", &self.norm("a.post_ln", &x));
            y.iter_mut().flatten().for_each(|v| *v = gelu(*v));
            out.extend(self.lin("mm.a.mlp.2", &y));
        }
        out
    }
}

fn add(x: &mut M, y: &M) {
    x.iter_mut().flatten().zip(y.iter().flatten()).for_each(|(a, b)| *a += b);
}

// ---------------------------------------------------------------- the text model

const LAST: u32 = 269;
/// The tokens after the 256 bytes, with their types in the GGUF.
const SPECIAL: [(&str, i64); 10] = [("<|vision_start|>", 3), ("<|image_pad|>", 3), ("<|vision_end|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<|audio_start|>", 3), ("<|audio_end|>", 3), ("<|audio_pad|>", 3), ("<|endoftext|>", 3), ("<asr_text>", 4)];
/// Whole words that only the model writes.
const WORDS: [&str; 4] = ["language Portuguese", "language Chinese", "hi", " ok"];

/// The character that stands for a byte in the vocabulary of GPT-2.
fn byte_char(b: u8) -> char {
    let shown = |b: u8| (33..=126).contains(&b) || (161..=172).contains(&b) || b >= 174;
    if shown(b) {
        char::from(b)
    } else {
        char::from_u32(256 + (0..b).filter(|c| !shown(*c)).count() as u32).unwrap()
    }
}

/// The id of a special token, a word or a byte (`"\n"`).
pub fn id(t: &str) -> u32 {
    let extra = SPECIAL.iter().map(|s| s.0).chain(WORDS).position(|s| s == t);
    extra.map_or_else(|| u32::from(t.as_bytes()[0]), |i| 256 + i as u32)
}

/// A small `qwen3vl` text model with random weights or, with `says`, one that writes this chain of tokens whatever comes before its
/// first token (each token once): its layers add nothing, and its output matrix leads from each token to the next.
pub fn text_model(says: Option<&[u32]>) -> Gguf {
    let vocab = LAST as usize + 1;
    let mut b = GgufBuilder::with_capacity(0);
    let arch = |k: &str| format!("qwen3vl.{k}");
    for (k, v) in [("block_count", 2), ("context_length", 65536), ("embedding_length", LN), ("feed_forward_length", 48), ("attention.head_count", 4), ("attention.head_count_kv", 2), ("attention.key_length", 8), ("attention.value_length", 8), ("n_deepstack_layers", 0)] {
        b.set(&arch(k), Value::U(v as u64));
    }
    b.set(&arch("attention.layer_norm_rms_epsilon"), Value::F(1e-6));
    b.set(&arch("rope.freq_base"), Value::F(1e6));
    b.set(&arch("rope.dimension_sections"), Value::A([2, 1, 1].map(Value::I).to_vec()));
    b.set("general.architecture", Value::S("qwen3vl".into()));
    b.set("tokenizer.ggml.model", Value::S("gpt2".into()));
    b.set("tokenizer.ggml.pre", Value::S("qwen2".into()));
    let words = WORDS.iter().map(|w| w.bytes().map(byte_char).collect::<String>());
    let tokens: Vec<String> = (0..=255u8).map(|b| byte_char(b).to_string()).chain(SPECIAL.iter().map(|s| s.0.to_string())).chain(words).collect();
    assert_eq!(tokens.len(), vocab);
    let types = (0..vocab).map(|i| Value::I(SPECIAL.get(i.wrapping_sub(256)).map_or(1, |s| s.1))).collect();
    b.set_arr_str("tokenizer.ggml.tokens", tokens);
    b.set("tokenizer.ggml.token_type", Value::A(types));
    b.set("tokenizer.ggml.merges", Value::A(Vec::new()));
    b.set("tokenizer.ggml.eos_token_id", Value::U(u64::from(id("<|im_end|>"))));
    let mut seed = 900;
    let mut put = |name: &str, dims: &[usize], base: f32, amp: f32| {
        seed += 1;
        let mut v: Vec<f32> = rand_f32(seed, dims.iter().product(), amp).iter().map(|x| base + x).collect();
        if let Some(chain) = says {
            match name {
                "token_embd.weight" | "output.weight" => {
                    v.fill(0.0);
                    for t in 0..chain.len() - 1 {
                        let row = chain[t + usize::from(name == "output.weight")] as usize;
                        v[row * LN + t] = 1.0;
                    }
                }
                n if n.ends_with("attn_output.weight") || n.ends_with("ffn_down.weight") => v.fill(0.0),
                _ => {}
            }
        }
        b.add_tensor(name, dims, Dtype::F32, &f32_bytes(&v)).unwrap();
    };
    let w = |cols: usize| 1.5 / (cols as f32).sqrt();
    put("token_embd.weight", &[LN, vocab], 0.0, 0.5);
    put("output.weight", &[LN, vocab], 0.0, w(LN));
    put("output_norm.weight", &[LN], 1.0, 0.2);
    for i in 0..2 {
        let mut layer = |name: &str, dims: &[usize], base: f32, amp: f32| put(&format!("blk.{i}.{name}.weight"), dims, base, amp);
        layer("attn_norm", &[LN], 1.0, 0.2);
        layer("attn_q", &[LN, 32], 0.0, w(LN));
        layer("attn_k", &[LN, 16], 0.0, w(LN));
        layer("attn_v", &[LN, 16], 0.0, w(LN));
        layer("attn_output", &[32, LN], 0.0, w(32));
        layer("attn_q_norm", &[8], 1.0, 0.2);
        layer("attn_k_norm", &[8], 1.0, 0.2);
        layer("ffn_norm", &[LN], 1.0, 0.2);
        layer("ffn_gate", &[LN, 48], 0.0, w(LN));
        layer("ffn_up", &[LN, 48], 0.0, w(LN));
        layer("ffn_down", &[48, LN], 0.0, w(48));
    }
    b.finish()
}
