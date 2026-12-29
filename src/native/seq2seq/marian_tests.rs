//! Tests of the Marian side: the `.spm` reader, the tokenizer, the converter, the forward pass, the beam search and the engine, on a tiny
//! synthetic folder with the files of a real one.
//!
//! `mod reference` is an f64 implementation written from transformers v4.57.1, not from `marian.rs`: `modeling_marian.py`
//! (`MarianSinusoidalPositionalEmbedding._init_weight`, `MarianAttention.forward`, `eager_attention_forward`, `MarianEncoderLayer.forward`,
//! `MarianDecoderLayer.forward`, `MarianEncoder.forward`, `MarianDecoder.forward`, `MarianMTModel.forward`). It reads the weights by their Hugging
//! Face names, works on nested vectors and always over the whole sequence, without cache.
//!
//! Planted defects: `BURITI_PLANT_A71_OPUS=<n>` (or the test-side cell): 1 to 14 are caught here, 15 and 16 in `translate_opus_tests.rs`.

use super::{
    engine::{is_seq2seq_file, load_model},
    marian::Marian,
    marian_convert::{convert, Info},
    opus_plant,
    run::{self, Seq2Seq},
    spm::{self, SpmModel},
    t5::{Cross, SelfCache},
    tok::{Detok, Piece, Pieces},
    OPUS_PLANT,
};
use crate::{
    hfmodel::{
        safetensors::{write_safetensors, StDtype},
        testkit::{f16_bytes, f32_bytes, rand_f32, tmp_dir, write_text, TmpDir},
    },
    native::{f16::f32_to_f16, gguf::Gguf, quant::f16_to_f32},
};
use std::{collections::HashMap, path::Path};

struct Plant;
impl Drop for Plant {
    fn drop(&mut self) {
        OPUS_PLANT.with(|p| p.set(0));
    }
}

/// `check` must PANIC when defect `n` is planted.
pub(crate) fn assert_caught(n: u32, check: impl Fn()) {
    OPUS_PLANT.with(|p| p.set(n));
    let _p = Plant;
    assert!(opus_plant(n));
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&check));
    assert!(r.is_err(), "planted defect {n} was NOT caught");
}

// ------------------------------------------------------------------ the tiny folder

pub(crate) type Weights = HashMap<String, Vec<f32>>;

const ENC: usize = 2;
const DEC: usize = 3;
const ENC_HEADS: usize = 4;
const DEC_HEADS: usize = 2;
const EOS: u32 = 0;
const UNK: u32 = 1;
const POSITIONS: usize = 64;

/// The shared vocabulary, in another order than the pieces of the source tokenizer. The last one is the padding token.
fn vocab(bytes: bool) -> Vec<String> {
    let mut v: Vec<String> = ["</s>", "<unk>", "\u{2581}a", "\u{2581}b", "ab", "a", "b", ">>por<<", ">>pob<<", "\u{2581}", "."].iter().map(|s| s.to_string()).collect();
    if bytes {
        v.extend((0..256).map(|b| format!("<0x{b:02X}>")));
    }
    v.push("<pad>".into());
    v
}

fn source_spm(bytes: bool) -> SpmModel {
    // "z" is a piece the vocabulary lacks
    let mut p: Vec<(String, f32, u8)> = [
        ("<unk>", 0.0, 2), ("<s>", 0.0, 3), ("</s>", 0.0, 3), ("\u{2581}", -5.0, 1), ("\u{2581}a", -3.0, 1), ("\u{2581}b", -3.0, 1), ("a", -6.0, 1), ("b", -6.0, 1), ("ab", -4.5, 1),
        ("z", -5.0, 1), (".", -2.0, 1),
    ]
    .iter()
    .map(|t| (t.0.to_string(), t.1, t.2))
    .collect();
    if bytes {
        p.extend((0..256).map(|b| (format!("<0x{b:02X}>"), 0.0, 6)));
    }
    SpmModel {
        pieces: p.iter().map(|x| x.0.clone()).collect(),
        scores: p.iter().map(|x| x.1).collect(),
        types: p.iter().map(|x| x.2).collect(),
        charsmap: vec![],
        add_dummy_prefix: true,
        remove_extra_whitespaces: true,
        whitespace_as_suffix: false,
        byte_fallback: bytes,
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Kind {
    /// 16: every matrix stays in F32 after the conversion; 32: the matrices become Q8_0
    pub d: usize,
    pub bytes: bool,
    pub half: bool,
    pub act: &'static str,
}
pub(crate) const FLOAT: Kind = Kind { d: 16, bytes: false, half: false, act: "relu" };

fn ffn(k: Kind, dec: bool) -> usize {
    match (k.d, dec) {
        (32, _) => 64,
        (_, false) => 24,
        (_, true) => 40,
    }
}

pub(crate) fn config(k: Kind) -> serde_json::Value {
    let n = vocab(k.bytes).len();
    serde_json::json!({
        "model_type": "marian", "activation_function": k.act, "d_model": k.d, "encoder_layers": ENC, "decoder_layers": DEC, "encoder_attention_heads": ENC_HEADS,
        "decoder_attention_heads": DEC_HEADS, "encoder_ffn_dim": ffn(k, false), "decoder_ffn_dim": ffn(k, true), "vocab_size": n, "decoder_vocab_size": n,
        "decoder_start_token_id": n - 1, "pad_token_id": n - 1, "eos_token_id": EOS, "max_position_embeddings": POSITIONS, "scale_embedding": true,
        "normalize_embedding": false, "static_position_embeddings": true, "share_encoder_decoder_embeddings": true,
    })
}

/// (name, shape, values) with the names of the Hugging Face model. The values survive a round trip through f16.
fn weights(k: Kind, seed: u64) -> Vec<(String, Vec<usize>, Vec<f32>)> {
    let (d, v) = (k.d, vocab(k.bytes).len());
    let mut out: Vec<(String, Vec<usize>, Vec<f32>)> = vec![];
    let mut add = |name: String, shape: Vec<usize>, base: f32, amp: f32| {
        let n = shape.iter().product();
        let x = rand_f32(seed * 1000 + out.len() as u64 * 7 + 1, n, amp).iter().map(|x| f16_to_f32(f32_to_f16(base + x))).collect();
        out.push((name, shape, x));
    };
    add("model.shared.weight".into(), vec![v, d], 0.0, 0.8);
    add("final_logits_bias".into(), vec![1, v], 0.0, 1.0);
    for (stack, layers, ff) in [("encoder", ENC, ffn(k, false)), ("decoder", DEC, ffn(k, true))] {
        for i in 0..layers {
            let p = format!("model.{stack}.layers.{i}");
            let kinds: &[&str] = if stack == "encoder" { &["self_attn"] } else { &["self_attn", "encoder_attn"] };
            for a in kinds {
                for m in ["q_proj", "k_proj", "v_proj", "out_proj"] {
                    add(format!("{p}.{a}.{m}.weight"), vec![d, d], 0.0, 0.5);
                    add(format!("{p}.{a}.{m}.bias"), vec![d], 0.0, 0.2);
                }
                add(format!("{p}.{a}_layer_norm.weight"), vec![d], 1.0, 0.4);
                add(format!("{p}.{a}_layer_norm.bias"), vec![d], 0.0, 0.3);
            }
            add(format!("{p}.fc1.weight"), vec![ff, d], 0.0, 0.5);
            add(format!("{p}.fc1.bias"), vec![ff], 0.0, 0.2);
            add(format!("{p}.fc2.weight"), vec![d, ff], 0.0, 0.5);
            add(format!("{p}.fc2.bias"), vec![d], 0.0, 0.2);
            add(format!("{p}.final_layer_norm.weight"), vec![d], 1.0, 0.4);
            add(format!("{p}.final_layer_norm.bias"), vec![d], 0.0, 0.3);
        }
    }
    out
}

fn write_weights(dir: &Path, w: &[(String, Vec<usize>, Vec<f32>)], half: bool) {
    let bytes: Vec<Vec<u8>> = w.iter().map(|x| if half { f16_bytes(&x.2) } else { f32_bytes(&x.2) }).collect();
    let ty = if half { StDtype::F16 } else { StDtype::F32 };
    let list: Vec<(&str, StDtype, &[usize], &[u8])> = w.iter().zip(&bytes).map(|(x, b)| (x.0.as_str(), ty, x.1.as_slice(), b.as_slice())).collect();
    write_safetensors(&dir.join("model.safetensors"), &list, Some("pt"));
}

/// The four files of a downloaded folder.
pub(crate) fn write_folder(dir: &Path, k: Kind, seed: u64) -> Weights {
    let w = weights(k, seed);
    write_weights(dir, &w, k.half);
    write_text(dir, "config.json", &config(k).to_string());
    let v: serde_json::Map<String, serde_json::Value> = vocab(k.bytes).into_iter().enumerate().map(|(i, t)| (t, i.into())).collect();
    write_text(dir, "vocab.json", &serde_json::Value::Object(v).to_string());
    std::fs::write(dir.join("source.spm"), spm::write_for_test(&source_spm(k.bytes))).unwrap();
    w.into_iter().map(|x| (x.0, x.2)).collect()
}

const INFO: Info = Info { name: "tiny", license: "Apache 2.0", source: "https://example.invalid", targets: &[("pt-BR", ">>pob<<"), ("pt-PT", ">>por<<"), ("es", "")] };

/// The folder comes first: the model (which keeps the file open) is dropped before it.
fn model(k: Kind, seed: u64) -> (TmpDir, Marian, Weights) {
    let t = tmp_dir("marian");
    let w = write_folder(&t.path, k, seed);
    let out = t.path.join("model.gguf");
    convert(&t.path, &out, &INFO).expect("the tiny folder converts");
    let m = Marian::from_gguf(Gguf::open(&out).unwrap(), k.d == 32).expect("the tiny model loads");
    (t, m, w)
}

fn ids(n: usize, seed: u64) -> Vec<u32> {
    rand_f32(seed + 77, n, 1.0).iter().map(|x| ((x * 0.5 + 0.5) * 10.99) as u32).collect()
}

// ------------------------------------------------------------------ the f64 reference

mod reference {
    use super::*;

    type M = Vec<Vec<f64>>;

    fn linear(w: &Weights, name: &str, x: &M) -> M {
        let (m, b) = (&w[&format!("{name}.weight")], &w[&format!("{name}.bias")]);
        x.iter().map(|r| m.chunks_exact(r.len()).zip(b).map(|(row, b)| row.iter().zip(r).map(|(a, v)| f64::from(*a) * v).sum::<f64>() + f64::from(*b)).collect()).collect()
    }

    /// `nn.LayerNorm(d)`: the biased variance and eps 1e-5 inside the root.
    fn layer_norm(w: &Weights, name: &str, x: &M) -> M {
        let (g, b) = (&w[&format!("{name}.weight")], &w[&format!("{name}.bias")]);
        x.iter()
            .map(|r| {
                let n = r.len() as f64;
                let mean = r.iter().sum::<f64>() / n;
                let var = r.iter().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
                r.iter().enumerate().map(|(i, v)| (v - mean) / (var + 1e-5).sqrt() * f64::from(g[i]) + f64::from(b[i])).collect()
            })
            .collect()
    }

    /// `position_enc[pos, j] = pos / 10000^(2 * (j // 2) / dim)`; `out[:, 0:sentinel] = sin(position_enc[:, 0::2])`,
    /// `out[:, sentinel:] = cos(position_enc[:, 1::2])`.
    pub fn position(pos: usize, dim: usize) -> Vec<f64> {
        let enc: Vec<f64> = (0..dim).map(|j| pos as f64 / 10000f64.powf((2 * (j / 2)) as f64 / dim as f64)).collect();
        let mut out: Vec<f64> = enc.iter().step_by(2).map(|a| a.sin()).collect();
        out.extend(enc.iter().skip(1).step_by(2).map(|a| a.cos()));
        out
    }

    /// `inputs_embeds = embed_tokens(input_ids) * embed_scale; hidden_states = inputs_embeds + embed_pos`.
    fn embed(w: &Weights, d: usize, ids: &[u32]) -> M {
        let t = &w["model.shared.weight"];
        ids.iter().enumerate().map(|(p, &i)| t[i as usize * d..(i as usize + 1) * d].iter().zip(position(p, d)).map(|(v, p)| f64::from(*v) * (d as f64).sqrt() + p).collect()).collect()
    }

    fn attention(w: &Weights, name: &str, x: &M, mem: &M, heads: usize, causal: bool) -> M {
        let (q, k, v) = (linear(w, &format!("{name}.q_proj"), x), linear(w, &format!("{name}.k_proj"), mem), linear(w, &format!("{name}.v_proj"), mem));
        let hd = q[0].len() / heads;
        let scaling = (hd as f64).powf(-0.5);
        let out: M = (0..x.len())
            .map(|i| {
                let mut row = vec![];
                for h in 0..heads {
                    let r = h * hd..(h + 1) * hd;
                    let s: Vec<f64> = (0..mem.len()).map(|j| if causal && j > i { f64::NEG_INFINITY } else { q[i][r.clone()].iter().zip(&k[j][r.clone()]).map(|(a, b)| a * b).sum::<f64>() * scaling }).collect();
                    let top = s.iter().copied().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = s.iter().map(|x| (x - top).exp()).collect();
                    let z: f64 = e.iter().sum();
                    row.extend(r.clone().map(|c| e.iter().zip(&v).map(|(p, v)| p / z * v[c]).sum::<f64>()));
                }
                row
            })
            .collect();
        linear(w, &format!("{name}.out_proj"), &out)
    }

    fn sum(a: &M, b: &M) -> M {
        a.iter().zip(b).map(|(x, y)| x.iter().zip(y).map(|(p, q)| p + q).collect()).collect()
    }

    fn feed(w: &Weights, p: &str, x: &M, act: &str) -> M {
        let h: M = linear(w, &format!("{p}.fc1"), x).iter().map(|r| r.iter().map(|v| if act == "relu" { v.max(0.0) } else { v / (1.0 + (-v).exp()) }).collect()).collect();
        layer_norm(w, &format!("{p}.final_layer_norm"), &sum(x, &linear(w, &format!("{p}.fc2"), &h)))
    }

    pub fn encoder(w: &Weights, k: Kind, ids: &[u32]) -> M {
        let mut x = embed(w, k.d, ids);
        for i in 0..ENC {
            let p = format!("model.encoder.layers.{i}");
            let a = attention(w, &format!("{p}.self_attn"), &x, &x, ENC_HEADS, false);
            x = layer_norm(w, &format!("{p}.self_attn_layer_norm"), &sum(&x, &a));
            x = feed(w, &p, &x, k.act);
        }
        x
    }

    /// The logits after every token of `dec`.
    pub fn logits(w: &Weights, k: Kind, mem: &M, dec: &[u32]) -> M {
        let mut x = embed(w, k.d, dec);
        for i in 0..DEC {
            let p = format!("model.decoder.layers.{i}");
            let a = attention(w, &format!("{p}.self_attn"), &x, &x, DEC_HEADS, true);
            x = layer_norm(w, &format!("{p}.self_attn_layer_norm"), &sum(&x, &a));
            let a = attention(w, &format!("{p}.encoder_attn"), &x, mem, DEC_HEADS, false);
            x = layer_norm(w, &format!("{p}.encoder_attn_layer_norm"), &sum(&x, &a));
            x = feed(w, &p, &x, k.act);
        }
        let (t, b) = (&w["model.shared.weight"], &w["final_logits_bias"]);
        x.iter().map(|r| t.chunks_exact(k.d).zip(b).map(|(e, b)| e.iter().zip(r).map(|(a, v)| f64::from(*a) * v).sum::<f64>() + f64::from(*b)).collect()).collect()
    }
}

/// Largest difference between a flat f32 matrix and the reference.
fn worst(got: &[f32], want: &[Vec<f64>]) -> f64 {
    let flat: Vec<f64> = want.iter().flatten().copied().collect();
    assert_eq!(got.len(), flat.len());
    got.iter().zip(&flat).map(|(a, b)| (f64::from(*a) - b).abs()).fold(0.0, f64::max)
}

// ------------------------------------------------------------------ forward pass

fn check_forward() {
    for (seed, act) in [(1, "relu"), (2, "relu"), (3, "swish")] {
        let k = Kind { act, ..FLOAT };
        let (_t, m, w) = model(k, seed);
        let src = ids(9, seed);
        let mem = reference::encoder(&w, k, &src);
        let hidden = m.encode(&src).unwrap();
        assert!(worst(&hidden, &mem) < 2e-3, "encoder, seed {seed}: {}", worst(&hidden, &mem));
        let cross = m.cross(&hidden);
        let dec: Vec<u32> = std::iter::once(m.start()).chain(ids(7, seed + 9)).collect();
        let want = reference::logits(&w, k, &mem, &dec);
        // one token at a time, as the translation does it, and all at once
        let mut cache = m.new_cache();
        for (i, t) in dec.iter().enumerate() {
            let got = m.decode(&cross, &mut cache, &[*t]).unwrap();
            assert!(worst(&got, &want[i..=i]) < 5e-3, "step {i}, seed {seed}: {}", worst(&got, &want[i..=i]));
        }
        let got = m.decode(&cross, &mut m.new_cache(), &dec).unwrap();
        assert!(worst(&got, &want[dec.len() - 1..]) < 5e-3, "whole, seed {seed}");
    }
}

#[test]
fn a71_opus_forward_matches_the_f64_reference() {
    check_forward();
    // 5 positions, 6 post-norm, 7 embedding scale, 8 attention scale, 9 activation, 10 cached position, 11 causal mask, 12 logits bias, 14 the file
    for n in [5, 6, 7, 8, 9, 10, 11, 12, 14] {
        assert_caught(n, check_forward);
    }
}

#[test]
fn a71_opus_positions_are_the_ones_of_the_library() {
    let p = super::marian::positions(50, 12);
    let want: Vec<Vec<f64>> = (0..50).map(|i| reference::position(i, 12)).collect();
    assert!(worst(&p, &want) < 1e-6);
    // sines first, cosines second
    assert!(p[..6].iter().all(|x| *x == 0.0) && p[6..12].iter().all(|x| *x == 1.0));
}

#[test]
fn a71_opus_a_cached_step_gives_the_same_bits() {
    for k in [FLOAT, Kind { d: 32, bytes: true, ..FLOAT }] {
        let (_t, m, _) = model(k, 5);
        let cross = m.cross(&m.encode(&ids(11, 5)).unwrap());
        let dec: Vec<u32> = std::iter::once(m.start()).chain(ids(12, 6)).collect();
        let mut one = m.new_cache();
        for n in 1..=dec.len() {
            let step = m.decode(&cross, &mut one, &dec[n - 1..n]).unwrap();
            let whole = m.decode(&cross, &mut m.new_cache(), &dec[..n]).unwrap();
            assert!(step.iter().zip(&whole).all(|(a, b)| a.to_bits() == b.to_bits()), "width {}, {n} tokens", k.d);
        }
    }
}

/// The Q8_0 file stays near the float weights (the tiny widths make the noise larger than in a real model).
#[test]
fn a71_opus_the_quantized_file_stays_near_the_float_weights() {
    let k = Kind { d: 32, ..FLOAT };
    let (_t, m, w) = model(k, 8);
    let src = ids(8, 3);
    let mem = reference::encoder(&w, k, &src);
    let dec: Vec<u32> = std::iter::once(m.start()).chain(ids(5, 4)).collect();
    let want = reference::logits(&w, k, &mem, &dec);
    let got = m.decode(&m.cross(&m.encode(&src).unwrap()), &mut m.new_cache(), &dec).unwrap();
    let last = want.last().unwrap();
    let mean = got.iter().zip(last).map(|(a, b)| (f64::from(*a) - b).abs()).sum::<f64>() / last.len() as f64;
    let spread = last.iter().map(|x| x.abs()).sum::<f64>() / last.len() as f64;
    assert!(mean < 0.15 * spread + 0.05, "mean difference {mean}, mean size of a logit {spread}");
}

#[test]
fn a71_opus_greedy_follows_the_reference() {
    let mut clear = 0;
    for seed in 10..16 {
        let (_t, m, w) = model(FLOAT, seed);
        let src = m.source(m.target("pt-BR").unwrap(), "ab a b.");
        let mem = reference::encoder(&w, FLOAT, &src);
        let (mut want, mut dec) = (vec![], vec![m.start()]);
        let mut close = false;
        while want.len() < 12 {
            let l = reference::logits(&w, FLOAT, &mem, &dec).pop().unwrap();
            let mut order: Vec<usize> = (0..l.len() - 1).collect(); // all but the padding token
            order.sort_by(|a, b| l[*b].total_cmp(&l[*a]));
            close |= l[order[0]] - l[order[1]] < 0.02; // too near to call in f32
            if order[0] as u32 == EOS {
                break;
            }
            want.push(order[0] as u32);
            dec.push(order[0] as u32);
        }
        let got = m.greedy(&m.cross(&m.encode(&src).unwrap()), 12, &mut |_| true).unwrap();
        assert!(close || got.ids == want, "seed {seed}: {:?} instead of {want:?}", got.ids);
        clear += u32::from(!close);
    }
    assert!(clear >= 2, "too many ties to say anything");
}

// ------------------------------------------------------------------ the end of the beam search

/// A model that answers from a table: the probabilities of `</s>`, `a`, `b`, `<pad>` after each list of tokens.
struct Script(Vec<(Vec<u32>, [f32; 4])>);
impl Pieces for Script {
    fn piece(&self, _id: u32) -> Piece<'_> {
        Piece::Nothing
    }
}
impl Seq2Seq for Script {
    fn target(&self, _code: &str) -> Option<Option<u32>> {
        Some(None)
    }
    fn count(&self, text: &str) -> usize {
        text.len()
    }
    fn source(&self, _tag: Option<u32>, _text: &str) -> Vec<u32> {
        vec![0]
    }
    fn detok(&self) -> Detok<'_> {
        Detok::new(self)
    }
    fn encoder(&self, _ids: &[u32]) -> Result<Vec<f32>, String> {
        Ok(vec![])
    }
    fn cross_of(&self, _hidden: &[f32]) -> Cross {
        Cross { n: 0, kv: vec![] }
    }
    fn empty_cache(&self) -> SelfCache {
        SelfCache { n: 0, kv: vec![(vec![], vec![])] }
    }
    fn step(&self, _cross: &Cross, cache: &mut SelfCache, ids: &[u32]) -> Result<Vec<f32>, String> {
        // the "keys" are the tokens read so far, the start token included
        cache.kv[0].0.extend(ids.iter().map(|i| *i as f32));
        cache.n += ids.len();
        let seen: Vec<u32> = cache.kv[0].0[1..].iter().map(|x| *x as u32).collect();
        let p = self.0.iter().find(|x| x.0 == seen).map_or([0.9, 0.05, 0.03, 0.02], |x| x.1);
        Ok(p.iter().map(|x| x.ln()).collect())
    }
    fn start(&self) -> u32 {
        3
    }
    fn end(&self) -> u32 {
        0
    }
    fn never(&self) -> Option<u32> {
        (!opus_plant(13)).then_some(3)
    }
    fn stops_by_current_length(&self) -> bool {
        true
    }
}

/// Worked by hand from `_check_early_stop_heuristic` and `_update_finished_beams`, two beams (natural logarithms):
/// step 1: `a` -0.693, end -1.022 (finished: -1.022 / 1), `b` -3.219. Step 2: `a a` -1.064, `a` + end -1.897 (finished: -0.949), `b a` -3.240.
/// Both beams are finished, the worst at -1.022; `a a` / 2 = -0.532 is better: go on. Step 3: the padding token takes 0.70 of the
/// probability and is removed AFTER the softmax, so `a a a` = -1.064 - 2.040 = -3.104, and -3.104 / 3 = -1.035 is worse than -1.022: stop. The
/// answer is `a`. With the rule "never" (length 20) the search goes on and finds `a a a` + end at about -0.80.
fn check_script() {
    let s = Script(vec![
        (vec![], [0.36, 0.5, 0.04, 0.10]),
        (vec![1], [0.30, 0.69, 0.005, 0.005]),
        (vec![2], [0.005, 0.98, 0.01, 0.005]),
        (vec![1, 1], [0.04, 0.13, 0.13, 0.70]),
        (vec![2, 1], [0.05, 0.30, 0.30, 0.35]),
    ]);
    let cross = s.cross_of(&[]);
    let got = s.beam(&cross, 20, 2, &mut || true).unwrap();
    assert_eq!((got.ids, got.cut), (vec![1], false));
    // greedy: `a`, `a`, then `a` again, because the padding token may not be chosen
    assert_eq!(s.greedy(&cross, 20, &mut |_| true).unwrap().ids, vec![1, 1, 1]);
}

#[test]
fn a71_opus_the_beam_search_ends_like_the_library() {
    check_script();
    assert_caught(4, check_script);
    assert_caught(13, check_script);
    // the real type has the same answers to the questions of the loop, and never writes the padding token
    let (_t, m, _) = model(FLOAT, 1);
    assert!(m.stops_by_current_length() && m.never() == Some(m.start()) && m.longest() == POSITIONS);
}

// ------------------------------------------------------------------ tokenizer

fn check_tokens() {
    let (_t, m, _) = model(FLOAT, 1);
    // "ab b": `_a` + `b` + `_b` (-3 -6 -3) beats `_` + `ab` + `_b` (-5 -4.5 -3)
    assert_eq!(m.tok.encode("ab b"), [2, 6, 3]);
    assert_eq!(m.tok.encode("  b   a "), [3, 2], "spaces at the ends and in a row");
    assert_eq!(m.tok.encode("z"), [9, UNK], "a piece the vocabulary lacks");
    assert_eq!(m.tok.encode("\u{e9}\u{e9}"), [9, UNK], "unknown characters in a row are one unknown");
    // the language token of the window is one id in front; the same text written by the person is plain text
    assert_eq!(m.source(m.target("pt-BR").unwrap(), "a"), [8, 2, EOS]);
    assert_eq!(m.source(m.target("pt-PT").unwrap(), "a"), [7, 2, EOS]);
    assert_eq!(m.source(m.target("es").unwrap(), "a"), [2, EOS], "a model with one target language");
    assert!(m.target("de").is_none());
    assert!(!m.tok.encode(">>por<< a").contains(&7) && !m.tok.encode("</s><pad>").iter().any(|i| *i == EOS || *i == m.tok.pad));

    let (_t, m, _) = model(Kind { bytes: true, ..FLOAT }, 1);
    let byte = |b: u8| 11 + u32::from(b);
    assert_eq!(m.tok.encode("\u{e9}a"), [9, byte(0xC3), byte(0xA9), 5], "bytes instead of the unknown token");
    let text = |ids: &[u32]| {
        let mut d = m.detok();
        let mut s: String = ids.iter().map(|i| d.push(*i)).collect();
        s.push_str(&d.finish());
        s
    };
    assert_eq!(text(&[2, 6, 3, byte(0xC3), byte(0xA9), 10]), "ab b\u{e9}.");
    assert_eq!(text(&[8, 2, UNK, m.tok.pad, 5, EOS]), "aa", "the markers of the model are not text");
}

#[test]
fn a71_opus_tokens_follow_the_two_vocabularies() {
    check_tokens();
    for n in 1..=3 {
        assert_caught(n, check_tokens);
    }
}

#[test]
fn a71_opus_the_spm_reader_survives_any_file() {
    let m = SpmModel { charsmap: vec![1, 2, 3], whitespace_as_suffix: true, ..source_spm(true) };
    let b = spm::write_for_test(&m);
    assert_eq!(spm::parse(&b).unwrap(), m);
    for n in 0..b.len() {
        let _ = spm::parse(&b[..n]); // an error or a shorter model, never a panic
    }
    for i in 0..b.len().min(400) {
        for x in [0x00, 0x7f, 0xff] {
            let mut c = b.clone();
            c[i] = x;
            let _ = spm::parse(&c);
        }
    }
    assert!(spm::parse(&[]).is_err() && spm::parse(&[0x0a, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]).is_err());
    // two unknown pieces, a BPE model
    let mut two = source_spm(false);
    two.types[1] = 2;
    assert!(spm::parse(&spm::write_for_test(&two)).is_err());
    let mut bpe = spm::write_for_test(&source_spm(false));
    bpe.extend([0x12, 2, 0x18, 2]);
    assert!(spm::parse(&bpe).unwrap_err().contains("unigram"));
}

// ------------------------------------------------------------------ the converter and malformed folders

#[test]
fn a71_opus_half_and_single_precision_give_the_same_file() {
    let t = tmp_dir("marian-half");
    let file = |half: bool| {
        let d = t.path.join(format!("{half}"));
        std::fs::create_dir_all(&d).unwrap();
        write_folder(&d, Kind { d: 32, half, ..FLOAT }, 3);
        convert(&d, &d.join("model.gguf"), &INFO).unwrap();
        assert!(!d.join("model.gguf.tmp").exists());
        std::fs::read(d.join("model.gguf")).unwrap()
    };
    assert_eq!(file(false), file(true));
    assert!(is_seq2seq_file(&t.path.join("true/model.gguf")) && !is_seq2seq_file(&t.path.join("true/model.safetensors")));
    // the loader of the engine picks this family by the header
    let m = load_model(&t.path.join("true/model.gguf")).unwrap();
    let mut out = String::new();
    let r = m
        .translate("pt-BR", "ab a. b.", 4, &mut |e| {
            if let run::Ev::Text(t) = e {
                out.push_str(t);
            }
            true
        })
        .unwrap();
    assert!(r.source_tokens > 4 && !r.stopped);
    let e = m.translate("de", "a", 4, &mut |_| true).unwrap_err();
    assert_eq!(crate::errcode::code_of(&e).as_deref(), Some("err_tr_lang_model"));
}

#[test]
fn a71_opus_a_wrong_folder_is_refused_and_leaves_nothing() {
    fn attempt(edit: &dyn Fn(&Path)) -> String {
        let t = tmp_dir("marian-bad");
        write_folder(&t.path, FLOAT, 1);
        edit(&t.path);
        let out = t.path.join("model.gguf");
        let e = convert(&t.path, &out, &INFO).expect_err("a wrong folder was converted");
        assert!(!out.exists() && !t.path.join("model.gguf.tmp").exists(), "a file was left: {e}");
        e
    }
    // every tensor is needed, with its shape
    let all = weights(FLOAT, 1);
    for i in 0..all.len() {
        let mut w = all.clone();
        let gone = w.remove(i);
        assert!(attempt(&|d| write_weights(d, &w, false)).contains(&gone.0), "{}", gone.0);
        let mut w = all.clone();
        let last = w[i].1.len() - 1;
        w[i].1[last] -= 1;
        let n: usize = w[i].1.iter().product();
        w[i].2.truncate(n);
        assert!(attempt(&|d| write_weights(d, &w, false)).contains(&all[i].0), "{}", all[i].0);
    }
    let mut nan = all.clone();
    nan[0].2[3] = f32::NAN;
    assert!(attempt(&|d| write_weights(d, &nan, false)).contains("model.shared.weight"));
    // variants this engine does not run
    for (key, v) in [
        ("model_type", serde_json::json!("bart")), ("activation_function", "gelu".into()), ("normalize_before", true.into()), ("normalize_embedding", true.into()), ("add_final_layer_norm", true.into()),
        ("static_position_embeddings", false.into()), ("share_encoder_decoder_embeddings", false.into()), ("tie_word_embeddings", false.into()), ("decoder_vocab_size", 5.into()), ("vocab_size", 5.into()),
        ("d_model", 0.into()), ("d_model", 24.into()), ("encoder_layers", 0.into()), ("encoder_layers", 3.into()), ("decoder_layers", 1000.into()), ("eos_token_id", 999.into()), ("pad_token_id", serde_json::Value::Null),
        ("decoder_start_token_id", (-1).into()), ("max_position_embeddings", "x".into()),
    ] {
        let mut c = config(FLOAT);
        c[key] = v.clone();
        assert!(!attempt(&|d| write_text(d, "config.json", &c.to_string())).is_empty(), "{key} = {v}");
    }
    attempt(&|d| write_text(d, "config.json", "[1"));
    attempt(&|d| write_text(d, "vocab.json", r#"{"a": 0}"#));
    let mut v: serde_json::Map<String, serde_json::Value> = vocab(false).into_iter().enumerate().map(|(i, t)| (t, i.into())).collect();
    v.insert("ab".into(), 0.into());
    attempt(&|d| write_text(d, "vocab.json", &serde_json::Value::Object(v.clone()).to_string()));
    for f in ["config.json", "vocab.json", "source.spm", "model.safetensors"] {
        attempt(&|d| std::fs::remove_file(d.join(f)).unwrap());
        attempt(&|d| std::fs::write(d.join(f), b"\x01\x02").unwrap());
    }
    // a language the vocabulary has no token for
    let t = tmp_dir("marian-tag");
    write_folder(&t.path, FLOAT, 1);
    let e = convert(&t.path, &t.path.join("model.gguf"), &Info { targets: &[("de", ">>deu<<")], ..INFO }).unwrap_err();
    assert!(e.contains(">>deu<<"));
}

#[test]
fn a71_opus_a_damaged_file_is_an_error_not_a_panic() {
    let t = tmp_dir("marian-cut");
    write_folder(&t.path, Kind { bytes: true, ..FLOAT }, 1);
    let out = t.path.join("model.gguf");
    convert(&t.path, &out, &INFO).unwrap();
    let b = std::fs::read(&out).unwrap();
    let cut = t.path.join("cut.gguf");
    for n in (0..b.len()).step_by(b.len() / 60 + 1) {
        std::fs::write(&cut, &b[..n]).unwrap();
        assert!(Marian::load(&cut).is_err(), "{n} of {} bytes", b.len());
    }
    // ids and lengths outside the model
    let m = Marian::load(&out).unwrap();
    assert!(m.encode(&[]).is_err() && m.encode(&[9999]).is_err() && m.encode(&vec![2; POSITIONS + 1]).is_err() && m.encode(&vec![2; POSITIONS]).is_ok());
    let cross = m.cross(&m.encode(&[2]).unwrap());
    let mut c = m.new_cache();
    assert!(m.decode(&cross, &mut c, &vec![2; POSITIONS]).is_ok() && m.decode(&cross, &mut c, &[2]).is_err(), "no position is left");
}
