//! Tests of the umT5 text encoder: a naive f64 reference written from Wan's `t5.py` (not from `umt5.rs`), run on a tiny synthetic
//! umT5 built in memory (F32 weights, so the comparison is exact up to f32 rounding), the bucket function by hand, the prompt
//! cleaning, the tokenization and the padding contract, with planted defects that the checks must catch
//! (`BURITI_PLANT_A23_UMT5=<n>`, 1..8, see `umt5.rs`).

use super::umt5::{self, Umt5, PLANT};
use crate::native::gguf::{Dtype, Gguf, GgufBuilder, Value};
use std::collections::HashMap;
use std::sync::{atomic::Ordering, Mutex, MutexGuard};

static SERIAL: Mutex<()> = Mutex::new(());

fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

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

/// `check` must PANIC when defect `id` is planted.
fn assert_caught(id: u32, check: impl Fn()) {
    let _p = Plant::set(id);
    let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(&check));
    assert!(r.is_err(), "planted defect {id} was NOT caught");
}

// ------------------------------------------------------------------ the tiny model

const D: usize = 32;
const NH: usize = 4;
const HD: usize = 8;
const FF: usize = 48;
const LAYERS: usize = 3;
const NB: usize = 32;
const EPS: f64 = 1e-6;

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0) as f32
    }
}

/// The weights by llama.cpp name, kept for the reference (`[rows][cols]` row-major, vectors flat).
type Weights = HashMap<String, Vec<f32>>;

fn vocab() -> Vec<(&'static str, f32, u8)> {
    vec![
        ("<pad>", 0.0, 3),
        ("</s>", 0.0, 3),
        ("<unk>", 0.0, 2),
        ("\u{2581}", -5.0, 1),
        ("a", -6.0, 1),
        ("b", -6.0, 1),
        ("\u{2581}a", -3.0, 1),
        ("\u{2581}b", -3.0, 1),
        ("ab", -4.0, 1),
    ]
}
const V: usize = 9;

fn build(seed: u64) -> (Gguf, Weights) {
    let mut rng = Rng(seed | 1);
    let mut b = GgufBuilder::with_capacity(1 << 20);
    let mut w: Weights = HashMap::new();
    let a = "t5encoder";
    b.set("general.architecture", Value::S(a.to_string()));
    for (k, v) in [("block_count", LAYERS), ("embedding_length", D), ("feed_forward_length", FF), ("attention.head_count", NH), ("attention.key_length", HD), ("attention.relative_buckets_count", NB), ("context_length", 512)] {
        b.set(&format!("{a}.{k}"), Value::U(v as u64));
    }
    b.set(&format!("{a}.attention.layer_norm_rms_epsilon"), Value::F(EPS));
    let voc = vocab();
    b.set("tokenizer.ggml.model", Value::S("t5".to_string()));
    b.set("tokenizer.ggml.tokens", Value::A(voc.iter().map(|v| Value::S(v.0.to_string())).collect()));
    b.set("tokenizer.ggml.scores", Value::A(voc.iter().map(|v| Value::F(f64::from(v.1))).collect()));
    b.set("tokenizer.ggml.token_type", Value::A(voc.iter().map(|v| Value::U(u64::from(v.2))).collect()));
    b.set("tokenizer.ggml.eos_token_id", Value::U(1));
    b.set("tokenizer.ggml.unknown_token_id", Value::U(2));
    b.set("tokenizer.ggml.add_bos_token", Value::B(false));
    b.set("tokenizer.ggml.add_eos_token", Value::B(true));
    b.set("tokenizer.ggml.add_space_prefix", Value::B(true));
    b.set("tokenizer.ggml.remove_extra_whitespaces", Value::B(true));
    let mut add = |name: &str, dims: &[usize], base: f32, amp: f32| {
        let n: usize = dims.iter().product();
        let data: Vec<f32> = (0..n).map(|_| base + rng.next() * amp).collect();
        let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
        b.add_tensor(name, dims, Dtype::F32, &bytes).unwrap();
        w.insert(name.to_string(), data);
    };
    // dims are given as GGUF does: [cols, rows] (ne0 first)
    add("token_embd.weight", &[D, V], 0.0, 1.0);
    let inner = NH * HD;
    for i in 0..LAYERS {
        let p = |s: &str| format!("enc.blk.{i}.{s}");
        add(&p("attn_norm.weight"), &[D], 1.0, 0.3);
        add(&p("attn_q.weight"), &[D, inner], 0.0, 0.5);
        add(&p("attn_k.weight"), &[D, inner], 0.0, 0.5);
        add(&p("attn_v.weight"), &[D, inner], 0.0, 0.5);
        add(&p("attn_o.weight"), &[inner, D], 0.0, 0.4);
        add(&p("attn_rel_b.weight"), &[NH, NB], 0.0, 2.0); // ne0 = n_head: [bucket][head]
        add(&p("ffn_norm.weight"), &[D], 1.0, 0.3);
        add(&p("ffn_gate.weight"), &[D, FF], 0.0, 0.5);
        add(&p("ffn_up.weight"), &[D, FF], 0.0, 0.5);
        add(&p("ffn_down.weight"), &[FF, D], 0.0, 0.4);
    }
    add("enc.output_norm.weight", &[D], 1.0, 0.3);
    (b.finish(), w)
}

fn model(seed: u64) -> (Umt5, Weights) {
    let (g, w) = build(seed);
    (Umt5::from_gguf(g, false).expect("tiny umT5 loads"), w)
}

// ------------------------------------------------------------------ f64 reference (from Wan t5.py)

fn ref_bucket(rel: i64) -> usize {
    // bidirectional: 16 buckets per sign, exact below 8, log spaced up to 128, last bucket of a sign = 15
    let base = if rel > 0 { 16 } else { 0 };
    let dist = rel.abs();
    let b = if dist < 8 { dist } else { (8 + (((dist as f64) / 8.0).ln() / (128.0f64 / 8.0).ln() * 8.0).floor() as i64).min(15) };
    base + b as usize
}

fn mv(w: &[f32], rows: usize, cols: usize, x: &[f64]) -> Vec<f64> {
    (0..rows).map(|r| (0..cols).map(|c| f64::from(w[r * cols + c]) * x[c]).sum()).collect()
}

fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64;
    let inv = 1.0 / (ms + EPS).sqrt();
    x.iter().zip(w).map(|(v, g)| v * inv * f64::from(*g)).collect()
}

/// n x D, rows >= valid zero.
fn ref_forward(w: &Weights, ids: &[u32], valid: usize) -> Vec<Vec<f64>> {
    let n = ids.len();
    let inner = NH * HD;
    let mut x: Vec<Vec<f64>> = ids.iter().map(|&id| w["token_embd.weight"][id as usize * D..(id as usize + 1) * D].iter().map(|&v| f64::from(v)).collect()).collect();
    for l in 0..LAYERS {
        let g = |s: &str| &w[&format!("enc.blk.{l}.{s}")];
        let xn: Vec<Vec<f64>> = x.iter().map(|r| rms(r, g("attn_norm.weight"))).collect();
        let q: Vec<Vec<f64>> = xn.iter().map(|r| mv(g("attn_q.weight"), inner, D, r)).collect();
        let k: Vec<Vec<f64>> = xn.iter().map(|r| mv(g("attn_k.weight"), inner, D, r)).collect();
        let v: Vec<Vec<f64>> = xn.iter().map(|r| mv(g("attn_v.weight"), inner, D, r)).collect();
        let rel_b = g("attn_rel_b.weight");
        for i in 0..n {
            let mut ctx = vec![0f64; inner];
            if i < valid {
                for h in 0..NH {
                    let sc: Vec<f64> = (0..valid)
                        .map(|j| {
                            let dot: f64 = (0..HD).map(|c| q[i][h * HD + c] * k[j][h * HD + c]).sum();
                            dot + f64::from(rel_b[ref_bucket(j as i64 - i as i64) * NH + h]) // no scaling
                        })
                        .collect();
                    let m = sc.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
                    let e: Vec<f64> = sc.iter().map(|s| (s - m).exp()).collect();
                    let sum: f64 = e.iter().sum();
                    for j in 0..valid {
                        for c in 0..HD {
                            ctx[h * HD + c] += e[j] / sum * v[j][h * HD + c];
                        }
                    }
                }
            }
            let o = mv(g("attn_o.weight"), D, inner, &ctx);
            for c in 0..D {
                x[i][c] += o[c];
            }
        }
        for r in x.iter_mut() {
            let xn = rms(r, g("ffn_norm.weight"));
            let ga = mv(g("ffn_gate.weight"), FF, D, &xn);
            let up = mv(g("ffn_up.weight"), FF, D, &xn);
            let h: Vec<f64> = ga
                .iter()
                .zip(&up)
                .map(|(a, b)| {
                    let t = (2.0 / std::f64::consts::PI).sqrt() * (a + 0.044715 * a * a * a);
                    0.5 * a * (1.0 + t.tanh()) * b
                })
                .collect();
            let dn = mv(g("ffn_down.weight"), D, FF, &h);
            for c in 0..D {
                r[c] += dn[c];
            }
        }
    }
    x.iter().enumerate().map(|(i, r)| if i < valid { rms(r, &w["enc.output_norm.weight"]) } else { vec![0.0; D] }).collect()
}

fn ids_for(n: usize) -> Vec<u32> {
    (0..n).map(|i| [3u32, 4, 5, 6, 7, 8, 1][(i * 5 + 2) % 7]).collect()
}

fn compare(n: usize, valid: usize) {
    let (m, w) = model(7);
    let ids = ids_for(n);
    let got = m.forward(&ids, valid, 3).unwrap();
    let want = ref_forward(&w, &ids, valid);
    let mut worst = 0f64;
    for i in 0..n {
        for c in 0..D {
            worst = worst.max((f64::from(got[i * D + c]) - want[i][c]).abs());
        }
    }
    assert!(worst < 2e-3, "umT5 forward differs from the f64 reference by {worst} (n={n}, valid={valid})");
}

#[test]
fn forward_matches_the_f64_reference() {
    let _s = serial();
    compare(14, 14);
    compare(14, 11);
    for id in [1, 2, 5, 6] {
        assert_caught(id, || compare(14, 14));
    }
    for id in [1, 2, 3, 4, 5, 6] {
        assert_caught(id, || compare(14, 11));
    }
}

#[test]
fn relative_buckets_by_hand() {
    let _s = serial();
    // rel = key - query. Keys after the query use buckets 16..31, the rest 0..15; exact below 8; then 8 + floor(8 ln(d/8)/ln 16), max 15.
    let cases: [(i64, usize); 14] = [(0, 0), (1, 17), (-1, 1), (-7, 7), (7, 23), (-8, 8), (-11, 8), (-12, 9), (-20, 10), (-40, 12), (-100, 15), (100, 31), (-1000, 15), (13, 25)];
    let check = || {
        for (rel, want) in cases {
            assert_eq!(umt5::rel_bucket(rel, 32), want, "bucket of {rel}");
        }
    };
    check();
    for id in [1, 6] {
        assert_caught(id, check);
    }
}

#[test]
fn padding_is_masked_and_zero() {
    let _s = serial();
    let check = || {
        let (m, _) = model(11);
        let real = ids_for(11);
        let mut padded = real.clone();
        padded.extend([0u32, 0, 0, 0, 0]);
        let a = m.forward(&real, 11, 4).unwrap();
        let b = m.forward(&padded, 11, 4).unwrap();
        for i in 0..11 * D {
            assert!((a[i] - b[i]).abs() < 1e-4, "a padded run differs from the short one at {i}");
        }
        assert!(b[11 * D..].iter().all(|&v| v == 0.0), "padding rows must be exactly zero");
    };
    check();
    for id in [3, 4] {
        assert_caught(id, check);
    }
}

#[test]
fn encode_pads_to_the_text_length() {
    let _s = serial();
    let (m, _) = model(5);
    let ids = m.tokenize("a b");
    let (h, len) = m.encode_ids(&ids, 16).unwrap();
    assert_eq!(len, 3);
    assert_eq!(h.len(), 16 * D);
    assert!(h[..3 * D].iter().any(|&v| v != 0.0));
    assert!(h[3 * D..].iter().all(|&v| v == 0.0));
    // the real entry point pads to 512
    let (h, len) = m.encode("a b").unwrap();
    assert_eq!((h.len(), len), (umt5::TEXT_LEN * D, 3));
    assert!(m.encode_ids(&ids, 2).is_err(), "more tokens than the padded length is an error");
}

#[test]
fn tokenization_by_hand() {
    let _s = serial();
    let (m, _) = model(3);
    let check = || assert_eq!(m.tokenize("a b"), vec![6, 7, 1], "\u{2581}a \u{2581}b </s>, no BOS"); // ids of the tiny vocabulary
    check();
    assert_caught(7, check);
    assert_eq!(m.tokenize("  a \n\t b  "), vec![6, 7, 1], "whitespace is collapsed");
    assert_eq!(m.tokenize("a &amp; b").len(), m.tokenize("a & b").len());
    // truncation: the closing </s> still fits in 512
    let long = "a ".repeat(600);
    let check = || {
        let ids = m.tokenize(&long);
        assert_eq!(ids.len(), umt5::TEXT_LEN);
        assert_eq!(*ids.last().unwrap(), 1);
        assert!(ids[..511].iter().all(|&i| i == 6));
    };
    check();
    assert_caught(8, check);
}

#[test]
fn prompt_cleaning() {
    let _s = serial();
    assert_eq!(umt5::clean_prompt("  x \n\t y  "), "x y");
    assert_eq!(umt5::clean_prompt("Tom &amp;amp; Jerry"), "Tom & Jerry", "unescaped twice, as Wan does");
    assert_eq!(umt5::html_unescape("a &lt;b&gt; &#65; &#x42; &quot;q&quot; &bogus; &"), "a <b> A B \"q\" &bogus; &");
    assert_eq!(umt5::clean_prompt(""), "");
}

#[test]
fn a_wrong_file_is_refused_not_a_panic() {
    let _s = serial();
    let mut b = GgufBuilder::with_capacity(1024);
    b.set("general.architecture", Value::S("llama".to_string()));
    assert!(Umt5::from_gguf(b.finish(), false).is_err());
}

/// Real file (Q4_K_M or Q8_0 of city96, under 5 GB only): `BURITI_UMT5_FILE=<path>`; prints shape and statistics; skips otherwise.
#[test]
#[ignore]
fn real_file_encodes() {
    let Ok(p) = std::env::var("BURITI_UMT5_FILE") else { return };
    let m = Umt5::load(std::path::Path::new(&p), true).expect("loads");
    let (h, len) = m.encode("A cat walks on the beach at sunset").unwrap();
    println!("len {len}, finite {}, row0 norm {}", h.iter().all(|v| v.is_finite()), h[..m.cfg.n_embd].iter().map(|v| v * v).sum::<f32>().sqrt());
    assert_eq!(h.len(), umt5::TEXT_LEN * m.cfg.n_embd);
    assert!(h[len * m.cfg.n_embd..].iter().all(|&v| v == 0.0));
}

/// a75, real file, measurement only: writes what the text encoder gives for a few prompts, so that a script can compare the token ids with
/// `/tokenize` and the hidden rows with `/embeddings` (pooling none) of llama-server on the SAME file (llama.cpp reads `t5encoder`).
/// `BURITI_UMT5_FILE=<gguf>`, `BURITI_UMT5_DUMP=<json out>`, `BURITI_UMT5_TEXTS=<json array of strings>` (optional), `BURITI_UMT5_REPACK=0`
/// loads without the repacked kernels (what the video engine does).
#[test]
#[ignore]
fn a75_real_umt5_dump() {
    let (Ok(p), Ok(out)) = (std::env::var("BURITI_UMT5_FILE"), std::env::var("BURITI_UMT5_DUMP")) else { return };
    let repack = std::env::var("BURITI_UMT5_REPACK").map_or(true, |v| v.trim() != "0");
    let m = Umt5::load(std::path::Path::new(&p), repack).expect("loads");
    let texts: Vec<String> = std::env::var("BURITI_UMT5_TEXTS").ok().and_then(|t| serde_json::from_str(&t).ok()).unwrap_or_else(|| {
        ["a red ball rolling on green grass, sunny day", "A cat walks on the beach at sunset", "Um gato anda na praia ao pôr do sol.", "colour bars of a television test pattern with a red circle in the middle", ""]
            .iter()
            .map(|s| s.to_string())
            .collect()
    });
    let ne = m.cfg.n_embd;
    let mut rows = Vec::new();
    for t in &texts {
        let ids = m.tokenize(t);
        let (h, len) = m.encode(t).expect("encodes");
        assert!(h.iter().all(|v| v.is_finite()), "values that are not finite");
        let norms: Vec<f64> = (0..len).map(|i| h[i * ne..(i + 1) * ne].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt()).collect();
        println!("{t:?}: {} ids {ids:?}; {len} rows, norm of the first {:.3}, of the last {:.3}", ids.len(), norms.first().copied().unwrap_or(0.0), norms.last().copied().unwrap_or(0.0));
        rows.push(serde_json::json!({ "text": t, "ids": ids, "len": len, "dim": ne, "hidden": h[..len * ne].to_vec() }));
    }
    std::fs::write(&out, serde_json::to_string(&serde_json::json!({ "repack": repack, "rows": rows })).unwrap()).unwrap();
    println!("wrote {out}");
}
