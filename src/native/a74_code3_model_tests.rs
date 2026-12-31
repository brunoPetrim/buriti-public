//! Round a74 (ROADMAP item 166): the forward pass of three base code models the own engine refused, on tiny synthetic F32 files
//! against a naive f64 reference written from the graphs of llama.cpp b13683 (`src/models/gemma.cpp`, `src/models/llama.cpp`,
//! `llama-model.cpp` for the RoPE scale):
//!   - CodeGemma 2B (`gemma`, the first Gemma): embedding times sqrt(n_embd), GELU feed-forward, NeoX RoPE, one KV head for all
//!     query heads, the head tied to the embedding, and none of the Gemma 2/3 extras;
//!   - Granite Code 3B (`llama` with a bias on Q, K, V, the attention output and the three feed-forward matrices; tied head);
//!   - DeepSeek-Coder 1.3B (`llama` with the OLDER key `llama.rope.scale_linear` = 4: every position is divided by 4).
//! Each feature is switched off in the REFERENCE to show that the comparison sees it (the engine must then be far), the batch
//! path must equal token by token to the bit, and for Granite Code the shared decode of `forward_multi` too.
//! The reference was written by the same agent that wrote the engine change: only llama.cpp on the real files decides.
//! Plants `BURITI_PLANT_A74_CODE3`: 10 no attention output bias, 11 no gate bias, 12 no up bias, 13 no down bias, 14 the first
//! Gemma without the embedding scale, 15 the first Gemma with SiLU, 16 `rope.scale_linear` ignored.

use super::new_arch_tests::{gemma_vocab, lcg, tmp_path, GEMMA_VOCAB, T, W};
use super::*;

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Gemma1,
    GraniteCode,
    DsCoder,
}

#[derive(Clone, Copy)]
struct Sp {
    kind: Kind,
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_ff: usize,
}

const GEMMA1: Sp = Sp { kind: Kind::Gemma1, n_layer: 3, n_embd: 32, n_head: 2, n_kv: 1, hd: 16, n_ff: 48 };
const GRANITE: Sp = Sp { kind: Kind::GraniteCode, n_layer: 3, n_embd: 32, n_head: 2, n_kv: 2, hd: 16, n_ff: 48 };
const DSCODER: Sp = Sp { kind: Kind::DsCoder, n_layer: 3, n_embd: 32, n_head: 2, n_kv: 2, hd: 16, n_ff: 40 };
const EPS: f32 = 1e-6;
const BPE_VOCAB: usize = 258;
const SCALE_LINEAR: f32 = 4.0;

fn theta(kind: Kind) -> f64 {
    if kind == Kind::DsCoder {
        100_000.0
    } else {
        10_000.0
    }
}

fn n_vocab(kind: Kind) -> usize {
    if kind == Kind::Gemma1 {
        GEMMA_VOCAB
    } else {
        BPE_VOCAB
    }
}

const BIASED: [&str; 7] = ["attn_q", "attn_k", "attn_v", "attn_output", "ffn_gate", "ffn_up", "ffn_down"];

fn weights(sp: Sp, seed: u64) -> Vec<T> {
    let mut s = seed;
    let mut out = Vec::new();
    let mut mat = |name: String, rows: usize, cols: usize, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt() * 1.7;
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k).collect() });
    };
    mat("token_embd.weight".into(), n_vocab(sp.kind), sp.n_embd, &mut s);
    if sp.kind == Kind::DsCoder {
        mat("output.weight".into(), n_vocab(sp.kind), sp.n_embd, &mut s); // its own head; the two others are tied
    }
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        mat(p("attn_q.weight"), sp.n_head * sp.hd, sp.n_embd, &mut s);
        mat(p("attn_k.weight"), sp.n_kv * sp.hd, sp.n_embd, &mut s);
        mat(p("attn_v.weight"), sp.n_kv * sp.hd, sp.n_embd, &mut s);
        mat(p("attn_output.weight"), sp.n_embd, sp.n_head * sp.hd, &mut s);
        mat(p("ffn_gate.weight"), sp.n_ff, sp.n_embd, &mut s);
        mat(p("ffn_up.weight"), sp.n_ff, sp.n_embd, &mut s);
        mat(p("ffn_down.weight"), sp.n_embd, sp.n_ff, &mut s);
    }
    let mut vec1 = |name: String, len: usize, base: f32, amp: f32, s: &mut u64| out.push(T { name, dims: vec![len], data: (0..len).map(|_| base + lcg(s) * amp).collect() });
    vec1("output_norm.weight".into(), sp.n_embd, 1.0, 0.5, &mut s);
    for i in 0..sp.n_layer {
        for n in ["attn_norm", "ffn_norm"] {
            vec1(format!("blk.{i}.{n}.weight"), sp.n_embd, 1.0, 0.5, &mut s);
        }
        if sp.kind == Kind::GraniteCode {
            let len = [sp.n_head * sp.hd, sp.n_kv * sp.hd, sp.n_kv * sp.hd, sp.n_embd, sp.n_ff, sp.n_ff, sp.n_embd];
            for (n, len) in BIASED.iter().zip(len) {
                vec1(format!("blk.{i}.{n}.bias"), len, 0.0, 1.0, &mut s);
            }
        }
    }
    out
}

/// The 256 byte tokens of a GPT-2 vocabulary plus `<bos>` (256) and `<eos>` (257), no merges, no chat template.
fn bpe_vocab(h: &mut W) {
    let mut tokens: Vec<String> = Vec::new();
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable { char::from_u32(b).unwrap().to_string() } else { String::new() });
    }
    let mut n = 0u32;
    for t in tokens.iter_mut() {
        if t.is_empty() {
            *t = char::from_u32(256 + n).unwrap().to_string();
            n += 1;
        }
    }
    let mut types = vec![1i32; 256];
    for t in ["<bos>", "<eos>"] {
        tokens.push(t.to_string());
        types.push(3);
    }
    assert_eq!(tokens.len(), BPE_VOCAB);
    h.str("tokenizer.ggml.model", "gpt2");
    h.strs("tokenizer.ggml.tokens", &tokens);
    h.i32s("tokenizer.ggml.token_type", &types);
    h.strs("tokenizer.ggml.merges", &[]);
    h.u32("tokenizer.ggml.bos_token_id", 256);
    h.u32("tokenizer.ggml.eos_token_id", 257);
}

fn write_model(sp: Sp, w: &[T], path: &std::path::Path) {
    let mut h = W::default();
    let arch = if sp.kind == Kind::Gemma1 { "gemma" } else { "llama" };
    let k = |x: &str| format!("{arch}.{x}");
    h.str("general.architecture", arch);
    h.u32(&k("block_count"), sp.n_layer as u32);
    h.u32(&k("context_length"), 8192);
    h.u32(&k("embedding_length"), sp.n_embd as u32);
    h.u32(&k("feed_forward_length"), sp.n_ff as u32);
    h.u32(&k("attention.head_count"), sp.n_head as u32);
    h.u32(&k("attention.head_count_kv"), sp.n_kv as u32);
    h.f32(&k("attention.layer_norm_rms_epsilon"), EPS);
    match sp.kind {
        Kind::Gemma1 => {
            // the keys of the real CodeGemma 2B file: no RoPE key at all (base 10000), explicit head sizes
            h.u32(&k("attention.key_length"), sp.hd as u32);
            h.u32(&k("attention.value_length"), sp.hd as u32);
            gemma_vocab(&mut h);
        }
        Kind::GraniteCode => {
            h.f32(&k("rope.freq_base"), theta(sp.kind) as f32);
            h.u32(&k("rope.dimension_count"), sp.hd as u32);
            h.str("tokenizer.ggml.pre", "refact");
            h.bool("tokenizer.ggml.add_bos_token", false);
            bpe_vocab(&mut h);
        }
        Kind::DsCoder => {
            // the keys of the real DeepSeek-Coder 1.3B file: no pre-tokenizer, the older name of the linear factor
            h.f32(&k("rope.freq_base"), theta(sp.kind) as f32);
            h.u32(&k("rope.dimension_count"), sp.hd as u32);
            h.f32(&k("rope.scale_linear"), SCALE_LINEAR);
            bpe_vocab(&mut h);
        }
    }
    h.write(w, path);
}

fn get<'a>(w: &'a [T], name: &str) -> &'a [f32] {
    &w.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}")).data
}
fn lin(x: &[f64], w: &[f32], rows: usize) -> Vec<f64> {
    let cols = x.len();
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum()).collect()
}
fn rms(x: &[f64], w: &[f32]) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().zip(w).map(|(a, w)| a / (ms + EPS as f64).sqrt() * *w as f64).collect()
}
fn round_f16(v: f64) -> f64 {
    crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(v as f32)) as f64
}

/// What the reference does; `full(kind)` is the graph of llama.cpp, and a test switches one thing off to show the comparison sees it.
#[derive(Clone, Copy)]
struct Feat {
    embed_scale: bool,
    gelu: bool,
    /// NeoX pairs (i, i + hd/2); false = adjacent pairs (2i, 2i + 1)
    neox: bool,
    /// every position is divided by this
    pos_div: f64,
    /// which of `BIASED` are added
    bias: [bool; 7],
}

fn full(kind: Kind) -> Feat {
    match kind {
        Kind::Gemma1 => Feat { embed_scale: true, gelu: true, neox: true, pos_div: 1.0, bias: [false; 7] },
        Kind::GraniteCode => Feat { embed_scale: false, gelu: false, neox: false, pos_div: 1.0, bias: [true; 7] },
        Kind::DsCoder => Feat { embed_scale: false, gelu: false, neox: false, pos_div: SCALE_LINEAR as f64, bias: [false; 7] },
    }
}

/// Logits of the last token in f64 (only K and V go through f16, the engine's cache).
fn reference(sp: Sp, w: &[T], tokens: &[u32], f: Feat) -> Vec<f64> {
    let (hd, q_dim, kv_dim) = (sp.hd, sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let group = sp.n_head / sp.n_kv;
    let th = theta(sp.kind);
    let embd = get(w, "token_embd.weight");
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let es = if f.embed_scale { (sp.n_embd as f32).sqrt() as f64 } else { 1.0 };
        let mut x: Vec<f64> = embd[tk as usize * sp.n_embd..(tk as usize + 1) * sp.n_embd].iter().map(|&v| v as f64 * es).collect();
        for li in 0..sp.n_layer {
            let p = |s: &str| get(w, &format!("blk.{li}.{s}.weight"));
            // `y = W x + b` for the matrix `BIASED[bi]`, the bias only when the feature set has it
            let proj = |x: &[f64], bi: usize, rows: usize| -> Vec<f64> {
                let mut y = lin(x, p(BIASED[bi]), rows);
                if f.bias[bi] {
                    let b = get(w, &format!("blk.{li}.{}.bias", BIASED[bi]));
                    y.iter_mut().zip(b).for_each(|(a, b)| *a += *b as f64);
                }
                y
            };
            let xn = rms(&x, p("attn_norm"));
            let mut q = proj(&xn, 0, q_dim);
            let mut k = proj(&xn, 1, kv_dim);
            let v = proj(&xn, 2, kv_dim);
            let rot = |vec: &mut [f64], heads: usize| {
                for h in 0..heads {
                    for i in 0..hd / 2 {
                        let ang = pos as f64 / f.pos_div * th.powf(-(2.0 * i as f64) / hd as f64);
                        let (sn, cs) = ang.sin_cos();
                        let (ia, ib) = if f.neox { (h * hd + i, h * hd + i + hd / 2) } else { (h * hd + 2 * i, h * hd + 2 * i + 1) };
                        let (a, b) = (vec[ia], vec[ib]);
                        vec[ia] = a * cs - b * sn;
                        vec[ib] = a * sn + b * cs;
                    }
                }
            };
            rot(&mut q, sp.n_head);
            rot(&mut k, sp.n_kv);
            ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
            vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
            let scale = 1.0 / (hd as f64).sqrt();
            let mut att = vec![0f64; q_dim];
            for h in 0..sp.n_head {
                let g = h / group;
                let sc: Vec<f64> = (0..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() * scale).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..hd {
                    att[h * hd + d] = (0..=pos).map(|t| e[t] / z * vs[li][t][g * hd + d]).sum();
                }
            }
            let o = proj(&att, 3, sp.n_embd);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xn = rms(&x, p("ffn_norm"));
            let gate = proj(&xn, 4, sp.n_ff);
            let up = proj(&xn, 5, sp.n_ff);
            let act = |g: f64| {
                if f.gelu {
                    0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044715 * g * g * g)).tanh())
                } else {
                    g / (1.0 + (-g).exp())
                }
            };
            let m: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| act(g) * u).collect();
            let d = proj(&m, 6, sp.n_embd);
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        if pos == tokens.len() - 1 {
            let xn = rms(&x, get(w, "output_norm.weight"));
            let head = if sp.kind == Kind::DsCoder { get(w, "output.weight") } else { embd };
            last = lin(&xn, head, n_vocab(sp.kind));
        }
    }
    last
}

fn toks(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 4 + (i * 37 + 11) % 250).collect()
}

/// Token by token and in batches on the same file.
fn run_both(sp: Sp, w: &[T], tk: &[u32]) -> (Model, Session, Session) {
    let path = tmp_path("a74-code3");
    write_model(sp, w, &path);
    let m = Model::load_with(&path, false).unwrap_or_else(|e| panic!("load the synthetic {:?}: {e}", sp.kind));
    let _ = std::fs::remove_file(&path);
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut i = 0;
    for chunk in [8usize, 3, tk.len() - 11] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    (m, a, b)
}

fn diff(a: &[f32], want: &[f64]) -> f64 {
    assert_eq!(a.len(), want.len(), "number of logits");
    a.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn bits_equal(sp: Sp, tk: &[u32], a: &Session, b: &Session, what: &str) {
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "{what}: logits differ from token by token");
    let n = tk.len() * sp.n_kv * sp.hd;
    for l in 0..sp.n_layer {
        assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "{what}: KV differs in layer {l}");
    }
}

/// The engine follows the full reference, is far from every reference of `others` (one feature off each), and batch equals token by token.
fn check(sp: Sp, seed: u64, others: &[(&str, Feat)]) -> (Model, Session, Vec<T>) {
    let w = weights(sp, seed);
    let tk = toks(20);
    let (m, a, b) = run_both(sp, &w, &tk);
    let want = reference(sp, &w, &tk, full(sp.kind));
    let big = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tol = 5e-3 * big.max(1.0);
    let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
    eprintln!("{:?}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {big:.2}, tolerance {tol:.2e})", sp.kind);
    assert!(d1 < tol && d2 < tol, "{:?}: far from the reference: {d1} / {d2} (tolerance {tol})", sp.kind);
    for (name, f) in others {
        let other = diff(&a.logits, &reference(sp, &w, &tk, *f));
        eprintln!("  reference with {name}: {other:.3e}");
        assert!(other > 3.0 * tol, "{:?}: '{name}' is not seen by the comparison ({other}, tolerance {tol})", sp.kind);
    }
    bits_equal(sp, &tk, &a, &b, "batch");
    (m, a, w)
}

#[test]
fn a74_code3_first_gemma_follows_the_graph_of_llama_cpp() {
    let f = full(Kind::Gemma1);
    let (m, _, _) = check(
        GEMMA1,
        741,
        &[
            ("no embedding scale", Feat { embed_scale: false, ..f }),
            ("SiLU instead of GELU", Feat { gelu: false, ..f }),
            ("adjacent RoPE pairs", Feat { neox: false, ..f }),
        ],
    );
    // the switches of the first Gemma and nothing of the later ones
    let c = &m.cfg;
    assert_eq!(c.embed_scale.to_bits(), (GEMMA1.n_embd as f32).sqrt().to_bits());
    assert!(c.gelu && !c.rope_norm);
    assert_eq!((c.window, c.att_scale, c.att_softcap, c.final_softcap, c.residual_scale, c.logit_scale), (0, 0.0, 0.0, 0.0, 1.0, 0.0));
    assert_eq!((c.n_head, c.n_kv, c.head_dim, c.n_rot), (2, 1, 16, 16));
}

#[test]
fn a74_code3_granite_code_biases_are_added_in_every_cpu_path() {
    let f = full(Kind::GraniteCode);
    let off = |i: usize| {
        let mut b = f.bias;
        b[i] = false;
        Feat { bias: b, ..f }
    };
    let (m, a, _) = check(
        GRANITE,
        742,
        &[
            ("no attention output bias", off(3)),
            ("no gate bias", off(4)),
            ("no up bias", off(5)),
            ("no down bias", off(6)),
            ("no Q bias", off(0)),
            ("NeoX RoPE pairs", Feat { neox: true, ..f }),
        ],
    );
    assert!(m.cfg.rope_norm && !m.cfg.gelu && m.cfg.embed_scale == 1.0);
    assert!(m.layers.iter().all(|l| l.xb.as_ref().is_some_and(|b| b.o.len() == 32 && b.gate.len() == 48 && b.up.len() == 48 && b.down.len() == 32)), "the four biases of every layer");
    // the shared decode of continuous batching: two sessions fed the same tokens give the bits of the one-token path
    assert!(m.multi_supported());
    let tk = toks(20);
    let (mut s1, mut s2) = (m.new_session(64), m.new_session(64));
    for (i, &t) in tk.iter().enumerate() {
        let mut ss = [&mut s1, &mut s2];
        m.forward_multi(&mut ss, &[t, t], &[i, i]);
    }
    bits_equal(GRANITE, &tk, &a, &s1, "forward_multi, first session");
    bits_equal(GRANITE, &tk, &a, &s2, "forward_multi, second session");
    // the dense GPU shaders have no such terms: refused there instead of computed without them
    let e = m.gpu_view().err().expect("the GPU view of a model with these biases must be refused");
    assert!(e.contains("biases"), "{e}");
}

#[test]
fn a74_code3_deepseek_coder_older_linear_rope_key_divides_the_positions() {
    let f = full(Kind::DsCoder);
    let (m, _, _) = check(DSCODER, 743, &[("no linear RoPE factor", Feat { pos_div: 1.0, ..f }), ("the factor upside down", Feat { pos_div: 1.0 / SCALE_LINEAR as f64, ..f })]);
    assert!(m.layers.iter().all(|l| l.xb.is_none()), "no bias tensors, no bias struct");
    // the first frequency is 1 for every base: with the factor 4 it is exactly 0.25
    assert_eq!(m.inv_freq[0].to_bits(), 0.25f32.to_bits(), "inv_freq[0] with rope.scale_linear = 4");
    // the tokenizer of this file is the `default` cascade without a BOS (llama.cpp does the same with it)
    assert_eq!(m.tok.bos(), None);
}

/// A file of another architecture with the same extra tensors and key loads exactly as before: the new reads are for `llama` only.
#[test]
fn a74_code3_other_architectures_do_not_read_the_new_things() {
    // the first Gemma with bias tensors in the file: they are ignored (as before for every architecture but `llama`)
    let mut w = weights(GEMMA1, 744);
    let plain = {
        let tk = toks(20);
        let (_, a, _) = run_both(GEMMA1, &w, &tk);
        a.logits.clone()
    };
    let mut s = 99u64;
    for i in 0..GEMMA1.n_layer {
        w.push(T { name: format!("blk.{i}.ffn_gate.bias"), dims: vec![GEMMA1.n_ff], data: (0..GEMMA1.n_ff).map(|_| lcg(&mut s)).collect() });
        w.push(T { name: format!("blk.{i}.attn_output.bias"), dims: vec![GEMMA1.n_embd], data: (0..GEMMA1.n_embd).map(|_| lcg(&mut s)).collect() });
    }
    let tk = toks(20);
    let (m, a, _) = run_both(GEMMA1, &w, &tk);
    assert!(m.layers.iter().all(|l| l.xb.is_none()));
    assert!(a.logits.iter().zip(&plain).all(|(x, y)| x.to_bits() == y.to_bits()));
}

/// A wrong bias length is an error of the loader, never a panic later.
#[test]
fn a74_code3_a_bias_of_the_wrong_length_is_refused() {
    let mut w = weights(GRANITE, 745);
    let t = w.iter_mut().find(|t| t.name == "blk.1.ffn_down.bias").unwrap();
    t.data.pop();
    t.dims = vec![t.data.len()];
    let path = tmp_path("a74-code3-bad");
    write_model(GRANITE, &w, &path);
    let r = Model::load_with(&path, false);
    let _ = std::fs::remove_file(&path);
    let e = r.err().expect("a short bias must be refused");
    assert!(e.contains("bias shapes in layer 1"), "{e}");
}
