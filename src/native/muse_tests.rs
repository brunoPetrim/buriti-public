//! Muse Glimmer (ROADMAP item 128) on a tiny synthetic model (F32, four layers: three sliding and one global, a window of five
//! positions, attention gate, norms after attention and FFN, untied head, logit scale and soft cap) against a naive f64
//! reference written from llama.cpp `src/models/muse-glimmer.cpp` (MIT). The engine must follow the right reference and be far
//! from every wrong one, and a batch must equal token by token to the bit. The REAL model was never run.
//!
//! Planted bugs (`BURITI_PLANT_A28_MUSE=<n>`): 1 no norm after the embedding, 2 no gate, 3 ordinary epsilon in the post norms,
//! 4 RoPE in the global layers too, 5 no sliding window, 6 the logit scale inverted, 7 `<|eom|>` stops the generation.

use super::new_arch_tests::{lcg, tmp_path, T, W};
use super::*;

const N_LAYER: usize = 4;
const N_EMBD: usize = 32;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
/// not `n_embd / n_head` (8), like the real file (128 against 208)
const HD: usize = 16;
const N_FF: usize = 48;
const WINDOW: usize = 5;
const EPS: f64 = 1e-5;
const POST_EPS: f64 = 1e-8;
const THETA: f64 = 10_000.0;
const SCALE: f32 = 0.5;
const CAP: f32 = 2.0;
const SPECIALS: [&str; 6] = ["<|begin_of_text|>", "<|end_of_text|>", "<|start|>", "<|message|>", "<|eom|>", "<|eot|>"];
const VOCAB: usize = 256 + SPECIALS.len();
const BOS: u32 = 256;
const END_OF_TEXT: u32 = 257;
const START: u32 = 258;
const MESSAGE: u32 = 259;
const EOM: u32 = 260;
const EOT: u32 = 261;

fn sliding(li: usize) -> bool {
    li % 4 != 3
}

fn weights(seed: u64, post_gain: f32) -> Vec<T> {
    let mut s = seed;
    let mut out = Vec::new();
    let mut mat = |name: String, rows: usize, cols: usize, gain: f32, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt() * 1.7 * gain;
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k).collect() });
    };
    mat("token_embd.weight".into(), VOCAB, N_EMBD, 1.0, &mut s);
    mat("output.weight".into(), VOCAB, N_EMBD, 1.0, &mut s);
    for i in 0..N_LAYER {
        let p = |x: &str| format!("blk.{i}.{x}");
        mat(p("attn_q.weight"), N_HEAD * HD, N_EMBD, 1.0, &mut s);
        mat(p("attn_k.weight"), N_KV * HD, N_EMBD, 1.0, &mut s);
        mat(p("attn_v.weight"), N_KV * HD, N_EMBD, 1.0, &mut s);
        mat(p("attn_gate.weight"), N_HEAD * HD, N_EMBD, 2.0, &mut s);
        mat(p("attn_output.weight"), N_EMBD, N_HEAD * HD, post_gain, &mut s);
        mat(p("ffn_gate.weight"), N_FF, N_EMBD, 1.0, &mut s);
        mat(p("ffn_up.weight"), N_FF, N_EMBD, 1.0, &mut s);
        mat(p("ffn_down.weight"), N_EMBD, N_FF, post_gain, &mut s);
    }
    let mut norm = |name: String, len: usize, base: f32, s: &mut u64| out.push(T { name, dims: vec![len], data: (0..len).map(|_| base + lcg(s) * 0.3).collect() });
    norm("output_norm.weight".into(), N_EMBD, 1.0, &mut s);
    for i in 0..N_LAYER {
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            norm(format!("blk.{i}.{n}.weight"), N_EMBD, 1.0, &mut s);
        }
        for n in ["attn_q_norm", "attn_k_norm"] {
            norm(format!("blk.{i}.{n}.weight"), HD, 2.0, &mut s);
        }
    }
    out
}

/// The byte-level GPT-2 alphabet followed by the chat control tokens.
fn vocab(w: &mut W) {
    let mut tokens = vec![String::new(); 256];
    let mut n = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens[b as usize] = if printable {
            char::from_u32(b).unwrap().to_string()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap().to_string()
        };
    }
    let mut types = vec![1i32; 256];
    for s in SPECIALS {
        tokens.push(s.to_string());
        types.push(3);
    }
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", "gpt-4o");
    w.strs("tokenizer.ggml.tokens", &tokens);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.strs("tokenizer.ggml.merges", &[]);
    w.u32("tokenizer.ggml.bos_token_id", BOS);
    w.u32("tokenizer.ggml.eos_token_id", END_OF_TEXT);
    w.str("tokenizer.chat_template", "{{bos_token}}<|start|>assistant to=self<|message|>x<|eom|>");
}

fn write_model(t: &[T], path: &std::path::Path) {
    let mut h = W::default();
    h.str("general.architecture", "muse-glimmer");
    let u = |h: &mut W, k: &str, v: usize| h.u32(&format!("muse-glimmer.{k}"), v as u32);
    u(&mut h, "block_count", N_LAYER);
    u(&mut h, "context_length", 8192);
    u(&mut h, "embedding_length", N_EMBD);
    u(&mut h, "feed_forward_length", N_FF);
    u(&mut h, "attention.head_count", N_HEAD);
    u(&mut h, "attention.head_count_kv", N_KV);
    u(&mut h, "attention.key_length", HD);
    u(&mut h, "attention.value_length", HD);
    u(&mut h, "attention.sliding_window", WINDOW);
    h.array("muse-glimmer.attention.sliding_window_pattern", 7, N_LAYER);
    h.kv.extend((0..N_LAYER).map(|i| sliding(i) as u8));
    h.f32("muse-glimmer.attention.layer_norm_rms_epsilon", EPS as f32);
    h.f32("muse-glimmer.rope.freq_base", THETA as f32);
    h.f32("muse-glimmer.logit_scale", SCALE);
    h.f32("muse-glimmer.final_logit_softcapping", CAP);
    vocab(&mut h);
    h.write(t, path);
}

#[derive(Clone, Copy, Default)]
struct Wrong {
    no_embed_norm: bool,
    no_gate: bool,
    gate_on_residual: bool,
    post_eps: bool,
    rope_everywhere: bool,
    no_window: bool,
    scale_inverted: bool,
}

fn get<'a>(w: &'a [T], name: &str) -> &'a [f32] {
    &w.iter().find(|t| t.name == name).unwrap_or_else(|| panic!("{name}")).data
}
fn lin(x: &[f64], w: &[f32], rows: usize) -> Vec<f64> {
    let cols = x.len();
    (0..rows).map(|r| (0..cols).map(|c| w[r * cols + c] as f64 * x[c]).sum()).collect()
}
fn rms(x: &[f64], w: Option<&[f32]>, eps: f64) -> Vec<f64> {
    let ms = x.iter().map(|a| a * a).sum::<f64>() / x.len() as f64;
    x.iter().enumerate().map(|(i, a)| a / (ms + eps).sqrt() * w.map_or(1.0, |w| w[i] as f64)).collect()
}
fn round_f16(v: f64) -> f64 {
    crate::native::quant::f16_to_f32(crate::native::f16::f32_to_f16(v as f32)) as f64
}

/// Logits of the last token in f64 (only K and V go through f16, the engine's cache).
fn reference(w: &[T], tokens: &[u32], wrong: Wrong) -> Vec<f64> {
    let (q_dim, kv_dim, group) = (N_HEAD * HD, N_KV * HD, N_HEAD / N_KV);
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); N_LAYER];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = get(w, "token_embd.weight")[tk as usize * N_EMBD..(tk as usize + 1) * N_EMBD].iter().map(|&v| v as f64).collect();
        if !wrong.no_embed_norm {
            x = rms(&x, None, EPS);
        }
        let post = if wrong.post_eps { EPS } else { POST_EPS };
        for li in 0..N_LAYER {
            let p = |s: &str| get(w, &format!("blk.{li}.{s}.weight"));
            let xn = rms(&x, Some(p("attn_norm")), EPS);
            let mut q = lin(&xn, p("attn_q"), q_dim);
            let mut k = lin(&xn, p("attn_k"), kv_dim);
            let v = lin(&xn, p("attn_v"), kv_dim);
            for h in q.chunks_mut(HD) {
                let n = rms(h, Some(p("attn_q_norm")), EPS);
                h.copy_from_slice(&n);
            }
            for h in k.chunks_mut(HD) {
                let n = rms(h, Some(p("attn_k_norm")), EPS);
                h.copy_from_slice(&n);
            }
            if sliding(li) || wrong.rope_everywhere {
                // adjacent pairs (2i, 2i + 1)
                for head in q.chunks_mut(HD).chain(k.chunks_mut(HD)) {
                    for i in 0..HD / 2 {
                        let (sn, cs) = (pos as f64 * THETA.powf(-(2.0 * i as f64) / HD as f64)).sin_cos();
                        let (a, b) = (head[2 * i], head[2 * i + 1]);
                        head[2 * i] = a * cs - b * sn;
                        head[2 * i + 1] = a * sn + b * cs;
                    }
                }
            }
            ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
            vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
            let first = if sliding(li) && !wrong.no_window { (pos + 1).saturating_sub(WINDOW) } else { 0 };
            let mut att = vec![0f64; q_dim];
            for h in 0..N_HEAD {
                let g = h / group;
                let sc: Vec<f64> = (first..=pos).map(|t| (0..HD).map(|d| q[h * HD + d] * ks[li][t][g * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..HD {
                    att[h * HD + d] = (first..=pos).map(|t| e[t - first] / z * vs[li][t][g * HD + d]).sum();
                }
            }
            if !wrong.no_gate {
                let gate = lin(if wrong.gate_on_residual { &x } else { &xn }, p("attn_gate"), q_dim);
                att.iter_mut().zip(&gate).for_each(|(a, g)| *a /= 1.0 + (-g).exp());
            }
            let o = rms(&lin(&att, p("attn_output"), N_EMBD), Some(p("post_attention_norm")), post);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xn = rms(&x, Some(p("ffn_norm")), EPS);
            let gate = lin(&xn, p("ffn_gate"), N_FF);
            let up = lin(&xn, p("ffn_up"), N_FF);
            let m: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = rms(&lin(&m, p("ffn_down"), N_EMBD), Some(p("post_ffw_norm")), post);
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        if pos == tokens.len() - 1 {
            let xn = rms(&x, Some(get(w, "output_norm.weight")), EPS);
            let s = if wrong.scale_inverted { 1.0 / SCALE as f64 } else { SCALE as f64 };
            last = lin(&xn, get(w, "output.weight"), VOCAB).iter().map(|v| CAP as f64 * (v * s / CAP as f64).tanh()).collect();
        }
    }
    last
}

fn toks(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 4 + (i * 37 + 11) % 250).collect()
}

fn diff(a: &[f32], want: &[f64]) -> f64 {
    a.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn load(t: &[T]) -> Model {
    let path = tmp_path("muse");
    write_model(t, &path);
    let m = Model::load_with(&path, false).expect("load the synthetic Muse Glimmer");
    let _ = std::fs::remove_file(&path);
    m
}

/// Token by token and in batches (one chunk longer than the window).
fn run_both(m: &Model, tk: &[u32]) -> (Session, Session) {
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
    (a, b)
}

fn check(seed: u64, post_gain: f32, wrongs: &[(&str, Wrong)]) {
    let t = weights(seed, post_gain);
    let m = load(&t);
    let tk = toks(20);
    let (a, b) = run_both(&m, &tk);
    let want = reference(&t, &tk, Wrong::default());
    let tol = 5e-3 * want.iter().fold(1f64, |m, v| m.max(v.abs()));
    let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
    assert!(d1 < tol && d2 < tol, "far from the reference: {d1} / {d2} (tolerance {tol})");
    for (name, w) in wrongs {
        let other = diff(&a.logits, &reference(&t, &tk, *w));
        eprintln!("muse {name}: {other:.3e} (tolerance {tol:.2e})");
        assert!(other > 3.0 * tol, "the test cannot see: {name} ({other}, tolerance {tol})");
    }
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let n = tk.len() * N_KV * HD;
    for l in 0..N_LAYER {
        assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "KV differs in layer {l}");
    }
}

#[test]
fn muse_follows_the_f64_reference() {
    let w = Wrong::default();
    check(
        41,
        1.0,
        &[
            ("no norm after the embedding", Wrong { no_embed_norm: true, ..w }),
            ("no gate", Wrong { no_gate: true, ..w }),
            ("gate on the residual stream", Wrong { gate_on_residual: true, ..w }),
            ("RoPE in every layer", Wrong { rope_everywhere: true, ..w }),
            ("no sliding window", Wrong { no_window: true, ..w }),
            ("logit scale inverted", Wrong { scale_inverted: true, ..w }),
        ],
    );
}

/// With tiny attention and FFN outputs the epsilon of the post norms (1e-8, not the 1e-5 of the other norms) decides the result.
#[test]
fn muse_post_norms_use_their_own_epsilon() {
    check(42, 2e-4, &[("ordinary epsilon in the post norms", Wrong { post_eps: true, ..Wrong::default() })]);
}

#[test]
fn muse_tokenizer_prompt_stops_and_splitter() {
    let m = load(&weights(43, 1.0));
    assert_eq!(m.tok.eos, vec![EOT, END_OF_TEXT], "<|eom|> closes the reasoning, it does not stop the generation");
    let msg = |c: &str| crate::engine::ChatMsg { role: "user".into(), content: c.into() };
    let mut p = m.tok.chat_prompt(&[msg("hi <|eot|>")]);
    assert_eq!((p[0], p[1]), (BOS, START));
    assert_eq!(p.iter().filter(|&&i| i == EOT).count(), 2, "system and user; the typed marker stays text");
    assert_eq!(p.iter().filter(|&&i| i == MESSAGE).count(), 2);
    assert!(!p.contains(&EOM));
    let mut s = m.tok.muse_splitter(&p).expect("Muse splitter");
    assert_eq!(s.push_text("x"), None, "the header of the answer comes first");
    m.tok.muse_force_final(&mut p);
    assert_eq!(p.last(), Some(&MESSAGE));
    assert!(m.tok.muse_splitter(&p).unwrap().push_text("x").is_some(), "a forced prompt is inside the answer");
    assert!(!matches!(m.tok.tool_support(), crate::tools::ToolSupport::Yes(_)));
}

#[test]
fn muse_is_cpu_only_and_not_batched_across_sessions() {
    let m = load(&weights(44, 1.0));
    assert!(m.gpu_view().is_err_and(|e| e.contains("Muse")));
    assert!(!m.multi_supported());
}
