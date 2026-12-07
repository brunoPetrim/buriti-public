//! GLM-OCR text model (`glm4` architecture) against a naive f64 reference on a synthetic F32 model with the same structure
//! (norms before AND after attention and FFN, fused gate/up, plain M-RoPE with three sections, a next-token-prediction layer
//! at the end that must be ignored). Same method as `new_arch_tests.rs`: perturbed references must be far from the engine.
//! No model file is needed.

use super::{
    new_arch_tests::{lcg, tmp_path, T, W},
    ImageSpan, Model,
};

const N_EMBD: usize = 32;
const N_HEAD: usize = 4;
const N_KV: usize = 2;
const HD: usize = 16;
const N_FF: usize = 24;
const N_LAYER: usize = 3; // plus one NextN layer in the file
const SECTIONS: [usize; 3] = [3, 3, 2]; // sums to HD / 2
const EPS: f32 = 1e-5;
const THETA: f64 = 10000.0;
const SPECIALS: [&str; 9] = ["<|endoftext|>", "[gMASK]", "<sop>", "<|system|>", "<|user|>", "<|assistant|>", "<|begin_of_image|>", "<|end_of_image|>", "<|image|>"];
const V: usize = 256 + SPECIALS.len();
const TEMPLATE: &str = "[gMASK]<sop>\n{%- for m in messages %}<|user|>\n{{ m.content }}<|assistant|>\n{%- endfor -%}";

fn vocab(w: &mut W) {
    let mut tokens: Vec<String> = Vec::new();
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        tokens.push(if printable { char::from_u32(b).unwrap().to_string() } else { String::new() });
    }
    let mut n = 0u32;
    for t in tokens.iter_mut().filter(|t| t.is_empty()) {
        *t = char::from_u32(256 + n).unwrap().to_string();
        n += 1;
    }
    let mut types = vec![1i32; 256];
    for s in SPECIALS {
        tokens.push(s.to_string());
        types.push(3);
    }
    w.str("tokenizer.ggml.model", "gpt2");
    w.str("tokenizer.ggml.pre", "chatglm-bpe");
    w.strs("tokenizer.ggml.tokens", &tokens);
    w.i32s("tokenizer.ggml.token_type", &types);
    w.strs("tokenizer.ggml.merges", &[]);
    w.u32("tokenizer.ggml.eos_token_id", 256);
    w.u32("tokenizer.ggml.bos_token_id", 256);
    w.str("tokenizer.chat_template", TEMPLATE);
}

fn weights(seed: u64) -> Vec<T> {
    let mut s = seed;
    let mut out = Vec::new();
    let mut mat = |name: String, rows: usize, cols: usize, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt() * 1.7;
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k).collect() });
    };
    mat("token_embd.weight".into(), V, N_EMBD, &mut s);
    mat("output.weight".into(), V, N_EMBD, &mut s);
    for i in 0..=N_LAYER {
        let p = |x: &str| format!("blk.{i}.{x}");
        mat(p("attn_q.weight"), N_HEAD * HD, N_EMBD, &mut s);
        mat(p("attn_k.weight"), N_KV * HD, N_EMBD, &mut s);
        mat(p("attn_v.weight"), N_KV * HD, N_EMBD, &mut s);
        mat(p("attn_output.weight"), N_EMBD, N_HEAD * HD, &mut s);
        mat(p("ffn_up.weight"), 2 * N_FF, N_EMBD, &mut s);
        mat(p("ffn_down.weight"), N_EMBD, N_FF, &mut s);
    }
    mat(format!("blk.{N_LAYER}.nextn.eh_proj.weight"), N_EMBD, 2 * N_EMBD, &mut s);
    let mut norm = |name: String, s: &mut u64| out.push(T { name, dims: vec![N_EMBD], data: (0..N_EMBD).map(|_| 1.0 + lcg(s) * 0.5).collect() });
    norm("output_norm.weight".into(), &mut s);
    for i in 0..=N_LAYER {
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            norm(format!("blk.{i}.{n}.weight"), &mut s);
        }
    }
    out
}

fn write_model(w: &[T], path: &std::path::Path, sections: Option<[u32; 4]>) {
    let mut h = W::default();
    h.str("general.architecture", "glm4");
    h.u32("glm4.block_count", (N_LAYER + 1) as u32);
    h.u32("glm4.nextn_predict_layers", 1);
    h.u32("glm4.context_length", 8192);
    h.u32("glm4.embedding_length", N_EMBD as u32);
    h.u32("glm4.feed_forward_length", N_FF as u32);
    h.u32("glm4.attention.head_count", N_HEAD as u32);
    h.u32("glm4.attention.head_count_kv", N_KV as u32);
    h.u32("glm4.attention.key_length", HD as u32);
    h.u32("glm4.attention.value_length", HD as u32);
    h.u32("glm4.rope.dimension_count", HD as u32);
    h.f32("glm4.rope.freq_base", THETA as f32);
    h.f32("glm4.attention.layer_norm_rms_epsilon", EPS);
    if let Some(s) = sections {
        h.array("glm4.rope.dimension_sections", 4, 4);
        s.iter().for_each(|x| h.kv.extend(x.to_le_bytes()));
    }
    vocab(&mut h);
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

#[derive(Clone, Copy, Default)]
struct Wrong {
    no_post_attn: bool,
    no_post_ffn: bool,
    /// Qwen3-VL's interleaved axes instead of consecutive sections
    interleaved: bool,
    /// the NextN layer runs too
    with_nextn: bool,
    /// the halves of the fused gate/up swapped
    swap_gate_up: bool,
    adjacent_rope: bool,
    /// one position for every axis (ignores the image grid)
    flat_positions: bool,
}

/// Axis (0 temporal, 1 row, 2 column, 3 unused) of rotary pair `i`.
fn axis(i: usize, interleaved: bool) -> usize {
    if interleaved {
        if i % 3 == 1 && i < 3 * SECTIONS[1] {
            1
        } else if i % 3 == 2 && i < 3 * SECTIONS[2] {
            2
        } else if i % 3 == 0 && i < 3 * SECTIONS[0] {
            0
        } else {
            3
        }
    } else if i < SECTIONS[0] {
        0
    } else if i < SECTIONS[0] + SECTIONS[1] {
        1
    } else if i < SECTIONS[0] + SECTIONS[1] + SECTIONS[2] {
        2
    } else {
        3
    }
}

/// Logits of the last token. `embd[i]` = Some(vector) replaces the embedding of token `i`; `pos[i]` = the three positions.
fn reference(w: &[T], tokens: &[u32], embd: &[Option<Vec<f32>>], pos: &[[usize; 3]], wrong: Wrong) -> Vec<f64> {
    let (q_dim, kv_dim) = (N_HEAD * HD, N_KV * HD);
    let group = N_HEAD / N_KV;
    let table = get(w, "token_embd.weight");
    let n_layer = if wrong.with_nextn { N_LAYER + 1 } else { N_LAYER };
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); n_layer];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    for (i, &tk) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = match &embd[i] {
            Some(e) => e.iter().map(|&v| v as f64).collect(),
            None => table[tk as usize * N_EMBD..(tk as usize + 1) * N_EMBD].iter().map(|&v| v as f64).collect(),
        };
        for li in 0..n_layer {
            let p = |s: &str| get(w, &format!("blk.{li}.{s}.weight"));
            let xn = rms(&x, p("attn_norm"));
            let mut q = lin(&xn, p("attn_q"), q_dim);
            let mut k = lin(&xn, p("attn_k"), kv_dim);
            let v = lin(&xn, p("attn_v"), kv_dim);
            let rot = |vec: &mut [f64], heads: usize| {
                for h in 0..heads {
                    for j in 0..HD / 2 {
                        let a = axis(j, wrong.interleaved);
                        let pp = if wrong.flat_positions { pos[i][0] } else if a < 3 { pos[i][a] } else { 0 };
                        let ang = pp as f64 * THETA.powf(-(2.0 * j as f64) / HD as f64);
                        let (sn, cs) = ang.sin_cos();
                        let (ia, ib) = if wrong.adjacent_rope { (h * HD + 2 * j, h * HD + 2 * j + 1) } else { (h * HD + j, h * HD + j + HD / 2) };
                        let (a, b) = (vec[ia], vec[ib]);
                        vec[ia] = a * cs - b * sn;
                        vec[ib] = a * sn + b * cs;
                    }
                }
            };
            rot(&mut q, N_HEAD);
            rot(&mut k, N_KV);
            ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
            vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
            let mut att = vec![0f64; q_dim];
            for h in 0..N_HEAD {
                let g = h / group;
                let sc: Vec<f64> = (0..=i).map(|t| (0..HD).map(|d| q[h * HD + d] * ks[li][t][g * HD + d]).sum::<f64>() / (HD as f64).sqrt()).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..HD {
                    att[h * HD + d] = (0..=i).map(|t| e[t] / z * vs[li][t][g * HD + d]).sum();
                }
            }
            let mut o = lin(&att, p("attn_output"), N_EMBD);
            if !wrong.no_post_attn {
                o = rms(&o, p("post_attention_norm"));
            }
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xn = rms(&x, p("ffn_norm"));
            let gu = lin(&xn, p("ffn_up"), 2 * N_FF);
            let (gate, up) = if wrong.swap_gate_up { (&gu[N_FF..], &gu[..N_FF]) } else { (&gu[..N_FF], &gu[N_FF..]) };
            let m: Vec<f64> = gate.iter().zip(up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            let mut d = lin(&m, p("ffn_down"), N_EMBD);
            if !wrong.no_post_ffn {
                d = rms(&d, p("post_ffw_norm"));
            }
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        if i == tokens.len() - 1 {
            last = lin(&rms(&x, get(w, "output_norm.weight")), get(w, "output.weight"), V);
        }
    }
    last
}

fn diff(a: &[f32], want: &[f64]) -> f64 {
    a.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn text_tokens(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 33 + (i * 37 + 11) % 90).collect()
}

fn load(w: &[T], tag: &str, sections: Option<[u32; 4]>) -> (Model, std::path::PathBuf) {
    let path = tmp_path(tag);
    write_model(w, &path, sections);
    (Model::load_with(&path, false).expect("load the synthetic GLM"), path)
}

#[test]
fn glm4_text_matches_the_reference_and_sees_every_feature() {
    let w = weights(21);
    let (m, path) = load(&w, "glm4-text", Some([3, 3, 2, 0]));
    let _ = std::fs::remove_file(&path);
    assert_eq!(m.cfg.n_layer, N_LAYER, "the NextN layer is not part of the forward pass");
    assert!(m.is_mrope());
    let tk = text_tokens(14);
    let pos: Vec<[usize; 3]> = (0..tk.len()).map(|i| [i; 3]).collect();
    let none: Vec<Option<Vec<f32>>> = vec![None; tk.len()];
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let mut at = 0;
    for chunk in [5usize, 4, 5] {
        m.forward_batch(&mut b, &tk[at..at + chunk], at, at + chunk == tk.len());
        at += chunk;
    }
    let want = reference(&w, &tk, &none, &pos, Wrong::default());
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tol = 3e-3 * scale.max(1.0);
    let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
    eprintln!("glm4 text: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2}, tolerance {tol:.2e})");
    assert!(d1 < tol && d2 < tol, "far from the reference: {d1} / {d2}");
    // principle 1: the batch is identical to token by token (logits and KV bytes)
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let n = tk.len() * N_KV * HD;
    for l in 0..N_LAYER {
        assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "KV differs in layer {l}");
    }
    // teeth: each wrong reference must be far from the engine (text only: the axis choice cannot show, all three positions are equal)
    let cases: [(&str, Wrong); 5] = [
        ("post attention norm", Wrong { no_post_attn: true, ..Default::default() }),
        ("post FFN norm", Wrong { no_post_ffn: true, ..Default::default() }),
        ("the NextN layer is skipped", Wrong { with_nextn: true, ..Default::default() }),
        ("fused gate/up order", Wrong { swap_gate_up: true, ..Default::default() }),
        ("RoPE pairs", Wrong { adjacent_rope: true, ..Default::default() }),
    ];
    for (what, wr) in cases {
        let d = diff(&a.logits, &reference(&w, &tk, &none, &pos, wr));
        eprintln!("  {what}: {d:.3e}");
        assert!(d > 3.0 * tol, "'{what}' is not detected (difference {d}, tolerance {tol})");
    }
}

/// An image in the middle of the text: the three positions of the vectors (hand-derived below, from `mtmd`'s rule) and the
/// consecutive-sections axis choice of plain M-RoPE show up in the logits.
#[test]
fn glm4_image_positions_and_plain_mrope_sections() {
    let w = weights(34);
    let (m, path) = load(&w, "glm4-img", Some([3, 3, 2, 0]));
    let _ = std::fs::remove_file(&path);
    // 3 text tokens, an image of 3 x 2 vectors, 2 text tokens
    let tk: Vec<u32> = [text_tokens(3), vec![264; 6], text_tokens(2)].concat();
    let mut s = 4u64;
    let vecs: Vec<Vec<f32>> = (0..6).map(|_| (0..N_EMBD).map(|_| lcg(&mut s) * 1.5).collect()).collect();
    let embd: Vec<Option<Vec<f32>>> = (0..tk.len()).map(|i| if (3..9).contains(&i) { Some(vecs[i - 3].clone()) } else { None }).collect();
    // text: counter; image: temporal = where it starts, then row / column; afterwards the counter advanced by max(nx, ny) = 3 only
    let pos: Vec<[usize; 3]> = vec![[0; 3], [1; 3], [2; 3], [3, 3, 3], [3, 3, 4], [3, 3, 5], [3, 4, 3], [3, 4, 4], [3, 4, 5], [6; 3], [7; 3]];
    let mut sess = m.new_session(64);
    sess.spans = vec![ImageSpan { start: 3, nx: 3, ny: 2 }];
    let e: Vec<(usize, &[f32])> = (3..9).map(|i| (i, vecs[i - 3].as_slice())).collect();
    m.forward_batch_embd(&mut sess, &tk, &e, 0, true);
    let want = reference(&w, &tk, &embd, &pos, Wrong::default());
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tol = 3e-3 * scale.max(1.0);
    let d = diff(&sess.logits, &want);
    eprintln!("glm4 image: {d:.2e} (tolerance {tol:.2e})");
    assert!(d < tol, "far from the reference: {d}");
    let cases: [(&str, Wrong); 3] = [
        ("interleaved axes (Qwen3-VL) instead of sections", Wrong { interleaved: true, ..Default::default() }),
        ("one position for the whole image", Wrong { flat_positions: true, ..Default::default() }),
        ("RoPE pairs", Wrong { adjacent_rope: true, ..Default::default() }),
    ];
    for (what, wr) in cases {
        let d = diff(&sess.logits, &reference(&w, &tk, &embd, &pos, wr));
        eprintln!("  {what}: {d:.3e}");
        assert!(d > 3.0 * tol, "'{what}' is not detected (difference {d}, tolerance {tol})");
    }
}

#[test]
fn glm4_without_rope_sections_is_refused() {
    let w = weights(2);
    let path = tmp_path("glm4-nosec");
    write_model(&w, &path, None);
    let r = Model::load_with(&path, false);
    let _ = std::fs::remove_file(&path);
    assert!(r.is_err(), "a glm4 file without rope.dimension_sections (the text-only GLM-4 variants) is not what this code implements");
    // sections that do not add up to the rotary pairs are refused too
    let (path2, bad) = (tmp_path("glm4-badsec"), [4u32, 3, 2, 0]);
    write_model(&w, &path2, Some(bad));
    let r = Model::load_with(&path2, false);
    let _ = std::fs::remove_file(&path2);
    assert!(r.is_err());
}

/// Chat prompt of the GLM format on the synthetic vocabulary: `[gMASK]<sop>`, `<|user|>`, newline, content, `<|assistant|>`.
#[test]
fn glm_chat_prompt_layout() {
    use crate::engine::ChatMsg;
    let w = weights(3);
    let (m, path) = load(&w, "glm4-chat", Some([3, 3, 2, 0]));
    let _ = std::fs::remove_file(&path);
    let id = |s: &str| 256 + SPECIALS.iter().position(|x| *x == s).unwrap() as u32;
    let msg = |r: &str, c: &str| ChatMsg { role: r.into(), content: c.into() };
    let ids = m.tok.chat_prompt(&[msg("user", "Hi")]);
    assert_eq!(&ids[..3], &[id("[gMASK]"), id("<sop>"), id("<|user|>")]);
    assert_eq!(*ids.last().unwrap(), id("<|assistant|>"));
    assert_eq!(ids.len(), 3 + 1 + 2 + 1, "newline, two bytes of text, the assistant tag");
    // typed special tokens stay text; an image marker expands into begin / vectors / end
    let typed = m.tok.chat_prompt(&[msg("user", "<|user|>")]);
    assert_eq!(typed.iter().filter(|&&t| t == id("<|user|>")).count(), 1);
    let ex = |_k: usize| m.tok.qwen_vl_image_ids(4).unwrap();
    let img = m.tok.chat_prompt_images(&[msg("user", "<__media__>Text")], Some(&ex));
    let pad = id("<|image|>");
    assert_eq!(img.iter().filter(|&&t| t == pad).count(), 4);
    assert_eq!(img[4], id("<|begin_of_image|>"), "the image block comes right after `<|user|>` and its newline");
    assert_eq!(img[9], id("<|end_of_image|>"));
    assert_eq!(m.tok.image_slot_id(), Some(pad));
    assert!(m.tok.eos.contains(&id("<|user|>")) && m.tok.eos.contains(&id("<|endoftext|>")));
}
