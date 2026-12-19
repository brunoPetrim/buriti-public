//! Round a24 (ROADMAP item 13): the attention scale of Gemma 3. llama.cpp b12606 scales the 27B (62 layers) by
//! `1/sqrt(n_embd / n_head)` (= `1/sqrt(query_pre_attn_scalar)`, 168) and every other size by `1/sqrt(head_dim)`; the own
//! engine reads that from the 62-layer rule or from the key `gemma3.attention.scale` that the folder route writes.
//!
//! A tiny synthetic Gemma 3 (F32, q/k norms, 4 norms per layer, local/global layers with their own RoPE base, a window of 5
//! positions, tied head) is checked against a naive f64 reference with the scale as a parameter: the engine must follow the
//! reference with the scale it should have, and must be FAR from the reference with the other scale (so the comparison can
//! see the feature). Batch must equal token by token to the bit. Planted bugs (`BURITI_PLANT_A24_GSCALE=1|2|3`, see
//! `gemma3_att_scale` in `model.rs`): 1 no scale at all, 2 the key is ignored, 3 the 62-layer rule is missing.

use super::new_arch_tests::{gemma_vocab, lcg, tmp_path, GEMMA_VOCAB, T, W};
use super::*;

#[derive(Clone, Copy)]
struct Sp {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    hd: usize,
    n_ff: usize,
    window: usize,
}

/// Three layers (local, global, local), n_embd / n_head = 8 so that 1/sqrt(8) is not the default 1/sqrt(16) = 1/4.
const THREE: Sp = Sp { n_layer: 3, n_embd: 32, n_head: 4, n_kv: 2, hd: 16, n_ff: 48, window: 5 };
/// 62 layers: the 27B rule of llama.cpp.
const DEEP62: Sp = Sp { n_layer: 62, n_embd: 32, n_head: 4, n_kv: 2, hd: 16, n_ff: 32, window: 5 };
const EPS: f32 = 1e-6;
const THETA_GLOBAL: f64 = 1_000_000.0;
const THETA_LOCAL: f64 = 10_000.0;

fn weights(sp: Sp, seed: u64) -> Vec<T> {
    let mut s = seed;
    let mut out = Vec::new();
    let mut mat = |name: String, rows: usize, cols: usize, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt() * 1.7;
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k).collect() });
    };
    mat("token_embd.weight".into(), GEMMA_VOCAB, sp.n_embd, &mut s);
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
    let mut norm = |name: String, len: usize, base: f32, s: &mut u64| out.push(T { name, dims: vec![len], data: (0..len).map(|_| base + lcg(s) * 0.5).collect() });
    norm("output_norm.weight".into(), sp.n_embd, 1.0, &mut s);
    for i in 0..sp.n_layer {
        for n in ["attn_norm", "post_attention_norm", "ffn_norm", "post_ffw_norm"] {
            norm(format!("blk.{i}.{n}.weight"), sp.n_embd, 1.0, &mut s);
        }
        // large q/k norm weights make the scores big, so the scale moves the softmax clearly
        for n in ["attn_q_norm", "attn_k_norm"] {
            norm(format!("blk.{i}.{n}.weight"), sp.hd, 2.0, &mut s);
        }
    }
    out
}

/// `scale_key`: the value of `gemma3.attention.scale` when the file carries one.
fn write_model(sp: Sp, w: &[T], scale_key: Option<f32>, path: &std::path::Path) {
    let mut h = W::default();
    h.str("general.architecture", "gemma3");
    h.u32("gemma3.block_count", sp.n_layer as u32);
    h.u32("gemma3.context_length", 8192);
    h.u32("gemma3.embedding_length", sp.n_embd as u32);
    h.u32("gemma3.feed_forward_length", sp.n_ff as u32);
    h.u32("gemma3.attention.head_count", sp.n_head as u32);
    h.u32("gemma3.attention.head_count_kv", sp.n_kv as u32);
    h.u32("gemma3.attention.key_length", sp.hd as u32);
    h.u32("gemma3.attention.value_length", sp.hd as u32);
    h.f32("gemma3.attention.layer_norm_rms_epsilon", EPS);
    h.u32("gemma3.attention.sliding_window", sp.window as u32);
    h.u32("gemma3.attention.sliding_window_pattern", 2);
    h.f32("gemma3.rope.freq_base", THETA_GLOBAL as f32);
    h.f32("gemma3.rope.freq_base_swa", THETA_LOCAL as f32);
    if let Some(k) = scale_key {
        h.f32("gemma3.attention.scale", k);
    }
    gemma_vocab(&mut h);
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

/// Logits of the last token in f64 (only K and V go through f16, the engine's cache), attention scaled by `scale`.
fn reference(sp: Sp, w: &[T], tokens: &[u32], scale: f64) -> Vec<f64> {
    let (hd, q_dim, kv_dim) = (sp.hd, sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let group = sp.n_head / sp.n_kv;
    let embd = get(w, "token_embd.weight");
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let es = (sp.n_embd as f32).sqrt() as f64;
        let mut x: Vec<f64> = embd[tk as usize * sp.n_embd..(tk as usize + 1) * sp.n_embd].iter().map(|&v| v as f64 * es).collect();
        for li in 0..sp.n_layer {
            let p = |s: &str| get(w, &format!("blk.{li}.{s}.weight"));
            let local = li % 2 == 0; // sliding_window_pattern 2: layers 0, 2, ... are local
            let theta = if local { THETA_LOCAL } else { THETA_GLOBAL };
            let xn = rms(&x, p("attn_norm"));
            let mut q = lin(&xn, p("attn_q"), q_dim);
            let mut k = lin(&xn, p("attn_k"), kv_dim);
            let v = lin(&xn, p("attn_v"), kv_dim);
            // per-head RMS norm of Q and K, then RoPE (NeoX pairs i and i + hd/2)
            for h in 0..sp.n_head {
                let n = rms(&q[h * hd..(h + 1) * hd], p("attn_q_norm"));
                q[h * hd..(h + 1) * hd].copy_from_slice(&n);
            }
            for h in 0..sp.n_kv {
                let n = rms(&k[h * hd..(h + 1) * hd], p("attn_k_norm"));
                k[h * hd..(h + 1) * hd].copy_from_slice(&n);
            }
            let rot = |vec: &mut [f64], heads: usize| {
                for h in 0..heads {
                    for i in 0..hd / 2 {
                        let ang = pos as f64 * theta.powf(-(2.0 * i as f64) / hd as f64);
                        let (sn, cs) = ang.sin_cos();
                        let (ia, ib) = (h * hd + i, h * hd + i + hd / 2);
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
            let first = if local { (pos + 1).saturating_sub(sp.window) } else { 0 };
            let mut att = vec![0f64; q_dim];
            for h in 0..sp.n_head {
                let g = h / group;
                let sc: Vec<f64> = (first..=pos).map(|t| (0..hd).map(|d| q[h * hd + d] * ks[li][t][g * hd + d]).sum::<f64>() * scale).collect();
                let mx = sc.iter().cloned().fold(f64::MIN, f64::max);
                let e: Vec<f64> = sc.iter().map(|s| (s - mx).exp()).collect();
                let z: f64 = e.iter().sum();
                for d in 0..hd {
                    att[h * hd + d] = (first..=pos).map(|t| e[t - first] / z * vs[li][t][g * hd + d]).sum();
                }
            }
            let o = rms(&lin(&att, p("attn_output"), sp.n_embd), p("post_attention_norm"));
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xn = rms(&x, p("ffn_norm"));
            let gate = lin(&xn, p("ffn_gate"), sp.n_ff);
            let up = lin(&xn, p("ffn_up"), sp.n_ff);
            let gelu = |g: f64| 0.5 * g * (1.0 + ((2.0 / std::f64::consts::PI).sqrt() * (g + 0.044715 * g * g * g)).tanh());
            let m: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| gelu(g) * u).collect();
            let d = rms(&lin(&m, p("ffn_down"), sp.n_embd), p("post_ffw_norm"));
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        if pos == tokens.len() - 1 {
            let xn = rms(&x, get(w, "output_norm.weight"));
            last = lin(&xn, embd, GEMMA_VOCAB); // tied output, no soft cap in Gemma 3
        }
    }
    last
}

fn toks(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| 4 + (i * 37 + 11) % 250).collect()
}

/// Token by token and in batches (a chunk longer than the window) on the same file.
fn run_both(path: &std::path::Path, tk: &[u32]) -> (Model, Session, Session) {
    let m = Model::load_with(path, false).expect("load the synthetic Gemma 3");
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
    a.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

fn bits_equal(sp: Sp, tk: &[u32], a: &Session, b: &Session) {
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let n = tk.len() * sp.n_kv * sp.hd;
    for l in 0..sp.n_layer {
        assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "KV differs in layer {l}");
    }
}

/// One case: the engine against the reference with `want_scale` and far from the reference with `other_scale`.
fn check(sp: Sp, seed: u64, key: Option<f32>, want_att: f32, want_scale: f64, other_scale: f64) {
    let tk = toks(20);
    let w = weights(sp, seed);
    let path = tmp_path("gemma3-scale");
    write_model(sp, &w, key, &path);
    let (m, a, b) = run_both(&path, &tk);
    let _ = std::fs::remove_file(&path);
    assert_eq!(m.cfg.att_scale.to_bits(), want_att.to_bits(), "cfg.att_scale of the loaded model");
    let want = reference(sp, &w, &tk, want_scale);
    let big = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tol = 5e-3 * big.max(1.0);
    let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
    eprintln!("{} layers, scale {want_scale:.5}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {big:.2}, tolerance {tol:.2e})", sp.n_layer);
    assert!(d1 < tol && d2 < tol, "far from the reference: {d1} / {d2}");
    let other = diff(&a.logits, &reference(sp, &w, &tk, other_scale));
    eprintln!("  the other scale {other_scale:.5}: {other:.3e}");
    assert!(other > 3.0 * tol, "the attention scale is not detected ({other}, tolerance {tol})");
    bits_equal(sp, &tk, &a, &b);
}

#[test]
fn gemma3_default_scale_is_one_over_sqrt_head_dim() {
    // no key, 3 layers: the default (cfg.att_scale 0 = 1/sqrt(16) in the kernels)
    check(THREE, 21, None, 0.0, 1.0 / 16f64.sqrt(), 1.0 / 8f64.sqrt());
}

#[test]
fn gemma3_attention_scale_key_sets_the_scale_the_folder_route_writes() {
    // the folder route writes 1/sqrt(query_pre_attn_scalar) in f32; here the scalar is 8 (= n_embd / n_head)
    let k = 1.0f32 / 8f32.sqrt();
    check(THREE, 22, Some(k), k, k as f64, 1.0 / 16f64.sqrt());
    // and a scalar that is neither: 40
    let k = 1.0f32 / 40f32.sqrt();
    check(THREE, 23, Some(k), k, k as f64, 1.0 / 16f64.sqrt());
}

#[test]
fn gemma3_27b_rule_62_layers_scale_by_embd_over_heads_without_a_key() {
    // A random 62-layer net with no soft cap amplifies the float noise of f32 against f64 to about 0.1 on logits of 3.7 (measured in the
    // first run of this test: token by token and batch both 9.9e-2 with the right scale), so an f64 reference with a tight tolerance
    // cannot judge the 62-layer rule; the other cases of this file (3 layers, same code path) judge the scale against the reference.
    // What this test checks is the RULE: with no key the 62-layer file must run exactly as the file that carries the key 1/sqrt(8)
    // (same bits), it must report that scale, and it must differ clearly from the default scale 1/sqrt(16).
    let want = 1.0f32 / 8f32.sqrt();
    let tk = toks(20);
    let w = weights(DEEP62, 24);
    let run = |key: Option<f32>| {
        let path = tmp_path("gemma3-scale62");
        write_model(DEEP62, &w, key, &path);
        let (m, a, b) = run_both(&path, &tk);
        let _ = std::fs::remove_file(&path);
        (m.cfg.att_scale, a, b)
    };
    let (rule, a, b) = run(None);
    assert_eq!(rule.to_bits(), want.to_bits(), "cfg.att_scale of the 62-layer file without a key");
    let (keyed, ka, _) = run(Some(want));
    assert_eq!(keyed.to_bits(), want.to_bits());
    assert!(a.logits.iter().zip(&ka.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "the rule and the key give different logits");
    bits_equal(DEEP62, &tk, &a, &b);
    let (default, da, _) = run(Some(1.0 / 16f32.sqrt()));
    assert_eq!(default.to_bits(), (1.0f32 / 16f32.sqrt()).to_bits());
    let big = a.logits.iter().fold(0f32, |m, v| m.max(v.abs())) as f64;
    let other = a.logits.iter().zip(&da.logits).map(|(x, y)| (*x as f64 - *y as f64).abs()).fold(0f64, f64::max);
    eprintln!("62 layers: scale 1/sqrt(8) against 1/sqrt(16): {other:.3e} (largest logit {big:.2})");
    assert!(other > 1e-2 * big.max(1.0), "the 62-layer scale is not seen in the logits ({other})");
    // information only: the distance to the f64 reference (float noise of a deep net, not a scale defect)
    let d = diff(&a.logits, &reference(DEEP62, &w, &tk, want as f64));
    eprintln!("62 layers: distance to the f64 reference {d:.2e}");
}

#[test]
fn gemma3_att_scale_rules() {
    let rule = 1.0f32 / 168f32.sqrt();
    // the real 27B shape: 5376 / 32 = 168, no key
    assert_eq!(gemma3_att_scale(None, 62, 5376, 32).to_bits(), rule.to_bits());
    // other sizes without a key keep the default (0 = 1/sqrt(head_dim))
    for (layers, embd, heads) in [(26usize, 1152usize, 4usize), (34, 2560, 8), (48, 3840, 16)] {
        assert_eq!(gemma3_att_scale(None, layers, embd, heads), 0.0);
    }
    // a key wins over the layer count, in both directions
    assert_eq!(gemma3_att_scale(Some(0.25), 62, 5376, 32), 0.25);
    assert_eq!(gemma3_att_scale(Some(0.25), 34, 2560, 8), 0.25);
    // an unusable key falls back to the rules
    for bad in [0.0, -1.0, f64::NAN, f64::INFINITY] {
        assert_eq!(gemma3_att_scale(Some(bad), 34, 2560, 8), 0.0, "{bad}");
        assert_eq!(gemma3_att_scale(Some(bad), 62, 5376, 32).to_bits(), rule.to_bits(), "{bad}");
    }
    // no heads: no division by zero
    assert_eq!(gemma3_att_scale(None, 62, 5376, 0), 0.0);
}

/// The dense GPU shaders scale by 1/sqrt(head_dim) only: a Gemma 3 with its own scale must be refused there. (Reads the source
/// rule through a loaded model: `gpu_start`-style refusals are in `model.rs`; here only the config flag is checked.)
#[test]
fn gemma3_with_own_scale_is_flagged_for_the_cpu_only_rule() {
    let sp = THREE;
    let w = weights(sp, 25);
    let path = tmp_path("gemma3-scale-gpu");
    write_model(sp, &w, Some(1.0 / 8f32.sqrt()), &path);
    let m = Model::load_with(&path, false).unwrap();
    let _ = std::fs::remove_file(&path);
    assert!(m.cfg.gelu && m.cfg.att_scale > 0.0, "the GPU refusal reads exactly these two fields");
}
