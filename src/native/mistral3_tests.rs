//! `mistral3` (Ministral 3, Devstral Small 2) against a naive f64 reference of llama.cpp b12606's graph on small synthetic F32 models,
//! strict "batch == token by token == forward_multi" on them, the YaRN magnitude rules, the attention temperature, and the chat prompt
//! of the Ministral 3 template (the real template of the 3B file is the fixture). No model file is needed except in the `#[ignore]` tests.
//!
//! The reference takes switches that turn each feature off or wrong: the engine must be FAR from every perturbed reference
//! (which shows the comparison can see the feature) and CLOSE to the right one. The same tests fail when a bug is planted in the engine
//! with `BURITI_PLANT_MI3=<n>` (see `mistral3::planted`; run them from the built test executable).

use super::new_arch_tests::{lcg, tmp_path, T, W};
use super::*;
use crate::engine::ChatMsg;

// ------------------------------------------------------------------ synthetic vocabulary (the "tekken" shape of new_arch_tests)

const VOC: usize = 263;
const BOS: u32 = 257;
const EOS: u32 = 258;
const INST: u32 = 259;
const INST_END: u32 = 260;
const SYS: u32 = 261;
const SYS_END: u32 = 262;

/// The real chat template of `mistralai/Ministral-3-3B-Instruct-2512-GGUF` (Apache 2.0, read from the GGUF header on 2026-12-12).
const MINISTRAL_TEMPLATE: &str = include_str!("mistral3_template.txt");

fn tekken_vocab(h: &mut W, template: &str) {
    let mut bytes = Vec::new();
    let mut extra = 0u32;
    for b in 0..=255u32 {
        let printable = (33..=126).contains(&b) || (161..=172).contains(&b) || (174..=255).contains(&b);
        bytes.push(if printable { char::from_u32(b).unwrap() } else { extra += 1; char::from_u32(255 + extra).unwrap() }.to_string());
    }
    let mut tokens = bytes;
    let mut types = vec![1i32; 256];
    tokens.push("whole".into());
    types.push(1);
    for s in ["<s>", "</s>", "[INST]", "[/INST]", "[SYSTEM_PROMPT]", "[/SYSTEM_PROMPT]"] {
        tokens.push(s.into());
        types.push(3);
    }
    assert_eq!(tokens.len(), VOC);
    h.str("tokenizer.ggml.model", "gpt2");
    h.str("tokenizer.ggml.pre", "tekken");
    h.strs("tokenizer.ggml.tokens", &tokens);
    h.strs("tokenizer.ggml.merges", &["z z".to_string()]);
    h.i32s("tokenizer.ggml.token_type", &types);
    h.u32("tokenizer.ggml.bos_token_id", BOS);
    h.u32("tokenizer.ggml.eos_token_id", EOS);
    h.bool("tokenizer.ggml.add_bos_token", true);
    h.str("tokenizer.chat_template", template);
}

fn msg(role: &str, content: &str) -> ChatMsg {
    ChatMsg { role: role.into(), content: content.into() }
}

fn bytes_of(s: &str) -> Vec<u32> {
    s.bytes().map(|b| b as u32).collect()
}

// ------------------------------------------------------------------ synthetic model

#[derive(Clone, Copy)]
struct Yarn {
    factor: f32,
    orig: u32,
    /// 0 = the key is absent
    log_mul: f32,
    beta_fast: f32,
    beta_slow: f32,
}

#[derive(Clone, Copy)]
struct Spec {
    n_layer: usize,
    n_embd: usize,
    n_head: usize,
    n_kv: usize,
    /// NOT n_embd / n_head
    hd: usize,
    n_ff: usize,
    tied: bool,
    theta: f32,
    yarn: Option<Yarn>,
    /// 0 = the key is absent
    temp: f32,
}
const EPS: f32 = 1e-5;

/// Ministral 3 shape in miniature: head_dim 64 with 96 / 2 = 48, GQA 2:1, tied output, YaRN factor 4 over an original context of 16
/// (correction zone of pairs [0, 4] out of 32), `yarn_log_multiplier` 1 and the attention temperature 0.1 with floor 16.
const A: Spec = Spec { n_layer: 3, n_embd: 96, n_head: 2, n_kv: 1, hd: 64, n_ff: 128, tied: true, theta: 10000.0, yarn: Some(Yarn { factor: 4.0, orig: 16, log_mul: 1.0, beta_fast: 32.0, beta_slow: 1.0 }), temp: 0.1 };
/// The other variant llama.cpp accepts under the same name: no `yarn_log_multiplier`, no temperature, a separate output matrix, other betas.
const B: Spec = Spec { n_layer: 2, n_embd: 96, n_head: 4, n_kv: 2, hd: 32, n_ff: 128, tied: false, theta: 50000.0, yarn: Some(Yarn { factor: 4.0, orig: 12, log_mul: 0.0, beta_fast: 24.0, beta_slow: 2.0 }), temp: 0.0 };

fn weights(sp: Spec, seed: u64) -> Vec<T> {
    let mut s = seed;
    let mut out = Vec::new();
    let mut mat = |name: String, rows: usize, cols: usize, gain: f32, s: &mut u64| {
        let k = 1.5 / (cols as f32).sqrt() * 1.7 * gain;
        out.push(T { name, dims: vec![cols, rows], data: (0..rows * cols).map(|_| lcg(s) * k).collect() });
    };
    mat("token_embd.weight".into(), VOC, sp.n_embd, 1.0, &mut s);
    if !sp.tied {
        mat("output.weight".into(), VOC, sp.n_embd, 1.0, &mut s);
    }
    for i in 0..sp.n_layer {
        let p = |x: &str| format!("blk.{i}.{x}");
        // larger Q and K so that the attention is not nearly uniform and a change of the scores shows in the logits
        mat(p("attn_q.weight"), sp.n_head * sp.hd, sp.n_embd, 2.5, &mut s);
        mat(p("attn_k.weight"), sp.n_kv * sp.hd, sp.n_embd, 2.5, &mut s);
        mat(p("attn_v.weight"), sp.n_kv * sp.hd, sp.n_embd, 1.0, &mut s);
        mat(p("attn_output.weight"), sp.n_embd, sp.n_head * sp.hd, 1.0, &mut s);
        mat(p("ffn_gate.weight"), sp.n_ff, sp.n_embd, 1.0, &mut s);
        mat(p("ffn_up.weight"), sp.n_ff, sp.n_embd, 1.0, &mut s);
        mat(p("ffn_down.weight"), sp.n_embd, sp.n_ff, 1.0, &mut s);
    }
    let mut norm = |name: String, s: &mut u64| out.push(T { name, dims: vec![sp.n_embd], data: (0..sp.n_embd).map(|_| 1.0 + lcg(s) * 0.5).collect() });
    norm("output_norm.weight".into(), &mut s);
    for i in 0..sp.n_layer {
        for n in ["attn_norm", "ffn_norm"] {
            norm(format!("blk.{i}.{n}.weight"), &mut s);
        }
    }
    out
}

fn header(sp: Spec, template: &str) -> W {
    let mut h = W::default();
    h.str("general.architecture", "mistral3");
    h.u32("mistral3.block_count", sp.n_layer as u32);
    h.u32("mistral3.context_length", 262144);
    h.u32("mistral3.embedding_length", sp.n_embd as u32);
    h.u32("mistral3.feed_forward_length", sp.n_ff as u32);
    h.u32("mistral3.attention.head_count", sp.n_head as u32);
    h.u32("mistral3.attention.head_count_kv", sp.n_kv as u32);
    h.u32("mistral3.attention.key_length", sp.hd as u32);
    h.u32("mistral3.attention.value_length", sp.hd as u32);
    h.u32("mistral3.rope.dimension_count", sp.hd as u32);
    h.f32("mistral3.rope.freq_base", sp.theta);
    h.f32("mistral3.attention.layer_norm_rms_epsilon", EPS);
    if let Some(y) = sp.yarn {
        h.str("mistral3.rope.scaling.type", "yarn");
        h.f32("mistral3.rope.scaling.factor", y.factor);
        h.u32("mistral3.rope.scaling.original_context_length", y.orig);
        h.f32("mistral3.rope.scaling.yarn_beta_fast", y.beta_fast);
        h.f32("mistral3.rope.scaling.yarn_beta_slow", y.beta_slow);
        if y.log_mul != 0.0 {
            h.f32("mistral3.rope.scaling.yarn_log_multiplier", y.log_mul);
        }
    }
    if sp.temp != 0.0 {
        h.f32("mistral3.attention.temperature_scale", sp.temp);
    }
    tekken_vocab(&mut h, template);
    h
}

fn write_model(sp: Spec, w: &[T], path: &std::path::Path) {
    header(sp, MINISTRAL_TEMPLATE).write(w, path);
}

// ------------------------------------------------------------------ naive f64 reference (llama.cpp b12606 mistral3 graph)

/// What the reference does wrong on purpose (all false = the llama.cpp graph).
#[derive(Clone, Copy, Default)]
struct Wrong {
    /// no attention temperature
    no_temp: bool,
    /// the temperature floor is twice the original context
    temp_floor_x2: bool,
    /// the temperature is applied to K as well
    temp_on_k: bool,
    /// the Qwen3 R1 magnitude factor (1 + 0.1 ln f) although the file carries yarn_log_multiplier
    qwen_mscale: bool,
    /// no magnitude factor at all
    no_mscale: bool,
    /// plain RoPE (no YaRN frequencies)
    no_yarn: bool,
    /// every frequency divided by the factor (no extrapolation zone)
    all_interp: bool,
    /// NeoX pairs instead of adjacent pairs
    neox_pairs: bool,
    /// attention scale from n_embd / n_head instead of head_dim
    scale_from_embd: bool,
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

/// Frequencies of the pairs and the magnitude factor, from the formulas of ggml (`rope_yarn`, `ggml_rope_yarn_corr_dims`) and of
/// `llama-context.cpp` (the factor handed to ggml), all in f64.
fn ref_rope(sp: Spec, wr: Wrong) -> (Vec<f64>, f64) {
    let n = sp.hd;
    let theta = sp.theta as f64;
    let base: Vec<f64> = (0..n / 2).map(|k| theta.powf(-(2.0 * k as f64) / n as f64)).collect();
    let Some(y) = sp.yarn else { return (base, 1.0) };
    if wr.no_yarn {
        return (base, 1.0);
    }
    let f = y.factor as f64;
    let corr = |rot: f64| n as f64 * (y.orig as f64 / (rot * 2.0 * std::f64::consts::PI)).ln() / (2.0 * theta.ln());
    let start = corr(y.beta_fast as f64).floor().max(0.0);
    let end = corr(y.beta_slow as f64).ceil().min(n as f64 - 1.0);
    let freqs = (0..n / 2)
        .map(|k| {
            let ramp = 1.0 - ((k as f64 - start) / (end - start).max(0.001)).clamp(0.0, 1.0);
            let interp = base[k] / f;
            if wr.all_interp { interp } else { interp * (1.0 - ramp) + base[k] * ramp }
        })
        .collect();
    let gm = |m: f64| 1.0 + 0.1 * m * f.ln();
    // llama-context.cpp: yarn_attn_factor = gm(1) / gm(lm) when lm != 0, else gm(1); then * 1 / (1 + 0.1 ln f); ggml: * (1 + 0.1 ln f)
    let ctx_factor = if y.log_mul != 0.0 { gm(1.0) / gm(y.log_mul as f64) } else { gm(1.0) };
    let mut ms = ctx_factor / (1.0 + 0.1 * f.ln()) * (1.0 + 0.1 * f.ln());
    if wr.qwen_mscale {
        ms = 1.0 + 0.1 * f.ln();
    }
    if wr.no_mscale {
        ms = 1.0;
    }
    (freqs, ms)
}

/// Logits of the last token, in f64; only K and V go through f16 (the engine's cache).
fn reference(sp: Spec, w: &[T], tokens: &[u32], wr: Wrong) -> Vec<f64> {
    let (hd, q_dim, kv_dim) = (sp.hd, sp.n_head * sp.hd, sp.n_kv * sp.hd);
    let group = sp.n_head / sp.n_kv;
    let embd = get(w, "token_embd.weight");
    let out_w = if sp.tied { embd } else { get(w, "output.weight") };
    let scale = if wr.scale_from_embd { 1.0 / ((sp.n_embd / sp.n_head) as f64).sqrt() } else { 1.0 / (hd as f64).sqrt() };
    let (freqs, ms) = ref_rope(sp, wr);
    let mut ks: Vec<Vec<Vec<f64>>> = vec![Vec::new(); sp.n_layer];
    let mut vs = ks.clone();
    let mut last = Vec::new();
    for (pos, &tk) in tokens.iter().enumerate() {
        let mut x: Vec<f64> = embd[tk as usize * sp.n_embd..(tk as usize + 1) * sp.n_embd].iter().map(|&v| v as f64).collect();
        let temp = match (sp.yarn, sp.temp) {
            (Some(y), t) if t != 0.0 && !wr.no_temp => {
                let floor = if wr.temp_floor_x2 { 2.0 * y.orig as f64 } else { y.orig as f64 };
                ((pos as f64 / floor).floor() + 1.0).ln() * t as f64 + 1.0
            }
            _ => 1.0,
        };
        for li in 0..sp.n_layer {
            let p = |s: &str| get(w, &format!("blk.{li}.{s}.weight"));
            let xn = rms(&x, p("attn_norm"));
            let mut q = lin(&xn, p("attn_q"), q_dim);
            let mut k = lin(&xn, p("attn_k"), kv_dim);
            let v = lin(&xn, p("attn_v"), kv_dim);
            let rot = |vec: &mut [f64], heads: usize| {
                for h in 0..heads {
                    for i in 0..hd / 2 {
                        let (sn, cs) = (pos as f64 * freqs[i]).sin_cos();
                        let (sn, cs) = (sn * ms, cs * ms);
                        let (ia, ib) = if wr.neox_pairs { (h * hd + i, h * hd + i + hd / 2) } else { (h * hd + 2 * i, h * hd + 2 * i + 1) };
                        let (a, b) = (vec[ia], vec[ib]);
                        vec[ia] = a * cs - b * sn;
                        vec[ib] = a * sn + b * cs;
                    }
                }
            };
            rot(&mut q, sp.n_head);
            rot(&mut k, sp.n_kv);
            q.iter_mut().for_each(|a| *a *= temp);
            if wr.temp_on_k {
                k.iter_mut().for_each(|a| *a *= temp);
            }
            ks[li].push(k.iter().map(|&a| round_f16(a)).collect());
            vs[li].push(v.iter().map(|&a| round_f16(a)).collect());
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
            let o = lin(&att, p("attn_output"), sp.n_embd);
            x.iter_mut().zip(&o).for_each(|(a, b)| *a += b);
            let xn = rms(&x, p("ffn_norm"));
            let gate = lin(&xn, p("ffn_gate"), sp.n_ff);
            let up = lin(&xn, p("ffn_up"), sp.n_ff);
            let m: Vec<f64> = gate.iter().zip(&up).map(|(&g, &u)| g / (1.0 + (-g).exp()) * u).collect();
            let d = lin(&m, p("ffn_down"), sp.n_embd);
            x.iter_mut().zip(&d).for_each(|(a, b)| *a += b);
        }
        if pos == tokens.len() - 1 {
            let xn = rms(&x, get(w, "output_norm.weight"));
            last = lin(&xn, out_w, VOC);
        }
    }
    last
}

fn toks(n: usize) -> Vec<u32> {
    (0..n as u32).map(|i| (i * 37 + 11) % 250).collect()
}

fn load(sp: Spec, w: &[T], tag: &str) -> Model {
    let path = tmp_path(tag);
    write_model(sp, w, &path);
    let m = Model::load_with(&path, false).expect("load the synthetic mistral3");
    let _ = std::fs::remove_file(&path);
    m
}

/// Token by token and in batches (cuts away from the positions 16 and 32 where the temperature steps) on the same model.
fn run_both(m: &Model, tk: &[u32]) -> (Session, Session) {
    let mut a = m.new_session(64);
    for (i, &t) in tk.iter().enumerate() {
        m.forward(&mut a, t, i, i == tk.len() - 1);
    }
    let mut b = m.new_session(64);
    let (c1, c2) = (7usize, 19usize.min(tk.len() - 1));
    let mut i = 0;
    for chunk in [c1, c2 - c1, tk.len() - c2] {
        m.forward_batch(&mut b, &tk[i..i + chunk], i, i + chunk == tk.len());
        i += chunk;
    }
    (a, b)
}

fn diff(a: &[f32], want: &[f64]) -> f64 {
    a.iter().zip(want).map(|(a, b)| (*a as f64 - b).abs()).fold(0f64, f64::max)
}

#[test]
fn mistral3_loads_the_head_dim_of_the_file_and_the_rope_of_llama_cpp() {
    for (sp, seed) in [(A, 5u64), (B, 8)] {
        let w = weights(sp, seed);
        let m = load(sp, &w, "mi3-load");
        assert_eq!(m.cfg.head_dim, sp.hd);
        assert_ne!(sp.hd, sp.n_embd / sp.n_head, "the synthetic model must have head_dim != n_embd / n_head");
        assert!(m.cfg.rope_norm, "adjacent-pair RoPE (llama.cpp LLAMA_ROPE_TYPE_NORM)");
        let (freqs, ms) = ref_rope(sp, Wrong::default());
        assert!((m.cfg.rope_mscale as f64 - ms).abs() < 1e-6, "mscale {} vs {ms}", m.cfg.rope_mscale);
        for (k, f) in freqs.iter().enumerate() {
            assert!((m.inv_freq[k] as f64 - f).abs() <= 2e-6 * f, "pair {k}: {} vs {f}", m.inv_freq[k]);
        }
        assert_eq!(m.attn_temp.is_some(), sp.temp != 0.0);
    }
    // the log multiplier of 1 cancels the magnitude factor (factor 4 and the real factors of the two families)
    assert!((load(A, &weights(A, 5), "mi3-ms").cfg.rope_mscale - 1.0).abs() < 1e-6);
    assert!((load(B, &weights(B, 8), "mi3-ms").cfg.rope_mscale as f64 - (1.0 + 0.1 * 4f64.ln())).abs() < 1e-6);
}

#[test]
fn mistral3_matches_naive_f64_reference_and_sees_every_feature() {
    // 40 tokens: positions 0..15 have temperature 1.0 exactly, 16..31 the first step, 32..39 the second one
    let tk = toks(40);
    for (sp, seed) in [(A, 5u64), (B, 8)] {
        let w = weights(sp, seed);
        let m = load(sp, &w, "mi3-ref");
        let (a, b) = run_both(&m, &tk);
        let want = reference(sp, &w, &tk, Wrong::default());
        let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
        let tol = 3e-3 * scale.max(1.0);
        let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
        eprintln!("spec hd={} temp={}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2}, tolerance {tol:.2e})", sp.hd, sp.temp);
        assert!(d1 < tol && d2 < tol, "far from the reference: {d1} / {d2}");
        let mut cases: Vec<(&str, Wrong)> = vec![
            ("NeoX RoPE pairs", Wrong { neox_pairs: true, ..Default::default() }),
            ("attention scale from n_embd / n_head", Wrong { scale_from_embd: true, ..Default::default() }),
            ("no YaRN frequencies", Wrong { no_yarn: true, ..Default::default() }),
            ("every frequency interpolated", Wrong { all_interp: true, ..Default::default() }),
            ("no magnitude factor", Wrong { no_mscale: true, ..Default::default() }),
        ];
        if sp.temp != 0.0 {
            cases.push(("no attention temperature", Wrong { no_temp: true, ..Default::default() }));
            cases.push(("temperature floor twice the original context", Wrong { temp_floor_x2: true, ..Default::default() }));
            cases.push(("temperature also on K", Wrong { temp_on_k: true, ..Default::default() }));
            cases.push(("Qwen3 R1 magnitude factor", Wrong { qwen_mscale: true, ..Default::default() }));
        }
        for (what, wr) in cases {
            if what == "no magnitude factor" && sp.yarn.is_some_and(|y| y.log_mul != 0.0) {
                continue; // the right factor IS 1 there: the perturbation is the right reference
            }
            let d = diff(&a.logits, &reference(sp, &w, &tk, wr));
            eprintln!("  {what}: {d:.3e}");
            assert!(d > 3.0 * tol, "'{what}' is not detected (difference {d}, tolerance {tol})");
        }
    }
}

/// Principle 1: the batched prefill is bit-identical to token by token (logits and KV bytes), across the positions where the
/// temperature changes (16 and 32), for both specs.
#[test]
fn mistral3_batch_equals_sequential_strict() {
    for (sp, seed) in [(A, 33u64), (B, 34)] {
        let w = weights(sp, seed);
        let m = load(sp, &w, "mi3-batch");
        let tk = toks(45);
        let (a, b) = run_both(&m, &tk);
        assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
        let n = tk.len() * sp.n_kv * sp.hd;
        for l in 0..sp.n_layer {
            assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "KV differs in layer {l}");
        }
    }
}

/// `forward_multi` (continuous batching, one token for each of several sessions at different positions) equals the single-token path,
/// with one session before and one after the temperature floor.
#[test]
fn mistral3_forward_multi_equals_alone() {
    let w = weights(A, 41);
    let m = load(A, &w, "mi3-multi");
    assert!(m.multi_supported());
    let (p1, p2) = (toks(10), toks(25));
    let next = [17u32, 99];
    let prefill = |tk: &[u32]| {
        let mut s = m.new_session(64);
        m.forward_batch(&mut s, tk, 0, true);
        s
    };
    let (mut a1, mut a2) = (prefill(&p1), prefill(&p2));
    m.forward(&mut a1, next[0], p1.len(), true);
    m.forward(&mut a2, next[1], p2.len(), true);
    let (mut b1, mut b2) = (prefill(&p1), prefill(&p2));
    m.forward_multi(&mut [&mut b1, &mut b2], &next, &[p1.len(), p2.len()]);
    assert!(a1.logits.iter().zip(&b1.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "session below the floor differs");
    assert!(a2.logits.iter().zip(&b2.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "session past the floor differs");
}

#[test]
fn attention_temperature_is_exactly_one_below_the_floor_and_steps_after() {
    let t = Some((0.1f32, 8192usize));
    for p in [0usize, 1, 100, 8191] {
        assert_eq!(mistral3::q_factor(t, p), 1.0, "position {p}");
    }
    let at = |p: usize| mistral3::q_factor(t, p) as f64;
    assert!((at(8192) - (1.0 + 0.1 * 2f64.ln())).abs() < 1e-6);
    assert!((at(16383) - (1.0 + 0.1 * 2f64.ln())).abs() < 1e-6);
    assert!((at(16384) - (1.0 + 0.1 * 3f64.ln())).abs() < 1e-6);
    assert!((at(262143) - (1.0 + 0.1 * 32f64.ln())).abs() < 1e-6);
    assert_eq!(mistral3::q_factor(None, 100000), 1.0);
    let mut q = vec![2.0f32; 4];
    mistral3::scale_q(&mut q, t, 5);
    assert_eq!(q, [2.0; 4]);
    mistral3::scale_q(&mut q, t, 9000);
    assert!(q.iter().all(|&v| (v as f64 - 2.0 * (1.0 + 0.1 * 2f64.ln())).abs() < 1e-5));
}

#[test]
fn yarn_magnitude_rules_of_llama_cpp() {
    let near = |a: f32, b: f64| assert!((a as f64 - b).abs() < 2e-6, "{a} vs {b}");
    // yarn_log_multiplier = 1: the factor cancels, for the 3B (16), Devstral (48) and any other
    for f in [4.0f32, 16.0, 48.0] {
        near(mistral3::yarn_mscale(f, 1.0, 1.0), 1.0);
    }
    // without the key: 1 + 0.1 ln f (the rule the Qwen3 R1 files follow)
    near(mistral3::yarn_mscale(16.0, 1.0, 0.0), 1.0 + 0.1 * 16f64.ln());
    near(mistral3::yarn_mscale(48.0, 1.0, 0.0), 1.0 + 0.1 * 48f64.ln());
    // a log multiplier other than 1 (DeepSeek-style files): gm(1) / gm(lm)
    near(mistral3::yarn_mscale(40.0, 1.0, 0.707), (1.0 + 0.1 * 40f64.ln()) / (1.0 + 0.1 * 0.707 * 40f64.ln()));
    // the file's own attn_factor multiplies the result
    near(mistral3::yarn_mscale(16.0, 0.5, 1.0), 0.5);
}

// ------------------------------------------------------------------ loader refusals

/// The error of loading a file made of this header and these tensors (panics if it loads).
fn refused(h: &W, tensors: &[T], tag: &str) -> String {
    let path = tmp_path(tag);
    h.write(tensors, &path);
    let r = Model::load_with(&path, false);
    let _ = std::fs::remove_file(&path);
    match r {
        Ok(_) => panic!("{tag}: the file was loaded, a refusal was expected"),
        Err(e) => e,
    }
}

#[test]
fn mistral3_refuses_what_it_does_not_implement() {
    let w = weights(A, 5);
    // a vision projector file: the metadata of the text model but no text tensors
    let h = header(A, MINISTRAL_TEMPLATE);
    let e = refused(&h, &[], "mi3-nt");
    assert!(!e.is_empty());
    // experts
    let mut h = header(A, MINISTRAL_TEMPLATE);
    h.u32("mistral3.expert_count", 8);
    let mut with_all = weights(A, 5);
    let e = crate::errcode::english(&refused(&h, &with_all, "mi3-moe"));
    assert!(e.contains("with experts"), "{e}");
    // the adaptive norm of Voxtral realtime
    with_all.push(T { name: "blk.0.ffn_norm_ada_down.weight".into(), dims: vec![96, 4], data: vec![0.0; 96 * 4] });
    let raw = refused(&header(A, MINISTRAL_TEMPLATE), &with_all, "mi3-ada");
    assert!(crate::errcode::english(&raw).contains("adaptive"), "{raw}");
    assert!(crate::fallback::unsupported_reason(&raw).is_some(), "the experimental mode must treat it as unsupported: {raw}");
    // another rope scaling kind
    let mut h = W::default();
    let mut spec = A;
    spec.yarn = None;
    let base = header(spec, MINISTRAL_TEMPLATE);
    h.kv = base.kv.clone();
    h.n_kv = base.n_kv;
    h.str("mistral3.rope.scaling.type", "linear");
    let raw = refused(&h, &w, "mi3-lin");
    assert!(crate::errcode::english(&raw).contains("linear"), "{raw}");
    assert!(crate::fallback::unsupported_reason(&raw).is_some(), "{raw}");
}

// ------------------------------------------------------------------ chat format

fn tok(arch: &str, template: &str) -> Result<Tokenizer, String> {
    let mut h = W::default();
    h.str("general.architecture", arch);
    tekken_vocab(&mut h, template);
    let path = tmp_path("mi3-tok");
    h.write(&[], &path);
    let t = Tokenizer::from_gguf(&Gguf::open(&path).unwrap());
    let _ = std::fs::remove_file(&path);
    t
}

#[test]
fn default_system_message_of_the_ministral_template_is_read_verbatim() {
    let d = mistral3::default_system_message(MINISTRAL_TEMPLATE).expect("defined").expect("understood");
    assert!(d.starts_with("You are Ministral-3-3B-Instruct-2512, a Large Language Model (LLM) created by Mistral AI"), "{d:?}");
    // the escapes of the Jinja string are decoded (\n, \')
    assert!(d.contains("\nYou power an AI assistant called Le Chat.\n"));
    assert!(d.contains("When you're not sure about some information"));
    assert!(d.contains("(e.g. \"What are some good restaurants around me?\" => \"Where are you?\""));
    // the placeholders are NOT replaced: llama.cpp renders them as typed
    assert!(d.contains("The current date is {today}.") && d.contains("(e.g. \"yesterday\" is {yesterday})"));
    assert!(d.ends_with("inform the user that you cannot perform the requested action at the moment."), "{:?}", &d[d.len() - 60..]);
    assert!(!d.contains('\\'));
    // an empty default (the Devstral file of bartowski) is understood as "none"
    let empty = MINISTRAL_TEMPLATE.replacen(&MINISTRAL_TEMPLATE[MINISTRAL_TEMPLATE.find("{%- set default_system_message = '").unwrap()..MINISTRAL_TEMPLATE.find("' %}").unwrap() + 4], "{%- set default_system_message = '' %}", 1);
    assert_eq!(mistral3::default_system_message(&empty), Some(Ok(String::new())));
    // no variable: None. A template that substitutes the date or does something else with the variable is not understood.
    assert_eq!(mistral3::default_system_message("[INST] {{ x }}"), None);
    assert_eq!(mistral3::default_system_message(&format!("{MINISTRAL_TEMPLATE}{{{{ default_system_message.replace('a', strftime_now('%Y')) }}}}")), Some(Err(())));
    assert_eq!(mistral3::default_system_message(&MINISTRAL_TEMPLATE.replace("default_system_message != ''", "default_system_message != 'x'")), Some(Err(())));
    assert_eq!(mistral3::default_system_message("{%- set default_system_message = some_call() %}"), Some(Err(())));
}

#[test]
fn ministral_chat_prompt_follows_the_template() {
    let t = tok("mistral3", MINISTRAL_TEMPLATE).expect("the real Ministral 3 template is accepted");
    let d = mistral3::default_system_message(MINISTRAL_TEMPLATE).unwrap().unwrap();
    let sys = |s: &str| [vec![SYS], bytes_of(s), vec![SYS_END]].concat();
    // no system message of the caller: the template's default one, right after BOS
    let want: Vec<u32> = [vec![BOS], sys(&d), vec![INST], bytes_of("a"), vec![INST_END]].concat();
    assert_eq!(t.chat_prompt(&[msg("user", "a")]), want);
    // the caller's system replaces it (only the first message counts)
    let want: Vec<u32> = [vec![BOS], sys("S"), vec![INST], bytes_of("a"), vec![INST_END], bytes_of("b"), vec![EOS, INST], bytes_of("c"), vec![INST_END]].concat();
    assert_eq!(t.chat_prompt(&[msg("system", "S"), msg("user", "a"), msg("assistant", "b"), msg("user", "c")]), want);
    // the turn markers typed by the user stay text
    assert!(t.encode_plain("[INST][SYSTEM_PROMPT]</s>").iter().all(|&i| i < BOS));
    // tool calls (0.8.5): the template is the Ministral/Devstral layout and the engine writes it, but this SYNTHETIC vocabulary has no tool control tokens
    // (`[AVAILABLE_TOOLS]`, `[TOOL_CALLS]`, ...): refused plainly instead of writing the markers as text. With them it is `Mistral { Args }`:
    // `crate::tools::mistral_tests` (fixture equality against llama.cpp).
    assert!(matches!(t.tool_support(), crate::tools::ToolSupport::No(m) if m.contains("[AVAILABLE_TOOLS]") && m.contains("lacks the control tokens")));
    // no default in the template (Devstral of bartowski): nothing is added
    let empty = MINISTRAL_TEMPLATE.replacen(&MINISTRAL_TEMPLATE[MINISTRAL_TEMPLATE.find("{%- set default_system_message = '").unwrap()..MINISTRAL_TEMPLATE.find("' %}").unwrap() + 4], "{%- set default_system_message = '' %}", 1);
    let t2 = tok("mistral3", &empty).unwrap();
    assert_eq!(t2.chat_prompt(&[msg("user", "a")]), [vec![BOS, INST], bytes_of("a"), vec![INST_END]].concat());
    // refused: the reasoning variant, a template that does not use the default the known way, a pre-tokenizer that is not tekken
    assert!(tok("mistral3", &format!("{MINISTRAL_TEMPLATE}[THINK]")).is_err());
    assert!(tok("mistral3", &MINISTRAL_TEMPLATE.replace("'[SYSTEM_PROMPT]' + default_system_message", "default_system_message")).is_err());
    // the old rule for arch llama is unchanged: a template with its own default system prompt is refused there
    assert!(tok("llama", MINISTRAL_TEMPLATE).is_err());
}

// ------------------------------------------------------------------ real files

/// The Ministral 3 files: tokenization of a set of texts, the chat prompt ids, greedy tokens. Print-only (the comparison with llama-server is the lead's).
/// `BURITI_TEST_MODEL=<Ministral-3-3B-Instruct-2512-Q8_0.gguf> cargo test mistral3_real_dump -- --ignored --nocapture`
#[test]
#[ignore]
fn mistral3_real_dump() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let m = Model::load(std::path::Path::new(&path)).expect("load");
    println!("n_ctx_train {} head_dim {} n_rot {} mscale {} attn_temp {:?} n_ctx_orig {}", m.cfg.n_ctx_train, m.cfg.head_dim, m.cfg.n_rot, m.cfg.rope_mscale, m.attn_temp, m.n_ctx_orig);
    for text in ["Hello, world!", "The capital of France is Paris.", "def f(x):\n    return x * 2\n", "Olá, mundo! Ação, coração e pão.", "12345 + 678 = 13023", "日本語のテキスト", "  leading and trailing  "] {
        let ids = m.tok.encode_plain(text);
        println!("TOK {} {}", serde_json::to_string(text).unwrap(), ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    }
    for (i, conv) in [vec![msg("user", "Hello!")], vec![msg("system", "You are terse."), msg("user", "Hi"), msg("assistant", "Yo"), msg("user", "Bye")]].iter().enumerate() {
        let ids = m.tok.chat_prompt(conv);
        println!("CHAT {i} {}", ids.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
    }
}

/// A real Ministral 3 / Devstral file, chat prompts with a session big enough for the 540-token default system prompt (`new_arch_real` uses 256 positions):
/// (1) a short custom system prompt: batched prefill identical to token by token (logits and KV bytes); (2) the DEFAULT system prompt: batched prefill,
/// then a greedy reply of up to 48 tokens, printed with the timing of each phase. The load time of a cold file is printed separately.
/// `BURITI_TEST_MODEL=<file> [BURITI_TEST_TEXT=...] cargo test mistral3_real_chat -- --ignored --nocapture`
#[test]
#[ignore]
fn mistral3_real_chat() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let ask = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "What is the capital of France? Answer in one short sentence.".into());
    let t0 = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load");
    println!("loaded in {:.0} s; attn_temp {:?}; mscale {}", t0.elapsed().as_secs_f64(), m.attn_temp, m.cfg.rope_mscale);

    let short = m.tok.chat_prompt(&[msg("system", "You are terse."), msg("user", &ask)]);
    println!("short prompt: {} tokens: {:?}", short.len(), m.tok.render_all(&short));
    let mut a = m.new_session(1024);
    for (i, &t) in short.iter().enumerate() {
        m.forward(&mut a, t, i, i == short.len() - 1);
    }
    let mut b = m.new_session(1024);
    let cut = short.len() / 2;
    m.forward_batch(&mut b, &short[..cut], 0, false);
    m.forward_batch(&mut b, &short[cut..], cut, true);
    assert!(a.logits.iter().all(|x| x.is_finite()), "non-finite logits");
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let n = short.len() * m.cfg.n_kv * m.cfg.head_dim;
    for l in 0..m.cfg.n_layer {
        assert!(a.k[l][..n] == b.k[l][..n] && a.v[l][..n] == b.v[l][..n], "KV differs in layer {l}");
    }
    println!("batch == token by token over {} tokens: logits and KV identical", short.len());

    let ids = m.tok.chat_prompt(&[msg("user", &ask)]);
    println!("default-system prompt: {} tokens", ids.len());
    let mut s = m.new_session(1024);
    let t1 = std::time::Instant::now();
    let mut i = 0;
    while i < ids.len() {
        let end = (i + 32).min(ids.len());
        m.forward_batch(&mut s, &ids[i..end], i, end == ids.len());
        i = end;
    }
    let pre = t1.elapsed().as_secs_f64();
    println!("prefill {:.1} s ({:.1} tok/s)", pre, ids.len() as f64 / pre);
    let (mut pos, mut out, t2) = (ids.len(), Vec::new(), std::time::Instant::now());
    let mut n_gen = 0;
    for _ in 0..48 {
        let next = s.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0 as u32;
        if m.tok.eos.contains(&next) {
            break;
        }
        out.extend(m.tok.token_bytes(next));
        m.forward(&mut s, next, pos, true);
        pos += 1;
        n_gen += 1;
    }
    let dec = t2.elapsed().as_secs_f64();
    println!("decode {n_gen} tokens in {dec:.1} s ({:.2} tok/s)", n_gen as f64 / dec.max(1e-9));
    println!("greedy reply: {:?}", String::from_utf8_lossy(&out));
}
