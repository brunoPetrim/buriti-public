//! Gemma 4 26B-A4B mixture of experts (A20 draft): a SYNTHETIC model (6 layers, 6 experts, 3 used, random weights) against a naive f64 reference of the
//! whole model whose MoE layer is `ref_combine` below, with a tooth for every part of the block (the reference is made wrong on purpose and must then be
//! far from the engine), batch == token by token (logits and KV bytes), both layouts of the expert tensors, the router ties, the loader refusals and the
//! catalog row. The 15 planted bugs of `gemma4_moe.rs` (`BURITI_PLANT_A20_G4MOE=n`, run from the built test executable) are listed there; each one is
//! caught by `gemma4_moe_matches_naive_f64_reference_and_sees_every_feature` (1 to 10, 12, 14, 15), `gemma4_moe_router_ties_go_to_the_lowest_index` (11)
//! or `gemma4_moe_batch_equals_sequential_strict` (13). NOTHING here ran on the real 26B file: see `gemma4_moe_real`.

use super::*;
use std::cell::Cell;

const MOE_E: usize = 6;
const MOE_NF: usize = 16;

thread_local! {
    /// which part of the reference is made wrong on purpose (0 = right), see `ref_combine`
    static REF_BUG: Cell<u32> = const { Cell::new(0) };
    /// `expert_used_count` written by `moe_keys`
    static USED: Cell<usize> = const { Cell::new(3) };
    /// bit mask of the experts the reference chose at least once
    static SEEN: Cell<u32> = const { Cell::new(0) };
}

/// 12B-like attention (K == V on the global layers, 2 KV heads on the sliding ones) with a small dense MLP (24) in every layer, plus the experts.
fn moe_like() -> Spec {
    Spec { n_embd: 32, n_head: 4, kv_swa: 2, kv_full: 1, hd_swa: 16, hd_full: 32, swa: vec![true, true, false, true, true, false], n_ff: vec![24; 6], shared: 0, n_ple: 0, window: 5, kv_eq_v: true }
}

/// The dense weights plus, in every layer: the router (strongly separated scores, so that the f32 engine and the f64 reference choose the same
/// experts), its scale vector, the fused `gate_up` tensor and the `down` tensor of the experts, the per-expert scale and the three extra norms.
fn moe_weights(sp: &Spec, seed: u64) -> Vec<T> {
    let mut out = weights(sp, seed);
    let mut s = seed.wrapping_mul(7919).wrapping_add(13);
    let d = sp.n_embd;
    for i in 0..sp.n_layer() {
        let p = |x: &str| format!("blk.{i}.{x}");
        push_mat(&mut out, p("ffn_gate_inp.weight"), MOE_E, d, 5.0, &mut s);
        push_norm(&mut out, p("ffn_gate_inp.scale"), d, &mut s);
        out.push(T { name: p("ffn_down_exps.scale"), dims: vec![MOE_E], data: (0..MOE_E).map(|_| 0.5 + (lcg(&mut s) * 0.5 + 0.5)).collect() });
        for n in ["pre_ffw_norm_2", "post_ffw_norm_1", "post_ffw_norm_2"] {
            push_norm(&mut out, p(&format!("{n}.weight")), d, &mut s);
        }
        let kg = 1.5 / (d as f32).sqrt() * 1.7;
        out.push(T { name: p("ffn_gate_up_exps.weight"), dims: vec![d, 2 * MOE_NF, MOE_E], data: (0..MOE_E * 2 * MOE_NF * d).map(|_| lcg(&mut s) * kg).collect() });
        let kd = 1.5 / (MOE_NF as f32).sqrt() * 1.7;
        out.push(T { name: p("ffn_down_exps.weight"), dims: vec![MOE_NF, d, MOE_E], data: (0..MOE_E * d * MOE_NF).map(|_| lcg(&mut s) * kd).collect() });
    }
    out
}

/// The same weights with the fused `gate_up` tensor split into `ffn_gate_exps` and `ffn_up_exps` (the other layout the loader reads).
fn unfuse(w: &[T]) -> Vec<T> {
    let mut out = Vec::new();
    for t in w {
        if t.name.ends_with("ffn_gate_up_exps.weight") {
            let (d, two_nf, ne) = (t.dims[0], t.dims[1], t.dims[2]);
            let nf = two_nf / 2;
            let (mut g, mut u) = (Vec::new(), Vec::new());
            for e in 0..ne {
                let base = e * two_nf * d;
                g.extend_from_slice(&t.data[base..base + nf * d]);
                u.extend_from_slice(&t.data[base + nf * d..base + two_nf * d]);
            }
            out.push(T { name: t.name.replace("gate_up", "gate"), dims: vec![d, nf, ne], data: g });
            out.push(T { name: t.name.replace("gate_up", "up"), dims: vec![d, nf, ne], data: u });
        } else {
            out.push(T { name: t.name.clone(), dims: t.dims.clone(), data: t.data.clone() });
        }
    }
    out
}

fn clone_all(w: &[T]) -> Vec<T> {
    w.iter().map(|t| T { name: t.name.clone(), dims: t.dims.clone(), data: t.data.clone() }).collect()
}

/// The expert metadata of a MoE spec (read from the shape of the expert tensors of layer 0); nothing for a dense one.
pub(super) fn moe_keys(h: &mut W, w: &[T]) {
    let (t, fused) = match w.iter().find(|t| t.name == "blk.0.ffn_gate_up_exps.weight") {
        Some(t) => (t, true),
        None => match w.iter().find(|t| t.name == "blk.0.ffn_gate_exps.weight") {
            Some(t) => (t, false),
            None => return,
        },
    };
    h.u32("gemma4.expert_count", t.dims[2] as u32);
    h.u32("gemma4.expert_used_count", USED.with(|c| c.get()) as u32);
    h.u32("gemma4.expert_feed_forward_length", (if fused { t.dims[1] / 2 } else { t.dims[1] }) as u32);
}

/// The f64 reference of the feed-forward of a MoE layer: `dense` is the output of the dense branch before any norm, `x` the residual stream after the
/// attention; returns `post_ffw_norm_1(dense) + post_ffw_norm_2(experts)`, or `None` for a dense layer. `REF_BUG` makes one part wrong on purpose:
/// 1 gate and up halves swapped; 2 weights not renormalised; 3 no per-expert scale; 4 no dense branch; 5 no router scale vector; 6 no 1/sqrt(n_embd);
/// 7 the router reads the expert input; 8 no post_ffw_norm_1; 9 SiLU; 10 the experts read ffn_norm; 11 no post_ffw_norm_2; 12 one expert too few.
pub(super) fn ref_combine(w: &[T], li: usize, x: &[f64], dense: &[f64]) -> Option<Vec<f64>> {
    let name = |s: &str| format!("blk.{li}.{s}");
    if !w.iter().any(|t| t.name == name("ffn_gate_inp.weight")) {
        return None;
    }
    let bug = REF_BUG.with(|c| c.get());
    let e = x.len();
    let g = |s: &str| get(w, &name(s));
    let m1 = if bug == 4 {
        vec![0.0; e]
    } else if bug == 8 {
        dense.to_vec()
    } else {
        rms(dense, g("post_ffw_norm_1.weight"))
    };
    // the router
    let root = if bug == 6 { 1.0 } else { 1.0 / (e as f64).sqrt() };
    let base = if bug == 7 { rms(x, g("pre_ffw_norm_2.weight")) } else { x.to_vec() };
    let nw = rms_nw(&base);
    let sc = g("ffn_gate_inp.scale");
    let r: Vec<f64> = (0..e).map(|j| nw[j] * root * if bug == 5 { 1.0 } else { sc[j] as f64 }).collect();
    let logits = lin(&r, g("ffn_gate_inp.weight"), MOE_E);
    let mx = logits.iter().cloned().fold(f64::MIN, f64::max);
    let ex: Vec<f64> = logits.iter().map(|l| (l - mx).exp()).collect();
    let z: f64 = ex.iter().sum();
    let p: Vec<f64> = ex.iter().map(|v| v / z).collect();
    let mut idx: Vec<usize> = (0..MOE_E).collect();
    idx.sort_by(|&a, &b| p[b].partial_cmp(&p[a]).unwrap().then(a.cmp(&b)));
    let used = USED.with(|c| c.get());
    let top = &idx[..if bug == 12 { used - 1 } else { used }];
    let sum: f64 = top.iter().map(|&i| p[i]).sum();
    // the experts
    let h = if bug == 10 { rms(x, g("ffn_norm.weight")) } else { rms(x, g("pre_ffw_norm_2.weight")) };
    let (gu, dn, ds) = (g("ffn_gate_up_exps.weight"), g("ffn_down_exps.weight"), g("ffn_down_exps.scale"));
    let mut acc = vec![0.0f64; e];
    for &ei in top {
        if bug == 0 {
            SEEN.with(|c| c.set(c.get() | 1 << ei));
        }
        let mut wt = if bug == 2 { p[ei] } else { p[ei] / sum };
        if bug != 3 {
            wt *= ds[ei] as f64;
        }
        let all = lin(&h, &gu[ei * 2 * MOE_NF * e..(ei + 1) * 2 * MOE_NF * e], 2 * MOE_NF);
        let (gate, up) = if bug == 1 { (&all[MOE_NF..], &all[..MOE_NF]) } else { (&all[..MOE_NF], &all[MOE_NF..]) };
        let act: Vec<f64> = gate
            .iter()
            .zip(up)
            .map(|(&a, &u)| {
                let f = if bug == 9 { a / (1.0 + (-a).exp()) } else { gelu(a) };
                f * u
            })
            .collect();
        let down = lin(&act, &dn[ei * e * MOE_NF..(ei + 1) * e * MOE_NF], e);
        for j in 0..e {
            acc[j] += wt * down[j];
        }
    }
    let m2 = if bug == 11 { acc } else { rms(&acc, g("post_ffw_norm_2.weight")) };
    Some(m1.iter().zip(&m2).map(|(a, b)| a + b).collect())
}

fn write_to_tmp(sp: &Spec, w: &[T], tag: &str) -> std::path::PathBuf {
    let path = tmp_path(tag);
    write_model(sp, w, &path);
    path
}

/// The whole MoE model against the f64 reference, token by token and batched, and a tooth for every part of the block.
#[test]
fn gemma4_moe_matches_naive_f64_reference_and_sees_every_feature() {
    let sp = moe_like();
    let w = moe_weights(&sp, 61);
    let tk = toks(20);
    let path = write_to_tmp(&sp, &w, "g4-moe-ref");
    let (m, a, b) = run_both(&path, &tk);
    let _ = std::fs::remove_file(&path);
    assert!(m.g4.is_some());
    SEEN.with(|c| c.set(0));
    let want = reference(&sp, &w, &tk, Wrong::default());
    let seen = SEEN.with(|c| c.get());
    assert!(seen.count_ones() >= 5, "the routing of the synthetic model uses too few experts ({seen:06b}): change the seed");
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tol = 3e-3 * scale.max(1.0);
    let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
    eprintln!("MoE-like: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2}, tolerance {tol:.2e})");
    assert!(d1 < tol && d2 < tol, "far from the reference: {d1} / {d2}");
    for (what, bug) in [
        ("gate and up halves", 1u32),
        // no tooth for the renormalised weights (reference defect 2): the branch output goes through post_ffw_norm_2 (an RMS norm), which cancels any
        // per-token scalar, so renormalising or not cannot show in the logits of this architecture (a20 lead, from the first run: difference 6.4e-3 = the noise)
        ("per-expert scale", 3),
        ("dense branch", 4),
        ("router scale vector", 5),
        ("router 1/sqrt(n_embd)", 6),
        ("router input", 7),
        ("post_ffw_norm_1", 8),
        ("GELU of the experts", 9),
        ("expert input norm", 10),
        ("post_ffw_norm_2", 11),
        ("number of experts", 12),
    ] {
        REF_BUG.with(|c| c.set(bug));
        let d = diff(&a.logits, &reference(&sp, &w, &tk, Wrong::default()));
        REF_BUG.with(|c| c.set(0));
        eprintln!("  MoE-like / {what}: {d:.3e}");
        assert!(d > 3.0 * tol, "'{what}' is not detected (difference {d}, tolerance {tol})");
    }
}

/// Principle 1: the batched prefill (tokens grouped by expert, `matmat`) is bit-identical to token by token (`matvec`), logits and KV bytes.
#[test]
fn gemma4_moe_batch_equals_sequential_strict() {
    for seed in [71u64, 72] {
        let sp = moe_like();
        let w = moe_weights(&sp, seed);
        let path = write_to_tmp(&sp, &w, "g4-moe-batch");
        let tk = toks(23);
        let (_m, a, b) = run_both(&path, &tk);
        let _ = std::fs::remove_file(&path);
        assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token (seed {seed})");
        let (ka, va) = a.kv();
        let (kb, vb) = b.kv();
        for l in 0..sp.n_layer() {
            let n = tk.len() * sp.kv(l) * sp.hd(l);
            assert!(ka[l][..n] == kb[l][..n] && va[l][..n] == vb[l][..n], "KV differs in layer {l} (seed {seed})");
        }
    }
}

/// The fused `gate_up` tensor and the separate `gate` and `up` tensors give the same bits.
#[test]
fn gemma4_moe_fused_and_separate_expert_tensors_agree() {
    let sp = moe_like();
    let w = moe_weights(&sp, 81);
    let w2 = unfuse(&w);
    assert!(w2.iter().any(|t| t.name == "blk.0.ffn_gate_exps.weight") && !w2.iter().any(|t| t.name.contains("gate_up")));
    let tk = toks(14);
    let mut logits = Vec::new();
    for ws in [&w, &w2] {
        let path = write_to_tmp(&sp, ws, "g4-moe-layout");
        let m = Model::load_with(&path, false).expect("load");
        let _ = std::fs::remove_file(&path);
        let mut s = m.new_session(32);
        m.forward_batch(&mut s, &tk, 0, true);
        logits.push(s.logits.clone());
    }
    assert!(bits_eq(&logits[0], &logits[1]), "the two layouts of the expert tensors disagree");
}

/// The router: softmax over all experts, the largest k, a tie goes to the lower index, weights renormalised (or not), in index order.
#[test]
fn gemma4_moe_router_ties_go_to_the_lowest_index() {
    let sel = gemma4::moe::select(&[1.0, 3.0, 3.0, 3.0, 0.0], 2, true);
    assert_eq!(sel, vec![(1, 0.5), (2, 0.5)], "a tie between three experts for two places");
    let sel = gemma4::moe::select(&[3.0, 3.0, 0.0, 3.0, 3.0, 3.0], 3, true);
    assert_eq!(sel.iter().map(|e| e.0).collect::<Vec<_>>(), vec![0, 1, 3]);
    let sel = gemma4::moe::select(&[0.0, 0.0, 10.0, 0.0, 0.0], 1, true);
    assert_eq!(sel, vec![(2, 1.0)]);
    let sel = gemma4::moe::select(&[0.0, 0.0, 10.0, 0.0, 0.0], 1, false);
    assert!(sel[0].0 == 2 && sel[0].1 < 1.0 && sel[0].1 > 0.99, "{sel:?}");
    let sel = gemma4::moe::select(&[0.5, 2.0, 1.0, 1.5], 3, true);
    let total: f32 = sel.iter().map(|e| e.1).sum();
    assert!((total - 1.0).abs() < 1e-6 && sel.iter().map(|e| e.0).collect::<Vec<_>>() == vec![1, 2, 3]);
}

/// A file with experts that is not well formed is refused with a message that names the problem.
#[test]
fn gemma4_moe_loader_refusals() {
    let sp = moe_like();
    let w = moe_weights(&sp, 91);
    // more experts used than there are
    USED.with(|c| c.set(9));
    let p1 = write_to_tmp(&sp, &w, "g4-moe-bad1");
    USED.with(|c| c.set(3));
    let e = Model::load_with(&p1, false).err().expect("must be refused");
    let _ = std::fs::remove_file(&p1);
    assert!(e.contains("experts"), "{e}");
    // a missing per-expert scale
    let w2: Vec<T> = clone_all(&w).into_iter().filter(|t| t.name != "blk.1.ffn_down_exps.scale").collect();
    let p2 = write_to_tmp(&sp, &w2, "g4-moe-bad2");
    let e = Model::load_with(&p2, false).err().expect("must be refused");
    let _ = std::fs::remove_file(&p2);
    assert!(e.contains("ffn_down_exps.scale"), "{e}");
    // a router scale of the wrong length
    let mut w3: Vec<T> = clone_all(&w).into_iter().filter(|t| t.name != "blk.0.ffn_gate_inp.scale").collect();
    w3.push(T { name: "blk.0.ffn_gate_inp.scale".into(), dims: vec![sp.n_embd - 1], data: vec![1.0; sp.n_embd - 1] });
    let p3 = write_to_tmp(&sp, &w3, "g4-moe-bad3");
    let e = Model::load_with(&p3, false).err().expect("must be refused");
    let _ = std::fs::remove_file(&p3);
    assert!(e.contains("unexpected expert shapes in layer 0"), "{e}");
    // the expert tensors with the wrong number of rows
    let mut w4: Vec<T> = clone_all(&w).into_iter().filter(|t| t.name != "blk.2.ffn_down_exps.weight").collect();
    w4.push(T { name: "blk.2.ffn_down_exps.weight".into(), dims: vec![MOE_NF, sp.n_embd, MOE_E - 1], data: vec![0.1; (MOE_E - 1) * sp.n_embd * MOE_NF] });
    let p4 = write_to_tmp(&sp, &w4, "g4-moe-bad4");
    let e = Model::load_with(&p4, false).err().expect("must be refused");
    let _ = std::fs::remove_file(&p4);
    assert!(e.contains("unexpected expert shapes in layer 2"), "{e}");
}

/// The catalog row and the memory row of the 26B-A4B: experimental, Apache 2.0, Google's own file, the arithmetic of the study (225,280 K+V bytes per token).
#[test]
fn gemma4_26b_catalog_and_memory_rows() {
    let e = crate::catalog::find("gemma4-26b-a4b").expect("catalog entry");
    assert!(!e.native, "native only after a comparison with llama.cpp");
    assert_eq!(crate::catalog::native_state(e), "experimental");
    assert_eq!((e.license, e.non_commercial, e.ctx_k), ("Apache 2.0", false, 256));
    assert!(e.sha256.len() == 64 && e.sha256.bytes().all(|b| b.is_ascii_hexdigit()));
    assert!(e.url.starts_with("https://huggingface.co/google/") && e.url.ends_with(e.file));
    assert!(e.desc.contains("EXPERIMENTAL") && e.size > 14_000_000_000 && e.size < 15_000_000_000);
    let a = crate::fit_data::row_for("gemma4-26b-a4b").expect("memory row");
    assert_eq!(a.name, "gemma4");
    assert_eq!((a.kv_full + a.kv_local) * 2, 225_280);
    assert_eq!(a.window, 1024);
    assert!(a.moe && a.kv_local > 0 && a.kv_full > 0);
}

/// One load of the REAL 26B-A4B file on a machine with enough memory (the file is above 14 GB: NOT for the 15.9 GB development machine). Checks that
/// every layer has its experts, batch == token by token (logits and KV) over a short chat prompt, finite logits, and prints a short greedy reply to
/// read. `BURITI_TEST_MODEL=<gemma-4-26B_q4_0-it.gguf> cargo test gemma4_moe_real -- --ignored --nocapture`. For the logits against llama.cpp use
/// `tools/compare-logits.ps1` with the same file (see the decision draft).
#[test]
#[ignore]
fn gemma4_moe_real() {
    let path = std::env::var("BURITI_TEST_MODEL").expect("set BURITI_TEST_MODEL");
    let t0 = std::time::Instant::now();
    let m = Model::load(std::path::Path::new(&path)).expect("load the model");
    let g = m.g4.as_ref().expect("gemma4");
    assert_eq!(m.cfg.n_layer, 30);
    assert!(g.has_experts_in_every_layer(), "a layer without experts");
    println!("loaded in {:.0} s", t0.elapsed().as_secs_f64());
    let ask = std::env::var("BURITI_TEST_TEXT").unwrap_or_else(|_| "What is the capital of France? Answer in one short sentence.".into());
    let ids = m.tok.chat_prompt(&[msg("user", &ask)]);
    println!("prompt ({} tokens): {:?}", ids.len(), m.tok.render_all(&ids));
    let mut a = m.new_session(256);
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i == ids.len() - 1);
    }
    let mut b = m.new_session(256);
    let cut = [ids.len() / 3, ids.len() / 3 + 9.min(ids.len() / 3), ids.len()];
    let mut i = 0;
    for hi in cut {
        m.forward_batch(&mut b, &ids[i..hi], i, hi == ids.len());
        i = hi;
    }
    assert!(a.logits.iter().all(|x| x.is_finite()), "non-finite logits");
    assert!(a.logits.iter().zip(&b.logits).all(|(x, y)| x.to_bits() == y.to_bits()), "batch logits differ from token by token");
    let (ka, va) = a.kv();
    let (kb, vb) = b.kv();
    for l in 0..ka.len() {
        assert!(ka[l] == kb[l] && va[l] == vb[l], "KV differs in layer {l}");
    }
    println!("batch == token by token over {} tokens: logits and KV identical", ids.len());
    let t1 = std::time::Instant::now();
    let (mut pos, mut out) = (ids.len(), Vec::new());
    for _ in 0..24 {
        let next = b.logits.iter().enumerate().max_by(|p, q| p.1.total_cmp(q.1)).unwrap().0 as u32;
        if m.tok.eos.contains(&next) {
            break;
        }
        out.extend(m.tok.token_bytes(next));
        m.forward(&mut b, next, pos, true);
        pos += 1;
    }
    println!("greedy reply ({:.0} s, measured under load): {:?}", t1.elapsed().as_secs_f64(), String::from_utf8_lossy(&out));
}
