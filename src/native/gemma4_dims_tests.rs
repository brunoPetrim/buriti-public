//! Gemma 4 at the REAL 12B head geometry (A21-S32; the open point of D260/D271 and ROADMAP item 41).
//!
//! The older synthetic models (`e_like`, `b_like`) use head dimensions of 16 and 32 and 4 query heads; the real 12B has 256 / 512, 16 query heads,
//! 8 KV heads on the sliding layers and ONE on the global layers (a group of 16), K == V on the global layers, the real `rope_freqs` shape (64 ones then
//! 192 values of 1e30) and a 5 + 1 layer pattern. Nothing there was ever run at that geometry except on the real file, where the hidden state
//! differs from llama.cpp's by up to 35 percent (D267, D271). These tests run the SAME engine code at that geometry against the naive f64 reference,
//! with float (F32) weights, so they exclude the geometry-dependent candidates (head dimension 512 in the attention kernels and the cache, the
//! proportional rope at 256 pairs, the group of 16, K == V with one KV head, the window) and the large-activation candidates (a gate of the size of
//! hundreds through the GELU). What they CANNOT see: anything that depends on the quantised weights or the int8 activations (the synthetic files are
//! F32), the real vocabulary, or the real values of the 12B. A pass here means "the engine's graph is right at this geometry", which is the opposite of
//! a proof that the real file is right.
//!
//! Planted bugs (`BURITI_PLANT_A21_G4DIMS=n`, read by the built test executable, see `gemma4::plant_a21`):
//! 1 = the upper half of V is zeroed when the head dimension is above 256 (caught by `real_head_dims_match_the_f64_reference` and by the strict batch test);
//! 2 = the FFN gate is clamped to +-8 (caught by `large_gates_match_the_f64_reference`; the first test does not reach gates that large).

use super::*;

/// The 12B at real head geometry, with a small width and a short stack so that the f64 reference stays cheap: 16 query heads, 8 KV heads of 256 on the
/// sliding layers, 1 KV head of 512 on the global one, 5 sliding layers then 1 global, K == V on the global layer, window 12 (shorter than the 20 tokens).
fn real_dims() -> Spec {
    Spec {
        n_embd: 64,
        n_head: 16,
        kv_swa: 8,
        kv_full: 1,
        hd_swa: 256,
        hd_full: 512,
        swa: vec![true, true, true, true, true, false],
        n_ff: vec![96; 6],
        shared: 0,
        n_ple: 0,
        window: 12,
        kv_eq_v: true,
    }
}

fn check(sp: &Spec, w: &[T], what: &str) -> (Session, Session, f64) {
    let tk = toks(20);
    let path = tmp_path("g4-dims");
    write_model(sp, w, &path);
    let (_m, a, b) = run_both(&path, &tk);
    let _ = std::fs::remove_file(&path);
    let want = reference(sp, w, &tk, Wrong::default());
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    let tol = 3e-3 * scale.max(1.0);
    let (d1, d2) = (diff(&a.logits, &want), diff(&b.logits, &want));
    eprintln!("{what}: token by token {d1:.2e}, batch {d2:.2e} (largest logit {scale:.2}, tolerance {tol:.2e})");
    assert!(a.logits.iter().all(|x| x.is_finite()), "{what}: non-finite logits");
    assert!(d1 < tol && d2 < tol, "{what}: far from the f64 reference: {d1} / {d2} (tolerance {tol})");
    (a, b, tol)
}

/// The engine at the real 12B head geometry agrees with the f64 reference, and the reference is not blind to the features that matter there.
#[test]
fn real_head_dims_match_the_f64_reference() {
    let sp = real_dims();
    let w = weights(&sp, 71);
    let (a, _b, tol) = check(&sp, &w, "real dims");
    let tk = toks(20);
    // teeth: these features must change the answer by far more than the tolerance at this geometry
    let cases = [
        ("attention scale 1/sqrt(d)", Wrong { scale_inv_sqrt: true, ..Default::default() }),
        ("V norm", Wrong { no_v_norm: true, ..Default::default() }),
        ("K == V takes the raw projection", Wrong { kv_eq_v_normed: true, ..Default::default() }),
    ];
    for (what, wr) in cases {
        let d = diff(&a.logits, &reference(&sp, &w, &tk, wr));
        eprintln!("  real dims / {what}: {d:.3e}");
        assert!(d > 3.0 * tol, "real dims: '{what}' is not detected (difference {d}, tolerance {tol})");
    }
    // informative only (not asserted: the margin at 20 tokens is not known): the proportional rope, the window and the K norm weight
    for (what, wr) in [
        ("proportional rope of the global layer", Wrong { plain_global_rope: true, ..Default::default() }),
        ("sliding window", Wrong { no_window: true, ..Default::default() }),
        ("K norm weight", Wrong { unweighted_k_norm: true, ..Default::default() }),
    ] {
        eprintln!("  real dims / {what} (informative): {:.3e}", diff(&a.logits, &reference(&sp, &w, &tk, wr)));
    }
}

/// Batch == token by token, bit for bit, logits and KV, at the real head geometry (a group of 16 on one KV head, head dimension 512).
#[test]
fn real_head_dims_batch_equals_sequential_strict() {
    let sp = real_dims();
    let w = weights(&sp, 72);
    let tk = toks(20);
    let path = tmp_path("g4-dims-strict");
    write_model(&sp, &w, &path);
    let (_m, a, b) = run_both(&path, &tk);
    let _ = std::fs::remove_file(&path);
    assert!(bits_eq(&a.logits, &b.logits), "real dims: batch logits differ from token by token");
    let (ka, va) = a.kv();
    let (kb, vb) = b.kv();
    for l in 0..ka.len() {
        assert!(ka[l] == kb[l] && va[l] == vb[l], "real dims: KV differs in layer {l}");
    }
    // and the planted bug 1 must be seen by a comparison with the reference, not only by the strictness (the strictness holds for any deterministic bug)
    let want = reference(&sp, &w, &tk, Wrong::default());
    let scale = want.iter().fold(0f64, |m, v| m.max(v.abs()));
    assert!(diff(&a.logits, &want) < 3e-3 * scale.max(1.0), "real dims: far from the f64 reference");
}

/// Large pre-activation values: the norm weights of the FFN are scaled by 40, so the gate and up projections reach values in the hundreds, as the
/// massive activations of a real model make them (the hidden state of the 12B changes its norm by a factor of 40 between layers 12 and 24, D271).
/// The GELU must stay on the exact curve (`x` for large positive, `0` for large negative) and the f32 residual must not lose the small contributions.
#[test]
fn large_gates_match_the_f64_reference() {
    let sp = real_dims();
    let mut w = weights(&sp, 73);
    for t in w.iter_mut() {
        if t.name.ends_with(".ffn_norm.weight") {
            t.data.iter_mut().for_each(|v| *v *= 40.0);
        }
    }
    // one token with a huge embedding (the BOS of a real model carries the largest activations): scale its row of the tied embedding
    let tk = toks(20);
    let first = tk[0] as usize;
    let e = sp.n_embd;
    for t in w.iter_mut() {
        if t.name == "token_embd.weight" {
            // the tied output matrix changes too; the reference reads the same tensor, so both see the same model
            t.data[first * e..(first + 1) * e].iter_mut().for_each(|v| *v *= 30.0);
        }
    }
    check(&sp, &w, "large gates");
}
