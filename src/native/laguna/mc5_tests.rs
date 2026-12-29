//! MiniCPM5 15B-A2.5B (`mc5.rs`): a synthetic model against the f64 reference of `src/native/a71_moe_kit.rs` and the loader's refusals. The ignored
//! test for a real file is `a71_real_file_loads_and_both_paths_agree` in `src/native/mellum_tests.rs`. Planted bugs: see `mc5.rs`.

use super::*;
use crate::native::laguna::LOCK;
use crate::native::model::a71_moe_kit::{check_batch_is_sequential, check_reference, gguf, load as load_mini, reference, toks, weights, Spec};

/// Three layers (dense, MoE, MoE), two shared experts, a sigmoid router with bias and scale, a gate per element.
const MINI: Spec = Spec {
    arch: "minicpm5_moe",
    pre: "minicpm5",
    template: include_str!("../../../tools/fixtures/templates/minicpm5.jinja"),
    specials: &[("<s>", 3), ("</s>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<think>", 4), ("</think>", 4)],
    eos: 1,
    n_layer: 3,
    embd: 64,
    heads: 4,
    kv: 2,
    hd: 32,
    ff_dense: 96,
    ff_exp: 32,
    shared: 2,
    n_expert: 10,
    used: 3,
    dense_lead: 1,
    sliding: &[],
    window: 0,
    base: 5_000_000.0,
    base_swa: 0.0,
    yarn: None,
    qk_norm: false,
    gate: true,
    sigmoid_router: true,
    scale: 3.66,
};

/// The Laguna tests plant defects in the shared forward pass while they hold this lock.
fn turn() -> std::sync::MutexGuard<'static, ()> {
    LOCK.lock().unwrap_or_else(|e| e.into_inner())
}

#[test]
fn a71_mc5_the_engine_matches_the_f64_reference() {
    let _g = turn();
    check_reference(&MINI);
}

#[test]
fn a71_mc5_batch_equals_sequential_bit_for_bit() {
    let _g = turn();
    check_batch_is_sequential(&MINI);
}

#[test]
fn a71_mc5_the_gate_and_the_shared_expert_are_visible_in_the_reference() {
    let (w, t) = (weights(&MINI, 7), toks(26, 7));
    let right = reference(&MINI, &w, &t);
    let tol = 3e-3 * right.iter().fold(1f64, |s, v| s.max(v.abs()));
    for (what, other) in [("no gate", Spec { gate: false, ..MINI }), ("no shared expert", Spec { shared: 0, ..MINI }), ("no scale", Spec { scale: 1.0, ..MINI })] {
        let d = reference(&other, &w, &t).iter().zip(&right).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        assert!(d > 3.0 * tol, "{what}: almost the same logits ({d}, tolerance {tol})");
    }
}

#[test]
fn a71_mc5_the_loader_reads_the_layout() {
    let _g = turn();
    let m = load_mini(&MINI, &weights(&MINI, 5));
    let l = m.lag.as_ref().expect("the Laguna forward pass");
    assert!(l.gate_sigmoid && l.family() == "MiniCPM5 MoE");
    assert_eq!((l.n_ff_exp, l.n_ff_sh, l.n_ff_dense, l.route.k, l.route.norm, l.route.scale), (32, 64, 96, 3, true, 3.66));
    assert!(matches!(l.layers[0].ffn, LagFfn::Dense { .. }) && l.layers[1..].iter().all(|x| matches!(x.ffn, LagFfn::Moe(_))));
    assert!(l.layers.iter().all(|x| !x.swa && x.q_norm.is_empty() && x.k_norm.is_empty() && x.wg.rows == 128));
    assert_eq!((m.cfg.window, l.yarn_full.ext_factor, l.yarn_full.base), (0, 0.0, 5_000_000.0));
    assert!(m.gpu_view().is_err(), "CPU only");
    assert!(m.tok.thinking_switch(), "the chat of the dense MiniCPM5 files");
}

#[test]
fn a71_mc5_variants_that_would_run_wrong_are_refused() {
    let w = weights(&MINI, 5);
    for (key, v, word) in [
        ("expert_gating_func", Value::U(1), "expert_gating_func"),
        ("expert_shared_count", Value::U(0), "expert_shared_count"),
        ("rope.scaling.type", Value::S("yarn".into()), "rope.scaling.type"),
        ("attention.value_length", Value::U(16), "head sizes"),
        ("expert_shared_count", Value::U(3), "ffn_gate_shexp"),
    ] {
        let e = Model::from_gguf(gguf(&MINI, &w, false, &[(key, v)]), false).err().unwrap_or_else(|| panic!("{key} must be refused"));
        assert!(e.contains(word), "{key}: {e}");
    }
}
