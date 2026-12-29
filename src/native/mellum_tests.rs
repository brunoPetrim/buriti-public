//! Mellum 2.1 (`mellum.rs`): a synthetic model against the f64 reference of `a71_moe_kit.rs`, the loader's refusals, and one ignored test for a real
//! file (or a cut of it). NOT covered here: any number of llama.cpp and the real vocabulary. Planted bugs: see `mellum.rs`.

use super::a71_moe_kit::{check_batch_is_sequential, check_reference, gguf, load, reference, toks, weights, worst, Spec};
use super::Model;
use crate::native::gguf::Value;

/// Five layers (sliding x3, full, sliding), a window of 4, YaRN factor 16 over 64 positions, Q wider than the residual stream.
const MINI: Spec = Spec {
    arch: "mellum",
    pre: "mellum2",
    template: include_str!("../../tools/fixtures/templates/mellum2.jinja"),
    specials: &[("<|endoftext|>", 3), ("<|im_start|>", 3), ("<|im_end|>", 3), ("<think>", 4), ("</think>", 4), ("<tool_call>", 4), ("</tool_call>", 4)],
    eos: 2,
    n_layer: 5,
    embd: 64,
    heads: 4,
    kv: 2,
    hd: 32,
    ff_dense: 96,
    ff_exp: 32,
    shared: 0,
    n_expert: 8,
    used: 3,
    dense_lead: 0,
    sliding: &[true, true, true, false, true],
    window: 4,
    base: 10_000.0,
    base_swa: 500.0,
    yarn: Some((16.0, 64)),
    qk_norm: true,
    gate: false,
    sigmoid_router: false,
    scale: 1.0,
};

#[test]
fn a71_mellum_the_engine_matches_the_f64_reference() {
    check_reference(&MINI);
}

#[test]
fn a71_mellum_batch_equals_sequential_bit_for_bit() {
    check_batch_is_sequential(&MINI);
}

/// The comparison proves nothing unless the reference reacts to what is special here: the kinds of the layers and the YaRN of the full ones.
#[test]
fn a71_mellum_the_layer_kinds_and_yarn_are_visible_in_the_reference() {
    let (w, t) = (weights(&MINI, 7), toks(26, 7));
    let right = reference(&MINI, &w, &t);
    let tol = 3e-3 * right.iter().fold(1f64, |s, v| s.max(v.abs()));
    for (what, other) in [
        ("all layers full", Spec { sliding: &[false; 5], ..MINI }),
        ("no YaRN", Spec { yarn: None, ..MINI }),
        ("a window of 5", Spec { window: 5, ..MINI }),
        ("the other base", Spec { base_swa: MINI.base, ..MINI }),
    ] {
        let d = reference(&other, &w, &t).iter().zip(&right).map(|(a, b)| (a - b).abs()).fold(0f64, f64::max);
        assert!(d > 3.0 * tol, "{what}: almost the same logits ({d}, tolerance {tol})");
    }
}

#[test]
fn a71_mellum_the_loader_reads_the_layout() {
    let m = load(&MINI, &weights(&MINI, 5));
    let c = &m.cfg;
    assert_eq!((c.n_layer, c.n_embd, c.n_head, c.n_kv, c.head_dim, c.n_ff, c.n_expert, c.n_expert_used, c.window), (5, 64, 4, 2, 32, 32, 8, 3, 4));
    assert_eq!(m.layers.iter().map(|l| (l.swa, l.local)).collect::<Vec<_>>(), MINI.sliding.iter().map(|&s| (s, s)).collect::<Vec<_>>());
    assert!(!c.rope_norm && c.moe_norm, "NeoX pairs, weights of the chosen experts divided by their sum");
    assert!((c.rope_mscale - (1.0 + 0.1 * 16f32.ln())).abs() < 1e-6, "the yarn_attn_factor of the file (0.5 here) is ignored: {}", c.rope_mscale);
    assert_eq!(m.local_mscale(), 1.0, "no YaRN in the sliding layers");
    assert!(m.gpu_view().is_err(), "CPU only: the GPU pass has one magnitude for both kinds of layer");
    assert!(m.tok.thinking_switch());
}

/// A file with a number instead of the list: every p-th layer is full (4 when the key is missing).
#[test]
fn a71_mellum_a_scalar_pattern_makes_every_pth_layer_full() {
    let w = weights(&MINI, 5);
    for (p, want) in [(4u64, vec![true, true, true, false, true]), (2, vec![true, false, true, false, true])] {
        let m = Model::from_gguf(gguf(&MINI, &w, false, &[("attention.sliding_window_pattern", Value::U(p))]), false).expect("model");
        assert_eq!(m.layers.iter().map(|l| l.swa).collect::<Vec<_>>(), want);
    }
}

#[test]
fn a71_mellum_variants_that_would_run_wrong_are_refused() {
    let w = weights(&MINI, 5);
    for (key, v, word) in [
        ("expert_gating_func", Value::U(2), "expert_gating_func"),
        ("nextn_predict_layers", Value::U(1), "multi-token-prediction"),
        ("rope.scaling.type", Value::S("longrope".into()), "rope.scaling.type"),
        ("rope.scaling.yarn_beta_fast", Value::F(16.0), "beta"),
        ("attention.sliding_window_pattern", Value::A(vec![Value::B(true); 2]), "sliding_window_pattern"),
    ] {
        let e = Model::from_gguf(gguf(&MINI, &w, false, &[(key, v)]), false).err().unwrap_or_else(|| panic!("{key} must be refused"));
        assert!(e.contains(word), "{key}: {e}");
    }
}

/// A real file of round a71 (Mellum 2.1 or MiniCPM5 15B-A2.5B), whole or cut with `tools/cut-model.js`: it loads, the prompt read in one batch equals
/// the prompt read token by token (logits and KV bytes) and the best tokens are printed. The text a cut model writes means nothing.
/// BURITI_TEST_A71=<file.gguf> <test exe> a71_real_file --ignored --nocapture
#[test]
#[ignore]
fn a71_real_file_loads_and_both_paths_agree() {
    let path = std::env::var("BURITI_TEST_A71").expect("set BURITI_TEST_A71 to the GGUF");
    let m = Model::load(std::path::Path::new(&path)).expect("the file loads");
    let chat = m.tok.chat_prompt(&[crate::engine::ChatMsg { role: "user".into(), content: "Write a Rust function that adds 12 and 345.".into() }]);
    println!("CHAT {chat:?}");
    println!("TEXT {}", m.tok.render_all(&chat));
    let ids = &chat[..chat.len().min(24)];
    let (mut a, mut b) = (m.new_session(64), m.new_session(64));
    for (i, &t) in ids.iter().enumerate() {
        m.forward(&mut a, t, i, i + 1 == ids.len());
    }
    m.forward_batch(&mut b, ids, 0, true);
    assert!(a.logits.iter().all(|v| v.is_finite()), "logits are finite");
    let mut order: Vec<usize> = (0..a.logits.len()).collect();
    order.sort_by(|&i, &j| a.logits[j].total_cmp(&a.logits[i]));
    println!("TOP {:?}", order[..5].iter().map(|&i| (i, a.logits[i])).collect::<Vec<_>>());
    assert!(a.k == b.k && a.v == b.v, "the KV bytes of the two paths differ");
    let want: Vec<f64> = a.logits.iter().map(|&v| v as f64).collect();
    assert_eq!(worst(&b.logits, &want), 0.0, "the logits of the two paths differ");
}
