//! P21: the prefill attention over blocks of query tokens (`vmath::attend_block`) inside `forward_batch` gives the same bits as the
//! one-token path (`forward`, untouched): logits and KV bytes, for several block sizes and batch cuts, full layers, sliding-window
//! layers and soft capping. Synthetic models. Planted bugs: `BURITI_PLANT_A30_ATTNBLOCK` (list at `vmath::a30_plant`).

use super::golden_tests::{write_model, Gt};
use super::gpu_moe_kit::tmp_path;
use super::lora_tests::base_weights;
use super::{Model, Session};
use crate::native::vmath::{block_supported, ATTN_BLOCK_LAYERS, ATTN_BLOCK_TEST};

const CTX: usize = 96;
const N: usize = 41;

fn model(arch: &str, ty: Gt, qe: bool, repack: bool) -> Model {
    let path = tmp_path("attnblock");
    write_model(&base_weights(arch, 0x5eed_0021), ty, qe, arch, &path);
    let m = Model::load_with(&path, repack).unwrap();
    std::fs::remove_file(&path).ok();
    m
}

fn prompt(m: &Model) -> Vec<u32> {
    let span = 250u32.min(m.cfg.n_vocab as u32 - 5);
    (0..N as u32).map(|i| 4 + (i * 41 + 7 + (i * i) % 11) % span).collect()
}

/// Logits and every KV element of the first `N` positions.
fn result(m: &Model, s: &Session) -> (Vec<u32>, Vec<u16>) {
    let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
    let (k, v) = s.kv();
    let mut kv = Vec::new();
    for l in 0..k.len() {
        kv.extend_from_slice(&k[l][..N * kv_dim]);
        kv.extend_from_slice(&v[l][..N * kv_dim]);
    }
    (s.logits.iter().map(|x| x.to_bits()).collect(), kv)
}

fn check(name: &str, m: &Model, failures: &mut Vec<String>) {
    let toks = prompt(m);
    let mut s = m.new_session(CTX);
    for (i, &t) in toks.iter().enumerate() {
        m.forward(&mut s, t, i, i + 1 == N);
    }
    let want = result(m, &s);
    for block in [1usize, 2, 3, 4, 8, 32] {
        for chunks in [&[41usize][..], &[23, 18], &[32, 8, 1], &[7, 7, 7, 7, 7, 6]] {
            ATTN_BLOCK_TEST.with(|c| c.set(Some(block)));
            ATTN_BLOCK_LAYERS.with(|c| c.set(0));
            let mut s = m.new_session(CTX);
            let mut at = 0;
            for (i, &len) in chunks.iter().enumerate() {
                m.forward_batch(&mut s, &toks[at..at + len], at, i + 1 == chunks.len());
                at += len;
            }
            ATTN_BLOCK_TEST.with(|c| c.set(None));
            // the route under test really ran (or really did not)
            let used = ATTN_BLOCK_LAYERS.with(|c| c.get()) > 0;
            let expect = block > 1 && block_supported(m.cfg.head_dim);
            if used != expect {
                failures.push(format!("{name} block {block} {chunks:?}: block route used = {used}, expected {expect}"));
            }
            let got = result(m, &s);
            if got.0 != want.0 {
                failures.push(format!("{name} block {block} {chunks:?}: logits differ"));
            }
            if got.1 != want.1 {
                failures.push(format!("{name} block {block} {chunks:?}: KV differs"));
            }
        }
    }
}

#[test]
fn attn_block_prefill_equals_token_by_token() {
    let cases: [(&str, Gt, bool, bool); 4] = [("llama", Gt::Q8_0, false, true), ("qwen2", Gt::F32, false, false), ("llama", Gt::Q4_0, false, true), ("qwen2", Gt::Q4_1, true, false)];
    let mut failures = Vec::new();
    for (arch, ty, qe, repack) in cases {
        let name = format!("{arch} {ty:?} repack={repack}");
        check(&name, &model(arch, ty, qe, repack), &mut failures);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Sliding window (each token of a block has its own first position) and Gemma 2's soft capping.
#[test]
fn attn_block_prefill_with_window_and_soft_cap() {
    let mut failures = Vec::new();
    for (window, cap) in [(5usize, 0.0f32), (1, 0.0), (0, 3.0), (11, 3.0)] {
        let mut m = model("llama", Gt::Q8_0, false, true);
        m.cfg.window = window;
        m.cfg.att_softcap = cap;
        if window > 0 {
            m.layers.iter_mut().for_each(|l| l.swa = true);
        }
        check(&format!("window {window} cap {cap}"), &m, &mut failures);
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
