//! Last-layer skip in the batched prefill (A28-S119-1): in the last layer only K and V are needed for every token; the query,
//! the attention, the output projection and the FFN are needed only for the LAST token, and only when the batch asks for logits.
//! The result must be identical to the unskipped path: logits and KV bytes, bit for bit (project principle 1). Synthetic models.
//!
//! The reference is the one-token path (`forward`), which is untouched. Planted bugs (`BURITI_PLANT_A28_LASTSKIP`, test builds):
//! 1 the last token is skipped too; 2 the skip starts one layer early; 3 the query of the wrong row; 4 the attention rows are not
//! shifted; 5 the skip also runs when hidden states are wanted. Each must make at least one test here fail.

use super::model::golden_tests::{write_model, Gt};
use super::model::gpu_moe_kit::{tmp_path, write_moe, MoeSpec, QkNorm};
use super::model::lora_tests::base_weights;
use super::model::LAST_SKIPPED;
use super::Model;

const CTX: usize = 96;
const N: usize = 41;

fn models() -> Vec<(String, Model)> {
    let mut out = Vec::new();
    let dense: [(&str, Gt, bool, bool); 4] = [("llama", Gt::Q8_0, false, true), ("qwen2", Gt::F32, false, false), ("llama", Gt::Q4_0, false, true), ("qwen2", Gt::Q4_1, true, false)];
    for (arch, ty, qe, repack) in dense {
        let path = tmp_path("lastskip");
        write_model(&base_weights(arch, 0x5eed_0119), ty, qe, arch, &path);
        out.push((format!("{arch} {ty:?} repack={repack}"), Model::load_with(&path, repack).unwrap()));
        std::fs::remove_file(&path).ok();
    }
    let path = tmp_path("lastskip-moe");
    write_moe(&MoeSpec::small(Gt::Q8_0, Gt::Q8_0, Gt::Q4_0, QkNorm::PerHead), &path);
    out.push(("qwen3moe".to_string(), Model::load_with(&path, false).unwrap()));
    std::fs::remove_file(&path).ok();
    out
}

fn prompt(m: &Model) -> Vec<u32> {
    let span = 250u32.min(m.cfg.n_vocab as u32 - 5);
    (0..N as u32).map(|i| 4 + (i * 41 + 7 + (i * i) % 11) % span).collect()
}

fn bits(v: &[f32]) -> Vec<u32> {
    v.iter().map(|x| x.to_bits()).collect()
}

fn kv_bytes(m: &Model, s: &super::model::Session, n: usize) -> Vec<u16> {
    let kv_dim = m.cfg.n_kv * m.cfg.head_dim;
    let (k, v) = s.kv();
    let mut out = Vec::new();
    for l in 0..k.len() {
        out.extend_from_slice(&k[l][..n * kv_dim]);
        out.extend_from_slice(&v[l][..n * kv_dim]);
    }
    out
}

/// Token by token: the logits after every position and the KV.
fn sequential(m: &Model, toks: &[u32]) -> (Vec<Vec<u32>>, Vec<u16>) {
    let mut s = m.new_session(CTX);
    let mut logits = Vec::new();
    for (i, &t) in toks.iter().enumerate() {
        m.forward(&mut s, t, i, true);
        logits.push(bits(&s.logits));
    }
    (logits, kv_bytes(m, &s, toks.len()))
}

#[test]
fn skipping_the_last_layer_changes_no_bit() {
    let mut failures = Vec::new();
    for (name, m) in models() {
        let toks = prompt(&m);
        let (want, want_kv) = sequential(&m, &toks);
        for chunks in [&[41usize][..], &[23, 18], &[32, 8, 1], &[1, 40], &[7, 7, 7, 7, 7, 6]] {
            let mut s = m.new_session(CTX);
            let mut at = 0;
            for (c, &len) in chunks.iter().enumerate() {
                let last = c + 1 == chunks.len();
                m.forward_batch(&mut s, &toks[at..at + len], at, last);
                // the skip really happens: every row of a batch without logits, all but the last one otherwise
                let skipped = LAST_SKIPPED.with(|c| c.get());
                let expect = if last { len - 1 } else { len };
                if skipped != expect {
                    failures.push(format!("{name} {chunks:?} batch {c}: {skipped} rows skipped, expected {expect}"));
                }
                at += len;
            }
            if bits(&s.logits) != want[N - 1] {
                failures.push(format!("{name} {chunks:?}: logits differ"));
            }
            if kv_bytes(&m, &s, N) != want_kv {
                failures.push(format!("{name} {chunks:?}: KV differs"));
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

/// Hidden states want every row of the last layer: no skip there.
#[test]
fn hidden_states_keep_every_row() {
    let mut failures = Vec::new();
    for (name, m) in models() {
        let toks = prompt(&m);
        let (want, want_kv) = sequential(&m, &toks);
        let mut s = m.new_session(CTX);
        let mut rows = Vec::new();
        m.forward_hidden(&mut s, &toks, 0, &mut rows).unwrap();
        assert_eq!(LAST_SKIPPED.with(|c| c.get()), 0, "{name}");
        if kv_bytes(&m, &s, N) != want_kv {
            failures.push(format!("{name}: KV differs"));
        }
        let ne = m.cfg.n_embd;
        for i in 0..N {
            m.logits_from_hidden(&mut s, &rows[i * ne..(i + 1) * ne]);
            if bits(&s.logits) != want[i] {
                failures.push(format!("{name}: hidden row {i} differs"));
                break;
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}
