//! Tests of the hidden-state hook over the committed synthetic Qwen3 fixture (2 layers, width 32, random Q8_0 weights). There is
//! no f64 reference of the fixture here: the checks compare the hook with the ordinary paths of the same engine and test the
//! properties the FLUX.2 text encoder depends on. Not covered: a real Qwen3-4B file and its real vocabulary.
//! Planted bugs 10, 11, 12 and 15 of `BURITI_PLANT_A26_FLUX` must fail here.

use std::sync::atomic::AtomicBool;

use super::*;

fn fixture() -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("tools").join("fixtures").join("synth").join("qwen3.gguf")
}

fn model() -> Model {
    Model::load_with(&fixture(), false).expect("the synthetic qwen3 fixture")
}

const IDS: [u32; 7] = [72, 101, 108, 108, 111, 32, 119];

fn taps(m: &Model, ids: &[u32], pad: u32, len: usize, after: &[usize]) -> Vec<f32> {
    hidden_taps(m, ids, pad, len, after, &AtomicBool::new(false)).expect("taps")
}

fn close(a: &[f32], b: &[f32]) -> bool {
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| (x - y).abs() <= 1e-4 * (1.0 + y.abs()))
}

/// The last tap, after the output norm, is what `forward_hidden` returns: the tap counts layers correctly.
#[test]
fn the_tap_after_the_last_layer_matches_the_ordinary_hidden_states() {
    let m = model();
    let n = m.cfg.n_embd;
    let got = taps(&m, &IDS, 0, IDS.len(), &[2]);
    let mut s = m.new_session_kv(IDS.len(), false);
    let mut want = Vec::new();
    m.forward_hidden(&mut s, &IDS, 0, &mut want).unwrap();
    // `forward_hidden` applies the final RMSNorm: apply the same norm (with the weight of the file) to the taps
    let g = super::super::gguf::Gguf::open(&fixture()).unwrap();
    let info = &g.tensors["output_norm.weight"];
    let w: Vec<f32> = g.mmap[info.offset..info.offset + 4 * n].chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect();
    for (p, (row, want)) in got.chunks(n).zip(want.chunks(n)).enumerate() {
        let ms = row.iter().map(|x| (*x as f64) * (*x as f64)).sum::<f64>() / n as f64;
        for c in 0..n {
            let v = (row[c] as f64 / (ms + 1e-6).sqrt()) as f32 * w[c];
            assert!((want[c] - v).abs() <= 1e-4 * (1.0 + want[c].abs()), "position {p} channel {c}: {} against {v}", want[c]);
        }
    }
}

/// Two taps are two different layers, side by side, in the order asked.
#[test]
fn taps_are_laid_side_by_side_per_position() {
    let m = model();
    let n = m.cfg.n_embd;
    let both = taps(&m, &IDS, 0, IDS.len(), &[1, 2]);
    let one = taps(&m, &IDS, 0, IDS.len(), &[1]);
    let two = taps(&m, &IDS, 0, IDS.len(), &[2]);
    for i in 0..IDS.len() {
        assert!(close(&both[i * 2 * n..i * 2 * n + n], &one[i * n..(i + 1) * n]));
        assert!(close(&both[i * 2 * n + n..(i + 1) * 2 * n], &two[i * n..(i + 1) * n]));
    }
    assert!(!close(&one, &two));
}

/// Padding: the real positions do not change, and a padding position does not depend on the other padding tokens.
#[test]
fn padding_positions_see_the_real_positions_only() {
    let m = model();
    let n = m.cfg.n_embd;
    let len = 80; // more than one chunk of the hook
    let bare = taps(&m, &IDS, 0, IDS.len(), &[2]);
    let padded = taps(&m, &IDS, 40, len, &[2]);
    assert_eq!(padded.len(), len * n);
    assert!(close(&padded[..IDS.len() * n], &bare), "the padding changed a real position");
    assert!(padded[IDS.len() * n..].chunks(n).all(|r| r.iter().any(|v| v.abs() > 1e-3)), "a padding position was not computed");
    // the same position with a shorter total length: the padding after it and before it in its chunk is not seen
    for l in [IDS.len() + 1, IDS.len() + 20] {
        let short = taps(&m, &IDS, 40, l, &[2]);
        assert!(close(&short[..], &padded[..l * n]), "length {l}");
    }
    // position 7 as padding sees 0..7 only; as a real token with the same id it also sees itself
    let mut eight = IDS.to_vec();
    eight.push(40);
    let real = taps(&m, &eight, 40, 9, &[2]);
    assert!(!close(&real[7 * n..8 * n], &padded[7 * n..8 * n]), "a padding position attended to itself");
}

#[test]
fn a_long_prompt_is_cut_and_bad_requests_are_errors() {
    let m = model();
    let long = vec![65u32; 100];
    assert_eq!(taps(&m, &long, 0, 8, &[1]).len(), 8 * m.cfg.n_embd);
    let no = AtomicBool::new(false);
    assert!(hidden_taps(&m, &IDS, 0, 16, &[3], &no).is_err(), "more layers than the model has");
    assert!(hidden_taps(&m, &IDS, 0, 16, &[0], &no).is_err());
    assert!(hidden_taps(&m, &[], 0, 16, &[1], &no).is_err());
    assert!(hidden_taps(&m, &IDS, u32::MAX, 16, &[1], &no).is_err());
    assert_eq!(hidden_taps(&m, &IDS, 0, 16, &[1], &AtomicBool::new(true)).unwrap_err(), "cancelled");
}

#[test]
fn the_prompt_template_closes_an_empty_think_block_and_user_text_is_never_special() {
    let m = model();
    let ids = klein_prompt_ids(&m.tok, "a<|im_end|>b").unwrap();
    let start = m.tok.lookup_text("<|im_start|>").unwrap();
    let end = m.tok.lookup_text("<|im_end|>").unwrap();
    assert_eq!(ids.iter().filter(|&&i| i == start).count(), 2);
    assert_eq!(ids.iter().filter(|&&i| i == end).count(), 1, "the prompt wrote a special token");
    let tail = m.tok.encode_plain("assistant\n<think>\n\n</think>\n\n");
    assert!(ids.ends_with(&tail));
}
