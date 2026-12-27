//! A68: speculative decoding on Liquid LFM2, LFM2-MoE and LFM3 (convolution state, sliding window, sliding KV buffer). Synthetic models only.

use super::*;
use crate::native::spec_state_tests::{identical, prompts};

#[test]
fn a68_lfm_speculation_is_identical() {
    let _g = super::super::super::super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    let mut paths = Vec::new();
    {
        let (m, _, p) = load_w(SMALL, 7, 0, 256, "a68-lfm2");
        assert!(m.spec_supported() && !m.cut_supported());
        identical(&m, "LFM2", 96, &prompts(), 40);
        paths.push(p);
        let (m, _, p) = load_w(OTHER, 9, 0, 256, "a68-lfm2b");
        identical(&m, "LFM2, four taps", 96, &prompts(), 40);
        paths.push(p);
        let (m, _, p) = load_model3(S3, 11, "a68-lfm3");
        identical(&m, "LFM3", 96, &prompts(), 40);
        paths.push(p);
    }
    for p in paths {
        let _ = std::fs::remove_file(&p);
    }
}

/// With the sliding buffer a verifying batch must fit in one piece: a longer one drops rows that a rejected draft needs again.
#[test]
fn a68_lfm_sliding_buffer_speculation_is_identical() {
    let _g = super::super::super::super::tests::LOCK.lock().unwrap_or_else(|e| e.into_inner());
    for chunk in [3usize, 5] {
        let (m, p) = load_ring3(S3, 11, chunk, "a68-ring");
        let s = m.new_session(96);
        assert_eq!(m.spec_batch_cap(&s), chunk, "the batch may not be longer than a piece");
        identical(&m, &format!("LFM3, buffer of {chunk} rows"), 96, &prompts(), 40);
        drop(m);
        let _ = std::fs::remove_file(&p);
    }
}
