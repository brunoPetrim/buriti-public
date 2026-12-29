//! Tests of `ops_stft.rs` (a71): the definition of the operator page computed in f64 another way (a rotating phasor, one bin at a time), values
//! worked out by hand, and the refusals. Planted defects 1 (sign of the sine), 2 (window left out), 3 (hop) and 4 (layout of NonZero) of
//! `BURITI_PLANT_A71_STFT`.

use super::testkit::{boolt, f32t, i64t, run1, A};
use super::types::{Tensor, TensorData};

fn scalar(v: i64) -> Tensor {
    Tensor::new(vec![], TensorData::I64(vec![v])).unwrap()
}

/// `sum(w x e^(-2 pi i k t / n))` for one bin: the phasor is turned by multiplication, no table.
fn bin(frame: &[f32], w: &[f64], k: usize) -> (f64, f64) {
    let a = -2.0 * std::f64::consts::PI * k as f64 / frame.len() as f64;
    let (dc, ds) = (a.cos(), a.sin());
    let (mut c, mut s) = (1.0f64, 0.0f64);
    let (mut re, mut im) = (0.0, 0.0);
    for (&x, &w) in frame.iter().zip(w) {
        re += f64::from(x) * w * c;
        im += f64::from(x) * w * s;
        (c, s) = (c * dc - s * ds, c * ds + s * dc);
    }
    (re, im)
}

#[test]
fn a71_stft_matches_the_definition_in_f64() {
    // the shape Kokoro uses: frames of 20 samples, a step of 5, a periodic Hann window; two signals in the batch
    let (n, step, len) = (20usize, 5usize, 63usize);
    let hann: Vec<f64> = (0..n).map(|t| 0.5 - 0.5 * (2.0 * std::f64::consts::PI * t as f64 / n as f64).cos()).collect();
    let sig: Vec<f32> = (0..2 * len).map(|i| ((i * i % 37) as f32 - 18.0) / 20.0 + (i as f32 * 0.7).sin()).collect();
    let win: Vec<f32> = hann.iter().map(|&v| v as f32).collect();
    let y = run1("STFT", 17, &[A::I("onesided", 1)], &[Some(f32t(&[2, len], &sig)), Some(scalar(step as i64)), Some(f32t(&[n], &win)), Some(scalar(n as i64))]).unwrap();
    // (63 - 20) / 5 + 1 = 9 frames (the last 3 samples belong to no frame), 11 bins
    assert_eq!(y.shape, vec![2, 9, 11, 2]);
    let got = y.f32s().unwrap();
    for b in 0..2 {
        for f in 0..9 {
            let at = b * len + f * step;
            for k in 0..11 {
                let (re, im) = bin(&sig[at..at + n], &hann, k);
                let i = ((b * 9 + f) * 11 + k) * 2;
                assert!((f64::from(got[i]) - re).abs() < 2e-5 && (f64::from(got[i + 1]) - im).abs() < 2e-5, "signal {b} frame {f} bin {k}: {} {} instead of {re} {im}", got[i], got[i + 1]);
            }
        }
    }
    // the third dimension of size 1 (a real signal written with its channel) is the same thing
    let z = run1("STFT", 17, &[], &[Some(f32t(&[2, len, 1], &sig)), Some(scalar(step as i64)), Some(f32t(&[n], &win)), None]).unwrap();
    assert_eq!(z, y, "without frame_length the window gives the length");
}

#[test]
fn a71_stft_by_hand_and_two_sided() {
    // one frame [1, 0, 0, 2], no window: bin 1 = 1 + 2 e^(-i 3 pi / 2) = 1 + 2i, bin 2 = 1 + 2 e^(-i 3 pi) = -1, bin 3 = the conjugate of bin 1
    let x = f32t(&[1, 4], &[1.0, 0.0, 0.0, 2.0]);
    let y = run1("STFT", 17, &[A::I("onesided", 0)], &[Some(x), Some(scalar(1)), None, Some(scalar(4))]).unwrap();
    assert_eq!(y.shape, vec![1, 1, 4, 2]);
    for (g, w) in y.f32s().unwrap().iter().zip([3.0, 0.0, 1.0, 2.0, -1.0, 0.0, 1.0, -2.0]) {
        assert!((g - w).abs() < 1e-6, "{g} instead of {w}");
    }
}

#[test]
fn a71_stft_refuses_what_it_does_not_implement() {
    let sig = || Some(f32t(&[1, 8], &[0.0; 8]));
    let e = |ins: &[Option<Tensor>]| run1("STFT", 17, &[], ins).unwrap_err();
    assert!(e(&[sig(), Some(scalar(0)), None, Some(scalar(4))]).contains("frame_step"));
    assert!(e(&[sig(), Some(scalar(2)), None, None]).contains("window or a frame_length"));
    assert!(e(&[sig(), Some(scalar(2)), Some(f32t(&[3], &[1.0; 3])), Some(scalar(4))]).contains("different lengths"));
    assert!(e(&[sig(), Some(scalar(2)), None, Some(scalar(9))]).contains("shorter than one frame"));
    assert!(e(&[Some(f32t(&[1, 4, 2], &[0.0; 8])), Some(scalar(1)), None, Some(scalar(4))]).contains("real signal"));
}

#[test]
fn a71_stft_non_zero_has_one_row_per_dimension() {
    // the example of the operator page: [[1, 0], [1, 1]] -> [[0, 1, 1], [0, 0, 1]]
    let y = run1("NonZero", 13, &[], &[Some(boolt(&[2, 2], &[true, false, true, true]))]).unwrap();
    assert_eq!(y, i64t(&[2, 3], &[0, 1, 1, 0, 0, 1]));
    let y = run1("NonZero", 13, &[], &[Some(f32t(&[5], &[0.0, -1.0, 0.0, 0.0, 2.0]))]).unwrap();
    assert_eq!(y, i64t(&[1, 2], &[1, 4]));
    assert_eq!(run1("NonZero", 13, &[], &[Some(boolt(&[3], &[false; 3]))]).unwrap().shape, vec![1, 0], "nothing found: an empty list, not an error");
}
