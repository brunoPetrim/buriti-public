//! Tests of what a43 added for the Supertonic 3 graphs: Erf, PRelu, Split, Tile and BatchNormalization. Every operator runs through the whole
//! path (the testkit writes a model, the parser reads it, the executor runs it), and the numbers are worked out by hand or from published values.
//!
//! Planted defects of the family A43_TTS (`BURITI_PLANT_A43_TTS=<n>`, read once per process); each one breaks at least the tests named:
//!  1 Erf is a rough curve (1 - exp(-1.27 x^2)): a43_ops_erf_matches_published_values
//!  2 PRelu does not apply the slope: a43_ops_prelu_scales_the_negative_side
//!  3 every part of Split after the first repeats the data of the start: a43_ops_split_equal_uneven_and_explicit
//!  4 Tile clamps the position instead of repeating: a43_ops_tile_repeats_each_axis
//!  5 BatchNormalization forgets the square root of the variance: a43_ops_batch_norm_inference_by_hand
//!  6 Pad in constant mode ignores constant_value: a43_ops_pad_constant_fills_and_crops

use super::testkit::*;
use super::types::Tensor;

fn fo(shape: &[usize], v: &[f32]) -> Option<Tensor> {
    Some(f32t(shape, v))
}

fn io(shape: &[usize], v: &[i64]) -> Option<Tensor> {
    Some(i64t(shape, v))
}

fn fv(t: &Tensor) -> Vec<f32> {
    t.f32s().unwrap().to_vec()
}

fn close(a: &[f32], b: &[f32], tol: f32) {
    assert_eq!(a.len(), b.len(), "lengths {a:?} {b:?}");
    for (i, (x, y)) in a.iter().zip(b.iter()).enumerate() {
        assert!((x - y).abs() <= tol * y.abs().max(1.0), "element {i}: {x} against {y}");
    }
}

// ------------------------------------------------------------------------------------------------ Erf

#[test]
fn a43_ops_erf_matches_published_values() {
    // values of erf from the standard tables (Abramowitz and Stegun, table 7.1; the longer digits from a 30-digit computation)
    let xs = [0.0f32, 0.1, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 9.0];
    let want = [0.0f32, 0.112_462_92, 0.520_499_9, 0.842_700_8, 0.966_105_15, 0.995_322_3, 0.999_977_9, 1.0, 1.0, 1.0];
    let t = run1("Erf", 13, &[], &[fo(&[10], &xs)]).unwrap();
    close(&fv(&t), &want, 2e-7);
    // odd function
    let neg: Vec<f32> = xs.iter().map(|v| -v).collect();
    let tn = run1("Erf", 13, &[], &[fo(&[10], &neg)]).unwrap();
    let wn: Vec<f32> = want.iter().map(|v| -v).collect();
    close(&fv(&tn), &wn, 2e-7);
    // the shape is kept, a NaN stays a NaN, an infinity is +-1
    let s = run1("Erf", 13, &[], &[fo(&[2, 2], &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 0.25])]).unwrap();
    assert_eq!(s.shape, vec![2, 2]);
    let v = fv(&s);
    assert!(v[0].is_nan() && v[1] == 1.0 && v[2] == -1.0 && (v[3] - 0.276_326_4).abs() < 1e-6, "{v:?}");
    // an integer tensor is refused
    assert!(run1("Erf", 13, &[], &[io(&[1], &[1])]).is_err());
}

#[test]
fn a43_ops_erf64_is_smooth_and_monotonic() {
    // no jump where the series is cut (|x| = 6) and strictly increasing in the range where the result is not yet 1
    let mut last = -1.0f64;
    let mut x = -5.9f64;
    while x < 5.9 {
        let y = super::ops_tts::erf64(x);
        if x > -3.0 && x < 3.0 {
            assert!(y > last, "not increasing at {x}");
        }
        assert!((-1.0..=1.0).contains(&y));
        last = y;
        x += 0.037;
    }
    assert!((super::ops_tts::erf64(5.99) - super::ops_tts::erf64(6.01)).abs() < 1e-15);
}

// ------------------------------------------------------------------------------------------------ PRelu

#[test]
fn a43_ops_prelu_scales_the_negative_side() {
    let t = run1("PRelu", 16, &[], &[fo(&[5], &[-2.0, -1.0, 0.0, 1.0, 2.0]), fo(&[1], &[0.25])]).unwrap();
    assert_eq!(fv(&t), vec![-0.5, -0.25, 0.0, 1.0, 2.0]);
    // the slope is broadcast along the last axis
    let t2 = run1("PRelu", 16, &[], &[fo(&[2, 3], &[-1.0, 2.0, -3.0, 4.0, -5.0, 6.0]), fo(&[3], &[0.1, 0.2, 0.3])]).unwrap();
    assert_eq!(t2.shape, vec![2, 3]);
    close(&fv(&t2), &[-0.1, 2.0, -0.9, 4.0, -1.0, 6.0], 1e-6);
    // a slope that cannot be broadcast to the data, or one that would make the result larger than the data, is refused
    assert!(run1("PRelu", 16, &[], &[fo(&[2, 3], &[0.0; 6]), fo(&[2], &[0.1, 0.2])]).is_err());
    assert!(run1("PRelu", 16, &[], &[fo(&[3], &[0.0; 3]), fo(&[2, 3], &[0.1; 6])]).is_err());
    assert!(run1("PRelu", 16, &[], &[io(&[1], &[1]), fo(&[1], &[0.1])]).is_err());
}

// ------------------------------------------------------------------------------------------------ Split

#[test]
fn a43_ops_split_equal_uneven_and_explicit() {
    let x = fo(&[2, 4], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]);
    // equal parts along the last axis (the layout of the Supertonic graphs: two halves of the channels)
    let p = run_op("Split", 18, &[A::I("axis", -1), A::I("num_outputs", 2)], &[x.clone()], 2).unwrap();
    assert_eq!(p[0].shape, vec![2, 2]);
    assert_eq!(fv(&p[0]), vec![1.0, 2.0, 5.0, 6.0]);
    assert_eq!(fv(&p[1]), vec![3.0, 4.0, 7.0, 8.0]);
    // three parts, the last one the short one (opset 18)
    let u = run_op("Split", 18, &[A::I("axis", 1), A::I("num_outputs", 3)], &[x.clone()], 3).unwrap();
    assert_eq!(u.iter().map(|t| t.shape[1]).collect::<Vec<_>>(), vec![2, 2, 0]);
    let u5 = run_op("Split", 18, &[A::I("axis", 0)], &[fo(&[5], &[1.0, 2.0, 3.0, 4.0, 5.0])], 3);
    assert!(u5.is_ok(), "{u5:?}");
    assert_eq!(u5.unwrap().iter().map(|t| t.shape[0]).collect::<Vec<_>>(), vec![2, 2, 1]);
    // explicit sizes in the second input (opset 13)
    let e = run_op("Split", 13, &[A::I("axis", 1)], &[x.clone(), io(&[3], &[1, 2, 1])], 3).unwrap();
    assert_eq!(fv(&e[0]), vec![1.0, 5.0]);
    assert_eq!(fv(&e[1]), vec![2.0, 3.0, 6.0, 7.0]);
    assert_eq!(fv(&e[2]), vec![4.0, 8.0]);
    // along the first axis, with integer data
    let a = run_op("Split", 18, &[A::I("axis", 0), A::I("num_outputs", 2)], &[io(&[4, 1], &[10, 20, 30, 40])], 2).unwrap();
    assert_eq!(a[1].i64s().unwrap().to_vec(), vec![30, 40]);
    // the sizes must add up, the number of sizes and of outputs must agree, the axis must exist
    assert!(run_op("Split", 13, &[A::I("axis", 1)], &[x.clone(), io(&[2], &[1, 2])], 2).is_err());
    assert!(run_op("Split", 13, &[A::I("axis", 1)], &[x.clone(), io(&[2], &[2, 2])], 3).is_err());
    assert!(run_op("Split", 13, &[A::I("axis", 1)], &[x.clone(), io(&[2], &[-1, 5])], 2).is_err());
    assert!(run_op("Split", 18, &[A::I("axis", 5), A::I("num_outputs", 2)], &[x.clone()], 2).is_err());
    assert!(run_op("Split", 18, &[A::I("axis", 1), A::I("num_outputs", 3)], &[x], 2).is_err());
}

// ------------------------------------------------------------------------------------------------ Tile

#[test]
fn a43_ops_tile_repeats_each_axis() {
    let x = fo(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let a = run1("Tile", 13, &[], &[x.clone(), io(&[2], &[1, 2])]).unwrap();
    assert_eq!(a.shape, vec![2, 4]);
    assert_eq!(fv(&a), vec![1.0, 2.0, 1.0, 2.0, 3.0, 4.0, 3.0, 4.0]);
    let b = run1("Tile", 13, &[], &[x.clone(), io(&[2], &[2, 1])]).unwrap();
    assert_eq!(b.shape, vec![4, 2]);
    assert_eq!(fv(&b), vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]);
    let c = run1("Tile", 13, &[], &[x.clone(), io(&[2], &[2, 3])]).unwrap();
    assert_eq!(c.shape, vec![4, 6]);
    assert_eq!(&fv(&c)[0..6], &[1.0, 2.0, 1.0, 2.0, 1.0, 2.0]);
    assert_eq!(&fv(&c)[18..24], &[3.0, 4.0, 3.0, 4.0, 3.0, 4.0]);
    // one dimension, integer data
    let d = run1("Tile", 13, &[], &[io(&[3], &[7, 8, 9]), io(&[1], &[2])]).unwrap();
    assert_eq!(d.i64s().unwrap().to_vec(), vec![7, 8, 9, 7, 8, 9]);
    // three dimensions, the middle one repeated
    let e = run1("Tile", 13, &[], &[fo(&[1, 2, 1], &[5.0, 6.0]), io(&[3], &[1, 2, 2])]).unwrap();
    assert_eq!(e.shape, vec![1, 4, 2]);
    assert_eq!(fv(&e), vec![5.0, 5.0, 6.0, 6.0, 5.0, 5.0, 6.0, 6.0]);
    // a repeat of 0 makes an empty tensor; a wrong number of repeats or a negative one is refused
    assert_eq!(run1("Tile", 13, &[], &[x.clone(), io(&[2], &[0, 1])]).unwrap().numel(), 0);
    assert!(run1("Tile", 13, &[], &[x.clone(), io(&[1], &[2])]).is_err());
    assert!(run1("Tile", 13, &[], &[x, io(&[2], &[-1, 1])]).is_err());
}

// ------------------------------------------------------------------------------------------------ BatchNormalization

#[test]
fn a43_ops_batch_norm_inference_by_hand() {
    // channel 0: (x - 2) / sqrt(4) * 2 + 1 = x - 1; channel 1: (x - 5) / sqrt(1) * 0.5 - 1
    let x = fo(&[1, 2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let ins = [x.clone(), fo(&[2], &[2.0, 0.5]), fo(&[2], &[1.0, -1.0]), fo(&[2], &[2.0, 5.0]), fo(&[2], &[4.0, 1.0])];
    let t = run1("BatchNormalization", 15, &[A::F("epsilon", 0.0)], &ins).unwrap();
    assert_eq!(t.shape, vec![1, 2, 3]);
    close(&fv(&t), &[0.0, 1.0, 2.0, -1.5, -1.0, -0.5], 1e-6);
    // the default epsilon is 1e-5
    let t2 = run1("BatchNormalization", 15, &[], &ins).unwrap();
    close(&fv(&t2), &[0.0, 1.0, 2.0, -1.5, -1.0, -0.5], 1e-4);
    // two batch items: the channel is the SECOND axis
    let x2 = fo(&[2, 2, 1], &[1.0, 10.0, 3.0, 20.0]);
    let ins2 = [x2, fo(&[2], &[1.0, 1.0]), fo(&[2], &[0.0, 0.0]), fo(&[2], &[1.0, 10.0]), fo(&[2], &[1.0, 1.0])];
    let t3 = run1("BatchNormalization", 15, &[A::F("epsilon", 0.0)], &ins2).unwrap();
    close(&fv(&t3), &[0.0, 0.0, 2.0, 10.0], 1e-6);
    // the training mode, a second output and a wrong number of channels are refused
    assert!(run1("BatchNormalization", 15, &[A::I("training_mode", 1)], &ins).is_err());
    assert!(run_op("BatchNormalization", 15, &[], &ins, 2).is_err());
    let bad = [x, fo(&[3], &[1.0; 3]), fo(&[2], &[0.0; 2]), fo(&[2], &[0.0; 2]), fo(&[2], &[1.0; 2])];
    assert!(run1("BatchNormalization", 15, &[], &bad).is_err());
}

// ------------------------------------------------------------------------------------------------ Pad, constant mode

#[test]
fn a43_ops_pad_constant_fills_and_crops() {
    let x = fo(&[1, 1, 3], &[1.0, 2.0, 3.0]);
    // zeros by default (the optional constant_value left empty, as the Supertonic graphs write it)
    let a = run1("Pad", 18, &[A::S("mode", "constant")], &[x.clone(), io(&[6], &[0, 0, 1, 0, 0, 2]), None]).unwrap();
    assert_eq!(a.shape, vec![1, 1, 6]);
    assert_eq!(fv(&a), vec![0.0, 1.0, 2.0, 3.0, 0.0, 0.0]);
    // the mode is constant when the attribute is absent
    let b = run1("Pad", 18, &[], &[x.clone(), io(&[6], &[0, 0, 1, 0, 0, 0])]).unwrap();
    assert_eq!(fv(&b), vec![0.0, 1.0, 2.0, 3.0]);
    // another value
    let c = run1("Pad", 18, &[], &[x.clone(), io(&[6], &[0, 0, 1, 0, 0, 2]), fo(&[], &[9.0])]).unwrap();
    assert_eq!(fv(&c), vec![9.0, 1.0, 2.0, 3.0, 9.0, 9.0]);
    // a negative pad crops
    let d = run1("Pad", 18, &[], &[x.clone(), io(&[6], &[0, 0, -1, 0, 0, 1])]).unwrap();
    assert_eq!(fv(&d), vec![2.0, 3.0, 0.0]);
    // two axes, the corners are filled too
    let e = run1("Pad", 18, &[], &[fo(&[2, 2], &[1.0, 2.0, 3.0, 4.0]), io(&[4], &[1, 1, 0, 0])]).unwrap();
    assert_eq!(e.shape, vec![3, 3]);
    // pads = [begin_0, begin_1, end_0, end_1] = [1, 1, 0, 0]: one row and one column are added at the START of each axis
    assert_eq!(fv(&e), vec![0.0, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 3.0, 4.0]);
    // and at the END: [0, 0, 1, 1]
    let e2 = run1("Pad", 18, &[], &[fo(&[2, 2], &[1.0, 2.0, 3.0, 4.0]), io(&[4], &[0, 0, 1, 1])]).unwrap();
    assert_eq!(fv(&e2), vec![1.0, 2.0, 0.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0]);
    // integer data and a zero-size result
    let f = run1("Pad", 18, &[], &[io(&[2], &[5, 6]), io(&[2], &[2, 1])]).unwrap();
    assert_eq!(f.i64s().unwrap().to_vec(), vec![0, 0, 5, 6, 0]);
    let g = run1("Pad", 18, &[], &[x.clone(), io(&[6], &[0, 0, -3, 0, 0, 0])]).unwrap();
    assert_eq!(g.shape, vec![1, 1, 0]);
    // the pads must be 2 x rank, and a crop cannot take more than the axis
    assert!(run1("Pad", 18, &[], &[x.clone(), io(&[3], &[0, 0, 1])]).is_err());
    assert!(run1("Pad", 18, &[], &[x, io(&[6], &[0, 0, -4, 0, 0, 0])]).is_err());
}
