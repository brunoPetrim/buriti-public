//! Tests of `ops_vits.rs` (a74): each operator against its definition computed another way (in f64 where numbers are computed, by direct
//! indexing where data is moved), the examples of the ONNX operator pages, the empty case the VITS graphs hit on every run, and the refusals.
//! Planted defects 1 to 7 of `BURITI_PLANT_A74_VOICES`: 1 Ceil rounds down, 2 GatherND reads a tuple backwards, 3 GatherND does not wrap a
//! negative index, 4 GatherElements ignores the axis, 5 GatherElements does not wrap, 6 ReduceL2 without the root, 7 ReduceL2 keeps the
//! reduced dimensions.

use super::testkit::{boolt, f32t, i64t, run1, A};
use super::types::Tensor;

fn noise(n: usize, seed: u32) -> Vec<f32> {
    // a small generator of its own: values in about [-3, 3] with fractions
    let mut s = seed.wrapping_mul(2654435761).wrapping_add(12345);
    (0..n)
        .map(|_| {
            s = s.wrapping_mul(1664525).wrapping_add(1013904223);
            ((s >> 8) as f32 / 16_777_216.0 - 0.5) * 6.0
        })
        .collect()
}

/// Catches plant 1.
#[test]
fn a74_voices_ceil_is_the_smallest_whole_number_not_below() {
    let v = [-1.5f32, -1.0, -0.2, 0.0, 0.2, 1.0, 1.0001, 2.5, 7.999];
    let y = run1("Ceil", 13, &[], &[Some(f32t(&[3, 3], &v))]).unwrap();
    assert_eq!(y.shape, vec![3, 3]);
    let want = [-1.0f32, -1.0, 0.0, 0.0, 1.0, 1.0, 2.0, 3.0, 8.0];
    for (g, w) in y.f32s().unwrap().iter().zip(want) {
        assert_eq!(*g, w);
    }
    // against f64 on other values
    let x = noise(200, 7);
    let y = run1("Ceil", 13, &[], &[Some(f32t(&[200], &x))]).unwrap();
    for (g, a) in y.f32s().unwrap().iter().zip(&x) {
        assert_eq!(f64::from(*g), f64::from(*a).ceil());
    }
    assert!(run1("Ceil", 13, &[], &[Some(i64t(&[1], &[1]))]).unwrap_err().contains("float32"));
}

/// Catches plants 2 and 3.
#[test]
fn a74_voices_gather_nd_examples_of_the_operator_page() {
    // example 1: data [[0,1],[2,3]], indices [[0,0],[1,1]] -> [0,3]
    let data = i64t(&[2, 2], &[0, 1, 2, 3]);
    let y = run1("GatherND", 13, &[], &[Some(data.clone()), Some(i64t(&[2, 2], &[0, 0, 1, 1]))]).unwrap();
    assert_eq!(y, i64t(&[2], &[0, 3]));
    // example 2: indices [[1],[0]] -> [[2,3],[0,1]]
    let y = run1("GatherND", 13, &[], &[Some(data.clone()), Some(i64t(&[2, 1], &[1, 0]))]).unwrap();
    assert_eq!(y, i64t(&[2, 2], &[2, 3, 0, 1]));
    // example 3: data [[[0,1],[2,3]],[[4,5],[6,7]]], indices [[0,1],[1,0]] -> [[2,3],[4,5]]
    let d3 = i64t(&[2, 2, 2], &[0, 1, 2, 3, 4, 5, 6, 7]);
    let y = run1("GatherND", 13, &[], &[Some(d3.clone()), Some(i64t(&[2, 2], &[0, 1, 1, 0]))]).unwrap();
    assert_eq!(y, i64t(&[2, 2], &[2, 3, 4, 5]));
    // example 4: indices [[[0,1]],[[1,0]]] -> [[[2,3]],[[4,5]]]
    let y = run1("GatherND", 13, &[], &[Some(d3.clone()), Some(i64t(&[2, 1, 2], &[0, 1, 1, 0]))]).unwrap();
    assert_eq!(y, i64t(&[2, 1, 2], &[2, 3, 4, 5]));
    // a tuple that is not its own mirror, full depth: [1, 0, 1] is 5, [0, 1, 1] is 3
    let y = run1("GatherND", 13, &[], &[Some(d3.clone()), Some(i64t(&[2, 3], &[1, 0, 1, 0, 1, 1]))]).unwrap();
    assert_eq!(y, i64t(&[2], &[5, 3]));
    // a negative index counts from the end: [-1, -2, -1] is [1, 0, 1]
    let y = run1("GatherND", 13, &[], &[Some(d3), Some(i64t(&[1, 3], &[-1, -2, -1]))]).unwrap();
    assert_eq!(y, i64t(&[1], &[5]));
}

/// The shape the spline of the duration predictor uses: a mask, `NonZero`, the transposed list of positions, `GatherND`. Catches plant 2.
#[test]
fn a74_voices_gather_nd_picks_what_a_mask_marks() {
    let (b, c, t) = (2usize, 1usize, 7usize);
    let x: Vec<f32> = vec![0.5, -5.5, 0.25, 6.0, -0.75, 0.0, 5.25, -6.5, 1.0, 2.0, 7.0, -3.0, 4.5, -5.125];
    assert_eq!(x.len(), b * c * t);
    let mask: Vec<bool> = x.iter().map(|v| v.abs() > 5.0).collect();
    let nz = run1("NonZero", 13, &[], &[Some(boolt(&[b, c, t], &mask))]).unwrap();
    let count = nz.shape[1];
    let pos = run1("Transpose", 13, &[A::Is("perm", vec![1, 0])], &[Some(nz)]).unwrap();
    assert_eq!(pos.shape, vec![count, 3]);
    let y = run1("GatherND", 13, &[], &[Some(f32t(&[b, c, t], &x)), Some(pos)]).unwrap();
    let want: Vec<f32> = x.iter().zip(&mask).filter(|(_, m)| **m).map(|(v, _)| *v).collect();
    assert!(want.len() > 2 && want.len() < x.len(), "the test needs a mask that picks some and leaves some");
    assert_eq!(y, f32t(&[want.len()], &want));
}

/// No value outside the interval: the list of positions is `[0, 3]` and the result is an empty tensor, as on every ordinary run.
#[test]
fn a74_voices_gather_nd_of_no_tuple_is_empty_and_flows_on() {
    let x = noise(6, 5);
    let nz = run1("NonZero", 13, &[], &[Some(boolt(&[1, 1, 6], &[false; 6]))]).unwrap();
    assert_eq!(nz.shape, vec![3, 0]);
    let pos = run1("Transpose", 13, &[A::Is("perm", vec![1, 0])], &[Some(nz)]).unwrap();
    assert_eq!(pos.shape, vec![0, 3]);
    let y = run1("GatherND", 13, &[], &[Some(f32t(&[1, 1, 6], &x)), Some(pos.clone())]).unwrap();
    assert_eq!(y.shape, vec![0]);
    // the graph then reshapes it to [-1], cuts it to its own length and scatters it back: nothing changes
    let flat = run1("Reshape", 13, &[], &[Some(y), Some(i64t(&[1], &[-1]))]).unwrap();
    assert_eq!(flat.shape, vec![0]);
    let cut = run1("Slice", 13, &[], &[Some(flat), Some(i64t(&[1], &[0])), Some(i64t(&[1], &[0])), Some(i64t(&[1], &[0]))]).unwrap();
    assert_eq!(cut.shape, vec![0]);
    let base = f32t(&[1, 1, 6], &x);
    let back = run1("ScatterND", 13, &[], &[Some(base.clone()), Some(pos), Some(cut)]).unwrap();
    assert_eq!(back, base);
    // an inner slice of an empty selection keeps its inner shape
    let y = run1("GatherND", 13, &[], &[Some(f32t(&[1, 2, 3], &x)), Some(Tensor::of_i64(vec![0, 2], vec![]))]).unwrap();
    assert_eq!(y.shape, vec![0, 3]);
}

#[test]
fn a74_voices_gather_nd_refuses_what_it_does_not_implement() {
    let d = || Some(f32t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]));
    let e = |attrs: &[A], idx: Tensor| run1("GatherND", 13, attrs, &[d(), Some(idx)]).unwrap_err();
    assert!(e(&[A::I("batch_dims", 1)], i64t(&[2, 1], &[0, 1])).contains("batch_dims"));
    assert!(e(&[], i64t(&[1, 3], &[0, 0, 0])).contains("last dimension"));
    assert!(e(&[], i64t(&[1, 2], &[0, 2])).contains("outside an axis"));
    assert!(e(&[], i64t(&[1, 2], &[-3, 0])).contains("outside an axis"));
}

/// Catches plants 4 and 5.
#[test]
fn a74_voices_gather_elements_examples_and_direct_indexing() {
    // example 1 of the operator page: axis 1, data [[1,2],[3,4]], indices [[0,0],[1,0]] -> [[1,1],[4,3]]
    let y = run1("GatherElements", 13, &[A::I("axis", 1)], &[Some(i64t(&[2, 2], &[1, 2, 3, 4])), Some(i64t(&[2, 2], &[0, 0, 1, 0]))]).unwrap();
    assert_eq!(y, i64t(&[2, 2], &[1, 1, 4, 3]));
    // example 2: axis 0, data 3x3, indices [[1,2,0],[2,0,0]] -> [[4,8,3],[7,2,3]]
    let y = run1("GatherElements", 13, &[A::I("axis", 0)], &[Some(i64t(&[3, 3], &[1, 2, 3, 4, 5, 6, 7, 8, 9])), Some(i64t(&[2, 3], &[1, 2, 0, 2, 0, 0]))]).unwrap();
    assert_eq!(y, i64t(&[2, 3], &[4, 8, 3, 7, 2, 3]));
    // the shape of the spline: data [n, bins], one bin index per row, axis -1; the last row uses a negative index
    let (n, bins) = (5usize, 4usize);
    let x = noise(n * bins, 11);
    let idx: Vec<i64> = vec![3, 0, 2, 1, -1];
    let y = run1("GatherElements", 13, &[A::I("axis", -1)], &[Some(f32t(&[n, bins], &x)), Some(i64t(&[n, 1], &idx))]).unwrap();
    assert_eq!(y.shape, vec![n, 1]);
    for (row, (&g, &i)) in y.f32s().unwrap().iter().zip(&idx).enumerate() {
        let col = if i < 0 { (i + bins as i64) as usize } else { i as usize };
        assert_eq!(g, x[row * bins + col], "row {row}");
    }
    // three dimensions, the middle axis
    let x = noise(2 * 3 * 2, 13);
    let idx: Vec<i64> = vec![2, 0, 1, 1, 0, 2, 2, 2];
    let y = run1("GatherElements", 13, &[A::I("axis", 1)], &[Some(f32t(&[2, 3, 2], &x)), Some(i64t(&[2, 2, 2], &idx))]).unwrap();
    for a in 0..2 {
        for b in 0..2 {
            for c in 0..2 {
                let i = idx[(a * 2 + b) * 2 + c] as usize;
                assert_eq!(y.f32s().unwrap()[(a * 2 + b) * 2 + c], x[(a * 3 + i) * 2 + c]);
            }
        }
    }
    // no row at all
    let y = run1("GatherElements", 13, &[A::I("axis", -1)], &[Some(Tensor::of_f32(vec![0, 4], vec![])), Some(Tensor::of_i64(vec![0, 1], vec![]))]).unwrap();
    assert_eq!(y.shape, vec![0, 1]);
}

#[test]
fn a74_voices_gather_elements_refuses_bad_input() {
    let d = || Some(f32t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]));
    assert!(run1("GatherElements", 13, &[A::I("axis", 1)], &[d(), Some(i64t(&[2], &[0, 1]))]).unwrap_err().contains("rank"));
    assert!(run1("GatherElements", 13, &[A::I("axis", 2)], &[d(), Some(i64t(&[2, 1], &[0, 1]))]).unwrap_err().contains("axis"));
    assert!(run1("GatherElements", 13, &[A::I("axis", 1)], &[d(), Some(i64t(&[2, 1], &[0, 2]))]).unwrap_err().contains("outside an axis"));
    assert!(run1("GatherElements", 13, &[A::I("axis", 1)], &[d(), Some(i64t(&[3, 1], &[0, 1, 0]))]).unwrap_err().contains("larger than the data"));
}

/// Catches plants 6 and 7.
#[test]
fn a74_voices_reduce_l2_matches_f64() {
    // the shape of a weight-normalised convolution: [out, in, kernel], the norm over (1, 2) kept as [out, 1, 1]
    let (o, i, k) = (3usize, 4usize, 5usize);
    let x = noise(o * i * k, 17);
    let y = run1("ReduceL2", 13, &[A::Is("axes", vec![1, 2]), A::I("keepdims", 1)], &[Some(f32t(&[o, i, k], &x))]).unwrap();
    assert_eq!(y.shape, vec![o, 1, 1]);
    for (c, g) in y.f32s().unwrap().iter().enumerate() {
        let want = x[c * i * k..(c + 1) * i * k].iter().map(|&v| f64::from(v) * f64::from(v)).sum::<f64>().sqrt();
        assert!((f64::from(*g) - want).abs() <= 1e-6 * want.max(1.0), "channel {c}: {g} instead of {want}");
    }
    // without keepdims the reduced dimensions go; a negative axis; values by hand: sqrt(3^2 + 4^2) = 5
    let y = run1("ReduceL2", 13, &[A::Is("axes", vec![-1]), A::I("keepdims", 0)], &[Some(f32t(&[2, 2], &[3.0, 4.0, 6.0, 8.0]))]).unwrap();
    assert_eq!(y, f32t(&[2], &[5.0, 10.0]));
    // no axes: everything, kept as [1, 1] by default
    let y = run1("ReduceL2", 13, &[], &[Some(f32t(&[2, 2], &[1.0, 2.0, 2.0, 4.0]))]).unwrap();
    assert_eq!(y, f32t(&[1, 1], &[5.0]));
    // opset 18: the axes are an input
    let y = run1("ReduceL2", 18, &[A::I("keepdims", 0)], &[Some(f32t(&[2, 2], &[3.0, 4.0, 6.0, 8.0])), Some(i64t(&[1], &[0]))]).unwrap();
    let want = [(9.0f64 + 36.0).sqrt() as f32, (16.0f64 + 64.0).sqrt() as f32];
    assert_eq!(y, f32t(&[2], &want));
    assert!(run1("ReduceL2", 13, &[A::Is("axes", vec![2])], &[Some(f32t(&[2, 2], &[0.0; 4]))]).unwrap_err().contains("axis"));
    assert!(run1("ReduceL2", 13, &[], &[Some(i64t(&[1], &[1]))]).unwrap_err().contains("float32"));
}

#[test]
fn a74_voices_the_interpreter_lists_the_four_operators() {
    for op in super::ops_vits::OPS {
        assert!(super::exec::supported("", op), "{op}");
    }
}
