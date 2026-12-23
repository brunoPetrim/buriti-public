//! Tests of the basic operators (fork T1a). Every operator runs through the whole path (the testkit writes a one-node ONNX file, the
//! parser reads it, the executor runs it) and is compared with a naive reference written in a different shape (coordinates and
//! explicit loops). Planted defects 1 to 10 and 13 to 24 (`BURITI_PLANT_A40_ONNX=<n>`) each break at least one test below:
//!  1 broadcast strides (t1)   2 slice negative-step end (t7)   3 slice end not clamped (t7)   4 integer division floors (t2)
//!  5 cast rounds (t3)   6 softmax axis (t5)   7 gather negatives (t6)   8 reshape zero (t8)   9 cumsum exclusive (t9)
//! 10 cumsum reverse (t9)   13 random seed (t24)   14 round half away (t4)   15 unsqueeze negative axis (t19)   16 keepdims (t10)
//! 17 clip without max (t11)   18 where inverted (t12)   19 transpose perm (t13)   20 range count (t14)   21 concat negative axis (t15)
//! 22 gemm transB (t16)   23 matmul batch (t17)   24 shape start (t18). Plants 11, 12 and 25 are in `graph_tests.rs`.

use super::testkit::*;
use super::types::{Tensor, TensorData};

fn fo(shape: &[usize], v: &[f32]) -> Option<Tensor> {
    Some(f32t(shape, v))
}

fn io(shape: &[usize], v: &[i64]) -> Option<Tensor> {
    Some(i64t(shape, v))
}

fn fv(t: &Tensor) -> Vec<f32> {
    t.f32s().unwrap().to_vec()
}

fn iv(t: &Tensor) -> Vec<i64> {
    t.i64s().unwrap().to_vec()
}

fn bv(t: &Tensor) -> Vec<bool> {
    t.bools().unwrap().to_vec()
}

fn seq(n: usize, scale: f32, shift: f32) -> Vec<f32> {
    (0..n).map(|k| k as f32 * scale + shift).collect()
}

/// Naive broadcast of a binary function: coordinates of every output element, then the offset in each input.
fn naive_bcast(ash: &[usize], a: &[f32], bsh: &[usize], b: &[f32], f: impl Fn(f32, f32) -> f32) -> (Vec<usize>, Vec<f32>) {
    let r = ash.len().max(bsh.len());
    let dim = |sh: &[usize], i: usize| -> usize {
        if i + sh.len() >= r {
            sh[i + sh.len() - r]
        } else {
            1
        }
    };
    let oshape: Vec<usize> = (0..r).map(|i| dim(ash, i).max(dim(bsh, i))).collect();
    let n: usize = oshape.iter().product();
    let mut out = Vec::new();
    for flat in 0..n {
        let mut coords = vec![0usize; r];
        let mut rem = flat;
        for i in (0..r).rev() {
            coords[i] = rem % oshape[i];
            rem /= oshape[i];
        }
        let offset = |sh: &[usize]| -> usize {
            let mut off = 0usize;
            for i in 0..sh.len() {
                let oi = i + r - sh.len();
                let c = if sh[i] == 1 { 0 } else { coords[oi] };
                off = off * sh[i] + c;
            }
            off
        };
        out.push(f(a[offset(ash)], b[offset(bsh)]));
    }
    (oshape, out)
}

fn f_add(p: f32, q: f32) -> f32 {
    p + q
}

fn f_sub(p: f32, q: f32) -> f32 {
    p - q
}

fn f_mul(p: f32, q: f32) -> f32 {
    p * q
}

fn f_div(p: f32, q: f32) -> f32 {
    p / q
}

#[test]
fn a40_onnx_binary_ops_match_a_naive_broadcast() {
    let cases: Vec<(Vec<usize>, Vec<usize>)> = vec![
        (vec![2, 3], vec![2, 3]),
        (vec![2, 3], vec![3]),
        (vec![2, 1], vec![1, 3]),
        (vec![], vec![2, 3]),
        (vec![4, 1, 3], vec![2, 1]),
        (vec![1], vec![5]),
        (vec![2, 3, 4], vec![3, 1]),
        (vec![2, 3], vec![]),
    ];
    for (ash, bsh) in &cases {
        let an: usize = ash.iter().product();
        let bn: usize = bsh.iter().product();
        let a = seq(an, 1.0, 1.0);
        let b = seq(bn, 0.5, 2.0);
        let ops: Vec<(&str, fn(f32, f32) -> f32)> = vec![("Add", f_add), ("Sub", f_sub), ("Mul", f_mul), ("Div", f_div)];
        for (op, f) in ops {
            let (oshape, want) = naive_bcast(ash, &a, bsh, &b, f);
            let got = run1(op, 17, &[], &[fo(ash, &a), fo(bsh, &b)]).unwrap();
            assert_eq!(got.shape, oshape, "{op} {ash:?} {bsh:?}");
            assert_eq!(fv(&got), want, "{op} {ash:?} {bsh:?}");
        }
    }
    // shapes that do not broadcast are refused
    assert!(run1("Add", 17, &[], &[fo(&[2, 3], &seq(6, 1.0, 0.0)), fo(&[4], &seq(4, 1.0, 0.0))]).is_err());
    // two types are refused
    assert!(run1("Add", 17, &[], &[fo(&[1], &[1.0]), io(&[1], &[1])]).is_err());
}

#[test]
fn a40_onnx_integer_division_truncates_toward_zero() {
    let got = run1("Div", 17, &[], &[io(&[4], &[7, -7, 7, -7]), io(&[4], &[2, 2, -2, -2])]).unwrap();
    assert_eq!(iv(&got), vec![3, -3, -3, 3]);
    let got32 = run1("Div", 17, &[], &[Some(i32t(&[3], &[7, -7, 9])), Some(i32t(&[1], &[2]))]).unwrap();
    assert_eq!(got32.data, TensorData::I32(vec![3, -3, 4]));
    let err = run1("Div", 17, &[], &[io(&[2], &[1, 2]), io(&[2], &[1, 0])]).unwrap_err();
    assert!(err.contains("division by zero"), "{err}");
    // the other integer operators
    assert_eq!(iv(&run1("Add", 17, &[], &[io(&[2], &[1, 2]), io(&[], &[10])]).unwrap()), vec![11, 12]);
    assert_eq!(iv(&run1("Mul", 17, &[], &[io(&[2], &[3, -2]), io(&[2], &[4, 5])]).unwrap()), vec![12, -10]);
}

#[test]
fn a40_onnx_cast_converts_between_every_type() {
    // float to integer truncates toward zero
    let got = run1("Cast", 17, &[A::I("to", 7)], &[fo(&[4], &[1.9, -1.9, 2.5, -2.5])]).unwrap();
    assert_eq!(iv(&got), vec![1, -1, 2, -2]);
    assert_eq!(fv(&run1("Cast", 17, &[A::I("to", 1)], &[io(&[2], &[1, -2])]).unwrap()), vec![1.0, -2.0]);
    assert_eq!(bv(&run1("Cast", 17, &[A::I("to", 9)], &[fo(&[3], &[0.0, 0.5, -1.0])]).unwrap()), vec![false, true, true]);
    assert_eq!(iv(&run1("Cast", 17, &[A::I("to", 7)], &[Some(boolt(&[2], &[true, false]))]).unwrap()), vec![1, 0]);
    // a float outside the range saturates
    let u8s = run1("Cast", 17, &[A::I("to", 2)], &[fo(&[3], &[300.0, -5.0, 7.9])]).unwrap();
    assert_eq!(u8s.data, TensorData::U8(vec![255, 0, 7]));
    let i32s = run1("Cast", 17, &[A::I("to", 6)], &[io(&[2], &[5, -6])]).unwrap();
    assert_eq!(i32s.data, TensorData::I32(vec![5, -6]));
    // float16: exact bits, round to nearest even, underflow to zero
    let h = run1("Cast", 17, &[A::I("to", 10)], &[fo(&[5], &[1.0, 0.1, 65504.0, 1.0e-8, -2.0])]).unwrap();
    assert_eq!(h.data, TensorData::F16(vec![0x3c00, 0x2e66, 0x7bff, 0, 0xc000]));
    let back = run1("Cast", 17, &[A::I("to", 1)], &[Some(Tensor::new(vec![2], TensorData::F16(vec![0x3c00, 0x2e66])).unwrap())]).unwrap();
    assert_eq!(fv(&back), vec![1.0, 0.099_975_586_f32]);
    // an unknown target is refused
    assert!(run1("Cast", 17, &[A::I("to", 16)], &[fo(&[1], &[1.0])]).is_err());
    // double is kept as float32 (the interpreter has no float64)
    assert_eq!(fv(&run1("Cast", 17, &[A::I("to", 11)], &[io(&[2], &[3, -4])]).unwrap()), vec![3.0, -4.0]);
}

/// The exported atan2 of the Canora vocoder has 0 / 0 = NaN at x = 0 and y = 0, where the original gives 0: an Atan of NaN is 0, the others are the usual Atan.
/// Fails with BURITI_PLANT_A41_CANORA=35.
#[test]
fn a41_atan_of_nan_is_zero_and_the_others_are_the_usual_atan() {
    let got = run1("Atan", 7, &[], &[fo(&[5], &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY, 1.0, 0.0])]).unwrap();
    let v = fv(&got);
    assert_eq!(v[0], 0.0, "the NaN of 0 / 0 becomes the 0 of atan2(0, 0)");
    assert!((v[1] - std::f32::consts::FRAC_PI_2).abs() < 1e-6 && (v[2] + std::f32::consts::FRAC_PI_2).abs() < 1e-6, "the infinities keep their limits");
    assert!((v[3] - std::f32::consts::FRAC_PI_4).abs() < 1e-6 && v[4] == 0.0);
}

#[test]
fn a40_onnx_round_goes_to_the_even_neighbour() {
    let got = run1("Round", 17, &[], &[fo(&[6], &[0.5, 1.5, 2.5, -0.5, -1.5, 2.4])]).unwrap();
    assert_eq!(fv(&got), vec![0.0, 2.0, 2.0, 0.0, -2.0, 2.0]);
    assert_eq!(fv(&run1("Floor", 17, &[], &[fo(&[3], &[1.7, -1.2, 3.0])]).unwrap()), vec![1.0, -2.0, 3.0]);
}

fn naive_softmax(shape: &[usize], v: &[f32], axis: usize) -> Vec<f64> {
    let r = shape.len();
    let n: usize = shape.iter().product();
    let mut strides = vec![1usize; r];
    for i in (0..r.saturating_sub(1)).rev() {
        strides[i] = strides[i + 1] * shape[i + 1];
    }
    let mut out = vec![0f64; n];
    for flat in 0..n {
        let coord_axis = (flat / strides[axis]) % shape[axis];
        let start = flat - coord_axis * strides[axis];
        let line: Vec<f64> = (0..shape[axis]).map(|k| v[start + k * strides[axis]] as f64).collect();
        let mx = line.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
        let sum: f64 = line.iter().map(|x| (x - mx).exp()).sum();
        out[flat] = (v[flat] as f64 - mx).exp() / sum;
    }
    out
}

#[test]
fn a40_onnx_softmax_follows_its_axis() {
    let shape = [2usize, 3, 2];
    let v = seq(12, 0.7, -3.0);
    for (attr, axis) in [(Some(0i64), 0usize), (Some(1), 1), (Some(2), 2), (Some(-1), 2), (Some(-3), 0), (None, 2)] {
        let attrs: Vec<A> = match attr {
            Some(a) => vec![A::I("axis", a)],
            None => vec![],
        };
        let got = run1("Softmax", 13, &attrs, &[fo(&shape, &v)]).unwrap();
        let want = naive_softmax(&shape, &v, axis);
        for (g, w) in fv(&got).iter().zip(want.iter()) {
            assert!((*g as f64 - w).abs() < 1.0e-6, "axis {attr:?}: {g} against {w}");
        }
    }
    assert!(run1("Softmax", 13, &[A::I("axis", 3)], &[fo(&shape, &v)]).is_err());
}

#[test]
fn a40_onnx_gather_takes_negative_indices_and_any_index_rank() {
    let data = fo(&[3, 2], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    let got = run1("Gather", 17, &[], &[data.clone(), io(&[2], &[-1, 0])]).unwrap();
    assert_eq!(got.shape, vec![2, 2]);
    assert_eq!(fv(&got), vec![4.0, 5.0, 0.0, 1.0]);
    let two_d = run1("Gather", 17, &[A::I("axis", 0)], &[data.clone(), io(&[2, 2], &[0, 2, 1, 1])]).unwrap();
    assert_eq!(two_d.shape, vec![2, 2, 2]);
    assert_eq!(fv(&two_d), vec![0.0, 1.0, 4.0, 5.0, 2.0, 3.0, 2.0, 3.0]);
    let axis1 = run1("Gather", 17, &[A::I("axis", 1)], &[fo(&[2, 3], &[0.0, 1.0, 2.0, 3.0, 4.0, 5.0]), io(&[2], &[0, 2])]).unwrap();
    assert_eq!(axis1.shape, vec![2, 2]);
    assert_eq!(fv(&axis1), vec![0.0, 2.0, 3.0, 5.0]);
    let scalar_index = run1("Gather", 17, &[], &[data.clone(), io(&[], &[1])]).unwrap();
    assert_eq!(scalar_index.shape, vec![2]);
    assert_eq!(fv(&scalar_index), vec![2.0, 3.0]);
    let ints = run1("Gather", 17, &[], &[io(&[3], &[10, 20, 30]), io(&[2], &[2, -3])]).unwrap();
    assert_eq!(iv(&ints), vec![30, 10]);
    let err = run1("Gather", 17, &[], &[data, io(&[1], &[3])]).unwrap_err();
    assert!(err.contains("outside"), "{err}");
}

fn slice_run(x: Tensor, starts: &[i64], ends: &[i64], axes: Option<&[i64]>, steps: Option<&[i64]>) -> Result<Tensor, String> {
    let n = starts.len();
    run1(
        "Slice",
        13,
        &[],
        &[Some(x), io(&[n], starts), io(&[n], ends), axes.map(|a| i64t(&[n], a)), steps.map(|s| i64t(&[n], s))],
    )
}

#[test]
fn a40_onnx_slice_clamps_like_the_spec() {
    let x = f32t(&[5], &[0.0, 1.0, 2.0, 3.0, 4.0]);
    assert_eq!(fv(&slice_run(x.clone(), &[1], &[3], None, None).unwrap()), vec![1.0, 2.0]);
    assert_eq!(fv(&slice_run(x.clone(), &[-3], &[-1], None, None).unwrap()), vec![2.0, 3.0]);
    // the end is INT_MAX: it is clamped to the size
    assert_eq!(fv(&slice_run(x.clone(), &[1], &[i64::MAX], None, None).unwrap()), vec![1.0, 2.0, 3.0, 4.0]);
    // a negative step to the very beginning: the end clamps to -1, so the first element is kept
    let rev = slice_run(x.clone(), &[-1], &[-9_223_372_036_854_775_807], None, Some(&[-1])).unwrap();
    assert_eq!(fv(&rev), vec![4.0, 3.0, 2.0, 1.0, 0.0]);
    assert_eq!(fv(&slice_run(x.clone(), &[3], &[0], None, Some(&[-2])).unwrap()), vec![3.0, 1.0]);
    // empty results
    assert_eq!(slice_run(x.clone(), &[3], &[3], None, None).unwrap().shape, vec![0]);
    assert_eq!(slice_run(x.clone(), &[4], &[1], None, None).unwrap().shape, vec![0]);
    // two axes with steps
    let m = f32t(&[3, 4], &seq(12, 1.0, 0.0));
    let got = slice_run(m, &[0, 1], &[3, 4], Some(&[0, 1]), Some(&[2, 2])).unwrap();
    assert_eq!(got.shape, vec![2, 2]);
    assert_eq!(fv(&got), vec![1.0, 3.0, 9.0, 11.0]);
    // a step of 0 and a repeated axis are refused
    assert!(slice_run(x.clone(), &[0], &[2], None, Some(&[0])).is_err());
    assert!(slice_run(f32t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]), &[0, 0], &[1, 1], Some(&[1, -1]), None).is_err());
}

#[test]
fn a40_onnx_reshape_copies_zero_and_infers_minus_one() {
    let x = f32t(&[2, 3, 4], &seq(24, 1.0, 0.0));
    let a = run1("Reshape", 17, &[], &[Some(x.clone()), io(&[2], &[0, -1])]).unwrap();
    assert_eq!(a.shape, vec![2, 12]);
    assert_eq!(fv(&a), seq(24, 1.0, 0.0));
    let b = run1("Reshape", 17, &[], &[Some(x.clone()), io(&[1], &[-1])]).unwrap();
    assert_eq!(b.shape, vec![24]);
    let c = run1("Reshape", 17, &[], &[Some(x.clone()), io(&[3], &[4, 0, -1])]).unwrap();
    assert_eq!(c.shape, vec![4, 3, 2]);
    assert!(run1("Reshape", 17, &[], &[Some(x.clone()), io(&[2], &[5, -1])]).is_err());
    assert!(run1("Reshape", 17, &[], &[Some(x.clone()), io(&[2], &[-1, -1])]).is_err());
    assert!(run1("Reshape", 17, &[], &[Some(x), io(&[2], &[5, 5])]).is_err());
}

#[test]
fn a40_onnx_cumsum_honours_exclusive_and_reverse() {
    let x = fo(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let ax = io(&[], &[0]);
    let run = |attrs: &[A]| fv(&run1("CumSum", 14, attrs, &[x.clone(), ax.clone()]).unwrap());
    assert_eq!(run(&[]), vec![1.0, 3.0, 6.0, 10.0]);
    assert_eq!(run(&[A::I("exclusive", 1)]), vec![0.0, 1.0, 3.0, 6.0]);
    assert_eq!(run(&[A::I("reverse", 1)]), vec![10.0, 9.0, 7.0, 4.0]);
    assert_eq!(run(&[A::I("exclusive", 1), A::I("reverse", 1)]), vec![9.0, 7.0, 4.0, 0.0]);
    let m = fo(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let along0 = run1("CumSum", 14, &[], &[m.clone(), io(&[], &[0])]).unwrap();
    assert_eq!(fv(&along0), vec![1.0, 2.0, 3.0, 5.0, 7.0, 9.0]);
    let along1 = run1("CumSum", 14, &[A::I("reverse", 1)], &[m, io(&[], &[1])]).unwrap();
    assert_eq!(fv(&along1), vec![6.0, 5.0, 3.0, 15.0, 11.0, 6.0]);
    let ints = run1("CumSum", 14, &[], &[io(&[3], &[1, 2, 3]), io(&[], &[0])]).unwrap();
    assert_eq!(iv(&ints), vec![1, 3, 6]);
}

#[test]
fn a40_onnx_reductions_follow_axes_and_keepdims() {
    let x = fo(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let mean_drop = run1("ReduceMean", 17, &[A::Is("axes", vec![1]), A::I("keepdims", 0)], &[x.clone()]).unwrap();
    assert_eq!(mean_drop.shape, vec![2]);
    assert_eq!(fv(&mean_drop), vec![2.0, 5.0]);
    let mean_keep = run1("ReduceMean", 17, &[A::Is("axes", vec![1])], &[x.clone()]).unwrap();
    assert_eq!(mean_keep.shape, vec![2, 1]);
    assert_eq!(fv(&mean_keep), vec![2.0, 5.0]);
    // opset 13 ReduceSum takes the axes as an input
    let sum0 = run1("ReduceSum", 13, &[], &[x.clone(), io(&[1], &[0])]).unwrap();
    assert_eq!(sum0.shape, vec![1, 3]);
    assert_eq!(fv(&sum0), vec![5.0, 7.0, 9.0]);
    let sum0_drop = run1("ReduceSum", 13, &[A::I("keepdims", 0)], &[x.clone(), io(&[1], &[-2])]).unwrap();
    assert_eq!(sum0_drop.shape, vec![3]);
    // no axes: everything
    let all_max = run1("ReduceMax", 18, &[], &[x.clone()]).unwrap();
    assert_eq!(all_max.shape, vec![1, 1]);
    assert_eq!(fv(&all_max), vec![6.0]);
    let all_mean = run1("ReduceMean", 17, &[A::I("keepdims", 0)], &[x]).unwrap();
    assert_eq!(all_mean.shape, Vec::<usize>::new());
    assert_eq!(fv(&all_mean), vec![3.5]);
    let ints = run1("ReduceSum", 13, &[A::I("keepdims", 0)], &[io(&[3], &[4, 5, 6]), io(&[1], &[0])]).unwrap();
    assert_eq!(iv(&ints), vec![15]);
}

#[test]
fn a40_onnx_clip_takes_missing_bounds_as_infinite() {
    let x = fo(&[5], &[-2.0, -1.0, 0.0, 1.0, 2.0]);
    let lo = fo(&[], &[-1.0]);
    let hi = fo(&[], &[1.0]);
    let run = |a: Option<Tensor>, b: Option<Tensor>| fv(&run1("Clip", 13, &[], &[x.clone(), a, b]).unwrap());
    assert_eq!(run(lo.clone(), None), vec![-1.0, -1.0, 0.0, 1.0, 2.0]);
    assert_eq!(run(None, hi.clone()), vec![-2.0, -1.0, 0.0, 1.0, 1.0]);
    assert_eq!(run(lo, hi), vec![-1.0, -1.0, 0.0, 1.0, 1.0]);
    assert_eq!(run(None, None), vec![-2.0, -1.0, 0.0, 1.0, 2.0]);
}

#[test]
fn a40_onnx_where_broadcasts_and_picks_the_right_branch() {
    let cond = Some(boolt(&[2, 1], &[true, false]));
    let x = fo(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
    let y = fo(&[], &[10.0]);
    let got = run1("Where", 16, &[], &[cond.clone(), x, y]).unwrap();
    assert_eq!(got.shape, vec![2, 3]);
    assert_eq!(fv(&got), vec![1.0, 2.0, 3.0, 10.0, 10.0, 10.0]);
    let got2 = run1("Where", 16, &[], &[cond, io(&[1, 3], &[1, 2, 3]), io(&[1, 3], &[7, 8, 9])]).unwrap();
    assert_eq!(got2.shape, vec![2, 3]);
    assert_eq!(iv(&got2), vec![1, 2, 3, 7, 8, 9]);
    assert!(run1("Where", 16, &[], &[Some(boolt(&[1], &[true])), fo(&[1], &[1.0]), io(&[1], &[1])]).is_err());
}

#[test]
fn a40_onnx_transpose_matches_a_naive_permutation() {
    let data = seq(24, 1.0, 0.0);
    let x = f32t(&[2, 3, 4], &data);
    let at = |i: usize, j: usize, k: usize| data[(i * 3 + j) * 4 + k];
    let p = run1("Transpose", 13, &[A::Is("perm", vec![2, 0, 1])], &[Some(x.clone())]).unwrap();
    assert_eq!(p.shape, vec![4, 2, 3]);
    let mut want = Vec::new();
    for k in 0..4 {
        for i in 0..2 {
            for j in 0..3 {
                want.push(at(i, j, k));
            }
        }
    }
    assert_eq!(fv(&p), want);
    let d = run1("Transpose", 13, &[], &[Some(x)]).unwrap();
    assert_eq!(d.shape, vec![4, 3, 2]);
    let mut want_d = Vec::new();
    for k in 0..4 {
        for j in 0..3 {
            for i in 0..2 {
                want_d.push(at(i, j, k));
            }
        }
    }
    assert_eq!(fv(&d), want_d);
    assert!(run1("Transpose", 13, &[A::Is("perm", vec![0, 0, 1])], &[Some(f32t(&[2, 3, 4], &data))]).is_err());
}

#[test]
fn a40_onnx_range_counts_with_a_ceiling() {
    let r = |s: i64, l: i64, d: i64| iv(&run1("Range", 11, &[], &[io(&[], &[s]), io(&[], &[l]), io(&[], &[d])]).unwrap());
    assert_eq!(r(0, 5, 2), vec![0, 2, 4]);
    assert_eq!(r(5, 0, -2), vec![5, 3, 1]);
    assert_eq!(r(3, 3, 1), Vec::<i64>::new());
    assert_eq!(r(0, 4, 1), vec![0, 1, 2, 3]);
    let f = run1("Range", 11, &[], &[fo(&[], &[0.0]), fo(&[], &[1.0]), fo(&[], &[0.25])]).unwrap();
    assert_eq!(fv(&f), vec![0.0, 0.25, 0.5, 0.75]);
    let g = run1("Range", 11, &[], &[fo(&[], &[1.0]), fo(&[], &[2.0]), fo(&[], &[0.5])]).unwrap();
    assert_eq!(fv(&g), vec![1.0, 1.5]);
    let h = run1("Range", 11, &[], &[fo(&[], &[0.0]), fo(&[], &[1.0]), fo(&[], &[0.4])]).unwrap();
    assert_eq!(h.shape, vec![3]);
    assert!(run1("Range", 11, &[], &[io(&[], &[0]), io(&[], &[1]), io(&[], &[0])]).is_err());
}

#[test]
fn a40_onnx_concat_joins_along_a_negative_axis() {
    let a = fo(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let b = fo(&[2, 1], &[5.0, 6.0]);
    let got = run1("Concat", 13, &[A::I("axis", -1)], &[a.clone(), b.clone()]).unwrap();
    assert_eq!(got.shape, vec![2, 3]);
    assert_eq!(fv(&got), vec![1.0, 2.0, 5.0, 3.0, 4.0, 6.0]);
    let ints = run1("Concat", 13, &[A::I("axis", 0)], &[io(&[2], &[1, 2]), io(&[1], &[3]), io(&[2], &[4, 5])]).unwrap();
    assert_eq!(iv(&ints), vec![1, 2, 3, 4, 5]);
    // a different size on another axis, and a different type, are refused
    assert!(run1("Concat", 13, &[A::I("axis", 0)], &[a.clone(), b]).is_err());
    assert!(run1("Concat", 13, &[A::I("axis", 0)], &[fo(&[1], &[1.0]), io(&[1], &[1])]).is_err());
    assert!(run1("Concat", 13, &[], &[a]).is_err());
}

#[test]
fn a40_onnx_gemm_honours_the_transpose_flags_alpha_beta_and_c() {
    let a = fo(&[2, 3], &seq(6, 1.0, 1.0));
    let b_t = fo(&[2, 3], &seq(6, 1.0, 1.0));
    let c = fo(&[2], &[1.0, 2.0]);
    let got = run1("Gemm", 13, &[A::I("transB", 1), A::F("alpha", 2.0), A::F("beta", 0.5)], &[a, b_t, c]).unwrap();
    assert_eq!(got.shape, vec![2, 2]);
    assert_eq!(fv(&got), vec![28.5, 65.0, 64.5, 155.0]);
    let a_t = fo(&[3, 2], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let b = fo(&[3, 2], &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);
    let got2 = run1("Gemm", 13, &[A::I("transA", 1)], &[a_t, b]).unwrap();
    assert_eq!(fv(&got2), vec![14.0, 32.0, 32.0, 77.0]);
    assert!(run1("Gemm", 13, &[], &[fo(&[2, 3], &seq(6, 1.0, 0.0)), fo(&[2, 3], &seq(6, 1.0, 0.0))]).is_err());
}

#[test]
fn a40_onnx_matmul_broadcasts_batches() {
    // a [2,2,3] times b [3,2]
    let a = seq(12, 1.0, 0.0);
    let b = seq(6, 1.0, 1.0);
    let got = run1("MatMul", 13, &[], &[fo(&[2, 2, 3], &a), fo(&[3, 2], &b)]).unwrap();
    assert_eq!(got.shape, vec![2, 2, 2]);
    let mut want = Vec::new();
    for bi in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += a[(bi * 2 + i) * 3 + k] * b[k * 2 + j];
                }
                want.push(s);
            }
        }
    }
    assert_eq!(fv(&got), want);
    // a [2,2,3] times b [2,3,2]: each batch has its own matrix
    let b2 = seq(12, 1.0, 1.0);
    let got2 = run1("MatMul", 13, &[], &[fo(&[2, 2, 3], &a), fo(&[2, 3, 2], &b2)]).unwrap();
    let mut want2 = Vec::new();
    for bi in 0..2 {
        for i in 0..2 {
            for j in 0..2 {
                let mut s = 0.0;
                for k in 0..3 {
                    s += a[(bi * 2 + i) * 3 + k] * b2[(bi * 3 + k) * 2 + j];
                }
                want2.push(s);
            }
        }
    }
    assert_eq!(fv(&got2), want2);
    // vectors
    let v = run1("MatMul", 13, &[], &[fo(&[3], &[1.0, 2.0, 3.0]), fo(&[3, 2], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])]).unwrap();
    assert_eq!(v.shape, vec![2]);
    assert_eq!(fv(&v), vec![22.0, 28.0]);
    let w = run1("MatMul", 13, &[], &[fo(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), fo(&[3], &[1.0, 0.0, 1.0])]).unwrap();
    assert_eq!(w.shape, vec![2]);
    assert_eq!(fv(&w), vec![4.0, 10.0]);
    // batch dims [2,1] and [3] broadcast to [2,3]
    let c = run1("MatMul", 13, &[], &[fo(&[2, 1, 2, 3], &seq(12, 1.0, 0.0)), fo(&[3, 3, 2], &seq(18, 1.0, 0.0))]).unwrap();
    assert_eq!(c.shape, vec![2, 3, 2, 2]);
    assert!(run1("MatMul", 13, &[], &[fo(&[2, 3], &seq(6, 1.0, 0.0)), fo(&[2, 3], &seq(6, 1.0, 0.0))]).is_err());
}

#[test]
fn a40_onnx_shape_takes_start_and_end() {
    let x = Some(f32t(&[2, 3, 4], &seq(24, 1.0, 0.0)));
    let run = |attrs: &[A]| iv(&run1("Shape", 15, attrs, &[x.clone()]).unwrap());
    assert_eq!(run(&[]), vec![2, 3, 4]);
    assert_eq!(run(&[A::I("start", 1)]), vec![3, 4]);
    assert_eq!(run(&[A::I("end", -1)]), vec![2, 3]);
    assert_eq!(run(&[A::I("start", -1)]), vec![4]);
    assert_eq!(run(&[A::I("start", 1), A::I("end", 2)]), vec![3]);
    assert_eq!(run(&[A::I("start", 5)]), Vec::<i64>::new());
}

#[test]
fn a40_onnx_unsqueeze_and_squeeze_handle_negative_axes() {
    let x = Some(f32t(&[2, 3], &seq(6, 1.0, 0.0)));
    let u = run1("Unsqueeze", 13, &[], &[x.clone(), io(&[2], &[0, -1])]).unwrap();
    assert_eq!(u.shape, vec![1, 2, 3, 1]);
    assert_eq!(fv(&u), seq(6, 1.0, 0.0));
    let old = run1("Unsqueeze", 11, &[A::Is("axes", vec![1])], &[x.clone()]).unwrap();
    assert_eq!(old.shape, vec![2, 1, 3]);
    assert!(run1("Unsqueeze", 13, &[], &[x.clone(), io(&[2], &[0, 0])]).is_err());
    let one = Some(f32t(&[1, 3, 1], &[1.0, 2.0, 3.0]));
    assert_eq!(run1("Squeeze", 13, &[], &[one.clone(), io(&[1], &[0])]).unwrap().shape, vec![3, 1]);
    assert_eq!(run1("Squeeze", 13, &[], &[one.clone()]).unwrap().shape, vec![3]);
    assert!(run1("Squeeze", 13, &[], &[one, io(&[1], &[1])]).is_err());
}

#[test]
fn a40_onnx_constants_and_constant_of_shape_keep_their_types() {
    let c = run1("ConstantOfShape", 9, &[A::T("value", i64t(&[1], &[7]))], &[io(&[2], &[2, 2])]).unwrap();
    assert_eq!(c.shape, vec![2, 2]);
    assert_eq!(c.data, TensorData::I64(vec![7, 7, 7, 7]));
    let z = run1("ConstantOfShape", 9, &[], &[io(&[1], &[3])]).unwrap();
    assert_eq!(fv(&z), vec![0.0, 0.0, 0.0]);
    let e = run1("ConstantOfShape", 9, &[], &[io(&[1], &[0])]).unwrap();
    assert_eq!(e.shape, vec![0]);
    // far too large: refused before anything is allocated
    assert!(run1("ConstantOfShape", 9, &[], &[io(&[3], &[1 << 20, 1 << 20, 1 << 20])]).is_err());
    assert!(run1("ConstantOfShape", 9, &[], &[io(&[1], &[-1])]).is_err());
    assert_eq!(iv(&run1("Constant", 13, &[A::Is("value_ints", vec![1, 2])], &[]).unwrap()), vec![1, 2]);
    let f = run1("Constant", 13, &[A::F("value_float", 2.5)], &[]).unwrap();
    assert_eq!(f.shape, Vec::<usize>::new());
    assert_eq!(fv(&f), vec![2.5]);
    let t = run1("Constant", 13, &[A::T("value", f32t(&[2], &[1.0, 2.0]))], &[]).unwrap();
    assert_eq!(fv(&t), vec![1.0, 2.0]);
    assert!(run1("Constant", 13, &[A::S("value_string", "x")], &[]).is_err());
}

#[test]
fn a40_onnx_expand_broadcasts_to_the_shape() {
    let x = fo(&[3, 1], &[1.0, 2.0, 3.0]);
    let got = run1("Expand", 13, &[], &[x.clone(), io(&[3], &[2, 1, 4])]).unwrap();
    assert_eq!(got.shape, vec![2, 3, 4]);
    let mut want = Vec::new();
    for _a in 0..2 {
        for i in 0..3 {
            for _j in 0..4 {
                want.push((i + 1) as f32);
            }
        }
    }
    assert_eq!(fv(&got), want);
    let same = run1("Expand", 13, &[], &[x, io(&[2], &[1, 1])]).unwrap();
    assert_eq!(same.shape, vec![3, 1]);
}

#[test]
fn a40_onnx_min_max_comparisons_and_logic() {
    let a = fo(&[3], &[1.0, 5.0, 3.0]);
    let b = fo(&[3], &[4.0, 2.0, 6.0]);
    let c = fo(&[], &[3.0]);
    assert_eq!(fv(&run1("Min", 13, &[], &[a.clone(), b.clone(), c.clone()]).unwrap()), vec![1.0, 2.0, 3.0]);
    assert_eq!(fv(&run1("Max", 13, &[], &[a.clone(), b.clone(), c]).unwrap()), vec![4.0, 5.0, 6.0]);
    assert_eq!(iv(&run1("Min", 13, &[], &[io(&[2], &[4, 9]), io(&[2], &[7, 1])]).unwrap()), vec![4, 1]);
    let x = fo(&[3], &[1.0, 2.0, 3.0]);
    let y = fo(&[3], &[2.0, 2.0, 2.0]);
    let t = |op: &str, p: Option<Tensor>, q: Option<Tensor>| bv(&run1(op, 13, &[], &[p, q]).unwrap());
    assert_eq!(t("Equal", x.clone(), a), vec![true, false, true]);
    assert_eq!(t("Greater", x.clone(), y.clone()), vec![false, false, true]);
    assert_eq!(t("Less", x.clone(), y.clone()), vec![true, false, false]);
    assert_eq!(t("LessOrEqual", x.clone(), y.clone()), vec![true, true, false]);
    assert_eq!(t("GreaterOrEqual", x, y), vec![false, true, true]);
    let m = run1("Less", 13, &[], &[io(&[2, 1], &[1, 5]), io(&[1, 3], &[2, 4, 6])]).unwrap();
    assert_eq!(m.shape, vec![2, 3]);
    assert_eq!(bv(&m), vec![true, true, true, false, false, true]);
    let p = Some(boolt(&[3], &[true, true, false]));
    let q = Some(boolt(&[3], &[true, false, false]));
    assert_eq!(t("And", p.clone(), q), vec![true, false, false]);
    assert_eq!(bv(&run1("Not", 13, &[], &[p]).unwrap()), vec![false, false, true]);
}

#[test]
fn a40_onnx_unary_functions_match_independent_formulas() {
    let close = |got: &[f32], want: &[f64], what: &str| {
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((*g as f64 - w).abs() <= 1.0e-5 * w.abs().max(1.0), "{what}: {g} against {w}");
        }
    };
    let xs = [-3.0f32, -1.0, -0.5, 0.0, 0.5, 2.0, 10.0, 50.0];
    let run = |op: &str, attrs: &[A], v: &[f32]| fv(&run1(op, 17, attrs, &[fo(&[v.len()], v)]).unwrap());
    close(&run("Sigmoid", &[], &xs), &xs.iter().map(|&x| 0.5 * (1.0 + (x as f64 / 2.0).tanh())).collect::<Vec<_>>(), "sigmoid");
    close(&run("Tanh", &[], &xs), &xs.iter().map(|&x| { let e = (2.0 * x as f64).exp(); (e - 1.0) / (e + 1.0) }).collect::<Vec<_>>(), "tanh");
    close(&run("Softplus", &[], &xs), &xs.iter().map(|&x| if x > 30.0 { x as f64 } else { (1.0 + (x as f64).exp()).ln() }).collect::<Vec<_>>(), "softplus");
    close(&run("Atan", &[], &xs), &xs.iter().map(|&x| (x as f64).atan()).collect::<Vec<_>>(), "atan");
    close(&run("Sin", &[], &xs), &xs.iter().map(|&x| (x as f64).sin()).collect::<Vec<_>>(), "sin");
    close(&run("Cos", &[], &xs), &xs.iter().map(|&x| (x as f64).cos()).collect::<Vec<_>>(), "cos");
    close(&run("Exp", &[], &xs[..7]), &xs[..7].iter().map(|&x| (x as f64).exp()).collect::<Vec<_>>(), "exp");
    let pos = [0.25f32, 1.0, 4.0, 9.0];
    close(&run("Sqrt", &[], &pos), &pos.iter().map(|&x| (x as f64).sqrt()).collect::<Vec<_>>(), "sqrt");
    close(&run("Reciprocal", &[], &pos), &pos.iter().map(|&x| 1.0 / x as f64).collect::<Vec<_>>(), "reciprocal");
    assert_eq!(run("LeakyRelu", &[A::F("alpha", 0.1)], &[-2.0, 3.0]), vec![-0.2, 3.0]);
    assert!((run("LeakyRelu", &[], &[-100.0])[0] + 1.0).abs() < 1.0e-6);
    assert_eq!(run("Relu", &[], &[-2.0, 3.0]), vec![0.0, 3.0]);
    assert_eq!(run("Neg", &[], &[-2.0, 3.0]), vec![2.0, -3.0]);
    assert_eq!(run("Abs", &[], &[-2.0, 3.0]), vec![2.0, 3.0]);
    // the very large and the very small values do not blow up
    assert_eq!(run("Sigmoid", &[], &[-100.0, 100.0]), vec![0.0, 1.0]);
    assert!(run1("Sqrt", 17, &[], &[io(&[1], &[4])]).is_err());
}

#[test]
fn a40_onnx_random_normal_is_reproducible_and_follows_the_seed() {
    let input = fo(&[4096], &vec![0.0f32; 4096]);
    let run = |seed: u64, attrs: &[A]| fv(&run_op_seed("RandomNormalLike", 17, attrs, &[input.clone()], 1, seed).unwrap().remove(0));
    let a = run(1, &[]);
    let b = run(1, &[]);
    let c = run(2, &[]);
    assert_eq!(a, b, "the same seed must give the same bytes");
    assert_ne!(a, c, "another seed must give other numbers");
    let mean: f64 = a.iter().map(|&x| x as f64).sum::<f64>() / a.len() as f64;
    let var: f64 = a.iter().map(|&x| (x as f64 - mean).powi(2)).sum::<f64>() / a.len() as f64;
    assert!(mean.abs() < 0.1, "mean {mean}");
    assert!(var.sqrt() > 0.9 && var.sqrt() < 1.1, "std {}", var.sqrt());
    let shifted = run(1, &[A::F("mean", 5.0), A::F("scale", 0.0)]);
    assert!(shifted.iter().all(|&x| x == 5.0));
    assert!(a.iter().all(|x| x.is_finite()));
}
