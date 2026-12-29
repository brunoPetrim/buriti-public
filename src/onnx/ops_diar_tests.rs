//! Tests of `ops_diar.rs` (a70), against values worked out by hand and a direct f64 reference. Planted defects 1 (LogSoftmax without the
//! maximum), 2 (Flatten at the wrong axis) and 3 (MaxPool that skips the last cell of the window) of `BURITI_PLANT_A70_DIAR`.

use super::testkit::{f32t, i64t, run1, run_op, A};
use super::types::TensorData;

fn fv(t: &super::Tensor) -> Vec<f32> {
    t.f32s().unwrap().to_vec()
}

#[test]
fn a70_diar_log_softmax_matches_f64_and_survives_large_logits() {
    let x = [0.5f32, -1.0, 2.0, 200.0, 199.0, 190.0];
    let y = run1("LogSoftmax", 17, &[A::I("axis", -1)], &[Some(f32t(&[1, 2, 3], &x))]).unwrap();
    assert_eq!(y.shape, vec![1, 2, 3]);
    let got = fv(&y);
    for (r, row) in x.chunks(3).enumerate() {
        let mx = row.iter().fold(f64::MIN, |a, &b| a.max(f64::from(b)));
        let ln = row.iter().map(|&b| (f64::from(b) - mx).exp()).sum::<f64>().ln();
        for (k, &b) in row.iter().enumerate() {
            let want = f64::from(b) - mx - ln;
            assert!((f64::from(got[r * 3 + k]) - want).abs() < 1e-5, "row {r} class {k}: {} instead of {want}", got[r * 3 + k]);
        }
    }
    // the last axis by its positive number is the same; any other axis is refused, not guessed
    assert_eq!(fv(&run1("LogSoftmax", 17, &[A::I("axis", 2)], &[Some(f32t(&[1, 2, 3], &x))]).unwrap()), got);
    let e = run1("LogSoftmax", 17, &[A::I("axis", 1)], &[Some(f32t(&[1, 2, 3], &x))]).unwrap_err();
    assert!(e.contains("last axis"), "{e}");
}

#[test]
fn a70_diar_flatten_keeps_the_data_and_joins_the_dimensions() {
    let x: Vec<f32> = (0..24).map(|v| v as f32).collect();
    let shape = |axis: Option<i64>| {
        let attrs: Vec<A> = axis.map(|a| A::I("axis", a)).into_iter().collect();
        let y = run1("Flatten", 14, &attrs, &[Some(f32t(&[2, 3, 4], &x))]).unwrap();
        assert_eq!(fv(&y), x);
        y.shape
    };
    assert_eq!(shape(None), vec![2, 12], "the default axis is 1");
    assert_eq!(shape(Some(0)), vec![1, 24]);
    assert_eq!(shape(Some(2)), vec![6, 4]);
    assert_eq!(shape(Some(3)), vec![24, 1]);
    assert_eq!(shape(Some(-1)), vec![6, 4]);
    assert!(run1("Flatten", 14, &[A::I("axis", 4)], &[Some(f32t(&[2, 3, 4], &x))]).is_err());
    let i = run1("Flatten", 14, &[], &[Some(i64t(&[2, 1, 2], &[1, 2, 3, 4]))]).unwrap();
    assert_eq!((i.shape, i.data), (vec![2, 2], TensorData::I64(vec![1, 2, 3, 4])), "integers too");
}

#[test]
fn a70_diar_max_pool_1d_by_hand() {
    let x = [1.0f32, 5.0, 9.0, 2.0, 0.0, 3.0, 7.0, -1.0, -2.0, -8.0, -4.0, -6.0, -5.0, -9.0];
    // two channels of seven, windows of three with stride three: the seventh cell has no whole window
    let y = run1("MaxPool", 17, &[A::Is("kernel_shape", vec![3]), A::Is("strides", vec![3])], &[Some(f32t(&[1, 2, 7], &x))]).unwrap();
    assert_eq!((y.shape.clone(), fv(&y)), (vec![1, 2, 2], vec![9.0, 3.0, -1.0, -4.0]));
    // padding never wins, even among negative numbers
    let y = run1("MaxPool", 17, &[A::Is("kernel_shape", vec![2]), A::Is("strides", vec![2]), A::Is("pads", vec![1, 1])], &[Some(f32t(&[1, 1, 4], &[-3.0, -2.0, -5.0, -4.0]))]).unwrap();
    assert_eq!((y.shape.clone(), fv(&y)), (vec![1, 1, 3], vec![-3.0, -2.0, -4.0]));
    let y = run1("MaxPool", 17, &[A::Is("kernel_shape", vec![2]), A::Is("dilations", vec![2])], &[Some(f32t(&[1, 1, 4], &[1.0, 9.0, 3.0, 2.0]))]).unwrap();
    assert_eq!(fv(&y), vec![3.0, 9.0]);
}

#[test]
fn a70_diar_max_pool_1d_refuses_what_it_does_not_do() {
    let x = || Some(f32t(&[1, 1, 6], &[0.0; 6]));
    let k = || A::Is("kernel_shape", vec![2]);
    assert!(run1("MaxPool", 17, &[], &[x()]).is_err(), "no kernel");
    assert!(run1("MaxPool", 17, &[A::Is("kernel_shape", vec![2, 2])], &[x()]).is_err(), "a 2-D kernel");
    assert!(run1("MaxPool", 17, &[A::Is("kernel_shape", vec![7])], &[x()]).is_err(), "a window longer than the input");
    assert!(run1("MaxPool", 17, &[k(), A::I("ceil_mode", 1)], &[x()]).is_err());
    assert!(run1("MaxPool", 17, &[k(), A::S("auto_pad", "SAME_UPPER")], &[x()]).is_err());
    assert!(run1("MaxPool", 17, &[k(), A::Is("pads", vec![2, 0])], &[x()]).is_err());
    assert!(run_op("MaxPool", 17, &[k()], &[x()], 2).is_err(), "Indices");
}
