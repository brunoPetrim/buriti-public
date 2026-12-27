//! Tests of what a41 added for the Canora graph: sub-graphs (If, Loop), sequences, InstanceNormalization, TopK, ScatterND,
//! ScatterElements, ReduceProd, RandomUniformLike, Pad edge, Resize linear and float16 computation by promotion. Every operator runs
//! through the whole path (the testkit writes a model, the parser reads it, the executor runs it).
//!
//! Planted defects of the family A41_CANORA (`BURITI_PLANT_A41_CANORA=<n>`, read once per process); each one breaks at least the tests named:
//!  1 the outputs of a float16 operator stay float32: f16_binary_ops_round_once_per_operator, f16_matches_f32_*
//!  2 the widened weights share one cache slot: f16_weights_are_widened_once
//!  3 InstanceNormalization adds epsilon outside the root: instance_norm_hand_computed, instance_norm_matches_a_naive_reference
//!  4 InstanceNormalization drops its bias: instance_norm_hand_computed
//!  5 TopK ties go to the highest index: top_k_ties_keep_the_lowest_index
//!  6 TopK largest flipped: top_k_picks_the_largest_and_the_smallest
//!  7 scatter: a negative index is not wrapped: scatter_elements_negative_index_and_types, scatter_nd_negative_index_and_reductions
//!  8 ScatterND copies one element per index tuple: scatter_nd_documented_examples_and_slices
//!  9 RandomUniformLike range halved: random_uniform_like_range_type_and_seed
//! 10 Pad edge reflects instead of repeating the border: pad_edge_repeats_the_border
//! 11 linear Resize: asymmetric uses the half_pixel formula: resize_linear_asymmetric_and_align_corners
//! 12 SequenceInsert ignores the position: sequence_at_and_insert
//! 13 SequenceAt refuses a negative position: sequence_at_and_insert
//! 14 SplitToSequence forces keepdims: split_to_sequence_without_keepdims_drops_the_axis
//! 15 SplitToSequence drops a short last chunk: split_to_sequence_by_lengths_and_by_chunk
//! 16 ConcatFromSequence ignores new_axis: split_to_sequence_each_entry
//! 17 the scan outputs of a Loop are stacked in reverse: loop_carried_values_and_scan_outputs
//! 18 ReduceProd of int64 starts at 0: reduce_prod_forms
//! 19 no float16 promotion: f16_unary_ops_*, f16_binary_ops_*, f16_matches_f32_*
//! 20 only input 0 is promoted: f16_binary_ops_round_once_per_operator
//! 21 a sub-graph cannot read the enclosing graph: if_reads_outer_values_and_its_own_initializers
//! 22 an in-place SequenceInsert ignores later readers: loop_body_reads_the_old_sequence_after_inserting
//! 23 If takes the wrong branch: if_takes_the_branch_of_the_condition
//! 24 the carried values of a Loop are reset each trip: loop_counted_runs_exactly_m_trips
//! 25 a Loop runs one trip too many: loop_counted_runs_exactly_m_trips
//! 26 a Loop ignores the condition: loop_trip_count_and_condition_together, loop_ended_by_the_condition
//! 27 an If does not depend on the outer values its branches read: if_outer_value_made_later_in_the_file
//! 28 an Identity that makes a graph output is folded away: identity_of_a_weight_that_is_a_graph_output_is_kept
//! 29 no limit on the depth of sub-graphs: subgraphs_nest_to_depth_eight
//! 30 linear Resize swaps the two weights: resize_linear_half_pixel_doubles_a_signal
//! 31 SequenceInsert accepts a tensor of another type: sequence_operators_refuse_bad_inputs
//! 32 every scatter reduction acts as none: scatter_elements_reductions, scatter_nd_negative_index_and_reductions
//! 33 ScatterElements always uses axis 0: scatter_elements_documented_examples, scatter_elements_axis_one_on_a_matrix
//! 36 the wide mode is ignored, 37 a Cast to float16 still rounds in the wide mode: a68_the_wide_mode_survives_a_phase_beyond_float16
//! 34 the float16 output rule looks at the last input: f16_matches_f32_for_resize_pad_and_the_reductions (Resize with float32 scales)

use std::sync::atomic::AtomicBool;

use super::ops_nn::{f16_bits_to_f32, f32_to_f16_bits};
use super::session::Session;
use super::testkit::*;
use super::types::{Tensor, TensorData};

// ------------------------------------------------------------------------------------------------ helpers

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

fn r16(x: f32) -> f32 {
    f16_bits_to_f32(f32_to_f16_bits(x))
}

fn f16t(shape: &[usize], v: &[f32]) -> Tensor {
    Tensor::new(shape.to_vec(), TensorData::F16(v.iter().map(|&x| f32_to_f16_bits(x)).collect())).unwrap()
}

fn f16o(shape: &[usize], v: &[f32]) -> Option<Tensor> {
    Some(f16t(shape, v))
}

fn is_f16(t: &Tensor) -> bool {
    matches!(t.data, TensorData::F16(_))
}

/// The values of a float16 tensor as float32 (the test fails when the tensor is not float16).
fn hv(t: &Tensor) -> Vec<f32> {
    match &t.data {
        TensorData::F16(v) => v.iter().map(|&b| f16_bits_to_f32(b)).collect(),
        _ => panic!("expected a float16 tensor, got {}", t.type_name()),
    }
}

fn hbits(t: &Tensor) -> Vec<u16> {
    match &t.data {
        TensorData::F16(v) => v.clone(),
        _ => panic!("expected a float16 tensor, got {}", t.type_name()),
    }
}

fn close(a: &[f32], b: &[f32], tol: f32) -> bool {
    a.len() == b.len() && a.iter().zip(b.iter()).all(|(x, y)| (x - y).abs() <= tol)
}

/// Deterministic numbers in [-2, 2) that are not all the same.
fn pseudo(n: usize, seed: usize) -> Vec<f32> {
    (0..n).map(|k| (((k * 7919 + seed * 104_729 + 13) % 400) as f32) / 100.0 - 2.0).collect()
}

fn run_bytes(bytes: &[u8], feed: &[(&str, Tensor)]) -> Result<Vec<(String, Tensor)>, String> {
    let s = Session::from_bytes(bytes)?;
    s.run(feed, 7, &AtomicBool::new(false))
}

fn out(res: &[(String, Tensor)], name: &str) -> Tensor {
    res.iter().find(|(n, _)| n == name).map(|(_, t)| t.clone()).unwrap_or_else(|| panic!("no output {name}"))
}

/// A one-node sub-graph description.
fn nd<'a>(op: &'a str, ins: &[&'a str], outs: &[&'a str]) -> SgNode<'a> {
    (op, ins.to_vec(), outs.to_vec(), Vec::new())
}

fn nda<'a>(op: &'a str, ins: &[&'a str], outs: &[&'a str], attrs: Vec<A>) -> SgNode<'a> {
    (op, ins.to_vec(), outs.to_vec(), attrs)
}

// ------------------------------------------------------------------------------------------------ InstanceNormalization

fn naive_instnorm(x: &[f32], shape: &[usize], scale: &[f32], bias: &[f32], eps: f64) -> Vec<f32> {
    let (n, c) = (shape[0], shape[1]);
    let sp: usize = shape[2..].iter().product();
    let mut out = vec![0f32; x.len()];
    for ni in 0..n {
        for ci in 0..c {
            let base = (ni * c + ci) * sp;
            let sl = &x[base..base + sp];
            let mean = sl.iter().map(|&v| v as f64).sum::<f64>() / sp as f64;
            let var = sl.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / sp as f64;
            for k in 0..sp {
                out[base + k] = (((sl[k] as f64 - mean) / (var + eps).sqrt()) as f32) * scale[ci] + bias[ci];
            }
        }
    }
    out
}

#[test]
fn a41_instance_norm_hand_computed() {
    // x = [1, 3]: mean 2, variance 1; epsilon 1 -> divide by sqrt(2)
    let got = run1(
        "InstanceNormalization",
        6,
        &[A::F("epsilon", 1.0)],
        &[fo(&[1, 1, 2], &[1.0, 3.0]), fo(&[1], &[2.0]), fo(&[1], &[0.5])],
    )
    .unwrap();
    let r2 = std::f32::consts::SQRT_2;
    assert_eq!(got.shape, vec![1, 1, 2]);
    assert!(close(&fv(&got), &[-r2 + 0.5, r2 + 0.5], 1e-5), "{:?}", fv(&got));
}

#[test]
fn a41_instance_norm_matches_a_naive_reference() {
    for shape in [vec![2usize, 3, 5], vec![1, 2, 3, 4], vec![3, 1, 7], vec![2, 2]] {
        let n: usize = shape.iter().product();
        let c = shape[1];
        let x = pseudo(n, 3);
        let scale: Vec<f32> = (0..c).map(|k| 0.5 + k as f32).collect();
        let bias: Vec<f32> = (0..c).map(|k| 1.0 - 2.0 * k as f32).collect();
        for eps in [1e-5f32, 0.7] {
            let got = run1(
                "InstanceNormalization",
                6,
                &[A::F("epsilon", eps)],
                &[fo(&shape, &x), fo(&[c], &scale), fo(&[c], &bias)],
            )
            .unwrap();
            let want = naive_instnorm(&x, &shape, &scale, &bias, eps as f64);
            assert_eq!(got.shape, shape);
            assert!(close(&fv(&got), &want, 2e-5), "shape {shape:?} eps {eps}: {:?} vs {:?}", fv(&got), want);
        }
    }
}

#[test]
fn a41_instance_norm_refuses_bad_inputs() {
    let x = fo(&[1, 2, 3], &pseudo(6, 1));
    // a scale of the wrong length
    assert!(run1("InstanceNormalization", 6, &[], &[x.clone(), fo(&[3], &[1.0; 3]), fo(&[2], &[0.0; 2])]).is_err());
    // a rank-1 input
    assert!(run1("InstanceNormalization", 6, &[], &[fo(&[4], &[1.0; 4]), fo(&[4], &[1.0; 4]), fo(&[4], &[0.0; 4])]).is_err());
    // a negative epsilon
    assert!(run1("InstanceNormalization", 6, &[A::F("epsilon", -1.0)], &[x.clone(), fo(&[2], &[1.0; 2]), fo(&[2], &[0.0; 2])]).is_err());
    // an int64 input
    assert!(run1("InstanceNormalization", 6, &[], &[io(&[1, 2, 3], &[1; 6]), fo(&[2], &[1.0; 2]), fo(&[2], &[0.0; 2])]).is_err());
}

// ------------------------------------------------------------------------------------------------ TopK

fn topk(x: Option<Tensor>, k: i64, attrs: &[A]) -> Result<Vec<Tensor>, String> {
    run_op("TopK", 11, attrs, &[x, io(&[1], &[k])], 2)
}

#[test]
fn a41_top_k_picks_the_largest_and_the_smallest() {
    let x = fo(&[8], &[3.0, 1.0, 4.0, 1.0, 5.0, 9.0, 2.0, 6.0]);
    let big = topk(x.clone(), 3, &[]).unwrap();
    assert_eq!(fv(&big[0]), vec![9.0, 6.0, 5.0]);
    assert_eq!(iv(&big[1]), vec![5, 7, 4]);
    assert_eq!(big[0].shape, vec![3]);
    let small = topk(x, 3, &[A::I("largest", 0)]).unwrap();
    assert_eq!(fv(&small[0]), vec![1.0, 1.0, 2.0]);
    assert_eq!(iv(&small[1]), vec![1, 3, 6]);
    // int64 input
    let ints = topk(io(&[3], &[4, 9, 1]), 2, &[]).unwrap();
    assert_eq!(iv(&ints[0]), vec![9, 4]);
    assert_eq!(iv(&ints[1]), vec![1, 0]);
}

#[test]
fn a41_top_k_ties_keep_the_lowest_index() {
    let big = topk(fo(&[5], &[2.0, 5.0, 5.0, 1.0, 5.0]), 3, &[]).unwrap();
    assert_eq!(fv(&big[0]), vec![5.0, 5.0, 5.0]);
    assert_eq!(iv(&big[1]), vec![1, 2, 4]);
    let small = topk(fo(&[4], &[2.0, 1.0, 1.0, 3.0]), 2, &[A::I("largest", 0)]).unwrap();
    assert_eq!(iv(&small[1]), vec![1, 2]);
    // negative zero and zero are equal for the order
    let zeros = topk(fo(&[3], &[0.0, -0.0, 0.0]), 3, &[]).unwrap();
    assert_eq!(iv(&zeros[1]), vec![0, 1, 2]);
    let ints = topk(io(&[4], &[7, 7, 7, 1]), 2, &[]).unwrap();
    assert_eq!(iv(&ints[1]), vec![0, 1]);
}

#[test]
fn a41_top_k_axes_and_shapes() {
    let x = fo(&[2, 3], &[1.0, 5.0, 2.0, 7.0, 3.0, 9.0]);
    let a1 = topk(x.clone(), 2, &[A::I("axis", 1)]).unwrap();
    assert_eq!(a1[0].shape, vec![2, 2]);
    assert_eq!(fv(&a1[0]), vec![5.0, 2.0, 9.0, 7.0]);
    assert_eq!(iv(&a1[1]), vec![1, 2, 2, 0]);
    let neg = topk(x.clone(), 2, &[A::I("axis", -1)]).unwrap();
    assert_eq!(fv(&neg[0]), fv(&a1[0]));
    let a0 = topk(x.clone(), 1, &[A::I("axis", 0)]).unwrap();
    assert_eq!(a0[0].shape, vec![1, 3]);
    assert_eq!(fv(&a0[0]), vec![7.0, 5.0, 9.0]);
    assert_eq!(iv(&a0[1]), vec![1, 0, 1]);
    // k = 0 gives an empty axis
    let zero = topk(x, 0, &[A::I("axis", 1)]).unwrap();
    assert_eq!(zero[0].shape, vec![2, 0]);
    assert_eq!(zero[1].shape, vec![2, 0]);
}

#[test]
fn a41_top_k_refuses_bad_inputs() {
    let x = fo(&[3], &[1.0, 2.0, 3.0]);
    assert!(topk(x.clone(), 4, &[]).is_err());
    assert!(topk(x.clone(), -1, &[]).is_err());
    assert!(topk(x.clone(), 1, &[A::I("axis", 1)]).is_err());
    assert!(run_op("TopK", 11, &[], &[x.clone(), io(&[2], &[1, 1])], 2).is_err());
    assert!(run_op("TopK", 11, &[], &[fo(&[], &[1.0]), io(&[1], &[1])], 2).is_err());
    assert!(run_op("TopK", 11, &[], &[Some(boolt(&[2], &[true, false])), io(&[1], &[1])], 2).is_err());
}

// ------------------------------------------------------------------------------------------------ ScatterElements

fn scatter_elements(data: Option<Tensor>, idx: Option<Tensor>, upd: Option<Tensor>, attrs: &[A]) -> Result<Tensor, String> {
    run1("ScatterElements", 18, attrs, &[data, idx, upd])
}

#[test]
fn a41_scatter_elements_documented_examples() {
    let got = scatter_elements(
        fo(&[3, 3], &[0.0; 9]),
        io(&[2, 3], &[1, 0, 2, 0, 2, 1]),
        fo(&[2, 3], &[1.0, 1.1, 1.2, 2.0, 2.1, 2.2]),
        &[A::I("axis", 0)],
    )
    .unwrap();
    assert_eq!(fv(&got), vec![2.0, 1.1, 0.0, 1.0, 0.0, 2.2, 0.0, 2.1, 1.2]);
    let got1 = scatter_elements(fo(&[1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]), io(&[1, 2], &[1, 3]), fo(&[1, 2], &[1.1, 2.1]), &[A::I("axis", 1)]).unwrap();
    assert_eq!(fv(&got1), vec![1.0, 1.1, 3.0, 2.1, 5.0]);
    // the default axis is 0 and a negative axis counts from the end
    let neg = scatter_elements(fo(&[1, 5], &[1.0, 2.0, 3.0, 4.0, 5.0]), io(&[1, 2], &[1, 3]), fo(&[1, 2], &[1.1, 2.1]), &[A::I("axis", -1)]).unwrap();
    assert_eq!(fv(&neg), fv(&got1));
}

#[test]
fn a41_scatter_elements_negative_index_and_types() {
    let got = scatter_elements(io(&[3], &[1, 2, 3]), io(&[1], &[-1]), io(&[1], &[9]), &[]).unwrap();
    assert_eq!(iv(&got), vec![1, 2, 9]);
    // int32 and bool data are scattered too
    let b = scatter_elements(Some(boolt(&[3], &[false, false, false])), io(&[1], &[1]), Some(boolt(&[1], &[true])), &[]).unwrap();
    assert_eq!(bv(&b), vec![false, true, false]);
    let i = scatter_elements(Some(i32t(&[2], &[5, 6])), io(&[1], &[0]), Some(i32t(&[1], &[8])), &[]).unwrap();
    assert_eq!(i.data, TensorData::I32(vec![8, 6]));
}

#[test]
fn a41_scatter_elements_reductions() {
    let idx = io(&[3], &[0, 0, 2]);
    let upd = io(&[3], &[1, 2, 3]);
    let add = scatter_elements(io(&[3], &[0, 0, 0]), idx.clone(), upd.clone(), &[A::S("reduction", "add")]).unwrap();
    assert_eq!(iv(&add), vec![3, 0, 3]);
    let mul = scatter_elements(io(&[3], &[1, 1, 1]), idx.clone(), upd.clone(), &[A::S("reduction", "mul")]).unwrap();
    assert_eq!(iv(&mul), vec![2, 1, 3]);
    let mn = scatter_elements(io(&[3], &[5, 5, 5]), idx.clone(), upd.clone(), &[A::S("reduction", "min")]).unwrap();
    assert_eq!(iv(&mn), vec![1, 5, 3]);
    let mx = scatter_elements(io(&[3], &[0, 0, 0]), idx.clone(), upd.clone(), &[A::S("reduction", "max")]).unwrap();
    assert_eq!(iv(&mx), vec![2, 0, 3]);
    // with none the last update of a repeated position wins
    let none = scatter_elements(io(&[3], &[0, 0, 0]), idx, upd, &[]).unwrap();
    assert_eq!(iv(&none), vec![2, 0, 3]);
    // a reduction on bool data is refused, and so is an unknown reduction
    assert!(scatter_elements(Some(boolt(&[2], &[true, true])), io(&[1], &[0]), Some(boolt(&[1], &[true])), &[A::S("reduction", "add")]).is_err());
    assert!(scatter_elements(io(&[1], &[0]), io(&[1], &[0]), io(&[1], &[1]), &[A::S("reduction", "xor")]).is_err());
}

#[test]
fn a41_scatter_elements_axis_one_on_a_matrix() {
    // axis 1 (not the default): each row writes its own columns
    let got = scatter_elements(fo(&[2, 3], &[0.0; 6]), io(&[2, 2], &[2, 0, 1, 1]), fo(&[2, 2], &[1.0, 2.0, 3.0, 4.0]), &[A::I("axis", 1)]).unwrap();
    assert_eq!(fv(&got), vec![2.0, 0.0, 1.0, 0.0, 4.0, 0.0]);
}

#[test]
fn a41_scatter_elements_refuses_bad_inputs() {
    let d = fo(&[2, 2], &[0.0; 4]);
    assert!(scatter_elements(d.clone(), io(&[1, 1], &[2]), fo(&[1, 1], &[1.0]), &[A::I("axis", 0)]).is_err(), "index out of range");
    assert!(scatter_elements(d.clone(), io(&[1, 1], &[0]), fo(&[1, 2], &[1.0, 2.0]), &[]).is_err(), "updates shape differs");
    assert!(scatter_elements(d.clone(), io(&[1], &[0]), fo(&[1], &[1.0]), &[]).is_err(), "rank differs");
    assert!(scatter_elements(d.clone(), io(&[3, 1], &[0, 0, 0]), fo(&[3, 1], &[1.0; 3]), &[A::I("axis", 1)]).is_err(), "indices larger than the data");
    assert!(scatter_elements(d.clone(), io(&[1, 1], &[0]), io(&[1, 1], &[1]), &[]).is_err(), "types differ");
    assert!(scatter_elements(d, io(&[1, 1], &[0]), fo(&[1, 1], &[1.0]), &[A::I("axis", 2)]).is_err(), "axis outside the rank");
}

// ------------------------------------------------------------------------------------------------ ScatterND

fn scatter_nd(data: Option<Tensor>, idx: Option<Tensor>, upd: Option<Tensor>, attrs: &[A]) -> Result<Tensor, String> {
    run1("ScatterND", 18, attrs, &[data, idx, upd])
}

#[test]
fn a41_scatter_nd_documented_examples_and_slices() {
    let got = scatter_nd(
        fo(&[8], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]),
        io(&[4, 1], &[4, 3, 1, 7]),
        fo(&[4], &[9.0, 10.0, 11.0, 12.0]),
        &[],
    )
    .unwrap();
    assert_eq!(fv(&got), vec![1.0, 11.0, 3.0, 10.0, 9.0, 6.0, 7.0, 12.0]);
    // whole slices: data [2, 2, 2], one index tuple of length 1 picks data[1]
    let data: Vec<f32> = (1..=8).map(|v| v as f32).collect();
    let sl = scatter_nd(fo(&[2, 2, 2], &data), io(&[1, 1], &[1]), fo(&[1, 2, 2], &[100.0, 101.0, 102.0, 103.0]), &[]).unwrap();
    assert_eq!(fv(&sl), vec![1.0, 2.0, 3.0, 4.0, 100.0, 101.0, 102.0, 103.0]);
    // a tuple of length 2 picks a row of 2
    let row = scatter_nd(fo(&[2, 2, 2], &data), io(&[1, 2], &[0, 1]), fo(&[1, 2], &[-1.0, -2.0]), &[]).unwrap();
    assert_eq!(fv(&row), vec![1.0, 2.0, -1.0, -2.0, 5.0, 6.0, 7.0, 8.0]);
    // a tuple of full length picks one element
    let el = scatter_nd(fo(&[2, 3], &[0.0; 6]), io(&[2, 2], &[0, 1, 1, 2]), fo(&[2], &[10.0, 20.0]), &[]).unwrap();
    assert_eq!(fv(&el), vec![0.0, 10.0, 0.0, 0.0, 0.0, 20.0]);
}

#[test]
fn a41_scatter_nd_negative_index_and_reductions() {
    let got = scatter_nd(io(&[2, 3], &[0; 6]), io(&[1, 2], &[-1, -1]), io(&[1], &[7]), &[]).unwrap();
    assert_eq!(iv(&got), vec![0, 0, 0, 0, 0, 7]);
    let add = scatter_nd(io(&[3], &[10, 10, 10]), io(&[3, 1], &[1, 1, 2]), io(&[3], &[1, 2, 3]), &[A::S("reduction", "add")]).unwrap();
    assert_eq!(iv(&add), vec![10, 13, 13]);
    let mul = scatter_nd(io(&[3], &[1, 2, 3]), io(&[2, 1], &[2, 2]), io(&[2], &[4, 5]), &[A::S("reduction", "mul")]).unwrap();
    assert_eq!(iv(&mul), vec![1, 2, 60]);
    let mx = scatter_nd(fo(&[2], &[1.0, 1.0]), io(&[2, 1], &[0, 0]), fo(&[2], &[5.0, 3.0]), &[A::S("reduction", "max")]).unwrap();
    assert_eq!(fv(&mx), vec![5.0, 1.0]);
    let mn = scatter_nd(fo(&[2], &[1.0, 1.0]), io(&[2, 1], &[0, 0]), fo(&[2], &[-5.0, 3.0]), &[A::S("reduction", "min")]).unwrap();
    assert_eq!(fv(&mn), vec![-5.0, 1.0]);
}

#[test]
fn a41_scatter_nd_keeps_float16_bits() {
    let data = f16t(&[4], &[1.0, 2.0, 3.0, 4.0]);
    let got = scatter_nd(Some(data), io(&[2, 1], &[1, 3]), f16o(&[2], &[0.1, 0.2]), &[]).unwrap();
    assert!(is_f16(&got));
    assert_eq!(hv(&got), vec![1.0, r16(0.1), 3.0, r16(0.2)]);
}

#[test]
fn a41_scatter_nd_refuses_bad_inputs() {
    let d = fo(&[2, 2], &[0.0; 4]);
    assert!(scatter_nd(d.clone(), io(&[1, 1], &[2]), fo(&[1, 2], &[1.0, 2.0]), &[]).is_err(), "index out of range");
    assert!(scatter_nd(d.clone(), io(&[1, 3], &[0, 0, 0]), fo(&[1], &[1.0]), &[]).is_err(), "tuple longer than the rank");
    assert!(scatter_nd(d.clone(), io(&[1, 1], &[0]), fo(&[1, 3], &[1.0; 3]), &[]).is_err(), "updates shape");
    assert!(scatter_nd(d.clone(), io(&[0], &[]), fo(&[2], &[1.0, 2.0]), &[]).is_err(), "an index tuple of length 0");
    assert!(scatter_nd(d.clone(), io(&[1, 1], &[0]), io(&[1, 2], &[1, 2]), &[]).is_err(), "types differ");
    assert!(scatter_nd(d, io(&[1, 1], &[0]), fo(&[1, 2], &[1.0, 2.0]), &[A::S("reduction", "bad")]).is_err(), "unknown reduction");
}

// ------------------------------------------------------------------------------------------------ ReduceProd, RandomUniformLike

#[test]
fn a41_reduce_prod_forms() {
    // axes as an input (opset 18 and later), keepdims 1
    let a = run1("ReduceProd", 18, &[], &[fo(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), io(&[1], &[1])]).unwrap();
    assert_eq!(a.shape, vec![2, 1]);
    assert_eq!(fv(&a), vec![6.0, 120.0]);
    // all axes, keepdims 0: a scalar (the form the Canora graph uses on a shape)
    let s = run1("ReduceProd", 18, &[A::I("keepdims", 0)], &[io(&[3], &[2, 3, 4])]).unwrap();
    assert_eq!(s.shape, Vec::<usize>::new());
    assert_eq!(iv(&s), vec![24]);
    // axes 0, keepdims 0
    let b = run1("ReduceProd", 18, &[A::I("keepdims", 0)], &[fo(&[2, 3], &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]), io(&[1], &[0])]).unwrap();
    assert_eq!(b.shape, vec![3]);
    assert_eq!(fv(&b), vec![4.0, 10.0, 18.0]);
    // a negative axis, int32
    let c = run1("ReduceProd", 18, &[A::I("keepdims", 0)], &[Some(i32t(&[2, 2], &[1, 2, 3, 4])), io(&[1], &[-1])]).unwrap();
    assert_eq!(c.data, TensorData::I32(vec![2, 12]));
    // the product of nothing is 1
    let e = run1("ReduceProd", 18, &[A::I("keepdims", 0)], &[io(&[0], &[])]).unwrap();
    assert_eq!(iv(&e), vec![1]);
    // noop_with_empty_axes with an empty axes list returns the input
    let n = run1("ReduceProd", 18, &[A::I("noop_with_empty_axes", 1)], &[io(&[2], &[3, 4]), io(&[0], &[])]).unwrap();
    assert_eq!(iv(&n), vec![3, 4]);
    assert!(run1("ReduceProd", 18, &[], &[io(&[2], &[3, 4]), io(&[1], &[1])]).is_err(), "axis outside the rank");
}

#[test]
fn a41_random_uniform_like_range_type_and_seed() {
    let x = fo(&[4000], &vec![0.0; 4000]);
    let a = run_op_seed("RandomUniformLike", 22, &[A::I("dtype", 1)], &[x.clone()], 1, 5).unwrap().remove(0);
    let v = fv(&a);
    assert_eq!(a.shape, vec![4000]);
    assert!(v.iter().all(|&u| (0.0..1.0).contains(&u)));
    let mean: f32 = v.iter().sum::<f32>() / 4000.0;
    assert!((mean - 0.5).abs() < 0.03, "mean {mean}");
    assert!(v.iter().cloned().fold(0.0f32, f32::max) > 0.95, "the range is not covered");
    assert!(v.iter().cloned().fold(1.0f32, f32::min) < 0.05, "the range is not covered");
    // the same seed gives the same bytes, another seed does not
    let b = run_op_seed("RandomUniformLike", 22, &[A::I("dtype", 1)], &[x.clone()], 1, 5).unwrap().remove(0);
    assert_eq!(fv(&b), v);
    let c = run_op_seed("RandomUniformLike", 22, &[A::I("dtype", 1)], &[x.clone()], 1, 6).unwrap().remove(0);
    assert_ne!(fv(&c), v);
    // low and high
    let d = run_op_seed("RandomUniformLike", 22, &[A::I("dtype", 1), A::F("low", -2.0), A::F("high", 4.0)], &[x.clone()], 1, 5).unwrap().remove(0);
    let dv = fv(&d);
    assert!(dv.iter().all(|&u| (-2.0..4.0).contains(&u)));
    assert!(dv.iter().cloned().fold(-2.0f32, f32::max) > 3.5);
    // float16 output, and the default type follows the input
    let h = run_op_seed("RandomUniformLike", 22, &[A::I("dtype", 10)], &[x], 1, 5).unwrap().remove(0);
    assert!(is_f16(&h));
    assert!(hv(&h).iter().all(|&u| (0.0..=1.0).contains(&u)));
    let hd = run_op_seed("RandomUniformLike", 22, &[], &[f16o(&[8], &[0.0; 8])], 1, 5).unwrap().remove(0);
    assert!(is_f16(&hd));
    // another type is refused
    assert!(run_op_seed("RandomUniformLike", 22, &[A::I("dtype", 7)], &[fo(&[2], &[0.0; 2])], 1, 5).is_err());
}

#[test]
fn a41_random_normal_like_float16() {
    let x = f16o(&[2000], &vec![0.0; 2000]);
    let a = run_op_seed("RandomNormalLike", 22, &[A::I("dtype", 10)], &[x.clone()], 1, 3).unwrap().remove(0);
    assert!(is_f16(&a));
    let v = hv(&a);
    let mean: f32 = v.iter().sum::<f32>() / 2000.0;
    let var: f32 = v.iter().map(|&u| (u - mean) * (u - mean)).sum::<f32>() / 2000.0;
    assert!(mean.abs() < 0.1 && (var - 1.0).abs() < 0.15, "mean {mean} var {var}");
    // the float32 output of the old test is unchanged
    let f = run_op_seed("RandomNormalLike", 22, &[A::I("dtype", 1)], &[fo(&[4], &[0.0; 4])], 1, 3).unwrap().remove(0);
    assert_eq!(f.data.clone(), TensorData::F32(fv(&f)));
    // a float16 input without dtype gives float16
    let d = run_op_seed("RandomNormalLike", 22, &[], &[x], 1, 3).unwrap().remove(0);
    assert!(is_f16(&d));
    assert!(run_op_seed("RandomNormalLike", 22, &[A::I("dtype", 6)], &[fo(&[2], &[0.0; 2])], 1, 3).is_err());
}

// ------------------------------------------------------------------------------------------------ Pad edge, Resize linear

#[test]
fn a41_pad_edge_repeats_the_border() {
    let p = run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[3], &[1.0, 2.0, 3.0]), io(&[2], &[2, 1])]).unwrap();
    assert_eq!(fv(&p), vec![1.0, 1.0, 1.0, 2.0, 3.0, 3.0]);
    let p3 = run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[1, 1, 3], &[1.0, 2.0, 3.0]), io(&[6], &[0, 0, 1, 0, 0, 2])]).unwrap();
    assert_eq!(p3.shape, vec![1, 1, 6]);
    assert_eq!(fv(&p3), vec![1.0, 1.0, 2.0, 3.0, 3.0, 3.0]);
    // two dimensions: the corners repeat too
    let p2 = run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[2, 2], &[1.0, 2.0, 3.0, 4.0]), io(&[4], &[1, 0, 0, 1])]).unwrap();
    assert_eq!(p2.shape, vec![3, 3]);
    assert_eq!(fv(&p2), vec![1.0, 2.0, 2.0, 1.0, 2.0, 2.0, 3.0, 4.0, 4.0]);
    // a negative pad crops
    let crop = run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[3], &[1.0, 2.0, 3.0]), io(&[2], &[-1, 0])]).unwrap();
    assert_eq!(fv(&crop), vec![2.0, 3.0]);
    // a pad longer than the input keeps repeating the border
    let long = run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[2], &[5.0, 6.0]), io(&[2], &[4, 4])]).unwrap();
    assert_eq!(fv(&long), vec![5.0, 5.0, 5.0, 5.0, 5.0, 6.0, 6.0, 6.0, 6.0, 6.0]);
    // the reflect mode keeps working
    let r = run1("Pad", 18, &[A::S("mode", "reflect")], &[fo(&[3], &[1.0, 2.0, 3.0]), io(&[2], &[1, 1])]).unwrap();
    assert_eq!(fv(&r), vec![2.0, 1.0, 2.0, 3.0, 2.0]);
}

#[test]
fn a41_pad_edge_refuses_bad_inputs() {
    assert!(run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[3], &[1.0, 2.0, 3.0]), io(&[3], &[1, 1, 1])]).is_err(), "pads of the wrong length");
    assert!(run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[3], &[1.0, 2.0, 3.0]), io(&[2], &[-2, -2])]).is_err(), "crops the whole axis");
    assert!(run1("Pad", 18, &[A::S("mode", "edge")], &[fo(&[0], &[]), io(&[2], &[1, 1])]).is_err(), "nothing to repeat");
    assert!(run1("Pad", 18, &[A::S("mode", "wrap")], &[fo(&[3], &[1.0, 2.0, 3.0]), io(&[2], &[1, 1])]).is_err(), "an unknown mode");
}

fn resize_linear(x: Tensor, scales: &[f32], coord: &'static str) -> Result<Tensor, String> {
    let sc = f32t(&[scales.len()], scales);
    run1("Resize", 18, &[A::S("mode", "linear"), A::S("coordinate_transformation_mode", coord)], &[Some(x), None, Some(sc)])
}

#[test]
fn a41_resize_linear_half_pixel_doubles_a_signal() {
    let got = resize_linear(f32t(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]), &[1.0, 1.0, 2.0], "half_pixel").unwrap();
    assert_eq!(got.shape, vec![1, 1, 8]);
    assert!(close(&fv(&got), &[1.0, 1.25, 1.75, 2.25, 2.75, 3.25, 3.75, 4.0], 1e-6), "{:?}", fv(&got));
}

#[test]
fn a41_resize_linear_asymmetric_and_align_corners() {
    let x = f32t(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let asym = resize_linear(x.clone(), &[1.0, 1.0, 2.0], "asymmetric").unwrap();
    assert!(close(&fv(&asym), &[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.0], 1e-6), "{:?}", fv(&asym));
    // align_corners with a size: 4 -> 7 puts the samples on half steps
    let sizes = run1(
        "Resize",
        18,
        &[A::S("mode", "linear"), A::S("coordinate_transformation_mode", "align_corners")],
        &[Some(x.clone()), None, None, io(&[3], &[1, 1, 7])],
    )
    .unwrap();
    assert!(close(&fv(&sizes), &[1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0], 1e-6), "{:?}", fv(&sizes));
    // the same size keeps the data
    let same = resize_linear(x, &[1.0, 1.0, 1.0], "half_pixel").unwrap();
    assert_eq!(fv(&same), vec![1.0, 2.0, 3.0, 4.0]);
}

#[test]
fn a41_resize_linear_two_dimensions_and_refusals() {
    let got = resize_linear(f32t(&[1, 1, 2, 2], &[0.0, 10.0, 20.0, 30.0]), &[1.0, 1.0, 2.0, 2.0], "half_pixel").unwrap();
    assert_eq!(got.shape, vec![1, 1, 4, 4]);
    let w = [0.0f32, 0.25, 0.75, 1.0];
    let mut want = Vec::new();
    for r in 0..4 {
        for c in 0..4 {
            want.push(10.0 * w[c] + 20.0 * w[r]);
        }
    }
    assert!(close(&fv(&got), &want, 1e-4), "{:?}", fv(&got));
    let x = f32t(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let sc = f32t(&[3], &[1.0, 1.0, 2.0]);
    assert!(run1("Resize", 18, &[A::S("mode", "cubic")], &[Some(x.clone()), None, Some(sc.clone())]).is_err());
    assert!(run1("Resize", 18, &[A::S("mode", "linear"), A::I("antialias", 1)], &[Some(x.clone()), None, Some(sc.clone())]).is_err());
    assert!(run1("Resize", 18, &[A::S("mode", "linear"), A::S("coordinate_transformation_mode", "tf_crop_and_resize")], &[Some(x.clone()), None, Some(sc)]).is_err());
    assert!(run1("Resize", 18, &[A::S("mode", "linear")], &[Some(x), None, None, None]).is_err(), "neither scales nor sizes");
}

// ------------------------------------------------------------------------------------------------ sequences

#[test]
fn a41_split_to_sequence_each_entry() {
    let bytes = Mb::new(17)
        .input("x", 7, &[3])
        .node("SplitToSequence", &["x"], &["s"], &[A::I("axis", 0)])
        .node("ConcatFromSequence", &["s"], &["flat"], &[A::I("axis", 0)])
        .node("ConcatFromSequence", &["s"], &["col"], &[A::I("axis", 0), A::I("new_axis", 1)])
        .init("two", &i64t(&[], &[1]))
        .node("SequenceAt", &["s", "two"], &["mid"], &[])
        .output("flat")
        .output("col")
        .output("mid")
        .build();
    let res = run_bytes(&bytes, &[("x", i64t(&[3], &[10, 20, 30]))]).unwrap();
    // with keepdims (the default) each piece is [1]: joining along axis 0 gives [3], stacking gives [3, 1]
    assert_eq!(out(&res, "flat").shape, vec![3]);
    assert_eq!(iv(&out(&res, "flat")), vec![10, 20, 30]);
    assert_eq!(out(&res, "col").shape, vec![3, 1]);
    assert_eq!(out(&res, "mid").shape, vec![1]);
    assert_eq!(iv(&out(&res, "mid")), vec![20]);
}

#[test]
fn a41_split_to_sequence_without_keepdims_drops_the_axis() {
    let bytes = Mb::new(17)
        .input("x", 7, &[3])
        .node("SplitToSequence", &["x"], &["s"], &[A::I("axis", 0), A::I("keepdims", 0)])
        .init("zero", &i64t(&[], &[0]))
        .node("SequenceAt", &["s", "zero"], &["first"], &[])
        .node("ConcatFromSequence", &["s"], &["stack"], &[A::I("axis", 0), A::I("new_axis", 1)])
        .output("first")
        .output("stack")
        .build();
    let res = run_bytes(&bytes, &[("x", i64t(&[3], &[10, 20, 30]))]).unwrap();
    assert_eq!(out(&res, "first").shape, Vec::<usize>::new());
    assert_eq!(iv(&out(&res, "first")), vec![10]);
    assert_eq!(out(&res, "stack").shape, vec![3]);
    assert_eq!(iv(&out(&res, "stack")), vec![10, 20, 30]);
}

fn split_model(split: Option<Tensor>, axis: i64) -> Vec<u8> {
    let mut mb = Mb::new(17).input("x", 1, &[5, 2]);
    let ins: Vec<&str> = match split {
        Some(s) => {
            mb = mb.init("sp", &s);
            vec!["x", "sp"]
        }
        None => vec!["x"],
    };
    let a = [A::I("axis", axis)];
    mb.node("SplitToSequence", &ins, &["s"], &a)
        .init("i0", &i64t(&[], &[0]))
        .init("i1", &i64t(&[], &[1]))
        .init("i2", &i64t(&[], &[2]))
        .node("SequenceAt", &["s", "i0"], &["p0"], &[])
        .node("SequenceAt", &["s", "i1"], &["p1"], &[])
        .output("p0")
        .output("p1")
        .build()
}

#[test]
fn a41_split_to_sequence_by_lengths_and_by_chunk() {
    let x = f32t(&[5, 2], &(0..10).map(|v| v as f32).collect::<Vec<_>>());
    // explicit lengths 2 and 3
    let res = run_bytes(&split_model(Some(i64t(&[2], &[2, 3])), 0), &[("x", x.clone())]).unwrap();
    assert_eq!(out(&res, "p0").shape, vec![2, 2]);
    assert_eq!(fv(&out(&res, "p0")), vec![0.0, 1.0, 2.0, 3.0]);
    assert_eq!(out(&res, "p1").shape, vec![3, 2]);
    assert_eq!(fv(&out(&res, "p1")), vec![4.0, 5.0, 6.0, 7.0, 8.0, 9.0]);
    // a scalar length 2 on 5 entries: pieces 2, 2 and a short last one of 1
    let model = Mb::new(17)
        .input("x", 1, &[5, 2])
        .init("sp", &i64t(&[], &[2]))
        .init("i2", &i64t(&[], &[2]))
        .init("im1", &i64t(&[], &[-1]))
        .node("SplitToSequence", &["x", "sp"], &["s"], &[A::I("axis", 0)])
        .node("SequenceAt", &["s", "i2"], &["last"], &[])
        .node("SequenceAt", &["s", "im1"], &["last2"], &[])
        .output("last")
        .output("last2")
        .build();
    let r2 = run_bytes(&model, &[("x", x.clone())]).unwrap();
    assert_eq!(out(&r2, "last").shape, vec![1, 2]);
    assert_eq!(fv(&out(&r2, "last")), vec![8.0, 9.0]);
    assert_eq!(fv(&out(&r2, "last2")), vec![8.0, 9.0]);
    // along axis 1 (negative), pieces of one column each
    let r3 = run_bytes(&split_model(None, -1), &[("x", x.clone())]).unwrap();
    assert_eq!(out(&r3, "p0").shape, vec![5, 1]);
    assert_eq!(fv(&out(&r3, "p1")), vec![1.0, 3.0, 5.0, 7.0, 9.0]);
    // errors: the lengths do not add up, a zero chunk, a negative length
    assert!(run_bytes(&split_model(Some(i64t(&[2], &[2, 2])), 0), &[("x", x.clone())]).is_err());
    assert!(run_bytes(&split_model(Some(i64t(&[], &[0])), 0), &[("x", x.clone())]).is_err());
    assert!(run_bytes(&split_model(Some(i64t(&[2], &[-1, 6])), 0), &[("x", x.clone())]).is_err());
    assert!(run_bytes(&split_model(None, 2), &[("x", x)]).is_err());
}

#[test]
fn a41_sequence_at_and_insert() {
    // insert three tensors at the end, at the front and before the last one
    let bytes = Mb::new(17)
        .input("a", 7, &[1])
        .input("b", 7, &[1])
        .input("c", 7, &[1])
        .init("zero", &i64t(&[], &[0]))
        .init("m1", &i64t(&[], &[-1]))
        .init("m2", &i64t(&[], &[-2]))
        .node("SequenceEmpty", &[], &["e"], &[A::I("dtype", 7)])
        .node("SequenceInsert", &["e", "a"], &["s1"], &[])
        .node("SequenceInsert", &["s1", "b", "zero"], &["s2"], &[])
        .node("SequenceInsert", &["s2", "c", "m1"], &["s3"], &[])
        .node("ConcatFromSequence", &["s3"], &["all"], &[A::I("axis", 0)])
        .node("SequenceAt", &["s3", "m1"], &["lastone"], &[])
        .node("SequenceAt", &["s3", "m2"], &["second_last"], &[])
        .output("all")
        .output("lastone")
        .output("second_last")
        .build();
    let res = run_bytes(&bytes, &[("a", i64t(&[1], &[1])), ("b", i64t(&[1], &[2])), ("c", i64t(&[1], &[3]))]).unwrap();
    // [a] -> [b, a] -> insert c at -1 (before the last element): [b, c, a]
    assert_eq!(iv(&out(&res, "all")), vec![2, 3, 1]);
    assert_eq!(iv(&out(&res, "lastone")), vec![1]);
    assert_eq!(iv(&out(&res, "second_last")), vec![3]);
}

#[test]
fn a41_sequence_operators_refuse_bad_inputs() {
    let base = |extra: &dyn Fn(Mb) -> Mb| -> Result<Vec<(String, Tensor)>, String> {
        let mb = Mb::new(17).input("a", 7, &[1]).input("f", 1, &[1]).init("p5", &i64t(&[], &[5])).init("zero", &i64t(&[], &[0]));
        let bytes = extra(mb).build();
        run_bytes(&bytes, &[("a", i64t(&[1], &[1])), ("f", f32t(&[1], &[1.0]))])
    };
    // a position outside the sequence
    assert!(base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).node("SequenceInsert", &["e", "a"], &["s"], &[]).node("SequenceAt", &["s", "p5"], &["y"], &[]).output("y")).is_err());
    // SequenceAt on an empty sequence
    assert!(base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).node("SequenceAt", &["e", "zero"], &["y"], &[]).output("y")).is_err());
    // an insert position outside 0..=len
    assert!(base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).node("SequenceInsert", &["e", "a", "p5"], &["s"], &[]).node("ConcatFromSequence", &["s"], &["y"], &[A::I("axis", 0)]).output("y")).is_err());
    // a tensor of another type than the sequence holds
    assert!(base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).node("SequenceInsert", &["e", "a"], &["s"], &[]).node("SequenceInsert", &["s", "f"], &["s2"], &[]).node("SequenceAt", &["s2", "zero"], &["y"], &[]).output("y")).is_err());
    // an empty sequence cannot be joined
    assert!(base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).node("ConcatFromSequence", &["e"], &["y"], &[A::I("axis", 0)]).output("y")).is_err());
    // a sequence where a tensor is needed, and a tensor where a sequence is needed
    assert!(base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).node("Add", &["e", "a"], &["y"], &[]).output("y")).is_err());
    assert!(base(&|m| m.node("SequenceAt", &["a", "zero"], &["y"], &[]).output("y")).is_err());
    // a sequence cannot be a graph output
    let e = base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).output("e")).err().unwrap();
    assert!(e.contains("sequence"), "{e}");
    // an axis outside the rank when stacking
    assert!(base(&|m| m.node("SequenceEmpty", &[], &["e"], &[]).node("SequenceInsert", &["e", "a"], &["s"], &[]).node("ConcatFromSequence", &["s"], &["y"], &[A::I("axis", 5), A::I("new_axis", 1)]).output("y")).is_err());
}

#[test]
fn a41_concat_from_sequence_joins_and_stacks_matrices() {
    let bytes = Mb::new(17)
        .input("m", 1, &[2, 2])
        .init("ones", &i64t(&[2], &[1, 1]))
        .node("SplitToSequence", &["m", "ones"], &["rows"], &[A::I("axis", 0)])
        .node("ConcatFromSequence", &["rows"], &["joined"], &[A::I("axis", 1)])
        .node("ConcatFromSequence", &["rows"], &["stacked"], &[A::I("axis", 0), A::I("new_axis", 1)])
        .node("ConcatFromSequence", &["rows"], &["stacked_last"], &[A::I("axis", -1), A::I("new_axis", 1)])
        .output("joined")
        .output("stacked")
        .output("stacked_last")
        .build();
    let res = run_bytes(&bytes, &[("m", f32t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]))]).unwrap();
    // rows [1,2] and [3,4] (each [1,2]) joined along axis 1: [1,2,3,4] as [1,4]
    assert_eq!(out(&res, "joined").shape, vec![1, 4]);
    assert_eq!(fv(&out(&res, "joined")), vec![1.0, 2.0, 3.0, 4.0]);
    // stacked along a new axis 0: [2, 1, 2]
    assert_eq!(out(&res, "stacked").shape, vec![2, 1, 2]);
    assert_eq!(fv(&out(&res, "stacked")), vec![1.0, 2.0, 3.0, 4.0]);
    // stacked along the new last axis: [1, 2, 2], the pieces interleave
    assert_eq!(out(&res, "stacked_last").shape, vec![1, 2, 2]);
    assert_eq!(fv(&out(&res, "stacked_last")), vec![1.0, 3.0, 2.0, 4.0]);
}

// ------------------------------------------------------------------------------------------------ If

fn if_model(then_body: Vec<u8>, else_body: Vec<u8>) -> Vec<u8> {
    Mb::new(17)
        .input("c", 9, &[1])
        .input("x", 1, &[2])
        .init("one", &f32t(&[1], &[1.0]))
        .init("two", &f32t(&[1], &[2.0]))
        .node("If", &["c"], &["y"], &[A::G("then_branch", then_body), A::G("else_branch", else_body)])
        .output("y")
        .build()
}

fn add_one_branch() -> Vec<u8> {
    subgraph(&[nd("Add", &["x", "one"], &["t"])], &[], &[], &["t"])
}

fn double_branch() -> Vec<u8> {
    subgraph(&[nd("Mul", &["x", "two"], &["e"])], &[], &[], &["e"])
}

#[test]
fn a41_if_takes_the_branch_of_the_condition() {
    let bytes = if_model(add_one_branch(), double_branch());
    let x = f32t(&[2], &[3.0, 4.0]);
    let yes = run_bytes(&bytes, &[("c", boolt(&[1], &[true])), ("x", x.clone())]).unwrap();
    assert_eq!(fv(&out(&yes, "y")), vec![4.0, 5.0]);
    let no = run_bytes(&bytes, &[("c", boolt(&[1], &[false])), ("x", x)]).unwrap();
    assert_eq!(fv(&out(&no, "y")), vec![6.0, 8.0]);
}

#[test]
fn a41_if_reads_outer_values_and_its_own_initializers() {
    // the branch uses an initializer of its own and a value of the enclosing graph
    let own = subgraph(&[nd("Add", &["x", "k"], &["t"])], &[("k", f32t(&[1], &[100.0]))], &[], &["t"]);
    let bytes = if_model(own, double_branch());
    let res = run_bytes(&bytes, &[("c", boolt(&[1], &[true])), ("x", f32t(&[2], &[1.0, 2.0]))]).unwrap();
    assert_eq!(fv(&out(&res, "y")), vec![101.0, 102.0]);
}

#[test]
fn a41_if_branch_may_return_an_outer_value_untouched() {
    let pass = subgraph(&[], &[], &[], &["x"]);
    let bytes = if_model(pass, double_branch());
    let res = run_bytes(&bytes, &[("c", boolt(&[1], &[true])), ("x", f32t(&[2], &[7.0, 8.0]))]).unwrap();
    assert_eq!(fv(&out(&res, "y")), vec![7.0, 8.0]);
}

#[test]
fn a41_if_outer_value_made_later_in_the_file() {
    // the node that makes `k` is listed AFTER the If that reads it inside a branch: the order of execution must follow the dependency
    let then_body = subgraph(&[nd("Add", &["x", "k"], &["t"])], &[], &[], &["t"]);
    let bytes = Mb::new(17)
        .input("c", 9, &[1])
        .input("x", 1, &[2])
        .init("ten", &f32t(&[1], &[10.0]))
        .node("If", &["c"], &["y"], &[A::G("then_branch", then_body), A::G("else_branch", double_branch())])
        .node("Mul", &["ten", "ten"], &["k"], &[])
        .init("two", &f32t(&[1], &[2.0]))
        .output("y")
        .build();
    let res = run_bytes(&bytes, &[("c", boolt(&[1], &[true])), ("x", f32t(&[2], &[1.0, 2.0]))]).unwrap();
    assert_eq!(fv(&out(&res, "y")), vec![101.0, 102.0]);
}

#[test]
fn a41_if_refuses_bad_conditions_and_structures() {
    let bytes = if_model(add_one_branch(), double_branch());
    let x = f32t(&[2], &[3.0, 4.0]);
    let dynamic_c = Mb::new(17)
        .input("c", 9, &[-1])
        .input("x", 1, &[2])
        .init("one", &f32t(&[1], &[1.0]))
        .init("two", &f32t(&[1], &[2.0]))
        .node("If", &["c"], &["y"], &[A::G("then_branch", add_one_branch()), A::G("else_branch", double_branch())])
        .output("y")
        .build();
    let e = run_bytes(&dynamic_c, &[("c", boolt(&[2], &[true, false])), ("x", x.clone())]).err().unwrap();
    assert!(e.contains("one value"), "two values: {e}");
    assert!(run_bytes(&bytes, &[("c", boolt(&[2], &[true, false])), ("x", x.clone())]).is_err(), "the declared shape is checked too");
    // an int64 condition is refused (the input check catches the type first, so write a model that makes one)
    let int_cond = Mb::new(17)
        .input("c", 7, &[1])
        .input("x", 1, &[2])
        .init("one", &f32t(&[1], &[1.0]))
        .init("two", &f32t(&[1], &[2.0]))
        .node("If", &["c"], &["y"], &[A::G("then_branch", add_one_branch()), A::G("else_branch", double_branch())])
        .output("y")
        .build();
    assert!(run_bytes(&int_cond, &[("c", i64t(&[1], &[1])), ("x", x)]).is_err());
    // a missing branch is refused when the model loads
    let one_branch = Mb::new(17)
        .input("c", 9, &[1])
        .input("x", 1, &[2])
        .init("one", &f32t(&[1], &[1.0]))
        .node("If", &["c"], &["y"], &[A::G("then_branch", add_one_branch())])
        .output("y")
        .build();
    let e = Session::from_bytes(&one_branch).err().unwrap();
    assert!(e.contains("If"), "{e}");
    // an unsupported operator inside a branch is listed like any other
    let bad = subgraph(&[nd("Foo", &["x"], &["t"])], &[], &[], &["t"]);
    let e2 = Session::from_bytes(&if_model(bad, double_branch())).err().unwrap();
    assert!(e2.contains("Foo"), "{e2}");
    // a value that does not exist anywhere
    let ghost = subgraph(&[nd("Add", &["x", "nowhere"], &["t"])], &[], &[], &["t"]);
    let e3 = Session::from_bytes(&if_model(ghost, double_branch())).err().unwrap();
    assert!(e3.contains("nowhere"), "{e3}");
    // a branch that gives fewer outputs than the node declares
    let two_out = Mb::new(17)
        .input("c", 9, &[1])
        .input("x", 1, &[2])
        .init("one", &f32t(&[1], &[1.0]))
        .init("two", &f32t(&[1], &[2.0]))
        .node("If", &["c"], &["y", "z"], &[A::G("then_branch", add_one_branch()), A::G("else_branch", double_branch())])
        .output("y")
        .output("z")
        .build();
    assert!(run_bytes(&two_out, &[("c", boolt(&[1], &[true])), ("x", f32t(&[2], &[1.0, 1.0]))]).is_err());
}

// ------------------------------------------------------------------------------------------------ Loop

fn loop_sum_model() -> Vec<u8> {
    let body = subgraph(&[nd("Add", &["acc", "it"], &["acc2"]), nd("Identity", &["cin"], &["cout"])], &[], &[("it", 7), ("cin", 9), ("acc", 7)], &["cout", "acc2"]);
    Mb::new(17)
        .input("m", 7, &[])
        .input("acc0", 7, &[1])
        .node("Loop", &["m", "", "acc0"], &["acc_out"], &[A::G("body", body)])
        .output("acc_out")
        .build()
}

#[test]
fn a41_loop_counted_runs_exactly_m_trips() {
    let bytes = loop_sum_model();
    // 0 + 0 + 1 + 2 + 3 + 4
    let res = run_bytes(&bytes, &[("m", i64t(&[], &[5])), ("acc0", i64t(&[1], &[0]))]).unwrap();
    assert_eq!(iv(&out(&res, "acc_out")), vec![10]);
    // a start value is carried through
    let res2 = run_bytes(&bytes, &[("m", i64t(&[], &[3])), ("acc0", i64t(&[1], &[100]))]).unwrap();
    assert_eq!(iv(&out(&res2, "acc_out")), vec![103]);
    // one trip
    let res3 = run_bytes(&bytes, &[("m", i64t(&[], &[1])), ("acc0", i64t(&[1], &[7]))]).unwrap();
    assert_eq!(iv(&out(&res3, "acc_out")), vec![7]);
    // no trip: the initial value comes back
    let res4 = run_bytes(&bytes, &[("m", i64t(&[], &[0])), ("acc0", i64t(&[1], &[7]))]).unwrap();
    assert_eq!(iv(&out(&res4, "acc_out")), vec![7]);
}

#[test]
fn a41_loop_ended_by_the_condition() {
    // no trip count: the loop runs while the body says so (and it reads `limit` from the enclosing graph)
    let body = subgraph(
        &[nd("Add", &["acc", "one"], &["acc2"]), nd("Less", &["acc2", "limit"], &["cout"]), nd("Identity", &["acc2"], &["scan"])],
        &[],
        &[("it", 7), ("cin", 9), ("acc", 7)],
        &["cout", "acc2", "scan"],
    );
    let bytes = Mb::new(17)
        .input("acc0", 7, &[1])
        .init("one", &i64t(&[1], &[1]))
        .init("limit", &i64t(&[1], &[4]))
        .init("go", &boolt(&[], &[true]))
        .node("Loop", &["", "go", "acc0"], &["acc_out", "seen"], &[A::G("body", body)])
        .output("acc_out")
        .output("seen")
        .build();
    let res = run_bytes(&bytes, &[("acc0", i64t(&[1], &[0]))]).unwrap();
    assert_eq!(iv(&out(&res, "acc_out")), vec![4]);
    let seen = out(&res, "seen");
    assert_eq!(seen.shape, vec![4, 1]);
    assert_eq!(iv(&seen), vec![1, 2, 3, 4]);
    // a false start condition runs nothing
    let off = Mb::new(17)
        .input("acc0", 7, &[1])
        .init("one", &i64t(&[1], &[1]))
        .init("limit", &i64t(&[1], &[4]))
        .init("go", &boolt(&[], &[false]))
        .node("Loop", &["", "go", "acc0"], &["acc_out", "seen"], &[A::G("body", subgraph(
            &[nd("Add", &["acc", "one"], &["acc2"]), nd("Less", &["acc2", "limit"], &["cout"]), nd("Identity", &["acc2"], &["scan"])],
            &[],
            &[("it", 7), ("cin", 9), ("acc", 7)],
            &["cout", "acc2", "scan"],
        ))])
        .output("acc_out")
        .output("seen")
        .build();
    let r2 = run_bytes(&off, &[("acc0", i64t(&[1], &[5]))]).unwrap();
    assert_eq!(iv(&out(&r2, "acc_out")), vec![5]);
    assert_eq!(out(&r2, "seen").shape, vec![0]);
}

#[test]
fn a41_loop_trip_count_and_condition_together() {
    // the trip count would allow 100 trips, the condition stops after the trip that makes acc2 = 5
    let body = subgraph(
        &[nd("Add", &["acc", "one"], &["acc2"]), nd("Less", &["acc2", "five"], &["cout"])],
        &[],
        &[("it", 7), ("cin", 9), ("acc", 7)],
        &["cout", "acc2"],
    );
    let bytes = Mb::new(17)
        .input("acc0", 7, &[1])
        .init("m", &i64t(&[], &[100]))
        .init("one", &i64t(&[1], &[1]))
        .init("five", &i64t(&[1], &[5]))
        .node("Loop", &["m", "", "acc0"], &["acc_out"], &[A::G("body", body)])
        .output("acc_out")
        .build();
    let res = run_bytes(&bytes, &[("acc0", i64t(&[1], &[0]))]).unwrap();
    assert_eq!(iv(&out(&res, "acc_out")), vec![5]);
    // and the other way round: the trip count ends it first
    let res2 = run_bytes(&bytes, &[("acc0", i64t(&[1], &[-1000]))]).unwrap();
    assert_eq!(iv(&out(&res2, "acc_out")), vec![-900]);
}

#[test]
fn a41_loop_carried_values_and_scan_outputs() {
    let body = subgraph(
        &[nd("Add", &["a", "one"], &["a2"]), nd("Mul", &["b", "two"], &["b2"]), nd("Mul", &["a2", "b2"], &["s"]), nd("Identity", &["cin"], &["cout"])],
        &[],
        &[("it", 7), ("cin", 9), ("a", 7), ("b", 7)],
        &["cout", "a2", "b2", "s"],
    );
    let bytes = Mb::new(17)
        .input("m", 7, &[])
        .input("a0", 7, &[])
        .input("b0", 7, &[])
        .init("one", &i64t(&[], &[1]))
        .init("two", &i64t(&[], &[2]))
        .node("Loop", &["m", "", "a0", "b0"], &["a_out", "b_out", "scan"], &[A::G("body", body)])
        .output("a_out")
        .output("b_out")
        .output("scan")
        .build();
    let res = run_bytes(&bytes, &[("m", i64t(&[], &[4])), ("a0", i64t(&[], &[0])), ("b0", i64t(&[], &[1]))]).unwrap();
    assert_eq!(iv(&out(&res, "a_out")), vec![4]);
    assert_eq!(iv(&out(&res, "b_out")), vec![16]);
    // the scan output stacks one scalar per trip along a new axis 0, in the order of the trips: 1*2, 2*4, 3*8, 4*16
    assert_eq!(out(&res, "scan").shape, vec![4]);
    assert_eq!(iv(&out(&res, "scan")), vec![2, 8, 24, 64]);
    // no trip: the carried values come back and the scan output is empty
    let none = run_bytes(&bytes, &[("m", i64t(&[], &[0])), ("a0", i64t(&[], &[9])), ("b0", i64t(&[], &[3]))]).unwrap();
    assert_eq!(iv(&out(&none, "a_out")), vec![9]);
    assert_eq!(iv(&out(&none, "b_out")), vec![3]);
    assert_eq!(out(&none, "scan").shape, vec![0]);
}

#[test]
fn a41_loop_counted_gives_the_iteration_number_and_the_condition_to_the_body() {
    // the body returns the iteration number it saw in a scan output and the condition it received in another
    let body = subgraph(
        &[nd("Identity", &["it"], &["seen_it"]), nd("Identity", &["cin"], &["seen_c"]), nd("Identity", &["cin"], &["cout"])],
        &[],
        &[("it", 7), ("cin", 9)],
        &["cout", "seen_it", "seen_c"],
    );
    let bytes = Mb::new(17)
        .init("m", &i64t(&[], &[3]))
        .init("go", &boolt(&[], &[true]))
        .node("Loop", &["m", "go"], &["its", "cs"], &[A::G("body", body)])
        .output("its")
        .output("cs")
        .build();
    let res = run_bytes(&bytes, &[]).unwrap();
    assert_eq!(iv(&out(&res, "its")), vec![0, 1, 2]);
    assert_eq!(bv(&out(&res, "cs")), vec![true, true, true]);
}

#[test]
fn a41_loop_limits_and_bad_bodies() {
    let bytes = loop_sum_model();
    let acc = ("acc0", i64t(&[1], &[0]));
    // a trip count above 1,000,000 is refused before anything runs; a negative one too
    let e = run_bytes(&bytes, &[("m", i64t(&[], &[1_000_001])), acc.clone()]).err().unwrap();
    assert!(e.contains("1000000"), "{e}");
    assert!(run_bytes(&bytes, &[("m", i64t(&[], &[-1])), acc.clone()]).is_err());
    // a loop that never ends (no trip count, the condition stays true) is stopped
    let forever = subgraph(&[nd("Identity", &["cin"], &["cout"])], &[], &[("it", 7), ("cin", 9)], &["cout"]);
    let endless = Mb::new(17).init("go", &boolt(&[], &[true])).node("Loop", &["", "go"], &[], &[A::G("body", forever)]).output("go").build();
    let e2 = run_bytes(&endless, &[]).err().unwrap();
    assert!(e2.contains("1000000"), "{e2}");
    // a Loop without its body is refused when the model loads
    let no_body = Mb::new(17).input("x", 1, &[1]).node("Loop", &["", "", "x"], &["y"], &[]).output("y").build();
    assert!(Session::from_bytes(&no_body).err().unwrap().contains("Loop"));
    // a body with the wrong number of inputs
    let wrong_in = subgraph(&[nd("Identity", &["cin"], &["cout"])], &[], &[("it", 7), ("cin", 9)], &["cout", "cout"]);
    let m1 = Mb::new(17).input("m", 7, &[]).input("a", 7, &[1]).node("Loop", &["m", "", "a"], &["y"], &[A::G("body", wrong_in)]).output("y").build();
    assert!(run_bytes(&m1, &[("m", i64t(&[], &[1])), ("a", i64t(&[1], &[0]))]).is_err());
    // a body with too few outputs
    let few = subgraph(&[nd("Identity", &["cin"], &["cout"])], &[], &[("it", 7), ("cin", 9), ("a", 7)], &["cout"]);
    let m2 = Mb::new(17).input("m", 7, &[]).input("a", 7, &[1]).node("Loop", &["m", "", "a"], &["y"], &[A::G("body", few)]).output("y").build();
    assert!(run_bytes(&m2, &[("m", i64t(&[], &[1])), ("a", i64t(&[1], &[0]))]).is_err());
    // a condition that is not a bool
    let not_bool = subgraph(&[nd("Identity", &["a"], &["c2"]), nd("Identity", &["a"], &["a2"])], &[], &[("it", 7), ("cin", 9), ("a", 7)], &["c2", "a2"]);
    let m3 = Mb::new(17).input("m", 7, &[]).input("a", 7, &[1]).node("Loop", &["m", "", "a"], &["y"], &[A::G("body", not_bool)]).output("y").build();
    assert!(run_bytes(&m3, &[("m", i64t(&[], &[1])), ("a", i64t(&[1], &[0]))]).is_err());
    // an error inside the body says where it happened
    let boom = subgraph(&[nd("Add", &["acc", "cin"], &["acc2"]), nd("Identity", &["cin"], &["cout"])], &[], &[("it", 7), ("cin", 9), ("acc", 7)], &["cout", "acc2"]);
    let m4 = Mb::new(17).input("m", 7, &[]).input("a", 7, &[1]).node("Loop", &["m", "", "a"], &["y"], &[A::G("body", boom)]).output("y").build();
    let e4 = run_bytes(&m4, &[("m", i64t(&[], &[1])), ("a", i64t(&[1], &[0]))]).err().unwrap();
    assert!(e4.contains("Add"), "{e4}");
}

#[test]
fn a41_loop_cancel_flag_stops_a_long_loop() {
    let bytes = loop_sum_model();
    let s = Session::from_bytes(&bytes).unwrap();
    let cancel = AtomicBool::new(true);
    let e = s.run(&[("m", i64t(&[], &[1_000_000])), ("acc0", i64t(&[1], &[0]))], 1, &cancel).err().unwrap();
    assert!(e.contains("cancelled"), "{e}");
}

#[test]
fn a41_loop_carries_a_sequence() {
    // each trip appends the iteration number to a sequence; the sequence is joined at the end
    let body = subgraph(
        &[nd("Unsqueeze", &["it", "ax0"], &["e"]), nd("SequenceInsert", &["seq", "e"], &["seq2"]), nd("Identity", &["cin"], &["cout"])],
        &[],
        &[("it", 7), ("cin", 9), ("seq", 0)],
        &["cout", "seq2"],
    );
    let bytes = Mb::new(17)
        .input("m", 7, &[])
        .init("ax0", &i64t(&[1], &[0]))
        .node("SequenceEmpty", &[], &["s0"], &[A::I("dtype", 7)])
        .node("Loop", &["m", "", "s0"], &["s_out"], &[A::G("body", body)])
        .node("ConcatFromSequence", &["s_out"], &["y"], &[A::I("axis", 0)])
        .output("y")
        .build();
    let res = run_bytes(&bytes, &[("m", i64t(&[], &[4]))]).unwrap();
    assert_eq!(iv(&out(&res, "y")), vec![0, 1, 2, 3]);
}

#[test]
fn a41_loop_body_reads_the_old_sequence_after_inserting() {
    // SequenceInsert makes a new sequence; the old one must stay readable by the node after it
    let body = subgraph(
        &[
            nd("Unsqueeze", &["it", "ax0"], &["e"]),
            nd("SequenceInsert", &["seq", "e"], &["seq2"]),
            nd("SequenceAt", &["seq", "zero"], &["first"]),
            nd("Identity", &["cin"], &["cout"]),
        ],
        &[],
        &[("it", 7), ("cin", 9), ("seq", 0)],
        &["cout", "seq2", "first"],
    );
    let bytes = Mb::new(17)
        .input("base", 7, &[1])
        .init("m", &i64t(&[], &[3]))
        .init("ax0", &i64t(&[1], &[0]))
        .init("zero", &i64t(&[], &[0]))
        .node("SequenceEmpty", &[], &["s00"], &[A::I("dtype", 7)])
        .node("SequenceInsert", &["s00", "base"], &["s0"], &[])
        .node("Loop", &["m", "", "s0"], &["s_out", "firsts"], &[A::G("body", body)])
        .node("ConcatFromSequence", &["s_out"], &["y"], &[A::I("axis", 0)])
        .output("y")
        .output("firsts")
        .build();
    let res = run_bytes(&bytes, &[("base", i64t(&[1], &[7]))]).unwrap();
    assert_eq!(iv(&out(&res, "y")), vec![7, 0, 1, 2]);
    assert_eq!(out(&res, "firsts").shape, vec![3, 1]);
    assert_eq!(iv(&out(&res, "firsts")), vec![7, 7, 7]);
}

#[test]
fn a41_if_inside_a_loop_body_reads_two_levels_out() {
    // trips 0 and 1 add 1, trip 2 adds 10, trip 3 adds 1: the If reads `acc` (the body), `ten` and `one` (the main graph)
    let then_b = subgraph(&[nd("Add", &["acc", "ten"], &["t"])], &[], &[], &["t"]);
    let else_b = subgraph(&[nd("Add", &["acc", "one"], &["e"])], &[], &[], &["e"]);
    let body = subgraph(
        &[
            nd("Equal", &["it", "two"], &["flag1"]),
            nd("Unsqueeze", &["flag1", "ax0"], &["flag"]),
            nda("If", &["flag"], &["acc2"], vec![A::G("then_branch", then_b), A::G("else_branch", else_b)]),
            nd("Identity", &["cin"], &["cout"]),
        ],
        &[],
        &[("it", 7), ("cin", 9), ("acc", 7)],
        &["cout", "acc2"],
    );
    let bytes = Mb::new(17)
        .input("acc0", 7, &[1])
        .init("m", &i64t(&[], &[4]))
        .init("one", &i64t(&[1], &[1]))
        .init("ten", &i64t(&[1], &[10]))
        .init("two", &i64t(&[], &[2]))
        .init("ax0", &i64t(&[1], &[0]))
        .node("Loop", &["m", "", "acc0"], &["acc_out"], &[A::G("body", body)])
        .output("acc_out")
        .build();
    let res = run_bytes(&bytes, &[("acc0", i64t(&[1], &[0]))]).unwrap();
    assert_eq!(iv(&out(&res, "acc_out")), vec![13]);
}

/// The duration expansion (repeat_interleave) as the Canora graph writes it: a Loop over two sequences made by SplitToSequence.
fn repeat_interleave_model() -> Vec<u8> {
    let body = subgraph(
        &[
            nd("SequenceAt", &["dseq", "it"], &["d"]),
            nd("SequenceAt", &["iseq", "it"], &["ix"]),
            nd("Unsqueeze", &["ix", "ax1"], &["ix2"]),
            nda("Concat", &["c1", "d", "empty"], &["shp"], vec![A::I("axis", 0)]),
            nd("Shape", &["shp"], &["shp_shape"]),
            nda("ConstantOfShape", &["shp_shape"], &["ones"], vec![A::T("value", i64t(&[1], &[1]))]),
            nd("Mul", &["ones", "minus1"], &["neg"]),
            nd("Equal", &["shp", "neg"], &["is_neg"]),
            nd("Where", &["is_neg", "ones", "shp"], &["target"]),
            nd("Expand", &["ix2", "target"], &["grid"]),
            nd("Reshape", &["grid", "flat"], &["row"]),
            nd("SequenceInsert", &["acc", "row"], &["acc2"]),
            nd("Identity", &["cin"], &["cout"]),
        ],
        &[],
        &[("it", 7), ("cin", 9), ("acc", 0)],
        &["cout", "acc2"],
    );
    Mb::new(17)
        .input("dur", 7, &[-1])
        .input("idx", 7, &[-1])
        .init("split_ones3", &i64t(&[3], &[1, 1, 1]))
        .init("ax1", &i64t(&[1], &[1]))
        .init("c1", &i64t(&[1], &[1]))
        .init("empty", &i64t(&[0], &[]))
        .init("minus1", &i64t(&[], &[-1]))
        .init("flat", &i64t(&[1], &[-1]))
        .init("go", &boolt(&[], &[true]))
        .init("axis_n", &i64t(&[1], &[0]))
        .node("SplitToSequence", &["dur", "split_ones3"], &["dseq"], &[A::I("axis", 0)])
        .node("SplitToSequence", &["idx", "split_ones3"], &["iseq"], &[A::I("axis", 0)])
        .node("Shape", &["dur"], &["dshape"], &[])
        .node("Loop", &["dshape", "go", "seq0"], &["seq_out"], &[A::G("body", body)])
        .node("SequenceEmpty", &[], &["seq0"], &[A::I("dtype", 7)])
        .node("ConcatFromSequence", &["seq_out"], &["expanded"], &[A::I("axis", 0)])
        .output("expanded")
        .build()
}

#[test]
fn a41_the_duration_expansion_of_the_canora_graph() {
    let bytes = repeat_interleave_model();
    let res = run_bytes(&bytes, &[("dur", i64t(&[3], &[2, 0, 3])), ("idx", i64t(&[3], &[0, 1, 2]))]).unwrap();
    assert_eq!(iv(&out(&res, "expanded")), vec![0, 0, 2, 2, 2]);
    let res2 = run_bytes(&bytes, &[("dur", i64t(&[3], &[1, 1, 1])), ("idx", i64t(&[3], &[5, 6, 7]))]).unwrap();
    assert_eq!(iv(&out(&res2, "expanded")), vec![5, 6, 7]);
    let res3 = run_bytes(&bytes, &[("dur", i64t(&[3], &[0, 4, 0])), ("idx", i64t(&[3], &[9, 8, 7]))]).unwrap();
    assert_eq!(iv(&out(&res3, "expanded")), vec![8, 8, 8, 8]);
}

// ------------------------------------------------------------------------------------------------ nesting, damaged files, aliases

fn leaf(name: &str) -> Vec<u8> {
    subgraph(&[nd("Identity", &["x"], &[name])], &[], &[], &[name])
}

/// A graph with `levels` levels of nesting: each level holds an If whose then-branch is the next level.
fn nested_if(levels: usize) -> Vec<u8> {
    if levels <= 1 {
        return leaf("leaf_out");
    }
    let r = format!("r{levels}");
    let e = format!("e{levels}");
    subgraph(
        &[nda("If", &["c"], &[r.as_str()], vec![A::G("then_branch", nested_if(levels - 1)), A::G("else_branch", leaf(&e))])],
        &[],
        &[],
        &[r.as_str()],
    )
}

fn nested_model(levels: usize) -> Vec<u8> {
    Mb::new(17)
        .input("c", 9, &[1])
        .input("x", 1, &[1])
        .node("If", &["c"], &["y"], &[A::G("then_branch", nested_if(levels)), A::G("else_branch", leaf("main_else"))])
        .output("y")
        .build()
}

#[test]
fn a41_subgraphs_nest_to_depth_eight() {
    // the main If holds level 1; level 8 is the deepest allowed
    let ok = nested_model(8);
    let s = Session::from_bytes(&ok).unwrap();
    let t = s.run(&[("c", boolt(&[1], &[true])), ("x", f32t(&[1], &[3.5]))], 1, &AtomicBool::new(false)).unwrap();
    assert_eq!(fv(&t[0].1), vec![3.5]);
    let f = s.run(&[("c", boolt(&[1], &[false])), ("x", f32t(&[1], &[4.5]))], 1, &AtomicBool::new(false)).unwrap();
    assert_eq!(fv(&f[0].1), vec![4.5]);
    let too_deep = nested_model(9);
    let e = Session::from_bytes(&too_deep).err().unwrap();
    assert!(e.contains("deeper"), "{e}");
}

#[test]
fn a41_a_damaged_model_with_subgraphs_never_panics() {
    let bytes = if_model(add_one_branch(), double_branch());
    assert!(Session::from_bytes(&bytes).is_ok());
    for k in 0..bytes.len() {
        let _ = Session::from_bytes(&bytes[..k]);
    }
    for k in 0..bytes.len() {
        let mut b = bytes.clone();
        b[k] ^= 0xff;
        let _ = Session::from_bytes(&b);
    }
    let loop_bytes = loop_sum_model();
    for k in 0..loop_bytes.len() {
        let mut b = loop_bytes.clone();
        b[k] = b[k].wrapping_add(1);
        if let Ok(s) = Session::from_bytes(&b) {
            let _ = s.run(&[("m", i64t(&[], &[2])), ("acc0", i64t(&[1], &[0]))], 1, &AtomicBool::new(false));
        }
    }
    // a graph attribute declared but missing
    let mut attr = Vec::new();
    put_str(&mut attr, 1, "body");
    put_varint(&mut attr, 20, 5);
    let mut node = Vec::new();
    put_str(&mut node, 2, "y");
    put_str(&mut node, 4, "Loop");
    put_bytes(&mut node, 5, &attr);
    let mut g = Vec::new();
    put_bytes(&mut g, 1, &node);
    let mut m = Vec::new();
    put_bytes(&mut m, 7, &g);
    let mut os = Vec::new();
    put_str(&mut os, 1, "");
    put_varint(&mut os, 2, 17);
    put_bytes(&mut m, 8, &os);
    assert!(Session::from_bytes(&m).is_err());
}

#[test]
fn a41_identity_of_a_weight_is_only_a_name() {
    // a chain of Identity nodes in front of a weight; the result is the same as with the weight itself
    let bytes = Mb::new(17)
        .input("x", 1, &[2])
        .init("w", &f32t(&[2], &[10.0, 20.0]))
        .node("Identity", &["w2"], &["w3"], &[])
        .node("Identity", &["w"], &["w2"], &[])
        .node("Add", &["x", "w3"], &["y"], &[])
        .node("Add", &["x", "w2"], &["z"], &[])
        .output("y")
        .output("z")
        .build();
    let res = run_bytes(&bytes, &[("x", f32t(&[2], &[1.0, 2.0]))]).unwrap();
    assert_eq!(fv(&out(&res, "y")), vec![11.0, 22.0]);
    assert_eq!(fv(&out(&res, "z")), vec![11.0, 22.0]);
}

#[test]
fn a41_identity_of_a_weight_that_is_a_graph_output_is_kept() {
    let bytes = Mb::new(17)
        .input("x", 1, &[2])
        .init("w", &f32t(&[2], &[10.0, 20.0]))
        .node("Identity", &["w"], &["wout"], &[])
        .node("Add", &["x", "wout"], &["y"], &[])
        .output("wout")
        .output("y")
        .build();
    let res = run_bytes(&bytes, &[("x", f32t(&[2], &[1.0, 2.0]))]).unwrap();
    assert_eq!(fv(&out(&res, "wout")), vec![10.0, 20.0]);
    assert_eq!(fv(&out(&res, "y")), vec![11.0, 22.0]);
    // an Identity of an ordinary value is run as before
    let plain = Mb::new(17).input("x", 1, &[2]).node("Identity", &["x"], &["y"], &[]).output("y").build();
    let r2 = run_bytes(&plain, &[("x", f32t(&[2], &[5.0, 6.0]))]).unwrap();
    assert_eq!(fv(&out(&r2, "y")), vec![5.0, 6.0]);
}

#[test]
fn a41_identity_of_a_weight_used_inside_a_branch() {
    // the branch reads the alias by name: the alias must be renamed inside the sub-graph too
    let then_b = subgraph(&[nd("Add", &["x", "alias"], &["t"])], &[], &[], &["t"]);
    let bytes = Mb::new(17)
        .input("c", 9, &[1])
        .input("x", 1, &[2])
        .init("w", &f32t(&[2], &[10.0, 20.0]))
        .node("Identity", &["w"], &["alias"], &[])
        .node("If", &["c"], &["y"], &[A::G("then_branch", then_b), A::G("else_branch", subgraph(&[], &[], &[], &["alias"]))])
        .output("y")
        .build();
    let yes = run_bytes(&bytes, &[("c", boolt(&[1], &[true])), ("x", f32t(&[2], &[1.0, 2.0]))]).unwrap();
    assert_eq!(fv(&out(&yes, "y")), vec![11.0, 22.0]);
    let no = run_bytes(&bytes, &[("c", boolt(&[1], &[false])), ("x", f32t(&[2], &[1.0, 2.0]))]).unwrap();
    assert_eq!(fv(&out(&no, "y")), vec![10.0, 20.0]);
}

// ------------------------------------------------------------------------------------------------ float16 by promotion

#[test]
fn a41_f16_unary_ops_equal_the_float32_result_rounded() {
    let xs = [0.1f32, 0.5, 1.0, 1.7, 2.5, 3.14159, 6.0, 100.0, 0.0001];
    let f = |op: &str, v: f32| -> f32 {
        match op {
            "Sqrt" => v.sqrt(),
            "Exp" => v.exp(),
            "Tanh" => v.tanh(),
            "Sin" => v.sin(),
            "Cos" => v.cos(),
            "Atan" => v.atan(),
            "Floor" => v.floor(),
            "Abs" => v.abs(),
            "Neg" => -v,
            "Reciprocal" => 1.0 / v,
            "Sigmoid" => 1.0 / (1.0 + (-v).exp()),
            "Round" => v.round_ties_even(),
            "Relu" => v.max(0.0),
            _ => panic!("unknown op {op}"),
        }
    };
    for op in ["Sqrt", "Exp", "Tanh", "Sin", "Cos", "Atan", "Floor", "Abs", "Neg", "Reciprocal", "Sigmoid", "Round", "Relu"] {
        let x = f16t(&[xs.len()], &xs);
        let xv = hv(&x);
        let got = run1(op, 17, &[], &[Some(x)]).unwrap();
        assert!(is_f16(&got), "{op} must give float16");
        let want: Vec<u16> = xv.iter().map(|&v| f32_to_f16_bits(f(op, v))).collect();
        assert_eq!(hbits(&got), want, "{op}");
    }
    // a LeakyRelu with an attribute
    let neg = f16t(&[3], &[-2.0, 0.5, -0.1]);
    let lr = run1("LeakyRelu", 16, &[A::F("alpha", 0.1)], &[Some(neg.clone())]).unwrap();
    let want: Vec<u16> = hv(&neg).iter().map(|&v| f32_to_f16_bits(if v < 0.0 { 0.1 * v } else { v })).collect();
    assert_eq!(hbits(&lr), want);
}

#[test]
fn a41_f16_binary_ops_round_once_per_operator() {
    let a = f16t(&[6], &[1.0, 3.3, -7.25, 0.07, 1000.0, 2.5]);
    let b = f16t(&[6], &[0.0004, 0.7, 2.1, -9.5, 0.001, 1.5]);
    let (av, bv_) = (hv(&a), hv(&b));
    for op in ["Add", "Sub", "Mul", "Div", "Min", "Max"] {
        let got = run1(op, 17, &[], &[Some(a.clone()), Some(b.clone())]).unwrap();
        assert!(is_f16(&got), "{op}");
        let want: Vec<u16> = av
            .iter()
            .zip(bv_.iter())
            .map(|(&p, &q)| {
                f32_to_f16_bits(match op {
                    "Add" => p + q,
                    "Sub" => p - q,
                    "Mul" => p * q,
                    "Div" => p / q,
                    "Min" => p.min(q),
                    _ => p.max(q),
                })
            })
            .collect();
        assert_eq!(hbits(&got), want, "{op}");
    }
    // Pow with a float16 exponent
    let base = f16t(&[3], &[2.0, 9.0, 0.5]);
    let ex = f16t(&[3], &[3.0, 0.5, 2.0]);
    let p = run1("Pow", 17, &[], &[Some(base), Some(ex)]).unwrap();
    assert_eq!(hv(&p), vec![8.0, 3.0, 0.25]);
    // broadcasting a scalar
    let s = run1("Mul", 17, &[], &[Some(a.clone()), f16o(&[], &[2.0])]).unwrap();
    assert!(is_f16(&s));
    assert_eq!(hv(&s)[0], 2.0);
}

#[test]
fn a41_f16_rounding_is_to_nearest_even_with_overflow_to_infinity() {
    // 1 + 2^-11 is halfway between 1 and 1 + 2^-10: even (1.0) wins; 1 + 2^-10 + 2^-11 is halfway between odd and even: even wins
    let tie = run1("Add", 17, &[], &[f16o(&[2], &[1.0, 1.0009765625]), f16o(&[2], &[0.00048828125, 0.00048828125])]).unwrap();
    assert_eq!(hv(&tie), vec![1.0, 1.001953125]);
    // a value that does not fit float16 becomes infinity, and a tiny one becomes a subnormal or zero
    let big = run1("Mul", 17, &[], &[f16o(&[2], &[300.0, -300.0]), f16o(&[2], &[300.0, 300.0])]).unwrap();
    assert_eq!(hv(&big), vec![f32::INFINITY, f32::NEG_INFINITY]);
    let tiny = run1("Mul", 17, &[], &[f16o(&[2], &[0.001, 0.001]), f16o(&[2], &[0.01, 0.00000001])]).unwrap();
    let tv = hv(&tiny);
    assert!(tv[0] > 0.0 && tv[0] < 6.2e-5, "{}", tv[0]);
    assert_eq!(tv[1], 0.0);
    // NaN stays NaN
    let nan = run1("Sqrt", 17, &[], &[f16o(&[1], &[-1.0])]).unwrap();
    assert!(hv(&nan)[0].is_nan());
}

/// Rounds the float32 tensors of `ins` listed in `half` to float16 values; runs the operator in float32 on them and in float16 on the
/// float16 tensors, and requires the float16 run to equal the float32 run rounded to float16 (other outputs exactly).
fn same_in_f16(op: &str, opset: i64, attrs: &[A], ins: &[Option<Tensor>], half: &[usize], n_out: usize) {
    let reference: Vec<Option<Tensor>> = ins
        .iter()
        .enumerate()
        .map(|(k, t)| match t {
            Some(t) if half.contains(&k) => Some(Tensor { shape: t.shape.clone(), data: TensorData::F32(fv(t).iter().map(|&v| r16(v)).collect()) }),
            other => other.clone(),
        })
        .collect();
    let halved: Vec<Option<Tensor>> = ins
        .iter()
        .enumerate()
        .map(|(k, t)| match t {
            Some(t) if half.contains(&k) => Some(f16t(&t.shape, &fv(t))),
            other => other.clone(),
        })
        .collect();
    let want = run_op(op, opset, attrs, &reference, n_out).unwrap();
    let got = run_op(op, opset, attrs, &halved, n_out).unwrap();
    assert_eq!(want.len(), got.len());
    for (k, (w, g)) in want.iter().zip(got.iter()).enumerate() {
        assert_eq!(w.shape, g.shape, "{op} output {k}");
        match &w.data {
            TensorData::F32(v) => {
                assert!(is_f16(g), "{op} output {k} must be float16, got {}", g.type_name());
                let bits: Vec<u16> = v.iter().map(|&x| f32_to_f16_bits(x)).collect();
                assert_eq!(hbits(g), bits, "{op} output {k}");
            }
            _ => assert_eq!(w, g, "{op} output {k}"),
        }
    }
}

#[test]
fn a41_f16_matches_f32_for_the_neural_network_operators() {
    // Conv with a bias
    same_in_f16("Conv", 13, &[A::Is("pads", vec![1, 1]), A::Is("kernel_shape", vec![3])], &[fo(&[2, 3, 6], &pseudo(36, 1)), fo(&[4, 3, 3], &pseudo(36, 2)), fo(&[4], &pseudo(4, 3))], &[0, 1, 2], 1);
    // ConvTranspose with a stride
    same_in_f16("ConvTranspose", 13, &[A::Is("strides", vec![2]), A::Is("kernel_shape", vec![3])], &[fo(&[1, 2, 4], &pseudo(8, 4)), fo(&[2, 3, 3], &pseudo(18, 5)), fo(&[3], &pseudo(3, 6))], &[0, 1, 2], 1);
    // a bidirectional LSTM with every optional input
    same_in_f16(
        "LSTM",
        14,
        &[A::S("direction", "bidirectional"), A::I("hidden_size", 2)],
        &[
            fo(&[3, 2, 2], &pseudo(12, 7)),
            fo(&[2, 8, 2], &pseudo(32, 8)),
            fo(&[2, 8, 2], &pseudo(32, 9)),
            fo(&[2, 16], &pseudo(32, 10)),
            Some(i32t(&[2], &[3, 2])),
            fo(&[2, 2, 2], &pseudo(8, 11)),
            fo(&[2, 2, 2], &pseudo(8, 12)),
        ],
        &[0, 1, 2, 3, 5, 6],
        3,
    );
    // Gemm with transB, alpha, beta and a broadcast C
    same_in_f16("Gemm", 13, &[A::I("transB", 1), A::F("alpha", 0.5), A::F("beta", 2.0)], &[fo(&[2, 3], &pseudo(6, 13)), fo(&[4, 3], &pseudo(12, 14)), fo(&[4], &pseudo(4, 15))], &[0, 1, 2], 1);
    // MatMul with a batch
    same_in_f16("MatMul", 13, &[], &[fo(&[2, 3, 4], &pseudo(24, 16)), fo(&[4, 2], &pseudo(8, 17))], &[0, 1], 1);
    // normalizations and softmax
    same_in_f16("LayerNormalization", 17, &[A::I("axis", -1), A::F("epsilon", 1e-5)], &[fo(&[2, 4], &pseudo(8, 18)), fo(&[4], &pseudo(4, 19)), fo(&[4], &pseudo(4, 20))], &[0, 1, 2], 1);
    same_in_f16("InstanceNormalization", 6, &[A::F("epsilon", 1e-5)], &[fo(&[2, 2, 3], &pseudo(12, 21)), fo(&[2], &[1.5, 0.5]), fo(&[2], &[0.25, -0.5])], &[0, 1, 2], 1);
    same_in_f16("Softmax", 13, &[A::I("axis", -1)], &[fo(&[2, 5], &pseudo(10, 22))], &[0], 1);
}

#[test]
fn a41_f16_matches_f32_for_resize_pad_and_the_reductions() {
    // Resize: the data is float16 and the scales stay float32, the output is float16
    let nearest = [A::S("mode", "nearest"), A::S("coordinate_transformation_mode", "asymmetric"), A::S("nearest_mode", "floor")];
    same_in_f16("Resize", 18, &nearest, &[fo(&[1, 2, 3], &pseudo(6, 23)), None, fo(&[3], &[1.0, 1.0, 2.0])], &[0], 1);
    let linear = [A::S("mode", "linear"), A::S("coordinate_transformation_mode", "half_pixel")];
    same_in_f16("Resize", 18, &linear, &[fo(&[1, 2, 3], &pseudo(6, 24)), None, fo(&[3], &[1.0, 1.0, 2.0])], &[0], 1);
    same_in_f16("Pad", 18, &[A::S("mode", "edge")], &[fo(&[1, 2, 3], &pseudo(6, 25)), io(&[6], &[0, 0, 2, 0, 0, 1])], &[0], 1);
    same_in_f16("Pad", 18, &[A::S("mode", "reflect")], &[fo(&[1, 2, 4], &pseudo(8, 26)), io(&[6], &[0, 0, 2, 0, 0, 1])], &[0], 1);
    same_in_f16("ReduceSum", 18, &[A::I("keepdims", 0)], &[fo(&[2, 3], &pseudo(6, 27)), io(&[1], &[-1])], &[0], 1);
    same_in_f16("ReduceMean", 18, &[], &[fo(&[2, 3], &pseudo(6, 28)), io(&[1], &[0])], &[0], 1);
    same_in_f16("ReduceMax", 18, &[A::I("keepdims", 0)], &[fo(&[2, 3], &pseudo(6, 29))], &[0], 1);
    same_in_f16("ReduceProd", 18, &[A::I("keepdims", 0)], &[fo(&[2, 3], &[1.5, 2.0, 0.5, 1.25, 0.75, 3.0])], &[0], 1);
    same_in_f16("CumSum", 14, &[], &[fo(&[5], &pseudo(5, 30)), Some(i32t(&[], &[0]))], &[0], 1);
    same_in_f16("Clip", 13, &[], &[fo(&[5], &pseudo(5, 31)), fo(&[], &[-0.5])], &[0, 1], 1);
    same_in_f16("Pow", 15, &[], &[fo(&[4], &[1.5, 2.0, 0.5, 3.0]), fo(&[], &[2.0])], &[0, 1], 1);
    same_in_f16("TopK", 11, &[], &[fo(&[6], &pseudo(6, 32)), io(&[1], &[3])], &[0], 2);
    same_in_f16("ScatterND", 18, &[], &[fo(&[4], &[1.0, 2.0, 3.0, 4.0]), io(&[2, 1], &[0, 2]), fo(&[2], &[0.3, 0.7])], &[0, 2], 1);
    same_in_f16("ScatterElements", 18, &[A::S("reduction", "add")], &[fo(&[3], &[1.0, 2.0, 3.0]), io(&[2], &[0, 0]), fo(&[2], &[0.3, 0.7])], &[0, 2], 1);
}

#[test]
fn a41_f16_comparisons_give_bool_and_data_movers_keep_float16() {
    let a = f16o(&[3], &[1.0, 2.0, 3.0]);
    let b = f16o(&[3], &[1.0, 5.0, 0.5]);
    assert_eq!(bv(&run1("Equal", 17, &[], &[a.clone(), b.clone()]).unwrap()), vec![true, false, false]);
    assert_eq!(bv(&run1("Greater", 17, &[], &[a.clone(), b.clone()]).unwrap()), vec![false, false, true]);
    assert_eq!(bv(&run1("Less", 17, &[], &[a.clone(), b.clone()]).unwrap()), vec![false, true, false]);
    assert_eq!(bv(&run1("GreaterOrEqual", 17, &[], &[a.clone(), b.clone()]).unwrap()), vec![true, false, true]);
    // Where keeps the float16 bits of the branch it takes
    let w = run1("Where", 17, &[], &[Some(boolt(&[3], &[true, false, true])), a.clone(), b.clone()]).unwrap();
    assert!(is_f16(&w));
    assert_eq!(hv(&w), vec![1.0, 5.0, 3.0]);
    // Concat, Gather, Slice, Transpose, Reshape, Expand, Unsqueeze, Squeeze, Identity keep the type
    let m = f16t(&[2, 3], &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6]);
    let want = hbits(&m);
    let cc = run1("Concat", 17, &[A::I("axis", 0)], &[Some(m.clone()), Some(m.clone())]).unwrap();
    assert!(is_f16(&cc) && cc.shape == vec![4, 3]);
    assert_eq!(&hbits(&cc)[..6], &want[..]);
    let g = run1("Gather", 17, &[A::I("axis", 0)], &[Some(m.clone()), io(&[1], &[1])]).unwrap();
    assert_eq!(hbits(&g), want[3..].to_vec());
    let sl = run1("Slice", 17, &[], &[Some(m.clone()), io(&[1], &[1]), io(&[1], &[3]), io(&[1], &[1])]).unwrap();
    assert_eq!(sl.shape, vec![2, 2]);
    assert_eq!(hbits(&sl), vec![want[1], want[2], want[4], want[5]]);
    let tr = run1("Transpose", 17, &[A::Is("perm", vec![1, 0])], &[Some(m.clone())]).unwrap();
    assert_eq!(hbits(&tr), vec![want[0], want[3], want[1], want[4], want[2], want[5]]);
    let ex = run1("Expand", 17, &[], &[f16o(&[1, 1], &[0.7]), io(&[2], &[2, 2])]).unwrap();
    assert_eq!(hv(&ex), vec![r16(0.7); 4]);
    assert!(is_f16(&run1("Unsqueeze", 17, &[], &[Some(m.clone()), io(&[1], &[0])]).unwrap()));
    assert!(is_f16(&run1("Identity", 17, &[], &[Some(m.clone())]).unwrap()));
    assert!(is_f16(&run1("Reshape", 17, &[], &[Some(m), io(&[1], &[-1])]).unwrap()));
    // Cast to and from float16
    let c32 = run1("Cast", 17, &[A::I("to", 1)], &[f16o(&[2], &[0.1, 7.0])]).unwrap();
    assert_eq!(fv(&c32), vec![r16(0.1), 7.0]);
    let c16 = run1("Cast", 17, &[A::I("to", 10)], &[fo(&[2], &[1.00048828125, 70000.0])]).unwrap();
    assert_eq!(hv(&c16), vec![1.0, f32::INFINITY]);
}

#[test]
fn a41_integer_and_bool_data_move_through_the_shape_operators() {
    // the operators the Canora graph applies to int32, int64 and bool values
    let i = Some(i32t(&[2, 2], &[1, 2, 3, 4]));
    let ex = run1("Expand", 17, &[], &[Some(i32t(&[1], &[7])), io(&[2], &[2, 2])]).unwrap();
    assert_eq!(ex.data, TensorData::I32(vec![7; 4]));
    assert_eq!(run1("Unsqueeze", 17, &[], &[i.clone(), io(&[1], &[0])]).unwrap().shape, vec![1, 2, 2]);
    assert_eq!(run1("Unsqueeze", 17, &[], &[Some(boolt(&[2], &[true, false])), io(&[1], &[1])]).unwrap().shape, vec![2, 1]);
    let tb = run1("Transpose", 17, &[A::Is("perm", vec![1, 0])], &[Some(boolt(&[1, 2], &[true, false]))]).unwrap();
    assert_eq!(bv(&tb), vec![true, false]);
    assert_eq!(tb.shape, vec![2, 1]);
    let sh = run1("Shape", 17, &[], &[i.clone()]).unwrap();
    assert_eq!(iv(&sh), vec![2, 2]);
    let shb = run1("Shape", 17, &[], &[Some(boolt(&[3], &[true; 3]))]).unwrap();
    assert_eq!(iv(&shb), vec![3]);
    let w = run1("Where", 17, &[], &[Some(boolt(&[2], &[true, false])), io(&[2], &[10, 20]), io(&[2], &[1, 2])]).unwrap();
    assert_eq!(iv(&w), vec![10, 2]);
    assert_eq!(bv(&run1("Equal", 17, &[], &[io(&[3], &[1, 2, 3]), io(&[3], &[1, 0, 3])]).unwrap()), vec![true, false, true]);
    assert_eq!(bv(&run1("Greater", 17, &[], &[io(&[2], &[5, 1]), io(&[2], &[3, 3])]).unwrap()), vec![true, false]);
    assert_eq!(iv(&run1("Range", 17, &[], &[io(&[], &[2]), io(&[], &[9]), io(&[], &[3])]).unwrap()), vec![2, 5, 8]);
    assert_eq!(iv(&run1("Concat", 17, &[A::I("axis", 0)], &[io(&[1], &[1]), io(&[0], &[]), io(&[2], &[5, 6])]).unwrap()), vec![1, 5, 6]);
    assert_eq!(run1("Squeeze", 17, &[], &[io(&[1, 3], &[1, 2, 3])]).unwrap().shape, vec![3]);
    assert_eq!(iv(&run1("Slice", 17, &[], &[io(&[4], &[1, 2, 3, 4]), io(&[1], &[1]), io(&[1], &[3])]).unwrap()), vec![2, 3]);
    assert_eq!(iv(&run1("Div", 17, &[], &[io(&[2], &[7, -7]), io(&[2], &[2, 2])]).unwrap()), vec![3, -3]);
    assert_eq!(iv(&run1("ReduceMax", 18, &[A::I("keepdims", 0)], &[io(&[3], &[4, 9, 2])]).unwrap()), vec![9]);
    let cs = run1("CumSum", 14, &[], &[fo(&[3], &[1.0, 2.0, 3.0]), Some(i32t(&[], &[0]))]).unwrap();
    assert_eq!(fv(&cs), vec![1.0, 3.0, 6.0]);
    let cast_i32 = run1("Cast", 17, &[A::I("to", 6)], &[fo(&[2], &[2.7, -2.7])]).unwrap();
    assert_eq!(cast_i32.data, TensorData::I32(vec![2, -2]));
    let cast_b = run1("Cast", 17, &[A::I("to", 9)], &[io(&[3], &[0, 5, -1])]).unwrap();
    assert_eq!(bv(&cast_b), vec![false, true, true]);
}

#[test]
fn a41_f16_weights_are_widened_once() {
    let w1 = f16t(&[2, 2], &[1.0, 2.0, 3.0, 4.0]);
    let w2 = f16t(&[2, 2], &[0.5, 0.25, 0.125, 2.0]);
    let table = f16t(&[3, 2], &[0.0, 0.0, 0.5, 0.5, 9.0, 9.0]);
    let bytes = Mb::new(17)
        .input("x", 10, &[1, 2])
        .init("w1", &w1)
        .init("w2", &w2)
        .init("table", &table)
        .init("idx", &i64t(&[1], &[1]))
        .node("MatMul", &["x", "w1"], &["h1"], &[])
        .node("MatMul", &["h1", "w2"], &["h2"], &[])
        .node("MatMul", &["h2", "w1"], &["h3"], &[])
        .node("Gather", &["table", "idx"], &["row"], &[A::I("axis", 0)])
        .node("Add", &["h3", "row"], &["y"], &[])
        .output("y")
        .output("row")
        .build();
    let s = Session::from_bytes(&bytes).unwrap();
    let feed = [("x", f16t(&[1, 2], &[1.0, 1.0]))];
    let r1 = s.run(&feed, 1, &AtomicBool::new(false)).unwrap();
    // x = [1, 1]: h1 = [4, 6], h2 = [4*0.5 + 6*0.125, 4*0.25 + 6*2] = [2.75, 13], h3 = [41.75, 57.5], y = h3 + [0.5, 0.5]
    assert_eq!(hv(&r1[0].1), vec![42.25, 58.0]);
    assert!(is_f16(&r1[0].1));
    assert_eq!(hv(&r1[1].1), vec![0.5, 0.5]);
    // w1 and w2 were widened once each, the table (only gathered) never
    assert_eq!(s.f32_cache_conversions(), 2);
    assert_eq!(s.f32_cache_len(), 2);
    let r2 = s.run(&feed, 1, &AtomicBool::new(false)).unwrap();
    assert_eq!(hv(&r2[0].1), vec![42.25, 58.0]);
    assert_eq!(s.f32_cache_conversions(), 2, "a second run widens nothing");
}

#[test]
fn a41_f16_graph_with_constants_and_a_branch() {
    // a float16 input, a float16 Constant node, a Where and an If whose branch computes on float16
    let then_b = subgraph(&[nd("Mul", &["h", "k"], &["t"])], &[], &[], &["t"]);
    let else_b = subgraph(&[nd("Sub", &["h", "k"], &["e"])], &[], &[], &["e"]);
    let bytes = Mb::new(17)
        .input("c", 9, &[1])
        .input("x", 10, &[2])
        .node("Constant", &[], &["k"], &[A::T("value", f16t(&[], &[0.1]))])
        .node("Add", &["x", "k"], &["h"], &[])
        .node("If", &["c"], &["y"], &[A::G("then_branch", then_b), A::G("else_branch", else_b)])
        .output("y")
        .build();
    let x = f16t(&[2], &[1.0, 2.0]);
    let k = r16(0.1);
    let h: Vec<f32> = [1.0f32, 2.0].iter().map(|&v| r16(v + k)).collect();
    let yes = run_bytes(&bytes, &[("c", boolt(&[1], &[true])), ("x", x.clone())]).unwrap();
    assert_eq!(hv(&out(&yes, "y")), h.iter().map(|&v| r16(v * k)).collect::<Vec<_>>());
    let no = run_bytes(&bytes, &[("c", boolt(&[1], &[false])), ("x", x)]).unwrap();
    assert_eq!(hv(&out(&no, "y")), h.iter().map(|&v| r16(v - k)).collect::<Vec<_>>());
}

#[test]
fn a41_f16_inputs_reach_a_whole_model_and_the_output_type_is_float16() {
    // the declared input type is checked as before: a float32 tensor for a float16 input is refused
    let bytes = Mb::new(17).input("x", 10, &[2]).node("Relu", &["x"], &["y"], &[]).output("y").build();
    assert!(run_bytes(&bytes, &[("x", f32t(&[2], &[1.0, -1.0]))]).is_err());
    let ok = run_bytes(&bytes, &[("x", f16t(&[2], &[1.0, -1.0]))]).unwrap();
    assert!(is_f16(&out(&ok, "y")));
    assert_eq!(hv(&out(&ok, "y")), vec![1.0, 0.0]);
}

#[test]
fn a41_float32_graphs_are_not_touched_by_the_float16_path() {
    // a float32 model never goes through the promotion: the result keeps all its float32 digits
    let r = run1("Add", 17, &[], &[fo(&[1], &[1.0]), fo(&[1], &[0.0004])]).unwrap();
    assert_eq!(fv(&r), vec![1.0f32 + 0.0004f32]);
    assert!(!is_f16(&r));
}

/// The wide mode (2026-12-27): a phase that passes 65504 in float16 gives infinity and then sin = NaN, the defect of every long sentence of
/// Canora; with the values kept in float32 the sine is the right one, also when Constant, Cast, Where and Concat mix the two types.
#[test]
fn a68_the_wide_mode_survives_a_phase_beyond_float16() {
    let bytes = Mb::new(17)
        .input("x", 1, &[1, 3])
        .init("k", &f16t(&[], &[300.0]))
        .init("tail", &f16t(&[1, 1], &[0.5]))
        .init("c", &Tensor::new(vec![1, 3], TensorData::Bool(vec![true, true, false])).unwrap())
        .node("Cast", &["x"], &["h"], &[A::I("to", 10)])
        .node("Mul", &["h", "k"], &["p"], &[])
        .node("Cast", &["p"], &["q"], &[A::I("to", 10)])
        .node("Where", &["c", "q", "k"], &["w"], &[])
        .node("Concat", &["w", "tail"], &["j"], &[A::I("axis", 1)])
        .node("Sin", &["j"], &["s"], &[])
        .node("Cast", &["s"], &["y"], &[A::I("to", 1)])
        .output("y")
        .build();
    let feed = [("x", Tensor::new(vec![1, 3], TensorData::F32(vec![1.0, 450.25, 2.0])).unwrap())];
    let run = |s: Session| fv(&s.run(&feed, 1, &AtomicBool::new(false)).unwrap()[0].1);
    let narrow = run(Session::from_bytes(&bytes).unwrap());
    assert!(narrow[1].is_nan(), "450.25 * 300 does not fit float16");
    let wide = run(Session::from_bytes(&bytes).unwrap().compute_in_f32());
    for (g, w) in wide.iter().zip([300f32, 135075.0, 300.0, 0.5]) {
        assert!((g - w.sin()).abs() < 1e-5, "sin({w}) = {} but the graph gave {g}", w.sin());
    }
}
