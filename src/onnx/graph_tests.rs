//! Tests of the file reader, the graph checks and the executor (fork T1a): whole models written by the testkit, malformed files, the
//! errors a bad model must give, the order of execution, freeing of values, cancelling, and the wiring of the neural-network functions.
//! Planted defects 11 (no topological sort), 12 (a value freed too early) and 25 (the cancel flag ignored) are caught here; the others
//! are in `ops_basic_tests.rs`.

use std::sync::atomic::{AtomicBool, Ordering};

use super::proto::parse_tensor;
use super::session::Session;
use super::testkit::*;
use super::types::{Tensor, TensorData};

fn run_bytes(bytes: &[u8], inputs: &[(&str, Tensor)]) -> Result<Vec<(String, Tensor)>, String> {
    let s = Session::from_bytes(bytes)?;
    s.run(inputs, 1, &AtomicBool::new(false))
}

fn fv(t: &Tensor) -> Vec<f32> {
    t.f32s().unwrap().to_vec()
}

#[test]
fn a40_onnx_a_tiny_network_runs_with_a_dynamic_batch() {
    let w = f32t(&[3, 2], &[1.0, 0.0, 0.0, 1.0, 1.0, 1.0]);
    let b = f32t(&[2], &[-5.0, 1.0]);
    let bytes = Mb::new(17)
        .input("x", 1, &[-1, 3])
        .init("W", &w)
        .init("b", &b)
        .node("MatMul", &["x", "W"], &["h"], &[])
        .node("Add", &["h", "b"], &["h2"], &[])
        .node("Relu", &["h2"], &["y"], &[])
        .output("y")
        .build();
    let s = Session::from_bytes(&bytes).unwrap();
    assert_eq!(s.inputs().len(), 1, "an initializer is not an input");
    assert_eq!(s.inputs()[0].name, "x");
    assert_eq!(s.inputs()[0].dims, vec![None, Some(3)]);
    assert_eq!(s.outputs()[0].name, "y");
    for batch in [1usize, 2, 5] {
        let x: Vec<f32> = (0..batch * 3).map(|k| (k as f32) - 3.0).collect();
        let out = s.run(&[("x", f32t(&[batch, 3], &x))], 1, &AtomicBool::new(false)).unwrap();
        assert_eq!(out[0].0, "y");
        assert_eq!(out[0].1.shape, vec![batch, 2]);
        let mut want = Vec::new();
        for r in 0..batch {
            for j in 0..2 {
                let mut acc = 0.0f32;
                for k in 0..3 {
                    acc += x[r * 3 + k] * fv(&w)[k * 2 + j];
                }
                want.push((acc + fv(&b)[j]).max(0.0));
            }
        }
        assert_eq!(fv(&out[0].1), want, "batch {batch}");
    }
}

#[test]
fn a40_onnx_a_shape_arithmetic_chain_follows_the_input_size() {
    let bytes = Mb::new(13)
        .input("x", 1, &[-1, 4])
        .init("idx", &i64t(&[], &[0]))
        .init("ax0", &i64t(&[1], &[0]))
        .init("three", &i64t(&[1], &[3]))
        .init("zero", &i64t(&[], &[0]))
        .init("one", &i64t(&[], &[1]))
        .node("Shape", &["x"], &["s"], &[])
        .node("Gather", &["s", "idx"], &["n"], &[])
        .node("Unsqueeze", &["n", "ax0"], &["n1"], &[])
        .node("Concat", &["n1", "three"], &["shp"], &[A::I("axis", 0)])
        .node("ConstantOfShape", &["shp"], &["out"], &[A::T("value", f32t(&[1], &[1.0]))])
        .node("Range", &["zero", "n", "one"], &["r"], &[])
        .node("Cast", &["r"], &["rf"], &[A::I("to", 1)])
        .node("ReduceSum", &["rf"], &["total"], &[A::I("keepdims", 0)])
        .output("out")
        .output("total")
        .build();
    let s = Session::from_bytes(&bytes).unwrap();
    for (rows, total) in [(5usize, 10.0f32), (2, 1.0), (1, 0.0)] {
        let out = s.run(&[("x", f32t(&[rows, 4], &vec![0.0; rows * 4]))], 1, &AtomicBool::new(false)).unwrap();
        assert_eq!(out[0].1.shape, vec![rows, 3]);
        assert!(fv(&out[0].1).iter().all(|&v| v == 1.0));
        assert_eq!(out[1].1.shape, Vec::<usize>::new());
        assert_eq!(fv(&out[1].1), vec![total], "rows {rows}");
    }
}

#[test]
fn a40_onnx_every_unsupported_operator_is_listed_in_one_error() {
    let model = |nodes: &[(&str, &str)]| {
        let mut mb = Mb::new(17).opset_domain("com.microsoft", 1).input("x", 1, &[1]);
        for (k, (dom, op)) in nodes.iter().enumerate() {
            mb = mb.node_dom(dom, op, &["x"], &[&format!("o{k}")], &[]);
        }
        mb.output("o0").build()
    };
    let one = Session::from_bytes(&model(&[("", "Foo"), ("", "Add")])).err().unwrap();
    assert_eq!(one, "onnx: unsupported operator Foo (opset 17)");
    let many = Session::from_bytes(&model(&[("", "Foo"), ("", "Bar"), ("", "Add"), ("", "Foo")])).err().unwrap();
    assert_eq!(many, "onnx: unsupported operators Foo (opset 17), Bar (opset 17)");
    let dom = Session::from_bytes(&model(&[("com.microsoft", "DynamicQuantizeLSTM")])).err().unwrap();
    assert_eq!(dom, "onnx: unsupported operator com.microsoft::DynamicQuantizeLSTM (opset 1)");
    let loop_op = Session::from_bytes(&model(&[("", "Loop")])).err().unwrap();
    assert!(loop_op.contains("Loop"), "{loop_op}");
}

fn good_model_bytes() -> Vec<u8> {
    Mb::new(17)
        .input("x", 1, &[2, 3])
        .init("one", &f32t(&[1], &[1.0]))
        .node("Add", &["x", "one"], &["a"], &[A::I("dummy", 1), A::Is("ints", vec![1, -2, 3]), A::S("s", "text")])
        .node("Relu", &["a"], &["y"], &[])
        .output("y")
        .build()
}

#[test]
fn a40_onnx_a_damaged_file_never_panics() {
    let bytes = good_model_bytes();
    assert!(Session::from_bytes(&bytes).is_ok());
    // every truncation: no panic, and a cut inside the last field is an error
    for k in 0..bytes.len() {
        let _ = Session::from_bytes(&bytes[..k]);
    }
    assert!(Session::from_bytes(&bytes[..bytes.len() - 1]).is_err());
    // every byte flipped, one at a time
    for k in 0..bytes.len() {
        let mut b = bytes.clone();
        b[k] ^= 0xff;
        let _ = Session::from_bytes(&b);
    }
    // garbage from a small generator
    let mut st: u64 = 0x1234_5678_9abc_def1;
    for _ in 0..300 {
        st ^= st << 13;
        st ^= st >> 7;
        st ^= st << 17;
        let len = (st % 200) as usize;
        let mut buf = Vec::with_capacity(len);
        for _ in 0..len {
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            buf.push((st >> 24) as u8);
        }
        let _ = Session::from_bytes(&buf);
    }
    // an empty file has no graph
    assert!(Session::from_bytes(&[]).is_err());
    // a length of 2^60 does not fit in the file
    let mut huge: Vec<u8> = vec![(7u8 << 3) | 2];
    varint(&mut huge, 1u64 << 60);
    let e = Session::from_bytes(&huge).err().unwrap();
    assert!(e.contains("truncated"), "{e}");
    // a varint of 11 bytes
    let mut long = vec![0x08u8];
    long.extend(std::iter::repeat(0xffu8).take(10));
    long.push(0x01);
    let e2 = Session::from_bytes(&long).err().unwrap();
    assert!(e2.contains("64 bits"), "{e2}");
}

fn raw_tensor(dims: &[i64], dtype: u64, raw: &[u8], extra: &[(u32, u64)]) -> Vec<u8> {
    let mut o = Vec::new();
    let mut d = Vec::new();
    for &x in dims {
        varint(&mut d, x as u64);
    }
    put_bytes(&mut o, 1, &d);
    put_varint(&mut o, 2, dtype);
    put_str(&mut o, 8, "t");
    put_bytes(&mut o, 9, raw);
    for &(f, v) in extra {
        put_varint(&mut o, f, v);
    }
    o
}

fn model_with_init(t: Vec<u8>) -> Vec<u8> {
    Mb::new(17).init_bytes(t).input("x", 1, &[1]).node("Relu", &["x"], &["y"], &[]).output("y").build()
}

#[test]
fn a40_onnx_bad_tensors_are_refused_with_a_reason() {
    let four = 1.0f32.to_le_bytes();
    // a negative dimension
    let e = Session::from_bytes(&model_with_init(raw_tensor(&[-1], 1, &four, &[]))).err().unwrap();
    assert!(e.contains("negative dimension"), "{e}");
    // external data
    let e = Session::from_bytes(&model_with_init(raw_tensor(&[1], 1, &four, &[(14, 1)]))).err().unwrap();
    assert!(e.contains("external"), "{e}");
    // a type that is not supported (bfloat16)
    let e = Session::from_bytes(&model_with_init(raw_tensor(&[1], 16, &[0u8; 2], &[]))).err().unwrap();
    assert!(e.contains("element type 16"), "{e}");
    // the raw data does not match the shape
    let e = Session::from_bytes(&model_with_init(raw_tensor(&[2], 1, &four, &[]))).err().unwrap();
    assert!(e.contains("expected 8"), "{e}");
    // a shape whose size overflows
    let e = Session::from_bytes(&model_with_init(raw_tensor(&[i64::MAX, 4], 1, &four, &[]))).err().unwrap();
    assert!(e.contains("too large") || e.contains("1 GiB"), "{e}");
    // four-bit data of the wrong length
    let e = Session::from_bytes(&model_with_init(raw_tensor(&[3], 22, &[0x21, 0x03, 0x00], &[]))).err().unwrap();
    assert!(e.contains("expected 2"), "{e}");
    // and a good one
    assert!(Session::from_bytes(&model_with_init(raw_tensor(&[1], 1, &four, &[]))).is_ok());
}

#[test]
fn a40_onnx_tensors_read_typed_fields_and_unpacked_dims() {
    // dims as separate varints and float_data as a packed list
    let mut o = Vec::new();
    put_varint(&mut o, 1, 2);
    put_varint(&mut o, 1, 2);
    put_varint(&mut o, 2, 1);
    let floats: Vec<u8> = [1.0f32, 2.0, 3.0, 4.0].iter().flat_map(|f| f.to_le_bytes()).collect();
    put_bytes(&mut o, 4, &floats);
    let (_, t) = parse_tensor(&o).unwrap();
    assert_eq!(t.shape, vec![2, 2]);
    assert_eq!(fv(&t), vec![1.0, 2.0, 3.0, 4.0]);
    // int8 values travel in int32_data, negative ones sign-extended
    let mut o2 = Vec::new();
    put_varint(&mut o2, 1, 2);
    put_varint(&mut o2, 2, 3);
    let mut vals = Vec::new();
    varint(&mut vals, 1);
    varint(&mut vals, (-1i64) as u64);
    put_bytes(&mut o2, 5, &vals);
    let (_, t2) = parse_tensor(&o2).unwrap();
    assert_eq!(t2.data, TensorData::I8(vec![1, -1]));
    // int64 in int64_data
    let mut o3 = Vec::new();
    put_varint(&mut o3, 1, 1);
    put_varint(&mut o3, 2, 7);
    let mut v3 = Vec::new();
    varint(&mut v3, (-5i64) as u64);
    put_bytes(&mut o3, 7, &v3);
    let (_, t3) = parse_tensor(&o3).unwrap();
    assert_eq!(t3.data, TensorData::I64(vec![-5]));
    // four-bit data keeps its packing
    let (_, t4) = parse_tensor(&raw_tensor(&[3], 22, &[0x21, 0x03], &[])).unwrap();
    assert_eq!(t4.data, TensorData::I4(vec![0x21, 0x03]));
    assert_eq!(t4.shape, vec![3]);
    // a count that does not match the shape
    let mut bad = Vec::new();
    put_varint(&mut bad, 1, 3);
    put_varint(&mut bad, 2, 1);
    put_bytes(&mut bad, 4, &floats);
    assert!(parse_tensor(&bad).is_err());
}

#[test]
fn a40_onnx_every_tensor_type_survives_a_round_trip() {
    let tensors: Vec<Tensor> = vec![
        f32t(&[2], &[1.5, -2.0]),
        i64t(&[2], &[i64::MIN, 7]),
        i32t(&[2], &[-3, 4]),
        Tensor::new(vec![2, 1], TensorData::I8(vec![-1, 2])).unwrap(),
        Tensor::new(vec![3], TensorData::U8(vec![0, 128, 255])).unwrap(),
        boolt(&[3], &[true, false, true]),
        Tensor::new(vec![2], TensorData::F16(vec![0x3c00, 0xc000])).unwrap(),
        Tensor::new(vec![3], TensorData::I4(vec![0x21, 0x0f])).unwrap(),
        Tensor::new(vec![3], TensorData::U4(vec![0x21, 0x0f])).unwrap(),
        f32t(&[], &[9.0]),
    ];
    for t in tensors {
        let bytes = Mb::new(17).init("c", &t).node("Identity", &["c"], &["o"], &[]).output("o").build();
        let out = run_bytes(&bytes, &[]).unwrap();
        assert_eq!(out[0].1, t, "{}", t.type_name());
    }
}

#[test]
fn a40_onnx_a_graph_with_a_cycle_a_missing_source_or_a_duplicate_is_refused() {
    let cyc = Mb::new(17)
        .input("x", 1, &[1])
        .node("Add", &["x", "b2"], &["a2"], &[])
        .node("Relu", &["a2"], &["b2"], &[])
        .output("b2")
        .build();
    let e = Session::from_bytes(&cyc).err().unwrap();
    assert!(e.contains("cycle"), "{e}");
    let own = Mb::new(17).input("x", 1, &[1]).node("Add", &["x", "a"], &["a"], &[]).output("a").build();
    assert!(Session::from_bytes(&own).err().unwrap().contains("own output"));
    let ghost = Mb::new(17).input("x", 1, &[1]).node("Add", &["x", "ghost"], &["a"], &[]).output("a").build();
    assert!(Session::from_bytes(&ghost).err().unwrap().contains("has no source"));
    let lost = Mb::new(17).input("x", 1, &[1]).node("Relu", &["x"], &["a"], &[]).output("nothing").build();
    assert!(Session::from_bytes(&lost).err().unwrap().contains("not produced"));
    let twice = Mb::new(17).input("x", 1, &[1]).node("Relu", &["x"], &["a"], &[]).node("Neg", &["x"], &["a"], &[]).output("a").build();
    assert!(Session::from_bytes(&twice).err().unwrap().contains("more than once"));
    let dup_init = Mb::new(17).init("c", &f32t(&[1], &[1.0])).init("c", &f32t(&[1], &[2.0])).node("Relu", &["c"], &["a"], &[]).output("a").build();
    assert!(Session::from_bytes(&dup_init).err().unwrap().contains("more than once"));
    let clash = Mb::new(17).input("x", 1, &[1]).node("Relu", &["x"], &["x"], &[]).output("x").build();
    assert!(Session::from_bytes(&clash).err().unwrap().contains("more than once"));
    let no_opset_model = {
        let mut m = Vec::new();
        put_bytes(&mut m, 7, &[]);
        m
    };
    assert!(Session::from_bytes(&no_opset_model).err().unwrap().contains("opset"));
}

#[test]
fn a40_onnx_inputs_are_checked_against_the_declaration() {
    let bytes = Mb::new(17).input("x", 1, &[2, 3]).node("Relu", &["x"], &["y"], &[]).output("y").build();
    let s = Session::from_bytes(&bytes).unwrap();
    let run = |ins: &[(&str, Tensor)]| s.run(ins, 1, &AtomicBool::new(false));
    assert!(run(&[("x", f32t(&[2, 3], &[0.0; 6]))]).is_ok());
    assert!(run(&[("x", i64t(&[2, 3], &[0; 6]))]).err().unwrap().contains("element type"));
    assert!(run(&[("x", f32t(&[6], &[0.0; 6]))]).err().unwrap().contains("dimensions"));
    assert!(run(&[("x", f32t(&[2, 4], &[0.0; 8]))]).err().unwrap().contains("declares"));
    assert!(run(&[]).err().unwrap().contains("missing"));
    assert!(run(&[("x", f32t(&[2, 3], &[0.0; 6])), ("z", f32t(&[1], &[0.0]))]).err().unwrap().contains("no input named"));
}

#[test]
fn a40_onnx_a_node_listed_before_its_inputs_still_runs_in_order() {
    // the file lists the Relu first, but it needs the Add
    let bytes = Mb::new(17)
        .input("x", 1, &[2])
        .init("one", &f32t(&[1], &[1.0]))
        .node("Relu", &["a"], &["y"], &[])
        .node("Add", &["x", "one"], &["a"], &[])
        .output("y")
        .build();
    let out = run_bytes(&bytes, &[("x", f32t(&[2], &[-2.0, 3.0]))]).unwrap();
    assert_eq!(fv(&out[0].1), vec![0.0, 4.0]);
}

#[test]
fn a40_onnx_a_value_is_kept_until_its_last_user_and_a_trace_returns_it() {
    let bytes = Mb::new(17)
        .input("x", 1, &[2])
        .node("Add", &["x", "x"], &["a"], &[])
        .node("Mul", &["a", "x"], &["b"], &[])
        .node("Neg", &["b"], &["c"], &[])
        .output("c")
        .build();
    let s = Session::from_bytes(&bytes).unwrap();
    let cancel = AtomicBool::new(false);
    let (outs, trace) = s.run_with_trace(&[("x", f32t(&[2], &[1.0, 2.0]))], 1, &cancel, &["a", "b"]).unwrap();
    assert_eq!(fv(&outs[0].1), vec![-2.0, -8.0]);
    assert_eq!(trace.len(), 2);
    assert_eq!(trace[0].0, "a");
    assert_eq!(fv(&trace[0].1), vec![2.0, 4.0]);
    assert_eq!(trace[1].0, "b");
    assert_eq!(fv(&trace[1].1), vec![2.0, 8.0]);
}

#[test]
fn a40_onnx_the_cancel_flag_stops_the_run() {
    let bytes = Mb::new(17).input("x", 1, &[1]).node("Relu", &["x"], &["y"], &[]).output("y").build();
    let s = Session::from_bytes(&bytes).unwrap();
    let cancel = AtomicBool::new(false);
    assert!(s.run(&[("x", f32t(&[1], &[1.0]))], 1, &cancel).is_ok());
    cancel.store(true, Ordering::Relaxed);
    let e = s.run(&[("x", f32t(&[1], &[1.0]))], 1, &cancel).err().unwrap();
    assert!(e.contains("cancelled"), "{e}");
}

#[test]
fn a40_onnx_an_input_that_is_also_an_initializer_is_not_asked_for() {
    let bytes = Mb::new(17)
        .input("x", 1, &[2])
        .input("w", 1, &[2])
        .init("w", &f32t(&[2], &[10.0, 20.0]))
        .node("Add", &["x", "w"], &["y"], &[])
        .output("y")
        .build();
    let s = Session::from_bytes(&bytes).unwrap();
    assert_eq!(s.inputs().len(), 1);
    let out = s.run(&[("x", f32t(&[2], &[1.0, 2.0]))], 1, &AtomicBool::new(false)).unwrap();
    assert_eq!(fv(&out[0].1), vec![11.0, 22.0]);
}

#[test]
fn a40_onnx_a_node_error_names_the_node_and_a_huge_tensor_is_refused() {
    let e = run_op("Expand", 13, &[], &[Some(f32t(&[1], &[1.0])), Some(i64t(&[3], &[1 << 20, 1 << 20, 1 << 20]))], 1).err().unwrap();
    assert!(e.contains("1 GiB") || e.contains("too large"), "{e}");
    let e2 = run_op("Reshape", 13, &[], &[Some(f32t(&[4], &[0.0; 4])), Some(i64t(&[1], &[3]))], 1).err().unwrap();
    assert!(e2.contains("node 0") && e2.contains("Reshape"), "{e2}");
}

// ------------------------------------------------------------------------------------------------ wiring of the neural-network functions

fn i8t(shape: &[usize], v: &[i8]) -> Tensor {
    Tensor::new(shape.to_vec(), TensorData::I8(v.to_vec())).unwrap()
}

#[test]
fn a40_onnx_wire_dequantize_linear_per_axis_per_tensor_and_float16() {
    let q = i8t(&[2, 3], &[1, 2, 3, 4, 5, 6]);
    let got = run1("DequantizeLinear", 13, &[A::I("axis", 0)], &[Some(q), Some(f32t(&[2], &[0.5, 2.0])), Some(i8t(&[2], &[1, 0]))]).unwrap();
    assert_eq!(got.shape, vec![2, 3]);
    assert_eq!(fv(&got), vec![0.0, 0.5, 1.0, 8.0, 10.0, 12.0]);
    let per_tensor = run1("DequantizeLinear", 13, &[], &[Some(i8t(&[3], &[1, 2, 3])), Some(f32t(&[], &[0.5]))]).unwrap();
    assert_eq!(fv(&per_tensor), vec![0.5, 1.0, 1.5]);
    // a float16 scale gives a float16 result
    let half = Tensor::new(vec![], TensorData::F16(vec![0x3c00])).unwrap();
    let h = run1("DequantizeLinear", 13, &[], &[Some(i8t(&[3], &[1, 2, 3])), Some(half)]).unwrap();
    assert_eq!(h.data, TensorData::F16(vec![0x3c00, 0x4000, 0x4200]));
    // four-bit values: the first element is the LOW nibble, signed ones are two's complement
    let u4 = Tensor::new(vec![3], TensorData::U4(vec![0x21, 0x03])).unwrap();
    let d = run1("DequantizeLinear", 21, &[], &[Some(u4), Some(f32t(&[], &[2.0]))]).unwrap();
    assert_eq!(fv(&d), vec![2.0, 4.0, 6.0]);
    let i4 = Tensor::new(vec![2], TensorData::I4(vec![0xf1])).unwrap();
    let d2 = run1("DequantizeLinear", 21, &[], &[Some(i4), Some(f32t(&[], &[1.0]))]).unwrap();
    assert_eq!(fv(&d2), vec![1.0, -1.0]);
    // a scale of the wrong type
    assert!(run1("DequantizeLinear", 13, &[], &[Some(i8t(&[1], &[1])), Some(i64t(&[], &[1]))]).is_err());
}

#[test]
fn a40_onnx_wire_layer_normalization_matches_the_formula() {
    let x = [1.0f32, 2.0, 3.0, 4.0];
    let got = run1("LayerNormalization", 17, &[A::F("epsilon", 1.0e-5)], &[Some(f32t(&[1, 4], &x)), Some(f32t(&[4], &[1.0; 4])), Some(f32t(&[4], &[0.0; 4]))]).unwrap();
    let mean = 2.5f64;
    let var = 1.25f64;
    for (g, v) in fv(&got).iter().zip(x.iter()) {
        let want = (*v as f64 - mean) / (var + 1.0e-5).sqrt();
        assert!((*g as f64 - want).abs() < 1.0e-4, "{g} against {want}");
    }
}

#[test]
fn a40_onnx_wire_conv_resize_pad_and_conv_transpose() {
    let x = f32t(&[1, 1, 4], &[1.0, 2.0, 3.0, 4.0]);
    let scaled = run1("Conv", 13, &[], &[Some(x.clone()), Some(f32t(&[1, 1, 1], &[2.0]))]).unwrap();
    assert_eq!(scaled.shape, vec![1, 1, 4]);
    assert_eq!(fv(&scaled), vec![2.0, 4.0, 6.0, 8.0]);
    let padded = run1("Conv", 13, &[A::Is("pads", vec![1, 1]), A::Is("kernel_shape", vec![3])], &[Some(x), Some(f32t(&[1, 1, 3], &[1.0, 1.0, 1.0]))]).unwrap();
    assert_eq!(fv(&padded), vec![3.0, 6.0, 9.0, 7.0]);
    let up = run1(
        "Resize",
        13,
        &[A::S("mode", "nearest"), A::S("coordinate_transformation_mode", "asymmetric"), A::S("nearest_mode", "floor")],
        &[Some(f32t(&[1, 1, 2], &[1.0, 2.0])), None, Some(f32t(&[3], &[1.0, 1.0, 2.0]))],
    )
    .unwrap();
    assert_eq!(up.shape, vec![1, 1, 4]);
    assert_eq!(fv(&up), vec![1.0, 1.0, 2.0, 2.0]);
    let padr = run1("Pad", 13, &[A::S("mode", "reflect")], &[Some(f32t(&[1, 1, 3], &[1.0, 2.0, 3.0])), Some(i64t(&[6], &[0, 0, 1, 0, 0, 1]))]).unwrap();
    assert_eq!(padr.shape, vec![1, 1, 5]);
    assert_eq!(fv(&padr), vec![2.0, 1.0, 2.0, 3.0, 2.0]);
    let ct = run1("ConvTranspose", 13, &[A::Is("strides", vec![2])], &[Some(f32t(&[1, 1, 2], &[1.0, 2.0])), Some(f32t(&[1, 1, 2], &[1.0, 1.0]))]).unwrap();
    assert_eq!(ct.shape, vec![1, 1, 4]);
    assert_eq!(fv(&ct), vec![1.0, 1.0, 2.0, 2.0]);
    // what the functions do not do is refused
    assert!(run1("Conv", 13, &[A::S("auto_pad", "SAME_UPPER")], &[Some(f32t(&[1, 1, 4], &[0.0; 4])), Some(f32t(&[1, 1, 1], &[1.0]))]).is_err());
    // Pad without a mode is the constant mode (the ONNX default, a43): zeros around the data; an unknown mode is still refused
    let pc = run1("Pad", 13, &[], &[Some(f32t(&[3], &[1.0, 2.0, 3.0])), Some(i64t(&[2], &[1, 1]))]).unwrap();
    assert_eq!(fv(&pc), vec![0.0, 1.0, 2.0, 3.0, 0.0]);
    assert!(run1("Pad", 13, &[A::S("mode", "wrap")], &[Some(f32t(&[3], &[1.0, 2.0, 3.0])), Some(i64t(&[2], &[1, 1]))]).is_err());
}

#[test]
fn a40_onnx_wire_lstm_with_zero_weights_gives_zeros_of_the_right_shapes() {
    let seq = 2;
    let batch = 1;
    let input = 3;
    let hidden = 2;
    let x = f32t(&[seq, batch, input], &vec![0.5; seq * batch * input]);
    let w = f32t(&[2, 4 * hidden, input], &vec![0.0; 2 * 4 * hidden * input]);
    let r = f32t(&[2, 4 * hidden, hidden], &vec![0.0; 2 * 4 * hidden * hidden]);
    let outs = run_op(
        "LSTM",
        14,
        &[A::S("direction", "bidirectional"), A::I("hidden_size", hidden as i64)],
        &[Some(x), Some(w), Some(r)],
        3,
    )
    .unwrap();
    assert_eq!(outs[0].shape, vec![seq, 2, batch, hidden]);
    assert_eq!(outs[1].shape, vec![2, batch, hidden]);
    assert_eq!(outs[2].shape, vec![2, batch, hidden]);
    assert!(fv(&outs[0]).iter().all(|&v| v == 0.0));
    // what the function does not do is refused
    let reverse = run_op("LSTM", 14, &[A::S("direction", "reverse")], &[Some(f32t(&[1, 1, 1], &[0.0])), Some(f32t(&[1, 4, 1], &[0.0; 4])), Some(f32t(&[1, 4, 1], &[0.0; 4]))], 1);
    assert!(reverse.is_err());
}
