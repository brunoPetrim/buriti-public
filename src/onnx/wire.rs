//! The glue between the executor and the neural-network functions of `ops_nn.rs` (another hand): it reads the attributes of the node,
//! refuses what the functions do not do (with an English message, at run time of that node) and wraps the results in tensors (fork T1a).

use super::graph::Node;
use super::ops_basic::{need, opt};
use super::ops_extra;
use super::ops_nn;
use super::tensor::{check_bytes, R};
use super::types::{Tensor, TensorData};

/// One value of a list attribute that must have exactly one entry (these are 1-D operators).
fn attr_dim(node: &Node, name: &str, default: i64) -> R<usize> {
    let x = match node.ints(name)? {
        None => default,
        Some(l) => {
            if l.len() != 1 {
                return Err(format!("onnx: {} only supports one-dimensional {name}", node.op));
            }
            l[0]
        }
    };
    usize::try_from(x).map_err(|_| format!("onnx: {} has a negative {name}", node.op))
}

fn attr_pads(node: &Node) -> R<(usize, usize)> {
    match node.ints("pads")? {
        None => Ok((0, 0)),
        Some(l) => {
            if l.len() != 2 || l[0] < 0 || l[1] < 0 {
                return Err(format!("onnx: {} needs pads of two non-negative values", node.op));
            }
            Ok((l[0] as usize, l[1] as usize))
        }
    }
}

fn no_auto_pad(node: &Node) -> R<()> {
    let a = node.string("auto_pad", "NOTSET")?;
    if a != "NOTSET" {
        return Err(format!("onnx: {}: auto_pad {a} is not supported", node.op));
    }
    Ok(())
}

fn group_attr(node: &Node) -> R<usize> {
    usize::try_from(node.int("group", 1)?).map_err(|_| format!("onnx: {} has a bad group", node.op))
}

fn opt_f32<'a>(t: Option<&'a Tensor>) -> R<Option<&'a [f32]>> {
    match t {
        Some(t) => Ok(Some(t.f32s()?)),
        None => Ok(None),
    }
}

pub(crate) fn conv(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    no_auto_pad(node)?;
    let x = need(ins, 0, "Conv")?;
    let w = need(ins, 1, "Conv")?;
    if x.shape.len() != 3 || w.shape.len() != 3 {
        return Err("onnx: only one-dimensional Conv (input [N, C, L], weights [M, C/group, K]) is supported".to_string());
    }
    if let Some(ks) = node.ints("kernel_shape")? {
        if ks.len() != 1 || ks[0] != w.shape[2] as i64 {
            return Err("onnx: Conv: kernel_shape does not match the weights".to_string());
        }
    }
    let stride = attr_dim(node, "strides", 1)?;
    let dil = attr_dim(node, "dilations", 1)?;
    let (pb, pe) = attr_pads(node)?;
    let bias = opt_f32(opt(ins, 2))?;
    let (out, sh) = ops_nn::conv1d(
        x.f32s()?,
        [x.shape[0], x.shape[1], x.shape[2]],
        w.f32s()?,
        [w.shape[0], w.shape[1], w.shape[2]],
        bias,
        stride,
        pb,
        pe,
        dil,
        group_attr(node)?,
    )?;
    Tensor::new(sh.to_vec(), TensorData::F32(out))
}

pub(crate) fn conv_transpose(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    no_auto_pad(node)?;
    if node.attr("output_shape").is_some() {
        return Err("onnx: ConvTranspose: the attribute output_shape is not supported".to_string());
    }
    let x = need(ins, 0, "ConvTranspose")?;
    let w = need(ins, 1, "ConvTranspose")?;
    if x.shape.len() != 3 || w.shape.len() != 3 {
        return Err("onnx: only one-dimensional ConvTranspose (input [N, C, L], weights [C, M/group, K]) is supported".to_string());
    }
    if let Some(ks) = node.ints("kernel_shape")? {
        if ks.len() != 1 || ks[0] != w.shape[2] as i64 {
            return Err("onnx: ConvTranspose: kernel_shape does not match the weights".to_string());
        }
    }
    let stride = attr_dim(node, "strides", 1)?;
    let dil = attr_dim(node, "dilations", 1)?;
    let outpad = attr_dim(node, "output_padding", 0)?;
    let (pb, pe) = attr_pads(node)?;
    let bias = opt_f32(opt(ins, 2))?;
    let (out, sh) = ops_nn::conv_transpose1d(
        x.f32s()?,
        [x.shape[0], x.shape[1], x.shape[2]],
        w.f32s()?,
        [w.shape[0], w.shape[1], w.shape[2]],
        bias,
        stride,
        pb,
        pe,
        outpad,
        dil,
        group_attr(node)?,
    )?;
    Tensor::new(sh.to_vec(), TensorData::F32(out))
}

/// LSTM with the default activations, no peepholes, no clip, layout 0, forward or bidirectional. Outputs: Y, Y_h, Y_c.
pub(crate) fn lstm(node: &Node, ins: &[Option<&Tensor>]) -> R<Vec<Tensor>> {
    let dir = node.string("direction", "forward")?;
    let bidirectional = match dir.as_str() {
        "forward" => false,
        "bidirectional" => true,
        other => return Err(format!("onnx: LSTM direction {other} is not supported")),
    };
    if node.int("layout", 0)? != 0 {
        return Err("onnx: LSTM layout 1 is not supported".to_string());
    }
    if node.attr("clip").is_some() {
        return Err("onnx: LSTM clip is not supported".to_string());
    }
    if node.int("input_forget", 0)? != 0 {
        return Err("onnx: LSTM input_forget is not supported".to_string());
    }
    if let Some(acts) = node.strings("activations")? {
        let want: Vec<&str> = if bidirectional { vec!["sigmoid", "tanh", "tanh", "sigmoid", "tanh", "tanh"] } else { vec!["sigmoid", "tanh", "tanh"] };
        let got: Vec<String> = acts.iter().map(|s| s.to_lowercase()).collect();
        if got.len() != want.len() || got.iter().zip(want.iter()).any(|(g, w)| g != w) {
            return Err("onnx: LSTM only supports the default activations (Sigmoid, Tanh, Tanh)".to_string());
        }
    }
    let x = need(ins, 0, "LSTM")?;
    let w = need(ins, 1, "LSTM")?;
    let r = need(ins, 2, "LSTM")?;
    if opt(ins, 7).is_some() {
        return Err("onnx: LSTM peepholes are not supported".to_string());
    }
    if x.shape.len() != 3 || w.shape.len() != 3 || r.shape.len() != 3 {
        return Err("onnx: LSTM needs X [seq, batch, input], W [dirs, 4*hidden, input] and R [dirs, 4*hidden, hidden]".to_string());
    }
    let dirs: usize = if bidirectional { 2 } else { 1 };
    if w.shape[0] != dirs || r.shape[0] != dirs {
        return Err("onnx: LSTM: the number of directions of W and R does not match the direction attribute".to_string());
    }
    let hidden = match node.attr("hidden_size") {
        Some(super::proto::AttrVal::Int(h)) => usize::try_from(*h).map_err(|_| "onnx: LSTM: bad hidden_size".to_string())?,
        _ => r.shape[2],
    };
    let seq_lens: Option<Vec<i32>> = match opt(ins, 4) {
        Some(t) => {
            let v = t.ints()?;
            let mut out = Vec::with_capacity(v.len());
            for &e in &v {
                out.push(i32::try_from(e).map_err(|_| "onnx: LSTM: a sequence length is too large".to_string())?);
            }
            Some(out)
        }
        None => None,
    };
    let bias = opt_f32(opt(ins, 3))?;
    let ih = opt_f32(opt(ins, 5))?;
    let ic = opt_f32(opt(ins, 6))?;
    let out = ops_nn::lstm_with_state(
        x.f32s()?,
        [x.shape[0], x.shape[1], x.shape[2]],
        w.f32s()?,
        r.f32s()?,
        bias,
        hidden,
        bidirectional,
        seq_lens.as_deref(),
        ih,
        ic,
    )?;
    let (seq, batch) = (x.shape[0], x.shape[1]);
    Ok(vec![
        Tensor::new(vec![seq, dirs, batch, hidden], TensorData::F32(out.y))?,
        Tensor::new(vec![dirs, batch, hidden], TensorData::F32(out.y_h))?,
        Tensor::new(vec![dirs, batch, hidden], TensorData::F32(out.y_c))?,
    ])
}

/// Resize with `mode = nearest` or `linear`: the output size comes from `sizes` or from `scales` (floor of the input size times the scale).
pub(crate) fn resize(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let mode = node.string("mode", "nearest")?;
    if mode != "nearest" && mode != "linear" {
        return Err(format!("onnx: Resize mode {mode} is not supported (only nearest and linear)"));
    }
    if mode == "linear" && (node.int("antialias", 0)? != 0 || node.int("exclude_outside", 0)? != 0) {
        return Err("onnx: Resize: antialias and exclude_outside are not supported".to_string());
    }
    let coord = node.string("coordinate_transformation_mode", "half_pixel")?;
    let nearest = node.string("nearest_mode", "round_prefer_floor")?;
    let x = need(ins, 0, "Resize")?;
    let scales = opt(ins, 2).filter(|t| t.numel() > 0);
    let sizes = opt(ins, 3).filter(|t| t.numel() > 0);
    if scales.is_some() && sizes.is_some() {
        return Err("onnx: Resize takes scales or sizes, not both".to_string());
    }
    let rank = x.shape.len();
    let out_shape: Vec<usize> = if let Some(sz) = sizes {
        let v = sz.ints()?;
        if v.len() != rank {
            return Err("onnx: Resize: sizes must have one value per dimension".to_string());
        }
        let mut out = Vec::with_capacity(rank);
        for &d in &v {
            out.push(usize::try_from(d).map_err(|_| "onnx: Resize: a size is negative".to_string())?);
        }
        out
    } else if let Some(sc) = scales {
        let v = sc.f32s()?;
        if v.len() != rank {
            return Err("onnx: Resize: scales must have one value per dimension".to_string());
        }
        let mut out = Vec::with_capacity(rank);
        for (i, &s) in v.iter().enumerate() {
            let d = (x.shape[i] as f64 * s as f64).floor();
            if !d.is_finite() || d < 0.0 || d > 4.0e9 {
                return Err("onnx: Resize: a scale gives a size that is not valid".to_string());
            }
            out.push(d as usize);
        }
        out
    } else {
        return Err("onnx: Resize needs scales or sizes".to_string());
    };
    let n = out_shape.iter().try_fold(1usize, |a, &d| a.checked_mul(d)).ok_or_else(|| "onnx: Resize: the output is too large".to_string())?;
    check_bytes(n, 4)?;
    let out = if mode == "linear" {
        let sc: Option<&[f32]> = match scales {
            Some(t) => Some(t.f32s()?),
            None => None,
        };
        ops_extra::resize_linear(x.f32s()?, &x.shape, &out_shape, sc, &coord)?
    } else {
        ops_nn::resize_nearest(x.f32s()?, &x.shape, &out_shape, &coord, &nearest)?
    };
    Tensor::new(out_shape, TensorData::F32(out))
}

pub(crate) fn layer_norm(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    if node.outputs.iter().skip(1).any(|o| !o.is_empty()) {
        return Err("onnx: LayerNormalization: the Mean and InvStdDev outputs are not supported".to_string());
    }
    let x = need(ins, 0, "LayerNormalization")?;
    let scale = need(ins, 1, "LayerNormalization")?;
    let bias = opt_f32(opt(ins, 2))?;
    let axis = node.int("axis", -1)?;
    let eps = node.float("epsilon", 1e-5)?;
    let out = ops_nn::layer_norm_checked(x.f32s()?, &x.shape, axis, scale.f32s()?, bias, eps)?;
    Tensor::new(x.shape.clone(), TensorData::F32(out))
}

/// Unpacks 4-bit values (the first element in the low nibble) into one `i8` each.
fn unpack4(p: &[u8], n: usize, signed: bool) -> Vec<i8> {
    (0..n)
        .map(|i| {
            let byte = p[i / 2];
            let nib = if i % 2 == 0 { byte & 0x0f } else { byte >> 4 };
            if signed && nib >= 8 {
                nib as i8 - 16
            } else {
                nib as i8
            }
        })
        .collect()
}

/// DequantizeLinear of int8, uint8, int4 and uint4 (per tensor, per axis or per block). The output has the type of the scale: a float16
/// scale gives a float16 result (rounded like the graph does), which the following `Cast` turns into float32.
pub(crate) fn dequantize_linear(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "DequantizeLinear")?;
    let scale = need(ins, 1, "DequantizeLinear")?;
    let zero = opt(ins, 2);
    let rank = x.shape.len() as i64;
    let block = node.int("block_size", 0)?;
    if block < 0 {
        return Err("onnx: DequantizeLinear: block_size cannot be negative".to_string());
    }
    let (sc, out_half): (Vec<f32>, bool) = match &scale.data {
        TensorData::F32(v) => (v.clone(), false),
        TensorData::F16(v) => (v.iter().map(|&h| ops_nn::f16_bits_to_f32(h)).collect(), true),
        _ => return Err(format!("onnx: DequantizeLinear: the scale must be float32 or float16, got {}", scale.type_name())),
    };
    let per_tensor = block == 0 && scale.numel() == 1;
    let mut axis: i64 = node.int("axis", 1)?;
    if axis < 0 {
        axis += rank;
    }
    if !per_tensor && (axis < 0 || axis >= rank) {
        return Err("onnx: DequantizeLinear: the axis is outside the rank".to_string());
    }
    let ax_opt: Option<i64> = if per_tensor { None } else { Some(axis) };
    let vals: Vec<f32> = match &x.data {
        TensorData::I8(q) => {
            let z: Option<&[i8]> = match zero {
                Some(t) => match &t.data {
                    TensorData::I8(v) => Some(v.as_slice()),
                    _ => return Err("onnx: DequantizeLinear: the zero point must have the type of the input".to_string()),
                },
                None => None,
            };
            if block > 0 {
                ops_nn::dequantize_linear_block_int8(q, &x.shape, &sc, z, axis, block as usize)?
            } else {
                ops_nn::dequantize_linear_int8_checked(q, &x.shape, &sc, z, ax_opt)?
            }
        }
        TensorData::U8(q) => {
            if block > 0 {
                return Err("onnx: DequantizeLinear: blocks of uint8 are not supported".to_string());
            }
            let z: Option<&[u8]> = match zero {
                Some(t) => match &t.data {
                    TensorData::U8(v) => Some(v.as_slice()),
                    _ => return Err("onnx: DequantizeLinear: the zero point must have the type of the input".to_string()),
                },
                None => None,
            };
            ops_nn::dequantize_linear_u8_checked(q, &x.shape, &sc, z, ax_opt)?
        }
        TensorData::I4(p) | TensorData::U4(p) => {
            let signed = matches!(x.data, TensorData::I4(_));
            let zp: Option<&[u8]> = match zero {
                Some(t) => match &t.data {
                    TensorData::I4(v) | TensorData::U4(v) => Some(v.as_slice()),
                    _ => return Err("onnx: DequantizeLinear: the zero point must have the type of the input".to_string()),
                },
                None => None,
            };
            if block > 0 {
                ops_nn::dequantize_linear_block_int4(p, &x.shape, &sc, zp, axis, block as usize, signed)?
            } else {
                let q = unpack4(p, x.numel(), signed);
                let z: Option<Vec<i8>> = match zp {
                    Some(zb) => {
                        if zb.len() < sc.len().div_ceil(2) {
                            return Err("onnx: DequantizeLinear: the zero point is shorter than the scale".to_string());
                        }
                        Some(unpack4(zb, sc.len(), signed))
                    }
                    None => None,
                };
                ops_nn::dequantize_linear_int8_checked(&q, &x.shape, &sc, z.as_deref(), ax_opt)?
            }
        }
        _ => return Err(format!("onnx: DequantizeLinear does not take {}", x.type_name())),
    };
    let data = if out_half { TensorData::F16(vals.iter().map(|&v| ops_nn::f32_to_f16_bits(v)).collect()) } else { TensorData::F32(vals) };
    Tensor::new(x.shape.clone(), data)
}

/// Pad with `mode = constant` (the default), `reflect` or `edge`.
pub(crate) fn pad(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let mode = node.string("mode", "constant")?;
    if mode != "reflect" && mode != "edge" && mode != "constant" {
        return Err(format!("onnx: Pad mode {mode} is not supported (only constant, reflect and edge)"));
    }
    let x = need(ins, 0, "Pad")?;
    let pads = match opt(ins, 1) {
        Some(t) => t.ints()?,
        None => node.ints("pads")?.ok_or_else(|| "onnx: Pad needs pads".to_string())?,
    };
    if opt(ins, 3).is_some() {
        return Err("onnx: Pad with an axes input is not supported".to_string());
    }
    if mode == "constant" {
        return super::ops_tts::pad_constant(x, &pads, opt(ins, 2));
    }
    let (out, sh) = if mode == "edge" { ops_extra::pad_edge(x.f32s()?, &x.shape, &pads)? } else { ops_nn::pad_reflect(x.f32s()?, &x.shape, &pads)? };
    Tensor::new(sh, TensorData::F32(out))
}

/// InstanceNormalization (float32 data; the float16 graphs reach it through the promotion).
pub(crate) fn instance_norm(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    ops_extra::instance_norm(node, ins)
}
