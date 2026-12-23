//! The eager executor (fork T1a): one node at a time, a table of values by name, a value is dropped after its last use.

use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};

use super::a40_onnx_plant;
use super::graph::{Graph, Node};
use super::ops_basic as b;
use super::tensor::R;
use super::types::Tensor;
use super::wire;

/// What an operator may need besides its inputs.
pub(crate) struct Ctx {
    /// The seed of the run (RandomNormalLike).
    pub seed: u64,
    /// Position of the node in the sorted graph.
    pub index: usize,
}

const BASIC_OPS: &[&str] = &[
    "Add", "Sub", "Mul", "Div", "Pow", "Sqrt", "Reciprocal", "Exp", "Sin", "Cos", "Atan", "Tanh", "Sigmoid", "Softplus", "LeakyRelu", "Relu", "Abs", "Neg",
    "Floor", "Round", "Min", "Max", "Clip", "Softmax", "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "And", "Not", "Where", "Cast",
    "Constant", "ConstantOfShape", "Shape", "Gather", "Slice", "Unsqueeze", "Squeeze", "Reshape", "Transpose", "Concat", "Expand", "Range", "CumSum",
    "Identity", "ReduceMean", "ReduceSum", "ReduceMax", "MatMul", "Gemm", "RandomNormalLike",
];

const NN_OPS: &[&str] = &["Conv", "ConvTranspose", "LSTM", "Resize", "LayerNormalization", "DequantizeLinear", "Pad"];

/// True when the interpreter implements the operator of that domain ("" and "ai.onnx" are the same domain).
pub(crate) fn supported(domain: &str, op: &str) -> bool {
    (domain.is_empty() || domain == "ai.onnx") && (BASIC_OPS.contains(&op) || NN_OPS.contains(&op))
}

fn one(r: R<Tensor>) -> R<Vec<Tensor>> {
    r.map(|t| vec![t])
}

/// Runs one node.
pub(crate) fn run_node(node: &Node, ins: &[Option<&Tensor>], ctx: &Ctx) -> R<Vec<Tensor>> {
    let op = node.op.as_str();
    let x = || b::need(ins, 0, op);
    let y = || b::need(ins, 1, op);
    match op {
        "Add" => one(b::arith(b::Arith::Add, x()?, y()?)),
        "Sub" => one(b::arith(b::Arith::Sub, x()?, y()?)),
        "Mul" => one(b::arith(b::Arith::Mul, x()?, y()?)),
        "Div" => one(b::arith(b::Arith::Div, x()?, y()?)),
        "Pow" => one(b::pow(x()?, y()?)),
        "Sqrt" => one(b::unary_f32(x()?, op, f32::sqrt)),
        "Reciprocal" => one(b::unary_f32(x()?, op, |v| 1.0 / v)),
        "Exp" => one(b::unary_f32(x()?, op, f32::exp)),
        "Sin" => one(b::unary_f32(x()?, op, f32::sin)),
        "Cos" => one(b::unary_f32(x()?, op, f32::cos)),
        "Atan" => one(b::unary_f32(x()?, op, f32::atan)),
        "Tanh" => one(b::unary_f32(x()?, op, f32::tanh)),
        "Sigmoid" => one(b::unary_f32(x()?, op, |v| 1.0 / (1.0 + (-v).exp()))),
        "Softplus" => one(b::unary_f32(x()?, op, b::softplus)),
        "LeakyRelu" => {
            let alpha = node.float("alpha", 0.01)?;
            one(b::unary_f32(x()?, op, move |v| if v < 0.0 { alpha * v } else { v }))
        }
        "Relu" => one(b::unary_f32(x()?, op, |v| if v > 0.0 { v } else { 0.0 })),
        "Abs" => one(b::unary_f32(x()?, op, f32::abs)),
        "Neg" => one(b::unary_f32(x()?, op, |v| -v)),
        "Floor" => one(b::unary_f32(x()?, op, f32::floor)),
        "Round" => one(b::unary_f32(x()?, op, b::round_half_even)),
        "Min" => one(b::minmax(ins, false, op)),
        "Max" => one(b::minmax(ins, true, op)),
        "Clip" => one(b::clip(node, ins)),
        "Softmax" => one(b::softmax(node, x()?)),
        "Equal" => one(b::compare(b::Cmp::Eq, x()?, y()?)),
        "Greater" => one(b::compare(b::Cmp::Gt, x()?, y()?)),
        "GreaterOrEqual" => one(b::compare(b::Cmp::Ge, x()?, y()?)),
        "Less" => one(b::compare(b::Cmp::Lt, x()?, y()?)),
        "LessOrEqual" => one(b::compare(b::Cmp::Le, x()?, y()?)),
        "And" => one(b::and(x()?, y()?)),
        "Not" => one(b::not(x()?)),
        "Where" => one(b::where_op(x()?, y()?, b::need(ins, 2, op)?)),
        "Cast" => one(b::cast_op(node, x()?)),
        "Constant" => one(b::constant(node)),
        "ConstantOfShape" => one(b::constant_of_shape(node, x()?)),
        "Shape" => one(b::shape_op(node, x()?)),
        "Gather" => one(b::gather(node, x()?, y()?)),
        "Slice" => one(b::slice(node, ins)),
        "Unsqueeze" => one(b::unsqueeze(node, ins)),
        "Squeeze" => one(b::squeeze(node, ins)),
        "Reshape" => one(b::reshape(node, x()?, y()?)),
        "Transpose" => one(b::transpose(node, x()?)),
        "Concat" => one(b::concat(node, ins)),
        "Expand" => one(b::expand(x()?, y()?)),
        "Range" => one(b::range(x()?, y()?, b::need(ins, 2, op)?)),
        "CumSum" => one(b::cumsum(node, x()?, y()?)),
        "Identity" => one(Ok(x()?.clone())),
        "ReduceMean" => one(b::reduce(node, ins, b::Red::Mean)),
        "ReduceSum" => one(b::reduce(node, ins, b::Red::Sum)),
        "ReduceMax" => one(b::reduce(node, ins, b::Red::Max)),
        "MatMul" => one(b::matmul(x()?, y()?)),
        "Gemm" => one(b::gemm(node, ins)),
        "RandomNormalLike" => one(b::random_normal_like(node, x()?, ctx)),
        "Conv" => one(wire::conv(node, ins)),
        "ConvTranspose" => one(wire::conv_transpose(node, ins)),
        "LSTM" => wire::lstm(node, ins),
        "Resize" => one(wire::resize(node, ins)),
        "LayerNormalization" => one(wire::layer_norm(node, ins)),
        "DequantizeLinear" => one(wire::dequantize_linear(node, ins)),
        "Pad" => one(wire::pad(node, ins)),
        _ => Err(format!("onnx: unsupported operator {op}")),
    }
}

/// Runs the graph. Returns the graph outputs (in the declared order) and the values of the names in `keep` (which are never freed).
pub(crate) fn run_graph(
    g: &Graph,
    inputs: &[(&str, Tensor)],
    seed: u64,
    cancel: &AtomicBool,
    keep: &[&str],
) -> R<(Vec<(String, Tensor)>, Vec<(String, Tensor)>)> {
    let mut vals: HashMap<String, Tensor> = HashMap::new();
    for (n, t) in inputs {
        vals.insert((*n).to_string(), t.clone());
    }
    let keep_set: HashSet<&str> = keep.iter().copied().collect();
    let out_set: HashSet<&str> = g.outputs.iter().map(|o| o.name.as_str()).collect();
    let mut traced: Vec<(String, Tensor)> = Vec::new();
    for (i, node) in g.nodes.iter().enumerate() {
        if cancel.load(Ordering::Relaxed) && !a40_onnx_plant(25) {
            return Err("onnx: cancelled".to_string());
        }
        let outs = {
            let mut ins: Vec<Option<&Tensor>> = Vec::with_capacity(node.inputs.len());
            for nm in &node.inputs {
                if nm.is_empty() {
                    ins.push(None);
                    continue;
                }
                let t = vals.get(nm).or_else(|| g.inits.get(nm)).ok_or_else(|| format!("onnx: value {nm} is not available for node {i} ({})", node.op))?;
                ins.push(Some(t));
            }
            let label = if node.name.is_empty() { String::new() } else { format!(" {}", node.name) };
            run_node(node, &ins, &Ctx { seed, index: i }).map_err(|e| format!("{e} [node {i}: {}{}]", node.op, label))?
        };
        let produced = outs.len();
        for (j, name) in node.outputs.iter().enumerate() {
            if !name.is_empty() && j >= produced {
                return Err(format!("onnx: node {i} ({}) declares output {j} ({name}) that the interpreter does not produce", node.op));
            }
        }
        for (j, t) in outs.into_iter().enumerate() {
            let name = match node.outputs.get(j) {
                Some(n) if !n.is_empty() => n,
                _ => continue,
            };
            if keep_set.contains(name.as_str()) {
                traced.push((name.clone(), t.clone()));
            }
            vals.insert(name.clone(), t);
        }
        for name in &g.free_after[i] {
            if !keep_set.contains(name.as_str()) {
                vals.remove(name);
            }
        }
        if a40_onnx_plant(12) {
            // the planted defect: every input of the node is dropped right after its first user
            for nm in &node.inputs {
                if !nm.is_empty() && !out_set.contains(nm.as_str()) && !keep_set.contains(nm.as_str()) {
                    vals.remove(nm);
                }
            }
        }
    }
    let mut outs: Vec<(String, Tensor)> = Vec::with_capacity(g.outputs.len());
    for spec in &g.outputs {
        let t = vals.get(&spec.name).or_else(|| g.inits.get(&spec.name)).ok_or_else(|| format!("onnx: graph output {} was not computed", spec.name))?;
        outs.push((spec.name.clone(), t.clone()));
    }
    Ok((outs, traced))
}
