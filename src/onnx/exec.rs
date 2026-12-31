//! The eager executor (fork T1a): one node at a time, a table of values by name, a value is dropped after its last use.
//! a41 (Canora): a value is a tensor or a sequence of tensors (`Value`), `If` and `Loop` run their sub-graphs in a frame that can read the
//! values of the enclosing frames by name, and an operator that computes on floats runs in float32 when its inputs are float16
//! (`fp16.rs`).

use std::cell::Cell;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use super::fp16::{demote, promote, F32Cache};
use super::graph::{all_inputs, Graph, Node};
use super::proto::{GraphProto, MAX_SUBGRAPH_DEPTH};
use super::tensor::R;
use super::types::{Tensor, TensorData};
use super::{a40_onnx_plant, a41_canora_plant};
use super::{conv2d, ops_seg, pool, resize2d, shuffle};
use super::{ops_basic as b, ops_extra as ex, ops_seq as sq, ops_tts as tt, wire};

/// What an operator may need besides its inputs.
pub(crate) struct Ctx {
    /// The seed of the run (RandomNormalLike, RandomUniformLike).
    pub seed: u64,
    /// Position of the node in the sorted graph.
    pub index: usize,
}

/// The most iterations one Loop may run.
pub(crate) const MAX_LOOP_TRIP: i64 = 1_000_000;
/// The most iterations all the Loops of one run may add up to.
const MAX_LOOP_STEPS: u64 = 10_000_000;

const BASIC_OPS: &[&str] = &[
    "Add", "Sub", "Mul", "Div", "Pow", "Sqrt", "Reciprocal", "Exp", "Sin", "Cos", "Atan", "Tanh", "Sigmoid", "Softplus", "LeakyRelu", "Relu", "Abs", "Neg",
    "Floor", "Round", "Min", "Max", "Clip", "Softmax", "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "And", "Not", "Where", "Cast",
    "Constant", "ConstantOfShape", "Shape", "Gather", "Slice", "Unsqueeze", "Squeeze", "Reshape", "Transpose", "Concat", "Expand", "Range", "CumSum",
    "Identity", "ReduceMean", "ReduceSum", "ReduceMax", "MatMul", "Gemm", "RandomNormalLike",
];

const NN_OPS: &[&str] = &["Conv", "ConvTranspose", "LSTM", "Resize", "LayerNormalization", "DequantizeLinear", "Pad"];

/// Added by a41 for the Canora graph.
const EXTRA_OPS: &[&str] = &[
    "InstanceNormalization", "ReduceProd", "ScatterElements", "ScatterND", "TopK", "RandomUniformLike", "Loop", "If", "SequenceEmpty", "SequenceInsert",
    "SequenceAt", "SplitToSequence", "ConcatFromSequence",
];

/// Added by a43 for the Supertonic graphs.
const TTS_OPS: &[&str] = &["Erf", "PRelu", "Split", "Tile", "BatchNormalization"];

/// Added by a56 for the image models (U2-Net, Real-ESRGAN): the 2-D pools, Upsample, DepthToSpace, SpaceToDepth and the hard activations
/// (Conv, ConvTranspose, Resize and Pad are in `NN_OPS`; they take the 2-D path when the input has four dimensions).
const IMG_OPS: &[&str] = &["MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "Upsample", "DepthToSpace", "SpaceToDepth", "HardSigmoid", "HardSwish"];

/// The operators that compute on floats: given float16 inputs they run in float32 and their float outputs are rounded back to float16.
/// The others move data (Gather, Slice, Concat, Where, ...) or convert it (Cast, DequantizeLinear) and keep the type they got.
const PROMOTE_F16: &[&str] = &[
    "Add", "Sub", "Mul", "Div", "Pow", "Sqrt", "Reciprocal", "Exp", "Sin", "Cos", "Atan", "Tanh", "Sigmoid", "Softplus", "LeakyRelu", "Relu", "Abs", "Neg",
    "Floor", "Round", "Min", "Max", "Clip", "Softmax", "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual", "CumSum", "ReduceMean", "ReduceSum",
    "ReduceMax", "ReduceProd", "MatMul", "Gemm", "Conv", "ConvTranspose", "LSTM", "Resize", "LayerNormalization", "InstanceNormalization", "Pad", "TopK",
    "ScatterElements", "ScatterND", "MaxPool", "AveragePool", "GlobalAveragePool", "GlobalMaxPool", "Upsample", "HardSigmoid", "HardSwish",
    "STFT", "NonZero",
];

/// True when the interpreter implements the operator of that domain ("" and "ai.onnx" are the same domain).
pub(crate) fn supported(domain: &str, op: &str) -> bool {
    (domain.is_empty() || domain == "ai.onnx") && (BASIC_OPS.contains(&op) || NN_OPS.contains(&op) || EXTRA_OPS.contains(&op) || TTS_OPS.contains(&op) || IMG_OPS.contains(&op) || super::ops_diar::OPS.contains(&op) || super::ops_stft::OPS.contains(&op) || super::ops_vits::OPS.contains(&op) || ops_seg::SEG_OPS.contains(&op))
}

fn one(r: R<Tensor>) -> R<Vec<Tensor>> {
    r.map(|t| vec![t])
}

/// Runs one node that works on tensors only (no sequences, no sub-graphs).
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
        // PyTorch exports atan2(y, x) as Atan(y / x) with Where for the signs and NO case for x = 0 and y = 0: there 0 / 0 is NaN and the original function gives 0.
        // In float16 that case does happen (the real part of a quiet frame rounds to exactly 0 at the Nyquist bin, whose imaginary part is always 0), so an Atan of a NaN
        // is 0 here (no model run by Buriti uses a NaN that comes out of an Atan)
        "Atan" => one(b::unary_f32(x()?, op, |v| if v.is_nan() && !a41_canora_plant(35) { 0.0 } else { v.atan() })),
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
        "ReduceProd" => one(b::reduce(node, ins, b::Red::Prod)),
        "MatMul" => one(b::matmul(x()?, y()?)),
        "Gemm" => one(b::gemm(node, ins)),
        "RandomNormalLike" => one(b::random_normal_like(node, x()?, ctx)),
        "RandomUniformLike" => one(ex::random_uniform_like(node, x()?, ctx)),
        "InstanceNormalization" => one(wire::instance_norm(node, ins)),
        "TopK" => ex::top_k(node, ins),
        "ScatterElements" => one(ex::scatter_elements(node, ins)),
        "ScatterND" => one(ex::scatter_nd(node, ins)),
        "Conv" => one(conv2d::conv_any(node, ins)),
        "ConvTranspose" => one(conv2d::conv_transpose_any(node, ins)),
        "LSTM" => wire::lstm(node, ins),
        "Resize" => one(resize2d::resize_any(node, ins)),
        "Upsample" => one(resize2d::upsample(node, ins)),
        "LogSoftmax" | "Flatten" => one(super::ops_diar::run(node, x()?)),
        "MaxPool" => super::ops_diar::max_pool_any(node, ins),
        "AveragePool" => one(pool::average_pool(node, ins)),
        "GlobalAveragePool" => one(pool::global_pool(x()?, false)),
        "GlobalMaxPool" => one(pool::global_pool(x()?, true)),
        "DepthToSpace" => one(shuffle::depth_to_space(node, x()?)),
        "SpaceToDepth" => one(shuffle::space_to_depth(node, x()?)),
        "HardSigmoid" => one(shuffle::hard_sigmoid(node, x()?)),
        "HardSwish" => one(shuffle::hard_swish(x()?)),
        "LayerNormalization" => one(wire::layer_norm(node, ins)),
        "DequantizeLinear" => one(wire::dequantize_linear(node, ins)),
        "Pad" => one(wire::pad(node, ins)),
        "Erf" => one(tt::erf(x()?)),
        "PRelu" => one(tt::prelu(x()?, y()?)),
        "Split" => tt::split(node, ins),
        "Tile" => one(tt::tile(x()?, y()?)),
        "BatchNormalization" => one(tt::batch_norm(node, ins)),
        "STFT" | "NonZero" => one(super::ops_stft::run(node, ins)), // a71: Kokoro
        "Ceil" | "GatherND" | "GatherElements" | "ReduceL2" => one(super::ops_vits::run(node, ins)), // a74: the VITS voices
        _ if ops_seg::SEG_OPS.contains(&op) => ops_seg::run(node, ins), // a70: BEN3 and SAM 2.1
        _ => Err(format!("onnx: unsupported operator {op}")),
    }
}

// ------------------------------------------------------------------------------------------------ values and frames

/// What a name stands for during a run: a tensor, or a sequence of tensors.
#[derive(Clone, Debug)]
pub(crate) enum Value {
    T(Tensor),
    S(Vec<Tensor>),
}

/// Where a lookup found a value: a computed value, or an initializer of the main graph (its name is the key of the float32 cache).
enum Found<'s> {
    V(&'s Value),
    I(&'s Tensor),
}

/// The values of one graph while it runs. A sub-graph has the frame of the graph around it as `parent` and reads its values by name.
struct Frame<'a> {
    vals: HashMap<String, Value>,
    inits: Option<&'a HashMap<String, Tensor>>,
    parent: Option<&'a Frame<'a>>,
}

impl<'a> Frame<'a> {
    fn find<'s>(&'s self, name: &str) -> Option<Found<'s>> {
        if let Some(v) = self.vals.get(name) {
            return Some(Found::V(v));
        }
        if let Some(t) = self.inits.and_then(|m| m.get(name)) {
            return Some(Found::I(t));
        }
        match self.parent {
            Some(p) => p.find(name),
            None => None,
        }
    }
}

/// What every node of a run shares.
#[derive(Clone, Copy)]
struct Rt<'a> {
    seed: u64,
    cancel: &'a AtomicBool,
    cache: &'a F32Cache,
    /// see `Session::compute_in_f32`
    wide: bool,
    depth: usize,
    steps: &'a Cell<u64>,
}

impl<'a> Rt<'a> {
    /// The context of a sub-graph run one level down.
    fn deeper(&self) -> R<Rt<'a>> {
        if self.depth + 1 > MAX_SUBGRAPH_DEPTH {
            return Err(format!("onnx: sub-graphs are nested deeper than {MAX_SUBGRAPH_DEPTH} levels"));
        }
        Ok(Rt { depth: self.depth + 1, ..*self })
    }

    fn check_cancel(&self) -> R<()> {
        if self.cancel.load(Ordering::Relaxed) && !a40_onnx_plant(25) {
            return Err("onnx: cancelled".to_string());
        }
        Ok(())
    }
}

fn tensor_input<'s>(frame: &'s Frame<'_>, node: &Node, k: usize) -> R<&'s Tensor> {
    let nm = node.inputs.get(k).filter(|s| !s.is_empty()).ok_or_else(|| format!("onnx: {} needs input {k}", node.op))?;
    match frame.find(nm) {
        Some(Found::V(Value::T(t))) | Some(Found::I(t)) => Ok(t),
        Some(Found::V(Value::S(_))) => Err(format!("onnx: input {k} ({nm}) of {} is a sequence, a tensor is needed", node.op)),
        None => Err(format!("onnx: value {nm} is not available for {}", node.op)),
    }
}

fn opt_tensor_input<'s>(frame: &'s Frame<'_>, node: &Node, k: usize) -> R<Option<&'s Tensor>> {
    match node.inputs.get(k) {
        Some(nm) if !nm.is_empty() => tensor_input(frame, node, k).map(Some),
        _ => Ok(None),
    }
}

fn seq_input<'s>(frame: &'s Frame<'_>, node: &Node, k: usize) -> R<&'s [Tensor]> {
    let nm = node.inputs.get(k).filter(|s| !s.is_empty()).ok_or_else(|| format!("onnx: {} needs input {k}", node.op))?;
    match frame.find(nm) {
        Some(Found::V(Value::S(s))) => Ok(s.as_slice()),
        Some(_) => Err(format!("onnx: input {k} ({nm}) of {} must be a sequence", node.op)),
        None => Err(format!("onnx: value {nm} is not available for {}", node.op)),
    }
}

fn value_of(frame: &Frame<'_>, name: &str) -> R<Value> {
    match frame.find(name) {
        Some(Found::V(v)) => Ok(v.clone()),
        Some(Found::I(t)) => Ok(Value::T(t.clone())),
        None => Err(format!("onnx: value {name} is not available")),
    }
}

// ------------------------------------------------------------------------------------------------ one node

/// Runs one node in a frame and returns its outputs.
fn exec_node(rt: &Rt<'_>, node: &Node, i: usize, frame: &Frame<'_>) -> R<Vec<Value>> {
    match node.op.as_str() {
        "If" => exec_if(rt, node, frame),
        "Loop" => exec_loop(rt, node, frame),
        "SequenceEmpty" => {
            sq::sequence_empty_check(node)?;
            Ok(vec![Value::S(Vec::new())])
        }
        "SequenceInsert" => {
            let seq = seq_input(frame, node, 0)?;
            let t = tensor_input(frame, node, 1)?;
            let pos = opt_tensor_input(frame, node, 2)?;
            Ok(vec![Value::S(sq::sequence_insert(seq.to_vec(), t.clone(), pos)?)])
        }
        "SequenceAt" => {
            let seq = seq_input(frame, node, 0)?;
            let pos = tensor_input(frame, node, 1)?;
            Ok(vec![Value::T(sq::sequence_at(seq, pos)?)])
        }
        "SplitToSequence" => {
            let x = tensor_input(frame, node, 0)?;
            let split = opt_tensor_input(frame, node, 1)?;
            Ok(vec![Value::S(sq::split_to_sequence(node, x, split)?)])
        }
        "ConcatFromSequence" => {
            let seq = seq_input(frame, node, 0)?;
            Ok(vec![Value::T(sq::concat_from_sequence(node, seq)?)])
        }
        _ => exec_tensor_op(rt, node, i, frame),
    }
}

fn is_f16(t: &Tensor) -> bool {
    matches!(t.data, TensorData::F16(_))
}

/// An operator on tensors, with the float16 promotion.
fn exec_tensor_op(rt: &Rt<'_>, node: &Node, i: usize, frame: &Frame<'_>) -> R<Vec<Value>> {
    let n = node.inputs.len();
    let mut orig: Vec<Option<&Tensor>> = Vec::with_capacity(n);
    let mut init_name: Vec<Option<&str>> = Vec::with_capacity(n);
    for (k, nm) in node.inputs.iter().enumerate() {
        if nm.is_empty() {
            orig.push(None);
            init_name.push(None);
            continue;
        }
        match frame.find(nm) {
            Some(Found::V(Value::T(t))) => {
                orig.push(Some(t));
                init_name.push(None);
            }
            Some(Found::I(t)) => {
                orig.push(Some(t));
                init_name.push(Some(nm.as_str()));
            }
            Some(Found::V(Value::S(_))) => return Err(format!("onnx: input {k} ({nm}) of {} is a sequence, a tensor is needed", node.op)),
            None => return Err(format!("onnx: value {nm} is not available for node {i} ({})", node.op)),
        }
    }
    let promotable = PROMOTE_F16.contains(&node.op.as_str()) && !a41_canora_plant(19);
    // in the wide mode a Cast to float16 goes to float32 (rounding first would lose what the mode keeps)
    if rt.wide && node.op == "Cast" && node.int("to", 0)? == 10 && !a41_canora_plant(37) {
        let x = orig.first().copied().flatten().ok_or("onnx: Cast needs an input")?;
        return Ok(vec![Value::T(b::cast_tensor(x, 1)?)]);
    }
    // in the wide mode the operators that only move data widen too, so a value never meets another of the other type
    let any_f16 = (promotable || rt.wide) && orig.iter().flatten().any(|t| is_f16(t));
    let ctx = Ctx { seed: rt.seed, index: i };
    if !any_f16 {
        let outs = run_node(node, &orig, &ctx)?;
        if nan_trace_on() {
            check_finite(node, &orig, &outs)?;
        }
        // a Constant, a ConstantOfShape or a Cast to float16 makes a float16 value from no float16 input
        let outs = if rt.wide { outs.iter().map(promote).collect::<R<Vec<_>>>()? } else { outs };
        return Ok(outs.into_iter().map(Value::T).collect());
    }
    // the float16 inputs are widened (an initializer through the cache), the operator runs in float32, the float outputs go back to float16
    let mut held: Vec<Option<Arc<Tensor>>> = Vec::with_capacity(n);
    for (k, t) in orig.iter().enumerate() {
        held.push(match t {
            Some(t) if is_f16(t) && !(a41_canora_plant(20) && k > 0) => Some(match init_name[k] {
                Some(nm) => rt.cache.get(nm, t)?,
                None => Arc::new(promote(t)?),
            }),
            _ => None,
        });
    }
    let ins: Vec<Option<&Tensor>> = orig.iter().zip(held.iter()).map(|(o, h)| match h {
        Some(a) => Some(&**a),
        None => *o,
    }).collect();
    let back = if rt.wide {
        false
    } else if a41_canora_plant(34) { orig.iter().flatten().last().is_some_and(|t| is_f16(t)) } else { orig.first().copied().flatten().is_some_and(is_f16) };
    let outs = run_node(node, &ins, &ctx)?;
    // the check looks at the value AFTER the rounding to float16 (an overflow to infinity happens there)
    let outs: Vec<Tensor> = outs.into_iter().map(|t| if back { demote(t) } else { t }).collect();
    if nan_trace_on() {
        check_finite(node, &ins, &outs)?;
    }
    Ok(outs.into_iter().map(Value::T).collect())
}

/// Diagnosis (0.9.1): with the environment variable  a run stops at the FIRST node whose float output holds a value that is
/// not a number or is infinite, and says which node it is and what its inputs looked like. Read once per process; only by environment variable.
fn nan_trace_on() -> bool {
    use std::sync::OnceLock;
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("BURITI_ONNX_NAN").is_ok_and(|v| v == "1"))
}

/// (count of values that are not finite, the largest finite absolute value) of a float tensor;  for the other types.
fn float_stats(t: &Tensor) -> Option<(usize, f32)> {
    float_stats_at(t).map(|(b, m, _)| (b, m))
}

/// Like , and the flat index of the FIRST value that is not finite (0 when there is none).
fn float_stats_at(t: &Tensor) -> Option<(usize, f32, usize)> {
    let mut bad = 0usize;
    let mut big = 0f32;
    let mut first = 0usize;
    let mut n = 0usize;
    let mut see = |v: f32| {
        if v.is_finite() {
            big = big.max(v.abs());
        } else {
            if bad == 0 {
                first = n;
            }
            bad += 1;
        }
        n += 1;
    };
    match &t.data {
        TensorData::F32(v) => v.iter().for_each(|&x| see(x)),
        TensorData::F16(v) => v.iter().for_each(|&h| see(super::ops_nn::f16_bits_to_f32(h))),
        _ => return None,
    }
    Some((bad, big, first))
}

fn check_finite(node: &Node, ins: &[Option<&Tensor>], outs: &[Tensor]) -> R<()> {
    use std::sync::atomic::{AtomicUsize, Ordering as O};
    static LOGGED: AtomicUsize = AtomicUsize::new(0);
    // a graph may compute a non-finite value on purpose (atan2 as Atan(y / x) and a Where that masks the zero of x): the run goes on, and the
    // FIRST 80 nodes with a non-finite output go to the developer log, so the chain can be read from where it starts to where it leaks
    for (k, o) in outs.iter().enumerate() {
        if let Some((bad, _, first)) = float_stats_at(o) {
            if bad > 0 && LOGGED.fetch_add(1, O::Relaxed) < 80 {
                let seen: Vec<String> = ins
                    .iter()
                    .enumerate()
                    .map(|(i, t)| match t.and_then(|t| float_stats(t).map(|s| (t, s))) {
                        Some((t, (b, big))) => format!("in{i} {:?} {b} bad max {big}", t.shape),
                        None => format!("in{i} -"),
                    })
                    .collect();
                crate::devpanel::log(format!("[onnx] non-finite: {} ({}) out{k} {:?} {bad} bad, the first at flat index {first}; {}", node.name, node.op, o.shape, seen.join("; ")));
            }
        }
    }
    Ok(())
}

// ------------------------------------------------------------------------------------------------ sub-graphs

/// Runs a sub-graph in a new frame whose parent is `parent`; `inputs` go to the graph inputs in order. Returns the graph outputs.
fn run_subgraph(rt: &Rt<'_>, sg: &GraphProto, parent: &Frame<'_>, inputs: Vec<Value>) -> R<Vec<Value>> {
    let rt2 = rt.deeper()?;
    if sg.inputs.len() != inputs.len() {
        return Err(format!("onnx: a sub-graph takes {} inputs, {} were given", sg.inputs.len(), inputs.len()));
    }
    let mut child = Frame { vals: HashMap::new(), inits: None, parent: if a41_canora_plant(21) { None } else { Some(parent) } };
    for (spec, v) in sg.inputs.iter().zip(inputs) {
        child.vals.insert(spec.name.clone(), v);
    }
    for (name, t) in &sg.initializers {
        child.vals.insert(name.clone(), Value::T(t.clone()));
    }
    // the last node that reads each value: a sequence that nobody reads again is extended in place
    let mut last_use: HashMap<String, usize> = HashMap::new();
    for (k, node) in sg.nodes.iter().enumerate() {
        for nm in all_inputs(node) {
            last_use.insert(nm, k);
        }
    }
    let out_names: HashSet<&str> = sg.outputs.iter().map(|o| o.name.as_str()).collect();
    for (k, node) in sg.nodes.iter().enumerate() {
        rt2.check_cancel()?;
        let label = |e: String| format!("{e} [sub-graph node {k}: {}]", node.op);
        let mut outs: Option<Vec<Value>> = None;
        if node.op == "SequenceInsert" {
            outs = insert_in_place(&mut child, node, k, &last_use, &out_names).map_err(label)?;
        }
        let outs = match outs {
            Some(o) => o,
            None => exec_node(&rt2, node, k, &child).map_err(label)?,
        };
        for (j, v) in outs.into_iter().enumerate() {
            if let Some(name) = node.outputs.get(j).filter(|s| !s.is_empty()) {
                child.vals.insert(name.clone(), v);
            }
        }
    }
    // the outputs: moved out of the frame when they are named once, copied otherwise (an output may be a value of an enclosing graph)
    let mut result: Vec<Value> = Vec::with_capacity(sg.outputs.len());
    for (j, o) in sg.outputs.iter().enumerate() {
        let repeated = sg.outputs.iter().enumerate().any(|(j2, o2)| j2 > j && o2.name == o.name);
        let v = if repeated { None } else { child.vals.remove(&o.name) };
        match v {
            Some(v) => result.push(v),
            None => result.push(value_of(&child, &o.name).map_err(|e| format!("{e} (output of a sub-graph)"))?),
        }
    }
    Ok(result)
}

/// SequenceInsert that takes the sequence out of the frame when this node is the last reader of it (no copy of the whole sequence).
fn insert_in_place(child: &mut Frame<'_>, node: &Node, k: usize, last_use: &HashMap<String, usize>, out_names: &HashSet<&str>) -> R<Option<Vec<Value>>> {
    let name = match node.inputs.first() {
        Some(n) if !n.is_empty() => n,
        _ => return Ok(None),
    };
    if (last_use.get(name.as_str()) != Some(&k) && !a41_canora_plant(22)) || out_names.contains(name.as_str()) || !matches!(child.vals.get(name.as_str()), Some(Value::S(_))) {
        return Ok(None);
    }
    let t = tensor_input(child, node, 1)?.clone();
    let pos = opt_tensor_input(child, node, 2)?.cloned();
    let seq = match child.vals.remove(name.as_str()) {
        Some(Value::S(s)) => s,
        _ => return Ok(None),
    };
    Ok(Some(vec![Value::S(sq::sequence_insert(seq, t, pos.as_ref())?)]))
}

fn one_bool(t: &Tensor, what: &str) -> R<bool> {
    let v = t.bools().map_err(|_| format!("onnx: {what} must be a bool tensor, got {}", t.type_name()))?;
    if v.len() != 1 {
        return Err(format!("onnx: {what} must hold one value, its shape is {:?}", t.shape));
    }
    Ok(v[0])
}

fn exec_if(rt: &Rt<'_>, node: &Node, frame: &Frame<'_>) -> R<Vec<Value>> {
    let c = one_bool(tensor_input(frame, node, 0)?, "the condition of If")?;
    let take_then = c != a41_canora_plant(23);
    let key = if take_then { "then_branch" } else { "else_branch" };
    let sg = node.graph_attr(key)?.ok_or_else(|| format!("onnx: If needs the graph attribute {key}"))?;
    let outs = run_subgraph(rt, sg, frame, Vec::new())?;
    if node.outputs.len() > outs.len() {
        return Err(format!("onnx: If declares {} outputs, the branch gives {}", node.outputs.len(), outs.len()));
    }
    Ok(outs)
}

fn exec_loop(rt: &Rt<'_>, node: &Node, frame: &Frame<'_>) -> R<Vec<Value>> {
    let body = node.graph_attr("body")?.ok_or_else(|| "onnx: Loop needs the graph attribute body".to_string())?;
    let max_trip: Option<i64> = match opt_tensor_input(frame, node, 0)? {
        Some(t) => {
            let m = t.scalar_i64()?;
            if m < 0 {
                return Err(format!("onnx: Loop: the trip count {m} is negative"));
            }
            if m > MAX_LOOP_TRIP {
                return Err(format!("onnx: Loop: the trip count {m} is above the limit of {MAX_LOOP_TRIP}"));
            }
            Some(m)
        }
        None => None,
    };
    let mut cond = match opt_tensor_input(frame, node, 1)? {
        Some(t) => one_bool(t, "the condition of Loop")?,
        None => true,
    };
    let n_carried = node.inputs.len().saturating_sub(2);
    let mut carried: Vec<Value> = Vec::with_capacity(n_carried);
    for k in 0..n_carried {
        let nm = &node.inputs[2 + k];
        if nm.is_empty() {
            return Err("onnx: Loop: a loop-carried input has no name".to_string());
        }
        carried.push(value_of(frame, nm)?);
    }
    if body.inputs.len() != 2 + n_carried {
        return Err(format!("onnx: Loop: the body takes {} inputs, the node gives {} (iteration, condition and {n_carried} carried values)", body.inputs.len(), 2 + n_carried));
    }
    if body.outputs.len() < 1 + n_carried {
        return Err(format!("onnx: Loop: the body gives {} outputs, it needs at least {} (condition and the carried values)", body.outputs.len(), 1 + n_carried));
    }
    let n_scan = body.outputs.len() - 1 - n_carried;
    let initial: Vec<Value> = if a41_canora_plant(24) { carried.clone() } else { Vec::new() };
    let mut scans: Vec<Vec<Tensor>> = vec![Vec::new(); n_scan];
    let mut iter: i64 = 0;
    loop {
        let more_trips = match max_trip {
            Some(m) => iter < (if a41_canora_plant(25) { m + 1 } else { m }),
            None => true,
        };
        let go = if a41_canora_plant(26) { more_trips } else { cond && more_trips };
        if !go {
            break;
        }
        if iter >= MAX_LOOP_TRIP {
            return Err(format!("onnx: Loop: more than {MAX_LOOP_TRIP} iterations"));
        }
        let total = rt.steps.get() + 1;
        if total > MAX_LOOP_STEPS {
            return Err(format!("onnx: the Loops of this run passed {MAX_LOOP_STEPS} iterations in all"));
        }
        rt.steps.set(total);
        rt.check_cancel()?;
        let mut args: Vec<Value> = Vec::with_capacity(2 + n_carried);
        args.push(Value::T(Tensor::of_i64(Vec::new(), vec![iter])));
        args.push(Value::T(Tensor::of_bool(Vec::new(), vec![cond])));
        if a41_canora_plant(24) {
            args.extend(initial.iter().cloned());
        } else {
            args.append(&mut carried);
        }
        let mut outs = run_subgraph(rt, body, frame, args)?;
        if outs.len() != 1 + n_carried + n_scan {
            return Err("onnx: Loop: the body gave a wrong number of outputs".to_string());
        }
        let scan_vals: Vec<Value> = outs.split_off(1 + n_carried);
        let new_carried: Vec<Value> = outs.split_off(1);
        let cond_v = outs.pop().ok_or_else(|| "onnx: Loop: the body gave no condition".to_string())?;
        cond = match cond_v {
            Value::T(t) => one_bool(&t, "the condition the body of Loop gives")?,
            Value::S(_) => return Err("onnx: Loop: the condition the body gives is a sequence".to_string()),
        };
        carried = new_carried;
        for (s, v) in scans.iter_mut().zip(scan_vals) {
            match v {
                Value::T(t) => s.push(t),
                Value::S(_) => return Err("onnx: Loop: a scan output cannot be a sequence".to_string()),
            }
        }
        iter += 1;
    }
    let mut result: Vec<Value> = carried;
    for s in &scans {
        result.push(Value::T(sq::stack_scan(s)?));
    }
    Ok(result)
}

// ------------------------------------------------------------------------------------------------ the whole graph

/// Runs the graph. Returns the graph outputs (in the declared order) and the values of the names in `keep` (which are never freed).
pub(crate) fn run_graph(
    g: &Graph,
    inputs: &[(&str, Tensor)],
    seed: u64,
    cancel: &AtomicBool,
    keep: &[&str],
) -> R<(Vec<(String, Tensor)>, Vec<(String, Tensor)>)> {
    let steps: Cell<u64> = Cell::new(0);
    let rt = Rt { seed, cancel, cache: &g.f32_cache, wide: g.wide, depth: 0, steps: &steps };
    let mut frame = Frame { vals: HashMap::new(), inits: Some(&g.inits), parent: None };
    for (n, t) in inputs {
        frame.vals.insert((*n).to_string(), Value::T(t.clone()));
    }
    let keep_set: HashSet<&str> = keep.iter().copied().collect();
    let out_set: HashSet<&str> = g.outputs.iter().map(|o| o.name.as_str()).collect();
    let mut traced: Vec<(String, Tensor)> = Vec::new();
    for (i, node) in g.nodes.iter().enumerate() {
        rt.check_cancel()?;
        let outs = {
            let label = if node.name.is_empty() { String::new() } else { format!(" {}", node.name) };
            exec_node(&rt, node, i, &frame).map_err(|e| format!("{e} [node {i}: {}{}]", node.op, label))?
        };
        let produced = outs.len();
        for (j, name) in node.outputs.iter().enumerate() {
            if !name.is_empty() && j >= produced {
                return Err(format!("onnx: node {i} ({}) declares output {j} ({name}) that the interpreter does not produce", node.op));
            }
        }
        for (j, v) in outs.into_iter().enumerate() {
            let name = match node.outputs.get(j) {
                Some(n) if !n.is_empty() => n,
                _ => continue,
            };
            if keep_set.contains(name.as_str()) {
                if let Value::T(t) = &v {
                    traced.push((name.clone(), t.clone()));
                }
            }
            frame.vals.insert(name.clone(), v);
        }
        for name in &g.free_after[i] {
            if !keep_set.contains(name.as_str()) {
                frame.vals.remove(name);
            }
        }
        if a40_onnx_plant(12) {
            // the planted defect: every input of the node is dropped right after its first user
            for nm in &node.inputs {
                if !nm.is_empty() && !out_set.contains(nm.as_str()) && !keep_set.contains(nm.as_str()) {
                    frame.vals.remove(nm);
                }
            }
        }
    }
    let mut outs: Vec<(String, Tensor)> = Vec::with_capacity(g.outputs.len());
    for spec in &g.outputs {
        match frame.find(&spec.name) {
            Some(Found::V(Value::T(t))) | Some(Found::I(t)) => outs.push((spec.name.clone(), t.clone())),
            Some(Found::V(Value::S(_))) => return Err(format!("onnx: graph output {} is a sequence, only tensors can be returned", spec.name)),
            None => return Err(format!("onnx: graph output {} was not computed", spec.name)),
        }
    }
    Ok((outs, traced))
}
