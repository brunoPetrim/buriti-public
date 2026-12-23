//! The operators a41 added for the Canora graph: InstanceNormalization, TopK, ScatterElements, ScatterND, RandomUniformLike, the
//! `edge` mode of Pad and the `linear` mode of Resize. They work on float32 (the float16 graphs reach them through the
//! promotion of `fp16.rs`), int64 and int32 data. A bad input is an English `Err`, never a panic, and every size is checked.

use std::cmp::Ordering;

use rayon::prelude::*;

use super::a41_canora_plant;
use super::exec::Ctx;
use super::graph::Node;
use super::ops_basic::{need, splitmix64};
use super::ops_nn::f32_to_f16_bits;
use super::proto::AttrVal;
use super::tensor::{check_bytes, checked_numel, R};
use super::types::{Tensor, TensorData};

/// The tensor types the data movement of this file knows (everything but the packed 4-bit types).
macro_rules! tmap {
    ($t:expr, $v:ident => $body:expr) => {
        match &$t.data {
            TensorData::F32($v) => TensorData::F32($body),
            TensorData::I64($v) => TensorData::I64($body),
            TensorData::I32($v) => TensorData::I32($body),
            TensorData::I8($v) => TensorData::I8($body),
            TensorData::U8($v) => TensorData::U8($body),
            TensorData::Bool($v) => TensorData::Bool($body),
            TensorData::F16($v) => TensorData::F16($body),
            TensorData::I4(_) | TensorData::U4(_) => return Err("onnx: 4-bit tensors can only feed DequantizeLinear".to_string()),
        }
    };
}
pub(crate) use tmap;

/// An axis (negative counts from the end) checked against the rank.
pub(crate) fn norm(axis: i64, rank: usize, what: &str) -> R<usize> {
    let r = rank as i64;
    let a = if axis < 0 { axis + r } else { axis };
    if a < 0 || a >= r {
        return Err(format!("onnx: {what}: axis {axis} is outside the rank {rank}"));
    }
    Ok(a as usize)
}

// ------------------------------------------------------------------------------------------------ InstanceNormalization

/// `y = scale[c] * (x - mean) / sqrt(var + epsilon) + bias[c]` with the mean and the (biased) variance of each (batch, channel) pair
/// over all the spatial positions. `x` is `[N, C, ...]`.
pub(crate) fn instance_norm(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let x = need(ins, 0, "InstanceNormalization")?;
    let scale = need(ins, 1, "InstanceNormalization")?.f32s()?;
    let bias = need(ins, 2, "InstanceNormalization")?.f32s()?;
    let xv = x.f32s().map_err(|_| format!("onnx: InstanceNormalization needs a float input, got {}", x.type_name()))?;
    let eps = node.float("epsilon", 1e-5)?;
    if !eps.is_finite() || eps < 0.0 {
        return Err("onnx: InstanceNormalization: epsilon must be a finite non-negative number".to_string());
    }
    if x.shape.len() < 2 {
        return Err("onnx: InstanceNormalization needs an input of shape [N, C, ...]".to_string());
    }
    let (n, c) = (x.shape[0], x.shape[1]);
    if scale.len() != c || bias.len() != c {
        return Err(format!("onnx: InstanceNormalization: scale and B must have {c} values (one per channel)"));
    }
    let spatial: usize = x.shape[2..].iter().product();
    let mut out = vec![0f32; xv.len()];
    if spatial == 0 || n == 0 || c == 0 {
        return Ok(Tensor::of_f32(x.shape.clone(), out));
    }
    let eps64 = eps as f64;
    let one = |idx: usize, xr: &[f32], yr: &mut [f32]| {
        let ch = idx % c;
        let mean = xr.iter().map(|&v| v as f64).sum::<f64>() / spatial as f64;
        let var = xr.iter().map(|&v| (v as f64 - mean) * (v as f64 - mean)).sum::<f64>() / spatial as f64;
        let inv = if a41_canora_plant(3) { 1.0 / (var.sqrt() + eps64) } else { 1.0 / (var + eps64).sqrt() };
        let b = if a41_canora_plant(4) { 0.0 } else { bias[ch] };
        for (y, &v) in yr.iter_mut().zip(xr.iter()) {
            *y = ((v as f64 - mean) * inv) as f32 * scale[ch] + b;
        }
    };
    if xv.len() >= 16384 && n * c > 1 {
        out.par_chunks_mut(spatial).zip(xv.par_chunks(spatial)).enumerate().for_each(|(i, (yr, xr))| one(i, xr, yr));
    } else {
        for (i, (yr, xr)) in out.chunks_mut(spatial).zip(xv.chunks(spatial)).enumerate() {
            one(i, xr, yr);
        }
    }
    Ok(Tensor::of_f32(x.shape.clone(), out))
}

// ------------------------------------------------------------------------------------------------ TopK

/// A float key whose order is total and that treats -0.0 and +0.0 as equal (so that ties go to the lowest index).
fn fkey(v: f32) -> f32 {
    if v == 0.0 {
        0.0
    } else {
        v
    }
}

fn topk_lanes<T: Copy>(v: &[T], outer: usize, dim: usize, inner: usize, k: usize, largest: bool, cmp: impl Fn(&T, &T) -> Ordering) -> (Vec<T>, Vec<i64>) {
    // output order is [outer][k][inner]; every lane (one value of outer and of inner) fills its own positions
    let mut pv: Vec<Option<T>> = vec![None; outer * k * inner];
    let mut pi: Vec<i64> = vec![0; outer * k * inner];
    let mut idx: Vec<usize> = Vec::with_capacity(dim);
    for o in 0..outer {
        for i in 0..inner {
            idx.clear();
            idx.extend(0..dim);
            let at = |j: usize| v[(o * dim + j) * inner + i];
            // a stable sort: equal values keep their index order, so the lowest index comes first
            if largest {
                idx.sort_by(|&a, &b| cmp(&at(b), &at(a)));
            } else {
                idx.sort_by(|&a, &b| cmp(&at(a), &at(b)));
            }
            if a41_canora_plant(5) {
                // the planted defect: equal values go the other way (the highest index first)
                if largest {
                    idx.sort_by(|&a, &b| cmp(&at(b), &at(a)).then(b.cmp(&a)));
                } else {
                    idx.sort_by(|&a, &b| cmp(&at(a), &at(b)).then(b.cmp(&a)));
                }
            }
            for (r, &j) in idx.iter().take(k).enumerate() {
                let dst = (o * k + r) * inner + i;
                pv[dst] = Some(at(j));
                pi[dst] = j as i64;
            }
        }
    }
    (pv.into_iter().flatten().collect(), pi)
}

/// TopK (opset 11 and later): the `k` largest (or smallest) values along an axis, sorted, with their indices. Ties keep the lowest
/// index first. `k` is an input.
pub(crate) fn top_k(node: &Node, ins: &[Option<&Tensor>]) -> R<Vec<Tensor>> {
    let x = need(ins, 0, "TopK")?;
    let kt = need(ins, 1, "TopK")?;
    let rank = x.shape.len();
    if rank == 0 {
        return Err("onnx: TopK needs an input with at least one dimension".to_string());
    }
    let axis = norm(node.int("axis", -1)?, rank, "TopK")?;
    let largest = (node.int("largest", 1)? != 0) != a41_canora_plant(6);
    let kv = kt.ints()?;
    if kv.len() != 1 {
        return Err("onnx: TopK: k must hold one value".to_string());
    }
    let dim = x.shape[axis];
    if kv[0] < 0 || kv[0] as u64 > dim as u64 {
        return Err(format!("onnx: TopK: k = {} is outside 0..={dim} (the size of the axis)", kv[0]));
    }
    let k = kv[0] as usize;
    let outer: usize = x.shape[..axis].iter().product();
    let inner: usize = x.shape[axis + 1..].iter().product();
    let mut shape = x.shape.clone();
    shape[axis] = k;
    check_bytes(checked_numel(&shape)?, 16)?;
    let (data, inds) = match &x.data {
        TensorData::F32(v) => {
            let (a, b) = topk_lanes(v, outer, dim, inner, k, largest, |p: &f32, q: &f32| fkey(*p).total_cmp(&fkey(*q)));
            (TensorData::F32(a), b)
        }
        TensorData::I64(v) => {
            let (a, b) = topk_lanes(v, outer, dim, inner, k, largest, |p: &i64, q: &i64| p.cmp(q));
            (TensorData::I64(a), b)
        }
        TensorData::I32(v) => {
            let (a, b) = topk_lanes(v, outer, dim, inner, k, largest, |p: &i32, q: &i32| p.cmp(q));
            (TensorData::I32(a), b)
        }
        _ => return Err(format!("onnx: TopK does not take {}", x.type_name())),
    };
    Ok(vec![Tensor { shape: shape.clone(), data }, Tensor::of_i64(shape, inds)])
}

// ------------------------------------------------------------------------------------------------ ScatterElements and ScatterND

/// How the updates are combined with the values already there.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Reduction {
    None,
    Add,
    Mul,
    Min,
    Max,
}

fn reduction_of(node: &Node) -> R<Reduction> {
    let r = node.string("reduction", "none")?;
    if a41_canora_plant(32) {
        return Ok(Reduction::None);
    }
    Ok(match r.as_str() {
        "none" => Reduction::None,
        "add" => Reduction::Add,
        "mul" => Reduction::Mul,
        "min" => Reduction::Min,
        "max" => Reduction::Max,
        other => return Err(format!("onnx: {}: the reduction {other} is not supported", node.op)),
    })
}

trait Num: Copy {
    fn add(self, o: Self) -> Self;
    fn mul(self, o: Self) -> Self;
    fn lo(self, o: Self) -> Self;
    fn hi(self, o: Self) -> Self;
}

impl Num for f32 {
    fn add(self, o: f32) -> f32 {
        self + o
    }
    fn mul(self, o: f32) -> f32 {
        self * o
    }
    fn lo(self, o: f32) -> f32 {
        if o < self {
            o
        } else {
            self
        }
    }
    fn hi(self, o: f32) -> f32 {
        if o > self {
            o
        } else {
            self
        }
    }
}

macro_rules! num_int {
    ($($t:ty),*) => {
        $(
            impl Num for $t {
                fn add(self, o: $t) -> $t { self.wrapping_add(o) }
                fn mul(self, o: $t) -> $t { self.wrapping_mul(o) }
                fn lo(self, o: $t) -> $t { self.min(o) }
                fn hi(self, o: $t) -> $t { self.max(o) }
            }
        )*
    };
}
num_int!(i64, i32, i8, u8);

/// `out[targets[k]] (op)= upd[k]`, in the order of `k` (the last update of a repeated position wins for `none`).
fn apply_num<T: Num>(out: &mut [T], upd: &[T], targets: &[usize], red: Reduction) {
    for (&t, &u) in targets.iter().zip(upd.iter()) {
        out[t] = match red {
            Reduction::None => u,
            Reduction::Add => out[t].add(u),
            Reduction::Mul => out[t].mul(u),
            Reduction::Min => out[t].lo(u),
            Reduction::Max => out[t].hi(u),
        };
    }
}

/// Copies `data`, then writes the updates at the offsets in `targets` (offsets into the flat data).
fn scatter_apply(data: &Tensor, updates: &Tensor, targets: &[usize], red: Reduction, op: &str) -> R<Tensor> {
    if data.type_name() != updates.type_name() {
        return Err(format!("onnx: {op}: data and updates must have the same type, got {} and {}", data.type_name(), updates.type_name()));
    }
    check_bytes(data.numel(), 8)?;
    let mut out = data.clone();
    match (&mut out.data, &updates.data) {
        (TensorData::F32(o), TensorData::F32(u)) => apply_num(o, u, targets, red),
        (TensorData::I64(o), TensorData::I64(u)) => apply_num(o, u, targets, red),
        (TensorData::I32(o), TensorData::I32(u)) => apply_num(o, u, targets, red),
        (TensorData::I8(o), TensorData::I8(u)) => apply_num(o, u, targets, red),
        (TensorData::U8(o), TensorData::U8(u)) => apply_num(o, u, targets, red),
        (TensorData::Bool(o), TensorData::Bool(u)) if red == Reduction::None => {
            for (&t, &v) in targets.iter().zip(u.iter()) {
                o[t] = v;
            }
        }
        (TensorData::F16(o), TensorData::F16(u)) if red == Reduction::None => {
            for (&t, &v) in targets.iter().zip(u.iter()) {
                o[t] = v;
            }
        }
        _ => return Err(format!("onnx: {op} does not take {} with this reduction", data.type_name())),
    }
    Ok(out)
}

/// An index that may be negative (counted from the end) checked against the size of its axis.
fn wrap_index(i: i64, dim: usize, op: &str) -> R<usize> {
    let j = if i < 0 && !a41_canora_plant(7) { i + dim as i64 } else { i };
    if j < 0 || j >= dim as i64 {
        return Err(format!("onnx: {op}: index {i} is outside an axis of size {dim}"));
    }
    Ok(j as usize)
}

/// ScatterElements: `out = data`, then for every position `p` of `indices`, `out[p with its `axis` coordinate replaced by indices[p]]`
/// takes `updates[p]` (or is combined with it by the reduction).
pub(crate) fn scatter_elements(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let data = need(ins, 0, "ScatterElements")?;
    let indices = need(ins, 1, "ScatterElements")?;
    let updates = need(ins, 2, "ScatterElements")?;
    let rank = data.shape.len();
    if rank == 0 {
        return Err("onnx: ScatterElements needs data with at least one dimension".to_string());
    }
    if indices.shape.len() != rank || updates.shape != indices.shape {
        return Err("onnx: ScatterElements: indices and updates must have the rank of the data and the same shape".to_string());
    }
    let axis = if a41_canora_plant(33) { 0 } else { norm(node.int("axis", 0)?, rank, "ScatterElements")? };
    let red = reduction_of(node)?;
    for d in 0..rank {
        if d != axis && indices.shape[d] > data.shape[d] {
            return Err(format!("onnx: ScatterElements: indices are larger than the data in dimension {d}"));
        }
    }
    let idx = indices.ints()?;
    // strides of the data
    let mut dstride = vec![1usize; rank];
    for d in (0..rank - 1).rev() {
        dstride[d] = dstride[d + 1] * data.shape[d + 1];
    }
    let mut targets: Vec<usize> = Vec::with_capacity(idx.len());
    let mut coord = vec![0usize; rank];
    for &iv in idx.iter() {
        let mut off = 0usize;
        for d in 0..rank {
            let c = if d == axis { wrap_index(iv, data.shape[axis], "ScatterElements")? } else { coord[d] };
            off += c * dstride[d];
        }
        targets.push(off);
        // next position of the indices tensor
        for d in (0..rank).rev() {
            coord[d] += 1;
            if coord[d] < indices.shape[d] {
                break;
            }
            coord[d] = 0;
        }
    }
    scatter_apply(data, updates, &targets, red, "ScatterElements")
}

/// ScatterND: `indices` is `[..., k]` with `k <= rank(data)`; each index tuple picks a slice `data[i0, ..., i{k-1}]` of the data, which
/// takes the matching slice of `updates` (shape `indices.shape[..-1] + data.shape[k..]`).
pub(crate) fn scatter_nd(node: &Node, ins: &[Option<&Tensor>]) -> R<Tensor> {
    let data = need(ins, 0, "ScatterND")?;
    let indices = need(ins, 1, "ScatterND")?;
    let updates = need(ins, 2, "ScatterND")?;
    let red = reduction_of(node)?;
    let r = data.shape.len();
    let q = indices.shape.len();
    if q == 0 {
        return Err("onnx: ScatterND: indices need at least one dimension".to_string());
    }
    let k = indices.shape[q - 1];
    if k == 0 || k > r {
        return Err(format!("onnx: ScatterND: the last dimension of indices ({k}) must be between 1 and the rank of the data ({r})"));
    }
    let mut want: Vec<usize> = indices.shape[..q - 1].to_vec();
    want.extend_from_slice(&data.shape[k..]);
    if updates.shape != want {
        return Err(format!("onnx: ScatterND: updates must have the shape {want:?}, got {:?}", updates.shape));
    }
    let idx = indices.ints()?;
    let tuples: usize = indices.shape[..q - 1].iter().product();
    let inner: usize = if a41_canora_plant(8) { 1 } else { data.shape[k..].iter().product() };
    let mut dstride = vec![1usize; r];
    for d in (0..r.saturating_sub(1)).rev() {
        dstride[d] = dstride[d + 1] * data.shape[d + 1];
    }
    check_bytes(tuples.checked_mul(inner).ok_or_else(|| "onnx: ScatterND: too many updates".to_string())?, 8)?;
    let mut targets: Vec<usize> = Vec::with_capacity(tuples * inner);
    for t in 0..tuples {
        let mut off = 0usize;
        for j in 0..k {
            off += wrap_index(idx[t * k + j], data.shape[j], "ScatterND")? * dstride[j];
        }
        for m in 0..inner {
            targets.push(off + m);
        }
    }
    if a41_canora_plant(8) {
        // the planted defect copies one element per index tuple: the update slices are cut short
        let full: usize = data.shape[k..].iter().product();
        let upd_cut = Tensor { shape: vec![tuples], data: tmap!(updates, v => (0..tuples).map(|t| v[t * full]).collect::<Vec<_>>()) };
        return scatter_apply(data, &upd_cut, &targets, red, "ScatterND");
    }
    scatter_apply(data, updates, &targets, red, "ScatterND")
}

// ------------------------------------------------------------------------------------------------ RandomUniformLike

/// Uniform noise of the shape of the input, in `[low, high)`; the generator is the one of RandomNormalLike (SplitMix64 started from
/// `seed XOR (node index * 0xD1B54A32D192ED03)`, each number `((u >> 11) + 0.5) / 2^53`). The `seed` attribute of the node is ignored: the
/// seed of the run decides. The output type is `dtype` (float32 or float16) or, when the attribute is missing, the type of the input.
pub(crate) fn random_uniform_like(node: &Node, x: &Tensor, ctx: &Ctx) -> R<Tensor> {
    let low = node.float("low", 0.0)?;
    let high = node.float("high", 1.0)?;
    let to16 = match node.attr("dtype") {
        Some(AttrVal::Int(1)) => false,
        Some(AttrVal::Int(10)) => true,
        Some(_) => return Err("onnx: RandomUniformLike only makes float32 or float16".to_string()),
        None => match &x.data {
            TensorData::F16(_) => true,
            TensorData::F32(_) => false,
            _ => return Err("onnx: RandomUniformLike without dtype needs a float input".to_string()),
        },
    };
    let n = x.numel();
    check_bytes(n, 4)?;
    let mut st = ctx.seed ^ (ctx.index as u64).wrapping_mul(0xD1B5_4A32_D192_ED03);
    let unit = 1.0 / 9_007_199_254_740_992.0f64;
    let mut out: Vec<f32> = Vec::with_capacity(n);
    for _ in 0..n {
        let u = ((splitmix64(&mut st) >> 11) as f64 + 0.5) * unit;
        let v = if a41_canora_plant(9) { low + (high - low) * (u as f32) * 0.5 } else { low + (high - low) * u as f32 };
        out.push(v);
    }
    if to16 {
        Ok(Tensor { shape: x.shape.clone(), data: TensorData::F16(out.iter().map(|&v| f32_to_f16_bits(v)).collect()) })
    } else {
        Ok(Tensor::of_f32(x.shape.clone(), out))
    }
}

// ------------------------------------------------------------------------------------------------ Pad: edge

/// Pad with `mode = edge` (the border value is repeated) on float32 data. `pads` is `[begin_0 .. begin_{r-1}, end_0 .. end_{r-1}]`; a
/// negative value crops. Returns the padded data and its shape.
pub(crate) fn pad_edge(x: &[f32], shape: &[usize], pads: &[i64]) -> R<(Vec<f32>, Vec<usize>)> {
    let rank = shape.len();
    if rank == 0 || pads.len() != 2 * rank {
        return Err("onnx: Pad: pads must hold two values per dimension (all the begins, then all the ends)".to_string());
    }
    if checked_numel(shape)? != x.len() {
        return Err("onnx: Pad: the input length does not match its shape".to_string());
    }
    let mut oshape: Vec<usize> = Vec::with_capacity(rank);
    for a in 0..rank {
        let nd = shape[a] as i128 + pads[a] as i128 + pads[rank + a] as i128;
        if nd < 0 {
            return Err("onnx: Pad: the padding removes a whole dimension".to_string());
        }
        if shape[a] == 0 && nd > 0 {
            return Err("onnx: Pad edge needs every dimension to be at least 1".to_string());
        }
        let od = usize::try_from(nd).map_err(|_| "onnx: Pad: the output is too large".to_string())?;
        check_bytes(od, 8)?;
        oshape.push(od);
    }
    let total = checked_numel(&oshape)?;
    check_bytes(total, 4)?;
    // for each axis: the source index of each output index
    let maps: Vec<Vec<usize>> = (0..rank)
        .map(|a| {
            (0..oshape[a])
                .map(|o| {
                    let i = (o as i64).saturating_sub(pads[a]);
                    let d = shape[a] as i64;
                    if a41_canora_plant(10) {
                        // the planted defect reflects instead of repeating the border
                        let p = i.rem_euclid(2 * d);
                        (if p >= d { 2 * d - 1 - p } else { p }) as usize
                    } else {
                        i.clamp(0, d - 1) as usize
                    }
                })
                .collect()
        })
        .collect();
    let mut xstr = vec![1usize; rank];
    for a in (0..rank - 1).rev() {
        xstr[a] = xstr[a + 1] * shape[a + 1];
    }
    let mut out: Vec<f32> = Vec::with_capacity(total);
    if total == 0 {
        return Ok((out, oshape));
    }
    let mut coord = vec![0usize; rank];
    for _ in 0..total {
        let mut off = 0usize;
        for a in 0..rank {
            off += maps[a][coord[a]] * xstr[a];
        }
        out.push(x[off]);
        for a in (0..rank).rev() {
            coord[a] += 1;
            if coord[a] < oshape[a] {
                break;
            }
            coord[a] = 0;
        }
    }
    Ok((out, oshape))
}

// ------------------------------------------------------------------------------------------------ Resize: linear

/// One axis of a linear resize: for each output index the two input indices and the weights of the two.
fn linear_axis_map(inn: usize, out: usize, scale: f32, coord: &str) -> R<Vec<(usize, usize, f32, f32)>> {
    let mut v = Vec::with_capacity(out);
    for o in 0..out {
        let of = o as f32;
        let xo = match coord {
            "half_pixel" => (of + 0.5) / scale - 0.5,
            "asymmetric" => {
                if a41_canora_plant(11) {
                    (of + 0.5) / scale - 0.5
                } else {
                    of / scale
                }
            }
            "pytorch_half_pixel" => {
                if out > 1 {
                    (of + 0.5) / scale - 0.5
                } else {
                    0.0
                }
            }
            "align_corners" => {
                if out == 1 {
                    0.0
                } else {
                    of * (inn as f32 - 1.0) / (out as f32 - 1.0)
                }
            }
            other => return Err(format!("onnx: Resize: coordinate_transformation_mode {other} is not supported for linear")),
        };
        let xo = if xo.is_nan() { 0.0 } else { xo.clamp(0.0, (inn - 1) as f32) };
        let i0 = xo.floor() as usize;
        let i1 = (i0 + 1).min(inn - 1);
        let (d1, d2) = if i0 == i1 { (0.5, 0.5) } else { (xo - i0 as f32, i1 as f32 - xo) };
        if a41_canora_plant(30) {
            v.push((i0, i1, d1, d2));
        } else {
            v.push((i0, i1, d2, d1));
        }
    }
    Ok(v)
}

/// Resize with `mode = linear` on an N-dimensional tensor, one axis after the other. `scales` (when the model gave them) are the scales
/// the coordinates use, otherwise `out / in`. Supports `half_pixel`, `asymmetric`, `pytorch_half_pixel` and `align_corners`.
pub(crate) fn resize_linear(x: &[f32], x_shape: &[usize], out_shape: &[usize], scales: Option<&[f32]>, coord: &str) -> R<Vec<f32>> {
    let rank = x_shape.len();
    if rank == 0 || out_shape.len() != rank {
        return Err("onnx: Resize: the input and the output must have the same rank (at least 1)".to_string());
    }
    if x_shape.iter().any(|&d| d == 0) || out_shape.iter().any(|&d| d == 0) {
        return Err("onnx: Resize: no dimension may be zero".to_string());
    }
    if checked_numel(x_shape)? != x.len() {
        return Err("onnx: Resize: the input length does not match its shape".to_string());
    }
    check_bytes(checked_numel(out_shape)?, 4)?;
    let mut cur: Vec<f32> = x.to_vec();
    let mut shape: Vec<usize> = x_shape.to_vec();
    for a in 0..rank {
        if shape[a] == out_shape[a] {
            continue;
        }
        let scale = match scales {
            Some(s) if s.len() == rank && s[a] > 0.0 && s[a].is_finite() => s[a],
            _ => out_shape[a] as f32 / shape[a] as f32,
        };
        let map = linear_axis_map(shape[a], out_shape[a], scale, coord)?;
        let outer: usize = shape[..a].iter().product();
        let inner: usize = shape[a + 1..].iter().product();
        let (din, dout) = (shape[a], out_shape[a]);
        check_bytes(outer.checked_mul(dout).and_then(|v| v.checked_mul(inner)).ok_or_else(|| "onnx: Resize: the output is too large".to_string())?, 4)?;
        let mut next = vec![0f32; outer * dout * inner];
        for o in 0..outer {
            for (j, &(i0, i1, w0, w1)) in map.iter().enumerate() {
                let src0 = (o * din + i0) * inner;
                let src1 = (o * din + i1) * inner;
                let dst = (o * dout + j) * inner;
                for t in 0..inner {
                    next[dst + t] = w0 * cur[src0 + t] + w1 * cur[src1 + t];
                }
            }
        }
        cur = next;
        shape[a] = dout;
    }
    Ok(cur)
}
